// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"math"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/pkg/errors"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Resize", convertResize)
}

// convertResize converts an ONNX Resize node to GoMLX.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Resize.html
func convertResize(ctx *onnxgomlx.OpContext) *Node {
	m, convertedOutputs, node, inputs := ctx.Model, ctx.ConvertedOutputs, ctx.Node, ctx.Inputs
	x := inputs[0]
	inputDims := x.Shape().Dimensions

	mode := onnxgomlx.GetStringAttrOr(node, "mode", "nearest")
	coordTransformMode := onnxgomlx.GetStringAttrOr(node, "coordinate_transformation_mode", "half_pixel")

	outputSizes, scales := resizeOutputSizes(m, convertedOutputs, node, inputDims)
	if mode == "nearest" || (mode == "linear" && (scales != nil || coordTransformMode == "pytorch_half_pixel")) {
		return resizeWithCoordinates(x, outputSizes, scales, mode, coordTransformMode, onnxgomlx.GetStringAttrOr(node, "nearest_mode", "round_prefer_floor"))
	}

	for i := range outputSizes {
		if outputSizes[i] == inputDims[i] {
			outputSizes[i] = NoInterpolation
		}
	}

	needsWork := false
	for _, s := range outputSizes {
		if s != NoInterpolation {
			needsWork = true
			break
		}
	}
	if !needsWork {
		return x
	}

	config := Interpolate(x, outputSizes...)

	switch mode {
	case "nearest":
		config.Nearest()
	case "linear":
		config.Bilinear()
	case "cubic":
		config.Bilinear()
	default:
		exceptions.Panicf("Resize: unsupported mode %q in %s", mode, onnxgomlx.NodeToString(node))
	}

	switch coordTransformMode {
	case "half_pixel", "half_pixel_symmetric", "pytorch_half_pixel":
	case "align_corners":
		config.HalfPixelCenters(false).AlignCorner(true)
	case "asymmetric":
		config.HalfPixelCenters(false)
	case "tf_crop_and_resize":
		exceptions.Panicf("Resize: coordinate_transformation_mode %q is not supported in %s",
			coordTransformMode, onnxgomlx.NodeToString(node))
	default:
		config.HalfPixelCenters(false)
	}

	return config.Done()
}

func materializeResizeInput(m *onnxgomlx.Model, name string, convertedOutputs map[string]*Node) (*tensors.Tensor, error) {
	if tensor, found := m.VariableNameToValue[name]; found && !m.InputsNameSet.Has(name) {
		return onnxgomlx.ONNXTensorToGoMLX(m.Backend, tensor, m.GetExternalDataReader())
	}
	return m.MaterializeConstantExpression(name, convertedOutputs)
}

func resizeOutputSizes(m *onnxgomlx.Model, convertedOutputs map[string]*Node, node *protos.NodeProto, inputDims []int) ([]int, []float64) {
	rank := len(inputDims)

	if len(node.Input) > 3 && node.Input[3] != "" {
		sizesT, err := materializeResizeInput(m, node.Input[3], convertedOutputs)
		if err != nil {
			panic(errors.WithMessagef(err, "while converting 'sizes' for node %s", onnxgomlx.NodeToString(node)))
		}
		if sizesT.Size() > 0 {
			sizes := onnxgomlx.TensorToInts(sizesT)
			if len(sizes) != rank {
				exceptions.Panicf("Resize: sizes length (%d) != input rank (%d) in %s",
					len(sizes), rank, onnxgomlx.NodeToString(node))
			}
			return sizes, nil
		}
	}

	if len(node.Input) > 2 && node.Input[2] != "" {
		scalesT, err := materializeResizeInput(m, node.Input[2], convertedOutputs)
		if err != nil {
			panic(errors.WithMessagef(err, "while converting 'scales' for node %s", onnxgomlx.NodeToString(node)))
		}
		if scalesT.Size() > 0 {
			scales := onnxgomlx.TensorToFloat64s(scalesT)
			if len(scales) != rank {
				exceptions.Panicf("Resize: scales length (%d) != input rank (%d) in %s",
					len(scales), rank, onnxgomlx.NodeToString(node))
			}
			out := make([]int, rank)
			for i, s := range scales {
				if inputDims[i] < 0 {
					if s == 1 {
						out[i] = inputDims[i]
						continue
					}
					exceptions.Panicf("Resize: cannot scale dynamic axis %d by factor %g in %s",
						i, s, onnxgomlx.NodeToString(node))
				}
				out[i] = max(int(float64(inputDims[i])*s), 1)
			}
			return out, scales
		}
	}

	out := make([]int, rank)
	copy(out, inputDims)
	return out, nil
}

func resizeWithCoordinates(x *Node, sizes []int, scales []float64, mode, coordinateMode, nearestMode string) *Node {
	for axis, outSize := range sizes {
		inSize := x.Shape().Dimensions[axis]
		if inSize == outSize && (scales == nil || scales[axis] == 1) {
			continue
		}
		if inSize < 0 || outSize < 0 {
			exceptions.Panicf("Resize: cannot resize dynamic axis %d (in=%d, out=%d)", axis, inSize, outSize)
		}
		scale := float64(outSize) / float64(inSize)
		if scales != nil {
			scale = scales[axis]
		}
		lower := make([]int64, outSize)
		upper := make([]int64, outSize)
		weights := make([]float64, outSize)
		for i := range outSize {
			coordinate := resizeCoordinate(i, inSize, outSize, scale, coordinateMode)
			if mode == "nearest" {
				switch nearestMode {
				case "floor":
					coordinate = math.Floor(coordinate)
				case "ceil":
					coordinate = math.Ceil(coordinate)
				case "round_prefer_floor":
					coordinate = math.Ceil(coordinate - 0.5 - 1e-6)
				case "round_prefer_ceil":
					coordinate = math.Floor(coordinate + 0.5 + 1e-6)
				default:
					exceptions.Panicf("Resize: unsupported nearest_mode %q", nearestMode)
				}
			}
			coordinate = max(0, min(float64(inSize-1), coordinate))
			lower[i] = int64(math.Floor(coordinate))
			upper[i] = min(lower[i]+1, int64(inSize-1))
			weights[i] = coordinate - float64(lower[i])
		}
		g := x.Graph()
		// lower and upper are already clamped to [0, inSize-1], so GatherAxis can be called directly
		// without negative-index normalization or axis-0 transposes.
		lo := GatherAxis(x, Const(g, lower), axis)
		if mode == "nearest" {
			x = lo
			continue
		}
		hi := GatherAxis(x, Const(g, upper), axis)
		weight := ConvertDType(Const(g, weights), x.DType())
		weight = BroadcastLike(weight, lo, axis)
		x = Add(Mul(lo, OneMinus(weight)), Mul(hi, weight))
	}
	return x
}

func resizeCoordinate(index, inSize, outSize int, scale float64, mode string) float64 {
	position, factor := float32(index), float32(scale)
	switch mode {
	case "half_pixel":
		return float64((position+0.5)/factor - 0.5)
	case "pytorch_half_pixel":
		if outSize == 1 {
			return 0
		}
		return float64((position+0.5)/factor - 0.5)
	case "half_pixel_symmetric":
		adjustment := float32(outSize) / (float32(inSize) * factor)
		offset := float32(inSize) / 2 * (1 - adjustment)
		return float64(float32(float64(offset) + (float64(position)+0.5)/float64(factor) - 0.5))
	case "align_corners":
		if outSize == 1 {
			return 0
		}
		return float64(position * float32(inSize-1) / float32(outSize-1))
	case "tf_crop_and_resize":
		exceptions.Panicf("Resize: coordinate_transformation_mode %q is not supported", mode)
	}
	return float64(position / factor)
}
