// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Conv", convertConv)
}

// convertConv converts an ONNX Conv node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Conv.html
func convertConv(ctx *onnxgomlx.OpContext) *Node {
	node, inputs := ctx.Node, ctx.Inputs
	autoPad := onnxgomlx.GetStringAttrOr(node, "auto_pad", "NOTSET")
	kernelShape := onnxgomlx.GetIntsAttrOr(node, "kernel_shape", nil)
	strides := onnxgomlx.GetIntsAttrOr(node, "strides", nil)
	pads := onnxgomlx.GetIntsAttrOr(node, "pads", nil)
	dilations := onnxgomlx.GetIntsAttrOr(node, "dilations", nil)
	groups := onnxgomlx.GetIntAttrOr(node, "group", 1)

	x := inputs[0]
	w := inputs[1]
	var b *Node
	if len(inputs) > 2 {
		b = inputs[2]
	}

	if kernelShape == nil {
		wDims := w.Shape().Dimensions
		kernelShape = wDims[2:]
	}

	paddings := computeSpatialPaddings("Conv", x, kernelShape, strides, dilations, pads, autoPad, 0)

	inputRank := x.Rank()
	spatialAxes := make([]int, inputRank-2)
	for i := range spatialAxes {
		spatialAxes[i] = i + 2
	}

	axes := compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputChannels:        1,
		InputSpatial:         spatialAxes,
		KernelOutputChannels: 0,
		KernelInputChannels:  1,
		KernelSpatial:        spatialAxes,
		OutputBatch:          0,
		OutputChannels:       1,
		OutputSpatial:        spatialAxes,
	}
	conv := Convolve(x, w).AxesConfig(axes)
	if len(strides) > 0 {
		conv = conv.StridePerAxis(strides...)
	}
	if len(dilations) > 0 {
		conv = conv.DilationPerAxis(dilations...)
	}
	if len(paddings) > 0 {
		conv = conv.PaddingPerDim(paddings)
	}
	if groups > 1 {
		conv = conv.ChannelGroupCount(groups)
	}
	out := conv.Done()
	if b != nil {
		if b.Rank() == 1 && out.Rank() >= 3 {
			shape := make([]int, out.Rank())
			shape[0] = 1
			shape[1] = b.Shape().Dim(0)
			for i := 2; i < out.Rank(); i++ {
				shape[i] = 1
			}
			b = Reshape(b, shape...)
		}
		out = Add(out, b)
	}
	return out
}

// computeSpatialPaddings resolves explicit pads, ONNX auto_pad (NOTSET, VALID,
// SAME_UPPER, SAME_LOWER), and ceil_mode into per-spatial-axis [padBefore, padAfter]
// pairs for Conv, ConvInteger, MaxPool, and AveragePool.
// Returns nil when all paddings are zero.
func computeSpatialPaddings(opName string, x *Node, kernelShape, strides, dilations, pads []int, autoPad string, ceilMode int) [][2]int {
	numSpatialDims := x.Rank() - 2
	var paddings [][2]int

	switch autoPad {
	case "NOTSET", "":
		if pads != nil {
			if len(pads) != 2*numSpatialDims {
				exceptions.Panicf("%s: invalid number of padding values: %d spatial axes, got %d padding values -- expected 2 pads per axis",
					opName, numSpatialDims, len(pads))
			}
			paddings = make([][2]int, numSpatialDims)
			for i := range numSpatialDims {
				paddings[i] = [2]int{pads[i], pads[i+numSpatialDims]}
			}
		}
	case "VALID":
		// Zero padding.
	case "SAME_UPPER", "SAME_LOWER":
		if len(kernelShape) != numSpatialDims {
			exceptions.Panicf("%s: auto_pad=%q requires %d kernel_shape values, got %d",
				opName, autoPad, numSpatialDims, len(kernelShape))
		}
		paddings = make([][2]int, numSpatialDims)
		for i := range numSpatialDims {
			stride, dilation := 1, 1
			if i < len(strides) {
				stride = strides[i]
			}
			if i < len(dilations) {
				dilation = dilations[i]
			}
			effectiveKernel := (kernelShape[i]-1)*dilation + 1
			var totalPad int
			if stride == 1 {
				// For stride == 1, outDim == inDim, so totalPad is independent of inDim
				// and works even for dynamic spatial axes.
				totalPad = max(effectiveKernel-1, 0)
			} else {
				inDim := x.Shape().Dim(i + 2)
				if inDim < 0 {
					exceptions.Panicf("%s: auto_pad=%q with stride=%d and dynamic spatial axis %d is not supported",
						opName, autoPad, stride, i+2)
				}
				outDim := (inDim + stride - 1) / stride
				totalPad = max((outDim-1)*stride+effectiveKernel-inDim, 0)
			}
			padBefore := totalPad / 2
			padAfter := totalPad - padBefore
			if autoPad == "SAME_LOWER" {
				padBefore, padAfter = padAfter, padBefore
			}
			paddings[i] = [2]int{padBefore, padAfter}
		}
	default:
		exceptions.Panicf("%s: unsupported auto_pad %q", opName, autoPad)
	}

	if ceilMode != 0 && (autoPad == "NOTSET" || autoPad == "" || autoPad == "VALID") {
		if len(kernelShape) != numSpatialDims {
			exceptions.Panicf("%s: ceil_mode=%d requires %d kernel_shape values, got %d",
				opName, ceilMode, numSpatialDims, len(kernelShape))
		}
		for i := range numSpatialDims {
			stride, dilation := 1, 1
			if i < len(strides) {
				stride = strides[i]
			}
			if i < len(dilations) {
				dilation = dilations[i]
			}
			if stride <= 1 {
				// ceil(n / 1) == floor(n / 1), so no extra end padding is needed (even for dynamic spatial dims).
				continue
			}
			inDim := x.Shape().Dim(i + 2)
			if inDim < 0 {
				exceptions.Panicf("%s: ceil_mode=%d with stride=%d and dynamic spatial axis %d is not supported",
					opName, ceilMode, stride, i+2)
			}
			padBefore, padAfter := 0, 0
			if paddings != nil {
				padBefore, padAfter = paddings[i][0], paddings[i][1]
			}
			effectiveKernel := (kernelShape[i]-1)*dilation + 1
			numerator := inDim + padBefore + padAfter - effectiveKernel
			outFloor := floorDiv(numerator, stride) + 1
			outCeil := ceilDiv(numerator, stride) + 1
			// Avoid creating a trailing window that starts strictly inside the right padding.
			if outCeil > 1 && (outCeil-1)*stride >= inDim+padBefore {
				outCeil--
			}
			if outCeil > outFloor {
				extraPadEnd := (outCeil-1)*stride + effectiveKernel - (inDim + padBefore + padAfter)
				if extraPadEnd > 0 {
					if paddings == nil {
						paddings = make([][2]int, numSpatialDims)
					}
					paddings[i][1] += extraPadEnd
				}
			}
		}
	}

	hasNonZero := false
	for _, p := range paddings {
		if p[0] != 0 || p[1] != 0 {
			hasNonZero = true
			break
		}
	}
	if !hasNonZero {
		return nil
	}
	return paddings
}

func floorDiv(a, b int) int {
	q, r := a/b, a%b
	if r < 0 {
		q--
	}
	return q
}

func ceilDiv(a, b int) int {
	q, r := a/b, a%b
	if r > 0 {
		q++
	}
	return q
}
