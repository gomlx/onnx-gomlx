// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "ConvInteger", convertConvInteger)
}

// convertConvInteger converts an ONNX ConvInteger node to an exact Int32 GoMLX Convolve operation.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__ConvInteger.html
func convertConvInteger(ctx *onnxgomlx.OpContext) *Node {
	node, inputs := ctx.Node, ctx.Inputs
	if len(inputs) < 2 {
		exceptions.Panicf("ConvInteger requires at least 2 inputs (x, w), got %d in %s", len(inputs), onnxgomlx.NodeToString(node))
	}
	x, w := inputs[0], inputs[1]
	for _, value := range []*Node{x, w} {
		if value.DType() != dtypes.Int8 && value.DType() != dtypes.Uint8 {
			exceptions.Panicf("ConvInteger: expected int8 or uint8, got %s", value.Shape())
		}
	}
	if x.Rank() < 3 || w.Rank() != x.Rank() {
		exceptions.Panicf("ConvInteger: invalid ranks for x=%s and w=%s", x.Shape(), w.Shape())
	}

	xI32 := ConvertDType(x, dtypes.Int32)
	wI32 := ConvertDType(w, dtypes.Int32)

	if len(inputs) > 2 && inputs[2] != nil {
		if inputs[2].Shape().Size() != 1 {
			exceptions.Panicf("ConvInteger: x_zero_point must be scalar, got %s", inputs[2].Shape())
		}
		xI32 = Sub(xI32, Reshape(ConvertDType(inputs[2], dtypes.Int32)))
	}
	if len(inputs) > 3 && inputs[3] != nil {
		zero := ConvertDType(inputs[3], dtypes.Int32)
		if zero.Shape().Size() == 1 {
			zero = Reshape(zero)
		} else {
			if zero.Rank() != 1 || zero.Shape().Dim(0) != wI32.Shape().Dim(0) {
				exceptions.Panicf("ConvInteger: invalid per-channel w_zero_point %s for weights %s", zero.Shape(), w.Shape())
			}
			dims := make([]int, wI32.Rank())
			for i := range dims {
				dims[i] = 1
			}
			dims[0] = zero.Shape().Dim(0)
			zero = Reshape(zero, dims...)
		}
		wI32 = Sub(wI32, zero)
	}

	autoPad := onnxgomlx.GetStringAttrOr(node, "auto_pad", "NOTSET")
	strides := onnxgomlx.GetIntsAttrOr(node, "strides", nil)
	pads := onnxgomlx.GetIntsAttrOr(node, "pads", nil)
	dilations := onnxgomlx.GetIntsAttrOr(node, "dilations", nil)
	groups := onnxgomlx.GetIntAttrOr(node, "group", 1)

	numSpatialDims := xI32.Rank() - 2
	spatialAxes := make([]int, numSpatialDims)
	for i := range spatialAxes {
		spatialAxes[i] = i + 2
	}

	paddings := computeSpatialPaddings("ConvInteger", xI32, wI32.Shape().Dimensions[2:], strides, dilations, pads, autoPad, 0)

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
	conv := Convolve(xI32, wI32).AxesConfig(axes)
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
	return conv.Done()
}
