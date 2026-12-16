// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	timage "github.com/gomlx/gomlx/core/tensors/images"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "AveragePool", convertAveragePool)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "MaxPool", convertMaxPool)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "GlobalAveragePool", convertGlobalAveragePool)
}

func convertAveragePool(ctx *onnxgomlx.OpContext) *Node {
	node, inputs := ctx.Node, ctx.Inputs
	autoPad := onnxgomlx.GetStringAttrOr(node, "auto_pad", "NOTSET")
	ceilMode := onnxgomlx.GetIntAttrOr(node, "ceil_mode", 0)
	countIncludePad := onnxgomlx.GetIntAttrOr(node, "count_include_pad", 0)
	if countIncludePad != 0 {
		exceptions.Panicf("AveragePool: support for attribute 'count_include_pad' is not yet implemented")
	}
	dilations := onnxgomlx.GetIntsAttrOr(node, "dilations", nil)
	for _, dilation := range dilations {
		if dilation != 1 {
			exceptions.Panicf("AveragePool: support for non-unit dilations is not yet implemented")
		}
	}
	kernelShape := onnxgomlx.GetIntsAttrOr(node, "kernel_shape", nil)
	strides := onnxgomlx.GetIntsAttrOr(node, "strides", nil)
	pads := onnxgomlx.GetIntsAttrOr(node, "pads", nil)

	x := inputs[0]
	paddings := computeSpatialPaddings("AveragePool", x, kernelShape, strides, dilations, pads, autoPad, ceilMode)

	pool := MeanPool(x).ChannelsAxis(timage.ChannelsFirst).Strides(1)
	if kernelShape != nil {
		pool = pool.WindowPerAxis(kernelShape...)
	}
	if strides != nil {
		pool = pool.StridePerAxis(strides...)
	}
	if paddings != nil {
		pool = pool.PaddingPerDim(paddings)
	}
	return pool.Done()
}

func convertMaxPool(ctx *onnxgomlx.OpContext) *Node {
	node, inputs := ctx.Node, ctx.Inputs
	autoPad := onnxgomlx.GetStringAttrOr(node, "auto_pad", "NOTSET")
	ceilMode := onnxgomlx.GetIntAttrOr(node, "ceil_mode", 0)
	dilations := onnxgomlx.GetIntsAttrOr(node, "dilations", nil)
	storageOrder := onnxgomlx.GetIntAttrOr(node, "storage_order", 0)
	if storageOrder != 0 {
		exceptions.Panicf("MaxPool: support for attribute 'storage_order' is not yet implemented")
	}
	kernelShape := onnxgomlx.GetIntsAttrOr(node, "kernel_shape", nil)
	strides := onnxgomlx.GetIntsAttrOr(node, "strides", nil)
	pads := onnxgomlx.GetIntsAttrOr(node, "pads", nil)

	x := inputs[0]
	paddings := computeSpatialPaddings("MaxPool", x, kernelShape, strides, dilations, pads, autoPad, ceilMode)

	pool := MaxPool(x).ChannelsAxis(timage.ChannelsFirst).Strides(1)
	if kernelShape != nil {
		pool = pool.WindowPerAxis(kernelShape...)
	}
	if strides != nil {
		pool = pool.StridePerAxis(strides...)
	}
	if dilations != nil {
		pool = pool.WindowDilationPerAxis(dilations...)
	}
	if paddings != nil {
		pool = pool.PaddingPerDim(paddings)
	}
	return pool.Done()
}

func convertGlobalAveragePool(ctx *onnxgomlx.OpContext) *Node {
	x := ctx.Inputs[0]
	spatialDims := x.Rank() - 2
	window := make([]int, spatialDims)
	hasDynamicSpatial := false
	for i := range spatialDims {
		dim := x.Shape().Dim(i + 2)
		if dim < 0 {
			hasDynamicSpatial = true
			break
		}
		window[i] = dim
	}
	if hasDynamicSpatial {
		spatialAxes := make([]int, spatialDims)
		for i := range spatialAxes {
			spatialAxes[i] = i + 2
		}
		return ReduceAndKeep(x, ReduceMean, spatialAxes...)
	}
	pool := MeanPool(x).ChannelsAxis(timage.ChannelsFirst).Strides(1).WindowPerAxis(window...)
	return pool.Done()
}
