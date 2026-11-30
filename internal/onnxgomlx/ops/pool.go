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
	if autoPad != "NOTSET" {
		exceptions.Panicf("AveragePool: support for attribute 'auto_pad' (%s) is not yet implemented", autoPad)
	}
	ceilMode := onnxgomlx.GetIntAttrOr(node, "ceil_mode", 0)
	if ceilMode != 0 {
		exceptions.Panicf("AveragePool: support for attribute 'ceil_mode' is not yet implemented")
	}
	countIncludePad := onnxgomlx.GetIntAttrOr(node, "count_include_pad", 0)
	if countIncludePad != 0 {
		exceptions.Panicf("AveragePool: support for attribute 'count_include_pad' is not yet implemented")
	}
	for _, dilation := range onnxgomlx.GetIntsAttrOr(node, "dilations", nil) {
		if dilation != 1 {
			exceptions.Panicf("AveragePool: support for non-unit dilations is not yet implemented")
		}
	}
	kernelShape := onnxgomlx.GetIntsAttrOr(node, "kernel_shape", nil)
	strides := onnxgomlx.GetIntsAttrOr(node, "strides", nil)
	pads := onnxgomlx.GetIntsAttrOr(node, "pads", nil)

	x := inputs[0]

	var paddings [][2]int
	numSpatialDims := x.Rank() - 2
	if pads != nil {
		if len(pads) != 2*numSpatialDims {
			exceptions.Panicf("invalid number of padding values: %d spatial axes, got %d padding values -- expected 2 pads per axis", numSpatialDims, len(pads))
		}
		for i := range numSpatialDims {
			paddings = append(paddings, [2]int{pads[i], pads[i+numSpatialDims]})
		}
	}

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
	if autoPad != "NOTSET" {
		exceptions.Panicf("MaxPool: support for attribute 'auto_pad' (%s) is not yet implemented", autoPad)
	}
	ceilMode := onnxgomlx.GetIntAttrOr(node, "ceil_mode", 0)
	if ceilMode != 0 {
		exceptions.Panicf("MaxPool: support for attribute 'ceil_mode' is not yet implemented")
	}
	dilations := onnxgomlx.GetIntsAttrOr(node, "dilations", nil)
	storageOrder := onnxgomlx.GetIntAttrOr(node, "storage_order", 0)
	if storageOrder != 0 {
		exceptions.Panicf("MaxPool: support for attribute 'storage_order' is not yet implemented")
	}
	kernelShape := onnxgomlx.GetIntsAttrOr(node, "kernel_shape", nil)
	strides := onnxgomlx.GetIntsAttrOr(node, "strides", nil)
	pads := onnxgomlx.GetIntsAttrOr(node, "pads", nil)

	x := inputs[0]

	var paddings [][2]int
	numSpatialDims := x.Rank() - 2
	if pads != nil {
		if len(pads) != 2*numSpatialDims {
			exceptions.Panicf("invalid number of padding values: %d spatial axes, got %d padding values -- "+
				"expected 2 pads per axis", numSpatialDims, len(pads))
		}
		for i := range numSpatialDims {
			paddings = append(paddings, [2]int{pads[i], pads[i+numSpatialDims]})
		}
	}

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
	if x.Shape().IsDynamic() {
		spatialAxes := make([]int, spatialDims)
		for i := range spatialAxes {
			spatialAxes[i] = i + 2
		}
		return ReduceAndKeep(x, ReduceMean, spatialAxes...)
	}
	window := make([]int, spatialDims)
	for i := range window {
		window[i] = x.Shape().Dim(i + 2)
	}
	pool := MeanPool(x).ChannelsAxis(timage.ChannelsFirst).Strides(1).WindowPerAxis(window...)
	return pool.Done()
}
