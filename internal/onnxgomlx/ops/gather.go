// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"slices"

	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/pkg/errors"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Gather", convertGather)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "GatherND", convertGatherND)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "GatherElements", convertGatherElements)
}

// convertGather converts an ONNX Gather node to a GoMLX node.
// When gathering statically known dimensions from a Shape(x) node via constant indices,
// it folds directly to a GoMLX Constant node even if other axes of x are dynamic.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Gather.html
func convertGather(ctx *onnxgomlx.OpContext) *Node {
	if _, constT, hasDynamic, handled := ctx.Model.InspectGatherFromShape(ctx.Node, ctx.ConvertedOutputs); handled && !hasDynamic && constT != nil {
		defer constT.FinalizeAll()
		return ConstTensor(ctx.Inputs[0].Graph(), constT)
	}
	axis := onnxgomlx.GetIntAttrOr(ctx.Node, "axis", 0)
	gatherAxis := MustAdjustAxis(axis, ctx.Inputs[0])
	if gatherAxis >= ctx.Inputs[0].Rank() || gatherAxis < 0 {
		exceptions.Panicf("Gather(data, indices, axis=%d), axis within d.Rank()=%d range", axis, ctx.Inputs[0].Rank())
	}
	return ONNXGather(ctx.Inputs[0], ctx.Inputs[1], gatherAxis)
}

// NormalizeNegativeIndicesForAxis converts negative indices to positive ones by adding data's size along axis.
// ONNX allows negative indices where -1 means the last element, -2 the second-to-last, etc.
func NormalizeNegativeIndicesForAxis(data, indices *Node, axis int) *Node {
	g := indices.Graph()
	zero := ScalarZero(g, indices.DType())
	var axisSizeNode *Node
	if axisSize := data.Shape().Dim(axis); axisSize >= 0 {
		axisSizeNode = Scalar(g, indices.DType(), axisSize)
	} else {
		axisSizeNode = ConvertDType(DimensionSize(data, axis), indices.DType())
	}
	isNegative := LessThan(indices, zero)
	return Where(isNegative, Add(indices, axisSizeNode), indices)
}

// ONNXGather implements ONNX Gather along gatherAxis (already adjusted to [0, data.Rank())).
func ONNXGather(data, indices *Node, gatherAxis int) *Node {
	normalizedIndices := NormalizeNegativeIndicesForAxis(data, indices, gatherAxis)

	expandedIndices := ExpandAxes(normalizedIndices, -1)
	if gatherAxis == 0 {
		return Gather(data, expandedIndices)
	}

	axesPermutation := make([]int, data.Rank())
	for axis := range axesPermutation {
		if axis == 0 {
			axesPermutation[axis] = gatherAxis
		} else if axis <= gatherAxis {
			axesPermutation[axis] = axis - 1
		} else {
			axesPermutation[axis] = axis
		}
	}
	transposedData := TransposeAllAxes(data, axesPermutation...)
	transposed := Gather(transposedData, expandedIndices)

	axesPermutation = make([]int, transposed.Rank())
	for axis := range axesPermutation {
		if axis < gatherAxis {
			axesPermutation[axis] = indices.Rank() + axis
		} else if axis < gatherAxis+indices.Rank() {
			axesPermutation[axis] = axis - gatherAxis
		} else {
			axesPermutation[axis] = axis
		}
	}
	return TransposeAllAxes(transposed, axesPermutation...)
}

// convertGatherND converts an ONNX GatherND node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__GatherND.html
func convertGatherND(ctx *onnxgomlx.OpContext) *Node {
	data := ctx.Inputs[0]
	indices := ctx.Inputs[1]

	batchDims := onnxgomlx.GetIntAttrOr(ctx.Node, "batch_dims", 0)

	r := data.Rank()
	q := indices.Rank()

	if r < 1 {
		exceptions.Panicf("GatherND: data must have rank >= 1, got %d", r)
	}
	if q < 1 {
		exceptions.Panicf("GatherND: indices must have rank >= 1, got %d", q)
	}

	indicesShape := indices.Shape()
	indexDepth := indicesShape.Dim(q - 1)

	if indexDepth > r-batchDims {
		exceptions.Panicf("GatherND: indices.shape[-1] (%d) must be <= data.rank - batch_dims (%d - %d = %d)",
			indexDepth, r, batchDims, r-batchDims)
	}

	var output *Node
	err := exceptions.TryCatch[error](func() { output = onnxGatherND(data, indices, batchDims) })
	if err != nil {
		panic(errors.WithMessagef(err, "converting node %s", ctx.Node))
	}
	return output
}

func onnxGatherND(data, indices *Node, batchDims int) *Node {
	if batchDims != 0 {
		exceptions.Panicf("GatherND: batch_dims=%d not yet supported (only batch_dims=0 is implemented)", batchDims)
	}
	indices = normalizeNDIndices(data, indices)
	return Gather(data, indices)
}

// convertGatherElements converts an ONNX GatherElements node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__GatherElements.html
func convertGatherElements(ctx *onnxgomlx.OpContext) *Node {
	axis := onnxgomlx.GetIntAttrOr(ctx.Node, "axis", 0)
	gatherAxis := MustAdjustAxis(axis, ctx.Inputs[0])
	if gatherAxis >= ctx.Inputs[0].Rank() || gatherAxis < 0 {
		exceptions.Panicf("Gather(data, indices, axis=%d), axis within d.Rank()=%d range", axis, ctx.Inputs[0].Rank())
	}
	if ctx.Inputs[0].Rank() != ctx.Inputs[1].Rank() {
		exceptions.Panicf("Gather(data=%s, indices=%s, axis=%d): data and indices must have the same rank", ctx.Inputs[0].Shape(), ctx.Inputs[1].Shape(), axis)
	}
	var output *Node
	err := exceptions.TryCatch[error](func() { output = onnxGatherElements(ctx.Inputs[0], ctx.Inputs[1], gatherAxis) })
	if err != nil {
		panic(errors.WithMessagef(err, "converting node %s", ctx.Node))
	}
	return output
}

func onnxGatherElements(data *Node, indices *Node, gatherAxis int) *Node {
	indicesDims := indices.Shape().Dimensions
	for axis, dim := range indicesDims {
		dDim := data.Shape().Dim(axis)
		if axis != gatherAxis && dim >= 0 && dDim >= 0 && dim > dDim {
			exceptions.Panicf("GatherElements(data=%s, indices=%s, gatherAxis=%d): indices dimension on axis #%d (%d) exceeds data (%d)",
				data.Shape(), indices.Shape(), gatherAxis, axis, dim, dDim)
		}
	}
	if slices.Contains(indicesDims, 0) {
		if indices.Shape().IsDynamic() {
			return DynamicBroadcastInDim(ScalarZero(data.Graph(), data.DType()), nil, DimensionSpecsFor(indices)...)
		}
		return BroadcastToDims(ScalarZero(data.Graph(), data.DType()), indicesDims...)
	}

	normalizedIndices := NormalizeNegativeIndicesForAxis(data, indices, gatherAxis)

	specs := DimensionSpecsFor(indices)
	parts := make([]*Node, data.Rank())
	g := data.Graph()
	for axis := range data.Rank() {
		if axis == gatherAxis {
			parts[axis] = DynamicReshape(normalizedIndices, specs...)
		} else {
			parts[axis] = DynamicIota(g, indices.DType(), axis, specs...)
		}
	}
	fullIndices := Stack(parts, -1)
	return Gather(data, fullIndices)
}
