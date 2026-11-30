// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/pkg/errors"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "ScatterND", convertScatterND)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "ScatterElements", convertScatterElements)
}

// convertScatterND converts an ONNX ScatterND node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__ScatterND.html
func convertScatterND(ctx *onnxgomlx.OpContext) *Node {
	data := ctx.Inputs[0]
	indices := ctx.Inputs[1]
	updates := ctx.Inputs[2]

	reduction := onnxgomlx.GetStringAttrOr(ctx.Node, "reduction", "none")

	r := data.Rank()
	if r < 1 {
		exceptions.Panicf("ScatterND: data must have rank >= 1, got %d", r)
	}

	q := indices.Rank()
	if q < 1 {
		exceptions.Panicf("ScatterND: indices must have rank >= 1, got %d", q)
	}

	v := q + r - indices.Shape().Dimensions[len(indices.Shape().Dimensions)-1] - 1
	if updates.Rank() != v {
		exceptions.Panicf("ScatterND: updates has wrong rank")
	}

	for _, dim := range indices.Shape().Dimensions {
		if dim == 0 {
			return Identity(data)
		}
	}
	indices = normalizeNDIndices(data, indices)
	operand := Identity(data)
	var output *Node
	switch reduction {
	case "add":
		output = ScatterSum(operand, indices, updates, false, false)
	case "mul":
		exceptions.Panicf("ScatterMul has not been implemented yet")
	case "max":
		output = ScatterMax(operand, indices, updates, false, false)
	case "min":
		output = ScatterMin(operand, indices, updates, false, false)
	case "none", "":
		output = ScatterUpdate(operand, indices, updates, false, true)
	default:
		exceptions.Panicf("ScatterND: unrecognized reduction mode %q", reduction)
	}

	if output.Rank() < 1 {
		exceptions.Panicf("ScatterND: output must have rank >= 1, got rank %d", output.Rank())
	}
	return output
}

// normalizeNDIndices converts ONNX negative coordinate tuples for GatherND and ScatterND.
func normalizeNDIndices(data, indices *Node) *Node {
	for _, dim := range indices.Shape().Dimensions {
		if dim == 0 {
			return indices
		}
	}
	indexDepth := indices.Shape().Dimensions[indices.Rank()-1]
	axisSizes := make([]*Node, indexDepth)
	for axis := range axisSizes {
		axisSizes[axis] = ConvertDType(DimensionSize(data, axis), indices.DType())
	}
	isNegative := LessThan(indices, ScalarZero(indices.Graph(), indices.DType()))
	sizes := ExpandLeftToRank(Stack(axisSizes, 0), indices.Rank())
	return Where(isNegative, Add(indices, sizes), indices)
}

// convertScatterElements converts an ONNX ScatterElements node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__ScatterElements.html
func convertScatterElements(ctx *onnxgomlx.OpContext) *Node {
	data, indices, updates := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2]
	axis := onnxgomlx.GetIntAttrOr(ctx.Node, "axis", 0)
	reduction := onnxgomlx.GetStringAttrOr(ctx.Node, "reduction", "none")
	if data.Rank() < 1 {
		exceptions.Panicf("ScatterElements: data must have rank >= 1, got shape %s in %s", data.Shape(), onnxgomlx.NodeToString(ctx.Node))
	}
	scatterAxis := MustAdjustAxis(axis, data)
	var output *Node
	err := exceptions.TryCatch[error](func() { output = onnxScatterElements(data, indices, updates, scatterAxis, reduction) })
	if err != nil {
		panic(errors.WithMessagef(err, "converting node %s", onnxgomlx.NodeToString(ctx.Node)))
	}
	return output
}

func onnxScatterElements(data, indices, updates *Node, scatterAxis int, reduction string) *Node {
	rank := data.Rank()
	if indices.Rank() != rank || updates.Rank() != rank {
		exceptions.Panicf("ScatterElements(data=%s, indices=%s, updates=%s): data, indices, and updates must have the same rank",
			data.Shape(), indices.Shape(), updates.Shape())
	}
	if !indices.DType().IsInt() {
		exceptions.Panicf("ScatterElements: indices must be integers, got %s", indices.Shape())
	}
	if data.DType() != updates.DType() {
		exceptions.Panicf("ScatterElements: data (%s) and updates (%s) must have the same dtype", data.Shape(), updates.Shape())
	}
	for axis, iDim := range indices.Shape().Dimensions {
		uDim := updates.Shape().Dim(axis)
		if iDim >= 0 && uDim >= 0 && iDim != uDim {
			exceptions.Panicf("ScatterElements(data=%s, indices=%s, updates=%s): indices and updates must have the same dimensions",
				data.Shape(), indices.Shape(), updates.Shape())
		}
		dDim := data.Shape().Dim(axis)
		if axis != scatterAxis && iDim >= 0 && dDim >= 0 && iDim > dDim {
			exceptions.Panicf("ScatterElements(data=%s, indices=%s, axis=%d): indices dimension on axis #%d is larger than data's",
				data.Shape(), indices.Shape(), scatterAxis, axis)
		}
	}
	if slices.Contains(indices.Shape().Dimensions, 0) || slices.Contains(updates.Shape().Dimensions, 0) {
		return Identity(data)
	}
	if data.DType() == dtypes.Bool {
		output := onnxScatterElements(ConvertDType(data, dtypes.Int32), indices, ConvertDType(updates, dtypes.Int32),
			scatterAxis, reduction)
		return ConvertDType(output, dtypes.Bool)
	}

	normalizedIndices := NormalizeNegativeIndicesForAxis(data, indices, scatterAxis)
	if reduction == "mul" {
		return onnxScatterElementsMul(data, normalizedIndices, updates, scatterAxis)
	}

	g := data.Graph()
	var fullIndices, flatUpdates *Node
	if !indices.Shape().IsDynamic() && !updates.Shape().IsDynamic() {
		indicesSize := indices.Shape().Size()
		iotaShape := shapes.Make(indices.DType(), indices.Shape().Dimensions...)
		fullIndicesParts := make([]*Node, 0, rank)
		for axis := range rank {
			var part *Node
			if axis == scatterAxis {
				part = normalizedIndices
			} else {
				part = Iota(g, iotaShape, axis)
			}
			fullIndicesParts = append(fullIndicesParts, Reshape(part, indicesSize, 1))
		}
		fullIndices = Concatenate(fullIndicesParts, -1)
		flatUpdates = Reshape(updates, indicesSize)
	} else {
		specs := DimensionSpecsFor(indices)
		parts := make([]*Node, rank)
		for axis := range rank {
			if axis == scatterAxis {
				parts[axis] = DynamicReshape(normalizedIndices, specs...)
			} else {
				parts[axis] = DynamicIota(g, indices.DType(), axis, specs...)
			}
		}
		coordGrid := Stack(parts, -1)
		flatCount := ReduceMultiply(DynamicShape(indices))
		flatSpec := NamedDynamicDim(shapes.UniqueAxisName("#onnx_scatter_elem"), flatCount)
		fullIndices = DynamicReshape(coordGrid, flatSpec, StaticDim(rank))
		flatUpdates = DynamicReshape(updates, flatSpec)
	}

	switch reduction {
	case "none", "":
		return ScatterUpdate(data, fullIndices, flatUpdates, false, true)
	case "add":
		return ScatterSum(data, fullIndices, flatUpdates, false, false)
	case "max":
		return ScatterMax(data, fullIndices, flatUpdates, false, false)
	case "min":
		return ScatterMin(data, fullIndices, flatUpdates, false, false)
	default:
		exceptions.Panicf("ScatterElements: unknown reduction %q", reduction)
		return nil
	}
}

func onnxScatterElementsMul(data, normalizedIndices, updates *Node, scatterAxis int) *Node {
	g := data.Graph()
	rank := data.Rank()
	dtype := data.DType()
	axisDim := data.Shape().Dim(scatterAxis)
	indicesDims := normalizedIndices.Shape().Dimensions

	maskDims := append(slices.Clone(indicesDims), axisDim)
	targets := BroadcastToDims(ExpandAxes(normalizedIndices, -1), maskDims...)
	positions := Iota(g, shapes.Make(normalizedIndices.DType(), maskDims...), rank)
	oneHot := Equal(targets, positions)
	factors := Where(oneHot, BroadcastToDims(ExpandAxes(updates, -1), maskDims...), ScalarOne(g, dtype))

	products := ReduceMultiply(factors, scatterAxis)

	permutation := make([]int, rank)
	for axis := range rank {
		switch {
		case axis < scatterAxis:
			permutation[axis] = axis
		case axis == scatterAxis:
			permutation[axis] = rank - 1
		default:
			permutation[axis] = axis - 1
		}
	}
	products = TransposeAllAxes(products, permutation...)

	padding := make([]compute.PadAxis, rank)
	needsPadding := false
	for axis := range rank {
		if diff := data.Shape().Dim(axis) - products.Shape().Dim(axis); diff > 0 {
			padding[axis].End = diff
			needsPadding = true
		}
	}
	if needsPadding {
		products = Pad(products, ScalarOne(g, dtype), padding...)
	}
	return Mul(data, products)
}
