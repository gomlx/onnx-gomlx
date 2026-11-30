// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"slices"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/pkg/errors"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Squeeze", convertSqueeze)
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Unsqueeze", onnxgomlx.OpSpec{
		Convert:    convertUnsqueeze,
		InferShape: inferUnsqueezeShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Transpose", onnxgomlx.OpSpec{
		Convert:    convertTranspose,
		InferShape: inferTransposeShape,
	})
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Concat", convertConcat)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Expand", convertExpand)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Tile", convertTile)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Trilu", convertTrilu)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "CumSum", convertCumSum)
}

func inferUnsqueezeShape(m *onnxgomlx.Model, node *protos.NodeProto, _ string, inferInput func(string) shapes.Shape) shapes.Shape {
	if len(node.Input) == 0 {
		return shapes.Shape{}
	}
	inShape := inferInput(node.Input[0])
	if inShape.Dimensions == nil {
		return shapes.Shape{}
	}
	axes := m.ExtractUnsqueezeAxes(node)
	if len(axes) == 0 {
		return shapes.Shape{}
	}
	newRank := len(inShape.Dimensions) + len(axes)
	inserted := make([]bool, newRank)
	for _, ax := range axes {
		if ax < 0 {
			ax += newRank
		}
		if ax < 0 || ax >= newRank || inserted[ax] {
			return shapes.Shape{}
		}
		inserted[ax] = true
	}
	outDims := make([]int, newRank)
	inIdx := 0
	for i := range newRank {
		if inserted[i] {
			outDims[i] = 1
		} else {
			outDims[i] = inShape.Dimensions[inIdx]
			inIdx++
		}
	}
	return shapes.Shape{DType: inShape.DType, Dimensions: outDims}
}

func inferTransposeShape(_ *onnxgomlx.Model, node *protos.NodeProto, _ string, inferInput func(string) shapes.Shape) shapes.Shape {
	if len(node.Input) == 0 {
		return shapes.Shape{}
	}
	inShape := inferInput(node.Input[0])
	if inShape.Dimensions == nil {
		return shapes.Shape{}
	}
	rank := len(inShape.Dimensions)
	perm := onnxgomlx.GetIntsAttrOr(node, "perm", nil)
	outDims := make([]int, rank)
	if len(perm) == 0 {
		for i := range rank {
			outDims[i] = inShape.Dimensions[rank-1-i]
		}
	} else {
		if len(perm) != rank {
			return shapes.Shape{}
		}
		for i, p := range perm {
			if p < 0 || p >= rank {
				return shapes.Shape{}
			}
			outDims[i] = inShape.Dimensions[p]
		}
	}
	return shapes.Shape{DType: inShape.DType, Dimensions: outDims}
}

func convertSqueeze(ctx *onnxgomlx.OpContext) *Node {
	operand := ctx.Inputs[0]
	axes := onnxgomlx.GetIntsAttrOr(ctx.Node, "axes", nil)
	if len(axes) == 0 && len(ctx.Inputs) >= 2 {
		if !ctx.Inputs[1].DType().IsInt() {
			exceptions.Panicf("axes must be integer, got %s for node %s", ctx.Inputs[1].DType(), onnxgomlx.NodeToString(ctx.Node))
		}
		axesT, err := ctx.Model.MaterializeConstantExpression(ctx.Node.Input[1], ctx.ConvertedOutputs)
		if err != nil {
			panic(errors.WithMessagef(err, "while converting 'axes' for node %s", onnxgomlx.NodeToString(ctx.Node)))
		}
		axes = onnxgomlx.TensorToInts(axesT)
	}
	if len(axes) == 0 {
		for axis, dim := range operand.Shape().Dimensions {
			if dim == 1 {
				axes = append(axes, axis)
			}
		}
	}
	return Squeeze(operand, axes...)
}

func convertUnsqueeze(ctx *onnxgomlx.OpContext) *Node {
	axes := onnxgomlx.GetIntsAttrOr(ctx.Node, "axes", nil)
	if len(axes) == 0 {
		if !ctx.Inputs[1].DType().IsInt() {
			exceptions.Panicf("axes must be integer, got %s for node %s", ctx.Inputs[1].DType(), onnxgomlx.NodeToString(ctx.Node))
		}
		axesT, err := ctx.Model.MaterializeConstantExpression(ctx.Node.Input[1], ctx.ConvertedOutputs)
		if err != nil {
			panic(errors.WithMessagef(err, "while converting 'axes' for node %s", onnxgomlx.NodeToString(ctx.Node)))
		}
		axes = onnxgomlx.TensorToInts(axesT)
	}
	return ExpandAxes(ctx.Inputs[0], axes...)
}

func convertTranspose(ctx *onnxgomlx.OpContext) *Node {
	operand := ctx.Inputs[0]
	permutations := onnxgomlx.GetIntsAttrOr(ctx.Node, "perm", nil)
	if permutations == nil {
		permutations = make([]int, operand.Rank())
		for axis := range permutations {
			permutations[axis] = operand.Rank() - axis - 1
		}
	}
	if len(permutations) != operand.Rank() {
		exceptions.Panicf("Tranpose(data=%s, perm=%v) must have one permutation value per axis of the data: %s",
			operand.Shape(), permutations, onnxgomlx.NodeToString(ctx.Node))
	}
	return TransposeAllAxes(operand, permutations...)
}

func convertConcat(ctx *onnxgomlx.OpContext) *Node {
	axis := onnxgomlx.MustGetIntAttr(ctx.Node, "axis")
	inputs := ctx.Inputs
	if ctx.Model.AllowDTypePromotionEnabled() && len(inputs) > 0 {
		target := inputs[0].DType()
		for i, n := range inputs[1:] {
			if n.DType() != target {
				inputs[i+1] = ConvertDType(n, target)
			}
		}
	}
	inputs = alignConcatOperands(inputs, axis)
	return Concatenate(inputs, axis)
}

func alignConcatOperands(inputs []*Node, concatAxis int) []*Node {
	if len(inputs) <= 1 {
		return inputs
	}
	hasDynamic := false
	for _, inp := range inputs {
		if inp.Shape().IsDynamic() {
			hasDynamic = true
			break
		}
	}
	if !hasDynamic {
		return inputs
	}
	rank := inputs[0].Rank()
	cAxis := MustAdjustAxis(concatAxis, inputs[0])
	staticDim := make([]int, rank)
	sharedDynName := make([]string, rank)
	forceRename := make([]bool, rank)
	for d := range rank {
		staticDim[d] = shapes.DynamicDim
		if d == cAxis {
			continue
		}
		for _, inp := range inputs {
			if inp.Rank() != rank {
				return inputs
			}
			dim := inp.Shape().Dim(d)
			if dim >= 0 {
				staticDim[d] = dim
			} else {
				name := inp.Shape().AxisName(d)
				if sharedDynName[d] == "" {
					sharedDynName[d] = name
				} else if u, err := shapes.UnifyAxisName(sharedDynName[d], name); err == nil {
					sharedDynName[d] = u
				} else {
					forceRename[d] = true
				}
			}
		}
		if forceRename[d] && staticDim[d] < 0 {
			sharedDynName[d] = shapes.UniqueAxisName("#onnx_concat")
		}
	}
	aligned := slices.Clone(inputs)
	for i, inp := range aligned {
		if !inp.Shape().IsDynamic() {
			continue
		}
		specs := DimensionSpecsFor(inp)
		changed := false
		for d := range rank {
			if d == cAxis || inp.Shape().Dim(d) >= 0 {
				continue
			}
			if staticDim[d] >= 0 {
				specs[d] = StaticDim(staticDim[d])
				changed = true
			} else if forceRename[d] && inp.Shape().AxisName(d) != sharedDynName[d] {
				specs[d] = NamedDynamicDim(sharedDynName[d], DimensionSize(inp, d))
				changed = true
			}
		}
		if changed {
			aligned[i] = DynamicReshape(inp, specs...)
		}
	}
	return aligned
}

func convertExpand(ctx *onnxgomlx.OpContext) *Node {
	m, convertedOutputs, node, inputs := ctx.Model, ctx.ConvertedOutputs, ctx.Node, ctx.Inputs
	operand := inputs[0]
	dimsN := inputs[1]
	if !dimsN.DType().IsInt() {
		exceptions.Panicf("input (shape) must be integer, got %s for node %s", dimsN.DType(), onnxgomlx.NodeToString(node))
	}
	if dimsN.Shape().IsDynamic() {
		return onnxgomlx.RuntimeExpand(operand, dimsN, nil, nil)
	}
	var dims []int
	if dimsN.Shape().Size() > 0 {
		dimsT, err := m.MaterializeConstantExpression(node.Input[1], convertedOutputs)
		if err != nil {
			knownDims, isKnown := reshapeTargetStaticDims(m, convertedOutputs, node.Input[1], dimsN.Shape().Dim(0))
			return onnxgomlx.RuntimeExpand(operand, dimsN, knownDims, isKnown)
		}
		dims = onnxgomlx.TensorToInts(dimsT)
		if slices.ContainsFunc(dims, func(d int) bool { return d < 0 }) {
			knownDims, isKnown := reshapeTargetStaticDims(m, convertedOutputs, node.Input[1], dimsN.Shape().Dim(0))
			return onnxgomlx.RuntimeExpand(operand, dimsN, knownDims, isKnown)
		}
	}

	if len(dims) == 0 {
		return operand
	}
	if operand.IsScalar() {
		return BroadcastToDims(operand, dims...)
	}

	if len(dims) > operand.Rank() {
		operand = ExpandLeftToRank(operand, len(dims))
	} else if len(dims) < operand.Rank() {
		newDims := make([]int, 0, operand.Rank())
		for range operand.Rank() - len(dims) {
			newDims = append(newDims, 1)
		}
		newDims = append(newDims, dims...)
		dims = newDims
	}
	if operand.Shape().IsDynamic() {
		specs := make([]DimensionSpec, len(dims))
		for ii, dim := range dims {
			if dim == 1 {
				specs[ii] = DimensionSpecFor(operand, ii)
			} else {
				specs[ii] = StaticDim(dim)
			}
		}
		return onnxgomlx.BroadcastWithSpecs(operand, specs)
	}
	for ii, dim := range dims {
		if dim == 1 {
			dims[ii] = operand.Shape().Dim(ii)
		}
	}
	return BroadcastToDims(operand, dims...)
}

func convertTile(ctx *onnxgomlx.OpContext) *Node {
	operand := ctx.Inputs[0]
	repeatsN := ctx.Inputs[1]
	if !repeatsN.DType().IsInt() {
		exceptions.Panicf("Tile(input, repeats): repeats (shape) must be integer, got %s for node %s", repeatsN.DType(), onnxgomlx.NodeToString(ctx.Node))
	}
	repeatsT, err := ctx.Model.MaterializeConstantExpression(ctx.Node.Input[1], ctx.ConvertedOutputs)
	if err != nil {
		panic(errors.WithMessagef(err, "while converting 'repeats' to a static value for node %s", onnxgomlx.NodeToString(ctx.Node)))
	}
	repeats := onnxgomlx.TensorToInts(repeatsT)
	return onnxTile(operand, repeats)
}

func onnxTile(operand *Node, repeats []int) *Node {
	if len(repeats) != operand.Rank() {
		exceptions.Panicf("Tile(input, repeats) must have len(repeats) == input.Rank(), but input.Rank()=%d, and len(repeats)=%d", operand.Rank(), len(repeats))
	}
	for _, r := range repeats {
		if r < 1 {
			exceptions.Panicf("Tile(input, repeats) must have repeats >= 1, got %v instead", repeats)
		}
	}

	insertAxes := make([]int, len(repeats))
	for ii := range insertAxes {
		insertAxes[ii] = ii
	}
	output := InsertAxes(operand, insertAxes...)

	newShape := output.Shape().Clone()
	for ii := 0; ii < newShape.Rank(); ii += 2 {
		newShape.Dimensions[ii] = repeats[ii/2]
	}
	output = BroadcastToDims(output, newShape.Dimensions...)

	newShape = operand.Shape().Clone()
	for axis := range newShape.Dimensions {
		newShape.Dimensions[axis] *= repeats[axis]
	}
	return Reshape(output, newShape.Dimensions...)
}

func convertTrilu(ctx *onnxgomlx.OpContext) *Node {
	input := ctx.Inputs[0]
	k := 0
	if len(ctx.Inputs) > 1 {
		kT, err := ctx.Model.MaterializeConstantExpression(ctx.Node.Input[1], ctx.ConvertedOutputs)
		if err != nil {
			panic(errors.WithMessagef(err, "while converting 'k' for node %s", onnxgomlx.NodeToString(ctx.Node)))
		}
		kValues := onnxgomlx.TensorToInts(kT)
		if len(kValues) != 1 {
			exceptions.Panicf("Trilu 'k' must be scalar, got shape %v", kT.Shape())
		}
		k = kValues[0]
	}

	upper := onnxgomlx.GetIntAttrOr(ctx.Node, "upper", 1)
	if upper == 1 {
		return TakeUpperTriangular(input, k)
	}
	return TakeLowerTriangular(input, k)
}

func convertCumSum(ctx *onnxgomlx.OpContext) *Node {
	operand := ctx.Inputs[0]
	exclusiveAttr := onnxgomlx.GetBoolAttrOr(ctx.Node, "exclusive", false)
	reverseAttr := onnxgomlx.GetBoolAttrOr(ctx.Node, "reverse", false)

	axisN := ctx.Inputs[1]
	if !axisN.DType().IsInt() || !axisN.IsScalar() {
		exceptions.Panicf("axis (shape) must be a scalar integer, got %s for node %s", axisN.Shape(), onnxgomlx.NodeToString(ctx.Node))
	}
	axisT, err := ctx.Model.MaterializeConstantExpression(ctx.Node.Input[1], ctx.ConvertedOutputs)
	if err != nil {
		panic(errors.WithMessagef(err, "while converting 'axis' to a static value for node %s", onnxgomlx.NodeToString(ctx.Node)))
	}
	axis := onnxgomlx.TensorToInts(axisT)[0]
	return onnxCumSum(operand, axis, exclusiveAttr, reverseAttr)
}

func onnxCumSum(operand *Node, axis int, exclusive, reverse bool) *Node {
	adjustedAxis := MustAdjustAxis(axis, operand)
	if reverse {
		operand = Reverse(operand, adjustedAxis)
	}
	output := CumSum(operand, adjustedAxis)
	if exclusive {
		output = ShiftWithScalar(output, adjustedAxis, ShiftDirRight, 1, 0)
	}
	if reverse {
		output = Reverse(output, adjustedAxis)
	}
	return output
}
