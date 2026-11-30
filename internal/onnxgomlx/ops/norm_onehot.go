// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/nn"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/pkg/errors"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "BatchNormalization", convertBatchNormalization)
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "InstanceNormalization", onnxgomlx.OpSpec{
		Convert:    convertInstanceNormalization,
		InferShape: inferSameShape,
	})
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "LayerNormalization", convertLayerNormalization)
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "OneHot", onnxgomlx.OpSpec{
		Convert:    convertOneHot,
		InferShape: inferOneHotShape,
	})
}

func inferOneHotShape(m *onnxgomlx.Model, node *protos.NodeProto, _ string, inferInput func(string) shapes.Shape) shapes.Shape {
	if len(node.Input) < 3 {
		return shapes.Shape{}
	}
	indShape := inferInput(node.Input[0])
	valShape := inferInput(node.Input[2])
	if indShape.Dimensions == nil {
		return shapes.Shape{}
	}
	depthVal := shapes.DynamicDim
	if depthInts := m.ExtractScalarOrInts(node.Input[1]); len(depthInts) == 1 && depthInts[0] > 0 {
		depthVal = depthInts[0]
	}
	outRank := len(indShape.Dimensions) + 1
	axis := onnxgomlx.GetIntAttrOr(node, "axis", -1)
	if axis < 0 {
		axis += outRank
	}
	if axis < 0 || axis >= outRank {
		return shapes.Shape{}
	}
	outDims := make([]int, 0, outRank)
	for i := range outRank {
		if i == axis {
			outDims = append(outDims, depthVal)
		}
		if i < len(indShape.Dimensions) {
			outDims = append(outDims, indShape.Dimensions[i])
		}
	}
	return shapes.Shape{DType: valShape.DType, Dimensions: outDims}
}

func convertBatchNormalization(ctx *onnxgomlx.OpContext) *Node {
	x := ctx.Inputs[0]
	scale := ctx.Inputs[1]
	bias := ctx.Inputs[2]
	mean := ctx.Inputs[3]
	variance := ctx.Inputs[4]

	epsilon := onnxgomlx.GetFloatAttrOr(ctx.Node, "epsilon", 1e-5)
	momentum := onnxgomlx.GetFloatAttrOr(ctx.Node, "momentum", 0.9)
	if momentum != 0.9 {
		exceptions.Panicf("BatchNormalization: support for attribute 'momentum' is not yet implemented")
	}
	trainingMode := onnxgomlx.GetIntAttrOr(ctx.Node, "training_mode", 0)
	if trainingMode != 0 {
		exceptions.Panicf("BatchNormalization: support for attribute 'training_mode' is not yet implemented")
	}

	inputRank := x.Rank()
	if scale.Rank() == 1 && inputRank >= 2 {
		c := scale.Shape().Dim(0)
		shape := make([]int, inputRank)
		shape[0] = 1
		shape[1] = c
		for i := 2; i < inputRank; i++ {
			shape[i] = 1
		}
		scale = Reshape(scale, shape...)
		bias = Reshape(bias, shape...)
		mean = Reshape(mean, shape...)
		variance = Reshape(variance, shape...)
	}
	normed := Div(Sub(x, mean), Sqrt(Add(variance, Scalar(x.Graph(), variance.DType(), epsilon))))
	return Add(Mul(normed, scale), bias)
}

func convertInstanceNormalization(ctx *onnxgomlx.OpContext) *Node {
	node, inputs := ctx.Node, ctx.Inputs
	if len(inputs) < 3 {
		exceptions.Panicf("InstanceNormalization requires X, scale, and B inputs in %s", onnxgomlx.NodeToString(node))
	}
	x, scale, bias := inputs[0], inputs[1], inputs[2]
	if x.Rank() < 3 {
		exceptions.Panicf("InstanceNormalization expects rank >= 3, got %s in %s", x.Shape(), onnxgomlx.NodeToString(node))
	}
	if scale.Rank() != 1 || bias.Rank() != 1 || scale.Shape().Dim(0) <= 0 || scale.Shape().Dim(0) != bias.Shape().Dim(0) {
		exceptions.Panicf("InstanceNormalization scale (%s) and B (%s) must be matching static 1D tensors in %s",
			scale.Shape(), bias.Shape(), onnxgomlx.NodeToString(node))
	}
	channels := scale.Shape().Dim(0)
	if x.Shape().Dim(1) == shapes.DynamicDim {
		specs := DimensionSpecsFor(x)
		specs[1] = StaticDim(channels)
		x = DynamicReshape(x, specs...)
	} else if x.Shape().Dim(1) != channels {
		exceptions.Panicf("InstanceNormalization channel mismatch: X has %d channels, scale has %d in %s",
			x.Shape().Dim(1), channels, onnxgomlx.NodeToString(node))
	}

	spatialAxes := make([]int, x.Rank()-2)
	paramDims := make([]int, x.Rank())
	paramDims[0] = 1
	paramDims[1] = channels
	for i := range spatialAxes {
		spatialAxes[i] = i + 2
		paramDims[i+2] = 1
	}

	epsilon := float64(onnxgomlx.GetFloatAttrOr(node, "epsilon", 1e-5))
	normalized := nn.LayerNorm(x, spatialAxes, epsilon, nil, nil, nil)

	if scale.DType() != x.DType() {
		scale = ConvertDType(scale, x.DType())
	}
	if bias.DType() != x.DType() {
		bias = ConvertDType(bias, x.DType())
	}
	scale = Reshape(scale, paramDims...)
	bias = Reshape(bias, paramDims...)
	return Add(Mul(normalized, scale), bias)
}

func convertLayerNormalization(ctx *onnxgomlx.OpContext) *Node {
	x := ctx.Inputs[0]
	scale := ctx.Inputs[1]
	var bias *Node
	if len(ctx.Inputs) > 2 {
		bias = ctx.Inputs[2]
	}

	axis := onnxgomlx.GetIntAttrOr(ctx.Node, "axis", -1)
	epsilon := onnxgomlx.GetFloatAttrOr(ctx.Node, "epsilon", 1e-5)

	inputRank := x.Rank()
	if axis < 0 {
		axis = inputRank + axis
	}

	axes := make([]int, inputRank-axis)
	for i := range axes {
		axes[i] = axis + i
	}

	return nn.LayerNorm(x, axes, float64(epsilon), scale, bias, nil)
}

func convertOneHot(ctx *onnxgomlx.OpContext) *Node {
	m, convertedOutputs, node, inputs := ctx.Model, ctx.ConvertedOutputs, ctx.Node, ctx.Inputs
	if len(inputs) < 3 {
		exceptions.Panicf("OneHot requires indices, depth, and values inputs in %s", onnxgomlx.NodeToString(node))
	}
	indices, values := inputs[0], inputs[2]
	depthT, err := m.MaterializeConstantExpression(node.Input[1], convertedOutputs)
	if err != nil {
		panic(errors.WithMessagef(err, "OneHot requires constant depth in %s", onnxgomlx.NodeToString(node)))
	}
	depthValues := onnxgomlx.TensorToInts(depthT)
	if len(depthValues) != 1 || depthValues[0] <= 0 {
		exceptions.Panicf("OneHot depth must be a positive scalar, got %v in %s", depthValues, onnxgomlx.NodeToString(node))
	}
	depth := depthValues[0]
	if values.Rank() != 1 || values.Shape().Dim(0) != 2 {
		exceptions.Panicf("OneHot values must have shape [2], got %s in %s", values.Shape(), onnxgomlx.NodeToString(node))
	}

	outRank := indices.Rank() + 1
	axis := onnxgomlx.GetIntAttrOr(node, "axis", -1)
	if axis < 0 {
		axis += outRank
	}
	if axis < 0 || axis >= outRank {
		exceptions.Panicf("OneHot axis %d out of range for output rank %d in %s", axis, outRank, onnxgomlx.NodeToString(node))
	}

	if !indices.DType().IsInt() {
		indices = ConvertDType(indices, dtypes.Int64)
	}
	zero := ScalarZero(indices.Graph(), indices.DType())
	indices = Where(LessThan(indices, zero), AddScalar(indices, depth), indices)

	mask := OneHot(indices, depth, dtypes.Bool)
	off := Reshape(Slice(values, AxisRange(0, 1)))
	on := Reshape(Slice(values, AxisRange(1, 2)))
	result := Where(mask, on, off)
	if axis == outRank-1 {
		return result
	}
	perm := make([]int, 0, outRank)
	for i := range indices.Rank() {
		if i == axis {
			perm = append(perm, outRank-1)
		}
		perm = append(perm, i)
	}
	return TransposeAllAxes(result, perm...)
}
