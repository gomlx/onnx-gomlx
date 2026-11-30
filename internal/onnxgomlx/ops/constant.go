// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/pkg/errors"
)

func init() {
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Constant", onnxgomlx.OpSpec{
		Convert: convertConstant,
		InferShape: func(_ *onnxgomlx.Model, node *protos.NodeProto, _ string, _ func(string) shapes.Shape) shapes.Shape {
			return onnxgomlx.ShapeFromConstantNode(node)
		},
	})
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "ConstantOfShape", convertConstantOfShape)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Range", convertRange)
}

// convertConstant converts an ONNX Constant node to a GoMLX node.
func convertConstant(ctx *onnxgomlx.OpContext) *Node {
	m, node, g := ctx.Model, ctx.Node, ctx.Graph
	for _, attr := range node.Attribute {
		switch attr.Name {
		case "value_float":
			onnxgomlx.AssertNodeAttrType(node, attr, protos.AttributeProto_FLOAT)
			return Const(g, attr.F)
		case "value_floats":
			onnxgomlx.AssertNodeAttrType(node, attr, protos.AttributeProto_FLOATS)
			return Const(g, tensors.FromFlatDataAndDimensions(attr.Floats, len(attr.Floats)))
		case "value_int":
			onnxgomlx.AssertNodeAttrType(node, attr, protos.AttributeProto_INT)
			return Const(g, attr.I)
		case "value_ints":
			onnxgomlx.AssertNodeAttrType(node, attr, protos.AttributeProto_INTS)
			return Const(g, tensors.FromFlatDataAndDimensions(attr.Ints, len(attr.Ints)))
		}
	}
	valueAttr := onnxgomlx.GetNodeAttr(node, "value", true)
	if valueAttr == nil {
		panic(errors.Errorf("'value' attribute for ONNX node %s is nil!?", onnxgomlx.NodeToString(node)))
	}
	onnxgomlx.AssertNodeAttrType(node, valueAttr, protos.AttributeProto_TENSOR)
	if valueAttr.T == nil {
		panic(errors.Errorf("TENSOR attribute for ONNX node %s is nil!?", onnxgomlx.NodeToString(node)))
	}
	tensor, err := onnxgomlx.ONNXTensorToGoMLX(m.Backend, valueAttr.T, m.GetExternalDataReader())
	if err != nil {
		err = errors.WithMessagef(err, "while converting ONNX %s", onnxgomlx.NodeToString(node))
		panic(err)
	}
	return Const(g, tensor)
}

// convertConstantOfShape converts an ONNX ConstantOfShape node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__ConstantOfShape.html
func convertConstantOfShape(ctx *onnxgomlx.OpContext) *Node {
	m, convertedOutputs, node, inputs := ctx.Model, ctx.ConvertedOutputs, ctx.Node, ctx.Inputs
	g := inputs[0].Graph()

	var valueN *Node
	valueAttr := onnxgomlx.GetNodeAttr(node, "value", false)
	if valueAttr != nil {
		onnxgomlx.AssertNodeAttrType(node, valueAttr, protos.AttributeProto_TENSOR)
		tensor, err := onnxgomlx.ONNXTensorToGoMLX(m.Backend, valueAttr.T, m.GetExternalDataReader())
		if err != nil {
			err = errors.WithMessagef(err, "while converting ONNX %s", onnxgomlx.NodeToString(node))
			panic(err)
		}
		if tensor.Size() != 1 {
			exceptions.Panicf("ConstantOfShape 'value' attribute must have 1 element, got shape %s in %s",
				tensor.Shape(), onnxgomlx.NodeToString(node))
		}
		valueN = Reshape(Const(g, tensor))
	} else {
		// Default per ONNX spec: scalar float32 zero
		valueN = Scalar(g, dtypes.Float32, 0)
	}

	dimsN := inputs[0]
	if !dimsN.DType().IsInt() {
		exceptions.Panicf("input (shape) must be integer, got %s for node %s", dimsN.DType(), onnxgomlx.NodeToString(node))
	}
	if dimsN.Shape().IsDynamic() {
		return onnxgomlx.RuntimeConstantOfShape(valueN, dimsN, nil, nil)
	}
	if dimsN.Shape().Size() == 0 {
		return valueN
	}
	dimsT, err := m.MaterializeConstantExpression(node.Input[0], convertedOutputs)
	if err != nil {
		knownDims, isKnown := reshapeTargetStaticDims(m, convertedOutputs, node.Input[0], dimsN.Shape().Dim(0))
		return onnxgomlx.RuntimeConstantOfShape(valueN, dimsN, knownDims, isKnown)
	}
	dims := onnxgomlx.TensorToInts(dimsT)
	if slices.ContainsFunc(dims, func(d int) bool { return d < 0 }) {
		knownDims, isKnown := reshapeTargetStaticDims(m, convertedOutputs, node.Input[0], dimsN.Shape().Dim(0))
		return onnxgomlx.RuntimeConstantOfShape(valueN, dimsN, knownDims, isKnown)
	}
	return BroadcastToDims(valueN, dims...)
}

// convertRange converts an ONNX Range node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Range.html
func convertRange(ctx *onnxgomlx.OpContext) *Node {
	m, convertedOutputs, node, inputs := ctx.Model, ctx.ConvertedOutputs, ctx.Node, ctx.Inputs
	startN, limitN, deltaN := inputs[0], inputs[1], inputs[2]
	if startN.DType() != limitN.DType() || deltaN.DType() != limitN.DType() ||
		!startN.IsScalar() || !limitN.IsScalar() || !deltaN.IsScalar() {
		exceptions.Panicf("Range(scalar, limit, delta) all operands must have same scalar dtypes, got %s, %s, %s instead",
			startN.Shape(), limitN.Shape(), deltaN.Shape())
	}
	startT, errStart := m.MaterializeConstantExpression(node.Input[0], convertedOutputs)
	limitT, errLimit := m.MaterializeConstantExpression(node.Input[1], convertedOutputs)
	deltaT, errDelta := m.MaterializeConstantExpression(node.Input[2], convertedOutputs)
	if errStart != nil || errLimit != nil || errDelta != nil {
		return runtimeRange(startN, limitN, deltaN)
	}

	count := max(rangeCount(startN.Graph().Backend(), startT, limitT, deltaT), 0)
	g := startN.Graph()
	dtype := startN.DType()

	output := Iota(g, shapes.Make(dtype, count), 0)
	output = Add(Mul(output, deltaN), startN)
	return output
}

func runtimeRange(startN, limitN, deltaN *Node) *Node {
	g := startN.Graph()
	dtype := startN.DType()
	amount := ConvertDType(Sub(limitN, startN), dtypes.Float64)
	step := ConvertDType(deltaN, dtypes.Float64)
	count := ConvertDType(MaxScalar(Ceil(Div(amount, step)), 0), dtypes.Int64)
	indices := DynamicIota(g, dtype, 0, NamedDynamicDim(shapes.UniqueAxisName("#onnx_range"), count))
	return Add(Mul(indices, deltaN), startN)
}

func rangeCount(backend compute.Backend, start, limit, delta *tensors.Tensor) int {
	count := MustExecOnce(backend, func(start, limit, delta *Node) *Node {
		amount := Sub(limit, start)
		var count *Node
		if start.DType().IsFloat() {
			count = Ceil(Div(amount, delta))
		} else {
			amountFloat := ConvertDType(amount, dtypes.Float64)
			deltaFloat := ConvertDType(delta, dtypes.Float64)
			count = Ceil(Div(amountFloat, deltaFloat))
		}
		return ConvertDType(count, dtypes.Int64)
	}, start, limit, delta)

	result := int(tensors.ToScalar[int64](count))
	count.FinalizeAll()
	return result
}
