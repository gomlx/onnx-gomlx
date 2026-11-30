// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"reflect"
	"slices"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/pkg/errors"
)

// BinaryOp is a GoMLX binary op function.
type BinaryOp func(lhs, rhs *Node) *Node

func init() {
	registerBinary := func(opType string, fn BinaryOp, isArithmetic bool) {
		var conv onnxgomlx.OpConverter
		if isArithmetic {
			conv = func(ctx *onnxgomlx.OpContext) *Node {
				return ConvertArithmetic(ctx.Model, ctx.Node, fn, ctx.Inputs[0], ctx.Inputs[1])
			}
		} else {
			conv = func(ctx *onnxgomlx.OpContext) *Node {
				return ConvertBinaryOp(ctx.Model, fn, ctx.Inputs[0], ctx.Inputs[1])
			}
		}
		onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, opType, onnxgomlx.OpSpec{
			Convert:    conv,
			InferShape: inferBroadcastShape,
		})
	}

	registerBinary("Add", Add, true)
	registerBinary("Sub", Sub, true)
	registerBinary("Mul", Mul, true)
	registerBinary("Div", Div, true)

	registerBinary("And", LogicalAnd, false)
	registerBinary("Or", LogicalOr, false)
	registerBinary("Xor", LogicalXor, false)
	registerBinary("BitwiseAnd", BitwiseAnd, false)
	registerBinary("BitwiseOr", BitwiseOr, false)
	registerBinary("BitwiseXor", BitwiseXor, false)
	registerBinary("Equal", Equal, false)
	registerBinary("Less", LessThan, false)
	registerBinary("LessOrEqual", LessOrEqual, false)
	registerBinary("Greater", GreaterThan, false)
	registerBinary("GreaterOrEqual", GreaterOrEqual, false)

	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Pow", onnxgomlx.OpSpec{
		Convert:    convertPow,
		InferShape: inferBroadcastShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Min", onnxgomlx.OpSpec{
		Convert:    convertMin,
		InferShape: inferBroadcastShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Max", onnxgomlx.OpSpec{
		Convert:    convertMax,
		InferShape: inferBroadcastShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Where", onnxgomlx.OpSpec{
		Convert:    convertWhere,
		InferShape: inferWhereShape,
	})

	// Shape-only registrations for ops whose converters are not yet implemented.
	for _, opType := range []string{"BitShift", "Sum", "Mean", "PRelu"} {
		onnxgomlx.RegisterShapeInferrer(onnxgomlx.DomainONNX, opType, inferBroadcastShape)
	}
}

// ConvertArithmetic handles special cases of arithmetic ops (Add, Sub, Mul, Div):
// before opset 7 an explicit axis aligns the start of rhs inside lhs.
func ConvertArithmetic(m *onnxgomlx.Model, node *protos.NodeProto, fn BinaryOp, lhs, rhs *Node) *Node {
	if onnxgomlx.GetIntAttrOr(node, "broadcast", 0) == 1 && m.GetOpsetVersion(7) < 7 && onnxgomlx.GetNodeAttr(node, "axis", false) != nil {
		axis := onnxgomlx.GetIntAttrOr(node, "axis", 0)
		if axis < 0 || axis > lhs.Rank()-rhs.Rank() {
			exceptions.Panicf("%s: invalid broadcast axis %d for ranks %d and %d", node.OpType, axis, lhs.Rank(), rhs.Rank())
		}
		trailing := lhs.Rank() - rhs.Rank() - axis
		if trailing > 0 {
			rhs = InsertAxes(rhs, slices.Repeat([]int{-1}, trailing)...)
		}
	}
	return ConvertBinaryOp(m, fn, lhs, rhs)
}

// ConvertBinaryOp applies ONNX broadcasting and dtype promotion rules before calling fn.
func ConvertBinaryOp(m *onnxgomlx.Model, fn BinaryOp, lhs, rhs *Node) *Node {
	lhs, rhs = m.CheckOrPromoteDTypes(lhs, rhs)
	operands := onnxgomlx.RuntimeBroadcast([]*Node{lhs, rhs})
	return fn(operands[0], operands[1])
}

func convertPow(ctx *onnxgomlx.OpContext) *Node {
	m := ctx.Model
	inputs := ctx.Inputs
	defaultPow := func() *Node {
		return ConvertBinaryOp(m, Pow, inputs[0], inputs[1])
	}
	exponentNode := ctx.Node.Input[1]
	exponentT, err := m.MaterializeConstantExpression(exponentNode, ctx.ConvertedOutputs)
	if err != nil || !exponentT.IsScalar() {
		return defaultPow()
	}

	exponentV := reflect.ValueOf(exponentT.Value())
	float64T := reflect.TypeFor[float64]()
	if !exponentV.CanConvert(float64T) {
		return defaultPow()
	}
	exponent := exponentV.Convert(float64T).Float()
	switch exponent {
	case 2:
		return Square(inputs[0])
	case 1:
		return inputs[0]
	case 0.5:
		x := inputs[0]
		result := Sqrt(m.ImplicitFloatPromotion(x))
		if x.DType().IsInt() {
			result = ConvertDType(result, x.DType())
		}
		return result
	case -0.5:
		x := inputs[0]
		result := Reciprocal(Sqrt(m.ImplicitFloatPromotion(x)))
		if x.DType().IsInt() {
			result = ConvertDType(result, x.DType())
		}
		return result
	case -1:
		return Reciprocal(inputs[0])
	case -2:
		return Reciprocal(Square(inputs[0]))
	default:
		return defaultPow()
	}
}

func convertMin(ctx *onnxgomlx.OpContext) *Node {
	operands := ctx.Inputs
	output := operands[0]
	for _, operand := range operands[1:] {
		output = ConvertBinaryOp(ctx.Model, Min, output, operand)
	}
	return output
}

func convertMax(ctx *onnxgomlx.OpContext) *Node {
	operands := ctx.Inputs
	output := operands[0]
	for _, operand := range operands[1:] {
		output = ConvertBinaryOp(ctx.Model, Max, output, operand)
	}
	return output
}

func convertWhere(ctx *onnxgomlx.OpContext) *Node {
	var output *Node
	err := exceptions.TryCatch[error](func() { output = onnxWhere(ctx.Model, ctx.Inputs) })
	if err != nil {
		panic(errors.WithMessagef(err, "converting node %s", ctx.Node))
	}
	return output
}

func onnxWhere(m *onnxgomlx.Model, inputs []*Node) *Node {
	cond := inputs[0]
	onTrue, onFalse := m.CheckOrPromoteDTypes(inputs[1], inputs[2])
	bcast := onnxgomlx.RuntimeBroadcast([]*Node{cond, onTrue, onFalse})
	return Where(bcast[0], bcast[1], bcast[2])
}

func inferBroadcastShape(m *onnxgomlx.Model, node *protos.NodeProto, _ string, inferInput func(string) shapes.Shape) shapes.Shape {
	if len(node.Input) < 2 {
		return shapes.Shape{}
	}
	cur := inferInput(node.Input[0])
	if cur.Dimensions == nil {
		return shapes.Shape{}
	}
	switch node.OpType {
	case "Add", "Sub", "Mul", "Div":
		if m.GetOpsetVersion(7) < 7 {
			// Legacy arithmetic broadcasts only the right operand into the left shape.
			return cur
		}
	}
	for i := 1; i < len(node.Input); i++ {
		next := inferInput(node.Input[i])
		if next.Dimensions == nil {
			return shapes.Shape{}
		}
		bDims, ok := onnxgomlx.BroadcastDimensions(cur.Dimensions, next.Dimensions)
		if !ok {
			return shapes.Shape{}
		}
		dt := cur.DType
		if dt == dtypes.InvalidDType {
			dt = next.DType
		}
		cur = shapes.Shape{DType: dt, Dimensions: bDims}
	}
	switch node.OpType {
	case "Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "And", "Or", "Xor":
		cur.DType = dtypes.Bool
	}
	return cur
}

func inferWhereShape(_ *onnxgomlx.Model, node *protos.NodeProto, _ string, inferInput func(string) shapes.Shape) shapes.Shape {
	if len(node.Input) < 3 {
		return shapes.Shape{}
	}
	condShape := inferInput(node.Input[0])
	xShape := inferInput(node.Input[1])
	yShape := inferInput(node.Input[2])
	if condShape.Dimensions == nil || xShape.Dimensions == nil || yShape.Dimensions == nil {
		return shapes.Shape{}
	}
	xyDims, ok := onnxgomlx.BroadcastDimensions(xShape.Dimensions, yShape.Dimensions)
	if !ok {
		return shapes.Shape{}
	}
	outDims, ok := onnxgomlx.BroadcastDimensions(condShape.Dimensions, xyDims)
	if !ok {
		return shapes.Shape{}
	}
	dt := xShape.DType
	if dt == dtypes.InvalidDType {
		dt = yShape.DType
	}
	return shapes.Shape{DType: dt, Dimensions: outDims}
}
