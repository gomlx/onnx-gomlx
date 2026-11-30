// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/pkg/errors"
)

func init() {
	registerFloatUnary := func(opType string, fn func(*Node) *Node) {
		onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, opType, onnxgomlx.OpSpec{
			Convert: func(ctx *onnxgomlx.OpContext) *Node {
				return fn(ctx.Model.ImplicitFloatPromotion(ctx.Inputs[0]))
			},
			InferShape: inferSameShape,
		})
	}
	registerUnary := func(opType string, fn func(*Node) *Node) {
		onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, opType, onnxgomlx.OpSpec{
			Convert: func(ctx *onnxgomlx.OpContext) *Node {
				return fn(ctx.Inputs[0])
			},
			InferShape: inferSameShape,
		})
	}

	registerFloatUnary("Sqrt", Sqrt)
	registerFloatUnary("Exp", Exp)
	registerFloatUnary("Log", Log)
	registerFloatUnary("Erf", Erf)
	registerFloatUnary("Sin", Sin)
	registerFloatUnary("Cos", Cos)
	registerFloatUnary("Asinh", Asinh)
	registerFloatUnary("Sinh", Sinh)
	registerFloatUnary("Softplus", onnxSoftplus)
	registerFloatUnary("Reciprocal", Inverse)

	registerUnary("Abs", Abs)
	registerUnary("Neg", Neg)
	registerUnary("Sign", Sign)
	registerUnary("Identity", Identity)
	registerUnary("Not", LogicalNot)
	registerUnary("BitwiseNot", BitwiseNot)

	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Ceil", onnxgomlx.OpSpec{
		Convert: func(ctx *onnxgomlx.OpContext) *Node {
			if ctx.Inputs[0].DType().IsInt() {
				return Identity(ctx.Inputs[0])
			}
			return Ceil(ctx.Inputs[0])
		},
		InferShape: inferSameShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Floor", onnxgomlx.OpSpec{
		Convert: func(ctx *onnxgomlx.OpContext) *Node {
			if ctx.Inputs[0].DType().IsInt() {
				return Identity(ctx.Inputs[0])
			}
			return Floor(ctx.Inputs[0])
		},
		InferShape: inferSameShape,
	})
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "IsNaN", func(ctx *onnxgomlx.OpContext) *Node {
		return IsNaN(ctx.Inputs[0])
	})
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "IsInf", convertIsInf)
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Cast", onnxgomlx.OpSpec{
		Convert:    convertCast,
		InferShape: inferCastShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Softmax", onnxgomlx.OpSpec{
		Convert:    convertSoftmax,
		InferShape: inferSameShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "LogSoftmax", onnxgomlx.OpSpec{
		Convert:    convertLogSoftmax,
		InferShape: inferSameShape,
	})

	// Shape-only registrations for shape-preserving unary ops without converters yet.
	for _, opType := range []string{
		"Celu", "Softsign", "Round", "Tan", "Asin", "Acos", "Atan", "Cosh", "Acosh", "Atanh",
	} {
		onnxgomlx.RegisterShapeInferrer(onnxgomlx.DomainONNX, opType, inferSameShape)
	}
}

// inferSameShape preserves input shape and dtype for elementwise unary ops.
func inferSameShape(_ *onnxgomlx.Model, node *protos.NodeProto, _ string, inferInput func(string) shapes.Shape) shapes.Shape {
	if len(node.Input) == 0 {
		return shapes.Shape{}
	}
	inShape := inferInput(node.Input[0])
	if inShape.Dimensions == nil {
		return shapes.Shape{}
	}
	outDims := make([]int, len(inShape.Dimensions))
	copy(outDims, inShape.Dimensions)
	return shapes.Shape{DType: inShape.DType, Dimensions: outDims}
}

func inferCastShape(_ *onnxgomlx.Model, node *protos.NodeProto, _ string, inferInput func(string) shapes.Shape) shapes.Shape {
	if len(node.Input) == 0 {
		return shapes.Shape{}
	}
	inShape := inferInput(node.Input[0])
	if inShape.Dimensions == nil {
		return shapes.Shape{}
	}
	outDims := make([]int, len(inShape.Dimensions))
	copy(outDims, inShape.Dimensions)
	dt := inShape.DType
	if toAttr := onnxgomlx.GetIntAttrOr(node, "to", 0); toAttr != 0 {
		if castDT, err := onnxgomlx.DTypeForONNX(protos.TensorProto_DataType(toAttr)); err == nil {
			dt = castDT
		}
	}
	return shapes.Shape{DType: dt, Dimensions: outDims}
}

// onnxSoftplus implements the ONNX Softplus operator (log(exp(x) + 1)) in a numerically safe way:
//
//	softplus(x) = max(x, 0) + log1p(exp(-|x|))
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Softplus.html
func onnxSoftplus(x *Node) *Node {
	zero := ScalarZero(x.Graph(), x.DType())
	return Add(Max(x, zero), Log1p(Exp(Neg(Abs(x)))))
}

// convertIsInf converts an ONNX IsInf node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__IsInf.html
func convertIsInf(ctx *onnxgomlx.OpContext) *Node {
	detectPositive := onnxgomlx.GetIntAttrOr(ctx.Node, "detect_positive", 1) != 0
	detectNegative := onnxgomlx.GetIntAttrOr(ctx.Node, "detect_negative", 1) != 0
	return onnxIsInf(ctx.Inputs[0], detectPositive, detectNegative)
}

// onnxIsInf returns a boolean tensor that is true where x is +Inf (if detectPositive) or -Inf (if detectNegative).
// Non-float inputs can't hold infinities, so the result is all false for them.
func onnxIsInf(x *Node, detectPositive, detectNegative bool) *Node {
	g := x.Graph()
	if !x.DType().IsFloat() || (!detectPositive && !detectNegative) {
		if x.Shape().IsDynamic() {
			return DynamicBroadcastInDim(Const(g, false), nil, DimensionSpecsFor(x)...)
		}
		return BroadcastToShape(Const(g, false), shapes.Make(dtypes.Bool, x.Shape().Dimensions...))
	}
	isInf := LogicalNot(LogicalOr(IsFinite(x), IsNaN(x)))
	zero := ScalarZero(g, x.DType())
	switch {
	case detectPositive && detectNegative:
		return isInf
	case detectPositive:
		return LogicalAnd(isInf, GreaterThan(x, zero))
	default:
		return LogicalAnd(isInf, LessThan(x, zero))
	}
}

// convertCast converts an ONNX Cast node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Cast.html
func convertCast(ctx *onnxgomlx.OpContext) *Node {
	operand := ctx.Inputs[0]
	node := ctx.Node

	saturate := onnxgomlx.GetIntAttrOr(node, "saturate", 1) > 0
	_ = saturate // Not implemented.
	toDtype, err := onnxgomlx.DTypeForONNX(
		protos.TensorProto_DataType(
			onnxgomlx.MustGetIntAttr(node, "to")))
	if err != nil {
		panic(errors.WithMessagef(err, "while converting 'to' attribute for node %s", onnxgomlx.NodeToString(node)))
	}

	return ConvertDType(operand, toDtype)
}

// convertSoftmax converts an ONNX Softmax node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Softmax.html
func convertSoftmax(ctx *onnxgomlx.OpContext) *Node {
	x := ctx.Model.ImplicitFloatPromotion(ctx.Inputs[0])
	if ctx.Model.GetOpsetVersion(13) >= 13 {
		return Softmax(x, onnxgomlx.GetIntAttrOr(ctx.Node, "axis", -1))
	}
	return coerce2DForLegacySoftmax(x, onnxgomlx.GetIntAttrOr(ctx.Node, "axis", 1), "Softmax", func(flat *Node) *Node {
		return Softmax(flat, 1)
	})
}

// convertLogSoftmax converts an ONNX LogSoftmax node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__LogSoftmax.html
func convertLogSoftmax(ctx *onnxgomlx.OpContext) *Node {
	x := ctx.Model.ImplicitFloatPromotion(ctx.Inputs[0])
	if ctx.Model.GetOpsetVersion(13) >= 13 {
		return LogSoftmax(x, onnxgomlx.GetIntAttrOr(ctx.Node, "axis", -1))
	}
	return coerce2DForLegacySoftmax(x, onnxgomlx.GetIntAttrOr(ctx.Node, "axis", 1), "LogSoftmax", func(flat *Node) *Node {
		return LogSoftmax(flat, 1)
	})
}

func coerce2DForLegacySoftmax(x *Node, axis int, opName string, fn func(*Node) *Node) *Node {
	if axis < 0 {
		axis += x.Rank()
	}
	if axis < 0 || axis > x.Rank() {
		exceptions.Panicf("%s: axis %d out of range for rank %d", opName, axis, x.Rank())
	}
	flat := onnxFlatten(x, axis)
	out := fn(flat)
	return DynamicReshape(out, DimensionSpecsFor(x)...)
}
