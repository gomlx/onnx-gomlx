// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/pkg/errors"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "ReduceMean", func(ctx *onnxgomlx.OpContext) *Node {
		return convertReduce(ctx, "ReduceMean", ReduceMean, ReduceAllMean)
	})
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "ReduceMax", func(ctx *onnxgomlx.OpContext) *Node {
		return convertReduce(ctx, "ReduceMax", ReduceMax, ReduceAllMax)
	})
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "ReduceMin", func(ctx *onnxgomlx.OpContext) *Node {
		return convertReduce(ctx, "ReduceMin", ReduceMin, ReduceAllMin)
	})
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "ReduceSum", func(ctx *onnxgomlx.OpContext) *Node {
		return convertReduce(ctx, "ReduceSum", ReduceSum, ReduceAllSum)
	})
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "ReduceProd", func(ctx *onnxgomlx.OpContext) *Node {
		return convertReduce(ctx, "ReduceProd", ReduceMultiply, ReduceAllMultiply)
	})
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "ReduceL2", convertReduceL2)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "ReduceLogSumExp", convertReduceLogSumExp)
}

func convertReduce(ctx *onnxgomlx.OpContext, opName string,
	reduceFn func(x *Node, reduceAxes ...int) *Node,
	reduceAllFn func(x *Node) *Node) *Node {
	operand := ctx.Inputs[0]
	keepDims := onnxgomlx.GetIntAttrOr(ctx.Node, "keepdims", 1) > 0
	noOpIfEmpty := onnxgomlx.GetIntAttrOr(ctx.Node, "noop_with_empty_axes", 0) > 0

	var axes []int
	if len(ctx.Inputs) > 1 {
		if !ctx.Inputs[1].DType().IsInt() {
			exceptions.Panicf("axes must be integer, got %s for node %s", ctx.Inputs[1].DType(), onnxgomlx.NodeToString(ctx.Node))
		}
		axesT, err := ctx.Model.MaterializeConstantExpression(ctx.Node.Input[1], ctx.ConvertedOutputs)
		if err != nil {
			panic(errors.WithMessagef(err, "while converting 'axes' for node %s", onnxgomlx.NodeToString(ctx.Node)))
		}
		axes = onnxgomlx.TensorToInts(axesT)
	}

	axesFromAttr := onnxgomlx.GetIntsAttrOr(ctx.Node, "axes", nil)
	if len(axesFromAttr) > 0 {
		if len(axes) > 0 {
			exceptions.Panicf("%s(operand, [axes]): axes and axes attribute cannot be used together for node %s", opName, onnxgomlx.NodeToString(ctx.Node))
		}
		axes = axesFromAttr
	}

	for i, axis := range axes {
		axes[i] = MustAdjustAxis(axis, operand)
	}

	if len(axes) == 0 {
		if noOpIfEmpty {
			return Identity(operand)
		}
		res := reduceAllFn(operand)
		if keepDims {
			res = ExpandLeftToRank(res, operand.Rank())
		}
		return res
	}

	if !keepDims {
		return reduceFn(operand, axes...)
	}
	return ReduceAndKeep(operand, reduceFn, axes...)
}

func convertReduceL2(ctx *onnxgomlx.OpContext) *Node {
	operand := ctx.Inputs[0]
	keepDims := onnxgomlx.GetIntAttrOr(ctx.Node, "keepdims", 1) > 0
	noOpIfEmpty := onnxgomlx.GetIntAttrOr(ctx.Node, "noop_with_empty_axes", 0) > 0

	var axes []int
	if len(ctx.Inputs) > 1 {
		if !ctx.Inputs[1].DType().IsInt() {
			exceptions.Panicf("ReduceL2: axes must be integer, got %s for node %s", ctx.Inputs[1].DType(), onnxgomlx.NodeToString(ctx.Node))
		}
		axesT, err := ctx.Model.MaterializeConstantExpression(ctx.Node.Input[1], ctx.ConvertedOutputs)
		if err != nil {
			panic(errors.WithMessagef(err, "while converting 'axes' for ReduceL2 node %s", onnxgomlx.NodeToString(ctx.Node)))
		}
		axes = onnxgomlx.TensorToInts(axesT)
	}

	axesFromAttr := onnxgomlx.GetIntsAttrOr(ctx.Node, "axes", nil)
	if len(axesFromAttr) > 0 {
		if len(axes) > 0 {
			exceptions.Panicf("ReduceL2(operand, [axes]): axes and axes attribute cannot be used together for node %s", onnxgomlx.NodeToString(ctx.Node))
		}
		axes = axesFromAttr
	}

	for i, axis := range axes {
		axes[i] = MustAdjustAxis(axis, operand)
	}

	squared := Square(operand)

	if len(axes) == 0 {
		if noOpIfEmpty {
			return Identity(operand)
		}
		res := Sqrt(ReduceAllSum(squared))
		if keepDims {
			res = ExpandLeftToRank(res, operand.Rank())
		}
		return res
	}

	if !keepDims {
		return Sqrt(ReduceSum(squared, axes...))
	}
	return Sqrt(ReduceAndKeep(squared, ReduceSum, axes...))
}

func convertReduceLogSumExp(ctx *onnxgomlx.OpContext) *Node {
	operand := ctx.Model.ImplicitFloatPromotion(ctx.Inputs[0])
	keepDims := onnxgomlx.GetIntAttrOr(ctx.Node, "keepdims", 1) > 0
	noOpIfEmpty := onnxgomlx.GetIntAttrOr(ctx.Node, "noop_with_empty_axes", 0) > 0

	var axes []int
	if len(ctx.Inputs) > 1 && ctx.Inputs[1] != nil {
		if !ctx.Inputs[1].DType().IsInt() {
			exceptions.Panicf("ReduceLogSumExp: axes must be integer, got %s for node %s", ctx.Inputs[1].DType(), onnxgomlx.NodeToString(ctx.Node))
		}
		axesT, err := ctx.Model.MaterializeConstantExpression(ctx.Node.Input[1], ctx.ConvertedOutputs)
		if err != nil {
			panic(errors.WithMessagef(err, "while converting 'axes' for ReduceLogSumExp node %s", onnxgomlx.NodeToString(ctx.Node)))
		}
		axes = onnxgomlx.TensorToInts(axesT)
	}
	axesFromAttr := onnxgomlx.GetIntsAttrOr(ctx.Node, "axes", nil)
	if len(axesFromAttr) > 0 {
		if len(axes) > 0 {
			exceptions.Panicf("ReduceLogSumExp(operand, [axes]): axes and axes attribute cannot be used together for node %s", onnxgomlx.NodeToString(ctx.Node))
		}
		axes = axesFromAttr
	}
	for i, axis := range axes {
		axes[i] = MustAdjustAxis(axis, operand)
	}

	if len(axes) == 0 {
		if noOpIfEmpty {
			return Identity(operand)
		}
		axes = make([]int, operand.Rank())
		for i := range axes {
			axes[i] = i
		}
	}
	if operand.Rank() == 0 {
		return Identity(operand)
	}

	maxKeep := StopGradient(ReduceAndKeep(operand, ReduceMax, axes...))
	safeMax := Where(IsFinite(maxKeep), maxKeep, ScalarZero(operand.Graph(), operand.DType()))
	sumExpKeep := ReduceAndKeep(Exp(Sub(operand, safeMax)), ReduceSum, axes...)
	res := Add(safeMax, Log(sumExpKeep))
	if !keepDims {
		return Squeeze(res, axes...)
	}
	return res
}
