// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "TopK", convertTopK)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "ArgMax", func(ctx *onnxgomlx.OpContext) *Node {
		return convertArgMinMax(ctx.Node, ctx.Inputs[0], false)
	})
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "ArgMin", func(ctx *onnxgomlx.OpContext) *Node {
		return convertArgMinMax(ctx.Node, ctx.Inputs[0], true)
	})
}

// convertTopK converts an ONNX TopK node to GoMLX.
//
// See ONNX documentation: https://onnx.ai/onnx/operators/onnx__TopK.html
func convertTopK(ctx *onnxgomlx.OpContext) *Node {
	m, convertedOutputs, node, inputs := ctx.Model, ctx.ConvertedOutputs, ctx.Node, ctx.Inputs
	x := inputs[0]

	kTensor, err := m.MaterializeConstantExpression(node.Input[1], convertedOutputs)
	if err != nil {
		exceptions.Panicf("TopK: failed to materialize K for node %s: %v", onnxgomlx.NodeToString(node), err)
	}
	kValues := onnxgomlx.TensorToInts(kTensor)
	if len(kValues) != 1 {
		exceptions.Panicf("TopK: K must be a scalar, got %d values for node %s", len(kValues), onnxgomlx.NodeToString(node))
	}
	k := kValues[0]

	axis := onnxgomlx.GetIntAttrOr(node, "axis", -1)
	largest := onnxgomlx.GetIntAttrOr(node, "largest", 1) == 1

	var values, indices *Node
	if largest {
		values, indices = TopK(x, k, axis)
	} else {
		values, indices = BottomK(x, k, axis)
	}

	if indices.DType() != dtypes.Int64 {
		indices = ConvertDType(indices, dtypes.Int64)
	}

	if len(node.Output) >= 1 && node.Output[0] != "" {
		convertedOutputs[node.Output[0]] = values
	}
	if len(node.Output) >= 2 && node.Output[1] != "" {
		convertedOutputs[node.Output[1]] = indices
	}

	return values
}

func convertArgMinMax(node *protos.NodeProto, x *Node, isMin bool) *Node {
	axis := MustAdjustAxis(onnxgomlx.GetIntAttrOr(node, "axis", 0), x)
	keepDims := onnxgomlx.GetIntAttrOr(node, "keepdims", 1) == 1
	selectLast := onnxgomlx.GetIntAttrOr(node, "select_last_index", 0) != 0

	operand := x
	if selectLast {
		operand = Reverse(operand, axis)
	}

	var indices *Node
	if isMin {
		_, indices = BottomK(operand, 1, axis)
	} else {
		_, indices = TopK(operand, 1, axis)
	}
	if indices.DType() != dtypes.Int64 {
		indices = ConvertDType(indices, dtypes.Int64)
	}
	if selectLast {
		lastIdx := AddScalar(ConvertDType(DimensionSize(x, axis), dtypes.Int64), -1)
		indices = Sub(lastIdx, indices)
	}
	if !keepDims {
		indices = Squeeze(indices, axis)
	}
	return indices
}
