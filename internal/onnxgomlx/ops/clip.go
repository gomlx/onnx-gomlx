// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/compute-onnx/support/protos"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Clip", onnxgomlx.OpSpec{
		Convert:    convertClip,
		InferShape: inferSameShape,
	})
}

// convertClip converts an ONNX Clip node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Clip.html
//
// Before opset 11, min and max are optional float attributes.
// From opset 11 onward, min and max are optional tensor inputs (represented as
// empty strings in ONNX, which result in nil Nodes).
func convertClip(ctx *onnxgomlx.OpContext) *Node {
	m := ctx.Model
	node := ctx.Node
	inputs := ctx.Inputs
	if m.GetOpsetVersion(11) < 11 {
		x := inputs[0]
		if attr := onnxgomlx.GetNodeAttr(node, "min", false); attr != nil {
			onnxgomlx.AssertNodeAttrType(node, attr, protos.AttributeProto_FLOAT)
			x = MaxScalar(x, attr.F)
		}
		if attr := onnxgomlx.GetNodeAttr(node, "max", false); attr != nil {
			onnxgomlx.AssertNodeAttrType(node, attr, protos.AttributeProto_FLOAT)
			x = MinScalar(x, attr.F)
		}
		return x
	}
	hasMin := len(inputs) > 1 && inputs[1] != nil
	hasMax := len(inputs) > 2 && inputs[2] != nil

	if !hasMin && !hasMax {
		return inputs[0]
	}
	if hasMin && !hasMax {
		return ConvertBinaryOp(m, Max, inputs[0], inputs[1])
	}
	if !hasMin && hasMax {
		return ConvertBinaryOp(m, Min, inputs[0], inputs[2])
	}
	return ConvertBinaryOp(m, Min, inputs[2], ConvertBinaryOp(m, Max, inputs[0], inputs[1]))
}
