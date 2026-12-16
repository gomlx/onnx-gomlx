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
		minAttr := onnxgomlx.GetNodeAttr(node, "min", false)
		maxAttr := onnxgomlx.GetNodeAttr(node, "max", false)
		if minAttr != nil {
			onnxgomlx.AssertNodeAttrType(node, minAttr, protos.AttributeProto_FLOAT)
		}
		if maxAttr != nil {
			onnxgomlx.AssertNodeAttrType(node, maxAttr, protos.AttributeProto_FLOAT)
		}
		if minAttr != nil && maxAttr != nil {
			g := x.Graph()
			dt := x.DType()
			return Clamp(Scalar(g, dt, minAttr.F), x, Scalar(g, dt, maxAttr.F))
		}
		if minAttr != nil {
			x = MaxScalar(x, minAttr.F)
		}
		if maxAttr != nil {
			x = MinScalar(x, maxAttr.F)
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
	x, minNode := m.CheckOrPromoteDTypes(inputs[0], inputs[1])
	x, maxNode := m.CheckOrPromoteDTypes(x, inputs[2])
	if minNode.DType() != x.DType() {
		minNode = ConvertDType(minNode, x.DType())
	}
	if !minNode.IsScalar() && minNode.Shape().Size() == 1 {
		minNode = Reshape(minNode)
	}
	if !maxNode.IsScalar() && maxNode.Shape().Size() == 1 {
		maxNode = Reshape(maxNode)
	}
	if (minNode.IsScalar() || minNode.Shape().Equal(x.Shape())) &&
		(maxNode.IsScalar() || maxNode.Shape().Equal(x.Shape())) {
		return Clamp(minNode, x, maxNode)
	}
	return ConvertBinaryOp(m, Min, maxNode, ConvertBinaryOp(m, Max, x, minNode))
}
