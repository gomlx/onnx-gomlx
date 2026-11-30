package onnxgomlx

import (
	"github.com/gomlx/compute-onnx/support/protos"
	. "github.com/gomlx/gomlx/core/graph"
)

// convertClip converts a ONNX node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Clip.html
//
// Before opset 11, min and max are optional float attributes.
// Optional inputs in ONNX are represented as empty strings, which result in nil Nodes.
func (m *Model) convertClip(node *protos.NodeProto, inputs []*Node) *Node {
	if m.GetOpsetVersion(11) < 11 {
		x := inputs[0]
		if attr := GetNodeAttr(node, "min", false); attr != nil {
			assertNodeAttrType(node, attr, protos.AttributeProto_FLOAT)
			x = MaxScalar(x, attr.F)
		}
		if attr := GetNodeAttr(node, "max", false); attr != nil {
			assertNodeAttrType(node, attr, protos.AttributeProto_FLOAT)
			x = MinScalar(x, attr.F)
		}
		return x
	}
	// Check for nil inputs (optional parameters in ONNX can be empty string)
	hasMin := len(inputs) > 1 && inputs[1] != nil
	hasMax := len(inputs) > 2 && inputs[2] != nil

	if !hasMin && !hasMax {
		return inputs[0]
	}
	if hasMin && !hasMax {
		return m.convertBinaryOp(Max, inputs[0], inputs[1])
	}
	if !hasMin && hasMax {
		return m.convertBinaryOp(Min, inputs[0], inputs[2])
	}
	return m.convertBinaryOp(Min, inputs[2], m.convertBinaryOp(Max, inputs[0], inputs[1]))
}
