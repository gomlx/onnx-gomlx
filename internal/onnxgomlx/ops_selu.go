package onnxgomlx

import (
	"github.com/gomlx/compute-onnx/support/protos"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers/activation"
)

// convertSelu converts an ONNX Selu node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Selu.html
func (m *Model) convertSelu(node *protos.NodeProto, inputs []*Node) *Node {
	defaultAlpha, defaultGamma := m.SeluDefaultAttrs()
	alpha := float64(GetFloatAttrOr(node, "alpha", defaultAlpha))
	gamma := float64(GetFloatAttrOr(node, "gamma", defaultGamma))
	x := m.onnxImplicitFloatPromotion(inputs[0])
	// ONNX attributes are float32; nearby values are still distinct parameters.
	if alpha == float64(float32(activation.SeluAlpha)) && gamma == float64(float32(activation.SeluScale)) {
		return activation.Selu(x)
	}
	xWhere := Where(GreaterThan(x, ScalarZero(x.Graph(), x.DType())),
		x,
		MulScalar(MinusOne(Exp(x)), alpha),
	)
	return MulScalar(xWhere, gamma)
}

// SeluDefaultAttrs returns the ONNX defaults for the model's opset.
func (m *Model) SeluDefaultAttrs() (float32, float32) {
	if m.GetOpsetVersion(6) < 6 {
		return 1.6732, 1.0507
	}
	return float32(activation.SeluAlpha), float32(activation.SeluScale)
}
