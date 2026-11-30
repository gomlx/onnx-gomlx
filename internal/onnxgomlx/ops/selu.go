// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Selu", onnxgomlx.OpSpec{
		Convert:    convertSelu,
		InferShape: inferSameShape,
	})
}

// convertSelu converts an ONNX Selu node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Selu.html
//
// Before opset 6, Selu defaults to alpha=1.6732 and gamma=1.0507.
// From opset 6 onward, Selu defaults to alpha=1.67326324 and gamma=1.05070098.
func convertSelu(ctx *onnxgomlx.OpContext) *Node {
	defaultAlpha, defaultGamma := ctx.Model.SeluDefaultAttrs()
	alpha := float64(onnxgomlx.GetFloatAttrOr(ctx.Node, "alpha", defaultAlpha))
	gamma := float64(onnxgomlx.GetFloatAttrOr(ctx.Node, "gamma", defaultGamma))
	x := ctx.Model.ImplicitFloatPromotion(ctx.Inputs[0])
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
