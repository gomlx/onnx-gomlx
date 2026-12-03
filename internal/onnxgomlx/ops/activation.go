// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Relu", onnxgomlx.OpSpec{
		Convert:    func(ctx *onnxgomlx.OpContext) *Node { return activation.Relu(ctx.Inputs[0]) },
		InferShape: inferSameShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Gelu", onnxgomlx.OpSpec{
		Convert: func(ctx *onnxgomlx.OpContext) *Node {
			if ctx.Model.ForceApproximateGeluEnabled() || onnxgomlx.GetStringAttrOr(ctx.Node, "approximate", "none") == "tanh" {
				return activation.GeluApproximate(ctx.Inputs[0])
			}
			return activation.Gelu(ctx.Inputs[0])
		},
		InferShape: inferSameShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "LeakyRelu", onnxgomlx.OpSpec{
		Convert:    convertLeakyRelu,
		InferShape: inferSameShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Elu", onnxgomlx.OpSpec{
		Convert:    convertElu,
		InferShape: inferSameShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "HardSigmoid", onnxgomlx.OpSpec{
		Convert:    convertHardSigmoid,
		InferShape: inferSameShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "HardSwish", onnxgomlx.OpSpec{
		Convert: func(ctx *onnxgomlx.OpContext) *Node {
			return activation.HardSwish(ctx.Model.ImplicitFloatPromotion(ctx.Inputs[0]))
		},
		InferShape: inferSameShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Swish", onnxgomlx.OpSpec{
		Convert:    convertSwish,
		InferShape: inferSameShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Silu", onnxgomlx.OpSpec{
		Convert: func(ctx *onnxgomlx.OpContext) *Node {
			return activation.Swish(ctx.Model.ImplicitFloatPromotion(ctx.Inputs[0]))
		},
		InferShape: inferSameShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Tanh", onnxgomlx.OpSpec{
		Convert: func(ctx *onnxgomlx.OpContext) *Node {
			return activation.Apply(activation.TypeTanh, ctx.Model.ImplicitFloatPromotion(ctx.Inputs[0]))
		},
		InferShape: inferSameShape,
	})
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Sigmoid", onnxgomlx.OpSpec{
		Convert: func(ctx *onnxgomlx.OpContext) *Node {
			return activation.Apply(activation.TypeSigmoid, ctx.Model.ImplicitFloatPromotion(ctx.Inputs[0]))
		},
		InferShape: inferSameShape,
	})
}

// convertLeakyRelu converts an ONNX LeakyRelu node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__LeakyRelu.html
func convertLeakyRelu(ctx *onnxgomlx.OpContext) *Node {
	alpha := float64(onnxgomlx.GetFloatAttrOr(ctx.Node, "alpha", 0.01))
	x := ctx.Model.ImplicitFloatPromotion(ctx.Inputs[0])
	return activation.LeakyReluWith(x, alpha)
}

// convertHardSigmoid converts an ONNX HardSigmoid node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__HardSigmoid.html
func convertHardSigmoid(ctx *onnxgomlx.OpContext) *Node {
	alpha := float64(onnxgomlx.GetFloatAttrOr(ctx.Node, "alpha", 0.2))
	beta := float64(onnxgomlx.GetFloatAttrOr(ctx.Node, "beta", 0.5))
	x := ctx.Model.ImplicitFloatPromotion(ctx.Inputs[0])
	return activation.HardSigmoidWith(x, alpha, beta)
}

// convertElu converts an ONNX Elu node to a GoMLX node.
//
//	f(x) = x                  for x >= 0
//	f(x) = alpha * (exp(x)-1) for x < 0
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Elu.html
func convertElu(ctx *onnxgomlx.OpContext) *Node {
	alpha := float64(onnxgomlx.GetFloatAttrOr(ctx.Node, "alpha", 1.0))
	x := ctx.Model.ImplicitFloatPromotion(ctx.Inputs[0])
	zero := ScalarZero(x.Graph(), x.DType())
	return Where(GreaterOrEqual(x, zero), x, MulScalar(Expm1(x), alpha))
}

// convertSwish converts an ONNX Swish node to a GoMLX node.
//
//	f(x) = x * sigmoid(alpha * x)
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Swish.html
func convertSwish(ctx *onnxgomlx.OpContext) *Node {
	x := ctx.Model.ImplicitFloatPromotion(ctx.Inputs[0])
	alpha := onnxgomlx.GetFloatAttrOr(ctx.Node, "alpha", 1.0)
	if alpha != 1.0 {
		return Mul(x, activation.Apply(activation.TypeSigmoid, MulScalar(x, alpha)))
	}
	return activation.Swish(x)
}
