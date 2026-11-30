// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Mod", onnxgomlx.OpSpec{
		Convert:    convertMod,
		InferShape: inferBroadcastShape,
	})
}

// convertMod converts an ONNX Mod node to GoMLX.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Mod.html
//
// The fmod attribute (default 0) controls the behavior:
//   - fmod=1: C-style fmod — the result has the same sign as the dividend.
//     This maps directly to GoMLX's Mod/Rem.
//   - fmod=0: Python-style modulo — the result has the same sign as the divisor.
func convertMod(ctx *onnxgomlx.OpContext) *Node {
	fmod := onnxgomlx.GetIntAttrOr(ctx.Node, "fmod", 0)

	lhs, rhs := ctx.Model.CheckOrPromoteDTypes(ctx.Inputs[0], ctx.Inputs[1])
	operands := onnxgomlx.RuntimeBroadcast([]*Node{lhs, rhs})
	lhs, rhs = operands[0], operands[1]

	r := Mod(lhs, rhs)
	if fmod == 1 {
		return r
	}

	// fmod=0: adjust C-style remainder to Python-style modulo.
	// Compare signs directly: multiplying r by rhs can overflow for integers.
	// A zero remainder needs no adjustment.
	zero := ScalarZero(r.Graph(), r.DType())
	differentSigns := LogicalXor(LessThan(r, zero), LessThan(rhs, zero))
	needsAdjust := LogicalAnd(NotEqual(r, zero), differentSigns)
	return Where(needsAdjust, Add(r, rhs), r)
}
