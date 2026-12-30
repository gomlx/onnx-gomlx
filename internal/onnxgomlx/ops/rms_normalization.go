// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"slices"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/nn"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "RMSNormalization", onnxgomlx.OpSpec{
		Convert:    convertRMSNormalization,
		InferShape: inferRMSNormalizationShape,
	})
}

// convertRMSNormalization converts an ONNX RMSNormalization node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__RMSNormalization.html
//
// The formula is: Y = X / sqrt(mean(X^2) + epsilon) * scale, where the mean is taken over
// "axis" and all the axes after it. The normalization is computed in the "stash_type" dtype,
// and the output has the shape of X and the dtype of scale.
//
// Unlike in the com.microsoft::SimplifiedLayerNormalization converter, scale is broadcast to X
// aligned to the right (NumPy-style), and not from "axis".
func convertRMSNormalization(ctx *onnxgomlx.OpContext) *Node {
	node, inputs := ctx.Node, ctx.Inputs
	if len(inputs) != 2 || inputs[0] == nil || inputs[1] == nil {
		exceptions.Panicf("RMSNormalization requires X and scale inputs in %s", onnxgomlx.NodeToString(node))
	}
	x, scale := inputs[0], inputs[1]
	if !x.DType().IsFloat() {
		exceptions.Panicf("RMSNormalization X must be a float type, got %s in %s", x.DType(), onnxgomlx.NodeToString(node))
	}
	if !scale.DType().IsFloat() {
		exceptions.Panicf("RMSNormalization scale must be a float type, got %s in %s", scale.DType(), onnxgomlx.NodeToString(node))
	}

	axis := onnxgomlx.GetIntAttrOr(node, "axis", -1)
	if axis < -x.Rank() || axis >= x.Rank() {
		exceptions.Panicf("RMSNormalization axis %d out of range for X shaped %s in %s", axis, x.Shape(), onnxgomlx.NodeToString(node))
	}
	if axis < 0 {
		axis += x.Rank()
	}
	epsilon := float64(onnxgomlx.GetFloatAttrOr(node, "epsilon", 1e-5))
	stashDType := onnxgomlx.GetDTypeAttrOr(node, "stash_type", dtypes.Float32)
	if !stashDType.IsFloat() {
		exceptions.Panicf("RMSNormalization stash_type must be a float type, got %s in %s", stashDType, onnxgomlx.NodeToString(node))
	}
	if !broadcastsTo(scale.Shape(), x.Shape()) {
		exceptions.Panicf("RMSNormalization scale (%s) cannot be broadcast to X (%s) in %s", scale.Shape(), x.Shape(), onnxgomlx.NodeToString(node))
	}

	axes := make([]int, x.Rank()-axis)
	for i := range axes {
		axes[i] = axis + i
	}

	// Usual case in LLMs: scale has exactly the normalized axes. Passing it to nn.RMSNorm
	// allows backends to use their fused kernel.
	if !scale.Shape().IsDynamic() &&
		slices.Equal(scale.Shape().Dimensions, x.Shape().Dimensions[axis:]) {
		if stashDType == scale.DType() {
			// Exact ONNX spec match; ConvertDType is a no-op when x.DType() == stashDType,
			// and also fuses scale for mixed-dtype inputs (e.g. Float16 X with Float32 scale/stash_type).
			return nn.RMSNorm(ConvertDType(x, stashDType), scale, axes, epsilon, 0, stashDType)
		}
		if x.DType() == scale.DType() && x.DType().IsFloat16() && stashDType == dtypes.Float32 {
			// Standard Float16/BFloat16 fast path: uses fused 16-bit RMSNorm with Float32 stats.
			return nn.RMSNorm(x, scale, axes, epsilon, 0, stashDType)
		}
	}

	normalized := nn.RMSNorm(ConvertDType(x, stashDType), nil, axes, epsilon, 0, stashDType)
	normalized = ConvertDType(normalized, scale.DType())
	operands := onnxgomlx.RuntimeBroadcast([]*Node{normalized, scale})
	return Mul(operands[0], operands[1])
}

// broadcastsTo returns whether from can be broadcast to the shape of to, aligned to the
// right, without changing it (ONNX "unidirectional broadcasting"). Dynamic dimensions are
// assumed to match.
func broadcastsTo(from, to shapes.Shape) bool {
	offset := to.Rank() - from.Rank()
	if offset < 0 {
		return false
	}
	for i, dim := range from.Dimensions {
		toDim := to.Dimensions[offset+i]
		if dim != 1 && dim != toDim && dim != shapes.DynamicDim && toDim != shapes.DynamicDim {
			return false
		}
	}
	return true
}

// inferRMSNormalizationShape returns the shape of X with the dtype of scale.
func inferRMSNormalizationShape(m *onnxgomlx.Model, node *protos.NodeProto, name string, inferInput func(string) shapes.Shape) shapes.Shape {
	if len(node.Input) < 2 {
		return shapes.Shape{}
	}
	shape := inferSameShape(m, node, name, inferInput)
	if shape.Dimensions == nil {
		return shape
	}
	shape.DType = inferInput(node.Input[1]).DType
	return shape
}
