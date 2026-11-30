// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package microsoft

import (
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/layers/norm"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainMicrosoft, "SimplifiedLayerNormalization", convertSimplifiedLayerNormalization)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainMicrosoft, "SkipSimplifiedLayerNormalization", convertSkipSimplifiedLayerNormalization)
}

// convertSimplifiedLayerNormalization converts com.microsoft::SimplifiedLayerNormalization (RMSNorm).
//
// The formula is: Y = X / sqrt(mean(X^2) + epsilon) * scale
func convertSimplifiedLayerNormalization(ctx *onnxgomlx.OpContext) *Node {
	return simplifiedLayerNormalization(ctx.Node, ctx.Inputs[0], ctx.Inputs[1])
}

func simplifiedLayerNormalization(node *protos.NodeProto, x, scale *Node) *Node {
	axis := onnxgomlx.GetIntAttrOr(node, "axis", -1)
	epsilon := onnxgomlx.GetFloatAttrOr(node, "epsilon", 1e-5)

	inputRank := x.Rank()
	if axis < 0 {
		axis = inputRank + axis
	}

	axes := make([]int, inputRank-axis)
	for i := range axes {
		axes[i] = axis + i
	}

	normalized := norm.RMSNorm(model.NewStore().RootScope(), x).
		WithScale(false).
		WithEpsilon(float64(epsilon)).
		WithNormalizationAxes(axes...).
		Done()

	if scale.Rank() < inputRank {
		scaleShape := make([]int, inputRank)
		for i := 0; i < axis; i++ {
			scaleShape[i] = 1
		}
		scaleDims := scale.Shape().Dimensions
		scaleRank := len(scaleDims)
		for i := axis; i < inputRank; i++ {
			scaleIdx := i - axis
			if scaleIdx >= scaleRank {
				exceptions.Panicf("SimplifiedLayerNormalization: scale tensor has insufficient dimensions (rank=%d) for input rank=%d and axis=%d",
					scaleRank, inputRank, axis)
			}
			scaleShape[i] = scaleDims[scaleIdx]
		}
		scale = Reshape(scale, scaleShape...)
	}

	return Mul(normalized, scale)
}

// convertSkipSimplifiedLayerNormalization converts com.microsoft::SkipSimplifiedLayerNormalization.
//
// See ONNX Runtime contrib ops documentation:
// https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.SkipSimplifiedLayerNormalization
func convertSkipSimplifiedLayerNormalization(ctx *onnxgomlx.OpContext) *Node {
	node, inputs, convertedOutputs := ctx.Node, ctx.Inputs, ctx.ConvertedOutputs
	if len(inputs) < 3 {
		exceptions.Panicf("SkipSimplifiedLayerNormalization: expected at least 3 inputs (input, skip, gamma), got %d", len(inputs))
	}
	operands := onnxgomlx.RuntimeBroadcast([]*Node{inputs[0], inputs[1]})
	sum := Add(operands[0], operands[1])
	if len(inputs) > 3 && inputs[3] != nil {
		operands = onnxgomlx.RuntimeBroadcast([]*Node{sum, inputs[3]})
		sum = Add(operands[0], operands[1])
	}
	if len(node.Output) >= 4 && node.Output[3] != "" {
		convertedOutputs[node.Output[3]] = sum
	}
	return simplifiedLayerNormalization(node, sum, inputs[2])
}
