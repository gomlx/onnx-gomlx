// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Split", convertSplit)
}

// convertSplit converts an ONNX Split node to GoMLX nodes.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Split.html
func convertSplit(ctx *onnxgomlx.OpContext) *Node {
	m, convertedOutputs, node, inputs := ctx.Model, ctx.ConvertedOutputs, ctx.Node, ctx.Inputs
	x := inputs[0]

	axis := onnxgomlx.GetIntAttrOr(node, "axis", 0)

	numOutputs := len(node.Output)
	if numOutputs == 0 {
		exceptions.Panicf("Split: expected at least 1 output, got 0")
	}

	splitSizes := onnxgomlx.GetIntsAttrOr(node, "split", nil)
	if len(inputs) > 1 {
		splitSizesTensor, err := m.MaterializeConstantExpression(node.Input[1], convertedOutputs)
		if err != nil {
			exceptions.Panicf("Split: failed to materialize split sizes for node %s: %v", onnxgomlx.NodeToString(node), err)
		}
		splitSizes = onnxgomlx.TensorToInts(splitSizesTensor)
	}
	if splitSizes == nil {
		dim := x.Shape().Dim(axis)
		if dim%numOutputs != 0 {
			exceptions.Panicf("Split: dimension %d (size=%d) not evenly divisible by number of outputs (%d)",
				axis, dim, numOutputs)
		}
		splitSize := dim / numOutputs
		splitSizes = make([]int, numOutputs)
		for i := range splitSizes {
			splitSizes[i] = splitSize
		}
	}

	splits := make([]*Node, numOutputs)
	currentStart := 0
	for i := range numOutputs {
		end := currentStart + splitSizes[i]
		splits[i] = SliceAxis(x, axis, AxisRange(currentStart, end))
		currentStart = end
	}

	for i, split := range splits {
		convertedOutputs[node.Output[i]] = split
	}

	return splits[0]
}
