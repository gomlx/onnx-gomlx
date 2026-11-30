// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package microsoft

import (
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/layers/attention/pos"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx/ops"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainMicrosoft, "RotaryEmbedding", convertRotaryEmbedding)
}

// convertRotaryEmbedding converts com.microsoft::RotaryEmbedding (RoPE) to GoMLX nodes.
func convertRotaryEmbedding(ctx *onnxgomlx.OpContext) *Node {
	node, inputs := ctx.Node, ctx.Inputs
	if len(inputs) < 4 {
		exceptions.Panicf("RotaryEmbedding: expected at least 4 inputs (input, position_ids, cos_cache, sin_cache), got %d", len(inputs))
	}
	x := inputs[0]
	var positionIds *Node
	if inputs[1] != nil {
		positionIds = inputs[1]
	}
	cosCache := inputs[2]
	sinCache := inputs[3]

	interleaved := onnxgomlx.GetIntAttrOr(node, "interleaved", 0) != 0
	numHeads := onnxgomlx.GetIntAttrOr(node, "num_heads", 0)

	inputRank := x.Rank()
	inputShape := x.Shape().Dimensions

	var was3D bool
	var batchSize, seqLen, hiddenSize int
	if inputRank == 3 {
		was3D = true
		batchSize = inputShape[0]
		seqLen = inputShape[1]
		hiddenSize = inputShape[2]
		if numHeads == 0 {
			cosLastDim := cosCache.Shape().Dimensions[cosCache.Rank()-1]
			headSize := cosLastDim * 2
			numHeads = hiddenSize / headSize
			if numHeads == 0 {
				numHeads = 1
			}
		}
		headSize := hiddenSize / numHeads
		x = Reshape(x, batchSize, seqLen, numHeads, headSize)
		x = TransposeAllDims(x, 0, 2, 1, 3)
	}

	var cos, sin *Node
	if positionIds != nil {
		if positionIds.IsScalar() || positionIds.Shape().CheckDims(1) == nil {
			offset := Reshape(positionIds)
			numPositions := x.Shape().Dimensions[2]
			positionIds = Iota(x.Graph(), shapes.Make(offset.DType(), numPositions), 0)
			positionIds = Add(positionIds, offset)
			positionIds = Reshape(positionIds, 1, numPositions)
		}
		cos = ops.ONNXGather(cosCache, positionIds, 0)
		sin = ops.ONNXGather(sinCache, positionIds, 0)
	} else {
		cos = cosCache
		sin = sinCache
	}

	cosRank := cos.Rank()
	if cosRank == 2 {
		cos = ExpandLeftToRank(cos, 4)
		sin = ExpandLeftToRank(sin, 4)
	} else if cosRank == 3 {
		cosDims := cos.Shape().Dimensions
		cos = Reshape(cos, cosDims[0], 1, cosDims[1], cosDims[2])
		sin = Reshape(sin, cosDims[0], 1, cosDims[1], cosDims[2])
	}

	result := pos.NewRoPEWithCosSin(cos, sin).WithInterleaved(interleaved).Encode(x, x.Rank()-2)

	if was3D {
		result = TransposeAllDims(result, 0, 2, 1, 3)
		result = Reshape(result, batchSize, seqLen, hiddenSize)
	}

	return result
}
