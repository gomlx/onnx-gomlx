// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package microsoft

import (
	"math"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainMicrosoft, "MultiHeadAttention", convertMultiHeadAttention)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainMicrosoft, "GroupQueryAttention", convertGroupQueryAttention)
}

// convertMultiHeadAttention converts com.microsoft::MultiHeadAttention to GoMLX nodes.
func convertMultiHeadAttention(ctx *onnxgomlx.OpContext) *Node {
	node, inputs := ctx.Node, ctx.Inputs
	query := inputs[0]
	key := inputs[1]
	value := inputs[2]

	var attentionMask *Node
	for i := 3; i < len(inputs); i++ {
		if inputs[i] != nil {
			inp := inputs[i]
			if !inp.DType().IsInt() && inp.Rank() >= 2 {
				attentionMask = inp
				break
			}
		}
	}

	numHeads := onnxgomlx.GetIntAttrOr(node, "num_heads", 0)
	scale := onnxgomlx.GetFloatAttrOr(node, "scale", 0)

	queryRank := query.Rank()
	queryShape := query.Shape().Dimensions

	var batchSize, qSeqLen int
	var was3D bool

	if queryRank == 3 {
		was3D = true
		batchSize = queryShape[0]
		qSeqLen = queryShape[1]
		hiddenSize := queryShape[2]

		if numHeads == 0 {
			exceptions.Panicf("MultiHeadAttention: num_heads attribute required for 3D input")
		}
		headSize := hiddenSize / numHeads

		query = Reshape(query, batchSize, qSeqLen, numHeads, headSize)
		query = TransposeAllDims(query, 0, 2, 1, 3)

		keyShape := key.Shape().Dimensions
		kvSeqLen := keyShape[1]
		key = Reshape(key, batchSize, kvSeqLen, numHeads, headSize)
		key = TransposeAllDims(key, 0, 2, 1, 3)

		valueShape := value.Shape().Dimensions
		vHeadSize := valueShape[2] / numHeads
		value = Reshape(value, batchSize, kvSeqLen, numHeads, vHeadSize)
		value = TransposeAllDims(value, 0, 2, 1, 3)
	}

	if attentionMask != nil {
		maskRank := attentionMask.Rank()
		if maskRank == 2 {
			maskDims := attentionMask.Shape().Dimensions
			attentionMask = Reshape(attentionMask, maskDims[0], 1, 1, maskDims[1])
		} else if maskRank == 3 {
			maskDims := attentionMask.Shape().Dimensions
			attentionMask = Reshape(attentionMask, maskDims[0], 1, maskDims[1], maskDims[2])
		}
	}

	headDim := query.Shape().Dimensions[3]
	scaleValue := float64(scale)
	if scale <= 0 {
		scaleValue = 1.0 / math.Sqrt(float64(headDim))
	}
	output, _ := attention.Core(query, key, value, attention.LayoutBHSD, attention.CoreOptions{
		Scale:         scaleValue,
		AttentionMask: attentionMask,
	})

	if was3D {
		output = TransposeAllDims(output, 0, 2, 1, 3)
		vHeadSize := output.Shape().Dimensions[3]
		output = Reshape(output, batchSize, qSeqLen, numHeads*vHeadSize)
	}

	return output
}

// convertGroupQueryAttention converts com.microsoft::GroupQueryAttention to GoMLX nodes.
func convertGroupQueryAttention(ctx *onnxgomlx.OpContext) *Node {
	node, inputs, convertedOutputs := ctx.Node, ctx.Inputs, ctx.ConvertedOutputs
	query := inputs[0]
	key := inputs[1]
	value := inputs[2]

	var pastKey, pastValue *Node
	if len(inputs) > 3 && inputs[3] != nil && inputs[3].Rank() > 2 && inputs[3].Shape().Dimensions[2] > 0 {
		pastKey = inputs[3]
	}
	if len(inputs) > 4 && inputs[4] != nil && inputs[4].Rank() > 2 && inputs[4].Shape().Dimensions[2] > 0 {
		pastValue = inputs[4]
	}

	numHeads := onnxgomlx.GetIntAttrOr(node, "num_heads", 0)
	kvNumHeads := onnxgomlx.GetIntAttrOr(node, "kv_num_heads", 0)
	scale := onnxgomlx.GetFloatAttrOr(node, "scale", 0)
	localWindowSize := onnxgomlx.GetIntAttrOr(node, "local_window_size", -1)

	if numHeads == 0 {
		exceptions.Panicf("GroupQueryAttention: num_heads attribute is required")
	}
	if kvNumHeads == 0 {
		exceptions.Panicf("GroupQueryAttention: kv_num_heads attribute is required")
	}

	queryShape := query.Shape().Dimensions
	batchSize := queryShape[0]
	qSeqLen := queryShape[1]
	headSize := queryShape[2] / numHeads

	query = Reshape(query, batchSize, qSeqLen, numHeads, headSize)
	query = TransposeAllDims(query, 0, 2, 1, 3)

	keyShape := key.Shape().Dimensions
	kvSeqLen := keyShape[1]
	key = Reshape(key, batchSize, kvSeqLen, kvNumHeads, headSize)
	key = TransposeAllDims(key, 0, 2, 1, 3)

	value = Reshape(value, batchSize, kvSeqLen, kvNumHeads, headSize)
	value = TransposeAllDims(value, 0, 2, 1, 3)

	presentKey := key
	presentValue := value
	if pastKey != nil && pastValue != nil {
		presentKey = Concatenate([]*Node{pastKey, key}, 2)
		presentValue = Concatenate([]*Node{pastValue, value}, 2)
	}

	totalSeqLen := presentKey.Shape().Dimensions[2]

	g := query.Graph()
	qPositions := Iota(g, shapes.Make(dtypes.Int32, qSeqLen), 0)
	qPositions = AddScalar(qPositions, float64(totalSeqLen-qSeqLen))
	qPositions = Reshape(qPositions, 1, 1, qSeqLen, 1)
	kvPositions := Iota(g, shapes.Make(dtypes.Int32, totalSeqLen), 0)
	kvPositions = Reshape(kvPositions, 1, 1, 1, totalSeqLen)
	mask := GreaterOrEqual(qPositions, kvPositions)

	if localWindowSize > 0 {
		dist := Sub(qPositions, kvPositions)
		mask = LogicalAnd(mask, LessThan(dist, Scalar(g, dtypes.Int32, localWindowSize)))
	}

	scaleValue := float64(scale)
	if scale <= 0 {
		scaleValue = 1.0 / math.Sqrt(float64(headSize))
	}
	output, _ := attention.Core(query, presentKey, presentValue, attention.LayoutBHSD, attention.CoreOptions{
		Scale:         scaleValue,
		AttentionMask: mask,
	})

	output = TransposeAllDims(output, 0, 2, 1, 3)
	output = Reshape(output, batchSize, qSeqLen, numHeads*headSize)

	if len(node.Output) >= 2 && node.Output[1] != "" {
		convertedOutputs[node.Output[1]] = presentKey
	}
	if len(node.Output) >= 3 && node.Output[2] != "" {
		convertedOutputs[node.Output[2]] = presentValue
	}

	return output
}
