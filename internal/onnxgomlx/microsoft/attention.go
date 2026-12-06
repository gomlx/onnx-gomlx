// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package microsoft

import (
	"fmt"
	"math"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/layers/attention/pos"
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

func reshape3DtoBHSD(x *Node, heads, headSize int) *Node {
	if x.Shape().IsDynamic() {
		x = DynamicReshape(x, DimensionSpecFor(x, 0), DimensionSpecFor(x, 1), StaticDim(heads), StaticDim(headSize))
	} else {
		dims := x.Shape().Dimensions
		x = Reshape(x, dims[0], dims[1], heads, headSize)
	}
	return TransposeAllDims(x, 0, 2, 1, 3)
}

func gqaConstInt(ctx *onnxgomlx.OpContext, inputIdx int) (int, bool) {
	if ctx.Model != nil && len(ctx.Node.Input) > inputIdx && ctx.Node.Input[inputIdx] != "" {
		if t, err := ctx.Model.MaterializeConstantExpression(ctx.Node.Input[inputIdx], ctx.ConvertedOutputs); err == nil {
			vals := onnxgomlx.TensorToInts(t)
			if len(vals) > 0 {
				return vals[0], true
			}
		}
	}
	if len(ctx.Inputs) > inputIdx && ctx.Inputs[inputIdx] != nil {
		if t := ctx.Inputs[inputIdx].ConstantValue(); t != nil {
			vals := onnxgomlx.TensorToInts(t)
			if len(vals) > 0 {
				return vals[0], true
			}
		}
	}
	return 0, false
}

// convertGroupQueryAttention converts com.microsoft::GroupQueryAttention to GoMLX nodes.
//
// Supports:
//   - Separate Q, K, V inputs or packed QKV in inputs[0] (when key and value are omitted).
//   - Optional rotary positional embeddings (do_rotary=1 with cos_cache/sin_cache in inputs[7..8]
//     and rotary_interleaved).
//   - Both growing KV caches (Concatenate) and pre-allocated shared-buffer KV caches
//     (past_present_share_buffer via DynamicUpdateSlice when past_seq_len >= total_sequence_length).
//   - Dynamic batch and sequence dimensions, sliding-window attention (local_window_size),
//     and attention logit softcapping (softcap).
func convertGroupQueryAttention(ctx *onnxgomlx.OpContext) *Node {
	node, inputs, convertedOutputs := ctx.Node, ctx.Inputs, ctx.ConvertedOutputs
	query := inputs[0]
	var key, value *Node
	if len(inputs) > 1 {
		key = inputs[1]
	}
	if len(inputs) > 2 {
		value = inputs[2]
	}

	var pastKey, pastValue *Node
	if len(inputs) > 3 && inputs[3] != nil && inputs[3].Rank() > 2 && inputs[3].Shape().Dimensions[2] != 0 {
		pastKey = inputs[3]
	}
	if len(inputs) > 4 && inputs[4] != nil && inputs[4].Rank() > 2 && inputs[4].Shape().Dimensions[2] != 0 {
		pastValue = inputs[4]
	}

	var seqlensK *Node
	if len(inputs) > 5 && inputs[5] != nil {
		seqlensK = ConvertDType(inputs[5], dtypes.Int32)
		if seqlensK.Rank() == 0 {
			seqlensK = ExpandDims(seqlensK, 0)
		}
	}

	var cosCache, sinCache *Node
	if len(inputs) > 7 {
		cosCache = inputs[7]
	}
	if len(inputs) > 8 {
		sinCache = inputs[8]
	}

	numHeads := onnxgomlx.GetIntAttrOr(node, "num_heads", 0)
	kvNumHeads := onnxgomlx.GetIntAttrOr(node, "kv_num_heads", 0)
	scale := onnxgomlx.GetFloatAttrOr(node, "scale", 0)
	softcap := onnxgomlx.GetFloatAttrOr(node, "softcap", 0)
	localWindowSize := onnxgomlx.GetIntAttrOr(node, "local_window_size", -1)
	doRotary := onnxgomlx.GetIntAttrOr(node, "do_rotary", 0) != 0
	rotaryInterleaved := onnxgomlx.GetIntAttrOr(node, "rotary_interleaved", 0) != 0

	if numHeads == 0 {
		exceptions.Panicf("GroupQueryAttention: num_heads attribute is required")
	}
	if kvNumHeads == 0 {
		exceptions.Panicf("GroupQueryAttention: kv_num_heads attribute is required")
	}

	var headSize int
	if key == nil && value == nil {
		totalHeads := numHeads + 2*kvNumHeads
		headSize = query.Shape().Dimensions[2] / totalHeads
		qDim := numHeads * headSize
		kvDim := kvNumHeads * headSize
		qkv := query
		query = Slice(qkv, AxisRange(), AxisRange(), AxisRange(0, qDim))
		key = Slice(qkv, AxisRange(), AxisRange(), AxisRange(qDim, qDim+kvDim))
		value = Slice(qkv, AxisRange(), AxisRange(), AxisRange(qDim+kvDim, qDim+2*kvDim))
	} else {
		headSize = query.Shape().Dimensions[2] / numHeads
	}

	query = reshape3DtoBHSD(query, numHeads, headSize)
	key = reshape3DtoBHSD(key, kvNumHeads, headSize)
	value = reshape3DtoBHSD(value, kvNumHeads, headSize)

	g := query.Graph()
	qSeqLenDim := query.Shape().Dimensions[2]

	// Share per-graph position/RoPE/mask helper nodes across all GQA layers that consume
	// the same seqlens_k / cos_cache / sin_cache inputs and sequence geometry, avoiding
	// 36x-72x redundant Sub/Add/Gather/GreaterOrEqual kernels per forward pass.
	gqaCache := func(key string, build func() *Node) *Node {
		if convertedOutputs != nil {
			if cached, ok := convertedOutputs[key]; ok && cached != nil && cached.Graph() == g {
				return cached
			}
		}
		v := build()
		if convertedOutputs != nil {
			convertedOutputs[key] = v
		}
		return v
	}

	var seqlensKKey string
	if seqlensK != nil {
		if len(node.Input) > 5 && node.Input[5] != "" {
			seqlensKKey = fmt.Sprintf("in:%s", node.Input[5])
		} else {
			seqlensKKey = fmt.Sprintf("id:%d", seqlensK.Id())
		}
		seqlensK = gqaCache("__gomlx_gqa_seqlens:"+seqlensKKey, func() *Node { return seqlensK })
	}

	qSeqKey := fmt.Sprintf("%d", qSeqLenDim)
	if qSeqLenDim <= 0 {
		qSeqKey = fmt.Sprintf("dyn:%d", query.Id())
	}

	qOffsets := gqaCache("__gomlx_gqa_qoff:"+qSeqKey, func() *Node {
		if qSeqLenDim > 0 {
			return Iota(g, shapes.Make(dtypes.Int32, qSeqLenDim), 0)
		}
		return DynamicIota(g, dtypes.Int32, 0, DimensionSpecFor(query, 2))
	})

	var startPos, posIDs, kvValidLen *Node
	var posKey string
	if seqlensK != nil {
		// seqlens_k[b] = total_valid_seq_len - 1, so current query starts at seqlens_k + 1 - qSeqLen.
		posKey = fmt.Sprintf("seq:%s:%s", seqlensKKey, qSeqKey)
		kvValidLen = gqaCache("__gomlx_gqa_kvlen:"+seqlensKKey, func() *Node {
			return AddScalar(seqlensK, 1) // [batch]
		})
		startPos = gqaCache("__gomlx_gqa_start:"+posKey, func() *Node {
			var qSeqLenNode *Node
			if qSeqLenDim > 0 {
				qSeqLenNode = Scalar(g, dtypes.Int32, int32(qSeqLenDim))
			} else {
				qSeqLenNode = ConvertDType(DimensionSize(query, 2), dtypes.Int32)
			}
			return Sub(kvValidLen, qSeqLenNode) // [batch]
		})
		posIDs = gqaCache("__gomlx_gqa_pos:"+posKey, func() *Node {
			return Add(ExpandDims(startPos, -1), ExpandDims(qOffsets, 0)) // [batch, qSeqLen]
		})
	} else if pastKey != nil && pastValue != nil {
		pastLenDim := pastKey.Shape().Dimensions[2]
		if pastLenDim > 0 {
			posKey = fmt.Sprintf("past:%d:%s", pastLenDim, qSeqKey)
		} else {
			posKey = fmt.Sprintf("pastdyn:%d:%s", pastKey.Id(), qSeqKey)
		}
		startPos = gqaCache("__gomlx_gqa_start:"+posKey, func() *Node {
			var pastLenNode *Node
			if pastLenDim > 0 {
				pastLenNode = Scalar(g, dtypes.Int32, int32(pastLenDim))
			} else {
				pastLenNode = ConvertDType(DimensionSize(pastKey, 2), dtypes.Int32)
			}
			return ExpandDims(pastLenNode, 0) // [1]
		})
		posIDs = gqaCache("__gomlx_gqa_pos:"+posKey, func() *Node {
			return Add(ExpandDims(startPos, -1), ExpandDims(qOffsets, 0)) // [1, qSeqLen]
		})
	} else {
		posKey = "zero:" + qSeqKey
		startPos = gqaCache("__gomlx_gqa_start:"+posKey, func() *Node {
			return Const(g, []int32{0})
		})
		posIDs = gqaCache("__gomlx_gqa_pos:"+posKey, func() *Node {
			return ExpandDims(qOffsets, 0) // [1, qSeqLen]
		})
	}

	if doRotary && cosCache != nil && sinCache != nil {
		cosName := fmt.Sprintf("id:%d", cosCache.Id())
		if len(node.Input) > 7 && node.Input[7] != "" {
			cosName = "in:" + node.Input[7]
		}
		sinName := fmt.Sprintf("id:%d", sinCache.Id())
		if len(node.Input) > 8 && node.Input[8] != "" {
			sinName = "in:" + node.Input[8]
		}
		posIdx := gqaCache("__gomlx_gqa_posidx:"+posKey, func() *Node {
			return ExpandDims(posIDs, -1) // [batch_or_1, qSeqLen, 1]
		})
		cos := gqaCache("__gomlx_gqa_cos:"+cosName+":"+posKey, func() *Node {
			return ExpandDims(Gather(cosCache, posIdx), 1)
		})
		sin := gqaCache("__gomlx_gqa_sin:"+sinName+":"+posKey, func() *Node {
			return ExpandDims(Gather(sinCache, posIdx), 1)
		})
		rope := pos.NewRoPEWithCosSin(cos, sin).WithInterleaved(rotaryInterleaved)
		query = rope.Encode(query, 2)
		key = rope.Encode(key, 2)
	}

	// Detect pre-allocated shared-buffer KV cache (past_present_share_buffer):
	// past_key has fixed capacity >= total_sequence_length and seqlens_k gives the write offset.
	useSharedBuffer := false
	if pastKey != nil && pastValue != nil && seqlensK != nil && pastKey.Shape().Dimensions[2] > 0 {
		if totalLen, ok := gqaConstInt(ctx, 6); ok && totalLen > 0 && pastKey.Shape().Dimensions[2] >= totalLen {
			useSharedBuffer = true
		}
	}

	presentKey := key
	presentValue := value
	if pastKey != nil && pastValue != nil {
		if useSharedBuffer {
			startPosScalar := gqaCache("__gomlx_gqa_start_scalar:"+posKey, func() *Node {
				return Reshape(Slice(startPos, AxisElem(0)))
			})
			zero := gqaCache("__gomlx_gqa_zero_i32", func() *Node {
				return Const(g, int32(0))
			})
			presentKey = DynamicUpdateSlice(pastKey, key, []*Node{zero, zero, startPosScalar, zero})
			presentValue = DynamicUpdateSlice(pastValue, value, []*Node{zero, zero, startPosScalar, zero})
		} else {
			presentKey = Concatenate([]*Node{pastKey, key}, 2)
			presentValue = Concatenate([]*Node{pastValue, value}, 2)
		}
	}

	scaleValue := float64(scale)
	if scale <= 0 {
		scaleValue = 1.0 / math.Sqrt(float64(headSize))
	}

	coreOpts := attention.CoreOptions{
		Scale:        scaleValue,
		ScoreSoftCap: float64(softcap),
	}

	// Fast decode path (single query token, no sliding window): pass QuerySeqLen=[1..1]
	// and KVSeqLen=seqlens_k+1 directly to FusedScaledDotProductAttention instead of
	// materializing a [B, 1, 1, kvCap] boolean mask. This eliminates the mask tensor and
	// lets Split-KV FlashDecoding partition only the active [0..seqlens_k] tokens.
	if qSeqLenDim == 1 && kvValidLen != nil && localWindowSize <= 0 &&
		(query.Shape().Dimensions[0] <= 0 || kvValidLen.Shape().Dimensions[0] == query.Shape().Dimensions[0]) {
		coreOpts.QuerySeqLen = gqaCache("__gomlx_gqa_qlen1:"+seqlensKKey, func() *Node {
			return OnesLike(kvValidLen)
		})
		coreOpts.KVSeqLen = kvValidLen
	} else {
		totalSeqLen := presentKey.Shape().Dimensions[2]
		kvKey := fmt.Sprintf("%d", totalSeqLen)
		if totalSeqLen <= 0 {
			kvKey = fmt.Sprintf("dyn:%d", presentKey.Id())
		}
		maskKey := fmt.Sprintf("__gomlx_gqa_mask:%s:%s:%d", posKey, kvKey, localWindowSize)
		coreOpts.AttentionMask = gqaCache(maskKey, func() *Node {
			var kvOffsets *Node
			if totalSeqLen > 0 {
				kvOffsets = Iota(g, shapes.Make(dtypes.Int32, totalSeqLen), 0)
			} else {
				kvOffsets = DynamicIota(g, dtypes.Int32, 0, DimensionSpecFor(presentKey, 2))
			}
			qPositions := ExpandDims(ExpandDims(posIDs, 1), -1) // [batch_or_1, 1, qSeqLen, 1]
			kvPositions := ExpandAxes(kvOffsets, 0, 1, 2)       // [1, 1, 1, kvTotalLen]
			mask := GreaterOrEqual(qPositions, kvPositions)
			if localWindowSize > 0 {
				dist := Sub(qPositions, kvPositions)
				mask = LogicalAnd(mask, LessThan(dist, Scalar(g, dtypes.Int32, int32(localWindowSize))))
			}
			return mask
		})
	}

	output, _ := attention.Core(query, presentKey, presentValue, attention.LayoutBHSD, coreOpts)

	output = TransposeAllDims(output, 0, 2, 1, 3)
	if output.Shape().IsDynamic() {
		output = DynamicReshape(output, DimensionSpecFor(output, 0), DimensionSpecFor(output, 1), StaticDim(numHeads*headSize))
	} else {
		outDims := output.Shape().Dimensions
		output = Reshape(output, outDims[0], outDims[1], numHeads*headSize)
	}

	if len(node.Output) >= 2 && node.Output[1] != "" {
		convertedOutputs[node.Output[1]] = presentKey
	}
	if len(node.Output) >= 3 && node.Output[2] != "" {
		convertedOutputs[node.Output[2]] = presentValue
	}

	return output
}
