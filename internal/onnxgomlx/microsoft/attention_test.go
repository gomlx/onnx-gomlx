// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package microsoft

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/graph/graphtest"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func TestMultiHeadAttention(t *testing.T) {
	graphtest.RunTestGraphFn(t, "MultiHeadAttention-4D-basic", func(g *Graph) (inputs, outputs []*Node) {
		q := Const(g, [][][][]float32{{{{1.0, 0.0}, {0.0, 1.0}}}})
		k := Const(g, [][][][]float32{{{{1.0, 0.0}, {0.0, 1.0}}}})
		v := Const(g, [][][][]float32{{{{1.0, 2.0}, {3.0, 4.0}}}})

		node := &protos.NodeProto{Domain: onnxgomlx.DomainMicrosoft, OpType: "MultiHeadAttention"}
		inputs = []*Node{q, k, v}
		outputs = []*Node{
			convertMultiHeadAttention(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][][][]float32{{{{1.6605, 2.6605}, {2.3395, 3.3395}}}},
	}, 1e-3)

	graphtest.RunTestGraphFn(t, "MultiHeadAttention-3D", func(g *Graph) (inputs, outputs []*Node) {
		q := Const(g, [][][]float32{{{1.0, 0.0, 0.0, 1.0}, {0.0, 1.0, 1.0, 0.0}}})
		k := Const(g, [][][]float32{{{1.0, 0.0, 0.0, 1.0}, {0.0, 1.0, 1.0, 0.0}}})
		v := Const(g, [][][]float32{{{1.0, 2.0, 3.0, 4.0}, {5.0, 6.0, 7.0, 8.0}}})

		node := &protos.NodeProto{
			Domain: onnxgomlx.DomainMicrosoft,
			OpType: "MultiHeadAttention",
			Attribute: []*protos.AttributeProto{
				{Name: "num_heads", Type: protos.AttributeProto_INT, I: 2},
			},
		}
		inputs = []*Node{q, k, v}
		outputs = []*Node{
			convertMultiHeadAttention(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][][]float32{{{2.3210, 3.3210, 4.3210, 5.3210}, {3.6790, 4.6790, 5.6790, 6.6790}}},
	}, 1e-3)

	graphtest.RunTestGraphFn(t, "MultiHeadAttention-with-mask", func(g *Graph) (inputs, outputs []*Node) {
		q := Const(g, [][][][]float32{{{{1.0, 0.0}, {0.0, 1.0}}}})
		k := Const(g, [][][][]float32{{{{1.0, 0.0}, {0.0, 1.0}}}})
		v := Const(g, [][][][]float32{{{{1.0, 2.0}, {3.0, 4.0}}}})
		mask := Const(g, [][][][]float32{{{{0.0, -10000.0}, {0.0, 0.0}}}})

		node := &protos.NodeProto{Domain: onnxgomlx.DomainMicrosoft, OpType: "MultiHeadAttention"}
		inputs = []*Node{q, k, v, mask}
		outputs = []*Node{
			convertMultiHeadAttention(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][][][]float32{{{{1.0, 2.0}, {2.3395, 3.3395}}}},
	}, 1e-3)
}

func TestGroupQueryAttention(t *testing.T) {
	graphtest.RunTestGraphFn(t, "GQA-basic", func(g *Graph) (inputs, outputs []*Node) {
		q := Const(g, [][][]float32{{{1, 0, 0, 1}, {0, 1, 1, 0}}})
		k := Const(g, [][][]float32{{{1, 0}, {0, 1}}})
		v := Const(g, [][][]float32{{{1, 2}, {3, 4}}})

		node := &protos.NodeProto{
			Domain: onnxgomlx.DomainMicrosoft,
			OpType: "GroupQueryAttention",
			Output: []string{"output", "present_key", "present_value"},
			Attribute: []*protos.AttributeProto{
				{Name: "num_heads", Type: protos.AttributeProto_INT, I: 2},
				{Name: "kv_num_heads", Type: protos.AttributeProto_INT, I: 1},
			},
		}

		convertedOutputs := make(map[string]*Node)
		inputs = []*Node{q, k, v}
		result := convertGroupQueryAttention(&onnxgomlx.OpContext{Node: node, Inputs: inputs, ConvertedOutputs: convertedOutputs})

		outputs = []*Node{
			result,
			convertedOutputs["present_key"],
			convertedOutputs["present_value"],
		}
		return
	}, []any{
		[][][]float32{{{1.0, 2.0, 1.0, 2.0}, {2.3395, 3.3395, 1.6605, 2.6605}}},
		[][][][]float32{{{{1, 0}, {0, 1}}}},
		[][][][]float32{{{{1, 2}, {3, 4}}}},
	}, 1e-3)

	graphtest.RunTestGraphFn(t, "GQA-sliding-window", func(g *Graph) (inputs, outputs []*Node) {
		q := Const(g, [][][]float32{{{1, 0}, {0, 1}, {1, 1}}})
		k := Const(g, [][][]float32{{{1, 0}, {0, 1}, {1, 1}}})
		v := Const(g, [][][]float32{{{1, 0}, {0, 1}, {0.5, 0.5}}})

		node := &protos.NodeProto{
			Domain: onnxgomlx.DomainMicrosoft,
			OpType: "GroupQueryAttention",
			Output: []string{"output", "present_key", "present_value"},
			Attribute: []*protos.AttributeProto{
				{Name: "num_heads", Type: protos.AttributeProto_INT, I: 1},
				{Name: "kv_num_heads", Type: protos.AttributeProto_INT, I: 1},
				{Name: "local_window_size", Type: protos.AttributeProto_INT, I: 1},
				{Name: "scale", Type: protos.AttributeProto_FLOAT, F: 1.0},
			},
		}

		convertedOutputs := make(map[string]*Node)
		inputs = []*Node{q, k, v}
		result := convertGroupQueryAttention(&onnxgomlx.OpContext{Node: node, Inputs: inputs, ConvertedOutputs: convertedOutputs})

		outputs = []*Node{result}
		return
	}, []any{
		[][][]float32{{{1, 0}, {0, 1}, {0.5, 0.5}}},
	}, 1e-3)

	graphtest.RunTestGraphFn(t, "GQA-kv-cache", func(g *Graph) (inputs, outputs []*Node) {
		q := Const(g, [][][]float32{{{0, 1}}})
		k := Const(g, [][][]float32{{{1, 1}}})
		v := Const(g, [][][]float32{{{0.5, 0.5}}})
		pastK := Const(g, [][][][]float32{{{{1, 0}}}})
		pastV := Const(g, [][][][]float32{{{{1, 0}}}})

		node := &protos.NodeProto{
			Domain: onnxgomlx.DomainMicrosoft,
			OpType: "GroupQueryAttention",
			Output: []string{"output", "present_key", "present_value"},
			Attribute: []*protos.AttributeProto{
				{Name: "num_heads", Type: protos.AttributeProto_INT, I: 1},
				{Name: "kv_num_heads", Type: protos.AttributeProto_INT, I: 1},
				{Name: "scale", Type: protos.AttributeProto_FLOAT, F: 1.0},
			},
		}

		convertedOutputs := make(map[string]*Node)
		inputs = []*Node{q, k, v, pastK, pastV}
		result := convertGroupQueryAttention(&onnxgomlx.OpContext{Node: node, Inputs: inputs, ConvertedOutputs: convertedOutputs})

		outputs = []*Node{
			result,
			convertedOutputs["present_key"],
			convertedOutputs["present_value"],
		}
		return
	}, []any{
		[][][]float32{{{0.6345, 0.3655}}},
		[][][][]float32{{{{1, 0}, {1, 1}}}},
		[][][][]float32{{{{1, 0}, {0.5, 0.5}}}},
	}, 1e-3)

	// Shared-buffer KV cache (past_present_share_buffer): prefill 2 tokens into capacity-4 buffer,
	// then decode 1 token at position 2, verifying parity with growing KV cache.
	graphtest.RunTestGraphFn(t, "GQA-shared-buffer-kv-cache", func(g *Graph) (inputs, outputs []*Node) {
		// Decode step at pos=1: pastK/pastV have capacity 4 with valid entry at index 0.
		q := Const(g, [][][]float32{{{0, 1}}})
		k := Const(g, [][][]float32{{{1, 1}}})
		v := Const(g, [][][]float32{{{0.5, 0.5}}})
		pastK := Const(g, [][][][]float32{{{{1, 0}, {99, 99}, {99, 99}, {99, 99}}}})
		pastV := Const(g, [][][][]float32{{{{1, 0}, {99, 99}, {99, 99}, {99, 99}}}})
		seqlensK := Const(g, []int32{1})     // total_valid = 2 => seqlens_k = 1
		totalSeqLen := Const(g, int32(4))    // buffer capacity = 4

		node := &protos.NodeProto{
			Domain: onnxgomlx.DomainMicrosoft,
			OpType: "GroupQueryAttention",
			Output: []string{"output", "present_key", "present_value"},
			Attribute: []*protos.AttributeProto{
				{Name: "num_heads", Type: protos.AttributeProto_INT, I: 1},
				{Name: "kv_num_heads", Type: protos.AttributeProto_INT, I: 1},
				{Name: "scale", Type: protos.AttributeProto_FLOAT, F: 1.0},
			},
		}

		convertedOutputs := make(map[string]*Node)
		inputs = []*Node{q, k, v, pastK, pastV, seqlensK, totalSeqLen}
		result := convertGroupQueryAttention(&onnxgomlx.OpContext{Node: node, Inputs: inputs, ConvertedOutputs: convertedOutputs})

		outputs = []*Node{
			result,
			convertedOutputs["present_key"],
			convertedOutputs["present_value"],
		}
		return
	}, []any{
		// Must match GQA-kv-cache output exactly (garbage slots [2..3] masked out!).
		[][][]float32{{{0.6345, 0.3655}}},
		[][][][]float32{{{{1, 0}, {1, 1}, {99, 99}, {99, 99}}}},
		[][][][]float32{{{{1, 0}, {0.5, 0.5}, {99, 99}, {99, 99}}}},
	}, 1e-3)

	// GQA with do_rotary=1 using cos_cache and sin_cache (90-degree rotation at pos=1).
	graphtest.RunTestGraphFn(t, "GQA-do-rotary", func(g *Graph) (inputs, outputs []*Node) {
		// 2 tokens, head_dim=2, num_heads=1, kv_num_heads=1.
		// pos 0: cos=1, sin=0 -> identity: q0=[1,0], k0=[1,0]
		// pos 1: cos=0, sin=1 -> 90 deg: (x0,x1)->(-x1,x0): q1=[1,0]->[0,1], k1=[1,0]->[0,1]
		q := Const(g, [][][]float32{{{1, 0}, {1, 0}}})
		k := Const(g, [][][]float32{{{1, 0}, {1, 0}}})
		v := Const(g, [][][]float32{{{1, 0}, {0, 1}}})
		seqlensK := Const(g, []int32{1})
		totalSeqLen := Const(g, int32(2))
		cosCache := Const(g, [][]float32{{1}, {0}, {-1}})
		sinCache := Const(g, [][]float32{{0}, {1}, {0}})

		node := &protos.NodeProto{
			Domain: onnxgomlx.DomainMicrosoft,
			OpType: "GroupQueryAttention",
			Output: []string{"output", "present_key", "present_value"},
			Attribute: []*protos.AttributeProto{
				{Name: "num_heads", Type: protos.AttributeProto_INT, I: 1},
				{Name: "kv_num_heads", Type: protos.AttributeProto_INT, I: 1},
				{Name: "scale", Type: protos.AttributeProto_FLOAT, F: 1.0},
				{Name: "do_rotary", Type: protos.AttributeProto_INT, I: 1},
				{Name: "rotary_interleaved", Type: protos.AttributeProto_INT, I: 0},
			},
		}

		convertedOutputs := make(map[string]*Node)
		opInputs := []*Node{q, k, v, nil, nil, seqlensK, totalSeqLen, cosCache, sinCache}
		result := convertGroupQueryAttention(&onnxgomlx.OpContext{Node: node, Inputs: opInputs, ConvertedOutputs: convertedOutputs})

		inputs = []*Node{q, k, v, seqlensK, totalSeqLen, cosCache, sinCache}
		outputs = []*Node{
			result,
			convertedOutputs["present_key"],
		}
		return
	}, []any{
		// pos 0: attends only to pos 0 => v0 = [1, 0]
		// pos 1: q1=[0,1], k0=[1,0] (dot=0), k1=[0,1] (dot=1) => softmax([0,1])=[0.26894, 0.73106]
		[][][]float32{{{1.0, 0.0}, {0.26894, 0.73106}}},
		// Rotated keys stored in present_key:
		[][][][]float32{{{{1, 0}, {0, 1}}}},
	}, 1e-3)
}
