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
}
