// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package microsoft

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/graph/graphtest"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func TestRotaryEmbedding(t *testing.T) {
	graphtest.RunTestGraphFn(t, "RotaryEmbedding-4D-basic", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][][][]float32{{{{1.0, 0.0, 0.0, 0.0}, {0.0, 1.0, 0.0, 0.0}}}})
		cosCache := Const(g, [][]float32{{1.0, 1.0}, {0.0, 1.0}})
		sinCache := Const(g, [][]float32{{0.0, 0.0}, {1.0, 0.0}})
		positionIds := Const(g, [][]int64{{0, 1}})

		node := &protos.NodeProto{Domain: onnxgomlx.DomainMicrosoft, OpType: "RotaryEmbedding"}
		inputs = []*Node{x, positionIds, cosCache, sinCache}
		outputs = []*Node{
			convertRotaryEmbedding(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][][][]float32{{{{1.0, 0.0, 0.0, 0.0}, {0.0, 1.0, 0.0, 0.0}}}},
	}, 1e-5)

	graphtest.RunTestGraphFn(t, "RotaryEmbedding-with-position-ids", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][][][]float32{{{{1.0, 2.0, 3.0, 4.0}, {5.0, 6.0, 7.0, 8.0}}}})
		cosCache := Const(g, [][]float32{{1.0, 1.0}, {0.5, 0.5}, {0.0, 0.0}})
		sinCache := Const(g, [][]float32{{0.0, 0.0}, {0.5, 0.5}, {1.0, 1.0}})
		positionIds := Const(g, [][]int64{{0, 2}})

		node := &protos.NodeProto{Domain: onnxgomlx.DomainMicrosoft, OpType: "RotaryEmbedding"}
		inputs = []*Node{x, positionIds, cosCache, sinCache}
		outputs = []*Node{
			convertRotaryEmbedding(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][][][]float32{{{{1.0, 2.0, 3.0, 4.0}, {-7.0, -8.0, 5.0, 6.0}}}},
	}, 1e-5)

	graphtest.RunTestGraphFn(t, "RotaryEmbedding-with-position-offset", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][][][]float32{{{{1.0, 2.0, 3.0, 4.0}, {5.0, 6.0, 7.0, 8.0}}}})
		cosCache := Const(g, [][]float32{{1.0, 1.0}, {0.5, 0.5}, {0.0, 0.0}})
		sinCache := Const(g, [][]float32{{0.0, 0.0}, {0.5, 0.5}, {1.0, 1.0}})
		positionIds := Const(g, []int64{1})

		node := &protos.NodeProto{Domain: onnxgomlx.DomainMicrosoft, OpType: "RotaryEmbedding"}
		inputs = []*Node{x, positionIds, cosCache, sinCache}
		outputs = []*Node{
			convertRotaryEmbedding(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][][][]float32{{{{-1.0, -1.0, 2.0, 3.0}, {-7.0, -8.0, 5.0, 6.0}}}},
	}, 1e-5)

	graphtest.RunTestGraphFn(t, "RotaryEmbedding-3D-with-position-offset", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][][]float32{{{1.0, 2.0, 3.0, 4.0}, {5.0, 6.0, 7.0, 8.0}}})
		cosCache := Const(g, [][]float32{{1.0, 1.0}, {0.5, 0.5}, {0.0, 0.0}})
		sinCache := Const(g, [][]float32{{0.0, 0.0}, {0.5, 0.5}, {1.0, 1.0}})
		positionIds := Const(g, []int64{0})

		node := &protos.NodeProto{Domain: onnxgomlx.DomainMicrosoft, OpType: "RotaryEmbedding"}
		inputs = []*Node{x, positionIds, cosCache, sinCache}
		outputs = []*Node{
			convertRotaryEmbedding(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][][]float32{{{1.0, 2.0, 3.0, 4.0}, {-1.0, -1.0, 6.0, 7.0}}},
	}, 1e-5)

	graphtest.RunTestGraphFn(t, "RotaryEmbedding-interleaved", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][][][]float32{{{{1.0, 2.0, 3.0, 4.0}}}})
		cosCache := Const(g, [][]float32{{0.5, 0.5}})
		sinCache := Const(g, [][]float32{{0.5, 0.5}})
		positionIds := Const(g, [][]int64{{0}})

		node := &protos.NodeProto{
			Domain: onnxgomlx.DomainMicrosoft,
			OpType: "RotaryEmbedding",
			Attribute: []*protos.AttributeProto{
				{Name: "interleaved", Type: protos.AttributeProto_INT, I: 1},
			},
		}
		inputs = []*Node{x, positionIds, cosCache, sinCache}
		outputs = []*Node{
			convertRotaryEmbedding(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][][][]float32{{{{-0.5, 1.5, -0.5, 3.5}}}},
	}, 1e-5)

	graphtest.RunTestGraphFn(t, "RotaryEmbedding-3D-derive-num-heads", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][][]float32{{{1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0}}})
		cosCache := Const(g, [][]float32{{1.0, 1.0}, {0.0, 1.0}})
		sinCache := Const(g, [][]float32{{0.0, 0.0}, {1.0, 0.0}})
		positionIds := Const(g, [][]int64{{0, 1}})

		node := &protos.NodeProto{Domain: onnxgomlx.DomainMicrosoft, OpType: "RotaryEmbedding"}
		inputs = []*Node{x, positionIds, cosCache, sinCache}
		outputs = []*Node{
			convertRotaryEmbedding(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][][]float32{{{1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0}}},
	}, 1e-5)
}
