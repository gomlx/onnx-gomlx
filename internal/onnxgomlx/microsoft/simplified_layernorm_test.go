// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package microsoft

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/graph/graphtest"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func TestSimplifiedLayerNormalization(t *testing.T) {
	graphtest.RunTestGraphFn(t, "SimplifiedLayerNormalization-basic", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}})
		scale := Const(g, []float32{1.0, 1.0, 1.0})

		node := &protos.NodeProto{
			Domain: onnxgomlx.DomainMicrosoft,
			OpType: "SimplifiedLayerNormalization",
		}
		inputs = []*Node{x, scale}
		outputs = []*Node{
			convertSimplifiedLayerNormalization(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][]float32{{0.4629, 0.9258, 1.3887}, {0.7895, 0.9869, 1.1843}},
	}, 1e-3)

	graphtest.RunTestGraphFn(t, "SimplifiedLayerNormalization-scale", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}})
		scale := Const(g, []float32{2.0, 2.0, 2.0})

		node := &protos.NodeProto{
			Domain: onnxgomlx.DomainMicrosoft,
			OpType: "SimplifiedLayerNormalization",
		}
		inputs = []*Node{x, scale}
		outputs = []*Node{
			convertSimplifiedLayerNormalization(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][]float32{{0.9258, 1.8516, 2.7775}, {1.5790, 1.9737, 2.3685}},
	}, 1e-3)

	graphtest.RunTestGraphFn(t, "SimplifiedLayerNormalization-3D", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][][]float32{
			{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}},
			{{7.0, 8.0, 9.0}, {10.0, 11.0, 12.0}},
		})
		scale := Const(g, []float32{1.0, 1.0, 1.0})

		node := &protos.NodeProto{
			Domain: onnxgomlx.DomainMicrosoft,
			OpType: "SimplifiedLayerNormalization",
			Attribute: []*protos.AttributeProto{
				{Name: "axis", Type: protos.AttributeProto_INT, I: -1},
			},
		}
		inputs = []*Node{x, scale}
		outputs = []*Node{
			convertSimplifiedLayerNormalization(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][][]float32{
			{{0.4629, 0.9258, 1.3887}, {0.7895, 0.9869, 1.1843}},
			{{0.8704, 0.9947, 1.1191}, {0.9071, 0.9978, 1.0885}},
		},
	}, 1e-3)
}

func TestSkipSimplifiedLayerNormalization(t *testing.T) {
	graphtest.RunTestGraphFn(t, "SkipSimplifiedLayerNormalization-basic", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{1.0, 2.0}})
		skip := Const(g, [][]float32{{3.0, 0.0}})
		gamma := Const(g, []float32{1.0, 1.0})

		node := &protos.NodeProto{
			Domain: onnxgomlx.DomainMicrosoft,
			OpType: "SkipSimplifiedLayerNormalization",
			Output: []string{"output", "", "", "input_skip_bias_sum"},
		}
		convertedOutputs := make(map[string]*Node)
		inputs = []*Node{x, skip, gamma}
		outputs = []*Node{
			convertSkipSimplifiedLayerNormalization(&onnxgomlx.OpContext{Node: node, Inputs: inputs, ConvertedOutputs: convertedOutputs}),
		}
		outputs = append(outputs, convertedOutputs["input_skip_bias_sum"])
		return
	}, []any{
		[][]float32{{1.2649, 0.6325}},
		[][]float32{{4.0, 2.0}},
	}, 1e-3)

	graphtest.RunTestGraphFn(t, "SkipSimplifiedLayerNormalization-bias", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{1.0, 2.0}})
		skip := Const(g, [][]float32{{3.0, 0.0}})
		gamma := Const(g, []float32{2.0, 2.0})
		bias := Const(g, []float32{0.0, 1.0})

		node := &protos.NodeProto{
			Domain: onnxgomlx.DomainMicrosoft,
			OpType: "SkipSimplifiedLayerNormalization",
			Output: []string{"output", "", "", "input_skip_bias_sum"},
		}
		convertedOutputs := make(map[string]*Node)
		inputs = []*Node{x, skip, gamma, bias}
		outputs = []*Node{
			convertSkipSimplifiedLayerNormalization(&onnxgomlx.OpContext{Node: node, Inputs: inputs, ConvertedOutputs: convertedOutputs}),
		}
		outputs = append(outputs, convertedOutputs["input_skip_bias_sum"])
		return
	}, []any{
		[][]float32{{2.2627, 1.6971}},
		[][]float32{{4.0, 3.0}},
	}, 1e-3)
}
