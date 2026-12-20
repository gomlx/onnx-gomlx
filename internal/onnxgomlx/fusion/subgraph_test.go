// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusion

import (
	"math"
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSubGraphFusionInLoop(t *testing.T) {
	const (
		batch = 2
		dim   = 8
	)
	makeWeights := func(seed float32, n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(math.Sin(float64(seed+float32(i)*0.37))) * 0.25
		}
		return out
	}

	// Loop body runs 3 iterations:
	//   q = h @ wq + bq
	//   k = h @ wk + bk
	//   v = h @ wv + bv
	//   sum = q + k + v
	//   fc = sum @ wfc + bfc
	//   next_h = GELU(fc)
	// Verifies QKVDense, Dense, and GELU fusion inside ConvertSubGraph, plus
	// PrepareSubGraphCaptures & FreeUnusedVariables handling of synthesized __fused_wQKV_*.
	body := &protos.GraphProto{
		Name: "decoder_step",
		Input: []*protos.ValueInfoProto{
			makeTypedValueInfo("iter", protos.TensorProto_INT64, []int64{}),
			makeTypedValueInfo("cond_in", protos.TensorProto_BOOL, []int64{}),
			makeValueInfo("h_in", []int64{batch, dim}),
		},
		Output: []*protos.ValueInfoProto{
			makeTypedValueInfo("cond_out", protos.TensorProto_BOOL, []int64{}),
			makeValueInfo("h_out", []int64{batch, dim}),
		},
		Node: []*protos.NodeProto{
			{OpType: "Identity", Input: []string{"cond_in"}, Output: []string{"cond_out"}},
			// Q, K, V projections sharing h_in:
			{OpType: "MatMul", Input: []string{"h_in", "wq"}, Output: []string{"q_mm"}},
			{OpType: "Add", Input: []string{"q_mm", "bq"}, Output: []string{"q"}},
			{OpType: "MatMul", Input: []string{"h_in", "wk"}, Output: []string{"k_mm"}},
			{OpType: "Add", Input: []string{"k_mm", "bk"}, Output: []string{"k"}},
			{OpType: "MatMul", Input: []string{"h_in", "wv"}, Output: []string{"v_mm"}},
			{OpType: "Add", Input: []string{"v_mm", "bv"}, Output: []string{"v"}},
			// Combine Q + K + V:
			{OpType: "Add", Input: []string{"q", "k"}, Output: []string{"qk"}},
			{OpType: "Add", Input: []string{"qk", "v"}, Output: []string{"qkv_sum"}},
			// Dense + exact GELU:
			{OpType: "MatMul", Input: []string{"qkv_sum", "wfc"}, Output: []string{"fc_mm"}},
			{OpType: "Add", Input: []string{"fc_mm", "bfc"}, Output: []string{"fc"}},
			{OpType: "Div", Input: []string{"fc", "sqrt2"}, Output: []string{"fc_div"}},
			{OpType: "Erf", Input: []string{"fc_div"}, Output: []string{"fc_erf"}},
			{OpType: "Add", Input: []string{"fc_erf", "one"}, Output: []string{"fc_add1"}},
			{OpType: "Mul", Input: []string{"fc", "fc_add1"}, Output: []string{"fc_mul"}},
			{OpType: "Mul", Input: []string{"fc_mul", "half"}, Output: []string{"h_out"}},
		},
	}

	rootGraph := &protos.GraphProto{
		Name: "loop_fusion_root",
		Input: []*protos.ValueInfoProto{
			makeValueInfo("x", []int64{batch, dim}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("y", []int64{batch, dim}),
		},
		Initializer: []*protos.TensorProto{
			{
				Name:      "trip_count",
				Dims:      []int64{},
				DataType:  int32(protos.TensorProto_INT64),
				Int64Data: []int64{3},
			},
			{
				Name:      "cond_init",
				Dims:      []int64{},
				DataType:  int32(protos.TensorProto_BOOL),
				Int32Data: []int32{1},
			},
			makeFloatTensorProto("wq", []int64{dim, dim}, makeWeights(1, dim*dim)),
			makeFloatTensorProto("bq", []int64{dim}, makeWeights(2, dim)),
			makeFloatTensorProto("wk", []int64{dim, dim}, makeWeights(3, dim*dim)),
			makeFloatTensorProto("bk", []int64{dim}, makeWeights(4, dim)),
			makeFloatTensorProto("wv", []int64{dim, dim}, makeWeights(5, dim*dim)),
			makeFloatTensorProto("bv", []int64{dim}, makeWeights(6, dim)),
			makeFloatTensorProto("wfc", []int64{dim, dim}, makeWeights(7, dim*dim)),
			makeFloatTensorProto("bfc", []int64{dim}, makeWeights(8, dim)),
			makeScalarFloatTensorProto("sqrt2", float32(math.Sqrt2)),
			makeScalarFloatTensorProto("one", 1.0),
			makeScalarFloatTensorProto("half", 0.5),
		},
		Node: []*protos.NodeProto{
			{
				OpType: "Loop",
				Name:   "decoder_loop",
				Input:  []string{"trip_count", "cond_init", "x"},
				Output: []string{"y"},
				Attribute: []*protos.AttributeProto{{
					Name: "body",
					Type: protos.AttributeProto_GRAPH,
					G:    body,
				}},
			},
		},
	}

	m := buildTestModel(t, rootGraph)
	require.NotEmpty(t, m.SubGraphFusions, "expected subgraph fusions to be detected for Loop body")

	var foundQKV, foundDenseGelu bool
	for _, subMap := range m.SubGraphFusions {
		for _, cand := range subMap {
			switch cand.Name() {
			case "QKVDense":
				foundQKV = true
			case "DenseGelu":
				foundDenseGelu = true
			}
		}
	}
	assert.True(t, foundQKV, "expected QKVDense fusion inside Loop body")
	assert.True(t, foundDenseGelu, "expected DenseGelu fusion inside Loop body")

	// Verify FreeUnusedVariables keeps the synthesized __fused_wQKV_* weight needed by the Loop body.
	m.FreeUnusedVariables()
	hasFusedQKVVar := false
	for name := range m.VariableNameToValue {
		if len(name) >= 12 && name[:12] == "__fused_wQKV" {
			hasFusedQKVVar = true
			break
		}
	}
	assert.True(t, hasFusedQKVVar, "expected FreeUnusedVariables to retain synthesized __fused_wQKV_* initializer")

	// Verify DisableFusion clears subgraph fusions too.
	mDisabled := buildTestModel(t, rootGraph)
	mDisabled.DisableFusion()
	assert.Empty(t, mDisabled.SubGraphFusions)

	// Verify numerical parity between fused and unfused execution (and FreeUnusedVariables safety).
	xData := makeWeights(10, batch*dim)
	xTensor := tensors.FromFlatDataAndDimensions(xData, batch, dim)
	runFusedVsUnfused(t, rootGraph, map[string]*tensors.Tensor{"x": xTensor})
}
