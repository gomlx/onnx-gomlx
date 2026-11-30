// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusion

import (
	"math"
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
)

// makeSDPAGraph builds a standard post-scaled SDPA graph:
//
//	Transpose(K) → MatMul(Q, K^T) → Div(·, scale) → [Add(·, mask)] → Softmax(-1) → MatMul(·, V)
//
// If maskDims is nil, no mask Add node is included.
func makeSDPAGraph(maskDims []int64) *protos.GraphProto {
	sqrtD := float32(math.Sqrt(8))

	inputs := []*protos.ValueInfoProto{
		makeValueInfo("Q", []int64{1, 2, 4, 8}),
		makeValueInfo("K", []int64{1, 2, 4, 8}),
		makeValueInfo("V", []int64{1, 2, 4, 8}),
	}
	if maskDims != nil {
		inputs = append(inputs, makeValueInfo("mask", maskDims))
	}

	valueInfos := []*protos.ValueInfoProto{
		makeValueInfo("K_T", []int64{1, 2, 8, 4}),
		makeValueInfo("qk", []int64{1, 2, 4, 4}),
		makeValueInfo("qk_scaled", []int64{1, 2, 4, 4}),
		makeValueInfo("attn_weights", []int64{1, 2, 4, 4}),
	}

	nodes := []*protos.NodeProto{
		{
			OpType: "Transpose", Input: []string{"K"}, Output: []string{"K_T"},
			Attribute: []*protos.AttributeProto{
				{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 1, 3, 2}},
			},
		},
		{OpType: "MatMul", Input: []string{"Q", "K_T"}, Output: []string{"qk"}},
		{OpType: "Div", Input: []string{"qk", "scale_val"}, Output: []string{"qk_scaled"}},
	}

	softmaxInput := "qk_scaled"
	if maskDims != nil {
		valueInfos = append(valueInfos, makeValueInfo("qk_masked", []int64{1, 2, 4, 4}))
		nodes = append(nodes, &protos.NodeProto{
			OpType: "Add", Input: []string{"qk_scaled", "mask"}, Output: []string{"qk_masked"},
		})
		softmaxInput = "qk_masked"
	}

	nodes = append(nodes,
		&protos.NodeProto{
			OpType: "Softmax", Input: []string{softmaxInput}, Output: []string{"attn_weights"},
			Attribute: []*protos.AttributeProto{
				{Name: "axis", Type: protos.AttributeProto_INT, I: -1},
			},
		},
		&protos.NodeProto{OpType: "MatMul", Input: []string{"attn_weights", "V"}, Output: []string{"output"}},
	)

	return &protos.GraphProto{
		Input:  inputs,
		Output: []*protos.ValueInfoProto{makeValueInfo("output", []int64{1, 2, 4, 8})},
		Initializer: []*protos.TensorProto{
			makeScalarFloatTensorProto("scale_val", sqrtD),
		},
		ValueInfo: valueInfos,
		Node:      nodes,
	}
}

// makePreScaledSDPAGraph builds a pre-scaled SDPA graph (Snowflake arctic-embed style):
//
//	Transpose(Q,[0,2,1,3]) → Mul(·,s) → MatMul(·,·) → Add(mask) → Softmax(-1) → MatMul(·,V)
//	Transpose(K,[0,2,3,1]) → Mul(·,s) ↗
func makePreScaledSDPAGraph() *protos.GraphProto {
	scaleVal := float32(0.35355339) // ≈ 1/sqrt(8)

	return &protos.GraphProto{
		Input: []*protos.ValueInfoProto{
			// Q, K in [batch, seqLen, numHeads, headDim] before transpose
			makeValueInfo("Q_raw", []int64{1, 4, 2, 8}),
			makeValueInfo("K_raw", []int64{1, 4, 2, 8}),
			makeValueInfo("V", []int64{1, 2, 4, 8}),
			makeValueInfo("mask", []int64{1, 1, 4, 4}), // rank 4
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("output", []int64{1, 2, 4, 8}),
		},
		Initializer: []*protos.TensorProto{
			makeScalarFloatTensorProto("scale_s", scaleVal),
		},
		ValueInfo: []*protos.ValueInfoProto{
			makeValueInfo("Q_t", []int64{1, 2, 4, 8}),
			makeValueInfo("Q_scaled", []int64{1, 2, 4, 8}),
			makeValueInfo("K_t", []int64{1, 2, 8, 4}),
			makeValueInfo("K_scaled", []int64{1, 2, 8, 4}),
			makeValueInfo("qk", []int64{1, 2, 4, 4}),
			makeValueInfo("qk_masked", []int64{1, 2, 4, 4}),
			makeValueInfo("attn_weights", []int64{1, 2, 4, 4}),
		},
		Node: []*protos.NodeProto{
			{
				OpType: "Transpose", Input: []string{"Q_raw"}, Output: []string{"Q_t"},
				Attribute: []*protos.AttributeProto{
					{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 2, 1, 3}},
				},
			},
			{OpType: "Mul", Input: []string{"Q_t", "scale_s"}, Output: []string{"Q_scaled"}},
			{
				OpType: "Transpose", Input: []string{"K_raw"}, Output: []string{"K_t"},
				Attribute: []*protos.AttributeProto{
					{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 2, 3, 1}},
				},
			},
			{OpType: "Mul", Input: []string{"K_t", "scale_s"}, Output: []string{"K_scaled"}},
			{OpType: "MatMul", Input: []string{"Q_scaled", "K_scaled"}, Output: []string{"qk"}},
			{OpType: "Add", Input: []string{"qk", "mask"}, Output: []string{"qk_masked"}},
			{
				OpType: "Softmax", Input: []string{"qk_masked"}, Output: []string{"attn_weights"},
				Attribute: []*protos.AttributeProto{
					{Name: "axis", Type: protos.AttributeProto_INT, I: -1},
				},
			},
			{OpType: "MatMul", Input: []string{"attn_weights", "V"}, Output: []string{"output"}},
		},
	}
}

// testSDPADetectPattern tests that the SDPA pattern is detected correctly.
func testSDPADetectPattern(t *testing.T) {
	graph := makeSDPAGraph(nil)
	m := buildTestModel(t, graph)

	require.Len(t, m.DetectedFusions, 1, "expected 1 fusion")
	cand := m.DetectedFusions["output"]
	require.NotNil(t, cand, "expected fusion for 'output'")
	assert.Equal(t, "SDPA", cand.Name())

	sdpa, ok := cand.(*sdpaCandidate)
	require.True(t, ok)
	p := sdpa.params
	assert.Equal(t, "Q", p.QInputName)
	assert.Equal(t, "K", p.KInputName)
	assert.Equal(t, "V", p.VInputName)
	assert.Equal(t, "", p.MaskInputName)
	sqrtD := math.Sqrt(8)
	assert.InDelta(t, 1.0/sqrtD, p.Scale, 1e-6)
	assert.Equal(t, 2, p.NumHeads)
	assert.Equal(t, 2, p.NumKVHeads)
}

// testSDPADetectPatternWithMask tests SDPA detection with an attention mask.
func testSDPADetectPatternWithMask(t *testing.T) {
	graph := makeSDPAGraph([]int64{4, 4})
	m := buildTestModel(t, graph)

	require.Len(t, m.DetectedFusions, 1)
	cand := m.DetectedFusions["output"]
	require.NotNil(t, cand)
	assert.Equal(t, "SDPA", cand.Name())

	sdpa, ok := cand.(*sdpaCandidate)
	require.True(t, ok)
	assert.Equal(t, "mask", sdpa.params.MaskInputName)
}

// testSDPARank4Mask tests that SDPA fusion works with rank-4 masks (broadcast via strides).
func testSDPARank4Mask(t *testing.T) {
	graph := makeSDPAGraph([]int64{1, 1, 4, 4})
	m := buildTestModel(t, graph)

	require.Len(t, m.DetectedFusions, 1, "expected 1 fusion for rank-4 mask")
	cand := m.DetectedFusions["output"]
	require.NotNil(t, cand)

	sdpa, ok := cand.(*sdpaCandidate)
	require.True(t, ok)
	assert.Equal(t, "mask", sdpa.params.MaskInputName)
}

// testSDPASkippedForRank5Mask tests that SDPA fusion is skipped when mask rank > 4.
func testSDPASkippedForRank5Mask(t *testing.T) {
	graph := makeSDPAGraph([]int64{1, 1, 1, 4, 4})
	m := buildTestModel(t, graph)

	assert.Len(t, m.DetectedFusions, 0, "expected no fusions for rank-5 mask")
}

// testSDPADetectPreScaled tests detection of the pre-scaled Q/K pattern
// with rank-4 mask (Snowflake arctic-embed style).
func testSDPADetectPreScaled(t *testing.T) {
	scaleVal := float32(0.35355339) // ≈ 1/sqrt(8)
	graph := makePreScaledSDPAGraph()
	m := buildTestModel(t, graph)

	require.Len(t, m.DetectedFusions, 1, "expected 1 fusion for pre-scaled SDPA")
	cand := m.DetectedFusions["output"]
	require.NotNil(t, cand)
	assert.Equal(t, "SDPA", cand.Name())

	sdpa, ok := cand.(*sdpaCandidate)
	require.True(t, ok)
	p := sdpa.params
	assert.Equal(t, "Q_t", p.QInputName)
	assert.Equal(t, "K_raw", p.KInputName)
	assert.Equal(t, "V", p.VInputName)
	assert.Equal(t, "mask", p.MaskInputName)
	assert.InDelta(t, float64(scaleVal)*float64(scaleVal), p.Scale, 1e-6)
	assert.Equal(t, 2, p.NumHeads)
	assert.Equal(t, 2, p.NumKVHeads)
	assert.True(t, p.KNeedsHeadsFirst)
}

// testSDPAIntegration runs the fused SDPA path and compares with unfused output.
func testSDPAIntegration(t *testing.T) {
	graph := makeSDPAGraph(nil)
	graph.Name = "sdpa_test"

	qData := make([]float32, 1*2*4*8)
	kData := make([]float32, 1*2*4*8)
	vData := make([]float32, 1*2*4*8)
	for i := range qData {
		qData[i] = float32(i%7) * 0.1
		kData[i] = float32(i%5) * 0.1
		vData[i] = float32(i%3) * 0.1
	}

	runFusedVsUnfused(t, graph, map[string]*tensors.Tensor{
		"Q": tensors.FromFlatDataAndDimensions(qData, 1, 2, 4, 8),
		"K": tensors.FromFlatDataAndDimensions(kData, 1, 2, 4, 8),
		"V": tensors.FromFlatDataAndDimensions(vData, 1, 2, 4, 8),
	})
}

// testSDPAPreScaledIntegration runs the pre-scaled SDPA path and compares with unfused output.
func testSDPAPreScaledIntegration(t *testing.T) {
	graphProto := makePreScaledSDPAGraph()
	graphProto.Name = "prescaled_sdpa_test"

	// Q_raw, K_raw: [1, 4, 2, 8] (batch=1, seqLen=4, heads=2, headDim=8)
	qRawData := make([]float32, 1*4*2*8)
	kRawData := make([]float32, 1*4*2*8)
	vData := make([]float32, 1*2*4*8)
	maskData := make([]float32, 1*1*4*4)
	for i := range qRawData {
		qRawData[i] = float32(i%7) * 0.1
		kRawData[i] = float32(i%5) * 0.1
	}
	for i := range vData {
		vData[i] = float32(i%3) * 0.1
	}
	for i := range maskData {
		if i%5 == 0 {
			maskData[i] = -1000.0
		}
	}

	runFusedVsUnfused(t, graphProto, map[string]*tensors.Tensor{
		"Q_raw": tensors.FromFlatDataAndDimensions(qRawData, 1, 4, 2, 8),
		"K_raw": tensors.FromFlatDataAndDimensions(kRawData, 1, 4, 2, 8),
		"V":     tensors.FromFlatDataAndDimensions(vData, 1, 2, 4, 8),
		"mask":  tensors.FromFlatDataAndDimensions(maskData, 1, 1, 4, 4),
	})
}

// testSDPADetectMulScaled tests SDPA detection with Mul-based post-scaling
// instead of the typical Div-based scaling.
func testSDPADetectMulScaled(t *testing.T) {
	// scale = 1/sqrt(8) ≈ 0.35355339
	scaleVal := float32(1.0 / math.Sqrt(8))

	graph := &protos.GraphProto{
		Input: []*protos.ValueInfoProto{
			makeValueInfo("Q", []int64{1, 2, 4, 8}),
			makeValueInfo("K", []int64{1, 2, 4, 8}),
			makeValueInfo("V", []int64{1, 2, 4, 8}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("output", []int64{1, 2, 4, 8}),
		},
		Initializer: []*protos.TensorProto{
			makeScalarFloatTensorProto("scale_val", scaleVal),
		},
		ValueInfo: []*protos.ValueInfoProto{
			makeValueInfo("K_T", []int64{1, 2, 8, 4}),
			makeValueInfo("qk", []int64{1, 2, 4, 4}),
			makeValueInfo("qk_scaled", []int64{1, 2, 4, 4}),
			makeValueInfo("attn_weights", []int64{1, 2, 4, 4}),
		},
		Node: []*protos.NodeProto{
			{
				OpType: "Transpose", Input: []string{"K"}, Output: []string{"K_T"},
				Attribute: []*protos.AttributeProto{
					{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 1, 3, 2}},
				},
			},
			{OpType: "MatMul", Input: []string{"Q", "K_T"}, Output: []string{"qk"}},
			// Mul instead of Div for scaling.
			{OpType: "Mul", Input: []string{"qk", "scale_val"}, Output: []string{"qk_scaled"}},
			{
				OpType: "Softmax", Input: []string{"qk_scaled"}, Output: []string{"attn_weights"},
				Attribute: []*protos.AttributeProto{
					{Name: "axis", Type: protos.AttributeProto_INT, I: -1},
				},
			},
			{OpType: "MatMul", Input: []string{"attn_weights", "V"}, Output: []string{"output"}},
		},
	}

	m := buildTestModel(t, graph)

	require.Len(t, m.DetectedFusions, 1, "expected 1 fusion")
	cand := m.DetectedFusions["output"]
	require.NotNil(t, cand)
	assert.Equal(t, "SDPA", cand.Name())

	sdpa, ok := cand.(*sdpaCandidate)
	require.True(t, ok)
	p := sdpa.params
	assert.Equal(t, "Q", p.QInputName)
	assert.Equal(t, "K", p.KInputName)
	assert.Equal(t, "V", p.VInputName)
	assert.InDelta(t, float64(scaleVal), p.Scale, 1e-6)
}

// testSDPAConstantExpressionScale tests SDPA detection where the scale factor
// is computed via a constant subgraph (e.g. Sqrt -> Div) rather than a direct constant.
func testSDPAConstantExpressionScale(t *testing.T) {
	graph := &protos.GraphProto{
		Input: []*protos.ValueInfoProto{
			makeValueInfo("Q", []int64{1, 2, 4, 8}),
			makeValueInfo("K", []int64{1, 2, 4, 8}),
			makeValueInfo("V", []int64{1, 2, 4, 8}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("output", []int64{1, 2, 4, 8}),
		},
		Initializer: []*protos.TensorProto{
			{
				Name:      "dim_const",
				Dims:      []int64{1},
				DataType:  int32(protos.TensorProto_INT64),
				Int64Data: []int64{8},
			},
			makeScalarFloatTensorProto("one_const", 1.0),
		},
		Node: []*protos.NodeProto{
			{OpType: "Cast", Input: []string{"dim_const"}, Output: []string{"dim_float"}, Attribute: []*protos.AttributeProto{
				{Name: "to", Type: protos.AttributeProto_INT, I: int64(protos.TensorProto_FLOAT)},
			}},
			{OpType: "Sqrt", Input: []string{"dim_float"}, Output: []string{"sqrt_dim"}},
			{OpType: "Div", Input: []string{"one_const", "sqrt_dim"}, Output: []string{"scale_expr"}},

			{
				OpType: "Transpose", Input: []string{"K"}, Output: []string{"K_T"},
				Attribute: []*protos.AttributeProto{
					{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 1, 3, 2}},
				},
			},
			{OpType: "MatMul", Input: []string{"Q", "K_T"}, Output: []string{"qk"}},
			{OpType: "Mul", Input: []string{"qk", "scale_expr"}, Output: []string{"qk_scaled"}},
			{
				OpType: "Softmax", Input: []string{"qk_scaled"}, Output: []string{"attn_weights"},
				Attribute: []*protos.AttributeProto{
					{Name: "axis", Type: protos.AttributeProto_INT, I: -1},
				},
			},
			{OpType: "MatMul", Input: []string{"attn_weights", "V"}, Output: []string{"output"}},
		},
	}

	m := buildTestModel(t, graph)

	require.Len(t, m.DetectedFusions, 1, "expected 1 fusion")
	cand := m.DetectedFusions["output"]
	require.NotNil(t, cand)
	assert.Equal(t, "SDPA", cand.Name())

	sdpa, ok := cand.(*sdpaCandidate)
	require.True(t, ok)
	assert.Equal(t, "scale_expr", sdpa.params.ScaleNodeName)
	assert.Equal(t, 0.0, sdpa.params.Scale) // deferred to emit time

	qData := make([]float32, 1*2*4*8)
	kData := make([]float32, 1*2*4*8)
	vData := make([]float32, 1*2*4*8)
	for i := range qData {
		qData[i] = float32(i%7) * 0.1
		kData[i] = float32(i%5) * 0.1
		vData[i] = float32(i%3) * 0.1
	}

	runFusedVsUnfused(t, graph, map[string]*tensors.Tensor{
		"Q": tensors.FromFlatDataAndDimensions(qData, 1, 2, 4, 8),
		"K": tensors.FromFlatDataAndDimensions(kData, 1, 2, 4, 8),
		"V": tensors.FromFlatDataAndDimensions(vData, 1, 2, 4, 8),
	})
}

// testSDPAGatherShapeScaleOnDynamicBatchSeq tests SDPA fusion detection and execution
// when Q, K, V have symbolic batch and sequence dimensions ([-1, 2, -1, 8]) and the attention
// scale is computed via 1.0 / Sqrt(Cast(Gather(Shape(Q), -1), float32)).
func testSDPAGatherShapeScaleOnDynamicBatchSeq(t *testing.T) {
	makePartialDynamicVI := func(name string) *protos.ValueInfoProto {
		return makeTypedValueInfo(name, protos.TensorProto_FLOAT, []int64{-1, 2, -1, 8}, "batch", "", "seq", "")
	}

	graph := &protos.GraphProto{
		Input: []*protos.ValueInfoProto{
			makePartialDynamicVI("Q"),
			makePartialDynamicVI("K"),
			makePartialDynamicVI("V"),
		},
		Output: []*protos.ValueInfoProto{
			makePartialDynamicVI("output"),
		},
		Initializer: []*protos.TensorProto{
			{
				Name:      "last_axis",
				Dims:      []int64{},
				DataType:  int32(protos.TensorProto_INT64),
				Int64Data: []int64{-1},
			},
			makeScalarFloatTensorProto("one_const", 1.0),
		},
		Node: []*protos.NodeProto{
			{OpType: "Shape", Input: []string{"Q"}, Output: []string{"q_shape"}},
			{OpType: "Gather", Input: []string{"q_shape", "last_axis"}, Output: []string{"head_dim"}},
			{OpType: "Cast", Input: []string{"head_dim"}, Output: []string{"dim_float"}, Attribute: []*protos.AttributeProto{
				{Name: "to", Type: protos.AttributeProto_INT, I: int64(protos.TensorProto_FLOAT)},
			}},
			{OpType: "Sqrt", Input: []string{"dim_float"}, Output: []string{"sqrt_dim"}},
			{OpType: "Div", Input: []string{"one_const", "sqrt_dim"}, Output: []string{"scale_expr"}},

			{
				OpType: "Transpose", Input: []string{"K"}, Output: []string{"K_T"},
				Attribute: []*protos.AttributeProto{
					{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 1, 3, 2}},
				},
			},
			{OpType: "MatMul", Input: []string{"Q", "K_T"}, Output: []string{"qk"}},
			{OpType: "Mul", Input: []string{"qk", "scale_expr"}, Output: []string{"qk_scaled"}},
			{
				OpType: "Softmax", Input: []string{"qk_scaled"}, Output: []string{"attn_weights"},
				Attribute: []*protos.AttributeProto{
					{Name: "axis", Type: protos.AttributeProto_INT, I: -1},
				},
			},
			{OpType: "MatMul", Input: []string{"attn_weights", "V"}, Output: []string{"output"}},
		},
	}

	m := buildTestModel(t, graph)
	require.Len(t, m.DetectedFusions, 1, "expected SDPA fusion even with dynamic batch/seq when Gather(Shape(Q), -1) selects static head_dim")
	cand := m.DetectedFusions["output"]
	require.NotNil(t, cand)
	assert.Equal(t, "SDPA", cand.Name())

	qData := make([]float32, 1*2*4*8)
	kData := make([]float32, 1*2*4*8)
	vData := make([]float32, 1*2*4*8)
	for i := range qData {
		qData[i] = float32(i%7) * 0.1
		kData[i] = float32(i%5) * 0.1
		vData[i] = float32(i%3) * 0.1
	}

	runFusedVsUnfused(t, graph, map[string]*tensors.Tensor{
		"Q": tensors.FromFlatDataAndDimensions(qData, 1, 2, 4, 8),
		"K": tensors.FromFlatDataAndDimensions(kData, 1, 2, 4, 8),
		"V": tensors.FromFlatDataAndDimensions(vData, 1, 2, 4, 8),
	})
}

func testSDPABSHDTransposeAbsorption(t *testing.T) {
	scaleVal := float32(0.35355339) // ≈ 1/sqrt(8)

	graph := &protos.GraphProto{
		Name: "bshd_sdpa_test",
		Input: []*protos.ValueInfoProto{
			makeValueInfo("Q_bshd", []int64{1, 4, 2, 8}),
			makeValueInfo("K_bshd", []int64{1, 4, 2, 8}),
			makeValueInfo("V_bshd", []int64{1, 4, 2, 8}),
			makeValueInfo("mask", []int64{1, 1, 1, 4}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("output_bshd", []int64{1, 4, 2, 8}),
		},
		Initializer: []*protos.TensorProto{
			makeScalarFloatTensorProto("scale_s", scaleVal),
		},
		Node: []*protos.NodeProto{
			{
				OpType: "Transpose", Input: []string{"Q_bshd"}, Output: []string{"Q_bhsd"},
				Attribute: []*protos.AttributeProto{
					{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 2, 1, 3}},
				},
			},
			{OpType: "Mul", Input: []string{"Q_bhsd", "scale_s"}, Output: []string{"Q_scaled"}},
			{
				OpType: "Transpose", Input: []string{"K_bshd"}, Output: []string{"K_t"},
				Attribute: []*protos.AttributeProto{
					{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 2, 3, 1}},
				},
			},
			{OpType: "Mul", Input: []string{"K_t", "scale_s"}, Output: []string{"K_scaled"}},
			{
				OpType: "Transpose", Input: []string{"V_bshd"}, Output: []string{"V_bhsd"},
				Attribute: []*protos.AttributeProto{
					{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 2, 1, 3}},
				},
			},
			{OpType: "MatMul", Input: []string{"Q_scaled", "K_scaled"}, Output: []string{"qk"}},
			{OpType: "Add", Input: []string{"qk", "mask"}, Output: []string{"qk_masked"}},
			{
				OpType: "Softmax", Input: []string{"qk_masked"}, Output: []string{"attn_weights"},
				Attribute: []*protos.AttributeProto{
					{Name: "axis", Type: protos.AttributeProto_INT, I: -1},
				},
			},
			{OpType: "MatMul", Input: []string{"attn_weights", "V_bhsd"}, Output: []string{"attn_out"}},
			{
				OpType: "Transpose", Input: []string{"attn_out"}, Output: []string{"output_bshd"},
				Attribute: []*protos.AttributeProto{
					{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 2, 1, 3}},
				},
			},
		},
	}

	m := buildTestModel(t, graph)
	require.Len(t, m.DetectedFusions, 1, "expected 1 fusion")
	cand := m.DetectedFusions["output_bshd"]
	require.NotNil(t, cand)

	sdpa, ok := cand.(*sdpaCandidate)
	require.True(t, ok)
	assert.True(t, sdpa.params.UseBSHD)
	assert.False(t, sdpa.params.KNeedsHeadsFirst)
	assert.Equal(t, "Q_bshd", sdpa.params.QInputName)
	assert.Equal(t, "K_bshd", sdpa.params.KInputName)
	assert.Equal(t, "V_bshd", sdpa.params.VInputName)

	qData := make([]float32, 1*4*2*8)
	kData := make([]float32, 1*4*2*8)
	vData := make([]float32, 1*4*2*8)
	for i := range qData {
		qData[i] = float32((i%7)-3) * 0.1
		kData[i] = float32((i%5)-2) * 0.1
		vData[i] = float32((i%9)-4) * 0.1
	}
	maskData := []float32{0, 0, 0, -1000.0}

	runFusedVsUnfused(t, graph, map[string]*tensors.Tensor{
		"Q_bshd": tensors.FromFlatDataAndDimensions(qData, 1, 4, 2, 8),
		"K_bshd": tensors.FromFlatDataAndDimensions(kData, 1, 4, 2, 8),
		"V_bshd": tensors.FromFlatDataAndDimensions(vData, 1, 4, 2, 8),
		"mask":   tensors.FromFlatDataAndDimensions(maskData, 1, 1, 1, 4),
	})
}

func testSDPAExpandedKeyPaddingMask(t *testing.T) {
	// Tests that a 2D attention_mask [B, S] expanded to [B, 1, S, S] via:
	//   Unsqueeze(1) -> Unsqueeze(2) -> Expand([B, 1, S, S]) -> Cast(f32) -> Sub(1.0, x) -> Cast(bool) -> Where(c, -1e9, 0.0)
	// has its Expand pushed down by ImplicitExpandPushdown and unwrapped by SDPA fusion so that
	// SDPA receives the unexpanded [B, 1, 1, S] mask and matches unfused outputs across all
	// query positions (including padded query positions).
	sqrtD := float32(math.Sqrt(8))
	batch, seqLen, numHeads, headDim := int64(2), int64(4), int64(2), int64(8)

	graph := &protos.GraphProto{
		Name: "sdpa_expanded_key_padding_mask",
		Input: []*protos.ValueInfoProto{
			makeValueInfo("Q_bshd", []int64{batch, seqLen, numHeads, headDim}),
			makeValueInfo("K_bshd", []int64{batch, seqLen, numHeads, headDim}),
			makeValueInfo("V_bshd", []int64{batch, seqLen, numHeads, headDim}),
			makeTypedValueInfo("attention_mask", protos.TensorProto_INT64, []int64{batch, seqLen}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("output", []int64{batch, seqLen, numHeads, headDim}),
		},
		Initializer: []*protos.TensorProto{
			makeScalarFloatTensorProto("scale_val", sqrtD),
			makeScalarFloatTensorProto("one_f32", 1.0),
			makeScalarFloatTensorProto("neg_inf", -1e9),
			{
				Name:      "axis1",
				Dims:      []int64{1},
				DataType:  int32(protos.TensorProto_INT64),
				Int64Data: []int64{1},
			},
			{
				Name:      "axis2",
				Dims:      []int64{1},
				DataType:  int32(protos.TensorProto_INT64),
				Int64Data: []int64{2},
			},
			{
				Name:      "expand_shape",
				Dims:      []int64{4},
				DataType:  int32(protos.TensorProto_INT64),
				Int64Data: []int64{batch, 1, seqLen, seqLen},
			},
		},
		Node: []*protos.NodeProto{
			// 2D attention_mask -> [B, 1, 1, S] -> Expand([B, 1, S, S]) -> Cast -> Sub -> Cast -> Where
			{Name: "u1", OpType: "Unsqueeze", Input: []string{"attention_mask", "axis1"}, Output: []string{"mask_3d"}},
			{Name: "u2", OpType: "Unsqueeze", Input: []string{"mask_3d", "axis2"}, Output: []string{"mask_4d_unexp"}},
			{Name: "exp", OpType: "Expand", Input: []string{"mask_4d_unexp", "expand_shape"}, Output: []string{"mask_4d_exp"}},
			{
				Name: "cast_f32", OpType: "Cast", Input: []string{"mask_4d_exp"}, Output: []string{"mask_f32"},
				Attribute: []*protos.AttributeProto{
					{Name: "to", Type: protos.AttributeProto_INT, I: int64(protos.TensorProto_FLOAT)},
				},
			},
			{Name: "sub", OpType: "Sub", Input: []string{"one_f32", "mask_f32"}, Output: []string{"mask_inv"}},
			{
				Name: "cast_bool", OpType: "Cast", Input: []string{"mask_inv"}, Output: []string{"mask_bool"},
				Attribute: []*protos.AttributeProto{
					{Name: "to", Type: protos.AttributeProto_INT, I: int64(protos.TensorProto_BOOL)},
				},
			},
			{Name: "where", OpType: "Where", Input: []string{"mask_bool", "neg_inf", "mask_inv"}, Output: []string{"mask_4d"}},
			// BSHD -> BHSD transposes
			{
				Name: "q_tr", OpType: "Transpose", Input: []string{"Q_bshd"}, Output: []string{"Q"},
				Attribute: []*protos.AttributeProto{
					{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 2, 1, 3}},
				},
			},
			{
				Name: "k_tr", OpType: "Transpose", Input: []string{"K_bshd"}, Output: []string{"K"},
				Attribute: []*protos.AttributeProto{
					{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 2, 1, 3}},
				},
			},
			{
				Name: "v_tr", OpType: "Transpose", Input: []string{"V_bshd"}, Output: []string{"V"},
				Attribute: []*protos.AttributeProto{
					{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 2, 1, 3}},
				},
			},
			// SDPA core
			{
				Name: "kt_tr", OpType: "Transpose", Input: []string{"K"}, Output: []string{"K_T"},
				Attribute: []*protos.AttributeProto{
					{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 1, 3, 2}},
				},
			},
			{Name: "mm1", OpType: "MatMul", Input: []string{"Q", "K_T"}, Output: []string{"qk"}},
			{Name: "div", OpType: "Div", Input: []string{"qk", "scale_val"}, Output: []string{"qk_scaled"}},
			{Name: "add_mask", OpType: "Add", Input: []string{"qk_scaled", "mask_4d"}, Output: []string{"qk_masked"}},
			{
				Name: "softmax", OpType: "Softmax", Input: []string{"qk_masked"}, Output: []string{"attn_weights"},
				Attribute: []*protos.AttributeProto{
					{Name: "axis", Type: protos.AttributeProto_INT, I: -1},
				},
			},
			{Name: "mm2", OpType: "MatMul", Input: []string{"attn_weights", "V"}, Output: []string{"attn_bhsd"}},
			{
				Name: "out_tr", OpType: "Transpose", Input: []string{"attn_bhsd"}, Output: []string{"output"},
				Attribute: []*protos.AttributeProto{
					{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 2, 1, 3}},
				},
			},
		},
	}

	m := buildTestModel(t, graph)
	require.Len(t, m.DetectedFusions, 1)
	cand := m.DetectedFusions["output"]
	require.NotNil(t, cand)
	sdpa := cand.(*sdpaCandidate)
	assert.True(t, sdpa.params.UseBSHD)
	assert.Equal(t, "mask_4d#unexpanded", sdpa.params.MaskInputName, "expected trailing Expand to be unwrapped to [B, 1, 1, S] mask")
	require.NotNil(t, sdpa.params.BoolMask, "expected sentinel Where mask to be converted to boolean mask")
	assert.Equal(t, sdpaBoolMaskLeafEqualOne, sdpa.params.BoolMask.Op)
	assert.Equal(t, "mask_4d_unexp", sdpa.params.BoolMask.SourceName)

	nElems := int(batch * seqLen * numHeads * headDim)
	qData := make([]float32, nElems)
	kData := make([]float32, nElems)
	vData := make([]float32, nElems)
	for i := range nElems {
		qData[i] = float32(i%7)*0.1 - 0.3
		kData[i] = float32((i+3)%11)*0.08 - 0.4
		vData[i] = float32((i+5)%13)*0.06 - 0.3
	}
	// Batch 0: length 3 (1 padded token); Batch 1: length 2 (2 padded tokens).
	maskData := []int64{
		1, 1, 1, 0,
		1, 1, 0, 0,
	}

	runFusedVsUnfused(t, graph, map[string]*tensors.Tensor{
		"Q_bshd":         tensors.FromFlatDataAndDimensions(qData, int(batch), int(seqLen), int(numHeads), int(headDim)),
		"K_bshd":         tensors.FromFlatDataAndDimensions(kData, int(batch), int(seqLen), int(numHeads), int(headDim)),
		"V_bshd":         tensors.FromFlatDataAndDimensions(vData, int(batch), int(seqLen), int(numHeads), int(headDim)),
		"attention_mask": tensors.FromFlatDataAndDimensions(maskData, int(batch), int(seqLen)),
	})
}

func testSDPASoftmaxDefaultAxis(t *testing.T) {
	int64Ptr := func(v int64) *int64 { return &v }
	for _, test := range []struct {
		name           string
		version        int64
		axis           *int64
		stripValueInfo bool
		fused          bool
	}{
		{"legacy omitted", 11, nil, false, false},
		{"legacy negative last", 11, int64Ptr(-1), false, true},
		{"legacy positive last", 10, int64Ptr(3), false, true},
		{"legacy positive last inferred without ValueInfo", 10, int64Ptr(3), true, true},
		{"legacy non-last positive", 11, int64Ptr(2), false, false},
		{"modern omitted", 13, nil, false, true},
		{"modern positive last", 13, int64Ptr(3), false, true},
		{"modern positive last inferred without ValueInfo", 13, int64Ptr(3), true, true},
		{"modern non-last positive", 13, int64Ptr(2), false, false},
		{"modern non-last negative", 13, int64Ptr(-2), false, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			graph := makeSDPAGraph(nil)
			if test.stripValueInfo {
				graph.ValueInfo = nil
			}
			var softmaxNode *protos.NodeProto
			for _, n := range graph.Node {
				if n.OpType == "Softmax" {
					softmaxNode = n
					break
				}
			}
			require.NotNil(t, softmaxNode)
			if test.axis == nil {
				softmaxNode.Attribute = nil
			} else {
				softmaxNode.Attribute = []*protos.AttributeProto{
					{Name: "axis", Type: protos.AttributeProto_INT, I: *test.axis},
				}
			}
			content, err := proto.Marshal(&protos.ModelProto{
				Graph: graph, OpsetImport: []*protos.OperatorSetIdProto{{Version: test.version}},
			})
			require.NoError(t, err)
			m, err := onnxgomlx.Parse(content)
			require.NoError(t, err)
			_, fused := m.DetectedFusions["output"]
			require.Equal(t, test.fused, fused)
		})
	}
}

func testSDPAIsLastRank(t *testing.T) {
	graph := &protos.GraphProto{
		Input: []*protos.ValueInfoProto{
			makeValueInfo("x4d", []int64{1, 2, 4, 8}),
			makeValueInfo("x0d", []int64{}),
		},
		Node: []*protos.NodeProto{
			{OpType: "Softmax", Input: []string{"x4d"}, Output: []string{"y4d"}},
			{OpType: "Softmax", Input: []string{"x0d"}, Output: []string{"y0d"}},
			{OpType: "Softmax", Input: []string{"unknown_in"}, Output: []string{"unknown_out"}},
		},
	}
	m := &onnxgomlx.Model{Proto: protos.ModelProto{Graph: graph}}
	require.NoError(t, m.RebuildGraphIndex())

	node4D := graph.Node[0]
	node0D := graph.Node[1]
	nodeUnknown := graph.Node[2]

	ok, err := isLastRank(m, node4D, -1)
	require.NoError(t, err)
	require.True(t, ok)

	ok, err = isLastRank(m, node4D, 3)
	require.NoError(t, err)
	require.True(t, ok)

	ok, err = isLastRank(m, node4D, 2)
	require.NoError(t, err)
	require.False(t, ok)

	ok, err = isLastRank(m, node4D, -2)
	require.NoError(t, err)
	require.False(t, ok)

	// Scalar (rank 0) has no axes.
	ok, err = isLastRank(m, node0D, -1)
	require.NoError(t, err)
	require.False(t, ok)

	ok, err = isLastRank(m, node0D, 0)
	require.NoError(t, err)
	require.False(t, ok)

	// Unknown shape: -1 still matches last axis; -2 never does; non-negative returns ErrShapeUnknown.
	ok, err = isLastRank(m, nodeUnknown, -1)
	require.NoError(t, err)
	require.True(t, ok)

	ok, err = isLastRank(m, nodeUnknown, -2)
	require.NoError(t, err)
	require.False(t, ok)

	ok, err = isLastRank(m, nodeUnknown, 3)
	require.ErrorIs(t, err, onnxgomlx.ErrShapeUnknown)
	require.False(t, ok)
}

func TestSDPA(t *testing.T) {
	t.Run("DetectPattern", testSDPADetectPattern)
	t.Run("DetectPatternWithMask", testSDPADetectPatternWithMask)
	t.Run("Rank4Mask", testSDPARank4Mask)
	t.Run("SkippedForRank5Mask", testSDPASkippedForRank5Mask)
	t.Run("DetectPreScaled", testSDPADetectPreScaled)
	t.Run("Integration", testSDPAIntegration)
	t.Run("PreScaledIntegration", testSDPAPreScaledIntegration)
	t.Run("DetectMulScaled", testSDPADetectMulScaled)
	t.Run("ConstantExpressionScale", testSDPAConstantExpressionScale)
	t.Run("GatherShapeScaleOnDynamicBatchSeq", testSDPAGatherShapeScaleOnDynamicBatchSeq)
	t.Run("BSHDTransposeAbsorption", testSDPABSHDTransposeAbsorption)
	t.Run("ExpandedKeyPaddingMask", testSDPAExpandedKeyPaddingMask)
	t.Run("SoftmaxDefaultAxis", testSDPASoftmaxDefaultAxis)
	t.Run("IsLastRank", testSDPAIsLastRank)
}
