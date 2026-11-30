// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusion

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// testQKVDenseDetectPattern tests that the QKV Dense pattern is detected correctly.
func testQKVDenseDetectPattern(t *testing.T) {
	graph := &protos.GraphProto{
		Input: []*protos.ValueInfoProto{
			makeValueInfo("x", []int64{1, 64}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("q_out", []int64{1, 32}),
			makeValueInfo("k_out", []int64{1, 16}),
			makeValueInfo("v_out", []int64{1, 16}),
		},
		Initializer: []*protos.TensorProto{
			makeFloatTensorProto("Wq", []int64{64, 32}, make([]float32, 64*32)),
			makeFloatTensorProto("Wk", []int64{64, 16}, make([]float32, 64*16)),
			makeFloatTensorProto("Wv", []int64{64, 16}, make([]float32, 64*16)),
		},
		Node: []*protos.NodeProto{
			{OpType: "MatMul", Input: []string{"x", "Wq"}, Output: []string{"q_out"}},
			{OpType: "MatMul", Input: []string{"x", "Wk"}, Output: []string{"k_out"}},
			{OpType: "MatMul", Input: []string{"x", "Wv"}, Output: []string{"v_out"}},
		},
	}

	m := buildTestModel(t, graph)

	require.True(t, len(m.DetectedFusions) >= 1, "expected at least 1 fusion")

	candQ := m.DetectedFusions["q_out"]
	candK := m.DetectedFusions["k_out"]
	candV := m.DetectedFusions["v_out"]
	require.NotNil(t, candQ)
	require.NotNil(t, candK)
	require.NotNil(t, candV)
	assert.Equal(t, candQ, candK, "Q and K should point to the same fusion candidate")
	assert.Equal(t, candQ, candV, "Q and V should point to the same fusion candidate")
	assert.Equal(t, "QKVDense", candQ.Name())

	qkv, ok := candQ.(*qkvDenseCandidate)
	require.True(t, ok)
	p := qkv.params
	assert.Equal(t, "x", p.SharedInputName)
	assert.Equal(t, "__fused_wQKV_x", p.WQKVName)
	assert.Equal(t, 32, p.QDim)
	assert.Equal(t, 16, p.KVDim)

	// Verify the fused weight was added to the model.
	assert.Contains(t, m.VariableNameToValue, "__fused_wQKV_x")
	fusedW := m.VariableNameToValue["__fused_wQKV_x"]
	assert.Equal(t, []int64{64, 64}, fusedW.Dims) // 32 + 16 + 16 = 64
}

// testQKVDenseDetectWithBias tests QKV Dense detection with bias Add nodes.
func testQKVDenseDetectWithBias(t *testing.T) {
	graph := &protos.GraphProto{
		Input: []*protos.ValueInfoProto{
			makeValueInfo("x", []int64{1, 64}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("q_biased", []int64{1, 32}),
			makeValueInfo("k_biased", []int64{1, 16}),
			makeValueInfo("v_biased", []int64{1, 16}),
		},
		Initializer: []*protos.TensorProto{
			makeFloatTensorProto("Wq", []int64{64, 32}, make([]float32, 64*32)),
			makeFloatTensorProto("Wk", []int64{64, 16}, make([]float32, 64*16)),
			makeFloatTensorProto("Wv", []int64{64, 16}, make([]float32, 64*16)),
			makeFloatTensorProto("Bq", []int64{32}, make([]float32, 32)),
			makeFloatTensorProto("Bk", []int64{16}, make([]float32, 16)),
			makeFloatTensorProto("Bv", []int64{16}, make([]float32, 16)),
		},
		ValueInfo: []*protos.ValueInfoProto{
			makeValueInfo("q_raw", []int64{1, 32}),
			makeValueInfo("k_raw", []int64{1, 16}),
			makeValueInfo("v_raw", []int64{1, 16}),
		},
		Node: []*protos.NodeProto{
			{OpType: "MatMul", Input: []string{"x", "Wq"}, Output: []string{"q_raw"}},
			{OpType: "MatMul", Input: []string{"x", "Wk"}, Output: []string{"k_raw"}},
			{OpType: "MatMul", Input: []string{"x", "Wv"}, Output: []string{"v_raw"}},
			{OpType: "Add", Input: []string{"q_raw", "Bq"}, Output: []string{"q_biased"}},
			{OpType: "Add", Input: []string{"k_raw", "Bk"}, Output: []string{"k_biased"}},
			{OpType: "Add", Input: []string{"v_raw", "Bv"}, Output: []string{"v_biased"}},
		},
	}

	m := buildTestModel(t, graph)

	cand := m.DetectedFusions["q_biased"]
	require.NotNil(t, cand)
	assert.Equal(t, "QKVDense", cand.Name())

	qkv, ok := cand.(*qkvDenseCandidate)
	require.True(t, ok)
	p := qkv.params
	assert.Equal(t, "__fused_wQKV_x", p.WQKVName)
	assert.Equal(t, "Bq", p.BiasQName)
	assert.Equal(t, "Bk", p.BiasKName)
	assert.Equal(t, "Bv", p.BiasVName)
	assert.Equal(t, "q_biased", p.QOutputName)
	assert.Equal(t, "k_biased", p.KOutputName)
	assert.Equal(t, "v_biased", p.VOutputName)
}

// testQKVDenseIntegration runs the fused QKV Dense path and compares with unfused output.
func testQKVDenseIntegration(t *testing.T) {
	inFeatures := 8
	qDim := 6
	kvDim := 4

	wqData := make([]float32, inFeatures*qDim)
	wkData := make([]float32, inFeatures*kvDim)
	wvData := make([]float32, inFeatures*kvDim)
	for i := range wqData {
		wqData[i] = float32(i%5) * 0.1
	}
	for i := range wkData {
		wkData[i] = float32(i%3) * 0.1
	}
	for i := range wvData {
		wvData[i] = float32(i%7) * 0.1
	}

	graphProto := &protos.GraphProto{
		Name: "qkvdense_test",
		Input: []*protos.ValueInfoProto{
			makeValueInfo("x", []int64{2, int64(inFeatures)}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("q_out", []int64{2, int64(qDim)}),
			makeValueInfo("k_out", []int64{2, int64(kvDim)}),
			makeValueInfo("v_out", []int64{2, int64(kvDim)}),
		},
		Initializer: []*protos.TensorProto{
			makeFloatTensorProto("Wq", []int64{int64(inFeatures), int64(qDim)}, wqData),
			makeFloatTensorProto("Wk", []int64{int64(inFeatures), int64(kvDim)}, wkData),
			makeFloatTensorProto("Wv", []int64{int64(inFeatures), int64(kvDim)}, wvData),
		},
		Node: []*protos.NodeProto{
			{OpType: "MatMul", Input: []string{"x", "Wq"}, Output: []string{"q_out"}},
			{OpType: "MatMul", Input: []string{"x", "Wk"}, Output: []string{"k_out"}},
			{OpType: "MatMul", Input: []string{"x", "Wv"}, Output: []string{"v_out"}},
		},
	}

	xData := make([]float32, 2*inFeatures)
	for i := range xData {
		xData[i] = float32(i%11) * 0.1
	}

	runFusedVsUnfused(t, graphProto, map[string]*tensors.Tensor{
		"x": tensors.FromFlatDataAndDimensions(xData, 2, inFeatures),
	})
}

func TestQKVDense(t *testing.T) {
	t.Run("DetectPattern", testQKVDenseDetectPattern)
	t.Run("DetectWithBias", testQKVDenseDetectWithBias)
	t.Run("Integration", testQKVDenseIntegration)
}
