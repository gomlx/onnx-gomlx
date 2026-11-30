package fusion

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	_ "github.com/gomlx/onnx-gomlx/internal/onnxgomlx/passes"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	. "github.com/gomlx/gomlx/core/graph" //nolint
)

// makeFloatTensorProto creates a TensorProto with the given shape and float32 data.
func makeFloatTensorProto(name string, dims []int64, data []float32) *protos.TensorProto {
	return &protos.TensorProto{
		Name:      name,
		Dims:      dims,
		DataType:  int32(protos.TensorProto_FLOAT),
		FloatData: data,
	}
}

// makeScalarFloatTensorProto creates a scalar float32 TensorProto.
func makeScalarFloatTensorProto(name string, value float32) *protos.TensorProto {
	return &protos.TensorProto{
		Name:      name,
		Dims:      []int64{},
		DataType:  int32(protos.TensorProto_FLOAT),
		FloatData: []float32{value},
	}
}

// makeValueInfo creates a ValueInfoProto with the given name and shape.
func makeValueInfo(name string, dims []int64) *protos.ValueInfoProto {
	shapeDims := make([]*protos.TensorShapeProto_Dimension, len(dims))
	for i, d := range dims {
		shapeDims[i] = &protos.TensorShapeProto_Dimension{
			Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: d},
		}
	}
	return &protos.ValueInfoProto{
		Name: name,
		Type: &protos.TypeProto{
			Value: &protos.TypeProto_TensorType{
				TensorType: &protos.TypeProto_Tensor{
					ElemType: int32(protos.TensorProto_FLOAT),
					Shape:    &protos.TensorShapeProto{Dim: shapeDims},
				},
			},
		},
	}
}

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

// runFusedVsUnfused parses a graph proto twice (fused and unfused), runs both with the given
// inputs, and asserts the outputs match element-wise within tolerance.
func runFusedVsUnfused(t *testing.T, graphProto *protos.GraphProto, inputs map[string]*tensors.Tensor) {
	t.Helper()

	modelProto := &protos.ModelProto{Graph: graphProto}
	content, err := proto.Marshal(modelProto)
	require.NoError(t, err)

	mFused, err := onnxgomlx.Parse(content)
	require.NoError(t, err)

	mUnfused, err := onnxgomlx.Parse(content)
	require.NoError(t, err)
	mUnfused.DisableFusion()

	backend, err := gobackend.New("")
	require.NoError(t, err)

	ctxFused := model.NewStore()
	require.NoError(t, mFused.VariablesToScope(ctxFused.RootScope()))
	ctxUnfused := model.NewStore()
	require.NoError(t, mUnfused.VariablesToScope(ctxUnfused.RootScope()))

	buildInputNodes := func(g *Graph) map[string]*Node {
		nodeMap := make(map[string]*Node, len(inputs))
		for name, tensor := range inputs {
			nodeMap[name] = Const(g, tensor)
		}
		return nodeMap
	}

	unfusedResults := model.MustCallOnceN(backend, ctxUnfused, func(scope *model.Scope, g *Graph) []*Node {
		return mUnfused.CallGraph(scope, g, buildInputNodes(g))
	})

	fusedResults := model.MustCallOnceN(backend, ctxFused, func(scope *model.Scope, g *Graph) []*Node {
		return mFused.CallGraph(scope, g, buildInputNodes(g))
	})

	require.Equal(t, len(unfusedResults), len(fusedResults), "output count mismatch")

	for i := range unfusedResults {
		unfusedFlat := tensors.MustCopyFlatData[float32](unfusedResults[i])
		fusedFlat := tensors.MustCopyFlatData[float32](fusedResults[i])

		require.Equal(t, len(unfusedFlat), len(fusedFlat), "output %d size mismatch", i)
		for j := range unfusedFlat {
			assert.InDelta(t, unfusedFlat[j], fusedFlat[j], 1e-4,
				"output %d, index %d: unfused=%f, fused=%f", i, j, unfusedFlat[j], fusedFlat[j])
		}
	}
}

// TestDetectSDPAPattern tests that the SDPA pattern is detected correctly.
func TestDetectSDPAPattern(t *testing.T) {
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

// TestDetectSDPAPatternWithMask tests SDPA detection with an attention mask.
func TestDetectSDPAPatternWithMask(t *testing.T) {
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

// TestSDPAWithRank4Mask tests that SDPA fusion works with rank-4 masks (broadcast via strides).
func TestSDPAWithRank4Mask(t *testing.T) {
	graph := makeSDPAGraph([]int64{1, 1, 4, 4})
	m := buildTestModel(t, graph)

	require.Len(t, m.DetectedFusions, 1, "expected 1 fusion for rank-4 mask")
	cand := m.DetectedFusions["output"]
	require.NotNil(t, cand)

	sdpa, ok := cand.(*sdpaCandidate)
	require.True(t, ok)
	assert.Equal(t, "mask", sdpa.params.MaskInputName)
}

// TestSDPASkippedForRank5Mask tests that SDPA fusion is skipped when mask rank > 4.
func TestSDPASkippedForRank5Mask(t *testing.T) {
	graph := makeSDPAGraph([]int64{1, 1, 1, 4, 4})
	m := buildTestModel(t, graph)

	assert.Len(t, m.DetectedFusions, 0, "expected no fusions for rank-5 mask")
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

// TestDetectPreScaledSDPAPattern tests detection of the pre-scaled Q/K pattern
// with rank-4 mask (Snowflake arctic-embed style).
func TestDetectPreScaledSDPAPattern(t *testing.T) {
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

// TestDetectQKVDensePattern tests that the QKV Dense pattern is detected correctly.
func TestDetectQKVDensePattern(t *testing.T) {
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

// TestDetectQKVDenseWithBias tests QKV Dense detection with bias Add nodes.
func TestDetectQKVDenseWithBias(t *testing.T) {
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

// TestDisableFusion verifies that DisableFusion clears all fusion groups.
func TestDisableFusion(t *testing.T) {
	graph := makeSDPAGraph(nil)
	m := buildTestModel(t, graph)
	require.NotEmpty(t, m.DetectedFusions)

	m.DisableFusion()
	assert.Empty(t, m.DetectedFusions)
}

// TestSDPAFusionIntegration runs the fused SDPA path and compares with unfused output.
func TestSDPAFusionIntegration(t *testing.T) {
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

// TestQKVDenseFusionIntegration runs the fused QKV Dense path and compares with unfused output.
func TestQKVDenseFusionIntegration(t *testing.T) {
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

// TestPreScaledSDPAFusionIntegration runs the pre-scaled SDPA path and compares with unfused output.
func TestPreScaledSDPAFusionIntegration(t *testing.T) {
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

// TestDetectDenseGeluPattern tests that MatMul → Add(bias) → Gelu is detected.
func TestDetectDenseGeluPattern(t *testing.T) {
	graph := &protos.GraphProto{
		Input: []*protos.ValueInfoProto{
			makeValueInfo("x", []int64{2, 64}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("gelu_out", []int64{2, 128}),
		},
		Initializer: []*protos.TensorProto{
			makeFloatTensorProto("W", []int64{64, 128}, make([]float32, 64*128)),
			makeFloatTensorProto("B", []int64{128}, make([]float32, 128)),
		},
		ValueInfo: []*protos.ValueInfoProto{
			makeValueInfo("mm_out", []int64{2, 128}),
			makeValueInfo("bias_out", []int64{2, 128}),
		},
		Node: []*protos.NodeProto{
			{OpType: "MatMul", Input: []string{"x", "W"}, Output: []string{"mm_out"}},
			{OpType: "Add", Input: []string{"mm_out", "B"}, Output: []string{"bias_out"}},
			{OpType: "Gelu", Input: []string{"bias_out"}, Output: []string{"gelu_out"}},
		},
	}

	m := buildTestModel(t, graph)

	cand := m.DetectedFusions["gelu_out"]
	require.NotNil(t, cand, "expected fusion for 'gelu_out'")
	assert.Equal(t, "DenseGelu", cand.Name())

	dg, ok := cand.(*denseActivationCandidate)
	require.True(t, ok)
	p := dg.params
	assert.Equal(t, "x", p.XInputName)
	assert.Equal(t, "W", p.WeightName)
	assert.Equal(t, "B", p.BiasName)
	assert.Equal(t, "gelu_out", p.OutputName)
}

// TestDetectDenseGeluNoBias tests that MatMul → Gelu (no bias) is detected.
func TestDetectDenseGeluNoBias(t *testing.T) {
	graph := &protos.GraphProto{
		Input: []*protos.ValueInfoProto{
			makeValueInfo("x", []int64{2, 64}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("gelu_out", []int64{2, 128}),
		},
		Initializer: []*protos.TensorProto{
			makeFloatTensorProto("W", []int64{64, 128}, make([]float32, 64*128)),
		},
		ValueInfo: []*protos.ValueInfoProto{
			makeValueInfo("mm_out", []int64{2, 128}),
		},
		Node: []*protos.NodeProto{
			{OpType: "MatMul", Input: []string{"x", "W"}, Output: []string{"mm_out"}},
			{OpType: "Gelu", Input: []string{"mm_out"}, Output: []string{"gelu_out"}},
		},
	}

	m := buildTestModel(t, graph)

	cand := m.DetectedFusions["gelu_out"]
	require.NotNil(t, cand, "expected fusion for 'gelu_out'")
	assert.Equal(t, "DenseGelu", cand.Name())

	dg, ok := cand.(*denseActivationCandidate)
	require.True(t, ok)
	p := dg.params
	assert.Equal(t, "x", p.XInputName)
	assert.Equal(t, "W", p.WeightName)
	assert.Equal(t, "", p.BiasName)
}

// TestDenseGeluFusionIntegration runs the fused Dense+Gelu path and compares with unfused output.
func TestDenseGeluFusionIntegration(t *testing.T) {
	inFeatures := 8
	outFeatures := 16

	wData := make([]float32, inFeatures*outFeatures)
	bData := make([]float32, outFeatures)
	for i := range wData {
		wData[i] = float32(i%7)*0.1 - 0.3
	}
	for i := range bData {
		bData[i] = float32(i%3) * 0.05
	}

	graphProto := &protos.GraphProto{
		Name: "dense_gelu_test",
		Input: []*protos.ValueInfoProto{
			makeValueInfo("x", []int64{2, int64(inFeatures)}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("gelu_out", []int64{2, int64(outFeatures)}),
		},
		Initializer: []*protos.TensorProto{
			makeFloatTensorProto("W", []int64{int64(inFeatures), int64(outFeatures)}, wData),
			makeFloatTensorProto("B", []int64{int64(outFeatures)}, bData),
		},
		ValueInfo: []*protos.ValueInfoProto{
			makeValueInfo("mm_out", []int64{2, int64(outFeatures)}),
			makeValueInfo("bias_out", []int64{2, int64(outFeatures)}),
		},
		Node: []*protos.NodeProto{
			{OpType: "MatMul", Input: []string{"x", "W"}, Output: []string{"mm_out"}},
			{OpType: "Add", Input: []string{"mm_out", "B"}, Output: []string{"bias_out"}},
			{OpType: "Gelu", Input: []string{"bias_out"}, Output: []string{"gelu_out"}},
		},
	}

	xData := make([]float32, 2*inFeatures)
	for i := range xData {
		xData[i] = float32(i%11)*0.1 - 0.5
	}

	runFusedVsUnfused(t, graphProto, map[string]*tensors.Tensor{
		"x": tensors.FromFlatDataAndDimensions(xData, 2, inFeatures),
	})
}

// TestDenseGeluForceApproximate tests that ForceApproximateGelu converts DenseGelu to approximate GELU.
func TestDenseGeluForceApproximate(t *testing.T) {
	inFeatures := 8
	outFeatures := 16

	wData := make([]float32, inFeatures*outFeatures)
	bData := make([]float32, outFeatures)

	graphProto := &protos.GraphProto{
		Name: "dense_gelu_force_approx_test",
		Input: []*protos.ValueInfoProto{
			makeValueInfo("x", []int64{2, int64(inFeatures)}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("gelu_out", []int64{2, int64(outFeatures)}),
		},
		Initializer: []*protos.TensorProto{
			makeFloatTensorProto("W", []int64{int64(inFeatures), int64(outFeatures)}, wData),
			makeFloatTensorProto("B", []int64{int64(outFeatures)}, bData),
		},
		ValueInfo: []*protos.ValueInfoProto{
			makeValueInfo("mm_out", []int64{2, int64(outFeatures)}),
			makeValueInfo("bias_out", []int64{2, int64(outFeatures)}),
		},
		Node: []*protos.NodeProto{
			{OpType: "MatMul", Input: []string{"x", "W"}, Output: []string{"mm_out"}},
			{OpType: "Add", Input: []string{"mm_out", "B"}, Output: []string{"bias_out"}},
			{OpType: "Gelu", Input: []string{"bias_out"}, Output: []string{"gelu_out"}},
		},
	}

	m := buildTestModel(t, graphProto)
	cand := m.DetectedFusions["gelu_out"]
	require.NotNil(t, cand)

	// Before ForceApproximateGelu
	assert.False(t, m.ForceApproximateGeluEnabled())

	// Enable ForceApproximateGelu
	m.ForceApproximateGelu(true)
	assert.True(t, m.ForceApproximateGeluEnabled())

	backend, err := gobackend.New("")
	require.NoError(t, err)
	g := NewGraph(backend, "test_force_approx")
	xData2 := make([][]float32, 2)
	for i := range xData2 {
		xData2[i] = make([]float32, inFeatures)
	}
	wData2 := make([][]float32, inFeatures)
	for i := range wData2 {
		wData2[i] = make([]float32, outFeatures)
	}
	bData2 := make([]float32, outFeatures)
	x := Const(g, xData2)
	w := Const(g, wData2)
	b := Const(g, bData2)
	converted := map[string]*Node{
		"x": x,
		"W": w,
		"B": b,
	}
	cand.Emit(nil, g, converted)
	outNode := converted["gelu_out"]
	require.NotNil(t, outNode)
	assert.Contains(t, outNode.String(), "GeluApprox")
}

// TestDetectDenseActivationPatterns tests that MatMul → Add(bias) → Activation is detected for various activations.
func TestDetectDenseActivationPatterns(t *testing.T) {
	testCases := []struct {
		opType   string
		attrs    []*protos.AttributeProto
		expected string
	}{
		{opType: "Relu", expected: "DenseRelu"},
		{opType: "Sigmoid", expected: "DenseSigmoid"},
		{opType: "Tanh", expected: "DenseTanh"},
		{opType: "HardSwish", expected: "DenseHardSwish"},
		{
			opType: "LeakyRelu",
			attrs: []*protos.AttributeProto{
				{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: 0.3},
			},
			expected: "DenseLeakyRelu",
		},
		{
			opType: "HardSigmoid",
			attrs: []*protos.AttributeProto{
				{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: 0.2},
				{Name: "beta", Type: protos.AttributeProto_FLOAT, F: 0.5},
			},
			expected: "DenseHardSigmoid",
		},
		{opType: "Selu", expected: "DenseSelu"},
	}

	for _, tc := range testCases {
		t.Run(tc.opType, func(t *testing.T) {
			graph := &protos.GraphProto{
				Input: []*protos.ValueInfoProto{
					makeValueInfo("x", []int64{2, 64}),
				},
				Output: []*protos.ValueInfoProto{
					makeValueInfo("act_out", []int64{2, 128}),
				},
				Initializer: []*protos.TensorProto{
					makeFloatTensorProto("W", []int64{64, 128}, make([]float32, 64*128)),
					makeFloatTensorProto("B", []int64{128}, make([]float32, 128)),
				},
				ValueInfo: []*protos.ValueInfoProto{
					makeValueInfo("mm_out", []int64{2, 128}),
					makeValueInfo("bias_out", []int64{2, 128}),
				},
				Node: []*protos.NodeProto{
					{OpType: "MatMul", Input: []string{"x", "W"}, Output: []string{"mm_out"}},
					{OpType: "Add", Input: []string{"mm_out", "B"}, Output: []string{"bias_out"}},
					{OpType: tc.opType, Input: []string{"bias_out"}, Output: []string{"act_out"}, Attribute: tc.attrs},
				},
			}

			m := buildTestModel(t, graph)
			cand := m.DetectedFusions["act_out"]
			require.NotNil(t, cand, "expected fusion for 'act_out'")
			assert.Equal(t, tc.expected, cand.Name())
		})
	}
}

// TestDenseActivationFusionIntegration runs fused Dense+Activation paths and compares with unfused output.
func TestDenseActivationFusionIntegration(t *testing.T) {
	inFeatures := 8
	outFeatures := 16

	wData := make([]float32, inFeatures*outFeatures)
	bData := make([]float32, outFeatures)
	for i := range wData {
		wData[i] = float32(i%7)*0.1 - 0.3
	}
	for i := range bData {
		bData[i] = float32(i%3) * 0.05
	}

	xData := make([]float32, 2*inFeatures)
	for i := range xData {
		xData[i] = float32(i%11)*0.1 - 0.5
	}

	testCases := []struct {
		opType string
		attrs  []*protos.AttributeProto
	}{
		{opType: "Relu"},
		{opType: "Sigmoid"},
		{opType: "Tanh"},
		{opType: "HardSwish"},
		{
			opType: "LeakyRelu",
			attrs: []*protos.AttributeProto{
				{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: 0.3},
			},
		},
		{
			opType: "HardSigmoid",
			attrs: []*protos.AttributeProto{
				{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: 0.2},
				{Name: "beta", Type: protos.AttributeProto_FLOAT, F: 0.5},
			},
		},
		{opType: "Selu"},
	}

	for _, tc := range testCases {
		t.Run(tc.opType, func(t *testing.T) {
			graphProto := &protos.GraphProto{
				Name: "dense_" + tc.opType + "_test",
				Input: []*protos.ValueInfoProto{
					makeValueInfo("x", []int64{2, int64(inFeatures)}),
				},
				Output: []*protos.ValueInfoProto{
					makeValueInfo("out", []int64{2, int64(outFeatures)}),
				},
				Initializer: []*protos.TensorProto{
					makeFloatTensorProto("W", []int64{int64(inFeatures), int64(outFeatures)}, wData),
					makeFloatTensorProto("B", []int64{int64(outFeatures)}, bData),
				},
				ValueInfo: []*protos.ValueInfoProto{
					makeValueInfo("mm_out", []int64{2, int64(outFeatures)}),
					makeValueInfo("bias_out", []int64{2, int64(outFeatures)}),
				},
				Node: []*protos.NodeProto{
					{OpType: "MatMul", Input: []string{"x", "W"}, Output: []string{"mm_out"}},
					{OpType: "Add", Input: []string{"mm_out", "B"}, Output: []string{"bias_out"}},
					{OpType: tc.opType, Input: []string{"bias_out"}, Output: []string{"out"}, Attribute: tc.attrs},
				},
			}

			runFusedVsUnfused(t, graphProto, map[string]*tensors.Tensor{
				"x": tensors.FromFlatDataAndDimensions(xData, 2, inFeatures),
			})
		})
	}
}

// TestFreeUnusedVariables verifies that FreeUnusedVariables removes initializers
// that are no longer referenced by any node input while retaining fusion-referenced ones.
func TestFreeUnusedVariables(t *testing.T) {
	t.Run("RemovesOriginalQKVWeights", func(t *testing.T) {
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
		// Fusion should have detected QKV and created a fused weight.
		require.Contains(t, m.VariableNameToValue, "__fused_wQKV_x")

		m.FreeUnusedVariables()

		// Fused weight should be kept (referenced by fusion external inputs).
		assert.Contains(t, m.VariableNameToValue, "__fused_wQKV_x")

		// Original Wq/Wk/Wv are only referenced by the original MatMul node inputs,
		// which are still in the graph. So they should be kept too (nodes still reference them).
		// However, the fused weight should also be present.
		// All initializers that are referenced by node inputs are kept.
		for _, init := range m.Proto.Graph.Initializer {
			// Every remaining initializer should be referenced by something.
			assert.True(t,
				m.VariableNameToValue[init.Name] != nil,
				"initializer %q should be in variableNameToValue", init.Name)
		}
	})

	t.Run("NoOp", func(t *testing.T) {
		// A simple graph where all initializers are used.
		graph := &protos.GraphProto{
			Input: []*protos.ValueInfoProto{
				makeValueInfo("x", []int64{2, 64}),
			},
			Output: []*protos.ValueInfoProto{
				makeValueInfo("out", []int64{2, 128}),
			},
			Initializer: []*protos.TensorProto{
				makeFloatTensorProto("W", []int64{64, 128}, make([]float32, 64*128)),
			},
			Node: []*protos.NodeProto{
				{OpType: "MatMul", Input: []string{"x", "W"}, Output: []string{"out"}},
			},
		}

		m := buildTestModel(t, graph)
		initCountBefore := len(m.Proto.Graph.Initializer)
		m.FreeUnusedVariables()
		assert.Equal(t, initCountBefore, len(m.Proto.Graph.Initializer))
	})

	t.Run("RemovesUnusedInitializer", func(t *testing.T) {
		// Graph with an initializer that no node references.
		graph := &protos.GraphProto{
			Input: []*protos.ValueInfoProto{
				makeValueInfo("x", []int64{2, 64}),
			},
			Output: []*protos.ValueInfoProto{
				makeValueInfo("out", []int64{2, 128}),
			},
			Initializer: []*protos.TensorProto{
				makeFloatTensorProto("W", []int64{64, 128}, make([]float32, 64*128)),
				makeFloatTensorProto("unused", []int64{10}, make([]float32, 10)),
			},
			Node: []*protos.NodeProto{
				{OpType: "MatMul", Input: []string{"x", "W"}, Output: []string{"out"}},
			},
		}

		m := buildTestModel(t, graph)
		require.Contains(t, m.VariableNameToValue, "unused")

		m.FreeUnusedVariables()

		assert.NotContains(t, m.VariableNameToValue, "unused")
		for _, init := range m.Proto.Graph.Initializer {
			assert.NotEqual(t, "unused", init.Name)
		}
		assert.Contains(t, m.VariableNameToValue, "W")
	})
}

// TestDetectMulScaledSDPAPattern tests SDPA detection with Mul-based post-scaling
// instead of the typical Div-based scaling.
func TestDetectMulScaledSDPAPattern(t *testing.T) {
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

// TestDetectSDPAWithConstantExpressionScale tests SDPA detection where the scale factor
// is computed via a constant subgraph (e.g. Sqrt -> Div) rather than a direct constant.
func TestDetectSDPAWithConstantExpressionScale(t *testing.T) {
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

// TestDetectSDPAWithGatherShapeScaleOnDynamicBatchSeq tests SDPA fusion detection and execution
// when Q, K, V have symbolic batch and sequence dimensions ([-1, 2, -1, 8]) and the attention
// scale is computed via 1.0 / Sqrt(Cast(Gather(Shape(Q), -1), float32)).
func TestDetectSDPAWithGatherShapeScaleOnDynamicBatchSeq(t *testing.T) {
	makePartialDynamicVI := func(name string) *protos.ValueInfoProto {
		return &protos.ValueInfoProto{
			Name: name,
			Type: &protos.TypeProto{
				Value: &protos.TypeProto_TensorType{
					TensorType: &protos.TypeProto_Tensor{
						ElemType: int32(protos.TensorProto_FLOAT),
						Shape: &protos.TensorShapeProto{
							Dim: []*protos.TensorShapeProto_Dimension{
								{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
								{Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: 2}},
								{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "seq"}},
								{Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: 8}},
							},
						},
					},
				},
			},
		}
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

// buildTestModel creates a onnxgomlx.Model from a GraphProto, wiring up all the maps that onnxgomlx.Parse() normally creates.
func buildTestModel(t *testing.T, graph *protos.GraphProto) *onnxgomlx.Model {
	t.Helper()
	modelProto := &protos.ModelProto{Graph: graph}
	content, err := proto.Marshal(modelProto)
	require.NoError(t, err)
	m, err := onnxgomlx.Parse(content)
	require.NoError(t, err)
	return m
}

func TestDecomposedGELUFusion(t *testing.T) {
	wData := make([]float32, 4*8)
	for i := range wData {
		wData[i] = float32(i%5)*0.1 + 0.05
	}
	bData := make([]float32, 8)
	for i := range bData {
		bData[i] = float32(i)*0.02 - 0.05
	}

	graph := &protos.GraphProto{
		Name: "decomposed_gelu_test",
		Input: []*protos.ValueInfoProto{
			makeValueInfo("X", []int64{2, 4}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("output", []int64{2, 8}),
		},
		Initializer: []*protos.TensorProto{
			makeFloatTensorProto("W", []int64{4, 8}, wData),
			makeFloatTensorProto("B", []int64{8}, bData),
			makeScalarFloatTensorProto("sqrt2", float32(math.Sqrt(2))),
			makeScalarFloatTensorProto("one", 1.0),
			makeScalarFloatTensorProto("half", 0.5),
		},
		Node: []*protos.NodeProto{
			{OpType: "MatMul", Input: []string{"X", "W"}, Output: []string{"mm"}},
			{OpType: "Add", Input: []string{"mm", "B"}, Output: []string{"addB"}},
			{OpType: "Div", Input: []string{"addB", "sqrt2"}, Output: []string{"divOut"}},
			{OpType: "Erf", Input: []string{"divOut"}, Output: []string{"erfOut"}},
			{OpType: "Add", Input: []string{"erfOut", "one"}, Output: []string{"addOneOut"}},
			{OpType: "Mul", Input: []string{"addB", "addOneOut"}, Output: []string{"mulXOut"}},
			{OpType: "Mul", Input: []string{"mulXOut", "half"}, Output: []string{"output"}},
		},
	}

	m := buildTestModel(t, graph)
	require.Len(t, m.DetectedFusions, 1, "expected 1 fusion")
	cand := m.DetectedFusions["output"]
	require.NotNil(t, cand)
	assert.Equal(t, "DenseGelu", cand.Name())

	xData := make([]float32, 2*4)
	for i := range xData {
		xData[i] = float32(i)*0.2 - 0.3
	}

	runFusedVsUnfused(t, graph, map[string]*tensors.Tensor{
		"X": tensors.FromFlatDataAndDimensions(xData, 2, 4),
	})

	t.Run("reversed division", func(t *testing.T) {
		reversed := proto.Clone(graph).(*protos.GraphProto)
		div := reversed.Node[2]
		require.Equal(t, "Div", div.OpType)
		div.Input[0], div.Input[1] = div.Input[1], div.Input[0]
		runFusedVsUnfused(t, reversed, map[string]*tensors.Tensor{
			"X": tensors.FromFlatDataAndDimensions(xData, 2, 4),
		})
		assert.Nil(t, buildTestModel(t, reversed).DetectedFusions["output"])
	})
}

func TestDecomposedLayerNormFusion(t *testing.T) {
	gammaData := []float32{1.1, 0.9, 1.0, 1.2}
	betaData := []float32{0.1, -0.05, 0.0, 0.2}

	graph := &protos.GraphProto{
		Name: "decomposed_layernorm_test",
		Input: []*protos.ValueInfoProto{
			makeValueInfo("X", []int64{2, 3, 4}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("output", []int64{2, 3, 4}),
		},
		Initializer: []*protos.TensorProto{
			makeFloatTensorProto("gamma", []int64{4}, gammaData),
			makeFloatTensorProto("beta", []int64{4}, betaData),
			makeScalarFloatTensorProto("two", 2.0),
			makeScalarFloatTensorProto("eps", 1e-5),
		},
		Node: []*protos.NodeProto{
			{
				OpType: "ReduceMean", Input: []string{"X"}, Output: []string{"mean"},
				Attribute: []*protos.AttributeProto{
					{Name: "axes", Type: protos.AttributeProto_INTS, Ints: []int64{-1}},
				},
			},
			{OpType: "Sub", Input: []string{"X", "mean"}, Output: []string{"diff"}},
			{OpType: "Pow", Input: []string{"diff", "two"}, Output: []string{"sq"}},
			{
				OpType: "ReduceMean", Input: []string{"sq"}, Output: []string{"var"},
				Attribute: []*protos.AttributeProto{
					{Name: "axes", Type: protos.AttributeProto_INTS, Ints: []int64{-1}},
				},
			},
			{OpType: "Add", Input: []string{"var", "eps"}, Output: []string{"varEps"}},
			{OpType: "Sqrt", Input: []string{"varEps"}, Output: []string{"std"}},
			{OpType: "Div", Input: []string{"diff", "std"}, Output: []string{"norm"}},
			{OpType: "Mul", Input: []string{"norm", "gamma"}, Output: []string{"scaled"}},
			{OpType: "Add", Input: []string{"scaled", "beta"}, Output: []string{"output"}},
		},
	}

	m := buildTestModel(t, graph)
	require.Len(t, m.DetectedFusions, 1, "expected 1 fusion")
	cand := m.DetectedFusions["output"]
	require.NotNil(t, cand)
	assert.Equal(t, "LayerNorm", cand.Name())

	xData := make([]float32, 2*3*4)
	for i := range xData {
		xData[i] = float32(i)*0.15 - 0.5
	}

	runFusedVsUnfused(t, graph, map[string]*tensors.Tensor{
		"X": tensors.FromFlatDataAndDimensions(xData, 2, 3, 4),
	})

	t.Run("noninteger variance exponent", func(t *testing.T) {
		modified := proto.Clone(graph).(*protos.GraphProto)
		modified.Initializer[2] = makeScalarFloatTensorProto("two", math.Nextafter32(2, 3))
		assert.Nil(t, buildTestModel(t, modified).DetectedFusions["output"])
	})

	for _, tc := range []struct {
		variant          string
		wantFusedOutput  string // empty means no fusion expected
		skipNumericCheck bool
	}{
		{variant: "all axes", wantFusedOutput: ""},
		{variant: "non-last axes input", wantFusedOutput: "norm"},
		{variant: "vector epsilon", wantFusedOutput: ""},
		{variant: "zero epsilon", wantFusedOutput: ""},
		{variant: "NaN epsilon", wantFusedOutput: "", skipNumericCheck: true},
		{variant: "+Inf epsilon", wantFusedOutput: ""},
	} {
		t.Run(tc.variant, func(t *testing.T) {
			graph := proto.Clone(graph).(*protos.GraphProto)
			switch tc.variant {
			case "all axes":
				graph.Node[0].Attribute = nil
				graph.Node[3].Attribute = nil
			case "non-last axes input":
				graph.Initializer = append(graph.Initializer, &protos.TensorProto{
					Name: "axis", DataType: int32(protos.TensorProto_INT64), Dims: []int64{1}, Int64Data: []int64{1},
				})
				for _, i := range []int{0, 3} {
					graph.Node[i].Attribute = nil
					graph.Node[i].Input = append(graph.Node[i].Input, "axis")
				}
			case "vector epsilon", "zero epsilon", "NaN epsilon", "+Inf epsilon":
				for _, tp := range graph.Initializer {
					if tp.Name == "eps" {
						switch tc.variant {
						case "zero epsilon":
							tp.FloatData = []float32{0}
						case "vector epsilon":
							tp.Dims = []int64{4}
							tp.FloatData = []float32{0.01, 0.25, 1, 2}
						case "NaN epsilon":
							tp.FloatData = []float32{float32(math.NaN())}
						case "+Inf epsilon":
							tp.FloatData = []float32{float32(math.Inf(1))}
						}
					}
				}
			}
			mVariant := buildTestModel(t, graph)
			if tc.wantFusedOutput == "" {
				assert.Empty(t, mVariant.DetectedFusions)
			} else {
				assert.NotNil(t, mVariant.DetectedFusions[tc.wantFusedOutput])
				assert.Nil(t, mVariant.DetectedFusions["output"])
			}
			if !tc.skipNumericCheck {
				runFusedVsUnfused(t, graph, map[string]*tensors.Tensor{
					"X": tensors.FromFlatDataAndDimensions(xData, 2, 3, 4),
				})
			}
		})
	}

	// Non-trailing axis on a square [2, 4, 4] input where gamma.Size() == normSize (4 == 4):
	// gamma/beta must NOT be absorbed into FusedLayerNorm because ONNX Mul/Add broadcasts them
	// along axis 2, whereas FusedLayerNorm would apply them along the normalized axis 1.
	t.Run("non-trailing axis square tensor preserves right-aligned gamma", func(t *testing.T) {
		sqGraph := proto.Clone(graph).(*protos.GraphProto)
		sqGraph.Input[0] = makeValueInfo("X", []int64{2, 4, 4})
		sqGraph.Output[0] = makeValueInfo("output", []int64{2, 4, 4})
		sqGraph.Initializer = append(sqGraph.Initializer, &protos.TensorProto{
			Name: "axis", DataType: int32(protos.TensorProto_INT64), Dims: []int64{1}, Int64Data: []int64{1},
		})
		for _, i := range []int{0, 3} {
			sqGraph.Node[i].Attribute = nil
			sqGraph.Node[i].Input = append(sqGraph.Node[i].Input, "axis")
		}
		mSq := buildTestModel(t, sqGraph)
		require.NotNil(t, mSq.DetectedFusions["norm"])
		require.Nil(t, mSq.DetectedFusions["output"])

		sqData := make([]float32, 2*4*4)
		for i := range sqData {
			sqData[i] = float32(i)*0.13 - 1.0
		}
		runFusedVsUnfused(t, sqGraph, map[string]*tensors.Tensor{
			"X": tensors.FromFlatDataAndDimensions(sqData, 2, 4, 4),
		})
	})

	// Constant nodes using value_ints (for ReduceMean axes) and value_int (for Pow exponent).
	t.Run("Constant value_ints axes and value_int exponent", func(t *testing.T) {
		constGraph := proto.Clone(graph).(*protos.GraphProto)
		// Drop "two" initializer and replace with Constant(value_int=2) + Constant(value_ints=[-1]).
		constGraph.Initializer = []*protos.TensorProto{
			constGraph.Initializer[0],
			constGraph.Initializer[1],
			constGraph.Initializer[3],
		}
		constNodes := []*protos.NodeProto{
			{
				OpType: "Constant", Output: []string{"two"},
				Attribute: []*protos.AttributeProto{{Name: "value_int", Type: protos.AttributeProto_INT, I: 2}},
			},
			{
				OpType: "Constant", Output: []string{"axes_const"},
				Attribute: []*protos.AttributeProto{{Name: "value_ints", Type: protos.AttributeProto_INTS, Ints: []int64{-1}}},
			},
		}
		for _, i := range []int{0, 3} {
			constGraph.Node[i].Attribute = nil
			constGraph.Node[i].Input = append(constGraph.Node[i].Input, "axes_const")
		}
		constGraph.Node = append(constNodes, constGraph.Node...)
		mConst := buildTestModel(t, constGraph)
		require.NotNil(t, mConst.DetectedFusions["output"])
		runFusedVsUnfused(t, constGraph, map[string]*tensors.Tensor{
			"X": tensors.FromFlatDataAndDimensions(xData, 2, 3, 4),
		})
	})

	t.Run("reversed power", func(t *testing.T) {
		reversed := proto.Clone(graph).(*protos.GraphProto)
		pow := reversed.Node[2]
		require.Equal(t, "Pow", pow.OpType)
		pow.Input[0], pow.Input[1] = pow.Input[1], pow.Input[0]
		runFusedVsUnfused(t, reversed, map[string]*tensors.Tensor{
			"X": tensors.FromFlatDataAndDimensions(xData, 2, 3, 4),
		})
		assert.Nil(t, buildTestModel(t, reversed).DetectedFusions["output"])
	})
}

func TestSDPABSHDTransposeAbsorption(t *testing.T) {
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

func TestDenseBiasOnlyFusion(t *testing.T) {
	inFeatures := 8
	outFeatures := 16
	wData := make([]float32, inFeatures*outFeatures)
	bData := make([]float32, outFeatures)
	for i := range wData {
		wData[i] = float32(i%7)*0.1 - 0.3
	}
	for i := range bData {
		bData[i] = float32(i%3) * 0.05
	}

	graph := &protos.GraphProto{
		Name: "dense_bias_only_test",
		Input: []*protos.ValueInfoProto{
			makeValueInfo("x", []int64{2, int64(inFeatures)}),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("out", []int64{2, int64(outFeatures)}),
		},
		Initializer: []*protos.TensorProto{
			makeFloatTensorProto("W", []int64{int64(inFeatures), int64(outFeatures)}, wData),
			makeFloatTensorProto("B", []int64{int64(outFeatures)}, bData),
		},
		Node: []*protos.NodeProto{
			{OpType: "MatMul", Input: []string{"x", "W"}, Output: []string{"mm_out"}},
			{OpType: "Add", Input: []string{"mm_out", "B"}, Output: []string{"out"}},
		},
	}

	m := buildTestModel(t, graph)
	cand := m.DetectedFusions["out"]
	require.NotNil(t, cand, "expected Dense fusion for MatMul + Add(bias)")

	xData := make([]float32, 2*inFeatures)
	for i := range xData {
		xData[i] = float32(i%11)*0.1 - 0.5
	}
	runFusedVsUnfused(t, graph, map[string]*tensors.Tensor{
		"x": tensors.FromFlatDataAndDimensions(xData, 2, inFeatures),
	})
}

func TestSDPAExpandedKeyPaddingMask(t *testing.T) {
	// Tests that a 2D attention_mask [B, S] expanded to [B, 1, S, S] via:
	//   Unsqueeze(1) -> Unsqueeze(2) -> Expand([B, 1, S, S]) -> Cast(f32) -> Sub(1.0, x) -> Cast(bool) -> Where(c, -1e9, 0.0)
	// has its Expand pushed down by ImplicitExpandPushdown and unwrapped by SDPA fusion so that
	// SDPA receives the unexpanded [B, 1, 1, S] mask and matches unfused outputs across all
	// query positions (including padded query positions).
	sqrtD := float32(math.Sqrt(8))
	batch, seqLen, numHeads, headDim := int64(2), int64(4), int64(2), int64(8)

	maskValueInfo := &protos.ValueInfoProto{
		Name: "attention_mask",
		Type: &protos.TypeProto{
			Value: &protos.TypeProto_TensorType{
				TensorType: &protos.TypeProto_Tensor{
					ElemType: int32(protos.TensorProto_INT64),
					Shape: &protos.TensorShapeProto{
						Dim: []*protos.TensorShapeProto_Dimension{
							{Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: batch}},
							{Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: seqLen}},
						},
					},
				},
			},
		},
	}

	graph := &protos.GraphProto{
		Name: "sdpa_expanded_key_padding_mask",
		Input: []*protos.ValueInfoProto{
			makeValueInfo("Q_bshd", []int64{batch, seqLen, numHeads, headDim}),
			makeValueInfo("K_bshd", []int64{batch, seqLen, numHeads, headDim}),
			makeValueInfo("V_bshd", []int64{batch, seqLen, numHeads, headDim}),
			maskValueInfo,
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

func TestSDPASoftmaxDefaultAxis(t *testing.T) {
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

func TestIsLastRank(t *testing.T) {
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

func testDenseLegacyBiasBroadcast(t *testing.T) {
	for _, axis := range []int64{0, 1} {
		t.Run(fmt.Sprintf("axis=%d", axis), func(t *testing.T) {
			graph := &protos.GraphProto{
				Input: []*protos.ValueInfoProto{
					makeValueInfo("x", []int64{128, 64}),
				},
				Output: []*protos.ValueInfoProto{
					makeValueInfo("act_out", []int64{128, 128}),
				},
				Initializer: []*protos.TensorProto{
					makeFloatTensorProto("W", []int64{64, 128}, make([]float32, 64*128)),
					makeFloatTensorProto("B", []int64{128}, make([]float32, 128)),
				},
				ValueInfo: []*protos.ValueInfoProto{
					makeValueInfo("mm_out", []int64{128, 128}),
					makeValueInfo("bias_out", []int64{128, 128}),
				},
				Node: []*protos.NodeProto{
					{OpType: "MatMul", Input: []string{"x", "W"}, Output: []string{"mm_out"}},
					{
						OpType: "Add",
						Input:  []string{"mm_out", "B"},
						Output: []string{"bias_out"},
						Attribute: []*protos.AttributeProto{
							{Name: "broadcast", Type: protos.AttributeProto_INT, I: 1},
							{Name: "axis", Type: protos.AttributeProto_INT, I: axis},
						},
					},
					{OpType: "Relu", Input: []string{"bias_out"}, Output: []string{"act_out"}},
				},
			}
			buf, err := proto.Marshal(&protos.ModelProto{
				Graph:       graph,
				OpsetImport: []*protos.OperatorSetIdProto{{Version: 6}},
			})
			require.NoError(t, err)
			m, err := onnxgomlx.Parse(buf)
			require.NoError(t, err)
			require.Equal(t, axis == 1, m.DetectedFusions["act_out"] != nil)
		})
	}
}

func TestDense(t *testing.T) {
	t.Run("LegacyBiasBroadcast", testDenseLegacyBiasBroadcast)
}
