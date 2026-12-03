// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusion

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
)

// testDenseDetectGelu tests that MatMul → Add(bias) → Gelu is detected.
func testDenseDetectGelu(t *testing.T) {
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

// testDenseDetectGeluNoBias tests that MatMul → Gelu (no bias) is detected.
func testDenseDetectGeluNoBias(t *testing.T) {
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

// testDenseGeluIntegration runs the fused Dense+Gelu path and compares with unfused output.
func testDenseGeluIntegration(t *testing.T) {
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

// testDenseGeluForceApproximate tests that ForceApproximateGelu converts DenseGelu to approximate GELU.
func testDenseGeluForceApproximate(t *testing.T) {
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

// testDenseDecomposedGelu tests that decomposed Erf-based GELU after MatMul+Add is fused.
func testDenseDecomposedGelu(t *testing.T) {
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

// testDenseDetectActivationPatterns tests that MatMul → Add(bias) → Activation is detected for various activations.
func testDenseDetectActivationPatterns(t *testing.T) {
	testCases := []struct {
		opType   string
		attrs    []*protos.AttributeProto
		expected string
	}{
		{opType: "Relu", expected: "DenseRelu"},
		{opType: "Sigmoid", expected: "DenseSigmoid"},
		{opType: "Tanh", expected: "DenseTanh"},
		{opType: "Swish", expected: "DenseSilu"},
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

// testDenseActivationIntegration runs fused Dense+Activation paths and compares with unfused output.
func testDenseActivationIntegration(t *testing.T) {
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
		name   string
		opType string
		attrs  []*protos.AttributeProto
	}{
		{opType: "Relu"},
		{opType: "Sigmoid"},
		{opType: "Tanh"},
		{opType: "HardSwish"},
		{opType: "Swish"},
		{
			name:   "SwishCustomAlpha",
			opType: "Swish",
			attrs:  []*protos.AttributeProto{{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: -1}},
		},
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
		name := tc.name
		if name == "" {
			name = tc.opType
		}
		t.Run(name, func(t *testing.T) {
			graphProto := &protos.GraphProto{
				Name: "dense_" + name + "_test",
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

func testDenseBiasOnly(t *testing.T) {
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

func testDenseActivationPreservesCustomAttributes(t *testing.T) {
	for _, test := range []struct {
		op, attr string
		value    float32
	}{{"Swish", "alpha", 0}, {"Swish", "alpha", 1.0005}, {"HardSigmoid", "alpha", .20005}, {"HardSigmoid", "beta", .50005}, {"LeakyRelu", "alpha", .30005}, {"Selu", "alpha", 1.67331324}, {"Selu", "gamma", 1.05075098}} {
		node := &protos.NodeProto{OpType: test.op, Attribute: []*protos.AttributeProto{{Name: test.attr, Type: protos.AttributeProto_FLOAT, F: test.value}}}
		require.Equal(t, activation.TypeNone, denseActivationType(&onnxgomlx.Model{}, node), "parameterless activation kind cannot preserve %s %s=%v", test.op, test.attr, test.value)
	}
	for _, test := range []struct {
		op    string
		attrs []*protos.AttributeProto
		kind  activation.Type
	}{
		{op: "Swish", kind: activation.TypeSilu},
		{op: "Swish", attrs: []*protos.AttributeProto{{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: 1.0}}, kind: activation.TypeSilu},
		{op: "Silu", kind: activation.TypeSilu},
		{op: "HardSigmoid", kind: activation.TypeHardSigmoid},
		{op: "LeakyRelu", attrs: []*protos.AttributeProto{{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: 0.3}}, kind: activation.TypeLeakyRelu},
		{op: "LeakyRelu", kind: activation.TypeNone},
		{op: "Selu", kind: activation.TypeSelu},
	} {
		require.Equal(t, test.kind, denseActivationType(&onnxgomlx.Model{}, &protos.NodeProto{OpType: test.op, Attribute: test.attrs}))
	}
}

func testDenseLegacySelu(t *testing.T) {
	for _, tc := range []struct {
		name    string
		version int64
		attrs   []*protos.AttributeProto
		want    activation.Type
	}{
		{
			name:    "opset5_defaults",
			version: 5,
			want:    activation.TypeNone,
		},
		{
			name:    "opset5_partial_modern_alpha",
			version: 5,
			attrs: []*protos.AttributeProto{
				{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: float32(activation.SeluAlpha)},
			},
			want: activation.TypeNone,
		},
		{
			name:    "opset5_explicit_modern_attrs",
			version: 5,
			attrs: []*protos.AttributeProto{
				{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: float32(activation.SeluAlpha)},
				{Name: "gamma", Type: protos.AttributeProto_FLOAT, F: float32(activation.SeluScale)},
			},
			want: activation.TypeSelu,
		},
		{
			name:    "opset6_defaults",
			version: 6,
			want:    activation.TypeSelu,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := &onnxgomlx.Model{Proto: protos.ModelProto{OpsetImport: []*protos.OperatorSetIdProto{{Version: tc.version}}}}
			require.Equal(t, tc.want, denseActivationType(m, &protos.NodeProto{OpType: "Selu", Attribute: tc.attrs}))
		})
	}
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
	t.Run("DetectGelu", testDenseDetectGelu)
	t.Run("DetectGeluNoBias", testDenseDetectGeluNoBias)
	t.Run("GeluIntegration", testDenseGeluIntegration)
	t.Run("GeluForceApproximate", testDenseGeluForceApproximate)
	t.Run("DecomposedGelu", testDenseDecomposedGelu)
	t.Run("DetectActivationPatterns", testDenseDetectActivationPatterns)
	t.Run("ActivationIntegration", testDenseActivationIntegration)
	t.Run("BiasOnly", testDenseBiasOnly)
	t.Run("ActivationPreservesCustomAttributes", testDenseActivationPreservesCustomAttributes)
	t.Run("LegacySelu", testDenseLegacySelu)
	t.Run("LegacyBiasBroadcast", testDenseLegacyBiasBroadcast)
}
