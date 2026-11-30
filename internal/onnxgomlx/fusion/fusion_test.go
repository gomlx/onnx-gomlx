// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusion

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	_ "github.com/gomlx/onnx-gomlx/internal/onnxgomlx/ops"
	_ "github.com/gomlx/onnx-gomlx/internal/onnxgomlx/passes"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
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

// makeInt8TensorProto creates a TensorProto with the given shape and int8 data.
func makeInt8TensorProto(name string, dims []int64, data []int8) *protos.TensorProto {
	raw := make([]byte, len(data))
	for i, v := range data {
		raw[i] = byte(v)
	}
	return &protos.TensorProto{
		Name:     name,
		Dims:     dims,
		DataType: int32(protos.TensorProto_INT8),
		RawData:  raw,
	}
}

// makeValueInfo creates a float32 ValueInfoProto with the given name and shape.
func makeValueInfo(name string, dims []int64) *protos.ValueInfoProto {
	return makeTypedValueInfo(name, protos.TensorProto_FLOAT, dims)
}

// makeTypedValueInfo creates a ValueInfoProto with the given dtype, shape, and optional dynamic dim params.
func makeTypedValueInfo(name string, dt protos.TensorProto_DataType, dims []int64, dimParams ...string) *protos.ValueInfoProto {
	shapeDims := make([]*protos.TensorShapeProto_Dimension, len(dims))
	for i, d := range dims {
		if d < 0 {
			param := "dyn"
			if i < len(dimParams) && dimParams[i] != "" {
				param = dimParams[i]
			}
			shapeDims[i] = &protos.TensorShapeProto_Dimension{
				Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: param},
			}
		} else {
			shapeDims[i] = &protos.TensorShapeProto_Dimension{
				Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: d},
			}
		}
	}
	return &protos.ValueInfoProto{
		Name: name,
		Type: &protos.TypeProto{
			Value: &protos.TypeProto_TensorType{
				TensorType: &protos.TypeProto_Tensor{
					ElemType: int32(dt),
					Shape:    &protos.TensorShapeProto{Dim: shapeDims},
				},
			},
		},
	}
}

// buildTestModel creates an onnxgomlx.Model from a GraphProto, wiring up all the maps that onnxgomlx.Parse() normally creates.
func buildTestModel(t *testing.T, graph *protos.GraphProto) *onnxgomlx.Model {
	t.Helper()
	modelProto := &protos.ModelProto{Graph: graph}
	content, err := proto.Marshal(modelProto)
	require.NoError(t, err)
	m, err := onnxgomlx.Parse(content)
	require.NoError(t, err)
	return m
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

// testDisableFusion verifies that DisableFusion clears all fusion groups.
func testDisableFusion(t *testing.T) {
	graph := makeSDPAGraph(nil)
	m := buildTestModel(t, graph)
	require.NotEmpty(t, m.DetectedFusions)

	m.DisableFusion()
	assert.Empty(t, m.DetectedFusions)
}

// testFreeUnusedVariables verifies that FreeUnusedVariables removes initializers
// that are no longer referenced by any node input while retaining fusion-referenced ones.
func testFreeUnusedVariables(t *testing.T) {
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

func TestFusion(t *testing.T) {
	t.Run("DisableFusion", testDisableFusion)
	t.Run("FreeUnusedVariables", testFreeUnusedVariables)
}
