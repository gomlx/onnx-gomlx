// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxgomlx_test

import (
	"bytes"
	"slices"
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/support/testutil"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	_ "github.com/gomlx/onnx-gomlx/internal/onnxgomlx/all"
	"github.com/gomlx/onnx-gomlx/onnx"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	_ "github.com/gomlx/gomlx/backends/default"
)

func makeValueInfo(name string, dt protos.TensorProto_DataType, dims ...int64) *protos.ValueInfoProto {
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
					ElemType: int32(dt),
					Shape:    &protos.TensorShapeProto{Dim: shapeDims},
				},
			},
		},
	}
}

func makeConstTensorNode(outName string, tp *protos.TensorProto) *protos.NodeProto {
	return &protos.NodeProto{
		OpType: "Constant",
		Output: []string{outName},
		Attribute: []*protos.AttributeProto{
			{Name: "value", Type: protos.AttributeProto_TENSOR, T: tp},
		},
	}
}

func parseProtoModel(t *testing.T, g *protos.GraphProto) *onnxgomlx.Model {
	t.Helper()
	mp := &protos.ModelProto{
		IrVersion: 8,
		OpsetImport: []*protos.OperatorSetIdProto{
			{Domain: "", Version: 17},
		},
		Graph: g,
	}
	raw, err := proto.Marshal(mp)
	require.NoError(t, err)
	m, err := onnxgomlx.Parse(raw)
	require.NoError(t, err)
	t.Cleanup(func() { _ = m.Close() })
	return m
}

func TestVariablesToScope(t *testing.T) {
	t.Run("TrainableByDType", func(t *testing.T) {
		m := parseProtoModel(t, &protos.GraphProto{
			Name:   "trainable_dtypes",
			Input:  []*protos.ValueInfoProto{makeValueInfo("x", protos.TensorProto_FLOAT, 2)},
			Output: []*protos.ValueInfoProto{makeValueInfo("y", protos.TensorProto_FLOAT, 2)},
			Initializer: []*protos.TensorProto{
				{Name: "w_f32", Dims: []int64{2}, DataType: int32(protos.TensorProto_FLOAT), FloatData: []float32{1.0, 2.0}},
				{Name: "w_f64", Dims: []int64{2}, DataType: int32(protos.TensorProto_DOUBLE), DoubleData: []float64{1.0, 2.0}},
				{Name: "w_f16", Dims: []int64{2}, DataType: int32(protos.TensorProto_FLOAT16), RawData: []byte{0x00, 0x3c, 0x00, 0x40}},
				{Name: "w_bf16", Dims: []int64{2}, DataType: int32(protos.TensorProto_BFLOAT16), RawData: []byte{0x80, 0x3f, 0x00, 0x40}},
				{Name: "w_c64", Dims: []int64{1}, DataType: int32(protos.TensorProto_COMPLEX64), RawData: make([]byte, 8)},
				{Name: "w_quant_int8", Dims: []int64{2}, DataType: int32(protos.TensorProto_INT8), RawData: []byte{1, 2}},
				{Name: "w_quant_uint8", Dims: []int64{2}, DataType: int32(protos.TensorProto_UINT8), RawData: []byte{3, 4}},
				{Name: "shape_int64", Dims: []int64{2}, DataType: int32(protos.TensorProto_INT64), Int64Data: []int64{1, 2}},
				{Name: "idx_int32", Dims: []int64{1}, DataType: int32(protos.TensorProto_INT32), Int32Data: []int32{0}},
				{Name: "flag_bool", Dims: []int64{1}, DataType: int32(protos.TensorProto_BOOL), Int32Data: []int32{1}},
			},
			Node: []*protos.NodeProto{
				{OpType: "Add", Input: []string{"x", "w_f32"}, Output: []string{"y"}},
			},
		})

		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))

		onnxScope := store.RootScope().At(onnx.ModelScope)
		expectedTrainable := map[string]bool{
			"w_f32":         true,
			"w_f64":         true,
			"w_f16":         true,
			"w_bf16":        true,
			"w_c64":         true,
			"w_quant_int8":  false,
			"w_quant_uint8": false,
			"shape_int64":   false,
			"idx_int32":     false,
			"flag_bool":     false,
		}
		for name, wantTrainable := range expectedTrainable {
			v := onnxScope.GetVariable(name)
			require.NotNil(t, v, "expected variable %q to exist in scope", name)
			assert.Equal(t, wantTrainable, v.Trainable, "unexpected Trainable flag for %q (%s)", name, v.DType())
		}
	})

	t.Run("SubgraphInitializersDefaultAsVariables", func(t *testing.T) {
		body := &protos.GraphProto{
			Name: "loop_body",
			Input: []*protos.ValueInfoProto{
				makeValueInfo("iter", protos.TensorProto_INT64),
				makeValueInfo("cond_in", protos.TensorProto_BOOL),
				makeValueInfo("x_in", protos.TensorProto_FLOAT, 2),
			},
			Output: []*protos.ValueInfoProto{
				makeValueInfo("cond_in", protos.TensorProto_BOOL),
				makeValueInfo("x_out", protos.TensorProto_FLOAT, 2),
			},
			Initializer: []*protos.TensorProto{
				// Shadows outer "b" — lives in nested scope /ONNX/my_loop/body/b.
				{Name: "b", Dims: []int64{2}, DataType: int32(protos.TensorProto_FLOAT), FloatData: []float32{2.0, 3.0}},
			},
			Node: []*protos.NodeProto{
				{OpType: "Add", Input: []string{"x_in", "b"}, Output: []string{"x_out"}},
			},
		}
		m := parseProtoModel(t, &protos.GraphProto{
			Name:   "subgraph_init_vars",
			Input:  []*protos.ValueInfoProto{makeValueInfo("x", protos.TensorProto_FLOAT, 2)},
			Output: []*protos.ValueInfoProto{makeValueInfo("y", protos.TensorProto_FLOAT, 2)},
			Initializer: []*protos.TensorProto{
				{Name: "b", Dims: []int64{2}, DataType: int32(protos.TensorProto_FLOAT), FloatData: []float32{10.0, 20.0}},
			},
			Node: []*protos.NodeProto{
				makeConstTensorNode("trips", &protos.TensorProto{DataType: int32(protos.TensorProto_INT64), Int64Data: []int64{2}}),
				{
					OpType: "Loop",
					Name:   "my_loop",
					Input:  []string{"trips", "", "x"},
					Output: []string{"loop_out"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
				{OpType: "Add", Input: []string{"loop_out", "b"}, Output: []string{"y"}},
			},
		})

		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))

		outerB := store.RootScope().At(onnx.ModelScope).GetVariable("b")
		innerB := store.RootScope().At(onnx.ModelScope).At("my_loop").At("body").GetVariable("b")
		require.NotNil(t, outerB)
		require.NotNil(t, innerB)
		assert.Equal(t, 2, store.RootScope().NumVariables())

		// Mutate innerB from [2, 3] to [5, 7] and verify execution reflects the updated variable.
		require.NoError(t, innerB.SetValue(tensors.FromValue([]float32{5.0, 7.0})))

		backend := testutil.BuildTestBackend()
		y := model.MustCallOnce(backend, store, func(scope *model.Scope, x *graph.Node) *graph.Node {
			return m.CallGraph(scope, x.Graph(), map[string]*graph.Node{"x": x})[0]
		}, []float32{1.0, 1.0})
		// [1, 1] + 2*[5, 7] + [10, 20] = [21, 35]
		assert.InDeltaSlice(t, []float32{21.0, 35.0}, tensors.MustCopyFlatData[float32](y), 1e-5)

		// ScopeToONNX writes updated innerB back into the subgraph initializer in place.
		require.NoError(t, m.ScopeToONNX(store.RootScope()))
		assert.Equal(t, []float32{5.0, 7.0}, m.Proto.Graph.Node[1].Attribute[0].G.Initializer[0].FloatData)
		assert.Equal(t, []float32{10.0, 20.0}, m.Proto.Graph.Initializer[0].FloatData)
	})
}

func TestConstantsAsVariables(t *testing.T) {
	t.Run("TopLevelFilterAndInPlaceWriteBack", func(t *testing.T) {
		m := parseProtoModel(t, &protos.GraphProto{
			Name:   "const_weights_model",
			Input:  []*protos.ValueInfoProto{makeValueInfo("x", protos.TensorProto_FLOAT, 1, 2)},
			Output: []*protos.ValueInfoProto{makeValueInfo("y", protos.TensorProto_FLOAT, 1, 2)},
			Node: []*protos.NodeProto{
				makeConstTensorNode("w", &protos.TensorProto{
					Dims:      []int64{2, 2},
					DataType:  int32(protos.TensorProto_FLOAT),
					FloatData: []float32{1, 0, 0, 2},
				}),
				makeConstTensorNode("b", &protos.TensorProto{
					Dims:      []int64{2},
					DataType:  int32(protos.TensorProto_FLOAT),
					FloatData: []float32{3, 4},
				}),
				// Rank-0 scalar float: must remain a constant under FilterLikeWeights.
				makeConstTensorNode("scale", &protos.TensorProto{
					DataType:  int32(protos.TensorProto_FLOAT),
					FloatData: []float32{0.5},
				}),
				// Int64 shape tensor: must remain a constant under FilterLikeWeights.
				makeConstTensorNode("shape_c", &protos.TensorProto{
					Dims:      []int64{2},
					DataType:  int32(protos.TensorProto_INT64),
					Int64Data: []int64{1, 2},
				}),
				{OpType: "MatMul", Input: []string{"x", "w"}, Output: []string{"mm"}},
				{OpType: "Add", Input: []string{"mm", "b"}, Output: []string{"ab"}},
				{OpType: "Mul", Input: []string{"ab", "scale"}, Output: []string{"scaled"}},
				{OpType: "Reshape", Input: []string{"scaled", "shape_c"}, Output: []string{"y"}},
			},
		})

		// Default: 0 variables, CallGraph works with nil scope.
		defaultStore := model.NewStore()
		require.NoError(t, m.VariablesToScope(defaultStore.RootScope()))
		assert.Equal(t, 0, defaultStore.RootScope().NumVariables())

		backend := testutil.BuildTestBackend()
		outDefault := graph.MustExecOnce(backend, func(x *graph.Node) *graph.Node {
			return m.CallGraph(nil, x.Graph(), map[string]*graph.Node{"x": x})[0]
		}, [][]float32{{2, 5}})
		// ([2, 5] @ [[1,0],[0,2]] + [3, 4]) * 0.5 = ([2, 10] + [3, 4]) * 0.5 = [2.5, 7.0]
		assert.InDeltaSlice(t, []float32{2.5, 7.0}, tensors.MustCopyFlatData[float32](outDefault), 1e-5)

		// Enable FilterLikeWeights for Constant nodes: only "w" and "b" become variables.
		m.WithConstantsAsVariables(onnx.FilterLikeWeights)
		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))
		assert.Equal(t, 2, store.RootScope().NumVariables())

		onnxScope := store.RootScope().At(onnx.ModelScope)
		vW := onnxScope.GetVariable("w")
		vB := onnxScope.GetVariable("b")
		require.NotNil(t, vW)
		require.NotNil(t, vB)
		assert.Nil(t, onnxScope.GetVariable("scale"))
		assert.Nil(t, onnxScope.GetVariable("shape_c"))
		assert.True(t, vW.Trainable)
		assert.True(t, vB.Trainable)

		// Simulate fine-tuning update of "b" from [3, 4] to [13, 14].
		y := model.MustCallOnce(backend, store, func(scope *model.Scope, x *graph.Node) *graph.Node {
			g := x.Graph()
			outs := m.CallGraph(scope, g, map[string]*graph.Node{"x": x})
			vb := scope.At(onnx.ModelScope).GetVariable("b")
			vb.SetNodeValue(graph.AddScalar(vb.NodeValue(g), 10.0))
			return outs[0]
		}, [][]float32{{2, 5}})
		assert.InDeltaSlice(t, []float32{2.5, 7.0}, tensors.MustCopyFlatData[float32](y), 1e-5)

		// Write back via ScopeToONNX: must update Constant node in place without creating Initializers.
		require.NoError(t, m.ScopeToONNX(store.RootScope()))
		assert.Empty(t, m.Proto.Graph.Initializer, "ScopeToONNX must not convert Constant nodes into Initializers")

		// Round-trip through serialization and re-parse.
		var buf bytes.Buffer
		require.NoError(t, m.Write(&buf))
		m2, err := onnxgomlx.Parse(buf.Bytes())
		require.NoError(t, err)
		defer func() { _ = m2.Close() }()
		assert.Empty(t, m2.Proto.Graph.Initializer)

		// Verify re-parsed model reflects updated bias [13, 14] -> ([2,10]+[13,14])*0.5 = [7.5, 12.0].
		outReloaded := graph.MustExecOnce(backend, func(x *graph.Node) *graph.Node {
			return m2.CallGraph(nil, x.Graph(), map[string]*graph.Node{"x": x})[0]
		}, [][]float32{{2, 5}})
		assert.InDeltaSlice(t, []float32{7.5, 12.0}, tensors.MustCopyFlatData[float32](outReloaded), 1e-5)
	})

	t.Run("ScalarAndListConstantAttributesRoundTripAndValidation", func(t *testing.T) {
		m := parseProtoModel(t, &protos.GraphProto{
			Name:   "const_attr_forms",
			Input:  []*protos.ValueInfoProto{makeValueInfo("x", protos.TensorProto_FLOAT, 2)},
			Output: []*protos.ValueInfoProto{makeValueInfo("y", protos.TensorProto_FLOAT, 2)},
			Node: []*protos.NodeProto{
				{
					OpType:    "Constant",
					Output:    []string{"cf"},
					Attribute: []*protos.AttributeProto{{Name: "value_float", Type: protos.AttributeProto_FLOAT, F: 2.0}},
				},
				{
					OpType:    "Constant",
					Output:    []string{"cfs"},
					Attribute: []*protos.AttributeProto{{Name: "value_floats", Type: protos.AttributeProto_FLOATS, Floats: []float32{10.0, 20.0}}},
				},
				{
					OpType:    "Constant",
					Output:    []string{"ci"},
					Attribute: []*protos.AttributeProto{{Name: "value_int", Type: protos.AttributeProto_INT, I: 7}},
				},
				{
					OpType:    "Constant",
					Output:    []string{"cis"},
					Attribute: []*protos.AttributeProto{{Name: "value_ints", Type: protos.AttributeProto_INTS, Ints: []int64{1, 2}}},
				},
				{OpType: "Mul", Input: []string{"x", "cf"}, Output: []string{"m1"}},
				{OpType: "Add", Input: []string{"m1", "cfs"}, Output: []string{"y"}},
			},
		})

		// Select all Constant nodes as variables.
		m.WithConstantsAsVariables(func(onnx.TensorInfo) bool { return true })
		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))

		onnxScope := store.RootScope().At(onnx.ModelScope)
		vCF := onnxScope.GetVariable("cf")
		vCFs := onnxScope.GetVariable("cfs")
		vCI := onnxScope.GetVariable("ci")
		vCIs := onnxScope.GetVariable("cis")
		require.NotNil(t, vCF)
		require.NotNil(t, vCFs)
		require.NotNil(t, vCI)
		require.NotNil(t, vCIs)
		assert.True(t, vCF.Trainable)
		assert.True(t, vCFs.Trainable)
		assert.False(t, vCI.Trainable)
		assert.False(t, vCIs.Trainable)

		// Update values and write back via ScopeToONNX.
		require.NoError(t, vCF.SetValue(tensors.FromScalar(float32(3.5))))
		require.NoError(t, vCFs.SetValue(tensors.FromValue([]float32{100.0, 200.0})))
		require.NoError(t, vCI.SetValue(tensors.FromScalar(int64(99))))
		require.NoError(t, vCIs.SetValue(tensors.FromValue([]int64{3, 4})))
		require.NoError(t, m.ScopeToONNX(store.RootScope()))

		assert.Equal(t, float32(3.5), m.Proto.Graph.Node[0].Attribute[0].F)
		assert.Equal(t, []float32{100.0, 200.0}, m.Proto.Graph.Node[1].Attribute[0].Floats)
		assert.Equal(t, int64(99), m.Proto.Graph.Node[2].Attribute[0].I)
		assert.Equal(t, []int64{3, 4}, m.Proto.Graph.Node[3].Attribute[0].Ints)

		// Shape / dtype mismatch must fail cleanly in ScopeToONNX.
		require.NoError(t, vCFs.SetValue(tensors.FromValue([]float32{1, 2, 3})))
		err := m.ScopeToONNX(store.RootScope())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "value_floats")

		require.NoError(t, vCFs.SetValue(tensors.FromValue([]float64{1, 2})))
		err = m.ScopeToONNX(store.RootScope())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "value_floats")
	})

	t.Run("SubgraphConstantsInLoopAndConstantFoldedIf", func(t *testing.T) {
		thenBranch := &protos.GraphProto{
			Name:   "then_g",
			Output: []*protos.ValueInfoProto{makeValueInfo("if_out", protos.TensorProto_FLOAT, 2)},
			Node: []*protos.NodeProto{
				makeConstTensorNode("branch_bias", &protos.TensorProto{
					Dims:      []int64{2},
					DataType:  int32(protos.TensorProto_FLOAT),
					FloatData: []float32{10.0, 20.0},
				}),
				{OpType: "Add", Input: []string{"x_in", "branch_bias"}, Output: []string{"if_out"}},
			},
		}
		elseBranch := &protos.GraphProto{
			Name:   "else_g",
			Output: []*protos.ValueInfoProto{makeValueInfo("if_out", protos.TensorProto_FLOAT, 2)},
			Node: []*protos.NodeProto{
				// Same local Constant name as then_branch — must not collide!
				makeConstTensorNode("branch_bias", &protos.TensorProto{
					Dims:      []int64{2},
					DataType:  int32(protos.TensorProto_FLOAT),
					FloatData: []float32{-1.0, -2.0},
				}),
				{OpType: "Add", Input: []string{"x_in", "branch_bias"}, Output: []string{"if_out"}},
			},
		}
		loopBody := &protos.GraphProto{
			Name: "loop_body",
			Input: []*protos.ValueInfoProto{
				makeValueInfo("iter", protos.TensorProto_INT64),
				makeValueInfo("cond_in", protos.TensorProto_BOOL),
				makeValueInfo("x_in", protos.TensorProto_FLOAT, 2),
			},
			Output: []*protos.ValueInfoProto{
				makeValueInfo("cond_in", protos.TensorProto_BOOL),
				makeValueInfo("x_out", protos.TensorProto_FLOAT, 2),
			},
			Node: []*protos.NodeProto{
				makeConstTensorNode("always_true", &protos.TensorProto{
					DataType:  int32(protos.TensorProto_BOOL),
					Int32Data: []int32{1},
				}),
				{
					OpType: "If",
					Name:   "inner_if",
					Input:  []string{"always_true"},
					Output: []string{"x_out"},
					Attribute: []*protos.AttributeProto{
						{Name: "then_branch", Type: protos.AttributeProto_GRAPH, G: thenBranch},
						{Name: "else_branch", Type: protos.AttributeProto_GRAPH, G: elseBranch},
					},
				},
			},
		}
		m := parseProtoModel(t, &protos.GraphProto{
			Name:   "nested_const_vars",
			Input:  []*protos.ValueInfoProto{makeValueInfo("x", protos.TensorProto_FLOAT, 2)},
			Output: []*protos.ValueInfoProto{makeValueInfo("y", protos.TensorProto_FLOAT, 2)},
			Node: []*protos.NodeProto{
				makeConstTensorNode("trips", &protos.TensorProto{DataType: int32(protos.TensorProto_INT64), Int64Data: []int64{2}}),
				{
					OpType: "Loop",
					Name:   "outer_loop",
					Input:  []string{"trips", "", "x"},
					Output: []string{"y"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: loopBody},
					},
				},
			},
		})

		m.WithConstantsAsVariables(onnx.FilterLikeWeights)
		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))

		// Both branch_bias constants exist in distinct nested scopes without collision.
		thenVar := store.RootScope().At(onnx.ModelScope).At("outer_loop").At("body").At("inner_if").At("then_branch").GetVariable("branch_bias")
		elseVar := store.RootScope().At(onnx.ModelScope).At("outer_loop").At("body").At("inner_if").At("else_branch").GetVariable("branch_bias")
		require.NotNil(t, thenVar)
		require.NotNil(t, elseVar)
		assert.Equal(t, 2, store.RootScope().NumVariables())

		// Update thenVar from [10, 20] to [100, 200] — verifies constant-folded If inside Loop
		// uses the variable node rather than freezing the original Constant proto!
		require.NoError(t, thenVar.SetValue(tensors.FromValue([]float32{100.0, 200.0})))

		backend := testutil.BuildTestBackend()
		y := model.MustCallOnce(backend, store, func(scope *model.Scope, x *graph.Node) *graph.Node {
			return m.CallGraph(scope, x.Graph(), map[string]*graph.Node{"x": x})[0]
		}, []float32{1.0, 2.0})
		// [1, 2] + 2*[100, 200] = [201, 402]
		assert.InDeltaSlice(t, []float32{201.0, 402.0}, tensors.MustCopyFlatData[float32](y), 1e-5)

		// ScopeToONNX updates then_branch's Constant node in place on m.Proto, leaving else_branch untouched.
		require.NoError(t, m.ScopeToONNX(store.RootScope()))
		protoIfNode := m.Proto.Graph.Node[1].Attribute[0].G.Node[1]
		assert.Equal(t, []float32{100.0, 200.0}, protoIfNode.Attribute[0].G.Node[0].Attribute[0].T.FloatData)
		assert.Equal(t, []float32{-1.0, -2.0}, protoIfNode.Attribute[1].G.Node[0].Attribute[0].T.FloatData)
	})

	t.Run("StorageAgnosticQKVDenseFusion", func(t *testing.T) {
		// Three MatMuls sharing "x" whose weights are Constant nodes (0 Initializers).
		m := parseProtoModel(t, &protos.GraphProto{
			Name:   "const_qkv_fusion",
			Input:  []*protos.ValueInfoProto{makeValueInfo("x", protos.TensorProto_FLOAT, 1, 2)},
			Output: []*protos.ValueInfoProto{makeValueInfo("y", protos.TensorProto_FLOAT, 1, 2)},
			Node: []*protos.NodeProto{
				makeConstTensorNode("wq", &protos.TensorProto{Dims: []int64{2, 2}, DataType: int32(protos.TensorProto_FLOAT), FloatData: []float32{1, 0, 0, 1}}),
				makeConstTensorNode("wk", &protos.TensorProto{Dims: []int64{2, 2}, DataType: int32(protos.TensorProto_FLOAT), FloatData: []float32{2, 0, 0, 2}}),
				makeConstTensorNode("wv", &protos.TensorProto{Dims: []int64{2, 2}, DataType: int32(protos.TensorProto_FLOAT), FloatData: []float32{3, 0, 0, 3}}),
				{OpType: "MatMul", Input: []string{"x", "wq"}, Output: []string{"q"}},
				{OpType: "MatMul", Input: []string{"x", "wk"}, Output: []string{"k"}},
				{OpType: "MatMul", Input: []string{"x", "wv"}, Output: []string{"v"}},
				{OpType: "Add", Input: []string{"q", "k"}, Output: []string{"qk"}},
				{OpType: "Add", Input: []string{"qk", "v"}, Output: []string{"y"}},
			},
		})

		// QKVDense should have been detected even though weights were Constant nodes.
		require.NotEmpty(t, m.DetectedFusions)

		// Without WithConstantsAsVariables: CallGraph(nil, ...) still succeeds (no forced variable).
		backend := testutil.BuildTestBackend()
		outNoVars := graph.MustExecOnce(backend, func(x *graph.Node) *graph.Node {
			return m.CallGraph(nil, x.Graph(), map[string]*graph.Node{"x": x})[0]
		}, [][]float32{{1, 2}})
		assert.InDeltaSlice(t, []float32{6, 12}, tensors.MustCopyFlatData[float32](outNoVars), 1e-5)

		// With WithConstantsAsVariables(FilterLikeWeights): fused weight is exposed in Store and executes identically.
		m.WithConstantsAsVariables(onnx.FilterLikeWeights)
		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))
		assert.NotNil(t, store.RootScope().At(onnx.ModelScope).GetVariable("__fused_wQKV_x"))
		outWithVars := model.MustCallOnce(backend, store, func(scope *model.Scope, x *graph.Node) *graph.Node {
			return m.CallGraph(scope, x.Graph(), map[string]*graph.Node{"x": x})[0]
		}, [][]float32{{1, 2}})
		assert.InDeltaSlice(t, []float32{6, 12}, tensors.MustCopyFlatData[float32](outWithVars), 1e-5)
	})
}

func TestInitializersAsVariables(t *testing.T) {
	t.Run("FilterOutNonWeightsAndMaterialize", func(t *testing.T) {
		m := parseProtoModel(t, &protos.GraphProto{
			Name:   "init_filter_model",
			Input:  []*protos.ValueInfoProto{makeValueInfo("x", protos.TensorProto_FLOAT, 2, 2)},
			Output: []*protos.ValueInfoProto{makeValueInfo("y", protos.TensorProto_FLOAT, 1, 4)},
			Initializer: []*protos.TensorProto{
				{Name: "w", Dims: []int64{2, 2}, DataType: int32(protos.TensorProto_FLOAT), FloatData: []float32{1, 0, 0, 1}},
				{Name: "scalar_scale", DataType: int32(protos.TensorProto_FLOAT), FloatData: []float32{2.0}},
				{Name: "target_shape", Dims: []int64{2}, DataType: int32(protos.TensorProto_INT64), Int64Data: []int64{1, 4}},
			},
			Node: []*protos.NodeProto{
				{OpType: "MatMul", Input: []string{"x", "w"}, Output: []string{"mm"}},
				{OpType: "Mul", Input: []string{"mm", "scalar_scale"}, Output: []string{"scaled"}},
				{OpType: "Reshape", Input: []string{"scaled", "target_shape"}, Output: []string{"y"}},
			},
		})

		m.WithInitializersAsVariables(onnx.FilterLikeWeights)
		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))

		// Only "w" is uploaded; "scalar_scale" and "target_shape" are treated as GoMLX constants.
		assert.Equal(t, 1, store.RootScope().NumVariables())
		onnxScope := store.RootScope().At(onnx.ModelScope)
		assert.NotNil(t, onnxScope.GetVariable("w"))
		assert.Nil(t, onnxScope.GetVariable("scalar_scale"))
		assert.Nil(t, onnxScope.GetVariable("target_shape"))

		backend := testutil.BuildTestBackend()
		y := model.MustCallOnce(backend, store, func(scope *model.Scope, x *graph.Node) *graph.Node {
			return m.CallGraph(scope, x.Graph(), map[string]*graph.Node{"x": x})[0]
		}, [][]float32{{1, 2}, {3, 4}})
		assert.InDeltaSlice(t, []float32{2, 4, 6, 8}, tensors.MustCopyFlatData[float32](y), 1e-5)

		// ScopeToONNX succeeds cleanly without complaining that filtered initializers are missing.
		require.NoError(t, m.ScopeToONNX(store.RootScope()))
	})

	t.Run("FilterAllOutAllowsNilScope", func(t *testing.T) {
		m := parseProtoModel(t, &protos.GraphProto{
			Name:   "all_inits_as_const",
			Input:  []*protos.ValueInfoProto{makeValueInfo("x", protos.TensorProto_FLOAT, 2)},
			Output: []*protos.ValueInfoProto{makeValueInfo("y", protos.TensorProto_FLOAT, 2)},
			Initializer: []*protos.TensorProto{
				{Name: "b", Dims: []int64{2}, DataType: int32(protos.TensorProto_FLOAT), FloatData: []float32{5, 6}},
			},
			Node: []*protos.NodeProto{
				{OpType: "Add", Input: []string{"x", "b"}, Output: []string{"y"}},
			},
		})
		m.WithInitializersAsVariables(func(onnx.TensorInfo) bool { return false })

		backend := testutil.BuildTestBackend()
		y := graph.MustExecOnce(backend, func(x *graph.Node) *graph.Node {
			return m.CallGraph(nil, x.Graph(), map[string]*graph.Node{"x": x})[0]
		}, []float32{1, 2})
		assert.InDeltaSlice(t, []float32{6, 8}, tensors.MustCopyFlatData[float32](y), 1e-5)
	})
}

func TestIterConstantsAndInitializers(t *testing.T) {
	body := &protos.GraphProto{
		Name: "body_g",
		Input: []*protos.ValueInfoProto{
			makeValueInfo("iter", protos.TensorProto_INT64),
			makeValueInfo("cond_in", protos.TensorProto_BOOL),
			makeValueInfo("h", protos.TensorProto_FLOAT, 2),
		},
		Output: []*protos.ValueInfoProto{
			makeValueInfo("cond_in", protos.TensorProto_BOOL),
			makeValueInfo("h_out", protos.TensorProto_FLOAT, 2),
		},
		Initializer: []*protos.TensorProto{
			{Name: "sub_init", Dims: []int64{2}, DataType: int32(protos.TensorProto_FLOAT), FloatData: []float32{1, 2}},
		},
		Node: []*protos.NodeProto{
			makeConstTensorNode("sub_const", &protos.TensorProto{Dims: []int64{2}, DataType: int32(protos.TensorProto_FLOAT), FloatData: []float32{3, 4}}),
			{OpType: "Add", Input: []string{"h", "outer_w"}, Output: []string{"t1"}},
			{OpType: "Add", Input: []string{"t1", "sub_init"}, Output: []string{"t2"}},
			{OpType: "Add", Input: []string{"t2", "sub_const"}, Output: []string{"h_out"}},
		},
	}
	m := parseProtoModel(t, &protos.GraphProto{
		Name:   "iter_test",
		Input:  []*protos.ValueInfoProto{makeValueInfo("x", protos.TensorProto_FLOAT, 2)},
		Output: []*protos.ValueInfoProto{makeValueInfo("y", protos.TensorProto_FLOAT, 2)},
		Initializer: []*protos.TensorProto{
			{Name: "outer_w", Dims: []int64{2}, DataType: int32(protos.TensorProto_FLOAT), FloatData: []float32{10, 20}},
		},
		Node: []*protos.NodeProto{
			makeConstTensorNode("trips", &protos.TensorProto{DataType: int32(protos.TensorProto_INT64), Int64Data: []int64{1}}),
			{
				OpType: "Loop",
				Name:   "L0",
				Input:  []string{"trips", "", "x"},
				Output: []string{"y"},
				Attribute: []*protos.AttributeProto{
					{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
				},
			},
		},
	})

	var inits []onnx.TensorInfo
	for info := range m.IterInitializers() {
		inits = append(inits, info)
	}
	require.Len(t, inits, 2)
	assert.Equal(t, "outer_w", inits[0].Name)
	assert.Empty(t, inits[0].GraphPath)
	assert.False(t, inits[0].IsConstant)
	assert.True(t, slices.Contains(inits[0].ConsumerOps, "Add"), "expected outer-scope Add consumer inside Loop, got %v", inits[0].ConsumerOps)
	v0, err := inits[0].Value()
	require.NoError(t, err)
	assert.Equal(t, []float32{10, 20}, tensors.MustCopyFlatData[float32](v0))

	assert.Equal(t, "sub_init", inits[1].Name)
	assert.Equal(t, []string{"L0", "body"}, inits[1].GraphPath)
	assert.Equal(t, []string{"Add"}, inits[1].ConsumerOps)

	var consts []onnx.TensorInfo
	for info := range m.IterConstants() {
		consts = append(consts, info)
	}
	require.Len(t, consts, 2)
	assert.Equal(t, "trips", consts[0].Name)
	assert.Empty(t, consts[0].GraphPath)
	assert.True(t, consts[0].IsConstant)
	assert.Equal(t, dtypes.Int64, consts[0].Shape.DType)

	assert.Equal(t, "sub_const", consts[1].Name)
	assert.Equal(t, []string{"L0", "body"}, consts[1].GraphPath)
	assert.True(t, consts[1].IsConstant)
	vc1, err := consts[1].Value()
	require.NoError(t, err)
	assert.Equal(t, []float32{3, 4}, tensors.MustCopyFlatData[float32](vc1))

	// Check PrintVariables reports Constant nodes and [Constant] tag when promoted.
	m.WithConstantsAsVariables(onnx.FilterLikeWeights)
	var out bytes.Buffer
	require.NoError(t, m.PrintVariables(&out))
	printed := out.String()
	assert.Contains(t, printed, "[Constant]")
	assert.Contains(t, printed, "L0/body/sub_const")
	assert.Contains(t, printed, "WithConstantsAsVariables")
}
