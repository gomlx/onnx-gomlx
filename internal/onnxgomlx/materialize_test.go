// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxgomlx_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	_ "github.com/gomlx/onnx-gomlx/internal/onnxgomlx/all"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
)

func makeSymbolicValueInfo(name string, elemType protos.TensorProto_DataType, dimParams ...string) *protos.ValueInfoProto {
	dims := make([]*protos.TensorShapeProto_Dimension, len(dimParams))
	for i, p := range dimParams {
		dims[i] = &protos.TensorShapeProto_Dimension{
			Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: p},
		}
	}
	return &protos.ValueInfoProto{
		Name: name,
		Type: &protos.TypeProto{
			Value: &protos.TypeProto_TensorType{
				TensorType: &protos.TypeProto_Tensor{
					ElemType: int32(elemType),
					Shape:    &protos.TensorShapeProto{Dim: dims},
				},
			},
		},
	}
}

func makeInt64ConstNode(outputName string, dims []int64, values []int64) *protos.NodeProto {
	return &protos.NodeProto{
		OpType: "Constant",
		Output: []string{outputName},
		Attribute: []*protos.AttributeProto{
			{
				Name: "value",
				Type: protos.AttributeProto_TENSOR,
				T: &protos.TensorProto{
					Dims:      dims,
					DataType:  int32(protos.TensorProto_INT64),
					Int64Data: values,
				},
			},
		},
	}
}

func parseTestGraphProto(t *testing.T, graphProto *protos.GraphProto) *onnxgomlx.Model {
	t.Helper()
	modelProto := &protos.ModelProto{
		IrVersion:   9,
		OpsetImport: []*protos.OperatorSetIdProto{{Version: 19}},
		Graph:       graphProto,
	}
	raw, err := proto.Marshal(modelProto)
	require.NoError(t, err)
	m, err := onnxgomlx.Parse(raw)
	require.NoError(t, err)
	return m
}

// TestMaterializeFromConcreteGraphInputs verifies that Shape and Size expressions on ONNX inputs
// declared with symbolic dimensions ("batch", "seq") materialize as static constants when CallGraph
// is invoked with concrete GoMLX input shapes, while preserving runtime dynamic fallbacks when
// CallGraph is invoked with genuinely dynamic GoMLX inputs.
func TestMaterializeFromConcreteGraphInputs(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	// 1. Tile requires static materialization of 'repeats' (panics otherwise).
	tileModel := parseTestGraphProto(t, &protos.GraphProto{
		Name:   "symbolic_tile",
		Input:  []*protos.ValueInfoProto{makeSymbolicValueInfo("x", protos.TensorProto_FLOAT, "batch", "seq")},
		Output: []*protos.ValueInfoProto{makeSymbolicValueInfo("tiled", protos.TensorProto_FLOAT, "batch", "tiled_seq")},
		Node: []*protos.NodeProto{
			{OpType: "Shape", Input: []string{"x"}, Output: []string{"x_shape"}},
			makeInt64ConstNode("zero_idx", []int64{1}, []int64{0}),
			makeInt64ConstNode("one_vec", []int64{1}, []int64{1}),
			{OpType: "Gather", Input: []string{"x_shape", "zero_idx"}, Output: []string{"batch_1d"}},
			{
				OpType: "Concat", Input: []string{"one_vec", "batch_1d"}, Output: []string{"repeats"},
				Attribute: []*protos.AttributeProto{{Name: "axis", Type: protos.AttributeProto_INT, I: 0}},
			},
			{OpType: "Tile", Input: []string{"x", "repeats"}, Output: []string{"tiled"}},
		},
	})
	defer func() { _ = tileModel.Close() }()

	// At Parse time (before CallGraph), Shape(x) depends on symbolic ONNX dimensions.
	require.False(t, tileModel.IsConstantExpression("repeats"))

	// With concrete [2, 3] input in CallGraph, repeats = [1, 2] materializes statically and Tile succeeds.
	tileExec := MustNewExec(backend, func(x *Node) *Node {
		outs := tileModel.CallGraph(nil, x.Graph(), map[string]*Node{"x": x})
		require.False(t, outs[0].Shape().IsDynamic(), "expected static output shape for concrete input")
		require.Equal(t, []int{2, 6}, outs[0].Shape().Dimensions)
		return outs[0]
	})
	defer tileExec.Finalize()

	gotTile := tileExec.MustExec1([][]float32{{1, 2, 3}, {4, 5, 6}})
	defer gotTile.FinalizeAll()
	require.Equal(t, [][]float32{{1, 2, 3, 1, 2, 3}, {4, 5, 6, 4, 5, 6}}, gotTile.Value())

	// 2. Reshape + Size -> ConstantOfShape: static when concrete, runtime dynamic when WithDynamicAxes is used.
	dynOrStaticModel := parseTestGraphProto(t, &protos.GraphProto{
		Name:  "symbolic_reshape_and_size",
		Input: []*protos.ValueInfoProto{makeSymbolicValueInfo("x", protos.TensorProto_FLOAT, "batch", "seq")},
		Output: []*protos.ValueInfoProto{
			makeSymbolicValueInfo("reshaped", protos.TensorProto_FLOAT, "batch", "seq"),
			makeSymbolicValueInfo("filled", protos.TensorProto_INT64, "total"),
		},
		Node: []*protos.NodeProto{
			{OpType: "Shape", Input: []string{"x"}, Output: []string{"x_shape"}},
			makeInt64ConstNode("ones_2", []int64{2}, []int64{1, 1}),
			{OpType: "Mul", Input: []string{"x_shape", "ones_2"}, Output: []string{"target_shape"}},
			{OpType: "Reshape", Input: []string{"x", "target_shape"}, Output: []string{"reshaped"}},
			{OpType: "Size", Input: []string{"x"}, Output: []string{"x_size"}},
			makeInt64ConstNode("shape_1", []int64{1}, []int64{1}),
			{OpType: "Reshape", Input: []string{"x_size", "shape_1"}, Output: []string{"size_1d"}},
			{
				OpType: "ConstantOfShape", Input: []string{"size_1d"}, Output: []string{"filled"},
				Attribute: []*protos.AttributeProto{{
					Name: "value",
					Type: protos.AttributeProto_TENSOR,
					T: &protos.TensorProto{
						Dims:      []int64{1},
						DataType:  int32(protos.TensorProto_INT64),
						Int64Data: []int64{7},
					},
				}},
			},
		},
	})
	defer func() { _ = dynOrStaticModel.Close() }()

	staticExec := MustNewExec(backend, func(x *Node) (*Node, *Node) {
		outs := dynOrStaticModel.CallGraph(nil, x.Graph(), map[string]*Node{"x": x})
		require.False(t, outs[0].Shape().IsDynamic())
		require.Equal(t, []int{2, 3}, outs[0].Shape().Dimensions)
		require.False(t, outs[1].Shape().IsDynamic())
		require.Equal(t, []int{6}, outs[1].Shape().Dimensions)
		return outs[0], outs[1]
	})
	defer staticExec.Finalize()

	staticOut := staticExec.MustExec([][]float32{{1, 2, 3}, {4, 5, 6}})
	require.Equal(t, [][]float32{{1, 2, 3}, {4, 5, 6}}, staticOut[0].Value())
	require.Equal(t, []int64{7, 7, 7, 7, 7, 7}, staticOut[1].Value())
	staticOut[0].FinalizeAll()
	staticOut[1].FinalizeAll()

	dynExec := MustNewExec(backend, func(x *Node) (*Node, *Node) {
		outs := dynOrStaticModel.CallGraph(nil, x.Graph(), map[string]*Node{"x": x})
		require.True(t, outs[0].Shape().IsDynamic())
		require.True(t, outs[1].Shape().IsDynamic())
		return outs[0], outs[1]
	}).WithDynamicAxes([]string{"batch", "seq"})
	defer dynExec.Finalize()

	dynOut1 := dynExec.MustExec([][]float32{{1, 2, 3}, {4, 5, 6}})
	require.Equal(t, [][]float32{{1, 2, 3}, {4, 5, 6}}, dynOut1[0].Value())
	require.Equal(t, []int64{7, 7, 7, 7, 7, 7}, dynOut1[1].Value())
	dynOut1[0].FinalizeAll()
	dynOut1[1].FinalizeAll()

	dynOut2 := dynExec.MustExec([][]float32{{10, 20, 30, 40}})
	require.Equal(t, [][]float32{{10, 20, 30, 40}}, dynOut2[0].Value())
	require.Equal(t, []int64{7, 7, 7, 7}, dynOut2[1].Value())
	dynOut2[0].FinalizeAll()
	dynOut2[1].FinalizeAll()
}

// TestNonZeroMaterializeFromConcreteGraphInput verifies that NonZero folds constant expressions
// derived from concrete CallGraph input shapes (including nested ConstantOfShape(Concat(Shape(x), ...))
// and tensors larger than MinConstValueSizeToKeep), while delegating to runtime NonZero when dynamic.
func TestNonZeroMaterializeFromConcreteGraphInput(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	// Graph: Shape(x) -> Concat([..., 2]) -> ConstantOfShape(value=1) -> NonZero
	// Also feeds ReduceMax(nz, axis=1) + 1 into Reshape(ones, ...) to verify materialization
	// walks through large Constant nodes (>= MinConstValueSizeToKeep=32, where ConstantValue() == nil).
	m := parseTestGraphProto(t, &protos.GraphProto{
		Name:  "nonzero_concrete_input",
		Input: []*protos.ValueInfoProto{makeSymbolicValueInfo("x", protos.TensorProto_FLOAT, "batch", "seq")},
		Output: []*protos.ValueInfoProto{
			makeSymbolicValueInfo("nz", protos.TensorProto_INT64, "rank", "nnz"),
			makeSymbolicValueInfo("ones_reshaped", protos.TensorProto_INT64, "b", "s", "c"),
		},
		Node: []*protos.NodeProto{
			{OpType: "Shape", Input: []string{"x"}, Output: []string{"x_shape"}},
			makeInt64ConstNode("two_vec", []int64{1}, []int64{2}),
			{
				OpType: "Concat", Input: []string{"x_shape", "two_vec"}, Output: []string{"mask_shape"},
				Attribute: []*protos.AttributeProto{{Name: "axis", Type: protos.AttributeProto_INT, I: 0}},
			},
			{
				OpType: "ConstantOfShape", Input: []string{"mask_shape"}, Output: []string{"ones"},
				Attribute: []*protos.AttributeProto{{
					Name: "value",
					Type: protos.AttributeProto_TENSOR,
					T: &protos.TensorProto{
						Dims:      []int64{1},
						DataType:  int32(protos.TensorProto_INT64),
						Int64Data: []int64{1},
					},
				}},
			},
			{OpType: "NonZero", Input: []string{"ones"}, Output: []string{"nz"}},
			makeInt64ConstNode("axis1", []int64{1}, []int64{1}),
			makeInt64ConstNode("one_scalar", []int64{1}, []int64{1}),
			{
				OpType: "ReduceMax", Input: []string{"nz", "axis1"}, Output: []string{"max_idx"},
				Attribute: []*protos.AttributeProto{{Name: "keepdims", Type: protos.AttributeProto_INT, I: 0}},
			},
			{OpType: "Add", Input: []string{"max_idx", "one_scalar"}, Output: []string{"recovered_shape"}},
			{OpType: "Reshape", Input: []string{"ones", "recovered_shape"}, Output: []string{"ones_reshaped"}},
		},
	})
	defer func() { _ = m.Close() }()

	// 1) Concrete [5, 4] input (>= MinConstValueSizeToKeep elements):
	//    nz folds to NodeTypeConstant [3, 40] (ConstantValue() == nil since 120 >= 32),
	//    and recovered_shape materializes to [5, 4, 2] by traversing through nz's ONNX subgraph.
	staticExec := MustNewExec(backend, func(x *Node) (*Node, *Node) {
		outs := m.CallGraph(nil, x.Graph(), map[string]*Node{"x": x})
		require.Equal(t, NodeTypeConstant, outs[0].Type(), "expected NonZero to fold to Constant for concrete input")
		require.Nil(t, outs[0].ConstantValue(), "120-element constant should exceed MinConstValueSizeToKeep")
		require.False(t, outs[0].Shape().IsDynamic())
		require.Equal(t, []int{3, 40}, outs[0].Shape().Dimensions)
		require.False(t, outs[1].Shape().IsDynamic())
		require.Equal(t, []int{5, 4, 2}, outs[1].Shape().Dimensions)
		return outs[0], outs[1]
	})
	defer staticExec.Finalize()

	in5x4 := make([][]float32, 5)
	for i := range in5x4 {
		in5x4[i] = []float32{1, 2, 3, 4}
	}
	gotStatic := staticExec.MustExec(in5x4)
	defer gotStatic[0].FinalizeAll()
	defer gotStatic[1].FinalizeAll()

	// 2) Dynamic input on the same Model: delegates to runtime NonZero and matches the folded output.
	dynExec := MustNewExec(backend, func(x *Node) (*Node, *Node) {
		outs := m.CallGraph(nil, x.Graph(), map[string]*Node{"x": x})
		require.True(t, outs[0].Shape().IsDynamic())
		require.True(t, outs[1].Shape().IsDynamic())
		return outs[0], outs[1]
	}).WithDynamicAxes([]string{"batch", "seq"})
	defer dynExec.Finalize()

	gotDyn := dynExec.MustExec(in5x4)
	defer gotDyn[0].FinalizeAll()
	defer gotDyn[1].FinalizeAll()
	require.Equal(t, gotStatic[0].Value(), gotDyn[0].Value())
	require.Equal(t, gotStatic[1].Value(), gotDyn[1].Value())
}

// TestNonConstantDependenciesNilAndLargeConstInput verifies nil-safety when convertedOutputs is nil
// or contains nil *Node entries (as used for zero-size constant inputs), and materialization of
// InputsAsConstants tensors with >= MinConstValueSizeToKeep elements.
func TestNonConstantDependenciesNilAndLargeConstInput(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	m := parseTestGraphProto(t, &protos.GraphProto{
		Name: "nil_and_large_const_input",
		Input: []*protos.ValueInfoProto{
			makeSymbolicValueInfo("x", protos.TensorProto_FLOAT, "batch", "seq"),
			makeSymbolicValueInfo("const_in", protos.TensorProto_INT64, "len"),
		},
		Output: []*protos.ValueInfoProto{makeSymbolicValueInfo("out", protos.TensorProto_FLOAT, "d")},
		Node: []*protos.NodeProto{
			{OpType: "Shape", Input: []string{"x"}, Output: []string{"x_shape"}},
			makeInt64ConstNode("axis0", []int64{1}, []int64{0}),
			{
				OpType: "ReduceSum", Input: []string{"const_in", "axis0"}, Output: []string{"target_shape"},
				Attribute: []*protos.AttributeProto{{Name: "keepdims", Type: protos.AttributeProto_INT, I: 1}},
			},
			{OpType: "Reshape", Input: []string{"x", "target_shape"}, Output: []string{"out"}},
		},
	})
	defer func() { _ = m.Close() }()

	// Nil convertedOutputs map and nil *Node map entry must both be safe and fall back to ONNX metadata.
	inputs1, _, _ := m.NonConstantDependencies("x_shape", nil)
	require.Equal(t, []string{"x"}, inputs1)
	inputs2, _, _ := m.NonConstantDependencies("x_shape", map[string]*Node{"x": nil})
	require.Equal(t, []string{"x"}, inputs2)

	// Configure const_in with 40 ones (>= MinConstValueSizeToKeep=32, so ConstantValue() == nil on its Const node).
	ones40 := make([]int64, 40)
	for i := range ones40 {
		ones40[i] = 1
	}
	m.WithInputsAsConstants(map[string]any{"const_in": ones40})

	exec := MustNewExec(backend, func(x *Node) *Node {
		outs := m.CallGraph(nil, x.Graph(), map[string]*Node{"x": x})
		require.False(t, outs[0].Shape().IsDynamic())
		require.Equal(t, []int{40}, outs[0].Shape().Dimensions)
		return outs[0]
	})
	defer exec.Finalize()

	in5x8 := make([][]float32, 5)
	for i := range in5x8 {
		in5x8[i] = make([]float32, 8)
		for j := range in5x8[i] {
			in5x8[i][j] = float32(i*8 + j)
		}
	}
	got := exec.MustExec1(in5x8)
	defer got.FinalizeAll()
	require.Equal(t, []int{40}, got.Shape().Dimensions)
}

// TestGatherShapeStaticAxisOnDynamicTensor verifies that Gather(Shape(x), const_idx) materializes
// as a constant whenever the gathered axes of x are static, even when other axes of x (such as
// batch and seq) are dynamic both in ONNX metadata and at CallGraph runtime (WithDynamicAxes).
func TestGatherShapeStaticAxisOnDynamicTensor(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	// Input x has shape [batch, seq, 12] (axes 0 and 1 symbolic, axis 2 static = 12).
	xInfo := &protos.ValueInfoProto{
		Name: "x",
		Type: &protos.TypeProto{
			Value: &protos.TypeProto_TensorType{
				TensorType: &protos.TypeProto_Tensor{
					ElemType: int32(protos.TensorProto_FLOAT),
					Shape: &protos.TensorShapeProto{
						Dim: []*protos.TensorShapeProto_Dimension{
							{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
							{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "seq"}},
							{Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: 12}},
						},
					},
				},
			},
		},
	}

	m := parseTestGraphProto(t, &protos.GraphProto{
		Name:  "gather_shape_static_axis",
		Input: []*protos.ValueInfoProto{xInfo},
		Output: []*protos.ValueInfoProto{
			makeSymbolicValueInfo("hidden_scalar", protos.TensorProto_INT64),
			makeSymbolicValueInfo("rope_idx", protos.TensorProto_INT64, "r"),
			makeSymbolicValueInfo("reshaped", protos.TensorProto_FLOAT, "batch", "seq", "heads", "head_dim"),
		},
		Node: []*protos.NodeProto{
			{OpType: "Shape", Input: []string{"x"}, Output: []string{"x_shape"}},
			makeInt64ConstNode("neg1_scalar", []int64{}, []int64{-1}),
			makeInt64ConstNode("zero_scalar", []int64{}, []int64{0}),
			makeInt64ConstNode("three_scalar", []int64{}, []int64{3}),
			makeInt64ConstNode("idx0_1d", []int64{1}, []int64{0}),
			makeInt64ConstNode("idx1_1d", []int64{1}, []int64{1}),
			makeInt64ConstNode("idx2_1d", []int64{1}, []int64{2}),
			makeInt64ConstNode("three_1d", []int64{1}, []int64{3}),

			// Scalar Gather(Shape(x), -1) -> 12 (static even when batch/seq are dynamic).
			{OpType: "Gather", Input: []string{"x_shape", "neg1_scalar"}, Output: []string{"hidden_scalar"}},
			// Range(0, Gather(Shape(x), -1), 3) -> static [0, 3, 6, 9].
			{OpType: "Range", Input: []string{"zero_scalar", "hidden_scalar", "three_scalar"}, Output: []string{"rope_idx"}},

			// Gather dynamic axes [0] and [1], plus derived static heads = Gather(Shape(x), [2]) / 3 = [4].
			{OpType: "Gather", Input: []string{"x_shape", "idx0_1d"}, Output: []string{"b_1d"}},
			{OpType: "Gather", Input: []string{"x_shape", "idx1_1d"}, Output: []string{"s_1d"}},
			{OpType: "Gather", Input: []string{"x_shape", "idx2_1d"}, Output: []string{"h_1d"}},
			{OpType: "Div", Input: []string{"h_1d", "three_1d"}, Output: []string{"heads_1d"}},
			{
				OpType: "Concat", Input: []string{"b_1d", "s_1d", "heads_1d", "three_1d"}, Output: []string{"target_shape"},
				Attribute: []*protos.AttributeProto{{Name: "axis", Type: protos.AttributeProto_INT, I: 0}},
			},
			{OpType: "Reshape", Input: []string{"x", "target_shape"}, Output: []string{"reshaped"}},
		},
	})
	defer func() { _ = m.Close() }()

	// Parse-time checks: static axis 2 (-1) is constant; dynamic axes 0 and 1 are NOT constant.
	require.True(t, m.IsConstantExpression("hidden_scalar"))
	require.True(t, m.IsConstantExpression("heads_1d"))
	require.False(t, m.IsConstantExpression("b_1d"))
	require.False(t, m.IsConstantExpression("s_1d"))

	// Execute with genuinely dynamic batch and seq (WithDynamicAxes):
	//   - hidden_scalar must fold directly to a GoMLX Constant node (12),
	//   - rope_idx must have static shape [4],
	//   - reshaped must preserve static head/head_dim axes [-1, -1, 4, 3].
	dynExec := MustNewExec(backend, func(x *Node) (*Node, *Node, *Node) {
		outs := m.CallGraph(nil, x.Graph(), map[string]*Node{"x": x})
		require.Equal(t, NodeTypeConstant, outs[0].Type())
		require.False(t, outs[1].Shape().IsDynamic())
		require.Equal(t, []int{4}, outs[1].Shape().Dimensions)
		require.Equal(t, []int{-1, -1, 4, 3}, outs[2].Shape().Dimensions)
		return outs[0], outs[1], outs[2]
	}).WithDynamicAxes([]string{"batch", "seq", ""})
	defer dynExec.Finalize()

	makeInput := func(b, s int) [][][]float32 {
		out := make([][][]float32, b)
		val := float32(1)
		for i := range b {
			out[i] = make([][]float32, s)
			for j := range s {
				out[i][j] = make([]float32, 12)
				for k := range 12 {
					out[i][j][k] = val
					val++
				}
			}
		}
		return out
	}

	res1 := dynExec.MustExec(makeInput(2, 3))
	require.Equal(t, int64(12), res1[0].Value())
	require.Equal(t, []int64{0, 3, 6, 9}, res1[1].Value())
	require.Equal(t, []int{2, 3, 4, 3}, res1[2].Shape().Dimensions)
	for _, r := range res1 {
		r.FinalizeAll()
	}

	// Second call with different batch and seq runs on the same compiled dynamic graph.
	res2 := dynExec.MustExec(makeInput(1, 5))
	require.Equal(t, int64(12), res2[0].Value())
	require.Equal(t, []int64{0, 3, 6, 9}, res2[1].Value())
	require.Equal(t, []int{1, 5, 4, 3}, res2[2].Shape().Dimensions)
	for _, r := range res2 {
		r.FinalizeAll()
	}
}

func makeScalarInitializerProto(name string, dtype protos.TensorProto_DataType, value float64) *protos.TensorProto {
	tp := &protos.TensorProto{Name: name, Dims: []int64{1}, DataType: int32(dtype)}
	switch dtype {
	case protos.TensorProto_FLOAT:
		raw := make([]byte, 4)
		binary.LittleEndian.PutUint32(raw, math.Float32bits(float32(value)))
		tp.RawData = raw
	case protos.TensorProto_DOUBLE:
		raw := make([]byte, 8)
		binary.LittleEndian.PutUint64(raw, math.Float64bits(value))
		tp.RawData = raw
	case protos.TensorProto_BOOL:
		v := int32(0)
		if value != 0 {
			v = 1
		}
		tp.Int32Data = []int32{v}
	default:
		panic("unsupported scalar initializer type")
	}
	return tp
}

// makeScaledTileGraph builds Shape(x)[1] -> cast to scaleDType -> multiply by
// scalar initializer -> cast to int64 -> Tile repeats.
func makeScaledTileGraph(scaleInit *protos.TensorProto, scaleDType protos.TensorProto_DataType) *protos.GraphProto {
	return &protos.GraphProto{
		Name:        "scaled_tile",
		Input:       []*protos.ValueInfoProto{makeSymbolicValueInfo("x", protos.TensorProto_FLOAT, "batch", "seq")},
		Output:      []*protos.ValueInfoProto{makeSymbolicValueInfo("tiled", protos.TensorProto_FLOAT, "batch", "tiled_seq")},
		Initializer: []*protos.TensorProto{scaleInit},
		Node: []*protos.NodeProto{
			{OpType: "Shape", Input: []string{"x"}, Output: []string{"x_shape"}},
			makeInt64ConstNode("idx1", []int64{1}, []int64{1}),
			{OpType: "Gather", Input: []string{"x_shape", "idx1"}, Output: []string{"seq_dim"}},
			{
				OpType: "Cast", Input: []string{"seq_dim"}, Output: []string{"seq_f"},
				Attribute: []*protos.AttributeProto{{Name: "to", Type: protos.AttributeProto_INT, I: int64(scaleDType)}},
			},
			{OpType: "Mul", Input: []string{"seq_f", scaleInit.Name}, Output: []string{"scaled_f"}},
			{
				OpType: "Cast", Input: []string{"scaled_f"}, Output: []string{"scaled_i"},
				Attribute: []*protos.AttributeProto{{Name: "to", Type: protos.AttributeProto_INT, I: int64(protos.TensorProto_INT64)}},
			},
			makeInt64ConstNode("one_vec", []int64{1}, []int64{1}),
			{
				OpType: "Concat", Input: []string{"one_vec", "scaled_i"}, Output: []string{"repeats"},
				Attribute: []*protos.AttributeProto{{Name: "axis", Type: protos.AttributeProto_INT, I: 0}},
			},
			{OpType: "Tile", Input: []string{"x", "repeats"}, Output: []string{"tiled"}},
		},
	}
}

// makeBoolTileGraph builds Shape(x)[1] -> Where(bool scalar, seq_dim, seq_dim+1)
// -> Tile repeats.
func makeBoolTileGraph(flag *protos.TensorProto) *protos.GraphProto {
	return &protos.GraphProto{
		Name:        "bool_tile",
		Input:       []*protos.ValueInfoProto{makeSymbolicValueInfo("x", protos.TensorProto_FLOAT, "batch", "seq")},
		Output:      []*protos.ValueInfoProto{makeSymbolicValueInfo("tiled", protos.TensorProto_FLOAT, "batch", "tiled_seq")},
		Initializer: []*protos.TensorProto{flag},
		Node: []*protos.NodeProto{
			{OpType: "Shape", Input: []string{"x"}, Output: []string{"x_shape"}},
			makeInt64ConstNode("idx1", []int64{1}, []int64{1}),
			{OpType: "Gather", Input: []string{"x_shape", "idx1"}, Output: []string{"seq_dim"}},
			makeInt64ConstNode("one_vec", []int64{1}, []int64{1}),
			{OpType: "Add", Input: []string{"seq_dim", "one_vec"}, Output: []string{"seq_plus1"}},
			{OpType: "Where", Input: []string{flag.Name, "seq_dim", "seq_plus1"}, Output: []string{"chosen"}},
			{
				OpType: "Concat", Input: []string{"one_vec", "chosen"}, Output: []string{"repeats"},
				Attribute: []*protos.AttributeProto{{Name: "axis", Type: protos.AttributeProto_INT, I: 0}},
			},
			{OpType: "Tile", Input: []string{"x", "repeats"}, Output: []string{"tiled"}},
		},
	}
}

// TestMaterializeShapeWithScalarInitializers verifies that scalar float/bool variables
// under generated names (as used by Paddle-exported shape arithmetic) can be materialized
// when they are not graph inputs.
func TestMaterializeShapeWithScalarInitializers(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	runTileCase := func(t *testing.T, m *onnxgomlx.Model, in [][]float32, wantDims []int, want [][]float32) {
		t.Helper()
		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, x *Node) *Node {
			outs := m.CallGraph(scope, x.Graph(), map[string]*Node{"x": x})
			require.False(t, outs[0].Shape().IsDynamic())
			require.Equal(t, wantDims, outs[0].Shape().Dimensions)
			return outs[0]
		})
		defer exec.Finalize()

		got := exec.MustExec1(in)
		defer got.FinalizeAll()
		require.Equal(t, want, got.Value())
	}

	for _, tc := range []struct {
		name  string
		dtype protos.TensorProto_DataType
	}{
		{"float32", protos.TensorProto_FLOAT},
		{"float64", protos.TensorProto_DOUBLE},
	} {
		t.Run(tc.name, func(t *testing.T) {
			scaleInit := makeScalarInitializerProto("auto.cast.123", tc.dtype, 2)
			m := parseTestGraphProto(t, makeScaledTileGraph(scaleInit, tc.dtype))
			defer func() { _ = m.Close() }()

			runTileCase(t, m,
				[][]float32{{1, 2, 3}, {4, 5, 6}},
				[]int{2, 18},
				[][]float32{
					{1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3},
					{4, 5, 6, 4, 5, 6, 4, 5, 6, 4, 5, 6, 4, 5, 6, 4, 5, 6},
				})
		})
	}

	t.Run("fractional_float_scalar", func(t *testing.T) {
		scaleInit := makeScalarInitializerProto("auto.cast.123", protos.TensorProto_FLOAT, 0.5)
		m := parseTestGraphProto(t, makeScaledTileGraph(scaleInit, protos.TensorProto_FLOAT))
		defer func() { _ = m.Close() }()

		runTileCase(t, m,
			[][]float32{{1, 2, 3, 4}, {5, 6, 7, 8}},
			[]int{2, 8},
			[][]float32{
				{1, 2, 3, 4, 1, 2, 3, 4},
				{5, 6, 7, 8, 5, 6, 7, 8},
			})
	})

	t.Run("rank0_scalar", func(t *testing.T) {
		scaleInit := makeScalarInitializerProto("auto.cast.123", protos.TensorProto_FLOAT, 2)
		scaleInit.Dims = nil
		m := parseTestGraphProto(t, makeScaledTileGraph(scaleInit, protos.TensorProto_FLOAT))
		defer func() { _ = m.Close() }()

		runTileCase(t, m,
			[][]float32{{1, 2, 3}, {4, 5, 6}},
			[]int{2, 18},
			[][]float32{
				{1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3},
				{4, 5, 6, 4, 5, 6, 4, 5, 6, 4, 5, 6, 4, 5, 6, 4, 5, 6},
			})
	})

	t.Run("bool", func(t *testing.T) {
		flag := makeScalarInitializerProto("Less.1", protos.TensorProto_BOOL, 1)
		m := parseTestGraphProto(t, makeBoolTileGraph(flag))
		defer func() { _ = m.Close() }()

		runTileCase(t, m,
			[][]float32{{1, 2, 3}, {4, 5, 6}},
			[]int{2, 9},
			[][]float32{
				{1, 2, 3, 1, 2, 3, 1, 2, 3},
				{4, 5, 6, 4, 5, 6, 4, 5, 6},
			})
	})

	t.Run("graph_input_not_constant", func(t *testing.T) {
		scaleInit := makeScalarInitializerProto("auto.cast.123", protos.TensorProto_FLOAT, 2)
		g := makeScaledTileGraph(scaleInit, protos.TensorProto_FLOAT)
		g.Input = append(g.Input, makeSymbolicValueInfo("auto.cast.123", protos.TensorProto_FLOAT, "one"))
		m := parseTestGraphProto(t, g)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, x, scale *Node) *Node {
			outs := m.CallGraph(scope, x.Graph(), map[string]*Node{"x": x, "auto.cast.123": scale})
			return outs[0]
		})
		defer exec.Finalize()

		err := exceptions.TryCatch[error](func() {
			_ = exec.MustExec1([][]float32{{1, 2, 3}, {4, 5, 6}}, []float32{2})
		})
		require.ErrorContains(t, err, "non-constant")
	})

	t.Run("bool_graph_input_not_constant", func(t *testing.T) {
		flag := makeScalarInitializerProto("Less.1", protos.TensorProto_BOOL, 1)
		g := makeBoolTileGraph(flag)
		g.Input = append(g.Input, makeSymbolicValueInfo("Less.1", protos.TensorProto_BOOL, "one"))
		m := parseTestGraphProto(t, g)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, x, flag *Node) *Node {
			outs := m.CallGraph(scope, x.Graph(), map[string]*Node{"x": x, "Less.1": flag})
			return outs[0]
		})
		defer exec.Finalize()

		err := exceptions.TryCatch[error](func() {
			_ = exec.MustExec1([][]float32{{1, 2, 3}, {4, 5, 6}}, []bool{true})
		})
		require.ErrorContains(t, err, "non-constant")
	})

	t.Run("non_scalar_not_constant", func(t *testing.T) {
		scaleInit := makeScalarInitializerProto("auto.cast.123", protos.TensorProto_FLOAT, 2)
		scaleInit.Dims = []int64{2}
		scaleInit.RawData = append(scaleInit.RawData, scaleInit.RawData...)
		m := parseTestGraphProto(t, makeScaledTileGraph(scaleInit, protos.TensorProto_FLOAT))
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, x *Node) *Node {
			outs := m.CallGraph(scope, x.Graph(), map[string]*Node{"x": x})
			return outs[0]
		})
		defer exec.Finalize()

		err := exceptions.TryCatch[error](func() {
			_ = exec.MustExec1([][]float32{{1, 2, 3}, {4, 5, 6}})
		})
		require.ErrorContains(t, err, "non-constant")
	})
}

// TestSliceShapeStaticAxisOnDynamicTensor verifies that Slice(Shape(x), starts, ends, axes)
// selecting only static axis(es) of a partially dynamic tensor materializes as a constant
// (e.g. Paddle SLANet's Slice(Shape(Slice(x)), 0, 1, 0) -> Concat -> Tile).
func TestSliceShapeStaticAxisOnDynamicTensor(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	gProto := &protos.GraphProto{
		Name:   "slice_shape_static_axis",
		Input:  []*protos.ValueInfoProto{makeSymbolicValueInfo("x", protos.TensorProto_FLOAT, "batch", "seq")},
		Output: []*protos.ValueInfoProto{makeSymbolicValueInfo("tiled", protos.TensorProto_FLOAT, "batch", "tiled_seq")},
		Node: []*protos.NodeProto{
			{OpType: "Shape", Input: []string{"x"}, Output: []string{"x_shape"}},
			makeInt64ConstNode("s0", []int64{1}, []int64{0}),
			makeInt64ConstNode("e1", []int64{1}, []int64{1}),
			makeInt64ConstNode("a0", []int64{1}, []int64{0}),
			makeInt64ConstNode("one", []int64{1}, []int64{1}),
			// Slice axis 0 of Shape(x): static [2] when x has shape [2, seq=?].
			{OpType: "Slice", Input: []string{"x_shape", "s0", "e1", "a0"}, Output: []string{"dim0"}},
			{
				OpType: "Concat", Input: []string{"dim0", "one"}, Output: []string{"repeats"},
				Attribute: []*protos.AttributeProto{{Name: "axis", Type: protos.AttributeProto_INT, I: 0}},
			},
			{OpType: "Tile", Input: []string{"x", "repeats"}, Output: []string{"tiled"}},
		},
	}
	m := parseTestGraphProto(t, gProto)
	defer func() { _ = m.Close() }()

	store := model.NewStore()
	exec := model.MustNewExec(backend, store, func(scope *model.Scope, x *Node) *Node {
		outs := m.CallGraph(scope, x.Graph(), map[string]*Node{"x": x})
		return outs[0]
	}).WithDynamicAxes([]string{"", "seq"})
	defer exec.Finalize()

	got := exec.MustExec1([][]float32{{1, 2}, {3, 4}})
	defer got.FinalizeAll()
	require.Equal(t, [][]float32{
		{1, 2},
		{3, 4},
		{1, 2},
		{3, 4},
	}, got.Value())
}
