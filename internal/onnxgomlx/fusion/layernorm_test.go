// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusion

import (
	"math"
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
)

func testLayerNormExplicitTrailingAxes(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	all := []float32{-1.4638501, -.8783101, -.2927700, .2927700, .8783101, 1.4638501}
	rows := []float32{-1.2247449, 0, 1.2247449, -1.2247449, 0, 1.2247449}
	tests := []struct {
		name  string
		shape []int
		data  []float32
		axis  int64
		want  []float32
	}{
		{name: "all axes", shape: []int{2, 3}, data: []float32{1, 2, 3, 4, 5, 6}, axis: 0, want: all},
		{name: "negative all axes", shape: []int{2, 3}, data: []float32{1, 2, 3, 4, 5, 6}, axis: -2, want: all},
		{name: "last axis control", shape: []int{2, 3}, data: []float32{1, 2, 3, 4, 5, 6}, axis: -1, want: rows},
		{name: "two trailing axes", shape: []int{1, 2, 3}, data: []float32{1, 2, 3, 4, 5, 6}, axis: 1, want: all},
		{name: "negative two trailing axes", shape: []int{1, 2, 3}, data: []float32{1, 2, 3, 4, 5, 6}, axis: -2, want: all},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			exec := MustNewExec(backend, func(x *Node) *Node {
				node := &protos.NodeProto{OpType: "LayerNormalization", Input: []string{"x", "scale"}, Output: []string{"result"}, Attribute: []*protos.AttributeProto{
					{Name: "axis", Type: protos.AttributeProto_INT, I: test.axis},
					{Name: "epsilon", Type: protos.AttributeProto_FLOAT, F: 0},
				}}
				axis := MustAdjustAxis(int(test.axis), x)
				values := make([]float32, len(test.data))
				for i := range values {
					values[i] = 1
				}
				// Scale has the dimensions being normalized, as required by ONNX.
				scaleSize := 1
				for _, dim := range test.shape[axis:] {
					scaleSize *= dim
				}
				scale := tensors.FromFlatDataAndDimensions(values[:scaleSize], test.shape[axis:]...)
				defer scale.FinalizeAll()
				converted := map[string]*Node{"x": x, "scale": ConstTensor(x.Graph(), scale)}
				candidate := matchExplicitLayerNorm(node)
				require.NotNil(t, candidate)
				candidate.Emit(nil, x.Graph(), converted)
				return converted["result"]
			})
			defer exec.Finalize()
			data := tensors.FromFlatDataAndDimensions(test.data, test.shape...)
			defer data.FinalizeAll()
			got := exec.MustExec1(data)
			defer got.FinalizeAll()
			require.InDeltaSlice(t, test.want, tensors.MustCopyFlatData[float32](got), 1e-5)
		})
	}
}

func testLayerNormDecomposed(t *testing.T) {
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

func TestLayerNorm(t *testing.T) {
	t.Run("ExplicitTrailingAxes", testLayerNormExplicitTrailingAxes)
	t.Run("Decomposed", testLayerNormDecomposed)
}
