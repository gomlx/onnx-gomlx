// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/support/sets"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/require"
)

func TestSliceOptionalPlaceholders(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	tests := []struct {
		name                      string
		inputs                    []string
		starts, ends, axes, steps []int64
		want                      [][]float32
	}{
		{
			name: "omitted axes with steps", inputs: []string{"x", "starts", "ends", "", "steps"},
			starts: []int64{0, 1}, ends: []int64{2, 3}, steps: []int64{1, 1},
			want: [][]float32{{1, 2}, {4, 5}},
		},
		{
			name: "omitted steps", inputs: []string{"x", "starts", "ends", "axes", ""},
			starts: []int64{0}, ends: []int64{2}, axes: []int64{1},
			want: [][]float32{{0, 1}, {3, 4}},
		},
		{
			name: "both omitted", inputs: []string{"x", "starts", "ends", "", ""},
			starts: []int64{0, 1}, ends: []int64{2, 3},
			want: [][]float32{{1, 2}, {4, 5}},
		},
		{
			name: "negative steps without axes", inputs: []string{"x", "starts", "ends", "", "steps"},
			starts: []int64{1, 2}, ends: []int64{-3, -4}, steps: []int64{-1, -1},
			want: [][]float32{{5, 4, 3}, {2, 1, 0}},
		},
		{
			name: "trailing inputs absent control", inputs: []string{"x", "starts", "ends"},
			starts: []int64{0, 1}, ends: []int64{2, 3},
			want: [][]float32{{1, 2}, {4, 5}},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			exec := MustNewExec(backend, func(x *Node) *Node {
				g := x.Graph()
				converted := map[string]*Node{"x": x, "starts": Const(g, test.starts), "ends": Const(g, test.ends)}
				if test.axes != nil {
					converted["axes"] = Const(g, test.axes)
				}
				if test.steps != nil {
					converted["steps"] = Const(g, test.steps)
				}
				inputs := make([]*Node, len(test.inputs))
				for i, name := range test.inputs {
					inputs[i] = converted[name]
				}
				m := &onnxgomlx.Model{InputsNameSet: sets.Make[string]()}
				m.InputsNameSet.Insert("x")
				node := &protos.NodeProto{Input: test.inputs}
				return convertSlice(&onnxgomlx.OpContext{
					Model:            m,
					ConvertedOutputs: converted,
					Node:             node,
					Inputs:           inputs,
				})
			})
			defer exec.Finalize()
			got := exec.MustExec1([][]float32{{0, 1, 2}, {3, 4, 5}})
			defer got.FinalizeAll()
			require.Equal(t, test.want, got.Value())
		})
	}
}

func TestSliceLegacyAttributes(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	tests := []struct {
		name  string
		attrs []*protos.AttributeProto
		want  [][]float32
	}{
		{
			name: "explicit axes",
			attrs: []*protos.AttributeProto{
				intsAttr("starts", 0, 1), intsAttr("ends", 2, 3), intsAttr("axes", 0, 1),
			},
			want: [][]float32{{1, 2}, {4, 5}},
		},
		{
			name: "omitted axes default to leading axes",
			attrs: []*protos.AttributeProto{
				intsAttr("starts", 0, 1), intsAttr("ends", 2, 3),
			},
			want: [][]float32{{1, 2}, {4, 5}},
		},
		{
			name: "negative indices and clamping",
			attrs: []*protos.AttributeProto{
				intsAttr("starts", -1, -2), intsAttr("ends", 100, -1), intsAttr("axes", 0, 1),
			},
			want: [][]float32{{4}},
		},
		{
			name: "negative axis",
			attrs: []*protos.AttributeProto{
				intsAttr("starts", 1), intsAttr("ends", 3), intsAttr("axes", -1),
			},
			want: [][]float32{{1, 2}, {4, 5}},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			exec := MustNewExec(backend, func(x *Node) *Node {
				node := &protos.NodeProto{OpType: "Slice", Input: []string{"x"}, Output: []string{"y"}, Attribute: test.attrs}
				m := &onnxgomlx.Model{
					Proto:         protos.ModelProto{OpsetImport: []*protos.OperatorSetIdProto{{Version: 9}}},
					InputsNameSet: sets.Make[string](),
				}
				m.InputsNameSet.Insert("x")
				return convertSlice(&onnxgomlx.OpContext{
					Model:            m,
					ConvertedOutputs: map[string]*Node{"x": x},
					Node:             node,
					Inputs:           []*Node{x},
				})
			})
			defer exec.Finalize()
			got := exec.MustExec1([][]float32{{0, 1, 2}, {3, 4, 5}})
			defer got.FinalizeAll()
			require.Equal(t, test.want, got.Value())
		})
	}
}

func TestSliceLegacyAttributesDynamicDim(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	exec := MustNewExec(backend, func(x *Node) *Node {
		node := &protos.NodeProto{OpType: "Slice", Input: []string{"x"}, Output: []string{"y"}, Attribute: []*protos.AttributeProto{
			intsAttr("starts", 1), intsAttr("ends", 3), intsAttr("axes", 0),
		}}
		m := &onnxgomlx.Model{
			Proto:         protos.ModelProto{OpsetImport: []*protos.OperatorSetIdProto{{Version: 9}}},
			InputsNameSet: sets.Make[string](),
		}
		m.InputsNameSet.Insert("x")
		return convertSlice(&onnxgomlx.OpContext{
			Model:            m,
			ConvertedOutputs: map[string]*Node{"x": x},
			Node:             node,
			Inputs:           []*Node{x},
		})
	}).WithDynamicAxes([]string{"rows", ""})
	defer exec.Finalize()
	got := exec.MustExec1([][]float32{{0, 1, 2}, {3, 4, 5}, {6, 7, 8}})
	defer got.FinalizeAll()
	require.Equal(t, [][]float32{{3, 4, 5}, {6, 7, 8}}, got.Value())
}

func TestSliceEmptyReverse(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	exec := MustNewExec(backend, func(x *Node) *Node {
		g := x.Graph()
		starts, ends, steps := Const(g, []int64{0, 0}), Const(g, []int64{0, 2}), Const(g, []int64{-1, -1})
		converted := map[string]*Node{"x": x, "starts": starts, "ends": ends, "steps": steps}
		m := &onnxgomlx.Model{InputsNameSet: sets.Make[string]()}
		m.InputsNameSet.Insert("x")
		node := &protos.NodeProto{Input: []string{"x", "starts", "ends", "", "steps"}}
		return convertSlice(&onnxgomlx.OpContext{
			Model:            m,
			ConvertedOutputs: converted,
			Node:             node,
			Inputs:           []*Node{x, starts, ends, nil, steps},
		})
	})
	defer exec.Finalize()
	data := tensors.FromFlatDataAndDimensions([]float32{}, 0, 3)
	defer data.FinalizeAll()
	got := exec.MustExec1(data)
	defer got.FinalizeAll()
	require.Equal(t, []int{0, 0}, got.Shape().Dimensions)
}
