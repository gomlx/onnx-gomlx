// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/support/sets"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/require"
)

func TestResizeCoordinateSemantics(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	tests := []struct {
		name, mode, coordinate, nearest string
		data, want                      []float32
		size                            int64
		scales                          []float32
	}{
		{name: "nearest floor", mode: "nearest", coordinate: "half_pixel", nearest: "floor", data: []float32{0, 10, 20}, size: 5, want: []float32{0, 0, 10, 10, 20}},
		{name: "nearest ceil", mode: "nearest", coordinate: "half_pixel", nearest: "ceil", data: []float32{0, 10, 20}, size: 5, want: []float32{0, 10, 10, 20, 20}},
		{name: "tie prefer floor", mode: "nearest", coordinate: "half_pixel", nearest: "round_prefer_floor", data: []float32{0, 10}, size: 3, want: []float32{0, 0, 10}},
		{name: "tie prefer ceil", mode: "nearest", coordinate: "half_pixel", nearest: "round_prefer_ceil", data: []float32{0, 10}, size: 3, want: []float32{0, 10, 10}},
		{name: "align corners ceil", mode: "nearest", coordinate: "align_corners", nearest: "ceil", data: []float32{0, 10, 20}, size: 5, want: []float32{0, 10, 10, 20, 20}},
		{name: "asymmetric floor", mode: "nearest", coordinate: "asymmetric", nearest: "floor", data: []float32{0, 10, 20}, size: 5, want: []float32{0, 0, 10, 10, 20}},
		{name: "pytorch singleton linear", mode: "linear", coordinate: "pytorch_half_pixel", data: []float32{0, 10, 20, 30}, size: 1, want: []float32{0}},
		{name: "pytorch singleton nearest", mode: "nearest", coordinate: "pytorch_half_pixel", nearest: "floor", data: []float32{0, 10, 20, 30}, size: 1, want: []float32{0}},
		{name: "half pixel singleton", mode: "linear", coordinate: "half_pixel", data: []float32{0, 10, 20, 30}, size: 1, want: []float32{15}},
		{name: "fractional scale", mode: "linear", coordinate: "half_pixel", data: []float32{0, 10, 20}, scales: []float32{1.7}, want: []float32{0, 3.823529, 9.705882, 15.588235, 20}},
		{name: "scale preserves output size", mode: "linear", coordinate: "half_pixel", data: []float32{0, 10, 20}, scales: []float32{1.1}, want: []float32{0, 8.636364, 17.727272}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			exec := MustNewExec(backend, func(x *Node) *Node {
				g := x.Graph()
				node := &protos.NodeProto{OpType: "Resize", Input: []string{"x", "", "", "sizes"}, Output: []string{"result"}, Attribute: []*protos.AttributeProto{
					{Name: "mode", Type: protos.AttributeProto_STRING, S: []byte(test.mode)},
					{Name: "coordinate_transformation_mode", Type: protos.AttributeProto_STRING, S: []byte(test.coordinate)},
					{Name: "nearest_mode", Type: protos.AttributeProto_STRING, S: []byte(test.nearest)},
				}}
				converted := map[string]*Node{"sizes": Const(g, []int64{test.size})}
				if test.scales != nil {
					node.Input = []string{"x", "", "scales"}
					converted = map[string]*Node{"scales": Const(g, test.scales)}
				}
				m := &onnxgomlx.Model{VariableNameToValue: make(map[string]*protos.TensorProto), NodeOutputToNode: make(map[string]*protos.NodeProto)}
				return convertResize(&onnxgomlx.OpContext{
					Model:            m,
					ConvertedOutputs: converted,
					Node:             node,
					Inputs:           []*Node{x},
				})
			})
			defer exec.Finalize()
			got := exec.MustExec1(test.data)
			defer got.FinalizeAll()
			require.InDeltaSlice(t, test.want, got.Value(), 1e-4)
		})
	}
}

func TestResizeFloatInitializer(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	for _, name := range []string{"scales", "exported_scale_0"} {
		t.Run(name, func(t *testing.T) {
			exec := MustNewExec(backend, func(x *Node) *Node {
				m := &onnxgomlx.Model{Backend: backend, VariableNameToValue: map[string]*protos.TensorProto{
					name: {Name: name, DataType: int32(protos.TensorProto_FLOAT), Dims: []int64{1}, FloatData: []float32{2}},
				}, NodeOutputToNode: make(map[string]*protos.NodeProto)}
				node := &protos.NodeProto{OpType: "Resize", Input: []string{"x", "", name}, Output: []string{"result"}, Attribute: []*protos.AttributeProto{
					{Name: "mode", Type: protos.AttributeProto_STRING, S: []byte("linear")},
				}}
				// The normal importer represents initializers as runtime variable nodes.
				converted := map[string]*Node{name: SliceAxis(x, 0, AxisRange(0, 1))}
				m.InputsNameSet = sets.Make[string]()
				m.InputsNameSet.Insert(name)
				err := exceptions.TryCatch[error](func() {
					convertResize(&onnxgomlx.OpContext{
						Model:            m,
						ConvertedOutputs: converted,
						Node:             node,
						Inputs:           []*Node{x},
					})
				})
				require.ErrorContains(t, err, "non-constant")
				m.InputsNameSet = nil
				return convertResize(&onnxgomlx.OpContext{
					Model:            m,
					ConvertedOutputs: converted,
					Node:             node,
					Inputs:           []*Node{x},
				})
			})
			defer exec.Finalize()
			got := exec.MustExec1([]float32{0, 10, 20})
			defer got.FinalizeAll()
			require.InDeltaSlice(t, []float32{0, 2.5, 7.5, 12.5, 17.5, 20}, got.Value(), 1e-4)
		})
	}
}

func TestResizeDynamicBatchAxis(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	exec := MustNewExec(backend, func(x *Node) *Node {
		g := x.Graph()
		node := &protos.NodeProto{
			OpType: "Resize",
			Input:  []string{"x", "", "scales"},
			Output: []string{"result"},
			Attribute: []*protos.AttributeProto{
				{Name: "mode", Type: protos.AttributeProto_STRING, S: []byte("nearest")},
				{Name: "coordinate_transformation_mode", Type: protos.AttributeProto_STRING, S: []byte("asymmetric")},
				{Name: "nearest_mode", Type: protos.AttributeProto_STRING, S: []byte("floor")},
			},
		}
		m := &onnxgomlx.Model{
			VariableNameToValue: make(map[string]*protos.TensorProto),
			NodeOutputToNode:    make(map[string]*protos.NodeProto),
		}
		return convertResize(&onnxgomlx.OpContext{
			Model:            m,
			ConvertedOutputs: map[string]*Node{"scales": Const(g, []float32{1, 1, 2, 2})},
			Node:             node,
			Inputs:           []*Node{x},
		})
	}).WithDynamicAxes([]string{"batch", "", "", ""})
	defer exec.Finalize()

	got1 := exec.MustExec1([][][][]float32{{{{1, 2}, {3, 4}}}})
	defer got1.FinalizeAll()
	require.Equal(t, [][][][]float32{{{{1, 1, 2, 2}, {1, 1, 2, 2}, {3, 3, 4, 4}, {3, 3, 4, 4}}}}, got1.Value())

	got2 := exec.MustExec1([][][][]float32{{{{1, 2}, {3, 4}}}, {{{5, 6}, {7, 8}}}})
	defer got2.FinalizeAll()
	require.Equal(t, [][][][]float32{
		{{{1, 1, 2, 2}, {1, 1, 2, 2}, {3, 3, 4, 4}, {3, 3, 4, 4}}},
		{{{5, 5, 6, 6}, {5, 5, 6, 6}, {7, 7, 8, 8}, {7, 7, 8, 8}}},
	}, got2.Value())
}
