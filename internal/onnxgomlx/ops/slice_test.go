// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"math"
	"strings"
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/shapes"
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
		{
			name: "omitted axes with fewer starts than rank",
			attrs: []*protos.AttributeProto{
				intsAttr("starts", 1), intsAttr("ends", 2),
			},
			want: [][]float32{{3, 4, 5}},
		},
		{
			name: "open-ended ends at max int64",
			attrs: []*protos.AttributeProto{
				intsAttr("starts", 0, 0), intsAttr("ends", math.MaxInt64, 2),
			},
			want: [][]float32{{0, 1}, {3, 4}},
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
	tests := []struct {
		name          string
		attrs         []*protos.AttributeProto
		input         [][]float32
		want          [][]float32
		wantDims      []int
		wantAxisNames []string // "#" matches a runtime-generated name (prefix "#"); any other value matches exactly
	}{
		{
			name: "dynamic axis keeps static tail axes",
			attrs: []*protos.AttributeProto{
				intsAttr("starts", 1), intsAttr("ends", 3), intsAttr("axes", 0),
			},
			input:         [][]float32{{0, 1, 2}, {3, 4, 5}, {6, 7, 8}},
			want:          [][]float32{{3, 4, 5}, {6, 7, 8}},
			wantDims:      []int{-1, 3},
			wantAxisNames: []string{"#", ""},
		},
		{
			name: "static axis of a dynamic tensor stays static",
			attrs: []*protos.AttributeProto{
				intsAttr("starts", 1), intsAttr("ends", 3), intsAttr("axes", 1),
			},
			input:         [][]float32{{0, 1, 2}, {3, 4, 5}, {6, 7, 8}},
			want:          [][]float32{{1, 2}, {4, 5}, {7, 8}},
			wantDims:      []int{-1, 2},
			wantAxisNames: []string{"rows", ""},
		},
		{
			name: "mixed static and dynamic axes keep static dims",
			attrs: []*protos.AttributeProto{
				intsAttr("starts", 1, 2), intsAttr("ends", 3, 5), intsAttr("axes", 0, 1),
			},
			input:         [][]float32{{0, 1, 2, 3, 4, 5}, {6, 7, 8, 9, 10, 11}, {12, 13, 14, 15, 16, 17}},
			want:          [][]float32{{8, 9, 10}, {14, 15, 16}},
			wantDims:      []int{-1, 3},
			wantAxisNames: []string{"#", ""},
		},
		{
			name: "empty static slice keeps sliced dynamic axis size",
			attrs: []*protos.AttributeProto{
				intsAttr("starts", 1, 4), intsAttr("ends", 3, 2), intsAttr("axes", 0, 1),
			},
			input: [][]float32{
				{0, 1, 2, 3, 4, 5}, {6, 7, 8, 9, 10, 11}, {12, 13, 14, 15, 16, 17},
				{18, 19, 20, 21, 22, 23}, {24, 25, 26, 27, 28, 29},
			},
			want:          [][]float32{{}, {}},
			wantDims:      []int{-1, 0},
			wantAxisNames: []string{"#", ""},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var gotShape shapes.Shape
			exec := MustNewExec(backend, func(x *Node) *Node {
				node := &protos.NodeProto{OpType: "Slice", Input: []string{"x"}, Output: []string{"y"}, Attribute: test.attrs}
				m := &onnxgomlx.Model{
					Proto:         protos.ModelProto{OpsetImport: []*protos.OperatorSetIdProto{{Version: 9}}},
					InputsNameSet: sets.Make[string](),
				}
				m.InputsNameSet.Insert("x")
				res := convertSlice(&onnxgomlx.OpContext{
					Model:            m,
					ConvertedOutputs: map[string]*Node{"x": x},
					Node:             node,
					Inputs:           []*Node{x},
				})
				gotShape = res.Shape()
				return res
			}).WithDynamicAxes([]string{"rows", ""})
			defer exec.Finalize()
			got := exec.MustExec1(test.input)
			defer got.FinalizeAll()
			require.Equal(t, test.want, got.Value())
			require.Equal(t, test.wantDims, gotShape.Dimensions)
			for axis, wantName := range test.wantAxisNames {
				gotName := gotShape.AxisName(axis)
				if wantName == "#" {
					require.True(t, strings.HasPrefix(gotName, "#"),
						"axis %d: got name %q, want a runtime-generated name", axis, gotName)
				} else {
					require.Equal(t, wantName, gotName, "axis %d name", axis)
				}
			}
		})
	}
}

func TestSliceOmittedAxesDefaultsToLenStarts(t *testing.T) {
	// ONNX spec: when the axes input is omitted it defaults to 0..len(starts)-1,
	// not 0..rank-1 — a rank-3 input with a single starts value slices only axis 0,
	// on both the static and runtime paths.
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	input := [][][]float32{
		{{0, 1, 2}, {3, 4, 5}, {6, 7, 8}},
		{{10, 11, 12}, {13, 14, 15}, {16, 17, 18}},
	}
	want := [][][]float32{
		{{10, 11, 12}, {13, 14, 15}, {16, 17, 18}},
	}

	t.Run("static", func(t *testing.T) {
		exec := MustNewExec(backend, func(x *Node) *Node {
			g := x.Graph()
			converted := map[string]*Node{
				"x":      x,
				"starts": Const(g, []int64{1}),
				"ends":   Const(g, []int64{3}),
			}
			m := &onnxgomlx.Model{InputsNameSet: sets.Make[string]()}
			m.InputsNameSet.Insert("x")
			node := &protos.NodeProto{Input: []string{"x", "starts", "ends"}}
			return convertSlice(&onnxgomlx.OpContext{
				Model:            m,
				ConvertedOutputs: converted,
				Node:             node,
				Inputs:           []*Node{x, converted["starts"], converted["ends"]},
			})
		})
		defer exec.Finalize()
		got := exec.MustExec1(input)
		defer got.FinalizeAll()
		// ends=3 clamps to dim=2, so axis 0 slices to [1, 2): the second batch only.
		require.Equal(t, want, got.Value())
	})

	t.Run("runtime ends", func(t *testing.T) {
		exec := MustNewExec(backend, func(x, ends *Node) *Node {
			g := x.Graph()
			converted := map[string]*Node{
				"x":      x,
				"starts": Const(g, []int64{1}),
				"ends":   ends,
			}
			m := &onnxgomlx.Model{InputsNameSet: sets.Make[string]()}
			m.InputsNameSet.Insert("x")
			m.InputsNameSet.Insert("ends")
			node := &protos.NodeProto{Input: []string{"x", "starts", "ends"}}
			return convertSlice(&onnxgomlx.OpContext{
				Model:            m,
				ConvertedOutputs: converted,
				Node:             node,
				Inputs:           []*Node{x, converted["starts"], ends},
			})
		})
		defer exec.Finalize()
		got := exec.MustExec1(input, []int64{3})
		defer got.FinalizeAll()
		require.Equal(t, want, got.Value())
	})
}

func TestSliceDynamicIotaFastPath(t *testing.T) {
	// The DynamicIota fast path applies when the operand is a constant iota,
	// starts/steps are single-axis constants (step > 0), and ends is dynamic.
	// ONNX semantics: end is clamped to len(x), and output[k] = start + k*step
	// for k in [0, ceil(max(end-start, 0)/step)).
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	runCase := func(t *testing.T, firstPath bool, starts, steps []int64, srcSize int, wantDims []int, wantAxisName string, want []int32) {
		var gotShape shapes.Shape
		exec := MustNewExec(backend, func(src *Node) *Node {
			g := src.Graph()
			converted := map[string]*Node{
				// int operand: the fast path only applies to constant iota
				// integers (e.g. position_ids / Range outputs).
				"x":      Const(g, []int32{0, 1, 2, 3, 4}),
				"starts": Const(g, starts),
				"steps":  Const(g, steps),
				"axes":   Const(g, []int64{0}),
				"src":    src,
				"idx":    Const(g, []int64{0}),
				"ends":   Reshape(ConvertDType(DimensionSize(src, 0), dtypes.Int64)),
			}
			m := &onnxgomlx.Model{
				InputsNameSet:    sets.Make[string](),
				NodeOutputToNode: map[string]*protos.NodeProto{},
			}
			m.InputsNameSet.Insert("src")
			if firstPath {
				// Shape(src) → Gather(idx=0) → ends, so findDynamicDimensionSource
				// resolves the ends output to src's axis 0.
				m.NodeOutputToNode["ends"] = &protos.NodeProto{OpType: "Gather", Input: []string{"shape_of_src", "idx"}}
				m.NodeOutputToNode["shape_of_src"] = &protos.NodeProto{OpType: "Shape", Input: []string{"src"}}
			}
			node := &protos.NodeProto{Input: []string{"x", "starts", "ends", "axes", "steps"}}
			res := convertSlice(&onnxgomlx.OpContext{
				Model:            m,
				ConvertedOutputs: converted,
				Node:             node,
				Inputs:           []*Node{converted["x"], converted["starts"], converted["ends"], converted["axes"], converted["steps"]},
			})
			gotShape = res.Shape()
			return res
		}).WithDynamicAxes([]string{"src"})
		defer exec.Finalize()
		got := exec.MustExec1(make([]int64, srcSize))
		defer got.FinalizeAll()
		require.Equal(t, want, got.Value())
		require.Equal(t, wantDims, gotShape.Dimensions)
		if wantAxisName == "#" {
			require.True(t, strings.HasPrefix(gotShape.AxisName(0), "#"),
				"got axis name %q, want generated name", gotShape.AxisName(0))
		} else {
			require.Equal(t, wantAxisName, gotShape.AxisName(0))
		}
	}
	t.Run("Shape+Gather preserves named dynamic axis when start=0 step=1", func(t *testing.T) {
		runCase(t, true, []int64{0}, []int64{1}, 4, []int{-1}, "src", []int32{0, 1, 2, 3})
	})
	t.Run("starts and steps give start + k*step clamped to dimSize", func(t *testing.T) {
		runCase(t, false, []int64{1}, []int64{2}, 6, []int{-1}, "#", []int32{1, 3})
	})
	t.Run("length clamped by dimSize minus starts", func(t *testing.T) {
		runCase(t, false, []int64{2}, []int64{1}, 6, []int{-1}, "#", []int32{2, 3, 4})
	})
	t.Run("Shape+Gather with non-zero start and step clamps to dimSize", func(t *testing.T) {
		runCase(t, true, []int64{1}, []int64{2}, 6, []int{-1}, "#", []int32{1, 3})
	})
	t.Run("dynamic starts falls back to runtimeSlice", func(t *testing.T) {
		exec := MustNewExec(backend, func(starts, ends *Node) *Node {
			g := starts.Graph()
			converted := map[string]*Node{
				"x":      Const(g, []int32{0, 1, 2, 3, 4}),
				"starts": starts,
				"ends":   ends,
				"axes":   Const(g, []int64{0}),
				"steps":  Const(g, []int64{1}),
			}
			m := &onnxgomlx.Model{InputsNameSet: sets.Make[string]()}
			m.InputsNameSet.Insert("starts")
			m.InputsNameSet.Insert("ends")
			node := &protos.NodeProto{Input: []string{"x", "starts", "ends", "axes", "steps"}}
			return convertSlice(&onnxgomlx.OpContext{
				Model:            m,
				ConvertedOutputs: converted,
				Node:             node,
				Inputs:           []*Node{converted["x"], starts, ends, converted["axes"], converted["steps"]},
			})
		})
		defer exec.Finalize()
		got := exec.MustExec1([]int64{2}, []int64{5})
		defer got.FinalizeAll()
		require.Equal(t, []int32{2, 3, 4}, got.Value())
	})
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
