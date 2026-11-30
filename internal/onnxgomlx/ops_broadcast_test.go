// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxgomlx

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/stretchr/testify/require"
)

func testArithmeticBroadcastAxis(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	for _, tc := range []struct {
		op   string
		a, b float32
	}{{"Add", 10, 12}, {"Sub", 6, 4}, {"Mul", 16, 32}, {"Div", 4, 2}} {
		for _, mode := range []string{"first", "last", "suffix", "modern", "modernIgnoresLegacyAxis"} {
			t.Run(tc.op+"/"+mode, func(t *testing.T) {
				version := int64(6)
				if mode == "modern" || mode == "modernIgnoresLegacyAxis" {
					version = 7
				}
				m := &Model{Proto: protos.ModelProto{OpsetImport: []*protos.OperatorSetIdProto{{Version: version}}}}
				node := &protos.NodeProto{OpType: tc.op, Input: []string{"x", "w"}, Output: []string{"y"}}
				if version == 6 || mode == "modernIgnoresLegacyAxis" {
					node.Attribute = []*protos.AttributeProto{{Name: "broadcast", Type: protos.AttributeProto_INT, I: 1}}
					if mode != "suffix" {
						axis := int64(0)
						if mode == "last" {
							axis = 1
						}
						node.Attribute = append(node.Attribute, &protos.AttributeProto{Name: "axis", Type: protos.AttributeProto_INT, I: axis})
					}
				}
				exec := MustNewExec(backend, func(x, w *Node) *Node {
					values := map[string]*Node{"x": x, "w": w}
					m.convertNode(nil, x.Graph(), node, values)
					return values["y"]
				})
				defer exec.Finalize()
				out := exec.MustExec1([][]float32{{8, 8}, {8, 8}}, []float32{2, 4})
				defer out.FinalizeAll()
				want := [][]float32{{tc.a, tc.b}, {tc.a, tc.b}}
				if mode == "first" {
					want = [][]float32{{tc.a, tc.a}, {tc.b, tc.b}}
				}
				require.Equal(t, want, out.Value())
			})
		}
	}
}

func testLegacyArithmeticInferredShape(t *testing.T) {
	node := &protos.NodeProto{OpType: "Add", Input: []string{"x", "w"}, Output: []string{"y"}, Attribute: []*protos.AttributeProto{
		{Name: "broadcast", Type: protos.AttributeProto_INT, I: 1}, {Name: "axis", Type: protos.AttributeProto_INT, I: 0},
	}}
	m := &Model{Proto: protos.ModelProto{OpsetImport: []*protos.OperatorSetIdProto{{Version: 6}}, Graph: &protos.GraphProto{Input: []*protos.ValueInfoProto{
		makeTestValueInfo("x", protos.TensorProto_FLOAT, []int64{2, 3}), makeTestValueInfo("w", protos.TensorProto_FLOAT, []int64{2}),
	}}}, NodeOutputToNode: map[string]*protos.NodeProto{"y": node}}
	require.Equal(t, []int{2, 3}, m.InferShapeForName("y").Dimensions)
}

func testArithmeticBroadcastMiddleAxis(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	m := &Model{Proto: protos.ModelProto{OpsetImport: []*protos.OperatorSetIdProto{{Version: 6}}}}
	node := &protos.NodeProto{
		OpType: "Add",
		Input:  []string{"x", "w"},
		Output: []string{"y"},
		Attribute: []*protos.AttributeProto{
			{Name: "broadcast", Type: protos.AttributeProto_INT, I: 1},
			{Name: "axis", Type: protos.AttributeProto_INT, I: 1},
		},
	}
	exec := MustNewExec(backend, func(x, w *Node) *Node {
		values := map[string]*Node{"x": x, "w": w}
		m.convertNode(nil, x.Graph(), node, values)
		return values["y"]
	})
	defer exec.Finalize()
	lhs := [][][]float32{
		{{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}},
		{{10, 10, 10, 10}, {10, 10, 10, 10}, {10, 10, 10, 10}},
	}
	rhs := []float32{1, 2, 3}
	out := exec.MustExec1(lhs, rhs)
	defer out.FinalizeAll()
	want := [][][]float32{
		{{1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}},
		{{11, 11, 11, 11}, {12, 12, 12, 12}, {13, 13, 13, 13}},
	}
	require.Equal(t, want, out.Value())
}

func TestBroadcast(t *testing.T) {
	t.Run("ArithmeticBroadcastAxis", testArithmeticBroadcastAxis)
	t.Run("ArithmeticBroadcastMiddleAxis", testArithmeticBroadcastMiddleAxis)
	t.Run("LegacyArithmeticInferredShape", testLegacyArithmeticInferredShape)
}
