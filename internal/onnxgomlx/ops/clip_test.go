// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/require"
)

func float64Ptr(v float64) *float64 { return &v }

func testLegacyClipBounds(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	for _, tc := range []struct {
		name   string
		input  any
		bounds map[string]float32
		want   any
	}{
		{"min_float32", []float32{-2, 0, 3}, map[string]float32{"min": 0}, []float32{0, 0, 3}},
		{"max_float32", []float32{-2, 0, 3}, map[string]float32{"max": 0}, []float32{-2, 0, 0}},
		{"min_float64", []float64{-2, 0, 3}, map[string]float32{"min": 0}, []float64{0, 0, 3}},
		{"max_float64", []float64{-2, 0, 3}, map[string]float32{"max": 0}, []float64{-2, 0, 0}},
		{"both", []float64{-2, 0, 3}, map[string]float32{"min": -1, "max": 2}, []float64{-1, 0, 2}},
		{"reversed", []float64{-2, 0, 3}, map[string]float32{"min": 2, "max": 1}, []float64{1, 1, 1}},
		{"neither", []float64{-2, 0, 3}, nil, []float64{-2, 0, 3}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := &onnxgomlx.Model{Proto: protos.ModelProto{OpsetImport: []*protos.OperatorSetIdProto{{Version: 10}}}}
			exec := MustNewExec(backend, func(x *Node) *Node {
				node := &protos.NodeProto{OpType: "Clip"}
				for name, value := range tc.bounds {
					node.Attribute = append(node.Attribute, &protos.AttributeProto{
						Name: name,
						F:    value,
						Type: protos.AttributeProto_FLOAT,
					})
				}
				return convertClip(&onnxgomlx.OpContext{Model: m, Node: node, Inputs: []*Node{x}})
			})
			defer exec.Finalize()
			got := exec.MustExec1(tc.input)
			defer got.FinalizeAll()
			require.Equal(t, tc.want, got.Value())
		})
	}
}

func testClipTensorBounds(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	for _, tc := range []struct {
		name       string
		minBound   *float64
		maxBound   *float64
		legacyAttr map[string]float32
		want       []float64
	}{
		{"both", float64Ptr(-1), float64Ptr(2), nil, []float64{-1, 0, 2}},
		{"minOnly", float64Ptr(0), nil, nil, []float64{0, 0, 3}},
		{"maxOnly", nil, float64Ptr(0), nil, []float64{-2, 0, 0}},
		{"neither", nil, nil, nil, []float64{-2, 0, 3}},
		{"ignoresLegacyAttrsWithTensorBounds", float64Ptr(-1), float64Ptr(2), map[string]float32{"min": 10, "max": -10}, []float64{-1, 0, 2}},
		{"ignoresLegacyAttrsWithoutTensorBounds", nil, nil, map[string]float32{"min": 10, "max": -10}, []float64{-2, 0, 3}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := &onnxgomlx.Model{Proto: protos.ModelProto{OpsetImport: []*protos.OperatorSetIdProto{{Version: 11}}}}
			exec := MustNewExec(backend, func(x *Node) *Node {
				node := &protos.NodeProto{OpType: "Clip"}
				for name, value := range tc.legacyAttr {
					node.Attribute = append(node.Attribute, &protos.AttributeProto{
						Name: name,
						F:    value,
						Type: protos.AttributeProto_FLOAT,
					})
				}
				inputs := []*Node{x}
				if tc.minBound != nil || tc.maxBound != nil {
					var minNode, maxNode *Node
					if tc.minBound != nil {
						minNode = Scalar(x.Graph(), x.DType(), *tc.minBound)
					}
					if tc.maxBound != nil {
						maxNode = Scalar(x.Graph(), x.DType(), *tc.maxBound)
					}
					inputs = append(inputs, minNode, maxNode)
				}
				return convertClip(&onnxgomlx.OpContext{Model: m, Node: node, Inputs: inputs})
			})
			defer exec.Finalize()
			got := exec.MustExec1([]float64{-2, 0, 3})
			defer got.FinalizeAll()
			require.Equal(t, tc.want, got.Value())
		})
	}
}

func TestClip(t *testing.T) {
	t.Run("LegacyAttributeBounds", testLegacyClipBounds)
	t.Run("TensorBounds", testClipTensorBounds)
}
