// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/gobackend"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/require"
)

// eyeLikeNode builds an EyeLike NodeProto with the given int attributes.
func eyeLikeNode(attrs map[string]int64) *protos.NodeProto {
	node := &protos.NodeProto{OpType: "EyeLike", Input: []string{"x"}, Output: []string{"y"}}
	for name, value := range attrs {
		node.Attribute = append(node.Attribute, &protos.AttributeProto{
			Name: name,
			Type: protos.AttributeProto_INT,
			I:    value,
		})
	}
	return node
}

// execEyeLike converts and executes an EyeLike node on a [numRows, numCols] float32 input.
func execEyeLike(t *testing.T, backend compute.Backend, attrs map[string]int64, numRows, numCols int) *tensors.Tensor {
	t.Helper()
	exec := MustNewExec(backend, func(x *Node) *Node {
		return convertEyeLike(&onnxgomlx.OpContext{Model: &onnxgomlx.Model{}, Node: eyeLikeNode(attrs), Inputs: []*Node{x}})
	})
	defer exec.Finalize()
	input := make([][]float32, numRows)
	for r := range input {
		input[r] = make([]float32, numCols)
	}
	return exec.MustExec1(input)
}

func TestEyeLike(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	t.Run("mainDiagonal", func(t *testing.T) {
		got := execEyeLike(t, backend, nil, 2, 2)
		defer got.FinalizeAll()
		require.Equal(t, [][]float32{{1, 0}, {0, 1}}, got.Value())
	})

	t.Run("nonSquare", func(t *testing.T) {
		got := execEyeLike(t, backend, nil, 2, 3)
		defer got.FinalizeAll()
		require.Equal(t, [][]float32{{1, 0, 0}, {0, 1, 0}}, got.Value())
	})

	t.Run("upperDiagonal", func(t *testing.T) {
		got := execEyeLike(t, backend, map[string]int64{"k": 1}, 2, 3)
		defer got.FinalizeAll()
		require.Equal(t, [][]float32{{0, 1, 0}, {0, 0, 1}}, got.Value())
	})

	t.Run("lowerDiagonal", func(t *testing.T) {
		got := execEyeLike(t, backend, map[string]int64{"k": -1}, 3, 2)
		defer got.FinalizeAll()
		require.Equal(t, [][]float32{{0, 0}, {1, 0}, {0, 1}}, got.Value())
	})

	t.Run("diagonalOutsideShape", func(t *testing.T) {
		got := execEyeLike(t, backend, map[string]int64{"k": 5}, 2, 2)
		defer got.FinalizeAll()
		require.Equal(t, [][]float32{{0, 0}, {0, 0}}, got.Value())
	})

	t.Run("dtypeInt32", func(t *testing.T) {
		got := execEyeLike(t, backend, map[string]int64{"dtype": int64(protos.TensorProto_INT32)}, 2, 2)
		defer got.FinalizeAll()
		require.Equal(t, dtypes.Int32, got.DType())
		require.Equal(t, [][]int32{{1, 0}, {0, 1}}, got.Value())
	})

	t.Run("dtypeBool", func(t *testing.T) {
		got := execEyeLike(t, backend, map[string]int64{"dtype": int64(protos.TensorProto_BOOL)}, 2, 2)
		defer got.FinalizeAll()
		require.Equal(t, dtypes.Bool, got.DType())
		require.Equal(t, [][]bool{{true, false}, {false, true}}, got.Value())
	})

	t.Run("dynamicShapes", func(t *testing.T) {
		exec := MustNewExec(backend, func(x *Node) *Node {
			return convertEyeLike(&onnxgomlx.OpContext{Model: &onnxgomlx.Model{}, Node: eyeLikeNode(nil), Inputs: []*Node{x}})
		}).WithDynamicAxes([]string{"rows", "cols"})
		defer exec.Finalize()

		got := exec.MustExec1([][]float32{{0, 0}, {0, 0}})
		defer got.FinalizeAll()
		require.Equal(t, [][]float32{{1, 0}, {0, 1}}, got.Value())

		got3x5 := exec.MustExec1([][]float32{{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}})
		defer got3x5.FinalizeAll()
		require.Equal(t, [][]float32{{1, 0, 0, 0, 0}, {0, 1, 0, 0, 0}, {0, 0, 1, 0, 0}}, got3x5.Value())
	})
}
