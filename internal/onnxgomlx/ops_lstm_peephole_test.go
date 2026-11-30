package onnxgomlx

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/stretchr/testify/require"
)

func TestLSTMPeepholeWeights(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	exec := MustNewExec(backend, func(x *Node) *Node {
		g := x.Graph()
		w := Reshape(Const(g, []float32{0, 0, 0, 1}), 1, 4, 1)
		r := Zeros(g, shapes.Make(x.DType(), 1, 4, 1))
		b := Zeros(g, shapes.Make(x.DType(), 1, 8))
		p := Reshape(Const(g, []float32{2, 0, 0}), 1, 3)
		inputs := []*Node{x, w, r, b, nil, nil, nil, p}
		return convertLSTM(nil, nil, &protos.NodeProto{}, inputs)
	})
	result := exec.MustExec1([][][]float32{{{1}}})
	require.InDelta(t, 0.18169974, result.Value().([][][][]float32)[0][0][0][0], 1e-6)
	result.FinalizeAll()
	exec.Finalize()
}
