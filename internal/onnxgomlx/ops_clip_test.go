package onnxgomlx

import (
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/stretchr/testify/require"
	"testing"
)

func testLegacyClipBounds(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	for _, tc := range []struct {
		name    string
		version int64
		bounds  map[string]float32
		want    []float64
	}{
		{"min", 10, map[string]float32{"min": 0}, []float64{0, 0, 3}},
		{"max", 10, map[string]float32{"max": 0}, []float64{-2, 0, 0}},
		{"both", 10, map[string]float32{"min": -1, "max": 2}, []float64{-1, 0, 2}},
		{"reversed", 10, map[string]float32{"min": 2, "max": 1}, []float64{1, 1, 1}},
		{"neither", 10, nil, []float64{-2, 0, 3}},
		{"tensorBounds", 11, nil, []float64{-1, 0, 2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := &Model{Proto: protos.ModelProto{OpsetImport: []*protos.OperatorSetIdProto{{Version: tc.version}}}}
			exec := MustNewExec(backend, func(x *Node) *Node {
				node := &protos.NodeProto{OpType: "Clip"}
				for name, value := range tc.bounds {
					node.Attribute = append(node.Attribute, &protos.AttributeProto{Name: name, F: value, Type: protos.AttributeProto_FLOAT})
				}
				inputs := []*Node{x}
				if tc.version == 11 {
					inputs = append(inputs, Scalar(x.Graph(), x.DType(), -1), Scalar(x.Graph(), x.DType(), 2))
				}
				return m.convertClip(node, inputs)
			})
			defer exec.Finalize()
			got := exec.MustExec1([]float64{-2, 0, 3})
			defer got.FinalizeAll()
			require.Equal(t, tc.want, got.Value())
		})
	}
}

func TestClip(t *testing.T) {
	t.Run("LegacyClipBounds", testLegacyClipBounds)
}
