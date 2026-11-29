package onnxgomlx

import (
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/stretchr/testify/require"
	"testing"
)

func TestLegacyClipBounds(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	for _, tc := range []struct {
		name string
		want []float32
	}{
		{"min", []float32{0, 0, 3}}, {"max", []float32{-2, 0, 0}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := &Model{Proto: protos.ModelProto{OpsetImport: []*protos.OperatorSetIdProto{{Version: 10}}}}
			exec := MustNewExec(backend, func(x *Node) *Node {
				node := &protos.NodeProto{OpType: "Clip", Attribute: []*protos.AttributeProto{{Name: tc.name, Type: protos.AttributeProto_FLOAT, F: 0}}}
				return m.convertClip(node, []*Node{x})
			})
			defer exec.Finalize()
			got := exec.MustExec1([]float32{-2, 0, 3})
			defer got.FinalizeAll()
			require.Equal(t, tc.want, got.Value())
		})
	}
}
