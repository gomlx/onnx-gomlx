package onnxgomlx

import (
	"math"
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/stretchr/testify/require"
)

func testSeluPreservesExplicitNearDefaultGamma(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	for _, gamma := range []float32{1.05070098, 1.05075098, 1.05065098, 1.05079098} {
		exec := MustNewExec(backend, func(x *Node) *Node {
			m := &Model{}
			node := &protos.NodeProto{OpType: "Selu", Attribute: []*protos.AttributeProto{{Name: "gamma", Type: protos.AttributeProto_FLOAT, F: gamma}}}
			return m.convertSelu(node, []*Node{x})
		})
		got := exec.MustExec1([]float32{1})
		require.Equal(t, []float32{gamma}, got.Value(), "For x=1, SELU output must equal explicitly supplied float32 gamma")
		got.FinalizeAll()
		exec.Finalize()
	}
}

func testSeluOpsetDefaults(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	for _, tc := range []struct {
		name         string
		version      int64
		override     bool
		alpha, gamma float64
	}{
		{"partial", 5, true, 2, 1.0507}, {"legacy", 5, false, 1.6732, 1.0507}, {"modern", 6, false, 1.6732632, 1.050701},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := &Model{Proto: protos.ModelProto{OpsetImport: []*protos.OperatorSetIdProto{{Version: tc.version}}}}
			exec := MustNewExec(backend, func(x *Node) *Node {
				node := &protos.NodeProto{OpType: "Selu"}
				if tc.override {
					node.Attribute = []*protos.AttributeProto{{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: 2}}
				}
				return m.convertSelu(node, []*Node{x})
			})
			defer exec.Finalize()
			got := exec.MustExec1([]float32{-2, 1})
			defer got.FinalizeAll()
			require.InDeltaSlice(t, []float64{tc.gamma * tc.alpha * math.Expm1(-2), tc.gamma}, got.Value(), 3e-7)
		})
	}
}

func TestSelu(t *testing.T) {
	t.Run("SeluPreservesExplicitNearDefaultGamma", testSeluPreservesExplicitNearDefaultGamma)
	t.Run("SeluOpsetDefaults", testSeluOpsetDefaults)
}
