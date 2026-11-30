// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/require"
)

func testSeluPreservesExplicitNearDefaultGamma(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	for _, gamma := range []float32{1.05070098, 1.05075098, 1.05065098, 1.05079098} {
		t.Run(fmt.Sprintf("gamma=%g", gamma), func(t *testing.T) {
			exec := MustNewExec(backend, func(x *Node) *Node {
				m := &onnxgomlx.Model{}
				node := &protos.NodeProto{
					OpType:    "Selu",
					Attribute: []*protos.AttributeProto{{Name: "gamma", Type: protos.AttributeProto_FLOAT, F: gamma}},
				}
				return convertSelu(&onnxgomlx.OpContext{Model: m, Node: node, Inputs: []*Node{x}})
			})
			defer exec.Finalize()
			got := exec.MustExec1([]float32{1})
			defer got.FinalizeAll()
			require.Equal(t, []float32{gamma}, got.Value(), "For x=1, SELU output must equal explicitly supplied float32 gamma")
		})
	}
}

func testSeluOpsetDefaults(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	modernAlpha := float64(float32(activation.SeluAlpha))
	modernGamma := float64(float32(activation.SeluScale))
	for _, tc := range []struct {
		name         string
		version      int64
		attrs        map[string]float32
		alpha, gamma float64
	}{
		{"legacy", 5, nil, float64(float32(1.6732)), float64(float32(1.0507))},
		{"legacyPartialAlpha", 5, map[string]float32{"alpha": 2}, 2, float64(float32(1.0507))},
		{"legacyPartialGamma", 5, map[string]float32{"gamma": 2}, float64(float32(1.6732)), 2},
		{"legacyBothExplicit", 5, map[string]float32{"alpha": 2, "gamma": 3}, 2, 3},
		{"modern", 6, nil, modernAlpha, modernGamma},
		{"modernBothExplicit", 6, map[string]float32{"alpha": 2, "gamma": 3}, 2, 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := &onnxgomlx.Model{Proto: protos.ModelProto{OpsetImport: []*protos.OperatorSetIdProto{{Version: tc.version}}}}
			exec := MustNewExec(backend, func(x *Node) *Node {
				node := &protos.NodeProto{OpType: "Selu"}
				for name, value := range tc.attrs {
					node.Attribute = append(node.Attribute, &protos.AttributeProto{
						Name: name,
						Type: protos.AttributeProto_FLOAT,
						F:    value,
					})
				}
				return convertSelu(&onnxgomlx.OpContext{Model: m, Node: node, Inputs: []*Node{x}})
			})
			defer exec.Finalize()
			got := exec.MustExec1([]float32{-2, 1})
			defer got.FinalizeAll()
			require.InDeltaSlice(t, []float64{tc.gamma * tc.alpha * math.Expm1(-2), tc.gamma}, got.Value(), 3e-7)
		})
	}
}

func TestSelu(t *testing.T) {
	t.Run("PreservesExplicitNearDefaultGamma", testSeluPreservesExplicitNearDefaultGamma)
	t.Run("OpsetDefaults", testSeluOpsetDefaults)
}
