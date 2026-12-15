// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusion

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
)

func buildHardSwishGraph(alpha, beta float32, reverseMul bool, exposeGate bool) *protos.GraphProto {
	mulInputs := []string{"x", "hs"}
	if reverseMul {
		mulInputs = []string{"hs", "x"}
	}
	outputs := []*protos.ValueInfoProto{makeValueInfo("y", []int64{2, 8})}
	if exposeGate {
		outputs = append(outputs, makeValueInfo("hs", []int64{2, 8}))
	}
	return &protos.GraphProto{
		Name:   "hardswish_test",
		Input:  []*protos.ValueInfoProto{makeValueInfo("x", []int64{2, 8})},
		Output: outputs,
		Node: []*protos.NodeProto{
			{
				OpType: "HardSigmoid",
				Input:  []string{"x"},
				Output: []string{"hs"},
				Attribute: []*protos.AttributeProto{
					{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: alpha},
					{Name: "beta", Type: protos.AttributeProto_FLOAT, F: beta},
				},
			},
			{
				OpType: "Mul",
				Input:  mulInputs,
				Output: []string{"y"},
			},
		},
	}
}

func buildSwishGraph(reverseMul bool) *protos.GraphProto {
	mulInputs := []string{"x", "sig"}
	if reverseMul {
		mulInputs = []string{"sig", "x"}
	}
	return &protos.GraphProto{
		Name:   "swish_test",
		Input:  []*protos.ValueInfoProto{makeValueInfo("x", []int64{2, 8})},
		Output: []*protos.ValueInfoProto{makeValueInfo("y", []int64{2, 8})},
		Node: []*protos.NodeProto{
			{
				OpType: "Sigmoid",
				Input:  []string{"x"},
				Output: []string{"sig"},
			},
			{
				OpType: "Mul",
				Input:  mulInputs,
				Output: []string{"y"},
			},
		},
	}
}

func TestActivationFusion(t *testing.T) {
	xData := [][]float32{
		{-4.5, -3.0, -1.5, -0.25, 0.0, 0.5, 2.5, 4.0},
		{-6.0, -2.0, -0.75, 0.1, 1.0, 3.0, 3.5, 6.0},
	}

	t.Run("HardSwish_DetectionAndParity", func(t *testing.T) {
		for _, reverse := range []bool{false, true} {
			g := buildHardSwishGraph(1.0/6.0, 0.5, reverse, false)
			raw, err := proto.Marshal(&protos.ModelProto{
				IrVersion:   8,
				OpsetImport: []*protos.OperatorSetIdProto{{Version: 12}},
				Graph:       g,
			})
			require.NoError(t, err)
			m, err := onnxgomlx.Parse(raw)
			require.NoError(t, err)
			cand, ok := m.DetectedFusions["y"]
			require.True(t, ok, "expected HardSwish fusion (reverse=%v)", reverse)
			require.Equal(t, "FusedHardSwish", cand.Name())

			runFusedVsUnfused(t, g, map[string]*tensors.Tensor{
				"x": tensors.FromValue(xData),
			})
		}
	})

	t.Run("HardSwish_NegativeCases", func(t *testing.T) {
		// Non-1/6 alpha (default ONNX HardSigmoid alpha=0.2) must not fuse into HardSwish.
		for _, tc := range []struct {
			name       string
			alpha      float32
			beta       float32
			exposeGate bool
		}{
			{"WrongAlpha", 0.2, 0.5, false},
			{"WrongBeta", 1.0 / 6.0, 0.25, false},
			{"GateIsGraphOutput", 1.0 / 6.0, 0.5, true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				g := buildHardSwishGraph(tc.alpha, tc.beta, false, tc.exposeGate)
				raw, err := proto.Marshal(&protos.ModelProto{
					IrVersion:   8,
					OpsetImport: []*protos.OperatorSetIdProto{{Version: 12}},
					Graph:       g,
				})
				require.NoError(t, err)
				m, err := onnxgomlx.Parse(raw)
				require.NoError(t, err)
				_, ok := m.DetectedFusions["y"]
				require.False(t, ok, "must not fuse %s", tc.name)
			})
		}
	})

	t.Run("Swish_DetectionAndParity", func(t *testing.T) {
		for _, reverse := range []bool{false, true} {
			g := buildSwishGraph(reverse)
			raw, err := proto.Marshal(&protos.ModelProto{
				IrVersion:   8,
				OpsetImport: []*protos.OperatorSetIdProto{{Version: 12}},
				Graph:       g,
			})
			require.NoError(t, err)
			m, err := onnxgomlx.Parse(raw)
			require.NoError(t, err)
			cand, ok := m.DetectedFusions["y"]
			require.True(t, ok, "expected Swish fusion (reverse=%v)", reverse)
			require.Equal(t, "FusedSilu", cand.Name())

			runFusedVsUnfused(t, g, map[string]*tensors.Tensor{
				"x": tensors.FromValue(xData),
			})
		}
	})
}
