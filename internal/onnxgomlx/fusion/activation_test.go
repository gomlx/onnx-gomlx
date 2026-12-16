// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusion

import (
	"math"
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

	t.Run("StandaloneGelu_DetectionAndParity", func(t *testing.T) {
		sqrt2 := float32(math.Sqrt2)
		invSqrt2 := float32(1.0 / math.Sqrt2)
		makeScalarInit := func(name string, v float32) *protos.TensorProto {
			return &protos.TensorProto{
				Name:      name,
				DataType:  int32(protos.TensorProto_FLOAT),
				FloatData: []float32{v},
			}
		}
		variants := []struct {
			name  string
			nodes []*protos.NodeProto
			inits []*protos.TensorProto
			outs  []*protos.ValueInfoProto
		}{
			{
				name: "Variant1_DivSqrt2_MulX_MulHalf",
				inits: []*protos.TensorProto{
					makeScalarInit("c_sqrt2", sqrt2),
					makeScalarInit("c_one", 1.0),
					makeScalarInit("c_half", 0.5),
				},
				nodes: []*protos.NodeProto{
					{OpType: "Div", Input: []string{"x", "c_sqrt2"}, Output: []string{"s"}},
					{OpType: "Erf", Input: []string{"s"}, Output: []string{"e"}},
					{OpType: "Add", Input: []string{"e", "c_one"}, Output: []string{"a"}},
					{OpType: "Mul", Input: []string{"x", "a"}, Output: []string{"m1"}},
					{OpType: "Mul", Input: []string{"m1", "c_half"}, Output: []string{"y"}},
				},
				outs: []*protos.ValueInfoProto{makeValueInfo("y", []int64{2, 8})},
			},
			{
				name: "Variant2_MulInvSqrt2_MulHalfX_WithResidual",
				inits: []*protos.TensorProto{
					makeScalarInit("c_inv", invSqrt2),
					makeScalarInit("c_one", 1.0),
					makeScalarInit("c_half", 0.5),
				},
				nodes: []*protos.NodeProto{
					{OpType: "Mul", Input: []string{"c_inv", "x"}, Output: []string{"s"}},
					{OpType: "Erf", Input: []string{"s"}, Output: []string{"e"}},
					{OpType: "Add", Input: []string{"c_one", "e"}, Output: []string{"a"}},
					{OpType: "Mul", Input: []string{"x", "c_half"}, Output: []string{"hx"}},
					{OpType: "Mul", Input: []string{"hx", "a"}, Output: []string{"g"}},
					// Residual connection gives x a 3rd consumer!
					{OpType: "Add", Input: []string{"g", "x"}, Output: []string{"y"}},
				},
				outs: []*protos.ValueInfoProto{makeValueInfo("y", []int64{2, 8})},
			},
			{
				name: "Variant3_DivSqrt2_MulHalf_MulX",
				inits: []*protos.TensorProto{
					makeScalarInit("c_sqrt2", sqrt2),
					makeScalarInit("c_one", 1.0),
					makeScalarInit("c_half", 0.5),
				},
				nodes: []*protos.NodeProto{
					{OpType: "Div", Input: []string{"x", "c_sqrt2"}, Output: []string{"s"}},
					{OpType: "Erf", Input: []string{"s"}, Output: []string{"e"}},
					{OpType: "Add", Input: []string{"e", "c_one"}, Output: []string{"a"}},
					{OpType: "Mul", Input: []string{"a", "c_half"}, Output: []string{"ha"}},
					{OpType: "Mul", Input: []string{"ha", "x"}, Output: []string{"y"}},
				},
				outs: []*protos.ValueInfoProto{makeValueInfo("y", []int64{2, 8})},
			},
		}

		for _, tc := range variants {
			t.Run(tc.name, func(t *testing.T) {
				g := &protos.GraphProto{
					Name:        tc.name,
					Input:       []*protos.ValueInfoProto{makeValueInfo("x", []int64{2, 8})},
					Output:      tc.outs,
					Initializer: tc.inits,
					Node:        tc.nodes,
				}
				raw, err := proto.Marshal(&protos.ModelProto{
					IrVersion:   8,
					OpsetImport: []*protos.OperatorSetIdProto{{Version: 12}},
					Graph:       g,
				})
				require.NoError(t, err)
				m, err := onnxgomlx.Parse(raw)
				require.NoError(t, err)
				geluOut := "y"
				if tc.name == "Variant2_MulInvSqrt2_MulHalfX_WithResidual" {
					geluOut = "g"
				}
				cand, ok := m.DetectedFusions[geluOut]
				require.True(t, ok, "expected standalone GELU fusion for %s", tc.name)
				require.Equal(t, "FusedGelu", cand.Name())

				runFusedVsUnfused(t, g, map[string]*tensors.Tensor{
					"x": tensors.FromValue(xData),
				})
			})
		}
	})
}
