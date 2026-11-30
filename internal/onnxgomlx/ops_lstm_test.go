// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxgomlx

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/stretchr/testify/require"
)

func testLSTMOmittedBias(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	for _, tc := range []struct {
		name           string
		explicitNilArg bool
	}{
		{"short_inputs", false},
		{"nil_bias_slot", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			exec := MustNewExec(backend, func(x *Node) *Node {
				g := x.Graph()
				w := Reshape(Const(g, []float32{0, 0, 0, 1}), 1, 4, 1)
				r := Zeros(g, shapes.Make(x.DType(), 1, 4, 1))
				inputs := []*Node{x, w, r}
				if tc.explicitNilArg {
					inputs = append(inputs, nil)
				}
				return convertLSTM(nil, nil, &protos.NodeProto{}, inputs)
			})
			defer exec.Finalize()
			result := exec.MustExec1([][][]float32{{{1}}})
			defer result.FinalizeAll()
			require.InDelta(t, 0.18169974, result.Value().([][][][]float32)[0][0][0][0], 1e-6)
		})
	}

	t.Run("matches_explicit_zero_bias_bidirectional_float64", func(t *testing.T) {
		exec := MustNewExec(backend, func(x *Node) (*Node, *Node) {
			g := x.Graph()
			w := Reshape(ConvertDType(IotaFull(g, shapes.Make(x.DType(), 2, 8, 2)), x.DType()), 2, 8, 2)
			w = MulScalar(w, 0.05)
			r := Reshape(ConvertDType(IotaFull(g, shapes.Make(x.DType(), 2, 8, 2)), x.DType()), 2, 8, 2)
			r = MulScalar(r, 0.02)
			zeroB := Zeros(g, shapes.Make(x.DType(), 2, 16))
			node := &protos.NodeProto{
				OpType: "LSTM",
				Attribute: []*protos.AttributeProto{
					{Name: "direction", Type: protos.AttributeProto_STRING, S: []byte("bidirectional")},
				},
			}
			omitted := convertLSTM(nil, nil, node, []*Node{x, w, r})
			explicit := convertLSTM(nil, nil, node, []*Node{x, w, r, zeroB})
			return omitted, explicit
		})
		defer exec.Finalize()
		outs := exec.MustExec([][][]float64{
			{{0.5, -0.25}, {0.1, 0.3}},
			{{-0.4, 0.8}, {0.2, -0.6}},
		})
		defer func() {
			for _, out := range outs {
				out.FinalizeAll()
			}
		}()
		require.Equal(t, outs[1].Value(), outs[0].Value())
	})
}

func TestLSTM(t *testing.T) {
	t.Run("OmittedBias", testLSTMOmittedBias)
}
