// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"math"
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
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
				return convertLSTM(&onnxgomlx.OpContext{Node: &protos.NodeProto{}, Inputs: inputs})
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
			omitted := convertLSTM(&onnxgomlx.OpContext{Node: node, Inputs: []*Node{x, w, r}})
			explicit := convertLSTM(&onnxgomlx.OpContext{Node: node, Inputs: []*Node{x, w, r, zeroB}})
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

func testLSTMPeepholeWeights(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	t.Run("zero_initial_cell", func(t *testing.T) {
		exec := MustNewExec(backend, func(x *Node) *Node {
			g := x.Graph()
			w := Reshape(Const(g, []float32{0, 0, 0, 1}), 1, 4, 1)
			r := Zeros(g, shapes.Make(x.DType(), 1, 4, 1))
			b := Zeros(g, shapes.Make(x.DType(), 1, 8))
			p := Reshape(Const(g, []float32{2, 0, 0}), 1, 3)
			inputs := []*Node{x, w, r, b, nil, nil, nil, p}
			return convertLSTM(&onnxgomlx.OpContext{Node: &protos.NodeProto{}, Inputs: inputs})
		})
		defer exec.Finalize()
		result := exec.MustExec1([][][]float32{{{1}}})
		defer result.FinalizeAll()
		require.InDelta(t, 0.18169974, result.Value().([][][][]float32)[0][0][0][0], 1e-6)
	})

	t.Run("nonzero_initial_cell_all_gates", func(t *testing.T) {
		// Verify [numDirections, 3*hiddenSize] unpacks to [numDirections, 3, hiddenSize]
		// with ONNX gate order [p_i, p_o, p_f] across hiddenSize=2.
		pI := [2]float64{0.5, 1.0}
		pO := [2]float64{2.0, -1.0}
		pF := [2]float64{-0.5, 0.25}
		c0 := [2]float64{1.0, -0.5}

		exec := MustNewExec(backend, func(x *Node) *Node {
			g := x.Graph()
			// W shape [1, 4*2, 1]: only cell gate (index 3) has weights [1, 1].
			w := Reshape(Const(g, []float64{
				0, 0, // i
				0, 0, // o
				0, 0, // f
				1, 1, // c
			}), 1, 8, 1)
			r := Zeros(g, shapes.Make(x.DType(), 1, 8, 2))
			b := Zeros(g, shapes.Make(x.DType(), 1, 16))
			initC := Reshape(Const(g, []float64{c0[0], c0[1]}), 1, 1, 2)
			p := Reshape(Const(g, []float64{
				pI[0], pI[1],
				pO[0], pO[1],
				pF[0], pF[1],
			}), 1, 6)
			inputs := []*Node{x, w, r, b, nil, nil, initC, p}
			return convertLSTM(&onnxgomlx.OpContext{Node: &protos.NodeProto{}, Inputs: inputs})
		})
		defer exec.Finalize()

		result := exec.MustExec1([][][]float64{{{1}}})
		defer result.FinalizeAll()
		got := result.Value().([][][][]float64)[0][0][0]

		sigmoid := func(z float64) float64 { return 1.0 / (1.0 + math.Exp(-z)) }
		cTilde := math.Tanh(1.0)
		want := make([]float64, 2)
		for j := range 2 {
			iT := sigmoid(pI[j] * c0[j])
			fT := sigmoid(pF[j] * c0[j])
			c1 := fT*c0[j] + iT*cTilde
			oT := sigmoid(pO[j] * c1)
			want[j] = oT * math.Tanh(c1)
		}
		require.InDeltaSlice(t, want, got, 1e-12)
	})
}

func TestLSTM(t *testing.T) {
	t.Run("OmittedBias", testLSTMOmittedBias)
	t.Run("PeepholeWeights", testLSTMPeepholeWeights)
}
