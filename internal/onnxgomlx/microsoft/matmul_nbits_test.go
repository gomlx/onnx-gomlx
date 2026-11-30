// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package microsoft

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	_ "github.com/gomlx/gomlx/backends/default"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/require"
)

func intAttr(name string, v int64) *protos.AttributeProto {
	return &protos.AttributeProto{Name: name, Type: protos.AttributeProto_INT, I: v}
}

func convertTestNode(m *onnxgomlx.Model, g *Graph, node *protos.NodeProto, values map[string]*Node) []*Node {
	m.ConvertNode(nil, g, node, values)
	outs := make([]*Node, len(node.Output))
	for i, name := range node.Output {
		outs[i] = values[name]
	}
	return outs
}

func packSubByteValues(vals []uint8, bits int) []uint8 {
	elemsPerByte := 8 / bits
	out := make([]uint8, (len(vals)+elemsPerByte-1)/elemsPerByte)
	for i, v := range vals {
		out[i/elemsPerByte] |= (v & ((1 << bits) - 1)) << ((i % elemsPerByte) * bits)
	}
	return out
}

func TestMatMulNBits(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	m := &onnxgomlx.Model{}

	t.Run("4bit_fused_dynamic_batch", func(t *testing.T) {
		row0 := make([]uint8, 16)
		row1 := make([]uint8, 16)
		for i := range 16 {
			row0[i] = 9
			row1[i] = 6
		}
		packedBytes := append(packSubByteValues(row0, 4), packSubByteValues(row1, 4)...)

		var graphStr string
		exec := MustNewExec(backend, func(a *Node) *Node {
			g := a.Graph()
			b := Reshape(Const(g, packedBytes), 2, 1, 8)
			scales := Const(g, []float32{0.5, 2.0})
			bias := Const(g, []float32{1.0, -0.5})
			node := &protos.NodeProto{
				Domain: onnxgomlx.DomainMicrosoft,
				OpType: "MatMulNBits",
				Input:  []string{"a", "b", "scales", "", "", "bias"},
				Output: []string{"y"},
				Attribute: []*protos.AttributeProto{
					intAttr("K", 16),
					intAttr("N", 2),
					intAttr("bits", 4),
					intAttr("block_size", 16),
				},
			}
			out := convertTestNode(m, g, node, map[string]*Node{
				"a": a, "b": b, "scales": scales, "bias": bias,
			})[0]
			graphStr = g.String()
			return out
		}).WithDynamicAxes([]string{"batch", "seq", ""})
		defer exec.Finalize()

		ones := make([]float32, 16)
		twos := make([]float32, 16)
		for i := range 16 {
			ones[i] = 1
			twos[i] = 2
		}
		got := exec.MustExec1([][][]float32{{ones, twos}})
		defer got.FinalizeAll()
		require.Contains(t, graphStr, "FusedQuantizedDense")
		require.InDeltaSlice(t, []float32{9.0, -64.5}, got.Value().([][][]float32)[0][0], 1e-4)
		require.InDeltaSlice(t, []float32{17.0, -128.5}, got.Value().([][][]float32)[0][1], 1e-4)
	})

	t.Run("2bit_non_divisible_K_and_packed_zp", func(t *testing.T) {
		qVals := make([]uint8, 16)
		for i := range 10 {
			qVals[i] = uint8(i % 4)
		}
		packedW := packSubByteValues(qVals, 2)
		packedZP := []uint8{1}

		exec := MustNewExec(backend, func(a *Node) *Node {
			g := a.Graph()
			b := Reshape(Const(g, packedW), 1, 1, 4)
			scales := Const(g, []float32{1.5})
			zp := Const(g, packedZP)
			node := &protos.NodeProto{
				Domain: onnxgomlx.DomainMicrosoft,
				OpType: "MatMulNBits",
				Input:  []string{"a", "b", "scales", "zp"},
				Output: []string{"y"},
				Attribute: []*protos.AttributeProto{
					intAttr("K", 10),
					intAttr("N", 1),
					intAttr("bits", 2),
					intAttr("block_size", 16),
				},
			}
			return convertTestNode(m, g, node, map[string]*Node{
				"a": a, "b": b, "scales": scales, "zp": zp,
			})[0]
		})
		defer exec.Finalize()

		in := make([]float32, 10)
		for i := range in {
			in[i] = 1
		}
		got := exec.MustExec1([][]float32{in})
		defer got.FinalizeAll()
		require.InDeltaSlice(t, []float32{4.5}, got.Value().([][]float32)[0], 1e-4)
	})

	t.Run("8bit_float64_activation", func(t *testing.T) {
		qVals := make([]uint8, 16)
		for i := range 16 {
			qVals[i] = 130
		}
		exec := MustNewExec(backend, func(a *Node) *Node {
			g := a.Graph()
			b := Reshape(Const(g, qVals), 1, 1, 16)
			scales := Const(g, []float32{0.25})
			node := &protos.NodeProto{
				Domain: onnxgomlx.DomainMicrosoft,
				OpType: "MatMulNBits",
				Input:  []string{"a", "b", "scales"},
				Output: []string{"y"},
				Attribute: []*protos.AttributeProto{
					intAttr("K", 16),
					intAttr("N", 1),
					intAttr("bits", 8),
					intAttr("block_size", 16),
				},
			}
			return convertTestNode(m, g, node, map[string]*Node{"a": a, "b": b, "scales": scales})[0]
		})
		defer exec.Finalize()

		in := make([]float64, 16)
		for i := range in {
			in[i] = 1
		}
		got := exec.MustExec1([][]float64{in})
		defer got.FinalizeAll()
		require.InDeltaSlice(t, []float64{8.0}, got.Value().([][]float64)[0], 1e-9)
	})
}
