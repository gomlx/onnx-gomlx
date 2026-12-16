// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package microsoft

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	_ "github.com/gomlx/gomlx/backends/default"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/require"
)

// packBnb4Nibbles packs 4-bit codes high-nibble-first (byte[i] = (q[2i] << 4) | q[2i+1]).
func packBnb4Nibbles(codes []uint8) []uint8 {
	out := make([]uint8, (len(codes)+1)/2)
	for i, c := range codes {
		if i%2 == 0 {
			out[i/2] |= (c & 0x0F) << 4
		} else {
			out[i/2] |= c & 0x0F
		}
	}
	return out
}

func TestMatMulBnb4(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	m := &onnxgomlx.Model{}

	t.Run("nf4_aligned_fused_dynamic_batch", func(t *testing.T) {
		// K=16, N=2, block_size=16, quant_type=1 (NF4): row-aligned -> FusedQuantizedDense(QuantNF4, PackedDType=Uint4).
		codes := make([]uint8, 32)
		for i := range 16 {
			codes[i] = 15    // NF4[15] = +1.0
			codes[16+i] = 0  // NF4[0]  = -1.0
		}
		packedBytes := packBnb4Nibbles(codes)
		absmax := []float32{0.5, 2.0}

		var graphStr string
		exec := MustNewExec(backend, func(a *Node) *Node {
			g := a.Graph()
			b := Const(g, packedBytes)
			s := Const(g, absmax)
			node := &protos.NodeProto{
				Domain: onnxgomlx.DomainMicrosoft,
				OpType: "MatMulBnb4",
				Input:  []string{"a", "b", "absmax"},
				Output: []string{"y"},
				Attribute: []*protos.AttributeProto{
					intAttr("K", 16),
					intAttr("N", 2),
					intAttr("block_size", 16),
					intAttr("quant_type", 1),
				},
			}
			out := convertTestNode(m, g, node, map[string]*Node{"a": a, "b": b, "absmax": s})[0]
			graphStr = g.String()
			return out
		}).WithDynamicAxes([]string{"batch", ""})
		defer exec.Finalize()

		ones := make([]float32, 16)
		twos := make([]float32, 16)
		for i := range 16 {
			ones[i] = 1
			twos[i] = 2
		}
		got := exec.MustExec1([][]float32{ones, twos})
		defer got.FinalizeAll()
		require.Contains(t, graphStr, "FusedQuantizedDense")
		require.InDeltaSlice(t, []float32{8.0, -32.0}, got.Value().([][]float32)[0], 1e-4)
		require.InDeltaSlice(t, []float32{16.0, -64.0}, got.Value().([][]float32)[1], 1e-4)
	})

	t.Run("nf4_cross_row_blocks", func(t *testing.T) {
		// K=12, N=4, block_size=16, quant_type=1 (NF4): 48 elements -> 3 flat blocks crossing rows.
		codes := make([]uint8, 48)
		for i := range codes {
			codes[i] = 7 // NF4[7] = 0.0
		}
		codes[0] = 15  // (n=0, k=0), block 0 -> +2.0
		codes[1] = 0   // (n=0, k=1), block 0 -> -2.0
		codes[12] = 15 // (n=1, k=0), block 0 -> +2.0
		codes[16] = 15 // (n=1, k=4), block 1 -> +10.0
		codes[32] = 15 // (n=2, k=8), block 2 -> +100.0
		packedBytes := packBnb4Nibbles(codes)
		absmax := []float32{2.0, 10.0, 100.0}

		exec := MustNewExec(backend, func(a *Node) *Node {
			g := a.Graph()
			b := Const(g, packedBytes)
			s := Const(g, absmax)
			node := &protos.NodeProto{
				Domain: onnxgomlx.DomainMicrosoft,
				OpType: "MatMulBnb4",
				Input:  []string{"a", "b", "absmax"},
				Output: []string{"y"},
				Attribute: []*protos.AttributeProto{
					intAttr("K", 12),
					intAttr("N", 4),
					intAttr("block_size", 16),
					intAttr("quant_type", 1),
				},
			}
			return convertTestNode(m, g, node, map[string]*Node{"a": a, "b": b, "absmax": s})[0]
		})
		defer exec.Finalize()

		eye := make([][]float32, 12)
		for i := range 12 {
			eye[i] = make([]float32, 12)
			eye[i][i] = 1
		}
		got := exec.MustExec1(eye)
		defer got.FinalizeAll()
		vals := got.Value().([][]float32)
		require.InDelta(t, 2.0, vals[0][0], 1e-4)
		require.InDelta(t, -2.0, vals[1][0], 1e-4)
		require.InDelta(t, 2.0, vals[0][1], 1e-4)
		require.InDelta(t, 10.0, vals[4][1], 1e-4)
		require.InDelta(t, 100.0, vals[8][2], 1e-4)
	})

	t.Run("fp4_quant_type_0", func(t *testing.T) {
		// K=16, N=1, block_size=16, quant_type=0 (FP4): verify all 16 codes match bnbFP4LookupTable * scale.
		codes := make([]uint8, 16)
		for i := range 16 {
			codes[i] = uint8(i)
		}
		packedBytes := packBnb4Nibbles(codes)
		scale := float32(3.0)

		exec := MustNewExec(backend, func(a *Node) *Node {
			g := a.Graph()
			b := Const(g, packedBytes)
			s := Const(g, []float32{scale})
			node := &protos.NodeProto{
				Domain: onnxgomlx.DomainMicrosoft,
				OpType: "MatMulBnb4",
				Input:  []string{"a", "b", "absmax"},
				Output: []string{"y"},
				Attribute: []*protos.AttributeProto{
					intAttr("K", 16),
					intAttr("N", 1),
					intAttr("block_size", 16),
					intAttr("quant_type", 0),
				},
			}
			return convertTestNode(m, g, node, map[string]*Node{"a": a, "b": b, "absmax": s})[0]
		})
		defer exec.Finalize()

		eye := make([][]float32, 16)
		for i := range 16 {
			eye[i] = make([]float32, 16)
			eye[i][i] = 1
		}
		got := exec.MustExec1(eye)
		defer got.FinalizeAll()
		vals := got.Value().([][]float32)
		for i := range 16 {
			require.InDelta(t, bnbFP4LookupTable[i]*scale, vals[i][0], 1e-5, "fp4 code %d", i)
		}
	})

	// Ensure compute.NF4LookupTable matches our expectation (sanity check).
	require.Equal(t, float32(1.0), compute.NF4LookupTable[15])
}
