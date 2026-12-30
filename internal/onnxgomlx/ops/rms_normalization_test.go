// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/require"
)

func convertTestRMSNormalization(x, scale *Node, attrs ...*protos.AttributeProto) *Node {
	node := &protos.NodeProto{
		OpType: "RMSNormalization", Input: []string{"x", "scale"}, Output: []string{"y"}, Attribute: attrs,
	}
	return convertRMSNormalization(&onnxgomlx.OpContext{Model: &onnxgomlx.Model{}, Node: node, Inputs: []*Node{x, scale}})
}

// The expected values were generated with onnx.reference.ReferenceEvaluator (onnx, opset 23).
func TestRMSNormalization(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	x := [][][]float32{{{1, 2, 3}, {4, 5, 6}}, {{7, 8, 9}, {10, 11, 12}}}
	f16 := float16.FromFloat32
	bf16 := bfloat16.FromFloat32

	for _, tc := range []struct {
		name     string
		x, scale any
		attrs    []*protos.AttributeProto
		want     any
		delta    float64
	}{
		{
			name: "defaultAxis", x: x, scale: []float32{1, 2, 3},
			want: [][][]float32{
				{{0.46290955, 1.8516382, 4.166186}, {0.7895419, 1.9738548, 3.5529385}},
				{{0.870478, 1.9896638, 3.3575578}, {0.9065968, 1.9945129, 3.2637484}}},
		},
		{
			name: "multipleAxes", x: x, scale: [][]float32{{1, 2, 3}, {4, 5, 6}},
			attrs: []*protos.AttributeProto{intAttr("axis", 1)},
			want: [][][]float32{
				{{0.2567762, 1.0271049, 2.310986}, {4.1084194, 6.4194055, 9.243944}},
				{{0.7252166, 1.657638, 2.797264}, {4.144095, 5.6981306, 7.4593706}}},
		},
		{
			name: "scaleAlignedToTheRight", x: x, scale: []float32{1, 2, 3},
			attrs: []*protos.AttributeProto{intAttr("axis", 1)},
			want: [][][]float32{
				{{0.2567762, 1.0271049, 2.310986}, {1.0271049, 2.5677621, 4.621972}},
				{{0.7252166, 1.657638, 2.797264}, {1.0360237, 2.2792523, 3.7296853}}},
		},
		{
			name: "scaleWithUnitAxis", x: x, scale: [][]float32{{1}, {2}},
			attrs: []*protos.AttributeProto{intAttr("axis", 1)},
			want: [][][]float32{
				{{0.2567762, 0.5135524, 0.77032864}, {2.0542097, 2.5677621, 3.0813146}},
				{{0.7252166, 0.828819, 0.9324214}, {2.0720475, 2.2792523, 2.4864569}}},
		},
		{
			name: "scaleRankGreaterThanNormalizedAxes", x: x, scale: [][][]float32{{{1, 2, 3}}, {{4, 5, 6}}},
			want: [][][]float32{
				{{0.46290955, 1.8516382, 4.166186}, {0.7895419, 1.9738548, 3.5529385}},
				{{3.481912, 4.9741597, 6.7151155}, {3.6263871, 4.9862823, 6.527497}}},
		},
		{
			name: "negativeAxisAndScalarScale", x: x, scale: float32(2),
			attrs: []*protos.AttributeProto{intAttr("axis", -3)},
			want: [][][]float32{
				{{0.27174646, 0.5434929, 0.81523937}, {1.0869858, 1.3587322, 1.6304787}},
				{{1.9022251, 2.1739717, 2.445718}, {2.7174644, 2.9892108, 3.2609575}}},
		},
		{
			name: "epsilon", x: [][]float32{{0.1, 0.2}}, scale: []float32{1, 1},
			attrs: []*protos.AttributeProto{{Name: "epsilon", Type: protos.AttributeProto_FLOAT, F: 0.1}},
			want:  [][]float32{{0.28284273, 0.56568545}},
		},
		{
			name: "zeros", x: [][]float32{{0, 0}}, scale: []float32{1, 1},
			want: [][]float32{{0, 0}},
		},
		{
			// 300^2 overflows float16, so it only works if normalized in stash_type (float32).
			name: "float16", x: [][]float16.Float16{{f16(300), f16(400)}}, scale: []float16.Float16{f16(1), f16(2)},
			want: [][]float16.Float16{{f16(0.8486), f16(2.264)}},
		},
		{
			name: "bfloat16", x: [][]bfloat16.BFloat16{{bf16(300), bf16(400)}}, scale: []bfloat16.BFloat16{bf16(1), bf16(2)},
			want: [][]bfloat16.BFloat16{{bf16(0.8485), bf16(2.2627)}},
		},
		{
			// Mixed-dtype fused path: stash_type (float32) == scale dtype (float32).
			name: "outputHasDTypeOfScale", x: [][]float16.Float16{{f16(300), f16(400)}}, scale: []float32{1, 2},
			want: [][]float32{{0.8485281, 2.2627416}},
		},
		{
			name: "float64", x: [][]float64{{1, 2}}, scale: []float64{1, 1},
			want: [][]float64{{0.63245428, 1.26490855}},
		},
		{
			// Default stash_type is FLOAT (float32), but scale must stay float64 (1e100 overflows float32).
			name: "float64LargeScaleDefaultStashType", x: [][]float64{{1, 2}}, scale: []float64{1e100, 2e100},
			want:  [][]float64{{6.3245427608489988e99, 2.5298171043395995e100}},
			delta: 1e95,
		},
		{
			// Default stash_type is FLOAT (float32), but scale must keep float64 precision.
			name: "float64PreciseScaleDefaultStashType", x: [][]float64{{1, 2}}, scale: []float64{1.0 + 1e-10, 1.0 + 2e-10},
			want:  [][]float64{{0.63245427614814531, 1.2649085524227814}},
			delta: 1e-12,
		},
		{
			// (3e20)^2 overflows float32, so it only works when stash_type=DOUBLE is respected.
			name: "float64StashTypeDouble", x: [][]float64{{3e20, 4e20}}, scale: []float64{1, 2},
			attrs: []*protos.AttributeProto{intAttr("stash_type", int(protos.TensorProto_DOUBLE))},
			want:  [][]float64{{0.84852813742385702, 2.2627416997969521}},
			delta: 1e-12,
		},
		{
			// stash_type=FLOAT16 computes stage 1 in float16, but scale (1e5 > float16 max) must stay float32.
			name: "float32StashTypeFloat16", x: [][]float32{{1, 2}}, scale: []float32{1e5, 2e5},
			attrs: []*protos.AttributeProto{intAttr("stash_type", int(protos.TensorProto_FLOAT16))},
			want:  [][]float32{{63232.421875, 252929.6875}},
			delta: 1e2,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			exec := MustNewExec(backend, func(x, scale *Node) *Node {
				return convertTestRMSNormalization(x, scale, tc.attrs...)
			})
			defer exec.Finalize()
			got := exec.MustExec1(tc.x, tc.scale)
			defer got.FinalizeAll()
			delta := tc.delta
			if delta == 0 {
				switch got.DType() {
				case dtypes.Float16:
					delta = 2e-3
				case dtypes.BFloat16:
					delta = 2e-2
				default:
					delta = 1e-5
				}
			}
			want, err := tensors.FromAnyValue(tc.want)
			require.NoError(t, err)
			defer want.FinalizeAll()
			require.Equal(t, want.Shape(), got.Shape())
			require.Truef(t, want.InDelta(got, delta), "want %s, got %s", want, got)
		})
	}

	t.Run("dynamicShapes", func(t *testing.T) {
		for _, tc := range []struct {
			name  string
			scale any
			want  [][]float32
		}{
			{name: "scaleMatchesAxis", scale: []float32{1, 2, 3}, want: [][]float32{{0.46290955, 1.8516382, 4.166186}, {0.7895419, 1.9738548, 3.5529385}}},
			{name: "scalarScale", scale: float32(1), want: [][]float32{{0.46290955, 0.9258191, 1.3887287}, {0.7895419, 0.9869274, 1.1843128}}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				exec := MustNewExec(backend, func(x, scale *Node) *Node {
					out := convertTestRMSNormalization(x, scale)
					require.Equal(t, "batch", out.Shape().AxisName(0))
					return out
				}).WithDynamicAxes([]string{"batch", ""}, nil)
				defer exec.Finalize()
				input := [][]float32{{1, 2, 3}, {4, 5, 6}}
				for batchSize := 1; batchSize <= 2; batchSize++ {
					got := exec.MustExec1(input[:batchSize], tc.scale)
					want := tensors.FromValue(tc.want[:batchSize])
					require.Truef(t, want.InDelta(got, 1e-5), "want %s, got %s", want, got)
					got.FinalizeAll()
					want.FinalizeAll()
				}
			})
		}
	})

	t.Run("invalid", func(t *testing.T) {
		for _, tc := range []struct {
			name, message string
			x, scale      any
			attrs         []*protos.AttributeProto
		}{
			{name: "axis", message: "out of range", x: x, scale: []float32{1, 1, 1}, attrs: []*protos.AttributeProto{intAttr("axis", 3)}},
			{name: "scalarX", message: "out of range", x: float32(1), scale: float32(1)},
			{name: "nonFloatX", message: "X must be a float", x: [][]int32{{1, 2}}, scale: []float32{1, 1}},
			{name: "nonFloatScale", message: "scale must be a float", x: [][]float32{{1, 2}}, scale: []int32{1, 1}},
			{name: "stashType", message: "stash_type must be a float", x: x, scale: []float32{1, 1, 1},
				attrs: []*protos.AttributeProto{intAttr("stash_type", int(protos.TensorProto_INT32))}},
			{name: "scaleDimension", message: "cannot be broadcast", x: x, scale: []float32{1, 1}},
			{name: "scaleRank", message: "cannot be broadcast", x: x, scale: [][][][]float32{{{{1}}}}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				exec := MustNewExec(backend, func(x, scale *Node) *Node {
					return convertTestRMSNormalization(x, scale, tc.attrs...)
				})
				defer exec.Finalize()
				_, err := exec.Exec1(tc.x, tc.scale)
				require.ErrorContains(t, err, tc.message)
			})
		}
	})

	t.Run("inferShape", func(t *testing.T) {
		node := &protos.NodeProto{OpType: "RMSNormalization", Input: []string{"x", "scale"}}
		inputs := map[string]shapes.Shape{
			"x":     shapes.Make(dtypes.Float16, 2, 3),
			"scale": shapes.Make(dtypes.Float32, 3),
		}
		got := inferRMSNormalizationShape(nil, node, "y", func(name string) shapes.Shape { return inputs[name] })
		require.Equal(t, shapes.Make(dtypes.Float32, 2, 3), got)

		gotUnknownScale := inferRMSNormalizationShape(nil, node, "y", func(name string) shapes.Shape {
			if name == "x" {
				return inputs["x"]
			}
			return shapes.Shape{}
		})
		require.Equal(t, shapes.Shape{DType: dtypes.InvalidDType, Dimensions: []int{2, 3}}, gotUnknownScale)

		missingScaleNode := &protos.NodeProto{OpType: "RMSNormalization", Input: []string{"x"}}
		require.True(t, onnxgomlx.IsShapeUnknown(
			inferRMSNormalizationShape(nil, missingScaleNode, "y", func(name string) shapes.Shape { return inputs[name] }),
		))
	})
}
