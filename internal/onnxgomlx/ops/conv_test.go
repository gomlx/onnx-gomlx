// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/require"
)

func TestConvAutoPad(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	tests := []struct {
		name    string
		autoPad string
		stride  int64
		input   []float32
		want    []float32
	}{
		{
			name:    "VALID stride 1",
			autoPad: "VALID",
			stride:  1,
			input:   []float32{1, 2, 3, 4},
			want:    []float32{21, 32, 43},
		},
		{
			name:    "SAME_UPPER stride 1",
			autoPad: "SAME_UPPER",
			stride:  1,
			input:   []float32{1, 2, 3, 4},
			want:    []float32{21, 32, 43, 4},
		},
		{
			name:    "SAME_LOWER stride 1",
			autoPad: "SAME_LOWER",
			stride:  1,
			input:   []float32{1, 2, 3, 4},
			want:    []float32{10, 21, 32, 43},
		},
		{
			name:    "SAME_UPPER stride 2",
			autoPad: "SAME_UPPER",
			stride:  2,
			input:   []float32{1, 2, 3, 4, 5},
			want:    []float32{21, 43, 5},
		},
		{
			name:    "SAME_LOWER stride 2",
			autoPad: "SAME_LOWER",
			stride:  2,
			input:   []float32{1, 2, 3, 4, 5},
			want:    []float32{10, 32, 54},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			exec := MustNewExec(backend, func(x *Node) *Node {
				w := Const(x.Graph(), [][][]float32{{{1, 10}}})
				node := &protos.NodeProto{
					OpType: "Conv",
					Attribute: []*protos.AttributeProto{
						{Name: "auto_pad", Type: protos.AttributeProto_STRING, S: []byte(tc.autoPad)},
						{Name: "strides", Type: protos.AttributeProto_INTS, Ints: []int64{tc.stride}},
						{Name: "kernel_shape", Type: protos.AttributeProto_INTS, Ints: []int64{2}},
					},
				}
				return convertConv(&onnxgomlx.OpContext{Node: node, Inputs: []*Node{x, w}})
			})
			defer exec.Finalize()

			got := exec.MustExec1([][][]float32{{tc.input}})
			defer got.FinalizeAll()
			require.InDeltaSlice(t, tc.want, got.Value().([][][]float32)[0][0], 1e-5)
		})
	}

	t.Run("SAME_UPPER stride 1 dynamic spatial", func(t *testing.T) {
		exec := MustNewExec(backend, func(x *Node) *Node {
			w := Const(x.Graph(), [][][]float32{{{1, 10}}})
			node := &protos.NodeProto{
				OpType: "Conv",
				Attribute: []*protos.AttributeProto{
					{Name: "auto_pad", Type: protos.AttributeProto_STRING, S: []byte("SAME_UPPER")},
					{Name: "strides", Type: protos.AttributeProto_INTS, Ints: []int64{1}},
					{Name: "kernel_shape", Type: protos.AttributeProto_INTS, Ints: []int64{2}},
				},
			}
			return convertConv(&onnxgomlx.OpContext{Node: node, Inputs: []*Node{x, w}})
		}).WithDynamicAxes([]string{"batch", "", "w"})
		defer exec.Finalize()

		got1 := exec.MustExec1([][][]float32{{{1, 2, 3, 4}}})
		defer got1.FinalizeAll()
		require.InDeltaSlice(t, []float32{21, 32, 43, 4}, got1.Value().([][][]float32)[0][0], 1e-5)

		got2 := exec.MustExec1([][][]float32{{{1, 2, 3}}, {{4, 5, 6}}})
		defer got2.FinalizeAll()
		vals := got2.Value().([][][]float32)
		require.InDeltaSlice(t, []float32{21, 32, 3}, vals[0][0], 1e-5)
		require.InDeltaSlice(t, []float32{54, 65, 6}, vals[1][0], 1e-5)
	})
}
