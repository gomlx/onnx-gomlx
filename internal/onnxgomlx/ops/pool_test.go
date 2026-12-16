// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/require"
)

func TestPoolDefaultStrides(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	tests := []struct {
		name    string
		convert onnxgomlx.OpConverter
		stride  []int64
		want    []float32
	}{
		{name: "average omitted", convert: convertAveragePool, want: []float32{1.5, 2.5, 3.5, 4.5}},
		{name: "max omitted", convert: convertMaxPool, want: []float32{2, 3, 4, 5}},
		{name: "average explicit one", convert: convertAveragePool, stride: []int64{1}, want: []float32{1.5, 2.5, 3.5, 4.5}},
		{name: "max explicit one", convert: convertMaxPool, stride: []int64{1}, want: []float32{2, 3, 4, 5}},
		{name: "average explicit two", convert: convertAveragePool, stride: []int64{2}, want: []float32{1.5, 3.5}},
		{name: "max explicit two", convert: convertMaxPool, stride: []int64{2}, want: []float32{2, 4}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			exec := MustNewExec(backend, func(x *Node) *Node {
				node := &protos.NodeProto{Attribute: []*protos.AttributeProto{{Name: "kernel_shape", Type: protos.AttributeProto_INTS, Ints: []int64{2}}}}
				if test.stride != nil {
					node.Attribute = append(node.Attribute, &protos.AttributeProto{Name: "strides", Type: protos.AttributeProto_INTS, Ints: test.stride})
				}
				return test.convert(&onnxgomlx.OpContext{Node: node, Inputs: []*Node{x}})
			})
			defer exec.Finalize()
			got := exec.MustExec1([][][]float32{{{1, 2, 3, 4, 5}}})
			defer got.FinalizeAll()
			require.Equal(t, [][][]float32{{test.want}}, got.Value())
		})
	}
}

func TestAveragePoolRejectsNonUnitDilation(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	exec := MustNewExec(backend, func(x *Node) *Node {
		node := &protos.NodeProto{Attribute: []*protos.AttributeProto{
			{Name: "kernel_shape", Type: protos.AttributeProto_INTS, Ints: []int64{2}},
			{Name: "strides", Type: protos.AttributeProto_INTS, Ints: []int64{1}},
			{Name: "dilations", Type: protos.AttributeProto_INTS, Ints: []int64{2}},
		}}
		return convertAveragePool(&onnxgomlx.OpContext{Node: node, Inputs: []*Node{x}})
	})
	defer exec.Finalize()
	err = exceptions.TryCatch[error](func() {
		got := exec.MustExec1([][][]float32{{{1, 2, 3, 4, 5}}})
		defer got.FinalizeAll()
	})
	require.ErrorContains(t, err, "dilations")
}

func TestMaxPoolWindowDilation(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	exec := MustNewExec(backend, func(x *Node) *Node {
		node := &protos.NodeProto{Attribute: []*protos.AttributeProto{
			{Name: "kernel_shape", Type: protos.AttributeProto_INTS, Ints: []int64{2, 2}},
			{Name: "strides", Type: protos.AttributeProto_INTS, Ints: []int64{1, 1}},
			{Name: "dilations", Type: protos.AttributeProto_INTS, Ints: []int64{2, 2}},
		}}
		return convertMaxPool(&onnxgomlx.OpContext{Node: node, Inputs: []*Node{x}})
	}).WithDynamicAxes([]string{"batch", "", "", ""})
	defer exec.Finalize()

	input := [][][][]float32{{{{
		1, 2, 3, 4,
	}, {
		5, 6, 7, 8,
	}, {
		9, 10, 11, 12,
	}, {
		13, 14, 15, 16,
	}}}}
	got := exec.MustExec1(input)
	defer got.FinalizeAll()
	require.Equal(t, [][][][]float32{{{{11, 12}, {15, 16}}}}, got.Value())
}

func TestGlobalAveragePoolDynamic(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	exec := MustNewExec(backend, func(x *Node) *Node {
		return convertGlobalAveragePool(&onnxgomlx.OpContext{
			Node:   &protos.NodeProto{OpType: "GlobalAveragePool"},
			Inputs: []*Node{x},
		})
	}).WithDynamicAxes([]string{"batch", "", "h", "w"})
	defer exec.Finalize()

	got1 := exec.MustExec1([][][][]float32{{{{1, 3}, {5, 7}}}})
	defer got1.FinalizeAll()
	require.InDeltaSlice(t, []float32{4}, got1.Value().([][][][]float32)[0][0][0], 1e-6)

	got2 := exec.MustExec1([][][][]float32{{{{2, 4, 6}}}, {{{10, 20, 30}}}})
	defer got2.FinalizeAll()
	vals := got2.Value().([][][][]float32)
	require.InDelta(t, 4.0, vals[0][0][0][0], 1e-6)
	require.InDelta(t, 20.0, vals[1][0][0][0], 1e-6)
}

func TestPoolAutoPadAndCeilMode(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	tests := []struct {
		name     string
		convert  onnxgomlx.OpConverter
		autoPad  string
		ceilMode int64
		stride   int64
		pads     []int64
		input    []float32
		want     []float32
	}{
		{
			name:    "MaxPool SAME_UPPER stride 1",
			convert: convertMaxPool,
			autoPad: "SAME_UPPER",
			stride:  1,
			input:   []float32{-5, -2, -8, -1},
			want:    []float32{-2, -2, -1, -1},
		},
		{
			name:    "MaxPool SAME_LOWER stride 1",
			convert: convertMaxPool,
			autoPad: "SAME_LOWER",
			stride:  1,
			input:   []float32{-5, -2, -8, -1},
			want:    []float32{-5, -2, -2, -1},
		},
		{
			name:    "MaxPool VALID stride 2",
			convert: convertMaxPool,
			autoPad: "VALID",
			stride:  2,
			input:   []float32{1, 2, 3, 4},
			want:    []float32{2, 4},
		},
		{
			name:     "MaxPool ceil_mode stride 2 odd input",
			convert:  convertMaxPool,
			ceilMode: 1,
			stride:   2,
			input:    []float32{1, 2, 3, 4, 5},
			want:     []float32{2, 4, 5},
		},
		{
			name:     "MaxPool ceil_mode stride 2 negative values",
			convert:  convertMaxPool,
			ceilMode: 1,
			stride:   2,
			input:    []float32{-10, -20, -30, -40, -50},
			want:     []float32{-10, -30, -50},
		},
		{
			name:     "MaxPool ceil_mode clamps trailing pad-only window",
			convert:  convertMaxPool,
			ceilMode: 1,
			stride:   2,
			pads:     []int64{1, 1},
			input:    []float32{1, 2, 3},
			want:     []float32{1, 3},
		},
		{
			name:    "AveragePool SAME_UPPER stride 1",
			convert: convertAveragePool,
			autoPad: "SAME_UPPER",
			stride:  1,
			input:   []float32{1, 2, 3, 4},
			want:    []float32{1.5, 2.5, 3.5, 4.0},
		},
		{
			name:    "AveragePool SAME_LOWER stride 1",
			convert: convertAveragePool,
			autoPad: "SAME_LOWER",
			stride:  1,
			input:   []float32{1, 2, 3, 4},
			want:    []float32{1.0, 1.5, 2.5, 3.5},
		},
		{
			name:     "AveragePool ceil_mode stride 2 odd input",
			convert:  convertAveragePool,
			ceilMode: 1,
			stride:   2,
			input:    []float32{1, 2, 3, 4, 5},
			want:     []float32{1.5, 3.5, 5.0},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			exec := MustNewExec(backend, func(x *Node) *Node {
				attrs := []*protos.AttributeProto{
					{Name: "kernel_shape", Type: protos.AttributeProto_INTS, Ints: []int64{2}},
					{Name: "strides", Type: protos.AttributeProto_INTS, Ints: []int64{tc.stride}},
				}
				if tc.autoPad != "" {
					attrs = append(attrs, &protos.AttributeProto{Name: "auto_pad", Type: protos.AttributeProto_STRING, S: []byte(tc.autoPad)})
				}
				if tc.ceilMode != 0 {
					attrs = append(attrs, &protos.AttributeProto{Name: "ceil_mode", Type: protos.AttributeProto_INT, I: tc.ceilMode})
				}
				if tc.pads != nil {
					attrs = append(attrs, &protos.AttributeProto{Name: "pads", Type: protos.AttributeProto_INTS, Ints: tc.pads})
				}
				return tc.convert(&onnxgomlx.OpContext{
					Node:   &protos.NodeProto{Attribute: attrs},
					Inputs: []*Node{x},
				})
			})
			defer exec.Finalize()

			got := exec.MustExec1([][][]float32{{tc.input}})
			defer got.FinalizeAll()
			require.InDeltaSlice(t, tc.want, got.Value().([][][]float32)[0][0], 1e-5)
		})
	}

	t.Run("MaxPool SAME_UPPER and ceil_mode stride 1 dynamic batch", func(t *testing.T) {
		exec := MustNewExec(backend, func(x *Node) *Node {
			node := &protos.NodeProto{
				Attribute: []*protos.AttributeProto{
					{Name: "kernel_shape", Type: protos.AttributeProto_INTS, Ints: []int64{2}},
					{Name: "strides", Type: protos.AttributeProto_INTS, Ints: []int64{1}},
					{Name: "auto_pad", Type: protos.AttributeProto_STRING, S: []byte("SAME_UPPER")},
					{Name: "ceil_mode", Type: protos.AttributeProto_INT, I: 1},
				},
			}
			return convertMaxPool(&onnxgomlx.OpContext{Node: node, Inputs: []*Node{x}})
		}).WithDynamicAxes([]string{"batch", "", ""})
		defer exec.Finalize()

		got1 := exec.MustExec1([][][]float32{{{1, 5, 2, 4}}})
		defer got1.FinalizeAll()
		require.Equal(t, []float32{5, 5, 4, 4}, got1.Value().([][][]float32)[0][0])

		got2 := exec.MustExec1([][][]float32{{{1, 5, 2, 4}}, {{9, 3, 7, 1}}})
		defer got2.FinalizeAll()
		vals := got2.Value().([][][]float32)
		require.Equal(t, []float32{5, 5, 4, 4}, vals[0][0])
		require.Equal(t, []float32{9, 7, 7, 1}, vals[1][0])
	})
}

func TestGlobalAveragePoolDynamicBatchUsesMeanPool(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	usedReduceWindow := false
	exec := MustNewExec(backend, func(x *Node) *Node {
		out := convertGlobalAveragePool(&onnxgomlx.OpContext{
			Node:   &protos.NodeProto{OpType: "GlobalAveragePool"},
			Inputs: []*Node{x},
		})
		for _, n := range x.Graph().Nodes() {
			if n.Type() == NodeTypeReduceWindow {
				usedReduceWindow = true
			}
		}
		return out
	}).WithDynamicAxes([]string{"batch", "", "", ""})
	defer exec.Finalize()

	got := exec.MustExec1([][][][]float32{
		{{{1, 2}, {3, 4}}},
		{{{10, 20}, {30, 40}}},
	})
	defer got.FinalizeAll()
	require.True(t, usedReduceWindow, "GlobalAveragePool with dynamic batch and static spatial dims should use MeanPool/ReduceWindow")
	require.InDeltaSlice(t, []float32{2.5}, got.Value().([][][][]float32)[0][0][0], 1e-5)
	require.InDeltaSlice(t, []float32{25.0}, got.Value().([][][][]float32)[1][0][0], 1e-5)
}
