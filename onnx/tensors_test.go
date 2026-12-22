// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnx_test

import (
	"testing"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/onnx-gomlx/onnx"
	"github.com/stretchr/testify/assert"
)

func TestFilterLikeWeights(t *testing.T) {
	cases := []struct {
		name string
		info onnx.TensorInfo
		want bool
	}{
		{
			name: "Float32ConvWeight",
			info: onnx.TensorInfo{Name: "conv.w", Shape: shapes.Make(dtypes.Float32, 64, 3, 3, 3), ConsumerOps: []string{"Conv"}},
			want: true,
		},
		{
			name: "SmallFloat32Bias",
			info: onnx.TensorInfo{Name: "linear_6.b_0", Shape: shapes.Make(dtypes.Float32, 8), ConsumerOps: []string{"Loop", "Add"}},
			want: true,
		},
		{
			name: "Float16AndBFloat16",
			info: onnx.TensorInfo{Name: "w_bf16", Shape: shapes.Make(dtypes.BFloat16, 16, 16), ConsumerOps: []string{"MatMul"}},
			want: true,
		},
		{
			name: "PositionalEmbeddingFedToSlice",
			info: onnx.TensorInfo{Name: "pos_emb", Shape: shapes.Make(dtypes.Float32, 1, 512, 768), ConsumerOps: []string{"Slice"}},
			want: true,
		},
		{
			name: "Rank0FloatScalar",
			info: onnx.TensorInfo{Name: "gelu_half", Shape: shapes.Make(dtypes.Float32), ConsumerOps: []string{"Mul"}},
			want: false,
		},
		{
			name: "SingleElement1DFloatScalar",
			info: onnx.TensorInfo{Name: "helper.constant.126", Shape: shapes.Make(dtypes.Float32, 1), ConsumerOps: []string{"Add"}},
			want: false,
		},
		{
			name: "EmptyFloatTensor",
			info: onnx.TensorInfo{Name: "resize_roi", Shape: shapes.Make(dtypes.Float32, 0), ConsumerOps: []string{"Resize"}},
			want: false,
		},
		{
			name: "OneHotFloatValues",
			info: onnx.TensorInfo{Name: "helper.constant.78", Shape: shapes.Make(dtypes.Float32, 2), ConsumerOps: []string{"OneHot"}},
			want: false,
		},
		{
			name: "ResizeScales",
			info: onnx.TensorInfo{Name: "scales", Shape: shapes.Make(dtypes.Float32, 4), ConsumerOps: []string{"Resize"}},
			want: false,
		},
		{
			name: "MixedStructuralAndCompute",
			info: onnx.TensorInfo{Name: "shared", Shape: shapes.Make(dtypes.Float32, 4), ConsumerOps: []string{"OneHot", "Add"}},
			want: true,
		},
		{
			name: "QuantizedUint8Weight",
			info: onnx.TensorInfo{Name: "q_w", Shape: shapes.Make(dtypes.Uint8, 64, 32), ConsumerOps: []string{"MatMulNBits"}},
			want: true,
		},
		{
			name: "QuantizedInt8Weight",
			info: onnx.TensorInfo{Name: "q_w8", Shape: shapes.Make(dtypes.Int8, 64, 64), ConsumerOps: []string{"MatMulInteger"}},
			want: true,
		},
		{
			name: "QuantizedInt32Bias",
			info: onnx.TensorInfo{Name: "q_bias", Shape: shapes.Make(dtypes.Int32, 64), ConsumerOps: []string{"QLinearConv"}},
			want: true,
		},
		{
			name: "NonQuantizedInt32",
			info: onnx.TensorInfo{Name: "indices", Shape: shapes.Make(dtypes.Int32, 16), ConsumerOps: []string{"Gather"}},
			want: false,
		},
		{
			name: "Int64PositionIDs",
			info: onnx.TensorInfo{Name: "position_ids", Shape: shapes.Make(dtypes.Int64, 1, 512), ConsumerOps: []string{"Slice"}},
			want: false,
		},
		{
			name: "BoolTensor",
			info: onnx.TensorInfo{Name: "mask", Shape: shapes.Make(dtypes.Bool, 4, 4), ConsumerOps: []string{"Where"}},
			want: false,
		},
		{
			name: "InvalidShape",
			info: onnx.TensorInfo{Name: "str_const", Shape: shapes.Shape{}},
			want: false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, onnx.FilterLikeWeights(tc.info))
		})
	}
}
