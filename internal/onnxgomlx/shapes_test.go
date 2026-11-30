// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxgomlx_test

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	_ "github.com/gomlx/onnx-gomlx/internal/onnxgomlx/all"
	"github.com/stretchr/testify/require"
)

func makeTestValueInfo(name string, elemType protos.TensorProto_DataType, dims []int64) *protos.ValueInfoProto {
	shapeDims := make([]*protos.TensorShapeProto_Dimension, len(dims))
	for i, d := range dims {
		if d < 0 {
			shapeDims[i] = &protos.TensorShapeProto_Dimension{
				Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "dyn"},
			}
		} else {
			shapeDims[i] = &protos.TensorShapeProto_Dimension{
				Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: d},
			}
		}
	}
	return &protos.ValueInfoProto{
		Name: name,
		Type: &protos.TypeProto{
			Value: &protos.TypeProto_TensorType{
				TensorType: &protos.TypeProto_Tensor{
					ElemType: int32(elemType),
					Shape:    &protos.TensorShapeProto{Dim: shapeDims},
				},
			},
		},
	}
}

func TestInferShapeForMatMulAndMatMulInteger(t *testing.T) {
	tests := []struct {
		name     string
		opType   string
		aType    protos.TensorProto_DataType
		bType    protos.TensorProto_DataType
		aDims    []int64
		bDims    []int64
		wantDims []int
		wantType dtypes.DType
	}{
		{
			name:     "MatMul 1D x 1D",
			opType:   "MatMul",
			aType:    protos.TensorProto_FLOAT,
			bType:    protos.TensorProto_FLOAT,
			aDims:    []int64{4},
			bDims:    []int64{4},
			wantDims: []int{},
			wantType: dtypes.Float32,
		},
		{
			name:     "MatMul 1D x 3D",
			opType:   "MatMul",
			aType:    protos.TensorProto_FLOAT,
			bType:    protos.TensorProto_FLOAT,
			aDims:    []int64{4},
			bDims:    []int64{2, 4, 5},
			wantDims: []int{2, 5},
			wantType: dtypes.Float32,
		},
		{
			name:     "MatMul 3D x 1D",
			opType:   "MatMul",
			aType:    protos.TensorProto_FLOAT,
			bType:    protos.TensorProto_FLOAT,
			aDims:    []int64{2, 3, 4},
			bDims:    []int64{4},
			wantDims: []int{2, 3},
			wantType: dtypes.Float32,
		},
		{
			name:     "MatMul 4D x 4D attention",
			opType:   "MatMul",
			aType:    protos.TensorProto_FLOAT,
			bType:    protos.TensorProto_FLOAT,
			aDims:    []int64{-1, 8, -1, 64},
			bDims:    []int64{-1, 8, 64, -1},
			wantDims: []int{shapes.DynamicDim, 8, shapes.DynamicDim, shapes.DynamicDim},
			wantType: dtypes.Float32,
		},
		{
			name:     "MatMul broadcast batch static and dynamic",
			opType:   "MatMul",
			aType:    protos.TensorProto_FLOAT,
			bType:    protos.TensorProto_FLOAT,
			aDims:    []int64{-1, 1, 3, 4},
			bDims:    []int64{2, 5, 4, 6},
			wantDims: []int{2, 5, 3, 6},
			wantType: dtypes.Float32,
		},
		{
			name:     "MatMul contracting mismatch",
			opType:   "MatMul",
			aType:    protos.TensorProto_FLOAT,
			bType:    protos.TensorProto_FLOAT,
			aDims:    []int64{2, 3},
			bDims:    []int64{4, 5},
			wantDims: nil,
		},
		{
			name:     "MatMul scalar rejected",
			opType:   "MatMul",
			aType:    protos.TensorProto_FLOAT,
			bType:    protos.TensorProto_FLOAT,
			aDims:    []int64{},
			bDims:    []int64{4},
			wantDims: nil,
		},
		{
			name:     "MatMulInteger 4D x 4D yields Int32",
			opType:   "MatMulInteger",
			aType:    protos.TensorProto_UINT8,
			bType:    protos.TensorProto_UINT8,
			aDims:    []int64{1, 4, 8, 16},
			bDims:    []int64{1, 4, 16, 8},
			wantDims: []int{1, 4, 8, 8},
			wantType: dtypes.Int32,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			graph := &protos.GraphProto{
				Input: []*protos.ValueInfoProto{
					makeTestValueInfo("A", tc.aType, tc.aDims),
					makeTestValueInfo("B", tc.bType, tc.bDims),
				},
				Node: []*protos.NodeProto{
					{OpType: tc.opType, Input: []string{"A", "B"}, Output: []string{"Y"}},
				},
			}
			m := &onnxgomlx.Model{Proto: protos.ModelProto{Graph: graph}}
			require.NoError(t, m.RebuildGraphIndex())
			got := m.InferShapeForName("Y")
			if tc.wantDims == nil {
				require.Nil(t, got.Dimensions)
				return
			}
			require.Equal(t, tc.wantType, got.DType)
			require.Equal(t, tc.wantDims, got.Dimensions)
		})
	}
}

func TestInferShapeThroughDynamicQuantizeLinearAndMatMulInteger(t *testing.T) {
	graph := &protos.GraphProto{
		Input: []*protos.ValueInfoProto{
			makeTestValueInfo("Q", protos.TensorProto_FLOAT, []int64{1, 2, 4, 8}),
			makeTestValueInfo("K", protos.TensorProto_FLOAT, []int64{1, 2, 4, 8}),
		},
		Node: []*protos.NodeProto{
			{OpType: "DynamicQuantizeLinear", Input: []string{"Q"}, Output: []string{"Q_u8", "Q_scale", "Q_zp"}},
			{OpType: "DynamicQuantizeLinear", Input: []string{"K"}, Output: []string{"K_u8", "K_scale", "K_zp"}},
			{
				OpType: "Transpose", Input: []string{"K_u8"}, Output: []string{"K_u8_T"},
				Attribute: []*protos.AttributeProto{{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 1, 3, 2}}},
			},
			{OpType: "MatMulInteger", Input: []string{"Q_u8", "K_u8_T", "Q_zp", "K_zp"}, Output: []string{"qk_i32"}},
			{
				OpType: "Cast", Input: []string{"qk_i32"}, Output: []string{"qk_f32"},
				Attribute: []*protos.AttributeProto{{Name: "to", Type: protos.AttributeProto_INT, I: int64(protos.TensorProto_FLOAT)}},
			},
		},
	}
	m := &onnxgomlx.Model{Proto: protos.ModelProto{Graph: graph}}
	require.NoError(t, m.RebuildGraphIndex())

	require.Equal(t, shapes.Shape{DType: dtypes.Uint8, Dimensions: []int{1, 2, 4, 8}}, m.InferShapeForName("Q_u8"))
	require.Equal(t, shapes.Shape{DType: dtypes.Float32, Dimensions: []int{}}, m.InferShapeForName("Q_scale"))
	require.Equal(t, shapes.Shape{DType: dtypes.Uint8, Dimensions: []int{}}, m.InferShapeForName("Q_zp"))
	require.Equal(t, shapes.Shape{DType: dtypes.Int32, Dimensions: []int{1, 2, 4, 4}}, m.InferShapeForName("qk_i32"))
	require.Equal(t, shapes.Shape{DType: dtypes.Float32, Dimensions: []int{1, 2, 4, 4}}, m.InferShapeForName("qk_f32"))
}
