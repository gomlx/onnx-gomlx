// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxgomlx_test

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	_ "github.com/gomlx/onnx-gomlx/internal/onnxgomlx/all"
	"github.com/gomlx/onnx-gomlx/onnx"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
)

func TestVariablesToScope(t *testing.T) {
	t.Run("TrainableByDType", func(t *testing.T) {
		mp := &protos.ModelProto{
			IrVersion: 8,
			OpsetImport: []*protos.OperatorSetIdProto{
				{Domain: "", Version: 17},
			},
			Graph: &protos.GraphProto{
				Name: "trainable_dtypes",
				Input: []*protos.ValueInfoProto{
					{
						Name: "x",
						Type: &protos.TypeProto{
							Value: &protos.TypeProto_TensorType{
								TensorType: &protos.TypeProto_Tensor{
									ElemType: int32(protos.TensorProto_FLOAT),
									Shape: &protos.TensorShapeProto{
										Dim: []*protos.TensorShapeProto_Dimension{
											{Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: 2}},
										},
									},
								},
							},
						},
					},
				},
				Output: []*protos.ValueInfoProto{
					{
						Name: "y",
						Type: &protos.TypeProto{
							Value: &protos.TypeProto_TensorType{
								TensorType: &protos.TypeProto_Tensor{
									ElemType: int32(protos.TensorProto_FLOAT),
									Shape: &protos.TensorShapeProto{
										Dim: []*protos.TensorShapeProto_Dimension{
											{Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: 2}},
										},
									},
								},
							},
						},
					},
				},
				Initializer: []*protos.TensorProto{
					{
						Name:      "w_f32",
						Dims:      []int64{2},
						DataType:  int32(protos.TensorProto_FLOAT),
						FloatData: []float32{1.0, 2.0},
					},
					{
						Name:       "w_f64",
						Dims:       []int64{2},
						DataType:   int32(protos.TensorProto_DOUBLE),
						DoubleData: []float64{1.0, 2.0},
					},
					{
						Name:     "w_f16",
						Dims:     []int64{2},
						DataType: int32(protos.TensorProto_FLOAT16),
						RawData:  []byte{0x00, 0x3c, 0x00, 0x40},
					},
					{
						Name:     "w_bf16",
						Dims:     []int64{2},
						DataType: int32(protos.TensorProto_BFLOAT16),
						RawData:  []byte{0x80, 0x3f, 0x00, 0x40},
					},
					{
						Name:     "w_c64",
						Dims:     []int64{1},
						DataType: int32(protos.TensorProto_COMPLEX64),
						RawData:  make([]byte, 8),
					},
					{
						Name:     "w_quant_int8",
						Dims:     []int64{2},
						DataType: int32(protos.TensorProto_INT8),
						RawData:  []byte{1, 2},
					},
					{
						Name:     "w_quant_uint8",
						Dims:     []int64{2},
						DataType: int32(protos.TensorProto_UINT8),
						RawData:  []byte{3, 4},
					},
					{
						Name:      "shape_int64",
						Dims:      []int64{2},
						DataType:  int32(protos.TensorProto_INT64),
						Int64Data: []int64{1, 2},
					},
					{
						Name:      "idx_int32",
						Dims:      []int64{1},
						DataType:  int32(protos.TensorProto_INT32),
						Int32Data: []int32{0},
					},
					{
						Name:      "flag_bool",
						Dims:      []int64{1},
						DataType:  int32(protos.TensorProto_BOOL),
						Int32Data: []int32{1},
					},
				},
				Node: []*protos.NodeProto{
					{
						OpType: "Add",
						Input:  []string{"x", "w_f32"},
						Output: []string{"y"},
					},
				},
			},
		}

		raw, err := proto.Marshal(mp)
		require.NoError(t, err)

		m, err := onnxgomlx.Parse(raw)
		require.NoError(t, err)

		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))

		onnxScope := store.RootScope().At(onnx.ModelScope)
		expectedTrainable := map[string]bool{
			"w_f32":         true,
			"w_f64":         true,
			"w_f16":         true,
			"w_bf16":        true,
			"w_c64":         true,
			"w_quant_int8":  false,
			"w_quant_uint8": false,
			"shape_int64":   false,
			"idx_int32":     false,
			"flag_bool":     false,
		}
		for name, wantTrainable := range expectedTrainable {
			v := onnxScope.GetVariable(name)
			require.NotNil(t, v, "expected variable %q to exist in scope", name)
			assert.Equal(t, wantTrainable, v.Trainable, "unexpected Trainable flag for %q (%s)", name, v.DType())
		}
	})
}
