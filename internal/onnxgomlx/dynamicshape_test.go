// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxgomlx

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/stretchr/testify/require"
)

func TestValidateInputs(t *testing.T) {
	m := &Model{
		InputsNames: []string{"i0", "i1"},
		InputsShapes: []shapes.Shape{
			shapes.MakeDynamic(dtypes.Float32, []int{-1, -1}, []string{"batch_size", "feature_dim"}),
			shapes.MakeDynamic(dtypes.Int32, []int{-1, 3}, []string{"batch_size", "other"}),
		},
	}

	t.Run("basic_validation", func(t *testing.T) {
		// Example valid input, batch_size=5
		require.NoError(t, m.ValidateInputs(
			shapes.Make(dtypes.Float32, 5, 7),
			shapes.Make(dtypes.Int32, 5, 3)))

		// Wrong dtype:
		require.Error(t, m.ValidateInputs(
			shapes.Make(dtypes.Float32, 5, 7, 1),
			shapes.Make( /**/ dtypes.Int64, 5, 3)))

		// Wrong rank:
		require.Error(t, m.ValidateInputs(
			shapes.Make(dtypes.Float32, 5, 7 /**/, 1),
			shapes.Make(dtypes.Int32, 5, 3)))

		// Fixed dimension not matching:
		require.Error(t, m.ValidateInputs(
			shapes.Make(dtypes.Float32, 5, 7),
			shapes.Make(dtypes.Int32, 5 /**/, 4)))

		// Dynamic dimension not matching:
		require.Error(t, m.ValidateInputs(
			shapes.Make(dtypes.Float32, 5, 7),
			shapes.Make(dtypes.Int32 /**/, 6, 3)))
	})

	t.Run("unnamed_dynamic_axes", func(t *testing.T) {
		// Unnamed ONNX dynamic dimensions get distinct generated "#onnx_<n>" names so different inputs/axes don't collide.
		protoTensor := &protos.TypeProto_Tensor{
			ElemType: int32(protos.TensorProto_FLOAT),
			Shape: &protos.TensorShapeProto{
				Dim: []*protos.TensorShapeProto_Dimension{
					{}, // unset
					{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: ""}}, // empty DimParam
				},
			},
		}
		s0, err := makeShapeFromProto(protoTensor)
		require.NoError(t, err)
		s1, err := makeShapeFromProto(protoTensor)
		require.NoError(t, err)
		require.True(t, shapes.IsGeneratedAxisName(s0.AxisName(0)))
		require.True(t, shapes.IsGeneratedAxisName(s0.AxisName(1)))
		require.NotEqual(t, s0.AxisName(0), s0.AxisName(1))
		require.NotEqual(t, s0.AxisName(0), s1.AxisName(0))

		mUnnamed := &Model{
			InputsNames:  []string{"a", "b"},
			InputsShapes: []shapes.Shape{s0, s1},
		}
		require.NoError(t, mUnnamed.ValidateInputs(
			shapes.Make(dtypes.Float32, 2, 7),
			shapes.Make(dtypes.Float32, 5, 3)))
	})

	t.Run("zero_sized_and_dynamic_traced_inputs", func(t *testing.T) {
		// Static zero-sized dimension must be strictly validated, while dynamic (-1) traced inputs are accepted:
		mZero := &Model{
			InputsNames: []string{"z"},
			InputsShapes: []shapes.Shape{
				shapes.Make(dtypes.Float32, 0, 4),
			},
		}
		require.NoError(t, mZero.ValidateInputs(shapes.Make(dtypes.Float32, 0, 4)))
		require.Error(t, mZero.ValidateInputs(shapes.Make(dtypes.Float32, 2, 4)))
		require.NoError(t, m.ValidateInputs(
			shapes.MakeDynamic(dtypes.Float32, []int{-1, -1}, []string{"b", "f"}),
			shapes.MakeDynamic(dtypes.Int32, []int{-1, 3}, []string{"b", ""})))
	})

	t.Run("question_mark_wildcard", func(t *testing.T) {
		// DimParam "?" is the conventional ONNX wildcard for an unknown dimension (paddle2onnx uses it
		// on every unknown axis). Unlike a genuine named tie (e.g. "batch_size" shared between inputs),
		// axes that merely share the "?" label are independent, so they must not collide in
		// ValidateInputs or ExtractBindings -- e.g. an [N, 3, H, W] image model with H != W must be accepted.
		protoQmark := &protos.TypeProto_Tensor{
			ElemType: int32(protos.TensorProto_FLOAT),
			Shape: &protos.TensorShapeProto{
				Dim: []*protos.TensorShapeProto_Dimension{
					{}, // unset: un-named dynamic (batch)
					{Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: 3}},   // static
					{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "?"}}, // unknown H
					{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "?"}}, // unknown W, independent of H
				},
			},
		}
		sq, err := makeShapeFromProto(protoQmark)
		require.NoError(t, err)
		require.True(t, shapes.IsGeneratedAxisName(sq.AxisName(2)))
		require.True(t, shapes.IsGeneratedAxisName(sq.AxisName(3)))
		require.NotEqual(t, sq.AxisName(2), sq.AxisName(3))

		// Verify GoMLX AxisBindings also keeps the two "?" axes independent when binding non-square inputs.
		bindings := make(shapes.AxisBindings)
		require.NoError(t, bindings.Extract(sq, shapes.Make(dtypes.Float32, 6, 3, 80, 160)))
		require.Equal(t, 80, bindings[sq.AxisName(2)])
		require.Equal(t, 160, bindings[sq.AxisName(3)])

		mQmark := &Model{
			InputsNames:  []string{"x"},
			InputsShapes: []shapes.Shape{sq},
		}
		require.NoError(t, mQmark.ValidateInputs(shapes.Make(dtypes.Float32, 6, 3, 80, 160)))
		require.NoError(t, mQmark.ValidateInputs(shapes.Make(dtypes.Float32, 1, 3, 48, 192)))
	})

	t.Run("named_symbolic_ties", func(t *testing.T) {
		// Genuine named ties are still enforced: axes sharing a real symbolic name must agree,
		// both within a single input (e.g. repeated "spatial") and across multiple inputs
		// (e.g. shared "batch" alongside independent "?" axes).
		protoTied := &protos.TypeProto_Tensor{
			ElemType: int32(protos.TensorProto_FLOAT),
			Shape: &protos.TensorShapeProto{
				Dim: []*protos.TensorShapeProto_Dimension{
					{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
					{Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: 3}},
					{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "spatial"}},
					{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "spatial"}},
				},
			},
		}
		st, err := makeShapeFromProto(protoTied)
		require.NoError(t, err)
		require.Equal(t, "batch", st.AxisName(0))
		require.Equal(t, "spatial", st.AxisName(2))
		require.Equal(t, st.AxisName(2), st.AxisName(3))
		mTied := &Model{
			InputsNames:  []string{"x"},
			InputsShapes: []shapes.Shape{st},
		}
		require.NoError(t, mTied.ValidateInputs(shapes.Make(dtypes.Float32, 6, 3, 80, 80)))
		require.Error(t, mTied.ValidateInputs(shapes.Make(dtypes.Float32, 6, 3, 80, 160)))

		// Cross-input named tie ("batch") combined with independent "?" axes on each input.
		protoIn0 := &protos.TypeProto_Tensor{
			ElemType: int32(protos.TensorProto_FLOAT),
			Shape: &protos.TensorShapeProto{
				Dim: []*protos.TensorShapeProto_Dimension{
					{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
					{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "?"}},
				},
			},
		}
		protoIn1 := &protos.TypeProto_Tensor{
			ElemType: int32(protos.TensorProto_FLOAT),
			Shape: &protos.TensorShapeProto{
				Dim: []*protos.TensorShapeProto_Dimension{
					{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
					{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "?"}},
				},
			},
		}
		s0, err := makeShapeFromProto(protoIn0)
		require.NoError(t, err)
		s1, err := makeShapeFromProto(protoIn1)
		require.NoError(t, err)
		require.Equal(t, "batch", s0.AxisName(0))
		require.Equal(t, "batch", s1.AxisName(0))
		require.True(t, shapes.IsGeneratedAxisName(s0.AxisName(1)))
		require.True(t, shapes.IsGeneratedAxisName(s1.AxisName(1)))
		require.NotEqual(t, s0.AxisName(1), s1.AxisName(1))

		mCross := &Model{
			InputsNames:  []string{"a", "b"},
			InputsShapes: []shapes.Shape{s0, s1},
		}
		// Matching "batch" with differing "?" axes passes:
		require.NoError(t, mCross.ValidateInputs(
			shapes.Make(dtypes.Float32, 4, 10),
			shapes.Make(dtypes.Float32, 4, 25)))
		// Mismatched "batch" across inputs fails:
		require.Error(t, mCross.ValidateInputs(
			shapes.Make(dtypes.Float32, 4, 10),
			shapes.Make(dtypes.Float32, 5, 10)))
	})
}
