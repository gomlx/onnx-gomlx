// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package all_test

import (
	"testing"

	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	_ "github.com/gomlx/onnx-gomlx/internal/onnxgomlx/all"
	"github.com/stretchr/testify/require"
)

func TestOpRegistry(t *testing.T) {
	t.Run("HasRegisteredOps", func(t *testing.T) {
		require.True(t, onnxgomlx.HasRegisteredOps())
	})

	t.Run("NormalizeDomain", func(t *testing.T) {
		require.Equal(t, onnxgomlx.DomainONNX, onnxgomlx.NormalizeDomain(""))
		require.Equal(t, onnxgomlx.DomainONNX, onnxgomlx.NormalizeDomain("ai.onnx"))
		require.Equal(t, onnxgomlx.DomainMicrosoft, onnxgomlx.NormalizeDomain("com.microsoft"))
		require.Equal(t, onnxgomlx.DomainONNXML, onnxgomlx.NormalizeDomain("ai.onnx.ml"))
	})

	t.Run("AllConvertersRegistered", func(t *testing.T) {
		expected := []string{
			"Abs", "Add", "And", "ArgMax", "ArgMin", "Asinh", "AveragePool",
			"BatchNormalization", "BitwiseAnd", "BitwiseNot", "BitwiseOr", "BitwiseXor",
			"Cast", "Ceil", "Clip", "Concat", "Constant", "ConstantOfShape",
			"Conv", "ConvInteger", "ConvTranspose", "Cos", "CumSum",
			"DequantizeLinear", "Div", "DynamicQuantizeLinear",
			"Einsum", "Elu", "Equal", "Erf", "Exp", "Expand",
			"FastGelu", "Flatten", "Floor",
			"Gather", "GatherBlockQuantized", "GatherElements", "GatherND",
			"Gelu", "Gemm", "GlobalAveragePool", "Greater", "GreaterOrEqual",
			"GridSample", "GroupQueryAttention",
			"HardSigmoid", "HardSwish",
			"Identity", "If", "InstanceNormalization", "IsInf", "IsNaN",
			"LSTM", "LayerNormalization", "LeakyRelu", "Less", "LessOrEqual",
			"Log", "LogSoftmax",
			"MatMul", "MatMulInteger", "MatMulNBits", "Max", "MaxPool", "Min",
			"Mod", "Mul", "MultiHeadAttention",
			"Neg", "NonZero", "Not",
			"OneHot", "Or",
			"Pad", "Pow",
			"QLinearMatMul", "QuantizeLinear", "RMSNormalization",
			"RandomNormalLike", "Range", "Reciprocal",
			"ReduceL2", "ReduceLogSumExp", "ReduceMax", "ReduceMean",
			"ReduceMin", "ReduceProd", "ReduceSum",
			"Relu", "Reshape", "Resize", "RotaryEmbedding",
			"ScatterElements", "ScatterND", "Selu", "Shape", "Sigmoid", "Sign",
			"Silu", "SimplifiedLayerNormalization", "Sin", "Sinh", "Size",
			"SkipSimplifiedLayerNormalization", "Slice", "Softmax", "Softplus",
			"Split", "Sqrt", "Squeeze", "Sub", "Swish",
			"Tanh", "Tile", "TopK", "Transpose", "TreeEnsembleClassifier", "Trilu",
			"Unique", "Unsqueeze", "Where", "Xor",
		}
		for _, opType := range expected {
			spec, ok := onnxgomlx.LookupOp("", opType)
			require.True(t, ok, "expected op %q to be registered", opType)
			require.NotNil(t, spec.Convert, "expected converter for %q", opType)
		}
	})

	t.Run("AllShapeInferrersRegistered", func(t *testing.T) {
		expected := []string{
			"Abs", "Acos", "Acosh", "Add", "And", "Asin", "Asinh", "Atan", "Atanh",
			"BitShift", "BitwiseAnd", "BitwiseOr", "BitwiseXor",
			"Cast", "Ceil", "Celu", "Clip", "Constant", "Cos", "Cosh",
			"Div", "DynamicQuantizeLinear",
			"Elu", "Equal", "Erf", "Exp", "Floor",
			"GatherBlockQuantized", "Gelu", "Greater", "GreaterOrEqual", "GridSample",
			"HardSigmoid", "Identity", "InstanceNormalization",
			"LeakyRelu", "Less", "LessOrEqual", "Log", "LogSoftmax",
			"MatMul", "MatMulInteger", "MatMulNBits", "Max", "Mean", "Min", "Mod", "Mul",
			"Neg", "NonZero", "Not", "OneHot", "Or",
			"PRelu", "Pow", "RMSNormalization", "RandomNormalLike", "Reciprocal", "Relu", "Round",
			"Selu", "Sigmoid", "Sign", "Sin", "Sinh", "Softmax", "Softplus", "Softsign",
			"Sqrt", "Sub", "Sum", "Tan", "Tanh", "Transpose", "TreeEnsembleClassifier",
			"Unsqueeze", "Where", "Xor",
		}
		for _, opType := range expected {
			spec, ok := onnxgomlx.LookupOp("", opType)
			require.True(t, ok, "expected op %q to be registered", opType)
			require.NotNil(t, spec.InferShape, "expected shape inferrer for %q", opType)
		}
	})

	t.Run("CustomDomains", func(t *testing.T) {
		microsoftOps := []string{
			"FastGelu", "MatMulNBits", "GatherBlockQuantized",
			"SimplifiedLayerNormalization", "SkipSimplifiedLayerNormalization",
			"RotaryEmbedding", "MultiHeadAttention", "GroupQueryAttention",
		}
		for _, opType := range microsoftOps {
			spec, ok := onnxgomlx.LookupOp(onnxgomlx.DomainMicrosoft, opType)
			require.True(t, ok, "expected %s::%s to be registered", onnxgomlx.DomainMicrosoft, opType)
			require.NotNil(t, spec.Convert)
		}

		spec, ok := onnxgomlx.LookupOp(onnxgomlx.DomainONNXML, "TreeEnsembleClassifier")
		require.True(t, ok)
		require.NotNil(t, spec.Convert)
		require.NotNil(t, spec.InferShape)

		// Wrong custom domain must not match.
		_, ok = onnxgomlx.LookupOp("com.unknown", "Add")
		require.False(t, ok)
	})

	t.Run("RequiresContext", func(t *testing.T) {
		spec, ok := onnxgomlx.LookupOp("", "LSTM")
		require.True(t, ok)
		require.True(t, spec.RequiresContext)
	})
}
