// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "QLinearMatMul", convertQLinearMatMul)
}

// convertQLinearMatMul converts an ONNX QLinearMatMul node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__QLinearMatMul.html
func convertQLinearMatMul(ctx *onnxgomlx.OpContext) *Node {
	inputs := ctx.Inputs
	if len(inputs) != 8 {
		exceptions.Panicf("QLinearMatMul: expected 8 inputs (a, a_scale, a_zero_point, b, b_scale, b_zero_point, y_scale, y_zero_point), got %d", len(inputs))
	}
	return onnxQLinearMatMul(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6], inputs[7])
}

func onnxQLinearMatMul(a, aScale, aZeroPoint, b, bScale, bZeroPoint, yScale, yZeroPoint *Node) *Node {
	g := a.Graph()

	matmulResult := onnxMatMulInteger(a, b, aZeroPoint, bZeroPoint)

	if aScale.Shape().Size() == 1 {
		aScale = Reshape(aScale)
	} else if aScale.Rank() == 1 {
		aScale = ExpandAxes(aScale, -1)
	}
	if bScale.Shape().Size() == 1 {
		bScale = Reshape(bScale)
	}
	if !aScale.IsScalar() {
		aScale = ExpandLeftToRank(aScale, matmulResult.Rank())
	}
	if !bScale.IsScalar() {
		bScale = ExpandLeftToRank(bScale, matmulResult.Rank())
	}
	if yScale.Shape().Size() == 1 {
		yScale = Reshape(yScale)
	}
	if yZeroPoint != nil && yZeroPoint.Shape().Size() == 1 {
		yZeroPoint = Reshape(yZeroPoint)
	}

	scaleDType := aScale.DType()
	matmulFloat := ConvertDType(matmulResult, scaleDType)
	combinedScale := Div(Mul(aScale, bScale), yScale)
	scaledResult := Round(Mul(matmulFloat, combinedScale))

	var outputDType dtypes.DType
	if yZeroPoint != nil {
		outputDType = yZeroPoint.DType()
		yZeroPointFloat := ConvertDType(yZeroPoint, scaleDType)
		scaledResult = Add(scaledResult, yZeroPointFloat)
	} else {
		outputDType = a.DType()
	}

	var minVal, maxVal *Node
	switch outputDType {
	case dtypes.Uint8:
		minVal = Scalar(g, scaleDType, 0.0)
		maxVal = Scalar(g, scaleDType, 255.0)
	case dtypes.Int8:
		minVal = Scalar(g, scaleDType, -128.0)
		maxVal = Scalar(g, scaleDType, 127.0)
	default:
		minVal = Scalar(g, scaleDType, -128.0)
		maxVal = Scalar(g, scaleDType, 127.0)
	}

	scaledResult = Clip(scaledResult, minVal, maxVal)
	return ConvertDType(scaledResult, outputDType)
}
