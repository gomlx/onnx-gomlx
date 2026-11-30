// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"slices"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "QuantizeLinear", convertQuantizeLinear)
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "DynamicQuantizeLinear", onnxgomlx.OpSpec{
		Convert:    convertDynamicQuantizeLinear,
		InferShape: inferDynamicQuantizeLinearShape,
	})
}

func inferDynamicQuantizeLinearShape(_ *onnxgomlx.Model, node *protos.NodeProto, name string, inferInput func(string) shapes.Shape) shapes.Shape {
	if len(node.Output) > 1 && name == node.Output[1] {
		return shapes.Shape{DType: dtypes.Float32, Dimensions: []int{}}
	}
	if len(node.Output) > 2 && name == node.Output[2] {
		return shapes.Shape{DType: dtypes.Uint8, Dimensions: []int{}}
	}
	if len(node.Input) == 0 {
		return shapes.Shape{}
	}
	inShape := inferInput(node.Input[0])
	if inShape.Dimensions == nil {
		return shapes.Shape{}
	}
	return shapes.Shape{DType: dtypes.Uint8, Dimensions: slices.Clone(inShape.Dimensions)}
}

// convertQuantizeLinear converts an ONNX QuantizeLinear node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html
func convertQuantizeLinear(ctx *onnxgomlx.OpContext) *Node {
	nodeProto, inputs := ctx.Node, ctx.Inputs
	targetAxis := onnxgomlx.GetIntAttrOr(nodeProto, "axis", 1)
	blockSize := onnxgomlx.GetIntAttrOr(nodeProto, "blockSize", 0)
	if blockSize != 0 {
		exceptions.Panicf("QuantizeLinear: support for attribute 'block_size' is not yet implemented")
	}

	x := inputs[0]
	yScale := inputs[1]
	var yZeroPoint *Node
	if len(inputs) > 2 {
		yZeroPoint = inputs[2]
	}

	var outputDType dtypes.DType
	if yZeroPoint != nil {
		outputDType = yZeroPoint.DType()
	} else {
		outputDType = onnxgomlx.GetDTypeAttrOr(nodeProto, "output_dtype", dtypes.Uint8)
	}

	return onnxQuantizeLinear(x, yScale, yZeroPoint, targetAxis, outputDType)
}

func onnxQuantizeLinear(x, yScale, yZeroPoint *Node, targetAxis int, outputDType dtypes.DType) *Node {
	g := x.Graph()

	if !yScale.IsScalar() {
		targetAxis = MustAdjustAxis(targetAxis, x)
		if yScale.Rank() != 1 {
			exceptions.Panicf("QuantizeLinear: y_scale must be a scalar or 1D, got %s instead", yScale.Shape())
		}
		scaleLen := yScale.Shape().Dim(0)
		if xDim := x.Shape().Dim(targetAxis); xDim >= 0 && xDim != scaleLen {
			exceptions.Panicf("QuantizeLinear: y_scale must have same dimension as the input axis %d (input shape=%s), got %s instead", targetAxis, x.Shape(), yScale.Shape())
		} else if xDim < 0 && scaleLen >= 0 {
			specs := DimensionSpecsFor(x)
			specs[targetAxis] = StaticDim(scaleLen)
			x = DynamicReshape(x, specs...)
		}
		scaleDims := make([]int, x.Rank())
		for axis := range scaleDims {
			scaleDims[axis] = 1
		}
		scaleDims[targetAxis] = scaleLen
		yScale = Reshape(yScale, scaleDims...)
	}

	if yZeroPoint != nil && !yZeroPoint.IsScalar() {
		targetAxis = MustAdjustAxis(targetAxis, x)
		if yZeroPoint.Rank() != 1 {
			exceptions.Panicf("QuantizeLinear: y_zero_point must be a scalar or 1D, got %s instead", yZeroPoint.Shape())
		}
		zpLen := yZeroPoint.Shape().Dim(0)
		if xDim := x.Shape().Dim(targetAxis); xDim >= 0 && xDim != zpLen {
			exceptions.Panicf("QuantizeLinear: y_zero_point must have same dimension as the input axis %d (input shape=%s), got %s instead", targetAxis, x.Shape(), yZeroPoint.Shape())
		} else if xDim < 0 && zpLen >= 0 {
			specs := DimensionSpecsFor(x)
			specs[targetAxis] = StaticDim(zpLen)
			x = DynamicReshape(x, specs...)
		}
		zpDims := make([]int, x.Rank())
		for axis := range zpDims {
			zpDims[axis] = 1
		}
		zpDims[targetAxis] = zpLen
		yZeroPoint = Reshape(yZeroPoint, zpDims...)
	}

	x = ConvertDType(x, yScale.DType())
	y := Round(Div(x, yScale))

	if yZeroPoint != nil {
		y = Add(y, ConvertDType(yZeroPoint, y.DType()))
	}

	var minVal, maxVal *Node
	switch outputDType {
	case dtypes.Int8:
		minVal = Scalar(g, y.DType(), -128)
		maxVal = Scalar(g, y.DType(), 127)
	case dtypes.Uint8:
		minVal = Scalar(g, y.DType(), 0)
		maxVal = Scalar(g, y.DType(), 255)
	case dtypes.Int16:
		minVal = Scalar(g, y.DType(), -32768)
		maxVal = Scalar(g, y.DType(), 32767)
	case dtypes.Uint16:
		minVal = Scalar(g, y.DType(), 0)
		maxVal = Scalar(g, y.DType(), 65535)
	case dtypes.Int32:
		minVal = Scalar(g, y.DType(), -2147483648)
		maxVal = Scalar(g, y.DType(), 2147483647)
	default:
	}

	if minVal != nil && maxVal != nil {
		y = Clip(y, minVal, maxVal)
	}

	return ConvertDType(y, outputDType)
}

// convertDynamicQuantizeLinear converts an ONNX DynamicQuantizeLinear node to GoMLX nodes.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html
func convertDynamicQuantizeLinear(ctx *onnxgomlx.OpContext) *Node {
	x := ctx.Inputs[0]
	nodeProto := ctx.Node
	if len(nodeProto.Output) != 3 {
		exceptions.Panicf("DynamicQuantizeLinear: expected 3 outputs (y, y_scale, y_zero_point), got %d instead (%q)", len(nodeProto.Output), nodeProto.Output)
	}
	y, yScale, yZeroPoint := onnxDynamicQuantizeLinear(x)
	ctx.ConvertedOutputs[nodeProto.Output[0]] = y
	ctx.ConvertedOutputs[nodeProto.Output[1]] = yScale
	ctx.ConvertedOutputs[nodeProto.Output[2]] = yZeroPoint
	return y
}

func onnxDynamicQuantizeLinear(x *Node) (y, yScale, yZeroPoint *Node) {
	g := x.Graph()
	dtype := x.DType()
	quantizedDType := dtypes.Uint8
	zero := ScalarZero(g, dtype)
	one := ScalarOne(g, dtype)

	qMax := Scalar(g, dtype, 255)
	xMin := Min(ReduceAllMin(x), zero)
	xMax := Max(ReduceAllMax(x), zero)
	xRange := Sub(xMax, xMin)
	yScale = Div(xRange, qMax)
	yScale = Where(Equal(yScale, zero), one, yScale)
	xMinScaled := Div(xMin, yScale)
	yZeroPoint = Round(Clip(Neg(xMinScaled), zero, qMax))

	y = Add(Round(Div(x, yScale)), yZeroPoint)
	y = Clip(y, zero, qMax)

	y = ConvertDType(y, quantizedDType)
	yZeroPoint = ConvertDType(yZeroPoint, quantizedDType)
	return
}
