// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/dtypes/gotype"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "NonZero", onnxgomlx.OpSpec{
		Convert:    convertNonZero,
		InferShape: inferNonZeroShape,
	})
}

func inferNonZeroShape(_ *onnxgomlx.Model, node *protos.NodeProto, _ string, inferInput func(string) shapes.Shape) shapes.Shape {
	if len(node.Input) == 0 {
		return shapes.Shape{}
	}
	inShape := inferInput(node.Input[0])
	if inShape.Dimensions == nil {
		return shapes.Shape{}
	}
	return shapes.Shape{DType: dtypes.Int64, Dimensions: []int{len(inShape.Dimensions), shapes.DynamicDim}}
}

// convertNonZero converts an ONNX NonZero node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__NonZero.html
func convertNonZero(ctx *onnxgomlx.OpContext) *Node {
	g := ctx.Inputs[0].Graph()
	if inputT, err := ctx.Model.MaterializeConstantExpression(ctx.Node.Input[0], ctx.ConvertedOutputs); err == nil {
		res := computeNonZero(inputT)
		defer res.FinalizeAll()
		return ConstTensor(g, res)
	}
	return NonZero(ctx.Inputs[0], &NonZeroConfig{Transpose: true})
}

func computeNonZero(t *tensors.Tensor) *tensors.Tensor {
	shape := t.Shape()
	rank := shape.Rank()

	var isNonZero []bool
	t.ConstFlatData(func(flatAny any) {
		isNonZero = nonZeroMaskAny(flatAny)
	})

	var indices [][]int64
	for flatIdx, elemIndices := range shape.Iter() {
		if isNonZero[flatIdx] {
			idx := make([]int64, rank)
			for i, v := range elemIndices {
				idx[i] = int64(v)
			}
			indices = append(indices, idx)
		}
	}

	numNonZero := len(indices)
	if numNonZero == 0 {
		return tensors.FromShape(shapes.Make(dtypes.Int64, rank, 0))
	}

	output := make([][]int64, rank)
	for d := range rank {
		output[d] = make([]int64, numNonZero)
		for i := range numNonZero {
			output[d][i] = indices[i][d]
		}
	}

	return tensors.FromValue(output)
}

func nonZeroMask[T gotype.Supported](values []T) []bool {
	res := make([]bool, len(values))
	var zero T
	for i, v := range values {
		res[i] = v != zero
	}
	return res
}

func nonZeroMaskAny(valuesAny any) []bool {
	switch values := valuesAny.(type) {
	case []bool:
		res := make([]bool, len(values))
		copy(res, values)
		return res
	case []float32:
		return nonZeroMask(values)
	case []float64:
		return nonZeroMask(values)
	case []int8:
		return nonZeroMask(values)
	case []int16:
		return nonZeroMask(values)
	case []int32:
		return nonZeroMask(values)
	case []int64:
		return nonZeroMask(values)
	case []uint8:
		return nonZeroMask(values)
	case []uint16:
		return nonZeroMask(values)
	case []uint32:
		return nonZeroMask(values)
	case []uint64:
		return nonZeroMask(values)
	case []float16.Float16:
		res := make([]bool, len(values))
		for i, v := range values {
			res[i] = v.Float32() != 0
		}
		return res
	case []bfloat16.BFloat16:
		res := make([]bool, len(values))
		for i, v := range values {
			res[i] = v.Float32() != 0
		}
		return res
	default:
		exceptions.Panicf("nonZeroMaskAny: unsupported type %T", valuesAny)
		return nil
	}
}
