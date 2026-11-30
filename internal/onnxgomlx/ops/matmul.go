// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"fmt"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "MatMul", onnxgomlx.OpSpec{
		Convert: func(ctx *onnxgomlx.OpContext) *Node {
			return ConvertMatMul(ctx.Model, ctx.Inputs[0], ctx.Inputs[1])
		},
		InferShape: inferMatMulShape,
	})
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Gemm", convertGemm)
}

func inferMatMulShape(_ *onnxgomlx.Model, node *protos.NodeProto, _ string, inferInput func(string) shapes.Shape) shapes.Shape {
	if len(node.Input) < 2 {
		return shapes.Shape{}
	}
	aShape := inferInput(node.Input[0])
	bShape := inferInput(node.Input[1])
	outDims, ok := onnxgomlx.MatMulOutputDimensions(aShape.Dimensions, bShape.Dimensions)
	if !ok {
		return shapes.Shape{}
	}
	dt := aShape.DType
	if node.OpType == "MatMulInteger" {
		dt = dtypes.Int32
	} else if dt == dtypes.InvalidDType {
		dt = bShape.DType
	}
	return shapes.Shape{DType: dt, Dimensions: outDims}
}

// ConvertMatMul handles dtype promotion and dynamic batch/contracting axis alignment
// before matrix multiplication.
func ConvertMatMul(m *onnxgomlx.Model, lhs, rhs *Node) *Node {
	lhs, rhs = m.CheckOrPromoteDTypes(lhs, rhs)
	if lhs.Shape().IsDynamic() || rhs.Shape().IsDynamic() {
		lhs, rhs = alignDynamicMatMulOperands(lhs, rhs)
	}
	return MatMul(lhs, rhs)
}

func alignDynamicMatMulOperands(lhs, rhs *Node) (*Node, *Node) {
	if lhs.Rank() == 0 || rhs.Rank() == 0 {
		return lhs, rhs
	}
	// Align contracting axis (last axis of lhs, second-to-last axis of rhs or axis 0 for 1D rhs).
	lhsContract := lhs.Rank() - 1
	rhsContract := max(rhs.Rank()-2, 0)
	lDim := lhs.Shape().Dim(lhsContract)
	rDim := rhs.Shape().Dim(rhsContract)
	if lDim == shapes.DynamicDim && rDim >= 0 {
		specs := DimensionSpecsFor(lhs)
		specs[lhsContract] = StaticDim(rDim)
		lhs = DynamicReshape(lhs, specs...)
	} else if rDim == shapes.DynamicDim && lDim >= 0 {
		specs := DimensionSpecsFor(rhs)
		specs[rhsContract] = StaticDim(lDim)
		rhs = DynamicReshape(rhs, specs...)
	} else if lDim == shapes.DynamicDim && rDim == shapes.DynamicDim &&
		lhs.Shape().AxisName(lhsContract) != rhs.Shape().AxisName(rhsContract) {
		shared := shapes.UniqueAxisName("#onnx_matmul_k")
		lSpecs := DimensionSpecsFor(lhs)
		lSpecs[lhsContract] = NamedDynamicDim(shared, DimensionSize(lhs, lhsContract))
		lhs = DynamicReshape(lhs, lSpecs...)
		rSpecs := DimensionSpecsFor(rhs)
		rSpecs[rhsContract] = NamedDynamicDim(shared, DimensionSize(rhs, rhsContract))
		rhs = DynamicReshape(rhs, rSpecs...)
	}

	// Align overlapping batch axes when both operands are at least 2D.
	if lhs.Rank() < 2 || rhs.Rank() < 2 {
		return lhs, rhs
	}
	commonBatch := max(min(lhs.Rank(), rhs.Rank())-2, 0)
	if commonBatch == 0 {
		return lhs, rhs
	}
	lSpecs := DimensionSpecsFor(lhs)
	rSpecs := DimensionSpecsFor(rhs)
	needLhsBcast, needRhsBcast := false, false
	for i := range commonBatch {
		lAxis := lhs.Rank() - 2 - commonBatch + i
		rAxis := rhs.Rank() - 2 - commonBatch + i
		ld := lhs.Shape().Dim(lAxis)
		rd := rhs.Shape().Dim(rAxis)
		if ld >= 0 && rd >= 0 {
			continue
		}
		if ld == 1 || rd == 1 {
			continue
		}
		if ld == shapes.DynamicDim && rd == shapes.DynamicDim {
			if lhs.Shape().AxisName(lAxis) == rhs.Shape().AxisName(rAxis) {
				continue
			}
			lSize := DimensionSize(lhs, lAxis)
			rSize := DimensionSize(rhs, rAxis)
			size := Where(Equal(lSize, Scalar(lSize.Graph(), lSize.DType(), 1)), rSize, lSize)
			spec := NamedDynamicDim(shapes.UniqueAxisName("#onnx_matmul_b"), size)
			lSpecs[lAxis] = spec
			rSpecs[rAxis] = spec
			needLhsBcast, needRhsBcast = true, true
		} else if ld == shapes.DynamicDim {
			lSpecs[lAxis] = StaticDim(rd)
			needLhsBcast = true
		} else {
			rSpecs[rAxis] = StaticDim(ld)
			needRhsBcast = true
		}
	}
	if needLhsBcast {
		lhs = onnxgomlx.BroadcastWithSpecs(lhs, lSpecs)
	}
	if needRhsBcast {
		rhs = onnxgomlx.BroadcastWithSpecs(rhs, rSpecs)
	}
	return lhs, rhs
}

// convertGemm converts an ONNX Gemm node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Gemm.html
func convertGemm(ctx *onnxgomlx.OpContext) *Node {
	operandA := ctx.Inputs[0]
	operandB := ctx.Inputs[1]
	operandA, operandB = ctx.Model.CheckOrPromoteDTypes(operandA, operandB)

	transposeA := onnxgomlx.GetBoolAttrOr(ctx.Node, "transA", false)
	transposeB := onnxgomlx.GetBoolAttrOr(ctx.Node, "transB", false)
	alpha := onnxgomlx.GetFloatAttrOr(ctx.Node, "alpha", 1.0)
	beta := onnxgomlx.GetFloatAttrOr(ctx.Node, "beta", 1.0)

	aAxes, bAxes := "ij", "jk"
	if transposeA {
		aAxes = "ji"
	}
	if transposeB {
		bAxes = "kj"
	}
	equation := fmt.Sprintf("%s,%s->ik", aAxes, bAxes)
	result := Einsum(equation, operandA, operandB)
	if alpha != 1.0 {
		result = MulScalar(result, alpha)
	}

	if len(ctx.Inputs) > 2 {
		operandC := ctx.Inputs[2]
		if beta != 1.0 {
			operandC = MulScalar(operandC, beta)
		}
		result = ConvertBinaryOp(ctx.Model, Add, result, operandC)
	}
	return result
}
