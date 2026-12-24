// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "EyeLike", onnxgomlx.OpSpec{
		Convert:    convertEyeLike,
		InferShape: inferEyeLikeShape,
	})
}

// convertEyeLike converts an ONNX EyeLike node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__EyeLike.html
//
// It generates a rank-2 tensor with ones on the k-th diagonal (T2[i, i+k]) and
// zeros elsewhere, with the same shape as its input. The output dtype defaults
// to the input dtype and can be overridden with the "dtype" attribute.
func convertEyeLike(ctx *onnxgomlx.OpContext) *Node {
	x := ctx.Inputs[0]
	if x.Rank() != 2 {
		exceptions.Panicf("%s: EyeLike requires a rank-2 input, got rank %d", onnxgomlx.NodeToString(ctx.Node), x.Rank())
	}
	g := x.Graph()
	outDType := onnxgomlx.GetDTypeAttrOr(ctx.Node, "dtype", x.DType())
	k := onnxgomlx.GetIntAttrOr(ctx.Node, "k", 0)
	// T2[i, j] is on the k-th diagonal iff j == i + k.
	rows := DynamicIota(g, dtypes.Int64, 0, DimensionSpecFor(x, 0), DimensionSpecFor(x, 1))
	cols := DynamicIota(g, dtypes.Int64, 1, DimensionSpecFor(x, 0), DimensionSpecFor(x, 1))
	diag := Equal(cols, AddScalar(rows, k))
	return Where(diag, ScalarOne(g, outDType), ScalarZero(g, outDType))
}

// inferEyeLikeShape preserves the input shape, using the "dtype" attribute for the output
// dtype if present.
func inferEyeLikeShape(_ *onnxgomlx.Model, node *protos.NodeProto, _ string, inferInput func(string) shapes.Shape) shapes.Shape {
	if len(node.Input) == 0 {
		return shapes.Shape{}
	}
	inShape := inferInput(node.Input[0])
	if inShape.Dimensions == nil {
		return shapes.Shape{}
	}
	outDims := make([]int, len(inShape.Dimensions))
	copy(outDims, inShape.Dimensions)
	dt := inShape.DType
	if dtypeAttr := onnxgomlx.GetIntAttrOr(node, "dtype", 0); dtypeAttr != 0 {
		if eyeDType, err := onnxgomlx.DTypeForONNX(protos.TensorProto_DataType(dtypeAttr)); err == nil {
			dt = eyeDType
		}
	}
	return shapes.Shape{DType: dt, Dimensions: outDims}
}
