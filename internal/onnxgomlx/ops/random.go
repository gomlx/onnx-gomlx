// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "RandomNormalLike", onnxgomlx.OpSpec{
		Convert:    convertRandomNormalLike,
		InferShape: inferRandomNormalLikeShape,
	})
}

func inferRandomNormalLikeShape(_ *onnxgomlx.Model, node *protos.NodeProto, _ string, inferInput func(string) shapes.Shape) shapes.Shape {
	if len(node.Input) == 0 {
		return shapes.Shape{}
	}
	inShape := inferInput(node.Input[0])
	if inShape.Dimensions == nil {
		return shapes.Shape{}
	}
	outDims := make([]int, len(inShape.Dimensions))
	copy(outDims, inShape.Dimensions)
	dt := onnxgomlx.GetDTypeAttrOr(node, "dtype", inShape.DType)
	return shapes.Shape{DType: dt, Dimensions: outDims}
}

// convertRandomNormalLike converts an ONNX RandomNormalLike node to a GoMLX node.
//
// See https://onnx.ai/onnx/operators/onnx__RandomNormalLike.html.
func convertRandomNormalLike(ctx *onnxgomlx.OpContext) *Node {
	scope, node, inputs := ctx.Scope, ctx.Node, ctx.Inputs
	if len(inputs) != 1 || inputs[0] == nil {
		exceptions.Panicf("RandomNormalLike requires one input in %s", onnxgomlx.NodeToString(node))
	}

	x := inputs[0]
	shape := x.Shape().Clone()
	shape.DType = onnxgomlx.GetDTypeAttrOr(node, "dtype", x.DType())
	if !shape.DType.IsFloat() {
		exceptions.Panicf("RandomNormalLike requires a floating-point dtype, got %s in %s", shape.DType, onnxgomlx.NodeToString(node))
	}

	var values *Node
	if seed := onnxgomlx.GetNodeAttr(node, "seed", false); seed != nil {
		onnxgomlx.AssertNodeAttrType(node, seed, protos.AttributeProto_FLOAT)
		rngState := RNGStateFromSeedForGraph(x.Graph(), RNGDefault, int64(seed.F))
		_, values = RandomNormal(RNGDefault, rngState, shape)
	} else if scope != nil {
		values = scope.RandomNormal(x.Graph(), shape)
	} else {
		rngState := RNGStateForGraph(x.Graph(), RNGDefault)
		_, values = RandomNormal(RNGDefault, rngState, shape)
	}

	mean := onnxgomlx.GetFloatAttrOr(node, "mean", 0)
	stddev := onnxgomlx.GetFloatAttrOr(node, "scale", 1)
	if stddev < 0 {
		exceptions.Panicf("RandomNormalLike scale must be non-negative, got %g in %s", stddev, onnxgomlx.NodeToString(node))
	}
	if stddev != 1 {
		values = MulScalar(values, float64(stddev))
	}
	if mean != 0 {
		values = AddScalar(values, float64(mean))
	}
	return values
}
