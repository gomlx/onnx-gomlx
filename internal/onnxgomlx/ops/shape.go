// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Shape", convertShape)
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Size", convertSize)
}

// convertShape converts an ONNX Shape node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Shape.html
func convertShape(ctx *onnxgomlx.OpContext) *Node {
	shape := ctx.Inputs[0].Shape()
	start := onnxgomlx.GetIntAttrOr(ctx.Node, "start", 0)
	if start < 0 {
		start = shape.Rank() + start
	}
	end := onnxgomlx.GetIntAttrOr(ctx.Node, "end", shape.Rank())
	if end < 0 {
		end = shape.Rank() + end
	}
	start = min(max(start, 0), shape.Rank())
	end = min(max(end, start), shape.Rank())

	for _, dim := range shape.Dimensions[start:end] {
		if dim < 0 {
			return Slice(DynamicShape(ctx.Inputs[0]), AxisRange(start, end))
		}
	}
	dims := onnxgomlx.SliceMap(shape.Dimensions[start:end], func(dim int) int64 { return int64(dim) })
	g := ctx.Inputs[0].Graph()
	value := tensors.FromFlatDataAndDimensions(dims, len(dims))
	defer value.FinalizeAll()
	return ConstTensor(g, value)
}

// convertSize converts an ONNX Size node to a GoMLX scalar int64 node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Size.html
func convertSize(ctx *onnxgomlx.OpContext) *Node {
	shape := ctx.Inputs[0].Shape()
	if shape.IsDynamic() {
		return ReduceMultiply(DynamicShape(ctx.Inputs[0]))
	}
	size := int64(shape.Size())
	return Const(ctx.Inputs[0].Graph(), size)
}
