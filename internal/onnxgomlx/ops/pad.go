// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/pkg/errors"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Pad", convertPad)
}

// convertPad converts an ONNX Pad node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Pad.html
func convertPad(ctx *onnxgomlx.OpContext) *Node {
	m, convertedOutputs, node, inputs := ctx.Model, ctx.ConvertedOutputs, ctx.Node, ctx.Inputs
	mode := onnxgomlx.GetStringAttrOr(node, "mode", "constant")
	padsT, err := m.MaterializeConstantExpression(node.Input[1], convertedOutputs)
	if err != nil && mode == "constant" && (len(inputs) <= 3 || inputs[3] == nil) {
		x := inputs[0]
		fill := ScalarZero(x.Graph(), x.DType())
		if len(inputs) > 2 && inputs[2] != nil {
			fill = Reshape(inputs[2])
		}
		if inputs[1].Rank() != 1 || inputs[1].Shape().Dim(0) != 2*x.Rank() {
			exceptions.Panicf("Pad: invalid runtime pads %s for input %s", inputs[1].Shape(), x.Shape())
		}
		configs := make([]DynamicPadAxisSpec, x.Rank())
		for i := range configs {
			configs[i].StartNode = Reshape(Slice(inputs[1], AxisRange(i, i+1)))
			configs[i].EndNode = Reshape(Slice(inputs[1], AxisRange(i+x.Rank(), i+x.Rank()+1)))
		}
		return DynamicPad(x, fill, configs...)
	}
	if err != nil {
		panic(errors.WithMessagef(err, "while converting 'pads' for node %s", onnxgomlx.NodeToString(node)))
	}
	pads := onnxgomlx.TensorToInts(padsT)

	x := inputs[0]
	if len(pads) == 0 {
		return x
	}

	rank := x.Rank()
	if len(inputs) > 3 && inputs[3] != nil {
		axesTensor, err := m.MaterializeConstantExpression(node.Input[3], convertedOutputs)
		if err != nil {
			panic(errors.WithMessage(err, "while converting Pad axes"))
		}
		axes := onnxgomlx.TensorToInts(axesTensor)
		if len(pads) != 2*len(axes) {
			exceptions.Panicf("Pad: expected two padding values per axis")
		}
		expanded := make([]int, 2*rank)
		seen := make([]bool, rank)
		for index, axis := range axes {
			if axis < 0 {
				axis += rank
			}
			if axis < 0 || axis >= rank {
				exceptions.Panicf("Pad: axis %d out of range for rank %d", axis, rank)
			}
			if seen[axis] {
				exceptions.Panicf("Pad: duplicate axis %d", axis)
			}
			seen[axis] = true
			expanded[axis] = pads[index]
			expanded[axis+rank] = pads[index+len(axes)]
		}
		pads = expanded
	}
	if len(pads) != 2*rank {
		exceptions.Panicf("invalid number of padding values: %d axes, got %d padding values -- expected 2 pads per axis", rank, len(pads))
	}

	switch mode {
	case "constant":
		var constantValueNode *Node
		if len(inputs) > 2 && inputs[2] != nil {
			constantValueNode = inputs[2]
		} else {
			constantValueNode = Scalar(x.Graph(), x.DType(), 0)
		}
		paddings := make([]compute.PadAxis, rank)
		for i := range rank {
			paddings[i] = compute.PadAxis{Start: pads[i], End: pads[i+rank]}
		}
		if x.Shape().IsDynamic() {
			configs := make([]DynamicPadAxisSpec, rank)
			for i, p := range paddings {
				configs[i] = DynamicPadAxis(p.Start, p.End, 0)
			}
			return DynamicPad(x, Reshape(constantValueNode), configs...)
		}
		return Pad(x, Reshape(constantValueNode), paddings...)

	case "reflect":
		return convertPadReflect(x, pads, rank)

	default:
		exceptions.Panicf("Pad: unsupported mode %q", mode)
		return nil
	}
}

func convertPadReflect(x *Node, pads []int, rank int) *Node {
	result := x
	for axis := range rank {
		padStart := pads[axis]
		padEnd := pads[axis+rank]
		if padStart == 0 && padEnd == 0 {
			continue
		}

		if padStart < 0 || padEnd < 0 {
			start := max(-padStart, 0)
			end := result.Shape().Dim(axis) + min(padEnd, 0)
			result = SliceAxis(result, axis, AxisRange(start, end))
			padStart = max(padStart, 0)
			padEnd = max(padEnd, 0)
		}

		var parts []*Node

		if padStart > 0 {
			specs := make([]SliceAxisSpec, rank)
			for i := range rank {
				if i == axis {
					specs[i] = AxisRange(1, 1+padStart)
				} else {
					specs[i] = AxisRange()
				}
			}
			leftSlice := Slice(result, specs...)
			parts = append(parts, Reverse(leftSlice, axis))
		}

		parts = append(parts, result)

		if padEnd > 0 {
			specs := make([]SliceAxisSpec, rank)
			for i := range rank {
				if i == axis {
					specs[i] = AxisRange(-1-padEnd, -1)
				} else {
					specs[i] = AxisRange()
				}
			}
			rightSlice := Slice(result, specs...)
			parts = append(parts, Reverse(rightSlice, axis))
		}

		result = Concatenate(parts, axis)
	}
	return result
}
