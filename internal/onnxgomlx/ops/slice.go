// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"math"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/pkg/errors"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Slice", convertSlice)
}

func isIotaTensor(t *tensors.Tensor, axis int) bool {
	if t == nil || !t.DType().IsInt() {
		return false
	}
	shape := t.Shape()
	if axis < 0 || axis >= shape.Rank() {
		return false
	}
	dimSize := shape.Dim(axis)
	if dimSize <= 0 {
		return false
	}

	stride := 1
	for i := axis + 1; i < shape.Rank(); i++ {
		stride *= shape.Dim(i)
	}

	if t.DType() == dtypes.Int64 {
		flat := tensors.MustCopyFlatData[int64](t)
		for idx, val := range flat {
			expected := int64((idx / stride) % dimSize)
			if val != expected {
				return false
			}
		}
		return true
	} else if t.DType() == dtypes.Int32 {
		flat := tensors.MustCopyFlatData[int32](t)
		for idx, val := range flat {
			expected := int32((idx / stride) % dimSize)
			if val != expected {
				return false
			}
		}
		return true
	}
	return false
}

func findDynamicDimensionSource(m *onnxgomlx.Model, outputName string, convertedOutputs map[string]*Node) (*Node, int, bool) {
	curr := outputName
	for {
		prod, found := m.NodeOutputToNode[curr]
		if !found || prod == nil {
			return nil, 0, false
		}
		switch prod.OpType {
		case "Unsqueeze", "Squeeze", "Reshape", "Identity", "Cast":
			if len(prod.Input) == 0 {
				return nil, 0, false
			}
			curr = prod.Input[0]
		case "Gather":
			if len(prod.Input) < 2 {
				return nil, 0, false
			}
			shapeOutputName := prod.Input[0]
			indicesInputName := prod.Input[1]
			shapeNode, foundShape := m.NodeOutputToNode[shapeOutputName]
			if !foundShape || shapeNode == nil || shapeNode.OpType != "Shape" {
				return nil, 0, false
			}
			if len(shapeNode.Input) == 0 {
				return nil, 0, false
			}
			sourceInputName := shapeNode.Input[0]
			sourceNode := convertedOutputs[sourceInputName]
			if sourceNode == nil || !sourceNode.Shape().IsDynamic() {
				return nil, 0, false
			}
			idxTensor, err := m.MaterializeConstantExpression(indicesInputName, convertedOutputs)
			if err != nil {
				return nil, 0, false
			}
			indices := onnxgomlx.TensorToInts(idxTensor)
			if len(indices) != 1 {
				return nil, 0, false
			}
			gatherIdx := indices[0]
			if gatherIdx < 0 {
				gatherIdx += sourceNode.Rank()
			}
			start := onnxgomlx.GetIntAttrOr(shapeNode, "start", 0)
			if start < 0 {
				start = sourceNode.Rank() + start
			}
			axis := start + gatherIdx
			if axis < 0 || axis >= sourceNode.Rank() {
				return nil, 0, false
			}
			return sourceNode, axis, true
		default:
			return nil, 0, false
		}
	}
}

// convertSlice converts an ONNX Slice node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Slice.html
func convertSlice(ctx *onnxgomlx.OpContext) *Node {
	m, convertedOutputs, node, inputs := ctx.Model, ctx.ConvertedOutputs, ctx.Node, ctx.Inputs
	if _, constT, hasDynamic, handled := m.InspectSliceFromShape(node, convertedOutputs); handled && !hasDynamic && constT != nil {
		defer constT.FinalizeAll()
		return ConstTensor(ctx.Graph, constT)
	}
	if m.GetOpsetVersion(10) < 10 {
		return convertLegacySlice(ctx)
	}
	if len(inputs) < 3 {
		exceptions.Panicf("Slice requires at least 3 inputs, got %d in node %s", len(inputs), onnxgomlx.NodeToString(node))
	}

	operand := inputs[0]
	rank := operand.Rank()

	var inputAxes []int
	if len(inputs) > 3 && inputs[3] != nil {
		axesT, err := m.MaterializeConstantExpression(node.Input[3], convertedOutputs)
		if err != nil {
			panic(errors.WithMessagef(err, "while converting 'axes' for node %s", onnxgomlx.NodeToString(node)))
		}
		inputAxes = onnxgomlx.TensorToInts(axesT)
	} else {
		// Per the ONNX spec, omitted axes defaults to [0, 1, ..., len(starts)-1].
		numAxes := rank
		if inputs[1] != nil && inputs[1].Rank() == 1 && inputs[1].Shape().Dim(0) >= 0 {
			numAxes = inputs[1].Shape().Dim(0)
		}
		inputAxes = make([]int, numAxes)
		for i := range numAxes {
			inputAxes[i] = i
		}
	}

	var inputSteps []int
	var stepsNode *Node
	if len(inputs) > 4 && inputs[4] != nil {
		stepsNode = inputs[4]
		if stepsT, err := m.MaterializeConstantExpression(node.Input[4], convertedOutputs); err == nil {
			inputSteps = onnxgomlx.TensorToInts(stepsT)
		}
	} else {
		inputSteps = make([]int, len(inputAxes))
		for i := range inputSteps {
			inputSteps[i] = 1
		}
	}
	if inputSteps == nil {
		return runtimeSlice(operand, inputs[1], inputs[2], stepsNode, inputAxes, nil)
	}

	startsT, errStarts := m.MaterializeConstantExpression(node.Input[1], convertedOutputs)
	endsT, errEnds := m.MaterializeConstantExpression(node.Input[2], convertedOutputs)
	if errEnds != nil {
		if convertedOutputs[node.Input[2]] != nil && len(inputAxes) == 1 && len(inputSteps) == 1 && inputSteps[0] > 0 && errStarts == nil {
			sliceAxis := inputAxes[0]
			if sliceAxis < 0 {
				sliceAxis += rank
			}
			operandT, _ := m.MaterializeConstantExpression(node.Input[0], convertedOutputs)
			if isIotaTensor(operandT, sliceAxis) {
				starts := onnxgomlx.TensorToInt64s(startsT)
				if len(starts) == 1 {
					return iotaFastPath(m, node.Input[2], convertedOutputs, operand, sliceAxis, starts[0], inputSteps[0])
				}
			}
		}
		return runtimeSlice(operand, inputs[1], inputs[2], stepsNode, inputAxes, inputSteps)
	}
	if errStarts != nil {
		return runtimeSlice(operand, inputs[1], inputs[2], stepsNode, inputAxes, inputSteps)
	}
	inputStarts := onnxgomlx.TensorToInt64s(startsT)
	inputEnds := onnxgomlx.TensorToInt64s(endsT)

	return staticSlice(operand, inputStarts, inputEnds, inputAxes, inputSteps, node)
}

// convertLegacySlice converts an opset <= 9 attribute-style Slice node: the
// node's only input is the data tensor, while starts/ends (and optional axes)
// are node attributes. The steps input/attribute was introduced in opset 10,
// so slices here always advance by 1.
func convertLegacySlice(ctx *onnxgomlx.OpContext) *Node {
	node, inputs := ctx.Node, ctx.Inputs
	if len(inputs) < 1 || inputs[0] == nil {
		exceptions.Panicf("Slice requires at least 1 input, got %d in node %s", len(inputs), onnxgomlx.NodeToString(node))
	}
	// Read starts/ends as []int64 (the attribute's own storage): converting to
	// []int would truncate open-ended bounds like math.MaxInt64 to -1 on
	// 32-bit platforms.
	starts := onnxgomlx.GetInt64sAttrOr(node, "starts", nil)
	ends := onnxgomlx.GetInt64sAttrOr(node, "ends", nil)
	if starts == nil || ends == nil {
		exceptions.Panicf("Slice (opset <= 9) requires 'starts' and 'ends' attributes in node %s", onnxgomlx.NodeToString(node))
	}
	axes := onnxgomlx.GetIntsAttrOr(node, "axes", nil)
	if len(axes) == 0 {
		axes = make([]int, len(starts))
		for i := range axes {
			axes[i] = i
		}
	}
	if len(ends) != len(starts) || len(axes) != len(starts) {
		exceptions.Panicf("Slice: starts, ends and axes must have the same length, got %d, %d and %d in node %s",
			len(starts), len(ends), len(axes), onnxgomlx.NodeToString(node))
	}
	steps := make([]int, len(starts))
	for i := range steps {
		steps[i] = 1
	}
	return staticSlice(inputs[0], starts, ends, axes, steps, node)
}

// staticSlice applies a Slice whose starts/ends/axes/steps are known as Go
// values. Starts/ends are int64 so open-ended bounds like math.MaxInt64
// survive untruncated on 32-bit platforms. Dynamic axes are sliced at runtime
// with synthesized int64 constants for their starts/ends subset.
func staticSlice(operand *Node, inputStarts, inputEnds []int64, inputAxes, inputSteps []int, node *protos.NodeProto) *Node {
	rank := operand.Rank()
	effectiveStarts := make([]int, rank)
	effectiveEnds := make([]int, rank)
	effectiveSteps := make([]int, rank)

	for i := range rank {
		effectiveStarts[i] = 0
		effectiveEnds[i] = operand.Shape().Dim(i)
		effectiveSteps[i] = 1
	}

	normalizedAxes := make([]int, len(inputAxes))
	for i, axis := range inputAxes {
		if axis < 0 {
			normalizedAxes[i] = axis + rank
		} else {
			normalizedAxes[i] = axis
		}

		if normalizedAxes[i] < 0 || normalizedAxes[i] >= rank {
			exceptions.Panicf("axis %d is out of bounds for tensor of rank %d in node %s",
				inputAxes[i], rank, onnxgomlx.NodeToString(node))
		}
	}

	// runtimeIdxs holds indices into inputAxes whose axis is dynamic and needs
	// a runtime slice; the remaining (static) axes are sliced statically below.
	var runtimeIdxs []int

	for i := range normalizedAxes {
		axis := normalizedAxes[i]
		start := inputStarts[i]
		end := inputEnds[i]
		step := inputSteps[i]
		dimSize := operand.Shape().Dim(axis)

		if dimSize < 0 {
			if start == 0 && end >= math.MaxInt32 && step == 1 {
				effectiveStarts[axis], effectiveEnds[axis], effectiveSteps[axis] = 0, -1, 1
				continue
			}
			runtimeIdxs = append(runtimeIdxs, i)
			continue
		}
		if step == 0 {
			panic(errors.Errorf("step cannot be 0 for axis %d in node %s", axis, onnxgomlx.NodeToString(node)))
		}

		dim64 := int64(dimSize)
		if start < 0 {
			start += dim64
		}
		if end < 0 {
			end += dim64
		}

		if step > 0 {
			start = max(0, min(start, dim64))
			end = max(0, min(end, dim64))
		} else {
			start = min(dim64-1, max(0, start))
			end = max(-1, min(end, dim64-1))
		}

		// After clamping the values fit in an int.
		effectiveStarts[axis] = int(start)
		effectiveEnds[axis] = int(end)
		effectiveSteps[axis] = step
	}

	var reversedAxes []int
	for i := range rank {
		if effectiveSteps[i] < 0 {
			dimSize := operand.Shape().Dim(i)
			reversedAxes = append(reversedAxes, i)
			effectiveStarts[i], effectiveEnds[i] = dimSize-1-effectiveStarts[i], dimSize-1-effectiveEnds[i]
			effectiveSteps[i] = -effectiveSteps[i]
		}
	}
	if len(reversedAxes) > 0 {
		operand = Reverse(operand, reversedAxes...)
	}

	if len(runtimeIdxs) > 0 {
		// Apply the static axes with a static Slice first — keeping their
		// dimensions static — and hand only the dynamic axes to runtimeSlice.
		// Slicing static axes never changes rank or axis order, so the axis
		// indices passed to runtimeSlice remain valid.
		needsSlice := false
		specs := make([]SliceAxisSpec, rank)
		for i := range rank {
			if operand.Shape().Dim(i) < 0 {
				specs[i] = AxisRange()
				continue
			}
			if effectiveStarts[i] >= effectiveEnds[i] {
				// Empty slice: AxisRange requires start <= end, so use an
				// explicitly empty range.
				specs[i] = AxisRange(0, 0)
				needsSlice = true
				continue
			}
			if effectiveStarts[i] != 0 || effectiveEnds[i] != operand.Shape().Dim(i) || effectiveSteps[i] != 1 {
				needsSlice = true
			}
			specs[i] = AxisRange(effectiveStarts[i], effectiveEnds[i]).Stride(effectiveSteps[i])
		}
		if needsSlice {
			operand = Slice(operand, specs...)
		}
		// Subset and reorder the dynamic axes' values to match runtimeSlice's
		// positional indexing of starts/ends/steps by the runtimeAxes order,
		// and synthesize int64 constants for them.
		runtimeAxes := make([]int, len(runtimeIdxs))
		runtimeStarts := make([]int64, len(runtimeIdxs))
		runtimeEnds := make([]int64, len(runtimeIdxs))
		runtimeSteps := make([]int, len(runtimeIdxs))
		for j, i := range runtimeIdxs {
			runtimeAxes[j] = normalizedAxes[i]
			runtimeStarts[j] = inputStarts[i]
			runtimeEnds[j] = inputEnds[i]
			runtimeSteps[j] = inputSteps[i]
		}
		return runtimeSlice(operand, Const(operand.Graph(), runtimeStarts), Const(operand.Graph(), runtimeEnds), nil, runtimeAxes, runtimeSteps)
	}

	// Pure static path: detect empty slices from the effective per-axis values.
	// The sign-aware formulas below are equivalent before or after the
	// negative-step reversal above.
	emptySlice := false
	outputDims := make([]int, rank)
	for i := range rank {
		if operand.Shape().Dim(i) < 0 && effectiveStarts[i] == 0 && effectiveEnds[i] == -1 {
			outputDims[i] = -1
			continue
		}
		start := effectiveStarts[i]
		end := effectiveEnds[i]
		step := effectiveSteps[i]
		if step > 0 {
			if start >= end {
				emptySlice = true
				outputDims[i] = 0
			} else {
				outputDims[i] = (end - start + step - 1) / step
			}
		} else {
			if start <= end {
				emptySlice = true
				outputDims[i] = 0
			} else {
				outputDims[i] = (start - end + (-step) - 1) / (-step)
			}
		}
	}
	if emptySlice {
		if operand.Shape().IsDynamic() {
			outSpecs := make([]DimensionSpec, rank)
			for i, d := range outputDims {
				if d < 0 {
					outSpecs[i] = DimensionSpecFor(operand, i)
				} else {
					outSpecs[i] = StaticDim(d)
				}
			}
			return DynamicBroadcastInDim(ScalarZero(operand.Graph(), operand.DType()), nil, outSpecs...)
		}
		return Zeros(operand.Graph(), shapes.Make(operand.DType(), outputDims...))
	}

	specs := make([]SliceAxisSpec, rank)
	for i := range rank {
		if operand.Shape().Dim(i) < 0 {
			specs[i] = AxisRange()
		} else {
			specs[i] = AxisRange(effectiveStarts[i], effectiveEnds[i]).Stride(effectiveSteps[i])
		}
	}

	return Slice(operand, specs...)
}

// iotaFastPath returns the output of slicing a constant iota operand along
// sliceAxis with a constant start, positive step, and dynamically sized end:
// output[k] = start + k*step for k in [0, ceil(max(end-start, 0)/step)).
// When start == 0, step == 1, and end comes directly from Shape(src)->Gather,
// it preserves src's named dynamic axis via DimensionSpecFor. Otherwise it
// normalizes/clamps end against operand.Shape().Dim(sliceAxis) per ONNX rules.
func iotaFastPath(m *onnxgomlx.Model, endInputName string, convertedOutputs map[string]*Node, operand *Node, sliceAxis int, start int64, step int) *Node {
	g := operand.Graph()
	dimSize := int64(operand.Shape().Dim(sliceAxis))
	if start < 0 {
		start += dimSize
	}
	start = max(int64(0), min(start, dimSize))

	var endSpec DimensionSpec
	haveEndSpec := false
	if start == 0 && step == 1 {
		if dynSource, dynAxis, ok := findDynamicDimensionSource(m, endInputName, convertedOutputs); ok {
			endSpec = DimensionSpecFor(dynSource, dynAxis)
			haveEndSpec = true
		}
	}
	if !haveEndSpec {
		dt := g.DynamicDimDType()
		endNode := convertedOutputs[endInputName]
		end := ConvertDType(Reshape(endNode), dt)
		zero := ScalarZero(g, dt)
		sizeNode := Scalar(g, dt, dimSize)
		end = Where(LessThan(end, zero), Add(end, sizeNode), end)
		end = Min(Max(end, zero), sizeNode)
		length := Max(Sub(end, Scalar(g, dt, start)), zero)
		if step != 1 {
			length = Div(AddScalar(length, step-1), Scalar(g, dt, step))
		}
		endSpec = DynamicDim(length)
	}

	rank := operand.Rank()
	specs := make([]DimensionSpec, rank)
	for d := range rank {
		if d == sliceAxis {
			specs[d] = endSpec
		} else {
			specs[d] = DimensionSpecFor(operand, d)
		}
	}
	res := DynamicIota(g, operand.DType(), sliceAxis, specs...)
	if step != 1 {
		res = MulScalar(res, step)
	}
	if start != 0 {
		res = AddScalar(res, start)
	}
	return res
}

func runtimeSlice(operand, starts, ends, stepsNode *Node, axes, steps []int) *Node {
	for i, axis := range axes {
		axis = MustAdjustAxis(axis, operand)
		size := DimensionSize(operand, axis)
		g := size.Graph()
		dt := size.DType()
		start := ConvertDType(Reshape(Slice(starts, AxisRange(i, i+1))), dt)
		end := ConvertDType(Reshape(Slice(ends, AxisRange(i, i+1))), dt)
		zero := ScalarZero(g, dt)
		start = Where(LessThan(start, zero), Add(start, size), start)
		end = Where(LessThan(end, zero), Add(end, size), end)

		var length, stepNode *Node
		if steps != nil {
			step := steps[i]
			if step == 0 {
				exceptions.Panicf("Slice: step cannot be zero")
			}
			stepNode = Scalar(g, dt, step)
			if step > 0 {
				start = Min(Max(start, zero), size)
				end = Min(Max(end, zero), size)
				length = Div(AddScalar(Max(Sub(end, start), zero), step-1), stepNode)
			} else {
				last := AddScalar(size, -1)
				start = Min(MaxScalar(start, -1), last)
				end = Min(MaxScalar(end, -1), last)
				length = Div(AddScalar(Max(Sub(start, end), zero), -step-1), Scalar(g, dt, -step))
			}
		} else {
			stepNode = ConvertDType(Reshape(Slice(stepsNode, AxisRange(i, i+1))), dt)
			isPos := GreaterThan(stepNode, zero)
			posStart := Min(Max(start, zero), size)
			posEnd := Min(Max(end, zero), size)
			posLen := Div(Add(Max(Sub(posEnd, posStart), zero), AddScalar(stepNode, -1)), stepNode)

			last := AddScalar(size, -1)
			negStep := Neg(stepNode)
			negStart := Min(MaxScalar(start, -1), last)
			negEnd := Min(MaxScalar(end, -1), last)
			negLen := Div(Add(Max(Sub(negStart, negEnd), zero), AddScalar(negStep, -1)), negStep)

			start = Where(isPos, posStart, negStart)
			length = Where(isPos, posLen, negLen)
		}
		indices := DynamicIota(g, dt, 0, NamedDynamicDim(shapes.UniqueAxisName("#onnx_slice"), length))
		indices = Add(Mul(indices, stepNode), start)
		operand = ONNXGather(operand, indices, axis)
	}
	return operand
}
