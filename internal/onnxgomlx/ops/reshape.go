// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Reshape", convertReshape)
}

type reshapeDimKind int

const (
	reshapeDimUnknown reshapeDimKind = iota // arbitrary runtime value (could be -1, 0, or >0)
	reshapeDimStatic                        // compile-time static value (may be -1, 0, or >0)
	reshapeDimAxisRef                       // exact axis of srcNode at srcAxis (always >= 0, preserves AxisName)
	reshapeDimScaled                        // exact positive constant multiple: scale * srcNode.Dim(srcAxis) (always >= 0)
	reshapeDimNonNeg                        // runtime scalar expression provably >= 0 (never -1)
)

type reshapeDimInfo struct {
	kind      reshapeDimKind
	staticVal int
	srcNode   *Node // for reshapeDimAxisRef and reshapeDimScaled
	srcAxis   int   // for reshapeDimAxisRef and reshapeDimScaled
	scale     int   // for reshapeDimScaled (> 0)
	directVal *Node // optional already-converted 1-element node (avoids slicing Concat)
}

func (d reshapeDimInfo) isProvablyNonNegative() bool {
	switch d.kind {
	case reshapeDimAxisRef, reshapeDimScaled, reshapeDimNonNeg:
		return true
	case reshapeDimStatic:
		return d.staticVal >= 0
	default:
		return false
	}
}

const scaledAxisPrefix = "#onnx_scaled_"

func scaledAxisName(scale int, srcAxisName string) string {
	if srcAxisName == "" {
		return shapes.UniqueAxisName("#onnx_reshape")
	}
	return fmt.Sprintf("%s%d_%s", scaledAxisPrefix, scale, srcAxisName)
}

// parseScaledAxisName parses scaledAxisName(k, baseName) back into (k, baseName, true).
func parseScaledAxisName(axisName string) (scale int, baseName string, ok bool) {
	if !strings.HasPrefix(axisName, scaledAxisPrefix) {
		return 0, "", false
	}
	rest := strings.TrimPrefix(axisName, scaledAxisPrefix)
	idx := strings.IndexByte(rest, '_')
	if idx <= 0 || idx+1 >= len(rest) {
		return 0, "", false
	}
	k, err := strconv.Atoi(rest[:idx])
	if err != nil || k <= 0 {
		return 0, "", false
	}
	return k, rest[idx+1:], true
}

// isScaledAxisOf reports whether axisName was produced by scaledAxisName(k, baseName) for some k > 0.
func isScaledAxisOf(axisName, baseName string) bool {
	if baseName == "" {
		return false
	}
	_, base, ok := parseScaledAxisName(axisName)
	return ok && base == baseName
}

// resolveInferredDimFromOperand checks if a single InferredDim() axis in specs is
// algebraically identical to one dynamic axis of operand (after canceling matching
// dynamic axis names, scaled axes, and equal static dimension products). When proven,
// replacing InferredDim() with DimensionSpecFor(operand, remAxis) preserves the symbolic
// axis name (e.g. "batch" or "seq") instead of minting a fresh #inferred name.
func resolveInferredDimFromOperand(operand *Node, specs []DimensionSpec, inferredAxis int) bool {
	if inferredAxis < 0 || inferredAxis >= len(specs) {
		return false
	}
	opShape := operand.Shape()
	opStaticProd := 1
	opDynAxes := make(map[string][]int)
	for axis, d := range opShape.Dimensions {
		if d == 0 {
			return false
		}
		if d > 0 {
			opStaticProd *= d
			continue
		}
		name := opShape.AxisName(axis)
		if name == "" {
			return false
		}
		opDynAxes[name] = append(opDynAxes[name], axis)
	}

	targetStaticProd := 1
	for i, spec := range specs {
		if i == inferredAxis {
			continue
		}
		if spec.IsStatic() {
			if spec.Static() <= 0 {
				return false
			}
			targetStaticProd *= spec.Static()
			continue
		}
		name := spec.AxisName()
		if name == "" {
			return false
		}
		if axes := opDynAxes[name]; len(axes) > 0 {
			opDynAxes[name] = axes[1:]
			continue
		}
		if k, base, ok := parseScaledAxisName(name); ok {
			if axes := opDynAxes[base]; len(axes) > 0 {
				opDynAxes[base] = axes[1:]
				targetStaticProd *= k
				continue
			}
		}
		return false
	}

	if opStaticProd != targetStaticProd {
		return false
	}
	remAxis := -1
	for _, axes := range opDynAxes {
		for _, a := range axes {
			if remAxis >= 0 {
				return false
			}
			remAxis = a
		}
	}
	if remAxis < 0 {
		return false
	}
	specs[inferredAxis] = DimensionSpecFor(operand, remAxis)
	return true
}

// dynamicReshapeOrIdentity returns operand directly if specs already match operand's
// shape and dynamic axis names, otherwise emits DynamicReshape.
func dynamicReshapeOrIdentity(operand *Node, specs []DimensionSpec) *Node {
	opShape := operand.Shape()
	if len(specs) == opShape.Rank() {
		identical := true
		for i, spec := range specs {
			d := opShape.Dimensions[i]
			if spec.IsStatic() {
				if d != spec.Static() {
					identical = false
					break
				}
			} else {
				name := spec.AxisName()
				if d != shapes.DynamicDim || name == "" || opShape.AxisName(i) != name {
					identical = false
					break
				}
			}
		}
		if identical {
			return operand
		}
	}
	return DynamicReshape(operand, specs...)
}

// zeroImpliesOperandAxisZero reports whether knowing that a target dimension derived from
// srcAxisName (either directly or as k * srcAxisName for k > 0) equals 0 guarantees that
// operand.Shape().Dim(axis) is also 0 (so ONNX allowzero=0 replacement is a provable no-op).
func zeroImpliesOperandAxisZero(operand *Node, axis int, srcAxisName string) bool {
	if axis >= operand.Rank() {
		return true
	}
	if operand.Shape().Dim(axis) == 0 {
		return true
	}
	if srcAxisName == "" {
		return false
	}
	opAxisName := operand.Shape().AxisName(axis)
	return opAxisName == srcAxisName || isScaledAxisOf(opAxisName, srcAxisName)
}

// convertReshape converts an ONNX Reshape node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Reshape.html
func convertReshape(ctx *onnxgomlx.OpContext) *Node {
	m, convertedOutputs, node, inputs := ctx.Model, ctx.ConvertedOutputs, ctx.Node, ctx.Inputs
	operand := inputs[0]
	if !inputs[1].DType().IsInt() {
		exceptions.Panicf("shape must be integer, got %s for node %s", inputs[1].DType(), onnxgomlx.NodeToString(node))
	}
	allowZero := onnxgomlx.GetIntAttrOr(node, "allowzero", 0)

	dimsT, err := m.MaterializeConstantExpression(node.Input[1], convertedOutputs)
	if err != nil {
		infos := analyzeReshapeTarget(m, convertedOutputs, node.Input[1], inputs[1].Shape().Dim(0))
		return runtimeReshape(operand, inputs[1], allowZero, infos)
	}
	dims := onnxgomlx.TensorToInts(dimsT)
	if operand.Shape().IsDynamic() {
		specs := make([]DimensionSpec, len(dims))
		inferred := false
		for axis, dim := range dims {
			switch {
			case dim == 0 && allowZero == 0:
				if axis >= operand.Rank() {
					exceptions.Panicf("Reshape: zero-copy axis %d exceeds input rank %d", axis, operand.Rank())
				}
				specs[axis] = DimensionSpecFor(operand, axis)
			case dim == -1:
				if inferred {
					exceptions.Panicf("Reshape: multiple inferred (-1) dimensions in %v", dims)
				}
				inferred = true
				specs[axis] = InferredDim()
			case dim >= 0:
				specs[axis] = StaticDim(dim)
			default:
				exceptions.Panicf("Reshape: invalid dimension %d", dim)
			}
		}
		if inferred {
			for axis, dim := range dims {
				if dim == -1 {
					resolveInferredDimFromOperand(operand, specs, axis)
					break
				}
			}
		}
		return dynamicReshapeOrIdentity(operand, specs)
	}
	if allowZero == 0 {
		for newAxis, dim := range dims {
			if dim == 0 && newAxis < operand.Rank() {
				dims[newAxis] = operand.Shape().Dim(newAxis)
			}
		}
	}
	return Reshape(operand, dims...)
}

func shapeNodeAxisRange(m *onnxgomlx.Model, convertedOutputs map[string]*Node, shapeNode *protos.NodeProto) (xNode *Node, inShape shapes.Shape, start, end int, ok bool) {
	if shapeNode == nil || shapeNode.OpType != "Shape" || len(shapeNode.Input) == 0 || shapeNode.Input[0] == "" {
		return nil, shapes.Shape{}, 0, 0, false
	}
	if origIn, found := convertedOutputs[shapeNode.Input[0]]; found && origIn != nil {
		xNode = origIn
		inShape = origIn.Shape()
	} else if m.Proto.Graph != nil {
		inShape = m.InferShapeForName(shapeNode.Input[0])
	}
	if inShape.Dimensions == nil {
		return nil, shapes.Shape{}, 0, 0, false
	}
	inRank := len(inShape.Dimensions)
	start = onnxgomlx.GetIntAttrOr(shapeNode, "start", 0)
	end = onnxgomlx.GetIntAttrOr(shapeNode, "end", inRank)
	if start < 0 {
		start += inRank
	}
	if end < 0 {
		end += inRank
	}
	start = min(max(start, 0), inRank)
	end = min(max(end, start), inRank)
	return xNode, inShape, start, end, true
}

func reshapeDimFromSourceAxis(xNode *Node, inShape shapes.Shape, origAxis int) reshapeDimInfo {
	if origAxis < 0 || origAxis >= len(inShape.Dimensions) {
		return reshapeDimInfo{}
	}
	if d := inShape.Dimensions[origAxis]; d >= 0 {
		return reshapeDimInfo{kind: reshapeDimStatic, staticVal: d}
	}
	if xNode != nil && origAxis < xNode.Rank() {
		return reshapeDimInfo{kind: reshapeDimAxisRef, srcNode: xNode, srcAxis: origAxis}
	}
	return reshapeDimInfo{}
}

// reshapeTargetStaticDims recovers statically known entries from a partially dynamic
// shape target such as Concat(Shape(x)[0], 4, 64) so known feature/head widths stay static.
func reshapeTargetStaticDims(m *onnxgomlx.Model, convertedOutputs map[string]*Node, name string, rank int) ([]int, []bool) {
	if rank < 0 {
		return nil, nil
	}
	infos := analyzeReshapeTarget(m, convertedOutputs, name, rank)
	dims := make([]int, rank)
	known := make([]bool, rank)
	for i, info := range infos {
		if info.kind == reshapeDimStatic {
			dims[i] = info.staticVal
			known[i] = true
		}
	}
	return dims, known
}

// analyzeReshapeTarget recovers static constants, symbolic source axes, scaled axes (e.g. batch*heads),
// and provably non-negative runtime expressions from a partially dynamic Reshape target.
// Preserving axis names avoids unnecessary downstream DynamicBroadcastInDim copies, and proving
// non-negativity allows runtimeReshape to omit the expensive runtime -1-inference subgraph.
func analyzeReshapeTarget(m *onnxgomlx.Model, convertedOutputs map[string]*Node, name string, rank int) []reshapeDimInfo {
	if rank < 0 {
		return nil
	}
	infos := make([]reshapeDimInfo, rank)
	if rank == 0 || name == "" {
		return infos
	}
	if value, err := m.MaterializeConstantExpression(name, convertedOutputs); err == nil {
		values := onnxgomlx.TensorToInts(value)
		if len(values) == rank {
			for i, v := range values {
				infos[i] = reshapeDimInfo{kind: reshapeDimStatic, staticVal: v}
			}
			return infos
		}
	}
	node, ok := m.NodeOutputToNode[name]
	if !ok {
		return infos
	}

	switch node.OpType {
	case "Shape":
		xNode, inShape, start, end, valid := shapeNodeAxisRange(m, convertedOutputs, node)
		if valid && end-start == rank {
			for i := range rank {
				infos[i] = reshapeDimFromSourceAxis(xNode, inShape, start+i)
			}
		}
		return infos

	case "Gather":
		if len(node.Input) < 2 || node.Input[0] == "" || node.Input[1] == "" {
			return infos
		}
		if axis := onnxgomlx.GetIntAttrOr(node, "axis", 0); axis != 0 && axis != -1 {
			return infos
		}
		shapeNode := m.NodeOutputToNode[node.Input[0]]
		xNode, inShape, start, end, valid := shapeNodeAxisRange(m, convertedOutputs, shapeNode)
		if !valid {
			return infos
		}
		idxT, err := m.MaterializeConstantExpression(node.Input[1], convertedOutputs)
		if err != nil || !idxT.DType().IsInt() {
			return infos
		}
		indices := onnxgomlx.TensorToInts(idxT)
		if len(indices) != rank {
			return infos
		}
		sliceLen := end - start
		for i, idx := range indices {
			if idx < 0 {
				idx += sliceLen
			}
			if idx >= 0 && idx < sliceLen {
				infos[i] = reshapeDimFromSourceAxis(xNode, inShape, start+idx)
			}
		}
		return infos

	case "Slice":
		if len(node.Input) < 1 || node.Input[0] == "" {
			return infos
		}
		shapeNode := m.NodeOutputToNode[node.Input[0]]
		xNode, inShape, start, end, valid := shapeNodeAxisRange(m, convertedOutputs, shapeNode)
		if !valid {
			return infos
		}
		var starts, ends []int64
		axes := []int{0}
		steps := []int{1}
		if m.GetOpsetVersion(10) < 10 {
			starts = onnxgomlx.GetInt64sAttrOr(node, "starts", nil)
			ends = onnxgomlx.GetInt64sAttrOr(node, "ends", nil)
			if attrAxes := onnxgomlx.GetIntsAttrOr(node, "axes", nil); len(attrAxes) > 0 {
				axes = attrAxes
			}
		} else {
			if len(node.Input) < 3 || node.Input[1] == "" || node.Input[2] == "" {
				return infos
			}
			sT, errS := m.MaterializeConstantExpression(node.Input[1], convertedOutputs)
			eT, errE := m.MaterializeConstantExpression(node.Input[2], convertedOutputs)
			if errS != nil || errE != nil || !sT.DType().IsInt() || !eT.DType().IsInt() {
				return infos
			}
			starts = onnxgomlx.TensorToInt64s(sT)
			ends = onnxgomlx.TensorToInt64s(eT)
			if len(node.Input) >= 4 && node.Input[3] != "" {
				aT, errA := m.MaterializeConstantExpression(node.Input[3], convertedOutputs)
				if errA != nil || !aT.DType().IsInt() {
					return infos
				}
				axes = onnxgomlx.TensorToInts(aT)
			}
			if len(node.Input) >= 5 && node.Input[4] != "" {
				stT, errSt := m.MaterializeConstantExpression(node.Input[4], convertedOutputs)
				if errSt != nil || !stT.DType().IsInt() {
					return infos
				}
				steps = onnxgomlx.TensorToInts(stT)
			}
		}
		if len(starts) != 1 || len(ends) != 1 || len(axes) != 1 || len(steps) != 1 ||
			(axes[0] != 0 && axes[0] != -1) || steps[0] == 0 {
			return infos
		}
		sliceLen := int64(end - start)
		s, e, step := starts[0], ends[0], int64(steps[0])
		if s < 0 {
			s += sliceLen
		}
		if e < 0 {
			e += sliceLen
		}
		var pos []int
		if step > 0 {
			s = max(int64(0), min(s, sliceLen))
			e = max(int64(0), min(e, sliceLen))
			for idx := s; idx < e; idx += step {
				pos = append(pos, int(idx))
			}
		} else {
			s = min(sliceLen-1, max(int64(0), s))
			e = min(sliceLen-1, max(int64(-1), e))
			for idx := s; idx > e; idx += step {
				pos = append(pos, int(idx))
			}
		}
		if len(pos) != rank {
			return infos
		}
		for i, idx := range pos {
			infos[i] = reshapeDimFromSourceAxis(xNode, inShape, start+idx)
		}
		return infos

	case "Unsqueeze", "Squeeze", "Reshape", "Identity":
		if len(node.Input) == 0 || node.Input[0] == "" {
			return infos
		}
		return analyzeReshapeTarget(m, convertedOutputs, node.Input[0], rank)

	case "Cast":
		if len(node.Input) == 0 || node.Input[0] == "" {
			return infos
		}
		if inNode := convertedOutputs[node.Input[0]]; inNode != nil && inNode.DType().IsInt() {
			return analyzeReshapeTarget(m, convertedOutputs, node.Input[0], rank)
		}
		return infos

	case "Mul":
		if rank != 1 || len(node.Input) < 2 {
			return infos
		}
		lhs := analyzeReshapeTarget(m, convertedOutputs, node.Input[0], 1)[0]
		rhs := analyzeReshapeTarget(m, convertedOutputs, node.Input[1], 1)[0]
		if lhs.kind == reshapeDimStatic && rhs.kind == reshapeDimStatic {
			infos[0] = reshapeDimInfo{kind: reshapeDimStatic, staticVal: lhs.staticVal * rhs.staticVal}
			return infos
		}
		if rhs.kind == reshapeDimStatic && rhs.staticVal > 0 {
			switch lhs.kind {
			case reshapeDimAxisRef:
				infos[0] = reshapeDimInfo{kind: reshapeDimScaled, srcNode: lhs.srcNode, srcAxis: lhs.srcAxis, scale: rhs.staticVal}
				return infos
			case reshapeDimScaled:
				infos[0] = reshapeDimInfo{kind: reshapeDimScaled, srcNode: lhs.srcNode, srcAxis: lhs.srcAxis, scale: lhs.scale * rhs.staticVal}
				return infos
			}
		}
		if lhs.kind == reshapeDimStatic && lhs.staticVal > 0 {
			switch rhs.kind {
			case reshapeDimAxisRef:
				infos[0] = reshapeDimInfo{kind: reshapeDimScaled, srcNode: rhs.srcNode, srcAxis: rhs.srcAxis, scale: lhs.staticVal}
				return infos
			case reshapeDimScaled:
				infos[0] = reshapeDimInfo{kind: reshapeDimScaled, srcNode: rhs.srcNode, srcAxis: rhs.srcAxis, scale: rhs.scale * lhs.staticVal}
				return infos
			}
		}
		if lhs.isProvablyNonNegative() && rhs.isProvablyNonNegative() {
			infos[0] = reshapeDimInfo{kind: reshapeDimNonNeg, directVal: convertedOutputs[name]}
		}
		return infos

	case "Add":
		if rank != 1 || len(node.Input) < 2 {
			return infos
		}
		lhs := analyzeReshapeTarget(m, convertedOutputs, node.Input[0], 1)[0]
		rhs := analyzeReshapeTarget(m, convertedOutputs, node.Input[1], 1)[0]
		if lhs.kind == reshapeDimStatic && rhs.kind == reshapeDimStatic {
			infos[0] = reshapeDimInfo{kind: reshapeDimStatic, staticVal: lhs.staticVal + rhs.staticVal}
			return infos
		}
		if lhs.isProvablyNonNegative() && rhs.isProvablyNonNegative() {
			infos[0] = reshapeDimInfo{kind: reshapeDimNonNeg, directVal: convertedOutputs[name]}
		}
		return infos

	case "Where":
		// Recognizes the PyTorch ONNX export pattern for tensor.expand(..., -1):
		//   Where(Equal(a, b), x, y)
		// e.g. Where(Equal([batch, -1], [-1, -1]), [1, 1], [batch, -1]) -> [batch, 1].
		if len(node.Input) < 3 {
			return infos
		}
		condNode := m.NodeOutputToNode[node.Input[0]]
		if condNode == nil || condNode.OpType != "Equal" || len(condNode.Input) < 2 {
			return infos
		}
		lhsInfos := analyzeReshapeTarget(m, convertedOutputs, condNode.Input[0], rank)
		rhsInfos := analyzeReshapeTarget(m, convertedOutputs, condNode.Input[1], rank)
		xInfos := analyzeReshapeTarget(m, convertedOutputs, node.Input[1], rank)
		yInfos := analyzeReshapeTarget(m, convertedOutputs, node.Input[2], rank)
		for i := range rank {
			l, r := lhsInfos[i], rhsInfos[i]
			switch {
			case l.kind == reshapeDimStatic && r.kind == reshapeDimStatic:
				if l.staticVal == r.staticVal {
					infos[i] = xInfos[i]
				} else {
					infos[i] = yInfos[i]
				}
			case l.kind == reshapeDimStatic && l.staticVal < 0 && r.isProvablyNonNegative():
				infos[i] = yInfos[i]
			case r.kind == reshapeDimStatic && r.staticVal < 0 && l.isProvablyNonNegative():
				infos[i] = yInfos[i]
			}
		}
		return infos

	case "Concat":
		if axis := onnxgomlx.GetIntAttrOr(node, "axis", 0); axis != 0 && axis != -1 {
			return infos
		}
		index := 0
		for _, inputName := range node.Input {
			if inputName == "" {
				continue
			}
			var count int
			if value, err := m.MaterializeConstantExpression(inputName, convertedOutputs); err == nil {
				values := onnxgomlx.TensorToInts(value)
				for _, v := range values {
					if index >= rank {
						return make([]reshapeDimInfo, rank)
					}
					infos[index] = reshapeDimInfo{kind: reshapeDimStatic, staticVal: v}
					index++
				}
				continue
			}
			input := convertedOutputs[inputName]
			if input == nil {
				return make([]reshapeDimInfo, rank)
			}
			count = 1
			for _, dim := range input.Shape().Dimensions {
				if dim < 0 {
					return make([]reshapeDimInfo, rank)
				}
				count *= dim
			}
			if index+count > rank {
				return make([]reshapeDimInfo, rank)
			}
			subInfos := analyzeReshapeTarget(m, convertedOutputs, inputName, count)
			copy(infos[index:index+count], subInfos)
			index += count
		}
		if index != rank {
			return make([]reshapeDimInfo, rank)
		}
		return infos

	default:
		return infos
	}
}

func runtimeReshape(operand, shape *Node, allowZero int, infos []reshapeDimInfo) *Node {
	if shape.Rank() != 1 || shape.Shape().Dim(0) < 0 {
		exceptions.Panicf("Reshape: target rank must be statically known, got %s", shape.Shape())
	}
	rank := shape.Shape().Dim(0)
	if rank == 0 {
		return Reshape(operand)
	}

	g := operand.Graph()
	specs := make([]DimensionSpec, rank)
	adjusted := make([]*Node, rank)
	resolved := make([]bool, rank)
	axisNames := make([]string, rank)
	staticInferredAxis := -1
	unresolvedCount := 0
	mayHaveRuntimeNegOne := false

	for axis := range rank {
		var info reshapeDimInfo
		if axis < len(infos) {
			info = infos[axis]
		}
		switch info.kind {
		case reshapeDimStatic:
			dim := info.staticVal
			switch {
			case dim > 0:
				specs[axis] = StaticDim(dim)
				adjusted[axis] = Scalar(g, dtypes.Int64, dim)
				resolved[axis] = true
				continue
			case dim == 0 && allowZero == 0 && axis < operand.Rank():
				specs[axis] = DimensionSpecFor(operand, axis)
				adjusted[axis] = DimensionSize(operand, axis)
				resolved[axis] = true
				continue
			case dim == 0:
				specs[axis] = StaticDim(0)
				adjusted[axis] = ScalarZero(g, dtypes.Int64)
				resolved[axis] = true
				continue
			case dim == -1:
				if staticInferredAxis >= 0 {
					exceptions.Panicf("Reshape: multiple inferred (-1) dimensions")
				}
				staticInferredAxis = axis
				specs[axis] = InferredDim()
				resolved[axis] = true
				continue
			}

		case reshapeDimAxisRef:
			if info.srcNode != nil && info.srcNode.Graph() == g {
				srcName := info.srcNode.Shape().AxisName(info.srcAxis)
				if allowZero != 0 || zeroImpliesOperandAxisZero(operand, axis, srcName) {
					specs[axis] = DimensionSpecFor(info.srcNode, info.srcAxis)
					adjusted[axis] = DimensionSize(info.srcNode, info.srcAxis)
					resolved[axis] = true
					continue
				}
				val := ConvertDType(DimensionSize(info.srcNode, info.srcAxis), dtypes.Int64)
				val = Where(Equal(val, ScalarZero(g, dtypes.Int64)), ConvertDType(DimensionSize(operand, axis), dtypes.Int64), val)
				adjusted[axis] = val
				unresolvedCount++
				continue
			}

		case reshapeDimScaled:
			if info.srcNode != nil && info.srcNode.Graph() == g {
				srcName := info.srcNode.Shape().AxisName(info.srcAxis)
				dimNode := DimensionSize(info.srcNode, info.srcAxis)
				val := Mul(dimNode, Scalar(g, dimNode.DType(), int64(info.scale)))
				if allowZero != 0 || zeroImpliesOperandAxisZero(operand, axis, srcName) {
					name := scaledAxisName(info.scale, srcName)
					specs[axis] = NamedDynamicDim(name, val)
					adjusted[axis] = val
					resolved[axis] = true
					continue
				}
				valI64 := ConvertDType(val, dtypes.Int64)
				valI64 = Where(Equal(valI64, ScalarZero(g, dtypes.Int64)), ConvertDType(DimensionSize(operand, axis), dtypes.Int64), valI64)
				adjusted[axis] = valI64
				unresolvedCount++
				continue
			}
		}

		unresolvedCount++
		if !info.isProvablyNonNegative() {
			mayHaveRuntimeNegOne = true
		}
		var val *Node
		if info.directVal != nil && info.directVal.Graph() == g && info.directVal.Shape().Size() == 1 {
			val = ConvertDType(Reshape(info.directVal), dtypes.Int64)
		} else {
			val = ConvertDType(Reshape(Slice(shape, AxisRange(axis, axis+1))), dtypes.Int64)
		}
		if allowZero == 0 && axis < operand.Rank() {
			val = Where(Equal(val, ScalarZero(g, dtypes.Int64)), ConvertDType(DimensionSize(operand, axis), dtypes.Int64), val)
		}
		adjusted[axis] = val
	}

	if unresolvedCount > 0 && staticInferredAxis < 0 && mayHaveRuntimeNegOne {
		negOne := Scalar(g, dtypes.Int64, -1)
		one := Scalar(g, dtypes.Int64, 1)
		nonNegProduct := one
		for axis := range rank {
			a := ConvertDType(adjusted[axis], dtypes.Int64)
			factor := Where(Equal(a, negOne), one, a)
			nonNegProduct = Mul(nonNegProduct, factor)
		}
		totalSize := ConvertDType(ReduceMultiply(DynamicShape(operand)), dtypes.Int64)
		inferred := Div(totalSize, MaxScalar(nonNegProduct, 1))
		for axis := range rank {
			if resolved[axis] {
				continue
			}
			a := ConvertDType(adjusted[axis], dtypes.Int64)
			val := Where(Equal(a, negOne), inferred, a)
			name := axisNames[axis]
			if name == "" {
				name = shapes.UniqueAxisName("#onnx_reshape")
			}
			specs[axis] = NamedDynamicDim(name, val)
		}
	} else if unresolvedCount > 0 {
		for axis := range rank {
			if resolved[axis] {
				continue
			}
			name := axisNames[axis]
			if name == "" {
				name = shapes.UniqueAxisName("#onnx_reshape")
			}
			specs[axis] = NamedDynamicDim(name, adjusted[axis])
		}
	}

	if staticInferredAxis >= 0 {
		resolveInferredDimFromOperand(operand, specs, staticInferredAxis)
	}
	return dynamicReshapeOrIdentity(operand, specs)
}

func runtimeConstantOfShapeWithInfos(valueN, shape *Node, infos []reshapeDimInfo) *Node {
	if shape.Rank() != 1 || shape.Shape().Dim(0) < 0 {
		exceptions.Panicf("ConstantOfShape: target shape rank must be statically known, got %s", shape.Shape())
	}
	rank := shape.Shape().Dim(0)
	if rank == 0 {
		return valueN
	}
	g := valueN.Graph()
	specs := make([]DimensionSpec, rank)
	for axis := range rank {
		var info reshapeDimInfo
		if axis < len(infos) {
			info = infos[axis]
		}
		switch info.kind {
		case reshapeDimStatic:
			if info.staticVal >= 0 {
				specs[axis] = StaticDim(info.staticVal)
				continue
			}
		case reshapeDimAxisRef:
			if info.srcNode != nil && info.srcNode.Graph() == g {
				specs[axis] = DimensionSpecFor(info.srcNode, info.srcAxis)
				continue
			}
		case reshapeDimScaled:
			if info.srcNode != nil && info.srcNode.Graph() == g {
				dimNode := DimensionSize(info.srcNode, info.srcAxis)
				val := Mul(dimNode, Scalar(g, dimNode.DType(), int64(info.scale)))
				specs[axis] = NamedDynamicDim(scaledAxisName(info.scale, info.srcNode.Shape().AxisName(info.srcAxis)), val)
				continue
			}
		}
		var target *Node
		if info.directVal != nil && info.directVal.Graph() == g && info.directVal.Shape().Size() == 1 {
			target = ConvertDType(Reshape(info.directVal), dtypes.Int64)
		} else {
			target = ConvertDType(Reshape(Slice(shape, AxisRange(axis, axis+1))), dtypes.Int64)
		}
		specs[axis] = NamedDynamicDim(shapes.UniqueAxisName("#onnx_const_of_shape"), target)
	}
	return DynamicBroadcastInDim(valueN, nil, specs...)
}

func runtimeExpandWithInfos(operand, shape *Node, infos []reshapeDimInfo) *Node {
	if shape.Rank() != 1 || shape.Shape().Dim(0) < 0 {
		exceptions.Panicf("Expand: target shape rank must be statically known, got %s", shape.Shape())
	}
	shapeRank := shape.Shape().Dim(0)
	rank := max(operand.Rank(), shapeRank)
	if rank == 0 {
		return operand
	}
	operand = ExpandLeftToRank(operand, rank)
	g := operand.Graph()
	specs := make([]DimensionSpec, rank)
	offset := rank - shapeRank
	for axis := range specs {
		if axis < offset {
			specs[axis] = DimensionSpecFor(operand, axis)
			continue
		}
		shapeIdx := axis - offset
		var info reshapeDimInfo
		if shapeIdx < len(infos) {
			info = infos[shapeIdx]
		}
		inDim := operand.Shape().Dim(axis)
		switch info.kind {
		case reshapeDimStatic:
			if info.staticVal >= 0 {
				tDim := info.staticVal
				if tDim == 1 {
					specs[axis] = DimensionSpecFor(operand, axis)
				} else {
					if inDim >= 0 && inDim != 1 && inDim != tDim {
						exceptions.Panicf("Expand: incompatible dimensions %d and %d at axis %d", inDim, tDim, axis)
					}
					specs[axis] = StaticDim(tDim)
				}
				continue
			}
		case reshapeDimAxisRef:
			if info.srcNode != nil && info.srcNode.Graph() == g {
				srcName := info.srcNode.Shape().AxisName(info.srcAxis)
				if inDim == 1 {
					specs[axis] = DimensionSpecFor(info.srcNode, info.srcAxis)
					continue
				}
				if inDim == shapes.DynamicDim && srcName != "" && operand.Shape().AxisName(axis) == srcName {
					specs[axis] = DimensionSpecFor(operand, axis)
					continue
				}
				size := ConvertDType(DimensionSize(operand, axis), dtypes.Int64)
				target := ConvertDType(DimensionSize(info.srcNode, info.srcAxis), dtypes.Int64)
				size = Where(Equal(target, ScalarOne(g, dtypes.Int64)), size, target)
				specs[axis] = NamedDynamicDim(shapes.UniqueAxisName("#onnx_expand"), size)
				continue
			}
		case reshapeDimScaled:
			if info.srcNode != nil && info.srcNode.Graph() == g && inDim == 1 {
				dimNode := DimensionSize(info.srcNode, info.srcAxis)
				val := Mul(dimNode, Scalar(g, dimNode.DType(), int64(info.scale)))
				specs[axis] = NamedDynamicDim(scaledAxisName(info.scale, info.srcNode.Shape().AxisName(info.srcAxis)), val)
				continue
			}
		}
		size := ConvertDType(DimensionSize(operand, axis), dtypes.Int64)
		var target *Node
		if info.directVal != nil && info.directVal.Graph() == g && info.directVal.Shape().Size() == 1 {
			target = ConvertDType(Reshape(info.directVal), dtypes.Int64)
		} else {
			target = ConvertDType(Reshape(Slice(shape, AxisRange(shapeIdx, shapeIdx+1))), dtypes.Int64)
		}
		size = Where(Equal(target, ScalarOne(g, dtypes.Int64)), size, target)
		specs[axis] = NamedDynamicDim(shapes.UniqueAxisName("#onnx_expand"), size)
	}
	return onnxgomlx.BroadcastWithSpecs(operand, specs)
}
