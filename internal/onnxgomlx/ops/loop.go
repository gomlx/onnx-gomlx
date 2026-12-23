// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"fmt"
	"maps"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "Loop", onnxgomlx.OpSpec{
		Convert:         convertLoop,
		InferShape:      inferLoopShape,
		RequiresContext: true,
	})
}

func inferLoopShape(_ *onnxgomlx.Model, node *protos.NodeProto, outputName string, inferInput func(string) shapes.Shape) shapes.Shape {
	outIdx := -1
	for i, name := range node.Output {
		if name == outputName {
			outIdx = i
			break
		}
	}
	if outIdx < 0 {
		return shapes.Shape{}
	}
	numCarried := max(len(node.Input)-2, 0)
	if outIdx < numCarried {
		if s := inferInput(node.Input[2+outIdx]); !onnxgomlx.IsShapeUnknown(s) {
			return s
		}
	}
	bodyAttr := onnxgomlx.GetNodeAttr(node, "body", false)
	if bodyAttr == nil || bodyAttr.G == nil {
		return shapes.Shape{}
	}
	bodyOutIdx := 1 + outIdx
	if bodyOutIdx >= len(bodyAttr.G.Output) {
		return shapes.Shape{}
	}
	s := onnxgomlx.ShapeFromValueInfo(bodyAttr.G.Output[bodyOutIdx])
	if onnxgomlx.IsShapeUnknown(s) {
		return shapes.Shape{}
	}
	if outIdx >= numCarried {
		// Scan output has a leading trip-count axis prepended.
		dims := make([]int, 1+len(s.Dimensions))
		dims[0] = shapes.DynamicDim
		copy(dims[1:], s.Dimensions)
		return shapes.Shape{DType: s.DType, Dimensions: dims}
	}
	return s
}

// convertLoop converts an ONNX Loop node to a GoMLX While loop.
//
// Supports shape-invariant and (on backends with HasDynamicShapes) varying-shape
// loop-carried dependencies (e.g. autoregressive KV caches and growing token histories),
// outer-scope captures, optional M / cond, and both fixed-trip and dynamic/unbounded
// scan outputs.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Loop.html
func convertLoop(ctx *onnxgomlx.OpContext) *Node {
	scope, m, g, convertedOutputs, node, inputs := ctx.Scope, ctx.Model, ctx.Graph, ctx.ConvertedOutputs, ctx.Node, ctx.Inputs

	bodyAttr := onnxgomlx.GetNodeAttr(node, "body", true)
	if bodyAttr.Type != protos.AttributeProto_GRAPH || bodyAttr.G == nil {
		exceptions.Panicf("Loop: 'body' attribute must be a non-nil GRAPH in %s", onnxgomlx.NodeToString(node))
	}
	bodyGraph := bodyAttr.G

	numCarried := max(len(inputs)-2, 0)
	if len(bodyGraph.Input) != 2+numCarried {
		exceptions.Panicf("Loop: body graph must have %d inputs (iteration_num, cond, %d carried), got %d in %s",
			2+numCarried, numCarried, len(bodyGraph.Input), onnxgomlx.NodeToString(node))
	}
	if len(bodyGraph.Output) < 1+numCarried {
		exceptions.Panicf("Loop: body graph must have at least %d outputs (cond_out, %d carried), got %d in %s",
			1+numCarried, numCarried, len(bodyGraph.Output), onnxgomlx.NodeToString(node))
	}
	numScan := len(bodyGraph.Output) - 1 - numCarried
	if len(node.Output) > numCarried+numScan {
		exceptions.Panicf("Loop: node has %d outputs, but body produces only %d (%d carried + %d scan) in %s",
			len(node.Output), numCarried+numScan, numCarried, numScan, onnxgomlx.NodeToString(node))
	}

	// Parse optional trip count M (input 0).
	var tripCount *Node
	var staticM int64
	hasStaticM := false
	if len(inputs) > 0 && inputs[0] != nil {
		tripCount = normalizeLoopScalarInt64(inputs[0], node)
		if val, ok := tryMaterializeInt64(m, node.Input[0], convertedOutputs, tripCount); ok {
			staticM = val
			hasStaticM = true
		}
	}

	// Parse optional initial condition (input 1); defaults to true when omitted.
	var cond *Node
	var staticCond *bool
	if len(inputs) > 1 && inputs[1] != nil {
		cond = normalizeLoopScalarBool(inputs[1], node, "initial condition")
		staticCond = tryMaterializeBool(m, node.Input[1], convertedOutputs, cond)
	} else {
		cond = Const(g, true)
		tVal := true
		staticCond = &tVal
	}

	// Collect loop-carried initial values.
	vInitial := make([]*Node, numCarried)
	for i := range numCarried {
		if inputs[2+i] == nil {
			exceptions.Panicf("Loop: loop-carried input %d (%q) is nil in %s",
				i, node.Input[2+i], onnxgomlx.NodeToString(node))
		}
		vInitial[i] = inputs[2+i]
	}

	// Resolve any outer-scope nodes and model-level initializers in the parent graph
	// before entering the While closures so they are captured once rather than
	// duplicated as constants or recomputed on every iteration.
	m.PrepareSubGraphCaptures(scope, g, bodyGraph, convertedOutputs)

	// Identify which scan outputs are actually consumed by node.Output.
	var usedScanIndices []int
	for k := range numScan {
		if numCarried+k < len(node.Output) && node.Output[numCarried+k] != "" {
			usedScanIndices = append(usedScanIndices, k)
		}
	}

	// Identify write-only loop-carried dependencies (never read inside bodyGraph)
	// that start as a single-element placeholder (e.g. paddle2onnx dummy scalar
	// constants for set_value_* / undefined_var_*). Their initial value can be
	// broadcast to the body's fixed output shape so While stays shape-invariant.
	unreadCarried := findUnreadLoopCarriedInputs(bodyGraph, numCarried)
	var writeOnlyPlaceholders []int
	for _, i := range unreadCarried {
		if !vInitial[i].Shape().IsDynamic() && vInitial[i].Shape().Size() == 1 {
			declOut := onnxgomlx.ShapeFromValueInfo(bodyGraph.Output[1+i])
			if onnxgomlx.IsShapeUnknown(declOut) || !declOut.Equal(vInitial[i].Shape()) {
				writeOnlyPlaceholders = append(writeOnlyPlaceholders, i)
			}
		}
	}

	hasDynShapes := g.Backend().Capabilities().HasDynamicShapes()
	dynamicScanMode := len(usedScanIndices) > 0 && !hasStaticM
	var scanElemShapes []shapes.Shape
	var placeholderTargetShapes map[int]shapes.Shape
	if dynamicScanMode && !hasDynShapes {
		exceptions.Panicf("Loop: scan outputs with dynamic/unbounded trip count M require a backend with dynamic shapes support (backend %q does not support dynamic shapes) in %s",
			g.Backend().Name(), onnxgomlx.NodeToString(node))
	}
	if len(usedScanIndices) > 0 || len(writeOnlyPlaceholders) > 0 {
		scanElemShapes, placeholderTargetShapes = resolveLoopBodyShapes(
			m, scope, g, bodyGraph, vInitial, convertedOutputs, usedScanIndices, writeOnlyPlaceholders)
	}

	// Short-circuit guaranteed zero-iteration loops (M <= 0 or initial cond == false).
	if (hasStaticM && staticM <= 0) || (staticCond != nil && !*staticCond) {
		outputs := make([]*Node, numCarried+numScan)
		copy(outputs, vInitial)
		for idx, k := range usedScanIndices {
			outputs[numCarried+k] = allocateLoopScanBuffer(g, 0, scanElemShapes[idx], vInitial, convertedOutputs)
		}
		return publishLoopOutputs(node, outputs, convertedOutputs)
	}

	// Build While initial state: [iter, keepGoing, v_0..v_{N-1}, scanBuf_0..scanBuf_{U-1}].
	// For write-only single-element placeholders whose body output has a different
	// fixed shape of the same dtype, broadcast the placeholder to match the body output.
	loopInitialCarried := make([]*Node, numCarried)
	copy(loopInitialCarried, vInitial)
	for i, targetShape := range placeholderTargetShapes {
		if targetShape.DType == vInitial[i].DType() && !targetShape.Equal(vInitial[i].Shape()) {
			loopInitialCarried[i] = broadcastLoopPlaceholder(g, vInitial[i], targetShape, vInitial, convertedOutputs)
		}
	}

	// Determine the loop-carried parameter shapes for condFn and bodyFn.
	// On dynamic-shape backends, axes that grow/change across iterations are lifted to
	// dynamic axes via fixed-point symbolic probing.
	carriedParamShapes := make([]shapes.Shape, numCarried)
	for i, v := range loopInitialCarried {
		carriedParamShapes[i] = v.Shape().Clone()
	}
	if hasDynShapes && numCarried > 0 && loopCarriedMayVary(bodyGraph, loopInitialCarried) {
		var probedScanShapes []shapes.Shape
		carriedParamShapes, probedScanShapes = resolveLoopVaryingParamShapes(
			m, scope, g, bodyGraph, loopInitialCarried, convertedOutputs, usedScanIndices)
		if len(probedScanShapes) == len(usedScanIndices) && len(usedScanIndices) > 0 {
			scanElemShapes = probedScanShapes
		}
	}

	iter0 := Const(g, int64(0))
	initialState := make([]*Node, 0, 2+numCarried+len(usedScanIndices))
	stateParamShapes := make([]shapes.Shape, 0, 2+numCarried+len(usedScanIndices))
	initialState = append(initialState, iter0, cond)
	stateParamShapes = append(stateParamShapes, iter0.Shape().Clone(), cond.Shape().Clone())
	initialState = append(initialState, loopInitialCarried...)
	stateParamShapes = append(stateParamShapes, carriedParamShapes...)
	for idx := range usedScanIndices {
		if dynamicScanMode {
			buf := allocateLoopScanBuffer(g, 0, scanElemShapes[idx], vInitial, convertedOutputs)
			initialState = append(initialState, buf)
			pShape := buf.Shape().Clone()
			pShape.Dimensions[0] = shapes.DynamicDim
			if len(pShape.AxisNames) < pShape.Rank() {
				names := make([]string, pShape.Rank())
				copy(names, pShape.AxisNames)
				pShape.AxisNames = names
			}
			pShape.AxisNames[0] = shapes.UniqueAxisName("#onnx_loop_scan")
			stateParamShapes = append(stateParamShapes, pShape)
		} else {
			buf := allocateLoopScanBuffer(g, int(staticM), scanElemShapes[idx], vInitial, convertedOutputs)
			initialState = append(initialState, buf)
			stateParamShapes = append(stateParamShapes, buf.Shape().Clone())
		}
	}

	condFn := NewClosure(g, func(cg *Graph) []*Node {
		params := makeLoopStateParams(cg, "cond", stateParamShapes)
		iterParam, condParam := params[0], params[1]
		if tripCount != nil {
			return []*Node{LogicalAnd(condParam, LessThan(iterParam, tripCount))}
		}
		return []*Node{condParam}
	})

	bodyAlwaysTrue := false
	bodyFn := NewClosure(g, func(bodyG *Graph) []*Node {
		params := makeLoopStateParams(bodyG, "body", stateParamShapes)
		iterParam, condParam := params[0], params[1]
		vParams := params[2 : 2+numCarried]
		scanBufParams := params[2+numCarried:]

		bodyConvertedOutputs := maps.Clone(convertedOutputs)
		if name := bodyGraph.Input[0].Name; name != "" {
			bodyConvertedOutputs[name] = matchLoopScalarInputRank(iterParam, bodyGraph.Input[0])
		}
		if name := bodyGraph.Input[1].Name; name != "" {
			bodyConvertedOutputs[name] = matchLoopScalarInputRank(condParam, bodyGraph.Input[1])
		}
		for i := range numCarried {
			if name := bodyGraph.Input[2+i].Name; name != "" {
				bodyConvertedOutputs[name] = vParams[i]
			}
		}

		bodyResults := m.ConvertSubGraph(scope, bodyG, bodyGraph, bodyConvertedOutputs)
		condOut := normalizeLoopScalarBool(bodyResults[0], node, "body condition output")
		if condOut == condParam || (bodyGraph.Input[1].Name != "" && bodyGraph.Output[0].Name == bodyGraph.Input[1].Name) {
			bodyAlwaysTrue = true
		} else if condOut.Type() == NodeTypeConstant {
			if cv := condOut.ConstantValue(); cv != nil && cv.DType() == dtypes.Bool && cv.Size() == 1 {
				cv.ConstFlatData(func(flat any) {
					bodyAlwaysTrue = flat.([]bool)[0]
				})
			}
		}

		nextState := make([]*Node, 0, len(initialState))
		nextIter := Add(iterParam, Const(bodyG, int64(1)))
		nextState = append(nextState, nextIter, condOut)

		for i := range numCarried {
			vOut := bodyResults[1+i]
			expectedShape := carriedParamShapes[i]
			if !vOut.Shape().Equal(expectedShape) &&
				vOut.DType() == expectedShape.DType &&
				!vOut.Shape().IsDynamic() && !expectedShape.IsDynamic() &&
				vOut.Shape().Size() == 1 && expectedShape.Size() == 1 {
				vOut = Reshape(vOut, expectedShape.Dimensions...)
			}
			if !hasDynShapes {
				if !vOut.Shape().Equal(expectedShape) {
					exceptions.Panicf("Loop: loop-carried dependency %d (%q -> %q) changed shape across iterations from %s to %s; dynamic/growing-shape Loop state requires a backend with dynamic shapes support (backend %q does not support dynamic shapes) in %s",
						i, bodyGraph.Input[2+i].Name, bodyGraph.Output[1+i].Name,
						expectedShape, vOut.Shape(), g.Backend().Name(), onnxgomlx.NodeToString(node))
				}
			} else if !loopShapeCompatible(vOut.Shape(), expectedShape) {
				exceptions.Panicf("Loop: loop-carried dependency %d (%q -> %q) output shape %s is incompatible with loop state shape %s in %s",
					i, bodyGraph.Input[2+i].Name, bodyGraph.Output[1+i].Name,
					vOut.Shape(), expectedShape, onnxgomlx.NodeToString(node))
			}
			nextState = append(nextState, vOut)
		}

		for idx, k := range usedScanIndices {
			scanVal := bodyResults[1+numCarried+k]
			if !loopShapeCompatible(scanVal.Shape(), scanElemShapes[idx]) {
				exceptions.Panicf("Loop: scan output %d (%q) shape %s does not match expected element shape %s in %s",
					k, bodyGraph.Output[1+numCarried+k].Name,
					scanVal.Shape(), scanElemShapes[idx], onnxgomlx.NodeToString(node))
			}
			update := InsertAxes(scanVal, 0)
			if dynamicScanMode {
				nextState = append(nextState, Concatenate([]*Node{scanBufParams[idx], update}, 0))
			} else {
				startIndices := make([]*Node, update.Rank())
				startIndices[0] = iterParam
				for d := 1; d < len(startIndices); d++ {
					startIndices[d] = Const(bodyG, int64(0))
				}
				nextState = append(nextState, DynamicUpdateSlice(scanBufParams[idx], update, startIndices))
			}
		}
		return nextState
	})

	whileResults := While(condFn, bodyFn, initialState...)
	finalIter := whileResults[0]

	outputs := make([]*Node, numCarried+numScan)
	copy(outputs, whileResults[2:2+numCarried])

	if len(usedScanIndices) > 0 {
		if dynamicScanMode {
			for idx, k := range usedScanIndices {
				outputs[numCarried+k] = whileResults[2+numCarried+idx]
			}
		} else {
			fullTrips := staticCond != nil && *staticCond && bodyAlwaysTrue
			var trimIndices *Node
			if !fullTrips {
				if !hasDynShapes {
					exceptions.Panicf("Loop: scan outputs with data-dependent early exit require a backend with dynamic shapes support (backend %q does not support dynamic shapes) in %s",
						g.Backend().Name(), onnxgomlx.NodeToString(node))
				}
				dt := g.DynamicDimDType()
				trimIndices = DynamicIota(g, dt, 0,
					NamedDynamicDim(shapes.UniqueAxisName("#onnx_loop_scan"), ConvertDType(finalIter, dt)))
			}
			for idx, k := range usedScanIndices {
				buf := whileResults[2+numCarried+idx]
				if fullTrips {
					outputs[numCarried+k] = buf
				} else {
					outputs[numCarried+k] = ONNXGather(buf, trimIndices, 0)
				}
			}
		}
	}

	return publishLoopOutputs(node, outputs, convertedOutputs)
}

func makeLoopStateParams(g *Graph, prefix string, stateShapes []shapes.Shape) []*Node {
	params := make([]*Node, len(stateShapes))
	for i, s := range stateShapes {
		params[i] = Parameter(g, fmt.Sprintf("%s_state_%d", prefix, i), s)
	}
	return params
}

func loopShapeCompatible(candidate, param shapes.Shape) bool {
	if candidate.DType != param.DType || candidate.Rank() != param.Rank() {
		return false
	}
	for d, pDim := range param.Dimensions {
		if pDim >= 0 && candidate.Dimensions[d] != pDim {
			return false
		}
	}
	return true
}

func loopValueInfoDimParam(vi *protos.ValueInfoProto, axis int) string {
	if vi == nil || vi.Type == nil {
		return ""
	}
	tt, ok := vi.Type.Value.(*protos.TypeProto_TensorType)
	if !ok || tt.TensorType == nil || tt.TensorType.Shape == nil || axis >= len(tt.TensorType.Shape.Dim) {
		return ""
	}
	if dp, ok := tt.TensorType.Shape.Dim[axis].Value.(*protos.TensorShapeProto_Dimension_DimParam); ok {
		return dp.DimParam
	}
	return ""
}

// loopCarriedMayVary reports whether any loop-carried dependency has ONNX ValueInfoProto
// metadata suggesting its shape might change across iterations (missing/dynamic/differing dims).
func loopCarriedMayVary(bodyGraph *protos.GraphProto, loopInitialCarried []*Node) bool {
	for i, initN := range loopInitialCarried {
		inShape := onnxgomlx.ShapeFromValueInfo(bodyGraph.Input[2+i])
		outShape := onnxgomlx.ShapeFromValueInfo(bodyGraph.Output[1+i])
		if onnxgomlx.IsShapeUnknown(inShape) || onnxgomlx.IsShapeUnknown(outShape) {
			return true
		}
		if inShape.IsDynamic() || outShape.IsDynamic() {
			return true
		}
		if !inShape.Equal(initN.Shape()) || !outShape.Equal(initN.Shape()) {
			return true
		}
	}
	return false
}

// resolveLoopVaryingParamShapes performs a fixed-point symbolic probe of bodyGraph to find
// the minimal set of loop-carried axes that vary across iterations, lifting only those axes
// to dynamic dimensions (and sharing axis names across slots with identical symbolic DimParam
// and initial dimension, such as multi-layer KV caches).
func resolveLoopVaryingParamShapes(
	m *onnxgomlx.Model,
	scope *model.Scope,
	parentG *Graph,
	bodyGraph *protos.GraphProto,
	loopInitialCarried []*Node,
	convertedOutputs map[string]*Node,
	usedScanIndices []int,
) ([]shapes.Shape, []shapes.Shape) {
	numCarried := len(loopInitialCarried)
	paramShapes := make([]shapes.Shape, numCarried)
	for i, v := range loopInitialCarried {
		paramShapes[i] = v.Shape().Clone()
	}

	type sharedKey struct {
		dimParam string
		initDim  int
	}
	sharedAxes := make(map[sharedKey]string)

	liftAxis := func(i, d int) bool {
		if paramShapes[i].Dimensions[d] == shapes.DynamicDim {
			return false
		}
		initDim := loopInitialCarried[i].Shape().Dimensions[d]
		dimParam := loopValueInfoDimParam(bodyGraph.Input[2+i], d)
		var axisName string
		if dimParam != "" && dimParam != "?" {
			// Share axis name only for genuine symbolic ties; "?" is the ONNX wildcard for
			// an unknown dimension, not a tie between independent loop-carried axes.
			key := sharedKey{dimParam: dimParam, initDim: initDim}
			var ok bool
			axisName, ok = sharedAxes[key]
			if !ok {
				axisName = shapes.UniqueAxisName("#onnx_loop_" + dimParam)
				sharedAxes[key] = axisName
			}
		} else {
			axisName = shapes.UniqueAxisName("#onnx_loop_state")
		}
		s := paramShapes[i]
		s.Dimensions[d] = shapes.DynamicDim
		if len(s.AxisNames) < s.Rank() {
			names := make([]string, s.Rank())
			copy(names, s.AxisNames)
			s.AxisNames = names
		}
		s.AxisNames[d] = axisName
		paramShapes[i] = s
		return true
	}

	// Pre-lift axes that start at size 0 and declare a symbolic dynamic dimension in
	// bodyGraph.Input (e.g. empty KV caches [batch, heads, 0, head_dim] with past=?).
	// Do NOT pre-lift non-zero static dims based on DimParam name differences alone
	// (e.g. paddle2onnx gives every tensor a unique DynamicDimension.N even for
	// invariant static batch dimensions); let the round-0 probe detect actual changes.
	for i := range numCarried {
		s := paramShapes[i]
		inVI := bodyGraph.Input[2+i]
		for d := range s.Rank() {
			if s.Dimensions[d] == 0 && loopValueInfoDimParam(inVI, d) != "" {
				liftAxis(i, d)
			}
		}
	}

	freeRefs := onnxgomlx.CollectSubGraphFreeRefs(bodyGraph)
	var lastScanShapes []shapes.Shape

	for round := range 4 {
		var bodyOutShapes []shapes.Shape
		probeErr := exceptions.TryCatch[error](func() {
			probeG := NewGraph(parentG.Backend(), fmt.Sprintf("onnx_loop_varying_probe_%d", round))
			defer probeG.Finalize()

			probeOutputs := make(map[string]*Node)
			for idx, name := range freeRefs {
				orig, ok := convertedOutputs[name]
				if !ok || orig == nil {
					continue
				}
				if orig.Type() == NodeTypeConstant {
					if cVal := orig.ConstantValue(); cVal != nil {
						probeOutputs[name] = Const(probeG, cVal)
						continue
					}
				}
				probeOutputs[name] = Parameter(probeG, fmt.Sprintf("capture_%d", idx), orig.Shape())
			}
			iterParam := Parameter(probeG, "iter", shapes.Make(dtypes.Int64))
			condParam := Parameter(probeG, "cond", shapes.Make(dtypes.Bool))
			if name := bodyGraph.Input[0].Name; name != "" {
				probeOutputs[name] = matchLoopScalarInputRank(iterParam, bodyGraph.Input[0])
			}
			if name := bodyGraph.Input[1].Name; name != "" {
				probeOutputs[name] = matchLoopScalarInputRank(condParam, bodyGraph.Input[1])
			}
			for i, ps := range paramShapes {
				if name := bodyGraph.Input[2+i].Name; name != "" {
					probeOutputs[name] = Parameter(probeG, fmt.Sprintf("v_%d", i), ps)
				}
			}

			bodyResults := m.ConvertSubGraph(scope, probeG, bodyGraph, probeOutputs)
			if len(usedScanIndices) > 0 {
				lastScanShapes = make([]shapes.Shape, len(usedScanIndices))
				for idx, k := range usedScanIndices {
					lastScanShapes[idx] = bodyResults[1+numCarried+k].Shape().Clone()
				}
			}
			bodyOutShapes = make([]shapes.Shape, numCarried)
			for i := range numCarried {
				bodyOutShapes[i] = bodyResults[1+i].Shape().Clone()
			}
		})
		if probeErr != nil {
			// If probing failed before all declared dynamic input axes were lifted,
			// lift any remaining declared dynamic input axes and retry.
			lifted := false
			for i := range numCarried {
				inS := onnxgomlx.ShapeFromValueInfo(bodyGraph.Input[2+i])
				if onnxgomlx.IsShapeUnknown(inS) || inS.Rank() != paramShapes[i].Rank() {
					continue
				}
				for d, dim := range inS.Dimensions {
					if dim == shapes.DynamicDim && paramShapes[i].Dimensions[d] >= 0 {
						if liftAxis(i, d) {
							lifted = true
						}
					}
				}
			}
			if lifted {
				continue
			}
			// Cannot lift further; let the main body build report the real error.
			break
		}

		changed := false
		for i := range numCarried {
			outS := bodyOutShapes[i]
			pS := paramShapes[i]
			if outS.DType != pS.DType || outS.Rank() != pS.Rank() {
				continue
			}
			for d, pDim := range pS.Dimensions {
				if pDim >= 0 && outS.Dimensions[d] != pDim {
					if liftAxis(i, d) {
						changed = true
					}
				}
			}
		}
		if !changed {
			break
		}
	}

	return paramShapes, lastScanShapes
}

func normalizeLoopScalarInt64(n *Node, node *protos.NodeProto) *Node {
	if !n.DType().IsInt() {
		exceptions.Panicf("Loop: trip count M must be an integer scalar, got %s in %s",
			n.Shape(), onnxgomlx.NodeToString(node))
	}
	if !n.IsScalar() {
		if n.Shape().Size() == 1 {
			n = Reshape(n)
		} else {
			exceptions.Panicf("Loop: trip count M must be a scalar or single-element tensor, got %s in %s",
				n.Shape(), onnxgomlx.NodeToString(node))
		}
	}
	if n.DType() != dtypes.Int64 {
		n = ConvertDType(n, dtypes.Int64)
	}
	return n
}

func normalizeLoopScalarBool(n *Node, node *protos.NodeProto, role string) *Node {
	if n.DType() != dtypes.Bool {
		exceptions.Panicf("Loop: %s must be a boolean scalar, got %s in %s",
			role, n.Shape(), onnxgomlx.NodeToString(node))
	}
	if !n.IsScalar() {
		if n.Shape().Size() == 1 {
			n = Reshape(n)
		} else {
			exceptions.Panicf("Loop: %s must be a boolean scalar or single-element tensor, got %s in %s",
				role, n.Shape(), onnxgomlx.NodeToString(node))
		}
	}
	return n
}

// matchLoopScalarInputRank reshapes a scalar loop input (iteration_num or cond_in)
// to [1] if the body graph's ValueInfoProto explicitly declares a 1D single-element shape.
func matchLoopScalarInputRank(scalar *Node, vi *protos.ValueInfoProto) *Node {
	s := onnxgomlx.ShapeFromValueInfo(vi)
	if !onnxgomlx.IsShapeUnknown(s) && s.Rank() == 1 && s.Dim(0) == 1 {
		return Reshape(scalar, 1)
	}
	return scalar
}

func tryMaterializeInt64(m *onnxgomlx.Model, inputName string, convertedOutputs map[string]*Node, n *Node) (int64, bool) {
	if n.Type() == NodeTypeConstant {
		if v := n.ConstantValue(); v != nil && v.Size() == 1 {
			vals := onnxgomlx.TensorToInt64s(v)
			if len(vals) == 1 {
				return vals[0], true
			}
		}
	}
	if inputName == "" {
		return 0, false
	}
	t, err := m.MaterializeConstantExpression(inputName, convertedOutputs)
	if err != nil || t == nil || t.Size() != 1 || !t.DType().IsInt() {
		return 0, false
	}
	vals := onnxgomlx.TensorToInt64s(t)
	if len(vals) != 1 {
		return 0, false
	}
	return vals[0], true
}

// findUnreadLoopCarriedInputs returns indices i in [0, numCarried) whose body input
// name is never referenced by any node (or nested subgraph) or output in bodyGraph.
func findUnreadLoopCarriedInputs(bodyGraph *protos.GraphProto, numCarried int) []int {
	referenced := make(map[string]bool)
	var walkGraph func(gp *protos.GraphProto)
	walkGraph = func(gp *protos.GraphProto) {
		if gp == nil {
			return
		}
		for _, n := range gp.Node {
			for _, in := range n.Input {
				if in != "" {
					referenced[in] = true
				}
			}
			for _, attr := range n.Attribute {
				if attr.G != nil {
					walkGraph(attr.G)
				}
				for _, cg := range attr.Graphs {
					walkGraph(cg)
				}
			}
		}
		for _, out := range gp.Output {
			if out != nil && out.Name != "" {
				referenced[out.Name] = true
			}
		}
	}
	walkGraph(bodyGraph)

	var unread []int
	for i := range numCarried {
		name := bodyGraph.Input[2+i].Name
		if name == "" || !referenced[name] {
			unread = append(unread, i)
		}
	}
	return unread
}

// resolveLoopBodyShapes determines exact per-iteration element shapes for used scan outputs
// and target shapes for write-only single-element carried placeholders. It uses static
// ValueInfoProto shapes when available and falls back to a symbolic probe conversion of
// bodyGraph otherwise.
func resolveLoopBodyShapes(
	m *onnxgomlx.Model,
	scope *model.Scope,
	parentG *Graph,
	bodyGraph *protos.GraphProto,
	vInitial []*Node,
	convertedOutputs map[string]*Node,
	usedScanIndices []int,
	writeOnlyPlaceholders []int,
) ([]shapes.Shape, map[int]shapes.Shape) {
	numCarried := len(vInitial)
	scanShapes := make([]shapes.Shape, len(usedScanIndices))
	placeholderShapes := make(map[int]shapes.Shape, len(writeOnlyPlaceholders))
	needsProbe := false
	for idx, k := range usedScanIndices {
		s := onnxgomlx.ShapeFromValueInfo(bodyGraph.Output[1+numCarried+k])
		if !onnxgomlx.IsShapeUnknown(s) && !s.IsDynamic() && s.DType != dtypes.InvalidDType {
			scanShapes[idx] = s
		} else {
			needsProbe = true
		}
	}
	for _, i := range writeOnlyPlaceholders {
		s := onnxgomlx.ShapeFromValueInfo(bodyGraph.Output[1+i])
		if !onnxgomlx.IsShapeUnknown(s) && !s.IsDynamic() && s.DType != dtypes.InvalidDType {
			placeholderShapes[i] = s
		} else {
			needsProbe = true
		}
	}
	if !needsProbe {
		return scanShapes, placeholderShapes
	}

	probeG := NewGraph(parentG.Backend(), "onnx_loop_body_shape_probe")
	defer probeG.Finalize()

	probeOutputs := make(map[string]*Node)
	for i, name := range onnxgomlx.CollectSubGraphFreeRefs(bodyGraph) {
		orig, ok := convertedOutputs[name]
		if !ok || orig == nil {
			continue
		}
		if orig.Type() == NodeTypeConstant {
			if cVal := orig.ConstantValue(); cVal != nil {
				probeOutputs[name] = Const(probeG, cVal)
				continue
			}
		}
		probeOutputs[name] = Parameter(probeG, fmt.Sprintf("capture_%d", i), orig.Shape())
	}
	iterParam := Parameter(probeG, "iter", shapes.Make(dtypes.Int64))
	condParam := Parameter(probeG, "cond", shapes.Make(dtypes.Bool))
	if name := bodyGraph.Input[0].Name; name != "" {
		probeOutputs[name] = matchLoopScalarInputRank(iterParam, bodyGraph.Input[0])
	}
	if name := bodyGraph.Input[1].Name; name != "" {
		probeOutputs[name] = matchLoopScalarInputRank(condParam, bodyGraph.Input[1])
	}
	for i, v := range vInitial {
		if name := bodyGraph.Input[2+i].Name; name != "" {
			probeOutputs[name] = Parameter(probeG, fmt.Sprintf("v_%d", i), v.Shape())
		}
	}

	bodyResults := m.ConvertSubGraph(scope, probeG, bodyGraph, probeOutputs)
	for idx, k := range usedScanIndices {
		if onnxgomlx.IsShapeUnknown(scanShapes[idx]) {
			scanShapes[idx] = bodyResults[1+numCarried+k].Shape().Clone()
		}
	}
	for _, i := range writeOnlyPlaceholders {
		if _, ok := placeholderShapes[i]; !ok {
			placeholderShapes[i] = bodyResults[1+i].Shape().Clone()
		}
	}
	return scanShapes, placeholderShapes
}

// broadcastLoopPlaceholder broadcasts a single-element placeholder node to targetShape
// (supporting both static shapes and dynamic outer axes).
func broadcastLoopPlaceholder(g *Graph, placeholder *Node, targetShape shapes.Shape, vInitial []*Node, convertedOutputs map[string]*Node) *Node {
	scalar := placeholder
	if !scalar.IsScalar() {
		scalar = Reshape(scalar)
	}
	if !targetShape.IsDynamic() {
		return BroadcastToShape(scalar, targetShape)
	}
	specs := make([]DimensionSpec, targetShape.Rank())
	for d, dim := range targetShape.Dimensions {
		if dim >= 0 {
			specs[d] = StaticDim(dim)
			continue
		}
		axisName := ""
		if d < len(targetShape.AxisNames) {
			axisName = targetShape.AxisNames[d]
		}
		srcNode, srcAxis, ok := findDynamicAxisSource(axisName, vInitial, convertedOutputs)
		if !ok {
			exceptions.Panicf("Loop: cannot broadcast placeholder to dynamic shape %s (unresolved axis %q)",
				targetShape, axisName)
		}
		specs[d] = DimensionSpecFor(srcNode, srcAxis)
	}
	return DynamicBroadcastInDim(scalar, nil, specs...)
}

func allocateLoopScanBuffer(g *Graph, tripLen int, elemShape shapes.Shape, vInitial []*Node, convertedOutputs map[string]*Node) *Node {
	if !elemShape.IsDynamic() {
		dims := make([]int, 1+elemShape.Rank())
		dims[0] = tripLen
		copy(dims[1:], elemShape.Dimensions)
		return Zeros(g, shapes.Make(elemShape.DType, dims...))
	}

	specs := make([]DimensionSpec, 1+elemShape.Rank())
	specs[0] = StaticDim(tripLen)
	for d, dim := range elemShape.Dimensions {
		if dim >= 0 {
			specs[1+d] = StaticDim(dim)
			continue
		}
		axisName := ""
		if d < len(elemShape.AxisNames) {
			axisName = elemShape.AxisNames[d]
		}
		srcNode, srcAxis, ok := findDynamicAxisSource(axisName, vInitial, convertedOutputs)
		if !ok {
			exceptions.Panicf("Loop: cannot allocate scan output buffer for dynamic shape %s (unresolved axis %q)",
				elemShape, axisName)
		}
		specs[1+d] = DimensionSpecFor(srcNode, srcAxis)
	}
	return DynamicBroadcastInDim(ScalarZero(g, elemShape.DType), nil, specs...)
}

func findDynamicAxisSource(axisName string, vInitial []*Node, convertedOutputs map[string]*Node) (*Node, int, bool) {
	if axisName == "" {
		return nil, 0, false
	}
	check := func(n *Node) (int, bool) {
		if n == nil {
			return 0, false
		}
		s := n.Shape()
		for i, name := range s.AxisNames {
			if name == axisName && i < len(s.Dimensions) && s.Dimensions[i] < 0 {
				return i, true
			}
		}
		return 0, false
	}
	for _, n := range vInitial {
		if axis, ok := check(n); ok {
			return n, axis, true
		}
	}
	for _, n := range convertedOutputs {
		if axis, ok := check(n); ok {
			return n, axis, true
		}
	}
	return nil, 0, false
}

func publishLoopOutputs(node *protos.NodeProto, outputs []*Node, convertedOutputs map[string]*Node) *Node {
	var firstNonNil *Node
	for i, out := range outputs {
		if i < len(node.Output) && node.Output[i] != "" && out != nil {
			convertedOutputs[node.Output[i]] = out
		}
		if firstNonNil == nil && out != nil {
			firstNonNil = out
		}
	}
	if len(node.Output) > 0 && node.Output[0] != "" {
		return convertedOutputs[node.Output[0]]
	}
	return firstNonNil
}
