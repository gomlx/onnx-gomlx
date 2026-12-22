// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxgomlx

import (
	"fmt"
	"maps"
	"runtime"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/support/sets"
	"github.com/gomlx/onnx-gomlx/onnx"
)

// SliceMap executes the given function sequentially for every element in in and returns a mapped slice.
func SliceMap[In, Out any](in []In, fn func(e In) Out) (out []Out) {
	out = make([]Out, len(in))
	for ii, e := range in {
		out[ii] = fn(e)
	}
	return
}

// CallGraph calls the ONNX graph, and hence are building it with GoMLX ops.
// This can be used for inference or training.
//
// If the model has any variables, call Model.VariablesToScope first (only once) to upload all
// variable values from the ONNX model to the given scope -- or load them from a checkpoint if you saved one.
//
// If the model has no variables, the scope can be set to nil.
//
// The inputs (a map of the input name to its graph.Node) can be given as normal input parameters to the graph or as
// static constants -- see WithInputsAsConstants.
// Set the inputs as constants if they are meant to be interpreted as constants (static) values, that won't change
// in different inference/training steps.
//
// If outputNames is not given, it will output the model's registered outputs. Alternatively, you can select
// any list of node outputs to generate. It will return the values for the selected outputs.
//
// The graph being built is given in g.
//
// You can pass a nil scope if the model has no variables.
//
// As in GoMLX graph building (symbolic) functions, it panics (throws exceptions) in case of errors.
func (m *Model) CallGraph(scope *model.Scope, g *Graph, inputs map[string]*Node, outputNames ...string) (outputs []*Node) {
	if scope != nil {
		scope = scope.At(onnx.ModelScope)
	}

	// Sanity check of things we don't support yet.
	if len(m.Proto.Functions) > 0 {
		exceptions.Panicf("onnxgomlx.CallGraph does not support ONNX functions")
	}
	if len(m.Proto.Graph.SparseInitializer) > 0 {
		exceptions.Panicf("onnxgomlx.CallGraph does not support ONNX SparseTensors")
	}

	// If no outputNames were given, take the model outputs.
	if len(outputNames) == 0 {
		outputNames = m.OutputsNames
	}

	// Map the given inputs to the corresponding ONNX inputs and report (throw exception) if there are
	// any discrepancies.
	// Also, initialize convertedOutputs with the given/converted inputs.
	convertedOutputs := make(map[string]*Node)
	missingInputs := sets.Make[string]()
	repeatedInputs := sets.Make[string]()
	unknownInputs := sets.Make[string]()
	for inputIdx, inputName := range m.InputsNames {
		if inputName == "" {
			inputName = fmt.Sprintf("#%d", inputIdx)
		}
		inputN := inputs[inputName]
		if inputN == nil {
			staticValue := m.InputsAsConstants[inputName]
			if staticValue != nil {
				// Check if the static value is a zero-size tensor (e.g., empty KV cache).
				// Zero-size tensors cannot be represented as constants in some backends (e.g., XLA),
				// so we leave them as nil in convertedOutputs. Op converters must handle nil inputs.
				if t, ok := staticValue.(*tensors.Tensor); ok && t.Shape().Size() == 0 {
					convertedOutputs[inputName] = nil
				} else {
					inputN = Const(g, staticValue)
					convertedOutputs[inputName] = inputN
				}
			} else {
				missingInputs.Insert(inputName)
				continue
			}
		} else {
			if _, found := m.InputsAsConstants[inputName]; found {
				repeatedInputs.Insert(inputName)
			}
			convertedOutputs[inputName] = inputN
		}
	}
	for givenName := range inputs {
		if _, found := convertedOutputs[givenName]; !found {
			unknownInputs.Insert(givenName)
		}
	}
	for givenName := range m.InputsAsConstants {
		if _, found := convertedOutputs[givenName]; !found {
			unknownInputs.Insert(givenName)
		}
	}
	if len(missingInputs) > 0 || len(unknownInputs) > 0 {
		exceptions.Panicf("onnxgomlx.CallGraph() called with wrong inputs: missing inputs=%q; unknown given inputs=%q; inputs given normally and as constant inputs=%q",
			missingInputs, unknownInputs, repeatedInputs)
	}

	// Validate the input shapes, skipping nil entries from zero-size constants.
	var validShapes []shapes.Shape
	var validIndices []int
	for idx, inputName := range m.InputsNames {
		if n := convertedOutputs[inputName]; n != nil {
			validShapes = append(validShapes, n.Shape())
			validIndices = append(validIndices, idx)
		}
	}
	// Build a temporary model view with only the non-nil inputs for validation.
	if len(validShapes) < len(m.InputsNames) {
		tmpModel := &Model{
			InputsNames:  make([]string, len(validIndices)),
			InputsShapes: make([]shapes.Shape, len(validIndices)),
		}
		for i, idx := range validIndices {
			tmpModel.InputsNames[i] = m.InputsNames[idx]
			tmpModel.InputsShapes[i] = m.InputsShapes[idx]
		}
		err := tmpModel.ValidateInputs(validShapes...)
		if err != nil {
			panic(err)
		}
	} else {
		err := m.ValidateInputs(validShapes...)
		if err != nil {
			panic(err)
		}
	}

	// Convert variables: ensure the variable index is up to date and a scope is provided if any variables exist.
	m.ensureVariableIndex()
	if len(m.resolvedVars) > 0 && scope == nil {
		exceptions.Panicf("onnxgomlx.CallGraph(): model has variables, but a nil scope was given")
		return
	}

	prevGraph := m.currentGraph
	prevCaptured := m.subGraphCapturedVars
	m.currentGraph = m.Proto.Graph
	m.subGraphCapturedVars = make(map[onnxVarKey]*Node)
	defer func() {
		m.currentGraph = prevGraph
		m.subGraphCapturedVars = prevCaptured
	}()

	// Convert all nodes recursively, which will implicitly yield a topological order.
	if g.AnnotationsEnabled() {
		rootScope := "onnx"
		if m.Proto.Graph != nil && m.Proto.Graph.Name != "" {
			rootScope = "onnx/" + m.Proto.Graph.Name
		}
		defer g.PushAnnotationScope(rootScope)()
	}
	for _, target := range outputNames {
		m.recursiveCallGraph(scope, g, target, convertedOutputs)
	}

	// Pick the outputs.
	outputs = make([]*Node, len(outputNames))
	var found bool
	for outputIdx, nodeName := range outputNames {
		outputs[outputIdx], found = convertedOutputs[nodeName]
		if !found {
			exceptions.Panicf("output node %q not found", nodeName)
		}
	}

	// Makes sure all the temporarily allocated on-device tensors are freed.
	for range 3 {
		runtime.GC()
	}
	return outputs
}

// recursiveCallGraph recursively creates a GoMLX graph for the target output name.
//
// convertedOutputs is used both as input and output: it maps ONNX value names
// (graph inputs, variables, and node outputs) to their converted GoMLX *[Node].
// It is seeded with the graph inputs and populated as nodes are converted.
//
// The scope may be nil if no variables are used.
func (m *Model) recursiveCallGraph(scope *model.Scope, g *Graph, nodeOutputName string,
	convertedOutputs map[string]*Node) {
	if _, found := convertedOutputs[nodeOutputName]; found {
		// Already converted.
		return
	}

	// Check if this output belongs to a fusion group.
	if fg := m.isFusionGroupOutput(nodeOutputName); fg != nil {
		m.ensureFusionGroupConverted(scope, g, fg, convertedOutputs)
		return
	}

	// Is it configured as a GoMLX variable (top-level Initializer or Constant-as-variable)?
	if entry := m.resolvedVar(m.Proto.Graph, nodeOutputName); entry != nil {
		if scope == nil {
			exceptions.Panicf("onnxgomlx.CallGraph(): model has variables, but a nil scope was given")
			return
		}
		varScope, varName := entry.scopeAndName(scope)
		v := varScope.GetVariable(varName)
		if v == nil {
			exceptions.Panicf("variable %q (named %q in ONNX, scope %q) has not been uploaded yet to scope -- did you forget to call onnxgomlx.Model.VariablesToScope?",
				varName, nodeOutputName, varScope.Scope())
			return
		}

		convertedOutputs[nodeOutputName] = v.NodeValue(g)
		return
	}

	// Is it a top-level Initializer explicitly filtered to a GoMLX constant via WithInitializersAsVariables?
	if initializerProto, found := m.VariableNameToValue[nodeOutputName]; found {
		tensor, err := ONNXTensorToGoMLX(g.Backend(), initializerProto, m.GetExternalDataReader())
		if err != nil {
			exceptions.Panicf("failed to convert constant initializer %q: %v", nodeOutputName, err)
		}
		convertedOutputs[nodeOutputName] = Const(g, tensor)
		return
	}

	onnxNode, found := m.NodeOutputToNode[nodeOutputName]
	if !found {
		exceptions.Panicf("ONNX node output %q not found as the output of any Op, and not a variable or input either -- could it be a node name, and note a node **output** name ?", nodeOutputName)
	}

	// Recursively converts the inputs of the onnxNode:
	for _, inputName := range onnxNode.Input {
		if inputName == "" {
			// Probably an optional parameter, not used. LSTM nodes have this.
			continue
		}
		m.recursiveCallGraph(scope, g, inputName, convertedOutputs)
	}

	// Convert the node itself.
	m.ConvertNode(scope, g, onnxNode, convertedOutputs)
}

// CollectSubGraphFreeRefs returns the deduplicated list of value names referenced
// by subGraphProto (including nested subgraphs) that are not defined locally by
// subGraphProto's inputs, initializers, or node outputs.
func CollectSubGraphFreeRefs(subGraphProto *protos.GraphProto) []string {
	if subGraphProto == nil {
		return nil
	}
	localDefs := sets.Make[string]()
	for _, in := range subGraphProto.Input {
		if in != nil && in.Name != "" {
			localDefs.Insert(in.Name)
		}
	}
	for _, init := range subGraphProto.Initializer {
		if init != nil && init.Name != "" {
			localDefs.Insert(init.Name)
		}
	}
	for _, node := range subGraphProto.Node {
		for _, out := range node.Output {
			if out != "" {
				localDefs.Insert(out)
			}
		}
	}

	seen := sets.Make[string]()
	var freeRefs []string
	addRef := func(name string) {
		if name == "" || localDefs.Has(name) || seen.Has(name) {
			return
		}
		seen.Insert(name)
		freeRefs = append(freeRefs, name)
	}

	for _, node := range subGraphProto.Node {
		for _, in := range node.Input {
			addRef(in)
		}
		for _, attr := range node.Attribute {
			if attr.G != nil {
				for _, ref := range CollectSubGraphFreeRefs(attr.G) {
					addRef(ref)
				}
			}
			for _, cg := range attr.Graphs {
				for _, ref := range CollectSubGraphFreeRefs(cg) {
					addRef(ref)
				}
			}
		}
	}
	for _, out := range subGraphProto.Output {
		if out != nil {
			addRef(out.Name)
		}
	}
	return freeRefs
}

// PrepareSubGraphCaptures ensures that any outer-scope nodes and model-level
// initializers referenced by subGraphProto are already converted in parentG
// (and recorded in parentConvertedOutputs) before entering a GoMLX closure.
//
// This guarantees that outer weights stay GoMLX variables (captured once rather
// than copied as inline constants inside the closure) and that outer nodes are
// computed once in parentG rather than recomputed inside a branch or loop body.
func (m *Model) PrepareSubGraphCaptures(scope *model.Scope, parentG *Graph, subGraphProto *protos.GraphProto, parentConvertedOutputs map[string]*Node) {
	if subGraphProto == nil {
		return
	}
	refs := CollectSubGraphFreeRefs(subGraphProto)
	// Also capture external inputs of any detected subgraph fusions (e.g. QKVDense's
	// synthesized __fused_wQKV_* initializers, which do not appear in raw ONNX Node.Input).
	if len(m.SubGraphFusions) > 0 {
		refSet := sets.MakeWith(refs...)
		var collectFusionRefs func(sg *protos.GraphProto)
		collectFusionRefs = func(sg *protos.GraphProto) {
			if sg == nil {
				return
			}
			localDefs := sets.Make[string]()
			for _, in := range sg.Input {
				if in != nil && in.Name != "" {
					localDefs.Insert(in.Name)
				}
			}
			for _, init := range sg.Initializer {
				if init != nil && init.Name != "" {
					localDefs.Insert(init.Name)
				}
			}
			for _, node := range sg.Node {
				for _, out := range node.Output {
					if out != "" {
						localDefs.Insert(out)
					}
				}
			}
			if subFusions := m.SubGraphFusions[sg]; len(subFusions) > 0 {
				for _, cand := range subFusions {
					for _, inName := range cand.ExternalInputs() {
						if inName != "" && !localDefs.Has(inName) && !refSet.Has(inName) {
							refSet.Insert(inName)
							refs = append(refs, inName)
						}
					}
				}
			}
			for _, node := range sg.Node {
				for _, attr := range node.Attribute {
					if attr.G != nil {
						collectFusionRefs(attr.G)
					}
					for _, cg := range attr.Graphs {
						if cg != nil {
							collectFusionRefs(cg)
						}
					}
				}
			}
		}
		collectFusionRefs(subGraphProto)
	}
	m.ensureVariableIndex()
	var reader onnx.ExternalDataReader
	for _, name := range refs {
		if _, found := parentConvertedOutputs[name]; found {
			continue
		}
		if entry := m.resolvedVar(m.Proto.Graph, name); entry != nil {
			if scope != nil {
				m.recursiveCallGraph(scope, parentG, name, parentConvertedOutputs)
			} else {
				tensor, err := m.varEntryToGoMLX(entry)
				if err != nil {
					exceptions.Panicf("failed to convert model variable %q for sub-graph capture: %v", name, err)
				}
				parentConvertedOutputs[name] = Const(parentG, tensor)
			}
			continue
		}
		if initializerProto, found := m.VariableNameToValue[name]; found {
			if reader == nil {
				reader = m.GetExternalDataReader()
			}
			tensor, err := ONNXTensorToGoMLX(parentG.Backend(), initializerProto, reader)
			if err != nil {
				exceptions.Panicf("failed to convert model initializer %q for sub-graph capture: %v", name, err)
			}
			parentConvertedOutputs[name] = Const(parentG, tensor)
			continue
		}
		if _, found := m.NodeOutputToNode[name]; found {
			m.recursiveCallGraph(scope, parentG, name, parentConvertedOutputs)
		}
	}

	// Capture subgraph-local variables (subgraph Initializers and Constant-as-variable nodes)
	// in parentG across subGraphProto and all nested descendant subgraphs so GoMLX closures
	// never try to register new parameters on a closure function.
	if len(m.resolvedVars) > 0 {
		subGraphs := collectDescendantGraphs(subGraphProto)
		if m.subGraphCapturedVars == nil {
			m.subGraphCapturedVars = make(map[onnxVarKey]*Node)
		}
		for _, entry := range m.resolvedVars {
			if !subGraphs.Has(entry.key.graph) {
				continue
			}
			if _, already := m.subGraphCapturedVars[entry.key]; already {
				continue
			}
			if scope != nil {
				varScope, varName := entry.scopeAndName(scope)
				v := varScope.GetVariable(varName)
				if v == nil {
					exceptions.Panicf("variable %q (named %q in ONNX, scope %q) has not been uploaded yet to scope -- did you forget to call onnxgomlx.Model.VariablesToScope?",
						varName, entry.key.name, varScope.Scope())
				}
				m.subGraphCapturedVars[entry.key] = v.NodeValue(parentG)
			} else {
				tensor, err := m.varEntryToGoMLX(entry)
				if err != nil {
					exceptions.Panicf("failed to convert sub-graph variable %q for capture: %v", entry.key.name, err)
				}
				m.subGraphCapturedVars[entry.key] = Const(parentG, tensor)
			}
		}
	}
}

// collectDescendantGraphs returns the set containing root and every nested GraphProto
// reachable through node Graph/Graphs attributes.
func collectDescendantGraphs(root *protos.GraphProto) sets.Set[*protos.GraphProto] {
	res := sets.Make[*protos.GraphProto]()
	var walk func(g *protos.GraphProto)
	walk = func(g *protos.GraphProto) {
		if g == nil || res.Has(g) {
			return
		}
		res.Insert(g)
		for _, n := range g.Node {
			if n == nil {
				continue
			}
			for _, attr := range n.Attribute {
				if attr == nil {
					continue
				}
				if attr.G != nil {
					walk(attr.G)
				}
				for _, child := range attr.Graphs {
					walk(child)
				}
			}
		}
	}
	walk(root)
	return res
}

// ConvertSubGraph converts an ONNX sub-graph (used in control flow ops like If and Loop) to GoMLX nodes.
// It takes the target graph g (which may be a closure graph) and the sub-graph proto, along with the current
// convertedOutputs mapping (which for Loop should already contain the bound sub-graph inputs).
// Returns a slice of output nodes from the sub-graph in the order they appear in the sub-graph's output list.
func (m *Model) ConvertSubGraph(scope *model.Scope, g *Graph, subGraphProto *protos.GraphProto, parentConvertedOutputs map[string]*Node) []*Node {
	// Create a new local scope for the sub-graph
	// Note: Sub-graphs in ONNX can reference outputs from the parent graph
	localConvertedOutputs := make(map[string]*Node)

	// Copy parent outputs into local scope so sub-graph can reference them
	maps.Copy(localConvertedOutputs, parentConvertedOutputs)

	// Convert sub-graph initializers to GoMLX nodes (variable capture if configured as a
	// GoMLX variable, otherwise inline Const).
	// Also temporarily add them to model's variableNameToValue for materializeConstantExpression.
	// Save original values so we can restore them on cleanup (in case sub-graph names collide
	// with main graph names).
	prevGraph := m.currentGraph
	m.currentGraph = subGraphProto
	subGraphInitializers := make(map[string]*protos.TensorProto)
	savedVariables := make(map[string]*protos.TensorProto)
	shadowedInputs := sets.Make[string]()
	savedNodes := make(map[string]*protos.NodeProto)
	reader := m.GetExternalDataReader()

	// Hide any outer variable or node entries shadowed by sub-graph inputs so that
	// constant materialization does not confuse a loop/sub-graph parameter with an
	// outer value of the same name.
	for _, in := range subGraphProto.Input {
		if in == nil || in.Name == "" {
			continue
		}
		shadowedInputs.Insert(in.Name)
		if orig, exists := m.VariableNameToValue[in.Name]; exists {
			savedVariables[in.Name] = orig
			delete(m.VariableNameToValue, in.Name)
		}
		if orig, exists := m.NodeOutputToNode[in.Name]; exists {
			savedNodes[in.Name] = orig
			delete(m.NodeOutputToNode, in.Name)
		}
	}

	for _, initializerProto := range subGraphProto.Initializer {
		initializerName := initializerProto.Name
		if initializerName == "" {
			continue
		}
		if entry := m.resolvedVar(subGraphProto, initializerName); entry != nil {
			if captured, ok := m.subGraphCapturedVars[entry.key]; ok && captured != nil {
				localConvertedOutputs[initializerName] = captured
			} else if scope != nil {
				varScope, varName := entry.scopeAndName(scope)
				v := varScope.GetVariable(varName)
				if v == nil {
					exceptions.Panicf("variable %q (named %q in ONNX, scope %q) has not been uploaded yet to scope -- did you forget to call onnxgomlx.Model.VariablesToScope?",
						varName, initializerName, varScope.Scope())
				}
				localConvertedOutputs[initializerName] = v.NodeValue(g)
			} else {
				tensor, err := ONNXTensorToGoMLX(g.Backend(), initializerProto, reader)
				if err != nil {
					exceptions.Panicf("failed to convert sub-graph initializer %q: %v", initializerName, err)
				}
				localConvertedOutputs[initializerName] = Const(g, tensor)
			}
		} else {
			// Convert the constant sub-graph initializer tensor to a GoMLX constant.
			tensor, err := ONNXTensorToGoMLX(g.Backend(), initializerProto, reader)
			if err != nil {
				exceptions.Panicf("failed to convert sub-graph initializer %q: %v", initializerName, err)
			}
			localConvertedOutputs[initializerName] = Const(g, tensor)
		}
		subGraphInitializers[initializerName] = initializerProto
		// Save original before overwriting (unless already saved by shadowedInputs).
		if _, alreadySaved := savedVariables[initializerName]; !alreadySaved {
			if orig, exists := m.VariableNameToValue[initializerName]; exists {
				savedVariables[initializerName] = orig
			}
		}
		m.VariableNameToValue[initializerName] = initializerProto
	}

	// Build a mapping from output name to the node that produces it (for this sub-graph only)
	subGraphNodeOutputToNode := make(map[string]*protos.NodeProto)
	for _, node := range subGraphProto.Node {
		for _, outputName := range node.Output {
			if outputName != "" {
				subGraphNodeOutputToNode[outputName] = node
			}
		}
	}

	// Temporarily add sub-graph nodes to the model's nodeOutputToNode map.
	// This is needed for materializeConstantExpression to work with sub-graph nodes.
	// Note: this temporary mutation is not concurrency-safe, but graph construction is single-threaded.
	// Save original entries so we can restore them (sub-graph outputs may shadow parent names).
	for outputName, node := range subGraphNodeOutputToNode {
		if _, alreadySaved := savedNodes[outputName]; !alreadySaved {
			if orig, exists := m.NodeOutputToNode[outputName]; exists {
				savedNodes[outputName] = orig
			}
		}
		m.NodeOutputToNode[outputName] = node
	}

	// Consolidated cleanup: restore original entries or remove temporary ones.
	defer func() {
		m.currentGraph = prevGraph
		for initName := range subGraphInitializers {
			if orig, wasSaved := savedVariables[initName]; wasSaved {
				m.VariableNameToValue[initName] = orig
			} else {
				delete(m.VariableNameToValue, initName)
			}
		}
		for outputName := range subGraphNodeOutputToNode {
			if orig, wasSaved := savedNodes[outputName]; wasSaved {
				m.NodeOutputToNode[outputName] = orig
			} else {
				delete(m.NodeOutputToNode, outputName)
			}
		}
		for inName := range shadowedInputs {
			if orig, wasSaved := savedVariables[inName]; wasSaved {
				m.VariableNameToValue[inName] = orig
			}
			if orig, wasSaved := savedNodes[inName]; wasSaved {
				m.NodeOutputToNode[inName] = orig
			}
		}
	}()

	var subFusions map[string]FusionCandidate
	if m.SubGraphFusions != nil {
		subFusions = m.SubGraphFusions[subGraphProto]
	}

	// Recursive helper to convert a node output within the sub-graph
	var convertSubGraphOutput func(outputName string)
	convertSubGraphOutput = func(outputName string) {
		// Empty output name means optional output
		if outputName == "" {
			return
		}

		// Already converted?
		if _, found := localConvertedOutputs[outputName]; found {
			return
		}

		// Check if this output belongs to a detected subgraph fusion group.
		if cand := subFusions[outputName]; cand != nil {
			for _, inputName := range cand.ExternalInputs() {
				convertSubGraphOutput(inputName)
			}
			if g.AnnotationsEnabled() {
				tag := "fusion/" + cand.Name()
				if outs := cand.OutputNames(); len(outs) > 0 && outs[0] != "" {
					tag = outs[0]
				}
				defer g.PushAnnotationScope(tag, map[string]string{"onnx_fusion": cand.Name()})()
			}
			cand.Emit(scope, g, localConvertedOutputs)
			return
		}

		// Check if it's a sub-graph Constant node configured as a GoMLX variable.
		if entry := m.resolvedVar(subGraphProto, outputName); entry != nil {
			if captured, ok := m.subGraphCapturedVars[entry.key]; ok && captured != nil {
				localConvertedOutputs[outputName] = captured
				return
			}
			if scope != nil {
				varScope, varName := entry.scopeAndName(scope)
				v := varScope.GetVariable(varName)
				if v == nil {
					exceptions.Panicf("variable %q (named %q in ONNX, scope %q) has not been uploaded yet to scope -- did you forget to call onnxgomlx.Model.VariablesToScope?",
						varName, outputName, varScope.Scope())
				}
				localConvertedOutputs[outputName] = v.NodeValue(g)
				return
			}
		}

		// Check if it's a model-level variable or initializer not already captured in parentConvertedOutputs.
		if initializerProto, found := m.VariableNameToValue[outputName]; found {
			// Convert the model-level initializer to a constant in the sub-graph (fallback when
			// PrepareSubGraphCaptures was not called, e.g. direct ConvertSubGraph calls in tests).
			tensor, err := ONNXTensorToGoMLX(g.Backend(), initializerProto, reader)
			if err != nil {
				exceptions.Panicf("failed to convert model initializer %q in sub-graph: %v", outputName, err)
			}
			localConvertedOutputs[outputName] = Const(g, tensor)
			return
		}

		// Is it a sub-graph node output?
		node, found := subGraphNodeOutputToNode[outputName]
		if !found {
			// Not found in sub-graph nodes - might be in parent scope
			if _, foundInParent := parentConvertedOutputs[outputName]; foundInParent {
				// Already available from parent - nothing to do
				return
			}

			// Not in parent outputs yet - try to find and convert it from the main model
			if mainNode, foundInMain := m.NodeOutputToNode[outputName]; foundInMain {
				// This is a main model node that hasn't been converted yet
				// Recursively convert its inputs first
				for _, inputName := range mainNode.Input {
					if inputName == "" {
						continue
					}
					convertSubGraphOutput(inputName)
				}
				// Now convert this main model node and add to local outputs
				m.ConvertNode(scope, g, mainNode, localConvertedOutputs)

				// Also add to parent outputs so other branches/sub-graphs can reuse it
				parentConvertedOutputs[outputName] = localConvertedOutputs[outputName]
				return
			}

			// Not found anywhere - this is an error
			exceptions.Panicf("sub-graph output %q not found in sub-graph nodes, parent outputs, model initializers, or main model nodes", outputName)
		}

		// Recursively convert all inputs first
		for _, inputName := range node.Input {
			if inputName == "" {
				// Optional input not provided
				continue
			}

			// Try to convert the input
			convertSubGraphOutput(inputName)
		}

		// Verify all required inputs are available before converting the node
		for i, inputName := range node.Input {
			if inputName == "" {
				// Optional input - skip verification
				continue
			}
			if _, found := localConvertedOutputs[inputName]; !found {
				exceptions.Panicf("input[%d] %q for sub-graph node %q (%s) not found after conversion attempt",
					i, inputName, node.Name, node.OpType)
			}
		}

		// Now convert this node
		m.ConvertNode(scope, g, node, localConvertedOutputs)
	}

	// Convert all output nodes recursively (which will convert their dependencies)
	for _, output := range subGraphProto.Output {
		convertSubGraphOutput(output.Name)
	}

	// Collect the sub-graph outputs
	outputs := make([]*Node, len(subGraphProto.Output))
	for i, output := range subGraphProto.Output {
		outputNode, found := localConvertedOutputs[output.Name]
		if !found {
			exceptions.Panicf("sub-graph output %q not found after conversion", output.Name)
		}
		outputs[i] = outputNode
	}

	return outputs
}

// opRequiresContext reports whether the given ONNX node requires a model scope / context
// (and therefore cannot be evaluated during static constant materialization).
func opRequiresContext(node *protos.NodeProto) bool {
	if node == nil {
		return false
	}
	spec, ok := LookupOp(node.Domain, node.OpType)
	return ok && spec.RequiresContext
}

// ConvertNode converts a single ONNX node to GoMLX node(s) by dispatching through the operator registry.
//
// convertedOutputs is used both as input and output: it maps ONNX value names
// (graph inputs, variables, and node outputs) to their converted GoMLX *[Node].
// It is seeded with the graph inputs and populated as nodes are converted.
//
// It panics (throws exceptions) in case of errors.
func (m *Model) ConvertNode(scope *model.Scope, g *Graph, node *protos.NodeProto, convertedOutputs map[string]*Node) {
	if node.Overload != "" {
		exceptions.Panicf("overload %q to in-model function in ONNX model not implemented in node %q", node.Overload, node.Name)
	}
	if !HasRegisteredOps() {
		exceptions.Panicf("no ONNX ops registered when converting %s -- import github.com/gomlx/onnx-gomlx/onnx/parser or _ \"github.com/gomlx/onnx-gomlx/internal/onnxgomlx/all\"", NodeToString(node))
	}

	spec, ok := LookupOp(node.Domain, node.OpType)
	if !ok || spec.Convert == nil {
		exceptions.Panicf("unimplemented ONNX op %q in %s", node.OpType, NodeToString(node))
	}

	inputs := SliceMap(node.Input, func(n string) *Node { return convertedOutputs[n] })
	if g.AnnotationsEnabled() {
		tag := node.Name
		if tag == "" {
			if len(node.Output) > 0 && node.Output[0] != "" {
				tag = node.Output[0]
			} else {
				tag = node.OpType
			}
		}
		defer g.PushAnnotationScope(tag, map[string]string{"onnx_op": node.OpType})()
	}
	result := spec.Convert(&OpContext{
		Model:            m,
		Scope:            scope,
		Graph:            g,
		Node:             node,
		Inputs:           inputs,
		ConvertedOutputs: convertedOutputs,
	})
	if result != nil {
		if len(node.Output) > 0 && node.Output[0] != "" {
			convertedOutputs[node.Output[0]] = result
		}
	} else if len(node.Output) > 0 && node.Output[0] != "" {
		exceptions.Panicf("nil output for ONNX node %q", node.Name)
	}
}
