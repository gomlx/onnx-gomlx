// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxgomlx

import (
	"fmt"
	"iter"
	"slices"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/support/sets"
	"github.com/gomlx/onnx-gomlx/onnx"
	"github.com/pkg/errors"
)

// onnxVarKey uniquely identifies an ONNX tensor (Initializer or Constant node output)
// by its owning GraphProto and local ONNX tensor name.
type onnxVarKey struct {
	graph *protos.GraphProto
	name  string
}

// onnxVarEntry records a single ONNX tensor that is configured to be represented as a GoMLX
// model.Variable, along with its GoMLX sub-scope path and backing ONNX protobuf element
// for reading (VariablesToScope) and in-place write-back (ScopeToONNX).
type onnxVarEntry struct {
	key         onnxVarKey
	graphPath   []string
	isConstant  bool
	tensorProto *protos.TensorProto    // non-nil for Initializers and Constant(value=TENSOR)
	constAttr   *protos.AttributeProto // non-nil for Constant(value_float/floats/int/ints)
	constNode   *protos.NodeProto      // non-nil for Constant nodes
}

// scopeAndName returns the GoMLX *model.Scope (under onnxRootScope, which is already at
// onnx.ModelScope) and escaped variable name for this entry.
func (e *onnxVarEntry) scopeAndName(onnxRootScope *model.Scope) (*model.Scope, string) {
	s := onnxRootScope
	for _, seg := range e.graphPath {
		s = s.At("%s", SafeVarName(seg))
	}
	return s, SafeVarName(e.key.name)
}

// shape returns the concrete GoMLX shape of this entry.
func (e *onnxVarEntry) shape() shapes.Shape {
	if e.tensorProto != nil {
		return ShapeFromTensorProto(e.tensorProto)
	}
	if e.constNode != nil {
		return ShapeFromConstantNode(e.constNode)
	}
	return shapes.Shape{}
}

// WithConstantsAsVariables configures which ONNX Constant nodes (at any GraphPath, top-level
// or inside nested subgraphs) are treated as GoMLX variables.
//
// Default (if never called or nil): false for all Constant nodes.
func (m *Model) WithConstantsAsVariables(filter onnx.TensorFilter) onnx.Model {
	m.constantsAsVariablesFilter = filter
	m.invalidateVariableIndex()
	return m
}

// WithInitializersAsVariables configures which ONNX Initializers (at any GraphPath, top-level
// or inside nested subgraphs) are treated as GoMLX variables.
//
// Default (if never called or nil): true for all Initializers at any GraphPath.
func (m *Model) WithInitializersAsVariables(filter onnx.TensorFilter) onnx.Model {
	m.initializersAsVariablesFilter = filter
	m.invalidateVariableIndex()
	return m
}

// invalidateVariableIndex marks the resolved variable index dirty so it is rebuilt on next use.
func (m *Model) invalidateVariableIndex() {
	m.varsIndexBuilt = false
	m.resolvedVars = nil
	m.resolvedVarsByKey = nil
}

// RegisterConstantSourcedInitializer records that a fusion-synthesized initializer (such as
// QKVDense's __fused_wQKV_*) was built from ONNX Constant nodes rather than Graph.Initializers.
// This ensures the synthesized tensor respects WithConstantsAsVariables rather than forcing
// a Constant-only model to require a non-nil Scope when WithConstantsAsVariables was not enabled.
func (m *Model) RegisterConstantSourcedInitializer(name string) {
	if m.constantSourcedInits == nil {
		m.constantSourcedInits = sets.Make[string]()
	}
	m.constantSourcedInits.Insert(name)
	m.invalidateVariableIndex()
}

// TensorProtoForName returns the TensorProto backing a fixed tensor in the active graph,
// checking both initializers (VariableNameToValue) and Constant nodes (value attribute).
func (m *Model) TensorProtoForName(name string) (*protos.TensorProto, bool) {
	if tp, ok := m.VariableNameToValue[name]; ok && tp != nil {
		return tp, true
	}
	if node, ok := m.NodeOutputToNode[name]; ok && node != nil && node.OpType == "Constant" {
		for _, attr := range node.Attribute {
			if attr.Name == "value" && attr.T != nil {
				return attr.T, true
			}
		}
	}
	return nil, false
}

// activeGraph returns the GraphProto currently being converted or analyzed
// (a nested subgraph during ConvertSubGraph, or the root m.Proto.Graph otherwise).
func (m *Model) activeGraph() *protos.GraphProto {
	if m.currentGraph != nil {
		return m.currentGraph
	}
	return m.Proto.Graph
}

// ensureVariableIndex lazily builds resolvedVars and resolvedVarsByKey across the top-level
// graph and all nested control-flow subgraphs.
func (m *Model) ensureVariableIndex() {
	if m.varsIndexBuilt {
		return
	}
	m.resolvedVars = nil
	m.resolvedVarsByKey = make(map[onnxVarKey]*onnxVarEntry)
	m.varsIndexBuilt = true

	if m.Proto.Graph == nil {
		return
	}

	m.walkGraphs(m.Proto.Graph, nil, func(g *protos.GraphProto, graphPath []string, consumers map[string][]string) bool {
		// 1. Evaluate Initializers.
		for _, init := range g.Initializer {
			if init == nil || init.Name == "" {
				continue
			}
			isConstSourced := g == m.Proto.Graph && m.constantSourcedInits != nil && m.constantSourcedInits.Has(init.Name)
			var include bool
			if isConstSourced {
				if m.constantsAsVariablesFilter != nil {
					info := m.makeInitializerTensorInfo(g, graphPath, init, consumers[init.Name])
					info.IsConstant = true
					include = m.constantsAsVariablesFilter(info)
				}
			} else if m.initializersAsVariablesFilter == nil {
				include = true
			} else {
				info := m.makeInitializerTensorInfo(g, graphPath, init, consumers[init.Name])
				include = m.initializersAsVariablesFilter(info)
			}
			if !include {
				continue
			}
			entry := &onnxVarEntry{
				key:         onnxVarKey{graph: g, name: init.Name},
				graphPath:   slices.Clone(graphPath),
				isConstant:  false,
				tensorProto: init,
			}
			m.resolvedVars = append(m.resolvedVars, entry)
			m.resolvedVarsByKey[entry.key] = entry
		}

		// 2. Evaluate Constant nodes (only needed if a filter is configured).
		if m.constantsAsVariablesFilter != nil {
			for _, node := range g.Node {
				if node == nil || node.OpType != "Constant" || len(node.Output) == 0 || node.Output[0] == "" {
					continue
				}
				outName := node.Output[0]
				info := m.makeConstantTensorInfo(g, graphPath, node, consumers[outName])
				if !m.constantsAsVariablesFilter(info) {
					continue
				}
				tp, attr := extractConstantPayload(node)
				entry := &onnxVarEntry{
					key:         onnxVarKey{graph: g, name: outName},
					graphPath:   slices.Clone(graphPath),
					isConstant:  true,
					tensorProto: tp,
					constAttr:   attr,
					constNode:   node,
				}
				m.resolvedVars = append(m.resolvedVars, entry)
				m.resolvedVarsByKey[entry.key] = entry
			}
		}
		return true
	})
}

// resolvedVar returns the onnxVarEntry for (g, name) if it is configured as a GoMLX variable.
func (m *Model) resolvedVar(g *protos.GraphProto, name string) *onnxVarEntry {
	m.ensureVariableIndex()
	if g == nil {
		return nil
	}
	return m.resolvedVarsByKey[onnxVarKey{graph: g, name: name}]
}

// isTopLevelInitializerFilteredAsConstant reports whether name is a top-level Graph.Initializer
// that was explicitly excluded from GoMLX variables by WithInitializersAsVariables.
func (m *Model) isTopLevelInitializerFilteredAsConstant(name string) bool {
	if _, ok := m.VariableNameToValue[name]; !ok {
		return false
	}
	return m.resolvedVar(m.activeGraph(), name) == nil
}

// IterConstants iterates over all ONNX Constant nodes in the model (top-level and inside
// nested control-flow subgraphs). Tensor values are decoded lazily via TensorInfo.Value().
func (m *Model) IterConstants() iter.Seq[onnx.TensorInfo] {
	return func(yield func(onnx.TensorInfo) bool) {
		if m.Proto.Graph == nil {
			return
		}
		m.walkGraphs(m.Proto.Graph, nil, func(g *protos.GraphProto, graphPath []string, consumers map[string][]string) bool {
			for _, node := range g.Node {
				if node == nil || node.OpType != "Constant" || len(node.Output) == 0 || node.Output[0] == "" {
					continue
				}
				outName := node.Output[0]
				info := m.makeConstantTensorInfo(g, graphPath, node, consumers[outName])
				if !yield(info) {
					return false
				}
			}
			return true
		})
	}
}

// IterInitializers iterates over all ONNX Initializers in the model (top-level and inside
// nested control-flow subgraphs). Tensor values are decoded lazily via TensorInfo.Value().
func (m *Model) IterInitializers() iter.Seq[onnx.TensorInfo] {
	return func(yield func(onnx.TensorInfo) bool) {
		if m.Proto.Graph == nil {
			return
		}
		m.walkGraphs(m.Proto.Graph, nil, func(g *protos.GraphProto, graphPath []string, consumers map[string][]string) bool {
			for _, init := range g.Initializer {
				if init == nil || init.Name == "" {
					continue
				}
				info := m.makeInitializerTensorInfo(g, graphPath, init, consumers[init.Name])
				if !yield(info) {
					return false
				}
			}
			return true
		})
	}
}

// walkGraphs walks g and all nested control-flow subgraphs in deterministic pre-order,
// computing each subgraph's GraphPath and consumer-op map. Stops early if fn returns false.
func (m *Model) walkGraphs(
	g *protos.GraphProto,
	graphPath []string,
	fn func(g *protos.GraphProto, graphPath []string, consumers map[string][]string) bool,
) bool {
	if g == nil {
		return true
	}
	consumers := m.collectGraphConsumerOps(g)
	if !fn(g, graphPath, consumers) {
		return false
	}

	seenTags := make(map[string]int)
	for nodeIdx, node := range g.Node {
		if node == nil {
			continue
		}
		hasSubGraph := false
		for _, attr := range node.Attribute {
			if attr != nil && (attr.G != nil || len(attr.Graphs) > 0) {
				hasSubGraph = true
				break
			}
		}
		if !hasSubGraph {
			continue
		}

		nodeTag := node.Name
		if nodeTag == "" {
			nodeTag = fmt.Sprintf("%s#%d", node.OpType, nodeIdx)
		}
		if seenTags[nodeTag] > 0 {
			nodeTag = fmt.Sprintf("%s#%d", nodeTag, nodeIdx)
		}
		seenTags[nodeTag]++

		for _, attr := range node.Attribute {
			if attr == nil {
				continue
			}
			if attr.G != nil {
				childPath := make([]string, len(graphPath)+2)
				copy(childPath, graphPath)
				childPath[len(graphPath)] = nodeTag
				childPath[len(graphPath)+1] = attr.Name
				if !m.walkGraphs(attr.G, childPath, fn) {
					return false
				}
			}
			for gi, sg := range attr.Graphs {
				if sg == nil {
					continue
				}
				childPath := make([]string, len(graphPath)+2)
				copy(childPath, graphPath)
				childPath[len(graphPath)] = nodeTag
				childPath[len(graphPath)+1] = fmt.Sprintf("%s[%d]", attr.Name, gi)
				if !m.walkGraphs(sg, childPath, fn) {
					return false
				}
			}
		}
	}
	return true
}

// collectGraphConsumerOps builds a map from tensor name defined in g to the deduplicated list
// of ONNX OpTypes that consume it (either directly in g, as outer-scope free references inside
// nested subgraphs, or as external inputs of detected fusion groups).
func (m *Model) collectGraphConsumerOps(g *protos.GraphProto) map[string][]string {
	ops := make(map[string][]string)
	addOp := func(name, opType string) {
		if name == "" || opType == "" {
			return
		}
		if !slices.Contains(ops[name], opType) {
			ops[name] = append(ops[name], opType)
		}
	}

	var collectSubGraphFreeConsumers func(sg *protos.GraphProto, outerShadow sets.Set[string])
	collectSubGraphFreeConsumers = func(sg *protos.GraphProto, outerShadow sets.Set[string]) {
		if sg == nil {
			return
		}
		shadow := sets.Make[string]()
		for k := range outerShadow {
			shadow.Insert(k)
		}
		for _, in := range sg.Input {
			if in != nil && in.Name != "" {
				shadow.Insert(in.Name)
			}
		}
		for _, init := range sg.Initializer {
			if init != nil && init.Name != "" {
				shadow.Insert(init.Name)
			}
		}
		for _, n := range sg.Node {
			if n == nil {
				continue
			}
			for _, out := range n.Output {
				if out != "" {
					shadow.Insert(out)
				}
			}
		}
		for _, n := range sg.Node {
			if n == nil {
				continue
			}
			for _, inp := range n.Input {
				if inp != "" && !shadow.Has(inp) {
					addOp(inp, n.OpType)
				}
			}
			for _, attr := range n.Attribute {
				if attr == nil {
					continue
				}
				if attr.G != nil {
					collectSubGraphFreeConsumers(attr.G, shadow)
				}
				for _, child := range attr.Graphs {
					collectSubGraphFreeConsumers(child, shadow)
				}
			}
		}
	}

	for _, n := range g.Node {
		if n == nil {
			continue
		}
		for _, inp := range n.Input {
			addOp(inp, n.OpType)
		}
		for _, attr := range n.Attribute {
			if attr == nil {
				continue
			}
			if attr.G != nil {
				collectSubGraphFreeConsumers(attr.G, nil)
			}
			for _, child := range attr.Graphs {
				collectSubGraphFreeConsumers(child, nil)
			}
		}
	}

	// Include detected fusion external inputs (e.g. synthesized __fused_wQKV_*).
	if g == m.Proto.Graph {
		for _, cand := range m.DetectedFusions {
			for _, inp := range cand.ExternalInputs() {
				addOp(inp, cand.Name())
			}
		}
		for _, subMap := range m.SubGraphFusions {
			for _, cand := range subMap {
				for _, inp := range cand.ExternalInputs() {
					addOp(inp, cand.Name())
				}
			}
		}
	} else if subMap := m.SubGraphFusions[g]; len(subMap) > 0 {
		for _, cand := range subMap {
			for _, inp := range cand.ExternalInputs() {
				addOp(inp, cand.Name())
			}
		}
	}

	return ops
}

func (m *Model) makeInitializerTensorInfo(
	_ *protos.GraphProto,
	graphPath []string,
	tp *protos.TensorProto,
	consumerOps []string,
) onnx.TensorInfo {
	return onnx.NewTensorInfo(onnx.TensorInfo{
		Name:        tp.Name,
		GraphPath:   slices.Clone(graphPath),
		Shape:       ShapeFromTensorProto(tp),
		ConsumerOps: slices.Clone(consumerOps),
		IsConstant:  false,
	}, func() (*tensors.Tensor, error) {
		return ONNXTensorToGoMLX(m.Backend, tp, m.GetExternalDataReader())
	})
}

func (m *Model) makeConstantTensorInfo(
	_ *protos.GraphProto,
	graphPath []string,
	node *protos.NodeProto,
	consumerOps []string,
) onnx.TensorInfo {
	outName := ""
	if len(node.Output) > 0 {
		outName = node.Output[0]
	}
	return onnx.NewTensorInfo(onnx.TensorInfo{
		Name:        outName,
		NodeName:    node.Name,
		GraphPath:   slices.Clone(graphPath),
		Shape:       ShapeFromConstantNode(node),
		ConsumerOps: slices.Clone(consumerOps),
		IsConstant:  true,
	}, func() (*tensors.Tensor, error) {
		return m.constantNodeToTensor(node)
	})
}

// extractConstantPayload locates the value attribute of an ONNX Constant node.
// For AttributeProto_TENSOR ("value"), it returns (attr.T, attr).
// For scalar/list attributes ("value_float", "value_floats", "value_int", "value_ints"),
// it returns (nil, attr).
func extractConstantPayload(node *protos.NodeProto) (*protos.TensorProto, *protos.AttributeProto) {
	if node == nil {
		return nil, nil
	}
	for _, attr := range node.Attribute {
		if attr == nil {
			continue
		}
		switch attr.Name {
		case "value":
			if attr.T != nil {
				return attr.T, attr
			}
		case "value_float", "value_floats", "value_int", "value_ints":
			return nil, attr
		}
	}
	return nil, nil
}

// constantNodeToTensor decodes an ONNX Constant node into a GoMLX *tensors.Tensor.
func (m *Model) constantNodeToTensor(node *protos.NodeProto) (*tensors.Tensor, error) {
	tp, attr := extractConstantPayload(node)
	if tp != nil {
		return ONNXTensorToGoMLX(m.Backend, tp, m.GetExternalDataReader())
	}
	if attr == nil {
		return nil, errors.Errorf("ONNX Constant node %s has no supported dense tensor attribute", NodeToString(node))
	}
	switch attr.Name {
	case "value_float":
		return tensors.FromScalar(attr.F), nil
	case "value_floats":
		return tensors.FromFlatDataAndDimensions(slices.Clone(attr.Floats), len(attr.Floats)), nil
	case "value_int":
		return tensors.FromScalar(attr.I), nil
	case "value_ints":
		return tensors.FromFlatDataAndDimensions(slices.Clone(attr.Ints), len(attr.Ints)), nil
	default:
		return nil, errors.Errorf("ONNX Constant node %s has unsupported attribute %q", NodeToString(node), attr.Name)
	}
}

// varEntryToGoMLX decodes an onnxVarEntry into a GoMLX *tensors.Tensor.
func (m *Model) varEntryToGoMLX(entry *onnxVarEntry) (*tensors.Tensor, error) {
	if entry.tensorProto != nil {
		return ONNXTensorToGoMLX(m.Backend, entry.tensorProto, m.GetExternalDataReader())
	}
	if entry.constNode != nil {
		return m.constantNodeToTensor(entry.constNode)
	}
	return nil, errors.Errorf("ONNX variable %q has no backing tensor or Constant node", entry.key.name)
}

// writeTensorToVarEntry writes a GoMLX tensor value back in place into the entry's original
// ONNX storage (TensorProto or Constant scalar/list attribute), validating exact shape & dtype.
func writeTensorToVarEntry(t *tensors.Tensor, entry *onnxVarEntry) error {
	if entry.tensorProto != nil {
		return TensorValueToONNX(t, entry.tensorProto)
	}
	if entry.constAttr == nil {
		return errors.Errorf("ONNX variable %q has no writable backing attribute", entry.key.name)
	}
	attr := entry.constAttr
	switch attr.Name {
	case "value_float":
		want := shapes.Make(dtypes.Float32)
		if !t.Shape().Equal(want) {
			return errors.Errorf("cannot write GoMLX tensor shaped %s to Constant %q attribute %q (expected %s)",
				t.Shape(), entry.key.name, attr.Name, want)
		}
		attr.F = tensors.ToScalar[float32](t)
		return nil
	case "value_floats":
		want := shapes.Make(dtypes.Float32, len(attr.Floats))
		if !t.Shape().Equal(want) {
			return errors.Errorf("cannot write GoMLX tensor shaped %s to Constant %q attribute %q (expected %s)",
				t.Shape(), entry.key.name, attr.Name, want)
		}
		return t.ConstFlatData(func(flat any) {
			copy(attr.Floats, flat.([]float32))
		})
	case "value_int":
		want := shapes.Make(dtypes.Int64)
		if !t.Shape().Equal(want) {
			return errors.Errorf("cannot write GoMLX tensor shaped %s to Constant %q attribute %q (expected %s)",
				t.Shape(), entry.key.name, attr.Name, want)
		}
		attr.I = tensors.ToScalar[int64](t)
		return nil
	case "value_ints":
		want := shapes.Make(dtypes.Int64, len(attr.Ints))
		if !t.Shape().Equal(want) {
			return errors.Errorf("cannot write GoMLX tensor shaped %s to Constant %q attribute %q (expected %s)",
				t.Shape(), entry.key.name, attr.Name, want)
		}
		return t.ConstFlatData(func(flat any) {
			copy(attr.Ints, flat.([]int64))
		})
	default:
		return errors.Errorf("unsupported Constant attribute %q for variable %q", attr.Name, entry.key.name)
	}
}
