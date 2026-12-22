package onnxgomlx

import (
	"sort"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/support/sets"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/internal/onnxgraph"
)

// FusionCandidate represents a detected fusion pattern that can replace multiple ONNX nodes
// with a single fused GoMLX operation.
type FusionCandidate interface {
	// Name returns the fusion type name (e.g. "SDPA", "QKVDense", "DenseGelu").
	Name() string
	// Score returns the priority of this fusion. Higher scores are preferred when fusions overlap.
	Score() float32
	// OutputNames returns the output names that this fusion produces.
	// These are registered in the fusion map and trigger the fusion when requested.
	OutputNames() []string
	// InternalOutputs returns intermediate output names produced inside the group
	// that should not be converted individually. These are distinct from OutputNames.
	InternalOutputs() map[string]bool
	// ExternalInputs returns the input names from outside the group that must be converted
	// before the fusion can be emitted.
	ExternalInputs() []string
	// Emit converts the fusion into GoMLX ops, storing results in convertedOutputs.
	Emit(scope *model.Scope, g *Graph, convertedOutputs map[string]*Node)
}

// FusionDetector scans an ONNX graph and returns detected fusion candidates.
// The detector uses m.Proto.Graph for the graph and m.consumers for the consumer map.
type FusionDetector func(m *Model) []FusionCandidate

var registeredDetectors []FusionDetector

// RegisterFusionDetector adds a fusion detector to the global registry.
func RegisterFusionDetector(d FusionDetector) {
	registeredDetectors = append(registeredDetectors, d)
}

// detectFusionPatterns runs all registered detectors on the main graph and all
// nested control-flow subgraphs (Loop/If), sorting candidates by score descending
// and greedily selecting non-overlapping fusions.
func (m *Model) detectFusionPatterns() {
	rootGraph := m.Proto.Graph
	m.Consumers = onnxgraph.BuildConsumerMap(rootGraph)
	m.DetectedFusions = m.selectNonOverlappingFusions(rootGraph)
	m.SubGraphFusions = make(map[*protos.GraphProto]map[string]FusionCandidate)
	m.detectNestedSubGraphFusions(rootGraph, rootGraph)
	// Restore main-graph consumers map after scanning subgraphs.
	m.Consumers = onnxgraph.BuildConsumerMap(rootGraph)
	m.invalidateVariableIndex()
}

func (m *Model) selectNonOverlappingFusions(graphProto *protos.GraphProto) map[string]FusionCandidate {
	selected := make(map[string]FusionCandidate)

	// Collect all candidates from all detectors.
	var allCandidates []FusionCandidate
	for _, detector := range registeredDetectors {
		allCandidates = append(allCandidates, detector(m)...)
	}

	// Sort by score descending for greedy selection.
	sort.Slice(allCandidates, func(i, j int) bool {
		return allCandidates[i].Score() > allCandidates[j].Score()
	})

	// Greedily select non-overlapping fusions.
	claimed := make(map[string]bool)
	// Fusion implementations use trailing-axis broadcasting. Reserve legacy nodes
	// whose explicit alignment cannot be proven equivalent.
	if m.GetOpsetVersion(7) < 7 {
		for _, node := range graphProto.Node {
			if GetIntAttrOr(node, "broadcast", 0) != 1 || GetNodeAttr(node, "axis", false) == nil || len(node.Input) != 2 {
				continue
			}
			lhs, rhs := m.InferShapeForName(node.Input[0]), m.InferShapeForName(node.Input[1])
			if !IsShapeUnknown(lhs) && !IsShapeUnknown(rhs) && GetIntAttrOr(node, "axis", 0) == lhs.Rank()-rhs.Rank() {
				continue
			}
			for _, name := range node.Output {
				claimed[name] = true
			}
		}
	}
	for _, cand := range allCandidates {
		// Check if any output or internal node is already claimed.
		overlap := false
		for _, name := range cand.OutputNames() {
			if claimed[name] {
				overlap = true
				break
			}
		}
		if !overlap {
			for name := range cand.InternalOutputs() {
				if claimed[name] {
					overlap = true
					break
				}
			}
		}
		if overlap {
			continue
		}

		// Claim all outputs and internals.
		for _, name := range cand.OutputNames() {
			claimed[name] = true
			selected[name] = cand
		}
		for name := range cand.InternalOutputs() {
			claimed[name] = true
		}
	}
	return selected
}

func (m *Model) detectNestedSubGraphFusions(rootGraph, parentGraph *protos.GraphProto) {
	if parentGraph == nil {
		return
	}
	for _, node := range parentGraph.Node {
		for _, attr := range node.Attribute {
			if attr.G != nil {
				m.detectSubGraphFusions(rootGraph, attr.G)
			}
			for _, cg := range attr.Graphs {
				if cg != nil {
					m.detectSubGraphFusions(rootGraph, cg)
				}
			}
		}
	}
}

func (m *Model) detectSubGraphFusions(rootGraph, subGraphProto *protos.GraphProto) {
	origGraph := m.Proto.Graph
	origConsumers := m.Consumers

	savedVariables := make(map[string]*protos.TensorProto)
	savedNodes := make(map[string]*protos.NodeProto)
	addedVariables := make([]string, 0, len(subGraphProto.Initializer))
	addedNodes := make([]string, 0, len(subGraphProto.Node))
	shadowedInputs := sets.Make[string]()

	// Hide outer definitions shadowed by subgraph inputs.
	for _, in := range subGraphProto.Input {
		if in == nil || in.Name == "" {
			continue
		}
		shadowedInputs.Insert(in.Name)
		if orig, ok := m.VariableNameToValue[in.Name]; ok {
			savedVariables[in.Name] = orig
			delete(m.VariableNameToValue, in.Name)
		}
		if orig, ok := m.NodeOutputToNode[in.Name]; ok {
			savedNodes[in.Name] = orig
			delete(m.NodeOutputToNode, in.Name)
		}
	}

	// Expose subgraph initializers and node outputs to detectors.
	for _, init := range subGraphProto.Initializer {
		if init == nil || init.Name == "" {
			continue
		}
		if _, alreadySaved := savedVariables[init.Name]; !alreadySaved {
			if orig, ok := m.VariableNameToValue[init.Name]; ok {
				savedVariables[init.Name] = orig
			} else {
				addedVariables = append(addedVariables, init.Name)
			}
		}
		m.VariableNameToValue[init.Name] = init
	}
	for _, node := range subGraphProto.Node {
		for _, outName := range node.Output {
			if outName == "" {
				continue
			}
			if _, alreadySaved := savedNodes[outName]; !alreadySaved {
				if orig, ok := m.NodeOutputToNode[outName]; ok {
					savedNodes[outName] = orig
				} else {
					addedNodes = append(addedNodes, outName)
				}
			}
			m.NodeOutputToNode[outName] = node
		}
	}

	// Build subgraph consumer map and mark subgraph outputs as externally consumed
	// so fusions never swallow a subgraph output as an internal-only intermediate.
	subConsumers := onnxgraph.BuildConsumerMap(subGraphProto)
	outSentinel := &protos.NodeProto{OpType: "__subgraph_output"}
	for _, out := range subGraphProto.Output {
		if out != nil && out.Name != "" {
			subConsumers[out.Name] = append(subConsumers[out.Name], outSentinel)
		}
	}

	origInitLen := len(subGraphProto.Initializer)
	m.Proto.Graph = subGraphProto
	m.Consumers = subConsumers

	selected := m.selectNonOverlappingFusions(subGraphProto)
	if len(selected) > 0 {
		m.SubGraphFusions[subGraphProto] = selected
	}

	// Promote any newly synthesized fusion initializers (e.g. QKVDense's __fused_wQKV_*)
	// from subGraphProto.Initializer to rootGraph.Initializer so VariablesToScope exports
	// them as model variables and PrepareSubGraphCaptures captures them once in the parent graph.
	if len(subGraphProto.Initializer) > origInitLen {
		usedBySelected := sets.Make[string]()
		for _, cand := range selected {
			for _, inName := range cand.ExternalInputs() {
				usedBySelected.Insert(inName)
			}
		}
		synthesized := subGraphProto.Initializer[origInitLen:]
		subGraphProto.Initializer = subGraphProto.Initializer[:origInitLen]
		for _, init := range synthesized {
			if usedBySelected.Has(init.Name) {
				rootGraph.Initializer = append(rootGraph.Initializer, init)
				// Keep in m.VariableNameToValue across cleanup.
			} else {
				delete(m.VariableNameToValue, init.Name)
			}
		}
	}

	// Recurse into any nested control-flow subgraphs before restoring outer maps.
	m.detectNestedSubGraphFusions(rootGraph, subGraphProto)

	// Restore outer graph state.
	m.Proto.Graph = origGraph
	m.Consumers = origConsumers
	for _, name := range addedVariables {
		delete(m.VariableNameToValue, name)
	}
	for name, orig := range savedVariables {
		m.VariableNameToValue[name] = orig
	}
	for _, name := range addedNodes {
		delete(m.NodeOutputToNode, name)
	}
	for name, orig := range savedNodes {
		m.NodeOutputToNode[name] = orig
	}
}

// ensureFusionGroupConverted ensures all external inputs of a fusion candidate are converted,
// then emits the fused op. This is called when any output of the group is requested.
func (m *Model) ensureFusionGroupConverted(scope *model.Scope, g *Graph, cand FusionCandidate, convertedOutputs map[string]*Node) {
	// Check if already emitted (any output already in convertedOutputs).
	for _, name := range cand.OutputNames() {
		if _, done := convertedOutputs[name]; done {
			return
		}
	}

	// Convert all external inputs first.
	for _, inputName := range cand.ExternalInputs() {
		m.recursiveCallGraph(scope, g, inputName, convertedOutputs)
	}

	// Emit the fused op.
	if g.AnnotationsEnabled() {
		tag := "fusion/" + cand.Name()
		if outs := cand.OutputNames(); len(outs) > 0 && outs[0] != "" {
			tag = outs[0]
		}
		defer g.PushAnnotationScope(tag, map[string]string{"onnx_fusion": cand.Name()})()
	}
	cand.Emit(scope, g, convertedOutputs)
}

// isFusionGroupOutput checks if nodeOutputName is an output of any detected fusion candidate.
// Returns the candidate if found, nil otherwise.
func (m *Model) isFusionGroupOutput(nodeOutputName string) FusionCandidate {
	if m.DetectedFusions == nil {
		return nil
	}
	return m.DetectedFusions[nodeOutputName]
}

// DisableFusion clears all detected fusions, forcing normal (unfused) conversion.
func (m *Model) DisableFusion() {
	m.DetectedFusions = nil
	m.SubGraphFusions = nil
}

// IsConstant checks if a name refers to a constant (initializer or Constant node output).
func (m *Model) IsConstant(name string) bool {
	if _, ok := m.VariableNameToValue[name]; ok {
		return true
	}
	if node, ok := m.NodeOutputToNode[name]; ok && node.OpType == "Constant" {
		return true
	}
	return false
}

// TryGetConstantScalar attempts to read a scalar float64 from a constant/initializer.
func (m *Model) TryGetConstantScalar(name string) float64 {
	// Check initializers (variables).
	if tp, ok := m.VariableNameToValue[name]; ok {
		return TensorProtoToScalar(tp)
	}
	// Check if it's a Constant node output.
	if node, ok := m.NodeOutputToNode[name]; ok && node.OpType == "Constant" {
		return ConstantNodeToScalar(node)
	}
	return 0
}

// GetWeightOutputDim returns the output dimension of a weight matrix.
// For a MatMul x @ W where x is [batch, inFeatures] and W is [inFeatures, outFeatures],
// returns outFeatures. Returns -1 if unknown.
func (m *Model) GetWeightOutputDim(weightName string) int {
	s := m.ShapeForName(weightName)
	if len(s.Dimensions) < 2 {
		return -1
	}
	// Weight shape is [inFeatures, outFeatures] for standard MatMul.
	return s.Dimensions[len(s.Dimensions)-1]
}
