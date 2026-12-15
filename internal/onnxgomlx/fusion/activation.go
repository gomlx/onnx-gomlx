// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusion

import (
	"math"

	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/gomlx/onnx-gomlx/internal/onnxgraph"
)

// activationFusionCandidate fuses decomposed element-wise activation patterns:
//   - Mul(x, HardSigmoid(x, alpha=1/6, beta=0.5)) -> activation.HardSwish(x)
//   - Mul(x, Sigmoid(x))                          -> activation.Swish(x)
type activationFusionCandidate struct {
	m               *onnxgomlx.Model
	actType         activation.Type
	xInputName      string
	outputName      string
	internalOutputs map[string]bool
}

func (c *activationFusionCandidate) Name() string                     { return "Fused" + c.actType.String() }
func (c *activationFusionCandidate) Score() float32                   { return 10.0 }
func (c *activationFusionCandidate) OutputNames() []string            { return []string{c.outputName} }
func (c *activationFusionCandidate) InternalOutputs() map[string]bool { return c.internalOutputs }
func (c *activationFusionCandidate) ExternalInputs() []string         { return []string{c.xInputName} }

func (c *activationFusionCandidate) Emit(_ *model.Scope, _ *Graph, convertedOutputs map[string]*Node) {
	x := convertedOutputs[c.xInputName]
	if c.m != nil {
		x = c.m.ImplicitFloatPromotion(x)
	}
	var result *Node
	switch c.actType {
	case activation.TypeHardSwish:
		result = activation.HardSwish(x)
	case activation.TypeSilu:
		result = activation.Swish(x)
	default:
		result = activation.Apply(c.actType, x)
	}
	convertedOutputs[c.outputName] = result
}

func init() {
	onnxgomlx.RegisterFusionDetector(detectActivationFusionCandidates)
}

func isGraphOutputName(m *onnxgomlx.Model, name string) bool {
	if m == nil || m.Proto.Graph == nil {
		return false
	}
	for _, out := range m.Proto.Graph.Output {
		if out.Name == name {
			return true
		}
	}
	return false
}

// detectActivationFusionCandidates scans the ONNX graph for decomposed HardSwish and Swish/SiLU
// patterns commonly emitted by PyTorch ONNX exports (e.g. MobileNetV3 opset <= 13, YOLO, ConvNeXt):
//   - Mul(x, HardSigmoid(x, alpha=1/6, beta=0.5)) (either input order) -> activation.HardSwish(x)
//   - Mul(x, Sigmoid(x))                          (either input order) -> activation.Swish(x)
func detectActivationFusionCandidates(m *onnxgomlx.Model) []onnxgomlx.FusionCandidate {
	consumers := m.Consumers
	var candidates []onnxgomlx.FusionCandidate
	for _, node := range m.Proto.Graph.Node {
		if len(node.Input) != 1 || len(node.Output) != 1 {
			continue
		}
		var actType activation.Type
		switch node.OpType {
		case "HardSigmoid":
			alpha := float64(onnxgomlx.GetFloatAttrOr(node, "alpha", 0.2))
			beta := float64(onnxgomlx.GetFloatAttrOr(node, "beta", 0.5))
			if math.Abs(alpha-1.0/6.0) > 1e-6 || math.Abs(beta-0.5) > 1e-6 {
				continue
			}
			actType = activation.TypeHardSwish
		case "Sigmoid":
			actType = activation.TypeSilu
		default:
			continue
		}

		xName := node.Input[0]
		gateOut := node.Output[0]
		if xName == "" || gateOut == "" || isGraphOutputName(m, gateOut) {
			continue
		}
		mulNode := onnxgraph.SoleConsumer(consumers, gateOut)
		if mulNode == nil || mulNode.OpType != "Mul" || len(mulNode.Input) != 2 || len(mulNode.Output) != 1 {
			continue
		}
		if other := onnxgraph.OtherBinaryOpInput(mulNode, gateOut); other != xName {
			continue
		}
		if mulNode.Output[0] == "" {
			continue
		}

		candidates = append(candidates, &activationFusionCandidate{
			m:               m,
			actType:         actType,
			xInputName:      xName,
			outputName:      mulNode.Output[0],
			internalOutputs: map[string]bool{gateOut: true},
		})
	}
	return candidates
}
