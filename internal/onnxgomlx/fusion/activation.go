// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusion

import (
	"math"

	"github.com/gomlx/compute-onnx/support/protos"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/gomlx/onnx-gomlx/internal/onnxgraph"
)

// activationFusionCandidate fuses decomposed element-wise activation patterns:
//   - Mul(x, HardSigmoid(x, alpha=1/6, beta=0.5)) -> activation.HardSwish(x)
//   - Mul(x, Sigmoid(x))                          -> activation.Swish(x)
//   - 0.5 * x * (1 + Erf(x / sqrt(2)))            -> activation.Gelu(x)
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
	case activation.TypeGelu:
		if c.m != nil && c.m.ForceApproximateGeluEnabled() {
			result = activation.GeluApproximate(x)
		} else {
			result = activation.Gelu(x)
		}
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
		case "Erf":
			if cand := tryMatchStandaloneGelu(m, consumers, node); cand != nil {
				candidates = append(candidates, cand)
			}
			continue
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

// tryMatchStandaloneGelu matches decomposed exact GELU anchored on an Erf node:
//   - Variant 1: Mul(Mul(x, Add(Erf(x/sqrt(2)), 1)), 0.5)
//   - Variant 2: Mul(Mul(x, 0.5), Add(Erf(x/sqrt(2)), 1))
//   - Variant 3: Mul(x, Mul(Add(Erf(x/sqrt(2)), 1), 0.5))
//
// Input scaling may be Div(x, sqrt(2)) or Mul(x, 1/sqrt(2)), and x may have
// additional external consumers (e.g. residual skip connections).
func tryMatchStandaloneGelu(m *onnxgomlx.Model, consumers map[string][]*protos.NodeProto, erfNode *protos.NodeProto) *activationFusionCandidate {
	scaledOut := erfNode.Input[0]
	erfOut := erfNode.Output[0]
	if scaledOut == "" || erfOut == "" || isGraphOutputName(m, scaledOut) || isGraphOutputName(m, erfOut) {
		return nil
	}
	if onnxgraph.SoleConsumer(consumers, scaledOut) != erfNode {
		return nil
	}
	divOrMulSqrt := m.NodeOutputToNode[scaledOut]
	if divOrMulSqrt == nil || len(divOrMulSqrt.Input) != 2 || len(divOrMulSqrt.Output) != 1 {
		return nil
	}
	var xName string
	switch divOrMulSqrt.OpType {
	case "Div":
		if val, ok := tryGetConstantScalarOk(m, divOrMulSqrt.Input[1]); ok && math.Abs(val-math.Sqrt2) < 1e-3 {
			xName = divOrMulSqrt.Input[0]
		}
	case "Mul":
		const invSqrt2 = 1.0 / math.Sqrt2
		if val, ok := tryGetConstantScalarOk(m, divOrMulSqrt.Input[1]); ok && math.Abs(val-invSqrt2) < 1e-3 {
			xName = divOrMulSqrt.Input[0]
		} else if val, ok := tryGetConstantScalarOk(m, divOrMulSqrt.Input[0]); ok && math.Abs(val-invSqrt2) < 1e-3 {
			xName = divOrMulSqrt.Input[1]
		}
	}
	if xName == "" {
		return nil
	}

	addOneNode := onnxgraph.SoleConsumer(consumers, erfOut)
	if addOneNode == nil || addOneNode.OpType != "Add" || len(addOneNode.Input) != 2 || len(addOneNode.Output) != 1 {
		return nil
	}
	addOneOut := addOneNode.Output[0]
	if addOneOut == "" || isGraphOutputName(m, addOneOut) {
		return nil
	}
	otherAdd := onnxgraph.OtherBinaryOpInput(addOneNode, erfOut)
	if addVal, ok := tryGetConstantScalarOk(m, otherAdd); !ok || addVal != 1.0 {
		return nil
	}

	mulAfterAdd := onnxgraph.SoleConsumer(consumers, addOneOut)
	if mulAfterAdd == nil || mulAfterAdd.OpType != "Mul" || len(mulAfterAdd.Input) != 2 || len(mulAfterAdd.Output) != 1 {
		return nil
	}
	otherA := onnxgraph.OtherBinaryOpInput(mulAfterAdd, addOneOut)

	internalOutputs := map[string]bool{
		scaledOut: true,
		erfOut:    true,
		addOneOut: true,
	}
	var finalMul *protos.NodeProto

	if otherA == xName {
		// Variant 1: Mul(Mul(x, 1+erf), 0.5)
		midOut := mulAfterAdd.Output[0]
		if midOut == "" || isGraphOutputName(m, midOut) {
			return nil
		}
		mulHalf := onnxgraph.SoleConsumer(consumers, midOut)
		if mulHalf == nil || mulHalf.OpType != "Mul" || len(mulHalf.Input) != 2 || len(mulHalf.Output) != 1 {
			return nil
		}
		otherHalf := onnxgraph.OtherBinaryOpInput(mulHalf, midOut)
		if halfVal, ok := tryGetConstantScalarOk(m, otherHalf); !ok || halfVal != 0.5 {
			return nil
		}
		internalOutputs[midOut] = true
		finalMul = mulHalf
	} else if halfVal, ok := tryGetConstantScalarOk(m, otherA); ok && halfVal == 0.5 {
		// Variant 3: Mul(x, Mul(1+erf, 0.5))
		midOut := mulAfterAdd.Output[0]
		if midOut == "" || isGraphOutputName(m, midOut) {
			return nil
		}
		mulX := onnxgraph.SoleConsumer(consumers, midOut)
		if mulX == nil || mulX.OpType != "Mul" || len(mulX.Input) != 2 || len(mulX.Output) != 1 {
			return nil
		}
		if onnxgraph.OtherBinaryOpInput(mulX, midOut) != xName {
			return nil
		}
		internalOutputs[midOut] = true
		finalMul = mulX
	} else {
		// Variant 2: Mul(Mul(x, 0.5), 1+erf)
		if otherA == "" || isGraphOutputName(m, otherA) || onnxgraph.SoleConsumer(consumers, otherA) != mulAfterAdd {
			return nil
		}
		halfMul := m.NodeOutputToNode[otherA]
		if halfMul == nil || halfMul.OpType != "Mul" || len(halfMul.Input) != 2 || len(halfMul.Output) != 1 {
			return nil
		}
		var halfConst string
		if halfMul.Input[0] == xName {
			halfConst = halfMul.Input[1]
		} else if halfMul.Input[1] == xName {
			halfConst = halfMul.Input[0]
		} else {
			return nil
		}
		if halfVal, ok := tryGetConstantScalarOk(m, halfConst); !ok || halfVal != 0.5 {
			return nil
		}
		internalOutputs[otherA] = true
		finalMul = mulAfterAdd
	}

	if finalMul.Output[0] == "" {
		return nil
	}
	return &activationFusionCandidate{
		m:               m,
		actType:         activation.TypeGelu,
		xInputName:      xName,
		outputName:      finalMul.Output[0],
		internalOutputs: internalOutputs,
	}
}
