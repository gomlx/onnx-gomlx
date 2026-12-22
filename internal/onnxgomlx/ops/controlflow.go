// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"maps"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "If", convertIf)
}

// convertIf converts an ONNX If node to GoMLX nodes.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__If.html
func convertIf(ctx *onnxgomlx.OpContext) *Node {
	scope, m, convertedOutputs, node, inputs := ctx.Scope, ctx.Model, ctx.ConvertedOutputs, ctx.Node, ctx.Inputs
	if len(inputs) != 1 {
		exceptions.Panicf("If: expected exactly 1 input (condition), got %d", len(inputs))
	}

	cond := inputs[0]
	if cond.DType() != dtypes.Bool {
		exceptions.Panicf("If: condition must be a boolean scalar, got %s", cond.Shape())
	}
	if !cond.IsScalar() {
		if cond.Shape().Size() == 1 {
			cond = Reshape(cond)
		} else {
			exceptions.Panicf("If: condition must be a boolean scalar or single-element tensor, got %s", cond.Shape())
		}
	}

	thenBranchAttr := onnxgomlx.GetNodeAttr(node, "then_branch", true)
	elseBranchAttr := onnxgomlx.GetNodeAttr(node, "else_branch", true)

	if thenBranchAttr.Type != protos.AttributeProto_GRAPH {
		exceptions.Panicf("If: then_branch must be a GRAPH attribute, got %s", thenBranchAttr.Type)
	}
	if elseBranchAttr.Type != protos.AttributeProto_GRAPH {
		exceptions.Panicf("If: else_branch must be a GRAPH attribute, got %s", elseBranchAttr.Type)
	}

	thenGraph := thenBranchAttr.G
	elseGraph := elseBranchAttr.G

	if thenGraph == nil || elseGraph == nil {
		exceptions.Panicf("If: then_branch or else_branch graph is nil")
	}

	g := cond.Graph()

	if condValue := tryMaterializeBool(m, node.Input[0], convertedOutputs, cond); condValue != nil {
		var branchGraph *protos.GraphProto
		if *condValue {
			branchGraph = thenGraph
		} else {
			branchGraph = elseGraph
		}
		m.PrepareSubGraphCaptures(scope, g, branchGraph, convertedOutputs)
		results := m.ConvertSubGraph(scope, g, branchGraph, convertedOutputs)
		for i, result := range results {
			if i < len(node.Output) && node.Output[i] != "" {
				convertedOutputs[node.Output[i]] = result
			}
		}
		if len(results) > 0 {
			return results[0]
		}
		return nil
	}

	m.PrepareSubGraphCaptures(scope, g, thenGraph, convertedOutputs)
	m.PrepareSubGraphCaptures(scope, g, elseGraph, convertedOutputs)

	trueBranch := NewClosure(g, func(branchG *Graph) []*Node {
		return alignSubGraphScalarOutputs(m.ConvertSubGraph(scope, branchG, thenGraph, maps.Clone(convertedOutputs)), thenGraph)
	})
	falseBranch := NewClosure(g, func(branchG *Graph) []*Node {
		return alignSubGraphScalarOutputs(m.ConvertSubGraph(scope, branchG, elseGraph, maps.Clone(convertedOutputs)), elseGraph)
	})

	results := If(cond, trueBranch, falseBranch)

	for i, result := range results {
		if i < len(node.Output) && node.Output[i] != "" {
			convertedOutputs[node.Output[i]] = result
		}
	}

	if len(results) > 0 {
		return results[0]
	}
	return nil
}

func tryMaterializeBool(m *onnxgomlx.Model, inputName string, convertedOutputs map[string]*Node, condNode *Node) *bool {
	if condNode.Type() == NodeTypeConstant {
		v := condNode.ConstantValue()
		if v.DType() == dtypes.Bool {
			var result bool
			v.ConstFlatData(func(flat any) {
				result = flat.([]bool)[0]
			})
			return &result
		}
	}

	t, err := m.MaterializeConstantExpression(inputName, convertedOutputs)
	if err != nil {
		return nil
	}
	if t.DType() != dtypes.Bool || t.Size() != 1 {
		return nil
	}
	var result bool
	t.ConstFlatData(func(flat any) {
		result = flat.([]bool)[0]
	})
	return &result
}

// alignSubGraphScalarOutputs reshapes single-element outputs (e.g. [1] vs scalar ())
// to match the rank declared in subGraphProto.Output when both have Size() == 1 and
// identical DType. Some exporters (such as paddle2onnx) emit If/Loop branches where
// one branch broadcasts a scalar with a [1] constant while declaring a scalar output.
func alignSubGraphScalarOutputs(outputs []*Node, subGraphProto *protos.GraphProto) []*Node {
	if subGraphProto == nil {
		return outputs
	}
	for i, out := range outputs {
		if out == nil || i >= len(subGraphProto.Output) || out.Shape().IsDynamic() || out.Shape().Size() != 1 {
			continue
		}
		decl := onnxgomlx.ShapeFromValueInfo(subGraphProto.Output[i])
		if onnxgomlx.IsShapeUnknown(decl) || decl.IsDynamic() || decl.DType != out.DType() || decl.Size() != 1 {
			continue
		}
		if !out.Shape().Equal(decl) {
			outputs[i] = Reshape(out, decl.Dimensions...)
		}
	}
	return outputs
}
