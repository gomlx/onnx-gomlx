// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/layers/lstm"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterOp(onnxgomlx.DomainONNX, "LSTM", onnxgomlx.OpSpec{
		Convert:         convertLSTM,
		RequiresContext: true,
	})
}

// convertLSTM converts an ONNX LSTM node to a GoMLX node.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__LSTM.html
func convertLSTM(ctx *onnxgomlx.OpContext) *Node {
	node, convertedOutputs := ctx.Node, ctx.ConvertedOutputs
	inputs := make([]*Node, 8)
	copy(inputs, ctx.Inputs)

	operand := inputs[0]
	inputsW := inputs[1]
	recurrentW := inputs[2]
	biasesW := inputs[3]
	operandLengths := inputs[4]
	initialHidden := inputs[5]
	initialCell := inputs[6]
	peepholeW := inputs[7]

	numDirections := inputsW.Shape().Dim(0)
	featuresDim := inputsW.Shape().Dim(-1)
	inputsW = Reshape(inputsW, numDirections, 4, -1, featuresDim)
	hiddenDim := inputsW.Shape().Dim(2)
	recurrentW = Reshape(recurrentW, numDirections, 4, hiddenDim, hiddenDim)
	if biasesW == nil {
		biasesW = BroadcastToDims(ScalarZero(operand.Graph(), operand.DType()), numDirections, 8, hiddenDim)
	} else {
		biasesW = Reshape(biasesW, numDirections, 8, hiddenDim)
	}
	if peepholeW != nil {
		peepholeW = Reshape(peepholeW, numDirections, 3, hiddenDim)
	}

	activationAlpha := onnxgomlx.GetFloatAttrOr(node, "activation_alpha", 0.01)
	activationBeta := onnxgomlx.GetFloatsAttrOr(node, "activation_beta", nil)
	activations := onnxgomlx.GetStringsAttrOr(node, "activations", nil)
	if activations != nil {
		exceptions.Panicf("LSTM custom activations is not supported yet -- pls open an issue on github.com/gomlx/onnx-gomlx")
	}
	_, _ = activationAlpha, activationBeta
	clip := onnxgomlx.GetFloatAttrOr(node, "clip", 0)
	if clip != 0 {
		exceptions.Panicf("LSTM clip is not supported yet -- pls open an issue on github.com/gomlx/onnx-gomlx")
	}
	directionAttr := onnxgomlx.GetStringAttrOr(node, "direction", "forward")
	var direction lstm.DirectionType
	switch directionAttr {
	case "forward":
		direction = lstm.DirForward
	case "reverse":
		direction = lstm.DirReverse
	case "bidirectional":
		direction = lstm.DirBidirectional
	default:
		exceptions.Panicf("LSTM direction must be 'forward', 'reverse' or 'bidirectional', got %s", directionAttr)
	}
	hiddenSize := onnxgomlx.GetIntAttrOr(node, "hidden_size", 0)
	if hiddenSize != 0 && hiddenSize != inputsW.Shape().Dim(-2) {
		exceptions.Panicf("LSTM hidden_size (%d) must match inputsW one before last axis dimension (%s)", hiddenSize, inputsW.Shape())
	}
	inputForget := onnxgomlx.GetBoolAttrOr(node, "input_forget", false)
	if inputForget {
		exceptions.Panicf("LSTM input_forget is not supported yet -- pls open an issue on github.com/gomlx/onnx-gomlx")
	}
	layout := onnxgomlx.GetIntAttrOr(node, "layout", 0)

	switch layout {
	case 0:
		operand = TransposeAllAxes(operand, 1, 0, 2)
	case 1:
		if initialHidden != nil {
			initialHidden = TransposeAllAxes(initialHidden, 1, 0, 2)
		}
		if initialCell != nil {
			initialCell = TransposeAllAxes(initialCell, 1, 0, 2)
		}
	default:
		exceptions.Panicf("unsupported layout %d for LSTM: only values 0 or 1 are supported", layout)
	}

	lstmLayer := lstm.NewWithWeights(operand, inputsW, recurrentW, biasesW, peepholeW).Direction(direction)
	if operandLengths != nil {
		lstmLayer = lstmLayer.Ragged(operandLengths)
	}
	if initialHidden != nil || initialCell != nil {
		lstmLayer = lstmLayer.InitialStates(initialHidden, initialCell)
	}
	allHiddenStates, lastHiddenState, lastCellState := lstmLayer.Done()

	switch layout {
	case 0:
	case 1:
		allHiddenStates = TransposeAllAxes(allHiddenStates, 2, 0, 1, 3)
		lastHiddenState = TransposeAllAxes(lastHiddenState, 1, 0, 2)
		lastCellState = TransposeAllAxes(lastCellState, 1, 0, 2)
	}

	if len(node.Output) >= 2 && node.Output[1] != "" {
		convertedOutputs[node.Output[1]] = lastHiddenState
	}
	if len(node.Output) >= 3 && node.Output[2] != "" {
		convertedOutputs[node.Output[2]] = lastCellState
	}

	return allHiddenStates
}
