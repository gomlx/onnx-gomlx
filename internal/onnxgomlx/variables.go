// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxgomlx

import (
	"slices"
	"strings"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/exceptions"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/onnx"
	"github.com/pkg/errors"
)

// This file defines importing variables from ONNX and saving them back to the ONNX model file.

// VariablesToScope will create variables in the scope (within scope onnx.ModelScope) from
// all ONNX Initializers and Constant nodes configured as GoMLX variables (see
// WithInitializersAsVariables and WithConstantsAsVariables).
//
// Top-level variables are placed directly under scope.At(onnx.ModelScope). Variables belonging
// to nested control-flow subgraphs (Loop, If, Scan) are placed in nested sub-scopes under
// onnx.ModelScope matching their GraphPath.
//
// Non-floating-point and non-complex variables (for example, quantized integer weights, integer shape
// tensors, or boolean flags) are created as variables with Trainable set to false so they stay in the
// model's Store without being differentiated by optimizers.
//
// Call this once in your scope (typically scope = store.RootScope()), before using the model with Model.CallGraph.
// Alternatively, if you have already checkpoint-ed your model, load the variables from a checkpoint and don't call this.
//
// See also ScopeToONNX, if after converting and fine-tuning an ONNX model, you want to update its weights.
func (m *Model) VariablesToScope(scope *model.Scope) error {
	if len(m.Proto.Graph.SparseInitializer) > 0 {
		exceptions.Panicf("onnxgomlx.VariablesToScope does not support ONNX SparseTensors")
	}
	m.ensureVariableIndex()
	onnxRootScope := scope.At(onnx.ModelScope)
	for _, entry := range m.resolvedVars {
		tensor, err := m.varEntryToGoMLX(entry)
		if err != nil {
			return errors.WithMessagef(err, "Model.VariablesToScope()")
		}
		varScope, varName := entry.scopeAndName(onnxRootScope)
		v := varScope.VariableWithValue(varName, tensor)
		if !tensor.DType().IsFloat() && !tensor.DType().IsComplex() {
			v.SetTrainable(false)
		}
	}
	return nil
}

// SafeVarName converts an ONNX variable name to a GoMLX safe variable name by replacing the scope separator with a "|".
func SafeVarName(onnxName string) (gomlxName string) {
	return strings.ReplaceAll(onnxName, model.ScopeSeparator, "|")
}

// FreeUnusedVariables removes initializers that are not referenced by any node input
// in the graph (or nested control-flow subgraphs). This is useful after fusion detection
// creates new combined initializers, leaving the original individual weights unused.
func (m *Model) FreeUnusedVariables() {
	// Collect all names referenced as node inputs or subgraph outputs (recursively).
	referenced := make(map[string]bool)
	var collectGraphRefs func(g *protos.GraphProto)
	collectGraphRefs = func(g *protos.GraphProto) {
		if g == nil {
			return
		}
		for _, node := range g.Node {
			for _, input := range node.Input {
				if input != "" {
					referenced[input] = true
				}
			}
			for _, attr := range node.Attribute {
				if attr.G != nil {
					collectGraphRefs(attr.G)
				}
				for _, cg := range attr.Graphs {
					collectGraphRefs(cg)
				}
			}
		}
		for _, out := range g.Output {
			if out != nil && out.Name != "" {
				referenced[out.Name] = true
			}
		}
	}
	collectGraphRefs(m.Proto.Graph)

	// Also keep initializers referenced by fusion external inputs (main graph and subgraphs).
	for _, cand := range m.DetectedFusions {
		for _, name := range cand.ExternalInputs() {
			referenced[name] = true
		}
	}
	for _, subFusions := range m.SubGraphFusions {
		for _, cand := range subFusions {
			for _, name := range cand.ExternalInputs() {
				referenced[name] = true
			}
		}
	}

	// Filter initializers.
	kept := m.Proto.Graph.Initializer[:0]
	for _, init := range m.Proto.Graph.Initializer {
		if referenced[init.Name] {
			kept = append(kept, init)
		} else {
			delete(m.VariableNameToValue, init.Name)
		}
	}
	m.Proto.Graph.Initializer = kept
	m.invalidateVariableIndex()
}

// ScopeToONNX converts the variables in the scope back to the ONNX model in place.
// Do this before saving the ONNX model back to disk.
//
// It's the inverse of VariablesToScope, and the scope given must be set in the same scope as when
// VariablesToScope was first called.
//
// Initializer-backed variables are written back to their Initializer TensorProto, and
// Constant-backed variables (from WithConstantsAsVariables) are written back in place into
// their original Constant node attributes without modifying the ONNX graph topology.
//
// Only those variables configured from the ONNX model are converted -- so new variables (e.g.: optimizers (ADAM)
// moving averages) and initializers filtered to constants via WithInitializersAsVariables are not converted.
func (m *Model) ScopeToONNX(scope *model.Scope) error {
	if len(m.Proto.Graph.SparseInitializer) > 0 {
		exceptions.Panicf("onnxgomlx.ScopeToONNX does not support ONNX SparseTensors")
	}
	m.ensureVariableIndex()
	onnxRootScope := scope.At(onnx.ModelScope)
	for _, entry := range m.resolvedVars {
		varScope, varName := entry.scopeAndName(onnxRootScope)
		gomlxVar := varScope.GetVariable(varName)
		if gomlxVar == nil {
			return errors.Errorf("ONNX variable '%s' not found in scope %q --"+
				" maybe you used a different scope when Model.VariablesToScope() was used ?",
				varName, varScope.Scope())
		}
		gomlxValue, err := gomlxVar.Value()
		if err != nil {
			return errors.WithMessagef(err, "Model.ScopeToONNX() getting value of variable %q", varName)
		}
		err = writeTensorToVarEntry(gomlxValue, entry)
		if err != nil {
			return errors.WithMessagef(err, "Model.ScopeToONNX() converting tensor %q", varName)
		}
	}
	return nil
}

// IsZeroInitializer checks if the named constant tensor (initializer or Constant node) is an
// all-zeros tensor. Returns false if the name is not found or not all zeros.
func (m *Model) IsZeroInitializer(name string) bool {
	tp, found := m.TensorProtoForName(name)
	if !found || tp == nil {
		return false
	}

	// Check raw data first (most common storage).
	switch {
	case len(tp.RawData) > 0:
		for _, b := range tp.RawData {
			if b != 0 {
				return false
			}
		}
		return true
	case len(tp.Int32Data) > 0:
		for _, v := range tp.Int32Data {
			if v != 0 {
				return false
			}
		}
		return true
	case len(tp.Int64Data) > 0:
		for _, v := range tp.Int64Data {
			if v != 0 {
				return false
			}
		}
		return true
	case len(tp.FloatData) > 0:
		for _, v := range tp.FloatData {
			if v != 0 {
				return false
			}
		}
		return true
	case len(tp.DoubleData) > 0:
		for _, v := range tp.DoubleData {
			if v != 0 {
				return false
			}
		}
		return true
	}

	// Empty tensors have zero elements, including scalars stored with no explicit
	// data and shapes with a zero-sized dimension such as [batchSize, 0].
	if len(tp.Dims) == 0 {
		return true
	}
	return slices.Contains(tp.Dims, 0)
}
