// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnx

import (
	"slices"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/pkg/errors"
)

// TensorInfo describes a fixed tensor stored in an ONNX model — either an Initializer
// (top-level or inside a nested control-flow subgraph) or an ONNX Constant node.
type TensorInfo struct {
	// Name is the ONNX tensor name (initializer Name, or Constant node Output[0]).
	Name string

	// NodeName is the ONNX node name for Constant nodes (may be empty; empty for Initializers).
	NodeName string

	// GraphPath identifies which graph contains this tensor.
	// It is nil/empty for the top-level model graph, or a sequence of <nodeTag>/<attrName>
	// segments for nested control-flow subgraphs (e.g. ["Loop.0", "body"]).
	GraphPath []string

	// Shape is the concrete dtype and dimensions of the tensor.
	Shape shapes.Shape

	// ConsumerOps lists the deduplicated ONNX OpTypes that consume this tensor
	// (including outer-scope consumers inside nested subgraphs).
	ConsumerOps []string

	// IsConstant is true when backed by an ONNX Constant node, and false when backed by an Initializer.
	IsConstant bool

	// valueFn lazily decodes and returns the tensor value.
	valueFn func() (*tensors.Tensor, error)
}

// NewTensorInfo constructs a TensorInfo with a lazy tensor value loader.
// This is primarily intended for Model implementations.
func NewTensorInfo(info TensorInfo, valueFn func() (*tensors.Tensor, error)) TensorInfo {
	info.valueFn = valueFn
	return info
}

// Value lazily decodes and returns the tensor's value.
// Iterating metadata (Name, Shape, ConsumerOps, GraphPath) does not allocate or decode tensor data.
func (t TensorInfo) Value() (*tensors.Tensor, error) {
	if t.valueFn == nil {
		return nil, errors.Errorf("TensorInfo %q has no value loader", t.Name)
	}
	return t.valueFn()
}

// TensorFilter selects which ONNX tensors are treated as GoMLX variables (returning true)
// versus compile-time GoMLX constants (returning false).
type TensorFilter = func(TensorInfo) bool

// structuralOnlyOps are ONNX ops whose non-int64 tensor inputs (such as Resize scales/roi,
// OneHot [off, on] values, Pad constant_value, Range, ConstantOfShape) are structural metadata
// rather than model weights.
//
// Note that ops like Slice, Reshape, Unsqueeze, Squeeze, Tile, Expand, TopK, and Split are NOT
// listed here because their structural inputs are Int64/Int32 (already excluded by dtype in
// FilterLikeWeights), whereas their data input (input 0) can be a genuine weight or positional
// embedding table.
var structuralOnlyOps = []string{
	"Resize",
	"OneHot",
	"Pad",
	"Range",
	"ConstantOfShape",
}

// quantizedConsumerOps are ONNX ops (standard and com.microsoft contrib) that consume
// quantized weights, scales, zero-points, or quantized biases.
var quantizedConsumerOps = []string{
	"DequantizeLinear",
	"MatMulInteger",
	"QLinearMatMul",
	"ConvInteger",
	"QLinearConv",
	"MatMulNBits",
	"MatMulBnb4",
	"GatherBlockQuantized",
}

// FilterLikeWeights is a built-in TensorFilter for WithConstantsAsVariables and
// WithInitializersAsVariables that selects tensors looking like model parameters
// (floating-point weights/biases/norm stats, or quantized integer weights) rather than
// scalar math constants or shape/index metadata.
//
// Specifically, it returns true when:
//   - Shape is valid and has more than 1 element (Size() > 1, excluding empty tensors,
//     rank-0 scalars such as GELU 0.5 / HardSwish 3.0, and single-element [1] placeholders).
//   - The tensor is not consumed exclusively by structural/metadata ops (Resize, OneHot, Pad,
//     Range, ConstantOfShape).
//   - Its dtype is floating-point or complex, an 8-bit/sub-byte quantized integer type
//     (Int8, Uint8, Int4, Uint4, Int2, Uint2), or Int16/Uint16/Int32 consumed by a quantized op.
//
// Int64 and Bool tensors (such as shape/slice metadata or fixed position_ids tables) are excluded.
func FilterLikeWeights(t TensorInfo) bool {
	if !t.Shape.Ok() || t.Shape.Size() <= 1 {
		return false
	}

	// Reject tensors consumed exclusively by structural/metadata ops.
	if len(t.ConsumerOps) > 0 {
		allStructural := true
		for _, op := range t.ConsumerOps {
			if !slices.Contains(structuralOnlyOps, op) {
				allStructural = false
				break
			}
		}
		if allStructural {
			return false
		}
	}

	dt := t.Shape.DType
	if dt.IsFloat() || dt.IsComplex() {
		return true
	}
	switch dt {
	case dtypes.Int8, dtypes.Uint8, dtypes.Int4, dtypes.Uint4, dtypes.Int2, dtypes.Uint2:
		return true
	case dtypes.Int16, dtypes.Uint16, dtypes.Int32:
		for _, op := range t.ConsumerOps {
			if slices.Contains(quantizedConsumerOps, op) {
				return true
			}
		}
	}
	return false
}
