// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxgomlx

import (
	"encoding/binary"
	"slices"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// ErrShapeUnknown is returned when a tensor or node shape cannot be determined statically.
var ErrShapeUnknown = errors.New("shape is unknown")

// IsShapeUnknown reports whether a shape returned by ShapeForName, ShapeFromValueInfo,
// or InferShapeForName has unknown rank/dimensions.
// Note that a known scalar tensor has a non-nil empty Dimensions slice ([]int{}),
// whereas an unknown shape has Dimensions == nil.
func IsShapeUnknown(s shapes.Shape) bool {
	return s.Dimensions == nil
}

// ShapeForName returns the shapes.Shape for a named output, input, or initializer in the ONNX graph.
// Dynamic dimensions are represented as shapes.DynamicDim.
// Returns a zero-value shapes.Shape (nil Dimensions, InvalidDType) if the name is not found or shape is unknown.
func (m *Model) ShapeForName(name string) shapes.Shape {
	if m.Proto.Graph != nil {
		graph := m.Proto.Graph
		sources := [][]*protos.ValueInfoProto{graph.ValueInfo, graph.Input, graph.Output}
		for _, vis := range sources {
			for _, vi := range vis {
				if vi.Name == name {
					return ShapeFromValueInfo(vi)
				}
			}
		}
	}
	// Check initializers.
	if tp, ok := m.VariableNameToValue[name]; ok {
		return ShapeFromTensorProto(tp)
	}
	// Check Constant nodes.
	if node, ok := m.NodeOutputToNode[name]; ok && node != nil && node.OpType == "Constant" {
		return ShapeFromConstantNode(node)
	}
	return shapes.Shape{}
}

// ShapeFromTensorProto extracts a shapes.Shape from a TensorProto.
func ShapeFromTensorProto(tp *protos.TensorProto) shapes.Shape {
	if tp == nil {
		return shapes.Shape{}
	}
	dims := make([]int, len(tp.Dims))
	for i, d := range tp.Dims {
		dims[i] = int(d)
	}
	dt, err := DTypeForONNX(protos.TensorProto_DataType(tp.DataType))
	if err != nil {
		dt = dtypes.InvalidDType
	}
	return shapes.Shape{DType: dt, Dimensions: dims}
}

// ShapeFromValueInfo extracts a shapes.Shape from a ValueInfoProto.
// Dynamic dimensions are returned as shapes.DynamicDim.
// Returns a zero-value shapes.Shape if the type is not a tensor or the shape is nil.
func ShapeFromValueInfo(vi *protos.ValueInfoProto) shapes.Shape {
	if vi == nil || vi.Type == nil {
		return shapes.Shape{}
	}
	tt, ok := vi.Type.Value.(*protos.TypeProto_TensorType)
	if !ok || tt.TensorType == nil || tt.TensorType.Shape == nil {
		return shapes.Shape{}
	}
	dims := make([]int, len(tt.TensorType.Shape.Dim))
	for i, d := range tt.TensorType.Shape.Dim {
		if dv, ok := d.Value.(*protos.TensorShapeProto_Dimension_DimValue); ok {
			dims[i] = int(dv.DimValue)
		} else {
			dims[i] = shapes.DynamicDim
		}
	}
	dt, err := DTypeForONNX(protos.TensorProto_DataType(tt.TensorType.ElemType))
	if err != nil {
		dt = dtypes.InvalidDType
	}
	return shapes.Shape{DType: dt, Dimensions: dims}
}

// InferShapeForName returns the shape of a named tensor in the ONNX graph, falling back to
// recursive shape inference through registered op shape inferrers when Graph.ValueInfo is not populated.
// Returns a zero-value shapes.Shape (Dimensions == nil) if the shape cannot be inferred.
func (m *Model) InferShapeForName(name string) shapes.Shape {
	return m.inferShapeForNameDepth(name, 0)
}

func (m *Model) inferShapeForNameDepth(name string, depth int) shapes.Shape {
	if name == "" || depth > 32 {
		return shapes.Shape{}
	}
	if s := m.ShapeForName(name); s.Dimensions != nil {
		return s
	}
	node, ok := m.NodeOutputToNode[name]
	if !ok {
		return shapes.Shape{}
	}
	spec, ok := LookupOp(node.Domain, node.OpType)
	if !ok || spec.InferShape == nil {
		return shapes.Shape{}
	}
	return spec.InferShape(m, node, name, func(inputName string) shapes.Shape {
		return m.inferShapeForNameDepth(inputName, depth+1)
	})
}

// ShapeFromConstantNode extracts the static shape of an ONNX Constant node from its attributes.
func ShapeFromConstantNode(node *protos.NodeProto) shapes.Shape {
	for _, attr := range node.Attribute {
		switch attr.Name {
		case "value":
			if attr.T != nil {
				return ShapeFromTensorProto(attr.T)
			}
		case "value_float":
			return shapes.Shape{DType: dtypes.Float32, Dimensions: []int{}}
		case "value_int":
			return shapes.Shape{DType: dtypes.Int64, Dimensions: []int{}}
		case "value_floats":
			return shapes.Shape{DType: dtypes.Float32, Dimensions: []int{len(attr.Floats)}}
		case "value_ints":
			return shapes.Shape{DType: dtypes.Int64, Dimensions: []int{len(attr.Ints)}}
		}
	}
	return shapes.Shape{}
}

// BroadcastDimensions applies ONNX multidirectional broadcasting rules to two dimension slices.
func BroadcastDimensions(dimsA, dimsB []int) ([]int, bool) {
	if dimsA == nil || dimsB == nil {
		return nil, false
	}
	rankA, rankB := len(dimsA), len(dimsB)
	outRank := max(rankA, rankB)
	out := make([]int, outRank)
	for i := range outRank {
		dA := 1
		if idxA := i - (outRank - rankA); idxA >= 0 {
			dA = dimsA[idxA]
		}
		dB := 1
		if idxB := i - (outRank - rankB); idxB >= 0 {
			dB = dimsB[idxB]
		}
		switch {
		case dA == dB:
			out[i] = dA
		case dA == 1:
			out[i] = dB
		case dB == 1:
			out[i] = dA
		case dA == shapes.DynamicDim:
			out[i] = dB
		case dB == shapes.DynamicDim:
			out[i] = dA
		default:
			return nil, false
		}
	}
	return out, true
}

// MatMulOutputDimensions computes the output dimensions of ONNX MatMul / MatMulInteger
// following NumPy matmul broadcasting rules.
func MatMulOutputDimensions(dimsA, dimsB []int) ([]int, bool) {
	if len(dimsA) == 0 || len(dimsB) == 0 {
		return nil, false
	}
	rankA, rankB := len(dimsA), len(dimsB)
	contractA := dimsA[rankA-1]
	var contractB int
	if rankB == 1 {
		contractB = dimsB[0]
	} else {
		contractB = dimsB[rankB-2]
	}
	if contractA >= 0 && contractB >= 0 && contractA != contractB {
		return nil, false
	}
	switch {
	case rankA == 1 && rankB == 1:
		return []int{}, true
	case rankA == 1:
		out := make([]int, rankB-1)
		copy(out, dimsB[:rankB-2])
		out[rankB-2] = dimsB[rankB-1]
		return out, true
	case rankB == 1:
		return slices.Clone(dimsA[:rankA-1]), true
	default:
		batchDims, ok := BroadcastDimensions(dimsA[:rankA-2], dimsB[:rankB-2])
		if !ok {
			return nil, false
		}
		out := make([]int, len(batchDims)+2)
		copy(out, batchDims)
		out[len(batchDims)] = dimsA[rankA-2]
		out[len(batchDims)+1] = dimsB[rankB-1]
		return out, true
	}
}

// ExtractUnsqueezeAxes extracts static axes from an Unsqueeze node's attributes (opset < 13)
// or its constant axes input (opset >= 13).
func (m *Model) ExtractUnsqueezeAxes(node *protos.NodeProto) []int {
	if axes := GetIntsAttrOr(node, "axes", nil); len(axes) > 0 {
		return axes
	}
	if len(node.Input) < 2 {
		return nil
	}
	return m.ExtractScalarOrInts(node.Input[1])
}

// ExtractScalarOrInts extracts integer values from an initializer or Constant node
// (supporting value, value_int, and value_ints attributes for INT32/INT64 tensors).
func (m *Model) ExtractScalarOrInts(inputName string) []int {
	if tp, ok := m.VariableNameToValue[inputName]; ok {
		return tensorProtoToInts(tp)
	}
	if cNode, ok := m.NodeOutputToNode[inputName]; ok && cNode.OpType == "Constant" {
		for _, attr := range cNode.Attribute {
			if attr.Name == "value" && attr.T != nil {
				return tensorProtoToInts(attr.T)
			}
			if attr.Name == "value_int" {
				return []int{int(attr.I)}
			}
			if attr.Name == "value_ints" {
				res := make([]int, len(attr.Ints))
				for i, v := range attr.Ints {
					res[i] = int(v)
				}
				return res
			}
		}
	}
	return nil
}

func tensorProtoToInts(tp *protos.TensorProto) []int {
	if tp == nil {
		return nil
	}
	if len(tp.Int64Data) > 0 {
		res := make([]int, len(tp.Int64Data))
		for i, v := range tp.Int64Data {
			res[i] = int(v)
		}
		return res
	}
	if len(tp.Int32Data) > 0 {
		res := make([]int, len(tp.Int32Data))
		for i, v := range tp.Int32Data {
			res[i] = int(v)
		}
		return res
	}
	if len(tp.RawData) > 0 {
		switch tp.DataType {
		case int32(protos.TensorProto_INT64):
			n := len(tp.RawData) / 8
			res := make([]int, n)
			for i := range n {
				res[i] = int(int64(binary.LittleEndian.Uint64(tp.RawData[i*8 : (i+1)*8])))
			}
			return res
		case int32(protos.TensorProto_INT32):
			n := len(tp.RawData) / 4
			res := make([]int, n)
			for i := range n {
				res[i] = int(int32(binary.LittleEndian.Uint32(tp.RawData[i*4 : (i+1)*4])))
			}
			return res
		}
	}
	return nil
}

// IsScalarOrBroadcast1Constant reports whether name refers to a constant (or a unary Cast/Identity
// of a constant) whose shape has all dimensions equal to 1 (including rank-0 scalars).
func (m *Model) IsScalarOrBroadcast1Constant(name string) bool {
	return m.isScalarOrBroadcast1ConstantDepth(name, 0)
}

func (m *Model) isScalarOrBroadcast1ConstantDepth(name string, depth int) bool {
	if name == "" || depth > 8 {
		return false
	}
	if m.IsConstant(name) {
		s := m.InferShapeForName(name)
		if s.Dimensions == nil {
			return false
		}
		for _, d := range s.Dimensions {
			if d != 1 {
				return false
			}
		}
		return true
	}
	node, ok := m.NodeOutputToNode[name]
	if !ok {
		return false
	}
	if (node.OpType == "Cast" || node.OpType == "Identity") && len(node.Input) > 0 {
		return m.isScalarOrBroadcast1ConstantDepth(node.Input[0], depth+1)
	}
	return false
}
