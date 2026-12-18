// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxgomlx

import (
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/exceptions"
)

// GetNodeAttr returns the given node attribute. If required is true, it panics with a message about
// the missing attribute.
func GetNodeAttr(node *protos.NodeProto, name string, required bool) *protos.AttributeProto {
	for _, attr := range node.Attribute {
		if attr.Name == name {
			return attr
		}
	}
	if required {
		exceptions.Panicf("ONNX %s is missing required attribute %q", NodeToString(node), name)
	}
	return nil
}

// AssertNodeAttrType panics if attr does not have the expected attributeType.
func AssertNodeAttrType(node *protos.NodeProto, attr *protos.AttributeProto, attributeType protos.AttributeProto_AttributeType) {
	if attr.Type != attributeType {
		exceptions.Panicf("unsupported ONNX attribute %q of type %q in %s", attr.Name, attr.Type, NodeToString(node))
	}
}

// MustGetIntAttr gets the attribute as an integer.
// It panics with an exception if attribute is not set or if it is of the wrong type.
func MustGetIntAttr(node *protos.NodeProto, attrName string) int {
	attr := GetNodeAttr(node, attrName, true)
	AssertNodeAttrType(node, attr, protos.AttributeProto_INT)
	return int(attr.I)
}

// GetIntAttrOr gets an integer attribute for node if present or returns defaultValue.
// It panics with an error message if the attribute is present but is of the wrong type.
func GetIntAttrOr(node *protos.NodeProto, attrName string, defaultValue int) int {
	attr := GetNodeAttr(node, attrName, false)
	if attr == nil {
		return defaultValue
	}
	AssertNodeAttrType(node, attr, protos.AttributeProto_INT)
	return int(attr.I)
}

// GetDTypeAttrOr gets an int attribute for node if present and converts it to a GoMLX dtype,
// or returns defaultValue. It panics if the attribute is present with the wrong type or unknown dtype.
func GetDTypeAttrOr(node *protos.NodeProto, attrName string, defaultValue dtypes.DType) dtypes.DType {
	attr := GetNodeAttr(node, attrName, false)
	if attr == nil {
		return defaultValue
	}
	AssertNodeAttrType(node, attr, protos.AttributeProto_INT)
	onnxDType := protos.TensorProto_DataType(int32(attr.I))
	dtype, err := DTypeForONNX(onnxDType)
	if err != nil {
		exceptions.Panicf("unsupported ONNX data type %q for attribute %q in %s", onnxDType, attrName, NodeToString(node))
	}
	return dtype
}

// GetBoolAttrOr gets a boolean attribute (ONNX uses an int value of 0 or 1) for node if present
// or returns defaultValue.
func GetBoolAttrOr(node *protos.NodeProto, attrName string, defaultValue bool) bool {
	defaultInt := 0
	if defaultValue {
		defaultInt = 1
	}
	intValue := GetIntAttrOr(node, attrName, defaultInt)
	return intValue != 0
}

// GetFloatAttrOr gets a float attribute for node if present or returns defaultValue.
func GetFloatAttrOr(node *protos.NodeProto, attrName string, defaultValue float32) float32 {
	attr := GetNodeAttr(node, attrName, false)
	if attr == nil {
		return defaultValue
	}
	AssertNodeAttrType(node, attr, protos.AttributeProto_FLOAT)
	return attr.F
}

// GetStringAttrOr gets a string attribute for node if present or returns defaultValue.
func GetStringAttrOr(node *protos.NodeProto, attrName string, defaultValue string) string {
	attr := GetNodeAttr(node, attrName, false)
	if attr == nil {
		return defaultValue
	}
	AssertNodeAttrType(node, attr, protos.AttributeProto_STRING)
	return string(attr.S)
}

// GetIntsAttrOr gets an integer list attribute for node if present or returns defaultValues.
func GetIntsAttrOr(node *protos.NodeProto, attrName string, defaultValues []int) []int {
	attr := GetNodeAttr(node, attrName, false)
	if attr == nil {
		return defaultValues
	}
	AssertNodeAttrType(node, attr, protos.AttributeProto_INTS)
	return SliceMap(attr.Ints, func(i int64) int { return int(i) })
}

// GetInt64sAttrOr gets an int64 list attribute for node if present or returns defaultValues.
//
// Unlike GetIntsAttrOr it returns the attribute values unconverted, so values
// like open-ended bounds (math.MaxInt64) survive untruncated on 32-bit
// platforms where int is 32 bits.
func GetInt64sAttrOr(node *protos.NodeProto, attrName string, defaultValues []int64) []int64 {
	attr := GetNodeAttr(node, attrName, false)
	if attr == nil {
		return defaultValues
	}
	AssertNodeAttrType(node, attr, protos.AttributeProto_INTS)
	return attr.Ints
}

// GetFloatsAttrOr gets a float list attribute for node if present or returns defaultValues.
func GetFloatsAttrOr(node *protos.NodeProto, attrName string, defaultValues []float32) []float32 {
	attr := GetNodeAttr(node, attrName, false)
	if attr == nil {
		return defaultValues
	}
	AssertNodeAttrType(node, attr, protos.AttributeProto_FLOATS)
	return attr.Floats
}

// GetStringsAttrOr gets a string list attribute for node if present or returns defaultValues.
func GetStringsAttrOr(node *protos.NodeProto, attrName string, defaultValues []string) []string {
	attr := GetNodeAttr(node, attrName, false)
	if attr == nil {
		return defaultValues
	}
	AssertNodeAttrType(node, attr, protos.AttributeProto_STRINGS)
	return SliceMap(attr.Strings, func(v []byte) string { return string(v) })
}
