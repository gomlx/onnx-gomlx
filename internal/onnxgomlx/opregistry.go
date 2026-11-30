// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxgomlx

import (
	"fmt"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/model"
)

const (
	// DomainONNX is the canonical domain for standard ONNX operators ("" and "ai.onnx" normalize to this).
	DomainONNX = ""
	// DomainMicrosoft is the ONNX Runtime contrib operator domain.
	DomainMicrosoft = "com.microsoft"
	// DomainONNXML is the ONNX-ML operator domain.
	DomainONNXML = "ai.onnx.ml"
)

// OpContext carries all inputs and model/graph state needed to convert a single ONNX node.
type OpContext struct {
	Model            *Model
	Scope            *model.Scope
	Graph            *Graph
	Node             *protos.NodeProto
	Inputs           []*Node
	ConvertedOutputs map[string]*Node
}

// OpConverter converts a single ONNX node into GoMLX graph node(s).
// For single-output ops, return the output *Node and ConvertNode stores it in ConvertedOutputs[Node.Output[0]].
// For multi-output ops, store additional outputs in ctx.ConvertedOutputs[ctx.Node.Output[i]] and return output[0].
type OpConverter func(ctx *OpContext) *Node

// ShapeInferrer infers the static output shape of an ONNX node for the given output name.
// inferInput recursively resolves input tensor shapes while enforcing recursion depth limits.
// Return a zero-value shapes.Shape{} when the shape cannot be inferred.
type ShapeInferrer func(m *Model, node *protos.NodeProto, outputName string, inferInput func(name string) shapes.Shape) shapes.Shape

// OpSpec describes an ONNX operator's conversion, optional static shape inference, and metadata.
type OpSpec struct {
	Convert         OpConverter
	InferShape      ShapeInferrer
	RequiresContext bool
}

type opKey struct {
	domain string
	opType string
}

var (
	registeredOps       = make(map[opKey]OpSpec)
	registeredOpsByName = make(map[string]opKey)
)

// NormalizeDomain maps standard ONNX domain aliases ("ai.onnx") to DomainONNX ("").
func NormalizeDomain(domain string) string {
	if domain == "ai.onnx" {
		return DomainONNX
	}
	return domain
}

// RegisterOp registers an ONNX operator specification for the given domain and opType.
// If an entry already exists for (domain, opType), non-nil fields are merged; duplicate
// Convert or InferShape registrations panic to catch accidental overrides early.
func RegisterOp(domain, opType string, spec OpSpec) {
	normDomain := NormalizeDomain(domain)
	key := opKey{domain: normDomain, opType: opType}
	existing, exists := registeredOps[key]
	if exists {
		if spec.Convert != nil {
			if existing.Convert != nil {
				panic(fmt.Sprintf("duplicate ONNX op converter registration for domain=%q opType=%q", normDomain, opType))
			}
			existing.Convert = spec.Convert
		}
		if spec.InferShape != nil {
			if existing.InferShape != nil {
				panic(fmt.Sprintf("duplicate ONNX shape inferrer registration for domain=%q opType=%q", normDomain, opType))
			}
			existing.InferShape = spec.InferShape
		}
		existing.RequiresContext = existing.RequiresContext || spec.RequiresContext
		registeredOps[key] = existing
	} else {
		registeredOps[key] = spec
	}

	// Track a domain-agnostic fallback for models/tests that omit node.Domain.
	// Standard ONNX domain always takes precedence over custom domains.
	prevKey, hasPrev := registeredOpsByName[opType]
	if !hasPrev || (prevKey.domain != DomainONNX && normDomain == DomainONNX) {
		registeredOpsByName[opType] = key
	}
}

// RegisterConverter registers a converter for the given domain and opType.
func RegisterConverter(domain, opType string, convert OpConverter) {
	RegisterOp(domain, opType, OpSpec{Convert: convert})
}

// RegisterShapeInferrer registers a static shape inferrer for the given domain and opType.
func RegisterShapeInferrer(domain, opType string, infer ShapeInferrer) {
	RegisterOp(domain, opType, OpSpec{InferShape: infer})
}

// LookupOp looks up the registered OpSpec for (domain, opType).
// When domain is empty ("") or "ai.onnx" and no default-domain entry exists, it falls back
// to a custom-domain registration with the same opType (supporting synthetic protos and
// models that omit node.Domain).
func LookupOp(domain, opType string) (OpSpec, bool) {
	normDomain := NormalizeDomain(domain)
	if spec, ok := registeredOps[opKey{domain: normDomain, opType: opType}]; ok {
		return spec, true
	}
	if normDomain == DomainONNX {
		if fallbackKey, ok := registeredOpsByName[opType]; ok {
			spec, ok := registeredOps[fallbackKey]
			return spec, ok
		}
	}
	return OpSpec{}, false
}

// HasRegisteredOps reports whether any ONNX operators have been registered.
func HasRegisteredOps() bool {
	return len(registeredOps) > 0
}
