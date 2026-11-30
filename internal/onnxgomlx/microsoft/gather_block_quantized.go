// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package microsoft

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/nn"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx/ops"
)

func init() {
	onnxgomlx.RegisterOp(onnxgomlx.DomainMicrosoft, "GatherBlockQuantized", onnxgomlx.OpSpec{
		Convert:    convertGatherBlockQuantized,
		InferShape: inferGatherBlockQuantizedShape,
	})
}

func inferGatherBlockQuantizedShape(_ *onnxgomlx.Model, node *protos.NodeProto, _ string, inferInput func(string) shapes.Shape) shapes.Shape {
	if len(node.Input) < 2 {
		return shapes.Shape{}
	}
	dataShape := inferInput(node.Input[0])
	indShape := inferInput(node.Input[1])
	if len(dataShape.Dimensions) != 2 || indShape.Dimensions == nil {
		return shapes.Shape{}
	}
	bits := onnxgomlx.GetIntAttrOr(node, "bits", 4)
	gatherAxis := onnxgomlx.GetIntAttrOr(node, "gather_axis", 0)
	quantizeAxis := onnxgomlx.GetIntAttrOr(node, "quantize_axis", 1)
	if gatherAxis < 0 {
		gatherAxis += len(dataShape.Dimensions)
	}
	if quantizeAxis < 0 {
		quantizeAxis += len(dataShape.Dimensions)
	}
	if (bits != 2 && bits != 4 && bits != 8) || gatherAxis != 0 || quantizeAxis != 1 {
		return shapes.Shape{}
	}
	hiddenSize := dataShape.Dimensions[1]
	if hiddenSize > 0 && bits < 8 && dataShape.DType == dtypes.Uint8 {
		hiddenSize *= 8 / bits
	}
	outDType := dtypes.Float32
	if len(node.Input) > 2 && node.Input[2] != "" {
		if scaleShape := inferInput(node.Input[2]); scaleShape.DType != dtypes.InvalidDType {
			outDType = scaleShape.DType
		}
	}
	outDims := make([]int, len(indShape.Dimensions)+1)
	copy(outDims, indShape.Dimensions)
	outDims[len(indShape.Dimensions)] = hiddenSize
	return shapes.Shape{DType: outDType, Dimensions: outDims}
}

// convertGatherBlockQuantized converts ORT's com.microsoft::GatherBlockQuantized operator
// via nn.QuantizedGather.
func convertGatherBlockQuantized(ctx *onnxgomlx.OpContext) *Node {
	node, inputs := ctx.Node, ctx.Inputs
	if len(inputs) < 3 || inputs[0] == nil || inputs[1] == nil || inputs[2] == nil {
		exceptions.Panicf("GatherBlockQuantized requires data, indices and scales in %s", onnxgomlx.NodeToString(node))
	}
	weights, indices, scales := inputs[0], inputs[1], inputs[2]
	var zeroPoints *Node
	if len(inputs) > 3 {
		zeroPoints = inputs[3]
	}

	bits := onnxgomlx.GetIntAttrOr(node, "bits", 4)
	blockSize := onnxgomlx.GetIntAttrOr(node, "block_size", 32)
	gatherAxis := onnxgomlx.GetIntAttrOr(node, "gather_axis", 0)
	quantizeAxis := onnxgomlx.GetIntAttrOr(node, "quantize_axis", 1)
	if weights.Rank() != 2 || scales.Rank() != 2 || (zeroPoints != nil && zeroPoints.Rank() != 2) {
		exceptions.Panicf("GatherBlockQuantized: only rank-2 tables are supported, got weights=%s scales=%s", weights.Shape(), scales.Shape())
	}
	if gatherAxis < 0 {
		gatherAxis += weights.Rank()
	}
	if quantizeAxis < 0 {
		quantizeAxis += weights.Rank()
	}
	if (bits != 2 && bits != 4 && bits != 8) || blockSize <= 0 || blockSize&(blockSize-1) != 0 {
		exceptions.Panicf("GatherBlockQuantized: unsupported bits=%d or block_size=%d", bits, blockSize)
	}
	if gatherAxis != 0 || quantizeAxis != 1 {
		exceptions.Panicf("GatherBlockQuantized: only gather_axis=0 and quantize_axis=1 are supported, got gather_axis=%d quantize_axis=%d", gatherAxis, quantizeAxis)
	}

	vocabSize := weights.Shape().Dim(0)
	packedWidth := weights.Shape().Dim(1)
	if vocabSize <= 0 || packedWidth <= 0 {
		exceptions.Panicf("GatherBlockQuantized: table dimensions must be static and positive, got %s", weights.Shape())
	}

	packedWeights := bits < 8 && weights.DType() == dtypes.Uint8
	var hiddenSize int
	switch {
	case packedWeights:
		hiddenSize = packedWidth * (8 / bits)
	case bits == 8 && (weights.DType() == dtypes.Uint8 || weights.DType() == dtypes.Int8):
		hiddenSize = packedWidth
	case (bits == 4 && (weights.DType() == dtypes.Uint4 || weights.DType() == dtypes.Int4)) ||
		(bits == 2 && (weights.DType() == dtypes.Uint2 || weights.DType() == dtypes.Int2)):
		hiddenSize = packedWidth
	default:
		exceptions.Panicf("GatherBlockQuantized: unsupported weights dtype %s for bits=%d", weights.DType(), bits)
	}

	blocks := (hiddenSize + blockSize - 1) / blockSize
	if scales.Shape().Dim(0) != vocabSize || scales.Shape().Dim(1) != blocks {
		exceptions.Panicf("GatherBlockQuantized: incompatible weights %s and scales %s (expected [%d, %d])",
			weights.Shape(), scales.Shape(), vocabSize, blocks)
	}
	if zeroPoints != nil {
		if zeroPoints.Shape().Dim(0) != vocabSize {
			exceptions.Panicf("GatherBlockQuantized: incompatible zeroPoints %s for vocabSize=%d", zeroPoints.Shape(), vocabSize)
		}
		if bits < 8 && zeroPoints.DType() == dtypes.Uint8 {
			expectedPackedZPCols := (blocks*bits + 7) / 8
			if zeroPoints.Shape().Dim(1) != expectedPackedZPCols {
				exceptions.Panicf("GatherBlockQuantized: expected packed zeroPoints [%d, %d], got %s",
					vocabSize, expectedPackedZPCols, zeroPoints.Shape())
			}
		} else if zeroPoints.Shape().Dim(1) != blocks {
			exceptions.Panicf("GatherBlockQuantized: expected zeroPoints [%d, %d], got %s",
				vocabSize, blocks, zeroPoints.Shape())
		}
	}

	normIndices := ops.NormalizeNegativeIndicesForAxis(weights, indices, 0)
	gatherIndices := ExpandAxes(normIndices, -1)

	if !packedWeights {
		return nn.QuantizedGather(weights, gatherIndices, &Quantization{
			Scheme:    compute.QuantLinear,
			Scale:     scales,
			ZeroPoint: zeroPoints,
			BlockAxis: 1,
			BlockSize: blockSize,
		})
	}

	subDType := dtypes.Uint4
	if bits == 2 {
		subDType = dtypes.Uint2
	}
	zpNode := zeroPoints
	if zpNode != nil && zpNode.DType() == dtypes.Uint8 {
		backend := weights.Graph().Backend()
		if backend != nil && backend.Capabilities().DTypes[subDType] && zpNode.Shape().Dim(1)*(8/bits) == blocks {
			zpNode = Reshape(Bitcast(zpNode, subDType), vocabSize, blocks)
		} else {
			zpUnpacked := ConvertDType(unpackNBits(zpNode, bits), dtypes.Uint8)
			if zpUnpacked.Shape().Dim(1) != blocks {
				zpUnpacked = Slice(zpUnpacked, AxisRange(), AxisRange(0, blocks))
			}
			zpNode = zpUnpacked
		}
	}
	return nn.QuantizedGather(weights, gatherIndices, &Quantization{
		Scheme:      compute.QuantLinear,
		Scale:       scales,
		ZeroPoint:   zpNode,
		BlockAxis:   1,
		BlockSize:   blockSize,
		PackedDType: subDType,
	})
}
