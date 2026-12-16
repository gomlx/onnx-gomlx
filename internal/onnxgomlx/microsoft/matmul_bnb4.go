// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package microsoft

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/nn"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx/ops"
)

// bnbFP4LookupTable contains the 16 fixed bitsandbytes FP4 (quant_type=0) dequantization values.
var bnbFP4LookupTable = [16]float32{
	0.0, 0.005208333489, 0.6666666865, 1.0,
	0.3333333433, 0.5, 0.1666666716, 0.25,
	0.0, -0.005208333489, -0.6666666865, -1.0,
	-0.3333333433, -0.5, -0.1666666716, -0.25,
}

func init() {
	onnxgomlx.RegisterOp(onnxgomlx.DomainMicrosoft, "MatMulBnb4", onnxgomlx.OpSpec{
		Convert:    convertMatMulBnb4,
		InferShape: inferMatMulNBitsShape,
	})
}

// convertMatMulBnb4 implements Microsoft's bitsandbytes 4-bit block-quantized MatMulBnb4
// operator (quant_type=0 for FP4, quant_type=1 for NF4).
//
// In MatMulBnb4, B is a flat 1D Uint8 tensor of ceil(N*K/2) bytes representing a row-major
// [N, K] matrix packed high-nibble-first (byte[i] = (q[2i] << 4) | q[2i+1]), and absmax is
// a flat 1D float tensor of ceil(N*K/block_size) per-block scales across the flattened matrix.
//
// When quant_type == 1 (NF4) and K is divisible by block_size (and even), blocking is strictly
// per-row and delegates to nn.QuantizedDense with compute.QuantNF4 + PackedDType=Uint4 so
// backends with fused NF4 kernels (Go, CUDA, ONNX Runtime) execute without unpacking weights.
// When K is not divisible by block_size (cross-row blocks) or quant_type == 0 (FP4), it
// dequantizes the flat 1D blocks and performs MatMul.
func convertMatMulBnb4(ctx *onnxgomlx.OpContext) *Node {
	m, node, inputs := ctx.Model, ctx.Node, ctx.Inputs
	if len(inputs) < 3 {
		exceptions.Panicf("MatMulBnb4 requires 3 inputs (A, B, absmax), got %d in %s", len(inputs), onnxgomlx.NodeToString(node))
	}
	a, packed, absmax := inputs[0], inputs[1], inputs[2]
	k := onnxgomlx.GetIntAttrOr(node, "K", 0)
	n := onnxgomlx.GetIntAttrOr(node, "N", 0)
	blockSize := onnxgomlx.GetIntAttrOr(node, "block_size", 64)
	quantType := onnxgomlx.GetIntAttrOr(node, "quant_type", 1)
	if k <= 0 || n <= 0 || blockSize <= 0 {
		exceptions.Panicf("MatMulBnb4: invalid K=%d, N=%d, block_size=%d", k, n, blockSize)
	}
	if quantType != 0 && quantType != 1 {
		exceptions.Panicf("MatMulBnb4: unsupported quant_type=%d (expected 0=FP4 or 1=NF4)", quantType)
	}

	totalElems := n * k
	expectedBytes := (totalElems + 1) / 2
	expectedBlocks := (totalElems + blockSize - 1) / blockSize
	if packed.DType() != dtypes.Uint8 || packed.Shape().Size() != expectedBytes {
		exceptions.Panicf("MatMulBnb4: invalid packed weights %s (expected Uint8 with %d bytes for N=%d, K=%d)",
			packed.Shape(), expectedBytes, n, k)
	}
	if absmax.Shape().Size() != expectedBlocks {
		exceptions.Panicf("MatMulBnb4: invalid absmax %s (expected %d elements for N=%d, K=%d, block_size=%d)",
			absmax.Shape(), expectedBlocks, n, k, blockSize)
	}

	if a.Rank() == 0 {
		exceptions.Panicf("MatMulBnb4: input A must have rank >= 1, got %s", a.Shape())
	}
	if a.Shape().Dim(a.Rank()-1) == shapes.DynamicDim {
		specs := DimensionSpecsFor(a)
		specs[len(specs)-1] = StaticDim(k)
		a = DynamicReshape(a, specs...)
	} else if a.Shape().Dim(a.Rank()-1) != k {
		exceptions.Panicf("MatMulBnb4: input A trailing dim (%d) must match K (%d)", a.Shape().Dim(a.Rank()-1), k)
	}

	g := a.Graph()

	// Fast fused path: NF4 with row-aligned blocks (K % block_size == 0 and K % 2 == 0)
	// maps directly to nn.QuantizedDense(QuantNF4, PackedDType=Uint4) after swapping nibbles
	// from MatMulBnb4's high-nibble-first order to GoMLX's low-nibble-first Uint4 order.
	if quantType == 1 && a.DType() != dtypes.Float64 && k%blockSize == 0 && k%2 == 0 {
		scalesForQuant := absmax
		switch absmax.DType() {
		case dtypes.Float32, dtypes.Float16, dtypes.BFloat16:
		default:
			scalesForQuant = ConvertDType(absmax, dtypes.Float32)
		}
		scales2D := Reshape(scalesForQuant, n, k/blockSize)

		// Swap high and low nibbles of each packed Uint8 byte: (b >> 4) | (b << 4).
		bU8 := Reshape(packed, n, k/2)
		four := Scalar(g, dtypes.Uint8, uint8(4))
		swapped := BitwiseOr(BitwiseShiftRightLogical(bU8, four), BitwiseShiftLeft(bU8, four))

		quantizedMatmul := ctx.Scope != nil && model.GetParamOr(ctx.Scope, layers.ParamQuantizedMatmul, false)
		cfg := QuantizedDenseConfig{
			WeightQuantization: &Quantization{
				Scheme:      compute.QuantNF4,
				Scale:       scales2D,
				BlockAxis:   1,
				BlockSize:   blockSize,
				PackedDType: dtypes.Uint4,
			},
			WeightLayout:    compute.DenseLayoutOutputsInput,
			QuantizedMatmul: quantizedMatmul,
		}
		return nn.QuantizedDense(a, swapped, nil, cfg)
	}

	// General flat-block path: handles cross-row blocks (K % block_size != 0), FP4 (quant_type=0),
	// and Float64 activations.
	bFlat := ConvertDType(Reshape(packed, expectedBytes), dtypes.Int32)
	mask := Scalar(g, dtypes.Int32, int32(0x0F))
	hi := BitwiseAnd(BitwiseShiftRightLogical(bFlat, Scalar(g, dtypes.Int32, int32(4))), mask)
	lo := BitwiseAnd(bFlat, mask)
	nibbles := Reshape(Concatenate([]*Node{InsertAxes(hi, -1), InsertAxes(lo, -1)}, -1), expectedBytes*2)
	if expectedBytes*2 != totalElems {
		nibbles = Slice(nibbles, AxisRange(0, totalElems))
	}

	var lut *Node
	if quantType == 1 {
		lut = Const(g, compute.NF4LookupTable[:])
	} else {
		lut = Const(g, bnbFP4LookupTable[:])
	}
	dequantFlat := GatherAxis(lut, nibbles, 0) // [totalElems] Float32

	absmaxF32 := ConvertDType(Reshape(absmax, expectedBlocks, 1), dtypes.Float32)
	absmaxExp := Reshape(BroadcastToDims(absmaxF32, expectedBlocks, blockSize), expectedBlocks*blockSize)
	if expectedBlocks*blockSize != totalElems {
		absmaxExp = Slice(absmaxExp, AxisRange(0, totalElems))
	}

	weights := Reshape(Mul(dequantFlat, absmaxExp), n, k)
	if weights.DType() != a.DType() {
		weights = ConvertDType(weights, a.DType())
	}
	return ops.ConvertMatMul(m, a, Transpose(weights, 0, 1))
}
