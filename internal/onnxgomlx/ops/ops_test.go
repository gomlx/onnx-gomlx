// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"fmt"
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/graph/graphtest"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/support/testutil"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestONNXWhere(t *testing.T) {
	graphtest.RunTestGraphFn(t, "Where(): Dense", func(g *Graph) (inputs, outputs []*Node) {
		cond := ConvertDType(Iota(g, shapes.Make(dtypes.Int32, 3, 2), -1), dtypes.Bool)
		onTrue := OnePlus(IotaFull(g, shapes.Make(dtypes.Float32, 3, 2)))
		onFalse := Neg(onTrue)
		inputs = []*Node{cond, onTrue, onFalse}
		// Use strict mode model since all dtypes match
		m := createTestModelWithDTypePromoConfig(false, false)
		outputs = []*Node{
			onnxWhere(m, []*Node{cond, onTrue, onFalse}),
			onnxWhere(m, []*Node{Const(g, true), onTrue, onFalse}),
			onnxWhere(m, []*Node{Const(g, false), onTrue, onFalse}),
			onnxWhere(m, []*Node{cond, Const(g, float32(100)), onFalse}),
			onnxWhere(m, []*Node{cond, onTrue, Const(g, []float32{100, 1000})}),
		}
		return
	}, []any{
		[][]float32{{-1, 2}, {-3, 4}, {-5, 6}},
		[][]float32{{1, 2}, {3, 4}, {5, 6}},
		[][]float32{{-1, -2}, {-3, -4}, {-5, -6}},
		[][]float32{{-1, 100}, {-3, 100}, {-5, 100}},
		[][]float32{{100, 2}, {100, 4}, {100, 6}},
	}, -1)
}

func TestONNXGather(t *testing.T) {
	graphtest.RunTestGraphFn(t, "ONNXGather(axis=0)", func(g *Graph) (inputs, outputs []*Node) {
		data := Const(g, [][]float32{{1.0, 1.2}, {2.3, 3.4}, {4.5, 5.7}})
		indices := Const(g, [][]int32{{0, 1}, {1, 2}})
		inputs = []*Node{data, indices}
		outputs = []*Node{ONNXGather(data, indices, 0)}
		return
	}, []any{
		[][][]float32{
			{
				{1.0, 1.2},
				{2.3, 3.4},
			},
			{
				{2.3, 3.4},
				{4.5, 5.7},
			},
		},
	}, -1)

	graphtest.RunTestGraphFn(t, "ONNXGather(axis=1)", func(g *Graph) (inputs, outputs []*Node) {
		data := Const(g, [][]float32{
			{1.0, 1.2, 1.9},
			{2.3, 3.4, 3.9},
			{4.5, 5.7, 5.9},
		})
		indices := Const(g, [][]int32{{0, 2}})
		inputs = []*Node{data, indices}
		outputs = []*Node{ONNXGather(data, indices, 1)}
		return
	}, []any{
		[][][]float32{
			{{1.0, 1.9}},
			{{2.3, 3.9}},
			{{4.5, 5.9}},
		},
	}, -1)

	// Test negative indices: -1 means last element, -2 means second-to-last, etc.
	graphtest.RunTestGraphFn(t, "ONNXGather(axis=0, negative indices)", func(g *Graph) (inputs, outputs []*Node) {
		data := Const(g, [][]float32{{1.0, 1.2}, {2.3, 3.4}, {4.5, 5.7}})
		// -1 -> 2 (last), -2 -> 1, -3 -> 0
		indices := Const(g, []int32{-1, -2, -3})
		inputs = []*Node{data, indices}
		outputs = []*Node{ONNXGather(data, indices, 0)}
		return
	}, []any{
		// indices shape [3] -> output shape [3, 2]
		[][]float32{
			{4.5, 5.7}, // index -1 -> row 2
			{2.3, 3.4}, // index -2 -> row 1
			{1.0, 1.2}, // index -3 -> row 0
		},
	}, -1)

	graphtest.RunTestGraphFn(t, "ONNXGather(axis=1, negative indices)", func(g *Graph) (inputs, outputs []*Node) {
		data := Const(g, [][]float32{
			{1.0, 1.2, 1.9},
			{2.3, 3.4, 3.9},
			{4.5, 5.7, 5.9},
		})
		// -1 -> 2 (last column)
		indices := Const(g, []int32{-1})
		inputs = []*Node{data, indices}
		outputs = []*Node{ONNXGather(data, indices, 1)}
		return
	}, []any{
		// data shape [3, 3], indices shape [1] -> output shape [3, 1]
		[][]float32{
			{1.9}, // row 0, col -1 (last)
			{3.9}, // row 1, col -1 (last)
			{5.9}, // row 2, col -1 (last)
		},
	}, -1)
}

func TestONNXGatherND(t *testing.T) {
	// Test case from ONNX specification example 1:
	// data = [[0,1],[2,3]]
	// indices = [[0,0],[1,1]]
	// output = [0,3]
	graphtest.RunTestGraphFn(t, "onnxGatherND: basic 2D", func(g *Graph) (inputs, outputs []*Node) {
		data := Const(g, [][]int32{{0, 1}, {2, 3}})
		indices := Const(g, [][]int32{{0, 0}, {1, 1}})
		inputs = []*Node{data, indices}
		outputs = []*Node{onnxGatherND(data, indices, 0)}
		return
	}, []any{
		[]int32{0, 3},
	}, -1)

	// Test case from ONNX specification example 2:
	// data = [[0,1],[2,3]]
	// indices = [[1],[0]]
	// output = [[2,3],[0,1]]
	graphtest.RunTestGraphFn(t, "onnxGatherND: partial indexing", func(g *Graph) (inputs, outputs []*Node) {
		data := Const(g, [][]int32{{0, 1}, {2, 3}})
		indices := Const(g, [][]int32{{1}, {0}})
		inputs = []*Node{data, indices}
		outputs = []*Node{onnxGatherND(data, indices, 0)}
		return
	}, []any{
		[][]int32{{2, 3}, {0, 1}},
	}, -1)

	// Test case from ONNX specification example 3:
	// data = [[[0,1],[2,3]],[[4,5],[6,7]]]
	// indices = [[0,1],[1,0]]
	// output = [[2,3],[4,5]]
	graphtest.RunTestGraphFn(t, "onnxGatherND: 3D data", func(g *Graph) (inputs, outputs []*Node) {
		data := Const(g, [][][]int32{{{0, 1}, {2, 3}}, {{4, 5}, {6, 7}}})
		indices := Const(g, [][]int32{{0, 1}, {1, 0}})
		inputs = []*Node{data, indices}
		outputs = []*Node{onnxGatherND(data, indices, 0)}
		return
	}, []any{
		[][]int32{{2, 3}, {4, 5}},
	}, -1)
}

func TestONNXGatherNDNegativeIndices(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	tests := []struct {
		name                string
		data, indices, want any
	}{
		{
			name:    "mixed coordinates with different axis sizes",
			data:    [][]int32{{1, 2, 3}, {4, 5, 6}},
			indices: [][]int64{{0, -1}, {-1, 0}, {-2, -3}, {1, 1}},
			want:    []int32{3, 4, 1, 5},
		},
		{
			name:    "partial indexing with int32 indices",
			data:    [][][]int32{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}},
			indices: [][]int32{{-1}, {0}},
			want:    [][][]int32{{{5, 6}, {7, 8}}, {{1, 2}, {3, 4}}},
		},
		{
			name:    "higher rank indices",
			data:    [][]int32{{1, 2, 3}, {4, 5, 6}},
			indices: [][][]int64{{{0, -1}, {-1, 0}}, {{-2, -2}, {1, -1}}},
			want:    [][]int32{{3, 4}, {2, 6}},
		},
		{
			name:    "single index vector",
			data:    [][]int32{{1, 2, 3}, {4, 5, 6}},
			indices: []int64{-1, -2},
			want:    int32(5),
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			exec := MustNewExec(backend, func(data, indices *Node) *Node {
				return onnxGatherND(data, indices, 0)
			})
			defer exec.Finalize()
			got := exec.MustExec(test.data, test.indices)[0]
			defer got.FinalizeAll()
			assert.Equal(t, test.want, got.Value())
		})
	}
}

func TestTile(t *testing.T) {
	graphtest.RunTestGraphFn(t, "Tile 1D", func(g *Graph) (inputs, outputs []*Node) {
		operand := Const(g, []float32{1, 2})
		inputs = []*Node{operand}
		outputs = []*Node{onnxTile(operand, []int{2})}
		return
	}, []any{
		[]float32{1, 2, 1, 2},
	}, -1)

	graphtest.RunTestGraphFn(t, "Tile 2D", func(g *Graph) (inputs, outputs []*Node) {
		operand := Const(g, [][]float32{{1.0, 1.2}, {2.3, 3.4}, {4.5, 5.7}})
		inputs = []*Node{operand}
		outputs = []*Node{onnxTile(operand, []int{1, 2})}
		return
	}, []any{
		[][]float32{
			{1.0, 1.2, 1.0, 1.2},
			{2.3, 3.4, 2.3, 3.4},
			{4.5, 5.7, 4.5, 5.7},
		},
	}, -1)
}

func TestRangeCount(t *testing.T) {
	backend := testutil.BuildTestBackend()
	testFn := func(start, limit, delta any, want int) {
		startT := tensors.MustFromAnyValue(start)
		limitT := tensors.MustFromAnyValue(limit)
		deltaT := tensors.MustFromAnyValue(delta)
		got := rangeCount(backend, startT, limitT, deltaT)
		fmt.Printf("\trangeCount(start=%s, limit=%s, delta=%s) = %d (want %d)\n", startT, limitT, deltaT, got, want)
		assert.Equal(t, want, got)
	}

	testFn(uint8(3), uint8(9), uint8(3), 2)
	testFn(uint8(3), uint8(8), uint8(3), 2)
	testFn(uint8(3), uint8(7), uint8(3), 2)
	testFn(float32(3), float32(9.1), float32(3), 3)
	testFn(int32(10), int32(4), int32(-2), 3)
	testFn(int32(10), int32(5), int32(-2), 3)
	testFn(float64(10), float64(3.9), float64(-2), 4)
}

func TestOnnxGatherElements(t *testing.T) {
	graphtest.RunTestGraphFn(t, "GatherElements", func(g *Graph) (inputs, outputs []*Node) {
		data := Const(g, [][]float32{{1, 2}, {3, 4}})
		indices := Const(g, [][]int32{{0, 0}, {1, 0}})
		inputs = []*Node{data, indices}
		outputs = []*Node{
			onnxGatherElements(data, indices, 0),
			onnxGatherElements(data, indices, 1),
		}
		return
	}, []any{
		[][]float32{{1, 2}, {3, 2}},
		[][]float32{{1, 1}, {4, 3}},
	}, -1)

	graphtest.RunTestGraphFn(t, "GatherElements w/ incomplete indices", func(g *Graph) (inputs, outputs []*Node) {
		data := OnePlus(IotaFull(g, shapes.Make(dtypes.Float64, 3, 2)))
		indices0 := Const(g, [][]int8{{1, 2}})
		indices1 := Const(g, [][]int8{{0}, {0}, {1}})
		outputs = []*Node{
			onnxGatherElements(data, indices0, 0),
			onnxGatherElements(data, indices1, 1),
		}
		return
	}, []any{
		[][]float64{{3, 6}},
		[][]float64{{1}, {3}, {6}},
	}, -1)

	graphtest.RunTestGraphFn(t, "GatherElements: shape test with larger shapes", func(g *Graph) (inputs, outputs []*Node) {
		data := IotaFull(g, shapes.Make(dtypes.Float64, 3, 2, 512))
		indices := Iota(g, shapes.Make(dtypes.Int64, 3, 2, 7), 0)
		outputs = []*Node{
			Const(g, onnxGatherElements(data, indices, 2).Shape().Dimensions),
		}
		return
	}, []any{
		[]int64{3, 2, 7},
	}, -1)
}

func TestONNXCumSum(t *testing.T) {
	graphtest.RunTestGraphFn(t, "CumSum", func(g *Graph) (inputs, outputs []*Node) {
		operand := Const(g, []float32{1, 2, 3})
		inputs = []*Node{operand}
		outputs = []*Node{
			onnxCumSum(operand, 0, false, false),
			onnxCumSum(operand, 0, true, false),
			onnxCumSum(operand, 0, false, true),
			onnxCumSum(operand, 0, true, true),
		}
		return
	}, []any{
		[]float32{1, 3, 6},
		[]float32{0, 1, 3},
		[]float32{6, 5, 3},
		[]float32{5, 3, 0},
	}, -1)
}

func TestONNXFlatten(t *testing.T) {
	backend := testutil.BuildTestBackend()
	testIdx := 0
	flattenFn := func(shape shapes.Shape, splitAxis int) shapes.Shape {
		g := NewGraph(backend, fmt.Sprintf("Flatten #%d", testIdx))
		testIdx++
		operand := IotaFull(g, shape)
		newShape := onnxFlatten(operand, splitAxis).Shape()
		g.Finalize()
		return newShape
	}

	// Scalar becomes a 1x1 matrix.
	flattenFn(shapes.Make(dtypes.Float32), 0).Assert(dtypes.Float32, 1, 1)

	// Vector can be split in 2 different ways.
	flattenFn(shapes.Make(dtypes.Int32, 7), 0).Assert(dtypes.Int32, 1, 7)
	flattenFn(shapes.Make(dtypes.Int32, 7), 1).AssertDims(7, 1)

	// Higher-dimensional tensor.
	flattenFn(shapes.Make(dtypes.Float32, 7, 2, 3, 4), 2).AssertDims(14, 12)
}

func TestONNXDequantizeLinear(t *testing.T) {
	graphtest.RunTestGraphFn(t, "DequantizeLinear-scalar", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]int8{{-1, 0, 1}, {-2, 3, 4}})
		scale := Const(g, float32(3))
		inputs = []*Node{x, scale}
		outputs = []*Node{
			onnxDequantizeLinear(x, scale, nil, 1, scale.DType()),
		}
		return
	}, []any{
		[][]float32{{-3, 0, 3}, {-6, 9, 12}},
	}, -1)

	graphtest.RunTestGraphFn(t, "DequantizeLinear-outputDType", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]int8{{-1, 0, 1}, {-2, 3, 4}})
		scale := Const(g, float32(3))
		inputs = []*Node{x, scale}
		outputs = []*Node{
			onnxDequantizeLinear(x, scale, nil, 1, dtypes.Float64),
		}
		return
	}, []any{
		[][]float64{{-3, 0, 3}, {-6, 9, 12}},
	}, -1)

	graphtest.RunTestGraphFn(t, "DequantizeLinear-zero-point", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]int8{{-1, 0, 1}, {-2, 3, 4}})
		scale := Const(g, float32(3))
		zeroPoint := Const(g, int8(1))
		inputs = []*Node{x, scale}
		outputs = []*Node{
			onnxDequantizeLinear(x, scale, zeroPoint, 1, scale.DType()),
		}
		return
	}, []any{
		[][]float32{{-6, -3, 0}, {-9, 6, 9}},
	}, -1)

	graphtest.RunTestGraphFn(t, "DequantizeLinear-axis", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]int8{{-1, 0, 1}, {-2, 3, 4}})
		scale := Const(g, []float32{3, 30, 300})
		inputs = []*Node{x, scale}
		outputs = []*Node{
			onnxDequantizeLinear(x, scale, nil, 1, scale.DType()),
		}
		return
	}, []any{
		[][]float32{{-3, 0, 300}, {-6, 90, 1200}},
	}, -1)
}

func TestONNXQuantizeLinear(t *testing.T) {
	graphtest.RunTestGraphFn(t, "QuantizeLinear-scalar", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{-3, 0, 3}, {-6, 9, 12}})
		scale := Const(g, float32(3))
		inputs = []*Node{x, scale}
		outputs = []*Node{
			onnxQuantizeLinear(x, scale, nil, 1, dtypes.Int8),
		}
		return
	}, []any{
		[][]int8{{-1, 0, 1}, {-2, 3, 4}},
	}, -1)

	graphtest.RunTestGraphFn(t, "QuantizeLinear-zero-point", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{-6, -3, 0}, {-9, 6, 9}})
		scale := Const(g, float32(3))
		zeroPoint := Const(g, int8(1))
		inputs = []*Node{x, scale}
		outputs = []*Node{
			onnxQuantizeLinear(x, scale, zeroPoint, 1, dtypes.Int8),
		}
		return
	}, []any{
		[][]int8{{-1, 0, 1}, {-2, 3, 4}},
	}, -1)

	graphtest.RunTestGraphFn(t, "QuantizeLinear-axis", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{-3, 0, 300}, {-6, 90, 1200}})
		scale := Const(g, []float32{3, 30, 300})
		inputs = []*Node{x, scale}
		outputs = []*Node{
			onnxQuantizeLinear(x, scale, nil, 1, dtypes.Int8),
		}
		return
	}, []any{
		[][]int8{{-1, 0, 1}, {-2, 3, 4}},
	}, -1)

	graphtest.RunTestGraphFn(t, "QuantizeLinear-uint8", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{0, 127.5, 255}, {63.75, 191.25, 382.5}})
		scale := Const(g, float32(1.5))
		zeroPoint := Const(g, uint8(0))
		inputs = []*Node{x, scale}
		outputs = []*Node{
			onnxQuantizeLinear(x, scale, zeroPoint, 1, dtypes.Uint8),
		}
		return
	}, []any{
		// 63.75/1.5 = 42.5, rounds to 42 (round-half-to-even, 42 is even)
		[][]uint8{{0, 85, 170}, {42, 128, 255}},
	}, -1)

	// Test rounding behavior with .5 values
	// GoMLX Round uses round-half-to-even (banker's rounding)
	graphtest.RunTestGraphFn(t, "QuantizeLinear-rounding-half-values", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{1.0, 3.0, 5.0, 7.0}, {9.0, -1.0, -3.0, -5.0}})
		scale := Const(g, float32(2.0))
		inputs = []*Node{x, scale}
		outputs = []*Node{
			onnxQuantizeLinear(x, scale, nil, 1, dtypes.Int8),
		}
		return
	}, []any{
		[][]int8{{0, 2, 2, 4}, {4, 0, -2, -2}},
	}, -1)

	// Test negative axis support
	graphtest.RunTestGraphFn(t, "QuantizeLinear-negative-axis", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{-3, 0, 300}, {-6, 90, 1200}})
		scale := Const(g, []float32{3, 30, 300})
		inputs = []*Node{x, scale}
		outputs = []*Node{
			onnxQuantizeLinear(x, scale, nil, -1, dtypes.Int8), // -1 should be equivalent to axis=1 for rank-2 tensor
		}
		return
	}, []any{
		[][]int8{{-1, 0, 1}, {-2, 3, 4}},
	}, -1)
}

func TestONNX_DynamicQuantizeLinear(t *testing.T) {
	graphtest.RunTestGraphFn(t, "DequantizeLinear-scalar", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{-3, -0, 3}, {-6, 9, 12}})
		inputs = []*Node{x}
		y, yScale, yZeroPoint := onnxDynamicQuantizeLinear(x)
		outputs = []*Node{y, yScale, yZeroPoint}
		return
	}, []any{
		[][]uint8{{43, 85, 127}, {0, 212, 255}},
		float32(0.07058824),
		uint8(85),
	}, 1e-3)
}

func TestONNX_MatMulInteger(t *testing.T) {
	// Test basic MatMulInteger without zero points
	graphtest.RunTestGraphFn(t, "MatMulInteger-no-zero-points", func(g *Graph) (inputs, outputs []*Node) {
		a := Const(g, [][]int8{{1, 2, 3}, {4, 5, 6}})
		b := Const(g, [][]int8{{1, 2}, {3, 4}, {5, 6}})
		inputs = []*Node{a, b}
		outputs = []*Node{onnxMatMulInteger(a, b, nil, nil)}
		return
	}, []any{
		[][]int32{{22, 28}, {49, 64}},
	}, -1)

	// Test MatMulInteger with scalar zero points
	graphtest.RunTestGraphFn(t, "MatMulInteger-scalar-zero-points", func(g *Graph) (inputs, outputs []*Node) {
		a := Const(g, [][]int8{{1, 2, 3}, {4, 5, 6}})
		b := Const(g, [][]int8{{1, 2}, {3, 4}, {5, 6}})
		aZeroPoint := Const(g, int8(1))
		bZeroPoint := Const(g, int8(1))
		inputs = []*Node{a, b, aZeroPoint, bZeroPoint}
		outputs = []*Node{onnxMatMulInteger(a, b, aZeroPoint, bZeroPoint)}
		return
	}, []any{
		[][]int32{{10, 13}, {28, 40}},
	}, -1)

	// Test MatMulInteger with uint8 inputs
	graphtest.RunTestGraphFn(t, "MatMulInteger-uint8", func(g *Graph) (inputs, outputs []*Node) {
		a := Const(g, [][]uint8{{10, 20}, {30, 40}})
		b := Const(g, [][]uint8{{1, 2}, {3, 4}})
		aZeroPoint := Const(g, uint8(5))
		bZeroPoint := Const(g, uint8(1))
		inputs = []*Node{a, b, aZeroPoint, bZeroPoint}
		outputs = []*Node{onnxMatMulInteger(a, b, aZeroPoint, bZeroPoint)}
		return
	}, []any{
		[][]int32{{30, 50}, {70, 130}},
	}, -1)

	// Test MatMulInteger with only A zero point
	graphtest.RunTestGraphFn(t, "MatMulInteger-a-zero-point-only", func(g *Graph) (inputs, outputs []*Node) {
		a := Const(g, [][]int8{{2, 3}, {4, 5}})
		b := Const(g, [][]int8{{1, 2}, {3, 4}})
		aZeroPoint := Const(g, int8(1))
		inputs = []*Node{a, b, aZeroPoint}
		outputs = []*Node{onnxMatMulInteger(a, b, aZeroPoint, nil)}
		return
	}, []any{
		[][]int32{{7, 10}, {15, 22}},
	}, -1)

	// Test MatMulInteger with only B zero point
	graphtest.RunTestGraphFn(t, "MatMulInteger-b-zero-point-only", func(g *Graph) (inputs, outputs []*Node) {
		a := Const(g, [][]int8{{1, 2}, {3, 4}})
		b := Const(g, [][]int8{{2, 3}, {4, 5}})
		bZeroPoint := Const(g, int8(1))
		inputs = []*Node{a, b}
		outputs = []*Node{onnxMatMulInteger(a, b, nil, bZeroPoint)}
		return
	}, []any{
		[][]int32{{7, 10}, {15, 22}},
	}, -1)

	// Test 3D batch matrix multiplication
	graphtest.RunTestGraphFn(t, "MatMulInteger-batch", func(g *Graph) (inputs, outputs []*Node) {
		a := Const(g, [][][]int8{
			{{1, 2, 3}, {4, 5, 6}},
			{{7, 8, 9}, {10, 11, 12}},
		})
		b := Const(g, [][][]int8{
			{{1, 2}, {3, 4}, {5, 6}},
			{{1, 0}, {0, 1}, {1, 0}},
		})
		inputs = []*Node{a, b}
		outputs = []*Node{onnxMatMulInteger(a, b, nil, nil)}
		return
	}, []any{
		[][][]int32{
			{{22, 28}, {49, 64}},
			{{16, 8}, {22, 11}},
		},
	}, -1)

	// Test MatMulInteger with per-axis (1D) zero point for A
	graphtest.RunTestGraphFn(t, "MatMulInteger-per-axis-a-zero-point", func(g *Graph) (inputs, outputs []*Node) {
		a := Const(g, [][]int8{{10, 20}, {30, 40}, {50, 60}})
		b := Const(g, [][]int8{{1, 2, 3, 4}, {5, 6, 7, 8}})
		aZeroPoint := Const(g, []int8{5, 10, 15})
		inputs = []*Node{a, b, aZeroPoint}
		outputs = []*Node{onnxMatMulInteger(a, b, aZeroPoint, nil)}
		return
	}, []any{
		[][]int32{{80, 100, 120, 140}, {170, 220, 270, 320}, {260, 340, 420, 500}},
	}, -1)

	// Test MatMulInteger with per-axis (1D) zero point for B
	graphtest.RunTestGraphFn(t, "MatMulInteger-per-axis-b-zero-point", func(g *Graph) (inputs, outputs []*Node) {
		a := Const(g, [][]int8{{1, 2, 3}, {4, 5, 6}})
		b := Const(g, [][]int8{{10, 20, 30, 40}, {50, 60, 70, 80}, {90, 100, 110, 120}})
		bZeroPoint := Const(g, []int8{5, 10, 15, 20})
		inputs = []*Node{a, b}
		outputs = []*Node{onnxMatMulInteger(a, b, nil, bZeroPoint)}
		return
	}, []any{
		[][]int32{{350, 380, 410, 440}, {755, 830, 905, 980}},
	}, -1)

	// Test MatMulInteger with both per-axis zero points
	graphtest.RunTestGraphFn(t, "MatMulInteger-per-axis-both-zero-points", func(g *Graph) (inputs, outputs []*Node) {
		a := Const(g, [][]int8{{11, 12, 13}, {21, 22, 23}})
		b := Const(g, [][]int8{{31, 32}, {41, 42}, {51, 52}})
		aZeroPoint := Const(g, []int8{10, 20})
		bZeroPoint := Const(g, []int8{30, 40})
		inputs = []*Node{a, b, aZeroPoint, bZeroPoint}
		outputs = []*Node{onnxMatMulInteger(a, b, aZeroPoint, bZeroPoint)}
		return
	}, []any{
		[][]int32{{86, 32}, {86, 32}},
	}, -1)
}

func TestLayerNormalization(t *testing.T) {
	// Test basic layer normalization with default axis (-1)
	graphtest.RunTestGraphFn(t, "LayerNormalization-basic", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}})
		scale := Const(g, []float32{1.0, 1.0, 1.0})
		bias := Const(g, []float32{0.0, 0.0, 0.0})

		node := &protos.NodeProto{
			OpType: "LayerNormalization",
		}
		inputs = []*Node{x, scale, bias}
		outputs = []*Node{
			convertLayerNormalization(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][]float32{{-1.2247, 0.0, 1.2247}, {-1.2247, 0.0, 1.2247}},
	}, 1e-3)

	// Test with scale and bias
	graphtest.RunTestGraphFn(t, "LayerNormalization-scale-bias", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}})
		scale := Const(g, []float32{2.0, 2.0, 2.0})
		bias := Const(g, []float32{1.0, 1.0, 1.0})

		node := &protos.NodeProto{
			OpType: "LayerNormalization",
		}
		inputs = []*Node{x, scale, bias}
		outputs = []*Node{
			convertLayerNormalization(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][]float32{{-1.4494, 1.0, 3.4494}, {-1.4494, 1.0, 3.4494}},
	}, 1e-3)

	// Test with custom axis
	graphtest.RunTestGraphFn(t, "LayerNormalization-axis0", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{1.0, 4.0}, {2.0, 5.0}, {3.0, 6.0}})
		scale := Const(g, [][]float32{{1.0, 1.0}, {1.0, 1.0}, {1.0, 1.0}})
		bias := Const(g, [][]float32{{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}})

		node := &protos.NodeProto{
			OpType: "LayerNormalization",
			Attribute: []*protos.AttributeProto{
				{Name: "axis", Type: protos.AttributeProto_INT, I: 0},
			},
		}
		inputs = []*Node{x, scale, bias}
		outputs = []*Node{
			convertLayerNormalization(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][]float32{{-1.4638, 0.2928}, {-0.8783, 0.8783}, {-0.2928, 1.4638}},
	}, 1e-3)

	// Test 3D tensor (common in transformers: batch, sequence, features)
	graphtest.RunTestGraphFn(t, "LayerNormalization-3D", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][][]float32{
			{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}},
			{{7.0, 8.0, 9.0}, {10.0, 11.0, 12.0}},
		})
		scale := Const(g, []float32{1.0, 1.0, 1.0})
		bias := Const(g, []float32{0.0, 0.0, 0.0})

		node := &protos.NodeProto{
			OpType: "LayerNormalization",
			Attribute: []*protos.AttributeProto{
				{Name: "axis", Type: protos.AttributeProto_INT, I: -1},
			},
		}
		inputs = []*Node{x, scale, bias}
		outputs = []*Node{
			convertLayerNormalization(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][][]float32{
			{{-1.2247, 0.0, 1.2247}, {-1.2247, 0.0, 1.2247}},
			{{-1.2247, 0.0, 1.2247}, {-1.2247, 0.0, 1.2247}},
		},
	}, 1e-3)
}

func TestReduceL2(t *testing.T) {
	// Test basic ReduceL2 over all elements
	graphtest.RunTestGraphFn(t, "ReduceL2-all", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{3.0, 4.0}})

		node := &protos.NodeProto{
			OpType: "ReduceL2",
			Attribute: []*protos.AttributeProto{
				{Name: "keepdims", Type: protos.AttributeProto_INT, I: 0},
			},
		}
		inputs = []*Node{x}
		outputs = []*Node{
			convertReduceL2(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		float32(5.0),
	}, 1e-5)

	// Test ReduceL2 over last axis with keepdims
	graphtest.RunTestGraphFn(t, "ReduceL2-axis-keepdims", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{3.0, 4.0}, {5.0, 12.0}})

		node := &protos.NodeProto{
			OpType: "ReduceL2",
			Attribute: []*protos.AttributeProto{
				{Name: "axes", Type: protos.AttributeProto_INTS, Ints: []int64{1}},
				{Name: "keepdims", Type: protos.AttributeProto_INT, I: 1},
			},
		}
		inputs = []*Node{x}
		outputs = []*Node{
			convertReduceL2(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][]float32{{5.0}, {13.0}},
	}, 1e-5)

	// Test ReduceL2 without keepdims
	graphtest.RunTestGraphFn(t, "ReduceL2-axis-no-keepdims", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{3.0, 4.0}, {5.0, 12.0}})

		node := &protos.NodeProto{
			OpType: "ReduceL2",
			Attribute: []*protos.AttributeProto{
				{Name: "axes", Type: protos.AttributeProto_INTS, Ints: []int64{1}},
				{Name: "keepdims", Type: protos.AttributeProto_INT, I: 0},
			},
		}
		inputs = []*Node{x}
		outputs = []*Node{
			convertReduceL2(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[]float32{5.0, 13.0},
	}, 1e-5)

	// Test ReduceL2 noop_with_empty_axes
	graphtest.RunTestGraphFn(t, "ReduceL2-noop", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{3.0, 4.0}, {5.0, 12.0}})

		node := &protos.NodeProto{
			OpType: "ReduceL2",
			Attribute: []*protos.AttributeProto{
				{Name: "noop_with_empty_axes", Type: protos.AttributeProto_INT, I: 1},
			},
		}
		inputs = []*Node{x}
		outputs = []*Node{
			convertReduceL2(&onnxgomlx.OpContext{Node: node, Inputs: inputs}),
		}
		return
	}, []any{
		[][]float32{{3.0, 4.0}, {5.0, 12.0}},
	}, 1e-5)
}

func TestSplit(t *testing.T) {
	// Test equal splits
	graphtest.RunTestGraphFn(t, "Split-equal", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{1.0, 2.0, 3.0, 4.0}, {5.0, 6.0, 7.0, 8.0}})

		node := &protos.NodeProto{
			OpType: "Split",
			Output: []string{"out1", "out2"},
			Attribute: []*protos.AttributeProto{
				{Name: "axis", Type: protos.AttributeProto_INT, I: 1},
			},
		}

		convertedOutputs := make(map[string]*Node)
		inputs = []*Node{x}
		convertSplit(&onnxgomlx.OpContext{ConvertedOutputs: convertedOutputs, Node: node, Inputs: inputs})

		outputs = []*Node{
			convertedOutputs["out1"],
			convertedOutputs["out2"],
		}
		return
	}, []any{
		[][]float32{{1.0, 2.0}, {5.0, 6.0}},
		[][]float32{{3.0, 4.0}, {7.0, 8.0}},
	}, -1)

	// Test Split on different axis (axis=1)
	graphtest.RunTestGraphFn(t, "Split-axis1", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0}})

		node := &protos.NodeProto{
			OpType: "Split",
			Output: []string{"out1", "out2", "out3"},
			Attribute: []*protos.AttributeProto{
				{Name: "axis", Type: protos.AttributeProto_INT, I: 1},
			},
		}

		convertedOutputs := make(map[string]*Node)
		inputs = []*Node{x}
		convertSplit(&onnxgomlx.OpContext{ConvertedOutputs: convertedOutputs, Node: node, Inputs: inputs})

		outputs = []*Node{
			convertedOutputs["out1"],
			convertedOutputs["out2"],
			convertedOutputs["out3"],
		}
		return
	}, []any{
		[][]float32{{1.0, 2.0}, {7.0, 8.0}},
		[][]float32{{3.0, 4.0}, {9.0, 10.0}},
		[][]float32{{5.0, 6.0}, {11.0, 12.0}},
	}, -1)

	// Test 3-way equal split on axis 0
	graphtest.RunTestGraphFn(t, "Split-3way", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{
			{1.0, 2.0},
			{3.0, 4.0},
			{5.0, 6.0},
			{7.0, 8.0},
			{9.0, 10.0},
			{11.0, 12.0},
		})

		node := &protos.NodeProto{
			OpType: "Split",
			Output: []string{"out1", "out2", "out3"},
			Attribute: []*protos.AttributeProto{
				{Name: "axis", Type: protos.AttributeProto_INT, I: 0},
			},
		}

		convertedOutputs := make(map[string]*Node)
		inputs = []*Node{x}
		convertSplit(&onnxgomlx.OpContext{ConvertedOutputs: convertedOutputs, Node: node, Inputs: inputs})

		outputs = []*Node{
			convertedOutputs["out1"],
			convertedOutputs["out2"],
			convertedOutputs["out3"],
		}
		return
	}, []any{
		[][]float32{{1.0, 2.0}, {3.0, 4.0}},
		[][]float32{{5.0, 6.0}, {7.0, 8.0}},
		[][]float32{{9.0, 10.0}, {11.0, 12.0}},
	}, -1)
}

func TestIf(t *testing.T) {
	// Test basic If with scalar condition - true case
	graphtest.RunTestGraphFn(t, "If-true-branch", func(g *Graph) (inputs, outputs []*Node) {
		cond := Const(g, true)

		thenGraph := &protos.GraphProto{
			Output: []*protos.ValueInfoProto{{Name: "result"}},
			Node: []*protos.NodeProto{
				{
					OpType: "Constant",
					Output: []string{"result"},
					Attribute: []*protos.AttributeProto{
						{
							Name: "value",
							Type: protos.AttributeProto_TENSOR,
							T: &protos.TensorProto{
								Dims:      []int64{2, 2},
								DataType:  int32(protos.TensorProto_FLOAT),
								FloatData: []float32{1.0, 2.0, 3.0, 4.0},
							},
						},
					},
				},
			},
		}

		elseGraph := &protos.GraphProto{
			Output: []*protos.ValueInfoProto{{Name: "result"}},
			Node: []*protos.NodeProto{
				{
					OpType: "Constant",
					Output: []string{"result"},
					Attribute: []*protos.AttributeProto{
						{
							Name: "value",
							Type: protos.AttributeProto_TENSOR,
							T: &protos.TensorProto{
								Dims:      []int64{2, 2},
								DataType:  int32(protos.TensorProto_FLOAT),
								FloatData: []float32{10.0, 20.0, 30.0, 40.0},
							},
						},
					},
				},
			},
		}

		node := &protos.NodeProto{
			OpType: "If",
			Input:  []string{"cond"},
			Output: []string{"output"},
			Attribute: []*protos.AttributeProto{
				{Name: "then_branch", Type: protos.AttributeProto_GRAPH, G: thenGraph},
				{Name: "else_branch", Type: protos.AttributeProto_GRAPH, G: elseGraph},
			},
		}

		m := &onnxgomlx.Model{
			VariableNameToValue: make(map[string]*protos.TensorProto),
			NodeOutputToNode:    make(map[string]*protos.NodeProto),
		}

		convertedOutputs := make(map[string]*Node)
		inputs = []*Node{cond}
		result := convertIf(&onnxgomlx.OpContext{Model: m, ConvertedOutputs: convertedOutputs, Node: node, Inputs: inputs})
		outputs = []*Node{result}
		return
	}, []any{
		[][]float32{{1.0, 2.0}, {3.0, 4.0}},
	}, -1)

	// Test basic If with scalar condition - false case
	graphtest.RunTestGraphFn(t, "If-false-branch", func(g *Graph) (inputs, outputs []*Node) {
		cond := Const(g, false)

		thenGraph := &protos.GraphProto{
			Output: []*protos.ValueInfoProto{{Name: "result"}},
			Node: []*protos.NodeProto{
				{
					OpType: "Constant",
					Output: []string{"result"},
					Attribute: []*protos.AttributeProto{
						{
							Name: "value",
							Type: protos.AttributeProto_TENSOR,
							T: &protos.TensorProto{
								Dims:      []int64{2, 2},
								DataType:  int32(protos.TensorProto_FLOAT),
								FloatData: []float32{1.0, 2.0, 3.0, 4.0},
							},
						},
					},
				},
			},
		}

		elseGraph := &protos.GraphProto{
			Output: []*protos.ValueInfoProto{{Name: "result"}},
			Node: []*protos.NodeProto{
				{
					OpType: "Constant",
					Output: []string{"result"},
					Attribute: []*protos.AttributeProto{
						{
							Name: "value",
							Type: protos.AttributeProto_TENSOR,
							T: &protos.TensorProto{
								Dims:      []int64{2, 2},
								DataType:  int32(protos.TensorProto_FLOAT),
								FloatData: []float32{10.0, 20.0, 30.0, 40.0},
							},
						},
					},
				},
			},
		}

		node := &protos.NodeProto{
			OpType: "If",
			Input:  []string{"cond"},
			Output: []string{"output"},
			Attribute: []*protos.AttributeProto{
				{Name: "then_branch", Type: protos.AttributeProto_GRAPH, G: thenGraph},
				{Name: "else_branch", Type: protos.AttributeProto_GRAPH, G: elseGraph},
			},
		}

		m := &onnxgomlx.Model{
			VariableNameToValue: make(map[string]*protos.TensorProto),
			NodeOutputToNode:    make(map[string]*protos.NodeProto),
		}

		convertedOutputs := make(map[string]*Node)
		inputs = []*Node{cond}
		result := convertIf(&onnxgomlx.OpContext{Model: m, ConvertedOutputs: convertedOutputs, Node: node, Inputs: inputs})
		outputs = []*Node{result}
		return
	}, []any{
		[][]float32{{10.0, 20.0}, {30.0, 40.0}},
	}, -1)

	// Test If with multiple outputs
	graphtest.RunTestGraphFn(t, "If-multiple-outputs", func(g *Graph) (inputs, outputs []*Node) {
		cond := Const(g, true)

		thenGraph := &protos.GraphProto{
			Output: []*protos.ValueInfoProto{{Name: "result1"}, {Name: "result2"}},
			Node: []*protos.NodeProto{
				{
					OpType: "Constant",
					Output: []string{"result1"},
					Attribute: []*protos.AttributeProto{
						{
							Name: "value",
							Type: protos.AttributeProto_TENSOR,
							T: &protos.TensorProto{
								Dims:      []int64{2},
								DataType:  int32(protos.TensorProto_FLOAT),
								FloatData: []float32{1.0, 2.0},
							},
						},
					},
				},
				{
					OpType: "Constant",
					Output: []string{"result2"},
					Attribute: []*protos.AttributeProto{
						{
							Name: "value",
							Type: protos.AttributeProto_TENSOR,
							T: &protos.TensorProto{
								Dims:      []int64{2},
								DataType:  int32(protos.TensorProto_FLOAT),
								FloatData: []float32{3.0, 4.0},
							},
						},
					},
				},
			},
		}

		elseGraph := &protos.GraphProto{
			Output: []*protos.ValueInfoProto{{Name: "result1"}, {Name: "result2"}},
			Node: []*protos.NodeProto{
				{
					OpType: "Constant",
					Output: []string{"result1"},
					Attribute: []*protos.AttributeProto{
						{
							Name: "value",
							Type: protos.AttributeProto_TENSOR,
							T: &protos.TensorProto{
								Dims:      []int64{2},
								DataType:  int32(protos.TensorProto_FLOAT),
								FloatData: []float32{10.0, 20.0},
							},
						},
					},
				},
				{
					OpType: "Constant",
					Output: []string{"result2"},
					Attribute: []*protos.AttributeProto{
						{
							Name: "value",
							Type: protos.AttributeProto_TENSOR,
							T: &protos.TensorProto{
								Dims:      []int64{2},
								DataType:  int32(protos.TensorProto_FLOAT),
								FloatData: []float32{30.0, 40.0},
							},
						},
					},
				},
			},
		}

		node := &protos.NodeProto{
			OpType: "If",
			Input:  []string{"cond"},
			Output: []string{"output1", "output2"},
			Attribute: []*protos.AttributeProto{
				{Name: "then_branch", Type: protos.AttributeProto_GRAPH, G: thenGraph},
				{Name: "else_branch", Type: protos.AttributeProto_GRAPH, G: elseGraph},
			},
		}

		m := &onnxgomlx.Model{
			VariableNameToValue: make(map[string]*protos.TensorProto),
			NodeOutputToNode:    make(map[string]*protos.NodeProto),
		}

		convertedOutputs := make(map[string]*Node)
		inputs = []*Node{cond}
		convertIf(&onnxgomlx.OpContext{Model: m, ConvertedOutputs: convertedOutputs, Node: node, Inputs: inputs})

		outputs = []*Node{
			convertedOutputs["output1"],
			convertedOutputs["output2"],
		}
		return
	}, []any{
		[]float32{1.0, 2.0},
		[]float32{3.0, 4.0},
	}, -1)

	// Test If with sub-graph that references parent outputs
	graphtest.RunTestGraphFn(t, "If-subgraph-parent-reference", func(g *Graph) (inputs, outputs []*Node) {
		cond := Const(g, true)
		parentValue := Const(g, []float32{100.0, 200.0})

		thenGraph := &protos.GraphProto{
			Output: []*protos.ValueInfoProto{{Name: "result"}},
			Node: []*protos.NodeProto{
				{
					OpType: "Add",
					Input:  []string{"parent_val", "const_val"},
					Output: []string{"result"},
				},
				{
					OpType: "Constant",
					Output: []string{"const_val"},
					Attribute: []*protos.AttributeProto{
						{
							Name: "value",
							Type: protos.AttributeProto_TENSOR,
							T: &protos.TensorProto{
								Dims:      []int64{2},
								DataType:  int32(protos.TensorProto_FLOAT),
								FloatData: []float32{1.0, 2.0},
							},
						},
					},
				},
			},
		}

		elseGraph := &protos.GraphProto{
			Output: []*protos.ValueInfoProto{{Name: "result"}},
			Node: []*protos.NodeProto{
				{
					OpType: "Sub",
					Input:  []string{"parent_val", "const_val"},
					Output: []string{"result"},
				},
				{
					OpType: "Constant",
					Output: []string{"const_val"},
					Attribute: []*protos.AttributeProto{
						{
							Name: "value",
							Type: protos.AttributeProto_TENSOR,
							T: &protos.TensorProto{
								Dims:      []int64{2},
								DataType:  int32(protos.TensorProto_FLOAT),
								FloatData: []float32{10.0, 20.0},
							},
						},
					},
				},
			},
		}

		node := &protos.NodeProto{
			OpType: "If",
			Input:  []string{"cond"},
			Output: []string{"output"},
			Attribute: []*protos.AttributeProto{
				{Name: "then_branch", Type: protos.AttributeProto_GRAPH, G: thenGraph},
				{Name: "else_branch", Type: protos.AttributeProto_GRAPH, G: elseGraph},
			},
		}

		m := &onnxgomlx.Model{
			VariableNameToValue: make(map[string]*protos.TensorProto),
			NodeOutputToNode:    make(map[string]*protos.NodeProto),
		}

		convertedOutputs := make(map[string]*Node)
		convertedOutputs["parent_val"] = parentValue
		inputs = []*Node{cond}
		result := convertIf(&onnxgomlx.OpContext{Model: m, ConvertedOutputs: convertedOutputs, Node: node, Inputs: inputs})
		outputs = []*Node{result}
		return
	}, []any{
		[]float32{101.0, 202.0},
	}, -1)
}

func TestTopK(t *testing.T) {
	graphtest.RunTestGraphFn(t, "TopK-largest", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{3, 1, 4, 1, 5, 9, 2, 6})
		values, indices := TopK(x, 3, 0)
		inputs = []*Node{x}
		outputs = []*Node{values, ConvertDType(indices, dtypes.Int32)}
		return
	}, []any{
		[]float32{9, 6, 5},
		[]int32{5, 7, 4},
	}, -1)

	graphtest.RunTestGraphFn(t, "TopK-2D", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{
			{3, 1, 4},
			{1, 5, 9},
		})
		values, indices := TopK(x, 2, 1)
		inputs = []*Node{x}
		outputs = []*Node{values, ConvertDType(indices, dtypes.Int32)}
		return
	}, []any{
		[][]float32{{4, 3}, {9, 5}},
		[][]int32{{2, 0}, {2, 1}},
	}, -1)

	graphtest.RunTestGraphFn(t, "BottomK", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{3, 1, 4, 1, 5, 9, 2, 6})
		values, indices := BottomK(x, 3, 0)
		inputs = []*Node{x}
		outputs = []*Node{values, ConvertDType(indices, dtypes.Int32)}
		return
	}, []any{
		[]float32{1, 1, 2},
		[]int32{1, 3, 6},
	}, -1)
}

func TestArgMax(t *testing.T) {
	graphtest.RunTestGraphFn(t, "ArgMax-axis0", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{
			{1, 2, 3},
			{4, 5, 6},
			{7, 8, 9},
		})
		_, indices := TopK(x, 1, 0)
		inputs = []*Node{x}
		outputs = []*Node{ConvertDType(indices, dtypes.Int32)}
		return
	}, []any{
		[][]int32{{2, 2, 2}},
	}, -1)

	graphtest.RunTestGraphFn(t, "ArgMax-axis1", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{
			{3, 1, 4},
			{1, 5, 9},
			{2, 6, 5},
		})
		_, indices := TopK(x, 1, 1)
		inputs = []*Node{x}
		outputs = []*Node{ConvertDType(indices, dtypes.Int32)}
		return
	}, []any{
		[][]int32{{2}, {2}, {1}},
	}, -1)

	graphtest.RunTestGraphFn(t, "ArgMax-no-keepdims", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{
			{3, 1, 4},
			{1, 5, 9},
		})
		_, indices := TopK(x, 1, 1)
		squeezed := Squeeze(indices, 1)
		inputs = []*Node{x}
		outputs = []*Node{ConvertDType(squeezed, dtypes.Int32)}
		return
	}, []any{
		[]int32{2, 2},
	}, -1)
}

func TestArgMin(t *testing.T) {
	graphtest.RunTestGraphFn(t, "ArgMin-axis1", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{
			{3, 1, 4},
			{1, 5, 9},
			{2, 6, 5},
		})
		_, indices := BottomK(x, 1, 1)
		inputs = []*Node{x}
		outputs = []*Node{ConvertDType(indices, dtypes.Int32)}
		return
	}, []any{
		[][]int32{{1}, {0}, {0}},
	}, -1)
}

func TestComputeNonZero(t *testing.T) {
	t.Run("1D", func(t *testing.T) {
		input := tensors.FromValue([]float32{0, 1, 0, 2, 3})
		result := computeNonZero(input)
		expected := [][]int64{{1, 3, 4}}
		assert.Equal(t, expected, result.Value())
	})

	t.Run("2D", func(t *testing.T) {
		input := tensors.FromValue([][]float32{
			{1, 0},
			{0, 1},
		})
		result := computeNonZero(input)
		expected := [][]int64{
			{0, 1},
			{0, 1},
		}
		assert.Equal(t, expected, result.Value())
	})

	t.Run("AllZeros", func(t *testing.T) {
		input := tensors.FromValue([]float32{0, 0, 0})
		result := computeNonZero(input)
		assert.Equal(t, []int{1, 0}, result.Shape().Dimensions)
	})

	t.Run("Bool", func(t *testing.T) {
		input := tensors.FromValue([]bool{false, true, true, false})
		result := computeNonZero(input)
		expected := [][]int64{{1, 2}}
		assert.Equal(t, expected, result.Value())
	})

	t.Run("Int", func(t *testing.T) {
		input := tensors.FromValue([]int32{0, -1, 2, 0, 3})
		result := computeNonZero(input)
		expected := [][]int64{{1, 2, 4}}
		assert.Equal(t, expected, result.Value())
	})
}

func TestReduceOperations(t *testing.T) {
	graphtest.RunTestGraphFn(t, "ReduceMax-axis0", func(g *Graph) (inputs, outputs []*Node) {
		operand := Const(g, [][]float32{
			{1, 2, 3},
			{4, 5, 6},
		})
		inputs = []*Node{operand}
		outputs = []*Node{ReduceMax(operand, 0)}
		return
	}, []any{
		[]float32{4, 5, 6},
	}, -1)

	graphtest.RunTestGraphFn(t, "ReduceMax-axis1", func(g *Graph) (inputs, outputs []*Node) {
		operand := Const(g, [][]float32{
			{1, 2, 3},
			{4, 5, 6},
		})
		inputs = []*Node{operand}
		outputs = []*Node{ReduceMax(operand, 1)}
		return
	}, []any{
		[]float32{3, 6},
	}, -1)

	graphtest.RunTestGraphFn(t, "ReduceMax-keepdims", func(g *Graph) (inputs, outputs []*Node) {
		operand := Const(g, [][]float32{
			{1, 2, 3},
			{4, 5, 6},
		})
		inputs = []*Node{operand}
		outputs = []*Node{ReduceAndKeep(operand, ReduceMax, 0)}
		return
	}, []any{
		[][]float32{{4, 5, 6}},
	}, -1)

	graphtest.RunTestGraphFn(t, "ReduceMin-axis0", func(g *Graph) (inputs, outputs []*Node) {
		operand := Const(g, [][]float32{
			{1, 2, 3},
			{4, 5, 6},
		})
		inputs = []*Node{operand}
		outputs = []*Node{ReduceMin(operand, 0)}
		return
	}, []any{
		[]float32{1, 2, 3},
	}, -1)

	graphtest.RunTestGraphFn(t, "ReduceSum-axis0", func(g *Graph) (inputs, outputs []*Node) {
		operand := Const(g, [][]float32{
			{1, 2, 3},
			{4, 5, 6},
		})
		inputs = []*Node{operand}
		outputs = []*Node{ReduceSum(operand, 0)}
		return
	}, []any{
		[]float32{5, 7, 9},
	}, -1)

	graphtest.RunTestGraphFn(t, "ReduceSum-all", func(g *Graph) (inputs, outputs []*Node) {
		operand := Const(g, [][]float32{
			{1, 2, 3},
			{4, 5, 6},
		})
		inputs = []*Node{operand}
		outputs = []*Node{ReduceAllSum(operand)}
		return
	}, []any{
		float32(21),
	}, -1)

	graphtest.RunTestGraphFn(t, "ReduceProd-axis0", func(g *Graph) (inputs, outputs []*Node) {
		operand := Const(g, [][]float32{
			{1, 2, 3},
			{4, 5, 6},
		})
		inputs = []*Node{operand}
		outputs = []*Node{ReduceMultiply(operand, 0)}
		return
	}, []any{
		[]float32{4, 10, 18},
	}, -1)
}

////////////////////////////////////////////////////////////////////
//
// Tests for dtype promotion
//
////////////////////////////////////////////////////////////////////

// createTestModelWithDTypePromoConfig creates a minimal Model for testing with the specified dtype promotion config.
func createTestModelWithDTypePromoConfig(allowPromotion, prioritizeFloat16 bool) *onnxgomlx.Model {
	m := &onnxgomlx.Model{}
	if allowPromotion {
		m.AllowDTypePromotion()
	}
	if prioritizeFloat16 {
		m.PrioritizeFloat16()
	}
	return m
}

func TestPromoteToCommonDTypeStrictMode(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	g := NewGraph(backend, "StrictModePanic")

	lhs := Const(g, []float32{1.0, 2.0, 3.0})
	lhs = ConvertDType(lhs, dtypes.Float16)
	rhs := Const(g, []float32{4.0, 5.0, 6.0})

	m := createTestModelWithDTypePromoConfig(false, false)
	require.Panics(t, func() {
		_, _ = m.CheckOrPromoteDTypes(lhs, rhs)
	}, "expected panic when AllowPromotion=false and dtypes mismatch")
}

func TestPromoteToCommonDTypeSameDType(t *testing.T) {
	graphtest.RunTestGraphFn(t, "PromoteDType-SameDType", func(g *Graph) (inputs, outputs []*Node) {
		lhs := Const(g, []float32{1.0, 2.0, 3.0})
		rhs := Const(g, []float32{4.0, 5.0, 6.0})
		inputs = []*Node{lhs, rhs}

		m := createTestModelWithDTypePromoConfig(false, false)
		result := ConvertBinaryOp(m, Add, lhs, rhs)
		outputs = []*Node{result}
		return
	}, []any{
		[]float32{5.0, 7.0, 9.0},
	}, -1)
}

func TestPromoteToCommonDTypeWithPromotion(t *testing.T) {
	graphtest.RunTestGraphFn(t, "PromoteDType-Float16-Float32-PrioritizeFP16", func(g *Graph) (inputs, outputs []*Node) {
		lhs := Const(g, []float32{1.0, 2.0, 3.0})
		lhs = ConvertDType(lhs, dtypes.Float16)
		rhs := Const(g, []float32{4.0, 5.0, 6.0})
		inputs = []*Node{lhs, rhs}

		m := createTestModelWithDTypePromoConfig(true, true)
		result := ConvertBinaryOp(m, Add, lhs, rhs)
		outputs = []*Node{
			ConvertDType(result, dtypes.Float32),
			Const(g, int64(result.DType())),
		}
		return
	}, []any{
		[]float32{5.0, 7.0, 9.0},
		int64(dtypes.Float16),
	}, 1e-2)

	graphtest.RunTestGraphFn(t, "PromoteDType-Float16-Float32-StandardPromotion", func(g *Graph) (inputs, outputs []*Node) {
		lhs := Const(g, []float32{1.0, 2.0, 3.0})
		lhs = ConvertDType(lhs, dtypes.Float16)
		rhs := Const(g, []float32{4.0, 5.0, 6.0})
		inputs = []*Node{lhs, rhs}

		m := createTestModelWithDTypePromoConfig(true, false)
		result := ConvertBinaryOp(m, Add, lhs, rhs)
		outputs = []*Node{
			result,
			Const(g, int64(result.DType())),
		}
		return
	}, []any{
		[]float32{5.0, 7.0, 9.0},
		int64(dtypes.Float32),
	}, -1)

	graphtest.RunTestGraphFn(t, "PromoteDType-Float32-Float64", func(g *Graph) (inputs, outputs []*Node) {
		lhs := Const(g, []float32{1.0, 2.0, 3.0})
		rhs := Const(g, []float64{4.0, 5.0, 6.0})
		inputs = []*Node{lhs, rhs}

		m := createTestModelWithDTypePromoConfig(true, false)
		result := ConvertBinaryOp(m, Add, lhs, rhs)
		outputs = []*Node{
			result,
			Const(g, int64(result.DType())),
		}
		return
	}, []any{
		[]float64{5.0, 7.0, 9.0},
		int64(dtypes.Float64),
	}, -1)

	graphtest.RunTestGraphFn(t, "PromoteDType-Int32-Float32", func(g *Graph) (inputs, outputs []*Node) {
		lhs := Const(g, []int32{1, 2, 3})
		rhs := Const(g, []float32{4.5, 5.5, 6.5})
		inputs = []*Node{lhs, rhs}

		m := createTestModelWithDTypePromoConfig(true, false)
		result := ConvertBinaryOp(m, Add, lhs, rhs)
		outputs = []*Node{
			result,
			Const(g, int64(result.DType())),
		}
		return
	}, []any{
		[]float32{5.5, 7.5, 9.5},
		int64(dtypes.Float32),
	}, -1)

	graphtest.RunTestGraphFn(t, "PromoteDType-Int32-Int64", func(g *Graph) (inputs, outputs []*Node) {
		lhs := Const(g, []int32{1, 2, 3})
		rhs := Const(g, []int64{4, 5, 6})
		inputs = []*Node{lhs, rhs}

		m := createTestModelWithDTypePromoConfig(true, false)
		result := ConvertBinaryOp(m, Add, lhs, rhs)
		outputs = []*Node{
			result,
			Const(g, int64(result.DType())),
		}
		return
	}, []any{
		[]int64{5, 7, 9},
		int64(dtypes.Int64),
	}, -1)
}

func TestConvertMatMulMixedDTypes(t *testing.T) {
	graphtest.RunTestGraphFn(t, "MatMul-Mixed-Float16-Float32-PrioritizeFP16", func(g *Graph) (inputs, outputs []*Node) {
		lhs := Const(g, [][]float32{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}})
		lhs = ConvertDType(lhs, dtypes.Float16)
		rhs := Const(g, [][]float32{{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}})
		inputs = []*Node{lhs, rhs}

		m := createTestModelWithDTypePromoConfig(true, true)
		result := ConvertMatMul(m, lhs, rhs)
		outputs = []*Node{
			ConvertDType(result, dtypes.Float32),
			Const(g, int64(result.DType())),
		}
		return
	}, []any{
		[][]float32{{22.0, 28.0}, {49.0, 64.0}},
		int64(dtypes.Float16),
	}, 1e-1)

	graphtest.RunTestGraphFn(t, "MatMul-Mixed-Float16-Float32-StandardPromotion", func(g *Graph) (inputs, outputs []*Node) {
		lhs := Const(g, [][]float32{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}})
		lhs = ConvertDType(lhs, dtypes.Float16)
		rhs := Const(g, [][]float32{{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}})
		inputs = []*Node{lhs, rhs}

		m := createTestModelWithDTypePromoConfig(true, false)
		result := ConvertMatMul(m, lhs, rhs)
		outputs = []*Node{
			result,
			Const(g, int64(result.DType())),
		}
		return
	}, []any{
		[][]float32{{22.0, 28.0}, {49.0, 64.0}},
		int64(dtypes.Float32),
	}, -1)
}

func TestOnnxWhereMixedDTypes(t *testing.T) {
	graphtest.RunTestGraphFn(t, "Where-Mixed-DTypes", func(g *Graph) (inputs, outputs []*Node) {
		cond := Const(g, []bool{true, false, true})
		onTrue := Const(g, []int32{1, 2, 3})
		onFalse := Const(g, []float32{10.0, 20.0, 30.0})
		inputs = []*Node{cond, onTrue, onFalse}

		m := createTestModelWithDTypePromoConfig(true, false)
		outputs = []*Node{
			onnxWhere(m, []*Node{cond, onTrue, onFalse}),
		}
		return
	}, []any{
		[]float32{1.0, 20.0, 3.0},
	}, -1)
}

func TestConvertResize(t *testing.T) {
	runResize := func(t *testing.T, name string, buildFn func(g *Graph) (x *Node, node *protos.NodeProto, convertedOutputs map[string]*Node), want any) {
		t.Helper()
		graphtest.RunTestGraphFn(t, name, func(g *Graph) (inputs, outputs []*Node) {
			x, node, convertedOutputs := buildFn(g)
			m := &onnxgomlx.Model{
				VariableNameToValue: make(map[string]*protos.TensorProto),
				NodeOutputToNode:    make(map[string]*protos.NodeProto),
			}
			inputs = []*Node{x}
			outputs = []*Node{convertResize(&onnxgomlx.OpContext{
				Model:            m,
				ConvertedOutputs: convertedOutputs,
				Node:             node,
				Inputs:           []*Node{x},
			})}
			return
		}, []any{want}, -1)
	}

	runResize(t, "Resize-nearest-sizes", func(g *Graph) (*Node, *protos.NodeProto, map[string]*Node) {
		x := Const(g, [][][][]float32{{{{1, 2}, {3, 4}}}})
		convertedOutputs := map[string]*Node{
			"sizes": Const(g, []int64{1, 1, 4, 4}),
		}
		node := &protos.NodeProto{
			OpType: "Resize",
			Input:  []string{"X", "", "", "sizes"},
			Output: []string{"Y"},
			Attribute: []*protos.AttributeProto{
				{Name: "mode", Type: protos.AttributeProto_STRING, S: []byte("nearest")},
				{Name: "coordinate_transformation_mode", Type: protos.AttributeProto_STRING, S: []byte("asymmetric")},
			},
		}
		return x, node, convertedOutputs
	}, [][][][]float32{{{{1, 1, 2, 2}, {1, 1, 2, 2}, {3, 3, 4, 4}, {3, 3, 4, 4}}}})

	runResize(t, "Resize-linear-scales", func(g *Graph) (*Node, *protos.NodeProto, map[string]*Node) {
		x := Const(g, [][][][]float32{{{{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}}}})
		convertedOutputs := map[string]*Node{
			"scales": Const(g, []float32{1.0, 1.0, 0.5, 0.5}),
		}
		node := &protos.NodeProto{
			OpType: "Resize",
			Input:  []string{"X", "", "scales"},
			Output: []string{"Y"},
			Attribute: []*protos.AttributeProto{
				{Name: "mode", Type: protos.AttributeProto_STRING, S: []byte("linear")},
			},
		}
		return x, node, convertedOutputs
	}, [][][][]float32{{{{3.5, 5.5}, {11.5, 13.5}}}})

	runResize(t, "Resize-noop", func(g *Graph) (*Node, *protos.NodeProto, map[string]*Node) {
		x := Const(g, [][][][]float32{{{{1, 2}, {3, 4}}}})
		convertedOutputs := map[string]*Node{
			"sizes": Const(g, []int64{1, 1, 2, 2}),
		}
		node := &protos.NodeProto{
			OpType: "Resize",
			Input:  []string{"X", "", "", "sizes"},
			Output: []string{"Y"},
		}
		return x, node, convertedOutputs
	}, [][][][]float32{{{{1, 2}, {3, 4}}}})
}

func TestMod(t *testing.T) {
	graphtest.RunTestGraphFn(t, "Mod(fmod=1, int)", func(g *Graph) (inputs, outputs []*Node) {
		lhs := Const(g, []int32{7, -7, 7, -7})
		rhs := Const(g, []int32{3, 3, -3, -3})
		node := &protos.NodeProto{
			OpType: "Mod",
			Attribute: []*protos.AttributeProto{
				{Name: "fmod", Type: protos.AttributeProto_INT, I: 1},
			},
		}
		m := createTestModelWithDTypePromoConfig(false, false)
		inputs = []*Node{lhs, rhs}
		outputs = []*Node{convertMod(&onnxgomlx.OpContext{Model: m, Node: node, Inputs: inputs})}
		return
	}, []any{
		[]int32{1, -1, 1, -1},
	}, -1)

	graphtest.RunTestGraphFn(t, "Mod(fmod=1, float)", func(g *Graph) (inputs, outputs []*Node) {
		lhs := Const(g, []float32{7, -7, 7, -7})
		rhs := Const(g, []float32{3, 3, -3, -3})
		node := &protos.NodeProto{
			OpType: "Mod",
			Attribute: []*protos.AttributeProto{
				{Name: "fmod", Type: protos.AttributeProto_INT, I: 1},
			},
		}
		m := createTestModelWithDTypePromoConfig(false, false)
		inputs = []*Node{lhs, rhs}
		outputs = []*Node{convertMod(&onnxgomlx.OpContext{Model: m, Node: node, Inputs: inputs})}
		return
	}, []any{
		[]float32{1, -1, 1, -1},
	}, -1)

	graphtest.RunTestGraphFn(t, "Mod(fmod=0, int)", func(g *Graph) (inputs, outputs []*Node) {
		lhs := Const(g, []int32{7, -7, 7, -7})
		rhs := Const(g, []int32{3, 3, -3, -3})
		node := &protos.NodeProto{OpType: "Mod"}
		m := createTestModelWithDTypePromoConfig(false, false)
		inputs = []*Node{lhs, rhs}
		outputs = []*Node{convertMod(&onnxgomlx.OpContext{Model: m, Node: node, Inputs: inputs})}
		return
	}, []any{
		[]int32{1, 2, -2, -1},
	}, -1)

	graphtest.RunTestGraphFn(t, "Mod(fmod=0, float)", func(g *Graph) (inputs, outputs []*Node) {
		lhs := Const(g, []float32{7, -7, 7, -7})
		rhs := Const(g, []float32{3, 3, -3, -3})
		node := &protos.NodeProto{OpType: "Mod"}
		m := createTestModelWithDTypePromoConfig(false, false)
		inputs = []*Node{lhs, rhs}
		outputs = []*Node{convertMod(&onnxgomlx.OpContext{Model: m, Node: node, Inputs: inputs})}
		return
	}, []any{
		[]float32{1, 2, -2, -1},
	}, -1)

	graphtest.RunTestGraphFn(t, "Mod(broadcast)", func(g *Graph) (inputs, outputs []*Node) {
		lhs := Const(g, []int32{10, 11, 12})
		rhs := Const(g, int32(3))
		node := &protos.NodeProto{
			OpType: "Mod",
			Attribute: []*protos.AttributeProto{
				{Name: "fmod", Type: protos.AttributeProto_INT, I: 1},
			},
		}
		m := createTestModelWithDTypePromoConfig(false, false)
		inputs = []*Node{lhs, rhs}
		outputs = []*Node{convertMod(&onnxgomlx.OpContext{Model: m, Node: node, Inputs: inputs})}
		return
	}, []any{
		[]int32{1, 2, 0},
	}, -1)
}

func TestConvertSize(t *testing.T) {
	graphtest.RunTestGraphFn(t, "Size(scalar)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, float32(42))
		inputs = []*Node{x}
		outputs = []*Node{convertSize(&onnxgomlx.OpContext{Inputs: inputs})}
		return
	}, []any{
		int64(1),
	}, -1)

	graphtest.RunTestGraphFn(t, "Size(1D)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{1, 2, 3, 4, 5})
		inputs = []*Node{x}
		outputs = []*Node{convertSize(&onnxgomlx.OpContext{Inputs: inputs})}
		return
	}, []any{
		int64(5),
	}, -1)

	graphtest.RunTestGraphFn(t, "Size(2D)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{1, 2, 3}, {4, 5, 6}})
		inputs = []*Node{x}
		outputs = []*Node{convertSize(&onnxgomlx.OpContext{Inputs: inputs})}
		return
	}, []any{
		int64(6),
	}, -1)
}

func TestConvertPadReflect(t *testing.T) {
	graphtest.RunTestGraphFn(t, "PadReflect(1D, left=2)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{1, 2, 3, 4})
		inputs = []*Node{x}
		outputs = []*Node{convertPadReflect(x, []int{2, 0}, 1)}
		return
	}, []any{
		[]float32{3, 2, 1, 2, 3, 4},
	}, -1)

	graphtest.RunTestGraphFn(t, "PadReflect(1D, right=1)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{1, 2, 3, 4})
		inputs = []*Node{x}
		outputs = []*Node{convertPadReflect(x, []int{0, 1}, 1)}
		return
	}, []any{
		[]float32{1, 2, 3, 4, 3},
	}, -1)

	graphtest.RunTestGraphFn(t, "PadReflect(1D, left=2, right=1)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{1, 2, 3, 4})
		inputs = []*Node{x}
		outputs = []*Node{convertPadReflect(x, []int{2, 1}, 1)}
		return
	}, []any{
		[]float32{3, 2, 1, 2, 3, 4, 3},
	}, -1)

	graphtest.RunTestGraphFn(t, "PadReflect(2D)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, [][]float32{{1, 2, 3}, {4, 5, 6}})
		inputs = []*Node{x}
		outputs = []*Node{convertPadReflect(x, []int{1, 1, 0, 1}, 2)}
		return
	}, []any{
		[][]float32{
			{5, 4, 5, 6, 5},
			{2, 1, 2, 3, 2},
			{5, 4, 5, 6, 5},
		},
	}, -1)
}

func TestActivations(t *testing.T) {
	m := createTestModelWithDTypePromoConfig(false, false)

	graphtest.RunTestGraphFn(t, "Sigmoid", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{-2.0, 0.0, 2.0})
		node := &protos.NodeProto{OpType: "Sigmoid", Input: []string{"x"}, Output: []string{"y"}}
		converted := map[string]*Node{"x": x}
		m.ConvertNode(nil, g, node, converted)
		inputs = []*Node{x}
		outputs = []*Node{converted["y"]}
		return
	}, []any{
		[]float32{0.11920292, 0.5, 0.8807971},
	}, 1e-4)

	graphtest.RunTestGraphFn(t, "Tanh", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{-1.0, 0.0, 1.0})
		node := &protos.NodeProto{OpType: "Tanh", Input: []string{"x"}, Output: []string{"y"}}
		converted := map[string]*Node{"x": x}
		m.ConvertNode(nil, g, node, converted)
		inputs = []*Node{x}
		outputs = []*Node{converted["y"]}
		return
	}, []any{
		[]float32{-0.76159416, 0.0, 0.76159416},
	}, 1e-4)

	graphtest.RunTestGraphFn(t, "LeakyRelu(default alpha=0.01)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{-2.0, 0.0, 2.0})
		node := &protos.NodeProto{OpType: "LeakyRelu", Input: []string{"x"}, Output: []string{"y"}}
		converted := map[string]*Node{"x": x}
		m.ConvertNode(nil, g, node, converted)
		inputs = []*Node{x}
		outputs = []*Node{converted["y"]}
		return
	}, []any{
		[]float32{-0.02, 0.0, 2.0},
	}, 1e-4)

	graphtest.RunTestGraphFn(t, "LeakyRelu(alpha=0.3)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{-2.0, 0.0, 2.0})
		node := &protos.NodeProto{
			OpType: "LeakyRelu",
			Input:  []string{"x"},
			Output: []string{"y"},
			Attribute: []*protos.AttributeProto{
				{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: 0.3},
			},
		}
		converted := map[string]*Node{"x": x}
		m.ConvertNode(nil, g, node, converted)
		inputs = []*Node{x}
		outputs = []*Node{converted["y"]}
		return
	}, []any{
		[]float32{-0.6, 0.0, 2.0},
	}, 1e-4)

	graphtest.RunTestGraphFn(t, "HardSigmoid(default)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{-3.0, 0.0, 3.0})
		node := &protos.NodeProto{OpType: "HardSigmoid", Input: []string{"x"}, Output: []string{"y"}}
		converted := map[string]*Node{"x": x}
		m.ConvertNode(nil, g, node, converted)
		inputs = []*Node{x}
		outputs = []*Node{converted["y"]}
		return
	}, []any{
		[]float32{0.0, 0.5, 1.0},
	}, 1e-4)

	graphtest.RunTestGraphFn(t, "HardSigmoid(custom alpha/beta)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{-5.0, 0.0, 10.0})
		node := &protos.NodeProto{
			OpType: "HardSigmoid",
			Input:  []string{"x"},
			Output: []string{"y"},
			Attribute: []*protos.AttributeProto{
				{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: 0.1},
				{Name: "beta", Type: protos.AttributeProto_FLOAT, F: 0.4},
			},
		}
		converted := map[string]*Node{"x": x}
		m.ConvertNode(nil, g, node, converted)
		inputs = []*Node{x}
		outputs = []*Node{converted["y"]}
		return
	}, []any{
		[]float32{0.0, 0.4, 1.0},
	}, 1e-4)

	graphtest.RunTestGraphFn(t, "Selu(default)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{-1.0, 0.0, 1.0})
		node := &protos.NodeProto{OpType: "Selu", Input: []string{"x"}, Output: []string{"y"}}
		converted := map[string]*Node{"x": x}
		m.ConvertNode(nil, g, node, converted)
		inputs = []*Node{x}
		outputs = []*Node{converted["y"]}
		return
	}, []any{
		[]float32{-1.1113307, 0.0, 1.050701},
	}, 1e-4)

	graphtest.RunTestGraphFn(t, "HardSwish", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{-4.0, 0.0, 4.0})
		node := &protos.NodeProto{OpType: "HardSwish", Input: []string{"x"}, Output: []string{"y"}}
		converted := map[string]*Node{"x": x}
		m.ConvertNode(nil, g, node, converted)
		inputs = []*Node{x}
		outputs = []*Node{converted["y"]}
		return
	}, []any{
		[]float32{0.0, 0.0, 4.0},
	}, 1e-4)
}

func TestSwish(t *testing.T) {
	for _, tc := range []struct {
		name   string
		opType string
		attrs  []*protos.AttributeProto
		want   []float32
	}{
		{
			name:   "DefaultAlpha",
			opType: "Swish",
			want:   []float32{-0.23840584, 0, 1.7615942},
		},
		{
			name:   "ExplicitDefaultAlpha",
			opType: "Swish",
			attrs:  []*protos.AttributeProto{{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: 1.0}},
			want:   []float32{-0.23840584, 0, 1.7615942},
		},
		{
			name:   "ZeroAlpha",
			opType: "Swish",
			attrs:  []*protos.AttributeProto{{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: 0.0}},
			want:   []float32{-1, 0, 1},
		},
		{
			name:   "NegativeAlpha",
			opType: "Swish",
			attrs:  []*protos.AttributeProto{{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: -1.0}},
			want:   []float32{-1.7615942, 0, 0.23840584},
		},
		{
			name:   "Silu",
			opType: "Silu",
			want:   []float32{-0.23840584, 0, 1.7615942},
		},
	} {
		m := &onnxgomlx.Model{
			Proto: protos.ModelProto{
				OpsetImport: []*protos.OperatorSetIdProto{{Version: 24}},
			},
		}
		graphtest.RunTestGraphFn(t, tc.name, func(g *Graph) (inputs, outputs []*Node) {
			x := Const(g, []float32{-2, 0, 2})
			node := &protos.NodeProto{
				OpType:    tc.opType,
				Input:     []string{"x"},
				Output:    []string{"y"},
				Attribute: tc.attrs,
			}
			converted := map[string]*Node{"x": x}
			m.ConvertNode(nil, g, node, converted)
			inputs = []*Node{x}
			outputs = []*Node{converted["y"]}
			return
		}, []any{tc.want}, 1e-6)
	}
}

func TestGelu(t *testing.T) {
	m := &onnxgomlx.Model{}
	m.NodeOutputToNode = make(map[string]*protos.NodeProto)

	graphtest.RunTestGraphFn(t, "Gelu(exact)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{-1.0, 0.0, 1.0})
		node := &protos.NodeProto{OpType: "Gelu", Input: []string{"x"}, Output: []string{"y"}}
		converted := map[string]*Node{"x": x}
		m.ConvertNode(nil, g, node, converted)
		inputs = []*Node{x}
		outputs = []*Node{converted["y"]}
		return
	}, []any{
		[]float32{-0.15865526, 0.0, 0.8413447},
	}, 1e-4)

	graphtest.RunTestGraphFn(t, "Gelu(tanh)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{-1.0, 0.0, 1.0})
		node := &protos.NodeProto{
			OpType: "Gelu",
			Input:  []string{"x"},
			Output: []string{"y"},
			Attribute: []*protos.AttributeProto{
				{Name: "approximate", Type: protos.AttributeProto_STRING, S: []byte("tanh")},
			},
		}
		converted := map[string]*Node{"x": x}
		m.ConvertNode(nil, g, node, converted)
		inputs = []*Node{x}
		outputs = []*Node{converted["y"]}
		return
	}, []any{
		[]float32{-0.158808, 0.0, 0.841192},
	}, 1e-4)

	mApprox := &onnxgomlx.Model{}
	mApprox.ForceApproximateGelu(true)
	mApprox.NodeOutputToNode = make(map[string]*protos.NodeProto)
	graphtest.RunTestGraphFn(t, "Gelu(forced_approximate)", func(g *Graph) (inputs, outputs []*Node) {
		x := Const(g, []float32{-1.0, 0.0, 1.0})
		node := &protos.NodeProto{
			OpType: "Gelu",
			Input:  []string{"x"},
			Output: []string{"y"},
			Attribute: []*protos.AttributeProto{
				{Name: "approximate", Type: protos.AttributeProto_STRING, S: []byte("none")},
			},
		}
		converted := map[string]*Node{"x": x}
		mApprox.ConvertNode(nil, g, node, converted)
		inputs = []*Node{x}
		outputs = []*Node{converted["y"]}
		return
	}, []any{
		[]float32{-0.158808, 0.0, 0.841192},
	}, 1e-4)
}
