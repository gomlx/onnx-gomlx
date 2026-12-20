// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"strings"
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
)

func TestDynamicRuntimeBroadcastAndMatMul(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	m := createTestModelWithDTypePromoConfig(false, false)

	// Unrelated dynamic axes where one operand has runtime size 1 and expands to the other.
	addExec := MustNewExec(backend, func(a, b *Node) *Node {
		node := &protos.NodeProto{OpType: "Add", Input: []string{"a", "b"}, Output: []string{"y"}}
		return convertTestNode(m, a.Graph(), node, map[string]*Node{"a": a, "b": b})[0]
	}).WithDynamicAxes([]string{"a_rows", ""}, []string{"b_rows", ""})
	defer addExec.Finalize()

	got := addExec.MustExec1([][]float32{{10, 20}}, [][]float32{{1, 2}, {3, 4}, {5, 6}})
	defer got.FinalizeAll()
	require.Equal(t, [][]float32{{11, 22}, {13, 24}, {15, 26}}, got.Value())

	// Incompatible runtime dimensions (> 1 and unequal) must fail cleanly instead of truncating.
	err = exceptions.TryCatch[error](func() {
		bad := addExec.MustExec1([][]float32{{1, 2}, {3, 4}}, [][]float32{{1, 2}, {3, 4}, {5, 6}})
		defer bad.FinalizeAll()
	})
	require.Error(t, err)

	// Dynamic MatMul with runtime batch broadcast (1 vs 2) and dynamic K.
	mmExec := MustNewExec(backend, func(a, b *Node) *Node {
		node := &protos.NodeProto{OpType: "MatMul", Input: []string{"a", "b"}, Output: []string{"y"}}
		return convertTestNode(m, a.Graph(), node, map[string]*Node{"a": a, "b": b})[0]
	}).WithDynamicAxes([]string{"ba", "", "ka"}, []string{"bb", "kb", ""})
	defer mmExec.Finalize()

	mmGot := mmExec.MustExec1(
		[][][]float32{{{1, 2, 3}, {4, 5, 6}}},
		[][][]float32{{{1, 0}, {0, 1}, {1, 1}}, {{2, 0}, {0, 2}, {0, 0}}},
	)
	defer mmGot.FinalizeAll()
	require.Equal(t, [][][]float32{{{4, 5}, {10, 11}}, {{2, 4}, {8, 10}}}, mmGot.Value())

	// Dynamic axis broadcast against a non-unit static dimension narrows output axis to static 3,
	// while validating runtime 1-or-match compatibility.
	var narrowedShape shapes.Shape
	dynVsStaticExec := MustNewExec(backend, func(a *Node) *Node {
		b := Const(a.Graph(), [][]float32{{1, 2}, {3, 4}, {5, 6}})
		node := &protos.NodeProto{OpType: "Add", Input: []string{"a", "b"}, Output: []string{"y"}}
		out := convertTestNode(m, a.Graph(), node, map[string]*Node{"a": a, "b": b})[0]
		narrowedShape = out.Shape()
		return out
	}).WithDynamicAxes([]string{"a_rows", ""})
	defer dynVsStaticExec.Finalize()

	dsBroadcast := dynVsStaticExec.MustExec1([][]float32{{10, 20}})
	defer dsBroadcast.FinalizeAll()
	require.Equal(t, shapes.Make(dtypes.Float32, 3, 2), narrowedShape)
	require.Equal(t, [][]float32{{11, 22}, {13, 24}, {15, 26}}, dsBroadcast.Value())

	dsMatch := dynVsStaticExec.MustExec1([][]float32{{10, 20}, {30, 40}, {50, 60}})
	defer dsMatch.FinalizeAll()
	require.Equal(t, [][]float32{{11, 22}, {33, 44}, {55, 66}}, dsMatch.Value())

	err = exceptions.TryCatch[error](func() {
		bad := dynVsStaticExec.MustExec1([][]float32{{10, 20}, {30, 40}})
		defer bad.FinalizeAll()
	})
	require.Error(t, err)

	// Shared dynamic axis ("batch") is preserved on axis 0 when axis 1 performs runtime broadcast against static 3,
	// including for Mod (fmod=0).
	var modOutShape shapes.Shape
	modExec := MustNewExec(backend, func(a, b *Node) *Node {
		node := &protos.NodeProto{OpType: "Mod", Input: []string{"a", "b"}, Output: []string{"y"}}
		out := convertTestNode(m, a.Graph(), node, map[string]*Node{"a": a, "b": b})[0]
		modOutShape = out.Shape()
		return out
	}).WithDynamicAxes([]string{"batch", "a_cols"}, []string{"batch", ""})
	defer modExec.Finalize()

	modGot := modExec.MustExec1([][]int64{{-7}, {8}}, [][]int64{{3, 4, 5}, {3, 4, 5}})
	defer modGot.FinalizeAll()
	require.Equal(t, "batch", modOutShape.AxisName(0))
	require.Equal(t, 3, modOutShape.Dim(1))
	require.Equal(t, [][]int64{{2, 1, 3}, {2, 0, 3}}, modGot.Value())

	// Runtime 1 -> 0 zero-size broadcasting produces an empty [0, 2] tensor, while 2 vs 0 fails.
	empty0x2 := tensors.FromFlatDataAndDimensions([]float32{}, 0, 2)
	defer empty0x2.FinalizeAll()
	zeroGot := addExec.MustExec1([][]float32{{10, 20}}, empty0x2)
	defer zeroGot.FinalizeAll()
	require.Equal(t, shapes.Make(dtypes.Float32, 0, 2), zeroGot.Shape())

	err = exceptions.TryCatch[error](func() {
		bad := addExec.MustExec1([][]float32{{10, 20}, {30, 40}}, empty0x2)
		defer bad.FinalizeAll()
	})
	require.Error(t, err)
}

func TestDynamicReshapeSliceRangePadFlattenSize(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	m := createTestModelWithDTypePromoConfig(false, false)

	// Runtime Reshape with 0 (copy input dim) and -1 (infer dim) on a dynamic input.
	reshapeExec := MustNewExec(backend, func(x, targetShape *Node) *Node {
		node := &protos.NodeProto{OpType: "Reshape", Input: []string{"x", "s"}, Output: []string{"y"}}
		return convertTestNode(m, x.Graph(), node, map[string]*Node{"x": x, "s": targetShape})[0]
	}).WithDynamicAxes([]string{"batch", "seq"}, []string{""})
	defer reshapeExec.Finalize()

	rGot := reshapeExec.MustExec1([][]float32{{1, 2, 3, 4}, {5, 6, 7, 8}}, []int64{0, 2, -1})
	defer rGot.FinalizeAll()
	require.Equal(t, [][][]float32{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}, rGot.Value())

	// Runtime Slice with dynamic bounds and negative start/step.
	sliceExec := MustNewExec(backend, func(x, starts, ends, steps *Node) *Node {
		axes := Const(x.Graph(), []int64{1})
		node := &protos.NodeProto{OpType: "Slice", Input: []string{"x", "starts", "ends", "axes", "steps"}, Output: []string{"y"}}
		return convertTestNode(m, x.Graph(), node, map[string]*Node{
			"x": x, "starts": starts, "ends": ends, "axes": axes, "steps": steps,
		})[0]
	}).WithDynamicAxes([]string{"batch", "len"}, []string{""}, []string{""}, []string{""})
	defer sliceExec.Finalize()

	sGot := sliceExec.MustExec1([][]float32{{10, 20, 30, 40}, {50, 60, 70, 80}}, []int64{-1}, []int64{-4}, []int64{-1})
	defer sGot.FinalizeAll()
	require.Equal(t, [][]float32{{40, 30, 20}, {80, 70, 60}}, sGot.Value())

	// Runtime Range with positive, negative, and empty ranges.
	rangeExec := MustNewExec(backend, func(start, limit, delta *Node) *Node {
		node := &protos.NodeProto{OpType: "Range", Input: []string{"s", "l", "d"}, Output: []string{"y"}}
		return convertTestNode(m, start.Graph(), node, map[string]*Node{"s": start, "l": limit, "d": delta})[0]
	})
	defer rangeExec.Finalize()

	rg1 := rangeExec.MustExec1(int64(1), int64(7), int64(2))
	defer rg1.FinalizeAll()
	require.Equal(t, []int64{1, 3, 5}, rg1.Value())

	rgEmpty := rangeExec.MustExec1(int64(5), int64(2), int64(1))
	defer rgEmpty.FinalizeAll()
	require.Equal(t, []int64{}, rgEmpty.Value())

	// Dynamic Pad, Flatten, and Size.
	pfsExec := MustNewExec(backend, func(x, pads *Node) (*Node, *Node, *Node) {
		g := x.Graph()
		padNode := &protos.NodeProto{OpType: "Pad", Input: []string{"x", "pads"}, Output: []string{"padded"}}
		padded := convertTestNode(m, g, padNode, map[string]*Node{"x": x, "pads": pads})[0]
		flatNode := &protos.NodeProto{OpType: "Flatten", Input: []string{"x"}, Output: []string{"flat"}, Attribute: []*protos.AttributeProto{intAttr("axis", 1)}}
		flat := convertTestNode(m, g, flatNode, map[string]*Node{"x": x})[0]
		sizeNode := &protos.NodeProto{OpType: "Size", Input: []string{"x"}, Output: []string{"sz"}}
		sz := convertTestNode(m, g, sizeNode, map[string]*Node{"x": x})[0]
		return padded, flat, sz
	}).WithDynamicAxes([]string{"batch", "", ""}, []string{""})
	defer pfsExec.Finalize()

	outs := pfsExec.MustExec([][][]float32{{{1, 2}, {3, 4}}}, []int64{0, 1, 0, 0, 0, 0})
	for _, o := range outs {
		defer o.FinalizeAll()
	}
	require.Equal(t, [][][]float32{{{0, 0}, {1, 2}, {3, 4}}}, outs[0].Value())
	require.Equal(t, [][]float32{{1, 2, 3, 4}}, outs[1].Value())
	require.Equal(t, int64(4), outs[2].Value())
}

func TestDynamicGatherScatterExpandNonZeroRandom(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	m := createTestModelWithDTypePromoConfig(false, false)

	// Dynamic Gather (with negative index on dynamic axis), GatherElements, and ScatterElements.
	gsExec := MustNewExec(backend, func(data, idx1d, elemIdx, updates *Node) (*Node, *Node, *Node) {
		g := data.Graph()
		gatherNode := &protos.NodeProto{OpType: "Gather", Input: []string{"d", "i"}, Output: []string{"g"}, Attribute: []*protos.AttributeProto{intAttr("axis", 1)}}
		gathered := convertTestNode(m, g, gatherNode, map[string]*Node{"d": data, "i": idx1d})[0]

		geNode := &protos.NodeProto{OpType: "GatherElements", Input: []string{"d", "ei"}, Output: []string{"ge"}, Attribute: []*protos.AttributeProto{intAttr("axis", 1)}}
		ge := convertTestNode(m, g, geNode, map[string]*Node{"d": data, "ei": elemIdx})[0]

		seNode := &protos.NodeProto{
			OpType: "ScatterElements", Input: []string{"d", "ei", "u"}, Output: []string{"se"},
			Attribute: []*protos.AttributeProto{intAttr("axis", 1), stringAttr("reduction", "add")},
		}
		se := convertTestNode(m, g, seNode, map[string]*Node{"d": data, "ei": elemIdx, "u": updates})[0]
		return gathered, ge, se
	}).WithDynamicAxes([]string{"b", "seq"}, []string{""}, []string{"b", "k"}, []string{"b", "k"})
	defer gsExec.Finalize()

	gsOuts := gsExec.MustExec(
		[][]float32{{10, 20, 30}, {40, 50, 60}},
		[]int64{-1, 0},
		[][]int64{{-1, 0}, {1, -3}},
		[][]float32{{5, 1}, {2, 3}},
	)
	for _, o := range gsOuts {
		defer o.FinalizeAll()
	}
	require.Equal(t, [][]float32{{30, 10}, {60, 40}}, gsOuts[0].Value())
	require.Equal(t, [][]float32{{30, 10}, {50, 40}}, gsOuts[1].Value())
	require.Equal(t, [][]float32{{11, 20, 35}, {43, 52, 60}}, gsOuts[2].Value())

	// Runtime NonZero (both non-empty and all-zero inputs on the same compiled executable).
	nzExec := MustNewExec(backend, func(x *Node) *Node {
		node := &protos.NodeProto{OpType: "NonZero", Input: []string{"x"}, Output: []string{"y"}}
		return convertTestNode(m, x.Graph(), node, map[string]*Node{"x": x})[0]
	}).WithDynamicAxes([]string{"r", "c"})
	defer nzExec.Finalize()

	nz1 := nzExec.MustExec1([][]float32{{0, 3, 0}, {4, 0, -1}})
	defer nz1.FinalizeAll()
	require.Equal(t, [][]int64{{0, 1, 1}, {1, 0, 2}}, nz1.Value())

	nz0 := nzExec.MustExec1([][]float32{{0, 0}, {0, 0}})
	defer nz0.FinalizeAll()
	require.Equal(t, shapes.Make(dtypes.Int64, 2, 0), nz0.Shape())

	// Dynamic RandomNormalLike: verify nil-scope path does not create variables and dynamic batch works.
	rngExec := MustNewExec(backend, func(x *Node) *Node {
		node := &protos.NodeProto{
			OpType:    "RandomNormalLike",
			Input:     []string{"x"},
			Output:    []string{"y"},
			Attribute: []*protos.AttributeProto{{Name: "seed", Type: protos.AttributeProto_FLOAT, F: 42}},
		}
		return convertRandomNormalLike(&onnxgomlx.OpContext{Node: node, Inputs: []*Node{x}})
	}).WithDynamicAxes([]string{"batch", ""})
	defer rngExec.Finalize()

	rn1 := rngExec.MustExec1([][]float32{{0, 0, 0}, {0, 0, 0}})
	defer rn1.FinalizeAll()
	require.Equal(t, shapes.Make(dtypes.Float32, 2, 3), rn1.Shape())

	rn2 := rngExec.MustExec1([][]float32{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}})
	defer rn2.FinalizeAll()
	require.Equal(t, shapes.Make(dtypes.Float32, 4, 3), rn2.Shape())

	// Also verify scope-backed RandomNormalLike advances RNG state without leaking unexpected non-RNG vars.
	store := model.NewStore()
	scopeExec := model.MustNewExec(backend, store, func(scope *model.Scope, x *Node) *Node {
		node := &protos.NodeProto{OpType: "RandomNormalLike", Input: []string{"x"}, Output: []string{"y"}}
		return convertRandomNormalLike(&onnxgomlx.OpContext{Scope: scope, Node: node, Inputs: []*Node{x}})
	}).WithDynamicAxes([]string{"batch", ""})
	defer scopeExec.Finalize()
	sr1 := scopeExec.MustExec1([][]float32{{0, 0}, {0, 0}})
	defer sr1.FinalizeAll()
	sr2 := scopeExec.MustExec1([][]float32{{0, 0}, {0, 0}})
	defer sr2.FinalizeAll()
	require.NotEqual(t, sr1.Value(), sr2.Value())
	for v := range store.IterVariables() {
		require.True(t, strings.Contains(v.Name(), "rngState"), "unexpected variable: %s", v.Name())
	}

	// Expand and ConstantOfShape against Shape(ref) where ref is ["batch", 3] preserve static axis 1 == 3.
	var expShape, cosShape shapes.Shape
	expCosExec := MustNewExec(backend, func(x, ref *Node) (*Node, *Node) {
		shapeNode := &protos.NodeProto{OpType: "Shape", Input: []string{"ref"}, Output: []string{"sh"}}
		expNode := &protos.NodeProto{OpType: "Expand", Input: []string{"x", "sh"}, Output: []string{"exp"}}
		cosNode := &protos.NodeProto{OpType: "ConstantOfShape", Input: []string{"sh"}, Output: []string{"cos"}}
		mShape := createTestModelWithDTypePromoConfig(false, false)
		mShape.NodeOutputToNode = map[string]*protos.NodeProto{"sh": shapeNode}
		outputs := map[string]*Node{"x": x, "ref": ref}
		outputs["sh"] = convertShape(&onnxgomlx.OpContext{Node: shapeNode, Inputs: []*Node{ref}})
		outputs["exp"] = convertExpand(&onnxgomlx.OpContext{Model: mShape, ConvertedOutputs: outputs, Node: expNode, Inputs: []*Node{x, outputs["sh"]}})
		outputs["cos"] = convertConstantOfShape(&onnxgomlx.OpContext{Model: mShape, ConvertedOutputs: outputs, Node: cosNode, Inputs: []*Node{outputs["sh"]}})
		expShape = outputs["exp"].Shape()
		cosShape = outputs["cos"].Shape()
		return outputs["exp"], outputs["cos"]
	}).WithDynamicAxes([]string{"", ""}, []string{"batch", ""})
	defer expCosExec.Finalize()

	expOuts := expCosExec.MustExec([][]float32{{7}}, [][]float32{{0, 0, 0}, {0, 0, 0}})
	for _, o := range expOuts {
		defer o.FinalizeAll()
	}
	require.Equal(t, 3, expShape.Dim(1))
	require.Equal(t, 3, cosShape.Dim(1))
	require.Equal(t, [][]float32{{7, 7, 7}, {7, 7, 7}}, expOuts[0].Value())
	require.Equal(t, [][]float32{{0, 0, 0}, {0, 0, 0}}, expOuts[1].Value())
}

func TestDynamicGridSampleBatchAlignment(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	m := createTestModelWithDTypePromoConfig(false, false)

	// Static X batch (N=2) with dynamic grid batch (via Reshape with -1) and dynamic grid spatial dims.
	staticXDynGridExec := MustNewExec(backend, func(x, flatGrid, gridShape *Node) *Node {
		g := x.Graph()
		grid := convertReshape(&onnxgomlx.OpContext{
			Model:            m,
			ConvertedOutputs: map[string]*Node{},
			Node: &protos.NodeProto{
				OpType: "Reshape", Input: []string{"flat", "shape"}, Output: []string{"grid"},
			},
			Inputs: []*Node{flatGrid, gridShape},
		})
		return convertTestNode(m, g, &protos.NodeProto{
			OpType: "GridSample", Input: []string{"x", "grid"}, Output: []string{"y"},
			Attribute: []*protos.AttributeProto{intAttr("align_corners", 1)},
		}, map[string]*Node{"x": x, "grid": grid})[0]
	}).WithDynamicAxes([]string{"", "", "", ""}, []string{"flat_n", ""}, []string{""})
	defer staticXDynGridExec.Finalize()

	xStatic := [][][][]float32{
		{{{0, 2}, {4, 6}}},
		{{{10, 12}, {14, 16}}},
	}
	flatGrid := [][]float32{{0, 0}, {-1, 1}, {-1, -1}, {1, 1}}
	got1 := staticXDynGridExec.MustExec1(xStatic, flatGrid, []int64{-1, 1, 2, 2})
	defer got1.FinalizeAll()
	require.Equal(t, [][][][]float32{
		{{{3, 4}}},
		{{{10, 16}}},
	}, got1.Value())

	// Runtime mismatch on inferred grid batch (3 vs static X batch 2) must fail.
	err = exceptions.TryCatch[error](func() {
		bad := staticXDynGridExec.MustExec1(
			xStatic,
			[][]float32{{0, 0}, {0, 0}, {0, 0}},
			[]int64{-1, 1, 1, 2},
		)
		defer bad.FinalizeAll()
	})
	require.Error(t, err)

	// Dynamic X batch with static grid batch (N=2).
	dynXStaticGridExec := MustNewExec(backend, func(x, grid *Node) *Node {
		return convertTestNode(m, x.Graph(), &protos.NodeProto{
			OpType: "GridSample", Input: []string{"x", "grid"}, Output: []string{"y"},
			Attribute: []*protos.AttributeProto{intAttr("align_corners", 1)},
		}, map[string]*Node{"x": x, "grid": grid})[0]
	}).WithDynamicAxes([]string{"batch", "", "", ""}, []string{"", "", "", ""})
	defer dynXStaticGridExec.Finalize()

	got2 := dynXStaticGridExec.MustExec1(xStatic, [][][][]float32{
		{{{0, 0}, {-1, 1}}},
		{{{-1, -1}, {1, 1}}},
	})
	defer got2.FinalizeAll()
	require.Equal(t, [][][][]float32{
		{{{3, 4}}},
		{{{10, 16}}},
	}, got2.Value())

	// Both dynamic with distinct axis names: matching runtime batch works, mismatching fails.
	bothDynExec := MustNewExec(backend, func(x, grid *Node) *Node {
		return convertTestNode(m, x.Graph(), &protos.NodeProto{
			OpType: "GridSample", Input: []string{"x", "grid"}, Output: []string{"y"},
			Attribute: []*protos.AttributeProto{intAttr("align_corners", 1)},
		}, map[string]*Node{"x": x, "grid": grid})[0]
	}).WithDynamicAxes([]string{"bx", "", "", ""}, []string{"bg", "oh", "ow", ""})
	defer bothDynExec.Finalize()

	got3 := bothDynExec.MustExec1(xStatic, [][][][]float32{
		{{{0, 0}}},
		{{{1, 1}}},
	})
	defer got3.FinalizeAll()
	require.Equal(t, [][][][]float32{{{{3}}}, {{{16}}}}, got3.Value())

	err = exceptions.TryCatch[error](func() {
		bad := bothDynExec.MustExec1(xStatic, [][][][]float32{{{{0, 0}}}})
		defer bad.FinalizeAll()
	})
	require.Error(t, err)
}

func TestSymbolicShapeReshapeExpandConstantOfShape(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	// Build a mini ONNX graph exercising all four Step 4 symbolic-shape patterns on dynamic ["batch", "seq", 8]:
	//  1. Reshape(x, Concat(Unsqueeze(Gather(Shape(x), 0)), Unsqueeze(Gather(Shape(x), 1)), 2, 4))
	//     -> preserves "batch" and "seq" without emitting -1-inference ops (ReduceProduct/Div/Max).
	//  2. Sibling scaled Reshapes Q & K: [batch*2, -1, 4] -> both get "#onnx_scaled_2_batch" and preserve "seq",
	//     so MatMul(Q, K^T) requires zero DynamicBroadcastInDim.
	//  3. ConstantOfShape(Concat(Unsqueeze(Gather(Shape(x), 0)), 2, 0, 4)) -> preserves "batch".
	//  4. PyTorch Expand(-1) idiom: Expand(pos, Where(Equal([batch, -1], [-1, -1]), [1, 1], [batch, -1])) -> ["batch", 1].
	constI64 := func(name string, dims []int64, vals ...int64) *protos.TensorProto {
		return &protos.TensorProto{
			Name:      name,
			Dims:      dims,
			DataType:  int32(protos.TensorProto_INT64),
			Int64Data: vals,
		}
	}
	makeDynVI := func(name string, dt protos.TensorProto_DataType, dims []int64, params []string) *protos.ValueInfoProto {
		d := make([]*protos.TensorShapeProto_Dimension, len(dims))
		for i, v := range dims {
			if v < 0 {
				d[i] = &protos.TensorShapeProto_Dimension{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: params[i]}}
			} else {
				d[i] = &protos.TensorShapeProto_Dimension{Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: v}}
			}
		}
		return &protos.ValueInfoProto{
			Name: name,
			Type: &protos.TypeProto{Value: &protos.TypeProto_TensorType{TensorType: &protos.TypeProto_Tensor{
				ElemType: int32(dt),
				Shape:    &protos.TensorShapeProto{Dim: d},
			}}},
		}
	}

	graphProto := &protos.GraphProto{
		Name: "symbolic_reshape_test",
		Input: []*protos.ValueInfoProto{
			makeDynVI("x", protos.TensorProto_FLOAT, []int64{-1, -1, 8}, []string{"batch", "seq", ""}),
		},
		Output: []*protos.ValueInfoProto{
			makeDynVI("q_4d", protos.TensorProto_FLOAT, []int64{-1, -1, 2, 4}, []string{"batch", "seq", "", ""}),
			makeDynVI("attn", protos.TensorProto_FLOAT, []int64{-1, -1, -1}, []string{"bh", "seq", "seq"}),
			makeDynVI("kv_init", protos.TensorProto_FLOAT, []int64{-1, 2, 0, 4}, []string{"batch", "", "", ""}),
			makeDynVI("pos_exp", protos.TensorProto_FLOAT, []int64{-1, 1}, []string{"batch", ""}),
		},
		Initializer: []*protos.TensorProto{
			constI64("c0", []int64{}, 0),
			constI64("c1", []int64{}, 1),
			constI64("c2", []int64{}, 2),
			constI64("c0_1d", []int64{1}, 0),
			constI64("c1_1d", []int64{1}, 1),
			constI64("c2_1d", []int64{1}, 2),
			constI64("c4_1d", []int64{1}, 4),
			constI64("cm1_1d", []int64{1}, -1),
			constI64("c_neg1_2", []int64{2}, -1, -1),
			constI64("c_ones_2", []int64{2}, 1, 1),
			{
				Name:      "pos_val",
				Dims:      []int64{1, 1},
				DataType:  int32(protos.TensorProto_FLOAT),
				FloatData: []float32{7.0},
			},
		},
		Node: []*protos.NodeProto{
			{OpType: "Shape", Input: []string{"x"}, Output: []string{"x_shape"}},
			{OpType: "Gather", Input: []string{"x_shape", "c0"}, Output: []string{"b_dim"}},
			{OpType: "Gather", Input: []string{"x_shape", "c1"}, Output: []string{"s_dim"}},
			{OpType: "Unsqueeze", Input: []string{"b_dim", "c0_1d"}, Output: []string{"b_1d"}},
			{OpType: "Unsqueeze", Input: []string{"s_dim", "c0_1d"}, Output: []string{"s_1d"}},
			// 1) Reshape to [batch, seq, 2, 4]
			{OpType: "Concat", Input: []string{"b_1d", "s_1d", "c2_1d", "c4_1d"}, Output: []string{"sh_4d"}, Attribute: []*protos.AttributeProto{intAttr("axis", 0)}},
			{OpType: "Reshape", Input: []string{"x", "sh_4d"}, Output: []string{"q_4d"}},
			// 2) Transpose to [batch, 2, seq, 4] and Reshape Q & K to [batch*2, -1, 4], then Q @ K^T
			{OpType: "Transpose", Input: []string{"q_4d"}, Output: []string{"q_bhsd"}, Attribute: []*protos.AttributeProto{{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 2, 1, 3}}}},
			{OpType: "Mul", Input: []string{"b_dim", "c2"}, Output: []string{"b2_dim"}},
			{OpType: "Unsqueeze", Input: []string{"b2_dim", "c0_1d"}, Output: []string{"b2_1d"}},
			{OpType: "Concat", Input: []string{"b2_1d", "cm1_1d", "c4_1d"}, Output: []string{"sh_3d"}, Attribute: []*protos.AttributeProto{intAttr("axis", 0)}},
			{OpType: "Reshape", Input: []string{"q_bhsd", "sh_3d"}, Output: []string{"q_3d"}},
			{OpType: "Reshape", Input: []string{"q_bhsd", "sh_3d"}, Output: []string{"k_3d"}},
			{OpType: "Transpose", Input: []string{"k_3d"}, Output: []string{"k_3d_t"}, Attribute: []*protos.AttributeProto{{Name: "perm", Type: protos.AttributeProto_INTS, Ints: []int64{0, 2, 1}}}},
			{OpType: "MatMul", Input: []string{"q_3d", "k_3d_t"}, Output: []string{"attn"}},
			// 3) ConstantOfShape [batch, 2, 0, 4]
			{OpType: "Concat", Input: []string{"b_1d", "c2_1d", "c0_1d", "c4_1d"}, Output: []string{"sh_kv"}, Attribute: []*protos.AttributeProto{intAttr("axis", 0)}},
			{OpType: "ConstantOfShape", Input: []string{"sh_kv"}, Output: []string{"kv_init"}},
			// 4) Expand(pos_val, Where(Equal([batch, -1], [-1, -1]), [1, 1], [batch, -1]))
			{OpType: "Concat", Input: []string{"b_1d", "cm1_1d"}, Output: []string{"sh_bm1"}, Attribute: []*protos.AttributeProto{intAttr("axis", 0)}},
			{OpType: "Equal", Input: []string{"sh_bm1", "c_neg1_2"}, Output: []string{"eq_neg1"}},
			{OpType: "Where", Input: []string{"eq_neg1", "c_ones_2", "sh_bm1"}, Output: []string{"sh_exp"}},
			{OpType: "Expand", Input: []string{"pos_val", "sh_exp"}, Output: []string{"pos_exp"}},
		},
	}

	raw, err := proto.Marshal(&protos.ModelProto{
		IrVersion:   7,
		OpsetImport: []*protos.OperatorSetIdProto{{Version: 17}},
		Graph:       graphProto,
	})
	require.NoError(t, err)
	m, err := onnxgomlx.Parse(raw)
	require.NoError(t, err)
	defer m.Close()

	store := model.NewStore()
	require.NoError(t, m.VariablesToScope(store.RootScope()))

	var outShapes []shapes.Shape
	exec, err := model.NewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
		outs := m.CallGraph(scope, inputs[0].Graph(), map[string]*Node{"x": inputs[0]}, "q_4d", "attn", "kv_init", "pos_exp")
		outShapes = make([]shapes.Shape, len(outs))
		for i, o := range outs {
			outShapes[i] = o.Shape()
		}
		return outs
	})
	require.NoError(t, err)
	defer exec.Finalize()
	exec.WithDynamicAxes([]string{"batch", "seq", ""})

	// Run with two different (batch, seq) combinations using the same compiled dynamic executable.
	for _, tc := range []struct{ batch, seq int }{{1, 2}, {3, 1}} {
		xData := make([]float32, tc.batch*tc.seq*8)
		for i := range xData {
			xData[i] = float32(i%5 + 1)
		}
		xT := tensors.FromFlatDataAndDimensions(xData, tc.batch, tc.seq, 8)
		outs, err := exec.Call(xT)
		xT.FinalizeAll()
		require.NoError(t, err)
		require.Len(t, outs, 4)

		require.Equal(t, shapes.Make(dtypes.Float32, tc.batch, tc.seq, 2, 4), outs[0].Shape())
		require.Equal(t, shapes.Make(dtypes.Float32, tc.batch*2, tc.seq, tc.seq), outs[1].Shape())
		require.Equal(t, shapes.Make(dtypes.Float32, tc.batch, 2, 0, 4), outs[2].Shape())
		require.Equal(t, shapes.Make(dtypes.Float32, tc.batch, 1), outs[3].Shape())
		for _, o := range outs {
			o.FinalizeAll()
		}
	}

	// Verify symbolic axis names were preserved end-to-end.
	require.Equal(t, "batch", outShapes[0].AxisName(0), "q_4d axis 0 should preserve 'batch'")
	require.Equal(t, "seq", outShapes[0].AxisName(1), "q_4d axis 1 should preserve 'seq'")
	require.Equal(t, "#onnx_scaled_2_batch", outShapes[1].AxisName(0), "attn axis 0 should use deterministic scaled axis name")
	require.Equal(t, "seq", outShapes[1].AxisName(1), "attn axis 1 should preserve 'seq'")
	require.Equal(t, "seq", outShapes[1].AxisName(2), "attn axis 2 should preserve 'seq'")
	require.Equal(t, "batch", outShapes[2].AxisName(0), "kv_init axis 0 should preserve 'batch'")
	require.Equal(t, 0, outShapes[2].Dim(2), "kv_init axis 2 should remain static 0")
	require.Equal(t, "batch", outShapes[3].AxisName(0), "pos_exp axis 0 should preserve 'batch'")
	require.Equal(t, 1, outShapes[3].Dim(1), "pos_exp axis 1 should narrow to static 1")
}
