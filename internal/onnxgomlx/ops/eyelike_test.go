// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
)

// eyeLikeNode builds an EyeLike NodeProto with the given int attributes.
func eyeLikeNode(attrs map[string]int64) *protos.NodeProto {
	node := &protos.NodeProto{OpType: "EyeLike", Input: []string{"x"}, Output: []string{"y"}}
	for name, value := range attrs {
		node.Attribute = append(node.Attribute, &protos.AttributeProto{
			Name: name,
			Type: protos.AttributeProto_INT,
			I:    value,
		})
	}
	return node
}

// execEyeLike converts and executes an EyeLike node on a [numRows, numCols] float32 input.
func execEyeLike(t *testing.T, backend compute.Backend, attrs map[string]int64, numRows, numCols int) *tensors.Tensor {
	t.Helper()
	exec := MustNewExec(backend, func(x *Node) *Node {
		return convertEyeLike(&onnxgomlx.OpContext{Model: &onnxgomlx.Model{}, Node: eyeLikeNode(attrs), Inputs: []*Node{x}})
	})
	defer exec.Finalize()
	input := make([][]float32, numRows)
	for r := range input {
		input[r] = make([]float32, numCols)
	}
	return exec.MustExec1(input)
}

func TestEyeLike(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	t.Run("mainDiagonal", func(t *testing.T) {
		got := execEyeLike(t, backend, nil, 2, 2)
		defer got.FinalizeAll()
		require.Equal(t, [][]float32{{1, 0}, {0, 1}}, got.Value())
	})

	t.Run("nonSquare", func(t *testing.T) {
		got := execEyeLike(t, backend, nil, 2, 3)
		defer got.FinalizeAll()
		require.Equal(t, [][]float32{{1, 0, 0}, {0, 1, 0}}, got.Value())
	})

	t.Run("upperDiagonal", func(t *testing.T) {
		got := execEyeLike(t, backend, map[string]int64{"k": 1}, 2, 3)
		defer got.FinalizeAll()
		require.Equal(t, [][]float32{{0, 1, 0}, {0, 0, 1}}, got.Value())
	})

	t.Run("lowerDiagonal", func(t *testing.T) {
		got := execEyeLike(t, backend, map[string]int64{"k": -1}, 3, 2)
		defer got.FinalizeAll()
		require.Equal(t, [][]float32{{0, 0}, {1, 0}, {0, 1}}, got.Value())
	})

	t.Run("diagonalOutsideShape", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			k    int64
		}{
			{name: "positive", k: 5},
			{name: "negative", k: -5},
		} {
			t.Run(tc.name, func(t *testing.T) {
				got := execEyeLike(t, backend, map[string]int64{"k": tc.k}, 2, 2)
				defer got.FinalizeAll()
				require.Equal(t, [][]float32{{0, 0}, {0, 0}}, got.Value())
			})
		}
	})

	t.Run("dtypeOverrides", func(t *testing.T) {
		f16One, f16Zero := float16.FromFloat32(1), float16.FromFloat32(0)
		bf16One, bf16Zero := bfloat16.FromFloat32(1), bfloat16.FromFloat32(0)
		tests := []struct {
			name      string
			onnxDType protos.TensorProto_DataType
			wantDType dtypes.DType
			want      any
		}{
			{
				name:      "int32",
				onnxDType: protos.TensorProto_INT32,
				wantDType: dtypes.Int32,
				want:      [][]int32{{1, 0}, {0, 1}},
			},
			{
				name:      "int64",
				onnxDType: protos.TensorProto_INT64,
				wantDType: dtypes.Int64,
				want:      [][]int64{{1, 0}, {0, 1}},
			},
			{
				name:      "uint8",
				onnxDType: protos.TensorProto_UINT8,
				wantDType: dtypes.Uint8,
				want:      [][]uint8{{1, 0}, {0, 1}},
			},
			{
				name:      "float64",
				onnxDType: protos.TensorProto_DOUBLE,
				wantDType: dtypes.Float64,
				want:      [][]float64{{1, 0}, {0, 1}},
			},
			{
				name:      "bool",
				onnxDType: protos.TensorProto_BOOL,
				wantDType: dtypes.Bool,
				want:      [][]bool{{true, false}, {false, true}},
			},
			{
				name:      "float16",
				onnxDType: protos.TensorProto_FLOAT16,
				wantDType: dtypes.Float16,
				want:      [][]float16.Float16{{f16One, f16Zero}, {f16Zero, f16One}},
			},
			{
				name:      "bfloat16",
				onnxDType: protos.TensorProto_BFLOAT16,
				wantDType: dtypes.BFloat16,
				want:      [][]bfloat16.BFloat16{{bf16One, bf16Zero}, {bf16Zero, bf16One}},
			},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				got := execEyeLike(t, backend, map[string]int64{"dtype": int64(tc.onnxDType)}, 2, 2)
				defer got.FinalizeAll()
				require.Equal(t, tc.wantDType, got.DType())
				require.Equal(t, tc.want, got.Value())
			})
		}
	})

	t.Run("defaultInputDTypes", func(t *testing.T) {
		exec := MustNewExec(backend, func(x *Node) *Node {
			return convertEyeLike(&onnxgomlx.OpContext{Model: &onnxgomlx.Model{}, Node: eyeLikeNode(nil), Inputs: []*Node{x}})
		})
		defer exec.Finalize()

		gotInt64 := exec.MustExec1([][]int64{{5, 6}, {7, 8}})
		defer gotInt64.FinalizeAll()
		require.Equal(t, dtypes.Int64, gotInt64.DType())
		require.Equal(t, [][]int64{{1, 0}, {0, 1}}, gotInt64.Value())

		gotBool := exec.MustExec1([][]bool{{false, false}, {false, false}})
		defer gotBool.FinalizeAll()
		require.Equal(t, dtypes.Bool, gotBool.DType())
		require.Equal(t, [][]bool{{true, false}, {false, true}}, gotBool.Value())
	})

	t.Run("unsupportedDType", func(t *testing.T) {
		exec := MustNewExec(backend, func(x *Node) *Node {
			return convertEyeLike(&onnxgomlx.OpContext{
				Model:  &onnxgomlx.Model{},
				Node:   eyeLikeNode(map[string]int64{"dtype": int64(protos.TensorProto_STRING)}),
				Inputs: []*Node{x},
			})
		})
		defer exec.Finalize()
		require.Panics(t, func() { exec.MustExec1([][]float32{{0, 0}, {0, 0}}) })
	})

	t.Run("dynamicShapes", func(t *testing.T) {
		exec := MustNewExec(backend, func(x *Node) *Node {
			out := convertEyeLike(&onnxgomlx.OpContext{Model: &onnxgomlx.Model{}, Node: eyeLikeNode(nil), Inputs: []*Node{x}})
			require.Equal(t, []string{"rows", "cols"}, out.Shape().AxisNames)
			return out
		}).WithDynamicAxes([]string{"rows", "cols"})
		defer exec.Finalize()

		got := exec.MustExec1([][]float32{{0, 0}, {0, 0}})
		defer got.FinalizeAll()
		require.Equal(t, [][]float32{{1, 0}, {0, 1}}, got.Value())

		got3x5 := exec.MustExec1([][]float32{{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}})
		defer got3x5.FinalizeAll()
		require.Equal(t, [][]float32{{1, 0, 0, 0, 0}, {0, 1, 0, 0, 0}, {0, 0, 1, 0, 0}}, got3x5.Value())
	})

	t.Run("dynamicShapesMixedStaticAndDynamic", func(t *testing.T) {
		var outShape shapes.Shape
		exec := MustNewExec(backend, func(x *Node) *Node {
			out := convertEyeLike(&onnxgomlx.OpContext{
				Model:  &onnxgomlx.Model{},
				Node:   eyeLikeNode(map[string]int64{"k": -1}),
				Inputs: []*Node{x},
			})
			outShape = out.Shape()
			return out
		}).WithDynamicAxes([]string{"", "cols"})
		defer exec.Finalize()

		got2x3 := exec.MustExec1([][]float32{{0, 0, 0}, {0, 0, 0}})
		defer got2x3.FinalizeAll()
		require.Equal(t, 2, outShape.Dim(0))
		require.Equal(t, shapes.DynamicDim, outShape.Dim(1))
		require.Equal(t, "cols", outShape.AxisName(1))
		require.Equal(t, [][]float32{{0, 0, 0}, {1, 0, 0}}, got2x3.Value())

		got2x1 := exec.MustExec1([][]float32{{0}, {0}})
		defer got2x1.FinalizeAll()
		require.Equal(t, [][]float32{{0}, {1}}, got2x1.Value())
	})

	t.Run("dynamicShapesWithOffsetAndDType", func(t *testing.T) {
		attrs := map[string]int64{
			"k":     1,
			"dtype": int64(protos.TensorProto_BOOL),
		}
		exec := MustNewExec(backend, func(x *Node) *Node {
			out := convertEyeLike(&onnxgomlx.OpContext{Model: &onnxgomlx.Model{}, Node: eyeLikeNode(attrs), Inputs: []*Node{x}})
			require.Equal(t, []string{"n", "n"}, out.Shape().AxisNames)
			return out
		}).WithDynamicAxes([]string{"n", "n"})
		defer exec.Finalize()

		got2x2 := exec.MustExec1([][]float32{{0, 0}, {0, 0}})
		defer got2x2.FinalizeAll()
		require.Equal(t, dtypes.Bool, got2x2.DType())
		require.Equal(t, [][]bool{{false, true}, {false, false}}, got2x2.Value())

		got3x3 := exec.MustExec1([][]float32{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}})
		defer got3x3.FinalizeAll()
		require.Equal(t, [][]bool{{false, true, false}, {false, false, true}, {false, false, false}}, got3x3.Value())
	})

	t.Run("zeroSized", func(t *testing.T) {
		t.Run("static", func(t *testing.T) {
			exec := MustNewExec(backend, func(x *Node) *Node {
				return convertEyeLike(&onnxgomlx.OpContext{Model: &onnxgomlx.Model{}, Node: eyeLikeNode(nil), Inputs: []*Node{x}})
			})
			defer exec.Finalize()

			for _, dims := range [][2]int{{0, 3}, {3, 0}, {0, 0}} {
				in := tensors.FromShape(shapes.Make(dtypes.Float32, dims[0], dims[1]))
				got := exec.MustExec1(in)
				require.Equal(t, shapes.Make(dtypes.Float32, dims[0], dims[1]), got.Shape())
				got.FinalizeAll()
				in.FinalizeAll()
			}
		})

		t.Run("dynamic", func(t *testing.T) {
			exec := MustNewExec(backend, func(x *Node) *Node {
				return convertEyeLike(&onnxgomlx.OpContext{Model: &onnxgomlx.Model{}, Node: eyeLikeNode(nil), Inputs: []*Node{x}})
			}).WithDynamicAxes([]string{"r", "c"})
			defer exec.Finalize()

			in := tensors.FromShape(shapes.Make(dtypes.Float32, 0, 3))
			defer in.FinalizeAll()
			got := exec.MustExec1(in)
			defer got.FinalizeAll()
			require.Equal(t, shapes.Make(dtypes.Float32, 0, 3), got.Shape())
		})
	})

	t.Run("invalidInputs", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			in   any
		}{
			{name: "rank1", in: []float32{1, 2, 3}},
			{name: "rank3", in: [][][]float32{{{1, 2}, {3, 4}}}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				exec := MustNewExec(backend, func(x *Node) *Node {
					return convertEyeLike(&onnxgomlx.OpContext{Model: &onnxgomlx.Model{}, Node: eyeLikeNode(nil), Inputs: []*Node{x}})
				})
				defer exec.Finalize()
				require.Panics(t, func() { exec.MustExec1(tc.in) })
			})
		}

		t.Run("missingInput", func(t *testing.T) {
			require.Panics(t, func() {
				convertEyeLike(&onnxgomlx.OpContext{Model: &onnxgomlx.Model{}, Node: eyeLikeNode(nil), Inputs: nil})
			})
		})

		t.Run("nilInput", func(t *testing.T) {
			require.Panics(t, func() {
				convertEyeLike(&onnxgomlx.OpContext{Model: &onnxgomlx.Model{}, Node: eyeLikeNode(nil), Inputs: []*Node{nil}})
			})
		})
	})

	t.Run("inferShape", func(t *testing.T) {
		inferStatic := func(string) shapes.Shape {
			return shapes.Make(dtypes.Float32, 3, 4)
		}
		require.Equal(t,
			shapes.Make(dtypes.Float32, 3, 4),
			inferEyeLikeShape(nil, eyeLikeNode(nil), "y", inferStatic),
		)
		require.Equal(t,
			shapes.Make(dtypes.Int64, 3, 4),
			inferEyeLikeShape(nil, eyeLikeNode(map[string]int64{"dtype": int64(protos.TensorProto_INT64)}), "y", inferStatic),
		)

		inferDyn := func(string) shapes.Shape {
			return shapes.Shape{DType: dtypes.Float32, Dimensions: []int{shapes.DynamicDim, 5}}
		}
		require.Equal(t,
			shapes.Shape{DType: dtypes.Bool, Dimensions: []int{shapes.DynamicDim, 5}},
			inferEyeLikeShape(nil, eyeLikeNode(map[string]int64{"dtype": int64(protos.TensorProto_BOOL)}), "y", inferDyn),
		)

		inferUnknown := func(string) shapes.Shape { return shapes.Shape{} }
		require.True(t, onnxgomlx.IsShapeUnknown(inferEyeLikeShape(nil, eyeLikeNode(nil), "y", inferUnknown)))

		emptyNode := &protos.NodeProto{OpType: "EyeLike", Output: []string{"y"}}
		require.True(t, onnxgomlx.IsShapeUnknown(inferEyeLikeShape(nil, emptyNode, "y", inferStatic)))
	})

	t.Run("endToEndModel", func(t *testing.T) {
		tensorInfo := func(name string, elemType protos.TensorProto_DataType, dims ...*protos.TensorShapeProto_Dimension) *protos.ValueInfoProto {
			return &protos.ValueInfoProto{
				Name: name,
				Type: &protos.TypeProto{
					Value: &protos.TypeProto_TensorType{
						TensorType: &protos.TypeProto_Tensor{
							ElemType: int32(elemType),
							Shape:    &protos.TensorShapeProto{Dim: dims},
						},
					},
				},
			}
		}
		dimParam := func(name string) *protos.TensorShapeProto_Dimension {
			return &protos.TensorShapeProto_Dimension{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: name}}
		}
		dimVal := func(v int64) *protos.TensorShapeProto_Dimension {
			return &protos.TensorShapeProto_Dimension{Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: v}}
		}

		graphProto := &protos.GraphProto{
			Name: "eyelike_e2e",
			Input: []*protos.ValueInfoProto{
				tensorInfo("x", protos.TensorProto_FLOAT, dimParam("rows"), dimParam("cols")),
			},
			Output: []*protos.ValueInfoProto{
				tensorInfo("y", protos.TensorProto_INT32, dimParam("rows"), dimParam("cols")),
				tensorInfo("eye_shape", protos.TensorProto_INT64, dimVal(2)),
			},
			Node: []*protos.NodeProto{
				{
					OpType: "EyeLike",
					Input:  []string{"x"},
					Output: []string{"eye"},
					Attribute: []*protos.AttributeProto{
						intAttr("k", 1),
						intAttr("dtype", int(protos.TensorProto_INT32)),
					},
				},
				{
					OpType: "Identity",
					Input:  []string{"eye"},
					Output: []string{"y"},
				},
				{
					OpType: "Shape",
					Input:  []string{"eye"},
					Output: []string{"eye_shape"},
				},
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

		// "eye" is an intermediate tensor without ValueInfo, so InferShapeForName exercises inferEyeLikeShape.
		require.Equal(t,
			shapes.Shape{DType: dtypes.Int32, Dimensions: []int{shapes.DynamicDim, shapes.DynamicDim}},
			m.InferShapeForName("eye"),
		)

		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))

		exec, err := model.NewExec(backend, store, func(scope *model.Scope, x *Node) (*Node, *Node) {
			outs := m.CallGraph(scope, x.Graph(), map[string]*Node{"x": x})
			return outs[0], outs[1]
		})
		require.NoError(t, err)
		defer exec.Finalize()
		exec.WithDynamicAxes([]string{"rows", "cols"})

		outs, err := exec.Call([][]float32{{0, 0, 0}, {0, 0, 0}})
		require.NoError(t, err)
		require.Len(t, outs, 2)
		require.Equal(t, dtypes.Int32, outs[0].DType())
		require.Equal(t, [][]int32{{0, 1, 0}, {0, 0, 1}}, outs[0].Value())
		require.Equal(t, []int64{2, 3}, outs[1].Value())
		outs[0].FinalizeAll()
		outs[1].FinalizeAll()

		outs2, err := exec.Call([][]float32{{0, 0}, {0, 0}, {0, 0}})
		require.NoError(t, err)
		require.Len(t, outs2, 2)
		require.Equal(t, [][]int32{{0, 1}, {0, 0}, {0, 0}}, outs2[0].Value())
		require.Equal(t, []int64{3, 2}, outs2[1].Value())
		outs2[0].FinalizeAll()
		outs2[1].FinalizeAll()
	})
}
