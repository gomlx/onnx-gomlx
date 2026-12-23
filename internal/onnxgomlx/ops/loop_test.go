// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops_test

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	_ "github.com/gomlx/onnx-gomlx/internal/onnxgomlx/all"
	"github.com/gomlx/onnx-gomlx/onnx"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
)

func parseLoopTestGraph(t *testing.T, graphProto *protos.GraphProto) *onnxgomlx.Model {
	t.Helper()
	modelProto := &protos.ModelProto{
		IrVersion:   7,
		OpsetImport: []*protos.OperatorSetIdProto{{Version: 17}},
		Graph:       graphProto,
	}
	b, err := proto.Marshal(modelProto)
	require.NoError(t, err)
	m, err := onnxgomlx.Parse(b)
	require.NoError(t, err)
	return m
}

func makeTensorValueInfo(name string, dt protos.TensorProto_DataType, dims ...int64) *protos.ValueInfoProto {
	protoDims := make([]*protos.TensorShapeProto_Dimension, len(dims))
	for i, d := range dims {
		if d < 0 {
			protoDims[i] = &protos.TensorShapeProto_Dimension{
				Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "batch"},
			}
		} else {
			protoDims[i] = &protos.TensorShapeProto_Dimension{
				Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: d},
			}
		}
	}
	return &protos.ValueInfoProto{
		Name: name,
		Type: &protos.TypeProto{
			Value: &protos.TypeProto_TensorType{
				TensorType: &protos.TypeProto_Tensor{
					ElemType: int32(dt),
					Shape:    &protos.TensorShapeProto{Dim: protoDims},
				},
			},
		},
	}
}

func makeLoopConstInt64(name string, dims []int64, vals ...int64) *protos.NodeProto {
	return &protos.NodeProto{
		OpType: "Constant",
		Output: []string{name},
		Attribute: []*protos.AttributeProto{{
			Name: "value",
			Type: protos.AttributeProto_TENSOR,
			T: &protos.TensorProto{
				DataType:  int32(protos.TensorProto_INT64),
				Dims:      dims,
				Int64Data: vals,
			},
		}},
	}
}

func makeLoopConstFloat32(name string, dims []int64, vals ...float32) *protos.NodeProto {
	return &protos.NodeProto{
		OpType: "Constant",
		Output: []string{name},
		Attribute: []*protos.AttributeProto{{
			Name: "value",
			Type: protos.AttributeProto_TENSOR,
			T: &protos.TensorProto{
				DataType:  int32(protos.TensorProto_FLOAT),
				Dims:      dims,
				FloatData: vals,
			},
		}},
	}
}

func makeLoopConstBool(name string, dims []int64, val bool) *protos.NodeProto {
	v := int32(0)
	if val {
		v = 1
	}
	return &protos.NodeProto{
		OpType: "Constant",
		Output: []string{name},
		Attribute: []*protos.AttributeProto{{
			Name: "value",
			Type: protos.AttributeProto_TENSOR,
			T: &protos.TensorProto{
				DataType:  int32(protos.TensorProto_BOOL),
				Dims:      dims,
				Int32Data: []int32{v},
			},
		}},
	}
}

func TestLoop(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	t.Run("fixed_trip_count", func(t *testing.T) {
		// Sum iteration_num for iter = 0..4: acc = acc + iter => 10.
		body := &protos.GraphProto{
			Name: "sum_iters",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("acc_in", protos.TensorProto_INT64),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("acc_out", protos.TensorProto_INT64),
			},
			Node: []*protos.NodeProto{
				{OpType: "Add", Input: []string{"acc_in", "iter"}, Output: []string{"acc_out"}},
			},
		}
		gProto := &protos.GraphProto{
			Name: "loop_fixed_trip",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("init_acc", protos.TensorProto_INT64),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("final_acc", protos.TensorProto_INT64),
			},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("trip_count", nil, 5),
				{
					OpType: "Loop",
					Input:  []string{"trip_count", "", "init_acc"},
					Output: []string{"final_acc"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, initAcc *Node) *Node {
			outs := m.CallGraph(scope, initAcc.Graph(), map[string]*Node{"init_acc": initAcc})
			return outs[0]
		})
		defer exec.Finalize()

		got := exec.MustExec1(int64(3))
		defer got.FinalizeAll()
		require.Equal(t, int64(13), got.Value())
	})

	t.Run("early_exit_condition", func(t *testing.T) {
		// Double x until x >= 20, capped at M=100: 3 -> 6 -> 12 -> 24.
		body := &protos.GraphProto{
			Name: "double_until",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("x_in", protos.TensorProto_FLOAT),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_out", protos.TensorProto_BOOL),
				makeTensorValueInfo("x_out", protos.TensorProto_FLOAT),
			},
			Node: []*protos.NodeProto{
				makeLoopConstFloat32("two", nil, 2.0),
				makeLoopConstFloat32("limit", nil, 20.0),
				{OpType: "Mul", Input: []string{"x_in", "two"}, Output: []string{"x_out"}},
				{OpType: "Less", Input: []string{"x_out", "limit"}, Output: []string{"cond_out"}},
			},
		}
		gProto := &protos.GraphProto{
			Name: "loop_early_exit",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("x0", protos.TensorProto_FLOAT),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("x_final", protos.TensorProto_FLOAT),
			},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("max_trips", nil, 100),
				makeLoopConstBool("init_cond", nil, true),
				{
					OpType: "Loop",
					Input:  []string{"max_trips", "init_cond", "x0"},
					Output: []string{"x_final"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, x0 *Node) *Node {
			return m.CallGraph(scope, x0.Graph(), map[string]*Node{"x0": x0})[0]
		})
		defer exec.Finalize()

		got := exec.MustExec1(float32(3.0))
		defer got.FinalizeAll()
		require.InDelta(t, float32(24.0), got.Value(), 1e-5)
	})

	t.Run("unbounded_while_no_trip_count", func(t *testing.T) {
		// M omitted (""); loop adds 1 until x >= 5.
		body := &protos.GraphProto{
			Name: "inc_until",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("x_in", protos.TensorProto_INT64),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_out", protos.TensorProto_BOOL),
				makeTensorValueInfo("x_out", protos.TensorProto_INT64),
			},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("one", nil, 1),
				makeLoopConstInt64("five", nil, 5),
				{OpType: "Add", Input: []string{"x_in", "one"}, Output: []string{"x_out"}},
				{OpType: "Less", Input: []string{"x_out", "five"}, Output: []string{"cond_out"}},
			},
		}
		gProto := &protos.GraphProto{
			Name: "loop_unbounded",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("x0", protos.TensorProto_INT64),
				makeTensorValueInfo("cond0", protos.TensorProto_BOOL),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("x_final", protos.TensorProto_INT64),
			},
			Node: []*protos.NodeProto{
				{
					OpType: "Loop",
					Input:  []string{"", "cond0", "x0"},
					Output: []string{"x_final"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, x0, cond0 *Node) *Node {
			return m.CallGraph(scope, x0.Graph(), map[string]*Node{"x0": x0, "cond0": cond0})[0]
		})
		defer exec.Finalize()

		got := exec.MustExec1(int64(1), true)
		defer got.FinalizeAll()
		require.Equal(t, int64(5), got.Value())

		// Initial condition false -> 0 iterations.
		gotZero := exec.MustExec1(int64(1), false)
		defer gotZero.FinalizeAll()
		require.Equal(t, int64(1), gotZero.Value())
	})

	t.Run("runtime_trip_count", func(t *testing.T) {
		body := &protos.GraphProto{
			Name: "add_ten",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("acc_in", protos.TensorProto_INT64),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("acc_out", protos.TensorProto_INT64),
			},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("ten", nil, 10),
				{OpType: "Add", Input: []string{"acc_in", "ten"}, Output: []string{"acc_out"}},
			},
		}
		gProto := &protos.GraphProto{
			Name: "loop_runtime_m",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("M", protos.TensorProto_INT64),
				makeTensorValueInfo("acc0", protos.TensorProto_INT64),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("acc_final", protos.TensorProto_INT64),
			},
			Node: []*protos.NodeProto{
				{
					OpType: "Loop",
					Input:  []string{"M", "", "acc0"},
					Output: []string{"acc_final"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, mNode, acc0 *Node) *Node {
			return m.CallGraph(scope, mNode.Graph(), map[string]*Node{"M": mNode, "acc0": acc0})[0]
		})
		defer exec.Finalize()

		for _, tc := range []struct{ trips, want int64 }{
			{0, 7},
			{1, 17},
			{4, 47},
		} {
			got := exec.MustExec1(tc.trips, int64(7))
			require.Equal(t, tc.want, got.Value())
			got.FinalizeAll()
		}
	})

	t.Run("multiple_carried_and_unused_output0", func(t *testing.T) {
		// Two carried tensors [2, 2]; first output is omitted ("") in Loop.Output.
		body := &protos.GraphProto{
			Name: "two_carried",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("a_in", protos.TensorProto_FLOAT, 2, 2),
				makeTensorValueInfo("b_in", protos.TensorProto_FLOAT, 2, 2),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("a_out", protos.TensorProto_FLOAT, 2, 2),
				makeTensorValueInfo("b_out", protos.TensorProto_FLOAT, 2, 2),
			},
			Node: []*protos.NodeProto{
				makeLoopConstFloat32("one", nil, 1.0),
				{OpType: "Add", Input: []string{"a_in", "one"}, Output: []string{"a_out"}},
				{OpType: "Add", Input: []string{"b_in", "a_out"}, Output: []string{"b_out"}},
			},
		}
		gProto := &protos.GraphProto{
			Name: "loop_unused_out0",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("a0", protos.TensorProto_FLOAT, 2, 2),
				makeTensorValueInfo("b0", protos.TensorProto_FLOAT, 2, 2),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("b_final", protos.TensorProto_FLOAT, 2, 2),
			},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("trips", nil, 3),
				{
					OpType: "Loop",
					Input:  []string{"trips", "", "a0", "b0"},
					Output: []string{"", "b_final"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, a0, b0 *Node) *Node {
			return m.CallGraph(scope, a0.Graph(), map[string]*Node{"a0": a0, "b0": b0})[0]
		})
		defer exec.Finalize()

		// a0=0 -> a becomes 1, 2, 3 -> b accumulates 1+2+3 = 6.
		got := exec.MustExec1([][]float32{{0, 0}, {0, 0}}, [][]float32{{0, 1}, {2, 3}})
		defer got.FinalizeAll()
		require.Equal(t, [][]float32{{6, 7}, {8, 9}}, got.Value())
	})

	t.Run("outer_captures_variables_and_nodes", func(t *testing.T) {
		// Loop body captures:
		// 1. Model-level initializer "scale_w" (must remain a GoMLX variable, not copied as Const,
		//    and must survive FreeUnusedVariables).
		// 2. Outer main-graph node "outer_bias" not consumed outside the Loop.
		body := &protos.GraphProto{
			Name: "outer_capture_body",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("h_in", protos.TensorProto_FLOAT, 2),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("h_out", protos.TensorProto_FLOAT, 2),
			},
			Node: []*protos.NodeProto{
				{OpType: "Mul", Input: []string{"h_in", "scale_w"}, Output: []string{"scaled"}},
				{OpType: "Add", Input: []string{"scaled", "outer_bias"}, Output: []string{"h_out"}},
			},
		}
		gProto := &protos.GraphProto{
			Name: "loop_outer_captures",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("h0", protos.TensorProto_FLOAT, 2),
				makeTensorValueInfo("bias_in", protos.TensorProto_FLOAT, 2),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("h_final", protos.TensorProto_FLOAT, 2),
			},
			Initializer: []*protos.TensorProto{
				{Name: "scale_w", DataType: int32(protos.TensorProto_FLOAT), Dims: []int64{2}, FloatData: []float32{2.0, 2.0}},
				{Name: "unused_w", DataType: int32(protos.TensorProto_FLOAT), Dims: []int64{2}, FloatData: []float32{99.0, 99.0}},
			},
			Node: []*protos.NodeProto{
				makeLoopConstFloat32("bias_shift", []int64{2}, 1.0, 2.0),
				{OpType: "Add", Input: []string{"bias_in", "bias_shift"}, Output: []string{"outer_bias"}},
				makeLoopConstInt64("trips", nil, 2),
				{
					OpType: "Loop",
					Input:  []string{"trips", "", "h0"},
					Output: []string{"h_final"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		// FreeUnusedVariables must keep scale_w (used inside Loop body) and drop unused_w.
		m.FreeUnusedVariables()
		_, hasScale := m.VariableNameToValue["scale_w"]
		_, hasUnused := m.VariableNameToValue["unused_w"]
		require.True(t, hasScale, "scale_w referenced in Loop body should be kept")
		require.False(t, hasUnused, "unused_w should be removed")

		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, h0, biasIn *Node) *Node {
			return m.CallGraph(scope, h0.Graph(), map[string]*Node{"h0": h0, "bias_in": biasIn})[0]
		})
		defer exec.Finalize()

		// outer_bias = [0, 0] + [1, 2] = [1, 2]
		// iter 0: [1, 1]*2 + [1, 2] = [3, 4]
		// iter 1: [3, 4]*2 + [1, 2] = [7, 10]
		got := exec.MustExec1([]float32{1, 1}, []float32{0, 0})
		require.Equal(t, []float32{7, 10}, got.Value())
		got.FinalizeAll()

		// Update scale_w in store to [3, 3] and re-run: proves scale_w is captured as a live variable.
		v := store.RootScope().At(onnx.ModelScope).GetVariable("scale_w")
		require.NotNil(t, v)
		require.NoError(t, v.SetValue(tensors.FromValue([]float32{3, 3})))

		// iter 0: [1, 1]*3 + [1, 2] = [4, 5]
		// iter 1: [4, 5]*3 + [1, 2] = [13, 17]
		got2 := exec.MustExec1([]float32{1, 1}, []float32{0, 0})
		defer got2.FinalizeAll()
		require.Equal(t, []float32{13, 17}, got2.Value())
	})

	t.Run("scan_outputs_full_trip", func(t *testing.T) {
		// M=4, cond=true. Carried acc [2], scan outputs: scalar iter_f and vector acc_out (no ValueInfoProto shape on acc_scan).
		body := &protos.GraphProto{
			Name: "scan_full",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("acc_in", protos.TensorProto_FLOAT, 2),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("acc_out", protos.TensorProto_FLOAT, 2),
				makeTensorValueInfo("iter_out", protos.TensorProto_INT64),
				{Name: "acc_out"}, // Intentionally omit Type/Shape to test symbolic shape probing.
			},
			Node: []*protos.NodeProto{
				makeLoopConstFloat32("step", []int64{2}, 1.0, 2.0),
				{OpType: "Add", Input: []string{"acc_in", "step"}, Output: []string{"acc_out"}},
				{OpType: "Identity", Input: []string{"iter"}, Output: []string{"iter_out"}},
			},
		}
		gProto := &protos.GraphProto{
			Name: "loop_scan_full",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("acc0", protos.TensorProto_FLOAT, 2),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("acc_final", protos.TensorProto_FLOAT, 2),
				makeTensorValueInfo("iters_scan", protos.TensorProto_INT64, 4),
				makeTensorValueInfo("acc_scan", protos.TensorProto_FLOAT, 4, 2),
			},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("trips", nil, 4),
				{
					OpType: "Loop",
					Input:  []string{"trips", "", "acc0"},
					Output: []string{"acc_final", "iters_scan", "acc_scan"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, acc0 *Node) []*Node {
			outs := m.CallGraph(scope, acc0.Graph(), map[string]*Node{"acc0": acc0})
			require.False(t, outs[1].Shape().IsDynamic())
			require.False(t, outs[2].Shape().IsDynamic())
			return outs
		})
		defer exec.Finalize()

		outs := exec.MustExec([]float32{0, 0})
		for _, o := range outs {
			defer o.FinalizeAll()
		}
		require.Equal(t, []float32{4, 8}, outs[0].Value())
		require.Equal(t, []int64{0, 1, 2, 3}, outs[1].Value())
		require.Equal(t, [][]float32{{1, 2}, {2, 4}, {3, 6}, {4, 8}}, outs[2].Value())
	})

	t.Run("scan_outputs_early_exit", func(t *testing.T) {
		// M=10, stops when iter+1 >= stop_at; scan output trimmed to [stop_at, 2].
		body := &protos.GraphProto{
			Name: "scan_early",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("acc_in", protos.TensorProto_FLOAT, 2),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_out", protos.TensorProto_BOOL),
				makeTensorValueInfo("acc_out", protos.TensorProto_FLOAT, 2),
				makeTensorValueInfo("acc_out", protos.TensorProto_FLOAT, 2),
			},
			Node: []*protos.NodeProto{
				makeLoopConstFloat32("step", []int64{2}, 1.0, 10.0),
				makeLoopConstInt64("one", nil, 1),
				{OpType: "Add", Input: []string{"acc_in", "step"}, Output: []string{"acc_out"}},
				{OpType: "Add", Input: []string{"iter", "one"}, Output: []string{"next_iter"}},
				{OpType: "Less", Input: []string{"next_iter", "stop_at"}, Output: []string{"cond_out"}},
			},
		}
		gProto := &protos.GraphProto{
			Name: "loop_scan_early",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("acc0", protos.TensorProto_FLOAT, 2),
				makeTensorValueInfo("stop_at", protos.TensorProto_INT64),
				makeTensorValueInfo("cond0", protos.TensorProto_BOOL),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("acc_final", protos.TensorProto_FLOAT, 2),
				makeTensorValueInfo("acc_scan", protos.TensorProto_FLOAT, -1, 2),
			},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("max_trips", nil, 10),
				{
					OpType: "Loop",
					Input:  []string{"max_trips", "cond0", "acc0"},
					Output: []string{"acc_final", "acc_scan"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, acc0, stopAt, cond0 *Node) []*Node {
			return m.CallGraph(scope, acc0.Graph(), map[string]*Node{
				"acc0": acc0, "stop_at": stopAt, "cond0": cond0,
			})
		})
		defer exec.Finalize()

		outs := exec.MustExec([]float32{0, 0}, int64(3), true)
		require.Equal(t, []float32{3, 30}, outs[0].Value())
		require.Equal(t, [][]float32{{1, 10}, {2, 20}, {3, 30}}, outs[1].Value())
		for _, o := range outs {
			o.FinalizeAll()
		}

		// Zero iterations via cond0=false -> scan output shape [0, 2].
		outsZero := exec.MustExec([]float32{5, 6}, int64(3), false)
		require.Equal(t, []float32{5, 6}, outsZero[0].Value())
		require.Equal(t, []int{0, 2}, outsZero[1].Shape().Dimensions)
		for _, o := range outsZero {
			o.FinalizeAll()
		}
	})

	t.Run("zero_trips_static_M_and_cond", func(t *testing.T) {
		body := &protos.GraphProto{
			Name: "unused_body",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("x_in", protos.TensorProto_FLOAT, 2),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("x_in", protos.TensorProto_FLOAT, 2),
				makeTensorValueInfo("x_in", protos.TensorProto_FLOAT, 2),
			},
		}
		for _, tc := range []struct {
			name  string
			trips int64
			cond  bool
		}{
			{"M_zero", 0, true},
			{"cond_false", 5, false},
		} {
			t.Run(tc.name, func(t *testing.T) {
				gProto := &protos.GraphProto{
					Name: "loop_zero_static",
					Input: []*protos.ValueInfoProto{
						makeTensorValueInfo("x0", protos.TensorProto_FLOAT, 2),
					},
					Output: []*protos.ValueInfoProto{
						makeTensorValueInfo("x_final", protos.TensorProto_FLOAT, 2),
						makeTensorValueInfo("x_scan", protos.TensorProto_FLOAT, 0, 2),
					},
					Node: []*protos.NodeProto{
						makeLoopConstInt64("trips", nil, tc.trips),
						makeLoopConstBool("cond0", nil, tc.cond),
						{
							OpType: "Loop",
							Input:  []string{"trips", "cond0", "x0"},
							Output: []string{"x_final", "x_scan"},
							Attribute: []*protos.AttributeProto{
								{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
							},
						},
					},
				}
				m := parseLoopTestGraph(t, gProto)
				defer func() { _ = m.Close() }()

				store := model.NewStore()
				exec := model.MustNewExec(backend, store, func(scope *model.Scope, x0 *Node) []*Node {
					return m.CallGraph(scope, x0.Graph(), map[string]*Node{"x0": x0})
				})
				defer exec.Finalize()

				outs := exec.MustExec([]float32{4, 5})
				defer outs[0].FinalizeAll()
				defer outs[1].FinalizeAll()
				require.Equal(t, []float32{4, 5}, outs[0].Value())
				require.Equal(t, []int{0, 2}, outs[1].Shape().Dimensions)
			})
		}
	})

	t.Run("scan_outputs_with_dynamic_batch", func(t *testing.T) {
		body := &protos.GraphProto{
			Name: "scan_dyn_batch",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("x_in", protos.TensorProto_FLOAT, -1, 2),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("x_out", protos.TensorProto_FLOAT, -1, 2),
				makeTensorValueInfo("x_out", protos.TensorProto_FLOAT, -1, 2),
			},
			Node: []*protos.NodeProto{
				makeLoopConstFloat32("one", nil, 1.0),
				{OpType: "Add", Input: []string{"x_in", "one"}, Output: []string{"x_out"}},
			},
		}
		gProto := &protos.GraphProto{
			Name: "loop_dyn_batch",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("x0", protos.TensorProto_FLOAT, -1, 2),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("x_final", protos.TensorProto_FLOAT, -1, 2),
				makeTensorValueInfo("x_scan", protos.TensorProto_FLOAT, 2, -1, 2),
			},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("trips", nil, 2),
				{
					OpType: "Loop",
					Input:  []string{"trips", "", "x0"},
					Output: []string{"x_final", "x_scan"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, x0 *Node) []*Node {
			return m.CallGraph(scope, x0.Graph(), map[string]*Node{"x0": x0})
		}).WithDynamicAxes([]string{"batch", ""})
		defer exec.Finalize()

		outs1 := exec.MustExec([][]float32{{1, 2}})
		require.Equal(t, [][]float32{{3, 4}}, outs1[0].Value())
		require.Equal(t, [][][]float32{{{2, 3}}, {{3, 4}}}, outs1[1].Value())
		outs1[0].FinalizeAll()
		outs1[1].FinalizeAll()

		outs2 := exec.MustExec([][]float32{{1, 2}, {10, 20}})
		require.Equal(t, [][]float32{{3, 4}, {12, 22}}, outs2[0].Value())
		require.Equal(t, [][][]float32{{{2, 3}, {11, 21}}, {{3, 4}, {12, 22}}}, outs2[1].Value())
		outs2[0].FinalizeAll()
		outs2[1].FinalizeAll()
	})

	t.Run("rank1_scalar_loop_inputs", func(t *testing.T) {
		// Paddle-style: M and cond passed as [1] tensors, body declares iter/cond as [1].
		body := &protos.GraphProto{
			Name: "rank1_scalars",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64, 1),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL, 1),
				makeTensorValueInfo("acc_in", protos.TensorProto_INT64, 1),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL, 1),
				makeTensorValueInfo("acc_out", protos.TensorProto_INT64, 1),
			},
			Node: []*protos.NodeProto{
				{OpType: "Add", Input: []string{"acc_in", "iter"}, Output: []string{"acc_out"}},
			},
		}
		gProto := &protos.GraphProto{
			Name: "loop_rank1",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("acc0", protos.TensorProto_INT64, 1),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("acc_final", protos.TensorProto_INT64, 1),
			},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("trips", []int64{1}, 4),
				makeLoopConstBool("cond0", []int64{1}, true),
				{
					OpType: "Loop",
					Input:  []string{"trips", "cond0", "acc0"},
					Output: []string{"acc_final"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, acc0 *Node) *Node {
			return m.CallGraph(scope, acc0.Graph(), map[string]*Node{"acc0": acc0})[0]
		})
		defer exec.Finalize()

		// 0 + 1 + 2 + 3 = 6
		got := exec.MustExec1([]int64{10})
		defer got.FinalizeAll()
		require.Equal(t, []int64{16}, got.Value())
	})

	t.Run("nested_if_inside_loop_with_outer_capture", func(t *testing.T) {
		thenBranch := &protos.GraphProto{
			Name:   "then",
			Output: []*protos.ValueInfoProto{makeTensorValueInfo("res", protos.TensorProto_FLOAT)},
			Node: []*protos.NodeProto{
				{OpType: "Add", Input: []string{"acc_in", "outer_delta"}, Output: []string{"res"}},
			},
		}
		elseBranch := &protos.GraphProto{
			Name:   "else",
			Output: []*protos.ValueInfoProto{makeTensorValueInfo("res", protos.TensorProto_FLOAT)},
			Node: []*protos.NodeProto{
				{OpType: "Sub", Input: []string{"acc_in", "outer_delta"}, Output: []string{"res"}},
			},
		}
		body := &protos.GraphProto{
			Name: "loop_with_if",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("acc_in", protos.TensorProto_FLOAT),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("acc_out", protos.TensorProto_FLOAT),
			},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("two", nil, 2),
				{OpType: "Less", Input: []string{"iter", "two"}, Output: []string{"is_early"}},
				{
					OpType: "If",
					Input:  []string{"is_early"},
					Output: []string{"acc_out"},
					Attribute: []*protos.AttributeProto{
						{Name: "then_branch", Type: protos.AttributeProto_GRAPH, G: thenBranch},
						{Name: "else_branch", Type: protos.AttributeProto_GRAPH, G: elseBranch},
					},
				},
			},
		}
		gProto := &protos.GraphProto{
			Name: "nested_if_in_loop",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("acc0", protos.TensorProto_FLOAT),
				makeTensorValueInfo("delta_in", protos.TensorProto_FLOAT),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("acc_final", protos.TensorProto_FLOAT),
			},
			Node: []*protos.NodeProto{
				makeLoopConstFloat32("scale", nil, 2.0),
				{OpType: "Mul", Input: []string{"delta_in", "scale"}, Output: []string{"outer_delta"}},
				makeLoopConstInt64("trips", nil, 3),
				{
					OpType: "Loop",
					Input:  []string{"trips", "", "acc0"},
					Output: []string{"acc_final"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, acc0, deltaIn *Node) *Node {
			return m.CallGraph(scope, acc0.Graph(), map[string]*Node{"acc0": acc0, "delta_in": deltaIn})[0]
		})
		defer exec.Finalize()

		// outer_delta = 5*2 = 10.
		// iter 0 (<2): +10; iter 1 (<2): +10; iter 2 (>=2): -10 => acc0 + 10.
		got := exec.MustExec1(float32(1), float32(5))
		defer got.FinalizeAll()
		require.InDelta(t, float32(11), got.Value(), 1e-5)
	})

	t.Run("growing_1d_history", func(t *testing.T) {
		body := &protos.GraphProto{
			Name: "grow_history",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("hist_in", protos.TensorProto_INT64, -1),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("hist_out", protos.TensorProto_INT64, -1),
			},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("tok", []int64{1}, 7),
				{
					OpType: "Concat",
					Input:  []string{"hist_in", "tok"},
					Output: []string{"hist_out"},
					Attribute: []*protos.AttributeProto{
						{Name: "axis", Type: protos.AttributeProto_INT, I: 0},
					},
				},
			},
		}
		gProto := &protos.GraphProto{
			Name: "loop_growing",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("trips", protos.TensorProto_INT64),
				makeTensorValueInfo("hist0", protos.TensorProto_INT64, 1),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("hist_final", protos.TensorProto_INT64, -1),
			},
			Node: []*protos.NodeProto{
				{
					OpType: "Loop",
					Input:  []string{"trips", "", "hist0"},
					Output: []string{"hist_final"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, trips, hist0 *Node) *Node {
			return m.CallGraph(scope, hist0.Graph(), map[string]*Node{"trips": trips, "hist0": hist0})[0]
		})
		defer exec.Finalize()

		got0 := exec.MustExec1(int64(0), []int64{1})
		require.Equal(t, []int64{1}, got0.Value())
		got0.FinalizeAll()

		got3 := exec.MustExec1(int64(3), []int64{1})
		require.Equal(t, []int64{1, 7, 7, 7}, got3.Value())
		got3.FinalizeAll()
	})

	t.Run("growing_kv_cache_from_zero_with_dynamic_batch", func(t *testing.T) {
		// Simulates autoregressive decoder (like PP-FormulaNet_plus-M):
		// K and V caches start empty [batch, 2, 0, 3] and grow by +1 on axis 2 each step,
		// sharing symbolic dim "past" -> "next_past".
		makeDynSymVI := func(name string, dt protos.TensorProto_DataType, dims ...any) *protos.ValueInfoProto {
			protoDims := make([]*protos.TensorShapeProto_Dimension, len(dims))
			for i, d := range dims {
				switch v := d.(type) {
				case int64:
					protoDims[i] = &protos.TensorShapeProto_Dimension{
						Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: v},
					}
				case string:
					protoDims[i] = &protos.TensorShapeProto_Dimension{
						Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: v},
					}
				}
			}
			return &protos.ValueInfoProto{
				Name: name,
				Type: &protos.TypeProto{
					Value: &protos.TypeProto_TensorType{
						TensorType: &protos.TypeProto_Tensor{
							ElemType: int32(dt),
							Shape:    &protos.TensorShapeProto{Dim: protoDims},
						},
					},
				},
			}
		}

		body := &protos.GraphProto{
			Name: "grow_kv",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeDynSymVI("k_in", protos.TensorProto_FLOAT, "batch", int64(2), "past", int64(3)),
				makeDynSymVI("v_in", protos.TensorProto_FLOAT, "batch", int64(2), "past", int64(3)),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeDynSymVI("k_out", protos.TensorProto_FLOAT, "batch", int64(2), "next_past", int64(3)),
				makeDynSymVI("v_out", protos.TensorProto_FLOAT, "batch", int64(2), "next_past", int64(3)),
			},
			Node: []*protos.NodeProto{
				{
					OpType: "Concat",
					Input:  []string{"k_in", "step_kv"},
					Output: []string{"k_out"},
					Attribute: []*protos.AttributeProto{
						{Name: "axis", Type: protos.AttributeProto_INT, I: 2},
					},
				},
				{
					OpType: "Concat",
					Input:  []string{"v_in", "step_kv"},
					Output: []string{"v_out"},
					Attribute: []*protos.AttributeProto{
						{Name: "axis", Type: protos.AttributeProto_INT, I: 2},
					},
				},
			},
		}
		gProto := &protos.GraphProto{
			Name: "loop_growing_kv",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("trips", protos.TensorProto_INT64),
				makeDynSymVI("step_kv", protos.TensorProto_FLOAT, "batch", int64(2), int64(1), int64(3)),
				makeDynSymVI("empty_kv", protos.TensorProto_FLOAT, "batch", int64(2), int64(0), int64(3)),
			},
			Output: []*protos.ValueInfoProto{
				makeDynSymVI("k_final", protos.TensorProto_FLOAT, "batch", int64(2), "out_len", int64(3)),
				makeDynSymVI("v_final", protos.TensorProto_FLOAT, "batch", int64(2), "out_len", int64(3)),
			},
			Node: []*protos.NodeProto{
				{
					OpType: "Loop",
					Input:  []string{"trips", "", "empty_kv", "empty_kv"},
					Output: []string{"k_final", "v_final"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, trips, stepKV, emptyKV *Node) []*Node {
			return m.CallGraph(scope, stepKV.Graph(), map[string]*Node{
				"trips": trips, "step_kv": stepKV, "empty_kv": emptyKV,
			})
		}).WithDynamicAxes(nil, []string{"batch", "", "", ""}, []string{"batch", "", "", ""})
		defer exec.Finalize()

		for _, tc := range []struct {
			batch int
			steps int64
		}{
			{batch: 1, steps: 0},
			{batch: 1, steps: 3},
			{batch: 2, steps: 2},
		} {
			stepData := make([]float32, tc.batch*2*1*3)
			for i := range stepData {
				stepData[i] = float32(i + 1)
			}
			stepT := tensors.FromFlatDataAndDimensions(stepData, tc.batch, 2, 1, 3)
			emptyT := tensors.FromFlatDataAndDimensions([]float32{}, tc.batch, 2, 0, 3)
			outs := exec.MustExec(tc.steps, stepT, emptyT)
			stepT.FinalizeAll()
			emptyT.FinalizeAll()
			require.Equal(t, []int{tc.batch, 2, int(tc.steps), 3}, outs[0].Shape().Dimensions)
			require.Equal(t, []int{tc.batch, 2, int(tc.steps), 3}, outs[1].Shape().Dimensions)
			outs[0].FinalizeAll()
			outs[1].FinalizeAll()
		}
	})

	t.Run("question_mark_dim_param_independent_carried", func(t *testing.T) {
		// Two loop-carried tensors both start empty [0] and declare dim_param "?" in bodyGraph.Input,
		// but grow at different rates (+1 vs +2 per iteration). Because "?" is an unknown-dimension
		// wildcard rather than a symbolic tie, resolveLoopVaryingParamShapes must assign them
		// distinct generated axis names instead of tying them together.
		makeQmarkVI := func(name string, dt protos.TensorProto_DataType) *protos.ValueInfoProto {
			return &protos.ValueInfoProto{
				Name: name,
				Type: &protos.TypeProto{
					Value: &protos.TypeProto_TensorType{
						TensorType: &protos.TypeProto_Tensor{
							ElemType: int32(dt),
							Shape: &protos.TensorShapeProto{
								Dim: []*protos.TensorShapeProto_Dimension{
									{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: "?"}},
								},
							},
						},
					},
				},
			}
		}

		body := &protos.GraphProto{
			Name: "grow_independent_qmark",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeQmarkVI("a_in", protos.TensorProto_FLOAT),
				makeQmarkVI("b_in", protos.TensorProto_FLOAT),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeQmarkVI("a_out", protos.TensorProto_FLOAT),
				makeQmarkVI("b_out", protos.TensorProto_FLOAT),
			},
			Node: []*protos.NodeProto{
				{
					OpType: "Concat",
					Input:  []string{"a_in", "one"},
					Output: []string{"a_out"},
					Attribute: []*protos.AttributeProto{
						{Name: "axis", Type: protos.AttributeProto_INT, I: 0},
					},
				},
				{
					OpType: "Concat",
					Input:  []string{"b_in", "two"},
					Output: []string{"b_out"},
					Attribute: []*protos.AttributeProto{
						{Name: "axis", Type: protos.AttributeProto_INT, I: 0},
					},
				},
			},
		}
		gProto := &protos.GraphProto{
			Name: "loop_qmark_independent",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("trips", protos.TensorProto_INT64),
				makeTensorValueInfo("one", protos.TensorProto_FLOAT, 1),
				makeTensorValueInfo("two", protos.TensorProto_FLOAT, 2),
				makeTensorValueInfo("empty", protos.TensorProto_FLOAT, 0),
			},
			Output: []*protos.ValueInfoProto{
				makeQmarkVI("a_final", protos.TensorProto_FLOAT),
				makeQmarkVI("b_final", protos.TensorProto_FLOAT),
			},
			Node: []*protos.NodeProto{
				{
					OpType: "Loop",
					Input:  []string{"trips", "", "empty", "empty"},
					Output: []string{"a_final", "b_final"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		var outAxis0, outAxis1 string
		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, trips, one, two, empty *Node) []*Node {
			outs := m.CallGraph(scope, one.Graph(), map[string]*Node{
				"trips": trips, "one": one, "two": two, "empty": empty,
			})
			outAxis0 = outs[0].Shape().AxisName(0)
			outAxis1 = outs[1].Shape().AxisName(0)
			return outs
		})
		defer exec.Finalize()

		for _, steps := range []int64{0, 1, 3} {
			oneT := tensors.FromFlatDataAndDimensions([]float32{1}, 1)
			twoT := tensors.FromFlatDataAndDimensions([]float32{2, 3}, 2)
			emptyT := tensors.FromFlatDataAndDimensions([]float32{}, 0)
			outs := exec.MustExec(steps, oneT, twoT, emptyT)
			oneT.FinalizeAll()
			twoT.FinalizeAll()
			emptyT.FinalizeAll()
			require.Equal(t, []int{int(steps)}, outs[0].Shape().Dimensions)
			require.Equal(t, []int{int(2 * steps)}, outs[1].Shape().Dimensions)
			outs[0].FinalizeAll()
			outs[1].FinalizeAll()
		}
		require.True(t, shapes.IsGeneratedAxisName(outAxis0))
		require.True(t, shapes.IsGeneratedAxisName(outAxis1))
		require.NotEqual(t, outAxis0, outAxis1)
	})

	t.Run("unbounded_and_runtime_M_scan_outputs", func(t *testing.T) {
		// M omitted (""); stops when iter+1 >= stop_at; scan output accumulates dynamically via Concat.
		body := &protos.GraphProto{
			Name: "unbounded_scan",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("acc_in", protos.TensorProto_FLOAT, 2),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_out", protos.TensorProto_BOOL),
				makeTensorValueInfo("acc_out", protos.TensorProto_FLOAT, 2),
				makeTensorValueInfo("acc_out", protos.TensorProto_FLOAT, 2),
			},
			Node: []*protos.NodeProto{
				makeLoopConstFloat32("step", []int64{2}, 1.0, 10.0),
				makeLoopConstInt64("one", nil, 1),
				{OpType: "Add", Input: []string{"acc_in", "step"}, Output: []string{"acc_out"}},
				{OpType: "Add", Input: []string{"iter", "one"}, Output: []string{"next_iter"}},
				{OpType: "Less", Input: []string{"next_iter", "stop_at"}, Output: []string{"cond_out"}},
			},
		}
		gProto := &protos.GraphProto{
			Name: "loop_unbounded_scan",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("acc0", protos.TensorProto_FLOAT, 2),
				makeTensorValueInfo("stop_at", protos.TensorProto_INT64),
				makeTensorValueInfo("cond0", protos.TensorProto_BOOL),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("acc_final", protos.TensorProto_FLOAT, 2),
				makeTensorValueInfo("acc_scan", protos.TensorProto_FLOAT, -1, 2),
			},
			Node: []*protos.NodeProto{
				{
					OpType: "Loop",
					Input:  []string{"", "cond0", "acc0"},
					Output: []string{"acc_final", "acc_scan"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, acc0, stopAt, cond0 *Node) []*Node {
			return m.CallGraph(scope, acc0.Graph(), map[string]*Node{
				"acc0": acc0, "stop_at": stopAt, "cond0": cond0,
			})
		})
		defer exec.Finalize()

		outs := exec.MustExec([]float32{0, 0}, int64(3), true)
		require.Equal(t, []float32{3, 30}, outs[0].Value())
		require.Equal(t, [][]float32{{1, 10}, {2, 20}, {3, 30}}, outs[1].Value())
		outs[0].FinalizeAll()
		outs[1].FinalizeAll()

		outsZero := exec.MustExec([]float32{5, 6}, int64(3), false)
		require.Equal(t, []float32{5, 6}, outsZero[0].Value())
		require.Equal(t, []int{0, 2}, outsZero[1].Shape().Dimensions)
		outsZero[0].FinalizeAll()
		outsZero[1].FinalizeAll()
	})

	t.Run("pure_scan_no_carried_deps", func(t *testing.T) {
		// N=0 carried deps, K=1 scan output: returns [0, 1, 2, 3].
		body := &protos.GraphProto{
			Name: "pure_scan",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("iter_copy", protos.TensorProto_INT64),
			},
			Node: []*protos.NodeProto{
				{OpType: "Identity", Input: []string{"iter"}, Output: []string{"iter_copy"}},
			},
		}
		gProto := &protos.GraphProto{
			Name:   "loop_pure_scan",
			Input:  []*protos.ValueInfoProto{makeTensorValueInfo("dummy", protos.TensorProto_FLOAT)},
			Output: []*protos.ValueInfoProto{makeTensorValueInfo("iters", protos.TensorProto_INT64, 4)},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("trips", nil, 4),
				{
					OpType: "Loop",
					Input:  []string{"trips", ""},
					Output: []string{"iters"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, dummy *Node) *Node {
			return m.CallGraph(scope, dummy.Graph(), map[string]*Node{"dummy": dummy})[0]
		})
		defer exec.Finalize()

		got := exec.MustExec1(float32(0))
		defer got.FinalizeAll()
		require.Equal(t, []int64{0, 1, 2, 3}, got.Value())
	})

	t.Run("shape_op_and_shadowed_initializer_in_body", func(t *testing.T) {
		// Body uses Shape(x_in) -> Reshape and defines a local initializer "k" shadowing
		// the outer initializer "k" (outer k=100, inner k=2). After the Loop, outer "k"
		// must still be 100.
		body := &protos.GraphProto{
			Name: "shape_and_shadow",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("x_in", protos.TensorProto_FLOAT, 2, 3),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("x_out", protos.TensorProto_FLOAT, 2, 3),
			},
			Initializer: []*protos.TensorProto{
				{Name: "k", DataType: int32(protos.TensorProto_FLOAT), FloatData: []float32{2.0}},
			},
			Node: []*protos.NodeProto{
				{OpType: "Shape", Input: []string{"x_in"}, Output: []string{"x_shape"}},
				makeLoopConstInt64("flat_shape", []int64{1}, 6),
				{OpType: "Reshape", Input: []string{"x_in", "flat_shape"}, Output: []string{"flat"}},
				{OpType: "Add", Input: []string{"flat", "k"}, Output: []string{"flat_plus"}},
				{OpType: "Reshape", Input: []string{"flat_plus", "x_shape"}, Output: []string{"x_out"}},
			},
		}
		gProto := &protos.GraphProto{
			Name:   "loop_shadow_and_shape",
			Input:  []*protos.ValueInfoProto{makeTensorValueInfo("x0", protos.TensorProto_FLOAT, 2, 3)},
			Output: []*protos.ValueInfoProto{makeTensorValueInfo("out", protos.TensorProto_FLOAT, 2, 3)},
			Initializer: []*protos.TensorProto{
				{Name: "k", DataType: int32(protos.TensorProto_FLOAT), FloatData: []float32{100.0}},
			},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("trips", nil, 3),
				{
					OpType: "Loop",
					Input:  []string{"trips", "", "x0"},
					Output: []string{"loop_out"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
				{OpType: "Add", Input: []string{"loop_out", "k"}, Output: []string{"out"}},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		require.NoError(t, m.VariablesToScope(store.RootScope()))
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, x0 *Node) *Node {
			return m.CallGraph(scope, x0.Graph(), map[string]*Node{"x0": x0})[0]
		})
		defer exec.Finalize()

		// 3 iterations of +2 (= +6), then outer +100 (= +106).
		got := exec.MustExec1([][]float32{{1, 2, 3}, {4, 5, 6}})
		defer got.FinalizeAll()
		require.Equal(t, [][]float32{{107, 108, 109}, {110, 111, 112}}, got.Value())
	})

	t.Run("paddle_write_only_placeholder_and_scalar_rank_alignment", func(t *testing.T) {
		// Reproduces two paddle2onnx patterns from SLANet-plus:
		// 1. Write-only loop-carried dependency ("scratch_in") starts as a dummy scalar 0
		//    constant, is never read inside the body, and exits as a fixed-shape [2, 3] tensor.
		// 2. Carried scalar bool ("flag_in") enters as scalar () and exits as [1] via Add with [0]
		//    and an If whose else_branch returns [1] while declaring scalar ().
		thenBranch := &protos.GraphProto{
			Name:   "then_scalar",
			Output: []*protos.ValueInfoProto{makeTensorValueInfo("t_out", protos.TensorProto_BOOL)},
			Node:   []*protos.NodeProto{makeLoopConstBool("t_out", nil, true)},
		}
		elseBranch := &protos.GraphProto{
			Name:   "else_rank1_decl_scalar",
			Output: []*protos.ValueInfoProto{makeTensorValueInfo("e_out", protos.TensorProto_BOOL)},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("zero_1d", []int64{1}, 0),
				{
					OpType: "Cast", Input: []string{"flag_in"}, Output: []string{"flag_i64"},
					Attribute: []*protos.AttributeProto{{Name: "to", Type: protos.AttributeProto_INT, I: int64(protos.TensorProto_INT64)}},
				},
				{OpType: "Add", Input: []string{"flag_i64", "zero_1d"}, Output: []string{"flag_plus0"}},
				{
					OpType: "Cast", Input: []string{"flag_plus0"}, Output: []string{"e_out"},
					Attribute: []*protos.AttributeProto{{Name: "to", Type: protos.AttributeProto_INT, I: int64(protos.TensorProto_BOOL)}},
				},
			},
		}
		body := &protos.GraphProto{
			Name: "paddle_placeholder_body",
			Input: []*protos.ValueInfoProto{
				makeTensorValueInfo("iter", protos.TensorProto_INT64),
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("acc_in", protos.TensorProto_FLOAT, 2, 3),
				makeTensorValueInfo("scratch_in", protos.TensorProto_FLOAT, 2, 3),
				makeTensorValueInfo("flag_in", protos.TensorProto_BOOL),
			},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("cond_in", protos.TensorProto_BOOL),
				makeTensorValueInfo("acc_out", protos.TensorProto_FLOAT, 2, 3),
				makeTensorValueInfo("scratch_out", protos.TensorProto_FLOAT, 2, 3),
				makeTensorValueInfo("flag_out", protos.TensorProto_BOOL),
			},
			Node: []*protos.NodeProto{
				makeLoopConstFloat32("one", nil, 1.0),
				{OpType: "Add", Input: []string{"acc_in", "one"}, Output: []string{"acc_out"}},
				{OpType: "Add", Input: []string{"acc_out", "one"}, Output: []string{"scratch_out"}},
				makeLoopConstInt64("two", nil, 2),
				{OpType: "Equal", Input: []string{"iter", "two"}, Output: []string{"is_two"}},
				{
					OpType: "If",
					Input:  []string{"is_two"},
					Output: []string{"if_flag"},
					Attribute: []*protos.AttributeProto{
						{Name: "then_branch", Type: protos.AttributeProto_GRAPH, G: thenBranch},
						{Name: "else_branch", Type: protos.AttributeProto_GRAPH, G: elseBranch},
					},
				},
				makeLoopConstInt64("zero_1d_body", []int64{1}, 0),
				{
					OpType: "Cast", Input: []string{"if_flag"}, Output: []string{"if_flag_i64"},
					Attribute: []*protos.AttributeProto{{Name: "to", Type: protos.AttributeProto_INT, I: int64(protos.TensorProto_INT64)}},
				},
				{OpType: "Add", Input: []string{"if_flag_i64", "zero_1d_body"}, Output: []string{"flag_rank1_i64"}},
				{
					OpType: "Cast", Input: []string{"flag_rank1_i64"}, Output: []string{"flag_out"},
					Attribute: []*protos.AttributeProto{{Name: "to", Type: protos.AttributeProto_INT, I: int64(protos.TensorProto_BOOL)}},
				},
			},
		}
		gProto := &protos.GraphProto{
			Name:  "loop_paddle_patterns",
			Input: []*protos.ValueInfoProto{makeTensorValueInfo("acc0", protos.TensorProto_FLOAT, 2, 3)},
			Output: []*protos.ValueInfoProto{
				makeTensorValueInfo("scratch_final", protos.TensorProto_FLOAT, 2, 3),
				makeTensorValueInfo("flag_final", protos.TensorProto_BOOL),
			},
			Node: []*protos.NodeProto{
				makeLoopConstInt64("trips", nil, 3),
				makeLoopConstFloat32("dummy_scratch", nil, 0.0),
				makeLoopConstBool("flag0", nil, false),
				{
					OpType: "Loop",
					Input:  []string{"trips", "", "acc0", "dummy_scratch", "flag0"},
					Output: []string{"", "scratch_final", "flag_final"},
					Attribute: []*protos.AttributeProto{
						{Name: "body", Type: protos.AttributeProto_GRAPH, G: body},
					},
				},
			},
		}
		m := parseLoopTestGraph(t, gProto)
		defer func() { _ = m.Close() }()

		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, acc0 *Node) []*Node {
			return m.CallGraph(scope, acc0.Graph(), map[string]*Node{"acc0": acc0})
		})
		defer exec.Finalize()

		outs := exec.MustExec([][]float32{{0, 1, 2}, {3, 4, 5}})
		defer outs[0].FinalizeAll()
		defer outs[1].FinalizeAll()
		// acc0 + 3 iterations -> acc_final = acc0 + 3; scratch_final = acc_final + 1 = acc0 + 4.
		require.Equal(t, [][]float32{{4, 5, 6}, {7, 8, 9}}, outs[0].Value())
		require.Equal(t, true, outs[1].Value())
	})
}
