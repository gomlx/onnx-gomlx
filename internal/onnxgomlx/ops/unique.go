// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"cmp"
	"reflect"
	"slices"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/exceptions"
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/pkg/errors"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainONNX, "Unique", convertUnique)
}

// convertUnique converts an ONNX Unique node to GoMLX constants.
//
// See ONNX documentation in:
// https://onnx.ai/onnx/operators/onnx__Unique.html
func convertUnique(ctx *onnxgomlx.OpContext) *Node {
	g := ctx.Inputs[0].Graph()
	x, err := ctx.Model.MaterializeConstantExpression(ctx.Node.Input[0], ctx.ConvertedOutputs)
	if err != nil {
		exceptions.Panicf("Unique is only supported for inputs that can be evaluated at graph-build time "+
			"(its output shape depends on the input values, and GoMLX graphs are statically shaped); "+
			"failed to materialize the input of %s: %v", onnxgomlx.NodeToString(ctx.Node), err)
	}
	sorted := onnxgomlx.GetIntAttrOr(ctx.Node, "sorted", 1) != 0
	axis := -1
	if axisAttr := onnxgomlx.GetNodeAttr(ctx.Node, "axis", false); axisAttr != nil {
		onnxgomlx.AssertNodeAttrType(ctx.Node, axisAttr, protos.AttributeProto_INT)
		axis = int(axisAttr.I)
		rank := x.Shape().Rank()
		if axis < 0 {
			axis += rank
		}
		if axis < 0 || axis >= rank {
			exceptions.Panicf("Unique: axis=%d out of range for input shape %s in %s", axisAttr.I, x.Shape(), onnxgomlx.NodeToString(ctx.Node))
		}
	}
	y, indices, inverseIndices, counts, err := computeUnique(x, axis, sorted)
	if err != nil {
		panic(errors.WithMessagef(err, "converting node %s", onnxgomlx.NodeToString(ctx.Node)))
	}
	outputs := []*Node{
		Const(g, y),
		Const(g, indices),
		Const(g, inverseIndices),
		Const(g, counts),
	}
	for ii, name := range ctx.Node.Output {
		if name == "" || ii >= len(outputs) {
			continue
		}
		ctx.ConvertedOutputs[name] = outputs[ii]
	}
	return outputs[0]
}

func computeUnique(x *tensors.Tensor, axis int, sorted bool) (y, indices, inverseIndices, counts *tensors.Tensor, err error) {
	xShape := x.Shape()
	var pre, n, post int
	var yDims []int
	if axis < 0 {
		pre, n, post = 1, xShape.Size(), 1
	} else {
		pre, n, post = 1, xShape.Dim(axis), 1
		for ii, dim := range xShape.Dimensions {
			if ii < axis {
				pre *= dim
			} else if ii > axis {
				post *= dim
			}
		}
		yDims = slices.Clone(xShape.Dimensions)
	}

	var firstOccurrence, groupCounts, inverse []int64
	var innerErr error
	err = x.ConstFlatData(func(flat any) {
		compareElements, cmpErr := flatElementsComparator(flat)
		if cmpErr != nil {
			innerErr = cmpErr
			return
		}
		compareSlices := func(k0, k1 int) int {
			for p := range pre {
				base0, base1 := (p*n+k0)*post, (p*n+k1)*post
				for q := range post {
					if c := compareElements(base0+q, base1+q); c != 0 {
						return c
					}
				}
			}
			return 0
		}

		order := make([]int, n)
		for ii := range order {
			order[ii] = ii
		}
		slices.SortStableFunc(order, compareSlices)

		var groupMembers [][]int
		for ii, k := range order {
			if ii == 0 || compareSlices(order[ii-1], k) != 0 {
				groupMembers = append(groupMembers, []int{k})
			} else {
				groupMembers[len(groupMembers)-1] = append(groupMembers[len(groupMembers)-1], k)
			}
		}
		if !sorted {
			slices.SortFunc(groupMembers, func(a, b []int) int { return cmp.Compare(a[0], b[0]) })
		}

		numUnique := len(groupMembers)
		firstOccurrence = make([]int64, numUnique)
		groupCounts = make([]int64, numUnique)
		inverse = make([]int64, n)
		for groupIdx, members := range groupMembers {
			firstOccurrence[groupIdx] = int64(members[0])
			groupCounts[groupIdx] = int64(len(members))
			for _, k := range members {
				inverse[k] = int64(groupIdx)
			}
		}

		if axis < 0 {
			yDims = []int{numUnique}
		} else {
			yDims[axis] = numUnique
		}
		y = tensors.FromShape(shapes.Make(xShape.DType, yDims...))
		src := reflect.ValueOf(flat)
		innerErr = y.MutableFlatData(func(yFlat any) {
			dst := reflect.ValueOf(yFlat)
			for p := range pre {
				for groupIdx, first := range firstOccurrence {
					srcBase := (p*n + int(first)) * post
					dstBase := (p*numUnique + groupIdx) * post
					for q := range post {
						dst.Index(dstBase + q).Set(src.Index(srcBase + q))
					}
				}
			}
		})
	})
	if err == nil {
		err = innerErr
	}
	if err != nil {
		return nil, nil, nil, nil, errors.WithMessagef(err, "Unique of tensor shaped %s", xShape)
	}
	indices = tensors.FromFlatDataAndDimensions(firstOccurrence, len(firstOccurrence))
	inverseIndices = tensors.FromFlatDataAndDimensions(inverse, len(inverse))
	counts = tensors.FromFlatDataAndDimensions(groupCounts, len(groupCounts))
	return
}

func flatElementsComparator(flat any) (func(i, j int) int, error) {
	switch values := flat.(type) {
	case []float32:
		return orderedComparator(values), nil
	case []float64:
		return orderedComparator(values), nil
	case []int8:
		return orderedComparator(values), nil
	case []int16:
		return orderedComparator(values), nil
	case []int32:
		return orderedComparator(values), nil
	case []int64:
		return orderedComparator(values), nil
	case []uint8:
		return orderedComparator(values), nil
	case []uint16:
		return orderedComparator(values), nil
	case []uint32:
		return orderedComparator(values), nil
	case []uint64:
		return orderedComparator(values), nil
	case []bool:
		return func(i, j int) int {
			if values[i] == values[j] {
				return 0
			}
			if !values[i] {
				return -1
			}
			return 1
		}, nil
	case []float16.Float16:
		return func(i, j int) int { return cmp.Compare(values[i].Float32(), values[j].Float32()) }, nil
	case []bfloat16.BFloat16:
		return func(i, j int) int { return cmp.Compare(values[i].Float32(), values[j].Float32()) }, nil
	default:
		return nil, errors.Errorf("Unique: unsupported tensor values type %T", flat)
	}
}

func orderedComparator[T cmp.Ordered](values []T) func(i, j int) int {
	return func(i, j int) int { return cmp.Compare(values[i], values[j]) }
}
