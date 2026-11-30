// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package microsoft

import (
	. "github.com/gomlx/gomlx/core/graph" //nolint
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
)

func init() {
	onnxgomlx.RegisterConverter(onnxgomlx.DomainMicrosoft, "FastGelu", func(ctx *onnxgomlx.OpContext) *Node {
		return activation.GeluApproximate(ctx.Inputs[0])
	})
}
