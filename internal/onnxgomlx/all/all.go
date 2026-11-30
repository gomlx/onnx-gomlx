// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package all registers all ONNX operator domains (standard ONNX, com.microsoft, ai.onnx.ml),
// graph optimization passes, and fusion detectors with internal/onnxgomlx.
package all

import (
	_ "github.com/gomlx/onnx-gomlx/internal/onnxgomlx/fusion"
	_ "github.com/gomlx/onnx-gomlx/internal/onnxgomlx/microsoft"
	_ "github.com/gomlx/onnx-gomlx/internal/onnxgomlx/onnxml"
	_ "github.com/gomlx/onnx-gomlx/internal/onnxgomlx/ops"
	_ "github.com/gomlx/onnx-gomlx/internal/onnxgomlx/passes"
)
