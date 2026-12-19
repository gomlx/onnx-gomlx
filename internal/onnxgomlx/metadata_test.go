// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxgomlx_test

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/onnx-gomlx/onnx/parser"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
)

func TestMetadata(t *testing.T) {
	makeModelBytes := func(t *testing.T, props []*protos.StringStringEntryProto) []byte {
		t.Helper()
		modelProto := &protos.ModelProto{
			IrVersion:     7,
			OpsetImport:   []*protos.OperatorSetIdProto{{Version: 17}},
			MetadataProps: props,
			Graph: &protos.GraphProto{
				Name: "metadata_test",
			},
		}
		b, err := proto.Marshal(modelProto)
		require.NoError(t, err)
		return b
	}

	t.Run("empty", func(t *testing.T) {
		m, err := parser.Parse(makeModelBytes(t, nil))
		require.NoError(t, err)
		defer func() { _ = m.Close() }()

		got := m.Metadata()
		require.NotNil(t, got)
		require.Empty(t, got)
	})

	t.Run("populated_and_returns_copy", func(t *testing.T) {
		m, err := parser.Parse(makeModelBytes(t, []*protos.StringStringEntryProto{
			{Key: "character", Value: "<td>\n</td>\n<tr>"},
			{Key: "producer", Value: "paddle2onnx"},
		}))
		require.NoError(t, err)
		defer func() { _ = m.Close() }()

		got := m.Metadata()
		require.Equal(t, map[string]string{
			"character": "<td>\n</td>\n<tr>",
			"producer":  "paddle2onnx",
		}, got)

		// Mutating the returned map must not affect subsequent calls.
		got["character"] = "mutated"
		got["extra"] = "value"
		require.Equal(t, map[string]string{
			"character": "<td>\n</td>\n<tr>",
			"producer":  "paddle2onnx",
		}, m.Metadata())
	})
}
