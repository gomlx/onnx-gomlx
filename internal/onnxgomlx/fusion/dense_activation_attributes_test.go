package fusion

import (
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/onnx-gomlx/internal/onnxgomlx"
	"github.com/stretchr/testify/require"
)

func TestDenseActivationPreservesCustomAttributes(t *testing.T) {
	for _, test := range []struct {
		op, attr string
		value    float32
	}{{"HardSigmoid", "alpha", .20005}, {"HardSigmoid", "beta", .50005}, {"LeakyRelu", "alpha", .30005}, {"Selu", "alpha", 1.67331324}, {"Selu", "gamma", 1.05075098}} {
		node := &protos.NodeProto{OpType: test.op, Attribute: []*protos.AttributeProto{{Name: test.attr, Type: protos.AttributeProto_FLOAT, F: test.value}}}
		require.Equal(t, activation.TypeNone, denseActivationType(&onnxgomlx.Model{}, node), "parameterless activation kind cannot preserve %s %s=%v", test.op, test.attr, test.value)
	}
	for _, test := range []struct {
		op    string
		attrs []*protos.AttributeProto
		kind  activation.Type
	}{
		{op: "HardSigmoid", kind: activation.TypeHardSigmoid},
		{op: "LeakyRelu", attrs: []*protos.AttributeProto{{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: 0.3}}, kind: activation.TypeLeakyRelu},
		{op: "LeakyRelu", kind: activation.TypeNone},
		{op: "Selu", kind: activation.TypeSelu},
	} {
		require.Equal(t, test.kind, denseActivationType(&onnxgomlx.Model{}, &protos.NodeProto{OpType: test.op, Attribute: test.attrs}))
	}
}

func TestDenseLegacySelu(t *testing.T) {
	for _, tc := range []struct {
		name    string
		version int64
		attrs   []*protos.AttributeProto
		want    activation.Type
	}{
		{
			name:    "opset5_defaults",
			version: 5,
			want:    activation.TypeNone,
		},
		{
			name:    "opset5_partial_modern_alpha",
			version: 5,
			attrs: []*protos.AttributeProto{
				{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: float32(activation.SeluAlpha)},
			},
			want: activation.TypeNone,
		},
		{
			name:    "opset5_explicit_modern_attrs",
			version: 5,
			attrs: []*protos.AttributeProto{
				{Name: "alpha", Type: protos.AttributeProto_FLOAT, F: float32(activation.SeluAlpha)},
				{Name: "gamma", Type: protos.AttributeProto_FLOAT, F: float32(activation.SeluScale)},
			},
			want: activation.TypeSelu,
		},
		{
			name:    "opset6_defaults",
			version: 6,
			want:    activation.TypeSelu,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := &onnxgomlx.Model{Proto: protos.ModelProto{OpsetImport: []*protos.OperatorSetIdProto{{Version: tc.version}}}}
			require.Equal(t, tc.want, denseActivationType(m, &protos.NodeProto{OpType: "Selu", Attribute: tc.attrs}))
		})
	}
}
