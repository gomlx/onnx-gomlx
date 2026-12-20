// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Command ort generates golden reference outputs for onnx-gomlx/modeltests by running
// .onnx models directly with ONNX Runtime (ORT), without converting them through onnx-gomlx.
//
// This command lives in its own Go module so onnx-gomlx/modeltests has no runtime dependency
// on yalue/onnxruntime_go.
//
// Example usage (with GOWORK=off):
//
//	cd modeltests/internal/generators/ort
//	GOWORK=off go run . -preset all
//	GOWORK=off go run . -preset knights-all-minilm-l6-v2
package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/tokenizers"
	"github.com/gomlx/go-huggingface/tokenizers/api"
	ort "github.com/yalue/onnxruntime_go"
)

var (
	flagORTLib      = flag.String("ort_lib", "", "Path to libonnxruntime shared library (defaults to ORT_SO_PATH or standard install locations)")
	flagTestdataDir = flag.String("testdata", "../../../testdata", "Path to modeltests/testdata directory")
	flagPreset      = flag.String("preset", "", "Comma-separated preset names to generate, or 'all'")
	flagList        = flag.Bool("list", false, "List available presets and exit")
	flagProvider    = flag.String("provider", "cpu", "ORT execution provider: 'cpu' or 'cuda'")
	flagBench       = flag.Bool("bench", false, "Run warmup and timed inference benchmarks and record them in spec.json")
	flagBenchOnly   = flag.Bool("bench_only", false, "Only run ORT benchmarks and update ort_benchmarks in existing spec.json without regenerating golden files")
	flagWarmup      = flag.Int("warmup", 3, "Number of warmup iterations per case when benchmarking")
	flagBenchIters  = flag.Int("bench_iters", 10, "Number of timed iterations per case when benchmarking")
)

// SharedSentences mirrors modeltests.SharedSentences.
type SharedSentences struct {
	Queries            []string `json:"queries"`
	Documents          []string `json:"documents"`
	TokenizerEdgeCases []string `json:"tokenizer_edge_cases"`
}

// ModelSpec mirrors modeltests.ModelSpec.
type ModelSpec struct {
	Name       string        `json:"name"`
	Family     string        `json:"family"`
	RepoID     string        `json:"repo_id"`
	Revision   string        `json:"revision,omitempty"`
	SizeTier   string        `json:"size_tier"`
	Tags       []string      `json:"tags,omitempty"`
	Gated      bool          `json:"gated,omitempty"`
	Provenance Provenance    `json:"provenance,omitempty"`
	Variants   []VariantSpec `json:"variants"`
}

type Provenance struct {
	Generator      string `json:"generator,omitempty"`
	Command        string `json:"command,omitempty"`
	RuntimeVersion string `json:"runtime_version,omitempty"`
	GeneratedAt    string `json:"generated_at,omitempty"`
}

type ModelOptions struct {
	AllowDTypePromotion bool     `json:"allow_dtype_promotion,omitempty"`
	ApproximateGelu     bool     `json:"approximate_gelu,omitempty"`
	SkipBackends        []string `json:"skip_backends,omitempty"`
	SkipDynamic         bool     `json:"skip_dynamic,omitempty"`
}

type VariantSpec struct {
	Name              string                   `json:"name"`
	RepoID            string                   `json:"repo_id,omitempty"`
	Revision          string                   `json:"revision,omitempty"`
	ONNXFile          string                   `json:"onnx_file"`
	ExternalDataFiles []string                 `json:"external_data_files,omitempty"`
	ModelOptions      *ModelOptions            `json:"model_options,omitempty"`
	Text              *TextSpec                `json:"text,omitempty"`
	Tensor            *TensorSpec              `json:"tensor,omitempty"`
	ORTBenchmarks     map[string]*ORTBenchmark `json:"ort_benchmarks,omitempty"`
}

// ORTBenchmark records warmed-up ONNX Runtime inference timings for one execution provider.
type ORTBenchmark struct {
	Provider       string                `json:"provider"`
	RuntimeVersion string                `json:"runtime_version,omitempty"`
	WarmupRuns     int                   `json:"warmup_runs"`
	BenchIters     int                   `json:"bench_iters"`
	TotalMedianMs  float64               `json:"total_median_ms"`
	Cases          map[string]BenchStats `json:"cases,omitempty"`
	MeasuredAt     string                `json:"measured_at,omitempty"`
}

// BenchStats holds per-case latency statistics in milliseconds.
type BenchStats struct {
	MedianMs float64 `json:"median_ms"`
	MinMs    float64 `json:"min_ms"`
	MeanMs   float64 `json:"mean_ms"`
}

type TextSpec struct {
	Task               string            `json:"task"` // "embed" | "logits"
	OutputName         string            `json:"output_name"`
	UseSharedSentences bool              `json:"use_shared_sentences,omitempty"`
	PadTokenID         int64             `json:"pad_token_id"`
	Cases              []TextCase        `json:"cases"`
	EmbeddingsFile      string            `json:"embeddings_file,omitempty"`
	BatchEmbeddingsFile string            `json:"batch_embeddings_file,omitempty"`
	EmbeddingDim        int               `json:"embedding_dim,omitempty"`
	SingleLogitsFile   string            `json:"single_logits_file,omitempty"`
	BatchLogitsFile    string            `json:"batch_logits_file,omitempty"`
	BatchLogitsShape   []int             `json:"batch_logits_shape,omitempty"`
	SkipBatchTest      bool              `json:"skip_batch_test,omitempty"`
	Tolerances         NumericTolerances `json:"tolerances,omitempty"`
}

type TextCase struct {
	Text          string  `json:"text"`
	InputIDs      []int64 `json:"input_ids"`
	AttentionMask []int64 `json:"attention_mask"`
	TokenTypeIDs  []int64 `json:"token_type_ids,omitempty"`
	OutputShape   []int   `json:"output_shape,omitempty"`
}

type TensorSpec struct {
	DynamicAxes map[string][]string `json:"dynamic_axes,omitempty"`
	Cases       []TensorCase        `json:"cases"`
	Tolerances  NumericTolerances   `json:"tolerances,omitempty"`
}

type TensorCase struct {
	Name    string             `json:"name"`
	Seed    uint64             `json:"seed"`
	Inputs  []TensorInputSpec  `json:"inputs"`
	Outputs []TensorOutputSpec `json:"outputs"`
}

type TensorInputSpec struct {
	Name  string  `json:"name"`
	DType string  `json:"dtype"` // "float32", "int64"
	Shape []int   `json:"shape"`
	Dist  string  `json:"dist"` // "uniform", "uniform_signed", "normal", "iris"
	Scale float64 `json:"scale,omitempty"`
}

type TensorOutputSpec struct {
	Name         string       `json:"name"`
	DType        string       `json:"dtype"` // "float32", "int64"
	Shape        []int        `json:"shape"`
	File         string       `json:"file"`
	SampleStride int          `json:"sample_stride,omitempty"`
	Stats        *TensorStats `json:"stats,omitempty"`
}

type TensorStats struct {
	Min    float64 `json:"min"`
	Max    float64 `json:"max"`
	Mean   float64 `json:"mean"`
	L2Norm float64 `json:"l2_norm"`
}

type NumericTolerances struct {
	MinCosineSim   float64 `json:"min_cosine_sim,omitempty"`
	MaxAbsDiff     float64 `json:"max_abs_diff,omitempty"`
	MaxMeanAbsDiff float64 `json:"max_mean_abs_diff,omitempty"`
	CheckArgmax    bool    `json:"check_argmax,omitempty"`
}

type presetVariant struct {
	Name         string
	ONNXFile     string
	ModelOptions *ModelOptions
	Tolerances   NumericTolerances
}

type presetDef struct {
	Name       string
	Family     string
	RepoID     string
	SizeTier   string
	Tags       []string
	TextTask   string // "embed" | "logits"
	TextOut    string // empty = first output
	Variants   []presetVariant
	TensorSpec *TensorSpec
}

var presets = []presetDef{
	{
		Name:     "knights-all-minilm-l6-v2",
		Family:   "text",
		RepoID:   "KnightsAnalytics/all-MiniLM-L6-v2",
		SizeTier: "small",
		Tags:     []string{"text", "embed", "bert", "fp32", "dynamic"},
		TextTask: "embed",
		TextOut:  "last_hidden_state",
		Variants: []presetVariant{
			{
				Name:       "default",
				ONNXFile:   "model.onnx",
				Tolerances: NumericTolerances{MinCosineSim: 0.99999, MaxAbsDiff: 5e-4, MaxMeanAbsDiff: 1e-4},
			},
		},
	},
	{
		Name:     "sentence-transformers-all-minilm-l6-v2",
		Family:   "text",
		RepoID:   "sentence-transformers/all-MiniLM-L6-v2",
		SizeTier: "small",
		Tags:     []string{"text", "embed", "bert", "quantized", "dynamic"},
		TextTask: "embed",
		TextOut:  "last_hidden_state",
		Variants: []presetVariant{
			{
				Name:       "fp32",
				ONNXFile:   "onnx/model.onnx",
				Tolerances: NumericTolerances{MinCosineSim: 0.99999, MaxAbsDiff: 5e-4, MaxMeanAbsDiff: 1e-4},
			},
			{
				Name:       "qint8_avx512",
				ONNXFile:   "onnx/model_qint8_avx512.onnx",
				Tolerances: NumericTolerances{MinCosineSim: 0.99, MaxAbsDiff: 3e-2, MaxMeanAbsDiff: 1e-2},
			},
			{
				Name:       "quint8_avx2",
				ONNXFile:   "onnx/model_quint8_avx2.onnx",
				Tolerances: NumericTolerances{MinCosineSim: 0.99, MaxAbsDiff: 3e-2, MaxMeanAbsDiff: 1e-2},
			},
		},
	},
	{
		Name:     "all-mpnet-base-v2",
		Family:   "text",
		RepoID:   "sentence-transformers/all-mpnet-base-v2",
		SizeTier: "medium",
		Tags:     []string{"text", "embed", "mpnet", "fp32", "dynamic"},
		TextTask: "embed",
		TextOut:  "last_hidden_state",
		Variants: []presetVariant{
			{
				Name:       "default",
				ONNXFile:   "onnx/model.onnx",
				Tolerances: NumericTolerances{MinCosineSim: 0.99999, MaxAbsDiff: 5e-4, MaxMeanAbsDiff: 1e-4},
			},
		},
	},
	{
		Name:     "distilbert-sst2",
		Family:   "text",
		RepoID:   "KnightsAnalytics/distilbert-base-uncased-finetuned-sst-2-english",
		SizeTier: "small",
		Tags:     []string{"text", "classify", "distilbert", "fp32", "dynamic"},
		TextTask: "logits",
		TextOut:  "logits",
		Variants: []presetVariant{
			{
				Name:       "default",
				ONNXFile:   "model.onnx",
				Tolerances: NumericTolerances{MinCosineSim: 0.99999, MaxAbsDiff: 5e-3, MaxMeanAbsDiff: 1e-3, CheckArgmax: true},
			},
		},
	},
	{
		Name:     "roberta-go-emotions",
		Family:   "text",
		RepoID:   "SamLowe/roberta-base-go_emotions-onnx",
		SizeTier: "medium",
		Tags:     []string{"text", "classify", "roberta", "fp32", "dynamic"},
		TextTask: "logits",
		TextOut:  "logits",
		Variants: []presetVariant{
			{
				Name:       "default",
				ONNXFile:   "onnx/model.onnx",
				Tolerances: NumericTolerances{MinCosineSim: 0.99999, MaxAbsDiff: 5e-3, MaxMeanAbsDiff: 1e-3, CheckArgmax: true},
			},
		},
	},
	{
		Name:     "distilbert-ner",
		Family:   "text",
		RepoID:   "KnightsAnalytics/distilbert-NER",
		SizeTier: "small",
		Tags:     []string{"text", "ner", "distilbert", "fp32", "dynamic"},
		TextTask: "logits",
		TextOut:  "logits",
		Variants: []presetVariant{
			{
				Name:       "default",
				ONNXFile:   "model.onnx",
				Tolerances: NumericTolerances{MinCosineSim: 0.99999, MaxAbsDiff: 5e-3, MaxMeanAbsDiff: 1e-3},
			},
		},
	},
	{
		Name:     "jina-reranker-v1-tiny-en",
		Family:   "text",
		RepoID:   "jinaai/jina-reranker-v1-tiny-en",
		SizeTier: "small",
		Tags:     []string{"text", "reranker", "alibi", "fp32", "dynamic"},
		TextTask: "logits",
		TextOut:  "logits",
		Variants: []presetVariant{
			{
				Name:       "default",
				ONNXFile:   "onnx/model.onnx",
				Tolerances: NumericTolerances{MaxAbsDiff: 5e-3, MaxMeanAbsDiff: 1e-3},
			},
		},
	},
	{
		Name:     "deberta-v3-zeroshot",
		Family:   "text",
		RepoID:   "KnightsAnalytics/deberta-v3-base-zeroshot-v1",
		SizeTier: "medium",
		Tags:     []string{"text", "classify", "deberta", "fp32"},
		TextTask: "logits",
		TextOut:  "logits",
		Variants: []presetVariant{
			{
				Name:         "default",
				ONNXFile:     "model.onnx",
				ModelOptions: &ModelOptions{SkipDynamic: true},
				Tolerances:   NumericTolerances{MinCosineSim: 0.9999, MaxAbsDiff: 1e-2, MaxMeanAbsDiff: 2e-3, CheckArgmax: true},
			},
		},
	},
	{
		Name:     "iris-decision-tree",
		Family:   "tensor",
		RepoID:   "KnightsAnalytics/iris-decision-tree",
		SizeTier: "small",
		Tags:     []string{"tabular", "tree", "onnxml", "dynamic"},
		Variants: []presetVariant{
			{
				Name:       "default",
				ONNXFile:   "model.onnx",
				Tolerances: NumericTolerances{MaxAbsDiff: 1e-5, MaxMeanAbsDiff: 1e-5},
			},
		},
		TensorSpec: &TensorSpec{
			DynamicAxes: map[string][]string{
				"input": {"batch", ""},
			},
			Cases: []TensorCase{
				{
					Name: "batch1",
					Seed: 42,
					Inputs: []TensorInputSpec{
						{Name: "input", DType: "float32", Shape: []int{1, 4}, Dist: "iris"},
					},
				},
				{
					Name: "batch6",
					Seed: 43,
					Inputs: []TensorInputSpec{
						{Name: "input", DType: "float32", Shape: []int{6, 4}, Dist: "iris"},
					},
				},
			},
		},
	},
	{
		Name:     "resnet50",
		Family:   "tensor",
		RepoID:   "KnightsAnalytics/resnet50",
		SizeTier: "small",
		Tags:     []string{"vision", "cnn", "nchw", "fp32", "dynamic"},
		Variants: []presetVariant{
			{
				Name:       "default",
				ONNXFile:   "resnet50-v1-12.onnx",
				Tolerances: NumericTolerances{MinCosineSim: 0.99999, MaxAbsDiff: 5e-3, MaxMeanAbsDiff: 1e-3, CheckArgmax: true},
			},
		},
		TensorSpec: &TensorSpec{
			DynamicAxes: map[string][]string{
				"data": {"batch", "", "", ""},
			},
			Cases: []TensorCase{
				{
					Name: "batch1",
					Seed: 101,
					Inputs: []TensorInputSpec{
						{Name: "data", DType: "float32", Shape: []int{1, 3, 224, 224}, Dist: "normal", Scale: 1.0},
					},
				},
				{
					Name: "batch2",
					Seed: 102,
					Inputs: []TensorInputSpec{
						{Name: "data", DType: "float32", Shape: []int{2, 3, 224, 224}, Dist: "normal", Scale: 1.0},
					},
				},
			},
		},
	},
	{
		Name:     "inception-v3",
		Family:   "tensor",
		RepoID:   "recursionerr/nsfw_01",
		SizeTier: "small",
		Tags:     []string{"vision", "cnn", "nhwc", "fp32", "dynamic"},
		Variants: []presetVariant{
			{
				Name:       "default",
				ONNXFile:   "inception_v3.onnx",
				Tolerances: NumericTolerances{MinCosineSim: 0.99999, MaxAbsDiff: 5e-3, MaxMeanAbsDiff: 1e-3, CheckArgmax: true},
			},
		},
		TensorSpec: &TensorSpec{
			DynamicAxes: map[string][]string{
				"input_1:0": {"batch", "", "", ""},
			},
			Cases: []TensorCase{
				{
					Name: "batch1",
					Seed: 201,
					Inputs: []TensorInputSpec{
						{Name: "input_1:0", DType: "float32", Shape: []int{1, 299, 299, 3}, Dist: "uniform", Scale: 1.0},
					},
				},
				{
					Name: "batch2",
					Seed: 202,
					Inputs: []TensorInputSpec{
						{Name: "input_1:0", DType: "float32", Shape: []int{2, 299, 299, 3}, Dist: "uniform", Scale: 1.0},
					},
				},
			},
		},
	},
	{
		Name:     "paddleocr-textline-cls",
		Family:   "tensor",
		RepoID:   "PaddlePaddle/PP-LCNet_x1_0_textline_ori_onnx",
		SizeTier: "small",
		Tags:     []string{"vision", "cnn", "nchw", "fp32", "dynamic", "paddle"},
		Variants: []presetVariant{
			{
				Name:       "default",
				ONNXFile:   "inference.onnx",
				Tolerances: NumericTolerances{MaxAbsDiff: 5e-3, MaxMeanAbsDiff: 1e-3, CheckArgmax: true},
			},
		},
		TensorSpec: &TensorSpec{
			DynamicAxes: map[string][]string{
				"x": {"batch", "", "", ""},
			},
			Cases: []TensorCase{
				{
					Name: "batch1",
					Seed: 301,
					Inputs: []TensorInputSpec{
						{Name: "x", DType: "float32", Shape: []int{1, 3, 80, 160}, Dist: "normal", Scale: 1.0},
					},
				},
				{
					Name: "batch6",
					Seed: 302,
					Inputs: []TensorInputSpec{
						{Name: "x", DType: "float32", Shape: []int{6, 3, 80, 160}, Dist: "normal", Scale: 1.0},
					},
				},
			},
		},
	},
	{
		Name:     "slanet-plus",
		Family:   "tensor",
		RepoID:   "ms://RapidAI/RapidTable",
		SizeTier: "small",
		Tags:     []string{"vision", "ocr", "table", "loop", "fp32", "paddle"},
		Variants: []presetVariant{
			{
				Name:     "default",
				ONNXFile: "slanet-plus.onnx",
				ModelOptions: &ModelOptions{
					SkipDynamic:  true,
					SkipBackends: []string{"xla", "onnx"},
				},
				Tolerances: NumericTolerances{MinCosineSim: 0.9999, MaxAbsDiff: 2e-2, MaxMeanAbsDiff: 1e-3},
			},
		},
		TensorSpec: &TensorSpec{
			Cases: []TensorCase{
				{
					Name: "batch1_488",
					Seed: 601,
					Inputs: []TensorInputSpec{
						{Name: "x", DType: "float32", Shape: []int{1, 3, 488, 488}, Dist: "normal", Scale: 1.0},
					},
				},
				{
					Name: "batch2_488",
					Seed: 602,
					Inputs: []TensorInputSpec{
						{Name: "x", DType: "float32", Shape: []int{2, 3, 488, 488}, Dist: "normal", Scale: 1.0},
					},
				},
			},
		},
	},
	{
		Name:     "pp-formulanet-plus-m",
		Family:   "tensor",
		RepoID:   "opendatalab/MinerU-4_models_onnx",
		SizeTier: "medium",
		Tags:     []string{"vision", "ocr", "formula", "loop", "fp32", "mineru", "dynamic"},
		Variants: []presetVariant{
			{
				Name:     "default",
				ONNXFile: "MFR/pp_formulanet_plus_m/PP-FormulaNet_plus-M.onnx",
				ModelOptions: &ModelOptions{
					SkipBackends: []string{"xla", "onnx"},
				},
			},
		},
		TensorSpec: &TensorSpec{
			DynamicAxes: map[string][]string{
				"encoder/image": {"batch", "", "", ""},
			},
			Cases: []TensorCase{
				{
					Name: "batch1_384",
					Seed: 701,
					Inputs: []TensorInputSpec{
						{Name: "encoder/image", DType: "float32", Shape: []int{1, 1, 384, 384}, Dist: "formula_384"},
					},
				},
				{
					Name: "batch2_384",
					Seed: 702,
					Inputs: []TensorInputSpec{
						{Name: "encoder/image", DType: "float32", Shape: []int{2, 1, 384, 384}, Dist: "formula_384"},
					},
				},
			},
		},
	},
	{
		Name:     "dino-vits16",
		Family:   "tensor",
		RepoID:   "Xenova/dino-vits16",
		SizeTier: "small",
		Tags:     []string{"vision", "vit", "fp32", "dynamic"},
		Variants: []presetVariant{
			{
				Name:       "default",
				ONNXFile:   "onnx/model.onnx",
				Tolerances: NumericTolerances{MinCosineSim: 0.99999, MaxAbsDiff: 5e-3, MaxMeanAbsDiff: 1e-3},
			},
		},
		TensorSpec: &TensorSpec{
			DynamicAxes: map[string][]string{
				"pixel_values": {"batch", "", "", ""},
			},
			Cases: []TensorCase{
				{
					Name: "batch1_224",
					Seed: 301,
					Inputs: []TensorInputSpec{
						{Name: "pixel_values", DType: "float32", Shape: []int{1, 3, 224, 224}, Dist: "normal", Scale: 1.0},
					},
				},
				{
					Name: "batch2_224",
					Seed: 302,
					Inputs: []TensorInputSpec{
						{Name: "pixel_values", DType: "float32", Shape: []int{2, 3, 224, 224}, Dist: "normal", Scale: 1.0},
					},
				},
			},
		},
	},
	{
		Name:     "segformer-b0",
		Family:   "tensor",
		RepoID:   "Xenova/segformer-b0-finetuned-ade-512-512",
		SizeTier: "small",
		Tags:     []string{"vision", "segmentation", "fp32"},
		Variants: []presetVariant{
			{
				Name:         "default",
				ONNXFile:     "onnx/model.onnx",
				ModelOptions: &ModelOptions{SkipDynamic: true},
				Tolerances:   NumericTolerances{MinCosineSim: 0.99999, MaxAbsDiff: 5e-3, MaxMeanAbsDiff: 1e-3},
			},
		},
		TensorSpec: &TensorSpec{
			DynamicAxes: map[string][]string{
				"pixel_values": {"batch", "", "", ""},
			},
			Cases: []TensorCase{
				{
					Name: "batch1_128",
					Seed: 401,
					Inputs: []TensorInputSpec{
						{Name: "pixel_values", DType: "float32", Shape: []int{1, 3, 128, 128}, Dist: "normal", Scale: 1.0},
					},
				},
				{
					Name: "batch2_128",
					Seed: 402,
					Inputs: []TensorInputSpec{
						{Name: "pixel_values", DType: "float32", Shape: []int{2, 3, 128, 128}, Dist: "normal", Scale: 1.0},
					},
				},
			},
		},
	},
	{
		Name:     "wav2vec2-base-q4",
		Family:   "tensor",
		RepoID:   "Xenova/wav2vec2-base-960h",
		SizeTier: "small",
		Tags:     []string{"audio", "speech", "q4", "matmulnbits", "dynamic"},
		Variants: []presetVariant{
			{
				Name:       "q4",
				ONNXFile:   "onnx/model_q4.onnx",
				Tolerances: NumericTolerances{MinCosineSim: 0.999, MaxAbsDiff: 5e-2, MaxMeanAbsDiff: 5e-3},
			},
		},
		TensorSpec: &TensorSpec{
			DynamicAxes: map[string][]string{
				"input_values": {"batch", "samples"},
			},
			Cases: []TensorCase{
				{
					Name: "batch1_16k",
					Seed: 501,
					Inputs: []TensorInputSpec{
						{Name: "input_values", DType: "float32", Shape: []int{1, 16000}, Dist: "uniform_signed", Scale: 0.5},
					},
				},
				{
					Name: "batch2_8k",
					Seed: 502,
					Inputs: []TensorInputSpec{
						{Name: "input_values", DType: "float32", Shape: []int{2, 8000}, Dist: "uniform_signed", Scale: 0.5},
					},
				},
			},
		},
	},
}

func resolveORTLibPath(flagVal string) (string, error) {
	if flagVal != "" {
		return flagVal, nil
	}
	if env := os.Getenv("ORT_SO_PATH"); env != "" {
		return env, nil
	}
	home, _ := os.UserHomeDir()
	var candidates []string
	switch runtime.GOOS {
	case "darwin":
		candidates = []string{
			filepath.Join(home, ".local/lib/libonnxruntime.dylib"),
			"/opt/homebrew/lib/libonnxruntime.dylib",
			"/usr/local/lib/libonnxruntime.dylib",
		}
	default:
		candidates = []string{
			filepath.Join(home, ".local/lib/libonnxruntime.so"),
			filepath.Join(home, ".local/lib/onnxruntime/libonnxruntime.so"),
			"/usr/local/lib/libonnxruntime.so",
			"/usr/lib/libonnxruntime.so",
		}
	}
	for _, c := range candidates {
		if _, err := os.Stat(c); err == nil {
			return c, nil
		}
	}
	return "", fmt.Errorf("could not find libonnxruntime; pass -ort_lib or set ORT_SO_PATH")
}

func main() {
	flag.Parse()

	if *flagList {
		for _, p := range presets {
			fmt.Printf("%-38s %-7s %-7s %s (%d variants)\n", p.Name, p.Family, p.SizeTier, p.RepoID, len(p.Variants))
		}
		return
	}

	if *flagPreset == "" {
		fmt.Fprintln(os.Stderr, "Specify -preset=<name>[,<name>...] or -preset=all (use -list to see presets)")
		os.Exit(2)
	}

	ortLib, err := resolveORTLibPath(*flagORTLib)
	if err != nil {
		fatalf("%v", err)
	}
	ort.SetSharedLibraryPath(ortLib)
	if err := ort.InitializeEnvironment(); err != nil {
		fatalf("ort.InitializeEnvironment(%q): %v", ortLib, err)
	}
	defer func() { _ = ort.DestroyEnvironment() }()
	ortVersion := ort.GetVersion()
	provider, err := normalizeProvider(*flagProvider)
	if err != nil {
		fatalf("%v", err)
	}
	bcfg := benchConfig{
		Provider:   provider,
		Enabled:    *flagBench || *flagBenchOnly,
		BenchOnly:  *flagBenchOnly,
		Warmup:     max(*flagWarmup, 0),
		Iters:      max(*flagBenchIters, 1),
		ORTVersion: ortVersion,
	}
	fmt.Printf("Using ONNX Runtime %s [%s] (%s)\n", ortVersion, providerLabel(provider), ortLib)

	sharedPath := filepath.Join(*flagTestdataDir, "reference_sentences.json")
	sharedData, err := os.ReadFile(sharedPath)
	if err != nil {
		fatalf("reading %s: %v", sharedPath, err)
	}
	var shared SharedSentences
	if err := json.Unmarshal(sharedData, &shared); err != nil {
		fatalf("parsing %s: %v", sharedPath, err)
	}

	selected := selectPresets(*flagPreset)
	if len(selected) == 0 {
		fatalf("no presets matched %q", *flagPreset)
	}

	var summaryRows []benchSummaryRow
	for _, p := range selected {
		action := "Generating"
		if bcfg.BenchOnly {
			action = "Benchmarking"
		}
		fmt.Printf("\n=== %s %s (%s) [%s] ===\n", action, p.Name, p.RepoID, providerLabel(provider))
		rows, err := generatePreset(p, &shared, bcfg)
		if err != nil {
			fatalf("preset %s failed: %v", p.Name, err)
		}
		summaryRows = append(summaryRows, rows...)
	}
	printBenchSummary(summaryRows)
}

func selectPresets(raw string) []presetDef {
	if strings.EqualFold(strings.TrimSpace(raw), "all") {
		return presets
	}
	want := strings.Split(raw, ",")
	for i := range want {
		want[i] = strings.TrimSpace(want[i])
	}
	var out []presetDef
	for _, p := range presets {
		if slices.Contains(want, p.Name) {
			out = append(out, p)
		}
	}
	return out
}

func generatePreset(p presetDef, shared *SharedSentences, bcfg benchConfig) ([]benchSummaryRow, error) {
	repo := hub.New(p.RepoID)
	if repo.Provider() == hub.ProviderHuggingFace {
		if tok := os.Getenv("HF_TOKEN"); tok != "" {
			repo.WithAuth(tok)
		}
	}
	if err := repo.DownloadInfo(false); err != nil {
		return nil, fmt.Errorf("DownloadInfo(%s): %w", p.RepoID, err)
	}
	commitHash := ""
	if info := repo.Info(); info != nil {
		commitHash = info.CommitHash
	}

	outDir := filepath.Join(*flagTestdataDir, p.Name)
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return nil, err
	}
	specPath := filepath.Join(outDir, "spec.json")
	existingSpec, existingErr := loadExistingSpec(specPath)
	if bcfg.BenchOnly && existingErr != nil {
		return nil, fmt.Errorf("-bench_only requires existing %s: %w", specPath, existingErr)
	}

	existingBenchByVariant := make(map[string]map[string]*ORTBenchmark)
	if existingSpec != nil {
		for _, ev := range existingSpec.Variants {
			if len(ev.ORTBenchmarks) > 0 {
				cp := make(map[string]*ORTBenchmark, len(ev.ORTBenchmarks))
				for k, v := range ev.ORTBenchmarks {
					cp[k] = v
				}
				existingBenchByVariant[ev.Name] = cp
			}
		}
	}

	var spec ModelSpec
	if bcfg.BenchOnly {
		spec = *existingSpec
	} else {
		spec = ModelSpec{
			Name:     p.Name,
			Family:   p.Family,
			RepoID:   p.RepoID,
			Revision: commitHash,
			SizeTier: p.SizeTier,
			Tags:     p.Tags,
			Provenance: Provenance{
				Generator:      "modeltests/internal/generators/ort",
				Command:        fmt.Sprintf("GOWORK=off go run ./modeltests/internal/generators/ort -preset=%s", p.Name),
				RuntimeVersion: fmt.Sprintf("onnxruntime %s (%s)", bcfg.ORTVersion, providerLabel(bcfg.Provider)),
				GeneratedAt:    time.Now().UTC().Format(time.RFC3339),
			},
		}
	}

	var summaryRows []benchSummaryRow
	for vi, pv := range p.Variants {
		onnxPath, err := repo.DownloadFile(pv.ONNXFile)
		if err != nil {
			return nil, fmt.Errorf("DownloadFile(%s): %w", pv.ONNXFile, err)
		}
		fmt.Printf("  variant=%s file=%s\n", pv.Name, pv.ONNXFile)

		inInfos, outInfos, err := ort.GetInputOutputInfo(onnxPath)
		if err != nil {
			return nil, fmt.Errorf("GetInputOutputInfo(%s): %w", onnxPath, err)
		}
		inNames := make([]string, len(inInfos))
		for i, info := range inInfos {
			inNames[i] = info.Name
			fmt.Printf("    IN : %s %s %v\n", info.Name, info.DataType, info.Dimensions)
		}
		outNames := make([]string, len(outInfos))
		for i, info := range outInfos {
			outNames[i] = info.Name
			fmt.Printf("    OUT: %s %s %v\n", info.Name, info.DataType, info.Dimensions)
		}

		vSpec := VariantSpec{
			Name:          pv.Name,
			ONNXFile:      pv.ONNXFile,
			ModelOptions:  pv.ModelOptions,
			ORTBenchmarks: existingBenchByVariant[pv.Name],
		}

		var benchRes *ORTBenchmark
		switch p.Family {
		case "text":
			ts, bRes, err := generateTextVariant(repo, onnxPath, outDir, pv, p, inNames, outNames, shared, bcfg)
			if err != nil {
				return nil, err
			}
			vSpec.Text = ts
			benchRes = bRes
		case "tensor":
			ts, bRes, err := generateTensorVariant(onnxPath, outDir, pv, p, inInfos, outInfos, bcfg)
			if err != nil {
				return nil, err
			}
			vSpec.Tensor = ts
			benchRes = bRes
		default:
			return nil, fmt.Errorf("unsupported family %q", p.Family)
		}

		if benchRes != nil {
			if vSpec.ORTBenchmarks == nil {
				vSpec.ORTBenchmarks = make(map[string]*ORTBenchmark)
			}
			vSpec.ORTBenchmarks[bcfg.Provider] = benchRes
			caseNames := make([]string, 0, len(benchRes.Cases))
			for cname := range benchRes.Cases {
				caseNames = append(caseNames, cname)
			}
			slices.Sort(caseNames)
			for _, cname := range caseNames {
				summaryRows = append(summaryRows, benchSummaryRow{
					Model:    p.Name,
					Variant:  pv.Name,
					Provider: bcfg.Provider,
					Case:     cname,
					Stats:    benchRes.Cases[cname],
				})
			}
		}

		if bcfg.BenchOnly {
			matched := false
			for idx := range spec.Variants {
				if spec.Variants[idx].Name == pv.Name {
					spec.Variants[idx].ORTBenchmarks = vSpec.ORTBenchmarks
					matched = true
					break
				}
			}
			if !matched && vi < len(spec.Variants) {
				spec.Variants[vi].ORTBenchmarks = vSpec.ORTBenchmarks
			}
		} else {
			spec.Variants = append(spec.Variants, vSpec)
		}
	}

	specBytes, err := json.MarshalIndent(spec, "", "  ")
	if err != nil {
		return nil, err
	}
	specBytes = append(specBytes, '\n')
	if err := os.WriteFile(specPath, specBytes, 0o644); err != nil {
		return nil, err
	}
	fmt.Printf("  wrote %s\n", specPath)
	return summaryRows, nil
}

func generateTextVariant(
	repo *hub.Repo,
	onnxPath, outDir string,
	pv presetVariant,
	p presetDef,
	inNames, outNames []string,
	shared *SharedSentences,
	bcfg benchConfig,
) (*TextSpec, *ORTBenchmark, error) {
	tok, err := tokenizers.New(repo)
	if err != nil {
		return nil, nil, fmt.Errorf("loading tokenizer for %s: %w", p.RepoID, err)
	}
	padID := int64(0)
	if id, err := tok.SpecialTokenID(api.TokPad); err == nil {
		padID = int64(id)
	}

	targetOut := p.TextOut
	if targetOut == "" {
		targetOut = outNames[0]
	}
	if !slices.Contains(outNames, targetOut) {
		return nil, nil, fmt.Errorf("output %q not found in model outputs %v", targetOut, outNames)
	}

	hasTokenTypes := slices.Contains(inNames, "token_type_ids")
	session, err := newORTSession(onnxPath, inNames, []string{targetOut}, bcfg.Provider)
	if err != nil {
		return nil, nil, fmt.Errorf("newORTSession(%s): %w", bcfg.Provider, err)
	}
	defer func() { _ = session.Destroy() }()

	sentences := make([]string, 0, len(shared.Queries)+len(shared.Documents))
	sentences = append(sentences, shared.Queries...)
	sentences = append(sentences, shared.Documents...)

	cases := make([]TextCase, len(sentences))
	maxLen := 0
	for i, s := range sentences {
		idsInt := tok.Encode(s)
		ids := make([]int64, len(idsInt))
		mask := make([]int64, len(idsInt))
		var types []int64
		if hasTokenTypes {
			types = make([]int64, len(idsInt))
		}
		for j, id := range idsInt {
			ids[j] = int64(id)
			mask[j] = 1
		}
		if len(ids) > maxLen {
			maxLen = len(ids)
		}
		cases[i] = TextCase{
			Text:          s,
			InputIDs:      ids,
			AttentionMask: mask,
			TokenTypeIDs:  types,
		}
	}

	suffix := ""
	if pv.Name != "" && pv.Name != "default" {
		suffix = "_" + pv.Name
	}

	ts := &TextSpec{
		Task:               p.TextTask,
		OutputName:         targetOut,
		UseSharedSentences: true,
		PadTokenID:         padID,
		Tolerances:         pv.Tolerances,
	}

	// 1. Run single-sentence inference for every sentence (unless -bench_only).
	var allEmbeddings []float32
	var allSingleLogits []float32
	if !bcfg.BenchOnly {
		for i := range cases {
			c := &cases[i]
			seqLen := int64(len(c.InputIDs))
			outData, outShape, err := runTextORT(session, inNames, 1, seqLen, c.InputIDs, c.AttentionMask, c.TokenTypeIDs)
			if err != nil {
				return nil, nil, fmt.Errorf("single sentence %d: %w", i, err)
			}
			switch p.TextTask {
			case "embed":
				if len(outShape) != 3 {
					return nil, nil, fmt.Errorf("embed output %q expected rank 3, got %v", targetOut, outShape)
				}
				dim := outShape[2]
				ts.EmbeddingDim = dim
				emb := meanPoolAndL2Normalize(outData, c.AttentionMask, 1, int(seqLen), dim)
				allEmbeddings = append(allEmbeddings, emb...)
			case "logits":
				c.OutputShape = outShape
				allSingleLogits = append(allSingleLogits, outData...)
			default:
				return nil, nil, fmt.Errorf("unknown text task %q", p.TextTask)
			}
		}
		ts.Cases = cases

		if p.TextTask == "embed" {
			embFile := fmt.Sprintf("embeddings%s.f32", suffix)
			if err := writeF32File(filepath.Join(outDir, embFile), allEmbeddings); err != nil {
				return nil, nil, err
			}
			ts.EmbeddingsFile = embFile
			fmt.Printf("    wrote %s (%d sentences x %d dims)\n", embFile, len(cases), ts.EmbeddingDim)
		} else {
			singleFile := fmt.Sprintf("logits_single%s.f32", suffix)
			if err := writeF32File(filepath.Join(outDir, singleFile), allSingleLogits); err != nil {
				return nil, nil, err
			}
			ts.SingleLogitsFile = singleFile
			fmt.Printf("    wrote %s (%d floats)\n", singleFile, len(allSingleLogits))
		}
	}

	// 2. Build padded batch tensors and run batch inference (unless -bench_only).
	batchSize := len(cases)
	bIDs := make([]int64, batchSize*maxLen)
	bMask := make([]int64, batchSize*maxLen)
	bTypes := make([]int64, batchSize*maxLen)
	for i := range bIDs {
		bIDs[i] = padID
	}
	for i, c := range cases {
		copy(bIDs[i*maxLen:], c.InputIDs)
		copy(bMask[i*maxLen:], c.AttentionMask)
		if hasTokenTypes {
			copy(bTypes[i*maxLen:], c.TokenTypeIDs)
		}
	}
	if !bcfg.BenchOnly {
		batchData, batchShape, err := runTextORT(session, inNames, int64(batchSize), int64(maxLen), bIDs, bMask, bTypes)
		if err != nil {
			return nil, nil, fmt.Errorf("batch inference: %w", err)
		}
		if p.TextTask == "embed" {
			// Save ORT's own batched embeddings as ground truth for embed_batch (important for
			// DynamicQuantizeLinear models where per-tensor min/max differs between B=1 and B=N).
			batchEmb := meanPoolAndL2Normalize(batchData, bMask, batchSize, maxLen, ts.EmbeddingDim)
			maxDiff := 0.0
			for i := range batchEmb {
				if d := math.Abs(float64(batchEmb[i] - allEmbeddings[i])); d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > 1e-5 {
				batchEmbFile := fmt.Sprintf("embeddings_batch%s.f32", suffix)
				if err := writeF32File(filepath.Join(outDir, batchEmbFile), batchEmb); err != nil {
					return nil, nil, err
				}
				ts.BatchEmbeddingsFile = batchEmbFile
				fmt.Printf("    wrote %s (ORT single-vs-batch max_abs_diff=%.3e)\n", batchEmbFile, maxDiff)
			} else {
				fmt.Printf("    ORT single-vs-batch embedding max_abs_diff=%.3e\n", maxDiff)
			}
		} else {
			batchFile := fmt.Sprintf("logits_batch%s.f32", suffix)
			if err := writeF32File(filepath.Join(outDir, batchFile), batchData); err != nil {
				return nil, nil, err
			}
			ts.BatchLogitsFile = batchFile
			ts.BatchLogitsShape = batchShape
			fmt.Printf("    wrote %s shape=%v (%d floats)\n", batchFile, batchShape, len(batchData))
		}
	}

	var benchRes *ORTBenchmark
	if bcfg.Enabled {
		var err error
		benchRes, err = benchTextVariant(session, inNames, cases, maxLen, bIDs, bMask, bTypes, bcfg)
		if err != nil {
			return nil, nil, fmt.Errorf("benchmarking text variant: %w", err)
		}
		fmt.Printf("    bench[%s]: single_all=%.3fms batch=%.3fms total=%.3fms (warmup=%d, iters=%d)\n",
			bcfg.Provider, benchRes.Cases["single_all"].MedianMs, benchRes.Cases["batch"].MedianMs,
			benchRes.TotalMedianMs, bcfg.Warmup, bcfg.Iters)
	}
	return ts, benchRes, nil
}

func runTextORT(
	session *ort.DynamicAdvancedSession,
	inNames []string,
	batch, seqLen int64,
	ids, mask, types []int64,
) ([]float32, []int, error) {
	shape := ort.NewShape(batch, seqLen)
	inVals := make([]ort.Value, len(inNames))
	defer func() {
		for _, v := range inVals {
			if v != nil {
				_ = v.Destroy()
			}
		}
	}()
	for i, name := range inNames {
		var data []int64
		switch name {
		case "input_ids":
			data = ids
		case "attention_mask":
			data = mask
		case "token_type_ids":
			data = types
		default:
			return nil, nil, fmt.Errorf("unexpected text model input %q", name)
		}
		t, err := ort.NewTensor(shape, data)
		if err != nil {
			return nil, nil, fmt.Errorf("NewTensor(%s): %w", name, err)
		}
		inVals[i] = t
	}
	outVals := make([]ort.Value, 1)
	if err := session.Run(inVals, outVals); err != nil {
		return nil, nil, fmt.Errorf("session.Run: %w", err)
	}
	defer func() {
		if outVals[0] != nil {
			_ = outVals[0].Destroy()
		}
	}()
	outT, ok := outVals[0].(*ort.Tensor[float32])
	if !ok {
		return nil, nil, fmt.Errorf("expected float32 output tensor, got %T", outVals[0])
	}
	raw := outT.GetData()
	cp := make([]float32, len(raw))
	copy(cp, raw)
	s64 := outT.GetShape()
	outShape := make([]int, len(s64))
	for i, d := range s64 {
		outShape[i] = int(d)
	}
	return cp, outShape, nil
}

func meanPoolAndL2Normalize(hidden []float32, mask []int64, batch, seqLen, dim int) []float32 {
	out := make([]float32, batch*dim)
	for b := range batch {
		var valid float64
		sum := make([]float64, dim)
		for s := range seqLen {
			if mask[b*seqLen+s] == 0 {
				continue
			}
			valid++
			off := (b*seqLen + s) * dim
			for d := range dim {
				sum[d] += float64(hidden[off+d])
			}
		}
		if valid == 0 {
			valid = 1
		}
		var normSq float64
		for d := range dim {
			sum[d] /= valid
			normSq += sum[d] * sum[d]
		}
		norm := math.Sqrt(normSq)
		if norm < 1e-12 {
			norm = 1e-12
		}
		for d := range dim {
			out[b*dim+d] = float32(sum[d] / norm)
		}
	}
	return out
}

const maxFullOutputElements = 65536

func generateTensorVariant(
	onnxPath, outDir string,
	pv presetVariant,
	p presetDef,
	inInfos, outInfos []ort.InputOutputInfo,
	bcfg benchConfig,
) (*TensorSpec, *ORTBenchmark, error) {
	inNames := make([]string, len(inInfos))
	for i, info := range inInfos {
		inNames[i] = info.Name
	}
	outNames := make([]string, len(outInfos))
	for i, info := range outInfos {
		outNames[i] = info.Name
	}

	session, err := newORTSession(onnxPath, inNames, outNames, bcfg.Provider)
	if err != nil {
		return nil, nil, fmt.Errorf("newORTSession(%s): %w", bcfg.Provider, err)
	}
	defer func() { _ = session.Destroy() }()

	suffix := ""
	if pv.Name != "" && pv.Name != "default" {
		suffix = "_" + pv.Name
	}

	ts := &TensorSpec{
		DynamicAxes: p.TensorSpec.DynamicAxes,
		Tolerances:  pv.Tolerances,
	}

	var benchRes *ORTBenchmark
	if bcfg.Enabled {
		benchRes = &ORTBenchmark{
			Provider:       bcfg.Provider,
			RuntimeVersion: fmt.Sprintf("onnxruntime %s (%s)", bcfg.ORTVersion, providerLabel(bcfg.Provider)),
			WarmupRuns:     bcfg.Warmup,
			BenchIters:     bcfg.Iters,
			Cases:          make(map[string]BenchStats, len(p.TensorSpec.Cases)),
			MeasuredAt:     time.Now().UTC().Format(time.RFC3339),
		}
	}

	for _, cDef := range p.TensorSpec.Cases {
		inVals := make([]ort.Value, len(inNames))
		destroyInputs := func() {
			for _, v := range inVals {
				if v != nil {
					_ = v.Destroy()
				}
			}
		}
		inputByName := make(map[string]TensorInputSpec, len(cDef.Inputs))
		for _, inp := range cDef.Inputs {
			inputByName[inp.Name] = inp
		}
		rng := rand.New(rand.NewPCG(cDef.Seed, 0))
		for i, name := range inNames {
			inp, ok := inputByName[name]
			if !ok {
				destroyInputs()
				return nil, nil, fmt.Errorf("case %q missing input %q", cDef.Name, name)
			}
			val, err := makeORTInputTensor(inp, rng)
			if err != nil {
				destroyInputs()
				return nil, nil, fmt.Errorf("case %q input %q: %w", cDef.Name, name, err)
			}
			inVals[i] = val
		}

		if !bcfg.BenchOnly {
			outVals := make([]ort.Value, len(outNames))
			if runErr := session.Run(inVals, outVals); runErr != nil {
				destroyInputs()
				return nil, nil, fmt.Errorf("case %q session.Run: %w", cDef.Name, runErr)
			}

			tc := TensorCase{
				Name:   cDef.Name,
				Seed:   cDef.Seed,
				Inputs: cDef.Inputs,
			}
			for oi, ov := range outVals {
				s64 := ov.GetShape()
				shape := make([]int, len(s64))
				for j, d := range s64 {
					shape[j] = int(d)
				}
				switch t := ov.(type) {
				case *ort.Tensor[float32]:
					data := t.GetData()
					stats := computeStatsF32(data)
					stride := 1
					saved := data
					if len(data) > maxFullOutputElements {
						stride = (len(data) + 4095) / 4096
						saved = make([]float32, 0, (len(data)+stride-1)/stride)
						for idx := 0; idx < len(data); idx += stride {
							saved = append(saved, data[idx])
						}
					}
					file := fmt.Sprintf("%s_out%d%s.f32", cDef.Name, oi, suffix)
					if err := writeF32File(filepath.Join(outDir, file), saved); err != nil {
						_ = ov.Destroy()
						destroyInputs()
						return nil, nil, err
					}
					oSpec := TensorOutputSpec{
						Name:  outNames[oi],
						DType: "float32",
						Shape: shape,
						File:  file,
						Stats: &stats,
					}
					if stride > 1 {
						oSpec.SampleStride = stride
					}
					tc.Outputs = append(tc.Outputs, oSpec)
					fmt.Printf("    case=%s out[%d]=%s float32 shape=%v saved=%d (stride=%d)\n",
						cDef.Name, oi, outNames[oi], shape, len(saved), stride)
				case *ort.Tensor[int64]:
					data := t.GetData()
					file := fmt.Sprintf("%s_out%d%s.i64", cDef.Name, oi, suffix)
					if err := writeI64File(filepath.Join(outDir, file), data); err != nil {
						_ = ov.Destroy()
						destroyInputs()
						return nil, nil, err
					}
					tc.Outputs = append(tc.Outputs, TensorOutputSpec{
						Name:  outNames[oi],
						DType: "int64",
						Shape: shape,
						File:  file,
					})
					fmt.Printf("    case=%s out[%d]=%s int64 shape=%v vals=%v\n",
						cDef.Name, oi, outNames[oi], shape, data)
				default:
					_ = ov.Destroy()
					destroyInputs()
					return nil, nil, fmt.Errorf("case %q out[%d]=%s unsupported ORT tensor type %T", cDef.Name, oi, outNames[oi], ov)
				}
				_ = ov.Destroy()
			}
			ts.Cases = append(ts.Cases, tc)
		}

		if bcfg.Enabled {
			stats, err := benchTensorCase(session, inVals, len(outNames), bcfg.Warmup, bcfg.Iters)
			destroyInputs()
			if err != nil {
				return nil, nil, fmt.Errorf("case %q bench: %w", cDef.Name, err)
			}
			benchRes.Cases[cDef.Name] = stats
			benchRes.TotalMedianMs = math.Round((benchRes.TotalMedianMs+stats.MedianMs)*1000) / 1000
			fmt.Printf("    bench[%s] case=%s: median=%.3fms min=%.3fms mean=%.3fms (warmup=%d, iters=%d)\n",
				bcfg.Provider, cDef.Name, stats.MedianMs, stats.MinMs, stats.MeanMs, bcfg.Warmup, bcfg.Iters)
		} else {
			destroyInputs()
		}
	}
	return ts, benchRes, nil
}

func makeORTInputTensor(spec TensorInputSpec, rng *rand.Rand) (ort.Value, error) {
	shape64 := make(ort.Shape, len(spec.Shape))
	size := 1
	for i, d := range spec.Shape {
		shape64[i] = int64(d)
		size *= d
	}
	scale := spec.Scale
	if scale == 0 {
		scale = 1.0
	}
	switch spec.DType {
	case "float32":
		data := make([]float32, size)
		fillFloat32(data, spec.Dist, scale, rng)
		return ort.NewTensor(shape64, data)
	default:
		return nil, fmt.Errorf("unsupported input dtype %q", spec.DType)
	}
}

// fillFloat32 MUST stay bit-identical to modeltests/tensor_test.go's fillFloat32.
func fillFloat32(data []float32, dist string, scale float64, rng *rand.Rand) {
	switch dist {
	case "uniform":
		for i := range data {
			data[i] = float32(rng.Float64() * scale)
		}
	case "uniform_signed":
		for i := range data {
			data[i] = float32((rng.Float64()*2.0 - 1.0) * scale)
		}
	case "normal":
		for i := range data {
			data[i] = float32(rng.NormFloat64() * scale)
		}
	case "iris":
		// Realistic Iris dataset rows spanning all 3 classes (setosa, versicolor, virginica).
		samples := [][4]float32{
			{5.1, 3.5, 1.4, 0.2}, // setosa
			{6.0, 2.7, 4.5, 1.5}, // versicolor
			{6.7, 3.1, 5.6, 2.4}, // virginica
			{4.9, 3.0, 1.4, 0.2}, // setosa
			{5.5, 2.4, 3.8, 1.1}, // versicolor
			{7.2, 3.6, 6.1, 2.5}, // virginica
		}
		for r := 0; r*4+3 < len(data); r++ {
			s := samples[r%len(samples)]
			copy(data[r*4:], s[:])
		}
	case "formula_384":
		fillFormula384(data)
	default:
		panic(fmt.Sprintf("unknown input distribution %q", dist))
	}
}

// fillFormula384 renders deterministic 384x384 grayscale math-formula images (+1 background, -1 ink)
// so autoregressive formula OCR models (e.g., PP-FormulaNet_plus-M) terminate cleanly with EOS in a
// realistic number of decoding steps. Alternating batch slots render a fraction "(1+x)/(2+y)" (~24
// tokens) and a horizontal bar (~4 tokens) to exercise mixed-length batched EOS padding.
// MUST stay bit-identical to modeltests/tensor_test.go's fillFormula384.
func fillFormula384(data []float32) {
	const w, h = 384, 384
	const imgSize = w * h
	drawRect := func(img []float32, x0, y0, x1, y1 int) {
		for y := max(0, y0); y < min(h, y1); y++ {
			for x := max(0, x0); x < min(w, x1); x++ {
				img[y*w+x] = -1.0
			}
		}
	}
	glyphs := map[rune][7]string{
		'1': {"..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."},
		'2': {".###.", "#...#", "....#", "..##.", ".#...", "#....", "#####"},
		'+': {".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."},
		'x': {".....", ".....", "#...#", ".#.#.", "..#..", ".#.#.", "#...#"},
		'y': {".....", ".....", "#...#", "#...#", ".####", "....#", ".###."},
	}
	drawGlyph := func(img []float32, ox, oy, px int, ch rune) {
		for r, row := range glyphs[ch] {
			for c := range len(row) {
				if row[c] == '#' {
					drawRect(img, ox+c*px, oy+r*px, ox+(c+1)*px, oy+(r+1)*px)
				}
			}
		}
	}
	for b := 0; (b+1)*imgSize <= len(data); b++ {
		img := data[b*imgSize : (b+1)*imgSize]
		for i := range img {
			img[i] = 1.0
		}
		if b%2 == 0 {
			const px = 7
			for i, ch := range "1+x" {
				drawGlyph(img, 120+i*6*px, 110, px, ch)
			}
			drawRect(img, 100, 185, 284, 194)
			for i, ch := range "2+y" {
				drawGlyph(img, 120+i*6*px, 215, px, ch)
			}
		} else {
			drawRect(img, 120, 180, 264, 204)
		}
	}
}

func computeStatsF32(data []float32) TensorStats {
	if len(data) == 0 {
		return TensorStats{}
	}
	minV, maxV := float64(data[0]), float64(data[0])
	var sum, sumSq float64
	for _, v := range data {
		fv := float64(v)
		if fv < minV {
			minV = fv
		}
		if fv > maxV {
			maxV = fv
		}
		sum += fv
		sumSq += fv * fv
	}
	return TensorStats{
		Min:    minV,
		Max:    maxV,
		Mean:   sum / float64(len(data)),
		L2Norm: math.Sqrt(sumSq),
	}
}

func writeF32File(path string, data []float32) error {
	buf := make([]byte, len(data)*4)
	for i, v := range data {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	return os.WriteFile(path, buf, 0o644)
}

func writeI64File(path string, data []int64) error {
	buf := make([]byte, len(data)*8)
	for i, v := range data {
		binary.LittleEndian.PutUint64(buf[i*8:], uint64(v))
	}
	return os.WriteFile(path, buf, 0o644)
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "ERROR: "+format+"\n", args...)
	os.Exit(1)
}
