// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"time"

	ort "github.com/yalue/onnxruntime_go"
)

type benchConfig struct {
	Provider   string
	Enabled    bool
	BenchOnly  bool
	Warmup     int
	Iters      int
	ORTVersion string
}

type benchSummaryRow struct {
	Model    string
	Variant  string
	Provider string
	Case     string
	Stats    BenchStats
}

func normalizeProvider(raw string) (string, error) {
	p := strings.ToLower(strings.TrimSpace(raw))
	switch p {
	case "", "cpu":
		return "cpu", nil
	case "cuda":
		return "cuda", nil
	default:
		return "", fmt.Errorf("unsupported -provider=%q (expected 'cpu' or 'cuda')", raw)
	}
}

func providerLabel(provider string) string {
	switch provider {
	case "cuda":
		return "CUDA"
	default:
		return "CPU"
	}
}

func newORTSession(onnxPath string, inNames, outNames []string, provider string) (*ort.DynamicAdvancedSession, error) {
	opts, err := ort.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("NewSessionOptions: %w", err)
	}
	defer func() { _ = opts.Destroy() }()

	if provider == "cuda" {
		cudaOpts, err := ort.NewCUDAProviderOptions()
		if err != nil {
			return nil, fmt.Errorf("NewCUDAProviderOptions: %w", err)
		}
		defer func() { _ = cudaOpts.Destroy() }()
		if err := opts.AppendExecutionProviderCUDA(cudaOpts); err != nil {
			return nil, fmt.Errorf("AppendExecutionProviderCUDA: %w", err)
		}
	}
	return ort.NewDynamicAdvancedSession(onnxPath, inNames, outNames, opts)
}

func roundMs(d time.Duration) float64 {
	ms := float64(d) / float64(time.Millisecond)
	return math.Round(ms*1000) / 1000
}

func computeBenchStats(samples []time.Duration) BenchStats {
	if len(samples) == 0 {
		return BenchStats{}
	}
	sorted := slices.Clone(samples)
	slices.Sort(sorted)
	var median time.Duration
	mid := len(sorted) / 2
	if len(sorted)%2 == 1 {
		median = sorted[mid]
	} else {
		median = (sorted[mid-1] + sorted[mid]) / 2
	}
	var sum time.Duration
	for _, s := range sorted {
		sum += s
	}
	mean := sum / time.Duration(len(sorted))
	return BenchStats{
		MedianMs: roundMs(median),
		MinMs:    roundMs(sorted[0]),
		MeanMs:   roundMs(mean),
	}
}

func benchTensorCase(session *ort.DynamicAdvancedSession, inVals []ort.Value, numOutputs, warmup, iters int) (BenchStats, error) {
	outVals := make([]ort.Value, numOutputs)
	destroyOutputs := func() {
		for i, v := range outVals {
			if v != nil {
				_ = v.Destroy()
				outVals[i] = nil
			}
		}
	}

	for w := range warmup {
		if err := session.Run(inVals, outVals); err != nil {
			destroyOutputs()
			return BenchStats{}, fmt.Errorf("warmup %d: %w", w, err)
		}
		destroyOutputs()
	}

	samples := make([]time.Duration, 0, iters)
	for it := range iters {
		start := time.Now()
		err := session.Run(inVals, outVals)
		elapsed := time.Since(start)
		destroyOutputs()
		if err != nil {
			return BenchStats{}, fmt.Errorf("bench iter %d: %w", it, err)
		}
		samples = append(samples, elapsed)
	}
	return computeBenchStats(samples), nil
}

func makeTextORTInputs(inNames []string, batch, seqLen int64, ids, mask, types []int64) ([]ort.Value, error) {
	shape := ort.NewShape(batch, seqLen)
	inVals := make([]ort.Value, len(inNames))
	cleanup := func() {
		for _, v := range inVals {
			if v != nil {
				_ = v.Destroy()
			}
		}
	}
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
			cleanup()
			return nil, fmt.Errorf("unexpected text model input %q", name)
		}
		t, err := ort.NewTensor(shape, data)
		if err != nil {
			cleanup()
			return nil, fmt.Errorf("NewTensor(%s): %w", name, err)
		}
		inVals[i] = t
	}
	return inVals, nil
}

func benchTextVariant(
	session *ort.DynamicAdvancedSession,
	inNames []string,
	cases []TextCase,
	maxLen int,
	bIDs, bMask, bTypes []int64,
	bcfg benchConfig,
) (*ORTBenchmark, error) {
	// Pre-create single-sentence input tensors so timing reflects pure ORT execution.
	singleInputs := make([][]ort.Value, len(cases))
	defer func() {
		for _, vals := range singleInputs {
			for _, v := range vals {
				if v != nil {
					_ = v.Destroy()
				}
			}
		}
	}()
	for i, c := range cases {
		vals, err := makeTextORTInputs(inNames, 1, int64(len(c.InputIDs)), c.InputIDs, c.AttentionMask, c.TokenTypeIDs)
		if err != nil {
			return nil, err
		}
		singleInputs[i] = vals
	}

	outVals := make([]ort.Value, 1)
	destroyOut := func() {
		if outVals[0] != nil {
			_ = outVals[0].Destroy()
			outVals[0] = nil
		}
	}
	runAllSingles := func() (time.Duration, error) {
		var total time.Duration
		for _, vals := range singleInputs {
			start := time.Now()
			err := session.Run(vals, outVals)
			total += time.Since(start)
			destroyOut()
			if err != nil {
				return 0, err
			}
		}
		return total, nil
	}

	for w := range bcfg.Warmup {
		if _, err := runAllSingles(); err != nil {
			return nil, fmt.Errorf("single_all warmup %d: %w", w, err)
		}
	}
	singleSamples := make([]time.Duration, 0, bcfg.Iters)
	for it := range bcfg.Iters {
		d, err := runAllSingles()
		if err != nil {
			return nil, fmt.Errorf("single_all bench iter %d: %w", it, err)
		}
		singleSamples = append(singleSamples, d)
	}
	singleStats := computeBenchStats(singleSamples)

	batchInputs, err := makeTextORTInputs(inNames, int64(len(cases)), int64(maxLen), bIDs, bMask, bTypes)
	if err != nil {
		return nil, err
	}
	defer func() {
		for _, v := range batchInputs {
			if v != nil {
				_ = v.Destroy()
			}
		}
	}()
	batchStats, err := benchTensorCase(session, batchInputs, 1, bcfg.Warmup, bcfg.Iters)
	if err != nil {
		return nil, fmt.Errorf("batch: %w", err)
	}

	return &ORTBenchmark{
		Provider:       bcfg.Provider,
		RuntimeVersion: fmt.Sprintf("onnxruntime %s (%s)", bcfg.ORTVersion, providerLabel(bcfg.Provider)),
		WarmupRuns:     bcfg.Warmup,
		BenchIters:     bcfg.Iters,
		TotalMedianMs:  math.Round((singleStats.MedianMs+batchStats.MedianMs)*1000) / 1000,
		Cases: map[string]BenchStats{
			"single_all": singleStats,
			"batch":      batchStats,
		},
		MeasuredAt: time.Now().UTC().Format(time.RFC3339),
	}, nil
}

func loadExistingSpec(specPath string) (*ModelSpec, error) {
	data, err := os.ReadFile(specPath)
	if err != nil {
		return nil, err
	}
	var spec ModelSpec
	if err := json.Unmarshal(data, &spec); err != nil {
		return nil, err
	}
	return &spec, nil
}

func printBenchSummary(rows []benchSummaryRow) {
	if len(rows) == 0 {
		return
	}
	fmt.Println("\n=== ORT Inference Benchmark Summary ===")
	fmt.Printf("%-28s %-12s %-8s %-14s %10s %10s %10s\n",
		"Model", "Variant", "Provider", "Case", "Median(ms)", "Min(ms)", "Mean(ms)")
	fmt.Println(strings.Repeat("-", 98))
	for _, r := range rows {
		fmt.Printf("%-28s %-12s %-8s %-14s %10.3f %10.3f %10.3f\n",
			r.Model, r.Variant, r.Provider, r.Case, r.Stats.MedianMs, r.Stats.MinMs, r.Stats.MeanMs)
	}
}
