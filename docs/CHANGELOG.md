## v0.5.54 - 2026-12-31

## v0.5.53 - 2026-12-30

## v0.5.52 - 2026-12-29

## v0.5.51 - 2026-12-28

## v0.5.50 - 2026-12-26

## v0.5.49 - 2026-12-17

## Unreleased

- 2026/12/30:
  - `internal/onnxgomlx/ops`:
    - Implemented the ONNX `RMSNormalization` operator (opset 23, `ops/rms_normalization.go`, tested in `ops/rms_normalization_test.go`), delegating to GoMLX's `nn.RMSNorm`: normalizes over `axis` and all the following axes in the `stash_type` dtype. `scale` is broadcast to `X` aligned to the right (unlike in the `com.microsoft::SimplifiedLayerNormalization` converter), and the output has the dtype of `scale`.

- 2026/12/24:
  - `internal/onnxgomlx/ops`:
    - Implemented the ONNX `EyeLike` operator (`ops/eyelike.go`, tested in `ops/eyelike_test.go`), delegating to GoMLX's `graph.EyeLike`: generates a rank-2 tensor with ones on the `k`-th diagonal (`T2[i, i+k]`, positive `k` above the main diagonal, negative below) and zeros elsewhere, matching the input shape. The output dtype defaults to the input dtype and can be overridden with the `dtype` attribute (including `bool`). Dynamic rows/columns (e.g. DETR-style mask builders in PaddleOCR PP-DocLayout ONNX exports) work without graph recompilation while preserving axis names; a static shape inferrer (`inferEyeLikeShape`) is registered for downstream shape materialization.

- 2026/12/23:
  - `internal/onnxgomlx`, `internal/onnxgomlx/ops`:
    - Updated `makeShapeFromProto` (`dynamicshape.go`) and `resolveLoopVaryingParamShapes` (`ops/loop.go`) to treat the ONNX `dim_param` wildcard `"?"` as an un-named dynamic dimension (unique generated axis name) instead of a literal shared symbolic axis name: per the ONNX convention `"?"` marks an unknown dimension rather than a symbolic tie, and paddle2onnx exports label every unknown axis `"?"`, so unrelated axes that happen to share it must stay independent. Previously `ValidateInputs` keyed all such axes into a single `dimValues` entry and forced them equal (so any input where two `"?"` axes differed, e.g. PaddleOCR textline-orientation cls models with `[N,3,H,W]` and `H != W`, failed with `for axis "?" (wanted dim N)`), and `Loop` tied unrelated carried `"?"` axes together across slots. Genuine named ties (e.g. repeated `"spatial"`, cross-input `"batch"`) are still enforced; added regression tests in `dynamicshape_test.go` and `ops/loop_test.go`.

- 2026/12/22:
  - `onnx`, `internal/onnxgomlx`, `internal/onnxgomlx/fusion`, `internal/onnxgomlx/ops`:
    - Implemented `docs/ConstantsInitializersAndVariables.md` (issue #165):
      - Added `onnx.TensorInfo` (with lazy `Value() (*tensors.Tensor, error)`), `onnx.TensorFilter`, and built-in `onnx.FilterLikeWeights` (`onnx/tensors.go`, `onnx/tensors_test.go`).
      - Added `WithConstantsAsVariables(filter)`, `WithInitializersAsVariables(filter)`, `IterConstants()`, and `IterInitializers()` to `onnx.Model` and `onnxgomlx.Model` (`tensors_vars.go`, `variables.go`, `graph.go`, `materialize.go`, `prettyprint.go`).
      - Default variable policy now exposes all ONNX `Initializer`s across any `GraphPath` (top-level in `/ONNX/<name>` and nested control-flow subgraphs in `/ONNX/<nodeTag>/<attrName>/<name>`, captured via `PrepareSubGraphCaptures`) and keeps all `Constant` nodes as GoMLX constants unless selected via `WithConstantsAsVariables`.
      - Updated `ScopeToONNX` to write `Constant`-backed variables back in place (`value`, `value_float`, `value_floats`, `value_int`, `value_ints`) with strict shape/dtype validation and without converting `Constant` nodes to `Graph.Initializer`.
      - Made `ShapeForName`, `IsZeroInitializer`, `QKVDense`, and `QuantizedDense` storage-agnostic via `TensorProtoForName` so `Constant`-backed weights work seamlessly with fusion.
      - Fixed constant-folded `If` in `ops/controlflow.go` to call `PrepareSubGraphCaptures` before `ConvertSubGraph` so variables inside constant-folded branches are not silently frozen as inline constants.
      - Updated `PrintVariables` and `Model.String()` to report `Constant` node count/bytes and tag `Constant`-backed variables.
  - `modeltests`:
    - Added `constants_as_variables`, `initializers_as_variables`, and `expected_variables` options to `ModelOptions` (`runner.go`, `modeltests_test.go`), and enabled `FilterLikeWeights` + exact variable-count assertions on `slanet-plus` (`389`), `pp-formulanet-plus-m` (`519`), `distilbert-sst2` (`110`), and `paddleocr-textline-cls` (`146`).

- 2026/12/21:
  - `internal/onnxgomlx`:
    - Updated `VariablesToScope` (`variables.go`) to mark non-floating-point and non-complex variables (e.g., quantized integer weights, integer shape tensors, boolean flags) with `SetTrainable(false)`, keeping them in `model.Store` as variables without making them trainable by optimizers. Added unit test `TestVariablesToScope` in `variables_test.go`.
  - `docs`:
    - Added design document `docs/ConstantsInitializersAndVariables.md` covering ONNX `Constant` nodes, `Initializer`s, GoMLX variables vs. constants, built-in filters (`FilterConstantsLikeWeights` / `FilterInitializersLikeWeights`), subgraph scoping, and in-place write-back via `ScopeToONNX`.

- 2026/12/20:
  - `internal/onnxgomlx/ops`:
    - Replaced `reshapeTargetStaticDims` with recursive symbolic shape analysis (`analyzeReshapeTarget` in `reshape.go`, wired into `Reshape`, `ConstantOfShape` in `constant.go`, and `Expand` in `shape_ops.go`; tested in `dynamic_test.go`): tracks static dims, source axis references (`Shape`, `Gather(Shape)`, `Slice(Shape)`, view wrappers), positive constant multiples (`Mul(dim, k)` → deterministic shared `#onnx_scaled_<k>_<base>` axis names), provably non-negative expressions, and PyTorch's `Where(Equal([batch, -1], [-1, -1]), [1, 1], [batch, -1])` expand idiom. Eliminates redundant runtime `-1`-inference subgraphs (`ReduceProduct`/`Div`/`Max`/`Equal`/`Where`) and identity `DynamicReshape`s, preserves `"batch"`/`"seq"` across attention `Reshape` + `MatMul` + `Expand` + `ConstantOfShape` (`PP-FormulaNet_plus-M` executed ops `-52.2%` static / `-68.7%` dynamic; `go` `dynamic` `-30.3 ms` to `340.4 ms`, `cuda` `2.79×` faster `114.7 → 41.1 ms`).
  - `internal/onnxgomlx`, `internal/onnxgomlx/fusion`:
    - Enabled ONNX pattern fusion inside `Loop` and `If` subgraph bodies (`Model.SubGraphFusions` in `onnxgomlx.go`, `fusion.go`, `graph.go`, `variables.go`, `fusion/subgraph_test.go`): recursively detects non-overlapping fusions (`QKVDense`, `DenseGelu`, `LayerNorm`, `SDPA`, etc.) on nested subgraphs with shadowing/output-consumer guards, promotes synthesized `__fused_wQKV_*` initializers to the root graph (retaining them in `FreeUnusedVariables`), captures fusion external inputs in `PrepareSubGraphCaptures`, and dispatches fused builders in `ConvertSubGraph` (reduces `PP-FormulaNet_plus-M` executed op dispatches by `-10,085` / `-8.0%` sum-of-ops and speeds up both `go` and `cuda`).
  - `internal/onnxgomlx`:
    - Added `PrepareSubGraphCaptures` and `CollectSubGraphFreeRefs` (`graph.go`) so outer-scope nodes and model-level initializers referenced by `If`/`Loop` subgraphs are resolved in the enclosing graph and captured by GoMLX closures (preserving `model.Variable` identity and avoiding per-iteration recomputation). Fixed duplicate `savedVariables` overwrite and added `subGraphProto.Input` shadowing cleanup in `ConvertSubGraph`, prevented empty `node.Output[0]` from polluting `convertedOutputs[""]` in `ConvertNode`, and updated `FreeUnusedVariables` (`variables.go`) to scan nested control-flow subgraphs.
    - Added `InspectSliceFromShape` (`materialize.go`, `ops/slice.go`) mirroring `InspectGatherFromShape` so `Slice(Shape(x), ...)` extracting static dimensions from partially dynamic tensors materializes as a compile-time constant (needed by Paddle SLANet-plus's `Slice(Shape(Slice(x))) -> Concat -> Tile`).
  - `internal/onnxgomlx/ops`:
    - Updated `convertArgMinMax` (`ranking.go`) to lower ONNX `ArgMax`/`ArgMin` directly to `graph.ArgMax`/`graph.ArgMin` (`compute.OpTypeArgMinMax`) + `InsertAxes` for `keepdims=1` instead of routing through `TopK(x, 1, axis)` (which fell back to closure-based `SortFunc` on backends without `FusedTopK`).
    - Added full ONNX `Loop` support (`loop.go`, `loop_test.go`, Phases 1 & 2 for issue #161): lowers shape-invariant and (on dynamic-shape backends such as `go` and `cuda`) varying/growing-shape loop-carried state (e.g. autoregressive MBart decoder KV caches and token histories in `PP-FormulaNet_plus-M`) to `graph.While` via fixed-point symbolic shape probing. Supports optional trip count `M`, optional initial condition `cond`, `iteration_num` (including rank-1 `[1]` Paddle declarations), zero-trip short-circuiting, outer captures, write-only single-element carried placeholders (Paddle `set_value_*` / `undefined_var_*`), single-element rank normalization (`()` vs `[1]`), fixed-trip static scan outputs, and dynamic/unbounded scan outputs accumulated via `Concatenate`.
    - Updated `convertIf` (`controlflow.go`) to align single-element branch outputs (`[1]` vs scalar `()`) to their declared `ValueInfoProto` rank.
  - `modeltests`:
    - Added `slanet-plus` (`ms://RapidAI/RapidTable`, `slanet-plus.onnx`) full-model ORT parity test (first ModelScope-hosted model in `modeltests/`), verified end-to-end on both `go` (`cos=1.00000`, `max_diff=8.23e-06`) and `cuda` (`cos=0.999996`, `max_diff=1.08e-02`), and guarded `HF_TOKEN` auth to apply only to HuggingFace repos.
    - Added `pp-formulanet-plus-m` (`opendatalab/MinerU-4_models_onnx`, `MFR/pp_formulanet_plus_m/PP-FormulaNet_plus-M.onnx`) full-model ORT parity test with deterministic synthetic math-formula inputs (`formula_384` covering both single-sample and mixed-length batched EOS padding) and dynamic batch input support (`dynamic_axes`), verified bit-exact (`i64_exact=72`) in both static and dynamic modes on `go`, `go:ops_sequential`, and `cuda` along with ORT CPU/CUDA reference benchmarks.
    - Added ORT execution-provider selection (`-provider=cpu|cuda`) and warmed-up inference benchmarking (`-bench`, `-bench_only`, `-warmup`, `-bench_iters`) to `modeltests/internal/generators/ort` (`bench.go`, `main.go`), recording median/min/mean latencies under `ort_benchmarks[<provider>]` in `spec.json` (mirrored in `modeltests/runner.go`).

- 2026/12/19:
  - `onnx`, `internal/onnxgomlx`:
    - Added `Metadata() map[string]string` to `onnx.Model` and `onnxgomlx.Model`, returning a copy of the ONNX `ModelProto.MetadataProps` key-value map (e.g. vocabularies embedded by Paddle exporters).
  - `internal/onnxgomlx`:
    - Updated `isVariableConstant` (`materialize.go`) to also accept scalar bool and float initializers that are not graph inputs as compile-time constants during shape-expression materialization. Fixes static conversion of models (e.g. Paddle-exported PP-DocLayoutV2) whose shape arithmetic uses generated-name scalar initializers (`auto.cast.*` floats, `Less.*` bools): previously those expressions could not be materialized, preventing `Tile`/`Reshape` conversion and cascading into `GridSample` dynamic-shape failures. Added regression tests in `materialize_test.go`.

- 2026/12/18:
  - `internal/onnxgomlx/ops`:
    - Added opset <= 9 attribute-style `Slice` support (`slice.go`): `convertSlice` now selects `convertLegacySlice` when the `ai.onnx` opset version is < 10, reading `starts`/`ends` and the optional `axes` (defaulting to `0..len(starts)-1`) from node attributes with steps fixed at 1 (steps were introduced in opset 10). Fixes models exported by `paddle2onnx` at opset 9 (e.g. PaddleOCR textline orientation classifier models).
    - Updated `staticSlice` (`slice.go`) to slice static axes with a static `Slice` and hand only the truly dynamic axes to the `runtimeSlice` fallback, preserving static dimensions when a single `Slice` mixes static and dynamic axes (pre-existing, affected both opset <= 9 and >= 10). Added shape assertions for dynamic-tensor slicing in `slice_test.go`.
    - Changed `staticSlice` starts/ends handling to `[]int64` end-to-end (new `onnxgomlx.GetInt64sAttrOr` and `onnxgomlx.TensorToInt64s` helpers), so open-ended bounds like `math.MaxInt64` are no longer truncated to `-1` on 32-bit platforms.

- 2026/12/17:
  - `internal/onnxgomlx/microsoft`:
    - Implemented `com.microsoft.MatMulBnb4` (`matmul_bnb4.go`, `matmul_bnb4_test.go`) supporting both NF4 (`quant_type=1`) and FP4 (`quant_type=0`): delegates row-aligned NF4 blocks (`K % block_size == 0`) to `nn.QuantizedDense` with `compute.QuantNF4` + `PackedDType: dtypes.Uint4` (swapping high-nibble-first to GoMLX's low-nibble-first order), and handles cross-row flat blocks (`K % block_size != 0`, e.g. `K=96, block_size=64` in `Xenova/convnext-tiny-224:bnb4`) and FP4 via flat-block lookup dequantization + `MatMul`.
    - Updated `com.microsoft.MatMulNBits` (`matmul_nbits.go`) to pass packed `Uint8` weights with `WeightQuantization.PackedDType` (`Uint4`/`Uint2`) instead of requiring `OpTypeBitcast` + native sub-byte `DType`, preserving 4-bit packed weights across `compute-onnx`, `compute-cuda`, and `gobackend`.

- 2026/12/16:
  - `internal/onnxgomlx/ops`:
    - Updated `convertGlobalAveragePool` (`pool.go`) to check only spatial axes (`axis >= 2`) for dynamic dimensions instead of the entire tensor shape (`x.Shape().IsDynamic()`), so models with a dynamic batch dimension and static spatial dimensions lower `GlobalAveragePool` via `graph.MeanPool` (`ReduceWindow`) instead of `ReduceAndKeep(..., ReduceMean, ...)`. Added `TestGlobalAveragePoolDynamicBatchUsesMeanPool` in `pool_test.go`.
    - Updated `ONNXGather` (`gather.go`) to use GoMLX's new `graph.GatherAxis` instead of manually transposing `data` to axis 0 and back, and updated `resizeWithCoordinates` (`resize.go`) to call `graph.GatherAxis` directly on pre-clamped non-negative coordinate indices (eliminating redundant `Less`/`Where`/`Add` normalization and full-tensor 4D transposes on `Resize`).
    - Simplified `ConvTranspose` (`conv_transpose.go`) to delegate to GoMLX's new `graph.ConvTranspose` builder instead of manually reversing/transposing weights and computing `ConvGeneral` input-dilation paddings.

- 2026/12/15:
  - `internal/onnxgomlx/fusion`:
    - Added standalone activation pattern fusion (`activation.go`, `activation_test.go`) detecting `Mul(x, HardSigmoid(x, alpha=1/6, beta=0.5))` → `activation.HardSwish(x)`, `Mul(x, Sigmoid(x))` → `activation.Swish(x)`, and standalone decomposed exact `GELU` (`0.5 * x * (1 + Erf(x / sqrt(2)))` across all 3 multiplication orders, allowing external consumers on `x`) → `activation.Gelu(x)` / `activation.GeluApproximate(x)` when forced. Eliminates 76 redundant elementwise nodes and 41% of intermediate tensor traffic on MobileNetV3-Small, and fuses standalone Conv-`GELU` blocks (e.g. 13 `GELU` blocks in PP-OCRv6).
  - `internal/onnxgomlx/ops`:
    - Updated `Clip` (`clip.go`) to emit a single `graph.Clamp` op when both `min` and `max` bounds are present (both legacy opset < 11 attributes and opset >= 11 scalar/same-shape tensor bounds), replacing separate `Max` + `Min` ops (e.g. 35 `ReLU6` layers in MobileNetV2).

## v0.5.48 - 2026-12-15

## Unreleased

- 2026/12/15:
  - `internal/onnxgomlx/ops`:
    - Added `auto_pad` (`NOTSET`, `VALID`, `SAME_UPPER`, `SAME_LOWER`) support to `Conv`, `MaxPool`, and `AveragePool` (sharing spatial padding calculation with `ConvInteger`, including dynamic spatial axes when `stride == 1`).
    - Added `ceil_mode` support to `MaxPool` and `AveragePool`.
    - Fixed `Resize` to preserve dynamic unchanged axes (e.g., dynamic batch dimension with `scale == 1`) instead of collapsing them to size 1.

## v0.5.47 - 2026-12-14

## Unreleased

- 2026/12/14:
  - `internal/onnxgomlx`:
    - Added opt-in GoMLX profiling annotation scopes (`g.PushAnnotationScope`) in `CallGraph`, `ConvertNode`, and `ensureFusionGroupConverted` when `g.AnnotationsEnabled()` is true, tagging converted ops with ONNX node names and `onnx_op`/`onnx_fusion` labels (zero overhead when profiling annotations are disabled).

## v0.5.46 - 2026-12-13

## v0.5.45 - 2026-12-08

## v0.5.44 - 2026-12-07

## Unreleased

- 2026/12/06
  - `internal/onnxgomlx/microsoft`:
    - Deduplicated per-graph `GroupQueryAttention` position IDs, RoPE `cos`/`sin` `Gather`s, shared-buffer `startPos` scalar slices, and causal masks across layers in `ctx.ConvertedOutputs`, and passed `QuerySeqLen`/`KVSeqLen` directly to `attention.Core` on single-token decode (`qSeqLen == 1`, `local_window_size <= 0`) so Split-KV FlashDecoding partitions only active KV tokens without materializing a `[B, 1, 1, kvCap]` boolean mask.
    - Upgraded `GroupQueryAttention` to support `do_rotary=1` (`cos_cache`/`sin_cache` and `rotary_interleaved`, dispatching to `FusedRoPE`), `softcap` (`ScoreSoftCap`), packed QKV, dynamic batch/sequence dimensions, and pre-allocated shared-buffer KV caches (`past_present_share_buffer` via in-place `DynamicUpdateSlice` when `past_seq_len >= total_sequence_length` alongside `seqlens_k`).
    - Updated `SimplifiedLayerNormalization` and `SkipSimplifiedLayerNormalization` to pass matching scale tensors directly into `nn.RMSNorm`, enabling fused `FusedLayerNorm(RMSNorm: true)` scale multiplication and residual-add fusion (`FuseLayerNormResidual`).
    - Updated `MatMulNBits` to preserve native `Float16`/`BFloat16` scale dtypes (avoiding per-step `Float32` casts), propagate `layers.ParamQuantizedMatmul` from scope to `QuantizedDenseConfig.QuantizedMatmul` (enabling INT8 Tensor Core MMQ on CUDA), and allow sub-byte `Bitcast` (`Uint4`/`Uint2`) whenever `OpTypeBitcast` is supported (falling back cleanly via `TryCatch` if rejected).

## v0.5.43 - 2026-12-06

## v0.5.42 - 2026-12-05

## v0.5.41 - 2026-12-04

- 2026/12/03
  - Honor the ONNX `Swish` `alpha` attribute in standalone conversion and Dense fusion (PR #149).

## v0.5.40 - 2026-12-01

## v0.5.39 - 2026-11-30

- 2026/11/30
  - Refactored ONNX operator converters and shape inferrers out of `internal/onnxgomlx` into domain-specific sub-packages (`internal/onnxgomlx/ops` for standard ONNX ops, `internal/onnxgomlx/microsoft` for `com.microsoft` contrib ops, `internal/onnxgomlx/onnxml` for `ai.onnx.ml` ops) with a unified `OpSpec`/`OpContext` registry (`internal/onnxgomlx/opregistry.go`) and a convenience `internal/onnxgomlx/all` registration package imported by `onnx/parser`.
  - Reshape ONNX `LSTM` peephole weights `P` from `[num_directions, 3*hidden_size]` to `[num_directions, 3, hidden_size]` (PR #147).
  - Supply zero biases in `LSTM` when optional input `B` is omitted, and updated `gomlx` and `go-huggingface` dependencies (PR #146).
  - Honor explicit broadcast axes on opset 1–6 `Add`, `Sub`, `Mul`, and `Div`, and guard fusion matchers against non-suffix legacy broadcast axes (PR #145).
  - Honor opset-specific `Selu` defaults during conversion and Dense fusion (PR #143).
  - Honor legacy pre-opset-11 `Clip` `min`/`max` float attributes (PR #142).

## v0.5.38 - 2026-11-29

- 2026/11/29
  - Improved `Constant` attribute handling and fusion matcher correctness across SDPA, LayerNorm, and GELU (PRs #136, #137, #138, #139, #140, #141):
    - **SDPA Softmax axis & shape inference (#136, #141)**: Respected pre-opset-13 `Softmax` default axis (`1` vs `-1`) in SDPA / QuantizedSDPA fusion, added `isLastRank` (returning `onnxgomlx.ErrShapeUnknown` when shape is unknown for non-negative axes) to accept both `-1` and positive `rank-1` axes, and added `MatMul`, `MatMulInteger`, and `DynamicQuantizeLinear` shape inference (plus dynamic-vs-static narrowing in `broadcastDimensions`) in `internal/onnxgomlx/shapes.go`.
    - **Numeric `Constant` attributes (#137, #141)**: Added `convertConstant` support for `value_float`, `value_floats`, `value_int`, and `value_ints` (including empty 1D shape-`[0]` lists), and extended `ConstantNodeToScalar` and `tryGetConstantScalarOkDepth` to handle `value_int` and single-element `value_floats`/`value_ints`.
    - **Operand ordering in fusion matchers (#138, #141)**: Enforced left-hand dynamic input ordering for `Div(x, sqrt(2))` in decomposed GELU, `Pow(diff, 2)` in decomposed LayerNorm, and post-scale `Div(qk, divisor)` in SDPA.
    - **LayerNorm reduction, epsilon, exponent, and affine guards (#139, #140, #141)**: Validated `ReduceMean` `keepdims=1` and input-form/attribute `axes` via `Model.ExtractScalarOrInts` (rejecting omitted all-axes reductions); required finite positive scalar `epsilon` (rejecting vector, zero, negative, `NaN`, and `±Inf` values); required exact `== 2` variance exponent in LayerNorm (and exact `1.0`/`0.5` constants with `tryGetConstantScalarOk` in decomposed GELU); and guarded `Mul(gamma)`/`Add(beta)` absorption in `tryMatchDecomposedLayerNorm` so non-trailing or mismatched-shape affine parameters stay outside `nn.LayerNorm` with ONNX right-aligned broadcasting.

- 2026/11/27
  - Added unified opt-in (`-modeltests`) end-to-end ONNX model parity test suite under `modeltests/` with direct ONNX Runtime (ORT) ground truth (`docs/ModelTests.md`):
    - Supports multi-backend matrices (`-backends="go;go:ops_sequential;xla:cpu;onnx:cpu"`), both static and dynamic-axis (`WithDynamicAxes`) compilation modes (`-mode=both|static|dynamic`), tier/tag/cache filters (`-max_tier`, `-tag`, `-cached_only`, `-strict`, `-set`), and per-model peak RSS / Go heap / latency summary tables.
    - Added isolated Go/ORT ground-truth generator in `modeltests/internal/generators/ort/` (own `go.mod` using `yalue/onnxruntime_go` directly without `onnx-gomlx` conversion).
    - Populated ORT golden `testdata/` (~600 KiB total) for 14 diverse models (16 variants): `knights-all-minilm-l6-v2`, `sentence-transformers-all-minilm-l6-v2` (`fp32`, `qint8_avx512`, `quint8_avx2`), `all-mpnet-base-v2`, `distilbert-sst2`, `roberta-go-emotions`, `distilbert-ner`, `jina-reranker-v1-tiny-en`, `deberta-v3-zeroshot`, `iris-decision-tree`, `resnet50`, `inception-v3`, `dino-vits16`, `segformer-b0`, and `wav2vec2-base-q4`.

## v0.5.37 - 2026/11/24

- 2026/11/24
  - Added sentinel-to-boolean attention mask conversion in SDPA fusion (`internal/onnxgomlx/fusion/sdpa_mask.go`, wired into `sdpa.go` and `quantized_sdpa.go`):
    - Recognizes structured ONNX additive mask-builder subgraphs using hard masking sentinels (`<= -1e4`, `-65504`, `-1e9`, `float32`/`bfloat16` min, `-Inf`) — including `Where(cond, sentinel, 0)` / `Where(cond, 0, sentinel)` / `Where(Cast(bool, x), sentinel, x)` (HuggingFace MiniLM/RoBERTa, `Expand(0)` / `ConstantOfShape`), `Mul(Sub(1, x), sentinel)` / `Mul(Sub(x, 1), +sentinel)` (classic BERT/RoBERTa), `Mul(Cast(float, boolOrInverted), sentinel)`, float-to-float `Cast` wrappers, and combined `Add`/`Min` of two sentinel masks — and emits a shared `Bool` attention mask directly for `attention.Core` / `FusedScaledDotProductAttention`.
    - Preserves arbitrary float additive masks and small/non-sentinel biases unchanged so exact additive semantics are maintained, while allowing backends (such as `gobackend`'s `sdpaTrimBoolKeyMask`) to skip padded KV positions losslessly.

## v0.5.36 - 2026/11/21

## v0.5.35 - 2026/11/19

- 2026/11/18
  - Updated `convertQuantizedSDPA` (`internal/onnxgomlx/fusion/quantized_sdpa.go`) to call `nn.FusedScaledDotProductAttention` with `nn.FusedSDPAConfig` instead of removed `graph.Internal*` / `graph.Backend*` APIs.

## v0.5.34 - 2026/11/17

- 2026/11/17
  - Updated `RandomNormalLike` (`internal/onnxgomlx/ops_random.go`) to pass `graph.RNGDefault` explicitly to `RNGStateFromSeedForGraph`, `RNGStateForGraph`, and `RandomNormal`, and updated `github.com/gomlx/{gomlx,compute,compute-onnx,go-xla,go-darwinml}` in `go.mod`.
  - Fixed `GridSample` dynamic/static batch alignment (`internal/onnxgomlx/ops_grid_sample.go` and `internal/onnxgomlx/shapes.go`) when one of `X` or `grid` has a static batch dimension and the other has a dynamic batch dimension (e.g., from an inferred `Reshape`), or when both have distinct dynamic batch axis names.
  - Added ONNX Runtime `com.microsoft::GatherBlockQuantized` conversion for 2/4/8-bit block-quantized embedding tables via `nn.QuantizedGather` (`internal/onnxgomlx/ops_gather_block_quantized.go`, using `PackedDType` for bit-packed `Uint8` tables) with shape inference (`internal/onnxgomlx/shapes.go`), optional `zero_points`, negative index normalization, non-divisible `block_size`, and `Float16`/`BFloat16`/`Float32` scales.
  - Updated `github.com/gomlx/compute`, `github.com/gomlx/gomlx`, `github.com/gomlx/compute-onnx`, `github.com/gomlx/go-xla`, and `github.com/gomlx/go-darwinml` dependencies in `go.mod`.
  - Fixed constant materialization of `Shape` and `Size` subgraphs for ONNX inputs with symbolic dimensions when `CallGraph` is compiled with concrete GoMLX input shapes (PR #125):
    - Passed `convertedOutputs` into `Model.nonConstantDependencies` (with nil-guards and short-circuiting for already-folded `Constant` nodes with `ConstantValue() != nil`) so static XLA/Go compilations materialize concrete input shapes instead of falling back to dynamic ops or panicking in static-only ops (`Tile`, `Split`, `Pad`, `CumSum`, etc.).
    - Added `InputsAsConstants` handling in `recursiveMaterializeConstantExpression` for constant inputs larger than `MinConstValueSizeToKeep`.
    - Extracted `NonZero` into `internal/onnxgomlx/ops_non_zero.go` and updated `convertNonZero` to fold constant expressions using `convertedOutputs` directly.
    - Added constant folding and materialization for `Gather(Shape(x), const_indices)` whenever all gathered axes of `x` are static, even when other axes of `x` (such as `batch` or `seq`) are dynamic at `Parse` time (e.g. SDPA attention scale `1 / Sqrt(Cast(Gather(Shape(Q), -1)))`) or during `WithDynamicAxes` execution.

- 2026/11/16
  - Aligned dynamic broadcasting and shape-preserving helpers with `gomlx/compute#83` and `gomlx/gomlx#495`:
    - Simplified `broadcastWithSpecs` (`internal/onnxgomlx/ops_runtime_broadcast.go`) to call `graph.DynamicBroadcastInDim` directly (removing the intermediate `DynamicReshape` axis-renaming workaround) with a zero-op fast path when shapes and axis names already match.
    - Updated `runtimeBroadcast` to narrow axes paired with any non-unit static dimension (`0` or `> 1`) to `StaticDim` (validating runtime `1`-or-match compatibility) and to preserve shared dynamic axis names on unaffected axes.
    - Updated `convertMod` and `convertSkipSimplifiedLayerNormalization` to use `runtimeBroadcast`, removed dead `onnxBroadcastToCommonShape`, and extended `reshapeTargetStaticDims` / `runtimeExpand` / `runtimeConstantOfShape` to preserve statically known dimensions from `Shape` and `Concat` shape expressions.
    - Bumped `github.com/gomlx/compute`, `github.com/gomlx/go-xla`, and `github.com/gomlx/gomlx` dependencies.
  - Added GitHub Actions CI test workflows (`.github/workflows/`) for `Linux/amd64`, `Linux/arm64`, `Darwin/arm64`, and `Windows/amd64` (standard and `GOEXPERIMENT=simd`), and bumped `github.com/gomlx/compute-onnx` to include Windows `internal/ort` support.

## v0.5.33 - 2026/11/15

## v0.5.32 - 2026/11/14

- 2026/11/14
  - Expanded ONNX operator coverage and dynamic-shape execution (reworking and integrating PR #118):
    - **New ONNX operators**: `Elu`, `LogSoftmax` (opset `< 13` and `>= 13`), `ReduceLogSumExp`, `OneHot`, `RandomNormalLike` (static and dynamic shapes via `RNGBitGenerator`), `ConvInteger` (exact `Int32` `Convolve` with scalar/per-channel zero points), `ConvTranspose` (1D/2D/3D, groups, strides, dilations, `output_padding`, `output_shape`), `GridSample` (bilinear/nearest, `zeros`/`border`/`reflection`, `align_corners`), `InstanceNormalization` (via `nn.LayerNorm` / `FusedLayerNorm`), `MatMulNBits` (2/4/8-bit block quantization via `nn.QuantizedDense` / `FusedQuantizedDense`), and ONNX-ML `TreeEnsembleClassifier` (multiclass and compact binary with `NONE`/`SOFTMAX`/`LOGISTIC` and `NaN` routing).
    - **Extended existing operators**: runtime `NonZero` (`graph.NonZero` with `[rank, count]` transposed layout, plus `Float16`/`BFloat16` constant materialization), `MaxPool` spatial `dilations`, `Einsum` ellipsis (`...`) and singleton broadcasting, and `ArgMax`/`ArgMin` `select_last_index`.
    - **Dynamic-shape execution**: runtime multidirectional broadcasting (`runtimeBroadcast` / `runtimeExpand`) for binary ops, `Where`, `Expand`, `ConstantOfShape`, and batched `MatMul`; runtime `Reshape`, `Slice` (including runtime `starts`/`ends`/`steps`), `Range`, `Pad`, `Flatten`, `Shape`, `Size`, `GlobalAveragePool`, `Gather`, `GatherElements`, `ScatterElements`, `ScatterND`, `Concat`, `QuantizeLinear`, `DequantizeLinear`, and fused `Dense`/`QKVDense`/`QuantizedDense`/`SDPA` axis alignment.
  - Replaced `UnnamedDynamicDimension` (`shapes.AnonymousAxis`) with `shapes.UniqueAxisName("#onnx")` in `internal/onnxgomlx/dynamicshape.go` so unnamed ONNX dynamic dimensions receive globally unique `#onnx_<n>` axis names that preserve self-identity across downstream graph operations.

- 2026/11/12
  - Reworked `QuantizedDense` and `QuantizedQKVDense` fusions (`internal/onnxgomlx/fusion/quantized_dense.go` and `quantized_qkv.go`) to keep `DynamicQuantizeLinear` in the graph (so quantized activations, scale, and zero point are computed once and shared across consumers) and emit `nn.QuantizedDense` with `QuantizedDenseConfig` (`XQuantization` and `WeightQuantization`, including support for non-zero weight zero points and GQA `QDim != KVDim`), re-enabling both fusion detectors with exact `DynamicQuantizeLinear` + `MatMulInteger` numerical parity.

## v0.5.31, v0.5.30 - 2026/11/11

## v0.5.29, v0.5.28, v0.5.27 - 2026/11/10

## v0.5.26 - 2026/11/08

## v0.5.25 - 2026/11/06

## v0.5.24 - 2026/11/05

## v0.5.23 - 2026/11/04

## v0.5.22, v0.5.21 - 2026/11/02

## v0.5.20 - 2026/11/01

## v0.5.19, v0.5.18 - 2026/10/31

## v0.5.17 - 2026/10/30

## v0.5.16 - 2026/10/29

## v0.5.15 - 2026/10/25

## v0.5.14 - 2026/10/10

## v0.5.13, v0.5.12 - 2026/09/13

## v0.5.11 - 2026/09/12

- 2026/09/12
  - Enabled `attention.QKVProjection` fusion in ONNX graph conversion for dynamic shapes, delegating directly to `FusedAttentionQKVProjection` instead of falling back to separate `MatMul`, `Slice`, and `Add` nodes.

## v0.5.10, v0.5.9 - 2026/09/10

## v0.5.8 - 2026/09/08

## v0.5.7 - 2026/09/06

## v0.5.6 - 2026/09/03

## v0.5.5 - 2026/09/01

## v0.5.4 - 2026/08/30

## v0.5.3 - 2026/08/29

- 2026/08/17
  - Removed `internal/protos`, and instead use `github.com/gomlx/compute-onnx/support/protos`, which is identical
    (This is because protos register globally their definitions, and we cannot have 2 definitions of the same proto)

## v0.5.2 - 2026/08/02

## v0.5.1 - 2026/07/28

# v0.5.0: Updates for GoMLX v0.28.0

# v0.4.2: Updated dependencies.

- Updated dependency to GoMLX v0.27.3 and go-huggingface v0.3.5.

# v0.4.1: API adjustment

- Updated dependency to GoMLX v0.27.1
- Package `onnx`:
  - Added `WithBaseDir()` to set the directory where to read external data files from -- if using the default 
    external data reader.
  - Added `ExternalDataReader` interface
  - Added `WithExternalDataReader()` to configure an specialized external data reader.
  - Configuration methods now return a `Model` so configuration calls can be cascaded.
- Package `onnx/parser`: 
  - `Parse(data []bytes) (*Model, error)`
  - `ParseFile(filePath string) (*Model, error)`
  - `ParseFromReader(reader io.Reader) (*Model, error)`
- Package `internal/onnxgomlx`:
  - Implemented changes in `onnx` API (see above).
  - Split default `ExternalDataReader` into package `internal/onnxgomlx/filesreader`. 

# v0.4.0: More ops and fused ops; Added support for model [Florence-2](https://huggingface.co/microsoft/Florence-2-large); `onnx` package refactored.

- Package `onnx`: split implementation into `internal/onnxgomlx/...`, `onnx` is now just a public API.
  - **API change**: it's a small change but `onnx.Model` is now an interface (it was a pointer to an object)
    and the constructors reside in `onnx/parser`.
- `Mod` operator: Supports both fmod=1 (C-style, sign follows dividend) and fmod=0 (Python-style, sign follows divisor) with broadcasting and dtype promotion
- `onnxImplicitFloatPromotion` for float-only ops (Sqrt, Exp, etc.).
- `Concat` dtype alignment: When dtype promotion is enabled, all Concat operands are cast to the first operand's dtype, preserving Int64 for shape/index tensors.
- `isVariableConstant` loosening: Float variables with "const" in the name are now accepted as materializable constants (needed when Concat dtype promotion casts Float32 constants to Int64).
- Sub-graph name shadowing fix: convertSubGraph now saves and restores parent entries in nodeOutputToNode / variableNameToValue instead of unconditionally deleting them on cleanup.
- `convertIf()` rework: Uses GoMLX's native If with closures instead of the Where-based approach.
- Added support for [Florence2 model](https://huggingface.co/microsoft/Florence-2-large); 
- Updated GoMLX dependency to v0.27.0.

# v0.3.5: New ops for various models support (Gemma, Snowflake,CLAP, etc); Many fixes and improvements.

- Added quantized fusion patterns for dense layers, QKV projections, and scaled dot-product attention (SDPA). (by @ajroetker)
- Fixed `isZeroInitializer` to handle tensors with zero-sized dimensions (e.g., `[batchSize, 0]`).
- Add ONNX operators for Gemma and Snowflake Arctic models: `ReduceL2`, `SimplifiedLayerNormalization` (RMSNorm),
  `RotaryEmbedding`, `MultiHeadAttention`.
- Simplified optional DType auto-promotion.
- Added Resize operation for "CLAP" model support.
- New Einsum op support (2 operands).
- Various bug fixes across multiple ops and sub-graph handling.
- Added ReduceMax, ReduceMin, ReduceSum, ReduceProd, and NonZero ONNX operations.
- Optional auto-promotion of dtypes in case of mismatches: this is an error
  in ONNX specification, but some Pytorch models do this. See `Model.AllowDTypePromotion()`.
- Added support for reading variables from external data files (due to proto 2/4 Gb size-limit)
- Several fixes (see logs)

# v0.3.4: Updated for GoMLX 0.26.0

- Using new github.com/gomlx/go-xla library.
- GoMLX now auto-installs XLA PJRT plugins (it can be disabled)

# v0.3.3: Basic Quantization support (@ajroetker); Updated for GoMLX 0.25.0

- Updates for GoMLX 0.25.0
- MatMulInteger quantization operation for integer matrix multiplication on quantized values. (by @ajroetker)
  - Y = (A - a_zero_point) * (B - b_zero_point)
- Clean ups (by @siherrmann)

# v0.3.2: New ops (2025/11/18) 

- Thanks to @timakey11 for this release the contribution!
- New Operators: 
  - `LayerNormalization`: Added support for the LayerNormalization operator, a key component in
    many modern neural network architectures.
  - `Split`: Implemented the Split operator, allowing tensors to be split into multiple outputs.
  - `If`: Added support for the If control flow operator, enabling conditional execution within the
    graph.
- Subgraph support: used by the `If` operator.
- New Models that we can now run :
  - https://huggingface.co/mirth/chonky_modernbert_base_1
  - https://huggingface.co/mixedbread-ai/mxbai-rerank-base-v1

# v0.3.1: Updated test dependencies

* Updated test dependencies: including go-huggingface and github.com/daulet/tokenizers to their latest versions.
* Added InceptionV3 model benchmark.
* Added support for `Pad` and `AveragePool` ONNX ops.

# v0.3.0: Updated to GoMLX v0.24.0

* Updated dependencies to GoMLX v0.24.0, and its improved directory organization.
  Since GoMLX changed the API (package directories changed), we bump the version here as well.
* Updates to README.md.

# v0.2.5 2025/08/22

* Updated dependencies to GoMLX v0.22.1
* Added Conv, MaxPool, BatchNormalization, and AverageGlobalPool operations.
* Added `Sin` and `Cos`
* Added `ScatterND` and `Trilu`
* Updated `Slice` to fully match ONNX spec

# v0.2.4 2025/06/12 

* Added support for other ONNX dtypes that require conversion during reading.
  Also added conversion when saving values back to the ONNX proto.
* Updated dependencies to GoMLX.
* Added `onnxtests.py` to help test/explore individual ONNX ops using ONNXRuntime. 
* New ops: `DequantizeLinear`, `DynamicQuantizeLinear`.

# v0.2.3 2025/05/31

* Added Save/Check values of outputs for internal/benchmarks: allows it to be
  used as a functional test during the development of GoMLX Go backend.
* Updated dependencies to latest GoMLX v0.19.5

# v0.2.2 2025/05/22

* Added Min and Max operators.
* Updated dependency to GoMLX v0.19.3.

# v0.2.1 2025/05/01

* Updated to GoMLX v0.19.1
* Included default GoMLX backends by default.

# v0.2.0 2025/02/02

* Updated to GoMLX v0.17.0
* Added bitwise operators.
* Added parallel benchmarks.
* Added benchmarks documentation.

# v0.1.5 🎄 2024/12/19 🎄

* Added `internal/bechmarks` package: See progress in https://docs.google.com/spreadsheets/d/1ikpJH6rVVHq8ES-IA8U4lkKH4XsTSpRyZewXwGTgits/edit?gid=1753191050#gid=1753191050
  * Benchmark ONNX models with XLA, ONNX Runtime (ORT), CPU and GPU
  * Very simple models
  * KnightsAnalytics/all-MiniLM-L6-v2
  * Slices (parts of) KnightsAnalytics/all-MiniLM-L6-v2
* Updated dependencies to GoMLX 0.16.1 with lots of accelerations.

# v0.1.4 - 2024/11/28

* Added Flatten op support.

# v0.1.3 - 2024/11/21

* Added ScopeToONNX (originally ContextToONNX) to save variables back to the ONNX model (in memory).
* Refactored internal/togomlx to inside onnx/ subdirectory.
* Added Model.Write and Model.SaveToFile.

# v0.1.2 - 2024/11/17

* Added LSTM op support, with a small example. 

# v0.1.1 - 2024/11/15

* Assume some variables are constant during constant-expression evaluation.
* Improved pretty-printing of attributes: include their values for small values.
* New ops: Range, Tile, CumSum, Not, Tanh, GatherElements, several standard unary and binary operators.
* Fixed ops: Where.

# v0.1.0

* First working version – for a few models.
* Constant-expression evaluation during a model build: needed for parameters that are fed dynamically 
  to ONNX but require static values in GoMLX/XLA.
