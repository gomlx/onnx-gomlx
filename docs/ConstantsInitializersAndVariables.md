# Design Doc: Constants, Initializers, and Variables in `onnx-gomlx`

**Status:** Draft (working design document)
**Date:** 2026-12-21
**Context:** [Issue #165](https://github.com/gomlx/onnx-gomlx/issues/165) — *Expose model weights stored in Constant nodes / subgraphs via `onnx.Model`*
**Related:** [`StrictVsStructuralMaterialization.md`](./StrictVsStructuralMaterialization.md)

---

## 1. Background (for Readers New to GoMLX / `onnx-gomlx`)

When converting a saved ONNX model into a GoMLX computation graph, `onnx-gomlx` must decide for every fixed tensor stored inside the `.onnx` file whether to represent it in GoMLX as:

1. **A GoMLX `model.Variable`** (stored in a `model.Store` under a `model.Scope`, referenced in graphs via `v.NodeValue(g)`), or
2. **An inline GoMLX `graph.Const`** (baked directly into the compiled computation graph).

### Why the Variable vs. Constant Distinction Matters in GoMLX

Even though ONNX treats `Graph.Initializer` tensors and `Constant` operator nodes as largely interchangeable ways to store tensor data, the choice between a **variable** and a **constant** has major consequences in GoMLX:

1. **Fine-tuning and Checkpointing:**
   - Only `model.Variable`s can be updated during training (when `v.Trainable == true`), checkpointed to/from disk, inspected or replaced programmatically in `model.Store`, or written back to the `.onnx` file via `ScopeToONNX`.
   - Inline `graph.Const` nodes are frozen into the graph and invisible to optimizers and `model.Store`.
2. **Backend Execution Efficiency (Even for Inference Only!):**
   - Several backends — notably **XLA/PJRT** — handle large inline constants poorly: embedding megabytes of weights directly as `graph.Const` bloats the compiled IR (HLO/StableHLO), slows down compilation significantly, and duplicates memory when graphs are recompiled for different input shapes.
   - Representing large weights as **GoMLX variables** — *even when you are not fine-tuning them* (including quantized integer weights) — keeps them in persistent, reusable device/host buffers, speeds up compilation, and lets backends use features such as `Exec.DonateStore` and `SharedConstants`.
3. **Graph-Building / Structural Materialization:**
   - Conversely, small tensors that describe **graph structure** (target dimensions for `Reshape`, `Slice` bounds, `Unsqueeze`/`Squeeze` axes, `Tile` repeats, `Resize` scales, `OneHot` off/on values, scalar math factors like `0.5` or `1/sqrt(d)`) *need* to be known statically while building the GoMLX graph.
   - Keeping structural/algorithmic values as GoMLX constants avoids cluttering `model.Store`, lets graph construction and fusion passes read them directly, and guarantees that fine-tuning cannot accidentally mutate algorithmic constants (such as `0.5` in GELU or `3.0` in HardSwish).

### The ONNX Ambiguity

The core difficulty is that **ONNX has no semantic flag saying "this tensor is a model weight" vs. "this tensor is a structural/algorithmic constant"**, and different ONNX exporters make opposite storage choices:

| Model | `Graph.Initializer` | `Constant` nodes |
|---|---|---|
| **SLANet-plus** (`paddle2onnx`) | **0 tensors (0 B)** | **559 tensors (~7.7 MB = 100% of model weights)** — 389 real float weights (all top-level, including `linear_6.b_0 [8]` and decoder weights captured by `Loop`), plus 170 small shape/scalar/`OneHot`/`Resize` constants (75 inside `Loop`/`If`) |
| **PP-FormulaNet_plus-M** (Torch/MinerU) | 522 tensors (590.9 MB) | 448 tensors (3.5 KB) — 417 `INT64` shape constants + 31 rank-0 `FLOAT` scalars (GELU / attention scales) |
| **SlimSAM Vision Encoder** | 180 tensors | 1,264 tensors — includes a `FLOAT [64, 64, 2]` (8,192-element) fixed coordinate grid fed into `MatMul` |
| **Grounding-DINO Base** | 1,184 tensors | 7,236 tensors — includes 41 `FLOAT [128]` sinusoidal position-embedding frequency tables fed into `Div` |
| **BERT / DistilBERT** | 104–202 tensors | 77–290 tensors — includes `INT64 [1, 512]` fixed `position_ids` tables fed into `Slice` |

Because of this:
- Today, `onnx-gomlx` treats **100% of top-level `Graph.Initializer`s as GoMLX variables** and **0% of `Constant` nodes (and 0% of subgraph initializers) as GoMLX variables**.
- On models like **SLANet-plus**, `VariablesToScope` creates an empty `model.Store`, `PrintVariables` prints nothing, large weights are baked inline as `graph.Const` (inefficient on XLA), and fine-tuning is impossible.
- Meanwhile, **no single automatic heuristic** can safely promote `Constant` nodes by default for every ONNX model:
  - A pure size threshold either misses real small biases (`linear_6.b_0` has shape `[8]`, and binary classifiers can have `[1]`) or pulls in fixed float buffers (`[64, 64, 2]` coordinate grids, `[128]` sinusoidal tables).
  - Promoting algorithmic float scalars (like GELU `0.5` or HardSwish `3.0`) as trainable variables would silently corrupt models during fine-tuning.

---

## 2. Two Orthogonal Decisions (Do Not Conflate Them)

It is important to separate two concerns that are often mixed together:

1. **GoMLX representation — Variable vs. Constant (and Trainable vs. Frozen):**
   - Which ONNX `Constant` nodes and `Initializer`s should become GoMLX `model.Variable`s (vs. inline `graph.Const`)?
   - Among GoMLX `model.Variable`s, which ones are **trainable** (`Variable.Trainable == true`)?
     - Non-floating-point / non-complex variables (e.g. quantized `Int8`/`Uint8`/`Int4`/`Uint4` weights, `Int64` tables, `Bool` flags) are still valuable as GoMLX variables for backend efficiency and inspection, **with `Trainable = false`** so optimizers do not attempt to differentiate them.
     - Floating-point / complex variables default to `Trainable = true`, and users can freeze any subset in `model.Store` via `v.SetTrainable(false)`.
2. **ONNX protobuf representation — `Constant` node vs. `Graph.Initializer`:**
   - Converting `Constant` nodes into `Graph.Initializer` entries inside the `.onnx` file is an **ONNX-to-ONNX graph rewrite** — it is completely unnecessary for GoMLX inference, fine-tuning, checkpointing, or saving updated weights back to disk.
   - A user can fine-tune weights stored in ONNX `Constant` nodes and write the updated values **directly back into those `Constant` nodes** via `ScopeToONNX`, preserving the original ONNX graph topology unchanged.

---

## 3. Proposed API Design

### 3.1 Consistent Configuration Methods on `onnx.Model`

Mirroring the existing `WithInputsAsConstants(map[string]any)` method, `onnx.Model` provides two symmetric filter hooks where **the predicate always has the same semantics: returning `true` means "treat as a GoMLX variable", returning `false` means "treat as a GoMLX constant"**:

```go
// WithConstantsAsVariables configures which ONNX Constant nodes are treated as GoMLX
// variables (uploaded by VariablesToScope, referenced via Variable.NodeValue in CallGraph,
// and written back by ScopeToONNX).
//
// Default (if never called): false for all Constant nodes (all stay GoMLX constants).
WithConstantsAsVariables(filter func(ConstantInfo) bool) Model

// WithInitializersAsVariables configures which ONNX Initializers are treated as GoMLX
// variables. Initializers for which filter returns false are treated as compile-time
// GoMLX constants (skipped by VariablesToScope and ScopeToONNX, emitted as graph.Const,
// and always eligible for constant materialization).
//
// Default (if never called): true for all top-level Initializers (all stay GoMLX variables).
WithInitializersAsVariables(filter func(InitializerInfo) bool) Model
```

Summary of defaults (100% backward-compatible):

| ONNX source | Default (method not called) | When filter returns `true` | When filter returns `false` |
|---|---|---|---|
| `Constant` node | `false` (GoMLX constant) | GoMLX `model.Variable` | GoMLX `graph.Const` |
| `Initializer` (top-level) | `true` (GoMLX variable) | GoMLX `model.Variable` | GoMLX `graph.Const` |
| `Input` | Runtime graph input | *(controlled separately via `WithInputsAsConstants`)* | |

*(Note: calling `WithConstantsAsVariables` / `WithInitializersAsVariables` should happen before `VariablesToScope` and `CallGraph`, just like `WithInputsAsConstants`.)*

### 3.2 Read-Only Inspection (`IterConstants` / `IterInitializers`)

To support weight inspection, custom decoding/post-processing tooling, and helping users inspect a model before writing a custom filter:

```go
// ConstantInfo describes an ONNX Constant node (top-level or inside a nested subgraph).
type ConstantInfo struct {
	Name        string       // ONNX output tensor name (node.Output[0])
	NodeName    string       // ONNX node name (may be empty)
	GraphPath   []string     // Empty for top-level graph; path segments for nested subgraphs
	Shape       shapes.Shape // Concrete dtype and dimensions
	ConsumerOps []string     // OpTypes directly consuming this constant
	// ... internal handle to the backing NodeProto/Model for lazy Value() loading
}

// Value lazily decodes and returns the constant's tensor value.
// Iterating metadata (Name, Shape, ConsumerOps) does not allocate or decode tensor data.
func (c ConstantInfo) Value() (*tensors.Tensor, error)
```

With an analogous `InitializerInfo` (or shared descriptor type — see Open Questions) and iterators on `onnx.Model`:

```go
IterConstants() iter.Seq[ConstantInfo]
IterInitializers() iter.Seq[InitializerInfo]
```

Having `Value()` directly on the yielded info struct means:
- Iterating over hundreds of constants to inspect names/shapes or evaluate filters is cheap (no eager tensor decoding).
- Reading a tensor value inside a nested subgraph is completely unambiguous even if two subgraphs reuse the same local output name.

### 3.3 Built-In Default Filters

While users can pass any Go closure to `WithConstantsAsVariables` or `WithInitializersAsVariables`, `package onnx` should provide reasonable built-in filters whose names clearly indicate where they belong:

- **`onnx.FilterConstantsLikeWeights(c ConstantInfo) bool`** (for `WithConstantsAsVariables`):
  Selects `Constant` nodes that look like model parameters rather than shape metadata or scalar math constants. Candidate heuristic:
  - Non-empty (`c.Shape.Size() > 0`) and `c.Shape.Rank() >= 1` (excludes rank-0 scalars like GELU `0.5`/`sqrt2`, HardSwish `3.0`, SDPA `1/sqrt(d)`),
  - Numeric weight dtype: floating-point (`Float32`, `Float16`, `BFloat16`, `Float64`) — and optionally quantized integer tensors when large enough or consumed by quantized/dequantize ops (see Open Questions),
  - Not consumed *exclusively* by structural/metadata ops (`Reshape`, `Slice`, `Resize`, `OneHot`, `Pad`, `Tile`, `Expand`, `Squeeze`, `Unsqueeze`, `TopK`, `Range`, `ConstantOfShape`).
  - *(On `slanet-plus.onnx`, this selects all 389/389 real weights including `linear_6.b_0 [8]` with 0 false positives, and 0/448 on `PP-FormulaNet_plus-M.onnx`.)*
- **`onnx.FilterInitializersLikeWeights(init InitializerInfo) bool`** (for `WithInitializersAsVariables`):
  The mirror image for models whose `Graph.Initializer` list is cluttered with small `INT64` shape/axis tensors or scalar math constants — keeps weight-like initializers as GoMLX variables while letting structural/scalar initializers become true GoMLX constants.

Users who need exact control for a specific model can either wrap a built-in filter or write a custom predicate directly:

```go
m, err := parser.ParseFile("slanet-plus.onnx")

// Option 1: use the built-in heuristic
m.WithConstantsAsVariables(onnx.FilterConstantsLikeWeights)

// Option 2: custom predicate after inspecting m.IterConstants()
m.WithConstantsAsVariables(func(c onnx.ConstantInfo) bool {
    return c.Shape.DType.IsFloat() && c.Shape.Rank() >= 1 && c.Shape.Size() > 0 &&
        !strings.HasPrefix(c.Name, "helper.")
})
```

---

## 4. Variable Naming, Scoping, and Subgraphs

### 4.1 Naming Top-Level Variables

- **Canonical name for `Constant` nodes:** always use **`node.Output[0]`**, never `node.Name` or `attr.T.Name`.
  - In `slanet-plus.onnx`, `node.Name` is `""` on all 559 `Constant` nodes, while `node.Output[0]` carries the real weight names (`conv2d_0.w_0`, `batch_norm2d_0.w_0`, `gru_cell_0.w_0`, `linear_6.b_0`).
  - In `PP-FormulaNet_plus-M.onnx`, `attr.T.Name` is `""` on all 448 `Constant` nodes, while `node.Output[0]` is always populated and unique within its graph.
- **Scope and escaping:** top-level `Constant` variables go into the **exact same scope** as top-level `Initializer` variables:
  - Scope: `scope.At(onnx.ModelScope)` (i.e. `/ONNX` when called with `store.RootScope()`).
  - Variable name: `SafeVarName(outputName)` (replacing `"/"` with `"|"`).
  - Keeping them in `/ONNX` means downstream training loops, optimizers, and checkpoints don't have to care whether the exporter stored `conv2d_0.w_0` as an `Initializer` or a `Constant` node.
  - Under ONNX SSA rules, a top-level `Constant` output name cannot collide with a top-level `Initializer` name.

### 4.2 Naming & Capturing Subgraph Variables (`Loop`, `If`, `Scan`)

Because we do **not** rewrite the ONNX protobuf, subgraph `Constant` nodes (and subgraph `Initializer`s) do not need to be hoisted into `rootGraph.Initializer` or renamed in the proto:

- **GoMLX Scope:** subgraph variables live in nested GoMLX sub-scopes under `/ONNX`, following `GraphPath`:
  - e.g. `/ONNX/<nodeTag>/<attrName>/<SafeVarName(outputName)>` (such as `/ONNX/Loop.0/body/w_0` or `/ONNX/If#0/then_branch/bias`), where `nodeTag` uses `node.Name` if non-empty, else `<OpType>#<nodeIndex>`.
  - This guarantees zero name collisions across sibling branches (`then_branch` vs. `else_branch`) or with top-level names, supports arbitrary nesting, and uses `model.Scope` idiomatically.
- **GoMLX Closure Capture:** in GoMLX, `v.NodeValue(closureG)` cannot be called directly inside a `While`/`If` closure graph (since `graph.Parameter` adds parameters to `currentFunc`). Instead, `PrepareSubGraphCaptures` pre-creates `v.NodeValue(parentG)` in the root graph for any selected variable inside `subGraphProto` (and nested subgraphs) and passes those captured `*Node`s into `ConvertSubGraph`.
- *(Note: in `slanet-plus.onnx`, all 389 weights are already top-level `Constant` nodes referenced from the `Loop` body via outer scope, so they all land directly in `/ONNX/<name>`.)*

---

## 5. Writing Back Updated Weights (`ScopeToONNX` & `SaveToFile`)

The fine-tuning round-trip workflow is:

```
VariablesToScope(scope)  →  train / fine-tune in GoMLX  →  ScopeToONNX(scope)  →  SaveToFile(path)
```

With the design above, **`ScopeToONNX` writes every GoMLX variable back to its original ONNX backing storage in place**:

1. **Initializer-backed variables** → updated in-place in their `protos.TensorProto` inside `Graph.Initializer` (or `subGraph.Initializer`) via `TensorValueToONNX`, exactly as today.
2. **Constant-backed variables** → updated in-place inside their original `Constant` node:
   - `value` attribute (`AttributeProto_TENSOR`): `TensorValueToONNX(gomlxValue, attr.T)` updates `attr.T` directly in place — **no conversion to `Graph.Initializer` needed**.
   - Scalar / 1D list attributes (`value_float`, `value_floats`, `value_int`, `value_ints`): updated in-place on `attr.F`, `attr.Floats`, `attr.I`, `attr.Ints`.
3. **Initializers filtered out as constants** (`WithInitializersAsVariables` returning `false`): skipped cleanly by both `VariablesToScope` and `ScopeToONNX` (no `"variable not found in scope"` error).
4. **Graph topology preserved:** `SaveToFile` serializes the updated `m.Proto` with the exact same node/initializer structure as the original model — fine-tuned `Constant` weights remain `Constant` nodes with their new values.

*(Note: if a `Constant` or `Initializer` uses ONNX external data files (`data_location == EXTERNAL`), `ScopeToONNX` has the same external-data considerations as today's `TensorValueToONNX`, which updates in-memory `RawData`/typed slices.)*

---

## 6. Interactions and Related Notes

1. **Trainability of Non-Float Variables (Implemented):**
   - `VariablesToScope` now marks non-floating-point and non-complex variables (`Int8`, `Uint8`, `Int32`, `Int64`, `Bool`, etc.) with `v.SetTrainable(false)`. Quantized weights remain GoMLX variables (for memory/backend efficiency and `DonateStore`/`SharedConstants`), while optimizers only differentiate floating-point/complex variables.
2. **Interaction with [`StrictVsStructuralMaterialization.md`](./StrictVsStructuralMaterialization.md):**
   - Any initializer for which `WithInitializersAsVariables` returns `false` is treated as a true constant — always foldable in both structural and data-path optimizations, with zero risk of staleness.
   - Any `Constant` for which `WithConstantsAsVariables` returns `true` enters the variable table, so strict materialization during training protects it from data-path folding (even for small biases like `[8]` or `[1]`).
3. **Fusion Detectors (`QKVDense`, `QuantizedDense`):**
   - Currently `fusion/qkvdense.go` and `fusion/quantized_dense.go` read weight protos exclusively from `m.VariableNameToValue`. Adding a shared helper to fetch a `*protos.TensorProto` from either an `Initializer` or a `Constant` node lets fusion work regardless of ONNX storage format (without rewriting `m.Proto`).
4. **Constant-Folded `If` Bug to Fix:**
   - In `internal/onnxgomlx/ops/controlflow.go`, when `If`'s condition is statically known, `ConvertSubGraph` is called without `PrepareSubGraphCaptures`, causing `ConvertSubGraph` to emit `Const(g, tensor)` instead of `v.NodeValue(g)` for variables referenced inside the taken branch. This should be fixed when implementing variable-backed constants/subgraphs.
5. **Autodiff Caveat for `Loop` Models:**
   - `gomlx/core/autodiff` currently implements VJP for `If`, but not yet for `While` (`Loop`). Exposing `Constant` weights on `Loop`-based models (like SLANet-plus) immediately enables inspection, checkpointing, efficient XLA variable buffers, weight editing, and fine-tuning of non-loop layers (e.g. backbone/encoder); end-to-end backpropagation *through* a `Loop` body additionally requires `While` VJP in `gomlx`.

---

## 7. Open Questions (For Ongoing Discussion)

1. **Shared vs. separate descriptor types:** Should `ConstantInfo` and `InitializerInfo` be distinct types, aliases to a shared `TensorInfo` / `ValueInfo` struct, or separate structs with identical fields? (A shared struct—or type aliases—would let a single user predicate work for both `WithConstantsAsVariables` and `WithInitializersAsVariables`.)
2. **Quantized integer weights in `FilterConstantsLikeWeights` / `FilterInitializersLikeWeights`:** Should the `"LikeWeights"` filters include quantized integer tensors (e.g. `Int8`/`Uint8`/`Int4`/`Uint4` with `Size() >= threshold` or consumed by `MatMulInteger`/`QLinear*`/`DequantizeLinear`/`ConvInteger`/`MatMulNBits`) so large quantized constants also benefit from XLA variable storage (with `Trainable = false`)?
3. **Subgraph initializers (`subGraph.Initializer`):** Should `WithInitializersAsVariables` apply to nested subgraph initializers as well, or default to `true` only for top-level initializers (to preserve exact backward compatibility) with subgraph initializers opt-in or governed by the same filter?
4. **Re-detecting fusions after `WithConstantsAsVariables` / `WithInitializersAsVariables`:** Since `Parse` runs optimization passes and fusion detection up front, if a user calls `WithConstantsAsVariables` after `ParseFile`, should those setters re-run `detectFusionPatterns()` or should fusion detectors stay agnostic to the constant-vs-variable split (deferring constant/variable lookup to `Emit` time)?

---

## Appendix A: Why Not Make `FilterConstantsLikeWeights` / `FilterInitializersLikeWeights` the Default?

It is tempting to default `WithConstantsAsVariables` to `FilterConstantsLikeWeights` and `WithInitializersAsVariables` to `FilterInitializersLikeWeights` so that Paddle-style exports like `slanet-plus.onnx` work without extra configuration and junk initializers (like `helper.constant.*` in `PP-OCRv6` or `/model/constants/FLOAT/*` in `embeddinggemma-2`) are excluded automatically.

We intentionally decided **against** heuristic defaults — keeping the literal, ONNX-faithful defaults (`Constant` → GoMLX constant, `Initializer` → GoMLX variable) — for four concrete reasons observed on real models and existing tests:

1. **Scalar (`Rank == 0`) trainable parameters in `Graph.Initializer` would silently become frozen:**
   - Real models use scalar learnable parameters stored as initializers (e.g., CLIP's `logit_scale`, single-channel PReLU slopes, LayerScale / residual gates, binary-head biases).
   - Even `onnx-gomlx`'s own `internal/onnxgomlx/linear_test.go` has a rank-0 scalar float bias `B` in `Graph.Initializer` that is read from `scope.At(onnx.ModelScope).GetVariable("B")`, updated, and written back via `ScopeToONNX`.
   - Any heuristic that filters out scalar initializers would silently hide those parameters from `model.Store`.
2. **Large non-weight `Constant` buffers would silently become *trainable* variables:**
   - `slimsam/vision_encoder.onnx` stores a fixed `FLOAT [64, 64, 2]` coordinate grid in a `Constant` node consumed by `MatMul`.
   - `grounding-dino-base` stores 41 `FLOAT [128]` sinusoidal positional-encoding frequency tables in `Constant` nodes consumed by `Div`.
   - Promoting them by default would silently make fixed geometric/mathematical lookup tables trainable and corrupt them during fine-tuning.
3. **Quantized integer initializers must stay variables for backend performance:**
   - Models such as `embeddinggemma-2-ONNX` (`294` `UINT8`/`INT8` initializers) and `qwen3-4B-int4` (`253` quantized initializers) store gigabytes of quantized weights as integer initializers. If a default initializer filter ever misclassified them as constants, backends like XLA would attempt to inline gigabytes of weights as `graph.Const`.
   - Because `VariablesToScope` already marks non-float/non-complex variables with `SetTrainable(false)` and `materialize.go` already folds small integer/boolean initializers when needed for shapes, leaving all initializers as variables by default is already safe for fine-tuning and quantized models.
4. **Backward compatibility with `CallGraph(nil, ...)` and saved checkpoints:**
   - Inference callers and unit tests that pass `scope == nil` to `CallGraph` for models with 0 initializers and float `Constant` nodes would start panicking (`model has variables, but a nil scope was given`).
   - Users loading an existing GoMLX checkpoint (without calling `VariablesToScope`) for a model like `slimsam` or `grounding-dino` would suddenly fail with missing-variable errors for newly promoted `Constant` nodes.

### Discoverability Without Magic

Keeping the defaults literal yields a one-sentence, completely predictable rule:

> *By default, ONNX `Initializer`s become GoMLX variables and ONNX `Constant` nodes become GoMLX constants. Override either explicitly with `WithInitializersAsVariables` or `WithConstantsAsVariables` (for example, using `onnx.FilterInitializersLikeWeights` / `onnx.FilterConstantsLikeWeights`).*

To ensure users loading Paddle-style models like `slanet-plus.onnx` immediately discover the option without guessing, `PrintVariables` and `Model.String()` can report the count and total byte size of `Constant` nodes alongside initializers (e.g., pointing to `WithConstantsAsVariables` when large constant tensors are present).
