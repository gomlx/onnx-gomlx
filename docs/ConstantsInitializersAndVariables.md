# Design Doc: Constants, Initializers, and Variables in `onnx-gomlx`

**Status:** Implemented
**Date:** 2026-12-22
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

### ONNX Subgraphs and `GraphPath`

An ONNX model always has a top-level `GraphProto`, and control-flow operators (`Loop`, `If`, `Scan`) embed nested **subgraphs** inside node attributes (such as a `Loop`'s `body` or an `If`'s `then_branch` and `else_branch`). Each nested subgraph is itself a full `GraphProto` and can define its own `Initializer` list and `Constant` nodes, which may even reuse tensor names from the outer graph or sibling branches.

Throughout this document, **`GraphPath`** identifies which graph a tensor belongs to:
- An empty slice (`nil` / `[]string{}`) means the **top-level model graph**.
- A non-empty slice lists the nesting path of `<nodeTag>` and `<attrName>` segments leading to a nested subgraph — for example `["Loop.0", "body"]` or `["Loop.0", "body", "If#0", "then_branch"]` (where `<nodeTag>` is `node.Name` if set, or `<OpType>#<nodeIndex>` otherwise).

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
- Today, `onnx-gomlx` only exposes top-level `Graph.Initializer`s as GoMLX variables and treats 0% of `Constant` nodes (and 0% of nested subgraph initializers) as variables — the latter was an oversight from before control-flow/closure support was added. Under this design, the default is updated to treat **all `Graph.Initializer`s (irrespective of `GraphPath`) as GoMLX variables** and **all `Constant` nodes (irrespective of `GraphPath`) as GoMLX constants**, with opt-in filters to override either.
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

### 3.1 Shared Descriptor (`TensorInfo`) & Read-Only Inspection

Both `Constant` nodes and `Initializer`s share a single descriptor type `onnx.TensorInfo` and predicate type `onnx.TensorFilter`, so the exact same predicate can be reused for both constants and initializers:

```go
// TensorInfo describes a fixed tensor stored in an ONNX model — either a Graph.Initializer
// (top-level or inside a nested subgraph) or an ONNX Constant node.
type TensorInfo struct {
	Name        string       // ONNX tensor name (initializer Name, or Constant node Output[0])
	NodeName    string       // ONNX node name for Constant nodes (may be empty; empty for Initializers)
	GraphPath   []string     // Empty for top-level graph; path segments for nested subgraphs
	Shape       shapes.Shape // Concrete dtype and dimensions
	ConsumerOps []string     // OpTypes directly consuming this tensor
	IsConstant  bool         // True if backed by a Constant node; false if backed by an Initializer
	// ... internal handle to the backing proto/Model for lazy Value() loading
}

// Value lazily decodes and returns the tensor's value.
// Iterating metadata (Name, Shape, ConsumerOps) does not allocate or decode tensor data.
func (t TensorInfo) Value() (*tensors.Tensor, error)

// TensorFilter selects which ONNX tensors are treated as GoMLX variables (returning true)
// versus compile-time GoMLX constants (returning false).
type TensorFilter = func(TensorInfo) bool
```

*(Using a type alias `type TensorFilter = func(TensorInfo) bool` allows callers to pass both named functions like `onnx.FilterLikeWeights` and inline `func(onnx.TensorInfo) bool` closures without type conversions.)*

To support weight inspection, custom decoding/post-processing tooling, and inspecting a model before writing a custom filter, `onnx.Model` exposes two read-only iterators:

```go
// IterConstants iterates over all ONNX Constant nodes (top-level and inside nested subgraphs).
IterConstants() iter.Seq[TensorInfo]

// IterInitializers iterates over all ONNX Initializers (top-level and inside nested subgraphs).
IterInitializers() iter.Seq[TensorInfo]
```

Having `Value()` directly on the yielded `TensorInfo` means:
- Iterating over hundreds of tensors to inspect names/shapes or evaluate filters is cheap (no eager tensor decoding).
- Reading a tensor value inside a nested subgraph is completely unambiguous even if two subgraphs reuse the same local output name.

### 3.2 Consistent Configuration Methods on `onnx.Model`

Mirroring the existing `WithInputsAsConstants(map[string]any)` method, `onnx.Model` provides two symmetric filter hooks using the **same `TensorFilter` type and semantics — returning `true` means "treat as a GoMLX variable", returning `false` means "treat as a GoMLX constant"**:

```go
// WithConstantsAsVariables configures which ONNX Constant nodes (top-level and inside nested
// subgraphs) are treated as GoMLX variables (uploaded by VariablesToScope, referenced via
// Variable.NodeValue in CallGraph, and written back by ScopeToONNX).
//
// Default (if never called): false for all Constant nodes (all stay GoMLX constants).
WithConstantsAsVariables(filter TensorFilter) Model

// WithInitializersAsVariables configures which ONNX Initializers (top-level and inside nested
// subgraphs) are treated as GoMLX variables. Initializers for which filter returns false are
// treated as compile-time GoMLX constants (skipped by VariablesToScope and ScopeToONNX,
// emitted as graph.Const, and always eligible for constant materialization).
//
// Default (if never called): true for all Initializers at any GraphPath (top-level and nested
// subgraphs). Filters may inspect TensorInfo.GraphPath to treat top-level and subgraph
// initializers differently if desired.
WithInitializersAsVariables(filter TensorFilter) Model
```

Summary of defaults:

| ONNX source | Default (method not called) | When filter returns `true` | When filter returns `false` |
|---|---|---|---|
| `Constant` node (any `GraphPath`) | `false` (GoMLX constant) | GoMLX `model.Variable` | GoMLX `graph.Const` |
| `Initializer` (any `GraphPath`) | `true` (GoMLX variable) | GoMLX `model.Variable` | GoMLX `graph.Const` |
| `Input` | Runtime graph input | *(controlled separately via `WithInputsAsConstants`)* | |

*(Note: calling `WithConstantsAsVariables` / `WithInitializersAsVariables` should happen before `VariablesToScope` and `CallGraph`, just like `WithInputsAsConstants`.)*

### 3.3 Built-In Default Filter (`onnx.FilterLikeWeights`)

Because both configuration methods accept the same `TensorFilter`, a single built-in filter works for both `WithConstantsAsVariables` and `WithInitializersAsVariables`:

- **`onnx.FilterLikeWeights(t TensorInfo) bool`**:
  Selects tensors that look like model parameters (floating-point weights/biases/norm stats, or quantized integer weights) rather than shape metadata or scalar math constants:
  1. Must be valid and have more than 1 element (`t.Shape.Ok() && t.Shape.Size() > 1`, excluding empty tensors, rank-0 scalars like GELU `0.5`/`sqrt2`, HardSwish `3.0`, SDPA `1/sqrt(d)`, and single-element `[1]`/`[1, 1]` scalar placeholders such as Paddle's `undefined_var_*` or `helper.constant.*`).
  2. Must **not** be consumed *exclusively* by structural/metadata ops (`Resize`, `OneHot`, `Pad`, `Range`, `ConstantOfShape`). *(Ops like `Slice`, `Reshape`, `Unsqueeze`, `Squeeze`, `Tile`, `Expand`, `TopK`, and `Split` are intentionally not excluded here because their structural inputs are `Int64`/`Int32` — already excluded by dtype — while their data input can be a genuine float weight or positional embedding table.)*
  3. Dtype check:
     - **Floating-point / complex** (`Float32`, `Float16`, `BFloat16`, `Float64`, `Complex64`, `Complex128`): included (`Trainable = true` in `VariablesToScope`).
     - **Quantized integer weights:**
       - 8-bit and sub-byte integer tensors (`Int8`, `Uint8`, `Int4`, `Uint4`, `Int2`, `Uint2`) — included (with `Trainable = false` in `VariablesToScope`) so quantized weights stay GoMLX variables for XLA/backend buffer efficiency.
       - `Int16` / `Uint16` / `Int32` tensors when consumed by quantized ops (`DequantizeLinear`, `MatMulInteger`, `QLinearMatMul`, `ConvInteger`, `QLinearConv`, `MatMulNBits`, `MatMulBnb4`, `GatherBlockQuantized`) — covers quantized 16-bit weights and `Int32` quantized biases.
     - `Int64` and `Bool` tensors are excluded (so fixed tables like BERT's `INT64 [1, 512]` `position_ids` remain constants).
  - *(Verified in `modeltests`: on `slanet-plus`, this selects all **389/389** real weights including `linear_6.b_0 [8]` with 0 false positives; on `pp-formulanet-plus-m`, **519** variables (`513` float weights + `6` fused QKV, dropping `9` int64/bool initializers and all `448` constants); on `distilbert-sst2`, **110** variables (`104` float weights + `6` fused QKV, dropping all `153` constants including `INT64 [1, 512]` `position_ids`).)*

Users who need exact control for a specific model can either wrap `FilterLikeWeights` or write a custom predicate directly:

```go
m, err := parser.ParseFile("slanet-plus.onnx")

// Option 1: use the built-in heuristic for constants (and optionally initializers)
m.WithConstantsAsVariables(onnx.FilterLikeWeights)

// Option 2: custom predicate after inspecting m.IterConstants()
m.WithConstantsAsVariables(func(t onnx.TensorInfo) bool {
    return onnx.FilterLikeWeights(t) && len(t.GraphPath) == 0 && !strings.HasPrefix(t.Name, "helper.")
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

With the design above, **`ScopeToONNX` writes every GoMLX variable back to its original ONNX backing storage in place**, validating exact **shape and dtype compatibility** before copying:

1. **Initializer-backed variables** → updated in-place in their `protos.TensorProto` inside `Graph.Initializer` (or `subGraph.Initializer`) via `TensorValueToONNX` (which already validates `shape.Equal(t.Shape())`), exactly as today.
2. **Constant-backed variables** → updated in-place inside their original `Constant` node:
   - `value` attribute (`AttributeProto_TENSOR`): `TensorValueToONNX(gomlxValue, attr.T)` validates shape & dtype and updates `attr.T` directly in place — **no conversion to `Graph.Initializer` needed**.
   - Scalar / 1D list attributes: validated strictly for matching dtype and shape before updating in place:
     - `value_float`: must be `Float32` scalar (`Rank == 0`) → updates `attr.F`.
     - `value_floats`: must be `Float32` 1D with `Dim(0) == len(attr.Floats)` → updates `attr.Floats`.
     - `value_int`: must be `Int64` scalar (`Rank == 0`) → updates `attr.I`.
     - `value_ints`: must be `Int64` 1D with `Dim(0) == len(attr.Ints)` → updates `attr.Ints`.
     - Any mismatch returns a descriptive error without mutating the proto.
3. **Initializers filtered out as constants** (`WithInitializersAsVariables` returning `false`): skipped cleanly by both `VariablesToScope` and `ScopeToONNX` (no `"variable not found in scope"` error).
4. **Graph topology preserved:** `SaveToFile` serializes the updated `m.Proto` with the exact same node/initializer structure as the original model — fine-tuned `Constant` weights remain `Constant` nodes with their new values.

*(Note: if a `Constant` or `Initializer` uses ONNX external data files (`data_location == EXTERNAL`), `ScopeToONNX` has the same external-data considerations as today's `TensorValueToONNX`, which updates in-memory `RawData`/typed slices.)*

---

## 6. Interactions and Implementation Notes

1. **Trainability of Non-Float Variables (Implemented):**
   - `VariablesToScope` marks non-floating-point and non-complex variables (`Int8`, `Uint8`, `Int32`, `Int64`, `Bool`, etc.) with `v.SetTrainable(false)`. Quantized weights remain GoMLX variables (for memory/backend efficiency and `DonateStore`/`SharedConstants`), while optimizers only differentiate floating-point/complex variables.
2. **Interaction with [`StrictVsStructuralMaterialization.md`](./StrictVsStructuralMaterialization.md):**
   - Any initializer for which `WithInitializersAsVariables` returns `false` is treated as a true constant — always foldable in both structural and data-path optimizations, with zero risk of staleness.
   - Any `Constant` for which `WithConstantsAsVariables` returns `true` enters the variable table, so strict materialization during training protects it from data-path folding (even for small biases like `[8]` or `[1]`).
3. **Storage-Agnostic Fusion Detectors (`QKVDense`, `QuantizedDense`) (Implemented):**
   - `fusion/qkvdense.go`, `fusion/quantized_dense.go`, `shapes.go` (`ShapeForName`), and `variables.go` (`IsZeroInitializer`) now use storage-agnostic `TensorProtoForName` / `Constant`-node lookup (supporting both `Initializer` and `Constant` nodes) and resolve variable-vs-constant `*graph.Node`s at `CallGraph`/`Emit` time.
   - *(Note on `QKVDense` + fine-tuning: because `QKVDense` pre-concatenates `wQ`/`wK`/`wV` into a synthesized `__fused_wQKV_*` initializer, models being fine-tuned with `ScopeToONNX` should disable fusion via `DisableFusion()` — this applies identically to initializer-backed and constant-backed models.)*
4. **Constant-Folded `If` Capture Fix (Implemented):**
   - `internal/onnxgomlx/ops/controlflow.go` now calls `PrepareSubGraphCaptures` before `ConvertSubGraph` on constant-folded `If` branches, ensuring both outer-scope and subgraph-local variables inside the taken branch use `v.NodeValue(g)` rather than freezing as `Const(g, tensor)`.
5. **Autodiff Caveat for `Loop` Models:**
   - `gomlx/core/autodiff` currently implements VJP for `If`, but not yet for `While` (`Loop`). Exposing `Constant` weights on `Loop`-based models (like SLANet-plus) immediately enables inspection, checkpointing, efficient XLA variable buffers, weight editing, and fine-tuning of non-loop layers (e.g. backbone/encoder); end-to-end backpropagation *through* a `Loop` body additionally requires `While` VJP in `gomlx`.

---

## 7. Summary of Agreed Design Decisions (From [#165](https://github.com/gomlx/onnx-gomlx/issues/165) Review)

1. **Single shared descriptor & filter type:** Use `onnx.TensorInfo` and `onnx.TensorFilter` (`func(TensorInfo) bool`) across both `WithConstantsAsVariables` and `WithInitializersAsVariables`, with a single built-in `onnx.FilterLikeWeights` predicate.
2. **Quantized integer weights included in `FilterLikeWeights`:** Include 8-bit/sub-byte integer weight tensors (and 16/32-bit tensors consumed by quantized ops) so they benefit from variable storage on XLA/other backends while staying `Trainable = false`.
3. **Subgraph initializers:** `IterInitializers()`, `WithInitializersAsVariables`, and `WithConstantsAsVariables` all operate across any `GraphPath` (top-level and nested subgraphs alike). By default, **all** `Initializer`s (at any `GraphPath`) become GoMLX variables (fixing the earlier oversight from before control-flow/closure support existed) and all `Constant` nodes stay GoMLX constants; `TensorInfo.GraphPath` is exposed so filters can condition on it if needed.
4. **Fusion lookup:** Make fusion weight lookup storage-agnostic (supporting both `Initializer` and `Constant` nodes) and defer variable-vs-constant node emission to `CallGraph` / `Emit` time.
5. **In-place `ScopeToONNX` write-back:** Support `value`, `value_float`, `value_floats`, `value_int`, and `value_ints` in place with strict shape and dtype validation.
6. **Literal defaults kept:** `FilterLikeWeights` stays opt-in (see Appendix A).

---

## Appendix A: Why Not Make `FilterLikeWeights` the Default?

It is tempting to default `WithConstantsAsVariables` and `WithInitializersAsVariables` to `onnx.FilterLikeWeights` so that Paddle-style exports like `slanet-plus.onnx` work without extra configuration and junk initializers (like `helper.constant.*` in `PP-OCRv6` or `/model/constants/FLOAT/*` in `embeddinggemma-2`) are excluded automatically.

We intentionally decided **against** heuristic defaults — keeping the literal, ONNX-faithful defaults (`Constant` → GoMLX constant, `Initializer` → GoMLX variable across any `GraphPath`) — for four concrete reasons observed on real models and existing tests:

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

> *By default, ONNX `Initializer`s (at any `GraphPath`) become GoMLX variables and ONNX `Constant` nodes become GoMLX constants. Override either explicitly with `WithInitializersAsVariables` or `WithConstantsAsVariables` (for example, using `onnx.FilterLikeWeights`).*

To ensure users loading Paddle-style models like `slanet-plus.onnx` immediately discover the option without guessing, `PrintVariables` and `Model.String()` can report the count and total byte size of `Constant` nodes alongside initializers (e.g., pointing to `WithConstantsAsVariables` when large constant tensors are present).
