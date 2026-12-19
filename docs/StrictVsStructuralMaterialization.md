# Design Doc: Strict vs. Structural Constant Materialization

**Status:** Draft (for discussion)
**Date:** 2026-12-19
**Context:** Follow-up to PR #160 (`materialize: accept scalar bool/float initializers in shape expressions`)

---

## 1. Background & Problem

In ONNX, `Graph.Initializer` tensors are used for two very different purposes:

1. **Model parameters (weights/biases)** that may be fine-tuned via GoMLX training loops (`VariablesToScope` → train → `ScopeToONNX`) or reloaded from a checkpoint into `model.Store`.
2. **Compile-time constants** (shapes, axes, slice bounds, tile repeats, scalar scale factors, exponents) that exporters place in `Graph.Initializer` instead of `Constant` op nodes.

Because `onnx-gomlx` supports fine-tuning, all initializers are loaded into `m.VariableNameToValue` and converted into regular GoMLX variables (`v.NodeValue(g)`) during normal graph construction (`recursiveCallGraph`).

However, [`internal/onnxgomlx/materialize.go`](../internal/onnxgomlx/materialize.go) evaluates constant subexpressions at graph-build time using `MaterializeConstantExpression`, which uses a heuristic (`isVariableConstant`) to accept certain initializers as constants:
- Size ≤ limit (`100`, or `1_000`/`10_000` if `"const"`/`"constant"` in name);
- Any dtype if `"const"` is in the name;
- Any integer dtype (`shape.DType.IsInt()`);
- *(Added in PR #160)* Scalar (`Size() == 1`) `Bool` or floating-point initializers, unless listed in `m.InputsNameSet`.

### The Conflation Problem

`MaterializeConstantExpression` currently conflates **two distinct intents**:

1. **Structural materialization** (shapes, axes, repeats, pads, slice bounds, split sizes, `Resize` sizes/scales):
   - Pure `Shape(x)` / `Size(x)` queries don't depend on `x`'s values at all (already handled specially in `recursiveNonConstantDependencies`).
   - Shape arithmetic that involves scalar initializers (e.g., Paddle's `Shape -> Cast -> Mul(auto.cast.123) -> Cast -> Reshape`, or `Where(Less.1, ...) -> Tile`) *does* read the initializer's value, but solely to determine static tensor structure. Shapes cannot change step-to-step during training, and these parameters are non-differentiable. Treating them as constant is both **required** and **safe**.
2. **Data-path value optimization** (folding a computation in the forward pass into a faster graph):
   - Folding an initializer here **changes semantics if the variable's value can change**:
     - **During fine-tuning:** Gradients are detached from the variable (it is replaced by a constant or specialized op).
     - **During post-fine-tuning inference (from a checkpoint):** `recursiveMaterializeConstantExpression` reads from `m.VariableNameToValue` (the *original* ONNX protobuf), not from `scope.GetVariable(...)`. If a variable was updated in `model.Store`, a data-path fold silently uses the stale pre-fine-tuning value.

---

## 2. Inventory of Current Call Sites

| Category | Call Site | Purpose | Notes |
|---|---|---|---|
| **Structural** | `ops/reshape.go` (`Reshape`) | Target dimensions | Falls back to `runtimeReshape` if non-constant |
| **Structural** | `ops/shape_ops.go` (`Tile`, `Expand`, `Squeeze`, `Unsqueeze`, `TopK`, `CumSum`) | Repeats, target shape, axes, `k` | Structural metadata |
| **Structural** | `ops/constant.go` (`ConstantOfShape`, `Range`) | Output shape, `start`/`limit`/`delta` | Structural metadata |
| **Structural** | `ops/slice.go` (`Slice`, `Gather`) | `starts`, `ends`, `axes`, `steps`, shape gather indices | Falls back to `runtimeSlice` if dynamic |
| **Structural** | `ops/pad.go` (`Pad`), `ops/split.go` (`Split`) | `pads`, `axes`, `split` sizes | Structural metadata |
| **Structural** | `ops/reduce.go` (`Reduce*`), `ops/norm_onehot.go` (`OneHot`), `ops/ranking.go` (`TopK`) | Axes, depth, `k` | Structural metadata |
| **Structural** | `ops/resize.go` (`Resize`) | `sizes` / `scales` | `materializeResizeInput` bypasses `isVariableConstant` directly for non-input initializers |
| **Structural** | `microsoft/attention.go` (`GroupQueryAttention`) | Scalar int metadata | Structural metadata |
| **Data-path opt** | `ops/binary.go` (`convertPow`) | Specialize `Pow(x, p)` → `Square`/`Sqrt`/`Reciprocal` for `p ∈ {±2, ±1, ±0.5}` | **Differentiable**: freezes scalar float exponent `p` |
| **Data-path opt** | `fusion/sdpa.go` (`tryGetConstantScalar`, `MaterializeConstantScalar`) | Bake `Mul`/`Div` scale into `attention.Core`'s static `float64` scale | **Differentiable**: `tryGetConstantScalar` bypasses `isVariableConstant` at `Parse` time |
| **Data-path opt** | `ops/non_zero.go` (`convertNonZero`) | Constant-fold `NonZero(x)` → `ConstTensor` | Non-differentiable, but stale if variable mutated |
| **Data-path opt** | `ops/controlflow.go` (`convertIf`) | Constant-fold `If` branch condition | Non-differentiable, but stale if bool variable mutated |
| **Special** | `ops/unique.go` (`convertUnique`) | Requires constant input (no dynamic fallback yet) | Effectively structural until dynamic `Unique` exists |

---

## 3. Proposed Design

### 3.1 Separate Structural vs. Strict Materialization Internally

Introduce a materialization mode (or explicit method pair) in `internal/onnxgomlx/materialize.go`:

- **Structural materialization** (default `MaterializeConstantExpression` / `MaterializeStructural`):
  - Allows `Constant` nodes, `Shape`/`Size` expressions, `InputsAsConstants`, **and** initializers accepted by `isVariableConstant`.
  - Used by all **Structural** ops in the table above.
- **Strict (value-safe) materialization** (`MaterializeStrictConstantExpression` or `MaterializeConstantExpressionWithOptions(..., allowVariables)`):
  - Used by **Data-path optimization** call sites (`convertPow`, `convertNonZero`, `convertIf`, SDPA scale).
  - When strict mode is active: **only** accepts true ONNX `Constant` op nodes, `InputsAsConstants`, and pure `Shape`/`Size` subexpressions (whose values don't depend on variable values). Any dependency on `m.VariableNameToValue` is treated as non-constant, so the op falls back to its normal runtime graph path (e.g., `Pow(x, exponentNode)`).

### 3.2 When Should Data-Path Optimizations Be Strict?

Two complementary mechanisms:

1. **Automatic during training (`scope != nil && scope.IsTraining(g)`):**
   - When building a training graph, data-path optimizations automatically use **strict** mode (no folding of `VariableNameToValue` initializers), even without the user configuring any extra option.
   - Structural materialization continues to accept `isVariableConstant` so shapes/axes/repeats still compile.
2. **Explicit `onnx.Model` option for user control:**
   - Needed because:
     - Even during **inference**, a user running a fine-tuned checkpoint from `model.Store` may have updated scalar initializers without writing back via `ScopeToONNX`, or may want identical numerical behavior between training and eval graphs.
     - Conversely, a user fine-tuning a model where all scalar `Pow`/`SDPA` initializers are known-fixed constants (like `2.0` in LayerNorm or `1/sqrt(d)` in attention) may *want* those optimizations enabled during training.

Candidate API shapes on `onnx.Model` (to pick one):

- **Option A — Global boolean policy (simplest):**
  ```go
  // WithFreezeConstantVariables controls whether data-path optimizations (e.g. Pow
  // exponent specialization, SDPA scale folding, NonZero/If constant folding) may
  // treat heuristic-constant ONNX initializers as compile-time constants.
  //
  // Structural materialization (shapes, axes, slices, pads, tile repeats) is unaffected.
  // Default: enabled during inference, disabled when scope.IsTraining(g) is true.
  WithFreezeConstantVariables(enabled bool) Model
  ```
  *(Alternative names: `WithStrictConstantMaterialization(enabled bool)`, `AllowConstantVariableFolding(enabled bool)`.)*

- **Option B — Per-variable exclusion (most granular, mirrors `WithInputsAsConstants`):**
  ```go
  // WithMutableVariables marks named ONNX initializers as mutable so they are never
  // folded as compile-time constants (neither in data-path optimizations nor in
  // heuristic constant checks).
  WithMutableVariables(names ...string) Model
  ```
  *(Could also be combined with Option A if needed.)*

### 3.3 Handling SDPA Fusion (`fusion/sdpa.go`)

`detectFusionPatterns()` currently runs at `Parse` time (before `CallGraph` / `scope.IsTraining(g)` exist), and `tryGetConstantScalar` reads `m.VariableNameToValue` directly without consulting `isVariableConstant`.

To respect strict mode cleanly:
- Have `sdpaCandidate` record whether its scale came from a `VariableNameToValue` initializer (vs. a `Constant` node or `Shape` expression).
- At `Emit` time (inside `CallGraph`), if strict mode is active and the scale depends on a variable:
  - Either skip baking the scale (apply `Mul(q, scaleVar)` / `Div(..., scaleVar)` dynamically outside `attention.Core(..., WithScale(1.0))` so gradients still flow to `scaleVar` while keeping fused SDPA!), or fall back to unfused conversion.
  - Passing `WithScale(1.0)` and keeping the `Mul` with the variable node preserves both SDPA acceleration **and** differentiability of a learnable attention scale!

### 3.4 Related Cleanups Worth Considering Together

1. **Consistent `InputsNameSet` check in `isVariableConstant`:**
   Currently, `!m.InputsNameSet.Has(varName)` is only checked on PR #160's scalar bool/float branch. If an initializer is also a graph input (and not in `m.InputsAsConstants`), `recursiveNonConstantDependencies` checks `VariableNameToValue` *before* `InputsNameSet`, so int and `"const"`-named initializers can silently ignore runtime graph inputs. Lifting:
   ```go
   if m.InputsNameSet.Has(varName) && (m.InputsAsConstants == nil || m.InputsAsConstants[varName] == nil) {
       return false
   }
   ```
   to the top of `isVariableConstant` makes all branches consistent.
2. **Reading materialized variable values from `scope` (when available):**
   `recursiveMaterializeConstantExpression` currently always reads `m.VariableNameToValue[name]` (the original protobuf) and has an existing `TODO` at `materialize.go:374`. If `scope != nil` is passed into materialization and the variable exists in `scope` with a value, reading from `scope.GetVariable(SafeVarName(name))` avoids stale pre-fine-tuning values even when folding is enabled during post-training inference.

---

## 4. Open Questions for Discussion

1. **Default during training:** Should data-path optimizations automatically become strict when `scope.IsTraining(g)` is true, or should it be purely opt-in via a `Model` option?
   - Note: In common Transformer/CNN models, LayerNorm's `Pow(x, 2)` and SDPA's `1/sqrt(d)` are very frequently exported as initializers; disabling `Square` / SDPA scale folding automatically during training could slow down fine-tuning unless `Pow(x, 2)` / `SDPA` use `Constant` nodes or the SDPA `Mul` stays fused with `WithScale(1.0)`.
   - Conversely, if `Pow` uses `Constant` nodes in PyTorch/ONNX exports (needs quick check on real models), auto-strict during training may have near-zero performance cost.
2. **API choice:** Global policy (`Option A`), per-variable exclusion (`Option B`), or both?
3. **Scope-backed materialization:** Should `MaterializeConstantExpression` read variable values from `scope` when present instead of `m.VariableNameToValue`, or keep reading from the proto and only guard via strict mode?
4. **`InputsNameSet` guard:** Lift to the top of `isVariableConstant` in the same PR?
