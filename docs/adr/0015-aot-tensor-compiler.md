# ADR-0015: AOT tensor compiler integration (`import nyx_ai` in `nyxo build --aot`)

- **Status:** Accepted (implementation record). Supersedes the "AOT does not
  include `nyx_ai`" boundary in ADR-0012 §4; keeps ADR-0013's rule that
  ordinary language outputs and the frozen 0.1.0 AOT evidence are unchanged.
- **Date:** 2026-12-28
- **Deciders:** NYXO native compiler and AI runtime programs
- **Related:** [ADR-0009](0009-tiered-execution-implementation.md),
  [ADR-0010](0010-native-compiler-backend.md),
  [ADR-0012](0012-native-ai-stack.md),
  [ADR-0013](0013-ai-graph-optimization-and-benchmarks.md),
  [ADR-0014](0014-nyxo-gpu-backend.md).

## Context

The 0.1.0 AOT compiler lowers a documented static subset of NYXO to typed SSA
and C, with an embedded runtime. It had no knowledge of `nyx_ai`: `import
nyx_ai` was rejected, so AI programs only ran on the interpreter/VM even though
their operations (fixed-rank float tensors, shape-checked operators) are ideal
for ahead-of-time specialisation.

A naive approach — adding another boxed "any" call surface — would leave the
compiler unable to check shapes/dtypes, fold device queries or fuse chains, and
would risk changing ordinary programs through generic scalar identities
(`x + 0 → x`, `x * 1 → x`) that are wrong for tensors and `NaN`/signed zero.
The integration had to stay inside the existing typed-SSA pipeline and keep
every non-AI program byte-identical.

## Decision

### 1. `nyx_ai` values and calls in the native IR

- `nyx_ai` constructors/functions lower to `InstKind::AiCall { name, args,
  kwargs }`, tensor method calls with keyword arguments to `InstKind::AiMethod
  { obj, name, args, kwargs }`, and attribute reads (`.shape`, `.ndim`, …) to
  `GetAttr`. Bare method calls without keywords use the existing `MethodCall`
  path; runtime dispatch recognises native tensors.
- `@` and `@=` lower to `AiCall` `matmul`; `bmm` normalises to `matmul` and
  `cat` to `concat`, with `nll_loss`/`cross_entropy` mapped onto the autograd
  spellings. Python `round`, `all` and `any` become new builtins so scalar
  helpers compile.
- The type pass assigns `Ty::Any` (rep `Any`) to `AiCall`/`AiMethod`/`AiFused`;
  the AOT C runtime boxes them as `NxV`/`NxTensor*`, so `nyx_ai` code never
  needs the Rust crates at run time. `nyx_ai` module imports are accepted in the
  AOT front end; unsupported names still fail with `error[NYX0001]`.
- New runtime ABI (`runtime.c`): `nx_ai_call_fn`, `nx_ai_method_t`,
  `nx_ai_fused_f32`, `nx_getattr_v`, `nxv_abs`, `nxv_round_v`, `nxv_all_v`,
  `nxv_any_v`. The runtime implements the `nyx_ai` tensor/array semantics
  (shape checks, dtype promotion, broadcasting, reductions, matmuls, views,
  elementwise activations, softmax/log-softmax, norms, concatenation, split,
  arange, zeros/ones/full/eye, creation from nested lists) and explicit errors
  on invalid devices.
- `Var`/autograd, `nn`, `optim`, `losses`, `formats`, `agents`, `data` and
  `graph` remain rejected by AOT and run on the tiered interpreter/VM.

### 2. Tensor-aware optimisation pipeline (`native/tensor_opt.rs`)

`opt::optimize_and_assign` runs `tensor_opt::optimize_module` before scalar CSE
and range analysis. Each function is optimised in up to 64 rounds; a round is:

1. **Abstract analysis** — a fixpoint over the CFG computing, for every SSA
   value, an `AVal`: a tensor with known static shape/dtype (or unknown dims),
   a known scalar/list/string constant, or unknown. `compute_uses` collects use
   counts and single-use children.
2. **Pass A — device specialisation.** `cuda_available()` always folds to
   `False` (no CUDA backend exists in the AOT runtime) and `gpu_available()` to
   `False` (the embedded runtime is CPU-only; the OpenCL backend of ADR-0014 is
   a separate API not linked into AOT binaries). `.cuda()`, `.to('cuda…')` and
   `to_device(…, 'cuda…')` on reachable paths are rejected at compile time with
   an explicit "no CUDA backend" message; on dead branches they disappear.
   `.cpu()`, `.to('cpu')`, `to_device(…, 'cpu')` fold to their input.
3. **Pass B — introspection and method folding.** `GetAttr` on a tensor with
   known facts folds `shape`, `ndim`, `numel`, `dtype` and `device` to
   constants. Tensor methods whose result is an input or a static fact
   (`contiguous`, `clone`/`detach`/`cpu` views, `t`, `reshape`/`view`,
   `size`, `stride`, etc., when shape facts suffice) are folded; `t()` only
   folds under the runtime's 2-D rule.
4. **Pass C — static validation.** Reachable `AiCall`/`AiMethod`/operators are
   checked against the runtime's own rules with static shapes/dtypes: reshape
   element counts, matmul inner dimensions (including 1-D cases), index bounds
   and negative-index normalisation, item assignment rejected for tensors,
   broadcasting mismatches, `clamp` argument types, `arange` (`end` required,
   non-zero step, single positional arg is `start`), transpose/`t` rank,
   `permute` permutation validity, reduction axes, softmax `dim`, `concat`
   rank/axis, `split` sizes, negative dimensions, ragged tensor literals and
   invalid dtype names. Errors are reported as `in function '<name>': <msg>`
   diagnostics before C code is emitted. Calls that the eager runtime accepts
   (for example extra positional arguments on unary elementwise functions) are
   accepted.
5. **Pass D — f32 elementwise fusion.** Single-use, same-block producer chains
   of f32 tensors are collapsed into one `InstKind::AiFused { out_shape,
   inputs, ops }`, a stack-machine program emitted as a single C elementwise
   loop (`nx_ai_fused_f32`). Supported opcodes: `Input`, `Const`, `Add`, `Sub`,
   `Mul`, `Div`, `Pow`, `Max`, `Min`, `Neg`, `Abs`, `Sqrt`, `Exp`, `Log`,
   `Relu`, `Sigmoid`, `Tanh`, `Silu`, `Gelu`, `GeluTanh`, `LeakyRelu`,
   `Clamp`. All-constant operand subtrees collapse to one `Const` (evaluated
   in f64 then rounded to f32, matching the eager scalar double path). The
   builder is transactional: if any op cannot be represented with identical
   semantics, the fusion rolls back and the original instructions remain.
   Non-fusable tensor children become boundary inputs when their shape/dtype
   is known and broadcastable to the fused output; dynamic-shape operands stay
   eager. `fused_regions`/`fused_nodes` counters are recorded in the dump.

**Precision guards.** Only f32 tensor⊗tensor and tensor⊗scalar `add`, `sub`,
`mul`, `div`, `pow` fuse; reflected scalar add/mul and `s - x` are accepted,
but reflected scalar `div`/`pow` and all scalar `maximum`/`minimum` are
excluded because the eager runtime evaluates them in f64. Transcendentals use
the same `expf/logf/sqrtf/powf/tanhf`-based helpers as the eager AOT runtime;
the interpreter's Rust libm can differ by ~1 ulp from the C runtime, and the
fused and eager AOT results agree with each other.

### 3. Ordinary-language guards

- `opt::fold_bin` no longer applies numeric identities (`+ 0`, `* 1`, `* 0`,
  `| 0`, shifts by 0) to operands typed `Ty::Any`: a boxed tensor is `Any`, and
  those rewrites would skip elementwise dtype/NaN/signed-zero behaviour or turn
  a type error into a value. Statically-known numeric operands keep the
  existing identities.
- `dce_func` treats all AI instructions as side-effecting roots so tensor work
  is never dropped as dead code; `remap_uses`, type inference and use
  collection handle the new instructions and keyword operands.
- Unary `-` on a boxed `Any` now emits `nxv_neg(x)` instead of `nxv_bin(1, 0,
  x)`. `nxv_neg` handles tensors (`nxt_neg`), big integers, bools, floats and
  raises the interpreter's `TypeError` message otherwise. This fixes
  negative-zero parity (`-0.0`) and error messages for ordinary programs as
  well; the fusion builder emits `[child, Neg]` rather than `0 - x`.
- `try/except`, slices, generators, closures and all other pre-existing AOT
  subset limits are unchanged; the new pass never clears unreachable blocks and
  never reorders `f.blocks`.

### 4. Verification

- **Ordinary programs:** all 18 canonical benchmark suites were rebuilt with
  the P3 release compiler (`benchmarks/runner/build_aot.py`, 18/18 compile);
  their `CHECKSUM` outputs match the pre-P3 binaries 18/18. Full
  `cargo test --offline -p nyx_runtime` passes (61 unit, 1 AI runtime, 5
  corpus, 13 native pass, 1 tier test).
- **P3 regression tests** in `crates/nyx_runtime/tests/native_passes.rs`
  (`p3_aot_*`, 4 tests): 12 static-validation rejections plus one accepted
  eager-compatible call; device/branch/introspection folding with AOT output
  assertions; fusion IR assertions, exact interpreter parity and excluded
  reflected ops; NaN/Inf/±0, zero-sized, dynamic-scalar and transcendental
  chains.
- **Differential batch** (scratch, 24 invalid-shaped programs + 20 valid
  programs, interpreter vs AOT): 22/24 invalid programs rejected with the
  expected static error, 2 are accepted because they are semantically valid
  (extra unary argument, differing concat axis lengths); all 20 valid programs
  produce matching numeric/structure outputs, with one intentional divergence
  (`gpu_available()` folds to `False` in AOT because the OpenCL backend is not
  linked; the interpreter reports the host's OpenCL GPU).
- **Example:** `examples/ai/09_aot_tensors.nyx` runs on the interpreter and as
  an AOT binary with byte-identical output.

Measured scope: this ADR verifies functional behaviour and parity. It makes no
new performance claim for AOT tensor kernels beyond the fusion emitting one
loop per fused region; no AOT tensor benchmark row was added to the AI manifest
for P3.

## Consequences

- Positive: `import nyx_ai` programs using tensors, creation functions,
  elementwise operators, views, reductions, softmax, matmul, concat/split and
  introspection compile ahead of time to C with static shape/dtype checks,
  compile-time device specialisation and single-loop fused elementwise regions.
  No Rust crates are needed at run time, and ordinary programs and the 18-suite
  AOT evidence are unchanged.
- Negative: AOT `nyx_ai` is a distinct CPU-only runtime (no OpenCL GPU, no
  autograd/`Var`, `nn`, optimisers, formats or agents; no exceptions/slices).
  Transcendental chains can differ by ~1 ulp from the interpreter due to libm
  differences; pre-existing AOT tuple `repr` differences remain. Static
  validation only rejects when facts are statically known; dynamic shapes
  fall back to the runtime checks.
- The pass reports validator errors during lowering (`optimize_and_assign`
  now returns `Result`), so `nyxo build --aot` fails before invoking the C
  compiler.

## Alternatives considered

- **Embedding the interpreter for `nyx_ai` calls inside AOT binaries.**
  Rejected: it would not be native code, would bloat binaries with the Rust
  runtime, and would not enable static shape checks or fusion.
- **Fusing all binary ops including reflected scalar div/pow and scalar
  max/min.** Rejected: the eager runtime evaluates scalar paths in f64 while
  fused f32 kernels evaluate in f32; the difference is observable (especially
  for signed zero, overflow and `-0.0`), so those stay eager.
- **Running `tensor_opt` after range analysis/unrolling.** Rejected: fusion
  and branch elimination work best before unrolling; scalar CSE and range
  analysis stay after and treat `AiFused` as opaque.
- **Extending `fold_bin` identities to `Any`.** Rejected: boxed tensors are
  `Any`; identities would be unsound for tensor arithmetic.

## Revisit criteria

- A CUDA/OpenCL AOT path or GPU integration requires a new ADR and real-device
  verification; `gpu_available()`/`cuda_available()` folding changes then.
- Adding AOT support for `Var`/autograd, `nn` or formats requires lowering
  those crates' semantics into the C runtime and differential gradient tests.
- If fusion is extended to reductions/matmul/epilogue patterns, each new
  pattern needs interpreter/AOT parity tests and an AOT tensor benchmark row in
  `benchmarks/ai/AI_BENCHMARK_MANIFEST.json`.
- Eliminating the libm ulp divergence requires switching one side to a shared
  software math implementation and re-running the parity suite.

## References

- `crates/nyx_runtime/src/native/tensor_opt.rs` — analysis, passes A-D,
  validator, fusion builder.
- `crates/nyx_runtime/src/native/{ir.rs,lower.rs,types.rs,opt.rs,codegen.rs,mod.rs,runtime.c}`
- `crates/nyx_runtime/tests/native_passes.rs` (`p3_aot_*` tests)
- `examples/ai/09_aot_tensors.nyx`
- `benchmarks/runner/build_aot.py`, `benchmarks/build/aot_info.json`
- ADR-0010 (native compiler), ADR-0012 §4 (boundary superseded),
  ADR-0013 (semantic guards), ADR-0014 (OpenCL backend not linked into AOT).
