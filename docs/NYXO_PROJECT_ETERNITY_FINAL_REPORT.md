# NYXO Project Eternity — Final Report

**Real UIR optimizations, a new frozen Protocol 6.0 re-measurement, a live public website, and the honest limits that remain**

| Field | Value |
|---|---|
| Repository | `https://github.com/cursedheist-byte/nyxo-programming-language` (branch `main`) |
| Mission 5 / Project Omega baseline | `e0919d7` (`docs: add Project Omega final report`); frozen Protocol 5.0 remains historical evidence |
| Project Eternity commits | `0894692` (perf) → `835f809` (Protocol 6.0) → `74296d7` (website) → `d796abd` (Mission 4 example results refresh) → documentation reconciliation + ADR-0028 + this report |
| Report date | 2026-12-29 |
| Active benchmark protocol | Protocol 6.0 — `benchmarks/ai/benchmark_protocol_m6.json`, 136,525 B, SHA-256 `30e56e5fe1ac0f47d417ba0f5f6f7a3a80e8247dc27f7e1ddc2422c8e160ea79` |
| Official Protocol 6.0 campaign | 4 fresh ABBA blocks, 2026-12-29T17:35:49.250805Z → 17:36:22.186469Z; 8/8 steps exit 0 |
| Protocol 6.0 official outcome | 25 rows = 24 matched + 1 NYXO-ONLY; **6 WIN / 12 LOSS / 6 STATISTICAL TIE + 1 NYXO-ONLY / 0 INVALID**; 307/307 row checks, 9/9 global checks, 9/9 protocol-audit checks, `audit_ok=true` |
| Honest non-anomalous record | The two `mlp_relu` strict wins sit on a disclosed Python reference timing anomaly and are **not cited** as NYXO wins; excluding them, 22 non-anomalous matched rows are **4 WIN / 12 LOSS / 6 TIE** |
| Frozen historical protocols (byte-identical) | Protocol 2.5 `ebcefe0a…f88b7e`; Protocol 3.0 `572005a9…bd68c`; Protocol 4.0 `559eec70…f7f40`; Protocol 5.0 `9b7fa427…db18e` |
| Frozen historical runtime (byte-identical) | `release/nyxo.exe`, 14,569,919 B, SHA-256 `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13` (not rebuilt, lacks Mission 4/5 AI features) |
| Rebuilt release CLI (evidence binary) | `E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe`, 20,386,398 B, SHA-256 `5b95b3d527b92aa38825ad5f2262845167f667f6783a37ae393dd42b5ba343ec` |
| Rebuilt benchmark harness | `E:\nyxo-target\x86_64-pc-windows-gnu\release\nyx_ai_bench.exe`, 4,491,787 B, SHA-256 `8ad67a85fcda921ca1f0ba59c4340b7e4e152c4260f9bc8b2986570c184636a5` |
| Workspace tests | 507 passed / 0 failed / 0 ignored across 71 result lines (up from 505 in Mission 5) |
| Live public website | `https://cursedheist-byte.github.io/nyxo-programming-language/` — HTTP 200; GitHub Pages enabled; 15/15 checked URLs HTTP 200 and SHA-256-identical to local files |
| Desktop copy of this report | `C:\Users\hp\OneDrive\Desktop\NYXO_PROJECT_ETERNITY_FINAL_REPORT.md` — written byte-identically from `docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md` and hash-checked after generation |

> **Reading rule:** Protocol 6.0 is authoritative only for its own frozen campaign. Protocols 2.5, 3.0, 4.0 and 5.0 are preserved historical evidence and are neither rewritten nor silently merged with Protocol 6.0. Ratios use the frozen protocol definitions; cross-campaign comparisons below are descriptive only and are not controlled single-process A/B tests. The two `mlp_relu` strict wins are always marked as contaminated and are never counted in the honest non-anomalous summary.

## 1. Executive summary, history and what actually changed

Project Eternity was asked to make NYXO genuinely more competitive and AI-first, not merely to audit it. The work therefore changed running code in the compiler/runtime, re-measured it under a new frozen protocol, published the documentation website, and recorded losses, anomalies and unavailable comparisons explicitly.

**Real implementation changes (commit `0894692`, 8 files, +878 / -12):**

- Borrowed contiguous F64 tensor slices and direct F64 scalar binary/unary paths in `nyx_tensor` (`lib.rs`, `ops.rs`, `nn_ops.rs`, tests), with the existing generic dtype path retained for non-F64 or non-contiguous tensors.
- A tiled vector-slot fused-elementwise evaluator in `nyx_uir::eval` (`compile_vec_ops` / `eval_fused_tiled_slots`, tile size 256, at most 64 slots) using borrowed input slices and direct output writes, with fallback to the recursive tree evaluator for unsupported forms.
- A broadcast-aware fusion cost check in `nyx_uir::opt`: fusion is declined when any leaf needs multi-dimensional broadcasting; same-shape and scalar-broadcast F64 chains remain fusible.
- Reusable interpreter phi storage in `nyx_uir::interp` (`Vec<Value>` plus `prepare_phis`) replacing the per-back-edge `HashMap<ValueId, Value>` allocation.
- Two new `nyx_uir` integration tests plus extended `nyx_tensor` tests, bringing the workspace from 505 to 507 passing tests.

**Measured effect inside the frozen Protocol 6.0 campaign:**

- The UIR `elem_chain` fusion pair reversed direction. Protocol 5.0 fused execution was **35.69% slower** than unfused; Protocol 6.0 fused execution is **27.751% faster** (`elem_chain` unfused 1.6774 ms → fused 1.2119 ms, time ratio 0.722487, Mann-Whitney p = 0.0, bit-identical fingerprints). Fusion remains slower than NumPy (fused S = 0.692961, a LOSS).
- `elem_chain` absolute NYXO times improved from 2.4134/3.27475 ms in Protocol 5.0 to 1.6774/1.2119 ms in Protocol 6.0, while the NumPy reference also moved (0.55195/0.54735 → 0.8101/0.8398 ms) due to shared-host conditions.
- The UIR `sum_loop` interpreter improved from 84.1705 ms to 51.238 ms (about 39.1% lower time), and exact BigInt factorial(50) from 0.03405 ms to 0.0266 ms (about 21.9% lower time). Both are still statistical losses against CPython 3.14.7 (`sum_loop` S = 0.406375; BigInt S = 0.233083).
- The AIG `fused_elementwise` UIR path is 60.40% faster than the legacy AIG path (2.26425 ms legacy → 0.89665 ms UIR, p = 0.0, bit-identical), although both still lose to NumPy. Across the nine NYXO-internal pairs, the UIR/fused side is faster on three and slower on six.
- The tiered JIT remains a real win: `sum_loop` JIT 1.13405 ms vs CPython 19.7995 ms (S = 17.459107, p = 0.0) and F64 loop JIT 1.67865 ms vs CPython 19.6023 ms (S = 11.677419, p = 0.0), both 11/11 checks, `jit_compiled=true`, `jit_native_calls=33`.
- The training step is now a strict tie (0.1156 ms vs 0.12285 ms, S = 1.062716, p = 0.239529), up from a Protocol 5.0 loss at 0.1349 ms vs 0.0816 ms. It still does not lower to UIR (`lowered_to_uir=false`).

**What did not change and is not overclaimed:** `nyxo.ai` training and inference are still interpreter/VM-tier (tier 3), not UIR/AOT-compiled; UIR AOT/JIT remain scalar-subset only; UIR has no GPU backend; CUDA is not compiled and no CUDA GPU is usable; OpenCL 1.1 remains a separate inference-only path; the legacy C AOT path is still unexercised because no C/C++ compiler exists on this host; training and most tensor/AIG rows remain slower than or tied with the manual CPython/NumPy references. Protocol 6.0 contains no GPU, C++, Rust-framework or deep-learning-framework rows.

**Historical mission chain (preserved, not re-measured in Project Eternity):**

| Protocol / mission | Workloads and strict outcome | Key preserved facts |
|---|---|---|
| Protocol 2.5 (earlier baseline) | 75 rows = 38 matched + 25 CPU-only NYXO-ONLY + 12 GPU-only NYXO-ONLY; **13 WIN / 24 LOSS / 1 close** | 432 workspace tests; Domain A 12 matched 4W/8L geomean 0.954; C 13 matched 2W/11L 0.485; D 8 matched 5W/3L 0.984; F 5 matched 2W/2L/1 close 1.023; B/E NYXO-only. Module rows lost 10/10 (S 0.240–0.500) and engine forward S = 0.855; both were superseded by Protocol 3.0. |
| Protocol 3.0 (Mission 3) | 75 rows = 63 matched + 12 OpenCL GPU NYXO-ONLY; **59 WIN / 1 LOSS / 3 TIE / 12 NYXO-ONLY** | 785 row checks, 0 failed. Domain C model inference 16/16 wins, geomean 5.421: 10 module wins S 2.206–11.461, 3 engine wins S 2.545/7.710/10.407, 2 quantized forwards S 6.368/4.018, SSE decode S 3.412. Known non-wins include HNSW incremental update S = 0.0187 and two ties. The 12 GPU rows are never wins/losses. |
| Protocol 4.0 (Mission 4 / Project Apollo) | 11 rows = 10 matched + 1 NYXO-ONLY; **3 WIN / 4 LOSS / 3 TIE / 1 NYXO-ONLY**; 125/125 checks, 7/7 global, 7/7 audit | Wins: label-smoothed CE forward 1.0127, GQA forward 1.2038, transformer block forward 2.4144. Losses: BatchNorm1d forward 0.6736, BatchNorm1d train step 0.2879, BN forward_train 0.5347, label-smoothed CE backward 0.4776. Ties: MHA forward 0.9954, block train step 1.0180, LoRA Linear forward 0.8998. AVI encode is NYXO-ONLY: 1.2667 ms, 727.818742 MB/s, 921,928 bytes, 8/8 checks. |
| Protocol 5.0 (Mission 5 / Project Omega) | 25 rows = 24 matched + 1 NYXO-ONLY; **5 WIN / 19 LOSS / 0 TIE + 1 NYXO-ONLY**; 307/307, 9/9 global, 9/9 audit, `audit_ok=true` | Tier geomeans: runtime 0.287576 (n=5), native 14.354204 (n=2), end-to-end 0.604893 (n=1), integrated 0.443531 (n=16). Domains: G 0.878941 (n=7), B 0.604893 (n=1), A 0.443531 (n=16). Fusion was 35.69% slower than unfused; 7/8 AIG legacy→UIR pairs were slower. |
| Protocol 6.0 (Project Eternity, this report) | 25 rows = 24 matched + 1 NYXO-ONLY; **6 WIN / 12 LOSS / 6 TIE + 1 NYXO-ONLY**; non-anomalous 22 matched rows **4 WIN / 12 LOSS / 6 TIE** | 307/307 rows checks, 9/9 global, 9/9 audit, `audit_ok=true`, 0 INVALID. Official tier geomeans: runtime 0.548002 (n=5), native 14.278561 (n=2), end-to-end 1.062716 (n=1), integrated 0.718364 (n=16, includes the two contaminated MLP wins). |

**Deliverables completed:** targeted compiler/runtime optimizations; frozen Protocol 6.0 protocol, raw data, comparator, audit, manifest, scorecard and narrative; generated and live public website with honest benchmark/limitation pages; refreshed Mission 4 examples; reconciled documentation and ADR-0028; and this 30-topic report with a byte-identical Desktop copy.

## 2. Unified IR (UIR)

Mission 5 introduced `nyx_uir` as one shared typed SSA between the existing front end and execution tiers. Project Eternity optimizes paths inside that IR/runtime; it does not replace the IR, add instruction opcodes, or change its semantics.

- **Values:** `None`, `Bool`, 64-bit wrapping `Int`, exact `BigInt` (`num-bigint`), `Float32`, `Float64`, `Complex`, `Str`, `Bytes`, `List`, `Tuple`, `Dict`, `Set`, `Object`, `Function`, `Closure`, `Exception`, `Module`, `Any`.
- **Tensors:** `Tensor(TensorTy)` with dtype, shape, strides/layout, device (`Cpu`, `Cuda(u32)`, `OpenCl(u32)`), ownership (`Owned`, `View`, `Borrowed`) and quantisation (`PerTensor`, `PerChannel`).
- **Metadata:** per-function effect summaries, assumptions (`IntRange`, `Device`, `Aligned`, `PureFunction`), optional memory plan, and JIT/guard/fallback eligibility derived from inspected ops.
- **Instruction surface:** phi/branch/loop control, direct/indirect calls and recursion, `Throw`, `Free`, scalar arithmetic/comparisons/casts/builtins, container/object/closure ops, and tensor ops including `TensorConst`, `Splat`, `MakeTensor`, `TensorToScalar`, `TensorBin`, `TensorUnary`, `TensorScalar`, `Clamp`, `FusedElementwise`, `MatMul`, `Reshape`, `Transpose`, `Permute`, `Flatten`, `Broadcast`, `Concat`, `Reduce`, `Softmax`, `LogSoftmax`, `LayerNorm`, `RmsNorm`, `Embedding`, `TensorCast`, `Quantize`, `Dequantize` and `DeviceTransfer`.
- **Semantics:** wrapping 64-bit integers; traps on integer divide/floor-divide/modulo by zero, float divide/modulo by zero, negative integer exponents and shifts outside `0..64`; total numeric casts; `i64::MIN / -1` floor-modulo defined as 0; exact BigInt; tensor ops delegated to `nyx_tensor` kernels.
- **Verifier:** checks SSA dominance/use-before-def, CFG and phi integrity, type/shape inference, effect-metadata freshness, and tensor ownership/device/free rules. The optimizer verifies both input and output.
- **Execution:** the reference SSA interpreter covers every supported op (general values, BigInt, containers/closures and CPU tensors through `nyx_tensor`); the tiered x86-64 JIT and standalone x86-64 AOT compile the documented scalar subset through MASM/GNU ld; strategy selection and overrides are layered on top and recorded in JSON.
- **Bridges:** `crates/nyx_runtime/src/native/uir_bridge.rs` lowers legacy native IR after liveness/type analysis, inserting casts and rejecting unsupported constructs; `crates/nyx_aig/src/uir_bridge.rs` lowers every live AIG node into a UIR `main` with borrowed tensor parameters and validates inferred shape/dtype.
- **Project Eternity impact on UIR:** borrowed F64 slices in the tensor library, tiled fused-elementwise evaluation, broadcast-aware fusion eligibility and reusable phi storage are implementation changes inside `nyx_tensor`/`nyx_uir`; they preserve op semantics and are covered by bit-identical fingerprint checks. The UIR source/test scope remains the Mission 5 10-module crate (`nyx_uir/src`, 10,006 lines at Mission 5) plus the new tests.

**Limits:** UIR is CPU-only for tensors; no UIR GPU lowering exists. Native AOT/JIT support only the scalar subset, and general values/tensors/BigInt fall back to the interpreter (or are rejected inside standalone AOT output). `nyxo.ai` training and inference are not lowered to UIR.

## 3. Optimizer, broadcast-aware fusion and memory plan

The shared UIR optimizer (`crates/nyx_uir/src/opt.rs`) runs identically on modules lowered from the legacy native pipeline and from AIG, verifies input and optimized output, and records 20 counters in `OptReport`:

- **Scalar passes:** constant folding, copy propagation, algebraic simplification, strength reduction, branch simplification, unreachable-block removal, dominance-aware in-block CSE for `Const`/`Cast`/`Un`/`Cmp`/`Bin` (float NaN constants skipped), and dead-code elimination.
- **Tensor/view passes:** tensor constant folding, view simplification (reshape/flatten/transpose/permute/broadcast), and redundant `DeviceTransfer` elimination.
- **Fusion:** F64, non-quantised, single-use producer chains in the same block are fused into `FusedElementwise`; F32 chains remain deliberately unfused to preserve floating-point rounding (`f32_elementwise_is_not_fused_to_preserve_rounding`).
- **Memory plan:** liveness/interference over owned tensor values, slot reuse for disjoint lifetimes (`plan_memory`), naive versus planned peak-byte accounting stored on the function; the verifier enforces ownership and `Free`/borrow rules.
- **Cleanup:** BFS reachable-block compaction with phi/edge remapping, effect reprocessing and bounded optimizer rounds.

**Project Eternity's changes to this area:**

1. **Broadcast-aware cost check.** Automatic fusion is now declined when any leaf input requires multi-dimensional broadcasting, because a single fused loop would then pay per-element index arithmetic that dedicated strided kernels avoid. Same-shape and scalar-broadcast chains remain fusible. The rule is covered by `fusion_cost_model_skips_multi_dim_broadcast_but_keeps_scalar_broadcast`.
2. **Tiled fused evaluator.** Supported `FusedElementwise` expression trees are compiled into flat vector-slot operations (`compile_vec_ops`) and evaluated by `eval_fused_tiled_slots` over contiguous F64 tiles of 256 elements with at most 64 slots. Inputs are borrowed F64 slices and outputs are written directly. Unsupported shapes/forms still use the prior recursive tree evaluator, so no supported program regresses semantically. The test `fused_evaluator_handles_borrowed_scalar_broadcast_and_f32_leaves` exercises scalar broadcast, borrowed inputs and F32 leaf fallback.

**Measured optimizer/fusion evidence in Protocol 6.0:**

- `m5.uir.tensor.elem_chain.unfused`: optimizer not applied, all fusion counters zero; 1.6774 ms vs NumPy 0.8101 ms, S = 0.482950, 95% CI [0.460243, 0.534121], p = 0.0, LOSS, 12/12 checks.
- `m5.uir.tensor.elem_chain.fused`: 1 fused region, 5 elementwise ops fused, 2 optimizer rounds, planned peak 131,072 B, naive peak 131,072 B, 0 slots reused; 1.2119 ms vs NumPy 0.8398 ms, S = 0.692961, 95% CI [0.62592, 0.712593], p = 0.0, LOSS, 12/12 checks.
- Supplementary fused-vs-unfused pair: 1.6774 → 1.2119 ms, ratio 0.722487, **-27.751% time**, p = 0.0, output fingerprints bit-identical. This is supplementary only and is not counted as a WIN/LOSS verdict. In Protocol 5.0 the same pair was +35.69% slower (2.4134 → 3.27475 ms), so this is a real reversal measured inside the new campaign.
- AIG graphs receive no new UIR fusion (`uir_fused_regions_created=0`, `uir_elementwise_ops_fused=0`, 1 optimizer round) because the measured AIG graphs are F32 and already fused by AIG.
- Memory planning still reports zero slot reuse and equal planned/naive peaks for the measured `elem_chain` row. No claim of reduced memory peak is made.

**Limits:** fusion remains restricted to F64 non-quantised single-use chains; there is no F32 fusion, cross-block fusion, GPU fusion or runtime kernel JIT. The memory plan is validated by tests but does not reduce the measured benchmark peak.

## 4. AOT compilation

**Path:** legacy IR or AIG → verified/optimized UIR → MASM x86-64 (`crates/nyx_uir/src/asm_x64.rs`) → `ml64.exe` COFF object → GNU `ld` → console executable linked against MinGW-w64 CRT `mainCRTStartup` (`-lmingw32 -lmsvcrt -lgcc -lkernel32 -lmingwex -luser32 -ladvapi32 -lshell32`). No C compiler is required for this path. The private ABI passes `rcx = pointer to i64 argument slots`, `rdx = pointer to return slot`, returns `eax = 0 ok / 1 trap`, and uses stack-slot SSA with parallel phi copies. Every module function is emitted, and the wrapper prints the entry result for `Int`/`Bool` when present.

**Supported scalar subset:** `Int` (64-bit), `Bool`, `Float32`, `Float64`, `None`, constant `Str`; constants, arithmetic, comparisons (NaN-correct flags), casts, phi/loops/recursion/calls, `Print` via CRT `printf`, `Abs`, `Min`, `Max`, `Sqrt`, `RangeCond`, `Assert`.

**Explicitly unsupported inside AOT output (no interpreter fallback embedded in the executable):** BigInt, dynamic values, tensors, containers, strings beyond constant `Print`, closures, exceptions, general I/O, non-scalar parameters/returns and float modulo. These produce structured `Unsupported` errors. Float-to-Int conversion uses `cvttsd2si`, which differs from Rust's saturating cast for out-of-range values; this caveat is disclosed and is not exercised by the benchmark rows. `nyxo build --aot` routes through UIR AOT when `NYXO_AOT_BACKEND=uir` or when no C compiler is present. The legacy C AOT backend could not be exercised on this host because no C compiler (`cl`, `gcc`, `g++`, `clang`, `clang++`, `nvcc`) is installed.

**Protocol 6.0 AOT row (NYXO-ONLY, 120 fresh subprocess launches, compilation excluded):**

| Field | Protocol 6.0 value |
|---|---|
| Workload | `m5.uir.scalar.sum_loop.aot` |
| Median | 6.2666 ms per launch |
| Reference / S | none / not applicable — `NYXO-ONLY`, never counted as a win or loss |
| Output | `20000100000` on stdout, exit 0 across all 120 launches |
| AOT instructions | 9 (`aot_instructions=9`), `aot_entry_printed_result=true`, `aot_subprocess=true` |
| Checks | 9/9 |

The frozen Protocol 5.0 AOT row measured 5.8879 ms per launch with the same 9 instructions and `20000100000` output. Both are end-to-end standalone executable measurements and are never compared against in-process rows. The AOT row is correct, small and real, but it is not a performance win and does not cover tensors, BigInt, objects, strings in general or the AI workflow.

## 5. JIT and strategy selection

**Path:** the same verified/optimized UIR is compiled for the entry-reachable function graph to a MASM object, linked as an export-only DLL with GNU `ld` (`uir_jit_entry`), loaded with `LoadLibraryA`/`GetProcAddress`, and called through `int64_t uir_jit_entry(int64_t argc, const int64_t* argv, int64_t* out)`.

**Tiering and guards (inherited architecture, re-measured in Protocol 6.0):**

- Calls below `hot_threshold` (default 16) execute in the interpreter while profiling; JIT/Interpreter overrides force `hot_threshold=1`.
- Optional argument specialisation (`specialize_args`, `--specialize`) records argument bits and checks them before each native call; a mismatch deoptimises to the interpreter, invalidates the entry, resets the counter and reprofiles.
- A bounded cache (default 16 entries) is keyed `{function}#{engine}#generic|specialized`; compile failures/evictions fall back to the interpreter and are counted; native traps are confirmed by the interpreter.
- Ineligible functions report a `jit_unsupported_reason`: print/builtin I/O, `Str`/containers/tensors/closures/external calls, non-scalar parameters/returns, BigInt. Print is ineligible because the in-process JIT DLL imports no CRT `printf`.
- Strategy plans are `Interpreter`, `JitTiered`, `TensorInterpreter` and `AotCompiled`; overrides (`auto`, `interpreter`, `jit`, `tensor`, `gpu`, `aot`) record fallback notes. A `gpu` override records that UIR execution is CPU-only and directs users to `nyx_aig` for OpenCL graph execution; `tensor` on a scalar-only function falls back to auto; `aot` requires a zero-argument scalar entry.

**Protocol 6.0 JIT rows (both strict WINs, 11/11 checks each):**

| Row | NYXO ms | Reference ms | S | 95% CI S | MW p | Verdict | Deterministic metadata |
|---|---:|---:|---:|---|---:|---|---|
| `m5.uir.scalar.sum_loop.jit` | 1.13405 | 19.7995 | 17.459107 | [15.7303, 18.358862] | 0.0 | WIN | `jit_compiled=true`, `jit_native_calls=33`, result `20000100000` |
| `m5.uir.scalar.float_loop.jit` | 1.67865 | 19.6023 | 11.677419 | [10.930359, 12.678517] | 0.0 | WIN | `jit_compiled=true`, `jit_native_calls=33`, result `2423401520123.5557`, `loop_iters=200000` |

Protocol 5.0 measured the same rows at 1.03485 ms (S = 16.863555) and 1.65245 ms (S = 12.218252); the small NYXO time movement between campaigns is not a controlled A/B test. JIT compilation occurs during warm-up and is excluded from measured regions. **Limits:** native JIT covers only the scalar subset with no print; there is no tensor, BigInt, container or AI-graph JIT, and `nyxo.ai` does not use it.

## 6. Runtime helpers and interpreter

The runtime design deliberately separates compile-time machine code from interpreter helpers rather than hiding an interpreter call inside "native" code:

- **AOT/JIT:** scalar arithmetic, comparisons, control flow, calls, recursion, phi moves, `Sqrt`, `Abs`/`Min`/`Max`, `RangeCond` and `Assert` are emitted directly as x86-64 instructions. The only AOT external helper is CRT `printf` for `Print` (plus startup/import stubs); the JIT DLL imports no `printf` and rejects print functions. There is no runtime helper table for dynamic values inside emitted native code; unsupported operations are rejected explicitly.
- **Interpreter/tensor runtime helpers:** `num-bigint` supplies exact BigInt; scalar builtins are implemented in Rust; tensor operations call `nyx_tensor` CPU kernels rather than duplicating kernels in UIR. Tensor ownership/device/free rules are verified before execution.
- **Strategy-level fallback:** `StrategyEngine` selects per-function plans and records why a native tier was not used. Coverage and strategy JSON are exposed through `nyxo coverage` and `nyxo strategy`.
- **Project Eternity interpreter change:** the per-back-edge `HashMap<ValueId, Value>` allocation for phi installation was replaced by a reusable `Vec<Value>` buffer with `prepare_phis`; the interpreter installs phi values by index and still errors explicitly on missing incoming values. Existing loop/recursion tests exercise the reusable buffer.

**Measured interpreter/runtime rows in Protocol 6.0:**

| Row | NYXO ms | Reference ms | S | 95% CI S | MW p | Verdict | Checks |
|---|---:|---:|---:|---|---:|---|---|
| `m5.uir.scalar.sum_loop.interpreter` | 51.238 | 20.82185 | 0.406375 | [0.376121, 0.4438] | 0.0 | LOSS | 11/11 |
| `m5.uir.bigint.factorial50.interpreter` | 0.0266 | 0.0062 | 0.233083 | [0.207131, 0.340909] | 0.0 | LOSS | 11/11 |
| `m5.uir.cross_domain.scalar_tensor_mix` | 0.00635 | 0.0099 | 1.559055 | [1.28125, 1.8] | 1e-06 | WIN | 11/11 |

`sum_loop` returns `20000100000`; BigInt returns the exact 50! decimal; cross-domain returns `55.0` with planned and actual strategy `tensor-interpreter`. The interpreter remains slower than CPython on the scalar sum loop and BigInt row in Protocol 6.0, despite real time reductions relative to Protocol 5.0. Coverage reporting currently gives instruction totals and AOT support/errors but not a complete direct-op versus helper-op breakdown; that remains an open gap.

## 7. Scalar and BigInt execution

**Semantics verified by workspace tests and benchmark checks:** 64-bit wrapping `Int`; traps for integer division/floor-division/modulo by zero, float division/modulo by zero, negative integer exponents and shifts outside `0..64`; total numeric casts; `i64::MIN / -1` floor-modulo 0; exact arbitrary-precision BigInt; F32 non-fusion to preserve rounding. Exact BigInt factorial(50) is checked as the decimal string `30414093201713378043612608166064768844377641568960512000000000000`.

**All Protocol 6.0 scalar/BigInt/AOT rows:**

| Row | Tier | NYXO ms | Reference ms | S | 95% CI S | MW p | Verdict | Checks |
|---|---|---:|---:|---:|---|---:|---|---|
| `m5.uir.scalar.sum_loop.interpreter` | runtime | 51.238 | 20.82185 | 0.406375 | [0.376121, 0.4438] | 0.0 | LOSS | 11/11 |
| `m5.uir.scalar.sum_loop.jit` | native | 1.13405 | 19.7995 | 17.459107 | [15.7303, 18.358862] | 0.0 | WIN | 11/11 |
| `m5.uir.scalar.sum_loop.aot` | end-to-end | 6.2666 | — | — | — | — | NYXO-ONLY | 9/9 |
| `m5.uir.bigint.factorial50.interpreter` | runtime | 0.0266 | 0.0062 | 0.233083 | [0.207131, 0.340909] | 0.0 | LOSS | 11/11 |
| `m5.uir.scalar.float_loop.jit` | native | 1.67865 | 19.6023 | 11.677419 | [10.930359, 12.678517] | 0.0 | WIN | 11/11 |

**Interpretation:** the tiered JIT is a genuine, reproducible scalar strength (17.46× and 11.68× faster than CPython in this campaign), while the SSA interpreter remains slower on scalar loops (2.46× slower than CPython on `sum_loop` in this campaign) and on BigInt (4.29× slower). The standalone AOT row is correct but not comparable to in-process rows and is not a win. Params whose integer range cannot be proven 64-bit are widened to `Ty::BigInt` by the legacy bridge, making parameterised source functions interpreter-only; zero-argument proven-64-bit loops/functions compile natively. AOT float-to-Int `cvttsd2si` differs from saturating Rust conversion for out-of-range inputs and is disclosed.

## 8. Tensor compilation, F64 kernels and fused tiling

**Representation and lowering:** UIR tensors carry dtype, shape, strides/layout, device, ownership and quantisation. The AIG→UIR bridge lowers every live AIG node, validates inferred UIR shapes/dtypes against the AIG node, optimizes and re-verifies; `CompiledGraph::run_uir` caches the optimized UIR module. UIR tensor execution calls `nyx_tensor` CPU kernels, so UIR is an integrating/optimizing layer rather than a second tensor kernel library.

**Project Eternity tensor changes (commit `0894692`):**

- Added borrowed contiguous `Tensor::as_f64_slice` / `as_f64_slice_mut` and direct F64 scalar binary/unary paths (`scalar_op`, `unary_map`, `map_f64`), avoiding per-element dtype dispatch in hot F64 kernels while retaining the generic fallback for non-F64 or non-contiguous tensors.
- Added the compiled vector-slot fused evaluator (`compile_vec_ops`, `eval_fused_tiled_slots`): tile size 256, at most 64 slots, borrowed F64 input slices, direct F64 output writes and fallback to the recursive fused tree for unsupported forms.
- Added the broadcast-aware fusion cost check (see section 3) and the corresponding new tests.
- Extended an existing `nyx_tensor` test with F64 slice/view accessor assertions; outputs of all NYXO-internal pairs in Protocol 6.0 remain bit-identical.

**Protocol 6.0 tensor and AIG headline:**

- Integrated tier (16 AIG rows): strict counts 3 WIN / 8 LOSS / 5 TIE; geomean S = 0.718364 (n=16). **Caveat:** the 3 strict wins are UIR LayerNorm plus the two `mlp_relu` rows whose Python reference timings are anomalous; excluding the two MLP rows the integrated set has 1 win / 8 losses / 5 ties. The official .718364 figure includes all strict rows as required by the protocol and must be read with that caveat.
- `m5.uir.cross_domain.scalar_tensor_mix` (runtime tier, 11/11 checks): 0.00635 ms vs NumPy 0.0099 ms, S = 1.559055, 95% CI [1.28125, 1.8], p = 1e-06, WIN. Program: `Splat f64[4,4] → TensorScalar Mul 2.0 → Reduce Sum → TensorToScalar → Add Cast(n Int→f64)` = `55.0`; planned and actual strategy `tensor-interpreter`.
- `m5.uir.tensor.elem_chain.unfused`: 1.6774 ms vs 0.8101 ms, S = 0.482950 (LOSS); `fused`: 1.2119 ms vs 0.8398 ms, S = 0.692961 (LOSS). Fused beats unfused by 27.751% (supplementary pair, p = 0.0, bit-identical), a reversal from Protocol 5.0's 35.69% fusion regression, but still loses to NumPy.
- AIG `fused_elementwise` UIR: 0.89665 ms vs NumPy 0.26515 ms, S = 0.295712 (LOSS); legacy: 2.26425 ms vs 0.37995 ms, S = 0.167804 (LOSS). UIR is 60.40% faster than legacy on this pair (p = 0.0, bit-identical).
- All eight AIG legacy/UIR pairs have bit-identical output fingerprints. Full row and pair tables are in sections 11 and 25.

**Limits:** UIR tensor execution is CPU-only and serial around kernel calls (kernels use `nyx_tensor`'s thread pool). There is no UIR tensor AOT/JIT, no F32 fusion, no GPU tensor lowering, no quantized UIR tensor benchmark row, and `nyxo.ai` training/inference are not lowered to UIR.

## 9. CPU backend and reference host

**Reference host (unchanged from Mission 5; recorded identically in all four Protocol 6.0 blocks):** Windows 10 Pro x86_64 build 19045, Intel Core i7-3770 at 3.40 GHz, 4 cores / 8 logical CPUs, AVX1 only (`avx=true`, `sse2=true`, `avx2=false`, `fma=false`, `neon=false`), 17,133,076,480 B RAM. The machine is shared and not isolated, pinned or quieted. No usable CUDA GPU is present (see section 10).

**Toolchain and profile:** `rustc 1.101.0` (LLVM 23.1.8), `cargo 1.101.0`, target `x86_64-pc-windows-gnu`; workspace release profile uses `opt-level=3`, `lto="thin"`, `codegen-units=1`; offline builds (`--offline`), `CARGO_TARGET_DIR=E:/nyxo-target`, one Cargo job for final gates (`-j 1`). AOT/JIT use MASM `ml64.exe` (MSVC 14.51.36231), GNU `ld` and MinGW-w64 CRT; there is no C compiler (`native_aot.available=false`, `compiler=null`).

**CPU kernel library:** `nyx_tensor` provides 11 dtypes, views/broadcasting, 64-byte aligned storage, tiled multithreaded matmul, packed-B cache for some paths, softmax/log-softmax, LayerNorm/RMSNorm/BatchNorm, embedding, conv2d/pool2d, runtime CPUID dispatch to AVX1 kernels with scalar fallback, and a persistent work-sharing thread pool. NYXO does not link external BLAS/MKL/OpenBLAS. On this CPU only AVX1 kernels are exercised; AVX2/FMA paths are untested here.

**Reference environment:** CPython 3.14.7, NumPy 2.5.2 with OpenBLAS 0.3.34. Python reference children run with `OPENBLAS_NUM_THREADS=8` and `OMP_NUM_THREADS=8`; NYXO children run with `NYXO_NUM_THREADS` cleared (auto = 8 threads for `nyx_tensor` tensor ops) while scalar, JIT, AOT, BigInt and UIR interpreter dispatch are single-threaded. NYXO children have `PYTHONUTF8=1` and `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `NYXO_NUM_THREADS`, `RUSTFLAGS` and `RAYON_NUM_THREADS` removed. Environment consistency across all four blocks was audited as a global check (9/9 global checks). No CPU pinning, VM isolation, energy counters or hardware performance counters were used.

**CPU truth:** the JIT wins two native rows; the interpreter loses two scalar/BigInt rows; the training row is a tie; most tensor/AIG rows lose. The host is noisy and absolute times moved between campaigns; protocol verdicts use pooled medians, CIs and Mann-Whitney tests, not isolated single runs.

## 10. GPU, OpenCL and CUDA truth

**Protocol 6.0 contains zero GPU rows and no GPU performance claim.** This is unchanged from Protocol 5.0 (and Protocol 4.0). The only GPU rows in NYXO history are Protocol 3.0's 12 OpenCL rows, which are NYXO-ONLY (no matched GPU framework) and remain untouched historical evidence; they are never counted as wins or losses.

- **CUDA:** no CUDA toolkit/nvcc is installed; the CUDA backend is **not compiled** into this build. `nyxo ai doctor --json` reports `cuda.available=false`, `driver_loaded=true`, `driver_version=9010`, one device `GeForce GT 730 (4096 MiB, compute capability 2.1)`, with the reason that CUDA is not compiled and compute capability 2.1 would not support modern kernels. No CUDA execution, training or benchmark is claimed or tested.
- **OpenCL:** the NVIDIA driver exposes one usable OpenCL 1.1 GPU: GeForce GT 730, 2 compute units, 1400 MHz, 4 GiB global memory, 49,152 B local memory, max work-group 1024; the Intel i7-3770 OpenCL CPU device is excluded. The inherited `nyx_tensor::gpu` (`GpuTensor`) and `nyx_aig::gpu` (`GpuCompiledGraph`, `run_graph_gpu`, `check_gpu_supported`, exposed through `nyxo.graph`) execute an F32 static-shape inference graph subset with compile-time rejection of unsupported ops, no CPU fallback, and a `verify_execution()` device self-test.
- **What OpenCL is not:** OpenCL is not wired into UIR, `nyx_autograd`, `nyx_nn` training or `nyxo.ai` device selection. Doctor reports `opencl:0 usable_for_training=false` and `training_device="cpu"`; `model.to("cuda")` raises an explicit error; `nyxo strategy --override gpu` falls back to CPU with a visible note. There is no UIR GPU kernel lowering, no GPU tensor benchmark in Protocol 6.0, and no Vulkan or DirectML backend. CuPy and pyopencl are not installed. No match against PyTorch/TensorFlow/cupy or any GPU framework is claimed.

## 11. AIG (AI graph optimization and execution)

The inherited `nyx_aig` layer performs shape/dtype inference and validation, constant folding, algebraic simplification, CSE, elementwise fusion, dead-code elimination, static specialisation, kernel selection/cache, and liveness-based memory planning with buffer slot reuse. `CompiledGraph` preserves `last_stats` and the kernel cache. The UIR path (`compile_graph_to_uir`, `CompiledGraph::run_uir`) lowers all live nodes, runs the UIR verifier/optimizer/verifier, caches the optimized module and executes on CPU through `nyx_tensor`. On the measured F32 graphs UIR adds no fusion (`uir_optimizer_rounds=1`, `uir_fused_regions_created=0`, `uir_elementwise_ops_fused=0`) because UIR fusion is F64-only and AIG has already fused its groups.

**Protocol 6.0 AIG rows (all 16 matched; 13/13 checks except embedding rows at 12/12):**

| Row | NYXO ms | Reference ms | S | 95% CI S | MW p | Verdict | Checks |
|---|---:|---:|---:|---|---:|---|---|
| `m5.aig_legacy.matmul.256x256_f32` | 0.7836 | 0.52665 | 0.672090 | [0.597263, 0.873933] | 0.0 | LOSS | 13/13 |
| `m5.aig_uir.matmul.256x256_f32` | 1.1489 | 0.67405 | 0.586692 | [0.514488, 0.749967] | 0.0 | LOSS | 13/13 |
| `m5.aig_legacy.softmax.64x512_f32` | 0.63915 | 0.6993 | 1.094109 | [0.960667, 1.25549] | 0.003176 | TIE | 13/13 |
| `m5.aig_uir.softmax.64x512_f32` | 0.64255 | 0.6037 | 0.939538 | [0.901841, 0.973552] | 0.23146 | TIE | 13/13 |
| `m5.aig_legacy.layernorm.64x256_f32` | 0.18335 | 0.204 | 1.112626 | [0.972452, 1.264641] | 0.153784 | TIE | 13/13 |
| `m5.aig_uir.layernorm.64x256_f32` | 0.19525 | 0.22705 | 1.162868 | [1.113918, 1.238517] | 0.0 | WIN | 13/13 |
| `m5.aig_legacy.rmsnorm.64x256_f32` | 0.17715 | 0.0941 | 0.531188 | [0.514443, 0.632216] | 0.0 | LOSS | 13/13 |
| `m5.aig_uir.rmsnorm.64x256_f32` | 0.1868 | 0.08835 | 0.472966 | [0.39797, 0.622591] | 0.0 | LOSS | 13/13 |
| `m5.aig_legacy.mlp_relu.32x256x512_f32` | 2.367 | 14.6209 | 6.176975 | [2.251165, 10.157155] | 0.0 | WIN* (contaminated) | 13/13 |
| `m5.aig_uir.mlp_relu.32x256x512_f32` | 1.95955 | 7.221 | 3.685030 | [2.026929, 7.899098] | 1.7e-05 | WIN* (contaminated) | 13/13 |
| `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 0.1124 | 0.0236 | 0.209964 | [0.199147, 0.231293] | 0.0 | LOSS | 12/12 |
| `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 0.1168 | 0.0233 | 0.199486 | [0.191488, 0.219308] | 0.0 | LOSS | 12/12 |
| `m5.aig_legacy.attention_single_head.64x64_f32` | 0.2627 | 0.24855 | 0.946136 | [0.926779, 1.151917] | 0.230009 | TIE | 13/13 |
| `m5.aig_uir.attention_single_head.64x64_f32` | 0.26935 | 0.2297 | 0.852794 | [0.813693, 0.988783] | 0.028418 | TIE | 13/13 |
| `m5.aig_legacy.fused_elementwise.64x256_f32` | 2.26425 | 0.37995 | 0.167804 | [0.149311, 0.176885] | 0.0 | LOSS | 13/13 |
| `m5.aig_uir.fused_elementwise.64x256_f32` | 0.89665 | 0.26515 | 0.295712 | [0.282193, 0.339312] | 0.0 | LOSS | 13/13 |

*The two `mlp_relu` rows satisfy the strict WIN rules mechanically but are not cited as NYXO wins because the Python reference samples are anomalously bimodal (section 24).*

**Supplementary legacy→UIR pairs (never counted as WIN/LOSS; all fingerprints bit-identical):**

| Pair | Legacy ms | UIR ms | Time delta | MW p | Result |
|---|---:|---:|---:|---:|---|
| `matmul.256x256_f32` | 0.7836 | 1.1489 | +46.618% slower | 0.0 | UIR slower |
| `softmax.64x512_f32` | 0.63915 | 0.64255 | +0.532% slower | 0.737841 | UIR slower |
| `layernorm.64x256_f32` | 0.18335 | 0.19525 | +6.490% slower | 0.002355 | UIR slower |
| `rmsnorm.64x256_f32` | 0.17715 | 0.1868 | +5.447% slower | 0.000421 | UIR slower |
| `mlp_relu.32x256x512_f32` | 2.367 | 1.95955 | -17.214% faster | 4e-06 | UIR faster (supplemental only) |
| `embedding.1024x64_idx32x8_f32` | 0.1124 | 0.1168 | +3.915% slower | 0.075889 | UIR slower |
| `attention_single_head.64x64_f32` | 0.2627 | 0.26935 | +2.531% slower | 0.00762 | UIR slower |
| `fused_elementwise.64x256_f32` | 2.26425 | 0.89665 | -60.40% faster | 0.0 | UIR faster |

Including the `elem_chain` pair (-27.751% faster), the UIR/fused side is faster on 3 of 9 internal pairs and slower on 6. The large legacy→UIR slowdowns on matmul (+46.6%), LayerNorm (+6.5%) and RMSNorm (+5.4%) are measured, not hidden. No graph-optimization speedup over legacy is claimed beyond preserving correctness, enabling shared passes and the `fused_elementwise` gain; the loss of `layernorm` legacy strict WIN from Protocol 5.0 to a Protocol 6.0 strict tie is shared-host movement, not an algorithm change.

## 12. Model creation API (`nyxo.ai`)

`nyxo.ai` is the inherited Mission 4 high-level surface in `crates/nyx_runtime/src/ai/nyxo/mod.rs`; Project Eternity did not rewrite it.

- **Namespace:** 64 direct names and 17 submodules (`tensor`, `autograd`, `nn`, `optim`, `losses`, `data`, `models`, `inference`, `agents`, `vector`, `train`, `device`, `graph`, `formats`, `vision`, `audio`, `video`), reachable as `nyxo.ai.<sub>` and `nyxo.<sub>`.
- **Direct names:** layer shortcuts (`Sequential`, `Dense`/`Linear`, `Embedding`, `LayerNorm`, `BatchNorm1d`/`BatchNorm`, `RMSNorm`/`RmsNorm`, activations, `Dropout`, `Flatten`, `Conv2D`, `MaxPool2D`, `AvgPool2D`, `RNN`, `LSTM`, `MultiHeadAttention`/`MHA`, `GQA`, `TransformerBlock`, `Model`, `Parameter`); model/inference objects (`ModelConfig`, `CausalLM`, `KvCache`, `Tokenizer`, `GenerationConfig`, `TrainConfig`, `Trainer`, `QuantConfig`, `QuantizedCausalLM`, `InferenceEngine`, `InferKvCache`); optimisers (`SGD`, `Adam`, `AdamW`); losses (`CrossEntropy`, `SoftmaxCrossEntropy`, `NLL`, `MSE`, `MAE`, `BCEWithLogits`, `BinaryCrossEntropy`, `Huber` and aliases); `Dataset`, `load_model`, `save_model`.
- **Model object surface:** `Sequential` composes layers; `compile(optimizer, loss, metrics, schedule)` validates and stores training configuration; `fit(data, epochs, batch_size, ...)`, `evaluate`, `predict`, `predict_classes`, `predict_proba`, `save(path)`; `ai.load_model(path)` reloads; `Dataset.from_csv/from_json/from_images/from_text/...` parses through the native data stack. Native Rust objects back the Python-facing objects; errors are explicit and actionable (for example `RuntimeError: model is not compiled; call model.compile(optimizer=..., loss=...) first`, `KeyError: column 'missing' not found; available columns: a, b`, `NotImplementedError` for saving unmerged LoRA).
- **Execution honesty:** `nyxo.ai` layers and the four-line workflow execute on the interpreter/bytecode-VM path (tier 3), **not** UIR, **not** AOT and **not** JIT-native. `lowered_to_uir=false` is recorded in the Protocol 5.0 and Protocol 6.0 training rows. `model.compile` is runtime configuration, not machine-code generation. `nyxo ai check` is a lex/parse plus `nyxo.ai` string-presence check, not an AI semantic type checker.
- **No downloader:** there is no `from_pretrained`; loading is local files only.

**Refreshed Mission 4 executable examples:** in commit `d796abd`, examples A–F were re-run with the Project Eternity release binary (`nyxo.exe`, 20,386,398 B) at `2026-12-29T17:38:42Z`, generating `examples/ai/mission4/results/examples_m4_results.json` and `EXAMPLES_M4_RESULTS.md`. All six exited 0 with `ok=True`: A 0.077 s, B 0.291 s, C 0.067 s, D 0.56 s, E 0.088 s, F 0.03 s. Recorded outcomes remain: A loss 0.9285→0.0803, accuracy 0.7222→1.0, 371 params, reload equal; B MSE 3.9089→0.00069, reload max diff 0.0; C loss 0.6133→0.0, accuracy 1.0, 402 params; D loss 1.5173→0.0, accuracy 0.51→1.0, greedy continuation `ghabcdefghabcdef`, 2,216 params; E adapter loss 7.8782→0.0002, 72 adapter params, frozen hidden unchanged, unmerged save raises `NotImplementedError`, merged reload equal; F batch-vs-single max diff 0.0, missing checkpoint `OSError`, `infer(-1,-1)=0`, `infer(1,1)=1`; CLI inference `0.8,0.9 → 1` (0.013 s) and `-0.9,-0.8 → 0` (0.012 s) both exit 0. These are correctness/UX checks, not benchmark verdicts.

## 13. Four-line training verification

The target experience is four lines after the import (five physical lines including `import nyxo.ai as ai`):

```python
import nyxo.ai as ai

model = ai.Sequential([ai.Dense(784, 256), ai.GELU(), ai.Dense(10)])
model.compile(optimizer=ai.AdamW(lr=0.001), loss=ai.CrossEntropy())
data = ai.Dataset.from_csv("train.csv", target="label")
model.fit(data, epochs=10, batch_size=64)
```

**Project Eternity end-to-end probe with the rebuilt release binary** (scratch evidence `E:/nyxo-target/scratch_eternity/eternity_probe/{train.nyx,infer.nyx,toy.csv,train.out,infer.out}`, run 2026-12-29). The probe trains a real `Sequential([Dense(2, 16), GELU(), Dense(16, 3)])` with `AdamW(lr=0.05)`, `CrossEntropy`, `metrics=["accuracy"]` on `toy.csv` for 40 epochs/batch size 4, then saves, reloads and runs inference in a separate process:

- **Real parameter updates:** `params: 99 tensors: 4 changed_tensors: 4`; all four trainable tensors changed. First weight example `param_w0: 0.347588 -> 0.538174`.
- **Real loss decrease and metric movement:** `loss 1.110178 -> 0.000506`; `accuracy 0.3333 -> 1.0`; predictions after fit `[1,1,1,1,2,2,2,2,0,0,0,0]`.
- **Checkpoint save/reload equality:** `reload_preds_equal: True`, `reload_loss_equal: True` from `model.save("probe.nyxk")` and `ai.load_model("probe.nyxk")`.
- **Separate-process inference:** second process loaded the checkpoint on `cpu`, printed probabilities `[0.0, 1.0, 0.0]` summing to 1.0, and produced the same predictions; ended with `INFER_PROBE_OK`; training process ended with `TRAIN_PROBE_OK`.
- **Integrity failure paths:** modifying checkpoint body bytes was rejected with `checkpoint integrity check failed: optimizer sha256 0bc833861bad091e916f546c3948aef2a8eb817bdb48e463dc02727b4832c378 does not match header 6`; header tampering was rejected with `checkpoint architecture is missing 'out_features'`; a missing file was rejected with `cannot read 'does_not_exist.nyxk' ... os error 2`.

This probe is a correctness and integrity verification, not a benchmark row. The four-line workflow still runs on the interpreter/VM path and is not lowered to UIR or AOT. The Mission 4 examples A–F were also re-run with the same release binary and all passed (section 12).

## 14. Training and checkpointing

**Autograd and training stack (inherited, unchanged architecture):** `nyx_autograd` provides reverse-mode differentiation with `Var`, dynamic computation graph, `.grad` accumulation, broadcast gradient reduction, dtype/shape checks, `no_grad`, retain-grad and public `gradcheck`; `nyx_nn` provides layers, losses, SGD/Adam/AdamW, label smoothing, BatchNorm1d running buffers, LoRA attach/merge guards, training/validation loops, LR schedules, early stopping, resume and checkpoint save/load. The high-level `nyxo.ai` `compile`/`fit`/`evaluate`/`predict`/`save` path calls this native stack.

**Protocol 6.0 training row (end-to-end tier, domain B):** `m5.train.linear_mse_step.b32x64_f32` uses `nyx_nn::layers::Linear` + `nyx_nn::losses::mse_loss` + `nyx_autograd` + `Sgd` against a manual NumPy Linear+MSE+SGD step. It has 4,160 parameters, deterministic initialisation/inputs/targets (seeds 701–704 per block), 3 warm-up + 30 measured sequential steps per process.

| Field | Protocol 6.0 value |
|---|---|
| NYXO median | 0.1156 ms |
| Reference median | 0.12285 ms |
| S / 95% CI / MW p | 1.062716 / [0.989326, 1.083627] / 0.239529 |
| Verdict | **STATISTICAL TIE** (S > 1 but p ≥ 0.01 and CI includes 1) |
| Loss | `0.4343302547931671` → `0.3816714882850647` on both NYXO and Python; `loss_decreased=true` |
| Optimizer flag | `lowered_to_uir=false`, 13/13 checks |

Protocol 5.0 measured this row at 0.1349 ms vs 0.0816 ms, S = 0.604893 (LOSS). Protocol 6.0's strict tie reflects both a lower NYXO median (0.1156 ms, about 14.3% lower time across campaigns) and a higher Python reference median (0.12285 ms vs 0.0816 ms); because the campaigns are not a controlled single-process A/B test and the host is shared, the honest statement is: **the training step ties within noise, is not proven faster, and remains CPU-only and not lowered to UIR.** No GPU training, mixed precision, distributed training or automatic graph capture exists.

**Checkpointing:** `nyxo.model.v1` checkpoints use magic `NYXOMOD1`, a JSON header, Safetensors weight/optimizer payload and SHA-256 integrity fields with architecture and compile configuration. `model.save`/`ai.load_model` round-trip weights, optimizer state and configuration when parameter counts match; weights-only checkpoints are rejected; custom `ai.Model` save/load is not supported; saving an unmerged LoRA model raises `NotImplementedError`; body/header tampering and missing files fail explicitly (section 13). Historical Protocol 4.0 training rows remain untouched: label-smoothed CE forward WIN S = 1.0127, GQA forward WIN 1.2038, transformer block forward WIN 2.4144; BatchNorm1d forward_train LOSS 0.5347, BatchNorm1d train step LOSS 0.2879, CE backward LOSS 0.4776; MHA forward TIE 0.9954, block train step TIE 1.0180, LoRA Linear forward TIE 0.8998.

## 15. LLM inference

Project Eternity did not modify or re-measure the LLM stack. The inherited Mission 3/4 implementation and historical Protocol 3.0 evidence remain authoritative.

- **Available:** `nyx_nn` transformer inference (`CausalLM`, `ModelConfig`, `KvCache`, `forward_cached`, `generate`, greedy utilities, `GenerationConfig`); `nyxo.ai.inference`/`nyx_ai` bindings (`generate_greedy`, `CausalLM`, `KvCache`, `InferKvCache`, `InferenceEngine`, `QuantConfig`, `QuantizedCausalLM`); weight-only INT8/INT4 quantisation (per-tensor/per-channel/group, linear layers only) with a packed-panel quantized matmul fast path; CPU online-softmax `fused_attention` (explicitly not FlashAttention); byte-level/BPE tokenizers; checkpoint save/load and `nyxo ai infer <file>`.
- **Historical Protocol 3.0 measurements (frozen and untouched):** Domain C model inference 16/16 matched wins, geomean S = 5.421. The 13 `model.*`/`model.engine.*` rows were measured against ONNX Runtime 1.30.0 `CPUExecutionProvider` on a hand-encoded ONNX graph from the same checkpoint: 10 module/`CausalLM` wins S 2.206–11.461 and 3 plain-tensor engine wins (forward S = 2.545, decode step ctx32 S = 7.710, greedy generate S = 10.407). The 2 quantized-model forwards (INT8 per-channel S = 6.368, INT4 group-32 S = 4.018) and SSE decode (S = 3.412) were matched against manual NumPy/stdlib references. Superseded pre-optimization Protocol 2.5 had module rows losing 10/10 (S 0.240–0.500) and engine forward S = 0.855.
- **Campaign coverage:** Protocol 4.0, 5.0 and 6.0 add no LLM inference rows. No LLM inference number from Protocol 3.0 is presented as a Protocol 6.0 result.
- **Limits:** no live hosted LLM API key exists; llama.cpp, Transformers, PyTorch, PEFT, the Python `onnx` package and production HF/GGUF checkpoints are not loaded; there is no `from_pretrained`; quantisation is weight-only and inference-only; there is no serving daemon or long-context claim; `nyxo.ai` inference is interpreter/VM-only, not UIR/AOT-compiled.

## 16. Model interoperability

The inherited Mission 4 format stack is unchanged by Project Eternity. No external-framework conversion or checkpoint loading is claimed beyond what was actually tested.

| Format / bridge | Status and limits |
|---|---|
| `nyxo.model.v1` checkpoints | Real read/write: magic `NYXOMOD1`, JSON header, Safetensors weights/optimizer payload, SHA-256 integrity fields, architecture/compile config; `model.save`/`ai.load_model`; weights-only rejected; custom `ai.Model` save/load unsupported; parameter-count mismatch rejected; body/header tamper tests pass |
| Safetensors | Validated reader/writer/exchange used inside checkpoints; not a general external-model loader claim |
| GGUF | Validated reader/serializer and Q8_0 block quantize/dequantize subset; no production GGUF checkpoint loaded |
| ONNX | MLP-subset parser/executor, not a general ONNX runtime; Protocol 3.0's ONNX Runtime comparisons are historical external reference runs, not ONNX import in NYXO |
| Tokenizer JSON / BPE | Tokenizer save/load and BPE tokenizer supported |
| Hugging Face Llama subset | Config/state-dict/checkpoint mapping for a Llama subset; no production checkpoint loaded offline |
| External PyTorch/TensorFlow/JAX/PEFT | No conversion/inference bridge exercised; frameworks are absent offline |

`nyxo ai doctor --json` reports `formats: {"nyxo_checkpoint":"nyxo.model.v1","safetensors":true,"gguf":true,"onnx":true,"tokenizer_json":true}`. Protocol 6.0 exchanges plain numeric arrays/fingerprints with manual Python/NumPy; no model format is used to inflate benchmark claims. Parquet, PyArrow, Polars, DuckDB, torch, tensorflow, jax, peft, transformers and Python `onnx` packages are absent.

## 17. Multimodal capabilities

The inherited `nyx_media` crate and runtime bindings (`nyxo.ai.vision`, `nyxo.ai.audio`, `nyxo.ai.video`) were not changed in Project Eternity.

- **Vision:** PNG/BMP/PPM/PGM decode/encode, nearest/bilinear resize, grayscale, center crop, conversion to `[C,H,W]`/batched float tensors, `patchify`, `vit_patch_embedding`, `images_to_tensor`/`images_from_tensor`; `MAX_IMAGE_PIXELS=100,000,000`. JPEG/WebP/GIF are unsupported. Example C trains a 402-parameter CNN on 16 PNG images to loss 0.0 and accuracy 1.0 (section 12).
- **Audio:** WAV PCM/float/extensible decode and PCM16 encode, linear resampling (`MAX_RESAMPLE_FRAMES=100,000,000`), mono conversion, radix-2 FFT/STFT, Hann window, mel filterbank, log-mel, MFCC and summary embedding; WAV only (no MP3/FLAC). `audio.transcribe` and `audio.speak` are registered but raise `NotImplementedError` because no pretrained ASR/TTS model ships.
- **Video:** uncompressed 24-bit AVI (BI_RGB) encode/decode, temporal sampling, tensor conversion, `patch_embedding`/`embed`, `av_delta`; `MAX_VIDEO_FRAMES=200,000`; unsupported input raises explicit `MediaError`. `embed` is temporal sampling plus patch embedding, not a learned joint audio-video model; only uncompressed AVI is supported.
- **Benchmarks:** the only multimodal benchmark row is Protocol 4.0 `m4.video.avi_encode.4x320x240_rgb24`, NYXO-ONLY: 1.2667 ms median, 727.818742 MB/s output, 921,928 bytes, 8/8 checks including decode round-trip. Protocol 5.0 and Protocol 6.0 contain **zero** multimodal rows.

**Recorded correction to earlier "absent" wording:** OpenCV (`cv2` 5.0.0 / `opencv-python` 5.0.0.93) and ffmpeg 9.0.1 (`ffmpeg version 9.0.1-full_build-www.gyan.dev`) **are installed** on this host, contrary to the "Absent offline" line in the frozen Protocol 5.0 markdown summary (`AI_BENCHMARK_PROTOCOL_5.md`, preserved unchanged) and some inherited Mission 4 narrative. `mission5_manifest.json` does not list OpenCV, ffmpeg or PyAV as absent. Neither OpenCV nor ffmpeg is imported or invoked by any Protocol 5.0 or Protocol 6.0 row, reference or measurement; PyAV (`av`) is absent; no OCR, codec or OpenCV/ffmpeg speed comparison is claimed. Available Python packages include NumPy 2.5.2/OpenBLAS 0.3.34, onnxruntime 1.30.0, pandas 3.0.5, Pillow 12.3.0, RapidOCR 1.2.3 and OpenCV 5.0.0, plus ffmpeg 9.0.1 on PATH; the frozen protocols use only manual CPython loops and manual NumPy 2.5.2 references.

## 18. AI agents

The inherited `nyx_agents` crate and `nyx_runtime/src/ai/agents.rs` bridge (3,001 lines) are exposed as `nyxo.ai.agents` / `nyxo.agents`; Project Eternity did not change their behavior.

- **Providers and transport:** message, role and tool-call types; mock/echo and OpenAI-compatible providers; HTTP transport abstraction (WinHTTP HTTPS with system certificate validation on Windows; non-Windows plain HTTP unless TLS is injected); retry/rate-limit handling and SSE streaming.
- **Tools and security:** tool registry with calculator, JSON query and file read/write/list tools; typed arguments; permission/approval policies; sandbox policies including `allow_network`; atomic budgets; retries; bounded parallel batches. P13 security hardening covers header/URL/framing validation, secret redaction and symlink-safe bundle verification.
- **Orchestration and memory:** agent loops with iteration/token/tool budgets, event streams and checkpoints; `Workflow`/`WorkflowRunner` with templates, conditions and checkpointing; `MemoryStore`, `HashingEmbedder`, `VectorIndex`, `Retriever`, `Document`, `DocumentStream` and chunking helpers.
- **Evidence and limits:** Protocol 3.0 has historical agent/RAG/ANN rows; mock and local HTTP tests exist. No hosted LLM API key exists on this host; LangChain, LangGraph and live external provider tests are absent. Protocol 4.0, 5.0 and 6.0 add no agent rows; agents are not evaluated with a fake provider, and UIR/AOT/JIT does not compile agent programs.

## 19. RAG and vector search

Inherited `nyx_agents` modules (`vector`, `ann`, `retriever`, `memory`, `chunk`, `embed`, `data`) provide:

- Deterministic `HashingEmbedder`; exact vector search with metadata filters, JSON persistence and an exact top-k fast path; a from-scratch HNSW `AnnIndex` with persistence and incremental updates; `Retriever`, `Document`, `DocumentStream`, chunking and preprocessing helpers.
- Language bindings under `nyxo.vector`: `HashingEmbedder`, `VectorIndex`, `Retriever`, `MemoryStore`, `Document`, `DocumentStream`, `documents_from_json`, `chunk_text`, `chunk_documents`, `tokenize_words`, `batch_documents`, JSON/JSONL/CSV loading and text preprocessing. Not every Rust-only `AnnIndex` method is bound in `nyxo.vector`.
- **Historical Protocol 3.0 results (not re-measured in Eternity):** known non-wins include `agent.ann.incremental_update_2048x128` LOSS S = 0.0187 (HNSW mutation versus an O(1) flat-update reference) and a filtered-vector statistical tie S = 0.971. Protocol 4.0, 5.0 and 6.0 add no vector/RAG rows.
- **Limits:** FAISS, hnswlib, PyArrow and external vector databases are absent offline; no external vector-database comparison is claimed. Project Eternity adds no vector search compiler path or benchmark, and no RAG accuracy claim is made.

## 20. Data

The inherited `nyx_data` stack provides typed columnar tables, CSV/JSONL loading, filter/sort/group/join/split and dataset conversion into typed tensors. `nyxo.ai.Dataset` exposes `from_csv`, `from_json`, `from_images`, `from_text`, array constructors, train/validation splitting, normalisation and batch iteration to the high-level API. Example A/B/C/D exercise CSV tabular data, CSV/array regression, PNG image folders and text windows end-to-end (section 12); errors such as a missing target column are explicit (`KeyError: column 'missing' not found; available columns: a, b`).

**Limits:** Parquet, PyArrow, Polars and DuckDB are not installed; no Parquet/DuckDB read path or large-scale data benchmark exists. Protocol 6.0 has zero data-engineering rows, and the examples use small synthetic datasets for mechanics and correctness only. No distributed data-loading or external data-source integration is claimed.

## 21. Language runtime, compatibility and ecosystem

NYXO is a layered Rust workspace with a Python-compatible front end and several execution tiers:

- **Front end:** `nyx_frontend` lexer, parser, AST and diagnostics (unchanged since Mission 4).
- **Runtime tiers:** Tier 0 tree-walking interpreter retained as reference/fallback; Tier 1 verified bytecode VM; Tier 2 integer specialisation; Tier 3 native x86-64 JIT for hot pure-integer functions and loops; documented static-subset AOT; and the Mission 5/Project Eternity UIR path above. `nyxo run examples/hello.nyx` prints `Hello, World!`, and the 180-case language corpus (163 output + 17 error cases) passes in the workspace suite.
- **AI stack:** `nyx_tensor`, `nyx_autograd`, `nyx_nn`, `nyx_agents`, `nyx_aig`, `nyx_media`, `nyx_data`, `nyx_json`, `nyx_uir`, `nyx_runtime`, `nyxo_cli` and the VS Code extension.
- **Historical language benchmark results (inherited, not re-run by Project Eternity; these are language-tier reports, not Protocol 6.0 rows):**
  - Tier 3 JIT versus the frozen original baseline: 10.009× geomean, 17/18 faster (0.889×–421.56×); `file_io` was 12.5% slower than the baseline median but 1.022× the same-session original; same-session geomean 9.709× with 18/18 faster.
  - JIT versus CPython: 0.664× geomean, faster on 4/18 (`fibonacci_recursive` 19.14×, `loops_nested` 1.53×, `integer_arithmetic` 1.41×, `branch_heavy` 1.24×), `set_ops` tie, 13 slower; startup 5.12×/7.15× faster.
  - JIT versus C++: 0.011×; versus Rust: 0.012× (slower on all 18).
  - AOT versus C++: 18/18 faster, geomean 2.023× (31-run) / 2.028× (101-run, p = 0.0001); versus CPython: 121.012×; versus Rust: 15/18 faster, geomean 2.217×, with losses `branch_heavy` 0.95×, `object_alloc` 0.43× and `string_ops` 0.84×.
- **What is not implemented or verified:** full CPython standard-library parity; target/package/LSP features; a Windows installer or archive; licensing/legal resolution; sidecar/directive features such as `@web` and `@database`; cross-platform runs beyond this Windows host; AVX2/FMA kernels on this CPU; CUDA compilation/testing. The JIT covers only a narrow pure-integer subset, and AOT covers only the documented static subset. The pre-existing untracked `benchmarks/python/`, `benchmarks/rust/`, `handoff.md` and `rustup-init.sh` were preserved untouched and are not part of Project Eternity evidence.

## 22. CLI, tooling and editor

**CLI (`nyxo`):** implemented commands include language run/check/build and tooling commands `new`, `doctor`, `deploy`, `verify`; Mission 5 added `coverage` and `strategy` for UIR inspection and tier control; Mission 4 added seven `nyxo ai` subcommands: `init`, `check`, `devices`, `doctor`, `benchmark`, `train`, `infer`. Flags accept `--flag value` and `--flag=value`. Environment switches include `NYXO_AOT_BACKEND=uir`, `NYXO_DUMP_UIR`, `NYXO_STRATEGY` and `NYXO_AIG_BACKEND=uir|unified`. Usage errors emit `error[NYX0001]` with `EXIT_USAGE`; runtime execution failures return `EXIT_DIAGNOSTICS`.

**Recorded CLI evidence:**

- Rebuilt release CLI: `nyxo.exe`, 20,386,398 B, SHA-256 `5b95b3d527b92aa38825ad5f2262845167f667f6783a37ae393dd42b5ba343ec`; `--version` reports the tiered runtime string (inherited probe: `nyxo 0.1.0 (tiered: interpreter, bytecode VM, specialization, native JIT)`).
- `nyxo coverage <file> --json` reports source coverage, legacy→UIR counts, optimizer counters, AOT support/error/instruction count and fallback text. `nyxo strategy <file> --override auto|interpreter|jit|tensor|gpu|aot [--run] [--json] [--specialize] [--hot N] [--no-native]` reports plans and executes or fails explicitly. Inherited Mission 5 probes showed `sum.nyx` coverage at 24 entry UIR instructions, JIT override for print-free `retval.nyx` running natively, print-containing `sum.nyx` falling back to the interpreter with steps = 203 and output `4950`, `2.5`, `3.5`, AOT override running a standalone executable, GPU override falling back to CPU with a visible note, and BigInt AOT failing with an explicit `error[NYX0001]` unsupported message.
- `nyxo ai doctor --json` exits 0 with `status="ok"`, `default_tier=3`, `cpu.simd_backend="avx1-runtime"`, `jit.code_cache_limit=8,388,608`, OpenCL GT 730 discovered, CUDA unavailable (`driver_loaded=true`, `driver_version=9010`), `native_aot={"available":false,"compiler":null}`, `ai.four_line_workflow=true`, `ai.training_device="cpu"`, 17 AI modules, format flags true, media status and explicit limitations.
- Refreshed Mission 4 examples and CLI inference probes are recorded in section 12; four-line and separate-process inference probes are in section 13.

**Editor:** the VS Code extension under `editors/vscode/` exposes 16 commands (5 `nyxo.ai*`), 12 AI snippets including `nyxai4` for the four-line workflow, hovers, completions and diagnostics. Its headless smoke check (`extension smoke: OK`, inherited from Mission 4) passes. **No live VS Code GUI session was run, and no developer-productivity benchmark (time-to-first-model, LOC reduction, etc.) was measured.** Therefore no productivity claim is made. Target/package/LSP support remains unimplemented, and there is no installer/archive.

## 23. Website and documentation

**Generated public website (commit `74296d7`, 16 files, +4,123 lines):** `website/` is generated by `website/tools/build_site.py` from the frozen Protocol 6.0/5.0 JSON and refreshed Mission 4 example results. It contains five indexable pages (`index.html`, `docs.html`, `examples.html`, `benchmarks.html`, `comparisons.html`), `404.html`, `sitemap.xml`, `robots.txt`, `site.webmanifest`, `.nojekyll`, local `assets/style.css`, `assets/site.js`, `assets/og-card.png` and `favicon.svg`. There are no trackers, external fonts, external scripts, sponsored links, invented rankings or fake backlinks.

- **SEO/crawler basics:** canonical base URL `https://cursedheist-byte.github.io/nyxo-programming-language/`; per-page title/description, canonical, Open Graph and Twitter metadata, JSON-LD structured data, breadcrumbs, skip links and accessible mobile navigation. Regular pages use relative asset links; `404.html` uses root-relative `/nyxo-programming-language/...` URLs and `noindex,follow`. `sitemap.xml`, `robots.txt` and `site.webmanifest` are present and internally validated.
- **Static validation:** `website/tools/validate_site.py` passes: required pages/assets, internal links and anchors, sitemap/robots/manifest consistency, and all 25 Protocol 6.0 row IDs are checked against the frozen data.
- **Local headless browser QA:** PASS at desktop and 390 px mobile widths: 5 indexable pages return HTTP 200; 0 console errors, 0 page errors, 0 failed requests, 0 px horizontal overflow; mobile navigation changes from hidden to visible, sets `aria-expanded` false→true, is 278 px wide and closes; copy button changes `Copy`→`Copied`; anchor `docs.html#fourline` lands at top offset 0; 404 page has title `Page not found - NYXO`, robots `noindex,follow` and no canonical. QA logs/screenshots are in `E:/nyxo-target/scratch_eternity/site_*.png` and `qa_site_run2.log`. Note: the QA script's `brokenLocalAssets` field merely lists relative asset hrefs because the script filters relative URLs out of its network probe; live verification below proves those assets are HTTP 200 and byte-identical, so this field is not a broken-asset finding.
- **Public deployment verification (not merely local):** GitHub API reported `private=false`, `has_pages=true`, `default_branch=main`; the site was deployed on an orphan `gh-pages` branch at commit `3bf0b7cd9cfad8ba4f3e2eba2470e47e3a5ab695`. `https://cursedheist-byte.github.io/nyxo-programming-language/` returns HTTP 200 with title `NYXO: Python-compatible language and AI stack`. Live check `E:/nyxo-target/scratch_eternity/live_site_check.log` verified 15/15 URLs HTTP 200 and remote bytes SHA-256-identical to the local files (including the base URL and explicit `index.html`, all five pages, 404, sitemap, robots, manifest, favicon, `.nojekyll` and all three assets). A missing path returns HTTP 404 with the custom page title and `noindex,follow`. Live headers include `Last-Modified: Tue, 29 Dec 2026 17:49:56 GMT`.
- **Documentation reconciliation:** working-tree updates reconcile `README.md`, `PROJECT_COMPLETION.md`, `docs/ai/STATUS.md`, `docs/ai/BENCHMARKS.md`, `docs/ai/README.md`, `docs/ai/ARCHITECTURE.md`, `benchmarks/ai/README.md`, `docs/adr/README.md` and the new `docs/adr/0028-project-eternity-optimizations-protocol-6.md`. Stale "Pages disabled"/"404" claims were corrected only after live verification; current state is documented as live. The docs state 8 AIG legacy/UIR pairs with UIR faster on 2 (MLP and fused elementwise) and slower on 6, and preserve all loss/anomaly caveats. Offline `tools/validate_docs.py` (UTF-8 run) checked 536 Markdown files and 1,637 links: YAML OK, EBNF OK (5 productions, 4 integration roots), traceability OK (37 requirements, 16 artifacts, 11 gates), and **0 broken links/anchors in repository-owned documentation**; all 413 reported broken links/anchors are inside pre-existing `editors/vscode/node_modules/**` (excluded from the repo-owned result; section 27).

## 24. Protocol 6.0 methodology, audit and anomaly disclosure

Protocol 6.0 is frozen in `benchmarks/ai/AI_BENCHMARK_PROTOCOL_6.md` (15,420 B, SHA-256 `e60ef49f87da563a42d58daa3ee836a304a450a80845ad55c8dfd82ad1bc7c58`) and `benchmarks/ai/benchmark_protocol_m6.json` (136,525 B, SHA-256 `30e56e5fe1ac0f47d417ba0f5f6f7a3a80e8247dc27f7e1ddc2422c8e160ea79`). It writes only new `*_m6` artifacts and `results/raw_m6/`; all historical protocols and artifacts remain byte-identical.

**Rows and references:** all 25 workload IDs are inherited unchanged from Protocol 5.0 and keep the `m5.*` prefix as stable identifiers: 24 matched rows plus 1 standalone-AOT NYXO-ONLY row. The reference executable is pinned `benchmarks/ai/python_baseline_m5.py` (15,292 B, SHA-256 `e2165eab6666dbce92dfd5019ed3c02bf426decac571a5209d5b53e69c84c644`) and executed fresh inside every block; raw reference files intentionally keep the `python_m5` filename suffix and the `protocol: "5.0"` field because the reference source is pinned from Protocol 5.0. References are executable manual CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34 code, not a deep-learning framework. NYXO rows execute workspace Rust/MASM code with no external BLAS or CUDA.

**Campaign design:** 4 fresh ABBA interleaved blocks (`nyxo → python_m5`, `python_m5 → nyxo`, `nyxo → python_m5`, `python_m5 → nyxo`) in fresh processes; 3 warm-up + 30 measured reps per row per block = 120 pooled samples per side. The AOT row launches a fresh standalone executable for each measured rep (120 subprocess launches). JIT compilation occurs during warm-up and is excluded. Campaign `campaign_run.json` records start `2026-12-29T17:35:49.250805+00:00`, finish `2026-12-29T17:36:22.186469+00:00`, all 8/8 steps exit 0, `ok=true`, source/harness hashes matching current sources and raw-file hashes. The frozen raw block files are `raw_m6/block{1..4}_{nyxo,python_m5}.json` (hashes in section 30).

**Statistics and verdicts:** monotonic wall clock; pooled median; `S = median(T_ref) / median(T_NYXO)`; seeded percentile bootstrap 95% CI for S (2,000 resamples, seed = first 64 bits of SHA-256(row id), linear interpolation); two-sided tie- and continuity-corrected normal-approximation Mann-Whitney U at alpha = 0.01 with Welch t diagnostic. WIN requires `S > 1`, CI low > 1 and p < 0.01; LOSS requires `S < 1`, CI high < 1 and p < 0.01; otherwise STATISTICAL TIE. Close comparison is flagged for `0.95 <= S <= 1.05`; ties are never wins; NYXO-ONLY rows are never wins or losses; no outlier trimming; no cross-tier pooled score.

**Independent audit and correctness gate:** every row's declared checks must pass or the row is INVALID. `benchmarks/ai/compare_results_m6.py` (93,889 B, SHA-256 `94ea19d59c5183a65bd8fc3ed93429ed72a63f2663723be7f7f4182e149e93d2`) independently re-parses all raw blocks, recomputes arithmetic/statistics/classifications, validates JIT/AOT metadata, optimizer/fusion counters, training loss decrease and parameter counts, pair parity, source/harness hashes and historical protocol hashes. Official results: 25/25 rows valid; 307/307 row checks, 0 failed; 9/9 global checks; 9/9 protocol audit checks; `audit_ok=true`; 0 INVALID. The independent `run_campaign_m6.py` (8,497 B, SHA-256 `6ab48f7454300a5c09339e8a28aa4cff457addbfce564e7b905d0840a3b2a79e`) drove the 8 steps.

**Contamination and rerun disclosure (material to reading the results):**

- The frozen `raw_m6/` directory is the **second complete Protocol 6.0 campaign**. An earlier complete campaign was superseded after showing the same `mlp_relu` Python reference anomaly and concurrent desktop/browser load. Both campaigns used the same binaries and scripts. Every row of the frozen campaign is reported without row-level selection.
- The Python `mlp_relu` reference timings in frozen `raw_m6` have medians from 5.33 to 32.23 ms, with bimodal raw samples spanning roughly 0.6–39 ms. A manual rerun measured `m5.aig_legacy.mlp_relu` median 12.2924 ms (raw 0.6–38.657) and `m5.aig_uir.mlp_relu` median 14.9736 ms (raw 0.595–39.261), versus roughly 0.50/0.526 ms in Protocol 5.0. This is a reference-timing anomaly, not a NYXO speedup. The two `mlp_relu` rows mechanically satisfy the strict WIN rule in the frozen data, but they are marked `WIN* (contaminated)` here, are **not cited as NYXO performance wins**, and are excluded from the honest non-anomalous tally. The official tier/domain geomeans are still computed from all strict rows as the protocol requires, so `.718364` (integrated) and `1.390995` (domain G) include those two rows and carry this caveat.
- Shared-host noise also moved NYXO and reference absolute times on unchanged workloads between Protocol 5.0 and 6.0. Cross-campaign deltas in this report are descriptive, not controlled single-process A/B comparisons. Within Protocol 6.0, the controlled evidence is the paired ABBA sampling and the NYXO-internal pairs.
- No Protocol 6.0 row uses GPU, C++, Rust-framework or deep-learning-framework baselines; none is claimed. Protocol 6.0's only NYXO-ONLY row is the standalone AOT executable.

## 25. Protocol 6.0 results and comparisons

**Official tier summary (strict rules over all 24 matched rows):**

| Tier | Rows | WIN | LOSS | TIE | NYXO-ONLY | Geomean S (matched verified) | n |
|---|---:|---:|---:|---:|---:|---:|---:|
| runtime | 5 | 1 | 4 | 0 | 0 | 0.548002 | 5 |
| native | 2 | 2 | 0 | 0 | 0 | 14.278561 | 2 |
| end-to-end | 2 | 0 | 0 | 1 | 1 | 1.062716 | 1 |
| integrated | 16 | 3 | 8 | 5 | 0 | 0.718364 | 16 |

**Official domain summary:** domain G (unified compiler/runtime): 8 rows = 3 WIN / 4 LOSS / 1 NYXO-ONLY, geomean 1.390995 (n = 7); domain B (ML training): 1 row = 1 TIE, geomean 1.062716 (n = 1); domain A (numerical computing): 16 rows = 3 WIN / 8 LOSS / 5 TIE, geomean 0.718364 (n = 16). Strict overall: 6 WIN / 12 LOSS / 6 TIE + 1 NYXO-ONLY. Excluding the two contaminated `mlp_relu` wins, the non-anomalous matched record is **4 WIN / 12 LOSS / 6 TIE** (22 rows); the two integrated winners left are the UIR LayerNorm win and no other non-MLP integrated win, while the runtime and native wins are unchanged. No cross-tier pooled geomean is reported.

**All 25 frozen Protocol 6.0 rows (T_NYXO ms | T_ref ms | S | 95% CI S | MW p | Verdict | Checks):**

| Row | NYXO ms | Ref ms | S | 95% CI | p | Verdict | Checks |
|---|---:|---:|---:|---|---:|---|---|
| `m5.uir.scalar.sum_loop.interpreter` | 51.238 | 20.82185 | 0.406375 | [0.376121, 0.4438] | 0.0 | LOSS | 11/11 |
| `m5.uir.scalar.sum_loop.jit` | 1.13405 | 19.7995 | 17.459107 | [15.7303, 18.358862] | 0.0 | WIN | 11/11 |
| `m5.uir.scalar.sum_loop.aot` | 6.2666 | — | — | — | — | NYXO-ONLY | 9/9 |
| `m5.uir.bigint.factorial50.interpreter` | 0.0266 | 0.0062 | 0.233083 | [0.207131, 0.340909] | 0.0 | LOSS | 11/11 |
| `m5.uir.scalar.float_loop.jit` | 1.67865 | 19.6023 | 11.677419 | [10.930359, 12.678517] | 0.0 | WIN | 11/11 |
| `m5.uir.cross_domain.scalar_tensor_mix` | 0.00635 | 0.0099 | 1.559055 | [1.28125, 1.8] | 1e-06 | WIN | 11/11 |
| `m5.uir.tensor.elem_chain.unfused` | 1.6774 | 0.8101 | 0.482950 | [0.460243, 0.534121] | 0.0 | LOSS | 12/12 |
| `m5.uir.tensor.elem_chain.fused` | 1.2119 | 0.8398 | 0.692961 | [0.62592, 0.712593] | 0.0 | LOSS | 12/12 |
| `m5.train.linear_mse_step.b32x64_f32` | 0.1156 | 0.12285 | 1.062716 | [0.989326, 1.083627] | 0.239529 | TIE | 13/13 |
| `m5.aig_legacy.matmul.256x256_f32` | 0.7836 | 0.52665 | 0.672090 | [0.597263, 0.873933] | 0.0 | LOSS | 13/13 |
| `m5.aig_uir.matmul.256x256_f32` | 1.1489 | 0.67405 | 0.586692 | [0.514488, 0.749967] | 0.0 | LOSS | 13/13 |
| `m5.aig_legacy.softmax.64x512_f32` | 0.63915 | 0.6993 | 1.094109 | [0.960667, 1.25549] | 0.003176 | TIE | 13/13 |
| `m5.aig_uir.softmax.64x512_f32` | 0.64255 | 0.6037 | 0.939538 | [0.901841, 0.973552] | 0.23146 | TIE | 13/13 |
| `m5.aig_legacy.layernorm.64x256_f32` | 0.18335 | 0.204 | 1.112626 | [0.972452, 1.264641] | 0.153784 | TIE | 13/13 |
| `m5.aig_uir.layernorm.64x256_f32` | 0.19525 | 0.22705 | 1.162868 | [1.113918, 1.238517] | 0.0 | WIN | 13/13 |
| `m5.aig_legacy.rmsnorm.64x256_f32` | 0.17715 | 0.0941 | 0.531188 | [0.514443, 0.632216] | 0.0 | LOSS | 13/13 |
| `m5.aig_uir.rmsnorm.64x256_f32` | 0.1868 | 0.08835 | 0.472966 | [0.39797, 0.622591] | 0.0 | LOSS | 13/13 |
| `m5.aig_legacy.mlp_relu.32x256x512_f32` | 2.367 | 14.6209 | 6.176975 | [2.251165, 10.157155] | 0.0 | WIN* (contaminated) | 13/13 |
| `m5.aig_uir.mlp_relu.32x256x512_f32` | 1.95955 | 7.221 | 3.685030 | [2.026929, 7.899098] | 1.7e-05 | WIN* (contaminated) | 13/13 |
| `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 0.1124 | 0.0236 | 0.209964 | [0.199147, 0.231293] | 0.0 | LOSS | 12/12 |
| `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 0.1168 | 0.0233 | 0.199486 | [0.191488, 0.219308] | 0.0 | LOSS | 12/12 |
| `m5.aig_legacy.attention_single_head.64x64_f32` | 0.2627 | 0.24855 | 0.946136 | [0.926779, 1.151917] | 0.230009 | TIE | 13/13 |
| `m5.aig_uir.attention_single_head.64x64_f32` | 0.26935 | 0.2297 | 0.852794 | [0.813693, 0.988783] | 0.028418 | TIE | 13/13 |
| `m5.aig_legacy.fused_elementwise.64x256_f32` | 2.26425 | 0.37995 | 0.167804 | [0.149311, 0.176885] | 0.0 | LOSS | 13/13 |
| `m5.aig_uir.fused_elementwise.64x256_f32` | 0.89665 | 0.26515 | 0.295712 | [0.282193, 0.339312] | 0.0 | LOSS | 13/13 |

**All 9 NYXO-internal supplementary pairs (all output fingerprints bit-identical; never counted as WIN/LOSS):**

| Pair (baseline → candidate) | Baseline ms | Candidate ms | Candidate time delta | MW p | Direction |
|---|---:|---:|---:|---:|---|
| `elem_chain` (unfused → fused) | 1.6774 | 1.2119 | -27.751% | 0.0 | fused faster |
| `matmul.256x256_f32` (legacy → UIR) | 0.7836 | 1.1489 | +46.618% | 0.0 | UIR slower |
| `softmax.64x512_f32` (legacy → UIR) | 0.63915 | 0.64255 | +0.532% | 0.737841 | UIR slower |
| `layernorm.64x256_f32` (legacy → UIR) | 0.18335 | 0.19525 | +6.490% | 0.002355 | UIR slower |
| `rmsnorm.64x256_f32` (legacy → UIR) | 0.17715 | 0.1868 | +5.447% | 0.000421 | UIR slower |
| `mlp_relu.32x256x512_f32` (legacy → UIR) | 2.367 | 1.95955 | -17.214% | 4e-06 | UIR faster (supplemental only) |
| `embedding.1024x64_idx32x8_f32` (legacy → UIR) | 0.1124 | 0.1168 | +3.915% | 0.075889 | UIR slower |
| `attention_single_head.64x64_f32` (legacy → UIR) | 0.2627 | 0.26935 | +2.531% | 0.00762 | UIR slower |
| `fused_elementwise.64x256_f32` (legacy → UIR) | 2.26425 | 0.89665 | -60.40% | 0.0 | UIR faster |

**Protocol 5.0 → Protocol 6.0 descriptive comparison (same 25 IDs, not a controlled single-process A/B):**

| Row | Protocol 5.0 S | P5 verdict | Protocol 6.0 S | P6 verdict |
|---|---:|---|---:|---|
| `m5.uir.scalar.sum_loop.interpreter` | 0.205598 | LOSS | 0.406375 | LOSS |
| `m5.uir.scalar.sum_loop.jit` | 16.863555 | WIN | 17.459107 | WIN |
| `m5.uir.scalar.sum_loop.aot` | — | NYXO-ONLY | — | NYXO-ONLY |
| `m5.uir.bigint.factorial50.interpreter` | 0.217327 | LOSS | 0.233083 | LOSS |
| `m5.uir.scalar.float_loop.jit` | 12.218252 | WIN | 11.677419 | WIN |
| `m5.uir.cross_domain.scalar_tensor_mix` | 1.151515 | WIN | 1.559055 | WIN |
| `m5.uir.tensor.elem_chain.unfused` | 0.228702 | LOSS | 0.482950 | LOSS |
| `m5.uir.tensor.elem_chain.fused` | 0.167143 | LOSS | 0.692961 | LOSS |
| `m5.train.linear_mse_step.b32x64_f32` | 0.604893 | LOSS | 1.062716 | TIE |
| `m5.aig_legacy.matmul.256x256_f32` | 0.622660 | LOSS | 0.672090 | LOSS |
| `m5.aig_uir.matmul.256x256_f32` | 0.732143 | LOSS | 0.586692 | LOSS |
| `m5.aig_legacy.softmax.64x512_f32` | 0.798984 | LOSS | 1.094109 | TIE |
| `m5.aig_uir.softmax.64x512_f32` | 0.706711 | LOSS | 0.939538 | TIE |
| `m5.aig_legacy.layernorm.64x256_f32` | 1.150720 | WIN | 1.112626 | TIE |
| `m5.aig_uir.layernorm.64x256_f32` | 1.066751 | WIN | 1.162868 | WIN |
| `m5.aig_legacy.rmsnorm.64x256_f32` | 0.559713 | LOSS | 0.531188 | LOSS |
| `m5.aig_uir.rmsnorm.64x256_f32` | 0.541235 | LOSS | 0.472966 | LOSS |
| `m5.aig_legacy.mlp_relu.32x256x512_f32` | 0.396976 | LOSS | 6.176975 | WIN* (contaminated) |
| `m5.aig_uir.mlp_relu.32x256x512_f32` | 0.361200 | LOSS | 3.685030 | WIN* (contaminated) |
| `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 0.184145 | LOSS | 0.209964 | LOSS |
| `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 0.170290 | LOSS | 0.199486 | LOSS |
| `m5.aig_legacy.attention_single_head.64x64_f32` | 0.728648 | LOSS | 0.946136 | TIE |
| `m5.aig_uir.attention_single_head.64x64_f32` | 0.661845 | LOSS | 0.852794 | TIE |
| `m5.aig_legacy.fused_elementwise.64x256_f32` | 0.109413 | LOSS | 0.167804 | LOSS |
| `m5.aig_uir.fused_elementwise.64x256_f32` | 0.098756 | LOSS | 0.295712 | LOSS |

**Reading the movement honestly:** several NYXO absolute times fell (for example `sum_loop` interpreter 84.1705 → 51.238 ms; BigInt 0.03405 → 0.0266 ms; `elem_chain` unfused 2.4134 → 1.6774 ms and fused 3.27475 → 1.2119 ms; training 0.1349 → 0.1156 ms), while others rose slightly (JIT sum 1.03485 → 1.13405 ms; float JIT 1.65245 → 1.67865 ms; most AIG legacy/UIR absolute times), and reference times moved too (`sum_loop` reference 17.30525 → 20.82185 ms; BigInt 0.0074 → 0.0062 ms; training reference 0.0816 → 0.12285 ms; `elem_chain` reference 0.55195/0.54735 → 0.8101/0.8398 ms). Because the host is shared and Protocol 6.0 is a new campaign, no single absolute-change figure is isolated as a pure optimization effect. The defensible claims are: the frozen Protocol 6.0 verdicts and pairs above; the reversal of the `elem_chain` fusion pair; the large UIR-versus-legacy gain on `fused_elementwise`; and the disclosed losses/ties.

## 26. Numerical correctness

Correctness is a gate for timing eligibility in Protocol 6.0: any failed row check makes the row INVALID. The frozen campaign has 25/25 valid rows, 307/307 row checks, 0 failed checks, 0 INVALID.

- **Floating-point fingerprints:** reduction fingerprints `(numel, first, sum, abs_sum)` are checked against manual NumPy references with tolerance `|diff| <= rel * max(1, |nyxo|, |ref|) + abs_floor`, `rel = 2e-4`, `abs_floor = 1e-5`, and exact `numel`; fingerprints must be constant across all four blocks. Both `elem_chain` rows and all 16 AIG rows pass. All 9 NYXO-internal pairs (`elem_chain` unfused/fused and all 8 AIG legacy/UIR pairs) are bit-identical to each other (18/18 audit checks). Only the 4 matmul and embedding AIG rows are bit-identical to NumPy; the other 12 AIG rows differ slightly within tolerance, as expected for fused/strided accumulation order.
- **Exact scalar and BigInt results:** `sum_loop` interpreter/JIT/AOT result `20000100000`; F64 loop result `2423401520123.5557`; cross-domain result `55.0`; BigInt factorial(50) exact decimal `30414093201713378043612608166064768844377641568960512000000000000`. Exactness is checked by the auditor with tolerance 0.0 or string equality.
- **JIT metadata:** both JIT rows require `jit_compiled=true` and `jit_native_calls>=30`; both recorded `jit_native_calls=33`, 11/11 checks.
- **Optimizer/fusion metadata:** unfused `elem_chain` requires `optimizer_applied=false` and zero counters; fused requires `fused_regions_created=1`, `elementwise_ops_fused=5`, `optimizer_rounds=2`, memory peak 131,072 B = naive 131,072 B. AIG rows validate graph/UIR deterministic metadata.
- **Training row:** parameters 4,160 on both sides; loss strictly decreases and agrees within 1e-4 (`0.4343302547931671` → `0.3816714882850647`); `loss_decreased=true`; 3/3 training row checks.
- **AOT row:** `result_value=20000100000`, `aot_subprocess=true`, `aot_entry_printed_result=true`, `aot_instructions=9`, deterministic extras, no fingerprint; 1/1 AOT row check; stdout and exit 0 on all 120 fresh subprocess launches.
- **Audit breakdown (all passed):** 9/9 global checks — historical protocols immutable (2.5/3.0/4.0/5.0 all unchanged), raw files parse (8/8), schema/row sets (4 blocks × 25 NYXO + 4 × 24 Python, protocol order), environment consistency, campaign manifest/hashes/source/harness match, Protocol 5.0 artifacts present/untouched, 10/10 reference sources present, 9/9 NYXO-internal pairs bit-identical, strict classification crosscheck. 9/9 protocol audit checks — row arithmetic/recomputation (75/75), finite positive raw numeric checks (50/50), deterministic fields constant (50/50), result/fingerprint tolerance + deterministic extras (48/48), declared NYXO metadata (24/24), training strict-loss/parameter checks (3/3), AOT NYXO-ONLY checks (1/1), pair parity (18/18), work/rate and close-comparison pooled-rep checks (38/38). Total 307 row checks.
- **Semantic tests:** UIR tests cover 64-bit wrapping, traps for division/floor-division/modulo by zero, float divide/modulo by zero, negative exponent, shifts outside `0..64`, total numeric casts, `i64::MIN/-1` floor-modulo 0, BigInt exactness, F32 non-fusion, verifier rejection of invalid SSA/CFG/types/stale metadata/ownership/device violations, naive versus planned memory, Concat shape sums, Flatten shape inference, fused evaluator scalar-broadcast/F32-leaf behavior and broadcast-aware fusion eligibility. Workspace tests also cover inherited autograd finite-difference gradcheck, loss/reference agreement, optimizer properties and checkpoint round-trips.
- **Known numerical caveats:** AOT float-to-Int uses `cvttsd2si`, which differs from Rust's saturating cast for out-of-range values; this is disclosed and not exercised by Protocol 6.0 rows. Only one host/platform and deterministic synthetic workloads are tested; tolerances are declared rather than a formal floating-point proof; no GPU numerical tests exist in Protocol 6.0. Protocol 6.0 does not re-run language benchmark or Protocol 3.0 LLM/media numerics.

## 27. Test evidence

All commands ran offline from the repository root with `CARGO_TARGET_DIR=E:/nyxo-target`; the final workspace test gate used one Cargo job.

| Evidence | Result | Log / location |
|---|---|---|
| `cargo fmt --all -- --check` | exit 0 | final validation run |
| `cargo test --offline --workspace -j 1` | exit 0; **507 passed, 0 failed, 0 ignored** across 71 `test result:` lines (recomputed from log) | `E:/nyxo-target/scratch_eternity/full_test_final.log` |
| Test-count change | 505 (Mission 5) → 507: two new `nyx_uir` tests `fused_evaluator_handles_borrowed_scalar_broadcast_and_f32_leaves` and `fusion_cost_model_skips_multi_dim_broadcast_but_keeps_scalar_broadcast`; F64 slice/view assertions added inside existing `random_determinism_and_misc_ops` in `nyx_tensor`; reusable phi buffer covered by existing loop/recursion tests | `crates/nyx_uir/`, `crates/nyx_tensor/` |
| Release CLI and harness builds | exit 0; `nyxo.exe` 20,386,398 B `5b95b3d5…a343ec`; `nyx_ai_bench.exe` 4,491,787 B `8ad67a85…184636a5`; release build finished in 5m 14s with 80 pre-existing `nyx_runtime` warnings | `E:/nyxo-target/scratch_eternity/build_release_final.log` |
| Python protocol scripts | `py_compile` exit 0 for `python_baseline_m5.py`, `run_campaign_m6.py`, `compare_results_m6.py` | final validation run |
| Four-line workflow probe | real training/parameter changes/loss decrease/save/reload/separate-process inference/tamper and missing-file rejection; `TRAIN_PROBE_OK`, `INFER_PROBE_OK` | `E:/nyxo-target/scratch_eternity/eternity_probe/{train,infer}.{nyx,out}` |
| Mission 4 examples refreshed | A–F all exit 0, `ok=True`, overall PASS with release binary at `835f809`; CLI infer checks PASS | `examples/ai/mission4/results/{EXAMPLES_M4_RESULTS.md,examples_m4_results.json}` (commit `d796abd`) |
| Protocol 6.0 comparator/auditor | exit 0; 25/25 rows valid, 307 checks, 9/9 global, 9/9 audit, `audit_ok=true` | `benchmarks/ai/results/methodology_audit_m6.json` |
| Website static validator | PASS (pages, assets, links/anchors, sitemap/robots/manifest, all 25 row IDs) | `website/tools/validate_site.py` |
| Website headless QA | PASS desktop + 390 px mobile; 0 console/page errors, 0 failed requests, 0 px overflow; nav/copy/anchor/404 checks pass | `E:/nyxo-target/scratch_eternity/qa_site_run2.log`, `site_*.png` |
| Documentation validator (UTF-8) | 536 Markdown files, 1,637 links: YAML OK, EBNF OK, traceability OK; **0 broken links/anchors in repository-owned docs**; 413 broken links/anchors all inside pre-existing `editors/vscode/node_modules/**` (outside repo-owned docs, excluded); warnings only for pre-existing heuristic version mentions | `E:/nyxo-target/scratch_eternity/validate_docs_eternity.log` |

**Test-count history:** Protocol 2.5 / earlier baseline had 432 workspace tests; Mission 4 (Protocol 4.0) had 464 across 63 result lines; Mission 5 (Protocol 5.0) had 505 across 71 result lines; Project Eternity has 507 across 71 result lines. The historical Mission 4/5 suites include the 180-case language corpus (163 output + 17 error), 12 byte-exact AI `.nyx` cases, `mission4_examples` (2 tests running all A–F), `nyxo_api` (16 tests covering the four-line workflow, datasets, checkpoints/resume, early stopping, BatchNorm1d, label smoothing, attention/GQA/block, custom Model, tokenizer, image classifier), media tests, `nyx_uir` 22 tests, `nyx_aig` UIR tests, runtime UIR pipeline tests and CLI tests; all pass in the 507-test run.

**Not verified / unavailable:** no live VS Code GUI session (headless smoke only), no Linux/macOS/cross-platform run, no CUDA hardware/toolkit run, no C/C++ compiler for legacy AOT, no PyTorch/TensorFlow/JAX/Rust-framework comparisons, no hosted LLM API test, no energy or hardware performance counters, no production external model checkpoints, and no formal proof. Passing tests are finite evidence, not exhaustive verification.

## 28. Security, reliability and integrity

- **Checkpoint integrity:** `nyxo.model.v1` checkpoints include SHA-256 integrity fields. The Project Eternity probe verified that body modification is rejected (`checkpoint integrity check failed: optimizer sha256 0bc83386… does not match header 6`), header tampering is rejected (`checkpoint architecture is missing 'out_features'`), missing files raise explicit errors (`cannot read 'does_not_exist.nyxk' ... os error 2`), weights-only checkpoints are rejected, and unmerged LoRA save raises `NotImplementedError`. Valid checkpoints reload with identical predictions/loss.
- **Format and agent hardening:** inherited Safetensors/GGUF/ONNX-subset/tokenizer readers and the `nyx_agents` transport include validation and explicit errors; P13 hardening covers header/URL/framing validation, secret redaction and symlink-safe bundle verification. No external-framework bridge is claimed.
- **Compiler/runtime safety:** the UIR verifier enforces SSA dominance, CFG/phi integrity, types/shapes, effect metadata and ownership/device/free rules before execution; the optimizer re-verifies input and output. Runtime traps are explicit (division/modulo by zero, negative integer exponent, invalid shift, `i64::MIN/-1` defined behavior), JIT native traps are confirmed by the interpreter, JIT cache size is bounded, specialization guards deoptimise on mismatch, and JIT/AOT unsupported constructs fail with structured errors rather than silent miscompilation. Strategy fallbacks carry recorded reasons. AOT assembles/links in a unique scratch directory that is cleaned up; there is no interpreter fallback hidden inside standalone AOT output.
- **Protocol integrity:** frozen Protocols 2.5/3.0/4.0/5.0, their artifacts and `release/nyxo.exe` were hash-verified unchanged; the Protocol 6.0 audit independently verifies source and harness hashes, campaign manifest hash consistency, historical immutability, raw file schema, statistics, correctness and deterministic metadata. Contamination and rerun history are disclosed rather than hidden. No frozen artifact was edited.
- **Web and repository integrity:** the website is fully static, generated from frozen inputs, with local assets only and no trackers, external fonts, external scripts, forms, backends or sponsored links; it was verified live and byte-identical. Pre-existing untracked `benchmarks/python/`, `benchmarks/rust/`, `handoff.md` and `rustup-init.sh` were preserved untouched; preserved user files were not modified. No secrets, API keys or private data were added.
- **Residual security limits:** this is an engineering test suite, not a formal security audit or fuzzing/penetration-test claim. There is no code signing, installer, sandbox-escape study, cross-platform security validation, live hostile-network provider test, or verified production checkpoint parser fuzzing. The host is a single shared Windows 10 machine and the runtime is CPU-only for training.

## 29. Limitations and remaining work

**Performance and measurement limits (all losses shown, not hidden):**

- The official strict Protocol 6.0 record is 6 WIN / 12 LOSS / 6 TIE + 1 NYXO-ONLY, but two wins are the disclosed contaminated Python `mlp_relu` rows and are not cited as NYXO wins. The honest non-anomalous matched record is **4 WIN / 12 LOSS / 6 TIE** across 22 rows.
- The UIR scalar interpreter still loses to CPython on `sum_loop` (51.238 vs 20.82185 ms, S = 0.406375) and BigInt factorial(50) (0.0266 vs 0.0062 ms, S = 0.233083), despite real improvements over Protocol 5.0.
- `elem_chain` fused now beats unfused by 27.751%, but both NYXO rows still lose to NumPy (unfused S = 0.482950, fused S = 0.692961); the fused evaluator does not reuse memory slots in this row (peak 131,072 B = naive).
- Six of nine NYXO-internal pairs are slower on the UIR/fused side, including matmul (+46.618% slower UIR vs legacy), LayerNorm (+6.490%), RMSNorm (+5.447%), embedding (+3.915%), attention (+2.531%) and softmax (+0.532%). `mlp_relu` UIR-vs-legacy is faster (-17.214%) but its matched reference timings are anomalous; only `fused_elementwise` (-60.40%) and `elem_chain` (-27.751%) are clean performance gains among the pairs.
- Most integrated/AIG rows lose or tie. Official integrated geomean 0.718364 includes the two contaminated MLP wins and must not be presented as a clean competitive result; excluding them, the clean integrated rows are 1 WIN / 8 LOSS / 5 TIE.
- Training ties (S = 1.062716, p = 0.239529) and remains slower than or equal to the timing noise; it is not lowered to UIR. `nyxo.ai` is interpreter/VM tier, not compiled.
- Protocol 6.0 has no GPU, C++, Rust-framework or deep-learning-framework rows; references are manual CPython/NumPy. Shared-host noise, no CPU pinning and no energy/hardware counters limit precision; cross-campaign deltas are not a controlled single-process A/B test. Only one Windows host with AVX1 only (no AVX2/FMA exercised) was tested.

**Architectural, coverage and ecosystem limits:**

- UIR AOT/JIT support only the scalar subset; BigInt, dynamic values, tensors, containers, strings beyond constant Print, closures, exceptions, general I/O, float modulo and non-scalar parameters/returns are rejected. There is no runtime-helper table for dynamic semantics. Unproven integer parameters widen to `Rep::Big`/`Ty::BigInt` and become interpreter-only. AOT float-to-Int `cvttsd2si` differs from saturating Rust casts for out-of-range values.
- The legacy C AOT backend is unavailable because no C compiler is installed; only UIR/MASM AOT and JIT work. UIR has no GPU backend or tensor AOT/JIT. `nyxo.ai`, training and LLM inference are not lowered to UIR.
- CUDA is not compiled and the GT 730 (compute capability 2.1) is unusable for modern CUDA. OpenCL 1.1 is a separate inference-only F32 graph path, not wired into UIR, autograd, training or `nyxo.ai`; no GPU training exists and Protocol 6.0 has no GPU rows.
- Model/interoperability limits: no general ONNX runtime, no full GGUF/HF/PyTorch/TF/JAX/PEFT bridge, no production HF/GGUF/ONNX model loaded offline, no custom `ai.Model` checkpoint save/load, no automatic graph capture, no mixed precision or distributed training, no hosted LLM API key, no `from_pretrained`, no serving daemon or long-context claim. Quantisation is weight-only inference-only. LLM wins are historical Protocol 3.0 evidence, not Protocol 6.0.
- Multimodal limits: PNG/BMP/PPM/PGM only, WAV only, uncompressed AVI only; JPEG/WebP/GIF/MP3/FLAC unsupported; `transcribe`/`speak` raise `NotImplementedError`; video `embed` is not a learned joint audio-video model. OpenCV 5.0.0 and ffmpeg 9.0.1 are installed but unused by protocols; PyAV absent; no codec/OCR/video comparison claim.
- Data/vector/agents limits: no Parquet, PyArrow, Polars, DuckDB; no FAISS, hnswlib or external vector database comparison; not all Rust-only `AnnIndex` methods are bound; agent evidence is mock/local HTTP only, with no live provider test or LangChain/LangGraph integration. No RAG accuracy claim.
- Language/tooling limits: no full CPython standard-library parity, no target/package/LSP, no Windows installer/archive, licence unresolved, sidecar/directives (`@web`, `@database`, etc.) not implemented, no live VS Code GUI (headless smoke only), no developer-productivity benchmark, no cross-platform test beyond Windows 10 x86_64, and the workspace still emits 80 pre-existing `nyx_runtime` warnings. JIT language wins are narrow pure-integer historical results; AOT AOT language subset is static-only; C++/Rust language comparisons are historical and were not rerun in Eternity.
- Test evidence is finite; no formal proof, security audit, fuzzing campaign, code signing or hostile-network validation.

**Prioritized remaining work (all should preserve frozen Protocols 2.5–6.0 and use new protocol versions for new evidence):**

1. Profile and reduce UIR interpreter overhead and the remaining AIG UIR overhead; improve the broadcast/stride cost model, F64/F32 fusion strategy, memory-slot reuse and vectorization while keeping fingerprint parity.
2. Add native runtime helpers and broaden AOT/JIT to BigInt, strings, containers, closures, exceptions, I/O and tensor kernel calls; remove the `Rep::Big` over-approximation; fix AOT float-to-Int semantics.
3. Lower `nyxo.ai`/`nyx_nn`/`nyx_autograd` training and inference into UIR, then AOT/JIT them; raise `lowered_to_uir` to true only when measured. Add a UIR GPU device path (OpenCL first, CUDA only with suitable hardware/toolkit), wire it into autograd/training/`nyxo.ai`, and measure matched GPU baselines.
4. Re-run matched comparisons on a quiet dedicated host with a C/C++ compiler, Rust-framework baselines and installed PyTorch/TensorFlow/JAX/PEFT/Transformers/FAISS/llama.cpp etc. under a new frozen protocol; add energy/hardware counters and cross-platform CI.
5. Close AI/product gaps only with working code: custom Model checkpoints, full format bridges, real codecs/ASR/TTS, Parquet/DuckDB/Polars, live agent provider tests, editor GUI smoke, installer/licence resolution and warning cleanup.

**Honest acceptance assessment:** Project Eternity delivered real, tested optimizations, a corrected and audited new frozen protocol, a live accurate website, reconciled documentation and a reproducible evidence trail, and it disclosed every loss, tie, anomaly and missing comparison. It did **not** make NYXO faster than CPython/NumPy on most measured rows, did not make `nyxo.ai`/training UIR-compiled, did not unify GPU execution, and did not obtain framework/C++/Rust-framework comparisons. Claims of broad competitiveness would be false; the defensible achievements are the verified JIT wins, the real fusion/interpreter/phi improvements, the reversed fusion pair, exact correctness and integrity evidence, and the public truthful documentation.

## 30. Raw evidence, checksums, reproduction and deployment

### 30.1 Reproduction commands (PowerShell, repository root)

```powershell
$env:CARGO_TARGET_DIR = 'E:/nyxo-target'
$env:PYTHONUTF8 = '1'
cargo fmt --all -- --check
cargo test --offline --workspace -j 1
cargo build --release --offline -j 1 -p nyxo_cli
cargo build --release --offline -j 1 -p nyx_ai_bench
python benchmarks/ai/run_campaign_m6.py
python benchmarks/ai/compare_results_m6.py
python website/tools/build_site.py
python website/tools/validate_site.py
python tools/validate_docs.py
```

The four-line probe source/data are in `E:/nyxo-target/scratch_eternity/eternity_probe/` (`train.nyx`, `infer.nyx`, `toy.csv`); run the training script then the inference script with `nyxo.exe` from that directory. The Mission 4 example runner regenerates `examples/ai/mission4/results/`. Website live re-verification was performed by `E:/nyxo-target/scratch_eternity/check_live_site.py`; QA screenshots/logs and test/build logs are under `E:/nyxo-target/scratch_eternity/`. Protocol 6.0 campaign run log: `E:/nyxo-target/scratch_eternity/run_campaign_m6.log` (8/8 steps exit 0).

### 30.2 Frozen Protocol 6.0 artifacts and binaries

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `benchmarks/ai/benchmark_protocol_m6.json` | 136,525 | `30e56e5fe1ac0f47d417ba0f5f6f7a3a80e8247dc27f7e1ddc2422c8e160ea79` |
| `benchmarks/ai/AI_BENCHMARK_PROTOCOL_6.md` | 15,420 | `e60ef49f87da563a42d58daa3ee836a304a450a80845ad55c8dfd82ad1bc7c58` |
| `benchmarks/ai/results/comparison_m6.json` | 206,440 | `eab47fdd0aa8a70419f6438017b592b7d202b21dc56b2b0d45476e393e675575` |
| `benchmarks/ai/results/comparison_m6.md` | 15,030 | `b8d105c9822630f9c39dfd936306a7dde6f485297b917cc7c8aaea82efd2e87f` |
| `benchmarks/ai/results/methodology_audit_m6.json` | 18,078 | `f6c262436b09bcd9739f435dd35d5b3579456a3e9c2407474db5ed19e0372360` |
| `benchmarks/ai/mission6_manifest.json` | 465,278 | `bacd52f15d3661933b8423ce67983bd44a7cda0a37b2a504a15dcd7ccae60dca` |
| `benchmarks/ai/MISSION_6_SCORECARD.md` | 15,752 | `f8aeeed08f019498f47b1da394b9abe8c7511dc637f408b43918e0bd98bbd0ae` |
| `benchmarks/ai/results/raw_m6/campaign_run.json` | 10,519 | `04b3a1ad339a733f60001dbeedab22251290bb47ce13a1c0160dd194faf1531b` |
| `benchmarks/ai/run_campaign_m6.py` | 8,497 | `6ab48f7454300a5c09339e8a28aa4cff457addbfce564e7b905d0840a3b2a79e` |
| `benchmarks/ai/compare_results_m6.py` | 93,889 | `94ea19d59c5183a65bd8fc3ed93429ed72a63f2663723be7f7f4182e149e93d2` |
| `benchmarks/ai/python_baseline_m5.py` (pinned reference) | 15,292 | `e2165eab6666dbce92dfd5019ed3c02bf426decac571a5209d5b53e69c84c644` |
| `benchmarks/ai/harness/src/m5.rs` | 49,069 | `f54a6d025e3f17f0c7ad69f8273145fe9ea034d9371e671bf7bb6354eb0e6d52` |
| `benchmarks/ai/harness/src/main.rs` | 12,900 | `6ffce79fe1bbc66ec2719132e8316a4297eb061e6f3d042388a2d922a0e7b5e0` |
| `benchmarks/ai/harness/src/common.rs` | 19,015 | `f05c5da70ea6dafe708a560e4bde1b9c3fd2fedbf7a65addfdb9a2cd08eb52ca` |
| Rebuilt `nyxo.exe` (`E:/nyxo-target/x86_64-pc-windows-gnu/release/`) | 20,386,398 | `5b95b3d527b92aa38825ad5f2262845167f667f6783a37ae393dd42b5ba343ec` |
| Rebuilt `nyx_ai_bench.exe` (`E:/nyxo-target/x86_64-pc-windows-gnu/release/`) | 4,491,787 | `8ad67a85fcda921ca1f0ba59c4340b7e4e152c4260f9bc8b2986570c184636a5` |
| Frozen historical `release/nyxo.exe` (unchanged) | 14,569,919 | `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13` |

**Frozen raw_m6 block files (8/8 parsed, SHA-256 matched by audit):**

| File | Bytes | SHA-256 |
|---|---:|---|
| `block1_nyxo.json` | 36,470 | `5b40c83023ed769d2103122d8a8d7efa91659ba2c90319cf8591cf6be9165042` |
| `block1_python_m5.json` | 43,682 | `187d66f2e859862d14a2fb37b198fc0ad8eea9ecaac21b9e6adf24412e6328a1` |
| `block2_nyxo.json` | 36,503 | `4f05defe01f1de8d3875ba4ea7ba9c492c6945a6c26a14e201ab388d3dfce2b1` |
| `block2_python_m5.json` | 43,672 | `cec593e09922d0ac6e251ebab1a9a7754d3b46cbcc9494b41026cdf9af0e0006` |
| `block3_nyxo.json` | 36,440 | `07eaa9bb8e33756cffd8ea4c84837ffb6c34646e311eb03a7d4d61e92eb5ac56` |
| `block3_python_m5.json` | 43,708 | `83fcbda5e0830c74af58e024492f3b299842580fdea87e66aba677f458da47b6` |
| `block4_nyxo.json` | 36,473 | `afe67d45d620b29e401f655ee9202cc0ae9a4c33bfeccdd64485ec7fcdacfc02` |
| `block4_python_m5.json` | 43,706 | `677fd5833580a2c4c2c0cb9abfa1254bd8e91003721fee8640fc1685b4e35f0f` |

### 30.3 Historical protocol hashes and Protocol 5.0 artifacts (untouched)

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| Protocol 2.5 protocol (`benchmark_protocol.json`, unchanged) | — | `ebcefe0ab359b0ecd471f6711e53ddcd2baafbefeb18f8a7aaf7e0488df88b7e` |
| Protocol 3.0 protocol (`benchmark_protocol_m3.json`, unchanged) | — | `572005a9f816c3d51a58b6fc037dc71bafaa146035d34a703f92fccc454bd68c` |
| Protocol 4.0 protocol (`benchmark_protocol_m4.json`, unchanged) | — | `559eec70775c6b7669e768dd0a38c58d06c0329142376c5c08d3f503facf7f40` |
| `benchmarks/ai/benchmark_protocol_m5.json` | 134,019 | `9b7fa42722656cf57326f130d8134bdc2d820a79897d96bcb68f6036427db18e` |
| `benchmarks/ai/AI_BENCHMARK_PROTOCOL_5.md` | 38,610 | `9707bde294e22380119e1c01a009ec928950689b55bd258e0f2078b302a3bcca` |
| `benchmarks/ai/results/comparison_m5.json` | 205,734 | `ffe43df41d1e3a0332fcb198516eb00680a5b76f44001c3dc3c3fedf319b3bbb` |
| `benchmarks/ai/results/comparison_m5.md` | 14,785 | `ecee12d6f3bb1cc27e6a90dcd44d0b61dbfed96fca7e9b5acc1baf6ec9c1d8e3` |
| `benchmarks/ai/results/methodology_audit_m5.json` | 17,286 | `691cacd44802552e6d6705400e2e9ef1ed50ac672f6546657c1e3386f80ee0b8` |
| `benchmarks/ai/mission5_manifest.json` | 463,837 | `665e455cdd499687951a3f9cde131c1f1fa8147d5a1a521c484025abed333701` |
| `benchmarks/ai/MISSION_5_SCORECARD.md` | 15,641 | `ada9a0ca03fbca716423324932127bc1847620395b7dc1386fd922cec277dd68` |

### 30.4 Live website files (local bytes SHA-256-identical to live origin)

| File under `website/` | Bytes | SHA-256 |
|---|---:|---|
| `.nojekyll` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `404.html` | 7,211 | `20c8bac834875fdc1652c7dc252e954c4e5f75bee1630dfcaaaaaa2bf18d5f15` |
| `benchmarks.html` | 32,279 | `08a24fd1d641c35bf1ce42f67b836e34d255cc72e5b1cbd674c12999b834f62d` |
| `comparisons.html` | 20,820 | `805b618bf6841e6808186c3f2a03a920d9a79433df07268d0b53cf3e6b48d7d9` |
| `docs.html` | 29,470 | `85b522001784a7c86b9b44d76dd581910c8939f2e24ed98db3d45cae8e017382` |
| `examples.html` | 17,695 | `afc97866f0591fdaa8a4263304d63a5513973eafb2690d6f826ad9357f050392` |
| `favicon.svg` | 538 | `ea69c4c1e33aad4a3cf3e399fd18b4f068c65904de002bb2f318d36d09965881` |
| `index.html` | 18,088 | `a47dc0fb786e81be0f86dcb488e3516c6676eca9bf2c41534c4477da1fa3c17e` |
| `robots.txt` | 106 | `a29d4b3638f91dbb5b97fd77d8401343bc3f58da3c0a415703e64abb8766bc5a` |
| `site.webmanifest` | 439 | `a7fcc08b0e99fffde99f2a46513036f6ff97eb5008faedf120b6d1ae5c96bfe8` |
| `sitemap.xml` | 1,133 | `32b4f14fb8f63349b4b954146cfe61b9394c9ad1181f3333e6407281230eb995` |
| `assets/og-card.png` | 134,099 | `b8725220a0eb28c890473e0661d0fffd7529e85fc37786091c4a3bf8bfa70c35` |
| `assets/site.js` | 1,538 | `7a66265fd9e985c2021cce99296ccbcc57ea9028524c07a672bd47fdebeddfb` |
| `assets/style.css` | 15,723 | `66f7c6560d6f77c4375acef50e8041f1773952f3114d58061b99a9ccb06213e2` |

**Deployment verification summary:** GitHub API reported `private=false`, `has_pages=true`, `default_branch=main`; public URL `https://cursedheist-byte.github.io/nyxo-programming-language/` returned HTTP 200 with title `NYXO: Python-compatible language and AI stack`; the 15 checked URLs (base, explicit `index.html`, five pages including 404, sitemap, robots, manifest, favicon, `.nojekyll` and three assets) all returned HTTP 200 with SHA-256 matching local files (`E:/nyxo-target/scratch_eternity/live_site_check.log`); a missing path returned HTTP 404 with the custom 404 title and `noindex,follow`; live `Last-Modified` was `Tue, 29 Dec 2026 17:49:56 GMT`; the orphan `gh-pages` remote commit was `3bf0b7cd9cfad8ba4f3e2eba2470e47e3a5ab695`.

### 30.5 Git commits and final state

- `0894692` — `perf: accelerate UIR fused elementwise and interpreter hot paths` (8 files, +878 / -12).
- `835f809` — `benchmarks: add frozen Protocol 6.0 post-optimization campaign and audit` (26 files, +32,451).
- `74296d7` — `site: add generated NYXO documentation, examples and benchmark website` (16 files, +4,123).
- `d796abd` — `docs: refresh Mission 4 example results with Project Eternity release binary` (2 files, +21 / -21); at that point `origin/main` and local `main` were `d796abd28398755d97e297d928d1a5465aa183e4`.
- Documentation reconciliation (`README.md`, `PROJECT_COMPLETION.md`, `docs/ai/STATUS.md`, `docs/ai/BENCHMARKS.md`, `docs/ai/README.md`, `docs/ai/ARCHITECTURE.md`, `benchmarks/ai/README.md`, `docs/adr/README.md`), new `docs/adr/0028-project-eternity-optimizations-protocol-6.md`, this report and its byte-identical Desktop copy form the final documentation commit after `d796abd`; it is pushed without force to `origin main` and verified with `git ls-remote --heads origin`. Preserved untracked `benchmarks/python/`, `benchmarks/rust/`, `handoff.md` and `rustup-init.sh` are never staged or modified. The Desktop copy at `C:\Users\hp\OneDrive\Desktop\NYXO_PROJECT_ETERNITY_FINAL_REPORT.md` is copied from this file and SHA-256-checked for byte identity after the final report edit.

**Evidence index:** `benchmarks/ai/results/raw_m6/{block*,campaign_run.json}`, `benchmarks/ai/results/{comparison_m6.json,comparison_m6.md,methodology_audit_m6.json}`, `benchmarks/ai/{benchmark_protocol_m6.json,AI_BENCHMARK_PROTOCOL_6.md,mission6_manifest.json,MISSION_6_SCORECARD.md}`, `benchmarks/ai/README.md`, `docs/adr/0028-project-eternity-optimizations-protocol-6.md`, `docs/ai/{STATUS.md,BENCHMARKS.md,ARCHITECTURE.md,README.md,NYXO_PROJECT_OMEGA_FINAL_REPORT.md,NYXO_MISSION_4_FINAL_REPORT.md}`, `website/`, `examples/ai/mission4/results/`, plus scratch logs under `E:/nyxo-target/scratch_eternity/` (`full_test_final.log`, `build_release_final.log`, `run_campaign_m6.log`, `compare_m6.log`, `qa_site_run2.log`, `live_site_check.log`, `eternity_probe/`).

