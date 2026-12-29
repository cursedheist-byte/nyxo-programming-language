# NYXO Project Omega - Mission 5 Final Report

Date: 2026-12-29
Repository: `nyxo-programming-language` (`main`)
Mission 4 baseline: `7452e24263c33c442ebd24739548156e15a63f42` (`origin/main` before Mission 5)

## Mission 5 commits

| Commit | Subject | Contents |
|---|---|---|
| `614f5bb2d4f5a025c8e8684c3cd7784b1e472f81` | `style: apply cargo fmt --all` | 95 formatting-only tracked `.rs` files (93 rustfmt-only plus 2 files where only `return` expressions were wrapped so rustfmt is idempotent; no semantic change) |
| `c595820f835bbbddff3b5cbdfa88a2f12e315ab3` | `feat(uir): add unified nyx_uir typed SSA compiler/runtime crate` | `crates/nyx_uir` (10 source modules, 2 test files), workspace `Cargo.toml`, `Cargo.lock` |
| `0132fd1d3b398e3d874d8a172b7e25145f52f813` | `feat(compiler): integrate UIR with native pipeline, AIG, runtime and CLI` | legacy native bridge and AOT backend selection, `nyx_aig` UIR bridge and backend switch, `nyx_runtime::unified`, `nyxo coverage` / `nyxo strategy`, 19 new tests |
| `d3a0b7a8d5906cbc1b1e2dcf6f5e4029370ba2fb` | `benchmarks: add frozen Protocol 5.0 campaign, raw data and audit` | protocol, harness `m5.rs`, Python reference, runner, comparator/auditor, raw campaign, manifest, scorecard |
| `e1d48e099d8d2bfb0745001a18389db06c5d4c35` | `docs: document the Mission 5 unified compiler/runtime and Protocol 5.0` | ADR-0027, ARCHITECTURE, STATUS, BENCHMARKS, README, docs/ai/README |
| next commit after `e1d48e0` | `docs: add Project Omega final report` | this file (a file cannot contain its own commit hash; use `git log -1 -- docs/ai/NYXO_PROJECT_OMEGA_FINAL_REPORT.md`) |

A byte-identical copy of this report is stored on the Windows Desktop at
`C:\Users\hp\OneDrive\Desktop\NYXO_PROJECT_OMEGA_FINAL_REPORT.md`; equality was
verified by SHA-256 after copying.

The historical artifacts are unchanged: Protocol 2.5 protocol file SHA-256
`ebcefe0ab359b0ecd471f6711e53ddcd2baafbefeb18f8a7aaf7e0488df88b7e`,
Protocol 3.0 `572005a9f816c3d51a58b6fc037dc71bafaa146035d34a703f92fccc454bd68c`,
Protocol 4.0 `559eec70775c6b7669e768dd0a38c58d06c0329142376c5c08d3f503facf7f40`,
and frozen `release/nyxo.exe` (14,569,919 B, SHA-256
`ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13`).
The pre-existing untracked `benchmarks/python/`, `benchmarks/rust/`,
`handoff.md` and `rustup-init.sh` were not staged or modified.

## Scope, evidence and headline

Mission 5 built and executed real, integrated code, not API stubs:

- A new `nyx_uir` crate: typed SSA for general values and tensors, verifier,
  reference semantics, SSA interpreter, coordinated scalar/tensor optimizer
  with memory planning, standalone Windows x86-64 MASM AOT backend (no C
  compiler required), tiered x86-64 JIT with guards/deopt/cache/fallback, and
  an observable strategy engine.
- Bridges from the legacy native compiler pipeline and from `nyx_aig` into
  UIR, AOT backend selection in `nyxo build --aot`, and the `nyxo coverage`
  and `nyxo strategy` commands.
- Frozen Protocol 5.0 with 25 rows (24 matched + 1 NYXO-ONLY), 4 ABBA blocks
  at 30 measured reps/run, 8 raw block files, independent comparator/auditor,
  manifest, scorecard and raw logs.

**Official Protocol 5.0 scorecard:** **5 NYXO WIN / 19 NYXO LOSS / 0
STATISTICAL TIE / 1 NYXO-ONLY / 0 INVALID**; 25/25 rows valid, 307/307 row
checks, 9/9 global checks, 9/9 protocol audit checks, `audit_ok=true`.

- Tier geomeans of S (matched verified rows, never pooled across tiers):
  runtime 0.287576 (n=5), native 14.354204 (n=2), end-to-end 0.604893 (n=1),
  integrated 0.443531 (n=16).
- Domain geomeans: G unified compiler/runtime 0.878941 (n=7), B machine
  learning training 0.604893 (n=1), A numerical computing 0.443531 (n=16).
- Wins are real and specific: the two UIR JIT scalar rows (16.86x and 12.22x
  vs CPython), one cross-domain scalar/tensor row (1.1515x), and two
  LayerNorm rows (legacy 1.1507x, UIR 1.0668x).
- Every loss is disclosed in this report and in
  `benchmarks/ai/results/comparison_m5.md`: the UIR scalar interpreter and
  BigInt interpreter lose to CPython, `elem_chain` tensor rows lose to NumPy,
  the training step loses to NumPy, and 14 of 16 AIG rows lose. Fusion
  currently regresses `elem_chain` by 35.69%, and moving AIG execution to UIR
  is slower on 7 of 8 workloads (outputs bit-identical to the legacy path).

**Reference host, compiler and benchmark configuration**

| Item | Value |
|---|---|
| OS | Microsoft Windows 10 Pro 10.0.19045, x86_64 |
| CPU | Intel(R) Core(TM) i7-3770 CPU @ 3.40 GHz, 4 cores / 8 logical CPUs, 17,133,076,480 B RAM, SSE2/SSE4.1/SSE4.2/AVX1 (no AVX2, no FMA, no NEON); runtime CPUID dispatch `avx1-runtime` |
| GPU | NVIDIA GeForce GT 730, driver 391.35, OpenCL 1.1 CUDA (OpenCL C 1.1), 2 compute units, 1400 MHz, 4,294,967,296 B global memory, 49,152 B local memory, max work-group 1024; CUDA driver 9.1, compute capability 2.1, not usable; CUDA backend not compiled |
| Rust | `rustc 1.101.0 (4fe83d837, 2026-12-22)`, LLVM 23.1.8, `cargo 1.101.0 (6b5fa4792, 2026-12-16)`, target `x86_64-pc-windows-gnu` |
| Rust build profile | release: `opt-level=3`, `lto="thin"`, `codegen-units=1`, `debug-assertions=false`, `overflow-checks=false`; `RUSTFLAGS` unset; target dir `E:\nyxo-target` |
| AOT/JIT native tools | MASM `ml64.exe` (MSVC 14.51.36231, Hostx64/x64), GNU `ld` from the rustup `x86_64-pc-windows-gnu` self-contained toolchain, MinGW-w64 CRT import libraries; no C/C++ compiler installed (`nyxo ai doctor`: `native_aot.available=false`, `compiler=null`) |
| Formatting | rustfmt 1.12.0; `cargo fmt --all -- --check` exits 0 |
| Python reference | CPython 3.14.7 (`C:\Users\hp\AppData\Local\Python\pythoncore-3.14-64\python.exe`), NumPy 2.5.2, SciPy-OpenBLAS 0.3.34.0.0, onnxruntime 1.30.0, pandas 3.0.5, Pillow 12.3.0 |
| Not installed | PyTorch, TensorFlow, JAX, PEFT, Transformers, Python `onnx`, FAISS, hnswlib, LangChain, LangGraph, llama.cpp, Polars, PyArrow, DuckDB, SciPy, PyAV, CuPy, pyOpenCL; no C/C++ compiler; no hosted LLM API key. OpenCV (`cv2` 5.0.0) and ffmpeg 9.0.1 are installed on this host but were not used by any Protocol 5.0 row (section 23) |
| Release harness | `E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench.exe`, 4,450,553 B, SHA-256 `6d0e2c93e515e1acb9556f21f9f966e791a41409c2e7734fe4ff96246588f593` |
| Rebuilt release CLI | `E:/nyxo-target/x86_64-pc-windows-gnu/release/nyxo.exe`, 20,341,880 B, SHA-256 `a5ed0badddccfe920a41b5ec9c1a8167913cce7916a2a408112e6d322a36e5b2` |
| Frozen release CLI | `release/nyxo.exe`, 14,569,919 B, SHA-256 `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13` (untouched) |

---

## 1. Final compiler architecture

Mission 5 adds one shared typed-SSA compiler/runtime stack (`nyx_uir`) between
the existing language front end and the CPU/native execution paths, without
deleting the legacy pipeline:

1. **Front end -> legacy pipeline:** source is parsed and compiled to legacy
   SSA/bytecode; the interpreter, bytecode VM and legacy tier-3 JIT remain
   intact. The legacy AOT path keeps its C backend when a C compiler is
   available.
2. **Legacy native IR -> UIR bridge:** `crates/nyx_runtime/src/native/uir_bridge.rs`
   (1,253 lines) performs two-phase liveness/type analysis, inserts casts,
   rejects unsupported constructs explicitly, and compacts blocks. Unproven
   integer parameters become `Ty::BigInt` because the legacy range analysis
   marks them `Rep::Big`; those functions are interpreter-only and are
   truthfully reported as JIT/AOT-ineligible.
3. **`nyx_aig` -> UIR bridge:** `crates/nyx_aig/src/uir_bridge.rs` (577 lines)
   lowers every live AI graph node into a UIR `main` with borrowed tensor
   parameters, checks inferred shape/dtype, optimizes and re-verifies.
4. **One UIR optimizer and verifier** runs on every module from either origin.
5. **Three UIR execution engines:** reference SSA interpreter (general values
   and tensors on the CPU through `nyx_tensor` kernels), tiered x86-64 JIT
   (same hot functions, MASM -> COFF -> DLL via GNU `ld`, loaded in-process),
   and standalone x86-64 AOT (MASM -> COFF -> console executable linked with
   the MinGW-w64 CRT; no C compiler).
6. **Strategy and reporting layer:** `nyx_uir::strategy` and
   `nyx_runtime::unified` compute per-function plans, honor overrides with
   recorded fallback notes, execute, and emit JSON coverage/plan/outcome.
   `nyxo coverage` and `nyxo strategy` expose this to users.
7. **AOT/JIT backend switches:** `NYXO_AOT_BACKEND=uir` (or absence of a C
   compiler) routes `nyxo build --aot` through UIR AOT; `NYXO_DUMP_UIR` dumps
   sets the AIG backend to `uir`/`unified`. `NYXO_STRATEGY` supplies the CLI's
   default override.

Dependency direction is acyclic: `nyx_uir` depends on `nyx_tensor`,
`num-bigint`, `num-traits`; `nyx_aig`, `nyx_runtime` and `nyxo_cli` depend on
`nyx_uir`. UIR tensor execution is CPU-only; there is no UIR GPU backend.

Source/test size: `crates/nyx_uir/src` is 10,006 lines across 10 modules
(`lib.rs` 105, `ir.rs` 975, `types.rs` 1,900, `eval.rs` 689, `verify.rs` 592,
`interp.rs` 1,364, `opt.rs` 1,811, `asm_x64.rs` 1,344, `jit.rs` 752,
`strategy.rs` 474), plus 1,348 + 772 lines of integration tests.

## 2. Unified IR

`nyx_uir` is one typed SSA with explicit metadata, not a wrapper around the
legacy IR:

- **General values:** `None`, `Bool`, `Int` (64-bit wrapping), `BigInt`
  (`num-bigint`), `Float32`, `Float64`, `Complex`, `Str`, `Bytes`, `List`,
  `Tuple`, `Dict`, `Set`, `Object`, `Function`, `Closure`, `Exception`,
  `Module`, `Any`.
- **Tensors:** `Tensor(TensorTy)` with dtype, shape, strides/layout, device
  (`Cpu`, `Cuda(u32)`, `OpenCl(u32)`), ownership (`Owned`, `View`, `Borrowed`)
  and quantisation (`PerTensor`, `PerChannel`).
- **Metadata:** cached per-function effect summaries, assumptions
  (`IntRange`, `Device`, `Aligned`, `PureFunction`) and an optional memory
  plan; functions carry guards/fallback eligibility derived from inspected
  ops and the JIT eligibility predicate.
- **Instruction surface:** phi/branch/loop control, direct/indirect calls and
  recursion, `Throw`, `Free`, scalar arithmetic/comparisons/casts/builtins,
  container/object/closure ops, and tensor ops `TensorConst`, `Splat`,
  `MakeTensor`, `TensorToScalar`, `TensorBin`, `TensorUnary`, `TensorScalar`,
  `Clamp`, `FusedElementwise`, `MatMul`, `Reshape`, `Transpose`, `Permute`,
  `Flatten`, `Broadcast`, `Concat`, `Reduce`, `Softmax`, `LogSoftmax`,
  `LayerNorm`, `RmsNorm`, `Embedding`, `TensorCast`, `Quantize`, `Dequantize`,
  `DeviceTransfer`.
- **Semantics:** 64-bit wrapping `Int`; integer divide/floor-divide/modulo by
  zero trap; float divide/modulo by zero trap; negative integer exponent
  trap; shifts restricted to 0..64; total numeric casts; `i64::MIN / -1`
  floor-modulo defined as 0; exact BigInt; tensor operations delegate to
  `nyx_tensor` kernels.
- **Verifier:** checks SSA dominance/use-before-def, CFG and phi integrity,
  type/shape inference, effect-metadata freshness and tensor
  ownership/device/free rules; the optimizer verifies input and output.
- **Reference interpreter:** executes every supported op and reports output
  and step counts; it is the fallback whenever native compilation is
  ineligible. Tests: 16 in `crates/nyx_uir/tests/uir_core.rs` cover loops,
  recursion, folding/CSE/DCE, branch pruning, verifier rejections, device/
  ownership, BigInt/containers/closures, tensor fusion, F32 non-fusion, views/
  transfers/memory reuse, cross-domain quantization, print, Concat/Flatten
  shape inference.

## 3. Shared optimization passes

One optimizer (`crates/nyx_uir/src/opt.rs`, 1,811 lines) is used for legacy-
lowered and AIG-lowered modules and records 20 counters in `OptReport`:

- **Scalar:** constant folding, copy propagation, algebraic simplification,
  strength reduction, branch simplification, unreachable-block removal,
  dominance-aware in-block CSE for `Const`/`Cast`/`Un`/`Cmp`/`Bin` (float NaN
  constants skipped), dead-code elimination.
- **Tensor/views:** tensor constant folding, view simplification (reshape/
  flatten/transpose/permute/broadcast), redundant `DeviceTransfer` elimination.
- **Cross-domain fusion:** `F64` non-quantised single-use elementwise chains
  are fused into `FusedElementwise`; `F32` chains are deliberately not fused
  to preserve rounding (`f32_elementwise_is_not_fused_to_preserve_rounding`).
  Fusion is conservative and currently limited to this case.
- **Memory planning:** liveness/interference over owned tensor values, slot
  reuse for disjoint lifetimes (`plan_memory`), naive vs planned peak byte
  accounting stored on the function; `Free`/borrow rules are enforced by the
  verifier.
- **Structural cleanup:** BFS reachable-block compaction with phi/edge remap,
  effect reprocessing and a final verification pass; optimizer rounds are
  bounded and counted.

Measured behavior in Protocol 5.0 and the release CLI:

- `sum_loop` (module-level scalar loop): CSE eliminated 5, DCE 1, 2 optimizer
  rounds, 24 entry UIR instructions in both coverage output and benchmark
  metadata.
- `elem_chain` unfused: optimizer not applied, all counters 0; fused: 1 fused
  region, 5 elementwise ops fused, 2 rounds, memory peak 131,072 B = naive
  131,072 B, 0 slots reused. Both NYXO rows produce the same fingerprint
  (bit-identical to each other) `{numel: 16384, first: 0.84851802824903,
  sum: 15445.828879593264, abs_sum: 15445.828879593264}`; the manual NumPy
  reference is `sum=15445.828879593406` and passes the declared tolerance
  (`|diff| <= 2e-4*max(1,|a|,|b|)+1e-5`).
- **Disclosed regression:** fusion makes `elem_chain` **35.69% slower**
  (2.4134 ms unfused -> 3.27475 ms fused, time ratio 1.356903, Mann-Whitney
  p = 0.0). This is a measured regression, not a speedup claim; identifying
  why the fused UIR loop is slower (interpretation overhead per fused region
  versus specialized per-op kernel dispatch) is remaining work.
- AIG graphs: after AIG's own optimization, UIR added no extra fusion on the
  measured graphs (`uir_fused_regions_created=0`, `uir_elementwise_ops_fused=0`,
  1 round); F32 graphs stay unfused by design.

Tests: `scalar_opt_folds_cse_and_dce`,
`branch_simplification_prunes_unreachable_and_phi_edges`,
`tensor_fusion_matches_reference_and_folds_constants`,
`f32_elementwise_is_not_fused_to_preserve_rounding`,
`view_device_transfer_and_memory_plan`,
`memory_plan_reuses_slots_for_disjoint_lifetimes`,
`flatten_of_multi_dimensional_tensor_survives_optimizer`,
`concat_inference_sums_every_operand_shape`.

## 4. AOT coverage

**Path:** legacy IR or AIG -> verified/optimized UIR -> MASM x86-64
(`asm_x64.rs`, 1,344 lines) -> `ml64` COFF object -> GNU `ld` -> console
executable linked against MinGW-w64 CRT (`mainCRTStartup`, `-lmingw32
-lmsvcrt -lgcc -lkernel32 -lmingwex -luser32 -ladvapi32 -lshell32`). No C
compiler is needed.

**ABI and code generation:** private ABI `rcx = pointer to i64 argument
slots`, `rdx = pointer to return slot`, `eax = 0 ok / 1 trap`; stack-slot SSA;
parallel phi copies; every module function is emitted. The wrapper prints the
entry result for `Int`/`Bool` when present.

**Supported scalar subset (direct machine code):** `Int` (64-bit), `Bool`,
`Float32`, `Float64`, `None`, constant `Str`; constants, arithmetic,
comparisons (NaN-correct flags), casts, phi/loops/recursion/calls, `Print`
via CRT `printf`, `Abs`, `Min`, `Max`, `Sqrt` (`sqrtsd`/`sqrtss`),
`RangeCond`, `Assert`.

**Explicitly unsupported (no interpreter fallback inside AOT output):**
BigInt, dynamic values, tensors, containers, strings beyond constant `Print`,
closures, exceptions, general I/O, non-scalar parameters/returns, float
modulo. These return structured `Unsupported` errors. Float-to-Int conversion
uses `cvttsd2si`; for out-of-range values this differs from Rust's saturating
`as` cast and is disclosed. `emit_masm` reports coverage without invoking
`ml64`; `assemble_and_link` uses a unique scratch directory and cleans it up;
JIT DLL linking never imports `printf` (so print functions are JIT-ineligible).

**Truthful coverage probes on the rebuilt release CLI** (logs in
`E:/nyxo-target/scratch_m5/probes/`):

| Probe | Source/UIR coverage | AOT result | Fallback text |
|---|---|---|---|
| `nyxo coverage sum.nyx --json` (module-level loop, no user functions) | 80 B, 7 lines, 7/7 module lines lowered, source coverage 100.0%, function coverage 0.0% (0 user functions); legacy 1 fn/10 blocks/30 values -> UIR 1 fn/10 blocks/24 values/24 instructions; opt CSE 5, DCE 1 | `aot_supported=true`, `aot_instructions=24`, `aot_entry_prints_result=false` | `none: standalone MASM x86-64 AOT executable can be emitted` |
| `nyxo coverage bigint.nyx --json` (`fact(n)` + print) | 100 B, 7 lines, 1 user function (5 lines); 7/7 lines lowered, source coverage 100.0%, function coverage 100.0%; legacy 2 fns/11 blocks/28 values -> UIR 2 fns/11 blocks/28 values/27 instructions (entry 4, helper 23); opt constant folds 2, CSE 5, DCE 2, 4 rounds | `aot_supported=false`, `aot_instructions=0`; `aot_error`: `unsupported: value v2 of type bigint in fn '__fn_fact' is outside the native MASM scalar subset` | `AOT unsupported (...); UIR interpreter is the valid fallback (JIT for eligible scalar functions)` |
| `nyxo strategy sum.nyx --override aot --run` | entry 24 instructions, `assembly_bytes=4949` | exit 0, output `4950`, `2.5`, `3.5` | none; decision `standalone-executable` |
| `nyxo strategy retval.nyx --override aot --run --json` (no print, 12 scalar ops) | entry 13 instructions, `assembly_bytes=2919` | exit 0, `aot_exit_code=0` | none |
| `nyxo strategy bigint.nyx --override aot --run` | entry 4 + helper 23 instructions | exit 1; stderr `error[NYX0001]: AOT compilation failed: unsupported: value v2 of type bigint in fn '__fn_fact' is outside the native MASM scalar subset` | explicit failure, not silent fallback |

**Protocol 5.0 AOT row (NYXO-ONLY, 120 fresh subprocess launches):**
`m5.uir.scalar.sum_loop.aot` 5.8879 ms median, 169.84 ops/s, 9 AOT
instructions, stdout `20000100000`, `aot_entry_printed_result=true`, 9/9
checks passed. Compilation is excluded from the measured samples.

**What is still not covered by AOT:** tensors, BigInt, strings in general,
containers, objects/classes, exceptions, modules, standard-library calls,
filesystem, agents, training and inference. `nyxo.ai` and the four-line
workflow are not lowered to UIR or AOT. Parameterised source functions that
legacy range analysis widens to BigInt are explicitly rejected by AOT. The
legacy C AOT backend could not be run on this host because no C compiler
exists; UIR/MASM AOT is therefore the only working native AOT path here.

## 5. JIT coverage

**Path:** the same verified, optimized UIR is compiled for the
entry-reachable function graph to a MASM object (`ml64`), linked as an
export-only DLL (`ld -m i386pep --dll --entry 0 ... --export-all-symbols`),
loaded with `LoadLibraryA`/`GetProcAddress("uir_jit_entry")`, and called via
the wrapper ABI `int64_t uir_jit_entry(int64_t argc, const int64_t* argv,
int64_t* out)`.

**Tiering and guards:**

- Calls below `hot_threshold` (default 16) execute in the interpreter while
  profiling; JIT and Interpreter overrides force `hot_threshold=1`.
- Optional argument specialisation (`specialize_args`, `--specialize`)
  records argument bits and checks them before each native call; mismatch
  deoptimises to the interpreter, invalidates the entry, resets the counter
  and reprofiles.
- A bounded cache (default 16 entries) is keyed
  `{function}#{engine}#generic|specialized`; compile failures/evictions fall
  back to the interpreter and are counted; native traps are confirmed by the
  interpreter.
- Ineligible functions report a `jit_unsupported_reason`: print/builtin I/O,
  `Str`/containers/tensors/closures/external calls, non-scalar parameters/
  returns, BigInt. Print is ineligible because the in-process JIT DLL does
  not import CRT `printf`.

**Protocol 5.0 JIT rows (both WIN):**

| Row | T_NYXO | T_ref (CPython 3.14.7) | S | 95% CI S | p | Checks |
|---|---:|---:|---:|---|---:|---|
| `m5.uir.scalar.sum_loop.jit` | 1.03485 ms | 17.45125 ms | 16.863555 | [16.434255, 17.63368] | 0.0 | 11/11, `jit_compiled=true`, `jit_native_calls=33`, result `20000100000` |
| `m5.uir.scalar.float_loop.jit` | 1.65245 ms | 20.19005 ms | 12.218252 | [11.319223, 12.846983] | 0.0 | 11/11, `jit_compiled=true`, `jit_native_calls=33`, result `2423401520123.5557` |

**CLI probe:** `nyxo strategy retval.nyx --override jit --run --hot 1 --json`
(no print, 12 scalar ops, 1 control op) returns `actual_strategy="jit-tiered"`,
`decision="native"`, `decision_detail="key=__main__#0#generic
compiled_this_call=true"`, `steps=0`, exit 0. A program containing `print`
(`sum.nyx`) plans `interpreter` with reason `print/builtin I/O is not linked
into in-process JIT DLLs` and executes correctly in the interpreter with
`steps=203`, output `4950`, `2.5`, `3.5`.

**Tests:** `masm_emit_covers_scalar_loop_and_recursion`,
`masm_aot_executes_when_toolchain_present`,
`jit_tiers_loop_and_recursion_with_interpreted_fallback`,
`jit_value_guards_deopt_and_reprofile`,
`jit_rejects_io_functions_and_falls_back`,
`strategy_plan_is_observable_and_overrides_fall_back_honestly`,
`source_function_jits_natively_through_uir_bridge`,
`source_function_with_float_arguments_jits_natively_through_uir_bridge`,
plus CLI JIT/fallback tests. JIT coverage is the same scalar subset as AOT
minus print/CRT I/O; no tensor, BigInt or container JIT exists yet.

## 6. Runtime helper strategy

The design separates compile-time embedding from interpreter runtime helpers
instead of sending whole programs back to the interpreter:

- **AOT/JIT native code:** scalar arithmetic, comparisons, control flow,
  calls, recursion, phi moves, `Sqrt`, `Abs`/`Min`/`Max`, `RangeCond` and
  `Assert` are emitted directly as x86-64 instructions. The only external
  helper in AOT is CRT `printf` for `Print` and the integer/bool entry-result
  wrapper (plus CRT startup/import stubs). The JIT DLL imports no `printf`
  and rejects print functions. There is no helper-call table for dynamic
  values; unsupported operations are rejected with explicit reasons rather
  than silently falling back inside AOT output.
- **Interpreter/tensor runtime helpers:** the UIR interpreter executes
  BigInt with `num-bigint`, scalar builtins in Rust, and tensor operations by
  calling `nyx_tensor` CPU kernels (no separate tensor kernel implementation
  in UIR). Tensor values use `nyx_tensor` buffers and ownership rules are
  enforced by the verifier. UIR's tensor dispatch is serial around the
  kernel calls; `nyx_tensor` itself uses its CPU thread pool.
- **Strategy-level fallback:** `StrategyEngine` returns per-function plans
  (`Interpreter`, `JitTiered`, `TensorInterpreter`, `AotCompiled`) and
  records why a native tier was not used. Overrides: `Auto`, `Interpreter`,
  `Jit`, `Tensor`, `Gpu`, `Aot` (CLI `--override`, `--strategy`/`--backend`
  aliases, `NYXO_STRATEGY`). Invalid requests fall back with visible notes:
  `Tensor` on a scalar-only function uses auto; `Gpu` always notes that UIR
  execution is CPU-only and directs users to `nyx_aig` for OpenCL graph
  execution; `Aot` requires a zero-argument scalar entry.
- **Reporting:** `CoverageReport` exposes source bytes/lines/functions,
  lowered line counts and percentages, legacy/UIR counts, optimizer counters,
  `aot_supported`/`aot_error`, `aot_instructions`, `helper_uir_instructions`
  (4 entry vs 23 helper instructions in `bigint.nyx`), and fallback text.
  It does not currently classify every operation into direct/helper counts
  beyond instruction totals and AOT support; that granularity is a remaining
  gap against the full "direct ops vs helpers" report requested.

CLI evidence (`E:/nyxo-target/scratch_m5/probes/`):

| Command | Plan / decision | Output |
|---|---|---|
| `nyxo strategy sum.nyx --override auto --run --hot 1` | `interpreter`; scalar=18 control=3 side_effects=3; jit reason print/builtin I/O; run decision `fallback`, steps 203 | `4950`, `2.5`, `3.5` (exit 0) |
| `nyxo strategy retval.nyx --override jit --run --hot 1 --json` | `jit-tiered`, decision `native`, key `__main__#0#generic compiled_this_call=true` | `value="None"`, steps 0 (exit 0) |
| `nyxo strategy retval.nyx --override tensor --run --hot 1` | note `override tensor requested but function has no tensor ops; using auto strategy`; `jit-tiered`/`native` | exit 0 |
| `nyxo strategy sum.nyx --override gpu --run --hot 1` | notes `override gpu unavailable: no GPU-eligible ops; falling back to CPU strategy`, `GPU override fell back to CPU: UIR execution is CPU-only; use nyx_aig for OpenCL graph execution`; runs interpreter fallback | `4950`, `2.5`, `3.5` (exit 0) |
| `nyxo strategy sum.nyx --override aot --run` | `aot-compiled`, decision `standalone-executable`, 24 instructions, `assembly_bytes=4949` | `4950`, `2.5`, `3.5` (exit 0) |
| `nyxo strategy bigint.nyx --override aot --run` | explicit failure | exit 1, `error[NYX0001]` AOT unsupported message |

## 7. Scalar execution performance

Protocol 5.0 scalar/cross-domain rows (120 pooled samples per side, 4 ABBA
blocks x 30 reps; raw data in `benchmarks/ai/results/raw_m5/block*_{nyxo,python_m5}.json`):

| Row | Tier | T_NYXO | T_ref | S (ref/NYXO) | 95% CI S | MW p | Verdict |
|---|---|---:|---:|---:|---|---:|---|
| `m5.uir.scalar.sum_loop.interpreter` | runtime | 84.1705 ms | 17.30525 ms | 0.205598 | [0.200395, 0.209534] | 0.0 | NYXO LOSS (4.86x slower) |
| `m5.uir.scalar.sum_loop.jit` | native | 1.03485 ms | 17.45125 ms | 16.863555 | [16.434255, 17.63368] | 0.0 | NYXO WIN (16.86x) |
| `m5.uir.scalar.sum_loop.aot` | end-to-end | 5.8879 ms | none | NYXO-ONLY | - | - | NYXO-ONLY (169.84 ops/s, 9 instructions, stdout `20000100000`) |
| `m5.uir.bigint.factorial50.interpreter` | runtime | 0.03405 ms | 0.0074 ms | 0.217327 | [0.164012, 0.251701] | 0.0 | NYXO LOSS (4.60x slower) |
| `m5.uir.scalar.float_loop.jit` | native | 1.65245 ms | 20.19005 ms | 12.218252 | [11.319223, 12.846983] | 0.0 | NYXO WIN (12.22x) |

Interpretation:

- The UIR SSA interpreter is slow on scalar loops: 84.1705 ms for 200,000
  iterations vs 17.30525 ms for the CPython 3.14.7 loop, S = 0.205598.
  Runtime tier geomean is 0.287576 (n=5) including tensor rows.
- BigInt factorial(50) is correctly computed exactly
  (`30414093201713378043612608166064768844377641568960512000000000000`,
  `native_subset=false`, JIT/AOT ineligible) but is 0.03405 ms vs 0.0074 ms
  in CPython (S = 0.217327).
- The tiered JIT is a real win: 1.03485 ms vs 17.45125 ms (S = 16.863555)
  for integer sum and 1.65245 ms vs 20.19005 ms (S = 12.218252) for the F64
  loop, with 33 native calls and 11/11 correctness checks each. Native tier
  geomean is 14.354204 (n=2).
- The standalone AOT process (compile excluded, full process launch measured)
  is correct on all 120 launches (9/9 checks) at 5.8879 ms per launch; it is
  a separate end-to-end category and never counted against in-process rows.
- Cross-domain scalar/tensor `m5.uir.cross_domain.scalar_tensor_mix` is a
  runtime-tier WIN: 0.0066 ms vs 0.0076 ms, S = 1.151515, CI [1.119403,
  1.277311], p = 0.0, 11/11 checks (details in section 8).
- No scalar benchmark is hidden: both scalar matched losses are listed above
  and in the scorecard; the runtime geomean is not presented as a headline
  victory.

## 8. Tensor compilation

**Representation and lowering:** UIR represents tensors with dtype, shape,
strides/layout, device, ownership and quantisation, and tensor ops listed in
section 2. The AIG bridge lowers `TensorConst`, binary/unary/scalar,
`Clamp`, `FusedElementwise`, `MatMul`, `Reshape`, `Transpose`, `Permute`,
`Flatten`, `Broadcast`, `Concat`, `Reduce`, `Softmax`, `LogSoftmax`,
`LayerNorm`, `RmsNorm`, `Embedding`, validates inferred UIR shapes/dtypes
against the AIG node, optimizes and re-verifies. UIR execution uses
`nyx_tensor` CPU kernels; `CompiledGraph::run_uir` caches the optimized UIR
module, `NYXO_AIG_BACKEND=uir|unified` selects it from `run_graph`/
`CompiledGraph::run`, and `run_legacy` remains explicit. Protocol 5.0 uses
the explicit legacy and UIR paths side by side.

**Protocol 5.0 tensor rows (all 19 matched against manual NumPy 2.5.2
F32/F64 code):**

| Row | T_NYXO | T_ref | S | 95% CI S | MW p | Verdict |
|---|---:|---:|---:|---|---:|---|
| `m5.uir.cross_domain.scalar_tensor_mix` | 0.0066 ms | 0.0076 ms | 1.151515 | [1.119403, 1.277311] | 0.0 | WIN (11/11 checks) |
| `m5.uir.tensor.elem_chain.unfused` | 2.4134 ms | 0.55195 ms | 0.228702 | [0.214788, 0.236451] | 0.0 | LOSS (12/12) |
| `m5.uir.tensor.elem_chain.fused` | 3.27475 ms | 0.54735 ms | 0.167143 | [0.16533, 0.170501] | 0.0 | LOSS (12/12) |
| `m5.aig_legacy.matmul.256x256_f32` | 0.69725 ms | 0.43415 ms | 0.622660 | [0.58946, 0.660207] | 0.0 | LOSS (13/13) |
| `m5.aig_uir.matmul.256x256_f32` | 0.6552 ms | 0.4797 ms | 0.732143 | [0.679952, 0.769188] | 0.0 | LOSS (13/13) |
| `m5.aig_legacy.softmax.64x512_f32` | 0.4231 ms | 0.33805 ms | 0.798984 | [0.772641, 0.84707] | 0.000366 | LOSS (13/13) |
| `m5.aig_uir.softmax.64x512_f32` | 0.46865 ms | 0.3312 ms | 0.706711 | [0.674406, 0.816172] | 1.3e-05 | LOSS (13/13) |
| `m5.aig_legacy.layernorm.64x256_f32` | 0.1181 ms | 0.1359 ms | 1.150720 | [1.093821, 1.344649] | 0.0 | WIN (13/13) |
| `m5.aig_uir.layernorm.64x256_f32` | 0.1191 ms | 0.12705 ms | 1.066751 | [1.046512, 1.155188] | 0.0 | WIN (13/13) |
| `m5.aig_legacy.rmsnorm.64x256_f32` | 0.09755 ms | 0.0546 ms | 0.559713 | [0.551269, 0.590323] | 0.0 | LOSS (13/13) |
| `m5.aig_uir.rmsnorm.64x256_f32` | 0.10125 ms | 0.0548 ms | 0.541235 | [0.538006, 0.59858] | 0.0 | LOSS (13/13) |
| `m5.aig_legacy.mlp_relu.32x256x512_f32` | 1.2667 ms | 0.50285 ms | 0.396976 | [0.347139, 0.443077] | 0.0 | LOSS (13/13) |
| `m5.aig_uir.mlp_relu.32x256x512_f32` | 1.45695 ms | 0.52625 ms | 0.361200 | [0.335532, 0.433144] | 0.0 | LOSS (13/13) |
| `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 0.0801 ms | 0.01475 ms | 0.184145 | [0.169325, 0.19544] | 0.0 | LOSS (12/12) |
| `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 0.0828 ms | 0.0141 ms | 0.170290 | [0.168275, 0.184177] | 0.0 | LOSS (12/12) |
| `m5.aig_legacy.attention_single_head.64x64_f32` | 0.19495 ms | 0.14205 ms | 0.728648 | [0.663384, 0.756656] | 0.0 | LOSS (13/13) |
| `m5.aig_uir.attention_single_head.64x64_f32` | 0.21085 ms | 0.13955 ms | 0.661845 | [0.606385, 0.691959] | 0.0 | LOSS (13/13) |
| `m5.aig_legacy.fused_elementwise.64x256_f32` | 1.54095 ms | 0.1686 ms | 0.109413 | [0.098753, 0.111298] | 0.0 | LOSS (13/13) |
| `m5.aig_uir.fused_elementwise.64x256_f32` | 1.7128 ms | 0.16915 ms | 0.098756 | [0.095174, 0.101807] | 0.0 | LOSS (13/13) |

Notes:

- Cross-domain program: `Splat f64[4,4] -> TensorScalar Mul 2.0 -> Reduce
  Sum -> TensorToScalar -> Add Cast(n Int->f64)` = 55.0; planned and actual
  strategy both `tensor-interpreter`; optimizer did not need fusion; result is
  exact.
- `elem_chain` (64x256 F64: `tanh -> *0.5 -> +0.75 -> sigmoid -> *1.25 ->
  +0.1`): the two NYXO rows (unfused and fused) are bit-identical to each
  other and pass the declared fingerprint tolerance against the manual NumPy
  reference (NYXO `sum=15445.828879593264` vs reference `15445.828879593406`;
  first value identical; tolerance `2e-4*max(1,|a|,|b|)+1e-5`); fused is
  35.69% slower than unfused (section 3).
- All 16 AIG rows pass the declared tolerance fingerprint checks against the
  same manual NumPy F32 reference, and all 8 legacy/UIR pairs are bit-identical
  to each other. Only the 4 matmul and embedding rows (legacy and UIR) have
  fingerprints bit-identical to the NumPy reference; the other 12 rows
  (softmax, layernorm, rmsnorm, mlp_relu, attention_single_head,
  fused_elementwise, both paths) differ slightly within tolerance (for example
  softmax sum 64.00000249734148 vs reference 63.99999907426536).
  `m5.aig_uir.*` rows use the cached optimized UIR module. Integrated tier
  geomean S = 0.443531 (n=16; 2 WIN / 14 LOSS).
- UIR tensor interpreter executes on the CPU only; there is no UIR GPU
  tensor path and no fused UIR kernel JIT/AOT lowering.

## 9. CPU backend

- **`nyx_tensor` CPU kernel library (inherited, Mission 3):** 11 dtypes,
  views/broadcasting, matmul/bmm with packed-B cache, softmax/log-softmax,
  LayerNorm/RMSNorm/BatchNorm, embedding, conv2d/pool2d, aligned pooled
  storage, runtime CPUID dispatch to AVX1 kernels with scalar fallback, and a
  persistent work-sharing thread pool. On this i7-3770 only AVX1 is
  available (`avx2=false`, `fma=false`).
- **UIR CPU execution:** reference SSA interpreter (single-threaded for
  scalars/BigInt; tensor ops call `nyx_tensor` kernels serially), MASM AOT
  single-threaded x86-64 scalar code, and JIT-compiled x86-64 scalar DLLs
  in-process. No UIR vectorised kernel code; SIMD speed comes from
  `nyx_tensor` kernels.
- **Thread policy in Protocol 5.0:** NYXO runs with `NYXO_NUM_THREADS`
  cleared (auto = 8 logical CPUs for `nyx_tensor` CPU ops); scalar, JIT, AOT,
  BigInt and UIR interpreter dispatch are single-threaded; Python reference
  runs with `OPENBLAS_NUM_THREADS=8` and `OMP_NUM_THREADS=8` for NumPy SGEMM;
  CPython scalar loops are single-threaded.
- **Measured CPU summary:** runtime geomean 0.287576 (n=5), native 14.354204
  (n=2), end-to-end 0.604893 (n=1), integrated 0.443531 (n=16); domain
  geomeans G 0.878941 (n=7), B 0.604893 (n=1), A 0.443531 (n=16). No
  cross-tier pooled score.
- **CPU truthfulness:** the UIR interpreter loses to CPython on scalar sum
  and BigInt loops; fused elementwise and 7/8 AIG->UIR pairs are slower;
  AVX2/FMA are not exercised on this host.

## 10. GPU backend

Protocol 5.0 contains **zero GPU rows**. No GPU performance claim is made for
Mission 5.

- **UIR is CPU-only.** Tensor ops in UIR run through `nyx_tensor`'s CPU
  kernels; `UDevice::Cuda`/`OpenCl` exist in tensor metadata and are verified
  for consistency, but there is no GPU kernel lowering/execution for UIR.
  `nyxo strategy --override gpu --run` records `override gpu unavailable: no
  GPU-eligible ops; falling back to CPU strategy` and
  `GPU override fell back to CPU: UIR execution is CPU-only; use nyx_aig for
  OpenCL graph execution`, then runs the valid CPU interpreter fallback.
- **CUDA is not compiled.** `nyxo ai doctor --json` on this host reports
  `cuda.available=false`, `driver_loaded=true`, `driver_version=9010`,
  `devices=[GeForce GT 730 (4096 MiB, compute capability 2.1)]`, reason:
  `CUDA backend is not compiled into this build (no CUDA kernels); CUDA
  driver 9.1 reports 1 device(s): GeForce GT 730 (4096 MiB, compute
  capability 2.1). Use the OpenCL GPU backend (nyx_tensor::gpu) or CPU.`
  There is no CUDA toolkit/nvcc, and compute capability 2.1 would not support
  modern kernels anyway.
- **OpenCL 1.1 inference-only path (inherited):** `nyx_tensor::gpu`
  (`GpuTensor`, separate API) and `nyx_aig::gpu` (`GpuCompiledGraph`,
  `run_graph_gpu`, `check_gpu_supported`, exposed via `nyxo.graph`) execute
  an f32 static-shape graph subset on GPU with compile-time rejection of
  unsupported ops, no CPU fallback, and a `verify_execution()` device
  self-test. Doctor reports one usable OpenCL GPU: GeForce GT 730, OpenCL C
  1.1, 2 compute units, 1400 MHz, 4 GiB global, 49,152 B local; the Intel
  Core i7-3770 OpenCL CPU device is excluded. OpenCL is not wired into UIR,
  `nyx_autograd`, `nyx_nn` training, or `nyxo.ai` device selection; doctor
  reports `opencl:0 usable_for_training=false` and `training_device="cpu"`.
- **Historical GPU rows:** Protocol 3.0's 12 OpenCL GPU rows are NYXO-ONLY
  (no CUDA, no matched GPU frameworks) and remain untouched and historical;
  Protocol 4.0 and 5.0 have no GPU rows. Historical Protocol 3.0 domain
  geomeans are preserved in its own artifacts and not re-measured here.

## 11. AI graph optimization

- **Inherited `nyx_aig` passes (unchanged algorithms):** shape/dtype
  inference and validation, constant folding, algebraic simplification, CSE,
  elementwise fusion, dead-code elimination, static specialisation, kernel
  selection/cache, and liveness-based memory planning with buffer slot reuse.
  `CompiledGraph` executes with `last_stats` and kernel cache preserved.
- **New shared UIR pass on AIG graphs:** `compile_graph_to_uir` lowers every
  live node, runs the UIR verifier/optimizer/verifier and caches the module;
  `CompiledGraph::run_uir` executes it with `nyx_tensor` kernels. On the
  measured rows UIR added no fusion because the AIG graphs are F32 (UIR
  fusion is restricted to F64) and AIG had already fused its own groups
  (`uir_optimizer_rounds=1` each; `uir_fused_regions_created=0`,
  `uir_elementwise_ops_fused=0`). Example metadata: `mlp_relu` legacy graph
  9 nodes / 1 fused group -> UIR 10 values; `fused_elementwise` 3 nodes / 1
  fused group -> UIR 3 values; `layernorm` 4 nodes / 0 groups -> 4 values.
- **Graph optimization outcomes (Protocol 5.0):** 16 integrated rows; only
  LayerNorm wins (legacy 1.150720, UIR 1.066751); the other 7 workloads lose
  on both paths (table in section 8). Integrated geomean S = 0.443531.
- **Supplementary internal pairs (never WIN/LOSS):**

| Pair (legacy -> UIR) | Legacy ms | UIR ms | Time delta | MW p | Fingerprints |
|---|---:|---:|---:|---:|---|
| matmul.256x256_f32 | 0.69725 | 0.6552 | -6.031% (faster, not significant) | 0.092041 | bit-identical |
| softmax.64x512_f32 | 0.4231 | 0.46865 | +10.766% slower | 0.000554 | bit-identical |
| layernorm.64x256_f32 | 0.1181 | 0.1191 | +0.847% slower | 0.007954 | bit-identical |
| rmsnorm.64x256_f32 | 0.09755 | 0.10125 | +3.793% slower | 0.003499 | bit-identical |
| mlp_relu.32x256x512_f32 | 1.2667 | 1.45695 | +15.019% slower | 1e-06 | bit-identical |
| embedding.1024x64_idx32x8_f32 | 0.0801 | 0.0828 | +3.371% slower | 0.155112 | bit-identical |
| attention_single_head.64x64_f32 | 0.19495 | 0.21085 | +8.156% slower | 0.0042 | bit-identical |
| fused_elementwise.64x256_f32 | 1.54095 | 1.7128 | +11.152% slower | 0.000134 | bit-identical |

  Seven of eight AIG workloads are slower through UIR's interpreter path;
  the matmul improvement is not statistically significant. All nine
  NYXO-internal pairs (these eight plus `elem_chain` +35.69%) have
  bit-identical output fingerprints. No graph-optimization speedup is claimed
  for UIR beyond preserving correctness and enabling future shared passes.

## 12. Model creation API

Mission 5 did not change the high-level model API; the inherited Mission 4
`nyxo.ai` package remains the model creation interface (details and line
references in `docs/ai/NYXO_MISSION_4_FINAL_REPORT.md` sections 1-2):

- **Namespace:** `nyxo.ai` exports 64 direct names and 17 submodules
  (`tensor`, `autograd`, `nn`, `optim`, `losses`, `data`, `models`,
  `inference`, `agents`, `vector`, `train`, `device`, `graph`, `formats`,
  `vision`, `audio`, `video`), reachable as `nyxo.ai.<sub>` and
  `nyxo.<sub>`. Names include layer shortcuts (`Sequential`, `Dense`/
  `Linear`, `Embedding`, `LayerNorm`, `BatchNorm1d`, `RMSNorm`, activations,
  `Dropout`, `Conv2D`, `MaxPool2D`, `AvgPool2D`, `RNN`, `LSTM`,
  `MultiHeadAttention`/`MHA`, `GQA`, `TransformerBlock`, `Model`,
  `Parameter`), inference/model objects (`ModelConfig`, `CausalLM`,
  `KvCache`, `Tokenizer`, `GenerationConfig`, `TrainConfig`, `Trainer`,
  `QuantConfig`, `QuantizedCausalLM`, `InferenceEngine`, `InferKvCache`),
  optimizer/loss specs (`SGD`, `Adam`, `AdamW`; `CrossEntropy`,
  `SoftmaxCrossEntropy`, `NLL`, `MSE`, `MAE`, `BCEWithLogits`,
  `BinaryCrossEntropy`, `Huber`), and `Dataset`, `load_model`, `save_model`.
- **Model API surface:** `Sequential` composes layers; `compile(optimizer,
  loss, metrics, schedule)` stores training config; `fit(data, epochs,
  batch_size, ...)`, `evaluate`, `predict`, `save(path)`; `ai.load_model`;
  `ai.Dataset.from_csv/from_json/from_images/...`; native payloads back every
  object.
- **Execution honesty:** the `nyxo.ai` layers and four-line workflow run on
  the interpreter/bytecode-VM tier (tier 3), **not** native AOT and **not**
  UIR (`lowered_to_uir=false` is recorded for the Protocol 5.0 training
  row). `model.compile` is a runtime configuration step, not machine-code
  generation. There is no `from_pretrained` downloader; loading is local
  files only.
- **M5 UIR alternative:** low-level tensor graph construction via `nyx_aig`
  (`nyxo.graph`) lowers to UIR and executes on CPU; it does not provide a
  high-level model/trainer API. `nyxo.ai` remains the model creation API and
  was not rewritten in Mission 5.

## 13. Four-line training verification

The inherited four-line workflow (four lines after the import, five physical
lines including `import nyxo.ai as ai`):

```python
import nyxo.ai as ai

model = ai.Sequential([ai.Dense(784, 256), ai.GELU(), ai.Dense(10)])
model.compile(optimizer=ai.AdamW(lr=0.001), loss=ai.CrossEntropy())
data = ai.Dataset.from_csv("train.csv", target="label")
model.fit(data, epochs=10, batch_size=64)
```

**Inherited Mission 4 recorded verification** (artifacts
`examples/ai/mission4/results/EXAMPLES_M4_RESULTS.md` and
`examples_m4_results.json`; six executable examples A-F in
`examples/ai/mission4/`, 1,211 lines):

| Example | What is verified | Recorded result |
|---|---|---|
| A classification | CSV -> four-line fit -> save -> reload -> predict | loss 0.9285 -> 0.0803 |
| B regression | Regression model and MSE training | MSE 3.9089 -> 0.00069 |
| C image classification | PNG images -> Dataset.from_images -> CNN training | loss 0.6133 -> 0.0, train/val accuracy 1.0 |
| D transformer LM | Character transformer forward/generate + checkpoint | loss 1.5173 -> 0.0 |
| E LoRA fine-tune | Adapter attach/train/merge/save | adapter loss 7.8782 -> 0.0002 (unmerged save raises `NotImplementedError`) |
| F inference | Load checkpoint in top-level `infer`, batch-vs-single | max diff 0.0; `nyxo ai infer` `0.8,0.9` -> `1`, `-0.9,-0.8` -> `0`, 0.013 s each |

**Mission 5 evidence:** the full workspace test run during Mission 5 executes
`crates/nyx_runtime/tests/mission4_examples.rs` (2 tests, which run all six
examples A-F through the real interpreter and check their result lines) and
`crates/nyx_runtime/tests/nyxo_api.rs` (16 tests covering the four-line
workflow, dataset methods, checkpoints/resume, early stopping, BatchNorm1d,
label smoothing, attention/GQA/block, custom Model, token transformer, image
folder classifier); all passed in the 505-test run (section 25). No Mission 5
change altered `nyxo.ai`; the `12` byte-exact AI `.nyx` cases also pass. The
four-line workflow is still not lowered to UIR or AOT, and Protocol 5.0's new
training row measures the lower-level `nyx_nn`/`nyx_autograd` step, not the
four-line wrapper. No separate Mission 5 timing claim is made for the
four-line workflow.

## 14. Training results

**Protocol 5.0 training row:** `m5.train.linear_mse_step.b32x64_f32`
(end-to-end tier, domain B), using `nyx_nn::layers::Linear` +
`nyx_nn::losses::mse_loss` + `nyx_autograd` + `Sgd`, against a manual NumPy
Linear+MSE+SGD step:

- 4,160 parameters; deterministic initialization/inputs/targets (seeds
  701-704 per block); 3 warm-up + 30 measured sequential steps per process.
- T_NYXO = 0.1349 ms vs T_ref = 0.0816 ms, S = 0.604893, 95% CI [0.561008,
  0.690983], p = 0.0, **NYXO LOSS** (about 1.65x slower); 13/13 checks.
- Loss decreases from `0.4343302547931671` to `0.3816714882850647` on both
  NYXO and Python (values identical as reported; check tolerance 1e-4),
  `loss_decreased=true`, `parameters=4160`; `lowered_to_uir=false`.
- The training path runs on the CPU through native Rust autograd/nn; it is
  not compiled through UIR, and no GPU training exists.

**Preserved Mission 4 (Protocol 4.0) training-related rows** (unchanged,
historical; full details in `benchmarks/ai/results/comparison_m4.md`):
label-smoothed CE forward WIN S = 1.0127, GQA forward WIN 1.2038, block
forward WIN 2.4144; BatchNorm1d forward_train LOSS 0.5347, BatchNorm1d
train_step LOSS 0.2879, CE backward LOSS 0.4776; MHA forward TIE 0.9954,
block train step TIE 1.0180, LoRA Linear forward TIE 0.8998. Protocol 4.0
overall: 3 WIN / 4 LOSS / 3 TIE / 1 NYXO-ONLY / 0 INVALID, 125/125 row
checks, 7/7 global, 7/7 audit, `audit_ok=true`.

**Training conclusions:** real parameter updates, loss decrease, checkpoint
save/reload (inherited M4), and exact agreement with manual NumPy are
verified; throughput is currently slower than the NumPy reference on the
measured row (0.604893x), and training is not yet lowered into the unified
UIR compiler.

## 15. LLM inference

Mission 5 did not modify or re-measure the LLM inference stack; the inherited
Mission 3/4 state and historical Protocol 3.0 evidence remain authoritative
(see `docs/ai/NYXO_MISSION_4_FINAL_REPORT.md` section 10):

- **Available:** `nyx_nn` transformer inference (`CausalLM`, `ModelConfig`,
  `KvCache`, `forward_cached`, `generate`, greedy utilities,
  `GenerationConfig`), `nyxo.ai.inference`/`nyx_ai` bindings
  (`generate_greedy`, `CausalLM`, `KvCache`, `InferKvCache`,
  `InferenceEngine`, `QuantConfig`, `QuantizedCausalLM`), weight-only
  INT8/INT4 quantization (per-tensor/per-channel/group, linear layers only)
  with a packed-panel quantized matmul fast path, CPU online-softmax
  `fused_attention` (explicitly not FlashAttention), tokenizer/byte-level/
  BPE, `model.save`/`ai.load_model` checkpoints, and `nyxo ai infer <file>`.
- **Historical Protocol 3.0 measurements (untouched):** the official Protocol
  3.0 campaign (75 rows = 63 matched + 12 GPU NYXO-ONLY; overall 59 WIN / 1
  LOSS / 3 TIE / 12 NYXO-ONLY) has Domain C all-NYXO-WIN (geomean S = 5.421)
  across 16 matched rows: 13 `model.*`/`model.engine.*` rows against ONNX
  Runtime 1.30.0 CPUExecutionProvider on a hand-encoded ONNX graph from the
  same checkpoint — module `CausalLM` rows win 10/10 (S = 2.206..11.461) and
  plain-tensor engine rows win 3/3 (forward S = 2.545, decode-step ctx32
  S = 7.710, greedy generate S = 10.407); the 2 quantized-model forwards
  (INT8 per-channel S = 6.368, INT4 group-32 S = 4.018) and SSE decode
  (S = 3.412) are matched rows against manual NumPy/stdlib references. The
  superseded pre-optimization Protocol 2.5 baseline had module rows losing
  10/10 (S = 0.240..0.500) and engine forward S = 0.855. Protocol 4.0 and 5.0
  add no LLM inference rows.
- **Limits:** no live hosted LLM API key; no llama.cpp, Transformers,
  PyTorch or production HF/GGUF checkpoint loaded offline; no
  `from_pretrained`; quantization is inference-only and weight-only; no
  serving daemon or long-context claim. `nyxo.ai` inference is
  interpreter/VM-only and not UIR/AOT-compiled.

## 16. Model interoperability

Inherited Mission 4 format stack (unchanged in Mission 5; details in
`docs/ai/NYXO_MISSION_4_FINAL_REPORT.md` section 12 and
`docs/ai/INTEROP.md`):

| Format / bridge | Status |
|---|---|
| `nyxo.model.v1` training checkpoints | Real read/write: magic `NYXOMOD1`, JSON header, Safetensors weight/optimizer payload, SHA-256 integrity fields, architecture and compile config; `model.save`/`ai.load_model`; weights-only rejected; custom `ai.Model` save/load unsupported; checkpoints restore when parameter counts match |
| Safetensors | Validated reader/writer/exchange used by checkpoints |
| GGUF | Validated reader/serializer and Q8_0 block quantize/dequantize subset |
| ONNX | MLP-subset parser/executor, not a general ONNX runtime |
| Tokenizer JSON | Tokenizer save/load and BPE tokenizer |
| Hugging Face Llama subset | Config/state-dict/checkpoint mapping for a Llama subset; no production checkpoint loaded offline |
| External frameworks (PyTorch/TF/JAX/PEFT) | No conversion/inference bridge exercised; frameworks absent offline |

`nyxo ai doctor --json` reports formats
`{"nyxo_checkpoint":"nyxo.model.v1","safetensors":true,"gguf":true,
"onnx":true,"tokenizer_json":true}`. Protocol 5.0 rows exchange plain numeric
arrays/fingerprints with manual Python; no model format is used to inflate
claims. Mission 5's UIR is an in-memory IR with no serialized file format;
it did not add or change model interoperability.

## 17. Multimodal capabilities

Inherited Mission 4 `nyx_media` + runtime bindings (`nyxo.ai.vision`,
`nyxo.ai.audio`, `nyxo.ai.video`; see M4 report section 11); Mission 5 made
no changes to these crates or bindings:

- **Vision:** PNG/BMP/PPM/PGM decode/encode, nearest/bilinear resize,
  grayscale, center crop, conversion to `[C,H,W]`/batched float tensors,
  `patchify`, `vit_patch_embedding`, `images_to_tensor`/`images_from_tensor`;
  `MAX_IMAGE_PIXELS=100,000,000`. JPEG/WebP/GIF unsupported. Example C trains
  a 402-parameter CNN on 16 PNG images to loss 0.0 and accuracy 1.0.
- **Audio:** WAV PCM/float/extensible decode and PCM16 encode, linear
  resampling (`MAX_RESAMPLE_FRAMES=100,000,000`), mono conversion, radix-2
  FFT/STFT, Hann window, mel filterbank, log-mel, MFCC, summary embedding;
  WAV only (no MP3/FLAC). `audio.transcribe` and `audio.speak` are
  registered but raise `NotImplementedError` (no pretrained ASR/TTS model
  ships).
- **Video:** uncompressed 24-bit AVI (BI_RGB) encode/decode, temporal
  sampling, tensor conversion, `patch_embedding`/`embed`, `av_delta`;
  `MAX_VIDEO_FRAMES=200,000`; explicit `MediaError` otherwise. `embed` is
  temporal sampling plus patch embedding, not a learned joint audio-video
  model; only uncompressed AVI is supported.
- **Benchmarks:** Protocol 4.0's only multimodal row was
  `m4.video.avi_encode.4x320x240_rgb24`, NYXO-ONLY: 1.2667 ms median,
  727.818742 MB/s of AVI output, 921,928 bytes, 8/8 checks with decode
  round-trip. Protocol 5.0 has **zero** multimodal rows. OpenCV (`cv2` 5.0.0)
  and ffmpeg 9.0.1 are installed on the host but were not used by any
  Protocol 5.0 row, and PyAV is absent; no codec, OCR or video comparison is
  claimed (see section 23 for the correction to earlier "absent" wording).
- **M5 test status:** the workspace tests `nyxo_media.rs` (4),
  `nyx_media/tests/video_test.rs` (4), `mission4_examples` (2) and the 12 AI
  `.nyx` cases pass in the final 505-test run.

## 18. AI agents

Inherited Mission 3/4 `nyx_agents` crate and `nyx_runtime/src/ai/agents.rs`
bridge (3,001 lines), exposed as `nyxo.ai.agents`/`nyxo.agents`; unchanged
in Mission 5 (only rustfmt formatting in the style commit):

- **Provider/transport:** message, role and tool-call types; mock/echo and
  OpenAI-compatible providers; HTTP transport abstraction (WinHTTP HTTPS with
  system certificate validation on Windows; non-Windows plain HTTP unless TLS
  is injected), retry/rate-limit handling, SSE streaming.
- **Tools/security:** tool registry with calculator, JSON query, file
  read/write/list tools, typed arguments, permissions/approval policies,
  sandbox policies including `allow_network`, atomic budgets, retries,
  bounded parallel batches; P13 security hardening (header/URL/framing
  validation, secret redaction, symlink-safe bundle verification).
- **Orchestration/memory:** agent loops with iteration/token/tool budgets,
  event streams and checkpoints; `Workflow`/`WorkflowRunner` with templates,
  conditions and checkpointing; `MemoryStore`, `HashingEmbedder`,
  `VectorIndex`, `Retriever`, `Document`, `DocumentStream`, chunking helpers.
- **Evidence/limits:** Protocol 3.0 agent/RAG/ANN rows (historical, untouched)
  and mock/local HTTP tests exist; no hosted LLM API key, LangChain,
  LangGraph or live provider test on this host. Protocol 4.0 and 5.0 add no
  agent rows. Agents are not simulated with a fake provider for evaluation,
  and Mission 5's UIR/AOT/JIT path does not compile agent code.

## 19. Vector search

Inherited Mission 3/4 vector/RAG implementation in `nyx_agents`
(`vector`, `ann`, `retriever`, `memory`, `chunk`, `embed`, `data` modules;
unchanged in Mission 5):

- **Capabilities:** deterministic `HashingEmbedder`; exact vector search
  with metadata filters, JSON persistence and an exact top-k fast path; a
  from-scratch HNSW `AnnIndex` with persistence and incremental updates;
  `Retriever`, `Document`, `DocumentStream`, chunking/preprocessing helpers.
- **Language surface:** `nyxo.vector` exposes `HashingEmbedder`,
  `VectorIndex`, `Retriever`, `MemoryStore`, `Document`, `DocumentStream`,
  `documents_from_json`, `chunk_text`, `chunk_documents`, `tokenize_words`,
  `batch_documents`, JSON/JSONL/CSV loading and text preprocessing. Not all
  Rust-only `AnnIndex` methods are bound in `nyxo.vector`.
- **Benchmarks (historical):** Protocol 3.0 measured vector/RAG rows; the
  known non-wins include `agent.ann.incremental_update_2048x128` (S = 0.0187,
  HNSW mutation loses to an O(1) flat-update reference) and a filtered-vector
  statistical tie (S = 0.971). Protocol 4.0 and 5.0 add no vector rows.
- **Limits:** FAISS, hnswlib, PyArrow and other external vector/data
  libraries are absent offline; no external vector-database comparison is
  claimed. Mission 5 did not add a vector search compiler path or benchmark.

## 20. Developer experience

**New Mission 5 CLI commands** (rebuilt release CLI probes recorded in
`E:/nyxo-target/scratch_m5/probes/`):

- `nyxo coverage <file> [--json]` reports source coverage, legacy->UIR
  lowering counts, optimizer counters, AOT support/errors/instruction count
  and fallback text.
- `nyxo strategy <file> [--override auto|interpreter|jit|tensor|gpu|aot]
  [--run] [--json] [--specialize] [--hot N] [--no-native] [-o PATH]`
  (aliases `--strategy`/`--backend` and `--override=`/`--strategy=`/
  `--backend=`/`--hot=`; `NYXO_STRATEGY` environment fallback) prints the
  per-function plan, optionally runs it, and can emit JSON. Invalid arguments
  produce `error[NYX0001]` with `EXIT_USAGE`; runtime execution failures
  return `EXIT_DIAGNOSTICS`.
- Release probes: `nyxo --version` -> `nyxo 0.1.0 (tiered: interpreter,
  bytecode VM, specialization, native JIT)` exit 0; coverage/strategy probes
  in section 4/6; `strategy --override auto --run --hot 1` on `sum.nyx`
  captures stdout `4950`, `2.5`, `3.5` with `steps=203`; AOT override runs a
  standalone executable; BigInt AOT override fails with a precise error.
- `nyxo ai doctor --json` (exit 0): `status="ok"`, `default_tier=3`,
  `cpu.simd_backend="avx1-runtime"`, `jit.code_cache_limit=8,388,608`,
  OpenCL GT 730 discovered, CUDA unavailable (`driver_loaded=true`,
  `driver_version=9010`), `native_aot={"available":false,"compiler":null}`,
  `ai.four_line_workflow=true`, `ai.training_device="cpu"`, 17 modules,
  formats and media as listed, and the explicit limitations list.

**Inherited tooling:** `nyxo ai check/train/infer/doctor`, project/deploy/
verify commands, and the VS Code extension; the M4 headless smoke check
(`extension smoke: OK`, commands=16, 5 `nyxo.ai*` commands, snippets incl.
`nyxai4`) remains the latest editor evidence. No live VS Code GUI session
was run. **No developer-productivity benchmark** (time-to-first-model, LOC,
etc.) was added in Protocol 5.0; productivity claims are not measured and
are not made. Documentation was updated across README, docs/ai and ADR-0027.

## 21. Benchmark methodology

Protocol 5.0 is frozen and documented in
`benchmarks/ai/AI_BENCHMARK_PROTOCOL_5.md` and
`benchmarks/ai/benchmark_protocol_m5.json` (134,019 B, SHA-256
`9b7fa42722656cf57326f130d8134bdc2d820a79897d96bcb68f6036427db18e`).

- **Rows and attribution:** 25 rows = 24 matched + 1 NYXO-ONLY standalone AOT
  row. Tiers: runtime 5, native 2, end-to-end 2 (1 matched + 1 NYXO-ONLY),
  integrated 16. Domains: G unified compiler/runtime 8 (7 matched + 1
  NYXO-ONLY), B ML training 1, A numerical computing 16. No cross-tier pooled
  score. NYXO rows link workspace Rust/MASM code with no external BLAS/CUDA;
  references are executable **manual CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS
  0.3.34** code, not a DL framework. The 9 NYXO-internal pairs (`elem_chain`
  unfused/fused + 8 AIG legacy/UIR) are supplementary timing deltas only.
- **Campaign:** 4 ABBA blocks (`nyxo -> python_m5`, `python_m5 -> nyxo`,
  `nyxo -> python_m5`, `python_m5 -> nyxo`) in fresh processes; 3 warm-up +
  30 measured reps per row per block = 120 pooled samples/side; AOT launches a
  fresh standalone executable for each measured rep (120 subprocess launches).
  Campaign start `2026-12-29T15:59:38.740008+00:00`, finish
  `2026-12-29T16:00:10.499230+00:00`; 8/8 steps exit 0; `campaign_run.json`
  `ok=true`. Harness SHA-256
  `6d0e2c93e515e1acb9556f21f9f966e791a41409c2e7734fe4ff96246588f593`
  (4,450,553 B). Frozen source hashes recorded and re-verified:
  protocol `9b7fa427...`, `harness/src/m5.rs`
  `f54a6d025e3f17f0c7ad69f8273145fe9ea034d9371e671bf7bb6354eb0e6d52`,
  `harness/src/main.rs` `6ffce79fe1bbc66ec2719132e8316a4297eb061e6f3d042388a2d922a0e7b5e0`,
  `harness/src/common.rs` `f05c5da70ea6dafe708a560e4bde1b9c3fd2fedbf7a65addfdb9a2cd08eb52ca`,
  `python_baseline_m5.py` `e2165eab6666dbce92dfd5019ed3c02bf426decac571a5209d5b53e69c84c644`,
  `run_campaign_m5.py` `bba6006e8c03f6c4bd5b7443ed8dba0163b0038beca5de28affdddfc9e76b7dd`.
- **Timing and env:** monotonic wall clock (`Instant`/`perf_counter`);
  in-process workload regions except the AOT subprocess row; JIT compilation
  occurs during warm-up and is excluded from measured reps. NYXO children
  have `PYTHONUTF8=1` and `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`,
  `NYXO_NUM_THREADS`, `RUSTFLAGS`, `RAYON_NUM_THREADS` removed; Python
  children have `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`.
- **Statistics:** pooled median; `S = median(T_ref)/median(T_NYXO)`; seeded
  percentile bootstrap 95% CI for S (2,000 resamples, seed = first 64 bits of
  SHA-256(row id) as u64, linear interpolation); two-sided tie- and
  continuity-corrected normal-approximation Mann-Whitney U at alpha = 0.01
  (Welch t diagnostic). WIN requires S > 1, CI low > 1 and p < 0.01; LOSS
  requires S < 1, CI high < 1 and p < 0.01; otherwise STATISTICAL TIE (ties
  never wins). `0.95 <= S <= 1.05` flags a close comparison (120 pooled
  samples/side satisfies >=101). No outlier trimming.
- **Correctness gate and audit:** every row's correctness checks must pass or
  the row is INVALID. The independent comparator/auditor
  `compare_results_m5.py` re-parses all 8 raw block files, recomputes
  statistics and classifications, validates JIT/AOT metadata, optimizer/
  fusion counters, training loss decrease/parameters, pair parity, source
  and harness hashes and historical protocol hashes. Official audit:
  25/25 rows valid, 307 checks, 0 failed, 9/9 global checks, 9/9 audit checks,
  `audit_ok=true`.
- **Artifacts and hashes:** `benchmark_protocol_m5.json` 134,019 B
  `9b7fa427...`; `MISSION_5_SCORECARD.md` 15,641 B
  `ada9a0ca03fbca716423324932127bc1847620395b7dc1386fd922cec277dd68`;
  `results/comparison_m5.json` 205,734 B
  `ffe43df41d1e3a0332fcb198516eb00680a5b76f44001c3dc3c3fedf319b3bbb`;
  `results/comparison_m5.md` 14,785 B
  `ecee12d6f3bb1cc27e6a90dcd44d0b61dbfed96fca7e9b5acc1baf6ec9c1d8e3`;
  `results/methodology_audit_m5.json` 17,286 B
  `691cacd44802552e6d6705410e2e9ef1ed50ac672f6546657c1e3386f80ee0b8`;
  `mission5_manifest.json` 463,837 B
  `665e455cdd499687951a3f9cde131c1f1fa8147d5a1a521c484025abed333701`;
  `results/raw_m5/campaign_run.json` 10,273 B
  `e8a274199f8cf03f915b2c60e096b63e6d2a46eec0362bd6b0c69f5921dd87ed`;
  `AI_BENCHMARK_PROTOCOL_5.md` 38,610 B
  `9707bde294e22380119e1c01a009ec928950689b55bd258e0f2078b302a3bcca`;
  `compare_results_m5.py` 91,506 B
  `46b7d78ba34a5158bbb027bd3a9c436c362db2ca91219789c2d52c04da8f5896`;
  `run_campaign_m5.py` 7,943 B
  `bba6006e8c03f6c4bd5b7443ed8dba0163b0038beca5de28affdddfc9e76b7dd`;
  `python_baseline_m5.py` 15,292 B
  `e2165eab6666dbce92dfd5019ed3c02bf426decac571a5209d5b53e69c84c644`;
  `harness/src/m5.rs` 49,069 B
  `f54a6d025e3f17f0c7ad69f8273145fe9ea034d9371e671bf7bb6354eb0e6d52`.
- **Historical immutability:** Protocol 2.5/3.0/4.0 protocol hashes and
  Protocol 4.0 artifacts are re-verified by the comparator's
  `historical_protocols_immutable` and
  `historical_protocol_4_0_artifacts_present` checks. Protocol 5.0 writes
  only new `*_m5` files and `results/raw_m5/`.
- **Reproduction:** `cargo build --release --offline -p nyx_ai_bench`, then
  `python benchmarks/ai/run_campaign_m5.py --pause-between-blocks 2
  --pause-between-steps 0.3`, then `python benchmarks/ai/compare_results_m5.py`
  (PowerShell, repo root, `$env:PYTHONUTF8='1'`).

## 22. C++ and Rust comparisons

- **C++:** no C or C++ compiler is installed on this host (`nyxo ai doctor`
  reports `native_aot.available=false`, `compiler=null`; the Mission 4/5
  manifests have no compiler). Protocol 5.0 contains **no C++ rows and no
  C++ comparison**; no C++ performance claim is made. The UIR AOT backend
  uses MASM `ml64` + GNU `ld`, not a C/C++ compiler. Historical language
  benchmark reports are not Mission 5 measurements and were not rerun.
- **Rust:** NYXO itself is implemented in Rust; the official harness is the
  Rust crate `nyx_ai_bench`, built with `rustc 1.101.0 (4fe83d837,
  2026-12-22)`/LLVM 23.1.8, target `x86_64-pc-windows-gnu`, release profile
  `opt-level=3`, `lto="thin"`, `codegen-units=1`, `RUSTFLAGS` unset, runtime
  AVX1 CPUID dispatch, no external BLAS/CUDA. The native Rust side of
  Protocol 5.0 is the 25 NYXO rows (UIR interpreter/JIT/AOT, UIR tensor,
  `nyx_nn`/`nyx_autograd` training, `nyx_aig` legacy/UIR). No separate Rust
  deep-learning framework (for example Candle, tch-rs or burn) is installed
  or measured; there is **no apples-to-apples Rust-framework comparison**.
  The pre-existing untracked `benchmarks/rust/` files are not part of the
  Protocol 5.0 source set or results.

## 23. AI framework comparisons

PyTorch, TensorFlow, JAX, PEFT, Hugging Face Transformers, the Python `onnx`
package, FAISS, hnswlib, LangChain, LangGraph, llama.cpp, Polars, PyArrow,
DuckDB, SciPy, PyAV, CuPy and pyOpenCL are **not installed** in the offline
environment (`mission5_manifest.json` `software.absent_frameworks` and
`blocked_external_references` list the checked frameworks: torch, tensorflow,
jax, peft, transformers, onnx, faiss, hnswlib, langgraph, langchain, llama.cpp,
cupy, pyopencl, scipy).

**Correction to earlier wording:** OpenCV (`cv2` 5.0.0,
`opencv-python` 5.0.0.93) and ffmpeg 9.0.1 (`ffmpeg version
9.0.1-full_build-www.gyan.dev`) **are installed** on this host, contrary to
the "Absent offline" line in the Protocol 5.0 markdown summary
(`AI_BENCHMARK_PROTOCOL_5.md`, listed unchanged in section 21) and some
inherited Mission 4 narrative documents; `mission5_manifest.json`
does not list OpenCV, ffmpeg or PyAV as absent. Neither OpenCV nor ffmpeg is
imported or invoked by any Protocol 5.0 script, harness row, reference or
measurement, and Protocol 5.0 has **zero** multimodal rows, so no OpenCV,
ffmpeg or codec result is claimed or compared. The frozen protocol JSON and
all Protocol 5.0 results are unchanged.

Available Python packages are NumPy 2.5.2/OpenBLAS 0.3.34, onnxruntime 1.30.0,
pandas 3.0.5, Pillow 12.3.0, rapidocr-onnxruntime 1.2.3, OpenCV 5.0.0, plus
ffmpeg 9.0.1 on PATH; Protocol 5.0 uses only manual CPython loops and manual
NumPy 2.5.2 code for its references.

Consequently Protocol 5.0 contains **no PyTorch, TensorFlow, JAX or other
AI-framework comparison**. Those frameworks are never credited with NYXO
measurements. Historical Protocol 3.0 ONNX Runtime/pandas/Pillow rows remain
historical and untouched; Protocol 4.0 used manual NumPy float32 references.
There is no framework-level claim about speed, accuracy, LLM serving, agents,
training throughput or developer experience. Comparing against installed
PyTorch/TensorFlow/JAX and Rust/C++ baselines on a dedicated host under a new
frozen protocol is remaining work (section 27).

## 24. Numerical correctness

Protocol 5.0 makes correctness a gate for timing eligibility; any failure
makes a row INVALID. The independent validator checks:

- **Numeric fingerprints:** float64 reduction fingerprint `(numel, first,
  sum, abs_sum)` across NYXO and manual NumPy references with declared
  tolerance `|diff| <= rel * max(1, |nyxo|, |ref|) + abs_floor` (`rel=2e-4`,
  `abs_floor=1e-5`) and exact `numel`; fingerprints are constant across all 4
  blocks. Both `elem_chain` rows and all 16 AIG rows pass the tolerance checks.
  The two NYXO `elem_chain` rows are bit-identical to each other and every AIG
  legacy/UIR pair is bit-identical; only the 4 matmul/embedding AIG rows are
  bit-identical to the NumPy reference, while the other 12 pass within
  tolerance (the cross-domain row has no output fingerprint; its scalar result
  matches exactly, next bullet).
- **Scalars and BigInt:** scalar results exact with tolerance 0.0
  (`20000100000`, float `2423401520123.5557`, cross-domain `55.0`); BigInt
  factorial(50) exact decimal
  `30414093201713378043612608166064768844377641568960512000000000000`;
  JIT rows require `jit_compiled=true` and `jit_native_calls>=30` (33); the
  cross-domain row requires planned = actual = `tensor-interpreter`.
- **Optimizer/fusion metadata:** unfused `elem_chain` requires
  `optimizer_applied=false` and zero counters; fused requires
  `fused_regions_created>=1` (1), `elementwise_ops_fused>=5` (5),
  `optimizer_rounds>=1` (2); memory plan 131,072 B peak = 131,072 B naive.
  AIG rows validate graph/UIR metadata (nodes/values/fused groups/rounds).
- **Training:** parameters 4,160 on both sides; losses
  `0.4343302547931671 -> 0.3816714882850647` on both sides (within 1e-4);
  `loss_decreased=true`; three warm-up + 30 sequential steps starting from
  deterministic seeds.
- **AOT row:** stdout/result `20000100000`, `aot_instructions=9`,
  `aot_entry_printed_result=true`, subprocess exit 0 on all 120 launches.
- **Audit and immutability:** 25/25 rows valid, 307 checks, 0 failed, 9/9
  global checks, 9/9 audit checks, `audit_ok=true`; historical protocol
  hashes and Protocol 4.0 artifacts verified unchanged.
- **Semantic decisions tested in `nyx_uir`:** 64-bit wrapping Int, traps for
  integer division/floor-division/modulo by zero, float division/modulo by
  zero, negative integer exponents, shifts outside 0..64; total numeric
  casts; `i64::MIN/-1` floor-modulo 0; exact BigInt; F32 elementwise not
  fused to preserve rounding; verifier rejection of invalid SSA/CFG/types/
  stale metadata/ownership/device violations; naive vs planned memory;
  `Concat` sums all operand shapes; `Flatten` shape inference.
- **Known numerical caveat:** AOT float-to-Int uses `cvttsd2si`, which
  differs from Rust's saturating cast for out-of-range values; this is
  disclosed and not exercised by the Protocol 5.0 rows. Workspace tests also
  cover inherited autograd finite-difference gradcheck, loss/reference
  agreement, optimizer properties and checkpoint round-trips. Limits: one
  host/platform, deterministic synthetic workloads, declared float
  tolerances, no formal proof or exhaustive floating-point study, and no GPU
  numerical tests in Mission 5.

## 25. Test coverage

All commands ran offline from the repository root with
`CARGO_TARGET_DIR=E:/nyxo-target`, one Cargo job at a time (`-j 1` for the
final gate).

| Evidence | Result | Log / location |
|---|---|---|
| `cargo fmt --all -- --check` | exit 0 | final validation run |
| `cargo check --offline --workspace -j 1` | exit 0, `Finished dev profile ... in 8.99s` | `E:/nyxo-target/scratch_m5/final_check_m5.log` |
| `cargo test --offline --workspace -j 1` | exit 0; **505 passed, 0 failed, 0 ignored** across 71 result lines (+41 over Mission 4's 464 across 63) | `E:/nyxo-target/scratch_m5/final_test_m5.log` |
| New `nyx_uir` tests | 22: `uir_core.rs` 16 (loop/recursion semantics and optimizer, scalar folding/CSE/DCE, branch pruning, verifier invalid IR, device/ownership/free rules, BigInt/containers/closures, tensor fusion/folding, F32 non-fusion, views/transfers/memory plan, slot reuse, cross-domain quantize, print, Concat/Flatten); `uir_backends.rs` 6 (MASM emission/execution, JIT tiering + interpreted fallback, value guards deopt/reprofile, IO rejection/fallback, strategy plan/overrides) | `crates/nyx_uir/tests/` |
| New `nyx_aig` tests | 5: `uir_bridge_test.rs` 4 (all AIG ops lower/match legacy, optimized UIR module matches CompiledGraph, input validation/device errors preserved, F32 single/multiple output round-trip), `uir_backend_env.rs` 1 (env switch routes execution through UIR) | `crates/nyx_aig/tests/` |
| New `nyx_runtime` tests | 6: `uir_pipeline.rs` (source->legacy->UIR interpreter matches reference; standalone AOT exe; source function JIT incl. float args; exact BigInt in interpreter and MASM unsupported; precise BigInt error) | `crates/nyx_runtime/tests/uir_pipeline.rs` |
| New `nyxo_cli` tests | 8: `unified_cli.rs` (coverage for scalar/BigInt, GPU override fallback, interpreter output/steps, JIT fallback for IO, AOT standalone run, BigInt AOT error, usage errors non-zero) | `crates/nyxo_cli/tests/unified_cli.rs` |
| Existing suites | 180-case corpus (163 output + 17 error), 12 byte-exact AI `.nyx` cases, `mission4_examples` 2, `nyxo_api` 16, `nyxo_media` 4, `native_passes`, `ai_runtime`, differential/cross-tier tests all pass | `crates/nyx_runtime/tests/`, `crates/nyxo_cli/tests/` |
| Release CLI build | exit 0 in 2m48s, 80 `nyx_runtime` warnings (pre-existing, not cleaned up); rebuilt exe 20,341,880 B SHA `a5ed0bad...` | `E:/nyxo-target/scratch_m5/cli_build_release2.log` |
| Release CLI probes | 11 probe logs exit codes/outputs as cited: `version`, `coverage` sum/bigint, `strategy` auto/jit/tensor/gpu/aot sum/aot retval/aot bigint, `ai doctor --json` | `E:/nyxo-target/scratch_m5/probes/*.log` |
| Protocol 5.0 validator | exit 0; 25/25 rows valid, 307 checks, 0 failed, 9/9 global, 9/9 audit, `audit_ok=true` | `benchmarks/ai/results/methodology_audit_m5.json` |
| Python scripts | `py_compile` on `python_baseline_m5.py`, `run_campaign_m5.py`, `compare_results_m5.py` passes | final validation run |

Not verified/available: no live VS Code GUI session (headless M4 smoke only),
no Linux/macOS/cross-platform run, no CUDA hardware/toolkit, no live LLM API,
no energy or hardware performance counters, no production external model
checkpoints, and test evidence is not a claim of exhaustive verification.
The workspace still emits 80 pre-existing `nyx_runtime` warnings.

## 26. Limitations

**Performance losses (all disclosed, none hidden):**

- Runtime tier geomean 0.287576 (n=5, 1 WIN / 4 LOSS); UIR scalar interpreter
  84.1705 vs 17.30525 ms (S = 0.205598, 4.86x slower than CPython) and BigInt
  factorial50 0.03405 vs 0.0074 ms (S = 0.217327, 4.60x slower).
- `elem_chain` unfused S = 0.228702 (2.4134 vs 0.55195 ms) and fused
  S = 0.167143 (3.27475 vs 0.54735 ms); fusion is a **+35.69% regression**
  with bit-identical NYXO fingerprints (both within tolerance of the NumPy
  reference).
- Training step LOSS S = 0.604893 (0.1349 vs 0.0816 ms) and not lowered to
  UIR (`lowered_to_uir=false`).
- Integrated tier geomean 0.443531 (n=16, 2 WIN / 14 LOSS); all 8 AIG
  workloads lose on both legacy and UIR paths except the two LayerNorm rows
  that win. Legacy->UIR pairs are slower on 7/8 workloads (matmul -6.03% not
  statistically significant).
- End-to-end tier geomean 0.604893 (n=1) because the only matched row is the
  training loss.

**Architectural and coverage limits:**

- UIR AOT and JIT support only the scalar subset (Int/Bool/Float32/Float64/
  None/const Str; Print only in AOT); BigInt, tensors, containers, objects,
  closures, exceptions, general I/O, string operations, float modulo and
  non-scalar parameters/returns are rejected with explicit errors.
- Legacy range analysis marks unproven integer parameters `Rep::Big`, so
  parameterised source functions become `Ty::BigInt` and are interpreter-only
  through the bridge; zero-argument proven-64-bit functions compile natively.
- AOT has no interpreter fallback inside the emitted executable; helper
  strategy for dynamic semantics is not implemented (no runtime helper calls
  for BigInt/tensors/containers), and coverage reporting does not yet give a
  full direct-op/helper breakdown.
- No UIR GPU backend; UIR execution is CPU-only; `Gpu` override falls back
  with a note. OpenCL 1.1 remains a separate f32 inference-only path for
  `nyx_tensor::gpu`/`nyx_aig::gpu`; CUDA is not compiled and the GT 730
  (compute capability 2.1) is unusable for modern CUDA.
- `nyxo.ai` and the four-line training workflow remain interpreter/VM-only,
  not lowered to UIR and not AOT-compiled; training does not use UIR.
- `nyxo.ai` has no custom `Model` checkpoint save/load, no automatic graph
  capture, no mixed precision/distributed training, no real ASR/TTS
  (`transcribe`/`speak` raise `NotImplementedError`), and no
  `from_pretrained`/hosted LLM support.
- Test coverage is real but finite: no formal proof, one host, no live VS Code
  GUI, no cross-platform run, 80 pre-existing warnings, and the legacy C AOT
  backend cannot be exercised without a C compiler.
- No C++/Rust-framework or PyTorch/TensorFlow/JAX comparisons exist on this
  offline host; Protocol 5.0 references are manual CPython/NumPy.

## 27. Remaining compatibility work

Prioritized work to close the gap between the current measured state and the
full Project Omega target (each should preserve existing protocols and be
validated by new frozen protocols rather than editing historical results):

1. **Fix the measured UIR performance problems first:** profile why
   `FusedElementwise` is 35.69% slower than the unfused interpreter chain
   (dispatch/region overhead versus kernel fusion), reduce UIR interpreter
   overhead on scalar/BigInt loops, and remove the 3-16% UIR overhead on AIG
   rows while keeping outputs bit-identical to the legacy path.
2. **Native runtime helpers and broader AOT/JIT coverage:** implement AOT/JIT
   runtime helper calls for BigInt, strings, containers, objects/closures,
   exceptions and I/O so programs are not rejected wholesale; add tensor
   helper/kernel calls (and JIT/AOT tensor lowering) instead of
   interpreter-only execution; remove the `Rep::Big` over-approximation in
   the legacy bridge so parameterised functions with proven 64-bit integers
   become native; add float modulo and verify cast semantics (`cvttsd2si`
   versus saturating conversion).
3. **Lower `nyxo.ai`/`nyx_nn`/`nyx_autograd` training and inference into
   UIR:** make model forward/backward/optimizer steps real UIR graphs with
   correct checkpoint compatibility, then AOT/JIT them; raise
   `lowered_to_uir` from `false` to `true` only when measured.
4. **GPU unification:** add a UIR device-lowering path (OpenCL first, CUDA
   only on suitable hardware/toolkit with real kernels), wire OpenCL into
   autograd/training and `nyxo.ai` device selection with explicit fallback
   rules, and build matched GPU baselines under a new protocol. Do not claim
   GPU training until it is implemented and measured.
5. **Model and media interoperability:** custom `ai.Model` save/load,
   automatic graph capture, additional image/audio/video formats only with
   real codecs, real ASR/TTS models, full ONNX/GGUF/HF compatibility beyond
   validated subsets, and QuickJS/Python sidecar or hosted LLM integration
   where feasible.
6. **External comparisons on a dedicated host:** install PyTorch,
   TensorFlow, JAX, PEFT, Transformers, FAISS, hnswlib, Polars, PyArrow and
   a C++ compiler/ML frameworks (for example llama.cpp, Candle, tch-rs, burn)
   and measure C++, Rust-framework and AI-framework baselines under a new
   frozen Protocol 6.0 with matched CPU/GPU rows; keep Protocols 2.5/3.0/4.0/5.0
   byte-identical.
7. **Engineering hygiene:** clean the 80 pre-existing `nyx_runtime` warnings,
   add Linux/Windows TLS coverage, Parquet/DuckDB data formats, energy/
   hardware counters where available, broader AnnIndex bindings, and
   cross-platform CI so the unified stack is verified beyond the single
   Windows host.

**Acceptance-criteria assessment (honest):** the unified architecture exists
and executes end-to-end programs (scalar interpreter/JIT/AOT, tensor
interpreter, AIG legacy/UIR, training step, four-line workflow via inherited
`nyxo.ai`); AOT/JIT share the verified/optimized IR; CPU paths are coherent
and measured. However, efficiency targets are not met for most tensor/AIG
rows and the UIR interpreter, native coverage is still a scalar subset with
no helper-based dynamic semantics, GPU execution is not unified, and training
does not lower to UIR. Those gaps are documented and measured rather than
hidden.

---

## Raw data and artifact index

- Protocol: `benchmarks/ai/benchmark_protocol_m5.json` (SHA-256
  `9b7fa42722656cf57326f130d8134bdc2d820a79897d96bcb68f6036427db18e`),
  `benchmarks/ai/AI_BENCHMARK_PROTOCOL_5.md`.
- Campaign raw: `benchmarks/ai/results/raw_m5/block{1..4}_{nyxo,python_m5}.json`,
  `results/raw_m5/logs/block*.log`, `results/raw_m5/campaign_run.json`.
- Results/audit: `benchmarks/ai/results/comparison_m5.json` /
  `comparison_m5.md`, `results/methodology_audit_m5.json`,
  `benchmarks/ai/MISSION_5_SCORECARD.md`, `benchmarks/ai/mission5_manifest.json`.
- Code: `crates/nyx_uir/` (10,006 source lines, 22 tests),
  `crates/nyx_runtime/src/native/uir_bridge.rs` (1,253),
  `crates/nyx_runtime/src/unified.rs` (1,062),
  `crates/nyx_aig/src/uir_bridge.rs` (577), plus runtime/AIG/CLI tests.
- Design record: `docs/adr/0027-unified-compiler-runtime-mission-5-protocol-5.md`;
  architecture/status/benchmark docs: `docs/ai/ARCHITECTURE.md`,
  `docs/ai/STATUS.md`, `docs/ai/BENCHMARKS.md`, `README.md`,
  `docs/ai/README.md`; inherited Mission 4 report:
  `docs/ai/NYXO_MISSION_4_FINAL_REPORT.md`.
- Test/build logs: `E:/nyxo-target/scratch_m5/final_check_m5.log`,
  `E:/nyxo-target/scratch_m5/final_test_m5.log`,
  `E:/nyxo-target/scratch_m5/cli_build_release2.log`, probe logs in
  `E:/nyxo-target/scratch_m5/probes/`.
