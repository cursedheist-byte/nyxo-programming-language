# ADR-0027: Unified compiler/runtime (Mission 5) and Protocol 5.0

- **Status:** Accepted (implementation record). Adds the `nyx_uir` crate,
  legacy-IR and `nyx_aig` bridges, the UIR x86-64 AOT and JIT backends, the
  observable strategy/coverage layer, the `nyxo coverage` / `nyxo strategy`
  CLI commands and Protocol 5.0. Historical Protocol 2.5, 3.0 and 4.0
  protocols, artifacts, raw data, reports and the frozen `release/nyxo.exe`
  remain byte-for-byte unchanged and authoritative for their own rows;
  Protocol 5.0 supersedes none of them.
- **Date:** 2026-12-29
- **Deciders:** NYXO program (Mission 5 - Project Omega)
- **Related:** [ADR-0012](0012-native-ai-stack.md),
  [ADR-0013](0013-ai-graph-optimization-and-benchmarks.md),
  [ADR-0015](0015-aot-tensor-compiler.md),
  [ADR-0021](0021-aig-opencl-gpu-execution.md),
  [ADR-0025](0025-ai-performance-mission-3-protocol-3.md),
  [ADR-0026](0026-high-level-ai-workflow-mission-4-protocol-4.md).

## Context

Mission 4 ended with three separate compiler-side representations and
pipelines: the legacy typed SSA used by the native/AOT compiler
(`crates/nyx_runtime/src/native/`), the AI graph IR and optimiser in `nyx_aig`,
and the Python-facing interpreter/VM tiers. Scalar compilation, tensor
optimisation and AI graph execution shared no IR, no optimiser and no
execution-strategy layer. The native compiler's C backend could not run on the
reference host because no C compiler is installed, so `nyxo build --aot` had no
usable backend there; the legacy JIT and the AOT pipeline were unrelated to the
tensor stack. Mission 5 required one typed SSA representation and one optimiser
covering ordinary values and tensors, a working AOT and JIT that consume it,
observable automatic strategy selection, truthful device reporting, real
end-to-end execution and measurements rather than API wrappers.

Reference-host limits remain as in ADR-0026: Windows 10 Pro x86_64 build 19045,
Intel i7-3770 (4 cores / 8 threads, AVX1 only), 17,133,076,480 B RAM, no CUDA
toolkit and no usable CUDA GPU (GeForce GT 730, compute capability 2.1,
OpenCL 1.1 only), no C/C++ compiler, MSVC `ml64` and the GNU linker/CRT from
the Rust GNU toolchain available, Python 3.14.7 with NumPy 2.5.2 / OpenBLAS
0.3.34 / ONNX Runtime 1.30.0 / pandas 3.0.5 / Pillow 12.3.0; PyTorch,
TensorFlow, JAX, PEFT, transformers, llama.cpp, FAISS, hnswlib and other
external DL frameworks are not installed.

## Decision

### 1. One typed SSA representation (`crates/nyx_uir`)

`nyx_uir` (10 source modules, 10,006 lines) is the single typed SSA IR shared
by AOT, JIT, the strategy layer, the legacy native pipeline and `nyx_aig`:

- **Language values (`Ty`):** `None`, `Bool`, `Int` (64-bit wrapping semantics),
  `BigInt` (real arbitrary precision via `num-bigint`), `Float32`, `Float64`,
  `Complex`, `Str`, `Bytes`, `List`, `Tuple`, `Dict`, `Set`, `Object`,
  `Function`, `Closure`, `Exception`, `Module`, `Tensor(TensorTy)`, `Any`.
- **Tensor metadata (`TensorTy`):** dtype, shape (symbolic shape algebra in
  `types.rs`), strides/layout, contiguous flag, `UDevice` (`Cpu`, `Cuda(u32)`,
  `OpenCl(u32)`), `Ownership` (`Owned`, `View`, `Borrowed`), quantisation
  (`QuantScheme::PerTensor` / `PerChannel`, scale, zero point).
- **Instructions (`Inst`):** parameters, constants, copy, cast, scalar
  binary/unary/comparison, phi, direct and indirect calls, scalar builtins,
  containers, closures, objects/attributes/items, exceptions (`Throw`,
  `Term::Throw`), `Free`; tensor `TensorConst`, `Splat`, `MakeTensor`,
  `TensorToScalar`, `TensorBin`/`TensorUnary`/`TensorScalar`, `Clamp`,
  `FusedElementwise`, `MatMul`, `Reshape`, `Transpose`, `Permute`, `Flatten`,
  `Broadcast`, `Concat`, `Reduce`, `Softmax`, `LogSoftmax`, `LayerNorm`,
  `RmsNorm`, `Embedding`, `TensorCast`, `Quantize`, `Dequantize`,
  `DeviceTransfer`.
- **Metadata:** per-function cached effect summaries (`refresh_effects`; the
  verifier rejects stale metadata), optional memory plan
  (`func.memory`), and module/function assumptions (`IntRange`, `Device`,
  `Aligned`, `PureFunction`).
- **Verifier (`verify.rs`):** checks SSA dominance/use-before-def, CFG
  integrity and reachability, phi arguments, types/shapes, effects, tensor
  ownership/device rules (views never freed, owned values must be freed or
  returned, device transfers explicit) and stale metadata.
- **Reference semantics (`eval.rs`, `interp.rs`):** scalar div/floor-div/mod
  traps on zero, float div/mod by zero traps, negative integer exponents trap,
  shifts bounded 0..64, total numeric casts, `i64::MIN / -1` handled; tensor
  operations delegate to `nyx_tensor` kernels; an SSA interpreter with output
  capture and step counting is the reference execution engine for every
  supported op.

### 2. Shared optimiser and memory plan (`opt.rs`)

`optimize(&mut Module) -> OptReport` first verifies the input, runs coordinated
passes over scalar, tensor and cross-domain instructions, refreshes effects,
compacts reachable blocks in BFS order remapping phis, plans memory and
verifies the output. Every counter in `OptReport` is a measured transformation
count (no estimated numbers):

- **Scalar:** constant folding/propagation, copy propagation, algebraic
  simplification and strength reduction, branch simplification and
  unreachable-block elimination, dominance-aware in-block CSE (only scalar
  `Const`/`Cast`/`Un`/`Cmp`/`Bin`; float NaN constants excluded), dead-code
  elimination.
- **Tensor:** tensor constant folding where cheap/sound, view simplification
  (reshape/transpose/permute/flatten/broadcast; flatten of a 1-D tensor is an
  identity only when operand and result types match, otherwise preserved),
  redundant `DeviceTransfer` elimination.
- **Fusion:** automatic `FusedElementwise` region creation is restricted to
  F64, non-quantised, single-use producer elementwise chains in the same block;
  `F32` chains are deliberately not fused to preserve rounding.
  `FusedElementwise::eval` applies the element expression exactly like the
  unfused sequence.
- **Cross-domain:** scalar/tensor conversions, quantise/dequantise and device
  transfers are verified and type-inferred in the same module; there is no
  implicit host/device copy.
- **Memory plan (`plan_memory`):** liveness/interference over owned tensor
  allocations, reuse of disjoint slots, peak sweep with "ends before starts"
  at equal positions, naive vs planned peak bytes stored on the function.

### 3. Standalone AOT backend (`asm_x64.rs`)

The Windows x86-64 AOT backend emits MASM (`ml64`) for a strict scalar UIR
subset, assembles with the MSVC `ml64` and links a standalone console
executable with the GNU `ld` and MinGW-w64 CRT shipped in the Rust GNU
toolchain (no C compiler). Calling convention between generated functions:
`rcx` = argument-slot pointer, `rdx` = return-slot pointer, `eax` = 0 or trap.
Values are stack-slot SSA; phi nodes use parallel edge copies.

- **Covered scalar subset:** `Int`, `Bool`, `Float32`, `Float64`, `None`,
  constant strings; arithmetic/modulo/floor-div (float `Mod` unsupported),
  comparisons including NaN-correct float flags, casts, phi/loops/recursion/
  calls, `Print` (Int/Bool/constant Str/None/Float `%.17g`/`%.9g`), `Abs`,
  `Min`/`Max`, `Sqrt`, `RangeCond`, `Assert`. `main` returning an Int/Bool
  prints the entry result.
- **Explicitly unsupported (error, never interpreter fallback):** BigInt,
  tensors, containers, closures, exceptions, non-scalar params/returns,
  dynamic values, I/O beyond constant `Print`, float `Mod`. `emit_masm`
  validates/emits without invoking `ml64`, so coverage can be reported
  truthfully without a toolchain; `assemble_and_link` uses a unique scratch
  directory and cleans up temporaries. Float-to-Int uses `cvttsd2si`
  (disclosed difference from Rust's saturating cast).
- **Runtime integration:** the legacy native compiler keeps its C backend when
  a C compiler exists; with `NYXO_AOT_BACKEND=uir` or no C compiler it lowers
  legacy IR to UIR and uses the MASM AOT backend; unsupported programs return
  the combined explicit error. `NYXO_DUMP_UIR` prints the lowered UIR.
- **Measured AOT row:** `m5.uir.scalar.sum_loop.aot` compiles and runs a
  standalone executable (5.8879 ms including subprocess launch; 9 AOT
  instructions; printed result `20000100000`), verified against the
  interpreter/Python reference.

### 4. Native JIT (`jit.rs`)

The JIT consumes the same verified, optimized UIR. Hot functions are lowered
through the same MASM emitter, assembled to an export-only DLL linked with GNU
`ld` (`--dll --entry 0 --export-all-symbols`) and loaded with
`LoadLibraryA`/`GetProcAddress`; the wrapper ABI is
`int64_t uir_jit_entry(int64_t argc, const int64_t* argv, int64_t* out)`.

- Calls below `hot_threshold` run in the interpreter while the profiler counts
  calls, interpreted/native executions and observed argument bit patterns.
- Optional `specialize_args` records the argument bits; a guard checks them
  before each native call. A mismatch deoptimises to the interpreter,
  invalidates that code entry, resets the counter and reprofiles. The bounded
  cache (default 16 entries) keys generic and specialised entries per function
  (`{fn}#{engine}#generic|specialized`).
- Unsupported functions (print/IO, Str params, containers, tensors, closures,
  external calls, BigInt, non-scalar params/returns) are never compiled and
  report `jit_unsupported_reason`; compilation failures and cache eviction
  fall back to the interpreter and are counted. Native traps are confirmed by
  the interpreter so semantics stay identical to the reference engine.
- **Measured JIT rows:** `sum_loop` 1.03485 ms vs Python 17.45125 ms
  (S = 16.8636, CI [16.434, 17.634], `jit_compiled=true`,
  `jit_native_calls=33`); `float_loop` 1.65245 ms vs 20.19005 ms
  (S = 12.2183, CI [11.319, 12.847]). Both WIN.

### 5. Observable strategy and coverage (`strategy.rs`, `nyx_runtime::unified`)

`StrategyEngine` inspects a verified/optimized UIR module and produces an
`ExecutionPlan` (`execution plan` per function: strategy, JIT eligibility,
reason, globals). Strategies: `Interpreter`, `JitTiered`, `TensorInterpreter`,
`AotCompiled`. Overrides `Auto|Interpreter|Jit|Tensor|Gpu|Aot` are honoured
when possible; otherwise a visible fallback note is recorded and execution
proceeds on the valid fallback (for example `Gpu` records that UIR tensor
execution is CPU-only; `Aot` is only selected for a zero-argument scalar
entry). `run_function` returns value, captured interpreter output, steps and
plan/decision; `compile_aot` builds a standalone executable.

`nyx_runtime::unified` exposes `source_to_uir`, `coverage_report`,
`strategy_plan`, `run_with_strategy` and `CoverageReport`
(source lines/bytes/functions, lowering coverage, legacy/UIR counts, optimiser
report, AOT eligibility via `emit_masm`, AOT error, instruction count, entry
print flag, fallback text, per-function roles). CLI:

- `nyxo coverage <file> [--json]` - lowering and AOT coverage.
- `nyxo strategy <file> [--override auto|interpreter|jit|tensor|gpu|aot]
  [--run] [--json] [--specialize] [--hot N] [--no-native] [-o PATH]` - plan,
  optional execution, standalone AOT build/run; `NYXO_STRATEGY` fallback;
  usage errors are `error[NYX0001]` / `EXIT_USAGE`.

### 6. Bridges from the legacy pipeline and `nyx_aig`

- **Legacy native IR -> UIR (`nyx_runtime/src/native/uir_bridge.rs`, 1,253
  lines):** two-phase liveness and type mapping with cast insertion; dead
  values become `Ty::None`; `Rep::Big` becomes `Ty::BigInt`; coercion
  precedence Float64 > Float32 > BigInt > Int; classes, methods, module
  globals, missing blocks, conflicting definitions, live `Undef` and
  unsupported types are rejected with explicit messages; reachable blocks are
  compacted with BFS remapping. Because legacy range inference assigns
  `Rep::Big` to unproven integer parameters, parameterised source functions
  lower to `Ty::BigInt` and are truthfully rejected by JIT/AOT (interpreter
  works); zero-argument proven-64-bit functions JIT/AOT correctly. Public
  APIs: `lower_ir_to_uir`, `prepare_uir`, `compile_ir_with_uir`,
  `compile_ir_with_uir_and_interp`, `run_ir_via_uir_jit`, `describe_uir_value`.
- **`nyx_aig` -> UIR (`nyx_aig/src/uir_bridge.rs`, 577 lines):** lowers every
  live node of an AI graph to a UIR `main` with tensor parameters
  (`Ownership::Borrowed`, contiguous, `Device::Cuda(i)` -> `UDevice::Cuda(i)`)
  and checks inferred UIR shape/dtype against the AIG node; tensor
  tuples/`None` are supported. Mapped ops: `TensorConst`, binary/unary/scalar,
  `Clamp`, `FusedElementwise`, `MatMul`, `Reshape`, `Transpose`, `Permute`,
  `Flatten`, `Broadcast`, `Concat`, `Reduce`, `Softmax`, `LogSoftmax`,
  `LayerNorm`, `RmsNorm`, `Embedding`. `CompiledGraph::run_uir` executes the
  cached optimized UIR module; `run_graph`/`CompiledGraph::run` route through
  UIR when `NYXO_AIG_BACKEND=uir|unified`; `CompiledGraph::run_legacy` is
  explicit for parity tests/benchmarks and remains the default without the
  environment switch. Both paths preserve tensor validation, device errors,
  kernel cache and `last_stats`.
- **Measured parity:** all 8 AIG legacy/UIR row pairs and the `elem_chain`
  unfused/fused pair produce bit-identical fingerprints. UIR execution is not
  generally faster yet: 7 of 8 AIG pairs are slower on UIR (see Protocol 5.0
  below), and fusion made `elem_chain` 35.69% slower; both are disclosed.

### 7. GPU, CPU and truthfulness

- CPU remains the runtime's primary backend: `nyx_tensor` AVX1/scalar kernels,
  the `nyx_aig` CPU executor and the UIR tensor interpreter delegating to
  `nyx_tensor`. The `ElemExpr` fusion path is measured in Protocol 5.0 and
  currently regresses (below); no speedup is claimed.
- UIR tensor execution is CPU-only; no UIR OpenCL/CUDA backend exists.
  `StrategyOverride::Gpu` records an explicit CPU fallback note.
- OpenCL 1.1 remains the explicit inference-only `nyx_tensor::gpu` /
  `nyx_aig::gpu` path (f32 graph subset, compile-time rejection, no CPU
  fallback) and is unchanged by Mission 5; it is not wired into autograd,
  training or `nyxo.ai` device selection. CUDA is not compiled; probing
  reports the driver/device while `available=false`; no CUDA backend is
  claimed. Protocol 5.0 has no GPU rows.

### 8. Training and high-level workflow preserved honestly

- The four-line `nyxo.ai` workflow (`Sequential`/`compile`/`Dataset`/`fit`)
  from Mission 4 is unchanged and still executes real training on the
  interpreter/VM; it does not lower to UIR.
- Protocol 5.0 measures a real training step through `nyx_nn::Linear`,
  `mse_loss`, `nyx_autograd` and `Sgd`: 4,160 parameters, loss
  0.4343302547931671 -> 0.3816714882850647 (decreasing), outputs exactly equal
  to the manual NumPy reference; elapsed 0.1349 ms vs 0.0816 ms (S = 0.6049,
  LOSS). The harness records `lowered_to_uir=false`; no claim is made that the
  training stack executes through UIR.

### 9. Protocol 5.0 benchmark and audit

- **Frozen artifacts:** `benchmark_protocol_m5.json` (134,019 B, SHA-256
  `9b7fa42722656cf57326f130d8134bdc2d820a79897d96bcb68f6036427db18e`,
  hash recorded in `campaign_run.json` before the first run),
  `python_baseline_m5.py` (manual CPython/NumPy references),
  `harness/src/m5.rs`, `run_campaign_m5.py`, `compare_results_m5.py`,
  `AI_BENCHMARK_PROTOCOL_5.md`, raw data in `results/raw_m5/`, outputs
  `results/comparison_m5.{json,md}`, `results/methodology_audit_m5.json`,
  `mission5_manifest.json`, `MISSION_5_SCORECARD.md`. Protocol 2.5/3.0/4.0
  hashes are checked unchanged by the comparator.
- **Rows:** 25 total = 24 matched against executable manual Python/NumPy
  references + 1 NYXO-ONLY (`m5.uir.scalar.sum_loop.aot`). Domains: G unified
  compiler/runtime (8 rows, 1 NYXO-ONLY), B ML training (1), A numerical
  computing (16: 8 AIG workloads x legacy/UIR). Tiers: runtime 5, native 2,
  end-to-end 2, integrated 16; no cross-tier pooled score; 9 NYXO-internal
  pairs reported only as supplementary timing deltas.
- **Statistics:** 4-block ABBA campaign, 30 measured reps per row per block
  (120 pooled samples/side, 120 complete AOT subprocess launches), pooled
  median, S = median(T_ref)/median(T_NYXO), seeded 2,000-resample percentile
  bootstrap 95% CI, two-sided tie/continuity-corrected Mann-Whitney U at
  alpha = 0.01, Welch diagnostic; WIN requires S > 1, CI low > 1 and p < 0.01,
  LOSS the symmetric condition, every other case is a TIE; ties are never
  wins; NYXO-ONLY is never a win/loss.
- **Campaign run:** 2026-12-29T15:59:38.740008Z to 16:00:10.499230Z, 8 raw
  blocks (4 NYXO + 4 Python), harness SHA-256
  `6d0e2c93e515e1acb9556f21f9f966e791a41409c2e7734fe4ff96246588f593`
  (4,450,553 B), all steps exit 0, campaign `ok=true`.
- **Validated outcome:** 25/25 rows pass validation, **307 checks, 0 failed**,
  9/9 global checks, 9/9 protocol audit checks, `audit_ok=true`.
  **5 WIN / 19 LOSS / 0 TIE / 1 NYXO-ONLY / 0 INVALID.**

| Tier | Rows | Matched | WIN | LOSS | TIE | NYXO-ONLY | Geomean S (matched verified, n) |
|---|---:|---:|---:|---:|---:|---:|---:|
| runtime | 5 | 5 | 1 | 4 | 0 | 0 | 0.2876 (n=5) |
| native | 2 | 2 | 2 | 0 | 0 | 0 | 14.3542 (n=2) |
| end-to-end | 2 | 1 | 0 | 1 | 0 | 1 | 0.6049 (n=1) |
| integrated | 16 | 16 | 2 | 14 | 0 | 0 | 0.4435 (n=16) |

Winners: `m5.uir.scalar.sum_loop.jit` S = 16.8636; `m5.uir.scalar.float_loop.jit`
S = 12.2183; `m5.uir.cross_domain.scalar_tensor_mix` S = 1.1515;
`m5.aig_legacy.layernorm.64x256_f32` S = 1.1507; `m5.aig_uir.layernorm.64x256_f32`
S = 1.0668. Losses (all disclosed): sum interpreter 0.2056, BigInt factorial50
0.2173, elem_chain unfused 0.2287, elem_chain fused 0.1671, training 0.6049,
and the AIG legacy/UIR rows matmul 0.6227/0.7321, softmax 0.7990/0.7067,
rmsnorm 0.5597/0.5412, mlp_relu 0.3970/0.3612, embedding 0.1841/0.1703,
attention 0.7286/0.6618, fused_elementwise 0.1094/0.0988. NYXO-ONLY AOT sum:
5.8879 ms, 169.84 ops/s, 9 instructions, correct stdout.

**Internal pairs (supplementary, never WIN/LOSS):** `elem_chain` fusion
2.4134 -> 3.27475 ms (+35.69%, p = 0.0, fingerprint bit-identical) is a
regression; AIG legacy -> UIR deltas: matmul -6.03% (p = 0.092041, not
significant), softmax +10.77% (p = 0.000554), layernorm +0.85%
(p = 0.007954), rmsnorm +3.79% (p = 0.003499), mlp_relu +15.02% (p = 1e-6),
embedding +3.37% (p = 0.155112), attention +8.16% (p = 0.0042),
fused_elementwise +11.15% (p = 0.000134). All pair fingerprints are
bit-identical.

## Consequences

- General-purpose and AI code now share one verified typed SSA, one optimiser
  and one strategy layer; the legacy native pipeline and `nyx_aig` both feed
  it, and AOT/JIT/interpreter execute from the same IR. UIR tensor execution
  runs real `nyx_tensor` kernels and matches legacy bit-for-bit.
- A usable native AOT path exists on the reference host without a C compiler
  (the Protocol 5.0 AOT row launches a fresh standalone executable for every
  measured rep: 4 blocks x 30 reps = 120 complete subprocess launches pooled
  per side; the `sum_loop` row executes correctly). The C backend is retained
  when a C compiler is present.
- Test evidence after Mission 5: `cargo test --offline --workspace` reports
  **505 passed, 0 failed, 0 ignored** across 71 result lines (+41 over the 464
  Mission 4 baseline: 22 in `nyx_uir`, 5 in `nyx_aig`, 6 in `nyx_runtime`, 8 in
  `nyxo_cli`); `cargo check --offline --workspace` exits 0; `cargo fmt --all --
  --check` exits 0 after formatting (95 formatting-only tracked `.rs` files
  separated into a `style:` commit; 8 tracked `.rs` files contain real edits,
  plus 6 Cargo manifests/lock files).
- The honest costs are substantial and documented: the UIR interpreter is
  slower than CPython for the scalar sum loop and BigInt factorial, most AIG
  rows remain slower than manual NumPy, moving AIG execution onto the UIR
  interpreter is slower for 7 of 8 workloads, F64 elementwise fusion
  currently adds 35.69% time on the measured chain, and training is 0.6049x the
  NumPy reference and does not lower to UIR. The JIT wins on scalar loops and
  the AOT standalone path is correct, but JIT/AOT exclude BigInt, parameterised
  source functions, tensors, containers and I/O.
- GPU claims are unchanged: UIR is CPU-only, `gpu` override falls back
  on CPU with a recorded note, OpenCL 1.1 remains inference-only for
  `nyx_tensor`/`nyx_aig`, CUDA is not compiled.
- Documentation updated: `README.md`, `docs/ai/README.md`,
  `docs/ai/ARCHITECTURE.md`, `docs/ai/STATUS.md`, `docs/ai/BENCHMARKS.md`,
  this ADR, and `docs/ai/NYXO_PROJECT_OMEGA_FINAL_REPORT.md` (with a
  byte-identical Desktop copy). Historical reports, protocols and raw data are
  preserved.

## Alternatives considered

- **Keeping the legacy SSA and `nyx_aig` separate and adding wrappers:** rejected;
  Mission 5 requires one semantic and optimisation infrastructure, and shared
  verification/parity tests now exercise both bridges through UIR.
- **Interpreting unsupported programs inside AOT output, or silently falling
  back for JIT/AOT-ineligible functions:** rejected; unsupported cases return
  explicit errors/reasons, and only the top-level JIT tiers fall back to the
  interpreter with counted decisions.
- **LLVM/Cranelift or adding new external compiler libraries offline:** not
  available in the offline registry; MASM/GNU ld reuse existing host tools
  with zero new crate dependencies beyond `num-bigint`/`num-traits`.
- **Turning on F32 and multi-use fusion because it might help:** rejected;
  only F64 non-quantised single-use chains auto-fuse, and even that is
  measured as a regression and disclosed.
- **Claiming GPU acceleration or routing UIR tensors to OpenCL:** rejected;
  OpenCL is an explicit f32 AIG/tensor path only, and no UIR GPU rows exist.
- **Hiding losses or skipping strict classification:** rejected; all 19 losses,
  the fusion regression and the 7/8 slower AIG->UIR pairs are reported with
  raw samples and CIs.

## Revisit criteria

Revisit when the UIR tensor interpreter can beat or match the legacy AIG
executor on most workload rows (or when the default is switched only after
parity and performance checks); when elementwise fusion is shown to be a
speedup rather than a regression (or is disabled by default); when the UIR
interpreter's dispatch overhead is reduced for scalar loops; when JIT/AOT
support expands to BigInt, strings/containers, tensors and parameterised
functions; when an OpenCL or CUDA backend consumes UIR; when training lowers
through UIR; and when CUDA, PyTorch/TensorFlow/JAX or C++/Rust baselines are
available for comparison.

## References

- `benchmarks/ai/benchmark_protocol_m5.json`, `AI_BENCHMARK_PROTOCOL_5.md`,
  `MISSION_5_SCORECARD.md`, `mission5_manifest.json`,
  `results/comparison_m5.md`, `results/comparison_m5.json`,
  `results/methodology_audit_m5.json`, `results/raw_m5/`.
- `crates/nyx_uir/src/{lib,ir,types,verify,eval,interp,opt,asm_x64,jit,strategy}.rs`
  and `crates/nyx_uir/tests/{uir_core,uir_backends}.rs`.
- `crates/nyx_aig/src/uir_bridge.rs`,
  `crates/nyx_runtime/src/native/uir_bridge.rs`,
  `crates/nyx_runtime/src/unified.rs`, `crates/nyxo_cli/src/main.rs`.
- `docs/ai/NYXO_PROJECT_OMEGA_FINAL_REPORT.md` (byte-identical Desktop copy).
- `docs/ai/ARCHITECTURE.md`, `STATUS.md`, `BENCHMARKS.md`, `README.md`;
  historical Protocol 4.0 ADR-0026 and Mission 4 report.
