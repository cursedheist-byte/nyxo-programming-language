# NYXO — World-Leading AI Language Objective

**Status: IN PROGRESS — objective NOT MET.**
This is the persistent engineering record for the continuous mission. It is not
a completion report. The objective below never changes; progress is recorded as
verified evidence, unresolved weaknesses, and the next highest-priority action.

## 1. The unchanging objective

Make **NYXO the best AI programming language in the world**: a unified,
honest, high-performance language/compiler/runtime for AI work that is
measurably competitive with the strongest real ecosystems and is safe,
productive, and reproducible in practice.

Completion requires all of the following, with independently checkable evidence:

1. A unified source-to-execution architecture (frontend -> typed IR/UIR ->
   optimisation -> native CPU/GPU and interpreter fallbacks) with real
   compiler/runtime/AI integration rather than disconnected wrappers.
2. High-quality native CPU execution: an optimizing native backend with real
   register allocation and broad language coverage, plus competitive native
   tensor/autograd kernels.
3. Verified native GPU AI execution (compiled GPU kernels, graph/tensor
   integration, memory management, correct fallback/rejection).
4. Native tensor/autograd integration with complete practical training and
   inference workflows (not demo-only subsets).
5. Competitive measurements against real optimised ecosystems (e.g. PyTorch/
   compiled PyTorch, JAX/XLA, TensorFlow/XLA, CUDA/Triton, C/C++, Rust, Julia,
   Mojo, Python/NumPy) on equivalent algorithms, inputs, precision, hardware and
   methodology, with raw data, correctness-first validation, warm-up, sync,
   randomised/ABBA repetition, robust statistics and separated compile/launch/
   kernel/e2e/training/inference/memory results. Unavailable comparisons are
   disclosed and never counted as wins.
6. Broad reproducible evidence, strong developer experience/tooling/install/
   fresh-project paths, documentation, security/resource discipline and honest,
   independent scrutiny of limitations. Frozen historical evidence is never
   edited or rerun in place.

A milestone, passing test, benchmark win, commit, or report does **not** satisfy
the objective. Work continues with:
`INSPECT -> IDENTIFY THE BIGGEST WEAKNESS -> DESIGN -> IMPLEMENT -> TEST ->
PROFILE -> BENCHMARK -> IMPROVE -> REPEAT`.

## 2. Current repository state

| Item | Value |
|---|---|
| Repository | `C:\Users\hp\.deepai-code\scratch\2026-12-07-nyxo-master-project-specification-development-ccdf4077` |
| Branch / remote | `main` / `https://github.com/cursedheist-byte/nyxo-programming-language.git` |
| Starting `HEAD` = `origin/main` | `e50dc23f6c54ddc15b7fee849fc4e7aa415ce558` (`docs: add Mission 7 world-leading AI language report`) |
| Mission 7 evidence commit | `9e9efa0603a3f8bf2c958bb4bb3d7621e4527c87` (`feat: unify native AI kernels and add frozen Protocol 7.0 campaign`), parent `bc0b1dc3b9c85c1ccf662fec0e12e4c80d9374da` |
| Working tree at this record's creation | Clean except four preserved pre-existing untracked entries: `benchmarks/python/`, `benchmarks/rust/`, `handoff.md`, `rustup-init.sh` (never edit/stage/delete) |
| Target directory | `E:/nyxo-target` via `.cargo/config.toml` |
| Historical baseline | `docs/NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md` (325,214 bytes on disk, Mission 7 honest report; target explicitly unmet) |
| Protocol 7.0 evidence | Frozen under `benchmarks/ai/` (`benchmark_protocol_m7.json`, `harness_m7/`, `results/raw_m7/`, `run_campaign_m7.py`, `compare_results_m7.py`, `results/comparison_m7.*`, `methodology_audit_m7.json`, `mission7_manifest.json`, `MISSION_7_SCORECARD.md`); do not edit or rerun in place |
| Protocol 8.0 evidence (Iteration 1) | New versioned files under `benchmarks/ai/` (`benchmark_protocol_m8.json`, `AI_BENCHMARK_PROTOCOL_8.md`, `harness_m8/`, `run_campaign_m8.py`, `compare_results_m8.py`, `results/raw_m8/`, `results/comparison_m8.*`, `results/methodology_audit_m8.json`, `protocol8_manifest.json`, `PROTOCOL_8_SCORECARD.md`); all 110 earlier frozen hashes verified; see Iteration 1 log below |
| Working tree during Iteration 1 | Uncommitted source + Protocol 8.0 artifacts on top of `e50dc23`; preserved untracked `benchmarks/python/`, `benchmarks/rust/`, `handoff.md`, `rustup-init.sh` never edited/staged |
| `HEAD` after Iteration 1 commit | `bf57727da4d60cef5ffb237435bd9edc141590cc` (`feat: optimize UIR interpreter, autograd and SGD; add Protocol 8.0 evidence`) |
| Protocol 9.0 evidence (Iteration 2) | New versioned files under `benchmarks/ai/` (`benchmark_protocol_m9.json`, `AI_BENCHMARK_PROTOCOL_9.md`, `harness_m9/`, `run_campaign_m9.py`, `compare_results_m9.py`, `results/raw_m9/`, `results/comparison_m9.*`, `results/methodology_audit_m9.json`, `protocol9_manifest.json`, `PROTOCOL_9_SCORECARD.md`); all 157 earlier frozen hashes verified; see Iteration 2 log below |
| Working tree during Iteration 2 | Uncommitted Iteration 2 source + Protocol 9.0 artifacts on top of `bf57727`; preserved untracked `benchmarks/python/`, `benchmarks/rust/`, `handoff.md`, `rustup-init.sh` never edited/staged |

Frozen history that must remain byte-identical: Protocols 2.5, 3.0, 4.0, 5.0
and 6.0 artifacts/raw data/manifests/scorecards/reports, plus the Protocol 6.0
frozen runner/comparator/reference/harness sources
(`benchmarks/ai/harness/`, `compare_results_m6.py`, `run_campaign_m6.py`,
`python_baseline_m5.py`, `benchmark_protocol_m6.json`, `results/raw_m6/*`,
`mission6_manifest.json`, `MISSION_6_SCORECARD.md`) and frozen
`compare_results_m7.py`. Any new campaign must use new versioned files and a
new raw directory.

## 3. Verified baseline from Mission 7 (starting point, not current proof)

The following is the frozen Mission 7 evidence baseline. It is recorded here
for orientation; claims are re-verified directly from source/execution as work
proceeds. Mission 7 code commit hashes, builds, tests and campaign audit were
previously verified at `9e9efa0`/`e50dc23`.

### 3.1 Checks and environment truth

- `cargo fmt --all -- --check` exit 0; release build
  `cargo build --release --offline -j 1 -p nyxo_cli -p nyx_ai_bench_m7 -p nyx_ai_bench`
  exit 0 (0 errors, 80 pre-existing `nyx_runtime` warnings).
- Workspace tests at `9e9efa0`: **522 passed, 0 failed, 0 ignored** across 73
  result lines.
- Host: Windows 10 Pro 19045 x86_64; Intel Core i7-3770 3.40 GHz, 4 cores /
  8 logical CPUs; SSE2/SSE4.1/SSE4.2/AVX only (**no AVX2, no FMA, no NEON**);
  17,133,076,480 B RAM; NVIDIA GeForce GT 730 4 GiB, compute capability 2.1,
  driver 391.35, OpenCL 1.1 CUDA 9.1, 2 compute units.
- Rust 1.101.0 / Cargo 1.101.0 (LLVM 23.1.8), target
  `x86_64-pc-windows-gnu`, release `opt-level=3`, `lto="thin"`,
  `codegen-units=1`. MASM `ml64.exe` 14.51.36231, GNU `ld`, MinGW-w64 CRT.
- Python 3.14.7, NumPy 2.5.2 / OpenBLAS 0.3.34.0.0 (manual
  CPython/NumPy reference only; no DL framework installed).
- Offline workspace: 14 members (12 crates + 2 benchmark harness crates);
  external crates only `autocfg`, `num-bigint`, `num-integer`, `num-traits`.
  No external BLAS/CUDA/ONNX Runtime/Python/NumPy linked into NYXO sides.
- No C/C++ compiler on `PATH` (`native_aot.available=false`); legacy
  C-transpiling AOT and `nyxo deploy --aot` cannot be exercised.
- `nyxo ai doctor --json`: `status=ok`, 8 logical CPUs,
  `simd_backend="avx1-runtime"`, JIT enabled with 8,388,608 B cache, CUDA
  unavailable (no compiled kernels; probe only), OpenCL GPU available for an
  explicit inference-only F32 subset, 17 AI modules.

### 3.2 Protocol 7.0 primary results (`m7` vs manual CPython/NumPy)

Frozen campaign: 4 ABBA-like blocks x 5 sides = 20 fresh processes; audit
25/25 rows valid, 332/332 row checks, 11/11 global checks, 9/9 audit checks,
`audit_ok=true`, 0 INVALID; 46 frozen-history + 15 source + 4 binary hashes
verified; five-side decomposition exact on all 25 rows within 1e-9.

- Primary `m7`: **12 WIN / 3 LOSS / 9 TIE + 1 NYXO-ONLY / 0 INVALID**.
- Tier geomeans: runtime **0.695734** (n=5, 1W/2L/2T); native **13.962046**
  (n=2, 2W); end-to-end **0.465432** (n=1, 1L); integrated **1.666976**
  (n=16, 9W/0L/7T); all-tier 1.572902 is context only (no pooled headline).
- Wins: UIR JIT `sum_loop` 19.2669 (1.64855 vs 31.7625 ms); UIR JIT float loop
  10.1178 (2.78255 vs 28.15325 ms); fused F64 `elem_chain` 1.76719 (0.40935
  vs 0.7234 ms); legacy/UIR softmax 2.38991/2.19455; LayerNorm
  5.49894/5.48423; RMSNorm 3.29257/3.22037; attention 1.56608/1.295; UIR
  fused_elementwise 1.30533.
- **Losses:** UIR scalar interpreter `sum_loop` S=0.391948 (70.7666 vs
  27.7369 ms); UIR BigInt factorial-50 interpreter S=0.242268 (0.0291 vs
  0.00705 ms); CPU training step S=0.465432 (0.23215 vs 0.10805 ms,
  `lowered_to_uir=false`; loss 0.4343302547931671 -> 0.3816714882850647).
- Ties: cross-domain mix 0.995475; unfused `elem_chain` 0.975839; legacy/UIR
  matmul 0.663074/1.02329; legacy/UIR MLP 1.81117/0.509759; legacy/UIR
  embedding 1.42298/0.942486; legacy fused_elementwise 0.95312.
- NYXO-ONLY AOT `sum_loop`: 120 subprocess launches, median 7.7329 ms, 9
  instructions, output 20000100000; all five contrasts NSD; never a win/loss.
- Five-side internal contrasts (attribution only): `total` 16F/3S/6NSD
  geomean 2.223529 (timing-inflated); `code_new_method` 12F/4S/9NSD 1.410204;
  `code_old_method` 15F/0S/10NSD 1.559890; `method_new_code` 10F/8S/7NSD
  1.425439; `method_old_code` 11F/2S/12NSD 1.576743; 36 internal pair rows
  bit-identical; fused `elem_chain` -52.451% vs unfused on `m7`.
- Disclosures: shared-host contention (block elapsed 117.519 / 27.247 /
  20.281 / 15.825 s; Unity, Wazi Code, Blender installer, Chrome observed);
  `m6_frozen` re-score 2W/15L/7T+1 vs historical Protocol 6.0 6W/12L/6T+1;
  JIT methodology anomaly; all preserved in frozen evidence and report.
- Historical context (never current wins): Protocol 6.0 official 6W/12L/6T+1
  with two contaminated MLP wins excluded (honest 4W/12L/6T+1), 307 checks;
  Protocol 3.0 75 rows/63 matched, 12 OpenCL GPU NYXO-ONLY rows on GT 730
  with no GPU framework reference; Protocol 4.0 11 rows 3W/4L/3T.

### 3.3 Architecture at baseline

| Tier | Path | Reality |
|---|---|---|
| A | UIR x86-64 MASM AOT/JIT (`nyx_uir::{asm_x64,jit}`) | NYXO-generated native code for a **strict scalar subset**; fixed stack-slot SSA, **no register allocator**, no tensors/BigInt/containers/strings beyond constant Print/exceptions/I/O |
| B | Rust-compiled native kernels (`nyx_tensor::{cpu,vecmath,nn_ops}`) | Native Rust tensor/math kernels with runtime AVX1/scalar dispatch, called by UIR/AIG dispatch; not generated from NYXO source |
| C | UIR interpreter + legacy runtime tiers | Rust interpretation of UIR SSA / legacy tree, bytecode VM, integer-specialised Tier 2, legacy Tier 3 pure-integer JIT; BigInt, general values, autograd/NN/training, `nyxo.ai` live here |
| D | OpenCL 1.1 (`nyx_tensor::gpu`, `nyx_aig::gpu`) | Explicit inference-only F32 tensor/graph subset on GT 730; not UIR/autograd/training/`nyxo.ai`; zero Protocol 7.0 GPU rows |
| E | Reference | Pinned manual CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34.0.0 code only; not PyTorch/JAX/TF/PEFT |

### 3.4 Verified strengths / implemented capabilities

- Unified fused-elementwise evaluator `nyx_uir::eval::eval_fused` shared by UIR
  and legacy AIG; tiled F32 widening, borrowed leaves, validation, F64
  evaluation then one rounding; fused/unfused bit-identical on tested chains.
- Runtime-dispatched AVX1/scalar `vecmath` and F32 row kernels (softmax,
  LayerNorm, RMSNorm); F64 elementwise routes through `vecmath`; embedding
  borrows native index slices; compiled AIG graph caches input specs/stats.
- UIR verifier, optimizer (scalar CSE/fold/DCE/branch simplification, tensor
  constant folding, view simplification, device-transfer elimination, limited
  F64 elementwise fusion, liveness memory plan), interpreter, strategy/JIT/AOT,
  AIG-to-UIR bridge, legacy tiered runtime.
- CPU tensor runtime: F32/F64 tensors, matmul/GEMM, conv/pool, quantized
  matmul, softmax/LayerNorm/RMSNorm/attention, embedding, reductions, SIMD
  dispatch; persistent spin-then-park thread pool.
- Autograd reverse-mode tape, `nyx_nn` Linear/losses/optimizers/trainer/
  CausalLM/quantisation, checkpoint and format readers (safetensors, partial
  GGUF/ONNX/tokenizer), agents/tools/RAG/media/data subsets per report
  sections 6 and 12.
- Honest audited Protocol 7.0 frozen campaign and documentation.

## 4. Biggest weaknesses (ranked, unresolved)

1. **No framework-class comparison and no trustworthy competitive proof.**
   Current matched evidence is manual CPython/NumPy only; PyTorch, compiled
   PyTorch, JAX/XLA, TensorFlow/XLA, PEFT/Transformers, CUDA/Triton, Mojo,
   Julia, C/C++/Rust DL frameworks are absent and unavailable offline. Wins
   against manual NumPy loops are not framework-class wins. Need try available
   real optimized baselines (e.g. C/Rust toolchains, ONNX Runtime CPU if
   relevant/versioned, maybe check installed tools) and never fabricate absent
   comparisons.
2. **No usable GPU AI execution/training and zero Protocol 7.0 GPU rows.**
   CUDA/nvcc unavailable; GT 730 cc 2.1 / OpenCL 1.1 only. OpenCL is an
   inference-only explicit F32 subset, not wired into UIR/autograd/training/
   `nyxo.ai`. Needs backend architecture/kernels/tests while honestly labeling
   unverifiable CUDA and measuring the actual OpenCL device where possible.
3. **Runtime performance losses and non-native AI/training path.**
   UIR scalar interpreter 2.55x slower than CPython on `sum_loop`, BigInt
   factorial 4.13x slower, CPU training step 2.15x slower than manual NumPy;
   `nyxo.ai`/training not lowered to UIR (`lowered_to_uir=false`). Biggest
   immediately actionable compiler/runtime/AI integration targets:
   interpreter dispatch/value overhead, training step overhead/tensor-kernel
   fusion/lowering, and native execution of real AI/training graphs.
4. **Native compiler is a stack-slot scalar-subset backend.**
   No register allocator, no instruction scheduling/vectorization/loop
   optimizations, no tensors/BigInt/strings/containers/exceptions/general I/O
   in native AOT/JIT; legacy C AOT unavailable (no C compiler on PATH).
   Generated code quality is far below LLVM/GCC-class compilers.
5. **AI capability gaps.** No GPU memory/streams/mixed precision, no
   FlashAttention (CPU online-softmax explicitly not FlashAttention), no
   PEFT/QLoRA tooling, no activation quantisation/quantized training, no
   serving daemon/distributed/multi-GPU, partial GGUF/ONNX/HF/tokenizer
   formats, no external vector DB, no Parquet/Arrow/DuckDB, partial media.
6. **Product/measurement/operational gaps.** No installer/archive/package
   manager/LSP, unresolved licence documentation inconsistency, website still
   Protocol 6.0, no live hosted-LLM/VS Code GUI test, shared-host contention,
   only one current campaign, no cross-platform/energy/hardware-counter
   evidence, 80 pre-existing `nyx_runtime` warnings. Preserve all frozen
   evidence while fixing these.

## 5. Failed / incomplete work and constraints recorded at baseline

- Mission 7 did **not** meet the objective; all Mission 7 code is limited to
  fused-elementwise sharing, AVX1/scalar math/row kernels, routing/caching and
  tests. No GPU rows, no framework parity, no training lowering, no register
  allocator, no general native language coverage, no memory-slot reuse in the
  measured fused row (`memory_slots_reused=0`, peak = naive = 131,072 B).
- Legacy C AOT and `nyxo deploy --aot` untested because no C compiler exists.
- CUDA kernel compilation/execution unverified/unavailable; do not claim it.
- Offline dependencies absent: PyTorch, TensorFlow, JAX, Triton, Mojo, Julia,
  PEFT, Transformers, FAISS, hnswlib, LangChain/LangGraph, llama.cpp, SciPy,
  CuPy, PyOpenCL, Python `onnx`, Polars, PyArrow, DuckDB, PyAV; no hosted LLM
  key; no live VS Code GUI; no Windows installer; no Parquet; no energy/GPU
  counters.
- Shared host load must be disclosed in every timing claim; use warm-up,
  sync, correctness-before-timing, paired/ABBA randomized runs, raw samples,
  robust statistics/CIs, separated compile/launch/kernel/e2e/training/
  inference/memory. Never kill/modify user processes; never overwrite frozen
  evidence; never force-push or rewrite history; never stage preserved
  untracked entries.

## 6. Highest-priority bottleneck and immediate next action

**Immediate bottleneck:** the runtime/AI path loses exactly where NYXO is not
native: UIR interpreter scalar/BigInt execution and the training step
(`lowered_to_uir=false`), while the native compiler itself lacks a register
allocator and AI lowering. This is chosen over unavailable CUDA/framework
comparisons because it is directly actionable, verifiable and foundational to
the unified compiler/runtime/AI objective.

**Immediate next action:**
1. Directly verify baseline build/tests/doctor and inspect the actual hot paths
   (UIR interpreter, BigInt handling, autograd/Linear/MSE/SGD, UIR lowering/
   JIT/AOT, OpenCL integration).
2. Choose the highest-leverage concrete change based on profiling (candidate:
   fast-path UIR scalar execution and/or native lowering/JIT of scalar/AI
   training kernels; optimize the training step with a real lowered/native
   path, not a benchmark-specific shortcut).
3. Implement, add layer-appropriate tests, run correctness checks, profile and
   benchmark with fresh non-frozen versioned evidence against matched
   references, then update this document and repeat.

## 7. Reproduction commands (baseline)

Run from the repository root; PowerShell has no `&&`, set `$env:PYTHONUTF8='1'`
for Python. Builds use `--offline -j 1` and write to `E:/nyxo-target`.

```powershell
cargo fmt --all -- --check
cargo test --workspace --offline -j 1
cargo build --release --offline -j 1 -p nyxo_cli -p nyx_ai_bench_m7 -p nyx_ai_bench
E:/nyxo-target/x86_64-pc-windows-gnu/release/nyxo.exe --version
E:/nyxo-target/x86_64-pc-windows-gnu/release/nyxo.exe ai doctor --json
```

Protocol 7.0 frozen evidence is read-only. Do **not** run
`run_campaign_m7.py` or `compare_results_m7.py` in place: the runner defaults to
`results/raw_m7/` and unlinks/rewrites outputs; the comparator hard-codes paths
and rewrites generated artifacts. New campaigns require new versioned
file/directory names and a clean verification workflow.

```powershell
git status --short
git log --oneline -5
git ls-remote origin refs/heads/main
```

## 8. Iteration log

### Iteration 0 — objective established (2026-12-30)

- Confirmed `HEAD = origin/main = e50dc23` and clean working tree with only the
  four preserved untracked entries.
- Confirmed `docs/NYXO_WORLD_LEADING_AI_OBJECTIVE.md` did not exist and created
  it from the verified Mission 7 baseline.
- No code/benchmark/frozen artifacts changed in this iteration.
- Next: verify tests/build/doctor directly from current tree, profile runtime
  losses and training path, then implement first real improvement.

### Iteration 1 - interpreter/BigInt/tensor/autograd/SGD and Protocol 8.0 (2026-12-30)

**Baseline verified from current tree.** `cargo fmt --all -- --check` exit 0;
original workspace tests 522 passed / 0 failed / 0 ignored; `nyxo ai doctor
--json` `status=ok`, `simd_backend="avx1-runtime"`, JIT enabled, CUDA
unavailable (probe only), OpenCL GPU available (GT 730, 1.1, 2 compute units),
`native_aot.available=false`.

**Implemented (all general, no benchmark-specific shortcuts):**

- `crates/nyx_uir/src/{interp.rs,jit.rs,strategy.rs}`: pre-decoded
  `CompiledModule`/`CompiledFunction`/`CompiledBlock` plans with `PreConst`,
  `CastKind`, statically specialised `FastOp`/`FastTerm`, compile-time
  liveness-driven phi-source moves (`PhiEdge` with `move_src` + `mem::replace`
  consumption), borrowed arithmetic/cast helpers, fast integer/float compare
  and arithmetic specialisations, BigInt `Cast Int->BigInt` + multiply
  fusion (`BigMulInt`, in-place multiply when accumulator is dead/defined
  within the loop), floor-mod correction for BigInt, and a structural
  typed-slot scalar executor (`TVal`: Bool/Int/BigInt/F32/F64) that replays
  the reference executor (restoring `steps`) on any runtime kind mismatch.
  The compiled plan is shared by `Interpreter`/`JitEngine` and strategy
  execution. New `crates/nyx_uir/tests/interp_plan.rs` (10 tests) plus
  internal typed-executor fallback tests.
- `crates/nyx_tensor/src/{lib.rs,cpu.rs,ops.rs}`: direct uninitialised
  fill for `Tensor::full`/`ones` on F32/F64/I64, F32 direct `unary_map`
  path, single-element broadcast fast path in `gather_f32`, and a borrowed
  whole-storage F32 slice accessor for layout-aware kernels.
- `crates/nyx_autograd/src/{lib.rs,ops.rs}`: dense-index graph traversal with
  a fast pointer-identity hasher, dense gradient slot vector, owned gradient
  accumulation, and dtype-specialised copies instead of unconditional casts;
  `crates/nyx_nn/src/losses.rs` small allocation reduction; `optim.rs` fused
  SGD fast path for contiguous dense layouts with exact handling of
  momentum/dampening/nesterov/weight_decay and generic fallback for
  unsupported layouts. New bit-exact parity tests cover dense/transposed
  gradients, all branch combinations, fallback on row-sliced layout and
  state-dict round-trip.
- Tests: full workspace **539 passed / 0 failed / 0 ignored** (74 result
  lines; +17 over Mission 7 baseline), `nyx_tensor`/`nyx_autograd` targeted
  tests pass, all `nyx_nn` tests pass (optim 20), UIR plan/strategy/internal
  tests pass (0 failed).

**Protocol 8.0 (new, untouched frozen history).** Added `harness_m8` (exact
Protocol 7.0 timing code, metadata only changed to `nyx_ai_bench_m8` /
protocol 8.0), 25-row protocol with 110 frozen-history hashes, 4 ABBA blocks
x 3 sides (`m8`, preserved frozen `nyx_ai_bench_m7.exe` at `9e9efa0`, pinned
`python_baseline_m5.py`) = 12 fresh processes, `run_campaign_m8.py`, independent
`compare_results_m8.py`, and outputs `results/comparison_m8.json/.md`,
`results/methodology_audit_m8.json`, `protocol8_manifest.json`,
`PROTOCOL_8_SCORECARD.md`, `AI_BENCHMARK_PROTOCOL_8.md`.
Audit: **25/25 rows valid, 326/326 row checks, 11/11 global checks, 9/9
protocol audit checks, `audit_ok=true`, 0 INVALID**; `frozen_history_hashes`
policy verified 110/110; all 12 raw blocks + `campaign_run.json` hash-checked.
Artifacts: protocol `2ed7428f...` (159,047 B), comparison JSON `45661f7e...`
(526,981 B), manifest `61112988...` (1,158,280 B), audit `28b8f1d9...`
(25,563 B), scorecard `6b52f91c...` (25,905 B).

**Protocol 8.0 results (fresh paired campaign, host shared/noisy):**

- `m8` vs pinned manual CPython/NumPy: **20 WIN / 3 LOSS / 1 TIE + 1
  NYXO-ONLY / 0 INVALID**; context geomean S 1.840234 (n=24).
  Tier geomeans: runtime **1.622476** (5W), native **14.279308** (2W),
  end-to-end **0.831263** (1L, plus AOT NYXO-ONLY), integrated **1.557065**
  (13W/2L/1T). Protocol 7.0 losses fixed: `sum_loop` interpreter S=1.5328
  (11.62 ms vs 17.82 ms fresh Python), factorial-50 interpreter S=1.7258
  (0.0031 ms vs 0.00535 ms). Native JIT still wins: `sum_loop` S=17.0523,
  float loop S=11.9573. Elementwise: unfused S=1.0744, fused S=2.5505;
  matmul legacy/UIR 1.4187/1.2368; softmax 1.6346/3.6440; layernorm
  5.3878/4.7643; rmsnorm 3.1000/3.3529; attention 1.6045/1.4787;
  fused_elementwise 1.2878/1.2667; embedding legacy WIN 1.1137.
- Remaining `m8` losses: training step S=0.831263 (0.0966 vs 0.0803 ms;
  improved from Protocol 7.0 0.465432 but still slower), AIG UIR MLP-ReLU
  S=0.3384 (1.213 vs 0.410 ms), AIG UIR embedding S=0.7751 (0.0169 vs
  0.0131 ms); legacy MLP is a TIE S=0.3786 with wide CI [0.350, 1.139]
  (p=0.0174, outlier-sensitive). Training checks pass (`parameters=4160`,
  losses decrease, match reference within 1e-4, `lowered_to_uir=false`).
  AOT row NYXO-ONLY median 6.3328 ms, self-check passes.
- Control `m7_frozen` vs the same fresh Python samples: 17 WIN / 4 LOSS /
  3 TIE + 1 NYXO-ONLY (history differs because fresh Python samples on this
  noisy shared host were faster than in Protocol 7.0; never substitute
  historical numbers). Code contrast `m8` vs `m7_frozen`: **8 FASTER / 6
  SLOWER / 11 NO SIGNIFICANT DIFFERENCE**, geomean S 1.098477. FASTER:
  sum_loop interpreter 3.8616, factorial-50 5.8387, training 1.2070, legacy
  matmul 1.1181, UIR softmax 2.3197, legacy fused_elementwise 1.4451, cross
  domain 1.0408, UIR fused_elementwise 1.0793. SLOWER: UIR matmul 0.6357,
  UIR layernorm 0.6787, legacy rmsnorm 0.7343, UIR embedding 0.5503, UIR
  attention 0.8719, AOT launch 0.9587; microsecond rows are noise-sensitive
  on the shared host, but the consistent UIR-vs-legacy pattern is a real
  next target.
- No framework-class comparison (PyTorch/JAX/TensorFlow/Triton/PEFT absent),
  no GPU rows (CUDA absent, OpenCL subset not in this campaign); external
  reference is manual CPython/NumPy only. Objective remains far from met.

**Next (Iteration 2 priorities, in order):**
1. Make the CPU training step beat the manual NumPy reference
   (`S > 1.05` with strict CI/p criteria): profile forward/backward/SGD and
   remove remaining tensor allocation/copy/dispatch overhead or add a real
   compiled/native fast path (not benchmark-specific).
2. Optimize AIG MLP-ReLU and embedding paths (small GEMM/relu chains,
   embedding gather) for both legacy and UIR; close the 3x MLP gap.
3. Investigate and fix remaining UIR-vs-legacy overhead on matmul/layernorm/
   embedding/attention (compiled-plan dispatch for tensor/general ops).
4. Then architecture-level missing capabilities (native register allocation
   and broader native coverage / AI lowering; OpenCL integration/measurement;
   verifiable framework-class benchmarking only when a real framework exists).

### Iteration 2 - AVX fused evaluator, fused linear/MSE autograd, cached execution plans and Protocol 9.0 (2026-12-30)

**Baseline verified from current tree.** `cargo fmt --all -- --check` exit 0;
workspace tests before Iteration 2 were 539 passed / 0 failed (Protocol 8.0
evidence at `bf57727`); protocol 8.0 `m8` was 20 WIN / 3 LOSS / 1 TIE + 1
NYXO-ONLY with geomean S 1.840234, with the training step (`S=0.831263`),
AIG MLP-ReLU (`S=0.338` UIR / tie legacy) and UIR embedding (`S=0.775`) as
the unresolved losses.

**Implemented (all general library/compiler capabilities, with parity tests
and generic fallbacks; no benchmark-shape-only shortcuts):**

- `crates/nyx_uir/src/eval.rs`: pass-based AVX1 (runtime-dispatched) fused
  elementwise evaluator. Deleted the slow per-4-lane `eval_vec4`; added
  const-generic AVX kernels (`avx4_unary_tag::<OP>`, `avx4_binary_tag::<OP>`,
  `avx4_scalar_tag::<OP>`), direct leaf views of borrowed F32/F64 slices
  (splat for scalar/periodic/strided leaves with per-element fallback),
  adaptive tile length from periodic gcd (>=64 else 1024, capped at
  `FUSED_TILE`), typed AVX4 stores and scalar tails that call the public
  `vecmath::*_scalar_f64` functions. Transcendental kernels differ from libm
  by documented few-ulp tolerances (Exp 4, Tanh 4, Sigmoid 6, Silu 16);
  Log/Gelu are scalar-exact. Fallbacks cover no-AVX, non-F32/F64, n<4, no
  passes, >256 slots, deep trees and zero length. Matches unfused same-
  position operations exactly.
- `crates/nyx_tensor/src/{ops.rs,cpu.rs,vecmath.rs}`: fused `Tensor::linear`
  F32 forward (cached transposed packed-weight panels, bias epilogue, uninit
  output, contiguous CPU, `out % 16 == 0`, generic fallback otherwise) +
  fused axis reductions (`reduce_axis_f32` with exact f64 accumulation
  order), uninit F32 embedding output via `AlignedVec::uninit`.
- `crates/nyx_autograd/src/{lib.rs,ops.rs}` and `crates/nyx_nn/src/{layers.rs,
  losses.rs,optim.rs}`: single-node fused autograd `A::linear` (rank <= 2;
  backward `dx=g@W`, `dw=g^T@x`, `db=sum_axis(g,0)`; rank>2 fallback) and
  `A::mse_loss` (contiguous CPU F32 fast path, generic fallback), delegated
  from `Linear::forward` / `losses::mse_loss`; dense no-momentum SGD path
  through `Tensor::from_fn_f32` preserving exact generic branch handling;
  `Var::backward` 0-d scalar 1.0 seed; borrow gradients in backward.
- `crates/nyx_uir/src/{interp.rs,jit.rs}` and `crates/nyx_aig/src/{exec.rs,
  plan.rs,uir_bridge.rs}`: public `CompiledModule::compile`; `Interpreter`
  and `JitEngine` share `Arc<CompiledModule>` with cached entry index and
  owned argument moves; `CompiledGraph` caches its lowered/compiled UIR module
  against a graph fingerprint; `PreparedLegacyPlan` caches liveness/release
  metadata, input contracts and compiled fused expressions, borrows
  input/constant tensors, and invalidates through `Tensor::storage_identity`
  / graph fingerprint; `CompiledFusedExpr` produces a tiled `VecOp` program
  with tiled postfix tape and tree fallback, and `Inst::FusedElementwise`
  caches it per UIR `CompiledFunction`; both legacy and UIR execute through
  `eval_fused_compiled_refs`.
- Tests added: `crates/nyx_aig/tests/prepared_exec_test.rs` (4),
  `crates/nyx_autograd/tests/fused_ops_parity.rs` (8), new UIR
  `compiled_fused_*` tests, tensor/autograd/nn tests. Full workspace after
  Iteration 2: **561 passed / 0 failed / 0 ignored** (77 result lines, +22
  over Iteration 1), `cargo fmt --all -- --check` clean, release build of
  `nyx_ai_bench_m9` succeeded in 3m22s.

**Protocol 9.0 (new, untouched frozen history).** Added `harness_m9`
(identical timing code to `harness_m8`; only metadata changed to
`nyx_ai_bench_m9` / protocol 9.0), 25-row protocol with 157 frozen-history
hashes, 4 ABBA blocks x 3 sides (`m9` current release binary, preserved
`m8_frozen` = `E:/nyxo-target/scratch_objective/nyx_ai_bench_m8_frozen_backup.exe`
with SHA-256 `a9b2e873...` matching Protocol 8 raw history, pinned unchanged
`python_baseline_m5.py`) = 12 fresh sequential processes,
`run_campaign_m9.py`, independent `compare_results_m9.py`, and outputs
`results/comparison_m9.json/.md`, `results/methodology_audit_m9.json`,
`protocol9_manifest.json`, `PROTOCOL_9_SCORECARD.md`,
`AI_BENCHMARK_PROTOCOL_9.md`. Measured `m9` binary SHA-256
`a817288b820449aaa2d9f83ea6e64362d9470740a5326167dd97e56973b00904`
(5,143,371 bytes). Frozen `nyx_ai_bench_m7.exe` hash `d0ad90e0...` unchanged.
Audit: **25/25 rows valid, 325/325 row checks passed, 0 failed, 11/11 global
checks, 9/9 protocol audit checks, 157/157 frozen hashes, `audit_ok=true`,
0 INVALID, 0 on-disk hash mismatches**.

**Protocol 9.0 results (fresh paired campaign, host shared/noisy):**

- `m9` vs pinned manual CPython/NumPy: **24 WIN / 0 LOSS / 0 TIE + 1
  NYXO-ONLY / 0 INVALID**; matched geomean **S = 3.265013** (n=24). Tier
  geomeans: runtime **1.925628** (5W), native **13.652596** (2W),
  end-to-end **1.872667** (1W training + AOT NYXO-ONLY), integrated
  **3.334017** (16W). Every matched row wins with strict CI + Mann-Whitney
  p<0.01; legacy/UIR pair fingerprints are bit-identical.
- Control `m8_frozen` vs the same fresh Python samples: 19 WIN / 2 LOSS /
  3 TIE + 1 NYXO-ONLY, geomean S 1.990735; its losses were the two MLP-ReLU
  rows and its ties were training, legacy matmul and UIR embedding.
- Code contrast `m9` vs `m8_frozen` (same methodology, internal attribution
  only): **20 FASTER / 0 SLOWER / 5 NO SIGNIFICANT DIFFERENCE**, all-row
  geomean S **1.607503**. Training step: 0.07870 -> 0.04555 ms (1.728x
  faster than m8_frozen; S=1.8727 vs Python; Protocol 8.0's S=0.831263
  loss is now a win via the fused linear/MSE/autograd/SGD path). AIG
  MLP-ReLU: legacy 1.28755 -> 0.23490 ms (5.481x; S=2.1377 vs
  Python), UIR 1.46890 -> 0.20630 ms (7.120x; S=2.3880 vs Python). Embedding:
  legacy 0.01140 -> 0.00725 ms (S=2.1103), UIR 0.01315 -> 0.00710 ms
  (S=2.0986). Fused elementwise: legacy 0.14070 -> 0.10895 ms (S=1.7659),
  UIR 0.14250 -> 0.11165 ms (S=1.6910). `elem_chain` fused 0.21315 ->
  0.17485 ms (S=3.2777; UIR 65.49% faster than legacy chain, p=0),
  unfused 0.53080 -> 0.50665 ms (S=1.1749). Other contrast gains 1.29x-2.04x
  on AIG norm/softmax/matmul/attention rows from cached plans and fused
  paths.
- Remaining small NYXO-internal gaps: UIR is 1.3% slower than legacy on
  matmul, 5.2% layernorm, 8.5% rmsnorm, 11.4% softmax, 2.5% fused_elementwise
  (p=0.247 NSD); UIR is 2.1% faster embedding, 2.5% attention, 12.2% MLP
  (p=0.178 NSD). No framework-class comparison (PyTorch/JAX/TensorFlow/
  Triton/PEFT absent), no GPU rows (CUDA unavailable; OpenCL subset not in
  campaign); external reference is manual CPython/NumPy only. Objective
  remains far from met.

**Next (Iteration 3 priorities, in order):**
1. Profile the remaining microsecond-scale UIR-vs-legacy gaps
   (`softmax`/`layernorm`/`rmsnorm`/`matmul`) and reduce per-op UIR dispatch
   overhead without weakening semantics; keep all parity tests strict.
2. Optimize the actual AIG MLP path further: profile `run_legacy`/`run_uir`
   parts (matmul, fused add+relu, bias add) and evaluate general
   MatMul + trailing rank-1 bias epilogue fusion (with UIR parity and generic
   fallbacks) plus GEMM thread/small-shape tuning, since NumPy/OpenBLAS remains
   competitive on small GEMMs.
3. Continue architecture-level work: native register allocation and broader
   native coverage/AI lowering; OpenCL GPU integration beyond the inference
   subset; framework-class benchmarks only when real optimized ecosystems are
   available; never claim unavailable comparisons as wins.
