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
| `HEAD` after Iteration 2 commit | `bb05e7d9b8fccb9d206a964251ac10bbec88cb0c` (`perf: add AVX fused evaluator, fused linear/MSE autograd and cached UIR/AIG plans; add Protocol 9.0 evidence`) |
| Protocol 10.0 evidence (Iteration 3) | New versioned files under `benchmarks/ai/` (`benchmark_protocol_m10.json`, `AI_BENCHMARK_PROTOCOL_10.md`, `harness_m10/`, `run_campaign_m10.py`, `compare_results_m10.py`, `results/raw_m10/`, `results/comparison_m10.*`, `results/methodology_audit_m10.json`, `protocol10_manifest.json`, `PROTOCOL_10_SCORECARD.md`); all 203 earlier frozen hashes verified; see Iteration 3 log below |
| Working tree during Iteration 3 | Uncommitted Iteration 3 source + Protocol 10.0 artifacts on top of `bb05e7d`; preserved untracked `benchmarks/python/`, `benchmarks/rust/`, `handoff.md`, `rustup-init.sh` never edited/staged |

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
   Julia and DL frameworks are absent and unavailable offline. Wins against
   manual NumPy loops are not framework-class wins. Off-PATH clang 23.1.7 at
   `E:\llvm-mingw\full\llvm-mingw-20261202-ucrt-x86_64\bin\clang.exe` is a
   real optimized compiler candidate for C baselines and `NYXO_CC` AOT
   experiments (verified for `doctor` only so far); C/Rust numerical baselines
   have not yet been built or compared. Never fabricate absent comparisons.
2. **Native compiler is a stack-slot scalar-subset backend.**
   No register allocator, no instruction scheduling/vectorization/loop
   optimizations, no tensors/BigInt/strings/containers/exceptions/general I/O
   in native AOT/JIT; legacy C AOT is still untested (`NYXO_CC` + clang now
   available off-PATH) and native register allocation remains the largest
   compiler-technology gap. Generated code quality is far below
   LLVM/GCC-class compilers.
3. **No usable GPU AI execution/training and zero GPU benchmark rows.**
   CUDA/nvcc unavailable; GT 730 cc 2.1 / OpenCL 1.1 only. OpenCL is an
   inference-only explicit F32 subset, not wired into UIR/autograd/training/
   `nyxo.ai` and has no MatMulBias kernel. Needs backend architecture/kernels/
   tests while honestly labeling unverifiable CUDA and measuring the actual
   OpenCL device where possible.
4. **Remaining runtime performance gaps and nondeterministic microsecond
   latency.** Protocol 10.0 shows 24/24 wins vs manual CPython/NumPy and gains
   over the frozen Protocol 9.0 binary, but: (a) the shared persistent row
   thread pool (`parallel_rows_f32`) switches to all threads at
   `rows * row_len >= 32_768` (exactly 64x512 softmax), producing bimodal
   0.018 ms / 0.14-0.20 ms latencies from worker wake-up/host contention; this
   is the top Iteration 4 target; (b) AIG->UIR wrapper overhead still makes UIR
   slower than legacy on LayerNorm (+14.1%), RMSNorm (+11.3%), embedding
   (+11.1%), attention (+3.5%), fused_elementwise (+1.6%) and matmul (+0.7%)
   at 4-38 us scale; (c) the fused elementwise evaluator's all-F32 path is
   fast, but F64 fused expressions still take the generic f64 pass/tree path
   (profiling showed unchanged ~137-160 us on an F64 sigmoid chain); (d)
   standalone AOT scalar row is 5.889 ms subprocess e2e; (e) the release
   harness binary grew from 5.14 MB (m9) to 10.99 MB (m10) with monomorphized
   kernel families; (f) training is still `lowered_to_uir=false` and
   AI/training graph execution is not native-lowered; the CPU training step is
   now 2.07x faster than manual NumPy (1.30x faster than m9_frozen).
5. **AI capability gaps.** No GPU memory/streams/mixed precision, no
   FlashAttention (CPU online-softmax explicitly not FlashAttention), no
   PEFT/QLoRA tooling, no activation quantisation/quantized training, no
   serving daemon/distributed/multi-GPU, partial GGUF/ONNX/HF/tokenizer
   formats, no external vector DB, no Parquet/Arrow/DuckDB, partial media.
6. **Product/measurement/operational gaps.** No installer/archive/package
   manager/LSP, unresolved licence documentation inconsistency, website still
   Protocol 6.0, no live hosted-LLM/VS Code GUI test, shared-host contention,
   no cross-platform/energy/hardware-counter evidence, 80 pre-existing
   `nyx_runtime` warnings. Preserve all frozen evidence while fixing these.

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

**Immediate bottleneck (start of Iteration 4):** microsecond-scale execution
determinism and per-call overhead in the shared tensor/UIR/AIG path, led by
the bimodal softmax latency caused by `parallel_rows_f32` dispatching a
32,768-element row batch to the persistent pool, followed by AIG->UIR wrapper
overhead and the still-generic F64 fused evaluator. These are directly
actionable, measurable and foundational; framework-class and GPU proof
remain blocked by unavailable dependencies/hardware and must not be fabricated.

**Immediate next action (Iteration 4):**
1. Fix `parallel_rows_f32` / shared-pool work-proportional scheduling and
   wake-up latency for small row batches with general thresholds (profiled
   across row counts/lengths, not benchmark-shape-only); add regression tests,
   profile, and verify on the harness without weakening parity.
2. Profile and reduce AIG->UIR per-call wrapper overhead on LayerNorm,
   RMSNorm, embedding, attention, fused_elementwise and matmul microsecond
   rows while keeping legacy/UIR outputs bit-identical.
3. Build a fast pass-based F64 fused-evaluator path preserving the documented
   f64 evaluate-then-round-once semantics and parity tests, targeting the
   ~137-160 us F64 sigmoid-chain profile.
4. Probe native AOT (`nyxo build --aot`/`nyxo deploy --aot`) with `NYXO_CC`
   and the off-PATH clang; inspect `crates/nyx_uir/src/jit.rs` and plan real
   register allocation/native coverage; evaluate general C/Rust numerical
   baselines where honestly comparable.
5. Publish fresh versioned Protocol 11.0 evidence for Iteration 4 changes,
   preserving every frozen Protocol 2.5-10.0 file, and continue the loop.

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

### Iteration 3 - F32 fused evaluator, dtype-homogeneous fusion, MatMulBias, F32 activations and aligned buffer pool; Protocol 10.0 (2026-12-30)

**Baseline verified from current tree.** Protocol 9.0 `m9` was 24 WIN / 0
LOSS / 0 TIE + 1 NYXO-ONLY with matched geomean S = 3.265013; workspace tests
before Iteration 3 were 561 passed / 0 failed across 77 result lines at
`bb05e7d`. Remaining gaps at that baseline were F64-only `ElemExpr`
semantics for F32 elementwise chains, non-fused terminal `add(matmul,bias)` in
AIG and UIR, F32 activation/math kernels still partly scalar/less accurate,
per-call heap allocations in tensor paths, and UIR wrapper overhead on
microsecond AIG rows.

**Implemented (all general library/compiler capabilities, with parity tests
and generic fallbacks; no benchmark-shape-only shortcuts):**

- `crates/nyx_uir/src/eval.rs`: separate all-F32 fused evaluation path.
  Expressions whose result dtype (`out_dtype`) is F32 and whose referenced
  operands are all F32 and contain no `ElemExpr::Const` evaluate
  operation-by-operation in F32 with the same per-op kernels and scalar-tail
  twins as the unfused `nyx_tensor` F32 chain, making fusion bit-identical to
  the unfused F32 chain. Other expressions (F64 operands/results, mixed
  dtypes, `Const`) keep the f64 evaluate-then-round-once rule. `F32Pass`
  compiles a slot pass program (up to `F32_SLOTS_MAX = 256` live slots) and
  `F32Plan` selects `Program`, `F64Only` or `Tree`; larger expressions use
  `eval_fused_f32_tree`/`eval_f32_tree_tile` tile-by-tile through the same
  F32 kernels instead of falling back to f64. `used_inputs` excludes unused
  extra arguments from path selection; `resolve_f32_leaf` handles deep slot
  trees. Final/register pass fusion (`fuse_final_passes`) and 4x unrolled
  unary kernels cut dispatch and loop overhead.
- `crates/nyx_uir/src/opt.rs` and `types.rs`: UIR `pass_fuse` now fuses both
  F32 and F64 dtype-homogeneous elementwise regions (previously F64 only),
  requiring every inlined node/leaf to have the region dtype and no
  quantization; mixed-dtype chains remain unfused. The cost model only inlines
  direct inputs whose shape equals the output shape or whose numel is 1, and
  skips regions with fewer than 2 internal operations. New
  `pass_fuse_matmul_bias` preserves the general `MatMulBias` op through UIR
  optimization and records `OptReport.matmul_bias_fused`. `pass_fuse` runs
  before `pass_fuse_matmul_bias`; the cost model declines bias-broadcast
  `add(matmul,bias)` fusion where not profitable.
- `crates/nyx_tensor/src/{cpu.rs,vecmath.rs,nn_ops.rs,ops.rs}`: runtime-
  dispatched AVX1 + scalar F32 kernels for exp (incl. subnormal helper),
  tanh, sigmoid, silu, gelu, leaky-relu, relu, scale, row max, softmax
  exp/sum, LayerNorm and RMSNorm rows, F32 views and elementwise ops.
  `vecmath` uses pairwise polynomial evaluation and a single-division sigmoid;
  documented ULP bounds are Tanh <= 4, Sigmoid <= 6, Exp <= 4, Silu <= 16
  (Neg/Abs/Sqrt/Relu/Log/Gelu bit-identical). Scalar tails execute the same
  scalar math as AVX lanes, preserving bit-identical batch-size invariance
  (the `batch vs single max diff: 0.0` case remains covered).
- General `MatMulBias` operation: `Tensor::matmul_bias(a, b, bias)` has exact
  `add(matmul(a, b), bias)` semantics (bit-identical) with CPU F32 2-D fast
  paths using fused GEMM bias epilogues (`gemm_f32_bias`,
  `gemm_f32_a_transposed_packed_bias`, `gemm_f32_packed_panels_bias`, plus
  1xN microkernels) and generic fallbacks for other dtypes/layouts/ranks.
  AIG fuses terminal `add(matmul,bias)` into a `MatMulBias` node; serialization,
  optimization, legacy/shared plans, the AIG-to-UIR bridge, runtime AI graph
  plumbing and expected `06_graph.expected` / `13_graph_matmul_bias.{nyx,expected}`
  were extended. Raw MLP-ReLU lowers to 2 `MatMulBias` + 1 `Relu` (legacy
  graph nodes 9 -> 8, optimizer changes 1 -> 3; UIR values 10 -> 8, rounds
  1 -> 2, zero fused elementwise regions) with bit-identical legacy/UIR
  outputs.
- `crates/nyx_tensor/src/lib.rs`: bounded reusable aligned buffer pool for
  `AlignedVec` (`DEFAULT_ALLOC_POOL_BYTES = 64 MiB`, `NYXO_ALLOC_POOL_BYTES`
  override, max 16 blocks per size class, `AllocPoolStats`, documented
  `Send`/`uninit` invariants and SAFETY comments), removing repeated large
  allocations from tensor paths without changing results.
- Per-call overhead/stack-allocation reductions in AIG execution and UIR
  evaluation (`exec.rs`, `plan.rs`, `interp.rs`, `strategy.rs`, `ir.rs`,
  `runtime/src/ai/graph.rs`, `runtime/src/unified.rs`) and `jit.rs` plumbing;
  no validation was skipped.
- Tests added: `nyx_tensor/tests/{alloc_pool.rs,alloc_pool_disabled.rs,
  simd_f32_activations.rs}`, extended `tensor_tests.rs`; new AIG MatMulBias
  fusion/serialization/plan/bridge/gpu-rejection tests; UIR F32 fused parity
  and fusion tests (every unary/binary/scalar/clamp op across tails/tiles,
  compound chains, periodic/strided/non-contiguous broadcasts, NaN/Inf/signed
  zeros, F64/mixed/`Const` path checks, >256-slot tree fallback, unused-arg
  invariance); runtime AI case 13. Workspace after Iteration 3: **598 passed
  / 0 failed / 0 ignored across 81 result lines** (+37), `cargo fmt --all --
  --check` exit 0, `git diff --check` clean, all modified/new text files
  verified LF-only. Release build of `nyx_ai_bench_m10` succeeded in 3m17s
  (SHA-256 `17cde7ba24b8b51f8fa8464ee01d5af0c7da8dac5fe13005917b3a7a42c38062`,
  10,986,281 bytes).

**Local paired profiler evidence (diagnostic, not protocol evidence; release
profilers in `E:/nyxo-target/scratch_objective/profile1/` alternating with
`before_f32_*.exe`):** fused `Relu(Add)` bias 5.6-6.9 us after vs 8.5-9.0 us
before; fused Add-only bias 4.2-5.1 vs 5.6-5.8 us; fused `Relu(x)` bias
3.4-3.6 vs 5.4-5.5 us; fused `tanh(x)+0.5*y` [64,256] F32 45.3-48.8 us after
vs 74.1-92.8 us before (~1.6-1.9x, matching/beating the unfused chain
44.1-52.1 us); fused `Tanh(x)` 36.6-43.7 vs 68.2-87.6 us; F64 sigmoid chain
136.7-159.7 vs 139.5-156.3 us (unchanged; recorded as Iteration 4 target);
F64 Sigmoid 64.0-72.3 vs 66.2-83.8 us. A second bench confirmed fused
`tanh+0.5*y` parity across legacy/UIR/eval_fused/unfused (~50-54 us) after
~81-103 us before.

**Protocol 10.0 (fresh, untouched frozen history).** New files under
`benchmarks/ai/`: `benchmark_protocol_m10.json` (SHA-256
`3db723f7981348d4180f391762f1b7929412de6fe0236037388ac6c376d51d3f`, 25
rows, 203 frozen-history hashes, per-side MLP-ReLU optimizer metadata
overrides), `harness_m10` (identical timing code to `harness_m9`; metadata
only differs), `run_campaign_m10.py`, `compare_results_m10.py`,
`AI_BENCHMARK_PROTOCOL_10.md`. Three sides on the same host: `m10` current
Iteration 3 release, `m9_frozen` preserved control binary at `bb05e7d`
(SHA-256 `a817288b820449aaa2d9f83ea6e64362d9470740a5326167dd97e56973b00904`,
5,143,371 bytes; workspace `nyx_ai_bench_m9.exe` is byte-identical), and
pinned `python_baseline_m5.py`. 4 ABBA blocks x 3 fresh processes = 12
children, 120 pooled samples per side/row, run 2026-12-30T21:19:58Z to
21:20:24Z, all exit 0, raw data in `results/raw_m10/`. Audit: **25/25 rows
valid, 326/326 row checks passed, 0 failed, 11/11 global checks, 9/9
protocol-audit checks, 203/203 frozen hashes, 0 on-disk hash mismatches,
`audit_ok=true`**. Artifacts: `results/comparison_m10.{json,md}`,
`results/methodology_audit_m10.json`, `protocol10_manifest.json`,
`PROTOCOL_10_SCORECARD.md`.

**Protocol 10.0 results (host shared/noisy):**

- `m10` vs pinned manual CPython/NumPy: **24 WIN / 0 LOSS / 0 TIE + 1
  NYXO-ONLY / 0 INVALID**; matched geomean **S = 3.756679** (n=24, context
  only). Tier geomeans: runtime **2.198993** (5W), native **12.846671** (2W),
  end-to-end **2.069010** (training win; AOT NYXO-ONLY), integrated
  **3.953003** (16W). Every matched row wins via strict CI + Mann-Whitney
  p<0.01; all legacy/UIR pairs bit-identical and correctness checks passed.
- Control `m9_frozen` vs the same fresh Python samples: 24 WIN / 0 LOSS / 0
  TIE + 1 NYXO-ONLY, matched geomean S = 2.770335 (runtime 1.689188, native
  12.873165, end-to-end 1.590591, integrated 2.762746).
- Code contrast `m10` vs `m9_frozen` (same methodology, attribution only):
  **17 FASTER / 0 SLOWER / 8 NO SIGNIFICANT DIFFERENCE**, all-row geomean S
  **1.338665**. Faster: `elem_chain` unfused 0.50895 -> 0.17695 ms (2.876x),
  `elem_chain` fused 0.17550 -> 0.15690 ms (1.119x), training 0.04995 ->
  0.03840 ms (1.301x), matmul legacy 1.018x / UIR 1.012x, softmax UIR
  0.06140 -> 0.01960 ms (3.133x, see disclosure), LayerNorm 1.765x/1.660x,
  RMSNorm 1.758x/1.696x, MLP-ReLU legacy 0.21815 -> 0.20920 ms (1.043x) /
  UIR 0.22950 -> 0.20545 ms (1.117x), embedding UIR 1.067x, attention
  2.024x/1.982x (0.07510/0.07610 -> 0.03710/0.03840 ms), fused_elementwise
  2.265x/2.238x (0.10170/0.10205 -> 0.04490/0.04560 ms). NSD: interpreter sum
  (0.996), JIT sum (0.994), AOT sum (0.982), BigInt (1.000), JIT float
  (1.002), cross-domain mix (1.167), legacy embedding (1.046), legacy
  softmax (0.414, bimodal).
- **Disclosed unresolved issue: legacy softmax bimodality.** Individual reps
  of `m5.aig_legacy.softmax.64x512_f32` cluster near 0.018-0.019 ms (warm/hot
  pool) or 0.14-0.20 ms (worker wake-up/host contention); pooled medians
  depend on how many of the 4 blocks landed in each mode (m10 fast in block 1,
  slow in 2-4; m9_frozen fast in 1,3,4, slow in 2). The contrast is NSD
  (MW p=0.152) but the median ratio is 0.414; the primary row remains a
  validated WIN vs Python (S=2.1656) and UIR softmax's 3.13x gain is partly
  scheduling noise. Root cause identified: `parallel_rows_f32` dispatches to
  the shared persistent thread pool whenever `rows * row_len >= 32_768`,
  exactly the 64x512 softmax size. This is Iteration 4 priority #1, not a
  resolved result.
- Remaining NYXO-internal gaps on `m10`: UIR is still slower than legacy on
  every microsecond AIG row except MLP-ReLU (attention +3.5%, embedding
  +11.1%, LayerNorm +14.1%, matmul +0.7%, RMSNorm +11.3%,
  fused_elementwise +1.6%; all pair fingerprints bit-identical). No
  framework-class comparison (PyTorch/JAX/TensorFlow/Triton/PEFT absent); no
  GPU rows (CUDA unavailable; OpenCL subset not in campaign). Objective
  remains far from met.

**Next (Iteration 4 priorities, in order):**
1. Fix the shared row-pool scheduling in `nyx_tensor::cpu::parallel_rows_f32`
   so small row batches do not pay nondeterministic wake-up latency (measure
   crossover across general row shapes, eliminate the 8x mode; add tests and
   profile).
2. Reduce AIG->UIR wrapper overhead on microsecond AIG rows while preserving
   bit-identical legacy/UIR parity.
3. Optimize the F64 fused evaluator (pass-based F64 path, same
   evaluate-in-f64-then-round-once semantics) targeting the ~137-160 us F64
   sigmoid chain.
4. Probe native AOT via `NYXO_CC` + off-PATH clang, inspect `jit.rs`, and
   start real native backend work (register allocation/native coverage);
   evaluate honest C/Rust numerical baselines; plan OpenCL MatMulBias/UIR
   integration.
5. Publish fresh versioned Protocol 11.0 evidence after Iteration 4 changes;
   preserve all frozen Protocol 2.5-10.0 artifacts.

### Iteration 4 - physical-core row team, UIR tensor-entry fast path, F64 fused chain and native ModPos lowering; Protocol 11.0 (2026-12-31)

**Baseline verified from current tree.** Protocol 10.0 `m10` was 24 WIN / 0
LOSS / 0 TIE + 1 NYXO-ONLY with matched geomean S = 3.756679; the `m9_frozen`
control was 24 WIN / 0 LOSS / 0 TIE, S = 2.770335; contrast `m10` vs
`m9_frozen` was 17 FASTER / 0 SLOWER / 8 NSD, all-row geomean 1.338665.
Workspace tests before Iteration 4: 598 passed / 0 failed / 0 ignored across
81 result lines at `24f4c5b`. The largest open defects were the bimodal
shared row-pool latency on 64x512 softmax (~18-19 us hot vs ~150-200 us
slow), per-call AIG->UIR wrapper overhead on microsecond rows, the
F64-only general fused evaluator for linear chains, and the native UIR bridge
rejecting `ModPos*` builtins.

**Implemented (all uncommitted at start of Iteration 4, now part of this
commit):**
- `crates/nyx_tensor/src/cpu.rs`, `lib.rs`: physical-core detection
  (`GetLogicalProcessorInformationEx(RelationProcessorCore)` on Windows,
  `/proc/cpuinfo` physical/core pairs on Linux), persistent row-team path
  `parallel_rows_f32` with `ROW_PARALLEL_MIN_ELEMS = 32_768` and a team cap
  at `min(configured_threads, physical_cores, rows)`; single-atomic
  completion protocol in `dispatch_pool`/`worker_loop` (`remaining` is the
  source of truth; dispatcher spins up to `DISPATCHER_SPIN_WINDOW = 2_000 us`
  then parks on `done_cv`; last helper locks state and notifies; dispatcher
  clears `job`/`busy` once all helpers have returned). New
  `crates/nyx_tensor/tests/thread_pool.rs` (6 tests: physical-core cap,
  below-threshold serial execution, deterministic row writes, concurrent
  dispatchers, bitwise softmax and LayerNorm/RMSNorm single-vs-batch parity).
- `crates/nyx_uir/src/interp.rs`, `crates/nyx_aig/src/uir_bridge.rs`:
  compile-time `TensorPlan` for single-block straight-line tensor entry
  functions (`run_entry_tensors`; borrowed input slots, owned output moves,
  thread-local reusable slot vector, fallback to the general interpreter for
  anything else), wired into `CompiledFunction::tensor_entry` and
  `execute_module_via_uir_plan`; unit tests cover borrowed inputs,
  parity/counters, repeated calls, mismatch errors, tuple/duplicate outputs
  and pass-through/Copy fallback.
- `crates/nyx_uir/src/eval.rs`: `ChainProgram` specialized evaluator for
  linear unary/scalar/clamp chains rooted at one Input/Const leaf, with AVX
  helpers `apply_chain_unary4`/`apply_chain_scalar4`/`apply_chain_step4`,
  `kernel_chain` and `run_chain`; F32 keeps the existing F32 program/tree
  paths, F64 non-linear trees keep the general pass program; new
  `fused_chain_kernel_matches_general_pass_program_bit_for_bit` parity test.
- `crates/nyx_runtime/src/native/uir_bridge.rs`,
  `crates/nyx_runtime/tests/uir_pipeline.rs`: native UIR lowering of
  `Builtin::ModPos | ModPosSmall | ModPosU32` to `Inst::Bin { op: Mod }`
  with integer result/common-type cast checks; new integration test
  `positive_modulo_builtins_lower_to_uir_mod_and_run_natively`. AOT probe:
  without clang the UIR MASM backend fails explicitly on BigInt outside the
  native scalar subset; with `NYXO_CC` clang 23.1.7 the probe compiles and
  prints `374250 610`, matching the interpreter.

**Verification.** `cargo fmt --all -- --check` exit 0; `git diff --check`
clean; all modified/new tracked-text files LF-only. Workspace tests after
Iteration 4: **610 passed / 0 failed / 0 ignored across 84 result lines**
(`cargo test --workspace --offline`, RC=0; log
`E:/nyxo-target/scratch_objective/workspace_tests_iter4.log`; +12 tests).
Release build of `nyx_ai_bench_m11` succeeded in 7m33s (SHA-256
`061709f705d971fddb71d973e28fba9ceeb537e36ccb676b2d7665e4bf56eddc`,
11,148,878 bytes).

**Protocol 11.0 (fresh, untouched frozen history).** New files under
`benchmarks/ai/`: `benchmark_protocol_m11.json` (SHA-256
`eabfbd0c1db3c51709e13c330e130e0ac0ef66c6ce27ba2c40b15e7bf68859aa`, 25 rows,
250 frozen-history hashes = all Protocol 2.5-10.0 artifacts including every
Protocol 10.0 release file), `harness_m11` (identical timing code to
`harness_m10`; metadata only: package `nyx_ai_bench_m11`, harness path,
protocol 11.0, comment/header text), `run_campaign_m11.py`,
`compare_results_m11.py`, `AI_BENCHMARK_PROTOCOL_11.md`. Three sides on the
same host: `m11` current Iteration 4 release, `m10_frozen` preserved
Protocol 10.0 release binary at `24f4c5b`
(SHA-256 `17cde7ba24b8b51f8fa8464ee01d5af0c7da8dac5fe13005917b3a7a42c38062`,
10,986,281 bytes, backed up at
`E:/nyxo-target/scratch_objective/nyx_ai_bench_m10_frozen_backup.exe`), and
pinned `python_baseline_m5.py`. 4 ABBA blocks x 3 fresh processes = 12
children, 120 pooled samples per side/row, run 2026-12-30T23:06:05Z to
23:06:36Z, all exit 0, raw data in `results/raw_m11/`. Audit: **25/25 rows
valid, 325/325 row checks passed, 0 failed, 11/11 global checks, 9/9
protocol-audit checks, 250/250 frozen hashes, 0 on-disk hash mismatches,
`audit_ok=true`**. (The check count is 325 vs 326 in Protocol 10.0 because
the auxiliary `close_comparison_min_101_pooled_reps` check is only emitted
when a side-vs-reference S lies in 0.95-1.05, and neither side did.)
Artifacts: `results/comparison_m11.{json,md}`,
`results/methodology_audit_m11.json`, `protocol11_manifest.json`,
`PROTOCOL_11_SCORECARD.md`.

**Protocol 11.0 results (host NOT quiet; disclosed):**

- `m11` vs pinned manual CPython/NumPy: **23 WIN / 1 LOSS / 0 TIE + 1
  NYXO-ONLY / 0 INVALID**; matched geomean **S = 4.378564** (n=24, context
  only). Tier geomeans: runtime **1.811480** (4W / 1L), native **14.742869**
  (2W), end-to-end **1.884615** (training W + AOT NYXO-ONLY), integrated
  **5.225020** (16W).
- Control `m10_frozen` vs the same fresh Python samples: 23 WIN / 0 LOSS /
  1 TIE + 1 NYXO-ONLY; matched geomean S = 3.242705 (runtime 1.6790, native
  14.6760, end-to-end 1.7105, integrated 3.4327).
- Code contrast `m11` vs `m10_frozen` (attribution only): **1 FASTER / 1
  SLOWER / 23 NO SIGNIFICANT DIFFERENCE**, all-row geomean S = **1.336476**
  (directionally m11 faster). FASTER: `aig_uir.softmax.64x512` 0.17600 ->
  0.02530 ms, S = 6.9565, CI [5.536, 8.436], p = 3.0e-6 (control in slow
  bimodal mode in blocks 3-4; m11 stayed 23-72 us in all blocks). SLOWER:
  `uir.bigint.factorial50.interpreter` 0.00400 -> 0.00465 ms, S = 0.8602,
  CI [0.784, 0.964], p < 1e-4. Every other row NSD; point estimates mostly
  favor m11 (e.g. elem_chain unfused 1.232, matmul 1.463/1.474, LayerNorm
  1.333/1.417, RMSNorm 1.276/1.792, fused_elementwise 1.232/1.455) but host
  contention widened CIs.
- **The one strict loss is BigInt factorial (S = 0.7527 vs Python; m11
  4.65 us vs reference 3.50 us; control 4.00 us S = 0.875 TIE).** It is
  reported as LOSS and is not excused away. Raw block medians for m11 are
  2.6/4.9/4.0/6.2 us and for m10_frozen 4.0/4.3/4.0/3.3 us across blocks
  1-4. A diagnostic interleaved re-probe after the campaign (6 runs/side)
  measured m11 2.70 us vs m10_frozen 3.40 us (ratio 1.26) with individual
  runs 2.6-4.2 us vs 2.7-6.5 us, so the frozen loss is dominated by
  microsecond timing noise, not a confirmed regression - but it remains an
  unresolved benchmark result requiring clean re-measurement and/or a real
  interpreter BigInt speedup in Iteration 5.
- **Disclosed unresolved issue: softmax row-team trade-off.** The
  physical-core cap (4 threads on this 4-core/8-SMT i7-3770) removed the
  control's 150-240 us stall mode but made the fast mode ~23-30 us vs the
  control's ~18-19 us when it landed fast. Diagnostic re-probe: m11 legacy
  softmax median 0.02365 ms (6/6 runs 0.0227-0.0304 ms) vs m10_frozen
  0.01870 ms fast in 3/6 runs (0.0181-0.0189 ms) with 0.0916/0.1436 ms slow
  outliers. Recovering 18-19 us without reintroducing stalls is Iteration 5
  priority #1 (test an 8-thread row team with the fixed atomic completion
  protocol and tune the threshold/partitioning).
- Legacy/UIR pair deltas on m11 (bit-identical fingerprints all 9 pairs):
  UIR is now at parity or slightly faster on most rows (fused_elementwise
  -2.1% p=0.001, rmsnorm -1.3%, layernorm -1.4%, embedding -1.0%, attention
  +1.3%, elementwise chain -0.8%); matmul +4.9% and MLP +13.6% point
  estimates were noise-driven in these blocks (diagnostic probe shows
  parity). Compared with Protocol 10.0 (UIR slower on 7/8 AIG rows), the
  tensor-entry fast path demonstrably closed the wrapper overhead.
- **Host-load disclosure**: host snapshots show background Wazi Code,
  chrome, opencode-cli, Unity, Antcloud. The OpenCode agent runtime itself
  accumulated ~5 CPU-seconds during the 32 s campaign (this report work ran
  interleaved with the background campaign), inflating sub-millisecond rows
  and thread-pool rows on both sides. Block durations rose 5.8 s -> 9.6 s;
  Python child times rose 2.1-2.2 s -> 3.9-4.7 s; raw excursions include
  m11 sum_loop block 4 = 21.46 ms (normal ~10.3 ms), m11 matmul block 4 =
  0.739 ms (normal ~0.205 ms), m10_frozen matmul block 3 = 0.516 ms. All
  correctness/fingerprint checks passed; this is a timing-noise caveat.
- No framework-class comparison (PyTorch/JAX/TensorFlow/Triton/PEFT absent);
  no GPU rows (CUDA unavailable; OpenCL subset outside UIR/training).
  Objective remains far from met.

**Next (Iteration 5 priorities, in order):**
1. Fix the softmax row-team regression: recover the ~18-19 us fast mode
   while keeping the pool stall-free. Test an 8-thread row team with the
   fixed completion protocol, tune row threshold/partitioning/dispatch
   overhead, and add timing/parity tests that assert the fast mode.
2. Make BigInt interpreter factorial a solid, repeatable win: profile the
   UIR interpreter loop for BigInt ops (slot reuse, small-bigint multiply
   fast path, dispatch overhead), land a general optimization, verify exact
   results and repeated speed; also attack the 10.4 ms interpreter sum_loop
   (weakest runtime row).
3. Continue performance work on the lowest-S matched rows vs Python
   (matmul legacy/UIR, training step, embedding, MLP-ReLU) and investigate
   F64 fused-chain effectiveness now that chain specialization exists.
4. Broaden real AI-language capability gaps: native backend coverage beyond
   the scalar subset, verifiable GPU/OpenCL integration, and
   framework-class baselines only where real ecosystems are available.
5. Run a fresh versioned Protocol 12.0 under a quiet host (no agent tool
   calls or heavy work during the campaign; more ABBA blocks for sub-ms
   rows), pin all Protocol 11.0 artifacts in frozen history, keep all
   earlier frozen artifacts byte-identical, and continue the loop.

### Iteration 5 - lock-free epoch pool, typed-register UIR executor, allocation-focused wrappers and physical-core row teams; Protocol 12.0 (2027-01-01)

**Baseline verified from current tree.** Protocol 11.0 `m11` was 23 WIN /
1 LOSS / 0 TIE + 1 NYXO-ONLY with matched geomean S = 4.378564; `m10_frozen`
was 23 WIN / 0 LOSS / 1 TIE + 1 NYXO-ONLY, S = 3.242705; contrast `m11` vs
`m10_frozen` was 1 FASTER / 1 SLOWER / 23 NSD, all-row geomean 1.336476.
Workspace tests before Iteration 5: 610 passed / 0 failed / 0 ignored across
84 result lines at `6dbdac0`. The largest open defects were the softmax
row-team fast-mode regression (23-30 us vs old 18-19 us fast mode), the BigInt
factorial strict LOSS exposed by microsecond host noise, interpreter dispatch
overhead on scalar/BigInt loops, per-call tensor/autograd/optimizer
allocations, and the unvalidated thread-pool slow mode.

**Implemented (all uncommitted at start of Iteration 5, now part of this
commit):**
- `crates/nyx_tensor/src/cpu.rs`: lock-free work-sharing pool rewrite with a
  packed 64-bit `epoch` (32-bit generation + 32-bit participant count), a
  `JobCell` borrowing the dispatcher's stack closure with no per-dispatch job
  allocation/refcount, an atomic `remaining` completion counter, one CAS to
  own the dispatch slot, selected-worker short spin with sticky
  `Thread::park`/`unpark` parking, and a helper panic flag that is re-raised
  by the dispatcher so panics propagate without poisoning the pool.
  `row_parallel_team` now lowers `ROW_PARALLEL_MIN_ELEMS` from 32,768 to
  4,096 and caps row teams at `min(physical_cores, rows)` (4 on this host);
  small GEMMs cap at 4 workers; `pack_b_panels_*_into` helpers reuse packed-B
  buffers with a 4x4 SSE2 transpose and stack-backed packed scratch.
  `crates/nyx_tensor/tests/thread_pool.rs` grew to 9 tests, adding mixed
  small/large teams without skipped work or counter wrap, panicking parallel
  jobs leaving the pool usable, and helper panics propagating in every round.
- `crates/nyx_uir/src/interp.rs`: verified scalar `FastTypedFunction`
  executor with five unboxed register banks (Int/Bool/F64/F32/BigInt), flat
  jump-table instruction stream, split-loop/diamond CFG lowering, liveness/
  interference-based phi-copy scheduling and coalescing, compare-and-branch
  fusion, loop-step superinstructions, `Cast Int -> BigInt` times `BigInt`
  multiply fusion (no heap BigInt per factorial iteration), dead phi-source
  move-instead-of-clone, per-thread reusable scratch, and fallback to the
  dynamic executor on side effects or argument-kind mismatch with identical
  results/errors/steps. `crates/nyx_uir/src/jit.rs` and `strategy.rs` try
  this fast path without constructing an interpreter and avoid per-call
  cache-key/profile allocations on interpreted paths; 15 interp tests and 2
  new strategy tests cover banks, casts, branches, loops, fusions,
  coalescing, mismatches and override behavior.
- `crates/nyx_autograd/src/{lib,ops}.rs`, `crates/nyx_nn/src/{layers,optim}.rs`:
  `Var::with_data` / `with_data_grad` / `last_dim`, thread-local reusable
  `BackwardScratch`; `linear` and `mse_loss` borrow operands, keep only needed
  backward snapshots and take the no-grad early return while preserving exact
  F32 MSE summation; `Linear::forward` avoids building an effective LoRA
  weight when no LoRA is attached; `Sgd::step` borrows parameter/gradient data
  directly for the fused update.
- `crates/nyx_tensor/src/lib.rs` and tests: allocation-free `Tensor::is_contiguous`
  (no temporary stride vector); new `tests/is_contiguous.rs` checks reference
  density semantics across views/broadcasts/empty/size-1 tensors and asserts
  zero heap allocations for 1,000 contiguity/slice checks via a counting
  global allocator; allocator-pool tests serialize around global counters.
  Existing fused/autograd parity and batch-size invariants remain bit-exact.

**Verification.** `cargo fmt --all -- --check` exit 0; `git diff --check`
clean; all modified/new tracked-text files LF-only. Workspace tests after
Iteration 5: **626 passed / 0 failed / 0 ignored across 86 result lines**
(`cargo test --workspace --offline`, RC=0; log
`E:/nyxo-target/scratch_objective/test_workspace_it5_final.log`; +16 tests).
Release build pinned as
`E:/nyxo-target/scratch_objective/nyx_ai_bench_m12_frozen.exe` (SHA-256
`f7a4cf72b3f9640a36fb1c13022d792b5213fefd638b7efbf46090214bb38313`,
11,262,539 bytes); smoke run matched the earlier m12 smoke on 25/25 rows with
0 value mismatches excluding dynamic `process_memory`, provenance
`harness_m12` / `nyx_ai_bench_m12` / `12.0`.

**Protocol 12.0 (fresh, untouched frozen history).** New files under
`benchmarks/ai/`: `benchmark_protocol_m12.json` (SHA-256
`08206e3260c35384ef89420b4385233bc0d39073aa944d4a9d6c2637b6ca40e9`, 25 rows,
297 frozen-history hashes = 250 inherited + 47 Protocol 11.0 evidence files),
`harness_m12` (timing code identical to `harness_m11`; metadata only: package
`nyx_ai_bench_m12`, harness path, protocol 12.0, header/comment text),
`run_campaign_m12.py`, `compare_results_m12.py`,
`AI_BENCHMARK_PROTOCOL_12.md`. Three sides on the same host: `m12` current
Iteration 5 release, `m11_rebuild` clean checkout of `6dbdac0` rebuilt with
frozen `harness_m11` (SHA-256
`3a8bb3c4475934241b308dedcacff8ecd6c45c4b5c2f464012ddb96e887c880a`,
11,148,437 bytes), and pinned `python_baseline_m5.py`. **Lost original m11
disclosure:** the original Protocol 11.0 campaign binary (SHA-256
`061709f705d971fddb71d973e28fba9ceeb537e36ccb676b2d7665e4bf56eddc`,
11,148,878 bytes) was overwritten during Iteration 5 development builds and
is unrecoverable; only committed Protocol 11.0 raw evidence/manifest hashes
remain. `m11_rebuild` is disclosed as source-equivalent, not bit-identical,
and Protocol 11.0 artifacts remain frozen byte-identical. 4 ABBA blocks x 3
fresh processes = 12 children, 120 pooled samples per side/row, run
2026-12-31T18:39:47Z to 18:40:26Z (~40 s), all exit 0, raw data in
`results/raw_m12/`. Audit: **25/25 rows valid, 325/325 row checks passed, 0
failed, 11/11 global checks, 9/9 protocol-audit checks, 297/297 frozen hashes,
0 on-disk hash mismatches, `audit_ok=true`**. Artifacts:
`results/comparison_m12.{json,md}`,
`results/methodology_audit_m12.json`, `protocol12_manifest.json`,
`PROTOCOL_12_SCORECARD.md`.

**Protocol 12.0 results (host NOT quiet; disclosed):**

- `m12` vs pinned manual CPython/NumPy: **24 WIN / 0 LOSS / 0 TIE + 1
  NYXO-ONLY / 0 INVALID**; matched geomean **S = 6.054439** (n=24, context
  only). Tier geomeans: runtime **3.738559** (5W), native **12.894726**
  (2W), end-to-end **1.825860** (training W + AOT NYXO-ONLY), integrated
  **6.902360** (16W). Domain geomeans: unified compiler/runtime 5.325189
  (7W + 1 NYXO-ONLY), ML training 1.825860 (1W), numerical computing
  6.902360 (16W).
- Control `m11_rebuild` vs the same fresh Python samples: 24 WIN / 0 LOSS /
  0 TIE + 1 NYXO-ONLY; matched geomean S = 4.709846 (runtime 1.915851, native
  13.093516, end-to-end 1.449503, integrated 5.909677). Its Protocol 11.0
  predecessor was 23W/1L +1 NYXO-ONLY, S = 4.378564 against different fresh
  Python samples; cross-protocol absolute numbers are not substituted.
- Code contrast `m12` vs `m11_rebuild` (attribution only): **12 FASTER / 1
  SLOWER / 12 NO SIGNIFICANT DIFFERENCE / 0 INVALID**, all-row geomean
  S = **1.274717** (n=25); tiers: runtime 1.951383 (3F/2NSD), native
  0.984818 (2NSD), end-to-end 1.145484 (2NSD), integrated 1.167976
  (9F/1S/6NSD); domains: G 1.520615, B 1.259645, A 1.167976. FASTER:
  interpreter sum_loop 13.84385 -> 1.42680 ms, S = 9.7027, CI [9.065,
  11.847], p = 0; BigInt factorial 0.00385 -> 0.00140 ms, S = 2.7500, CI
  [2.500, 2.857], p = 0; cross_domain 0.00540 -> 0.00390 ms, S = 1.3846;
  UIR matmul 0.45730 -> 0.40065 ms, S = 1.1414, CI [1.042, 1.274], p =
  8.1e-5; softmax legacy/UIR S = 1.0586 / 1.0712; layernorm legacy/UIR
  1.3900 / 1.4124; rmsnorm legacy/UIR 1.3973 / 1.4067; attention legacy/UIR
  1.5101 / 1.5013. SLOWER (frozen, unresolved):
  `m5.aig_uir.fused_elementwise.64x256_f32` 0.07720 -> 0.09305 ms,
  S = 0.8297, CI [0.748, 0.958], p = 1e-6; its legacy sibling is NSD but
  points slower (0.08980 -> 0.10245 ms, S = 0.8765). A pre-campaign
  interleaved ABBA diagnostic on the identical binary hash (`abba_rowcap4`,
  not protocol evidence) measured fused_elementwise 0.04330/0.04360 ms vs
  m11_rebuild 0.05070/0.05055 ms (S = 1.1709/1.1594 faster), so host noise is
  plausible; the frozen verdict stands and is Iteration 6 priority #1. NSD
  watch items: elem_chain unfused/fused 0.21665 -> 0.24960 / 0.20850 ->
  0.23630 ms (S = 0.8680 / 0.8824, ~13% slower point estimates), float_loop
  JIT S = 0.9704, matmul legacy S = 1.0460, training S = 1.2596, embedding
  S = 1.1508 / 1.1337.
- **BigInt factorial loss resolved by real paired speedup, with reference
  drift disclosed.** m12 1.40 us (block medians 1.5/1.4/1.5/1.4 us) vs fresh
  Python 5.50 us -> S = 3.9286 WIN; m11_rebuild 3.85 us -> S = 1.4286 WIN;
  contrast m12 is 2.75x faster than m11_rebuild. Protocol 11.0's Python
  reference measured 3.50 us; the fresh Python samples drifted to 5.50 us
  (blocks 3.4/5.1/6.5/5.6 us) under host load, so the fresh S = 3.93 is not
  directly comparable to Protocol 11's S = 0.7527. The prior frozen LOSS
  remains history; the paired 2.75x gain is the genuine new evidence.
- **MLP win inflation disclosed.** m12 MLP S = 63.43 (legacy) / 47.12 (UIR)
  is dominated by Python-side contention: Python MLP block medians legacy
  42.81/0.49/25.16/21.92 ms and UIR 23.59/0.72/18.54/32.13 ms, while m12
  is 0.33895/0.32320 ms. It is protocol-valid but not credible as a real
  63x speedup; the code contrast shows MLP S = 1.0143 / 1.0523 NSD.
- Legacy/UIR and unfused/fused pairs on m12: all 9 fingerprints
  bit-identical; UIR/fused faster by point estimate on 7/9 pairs
  (attention -1.0%, elem_chain -5.3%, embedding -3.9%, fused_elementwise
  -9.2%, layernorm -3.0%, MLP -4.6%, softmax -1.3%); matmul +10.3%
  (p=0.0090), rmsnorm +2.7% (p=0.0479).
- **Host-load disclosure**: host remained busy throughout the campaign.
  Block snapshots show Wazi Code (~320-321 CPU-s cumulative), `dotnet`
  34.16 -> 58.31 -> 69.48 -> 83.95 CPU-s (+49.8 CPU-s in ~40 s, ~1.26 busy
  cores), `opencode-cli` 41.75 -> 43.125 CPU-s, Unity ~24-24.8 CPU-s,
  node-gyp ~19.75 CPU-s. Block wall times ~10.2/7.4/8.8/10.1 s, Python child
  times 4.86/2.64/4.80/4.70 s. Raw excursions include Python MLP 0.49-42.81 ms
  blocks and m12 sum_loop interpreter 1.12-2.25 ms vs m11_rebuild
  10.32-20.70 ms. All correctness/fingerprint/training/AOT checks passed;
  strict thresholds were not weakened and no benchmark-specific shortcuts
  were added. The paired contrast is the reliable attribution view; a
  quiet-host larger-block campaign is still required.
- No framework-class comparison (PyTorch/JAX/TensorFlow/Triton/PEFT absent);
  no GPU rows (CUDA toolkit/usable GPU unavailable; OpenCL subset not wired
  into UIR/autograd/training); objective remains far from met.

**Next (Iteration 6 priorities, in order):**
1. Resolve the `fused_elementwise` strict SLOWER verdict and the elem_chain /
   float_loop point slowdowns: run quiet interleaved probes, inspect the UIR
   tensor-entry and typed-plan dispatch path for per-call/allocation
   overhead, fix real regressions with parity tests, and re-verify.
2. Attack the lowest-S matched rows: matmul legacy/UIR (S ~1.62-1.63),
   training step (1.83), elem_chain (2.44/2.61), fused_elementwise legacy
   (2.13), embedding (~2.85). Expand packed GEMM/small-matrix optimization,
   reduce tensor-entry wrapper hops, and tighten training wrappers without
   changing output bits.
3. Continue interpreter/JIT/native performance: sum_loop JIT 1.068 ms,
   float_loop JIT 1.949 ms, AOT e2e 6.835 ms; broaden native backend coverage
   beyond the scalar subset, investigate startup/allocation overheads.
4. Broaden real AI capability gaps: verifiable GPU/OpenCL integration only
   where hardware/tools exist, real framework-class comparisons only where
   ecosystems are installed, native coverage and developer tooling.
5. Run a fresh quiet-host versioned Protocol 13.0 with more ABBA blocks for
   sub-millisecond rows, freeze all Protocol 12.0 artifacts in history, keep
   every earlier frozen artifact byte-identical, and continue the loop.
