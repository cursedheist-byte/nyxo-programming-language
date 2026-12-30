# NYXO — Mission 7 Final Report: Unified Native CPU AI Execution and Frozen Protocol 7.0

**An honest record of what was implemented, measured and audited — and why the world-leading AI-first language, compiler and runtime target is not met**

| Field | Value |
|---|---|
| Repository | `https://github.com/cursedheist-byte/nyxo-programming-language` (branch `main`) |
| Evidence commit | `9e9efa0603a3f8bf2c958bb4bb3d7621e4527c87` — `feat: unify native AI kernels and add frozen Protocol 7.0 campaign` (2026-12-30T02:43:34+05:30; parent `bc0b1dc3b9c85c1ccf662fec0e12e4c80d9374da`) |
| Commit scope | 87 files, +122,034 / −826 lines; code diff restricted to `crates/` + `Cargo.toml` is 14 files, +2,818 / −514 lines |
| Report date | 2026-12-30 |
| Report revision | Added in a **docs-only commit** whose parent is the evidence commit above; the evidence commit `9e9efa0` is the authoritative code + benchmark + reconciled-documentation revision. |
| Current benchmark protocol | **Protocol 7.0** — `benchmarks/ai/benchmark_protocol_m7.json`, 151,537 B, SHA-256 `9c172ea3add5b5ebdf1830e8fac5c1e93fbbb0e7e69588ea54fba11711c6e1ac` |
| Official Protocol 7.0 campaign | 4 blocks × 5 sides = 20/20 child processes exit 0, `2026-12-29T21:02:02.576297+00:00` → `2026-12-29T21:05:06.727424+00:00`; `campaign_run.json` `ok=true`, SHA-256 `5ebb1ae521e6b7b960351a6158e6f079b308fa78c444119a9b842169279ad506` |
| Comparator / audit | `compare_results_m7.py` exit 0 at `2026-12-29T21:05:14+00:00`: **25/25 rows valid, 332/332 row checks, 0 failed, 11/11 global checks, 9/9 protocol-audit checks, `audit_ok=true`**, 46 frozen-history hashes + 15 source hashes + 4 binary hashes verified, decomposition identity within 1e-9 on all 25 rows |
| Primary result (`m7` vs pinned external reference) | **12 WIN / 3 LOSS / 9 STATISTICAL TIE + 1 NYXO-ONLY / 0 INVALID** over 24 matched rows + 1 NYXO-ONLY row; all-tier geomean S = 1.572902 is context only, **not** a cross-tier headline |
| Primary tier geomeans (S) | runtime **0.695734** (n=5; 1W/2L/2T), native **13.962046** (n=2; 2W), integrated **1.666976** (n=16; 9W/0L/7T), end-to-end **0.465432** (n=1; 1L) |
| Workspace tests | **522 passed / 0 failed / 0 ignored** across 73 result lines; `cargo fmt --all -- --check` exit 0; release build exit 0 with 0 errors and 80 pre-existing `nyx_runtime` warnings |
| World-leading target | **NOT MET.** This report records genuine, tested progress and every measured loss, tie, anomaly, missing comparison and unimplemented capability. It is not a completion claim. |

> **Reading rule.** Protocol 7.0 is authoritative only for its own frozen campaign. Protocols 2.5, 3.0, 4.0, 5.0 and 6.0 are preserved historical evidence and are neither rewritten nor silently merged with Protocol 7.0. `S = median(T_ref) / median(T_NYXO)`; `S > 1` means the candidate is faster. Strict verdicts require the ratio direction, a seeded 95% bootstrap confidence interval excluding 1 in the matching direction, and two-sided Mann-Whitney `p < 0.01`; ties are never wins. The 24 matched references are executable **manual CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34** implementations, **not** PyTorch, TensorFlow, JAX or PEFT. No pooled cross-tier headline is produced or used. Five-side contrasts are NYXO-internal engineering attribution and are never counted as matched wins.

## Contents

1. [Executive summary](#1-executive-summary)
2. [Evidence commit, repository state and scope](#2-evidence-commit-repository-state-and-scope)
3. [Hardware, software, toolchain and reference attribution](#3-hardware-software-toolchain-and-reference-attribution)
4. [Architecture: unified execution and Mission 7 implementation](#4-architecture-unified-execution-and-mission-7-implementation)
5. [Native CPU backend truth: calling conventions, register allocation, SIMD and runtime support](#5-native-cpu-backend-truth-calling-conventions-register-allocation-simd-and-runtime-support)
6. [AI capability matrix: implemented, partial and unavailable](#6-ai-capability-matrix-implemented-partial-and-unavailable)
7. [Tests, build and environment checks](#7-tests-build-and-environment-checks)
8. [Protocol 7.0 methodology and integrity controls](#8-protocol-70-methodology-and-integrity-controls)
9. [Protocol 7.0 results](#9-protocol-70-results)
10. [CPU, GPU, training, inference, memory and numerical results](#10-cpu-gpu-training-inference-memory-and-numerical-results)
11. [Security, reliability and integrity](#11-security-reliability-and-integrity)
12. [Limitations, weaknesses and unmet goals](#12-limitations-weaknesses-and-unmet-goals)
13. [Reproduction commands and evidence map](#13-reproduction-commands-and-evidence-map)
14. [Third-party attribution and environment inventory](#14-third-party-attribution-and-environment-inventory)
15. [Appendices: full tables and hashes](#15-appendices-full-tables-and-hashes)
## 1. Executive summary

NYXO did **not** reach the target of being a world-leading AI-first language, compiler and runtime. This report does not claim otherwise. What Mission 7 delivered is a real, tested unification of the fused elementwise CPU execution path, runtime-dispatched AVX1/scalar math and normalization kernels, reduced per-call graph/interpreter overhead, 15 additional workspace tests, and a new frozen five-side Protocol 7.0 campaign with an explicit timing-methodology revision and full independent audit. The measured evidence is narrower than the target: two native JIT scalar rows and nine integrated CPU tensor rows win under strict rules, while the runtime tier still loses overall, the CPU training step loses, there are no GPU/CUDA rows, and no PyTorch, TensorFlow, JAX or PEFT comparison exists on this host.

### 1.1 What actually changed in code

The evidence commit `9e9efa0603a3f8bf2c958bb4bb3d7621e4527c87` contains an 87-file commit (+122,034 / −826), of which the code change under `crates/` plus `Cargo.toml` is **14 files, +2,818 / −514**:

- **One fused-elementwise evaluator.** `nyx_uir::eval::eval_fused` is now the shared evaluator for both UIR and legacy `nyx_aig` (`nyx_aig::exec::eval_fused` delegates through `map_expr`). It borrows contiguous F64/F32 input leaves, widens F32 leaves in 256-element tiles through `vecmath::f32_to_f64` instead of copying whole tensors to F64, reuses thread-local scratch, validates broadcast compatibility before materializing fallback leaves, writes F32/F64 outputs directly and preserved the Mission 7 `ElemExpr` semantics (evaluate in `f64`, round once to the output dtype). **Iteration 3 update:** the evaluator now has a separate all-F32 fast path. Expressions whose operands and result are all F32 and that contain no embedded `Const` execute operation-by-operation in F32 with the same per-op kernels and scalar tail twins as the unfused F32 chain, so fusion is bit-identical to that chain; F64, mixed-dtype and `Const`-bearing expressions keep the f64 single-rounding rule.
- **Runtime-dispatched AVX1 + portable scalar `vecmath`.** New `crates/nyx_tensor/src/vecmath.rs` (1,322 lines) provides unary math (`Neg`, `Abs`, `Sqrt`, `Exp`, `Log`, `Tanh`, `Sigmoid`, `Relu`, `Gelu`, `Silu`), binary math (`Add`, `Sub`, `Mul`, `Div`, `Pow`, `Max`, `Min`), scalar math (`Add`, `Sub`, `Mul`, `Div`, `Pow`), clamp and F32↔F64 conversion. Detection is `is_x86_feature_detected!("avx")` with scalar fallbacks. AVX1 kernels use only AVX1/SSE2/SSE4.x FP and 128-bit integer intrinsics — no AVX2, no FMA and no 256-bit integer intrinsics — because the reference host is an Ivy Bridge i7-3770 (`avx=true`, `avx2=false`, `fma=false`).
- **AVX1/scalar F32 row kernels and F64 routing.** `crates/nyx_tensor/src/cpu.rs` (+524 lines) adds runtime-dispatched row kernels for F32 softmax exp/sum, LayerNorm and RMSNorm. `nn_ops.rs` routes F64 `tanh`, `sigmoid`, `exp` and `silu` through the same `vecmath` kernels, making fused and unfused F64 elementwise chains **bit-identical** on the tested inputs. Embedding borrows native index slices.
- **Lower per-call overhead without skipping validation.** `CompiledGraph` snapshots and validates input specs/statistics at compile time; cached calls check cached specs/stats, while fresh graph-to-UIR calls still validate. The UIR tensor interpreter takes borrowed `&[&Tensor]` operands, and `Graph::validate_device` avoids per-call allocation.
- **15 new tests** (507 → 522): 5 `vecmath` unit tests (ULP bounds, NaN/Inf/signed-zero, tails, panic-before-pointer-access, conversions), 5 `simd_row_kernels.rs` tests, and 5 new `nyx_uir/tests/uir_core.rs` edge/parity tests (broadcast batches over every op, incompatible-broadcast rejection, non-contiguous/offset inputs, edge values/deep-tree fallback, fused-vs-unfused response bit-identity).

No external BLAS, CUDA, ONNX Runtime, Python library or NumPy is called inside any NYXO side of Protocol 7.0. The X86-64 machine code for JIT/AOT rows is generated by NYXO's own MASM emitter and assembled/linked locally.

### 1.2 What Protocol 7.0 measured

The single official Protocol 7.0 campaign ran 4 ABBA-like blocks × 5 sides = 20 fresh child processes, all exit 0. `compare_results_m7.py` independently validated **25/25 rows, 332/332 row checks, 11/11 global checks and 9/9 audit checks (`audit_ok=true`, 0 INVALID)**, re-verified 46 frozen-history hashes, 15 campaign source hashes and 4 release binary hashes, and confirmed the exact decomposition identity on all 25 rows.

**Primary side `m7` (new code + Protocol 7.0 untimed-correctness timing) against the pinned manual CPython/NumPy reference:**

- **12 NYXO WIN, 3 NYXO LOSS, 9 STATISTICAL TIE, 1 NYXO-ONLY, 0 INVALID** across 24 matched rows and 1 NYXO-ONLY standalone-AOT row.
- **By tier (no cross-tier pooled headline):** runtime **0.695734** (n=5; 1W/2L/2T), native **13.962046** (n=2; 2W), end-to-end **0.465432** (n=1; 1L, plus the NYXO-ONLY AOT row), integrated **1.666976** (n=16; 9W/0L/7T).
- **By domain:** unified compiler/runtime G **1.639034** (n=7; 3W/2L/2T + 1 ONLY); ML training B **0.465432** (n=1; 1L); numerical computing A **1.666976** (n=16; 9W/0L/7T).
- **Wins:** JIT `sum_loop` S = **19.2669** (1.64855 vs 31.7625 ms); JIT `float_loop` S = **10.1178** (2.78255 vs 28.1532 ms); fused `elem_chain` S = **1.76719** (0.40935 vs 0.7234 ms, 13/13 checks); legacy/UIR softmax S = **2.38991 / 2.19455**; legacy/UIR LayerNorm S = **5.49894 / 5.48423**; legacy/UIR RMSNorm S = **3.29257 / 3.22037**; legacy/UIR attention S = **1.56608 / 1.295**; UIR `fused_elementwise` S = **1.30533**.
- **Strict losses (all disclosed):** UIR interpreter `sum_loop` S = **0.391948** (70.7666 vs 27.7369 ms, CI [0.336062, 0.448309], p=0); BigInt factorial-50 interpreter S = **0.242268** (0.0291 vs 0.00705 ms, CI [0.188356, 0.5301], p=0); CPU training step S = **0.465432** (0.23215 vs 0.10805 ms, CI [0.344218, 0.515098], p=0; `lowered_to_uir=false`).
- **Ties (never counted as wins):** cross-domain scalar/tensor mix 0.995475; unfused `elem_chain` 0.975839; legacy/UIR matmul 0.663074 / 1.02329; legacy/UIR MLP 1.81117 / 0.509759; legacy/UIR embedding 1.42298 / 0.942486; legacy fused-elementwise 0.95312.
- **NYXO-ONLY standalone AOT** `sum_loop` (120 fresh subprocess launches, 9/9 checks): median **7.7329 ms**, mean 8.05315, std 2.16976, min 5.4513, max 17.1817, bootstrap CI [7.2563, 8.2308]; output `20000100000`; 9 AOT instructions. It is never counted as a win or loss.

**Five-side attribution (internal engineering contrasts only, never matched verdicts):**

- `total` (`m7` vs `m6_frozen`): 16 FASTER / 3 SLOWER / 6 NSD, geomean S = **2.223529**. The size of this number is driven substantially by the disclosed timing-methodology change and must not be presented as pure code speedup.
- `code_new_method` (`m7` vs `m7_baseline`, code effect under Protocol 7.0 timing): **12F / 4S / 9NSD**, geomean **1.410204**.
- `code_old_method` (`oldmethod` vs `m6_frozen`, code effect under Protocol 6.0 timing): **15F / 0S / 10NSD**, geomean **1.559890**.
- `method_new_code` (`m7` vs `oldmethod`): **10F / 8S / 7NSD**, geomean **1.425439**; `method_old_code` (`m7_baseline` vs `m6_frozen`): **11F / 2S / 12NSD**, geomean **1.576743**.
- **Effect decomposition holds exactly** (`total = code(new method) × method(old code) = code(old method) × method(new code)`) on all 25 rows within 1e-9. All 36 internal pair rows (4 sides × 9 pairs) have **bit-identical fingerprints**. On `m7`, fused `elem_chain` is **52.451% faster** than unfused (p=0); AIG legacy→UIR is faster on 4 pairs (MLP −19.562%, softmax −5.957%, LayerNorm −5.532%, fused-elementwise −0.641%) and slower on 4 (matmul +15.694%, embedding +40.731%, RMSNorm +1.858%, attention +5.054%).

**Before/after context (cross-campaign movement is descriptive only because host/load and reference timings moved):** under the frozen historical Protocol 6.0, fused `elem_chain` was a loss (S = 0.692961) and unfused was a loss (S = 0.482950), both AIG matmuls were losses (0.672090 / 0.586692), training was a tie (1.062716), and the runtime tier geomean was 0.548002. Under Protocol 7.0 these become a fused `elem_chain` win (1.76719), an unfused tie (0.975839), two matmul ties, a training loss, and a runtime geomean of 0.695734. The controlled within-campaign code attribution is the 2×2 contrast above, not the cross-campaign delta.

### 1.3 What is still missing — the target is unmet

The following are disqualifying gaps for any “world-leading” claim and are documented in detail in sections 5, 6, 10 and 12:

- **No deep-learning framework comparison exists.** PyTorch, TensorFlow, JAX, PEFT, Transformers, FAISS, hnswlib, LangChain, llama.cpp, CuPy and PyOpenCL are not installed offline. The 24 matched references are manual NumPy/OpenBLAS/CPython implementations. Wins against manual NumPy loops or NumPy kernels are not wins against PyTorch-class compilers, autograd or libraries.
- **No usable GPU execution for AI training or UIR.** CUDA is not compiled and the only GPU is a GeForce GT 730 (compute capability 2.1, OpenCL 1.1, 2 compute units, 4 GiB). OpenCL 1.1 exists for raw F32 inference tensors and an explicit F32 graph subset only; it is not wired into UIR, autograd, training, or `nyxo.ai`. Protocol 7.0 has **zero GPU rows** and no CUDA rows.
- **The runtime tier still loses overall** (geomean 0.695734): the UIR scalar interpreter is 2.55× slower than CPython on `sum_loop`, and BigInt factorial-50 is 4.13× slower. The CPU training step is 2.15× slower than the reference, and `nyxo.ai` / training do not lower to UIR (`lowered_to_uir=false`).
- **The native CPU backend is partial by design.** UIR JIT/AOT cover only the strict scalar subset; AOT/JIT emit **stack-slot SSA with no register allocator**, not a general optimizing compiler. BigInt, strings beyond constant `Print`, containers, closures, exceptions, general I/O, tensors and non-scalar parameters are rejected by UIR AOT/JIT and remain in the Rust interpreter/VM or separate `nyx_tensor` kernels. The legacy C AOT path cannot be exercised on PATH because no C compiler is available (`native_aot.available=false`).
- **AI capabilities are tested subsets, not production parity.** Weight-only INT8/INT4 quantisation (no activation quantisation or quantised training), a CPU online-softmax attention (explicitly **not FlashAttention**), partial GGUF/ONNX/Hugging Face support, LoRA but no PEFT/QLoRA tooling, no distributed/multi-GPU training, no serving daemon, no hosted LLM API test, no external vector DB adapters, no Parquet/Arrow/DuckDB, no full codec/ASR/TTS support.
- **The measurement host was heavily contended** (Unity, Wazi Code, Blender installer, Chrome; no pinning). Block elapsed times ranged from 117.5 s to 15.8 s. The preserved `m6_frozen` binary re-scored **2W/15L/7T + 1 ONLY** versus the historical Protocol 6.0 campaign’s **6W/12L/6T + 1 ONLY**, and the JIT methodology contrast is anomalous (new timing measured slower on JIT scalar rows despite less work inside the timed closure). These are disclosed, not hidden.
- **Product/ecosystem gaps:** no Windows installer/archive, unresolved licence, website still shows Protocol 6.0 (not republished), no live VS Code GUI test, no target/package/LSP, `@web`/`@database` directives unimplemented, no cross-platform verification, no formal proof or full security audit, 80 pre-existing `nyx_runtime` compiler warnings.

**Bottom line.** Mission 7 converts the fused elementwise path into a shared, vector-dispatched, bit-identical CPU evaluator and adds real row-kernel and caching gains; Protocol 7.0 measures those gains honestly with a five-side control. NYXO still loses on the runtime tier and training, has no GPU AI training, no framework-class baselines and no general native compiler. The world-leading target remains **unmet**.
## 2. Evidence commit, repository state and scope

### 2.1 Exact revision

The authoritative code, tests, documentation and Protocol 7.0 benchmark evidence are in commit:

```text
9e9efa0603a3f8bf2c958bb4bb3d7621e4527c87
feat: unify native AI kernels and add frozen Protocol 7.0 campaign
date: 2026-12-30T02:43:34+05:30
parent: bc0b1dc3b9c85c1ccf662fec0e12e4c80d9374da
branch: main
remote: https://github.com/cursedheist-byte/nyxo-programming-language.git
```

Verified with `git show -s --format='commit=%H%nparent=%P%ndate=%ad%nsubject=%s' --date=iso-strict 9e9efa0`. The evidence commit was pushed to `origin/main`, and `git ls-remote origin refs/heads/main` matched `HEAD` at the time of the campaign and final verification.

**This report is added in a separate docs-only commit whose parent is `9e9efa0603a3f8bf2c958bb4bb3d7621e4527c87`.** No code, benchmark source, raw data or frozen artifact is changed in that docs-only commit. The parent commit, not the report commit, is the authoritative evidence revision to cite for every measurement in this report.

### 2.2 Commit scope

`git show --shortstat 9e9efa0` reports **87 files changed, +122,034 / −826 lines**. The change is broad because the new frozen Protocol 7.0 campaign adds its harness sources, raw per-repetition outputs, manifests, comparison artifacts and narrative. The code change alone, restricted to `crates/` plus `Cargo.toml`, is **14 files, +2,818 / −514 lines**:

| Code file | Diff | Role |
|---|---:|---|
| `crates/nyx_tensor/src/vecmath.rs` | +1,322 | New runtime-dispatched AVX1/scalar F64/F32 math kernels |
| `crates/nyx_tensor/src/cpu.rs` | +524 | AVX1/scalar F32 softmax/LayerNorm/RMSNorm row kernels, thread-pool use |
| `crates/nyx_uir/src/eval.rs` | +271 / −189 | Shared fused-elementwise evaluator over typed borrowed leaves |
| `crates/nyx_uir/tests/uir_core.rs` | +352 / −1 | New fused-evaluator edge/parity tests |
| `crates/nyx_tensor/tests/simd_row_kernels.rs` | +181 | New softmax/LayerNorm/RMSNorm row-kernel tests |
| `crates/nyx_tensor/src/nn_ops.rs` | 200 changed lines | F64 elementwise routing to `vecmath`, native index borrowing |
| `crates/nyx_aig/src/exec.rs` | 159 changed lines | Legacy fused-elementwise delegation and compiled-path changes |
| `crates/nyx_aig/src/uir_bridge.rs` | 66 changed lines | Bridge/caching integration |
| `crates/nyx_uir/src/interp.rs` | 36 changed lines | Borrowed tensor operands |
| `crates/nyx_aig/src/plan.rs` | 18 changed lines | Mapping/plan adjustment |
| `crates/nyx_aig/src/ir.rs` | 8 changed lines | IR support for the delegation path |
| `crates/nyx_uir/src/opt.rs` | 3 changed lines | Fused-elementwise routing/optimizer adjustment |
| `crates/nyx_tensor/src/lib.rs` | +1 | Export of the `vecmath` module |
| `Cargo.toml` | +1 | Workspace member for `benchmarks/ai/harness_m7` |

All other files in the 87-file commit are the frozen Protocol 7.0 benchmark evidence and reconciled documentation (`benchmarks/ai/*_m7*`, `benchmarks/ai/harness_m7/`, `benchmarks/ai/results/raw_m7/`, `docs/adr/0029-*`, `docs/ai/*`, `README.md`, `PROJECT_COMPLETION.md`, `docs/NYXO_AUTONOMOUS_MISSION_STATE.md`). The exact artifact and source hashes are in section 15.

### 2.3 Frozen history and working-tree state

- Protocols **2.5, 3.0, 4.0, 5.0 and 6.0** and their raw data, comparisons, manifests, scorecards, audits, harness sources and reports were **not modified**. The comparator re-verified all **46** pinned historical file hashes and the immutability of all five historical protocol files; the full hash table is in section 15.11.
- Protocol 6.0's frozen sources — `benchmarks/ai/harness/`, `compare_results_m6.py`, `run_campaign_m6.py`, `python_baseline_m5.py`, `benchmark_protocol_m6.json`, `results/raw_m6/*`, `mission6_manifest.json`, `MISSION_6_SCORECARD.md` — were preserved byte-for-byte.
- Protocol 7.0 used new versioned files: `benchmark_protocol_m7.json`, `AI_BENCHMARK_PROTOCOL_7.md`, `harness_m7/`, `run_campaign_m7.py`, `compare_results_m7.py`, `results/raw_m7/`, `results/comparison_m7.{json,md}`, `results/methodology_audit_m7.json`, `mission7_manifest.json`, `MISSION_7_SCORECARD.md`.
- At the evidence commit, `git status --short` showed only the four pre-existing untracked paths that were intentionally left untouched: `benchmarks/python/`, `benchmarks/rust/`, `handoff.md`, `rustup-init.sh`. They are not part of the commit and were not deleted or edited.
- The frozen historical release `release/nyxo.exe` (14,569,919 B, SHA-256 `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13`) is untouched. Mission 7 built new release binaries under the external target directory `E:/nyxo-target`; those hashes are in section 15.12.
- The static website under `website/` remains the **Protocol 6.0** build and was not republished for Protocol 7.0. It is historical presentation, not current evidence.

### 2.4 What this evidence does and does not establish

**Established by executed tests and the audited campaign:** the 14-file code change compiles and passes the 522-test workspace suite; the shared evaluator preserves bit-identical internal pair outputs; the AVX1/scalar kernels pass unit and row-kernel tests; the 25-row Protocol 7.0 matrix passes 332/332 correctness/consistency checks, 11/11 global checks and 9/9 protocol-audit checks with zero invalid rows; the primary side's strict verdicts, statistics, hashes and five-side decomposition are reproducible from the frozen raw files.

**Not established:** parity with PyTorch/TensorFlow/JAX/PEFT or any unavailable framework; GPU AI training or CUDA execution; general native compilation beyond the strict scalar subset; UIR lowering of `nyxo.ai` training; production readiness, Windows packaging, licence clarity, or the target of being a world-leading AI-first language/compiler/runtime. Those gaps are enumerated in sections 6, 10 and 12.
## 3. Hardware, software, toolchain and reference attribution

All Protocol 7.0 measurements, tests and builds were produced on one physical, shared, offline Windows workstation. Nothing in this report was measured on a different machine, in a VM, in CI, on a GPU, or with a cloud provider. This section records the environment conditions that bound the claims; section 14 gives the wider third-party inventory.

### 3.1 Reference host

| Item | Recorded value | Consequence for the evidence |
|---|---|---|
| Host type | Single physical Windows workstation, shared interactive load; no CPU pinning, no priority elevation, no VM isolation | Background processes are a real confounder; disclosed and audited but not eliminated |
| OS | Microsoft Windows 10 Pro 10.0.19045, `x86_64` | Native x86-64 Windows ABI only; no Linux, macOS or ARM verification |
| CPU | Intel Core i7-3770 at 3.40 GHz, 4 physical cores / 8 logical CPUs | 8 logical CPUs exposed to both sides; scalar loops are single-threaded |
| CPU features | SSE2, SSE4.1, SSE4.2 and AVX present; **AVX2 absent, FMA absent, NEON absent** | Runtime dispatch selects the AVX1/scalar paths; AVX2, AVX-512, FMA and NEON paths cannot be exercised here |
| RAM | 17,133,076,480 B (about 15.96 GiB) | No memory-pressure or large-model test |
| GPU | NVIDIA GeForce GT 730, 4,294,967,296 B (4096 MiB) global memory, compute capability 2.1, 2 compute units, 1400 MHz max clock, 1024 max work-group, 49,152 B local memory | Too old for any usable CUDA tensor backend here; OpenCL 1.1 inference only |
| GPU software | Driver 391.35; platform `NVIDIA CUDA (OpenCL 1.2 CUDA 9.1.84)`; device `OpenCL 1.1 CUDA`, OpenCL C 1.1 | The only local accelerator path is the separate OpenCL 1.1 inference implementation |
| CUDA status | `cuda.available=false`, `driver_loaded=true`, driver version 9.1, one device detected; **no CUDA kernels compiled**, no CUDA toolkit or `nvcc` | Zero CUDA measurement or capability is claimed |
| OpenCL CPU device | `Intel(R) Core(TM) i7-3770 CPU @ 3.40GHz [Intel(R) OpenCL]` is explicitly excluded as a GPU device | GPU rows, historical or otherwise, never execute on the CPU OpenCL runtime |
| Measurement isolation | Top CPU-consuming processes snapshotted before each block into `campaign_run.json`; no process killed, no affinity set | Unity, Wazi Code, Blender installer and Chrome were present during the official campaign (section 9 and appendix 15.10) |
| Counters | No energy counters, no GPU performance counters, no hardware performance-counter suite | No energy, power, thermal or detailed hardware-counter claims |

### 3.2 Compiler and native toolchain

| Tool | Version / setting | Use |
|---|---|---|
| Rust compiler | `rustc 1.101.0 (4fe83d837, 2026-12-22)`, LLVM 23.1.8 | Builds all NYXO crates and both NYXO harnesses |
| Cargo | `cargo 1.101.0 (6b5fa4792, 2026-12-16)` | Offline workspace build with `-j 1` |
| Target | `x86_64-pc-windows-gnu` | GNU ABI Windows target; no MSVC C compiler needed for Rust |
| Release profile | `opt-level=3`, `lto="thin"`, `codegen-units=1`, debug assertions off, overflow checks off | Same workspace profile for all compared NYXO binaries |
| Build environment | `CARGO_TARGET_DIR=E:/nyxo-target` (external target directory), `--offline`, no `RUSTFLAGS` | No source-tree binary pollution; no network dependency; building is deterministic w.r.t. checked-in lockfile |
| MASM assembler | `ml64.exe`, MSVC 14.51.36231 (Windows x64) | Assembles UIR-emitted MASM for AOT executables and JIT DLLs |
| Linker / CRT | GNU `ld` from the rustup `x86_64-pc-windows-gnu` self-contained toolchain; MinGW-w64 CRT import libraries | Links AOT executables and export-only JIT DLLs; no C compiler and no external BLAS/CUDA library is linked into NYXO |
| JIT loading | JIT DLLs linked with `ld -m i386pep --dll --entry 0 --export-all-symbols`, loaded through `LoadLibraryA`/`GetProcAddress` (`uir_jit_entry`) | Generated x86-64 code executes in-process; JIT compile/link time is excluded by warm-up |
| C/C++ compiler | Not present on `PATH`; `nyxo doctor` reports `native_aot.available=false`, `compiler=null` | Legacy C-transpiling AOT and `nyxo deploy --aot` cannot be exercised on this host; UIR/MASM AOT is the exercised AOT path |
| Python reference interpreter | CPython 3.14.7 at `C:\Users\hp\AppData\Local\Python\pythoncore-3.14-64\python.exe`, default build, bytecode caches warmed, no `-O` | Generates and runs the pinned external reference rows |
| Python numeric stack | NumPy 2.5.2 with `scipy-openblas 0.3.34.0.0` (OpenBLAS 0.3.34.0.0, `USE64BITINT DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=24`) | Vectorised reference arithmetic and SGEMM; CPU only |
| Environment hygiene | NYXO children: `PYTHONUTF8=1`; `NYXO_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `RUSTFLAGS`, `RAYON_NUM_THREADS` removed. Python child: `PYTHONUTF8=1`, `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8` | NYXO auto-selects 8 threads; Python/OpenBLAS explicitly gets 8; no hidden tuning variable differs between blocks |

The absence of a C/C++ compiler is not a detail hidden behind the word “native”: NYXO's exercised native code generation is its own typed-SSA UIR path lowered to MASM and assembled/linked by `ml64` and GNU `ld`. The separate, older C-transpiling AOT path exists in `crates/nyx_runtime/src/aot.rs`, but it is not available on this host and none of the Protocol 7.0 results depend on it. Likewise, `ml64` and `ld` are build/compile-time tools, not runtime dependencies of the measured in-process kernels; the AOT row is a standalone executable launched once per sample, with compilation excluded.

### 3.3 External reference and what it is not

The external comparison in Protocol 7.0 is the **pinned, unchanged `benchmarks/ai/python_baseline_m5.py`** generator, executed fresh in every block. It contains independent manual CPython 3.14.7 loops and manual NumPy 2.5.2 implementations. The 24 matched rows therefore compare NYXO with executable CPython/NumPy/OpenBLAS code on identical inputs, shapes, dtypes and algorithm definitions on the same host.

This is deliberately **not** a PyTorch, TensorFlow, JAX, PEFT, Transformers, ONNX Runtime, FAISS, hnswlib, LangChain or llama.cpp comparison. Those frameworks are absent offline, and no framework result is simulated or inferred from a manual NumPy approximation. Manual NumPy implementations are the full extent of the matched external reference; wins against them are reported as wins against manual NumPy loops/kernels only. The reference generator is intentionally unchanged from Protocol 5.0/6.0, so its internal O(1) `assert out.size == numel` remains inside the timed callable on AIG rows; that constant overhead is disclosed and identically present in the historical and current campaigns. Other installed packages (ONNX Runtime 1.30.0, pandas 3.0.5, Pillow 12.3.0, OpenCV 5.0.0, ffmpeg 9.0.1, RapidOCR 1.2.3) are not used by Protocol 7.0; ONNX Runtime, pandas and Pillow appear only in clearly labelled historical protocols.

### 3.4 Shared-host conditions observed during the campaign

`campaign_run.json` and the per-block snapshots in appendix 15.10 show the host was not idle. Block elapsed times were 117.519 s, 27.247 s, 20.281 s and 15.825 s for blocks 1–4, a 7.4× spread. Top-process snapshots list Unity (PID 4784), Wazi Code (PID 6748), Blender 3.6 LTS Installer (PID 9732) and multiple Chrome processes, among others. No process was suspended and no CPU affinity was set. The block order was reversed/interleaved to reduce drift, pooled medians and nonparametric tests were used, and every raw sample is preserved. These mitigations do not make contention disappear: the preserved `m6_frozen` binary's different re-score, the JIT methodology contrast anomaly and several wide confidence intervals are direct evidence of remaining run/context noise (section 9 and section 12).
## 4. Architecture: unified execution and Mission 7 implementation

### 4.1 Execution paths and what “native” means here

NYXO is a multi-tier system, not one monolithic compiler. The honest description separates five execution categories; only the first two are native machine code executed by NYXO's engine, and only the first emits x86-64 generated by NYXO itself.

| Category | Where it is used | What actually executes | What it is not |
|---|---|---|---|
| **A. NYXO-generated x86-64 machine code** | UIR standalone AOT (`asm_x64.rs`, MASM/COFF + GNU `ld`); UIR tiered JIT (`nyx_uir::jit`, MASM → DLL → `LoadLibraryA`); legacy Tier 3 JIT (`nyx_runtime::jit`) for hot pure-integer functions | NYXO emits assembly for a strict scalar subset and calls the local assembler/linker; the resulting CPU instructions run directly | It is **not** a C compiler, not LLVM, not a general native compiler, and not available for arbitrary NYXO code |
| **B. Rust-compiled native CPU kernels** | `nyx_tensor` tensor ops, `vecmath` AVX1/scalar math, F32 row kernels, packed-B GEMM, reductions, embedding, etc. | Machine code compiled by `rustc` into the NYXO binary, with runtime CPUID dispatch inside the kernel library | It is **not** NYXO source lowered to native code; it is a native Rust tensor runtime called through UIR/AIG interpreter dispatch |
| **C. Interpreter / bytecode fallback** | UIR SSA interpreter (`nyx_uir::interp`); legacy tree-walk Tier 0, bytecode VM Tier 1, integer-specialised Tier 2; BigInt; general language values; autograd, `nyx_nn`, `nyxo.ai` training | Rust interpretation over verified UIR or legacy bytecode/tree values | It is **not** native code; the runtime and training rows in Protocol 7.0 are interpreter/runtime rows and are labelled as such |
| **D. OpenCL 1.1 GPU execution** | `nyx_tensor::gpu`; explicit F32 subset in `nyx_aig::gpu` | OpenCL C 1.1 kernels compiled at runtime for the GT 730 and launched on the GPU | It is **not** CUDA, not UIR, not autograd/training, not wired into `nyxo.ai`; Protocol 7.0 has no GPU rows |
| **E. External reference** | Only the `python_m5` side of Protocol 7.0 | CPython 3.14.7 + NumPy 2.5.2 + OpenBLAS 0.3.34 on the same host/inputs | No external framework is called inside any NYXO side |

No NYXO side of Protocol 7.0 calls BLAS, CUDA, ONNX Runtime, NumPy or any Python library. The Python process exists only on the reference side. NYXO's AOT/JIT paths call the local OS loader, MASM, `ld` and CRT during compilation/launch as disclosed; the AOT row's measured operation is the whole standalone subprocess launch, not an in-process kernel.

### 4.2 End-to-end compiler and runtime layout

The source-to-execution paths available in the evidence commit are:

```text
NYXO source (.nyx)
  -> nyx_frontend: source loader, lexer, parser, AST, diagnostics
  -> legacy runtime (nyx_runtime):
       Tier 0 tree-walking interpreter
       Tier 1 bytecode VM
       Tier 2 integer-specialised execution
       Tier 3 legacy x86-64 JIT for hot pure-integer functions
       stdlib, classes, exceptions, containers, BigInt, I/O, nyxo.ai bindings
  -> typed-SSA compiler/runtime (nyx_uir):
       typed UIR (general values + tensor values with dtype/shape/layout/device/ownership/quantisation metadata)
       verifier (SSA, CFG, types, shapes, effects, ownership, device)
       reference evaluator and SSA interpreter
       shared scalar/tensor/cross-domain optimiser + memory plan
       strategy engine and coverage
       UIR standalone x86-64 MASM AOT backend
       UIR tiered x86-64 JIT (profile, guards, deopt, bounded cache, interpreter fallback)
       legacy-IR -> UIR bridge; nyx_aig -> UIR bridge
  -> AI graph/tensor stack:
       nyx_aig graph IR, optimiser, CompiledGraph (legacy executor + AIG->UIR path)
       nyx_tensor CPU/OpenCL tensor runtime
       nyx_autograd reverse-mode tape
       nyx_nn layers, losses, optimisers, Trainer, CausalLM, quantisation, formats
       nyxo.ai high-level runtime builtins (runs on the interpreter/VM, not UIR/AOT)
```

The UIR optimiser performs scalar CSE/folding/DCE/branch simplification, tensor constant folding, view simplification, device-transfer elimination, a broadcast-aware elementwise fusion cost check (it declines fusion when a leaf needs multi-dimensional broadcasting and keeps same-shape/scalar-broadcast fusion), and liveness-based memory-slot reuse with peak accounting. Fusion is deliberately limited to F64-only single-use producer/consumer chains; F32 elementwise chains are not fused, to preserve the documented rounding points. The memory planner and broadcast-cost model have dedicated tests; in the measured Protocol 7.0 fused row the planner reports no slot reuse, so no memory saving is claimed (section 10).

The legacy Tier 3 JIT and the UIR JIT are separate mechanisms. Legacy Tier 3 compiles only pure-integer loop/function subsets to x86-64 and deoptimises on overflow, division by zero, range guard failure or unsupported value flow by replaying the call in the bytecode VM. The UIR tiered JIT operates on verified scalar UIR functions, profiles calls, compiles at `hot_threshold=1`, checks argument guards, deoptimises/invalidates on guard mismatch, keeps a bounded code cache (doctor reports 8,388,608 bytes; UIR config maximum 16 entries) and falls back to the interpreter on compile failure or eviction. The Protocol 7.0 native rows use the **UIR tiered JIT**, not the legacy Tier 3 JIT.

### 4.3 Mission 7 code changes

The code change in evidence commit `9e9efa0` is confined to 14 files under `crates/` plus `Cargo.toml` (+2,818 / −514 lines). It makes five focused changes, all tested.

#### 4.3.1 One shared fused-elementwise evaluator

`nyx_uir::eval::eval_fused` is now the single implementation for UIR `FusedElementwise` and legacy `nyx_aig` fused elementwise. `nyx_aig::exec::eval_fused` delegates by mapping the AIG expression into UIR's expression form (`map_expr`, crate-visible). The shared evaluator:

- accepts **typed input leaves** and borrows contiguous F64 and F32 input storage directly;
- converts F32 leaves to F64 in **256-element tiles** through `vecmath::f32_to_f64` instead of copying each whole F32 tensor into a fresh `Vec<f64>`;
- reuses thread-local scratch buffers for leaf materialisation and intermediates;
- validates broadcast compatibility **before** materialising fallback leaves, so incompatible or multi-dimensional broadcast cases fail cleanly and do not allocate wasted tiles;
- writes F32 or F64 outputs directly;
- keeps a general f64-tree and strided/non-contiguous fallback for shapes/forms the fast slot path does not cover;
- at Mission 7/Protocol 7 time, preserved the documented `ElemExpr` contract: the expression tree is evaluated in `f64`, then rounded **once** to the output dtype. The legacy AIG evaluator therefore kept its semantics while sharing the faster engine. **Iteration 3 update:** all-F32 expressions without embedded `Const` now take a separate all-F32 pass evaluator that performs every operation in F32 with the same kernels as the unfused F32 operators (bit-identical to the unfused F32 chain); all other expressions retain the f64 single-rounding path documented here.

The evaluator batches broadcast leaves over the supported operations (tested across every unary/binary/scalar operation), supports zero-length/tail cases, and produces bit-identical F64 results between fused and unfused chains on tested inputs. Its slot opcode set is built from `vecmath` operations, not from benchmark-specific cases.

#### 4.3.2 Runtime-dispatched AVX1 + scalar `vecmath`

`crates/nyx_tensor/src/vecmath.rs` (1,322 lines) is a new contiguous-slice math library used by the fused evaluator and direct tensor ops. It provides:

- unary: `Neg`, `Abs`, `Sqrt`, `Exp`, `Log`, `Tanh`, `Sigmoid`, `Relu`, `Gelu`, `Silu`;
- binary: `Add`, `Sub`, `Mul`, `Div`, `Pow`, `Max`, `Min`;
- scalar: `Add`, `Sub`, `Mul`, `Div`, `Pow`;
- `clamp`, plus F32↔F64 conversion helpers.

Every public operation chooses at runtime between an AVX1 path and a portable scalar path using `is_x86_feature_detected!("avx")`; non-x86 or no-AVX machines take the scalar path. The AVX1 kernels deliberately use only AVX1/SSE2/SSE4.x floating-point and 128-bit integer intrinsics (no AVX2, no FMA, no 256-bit integer intrinsics) because the reference i7-3770 supports AVX1 but not AVX2/FMA. No floating-point contraction is enabled, so multiply/add order matches the scalar evaluation order. Dedicated handling covers NaN and signed zero: scalar `max_num`/`min_num` semantics, AVX unordered-lane fallback, and clamp ordering. `exp`/`tanh` use a Cody-Waite range reduction with degree-13 Taylor polynomial; `tanh` uses an `expm1` form to avoid cancellation near zero. Unit tests compare AVX1 and scalar kernels on dense grids and edge values with explicit ULP bounds (`Exp`/`Tanh` 4 ULP, `Sigmoid` 6 ULP, `Silu` 16 ULP in the committed test; the implementation comments note tighter typical bounds), test every tail length, cover binary/scalar/clamp, test conversion bit-exactness for finite/special values, and verify short slices panic **before** any pointer access. These are ordinary correctness guards, not performance changes.

#### 4.3.3 F64 tensor routing, F32 row kernels and embedding

`crates/nyx_tensor/src/nn_ops.rs` routes F64 tensor `exp`, `tanh`, `sigmoid` and `silu` through the same `vecmath` kernels, so fused and unfused F64 elementwise chains are bit-identical on the parity test (for example `tanh`/`sigmoid` chains in the UIR test). `crates/nyx_tensor/src/cpu.rs` (+524 lines) adds runtime-dispatched AVX1/scalar **row** kernels for F32 softmax exp/sum, LayerNorm and RMSNorm; LayerNorm/RMSNorm accumulate in F64 and compare against F64 references in the tests. Embedding gathers borrow native I64/I32 index slices instead of allocating converted index vectors. Existing packed-B GEMM microkernels, blocked transpose/gather, scratch pooling and the persistent spin-then-park CPU thread pool are unchanged in architecture; they are reused by the same executor.

#### 4.3.4 Lower per-call overhead without skipping validation

The compiled AIG/UIR path was spending measurable time cloning tensor structs and re-validating immutable graph metadata on every call. Mission 7:

- snapshots and validates input specifications/statistics at `CompiledGraph::compile` time; cached calls check the cached specs and statistics, while fresh `run_graph_via_uir*` calls still compile/validate through the graph-to-UIR path;
- makes `Graph::validate_device` allocation-free per call and `run_backend` invokes it; `CompiledGraph` caches `exec_stats` and reports cached statistics via `last_stats`;
- changes the UIR tensor interpreter instruction path to borrow tensor operands (`&[&Tensor]`) rather than cloning tensor handles per operand (`execute_tensor_inst`).

The invariant is that a graph compiled once cannot silently change accepted input shapes/dtypes/devices: the cached-spec check rejects mismatches, and fresh calls always validate. Tests cover backend/guard/deopt/fallback behavior and fresh-versus-cached paths; the bridge tests continue to verify legacy/UIR bit-identical outputs.

#### 4.3.5 Tests added

The commit adds 15 tests (workspace total 507 → 522):

- 5 `nyx_tensor` `vecmath` unit tests: dense-grid ULP bounds; all tail lengths; binary/scalar/clamp parity; short-slice panic before pointer access; bit-exact conversions.
- 5 `nyx_tensor` row-kernel tests (`tests/simd_row_kernels.rs`): softmax exp rows, extreme non-positive softmax stability, LayerNorm vs F64 reference, RMSNorm vs F64 reference, zero/constant-input norms.
- 5 new `nyx_uir` edge/parity tests in `tests/uir_core.rs`: broadcast batches over every operation, incompatible-broadcast rejection, non-contiguous/offset inputs, edge values plus deep-tree fallback, and fused-vs-unfused F64 bit-identity.

### 4.4 Architectural decisions, rejected alternatives and revisit criteria

ADR-0029 records the decision and the rejected alternatives:

- **Reusing the Protocol 6.0 harness was rejected** because its sources are hash-pinned by frozen evidence and its in-closure validation would confound code changes with harness overhead. Protocol 7.0 therefore introduces a separate `harness_m7` and a five-side 2×2 control rather than rewriting history.
- **A single pooled cross-tier speedup was rejected** as scientifically invalid; verdicts and geomeans are per tier and per domain, and the all-tier geomean is context only.
- **Claiming CUDA or GPU training was rejected**; no CUDA compiler or usable CUDA GPU exists and OpenCL remains inference-only outside UIR/autograd/training.
- **Keeping two fused evaluators or calling an external BLAS was rejected**; the shared evaluator has no external math dependency and preserves the existing expression semantics.

The decision should be revisited when a CUDA toolkit and modern GPU are available, when PyTorch/JAX/TensorFlow references can be installed for independent comparisons, when `nyxo.ai` training lowers to UIR/native code, and when measurements can run on a pinned/isolated host to resolve the JIT methodology anomaly. Until then, this report's claims are bounded to the tested CPU paths and manual NumPy/CPython reference.
## 5. Native CPU backend truth: calling conventions, register allocation, SIMD and runtime support

### 5.1 Generated native code: calling conventions and the register-allocation gap

NYXO's UIR native backend (`crates/nyx_uir/src/asm_x64.rs`, `jit.rs`) is a correctness-first scalar backend, not an optimizing register-allocating compiler.

- **Calling convention between generated UIR functions (private ABI):** `rcx` points to an array of 64-bit argument slots; `rdx` points to a 64-bit return slot; `eax` carries the trap status (`0` on success, non-zero on a runtime trap). The JIT entry wrapper has the C-visible signature `int64_t uir_jit_entry(int64_t argc, const int64_t* argv, int64_t* out)` and marshals into that private ABI. A standalone AOT executable enters generated code through the linked MinGW CRT startup path.
- **Values live in fixed stack slots — “stack-slot SSA”.** Parameters, locals, temporaries and phi copies are assigned stack offsets. Phi nodes are destroyed with parallel edge copies through dedicated temporary slots to avoid clobbering sources before all copies complete. The assembler source states explicitly that this “favours correctness and small code size over register allocation.”
- **There is no register allocator, no instruction scheduler, no loop vectorizer and no auto-vectorization in the UIR AOT/JIT backend.** Allocating registers across live ranges, spilling, coalescing and loop-level optimization are not implemented. The only native vectorization in NYXO is the hand-written `vecmath`/CPU kernel library compiled by `rustc` (category B in section 4), not generated by UIR.
- **The legacy Tier 3 JIT (`crates/nyx_runtime/src/jit.rs`) is a separate pure-integer emitter**, also not a general optimizing compiler. Its generated entry follows the Microsoft x64 ABI: `rcx` points at argument words, `rdx` at the result slot, `r8` is the current call depth and `r9` the interpreter recursion limit; it returns `0` for success, `1` for a bailout/deopt and `2` for recursion-limit exceeded. Its stack-slot locals/temporaries are fixed offsets, and its generated pages are written read-write, flushed, then changed to execute-read (`VirtualAlloc`/`VirtualProtect`), with a bounded code cache. It handles only pure-integer functions above the hot threshold (64 calls), with overflow/divisor/range guards and deoptimisation back to the Tier 1 bytecode VM. The Protocol 7.0 JIT rows exercise the UIR tiered JIT, not this legacy emitter.

### 5.2 UIR JIT and AOT: what is supported and what is rejected

**UIR standalone AOT** emits Microsoft MASM, assembles with `ml64`, and links a standalone x86-64 console executable against the MinGW-w64 CRT with GNU `ld`. **UIR tiered JIT** emits MASM, assembles/links an export-only DLL, and loads it with `LoadLibraryA`/`GetProcAddress`. Both are real native execution for the supported subset. The subset is strict and checked at compile time:

- **Supported scalar forms:** `Int` (64-bit), `Bool`, `Float32`, `Float64`, scalar `Phi`, structured loops/calls/recursion, scalar casts, constant-string `Print`, `Min`/`Max`/`Abs`/`Sqrt`, `RangeCond`, and `Assert`. `asm_x64.rs` also rejects unsupported scalar operations and float `Mod` explicitly.
- **Explicitly rejected, with no silent interpreter fallback inside AOT:** `BigInt`, tensors, containers, closures, exceptions, general dynamic values, and I/O beyond constant `Print`. AOT compilation returns an explicit `Unsupported` error rather than embedding an interpreter or calling back into one. The JIT likewise rejects ineligible functions; the strategy layer reports an explicit interpreter fallback instead of pretending the function was compiled. The AOT/JIT report metadata (`jit_compiled=true`, `jit_native_calls>=30`, `aot_subprocess=true`, `aot_instructions>=1`) is validated by Protocol 7.0, and the AOT row executes one complete standalone process launch per timed sample.

**Legacy C-transpiling AOT** (`crates/nyx_runtime/src/aot.rs`) converts a documented scalar subset to C and invokes `clang` or a compiler named by `NYXO_CC`. It is conceptually separate from the UIR MASM path. Because no C/C++ compiler is installed on the reference host, that path and `nyxo deploy --aot` cannot be exercised here; `nyxo ai doctor` reports `"native_aot": {"available": false, "compiler": null}`. When no C compiler is present, `nyxo build --aot` selects the UIR backend for eligible scalar programs; this was exercised through the UIR AOT CLI tests and the Protocol 7.0 NYXO-ONLY AOT row. The historical C AOT path is not claimed as tested in Mission 7.

**No GPU code generation exists in UIR.** The UIR backend is CPU x86-64 Windows only; a `Gpu` strategy override reports explicit CPU fallback. The GPU work in NYXO is the separate OpenCL kernel/graph path described in section 10.

### 5.3 Runtime-dispatched SIMD and portable fallback

`crates/nyx_tensor/src/vecmath.rs` and `cpu.rs` implement runtime feature detection using `is_x86_feature_detected!`:

- `detect_cpu()` reads SSE2, SSE4.1, SSE4.2, AVX, AVX2, FMA and NEON flags; on the i7-3770 it reports `simd_backend = "avx1-runtime"`, `avx=true`, `avx2=false`, `fma=false`, `neon=false`. The doctor output records the same.
- Every AVX1 `vecmath` kernel is gated on AVX and paired with a scalar implementation using the same IEEE-754 operation order. No FMA contraction is enabled. The vector code deliberately avoids AVX2/FMA and 256-bit integer instructions so it runs on Ivy Bridge; all unaligned loads are used so tail/offset slices are safe.
- `max`/`min` follow deterministic scalar `maxNum`/`minNum` semantics for NaN and signed zero: NaN lanes fall back to scalar handling (and merge signed zero deterministically), and clamp handles unordered values/zero signs through a scalar-safe path. `exp` uses Cody-Waite range reduction and a degree-13 polynomial; `tanh` uses an `expm1` quotient to retain relative accuracy near zero; `sigmoid` uses the stable branch; `silu` = `x * sigmoid(x)`.
- F32 row kernels for softmax exp/sum, LayerNorm and RMSNorm dispatch to AVX1 or scalar implementations. LayerNorm/RMSNorm row reductions are compared against F64 references with documented tolerances; zero/constant-input and extreme negative softmax cases are tested.
- F32↔F64 conversion kernels are tested bit-exactly for finite values and ±0/inf/NaN, including all tail lengths. Public `binary_f64`, `scalar_f64`, conversion helpers and clamp use `assert!` length checks before any pointer access (the committed panic test verifies short slices never touch memory).
- The existing `nyx_tensor` CPU path also has runtime AVX1/scalar detection for GEMM/transpose/gather/reduction kernels; the new `vecmath` and row kernels extend that existing dispatch instead of replacing it. There is no AVX2 or AVX-512 path in the codebase, so none is claimed.

### 5.4 BigInt, strings, collections, I/O, threading, matrices and tensor kernels

| Runtime concern | Supported execution path | Correctness / performance evidence | Boundary |
|---|---|---|---|
| BigInt | UIR SSA interpreter using `num-bigint`/`num-traits`; legacy runtime BigInt types | UIR BigInt factorial(50) exact decimal comparison; Protocol 7.0 row 3 passes 11/11 checks; UIR tests cover BigInt/containers/closures | JIT/AOT explicitly ineligible; `native_subset=false`; interpreter loses to CPython (S=0.242268) |
| Strings, containers, closures, exceptions, general I/O | Legacy Tier 0/1/2 runtime and UIR interpreter (supported operations); constant-string `Print` in scalar AOT/JIT | Workspace tests and UIR tests (`bigint_container_and_closure_support`, `scalar_builtin_print_output`) | Not lowered to native UIR code; no full CPython stdlib; no native strings/containers/exceptions/I/O |
| Threading | `nyx_tensor` persistent spin-then-park CPU thread pool; auto logical CPUs (8 here), overridable by `NYXO_NUM_THREADS`; batch-parallel BMM, GEMM task bands | CPU tests and tensor benchmarks; doctor reports 8 logical CPUs; scalar/JIT/AOT/BigInt interpreter paths are single-threaded | UIR tensor dispatch is serial around `nyx_tensor` kernels; Python reference uses explicit `OPENBLAS_NUM_THREADS=8`/`OMP_NUM_THREADS=8` |
| Matmul / GEMM | `nyx_tensor` packed-B tiled 4×16 GEMM microkernel, blocked transpose/gather, A-transposed packed entry, batch-parallel BMM; packed-B cache size/entry-capped (16 entries / 64 MiB cap) | Tensor tests and Protocol 7.0 matmul rows (14–15 checks each); legacy/UIR matmul ties (S=0.663074 and 1.02329); historical Protocol 3.0 matrix wins vs manual NumPy | No external BLAS inside NYXO; no AVX2/FMA/AVX-512 kernels; packed cache is an engineering optimization, not an external library |
| Tensor kernels | F32/F64 elementwise, softmax/log-softmax, LayerNorm/RMSNorm, attention, embedding, reductions, conv2d/pool2d, quantized matmul; new AVX1/scalar `vecmath` and row kernels | Protocol 7.0 integrated tier 9 WIN / 0 LOSS / 7 TIE (16 matched rows), 332/332 checks; UIR/row tests; bit-identical internal pairs | Reductions and conv2d/pool2d remain F64; F16/BF16 are storage formats computed in F32, no hardware half kernels; attention is CPU online-softmax, not FlashAttention |
| Training / autograd | `nyx_autograd` reverse-mode tape, `nyx_nn` layers/losses/optimisers/Trainer, `nyxo.ai` high-level API on interpreter/VM | Protocol 7.0 training row passes 13/13 checks, loss decreases 0.43433→0.38167 within 1e-4 of reference; `lowered_to_uir=false` | No higher-order gradients, no AMP/F16/BF16 training, CPU-only, not lowered to UIR or native AOT |
| `nyx_aig` / graph execution | Optimized graph IR, `CompiledGraph` legacy executor, AIG→UIR bridge, explicit OpenCL F32 graph subset | AIG tests, bridge/backend tests, Protocol 7.0 16 integrated AIG rows | Legacy and UIR paths are separate; OpenCL subset rejects unsupported ops rather than falling back; CUDA unavailable |

### 5.5 Correctness evidence and controlled before/after numbers

The new kernels are covered by 15 new tests (522 total, 0 failed, 0 ignored): five `vecmath` tests, five F32 row-kernel tests, and five UIR evaluator edge/parity tests. Protocol 7.0 adds independent row-level validation: all 25 rows pass 332 checks with zero failed, all 36 internal pair rows (four NYXO sides × nine pairs) have bit-identical fingerprints, and the fused/unfused F64 chains are bit-identical. JIT rows validate `jit_compiled=true` and at least 30 native calls; AOT validates output `20000100000`, exit 0, 9 emitted instructions and the probe/final-output equality outside timing.

The controlled before/after frame is the five-side 2×2 contrast, not an unadjusted historical comparison:

| Evidence item | Before / control | After / treatment | Reading |
|---|---|---|---|
| Workspace test count | 507 (Project Eternity) | 522 (Mission 7) | +15 tests; 0 failures |
| Code effect under Protocol 7.0 timing | `m7_baseline` (pristine `bc0b1dc` source + `harness_m7`) | `m7` (new code + `harness_m7`) | 12 FASTER / 4 SLOWER / 9 no significant difference; geomean S = 1.410204 (attribution only) |
| Code effect under Protocol 6.0 timing | `m6_frozen` (preserved `bc0b1dc` binary + old harness) | `oldmethod` (new code + rebuilt old harness) | 15 FASTER / 0 SLOWER / 10 no significant difference; geomean S = 1.559890 (attribution only) |
| Native JIT scalar loops (primary `m7` vs CPython) | CPython 3.14.7 | UIR tiered JIT | JIT sum S = 19.2669 (1.64855 vs 31.7625 ms), JIT float S = 10.1178 (2.78255 vs 28.15325 ms); both WIN |
| Fused F64 `elem_chain` | Unfused UIR `elem_chain` on `m7`: 0.8609 ms | Fused shared evaluator: 0.40935 ms | 52.451% faster, p=0, fingerprint identical; vs manual NumPy S = 1.76719 WIN |
| Standalone AOT sum loop | No external reference | UIR MASM AOT executable | 7.7329 ms median over 120 launches; NYXO-ONLY, never counted as a win |
| Runtime tier / BigInt / training | CPython/NumPy manual reference | NYXO interpreter/training | Still losses: S = 0.391948, 0.242268, 0.465432; no native lowering of BigInt/training |

The full per-row contrast table and decomposition appear in section 9 and appendix 15.7–15.9. The attribution is explicit: the historical cross-campaign deltas (for example fused `elem_chain` moving from a Protocol 6.0 loss S=0.692961 to a Protocol 7.0 win S=1.76719) combine code, timing methodology, host load and reference variation; only the controlled within-campaign code contrast is causal evidence for the code changes, and even that remains subject to shared-host noise and the disclosed JIT anomaly.
## 6. AI capability matrix: implemented, partial and unavailable

Status vocabulary used here: **Implemented** means real working code with automated tests or recorded executed probes; **Partial** means a working subset with explicit gaps; **Unavailable** means an explicit error or an absent component, never a silent substitution; **Untested** means code exists but the required live service was not exercised. “Implemented” is not a claim of production parity, full CPython compatibility, framework parity or world-leading performance. The matrix consolidates `docs/ai/STATUS.md`, `PROJECT_COMPLETION.md`, the `nyxo ai doctor --json` output and the current tests; historical rows are marked where cited.

### 6.1 Tensors, autograd, neural networks and training

| Capability | Status | What is actually implemented and tested | Explicit gaps / limits |
|---|---|---|---|
| Tensor storage, dtypes, shapes, strides, views, broadcasting | **Implemented** | 15 `nyx_tensor` CPU tests plus GPU tests; dtypes F16/BF16/F32/F64/I8/I16/I32/I64/U8/U32/Bool; transpose/permute/slice/select/broadcast, contiguous materialisation, reductions, arithmetic, matmul/batched matmul, activations, softmax/log-softmax, norms, embedding, conv2d/pool2d | F16/BF16 are storage formats computed in F32 (no hardware half kernels); reshape of non-contiguous copies; reductions and conv2d/pool2d remain F64; CPU runtime-dispatched AVX1 only, no AVX2/AVX-512/NEON; OpenCL is a separate explicit API |
| Reverse-mode autograd | **Implemented** | Graph, accumulation, leaves, `zero_grad`, `no_grad`, broadcasting unbroadcast, gradients for arithmetic/powers/activations/reductions/softmax/views/norms/embedding/conv/pool; finite-difference `gradcheck` with F64/F32 presets | **No higher-order gradients**; `backward()` on non-scalar seeds ones; no distributed/GPU autograd |
| Mixed precision / AMP | **Unavailable** | `p5_training_test` asserts explicit rejection; explicit `cast` exists | No autocast, FP16/BF16 compute, loss scaling or mixed-precision training; `Trainer::new` rejects any model whose `ModelConfig.dtype != F32` with an explicit error |
| Core neural layers | **Implemented** | Linear, Embedding, LayerNorm, RMSNorm, activations (GELU/SiLU/SwiGLU/ReLU etc.), Dropout, Flatten, Conv2d, Pool2d, RNN, LSTM, Sequential, Parameter/init; `nyx_nn` layer tests and examples | `Embedding(padding_idx)` does not zero the row at initialisation; no fused optimizer kernels |
| Attention / transformers | **Partial** | MHA, GQA, RoPE, causal masks, FFN, pre/post norm, KV cache, `CausalLM`; `reference_attention` and a real CPU single-pass online-softmax `fused_attention` with GQA/causal bound and parity tests; pre-norm TransformerBlock | **Not FlashAttention**: CPU F32 only, no GPU, tiling, vectorised exp or attention backward; no paged attention; max sequence length bounded by config; no full Hugging Face architecture coverage |
| Optimisers, losses, schedules | **Implemented** | SGD (momentum/Nesterov/weight decay), Adam, AdamW, gradient clipping, LR schedules; MSE, cross-entropy, NLL, BCE, BCE-with-logits, label-smoothed CE; unit/integration tests | No fused optimiser kernels; training is F32 CPU only |
| Trainer, checkpoints and resume | **Implemented (F32 CPU subset)** | Gradient accumulation, clipping, validation, metrics, checkpoints, resume, schedules, deterministic seeded shuffle; checkpoint files `model.safetensors`, `optimizer.safetensors`, `train_config.json`, `train_state.json` (including `dropout_state`); 2 training benchmark rows in the historical Protocol 3.0; Protocol 7.0 training-step row passes 13/13 checks | CPU F32 only; no AMP/GPU/distributed; partial final accumulation group is scaled by its actual group length; **not lowered to UIR** (`lowered_to_uir=false`); no Trainer production packaging |
| `nyxo.ai` high-level API | **Implemented core** | 64 direct names, 17 submodules (`tensor autograd nn optim losses data models inference agents vector train device graph formats vision audio video`); four-line workflow (`Sequential`, `compile`, `Dataset`, `fit`) executes real forward/backward/optimizer updates, metrics, checkpoint reload; examples A–F; 16 `nyxo_api.rs` tests + 2 mission4 example tests | Runs on the legacy interpreter/VM, **not UIR or native AOT**; `nyxo ai check` is only a front-end parse check; custom `ai.Model` checkpoint save/load explicitly unsupported; F32 CPU only; no hosted/GPU training |
| Dataset bridge (`nyxo.ai.Dataset`) | **Partial** | CSV/JSON/JSONL via `nyx_data`, arrays/tensors, text windows (`seq_len`/`stride`), image folders via `nyx_media`; split/shuffle/normalize/take/head/tail/batch/batches/to_dict | No streaming dataset, Parquet/Arrow/SQL or relational table surface in `nyxo.ai` |
| LoRA / PEFT | **Partial** | LoRA adapters on `Linear` and `CausalLM` attention/MLP projections via `apply_lora(rank, alpha, seed)`; base frozen; `merge_lora()` folds back; finite-difference and training tests; benchmark row on the 2-layer GELU model (12 modules, 26,624 adapter params of 322,176) | **No PEFT or QLoRA tooling**; unmerged adapters cannot be saved as `nyxo.model.v1`; no adapter merging library or quantized LoRA |
| Weight-only quantisation | **Partial** | INT8/INT4, per-tensor/per-channel/group-32, symmetric/affine, packed storage, fused `quantized_matmul`; round-trip, exact packed layout, dequantised-reference and error-bound tests; `QuantizedCausalLM` and `CausalLMEngine` inference; 5 recipes tested | **Weight-only, F32 activations/accumulation**; no activation quantisation, no integer GEMM, no quantised training; no INT8/INT4 CUDA kernels; quantized model rows vs ONNX Runtime or llama.cpp do not exist (historical rows use a manual NumPy reference with unequal work disclosed) |
| Distributed / multi-GPU training | **Unavailable** | No distributed training, multi-GPU, multi-node, DDP/FSDP, collective or gradient-all-reduce implementation exists | CPU-only training and tensor/autograd execution; OpenCL graph inference is not wired into training; CUDA is not compiled |

### 6.2 Inference, model formats and interoperability

| Capability | Status | What is actually implemented and tested | Explicit gaps / limits |
|---|---|---|---|
| Plain-tensor inference engines | **Implemented subset** | `CausalLMEngine` and `QuantizedCausalLM`: no autograd tape, F32 or weight-only quantized linear layers; `forward_tokens`, `prefill`/`forward_cached` with `InferKvCache`, `generate_greedy`, `from_pretrained`, `from_hf_pretrained`; tests compare engine vs autograd forward, tests for cached decode and bad inputs | Tiny Llama/Mistral-style subset only; no general arbitrary model architecture support; CPU only; no continuous batching, paged KV or serving |
| Text generation | **Implemented subset** | Greedy, temperature, top-k, top-p, repetition penalty, stop sequences, EOS and streaming callback over an in-process model | **No beam search**; no speculative decoding; not a server |
| Serving daemon / model server | **Unavailable** | No HTTP inference server, queue, worker supervisor or production serving API exists | The agent HTTP transport and OpenAI-compatible client are client-side only; no `nyxo serve` daemon or hosted endpoint |
| Safetensors | **Implemented** | Own reader/writer; round-trip plus independent valid fixture (F32/I64/F16/BOOL with metadata header) and 12 malformed fixtures from `interop_fixtures.py`; exported benchmark checkpoint consumed by an independent Python reader/ONNX encoder | Independent Python `safetensors` package not installed; not a generic tensor-store service |
| GGUF v3 | **Partial** | F32/F16/BF16 and Q8_0 read; F32/F16/BF16 write and Q8_0 quantizer; independent fixtures (metadata KV types, 64-byte alignment, F16/Q8_0 payloads); rejects v2 and other quant types and 14 malformed files explicitly | Not cross-checked with llama.cpp/gguf Python; only listed quant types; no full GGUF/llama.cpp model runtime |
| ONNX | **Partial (own executor) / externally validated fixture graph** | Own executor supports `MatMul, Gemm, Add, Sub, Mul, Div, Relu, Sigmoid, Tanh, Softmax, Reshape, Transpose, Constant` for F32/F64/I32/I64/Bool; independently encoded Gemm+Relu+Gemm+Sigmoid fixture executed by NYXO and sanity-checked by ONNX Runtime; 11 malformed files | NYXO does **not** load the CausalLM ONNX graph used for historical ONNX Runtime baselines (no dynamic shapes/Gather/Expand/trig ops); no full opset coverage; Python `onnx` package absent |
| Hugging Face-compatible assets | **Partial** | Llama/Mistral-style `config.json`, strict state-dict naming, `save_hf`/`load_hf` (`config.json` + `model.safetensors`); independent valid/tied/F16/malformed fixtures and expected logits/greedy ids; rejects MoE, sliding window, RoPE scaling, QK-norm, sharded checkpoints, unsupported activations | No tokenizer-in-checkpoint loading; no full Hugging Face architecture coverage; no `transformers` package |
| Tokenizer | **Partial** | Byte-level BPE training/encode/decode, special tokens, JSON save/load; Hugging Face `tokenizer.json` ByteLevel BPE subset (`model.vocab`, `model.merges`, `added_tokens`, `pre_tokenizer: ByteLevel`); independent fixture and 15 malformed fixtures; fast byte-level encode path | Rejects non-null normalizer/post-processor, non-ByteLevel pre-tokenizer, `byte_fallback=true`, non-contiguous ids; **no SentencePiece/tiktoken/full HF tokenizer feature set** |
| Checkpoints / state dicts | **Implemented** | `nyxo.model.v1` (`NYXOMOD1`, hashes, Safetensors payload), HF Llama names, Trainer checkpoint set; `ai.Model` custom checkpoint explicitly unsupported | No pickle/legacy framework checkpoint loading; unmerged LoRA adapters cannot be saved as `nyxo.model.v1`; SHA-256 integrity is not digital signing |

`nyxo ai doctor --json` reports formats as `nyxo_checkpoint: nyxo.model.v1`, `safetensors: true`, `gguf: true`, `onnx: true`, `tokenizer_json: true`. Those booleans mean the documented subsets exist, not that full external format specifications or model zoo coverage are implemented.

### 6.3 Agents, tools, structured output, RAG and vector search

| Capability | Status | What is actually implemented and tested | Explicit gaps / limits |
|---|---|---|---|
| Messages, tools, typed arguments, structured schemas | **Implemented** | Roles/messages/tool calls, JSON-schema-like `validate_schema`, typed `ToolArgs` accessors with consistent `AgentError::Validation` messages, tool registry, structured typed `ToolEvent`s; tests cover missing/wrong-type args | Schema validation is for tool arguments; **no claim of general constrained-decoding/grammar-guided LLM structured generation** and no hosted model test |
| Providers and transport | **Implemented (mock/local/live HTTPS tested; hosted LLM untested)** | `MockProvider`, `EchoProvider`, OpenAI-compatible chat-completions adapter with retry policy, interruptible rate limit and SSE streaming (content deltas, usage, fragmented tool calls); built-in `WinHttpTransport` with TLS 1.2/1.3 and OS trust store, `TcpHttpTransport` plain HTTP fallback; 21 transport tests + SSE tests + live `https://httpbin.org/post` HTTP 200 and certificate rejection checks | **No hosted LLM API key was available**: no real hosted completion was executed. Non-Windows HTTPS unavailable (plain HTTP only); no proxy auth, client certificates, HTTP/2 or redirects; API key read from env at call time |
| Agent loop, workflows, tools, policies | **Implemented subset** | Multi-step loop, retries, step/tool/history limits, streaming events, memory recall, run reports, bounded parallel tool batches; workflows with tool/set/template/conditional/parallel/retry/approval/checkpoint steps; capabilities, enable/disable, atomic budget, approvals, timeouts, retries, cancellation, run-correlated redacted audit log, `SandboxPolicy` network default false and path-confinement for built-in file tools; policy/workflow tests and P13 hardening tests | **In-process/local only**; no distributed workflows; sandbox is path-canonicalisation confinement, **not an OS sandbox**; approval callbacks are host-programmer driven |
| Memory and RAG | **Implemented subset** | In-process memory store with keyword/embedding recall; loading JSON/JSONL/CSV; chunking; `HashingEmbedder`; retriever/context builder with char budget and source list; tests and historical (Protocol 3.0) retrieval benchmark rows vs manual NumPy | In-process memory, no built-in persistence layer; no network/database loaders; no external embedding model or hosted vector service |
| Exact vector index | **Implemented** | `VectorIndex` cosine/dot/euclidean with metadata filters and top-k; bounded worst-first heap for top-k; AVX1 F64 dot kernel for `dim >= 16` with scalar tail; deterministic `(score desc, id asc)` tie-break; JSON persistence `nyxo.vector_index.v1` with atomic writes and strict validation | Exact brute-force search; JSON persistence is Rust API only, **not exposed through `nyx_ai.agents`**; no external vector DB adapters; no SIMD/GPU for all distance forms |
| Approximate ANN index | **Implemented (from-scratch HNSW-style)** | `AnnIndex` in `nyx_agents`: SplitMix64 levels, heuristic neighbour selection, bidirectional links pruned, greedy + beam search, metadata filters, tombstones for deletion, deterministic tie-break, `nyxo.ann_index.v1` persistence with graph validation and RNG continuation; 2 unit + 5 integration tests; historical Protocol 3.0: 4 matched wins / 1 loss vs manual exact NumPy flat index (incremental-update loss S=0.0187) | Rust API/benchmark harness only; **no external vector DB adapters**; no FAISS/hnswlib comparison; no SIMD kernel, GPU, compaction/rebuild or concurrent mutation |
| External vector DB / hosted retrieval | **Unavailable** | Only in-crate `VectorIndex`/`AnnIndex`; `Embedder` trait is the extension point | No Pinecone/Qdrant/Milvus/FAISS/hnswlib adapters or network vector stores |

### 6.4 Media, data, language/runtime, tooling and product surface

| Capability | Status | What is actually implemented and tested | Explicit gaps / limits |
|---|---|---|---|
| Image decoding/encoding and preprocessing | **Partial** | PNG (8-bit truecolour/greyscale/alpha, 1/2/4/8-bit greyscale & palette, palette tRNS), BMP 24/32 BI_RGB, PPM/PGM maxval 255; own DEFLATE decoder, CRC-32, Adler-32, full scanline unfiltering; PNG/PPM/PGM encode; resize nearest/bilinear, crop, RGB/greyscale, tensor/patchify helpers; independent Pillow/NumPy fixtures; malformed rejection | **No JPEG, WebP or GIF; no 16-bit PNG, Adam7 interlaced PNG, 16-bpp BMP, non-BI_RGB BMP, PPM maxval != 255**; PNG encoder uses stored-block zlib (not competitive compression); single-threaded image ops |
| Audio | **Partial** | WAV PCM 8/16/24/32-bit, IEEE float32/64, WAVE_FORMAT_EXTENSIBLE, `encode_pcm16`, mono, linear resampling; radix-2 FFT, Hann, STFT magnitude, HTK mel filterbank, log-mel, orthonormal DCT-II/MFCC; independent fixtures, malformed/truncated rejection, P13 guards | **No MP3/FLAC/Opus/A-law/mu-law/ADPCM**; linear resampling only, no windowed-sinc; no inverse FFT, CQT or audio filters beyond listed; **`audio.transcribe` and `audio.speak` raise `NotImplementedError` (no ASR/TTS model)** |
| Video | **Partial** | Uncompressed 24-bit AVI mux/demux subset (`nyx_media/src/video.rs`, 4 tests); historical Protocol 4.0 AVI encode NYXO-ONLY row | No lossy/video codecs, no container beyond the implemented AVI subset, no playback stack |
| `nyx_data` columnar engine | **Implemented subset** | Typed columns (Int/Float/Bool/Str with validity), filter, stable sort, group-by/aggregations, inner/left hash join, CSV RFC-4180 parser/writer, JSONL flat-object parser, deterministic train/test split; bounded thread pool for large gathers; 18 integration + 7 seeded fuzz-style tests; historical Protocol 3.0 five wins vs pandas 3.0.5 | **No Parquet/ORC/Avro/Arrow IPC/FFI, no out-of-core streaming, no SQL layer, no datetime/decimal/list dtypes, no arbitrary parallel operators**; benchmark harness uses Rust API, no `nyx_ai` data binding (besides `nyxo.ai.Dataset` loading) |
| Language core and standard library | **Implemented subset** | Rust front end, parser/diagnostics, tree-walk interpreter, bytecode VM, integer specialization, Tier 3 JIT, UIR compiler/runtime, BigInt, classes/objects, exceptions, containers, closures, generators/iterators, modules, implemented stdlib/import set; CLI commands; 522 workspace tests | **No full CPython standard-library parity**; `@web` and `@database` directives remain unimplemented; native UIR AOT/JIT is scalar-subset only; no package manager/registry, target manager or LSP server in this evidence; legacy C AOT unavailable locally |
| CLI and developer tooling | **Implemented subset** | `nyxo` commands: `run`, `profile`, `check`, `coverage`, `strategy`, `build --aot`, `build`, `fmt` (parse-validating identity formatter), `test`, `new`, `doctor`, `deploy`, `verify`, `ai init\|check\|devices\|doctor\|benchmark\|train\|infer`, `repl`, `version`; `nyxo new` scaffolds `nyxo.json`, `main.nyx`, tests, README; deploy bundle with `app/`, launchers and SHA-256 manifest; `verify` rejects symlink/non-regular/malformed paths | `deploy` integrity is **SHA-256 manifest, not signatures**; `deploy --aot` fails explicitly without a C compiler; `ai check` is parse-only; `fmt` is identity formatter; no Windows installer or packaged release archive; licence unresolved |
| VS Code extension | **Partial (headless smoke only)** | `editors/vscode`: compiles with `npm run compile` (`tsc` 5.9.3), headless smoke harness (`npm run smoke`) registers commands including 5 `nyxo.ai*` commands, hovers/completions/snippets/syntax; `.vsix` built in an earlier session | **No live VS Code GUI session was tested**; shape/dtype diagnostics are syntax/pattern-based, not a type checker; no language-server protocol |
| Static website | **Historical (Protocol 6.0)** | Static site under `website/` with local assets and Protocol 6.0 rows; validator and earlier headless Chromium QA passed; live on GitHub Pages from `gh-pages` | **Not republished for Protocol 7.0**; currently presents Protocol 6.0, so it is not current Mission 7 evidence |
| Release/distribution | **Partial artifacts only** | Release binaries built and hashed for Mission 7 and controls; `release/nyxo.exe` is a frozen historical binary left untouched | No Windows installer, MSI, ZIP/tarball release packaging, code signing or automated release pipeline; licence remains unresolved |

### 6.5 Bottom line on AI capability

The repository contains a genuinely broad and tested CPU-first AI stack: tensor engine, reverse-mode autograd, layers/transformers, training/checkpoints, quantisation, inference engines, formats, agents, vector search, media and data. It is not a drop-in replacement for PyTorch, Hugging Face, PEFT, FAISS, LangChain, llama.cpp or a production serving stack. The decisive gaps for the mission are: no deep-learning framework baseline, no GPU/CUDA execution for UIR/autograd/training, no AMP/higher-order gradients/PEFT-QLoRA, partial formats/tokenizers, no serving daemon or external vector database adapters, no distributed training, and a high-level `nyxo.ai` training path that still runs on the interpreter rather than unified native UIR.
## 7. Tests, build and environment checks

All checks below were run from the repository root on the evidence commit `9e9efa0603a3f8bf2c958bb4bb3d7621e4527c87` (or on the identical working tree immediately before that commit was created). Builds used `CARGO_TARGET_DIR=E:/nyxo-target`, `--offline` and `-j 1`. The logs are scratch files under `E:/nyxo-target/scratch_eternity/` and are not versioned; the versioned source, protocol, raw campaign data, manifests and hashes are the durable evidence.

### 7.1 Workspace tests

| Check | Command | Recorded result | Log |
|---|---|---|---|
| Formatting | `cargo fmt --all -- --check` | exit 0 (no formatting diff) | checked repeatedly; final pre-report check exit 0 |
| Workspace tests | `cargo test --offline --workspace -j 1` | **522 passed, 0 failed, 0 ignored** across **73** `test result:` lines, exit 0 | `m7_workspace_tests_after_parity.log` |
| Release build | `cargo build --release --offline -j 1 -p nyxo_cli -p nyx_ai_bench_m7 -p nyx_ai_bench` | exit 0, 0 errors, 80 `nyx_runtime` warnings, `Finished release profile [optimized] target(s) in 21m 51s` | `m7_release_build.log`, `m7_release_build.exit` |
| CLI version | `E:/nyxo-target/x86_64-pc-windows-gnu/release/nyxo.exe --version` | `nyxo 0.1.0 (tiered: interpreter, bytecode VM, specialization, native JIT)` | terminal output |
| Environment/doctor | `nyxo.exe ai doctor --json` | `status: ok`; facts in section 7.2 | `m7_doctor.json` (UTF-16 PowerShell capture) |
| Protocol 7.0 campaign | `python benchmarks/ai/run_campaign_m7.py` | exit 0; 20/20 child processes exit 0; 4 blocks x 5 sides | `results/raw_m7/campaign_run.json` and 20 logs |
| Comparator and audit | `python benchmarks/ai/compare_results_m7.py` | exit 0; 25/25 rows valid; 332/332 row checks; 0 failed; 11/11 global checks; 9/9 audit checks; `audit_ok=true` | `results/comparison_m7.json`, `results/methodology_audit_m7.json` |

The 522 passing tests represent an increase of 15 over the 507 passing tests recorded on the Project Eternity baseline (`bc0b1dc`, 71 result lines). The 15 added tests are:

- **5 `vecmath` unit tests** in `crates/nyx_tensor/src/vecmath.rs`: AVX1 unary kernels match scalar within committed ULP bounds (Exp 4, Tanh 4, Sigmoid 6, Silu 16; dense probe with NaN/Inf/signed-zero edges), all tail lengths 0..=17, binary/scalar/clamp kernels, short-slice panic-before-pointer-access, and bit-exact F32/F64 conversions for finite and special values.
- **5 integration tests** in `crates/nyx_tensor/tests/simd_row_kernels.rs`: F32 softmax exp row versus scalar reference and non-positive extremes, LayerNorm row versus F64 reference, RMSNorm row versus F64 reference, and zero/constant-input norm rows.
- **5 new UIR evaluator tests** in `crates/nyx_uir/tests/uir_core.rs` (the file now has 23 tests): broadcast batches over every fused op, incompatible-broadcast rejection before materialisation, non-contiguous and offset inputs, edge values/deep-tree fallback, and fused-versus-unfused F64 elementwise response bit-identity.

No test, tolerance or assertion was weakened or removed to obtain this count. The workspace test run exercises the existing unit, integration, fuzz-style security, transport, training, format, CLI, GPU self-test and example suites, including the `nyx_ai_bench` and `nyx_ai_bench_m7` harness crates. It does not re-run any historical Protocol 2.5/3.0/4.0/5.0/6.0 benchmark campaign; those remain frozen and were hash-verified only (section 7.3).

### 7.2 `nyxo ai doctor --json` environment facts

| Field | Value recorded in `m7_doctor.json` | Interpretation |
|---|---|---|
| `status`, `tool` | `ok`; name `nyxo`, version `0.1.0`, OS `windows`, arch `x86_64`, family `windows`, `default_tier: 3` | Diagnostics succeeded; default tier is the tiered runtime (interpreter, bytecode VM, specialization and JIT). |
| `cpu` | `x86_64`, 8 logical CPUs, `simd_backend: "avx1-runtime"`; `sse2=true`, `sse4_1=true`, `sse4_2=true`, `avx=true`; `avx2=false`, `fma=false`, `neon=false` | Runtime detection selects the AVX1 kernels with a scalar fallback; AVX2/FMA/NEON paths were neither compiled for nor exercised on this host. |
| `jit` | `enabled: true`, `code_cache_limit: 8388608` bytes | The UIR native JIT is available and its code cache is bounded (8 MiB). |
| `opencl_gpu` | `available: true`; one usable device: `GeForce GT 730`, NVIDIA, driver `391.35`, `OpenCL C 1.1`, 2 compute units, 1400 MHz, 4,294,967,296 B global memory, compiler available; the Intel Core i7-3770 OpenCL CPU device is explicitly excluded | Real OpenCL 1.1 device exists for explicit F32 inference/graph paths; it is not used by Protocol 7.0 and not wired into UIR, autograd, training or `nyxo.ai`. |
| `cuda` | `available: false`, `driver_loaded: true`, `driver_version: 9010`, 1 device `GeForce GT 730` (4096 MiB, compute capability 2.1); reason: CUDA backend not compiled into this build, no CUDA kernels; driver reports the device, used only through OpenCL 1.1 | A CUDA driver is present and can enumerate the old GPU, but there is no compiled CUDA backend; CUDA is probe-only and cannot be claimed as execution. |
| `native_aot` | `available: false`, `compiler: null` | The legacy C-transpiling AOT path cannot run because no C compiler is on `PATH`; UIR MASM AOT and UIR JIT are separate paths that work without a C compiler. |
| `ai.modules` | 17 names: `tensor`, `autograd`, `nn`, `optim`, `losses`, `data`, `models`, `inference`, `agents`, `vector`, `train`, `device`, `graph`, `formats`, `vision`, `audio`, `video` | High-level `nyxo.ai` surface exists; existence is not a claim of full parity (section 6). |
| `ai.formats` | `nyxo_checkpoint: "nyxo.model.v1"`, `safetensors: true`, `gguf: true`, `onnx: true`, `tokenizer_json: true` | Implemented documented subsets only: own checkpoint, Safetensors, partial GGUF v3, own ONNX subset executor and ByteLevel BPE `tokenizer.json` subset. |
| `ai.media` | `png`, `bmp`, `ppm`, `pgm`, `wav`, `avi` | Supported subset only; no JPEG/WebP/GIF/MP3/FLAC/Opus/lossy video. |
| `ai.limitations` | `tensor/autograd/training execution is CPU-only in this build`; `no compiled CUDA tensor kernels; CUDA is probe-only`; `OpenCL is an inference-only graph backend (nyx_ai.graph.compile_gpu)`; `images: PNG/BMP/PPM/PGM only ...; audio: WAV only; video: uncompressed 24-bit AVI only` | The diagnostic itself states the decisive CPU-only AI limitation. |

The doctor report is consistent with the build facts in section 3 and with the Protocol 7.0 environment binding: all NYXO sides reported release builds, 8 tensor threads, and the same hardware/software environment across all four blocks (global check `environment_consistency`, `t_global_checks` in section 15). The C/C++ compiler absence is a property of `PATH` on this host, not a configuration change made during the mission.

### 7.3 Campaign and audit verification summary

The frozen Protocol 7.0 protocol (`benchmarks/ai/benchmark_protocol_m7.json`), campaign runner (`run_campaign_m7.py`), five-side harness sources and reference (`python_baseline_m5.py`) were hashed before and after the campaign. `campaign_run.json` records `ok=true`, 20/20 step exits 0, raw-file SHA-256 values, source hashes, binary paths/hashes and the ABBA-like order. `compare_results_m7.py` independently re-parsed all 20 raw JSON files and `campaign_run.json` and re-verified:

- **25/25 rows valid; 332/332 row checks passed; 0 failed.**
- **11/11 global checks passed**, including all 46 frozen historical protocol/artifact hashes unchanged, raw-file parsing, row-set/order schema, environment consistency, manifest/step-order/hash integrity, reference-source presence, bit-identical NYXO-internal pair fingerprints, strict-classification cross-check and exact decomposition identities.
- **9/9 protocol-audit checks passed**, including sample counts/warm-ups, finite positive raw samples, deterministic fields/extras, scalar exactness and fingerprint tolerances, declared metadata, training loss decrease, AOT self-checks, pair parity and throughput/close-comparison consistency.
- **46 frozen historical file hashes, 15 campaign source hashes, 4 release binary hashes and all raw block files matched** (tables in section 15).

No INVALID row exists. The campaign was run once and kept frozen; no rerun, row exclusion or post-hoc relabelling occurred. The audit is evidence of protocol compliance and internal consistency, not a claim of universal correctness or external reproducibility on a different host.

### 7.4 Checks that were not performed

To avoid implying coverage that does not exist:

- No historical Protocol 2.5/3.0/4.0/5.0/6.0 campaign was re-run in Mission 7; their artifacts were only hash-verified and are cited as historical evidence where noted.
- No CUDA compilation or execution was attempted because no CUDA toolkit/`nvcc` is available and the only GPU is compute capability 2.1; the OpenCL 1.1 GPU self-test is part of the workspace tests but no Protocol 7.0 GPU timing row exists.
- The legacy C AOT path was not exercised (`native_aot.available=false`); the AOT row uses the UIR MASM/COFF path.
- No live hosted LLM API call, no live VS Code GUI session, no Windows installer build and no cross-platform test were performed.
- No exhaustive fuzzing campaign, formal verification, code-signing validation, external security audit or hostile-network penetration test was performed; only the bounded seeded test corpora in the workspace suite were run.
- No PyTorch, TensorFlow, JAX, PEFT, Transformers, FAISS, hnswlib, LangChain, llama.cpp, Polars, PyArrow, DuckDB, SciPy, ONNX Python, CuPy or PyOpenCL comparison was run because those packages are not installed offline on this host (section 14).
## 8. Protocol 7.0 methodology and integrity controls

### 8.1 Why Protocol 7.0 exists

Protocol 7.0 is a new frozen benchmark protocol created for Mission 7. It does not modify or supersede the historical *evidence* of Protocols 2.5, 3.0, 4.0, 5.0 or 6.0: those files, raw samples, manifests, scorecards and reports remain byte-for-byte untouched and are cited only as historical records. Protocol 7.0 re-measures the same 25 `m5.*` workload rows inherited from Protocol 5.0/6.0 so that the new measurements remain comparable row-by-row with the frozen history, while adding two things the earlier campaigns could not provide:

1. **A five-side, 2x2 control design** that separates a code effect from a timing-methodology effect instead of attributing both to "optimization". The protocol revision moved validation, result extraction, finiteness scans, output cloning and fingerprinting out of the timed closure on the new harness; because that change can materially speed up short rows, it is measured on both old and new code rather than assumed to be neutral.
2. **A single frozen campaign with independent re-validation and audit.** The protocol, harness, runner, comparator, raw samples, logs, binaries, source hashes and historical hashes are all pinned and verified after the campaign.

Protocol 7.0 has 25 rows: **24 rows matched against an executable external reference and 1 NYXO-ONLY standalone-AOT row**. It reports results per row, per tier and per domain; it produces **no pooled cross-tier headline**. It has **no GPU rows**. The reference is the pinned, independently authored manual CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34 generator `benchmarks/ai/python_baseline_m5.py` (unchanged from Protocol 6.0 and executed fresh in every block); it is **not** PyTorch, TensorFlow, JAX, PEFT, ONNX Runtime, llama.cpp or a GPU framework. No NYXO side calls NumPy, BLAS, Python, CUDA, ONNX Runtime or any other external library during a measured row.

### 8.2 Five sides and the 2x2 control

| Side | Code base | Harness / timing method | Role in the design |
|---|---|---|---|
| `m7` | Current Mission 7 code at commit `9e9efa0` | New `benchmarks/ai/harness_m7` (`nyx_ai_bench_m7`), Protocol 7.0 timing (correctness work outside timed closure) | **Primary candidate** and primary verdicts against the external reference |
| `oldmethod` | Current Mission 7 code at commit `9e9efa0` | Frozen Protocol 6.0 `benchmarks/ai/harness` rebuilt against current crates (`nyx_ai_bench`), Protocol 6.0 timing | New code / old timing control for `method_new_code` and `code_old_method` |
| `m6_frozen` | `bc0b1dc` baseline code | Preserved Protocol 6.0 release binary `nyx_ai_bench_m6.exe` (SHA-256 identical to the historical Protocol 6.0 binary), Protocol 6.0 timing | Old code / old timing baseline for `total` |
| `m7_baseline` | Pristine `git archive bc0b1dc` snapshot with `harness_m7` copied in | New `harness_m7`, Protocol 7.0 timing | Old code / new timing control for `code_new_method` and `method_old_code` |
| `python_m5` | Unchanged pinned `benchmarks/ai/python_baseline_m5.py` | CPython 3.14.7 with NumPy 2.5.2 / OpenBLAS 0.3.34, unchanged reference timing | External executable reference for the 24 matched rows |

The four NYXO binaries were built in release mode (`opt-level=3`, `lto="thin"`, `codegen-units=1`) and their exact sizes and SHA-256 hashes are in Table 15.12. The frozen Protocol 6.0 harness sources (`benchmarks/ai/harness/src/m5.rs`, `main.rs`, `common.rs`) were not edited; `oldmethod` rebuilds them against current workspace crates, while `harness_m7` is a separate crate under `benchmarks/ai/harness_m7/`. `m7_baseline` was built in a separate target directory (`E:/nyxo-control`) from the archived baseline tree. The runner fails explicitly if a required binary/path/hash is missing or changed.

The exact pooled-median decomposition is checked on every row within a 1e-9 relative residual:

`total = (T_m7_baseline / T_m7) x (T_m6_frozen / T_m7_baseline) = (T_m6_frozen / T_oldmethod) x (T_oldmethod / T_m7)`

where the first factor in each product is a **code effect** and the second is a **methodology effect**. The five reported contrasts are:

| Contrast | Candidate vs baseline | What it attributes | Never interpreted as |
|---|---|---|---|
| `total` | `m7` vs `m6_frozen` | Combined effect of Mission 7 code plus the Protocol 7.0 timing revision versus baseline code and Protocol 6.0 timing | A pure code speedup |
| `code_new_method` | `m7` vs `m7_baseline` | Code effect under Protocol 7.0 timing | A matched external win |
| `code_old_method` | `oldmethod` vs `m6_frozen` | Code effect under Protocol 6.0 timing | A matched external win |
| `method_new_code` | `m7` vs `oldmethod` | Timing-methodology effect on the new code | A code optimization |
| `method_old_code` | `m7_baseline` vs `m6_frozen` | Timing-methodology effect on the baseline code | A code optimization |

Contrast ratios are defined as `S_XY = median(T_Y) / median(T_X)`, so `S_XY > 1` means candidate `X` is faster than baseline `Y`. Contrasts use the same strict statistical rule but are **NYXO-internal engineering attribution only and are never counted as matched wins or losses**. They are not pooled with the primary verdicts.

### 8.3 Rows, tiers, domains and reference attribution

| Tier | Rows | Matched | NYXO-ONLY | Workload family |
|---|---:|---:|---:|---|
| `runtime` | 5 | 5 | 0 | UIR scalar interpreter sum loop, BigInt factorial-50 interpreter, cross-domain scalar+tensor mix, F64 elementwise chain unfused, F64 elementwise chain fused |
| `native` | 2 | 2 | 0 | UIR tiered x86-64 JIT sum loop and float loop |
| `integrated` | 16 | 16 | 0 | 8 F32 tensor graph workloads on the legacy `nyx_aig` executor and on the `nyx_aig` -> `nyx_uir` path: matmul 256x256, softmax 64x512, LayerNorm 64x256, RMSNorm 64x256, two-layer ReLU MLP 32x256x512, embedding 1024x64 with 32x8 indices, single-head attention 64x64, fused elementwise 64x256 |
| `end-to-end` | 2 | 1 | 1 | Standalone MASM/COFF UIR AOT sum-loop executable (NYXO-ONLY; one subprocess launch per measured sample) and full Linear(64->64)+MSE+SGD training step on batch 32, 4,160 parameters (matched to the manual NumPy step) |

Domains are `G_unified_compiler_runtime` (8 rows: 7 matched + 1 NYXO-ONLY), `B_machine_learning_training` (1 row) and `A_numerical_computing` (16 rows). The 25 exact workload definitions, shapes, dtypes and precisions are reproduced in Table 15.1; they are inherited unchanged from Protocol 5.0/6.0 so no workload was tuned for Mission 7. Nine supplementary NYXO-internal pairs (eight AIG legacy-vs-UIR pairs plus `elem_chain` unfused-vs-fused) are reported as timing deltas only and never as wins or losses.

Reference attribution per row is recorded in the protocol and comparison JSON: scalar rows compare exact integers or bit-exact float64 results with manual CPython loops; BigInt compares the exact decimal string; the cross-domain mix compares an exact 55.0 result; F64 and F32 tensor rows compare the four-field Float64 reduction fingerprint (`numel`, `first`, `sum`, `abs_sum`) against a manual NumPy implementation; the training row compares parameter count, strictly decreased loss and first/last loss within 1e-4; the AOT row has no external reference and uses self-checks only. Tolerances are `|diff| <= 2e-4 * max(1, |a|, |b|) + 1e-5`, with exact `numel` and exact scalar/string comparison. The reference generator's own work is unchanged; it is not a framework benchmark and no result from it is described as one.

### 8.4 Campaign execution and timing protocol

- **Design:** 4 ABBA-like blocks x 5 sides = 20 fresh child processes. The exact orders were:
  - Block 1: `m7 -> oldmethod -> m6_frozen -> m7_baseline -> python_m5`
  - Block 2: `python_m5 -> m7_baseline -> m6_frozen -> oldmethod -> m7`
  - Block 3: `m7 -> m7_baseline -> m6_frozen -> oldmethod -> python_m5`
  - Block 4: `python_m5 -> oldmethod -> m6_frozen -> m7_baseline -> m7`
  The runner used a 1.0 s pause between blocks and 0.2 s between steps.
- **Per-run work:** each NYXO side runs `--only m5` (25 rows); Python runs the 24 matched rows. Each run performs 3 unmeasured warm-ups and 30 measured repetitions per row, timing each repetition individually and retaining every raw sample. In addition, one untimed correctness probe runs before timing on `harness_m7` sides. Pooled analysis uses **120 samples per side per matched row** (4 blocks x 30 reps) across four NYXO sides plus the reference side.
- **What a measured sample is:** an in-process engine call for the JIT/interpreter/cross-domain/tensor/AIG rows (the timed closure contains only the subject engine call after warm-up), and one complete CreateProcess launch plus CRT + main + stdout for the AOT row. Startup/compile/launch, kernel and end-to-end costs are therefore not conflated for the AOT row; the in-process rows do not include process startup. The protocol does not separately report compile time from per-call times except where metadata records JIT compilation; the AOT row is explicitly labeled end-to-end subprocess.
- **Timing-methodology revision:** in `harness_m7`, result extraction (`RunResult.value`), expected-value comparison, shape checks, finiteness scans, fingerprint computation and output cloning are outside the timed loop. An untimed probe validates row count, scalar/exact-string value, shape, finiteness and fingerprint before timing; the last measured output is validated after timing and must have the same fingerprint as the probe; for AIG keys legacy and UIR final fingerprints must also match. The old-methodology sides (`oldmethod`, `m6_frozen`) keep the frozen Protocol 6.0 closures, including per-repetition `finite_tensor` scans and an output `Tensor::clone` for AIG rows and value extraction/expected comparison for scalar rows. The Python reference timing is unchanged and keeps its O(1) `assert out.size == numel` inside the timed callable. This asymmetry is deliberate and disclosed: the 2x2 design measures the method effect, and the Python side has a different (unchanged) closure.
- **Environment hygiene:** each NYXO child environment strips `NYXO_NUM_THREADS`, `RUSTFLAGS`, `RAYON_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS`; NYXO sides run release builds with the default 8 tensor threads. The Python child sets `OPENBLAS_NUM_THREADS=8` and `OMP_NUM_THREADS=8`. All sides record their hardware/software/thread environment, and the audit verifies consistency across all blocks for each side.
- **Host conditions:** the host is a shared interactive Windows workstation with no CPU pinning, no priority elevation, no process termination and no isolation. Process snapshots taken before each block are retained in `campaign_run.json`; they show Unity, Wazi Code, a Blender installer, Chrome processes and `opencode-cli` present. Block elapsed times were 117.519 s, 27.247 s, 20.281 s and 15.825 s. This contention is a first-order limitation, disclosed rather than hidden.

### 8.5 Statistics, strict verdicts and aggregation

| Quantity | Definition and rule |
|---|---|
| `T` per side per row | Pooled **median** of all valid per-rep wall-clock samples (n=120 for matched rows on every NYXO side and the reference; 120 for the NYXO-ONLY AOT row) |
| `S` (primary) | `median(T_ref) / median(T_NYXO)`; `S > 1` means NYXO is faster. `R_t = 1/S`; `R_throughput = P_NYXO / P_ref` is validated against `1/R_t` within 1e-3 relative |
| Dispersion | Per side/row: n, median, mean, sample standard deviation, min, max, P95, 95% median CI, all raw samples, per-block medians |
| Median CI | Distribution-free 95% order-statistic CI (exact binomial lower quantile for n <= 1024, normal approximation above 1024) |
| Ratio CI | Seeded percentile bootstrap, 2,000 resamples per side, computed separately for candidate and baseline and combined into `median(base*)/median(cand*)`; 2.5/97.5 linear percentiles. Seed = first 64 bits (big-endian) of SHA-256 of `"<row id>\|m7\|python_m5"` for side-vs-reference and of `"<row id>\|<candidate>\|<baseline>"` for contrasts |
| Primary test | Two-sided tie- and continuity-corrected normal-approximation Mann-Whitney U on pooled per-rep samples; threshold `p < 0.01` |
| Diagnostic test | Two-sided Welch t statistic with normal-approximation p, reported alongside; it is **not** used for verdicts |
| Other reported statistics | Mann-Whitney U, z, rank-biserial correlation, Welch t, degrees of freedom, Welch p, mean difference in ms, per-block median ratios, geometric mean of per-block median ratios |
| Close comparisons | Flagged when `0.95 <= S <= 1.05`; the audit requires at least 101 pooled repetitions on every close side (always 120 here) |
| Win / Loss / Tie | **NYXO WIN** iff `S > 1` AND bootstrap CI low `> 1` AND Mann-Whitney `p < 0.01`. **NYXO LOSS** iff `S < 1` AND bootstrap CI high `< 1` AND `p < 0.01`. **STATISTICAL TIE** otherwise. Ties are never promoted to wins; a point estimate on the "winning" side of 1 is still a tie if the CI/`p` rule fails |
| NYXO-ONLY / INVALID | `NYXO-ONLY` when no external reference exists and self-checks pass; never a win or loss. `INVALID` if any validation/correctness check fails |
| Aggregation | Only per-tier and per-domain geometric means of `S` with explicit `n`; the all-matched-row geomean, when shown, is labeled context only and is never a headline or cross-tier claim |
| Contrasts | Same strict WIN/LOSS/TIE thresholds relabelled FASTER/SLOWER/NO SIGNIFICANT DIFFERENCE; internal attribution only, never matched verdicts |

The strict rule is deliberately conservative and produces some verdicts that readers may find surprising: for example, on `m5.aig_legacy.matmul.256x256_f32` the point estimate is `S = 0.663074` with bootstrap CI `[0.595591, 0.975371]` (below 1), but Mann-Whitney `p = 0.01392` is above 0.01, so the row is a **STATISTICAL TIE**, not a loss. Similarly `m5.aig_legacy.mlp_relu.32x256x512_f32` has `S = 1.81117` with CI excluding 1, but `p = 0.0177`, so it is a tie; and `m5.aig_legacy.embedding.1024x64_idx32x8_f32` has `p = 0.001879` but CI `[0.942892, 1.74929]` crosses 1, so it is a tie. These outcomes illustrate why all three parts of the pre-registered rule are binding; the raw statistics are reported for every row in section 9 and the appendix.

### 8.6 Correctness and validation gates (before timing eligibility)

A row's timing is eligible for any WIN/LOSS classification only after the protocol's correctness and metadata checks pass on every side; any failure makes the row INVALID and fails the audit. The independent comparator/auditor re-parses the 20 raw block files and performs 332 row checks across all five sides (including NYXO-ONLY). The check families are:

- **Raw data and arithmetic:** expected sample counts, warm-up counts, iterations and protocol schedule; recomputed medians/mean/std/min/max/P95/CIs/Mann-Whitney/Welch from raw samples; finite positive raw times; all derived numeric values finite.
- **Determinism:** fingerprints and deterministic extras constant across all four blocks on a side; deterministic fields match across blocks and matched sides; work-per-iteration and rate units constant.
- **Scalar exactness:** `sum_loop` results exact (`20000100000`), BigInt `50!` decimal string exact (`30414093201713378043612608166064768844377641568960512000000000000`), float loop bit-exact to CPython within the protocol row contract, cross-domain result exactly `55.0`. JIT rows must report `jit_compiled=true` and `jit_native_calls >= 30` (recorded 33).
- **Numeric fingerprints:** each tensor row's fingerprint must be deterministic across blocks, within `2e-4 * max(1, |nyxo|, |ref|) + 1e-5` of the manual NumPy reference on all four NYXO sides, and the four NYXO sides must agree pairwise within the same tolerance. Within a NYXO side, each legacy/UIR pair and the unfused/fused `elem_chain` pair must have **bit-identical** fingerprints; output determinism policy allows rounding differences across sides within protocol tolerance.
- **Metadata invariants:** declared engine/graph/UIR optimizer metadata matches the protocol (nodes after optimization, fused groups, UIR values, fused regions/ops, optimizer rounds, strategy selection, `optimizer_applied`); fused `elem_chain` requires `fused_regions_created >= 1`, `elementwise_ops_fused >= 5`, `optimizer_rounds >= 1`, while unfused carries all-zero optimizer counters; the cross-domain row requires planned strategy = actual strategy = `tensor-interpreter`; training requires `lowered_to_uir=false` (recorded truth, not a target claim).
- **Training:** identical parameter count (4,160) across NYXO sides and reference; loss strictly decreases; first and last measured losses match the reference within 1e-4 (`0.4343302547931671` -> `0.3816714882850647`).
- **AOT NYXO-ONLY self-checks:** `result_value=20000100000`, `aot_subprocess=true`, `aot_entry_printed_result=true`, `aot_instructions >= 1` (recorded 9), deterministic extras and no output fingerprint.
- **Throughput and close-comparison audit:** `work_per_iter`/`rate_unit` consistency, `R_throughput` equal to `1/R_t` within 1e-3 relative, and at least 101 pooled repetitions for every close comparison.

### 8.7 Integrity controls and disclosed design limitations

The campaign runner wrote `campaign_run.json` containing source hashes, side binary paths/hashes/sizes/mtimes, per-step commands/exit codes/elapsed times, raw-file SHA-256 values, environment values and before-block host snapshots. The comparator re-verifies all of it, plus 46 pinned historical hashes (Protocols 2.5/3.0/4.0/5.0/6.0 artifacts, harness sources, comparator/runner, raw M6 data, report/scorecards and frozen `release/nyxo.exe`), 15 current campaign source hashes, and 4 release-binary hashes. The campaign was run once, produced 20/20 exit-0 steps, and all 25 rows were valid on the first pass; no row was re-run, dropped or relabelled and no frozen artifact was edited. The complete artifact, raw-file, binary, source and frozen-history hash tables are in section 15.

Limitations inherent in this design, stated before the results:

- **Single host, shared load, single campaign.** There is no CPU pinning, no cgroup/VM isolation, no repeated campaign and no second hardware configuration. Block-level variance is large on this host (for example, the reference `sum_loop` block medians were `721.078, 27.5178, 28.0803, 16.8604` ms), so medians, bootstrap CIs and nonparametric tests mitigate but do not eliminate order/load effects; the `m6_frozen` re-measurement discrepancy in section 9.7 is direct evidence of this.
- **The methodology revision is asymmetric by construction.** `harness_m7` removes in-closure validation work that the old sides and the unchanged Python reference keep. That is why the 2x2 control exists; the controlled code effects (not the `total` contrast) are the valid attribution for Mission 7, and none of them is a matched external win.
- **The external reference is manual CPython/NumPy.** It is independently authored and executable, but it is not a deep-learning framework, autograd engine, GPU library or compiler. Results against it say nothing about PyTorch/TensorFlow/JAX/ONNX/llama.cpp performance, which were unavailable offline.
- **The suite is deliberately small and workload-specific.** Twenty-five rows cover one scalar JIT/interpreter loop family, a few tensor kernels, one training step and one AOT launch. They do not cover LLM inference, training throughput over many steps, memory-bandwidth-bound shapes, concurrency, GPU transfer or real models.
- **No GPU, energy, power or hardware-counter rows.** There are zero Protocol 7.0 GPU rows and no energy/performance-counter measurements. All results are wall-clock times on one Windows host.
- **Statistical scope.** The bootstrap is over per-rep samples pooled across blocks; block-to-block dependence is not modelled by an independent-resample bootstrap, which is why block medians and geometric means of block ratios are also retained, and why cross-campaign comparisons are descriptive only.

### 8.8 Deterministic bootstrap seeds and exact ratio-CI endpoints (primary `m7` vs `python_m5`)

The seed registry below is extracted from `comparison_m7.json`; each key is hashed with SHA-256, its first 64 bits interpreted big-endian as a `uint64` seed for `numpy.random.default_rng`, and 2,000 resamples are drawn per side. The final column gives the exact 95% percentile-bootstrap endpoints for `S` as stored in the frozen artifact.

| # | Benchmark | Bootstrap seed key | seed_uint64 | S 95% CI exact endpoints |
|---:|---|---|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | `m5.uir.scalar.sum_loop.interpreter\|m7\|python_m5` | 2615653401948964583 | [0.3360620566889837, 0.4483088080747461] |
| 1 | `m5.uir.scalar.sum_loop.jit` | `m5.uir.scalar.sum_loop.jit\|m7\|python_m5` | 6897142711057991215 | [17.577574600391543, 24.204504522841415] |
| 2 | `m5.uir.scalar.sum_loop.aot` | n.a. (NYXO-ONLY) | - | - |
| 3 | `m5.uir.bigint.factorial50.interpreter` | `m5.uir.bigint.factorial50.interpreter\|m7\|python_m5` | 15448648574701854843 | [0.18835616438356162, 0.5301001444288687] |
| 4 | `m5.uir.scalar.float_loop.jit` | `m5.uir.scalar.float_loop.jit\|m7\|python_m5` | 8978717198939747796 | [9.282779731325249, 11.885760939663305] |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | `m5.uir.cross_domain.scalar_tensor_mix\|m7\|python_m5` | 6315006281197357414 | [0.8828828828828829, 1.1535505430242268] |
| 6 | `m5.uir.tensor.elem_chain.unfused` | `m5.uir.tensor.elem_chain.unfused\|m7\|python_m5` | 13701124753432284420 | [0.8359503116786003, 1.1654801551381326] |
| 7 | `m5.uir.tensor.elem_chain.fused` | `m5.uir.tensor.elem_chain.fused\|m7\|python_m5` | 12844783782765189529 | [1.5074218638791523, 2.3670794598330107] |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | `m5.train.linear_mse_step.b32x64_f32\|m7\|python_m5` | 2577372140400323388 | [0.34421777328501624, 0.5150976909413855] |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | `m5.aig_legacy.matmul.256x256_f32\|m7\|python_m5` | 13943436343285546176 | [0.5955906403321173, 0.9753705298339284] |
| 10 | `m5.aig_uir.matmul.256x256_f32` | `m5.aig_uir.matmul.256x256_f32\|m7\|python_m5` | 17416994021508877924 | [0.7016876833632272, 1.263923275197388] |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | `m5.aig_legacy.softmax.64x512_f32\|m7\|python_m5` | 4890399298549346297 | [2.1971311934780795, 2.5391480745705772] |
| 12 | `m5.aig_uir.softmax.64x512_f32` | `m5.aig_uir.softmax.64x512_f32\|m7\|python_m5` | 9660757515966888709 | [1.7598220458437202, 2.3725729236761257] |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | `m5.aig_legacy.layernorm.64x256_f32\|m7\|python_m5` | 8231724022372192580 | [5.408794329744148, 6.219570405727923] |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | `m5.aig_uir.layernorm.64x256_f32\|m7\|python_m5` | 7500464991388760822 | [5.411036036036037, 5.782509770724887] |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | `m5.aig_legacy.rmsnorm.64x256_f32\|m7\|python_m5` | 8058171278079627083 | [2.6105651105651106, 3.4570537123975247] |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | `m5.aig_uir.rmsnorm.64x256_f32\|m7\|python_m5` | 17917817537574080702 | [3.174348768930098, 3.4900990099009905] |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | `m5.aig_legacy.mlp_relu.32x256x512_f32\|m7\|python_m5` | 16724097799623259237 | [1.017564099761516, 3.713283498245752] |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | `m5.aig_uir.mlp_relu.32x256x512_f32\|m7\|python_m5` | 13940535021303489462 | [0.4117639507708768, 1.044063152238253] |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | `m5.aig_legacy.embedding.1024x64_idx32x8_f32\|m7\|python_m5` | 6086404252223089367 | [0.9428923943838607, 1.7492929307142453] |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | `m5.aig_uir.embedding.1024x64_idx32x8_f32\|m7\|python_m5` | 136247717485778808 | [0.7972508591065292, 1.579881656804734] |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | `m5.aig_legacy.attention_single_head.64x64_f32\|m7\|python_m5` | 16746712543186374929 | [1.3872354529037376, 1.5860246623605403] |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | `m5.aig_uir.attention_single_head.64x64_f32\|m7\|python_m5` | 11191432762211625420 | [1.2497282608695652, 1.5720594070437666] |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | `m5.aig_legacy.fused_elementwise.64x256_f32\|m7\|python_m5` | 2614034840270722542 | [0.8985719527791365, 1.6648032006920417] |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | `m5.aig_uir.fused_elementwise.64x256_f32\|m7\|python_m5` | 15930178222295727282 | [1.2294438504389107, 1.6877035798887643] |
## 9. Protocol 7.0 results

This section reports the complete frozen Protocol 7.0 outcome. `S = median(T_ref) / median(T_NYXO)` on the primary side, so `S > 1` means NYXO faster. All numbers are extracted from `benchmarks/ai/results/comparison_m7.json` / `.md` and `mission7_manifest.json`; nothing was recalculated by hand or cherry-picked. Protocol 7.0 is the only fresh benchmark campaign in Mission 7. Historical Protocols 3.0 and 6.0 are quoted only in clearly marked historical subsections and are never pooled with these numbers.

### 9.1 Primary side `m7` against the pinned external reference

`m7` is the current Mission 7 code measured with the Protocol 7.0 timing harness. The verdict record is **12 NYXO WIN / 3 NYXO LOSS / 9 STATISTICAL TIE + 1 NYXO-ONLY / 0 INVALID** across 24 matched rows and the one standalone-AOT NYXO-ONLY row. The all-matched-row geomean `S = 1.572902` is shown for context only and is **not** a cross-tier headline; the protocol reports per-tier and per-domain geomeans with `n`.

| Tier | Rows | Matched | NYXO-ONLY | WIN | LOSS | TIE | INVALID | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| runtime | 5 | 5 | 0 | 1 | 2 | 2 | 0 | 0.695734 (n=5) |
| native | 2 | 2 | 0 | 2 | 0 | 0 | 0 | 13.962 (n=2) |
| end-to-end | 2 | 1 | 1 | 0 | 1 | 0 | 0 | 0.465432 (n=1) |
| integrated | 16 | 16 | 0 | 9 | 0 | 7 | 0 | 1.66698 (n=16) |

| Domain | Rows | Matched | NYXO-ONLY | WIN | LOSS | TIE | INVALID | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G_unified_compiler_runtime` | 8 | 7 | 1 | 3 | 2 | 2 | 0 | 1.63903 (n=7) |
| `B_machine_learning_training` | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0.465432 (n=1) |
| `A_numerical_computing` | 16 | 16 | 0 | 9 | 0 | 7 | 0 | 1.66698 (n=16) |

**What won, lost and tied.** The headline is mixed rather than dominant:

- **Three scalar/training losses.** The UIR reference interpreter loses on `sum_loop` (`S = 0.391948`, 70.7666 ms vs 27.7369 ms, CI [0.336062, 0.448309], MW p reported as 0); BigInt factorial-50 loses (`S = 0.242268`, 0.0291 ms vs 0.00705 ms, CI [0.188356, 0.5301], p reported as 0); and the F32 CPU training step loses (`S = 0.465432`, 0.23215 ms vs 0.10805 ms, CI [0.344218, 0.515098], p reported as 0). These are the runtime-tier and end-to-end matched losses, and they keep the runtime tier geomean below 1.
- **Native tier wins against manual CPython, with an attribution caveat.** JIT `sum_loop` is `S = 19.2669` (1.64855 ms vs 31.7625 ms, CI [17.5776, 24.2045]); JIT `float_loop` is `S = 10.1178` (2.78255 ms vs 28.1532 ms, CI [9.28278, 11.8858]); both have 11/11 checks and JIT metadata `jit_compiled=true`, `jit_native_calls=33`. The five-side control in section 9.3 shows these wins are **not** attributable to Mission 7 code: `m7_baseline` also wins both native rows, and the controlled code/method contrasts are neutral or negative on JIT rows.
- **Fused `elem_chain` is the clean runtime-tier win.** `S = 1.76719` (0.40935 ms vs 0.7234 ms, CI [1.50742, 2.36708], 13/13 checks), while the unfused row is a tie (`S = 0.975839`, 0.8609 vs 0.8401 ms). On `m7`, fused is 52.451% faster than unfused with bit-identical output fingerprints; the controlled code contrast is positive on both fused and unfused rows (section 9.4), so this is one of the defensible Mission 7 code gains.
- **Integrated tensor tier:** 9 wins, 0 losses, 7 ties, geomean 1.666976 (n=16). The wins, given as `S` (legacy / UIR where both rows exist), are softmax (`2.38991` / `2.19455`), LayerNorm (`5.49894` / `5.48423`), RMSNorm (`3.29257` / `3.22037`), attention (`1.56608` / `1.295`) and the UIR `fused_elementwise` row (`1.30533`). All wins are against the manual NumPy/OpenBLAS reference, not against a framework.
- **Ties are never promoted.** Seven integrated rows and two runtime rows are statistical ties: cross-domain scalar/tensor mix `0.995475`; unfused `elem_chain` `0.975839`; legacy/UIR matmul `0.663074` and `1.02329`; legacy/UIR MLP `1.81117` and `0.509759`; legacy/UIR embedding `1.42298` and `0.942486`; legacy `fused_elementwise` `0.95312`. Several have point estimates above 1 (legacy MLP 1.811, legacy embedding 1.423, UIR matmul 1.023) or below 1 (legacy matmul 0.663, UIR MLP 0.510); the pre-registered CI + Mann-Whitney rule keeps them ties because one of the three requirements fails. Section 9.5 details those cases.
- **NYXO-ONLY standalone AOT:** median `7.7329 ms` over 120 subprocess launches, mean 8.05315, std 2.16976, min 5.4513, max 17.1817, P95 12.1738, CI [7.2563, 8.2308]; 9/9 checks; 9 AOT instructions; stdout parses to exact `20000100000`. It has no external reference and is never counted as a win or loss.

### 9.2 Complete primary table

The table below is the full 25-row primary result with all protocol statistics and check counts. `NYXO P50` and `Ref P50` are pooled medians in milliseconds; `n=120` on every row. `NYXO P50 95% CI` is the order-statistic median CI; `S 95% CI` is the seeded bootstrap CI for the ratio. Full mean/std/min/P95/max, Mann-Whitney U/z/rank-biserial, Welch diagnostics, mean differences, per-block medians and exact CI endpoints are in Table 15.2 (`t_primary_detail`), Table 15.3 (extras), Table 15.4 (checks), and the frozen JSON/CSV-equivalent manifest.

| # | Benchmark | Tier | Verdict | n | NYXO P50 | mean | std | min | P95 | max | NYXO P50 95% CI | Ref P50 | mean | std | min | P95 | max | Ref P50 95% CI | S | S 95% CI | MW p | Checks |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | runtime | NYXO LOSS | 120 | 70.7666 | 82.1403 | 36.2493 | 43.5406 | 155.999 | 238.593 | [64.5676, 77.5739] | 27.7369 | 155.233 | 316.36 | 10.5325 | 824.429 | 1417.25 | [24.5272, 29.9985] | 0.391948 | [0.336062, 0.448309] | 0 | 11/11 |
| 1 | `m5.uir.scalar.sum_loop.jit` | native | NYXO WIN | 120 | 1.64855 | 1.78991 | 0.360782 | 1.367 | 2.70284 | 2.8589 | [1.6093, 1.7105] | 31.7625 | 178.777 | 374.854 | 11.1414 | 949.78 | 2073.02 | [29.1494, 40.9999] | 19.2669 | [17.5776, 24.2045] | 0 | 11/11 |
| 2 | `m5.uir.scalar.sum_loop.aot` | end-to-end | NYXO-ONLY | 120 | 7.7329 | 8.05315 | 2.16976 | 5.4513 | 12.1738 | 17.1817 | [7.2563, 8.2308] | - | - | - | - | - | - | - | - | - | - | 9/9 |
| 3 | `m5.uir.bigint.factorial50.interpreter` | runtime | NYXO LOSS | 120 | 0.0291 | 0.034895 | 0.023683 | 0.0218 | 0.058105 | 0.2237 | [0.0264, 0.0293] | 0.00705 | 0.01045 | 0.005621 | 0.0051 | 0.018705 | 0.0219 | [0.0055, 0.0141] | 0.242268 | [0.188356, 0.5301] | 0 | 11/11 |
| 4 | `m5.uir.scalar.float_loop.jit` | native | NYXO WIN | 120 | 2.78255 | 2.91441 | 0.97083 | 1.5873 | 4.21721 | 6.9117 | [2.6587, 2.9431] | 28.1532 | 33.9995 | 15.0486 | 10.8815 | 63.4429 | 80.5906 | [26.0439, 34.1319] | 10.1178 | [9.28278, 11.8858] | 0 | 11/11 |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | runtime | STATISTICAL TIE | 120 | 0.01105 | 0.012583 | 0.006039 | 0.0072 | 0.021815 | 0.0419 | [0.0093, 0.0112] | 0.011 | 0.016188 | 0.011669 | 0.0072 | 0.03682 | 0.0504 | [0.0097, 0.0111] | 0.995475 | [0.882883, 1.15355] | 0.2183 | 12/12 |
| 6 | `m5.uir.tensor.elem_chain.unfused` | runtime | STATISTICAL TIE | 120 | 0.8609 | 1.12781 | 0.820635 | 0.5971 | 2.30188 | 5.9008 | [0.7861, 0.8898] | 0.8401 | 1.13184 | 0.637658 | 0.4745 | 2.63499 | 3.2268 | [0.7167, 0.9434] | 0.975839 | [0.83595, 1.16548] | 0.5116 | 14/14 |
| 7 | `m5.uir.tensor.elem_chain.fused` | runtime | NYXO WIN | 120 | 0.40935 | 0.478069 | 0.223577 | 0.2744 | 0.78218 | 1.95 | [0.3627, 0.4755] | 0.7234 | 1.12496 | 0.703089 | 0.545 | 2.50194 | 2.7268 | [0.6881, 0.8881] | 1.76719 | [1.50742, 2.36708] | 0 | 13/13 |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | end-to-end | NYXO LOSS | 120 | 0.23215 | 0.269008 | 0.102313 | 0.1384 | 0.509355 | 0.7627 | [0.2242, 0.2819] | 0.10805 | 0.121638 | 0.042523 | 0.0795 | 0.200475 | 0.2131 | [0.0873, 0.1198] | 0.465432 | [0.344218, 0.515098] | 0 | 13/13 |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | integrated | STATISTICAL TIE | 120 | 0.77005 | 1.0694 | 2.0797 | 0.4039 | 1.71506 | 19.1235 | [0.6829, 0.8068] | 0.5106 | 0.899754 | 0.949599 | 0.2965 | 1.9688 | 8.7483 | [0.4627, 0.7151] | 0.663074 | [0.595591, 0.975371] | 0.01392 | 14/14 |
| 10 | `m5.aig_uir.matmul.256x256_f32` | integrated | STATISTICAL TIE | 120 | 0.8909 | 0.984233 | 0.330207 | 0.5477 | 1.62342 | 2.4889 | [0.8433, 1.0226] | 0.91165 | 1.19487 | 2.17224 | 0.2952 | 2.18719 | 23.644 | [0.6203, 1.1494] | 1.02329 | [0.701688, 1.26392] | 0.3535 | 15/15 |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | integrated | NYXO WIN | 120 | 0.40035 | 0.391073 | 0.197325 | 0.1472 | 0.637275 | 1.3903 | [0.3817, 0.4212] | 0.9568 | 0.926344 | 0.41559 | 0.3169 | 1.56632 | 1.804 | [0.802, 0.9798] | 2.38991 | [2.19713, 2.53915] | 0 | 14/14 |
| 12 | `m5.aig_uir.softmax.64x512_f32` | integrated | NYXO WIN | 120 | 0.3765 | 0.384362 | 0.172416 | 0.1482 | 0.626955 | 1.5375 | [0.3673, 0.3955] | 0.82625 | 0.840827 | 0.346147 | 0.3977 | 1.36349 | 1.4265 | [0.668, 0.8924] | 2.19455 | [1.75982, 2.37257] | 0 | 15/15 |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | integrated | NYXO WIN | 120 | 0.047 | 0.05129 | 0.024699 | 0.0382 | 0.069865 | 0.2552 | [0.0416, 0.0479] | 0.25845 | 0.254535 | 0.092826 | 0.1213 | 0.43193 | 0.4499 | [0.2576, 0.2614] | 5.49894 | [5.40879, 6.21957] | 0 | 14/14 |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | integrated | NYXO WIN | 120 | 0.0444 | 0.055326 | 0.060461 | 0.0382 | 0.075115 | 0.6872 | [0.042, 0.0448] | 0.2435 | 0.245734 | 0.088712 | 0.1212 | 0.404685 | 0.5329 | [0.2407, 0.246] | 5.48423 | [5.41104, 5.78251] | 0 | 15/15 |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | integrated | NYXO WIN | 120 | 0.0323 | 0.037008 | 0.008378 | 0.0282 | 0.04991 | 0.059 | [0.0308, 0.0412] | 0.10635 | 0.111495 | 0.046924 | 0.052 | 0.18685 | 0.2782 | [0.1054, 0.1071] | 3.29257 | [2.61056, 3.45705] | 0 | 14/14 |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | integrated | NYXO WIN | 120 | 0.0329 | 0.037015 | 0.010742 | 0.0284 | 0.06268 | 0.0673 | [0.0303, 0.0334] | 0.10595 | 0.112092 | 0.043989 | 0.0534 | 0.180035 | 0.2313 | [0.1051, 0.1069] | 3.22037 | [3.17435, 3.4901] | 0 | 14/14 |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | integrated | STATISTICAL TIE | 120 | 2.68145 | 2.69011 | 0.801231 | 1.2417 | 3.94711 | 6.2202 | [2.5309, 2.8444] | 4.85655 | 15.416 | 20.0315 | 0.3975 | 59.6294 | 86.0133 | [2.7025, 10.739] | 1.81117 | [1.01756, 3.71328] | 0.0177 | 14/14 |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | integrated | STATISTICAL TIE | 120 | 2.1569 | 2.39434 | 0.763288 | 1.1192 | 3.74944 | 4.3646 | [2.0551, 2.4023] | 1.0995 | 14.4813 | 22.6306 | 0.389 | 63.6586 | 96.2239 | [0.911, 2.5718] | 0.509759 | [0.411764, 1.04406] | 0.03737 | 14/14 |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | integrated | STATISTICAL TIE | 120 | 0.01915 | 0.022688 | 0.009391 | 0.012 | 0.037605 | 0.0483 | [0.016, 0.03] | 0.02725 | 0.030234 | 0.014449 | 0.0125 | 0.05122 | 0.0729 | [0.0266, 0.0286] | 1.42298 | [0.942892, 1.74929] | 0.001879 | 13/13 |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | integrated | STATISTICAL TIE | 120 | 0.02695 | 0.02288 | 0.008956 | 0.0119 | 0.032 | 0.0593 | [0.0167, 0.0295] | 0.0254 | 0.02988 | 0.020488 | 0.0123 | 0.05083 | 0.1578 | [0.0231, 0.0267] | 0.942486 | [0.797251, 1.57988] | 0.13 | 13/13 |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | integrated | NYXO WIN | 120 | 0.17215 | 0.216383 | 0.119893 | 0.1186 | 0.448885 | 0.7268 | [0.1702, 0.1743] | 0.2696 | 0.251508 | 0.090899 | 0.1198 | 0.33982 | 0.637 | [0.2375, 0.271] | 1.56608 | [1.38723, 1.58603] | 5.7000e-05 | 15/15 |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | integrated | NYXO WIN | 120 | 0.18085 | 0.208176 | 0.109555 | 0.118 | 0.46458 | 0.6491 | [0.1485, 0.1856] | 0.2342 | 0.245285 | 0.093244 | 0.1306 | 0.430655 | 0.4876 | [0.2297, 0.2469] | 1.295 | [1.24973, 1.57206] | 1.0000e-06 | 14/14 |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | integrated | STATISTICAL TIE | 120 | 0.2965 | 0.278346 | 0.076202 | 0.1966 | 0.355525 | 0.6859 | [0.2213, 0.3175] | 0.2826 | 0.344496 | 0.117535 | 0.2067 | 0.55212 | 0.5665 | [0.279, 0.3857] | 0.95312 | [0.898572, 1.6648] | 1.6000e-05 | 15/15 |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | integrated | NYXO WIN | 120 | 0.2946 | 0.28508 | 0.080535 | 0.1873 | 0.442095 | 0.495 | [0.2229, 0.316] | 0.38455 | 0.36189 | 0.137791 | 0.1429 | 0.541415 | 0.5506 | [0.3697, 0.3859] | 1.30533 | [1.22944, 1.6877] | 0 | 14/14 |

### 9.3 Five sides versus the reference

All four NYXO sides pass every check (`0 INVALID`). The side rows are **not** independent matched experiments: they share the same eight workloads in different code/timing combinations and are designed for internal 2x2 attribution.

| Side | Role | WIN | LOSS | TIE | NYXO-ONLY | INVALID | Geomean S all matched (context only) | native | runtime | integrated | end-to-end |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `m7` | new mission code + Protocol 7.0 harness_m7 timing (primary candidate) | 12 | 3 | 9 | 1 | 0 | 1.5729 | 13.962 (n=2) | 0.695734 (n=5) | 1.66698 (n=16) | 0.465432 (n=1) |
| `oldmethod` | new mission code + frozen Protocol 6.0 harness timing (rebuilt control) | 11 | 9 | 4 | 1 | 0 | 1.08415 | 17.6625 (n=2) | 0.800836 (n=5) | 0.86354 (n=16) | 0.707597 (n=1) |
| `m6_frozen` | preserved Protocol 6.0 release binary built at bc0b1dc + Protocol 6.0 timing (baseline) | 2 | 15 | 7 | 1 | 0 | 0.67835 | 18.94 (n=2) | 0.421029 (n=5) | 0.526483 (n=16) | 0.545019 (n=1) |
| `m7_baseline` | pristine bc0b1dc source snapshot + Protocol 7.0 harness_m7 timing (control) | 11 | 9 | 4 | 1 | 0 | 1.09276 | 18.0303 (n=2) | 0.544822 (n=5) | 1.01856 (n=16) | 0.401374 (n=1) |

| # | Benchmark | Domain | Tier | m7 (P50 / S / verdict) | oldmethod | m6_frozen | m7_baseline | Ref P50 |
|---:|---|---|---|---|---|---|---|---:|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | G | runtime | 70.7666 / 0.391948 / NYXO LOSS | 77.1463 / 0.359536 / NYXO LOSS | 71.5778 / 0.387506 / NYXO LOSS | 71.9697 / 0.385396 / NYXO LOSS | 27.7369 |
| 1 | `m5.uir.scalar.sum_loop.jit` | G | native | 1.64855 / 19.2669 / NYXO WIN | 1.21 / 26.25 / NYXO WIN | 1.20625 / 26.3316 / NYXO WIN | 1.4912 / 21.3 / NYXO WIN | 31.7625 |
| 2 | `m5.uir.scalar.sum_loop.aot` | G | end-to-end | 7.7329 / n.a. / NYXO-ONLY | 7.21685 / n.a. / NYXO-ONLY | 6.2872 / n.a. / NYXO-ONLY | 6.671 / n.a. / NYXO-ONLY | - |
| 3 | `m5.uir.bigint.factorial50.interpreter` | G | runtime | 0.0291 / 0.242268 / NYXO LOSS | 0.0289 / 0.243945 / NYXO LOSS | 0.0413 / 0.170702 / NYXO LOSS | 0.02185 / 0.322654 / NYXO LOSS | 0.00705 |
| 4 | `m5.uir.scalar.float_loop.jit` | G | native | 2.78255 / 10.1178 / NYXO WIN | 2.36895 / 11.8843 / NYXO WIN | 2.06655 / 13.6233 / NYXO WIN | 1.8446 / 15.2625 / NYXO WIN | 28.1532 |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | G | runtime | 0.01105 / 0.995475 / STATISTICAL TIE | 0.0084 / 1.30952 / NYXO WIN | 0.01455 / 0.756014 / STATISTICAL TIE | 0.00635 / 1.73228 / NYXO WIN | 0.011 |
| 6 | `m5.uir.tensor.elem_chain.unfused` | G | runtime | 0.8609 / 0.975839 / STATISTICAL TIE | 0.7395 / 1.13604 / STATISTICAL TIE | 1.7576 / 0.477981 / NYXO LOSS | 1.60225 / 0.524325 / NYXO LOSS | 0.8401 |
| 7 | `m5.uir.tensor.elem_chain.fused` | G | runtime | 0.40935 / 1.76719 / NYXO WIN | 0.28655 / 2.52452 / NYXO WIN | 1.307 / 0.553481 / NYXO LOSS | 1.70205 / 0.425017 / NYXO LOSS | 0.7234 |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | B | end-to-end | 0.23215 / 0.465432 / NYXO LOSS | 0.1527 / 0.707597 / NYXO LOSS | 0.19825 / 0.545019 / NYXO LOSS | 0.2692 / 0.401374 / NYXO LOSS | 0.10805 |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | A | integrated | 0.77005 / 0.663074 / STATISTICAL TIE | 1.0129 / 0.504097 / NYXO LOSS | 1.12205 / 0.45506 / NYXO LOSS | 0.4833 / 1.05649 / STATISTICAL TIE | 0.5106 |
| 10 | `m5.aig_uir.matmul.256x256_f32` | A | integrated | 0.8909 / 1.02329 / STATISTICAL TIE | 1.6713 / 0.545474 / NYXO LOSS | 1.4286 / 0.638142 / NYXO LOSS | 0.58785 / 1.55082 / STATISTICAL TIE | 0.91165 |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | A | integrated | 0.40035 / 2.38991 / NYXO WIN | 0.58485 / 1.63597 / NYXO WIN | 0.8082 / 1.18386 / STATISTICAL TIE | 0.6293 / 1.52042 / NYXO WIN | 0.9568 |
| 12 | `m5.aig_uir.softmax.64x512_f32` | A | integrated | 0.3765 / 2.19455 / NYXO WIN | 0.55035 / 1.50132 / NYXO WIN | 0.8576 / 0.963444 / STATISTICAL TIE | 0.458 / 1.80404 / NYXO WIN | 0.82625 |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | A | integrated | 0.047 / 5.49894 / NYXO WIN | 0.1683 / 1.53565 / NYXO WIN | 0.24235 / 1.06643 / STATISTICAL TIE | 0.1451 / 1.78119 / NYXO WIN | 0.25845 |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | A | integrated | 0.0444 / 5.48423 / NYXO WIN | 0.1498 / 1.6255 / NYXO WIN | 0.2451 / 0.993472 / STATISTICAL TIE | 0.13255 / 1.83704 / NYXO WIN | 0.2435 |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | A | integrated | 0.0323 / 3.29257 / NYXO WIN | 0.1399 / 0.760186 / NYXO LOSS | 0.2059 / 0.516513 / NYXO LOSS | 0.0782 / 1.35997 / NYXO WIN | 0.10635 |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | A | integrated | 0.0329 / 3.22037 / NYXO WIN | 0.1484 / 0.713949 / NYXO LOSS | 0.2068 / 0.512331 / NYXO LOSS | 0.07825 / 1.35399 / NYXO WIN | 0.10595 |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | A | integrated | 2.68145 / 1.81117 / STATISTICAL TIE | 2.15965 / 2.24877 / NYXO WIN | 2.38725 / 2.03437 / STATISTICAL TIE | 2.4909 / 1.94972 / STATISTICAL TIE | 4.85655 |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | A | integrated | 2.1569 / 0.509759 / STATISTICAL TIE | 1.96635 / 0.559158 / STATISTICAL TIE | 2.5445 / 0.432108 / STATISTICAL TIE | 2.0877 / 0.526656 / STATISTICAL TIE | 1.0995 |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | A | integrated | 0.01915 / 1.42298 / STATISTICAL TIE | 0.1157 / 0.235523 / NYXO LOSS | 0.16805 / 0.162154 / NYXO LOSS | 0.0173 / 1.57515 / NYXO WIN | 0.02725 |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | A | integrated | 0.02695 / 0.942486 / STATISTICAL TIE | 0.1249 / 0.203363 / NYXO LOSS | 0.1862 / 0.136412 / NYXO LOSS | 0.02065 / 1.23002 / NYXO WIN | 0.0254 |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | A | integrated | 0.17215 / 1.56608 / NYXO WIN | 0.186 / 1.44946 / NYXO WIN | 0.32675 / 0.825096 / NYXO LOSS | 0.27395 / 0.984121 / NYXO LOSS | 0.2696 |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | A | integrated | 0.18085 / 1.295 / NYXO WIN | 0.1914 / 1.22361 / STATISTICAL TIE | 0.374 / 0.626203 / NYXO LOSS | 0.317 / 0.738801 / NYXO LOSS | 0.2342 |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | A | integrated | 0.2965 / 0.95312 / STATISTICAL TIE | 0.33975 / 0.831788 / STATISTICAL TIE | 2.92745 / 0.096535 / NYXO LOSS | 2.80305 / 0.100819 / NYXO LOSS | 0.2826 |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | A | integrated | 0.2946 / 1.30533 / NYXO WIN | 0.32695 / 1.17617 / NYXO WIN | 0.9939 / 0.38691 / NYXO LOSS | 1.13135 / 0.339904 / NYXO LOSS | 0.38455 |

Key observations from the five-side matrix:

- The primary side `m7` records 12/3/9 + 1 NYXO-ONLY (geomean 1.572902 context only), while `oldmethod` and `m7_baseline` both record 11/9/4 + 1 (geomeans 1.084148 and 1.092765). `m7` differs from `m7_baseline` by both code and timing method; section 9.4 separates them.
- **The preserved `m6_frozen` binary re-scores 2 WIN / 15 LOSS / 7 TIE + 1 NYXO-ONLY (geomean 0.678350)** in this fresh campaign, whereas the frozen historical Protocol 6.0 campaign recorded 6 WIN / 12 LOSS / 6 TIE + 1 NYXO-ONLY. The binary SHA-256 matches the historical `nyx_ai_bench_m6.exe`; this is a **run/context effect**, not a code change. It is disclosed prominently because it demonstrates that even unchanged rows can move across campaigns on this shared host. The historical Protocol 6.0 record remains frozen as history and is not merged with Protocol 7.0; neither are its two contaminated MLP wins reused.
- Per-tier side geomeans show where the movement occurs: for `m7` native 13.962 (n=2), runtime 0.695734 (n=5), integrated 1.66698 (n=16), end-to-end 0.465432 (n=1); for `m7_baseline` native 18.0303, runtime 0.544822, integrated 1.01856, end-to-end 0.401374; for `oldmethod` native 17.6625, runtime 0.800836, integrated 0.86354, end-to-end 0.707597; for `m6_frozen` native 18.94, runtime 0.421029, integrated 0.526483, end-to-end 0.545019.

### 9.4 Controlled contrasts and exact effect decomposition

The 2x2 contrasts answer what the Mission 7 code changed under the new timing (`code_new_method`), what the code changed under the old timing (`code_old_method`), what the timing revision changed on new code (`method_new_code`) and on old code (`method_old_code`), plus the combined `total`. All contrasts use the same strict statistical thresholds but are engineering attribution only; they are never matched wins.

| Contrast | Candidate vs baseline | Description | FASTER | SLOWER | NSD | INVALID | Geomean S (n=25) | native | runtime | integrated | end-to-end |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|
| `total` | `m7` vs `m6_frozen` | total measured effect: new code + Protocol 7.0 timing vs baseline binary + Protocol 6.0 timing | 16 | 3 | 6 | 0 | 2.22353 | 0.73717 (0F/2S/0N, n=2) | 1.6525 (2F/0S/3N, n=5) | 3.1662 (14F/0S/2N, n=16) | 0.83326 (0F/1S/1N, n=2) |
| `code_new_method` | `m7` vs `m7_baseline` | code effect under Protocol 7.0 timing (new code vs baseline code) | 12 | 4 | 9 | 0 | 1.4102 | 0.77437 (0F/1S/1N, n=2) | 1.277 (2F/1S/2N, n=5) | 1.6366 (10F/2S/4N, n=16) | 1.0002 (0F/0S/2N, n=2) |
| `code_old_method` | `oldmethod` vs `m6_frozen` | code effect under Protocol 6.0 timing (new code vs baseline code) | 15 | 0 | 10 | 0 | 1.55989 | 0.93255 (0F/0S/2N, n=2) | 1.9021 (2F/0S/3N, n=5) | 1.6402 (13F/0S/3N, n=16) | 1.0635 (0F/0S/2N, n=2) |
| `method_new_code` | `m7` vs `oldmethod` | timing-methodology effect on new code (Protocol 7.0 vs 6.0 timing) | 10 | 8 | 7 | 0 | 1.42544 | 0.79049 (0F/2S/0N, n=2) | 0.86876 (0F/3S/2N, n=5) | 1.9304 (10F/2S/4N, n=16) | 0.7835 (0F/1S/1N, n=2) |
| `method_old_code` | `m7_baseline` vs `m6_frozen` | timing-methodology effect on baseline code (Protocol 7.0 vs 6.0 timing) | 11 | 2 | 12 | 0 | 1.57674 | 0.95197 (0F/1S/1N, n=2) | 1.294 (0F/0S/5N, n=5) | 1.9347 (11F/1S/4N, n=16) | 0.83311 (0F/0S/2N, n=2) |

**Exact decomposition check.** The comparator confirms `total = code(new method) x method(old code) = code(old method) x method(new code)` on all 25 rows; the maximum relative residual is `2.195e-16`, far inside the required `1e-9`.

| # | Benchmark | m7 ms | oldmethod ms | m6_frozen ms | m7_baseline ms | total m7/m6 | code(new method) | method(old code) | code(old method) | method(new code) | max identity residual |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | 70.7666 | 77.1463 | 71.5778 | 71.9697 | 1.01146 | 1.017 | 0.994556 | 0.92782 | 1.09015 | 2.195e-16 |
| 1 | `m5.uir.scalar.sum_loop.jit` | 1.64855 | 1.21 | 1.20625 | 1.4912 | 0.731704 | 0.904552 | 0.808912 | 0.996901 | 0.733978 | 0.000e+00 |
| 2 | `m5.uir.scalar.sum_loop.aot` | 7.7329 | 7.21685 | 6.2872 | 6.671 | 0.813046 | 0.862678 | 0.942467 | 0.871183 | 0.933266 | 1.110e-16 |
| 3 | `m5.uir.bigint.factorial50.interpreter` | 0.0291 | 0.0289 | 0.0413 | 0.02185 | 1.41924 | 0.750859 | 1.89016 | 1.42907 | 0.993127 | 0.000e+00 |
| 4 | `m5.uir.scalar.float_loop.jit` | 2.78255 | 2.36895 | 2.06655 | 1.8446 | 0.742682 | 0.662917 | 1.12032 | 0.872349 | 0.851359 | 1.110e-16 |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | 0.01105 | 0.0084 | 0.01455 | 0.00635 | 1.31674 | 0.574661 | 2.29134 | 1.73214 | 0.760181 | 1.686e-16 |
| 6 | `m5.uir.tensor.elem_chain.unfused` | 0.8609 | 0.7395 | 1.7576 | 1.60225 | 2.04158 | 1.86113 | 1.09696 | 2.37674 | 0.858985 | 2.175e-16 |
| 7 | `m5.uir.tensor.elem_chain.fused` | 0.40935 | 0.28655 | 1.307 | 1.70205 | 3.19287 | 4.15793 | 0.767898 | 4.56116 | 0.700012 | 1.391e-16 |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | 0.23215 | 0.1527 | 0.19825 | 0.2692 | 0.853974 | 1.15959 | 0.736441 | 1.2983 | 0.657764 | 1.110e-16 |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | 0.77005 | 1.0129 | 1.12205 | 0.4833 | 1.45711 | 0.627622 | 2.32164 | 1.10776 | 1.31537 | 1.524e-16 |
| 10 | `m5.aig_uir.matmul.256x256_f32` | 0.8909 | 1.6713 | 1.4286 | 0.58785 | 1.60355 | 0.659838 | 2.43021 | 0.854784 | 1.87597 | 1.385e-16 |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | 0.40035 | 0.58485 | 0.8082 | 0.6293 | 2.01873 | 1.57187 | 1.28428 | 1.38189 | 1.46085 | 0.000e+00 |
| 12 | `m5.aig_uir.softmax.64x512_f32` | 0.3765 | 0.55035 | 0.8576 | 0.458 | 2.27782 | 1.21647 | 1.87249 | 1.55828 | 1.46175 | 1.950e-16 |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | 0.047 | 0.1683 | 0.24235 | 0.1451 | 5.15638 | 3.08723 | 1.67023 | 1.43999 | 3.58085 | 0.000e+00 |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | 0.0444 | 0.1498 | 0.2451 | 0.13255 | 5.52027 | 2.98536 | 1.84911 | 1.63618 | 3.37387 | 0.000e+00 |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | 0.0323 | 0.1399 | 0.2059 | 0.0782 | 6.37461 | 2.42105 | 2.63299 | 1.47177 | 4.33127 | 1.393e-16 |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | 0.0329 | 0.1484 | 0.2068 | 0.07825 | 6.28571 | 2.37842 | 2.64281 | 1.39353 | 4.51064 | 0.000e+00 |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | 2.68145 | 2.15965 | 2.38725 | 2.4909 | 0.890283 | 0.928938 | 0.958389 | 1.10539 | 0.805404 | 0.000e+00 |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | 2.1569 | 1.96635 | 2.5445 | 2.0877 | 1.1797 | 0.967917 | 1.2188 | 1.29402 | 0.911656 | 0.000e+00 |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 0.01915 | 0.1157 | 0.16805 | 0.0173 | 8.77546 | 0.903394 | 9.71387 | 1.45246 | 6.04178 | 2.024e-16 |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 0.02695 | 0.1249 | 0.1862 | 0.02065 | 6.90909 | 0.766234 | 9.01695 | 1.49079 | 4.63451 | 0.000e+00 |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | 0.17215 | 0.186 | 0.32675 | 0.27395 | 1.89805 | 1.59135 | 1.19274 | 1.75672 | 1.08045 | 1.170e-16 |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | 0.18085 | 0.1914 | 0.374 | 0.317 | 2.06801 | 1.75283 | 1.17981 | 1.95402 | 1.05834 | 0.000e+00 |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | 0.2965 | 0.33975 | 2.92745 | 2.80305 | 9.87336 | 9.45379 | 1.04438 | 8.61648 | 1.14587 | 1.799e-16 |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | 0.2946 | 0.32695 | 0.9939 | 1.13135 | 3.37373 | 3.84029 | 0.878508 | 3.03991 | 1.10981 | 0.000e+00 |

Reading the contrasts honestly:

- **`total` is inflated by the timing revision and must not be presented as a pure speedup.** `m7` vs `m6_frozen` is 16 FASTER / 3 SLOWER / 6 NSD, geomean 2.223529; the three slower rows are JIT `sum_loop` (`S = 0.731704`), JIT `float_loop` (`S = 0.742682`) and the training step (`S = 0.853974`). The large integrated-tier ratio (3.16625; 14F/0S/2N) and runtime-tier ratio (1.6525; 2F/0S/3N) combine code and method effects.
- **The code effect under Protocol 7.0 timing (`m7` vs `m7_baseline`) is 12 FASTER / 4 SLOWER / 9 NSD, geomean 1.410204.** By tier: native 0F/1S/1N (`0.774366`); runtime 2F/1S/2N (`1.277`); integrated 10F/2S/4N (`1.63659`); end-to-end 0F/0S/2N (`1.00018`). The four significantly slower rows are JIT `float_loop` (`0.662917`), cross-domain scalar/tensor mix (`0.574661`), legacy matmul (`0.627622`) and UIR matmul (`0.659838`). The twelve significantly faster rows are runtime `elem_chain` unfused (`1.86113`) and fused (`4.15793`), plus the integrated rows: both softmax, both LayerNorm, both RMSNorm, both attention, and both `fused_elementwise` rows (legacy and UIR). The per-row classification is in the contrast matrix below; no row is moved between classes. The controlled code effect confirms real gains in the fused elementwise/row-kernel paths and in the attention/softmax/normalization rows, while also disclosing that matmul, embedding, MLP and JIT code effects were not uniformly positive under this timing.
- **The code effect under old timing (`oldmethod` vs `m6_frozen`) is 15 FASTER / 0 SLOWER / 10 NSD, geomean 1.559890.** That is consistent in direction with the new-timing code effect on the integrated rows (10 faster under new timing vs 13 faster under old timing), though the per-row counts differ. `oldmethod` is not an external-reference win column.
- **The timing-methodology effect is large and not uniform.** On new code (`m7` vs `oldmethod`): 10 FASTER / 8 SLOWER / 7 NSD, geomean 1.425439. On old code (`m7_baseline` vs `m6_frozen`): 11 FASTER / 2 SLOWER / 12 NSD, geomean 1.576743. The revision speeds up many integrated short rows because validation/finiteness/cloning/fingerprinting moved outside the timed closure, but it also measures slower on some rows, including a systematic anomaly on the native JIT rows. This is precisely why the protocol added the five-side control and why the `total` number cannot be treated as code performance.
- **By-tier contrast tables** are included below for completeness; they sum the same rows and contain no additional measurements.

### Contrast `total` — total measured effect: new code + Protocol 7.0 timing vs baseline binary + Protocol 6.0 timing

| Group | Rows | FASTER | SLOWER | NSD | INVALID | Geomean S |
|---|---:|---:|---:|---:|---:|---:|
| tier: native | 2 | 0 | 2 | 0 | 0 | 0.737172 |
| tier: runtime | 5 | 2 | 0 | 3 | 0 | 1.65246 |
| tier: integrated | 16 | 14 | 0 | 2 | 0 | 3.16625 |
| tier: end-to-end | 2 | 0 | 1 | 1 | 0 | 0.833258 |
| domain: `G_unified_compiler_runtime` | 8 | 2 | 2 | 4 | 0 | 1.23592 |
| domain: `B_machine_learning_training` | 1 | 0 | 1 | 0 | 0 | 0.853974 |
| domain: `A_numerical_computing` | 16 | 14 | 0 | 2 | 0 | 3.16625 |

### Contrast `code_new_method` — code effect under Protocol 7.0 timing (new code vs baseline code)

| Group | Rows | FASTER | SLOWER | NSD | INVALID | Geomean S |
|---|---:|---:|---:|---:|---:|---:|
| tier: native | 2 | 0 | 1 | 1 | 0 | 0.774366 |
| tier: runtime | 5 | 2 | 1 | 2 | 0 | 1.277 |
| tier: integrated | 16 | 10 | 2 | 4 | 0 | 1.63659 |
| tier: end-to-end | 2 | 0 | 0 | 2 | 0 | 1.00018 |
| domain: `G_unified_compiler_runtime` | 8 | 2 | 2 | 4 | 0 | 1.07297 |
| domain: `B_machine_learning_training` | 1 | 0 | 0 | 1 | 0 | 1.15959 |
| domain: `A_numerical_computing` | 16 | 10 | 2 | 4 | 0 | 1.63659 |

### Contrast `code_old_method` — code effect under Protocol 6.0 timing (new code vs baseline code)

| Group | Rows | FASTER | SLOWER | NSD | INVALID | Geomean S |
|---|---:|---:|---:|---:|---:|---:|
| tier: native | 2 | 0 | 0 | 2 | 0 | 0.932548 |
| tier: runtime | 5 | 2 | 0 | 3 | 0 | 1.90209 |
| tier: integrated | 16 | 13 | 0 | 3 | 0 | 1.6402 |
| tier: end-to-end | 2 | 0 | 0 | 2 | 0 | 1.06351 |
| domain: `G_unified_compiler_runtime` | 8 | 2 | 0 | 6 | 0 | 1.44361 |
| domain: `B_machine_learning_training` | 1 | 0 | 0 | 1 | 0 | 1.2983 |
| domain: `A_numerical_computing` | 16 | 13 | 0 | 3 | 0 | 1.6402 |

### Contrast `method_new_code` — timing-methodology effect on new code (Protocol 7.0 vs 6.0 timing)

| Group | Rows | FASTER | SLOWER | NSD | INVALID | Geomean S |
|---|---:|---:|---:|---:|---:|---:|
| tier: native | 2 | 0 | 2 | 0 | 0 | 0.790493 |
| tier: runtime | 5 | 0 | 3 | 2 | 0 | 0.86876 |
| tier: integrated | 16 | 10 | 2 | 4 | 0 | 1.9304 |
| tier: end-to-end | 2 | 0 | 1 | 1 | 0 | 0.783498 |
| domain: `G_unified_compiler_runtime` | 8 | 0 | 5 | 3 | 0 | 0.856126 |
| domain: `B_machine_learning_training` | 1 | 0 | 1 | 0 | 0 | 0.657764 |
| domain: `A_numerical_computing` | 16 | 10 | 2 | 4 | 0 | 1.9304 |

### Contrast `method_old_code` — timing-methodology effect on baseline code (Protocol 7.0 vs 6.0 timing)

| Group | Rows | FASTER | SLOWER | NSD | INVALID | Geomean S |
|---|---:|---:|---:|---:|---:|---:|
| tier: native | 2 | 0 | 1 | 1 | 0 | 0.951968 |
| tier: runtime | 5 | 0 | 0 | 5 | 0 | 1.29402 |
| tier: integrated | 16 | 11 | 1 | 4 | 0 | 1.93466 |
| tier: end-to-end | 2 | 0 | 0 | 2 | 0 | 0.83311 |
| domain: `G_unified_compiler_runtime` | 8 | 0 | 1 | 7 | 0 | 1.15187 |
| domain: `B_machine_learning_training` | 1 | 0 | 0 | 1 | 0 | 0.736441 |
| domain: `A_numerical_computing` | 16 | 11 | 1 | 4 | 0 | 1.93466 |

| # | Benchmark | total | code_new_method | code_old_method | method_new_code | method_old_code |
|---:|---|---|---|---|---|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | 1.01146 NSD | 1.017 NSD | 0.92782 NSD | 1.09015 NSD | 0.994556 NSD |
| 1 | `m5.uir.scalar.sum_loop.jit` | 0.731704 S | 0.904552 NSD | 0.996901 NSD | 0.733978 S | 0.808912 S |
| 2 | `m5.uir.scalar.sum_loop.aot` | 0.813046 NSD | 0.862678 NSD | 0.871183 NSD | 0.933266 NSD | 0.942467 NSD |
| 3 | `m5.uir.bigint.factorial50.interpreter` | 1.41924 NSD | 0.750859 NSD | 1.42907 NSD | 0.993127 NSD | 1.89016 NSD |
| 4 | `m5.uir.scalar.float_loop.jit` | 0.742682 S | 0.662917 S | 0.872349 NSD | 0.851359 S | 1.12032 NSD |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | 1.31674 NSD | 0.574661 S | 1.73214 NSD | 0.760181 S | 2.29134 NSD |
| 6 | `m5.uir.tensor.elem_chain.unfused` | 2.04158 F | 1.86113 F | 2.37674 F | 0.858985 S | 1.09696 NSD |
| 7 | `m5.uir.tensor.elem_chain.fused` | 3.19287 F | 4.15793 F | 4.56116 F | 0.700012 S | 0.767898 NSD |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | 0.853974 S | 1.15959 NSD | 1.2983 NSD | 0.657764 S | 0.736441 NSD |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | 1.45711 F | 0.627622 S | 1.10776 NSD | 1.31537 F | 2.32164 F |
| 10 | `m5.aig_uir.matmul.256x256_f32` | 1.60355 F | 0.659838 S | 0.854784 NSD | 1.87597 F | 2.43021 F |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | 2.01873 F | 1.57187 F | 1.38189 F | 1.46085 F | 1.28428 F |
| 12 | `m5.aig_uir.softmax.64x512_f32` | 2.27782 F | 1.21647 F | 1.55828 F | 1.46175 F | 1.87249 F |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | 5.15638 F | 3.08723 F | 1.43999 F | 3.58085 F | 1.67023 F |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | 5.52027 F | 2.98536 F | 1.63618 F | 3.37387 F | 1.84911 F |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | 6.37461 F | 2.42105 F | 1.47177 F | 4.33127 F | 2.63299 F |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | 6.28571 F | 2.37842 F | 1.39353 F | 4.51064 F | 2.64281 F |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | 0.890283 NSD | 0.928938 NSD | 1.10539 F | 0.805404 S | 0.958389 NSD |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | 1.1797 NSD | 0.967917 NSD | 1.29402 F | 0.911656 S | 1.2188 NSD |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 8.77546 F | 0.903394 NSD | 1.45246 F | 6.04178 F | 9.71387 F |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 6.90909 F | 0.766234 NSD | 1.49079 NSD | 4.63451 F | 9.01695 F |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | 1.89805 F | 1.59135 F | 1.75672 F | 1.08045 NSD | 1.19274 F |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | 2.06801 F | 1.75283 F | 1.95402 F | 1.05834 NSD | 1.17981 NSD |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | 9.87336 F | 9.45379 F | 8.61648 F | 1.14587 NSD | 1.04438 NSD |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | 3.37373 F | 3.84029 F | 3.03991 F | 1.10981 NSD | 0.878508 S |

**JIT anomaly disclosure.** The five-side control does not support a claim that Mission 7 improved the native JIT rows. Under `code_new_method`, JIT `sum_loop` is `0.904552` (NSD) and JIT `float_loop` is `0.662917` (SLOWER). Under `method_new_code`, both JIT rows are significantly slower with the new harness (`sum_loop` `0.733978`, `float_loop` `0.851359`), even though the new harness removes work from the timed closure; on old code, `sum_loop` method contrast is `0.808912` (SLOWER) and `float_loop` `1.120320` (NSD). These directions are anomalous relative to the integrated rows and are reported as unresolved (likely an interaction of tiny per-call times, block/order load and timing granularity on a contended host). The native-tier wins versus CPython (S = 19.27 and 10.12) remain real for this campaign, but they are properties of the existing UIR JIT relative to manual CPython loops, not evidence of a Mission 7 JIT speedup. No JIT optimization claim is made.

**AOT movement disclosure.** The AOT row is NYXO-ONLY against the external reference, but it does participate in the NYXO-internal contrasts. Its medians are `7.7329 ms` (`m7`), `7.21685 ms` (`oldmethod`), `6.2872 ms` (`m6_frozen`) and `6.671 ms` (`m7_baseline`). All five contrasts on the AOT row are non-significant: total `0.813046` NSD, `code_new_method` `0.862678` NSD, `code_old_method` `0.871183` NSD, `method_new_code` `0.933266` NSD, `method_old_code` `0.942467` NSD. The AOT process-launch median rose relative to historical Protocol 6.0 (`6.2666 ms`), but this campaign gives no significant code or method effect; no AOT improvement claim is made.

### 9.5 Why ties occur: the strict rule in practice

The protocol's three-part rule (direction + bootstrap CI + Mann-Whitney `p < 0.01`) deliberately prevents turning noisy or borderline rows into wins. The primary ties and the reason each is a tie:

| Row | S | Bootstrap 95% CI | MW p | Why it is a TIE, not WIN/LOSS |
|---|---:|---|---:|---|
| `m5.uir.cross_domain.scalar_tensor_mix` | 0.995475 | [0.882883, 1.15355] | 0.2183 | Direction near 1, CI crosses 1, p > 0.01 |
| `m5.uir.tensor.elem_chain.unfused` | 0.975839 | [0.83595, 1.16548] | 0.5116 | Direction < 1 but CI crosses 1, p > 0.01 |
| `m5.aig_legacy.matmul.256x256_f32` | 0.663074 | [0.595591, 0.975371] | 0.01392 | Point estimate and CI are below 1, but MW p = 0.01392 > 0.01, so the loss criterion fails |
| `m5.aig_uir.matmul.256x256_f32` | 1.02329 | [0.701688, 1.26392] | 0.3535 | Direction > 1 but CI crosses 1 and p > 0.01 |
| `m5.aig_legacy.mlp_relu.32x256x512_f32` | 1.81117 | [1.01756, 3.71328] | 0.0177 | Direction > 1 and CI excludes 1, but MW p = 0.0177 > 0.01 (Welch diagnostic differs; not used) |
| `m5.aig_uir.mlp_relu.32x256x512_f32` | 0.509759 | [0.411764, 1.04406] | 0.03737 | Direction < 1 but CI crosses 1 (upper 1.044) and p > 0.01 |
| `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 1.42298 | [0.942892, 1.74929] | 0.001879 | Direction > 1 and p < 0.01, but CI upper crosses 1 (lower 0.943) |
| `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 0.942486 | [0.797251, 1.57988] | 0.13 | Direction < 1, CI crosses 1 and p > 0.01 |
| `m5.aig_legacy.fused_elementwise.64x256_f32` | 0.95312 | [0.898572, 1.6648] | 1.6e-05 | Direction < 1 and p < 0.01, but CI upper crosses 1 (1.665) |

The `m5.aig_legacy.matmul` row illustrates the cost of strict pre-registration: its point estimate and bootstrap CI sit below 1, yet the Mann-Whitney test at alpha 0.01 does not reject, so the protocol records a tie instead of upgrading the eyeballed direction. The protocol also reports Welch t as a diagnostic; for several rows the Welch and Mann-Whitney indications differ (for example `m5.uir.cross_domain.scalar_tensor_mix` has Welch p = 0.002657 but MW p = 0.2183). The pre-registered primary test is Mann-Whitney, so those disagreements are disclosed in Table 15.2 and never used to flip a verdict.

### 9.6 NYXO-internal pair rows (supplementary only)

The nine pair rows (eight AIG legacy-vs-UIR pairs and `elem_chain` unfused-vs-fused) are supplementary timing deltas, never matched wins or losses. **All 36 pair rows across the four NYXO sides have bit-identical output fingerprints** (two members x nine pairs x four sides... each pair comparison verified on all four NYXO sides; the 36 internal pair rows = 4 sides x 9 pairs are all bit-identical). On the primary `m7` side:

| Pair | Kind | Legacy/unfused P50 ms | UIR/fused P50 ms | time ratio | delta % | MW p | fingerprint identical |
|---|---|---:|---:|---:|---:|---:|---|
| `attention_single_head.64x64_f32` | aig_legacy_vs_uir | 0.17215 | 0.18085 | 1.05054 | +5.054% | 0.6811 | True |
| `elem_chain` | elementwise_fusion | 0.8609 | 0.40935 | 0.475491 | -52.451% | 0 | True |
| `embedding.1024x64_idx32x8_f32` | aig_legacy_vs_uir | 0.01915 | 0.02695 | 1.40731 | +40.731% | 0.8905 | True |
| `fused_elementwise.64x256_f32` | aig_legacy_vs_uir | 0.2965 | 0.2946 | 0.993592 | -0.641% | 0.7917 | True |
| `layernorm.64x256_f32` | aig_legacy_vs_uir | 0.047 | 0.0444 | 0.944681 | -5.532% | 0.87 | True |
| `matmul.256x256_f32` | aig_legacy_vs_uir | 0.77005 | 0.8909 | 1.15694 | +15.694% | 3.0000e-06 | True |
| `mlp_relu.32x256x512_f32` | aig_legacy_vs_uir | 2.68145 | 2.1569 | 0.804378 | -19.562% | 0.001441 | True |
| `rmsnorm.64x256_f32` | aig_legacy_vs_uir | 0.0323 | 0.0329 | 1.01858 | +1.858% | 0.7462 | True |
| `softmax.64x512_f32` | aig_legacy_vs_uir | 0.40035 | 0.3765 | 0.940427 | -5.957% | 0.3149 | True |

| Pair | m7 delta% (p) | oldmethod delta% (p) | m6_frozen delta% (p) | m7_baseline delta% (p) | fingerprints bit-identical (all 4 sides) |
|---|---|---|---|---|---|
| `attention_single_head.64x64_f32` | +5.05% (p=0.6811) | +2.90% (p=0.8335) | +14.46% (p=0.5955) | +15.71% (p=0.1059) | True |
| `elem_chain` | -52.45% (p=0) | -61.25% (p=0) | -25.64% (p=7.0000e-06) | +6.23% (p=7.7000e-05) | True |
| `embedding.1024x64_idx32x8_f32` | +40.73% (p=0.8905) | +7.95% (p=0.005367) | +10.80% (p=0.001761) | +19.36% (p=0.001547) | True |
| `fused_elementwise.64x256_f32` | -0.64% (p=0.7917) | -3.77% (p=0.7037) | -66.05% (p=0) | -59.64% (p=0) | True |
| `layernorm.64x256_f32` | -5.53% (p=0.87) | -10.99% (p=0.2645) | +1.14% (p=0.06321) | -8.65% (p=0.4353) | True |
| `matmul.256x256_f32` | +15.69% (p=3.0000e-06) | +65.00% (p=1.8600e-04) | +27.32% (p=0.1467) | +21.63% (p=8.3600e-04) | True |
| `mlp_relu.32x256x512_f32` | -19.56% (p=0.001441) | -8.95% (p=0.05569) | +6.59% (p=0.8576) | -16.19% (p=4.6800e-04) | True |
| `rmsnorm.64x256_f32` | +1.86% (p=0.7462) | +6.08% (p=0.4943) | +0.44% (p=0.5916) | +0.06% (p=0.1516) | True |
| `softmax.64x512_f32` | -5.96% (p=0.3149) | -5.90% (p=0.0234) | +6.11% (p=0.4844) | -27.22% (p=2.0200e-04) | True |

Reading the pair data on `m7`:

- **`elem_chain` fusion is a clear win:** fused is 0.40935 ms vs unfused 0.8609 ms, a 52.451% time reduction (ratio 0.475491, MW p reported as 0), with bit-identical fingerprints.
- **AIG legacy -> UIR splits four faster and four slower, and only some deltas are statistically strong on `m7`.** UIR is faster on MLP (`-19.562%`, p = 0.001441), softmax (`-5.957%`, p = 0.3149), LayerNorm (`-5.532%`, p = 0.87) and `fused_elementwise` (`-0.641%`, p = 0.7917); UIR is slower on `matmul` (`+15.694%`, p = 3.0e-06), `embedding` (`+40.731%`, p = 0.8905), RMSNorm (`+1.858%`, p = 0.7462) and attention (`+5.054%`, p = 0.6811). Only matmul (`m7`) and MLP (`m7`) clear the pair p < 0.01 threshold in opposite directions; the other deltas are small or noisy and are not claimed as significant.
- **The sign and size of pair deltas vary across sides.** For example, `elem_chain` fusion is -52.45% on `m7`, -61.25% on `oldmethod`, -25.64% on `m6_frozen` and +6.23% on `m7_baseline` (where fused is 1.70205 ms vs unfused 1.60225 ms, p = 7.7e-05); AIG matmul UIR-vs-legacy deltas are +15.69%, +65.00%, +27.32% and +21.63% on the four sides respectively. The all-side table is the honest record: on this host, pair deltas are sensitive to code, timing method and block load. The controlled `code_new_method` contrast (section 9.4) is the right attribution for Mission 7 code, and the pair table is context for which path is faster within each side.

### 9.7 Before/after against the frozen historical campaigns (descriptive only)

The following comparison is **cross-campaign and descriptive**, not a controlled A/B result: the historical Protocol 6.0 campaign used the frozen Protocol 6.0 harness, a different run context, the same shared host at a different time and a different reference realization. It cannot be used to attribute code effects; the within-campaign 2x2 contrasts in section 9.4 are the valid attribution. It is included because the mission requires before/after context and the full history is part of the record.

| Row / aggregate | Historical Protocol 6.0 (frozen) | Protocol 7.0 primary `m7` | Direction / note |
|---|---|---|---|
| Overall matched verdicts | 6 WIN / 12 LOSS / 6 TIE + 1 ONLY (official); two MLP wins contaminated and not cited, honest non-anomalous 4/12/6 | 12 WIN / 3 LOSS / 9 TIE + 1 ONLY | Different timing method, re-scored `m6_frozen`, shared-host context; not a controlled delta |
| Runtime tier geomean | 0.548002 (n=5; 1W/4L/0T) | 0.695734 (n=5; 1W/2L/2T) | Runtime tier still loses overall |
| Native tier geomean | 14.278561 (n=2; 2W) | 13.962 (n=2; 2W) | JIT still wins vs CPython; Mission 7 code attribution neutral/negative |
| End-to-end tier geomean | 1.062716 (n=1; training tie; AOT ONLY 6.2666 ms) | 0.465432 (n=1; training loss; AOT ONLY 7.7329 ms) | Training moved from tie to loss; cross-campaign, not controlled |
| Integrated tier geomean | 0.718364 (n=16; official includes two contaminated MLP wins) | 1.666976 (n=16; 9W/0L/7T) | No contaminated rows cited; controlled code effect is 10F/2S/4NSD under new timing |
| `elem_chain` unfused | 1.677 ms vs 0.8101 ms, S=0.482950 LOSS | 0.8609 ms vs 0.8401 ms, S=0.975839 TIE | Tie in Protocol 7.0; code effect under new timing 1.86113 FASTER |
| `elem_chain` fused | 1.2119 ms vs 0.8398 ms, S=0.692961 LOSS | 0.40935 ms vs 0.7234 ms, S=1.76719 WIN | Reversed from loss to win; controlled `code_new_method` 4.15793 FASTER, fusion pair -52.45% |
| `aig_legacy.matmul` / `aig_uir.matmul` | 0.7836 vs 0.52665 ms, S=0.672090 LOSS / 1.1489 vs 0.67405 ms, S=0.586692 LOSS | 0.77005 vs 0.5106 ms, S=0.663074 TIE / 0.8909 vs 0.91165 ms, S=1.02329 TIE | Both ties now; controlled code effect (section 9.4) shows matmul slower under new timing |
| Training step | 0.1156 ms vs 0.12285 ms, S=1.062716 TIE (p=0.239529) | 0.23215 ms vs 0.10805 ms, S=0.465432 LOSS (p reported 0) | Moved from tie to loss; `lowered_to_uir=false` in both |
| Standalone AOT | 6.2666 ms median (NYXO-ONLY) | 7.7329 ms median (NYXO-ONLY) | NYXO-ONLY; contrasts all NSD; no improvement claim |

The historical Protocol 6.0 MLP rows (`6.177` and `3.685` wins) are contaminated by a bimodal Python/OpenBLAS reference anomaly and are **not cited as wins**. Protocol 7.0's fresh `m6_frozen` re-measurement is 2 WIN / 15 LOSS / 7 TIE + 1 NYXO-ONLY; that discrepancy is further evidence that cross-campaign deltas on this shared host are not a clean before/after estimator. The controlled before/after question for Mission 7 code is answered by `m7` vs `m7_baseline` and `oldmethod` vs `m6_frozen`, reported above.

### 9.8 Result disclosures checklist

- All 25 rows are reported; no row was excluded, no failed row was hidden (there were none), and no INVALID verdict exists.
- Every strict loss is shown with its ratio, CI, p-value, medians and metadata: interpreter `sum_loop`, BigInt factorial-50, and the CPU training step.
- Every tie is shown with the reason; ties are never called wins even when the point estimate is favorable.
- The primary side and every control side, all five contrasts, all 25 decomposition rows, all 9 pair rows across 4 sides, all check counts and all hashes are present in this report or its frozen `mission7_manifest.json`.
- Host contention, the timing-methodology asymmetry, the `m6_frozen` re-measurement discrepancy, the JIT methodology anomaly and the AOT movement are disclosed rather than explained away.
- No GPU result, framework comparison, or pooled cross-tier headline is claimed.
## 10. CPU, GPU, training, inference, memory and numerical results

This section separates **current Protocol 7.0 evidence** from **historical evidence** from earlier frozen protocols. Only Protocol 7.0 is current; Protocol 3.0 and Protocol 6.0 results are explicitly labeled historical and are never pooled with current results or used to claim current framework, GPU or training parity.

### 10.1 CPU execution results (current Protocol 7.0)

All Protocol 7.0 rows are CPU-resident. The NYXO sides run native Rust code (`nyx_uir`, `nyx_aig`, `nyx_tensor`, `nyx_autograd`, `nyx_nn`) plus NYXO-generated x86-64 machine code for the JIT and AOT rows; no external BLAS, NumPy, CUDA, ONNX Runtime or Python library is called inside a NYXO side. The CPU is an Intel Core i7-3770 (4 cores / 8 logical CPUs) with runtime-dispatched AVX1 kernels and scalar fallbacks; AVX2, FMA and NEON paths were not executed on this host.

| Execution path (Protocol 7.0 primary `m7`) | Tier | NYXO P50 ms | Reference P50 ms | S | Verdict | Correctness/evidence |
|---|---|---:|---:|---:|---|---|
| UIR scalar interpreter `sum_loop` | runtime | 70.7666 | 27.7369 | 0.391948 | **NYXO LOSS** | exact integer `20000100000`, 11/11 checks |
| UIR BigInt interpreter factorial(50) | runtime | 0.0291 | 0.00705 | 0.242268 | **NYXO LOSS** | exact decimal string, 11/11 checks; JIT/AOT ineligible |
| Cross-domain scalar+tensor mix | runtime | 0.01105 | 0.011 | 0.995475 | STATISTICAL TIE | exact `55.0`, 12/12 checks |
| F64 `elem_chain` unfused | runtime | 0.8609 | 0.8401 | 0.975839 | STATISTICAL TIE | fingerprint within tolerance, 14/14 checks |
| F64 `elem_chain` fused | runtime | 0.40935 | 0.7234 | 1.76719 | **NYXO WIN** | bit-identical to unfused, 13/13 checks; fused vs unfused -52.451% |
| UIR JIT integer `sum_loop` | native | 1.64855 | 31.7625 | 19.2669 | **NYXO WIN** | `jit_compiled=true`, `jit_native_calls=33`, exact result, 11/11 checks |
| UIR JIT float loop | native | 2.78255 | 28.15325 | 10.1178 | **NYXO WIN** | `jit_compiled=true`, `jit_native_calls=33`, bit-exact `2423401520123.5557`, 11/11 checks |
| Standalone UIR AOT `sum_loop` process launch | end-to-end | 7.7329 | n.a. | n.a. | **NYXO-ONLY** | 9/9 checks, 9 AOT instructions, exact stdout `20000100000`; no external reference |

The JIT wins are real measurements against manual CPython loops in this campaign, but the five-side control in section 9.4 shows they are **not** attributable to Mission 7 code: the baseline code also wins both native rows, and the controlled code contrast is neutral (`sum_loop`, NSD) or negative (`float_loop`, SLOWER). The AOT row measures one complete subprocess launch per sample (CreateProcess + MinGW CRT + `main` + stdout) and has no external executable reference; it is never counted as a win or loss, and its controlled contrasts are all non-significant.

The tensor rows are covered in sections 9.1-9.5: softmax, LayerNorm, RMSNorm, attention and UIR fused elementwise are strict wins against the manual NumPy reference, while matmul, MLP, embedding and legacy fused elementwise are strict ties. Legacy `aig` and UIR execution are both CPU paths; the AIG-to-UIR bridge does not add a GPU path. The integrated tier geomean is 1.666976 (n=16, 9W/0L/7T); the runtime tier geomean is 0.695734 (n=5, 1W/2L/2T); the native tier geomean is 13.962 (n=2, 2W).

**Compiler/runtime metadata verified by the comparator.** The JIT rows record `jit_compiled=true` and `jit_native_calls=33`; the protocol's metadata audit requires at least 30 native calls. The AOT row records `aot_subprocess=true`, `aot_instructions=9`, `aot_entry_printed_result=true`, and exit/self-check success. The fused `elem_chain` row records `planned_strategy=actual_strategy=\"tensor-interpreter\"`, `optimizer_applied=true`, `fused_regions_created=1`, `elementwise_ops_fused=5`, `optimizer_rounds=2`. The unfused row records `optimizer_applied=false` and all fusion counters zero. The training row records `lowered_to_uir=false`, which the comparator enforces as the current truth.

### 10.2 Memory plan and memory results

Protocol 7.0 records memory-plan metadata for the fused `elem_chain` row only; it is not a general memory benchmark and there are no GPU memory rows. On the `64x256` F64 input (16,384 elements, 131,072 bytes at 8 bytes/element):

| Fused `elem_chain` metadata | Value | Meaning |
|---|---:|---|
| `fused_regions_created` | 1 | The six-op chain was fused into one region. |
| `elementwise_ops_fused` | 5 | Five elementwise operations were folded into the region. |
| `optimizer_rounds` | 2 | Two optimizer rounds recorded. |
| `memory_slots_reused` | **0** | **No memory-slot reuse is claimed.** |
| `memory_peak_bytes` | 131,072 | Equals one full F64 input-sized buffer in this plan. |
| `memory_naive_bytes` | 131,072 | Equal to peak; no peak-memory reduction in this row. |

Fusion therefore improves execution time and preserves bit-identical output in the measured row, but it does **not** demonstrate memory-slot reuse or lower peak bytes here; that limitation is stated again in section 12. The training step has 4,160 parameters (Linear 64->64 with bias), deterministically recorded across all sides and the reference. Historical Protocol 3.0 reported weight-only quantized model weight bytes of 762,368 B for INT8 per-channel (1.895x smaller than the f32 linear weights) and 670,208 B for INT4 group-32 (2.155x smaller); those are historical memory accounting figures for weight-only linear weights, not a Protocol 7.0 measurement and not activation-memory savings.

### 10.3 Training results

**Current Protocol 7.0 (strict loss).** The complete training step is Linear(64->64, bias) forward on batch 32, MSE mean loss, reverse-mode backward and SGD (`lr=0.05`) update in F32. On `m7` the pooled medians are **0.23215 ms** for NYXO versus **0.10805 ms** for the manual NumPy reference, **S = 0.465432** (95% CI [0.344218, 0.515098], Mann-Whitney p reported as 0, 13/13 checks). It is a **NYXO LOSS** on all four NYXO sides: `oldmethod` 0.1527 ms (S=0.707597), `m6_frozen` 0.19825 ms (S=0.545019) and `m7_baseline` 0.2692 ms (S=0.401374). The parameter count is 4,160 on every side; loss strictly decreases from `0.4343302547931671` to `0.3816714882850647`, matching the reference within 1e-4. The execution path is `nyx_nn::Linear` + `nyx_nn::losses::mse_loss` + `nyx_autograd` + `Sgd` and is **not lowered to UIR** (`lowered_to_uir=false`). The controlled code contrast is neutral (`code_new_method` S=1.15959, NSD), while the timing-method contrast on new code is negative (`method_new_code` S=0.657764, SLOWER); no training speedup is claimed.

**Historical Protocol 3.0 (Domain B, different protocol/reference, not current).** The historical 75-row Protocol 3.0 campaign reported 9/9 Domain B wins with geomean S=3.441 against **manual NumPy training/gradcheck references** (not PyTorch, TensorFlow, JAX or PEFT). The row-level historical results were: `mlp.train_step` 4.3511, `mlp.forward_backward` 4.3504, `mlp.optimizer_step` 3.9171, `causal_lm.train_step` 1.8487, `gradcheck.mlp` 2.0894, `gradcheck.causal_lm` 1.6233, `causal_lm.lora_train_step` 1.5009, `trainer.grad_accum` 2.1273 and `trainer.checkpoint_roundtrip` 45.5516. Those results are frozen history and do not supersede the current Protocol 7.0 training loss. No GPU training was performed in either campaign, no AMP/mixed precision or distributed training exists, and there is no distributed/multi-GPU or PyTorch-class training comparison.

**Historical Protocol 6.0 context (descriptive only).** The frozen Protocol 6.0 campaign recorded the training step as a statistical tie at S=1.062716 (0.1156 vs 0.12285 ms, p=0.239529). Protocol 7.0 records a loss at S=0.465432. The two campaigns used different timing methods, different reference realizations and a shared contended host, and the re-scored `m6_frozen` binary also records a training loss in Protocol 7.0; this movement is disclosed as a cross-campaign/context and methodology difference, not as a clean code regression or improvement.

### 10.4 Inference results

**Current Protocol 7.0 has no full model-inference row.** Its integrated tier measures individual tensor graph workloads on CPU; it is not a language-model inference benchmark. The workspace tests and historical protocols cover the implemented CPU inference stack: `CausalLM`, `CausalLMEngine`/`QuantizedCausalLM`, KV-cache prefill/decode, greedy generation and streaming callbacks, plus format readers. The explicit OpenCL graph runtime (`nyx_aig::gpu`, `Graph.compile_gpu`/`run_gpu`) executes only the documented F32 subset and is covered by workspace tests, including a runtime test that skips explicitly if no OpenCL GPU is present; there is **no Protocol 7.0 GPU inference timing row**, no CPU/GPU speedup claim and no integration of OpenCL into UIR, autograd, training or `nyxo.ai`.

**Historical Protocol 3.0 model-inference comparison (not current, CPU only, ONNX Runtime CPU only).** Protocol 3.0 reported all 16 Domain C (`C_model_inference`) rows as wins with geomean S=5.421, using a CPU-only small random seed-7 model (295,552 parameters) and heterogeneous references:

- **13 model/engine rows versus ONNX Runtime 1.30.0 `CPUExecutionProvider`** on a hand-encoded ONNX graph exported from the same Safetensors checkpoint: module forward b1x32 **4.608**, b4x32 **2.324**; prefill t8/t32/t64 **6.283 / 4.443 / 2.206**; decode step ctx8/ctx32/ctx60 **9.748 / 7.098 / 6.222**; KV-cache decode 24 steps **11.461**; greedy generate 24 tokens **9.591**; engine forward **2.545**, engine decode **7.710**, engine generate **10.407**. These were run on CPUExecutionProvider only; no CUDA/TensorRT/GPU ONNX comparison exists, and the same checkpoint's logits matched within the declared tolerance with identical greedy token ids. This is a historical tiny-model, CPU-only result and does not establish current framework parity.
- **2 quantized model rows versus manual NumPy dequantize+matmul reference:** INT8 per-channel forward **S=6.368** (1.430 vs 9.106 ms), INT4 group-32 forward **S=4.018** (1.540 vs 6.188 ms); weight-only quantization, f32 activations. The Python side pre-dequantized once while NYXO dequantizes from cached packed panels inside the timed call (unequal work, disclosed in `STATUS.md`). No ONNX Runtime quantized model or llama.cpp comparison exists.
- **1 streaming row:** OpenAI-style SSE decode of 128 deltas **S=3.412** against a manual Python decoder.

The Protocol 3.0 campaign was run on 2026-12-28 with separate frozen artifacts (`benchmark_protocol_m3.json`, `results/comparison_m3.json`/`.md`, `mission3_manifest.json`, `MISSION_3_SCORECARD.md`) and is preserved unchanged; its SHA-256 is pinned in Protocol 7.0's historical hash list. It has no relation to the current Protocol 7.0 verdicts except as historical context.

### 10.5 GPU execution and CUDA status

**Current state (doctor and build facts).**

- **Protocol 7.0 has zero GPU rows.** All 25 rows are CPU-resident; UIR is CPU-only, autograd/training are CPU-only in this build, and the pinned reference is CPU NumPy/CPython.
- **CUDA is not compiled and cannot be claimed.** `nyxo ai doctor --json` records `cuda.available=false`, `driver_loaded=true` (driver version 9010), one enumerated `GeForce GT 730` (4 GiB, compute capability 2.1), and the reason that no CUDA kernels are compiled. No `nvcc`/CUDA toolkit is installed; no CUDA kernel was compiled, launched or timed in Mission 7. The driver merely lets OpenCL enumerate the device.
- **OpenCL 1.1 exists only as an explicit inference-only F32 path.** Doctor records `opencl_gpu.available=true` with the GT 730 (NVIDIA, driver 391.35, OpenCL C 1.1, 2 compute units, 1400 MHz, 4 GiB global, 49,152 B local, compiler available), excluding the Intel CPU OpenCL device. `nyx_tensor`/`nyx_aig::gpu` support raw F32 operations and an explicit F32 graph subset (`GpuCompiledGraph`) that rejects unsupported ops rather than falling back silently to CPU (`UnsupportedOp`). It is **not** wired into the UIR interpreter/JIT/AOT, `nyx_autograd`, `nyx_nn` training, `nyxo.ai` or the LLM/inference engine. Workspace tests exercise the graph runtime on a real device when present; no CPU-vs-GPU performance claim is made (no Protocol 7.0 GPU benchmark).

**Historical Protocol 3.0 OpenCL GPU rows (12 NYXO-ONLY rows, not current, not matched, not wins/losses).** Historical Protocol 3.0 executed raw OpenCL 1.1 F32 operations on the same GeForce GT 730, verified each row against a native CPU reference, and reported 12 `NYXO-ONLY` rows with **no GPU framework reference** (no CUDA, CuPy, PyOpenCL, PyTorch-GPU or TensorRT comparison). The headline times are OpenCL device/command timings and the end-to-end (e2e) column includes host overhead; they are not directly comparable to Protocol 7.0 in-process CPU medians.

| Historical Protocol 3.0 GPU row (OpenCL 1.1, GT 730) | Headline ms | e2e median ms | e2e 95% CI ms | Notes |
|---|---:|---:|---|---|
| `gpu.startup.open_context_cold` | 87.987 | n.a. | n.a. | Program build 5.905 ms |
| `gpu.startup.open_context_warm` | 67.934 | n.a. | n.a. | Program build 3.114 ms |
| `gpu.transfer.h2d_4MB_f32` | 1.548 | 2.112 | 1.973..2.225 | 4 MiB host-to-device |
| `gpu.transfer.d2h_4MB_f32` | 1.510 | 1.867 | 1.822..1.895 | 4 MiB device-to-host |
| `gpu.elementwise.add_1M_f32` | 1.004 | 1.222 | 1.098..1.788 | 1M F32 |
| `gpu.elementwise.silu_1M_f32` | 0.7762 | 0.9002 | 0.8665..0.9471 | 1M F32 |
| `gpu.gemv.1024x1024_f32` | 0.4154 | 0.5187 | 0.4893..0.5555 | 1024x1024 F32 |
| `gpu.gemm.512x512_f32` | 9.239 | 10.396 | 10.023..10.781 | 512x512 F32 |
| `gpu.reduction.sum_1M_f32` | 1.134 | 1.134 | 0.7868..1.565 | Last-stage kernel event 0.0061 ms |
| `gpu.softmax.256x1024_f32` | 0.3005 | 0.4253 | 0.3945..0.5331 | 256x1024 F32 |
| `gpu.layernorm.256x512_f32` | 0.2347 | 0.3247 | 0.3196..0.3370 | 256x512 F32 |
| `gpu.attention.4x4x128x64_f32` | 40.001 | 42.447 | 41.847..43.072 | 4x4x128x64 F32 |

Those 12 rows are historical Protocol 3.0 evidence only, never counted as wins or losses, and do not demonstrate GPU training, UIR GPU execution, CUDA support or current competitive GPU performance. Protocol 4.0 (historical, 2026-12-28) likewise had 11 rows: 10 matched CPU/toolchain rows and 1 AVI media row NYXO-ONLY, 3 wins / 4 losses / 3 ties, with no GPU training or GPU framework comparison; it is preserved but not merged into current evidence.

### 10.6 Numerical correctness and parity evidence

Current Protocol 7.0 validation is stronger than a single end-result check:

- **332/332 row checks pass, 0 failed; 11/11 global and 9/9 audit checks pass.** Every hardware/software/thread environment is consistent across the four blocks and five sides; every raw sample is finite and positive; every statistic is recomputed from raw samples within 2e-6 ms.
- **Scalar exactness:** `sum_loop` exact `20000100000`; BigInt factorial(50) exact decimal `30414093201713378043612608166064768844377641568960512000000000000`; float loop bit-exact to CPython at `2423401520123.5557`; cross-domain result exactly `55.0`; JIT metadata `jit_compiled=true` and `jit_native_calls=33`; AOT self-checks pass.
- **Tensor tolerance:** `|diff| <= 2e-4 * max(1, |nyxo|, |ref|) + 1e-5` on fingerprint fields (`numel`, `first`, `sum`, `abs_sum`) against the manual NumPy reference, checked on all four NYXO sides, with deterministic fingerprints constant across four blocks. On `m7` the fused and unfused `elem_chain` fingerprints are identical (`numel=16384`, `first=0.84851802824903`, `sum=15445.828879593264`, `abs_sum=15445.828879593264`); the NumPy reference differs only in the last decimal digits (`sum=15445.828879593406`, within tolerance).
- **Training checks:** identical parameter count 4,160; loss strictly decreases; first and last losses match the reference within 1e-4 on all four NYXO sides and the reference.
- **Pairwise parity:** all 36 internal pair rows (4 NYXO sides x 9 pairs) have **bit-identical** output fingerprints between legacy/UIR or unfused/fused members.
- **Shared evaluator parity:** the new `nyx_uir/tests/uir_core.rs` test `fused_and_unfused_f64_elementwise_math_are_bit_identical` and the five-side pair results confirm the unified fused elementwise evaluator preserves bit identity for F64 chains evaluated in `f64` and rounded once to the output dtype. **Iteration 3 update:** the all-F32 path is covered by `fused_f32_*` parity tests (every unary/binary/scalar/clamp op across tails and tiles, compound chains, periodic/strided/non-contiguous broadcasts and NaN/Inf/signed-zero edges against the unfused F32 chain, plus F64/mixed/`Const` path checks); UIR `pass_fuse` now fuses dtype-homogeneous F32 chains as well as F64, with a mixed-dtype no-fusion test.
- **SIMD correctness tests:** the five `vecmath` unit tests verify AVX1-vs-scalar agreement within committed ULP bounds (Exp 4, Tanh 4, Sigmoid 6, Silu 16) over a dense probe including NaN/Inf/signed-zero edges, all tail lengths 0..=17, binary/scalar/clamp kernels and bit-exact F32/F64 conversions; the five `simd_row_kernels` tests verify F32 softmax exp row, LayerNorm row and RMSNorm row against scalar/F64 references including extremes, zero and constant inputs; the five UIR tests cover broadcast batches over every op, incompatible-broadcast rejection, non-contiguous/offset inputs, deep-tree fallback and fused parity. All 522 workspace tests pass with 0 failed and 0 ignored.

**Limits of the numerical evidence.** These are bounded deterministic tests and audit checks, not a formal proof of IEEE-754 conformance or exhaustive fuzzing. AVX1 is the only vector instruction set executed; AVX2/FMA/NEON paths were not compiled/exercised on this host. The ULP tests probe documented ranges and special values rather than all 2^64 inputs. No GPU numerical parity result exists in Protocol 7.0; the OpenCL graph runtime is tested separately, and the historical Protocol 3.0 GPU rows used CPU-reference checks under their older protocol. No deep-learning-framework numerical parity is claimed because no such framework is installed. The only tolerances used are the committed protocol tolerances above; none was widened for Mission 7.
## 11. Security, reliability and integrity

This section records the engineering safety controls that exist in the repository and their limits. It is an evidence summary, **not** a formal security audit, penetration test or proof of correctness. The controls below are implemented in the current tree, exercised by the 522-test workspace suite or documented as inherited tested evidence; no new security audit was performed for Mission 7.

### 11.1 Compiler, verifier and runtime reliability

- **UIR verifier before execution.** The `nyx_uir` verifier checks SSA dominance, CFG and phi integrity, value types and tensor shapes, effect metadata and ownership/device/free rules before a module may execute. The optimizer re-verifies its input and output, so an optimization bug that breaks SSA/type/effect invariants is rejected rather than silently compiled. Verification failures surface as structured errors.
- **Explicit runtime traps.** Interpreter/JIT behavior for integer division/modulo by zero, negative integer exponent, invalid shift and `i64::MIN / -1` is defined and tested; traps are explicit status codes/errors rather than undefined machine behavior. Standalone AOT code checks its private-ABI trap status and does not silently fall back to an interpreter; unsupported constructs are rejected at compile time.
- **AOT/JIT fail-closed boundaries.** UIR AOT emits only the documented scalar subset and returns an explicit `Unsupported` error for BigInt, tensors, containers, closures, exceptions, general dynamic values, non-scalar parameters/returns and I/O beyond constant `Print`. There is **no hidden interpreter embedded in standalone AOT output**. The UIR JIT guards arguments, deoptimises/invalidates on guard mismatch, confirms native traps via the interpreter, bounds its code cache (doctor reports an 8,388,608 B limit; UIR config maximum 16 entries) and falls back to the interpreter only through the recorded tiered strategy when compilation is unavailable or invalidated. The legacy Tier 3 JIT is separate and its deoptimisation paths are independently tested. Strategy selection and fallback reasons are observable through `nyxo strategy`/`nyxo coverage` rather than hidden.
- **GPU graph fail-closed.** `GpuCompiledGraph::compile` accepts only the documented F32 subset and rejects unsupported operations, dtypes and shapes with `UnsupportedOp`/errors; it does not silently run rejected graphs on the CPU. `GpuContext::verify_execution()` self-test is required before GPU execution tests.
- **Scratch and generated-code handling.** AOT assembly/link steps run in a unique scratch directory that is cleaned up; JIT DLLs are loaded through explicit Win32 calls. Generated code is assembled/linked locally by MASM `ml64` and GNU `ld` from the repository's emitter, not downloaded.
- **Unsafe-code discipline.** Rust `unsafe` is confined to FFI/OS calls (for example Windows WinHTTP/OpenCL bindings, thread-pool/pointer operations in `nyx_tensor::cpu`) and SIMD intrinsics (notably `vecmath.rs`). The AVX1 kernels carry `SAFETY` comments and require prior runtime AVX detection, ordered bounds and live slices; public `vecmath` binary and conversion entry points use `assert!` length checks and are tested to panic before any pointer access on short slices. This is documented discipline and targeted tests, not a formal unsafe-code audit.

### 11.2 Model, checkpoint and format integrity

- **`nyxo.model.v1` checkpoints include SHA-256 integrity fields.** Inherited probes documented in the Project Eternity report verified that body modification is rejected (`checkpoint integrity check failed: optimizer sha256 ... does not match header ...`), header tampering is rejected (`checkpoint architecture is missing 'out_features'`), missing files raise an explicit `cannot read ...` error, weights-only checkpoints are rejected, and saving an unmerged LoRA model raises `NotImplementedError`. A valid checkpoint reloads with identical predictions/loss. Workspace checkpoint/format tests pass in the current 522-test run.
- **Format readers are validated subsets, not general parsers.** Safetensors read/write is checked against an independent valid fixture and 12 malformed fixtures; GGUF v3 is F32/F16/BF16 and Q8_0 read plus F32/F16/BF16 write/Q8_0 quantizer with explicit rejection of unsupported quant types, a rejected v2 file and 14 malformed files; the own ONNX executor handles only a documented operator subset (`MatMul, Gemm, Add, Sub, Mul, Div, Relu, Sigmoid, Tanh, Softmax, Reshape, Transpose, Constant`) and rejects unsupported graphs; tokenizer JSON is a ByteLevel BPE subset with 15 malformed fixtures. Unsupported format versions, truncation, bad offsets and malformed headers fail with explicit errors rather than panics.
- **Custom `ai.Model` checkpoint save/load remains unsupported** and is listed as a limitation, not hidden. ONNX is not a full ONNX Runtime replacement and GGUF/Hugging Face assets are not full ecosystem compatibility.

### 11.3 Transport, agents, sandbox and deployment integrity

- **Shared transport hardening (P13).** The built-in `WinHttpTransport` (Windows default) and `TcpHttpTransport` (plain-HTTP fallback) share header validation (rejects empty/non-token names and CR/LF/NUL values), URL validation (rejects whitespace/control/userinfo/unbracketed IPv6/invalid ports; restricts host characters; strips fragments; normalises `?`-only query; derives `Host` from the URL) and response framing validation. TCP never forwards caller-supplied `Host`, `Content-Length`, `Transfer-Encoding` or `Connection`; chunked decoding is overflow-safe and requires CRLF after chunk data; response status must be a three-digit 100-999 code. Seeded response-byte mutations never panic. WinHTTP uses `WINHTTP_FLAG_SECURE`, TLS 1.2/1.3, post-handshake security-flag rejection and the OS trust store with no insecure knob; connection reuse is enabled, cookies disabled, response size capped at 16 MiB and UTF-8 decoded incrementally. Live historical verification (2026-12-28, not rerun in Mission 7) recorded an HTTPS POST to `https://httpbin.org/post` returning HTTP 200, local self-signed/expired/wrong-host certificates rejected (Windows error 12175), and `https://example.com/` returning HTTP 405 over valid TLS.
- **Sandbox and permissions.** `SandboxPolicy::allow_network` defaults to `false` and is enforced whenever a sandbox is attached: a Network-capability tool is rejected at registration/`set_policy` and denied at execution (`PermissionDenied`) when `allow_network=false`; without a sandbox only an explicit Network capability grant applies. File-tool confinement uses path canonicalisation, **not an OS sandbox**, and therefore must not be treated as containment against hostile native code.
- **Audit redaction and tool accounting.** Audit-log redaction normalises `-`, `.` and spaces to `_` and masks `api_key`, `password`, `passwd`, `secret`, `token`, `authorization`, `credential`, `cookie`, `auth`, `key` and `pwd` forms while preserving benign names such as `query`, `computer`, `keyboard` and `monkey`. `ToolEvent` carries no arguments. Call-budget check-and-reserve is one mutex critical section; network/capability checks and cancellation are tested. API keys are read from environment variables at call time and never logged.
- **Tool/agent tests.** Mock/local-server provider tests cover retries, rate limits, SSE streaming, fragmented tool calls, structured errors, parallel tool batches, workflow checkpoints and cancellation. **No hosted LLM API call was made** because no API key is available; hosted-provider behavior remains untested. Non-Windows HTTPS is unavailable (plain HTTP fallback only); there is no proxy authentication, client-certificate, HTTP/2 or redirect support.
- **Deployment bundles and `nyxo verify`.** `nyxo deploy` writes an `app/` payload, launchers and a SHA-256 manifest; `nyxo verify` validates integrity, not authenticity. P13 verification uses `symlink_metadata` to reject symlinked `app`/payload/executable/intermediate components and non-regular files, and rejects malformed paths, duplicate entries, bad SHA/byte fields and AOT/executable mismatches. There is no code signing, no signature-based trust and no Windows installer/MSI; `--aot` fails explicitly when no C compiler is on `PATH`.
- **Media/JSON/data hardening.** `encode_pcm16` saturates `byte_rate`/`block_align` on hostile decoded metadata; `resample_linear` rejects non-finite/out-of-range output, caps at 100,000,000 frames, uses `checked_mul` and `try_reserve_exact`, and returns `MediaError::Format` instead of panicking/over-allocating. The JSON parser enforces strict errors for control characters, lone surrogates, malformed numbers, trailing data and nesting depth > 128. Seeded mutation tests (`security_hardening_test.rs` 10 tests, `json_fuzz_security.rs` 6, `data_fuzz_security.rs` 7, `media_fuzz_security.rs` 6, plus two bundle manifest/symlink CLI cases) exercise bounded deterministic corpora. They are **not** an exhaustive fuzzing campaign.
- **Resource limits and residual hazards.** The runtime has bounded caches/response sizes and explicit timeout/cancellation paths, but it is not hardened against every adversarial input or resource-exhaustion scenario; large tensor/model operations can still allocate large buffers and there is no process-level memory sandbox or capability-based OS containment. The HTTP server/agent stack is not a production hardened server. `nyxo.ai` and training are CPU-only, so GPU race conditions are outside the tested path; the OpenCL graph path has explicit self-tests but no formal concurrency verification.

### 11.4 Protocol, benchmark and repository integrity

Protocol 7.0 adds integrity controls on top of the compiler/runtime controls above:

- **Frozen history:** all 46 pinned historical protocol/artifact/harness hashes were re-verified unchanged; the five historical protocol files are unchanged; frozen `release/nyxo.exe` is untouched. No historical raw data or report was edited.
- **Campaign binding:** 15 current campaign source hashes, 4 release-binary hashes/sizes/mtimes, 20 raw block JSON files (with SHA-256), per-step exit codes/elapsed times, source/binary roles, environment values and before-block host snapshots are recorded in `campaign_run.json` and re-verified by the comparator. The 4 ABBA-like block orders and 5 sides are schema-checked; row sets/order are checked against the protocol.
- **Statistical/correctness audit:** 25/25 rows valid, 332/332 row checks passed, 0 failed, 11/11 global checks, 9/9 protocol-audit checks, `audit_ok=true`, 0 INVALID; exact decomposition identity on all 25 rows within 1e-9. The audit validates deterministic fields/extras across blocks, raw sample counts and arithmetic, tolerances, scalar exactness, training loss decrease, AOT self-checks and pair fingerprint parity.
- **No benchmark-specific shortcuts.** The workloads are inherited unchanged; no row was excluded, re-run, cherry-picked or relabelled; all losses, ties, anomalies and host-contention disclosures are present. Raw block files and the full machine-readable manifest are retained.

### 11.5 Repository hygiene

- The evidence commit `9e9efa0603a3f8bf2c958bb4bb3d7621e4527c87` was pushed to `origin/main` without force; no history was rewritten or deleted.
- The four pre-existing untracked entries (`benchmarks/python/`, `benchmarks/rust/`, `handoff.md`, `rustup-init.sh`) were preserved untouched and never staged. The `gh-pages` branch was not modified in Mission 7, and the static website still presents historical Protocol 6.0 content; it is not a Protocol 7.0 publication.
- No API keys, secrets, credentials or private data were added to the repository or report. Logs under `E:/nyxo-target/scratch_eternity/` are local scratch evidence and are referenced for reproduction but are not committed.

### 11.6 Residual security limitations

This project has **no** formal verification/proof, no independent full security audit, no penetration test, no exhaustive fuzzing, no OS-level sandbox, no code signing, no signed installer, no Windows MSI/packaging, no cross-platform security validation (only Windows 10 x86-64 was tested), no live hostile-network/hosted-provider test, and no production-grade parser hardening claim. The unsafe FFI/SIMD code is disciplined and tested but not formally audited. The `LICENSE` file at the repository root contains MIT text, while `README.md`, `PROJECT_COMPLETION.md` and ADR-0008 still state that the licence decision is unresolved and that no licence should be finalized without owner approval; that inconsistency remains unresolved and is reported in section 12 rather than treated as a legal conclusion. The controls above materially reduce silent-miscompilation and malformed-input risks; they do not justify describing NYXO as security-certified, production-hardened or world-leading.
## 12. Limitations, weaknesses and unmet goals

### 12.1 Bottom line: the target is not met

**The world-leading AI-first language, compiler and runtime target is NOT MET.** Mission 7 produced real, tested, measurable improvements and a new frozen, audited protocol, but the evidence does not support a world-leading claim. The decisive gaps are:

1. **No deep-learning-framework comparison exists.** The current 24 matched references are independent manual CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34 implementations. PyTorch, TensorFlow, JAX, PEFT, Transformers, FAISS, hnswlib, LangChain, LangGraph, llama.cpp, SciPy, Python ONNX, CuPy, PyOpenCL, Polars, PyArrow, DuckDB and PyAV are not installed in this offline environment. Winning or tying manual NumPy loops is **not** a claim of competing with PyTorch-class compilers, autograd engines or tensor libraries, and no result in this report may be cited as one. No C/C++ or Rust deep-learning-framework baseline was compiled or run.
2. **There is no usable GPU AI training path and no GPU execution in UIR.** The only GPU is a GeForce GT 730 (4 GiB, compute capability 2.1, OpenCL 1.1, 2 compute units, driver 391.35). CUDA is not compiled; no CUDA kernel was compiled, launched or timed; no CUDA toolkit/`nvcc` is installed. OpenCL 1.1 is an explicit inference-only F32 tensor/graph subset and is not wired into UIR, autograd, training, `nyxo.ai` or the LLM inference engine. Protocol 7.0 has **zero GPU rows**, and no GPU training, GPU memory or GPU energy result exists.
3. **CPU performance is mixed, not dominant.** Protocol 7.0's primary side records 12 WIN / 3 LOSS / 9 TIE against the manual reference. The runtime tier geomean is **0.695734** (5 rows: 1W/2L/2T). The UIR scalar interpreter loses `sum_loop` at S=0.391948 (70.7666 vs 27.7369 ms), BigInt factorial-50 loses at S=0.242268 (0.0291 vs 0.00705 ms), and the CPU training step loses at S=0.465432 (0.23215 vs 0.10805 ms). The controlled code contrast shows real gains in fused elementwise and row kernels but also negative movements in matmul, JIT float loop, cross-domain mix and training; the native JIT wins are inherited, not Mission 7 code gains.
4. **The native compiler is a scalar-subset compiler, not a general optimizing compiler.** UIR JIT/AOT cover only the documented strict scalar subset; AOT/JIT emit stack-slot SSA with **no register allocator** (see section 5). BigInt, strings beyond constant `Print`, containers, closures, exceptions, general I/O, tensors and non-scalar parameters are rejected and remain in the Rust interpreter/VM or separate `nyx_tensor` kernels. There is no GPU backend, tensor JIT/AOT or general dynamic runtime-helper table. `nyxo.ai`, LLM inference and training are **not lowered to UIR** (`lowered_to_uir=false` in the measured training row). The legacy C-transpiling AOT path cannot be exercised on this host because no C compiler is on `PATH` (`native_aot.available=false`). The legacy Tier 3 JIT is a separate pure-integer subset JIT, not a general optimizing backend for the AI stack.
5. **AI capabilities are tested subsets, not production parity.** Section 6 gives the full implemented/partial/unavailable matrix. Missing or partial items include GPU/autograd/training, PEFT/QLoRA tooling, activation quantisation/integer GEMM/quantised training, FlashAttention/paged attention, beam search, serving daemon, distributed/multi-GPU training, full GGUF/ONNX/Hugging Face/tokenizer support, custom `ai.Model` checkpoint save/load, full codec/ASR/TTS support, Parquet/Arrow/DuckDB/Polars, external vector-database adapters and hosted-LLM verification.
6. **The measurement environment was noisy and only one campaign exists.** The host was a shared interactive Windows 10 workstation with Unity, Wazi Code, a Blender installer, Chrome and other processes present, no CPU pinning, no priority elevation and no isolation. Block elapsed times were 117.519 s, 27.247 s, 20.281 s and 15.825 s. The preserved `m6_frozen` binary re-scored **2W/15L/7T + 1 NYXO-ONLY** versus the historical Protocol 6.0 campaign's **6W/12L/6T + 1 NYXO-ONLY**, the JIT timing-method contrast is anomalous, and the AOT median moved without a significant contrast. These are disclosed as run/context effects, not hidden or explained away.
7. **Product and ecosystem gaps remain.** There is no Windows installer or archive, the licence status is unresolved in the documentation despite an MIT-text `LICENSE` file at the repository root, the static website still shows Protocol 6.0 and was not republished for Protocol 7.0, there is no live VS Code GUI verification (headless smoke only), no target/package manager or full LSP, no full CPython standard-library parity, the `@web`/`@database` directives are unimplemented, and 80 pre-existing `nyx_runtime` compiler warnings remain.

### 12.2 Benchmark and measurement limitations

- **Reference class:** the matched reference is manual CPython/NumPy/OpenBLAS code, not a DL framework. The historical Protocol 3.0 ONNX Runtime 1.30.0 `CPUExecutionProvider` model rows were a small seed-7 model under a different frozen protocol; they are neither current Protocol 7.0 evidence nor a GPU or framework training comparison. The Protocol 6.0 MLP rows affected by a bimodal Python/OpenBLAS anomaly are contaminated and are **not** cited as wins; the official historical 6W/12L/6T+1 record is not presented without that disclosure.
- **Timing-methodology asymmetry:** Protocol 7.0 intentionally moved correctness/result-extraction/finiteness/fingerprint/cloning work outside the timed closure on `harness_m7`, while `oldmethod`/`m6_frozen` retain the Protocol 6.0 closure and the pinned Python reference keeps its O(1) in-closure assertion. The five-side 2x2 control quantifies this, but the unequal Python closure and the revision itself mean the `total` ratio (`m7` vs `m6_frozen`, geomean 2.223529) is **not** a pure code speedup and cannot be used as a framework-class performance claim.
- **Host contention and order effects:** no affinity, no priority boost, no VM/cgroup isolation, no process termination, no dedicated benchmark machine. Although the block orders are ABBA-like, pooled medians and nonparametric/bootstrap statistics are used, the contention produced wide CIs and block differences (for example the reference `sum_loop` block medians ranged from 721.078 ms to 16.8604 ms). The single campaign was kept frozen rather than rerun for a more favorable outcome.
- **Statistical scope:** the seeded bootstrap resamples pooled per-rep samples and does not model block-to-block dependence as a hierarchical random effect; the strict win rule requires all three of direction, bootstrap CI and Mann-Whitney p < 0.01, which yields ties where point estimates look favorable or unfavorable. Several primary ties (for example legacy matmul S=0.663074 but p=0.01392; legacy MLP S=1.81117 but p=0.0177; legacy embedding S=1.42298 with CI crossing 1) demonstrate why no tie may be promoted to a win. The audit checks protocol compliance and internal consistency, not external reproducibility on another host.
- **Coverage:** 25 rows cover scalar interpreter/JIT/BigInt/AOT, one F64 elementwise fusion pair, eight F32 tensor operations on two CPU graph paths, and one training step. They do not cover LLM inference, long training runs, memory-bandwidth-bound shapes, concurrency, GPU transfers, multi-GPU, energy/power/hardware counters or real datasets/models. No separate compile-time, launch-time, JIT-compile-time, memory-bandwidth or energy breakdown is reported for each tensor row; the AOT row is explicitly a complete subprocess e2e launch.
- **Cross-campaign comparisons are descriptive only:** Protocol 6.0 (and historical Protocol 3.0/4.0/5.0) results were measured under different protocols, harnesses, reference runs and host states. The controlled within-campaign 2x2 contrasts are the valid attribution for Mission 7; the before/after table in section 9.7 is not a controlled single-process A/B test. Protocol 2.5/3.0/4.0/5.0/6.0 were not rerun in Mission 7; their files were only hash-verified and their historical claims remain subject to their own recorded limitations.
- **No unavailable comparison was fabricated or approximated:** no result is claimed for PyTorch, TensorFlow, JAX, Triton, Mojo, Julia, PEFT, Transformers, FAISS, hnswlib, LangChain, LangGraph, llama.cpp, CuPy, PyOpenCL, SciPy, ONNX Runtime in Protocol 7.0, cuDF, Polars, PyArrow, DuckDB, PyAV, C++ or Rust frameworks. ONNX Runtime 1.30.0, pandas 3.0.5, Pillow 12.3.0 (historical Protocol 3.0 references only), OpenCV 5.0.0, ffmpeg 9.0.1 and RapidOCR 1.2.3 are installed but not used by Protocol 7.0; OpenCV/ffmpeg/RapidOCR are not used by any benchmark claim in this report.
- **Historical Protocol 4.0 caveat:** its 11 rows (10 matched + 1 AVI NYXO-ONLY) were 3W/4L/3T under a different protocol; they are preserved history and are not merged with current protocol results. Historical Protocol 3.0 domain geomeans (A 1.5765, B 3.4409, C 5.4212, D 1.6509, E 2.0292, F 2.1279) refer to its 63 matched rows and separate references; they must not be quoted as current Protocol 7.0 performance.

### 12.3 Native compiler, runtime and architectural limits

- **Stack-slot SSA, no register allocator:** UIR x86-64 AOT and JIT use fixed stack slots and explicit load/store lowering (section 5). They are real native code generators, not interpreters, but they are not optimizing register-allocating compilers comparable to LLVM/GCC-class backends. No Cranelift or LLVM is linked.
- **Scalar-subset restriction:** BigInt, dynamic values, tensors, containers, closures, exceptions, general I/O, non-scalar arguments/returns and unsupported scalar operations are compile-time rejections in UIR AOT; the JIT accepts a scalar subset, profiles hot functions, compiles to a DLL and falls back to the interpreter through recorded strategy where ineligible. There is no interpreter fallback hidden inside standalone AOT. Unproven integer parameters widen to `Rep::Big`/`Ty::BigInt` and become interpreter-only. AOT float-to-Int `cvttsd2si` differs from saturating Rust casts for out-of-range values (a known semantics caveat).
- **Legacy AOT unavailable:** the legacy C-emitting AOT path requires a C compiler through `NYXO_CC`/`PATH`; none is installed (`native_aot.available=false`). The `nyxo build --aot` legacy path and `nyxo deploy --aot` therefore cannot run on this host; the UIR MASM/COFF AOT and UIR JIT do work without a C compiler. The legacy Tier 3 JIT and UIR JIT are separate implementations; historical Tier 3 benchmark claims do not transfer to UIR.
- **No native BigInt/tensors/containers:** BigInt exists only through `num-bigint` in the interpreter; tensors and training rely on Rust `nyx_tensor`/`nyx_autograd`/`nyx_nn` rather than UIR AOT/JIT. There is no tensor AOT compiler in the current UIR pipeline. `nyx_autograd`/training are CPU-resident.
- **Fused evaluator memory behavior:** the fused `elem_chain` row creates one region and folds five ops, but `memory_slots_reused=0`, `memory_peak_bytes=131072` equals `memory_naive_bytes=131072`. Fusion does not demonstrate lower peak memory, and the result is for one `64x256` F64 chain; no general memory-efficiency claim is made. The fused/unfused F64 path is bit-identical on tested inputs, with residual non-contiguous/deep-tree/broadcast paths covered by edge tests rather than exhaustive proofs.
- **Remaining measured path weaknesses:** AIG legacy-to-UIR pairs on `m7` are slower on matmul (+15.694%), embedding (+40.731%), RMSNorm (+1.858%) and attention (+5.054%) and faster on MLP (-19.562%), softmax (-5.957%), LayerNorm (-5.532%) and fused elementwise (-0.641%); only the matmul and MLP pair differences clear p < 0.01 on `m7`, and signs vary across sides. The controlled code effect includes slower rows (JIT float, cross-domain mix, legacy/UIR matmul). There is no basis to claim UIR is uniformly faster than the legacy AIG executor.
- **SIMD scope:** only AVX1 + scalar runtime dispatch is tested; the host has no AVX2/FMA and NEON is not exercised. The AVX1 kernels use no 256-bit integer intrinsics (to avoid illegal-instruction failures on Ivy Bridge). ULP bounds are test bounds, not a formal proof; performance on modern AVX2/AVX-512 hardware is not measured.
- **Interpreter performance:** the UIR scalar interpreter remains substantially slower than CPython on both scalar loops, and BigInt factorial remains slower. The runtime tier loses overall. No thesis that "fusion/interpreter tuning fixed the runtime" is supported.
- **Threading/model limitations:** `nyx_tensor` uses a persistent spin-then-park thread pool and `NYXO_NUM_THREADS`/default 8 threads; thread-contention and oversubscription behavior were not profiled exhaustively, and shared-host OpenBLAS used 8 threads. No concurrency benchmark or deterministic multi-thread scheduling guarantee beyond tested operations is claimed.

### 12.4 AI capability limits and gaps

The detailed matrix is in section 6. The principal gaps relative to a production/world-leading AI runtime are:

- **Execution:** CPU-only tensor/autograd/training; no CUDA backend; OpenCL 1.1 inference-only graph subset not integrated with UIR/autograd/training/`nyxo.ai`; no GPU memory management, streams/caching allocator, mixed precision/AMP, FSDP/DDP, pipeline/tensor parallelism, multi-GPU or distributed training; no GPU kernel autotuning or profiler; no CUDA graphs.
- **Autograd/NN:** no higher-order gradients, no AMP, no FlashAttention (the CPU `fused_attention` is an online-softmax row-parallel kernel, F32, explicitly not FlashAttention, no GPU tiling/vectorised exp/backward), no paged attention, no beam search, no quantised training, no activation quantisation or integer GEMM; weight-only INT8/INT4 is inference-only with f32 activations/accumulation. Training is single-process CPU F32 with gradient accumulation/clipping/checkpoint/resume subsets; `nyxo.ai`/training do not lower to UIR.
- **LoRA/PEFT:** a LoRA training step exists and was tested/benchmarked historically (Protocol 3.0), but there is no PEFT integration, no QLoRA, no adapter merging/export tooling beyond the tested subset, no Hugging Face `from_pretrained`/Transformers interop, and unmerged LoRA checkpoint save raises `NotImplementedError`.
- **Formats/interop:** Safetensors is implemented and independently fixture-tested; GGUF v3 is partial (F32/F16/BF16/Q8_0 read, F32/F16/BF16 write, Q8_0 quantizer, other quant types rejected), ONNX is a small own partial executor (not general ONNX; no dynamic shapes/Gather/Expand/trig ops), Hugging Face assets are partial Llama/Mistral-style `config.json` + strict `model.safetensors` naming with explicit rejections, and `tokenizer.json` is a partial ByteLevel BPE subset. Custom `ai.Model` checkpoint save/load is unsupported. No PyTorch pickle, TF SavedModel, JAX, GGML/GGUF full quant matrix, safetensors zero-copy mmap, or production model-zoo loading was verified.
- **LLM/agents/RAG/serving:** no hosted LLM API key, so the OpenAI-compatible adapter is tested only against mock/local servers; no live provider call, no LangChain/LangGraph integration, no serving daemon, no batching/scheduler, no metrics server, no distributed inference, no speculative decoding, no beam search. RAG/vector search is exact brute-force `VectorIndex`/from-scratch HNSW `AnnIndex` in-crate Rust, faithful to manual NumPy references only; no FAISS, hnswlib or external vector database adapters; `AnnIndex` incremental updates were a historical loss (S=0.0187) and several Rust-only methods are not bound to `nyx_ai`; no embedding-model quality/RAG accuracy claim.
- **Data:** columnar engine supports CSV/JSONL reading, filtering, sorting, group-by, inner/left hash join and CSV writing; no Parquet/ORC/Avro/Arrow IPC/FFI, out-of-core streaming, SQL layer, datetime/decimal/list types or distributed execution. Historical comparisons were against pandas 3.0.5 only (Protocol 3.0, 5/5 wins), not Polars/PyArrow/DuckDB (absent).
- **Media:** PNG/BMP/PPM/PGM images, WAV audio, uncompressed 24-bit AVI video only; no JPEG/WebP/GIF/16-bit/Adam7 PNG, no MP3/FLAC/Opus/A-law/ADPCM, no ASR/TTS (`audio.transcribe`/`audio.speak` raise `NotImplementedError`), no learned joint audio-video model or real codec benchmark; OpenCV/ffmpeg/RapidOCR are installed but unused; PyAV absent. No multimodal model training.
- **Testing scope for AI:** tests and fixture corpora are deterministic and finite; there is no external security audit or exhaustive fuzzing of model parsers, no formal numerical proof, and no cross-platform accelerator verification. The 522 workspace tests pass, but passing tests is not equivalent to production readiness or world-leading capability.

### 12.5 Product, tooling, legal and operational limits

- **No installer/package manager/target manager:** there is no Windows installer/MSI or release archive, no package registry/dependency solver, no target manager, no full language server/LSP, no automatic formatter integration beyond the CLI, and no cross-platform support beyond Windows 10 x86-64. The VS Code extension compiles and passes headless smoke tests only; no live GUI/editor session was verified. The `gh-pages` website remains the Protocol 6.0 static build and was not republished for Protocol 7.0.
- **Language/ecosystem gaps:** no full CPython standard-library parity, no general native support for BigInt/strings/containers/closures/exceptions/I/O, sidecar/directive integrations (`@web`, `@database`, etc.) are unimplemented, and the workspace carries 80 pre-existing `nyx_runtime` warnings. Documentation is reconciled for Mission 7, but historical reports remain visible for traceability; that can confuse readers if they do not observe the reading rule.
- **Licence inconsistency unresolved:** the root `LICENSE` file contains MIT License text (`Copyright (c) 2026 NYXO Programming Language Project`), while `README.md` states the licence is unresolved and “No license file is added until the project owner approves one,” and ADR-0008 treats the licence decision as pending. This report does not resolve that conflict; legal status must be clarified by the project owner. CPython grammar/test references are attributed under PSF-2.0 in ADR-0008.
- **Security/operational limits:** see section 11.6 — no formal proof, OS sandbox, code signing, installer, independent audit, exhaustive fuzzing, live hosted-LLM test, cross-platform security validation or production hardened parser claim. `WinHTTP` HTTPS is Windows-only; non-Windows fallback is plain HTTP; no proxy auth, client certs, HTTP/2 or redirects. Deployment integrity is SHA-256 integrity, not signatures.
- **Resource/energy telemetry:** no CPU/GPU energy counters, no hardware performance counters, no temperature/power data, no multi-machine reproducibility study, no memory-bandwidth profiler and no long-duration stability/soak test were collected. No statements about energy efficiency or sustained performance are supported.
- **Legal/attribution completeness:** third-party crate and system versions are listed in section 14, but absence of framework baselines and unresolved licence status prevent a production distribution or certification claim.

### 12.6 What would be required to revisit a world-leading claim

The following are prerequisites, not promises:

1. Install PyTorch, TensorFlow, JAX, PEFT, Transformers, FAISS, hnswlib, llama.cpp and a C++/Rust DL framework, add a C/C++ compiler, and run matched GPU/CPU training and inference on a dedicated non-contended host under a new frozen protocol with correct equal-work accounting.
2. Compile and verify CUDA kernels (or provide a supported GPU backend), integrate GPU execution into UIR, autograd, training and `nyxo.ai`, and support real GPU model inference/training with memory and energy measurements; OpenCL 1.1 inference-only cannot satisfy this.
3. Lower `nyxo.ai`/training/inference into UIR, add native helpers/runtime for BigInt, strings, containers, closures, exceptions and I/O, implement register allocation and tensor AOT/JIT, fix float-to-Int AOT semantics, and remove the scalar-subset restriction.
4. Fix the measured runtime losses and negative controlled code movements (interpreter, BigInt, training, matmul, cross-domain, JIT anomaly) on a quiet host, and add memory-slot reuse/peak-memory reductions with measured evidence rather than claims.
5. Close product gaps only with working code and tests: Windows installer/archive, licence resolution, live editor GUI verification, real package/target tooling, full format/model/quantisation/attention/serving/distributed capabilities, media codecs/ASR/TTS, Parquet/DuckDB/Polars, external vector adapters, hosted-provider tests, cross-platform CI and warning cleanup. Until then, any claim of world-leading AI language/compiler/runtime status would be false.
## 13. Reproduction commands and evidence map

All commands below are PowerShell commands run from the repository root unless stated otherwise. They target the evidence commit `9e9efa0603a3f8bf2c958bb4bb3d7621e4527c87` and Windows 10 x86-64 with `rustc`/`cargo` 1.101.0, Python 3.14.7 and the toolchain in section 14. Commands that build or regenerate files are shown with their exact mission-time settings; warnings about frozen evidence are part of the instructions.

### 13.1 Fresh checkout, build, tests and fresh-project path

```powershell
git clone https://github.com/cursedheist-byte/nyxo-programming-language.git
Set-Location nyxo-programming-language
git checkout 9e9efa0603a3f8bf2c958bb4bb3d7621e4527c87
$env:CARGO_TARGET_DIR = "E:/nyxo-target"   # or omit to use Cargo's default target directory
$env:PYTHONUTF8 = "1"

cargo fmt --all -- --check
cargo test --offline --workspace -j 1
cargo build --release --offline -j 1 -p nyxo_cli -p nyx_ai_bench_m7 -p nyx_ai_bench

$nyxo = "E:/nyxo-target/x86_64-pc-windows-gnu/release/nyxo.exe"
& $nyxo --version
& $nyxo ai doctor --json

# Fresh-project path (run outside the repository tree, e.g. in a scratch directory):
$demoRoot = "E:/nyxo-target/scratch_repro"
New-Item -ItemType Directory -Force -Path $demoRoot | Out-Null
Push-Location $demoRoot
& $nyxo new demo
& $nyxo run demo/main.nyx
& $nyxo check demo/main.nyx
& $nyxo test demo/tests
& $nyxo doctor --json demo
& $nyxo deploy demo
& $nyxo verify dist/demo
Pop-Location
```

Expected result: formatting clean; **522 passed / 0 failed / 0 ignored** across 73 result lines in the workspace test run; release build succeeds with 0 errors and the 80 pre-existing `nyx_runtime` warnings; the fresh-project commands exercise `new`, `run`, `check`, `test`, `doctor`, `deploy` and `verify` without needing network access. `nyxo deploy --aot` is **not** in this path because the legacy C compiler is absent on the reference host; the UIR MASM AOT path is exercised by `nyxo build --aot`/`nyxo strategy --override aot` as documented in the README, and its Protocol 7.0 measurement is the AOT row in section 9. Use a new directory for `New-Item`/`demo` on each repetition; `nyxo new` refuses to overwrite an existing project.

The release build command is the exact one used for the evidence binaries. The workspace `.cargo/config.toml` redirects Cargo's target directory to `E:/nyxo-target`; remove or override it on a machine without that drive. `--offline` is required only when reproducing in the same offline environment with the pinned lockfile and cached crates; it does not alter program semantics.

### 13.2 Recorded test, build and doctor evidence

The mission-time logs are under `E:/nyxo-target/scratch_eternity/` (not committed) and were captured with PowerShell redirection, which is why the build/doctor/test captures are UTF-16LE:

| Local log | Content | Recorded result |
|---|---|---|
| `m7_workspace_tests_after_parity.log` | Full final `cargo test --offline --workspace -j 1` output | 522 passed, 0 failed, 0 ignored, 73 result lines |
| `m7_release_build.log`, `m7_release_build.exit` | Release build stdout/stderr and exit code | exit 0, 0 errors, 80 `nyx_runtime` warnings, finished in 21m 51s |
| `m7_doctor.json` | `nyxo ai doctor --json` capture | `status: ok`; facts in section 7.2 |
| `m7_fmt_check.log` | Formatting check | exit 0 |
| `run_campaign_m7.log` | Full official campaign stdout/stderr | exit 0, 20/20 steps |
| `compare_m7.log` | Comparator stdout/stderr | exit 0, all validation/audit checks pass |

The durable, committed evidence is the evidence commit itself: source, protocol, 20 raw block JSON files, 20 step logs, `campaign_run.json`, comparison JSON/Markdown, manifest, scorecard, methodology audit and reconciled docs. Recapture the logs on reproduction with:

```powershell
$root = (Get-Location).Path
cargo test --offline --workspace -j 1 *> "$demoRoot/m7_workspace_tests_repro.log"
"exit=$LASTEXITCODE" | Set-Content "$demoRoot/m7_workspace_tests_repro.exit"
```

### 13.3 Protocol 7.0 verification and campaign reproduction

**Verify the committed frozen campaign (safe, read-mostly).** The comparator reads the frozen protocol and `benchmarks/ai/results/raw_m7/` and re-writes the generated comparison artifacts (`results/comparison_m7.json`, `results/comparison_m7.md`, `results/methodology_audit_m7.json`, `mission7_manifest.json`, `MISSION_7_SCORECARD.md`, and the CSV/Markdown outputs under `results/`). On the evidence commit this is deterministic and reproduces the recorded hashes; run it only in a clean clone or after checking `git status` so you can confirm no diff.

```powershell
# From a clean checkout of 9e9efa0 with PYTHONUTF8=1:
python benchmarks/ai/compare_results_m7.py
git status --short   # generated artifacts should be byte-identical; no tracked diff on evidence commit
```

Expected exit 0 with `25/25 rows valid, 332/332 row checks, 0 failed, 11/11 global checks, 9/9 protocol audit checks, audit_ok=True`. The comparator has no path CLI options: its paths and the expected binary/source hashes are part of the frozen protocol contract.

**Run a fresh campaign without touching frozen evidence.** Do **not** run `run_campaign_m7.py` with its defaults inside the evidence checkout: its default output directory is the frozen `benchmarks/ai/results/raw_m7/`, and it unlinks/rewrites per-step output files and `campaign_run.json`. On the evidence commit the frozen campaign was invoked once with default arguments and the four binary paths at their recorded locations. For a new campaign, work in a separate copy/scratch tree, provide a new `--raw-dir`, and pass the control binaries explicitly:

```powershell
# WARNING: use a separate clone/copy and a new raw directory; never overwrite results/raw_m7.
$raw = "E:/nyxo-target/scratch_repro/raw_m7_repro"
python benchmarks/ai/run_campaign_m7.py `
  --raw-dir $raw `
  --m7 "E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench_m7.exe" `
  --oldmethod "E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench.exe" `
  --m6-frozen "E:/nyxo-target/scratch_eternity/frozen_m6/nyx_ai_bench_m6.exe" `
  --m7-baseline "E:/nyxo-control/target/x86_64-pc-windows-gnu/release/nyx_ai_bench_m7.exe"
```

There is deliberately no path to feed that new raw directory to the frozen `compare_results_m7.py`; a changed campaign would require a new versioned comparator/protocol, not an in-place edit of Protocol 7.0. The four control binary paths are external to the repository: `m7` and `oldmethod` are produced by the release build above, `m6_frozen` is the preserved Protocol 6.0 release binary built at `bc0b1dc`, and `m7_baseline` is the `bc0b1dc` source snapshot built with `harness_m7` under `E:/nyxo-control`. Exact sizes and SHA-256 hashes are in Table 15.12 and appendix 15.11–15.12. The runner checks that the binaries exist, hashes sources/binaries, records the environment and host snapshots, and writes `campaign_run.json` plus per-step logs under `$raw/logs/`.

**Primitive harness smoke check (not benchmark evidence).** Each benchmark binary accepts its own `--only m5 --out <file>` invocation; the runner constructs exactly these commands:

```powershell
& "E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench_m7.exe" --only m5 --out "E:/nyxo-target/scratch_repro/m7_smoke.json"
& "E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench.exe" --only m5 --out "E:/nyxo-target/scratch_repro/oldmethod_smoke.json"
& "E:/nyxo-target/scratch_eternity/frozen_m6/nyx_ai_bench_m6.exe" --only m5 --out "E:/nyxo-target/scratch_repro/m6_frozen_smoke.json"
& "E:/nyxo-control/target/x86_64-pc-windows-gnu/release/nyx_ai_bench_m7.exe" --only m5 --out "E:/nyxo-target/scratch_repro/m7_baseline_smoke.json"
python benchmarks/ai/python_baseline_m5.py --out "E:/nyxo-target/scratch_repro/python_smoke.json"
```

The official measured campaign used **three warm-ups and 30 measured repetitions per row per process**, four blocks x five sides = 120 pooled samples per matched NYXO side and 120 pooled Python samples per matched row; see section 8 for the ABBA-like block order, thread-environment stripping, bootstrap seed rule, thresholds and decomposition equations. A smoke run uses the same code paths but is not pooled, not independently compared and not protocol evidence.

### 13.4 Independent audit and raw-data inspection

Protocol 7.0 artifacts are JSON/Markdown under `benchmarks/ai/`; raw campaign files are not compressed or hidden. Useful read-only checks (PowerShell, no writes):

```powershell
# File sizes and SHA-256 of the frozen headline artifacts
Get-FileHash benchmarks/ai/benchmark_protocol_m7.json, benchmarks/ai/results/comparison_m7.json, `
  benchmarks/ai/results/comparison_m7.md, benchmarks/ai/mission7_manifest.json, `
  benchmarks/ai/MISSION_7_SCORECARD.md, benchmarks/ai/results/methodology_audit_m7.json -Algorithm SHA256

# Raw campaign inventory: 20 block JSON files + campaign_run.json + 20 logs
Get-ChildItem benchmarks/ai/results/raw_m7 -File | Sort-Object Name | Select-Object Name,Length
Get-ChildItem benchmarks/ai/results/raw_m7/logs -File | Sort-Object Name | Select-Object Name,Length

# Human-readable comparison and frozen machine-readable data
Get-Content benchmarks/ai/results/comparison_m7.md -Encoding UTF8 -TotalCount 80
python -c "import json; d=json.load(open('benchmarks/ai/results/comparison_m7.json',encoding='utf-8-sig')); print(len(d['results']), len(d['side_contrasts']), len(d['pairs']))"
```

The raw directory contains `block{1..4}_{m7,oldmethod,m6_frozen,m7_baseline,python_m5}.json` (20 JSON files), `block{1..4}_*.log` under `logs/` (20 logs), and `campaign_run.json` (the runner record with 20 steps, source/binary hashes, host snapshots and environment note); sections 15.11–15.16 and Tables 15.12–15.14 list every file hash and validation result. The full 43,680-byte per-check table (`t_primary_checks.md`, produced from `comparison_m7.json`) is represented in compact 9/9–15/15 count/kind form as Table 15.4; every individual check object is present in `comparison_m7.json` under each row's `checks` array. Full row details, primary extras and side/contrast tables are in section 15.

### 13.5 Evidence map and repository hygiene

| Question | Authoritative in-repo evidence |
|---|---|
| What code changed? | Evidence commit `9e9efa0` (14 code files under `crates/` + `Cargo.toml`; full 87-file commit is code + protocol/evidence/docs) |
| What protocol was pre-registered? | `benchmarks/ai/AI_BENCHMARK_PROTOCOL_7.md`, `benchmarks/ai/benchmark_protocol_m7.json` (SHA-256 `9c172ea3...`; table 15.13) |
| What actually ran? | `benchmarks/ai/results/raw_m7/campaign_run.json` plus 20 raw block JSON files and 20 logs |
| Is the campaign valid and internally consistent? | `benchmarks/ai/results/comparison_m7.json`, `methodology_audit_m7.json`, `mission7_manifest.json`, `MISSION_7_SCORECARD.md`; 25/25 rows valid, 332/332 checks, 11/11 global, 9/9 audit, `audit_ok=true` |
| How were wins/losses/ties computed? | `benchmarks/ai/compare_results_m7.py`; rules in section 8; per-row statistics in table 15.2 and appendix tables 15.7–15.9 |
| Are prior protocols untouched? | 46 pinned historical hashes in `benchmark_protocol_m7.json`/manifest; table 15.11 and global checks table 15.15 |
| How were tests/build checked? | Section 7 and logs under `E:/nyxo-target/scratch_eternity/` (not versioned) |
| What is the final honest assessment? | This report, especially sections 1, 6, 11 and 12; the world-leading target is **not met** |

The report itself was assembled from modular section files under `E:/nyxo-target/scratch_eternity/report_sections/` with the scratch script `E:/nyxo-target/scratch_eternity/build_report_m7.py` (fragment substitution from `final_report_parts/`); those scratch files are mission-time tooling outside the repository and are not required to rebuild or verify the product. The committed report is `docs/NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md`. The report commit is **docs-only** and has the evidence commit `9e9efa0` as its direct parent; the evidence commit itself was not amended or rewritten.

The checkout's pre-existing untracked entries (`benchmarks/python/`, `benchmarks/rust/`, `handoff.md`, `rustup-init.sh`) were never staged, modified or deleted and do not affect any result. The `gh-pages` branch was not touched; the public static website still shows Protocol 6.0 content. No benchmark or source evidence was deleted, and no force-push was used.
## 14. Third-party attribution and environment inventory

This section records what third-party software and hardware participated in the work, what did **not** participate, and how upstream material is attributed. It is an inventory, not a legal audit or a licence opinion.

### 14.1 Host, operating system and accelerator inventory

| Item | Exact recorded value | Role in this report |
|---|---|---|
| Operating system | Microsoft Windows 10 Pro, version 10.0.19045, x86_64 | Only OS tested/built/measured |
| CPU | Intel Core i7-3770 @ 3.40 GHz, 4 physical cores / 8 logical CPUs, SSE2/SSE4.1/SSE4.2/AVX (no AVX2, no FMA, no NEON) | All Protocol 7.0 measurements and tests; AVX1/scalar runtime dispatch |
| RAM | 17,133,076,480 B (~15.96 GiB) | No memory-pressure/large-model test |
| GPU | NVIDIA GeForce GT 730, 4,294,967,296 B (4096 MiB) global memory, compute capability 2.1, 2 compute units, 1400 MHz max clock, max work-group 1024, local memory 49,152 B | Explicit OpenCL 1.1 inference-only graph path; **not used by Protocol 7.0** |
| GPU driver / OpenCL platform | Driver 391.35; platform `NVIDIA CUDA (OpenCL 1.2 CUDA 9.1.84)`; device `OpenCL 1.1 CUDA`, OpenCL C 1.1 | OpenCL 1.1 works; CUDA runtime is not compiled/used |
| CUDA state | `cuda.available=false`, `driver_loaded=true`, driver version 9.1, one device enumerated, **no CUDA kernels compiled**, no CUDA toolkit/`nvcc` | Zero CUDA claims; CUDA is probe-only |
| Intel OpenCL CPU device | `Intel(R) Core(TM) i7-3770 CPU @ 3.40GHz [Intel(R) OpenCL]` is explicitly excluded as a GPU device | No GPU row or test silently runs on CPU OpenCL |
| Host contention | Shared interactive desktop; top CPU processes Unity, Wazi Code, Blender 3.6 LTS Installer, Chrome, `opencode-cli` snapshotted before blocks; no pinning/isolation | Bounds measurement quality; disclosed in sections 3, 9 and 12 |

No other machine, VM, CI runner, cloud instance or GPU was used. There are no CPU/GPU energy, power, temperature or hardware-counter measurements.

### 14.2 Compiler, linker and build toolchain

| Tool | Version / origin | Attribution and use |
|---|---|---|
| Rust compiler (`rustc`) | 1.101.0 (`4fe83d837`, 2026-12-22), LLVM 23.1.8 | Rust toolchain from rustup; compiles all NYXO crates. Rust's compiler uses LLVM internally; **NYXO does not link LLVM or Cranelift as a code-generation backend** |
| Cargo | 1.101.0 (`6b5fa4792`, 2026-12-16) | Workspace build with pinned `Cargo.lock`, offline, `-j 1`; `CARGO_TARGET_DIR=E:/nyxo-target` |
| Rust target | `x86_64-pc-windows-gnu` (GNU ABI Windows x64) | All evidence release binaries; no MSVC C compiler needed for Rust |
| Release profile | `opt-level=3`, `lto="thin"`, `codegen-units=1`, no `RUSTFLAGS`, `--offline`, `-j 1` | Applied identically to `m7`, `oldmethod` and the baseline/control builds |
| MASM assembler | `ml64.exe`, Microsoft Visual C++ toolset 14.51.36231 (Windows x64) | Assembles NYXO UIR-emitted MASM for the JIT DLL and standalone AOT executable; a build/runtime compile tool, not an AI library |
| Linker | GNU `ld` from the rustup `x86_64-pc-windows-gnu` self-contained toolchain | Links AOT executables and JIT DLLs (`ld -m i386pep --dll --entry 0 --export-all-symbols`) |
| C runtime | MinGW-w64 CRT/import libraries shipped with the GNU Rust target | Startup/runtime for the NYXO executables and AOT subprocess; listed in the AOT row's e2e launch cost |
| C/C++ compiler | **Absent from `PATH`** (`nvcc`, `cl`, `gcc` unavailable); `native_aot.available=false`, `compiler=null` | Legacy C-transpiling AOT and `nyxo deploy --aot` cannot be exercised on this host; none of the current AOT/JIT results depends on a C compiler |
| Python interpreter | CPython 3.14.7, path `C:\Users\hp\AppData\Local\Python\pythoncore-3.14-64\python.exe` | Runs pinned reference generator and comparator scripts; not called by any NYXO side |
| CPython provenance / attribution | Used as a behavioural/reference oracle; ADR-0008 records the plan to reference CPython's grammar and test corpus under PSF License 2.0 | No CPython implementation code is linked into NYXO; CPython's own licence applies to CPython itself |

The native code actually executed by NYXO in Protocol 7.0 is emitted by NYXO's own UIR x86-64 JIT/AOT (`crates/nyx_uir/src/asm_x64.rs`, `jit.rs`) and its own Rust tensor/autograd/NN code; `ml64` and `ld` assemble/link but do not optimize or generate the algorithm. LLVM is present only inside `rustc`.

### 14.3 Rust crates and external numerical libraries

`Cargo.lock` (lockfile v3) contains the 14 workspace members (`nyxo_cli`, `nyx_agents`, `nyx_aig`, `nyx_autograd`, `nyx_data`, `nyx_frontend`, `nyx_json`, `nyx_media`, `nyx_nn`, `nyx_runtime`, `nyx_tensor`, `nyx_uir`, plus the two harness crates `nyx_ai_bench` and `nyx_ai_bench_m7`) and exactly **four external crates**:

| Crate | Version | Declared licence (Cargo metadata) | Role |
|---|---:|---|---|
| `autocfg` | 1.5.2 | Apache-2.0 OR MIT | Build-script/configuration helper |
| `num-bigint` | 0.4.8 | MIT OR Apache-2.0 | Arbitrary-precision integers used by the UIR BigInt runtime/interpreter |
| `num-integer` | 0.1.47 | MIT OR Apache-2.0 | Integer traits used by `num-bigint` |
| `num-traits` | 0.2.19 | MIT OR Apache-2.0 | Numeric traits used by `num-bigint`/`num-integer` |

No `NOTICE` or third-party licence bundle is present in the repository; the four crates are consumed through Cargo under their own upstream licences, and a distribution-grade licence review has not been performed. There is **no external BLAS, LAPACK, oneDNN, Eigen, CUDA, cuBLAS, cuDNN, OpenCL runtime, ONNX Runtime, NumPy, Python embedding, PyTorch, TensorFlow, JAX or other numerical/AI library linked into the NYXO binaries or invoked by a NYXO Protocol 7.0 side**. The NYXO binaries link the normal Windows system libraries and MinGW-w64 CRT plus the Rust standard library; the OpenCL 1.1 graph path calls the installed NVIDIA driver only when explicitly invoked, which Protocol 7.0 does not do. Tensor kernels (`nyx_tensor::cpu`, `vecmath`, softmax/LayerNorm/RMSNorm/attention/matmul), autograd, NN, optimizers and inference are implemented in this repository.

### 14.4 Protocol 7.0 references and their exact roles

| Component | Version / source | Role in Protocol 7.0 |
|---|---|---|
| `python_baseline_m5.py` | Unchanged project reference script, pinned by SHA-256 in the protocol/manifest | Generates the 24 matched external reference rows fresh in each block using manual Python loops and NumPy calls |
| CPython | 3.14.7, default build, warmed bytecode caches, no `-O` | Executes the reference generator; scalar loop rows are timed in-process around the same loop/algorithm |
| NumPy | 2.5.2 | Array creation, elementwise ops, reshape/transpose, explicit loops/matmul/reduction implementations written in the reference script |
| OpenBLAS (via `scipy-openblas` NumPy build) | 0.3.34.0.0 (`USE64BITINT DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=24`) | NumPy's matrix multiplication backend for reference matmul/MLP/attention/training rows |
| Environment control | NYXO children strip `NYXO_NUM_THREADS`, `RUSTFLAGS`, `RAYON_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`; Python child gets `PYTHONUTF8=1`, `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8` | Matches NYXO's default 8 tensor threads to the reference's 8 OpenBLAS/OMP threads; recorded in `campaign_run.json` |
| `harness_m7/` and `benchmark_protocol_m7.json` | New project-authored versioned harness/protocol in the repository, frozen in the evidence commit | NYXO-side workload driver, metadata, 3 warm-ups + 30 measured reps per row, five-side control; not an upstream third-party library |
| `compare_results_m7.py` | Project-authored comparator/auditor, frozen in the evidence commit | Independent parsing, validation, bootstrap/Mann-Whitney statistics, 2x2 contrasts, decomposition and integrity audit |
| Protocols 2.5, 3.0, 4.0, 5.0 and 6.0 | Project-authored frozen historical artifacts in the repository | Historical evidence only; all 46 pinned hashes re-verified unchanged, never pooled with Protocol 7.0 findings |

**What the Protocol 7.0 reference is not.** It is not PyTorch, TensorFlow, JAX, PEFT, Transformers, ONNX Runtime, FAISS, hnswlib, LangChain, LangGraph, llama.cpp, SciPy, CuPy, PyOpenCL, Polars, PyArrow, DuckDB or a C++/Rust deep-learning framework. Those frameworks/packages were unavailable offline (section 14.6) and no result in Protocol 7.0 is attributed to them.

### 14.5 Historical third-party references for earlier protocols (not Protocol 7.0)

Earlier frozen protocols used additional installed tools. They are listed here to attribute historical results accurately; none of them is used by the current Protocol 7.0 sides or contributes to current verdicts:

| Tool / package | Installed version | Historical use (clearly labelled historical) |
|---|---|---|
| ONNX Runtime | 1.30.0 | Protocol 3.0 `CPUExecutionProvider` comparison for 13 model/engine inference rows on a small exported ONNX graph; CPU only |
| pandas | 3.0.5 | Protocol 3.0 data-engineering reference rows (`read_csv`, group-by/join/aggregation); 5/5 historical wins |
| Pillow | 12.3.0 | Historical media fixtures and image encode/decode reference (with NumPy/zlib) |
| OpenCV (`opencv-python`) | 5.0.0 (package 5.0.0.93) | Installed but **unused** by Protocol 7.0 and not used in any benchmark claim in this report |
| FFmpeg | 9.0.1-full_build-www.gyan.dev | Installed but **unused** by Protocol 7.0 and not used in any benchmark claim in this report |
| RapidOCR (`rapidocr-onnxruntime`) | 1.2.3 | Installed but **unused** by Protocol 7.0 and not used in any benchmark claim in this report |

Historical Protocol 3.0 results are preserved in `benchmarks/ai/results/comparison_m3.md` and the `*_m3*` artifacts; historical Protocol 4.0 results in `*_m4*`; Protocols 5.0 and 6.0 in `*_m5*`/`*_m6*`. Their reference mixes (manual NumPy, ONNX Runtime CPU, pandas, Pillow, Python stdlib) differ from Protocol 7.0 and must not be conflated with current matched results.

### 14.6 Frameworks and tools absent from the offline environment

The following were not installed or otherwise unavailable offline and were **not** run, timed, compiled or approximated for any current result: PyTorch, TensorFlow, JAX, Triton, Mojo, Julia, `peft`, `transformers`, Python `onnx` package, FAISS, hnswlib, LangChain, LangGraph, llama.cpp, Polars, PyArrow, DuckDB, SciPy, PyAV, CuPy, PyOpenCL, and an executable C/C++ deep-learning framework. Also absent/unavailable: CUDA toolkit/`nvcc`, any C/C++ compiler on `PATH` (`cl`, `gcc`), a hosted LLM API key, a live VS Code GUI, a Windows installer/MSI toolchain and a supported GPU for modern CUDA training. No framework baseline was simulated from manual NumPy output, and no C++/Rust deep-learning framework result is claimed. This absence is the principal reason the matched comparison class is manual CPython/NumPy rather than a deep-learning framework.

### 14.7 Protocol provenance, repository licensing and attribution caveats

- **Protocol provenance.** Protocol 7.0 is a project-authored five-side protocol. Its 25 workloads are inherited unchanged from Protocol 5.0/6.0; the timing harness is a new versioned crate `benchmarks/ai/harness_m7/`; the reference `python_baseline_m5.py` is unchanged from Protocol 5.0 and pinned by hash; the comparator/runner are new `*_m7.py` files. Protocols 2.5, 3.0, 4.0, 5.0 and 6.0 are project-authored historical artifacts preserved in the same repository. No historical tier-3 JIT/AOT CPython/C++/Rust benchmark from `benchmarks/NYXO_PERFORMANCE_REPORT.md` is merged into Protocol 7.0.
- **Repository licence inconsistency (unresolved).** The repository root contains a tracked `LICENSE` file with MIT License text (`Copyright (c) 2026 NYXO Programming Language Project`), and `Cargo.toml` sets `license-file = "LICENSE"`. At the same time, `README.md` states that the licence remains unresolved and that no licence file is added until the owner approves one, while ADR-0008 (“Upstream reuse, attribution, and licensing”) has status “Proposed; final license requires owner approval before public code” and discusses Apache-2.0/MIT options. These positions conflict. This report does not resolve the conflict, does not assert that the project is legally MIT-licensed, and records that distribution or public licensing requires the project owner's explicit decision and a consistent `LICENSE`/README/ADR update.
- **Upstream attribution.** The four Rust crates are attributed in section 14.3 by name, version, upstream repository and declared licence. CPython provenance/attribution is addressed in ADR-0008 (PSF License 2.0) and CPython is used only as a runtime/reference oracle. NumPy/OpenBLAS, ONNX Runtime, pandas, Pillow and other installed packages remain under their own upstream licences as installed on the host; their licence texts are not bundled in this repository. The project has not produced a complete third-party `NOTICE` file or a distribution-grade dependency-licence audit.
- **No endorsement or affiliation.** References to Rust, LLVM, Microsoft MASM/MSVC, GNU ld/MinGW-w64, NVIDIA/CUDA/OpenCL, Intel, CPython, NumPy, OpenBLAS, ONNX Runtime, pandas, Pillow, OpenCV, FFmpeg, RapidOCR or any absent framework do not imply endorsement, sponsorship or affiliation.
- **Report authorship and data provenance.** All measurements, tables and prose in this report were generated from the evidence commit's frozen Protocol 7.0 artifacts and the labelled historical artifacts; no third-party benchmark table was copied or invented. The report itself is released under the same unresolved repository licensing status described above.
## 15. Appendices: full tables and hashes

These appendices reproduce the complete Protocol 7.0 tables and hash inventories generated from the frozen evidence. They are derived from `benchmarks/ai/results/comparison_m7.json`, `benchmarks/ai/mission7_manifest.json`, `benchmarks/ai/results/methodology_audit_m7.json` and `benchmarks/ai/results/raw_m7/` at evidence commit `9e9efa0603a3f8bf2c958bb4bb3d7621e4527c87`. The notation and statistical rules are defined in sections 8 and 9: `S = median(T_ref) / median(T_NYXO)`, `S > 1` means NYXO is faster, pooled `n=120` per matched side, 3 warm-ups + 30 measured reps per row per process across four ABBA-like blocks, strict classification uses direction + seeded bootstrap 95% CI + two-sided Mann-Whitney `p < 0.01`, and `NYXO-ONLY` rows have no matched external reference and are never counted as wins or losses. Controls and contrasts are internal NYXO engineering attribution, not matched wins/losses.

### 15.1 Workload definitions (Table 15.1)

The 25 workloads below are inherited unchanged from Protocol 5.0/6.0; no benchmark-specific shortcut or workload change was introduced in Mission 7.

| # | Row ID | Tier | Domain | Shape | Dtype | Precision | Workload (protocol definition) |
|---:|---|---|---|---|---|---|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | runtime | G | n=200000 | int64 | 64-bit wrapping signed integer arithmetic; exact integer result | zero-argument UIR main() computes sum(0..=200000) in 64-bit wrapping Int on the reference SSA interpreter |
| 1 | `m5.uir.scalar.sum_loop.jit` | native | G | n=200000 | int64 | 64-bit wrapping signed integer arithmetic in JIT-emitted x86-64; exact integer result | zero-argument UIR main() sum(0..=200000) compiled to x86-64 native code by the tiered UIR JIT after warm-up and invoked natively |
| 2 | `m5.uir.scalar.sum_loop.aot` | end-to-end | G | n=200000 | int64 | 64-bit wrapping signed integer arithmetic compiled to x86-64 MASM/COFF standalone executable; stdout parsed as exact i64 | standalone x86-64 executable compiled from the same UIR sum loop via MASM/COFF + GNU ld; each measured sample is one complete subprocess launch (CreateProcess + CRT + main + stdout) |
| 3 | `m5.uir.bigint.factorial50.interpreter` | runtime | G | n=50 | bigint | arbitrary-precision integer arithmetic (num-bigint BigInt); exact decimal string comparison | arbitrary-precision factorial(50) computed by the reference UIR interpreter using BigInt (num-bigint); native JIT/AOT explicitly reject BigInt |
| 4 | `m5.uir.scalar.float_loop.jit` | native | G | iters=200000 | float64 | IEEE-754 float64 arithmetic in JIT-emitted x86-64; bit-exact compared with CPython float64 loop | zero-argument UIR Float64 loop x = x*1.0001 + 0.5 for 200000 iterations compiled to x86-64 native code by the tiered UIR JIT |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | runtime | G | scalar f64 + tensor[4,4] f64 reduce + int | mixed float64/int64 | float64 tensor arithmetic + int64->float64 cast + float64 scalar; exact result 55.0 | one verified/optimized UIR module mixes a scalar Float64, a [4,4] Float64 tensor Splat/scale/reduce and an Int->Float64 cast; automatic strategy selects tensor-interpreter and executes on CPU |
| 6 | `m5.uir.tensor.elem_chain.unfused` | runtime | G | 64x256 f64 6-op chain: tanh -> *0.5 -> +0.75 -> sigmoid -> *1.25 -> +0.1 | float64 | float64 elementwise chain (sigmoid via 1/(1+exp(-h)) in NumPy reference; matching UIR sigmoid); fingerprint reduced in float64 | F64 elementwise chain on [64,256] executed by the UIR tensor interpreter before (unfused, six separate tensor instructions) or after (fused, one FusedElementwise region) the shared optimizer |
| 7 | `m5.uir.tensor.elem_chain.fused` | runtime | G | 64x256 f64 6-op chain: tanh -> *0.5 -> +0.75 -> sigmoid -> *1.25 -> +0.1 | float64 | float64 elementwise chain (sigmoid via 1/(1+exp(-h)) in NumPy reference; matching UIR sigmoid); fingerprint reduced in float64 | F64 elementwise chain on [64,256] executed by the UIR tensor interpreter before (unfused, six separate tensor instructions) or after (fused, one FusedElementwise region) the shared optimizer |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | end-to-end | B | batch=32, in=64, out=64, MSE, SGD lr=0.05 | float32 | float32 parameters, activations, gradients and updates; scalar loss reported in float64 | complete sequential training step: zero_grad + Linear(64->64, bias) forward on batch 32 + MSE mean loss + reverse-mode backward + SGD(lr=0.05) update |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | integrated | A | 256x256 @ 256x256 | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | f32 2-D matmul [256,256] @ [256,256] |
| 10 | `m5.aig_uir.matmul.256x256_f32` | integrated | A | 256x256 @ 256x256 | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | f32 2-D matmul [256,256] @ [256,256] |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | integrated | A | rows=64, cols=512, axis=1 | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | row-wise softmax over [64,512] (axis=1) |
| 12 | `m5.aig_uir.softmax.64x512_f32` | integrated | A | rows=64, cols=512, axis=1 | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | row-wise softmax over [64,512] (axis=1) |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | integrated | A | rows=64, cols=256, eps=1e-5 | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | LayerNorm over last dim 256 of [64,256] with affine weight/bias, eps=1e-5 |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | integrated | A | rows=64, cols=256, eps=1e-5 | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | LayerNorm over last dim 256 of [64,256] with affine weight/bias, eps=1e-5 |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | integrated | A | rows=64, cols=256, eps=1e-5 | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | RMSNorm over last dim 256 of [64,256] with affine weight, eps=1e-5 |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | integrated | A | rows=64, cols=256, eps=1e-5 | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | RMSNorm over last dim 256 of [64,256] with affine weight, eps=1e-5 |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | integrated | A | 32x256 -> 512 -> 256, ReLU | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | two-layer ReLU MLP: [32,256] @ W1[256,512] + b1 -> ReLU -> @ W2[512,256] + b2 |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | integrated | A | 32x256 -> 512 -> 256, ReLU | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | two-layer ReLU MLP: [32,256] @ W1[256,512] + b1 -> ReLU -> @ W2[512,256] + b2 |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | integrated | A | vocab=1024, dim=64, idx=32x8 | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | embedding gather from [1024,64] f32 table with 2-D int64 indices [32,8] -> [32,8,64] |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | integrated | A | vocab=1024, dim=64, idx=32x8 | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | embedding gather from [1024,64] f32 table with 2-D int64 indices [32,8] -> [32,8,64] |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | integrated | A | seq=64, dim=64, single head, scale=0.125 | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | single-head self-attention: softmax(Q K^T * 0.125) V with Q,K,V [64,64] |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | integrated | A | seq=64, dim=64, single head, scale=0.125 | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | single-head self-attention: softmax(Q K^T * 0.125) V with Q,K,V [64,64] |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | integrated | A | 64x256 tanh(x)+0.5*y | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | explicit fused elementwise expression tanh(x) + 0.5*y over [64,256] |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | integrated | A | 64x256 tanh(x)+0.5*y | float32 | float32 inputs/weights/output; fingerprint reduced in float64 | explicit fused elementwise expression tanh(x) + 0.5*y over [64,256] |

### 15.2 Primary `m7` statistics: test diagnostics, block medians and mean differences (Table 15.2)

`S 95% CI` is the seeded percentile bootstrap CI; `MW p` is the pre-registered primary two-sided Mann-Whitney test; Welch `t`/`df`/`p` and rank-biserial are diagnostics. Block medians are listed for blocks 1-4 in order.

| # | Benchmark | S | S 95% CI | MW U | MW z | MW p | rank-bis. | Welch t | df | Welch p | mean diff ms | NYXO block P50 (b1..b4) | Ref block P50 (b1..b4) |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | 0.391948 | [0.336062, 0.448309] | 11462 | 7.9243 | 0 | 0.5919 | -2.5145 | 122.12 | 0.01192 | -73.0928 | 98.2845, 78.1359, 58.6278, 62.3426 | 721.078, 27.5178, 28.0803, 16.8604 |
| 1 | `m5.uir.scalar.sum_loop.jit` | 19.2669 | [17.5776, 24.2045] | 0 | -13.388 | 0 | -1 | -5.1721 | 119 | 0 | -176.987 | 2.02595, 1.57865, 1.5728, 1.8324 | 703.306, 46.1352, 29.1579, 16.8742 |
| 3 | `m5.uir.bigint.factorial50.interpreter` | 0.242268 | [0.188356, 0.5301] | 14393.5 | 13.385 | 0 | 0.9991 | 11.001 | 132.36 | 0 | 0.024445 | 0.0569, 0.02605, 0.022, 0.02925 | 0.01795, 0.0141, 0.0052, 0.0054 |
| 4 | `m5.uir.scalar.float_loop.jit` | 10.1178 | [9.28278, 11.8858] | 0 | -13.388 | 0 | -1 | -22.581 | 119.99 | 0 | -31.0851 | 3.9683, 2.53195, 2.08045, 3.00325 | 52.2175, 27.5339, 29.1778, 20.6944 |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | 0.995475 | [0.882883, 1.15355] | 6538 | -1.2311 | 0.2183 | -0.0919 | -3.0049 | 178.47 | 0.002657 | -0.003604 | 0.0111, 0.00825, 0.0073, 0.0204 | 0.0355, 0.0112, 0.0097, 0.0074 |
| 6 | `m5.uir.tensor.elem_chain.unfused` | 0.975839 | [0.83595, 1.16548] | 7553.5 | 0.6564 | 0.5116 | 0.0491 | -0.0425 | 224.31 | 0.9661 | -0.004028 | 0.89245, 0.7758, 0.6219, 1.6558 | 1.8869, 1.28895, 0.7141, 0.5994 |
| 7 | `m5.uir.tensor.elem_chain.fused` | 1.76719 | [1.50742, 2.36708] | 1691.5 | -10.242 | 0 | -0.7651 | -9.6049 | 142.82 | 0 | -0.64689 | 0.3613, 0.4761, 0.2761, 0.69605 | 2.24445, 0.9089, 0.6838, 0.6001 |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | 0.465432 | [0.344218, 0.515098] | 13933.5 | 12.52 | 0 | 0.9352 | 14.57 | 158.92 | 0 | 0.147371 | 0.28185, 0.22675, 0.19305, 0.3239 | 0.1632, 0.12285, 0.0869, 0.08 |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | 0.663074 | [0.595591, 0.975371] | 8523 | 2.4592 | 0.01392 | 0.1838 | 0.8129 | 166.55 | 0.4163 | 0.169648 | 0.74575, 0.4852, 0.65695, 1.1851 | 1.57705, 0.8775, 0.422, 0.3144 |
| 10 | `m5.aig_uir.matmul.256x256_f32` | 1.02329 | [0.701688, 1.26392] | 7699.5 | 0.9279 | 0.3535 | 0.0694 | -1.0501 | 124.5 | 0.2937 | -0.210633 | 1.0937, 0.6339, 0.8374, 1.2715 | 1.8469, 1.23865, 0.55685, 0.3037 |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | 2.38991 | [2.19713, 2.53915] | 2223 | -9.2539 | 0 | -0.6912 | -12.745 | 170.06 | 0 | -0.535271 | 0.4196, 0.15055, 0.40215, 0.4932 | 1.51445, 0.77785, 0.9797, 0.4092 |
| 12 | `m5.aig_uir.softmax.64x512_f32` | 2.19455 | [1.75982, 2.37257] | 1280.5 | -11.007 | 0 | -0.8222 | -12.93 | 174.62 | 0 | -0.456464 | 0.4091, 0.26065, 0.33, 0.50085 | 1.3513, 0.85605, 0.7376, 0.411 |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | 5.49894 | [5.40879, 6.21957] | 75 | -13.249 | 0 | -0.9896 | -23.179 | 135.77 | 0 | -0.203245 | 0.0481, 0.03875, 0.0415, 0.06575 | 0.3711, 0.26105, 0.25555, 0.12185 |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | 5.48423 | [5.41104, 5.78251] | 150 | -13.109 | 0 | -0.9792 | -19.429 | 209.93 | 0 | -0.190408 | 0.0451, 0.0388, 0.0418, 0.067 | 0.37305, 0.2452, 0.24265, 0.1219 |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | 3.29257 | [2.61056, 3.45705] | 45.5 | -13.304 | 0 | -0.9937 | -17.119 | 126.58 | 0 | -0.074487 | 0.0485, 0.0285, 0.0307, 0.043 | 0.1776, 0.1068, 0.105, 0.0533 |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | 3.22037 | [3.17435, 3.4901] | 357.5 | -12.724 | 0 | -0.9503 | -18.162 | 133.14 | 0 | -0.075077 | 0.0336, 0.0288, 0.0303, 0.0489 | 0.1745, 0.1067, 0.10475, 0.0538 |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | 1.81117 | [1.01756, 3.71328] | 5924 | -2.3718 | 0.0177 | -0.1772 | -6.9537 | 119.38 | 0 | -12.7259 | 2.8654, 2.22155, 2.4021, 3.3591 | 15.0132, 28.3613, 5.92675, 0.41175 |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | 0.509759 | [0.411764, 1.04406] | 8320 | 2.0817 | 0.03737 | 0.1556 | -5.8474 | 119.27 | 0 | -12.087 | 2.4998, 2.0184, 1.9555, 3.429 | 27.337, 15.3259, 0.9067, 0.40605 |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 1.42298 | [0.942892, 1.74929] | 5528 | -3.1088 | 0.001879 | -0.2322 | -4.7968 | 204.32 | 2.0000e-06 | -0.007546 | 0.0308, 0.0159, 0.0123, 0.03215 | 0.02525, 0.0507, 0.0285, 0.0131 |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 0.942486 | [0.797251, 1.57988] | 6385.5 | -1.5139 | 0.13 | -0.1131 | -3.4294 | 162.88 | 6.0500e-04 | -0.007 | 0.03095, 0.01665, 0.0122, 0.0296 | 0.02295, 0.0471, 0.028, 0.0129 |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | 1.56608 | [1.38723, 1.58603] | 5035.5 | -4.024 | 5.7000e-05 | -0.3006 | -2.5574 | 221.83 | 0.01055 | -0.035125 | 0.17265, 0.1713, 0.1315, 0.36135 | 0.2335, 0.31765, 0.2714, 0.1352 |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | 1.295 | [1.24973, 1.57206] | 4523.5 | -4.9761 | 1.0000e-06 | -0.3717 | -2.8257 | 232.07 | 0.004718 | -0.037109 | 0.1851, 0.148, 0.12605, 0.27735 | 0.2464, 0.4234, 0.2314, 0.1314 |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | 0.95312 | [0.898572, 1.6648] | 4879.5 | -4.3141 | 1.6000e-05 | -0.3223 | -5.1732 | 204.02 | 0 | -0.06615 | 0.33515, 0.2192, 0.20005, 0.3176 | 0.38355, 0.53065, 0.2824, 0.2125 |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | 1.30533 | [1.22944, 1.6877] | 4261 | -5.4643 | 0 | -0.4082 | -5.272 | 191.81 | 0 | -0.07681 | 0.33125, 0.2187, 0.19555, 0.30445 | 0.36835, 0.53575, 0.38595, 0.1469 |

### 15.3 Primary `m7` per-row extras and metadata (Table 15.3)

| # | Benchmark | NYXO extras (JSON) |
|---:|---|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | `{"result_value": 20000100000, "nyxo_engine": "nyx_uir::strategy Interpreter (reference SSA interpreter)", "loop_n": 200000}` |
| 1 | `m5.uir.scalar.sum_loop.jit` | `{"result_value": 20000100000, "nyxo_engine": "nyx_uir::jit native x86-64 DLL tier (hot_threshold=1)", "jit_compiled": true, "jit_native_calls": 33, "loop_n": 200000}` |
| 2 | `m5.uir.scalar.sum_loop.aot` | `{"result_value": 20000100000, "nyxo_engine": "nyx_uir::asm_x64 standalone MASM executable (subprocess e2e)", "aot_subprocess": true, "aot_instructions": 9, "aot_entry_printed_result": true, "loop_n": 200000}` |
| 3 | `m5.uir.bigint.factorial50.interpreter` | `{"result_decimal": "30414093201713378043612608166064768844377641568960512000000000000", "nyxo_engine": "nyx_uir::strategy Interpreter (BigInt via num-bigint; JIT/AOT ineligible)", "loop_n": 50, "native_subset": false}` |
| 4 | `m5.uir.scalar.float_loop.jit` | `{"result_value": 2423401520123.5557, "nyxo_engine": "nyx_uir::jit native x86-64 DLL tier (Float64 loop)", "jit_compiled": true, "jit_native_calls": 33, "loop_iters": 200000}` |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | `{"result_value": 55.0, "planned_strategy": "tensor-interpreter", "actual_strategy": "tensor-interpreter", "program": "Splat f64[4,4] -> TensorScalar Mul 2.0 -> Reduce Sum -> TensorToScalar -> Add Cast(n Int->f64)", "nyxo_engine": "nyx_uir strategy engine / tensor interpreter (CPU)"}` |
| 6 | `m5.uir.tensor.elem_chain.unfused` | `{"nyxo_engine": "nyx_uir strategy engine / tensor interpreter (CPU, FusedElementwise)", "planned_strategy": "tensor-interpreter", "actual_strategy": "tensor-interpreter", "optimizer_applied": false, "program": "64x256 f64: tanh -> *0.5 -> +0.75 -> sigmoid -> *1.25 -> +0.1", "fused_regions_created": 0, "elementwise_ops_fused": 0, "optimizer_rounds": 0}` |
| 7 | `m5.uir.tensor.elem_chain.fused` | `{"nyxo_engine": "nyx_uir strategy engine / tensor interpreter (CPU, FusedElementwise)", "planned_strategy": "tensor-interpreter", "actual_strategy": "tensor-interpreter", "optimizer_applied": true, "program": "64x256 f64: tanh -> *0.5 -> +0.75 -> sigmoid -> *1.25 -> +0.1", "fused_regions_created": 1, "elementwise_ops_fused": 5, "optimizer_rounds": 2, "memory_slots_reused": 0, "memory_peak_bytes": 131072, "memory_naive_bytes": 131072}` |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | `{"parameters": 4160, "loss_first_measured": 0.4343302547931671, "loss_last_measured": 0.3816714882850647, "loss_decreased": true, "nyxo_engine": "nyx_nn::Linear + nyx_nn::losses::mse_loss + nyx_autograd + Sgd", "lowered_to_uir": false}` |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | `{"nyxo_engine": "nyx_aig legacy executor (CompiledGraph::run_legacy)", "graph_nodes_after_opt": 3, "graph_fused_groups": 0, "graph_opt_total_changes": 0}` |
| 10 | `m5.aig_uir.matmul.256x256_f32` | `{"nyxo_engine": "nyx_aig -> nyx_uir interpreter (CompiledGraph::run_uir, cached optimized UIR module)", "graph_nodes_after_opt": 3, "graph_fused_groups": 0, "uir_values_after_opt": 3, "uir_fused_regions_created": 0, "uir_elementwise_ops_fused": 0, "uir_optimizer_rounds": 1}` |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | `{"nyxo_engine": "nyx_aig legacy executor (CompiledGraph::run_legacy)", "graph_nodes_after_opt": 2, "graph_fused_groups": 0, "graph_opt_total_changes": 0}` |
| 12 | `m5.aig_uir.softmax.64x512_f32` | `{"nyxo_engine": "nyx_aig -> nyx_uir interpreter (CompiledGraph::run_uir, cached optimized UIR module)", "graph_nodes_after_opt": 2, "graph_fused_groups": 0, "uir_values_after_opt": 2, "uir_fused_regions_created": 0, "uir_elementwise_ops_fused": 0, "uir_optimizer_rounds": 1}` |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | `{"nyxo_engine": "nyx_aig legacy executor (CompiledGraph::run_legacy)", "graph_nodes_after_opt": 4, "graph_fused_groups": 0, "graph_opt_total_changes": 0}` |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | `{"nyxo_engine": "nyx_aig -> nyx_uir interpreter (CompiledGraph::run_uir, cached optimized UIR module)", "graph_nodes_after_opt": 4, "graph_fused_groups": 0, "uir_values_after_opt": 4, "uir_fused_regions_created": 0, "uir_elementwise_ops_fused": 0, "uir_optimizer_rounds": 1}` |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | `{"nyxo_engine": "nyx_aig legacy executor (CompiledGraph::run_legacy)", "graph_nodes_after_opt": 3, "graph_fused_groups": 0, "graph_opt_total_changes": 0}` |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | `{"nyxo_engine": "nyx_aig -> nyx_uir interpreter (CompiledGraph::run_uir, cached optimized UIR module)", "graph_nodes_after_opt": 3, "graph_fused_groups": 0, "uir_values_after_opt": 3, "uir_fused_regions_created": 0, "uir_elementwise_ops_fused": 0, "uir_optimizer_rounds": 1}` |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | `{"nyxo_engine": "nyx_aig legacy executor (CompiledGraph::run_legacy)", "graph_nodes_after_opt": 9, "graph_fused_groups": 1, "graph_opt_total_changes": 1}` |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | `{"nyxo_engine": "nyx_aig -> nyx_uir interpreter (CompiledGraph::run_uir, cached optimized UIR module)", "graph_nodes_after_opt": 9, "graph_fused_groups": 1, "uir_values_after_opt": 10, "uir_fused_regions_created": 0, "uir_elementwise_ops_fused": 0, "uir_optimizer_rounds": 1}` |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | `{"nyxo_engine": "nyx_aig legacy executor (CompiledGraph::run_legacy)", "graph_nodes_after_opt": 3, "graph_fused_groups": 0, "graph_opt_total_changes": 0}` |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | `{"nyxo_engine": "nyx_aig -> nyx_uir interpreter (CompiledGraph::run_uir, cached optimized UIR module)", "graph_nodes_after_opt": 3, "graph_fused_groups": 0, "uir_values_after_opt": 3, "uir_fused_regions_created": 0, "uir_elementwise_ops_fused": 0, "uir_optimizer_rounds": 1}` |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | `{"nyxo_engine": "nyx_aig legacy executor (CompiledGraph::run_legacy)", "graph_nodes_after_opt": 8, "graph_fused_groups": 0, "graph_opt_total_changes": 0}` |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | `{"nyxo_engine": "nyx_aig -> nyx_uir interpreter (CompiledGraph::run_uir, cached optimized UIR module)", "graph_nodes_after_opt": 8, "graph_fused_groups": 0, "uir_values_after_opt": 8, "uir_fused_regions_created": 0, "uir_elementwise_ops_fused": 0, "uir_optimizer_rounds": 1}` |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | `{"nyxo_engine": "nyx_aig legacy executor (CompiledGraph::run_legacy)", "graph_nodes_after_opt": 3, "graph_fused_groups": 1, "graph_opt_total_changes": 0}` |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | `{"nyxo_engine": "nyx_aig -> nyx_uir interpreter (CompiledGraph::run_uir, cached optimized UIR module)", "graph_nodes_after_opt": 3, "graph_fused_groups": 1, "uir_values_after_opt": 3, "uir_fused_regions_created": 0, "uir_elementwise_ops_fused": 0, "uir_optimizer_rounds": 1}` |

### 15.4 Primary `m7` correctness and validation checks by row (Table 15.4)

This compact table gives passed/total checks and every check kind for each row (25 rows, 332 checks total, 0 failed). The full 43,680-byte per-check listing, including each check's detail string, is present in `benchmarks/ai/results/comparison_m7.json` (`results[*].checks`) and `mission7_manifest.json`; it is omitted here only for length, not because any check failed or is unavailable.

| # | Benchmark | Checks passed | Check kinds (all passed) |
|---:|---|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | 11/11 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, deterministic_fields, deterministic_extras_constant, no_output_fingerprint_expected, scalar_result_matches_reference, nyxo_metadata_contract, throughput_ratio_consistency |
| 1 | `m5.uir.scalar.sum_loop.jit` | 11/11 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, deterministic_fields, deterministic_extras_constant, no_output_fingerprint_expected, scalar_result_matches_reference, nyxo_metadata_contract, throughput_ratio_consistency |
| 2 | `m5.uir.scalar.sum_loop.aot` | 9/9 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, deterministic_fields, deterministic_extras_constant, no_output_fingerprint_expected, nyxo_only_self_check |
| 3 | `m5.uir.bigint.factorial50.interpreter` | 11/11 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, deterministic_fields, deterministic_extras_constant, no_output_fingerprint_expected, scalar_result_matches_reference, nyxo_metadata_contract, throughput_ratio_consistency |
| 4 | `m5.uir.scalar.float_loop.jit` | 11/11 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, deterministic_fields, deterministic_extras_constant, no_output_fingerprint_expected, scalar_result_matches_reference, nyxo_metadata_contract, throughput_ratio_consistency |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | 12/12 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, deterministic_fields, deterministic_extras_constant, no_output_fingerprint_expected, scalar_result_matches_reference, nyxo_metadata_contract, throughput_ratio_consistency, close_comparison_min_101_pooled_reps |
| 6 | `m5.uir.tensor.elem_chain.unfused` | 14/14 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency, close_comparison_min_101_pooled_reps |
| 7 | `m5.uir.tensor.elem_chain.fused` | 13/13 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | 13/13 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, deterministic_fields, deterministic_extras_constant, no_output_fingerprint_expected, training_parameters_match, training_loss_decreased, training_losses_match_reference, nyxo_metadata_contract, throughput_ratio_consistency |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | 14/14 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, work_per_iter_consistent, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency |
| 10 | `m5.aig_uir.matmul.256x256_f32` | 15/15 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, work_per_iter_consistent, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency, close_comparison_min_101_pooled_reps |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | 14/14 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, work_per_iter_consistent, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency |
| 12 | `m5.aig_uir.softmax.64x512_f32` | 15/15 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, work_per_iter_consistent, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency, close_comparison_min_101_pooled_reps |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | 14/14 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, work_per_iter_consistent, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | 15/15 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, work_per_iter_consistent, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency, close_comparison_min_101_pooled_reps |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | 14/14 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, work_per_iter_consistent, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | 14/14 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, work_per_iter_consistent, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | 14/14 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, work_per_iter_consistent, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | 14/14 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, work_per_iter_consistent, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 13/13 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 13/13 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | 15/15 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, work_per_iter_consistent, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency, close_comparison_min_101_pooled_reps |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | 14/14 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, work_per_iter_consistent, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | 15/15 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, work_per_iter_consistent, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency, close_comparison_min_101_pooled_reps |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | 14/14 | raw_arithmetic, schedule_and_warmup, raw_samples_finite_positive, statistics_match_raw, all_numeric_values_finite, work_per_iter_consistent, deterministic_fields, deterministic_extras_constant, fingerprint_determinism_and_tolerance, cross_side_fingerprint_agreement, shared_deterministic_extras_equal, nyxo_metadata_contract, pair_fingerprint_parity, throughput_ratio_consistency |

### 15.5 Primary tier and domain summaries (Table 15.5)

Tier summary for the primary `m7` side (`NYXO-ONLY` AOT row has no S and is excluded from the matched geomean):

| Tier | Rows | Matched | NYXO-ONLY | WIN | LOSS | TIE | INVALID | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| runtime | 5 | 5 | 0 | 1 | 2 | 2 | 0 | 0.695734 (n=5) |
| native | 2 | 2 | 0 | 2 | 0 | 0 | 0 | 13.962 (n=2) |
| end-to-end | 2 | 1 | 1 | 0 | 1 | 0 | 0 | 0.465432 (n=1) |
| integrated | 16 | 16 | 0 | 9 | 0 | 7 | 0 | 1.66698 (n=16) |

Domain summary for the primary `m7` side:

| Domain | Rows | Matched | NYXO-ONLY | WIN | LOSS | TIE | INVALID | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G_unified_compiler_runtime` | 8 | 7 | 1 | 3 | 2 | 2 | 0 | 1.63903 (n=7) |
| `B_machine_learning_training` | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0.465432 (n=1) |
| `A_numerical_computing` | 16 | 16 | 0 | 9 | 0 | 7 | 0 | 1.66698 (n=16) |

All-tier geomean (`1.572902`) is reported for context only and is **not** a pooled cross-tier headline.

### 15.6 Five-side tier summaries

### Side `m7` — new mission code + Protocol 7.0 harness_m7 timing (primary candidate)

| Tier | Rows | WIN | LOSS | TIE | NYXO-ONLY | INVALID | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---:|---:|
| runtime | 5 | 1 | 2 | 2 | 0 | 0 | 0.695734 (n=5) |
| native | 2 | 2 | 0 | 0 | 0 | 0 | 13.962 (n=2) |
| end-to-end | 2 | 0 | 1 | 0 | 1 | 0 | 0.465432 (n=1) |
| integrated | 16 | 9 | 0 | 7 | 0 | 0 | 1.66698 (n=16) |

| Domain | Rows | WIN | LOSS | TIE | NYXO-ONLY | INVALID | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `G_unified_compiler_runtime` | 8 | 3 | 2 | 2 | 1 | 0 | 1.63903 (n=7) |
| `B_machine_learning_training` | 1 | 0 | 1 | 0 | 0 | 0 | 0.465432 (n=1) |
| `A_numerical_computing` | 16 | 9 | 0 | 7 | 0 | 0 | 1.66698 (n=16) |

### Side `oldmethod` — new mission code + frozen Protocol 6.0 harness timing (rebuilt control)

| Tier | Rows | WIN | LOSS | TIE | NYXO-ONLY | INVALID | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---:|---:|
| runtime | 5 | 2 | 2 | 1 | 0 | 0 | 0.800836 (n=5) |
| native | 2 | 2 | 0 | 0 | 0 | 0 | 17.6625 (n=2) |
| end-to-end | 2 | 0 | 1 | 0 | 1 | 0 | 0.707597 (n=1) |
| integrated | 16 | 7 | 6 | 3 | 0 | 0 | 0.86354 (n=16) |

| Domain | Rows | WIN | LOSS | TIE | NYXO-ONLY | INVALID | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `G_unified_compiler_runtime` | 8 | 4 | 2 | 1 | 1 | 0 | 1.93822 (n=7) |
| `B_machine_learning_training` | 1 | 0 | 1 | 0 | 0 | 0 | 0.707597 (n=1) |
| `A_numerical_computing` | 16 | 7 | 6 | 3 | 0 | 0 | 0.86354 (n=16) |

### Side `m6_frozen` — preserved Protocol 6.0 release binary built at bc0b1dc + Protocol 6.0 timing (baseline)

| Tier | Rows | WIN | LOSS | TIE | NYXO-ONLY | INVALID | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---:|---:|
| runtime | 5 | 0 | 4 | 1 | 0 | 0 | 0.421029 (n=5) |
| native | 2 | 2 | 0 | 0 | 0 | 0 | 18.94 (n=2) |
| end-to-end | 2 | 0 | 1 | 0 | 1 | 0 | 0.545019 (n=1) |
| integrated | 16 | 0 | 10 | 6 | 0 | 0 | 0.526483 (n=16) |

| Domain | Rows | WIN | LOSS | TIE | NYXO-ONLY | INVALID | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `G_unified_compiler_runtime` | 8 | 2 | 4 | 1 | 1 | 0 | 1.24916 (n=7) |
| `B_machine_learning_training` | 1 | 0 | 1 | 0 | 0 | 0 | 0.545019 (n=1) |
| `A_numerical_computing` | 16 | 0 | 10 | 6 | 0 | 0 | 0.526483 (n=16) |

### Side `m7_baseline` — pristine bc0b1dc source snapshot + Protocol 7.0 harness_m7 timing (control)

| Tier | Rows | WIN | LOSS | TIE | NYXO-ONLY | INVALID | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---:|---:|
| runtime | 5 | 1 | 4 | 0 | 0 | 0 | 0.544822 (n=5) |
| native | 2 | 2 | 0 | 0 | 0 | 0 | 18.0303 (n=2) |
| end-to-end | 2 | 0 | 1 | 0 | 1 | 0 | 0.401374 (n=1) |
| integrated | 16 | 8 | 4 | 4 | 0 | 0 | 1.01856 (n=16) |

| Domain | Rows | WIN | LOSS | TIE | NYXO-ONLY | INVALID | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `G_unified_compiler_runtime` | 8 | 3 | 4 | 0 | 1 | 0 | 1.4807 (n=7) |
| `B_machine_learning_training` | 1 | 0 | 1 | 0 | 0 | 0 | 0.401374 (n=1) |
| `A_numerical_computing` | 16 | 8 | 4 | 4 | 0 | 0 | 1.01856 (n=16) |

### 15.7 Per-row five-side contrasts (candidate vs baseline)

Each subsection is one internal side contrast (candidate is the first-named side, baseline the second); these are engineering attribution rows, not matched external verdicts. `S > 1` means candidate faster; `% time change` is candidate relative to baseline (negative = candidate faster).

#### `total`: `m7` vs `m6_frozen`

| # | Benchmark | Candidate P50 ms | Baseline P50 ms | S | 95% CI | MW p | block median ratios (b1..b4) | % time change | Verdict |
|---:|---|---:|---:|---:|---|---:|---|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | 70.7666 | 71.5778 | 1.01146 | [0.846813, 1.22368] | 0.3025 | 0.941, 0.8246, 0.9852, 1.563 | -1.13% | NO SIGNIFICANT DIFFERENCE |
| 1 | `m5.uir.scalar.sum_loop.jit` | 1.64855 | 1.20625 | 0.731704 | [0.658494, 0.816423] | 0 | 1.493, 0.8227, 1.454, 1.82 | +36.67% | SLOWER |
| 2 | `m5.uir.scalar.sum_loop.aot` | 7.7329 | 6.2872 | 0.813046 | [0.737527, 0.894382] | 0.03745 | 0.5639, 0.7783, 1.381, 1.551 | +22.99% | NO SIGNIFICANT DIFFERENCE |
| 3 | `m5.uir.bigint.factorial50.interpreter` | 0.0291 | 0.0413 | 1.41924 | [0.852234, 2.44965] | 0.282 | 0.7811, 0.2954, 0.8907, 1.492 | -29.54% | NO SIGNIFICANT DIFFERENCE |
| 4 | `m5.uir.scalar.float_loop.jit` | 2.78255 | 2.06655 | 0.742682 | [0.582282, 0.910687] | 0 | 1.35, 1.004, 1.288, 1.872 | +34.65% | SLOWER |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | 0.01105 | 0.01455 | 1.31674 | [0.531818, 1.4462] | 0.002078 | 0.7351, 0.5518, 1.352, 3.611 | -24.05% | NO SIGNIFICANT DIFFERENCE |
| 6 | `m5.uir.tensor.elem_chain.unfused` | 0.8609 | 1.7576 | 2.04158 | [1.72762, 2.25288] | 0 | 0.2825, 0.4076, 0.433, 1.152 | -51.02% | FASTER |
| 7 | `m5.uir.tensor.elem_chain.fused` | 0.40935 | 1.307 | 3.19287 | [2.56985, 4.76948] | 0 | 0.1325, 0.2653, 0.239, 0.6548 | -68.68% | FASTER |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | 0.23215 | 0.19825 | 0.853974 | [0.668446, 0.907282] | 0 | 1.008, 1.073, 1.566, 3.021 | +17.10% | SLOWER |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | 0.77005 | 1.12205 | 1.45711 | [1.26327, 1.88305] | 0 | 0.426, 0.2697, 0.682, 1.967 | -31.37% | FASTER |
| 10 | `m5.aig_uir.matmul.256x256_f32` | 0.8909 | 1.4286 | 1.60355 | [1.39654, 1.70028] | 0 | 0.6393, 0.4232, 0.6031, 2.016 | -37.64% | FASTER |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | 0.40035 | 0.8082 | 2.01873 | [1.88346, 2.20711] | 0 | 0.3478, 0.1926, 0.4449, 1.06 | -50.46% | FASTER |
| 12 | `m5.aig_uir.softmax.64x512_f32` | 0.3765 | 0.8576 | 2.27782 | [2.12959, 2.39456] | 0 | 0.3852, 0.3091, 0.3778, 1.008 | -56.10% | FASTER |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | 0.047 | 0.24235 | 5.15638 | [5.01372, 5.94182] | 0 | 0.1181, 0.1097, 0.1812, 0.4845 | -80.61% | FASTER |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | 0.0444 | 0.2451 | 5.52027 | [4.97752, 5.78327] | 0 | 0.153, 0.1577, 0.1906, 0.4939 | -81.89% | FASTER |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | 0.0323 | 0.2059 | 6.37461 | [5.03482, 6.9547] | 0 | 0.1707, 0.0985, 0.1706, 0.3996 | -84.31% | FASTER |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | 0.0329 | 0.2068 | 6.28571 | [5.55814, 6.7902] | 0 | 0.1597, 0.1037, 0.1697, 0.4427 | -84.09% | FASTER |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | 2.68145 | 2.38725 | 0.890283 | [0.822508, 0.987771] | 0.08713 | 0.9472, 0.9293, 0.9023, 1.84 | +12.32% | NO SIGNIFICANT DIFFERENCE |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | 2.1569 | 2.5445 | 1.1797 | [0.939957, 1.29171] | 0.2395 | 0.5919, 0.7155, 0.8478, 2.089 | -15.23% | NO SIGNIFICANT DIFFERENCE |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 0.01915 | 0.16805 | 8.77546 | [5.3138, 11.1491] | 0 | 0.1434, 0.08349, 0.092, 0.3537 | -88.61% | FASTER |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 0.02695 | 0.1862 | 6.90909 | [5.08418, 11.6609] | 0 | 0.1208, 0.0823, 0.08727, 0.3146 | -85.53% | FASTER |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | 0.17215 | 0.32675 | 1.89805 | [1.86174, 1.94258] | 0 | 0.3382, 0.5028, 0.4108, 1.565 | -47.31% | FASTER |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | 0.18085 | 0.374 | 2.06801 | [1.54287, 2.52684] | 0 | 0.2788, 0.3581, 0.5603, 1.075 | -51.64% | FASTER |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | 0.2965 | 2.92745 | 9.87336 | [9.21194, 13.2798] | 0 | 0.086, 0.06965, 0.07627, 0.1228 | -89.87% | FASTER |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | 0.2946 | 0.9939 | 3.37373 | [3.21834, 4.43523] | 0 | 0.298, 0.2377, 0.164, 0.3175 | -70.36% | FASTER |

#### `code_new_method`: `m7` vs `m7_baseline`

| # | Benchmark | Candidate P50 ms | Baseline P50 ms | S | 95% CI | MW p | block median ratios (b1..b4) | % time change | Verdict |
|---:|---|---:|---:|---:|---|---:|---|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | 70.7666 | 71.9697 | 1.017 | [0.899472, 1.22307] | 0.4955 | 0.2613, 0.9832, 0.8469, 1.525 | -1.67% | NO SIGNIFICANT DIFFERENCE |
| 1 | `m5.uir.scalar.sum_loop.jit` | 1.64855 | 1.4912 | 0.904552 | [0.819947, 1.05149] | 0.005938 | 0.7699, 1.161, 0.8977, 1.91 | +10.55% | NO SIGNIFICANT DIFFERENCE |
| 2 | `m5.uir.scalar.sum_loop.aot` | 7.7329 | 6.671 | 0.862678 | [0.769931, 1.0069] | 0.2407 | 0.4249, 0.694, 1.359, 1.581 | +15.92% | NO SIGNIFICANT DIFFERENCE |
| 3 | `m5.uir.bigint.factorial50.interpreter` | 0.0291 | 0.02185 | 0.750859 | [0.633562, 1.08302] | 9.3200e-04 | 0.7457, 0.8937, 1.196, 1.701 | +33.18% | NO SIGNIFICANT DIFFERENCE |
| 4 | `m5.uir.scalar.float_loop.jit` | 2.78255 | 1.8446 | 0.662917 | [0.57396, 0.702435] | 0 | 0.821, 1.303, 1.29, 1.9 | +50.85% | SLOWER |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | 0.01105 | 0.00635 | 0.574661 | [0.513633, 0.673797] | 0 | 0.3964, 1.289, 1.587, 3.813 | +74.02% | SLOWER |
| 6 | `m5.uir.tensor.elem_chain.unfused` | 0.8609 | 1.60225 | 1.86113 | [1.66587, 2.07956] | 0 | 0.1573, 0.4316, 0.4468, 1.199 | -46.27% | FASTER |
| 7 | `m5.uir.tensor.elem_chain.fused` | 0.40935 | 1.70205 | 4.15793 | [2.73206, 5.56653] | 0 | 0.1119, 0.2205, 0.2623, 0.6276 | -75.95% | FASTER |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | 0.23215 | 0.2692 | 1.15959 | [0.657847, 1.41182] | 0.3322 | 0.5802, 0.6723, 1.75, 2.051 | -13.76% | NO SIGNIFICANT DIFFERENCE |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | 0.77005 | 0.4833 | 0.627622 | [0.439549, 0.951316] | 4.0000e-05 | 0.6898, 0.6393, 2.959, 4.274 | +59.33% | SLOWER |
| 10 | `m5.aig_uir.matmul.256x256_f32` | 0.8909 | 0.58785 | 0.659838 | [0.555835, 0.950564] | 0 | 0.9643, 0.7303, 1.775, 2.88 | +51.55% | SLOWER |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | 0.40035 | 0.6293 | 1.57187 | [1.44005, 1.74031] | 0 | 0.5779, 0.2286, 0.5283, 1.142 | -36.38% | FASTER |
| 12 | `m5.aig_uir.softmax.64x512_f32` | 0.3765 | 0.458 | 1.21647 | [1.1105, 1.34508] | 0 | 0.2494, 0.7093, 0.7245, 1.205 | -17.80% | FASTER |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | 0.047 | 0.1451 | 3.08723 | [2.67647, 4.56756] | 0 | 0.2115, 0.3516, 0.1827, 0.7379 | -67.61% | FASTER |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | 0.0444 | 0.13255 | 2.98536 | [2.61571, 3.13412] | 0 | 0.176, 0.3345, 0.3136, 0.7657 | -66.50% | FASTER |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | 0.0323 | 0.0782 | 2.42105 | [1.90427, 2.53884] | 0 | 0.394, 0.4155, 0.3911, 0.8793 | -58.70% | FASTER |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | 0.0329 | 0.07825 | 2.37842 | [2.08308, 2.74189] | 0 | 0.07546, 0.4204, 0.3361, 0.9377 | -57.95% | FASTER |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | 2.68145 | 2.4909 | 0.928938 | [0.871326, 1.00383] | 0.7753 | 0.2954, 0.8919, 0.9605, 1.846 | +7.65% | NO SIGNIFICANT DIFFERENCE |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | 2.1569 | 2.0877 | 0.967917 | [0.862389, 1.0642] | 0.6641 | 0.4869, 0.8789, 0.9904, 2.178 | +3.31% | NO SIGNIFICANT DIFFERENCE |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 0.01915 | 0.0173 | 0.903394 | [0.604973, 1.0875] | 0.8832 | 0.7758, 0.9034, 0.7321, 2.748 | +10.69% | NO SIGNIFICANT DIFFERENCE |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 0.02695 | 0.02065 | 0.766234 | [0.70085, 1.23353] | 0.1322 | 0.6649, 0.8043, 0.5937, 2.07 | +30.51% | NO SIGNIFICANT DIFFERENCE |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | 0.17215 | 0.27395 | 1.59135 | [1.56588, 1.63296] | 0 | 0.3594, 0.6083, 0.4861, 1.819 | -37.16% | FASTER |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | 0.18085 | 0.317 | 1.75283 | [1.50534, 2.13879] | 0 | 0.4419, 0.4468, 0.4643, 1.342 | -42.95% | FASTER |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | 0.2965 | 2.80305 | 9.45379 | [8.76262, 12.6486] | 0 | 0.02205, 0.08066, 0.07012, 0.1967 | -89.42% | FASTER |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | 0.2946 | 1.13135 | 3.84029 | [3.59526, 4.95406] | 0 | 0.181, 0.2911, 0.1808, 0.2246 | -73.96% | FASTER |

#### `code_old_method`: `oldmethod` vs `m6_frozen`

| # | Benchmark | Candidate P50 ms | Baseline P50 ms | S | 95% CI | MW p | block median ratios (b1..b4) | % time change | Verdict |
|---:|---|---:|---:|---:|---|---:|---|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | 77.1463 | 71.5778 | 0.92782 | [0.739408, 1.19358] | 0.05463 | 1.804, 1.003, 1.039, 1.058 | +7.78% | NO SIGNIFICANT DIFFERENCE |
| 1 | `m5.uir.scalar.sum_loop.jit` | 1.21 | 1.20625 | 0.996901 | [0.823793, 1.18899] | 0.5212 | 1.249, 0.8272, 0.9934, 0.9583 | +0.31% | NO SIGNIFICANT DIFFERENCE |
| 2 | `m5.uir.scalar.sum_loop.aot` | 7.21685 | 6.2872 | 0.871183 | [0.776976, 1.08573] | 0.9622 | 0.5725, 1.145, 0.9893, 1.015 | +14.79% | NO SIGNIFICANT DIFFERENCE |
| 3 | `m5.uir.bigint.factorial50.interpreter` | 0.0289 | 0.0413 | 1.42907 | [0.86062, 2.48566] | 0.00449 | 0.3789, 0.7256, 1.176, 0.9439 | -30.02% | NO SIGNIFICANT DIFFERENCE |
| 4 | `m5.uir.scalar.float_loop.jit` | 2.36895 | 2.06655 | 0.872349 | [0.665004, 1.10861] | 0.3425 | 0.929, 1.081, 1.333, 0.9889 | +14.63% | NO SIGNIFICANT DIFFERENCE |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | 0.0084 | 0.01455 | 1.73214 | [0.702381, 2.02778] | 0.00427 | 0.9536, 0.5686, 1.333, 0.8673 | -42.27% | NO SIGNIFICANT DIFFERENCE |
| 6 | `m5.uir.tensor.elem_chain.unfused` | 0.7395 | 1.7576 | 2.37674 | [1.99198, 2.57608] | 0 | 0.2733, 0.4106, 0.4637, 0.3633 | -57.93% | FASTER |
| 7 | `m5.uir.tensor.elem_chain.fused` | 0.28655 | 1.307 | 4.56116 | [4.01912, 6.55966] | 0 | 0.1074, 0.1633, 0.193, 0.2164 | -78.08% | FASTER |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | 0.1527 | 0.19825 | 1.2983 | [0.997242, 1.51155] | 0.974 | 0.8761, 1.022, 1.051, 1.058 | -22.98% | NO SIGNIFICANT DIFFERENCE |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | 1.0129 | 1.12205 | 1.10776 | [0.930485, 1.48211] | 0.1299 | 1.246, 0.6325, 0.8504, 0.8787 | -9.73% | NO SIGNIFICANT DIFFERENCE |
| 10 | `m5.aig_uir.matmul.256x256_f32` | 1.6713 | 1.4286 | 0.854784 | [0.785573, 1.00847] | 0.03669 | 0.7851, 1.334, 1.401, 0.9218 | +16.99% | NO SIGNIFICANT DIFFERENCE |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | 0.58485 | 0.8082 | 1.38189 | [1.30374, 1.49885] | 0 | 0.5733, 0.7629, 0.6442, 0.4793 | -27.64% | FASTER |
| 12 | `m5.aig_uir.softmax.64x512_f32` | 0.55035 | 0.8576 | 1.55828 | [1.46313, 1.63217] | 0 | 0.5805, 0.7563, 0.6184, 0.4468 | -35.83% | FASTER |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | 0.1683 | 0.24235 | 1.43999 | [1.13161, 1.68052] | 0 | 0.5339, 0.6163, 0.6457, 0.5615 | -30.55% | FASTER |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | 0.1498 | 0.2451 | 1.63618 | [1.47492, 1.70371] | 0 | 0.4837, 0.898, 0.6843, 0.571 | -38.88% | FASTER |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | 0.1399 | 0.2059 | 1.47177 | [1.31496, 1.54233] | 0 | 0.502, 0.6691, 0.7733, 0.665 | -32.05% | FASTER |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | 0.1484 | 0.2068 | 1.39353 | [1.2188, 1.5364] | 0 | 0.7155, 0.6981, 0.7513, 0.6591 | -28.24% | FASTER |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | 2.15965 | 2.38725 | 1.10539 | [1.02699, 1.26599] | 9.0000e-06 | 0.8874, 0.9809, 0.8112, 0.6712 | -9.53% | FASTER |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | 1.96635 | 2.5445 | 1.29402 | [1.05431, 1.40585] | 4.0000e-06 | 0.636, 0.7309, 0.8299, 0.74 | -22.72% | FASTER |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 0.1157 | 0.16805 | 1.45246 | [1.07699, 1.7534] | 0 | 0.5909, 0.5185, 1.033, 0.7096 | -31.15% | FASTER |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 0.1249 | 0.1862 | 1.49079 | [0.99359, 1.97532] | 0 | 0.6375, 0.4899, 1.067, 0.6908 | -32.92% | NO SIGNIFICANT DIFFERENCE |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | 0.186 | 0.32675 | 1.75672 | [1.45875, 2.09225] | 0 | 0.4393, 0.452, 0.821, 0.3352 | -43.08% | FASTER |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | 0.1914 | 0.374 | 1.95402 | [1.38517, 2.86382] | 0 | 0.3919, 0.3079, 1.112, 0.2983 | -48.82% | FASTER |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | 0.33975 | 2.92745 | 8.61648 | [8.19227, 11.6332] | 0 | 0.1014, 0.07947, 0.1317, 0.06372 | -88.39% | FASTER |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | 0.32695 | 0.9939 | 3.03991 | [2.84697, 3.42097] | 0 | 0.4472, 0.2663, 0.2872, 0.1695 | -67.10% | FASTER |

#### `method_new_code`: `m7` vs `oldmethod`

| # | Benchmark | Candidate P50 ms | Baseline P50 ms | S | 95% CI | MW p | block median ratios (b1..b4) | % time change | Verdict |
|---:|---|---:|---:|---:|---|---:|---|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | 70.7666 | 77.1463 | 1.09015 | [0.883121, 1.34332] | 0.9326 | 0.5216, 0.8224, 0.9486, 1.477 | -8.27% | NO SIGNIFICANT DIFFERENCE |
| 1 | `m5.uir.scalar.sum_loop.jit` | 1.64855 | 1.21 | 0.733978 | [0.655823, 0.84962] | 0 | 1.196, 0.9946, 1.463, 1.899 | +36.24% | SLOWER |
| 2 | `m5.uir.scalar.sum_loop.aot` | 7.7329 | 7.21685 | 0.933266 | [0.740374, 1.02992] | 0.0341 | 0.9849, 0.6795, 1.396, 1.529 | +7.15% | NO SIGNIFICANT DIFFERENCE |
| 3 | `m5.uir.bigint.factorial50.interpreter` | 0.0291 | 0.0289 | 0.993127 | [0.952055, 1.09434] | 0.954 | 2.062, 0.407, 0.7573, 1.581 | +0.69% | NO SIGNIFICANT DIFFERENCE |
| 4 | `m5.uir.scalar.float_loop.jit` | 2.78255 | 2.36895 | 0.851359 | [0.767523, 0.937982] | 0 | 1.453, 0.9286, 0.9665, 1.893 | +17.46% | SLOWER |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | 0.01105 | 0.0084 | 0.760181 | [0.648649, 0.888889] | 0 | 0.7708, 0.9706, 1.014, 4.163 | +31.55% | SLOWER |
| 6 | `m5.uir.tensor.elem_chain.unfused` | 0.8609 | 0.7395 | 0.858985 | [0.801535, 0.942911] | 0 | 1.033, 0.9928, 0.9336, 3.172 | +16.42% | SLOWER |
| 7 | `m5.uir.tensor.elem_chain.fused` | 0.40935 | 0.28655 | 0.700012 | [0.587258, 0.789069] | 0 | 1.234, 1.624, 1.238, 3.026 | +42.85% | SLOWER |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | 0.23215 | 0.1527 | 0.657764 | [0.53592, 0.806856] | 0 | 1.15, 1.049, 1.49, 2.856 | +52.03% | SLOWER |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | 0.77005 | 1.0129 | 1.31537 | [1.09924, 1.57988] | 3.0000e-06 | 0.3418, 0.4263, 0.802, 2.239 | -23.98% | FASTER |
| 10 | `m5.aig_uir.matmul.256x256_f32` | 0.8909 | 1.6713 | 1.87597 | [1.52015, 2.07392] | 0 | 0.8143, 0.3171, 0.4305, 2.187 | -46.69% | FASTER |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | 0.40035 | 0.58485 | 1.46085 | [1.38788, 1.5501] | 0 | 0.6067, 0.2525, 0.6906, 2.212 | -31.55% | FASTER |
| 12 | `m5.aig_uir.softmax.64x512_f32` | 0.3765 | 0.55035 | 1.46175 | [1.38606, 1.53432] | 0 | 0.6636, 0.4087, 0.6109, 2.255 | -31.59% | FASTER |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | 0.047 | 0.1683 | 3.58085 | [3.14014, 5.05612] | 0 | 0.2213, 0.178, 0.2806, 0.8629 | -72.07% | FASTER |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | 0.0444 | 0.1498 | 3.37387 | [3.23084, 3.54556] | 0 | 0.3163, 0.1756, 0.2785, 0.8651 | -70.36% | FASTER |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | 0.0323 | 0.1399 | 4.33127 | [3.4398, 4.54545] | 0 | 0.34, 0.1472, 0.2205, 0.601 | -76.91% | FASTER |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | 0.0329 | 0.1484 | 4.51064 | [4.08026, 4.8817] | 0 | 0.2233, 0.1486, 0.226, 0.6717 | -77.83% | FASTER |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | 2.68145 | 2.15965 | 0.805404 | [0.722709, 0.871748] | 0 | 1.067, 0.9474, 1.112, 2.742 | +24.16% | SLOWER |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | 2.1569 | 1.96635 | 0.911656 | [0.833681, 0.968078] | 9.0000e-06 | 0.9307, 0.9789, 1.022, 2.823 | +9.69% | SLOWER |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 0.01915 | 0.1157 | 6.04178 | [3.91992, 7.73688] | 0 | 0.2426, 0.161, 0.0891, 0.4985 | -83.45% | FASTER |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 0.02695 | 0.1249 | 4.63451 | [3.39353, 8.85119] | 0 | 0.1894, 0.168, 0.0818, 0.4554 | -78.42% | FASTER |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | 0.17215 | 0.186 | 1.08045 | [0.906186, 1.29391] | 0.2837 | 0.7699, 1.112, 0.5004, 4.669 | -7.45% | NO SIGNIFICANT DIFFERENCE |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | 0.18085 | 0.1914 | 1.05834 | [0.729406, 1.36747] | 0.4717 | 0.7114, 1.163, 0.5038, 3.602 | -5.51% | NO SIGNIFICANT DIFFERENCE |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | 0.2965 | 0.33975 | 1.14587 | [0.853123, 1.52695] | 0.004078 | 0.8483, 0.8764, 0.5791, 1.927 | -12.73% | NO SIGNIFICANT DIFFERENCE |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | 0.2946 | 0.32695 | 1.10981 | [1.00931, 1.46275] | 0.07637 | 0.6664, 0.8925, 0.571, 1.874 | -9.89% | NO SIGNIFICANT DIFFERENCE |

#### `method_old_code`: `m7_baseline` vs `m6_frozen`

| # | Benchmark | Candidate P50 ms | Baseline P50 ms | S | 95% CI | MW p | block median ratios (b1..b4) | % time change | Verdict |
|---:|---|---:|---:|---:|---|---:|---|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | 71.9697 | 71.5778 | 0.994556 | [0.820136, 1.19864] | 0.1472 | 3.602, 0.8387, 1.163, 1.025 | +0.55% | NO SIGNIFICANT DIFFERENCE |
| 1 | `m5.uir.scalar.sum_loop.jit` | 1.4912 | 1.20625 | 0.808912 | [0.655899, 0.950349] | 6.3100e-04 | 1.94, 0.7085, 1.619, 0.9528 | +23.62% | SLOWER |
| 2 | `m5.uir.scalar.sum_loop.aot` | 6.671 | 6.2872 | 0.942467 | [0.787395, 1.05841] | 0.4729 | 1.327, 1.121, 1.016, 0.9811 | +6.10% | NO SIGNIFICANT DIFFERENCE |
| 3 | `m5.uir.bigint.factorial50.interpreter` | 0.02185 | 0.0413 | 1.89016 | [0.882353, 3.48112] | 0 | 1.047, 0.3305, 0.7449, 0.8776 | -47.09% | NO SIGNIFICANT DIFFERENCE |
| 4 | `m5.uir.scalar.float_loop.jit` | 1.8446 | 2.06655 | 1.12032 | [0.888559, 1.46893] | 0.2913 | 1.644, 0.7702, 0.9987, 0.9853 | -10.74% | NO SIGNIFICANT DIFFERENCE |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | 0.00635 | 0.01455 | 2.29134 | [0.929688, 2.45931] | 0.1266 | 1.854, 0.4281, 0.8519, 0.9469 | -56.36% | NO SIGNIFICANT DIFFERENCE |
| 6 | `m5.uir.tensor.elem_chain.unfused` | 1.60225 | 1.7576 | 1.09696 | [0.914356, 1.23138] | 0.3593 | 1.796, 0.9445, 0.9691, 0.961 | -8.84% | NO SIGNIFICANT DIFFERENCE |
| 7 | `m5.uir.tensor.elem_chain.fused` | 1.70205 | 1.307 | 0.767898 | [0.569918, 1.40101] | 0.2528 | 1.184, 1.203, 0.9112, 1.043 | +30.23% | NO SIGNIFICANT DIFFERENCE |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | 0.2692 | 0.19825 | 0.736441 | [0.553392, 1.21273] | 6.1600e-04 | 1.737, 1.596, 0.8946, 1.473 | +35.79% | NO SIGNIFICANT DIFFERENCE |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | 0.4833 | 1.12205 | 2.32164 | [1.55164, 3.67365] | 0 | 0.6175, 0.4218, 0.2305, 0.4602 | -56.93% | FASTER |
| 10 | `m5.aig_uir.matmul.256x256_f32` | 0.58785 | 1.4286 | 2.43021 | [1.70619, 2.72451] | 0 | 0.663, 0.5795, 0.3397, 0.7 | -58.85% | FASTER |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | 0.6293 | 0.8082 | 1.28428 | [1.1636, 1.43184] | 1.0000e-06 | 0.6019, 0.8424, 0.8421, 0.9281 | -22.14% | FASTER |
| 12 | `m5.aig_uir.softmax.64x512_f32` | 0.458 | 0.8576 | 1.87249 | [1.68025, 2.03867] | 0 | 1.545, 0.4358, 0.5215, 0.8362 | -46.59% | FASTER |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | 0.1451 | 0.24235 | 1.67023 | [1.1351, 1.9717] | 0 | 0.5584, 0.3119, 0.9915, 0.6566 | -40.13% | FASTER |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | 0.13255 | 0.2451 | 1.84911 | [1.66767, 2.10654] | 0 | 0.8692, 0.4715, 0.6077, 0.645 | -45.92% | FASTER |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | 0.0782 | 0.2059 | 2.63299 | [2.35678, 3.00439] | 0 | 0.4332, 0.2371, 0.4361, 0.4545 | -62.02% | FASTER |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | 0.07825 | 0.2068 | 2.64281 | [2.19864, 3.01165] | 0 | 2.117, 0.2468, 0.505, 0.4722 | -62.16% | FASTER |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | 2.4909 | 2.38725 | 0.958389 | [0.884096, 1.05926] | 0.2804 | 3.206, 1.042, 0.9394, 0.9969 | +4.34% | NO SIGNIFICANT DIFFERENCE |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | 2.0877 | 2.5445 | 1.2188 | [0.98061, 1.35945] | 0.07186 | 1.216, 0.814, 0.8561, 0.9589 | -17.95% | NO SIGNIFICANT DIFFERENCE |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 0.0173 | 0.16805 | 9.71387 | [7.70977, 10.5732] | 0 | 0.1848, 0.09241, 0.1257, 0.1287 | -89.70% | FASTER |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 0.02065 | 0.1862 | 9.01695 | [6.91514, 9.60584] | 0 | 0.1816, 0.1023, 0.147, 0.152 | -88.91% | FASTER |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | 0.27395 | 0.32675 | 1.19274 | [1.15728, 1.22147] | 1.6000e-05 | 0.9411, 0.8265, 0.845, 0.8603 | -16.16% | FASTER |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | 0.317 | 0.374 | 1.17981 | [0.88264, 1.45735] | 0.007169 | 0.6309, 0.8016, 1.207, 0.8007 | -15.24% | NO SIGNIFICANT DIFFERENCE |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | 2.80305 | 2.92745 | 1.04438 | [0.968671, 1.11974] | 0.3573 | 3.901, 0.8636, 1.088, 0.6244 | -4.25% | NO SIGNIFICANT DIFFERENCE |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | 1.13135 | 0.9939 | 0.878508 | [0.757085, 0.9365] | 0.001537 | 1.647, 0.8164, 0.9072, 1.414 | +13.83% | SLOWER |

### 15.8 Contrast tier summaries

### Contrast `total` — total measured effect: new code + Protocol 7.0 timing vs baseline binary + Protocol 6.0 timing

| Group | Rows | FASTER | SLOWER | NSD | INVALID | Geomean S |
|---|---:|---:|---:|---:|---:|---:|
| tier: native | 2 | 0 | 2 | 0 | 0 | 0.737172 |
| tier: runtime | 5 | 2 | 0 | 3 | 0 | 1.65246 |
| tier: integrated | 16 | 14 | 0 | 2 | 0 | 3.16625 |
| tier: end-to-end | 2 | 0 | 1 | 1 | 0 | 0.833258 |
| domain: `G_unified_compiler_runtime` | 8 | 2 | 2 | 4 | 0 | 1.23592 |
| domain: `B_machine_learning_training` | 1 | 0 | 1 | 0 | 0 | 0.853974 |
| domain: `A_numerical_computing` | 16 | 14 | 0 | 2 | 0 | 3.16625 |

### Contrast `code_new_method` — code effect under Protocol 7.0 timing (new code vs baseline code)

| Group | Rows | FASTER | SLOWER | NSD | INVALID | Geomean S |
|---|---:|---:|---:|---:|---:|---:|
| tier: native | 2 | 0 | 1 | 1 | 0 | 0.774366 |
| tier: runtime | 5 | 2 | 1 | 2 | 0 | 1.277 |
| tier: integrated | 16 | 10 | 2 | 4 | 0 | 1.63659 |
| tier: end-to-end | 2 | 0 | 0 | 2 | 0 | 1.00018 |
| domain: `G_unified_compiler_runtime` | 8 | 2 | 2 | 4 | 0 | 1.07297 |
| domain: `B_machine_learning_training` | 1 | 0 | 0 | 1 | 0 | 1.15959 |
| domain: `A_numerical_computing` | 16 | 10 | 2 | 4 | 0 | 1.63659 |

### Contrast `code_old_method` — code effect under Protocol 6.0 timing (new code vs baseline code)

| Group | Rows | FASTER | SLOWER | NSD | INVALID | Geomean S |
|---|---:|---:|---:|---:|---:|---:|
| tier: native | 2 | 0 | 0 | 2 | 0 | 0.932548 |
| tier: runtime | 5 | 2 | 0 | 3 | 0 | 1.90209 |
| tier: integrated | 16 | 13 | 0 | 3 | 0 | 1.6402 |
| tier: end-to-end | 2 | 0 | 0 | 2 | 0 | 1.06351 |
| domain: `G_unified_compiler_runtime` | 8 | 2 | 0 | 6 | 0 | 1.44361 |
| domain: `B_machine_learning_training` | 1 | 0 | 0 | 1 | 0 | 1.2983 |
| domain: `A_numerical_computing` | 16 | 13 | 0 | 3 | 0 | 1.6402 |

### Contrast `method_new_code` — timing-methodology effect on new code (Protocol 7.0 vs 6.0 timing)

| Group | Rows | FASTER | SLOWER | NSD | INVALID | Geomean S |
|---|---:|---:|---:|---:|---:|---:|
| tier: native | 2 | 0 | 2 | 0 | 0 | 0.790493 |
| tier: runtime | 5 | 0 | 3 | 2 | 0 | 0.86876 |
| tier: integrated | 16 | 10 | 2 | 4 | 0 | 1.9304 |
| tier: end-to-end | 2 | 0 | 1 | 1 | 0 | 0.783498 |
| domain: `G_unified_compiler_runtime` | 8 | 0 | 5 | 3 | 0 | 0.856126 |
| domain: `B_machine_learning_training` | 1 | 0 | 1 | 0 | 0 | 0.657764 |
| domain: `A_numerical_computing` | 16 | 10 | 2 | 4 | 0 | 1.9304 |

### Contrast `method_old_code` — timing-methodology effect on baseline code (Protocol 7.0 vs 6.0 timing)

| Group | Rows | FASTER | SLOWER | NSD | INVALID | Geomean S |
|---|---:|---:|---:|---:|---:|---:|
| tier: native | 2 | 0 | 1 | 1 | 0 | 0.951968 |
| tier: runtime | 5 | 0 | 0 | 5 | 0 | 1.29402 |
| tier: integrated | 16 | 11 | 1 | 4 | 0 | 1.93466 |
| tier: end-to-end | 2 | 0 | 0 | 2 | 0 | 0.83311 |
| domain: `G_unified_compiler_runtime` | 8 | 0 | 1 | 7 | 0 | 1.15187 |
| domain: `B_machine_learning_training` | 1 | 0 | 0 | 1 | 0 | 0.736441 |
| domain: `A_numerical_computing` | 16 | 11 | 1 | 4 | 0 | 1.93466 |

### 15.9 Decomposition identity

`total = code_new_method x method_old_code = code_old_method x method_new_code`; the residual column checks the identity within 1e-9 on every row.

| # | Benchmark | m7 ms | oldmethod ms | m6_frozen ms | m7_baseline ms | total m7/m6 | code(new method) | method(old code) | code(old method) | method(new code) | max identity residual |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | 70.7666 | 77.1463 | 71.5778 | 71.9697 | 1.01146 | 1.017 | 0.994556 | 0.92782 | 1.09015 | 2.195e-16 |
| 1 | `m5.uir.scalar.sum_loop.jit` | 1.64855 | 1.21 | 1.20625 | 1.4912 | 0.731704 | 0.904552 | 0.808912 | 0.996901 | 0.733978 | 0.000e+00 |
| 2 | `m5.uir.scalar.sum_loop.aot` | 7.7329 | 7.21685 | 6.2872 | 6.671 | 0.813046 | 0.862678 | 0.942467 | 0.871183 | 0.933266 | 1.110e-16 |
| 3 | `m5.uir.bigint.factorial50.interpreter` | 0.0291 | 0.0289 | 0.0413 | 0.02185 | 1.41924 | 0.750859 | 1.89016 | 1.42907 | 0.993127 | 0.000e+00 |
| 4 | `m5.uir.scalar.float_loop.jit` | 2.78255 | 2.36895 | 2.06655 | 1.8446 | 0.742682 | 0.662917 | 1.12032 | 0.872349 | 0.851359 | 1.110e-16 |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | 0.01105 | 0.0084 | 0.01455 | 0.00635 | 1.31674 | 0.574661 | 2.29134 | 1.73214 | 0.760181 | 1.686e-16 |
| 6 | `m5.uir.tensor.elem_chain.unfused` | 0.8609 | 0.7395 | 1.7576 | 1.60225 | 2.04158 | 1.86113 | 1.09696 | 2.37674 | 0.858985 | 2.175e-16 |
| 7 | `m5.uir.tensor.elem_chain.fused` | 0.40935 | 0.28655 | 1.307 | 1.70205 | 3.19287 | 4.15793 | 0.767898 | 4.56116 | 0.700012 | 1.391e-16 |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | 0.23215 | 0.1527 | 0.19825 | 0.2692 | 0.853974 | 1.15959 | 0.736441 | 1.2983 | 0.657764 | 1.110e-16 |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | 0.77005 | 1.0129 | 1.12205 | 0.4833 | 1.45711 | 0.627622 | 2.32164 | 1.10776 | 1.31537 | 1.524e-16 |
| 10 | `m5.aig_uir.matmul.256x256_f32` | 0.8909 | 1.6713 | 1.4286 | 0.58785 | 1.60355 | 0.659838 | 2.43021 | 0.854784 | 1.87597 | 1.385e-16 |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | 0.40035 | 0.58485 | 0.8082 | 0.6293 | 2.01873 | 1.57187 | 1.28428 | 1.38189 | 1.46085 | 0.000e+00 |
| 12 | `m5.aig_uir.softmax.64x512_f32` | 0.3765 | 0.55035 | 0.8576 | 0.458 | 2.27782 | 1.21647 | 1.87249 | 1.55828 | 1.46175 | 1.950e-16 |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | 0.047 | 0.1683 | 0.24235 | 0.1451 | 5.15638 | 3.08723 | 1.67023 | 1.43999 | 3.58085 | 0.000e+00 |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | 0.0444 | 0.1498 | 0.2451 | 0.13255 | 5.52027 | 2.98536 | 1.84911 | 1.63618 | 3.37387 | 0.000e+00 |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | 0.0323 | 0.1399 | 0.2059 | 0.0782 | 6.37461 | 2.42105 | 2.63299 | 1.47177 | 4.33127 | 1.393e-16 |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | 0.0329 | 0.1484 | 0.2068 | 0.07825 | 6.28571 | 2.37842 | 2.64281 | 1.39353 | 4.51064 | 0.000e+00 |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | 2.68145 | 2.15965 | 2.38725 | 2.4909 | 0.890283 | 0.928938 | 0.958389 | 1.10539 | 0.805404 | 0.000e+00 |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | 2.1569 | 1.96635 | 2.5445 | 2.0877 | 1.1797 | 0.967917 | 1.2188 | 1.29402 | 0.911656 | 0.000e+00 |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 0.01915 | 0.1157 | 0.16805 | 0.0173 | 8.77546 | 0.903394 | 9.71387 | 1.45246 | 6.04178 | 2.024e-16 |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 0.02695 | 0.1249 | 0.1862 | 0.02065 | 6.90909 | 0.766234 | 9.01695 | 1.49079 | 4.63451 | 0.000e+00 |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | 0.17215 | 0.186 | 0.32675 | 0.27395 | 1.89805 | 1.59135 | 1.19274 | 1.75672 | 1.08045 | 1.170e-16 |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | 0.18085 | 0.1914 | 0.374 | 0.317 | 2.06801 | 1.75283 | 1.17981 | 1.95402 | 1.05834 | 0.000e+00 |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | 0.2965 | 0.33975 | 2.92745 | 2.80305 | 9.87336 | 9.45379 | 1.04438 | 8.61648 | 1.14587 | 1.799e-16 |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | 0.2946 | 0.32695 | 0.9939 | 1.13135 | 3.37373 | 3.84029 | 0.878508 | 3.03991 | 1.10981 | 0.000e+00 |

### 15.10 Campaign blocks, steps and host snapshots

Block-level timestamps, elapsed times, side order, step costs and top CPU processes before each block (from `campaign_run.json`):

| Block | Start (UTC) | End (UTC) | Block elapsed s | Order | Step costs (s) | Host top processes before block (name#pid cpu_s, ws MiB) |
|---:|---|---|---:|---|---|---|
| 1 | 2026-12-29T21:02:02.853710+00:00 | 2026-12-29T21:04:00.372498+00:00 | 117.519 | m7 -> oldmethod -> m6_frozen -> m7_baseline -> python_m5 | m7=5.152, oldmethod=13.219, m6_frozen=9.125, m7_baseline=36.046, python_m5=51.945 | Unity#4784 cpu=4356.0s ws=1899.9MiB; Wazi Code#6748 cpu=1101.5s ws=209.1MiB; Blender 3.6 LTS Installer#9732 cpu=931.2s ws=68.8MiB; chrome#7796 cpu=822.9s ws=183.1MiB; chrome#6188 cpu=537.9s ws=314.4MiB; chrome#3384 cpu=183.4s ws=385.0MiB; chrome#492 cpu=156.1s ws=84.8MiB; chrome#2140 cpu=134.6s ws=72.0MiB; chrome#3432 cpu=122.8s ws=112.6MiB; opencode-cli#5364 cpu=95.2s ws=350.9MiB |
| 2 | 2026-12-29T21:04:01.373461+00:00 | 2026-12-29T21:04:28.620351+00:00 | 27.247 | python_m5 -> m7_baseline -> m6_frozen -> oldmethod -> m7 | python_m5=6.386, m7_baseline=4.581, m6_frozen=4.998, oldmethod=4.934, m7=3.870 | Unity#4784 cpu=4357.7s ws=1896.1MiB; Wazi Code#6748 cpu=1101.6s ws=207.0MiB; Blender 3.6 LTS Installer#9732 cpu=942.4s ws=65.2MiB; chrome#7796 cpu=822.9s ws=152.2MiB; chrome#6188 cpu=539.3s ws=290.8MiB; chrome#3384 cpu=183.7s ws=385.1MiB; chrome#492 cpu=156.2s ws=78.8MiB; chrome#2140 cpu=134.8s ws=71.1MiB; chrome#3432 cpu=122.8s ws=88.7MiB; opencode-cli#5364 cpu=98.9s ws=373.7MiB |
| 3 | 2026-12-29T21:04:29.620828+00:00 | 2026-12-29T21:04:49.901887+00:00 | 20.281 | m7 -> m7_baseline -> m6_frozen -> oldmethod -> python_m5 | m7=3.472, m7_baseline=4.020, m6_frozen=3.488, oldmethod=3.474, python_m5=4.068 | Unity#4784 cpu=4357.9s ws=1896.1MiB; Wazi Code#6748 cpu=1101.8s ws=207.5MiB; Blender 3.6 LTS Installer#9732 cpu=945.7s ws=65.2MiB; chrome#7796 cpu=822.9s ws=153.2MiB; chrome#6188 cpu=540.3s ws=293.6MiB; chrome#3384 cpu=184.0s ws=380.5MiB; chrome#492 cpu=156.5s ws=89.4MiB; chrome#2140 cpu=134.9s ws=71.2MiB; chrome#3432 cpu=122.8s ws=90.3MiB; opencode-cli#5364 cpu=102.1s ws=381.2MiB |
| 4 | 2026-12-29T21:04:50.901977+00:00 | 2026-12-29T21:05:06.727358+00:00 | 15.825 | python_m5 -> oldmethod -> m6_frozen -> m7_baseline -> m7 | python_m5=2.233, oldmethod=2.270, m6_frozen=2.545, m7_baseline=2.655, m7=4.544 | Unity#4784 cpu=4358.0s ws=1896.2MiB; Wazi Code#6748 cpu=1101.9s ws=207.7MiB; Blender 3.6 LTS Installer#9732 cpu=947.9s ws=65.2MiB; chrome#7796 cpu=822.9s ws=153.2MiB; chrome#6188 cpu=540.4s ws=293.5MiB; chrome#3384 cpu=184.1s ws=375.6MiB; chrome#492 cpu=156.5s ws=84.7MiB; chrome#2140 cpu=134.9s ws=71.2MiB; chrome#3432 cpu=122.8s ws=90.4MiB; opencode-cli#5364 cpu=104.2s ws=346.0MiB |

Per-step exit codes, elapsed times, output presence and raw JSON SHA-256 (20/20 steps exited 0 and wrote their file):

| Block | Step | Side | Exit | Elapsed s | Written | Raw file | SHA-256 of raw JSON |
|---:|---:|---|---:|---:|---|---|---|
| 1 | 1 | `m7` | 0 | 5.152 | True | `block1_m7.json` | `e55c051f58433c826838aac5352b4ada3200ae7c6a26991ae3778576da851b8d` |
| 1 | 2 | `oldmethod` | 0 | 13.219 | True | `block1_oldmethod.json` | `1c1dda35d6102a24890a97f3ccc8b9a70b94bedc4b10fb16c5a4dba6e96327a8` |
| 1 | 3 | `m6_frozen` | 0 | 9.125 | True | `block1_m6_frozen.json` | `a1becd05225298e9791f68b5e6a3d6ffd2fb5076ce04dd43cea2df51fe806e94` |
| 1 | 4 | `m7_baseline` | 0 | 36.046 | True | `block1_m7_baseline.json` | `4fa4a81d30fa356dab81c9996e35d98327c386b6fb33535b85980d7640c1c743` |
| 1 | 5 | `python_m5` | 0 | 51.945 | True | `block1_python_m5.json` | `18ae677d63e00367cf77afcb40631787c8c545c0391cc1bc8ca203fe7940fbec` |
| 2 | 1 | `python_m5` | 0 | 6.386 | True | `block2_python_m5.json` | `2a91911a9e06c975e2f91c3e724286dc70c11877c60e284052abf7d057012fb4` |
| 2 | 2 | `m7_baseline` | 0 | 4.581 | True | `block2_m7_baseline.json` | `762d9f8dcc0edc97364c2b1ef705a60b01d3948ddb25a7124fe32247ea65a8c0` |
| 2 | 3 | `m6_frozen` | 0 | 4.998 | True | `block2_m6_frozen.json` | `78f32568b241a1772268687f27eadc408713efb21d5ce9caebb132381f0c290c` |
| 2 | 4 | `oldmethod` | 0 | 4.934 | True | `block2_oldmethod.json` | `73bcb2995c08cc06cd839bc07b9a1d83328bc14f82dd0904ac9755ef6f3801f9` |
| 2 | 5 | `m7` | 0 | 3.870 | True | `block2_m7.json` | `ab5599ac0af53f7c8d0587112b89cdc332ed39bf1772074c550d0f1b24dc6db6` |
| 3 | 1 | `m7` | 0 | 3.472 | True | `block3_m7.json` | `70935cfed1c853e4e7278c647ce93e33c3cb99add60d2e52b3be1d867e3e7c09` |
| 3 | 2 | `m7_baseline` | 0 | 4.020 | True | `block3_m7_baseline.json` | `c77337da24521d1c302bb1ff7a982510df2cf6f7f9cc10ed9017b836f6d71de8` |
| 3 | 3 | `m6_frozen` | 0 | 3.488 | True | `block3_m6_frozen.json` | `f1e58732ea2b9d7a47a8058d887b7df83b3fabe50f592cb984aa17f2ac304671` |
| 3 | 4 | `oldmethod` | 0 | 3.474 | True | `block3_oldmethod.json` | `531cbfd8263b3089a54cf826709f5e638bee4a9a112f86b8d81f6bf9f8942d78` |
| 3 | 5 | `python_m5` | 0 | 4.068 | True | `block3_python_m5.json` | `d10e00404bd577deccca368541e02f5b5dac6e69d089e81c1683a46dd1e93715` |
| 4 | 1 | `python_m5` | 0 | 2.233 | True | `block4_python_m5.json` | `bbf9a2bcdc0140848ae541be3e158b20348051ebb7905a0320a82529aff1658b` |
| 4 | 2 | `oldmethod` | 0 | 2.270 | True | `block4_oldmethod.json` | `021d7ca13fe3cde11db2c9f38695962afd0c6840c9f286321163785a6a7b0bf3` |
| 4 | 3 | `m6_frozen` | 0 | 2.545 | True | `block4_m6_frozen.json` | `cdc4e3e1126750ce0c65e3e6d25aedc4e522caa8de93edf8ddef44acbcd5b1c1` |
| 4 | 4 | `m7_baseline` | 0 | 2.655 | True | `block4_m7_baseline.json` | `b962a77ab2833851da247a01932c366b067af0c7c1b5d01730f92f30879d873f` |
| 4 | 5 | `m7` | 0 | 4.544 | True | `block4_m7.json` | `78b9099d28aedf5ef854b6cc92c3e710c3c94d7c71cdc7ace5976f8e390c4c2f` |

### 15.11 Frozen historical file hashes

All 46 pinned historical files (Protocols 2.5, 3.0, 4.0, 5.0, 6.0 artifacts, harness sources, raw data, reports, manifests, scorecards and the frozen `release/nyxo.exe`) matched their recorded SHA-256; the comparator re-verified them and the five historical protocol files were separately confirmed unchanged.

| Frozen historical file | SHA-256 |
|---|---|
| `benchmarks/ai/AI_BENCHMARK_PROTOCOL_6.md` | `e60ef49f87da563a42d58daa3ee836a304a450a80845ad55c8dfd82ad1bc7c58` |
| `benchmarks/ai/MISSION_6_SCORECARD.md` | `f8aeeed08f019498f47b1da394b9abe8c7511dc637f408b43918e0bd98bbd0ae` |
| `benchmarks/ai/benchmark_protocol.json` | `ebcefe0ab359b0ecd471f6711e53ddcd2baafbefeb18f8a7aaf7e0488df88b7e` |
| `benchmarks/ai/benchmark_protocol_m3.json` | `572005a9f816c3d51a58b6fc037dc71bafaa146035d34a703f92fccc454bd68c` |
| `benchmarks/ai/benchmark_protocol_m4.json` | `559eec70775c6b7669e768dd0a38c58d06c0329142376c5c08d3f503facf7f40` |
| `benchmarks/ai/benchmark_protocol_m5.json` | `9b7fa42722656cf57326f130d8134bdc2d820a79897d96bcb68f6036427db18e` |
| `benchmarks/ai/benchmark_protocol_m6.json` | `30e56e5fe1ac0f47d417ba0f5f6f7a3a80e8247dc27f7e1ddc2422c8e160ea79` |
| `benchmarks/ai/compare_results.py` | `50299fadb8d92455e736c1a48d0f2ff456c801e4fe5139e0a102661c9834976d` |
| `benchmarks/ai/compare_results_m6.py` | `94ea19d59c5183a65bd8fc3ed93429ed72a63f2663723be7f7f4182e149e93d2` |
| `benchmarks/ai/harness/Cargo.toml` | `d96f4bb9664077ccae70c966ef1e46aa712dc31f8b74575c48b1680363ed74c6` |
| `benchmarks/ai/harness/src/agents.rs` | `54d29a75f81771dc2db9c848d2aea73b379bdb7df1743ff1042bb9600735e1ac` |
| `benchmarks/ai/harness/src/common.rs` | `f05c5da70ea6dafe708a560e4bde1b9c3fd2fedbf7a65addfdb9a2cd08eb52ca` |
| `benchmarks/ai/harness/src/data.rs` | `d2ece0fcca1c80ad49a2575ecce246b5f4b1d034cbf50ada32b4e53ff7a7376c` |
| `benchmarks/ai/harness/src/export.rs` | `a34de0d468618aeac6992acab5f2adf2c5823f4f65c24751f99b8ef9889d8cb8` |
| `benchmarks/ai/harness/src/gpu.rs` | `0b18c7a396aae02906f58177dfbe30de3ae82ab11cbf6e50858369881f6dd9ce` |
| `benchmarks/ai/harness/src/m4.rs` | `c54e722344535338c8237e32dcb74d60b96d15fe9f8dccd257b4e8b4ea406635` |
| `benchmarks/ai/harness/src/m5.rs` | `f54a6d025e3f17f0c7ad69f8273145fe9ea034d9371e671bf7bb6354eb0e6d52` |
| `benchmarks/ai/harness/src/main.rs` | `6ffce79fe1bbc66ec2719132e8316a4297eb061e6f3d042388a2d922a0e7b5e0` |
| `benchmarks/ai/harness/src/media.rs` | `1506239b98c41fc9bc4e1f2cdae90ad3ee335e8ea8b4d8424c033daa8e104f46` |
| `benchmarks/ai/harness/src/models.rs` | `130ccd17b2d4e18c8b9f40666dc7dc1b6b80635b01a63e9096b65b30058caf87` |
| `benchmarks/ai/harness/src/numeric.rs` | `4094c4e2df97d2dbb8d96fcf2524c8b11e966341e49af7fb35bc052516499ec9` |
| `benchmarks/ai/harness/src/train.rs` | `4dcb3da1b07323029ae3d5b429710f276a1155ac40814e6dbbccc6460f222ecf` |
| `benchmarks/ai/mission6_manifest.json` | `bacd52f15d3661933b8423ce67983bd44a7cda0a37b2a504a15dcd7ccae60dca` |
| `benchmarks/ai/python_baseline.py` | `36f8dba4a357c19688d21b3aca27f8c2273024cd5390c6a65510b0a73326883b` |
| `benchmarks/ai/python_baseline_m5.py` | `e2165eab6666dbce92dfd5019ed3c02bf426decac571a5209d5b53e69c84c644` |
| `benchmarks/ai/results/comparison_m6.json` | `eab47fdd0aa8a70419f6438017b592b7d202b21dc56b2b0d45476e393e675575` |
| `benchmarks/ai/results/comparison_m6.md` | `b8d105c9822630f9c39dfd936306a7dde6f485297b917cc7c8aaea82efd2e87f` |
| `benchmarks/ai/results/methodology_audit_m6.json` | `f6c262436b09bcd9739f435dd35d5b3579456a3e9c2407474db5ed19e0372360` |
| `benchmarks/ai/results/raw_m6/block1_nyxo.json` | `5b40c83023ed769d2103122d8a8d7efa91659ba2c90319cf8591cf6be9165042` |
| `benchmarks/ai/results/raw_m6/block1_python_m5.json` | `187d66f2e859862d14a2fb37b198fc0ad8eea9ecaac21b9e6adf24412e6328a1` |
| `benchmarks/ai/results/raw_m6/block2_nyxo.json` | `4f05defe01f1de8d3875ba4ea7ba9c492c6945a6c26a14e201ab388d3dfce2b1` |
| `benchmarks/ai/results/raw_m6/block2_python_m5.json` | `cec593e09922d0ac6e251ebab1a9a7754d3b46cbcc9494b41026cdf9af0e0006` |
| `benchmarks/ai/results/raw_m6/block3_nyxo.json` | `07eaa9bb8e33756cffd8ea4c84837ffb6c34646e311eb03a7d4d61e92eb5ac56` |
| `benchmarks/ai/results/raw_m6/block3_python_m5.json` | `83fcbda5e0830c74af58e024492f3b299842580fdea87e66aba677f458da47b6` |
| `benchmarks/ai/results/raw_m6/block4_nyxo.json` | `afe67d45d620b29e401f655ee9202cc0ae9a4c33bfeccdd64485ec7fcdacfc02` |
| `benchmarks/ai/results/raw_m6/block4_python_m5.json` | `677fd5833580a2c4c2c0cb9abfa1254bd8e91003721fee8640fc1685b4e35f0f` |
| `benchmarks/ai/results/raw_m6/campaign_run.json` | `04b3a1ad339a733f60001dbeedab22251290bb47ce13a1c0160dd194faf1531b` |
| `benchmarks/ai/results/raw_m6/logs/block1_nyxo.log` | `57ccb42b3923de17c120d9dc99f44a23c49fe9d4c960eaed52ac05f2cb670444` |
| `benchmarks/ai/results/raw_m6/logs/block1_python_m5.log` | `48a6e795c90cad6e8c23742be8f705a8520300b9402e8773d9e6dc71ebbe8c8d` |
| `benchmarks/ai/results/raw_m6/logs/block2_nyxo.log` | `74b6a77a22a6d2a6639189e46481a7a3930ed305bbee2031411d54cc981d4f1c` |
| `benchmarks/ai/results/raw_m6/logs/block2_python_m5.log` | `a2f9215f3c9d4572ba061ca04ca093399573ae33ddae1201539d3d1db228c342` |
| `benchmarks/ai/results/raw_m6/logs/block3_nyxo.log` | `7481df41938750279006e99838e14d8608f203b7f1522c81a76ab3b93eabb95d` |
| `benchmarks/ai/results/raw_m6/logs/block3_python_m5.log` | `c7a3045659dc8e8fddfe48855710c16fa957999e5e6676cafcdb1d410af3781e` |
| `benchmarks/ai/results/raw_m6/logs/block4_nyxo.log` | `a3e5a67ec9b4e2857bd5a0d6bd6d02826295b91c0fe0a1271379bdc8ca90e9ba` |
| `benchmarks/ai/results/raw_m6/logs/block4_python_m5.log` | `309fad224308e3fa7d81d66223347eba94792ef69c37a8a2232b97f8e7ccbef8` |
| `benchmarks/ai/run_campaign_m6.py` | `6ab48f7454300a5c09339e8a28aa4cff457addbfce564e7b905d0840a3b2a79e` |

### 15.12 Release binaries and Protocol 7.0 artifacts (Table 15.12)

Five-side harness binaries:

| Binary (side) | Path | Bytes | SHA-256 |
|---|---|---:|---|
| `m7` | `E:\nyxo-target\x86_64-pc-windows-gnu\release\nyx_ai_bench_m7.exe` | 4537577 | `d0ad90e0f0914f871abdde6cfe1a22dd585052321e108894058ff1852c956a14` |
| `oldmethod` | `E:\nyxo-target\x86_64-pc-windows-gnu\release\nyx_ai_bench.exe` | 4518746 | `93149f896963136a12304e76634dfc6b4e6af8be4b1535ebba1cfa58f0c30cd6` |
| `m6_frozen` | `E:\nyxo-target\scratch_eternity\frozen_m6\nyx_ai_bench_m6.exe` | 4491787 | `8ad67a85fcda921ca1f0ba59c4340b7e4e152c4260f9bc8b2986570c184636a5` |
| `m7_baseline` | `E:\nyxo-control\target\x86_64-pc-windows-gnu\release\nyx_ai_bench_m7.exe` | 4511070 | `9ada7f102e4e513c5ebe819f0249b639b5613efa3e3c44624260a6f82586cb2b` |

Frozen Protocol 7.0 artifacts, runner record, protocol document/report and the current release CLI binary:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `benchmarks/ai/benchmark_protocol_m7.json` | 151537 | `9c172ea3add5b5ebdf1830e8fac5c1e93fbbb0e7e69588ea54fba11711c6e1ac` |
| `benchmarks/ai/results/comparison_m7.json` | 968279 | `dea323faa9cd68834a9aaa4bba59211f964f799c79c09d6cac7544063b2aaa95` |
| `benchmarks/ai/results/comparison_m7.md` | 32653 | `2a32e3161b31557fd93d30a3238a969da6a441ad4dd72c0b0d17ac9d67070c95` |
| `benchmarks/ai/mission7_manifest.json` | 2094154 | `c07ae751217e365ffa79f643517473191d78c44526c948006ce01f826f5b7618` |
| `benchmarks/ai/MISSION_7_SCORECARD.md` | 32139 | `72973d37606ab09057e4ca31a9c69ad9e1e2f4a9ce533b8f3228a8fbb2d4758d` |
| `benchmarks/ai/results/methodology_audit_m7.json` | 28807 | `7cc6a1e9c763ae8be4e969fa5a163de8537e2e7bddffda4cb48ff0a9ab4287ad` |
| `benchmarks/ai/results/raw_m7/campaign_run.json` | 30873 | `5ebb1ae521e6b7b960351a6158e6f079b308fa78c444119a9b842169279ad506` |
| `benchmarks/ai/AI_BENCHMARK_PROTOCOL_7.md` | 28260 | `ef3e8e339234f5ee472bcbb00f0f3d19ea991f9d93dcaa88b7f148a822a05da6` |
| `E:/nyxo-target/x86_64-pc-windows-gnu/release/nyxo.exe` | 20414501 | `be4cbcb5bccf1bd46b80add887bbdbdc645d7d66fa2e938b111e0a8f58f0a289` |

### 15.13 Campaign source hashes

The 15 campaign source hashes required by the protocol/runner are listed below: the Protocol 7.0 protocol, runner, comparator, frozen reference, frozen Protocol 6.0 protocol/comparator/runner, four `harness_m7` sources and four frozen Protocol 6.0 harness sources. The comparator separately checks that 16 reference/source files are present (which includes `python_baseline.py` and `compare_results.py` and excludes `harness/Cargo.toml` relative to this 15-file list). `AI_BENCHMARK_PROTOCOL_7.md` is not part of the campaign's compared source set and is hash-pinned separately in Table 15.12.

| Source file | SHA-256 |
|---|---|
| `benchmarks/ai/benchmark_protocol_m7.json` | `9c172ea3add5b5ebdf1830e8fac5c1e93fbbb0e7e69588ea54fba11711c6e1ac` |
| `benchmarks/ai/run_campaign_m7.py` | `277b5c4a2b6afeb497ed5992ff6b877ce970d7951b80619eeb02882b86ebf714` |
| `benchmarks/ai/compare_results_m7.py` | `371d023fc13332bfec583478fc83be7f1f076b84f153fa1bf9f6c9dadb60ed6c` |
| `benchmarks/ai/python_baseline_m5.py` | `e2165eab6666dbce92dfd5019ed3c02bf426decac571a5209d5b53e69c84c644` |
| `benchmarks/ai/benchmark_protocol_m6.json` | `30e56e5fe1ac0f47d417ba0f5f6f7a3a80e8247dc27f7e1ddc2422c8e160ea79` |
| `benchmarks/ai/compare_results_m6.py` | `94ea19d59c5183a65bd8fc3ed93429ed72a63f2663723be7f7f4182e149e93d2` |
| `benchmarks/ai/run_campaign_m6.py` | `6ab48f7454300a5c09339e8a28aa4cff457addbfce564e7b905d0840a3b2a79e` |
| `benchmarks/ai/harness_m7/Cargo.toml` | `ab8da7e820a04d6c36b32458391b03ddcd41cee1d43f00a7debed2c7e79b0e4d` |
| `benchmarks/ai/harness_m7/src/main.rs` | `577fcbf36b46f889696d147d8d6f4147d73c4db64698b69d1870a162c13f87ed` |
| `benchmarks/ai/harness_m7/src/m5.rs` | `1bab98d6f0f5591e5ed4f3650b4001d14c281819655f1a776e88e54ffb321ed4` |
| `benchmarks/ai/harness_m7/src/common.rs` | `f05c5da70ea6dafe708a560e4bde1b9c3fd2fedbf7a65addfdb9a2cd08eb52ca` |
| `benchmarks/ai/harness/Cargo.toml` | `d96f4bb9664077ccae70c966ef1e46aa712dc31f8b74575c48b1680363ed74c6` |
| `benchmarks/ai/harness/src/main.rs` | `6ffce79fe1bbc66ec2719132e8316a4297eb061e6f3d042388a2d922a0e7b5e0` |
| `benchmarks/ai/harness/src/m5.rs` | `f54a6d025e3f17f0c7ad69f8273145fe9ea034d9371e671bf7bb6354eb0e6d52` |
| `benchmarks/ai/harness/src/common.rs` | `f05c5da70ea6dafe708a560e4bde1b9c3fd2fedbf7a65addfdb9a2cd08eb52ca` |

### 15.14 Raw Protocol 7.0 campaign file hashes

All 20 raw block JSON files, their 20 per-step logs under `raw_m7/logs/`, and `campaign_run.json` are listed in the frozen manifest and re-hashed by the comparator.

| File | Bytes | SHA-256 |
|---|---:|---|
| `benchmarks/ai/results/raw_m7/block1_m6_frozen.json` | 36596 | `a1becd05225298e9791f68b5e6a3d6ffd2fb5076ce04dd43cea2df51fe806e94` |
| `benchmarks/ai/results/raw_m7/block1_m7.json` | 38581 | `e55c051f58433c826838aac5352b4ada3200ae7c6a26991ae3778576da851b8d` |
| `benchmarks/ai/results/raw_m7/block1_m7_baseline.json` | 38768 | `4fa4a81d30fa356dab81c9996e35d98327c386b6fb33535b85980d7640c1c743` |
| `benchmarks/ai/results/raw_m7/block1_oldmethod.json` | 36553 | `1c1dda35d6102a24890a97f3ccc8b9a70b94bedc4b10fb16c5a4dba6e96327a8` |
| `benchmarks/ai/results/raw_m7/block1_python_m5.json` | 43793 | `18ae677d63e00367cf77afcb40631787c8c545c0391cc1bc8ca203fe7940fbec` |
| `benchmarks/ai/results/raw_m7/block2_m6_frozen.json` | 36526 | `78f32568b241a1772268687f27eadc408713efb21d5ce9caebb132381f0c290c` |
| `benchmarks/ai/results/raw_m7/block2_m7.json` | 38538 | `ab5599ac0af53f7c8d0587112b89cdc332ed39bf1772074c550d0f1b24dc6db6` |
| `benchmarks/ai/results/raw_m7/block2_m7_baseline.json` | 38552 | `762d9f8dcc0edc97364c2b1ef705a60b01d3948ddb25a7124fe32247ea65a8c0` |
| `benchmarks/ai/results/raw_m7/block2_oldmethod.json` | 36482 | `73bcb2995c08cc06cd839bc07b9a1d83328bc14f82dd0904ac9755ef6f3801f9` |
| `benchmarks/ai/results/raw_m7/block2_python_m5.json` | 43698 | `2a91911a9e06c975e2f91c3e724286dc70c11877c60e284052abf7d057012fb4` |
| `benchmarks/ai/results/raw_m7/block3_m6_frozen.json` | 36484 | `f1e58732ea2b9d7a47a8058d887b7df83b3fabe50f592cb984aa17f2ac304671` |
| `benchmarks/ai/results/raw_m7/block3_m7.json` | 38530 | `70935cfed1c853e4e7278c647ce93e33c3cb99add60d2e52b3be1d867e3e7c09` |
| `benchmarks/ai/results/raw_m7/block3_m7_baseline.json` | 38571 | `c77337da24521d1c302bb1ff7a982510df2cf6f7f9cc10ed9017b836f6d71de8` |
| `benchmarks/ai/results/raw_m7/block3_oldmethod.json` | 36464 | `531cbfd8263b3089a54cf826709f5e638bee4a9a112f86b8d81f6bf9f8942d78` |
| `benchmarks/ai/results/raw_m7/block3_python_m5.json` | 43679 | `d10e00404bd577deccca368541e02f5b5dac6e69d089e81c1683a46dd1e93715` |
| `benchmarks/ai/results/raw_m7/block4_m6_frozen.json` | 36467 | `cdc4e3e1126750ce0c65e3e6d25aedc4e522caa8de93edf8ddef44acbcd5b1c1` |
| `benchmarks/ai/results/raw_m7/block4_m7.json` | 38594 | `78b9099d28aedf5ef854b6cc92c3e710c3c94d7c71cdc7ace5976f8e390c4c2f` |
| `benchmarks/ai/results/raw_m7/block4_m7_baseline.json` | 38572 | `b962a77ab2833851da247a01932c366b067af0c7c1b5d01730f92f30879d873f` |
| `benchmarks/ai/results/raw_m7/block4_oldmethod.json` | 36492 | `021d7ca13fe3cde11db2c9f38695962afd0c6840c9f286321163785a6a7b0bf3` |
| `benchmarks/ai/results/raw_m7/block4_python_m5.json` | 43653 | `bbf9a2bcdc0140848ae541be3e158b20348051ebb7905a0320a82529aff1658b` |
| `benchmarks/ai/results/raw_m7/campaign_run.json` | 30873 | `5ebb1ae521e6b7b960351a6158e6f079b308fa78c444119a9b842169279ad506` |
| `benchmarks/ai/results/raw_m7/logs/block1_m6_frozen.log` | 3363 | `94608c013d39498b9486d00f84880e9f550be689be8c8ee1a9104609e9439b9a` |
| `benchmarks/ai/results/raw_m7/logs/block1_m7.log` | 3399 | `df17eb6dc6308eab092252611f38490a3e73b23af9642527704e1f0d57c3c4f1` |
| `benchmarks/ai/results/raw_m7/logs/block1_m7_baseline.log` | 3408 | `a1bf8cab01de33280356ceef976ea667c4796aa9adedd738c39b9884e23e6390` |
| `benchmarks/ai/results/raw_m7/logs/block1_oldmethod.log` | 3363 | `c767ee315d54b736369ee15849d804aa01b4ee1eef09a12ac6fdaf3347e2a1c9` |
| `benchmarks/ai/results/raw_m7/logs/block1_python_m5.log` | 2324 | `e64a2c227ba417637be31a84c0e81e80d93bb9509782db0c71c27d5e83993690` |
| `benchmarks/ai/results/raw_m7/logs/block2_m6_frozen.log` | 3363 | `9ae9ba1fcebbead4a0ca159b861754f9fa0f1b70dc40df6da026d339e229a848` |
| `benchmarks/ai/results/raw_m7/logs/block2_m7.log` | 3399 | `ed7843f217972847836242cb392d0f5ea1bac01984277e3bbbd8548d284b89fe` |
| `benchmarks/ai/results/raw_m7/logs/block2_m7_baseline.log` | 3408 | `4439765167bf47f588877f1a185b172baa06244694433e24025b47dee280c2a8` |
| `benchmarks/ai/results/raw_m7/logs/block2_oldmethod.log` | 3363 | `602bba1f27504dd5d6db49efaa54f8b8c0cfcff19a23452842ef0c0c3d0582e6` |
| `benchmarks/ai/results/raw_m7/logs/block2_python_m5.log` | 2324 | `96dab8854112785330a30bf174d62f26bdead8525233d0d7675ec5a7c2f00fbb` |
| `benchmarks/ai/results/raw_m7/logs/block3_m6_frozen.log` | 3363 | `1a7dcc16ebbfc5bb30a1a756d8fa1d9871b1ab5b4685b6e52045e5351e8d5a26` |
| `benchmarks/ai/results/raw_m7/logs/block3_m7.log` | 3399 | `186429a77f631e0cb2a118dc5847c4426c3f5d557930c4b312e62b9f541921c5` |
| `benchmarks/ai/results/raw_m7/logs/block3_m7_baseline.log` | 3408 | `33c80e53fbe32b8053568f49c88fbe6df304fc384a7ffaa328b4004f561296a5` |
| `benchmarks/ai/results/raw_m7/logs/block3_oldmethod.log` | 3363 | `513f957d375a64541b3cdd57410e32d1b2051846442caef791198d5ba8bd877a` |
| `benchmarks/ai/results/raw_m7/logs/block3_python_m5.log` | 2324 | `28d8afe454c22ddc68ae325690bd2ef3bd41db2733aa5f3d80100c267cfd1637` |
| `benchmarks/ai/results/raw_m7/logs/block4_m6_frozen.log` | 3363 | `f55e7cec4bccc93e97aacaa7701e5da9fe1bc4f04e1a9b68922ce4d59da516c5` |
| `benchmarks/ai/results/raw_m7/logs/block4_m7.log` | 3399 | `2a3d597abc7b265e80931912b68400b33d18daeb94e4f42ccd674c511edac5fd` |
| `benchmarks/ai/results/raw_m7/logs/block4_m7_baseline.log` | 3408 | `a6819276bd82c99c52aa33ee4be31de23faffc53c21e6af76c33850f33311714` |
| `benchmarks/ai/results/raw_m7/logs/block4_oldmethod.log` | 3363 | `ca03f270a155c783d43bac0533f13a1d6f170fb6d073158c35a4946533e63b9c` |
| `benchmarks/ai/results/raw_m7/logs/block4_python_m5.log` | 2324 | `329359d3d97ff48b87a7136da7549af53f7e8a7dffe9aa1642b216c4bcf857d4` |

### 15.15 Global integrity checks

All 11 global checks passed (`campaign_run.json`, raw files, schema/row sets, environment consistency, manifest/step order/hashes, reference presence, internal pair fingerprints, strict classification and decomposition identities):

- PASS — `frozen_history_hashes`: all 46 frozen Protocol 6.0 / historical files match recorded SHA-256
- PASS — `historical_protocols_immutable`: protocol_2_5 unchanged=True; protocol_3_0 unchanged=True; protocol_4_0 unchanged=True; protocol_5_0 unchanged=True; protocol_6_0 unchanged=True
- PASS — `raw_files_parse`: 20/20 raw block files parsed and declared expected suite/protocol
- PASS — `schema_and_row_sets`: 4 NYXO sides x 4 blocks x 25 rows and 4 blocks x 24 Python m5 rows; row order equals protocol order
- PASS — `environment_consistency`: all 4 blocks per side report identical hardware/software/thread environment; m7/m7_baseline declare harness_m7 protocol 7.0; oldmethod/m6_frozen declare frozen Protocol 6.0 harness; all NYXO sides release, 8 tensor threads; Python 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34 threads 8
- PASS — `campaign_run_manifest`: campaign_run.json ok=true, 20/20 steps exit 0, written, SHA-256 match raw block files, step order matches ABBA design, source hashes match current sources and protocol/scripts, 4 distinct side binaries present and hash-matched
- PASS — `historical_protocol_6_0_artifacts_present`: Protocol 5.0/6.0 artifacts present and untouched (all hashes verified above): benchmarks/ai/AI_BENCHMARK_PROTOCOL_6.md, benchmarks/ai/benchmark_protocol_m6.json, benchmarks/ai/results/comparison_m6.json, benchmarks/ai/results/comparison_m6.md, benchmarks/ai/results/methodology_audit_m6.json, benchmarks/ai/mission6_manifest.json, benchmarks/ai/MISSION_6_SCORECARD.md, benchmarks/ai/results/raw_m6/campaign_run.json
- PASS — `reference_sources_present`: all 16 Protocol 7.0 source/harness/reference files present
- PASS — `nyxo_internal_pair_parity`: all 9 NYXO-internal pairs (attention_single_head.64x64_f32, elem_chain, embedding.1024x64_idx32x8_f32, fused_elementwise.64x256_f32, layernorm.64x256_f32, matmul.256x256_f32, mlp_relu.32x256x512_f32, rmsnorm.64x256_f32, softmax.64x512_f32) have bit-identical output fingerprints on all 4 NYXO sides
- PASS — `strict_classification_crosscheck`: all 25 rows x 4 NYXO sides recomputed from strict rules (WIN/LOSS require S, CI and p<0.01; ties never wins)
- PASS — `decomposition_identity`: total = code_effect x method_effect identity holds on all 25 rows within 1e-9 relative residual

### 15.16 Protocol-audit checks

All 9 protocol-audit checks passed (`audit_ok=true`; 332/332 row checks passed, 0 failed):

- #0 PASS — raw block files parse; sample counts/iters/warmup match protocol; arithmetic and statistics recomputed on all 5 sides: 75/75 related row checks passed; 20 raw files + campaign_run parsed; 25/25 rows arithmetic ok
- #1 PASS — raw samples are finite positive numbers; all numeric values finite on all sides: 50/50 related row checks passed
- #2 PASS — deterministic fields and deterministic extras constant across blocks and sides: 50/50 related row checks passed
- #3 PASS — scalar results exact/string-equal to reference; numeric fingerprints deterministic across blocks and within 2e-4*max(1,|a|,|b|)+1e-5 vs reference on all 4 NYXO sides; shared deterministic extras match; NYXO sides agree pairwise; no unexpected fingerprints: 66/66 related row checks passed
- #4 PASS — declared NYXO metadata (JIT compiled/native calls, strategy, optimizer/fusion, graph/UIR, training lowered_to_uir=false, AOT) passes required equals/min/contains/true checks on all 4 NYXO sides: 24/24 related row checks passed
- #5 PASS — training-step rows: identical parameter count, loss strictly decreases and first/last losses match within 1e-4 on all 4 NYXO sides and the reference: 3/3 related row checks passed
- #6 PASS — NYXO-only AOT row: result_value=20000100000, aot_subprocess=true, aot_entry_printed_result=true, aot_instructions>=1, extras deterministic, no fingerprint on all 4 NYXO sides: 1/1 related row checks passed
- #7 PASS — NYXO-internal pairs: elem_chain unfused/fused and all 8 AIG legacy/UIR pairs have bit-identical output fingerprints on all 4 NYXO sides: 18/18 related row checks passed
- #8 PASS — work_per_iter and rate_unit constant; R_throughput consistent with 1/R_t on all 4 NYXO sides; close comparisons have >=101 pooled reps: 45/45 related row checks passed
