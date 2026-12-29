# NYXO Autonomous Mission State

Persistent engineering state for the **NYXO — The Final Autonomous Engineering
Mission**. This file is a working log, not a final report. The final honest
report belongs in `docs/NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md` and must only
be written when work stops or the mission ends.

## Mission target

Turn NYXO into a genuinely competitive, production-quality, unified AI-first
language/compiler/runtime: source -> AST -> typed IR -> optimized UIR ->
lowering -> CPU/GPU execution, with real native CPU and GPU AI execution,
autograd/NN/training/inference, independent fair benchmarks, and an honest
account of what remains missing. The target is **not** met at the start of this
mission and has not been met yet.

## Current status (2026-12-30, reset)

### Verified baseline from Project Eternity (historical, commit `bc0b1dc`)

- Branch `main`, local HEAD = `origin/main` =
  `bc0b1dc3b9c85c1ccf662fec0e12e4c80d9374da` at mission start.
- Working tree has only the four preserved pre-existing untracked entries:
  `benchmarks/python/`, `benchmarks/rust/`, `handoff.md`, `rustup-init.sh`.
  These must never be modified, staged or deleted.
- Workspace baseline tests re-run at mission start:
  `cargo test --workspace --offline -j 1` -> exit 0, **507 passed, 0 failed,
  0 ignored** across 71 `test result:` lines
  (log `E:/nyxo-target/scratch_eternity/m7_baseline_tests.log`).
  `cargo fmt --all -- --check` exit 0.
- `nyxo ai doctor --json` (frozen release binary) reports: CPU 8 logical,
  `avx1-runtime` (`avx=true, avx2=false, fma=false`); OpenCL GPU valid
  (GeForce GT 730, driver 391.35, OpenCL 1.1 CUDA, 2 compute units, 4096 MiB);
  CUDA probe loads driver 9.1 and sees the GT 730 (cc 2.1) but
  `cuda.available=false` because no CUDA kernels are compiled; `native_aot`
  unavailable (no C compiler); `nyxo.ai` devices: CPU training, OpenCL
  inference-only, CUDA probe-only.
- Reference host: Windows x86_64 build 19045, Intel i7-3770 (4 cores / 8
  logical), AVX1 only, no usable CUDA toolkit/GPU, no C/C++ compiler on PATH,
  offline crates (`num-bigint`, `num-integer`, `num-traits`, `autocfg` only).
- Historical frozen Protocol 6.0 (Project Eternity) baseline remains in
  `benchmarks/ai/` (25 rows, 307/307 checks, 9/9 audit, `audit_ok=true`):
  strict 6 WIN / 12 LOSS / 6 TIE + 1 NYXO-ONLY; the two `mlp_relu` wins are
  contaminated by a Python/OpenBLAS reference anomaly and not cited; honest
  non-anomalous matched record 4 WIN / 12 LOSS / 6 TIE. All Protocol 2.5/3.0/
  4.0/5.0/6.0 files, raw data, manifests, scorecards, reports and released
  binaries are frozen and must not be modified. Any new campaign must use new
  versioned files (Protocol 7.0 / `*_m7`) and must not edit the Protocol 6.0
  harness sources (`harness/src/m5.rs`, `main.rs`, `common.rs`) because
  `compare_results_m6.py` re-checks current source hashes.

### Environment truth at reset (important for measurements)

- `rustc 1.101.0`, `cargo 1.101.0` (LLVM 23.1.8), Python 3.14.7 (NumPy 2.5.2 /
  OpenBLAS 0.3.34, ONNX Runtime 1.30.0, pandas 3.0.5, Pillow 12.3.0, OpenCV
  5.0.0, ffmpeg 9.0.1, RapidOCR 1.2.3 available; PyTorch/TF/JAX/PEFT/FAISS/
  hnswlib/llama.cpp absent).
- **Host is under heavy unrelated load** during the reset: `blender` (~7-8 CPU
  seconds per wall second) and `Unity` (~1.6 CPU s/s) are consuming roughly
  10 CPU-seconds per 2 wall-seconds on an 8-thread CPU. Any timing from this
  period is contended; comparisons must use paired/ABBA ordering, raw samples,
  robust statistics, and disclose the contention. No user applications were
  killed or modified.
- Release artifacts remain at `E:/nyxo-target/x86_64-pc-windows-gnu/release/`
  (`nyxo.exe`, `nyx_ai_bench.exe`). `CARGO_TARGET_DIR` defaults to
  `E:/nyxo-target` via `.cargo/config.toml`; builds are offline with `-j 1`.

### Verified architectural gaps at reset

- Unified pipeline exists for scalar code and AIG graphs, but AIG execution
  still has **two separate fused-elementwise evaluators** (`nyx_aig::exec::
  eval_fused`, legacy, and `nyx_uir::eval::eval_fused`, UIR path). Both convert
  F32 inputs to F64, compute scalar loops, allocate scratch per call and use
  no SIMD/parallelism. `elem_chain` fused (F64) and AIG `fused_elementwise`
  (F32) are losses in Protocol 6.0.
- `nyx_uir` tensor interpreter clones `Tensor` structs (shape/strides `Vec`s)
  for every operand/instruction and re-validates whole graphs on each
  `CompiledGraph::run_uir` call.
- `nyx_tensor` f32 LayerNorm/RMSNorm/embedding and elementwise
  `tanh`/`sigmoid`/`silu` use scalar loops or per-call copies; embedding
  converts indices through `to_vec_i64`; several AIG rows lose to NumPy.
- No CUDA kernels exist; CUDA is a probe boundary only. OpenCL is a separate
  F32 inference-only graph subset, not wired into UIR/autograd/training.
- Autograd/NN training (`nyx_nn`, `nyx_autograd`) remains a separate Rust
  library/eager path; `nyxo.ai` four-line workflow is interpreter/VM tier
  with `lowered_to_uir=false`; `model.compile` is runtime config, not UIR
  codegen. No GPU training exists.
- JIT/AOT cover only the scalar UIR subset (no tensors, containers, BigInt,
  general I/O). Legacy C AOT unavailable on this host.
- Legacy Interpreter `sum_loop`, BigInt interpreter, and most AIG UIR rows are
  slower than the manual NumPy/CPython reference; no third-party DL framework
  or C++/Rust baselines are installed or measured.

## Work log

### 2026-12-30 — Mission reset and truth baseline

- Re-ran workspace tests (507 passed), format check, `nyxo ai doctor --json`.
- Inspected `nyx_uir::eval::eval_fused`, `nyx_aig::exec::eval_fused`,
  `nyx_aig::uir_bridge`, `nyx_aig::plan`, `nyx_uir::interp`, `nyx_tensor::cpu`,
  `nyx_tensor::nn_ops`, and Protocol 6.0 artifacts/comparator.
- No source changes yet at time of this entry.

### 2026-12-30 — CPU kernel unification and Protocol 7.0 tooling

Implemented (uncommitted working tree at this entry; release build in progress):

- **`nyx_tensor::vecmath` (new module, `crates/nyx_tensor/src/vecmath.rs`)**:
  runtime-dispatched AVX1 (256-bit FP only; no AVX2/FMA, no 256-bit integer
  intrinsics — host is Ivy Bridge with AVX1 only) and scalar fallback kernels
  for `Neg/Abs/Sqrt/Exp/Log/Tanh/Sigmoid/Relu/Gelu/Silu`, binary
  `Add/Sub/Mul/Div/Pow/Max/Min`, scalar ops, clamp, and exact F32<->F64
  conversion. `exp` uses Cody-Waite reduction + degree-13 Taylor;
  `tanh` uses an `expm1`-based formula to avoid cancellation near zero
  (dense [-50,50] probe max 2 ULP; old vector tanh had ~31 ULP at x=-0.005).
  NaN/Inf lanes fall back to scalar libm; `max/min/clamp` implement IEEE
  maxNum/minNum with deterministic signed-zero rules matching Rust scalar
  semantics. `vecmath` unit tests: 5 passed (ULP bounds, sign/NaN cases).
- **`nyx_uir::eval::eval_fused` unified evaluator** (`eval_fused_refs`,
  `eval_fused` wrapper): contiguous F64/F32 leaves are borrowed directly
  (F32 widened per 256-element tile, no whole-tensor F64 copy), scalar
  broadcasts carry one value, broadcast compatibility is validated before
  materializing any fallback leaf, thread-local scratch is reused, and the
  tiled vector-slot evaluator executes each tape op over 64-slot/256-element
  scratch tiles through `vecmath`; direct F64/F32 outputs are written without
  extra conversions. General strided/broadcast/deep-tree cases use the
  existing f64 tape/tree fallbacks. Semantics documented in `types.rs`:
  expression evaluated in f64, rounded once to output dtype; vectorized
  `exp`/`tanh`/`sigmoid` are within a few ULP of libm (test tolerance for the
  old bit-exact fused test relaxed to 4 f64 eps with explanatory comment; all
  other tests unchanged/added).
- **`nyx_aig` unification/performance**: legacy `nyx_aig::exec::eval_fused`
  removed and `Op::FusedElementwise`/`plan` delegate to the shared UIR
  evaluator via `map_expr`; `CompiledGraph` caches input specs and execution
  stats at compile time, per-call cached UIR execution checks only cached
  specs (fresh `run_graph_via_uir*` still validates), `validate_device` no
  longer allocates `live_ids`, and `execute_tensor_inst` takes borrowed
  `&[&Tensor]` so the interpreter no longer clones Tensor structs per op.
- **`nyx_tensor` CPU row kernels** (`cpu.rs`): AVX1+scalar row kernels
  `softmax_exp_row_f32` (plus sum), `layer_norm_row_f32`, `rms_norm_row_f32`
  (AVX for group >= 32), wired into `nn_ops` softmax/layer_norm/rms_norm;
  embedding F32 path borrows native I64/I32 index storage (guarded bounds,
  fallback to `to_vec_i64`). F64 `exp/tanh/sigmoid/silu` tensor ops now use
  `vecmath` (`nn_ops::map_f64_vecmath`), making unfused elementwise chains
  bit-identical to the fused evaluator (new test covers shapes 64x256,
  7x253, 2x5 including kernel tails) and faster.
- **Tests**: added `crates/nyx_tensor/tests/simd_row_kernels.rs` (5 tests:
  softmax exp/sum, extremes, LayerNorm/RMSNorm accuracy vs f64 reference,
  zero/constant rows) and 5 new UIR fused-evaluator edge tests in
  `crates/nyx_uir/tests/uir_core.rs` (broadcast batches every op, incompatible
  broadcast rejection, non-contiguous/offset inputs, empty/NaN/Inf/deep-tree
  fallback, fused-vs-unfused bit identity). Full workspace run before the
  `nn_ops` F64 vecmath change: **521 passed, 0 failed, 0 ignored across 73
  `test result:` lines** (`m7_workspace_tests_final.log`); core crates
  (`nyx_tensor`, `nyx_uir`, `nyx_aig`, `nyx_autograd`, `nyx_nn`) re-run green
  after the change (`m7_core_tests_after_vecmath.log`); full workspace run
  will be repeated before commit. `cargo fmt --all -- --check` clean.
- **Protocol 7.0 (new versioned artifacts, frozen Protocol 6.0 untouched)**:
  - `benchmarks/ai/harness_m7/` (new workspace member; package/binary
    `nyx_ai_bench_m7`): cloned Protocol 6.0 harness with env keys
    `harness_crate`, `row_family`, `protocol_version=7.0`,
    `timing_methodology_revision`; timed closures contain only the subject
    call/launch (`time_last`), correctness/expected values/finite checks are
    run in an untimed probe before timing and the final measured output is
    validated + fingerprint-compared after timing. 25 rows unchanged.
  - `benchmarks/ai/benchmark_protocol_m7.json` (151,537 B): 25 rows copied
    from Protocol 6.0; 46 frozen-history SHA-256 pins verified intact;
    2x2+reference five-side design (`m7`, `oldmethod`, `m6_frozen`,
    `m7_baseline`, `python_m5`), pairwise contrast/decomposition definitions,
    audited protocol checks.
  - `benchmarks/ai/run_campaign_m7.py`: 4 ABBA blocks x 5 sides = 20 raw
    files under `results/raw_m7/`; records binary SHA-256/mtime, 15 source
    file hashes, block host-process snapshots, per-step logs/hashes/env.
  - `benchmarks/ai/compare_results_m7.py` (2,445 lines): assembled from
    validated parts; independently re-verifies frozen hashes, raw schema,
    environment consistency, per-row correctness/fingerprints, all-side
    deterministic fields, pair parity, throughput ratios, close-comparison
    sample counts, campaign manifest/source hashes, computes strict verdicts,
    five internal contrasts + decomposition identity, writes
    `results/comparison_m7.{json,md}`, `results/methodology_audit_m7.json`,
    `mission7_manifest.json`, `MISSION_7_SCORECARD.md`. Dry-run on synthetic
    raw fixtures (from raw_m6 with synthetic environments) passed with
    `audit_ok=True`, 25/25 rows (325 checks), 11/11 globals, 9/9 protocol audit
    checks, 0 failed; synthetic artifacts removed before real campaign.
  - `m7_baseline` control built from pristine `bc0b1dc` archive
    (`E:/nyxo-control/baseline`) + `harness_m7`:
    `E:/nyxo-control/target/x86_64-pc-windows-gnu/release/nyx_ai_bench_m7.exe`
    (4,511,070 B) built successfully.
- Release rebuild of `nyxo.exe`, `nyx_ai_bench_m7.exe` (m7) and
  `nyx_ai_bench.exe` (oldmethod, new code + frozen harness source) started;
  campaign, comparator run, commit/push and final report pending.

## Next actions (priority order)

1. Finish release build; verify artifacts/hashes; run `nyxo ai doctor --json`;
   quick smoke run of `nyx_ai_bench_m7.exe --only m5` to a temp path (not
   benchmark data); repeat full workspace tests.
2. Run `PYTHONUTF8=1 python benchmarks/ai/run_campaign_m7.py`; inspect
   `campaign_run.json` and 20 raw files.
3. Run `PYTHONUTF8=1 python benchmarks/ai/compare_results_m7.py`; inspect
   `methodology_audit_m7.json`, all checks/verdicts/contrasts/decomposition.
4. Write `benchmarks/ai/AI_BENCHMARK_PROTOCOL_7.md` (methods + frozen
   results), update this state file, commit everything logically (never stage
   preserved untracked paths), push `origin main`.
5. Write `docs/NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md` honestly at the end
   (exact commit, implemented/partial/unimplemented, tests, full Protocol 7.0
   methodology/raw/statistics/matrix + Protocol 6 context, hardware/software,
   attribution, limitations, reproduction, unmet world-leading target).

## Final execution summary (2026-12-30, Mission 7)

### Build and tests (verified)

- Release build `cargo build --release --offline -j 1 -p nyxo_cli -p nyx_ai_bench_m7 -p nyx_ai_bench`:
  exit 0, 0 errors, 80 pre-existing `nyx_runtime` warnings, 21m51s
  (`m7_release_build.log`, `m7_release_build.exit`).
- Full workspace tests after F64 vecmath parity routing:
  **522 passed, 0 failed, 0 ignored across 73 result lines**
  (`E:/nyxo-target/scratch_eternity/m7_workspace_tests_after_parity.log`).
  `cargo fmt --all -- --check` exit 0 (`m7_fmt_check.log`).
- `nyxo.exe --version` works; `nyxo ai doctor --json` -> `m7_doctor.json`
  (AVX1 only, 8 logical CPUs, OpenCL 1.1 GT 730, CUDA unavailable/not compiled).
- Protocol 7.0 harness smoke test exit 0 (`m7_smoke.json`, not benchmark
  evidence).

### Release / control binaries (sha256)

- m7 `nyxo.exe`: 20,414,501 B, `be4cbcb5bccf1bd46b80add887bbdbdc645d7d66fa2e938b111e0a8f58f0a289`.
- m7 `nyx_ai_bench_m7.exe`: 4,537,577 B, `d0ad90e0f0914f871abdde6cfe1a22dd585052321e108894058ff1852c956a14`.
- oldmethod `nyx_ai_bench.exe`: 4,518,746 B, `93149f896963136a12304e76634dfc6b4e6af8be4b1535ebba1cfa58f0c30cd6`.
- m6_frozen `nyx_ai_bench_m6.exe`: 4,491,787 B, `8ad67a85fcda921ca1f0ba59c4340b7e4e152c4260f9bc8b2986570c184636a5`.
- m7_baseline `nyx_ai_bench_m7.exe` (pristine `bc0b1dc` source): 4,511,070 B,
  `9ada7f102e4e513c5ebe819f0249b639b5613efa3e3c44624260a6f82586cb2b`.

### Protocol 7.0 campaign and audit (verified, frozen)

- Campaign `python benchmarks/ai/run_campaign_m7.py` exit 0, 2026-12-29
  `21:02:02.576297+00:00` to `21:05:06.727424+00:00`, 4 blocks x 5 sides = 20
  steps all exit 0, 20 raw JSON + 20 logs + `campaign_run.json` (`ok=true`,
  30,873 B, sha256 `5ebb1ae521e6b7b960351a6158e6f079b308fa78c444119a9b842169279ad506`).
- Comparator `python benchmarks/ai/compare_results_m7.py` exit 0 at
  `2026-12-29T21:05:14+00:00`: 25/25 rows valid (332/332 checks, 0 failed),
  11/11 global, 9/9 audit, `audit_ok=true`; 46 frozen-history hashes, 15 source
  hashes and 4 binary hashes verified; decomposition identity holds within
  1e-9 on all 25 rows.
- Artifacts (size, sha256):
  - `benchmarks/ai/benchmark_protocol_m7.json`: 151,537 B,
    `9c172ea3add5b5ebdf1830e8fac5c1e93fbbb0e7e69588ea54fba11711c6e1ac`.
  - `benchmarks/ai/results/comparison_m7.json`: 968,279 B,
    `dea323faa9cd68834a9aaa4bba59211f964f799c79c09d6cac7544063b2aaa95`.
  - `benchmarks/ai/results/comparison_m7.md`: 32,653 B,
    `2a32e3161b31557fd93d30a3238a969da6a441ad4dd72c0b0d17ac9d67070c95`.
  - `benchmarks/ai/mission7_manifest.json`: 2,094,154 B,
    `c07ae751217e365ffa79f643517473191d78c44526c948006ce01f826f5b7618`.
  - `benchmarks/ai/MISSION_7_SCORECARD.md`: 32,139 B,
    `72973d37606ab09057e4ca31a9c69ad9e1e2f4a9ce533b8f3228a8fbb2d4758d`.
  - `benchmarks/ai/results/methodology_audit_m7.json`: 28,807 B,
    `7cc6a1e9c763ae8be4e969fa5a163de8537e2e7bddffda4cb48ff0a9ab4287ad`.
- Primary `m7`: 12 WIN / 3 LOSS / 9 TIE + 1 NYXO-ONLY / 0 INVALID; geomean S
  all matched 1.572902 (context only), tiers runtime 0.695734 (n=5,
  1W/2L/2T), native 13.962046 (n=2, 2W), integrated 1.666976 (n=16, 9W/0L/7T),
  end-to-end 0.465432 (n=1, 1L); domains G 1.639034 (n=7), B 0.465432 (n=1),
  A 1.666976 (n=16). Losses: interpreter `sum_loop` 0.391948 (70.76665 vs
  27.73685 ms), BigInt factorial50 0.242268 (0.0291 vs 0.00705 ms), training
  step 0.465432 (0.23215 vs 0.10805 ms; loss 0.4343302547931671 ->
  0.3816714882850647; `lowered_to_uir=false`). AOT subprocess NYXO-ONLY
  7.7329 ms. Fused `elem_chain` 52.45% faster than unfused (0.8609 -> 0.40935
  ms, p=0, fingerprints identical). All 36 internal pair rows fingerprint
  identical.
- Other sides: `oldmethod` 11W/9L/4T+1 (geomean 1.084148); `m6_frozen`
  2W/15L/7T+1 (0.678350; historical Protocol 6.0 was 6W/12L/6T+1 -> disclosed
  run/context discrepancy); `m7_baseline` 11W/9L/4T+1 (1.092765).
- Contrasts (attribution only): total 16F/3S/6NSD (2.223529); code_new_method
  12F/4S/9NSD (1.410204); code_old_method 15F/0S/10NSD (1.559890);
  method_new_code 10F/8S/7NSD (1.425439, JIT rows slower under m7 ->
  disclosed anomaly); method_old_code 11F/2S/12NSD (1.576743).
- Host contention disclosure: every block's snapshot lists Unity (PID 4784),
  Wazi Code (PID 6748), Blender 3.6 LTS Installer (PID 9732), several Chrome
  processes and opencode-cli; no processes killed, no pinning/priority
  elevation. Block elapsed times 117.52 s / 27.25 s / 20.28 s / 15.83 s;
  reference block medians for `sum_loop.interpreter` `[721.0781, 27.51785,
  28.08035, 16.8604]` ms.

### Documentation state

- `benchmarks/ai/AI_BENCHMARK_PROTOCOL_7.md` sections 6/8 filled (no pending
  placeholders); `benchmarks/ai/README.md`, `README.md`, `PROJECT_COMPLETION.md`,
  `docs/ai/README.md`, `docs/ai/STATUS.md`, `docs/ai/BENCHMARKS.md`,
  `docs/adr/README.md` updated; `docs/adr/0029-unified-native-ai-execution-protocol-7.md`
  added. Frozen Protocol 2.5/3.0/4.0/5.0/6.0 artifacts untouched.
- Preserved pre-existing untracked paths (`benchmarks/python/`,
  `benchmarks/rust/`, `handoff.md`, `rustup-init.sh`) never staged or modified.
- Final report `docs/NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md` written after
  the evidence commit and committed separately; the target of a world-leading
  AI-first language is **not met** (CUDA/GPU training absent, PyTorch/TF/JAX
  comparisons absent, runtime tier still loses, scalar-subset JIT/AOT, training
  not lowered to UIR, website still shows Protocol 6.0, licence unresolved).
