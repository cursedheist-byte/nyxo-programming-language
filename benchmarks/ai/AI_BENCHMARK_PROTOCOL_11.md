# NYXO AI Benchmark Protocol 11.0 - Three-Way Paired Verification of Iteration 4 Thread-Pool, UIR Tensor Fast Path, F64 Chain and Native Modulo Work

Status: **executed and audited (2026-12-30)** - the campaign ran to completion
with `audit_ok=true` (25/25 rows valid, 325/325 row checks passed, 0 failed,
9/9 protocol-audit checks and 11/11 global checks passed) and the results
below are taken from `compare_results_m11.py` output. The JSON specification
remains authoritative. This report also records an important noise disclosure:
the host was not quiet during the campaign, so several 1-5 us rows and the
thread-pool rows have wide between-block variance and one row (BigInt
factorial) flipped to a strict loss driven by that noise.

Machine-readable specification: [`benchmark_protocol_m11.json`](benchmark_protocol_m11.json)
(SHA-256 `eabfbd0c1db3c51709e13c330e130e0ac0ef66c6ce27ba2c40b15e7bf68859aa`).
The JSON is authoritative if this narrative differs in wording.

Protocol 11.0 does **not** modify, re-run in place, or re-label any Protocol
2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0 or 10.0 artifact. All historical
protocol files, raw blocks, manifests, scorecards, reports, frozen harness
sources and frozen scripts stay byte-identical; 250 of their SHA-256 hashes
(203 inherited from Protocol 10.0 plus the complete Protocol 10.0 evidence)
are pinned in the Protocol 11.0 JSON and re-verified by
`compare_results_m11.py` before any result is accepted.

## 1. Purpose and scope

Protocol 11.0 re-measures the inherited 25-row `m5.*` compiler / runtime /
tensor / training matrix after the Iteration 4 changes, with a code-change
contrast against the preserved Protocol 10.0 release binary:

- **Physical-core-capped row-parallel thread team.** `nyx_tensor::cpu`
  detects physical cores (`GetLogicalProcessorInformationEx(RelationProcessorCore)`
  on Windows, `/proc/cpuinfo` physical/core pairs on Linux), introduces a
  persistent row-team path (`parallel_rows_f32`) with a 32,768-element
  threshold (row batches below it run serially on the caller), and caps the
  row team at physical cores. The pool completion protocol is now a single
  atomic counter (`remaining`): the dispatcher spins briefly then parks on a
  condvar; the last helper clears completion and notifies; the dispatcher
  resets `job`/`busy` once complete.
- **UIR tensor-entry fast path.** `Interpreter::run_entry_tensors` compiles a
  single-block straight-line tensor `TensorPlan` at function decode time:
  inputs are borrowed slots (no cloned `Value::Tensor` headers), produced
  tensors are owned and moved into the result without cloning, and the slot
  buffer is reused through a thread-local. Functions outside this shape fall
  back to the general interpreter unchanged. Both `CompiledFunction::tensor_entry`
  and the AIG-to-UIR bridge (`execute_module_via_uir_plan`) use this path.
- **F64 fused chain fast path.** `crates/nyx_uir/src/eval.rs` adds a
  `ChainProgram` for linear unary/scalar/clamp chains rooted at one
  Input/Const leaf, with AVX helpers `apply_chain_*`, `kernel_chain` and
  `run_chain`; F32 chains keep the existing F32 program/tree paths and F64
  trees with non-linear roots keep the general pass program. Outputs are
  bit-identical to the general pass program.
- **Native UIR lowering of positive modulo builtins.** The scalar UIR bridge
  maps `Builtin::ModPos`, `ModPosSmall` and `ModPosU32` to UIR `Bin { op: Mod }`
  with the required integer result/common-type cast checks, so native
  MASM/clang compilation no longer rejects ordinary positive-modulo code.
- **Tests added.** `crates/nyx_tensor/tests/thread_pool.rs` (physical-core
  cap, threshold serial path, deterministic row writes, concurrent
  dispatchers, bitwise single-row/batch softmax/layer-norm/RMS-norm parity),
  UIR tensor-plan unit tests (borrowed inputs, parity/counters, repeated
  calls, tuple/duplicate outputs, fallback), fused-chain bit-identity test,
  and the native `ModPos` integration test in `nyx_runtime/tests/uir_pipeline.rs`.
  Workspace tests at the time of the campaign: **610 passed, 0 failed, 0
  ignored across 84 test-result lines** (`cargo test --workspace --offline`).

The campaign compares three sides on the same host, rows, shapes, dtypes and
algorithms:

- `m11`: current Iteration 4 code + Protocol 11.0 `harness_m11` timing
  (primary candidate);
- `m10_frozen`: preserved Protocol 10.0 release binary built at `24f4c5b` +
  frozen `harness_m10` timing (control);
- `python_m5`: pinned unchanged `python_baseline_m5.py` manual CPython 3.14.7
  / NumPy 2.5.2 / OpenBLAS 0.3.34.0.0 reference (24 matched rows).

`harness_m11` differs from `harness_m10` only in metadata/comments: package
and binary `nyx_ai_bench_m11`, harness crate path `benchmarks/ai/harness_m11`,
protocol version `11.0`, timing-methodology text and header strings. The timed
region of every row, warm-up (3), measured reps (30) and correctness checks
outside the timed closures are unchanged. The `m11` vs `m10_frozen` contrast
therefore attributes timing differences to Iteration 4 code changes under
identical timing methodology. The Python reference is unmodified since
Protocol 5.0.

## 2. Campaign design and provenance

- 4 blocks x 3 fresh processes per block = 12 child processes, ABBA order:
  - block 1: `m11 -> m10_frozen -> python_m5`
  - block 2: `python_m5 -> m10_frozen -> m11`
  - block 3: `m11 -> m10_frozen -> python_m5`
  - block 4: `python_m5 -> m10_frozen -> m11`
- 25 rows per NYXO run (`--only m5`) and 24 matched rows per Python run;
  4 blocks x 30 reps = 120 pooled per-rep samples per side per matched row.
- Campaign window: 2026-12-30T23:06:05Z to 2026-12-30T23:06:36Z (about 32 s).
- Raw files and logs: `benchmarks/ai/results/raw_m11/block{1..4}_{m11,m10_frozen,python_m5}.json`
  and `results/raw_m11/logs/` (12 files), plus `results/raw_m11/campaign_run.json`
  with step commands, exit codes, elapsed times, SHA-256 of every output,
  source hashes, binary hashes and host process snapshots.
- Environment: NYXO children run with `PYTHONUTF8=1` and
  `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `NYXO_NUM_THREADS`, `RUSTFLAGS`,
  `RAYON_NUM_THREADS` removed; Python child runs with `PYTHONUTF8=1`,
  `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`. Both NYXO binaries are
  release builds with `nyx_tensor_threads=8`; `m11` declares `harness_m11` /
  protocol 11.0 and `m10_frozen` declares frozen `harness_m10` / protocol 10.0.
- Binaries: `E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench_m11.exe`
  (SHA-256 `061709f705d971fddb71d973e28fba9ceeb537e36ccb676b2d7665e4bf56eddc`,
  11,148,878 bytes) and the preserved frozen control
  `E:/nyxo-target/scratch_objective/nyx_ai_bench_m10_frozen_backup.exe`
  (SHA-256 `17cde7ba24b8b51f8fa8464ee01d5af0c7da8dac5fe13005917b3a7a42c38062`,
  10,986,281 bytes, matching `results/raw_m10/campaign_run.json`). Both hashes
  are recorded in `results/raw_m11/campaign_run.json` and
  `protocol11_manifest.json`.

## 3. Validation and classification rules

`compare_results_m11.py` re-reads all 12 raw block files and
`campaign_run.json` and enforces:

- all 250 pinned frozen-history hashes match (Protocols 2.5-10.0 including
  every Protocol 10.0 protocol/harness/raw/comparison/audit/manifest/scorecard/report
  file); all historical protocol files are present and unchanged;
- campaign manifest: `ok=true`, 4 blocks, 12 steps in declared ABBA order,
  all exit 0, written, SHA-256 matching raw files, current source hashes and
  distinct binary hashes for `m11` and `m10_frozen`;
- per-side provenance: each NYXO raw file declares its own harness crate,
  package, protocol version and timing-methodology revision (`m11` ->
  `harness_m11` / `nyx_ai_bench_m11` / `11.0`, `m10_frozen` -> `harness_m10` /
  `nyx_ai_bench_m10` / `10.0`); all four blocks per side declare identical
  environment, hardware, CPU/OpenCL facts and release profile;
- row sets and order match the protocol (25 NYXO rows, 24 Python rows), no
  duplicates; per-block arithmetic (`total_ms`, median `per_iter_ms`, `rate`,
  statistics) recomputed from raw samples; 30 finite positive samples per row;
- deterministic fields/extras are constant across blocks; metadata
  `required_equals`/`required_min`/`required_contains` hold on every side and
  block; MLP-ReLU optimizer metadata expectations are identical for `m11` and
  `m10_frozen` (graph 8 nodes / 1 fused group / 3 changes; UIR 8 values / 0
  fused regions / 0 fused elementwise ops / 2 rounds);
- scalar results match the Python reference exactly; fingerprints (numel,
  first/sum/abs_sum) agree with the reference within
  `2e-4*max(1,|a|,|b|)+1e-5`; legacy/UIR pair fingerprints are bit-identical
  on each side and unfused/fused `elem_chain` pair fingerprints agree within
  tolerance; training-step parameters/loss checks and NYXO-only AOT row
  checks pass;
- strict classification: matched WIN iff S > 1 with bootstrap 95% CI low > 1
  and Mann-Whitney p < 0.01; LOSS iff S < 1 with CI high < 1 and p < 0.01;
  otherwise STATISTICAL TIE; NYXO-ONLY is never a win/loss; any failed check
  is INVALID. No cross-tier pooled headline is produced.

Row-check count is 325 (not 326 as in Protocol 10.0) because the auxiliary
`close_comparison_min_101_pooled_reps` check is only created when a side's
S vs the reference falls inside 0.95-1.05; in Protocol 11.0 no primary or
control side landed in that band (Protocol 10.0 had one side in it), so that
optional check was not emitted. Every emitted check passed (0 failed).

## 4. Results

### 4.1 Primary side `m11` vs pinned Python reference

**23 WIN / 1 LOSS / 0 TIE + 1 NYXO-ONLY / 0 INVALID**, matched geomean
**S = 4.378564** (n=24, context only).

Tier geomeans: runtime **1.811480** (5 rows: 4W / 1L), native **14.742869**
(2W), end-to-end **1.884615** (1W + 1 NYXO-ONLY AOT), integrated **5.225020**
(16W). Domain geomeans: unified compiler/runtime 3.297542 (7 matched + 1
NYXO-ONLY), ML training 1.884615 (1W), numerical computing 5.225020 (16W).

The single loss is `m5.uir.bigint.factorial50.interpreter`: m11 median
0.00465 ms, Python reference 0.00350 ms, S = 0.752688, CI [0.680, 0.843],
MW p = 1.27e-4. `m10_frozen` measured 0.00400 ms on the same reference
(S = 0.875, CI [0.850, 0.900], MW p = 0.0131 -> STATISTICAL TIE). The row
correctness checks all passed (exact 50! decimal match); the timing values
are single-digit microseconds and their block medians swing strongly with
host state (m11 blocks: 0.0026 / 0.0049 / 0.0040 / 0.0062 ms; m10_frozen
blocks: 0.0040 / 0.0043 / 0.0040 / 0.0033 ms). See Section 5 for the noise
disclosure and diagnostic re-probe; the frozen protocol verdict remains
**LOSS** until fresh Protocol 12.0 evidence proves otherwise.

| # | Benchmark | Tier | m11 ms | ref ms | S (m11) | 95% CI | Class (m11) | m10_frozen ms | S (m10_frozen) | Class (m10_frozen) |
|---:|---|---|---:|---:|---:|---|---|---:|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | runtime | 10.42400 | 17.26765 | 1.6565 | [1.579, 1.676] | NYXO WIN | 10.64925 | 1.6215 | NYXO WIN |
| 1 | `m5.uir.scalar.sum_loop.jit` | native | 1.02785 | 17.52805 | 17.0531 | [16.719, 17.277] | NYXO WIN | 1.02370 | 17.1223 | NYXO WIN |
| 2 | `m5.uir.scalar.sum_loop.aot` | end-to-end | 6.11070 | - | - | - | NYXO-ONLY | 6.38175 | - | NYXO-ONLY |
| 3 | `m5.uir.bigint.factorial50.interpreter` | runtime | 0.00465 | 0.00350 | 0.7527 | [0.680, 0.843] | NYXO LOSS | 0.00400 | 0.8750 | STATISTICAL TIE |
| 4 | `m5.uir.scalar.float_loop.jit` | native | 1.65210 | 21.05700 | 12.7456 | [12.389, 12.877] | NYXO WIN | 1.67395 | 12.5792 | NYXO WIN |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | runtime | 0.00440 | 0.00720 | 1.6364 | [1.600, 1.872] | NYXO WIN | 0.00540 | 1.3333 | NYXO WIN |
| 6 | `m5.uir.tensor.elem_chain.unfused` | runtime | 0.17765 | 0.54755 | 3.0822 | [2.973, 3.149] | NYXO WIN | 0.21880 | 2.5025 | NYXO WIN |
| 7 | `m5.uir.tensor.elem_chain.fused` | runtime | 0.17630 | 0.54685 | 3.1018 | [2.906, 3.160] | NYXO WIN | 0.19405 | 2.8181 | NYXO WIN |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | end-to-end | 0.04420 | 0.08330 | 1.8846 | [1.598, 2.072] | NYXO WIN | 0.04870 | 1.7105 | NYXO WIN |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | integrated | 0.21675 | 0.34720 | 1.6018 | [1.486, 2.049] | NYXO WIN | 0.31720 | 1.0946 | NYXO WIN |
| 10 | `m5.aig_uir.matmul.256x256_f32` | integrated | 0.22735 | 0.42975 | 1.8903 | [1.692, 2.049] | NYXO WIN | 0.33510 | 1.2825 | NYXO WIN |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | integrated | 0.03560 | 0.42725 | 12.0014 | [8.584, 15.491] | NYXO WIN | 0.05640 | 7.5754 | NYXO WIN |
| 12 | `m5.aig_uir.softmax.64x512_f32` | integrated | 0.02530 | 0.43410 | 17.1581 | [12.056, 18.576] | NYXO WIN | 0.17600 | 2.4665 | NYXO WIN |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | integrated | 0.01095 | 0.17635 | 16.1050 | [12.862, 24.397] | NYXO WIN | 0.01460 | 12.0788 | NYXO WIN |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | integrated | 0.01080 | 0.17290 | 16.0093 | [12.666, 16.102] | NYXO WIN | 0.01530 | 11.3007 | NYXO WIN |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | integrated | 0.00780 | 0.07530 | 9.6538 | [7.301, 10.286] | NYXO WIN | 0.00995 | 7.5678 | NYXO WIN |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | integrated | 0.00770 | 0.07545 | 9.7987 | [7.378, 10.414] | NYXO WIN | 0.01380 | 5.4674 | NYXO WIN |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | integrated | 0.21465 | 0.74335 | 3.4631 | [2.547, 5.783] | NYXO WIN | 0.31150 | 2.3864 | NYXO WIN |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | integrated | 0.24380 | 0.68495 | 2.8095 | [2.031, 5.269] | NYXO WIN | 0.30280 | 2.2621 | NYXO WIN |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | integrated | 0.01010 | 0.02350 | 2.3267 | [2.124, 2.849] | NYXO WIN | 0.01270 | 1.8504 | NYXO WIN |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | integrated | 0.01000 | 0.02230 | 2.2300 | [1.735, 2.828] | NYXO WIN | 0.01215 | 1.8354 | NYXO WIN |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | integrated | 0.04635 | 0.20220 | 4.3625 | [2.784, 5.849] | NYXO WIN | 0.05545 | 3.6465 | NYXO WIN |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | integrated | 0.04695 | 0.20095 | 4.2801 | [2.992, 5.082] | NYXO WIN | 0.06430 | 3.1252 | NYXO WIN |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | integrated | 0.05565 | 0.22150 | 3.9802 | [2.743, 4.466] | NYXO WIN | 0.06855 | 3.2312 | NYXO WIN |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | integrated | 0.05450 | 0.29480 | 5.4092 | [2.701, 7.922] | NYXO WIN | 0.07930 | 3.7175 | NYXO WIN |

### 4.2 Control side `m10_frozen` vs pinned Python reference

**23 WIN / 0 LOSS / 1 TIE + 1 NYXO-ONLY / 0 INVALID**, matched geomean
**S = 3.242705** (n=24). Tier geomeans: runtime 1.6790 (4W / 1T), native
14.6760 (2W), end-to-end 1.7105 (1W + 1 NYXO-ONLY), integrated 3.4327 (16W).
Its only non-win is the same BigInt row (0.00400 ms vs 0.00350 ms,
S = 0.875, p = 0.0131 -> STATISTICAL TIE, not a loss because p >= 0.01 and
the CI high 0.900 < 1 makes it only a directional non-significant result).

The primary-vs-control geomean ratio (4.378564 / 3.242705 = 1.350) is not a
per-row verdict and is inflated by the noisy control medians; the paired
row-level contrast in Section 4.3 is the valid attribution view.

### 4.3 Iteration 4 code-change contrast `m11` vs `m10_frozen` (engineering attribution only)

This contrast is NYXO-internal attribution under identical timing
methodology (`S = T_m10_frozen / T_m11`, > 1 means m11 faster) and is never
counted as a matched win or loss against an external reference.

**1 FASTER / 1 SLOWER / 23 NO SIGNIFICANT DIFFERENCE / 0 INVALID**,
all-row geomean **S = 1.336476** (n=25) - directional evidence that m11 is
faster on average, but only one row clears the strict per-row rule. Tier
geomeans (internal): native 1.004557 (n=2), runtime 1.078935 (n=5),
integrated 1.522113 (n=16), end-to-end 1.072699 (n=2).

- FASTER: `m5.aig_uir.softmax.64x512_f32`, 0.17600 -> 0.02530 ms,
  S = 6.9565, CI [5.536, 8.436], MW p = 3.0e-6. The control side was in its
  slow bimodal thread-pool mode in blocks 3-4 (block medians 0.019 / 0.019 /
  0.212 / 0.243 ms), while m11 stayed in the 0.019-0.070 ms range across all
  blocks; both fingerprints are bit-identical. This confirms the Iteration 4
  pool-completion change removed the pathological ~150-240 us stalls, but
  see Section 5: the m11 fast mode is ~24-30 us vs the control's ~18-19 us
  fast mode, so peak speed regressed.
- SLOWER: `m5.uir.bigint.factorial50.interpreter`, 0.00400 -> 0.00465 ms,
  S = 0.8602, CI [0.784, 0.964], p < 1e-4 (details in Section 4.1/5).
- `m5.aig_legacy.softmax.64x512_f32` is NSD (0.0356 vs 0.0564 ms, S = 1.584,
  CI [0.505, 6.081], p = 0.374): the control again alternated between ~0.018
  ms fast and ~0.15-0.23 ms slow blocks while m11 stayed at 0.023-0.072 ms.
- The remaining 22 rows are NSD; their point estimates mostly favor m11
  (e.g. elem_chain unfused 1.232, matmul legacy 1.463, matmul UIR 1.474,
  LayerNorm 1.333-1.417, RMSNorm 1.276-1.792, MLP legacy 1.451, embedding
  1.215-1.257, fused_elementwise 1.232-1.455), but host contention widened
  the CIs so they do not meet the strict rule. The raw block medians show
  excursions such as m11 `sum_loop` at 21.46 ms in block 4 (normal ~10.3 ms),
  m11 matmul at 0.739 ms (normal ~0.205 ms), and m10_frozen matmul at
  0.516 ms in block 3.

| Benchmark | m11 ms | m10_frozen ms | S = T_m10/T_m11 | 95% CI | MW p | Verdict |
|---|---:|---:|---:|---|---:|---|
| `m5.uir.scalar.sum_loop.interpreter` | 10.42400 | 10.64925 | 1.0216 | [0.991, 1.041] | 0.38 | NO SIGNIFICANT DIFFERENCE |
| `m5.uir.scalar.sum_loop.jit` | 1.02785 | 1.02370 | 0.9960 | [0.973, 1.018] | 0.81 | NO SIGNIFICANT DIFFERENCE |
| `m5.uir.scalar.sum_loop.aot` | 6.11070 | 6.38175 | 1.0444 | [1.011, 1.091] | 0.27 | NO SIGNIFICANT DIFFERENCE |
| `m5.uir.bigint.factorial50.interpreter` | 0.00465 | 0.00400 | 0.8602 | [0.784, 0.964] | 0 | SLOWER |
| `m5.uir.scalar.float_loop.jit` | 1.65210 | 1.67395 | 1.0132 | [0.999, 1.034] | 0.54 | NO SIGNIFICANT DIFFERENCE |
| `m5.uir.cross_domain.scalar_tensor_mix` | 0.00440 | 0.00540 | 1.2273 | [0.978, 1.410] | 0.3 | NO SIGNIFICANT DIFFERENCE |
| `m5.uir.tensor.elem_chain.unfused` | 0.17765 | 0.21880 | 1.2316 | [1.060, 1.258] | 0.047 | NO SIGNIFICANT DIFFERENCE |
| `m5.uir.tensor.elem_chain.fused` | 0.17630 | 0.19405 | 1.1007 | [0.972, 1.117] | 0.058 | NO SIGNIFICANT DIFFERENCE |
| `m5.train.linear_mse_step.b32x64_f32` | 0.04420 | 0.04870 | 1.1018 | [0.923, 1.321] | 0.01 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_legacy.matmul.256x256_f32` | 0.21675 | 0.31720 | 1.4634 | [1.353, 1.581] | 0.043 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_uir.matmul.256x256_f32` | 0.22735 | 0.33510 | 1.4739 | [1.243, 1.873] | 0.17 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_legacy.softmax.64x512_f32` | 0.03560 | 0.05640 | 1.5843 | [0.505, 6.081] | 0.37 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_uir.softmax.64x512_f32` | 0.02530 | 0.17600 | 6.9565 | [5.536, 8.436] | 3e-06 | FASTER |
| `m5.aig_legacy.layernorm.64x256_f32` | 0.01095 | 0.01460 | 1.3333 | [0.836, 1.726] | 0.045 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_uir.layernorm.64x256_f32` | 0.01080 | 0.01530 | 1.4167 | [0.907, 1.880] | 0.0087 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_legacy.rmsnorm.64x256_f32` | 0.00780 | 0.00995 | 1.2756 | [0.761, 1.660] | 0.14 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_uir.rmsnorm.64x256_f32` | 0.00770 | 0.01380 | 1.7922 | [0.922, 2.737] | 0 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_legacy.mlp_relu.32x256x512_f32` | 0.21465 | 0.31150 | 1.4512 | [0.989, 1.927] | 0.98 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_uir.mlp_relu.32x256x512_f32` | 0.24380 | 0.30280 | 1.2420 | [0.845, 1.893] | 0.83 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | 0.01010 | 0.01270 | 1.2574 | [0.772, 1.512] | 0.28 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_uir.embedding.1024x64_idx32x8_f32` | 0.01000 | 0.01215 | 1.2150 | [0.627, 1.488] | 0.045 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_legacy.attention_single_head.64x64_f32` | 0.04635 | 0.05545 | 1.1963 | [0.842, 1.901] | 0.22 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_uir.attention_single_head.64x64_f32` | 0.04695 | 0.06430 | 1.3695 | [0.824, 1.823] | 0.8 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_legacy.fused_elementwise.64x256_f32` | 0.05565 | 0.06855 | 1.2318 | [0.910, 1.676] | 0.097 | NO SIGNIFICANT DIFFERENCE |
| `m5.aig_uir.fused_elementwise.64x256_f32` | 0.05450 | 0.07930 | 1.4550 | [0.925, 1.708] | 0.32 | NO SIGNIFICANT DIFFERENCE |

### 4.4 Legacy/UIR and fused/unfused pair deltas (supplementary, m11 side)

All 9 pairs have bit-identical legacy/UIR fingerprints; each pair has one
row pair per side in `comparison_m11.json`. On the m11 side UIR is at parity
or slightly faster than legacy on most rows (unlike Protocol 10.0, where UIR
was slower on every microsecond AIG row except MLP-ReLU), consistent with
the new UIR tensor-entry fast path; matmul (+4.9%) and MLP-ReLU (+13.6%)
point estimates are dominated by the noisy campaign blocks (a later
interleaved re-probe measured them at parity). The elem_chain fused path is
within 1% of unfused in this campaign despite the new F64 chain kernel
(both rows were already fast and the fused row was noise-limited).

| Pair (m11 side) | Legacy/unfused ms | UIR/fused ms | Candidate/baseline time ratio | Delta | MW p | Fingerprints bit-identical |
|---|---:|---:|---:|---:|---:|---|
| `attention_single_head.64x64_f32` | 0.04635 | 0.04695 | 1.0129 | +1.3% | 0.4079 | true |
| `elem_chain` | 0.17765 | 0.17630 | 0.9924 | -0.8% | 0.03339 | true |
| `embedding.1024x64_idx32x8_f32` | 0.01010 | 0.01000 | 0.9901 | -1.0% | 0.3056 | true |
| `fused_elementwise.64x256_f32` | 0.05565 | 0.05450 | 0.9793 | -2.1% | 0.001027 | true |
| `layernorm.64x256_f32` | 0.01095 | 0.01080 | 0.9863 | -1.4% | 0.3055 | true |
| `matmul.256x256_f32` | 0.21675 | 0.22735 | 1.0489 | +4.9% | 0.1952 | true |
| `mlp_relu.32x256x512_f32` | 0.21465 | 0.24380 | 1.1358 | +13.6% | 0.2444 | true |
| `rmsnorm.64x256_f32` | 0.00780 | 0.00770 | 0.9872 | -1.3% | 0.001363 | true |
| `softmax.64x512_f32` | 0.03560 | 0.02530 | 0.7107 | -28.9% | 0.000378 | true |

## 5. Host-load and timing-noise disclosure (important)

The host was **not quiet** during the campaign, and this materially affected
small rows:

- Host process snapshots recorded before each block show background
  interactive load (Wazi Code, chrome, opencode-cli, Unity, Antcloud). The
  OpenCode agent runtime (`opencode-cli`) accumulated about 5 CPU-seconds
  across the 32-second campaign while this report work was interleaved with
  the campaign in the background; that is one partly busy core out of four
  physical cores and directly perturbs sub-millisecond rows and the row
  thread team.
- Block durations rose from 5.8 s (block 1) to 9.6 s (block 4); Python child
  elapsed time rose from 2.1-2.2 s (blocks 1-2) to 3.9-4.7 s (blocks 3-4).
  Raw block medians show large excursions on both sides (for example
  `sum_loop` interpreter m11 block 4 = 21.46 ms vs ~10.3 ms elsewhere;
  matmul m11 block 4 = 0.739 ms vs ~0.205 ms; m10_frozen matmul block 3 =
  0.516 ms and softmax m10_frozen blocks 3-4 = 0.20-0.24 ms).
- **BigInt factorial**: the frozen verdict is LOSS, and it is reported as
  such. A diagnostic interleaved re-probe after the campaign (6 runs per
  side alternating ABBA-style, not protocol evidence) measured m11 median
  0.00270 ms vs m10_frozen 0.00340 ms (ratio 1.26), with individual runs
  ranging 0.0026-0.0042 ms (m11) and 0.0027-0.0065 ms (m10_frozen). The
  frozen loss is therefore not a confirmed code regression, but it remains
  an unresolved benchmark result until a fresh protocol campaign with a quiet
  host and (if needed) an interpreter BigInt improvement produces a
  repeatable win. This row is too close to the Python reference at 3.5 us to
  be stable under contention.
- **Softmax row team**: the physical-core cap (4 threads on this 4-core/8-SMT
  i7-3770) removed the control's 150-240 us slow mode (m11 stayed at
  23-72 us in all blocks; UIR contrast FASTER, S = 6.96), but the fast mode
  became ~23-30 us vs the control's ~18-19 us when it landed in the fast
  mode. A diagnostic probe confirmed m11 legacy softmax legacy median
  0.02365 ms (6/6 runs 0.0227-0.0304 ms) vs m10_frozen 0.01870 ms fast
  (3/6 runs 0.0181-0.0189 ms) with 0.0916/0.1436 ms slow outliers in the
  other 3 runs. This is an unresolved trade-off, not a finished fix:
  Iteration 5 must recover the ~18-19 us fast path without reintroducing
  the slow mode (e.g. test 8-thread row team with the fixed completion
  protocol, or a better row partition / threshold and dispatch path).
- Every row's correctness/fingerprint checks passed; this is a timing-noise
  caveat, not a correctness failure. No benchmark-specific shortcuts were
  added and the strict classification rules were applied unchanged.

## 6. What Iteration 4 demonstrated and what it did not

Demonstrated in protocol evidence:
- The UIR tensor-entry fast path is wired through both `CompiledFunction`
  and the AIG-to-UIR bridge with bit-identical legacy/UIR outputs; UIR vs
  legacy pair deltas moved from mostly slower (Protocol 10.0) to parity or
  slightly faster in several rows.
- The single-atomic pool completion protocol removes the ~150-240 us
  row-parallel stall mode (UIR softmax contrast FASTER, S = 6.96; legacy
  softmax NSD with control alternating fast/slow).
- All correctness, parity, fingerprint, training and AOT self-check
  invariants hold; workspace tests 610 passed / 0 failed; Protocol 10.0 and
  all earlier frozen evidence is untouched (250/250 hashes).
- Native ModPos lowering and the UIR fused-chain path are covered by unit
  and integration tests and did not regress any benchmark row's correctness
  or create a confirmed timing regression.

Not demonstrated / unresolved:
- The primary side has one strict LOSS (BigInt factorial) caused or exposed
  by microsecond timing noise; it must be re-measured cleanly and/or
  genuinely sped up.
- Softmax's best-case thread-team time regressed ~25% vs the old fast mode;
  the threshold/cap policy needs tuning.
- 23/25 code-change contrasts are NSD under host noise; the all-row geomean
  (1.3365) is directional evidence only. A quiet-host fresh Protocol 12.0
  (more blocks if needed, with no concurrent agent tool calls during the
  run) is required to resolve them.
- No framework-class comparison (PyTorch/JAX/TensorFlow/Triton/PEFT absent)
  and no GPU rows (CUDA unavailable; OpenCL subset outside UIR/training).
  The world-leading objective remains far from met.

## 7. Iteration 5 priorities (from this evidence)

1. Fix the softmax row-team regression: recover the ~18-19 us fast mode
   while keeping the pool stall-free. Test configured-thread (8) row teams
   with the fixed atomic completion protocol, tune the threshold per shape,
   and add timing/parity tests that assert no slow mode.
2. Make BigInt interpreter factorial a solid win, not a coin flip:
   profile the UIR interpreter loop for BigInt ops (value slot/reuse,
   small-bigint multiply fast path, dispatch overhead), land a general
   optimization, and verify both correctness and repeatable speed.
3. Continue interpreter runtime work (the 10.4 ms sum_loop and 4.65 us
   BigInt are the weakest runtime rows) and watch the remaining
   low-S rows vs Python (matmul/MLP/training/embedding).
4. Broaden real AI-language capability gaps: native backend coverage beyond
   the scalar subset, real GPU/OpenCL integration for tensor/autograd paths
   only where verifiable, and framework-class comparisons only when real
   ecosystems are available; never claim unavailable comparisons.
5. Re-run a fresh versioned Protocol 12.0 under a quiet host (no agent tool
   calls during the campaign, more ABBA blocks for sub-ms rows), pin
   Protocol 11.0 artifacts in frozen history, and keep every earlier frozen
   artifact byte-identical.

## 8. Reproduction

```
python benchmarks/ai/compare_results_m11.py
```

The audit verifies all source hashes, all 250 frozen-history hashes, the
campaign manifest, environment/provenance consistency, raw sample arithmetic,
deterministic extras, optimizer metadata, scalar/fingerprint/training/AOT
checks, and strict classification. Expected final status: `audit_ok=true`,
25/25 rows valid, 325/325 row checks passed, 11/11 global checks, 9/9
protocol-audit checks.
