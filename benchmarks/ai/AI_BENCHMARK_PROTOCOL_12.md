# NYXO AI Benchmark Protocol 12.0 - Three-Way Paired Verification of Iteration 5 Typed-Register UIR Execution, Lock-Free Epoch Pool Dispatch, Allocation-Focused Wrappers and Physical-Core Row Teams

Status: **executed and audited (2026-12-31)** - the campaign ran to completion
with `audit_ok=true` (25/25 rows valid, 325/325 row checks passed, 0 failed,
9/9 protocol-audit checks and 11/11 global checks passed, 297/297
frozen-history hashes verified) and the results below are taken from
`compare_results_m12.py` output. The JSON specification remains
authoritative. This report also records three important disclosures: (1) the
host was not quiet during the campaign, so several sub-millisecond rows have
large between-block variance and one row has a strict SLOWER verdict (several
other point estimates are slower but NSD);
(2) the original Protocol 11.0 `m11` binary was overwritten by Iteration 5
development builds and is unrecoverable, so the control side is a disclosed
source-equivalent clean rebuild of commit `6dbdac0`; (3) the large MLP wins
against Python in this campaign are inflated by severe Python-side contention
and must not be read as genuine 47x-63x speedups.

Machine-readable specification: [`benchmark_protocol_m12.json`](benchmark_protocol_m12.json)
(SHA-256 `08206e3260c35384ef89420b4385233bc0d39073aa944d4a9d6c2637b6ca40e9`).
The JSON is authoritative if this narrative differs in wording.

Protocol 12.0 does **not** modify, re-run in place, or re-label any Protocol
2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0 or 11.0 artifact. All historical
protocol files, raw blocks, manifests, scorecards, reports, frozen harness
sources and frozen scripts stay byte-identical; 297 of their SHA-256
hashes (250 inherited from Protocol 11.0 plus the 47 Protocol 11.0 evidence
files) are pinned in the Protocol 12.0 JSON and re-verified by
`compare_results_m12.py` before any result is accepted.

## 1. Purpose and scope

Protocol 12.0 re-measures the inherited 25-row `m5.*` compiler / runtime /
tensor / training matrix after the Iteration 5 changes, with a code-change
contrast against a clean rebuild of the Protocol 11.0 commit (`6dbdac0`):

- **Lock-free epoch/JobCell thread pool with panic propagation.** In
  `crates/nyx_tensor/src/cpu.rs`, the shared pool now publishes each job with a
  single packed 64-bit `epoch` (32-bit generation + 32-bit participant count),
  borrows the job closure from the dispatcher stack through a `JobCell`
  instead of allocating/refcounting a job object, and uses an atomic
  `remaining` completion counter. The hot path has no mutex; one CAS owns the
  dispatch slot, selected workers spin briefly then park via a sticky
  `Thread::park`/`unpark` handshake, and unselected workers park promptly. A
  helper panic is recorded and re-raised by the dispatcher after all
  participants return, leaving the pool usable.
- **Physical-core row teams and GEMM packing.** `row_parallel_team` lowers
  `ROW_PARALLEL_MIN_ELEMS` from 32,768 to 4,096 and caps row-parallel batches
  at `min(physical_cores, rows)` (4 physical cores on this host), so
  row-parallel softmax/norm work no longer collapses into scheduler-quantum
  stalls under SMT contention. Small GEMMs are capped at 4 workers; packed-B
  transposition buffers are reused through `pack_b_panels_*_into` helpers with
  a 4x4 SSE2 transpose and stack-backed packed scratch. New
  `crates/nyx_tensor/tests/thread_pool.rs` tests cover mixed small/large teams
  without skipped work or counter wrap, panicking parallel jobs leaving the
  pool usable, and helper panics propagating in every round (9 tests total in
  that binary).
- **Typed-register UIR interpreter fast path.** `crates/nyx_uir/src/interp.rs`
  adds a verified scalar `FastTypedFunction` executor over five unboxed
  register banks (Int/Bool/F64/F32/BigInt) with a flat jump-table instruction
  stream, split-loop/diamond CFG lowering, phi-copy scheduling and coalescing
  from liveness/interference, compare-and-branch fusion, loop-step
  superinstructions, `Cast Int -> BigInt` times `BigInt` multiply fusion
  (removing a heap BigInt per BigInt factorial iteration), move-instead-of-
  clone for dead phi sources, and reusable per-thread scratch. Unverified
  functions, side effects and dynamic argument-kind mismatches fall back to
  the dynamic reference executor with identical error text and step counts.
  `JitEngine`/`StrategyEngine` try this executor without constructing an
  interpreter and avoid per-call cache-key/profile allocations on interpreted
  paths. New tests cover all scalar banks, casts, branches, loops, fusions,
  coalescing, mismatch fallback and strategy override behavior.
- **Allocation-focused autograd/nn/tensor wrappers.**
  `crates/nyx_autograd/src/lib.rs` adds `Var::with_data`,
  `Var::with_data_grad`, `last_dim` and a thread-local reusable
  `BackwardScratch`. `crates/nyx_autograd/src/ops.rs` borrows operands in
  `linear` and `mse_loss`, keeps only backward snapshots that are actually
  needed, and returns early when no grad is required, while preserving exact
  F32 MSE summation semantics. `crates/nyx_nn/src/layers.rs` avoids computing
  an effective LoRA weight when no LoRA is attached; `optim.rs` borrows
  parameter/gradient data directly in `Sgd::step` for the fused update.
  `crates/nyx_tensor/src/lib.rs` rewrites `Tensor::is_contiguous` without
  allocating a temporary stride vector. New `is_contiguous.rs` tests use a
  counting global allocator to assert zero allocations across dense and
  non-dense views; allocator-pool tests are serialized around the process-
  global counters. Existing autograd/fused parity tests remain bit-exact.
- **Tests at the time of the campaign.** `cargo test --workspace --offline`
  completed with **626 passed, 0 failed, 0 ignored across 86 test-result
  lines** (Iteration 4 baseline: 610 passed across 84 lines; +16 tests).

The campaign compares three sides on the same host, rows, shapes, dtypes and
algorithms:

- `m12`: current Iteration 5 code + Protocol 12.0 `harness_m12` timing
  (primary candidate);
- `m11_rebuild`: clean checkout of commit `6dbdac0` rebuilt in release with
  the frozen Protocol 11.0 `harness_m11` timing (control; disclosed
  source-equivalent rebuild, not a bit-identical copy of the lost original
  `m11` binary);
- `python_m5`: pinned unchanged `python_baseline_m5.py` manual CPython 3.14.7 /
  NumPy 2.5.2 / OpenBLAS 0.3.34.0.0 reference (24 matched rows).

`harness_m12` differs from `harness_m11` only in metadata/comments: package
and binary `nyx_ai_bench_m12`, harness crate path `benchmarks/ai/harness_m12`,
protocol version `12.0`, timing-methodology text and header strings. The timed
region of every row, warm-up (3), measured reps (30) and correctness checks
outside the timed closures are unchanged. The `m12` vs `m11_rebuild`
contrast therefore attributes timing differences to Iteration 5 code changes
under identical timing methodology. The Python reference is unmodified since
Protocol 5.0.

## 2. Campaign design and provenance

- 4 blocks x 3 fresh processes per block = 12 child processes, ABBA order:
  - block 1: `m12 -> m11_rebuild -> python_m5`
  - block 2: `python_m5 -> m11_rebuild -> m12`
  - block 3: `m12 -> m11_rebuild -> python_m5`
  - block 4: `python_m5 -> m11_rebuild -> m12`
- 25 rows per NYXO run (`--only m5`) and 24 matched rows per Python run;
  4 blocks x 30 reps = 120 pooled per-rep samples per side per matched row
  (and 120 per NYXO side for the NYXO-only AOT row).
- Campaign window: 2026-12-31T18:39:47.187906+00:00 to 2026-12-31T18:40:26.830676+00:00 (about 40 s).
- Raw files and logs: `benchmarks/ai/results/raw_m12/block{1..4}_{m12,m11_rebuild,python_m5}.json`
  and `results/raw_m12/logs/` (12 files), plus
  `results/raw_m12/campaign_run.json` with step commands, exit codes, elapsed
  times, SHA-256 of every output, source hashes (13 entries), binary hashes
  and host process snapshots.
- Environment: NYXO children run with `PYTHONUTF8=1` and
  `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `NYXO_NUM_THREADS`, `RUSTFLAGS`,
  `RAYON_NUM_THREADS` removed; Python child runs with `PYTHONUTF8=1`,
  `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`. Both NYXO binaries are
  release builds with `nyx_tensor_threads=8`; `m12` declares `harness_m12` /
  protocol 12.0 and `m11_rebuild` declares `harness_m11` / protocol 11.0.
- Binaries:
  - primary `E:/nyxo-target/scratch_objective/nyx_ai_bench_m12_frozen.exe`
    (SHA-256 `f7a4cf72b3f9640a36fb1c13022d792b5213fefd638b7efbf46090214bb38313`,
    11,262,539 bytes), pinned in the protocol as
    `compiler_config.primary_m12`; a smoke run before the campaign matched
    the earlier m12 smoke snapshot on all 25 rows' values/fingerprints with 0
    mismatches (excluding dynamic `process_memory`) and declared provenance
    `harness_m12` / `nyx_ai_bench_m12` / `12.0`.
  - control `E:/nyxo-target/scratch_objective/nyx_ai_bench_m11_head_rebuild.exe`
    (SHA-256 `3a8bb3c4475934241b308dedcacff8ecd6c45c4b5c2f464012ddb96e887c880a`,
    11,148,437 bytes), a deterministic rebuild of clean commit `6dbdac0`
    with frozen `harness_m11`.
- **Lost original m11 binary disclosure.** The original Protocol 11.0
  campaign binary (`E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench_m11.exe`,
  SHA-256 `061709f705d971fddb71d973e28fba9ceeb537e36ccb676b2d7665e4bf56eddc`,
  11,148,878 bytes) was overwritten during Iteration 5 development builds and
  is unrecoverable. Only the committed Protocol 11.0 raw evidence, manifest
  hashes, campaign records and report remain. `m11_rebuild` is source-
  equivalent to that binary's source and harness, not bit-identical; all
  Protocol 11.0 artifacts stay untouched and the original hash remains
  recorded in frozen history. Both campaign binary hashes are recorded in
  `results/raw_m12/campaign_run.json` and `protocol12_manifest.json`.

## 3. Validation and classification rules

`compare_results_m12.py` re-reads all 12 raw block files and
`campaign_run.json` and enforces:

- all 297 pinned frozen-history hashes match (Protocols 2.5-11.0
  including every Protocol 11.0 protocol/harness/raw/comparison/audit/
  manifest/scorecard/report file); all historical protocol files are present
  and unchanged, including the new
  `historical_protocol_11_0_artifacts_present` global check;
- campaign manifest: `ok=true`, 4 blocks, 12 steps in declared ABBA order,
  all exit 0, written, SHA-256 matching raw files, current source hashes and
  distinct binary hashes for `m12` and `m11_rebuild` matching the pins in the
  protocol (`primary_m12`, `control_m11_rebuild`);
- per-side provenance: each NYXO raw file declares its own harness crate,
  package, protocol version and timing-methodology revision (`m12` ->
  `harness_m12` / `nyx_ai_bench_m12` / `12.0`, `m11_rebuild` -> `harness_m11`
  / `nyx_ai_bench_m11` / `11.0`); all four blocks per side declare identical
  environment, hardware, CPU/OpenCL facts and release profile;
- row sets and order match the protocol (25 NYXO rows, 24 Python rows), no
  duplicates; per-block arithmetic (`total_ms`, median `per_iter_ms`, `rate`,
  statistics) recomputed from raw samples; 30 finite positive samples per row;
- deterministic fields/extras are constant across blocks; metadata
  `required_equals`/`required_min`/`required_contains` hold on every side and
  block; MLP-ReLU optimizer metadata expectations are identical for `m12`
  and `m11_rebuild` (graph 8 nodes / 1 fused group / 3 changes; UIR 8 values /
  0 fused regions / 0 fused elementwise ops / 2 rounds);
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

Row-check count is 325 (same as Protocol 11.0): the optional auxiliary
`close_comparison_min_101_pooled_reps` check is only created when a side's S
vs the reference falls inside 0.95-1.05; neither primary nor control had a
matched row in that band (m12 matched S range 1.6226-63.4313; m11_rebuild
matched S range 1.3480-62.5365), so that optional check was not emitted.
Every emitted check passed (0 failed), all 25 rows are valid, 11/11 global
checks and 9/9 protocol-audit checks passed, and there are 0 on-disk hash
mismatches.

## 4. Results

### 4.1 Primary side `m12` vs pinned Python reference

**24 WIN / 0 LOSS / 0 TIE + 1 NYXO-ONLY / 0 INVALID**, matched geomean
**S = 6.054439** (n=24, context only).

Tier geomeans: runtime **3.738559**
(5W), native **12.894726**
(2W), end-to-end **1.825860**
(1W + 1 NYXO-ONLY AOT), integrated **6.902360**
(16W). Domain geomeans: unified compiler/runtime
5.325189 (7W + 1 NYXO-ONLY),
ML training 1.825860 (1W),
numerical computing 6.902360 (16W).

**Interpretation caveat (important):** these are protocol-valid strict wins
against the fresh Python samples from this campaign, but the host was heavily
contended (Section 5) and the Python-side medians include severe excursions.
The two MLP wins report S = 63.43 and 47.12 because the Python reference's
block medians swing from 0.49 ms to 42.81 ms; m12's MLP medians are 0.339 /
0.323 ms. They are not credible evidence of a real 47x-63x speedup. The
BigInt row is now a strict win because m12 is stable at 1.40-1.50 us while the
fresh Python reference median rose to 5.50 us (Protocol 11.0 measured 3.50 us);
the paired code contrast in Section 4.3 shows the genuine 2.75x m12 speedup.
Do not compare absolute S values across protocols; the paired contrast is the
valid attribution view.

| # | Benchmark | Tier | m12 ms | ref ms | S (m12) | 95% CI | Class (m12) | m11_rebuild ms | S (m11_rebuild) | Class (m11_rebuild) |
|---:|---|---|---:|---:|---:|---|---|---:|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | runtime | 1.42680 | 18.66195 | 13.0796 | [12.017, 15.838] | NYXO WIN | 13.84385 | 1.3480 | NYXO WIN |
| 1 | `m5.uir.scalar.sum_loop.jit` | native | 1.06790 | 17.74465 | 16.6164 | [16.059, 18.001] | NYXO WIN | 1.06735 | 16.6250 | NYXO WIN |
| 2 | `m5.uir.scalar.sum_loop.aot` | end-to-end | 6.83480 | - | - | - | NYXO-ONLY | 7.11960 | - | NYXO-ONLY |
| 3 | `m5.uir.bigint.factorial50.interpreter` | runtime | 0.00140 | 0.00550 | 3.9286 | [3.643, 4.000] | NYXO WIN | 0.00385 | 1.4286 | NYXO WIN |
| 4 | `m5.uir.scalar.float_loop.jit` | native | 1.94875 | 19.50040 | 10.0066 | [9.490, 10.440] | NYXO WIN | 1.89100 | 10.3122 | NYXO WIN |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | runtime | 0.00390 | 0.00870 | 2.2308 | [2.150, 2.289] | NYXO WIN | 0.00540 | 1.6111 | NYXO WIN |
| 6 | `m5.uir.tensor.elem_chain.unfused` | runtime | 0.24960 | 0.61005 | 2.4441 | [2.371, 2.957] | NYXO WIN | 0.21665 | 2.8158 | NYXO WIN |
| 7 | `m5.uir.tensor.elem_chain.fused` | runtime | 0.23630 | 0.61600 | 2.6069 | [2.556, 3.114] | NYXO WIN | 0.20850 | 2.9544 | NYXO WIN |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | end-to-end | 0.04795 | 0.08755 | 1.8259 | [1.608, 2.032] | NYXO WIN | 0.06040 | 1.4495 | NYXO WIN |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | integrated | 0.36315 | 0.59230 | 1.6310 | [1.560, 1.862] | NYXO WIN | 0.37985 | 1.5593 | NYXO WIN |
| 10 | `m5.aig_uir.matmul.256x256_f32` | integrated | 0.40065 | 0.65010 | 1.6226 | [1.534, 1.670] | NYXO WIN | 0.45730 | 1.4216 | NYXO WIN |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | integrated | 0.04695 | 0.42075 | 8.9617 | [8.587, 9.276] | NYXO WIN | 0.04970 | 8.4658 | NYXO WIN |
| 12 | `m5.aig_uir.softmax.64x512_f32` | integrated | 0.04635 | 0.41090 | 8.8652 | [8.759, 9.794] | NYXO WIN | 0.04965 | 8.2759 | NYXO WIN |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | integrated | 0.01000 | 0.15865 | 15.8650 | [15.246, 17.147] | NYXO WIN | 0.01390 | 11.4137 | NYXO WIN |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | integrated | 0.00970 | 0.15765 | 16.2526 | [15.899, 18.952] | NYXO WIN | 0.01370 | 11.5073 | NYXO WIN |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | integrated | 0.00730 | 0.06850 | 9.3836 | [9.133, 9.580] | NYXO WIN | 0.01020 | 6.7157 | NYXO WIN |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | integrated | 0.00750 | 0.06880 | 9.1733 | [8.967, 9.324] | NYXO WIN | 0.01055 | 6.5213 | NYXO WIN |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | integrated | 0.33895 | 21.50005 | 63.4313 | [30.127, 89.350] | NYXO WIN | 0.34380 | 62.5365 | NYXO WIN |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | integrated | 0.32320 | 15.22920 | 47.1200 | [25.279, 68.845] | NYXO WIN | 0.34010 | 44.7786 | NYXO WIN |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | integrated | 0.00895 | 0.02540 | 2.8380 | [2.577, 3.071] | NYXO WIN | 0.01030 | 2.4660 | NYXO WIN |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | integrated | 0.00860 | 0.02450 | 2.8488 | [2.549, 3.086] | NYXO WIN | 0.00975 | 2.5128 | NYXO WIN |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | integrated | 0.03960 | 0.24185 | 6.1073 | [5.734, 6.560] | NYXO WIN | 0.05980 | 4.0443 | NYXO WIN |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | integrated | 0.03920 | 0.22720 | 5.7959 | [5.339, 6.513] | NYXO WIN | 0.05885 | 3.8607 | NYXO WIN |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | integrated | 0.10245 | 0.21810 | 2.1288 | [2.087, 3.059] | NYXO WIN | 0.08980 | 2.4287 | NYXO WIN |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | integrated | 0.09305 | 0.29065 | 3.1236 | [2.657, 3.690] | NYXO WIN | 0.07720 | 3.7649 | NYXO WIN |

### 4.2 Control side `m11_rebuild` vs pinned Python reference

**24 WIN / 0 LOSS / 0 TIE + 1 NYXO-ONLY / 0 INVALID**, matched geomean
**S = 4.709846** (n=24).
Tier geomeans: runtime 1.915851 (5W),
native 13.093516 (2W),
end-to-end 1.449503 (1W + 1 NYXO-ONLY),
integrated 5.909677 (16W).
Domain geomeans: unified compiler/runtime
3.317767 (7W + 1 NYXO-ONLY),
ML training 1.449503 (1W),
numerical computing 5.909677 (16W).

This control is a source-equivalent rebuild of the Protocol 11.0 commit, not
the lost bit-identical original binary. In Protocol 11.0 its predecessor was
23 WIN / 1 LOSS / 0 TIE + 1 NYXO-ONLY with geomean 4.378564 against that
campaign's Python samples; those samples and the present fresh samples differ
(BigInt reference 3.50 us then vs 5.50 us now), so cross-protocol absolute
numbers are not substituted. Its role here is the paired baseline for the
Iteration 5 code contrast.

### 4.3 Iteration 5 code-change contrast `m12` vs `m11_rebuild` (engineering attribution only)

This contrast is NYXO-internal attribution under identical timing
methodology (`S = T_m11_rebuild / T_m12`, > 1 means m12 faster) and is never
counted as a matched win or loss against an external reference.

**12 FASTER / 1 SLOWER / 12 NO SIGNIFICANT DIFFERENCE / 0 INVALID**,
all-row geomean **S = 1.274717** (n=25).
Tier geomeans (internal): runtime 1.951383
(3F / 2NSD), native 0.984818 (2NSD),
end-to-end 1.145484 (2NSD),
integrated 1.167976 (9F / 1S / 6NSD).
Domain geomeans: unified compiler/runtime
1.520615
(3F / 5NSD), ML training
1.259645 (1NSD),
numerical computing
1.167976 (9F / 1S / 6NSD).

FASTER rows:
- `m5.uir.scalar.sum_loop.interpreter`: 13.84385 -> 1.42680 ms, **S = 9.7027**,
  CI [9.065, 11.847], p = 0.00e+00. The typed-register loop/coalescing/
  superinstruction work removes an order of magnitude of interpreter overhead.
- `m5.uir.bigint.factorial50.interpreter`: 0.00385 -> 0.00140 ms,
  **S = 2.7500**, CI [2.500, 2.857], p = 0.00e+00. The cast-times-multiply
  fusion and typed BigInt path make the Protocol 11.0 loss row a solid paired
  win (m12 block medians 1.5 / 1.4 / 1.5 / 1.4 us).
- `m5.uir.cross_domain.scalar_tensor_mix`: 0.00540 -> 0.00390 ms,
  **S = 1.3846**, CI [1.308, 1.421], p = 0.00e+00.
- `m5.aig_uir.matmul.256x256_f32`: 0.45730 -> 0.40065 ms, **S = 1.1414**,
  CI [1.042, 1.274], p = 8.10e-05.
- `m5.aig_legacy.softmax.64x512_f32`: 0.04970 -> 0.04695 ms, **S = 1.0586**,
  CI [1.004, 1.096], p = 0.0029; `m5.aig_uir.softmax.64x512_f32`:
  0.04965 -> 0.04635 ms, **S = 1.0712**, CI [1.041, 1.223], p = 0.0066.
- `m5.aig_legacy.layernorm.64x256_f32`: 0.01390 -> 0.01000 ms,
  **S = 1.3900**, CI [1.337, 1.511], p = 0.00e+00;
  `m5.aig_uir.layernorm.64x256_f32`: 0.01370 -> 0.00970 ms,
  **S = 1.4124**, CI [1.370, 1.631], p = 0.00e+00.
- `m5.aig_legacy.rmsnorm.64x256_f32`: 0.01020 -> 0.00730 ms,
  **S = 1.3973**, CI [1.311, 1.424], p = 0.00e+00;
  `m5.aig_uir.rmsnorm.64x256_f32`: 0.01055 -> 0.00750 ms,
  **S = 1.4067**, CI [1.359, 1.733], p = 0.00e+00.
- `m5.aig_legacy.attention_single_head.64x64_f32`: 0.05980 -> 0.03960 ms,
  **S = 1.5101**, CI [1.500, 1.527], p = 0.00e+00;
  `m5.aig_uir.attention_single_head.64x64_f32`: 0.05885 -> 0.03920 ms,
  **S = 1.5013**, CI [1.486, 1.602], p = 0.00e+00.

SLOWER row (unresolved):
- `m5.aig_uir.fused_elementwise.64x256_f32`: 0.07720 -> 0.09305 ms,
  **S = 0.8297**, CI [0.748, 0.958], p = 1.00e-06 -> SLOWER. Its legacy
  sibling points the same way but is not strict (0.08980 -> 0.10245 ms,
  S = 0.8765, CI [0.781, 1.099], p = 7.00e-06 -> NSD). The frozen verdict is
  SLOWER and is reported as such. A pre-campaign 6-block interleaved ABBA
  diagnostic on the identical binary hash (`abba_rowcap4`, not protocol
  evidence) measured fused_elementwise row4 0.04330 / 0.04360 ms vs m11_rebuild
  0.05070 / 0.05055 ms, S = 1.1709 / 1.1594 -> faster, so host noise is a
  plausible factor; however, this must be resolved by a clean fresh
  verification and is Iteration 6 priority #1.

NSD rows include the elementwise chain pair (`unfused` 0.21665 -> 0.24960
ms, S = 0.8680; `fused` 0.20850 -> 0.23630 ms, S = 0.8824), float_loop JIT
(1.89100 -> 1.94875 ms, S = 0.9704), matmul legacy (0.37985 -> 0.36315 ms,
S = 1.0460), both MLP rows (S ~1.01-1.05), both embedding rows (S ~1.13-1.15),
the training step (0.06040 -> 0.04795 ms, S = 1.2596) and sum_loop JIT
(1.06735 -> 1.06790 ms, S = 0.9995). The elem_chain point estimates (~13%
slower on both rows) and float_loop JIT (~3% slower) are watch items, not
strict regressions under the protocol rule.

| # | Benchmark | Tier | m12 ms | m11_rebuild ms | S m12/m11_rebuild | 95% CI | MW p | Verdict |
|---:|---|---|---:|---:|---:|---|---:|---|
| 0 | `m5.uir.scalar.sum_loop.interpreter` | runtime | 1.42680 | 13.84385 | 9.7027 | [9.065, 11.847] | 0.00e+00 | FASTER |
| 1 | `m5.uir.scalar.sum_loop.jit` | native | 1.06790 | 1.06735 | 0.9995 | [0.972, 1.031] | 0.0447 | NO SIGNIFICANT DIFFERENCE |
| 2 | `m5.uir.scalar.sum_loop.aot` | end-to-end | 6.83480 | 7.11960 | 1.0417 | [0.996, 1.116] | 0.0002 | NO SIGNIFICANT DIFFERENCE |
| 3 | `m5.uir.bigint.factorial50.interpreter` | runtime | 0.00140 | 0.00385 | 2.7500 | [2.500, 2.857] | 0.00e+00 | FASTER |
| 4 | `m5.uir.scalar.float_loop.jit` | native | 1.94875 | 1.89100 | 0.9704 | [0.947, 0.992] | 0.1908 | NO SIGNIFICANT DIFFERENCE |
| 5 | `m5.uir.cross_domain.scalar_tensor_mix` | runtime | 0.00390 | 0.00540 | 1.3846 | [1.308, 1.421] | 0.00e+00 | FASTER |
| 6 | `m5.uir.tensor.elem_chain.unfused` | runtime | 0.24960 | 0.21665 | 0.8680 | [0.840, 1.049] | 0.5182 | NO SIGNIFICANT DIFFERENCE |
| 7 | `m5.uir.tensor.elem_chain.fused` | runtime | 0.23630 | 0.20850 | 0.8824 | [0.846, 1.050] | 0.2875 | NO SIGNIFICANT DIFFERENCE |
| 8 | `m5.train.linear_mse_step.b32x64_f32` | end-to-end | 0.04795 | 0.06040 | 1.2596 | [0.994, 1.459] | 7.00e-06 | NO SIGNIFICANT DIFFERENCE |
| 9 | `m5.aig_legacy.matmul.256x256_f32` | integrated | 0.36315 | 0.37985 | 1.0460 | [0.994, 1.178] | 0.6534 | NO SIGNIFICANT DIFFERENCE |
| 10 | `m5.aig_uir.matmul.256x256_f32` | integrated | 0.40065 | 0.45730 | 1.1414 | [1.042, 1.274] | 8.10e-05 | FASTER |
| 11 | `m5.aig_legacy.softmax.64x512_f32` | integrated | 0.04695 | 0.04970 | 1.0586 | [1.004, 1.096] | 0.0029 | FASTER |
| 12 | `m5.aig_uir.softmax.64x512_f32` | integrated | 0.04635 | 0.04965 | 1.0712 | [1.041, 1.223] | 0.0066 | FASTER |
| 13 | `m5.aig_legacy.layernorm.64x256_f32` | integrated | 0.01000 | 0.01390 | 1.3900 | [1.337, 1.511] | 0.00e+00 | FASTER |
| 14 | `m5.aig_uir.layernorm.64x256_f32` | integrated | 0.00970 | 0.01370 | 1.4124 | [1.370, 1.631] | 0.00e+00 | FASTER |
| 15 | `m5.aig_legacy.rmsnorm.64x256_f32` | integrated | 0.00730 | 0.01020 | 1.3973 | [1.311, 1.424] | 0.00e+00 | FASTER |
| 16 | `m5.aig_uir.rmsnorm.64x256_f32` | integrated | 0.00750 | 0.01055 | 1.4067 | [1.359, 1.733] | 0.00e+00 | FASTER |
| 17 | `m5.aig_legacy.mlp_relu.32x256x512_f32` | integrated | 0.33895 | 0.34380 | 1.0143 | [0.979, 1.113] | 0.1339 | NO SIGNIFICANT DIFFERENCE |
| 18 | `m5.aig_uir.mlp_relu.32x256x512_f32` | integrated | 0.32320 | 0.34010 | 1.0523 | [0.973, 1.130] | 0.0035 | NO SIGNIFICANT DIFFERENCE |
| 19 | `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | integrated | 0.00895 | 0.01030 | 1.1508 | [0.918, 1.226] | 0.0975 | NO SIGNIFICANT DIFFERENCE |
| 20 | `m5.aig_uir.embedding.1024x64_idx32x8_f32` | integrated | 0.00860 | 0.00975 | 1.1337 | [0.946, 1.247] | 0.6289 | NO SIGNIFICANT DIFFERENCE |
| 21 | `m5.aig_legacy.attention_single_head.64x64_f32` | integrated | 0.03960 | 0.05980 | 1.5101 | [1.500, 1.527] | 0.00e+00 | FASTER |
| 22 | `m5.aig_uir.attention_single_head.64x64_f32` | integrated | 0.03920 | 0.05885 | 1.5013 | [1.486, 1.602] | 0.00e+00 | FASTER |
| 23 | `m5.aig_legacy.fused_elementwise.64x256_f32` | integrated | 0.10245 | 0.08980 | 0.8765 | [0.781, 1.099] | 7.00e-06 | NO SIGNIFICANT DIFFERENCE |
| 24 | `m5.aig_uir.fused_elementwise.64x256_f32` | integrated | 0.09305 | 0.07720 | 0.8297 | [0.748, 0.958] | 1.00e-06 | SLOWER |

### 4.4 Legacy/UIR and fused/unfused pair deltas (supplementary, m12 side)

All 9 pairs have bit-identical legacy/UIR (or unfused/fused) fingerprints on
both sides; each pair has one row pair per side in `comparison_m12.json`.
On the m12 side UIR/fused is faster on 7 of 9 pairs by point estimate
(attention -1.0%, elem_chain -5.3%, embedding -3.9%, fused_elementwise -9.2%,
layernorm -3.0%, MLP-ReLU -4.6%, softmax -1.3%); matmul is +10.3% (MW
p=0.0090) and RMSNorm +2.7% (p=0.0479). These are internal pair deltas and
never replace the reference classification.

| Pair (m12 side) | Legacy/unfused ms | UIR/fused ms | Candidate/baseline time ratio | Delta | MW p | Fingerprints bit-identical |
|---|---:|---:|---:|---:|---:|---|
| `attention_single_head.64x64_f32` | 0.03960 | 0.03920 | 0.9899 | -1.0% | 0.0028 | true |
| `elem_chain` | 0.24960 | 0.23630 | 0.9467 | -5.3% | 0.0176 | true |
| `embedding.1024x64_idx32x8_f32` | 0.00895 | 0.00860 | 0.9609 | -3.9% | 0.2612 | true |
| `fused_elementwise.64x256_f32` | 0.10245 | 0.09305 | 0.9082 | -9.2% | 0.0262 | true |
| `layernorm.64x256_f32` | 0.01000 | 0.00970 | 0.9700 | -3.0% | 0.0020 | true |
| `matmul.256x256_f32` | 0.36315 | 0.40065 | 1.1033 | +10.3% | 0.0090 | true |
| `mlp_relu.32x256x512_f32` | 0.33895 | 0.32320 | 0.9535 | -4.6% | 0.0220 | true |
| `rmsnorm.64x256_f32` | 0.00730 | 0.00750 | 1.0274 | +2.7% | 0.0479 | true |
| `softmax.64x512_f32` | 0.04695 | 0.04635 | 0.9872 | -1.3% | 0.5363 | true |

## 5. Host-load and timing-noise disclosure (important)

The host was **not quiet** during the campaign, and this materially affected
small rows and Python-side baselines:

- Host process snapshots before each block show background interactive load:
  Wazi Code (~320-321 CPU-seconds cumulative), `dotnet` (34.16 -> 58.31 ->
  69.48 -> 83.95 CPU-seconds across the four block snapshots, about +49.8
  CPU-seconds during the ~40 s campaign, i.e. roughly 1.26 busy cores on a
  4-physical/8-logical-core host), `opencode-cli` (41.75 -> 43.125 CPU-s),
  Unity (~24-24.8 CPU-s) and node-gyp (~19.75 CPU-s). No user process was
  killed and campaign processes were not re-prioritized or pinned.
- Block step elapsed times: total block wall durations ~10.2 / 7.4 / 8.8 /
  10.1 s. Python child elapsed times 4.86 / 2.64 / 4.80 / 4.70 s, versus NYXO
  children mostly 1.1-2.3 s.
- Severe raw block excursions: Python MLP-ReLU legacy block medians
  42.81 / 0.49005 / 25.16 / 21.92 ms; Python MLP-ReLU UIR
  23.59 / 0.71520 / 18.54 / 32.13 ms. m12 sum_loop
  interpreter 1.12 / 1.61 / 2.25 / 1.13 ms vs m11_rebuild
  10.32 / 20.70 / 12.37 / 14.41 ms. m12 BigInt
  factorial 0.00150 / 0.00140 / 0.00150 / 0.00140 ms vs m11_rebuild
  0.00410 / 0.00460 / 0.00350 / 0.00330 ms.
- The protocol-valid classification is unchanged: every row's correctness,
  fingerprint, training and AOT checks passed (325/325), strict thresholds
  were not weakened, and no benchmark-specific shortcuts were added. The
  frozen SLOWER verdict for `m5.aig_uir.fused_elementwise.64x256_f32` stands
  even though its block medians are mixed and a pre-campaign interleaved
  probe favored m12.
- **Consequence:** 24/24 matched wins are valid only against the noisy fresh
  Python samples of this campaign, not a claim of clean absolute ratios; the
  paired `m12` vs `m11_rebuild` contrast is the reliable attribution view for
  Iteration 5 code. A quiet-host campaign with more blocks is still required
  to settle low-magnitude differences and any claimed speedups.

## 6. What Iteration 5 demonstrated and what it did not

Demonstrated in protocol evidence:
- Iteration 5 delivers broad paired speedups under identical methodology:
  **12 FASTER / 1 SLOWER / 12 NSD**, all-row geomean 1.274717, led by a 9.70x
  interpreter sum-loop speedup, 2.75x BigInt factorial speedup, ~1.4-1.5x
  layernorm/RMSNorm/attention gains, 1.14x UIR matmul, and small softmax gains.
- All correctness, parity, fingerprint, training and AOT invariants hold;
  workspace tests 626 passed / 0 failed / 0 ignored across 86 result lines;
  Protocol 12.0 audit is clean (25/25 rows valid, 325/325 checks, 11/11 global,
  9/9 protocol checks, 297/297 frozen hashes, 0 hash mismatches).
- The Protocol 11.0 BigInt factorial loss is resolved by a genuine paired
  speedup: m12 is 2.75x faster than m11_rebuild on that row, and it also
  records a strict win against the fresh Python samples. The Python reference
  median drifted from 3.50 us (Protocol 11.0) to 5.50 us under contention in
  this campaign, so the new S = 3.93 is not directly comparable to Protocol
  11.0's S = 0.75; the old LOSS remains frozen history and the paired
  contrast is the attribution evidence.
- Legacy/UIR and unfused/fused pairs stay bit-identical; no output parity
  regression from the new typed executor or wrapper optimizations.

Not demonstrated / unresolved:
- `m5.aig_uir.fused_elementwise.64x256_f32` has a strict frozen SLOWER
  verdict (S = 0.8297), and the legacy sibling plus both elem_chain rows are
  point-estimate slower (NSD). These must be resolved or confirmed by clean
  paired measurement before claiming no Iteration 5 regression.
- The host was heavily contended; MLP `S = 63.43 / 47.12` is dominated by
  Python-side excursions and is not credible as a real speedup. Most matched
  S values and several NSD contrasts remain noisy; a quiet-host fresh
  protocol is required.
- The lowest-S matched rows still needing engineering work are matmul
  legacy/UIR (S ~1.62-1.63), training step (1.83), elem_chain (2.44/2.61),
  fused_elementwise legacy (2.13) and embedding (~2.84).
- AOT end-to-end remains 6.83480 ms (NYXO-ONLY; a full subprocess launch per
  sample). Native coverage is still the scalar subset; no CUDA/GPU kernels
  are compiled or verified locally; OpenCL is not integrated into
  UIR/autograd/training/`nyxo.ai`; no PyTorch/JAX/TensorFlow/Triton/
  PEFT/framework-class comparison is available. The world-leading objective
  remains far from met.

## 7. Iteration 6 priorities (from this evidence)

1. Diagnose and close the `fused_elementwise` strict SLOWER regression and
   the elem_chain/float_loop point slowdowns: run quiet interleaved probes,
   inspect the UIR tensor-entry and typed-plan dispatch path for added
   per-call/allocation overhead, fix any real regression with parity tests,
   and re-verify under fresh versioned evidence.
2. Attack the lowest-S matched rows: GEMM/matmul legacy+UIR (S ~1.62),
   training step (1.83), elem_chain (2.44/2.61), fused_elementwise legacy
   (2.13), embedding (~2.84). Expand packed GEMM/small-matrix optimization,
   reduce tensor-entry wrapper hops, and tighten training wrappers without
   changing output bits.
3. Continue interpreter/JIT/native performance: sum_loop JIT 1.068 ms,
   float_loop JIT 1.949 ms, AOT e2e 6.835 ms; broaden native backend coverage
   beyond the scalar subset and investigate startup/allocation overheads.
4. Broaden real AI capability gaps: verifiable GPU/OpenCL integration only
   where hardware/tools exist, real framework-class comparisons only where
   ecosystems are installed, native coverage and developer tooling.
5. Run a fresh quiet-host versioned Protocol 13.0 with more ABBA blocks for
   sub-millisecond rows, freeze all Protocol 12.0 artifacts in history, and
   keep every earlier frozen artifact byte-identical.

## 8. Reproduction

```
python benchmarks/ai/compare_results_m12.py
```

The audit verifies all source hashes, all 297 frozen-history hashes, the
campaign manifest, environment/provenance consistency, raw sample arithmetic,
deterministic extras, optimizer metadata, scalar/fingerprint/training/AOT
checks, strict classification and the m12-vs-m11_rebuild code contrast.
Expected final status: `audit_ok=true`, 25/25 rows valid, 325/325 row checks
passed, 11/11 global checks, 9/9 protocol-audit checks, 297/297 frozen hashes
verified, 0 on-disk hash mismatches. `run_campaign_m12.py` is frozen with this
evidence and requires the pinned binaries at their recorded paths; do not
rerun it over the frozen `results/raw_m12` directory. Comparison artifacts
from this run: `results/comparison_m12.json` (SHA-256 `5bdcb56548042ef8d7f14812a02db679680565ab44673ec34ddf1dd8c35a706c`),
`results/comparison_m12.md` (`f016581d6e4b41cf3e05d58a58272d67531b8476c6423c4ae9b0fca759bcf66b`),
`results/methodology_audit_m12.json` (`14a7d8b28b73147c6c7853f6085f3cf0d87c3e00b1dffb1134c7d302557e414c`),
`protocol12_manifest.json` (`661d457880e05e84b2b77e680d77bfa62bbc9923b4405daebfa2d600999ce3a2`) and `PROTOCOL_12_SCORECARD.md`
(`c19e8d53186524b537c0da6ef605abbd8f99e2f335915269da05441a377e823e`). Campaign runner/script hashes:
`run_campaign_m12.py` `169ebd3e7af9f8b3a2fcbbad023d987ce3c79608099cee3d9c8a0be1b351f080`, `compare_results_m12.py`
`7e1b8e095b8bb747afb0080567bc3628c83f9490fefed69b36d8862cda8cfde6`, `results/raw_m12/campaign_run.json` `027303237f667a5cf2eecc4f9193f8a9ca1b3146e66d2f8543dc9af0bf9ec783`.
