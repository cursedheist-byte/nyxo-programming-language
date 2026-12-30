# NYXO AI Benchmark Protocol 9.0 - Paired Verification of Iteration 2 Runtime, Tensor, Training and Execution-Plan Optimizations

Status: **executed and audited (2026-12-30)** - the campaign ran to completion
with `audit_ok=true` (25/25 rows valid, 325/325 row checks passed, 0 failed) and
the results below are taken from `compare_results_m9.py` output. The JSON
specification remains authoritative.

Machine-readable specification: [`benchmark_protocol_m9.json`](benchmark_protocol_m9.json)
(SHA-256 `d2048901989b7d58cd4194b05de3401d778840b945567bab0ae4b2ed72c4296c`).
The JSON is authoritative if this narrative differs in wording.

Protocol 9.0 does **not** modify, re-run in place, or re-label any Protocol
2.5, 3.0, 4.0, 5.0, 6.0, 7.0 or 8.0 artifact. All historical protocol files,
raw blocks, manifests, scorecards, reports, frozen harness sources and frozen
scripts stay byte-identical; 157 of their SHA-256 hashes are pinned in the
Protocol 9.0 JSON (including the complete Protocol 8.0 release evidence) and
re-verified by `compare_results_m9.py` before any result is accepted.

## 1. Purpose and scope

Protocol 9.0 re-measures the inherited 25-row `m5.*` compiler / runtime /
tensor / training matrix after the Iteration 2 optimizations:

- a pass-based AVX1 fused elementwise evaluator. Leaf inputs are read
  directly from borrowed F32/F64 slices (or splatted for broadcast scalars,
  periodic broadcasts, strided broadcasts and arbitrary strided broadcasts with
  a per-element fallback), operations are lowered into a compact multi-pass
  program with register-specialized kernels selected by const generics, output
  is written through typed avx4 stores, and scalar tails call the same
  scalar math used by unfused tensor ops. The compiled fused plan is produced
  once and reused across evaluations; deep expression trees and
  unsupported dtypes/layouts/ranks keep their previous fallbacks;
- a fused `Tensor::linear` F32 forward path (`y = x @ W^T + b`) using the
  packed-panel GEMM with a cached transposed-weight packing, a fused bias
  epilogue, and uninitialized output storage, with the generic
  `matmul(x, W^T) + b` fallback for all other dtypes/layouts/shapes;
- fused single-node autograd `A::linear` (rank <= 2, with composite fallback
  for higher-rank batched inputs) and `A::mse_loss` (contiguous CPU F32 fast
  path with generic fallback), plus a dense no-momentum SGD fast path that
  preserves the exact generic branch handling;
- a dense F32 `reduce_axis` fast path with exact f64 accumulation order and
  F32 rounding, F32 embedding output through uninitialized aligned storage,
  and forward/backward borrowing of contiguous gradient tensors;
- cached UIR execution plans and AIG execution plans: `CompiledModule` is
  built once, shared through `Arc` between `Interpreter`, `JitEngine` and
  AIG-UIR execution, with a cached entry index and owned argument moves;
  `PreparedLegacyPlan` caches liveness/release metadata, input contracts and
  lowered fused expressions, borrows input/constant tensors, and invalidates
  against a graph/storage fingerprint; AIG graphs share one cached UIR module
  and compile it once.

The campaign compares three sides on the same host, rows, shapes, dtypes and
algorithms:

- `m9`: current Iteration 2 code + Protocol 9.0 `harness_m9` timing (primary);
- `m8_frozen`: preserved Protocol 8.0 release binary built at `bf57727` +
  frozen `harness_m8` timing (control);
- `python_m5`: pinned unchanged `python_baseline_m5.py` manual CPython 3.14.7 /
  NumPy 2.5.2 / OpenBLAS 0.3.34.0.0 reference (24 matched rows).

`harness_m9` runs the exact Protocol 7.0/8.0 timing code (warm-up 3, 30
measured reps, correctness/fingerprint checks outside the timed closures); its
only source changes are harness metadata (`nyx_ai_bench_m9`, `protocol_version`
9.0, harness crate path, timing-methodology text). The `m9` vs `m8_frozen`
contrast therefore isolates Iteration 2 code changes under identical timing
methodology. The Python reference is unmodified since Protocol 5.0.

## 2. Campaign design and provenance

- 4 blocks, 3 fresh processes per block = 12 child processes, ABBA order:
  - block 1: `m9 -> m8_frozen -> python_m5`
  - block 2: `python_m5 -> m8_frozen -> m9`
  - block 3: `m9 -> m8_frozen -> python_m5`
  - block 4: `python_m5 -> m8_frozen -> m9`
- 25 rows per NYXO run (`--only m5`) and 24 matched rows per Python run;
  4 blocks x 30 reps = 120 pooled per-rep samples per side per matched row.
- Raw files and logs: `benchmarks/ai/results/raw_m9/block{1..4}_{m9,m8_frozen,python_m5}.json`
  and `results/raw_m9/logs/`, plus `results/raw_m9/campaign_run.json` with
  step commands, exit codes, elapsed times, SHA-256 of every output, source
  hashes, binary hashes and host process snapshots.
- Environment: NYXO children run with `PYTHONUTF8=1` and
  `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `NYXO_NUM_THREADS`, `RUSTFLAGS`,
  `RAYON_NUM_THREADS` removed; Python child runs with `PYTHONUTF8=1`,
  `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`. Both NYXO binaries are
  release builds with `nyx_tensor_threads=8`; `m9` declares `harness_m9` /
  protocol 9.0 and `m8_frozen` declares frozen `harness_m8` / protocol 8.0.
- Preferred binaries: `E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench_m9.exe`
  (SHA-256 recorded in `results/raw_m9/campaign_run.json` and
  `protocol9_manifest.json`) and the preserved frozen `nyx_ai_bench_m8.exe`
  (SHA-256 `a9b2e873615c1da52809e696ae2db8faa283efc9193f4b610872c243102b74dd`,
  matching the binary recorded in `results/raw_m8/campaign_run.json`). The
  current workspace `nyx_ai_bench_m8.exe` release artifact is a stale
  pre-Iteration-2 build and is neither rebuilt nor used as the control; the
  frozen backup is the control and its hash is verified before and after the
  campaign.

## 3. Validation and classification rules

`compare_results_m9.py` re-reads all 12 raw block files and `campaign_run.json`
and enforces:

- all pinned frozen-history hashes match; Protocols 2.5/3.0/4.0/5.0/6.0/7.0/8.0
  protocol files and Protocol 6.0/7.0/8.0 artifacts are unchanged and present;
- campaign manifest: `ok=true`, 4 blocks, 12 steps in declared ABBA order,
  all exit 0, written, SHA-256 matching raw files, current source hashes and
  distinct binary hashes for `m9` and `m8_frozen`;
- row sets and order match the protocol (25 NYXO rows, 24 Python rows), no
  duplicates; per-block arithmetic (`total_ms`, median `per_iter_ms`, `rate`,
  `flops_per_iter`, `gflops`), sample counts (30), warm-up (3), finite
  positive samples and recomputed `describe_samples` statistics;
- deterministic fields/extras constant across blocks and sides; scalar
  results exact against the Python reference; numeric fingerprints constant
  across blocks, within tolerance `2e-4*max(1,|a|,|b|)+1e-5` against the
  reference on both NYXO sides and agreeing between `m9` and `m8_frozen`;
  pair parity bit-identical for `elem_chain` unfused/fused and all 8 AIG
  legacy/UIR pairs on both NYXO sides; training parameter count `4160`,
  decreasing losses matching the reference within 1e-4; AOT self-check
  (`result_value=20000100000`, subprocess, instructions >= 1, no fingerprint);
  metadata contracts and throughput-ratio consistency.

Against the pinned Python reference the strict Protocol 3.0/5.0/6.0/7.0/8.0
rules are unchanged:

- `NYXO WIN` iff `S > 1` and bootstrap 95% CI low(S) > 1 and Mann-Whitney
  `p < 0.01`;
- `NYXO LOSS` iff `S < 1` and bootstrap 95% CI high(S) < 1 and `p < 0.01`;
- `STATISTICAL TIE` otherwise (ties are never promoted to wins);
- `NYXO-ONLY` for rows with `reference_available=false` (never win/loss);
- `INVALID` if any validation/correctness check fails.

The Iteration 2 code-change contrast `m9_vs_m8_frozen` uses
`S = T_m8_frozen / T_m9` with the same seeded bootstrap and Mann-Whitney
threshold, reported as `FASTER` / `SLOWER` / `NO SIGNIFICANT DIFFERENCE`.
It and NYXO-internal pair timing deltas are engineering attribution only and
are never counted as matched verdicts.

## 4. Audited results

**Campaign execution and integrity (2026-12-30).** `run_campaign_m9.py` ran the
12 sequential child processes (4 blocks x 3 sides) from
`2026-12-30T10:30:51Z` to `2026-12-30T10:31:21Z`; all 12 exited 0 and every raw
file hash matched `campaign_run.json` (`ok=true`). The measured `m9` binary
`E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench_m9.exe` had SHA-256
`a817288b820449aaa2d9f83ea6e64362d9470740a5326167dd97e56973b00904`
(5,143,371 bytes) and the frozen `m8_frozen` control had SHA-256
`a9b2e873615c1da52809e696ae2db8faa283efc9193f4b610872c243102b74dd`
(4,619,841 bytes); the hashes differ and both were unchanged around the
campaign (the frozen `nyx_ai_bench_m7.exe` hash
`d0ad90e0f0914f871abdde6cfe1a22dd585052321e108894058ff1852c956a14` was also
unchanged). `compare_results_m9.py` reported `audit_ok=true`: all 157 pinned
frozen-history hashes match, 9/9 protocol audit checks pass, 11/11 global
checks pass, all 25 rows verify (325/325 row checks, 0 failed), and there are
no on-disk hash mismatches. Artifacts: `results/raw_m9/`,
`results/comparison_m9.{json,md}`, `results/methodology_audit_m9.json`,
`protocol9_manifest.json`, `PROTOCOL_9_SCORECARD.md`.

**Primary verdicts (`m9` vs pinned Python manual NumPy reference).** 24 matched
rows: **24 NYXO WIN, 0 LOSS, 0 TIE**, 1 NYXO-ONLY, 0 INVALID; matched geomean
S = **3.265013** (n=24). By tier: runtime 5/5 WIN geomean S=1.925628; native
2/2 WIN geomean S=13.652596; end-to-end 1 WIN + 1 NYXO-ONLY (S=1.872667 for
the matched row); integrated 16/16 WIN geomean S=3.334017, all fingerprints
validated and legacy/UIR pair outputs bit-identical.

**Control (`m8_frozen` vs pinned Python manual NumPy reference).** 19 WIN,
2 LOSS (both MLP-ReLU rows), 3 STATISTICAL TIE (`training`,
`aig_legacy.matmul`, `aig_uir.embedding`), 1 NYXO-ONLY; matched geomean
S = 1.990735 (n=24).

**Iteration 2 code-change contrast (`m9` vs `m8_frozen`, same timing
methodology, S = T_m8_frozen / T_m9 > 1 means m9 faster).** FASTER=20,
SLOWER=0, NO SIGNIFICANT DIFFERENCE=5, INVALID=0; all-row internal geomean
S = **1.607503** (n=25). Faster rows by tier: runtime 3, native 1, end-to-end
1, integrated 15. NSD rows: interpreter sum loop (S=1.018), JIT sum loop
(S=0.994), AOT sum loop (S=0.993), BigInt factorial interpreter (S=1.362, no
significant difference at the strict test), UIR softmax (S=1.886). This
contrast is engineering attribution only and is not counted as a matched
verdict.

| Row | Tier | m9 ms | Python ms | S (m9) | m9 verdict | m9 vs m8_frozen |
|---|---|---:|---:|---:|---|---|
| `m5.uir.scalar.sum_loop.interpreter` | runtime | 10.63325 | 16.90650 | 1.5900 | NYXO WIN | NSD (1.018) |
| `m5.uir.scalar.sum_loop.jit` | native | 1.04200 | 16.89540 | 16.2144 | NYXO WIN | NSD (0.994) |
| `m5.uir.scalar.sum_loop.aot` | end-to-end | 5.81670 | - | - | NYXO-ONLY | NSD (0.993) |
| `m5.uir.bigint.factorial50.interpreter` | runtime | 0.00290 | 0.00580 | 2.0000 | NYXO WIN | NSD (1.362) |
| `m5.uir.scalar.float_loop.jit` | native | 1.62910 | 18.72740 | 11.4955 | NYXO WIN | FASTER (1.014) |
| `m5.uir.cross_domain.scalar_tensor_mix` | runtime | 0.00370 | 0.00800 | 2.1622 | NYXO WIN | FASTER (1.351) |
| `m5.uir.tensor.elem_chain.unfused` | runtime | 0.50665 | 0.59525 | 1.1749 | NYXO WIN | FASTER (1.048) |
| `m5.uir.tensor.elem_chain.fused` | runtime | 0.17485 | 0.57310 | 3.2777 | NYXO WIN | FASTER (1.219) |
| `m5.train.linear_mse_step.b32x64_f32` | end-to-end | 0.04555 | 0.08530 | 1.8727 | NYXO WIN | FASTER (1.728) |
| `m5.aig_legacy.matmul.256x256_f32` | integrated | 0.20520 | 0.40590 | 1.9781 | NYXO WIN | FASTER (1.668) |
| `m5.aig_uir.matmul.256x256_f32` | integrated | 0.20785 | 0.59210 | 2.8487 | NYXO WIN | FASTER (1.918) |
| `m5.aig_legacy.softmax.64x512_f32` | integrated | 0.06175 | 0.40025 | 6.4818 | NYXO WIN | FASTER (2.036) |
| `m5.aig_uir.softmax.64x512_f32` | integrated | 0.06880 | 0.42720 | 6.2093 | NYXO WIN | NSD (1.886) |
| `m5.aig_legacy.layernorm.64x256_f32` | integrated | 0.01625 | 0.19490 | 11.9938 | NYXO WIN | FASTER (1.665) |
| `m5.aig_uir.layernorm.64x256_f32` | integrated | 0.01710 | 0.15110 | 8.8363 | NYXO WIN | FASTER (1.789) |
| `m5.aig_legacy.rmsnorm.64x256_f32` | integrated | 0.01180 | 0.06895 | 5.8432 | NYXO WIN | FASTER (1.648) |
| `m5.aig_uir.rmsnorm.64x256_f32` | integrated | 0.01280 | 0.06280 | 4.9062 | NYXO WIN | FASTER (1.805) |
| `m5.aig_legacy.mlp_relu.32x256x512_f32` | integrated | 0.23490 | 0.50215 | 2.1377 | NYXO WIN | FASTER (5.481) |
| `m5.aig_uir.mlp_relu.32x256x512_f32` | integrated | 0.20630 | 0.49265 | 2.3880 | NYXO WIN | FASTER (7.120) |
| `m5.aig_legacy.embedding.1024x64_idx32x8_f32` | integrated | 0.00725 | 0.01530 | 2.1103 | NYXO WIN | FASTER (1.572) |
| `m5.aig_uir.embedding.1024x64_idx32x8_f32` | integrated | 0.00710 | 0.01490 | 2.0986 | NYXO WIN | FASTER (1.852) |
| `m5.aig_legacy.attention_single_head.64x64_f32` | integrated | 0.07290 | 0.16425 | 2.2531 | NYXO WIN | FASTER (1.388) |
| `m5.aig_uir.attention_single_head.64x64_f32` | integrated | 0.07110 | 0.15810 | 2.2236 | NYXO WIN | FASTER (1.217) |
| `m5.aig_legacy.fused_elementwise.64x256_f32` | integrated | 0.10895 | 0.19240 | 1.7659 | NYXO WIN | FASTER (1.291) |
| `m5.aig_uir.fused_elementwise.64x256_f32` | integrated | 0.11165 | 0.18880 | 1.6910 | NYXO WIN | FASTER (1.276) |

**Key Iteration 2 deltas (from the m9 vs m8_frozen contrast and internal
pairs).** The training step improved from 0.07870 ms (m8_frozen, statistical
tie vs Python) to 0.04555 ms (S=1.8727 vs Python; 1.728x faster than
m8_frozen). The AIG MLP-ReLU rows moved from legacy losses (m8_frozen: MLP
legacy and UIR were the only two losses) to decisive wins: legacy 1.28755 ->
0.23490 ms (5.481x) and UIR 1.46890 -> 0.20630 ms (7.120x), with bit-identical
legacy/UIR output fingerprints. The UIR fused elementwise chain evaluator
brought fused `elem_chain` to 0.17485 ms (S=3.2777; UIR 65.49% faster than
unfused legacy chain, p=0) and `fused_elementwise` legacy/UIR to 0.10895 /
0.11165 ms. Embedding improved to 0.00725 / 0.00710 ms. Other large contrast
gains (1.29x-2.04x) come from the cached execution plans and fused AIG op
paths. Remaining NYXO-internal gaps at m9 are small: UIR is still 1.3% slower
than legacy on `matmul` (0.20785 vs 0.20520 ms), 5.2% on `layernorm`, 8.5% on
`rmsnorm`, 11.4% on `softmax` and 2.5% on `fused_elementwise` (p=0.247, not
significant); UIR is 2.1% faster on `embedding`, 2.5% faster on attention and
12.2% faster on MLP-ReLU (p=0.178, not significant). All legacy/UIR pairs have
bit-identical fingerprints.

**Artifacts and hash note.** The control is the preserved frozen backup
`nyx_ai_bench_m8_frozen_backup.exe`; its hash matches the binary recorded in
`results/raw_m8/campaign_run.json`. The current workspace
`nyx_ai_bench_m8.exe` release artifact is a stale pre-Iteration-2 build; it was
neither rebuilt nor used as the control, and the hash discrepancy is disclosed
and recorded in `protocol9_manifest.json`. `AI_BENCHMARK_PROTOCOL_9.md` itself
is a narrative companion and is not part of the hashed campaign specification.

## 5. Limitations and honest interpretation

- The external reference is manual CPython/NumPy, not PyTorch/JAX/TensorFlow/
  CUDA; PyTorch, TensorFlow, JAX, Triton, PEFT and related frameworks are not
  installed and no framework-class comparison is claimed.
- The host is a shared Windows workstation with active interactive load and no
  CPU pinning/priority elevation; microsecond-scale AIG rows are noise
  sensitive and ABBA repetition/nonparametric tests do not remove load noise.
- No GPU row exists in Protocol 9.0; CUDA is unavailable and the OpenCL 1.1
  F32 inference subset is not part of this campaign. No CUDA kernel was
  compiled or verified on this host.
- The pinned Python reference's internal `assert out.size == numel` constant
  overhead inside the timed callable on AIG rows is disclosed and unchanged
  since Protocol 5.0.
- Iteration 2 code changes are uncommitted at campaign time; source hashes of
  all campaign-relevant files are recorded in `results/raw_m9/campaign_run.json`
  and re-checked by the comparator.

## 6. Reproduction

```powershell
$env:CARGO_TARGET_DIR='E:\nyxo-target'
cargo build --release --offline -j 1 -p nyx_ai_bench_m9
$env:PYTHONUTF8='1'
python benchmarks\ai\run_campaign_m9.py --raw-dir benchmarks\ai\results\raw_m9
python benchmarks\ai\compare_results_m9.py
```

Do not run Protocol 8.0 or earlier frozen scripts in place. New iterations
must use new versioned protocol files, harness crates, raw directories and
output names while preserving all existing evidence.
