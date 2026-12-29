# NYXO AI Benchmark Protocol 6.0 - Project Eternity Post-Optimization Verification

Status: **frozen for the Project Eternity campaign** (2026-12-29).
Machine-readable specification: [`benchmark_protocol_m6.json`](benchmark_protocol_m6.json)
(SHA-256 `30e56e5fe1ac0f47d417ba0f5f6f7a3a80e8247dc27f7e1ddc2422c8e160ea79`, 136,525 B).

Protocol 6.0 is a new, versioned benchmark protocol. It does **not** modify,
re-run in place, or re-label any Protocol 2.5, 3.0, 4.0 or 5.0 artifact. All
historical protocol files, raw blocks, manifests, scorecards and reports stay
byte-identical. This document narrates the frozen machine-readable protocol
and the resulting audit; the JSON is authoritative if wording differs.

## 1. Purpose and scope

Protocol 6.0 re-measures the 25-row compiler/runtime/tensor/training matrix
defined by Protocol 5.0 after the Project Eternity performance fixes
(commit `0894692`, based on `e0919d7`):

- borrowed contiguous F64 tensor slices (`Tensor::as_f64_slice` /
  `as_f64_slice_mut`) and direct F64 scalar/unary tensor kernels;
- a tiled vector-slot evaluator for fused elementwise expressions
  (`nyx_uir::eval::eval_fused`) replacing per-element recursive tree evaluation;
- a cost-aware fusion rule that declines to fuse chains whose leaf inputs need
  multi-dimensional broadcasting, while keeping scalar-broadcast fusion;
- a reusable phi buffer in the UIR interpreter replacing per-back-edge
  `HashMap` allocation.

The 25 workload IDs (`m5.*`) and row definitions are inherited unchanged from
Protocol 5.0 so every row can be compared directly with the frozen Mission 5
results. The `m5.` prefix is a stable workload identifier, not a claim that
Protocol 6.0 is Mission 5.

## 2. Historical protocols (immutable)

| Protocol | File | SHA-256 |
|---|---|---|
| 2.5 | `benchmarks/ai/benchmark_protocol.json` | `ebcefe0ab359b0ecd471f6711e53ddcd2baafbefeb18f8a7aaf7e0488df88b7e` |
| 3.0 | `benchmarks/ai/benchmark_protocol_m3.json` | `572005a9f816c3d51a58b6fc037dc71bafaa146035d34a703f92fccc454bd68c` |
| 4.0 | `benchmarks/ai/benchmark_protocol_m4.json` | `559eec70775c6b7669e768dd0a38c58d06c0329142376c5c08d3f503facf7f40` |
| 5.0 | `benchmarks/ai/benchmark_protocol_m5.json` | `9b7fa42722656cf57326f130d8134bdc2d820a79897d96bcb68f6036427db18e` |

Protocol 5.0 narrative protocol SHA-256:
`9707bde294e22380119e1c01a009ec928950689b55bd258e0f2078b302a3bcca`.
The comparator verifies the historical protocol file hashes and the presence of
Protocol 5.0 comparison, audit, manifest and scorecard artifacts. The frozen
Protocol 5.0 outputs are:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `results/comparison_m5.json` | 205,734 | `ffe43df41d1e3a0332fcb198516eb00680a5b76f44001c3dc3c3fedf319b3bbb` |
| `results/comparison_m5.md` | 14,785 | `ecee12d6f3bb1cc27e6a90dcd44d0b61dbfed96fca7e9b5acc1baf6ec9c1d8e3` |
| `results/methodology_audit_m5.json` | 17,286 | `691cacd44802552e6d6705410e2e9ef1ed50ac672f6546657c1e3386f80ee0b8` |
| `mission5_manifest.json` | 463,837 | `665e455cdd499687951a3f9cde131c1f1fa8147d5a1a521c484025abed333701` |
| `MISSION_5_SCORECARD.md` | 15,641 | `ada9a0ca03fbca716423324932127bc1847620395b7dc1386fd922cec277dd68` |

## 3. Rows, tiers and domains

The 25 rows are exactly those of Protocol 5.0: 24 matched comparisons and 1
NYXO-ONLY standalone AOT process-launch row.

| Tier | Rows | Workloads |
|---|---:|---|
| native | 2 | UIR tiered x86-64 JIT scalar sum loop and float loop |
| runtime | 5 | UIR scalar interpreter sum loop, BigInt factorial-50 interpreter, cross-domain scalar+tensor mix, elementwise chain unfused and fused |
| integrated | 16 | 8 tensor graph workloads on the legacy `nyx_aig` executor and the AIG->UIR lowered path: matmul 256x256, softmax 64x512, LayerNorm 64x256, RMSNorm 64x256, two-layer ReLU MLP 32x256x512, embedding 1024x64 with 32x8 indices, single-head attention 64x64, fused elementwise 64x256 (all F32) |
| end-to-end | 2 | standalone MASM/COFF UIR AOT executable (NYXO-ONLY) and full Linear+MSE+SGD training step (4160 parameters, 32x64 F32) |

Domains: `G_unified_compiler_runtime` (8 rows, 7 matched + 1 NYXO-ONLY),
`B_machine_learning_training` (1 row), `A_numerical_computing` (16 rows).
Verdicts are computed and summarized per row, separately by tier and domain.
No pooled cross-tier score is produced. The 9 NYXO-internal pairs (8 AIG
legacy-vs-UIR plus elem_chain unfused-vs-fused) are supplementary timing
deltas only and never counted as wins or losses.

## 4. Hardware, software and reference attribution

Reference host (unchanged from Protocol 5.0): Windows 10 Pro 10.0.19045
x86_64; Intel Core i7-3770 4 cores / 8 logical CPUs, AVX1 only (no AVX2/FMA),
17,133,076,480 B RAM; GeForce GT 730, OpenCL 1.1 only, CUDA 2.1 unusable and
not compiled; no C/C++ compiler; rustc/cargo 1.101.0, target
`x86_64-pc-windows-gnu`, release profile `opt-level=3`, `lto="thin"`,
`codegen-units=1`; MASM `ml64` + GNU `ld` + MinGW-w64 CRT.

External references are executed directly through the **pinned Protocol 5.0
generator** `benchmarks/ai/python_baseline_m5.py` (CPython 3.14.7, NumPy
2.5.2, OpenBLAS 0.3.34) inside each Protocol 6.0 block. The reference suite
therefore still declares `python_m5_baseline` / protocol `5.0` in raw data;
that is intentional pinning, not a protocol version mismatch. PyTorch,
TensorFlow, JAX, PEFT, Transformers, FAISS, hnswlib, LangChain, llama.cpp and
CUDA are not installed; no external DL framework result is claimed. The
strongest executable references available offline are manual CPython/NumPy
implementations.

Build commands:

```powershell
$env:CARGO_TARGET_DIR='E:/nyxo-target'
cargo build --release --offline -p nyx_ai_bench -j 1
python benchmarks/ai/run_campaign_m6.py --harness E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench.exe
python benchmarks/ai/compare_results_m6.py
```

Release harness SHA-256:
`8ad67a85fcda921ca1f0ba59c4340b7e4e152c4260f9bc8b2986570c184636a5`
(4,491,787 B). The harness reports `nyx_ai_bench 0.1.0`, suite
`nyxo_ai_bench`, release profile, 8 tensor threads; child environment removes
`NYXO_NUM_THREADS`, `RUSTFLAGS`, `RAYON_NUM_THREADS`, `OPENBLAS_NUM_THREADS`
and `OMP_NUM_THREADS` for NYXO, and sets `PYTHONUTF8=1`,
`OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8` for the Python reference.

## 5. Campaign design and statistics

- 4 ABBA blocks: NYXO -> Python, Python -> NYXO, NYXO -> Python,
  Python -> NYXO (8 process steps total).
- Each run: 3 unmeasured warm-ups + 30 measured repetitions per row, each
  timed individually; raw samples retained.
- Pooled: 120 samples per side per matched row (4 blocks x 30 reps).
- Primary location: pooled median. 95% median CI by order statistics; seeded
  percentile bootstrap 95% CI for `S = median(T_ref*) / median(T_NYXO*)`
  (2,000 resamples per side, seed from SHA-256(row id)).
- Strict verdict rules (unchanged from Protocol 5.0):
  - `NYXO WIN` iff `S > 1`, bootstrap CI low `> 1`, Mann-Whitney `p < 0.01`;
  - `NYXO LOSS` iff `S < 1`, bootstrap CI high `< 1`, Mann-Whitney `p < 0.01`;
  - `STATISTICAL TIE` otherwise (ties are never wins);
  - `NYXO-ONLY` when no external reference exists (never a win/loss);
  - `INVALID` if any validation/correctness check fails.
- Correctness: output fingerprints/tolerances, scalar results, training
  parameters/loss, JIT/AOT metadata, fusion metadata and NYXO-internal pair
  fingerprint parity must all pass before timing is eligible.

Raw campaign record: `results/raw_m6/campaign_run.json`, started
`2026-12-29T17:35:49Z`, finished `2026-12-29T17:36:22Z`, 8/8 steps exit 0.

**Campaign rerun disclosure.** One earlier complete Protocol 6.0 campaign was
executed and superseded before freezing: it showed the same reference-side MLP
anomaly (reference block medians up to ~32 ms) and concurrent desktop/browser
processes were observed consuming CPU. The frozen `raw_m6/` directory is the
second complete ABBA campaign, run with the same binaries and scripts after
the reference MLP behavior had been manually probed. All rows and all verdicts
from the frozen campaign are reported below without row-level selection.
Shared-host noise remains visible in the frozen campaign as well (section 8).

## 6. Frozen results

Official audit: **25/25 rows valid, 307/307 row checks, 9/9 global checks, 9/9
protocol audit checks, `audit_ok=true`, 0 INVALID**.

Strict verdicts (24 matched rows): **6 NYXO WIN / 12 NYXO LOSS / 6 STATISTICAL
TIE**, plus **1 NYXO-ONLY**.

| Tier | Matched | WIN | LOSS | TIE | NYXO-ONLY | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---|
| runtime | 5 | 1 | 4 | 0 | 0 | 0.548002 (5) |
| native | 2 | 2 | 0 | 0 | 0 | 14.278561 (2) |
| end-to-end | 1 | 0 | 0 | 1 | 1 | 1.062716 (1) |
| integrated | 16 | 3 | 8 | 5 | 0 | 0.718364 (16) |

| Domain | Matched | WIN | LOSS | TIE | NYXO-ONLY | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---|
| G unified compiler/runtime | 7 | 3 | 4 | 0 | 1 | 1.390995 (7) |
| B machine learning training | 1 | 0 | 0 | 1 | 0 | 1.062716 (1) |
| A numerical computing | 16 | 3 | 8 | 5 | 0 | 0.718364 (16) |

| Row | Verdict | T_NYXO ms | T_ref ms | S |
|---|---|---:|---:|---:|
| m5.uir.scalar.sum_loop.interpreter | NYXO LOSS | 51.238 | 20.82185 | 0.4064 |
| m5.uir.scalar.sum_loop.jit | NYXO WIN | 1.13405 | 19.7995 | 17.4591 |
| m5.uir.scalar.sum_loop.aot | NYXO-ONLY | 6.2666 | - | - |
| m5.uir.bigint.factorial50.interpreter | NYXO LOSS | 0.0266 | 0.0062 | 0.2331 |
| m5.uir.scalar.float_loop.jit | NYXO WIN | 1.67865 | 19.6023 | 11.6774 |
| m5.uir.cross_domain.scalar_tensor_mix | NYXO WIN | 0.00635 | 0.0099 | 1.5591 |
| m5.uir.tensor.elem_chain.unfused | NYXO LOSS | 1.6774 | 0.8101 | 0.4830 |
| m5.uir.tensor.elem_chain.fused | NYXO LOSS | 1.2119 | 0.8398 | 0.6930 |
| m5.train.linear_mse_step.b32x64_f32 | STATISTICAL TIE | 0.1156 | 0.12285 | 1.0627 |
| m5.aig_legacy.matmul.256x256_f32 | NYXO LOSS | 0.7836 | 0.5266 | 0.6721 |
| m5.aig_uir.matmul.256x256_f32 | NYXO LOSS | 1.1489 | 0.6741 | 0.5867 |
| m5.aig_legacy.softmax.64x512_f32 | STATISTICAL TIE | 0.6391 | 0.6993 | 1.0941 |
| m5.aig_uir.softmax.64x512_f32 | STATISTICAL TIE | 0.6425 | 0.6037 | 0.9395 |
| m5.aig_legacy.layernorm.64x256_f32 | STATISTICAL TIE | 0.18335 | 0.2040 | 1.1126 |
| m5.aig_uir.layernorm.64x256_f32 | NYXO WIN | 0.19525 | 0.22705 | 1.1629 |
| m5.aig_legacy.rmsnorm.64x256_f32 | NYXO LOSS | 0.1772 | 0.0941 | 0.5312 |
| m5.aig_uir.rmsnorm.64x256_f32 | NYXO LOSS | 0.1868 | 0.0883 | 0.4730 |
| m5.aig_legacy.mlp_relu.32x256x512_f32 | NYXO WIN* | 2.3670 | 14.6209 | 6.1770 |
| m5.aig_uir.mlp_relu.32x256x512_f32 | NYXO WIN* | 1.9595 | 7.2210 | 3.6850 |
| m5.aig_legacy.embedding.1024x64_idx32x8_f32 | NYXO LOSS | 0.1124 | 0.0236 | 0.2100 |
| m5.aig_uir.embedding.1024x64_idx32x8_f32 | NYXO LOSS | 0.1168 | 0.0233 | 0.1995 |
| m5.aig_legacy.attention_single_head.64x64_f32 | STATISTICAL TIE | 0.2627 | 0.2485 | 0.9461 |
| m5.aig_uir.attention_single_head.64x64_f32 | STATISTICAL TIE | 0.2693 | 0.2297 | 0.8528 |
| m5.aig_legacy.fused_elementwise.64x256_f32 | NYXO LOSS | 2.2643 | 0.3800 | 0.1678 |
| m5.aig_uir.fused_elementwise.64x256_f32 | NYXO LOSS | 0.8966 | 0.2651 | 0.2957 |

`*` MLP rows are contaminated by a reference-side timing anomaly; see
section 8.

### Optimized rows vs frozen Protocol 5.0

| Row | Protocol 5.0 T_NYXO / S | Protocol 6.0 T_NYXO / S |
|---|---|---|
| sum_loop.interpreter | 84.1705 ms / 0.2056 | 51.238 ms / 0.4064 |
| bigint.factorial50.interpreter | 0.03405 ms / 0.2173 | 0.0266 ms / 0.2331 |
| elem_chain.unfused | 2.4134 ms / 0.2287 | 1.6774 ms / 0.4830 |
| elem_chain.fused | 3.2748 ms / 0.1671 | 1.2119 ms / 0.6930 |

The elem_chain fused/unfused NYXO-internal pair reversed from **+35.69%
slower** with fusion in Protocol 5.0 to **-27.75% faster** with fusion in
Protocol 6.0 (`candidate_over_baseline_time_ratio = 0.722487`,
Mann-Whitney p = 0.0, bit-identical fingerprints). Unfused and fused
`elem_chain` still lose to NumPy.

## 7. Outputs and verification

`compare_results_m6.py` writes only new Protocol 6.0 outputs under
`benchmarks/ai/`:

- `results/raw_m6/` (8 raw block files + 8 logs + `campaign_run.json`)
- `results/comparison_m6.json`, `results/comparison_m6.md`
- `results/methodology_audit_m6.json`
- `mission6_manifest.json`
- `MISSION_6_SCORECARD.md`

It verifies recomputed arithmetic/statistics, record hashes, campaign source
hashes, harness binary hash, Protocol 2.5/3.0/4.0/5.0 protocol file hashes,
row-level determinism and correctness checks, and exits non-zero on any
failure. `methodology_audit_m6.json` cannot contain its own hash; the other
output artifacts are re-read from disk and hash-checked after writing.

## 8. Known contamination and honest interpretation

1. **Python reference MLP anomaly.** The pinned NumPy MLP reference
   (`x @ w1 + b1`, ReLU, `@ w2 + b2`) produced bimodal timings during the
   Protocol 6.0 campaign (roughly 0.6 ms fast samples mixed with 15-30 ms slow
   samples), yielding reference medians of 5-32 ms vs 0.42-0.79 ms in
   Protocol 5.0. A manual re-execution immediately after the campaign showed
   the same bimodal pattern (`m5.aig_legacy.mlp_relu` 12.29 ms median, raw
   samples 0.60-38.66 ms; `m5.aig_uir.mlp_relu` 14.97 ms median, raw samples
   0.60-39.26 ms). This is a shared-host OpenBLAS thread-scheduling artifact,
   not a NYXO speedup: no changed NYXO code path participates in those MLP
   graph rows. The strict Protocol 6.0 verdicts therefore report two MLP
   `NYXO WIN`s, but **these two wins must not be cited as NYXO performance
   wins**; the defensible reading is the Protocol 5.0 result (MLP losses).
2. **Unchanged rows moved between campaigns.** Several F32 AIG rows and the
   training row whose code did not change also shifted between Protocol 5.0
   and 6.0 (some losses became ties; softmax moved to ties). On a shared
   4-core host with browser/desktop load, only same-campaign interleaved
   verdicts and large repeated effects should be trusted; cross-campaign
   deltas on touched rows are consistent in direction and magnitude but are
   not a controlled single-process A/B.
3. **Wins that remain substantiated.** `sum_loop.jit` and `float_loop.jit`
   (10-17x over CPython), `cross_domain.scalar_tensor_mix`, and
   `layernorm.64x256_f32` (UIR path) pass the strict rule in this campaign;
   their magnitudes are near Protocol 5.0 except where the reference itself
   moved. `sum_loop.jit` and `float_loop.jit` were wins in both campaigns with
   large margins.
4. **Losses are real and disclosed**: the scalar/BigInt interpreters and both
   `elem_chain` rows still lose to CPython/NumPy, 8 integrated rows lose, and
   the 9 supplementary NYXO-internal pairs are mixed: the UIR/fused side is
   faster on 3 pairs (`elem_chain` -27.75%, `fused_elementwise` -60.40%,
   `mlp_relu` -17.21%) and slower on 6 (matmul +46.62%, embedding +3.92%,
   attention +2.53%, LayerNorm +6.49%, RMSNorm +5.45%, softmax +0.53%). No GPU
   or CUDA claims are made.

## 9. Not changed

Protocol 2.5, 3.0, 4.0 and 5.0 raw data, protocols, comparisons, manifests,
scorecards, audit files and historical reports are untouched. The frozen
`release/nyxo.exe` (14,569,919 B, SHA-256
`ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13`) is
untouched. UIR tensor execution remains CPU-only; CUDA is not compiled; C AOT
remains unavailable (no C compiler); Protocol 6.0 does not add rows or claim
native coverage for BigInt, tensors, containers, classes, exceptions or I/O.
