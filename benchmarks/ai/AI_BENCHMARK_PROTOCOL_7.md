# NYXO AI Benchmark Protocol 7.0 - Unified Execution and Timing-Methodology Control Verification

Status: **frozen post-campaign narrative (2026-12-30)**. Sections 1-5 and 7-9
were written before the campaign; sections 6 and 8 now record the audited
results and interpretation. The machine-readable protocol, raw blocks, runner,
comparator and harness sources remain frozen and hash-verified.
Machine-readable specification: [`benchmark_protocol_m7.json`](benchmark_protocol_m7.json)
(SHA-256 `9c172ea3add5b5ebdf1830e8fac5c1e93fbbb0e7e69588ea54fba11711c6e1ac`,
151,537 B).

Protocol 7.0 is a new, versioned benchmark protocol. It does **not** modify,
re-run in place, or re-label any Protocol 2.5, 3.0, 4.0, 5.0 or 6.0 artifact.
All historical protocol files, raw blocks, manifests, scorecards and reports
stay byte-identical; their SHA-256 hashes are pinned in the Protocol 7.0 JSON
and re-verified by the comparator before any result is accepted. The JSON is
authoritative if this narrative differs in wording.

## 1. Purpose and scope

Protocol 7.0 re-measures the 25-row `m5.*` compiler/runtime/tensor/training
matrix after the Mission 7 execution-unification and SIMD work in the current
working tree:

- runtime-dispatched AVX1 (with scalar fallback) `vecmath` kernels for the
  shared fused elementwise evaluator and for direct F64 tensor math ops
  (`exp`, `tanh`, `sigmoid`, `silu`), making unfused and fused F64 chains
  bit-identical;
- a unified `nyx_uir::eval::eval_fused` evaluator with borrowed contiguous
  `F32`/`F64` input leaves (no whole-tensor `F64` copies for `F32` inputs),
  broadcast validation before fallback materialization, thread-local scratch
  reuse, and direct `F32`/`F64` outputs; the legacy `nyx_aig` fused
  elementwise path delegates to the same evaluator;
- cached input specs/execution statistics on `CompiledGraph` and borrowed
  tensor operands in the UIR interpreter;
- AVX1 row kernels for `F32` softmax exp/sum, LayerNorm and RMSNorm in
  `nyx_tensor::cpu`, and native-storage index borrowing for the `F32`
  embedding fast path.

Because the Protocol 6.0 harness timed some correctness/result-extraction
work inside its per-repetition closures, Protocol 7.0 also introduces a
**new timing methodology** (`benchmarks/ai/harness_m7/`). To measure code and
methodology effects separately rather than conflating them, Protocol 7.0 uses
a five-side design with a full 2x2 control:

| Side | Code | Timing harness | Role |
|---|---|---|---|
| `m7` | current new code | `harness_m7` (Protocol 7.0) | primary candidate |
| `oldmethod` | current new code | frozen Protocol 6.0 harness rebuilt against current crates | methodology control on new code |
| `m6_frozen` | baseline commit `bc0b1dc` | preserved Protocol 6.0 release binary | old-code / old-method baseline |
| `m7_baseline` | pristine `bc0b1dc` git archive | `harness_m7` | old-code / new-method control |
| `python_m5` | pinned unchanged `python_baseline_m5.py` | unchanged | external direct reference |

The 25 workload IDs (`m5.*`) and row definitions are inherited unchanged from
Protocol 5.0/6.0 so every row remains directly comparable with the frozen
Mission 5/6 results. The `m5.` prefix is a stable workload identifier, not a
claim that Protocol 7.0 is Mission 5.

## 2. Historical protocols (immutable)

| Protocol | File | SHA-256 |
|---|---|---|
| 2.5 | `benchmarks/ai/benchmark_protocol.json` | `ebcefe0ab359b0ecd471f6711e53ddcd2baafbefeb18f8a7aaf7e0488df88b7e` |
| 3.0 | `benchmarks/ai/benchmark_protocol_m3.json` | `572005a9f816c3d51a58b6fc037dc71bafaa146035d34a703f92fccc454bd68c` |
| 4.0 | `benchmarks/ai/benchmark_protocol_m4.json` | `559eec70775c6b7669e768dd0a38c58d06c0329142376c5c08d3f503facf7f40` |
| 5.0 | `benchmarks/ai/benchmark_protocol_m5.json` | `9b7fa42722656cf57326f130d8134bdc2d820a79897d96bcb68f6036427db18e` |
| 6.0 | `benchmarks/ai/benchmark_protocol_m6.json` | `30e56e5fe1ac0f47d417ba0f5f6f7a3a80e8247dc27f7e1ddc2422c8e160ea79` |

The comparator re-verifies all pinned historical protocol files and preserves
the frozen Protocol 6.0 harness sources, comparator, runner, raw block files,
comparison outputs, manifest, scorecard and narrative exactly as recorded in
`frozen_history_hashes` (46 pinned file hashes).

## 3. Rows, tiers and domains

The 25 rows are exactly those of Protocol 5.0/6.0: 24 matched comparisons and
1 NYXO-ONLY standalone AOT process-launch row.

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
legacy-vs-UIR plus `elem_chain` unfused-vs-fused) are supplementary timing
deltas only and are never counted as wins or losses.

## 4. Hardware, software and reference attribution

Reference host (same machine as Protocol 6.0): Windows 10 Pro 10.0.19045
x86_64; Intel Core i7-3770 4 cores / 8 logical CPUs, AVX1 only (no AVX2/FMA);
17,133,076,480 B RAM; GeForce GT 730 (OpenCL 1.1 CUDA 9.1, 2 compute units,
4096 MiB), CUDA toolkit unavailable and no CUDA kernels compiled; no C/C++
compiler; rustc/cargo 1.101.0, target `x86_64-pc-windows-gnu`, release profile
`opt-level=3`, `lto="thin"`, `codegen-units=1`; MASM `ml64` + GNU `ld` +
MinGW-w64 CRT for JIT/AOT code generation. The host is a shared interactive
workstation with browser/desktop background load; no CPU pinning or priority
elevation is used and top CPU-consuming processes are snapshotted before each
block into `campaign_run.json`.

External reference: the pinned Protocol 5.0 generator
`benchmarks/ai/python_baseline_m5.py` (CPython 3.14.7, NumPy 2.5.2,
OpenBLAS 0.3.34), unchanged from Protocol 6.0, executed fresh in every block.
Reference rows declare `python_m5_baseline` / protocol `5.0`; this is
intentional pinning, not a version mismatch. Its internal O(1)
`assert out.size == numel` remains inside its timed callable and is disclosed.
PyTorch, TensorFlow, JAX, PEFT, Transformers, FAISS, hnswlib, LangChain,
llama.cpp and CUDA are not installed; no external DL framework result is
claimed. No GPU rows are claimed in Protocol 7.0: UIR tensor execution and
training are CPU-resident, the OpenCL 1.1 inference path is outside the
matched rows, and no CUDA kernel exists in this build.

Build commands (current workspace):

```powershell
$env:CARGO_TARGET_DIR='E:/nyxo-target'
cargo build --release --offline -j 1 -p nyxo_cli -p nyx_ai_bench_m7 -p nyx_ai_bench
python benchmarks/ai/run_campaign_m7.py
python benchmarks/ai/compare_results_m7.py
```

`nyx_ai_bench_m7` is the new `benchmarks/ai/harness_m7` crate (package
`nyx_ai_bench_m7`, suite `nyxo_ai_bench`, env banner records
`harness_crate=benchmarks/ai/harness_m7`, `protocol_version=7.0`,
`row_family=m5`, `timing_methodology_revision=...`). `nyx_ai_bench` is the
frozen Protocol 6.0 harness source rebuilt against the current crates
(`oldmethod`). `m6_frozen` is the preserved Protocol 6.0 release binary
(`nyx_ai_bench_m6.exe`, SHA-256
`8ad67a85fcda921ca1f0ba59c4340b7e4e152c4260f9bc8b2986570c184636a5`).
`m7_baseline` is built from a pristine `git archive bc0b1dc` snapshot with
`harness_m7` copied into it, in a separate target directory. Binary hashes,
sizes and mtimes for all four sides are recorded in `campaign_run.json`.
Child environment mirrors Protocol 6.0: `PYTHONUTF8=1`; NYXO children remove
`NYXO_NUM_THREADS`, `RUSTFLAGS`, `RAYON_NUM_THREADS`, `OPENBLAS_NUM_THREADS`
and `OMP_NUM_THREADS`; the Python reference child sets
`OPENBLAS_NUM_THREADS=8` and `OMP_NUM_THREADS=8`.

## 5. Campaign design and statistics

- **Five sides x 4 ABBA-like blocks = 20 child processes**, order:
  `block1: m7 -> oldmethod -> m6_frozen -> m7_baseline -> python_m5`,
  `block2: python_m5 -> m7_baseline -> m6_frozen -> oldmethod -> m7`,
  `block3: m7 -> m7_baseline -> m6_frozen -> oldmethod -> python_m5`,
  `block4: python_m5 -> oldmethod -> m6_frozen -> m7_baseline -> m7`.
  Each NYXO side runs `--only m5` (25 rows); Python runs the 24 matched rows.
- Each run: 3 unmeasured warm-ups + 30 measured repetitions per row, each
  timed individually; raw samples retained. One extra untimed correctness
  probe runs before timing on `harness_m7` sides.
- Pooled: 120 samples per side per matched row (4 blocks x 30 reps; 4 NYXO
  sides + reference side).
- Primary location: pooled median. 95% median CI by order statistics; seeded
  percentile bootstrap 95% CI for ratios (2,000 resamples per side, seed =
  first 64 bits of SHA-256 of `<row id>` for side-vs-reference and
  `<row id>|<candidate>|<baseline>` for contrasts).
- Reported per side per row: n, median, mean, sample std, min, max, P95,
  median CI, all raw samples, block medians, and Mann-Whitney U (primary) and
  Welch t (diagnostic) p-values; close comparisons (`0.95 <= S <= 1.05`) are
  flagged.
- Strict verdict rules against the reference (unchanged from Protocol 5.0/6.0):
  - `NYXO WIN` iff `S > 1`, bootstrap CI low `> 1`, Mann-Whitney `p < 0.01`;
  - `NYXO LOSS` iff `S < 1`, bootstrap CI high `< 1`, Mann-Whitney `p < 0.01`;
  - `STATISTICAL TIE` otherwise (ties are never wins);
  - `NYXO-ONLY` when no external reference exists (never a win/loss);
  - `INVALID` if any validation/correctness check fails.
- **Pairwise side contrasts** use the same strict rule and are NYXO-internal
  engineering attribution only, never matched wins:
  `S_XY = median(T_Y) / median(T_X) > 1` means candidate `X` is faster than
  baseline `Y`:
  - `m7 vs m6_frozen` (total: new code + new timing vs old code + old timing);
  - `m7 vs m7_baseline` (code effect under the new timing);
  - `oldmethod vs m6_frozen` (code effect under the old timing);
  - `m7 vs oldmethod` (methodology effect on new code);
  - `m7_baseline vs m6_frozen` (methodology effect on old code).
- **Exact decomposition identity on pooled medians**:
  `total = T_m6_frozen/T_m7 = (T_m7_baseline/T_m7) * (T_m6_frozen/T_m7_baseline)
  = (T_m6_frozen/T_oldmethod) * (T_oldmethod/T_m7)`.
  The comparator checks this identity numerically for every row.
- **Disclosed timing-methodology revision**: in `harness_m7` the timed closure
  contains only the subject engine call (or the AOT subprocess launch). Result
  extraction, expected-value comparison, shape checks, finiteness scans,
  fingerprint computation and output cloning are outside the timed loop; an
  untimed probe validates correctness before timing and the last measured
  output is validated and fingerprint-compared after timing. The old-method
  sides retain Protocol 6.0 in-closure validation, so the 2x2 design measures
  its effect rather than assuming it. Python reference timing is unchanged.
- **Correctness before timing eligibility**: all output fingerprint/tolerance,
  scalar/string, training parameter/loss, JIT/AOT metadata, optimizer/fusion
  metadata, determinism and NYXO-internal pair-parity checks must pass for
  every side; fingerprint parity is exact within a side between legacy/UIR
  and unfused/fused pairs, while across sides outputs may differ only within
  the protocol tolerance against the independent NumPy reference.

## 6. Frozen results

The single official Protocol 7.0 campaign ran from
`2026-12-29T21:02:02.576297+00:00` to `2026-12-29T21:05:06.727424+00:00`
(4 blocks x 5 sides = 20 child processes, 20/20 exit 0, all 20 raw files and
logs written; `campaign_run.json` `ok=true`). `compare_results_m7.py`
completed at `2026-12-29T21:05:14+00:00` with:

- **25/25 rows passed all checks** (332 row checks, 0 failed);
- **11/11 global checks passed**, **9/9 protocol-audit checks passed**,
  `audit_ok=true`;
- 46 pinned historical file hashes re-verified; Protocols 2.5/3.0/4.0/5.0/6.0
  files unchanged; all 15 recorded campaign source hashes still match.

### 6.1 Summary by side vs the pinned external reference

| Side | Role | WIN | LOSS | TIE | NYXO-ONLY | INVALID | Geomean S, matched verified (n) |
|---|---|---:|---:|---:|---:|---:|---:|
| `m7` | new code + Protocol 7.0 timing (primary) | 12 | 3 | 9 | 1 | 0 | 1.572902 (24) |
| `oldmethod` | new code + Protocol 6.0 timing | 11 | 9 | 4 | 1 | 0 | 1.084148 (24) |
| `m6_frozen` | `bc0b1dc` binary + Protocol 6.0 timing | 2 | 15 | 7 | 1 | 0 | 0.678350 (24) |
| `m7_baseline` | `bc0b1dc` source + Protocol 7.0 timing | 11 | 9 | 4 | 1 | 0 | 1.092765 (24) |

There are 24 matched rows plus the one standalone-AOT NYXO-ONLY row. The
geomean column spans all matched rows and is context only: the protocol
records per-tier and per-domain geomeans and produces no pooled cross-tier
headline.

**Primary side `m7` by tier:**

| Tier | Rows | Matched | NYXO-ONLY | WIN | LOSS | TIE | Invalid | Geomean S (n) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| runtime | 5 | 5 | 0 | 1 | 2 | 2 | 0 | 0.695734 (5) |
| native | 2 | 2 | 0 | 2 | 0 | 0 | 0 | 13.962046 (2) |
| end-to-end | 2 | 1 | 1 | 0 | 1 | 0 | 0 | 0.465432 (1) |
| integrated | 16 | 16 | 0 | 9 | 0 | 7 | 0 | 1.666976 (16) |

**Primary side `m7` by domain:** G unified compiler/runtime 3 WIN / 2 LOSS /
2 TIE + 1 NYXO-ONLY, geomean 1.639034 (n=7); B ML training 0 WIN / 1 LOSS,
geomean 0.465432 (n=1); A numerical computing 9 WIN / 0 LOSS / 7 TIE,
geomean 1.666976 (n=16).

### 6.2 Primary side `m7` - all 25 rows

`S = median(T_ref) / median(T_NYXO)` (>1 means NYXO faster); pooled n=120
per side for matched rows. CI is the seeded percentile-bootstrap 95% CI for S;
MW p is the two-sided Mann-Whitney U p-value. Full mean/std/min/max/P95/median
CIs, raw samples, block medians, Welch diagnostics and fingerprints are in
`results/comparison_m7.md`/`.json` and `mission7_manifest.json`.

| # | Benchmark | Tier | Verdict | NYXO ms | Ref ms | S | 95% CI S | MW p | Checks |
|---:|---|---|---|---:|---:|---:|---|---:|---|
| 0 | m5.uir.scalar.sum_loop.interpreter | runtime | NYXO LOSS | 70.77 | 27.74 | 0.3919 | [0.3361, 0.4483] | 0.00e+00 | 11/11 |
| 1 | m5.uir.scalar.sum_loop.jit | native | NYXO WIN | 1.649 | 31.76 | 19.27 | [17.58, 24.20] | 0.00e+00 | 11/11 |
| 2 | m5.uir.scalar.sum_loop.aot | end-to-end | NYXO-ONLY | 7.733 | - | - | - | - | 9/9 |
| 3 | m5.uir.bigint.factorial50.interpreter | runtime | NYXO LOSS | 0.0291 | 0.00705 | 0.2423 | [0.1884, 0.5301] | 0.00e+00 | 11/11 |
| 4 | m5.uir.scalar.float_loop.jit | native | NYXO WIN | 2.783 | 28.15 | 10.12 | [9.283, 11.89] | 0.00e+00 | 11/11 |
| 5 | m5.uir.cross_domain.scalar_tensor_mix | runtime | STATISTICAL TIE | 0.01105 | 0.011 | 0.9955 | [0.8829, 1.154] | 0.2183 | 12/12 |
| 6 | m5.uir.tensor.elem_chain.unfused | runtime | STATISTICAL TIE | 0.8609 | 0.8401 | 0.9758 | [0.8359, 1.165] | 0.5116 | 14/14 |
| 7 | m5.uir.tensor.elem_chain.fused | runtime | NYXO WIN | 0.4093 | 0.7234 | 1.767 | [1.507, 2.367] | 0.00e+00 | 13/13 |
| 8 | m5.train.linear_mse_step.b32x64_f32 | end-to-end | NYXO LOSS | 0.2321 | 0.108 | 0.4654 | [0.3442, 0.5151] | 0.00e+00 | 13/13 |
| 9 | m5.aig_legacy.matmul.256x256_f32 | integrated | STATISTICAL TIE | 0.7701 | 0.5106 | 0.6631 | [0.5956, 0.9754] | 0.01392 | 14/14 |
| 10 | m5.aig_uir.matmul.256x256_f32 | integrated | STATISTICAL TIE | 0.8909 | 0.9116 | 1.023 | [0.7017, 1.264] | 0.3535 | 15/15 |
| 11 | m5.aig_legacy.softmax.64x512_f32 | integrated | NYXO WIN | 0.4003 | 0.9568 | 2.390 | [2.197, 2.539] | 0.00e+00 | 14/14 |
| 12 | m5.aig_uir.softmax.64x512_f32 | integrated | NYXO WIN | 0.3765 | 0.8263 | 2.195 | [1.760, 2.373] | 0.00e+00 | 15/15 |
| 13 | m5.aig_legacy.layernorm.64x256_f32 | integrated | NYXO WIN | 0.047 | 0.2585 | 5.499 | [5.409, 6.220] | 0.00e+00 | 14/14 |
| 14 | m5.aig_uir.layernorm.64x256_f32 | integrated | NYXO WIN | 0.0444 | 0.2435 | 5.484 | [5.411, 5.783] | 0.00e+00 | 15/15 |
| 15 | m5.aig_legacy.rmsnorm.64x256_f32 | integrated | NYXO WIN | 0.0323 | 0.1064 | 3.293 | [2.611, 3.457] | 0.00e+00 | 14/14 |
| 16 | m5.aig_uir.rmsnorm.64x256_f32 | integrated | NYXO WIN | 0.0329 | 0.106 | 3.220 | [3.174, 3.490] | 0.00e+00 | 14/14 |
| 17 | m5.aig_legacy.mlp_relu.32x256x512_f32 | integrated | STATISTICAL TIE | 2.681 | 4.857 | 1.811 | [1.018, 3.713] | 0.0177 | 14/14 |
| 18 | m5.aig_uir.mlp_relu.32x256x512_f32 | integrated | STATISTICAL TIE | 2.157 | 1.099 | 0.5098 | [0.4118, 1.044] | 0.03737 | 14/14 |
| 19 | m5.aig_legacy.embedding.1024x64_idx32x8_f32 | integrated | STATISTICAL TIE | 0.01915 | 0.02725 | 1.423 | [0.9429, 1.749] | 0.001879 | 13/13 |
| 20 | m5.aig_uir.embedding.1024x64_idx32x8_f32 | integrated | STATISTICAL TIE | 0.02695 | 0.0254 | 0.9425 | [0.7973, 1.580] | 0.1300 | 13/13 |
| 21 | m5.aig_legacy.attention_single_head.64x64_f32 | integrated | NYXO WIN | 0.1721 | 0.2696 | 1.566 | [1.387, 1.586] | 5.70e-05 | 15/15 |
| 22 | m5.aig_uir.attention_single_head.64x64_f32 | integrated | NYXO WIN | 0.1809 | 0.2342 | 1.295 | [1.250, 1.572] | 1.00e-06 | 14/14 |
| 23 | m5.aig_legacy.fused_elementwise.64x256_f32 | integrated | STATISTICAL TIE | 0.2965 | 0.2826 | 0.9531 | [0.8986, 1.665] | 1.60e-05 | 15/15 |
| 24 | m5.aig_uir.fused_elementwise.64x256_f32 | integrated | NYXO WIN | 0.2946 | 0.3846 | 1.305 | [1.229, 1.688] | 0.00e+00 | 14/14 |

Key descriptive controls: NYXO-ONLY AOT subprocess median 7.7329 ms (mean
8.05315, std 2.169765, min 5.4513, max 17.1817, CI [7.2563, 8.2308]);
training row median 0.23215 ms with loss decreasing
0.4343302547931671 -> 0.3816714882850647 and `lowered_to_uir=false`;
fused `elem_chain` has one fused region of 5 ops, 2 optimizer rounds, memory
peak 131072 B = naive 131072 B (0 slots reused). All 25 rows are CPU rows.

### 6.3 Code vs timing-methodology attribution (NYXO-internal only)

| Contrast | Candidate vs baseline | FASTER | SLOWER | NO SIG DIFF | INVALID | Geomean S (n=25) |
|---|---|---:|---:|---:|---:|---:|
| `total` | `m7` vs `m6_frozen` | 16 | 3 | 6 | 0 | 2.223529 |
| `code_new_method` | `m7` vs `m7_baseline` | 12 | 4 | 9 | 0 | 1.410204 |
| `code_old_method` | `oldmethod` vs `m6_frozen` | 15 | 0 | 10 | 0 | 1.559890 |
| `method_new_code` | `m7` vs `oldmethod` | 10 | 8 | 7 | 0 | 1.425439 |
| `method_old_code` | `m7_baseline` vs `m6_frozen` | 11 | 2 | 12 | 0 | 1.576743 |

Tier geomeans for the four attribution contrasts: `total` native 0.737172,
runtime 1.652461, integrated 3.166246, end-to-end 0.833258;
`code_new_method` native 0.774366, runtime 1.276995, integrated 1.636593,
end-to-end 1.000178; `code_old_method` native 0.932548, runtime 1.902091,
integrated 1.640205, end-to-end 1.063511; `method_new_code` native 0.790493,
runtime 0.868760, integrated 1.930397, end-to-end 0.783498;
`method_old_code` native 0.951968, runtime 1.294023, integrated 1.934657,
end-to-end 0.833110. These contrasts are engineering attribution only and
are never matched verdicts. The decomposition identity holds within 1e-9
relative on all 25 rows; per-row values are in
`comparison_m7.json`/`comparison_m7.md` (`decomposition`) and the 125 row x
contrast entries are in `side_contrasts`.

All 36 NYXO-internal pair rows (4 sides x 9 pairs) have bit-identical
fingerprints. On primary `m7`: unfused -> fused `elem_chain` is 52.45% faster
(0.8609 -> 0.40935 ms, p=0, fingerprint identical); AIG legacy -> UIR is
faster for `mlp_relu` (-19.56%, p=0.001441), softmax (-5.96%, p=0.314861),
LayerNorm (-5.53%, p=0.869998) and `fused_elementwise` (-0.64%, p=0.791736),
and slower for matmul (+15.69%, p=3e-6), embedding (+40.73%, p=0.890507),
RMSNorm (+1.86%, p=0.746227) and attention (+5.05%, p=0.681103). All nine
internal pairs are supplementary and never counted as matched verdicts.

### 6.4 Frozen artifacts

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `benchmark_protocol_m7.json` | 151,537 | `9c172ea3add5b5ebdf1830e8fac5c1e93fbbb0e7e69588ea54fba11711c6e1ac` |
| `results/comparison_m7.json` | 968,279 | `dea323faa9cd68834a9aaa4bba59211f964f799c79c09d6cac7544063b2aaa95` |
| `results/comparison_m7.md` | 32,653 | `2a32e3161b31557fd93d30a3238a969da6a441ad4dd72c0b0d17ac9d67070c95` |
| `mission7_manifest.json` | 2,094,154 | `c07ae751217e365ffa79f643517473191d78c44526c948006ce01f826f5b7618` |
| `MISSION_7_SCORECARD.md` | 32,139 | `72973d37606ab09057e4ca31a9c69ad9e1e2f4a9ce533b8f3228a8fbb2d4758d` |
| `results/raw_m7/campaign_run.json` | 30,873 | `5ebb1ae521e6b7b960351a6158e6f079b308fa78c444119a9b842169279ad506` |
| `results/methodology_audit_m7.json` | 28,807 | `7cc6a1e9c763ae8be4e969fa5a163de8537e2e7bddffda4cb48ff0a9ab4287ad` |

The 20 raw block JSON files each record all per-rep samples; their SHA-256
hashes are recorded in `campaign_run.json` and independently re-verified by
the comparator. The four release binaries compared are hash-matched in
`campaign_run.json` and in section 4 (`m7` 4,537,577 B sha
`d0ad90e0...c956a14`; `oldmethod` 4,518,746 B sha
`93149f89...f0c30cd6`; `m6_frozen` 4,491,787 B sha
`8ad67a85...84636a5`; `m7_baseline` 4,511,070 B sha
`9ada7f10...6cb2b`).

## 7. Outputs and verification

`compare_results_m7.py` writes only new Protocol 7.0 outputs under
`benchmarks/ai/`:

- `results/raw_m7/` (20 raw block files + 20 logs + `campaign_run.json`)
- `results/comparison_m7.json`, `results/comparison_m7.md`
- `results/methodology_audit_m7.json`
- `mission7_manifest.json`
- `MISSION_7_SCORECARD.md`

It re-reads every raw file, re-verifies recomputed arithmetic/statistics,
record hashes, campaign source hashes (15 files) and binary hashes, the 46
pinned historical file hashes, row-level determinism and correctness, pair
parity, all five side verdicts, the five pairwise contrasts and the
decomposition identity, and exits non-zero on any failure. The audit file
cannot contain its own hash; the other output artifacts are re-read from disk
and hash-checked after writing. Frozen Protocol 6.0 and earlier artifacts are
never opened for writing.

## 8. Known contamination and honest interpretation

### 8.1 Host load and block effects

The host remained a shared interactive workstation, with no CPU pinning,
priority elevation, VM isolation or killed processes. `campaign_run.json`
snapshots the top CPU consumers before every block; throughout the campaign
Unity (PID 4784, 4356.0-4358.0 CPU s), Wazi Code (PID 6748, 1101.5-1101.9
CPU s), Blender 3.6 LTS Installer (PID 9732, 931.2-947.9 CPU s) and several
Chrome processes were present. Block elapsed times were 117.52 s (block 1),
27.25 s (block 2), 20.28 s (block 3) and 15.83 s (block 4), showing severe
first-block contention. Reference block medians for `sum_loop.interpreter`
were `[721.0781, 27.51785, 28.08035, 16.8604]` ms, and for `sum_loop.jit`
`[703.30615, 46.13525, 29.15795, 16.8742]` ms. The pooled medians, seeded
bootstrap CIs and nonparametric tests mitigate but do not eliminate this
contention; block-level spread is retained in the manifest and must be
considered when interpreting small differences.

### 8.2 Honest reading of the primary outcome

- **Wins are real under the stated rules but narrow in scope.** Two native
  UIR JIT scalar loops win decisively (S=19.27 and 10.12), fused F64
  `elem_chain` wins against NumPy (S=1.767, after bit-identical fusion), and
  nine integrated tensor rows win, including softmax, LayerNorm/RMSNorm,
  attention and UIR fused-elementwise. The integrated tier has 9 WIN, 0 LOSS
  and 7 TIE on 16 matched rows (geomean 1.667), but several wins are against
  manual NumPy reference implementations, not PyTorch/Optimized BLAS
  frameworks; PyTorch, TensorFlow, JAX and PEFT are not installed and were not
  measured.
- **The runtime tier still loses overall** (1 WIN / 2 LOSS / 2 TIE, geomean
  0.696): the scalar interpreter `sum_loop` loses to CPython (S=0.392),
  BigInt factorial-50 loses (S=0.242), and unfused `elem_chain` and
  cross-domain mix are ties. Training remains a strict loss (S=0.465), is not
  lowered to UIR, and is CPU-only. The standalone AOT row is NYXO-ONLY
  (7.733 ms; no external reference) and is never a win.
- **No GPU or CUDA result is claimed.** Protocol 7.0 is CPU-only;
  `nyxo ai doctor` again found AVX1/no AVX2/no FMA, an OpenCL 1.1 GT 730 and
  no compiled CUDA backend.
- **No pooled cross-tier headline is used.** The all-tier geomean 1.572902
  is recorded for completeness only; conclusions use the per-tier/per-domain
  tables above.

### 8.3 Baseline discrepancy vs historical Protocol 6.0

The preserved Protocol 6.0 release binary (`m6_frozen`) re-measured under
this campaign scores **2 WIN / 15 LOSS / 7 TIE + 1 NYXO-ONLY** (geomean
0.678350), materially different from the frozen historical Protocol 6.0
campaign's **6 WIN / 12 LOSS / 6 TIE + 1 NYXO-ONLY**. The binary hash
(`8ad67a85...84636a5`) matches the historical `nyx_ai_bench_m6.exe`, and
Protocol 6.0 artifacts remain byte-identical. This campaign's fresh
same-process control is the valid basis for Protocol 7.0 attribution, not
the historical campaign numbers; the discrepancy is direct evidence that
shared-host/run context moved even unchanged rows across campaigns and is
disclosed rather than explained away.

### 8.4 Methodology effect and anomalies

The 2x2 control shows the timing revision had a large effect on integrated
rows: on old code, switching from Protocol 6.0 to Protocol 7.0 timing gives 11
FASTER / 2 SLOWER / 12 no-significant-difference (geomean 1.576743); removing
in-timed-closure validation/cloning/finite scans therefore matters and is not
silently attributed to code. On new code the method contrast is 10 FASTER /
8 SLOWER / 7 NSD (geomean 1.425439), with negative side contrasts on native
rows (`m7` vs `oldmethod`: JIT sum 1.64855 vs 1.21 ms, S=0.7340; JIT float
2.78255 vs 2.36895 ms, S=0.8514) despite less validation inside the timed
closure. This is not explained by the intended methodology change and is
likely sensitive to block noise/process layout; it is reported as an
unresolved methodology/context anomaly, not as evidence that fewer checks are
slower. The AOT row likewise moves from 7.217 ms (`oldmethod`) and 6.671 ms
(`m7_baseline`) to 7.733 ms (`m7`), which is not a controlled code-only
comparison.

Close comparisons remain ties under the strict rule: e.g. matmul legacy
(S=0.663, CI [0.596, 0.975], p=0.0139 > 0.01), legacy MLP (S=1.811, CI
[1.018, 3.713], p=0.0177), UIR MLP (S=0.510, CI [0.412, 1.044]), legacy
embedding (S=1.423, CI [0.943, 1.749], p=0.001879) and legacy
fused-elementwise (S=0.953, CI [0.899, 1.665], p=1.6e-5). The MLP reference
samples remain strongly bimodal/variable across blocks (legacy reference
block medians 15.01, 28.36, 5.93, 0.412 ms), so even its apparent point
estimate is not cited as a reliable win.

### 8.5 Correctness and scope

All 25 rows pass all 332 correctness/consistency checks, all 36 internal pair
rows preserve bit-identical fingerprints, and no row is INVALID. Optimizer
and execution metadata are validated per row (training
`lowered_to_uir=false`; fused `elem_chain` one fused region / 5 ops / 2
rounds; memory peak equals naive 131072 B with 0 slots reused, so no memory
reduction is claimed). Protocol 7.0 does not test GPU, CUDA, full
PyTorch-class training, BigInt JIT/AOT, non-scalar AOT, `nyxo.ai` AOT or
Python stdlib parity. These are explicit gaps, not hidden tests.

## 9. Not changed

Protocol 2.5, 3.0, 4.0, 5.0 and 6.0 raw data, protocols, comparisons, manifests,
scorecards, audit files and historical reports are untouched. The frozen
Protocol 6.0 harness sources under `benchmarks/ai/harness/` and the pinned
Python reference `benchmarks/ai/python_baseline_m5.py` are untouched. UIR
tensor execution remains CPU-only; CUDA is not compiled; C AOT remains
unavailable (no C compiler); Protocol 7.0 does not add rows or claim native
coverage for BigInt, tensors, containers, classes, exceptions or I/O.
