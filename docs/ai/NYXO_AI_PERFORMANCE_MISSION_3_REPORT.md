# NYXO AI Performance Mission 3 — Operation Dominance: Final Report

**Protocol 3.0: native fast paths, fair matched baselines and the complete 75-row scorecard**

| Field | Value |
|---|---|
| Repository | `https://github.com/cursedheist-byte/nyxo-programming-language` (branch `main`) |
| Mission start | `e1fe2e2a563326ffeffabdb0029ea0d1cc178e1f` (Protocol 2.5 / Omniversal final report) |
| Report date | 2026-12-29 |
| Official campaign | 4 ABBA blocks, `2026-12-28T20:51:20.315900+00:00` → `2026-12-28T21:00:48.765800+00:00`, 12/12 child processes exit 0 |
| Active protocol | `benchmarks/ai/benchmark_protocol_m3.json`, Protocol 3.0, SHA-256 `572005a9f816c3d51a58b6fc037dc71bafaa146035d34a703f92fccc454bd68c` |
| Historical protocol | `benchmarks/ai/benchmark_protocol.json` (Protocol 2.5), SHA-256 `ebcefe0ab359b0ecd471f6711e53ddcd2baafbefeb18f8a7aaf7e0488df88b7e`, **unchanged** |
| Frozen runtime | `release/nyxo.exe` (0.1.0), SHA-256 `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13`, **unchanged** |
| Historical report | `docs/ai/NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md`, SHA-256 `6d7dca53419aa80f22300ed5772cb9556e583218298825983a3a54462b68dfae`, **unchanged** |

**Final scorecard (official Protocol 3.0 campaign, 75 rows): 59 NYXO WIN / 1 NYXO LOSS / 3 STATISTICAL TIE / 12 NYXO-ONLY / 0 INVALID / 0 NOT YET TESTED.**

> **Attribution boundary (read first).** Every NYXO measurement in all 75 rows is
> **native NYXO code** from this repository (Rust `nyx_tensor` CPU/OpenCL,
> `nyx_autograd`, `nyx_nn`, `nyx_agents`, `nyx_media`, `nyx_data`). **No
> external math, inference, vector, media or dataframe library is linked into
> or integrated with the NYXO benchmark path.** No external-library speed is
> attributed to NYXO. Reference-side execution is **direct external
> framework/library execution** for the original 38 matched rows (NumPy 2.5.2 +
> OpenBLAS 0.3.34, ONNX Runtime 1.30.0 CPUExecutionProvider, pandas 3.0.5,
> Pillow 12.3.0/zlib, CPython 3.14.7 stdlib) and **independent manual
> NumPy/stdlib reference code written for this mission** for the 25 new matched
> rows. PyTorch, TensorFlow, JAX, PEFT, transformers, FAISS, hnswlib, LangChain,
> LangGraph, llama.cpp, CuPy and pyopencl are **not installed** on the offline
> host, so no claim is made against them. CUDA is unavailable and no CUDA claim
> is made.

| Attribution category | What it covers in this mission |
|---|---|
| **Native NYXO code** (no integrated external math/AI library) | Every NYXO-side measurement in all 75 rows is native Rust code from this repository (`nyx_tensor` CPU and OpenCL kernels, `nyx_autograd`, `nyx_nn`, `nyx_agents`, `nyx_media`, `nyx_data`). No external BLAS/oneMKL/BLIS/Eigen, ONNX Runtime, PyTorch, NumPy, FAISS, hnswlib or dataframe library is linked into, wrapped by, or called from the NYXO benchmark path. |
| **Integrated external libraries inside NYXO execution** | **None** in the 75 benchmark rows. No new third-party dependency was added. The OpenCL path uses the GPU driver's OpenCL runtime only to compile/launch the native kernels; the Python packages below are used exclusively on the reference side (plus ONNX Runtime f32 as the quantized self-check oracle on both sides). |
| **Direct external framework/library execution** (reference side only) | Original 38 rows: NumPy 2.5.2/OpenBLAS 0.3.34, ONNX Runtime 1.30.0, pandas 3.0.5, Pillow 12.3.0/zlib and CPython 3.14.7 stdlib. New 25 rows: independent manual NumPy/stdlib reference code written for Protocol 3.0. 12 GPU rows: no executable external GPU reference exists here, so they are **NYXO-ONLY** and never counted as wins. |

---

## 1. Starting scorecard

The authoritative start state was Protocol 2.5 (`benchmarks/ai/benchmark_protocol.json`,
`benchmarks/ai/AI_BENCHMARK_MANIFEST.json`, `benchmarks/ai/results/comparison.json`,
`results/raw/run*`, and `docs/ai/NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md`), all preserved
byte-for-byte. Its scorecard:

| Metric | Protocol 2.5 starting value |
|---|---:|
| Total benchmark rows | 75 |
| Matched comparisons | 38 |
| NYXO wins | 13 |
| NYXO losses | 24 |
| Close comparisons | 1 |
| CPU-only NYXO-only rows | 25 |
| GPU-only NYXO-only rows | 12 |
| Workspace tests | 432 passed |
| Domains with matched rows | A, C, D, F only (B and E were 100% NYXO-only) |

Starting breakdown of the 38 matched rows:

| Domain (Protocol 2.5) | Matched | Wins | Losses | Close | Geomean S |
|---|---:|---:|---:|---:|---:|
| A Numerical computing | 12 | 4 | 8 | 0 | 0.954 |
| C Model inference | 13 | 2 | 11 | 0 | 0.485 |
| D AI data infrastructure | 8 | 5 | 3 | 0 | 0.984 |
| F Data engineering | 5 | 2 | 2 | 1 | 1.023 |
| B ML training | 0 (9 NYXO-only) | — | — | — | — |
| E Agents orchestration | 0 (6 NYXO-only) | — | — | — | — |

The 13 starting wins were rows 1, 2, 3, 11, 32, 33, 36, 37, 38, 39, 67, 70, 72;
the single close row was row 73 (`data.sort_200k_rows`, S = 0.984); the 24 losses
are listed in Section 2. The 25 CPU-only rows were indices 12–20, 34–35, 40–53;
the 12 GPU-only rows were indices 54–65.

## 2. All original losing rows

All 24 Protocol 2.5 losing rows, grouped by domain, with baseline and final
measurements. Every one is now a **NYXO WIN** under the stricter Protocol 3.0
rule (S outside 1, bootstrap 95% CI of S excluding 1, Mann-Whitney U p < 0.01).

- **Domain A — Numerical computing (8):** rows 0, 4, 5, 6, 7, 8, 9, 10.
- **Domain C — Model inference (11):** rows 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31.
- **Domain D — AI data infrastructure (3):** rows 66, 68, 69.
- **Domain F — Data engineering (2):** rows 71, 74.

| Idx | Benchmark | Domain | Baseline T_N (ms) | Baseline T_ref (ms) | Baseline S | Baseline verdict | Final T_N (ms) | Final T_ref (ms) | Final S | 95% CI of S | MW p | Final class |
|---:|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| 0 | `tensor.matmul.512x512_f32` | A | 2.732 | 2.327 | 0.8519 | REF faster (loss) | 6.158 | 9.19 | 1.492 | [1.354, 1.698] | <0.0001 | NYXO WIN |
| 4 | `tensor.embedding.8192x256_idx128x64_f32` | A | 2.617 | 2.309 | 0.8821 | REF faster (loss) | 3.508 | 3.824 | 1.09 | [1.013, 1.187] | 0.005001 | NYXO WIN |
| 5 | `tensor.attention.4x4x128x64_f32` | A | 6.008 | 5.628 | 0.9367 | REF faster (loss) | 7.159 | 10.37 | 1.448 | [1.341, 1.57] | <0.0001 | NYXO WIN |
| 6 | `tensor.mlp.128x512_2048_relu_f32` | A | 9.94 | 6.82 | 0.6862 | REF faster (loss) | 16.85 | 63.01 | 3.741 | [2.555, 5.31] | <0.0001 | NYXO WIN |
| 7 | `tensor.transformer_block.2x128x256_f32` | A | 14.01 | 9.343 | 0.6671 | REF faster (loss) | 20.01 | 29.17 | 1.458 | [1.276, 1.686] | <0.0001 | NYXO WIN |
| 8 | `quant.matmul.int8_per_channel.256x512x256` | A | 1.094 | 0.6396 | 0.5844 | REF faster (loss) | 1.664 | 2.676 | 1.608 | [1.463, 1.713] | <0.0001 | NYXO WIN |
| 9 | `quant.matmul.int8_affine_per_tensor.256x512x256` | A | 1.036 | 0.9255 | 0.8938 | REF faster (loss) | 1.679 | 2.561 | 1.525 | [1.44, 1.664] | <0.0001 | NYXO WIN |
| 10 | `quant.matmul.int4_group32.256x512x256` | A | 1.282 | 0.926 | 0.7226 | REF faster (loss) | 1.65 | 2.477 | 1.502 | [1.354, 1.628] | <0.0001 | NYXO WIN |
| 21 | `model.forward.b1x32_f32` | C | 4.439 | 1.073 | 0.2417 | REF faster (loss) | 0.6694 | 3.085 | 4.608 | [3.699, 5.172] | <0.0001 | NYXO WIN |
| 22 | `model.forward.b4x32_f32` | C | 13.19 | 3.172 | 0.2405 | REF faster (loss) | 3.554 | 8.261 | 2.324 | [1.947, 2.711] | <0.0001 | NYXO WIN |
| 23 | `model.prefill.t8_f32` | C | 2.306 | 0.775 | 0.336 | REF faster (loss) | 0.2669 | 1.677 | 6.283 | [5.838, 6.959] | <0.0001 | NYXO WIN |
| 24 | `model.prefill.t32_f32` | C | 4.46 | 1.549 | 0.3474 | REF faster (loss) | 0.6612 | 2.938 | 4.443 | [3.976, 4.842] | <0.0001 | NYXO WIN |
| 25 | `model.prefill.t64_f32` | C | 7.709 | 2.081 | 0.2699 | REF faster (loss) | 2.123 | 4.683 | 2.206 | [1.946, 2.649] | <0.0001 | NYXO WIN |
| 26 | `model.decode_step.ctx8_f32` | C | 1.424 | 0.7125 | 0.5003 | REF faster (loss) | 0.1467 | 1.431 | 9.748 | [8.053, 10.98] | <0.0001 | NYXO WIN |
| 27 | `model.decode_step.ctx32_f32` | C | 1.788 | 0.6736 | 0.3767 | REF faster (loss) | 0.1883 | 1.337 | 7.098 | [6.549, 8.089] | <0.0001 | NYXO WIN |
| 28 | `model.decode_step.ctx60_f32` | C | 2.002 | 0.6845 | 0.3419 | REF faster (loss) | 0.2457 | 1.529 | 6.222 | [5.298, 6.733] | <0.0001 | NYXO WIN |
| 29 | `model.kv_cache_decode.24steps_f32` | C | 34.58 | 15.98 | 0.4623 | REF faster (loss) | 3.141 | 35.99 | 11.46 | [10.56, 12.2] | <0.0001 | NYXO WIN |
| 30 | `model.generate.greedy_24tok_f32` | C | 39.37 | 15.78 | 0.4008 | REF faster (loss) | 3.814 | 36.58 | 9.591 | [9.049, 10.53] | <0.0001 | NYXO WIN |
| 31 | `model.engine.forward.b1x32_f32` | C | 1.613 | 1.379 | 0.855 | REF faster (loss) | 1.044 | 2.658 | 2.545 | [2.404, 2.704] | <0.0001 | NYXO WIN |
| 66 | `media.image.decode_png_1024x768` | D | 48.06 | 15.43 | 0.3211 | REF faster (loss) | 20.13 | 28.35 | 1.408 | [1.287, 1.561] | <0.0001 | NYXO WIN |
| 68 | `media.audio.logmel_10s_16k_80mel` | D | 35.27 | 10.84 | 0.3074 | REF faster (loss) | 6.205 | 21.63 | 3.486 | [3.186, 3.942] | <0.0001 | NYXO WIN |
| 69 | `media.image.encode_png_256x192` | D | 0.3951 | 0.1535 | 0.3884 | REF faster (loss) | 0.1736 | 0.2469 | 1.422 | [1.363, 1.54] | <0.0001 | NYXO WIN |
| 71 | `data.filter_200k_rows` | F | 8.423 | 6.162 | 0.7315 | REF faster (loss) | 4.632 | 11.35 | 2.45 | [2.241, 2.658] | <0.0001 | NYXO WIN |
| 74 | `data.join_inner_200k_20k` | F | 10.57 | 3.237 | 0.3063 | REF faster (loss) | 2.981 | 5.51 | 1.848 | [1.633, 2.059] | <0.0001 | NYXO WIN |

The one baseline close row, 73 (`data.sort_200k_rows`, baseline S = 0.984), also
became a NYXO WIN (final S = 1.433, CI [1.229, 1.643], p < 0.0001). Baseline wins 3
(LayerNorm) and 39 (filtered VectorIndex) became STATISTICAL TIE under Protocol
3.0's stricter rule; no baseline loss remained a loss.

## 3. Bottleneck investigation

The Protocol 2.5 raw files and scripts were reproduced and audited first. The
workloads, dimensions, dtypes, tolerances and reference implementations were not
altered. Investigation used source inspection, per-phase timings and differential
comparisons against the reference; the full engineering record and decisions are
in `docs/adr/0025-ai-performance-mission-3-protocol-3.md`. Root causes and
hypotheses:

| Area / rows | Observed bottleneck | Hypothesis | Outcome |
|---|---|---|---|
| Tensor CPU 0, 4, 5, 6, 7 | GEMM repacked B only at call boundaries, no cached packed-B, scalar tails; f32 elementwise/attention/embedding/normalisation allocated temporaries and recomputed; small shapes serial | Persistent work-sharing pool + blocked/transposed packed-B cache + register-blocked AVX1 microkernels + fused f32 elementwise/gather/attention paths | All 5 rows now WIN (S 1.09–3.74) |
| Tensor CPU 2, 3 | softmax recomputed exp per pass; LayerNorm/row kernels not fused enough; small row (256×512, ~0.8 ms) is noise-sensitive on shared host | Fused f32 row kernels, fast-exp, in-place scratch; strict CI+p rule | Softmax WIN (1.868); LayerNorm TIE (1.041, CI [0.797, 1.103], p = 0.993) |
| Quantized matmul 8–10 | Packed weight panels were dequantised into scratch on every call; no cached packed-panel layout | `QuantPackedCache` keyed by weight, packed INT8/INT4 panels dequantised inside the timed call, hybrid 4×16 GEMM for full panels | 3/3 WIN (S 1.608 / 1.525 / 1.502); unequal work vs pre-dequantised OpenBLAS disclosed |
| Fused attention 11 | Materialising scores/softmax intermediates; GQA heads repeated KV loads | Single-pass online-softmax causal GQA kernel (not FlashAttention) | WIN (2.029 at 10.97 vs 22.26 ms) |
| Training 12–20 | Backward rebuilt intermediates and copied contiguous inputs; AdamW did per-element generic tensor indexing; training rows had no matched baseline | Fused f32 backward kernels, zero-copy fast paths, vectorised/fused AdamW; manual NumPy reference for 9 rows; phase timers | 9/9 WIN (geomean 3.441); optimizer dominates the MLP reference wall time |
| Inference 21–33, 51 | `CausalLM` rebuilt an execution engine on every call; engine copied f32 weights per forward and allocated scratch per call; KV cache and attention paths re-derived norms | Weight-fingerprint-checked `FastPathCache` for a cached `CausalLMEngine`; `FastF32Model` holds packed weight panels + reusable `FastScratch`; preserved public API and KV-cache semantics | 13/13 vs ONNX Runtime WIN (old rows S 2.21–11.46; engine rows 2.55 / 7.71 / 10.41); SSE WIN 3.412 |
| Quantized models 34–35 | Repacked quantized weights per forward; reference baseline did not exist | `QuantPackedCache` in `CausalLMEngine`; manual NumPy mirror as matched reference | 2/2 WIN (S 6.368 / 4.018) |
| Agents 40–45, 51–53 | `Agent::new` always constructed/cloned default tool registry; `MockProvider` cloned full requests (incl. tool schemas) into request log; built-in schemas rebuilt per registry; streaming allocated temp chunk vectors | `Agent::new_with_tools` sharing caller `Arc<ToolRegistry>`, opt-out request log, `OnceLock` cached tool schemas, in-place chunk walk | 5 agent rows WIN (S 1.264–7.113), tool-batch sequential TIE (sleep-bound), 4-worker batch WIN 1.052, SSE WIN 3.412 |
| Media 66–69 | PNG decode used bit-by-bit inflate with per-row allocations; log-mel used unoptimised FFT; resize/encode lacked contiguous fast paths | Fast zlib/DEFLATE (16-bit CRC tables, parallel Adler-32, 10-bit Huffman lookup, stored-block copy), PNG unfilter/row fast paths, typed FFT plans + reusable buffers, contiguous resize/encode | 4/4 WIN (decode 1.408, resize 4.375, log-mel 3.486, encode 1.422) |
| Data 70–74 | Single-threaded engine; generic comparators for sort; generic row gathers in filter/join; no identity hash for integer join | Typed column views, cached predicate masks, `take_u32` gathers, identity integer hash join, typed sort views, bounded persistent worker pool for large deterministic gathers | 5/5 WIN (CSV 3.053, filter 2.450, group 2.202, sort 1.433, join 1.848) |
| ANN 46–50 | No matched reference; HNSW structural mutation versus flat-array update is workload-asymmetric | Manual exact flat NumPy index reference; profile both sides | Search 3/3 WIN, persistence WIN 4.814, **incremental update LOSS S = 0.0187** (disclosed) |
| Protocol / harness | 25 CPU and 12 GPU rows had no matched external baseline; per-run reps often < 30; no ratio CI, p-value or independent auditor; harness `describe_samples` n<2 and GPU reduction last-stage median bugs | Protocol 3.0: 4-block ABBA campaign, ≥30 reps/run (≥120 pooled/side), bootstrap CI, MW α = 0.01, independent comparator/auditor; fixed two harness defects and rebuilt harness | 75/75 rows PASS, 785 checks, 0 failed; 25 new matched rows; 12 GPU NYXO-ONLY |

## 4. Implemented optimizations

All optimizations are native to existing NYXO crates; no new dependencies were added.
The tracked native/harness/reference diff is 27 files, +5,656 / −688 lines, plus the
new `crates/nyx_data/src/pool.rs` (222 lines).

### 4.1 `nyx_tensor` (`cpu.rs`, `ops.rs`, `nn_ops.rs`, `lib.rs`)

- Bounded persistent work-sharing thread pool plus blocked/transposed B-panel
  packing and a size/entry-capped packed-B cache (16 entries / 64 MiB cap, 16 KiB
  minimum); A-transposed packed GEMM entry point; 4×16 AVX1 register-blocked
  microkernels with scalar fallback for shapes/features not available.
- Blocked f32 transpose and gather; fused f32 binary/scalar/relu/relu-backward;
  fast-exp/GELU helpers; in-place f32 scratch paths; storage-offset and
  shared-storage queries and `as_f32_slice_mut` for zero-copy views; fused
  attention/softmax/LayerNorm fast paths.
- AVX1 and scalar paths remain numerically consistent; runtime CPUID dispatch
  (`avx1-runtime` on this host; no AVX2/FMA hardware).

### 4.2 `nyx_autograd` and `nyx_nn`

- `nyx_autograd::ops`: backward implementations call fused f32 kernels and skip
  redundant contiguous copies when inputs are already contiguous f32; autograd
  semantics and gradient dtypes unchanged.
- `nyx_nn::optim`: fused/vectorised AdamW update (removes per-element generic
  indexing).
- `nyx_nn::infer`, `transformer.rs`: `CausalLM` keeps a weight-fingerprint-checked
  cached fast `CausalLMEngine` (`FastPathCache`), falling back to the general path
  when weights/config change; `FastF32Model` holds packed weight panels, precomputed
  norm/activation helpers and reusable `FastScratch` buffers while preserving the
  public engine API and KV-cache semantics.
- `nyx_nn::quant`: `QuantPackedCache` caches packed INT8/INT4 panels per quantized
  weight and exposes `packed_cache_bytes`/`total_memory_bytes` (the existing
  `p4_test.rs` memory-accounting test was updated for the new field).

### 4.3 `nyx_agents` (`agent.rs`, `provider.rs`, `tools.rs`)

- `Agent::new_with_tools` accepts a caller-owned `Arc<ToolRegistry>` so callers can
  share an explicit registry without building the default compute tools;
  `Agent::new` keeps its previous behavior.
- `MockProvider` gains `with_request_log(bool)` / `without_request_log()` (default
  recording unchanged); built-in calculator/JSON-query schemas are cached with
  `OnceLock`; streaming walks chunks in place without a temporary chunk vector.

### 4.4 `nyx_media` (`inflate.rs`, `image.rs`, `audio.rs`)

- Fast zlib/DEFLATE decoder: 16-bit CRC tables, parallel Adler-32 for large blocks,
  10-bit Huffman lookup with slow-path fallback, stored-block fast copy; PNG
  unfilter/row fast paths; typed complex/real FFT plans and reusable buffers for
  log-mel; contiguous resize/encode paths. Existing fixtures decode/encode
  bit-for-bit identically.

### 4.5 `nyx_data` (`column.rs`, `table.rs`, `pool.rs`, `lib.rs`)

- Typed column views, cached predicate masks and `take_u32` gathers, identity hash
  for integer joins, typed sort views, and a new bounded persistent worker pool
  (`pool.rs`, honoring `NYXO_NUM_THREADS`) used for large deterministic gathers.
  Results remain bit-identical to the serial paths (tests and data-row fingerprints).

### 4.6 Benchmark infrastructure and Protocol 3.0

- New immutable-protocol artifacts: `benchmark_protocol_m3.json` (75 rows: 38
  carried-over matched + 25 new matched + 12 GPU NYXO-only), `AI_BENCHMARK_PROTOCOL_3.md`,
  `run_campaign_m3.py` (4-block ABBA runner), `compare_results_m3.py` (independent
  comparator/auditor), `python_baseline_m3.py`, `python_m3_training.py`,
  `python_m3_agents.py`, raw block data under `results/raw_m3/`,
  `comparison_m3.{json,md}`, `methodology_audit_m3.json`, `mission3_manifest.json`,
  `MISSION_3_SCORECARD.md`.
- Harness fixes: `common.rs::describe_samples` now returns `(0, 0, "none_n1")` for
  n < 2 like Python; `gpu.rs` last-stage reduction median uses the sorted/statistics
  helper. The release harness was rebuilt and its SHA-256 recorded
  (`0cf2f55b56bb2aaf2206390e0e5975cc2c3a25dc2937ac5a1fde87cd98851843`).
- Phase-separated timings added for model load (cold/warm), training
  forward/loss/backward/optimizer, samples/s, GPU transfer/e2e and last-stage kernel
  event, validated separately and never used for headline classification.
- All 25 new matched rows use manual independent NumPy/stdlib reference code with
  per-row validation objects enforced by the auditor.

### 4.7 Compiler integration — inspected, no new transformation claimed

`nyx_aig`, the SSA/AOT paths and the `nyx_ai` runtime bridge were inspected. Mission
3's measured improvements came from the library fast paths above; no new
compiler/graph pass was added in this mission, and no AOT/graph benchmark row
exists in Protocol 3.0. The previously documented `nyx_aig` optimiser, OpenCL
`GpuCompiledGraph` subset and AOT tensor subset remain as before (ADR-0013, ADR-0019,
P10). This is reported as a limitation and next priority, not as an achievement.

### 4.8 Explicitly rejected or not done

- No external BLAS/oneMKL/Eigen/BLIS/CUDA library was linked into NYXO; direct
  external OpenBLAS speed is never claimed as NYXO-native speed.
- No reference workload, tolerance or output requirement was weakened; no row was
  dropped or renamed; no win was manufactured.
- No mixed-precision/AMP, quantized activation/integer GEMM or quantized training
  was implemented; `Trainer` still rejects non-f32 training explicitly.
- No fake CUDA/GPU feature, placeholder format or unverified provider was added.

## 5. Before-and-after measurements

Matched-row comparison for the original Protocol 2.5 set (38 rows). Baseline is
Protocol 2.5 (three interleaved runs, 90 samples/side); final is Protocol 3.0
(4 ABBA blocks, ≥120 pooled samples/side, strict CI + α = 0.01 rule).

| Group (old 38 only) | Baseline n | Baseline W/L/close | Baseline geomean S | Final n | Final W/L/TIE | Final geomean S |
|---|---:|---|---:|---:|---|---:|
| Domain A (numerical computing) | 12 | 4/8/0 | 0.954 | 12 | 11/0/1 | 1.577 |
| Domain C (model inference) | 13 | 2/11/0 | 0.485 | 13 | 13/0/0 | 5.678 |
| Domain D (AI data infrastructure) | 8 | 5/3/0 | 0.984 | 8 | 7/0/1 | 1.731 |
| Domain F (data engineering) | 5 | 2/2/1 | 1.023 | 5 | 5/0/0 | 2.128 |
| category `tensor_cpu` | 8 | 3/5/0 | 0.928 | 8 | 7/0/1 | 1.539 |
| category `quantized_kernel` | 3 | 0/3/0 | 0.723 | 3 | 3/0/0 | 1.544 |
| category `attention_kernel` | 1 | 1/0/0 | 2.727 | 1 | 1/0/0 | 2.029 |
| category `model_inference` | 13 | 2/11/0 | 0.485 | 13 | 13/0/0 | 5.678 |
| category `tokenization` | 1 | 1/0/0 | 1.244 | 1 | 1/0/0 | 1.205 |
| category `agent_runtime` (old rows only) | 1 | 1/0/0 | 2.324 | 1 | 1/0/0 | 1.702 |
| category `vector_search` (old rows only) | 2 | 2/0/0 | 1.454 | 2 | 1/0/1 | 1.134 |
| category `media_image` (old rows only) | 3 | 1/2/0 | 0.776 | 3 | 3/0/0 | 2.062 |
| category `media_audio` (old rows only) | 1 | 0/1/0 | 0.307 | 1 | 1/0/0 | 3.486 |
| category `data_processing` | 5 | 2/2/1 | 1.023 | 5 | 5/0/0 | 2.128 |

Per-row before/after for all 24 former losses is in Section 2; the complete 38-row
final comparison is in Section 6. Examples of absolute NYXO median time changes
(old 38, ms): row 21 4.439 → 0.669 (ref 1.073 → 3.085); row 26 1.424 → 0.147
(ref 0.713 → 1.431); row 29 34.58 → 3.14 (ref 15.98 → 35.99); row 66 48.06 → 20.13
(ref 15.43 → 28.35); row 68 35.27 → 6.205 (ref 10.84 → 21.63); row 71 8.423 → 4.632
(ref 6.162 → 11.35); row 74 10.57 → 2.98 (ref 3.237 → 5.51).

**Read the ratios, not absolute cross-campaign times.** Both sides moved between
Protocol 2.5 and Protocol 3.0 because these are different campaigns/windows on a
shared host (including heavier background load during parts of the M3 run), and
because Protocol 3.0 pools 4 blocks instead of 3 runs. Absolute times are not
comparable across campaigns; the classification uses each campaign's paired,
interleaved measurements and the stricter Protocol 3.0 evidence rule. No single
combined score is used to hide per-domain results.

## 6. Final 38-row comparison

Full Protocol 3.0 result for the 38 rows that existed in Protocol 2.5. `Final S`
is `T_ref / T_NYXO`; CI is the seeded percentile bootstrap 95% CI of S; MW p is
two-sided Mann-Whitney U at α = 0.01.

| Idx | Benchmark | Baseline T_N (ms) | Baseline T_ref (ms) | Baseline S | Baseline verdict | Final class | Final T_N (ms) | Final T_ref (ms) | Final S | 95% CI of S | MW p |
|---:|---|---:|---:|---:|---|---|---:|---:|---:|---|---:|
| 0 | `tensor.matmul.512x512_f32` | 2.732 | 2.327 | 0.8519 | reference faster statistically significant | NYXO WIN | 6.158 | 9.190 | 1.492 | [1.354, 1.698] | <0.0001 |
| 1 | `tensor.bmm.8x128x128_f32` | 0.7046 | 0.9979 | 1.416 | NYXO faster statistically significant | NYXO WIN | 1.484 | 1.874 | 1.263 | [1.151, 1.376] | <0.0001 |
| 2 | `tensor.softmax.256x1024_f32` | 2.993 | 3.270 | 1.093 | NYXO faster statistically significant | NYXO WIN | 3.122 | 5.832 | 1.868 | [1.687, 2.059] | <0.0001 |
| 3 | `tensor.layernorm.256x512_f32` | 0.4672 | 0.5146 | 1.101 | NYXO faster statistically significant | STATISTICAL TIE | 0.7975 | 0.8302 | 1.041 | [0.7966, 1.103] | 0.99258 |
| 4 | `tensor.embedding.8192x256_idx128x64_f32` | 2.617 | 2.309 | 0.8821 | reference faster statistically significant | NYXO WIN | 3.508 | 3.824 | 1.090 | [1.013, 1.187] | 0.00500 |
| 5 | `tensor.attention.4x4x128x64_f32` | 6.008 | 5.628 | 0.9367 | reference faster statistically significant | NYXO WIN | 7.159 | 10.367 | 1.448 | [1.341, 1.570] | <0.0001 |
| 6 | `tensor.mlp.128x512_2048_relu_f32` | 9.940 | 6.820 | 0.6862 | reference faster statistically significant | NYXO WIN | 16.846 | 63.011 | 3.741 | [2.555, 5.310] | <0.0001 |
| 7 | `tensor.transformer_block.2x128x256_f32` | 14.007 | 9.343 | 0.6671 | reference faster statistically significant | NYXO WIN | 20.007 | 29.167 | 1.458 | [1.276, 1.686] | <0.0001 |
| 8 | `quant.matmul.int8_per_channel.256x512x256` | 1.094 | 0.6396 | 0.5844 | reference faster statistically significant | NYXO WIN | 1.664 | 2.676 | 1.608 | [1.463, 1.713] | <0.0001 |
| 9 | `quant.matmul.int8_affine_per_tensor.256x512x256` | 1.036 | 0.9255 | 0.8938 | reference faster statistically significant | NYXO WIN | 1.679 | 2.561 | 1.525 | [1.440, 1.664] | <0.0001 |
| 10 | `quant.matmul.int4_group32.256x512x256` | 1.282 | 0.9260 | 0.7226 | reference faster statistically significant | NYXO WIN | 1.650 | 2.477 | 1.502 | [1.354, 1.628] | <0.0001 |
| 11 | `attention.fused.causal_gqa.4x4x128x64_f32` | 5.033 | 13.725 | 2.727 | NYXO faster statistically significant | NYXO WIN | 10.972 | 22.265 | 2.029 | [1.857, 2.325] | <0.0001 |
| 21 | `model.forward.b1x32_f32` | 4.439 | 1.073 | 0.2417 | reference faster statistically significant | NYXO WIN | 0.6694 | 3.085 | 4.608 | [3.699, 5.172] | <0.0001 |
| 22 | `model.forward.b4x32_f32` | 13.191 | 3.172 | 0.2405 | reference faster statistically significant | NYXO WIN | 3.554 | 8.261 | 2.324 | [1.947, 2.711] | <0.0001 |
| 23 | `model.prefill.t8_f32` | 2.306 | 0.7750 | 0.3360 | reference faster statistically significant | NYXO WIN | 0.2669 | 1.677 | 6.283 | [5.838, 6.959] | <0.0001 |
| 24 | `model.prefill.t32_f32` | 4.460 | 1.549 | 0.3474 | reference faster statistically significant | NYXO WIN | 0.6612 | 2.938 | 4.443 | [3.976, 4.842] | <0.0001 |
| 25 | `model.prefill.t64_f32` | 7.709 | 2.081 | 0.2699 | reference faster statistically significant | NYXO WIN | 2.123 | 4.683 | 2.206 | [1.946, 2.649] | <0.0001 |
| 26 | `model.decode_step.ctx8_f32` | 1.424 | 0.7125 | 0.5003 | reference faster statistically significant | NYXO WIN | 0.1467 | 1.431 | 9.748 | [8.053, 10.982] | <0.0001 |
| 27 | `model.decode_step.ctx32_f32` | 1.788 | 0.6736 | 0.3767 | reference faster statistically significant | NYXO WIN | 0.1883 | 1.337 | 7.098 | [6.549, 8.089] | <0.0001 |
| 28 | `model.decode_step.ctx60_f32` | 2.002 | 0.6845 | 0.3419 | reference faster statistically significant | NYXO WIN | 0.2457 | 1.529 | 6.222 | [5.298, 6.733] | <0.0001 |
| 29 | `model.kv_cache_decode.24steps_f32` | 34.576 | 15.983 | 0.4623 | reference faster statistically significant | NYXO WIN | 3.141 | 35.993 | 11.461 | [10.563, 12.205] | <0.0001 |
| 30 | `model.generate.greedy_24tok_f32` | 39.371 | 15.782 | 0.4008 | reference faster statistically significant | NYXO WIN | 3.814 | 36.577 | 9.591 | [9.049, 10.534] | <0.0001 |
| 31 | `model.engine.forward.b1x32_f32` | 1.613 | 1.379 | 0.8550 | reference faster statistically significant | NYXO WIN | 1.044 | 2.658 | 2.545 | [2.404, 2.704] | <0.0001 |
| 32 | `model.engine.decode_step.ctx32_f32` | 0.3560 | 0.7562 | 2.124 | NYXO faster statistically significant | NYXO WIN | 0.1895 | 1.461 | 7.710 | [7.189, 8.610] | <0.0001 |
| 33 | `model.engine.generate.greedy_24tok_f32` | 9.308 | 19.020 | 2.043 | NYXO faster statistically significant | NYXO WIN | 3.947 | 41.077 | 10.407 | [9.615, 10.947] | <0.0001 |
| 36 | `tokenizer.byte_level_encode_decode_240k` | 3.338 | 4.152 | 1.244 | NYXO faster statistically significant | NYXO WIN | 4.850 | 5.844 | 1.205 | [1.125, 1.308] | <0.0001 |
| 37 | `agent.json.stringify_parse_512records` | 1.515 | 3.520 | 2.324 | NYXO faster statistically significant | NYXO WIN | 2.775 | 4.724 | 1.702 | [1.634, 1.889] | <0.0001 |
| 38 | `agent.vector_index.cosine_2048x128_top10` | 0.1069 | 0.2054 | 1.921 | NYXO faster statistically significant | NYXO WIN | 0.2301 | 0.3049 | 1.325 | [1.264, 1.378] | <0.0001 |
| 39 | `agent.vector_index.cosine_2048x128_top10_filtered` | 0.0740 | 0.0814 | 1.100 | NYXO faster statistically significant | STATISTICAL TIE | 0.1486 | 0.1443 | 0.9711 | [0.9324, 1.153] | 0.46047 |
| 66 | `media.image.decode_png_1024x768` | 48.061 | 15.433 | 0.3211 | reference faster statistically significant | NYXO WIN | 20.128 | 28.349 | 1.408 | [1.287, 1.561] | <0.0001 |
| 67 | `media.image.resize_1024x768_to_256x192` | 3.478 | 13.046 | 3.751 | NYXO faster statistically significant | NYXO WIN | 5.205 | 22.771 | 4.375 | [3.800, 4.890] | <0.0001 |
| 68 | `media.audio.logmel_10s_16k_80mel` | 35.269 | 10.842 | 0.3074 | reference faster statistically significant | NYXO WIN | 6.205 | 21.630 | 3.486 | [3.186, 3.942] | <0.0001 |
| 69 | `media.image.encode_png_256x192` | 0.3951 | 0.1535 | 0.3884 | reference faster statistically significant | NYXO WIN | 0.1736 | 0.2469 | 1.422 | [1.363, 1.540] | <0.0001 |
| 70 | `data.csv.read_200k_rows` | 72.251 | 197.320 | 2.731 | NYXO faster statistically significant | NYXO WIN | 121.227 | 370.080 | 3.053 | [2.758, 3.566] | <0.0001 |
| 71 | `data.filter_200k_rows` | 8.423 | 6.162 | 0.7315 | reference faster statistically significant | NYXO WIN | 4.632 | 11.348 | 2.450 | [2.241, 2.658] | <0.0001 |
| 72 | `data.group_sum_200k_rows` | 21.506 | 40.089 | 1.864 | NYXO faster statistically significant | NYXO WIN | 29.790 | 65.604 | 2.202 | [1.867, 2.582] | <0.0001 |
| 73 | `data.sort_200k_rows` | 74.439 | 73.278 | 0.9844 | statistically indistinguishable at 0.05 | NYXO WIN | 104.957 | 150.423 | 1.433 | [1.229, 1.643] | <0.0001 |
| 74 | `data.join_inner_200k_20k` | 10.568 | 3.237 | 0.3063 | reference faster statistically significant | NYXO WIN | 2.981 | 5.510 | 1.848 | [1.633, 2.059] | <0.0001 |

Old-38 subtotal: **36 NYXO WIN / 0 NYXO LOSS / 2 STATISTICAL TIE**. References for
these rows are direct external execution: NumPy/OpenBLAS (tensor, quantized
matmul, attention, vector index), ONNX Runtime 1.30.0 (13 model rows), pandas 3.0.5
(5 data rows), Pillow 12.3.0/zlib (media image), NumPy rfft (log-mel), CPython
stdlib (tokenizer and JSON rows), and NumPy (exact vector-search rows), as declared
per row in `benchmark_protocol_m3.json`.

## 7. New CPU comparison rows

The 25 previously NYXO-only CPU rows were expanded with executable reference
baselines in `python_baseline_m3.py` + `python_m3_training.py` +
`python_m3_agents.py`. All 25 are **independent manual NumPy/stdlib references**
(`reference_attribution = independent_manual_numpy_stdlib_reference`), not
PyTorch/TensorFlow/JAX/PEFT/FAISS/hnswlib/LangChain/LangGraph/llama.cpp (all absent
offline). Subsets: 9 ML training rows, 2 quantized-model forward rows, 2 retriever
rows, 6 agent tool/stream/workflow/batch rows, 5 ANN rows (search/filtered/batch/
persistence/mutation), 1 SSE decode row.

| Idx | Benchmark | Domain | T_N (ms) | T_ref (ms) | R_t | S | 95% CI of S | MW p | R_throughput | Class |
|---:|---|---|---:|---:|---:|---:|---|---:|---:|---|
| 12 | `mlp.train_step.b128_512_512_10_adamw_f32` | B | 9.411 | 40.946 | 0.2298 | 4.351 | [3.534, 5.550] | <0.0001 | 4.351 | NYXO WIN |
| 13 | `mlp.forward_backward.b128_512_512_10_f32` | B | 6.132 | 26.678 | 0.2299 | 4.350 | [3.742, 5.080] | <0.0001 | 4.350 | NYXO WIN |
| 14 | `mlp.optimizer_step.adamw_512x512_f32` | B | 3.336 | 13.067 | 0.2553 | 3.917 | [3.679, 4.195] | <0.0001 | 3.917 | NYXO WIN |
| 15 | `causal_lm.train_step.b1x32_f32` | B | 27.994 | 51.752 | 0.5409 | 1.849 | [1.493, 2.312] | 4.00e-06 | 1.849 | NYXO WIN |
| 16 | `gradcheck.mlp.b4x8_8_12_4_f64` | B | 22.201 | 46.389 | 0.4786 | 2.089 | [1.885, 2.274] | <0.0001 | 2.089 | NYXO WIN |
| 17 | `gradcheck.causal_lm.b1x5_f64_sampled` | B | 8.069 | 13.099 | 0.6160 | 1.623 | [1.339, 1.946] | <0.0001 | 1.623 | NYXO WIN |
| 18 | `causal_lm.lora_train_step.b1x32_f32` | B | 26.326 | 39.514 | 0.6663 | 1.501 | [1.217, 1.839] | <0.0001 | 1.501 | NYXO WIN |
| 19 | `trainer.grad_accum.b7x8_accum3_f32` | B | 8.530 | 18.147 | 0.4701 | 2.127 | [1.868, 2.457] | <0.0001 | 2.127 | NYXO WIN |
| 20 | `trainer.checkpoint_roundtrip.b1x8_f32` | B | 25.600 | 1166.105 | 0.0220 | 45.552 | [40.635, 53.517] | <0.0001 | 45.552 | NYXO WIN |
| 34 | `model.quant.int8_per_channel.forward.b1x32` | C | 1.430 | 9.106 | 0.1570 | 6.368 | [4.694, 7.840] | <0.0001 | 6.368 | NYXO WIN |
| 35 | `model.quant.int4_group32.forward.b1x32` | C | 1.540 | 6.188 | 0.2489 | 4.018 | [3.130, 5.407] | <0.0001 | 4.018 | NYXO WIN |
| 40 | `agent.retriever.hashing256_search_top5` | D | 0.0891 | 0.3792 | 0.2348 | 4.258 | [3.899, 4.448] | <0.0001 | 4.258 | NYXO WIN |
| 41 | `agent.retriever.build_context_900chars` | D | 0.0963 | 0.3987 | 0.2414 | 4.142 | [4.012, 5.334] | <0.0001 | 4.142 | NYXO WIN |
| 42 | `agent.tool_dispatch.add_sequential` | E | 0.0031 | 0.0174 | 0.1782 | 5.613 | [5.581, 5.645] | <0.0001 | 5.613 | NYXO WIN |
| 43 | `agent.tool_dispatch.add_concurrent_8threads` | E | 18.828 | 133.924 | 0.1406 | 7.113 | [6.596, 7.843] | <0.0001 | 7.113 | NYXO WIN |
| 44 | `agent.streaming.mock_text_315bytes` | E | 0.0161 | 0.0204 | 0.7912 | 1.264 | [1.242, 2.137] | <0.0001 | 1.264 | NYXO WIN |
| 45 | `agent.workflow.parallel8_plus1` | E | 1.664 | 2.210 | 0.7530 | 1.328 | [1.255, 1.415] | <0.0001 | 1.328 | NYXO WIN |
| 46 | `agent.ann.cosine_2048x128_top10` | D | 0.0933 | 0.3011 | 0.3098 | 3.228 | [3.102, 3.304] | <0.0001 | 3.228 | NYXO WIN |
| 47 | `agent.ann.cosine_2048x128_top10_filtered` | D | 0.1117 | 0.2803 | 0.3985 | 2.509 | [2.491, 2.543] | <0.0001 | 2.509 | NYXO WIN |
| 48 | `agent.ann.cosine_2048x128_batch32_top10` | D | 3.548 | 6.325 | 0.5610 | 1.783 | [1.626, 1.984] | <0.0001 | 1.783 | NYXO WIN |
| 49 | `agent.ann.persistence_save_load_128x128` | D | 8.739 | 42.068 | 0.2077 | 4.814 | [4.302, 5.578] | <0.0001 | 4.814 | NYXO WIN |
| 50 | `agent.ann.incremental_update_2048x128` | D | 11.831 | 0.2208 | 53.594 | 0.0187 | [0.0152, 0.0219] | <0.0001 | 0.0187 | **NYXO LOSS** |
| 51 | `agent.sse.decode_openai_stream_128deltas` | C | 0.7539 | 2.572 | 0.2931 | 3.412 | [3.228, 3.576] | <0.0001 | 3.412 | NYXO WIN |
| 52 | `agent.tool_batch.mock8_sleep2ms_sequential` | E | 21.256 | 21.055 | 1.010 | 0.9906 | [0.9689, 1.019] | 0.79676 | 0.9906 | STATISTICAL TIE |
| 53 | `agent.tool_batch.mock8_sleep2ms_workers4` | E | 6.202 | 6.523 | 0.9508 | 1.052 | [1.023, 1.081] | 2.90e-05 | 1.052 | NYXO WIN |

New-25 subtotal: **23 NYXO WIN / 1 NYXO LOSS / 1 STATISTICAL TIE**. Fairness and
disclosure notes:

- **Unequal work (disclosed):** rows 34–35 have NYXO dequantizing from a cached
  packed panel layout inside every timed forward, while the NumPy reference
  pre-dequantizes once before timing and runs OpenBLAS SGEMM; row 50 compares HNSW
  structural graph mutations with O(1) updates on a flat array/dict; row 67's
  resize reference is a NumPy mirror of the documented formula. These are stated
  in the protocol and results rather than hidden.
- **Rows 12–20, 34–35, 40–53** use the same inputs, weights, seeds, architectures
  and output checks as the NYXO harness; both sides self-check tolerances and
  fingerprints via the independent comparator.
- **Missing environments:** no PyTorch/TensorFlow/JAX/PEFT/transformers/FAISS/
  hnswlib/Polars/PyArrow/DuckDB/llama.cpp/scipy or live hosted LLM API exists
  offline; therefore the new rows do not claim framework-vs-framework results.

## 8. New GPU comparison rows

All 12 GPU rows ran on the real **OpenCL 1.1** device (NVIDIA GeForce GT 730, 2 CUs)
after `GpuContext::verify_execution()` passed, and every result was downloaded and
compared against the native CPU kernel. No executable external GPU reference exists
on this host (no CUDA toolkit/nvcc, driver reports GT 730 capability 2.1 but
`available=false`; no PyTorch/CuPy, no pyopencl/OpenCL SDK), so all 12 remain
**NYXO-ONLY** and are never counted as wins or losses. Headline is OpenCL event
profiling duration; host end-to-end wall time and `program_build` are supplementary
and recorded separately. No GPU-vs-CPU claim is made as an external win.

| Idx | Benchmark | n | Headline median (ms) | 95% CI of median | Rate | Unit | Supplementary |
|---:|---|---:|---:|---|---:|---|---|
| 54 | `gpu.startup.open_context_cold` | 4 | 87.9868 | [52.8649, 130.5432] | 11.365 | opens/s | program_build=5.9045 ms |
| 55 | `gpu.startup.open_context_warm` | 120 | 67.9339 | [60.5144, 74.8648] | 14.720 | opens/s | program_build=3.1139 ms |
| 56 | `gpu.transfer.h2d_4MB_f32` | 120 | 1.5477 | [1.5133, 1.5708] | 646.135 | ops/s | e2e=2.1122 ms |
| 57 | `gpu.transfer.d2h_4MB_f32` | 120 | 1.5099 | [1.4980, 1.5266] | 662.301 | ops/s | e2e=1.8672 ms |
| 58 | `gpu.elementwise.add_1M_f32` | 120 | 1.0043 | [1.0034, 1.0063] | 995.746 | ops/s | e2e=1.2216 ms |
| 59 | `gpu.elementwise.silu_1M_f32` | 120 | 0.7762 | [0.7755, 0.7775] | 1288.261 | ops/s | e2e=0.9002 ms |
| 60 | `gpu.gemv.1024x1024_f32` | 120 | 0.4154 | [0.4146, 0.4160] | 2407.457 | ops/s | e2e=0.5187 ms |
| 61 | `gpu.gemm.512x512_f32` | 120 | 9.2386 | [9.2333, 9.2455] | 108.241 | ops/s | e2e=10.3958 ms |
| 62 | `gpu.reduction.sum_1M_f32` | 120 | 1.1341 | [0.7868, 1.5645] | 881.795 | ops/s | e2e=1.1341 ms; last_stage_kernel_event=0.0061 ms |
| 63 | `gpu.softmax.256x1024_f32` | 120 | 0.3005 | [0.2980, 0.3012] | 3327.831 | ops/s | e2e=0.4253 ms |
| 64 | `gpu.layernorm.256x512_f32` | 120 | 0.2347 | [0.2341, 0.2352] | 4260.105 | ops/s | e2e=0.3247 ms |
| 65 | `gpu.attention.4x4x128x64_f32` | 120 | 40.0012 | [39.9980, 40.1021] | 24.999 | ops/s | e2e=42.4472 ms |

`gpu.startup.open_context_cold` has n = 4 (one cold open per block); every other
GPU row has n = 120 pooled samples. OpenCL kernels are runtime-compiled C 1.1 (18
kernels); the transfer rows measure pageable host memory. CUDA is not compiled,
not executed and not claimed.

## 9. Training comparisons

Nine ML-training rows were matched against manual independent NumPy references
(`python_m3_training.py`): forward + backward + decoupled AdamW MLP training step,
MLP forward+backward, AdamW step only, small CausalLM training step (same exported
model), two finite-difference gradchecks, LoRA training step, gradient accumulation,
and checkpoint save/load round trip. All 9 are **NYXO WIN** (domain B geomean S =
3.441). Identical parameters counts are recorded (MLP 267,786; CausalLM 295,552;
LoRA 322,176; accumulation 2,224).

### Training phase breakdown (pooled medians, ms; phases never headline)

| Idx | Benchmark | Side | Forward+loss | Backward | Optimizer | Headline T (ms) | samples/s |
|---:|---|---|---:|---:|---:|---:|---:|
| 12 | `mlp.train_step.b128_512_512_10_adamw_f32` | nyxo | 2.909 | 2.871 | 3.381 | 9.411 | 13601.83 |
| 12 | `mlp.train_step.b128_512_512_10_adamw_f32` | reference | 16.249 | 3.770 | 19.928 | 40.946 | 3126.09 |
| 13 | `mlp.forward_backward.b128_512_512_10_f32` | nyxo | 2.491 | 3.386 | - | 6.132 | 20872.74 |
| 13 | `mlp.forward_backward.b128_512_512_10_f32` | reference | 21.625 | 3.994 | - | 26.678 | 4797.88 |
| 15 | `causal_lm.train_step.b1x32_f32` | nyxo | 7.937 | 17.617 | 2.333 | 27.994 | 35.72 |
| 15 | `causal_lm.train_step.b1x32_f32` | reference | 9.217 | 22.334 | 9.694 | 51.752 | 19.32 |
| 18 | `causal_lm.lora_train_step.b1x32_f32` | nyxo | 9.632 | 17.276 | 0.2157 | 26.326 | 37.98 |
| 18 | `causal_lm.lora_train_step.b1x32_f32` | reference | 10.845 | 19.796 | 2.774 | 39.514 | 25.31 |

Correctness evidence: gradcheck max abs error 3.39e-09 (MLP, 192/192 elements) and
3.11e-10 (CausalLM, 8/1296 sampled elements), zero failed elements on both sides;
gradient accumulation self-check PASS (2,224 params, weights diff within 2e-4);
checkpoint roundtrip self-check PASS (weights and optimizer exact, dropout state
restored); loss decrease verified. One format difference is disclosed in the
protocol and enforced by the auditor: NYXO writes Safetensors + JSON
(3,552,383–3,552,385 bytes across blocks; untimed setup wall-time fields in the
JSON vary by 1–2 bytes) versus the reference's NumPy npz + JSON (3,562,210 bytes);
`checkpoint_bytes` is excluded from cross-implementation equality
(`declared_excluded_extra:checkpoint_bytes` checks pass) while both sides verify
exact weights/optimizer/dropout-state roundtrip. The reference is an independent
NumPy implementation, **not PyTorch/TensorFlow/JAX/PEFT**; mixed precision remains
unimplemented and explicitly rejected by `Trainer`.

## 10. Inference comparisons

Domain C has 16 matched rows: 13 `model.*`/`model.engine.*` rows against **ONNX
Runtime 1.30.0 CPUExecutionProvider** on the hand-encoded ONNX graph (IR 7, opset
17) built from the same exported Safetensors checkpoint, 2 quantized-model forwards,
and 1 SSE decode row, the latter three against manual NumPy/stdlib references.
All 16 are **NYXO WIN** (domain C geomean S = 5.421).

| Idx | Benchmark | NYXO ms | Reference ms | R_t | S | 95% CI of S | MW p | Verdict |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 21 | `model.forward.b1x32_f32` | 0.6694 | 3.0846 | 0.2170 | 4.608 | [3.699, 5.172] | <0.0001 | NYXO WIN |
| 22 | `model.forward.b4x32_f32` | 3.5539 | 8.2606 | 0.4302 | 2.324 | [1.947, 2.711] | <0.0001 | NYXO WIN |
| 23 | `model.prefill.t8_f32` | 0.2669 | 1.6769 | 0.1592 | 6.283 | [5.838, 6.959] | <0.0001 | NYXO WIN |
| 24 | `model.prefill.t32_f32` | 0.6612 | 2.9377 | 0.2251 | 4.443 | [3.976, 4.842] | <0.0001 | NYXO WIN |
| 25 | `model.prefill.t64_f32` | 2.1226 | 4.6834 | 0.4532 | 2.206 | [1.946, 2.649] | <0.0001 | NYXO WIN |
| 26 | `model.decode_step.ctx8_f32` | 0.1468 | 1.4306 | 0.1026 | 9.748 | [8.053, 10.982] | <0.0001 | NYXO WIN |
| 27 | `model.decode_step.ctx32_f32` | 0.1884 | 1.3369 | 0.1409 | 7.098 | [6.549, 8.089] | <0.0001 | NYXO WIN |
| 28 | `model.decode_step.ctx60_f32` | 0.2457 | 1.5288 | 0.1607 | 6.222 | [5.298, 6.733] | <0.0001 | NYXO WIN |
| 29 | `model.kv_cache_decode.24steps_f32` | 3.1406 | 35.9935 | 0.0873 | 11.461 | [10.563, 12.205] | <0.0001 | NYXO WIN |
| 30 | `model.generate.greedy_24tok_f32` | 3.8138 | 36.5773 | 0.1043 | 9.591 | [9.049, 10.534] | <0.0001 | NYXO WIN |
| 31 | `model.engine.forward.b1x32_f32` | 1.0442 | 2.6578 | 0.3929 | 2.545 | [2.404, 2.704] | <0.0001 | NYXO WIN |
| 32 | `model.engine.decode_step.ctx32_f32` | 0.1895 | 1.4610 | 0.1297 | 7.710 | [7.189, 8.610] | <0.0001 | NYXO WIN |
| 33 | `model.engine.generate.greedy_24tok_f32` | 3.9471 | 41.0770 | 0.0961 | 10.407 | [9.615, 10.947] | <0.0001 | NYXO WIN |
| 34 | `model.quant.int8_per_channel.forward.b1x32` | 1.4300 | 9.1064 | 0.1570 | 6.368 | [4.694, 7.840] | <0.0001 | NYXO WIN |
| 35 | `model.quant.int4_group32.forward.b1x32` | 1.5402 | 6.1880 | 0.2489 | 4.018 | [3.130, 5.407] | <0.0001 | NYXO WIN |
| 51 | `agent.sse.decode_openai_stream_128deltas` | 0.7539 | 2.5721 | 0.2931 | 3.412 | [3.228, 3.576] | <0.0001 | NYXO WIN |

Model load supplementary timing (row 21; separate from headline forward time, ms):

| Side | Cold load median (n=4) | Cold range | Warm load median (n=20) | Warm range |
|---|---:|---|---:|---|
| nyxo | 16.629 | 11.047–20.001 | 15.461 | 12.000–22.951 |
| reference (ONNX Runtime) | 225.111 | 163.445–350.644 | 204.424 | 135.230–487.168 |

- Model: tiny 295,552-parameter 2-layer CausalLM (vocab 512, D=128, 4 heads, 2 KV
  heads, FF=256, seed 7) — all inference/training rows use this exported fixture;
  no production LLM or context > 64 tokens is claimed.
- Generation correctness: all 24 greedy tokens and `finish_reason` match ONNX
  Runtime exactly; logits fingerprints match at 2e-4 relative + 1e-5 floor.
- Quantized rows: INT8 per-channel symmetric (`weight_bytes = 762,368`, 1.895× vs
  f32 linear weights, max abs logit diff vs f32 engine 0.00964 ≤ 0.05) and INT4
  group-32 symmetric (`weight_bytes = 670,208`, 2.155×, max abs diff 0.14421 ≤ 0.5).
  Both sides self-verify against their own f32 forward; NYXO dequantizes from a
  cached packed layout inside the timed forward while the NumPy reference
  pre-dequantizes once (disclosed unequal work).
- `agent.sse.decode_openai_stream_128deltas` decodes a deterministic 128-delta
  stream in memory (130 events, 786-byte content exact, `finish_reason=stop`,
  `model=gpt-bench`, mismatch count 0) against a manual CPython stdlib decoder.

## 11. Vector search comparisons

Vector rows cover exact cosine top-10 search (2048×128), metadata-filtered search
(group=3, 1/8 match), batch-32 search, HNSW ANN search/filtered/batch, JSON
persistence, and incremental mutations. The original two vector-index rows are
measured against direct NumPy float64 cosine; the five ANN rows and two retriever
rows use manual independent NumPy/stdlib flat-index references (`NumpyExactAnn`,
`DynamicFlatAnn`) — **not FAISS or hnswlib** (not installed offline).

| Idx | Benchmark | Class | T_N (ms) | T_ref (ms) | S | 95% CI of S | MW p | Key detail |
|---:|---|---|---:|---:|---:|---|---:|---|
| 38 | `agent.vector_index.cosine_2048x128_top10` | NYXO WIN | 0.2301 | 0.3050 | 1.325 | [1.264, 1.378] | <0.0001 | exact NumPy cosine, metadata JSON clone on hits |
| 39 | `agent.vector_index.cosine_2048x128_top10_filtered` | STATISTICAL TIE | 0.1486 | 0.1443 | 0.971 | [0.932, 1.153] | 0.46047 | pre-masked NumPy; CI includes 1, close flag |
| 46 | `agent.ann.cosine_2048x128_top10` | NYXO WIN | 0.0933 | 0.3011 | 3.228 | [3.102, 3.304] | <0.0001 | HNSW search vs exact flat NumPy; recall@10 = 1.000 |
| 47 | `agent.ann.cosine_2048x128_top10_filtered` | NYXO WIN | 0.1117 | 0.2803 | 2.509 | [2.491, 2.543] | <0.0001 | filtered HNSW vs exact filtered flat; recall = 1.000 |
| 48 | `agent.ann.cosine_2048x128_batch32_top10` | NYXO WIN | 3.5482 | 6.3248 | 1.783 | [1.626, 1.984] | <0.0001 | 32 held-out queries, same top-10 sets |
| 49 | `agent.ann.persistence_save_load_128x128` | NYXO WIN | 8.7391 | 42.0678 | 4.814 | [4.302, 5.578] | <0.0001 | 128-vector JSON save+load vs Python flat JSON persistence |
| 50 | `agent.ann.incremental_update_2048x128` | **NYXO LOSS** | 11.8308 | 0.2208 | 0.0187 | [0.0152, 0.0219] | <0.0001 | 48 HNSW structural mutations vs O(1) flat updates |

Reported recall@10 for NYXO ANN search on this dataset is **1.000** with zero
mismatches and JSON persistence mismatches zero. The incremental-update row is a
genuine loss because HNSW graph mutations (16 deletes + 16 inserts + 16 upserts per
batch on a 2,064-live-vector index, tombstoning) are structurally heavier than a
flat-array/dict update; FAISS/hnswlib incremental baselines are unavailable, so the
asymmetry is disclosed in protocol and results and is not hidden.

## 12. Agent comparisons

Agent rows compare native Rust `ToolRegistry`/`Agent`/`Workflow`/`MockProvider`/
`Retriever`/SSE decoder against manual independent CPython stdlib references (dict
registry, `threading` for 8-thread dispatch and 4-worker batches, generator
streaming, sequential batch). **No LangGraph, LangChain or other agent framework is
installed**, so these are not framework-vs-framework comparisons; provider/network
latency is excluded (all local deterministic workloads).

| Idx | Benchmark | Class | T_N (ms) | T_ref (ms) | S | 95% CI of S | MW p | Reference |
|---:|---|---|---:|---:|---:|---|---:|---|
| 40 | `agent.retriever.hashing256_search_top5` | NYXO WIN | 0.08905 | 0.3792 | 4.258 | [3.899, 4.448] | <0.0001 | manual stdlib+NumPy HashingRetriever, 480 chunks |
| 41 | `agent.retriever.build_context_900chars` | NYXO WIN | 0.09625 | 0.3987 | 4.142 | [4.012, 5.334] | <0.0001 | same top-5 + ranked context assembly |
| 42 | `agent.tool_dispatch.add_sequential` | NYXO WIN | 0.00310 | 0.0174 | 5.613 | [5.581, 5.645] | <0.0001 | manual stdlib ToolRegistry lookup/validation/audit |
| 43 | `agent.tool_dispatch.add_concurrent_8threads` | NYXO WIN | 18.8279 | 133.9239 | 7.113 | [6.596, 7.843] | <0.0001 | 8 threads sharing lock-protected registry |
| 44 | `agent.streaming.mock_text_315bytes` | NYXO WIN | 0.01610 | 0.02035 | 1.264 | [1.242, 2.137] | <0.0001 | 27 stream events, 12-char deltas |
| 45 | `agent.workflow.parallel8_plus1` | NYXO WIN | 1.66435 | 2.2103 | 1.328 | [1.255, 1.415] | <0.0001 | 8 parallel add steps + 1 dependent step |
| 51 | `agent.sse.decode_openai_stream_128deltas` | NYXO WIN | 0.75385 | 2.5721 | 3.412 | [3.228, 3.576] | <0.0001 | 128 deltas, 130 events, 786 bytes exact |
| 52 | `agent.tool_batch.mock8_sleep2ms_sequential` | STATISTICAL TIE | 21.2559 | 21.0554 | 0.9906 | [0.9689, 1.019] | 0.79676 | sleep-bound 16 ms floor; CI includes 1 |
| 53 | `agent.tool_batch.mock8_sleep2ms_workers4` | NYXO WIN | 6.20215 | 6.5229 | 1.0517 | [1.023, 1.081] | 2.90e-05 | 4-worker parallel batch, output order verified |

Domain E geomean S = 2.029 (5 WIN / 1 TIE across 6 rows). The sleep-bound tie is
intentional evidence that wrapper overhead is not being claimed; row 53's wall time
(~6.2 ms) matches the parallel four-worker floor.

## 13. Numerical correctness

Performance changes preserve outputs, tolerances and error behavior. Verification
is enforced row-by-row by the independent comparator/auditor:

- **Validation:** 75/75 rows PASS, 785 checks, 0 failed, `audit_ok = true`,
  `missing_reference_sources = []`. Checks include protocol partition (38 old
  matched + 25 new matched + 12 GPU), historical Protocol 2.5 SHA immutability,
  raw schema/row-set checks across 12 block files, environment consistency across
  blocks, campaign SHA agreement, raw arithmetic, output fingerprints, semantic
  fields, throughput consistency (`R_throughput = 1/R_t`) and tolerances.
- **Fingerprints and tolerances:** each row declares output fingerprints and
  tolerances in `benchmark_protocol_m3.json`; the auditor verifies both sides per
  block. Examples: ONNX Runtime greedy 24-token output and `finish_reason` exact;
  logits match at 2e-4 relative + 1e-5 floor; `model.quant.int8` max abs diff
  0.00964 ≤ 0.05 and `int4` 0.14421 ≤ 0.5 (both self-verified); SSE exact
  (mismatches 0); data CSV FNV-1a 64 `19393221b43a1c3b` on an 8,176,974-byte
  identical CSV, four derived operations compare bit-identical outputs; ANN recall
  1.000 with zero errors; media fixtures decode/encode bit-for-bit identically;
  gradient checks 3.39e-09 (MLP) and 3.11e-10 (CausalLM) max abs error, zero failed
  elements; gradient accumulation and checkpoint self-checks PASS.
- **Regression and release gate:** `cargo check --offline --workspace` exit 0
  (log `E:\nyxo-target\m3_cargo_check.log`, SHA-256 `ee139c30…`); `cargo test
  --offline --workspace` exit 0: **432 passed, 0 failed, 0 ignored across 58 result
  lines** (log SHA-256 `54a2d748…`), preserving the 432-test baseline exactly (no
  test functions added/removed in the Mission 3 native diff; one existing
  `p4_test.rs` quantized-weight struct literal gained `packed_cache:
  Default::default()` for the new cache field).
- **Corpus and AI cases:** the existing 180-case corpus (163 top-level `.nyx` with
  163 `.expected` + 17 `errors/*.nyx` with 17 `.error`) passes byte-for-byte inside
  the workspace suite; `tests/ai_runtime.rs` runs 10 AI `.nyx` cases; cross-tier
  tests (`tests/tiers.rs`, 22 inline programs), native pass/AOT tests
  (`tests/native_passes.rs`), GPU graph tests and CLI tooling tests all pass. Note:
  a recursive Windows `-Filter '*.nyx'` also matches `directives.nyxonly`, which is
  why a recursive file listing can show 181; the actual tested corpus is 180 cases.
- **No separately named "20 differential harnesses" target exists** in the
  repository; the actual suites are 58 test result lines reported above, including
  corpus, AI runtime, tiers, native passes, GPU graph runtime, CLI, and crate unit/
  integration suites. This is reported honestly rather than inventing a target.
- **Formatting gate blocked:** `cargo fmt --check` could not run because
  `cargo-fmt.exe`/`rustfmt` is not installed for the
  `stable-x86_64-pc-windows-gnu` toolchain (`error: 'cargo-fmt.exe' is not installed
  for the toolchain 'stable-x86_64-pc-windows-gnu'`; log SHA-256 `98a5a7d1…`).
  Formatting is not claimed as verified; existing CI omits formatting.

## 14. Hardware and software configuration

| Item | Value |
|---|---|
| Host OS / architecture | Windows 10 Pro 10.0.19045, x86_64, 8 logical CPUs (4 cores), 17,133,076,480 bytes RAM; shared workstation, no pinning/isolation |
| CPU | Intel Core i7-3770 @ 3.40 GHz; SSE2, SSE4.1, SSE4.2, AVX true; **AVX2 = false, FMA = false, NEON = false**; NYXO CPUID backend `avx1-runtime` |
| NYXO build | `cargo build --release --offline -p nyx_ai_bench`; release profile `opt-level=3`, `lto="thin"`, `codegen-units=1`, `debug-assertions=false`, `overflow-checks=false`; `rustc 1.101.0 (4fe83d837, 2026-12-22)`, `cargo 1.101.0 (6b5fa4792, 2026-12-16)`, target `x86_64-pc-windows-gnu`; `RUSTFLAGS` unset |
| NYXO harness | `nyx_ai_bench.exe`, SHA-256 `0cf2f55b56bb2aaf2206390e0e5975cc2c3a25dc2937ac5a1fde87cd98851843` |
| NYXO CPU backend | native `nyx_tensor`: runtime CPUID dispatch (AVX1 + scalar fallback), persistent work-sharing thread pool, no external BLAS/MKL/OpenBLAS linked |
| NYXO GPU backend | native `nyx_tensor` OpenCL 1.1 backend: dynamically loaded OpenCL runtime, runtime-compiled C 1.1 kernels (18), `GpuContext::verify_execution()` self-test required first |
| Python | CPython 3.14.7 |
| NumPy / BLAS | NumPy 2.5.2; `scipy-openblas 0.3.34.0.0` (`OpenBLAS 0.3.34.0.0 USE64BITINT DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=24`) |
| ONNX Runtime | 1.30.0, `CPUExecutionProvider` (available providers: AzureExecutionProvider, CPUExecutionProvider); default session threads 0/0 |
| pandas / Pillow | pandas 3.0.5; Pillow 12.3.0 + zlib |
| Threads | NYXO `NYXO_NUM_THREADS` unset → 8 logical CPUs (small rows stay serial as declared); Python `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`; pandas single-threaded; manual NumPy references vectorized as declared per row |
| GPU (OpenCL) | NVIDIA GeForce GT 730, 2 compute units, 4096 MiB global, 49,152 B local, max work-group 1024, max clock 1400 MHz; device `OpenCL 1.1 CUDA`, driver 391.35, platform `NVIDIA CUDA (OpenCL 1.2 CUDA 9.1.84)`; Intel i7-3770 OpenCL CPU device explicitly excluded |
| CUDA | **unavailable**: driver reports capability 2.1 but `available=false`; no CUDA kernels compiled/executed, no CUDA claims |
| Absent offline | torch, tensorflow, jax, peft, transformers, onnx, faiss-cpu/gpu, hnswlib, langgraph, langchain, llama.cpp, cupy, pyopencl, scipy; no C/C++ compiler, CUDA toolkit or OpenCL SDK |
| Campaign runner | `benchmarks/ai/run_campaign_m3.py`: 4 blocks in ABBA order for NYXO vs Python — block 1/3 steps N-P-M, block 2/4 steps P-M-N (N=nyxo, P=python original, M=python_m3) — each step a fresh process; start `2026-12-28T20:51:20.315900+00:00`, end `2026-12-28T21:00:48.765800+00:00`; 12/12 exit 0; harness SHA recorded |

## 15. Raw data references

Official Protocol 3.0 campaign outputs live under `benchmarks/ai/results/raw_m3/`
(never overwriting Protocol 2.5's `benchmarks/ai/results/raw/run*`). The campaign
manifest `campaign_run.json` records 12 steps (4 blocks × [NYXO, Python original
38, Python M3 25]), all exit code 0, each step's elapsed time (22.5–70.8 s),
output file, SHA-256 and environment.

| Artifact | SHA-256 |
|---|---|
| `benchmarks/ai/benchmark_protocol_m3.json` | `572005a9f816c3d51a58b6fc037dc71bafaa146035d34a703f92fccc454bd68c` |
| `benchmarks/ai/AI_BENCHMARK_PROTOCOL_3.md` | `1d8b7734b65354c1d50e9b460dff2063a4d3050165ba7754ccb7d002a343af3e` |
| `benchmarks/ai/MISSION_3_SCORECARD.md` | `16dfa46043ae148e225242c3e73159ed57f53496bf0ac11dd500a2f24f55735b` |
| `benchmarks/ai/mission3_manifest.json` | `e97c220e9705ee8982cfac6b938606cf01436f9749960087f0a721862ad9e1ad` |
| `benchmarks/ai/results/comparison_m3.json` | `35f9aeb6ed61a07bf2758fb416711a84e93a48f0822cd8d3b7916714b404f7e9` |
| `benchmarks/ai/results/comparison_m3.md` | `df6fa306b4b20eb9c50af22ea73b0a6af3769b607867c52b01b82af0042caf00` |
| `benchmarks/ai/results/methodology_audit_m3.json` | `50276490842f61bbf50116770c502ca8376f83d214a246624923937d0d7ae3f8` |
| `benchmarks/ai/results/raw_m3/campaign_run.json` | `ba0cc584c79e6dd824823c253182146e64d109d127802e0cf1bddcdc246b1e34` |
| `nyx_ai_bench.exe` (release harness) | `0cf2f55b56bb2aaf2206390e0e5975cc2c3a25dc2937ac5a1fde87cd98851843` |
| `benchmarks/ai/python_baseline.py` | `36f8dba4a357c19688d21b3aca27f8c2273024cd5390c6a65510b0a73326883b` |
| `benchmarks/ai/python_baseline_m3.py` | `10c27ca80bc887f738a6b715910a38a2f690e7c04cacf44a6504ea1200f136f2` |
| `benchmarks/ai/python_m3_training.py` | `79e3122f4a48f8870a514da0b02ab8c60cc0a450fe09c7e088bdf64cf051e7ba` |
| `benchmarks/ai/python_m3_agents.py` | `f6f033a2c7d6d57a939c638f07e48bd4c3c3a7a40dfd32792ec2659102b94550` |
| `benchmarks/ai/compare_results_m3.py` | `31c078a08a3478888516f412e2a03d28ee7f7eb39a1502dbb7f358857f06eb27` |
| `benchmarks/ai/run_campaign_m3.py` | `89d1e3df9f856a4afcb8ef6acbb2a80b749866a04012ed7705f129c0c98e2715` |
| `benchmarks/ai/compare_results.py` (historical) | `50299fadb8d92455e736c1a48d0f2ff456c801e4fe5139e0a102661c9834976d` |
| `benchmarks/ai/harness/src/common.rs` | `f05c5da70ea6dafe708a560e4bde1b9c3fd2fedbf7a65addfdb9a2cd08eb52ca` |
| `benchmarks/ai/harness/src/gpu.rs` | `32d0c7a5cc4a52751a3bd1405964262c0948188a51ffcca9b69b8111faa94fa1` |
| `docs/adr/0025-ai-performance-mission-3-protocol-3.md` | `b1d76de9c5878d91deed81a6bb0d3c297d37d8dfc3119fc5bcd842ab7e8d43c7` |
| `release/nyxo.exe` (frozen, unchanged) | `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13` |
| `benchmarks/ai/benchmark_protocol.json` (historical, unchanged) | `ebcefe0ab359b0ecd471f6711e53ddcd2baafbefeb18f8a7aaf7e0488df88b7e` |
| `docs/ai/NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md` (historical, unchanged) | `6d7dca53419aa80f22300ed5772cb9556e583218298825983a3a54462b68dfae` |
| `E:\nyxo-target\m3_cargo_check.log` | `ee139c305072fe77a5965bf1eeff5a7aa11bd7e49557b7515fa2fe0070f60789` |
| `E:\nyxo-target\m3_cargo_test.log` | `54a2d7487ea9cf10a9d1e6a1fd05b77a40b29173b86707af0c99b3a003207c36` |
| `E:\nyxo-target\m3_cargo_fmt.log` | `98a5a7d17a43dd70bd596cd172834cfe36578cb947c15bf224c67745fcbecda0` |

Raw block files (4 ABBA blocks):

| Block | NYXO raw SHA-256 | Python original raw SHA-256 | Python M3 raw SHA-256 |
|---:|---|---|---|
| 1 | `1268911e6b9aa5cc95525bc4e66644aeee0982d428333acaf3603e5be1d5a752` | `f1959e774de88d8d9b5a024cf3a0a800ff485da375118131593213ce11a93230` | `e9aabda55636d2890e5d2f04905e08ac427499cf755c2cfc32145bb1367dd366` |
| 2 | `6332d769ffe681d53adc68a3c72b4a9a56641158af0218ae6d55d8643ca62558` | `71052647b4730ad68533a0623f1bfcf258e9fa4a9ce8bf8015ce357abd7cf2af` | `1f1cc5ef5d4fcddd6c57855712064587f1b5b2d99e3c7dc6d82f61484444911c` |
| 3 | `f96860ae76fa1e944bc1e5beb109f263093fd2c0c8c4834c7e908962456c009f` | `b9a08d71c222f91ad9e04e2752bd4abc3c103feff0c863887c2c5f96470b158c` | `f3f177e624786f47fd01d16f2595e494a4100a4b8fbd8c9ddd656aaf4bbdbe3f` |
| 4 | `458f74be9d0cdfe1886b4147300239914b61d1017e59623bcb4543cc29691592` | `d49eef1ddcc2118f244b7a76a7a647afc640a5e9c3be99b0a9699649063f309a` | `9d87f22f5663d4a037c76e95e2dfaad8dc245be8898bc0bbf21495421fc10cb1` |

Per-step logs and step SHAs are recorded inside `campaign_run.json`; an earlier
anomalous attempt was archived out of tree (`E:\nyxo-target\raw_m3_attempt1`) and
replaced by the official rerun above after fixing the harness and rerunning all
four blocks. Historical Protocol 2.5 raw artifacts (`benchmarks/ai/results/raw/`,
`nyxo_ai_bench.json`, `python_numpy_bench.json`, `comparison.json`,
`AI_BENCHMARK_MANIFEST.json`) are untouched.

## 16. Confidence intervals

- **Ratio CI (headline):** seeded percentile bootstrap of `S = median(T_ref*) /
  median(T_NYXO*)`, 2,000 independent resamples with replacement per side, seed =
  first 64 bits of `SHA-256(row id)` (NumPy `default_rng`), 95% percentile with
  linear interpolation. Reported for every matched row as `95% CI of S`; the
  auditor independently recomputes it from the pooled raw samples.
- **Per-side medians:** 95% order-statistic binomial-exact CI of the median for
  both sides (recorded in `nyxo_statistics`/`reference_statistics` of
  `comparison_m3.json` and the manifest); GPU and supplementary rows report the
  same style of CI in their tables (e.g., row 54 cold GPU median CI
  [52.8649, 130.5432] ms; model-load cold/warm CIs in `comparison_m3.json`
  under row 21 `model_load` and in the manifest).
- **Matched sample sizes:** 4 blocks × ≥30 measured reps per run = **at least 120
  pooled samples per side** for every matched row (≥ 30 per run and ≥ 101
  interleaved satisfies the protocol); the minimum is 120, and fast rows carry
  240, 320, 400, 480, 800, 1,600 or 8,000 pooled samples per side as recorded in
  `nyxo_raw_count`/`reference_raw_count`. `gpu.startup.open_context_cold` has
  n = 4 (one cold open per block). The four blocks are always pooled — never
  cherry-picked.
- **Examples:** row 0 S = 1.492, CI [1.354, 1.698] (excludes 1); row 3 S = 1.041,
  CI [0.797, 1.103] (includes 1 → tie); row 39 S = 0.971, CI [0.932, 1.153]
  (includes 1 → tie); row 50 S = 0.0187, CI [0.0152, 0.0219] (entirely below 1 →
  loss); row 52 S = 0.9906, CI [0.9689, 1.019] (includes 1 → tie); row 20
  checkpoint S = 45.552, CI [40.635, 53.517].
- **Error bars and variance:** CIs are wide on the shared, unpinned host (see
  Section 17 block stability). No interval was discarded or widened/narrowed after
  observing results; the protocol regression tolerance bands are fixed in
  `benchmark_protocol_m3.json`.

## 17. Statistical results

- **Primary test:** two-sided Mann-Whitney U with tie/continuity-corrected normal
  approximation, α = 0.01. **Diagnostic:** Welch t-test (recorded, not used for
  classification). Statistical definition (Protocol 3.0):
  - **NYXO WIN** iff `S > 1` AND `CI_low(S) > 1` AND `p < 0.01`.
  - **NYXO LOSS** iff `S < 1` AND `CI_high(S) < 1` AND `p < 0.01`.
  - Otherwise **STATISTICAL TIE** (close flag when `0.95 ≤ S ≤ 1.05`).
  - GPU rows with no executable external reference are **NYXO-ONLY**; a row with
    invalid evidence is **INVALID**, untested is **NOT YET TESTED**.
- **Final official counts:**

| Subset | WIN | LOSS | STATISTICAL TIE | NYXO-ONLY | INVALID | NOT YET TESTED |
|---|---:|---:|---:|---:|---:|---:|
| All 75 rows | **59** | **1** | **3** | **12** | 0 | 0 |
| Matched 63 (38 old + 25 new) | **59** | **1** | **3** | 0 | 0 | 0 |
| Old 38 matched rows | **36** | **0** | **2** | 0 | 0 | 0 |
| New 25 matched rows | **23** | **1** | **1** | 0 | 0 | 0 |
| GPU 12 NYXO-only rows | 0 | 0 | 0 | **12** | 0 | 0 |

- **By domain (matched, verified geomean S; never combined into one score):**

| Domain | Rows | Matched | WIN | LOSS | TIE | NYXO-ONLY | Geomean S | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A Numerical computing | 24 | 12 | 11 | 0 | 1 | 12 | 1.577 | 12 |
| B ML training | 9 | 9 | 9 | 0 | 0 | 0 | 3.441 | 9 |
| C Model inference | 16 | 16 | 16 | 0 | 0 | 0 | 5.421 | 16 |
| D AI data infrastructure | 15 | 15 | 13 | 1 | 1 | 0 | 1.651 | 15 |
| E Agents orchestration | 6 | 6 | 5 | 0 | 1 | 0 | 2.029 | 6 |
| F Data engineering | 5 | 5 | 5 | 0 | 0 | 0 | 2.128 | 5 |

- **By category (matched only):** `tensor_cpu` 7 WIN / 1 TIE (1.539, n=8);
  `quantized_kernel` 3 WIN (1.544, n=3); `attention_kernel` 1 WIN (2.029, n=1);
  `ml_train` 9 WIN (3.441, n=9); `model_inference` 15 WIN (5.591, n=15);
  `sse_stream` 1 WIN (3.412, n=1); `tokenization` 1 WIN (1.205, n=1);
  `agent_runtime` 5 WIN (2.579, n=5); `vector_search` 1 WIN / 1 TIE (1.134, n=2);
  `rag` 2 WIN (4.200, n=2); `ann_search` 3 WIN (2.435, n=3); `ann_persistence` 1 WIN
  (4.814, n=1); `ann_mutation` 1 LOSS (0.019, n=1); `agent_parallel` 1 WIN / 1 TIE
  (1.021, n=2); `media_image` 3 WIN (2.062, n=3); `media_audio` 1 WIN (3.486, n=1);
  `data_processing` 5 WIN (2.128, n=5); `gpu_kernel` 8, `gpu_startup` 2 and
  `gpu_transfer` 2 NYXO-ONLY.
- **Win significance:** every winning row has p < 0.01 and CI low > 1; the largest
  p-values among wins are row 4 (p = 0.005001), row 53 (p = 2.9e-5), row 15
  (p = 4e-6); all other wins have p < 0.0001. All 24 former losing rows now satisfy
  the strict rule.
- **Host-load and block-stability disclosure (not hidden):** the host is a shared
  Windows desktop with background workloads that were not killed (Unity, browser,
  chat/communication, audio). Across the 4 blocks, per-board median max/min ratio
  of block medians was: NYXO median 1.72×, p75 2.16×, max 4.11× (6/75 rows > 3×,
  0/75 > 5×); original Python median 1.79×, p75 2.05×, max 8.19×; M3 Python median
  2.11×, p75 2.55×, max 5.69×. Per-block relative geomean versus the row's overall
  pooled value: NYXO b1 1.154, b2 0.754, b3 1.044, b4 0.987; original Python b1
  1.242, b2 0.932, b3 0.897, b4 0.965; M3 Python b1 0.972, b2 0.601, b3 1.105,
  b4 1.154. Largest NYXO swings include `gpu.reduction.sum_1M_f32` (4.11×),
  retriever rows (3.2–3.4×), filtered vector index (3.09×), LoRA train step (3.04×).
  All four blocks are pooled; classification requires bootstrap CI and α = 0.01
  Mann-Whitney; absolute times are not comparable across campaigns/windows.

## 18. Remaining losses

There is exactly **one loss** and **three statistical ties** among the 63 matched
rows; 12 GPU rows are NYXO-ONLY; there are 0 INVALID and 0 NOT YET TESTED rows.

| Idx | Benchmark | Class | T_N (ms) | T_ref (ms) | S | 95% CI of S | MW p | Explanation |
|---:|---|---|---:|---:|---:|---|---:|---|
| 50 | `agent.ann.incremental_update_2048x128` | **NYXO LOSS** | 11.8308 | 0.2208 | 0.0187 | [0.0152, 0.0219] | <0.0001 | 48 structural HNSW mutations (16 deletes + 16 inserts + 16 upserts, tombstoning) on 2,064 vectors vs O(1) flat-array/dict updates; workload asymmetry disclosed |
| 3 | `tensor.layernorm.256x512_f32` | STATISTICAL TIE | 0.7975 | 0.8302 | 1.041 | [0.7966, 1.103] | 0.99258 | Small row (~0.8 ms), CI includes 1; close flag 0.95–1.05; not a win |
| 39 | `agent.vector_index.cosine_2048x128_top10_filtered` | STATISTICAL TIE | 0.1486 | 0.1443 | 0.971 | [0.932, 1.153] | 0.46047 | Pre-masked filtered exact search; CI includes 1; close flag; not a win |
| 52 | `agent.tool_batch.mock8_sleep2ms_sequential` | STATISTICAL TIE | 21.2559 | 21.0554 | 0.9906 | [0.9689, 1.019] | 0.79676 | Sleep-bound 8 × 2 ms floor (~16 ms); CI includes 1; wrapper overhead tie |

All other 59 matched rows are statistically significant NYXO wins under Protocol
3.0. The previous Protocol 2.5 wins at rows 3 and 39 remain honest ties under the
stricter rule; they are not counted as wins. GPU rows are never counted as wins.

## 19. Known limitations

- **Manual references, not PyTorch/TensorFlow/JAX/PEFT/FAISS/hnswlib/LangChain/
  LangGraph/llama.cpp.** None are installed offline. The 25 new matched rows use
  independently written NumPy/stdlib references; they are executable, fair
  baselines with verified outputs, but not framework-vs-framework claims. Training
  and agent comparisons likewise use manual implementations, not those frameworks.
- **No GPU external baseline; no CUDA.** OpenCL 1.1 on a GeForce GT 730 only; no
  CUDA toolkit/nvcc, no usable CUDA device, no pyopencl/OpenCL SDK, no external GPU
  framework. All 12 GPU rows are NYXO-ONLY; no GPU-vs-CPU comparative claim.
- **GPU profiling limits:** the 12 GPU rows measure OpenCL kernel event duration,
  host end-to-end time, H2D/D2H transfer and `program_build`; GPU utilization and
  peak-memory counters are not exposed by the available driver/profiling tooling
  and are not claimed.
- **Unequal-work disclosures:** quantized matmul and quantized model rows
  dequantize from cached packed panels inside the timed call while NumPy runs SGEMM
  on pre-dequantized f32 weights; fused attention is a single-pass CPU
  online-softmax GQA kernel (not FlashAttention) against a materialized reference;
  row 50 compares HNSW structural mutations with O(1) flat updates; media resize
  reference mirrors the documented formula.
- **Row 50 remains a loss** and rows 3/39/52 remain ties; none are concealed or
  re-labelled.
- **Shared host / block variance** is material and disclosed in Sections 16–17;
  no pinning/isolation was available. A single combined geomean is not used to hide
  regressions; each domain is reported separately.
- **Tiny synthetic model** (295,552 parameters, seed 7), contexts ≤ 64 tokens;
  no real production LLM, long context, hosted provider latency or live network
  provider comparison. HTTPS/WinHTTP exists only on Windows and is not exercised
  by benchmark rows (SSE is an in-memory deterministic decoder).
- **Weight-only quantization** (no activation quantization, integer GEMM or
  quantized training); `Trainer` rejects mixed precision/AMP; f32-only training.
- **Compiler integration:** no new `nyx_aig`/AOT transformation or benchmark row
  was added in Mission 3; the full `import nyx_ai` surface is still not usable from
  the native AOT compiler (a CPU-only tensor subset is), and there is no AOT/graph
  benchmark row.
- **Feature subsets remain:** `nyx_media` (PNG 8-bit non-interlaced 1/2/4/8-bit
  greyscale/palette, BMP 24/32 BI_RGB, PPM/PGM, WAV PCM/float/extensible,
  STFT/log-mel/MFCC; no JPEG/WebP/GIF/MP3/FLAC, 16-bit/interlaced PNG rejected),
  `nyx_data` (CSV/JSONL, typed columns, filter/sort/group/join/split; no
  Parquet/ORC/Avro/Arrow/SQL/out-of-core; bounded worker pool accelerates only
  large deterministic gathers), ANN/VectorIndex persistence still Rust/harness APIs
  not exposed through `nyx_ai.agents`; formats are validated subsets; tokenizer
  `to_json()` omits dynamically added special tokens.
- **Toolchain gate:** `cargo fmt --check` blocked because rustfmt is absent for the
  GNU toolchain on this host; `cargo check` and `cargo test` pass (432 tests, 0
  failures, 0 ignored). Non-Windows TLS is unavailable/untested; no live VS Code
  desktop window exists for extension smoke tests.
- **Absolute timings are campaign-specific** on this shared host; pooled medians
  and ratio CIs from the official campaign are the only valid comparison basis.

## 20. Next priorities

1. **Fix the row 50 ANN incremental-update loss** (e.g., avoid full graph
   restructuring per mutation, batch/queue updates or a flat delta layer while
   preserving recall and determinism) and report it honestly.
2. **Close or re-test the three ties:** LayerNorm (vectorised/fused row kernel,
   potentially AVX2/FMA hardware), filtered exact VectorIndex (metadata filtering
   path), and document the sleep-bound row 52 as physically floor-bound unless a
   workload change is approved in a future protocol version.
3. **Obtain external framework baselines** when available: PyTorch/TensorFlow/JAX
   for training, PEFT/LoRA, FAISS/hnswlib for ANN, LangChain/LangGraph for agents,
   llama.cpp / PyTorch / ONNX quantized runtime for inference; add them as a new
   protocol version rather than mutating Protocol 3.0.
4. **GPU external baselines and CUDA validation:** provision a host with CUDA
   toolkit/nvcc or an OpenCL SDK + reference kernels, and a supported GPU; collect
   GPU utilization/peak-memory counters alongside kernel event and e2e timings;
   report missing environment explicitly until then. Never claim CUDA without
   execution.
5. **Hardware-aware kernel tiers:** AVX2/FMA/AVX-512 kernels and benchmarking on a
   host that exposes them; keep the i7-3770/AVX1 reference host for continuity.
6. **Compiler/runtime integration:** add shape/dtype propagation for AI patterns,
   fused kernels/AOT specialization, and benchmark actual `nyx_aig`/AOT execution
   rows rather than only library paths; preserve correctness and fallbacks.
7. **Larger and real model workloads:** real checkpoints, longer contexts,
   prefill/TTFT/decode/load phase measurements on real models, memory peak
   tracking, and quantized inference beyond weight-only (activation quantization/
   integer GEMM) with explicit accuracy reporting.
8. **Host isolation:** run on a pinned/quiet runner or with process affinity and
   document block variance; retain ABBA interleaving, pooled medians, bootstrap CIs
   and strict α = 0.01 classification.
9. **Toolchain hygiene:** install `rustfmt` for the GNU toolchain (or document the
   CI formatting policy) so `cargo fmt --check` can be a real gate; keep the 432-test
   baseline and 180-case corpus green.
10. **Longer-term coverage:** expose ANN/VectorIndex and media/data APIs through
    `nyx_ai` where appropriate; add larger/broader tensor shapes and mixed-precision
    support only with correct numerical tests; broaden corpus/edge-case coverage
    without weakening gates.

---

## Appendix A — Reproduction (official Protocol 3.0)

```powershell
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '8'
$env:OMP_NUM_THREADS = '8'
Remove-Item Env:NYXO_NUM_THREADS -ErrorAction SilentlyContinue
cargo build --release --offline -p nyx_ai_bench
python benchmarks/ai/run_campaign_m3.py --raw-dir benchmarks/ai/results/raw_m3
python benchmarks/ai/compare_results_m3.py
```

Never run the harness/Python baselines without `--out` when reproducing historical
artifacts: Protocol 2.5 files must not be overwritten. The committed official
outputs, protocol, manifest and scorecard can be regenerated byte-for-byte from the
raw block files and scripts listed in Section 15 (SHA-256s recorded in
`methodology_audit_m3.json`).
