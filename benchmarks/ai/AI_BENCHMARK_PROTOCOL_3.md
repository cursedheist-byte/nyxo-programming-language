# NYXO AI Benchmark Protocol 3.0 — Mission 3: Operation Dominance

Status: **frozen for the Mission 3 campaign** (`benchmark_protocol_m3.json`, protocol_version `3.0`).
Supersedes Protocol 2.5 for new measurements only. Protocol 2.5 files, raw data,
manifest and reports remain byte-for-byte untouched.

- Machine-readable protocol: `benchmarks/ai/benchmark_protocol_m3.json` (authoritative for every row's dims, tolerance, self-check and validation object).
- Historical protocol (must not change): `benchmarks/ai/benchmark_protocol.json` (Protocol 2.5, SHA-256 `ebcefe0ab359b0ecd471f6711e53ddcd2baafbefeb18f8a7aaf7e0488df88b7e`).
- Historical report (must not change): `docs/ai/NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md` (Protocol 2.5, SHA-256 `6d7dca53419aa80f22300ed5772cb9556e583218298825983a3a54462b68dfae`).
- Historical raw results (`benchmarks/ai/results/raw/run*`, `nyxo_ai_bench.json`, `python_numpy_bench.json`, `comparison.json`, `comparison.md`, `AI_BENCHMARK_MANIFEST.json`) are never rewritten by Protocol 3.0 tooling.
- Protocol 3.0 writes only new `*_m3` artifacts (`benchmarks/ai/results/raw_m3/`, `results/comparison_m3.json`, `results/comparison_m3.md`, `results/methodology_audit_m3.json`, `mission3_manifest.json`, `MISSION_3_SCORECARD.md`).

## 1. Scope and row partition

75 rows across six separately scored domains:

| Domain | Rows | Matched | NYXO-only |
|---|---:|---:|---:|
| `A_numerical_computing` | 24 | 12 | 12 GPU (indices 54–65, `gpu.*` category; still scored inside Domain A) |
| `B_machine_learning_training` | 9 | 9 | 0 |
| `C_model_inference` | 16 | 16 | 0 (15 `model_inference` + 1 `sse_stream`) |
| `D_ai_data_infrastructure` | 15 | 15 | 0 (tokenizer/JSON/vector indices 36–39, retriever 40–41, ANN 46–50, media 66–69) |
| `E_agents_orchestration` | 6 | 6 | 0 |
| `F_data_engineering` | 5 | 5 | 0 |
| **Total** | **75** | **63** | **12** |

More precisely, the 75 protocol rows are partitioned as:

- **38 original matched rows from Protocol 2.5**: tensor/quant/attention (indices 0–11), model/engine inference (21–33), tokenizer/JSON/vector index (36–39), media/data (66–74). These carry over the exact Protocol 2.5 workloads, dims, inputs, dtypes, precision and tolerances, now re-measured under the stronger Protocol 3.0 schedule.
- **25 newly matched rows** (previously NYXO-only CPU rows): training/gradcheck/optimizer/checkpoint (12–20), quantized model inference (34–35), retriever/agent/streaming/ANN/SSE/tool-batch (40–53). Each gets an executable independent NumPy/stdlib reference and a full validation object.
- **12 GPU rows** (54–65, `A_numerical_computing`, category `gpu_*`): real OpenCL 1.1 execution on the NVIDIA GeForce GT 730. No executable external GPU reference exists on this host, so these rows are `reference_available=false` and can only be classified `NYXO-ONLY` (never wins or losses).

Row-index map (authoritative order in `benchmark_protocol_m3.json`):

| Index | ID |
|---:|---|
| 0–7 | `tensor.matmul.512x512_f32`, `tensor.bmm.8x128x128_f32`, `tensor.softmax.256x1024_f32`, `tensor.layernorm.256x512_f32`, `tensor.embedding.8192x256_idx128x64_f32`, `tensor.attention.4x4x128x64_f32`, `tensor.mlp.128x512_2048_relu_f32`, `tensor.transformer_block.2x128x256_f32` |
| 8–10 | `quant.matmul.int8_per_channel.256x512x256`, `quant.matmul.int8_affine_per_tensor.256x512x256`, `quant.matmul.int4_group32.256x512x256` |
| 11 | `attention.fused.causal_gqa.4x4x128x64_f32` |
| 12–20 | `mlp.train_step.b128_512_512_10_adamw_f32`, `mlp.forward_backward.b128_512_512_10_f32`, `mlp.optimizer_step.adamw_512x512_f32`, `causal_lm.train_step.b1x32_f32`, `gradcheck.mlp.b4x8_8_12_4_f64`, `gradcheck.causal_lm.b1x5_f64_sampled`, `causal_lm.lora_train_step.b1x32_f32`, `trainer.grad_accum.b7x8_accum3_f32`, `trainer.checkpoint_roundtrip.b1x8_f32` |
| 21–33 | `model.forward.b1x32_f32`, `model.forward.b4x32_f32`, `model.prefill.t8_f32`, `model.prefill.t32_f32`, `model.prefill.t64_f32`, `model.decode_step.ctx8_f32`, `model.decode_step.ctx32_f32`, `model.decode_step.ctx60_f32`, `model.kv_cache_decode.24steps_f32`, `model.generate.greedy_24tok_f32`, `model.engine.forward.b1x32_f32`, `model.engine.decode_step.ctx32_f32`, `model.engine.generate.greedy_24tok_f32` |
| 34–35 | `model.quant.int8_per_channel.forward.b1x32`, `model.quant.int4_group32.forward.b1x32` |
| 36–39 | `tokenizer.byte_level_encode_decode_240k`, `agent.json.stringify_parse_512records`, `agent.vector_index.cosine_2048x128_top10`, `agent.vector_index.cosine_2048x128_top10_filtered` |
| 40–53 | `agent.retriever.hashing256_search_top5`, `agent.retriever.build_context_900chars`, `agent.tool_dispatch.add_sequential`, `agent.tool_dispatch.add_concurrent_8threads`, `agent.streaming.mock_text_315bytes`, `agent.workflow.parallel8_plus1`, `agent.ann.cosine_2048x128_top10`, `agent.ann.cosine_2048x128_top10_filtered`, `agent.ann.cosine_2048x128_batch32_top10`, `agent.ann.persistence_save_load_128x128`, `agent.ann.incremental_update_2048x128`, `agent.sse.decode_openai_stream_128deltas`, `agent.tool_batch.mock8_sleep2ms_sequential`, `agent.tool_batch.mock8_sleep2ms_workers4` |
| 54–65 | `gpu.startup.open_context_cold`, `gpu.startup.open_context_warm`, `gpu.transfer.h2d_4MB_f32`, `gpu.transfer.d2h_4MB_f32`, `gpu.elementwise.add_1M_f32`, `gpu.elementwise.silu_1M_f32`, `gpu.gemv.1024x1024_f32`, `gpu.gemm.512x512_f32`, `gpu.reduction.sum_1M_f32`, `gpu.softmax.256x1024_f32`, `gpu.layernorm.256x512_f32`, `gpu.attention.4x4x128x64_f32` |
| 66–69 | `media.image.decode_png_1024x768`, `media.image.resize_1024x768_to_256x192`, `media.audio.logmel_10s_16k_80mel`, `media.image.encode_png_256x192` |
| 70–74 | `data.csv.read_200k_rows`, `data.filter_200k_rows`, `data.group_sum_200k_rows`, `data.sort_200k_rows`, `data.join_inner_200k_20k` |

The exact per-row metadata (`domain`, `category`, `workload`, `framework_nyxo`,
`framework_reference`, `backend_*`, `dims`, `dtype`, `precision`, `batch`,
`algorithm`, `threads_nyxo`, `threads_reference`, `warmup`, `reps`,
`expected_output`, `memory_bytes_estimate`, `reference_available`,
`reference_suite`, `reference_source`, `reference_attribution`,
`tolerance`, `self_check`, `validation`) lives in the JSON protocol and is
copied into the 75-row manifest.

### Reference attribution

- **Native NYXO**: every NYXO row runs native Rust code from this repository (`nyx_tensor` CPU/OpenCL kernels, `nyx_autograd`, `nyx_nn`, `nyx_agents`, `nyx_media`, `nyx_data`). No external BLAS, CUDA, ONNX Runtime or Python library is linked or called inside NYXO rows.
- **Integrated external libraries inside NYXO**: none in the benchmark path.
- **Direct external framework execution (reference side only)**: NumPy 2.5.2 / OpenBLAS (38 original matched rows + 25 manual NumPy/stdlib references), ONNX Runtime 1.30.0 CPUExecutionProvider (model rows), pandas 3.0.5 (data rows), Pillow 12.3.0 / zlib (media rows), CPython 3.14.7 stdlib (`json`, `zlib`, `threading`).
- The 25 new rows compare against **manual independent NumPy/stdlib reference code** authored in `benchmarks/ai/python_m3_training.py` and `benchmarks/ai/python_m3_agents.py`; they are **not** PyTorch, TensorFlow, JAX, PEFT, FAISS, hnswlib, LangGraph, LangChain or llama.cpp comparisons (all absent offline; see §11).
- No external-library performance is ever attributed to NYXO-native code.

## 2. Hardware and execution environment

Measured on one physical shared Windows workstation (no CPU pinning, no VM
isolation; see host-load disclosure in §9):

| Field | Value |
|---|---|
| Host | single physical Windows workstation (shared; background load possible) |
| OS | Microsoft Windows 10 Pro 10.0.19045 (x86_64) |
| CPU | Intel Core i7-3770 @ 3.40 GHz, 4 cores / 8 logical CPUs |
| CPU ISA | SSE2, SSE4.1, SSE4.2, AVX = true; AVX2 = false; FMA = false; NEON = false |
| RAM | 17,133,076,480 bytes (≈15.96 GiB) |
| GPU (OpenCL) | NVIDIA GeForce GT 730, 2 compute units, 4096 MiB global, 49,152 B local, max work-group 1024, max clock 1400 MHz; device `OpenCL 1.1 CUDA`, OpenCL C 1.1, driver 391.35, platform `NVIDIA CUDA (OpenCL 1.2 CUDA 9.1.84)` |
| CUDA | driver reports capability 2.1, **available=false** — no CUDA kernels are compiled into this build and no CUDA claims are made |
| Excluded device | Intel i7-3770 OpenCL CPU device is explicitly excluded and never used for GPU rows |

Hardware matching: both sides in every matched row run on the same host, OS,
logical CPUs (8) and identical deterministic input tensors within the same
campaign block. CPU and GPU numbers are never mixed in a comparative claim.

## 3. Software, backend and compiler configuration

| Component | Version / configuration |
|---|---|
| NYXO harness | `nyx_ai_bench` 0.1.0 (`benchmarks/ai/harness`), release build |
| Rust | `rustc 1.101.0 (4fe83d837, 2026-12-22)`, LLVM 23.1.8; `cargo 1.101.0 (6b5fa4792, 2026-12-16)` |
| Target / profile | `x86_64-pc-windows-gnu`; workspace release profile `opt-level=3`, `lto="thin"`, `codegen-units=1`, `debug-assertions=false`, `overflow-checks=false`; `RUSTFLAGS` unset |
| NYXO CPU backend | native `nyx_tensor` kernels (runtime CPUID dispatch: AVX1 + scalar fallback), persistent work-sharing thread pool; no external BLAS/MKL/OpenBLAS linked |
| NYXO GPU backend | `nyx_tensor` OpenCL 1.1 backend: dynamically loaded OpenCL runtime, runtime-compiled OpenCL C 1.1 kernels; `GpuContext::verify_execution()` device self-test required before any GPU row is emitted; every GPU result downloaded and checked against the native CPU result |
| Python | CPython 3.14.7 |
| NumPy / BLAS | NumPy 2.5.2; `scipy-openblas 0.3.34.0.0` (OpenBLAS 0.3.34.0.0, USE64BITINT, DYNAMIC_ARCH, NO_AFFINITY, Haswell, MAX_THREADS=24) |
| ONNX Runtime | 1.30.0, `CPUExecutionProvider` |
| pandas / Pillow | pandas 3.0.5; Pillow 12.3.0 |
| Absent offline | torch, tensorflow, jax, peft, transformers, onnx, faiss-cpu/gpu, hnswlib, langgraph, langchain, llama.cpp, cupy, pyopencl, scipy; no C/C++ compiler, CUDA toolkit or OpenCL SDK |

Reproduction commands (PowerShell, repo root):

```powershell
$env:CARGO_TARGET_DIR = 'E:\nyxo-target'
cargo build --release --offline -p nyx_ai_bench

$env:PYTHONUTF8 = '1'
python benchmarks\ai\run_campaign_m3.py          # writes results/raw_m3/* and campaign_run.json
python benchmarks\ai\compare_results_m3.py       # validates, compares, writes *_m3 artifacts
```

`run_campaign_m3.py` records the harness SHA-256, every child exit code and the
SHA-256 of every raw output in `results/raw_m3/campaign_run.json`.
`compare_results_m3.py` independently re-validates all raw files and exits
non-zero if any global, per-row or audit check fails.

## 4. Threading policy

- **NYXO**: `NYXO_NUM_THREADS` if set, otherwise logical CPUs (8 on this host); small shapes and single-threaded rows stay serial as declared per row. `NYXO_NUM_THREADS`, `RUSTFLAGS` and `RAYON_NUM_THREADS` are unset during the campaign.
- **Reference**: `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8` for every Python invocation; ONNX Runtime defaults; pandas single-threaded; manual NumPy references use vectorized NumPy (OpenBLAS threads=8 where SGEMM is used) or single-threaded stdlib as declared per row.
- `PYTHONUTF8=1` for every process. Each row records `threads_nyxo` and `threads_reference` in the protocol, manifest and comparison artifacts.

## 5. Timer, warm-up and repetition policy

- **Clock**: monotonic per-repetition wall clock — Rust `std::time::Instant::now()` / Python `time.perf_counter()` (nanosecond resolution); reported in milliseconds (ms).
- **Per-rep timing**: every measured repetition is timed individually; the raw sample is stored in `raw_timings_ms`; warm-up repetitions are never timed or included in statistics.
- **Warm-up**: per-row value declared in the protocol (1–20 unmeasured iterations).
- **Repetitions**: at least **30 measured repetitions per run** for every row where practical. Rows that had fewer than 30 in Protocol 2.5 were raised to 30 on both sides in Protocol 3.0 (gradcheck, trainer grad-accum/checkpoint, ANN persistence, SSE, tool batches, GPU warm context, media, data, etc.). The only exception is `gpu.startup.open_context_cold` (1 rep/run: a first cold OpenCL context cannot be repeated in-process; 4 campaign blocks pool 4 cold opens).
- **Campaign design (ABBA)**: 4 interleaved blocks, each running all three implementations as separate processes:
  - block 1: NYXO → Python original (38 rows) → Python M3 (25 rows)
  - block 2: Python original → Python M3 → NYXO
  - block 3: NYXO → Python original → Python M3
  - block 4: Python original → Python M3 → NYXO
- **Pooling**: raw per-rep samples from all 4 blocks are concatenated per side (≥120 pooled samples per side for every matched row, ≥101 paired/interleaved rule satisfied for close comparisons). Pooled statistics are recomputed from raw samples.
- **Raw layout**: `benchmarks/ai/results/raw_m3/block{1..4}_nyxo.json`, `block{1..4}_python.json`, `block{1..4}_python_m3.json`; child logs under `raw_m3/logs/`.

## 6. Metrics and ratio definitions

All metrics are computed from pooled per-rep samples:

| Symbol | Definition | Interpretation |
|---|---|---|
| `T_NYXO` | pooled median per-rep wall time of NYXO, ms | lower is faster |
| `T_ref` | pooled median per-rep wall time of the reference, ms | lower is faster |
| `R_t` | `T_NYXO / T_ref` | time ratio; `<1` means NYXO faster |
| `S` | `T_ref / T_NYXO = 1 / R_t` | speedup of NYXO; `>1` means NYXO faster |
| `P_NYXO` | `work_per_iter / (T_NYXO / 1000)` | NYXO throughput in the row's declared rate unit |
| `P_ref` | `work_per_iter / (T_ref / 1000)` | reference throughput in the same unit |
| `R_throughput` | `P_NYXO / P_ref` | throughput ratio; `>1` means NYXO has higher throughput |

Time ratios and throughput ratios are never conflated. Because both sides in a
matched row perform identical `work_per_iter` (verified constant across blocks
and sides), `R_throughput` must equal `1 / R_t` within 1e-3 relative; any
mismatch fails validation. `total_ms` (sum of pooled samples) is informational.
Geometric mean `S` is reported **only per domain/category for context**; no
combined score across domains is produced and no aggregate ever replaces the
individual row results.

### Phase separation (supplementary; excluded from headline classification)

- **Inference** (`timing_methodology.phase_separation.inference`): model loading is measured separately on `model.forward.b1x32_f32` per block as one cold load plus five warm loads from `benchmarks/ai/results/model_export` (NYXO `CausalLMEngine::from_pretrained` vs Python `OnnxCausalLM`: safetensors load + ONNX graph build + ONNX Runtime `InferenceSession` creation), recorded as `model_load_cold_ms`, `model_load_warm_median_ms`, `model_load_warm_samples_ms`; prefill via dedicated `model.prefill.t{8,32,64}` rows and `prefill_ms_avg`; TTFT via `first_token_ms_avg` on `model.generate.greedy_24tok_f32`; decode via dedicated `model.decode_step.ctx{8,32,60}` rows, `decode_ms_avg`/`decode_tokens_per_sec`/`per_token_ms`; total request latency is the headline of the greedy-generation rows.
- **Training** (`timing_methodology.phase_separation.training`): forward loss, backward and optimizer phases are timed inside every measured repetition on `mlp.train_step`, `mlp.forward_backward`, `causal_lm.train_step` and `causal_lm.lora_train_step`, recorded as `phase_forward_loss_{median_ms,raw_ms}`, `phase_backward_{median_ms,raw_ms}`, `phase_optimizer_{median_ms,raw_ms}`; headline step times are `mlp.train_step`, `mlp.forward_backward`, `mlp.optimizer_step`, `causal_lm.train_step`, `causal_lm.lora_train_step`; `samples_per_sec = batch × 1000 / per_iter_ms` is reported on rows 12, 13 (batch 128) and 15, 18 (batch 1). Phase brackets cover forward+loss / backward / optimizer only; `zero_grad` and loop overhead sit outside them, so phases sum approximately (not exactly) to the headline.
- **GPU** (`timing_methodology.phase_separation.gpu`): host input generation occurs outside the timed region; H2D/D2H rows report device transfer event time plus host end-to-end time; kernel rows report OpenCL event profiling `CL_PROFILING_COMMAND_START..END` as headline and host enqueue-to-completion e2e in `e2e_*`; `gpu.reduction.sum_1M_f32` is two in-order kernel launches, so its headline is the full-op host wall time and the tiny final-stage kernel event duration is reported separately in `last_stage_kernel_event_ms_*`; startup rows report `program_build_ms_*` and context-open time. Pooled supplementary medians across the 4 blocks are reported alongside the headline.

## 7. Statistical methods and classification

- **Location**: median of pooled per-rep samples (robust to right-skewed timing and shared-host load).
- **Median CI**: distribution-free order-statistic 95% CI (`describe_samples`: exact binomial lower quantile for `n <= 1024`, normal approximation above; `n=1` degenerate CI labelled `none_n1`) for each side.
- **Ratio CI**: seeded percentile bootstrap 95% CI for `S = median(T_ref*) / median(T_NYXO*)`, 2,000 independent resamples per side with replacement, NumPy `default_rng` seeded with the first 64 bits of `SHA-256(row_id)` as an unsigned 64-bit integer, 2.5%/97.5% linear-interpolated percentiles.
- **Primary significance test**: two-sided tie- and continuity-corrected normal-approximation Mann-Whitney U on pooled per-rep samples; threshold `alpha = 0.01`.
- **Diagnostic test**: Welch t statistic with normal-approximation p-value (reported alongside, never used for classification).
- **Close-comparison flag**: `0.95 <= S <= 1.05`; all matched rows have ≥101 pooled samples per side.
- **Classification precedence** (strict, applied by `compare_results_m3.py`, independently re-evaluated in the audit):
  1. `NOT YET TESTED` — no measured NYXO data (and no reference data if applicable).
  2. `INVALID` — measured data exists but any validation check fails (correctness, tolerance, self-check, iterations/warm-up mismatch, missing reference for a `reference_available` row, deterministic drift, arithmetic/rounding audit failure, missing raw samples, GPU verification failure, non-finite numeric value).
  3. `NYXO-ONLY` — GPU rows with verified NYXO OpenCL execution and no executable external GPU reference (`reference_available=false`); never counted as a win or loss.
  4. For matched rows with all checks passing:
     - `NYXO WIN` iff `S > 1.0` **and** `bootstrap_ci95_low(S) > 1.0` **and** `mann_whitney_p < 0.01`;
     - `NYXO LOSS` iff `S < 1.0` **and** `bootstrap_ci95_high(S) < 1.0` **and** `mann_whitney_p < 0.01`;
     - `STATISTICAL TIE` otherwise (includes S within noise, CI spanning 1.0, or p ≥ 0.01).
- A result that does not satisfy all three conditions for WIN is never promoted to a win; uncertainty is a tie. Counts are reported per domain and category as WIN / LOSS / TIE / NYXO-ONLY / INVALID / NOT YET TESTED.

## 8. Correctness policy and tolerances

Every matched row must pass its output correctness checks before its timing is
eligible for any classification; a failure makes the row `INVALID`. The
authoritative per-row tolerance, self-check and validation objects are in
`benchmark_protocol_m3.json`; `compare_results_m3.py` enforces them
independently of the harness.

### 8.1 Original 38 matched rows (Protocol 2.5 rules, preserved)

- **Tensor / quantized matmul / fused attention (0–11), model/engine logits rows (21–29, 31–32)**: float64 reduction fingerprint (numel, first, sum, abs_sum); `|diff| <= rel * max(1, |nyxo|, |ref|) + abs_floor` with `rel = 2e-4`, `abs_floor = 1e-5`; `numel` exact. Model logits differ slightly because NYXO GELU uses the A&S 7.1.26 erf approximation and f32 accumulation order; quantized matmul rounding rules must match and small accumulation-order differences are allowed.
- **Greedy generation rows (30, 33)**: exact equality of 24 `generated_token_ids` and `finish_reason`; no logits fingerprint is emitted for these rows.
- **Tokenizer (36)**: `roundtrip_ok == true` on both sides and equal `bytes_per_iter`.
- **JSON (37)**: exact `bytes` equality and `equality_verified == true` on both sides.
- **Vector index (38, 39)**: exact `top_id` equality derived from Python `top_index` (`doc-%05d`) and, when both sides emit `top_score`, `|diff| <= 1e-5`; the filtered row's NYXO harness reports `top_id` only, so the reference score is checked finite on [0, 1] and the legacy "compare score when both present" rule is recorded as `top_score_informational_reference_only`.
- **Media (66–69)**: fingerprint with tolerances `rel=0, abs=0` (PNG decode/resize), `rel=1e-3, abs=1e-2` (log-mel), `rel=1e-3, abs=0.0` (PNG encode).
- **Data (70–74)**: fingerprint plus exact table shape/schema/CSV hash/head-tail id extras; fingerprint tolerances `rel=1e-9, abs=1e-5` for rows 70, 71, 73, 74 and `rel=1e-7, abs=1e-6` for row 72; required fields `rows, cols, out_rows, out_cols, column_types` present on both sides and all shared data fields (`csv_bytes, csv_fnv1a, rows, cols, out_rows, out_cols, column_types, head_ids, tail_ids`) equal.
- All shared non-timing extras on legacy rows must be equal across sides. In addition, all rows must have finite numeric values in all 4 blocks and deterministic fingerprints/extras across blocks (except protocol-declared exclusions).

### 8.2 New 25 matched rows (validation objects in `benchmark_protocol_m3.json`)

Each new row declares `tolerance` (heading rule), optional `self_check`, and a
`validation` object enforced field-by-field:

- `deterministic_equal`: exact equality of named fields on both sides (integer counts, flags, config parameters, tokens/events counts; floats via exact within 1e-12 relative).
- `numeric_equal`: absolute tolerance on named fields (e.g. loss first/last within 1e-4 for MLP and 1e-3 for causal-LM/LoRA, training loss 1e-5 on grad-accum, `max_abs_diff_vs_f32_engine` 1e-3, weight compression ratio 1e-6, zero weight/optimizer checkpoint diffs).
- `numeric_le`: upper bound on both sides (e.g. gradcheck `max_abs_error <= 1e-5`; grad-accum weight diff `<= 2e-4`, grad-norm diff `<= 2e-3`, loss diff `<= 1e-4`; quant model `max_abs_diff_vs_f32_engine <= 0.05` INT8 / `<= 0.5` INT4; ANN recall@10 error `<= 0.05`; persistence/mutation/SSE/tool-batch mismatch counts `<= 0`).
- `flags_true` / `python_only_flags_true`: required true flags (`self_verified`, `dropout_state_restored`, `loss_decreased`, `self_checked_finite`, etc.).
- `special`: row-specific checks — `loss_decreased_and_last_lt_first`, `loss_value_constant_across_blocks` (range ≤ 1e-4 across all 4 blocks), `nyxo_completed_finite`, `context_budget_valid` (`0 < context_chars <= 900`, `sources >= 1`).
- `derived_timing_only` / `excluded_from_cross_check`: timing-derived or format-specific extras excluded from cross-side equality (e.g. `phase_*`, `samples_per_sec`, `latency_us`, `forwards_per_sec`, `file_bytes`, `persistence_format`, `checkpoint_bytes`).
- `disclosed_differences`: implementation differences stated explicitly (e.g. training_loss 6-decimal print difference; checkpoint bytes/formats; ANN persistence formats `nyxo.ann_index.v1` vs `python_flat_json_v1`; quantized-model accumulation order; gradcheck error diagnostics; ANN algorithm HNSW vs exact flat).

Row-group details:

- **Training (12–20)**:
  - 12 `mlp.train_step` / 13 `mlp.forward_backward` / 14 `mlp.optimizer_step`: identical parameter counts and working-set estimates; loss decreases strictly (`loss_last < loss_first`) with first/last losses matching within 1e-4; forward-backward `loss_value` constant across blocks (range ≤ 1e-4) and equal within 1e-4; optimizer row requires finite updated parameters (`self_checked_finite=true` Python, `nyxo_completed_finite` NYXO).
  - 15 `causal_lm.train_step` / 18 `causal_lm.lora_train_step`: loss decreases strictly with first/last matching within 1e-3; LoRA config exact (`lora_modules=12`, `lora_parameters=26624`, `lora_rank=8`, `parameters=322176`).
  - 16 `gradcheck.mlp` (192/192 elements) / 17 `gradcheck.causal_lm` (8/1296 sampled, max 2 per input tensor): finite-difference criterion `|analytic - numeric| <= atol + rtol*max(|analytic|, |numeric|)` with `eps=1e-6, atol=1e-5, rtol=1e-4`; zero failed elements; `gradcheck_max_abs_error <= 1e-5`; `self_verified=true`; max relative error finite/non-negative (diagnostic).
  - 19 `trainer.grad_accum`: 4 micro-batches, 2 optimizer steps; each side's loss/grad-norm/weights match its own manual full-batch-mean reference within 1e-4 / 2e-3 / 2e-4; training loss cross-side within 1e-5; `self_verified=true`.
  - 20 `trainer.checkpoint_roundtrip`: reloaded weights and optimizer tensors identical (0.0), dropout state restored, `dropout_sites=4`, 3 optimizer steps, `self_verified=true`. `checkpoint_bytes` is informational and declared `excluded_from_cross_check`: NYXO's `train_state.json` embeds untimed setup wall-time fields, so total checkpoint size was observed at 3,552,383–3,552,385 bytes across blocks (1–2 byte JSON variation) vs Python 3,562,210 bytes. A dedicated audit check records the per-block values and requires them present, finite and non-negative on both sides; `checkpoint_bytes` is exempt from cross-block constancy and cross-side equality. `setup_ms` is untimed setup cost and timing-only.
- **Quantized model (34–35)**: self-check against the f32 engine with `max_abs_diff_vs_f32_engine <= 0.05` (INT8 per-channel) / `<= 0.5` (INT4 group-32) and `<= 1e-3` cross-side difference; exact engine quantization recipe, weight bytes, parameter counts, compression ratios, `self_verified=true`; only `forwards_per_sec` is derived timing.
- **Agents/retrieval/ANN/SSE/tool batch (40–53)**:
  - 40 retriever: `top_doc` equal and non-empty, `top_score`/`latency_us` as declared; context-budget row 41: `context_chars`/`sources` equal and `0 < context_chars <= 900`, `sources >= 1`; tool dispatch rows 42/43: exact tool-call counts (`calls_per_iter` 8000, threads 8 on 43) and `self_verified=true`; streaming row 44: exact chunk/byte counts and self-check bound 0; workflow row 45: exact step/parallel counts, output/state equal, self-check bound 0.
  - ANN rows 46–50: NYXO HNSW (`M=16`, `ef_construction=200`, `ef_search=64`) vs Python exact flat index (`NumpyExactAnn` / `DynamicFlatAnn`); exact vector counts dims (`2048`, `dim=128`, `k=10`; filtered `matching_vectors=256`; batch `ann_queries=32`), exact `top_id` equality for rows 46/47, `ann_recall_at_10` / `ann_filtered_recall_at_10` error ≤ 0.05 against each side's exact index with `self_verified=true`; persistence row 49: `128` vectors, dim `128`, zero reload mismatches, `ann_persistence_mismatches <= 0`, `self_verified=true`, `file_bytes`/`persistence_format` informational (declared formats differ); incremental row 50: zero update mismatches, `live_vectors_after=2048`, `self_verified=true`.
  - 51 SSE decoder: 128 deltas decoded identically on both sides, total content/length/event counts equal, zero mismatches, `self_verified=true`; 52/53 tool batches: 8 mocked 2 ms tool calls sequential or 4 workers, input-order results/records/events equal, zero mismatches, `self_verified=true`.
- `mirror_errors`: where declared, warm-up/count/mismatch mirrors must be zero on both sides.

### 8.3 GPU rows (54–65)

All GPU rows carry `validation = {"gpu": true, "rule": ...}`. Each block must
show the expected device fields (name, vendor, platform, driver 391.35, device
version `OpenCL 1.1 CUDA`, OpenCL C 1.1, 2 CUs, 4096 MiB, 49152 B local),
`execution_verified=true` (device self-test) and per-row verification fields:
transfer rows `roundtrip_exact=true` with `bytes_per_iter`; compute rows
`result_verified=true` with `max_abs_diff_vs_cpu <= tolerance`
(`add` 1e-6, `silu` 1e-5, `gemv` 5e-3, `gemm` 5e-3, `sum` 0.25, `softmax` 1e-5,
`layernorm` 1e-3, `attention` 2e-3) and a non-null fingerprint;
`verified_against` names the CPU counterpart; e2e raw/statistics are
internally consistent; startup rows report `program_build_ms_*` raw/median/min/max
and context-open samples. `gpu.startup.open_context_cold` has n=1 per block
(4 pooled cold opens); all other GPU rows have 30 reps/block (120 pooled).
`gpu.reduction.sum_1M_f32` verifies the full-op e2e median/statistics and
requires `last_stage_kernel_event_ms_median == median(last_stage raw)` within
2e-4 ms. GPU rows are `NYXO-ONLY` when all checks pass.

## 9. Audit, determinism and host-load disclosure

`compare_results_m3.py` re-reads all 12 raw files from disk and independently
validates:

1. UTF-8 parse, declared suites/versions, exact hardware/software/thread
   environment on every block (dynamic keys `unix_time_utc`,
   `process_working_set_bytes_at_start` excluded; environment identical across
   blocks per side).
2. Four blocks per side; identical row sets/order; 75 NYXO rows ×4, 38 Python
   original rows ×4, 25 Python M3 rows ×4; protocol partition 38 + 25 + 12 = 75.
3. Raw sample count == declared iters; matched sides share warm-up/iters;
   ≥30 iters/run and ≥120 pooled per side; only cold GPU open is 1/run.
4. Every raw sample finite and positive; pooled median recomputed exactly from
   pooled raw (JSON rounding tolerance 1e-6 ms).
5. Reported `statistics` (median/mean/std/min/max/ci95) match `describe_samples`
   within 2e-6 ms (CI label `none_n1` for n=1); `total_ms` equals the sum of
   samples within rounding; `per_iter_ms` equals raw median; `rate` equals
   `work_per_iter / time` within rounding; `rate_unit` matches across sides.
6. `work_per_iter` constant across blocks and sides; `R_throughput` equals
   `1 / R_t` within 1e-3 relative.
7. Fingerprints deterministic across blocks (numel exact; first/sum/abs_sum
   within 1e-9 relative); deterministic extras constant across blocks per side
   (excluding timing-derived keys and protocol-declared
   `excluded_from_cross_check` keys); shared legacy extras equal across sides;
   every non-timing extra on new rows is declared in the validation object,
   self-check or documented expectation list; no undeclared extras escape.
8. Supplementary timing: `phase_*` raw/median on rows 12, 13, 15, 18 and
   `model_load_*` on row 21 present and internally consistent on both sides
   (median of raw equals reported within 1e-5 ms; `samples_per_sec` equals
   `batch * 1000 / per_iter_ms` within 1e-5 relative); GPU `e2e_*`,
   `program_build_*`, `last_stage_kernel_event_*` validated per block and
   pooled for reporting.
9. Correctness checks for all 75 rows (fingerprints, exact tokens, structural
   fields, data fields, self-checks, validation objects, GPU flags/bounds,
   legacy explicit extras).
10. Strict classification re-evaluation and count cross-check (overall 75,
    matched 63, old 38, new 25, GPU 12; per-domain/category sums).
11. SHA-256 ledger for protocol JSON, 12 raw files, reference/script sources,
    historical protocol and all four non-audit output artifacts; hash of each
    written artifact re-verified against on-disk bytes.

`methodology_audit_m3.json` records all 11 protocol audit requirements, global
checks, per-row check counts/failures, classification counts, full input/output
SHA-256 ledger and `audit_ok`; `compare_results_m3.py` exits non-zero if
`audit_ok` is false.

Host-load disclosure: the workstation is shared and earlier probing showed
2–3× run-to-run timing swings under background load. ABBA interleaving, pooled
medians, distribution-free median CIs, bootstrap ratio CIs, nonparametric
significance testing and the strict "CI excludes 1 and p < 0.01" rule are used
to avoid over-claiming; close or uncertain results are reported as ties.

## 10. Supplementary measurements and disclosure rules

- `phase_*`, `samples_per_sec`, `model_load_*`, `e2e_*`, `program_build_ms_*`,
  `last_stage_kernel_event_ms_*`, `setup_ms`, `latency_us`, `per_call_us*`,
  `per_query_us`, `per_token_ms`, `prefill_ms_avg`, `decode_ms_avg`,
  `decode_tokens_per_sec`, `first_token_ms_avg`, `end_to_end_tokens_per_sec`,
  `forwards_per_sec`, `events_per_sec`, `steps_per_sec`, `mb_per_sec`,
  `ann_build_ms`, `roundtrips_per_sec`, `tokens_per_sec`, `gflops` and
  `gateway_throughput` are timing-derived and excluded from cross-side
  deterministic equality; they are never used as correctness evidence.
- Supplementary timings are reported separately in the manifest, comparison and
  scorecard/report and never change a row's headline classification.
- Model-load timing on row 21 (cold 1/block, warm 5/block) is supplementary only;
  the headline of `model.forward.b1x32_f32` excludes loading.
- Training phase breakdown is supplementary; headline rows remain the full step
  or isolated step as declared.
- GPU kernel event profiling is separated from host end-to-end wall time; the
  two-kernel reduction row reports full-op wall time as headline.

## 11. Blocked external references and honest attribution

No working CUDA toolchain/nvcc/usable CUDA GPU, no working C/C++ compiler, no
OpenCL SDK or external OpenCL reference kernels, no pyopencl; offline Python
has no torch, tensorflow, jax, peft, transformers, onnx, faiss, hnswlib,
langgraph, langchain, llama.cpp, cupy or scipy. Consequently:

- **Training rows 12–20** compare NYXO's autograd/trainer/optimizer engine
  against manual independent NumPy forward/backward/AdamW references with
  identical seeds/data/schedules — **not** PyTorch/TensorFlow/JAX/PEFT.
- **Quantized model rows 34–35** compare NYXO packed INT8/INT4 engine against a
  NumPy mirror of the same quantization rules followed by dequantize +
  OpenBLAS SGEMM — **not** ONNX Runtime quantized execution or llama.cpp. The
  different work (on-the-fly dequantization vs pre-dequantized SGEMM) is
  disclosed; both self-check logits against the f32 engine within the protocol
  bounds (0.05 / 0.5).
- **Agent/retriever/ANN rows 40–53** compare against manual NumPy/stdlib code
  authored for this protocol — **not** LangGraph, LangChain, FAISS, hnswlib or
  llama.cpp. ANN rows are HNSW approximate search vs an exact flat NumPy index;
  incremental updates perform graph insertions on NYXO vs flat array/dict
  updates on Python, which is disclosed and is a genuine workload difference.
- **Original 38 rows** compare against the strongest executable references on
  this host: NumPy/OpenBLAS, ONNX Runtime 1.30.0 CPUExecutionProvider on a
  hand-encoded ONNX graph from the exported Safetensors checkpoint (no PyTorch /
  transformers), pandas 3.0.5, Pillow 12.3.0 / zlib, CPython stdlib.
- **GPU rows 54–65** are NYXO-only real OpenCL 1.1 measurements verified on the
  GeForce GT 730; no external GPU reference exists offline, no CUDA support is
  claimed, and OpenCL results on this device are never compared to CUDA on
  other hardware.

## 12. What changed from Protocol 2.5

- 25 previously NYXO-only CPU rows became matched rows with independent
  executable references and explicit validation objects (rows 12–20, 34–35,
  40–53); 12 GPU rows remain NYXO-only with verified OpenCL execution.
- Campaign moved from 3 sequential runs (NYXO×3 then Python×3) to 4
  ABBA-interleaved blocks with per-process environment hygiene.
- Per-run repetitions below 30 were raised to at least 30 on both sides where
  practical (only cold OpenCL context remains 1/run, pooled across 4 blocks).
- Added seeded bootstrap 95% CI for `S`, exact pooled median (not rounded
  block medians), explicit `R_t`/`S`/`R_throughput` definitions and a
  consistency check, strict WIN/LOSS rule requiring `S` outside 1, CI excluding
  1 and Mann-Whitney `p < 0.01` (alpha 0.01), and a deterministic
  `compare_results_m3.py` auditor.
- Added supplementary phase separation for inference model loading/prefill/
  TTFT/decode/total, training forward/backward/optimizer/full step/samples per
  second, and GPU preprocessing/kernel/e2e separation, with independent
  validation and pooling.
- Historical Protocol 2.5 files, raw runs, manifests, comparison outputs and
  the Omniversal report are preserved byte-for-byte; all new outputs use
  separate `*_m3` names.

## 13. Limitations

- Host is shared, non-isolated, with AVX1 only (no AVX2/FMA); absolute times are
  host-specific and can vary with background load, though ratios are measured
  interleaved on the same host.
- Tiny random model (295,552 parameters, seed 7) is used for numerical/timing
  checks, not model-quality claims.
- `nyx_tensor` CPU kernels do not link external BLAS; comparisons measure NYXO
  native kernels against NumPy/OpenBLAS etc. and never claim NYXO-native
  provenance for the references.
- No CUDA support; GPU numbers are OpenCL 1.1 on a GT 730 and cannot speak to
  CUDA or modern GPUs.
- No live hosted LLM/time-to-first-token provider measurement; agent rows use
  deterministic mocked providers so provider latency is separated from
  framework overhead.
- `rustfmt` is unavailable on the GNU toolchain on this host (`cargo fmt`/`rustfmt`
  missing); code formatting is checked/reported separately and not faked.
- Protocol 3.0 correctness validates outputs against independent references or
  pre-registered self-checks; it does not claim exhaustive fuzzing beyond the
  repository's test suites.
