# NYXO AI Benchmark Results — Protocol 3.0 (Mission 3, Operation Dominance)

Measured on 2026-12-28 (official campaign `2026-12-28T20:51:20Z` –
`2026-12-28T21:00:48Z`) on the reference host under **Protocol 3.0**
(`benchmark_protocol_m3.json`, SHA-256
`572005a9f816c3d51a58b6fc037dc71bafaa146035d34a703f92fccc454bd68c`;
`AI_BENCHMARK_PROTOCOL_3.md`). Protocol 3.0 supersedes Protocol 2.5 for new
measurements only: the frozen 0.1.0 language baseline (`release/nyxo.exe`),
Protocol 2.5 files, raw runs, manifest and
`docs/ai/NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md` are byte-for-byte untouched. The
Protocol 2.5 results are preserved unchanged at the end of this file under
"Historical Protocol 2.5 results".

The official Protocol 3.0 campaign ran 4 ABBA-interleaved blocks, each with
fresh processes for all three implementations (`nyx_ai_bench`, original Python
reference, new M3 Python/stdlib reference), and pooled all raw per-rep samples
(≥120 pooled samples per side for every matched row; 4 cold OpenCL opens for
`gpu.startup.open_context_cold`). Independent comparator/auditor
`compare_results_m3.py` validated **75/75 rows, 785 checks, 0 failed**
(`audit_ok=true`, `missing_reference_sources=[]`).

## Scorecard (official Protocol 3.0 campaign)

| Subset | NYXO WIN | NYXO LOSS | STATISTICAL TIE | NYXO-ONLY | INVALID | NOT YET TESTED |
|---|---:|---:|---:|---:|---:|---:|
| All 75 rows | **59** | **1** | **3** | **12** | 0 | 0 |
| Matched 63 (38 old + 25 new) | **59** | **1** | **3** | 0 | 0 | 0 |
| Old 38 matched rows (Protocol 2.5 set) | **36** | **0** | **2** | 0 | 0 | 0 |
| New 25 matched rows (Protocol 3.0 additions) | **23** | **1** | **1** | 0 | 0 | 0 |
| GPU 12 NYXO-only rows | 0 | 0 | 0 | 12 | 0 | 0 |

All 24 Protocol 2.5 losing rows are now classified NYXO WIN under the stricter
Protocol 3.0 rule. Two Protocol 2.5 wins became statistical ties because the
stricter rule requires S outside 1, a bootstrap 95% CI for S excluding 1 and
Mann-Whitney U p < 0.01. Ties and the one new loss are never counted as wins;
GPU rows are NYXO-ONLY and never counted as wins or losses.

## Domain summary (never combined into one score)

| Domain | Rows | Matched | WIN | LOSS | TIE | NYXO-ONLY | INVALID | Geomean S (verified matched) | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A Numerical computing | 24 | 12 | 11 | 0 | 1 | 12 | 0 | 1.577 | 12 |
| B ML training | 9 | 9 | 9 | 0 | 0 | 0 | 0 | 3.441 | 9 |
| C Model inference | 16 | 16 | 16 | 0 | 0 | 0 | 0 | 5.421 | 16 |
| D AI data infrastructure | 15 | 15 | 13 | 1 | 1 | 0 | 0 | 1.651 | 15 |
| E Agents orchestration | 6 | 6 | 5 | 0 | 1 | 0 | 0 | 2.029 | 6 |
| F Data engineering | 5 | 5 | 5 | 0 | 0 | 0 | 0 | 2.128 | 5 |

By protocol category: `tensor_cpu` 7 WIN / 1 TIE (geomean S = 1.539, n=8),
`quantized_kernel` 3 WIN (1.544, n=3), `attention_kernel` 1 WIN (2.029, n=1),
`ml_train` 9 WIN (3.441, n=9), `model_inference` 15 WIN (5.591, n=15),
`sse_stream` 1 WIN (3.412, n=1), `tokenization` 1 WIN (1.205, n=1),
`agent_runtime` 5 WIN (2.579, n=5), `vector_search` 1 WIN / 1 TIE (1.134, n=2),
`rag` 2 WIN (4.200, n=2), `ann_search` 3 WIN (2.435, n=3), `ann_persistence`
1 WIN (4.814, n=1), `ann_mutation` 1 LOSS (0.019, n=1), `agent_parallel`
1 WIN / 1 TIE (1.021, n=2), `media_image` 3 WIN (2.062, n=3), `media_audio`
1 WIN (3.486, n=1), `data_processing` 5 WIN (2.128, n=5), `gpu_kernel` 8,
`gpu_startup` 2 and `gpu_transfer` 2 NYXO-ONLY.

## Environment

| Item | Value |
|---|---|
| Host OS / arch | Windows 10 Pro 10.0.19045, x86_64, 8 logical CPUs (4 cores), 17,133,076,480 bytes RAM; shared workstation, no pinning/isolation |
| CPU | Intel Core i7-3770 @ 3.40 GHz; SSE2, SSE4.1, SSE4.2, AVX = true; **AVX2 = false, FMA = false, NEON = false** (runtime backend `avx1-runtime`) |
| NYXO build | `cargo build --release --offline -p nyx_ai_bench`; workspace release profile `opt-level=3`, `lto="thin"`, `codegen-units=1`, `debug-assertions=false`, `overflow-checks=false`; `rustc 1.101.0 (4fe83d837, 2026-12-22)`, `cargo 1.101.0 (6b5fa4792, 2026-12-16)`, target `x86_64-pc-windows-gnu`; `RUSTFLAGS` unset |
| NYXO harness | `nyx_ai_bench.exe`, SHA-256 `0cf2f55b56bb2aaf2206390e0e5975cc2c3a25dc2937ac5a1fde87cd98851843` |
| NYXO CPU backend | native `nyx_tensor` kernels: runtime CPUID dispatch (AVX1 + scalar fallback), persistent work-sharing thread pool, no external BLAS/MKL/OpenBLAS linked |
| NYXO GPU backend | native `nyx_tensor` OpenCL 1.1 backend: dynamically loaded OpenCL runtime, runtime-compiled OpenCL C 1.1 kernels (18 kernels), `GpuContext::verify_execution()` device self-test required before any GPU row |
| Python | CPython 3.14.7 |
| NumPy / BLAS | NumPy 2.5.2; `scipy-openblas 0.3.34.0.0` (`OpenBLAS 0.3.34.0.0 USE64BITINT DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=24`) |
| ONNX Runtime | 1.30.0, `CPUExecutionProvider` (providers available: AzureExecutionProvider, CPUExecutionProvider), ORT default session threads (0/0) |
| pandas / Pillow | pandas 3.0.5; Pillow 12.3.0 + zlib |
| Threads | NYXO: `NYXO_NUM_THREADS` unset → logical CPUs = 8 (small rows stay serial as declared); Python: `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`, pandas single-threaded, manual NumPy references vectorized / stdlib as declared per row |
| GPU (OpenCL) | NVIDIA GeForce GT 730, 2 compute units, 4096 MiB global, 49,152 B local, max work-group 1024, max clock 1400 MHz; device `OpenCL 1.1 CUDA`, OpenCL C 1.1, driver 391.35, platform `NVIDIA CUDA (OpenCL 1.2 CUDA 9.1.84)`; Intel i7-3770 OpenCL CPU device explicitly excluded |
| CUDA | **unavailable**: driver reports capability 2.1 but `available=false`; no CUDA kernels compiled and no CUDA claims |
| Absent offline | torch, tensorflow, jax, peft, transformers, onnx, faiss-cpu/gpu, hnswlib, langgraph, langchain, llama.cpp, cupy, pyopencl, scipy; no C/C++ compiler, CUDA toolkit or OpenCL SDK |

## Verification and statistics

- Protocol 3.0 validation: **75/75 rows PASS, 785 checks, 0 failed**
  (`results/methodology_audit_m3.json`, `audit_ok=true`). Checks include
  protocol partition (75 = 38 old matched + 25 new matched + 12 GPU
  NYXO-only), historical Protocol 2.5 SHA immutability, schema/row-set checks
  on 12 raw block files (4×75 NYXO, 4×38 Python original, 4×25 Python M3),
  environment consistency across blocks, campaign manifest/SHA agreement, and
  per-row output fingerprints, semantic fields, throughput consistency and
  tolerance checks.
- Statistics: pooled median of concatenated raw samples; seeded percentile
  bootstrap 95% CI for S (seed = first 64 bits of SHA-256(row id), 2000
  resamples/side); two-sided Mann-Whitney U (tie/continuity corrected normal
  approximation) at α = 0.01 as primary test; Welch t-test diagnostic; 4 raw
  blocks give ≥120 pooled samples per side for every matched row (≥101
  interleaved rule satisfied). Strict classification: **NYXO WIN** iff S > 1
  AND CI low(S) > 1 AND p < 0.01; **NYXO LOSS** iff S < 1 AND CI high(S) < 1
  AND p < 0.01; otherwise **STATISTICAL TIE**. `0.95 ≤ S ≤ 1.05` is flagged
  close. GPU rows with no executable external GPU reference are **NYXO-ONLY**.
- Ratios: `R_t = T_NYXO / T_ref`, `S = T_ref / T_NYXO = 1 / R_t`,
  `R_throughput = P_NYXO / P_ref`; phase-separated timings (model load,
  prefill, decode, generation; training forward/loss, backward, optimizer,
  samples/s; GPU kernel vs host e2e and last-stage kernel event) are validated
  and reported separately, never used for headline classification.
- Attribution: all NYXO rows are native Rust from this repository
  (`nyx_tensor` CPU/OpenCL, `nyx_autograd`, `nyx_nn`, `nyx_agents`, `nyx_media`,
  `nyx_data`); **no integrated external libraries** in the benchmark path;
  reference-side direct external execution is NumPy/OpenBLAS, ONNX Runtime
  1.30.0, pandas 3.0.5, Pillow 12.3.0/zlib and CPython stdlib. The 25 new
  matched rows use **manual independent NumPy/stdlib references**
  (`python_m3_training.py`, `python_m3_agents.py`), not PyTorch, TensorFlow,
  JAX, PEFT, FAISS, hnswlib, LangGraph, LangChain or llama.cpp.

## Domain A — matched NYXO CPU vs NumPy/OpenBLAS (12 rows)

| Idx | Benchmark | NYXO ms | Reference ms | R_t | S | 95% CI of S | MW p | Verdict |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 0 | `tensor.matmul.512x512_f32` | 6.158 | 9.190 | 0.6701 | 1.492 | [1.354, 1.698] | <0.0001 | NYXO WIN |
| 1 | `tensor.bmm.8x128x128_f32` | 1.484 | 1.874 | 0.7919 | 1.263 | [1.151, 1.376] | <0.0001 | NYXO WIN |
| 2 | `tensor.softmax.256x1024_f32` | 3.122 | 5.832 | 0.5353 | 1.868 | [1.687, 2.059] | <0.0001 | NYXO WIN |
| 3 | `tensor.layernorm.256x512_f32` | 0.7975 | 0.8302 | 0.9607 | 1.041 | [0.7966, 1.103] | 0.99258 | STATISTICAL TIE |
| 4 | `tensor.embedding.8192x256_idx128x64_f32` | 3.508 | 3.824 | 0.9173 | 1.090 | [1.013, 1.187] | 0.00500 | NYXO WIN |
| 5 | `tensor.attention.4x4x128x64_f32` | 7.159 | 10.367 | 0.6905 | 1.448 | [1.341, 1.570] | <0.0001 | NYXO WIN |
| 6 | `tensor.mlp.128x512_2048_relu_f32` | 16.846 | 63.011 | 0.2673 | 3.741 | [2.555, 5.310] | <0.0001 | NYXO WIN |
| 7 | `tensor.transformer_block.2x128x256_f32` | 20.007 | 29.167 | 0.6859 | 1.458 | [1.276, 1.686] | <0.0001 | NYXO WIN |
| 8 | `quant.matmul.int8_per_channel.256x512x256` | 1.664 | 2.676 | 0.6217 | 1.608 | [1.463, 1.713] | <0.0001 | NYXO WIN |
| 9 | `quant.matmul.int8_affine_per_tensor.256x512x256` | 1.679 | 2.561 | 0.6559 | 1.525 | [1.440, 1.664] | <0.0001 | NYXO WIN |
| 10 | `quant.matmul.int4_group32.256x512x256` | 1.650 | 2.477 | 0.6660 | 1.502 | [1.354, 1.628] | <0.0001 | NYXO WIN |
| 11 | `attention.fused.causal_gqa.4x4x128x64_f32` | 10.972 | 22.265 | 0.4928 | 2.029 | [1.857, 2.325] | <0.0001 | NYXO WIN |

Quantized matmul rows remain **not equal work**: NYXO dequantizes from a cached
packed panel layout (`QuantPackedCache`) inside every timed call, while the
NumPy reference mirrors the quantization rules once before timing and runs
OpenBLAS SGEMM on the pre-dequantized f32 weight. Fused attention is a
single-pass CPU online-softmax GQA kernel (not FlashAttention) against a
materialised NumPy/OpenBLAS reference.

## Domain B — ML training (9 matched rows vs manual independent NumPy reference)

| Idx | Benchmark | NYXO ms | Reference ms | R_t | S | 95% CI of S | MW p | Verdict |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 12 | `mlp.train_step.b128_512_512_10_adamw_f32` | 9.411 | 40.946 | 0.2298 | 4.351 | [3.534, 5.550] | <0.0001 | NYXO WIN |
| 13 | `mlp.forward_backward.b128_512_512_10_f32` | 6.132 | 26.678 | 0.2299 | 4.350 | [3.742, 5.080] | <0.0001 | NYXO WIN |
| 14 | `mlp.optimizer_step.adamw_512x512_f32` | 3.336 | 13.067 | 0.2553 | 3.917 | [3.679, 4.195] | <0.0001 | NYXO WIN |
| 15 | `causal_lm.train_step.b1x32_f32` | 27.994 | 51.752 | 0.5409 | 1.849 | [1.493, 2.312] | 0.000004 | NYXO WIN |
| 16 | `gradcheck.mlp.b4x8_8_12_4_f64` | 22.201 | 46.389 | 0.4786 | 2.089 | [1.885, 2.274] | <0.0001 | NYXO WIN |
| 17 | `gradcheck.causal_lm.b1x5_f64_sampled` | 8.069 | 13.099 | 0.6160 | 1.623 | [1.339, 1.946] | <0.0001 | NYXO WIN |
| 18 | `causal_lm.lora_train_step.b1x32_f32` | 26.326 | 39.514 | 0.6663 | 1.501 | [1.217, 1.839] | <0.0001 | NYXO WIN |
| 19 | `trainer.grad_accum.b7x8_accum3_f32` | 8.530 | 18.147 | 0.4701 | 2.127 | [1.868, 2.457] | <0.0001 | NYXO WIN |
| 20 | `trainer.checkpoint_roundtrip.b1x8_f32` | 25.600 | 1166.105 | 0.0220 | 45.552 | [40.635, 53.517] | <0.0001 | NYXO WIN |

### Training phase breakdown (pooled medians, ms; phase timings never headline)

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

Correctness: gradcheck max abs errors 3.39e-09 (MLP, 192/192 elements) and
3.11e-10 (CausalLM, 8/1296 sampled elements) with zero failed elements;
grad-accumulation self-check PASS (2224 params, weights diff within 2e-4);
checkpoint roundtrip self-check PASS (weights and optimizer exact, dropout state
restored). The Python reference is a manual NumPy forward/analytical backward/
AdamW implementation, **not PyTorch/TensorFlow/JAX/PEFT**, none of which are
installed offline. Mixed precision remains unimplemented/rejected.

## Domain C — Model inference (16 matched rows)

13 rows vs ONNX Runtime 1.30.0 CPUExecutionProvider on the hand-encoded ONNX
graph from the same exported Safetensors checkpoint (IR 7, opset 17; model SHAs
in the manifest); 2 quantized rows and 1 SSE row vs manual independent
NumPy/stdlib references.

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

Model load supplementary (row 21, ms; not part of the headline):

| Side | Cold load median (n=4) | Cold range | Warm load median (n=20) | Warm range |
|---|---:|---|---:|---|
| nyxo | 16.629 | 11.047–20.001 | 15.461 | 12.000–22.951 |
| reference | 225.111 | 163.445–350.644 | 204.424 | 135.230–487.168 |

Quantized model rows use INT8 per-channel symmetric
(`weight_bytes=762,368`, 1.895x vs f32 linear weights, max abs logit diff vs
f32 engine 0.00964 ≤ 0.05) and INT4 group-32 symmetric (`weight_bytes=670,208`,
2.155x, max abs logit diff 0.14421 ≤ 0.5); NYXO dequantizes from cached packed
panels inside the timed forward while the NumPy reference pre-dequantizes once
(unequal work disclosed). `agent.sse.*` is a C-model-inference-category row
decoding a deterministic 128-delta stream in memory (no network/provider) vs a
manual CPython stdlib decoder. All 24 greedy tokens and `finish_reason` match
ONNX Runtime exactly; logits fingerprints match at 2e-4 relative + 1e-5 floor.

## Domain D — AI data infrastructure (15 matched rows)

| Idx | Benchmark | NYXO ms | Reference ms | R_t | S | 95% CI of S | MW p | Verdict |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 36 | `tokenizer.byte_level_encode_decode_240k` | 4.8503 | 5.8436 | 0.8300 | 1.205 | [1.125, 1.308] | <0.0001 | NYXO WIN |
| 37 | `agent.json.stringify_parse_512records` | 2.7754 | 4.7240 | 0.5875 | 1.702 | [1.634, 1.889] | <0.0001 | NYXO WIN |
| 38 | `agent.vector_index.cosine_2048x128_top10` | 0.2301 | 0.3050 | 0.7546 | 1.325 | [1.264, 1.378] | <0.0001 | NYXO WIN |
| 39 | `agent.vector_index.cosine_2048x128_top10_filtered` | 0.1486 | 0.1443 | 1.0298 | 0.971 | [0.932, 1.153] | 0.46047 | STATISTICAL TIE |
| 40 | `agent.retriever.hashing256_search_top5` | 0.0891 | 0.3792 | 0.2348 | 4.258 | [3.899, 4.448] | <0.0001 | NYXO WIN |
| 41 | `agent.retriever.build_context_900chars` | 0.0963 | 0.3987 | 0.2414 | 4.142 | [4.012, 5.334] | <0.0001 | NYXO WIN |
| 46 | `agent.ann.cosine_2048x128_top10` | 0.0933 | 0.3012 | 0.3098 | 3.228 | [3.102, 3.304] | <0.0001 | NYXO WIN |
| 47 | `agent.ann.cosine_2048x128_top10_filtered` | 0.1117 | 0.2803 | 0.3985 | 2.509 | [2.491, 2.543] | <0.0001 | NYXO WIN |
| 48 | `agent.ann.cosine_2048x128_batch32_top10` | 3.5482 | 6.3248 | 0.5610 | 1.783 | [1.626, 1.984] | <0.0001 | NYXO WIN |
| 49 | `agent.ann.persistence_save_load_128x128` | 8.7391 | 42.0678 | 0.2077 | 4.814 | [4.302, 5.578] | <0.0001 | NYXO WIN |
| 50 | `agent.ann.incremental_update_2048x128` | 11.8308 | 0.2208 | 53.5937 | 0.0187 | [0.0152, 0.0219] | <0.0001 | **NYXO LOSS** |
| 66 | `media.image.decode_png_1024x768` | 20.1280 | 28.3493 | 0.7100 | 1.408 | [1.287, 1.561] | <0.0001 | NYXO WIN |
| 67 | `media.image.resize_1024x768_to_256x192` | 5.2047 | 22.7712 | 0.2286 | 4.375 | [3.800, 4.890] | <0.0001 | NYXO WIN |
| 68 | `media.audio.logmel_10s_16k_80mel` | 6.2048 | 21.6299 | 0.2869 | 3.486 | [3.186, 3.942] | <0.0001 | NYXO WIN |
| 69 | `media.image.encode_png_256x192` | 0.1736 | 0.2469 | 0.7033 | 1.422 | [1.363, 1.540] | <0.0001 | NYXO WIN |

Rows 36–39: tokenizer vs pure-Python UTF-8 byte-list round trip (no tokenizer
library installed); JSON vs CPython stdlib `json`; vector search vs NumPy
float64 cosine over prebuilt arrays (NYXO clones JSON metadata per hit). Rows
40–41 and 46–50: manual independent NumPy/stdlib references — `Retriever`
against an independent Python retriever (`NumpyRetriever`/hashing embedding),
`AnnIndex` (HNSW) against a manual exact flat NumPy index
(`NumpyExactAnn`/`DynamicFlatAnn`) with recall@10 verified (NYXO recall 1.000
on this dataset, errors 0). **Row 50 is a genuine loss**: 48 structural HNSW
graph mutations (16 deletes + 16 inserts + 16 upserts, tombstoning) cost
11.83 ms vs 0.2208 ms for O(1) updates on a flat array/dict — a workload
asymmetry disclosed in the protocol; FAISS/hnswlib are absent offline. Rows
66–69: media vs Pillow 12.3.0 / NumPy mirror / zlib / NumPy rfft; the resize
reference is a NumPy mirror of NYXO's documented formula (same arithmetic).

## Domain E — Agents orchestration (6 matched rows)

| Idx | Benchmark | NYXO ms | Reference ms | R_t | S | 95% CI of S | MW p | Verdict |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 42 | `agent.tool_dispatch.add_sequential` | 0.0031 | 0.0174 | 0.1782 | 5.613 | [5.581, 5.645] | <0.0001 | NYXO WIN |
| 43 | `agent.tool_dispatch.add_concurrent_8threads` | 18.828 | 133.924 | 0.1406 | 7.113 | [6.596, 7.843] | <0.0001 | NYXO WIN |
| 44 | `agent.streaming.mock_text_315bytes` | 0.0161 | 0.0204 | 0.7912 | 1.264 | [1.242, 2.137] | <0.0001 | NYXO WIN |
| 45 | `agent.workflow.parallel8_plus1` | 1.664 | 2.210 | 0.7530 | 1.328 | [1.255, 1.415] | <0.0001 | NYXO WIN |
| 52 | `agent.tool_batch.mock8_sleep2ms_sequential` | 21.256 | 21.055 | 1.0095 | 0.991 | [0.969, 1.019] | 0.79676 | STATISTICAL TIE |
| 53 | `agent.tool_batch.mock8_sleep2ms_workers4` | 6.202 | 6.523 | 0.9508 | 1.052 | [1.023, 1.081] | 0.000029 | NYXO WIN |

Rows 42–45 and 52–53 compare native Rust `ToolRegistry`/`Agent`/`Workflow`/
`MockProvider` against manual independent CPython stdlib reference
implementations (dict registry, `threading` for 8-thread dispatch and 4-worker
tool batch, generator streaming, sequential tool batch). No LangGraph,
LangChain or other agent framework is installed, so these are **not**
framework-vs-framework comparisons. Row 52 is sleep-bound (8 calls × 2 ms,
16 ms floor) and a tie, demonstrating that wrapper overhead is not the claim;
row 53's parallel 4-worker batch reduces wall time to ~6.2 ms with verified
output order.

## Domain F — Data engineering (5 matched rows vs pandas 3.0.5)

| Idx | Benchmark | NYXO ms | Reference ms | R_t | S | 95% CI of S | MW p | Verdict |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 70 | `data.csv.read_200k_rows` | 121.227 | 370.080 | 0.3276 | 3.053 | [2.758, 3.566] | <0.0001 | NYXO WIN |
| 71 | `data.filter_200k_rows` | 4.632 | 11.348 | 0.4082 | 2.450 | [2.241, 2.658] | <0.0001 | NYXO WIN |
| 72 | `data.group_sum_200k_rows` | 29.790 | 65.604 | 0.4541 | 2.202 | [1.867, 2.582] | <0.0001 | NYXO WIN |
| 73 | `data.sort_200k_rows` | 104.957 | 150.423 | 0.6977 | 1.433 | [1.229, 1.643] | <0.0001 | NYXO WIN |
| 74 | `data.join_inner_200k_20k` | 2.981 | 5.510 | 0.5410 | 1.848 | [1.633, 2.059] | <0.0001 | NYXO WIN |

Both sides generate the identical 200,000-row, 7-column CSV in memory
(8,176,974 bytes, FNV-1a 64 `19393221b43a1c3b`) and the identical 20,000-row
lookup table; parse/build is excluded from the four derived-operation rows on
both sides. NYXO `nyx_data` uses typed column views, cached predicate masks,
`take_u32` gathers, identity hashing for the integer join, typed sort views and
a bounded persistent worker pool (`NYXO_NUM_THREADS`-respecting) for large
deterministic gathers; results remain bit-identical to the serial paths. Only
pandas is installed; Polars/PyArrow/DuckDB are absent offline.

## Real GPU rows — OpenCL 1.1, NYXO-ONLY (12 rows)

All GPU rows ran on the real OpenCL 1.1 device after
`GpuContext::verify_execution()` passed; each result was downloaded and
compared against the native CPU kernel. **No executable external GPU reference
framework exists on this host** (no CUDA toolkit/nvcc, no PyTorch/CuPy, no
pyopencl/OpenCL SDK), so these rows are classified **NYXO-ONLY** and are never
counted as wins or losses. `gpu.startup.open_context_cold` has n=4 (1 cold open
per block); all other rows have n=120 pooled samples.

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

Headline is the OpenCL event profiling duration of the kernel or transfer;
host e2e wall time is recorded separately. GPU-vs-CPU comparisons exist only as
NYXO-internal informational data, never as external wins. CUDA is not compiled
or executed; no CUDA claims are made.

## Non-WIN rows (complete list)

| Idx | Benchmark | Class | T_N (ms) | T_ref (ms) | S | 95% CI of S | MW p | Note |
|---:|---|---|---:|---:|---:|---|---:|---|
| 3 | `tensor.layernorm.256x512_f32` | STATISTICAL TIE | 0.7975 | 0.8302 | 1.041 | [0.7966, 1.103] | 0.99258 | 0.95–1.05 close flag; CI includes 1 |
| 39 | `agent.vector_index.cosine_2048x128_top10_filtered` | STATISTICAL TIE | 0.1486 | 0.1443 | 0.971 | [0.932, 1.153] | 0.46047 | 0.95–1.05 close flag; CI includes 1 |
| 50 | `agent.ann.incremental_update_2048x128` | **NYXO LOSS** | 11.8308 | 0.2208 | 0.0187 | [0.0152, 0.0219] | <0.0001 | HNSW 48 structural mutations vs O(1) flat updates |
| 52 | `agent.tool_batch.mock8_sleep2ms_sequential` | STATISTICAL TIE | 21.2559 | 21.0554 | 0.991 | [0.969, 1.019] | 0.79676 | sleep-bound 16 ms floor; CI includes 1 |

No matched row is INVALID or NOT YET TESTED. All 12 GPU rows are NYXO-ONLY.

## Host-load disclosure and block stability

The reference host is a shared Windows desktop with background workloads that
were not killed (Unity, browser, chat/communication apps, audio service).
Despite the clean official rerun (12/12 steps exit 0, all block SHA-256 values
recorded in `campaign_run.json`), block-level variance is material. Across the
4 blocks, the per-board median max/min ratio of block medians was: NYXO
median 1.72x (p75 2.16x, max 4.11x; 6/75 rows >3x, 0 >5x), original Python
median 1.79x (max 8.19x), M3 Python median 2.11x (max 5.69x). Per-block
relative geomean versus the row's overall pooled value: NYXO b1 1.154, b2
0.754, b3 1.044, b4 0.987; original Python b1 1.242, b2 0.932, b3 0.897,
b4 0.965; M3 Python b1 0.972, b2 0.601, b3 1.105, b4 1.154. This is disclosed
rather than hidden: all four blocks are pooled (never cherry-picked), and
classification requires both the bootstrap CI and the α = 0.01 Mann-Whitney
test. Absolute times are not comparable across campaigns/windows.

## Files

- `benchmarks/ai/benchmark_protocol_m3.json` — machine-readable Protocol 3.0
  (75 rows; SHA-256 `572005a9…`).
- `benchmarks/ai/AI_BENCHMARK_PROTOCOL_3.md` — Protocol 3.0 narrative.
- `benchmarks/ai/MISSION_3_SCORECARD.md` — 75-row scorecard with per-row
  provenance, timing, CI, p-value and classification.
- `benchmarks/ai/mission3_manifest.json` — 75-row manifest (protocol metadata,
  raw timings, pooled statistics, environment, SHA-256s).
- `benchmarks/ai/results/raw_m3/` — `block{1..4}_{nyxo,python,python_m3}.json`,
  `campaign_run.json`, per-step logs.
- `benchmarks/ai/results/comparison_m3.json` / `.md` — comparison tables and
  validation details; `results/methodology_audit_m3.json` — independent audit
  (75/75, 785 checks).
- `benchmarks/ai/run_campaign_m3.py`, `compare_results_m3.py`,
  `python_baseline_m3.py`, `python_m3_training.py`, `python_m3_agents.py` —
  campaign runner, comparator/auditor and reference modules.

## Protocol 3.0 limitations

- **Manual references, not PyTorch/TensorFlow/JAX/PEFT/FAISS/hnswlib/
  LangChain/LangGraph/llama.cpp.** None are installed offline; the 25 new
  matched rows compare against independently written NumPy/stdlib reference
  code. They are fair executable Baselines, but they are not claims against
  those frameworks.
- **No GPU external baseline; no CUDA.** OpenCL 1.1 on a GT 730 only;
  no CUDA toolkit/nvcc, no usable CUDA device, no external GPU framework.
- **Unequal work disclosed** for quantized matmul (cached packed-panel
  dequantize inside timed call vs pre-dequantized OpenBLAS SGEMM) and fused
  attention (online-softmax vs materialised reference; not FlashAttention).
- **Row 50 ANN incremental update** compares structural HNSW graph mutations
  against O(1) flat-array updates; it remains a loss and is reported as such.
- **Shared host / block variance** as disclosed above; pooled medians and
  bootstrap CIs are reported per row; no single combined score exists.
- **Tiny synthetic model** (295,552 parameters, seed 7) for inference and
  training rows; no real production LLM, no long contexts (>64 tokens), no
  hosted provider latency.
- **Weight-only quantization** (no activation quantization, integer GEMM or
  quantized training); mixed precision is rejected by `Trainer`.
- **`cargo fmt --check` blocked** on this host: `rustfmt`/`cargo-fmt.exe` is not
  installed for the `stable-x86_64-pc-windows-gnu` toolchain.

---

# Historical Protocol 2.5 results (Omniversal P9, superseded, preserved)

The following section is the Protocol 2.5 report content, preserved unchanged
apart from this heading. Its files (`benchmark_protocol.json`,
`AI_BENCHMARK_MANIFEST.json`, `results/raw/run*`, `results/nyxo_ai_bench.json`,
`results/python_numpy_bench.json`, `results/comparison.json`/`.md` and
`docs/ai/NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md`) remain byte-for-byte untouched.

## Original Protocol 2.5 report text (preserved)

Measured on 2026-12-28 for the P9 milestone (benchmark protocol 2.5, manifest 2.5) on the
reference host. The frozen 0.1.0 language baseline (`release/nyxo.exe`,
`benchmarks/NYXO_PERFORMANCE_REPORT.md`) is untouched and not part of these numbers.
This document is generated from the pooled artifacts (`results/comparison.json`,
`AI_BENCHMARK_MANIFEST.json`, `results/nyxo_ai_bench.json`, `results/python_numpy_bench.json`).

Three independent runs per harness were recorded in the same window, **interleaved**
(NYXO run i, then Python run i, for i = 1..3; fresh processes). Every measured iteration
was timed individually; raw per-rep timings of all runs are pooled (n = 3 x reps per row:
90 for 30-rep rows, 45 for 15-rep rows, 30 for 10-rep rows, 15 for 5-rep rows, 1,200 for
400-rep ANN search rows, 360 for 120-rep rows, 3 for the single-sample cold GPU startup).
Raw runs are in `results/raw/run{1..3}_{nyxo,python}.json`, pooled data in
`results/nyxo_ai_bench.json` and `results/python_numpy_bench.json`, verification/comparison
output in `results/comparison.md` and `results/comparison.json`, and the full protocol +
measured manifest in `AI_BENCHMARK_MANIFEST.json` (manifest 2.5, 75 protocol rows =
63 CPU rows [38 matched against a reference + 25 NYXO-only] + 12 real OpenCL GPU rows
NYXO-only; 37 rows are NYXO-only and never counted as wins or losses).

## Environment

| Item | Value |
|---|---|
| Host OS / arch | Windows 10 (10.0.19045), x86_64, 8 logical CPUs |
| CPU features detected by `nyx_tensor::cpu::detect_cpu` | SSE2, SSE4.1, SSE4.2, AVX; **no AVX2, no FMA** (runtime backend `avx1-runtime`) |
| NYXO build | `cargo build --release --offline -p nyx_ai_bench` (release: lto="thin", codegen-units=1), rustc 1.101.0 (4fe83d837 2026-12-22) |
| NYXO thread settings | `NYXO_NUM_THREADS` unset; `nyx_tensor::cpu::configured_threads()` = 8 |
| Python baseline | Python 3.14.7, NumPy 2.5.2, scipy-openblas 0.3.34.0.0 (`OpenBLAS 0.3.34.0.0  USE64BITINT DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=24`) |
| Python thread settings | `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8` |
| Data reference | pandas 3.0.5 on CPython 3.14.7 (NumPy 2.5.2) for the five Domain F rows |
| ONNX Runtime reference | `onnxruntime` 1.30.0, provider `CPUExecutionProvider` (available: AzureExecutionProvider, CPUExecutionProvider), session threads = ORT defaults (`intra_op_num_threads=0, inter_op_num_threads=0 (ONNX Runtime defaults)`) |
| ONNX model reference | ONNX IR 7, opset 17 graph hand-encoded by `benchmarks/ai/onnx_graph.py` from `results/model_export/` (`config.json` + `model.safetensors`), 1,468,511 bytes, SHA-256 `a6e3fcf807cd0efa36df582b4c17b98b1ae9d572374549003aea308185256fed` |
| CUDA | `cuda_available=false`: CUDA driver 90.10 is loaded and reports 1 device (GeForce GT 730, 4096 MiB, compute capability 2.1), but no CUDA kernels are compiled into this build; CUDA requests fail explicitly |
| GPU used (OpenCL) | `GeForce GT 730` on platform `NVIDIA CUDA`, vendor `NVIDIA Corporation`, driver `391.35`, device version `OpenCL 1.1 CUDA`, `OpenCL C 1.1`, 2 compute units, 1400 MHz max clock, max work-group 1024, 48 KiB local memory, 4096 MiB global memory, 64-bit addresses |
| OpenCL runtime | dynamically loaded OpenCL runtime (zero Rust dependencies); 18 kernels compiled at context open via `clBuildProgram` (`program_build_ms` recorded) |
| Excluded OpenCL CPU device | `Intel(R) Core(TM) i7-3770 CPU @ 3.40GHz [platform Intel(R) OpenCL]` - filtered out by `CL_DEVICE_TYPE_GPU` and never used |

The GPU backend is real and executed on the device above. Before any GPU row is emitted,
`GpuContext::verify_execution()` runs a device probe kernel and checks its result on the host;
every timed GPU row's output was then downloaded and compared against the native CPU kernel
(`result_verified=true` in the manifest). CUDA has no compiled backend. CPU rows never include
GPU numbers and are never labelled GPU.

Host-load note: the reference host is a shared desktop with bursty background activity
(occasional multi-millisecond pauses in individual reps, visible in the raw timings).
Protocol 2.5 therefore used an interleaved run order in one idle-checked window; per-row
CIs and Mann-Whitney U / Welch tests are reported so the reader can judge differences.
Absolute times are not comparable across protocol windows.

## Metric definitions (unambiguous)

- `T_NYXO`, `T_ref`: pooled median per-iteration wall time in milliseconds.
- `R_t = T_NYXO / T_ref`: time ratio. `R_t < 1` means NYXO is faster, `R_t > 1` slower.
- `S = T_ref / T_NYXO = 1 / R_t`: speedup of NYXO over the reference. `S > 1` NYXO faster.
- `R_throughput = P_NYXO / P_ref`: throughput ratio (equals `1 / R_t` on these rows).
- GPU rows: `Device ms` is the OpenCL event profiling duration
  (`CL_PROFILING_COMMAND_START..END`) of the kernel or transfer; `Host e2e ms`
  is the host wall time from enqueue to completion of the same command. Rows
  with a `cpu_counterpart` also report `S_cpu/gpu_kernel = T_CPU / T_GPU_kernel`
  and `S_cpu/gpu_e2e = T_CPU / T_GPU_e2e` as an informational NYXO-internal
  comparison (never an external win/loss).

## Verification

- Both harnesses use identical deterministic inputs, float32 inputs/outputs for matched
  rows (float64 only for finite-difference gradcheck rows), shapes, warmup and iteration
  counts. Outputs are compared using the pre-registered tolerance from
  `benchmark_protocol.json`. Domain F rows add exact equality checks for table shape,
  column types, CSV byte length, FNV-1a 64 hash and order-sensitive head/tail ids.
  Model greedy rows require exact equality of the 24 `generated_token_ids` and
  `finish_reason`. NYXO-only rows with a protocol self-check must report the named
  metric within its bound and `self_verified=true`.
- **All 38 matched rows PASS** (12 domain A, 13 domain C, 8 domain D, 5 domain F);
  `compare_results.py` exits 0 only if every verification passes, every self-check
  passes and the manifest covers all 75 protocol rows. All 14 protocol-declared
  self-checks PASS (4 P5 training, 2 quantized model, 8 P6). Fingerprints are
  deterministic across all three runs (worst absolute drift 0.0).
- Every matched row reports `(numel, first, sum64, abs_sum64)` fingerprint diffs within
  tolerance, throughput consistency and the per-row semantic checks; exact values are in
  `results/comparison.md` and the manifest. No matched row failed.
- 37 of 38 matched rows have Mann-Whitney U p < 0.05; `data.sort_200k_rows` (S = 0.984,
  p = 0.5201) is flagged close because 0.95 <= S <= 1.05 and is not statistically
  distinguishable from pandas in this window.
- GPU rows (12/12 output-verified + device self-test) and manifest coverage checks:
  `all_verified=True`, `manifest_ok=True`,
  `manifest_missing_measured_rows=[]`,
  `manifest_missing_reference_rows=[]`,
  `self_check_failures=[]`.

## Per-domain summary (no combined score)

| Domain | Matched rows | NYXO wins | NYXO losses | Geomean S (matched) | Geomean R_t | NYXO-only rows (no ratio) |
|---|---:|---:|---:|---:|---:|---:|
| `A_numerical_computing` | 12 | 4 | 8 | 0.954 | 1.049 | 0 |
| `B_machine_learning_training` | 0 | 0 | 0 | n/a | n/a | 9 |
| `C_model_inference` | 13 | 2 | 11 | 0.485 | 2.064 | 3 |
| `D_ai_data_infrastructure` | 8 | 5 | 3 | 0.984 | 1.016 | 7 |
| `E_agents_orchestration` | 0 | 0 | 0 | n/a | n/a | 6 |
| `F_data_engineering` | 5 | 2 | 3 | 1.023 | 0.977 | 0 |

Wins/losses count only matched rows with a reference implementation on this host; NYXO-only
rows are never counted as wins. Geomeans are computed only inside a domain, never across
domains. Total: **13 wins / 25 losses** out of 38 matched rows; no
combined score exists.

- Tensor kernel rows: 3/8 wins, geomean S = 0.928, geomean R_t = 1.078
  (`tensor.matmul.512x512_f32` S=0.852, `tensor.bmm.8x128x128_f32` S=1.416, `tensor.softmax.256x1024_f32` S=1.093, `tensor.layernorm.256x512_f32` S=1.101, `tensor.embedding.8192x256_idx128x64_f32` S=0.882, `tensor.attention.4x4x128x64_f32` S=0.937, `tensor.mlp.128x512_2048_relu_f32` S=0.686, `tensor.transformer_block.2x128x256_f32` S=0.667).
- Quantized matmul rows: 0/3 wins, geomean S = 0.723, geomean R_t = 1.384
  (`quant.matmul.int8_per_channel.256x512x256` S=0.584, `quant.matmul.int8_affine_per_tensor.256x512x256` S=0.894, `quant.matmul.int4_group32.256x512x256` S=0.723).
- Fused attention row: 1/1 wins, geomean S = 2.727, geomean R_t = 0.367
  (`attention.fused.causal_gqa.4x4x128x64_f32` S=2.727).
- Domain C: module `CausalLM` rows 0/10, geomean S = 0.342 (S = 0.240..0.500); engine rows: `model.engine.forward.b1x32_f32` S = 0.855 (loss), `model.engine.decode_step.ctx32_f32` S = 2.124 (win), `model.engine.generate.greedy_24tok_f32` S = 2.043 (win); 3 NYXO-only rows in domain C self-checked (2 quantized model rows and 1 SSE decoder row).
- Domain D: `tokenizer.byte_level_encode_decode_240k` S = 1.244, `agent.json.stringify_parse_512records` S = 2.324, `agent.vector_index.cosine_2048x128_top10` S = 1.921, `agent.vector_index.cosine_2048x128_top10_filtered` S = 1.100, `media.image.decode_png_1024x768` S = 0.321, `media.image.resize_1024x768_to_256x192` S = 3.751, `media.audio.logmel_10s_16k_80mel` S = 0.307, `media.image.encode_png_256x192` S = 0.388; 7 NYXO-only rows (5 ANN + 2 retriever).
- Domain F: `data.csv.read_200k_rows` S = 2.731, `data.filter_200k_rows` S = 0.732, `data.group_sum_200k_rows` S = 1.864, `data.sort_200k_rows` S = 0.984, `data.join_inner_200k_20k` S = 0.306.

## Domain A - matched NYXO CPU vs NumPy/OpenBLAS

Release `nyx_ai_bench` vs Python 3.14.7 / NumPy 2.5.2 linked against
scipy-openblas 0.3.34.0.0 with `OPENBLAS_NUM_THREADS=8`; NYXO persistent pool
8 threads, AVX1 kernels (no AVX2/FMA on this host). `R_t = T_NYXO / T_ref`;
`S = T_ref / T_NYXO`.

| Benchmark | NYXO ms (95% CI) | NumPy ms (95% CI) | R_t | S | p (Mann-Whitney) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `tensor.matmul.512x512_f32` | 2.7321 [2.5916, 3.0927] | 2.3274 [2.0771, 2.4354] | 1.174 | 0.852 | <0.0001 | loss |
| `tensor.bmm.8x128x128_f32` | 0.70460 [0.62660, 0.77490] | 0.99790 [0.98350, 1.0247] | 0.706 | 1.416 | <0.0001 | **win** |
| `tensor.softmax.256x1024_f32` | 2.9929 [2.7296, 3.1089] | 3.2702 [3.1848, 3.3213] | 0.915 | 1.093 | <0.0001 | **win** |
| `tensor.layernorm.256x512_f32` | 0.46720 [0.46250, 0.47920] | 0.51460 [0.51110, 0.52480] | 0.908 | 1.101 | 0.0003 | **win** |
| `tensor.embedding.8192x256_idx128x64_f32` | 2.6170 [2.4643, 2.6732] | 2.3085 [2.2777, 2.3266] | 1.134 | 0.882 | <0.0001 | loss |
| `tensor.attention.4x4x128x64_f32` | 6.0084 [5.8160, 6.1476] | 5.6281 [5.5397, 5.6732] | 1.068 | 0.937 | 0.0218 | loss |
| `tensor.mlp.128x512_2048_relu_f32` | 9.9397 [9.5169, 10.162] | 6.8203 [6.6486, 7.0225] | 1.457 | 0.686 | <0.0001 | loss |
| `tensor.transformer_block.2x128x256_f32` | 14.007 [13.484, 14.235] | 9.3434 [9.1445, 9.7508] | 1.499 | 0.667 | <0.0001 | loss |
| `quant.matmul.int8_per_channel.256x512x256` | 1.0944 [1.0030, 1.1896] | 0.63960 [0.62510, 0.70820] | 1.711 | 0.584 | <0.0001 | loss |
| `quant.matmul.int8_affine_per_tensor.256x512x256` | 1.0355 [1.0043, 1.0877] | 0.92555 [0.79430, 0.99000] | 1.119 | 0.894 | 0.0001 | loss |
| `quant.matmul.int4_group32.256x512x256` | 1.2815 [1.2053, 1.3145] | 0.92600 [0.90510, 0.95220] | 1.384 | 0.723 | <0.0001 | loss |
| `attention.fused.causal_gqa.4x4x128x64_f32` | 5.0330 [4.6040, 5.8901] | 13.725 [13.200, 14.174] | 0.367 | 2.727 | <0.0001 | **win** |

Workload notes (unchanged workloads from protocol 2.3; only the pooled numbers are new):

- **Quantized matmul (3 rows, 256x512 @ 512x256 + bias, f32 activations, weight-only):**
  NYXO runs the fused `nyx_nn::quant::quantized_matmul` hybrid packed-panel kernel that
  dequantizes packed weights inside every timed call (INT8 per-channel symmetric 132,096
  weight bytes = 3.97x compression; INT8 per-tensor affine 131,080 bytes = 4.00x; INT4
  group-32 symmetric 81,920 bytes = 6.40x). The NumPy reference mirrors the exact
  quantization rules once before timing and then runs OpenBLAS SGEMM on the
  pre-dequantized f32 weight. This is **not equal work**: the Python side runs a tuned
  SGEMM on already-dequantized weights. NYXO still loses 0/3 (S = 0.584 / 0.894 / 0.723),
  reported as measured.
- **Fused causal GQA attention (1 row):** B=4, Hq=4, Hkv=2, S=128, D=64, causal,
  `start_pos=0`. NYXO runs the single-pass CPU online-softmax GQA kernel
  (`nyx_nn::attention::fused_attention`, row-parallel over the persistent pool, f32 only);
  it is **explicitly NOT FlashAttention** (no GPU, no SRAM tiling, no vectorised exp, no
  backward). The reference materialises the `S x S` score matrix, applies the causal mask,
  softmaxes and runs batched OpenBLAS GEMMs. The S = 2.727 gap includes the reference's
  score-matrix materialisation and is not a claim against FlashAttention.

## Domain C - matched NYXO CPU vs ONNX Runtime 1.30.0 (model inference)

Both harnesses execute the same deterministic tiny `CausalLM` (295,552 parameters, seed 7:
2 layers, hidden 128, FF 256, 4 query heads, 2 KV heads, head dim 32, vocab 512, max seq 64,
RMSNorm, RoPE, GELU, tied embeddings, f32) with identical token ids and greedy loop. NYXO
runs `nyx_nn::CausalLM` under `no_grad` (the `model.*` module rows) or the plain-tensor
`CausalLMEngine` (`model.engine.*`, no autograd tape, fused attention). The reference is
ONNX Runtime 1.30.0 `CPUExecutionProvider` on the ONNX IR 7 / opset 17 graph hand-encoded
from the exported Safetensors checkpoint by `benchmarks/ai/onnx_graph.py` (PyTorch/transformers
and the `onnx` Python package are not installed). ORT session threads are its defaults (0/0).

| Benchmark | NYXO ms (95% CI) | ORT ms (95% CI) | R_t | S | p (Mann-Whitney) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `model.forward.b1x32_f32` | 4.4387 [4.4072, 4.5278] | 1.0727 [1.0257, 1.1538] | 4.138 | 0.242 | <0.0001 | loss |
| `model.forward.b4x32_f32` | 13.191 [13.048, 13.296] | 3.1723 [2.9600, 3.2658] | 4.158 | 0.240 | <0.0001 | loss |
| `model.kv_cache_decode.24steps_f32` | 34.576 [34.503, 34.730] | 15.983 [14.557, 17.055] | 2.163 | 0.462 | <0.0001 | loss |
| `model.generate.greedy_24tok_f32` | 39.371 [39.007, 39.862] | 15.782 [15.108, 16.754] | 2.495 | 0.401 | <0.0001 | loss |
| `model.prefill.t8_f32` | 2.3064 [2.2828, 2.3488] | 0.77500 [0.73080, 0.85980] | 2.976 | 0.336 | <0.0001 | loss |
| `model.prefill.t32_f32` | 4.4595 [4.4300, 4.5030] | 1.5491 [1.4442, 1.6782] | 2.879 | 0.347 | <0.0001 | loss |
| `model.prefill.t64_f32` | 7.7093 [7.5622, 7.9375] | 2.0806 [1.9992, 2.1307] | 3.705 | 0.270 | <0.0001 | loss |
| `model.decode_step.ctx8_f32` | 1.4242 [1.4149, 1.4352] | 0.71245 [0.69130, 0.71880] | 1.999 | 0.500 | <0.0001 | loss |
| `model.decode_step.ctx32_f32` | 1.7882 [1.7687, 1.8151] | 0.67365 [0.64750, 0.69760] | 2.655 | 0.377 | <0.0001 | loss |
| `model.decode_step.ctx60_f32` | 2.0020 [1.9748, 2.0189] | 0.68455 [0.65480, 0.71960] | 2.925 | 0.342 | <0.0001 | loss |
| `model.engine.forward.b1x32_f32` | 1.6135 [1.6089, 1.6250] | 1.3795 [1.3549, 1.4118] | 1.170 | 0.855 | <0.0001 | loss |
| `model.engine.decode_step.ctx32_f32` | 0.35600 [0.34310, 0.36070] | 0.75620 [0.67080, 0.79570] | 0.471 | 2.124 | <0.0001 | **win** |
| `model.engine.generate.greedy_24tok_f32` | 9.3077 [9.2311, 9.3707] | 19.020 [17.811, 21.202] | 0.489 | 2.043 | <0.0001 | **win** |

- The module-level `CausalLM` loses every row to ONNX Runtime (S = 0.240..0.500). Not hidden.
- `model.engine.forward.b1x32_f32`: 1.6135 vs 1.3795 ms, S = 0.855, loss.
- `model.engine.decode_step.ctx32_f32`: 0.3560 vs 0.7562 ms, S = 2.124, win.
- `model.engine.generate.greedy_24tok_f32`: 9.3077 vs 19.0201 ms, S = 2.043, win.
- Both engine wins are verified by exact token equality against ORT (24 tokens,
  `finish_reason=length`). No fallback, quantized reference or cached graph flatters NYXO.

### NYXO-only quantized model rows (self-checked, never wins/losses)

| Benchmark | NYXO ms (95% CI) | Engine | Weight bytes (ratio vs f32 linear) | Max abs logit diff vs f32 engine | Bound | Self-check |
|---|---:|---|---:|---:|---:|---|
| `model.quant.int8_per_channel.forward.b1x32` | 1.7297 [1.7104, 1.7547] | int8_per_channel_sym | 762,368 (1.895x) | 0.00964 | 0.05 | PASS |
| `model.quant.int4_group32.forward.b1x32` | 2.2054 [2.1911, 2.2270] | int4_group32_sym | 670,208 (2.155x) | 0.14421 | 0.5 | PASS |

f32 linear weight bytes = 1,444,352 (229,376 of 295,552 parameters are in the 7 quantized
linear layers; embeddings, tied LM head and norms remain f32). Throughput:
18,500 tokens/s (INT8, 1.7297 ms) and 14,510 tokens/s (INT4, 2.2054 ms)
at B=1, S=32; the f32 engine runs this workload in
1.6135 ms (see table above).
Quantization here is slower on this CPU than f32 because the packed dequantize-and-FMA
kernel is not vectorised; it is not compared against an external quantized runtime because
none is installed. The measured value is accuracy/memory compression and a verified
numerical self-check, not a speed claim.

### NYXO-only SSE decode row (self-checked, never a win/loss)

| Benchmark | NYXO ms (95% CI) | Rate | Stream | Decode check | Self-check |
|---|---:|---:|---|---|---|
| `agent.sse.decode_openai_stream_128deltas` | 0.49095 [0.49030, 0.49470] | 260,719.0 delta events/s (44.7 MB/s) | 21,946 bytes, 128 deltas, 130 events, 97-byte chunks | 786 output bytes exact, `finish_reason=stop`, 0 mismatches | SSE decode mismatches 0 <= 0 -> PASS |

Times `nyx_agents::sse::OpenAiStreamDecoder`/`SseParser` in memory: no network, TLS or
provider involved, and no external streaming decoder baseline is installed. NYXO-only.

## Domain D - matched NYXO vs Python reference

| Benchmark | NYXO ms (95% CI) | Python ms (95% CI) | R_t | S | p (Mann-Whitney) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `tokenizer.byte_level_encode_decode_240k` | 3.3376 [3.1450, 3.4814] | 4.1521 [3.8729, 4.3991] | 0.804 | 1.244 | <0.0001 | **win** |
| `agent.json.stringify_parse_512records` | 1.5146 [1.5053, 1.5230] | 3.5200 [3.3844, 3.6395] | 0.430 | 2.324 | <0.0001 | **win** |
| `agent.vector_index.cosine_2048x128_top10` | 0.10690 [0.10610, 0.10770] | 0.20540 [0.20490, 0.20620] | 0.520 | 1.921 | <0.0001 | **win** |
| `agent.vector_index.cosine_2048x128_top10_filtered` | 0.07400 [0.07390, 0.07430] | 0.08140 [0.08090, 0.08170] | 0.909 | 1.100 | <0.0001 | **win** |
| `media.image.decode_png_1024x768` | 48.061 [47.883, 48.447] | 15.433 [14.397, 16.294] | 3.114 | 0.321 | <0.0001 | loss |
| `media.image.resize_1024x768_to_256x192` | 3.4783 [3.4667, 3.4936] | 13.046 [12.726, 13.258] | 0.267 | 3.751 | <0.0001 | **win** |
| `media.audio.logmel_10s_16k_80mel` | 35.269 [34.984, 35.544] | 10.842 [10.764, 10.998] | 3.253 | 0.307 | <0.0001 | loss |
| `media.image.encode_png_256x192` | 0.39505 [0.38790, 0.39560] | 0.15345 [0.15260, 0.15650] | 2.574 | 0.388 | <0.0001 | loss |

Verification: tokenizer round trip and 240,000-byte length on both sides; JSON serialized
length and round-trip equality on both sides; vector top-1 ids match (`doc-00001`
unfiltered, `doc-00011` filtered) with scores within `1e-5`; media decode and resize require
exact fingerprints, log-mel uses 1e-3 rel + 1e-2 abs, PNG encode uses 1e-3 rel.
Disclosures: Python tokenization is a pure-Python UTF-8 byte-list round trip (no tokenizer
library installed); Python JSON uses CPython's C-accelerated stdlib `json`; Python vector
search uses NumPy float64 dot/norm over prebuilt arrays with no metadata handling while
NYXO clones JSON metadata per hit. Media reference is Pillow / NumPy mirrors / zlib.
NYXO implementations are pure Rust, zero-dependency in-crate code.

Media rows (protocol 2.4 workloads): image is the committed 1024x768 RGB photo fixture;
resize is bilinear 1024x768 -> 512x384 against a NumPy mirror of the same formula; PNG
decode vs Pillow, PNG encode vs NumPy + zlib stored-block encoder; log-mel (10 s 16 kHz
mono tone WAV, 400-sample window / 160 hop, 64 HTK mels) vs NumPy float64 rfft. The three
media losses (decode S = 0.321, log-mel 0.307, encode 0.388) and the resize win (3.751)
are reported as measured.

### NYXO-only ANN rows (HNSW over `nyx_agents::ann`, self-checked, never wins/losses)

FAISS and hnswlib are not installed, so the five P6 approximate nearest-neighbour rows are
NYXO-only. Each search row builds the same deterministic HNSW graph (`M=16`,
`ef_construction=200`, `ef_search=64`) over 2,048 clustered 128-d float32 vectors (32
clusters, 64 noisy points each) and verifies recall@10 over 32 held-out queries against
NYXO's own exact `VectorIndex` (a protocol-declared self-check, not an external comparison).

| Benchmark | NYXO ms (95% CI) | Rate | Verification / key metrics | Self-check |
|---|---:|---:|---|---|
| `agent.ann.cosine_2048x128_top10` | 0.05490 [0.05490, 0.05510] | 18,214.94 queries/s | recall@10 1.000 (error 0.000 <= 0.05) on 32 queries, top-1 `doc-00515` score 0.998667, build 287.4 ms (untimed) | ann_recall_at_10_error = 0.0 <= 0.05 -> PASS |
| `agent.ann.cosine_2048x128_top10_filtered` | 0.05820 [0.05810, 0.05920] | 17,182.13 queries/s | filtered recall@10 1.000 on 32 queries, filter `group=3` (256 of 2,048 match), top-1 `doc-00515` | ann_filtered_recall_at_10_error = 0.0 <= 0.05 -> PASS |
| `agent.ann.cosine_2048x128_batch32_top10` | 1.8250 [1.8205, 1.8318] | 17,534.25 queries/s | 32 queries per iteration, 57.2 us/query, recall@10 1.000 (error 0.000 <= 0.05) | ann_recall_at_10_error = 0.0 <= 0.05 -> PASS |
| `agent.ann.persistence_save_load_128x128` | 5.8701 [5.6695, 6.0751] | 170.35 roundtrips/s | 128-vector index, `nyxo.ann_index.v1`, 262,587 bytes, reloaded `to_json()` identical (mismatches 0) | ann_persistence_mismatches = 0 <= 0.0 -> PASS |
| `agent.ann.incremental_update_2048x128` | 6.5014 [6.1635, 6.9778] | 7,383.08 mutations/s | 48 mutations/iter (16 removes + 16 inserts + 16 upserts); live 2064, nodes 3088, tombstones 1024, errors 0 | ann_update_errors = 0 <= 0.0 -> PASS |

Reading these honestly:

- Recall@10 is 1.000 for both unfiltered and filtered search on this clustered synthetic
  dataset; it is an approximate algorithm and this is not a claim about arbitrary
  distributions.
- Single-query HNSW search is 0.0549 ms vs 0.1069 ms for the exact `VectorIndex` in this window on the same 2,048 x 128 dataset
  (same NYXO engine, informational only: the exact row is the one matched against
  Python/NumPy). Graph build is untimed.
- `search_batch` is sequential inside one call; it is not a parallel batch and has no
  SIMD distance kernel. The filtered row evaluates filters on collected nodes while
  non-matching nodes still route.
- The persistence row uses a 128-vector index (not 2,048) because `nyx_json` serialization
  and parsing dominate at 2,048 vectors; it stores vectors, metadata, adjacency lists and
  RNG state, and load runs strict graph validation.
- The incremental row verifies exact live/node/tombstone accounting after timing;
  deleted nodes stay in the graph as routing tombstones (no compaction/rebuild row).

### NYXO-only retriever rows (Domain D, self-checked, never wins/losses)

| Benchmark | NYXO ms (95% CI) | Rate | Key metrics |
|---|---:|---:|---|
| `agent.retriever.hashing256_search_top5` | 0.04390 [0.04380, 0.04430] | 22,779.0 queries/s | 480 indexed chunks, top `doc-004` score 0.578088 |
| `agent.retriever.build_context_900chars` | 0.05030 [0.05020, 0.05040] | 19,880.7 contexts/s | 624 chars of 900-char budget returned, 5 sources |

## Domain F - matched NYXO `nyx_data` vs pandas 3.0.5 (data engineering)

Both harnesses generate the identical 200,000-row, 7-column CSV in memory
(`id,cat,region,amount,qty,active,note`, 8,176,974 bytes, FNV-1a 64 `19393221b43a1c3b`,
schema `int,str,str,float,int,bool,str`) and the identical 20,000-row lookup table
(`id,bucket,weight`). NYXO uses `nyx_data` (dependency-free pure Rust, single-threaded);
Python uses pandas 3.0.5 (`pd.read_csv`, boolean masks, `groupby(...).agg`,
`sort_values(..., kind="mergesort")`, `merge`). Parse/build is excluded from the four
derived-operation rows on both sides; the read row parses the identical CSV string from
memory rather than disk.

| Benchmark | NYXO ms (95% CI) | pandas ms (95% CI) | R_t | S | p (Mann-Whitney) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `data.csv.read_200k_rows` | 72.251 [70.002, 74.886] | 197.320 [191.577, 202.098] | 0.366 | 2.731 | <0.0001 | **win** |
| `data.filter_200k_rows` | 8.4230 [7.9497, 8.5517] | 6.1616 [5.8567, 6.6168] | 1.367 | 0.732 | <0.0001 | loss |
| `data.group_sum_200k_rows` | 21.506 [18.891, 22.706] | 40.089 [38.981, 43.386] | 0.536 | 1.864 | <0.0001 | **win** |
| `data.sort_200k_rows` | 74.439 [72.886, 75.788] | 73.278 [72.659, 75.987] | 1.016 | 0.984 | 0.5201 | close (S 0.95-1.05) |
| `data.join_inner_200k_20k` | 10.568 [10.398, 10.720] | 3.2369 [3.1803, 3.3157] | 3.265 | 0.306 | <0.0001 | loss |

Exact checks enforced on every Domain F row: table fingerprint (rel 1e-9 + abs 1e-5;
group-by rel 1e-7 + abs 1e-6) plus exact `rows`, `cols`, `out_rows`, `out_cols`,
`column_types`, `csv_bytes`, `csv_fnv1a` (read) and order-sensitive `head_ids`/`tail_ids`.
Reading honestly: CSV read (S = 2.731) and group-by (S = 1.864) are NYXO wins; filter
(S = 0.732) and inner join (S = 0.306) are pandas wins; sort (S = 0.984, p = 0.5201) is
flagged close and not statistically distinguishable. Polars, PyArrow and DuckDB are not
installed offline, so pandas is the only data-engine reference.

## Domain B - NYXO-only training rows (no external reference)

| Benchmark | NYXO ms (95% CI) | Rate | Key metrics |
|---|---:|---:|---|
| `mlp.train_step.b128_512_512_10_adamw_f32` | 17.337 [17.086, 17.797] | 57.68 training steps/s | 267,786 params, loss 1.975 -> 1.607, 11.95 GFLOP/s |
| `mlp.forward_backward.b128_512_512_10_f32` | 8.3250 [8.2032, 8.4464] | 120.12 forward+backward steps/s | forward+backward, loss 2.303, 24.90 GFLOP/s |
| `mlp.optimizer_step.adamw_512x512_f32` | 8.7783 [8.7144, 8.8484] | 113.92 optimizer steps/s | AdamW step, parameters 267,786 |
| `causal_lm.train_step.b1x32_f32` | 26.537 [25.712, 27.921] | 37.68 training steps/s | 295,552 params, loss 5.535 -> 1.028 |
| `gradcheck.mlp.b4x8_8_12_4_f64` | 10.683 [10.419, 10.958] | 93.60 gradcheck passes/s | checked 192/192, failed 0, max_abs_error 3.395e-09, max_rel_error 1.376e-05, self_verified=true |
| `gradcheck.causal_lm.b1x5_f64_sampled` | 5.1235 [5.0540, 5.2351] | 195.18 sampled gradcheck passes/s | checked 8/1296, failed 0, max_abs_error 3.108e-10, max_rel_error 5.440e-07, self_verified=true |
| `causal_lm.lora_train_step.b1x32_f32` | 18.986 [18.713, 19.422] | 52.67 training steps/s | 322,176 params, LoRA 26,624 params / 12 modules (rank 8), loss 6.039 -> 4.313 |
| `trainer.grad_accum.b7x8_accum3_f32` | 5.9574 [5.8214, 6.1289] | 167.86 trainer epochs/s | params 2224, optimizer_steps 2, loss diff 0, grad-norm diff 2.750e-08, weight diff 2.980e-08, self_verified=true |
| `trainer.checkpoint_roundtrip.b1x8_f32` | 19.123 [18.290, 19.828] | 52.29 save+load roundtrips/s | checkpoint_bytes 3,552,383, optimizer_steps 3, weights diff 0.0, optimizer diff 0.0, dropout_state_restored=true (4 sites), self_verified=true |

No PyTorch/transformers/JAX/PEFT training baseline exists on this host, so these rows are
single-host NYXO measurements without win/loss ratios. P5 notes: gradcheck rows time the
public `nyx_autograd::gradcheck` pass (central differences, eps=1e-6, atol=1e-5, rtol=1e-4);
the LoRA row runs 30 sequential steps on adapters only; the grad-accum row verifies a
partial final group (3+1) against the full-batch mean; the checkpoint row verifies weights,
optimizer state and dropout RNG state exact resume across 4 dropout sites.

## Domain E - NYXO-only agent rows (no external reference)

| Benchmark | NYXO ms (95% CI) | Rate | Key metrics |
|---|---:|---:|---|
| `agent.tool_dispatch.add_sequential` | 0.00210 [0.00210, 0.00210] | 476,190.48 calls/s | per_call_us 2.1 |
| `agent.tool_dispatch.add_concurrent_8threads` | 7.9055 [7.4181, 8.2466] | 1,011,953.70 calls/s | 8 threads x 8,000 calls/iter; per_call_us_wall 1.023 |
| `agent.streaming.mock_text_315bytes` | 0.02460 [0.02460, 0.02470] | 40,650.41 runs/s | 315 bytes, 27 events/run, 1,097,561 events/s, output_verified=True |
| `agent.workflow.parallel8_plus1` | 0.89295 [0.88440, 0.90710] | 1,119.88 workflows/s | 9 tool steps, 10,329 steps/s |
| `agent.tool_batch.mock8_sleep2ms_sequential` | 22.053 [21.762, 22.312] | 362.77 calls/s | 8 calls x 2 ms sleep, max_parallel_tools=1, mismatches 0, self_verified=true |
| `agent.tool_batch.mock8_sleep2ms_workers4` | 5.9482 [5.7055, 6.0141] | 1,344.94 calls/s | 8 calls x 2 ms sleep, max_parallel_tools=4, mismatches 0, self_verified=true |

No external agent framework baseline exists on this host. The two tool-batch rows run the
same MockProvider-backed `Agent::run` with 8 tool calls that each sleep 2 ms:
sequential (22.0528 ms) vs bounded parallel with 4 workers (5.9482 ms),
a 3.71x wall-time reduction with all 8 results verified in input
order (0 mismatches). The 16 ms / 4 ms sleep floors dominate, so this measures batch
scheduling and fan-out/fan-in, not CPU throughput.

## Real GPU results (OpenCL 1.1, NYXO-only rows)

These rows ran on the real OpenCL GPU device after `GpuContext::verify_execution()` passed;
every kernel/transfer output was downloaded and compared against the native CPU result
(`result_verified=true` in the manifest). No reference GPU framework (PyTorch/CuPy) is
installed, so GPU rows have no external win/loss ratio. `Device ms` is the OpenCL event
profiling duration; `Host e2e ms` is host wall time from enqueue to completion.

| Benchmark | Device ms (95% CI) | Host e2e ms | Rate | Verified |
|---|---:|---:|---:|---|
| `gpu.startup.open_context_cold` | 312.887 [225.324, 417.755] | same (host wall clock) | 3.2 | device self-test (`program_build_ms` median 23.51) |
| `gpu.startup.open_context_warm` | 422.280 [400.444, 429.688] | same (host wall clock) | 2.4 | device self-test (`program_build_ms` median 6.11) |
| `gpu.transfer.h2d_4MB_f32` | 1.4666 [1.4504, 1.7139] | 1.759 | 681.8 | bit-exact round trip |
| `gpu.transfer.d2h_4MB_f32` | 1.7002 [1.6977, 1.7062] | 2.134 | 588.2 | bit-exact round trip |
| `gpu.elementwise.add_1M_f32` | 1.0112 [1.0105, 1.0119] | 3.769 | 988.9 | max abs diff 0 vs CPU (tol 1e-06) |
| `gpu.elementwise.silu_1M_f32` | 0.77728 [0.77699, 0.77818] | 3.844 | 1,286.5 | max abs diff 0 vs CPU (tol 1e-05) |
| `gpu.gemv.1024x1024_f32` | 0.41906 [0.41709, 0.55472] | 3.161 | 2,386.3 | max abs diff 1.5e-05 vs CPU (tol 0.005) |
| `gpu.gemm.512x512_f32` | 9.2409 [9.2328, 9.2697] | 12.305 | 108.2 | max abs diff 0 vs CPU (tol 0.005) |
| `gpu.reduction.sum_1M_f32` | 3.0522 [2.5529, 3.4165] | 3.052 | 327.6 | max abs diff 0 vs CPU (tol 0.25) |
| `gpu.softmax.256x1024_f32` | 0.30251 [0.30170, 0.57741] | 3.298 | 3,305.7 | max abs diff 0 vs CPU (tol 1e-05) |
| `gpu.layernorm.256x512_f32` | 0.23717 [0.23658, 0.23869] | 3.309 | 4,216.4 | max abs diff 1e-06 vs CPU (tol 0.001) |
| `gpu.attention.4x4x128x64_f32` | 39.993 [39.992, 39.994] | 42.659 | 25.0 | max abs diff 0 vs CPU (tol 0.002) |

### NYXO GPU vs NYXO CPU on identical workloads (informational, not an external win/loss)

| GPU row | CPU row | GPU kernel ms | GPU e2e ms | NYXO CPU ms | S_cpu/gpu_kernel | S_cpu/gpu_e2e | GPU faster (kernel / e2e) |
|---|---|---:|---:|---:|---:|---:|---|
| `gpu.gemm.512x512_f32` | `tensor.matmul.512x512_f32` | 9.2409 | 12.3052 | 2.7321 | 0.296 | 0.222 | no / no |
| `gpu.softmax.256x1024_f32` | `tensor.softmax.256x1024_f32` | 0.3025 | 3.2979 | 2.9929 | 9.894 | 0.908 | yes / no |
| `gpu.layernorm.256x512_f32` | `tensor.layernorm.256x512_f32` | 0.2372 | 3.3091 | 0.4672 | 1.970 | 0.141 | yes / no |
| `gpu.attention.4x4x128x64_f32` | `tensor.attention.4x4x128x64_f32` | 39.9929 | 42.6586 | 6.0084 | 0.150 | 0.141 | no / no |

Interpretation: on this entry-level GT 730 (2 compute units, OpenCL 1.1) the GPU beats
NYXO's own CPU on softmax and LayerNorm kernels but is slower on GEMM and on the
straightforward per-query attention kernel (not FlashAttention). Host e2e times are noisy
on the shared desktop (occasional multi-ms scheduler pauses). No external GPU baseline was
run, so none of these are external wins.

## Files

- `benchmarks/ai/benchmark_protocol.json` - static 75-row protocol 2.5.
- `benchmarks/ai/AI_BENCHMARK_MANIFEST.json` - generated manifest 2.5 (protocol + measured rows + pooled raw timings + statistics + checksums + environment + ORT model SHA-256 + pandas version).
- `benchmarks/ai/results/nyxo_ai_bench.json`, `benchmarks/ai/results/python_numpy_bench.json` - pooled rows.
- `benchmarks/ai/results/raw/run{1..3}_{nyxo,python}.json` - pooled source runs.
- `benchmarks/ai/results/comparison.md`, `comparison.json` - generated comparison tables, per-domain summary, verification details, CIs, p-values, GPU-vs-CPU information table.
- `benchmarks/ai/results/model_export/` - `config.json` + `model.safetensors` (seed-7 checkpoint exported by `nyx_ai_bench --export-model`).
- `benchmarks/ai/results/onnx_crosscheck/` - NYXO MLP export + inputs/expected for `onnx_crosscheck.py`.

## Honest limitations

- **Not equal work on quantized matmul and fused attention rows.** The quantized-matmul
  reference pre-dequantizes once and runs OpenBLAS SGEMM (NYXO loses 0/3); the
  fused-attention reference materialises the score matrix and runs batched OpenBLAS
  GEMMs (NYXO's online-softmax kernel wins there but is not FlashAttention). Both are
  disclosed in the protocol and notes.
- **No PyTorch/transformers/HF/llama.cpp/FAISS/hnswlib/Polars/PyArrow/DuckDB comparison.**
  Those packages are not installed offline. Model rows are vs ONNX Runtime 1.30.0 CPU on a
  hand-encoded ONNX graph built from NYXO's own exported weights; data rows are vs
  pandas 3.0.5 only; quantized model rows, training, agent, ANN, SSE, retriever and GPU
  rows are NYXO-only self-checks/measurements. The filter, sort and join data rows are
  honest losses/close.
- **Gradcheck rows are correctness/timing rows, not cross-framework ratios.** PyTorch
  `autograd.gradcheck` is unavailable; the MLP row checks all 192 elements, the CausalLM
  row only 8 deterministically sampled elements of 1296 (disclosed in protocol and shape).
- **Mixed-precision training is not implemented or benchmarked.** `Trainer` rejects
  non-F32 models explicitly; no AMP/fp16/bf16 row exists.
- **Tiny random model.** All model rows use a 295,552-parameter seed-7 CausalLM for
  numerical verification and timing only; these numbers say nothing about language
  quality or large-model behaviour.
- **Noisy shared host, interleaved single window.** Three interleaved fresh-process runs
  per harness in one window; per-row CIs and significance tests are reported, but
  absolute times are not window-independent.
- **Measurement scope.** In-process library timing (plus host e2e for GPU), no process
  RSS/peak-memory comparison (working-set bytes are recorded), no cold CLI latency,
  no long contexts (>64 tokens), no GPU reference framework.
- **CUDA is not compiled.** The driver reports a GT 730, but `cuda_available` is false and
  CUDA requests fail explicitly; OpenCL is the only GPU backend executed. CPU rows never
  include GPU numbers.
- **Deterministic fingerprints do not replace full tensors.** Matched rows are verified
  with `(numel, first, sum64, abs_sum64)` fingerprints (plus semantic fields such as token
  ids, top-1 ids, byte lengths, table schema/hash/head-tail ids) within pre-registered
  tolerances; they are not per-element tensor comparisons.
