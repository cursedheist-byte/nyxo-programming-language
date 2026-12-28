# NYXO AI Benchmark Results (Mission 2)

Measured on 2026-12-28 for the P6 AI-engine-hardening milestone (benchmark protocol 2.3,
manifest 2.3) on the reference host. The frozen 0.1.0 language baseline (`release/nyxo.exe`,
`benchmarks/NYXO_PERFORMANCE_REPORT.md`) is untouched and not part of these
numbers.

Three independent runs per harness were recorded in the same window, **all
three NYXO runs followed by all three Python runs** (not interleaved; runs 1-3
for each harness are fresh processes). Every measured iteration was timed
individually; the raw per-rep timings of all runs are pooled (n = 3 x reps per
row: 90 for 30-rep rows; 1,200 for the 400-rep ANN search rows; 360 for the
120-rep rows; 30 for the 10-rep rows; 45 for the 15-rep rows; 15 and 6 for the
5-rep / single-sample-per-run GPU rows). Raw runs are in
`results/raw/run{1..3}_{nyxo,python}.json`,
pooled data in `results/nyxo_ai_bench.json` and `results/python_numpy_bench.json`,
verification/comparison output in `results/comparison.md` and
`results/comparison.json`, and the full protocol + measured manifest in
`AI_BENCHMARK_MANIFEST.json` (manifest 2.3, 66 benchmark IDs: 54 CPU rows =
29 matched against a reference + 25 NYXO-only, plus 12 real GPU rows; 37 rows
in total are NYXO-only and never counted as wins or losses).

## Environment

| Item | Value |
|---|---|
| Host OS / arch | Windows 10 (10.0.19045), x86_64, 8 logical CPUs |
| CPU features detected by `nyx_tensor::cpu::detect_cpu` | SSE2, SSE4.1, SSE4.2, AVX; **no AVX2, no FMA** (runtime backend `avx1-runtime`) |
| NYXO build | `cargo build --release --offline -p nyx_ai_bench` (thin LTO, 1 codegen unit), rustc 1.101.0 (4fe83d837 2026-12-22), cargo 1.101.0 |
| NYXO thread settings | `NYXO_NUM_THREADS` unset; `nyx_tensor::cpu::configured_threads()` = 8 |
| Python baseline | Python 3.14.7, NumPy 2.5.2, scipy-openblas 0.3.34.0.0 (`DYNAMIC_ARCH Haswell MAX_THREADS=24`) |
| Python thread settings | `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8` |
| ONNX Runtime reference | `onnxruntime` 1.30.0, provider `CPUExecutionProvider` (available: AzureExecutionProvider, CPUExecutionProvider), session threads = ORT defaults (`intra_op_num_threads=0`, `inter_op_num_threads=0`) |
| ONNX model reference | ONNX IR 7, opset 17 graph hand-encoded by `benchmarks/ai/onnx_graph.py` from `results/model_export/` (`config.json` + `model.safetensors`), 1,468,511 bytes, SHA-256 `a6e3fcf807cd0efa36df582b4c17b98b1ae9d572374549003aea308185256fed`; exported checkpoint `model.safetensors` 1,183,832 bytes, 17 tensors, SHA-256 `F273BF72F544C3AB051A54C60FBD7CD3FDC964B809123C528315E90E05CA6696` |
| CUDA | `cuda_available=false`: CUDA driver 9.1 is loaded and reports 1 device (GeForce GT 730, 4096 MiB, compute capability 2.1), but no CUDA kernels are compiled into this build; CUDA requests fail explicitly |
| GPU used (OpenCL) | `GeForce GT 730` on platform `NVIDIA CUDA`, vendor `NVIDIA Corporation`, driver `391.35`, device version `OpenCL 1.1 CUDA`, `OpenCL C 1.1`, 2 compute units, 1400 MHz max clock, max work-group 1024, 48 KiB local memory, 4096 MiB global memory, 64-bit addresses |
| OpenCL runtime | dynamically loaded OpenCL runtime (zero Rust dependencies); 18 kernels compiled at context open via `clBuildProgram` (`program_build_ms` recorded) |
| Excluded OpenCL CPU device | `Intel(R) Core(TM) i7-3770 CPU @ 3.40GHz [platform Intel(R) OpenCL]` — filtered out by `CL_DEVICE_TYPE_GPU` and never used |

The GPU backend is real and executed on the device above. Before any GPU row
is emitted, `GpuContext::verify_execution()` runs a device probe kernel and
checks its result on the host; every timed GPU row's output was then downloaded
and compared against the native CPU kernel (`result_verified=true` in the
manifest). CUDA has no compiled backend (driver probed, explicit error if
requested). CPU rows never include GPU numbers and are never labelled GPU.

Host-load note: this is the same shared desktop host, which is noisy and
bimodal (background desktop processes; occasional multi-millisecond pauses
visible in individual reps). In this window NYXO run medians remained close
(e.g. matmul 2.244 / 2.571 / 2.272 ms; engine forward 1.634 / 1.603 / 1.628 ms), while Python runs varied more on
some rows (engine forward 0.692 / 1.036 / 0.805 ms; model forward 1.026 / 0.675 / 0.831 ms).
Because the harnesses were run sequentially rather than interleaved, absolute
times from this window are not directly comparable with earlier windows (the
P5 protocol-2.2 window reported 58 rows, matmul 2.097 vs 2.352 ms and matched
geomean S values of 0.598 / 0.297 / 0.075 for domains A / C / D; this
protocol-2.3 window re-measured all rows and is authoritative for this
milestone). CIs and Mann-Whitney U / Welch p-values are given per row so the
reader can judge differences.

## Metric definitions (unambiguous)

- `T_NYXO`, `T_ref`: pooled median per-iteration wall time in milliseconds.
- `R_t = T_NYXO / T_ref`: time ratio. `R_t < 1` means NYXO is faster, `R_t > 1` slower.
- `S = T_ref / T_NYXO = 1 / R_t`: speedup of NYXO over the reference. `S > 1` NYXO faster.
- `R_throughput = P_NYXO / P_ref`: throughput ratio. `> 1` NYXO has higher throughput; it equals `1 / R_t` because both sides use reciprocal-time rates in the same unit.
- GPU rows: `Device ms` is the OpenCL event profiling duration
  (`CL_PROFILING_COMMAND_START..END`) of the kernel or transfer; `Host e2e ms`
  is the host wall time from enqueue to completion of the same command. Rows
  with a `cpu_counterpart` also report `S_cpu/gpu_kernel = T_CPU / T_GPU_kernel`
  and `S_cpu/gpu_e2e = T_CPU / T_GPU_e2e` as an informational NYXO-internal
  comparison (never an external win/loss).

## Verification

- Both harnesses use identical deterministic inputs, float32 inputs/outputs
  for matched rows (float64 is used only for the finite-difference gradcheck
  rows), shapes, warmup and iteration counts. Outputs are summarized as
  `(numel, first, sum, abs_sum)` (sums in float64) and compared using the
  pre-registered tolerance from `benchmark_protocol.json`:
  - default f32 fingerprint tolerance `2e-4 * max(1, |a|, |b|) + 1e-5`;
  - model logits fingerprints vs ONNX Runtime: same `2e-4` relative + `1e-5`
    absolute floor (NYXO's GELU uses the Abramowitz-Stegun 7.1.26 erf
    approximation; ORT uses exact erf);
  - greedy generation rows: exact equality of the 24 `generated_token_ids` and
    of `finish_reason` (`length`);
  - NYXO-only rows: protocol-declared `self_check` (metric bound plus
    `self_verified == true`), validated by `compare_results.py`.
- **All 29 matched rows PASS** (12 domain A, 13 domain C, 4 domain D);
  `compare_results.py` exits 0 only if every verification passes, every
  self-check passes and the manifest covers all 66 protocol rows.
  All 14 protocol-declared self-checks PASS: 4 P5 training rows, 2 quantized
  model rows and 8 P6 rows (5 ANN, 1 SSE decode, 2 agent tool batches).
  Fingerprints are deterministic across all three runs (worst absolute drift
  0.0; `nyxo_fingerprint_drift` and `python_fingerprint_drift` in `comparison.json`).
- Domain A verification: tensor fingerprints all PASS (largest `|d_sum|`
  2.48e-03 on `tensor.transformer_block.2x128x256_f32`, largest `|d_abs_sum|` 4.13e-02 on `tensor.transformer_block.2x128x256_f32`). Quantized matmul
  fingerprints match the NumPy mirror (largest `|d_sum|` 3.54e-02 on `quant.matmul.int8_affine_per_tensor.256x512x256`, largest
  `|d_abs_sum|` 5.05e-02 on `quant.matmul.int8_per_channel.256x512x256`; within protocol tolerance). Fused causal GQA
  attention matches the materialised reference (`|d_sum|` 1.63e-06, `|d_abs_sum|`
  8.82e-05).
- Domain C verification: all 13 `model.*` / `model.engine.*` rows match ONNX
  Runtime logits (largest `|d_sum|` 9.74e-05 on `model.prefill.t64_f32`, largest `|d_abs_sum|`
  1.33e-04 on `model.prefill.t64_f32`, inside the `2e-4` relative + `1e-5` floor; the greedy row
  matches exactly: 24 tokens, `finish_reason=length`; all 10 module rows and
  3 engine rows PASS).
- Quantized model self-checks (NYXO-only, 2/2 PASS, never counted as
  wins/losses): see the table in the Domain C section.
- Domain D verification: tokenizer round trip and 240,000-byte length on both
  sides; JSON serialized length 71,967 bytes and round-trip equality on both
  sides; vector top-1 ids match (`doc-00001` unfiltered, `doc-00011` filtered)
  with scores within `1e-5`.
- Domain B self-checks (NYXO-only, 4/4 PASS):
  - `gradcheck.mlp.b4x8_8_12_4_f64`: gradcheck_max_abs_error = 3.395e-09 <= 1e-05, `self_verified=true` -> PASS.
  - `gradcheck.causal_lm.b1x5_f64_sampled`: gradcheck_max_abs_error = 3.108e-10 <= 1e-05, `self_verified=true` -> PASS.
  - `trainer.grad_accum.b7x8_accum3_f32`: max_abs_weight_diff_vs_reference = 2.980e-08 <= 0.0002, `self_verified=true` -> PASS.
  - `trainer.checkpoint_roundtrip.b1x8_f32`: checkpoint_weights_max_abs_diff = 0.0 <= 0.0, `self_verified=true` -> PASS.
  - `causal_lm.lora_train_step.b1x32_f32` is verified by the protocol inequality
    `loss_last_measured < loss_first_measured` (6.039048 -> 4.313286, PASS).
- P6 self-checks (NYXO-only, 8/8 PASS):
  - `agent.ann.cosine_2048x128_top10`: ann_recall_at_10_error = 0.0 <= 0.05, `self_verified=true` -> PASS.
  - `agent.ann.cosine_2048x128_top10_filtered`: ann_filtered_recall_at_10_error = 0.0 <= 0.05, `self_verified=true` -> PASS.
  - `agent.ann.cosine_2048x128_batch32_top10`: ann_recall_at_10_error = 0.0 <= 0.05, `self_verified=true` -> PASS.
  - `agent.ann.persistence_save_load_128x128`: ann_persistence_mismatches = 0 <= 0.0, `self_verified=true` -> PASS.
  - `agent.ann.incremental_update_2048x128`: ann_update_errors = 0 <= 0.0, `self_verified=true` -> PASS.
  - `agent.sse.decode_openai_stream_128deltas`: sse_decode_mismatches = 0 <= 0.0, `self_verified=true` -> PASS.
  - `agent.tool_batch.mock8_sleep2ms_sequential`: tool_batch_mismatches = 0 <= 0.0, `self_verified=true` -> PASS.
  - `agent.tool_batch.mock8_sleep2ms_workers4`: tool_batch_mismatches = 0 <= 0.0, `self_verified=true` -> PASS.
- Throughput consistency (`R_throughput == 1/R_t` within 1e-3) is checked as a
  PASS condition for every matched row.
- GPU rows (12/12 output-verified + device self-test): see the Real GPU section.
- No row failed, no protocol row is missing from the manifest, and no
  reference is missing for a matched row (`manifest_missing_measured_rows=[]`,
  `manifest_missing_reference_rows=[]`, `self_check_failures=[]`).

## Per-domain summary (no combined score)

| Domain | Matched rows | NYXO wins | NYXO losses | Geomean S (matched) | Geomean R_t | NYXO-only rows (no ratio) |
|---|---:|---:|---:|---:|---:|---:|
| `A_numerical_computing` | 12 | 6 | 6 | 0.627 | 1.594 | 0 |
| `B_machine_learning_training` | 0 | 0 | 0 | n/a | n/a | 9 |
| `C_model_inference` | 13 | 2 | 11 | 0.294 | 3.406 | 3 |
| `D_ai_data_infrastructure` | 4 | 0 | 4 | 0.072 | 13.974 | 7 |
| `E_agents_orchestration` | 0 | 0 | 0 | n/a | n/a | 6 |

Wins/losses count only matched rows with a reference implementation on this
host; NYXO-only rows are never counted as wins. Geomeans are computed only
inside a domain, never across domains. Total: **8 wins / 21 losses** out of 29
matched rows. Domain A breakdown:

- Tensor kernel rows: 5/8 wins, geomean S = 1.082, geomean R_t = 0.924
  (wins: bmm, softmax, LayerNorm, embedding, attention core; losses: matmul,
  MLP, transformer block).
- Quantized matmul rows: 0/3 wins, geomean S = 0.080, geomean R_t = 12.451
  (losses S = 0.117 / 0.082 / 0.054; not equal work, see notes).
- Fused attention row: 1/1 win, S = 3.801 vs a materialised NumPy reference
  (explicitly not FlashAttention).
- Domain C: module `CausalLM` rows 0/10 (S = 0.143..0.273); plain-tensor
  engine rows 2/3 (forward.b1x32_f32 S = 0.512 loss; decode_step.ctx32_f32 S = 1.094 win; generate.greedy_24tok_f32 S = 1.020 win); 3 NYXO-only rows in domain C self-checked (2
  quantized model rows and 1 SSE stream-decoder row).
- Domain D: 0/4 wins (tokenizer S = 0.008, JSON S = 0.056, vector search
  S = 0.155, filtered vector search S = 0.379).

## Domain A — matched NYXO CPU vs NumPy/OpenBLAS

Release `nyx_ai_bench` vs Python 3.14.7 / NumPy 2.5.2 linked against
scipy-openblas 0.3.34.0.0 with `OPENBLAS_NUM_THREADS=8`; NYXO persistent pool
8 threads, AVX1 kernels. `R_t = T_NYXO / T_ref`; `S = T_ref / T_NYXO`.

| Benchmark | NYXO ms (95% CI) | Ref ms (95% CI) | R_t | S | Verdict |
|---|---:|---:|---:|---:|---|
| `tensor.matmul.512x512_f32` | 2.340 [2.262, 2.428] | 2.054 [2.031, 2.085] | 1.139 | 0.878 | loss |
| `tensor.bmm.8x128x128_f32` | 0.4636 [0.4552, 0.4773] | 0.7314 [0.7267, 0.7391] | 0.634 | 1.578 | **win** |
| `tensor.softmax.256x1024_f32` | 2.064 [2.053, 2.090] | 3.036 [2.942, 3.154] | 0.680 | 1.471 | **win** |
| `tensor.layernorm.256x512_f32` | 0.3325 [0.3287, 0.3488] | 0.5090 [0.5059, 0.5110] | 0.653 | 1.531 | **win** |
| `tensor.embedding.8192x256_idx128x64_f32` | 2.150 [2.125, 2.180] | 2.271 [2.253, 2.305] | 0.947 | 1.056 | **win** |
| `tensor.attention.4x4x128x64_f32` | 5.380 [5.287, 5.475] | 5.778 [5.689, 5.872] | 0.931 | 1.074 | **win** |
| `tensor.mlp.128x512_2048_relu_f32` | 8.126 [7.902, 8.517] | 5.519 [5.426, 5.755] | 1.472 | 0.679 | loss |
| `tensor.transformer_block.2x128x256_f32` | 11.649 [11.446, 12.072] | 9.123 [9.032, 9.311] | 1.277 | 0.783 | loss |
| `quant.matmul.int8_per_channel.256x512x256` | 5.321 [5.294, 5.373] | 0.6210 [0.6147, 0.6276] | 8.569 | 0.117 | loss |
| `quant.matmul.int8_affine_per_tensor.256x512x256` | 7.623 [7.576, 7.683] | 0.6217 [0.6177, 0.6263] | 12.263 | 0.082 | loss |
| `quant.matmul.int4_group32.256x512x256` | 11.328 [11.289, 11.378] | 0.6167 [0.6127, 0.6221] | 18.371 | 0.054 | loss |
| `attention.fused.causal_gqa.4x4x128x64_f32` | 3.440 [3.377, 3.488] | 13.075 [12.950, 13.216] | 0.263 | 3.801 | **win** |

Mann-Whitney U p for every row above is `< 0.0001` in this window (all rows
significant, no row flagged close); see `comparison.md` for exact p-values,
Welch t and CIs.

Workload details for the P4 rows:

- **Quantized matmul (3 rows, 256x512 @ 512x256 + bias, f32 activations,
  weight-only):** NYXO runs the fused `nyx_nn::quant::quantized_matmul` kernel
  that dequantizes packed weights inside every timed call (INT8 per-channel
  symmetric: 132,096 weight bytes = 3.97x vs 524,288 f32 bytes; INT8
  per-tensor affine: 131,080 bytes = 4.00x; INT4 group-32 symmetric: 81,920
  bytes = 6.40x). The NumPy reference mirrors the exact quantization rules
  once before timing and then runs OpenBLAS SGEMM on the pre-dequantized f32
  weight. This is **not equal work**: the Python side does 8x-20x better
  because it is a tuned SGEMM on already-dequantized weights while NYXO's
  scalar fused kernel has no integer GEMM or SIMD packing. The losses are
  reported as measured (geomean S = 0.080, R_t = 12.451); the fingerprint check
  verifies the quantization+matmul result numerically (not the speed).
- **Fused causal GQA attention (1 row):** B=4, Hq=4, Hkv=2, S=128, D=64, causal,
  `start_pos=0`. NYXO runs the real single-pass CPU online-softmax GQA kernel
  (`nyx_nn::attention::fused_attention`, row-parallel over the persistent
  pool, f32 only); it is **explicitly NOT FlashAttention** (no GPU, no tiling
  into SRAM, no vectorised exp, no backward). The reference materialises the
  `S x S` score matrix, applies the causal mask, softmaxes and runs batched
  OpenBLAS GEMMs. The 3.801x gap includes the reference's score-matrix
  materialisation and is not a claim against FlashAttention.

## Domain C — matched NYXO CPU vs ONNX Runtime 1.30.0 (model inference)

Both harnesses execute the same deterministic tiny `CausalLM` (295,552
parameters, seed 7: 2 layers, hidden 128, FF 256, 4 query heads, 2 KV heads,
head dim 32, vocab 512, max seq 64, RMSNorm, RoPE, GELU, tied embeddings, f32)
with identical token ids and greedy loop. NYXO runs `nyx_nn::CausalLM` under
`no_grad` (the existing module rows) or the plain-tensor `CausalLMEngine`
(`model.engine.*`, no autograd tape, fused attention). The reference is ONNX
Runtime 1.30.0 `CPUExecutionProvider` on the ONNX IR 7 / opset 17 graph
hand-encoded from the exported Safetensors checkpoint by
`benchmarks/ai/onnx_graph.py` (PyTorch/transformers and the `onnx` Python
package are not installed). ORT session threads are its defaults (0/0 =
all physical cores).

| Benchmark | NYXO ms (95% CI) | ORT ms (95% CI) | R_t | S | Verdict |
|---|---:|---:|---:|---:|---|
| `model.forward.b1x32_f32` | 4.771 [4.633, 4.824] | 0.8002 [0.6998, 0.8383] | 5.963 | 0.168 | loss |
| `model.forward.b4x32_f32` | 13.124 [13.033, 13.245] | 1.883 [1.655, 2.052] | 6.970 | 0.143 | loss |
| `model.kv_cache_decode.24steps_f32` | 35.423 [35.201, 35.551] | 9.655 [9.419, 9.930] | 3.669 | 0.273 | loss |
| `model.generate.greedy_24tok_f32` | 40.786 [40.566, 41.005] | 9.922 [9.790, 10.475] | 4.111 | 0.243 | loss |
| `model.prefill.t8_f32` | 2.337 [2.315, 2.407] | 0.6310 [0.4664, 0.6359] | 3.703 | 0.270 | loss |
| `model.prefill.t32_f32` | 4.559 [4.471, 4.653] | 1.022 [0.8371, 1.029] | 4.461 | 0.224 | loss |
| `model.prefill.t64_f32` | 7.720 [7.645, 7.796] | 1.507 [1.288, 1.552] | 5.124 | 0.195 | loss |
| `model.decode_step.ctx8_f32` | 1.425 [1.411, 1.443] | 0.3634 [0.3603, 0.3696] | 3.921 | 0.255 | loss |
| `model.decode_step.ctx32_f32` | 1.787 [1.770, 1.814] | 0.3995 [0.3835, 0.4434] | 4.474 | 0.224 | loss |
| `model.decode_step.ctx60_f32` | 2.006 [1.982, 2.038] | 0.3937 [0.3905, 0.4030] | 5.095 | 0.196 | loss |
| `model.engine.forward.b1x32_f32` | 1.626 [1.617, 1.651] | 0.8331 [0.7847, 1.020] | 1.952 | 0.512 | loss |
| `model.engine.decode_step.ctx32_f32` | 0.3515 [0.3504, 0.3528] | 0.3846 [0.3787, 0.4270] | 0.914 | 1.094 | **win** |
| `model.engine.generate.greedy_24tok_f32` | 9.702 [9.671, 9.754] | 9.895 [9.721, 10.292] | 0.981 | 1.020 | **win** |

(See `comparison.md` for exact Mann-Whitney U / Welch p-values per row.)

Reading these honestly:

- The module-level `CausalLM` loses every row to ONNX Runtime
  (S = 0.143..0.273, 3.7x-7.0x slower). This is not hidden.
- The plain-tensor engine removes most of that overhead — forward 1.626 vs
  4.771 ms for the module — but still loses `engine.forward` to ORT
  (S = 0.512, 1.95x slower). It wins on single decode step at cached context
  32 (0.3515 vs 0.3846 ms, S = 1.094) and on end-to-end greedy generation of
  24 tokens (9.702 vs 9.895 ms, S = 1.020; 4.20x faster than NYXO's own module
  path). Both engine wins are verified by exact token equality against ORT.
- The ONNX graph runs with exact erf GELU and NYXO uses the A&S 7.1.26 erf
  approximation; all logit fingerprints pass at the 2e-4 relative + 1e-5
  absolute protocol tolerance, and the 24 generated token ids and
  `finish_reason=length` are identical.

### NYXO-only quantized model rows (self-checked, never wins/losses)

| Benchmark | NYXO ms (95% CI) | Engine | Weight bytes (ratio vs f32 linear) | Max abs logit diff vs f32 engine | Bound | Self-check |
|---|---:|---|---:|---:|---:|---|
| `model.quant.int8_per_channel.forward.b1x32` | 2.513 [2.505, 2.552] | INT8 per-channel symmetric | 762,368 (1.895x) | 0.00964 | 0.05 | PASS |
| `model.quant.int4_group32.forward.b1x32` | 3.847 [3.826, 3.904] | INT4 group-32 symmetric | 670,208 (2.155x) | 0.14421 | 0.5 | PASS |

f32 linear weight bytes = 1,444,352 (229,376 of 295,552 parameters are in the
7 quantized linear layers; embeddings, tied LM head and norms remain f32, so
the whole-model ratio is smaller than the linear-only ratio). Throughput:
12,734 tokens/s (INT8, 2.513 ms) and 8,318 tokens/s (INT4, 3.847 ms) at B=1, S=32. The f32
engine runs this workload in ~1.626 ms; quantization here is slower on this CPU
because the scalar packed dequantize-and-FMA kernel is not vectorised, and it
is not compared against an external quantized runtime because none is
installed. The measured value is accuracy/memory compression and a verified
numerical self-check, not a speed claim.

### NYXO-only SSE decode row (self-checked, never a win/loss)

| Benchmark | NYXO ms (95% CI) | Rate | Stream | Decode check | Self-check |
|---|---:|---:|---|---|---|
| `agent.sse.decode_openai_stream_128deltas` | 0.8164 [0.8129, 0.8284] | 156,795 delta events/s (26.8 MB/s) | 21,946 bytes, 128 deltas, 130 events, fed in 97-byte chunks | 786 output bytes exact, finish=`stop`, model=`gpt-bench` | mismatches 0 <= 0 -> PASS |

This row times `nyx_agents::sse::OpenAiStreamDecoder`/`SseParser` in memory: no
network, TLS or provider is involved, and no external streaming decoder baseline
is installed on this host. It is NYXO-only and never counted as a win or loss.

## Domain D — matched NYXO vs Python reference

| Benchmark | NYXO ms (95% CI) | Python ms (95% CI) | R_t | S | Verdict |
|---|---:|---:|---:|---:|---|
| `tokenizer.byte_level_encode_decode_240k` | 359.952 [357.699, 361.075] | 2.883 [2.871, 2.913] | 124.860 | 0.008 | loss |
| `agent.json.stringify_parse_512records` | 47.928 [47.878, 47.988] | 2.668 [2.644, 2.691] | 17.962 | 0.056 | loss |
| `agent.vector_index.cosine_2048x128_top10` | 1.284 [1.278, 1.288] | 0.1992 [0.1988, 0.1997] | 6.446 | 0.155 | loss |
| `agent.vector_index.cosine_2048x128_top10_filtered` | 0.2132 [0.2130, 0.2135] | 0.0808 [0.0807, 0.0811] | 2.638 | 0.379 | loss |

All four lose (geomean S = 0.072, R_t = 13.974), as measured. Disclosures:
Python tokenization is a pure-Python UTF-8 byte-list round trip (no tokenizer
library installed); Python JSON uses CPython's C-accelerated stdlib `json`;
Python vector search uses NumPy float64 dot/norm over prebuilt arrays with no
metadata handling while NYXO clones JSON metadata per hit. `nyx_json` and
the tokenizer are pure-Rust dependency-free implementations, and `nyx_agents`
is an in-crate, zero-dependency implementation of the same protocol.

### NYXO-only ANN rows (HNSW over `nyx_agents::ann`, self-checked, never wins/losses)

FAISS and hnswlib are not installed on this host, so the five P6 approximate
nearest-neighbour rows are NYXO-only. Each search row builds the same
deterministic HNSW graph with `M=16`, `ef_construction=200`, `ef_search=64`
over 2,048 clustered 128-d float32 vectors (32 clusters, 64 noisy points each,
generated from `det_f32`) and verifies recall@10 over 32 held-out queries
against NYXO's own exact `VectorIndex` (a protocol-declared self-check, not an
external comparison).

| Benchmark | NYXO ms (95% CI) | Rate | Verification / key metrics | Self-check |
|---|---:|---:|---|---|
| `agent.ann.cosine_2048x128_top10` | 0.0788 [0.0786, 0.0801] | 12,690.36 queries/s | recall@10 1.000 (error 0.000 <= 0.05) on 32 queries, top-1 `doc-00515` score 0.998667, build 454.8 ms (untimed) | ann_recall_at_10_error = 0.0 <= 0.05 -> PASS |
| `agent.ann.cosine_2048x128_top10_filtered` | 0.0842 [0.0841, 0.0843] | 11,876.48 queries/s | filtered recall@10 1.000 (error 0.000 <= 0.05) on 32 queries, filter `group=3` (256 of 2,048 match), top-1 `doc-00515` | ann_filtered_recall_at_10_error = 0.0 <= 0.05 -> PASS |
| `agent.ann.cosine_2048x128_batch32_top10` | 2.721 [2.710, 2.737] | 11,760.6 queries/s | 32 queries per iteration, 85.1 us/query, recall@10 1.000 (error 0.000 <= 0.05) | ann_recall_at_10_error = 0.0 <= 0.05 -> PASS |
| `agent.ann.persistence_save_load_128x128` | 48.392 [48.182, 48.614] | 20.66 roundtrips/s | 128-vector index, `nyxo.ann_index.v1`, 262,587 bytes, reloaded `to_json()` identical (mismatches 0) | ann_persistence_mismatches = 0 <= 0.0 -> PASS |
| `agent.ann.incremental_update_2048x128` | 13.469 [12.764, 15.834] | 3,563.83 mutations/s | 48 mutations/iter (16 removes + 16 inserts + 16 upserts); live 2064, nodes 3088, tombstones 1024, errors 0 | ann_update_errors = 0 <= 0.0 -> PASS |

Reading these honestly:

- Recall@10 is 1.000 for both unfiltered and filtered search on this clustered
  synthetic dataset, so the ANN graph returns the exact top-10 for all 32
  held-out queries. It is an approximate algorithm; this is not a claim that it
  matches exact search on arbitrary distributions.
- Single-query HNSW search is 0.0788 ms vs 1.284 ms for the exact `VectorIndex` in this
  window on the same 2,048 x 128 dataset (same NYXO engine, informational only:
  the exact row is the only one matched against Python/NumPy). The graph build
  is untimed (454.8 ms median in the pool).
- The filtered HNSW row (0.0842 ms) is nearly the same cost as unfiltered (0.0788 ms):
  with only 256 matching vectors the candidate frontier is denser, but filters
  are evaluated on collected nodes while non-matching nodes still route.
- `search_batch` is sequential inside one call (2.721 ms for 32 queries = 85.1 us/query);
  it is not a parallel batch and has no SIMD distance kernel.
- The persistence row uses a 128-vector index (not 2,048): a 2,048-vector JSON
  save+load costs about 10 s per roundtrip because `nyx_json` serialization and
  parsing dominate, so the smaller size is disclosed in the protocol. The
  262,587-byte file contains vectors, metadata, adjacency lists and RNG state;
  load runs strict graph validation.
- The incremental row times 48 mutations per rep (13.469 ms, 3,564 mutations/s) and
  verifies exact live/node/tombstone accounting after timing. Deleted nodes
  remain in the graph as routing tombstones; there is no compaction/rebuild row.

## Domains B and E — NYXO-only rows (no reference on this host)

| Benchmark | Domain | NYXO ms (95% CI) | Key metrics |
|---|---|---:|---|
| `mlp.train_step.b128_512_512_10_adamw_f32` | B | 17.605 [17.418, 17.762] | 56.80 steps/s, 267,786 params, loss 1.975 -> 1.607 |
| `mlp.forward_backward.b128_512_512_10_f32` | B | 8.427 [8.281, 8.539] | 118.67 steps/s |
| `mlp.optimizer_step.adamw_512x512_f32` | B | 9.054 [9.003, 9.104] | 110.45 steps/s |
| `causal_lm.train_step.b1x32_f32` | B | 25.477 [24.703, 25.742] | 39.25 steps/s, 295,552 params, loss 5.535 -> 1.028 |
| `gradcheck.mlp.b4x8_8_12_4_f64` | B | 10.869 [10.822, 11.004] | 92.01 passes/s, checked 192/192, failed 0, max_abs_error 3.395e-09, max_rel_error 1.376e-05, self_verified=true |
| `gradcheck.causal_lm.b1x5_f64_sampled` | B | 5.151 [5.117, 5.210] | 194.15 passes/s, checked 8/1296, failed 0, max_abs_error 3.108e-10, max_rel_error 5.440e-07, self_verified=true |
| `causal_lm.lora_train_step.b1x32_f32` | B | 18.839 [18.701, 19.043] | 53.08 steps/s, 322,176 params, LoRA 26,624 params / 12 modules (rank 8), loss 6.039 -> 4.313 (decreased=true) |
| `trainer.grad_accum.b7x8_accum3_f32` | B | 5.983 [5.905, 6.093] | 167.14 epochs/s, params 2224, optimizer_steps 2, loss diff 0.00e+00, grad-norm diff 2.75e-08, weight diff 2.98e-08, self_verified=true |
| `trainer.checkpoint_roundtrip.b1x8_f32` | B | 19.237 [19.124, 19.272] | 51.98 roundtrips/s, checkpoint_bytes 3,552,383, optimizer_steps 3, weights diff 0.0, optimizer diff 0.0, dropout_state_restored=true (4 sites), self_verified=true |
| `agent.tool_dispatch.add_sequential` | E | 0.0020 [0.0020, 0.0021] | 500,000 calls/s |
| `agent.tool_dispatch.add_concurrent_8threads` | E | 6.524 [6.493, 6.635] | 1,226,166 calls/s (8 threads x 1,000 calls/iter) |
| `agent.streaming.mock_text_315bytes` | E | 0.0153 [0.0152, 0.0153] | 65,359 runs/s (27 events/run) |
| `agent.workflow.parallel8_plus1` | E | 0.7495 [0.7464, 0.7547] | 1,334 workflows/s (9 tool steps) |
| `agent.tool_batch.mock8_sleep2ms_sequential` | E | 20.094 [19.577, 20.656] | 398 calls/s, 8 calls x 2 ms sleep, max_parallel_tools=1, mismatches 0, self_verified=true |
| `agent.tool_batch.mock8_sleep2ms_workers4` | E | 7.064 [6.772, 7.218] | 1,132 calls/s, 8 calls x 2 ms sleep, max_parallel_tools=4, mismatches 0, self_verified=true |

No PyTorch/transformers/JAX/PEFT training baseline exists on this host, so
Domain B rows are single-host NYXO measurements without win/loss ratios.
Domain E has no external agent framework baseline. The remaining CPU NYXO-only
rows outside domains B and E are tabled in their domain sections: 3 in Domain C
(the 2 quantized model rows and the SSE decode row) and 7 in Domain D (the 5
ANN rows and the 2 `agent.retriever.*` rows):
`agent.retriever.hashing256_search_top5` 0.2788 ms (3,587 queries/s, top doc
`doc-004`) and `agent.retriever.build_context_900chars` 0.2863 ms (3,493 contexts/s,
624 chars of 900 budget returned).

P5 training-row notes (all NYXO-only, never counted as wins/losses):

- `gradcheck.mlp.b4x8_8_12_4_f64` times the public `nyx_autograd::gradcheck`
  pass (central differences, eps=1e-6, atol=1e-5, rtol=1e-4) over a f64
  2-layer MLP with 192/192 elements checked; max abs error 3.395e-09.
- `gradcheck.causal_lm.b1x5_f64_sampled` checks 2 deterministically sampled
  elements on each of 4 f64 CausalLM parameter tensors (8 of 1296 total);
  max abs error 3.108e-10.
- `causal_lm.lora_train_step.b1x32_f32` runs 30 sequential LoRA training
  steps (adapters only, 26,624 of 322,176 parameters); loss falls 6.039 -> 4.313.
- `trainer.grad_accum.b7x8_accum3_f32` runs one `Trainer::train` epoch over
  4 micro-batches with `accum=3` (groups 3+1) and matches the manual
  full-batch-mean reference: weight diff 2.98e-08, loss diff 0.00e+00, grad-norm diff 2.75e-08.
- `trainer.checkpoint_roundtrip.b1x8_f32` times `save_checkpoint` +
  `load_checkpoint` on a dropout=0.1 CausalLM after 3 optimizer steps:
  weights and optimizer max abs diff 0.0, dropout seed/counter state restored
  exactly across 4 dropout sites, checkpoint 3,552,383 bytes.

P6 agent tool-batch rows (Domain E, NYXO-only, never counted as wins/losses):

- `agent.tool_batch.mock8_sleep2ms_sequential` / `_workers4` run the same
  MockProvider-backed `Agent::run` with 8 tool calls that each sleep 2 ms and
  double their integer argument. Sequential (`max_parallel_tools=1`): 20.094 ms
  (398 calls/s); bounded parallel (`max_parallel_tools=4`): 7.064 ms (1,132 calls/s),
  a 2.84x wall-time reduction with all 8 results verified in input order and 0
  mismatches. The 16 ms / 4 ms sleep floors dominate, so this measures batch
  scheduling and input-order fan-in, not CPU throughput; no external agent
  framework is installed for comparison.

## Real GPU results (OpenCL 1.1, domain A, NYXO-only rows)

These rows ran on the real OpenCL GPU device after `GpuContext::verify_execution()`
passed; every kernel/transfer output was downloaded and compared against the
native CPU result (`result_verified=true` in the manifest). No reference GPU
framework (PyTorch/CuPy) is installed, so GPU rows are reported without any
win/loss ratio against an external reference. `Device ms` is the OpenCL event
profiling duration of the kernel/transfer; `Host e2e ms` is host wall time
from enqueue to completion of the same command.

| Benchmark | Device ms (95% CI) | Host e2e ms | Rate | Verified |
|---|---:|---:|---:|---|
| `gpu.startup.open_context_cold` | 53.144 [52.349, 54.627] | same (host wall clock) | 18.8 | device self-test (`program_build_ms` median 3.73) |
| `gpu.startup.open_context_warm` | 33.479 [30.141, 39.643] | same (host wall clock) | 29.9 | device self-test (`program_build_ms` median 1.38) |
| `gpu.transfer.h2d_4MB_f32` | 1.439 [1.431, 1.447] | 1.727 | 694.9 | bit-exact round trip |
| `gpu.transfer.d2h_4MB_f32` | 1.424 [1.414, 1.433] | 1.646 | 702.0 | bit-exact round trip |
| `gpu.elementwise.add_1M_f32` | 1.005 [1.004, 1.014] | 1.109 | 994.7 | max abs diff 0.0 (tol 1e-06) |
| `gpu.elementwise.silu_1M_f32` | 0.7769 [0.7755, 0.7953] | 0.860 | 1,287.2 | max abs diff 0.0 (tol 1e-05) |
| `gpu.gemv.1024x1024_f32` | 0.4140 [0.4131, 0.4157] | 0.483 | 2,415.6 | max abs diff 1.5e-05 (tol 0.005) |
| `gpu.gemm.512x512_f32` | 9.235 [9.228, 9.249] | 9.633 | 108.3 | max abs diff 0.0 (tol 0.005) |
| `gpu.reduction.sum_1M_f32` | 0.4250 [0.4190, 0.4424] | 0.425 | 2,352.7 | max abs diff 0.0 (tol 0.25) |
| `gpu.softmax.256x1024_f32` | 0.2949 [0.2947, 0.2950] | 0.368 | 3,391.4 | max abs diff 0.0 (tol 1e-05) |
| `gpu.layernorm.256x512_f32` | 0.2341 [0.2339, 0.2344] | 0.294 | 4,271.8 | max abs diff 1e-06 (tol 0.001) |
| `gpu.attention.4x4x128x64_f32` | 40.295 [40.248, 40.935] | 41.383 | 24.8 | max abs diff 0.0 (tol 0.002) |

### NYXO GPU vs NYXO CPU on identical workloads (informational, not an external win/loss)

| GPU row | CPU row | GPU kernel ms | GPU e2e ms | NYXO CPU ms | S_cpu/gpu_kernel | S_cpu/gpu_e2e | GPU faster (kernel / e2e) |
|---|---|---:|---:|---:|---:|---:|---|
| `gpu.gemm.512x512_f32` | `tensor.matmul.512x512_f32` | 9.235 | 9.633 | 2.340 | 0.253 | 0.243 | no / no |
| `gpu.softmax.256x1024_f32` | `tensor.softmax.256x1024_f32` | 0.295 | 0.368 | 2.064 | 7.001 | 5.602 | yes / yes |
| `gpu.layernorm.256x512_f32` | `tensor.layernorm.256x512_f32` | 0.234 | 0.294 | 0.333 | 1.420 | 1.130 | yes / yes |
| `gpu.attention.4x4x128x64_f32` | `tensor.attention.4x4x128x64_f32` | 40.295 | 41.383 | 5.380 | 0.134 | 0.130 | no / no |

Interpretation: on this entry-level GT 730 (2 compute units, OpenCL 1.1) the
GPU beats NYXO's own CPU on softmax (7.00x kernel) and LayerNorm (1.42x kernel)
but is much slower on GEMM (0.253x) and on the attention kernel (0.134x) — the
latter is a straightforward per-query kernel and is not FlashAttention. No
external GPU baseline was run, so none of these are external wins.

## Files

- `benchmarks/ai/benchmark_protocol.json` — static 66-row protocol 2.3.
- `benchmarks/ai/AI_BENCHMARK_MANIFEST.json` — generated manifest 2.3 (protocol
  + measured rows + pooled raw timings + statistics + checksums + environment
  + ORT model SHA-256).
- `benchmarks/ai/results/nyxo_ai_bench.json`,
  `benchmarks/ai/results/python_numpy_bench.json` — pooled rows.
- `benchmarks/ai/results/raw/run{1..3}_{nyxo,python}.json` — pooled source runs.
- `benchmarks/ai/results/comparison.md`, `comparison.json` — generated
  comparison tables, per-domain summary, verification details, CIs, p-values,
  GPU-vs-CPU information table.
- `benchmarks/ai/results/model_export/` — `config.json` + `model.safetensors`
  (seed-7 checkpoint exported by `nyx_ai_bench --export-model`).
- `benchmarks/ai/results/onnx_crosscheck/` — NYXO MLP export + inputs/expected
  for `onnx_crosscheck.py` (ONNX Runtime executes the NYXO-written ONNX file).

## Honest limitations

- **Not equal work on quantized matmul and fused attention rows.** The
  quantized-matmul reference pre-dequantizes once and runs OpenBLAS SGEMM
  (8x-20x faster in this window); the fused-attention reference materialises
  the score matrix and runs batched OpenBLAS GEMMs (NYXO's online-softmax
  kernel is 3.80x faster there, but is not FlashAttention). Both are disclosed
  in the protocol and in the notes above.
- **No PyTorch/transformers/HF/llama.cpp/FAISS/hnswlib comparison.** Those
  packages are not installed offline. Model rows are vs ONNX Runtime 1.30.0
  CPU on a hand-encoded ONNX graph built from NYXO's own exported weights (the
  `onnx` Python package is absent; `onnx_graph.py` encodes IR 7/opset 17
  protobuf directly and ORT executes it). Quantized model rows are NYXO-only
  self-checks. Training, agent, ANN, SSE, retriever and GPU rows are NYXO-only.
  No GPU framework baseline exists. ANN search/update rows are single-threaded
  and the persistence row uses a 128-vector index (disclosed); the tool-batch
  rows are sleep-bound scheduling tests, not CPU throughput claims, and the SSE
  row is in-memory decoding with no network.
- **Gradcheck rows are correctness/timing rows, not cross-framework ratios.**
  PyTorch `autograd.gradcheck` is unavailable; the MLP row checks all 192
  elements, the CausalLM row only 8 deterministically sampled elements of 1296
  (disclosed in protocol and shape).
- **Mixed-precision training is not implemented or benchmarked.** `Trainer`
  rejects non-F32 models explicitly; no AMP/fp16/bf16 row exists.
- **Tiny random model.** All model rows use a 295,552-parameter seed-7
  CausalLM for numerical verification and timing only; these numbers say
  nothing about language quality or large-model behaviour.
- **Sequential (not interleaved) runs and a noisy host.** Three NYXO runs
  then three Python runs in one window on a shared desktop with background
  processes. Per-row CIs and significance tests are reported, but absolute
  times are not window-independent.
- **Measurement scope.** Only in-process library timing (plus host e2e for
  GPU), no process RSS/peak memory (weight bytes, KV-cache bytes and parameter
  counts are recorded), no cold CLI latency, numba/GPU external baselines, or
  long contexts (>64 tokens).
- **CUDA is not compiled.** The driver reports a GT 730, but `cuda_available`
  is false and CUDA requests fail explicitly; OpenCL is the only GPU backend
  executed. CPU rows never include GPU numbers.
- **Deterministic fingerprints do not replace full tensors.** Matched rows are
  verified with `(numel, first, sum64, abs_sum64)` fingerprints (plus semantic
  fields such as token ids, top-1 ids, byte lengths, weight bytes) within the
  pre-registered tolerances; they are not per-element tensor comparisons.

