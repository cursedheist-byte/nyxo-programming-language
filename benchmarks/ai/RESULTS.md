# NYXO AI Benchmark Results (Mission 2)

Measured on 2026-12-28 for the P5 training-engine milestone (benchmark protocol 2.2,
manifest 2.2) on the reference host. The frozen 0.1.0 language baseline (`release/nyxo.exe`,
`benchmarks/NYXO_PERFORMANCE_REPORT.md`) is untouched and not part of these
numbers.

Three independent runs per harness were recorded in the same window, **all
three NYXO runs followed by all three Python runs** (not interleaved; runs 1-3
for each harness are fresh processes). Every measured iteration was timed
individually; the raw per-rep timings of all runs are pooled (n = 90 samples
for most matched rows; 30 for the 10-rep P5 rows, 45 for the 15-rep
accumulation row). Raw runs are in `results/raw/run{1..3}_{nyxo,python}.json`,
pooled data in `results/nyxo_ai_bench.json` and `results/python_numpy_bench.json`,
verification/comparison output in `results/comparison.md` and
`results/comparison.json`, and the full protocol + measured manifest in
`AI_BENCHMARK_MANIFEST.json` (manifest 2.2, 58 benchmark IDs: 46 CPU rows =
29 matched against a reference + 17 NYXO-only, plus 12 real GPU rows; 29 rows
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
(e.g. matmul 2.616 / 2.380 / 2.288 ms; engine forward 1.929 / 2.068 / 1.627 ms), while Python runs varied more on
some rows (engine forward 0.703 / 1.046 / 0.820 ms; model forward 0.799 / 0.729 / 0.716 ms).
Because the harnesses were run sequentially rather than interleaved, absolute
times from this window are not directly comparable with earlier windows (the
P4 protocol-2.1 window reported 53 rows, matmul 2.352 vs 2.097 ms and
geomean S values of 0.657 / 0.312 / 0.084; this protocol-2.2 window re-measured
all rows and is authoritative for this milestone). CIs and Mann-Whitney U /
Welch p-values are given per row so the reader can judge differences.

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
  self-check passes and the manifest covers all 58 protocol rows.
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
- Throughput consistency (`R_throughput == 1/R_t` within 1e-3) is checked as a
  PASS condition for every matched row.
- GPU rows (12/12 output-verified + device self-test): see the Real GPU section.
- No row failed, no protocol row is missing from the manifest, and no
  reference is missing for a matched row (`manifest_missing_measured_rows=[]`,
  `manifest_missing_reference_rows=[]`, `self_check_failures=[]`).

## Per-domain summary (no combined score)

| Domain | Matched rows | NYXO wins | NYXO losses | Geomean S (matched) | Geomean R_t | NYXO-only rows (no ratio) |
|---|---:|---:|---:|---:|---:|---:|
| `A_numerical_computing` | 12 | 6 | 6 | 0.598 | 1.672 | 0 |
| `B_machine_learning_training` | 0 | 0 | 0 | n/a | n/a | 9 |
| `C_model_inference` | 13 | 2 | 11 | 0.297 | 3.370 | 2 |
| `D_ai_data_infrastructure` | 4 | 0 | 4 | 0.075 | 13.409 | 2 |
| `E_agents_orchestration` | 0 | 0 | 0 | n/a | n/a | 4 |

Wins/losses count only matched rows with a reference implementation on this
host; NYXO-only rows are never counted as wins. Geomeans are computed only
inside a domain, never across domains. Total: **8 wins / 21 losses** out of 29
matched rows. Domain A breakdown:

- Tensor kernel rows: 5/8 wins, geomean S = 1.040, geomean R_t = 0.962
  (wins: bmm, softmax, LayerNorm, embedding, attention core; losses: matmul,
  MLP, transformer block).
- Quantized matmul rows: 0/3 wins, geomean S = 0.077, geomean R_t = 12.968
  (losses S = 0.112 / 0.078 / 0.053; not equal work, see notes).
- Fused attention row: 1/1 win, S = 3.338 vs a materialised NumPy reference
  (explicitly not FlashAttention).
- Domain C: module `CausalLM` rows 0/10 (S = 0.158..0.283); plain-tensor
  engine rows 2/3 (forward.b1x32_f32 S = 0.461 loss; decode_step.ctx32_f32 S = 1.145 win; generate.greedy_24tok_f32 S = 1.044 win); 2 NYXO-only quantized model rows self-checked.
- Domain D: 0/4 wins (tokenizer S = 0.008, JSON S = 0.061, vector search
  S = 0.162, filtered vector search S = 0.397).

## Domain A — matched NYXO CPU vs NumPy/OpenBLAS

Release `nyx_ai_bench` vs Python 3.14.7 / NumPy 2.5.2 linked against
scipy-openblas 0.3.34.0.0 with `OPENBLAS_NUM_THREADS=8`; NYXO persistent pool
8 threads, AVX1 kernels. `R_t = T_NYXO / T_ref`; `S = T_ref / T_NYXO`.

| Benchmark | NYXO ms (95% CI) | Ref ms (95% CI) | R_t | S | Verdict |
|---|---:|---:|---:|---:|---|
| `tensor.matmul.512x512_f32` | 2.404 [2.319, 2.463] | 2.047 [2.011, 2.106] | 1.175 | 0.851 | loss |
| `tensor.bmm.8x128x128_f32` | 0.4701 [0.4668, 0.4743] | 0.7286 [0.7202, 0.7426] | 0.645 | 1.550 | **win** |
| `tensor.softmax.256x1024_f32` | 2.083 [2.046, 2.136] | 2.961 [2.915, 3.076] | 0.704 | 1.421 | **win** |
| `tensor.layernorm.256x512_f32` | 0.3490 [0.3279, 0.4172] | 0.5129 [0.5074, 0.5163] | 0.680 | 1.470 | **win** |
| `tensor.embedding.8192x256_idx128x64_f32` | 2.279 [2.229, 2.353] | 2.279 [2.266, 2.299] | 1.000 | 1.000 | **win** |
| `tensor.attention.4x4x128x64_f32` | 5.473 [5.421, 5.614] | 5.502 [5.460, 5.616] | 0.995 | 1.005 | **win** |
| `tensor.mlp.128x512_2048_relu_f32` | 8.424 [8.004, 8.618] | 5.543 [5.417, 5.635] | 1.520 | 0.658 | loss |
| `tensor.transformer_block.2x128x256_f32` | 12.188 [12.011, 12.591] | 9.131 [9.023, 9.260] | 1.335 | 0.749 | loss |
| `quant.matmul.int8_per_channel.256x512x256` | 5.504 [5.422, 5.571] | 0.6142 [0.6124, 0.6243] | 8.960 | 0.112 | loss |
| `quant.matmul.int8_affine_per_tensor.256x512x256` | 7.938 [7.867, 8.184] | 0.6187 [0.6143, 0.6264] | 12.831 | 0.078 | loss |
| `quant.matmul.int4_group32.256x512x256` | 11.687 [11.515, 12.008] | 0.6161 [0.6124, 0.6281] | 18.969 | 0.053 | loss |
| `attention.fused.causal_gqa.4x4x128x64_f32` | 3.867 [3.708, 3.974] | 12.908 [12.814, 13.059] | 0.300 | 3.338 | **win** |

Mann-Whitney U p for every row above is `< 0.0001` except where noted as
statistically indistinguishable (`tensor.embedding` and `tensor.attention` in
this window are close comparisons; see `comparison.md` for exact p-values).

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
  reported as measured (geomean S = 0.077, R_t = 12.968); the fingerprint check
  verifies the quantization+matmul result numerically (not the speed).
- **Fused causal GQA attention (1 row):** B=4, Hq=4, Hkv=2, S=128, D=64, causal,
  `start_pos=0`. NYXO runs the real single-pass CPU online-softmax GQA kernel
  (`nyx_nn::attention::fused_attention`, row-parallel over the persistent
  pool, f32 only); it is **explicitly NOT FlashAttention** (no GPU, no tiling
  into SRAM, no vectorised exp, no backward). The reference materialises the
  `S x S` score matrix, applies the causal mask, softmaxes and runs batched
  OpenBLAS GEMMs. The 3.338x gap includes the reference's score-matrix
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
| `model.forward.b1x32_f32` | 4.683 [4.608, 4.783] | 0.7400 [0.7166, 0.7847] | 6.328 | 0.158 | loss |
| `model.forward.b4x32_f32` | 12.958 [12.858, 13.038] | 2.174 [2.131, 2.403] | 5.961 | 0.168 | loss |
| `model.kv_cache_decode.24steps_f32` | 35.253 [35.096, 35.445] | 9.968 [9.530, 10.986] | 3.536 | 0.283 | loss |
| `model.generate.greedy_24tok_f32` | 40.745 [40.502, 40.817] | 11.170 [10.658, 12.952] | 3.648 | 0.274 | loss |
| `model.prefill.t8_f32` | 2.304 [2.288, 2.351] | 0.6401 [0.6387, 0.6439] | 3.600 | 0.278 | loss |
| `model.prefill.t32_f32` | 4.576 [4.493, 4.647] | 1.021 [0.8311, 1.036] | 4.483 | 0.223 | loss |
| `model.prefill.t64_f32` | 7.784 [7.666, 7.859] | 1.302 [1.283, 1.315] | 5.979 | 0.167 | loss |
| `model.decode_step.ctx8_f32` | 1.419 [1.407, 1.430] | 0.3686 [0.3670, 0.3770] | 3.849 | 0.260 | loss |
| `model.decode_step.ctx32_f32` | 1.760 [1.748, 1.790] | 0.3921 [0.3900, 0.4026] | 4.489 | 0.223 | loss |
| `model.decode_step.ctx60_f32` | 1.999 [1.978, 2.013] | 0.4071 [0.4004, 0.4191] | 4.910 | 0.204 | loss |
| `model.engine.forward.b1x32_f32` | 1.779 [1.646, 1.989] | 0.8196 [0.8063, 0.8423] | 2.170 | 0.461 | loss |
| `model.engine.decode_step.ctx32_f32` | 0.3577 [0.3553, 0.3626] | 0.4095 [0.4007, 0.5175] | 0.874 | 1.145 | **win** |
| `model.engine.generate.greedy_24tok_f32` | 9.855 [9.793, 9.954] | 10.291 [10.132, 10.517] | 0.958 | 1.044 | **win** |

(See `comparison.md` for exact Mann-Whitney U / Welch p-values per row.)

Reading these honestly:

- The module-level `CausalLM` loses every row to ONNX Runtime
  (S = 0.158..0.283, 3.5x-6.3x slower). This is not hidden.
- The plain-tensor engine removes most of that overhead — forward 1.779 vs
  4.683 ms for the module — but still loses `engine.forward` to ORT
  (S = 0.461, 2.17x slower). It wins on single decode step at cached context
  32 (0.3577 vs 0.4095 ms, S = 1.145) and on end-to-end greedy generation of
  24 tokens (9.855 vs 10.291 ms, S = 1.044; 4.13x faster than NYXO's own module
  path). Both engine wins are verified by exact token equality against ORT.
- The ONNX graph runs with exact erf GELU and NYXO uses the A&S 7.1.26 erf
  approximation; all logit fingerprints pass at the 2e-4 relative + 1e-5
  absolute protocol tolerance, and the 24 generated token ids and
  `finish_reason=length` are identical.

### NYXO-only quantized model rows (self-checked, never wins/losses)

| Benchmark | NYXO ms (95% CI) | Engine | Weight bytes (ratio vs f32 linear) | Max abs logit diff vs f32 engine | Bound | Self-check |
|---|---:|---|---:|---:|---:|---|
| `model.quant.int8_per_channel.forward.b1x32` | 2.537 [2.513, 2.574] | INT8 per-channel symmetric | 762,368 (1.895x) | 0.00964 | 0.05 | PASS |
| `model.quant.int4_group32.forward.b1x32` | 3.878 [3.839, 4.012] | INT4 group-32 symmetric | 670,208 (2.155x) | 0.14421 | 0.5 | PASS |

f32 linear weight bytes = 1,444,352 (229,376 of 295,552 parameters are in the
7 quantized linear layers; embeddings, tied LM head and norms remain f32, so
the whole-model ratio is smaller than the linear-only ratio). Throughput:
12,616 tokens/s (INT8, 2.537 ms) and 8,251 tokens/s (INT4, 3.878 ms) at B=1, S=32. The f32
engine runs this workload in ~1.779 ms; quantization here is slower on this CPU
because the scalar packed dequantize-and-FMA kernel is not vectorised, and it
is not compared against an external quantized runtime because none is
installed. The measured value is accuracy/memory compression and a verified
numerical self-check, not a speed claim.

## Domain D — matched NYXO vs Python reference

| Benchmark | NYXO ms (95% CI) | Python ms (95% CI) | R_t | S | Verdict |
|---|---:|---:|---:|---:|---|
| `tokenizer.byte_level_encode_decode_240k` | 359.873 [358.311, 361.322] | 2.857 [2.845, 2.877] | 125.962 | 0.008 | loss |
| `agent.json.stringify_parse_512records` | 48.166 [48.106, 48.216] | 2.926 [2.908, 2.945] | 16.464 | 0.061 | loss |
| `agent.vector_index.cosine_2048x128_top10` | 1.250 [1.157, 1.273] | 0.2022 [0.2016, 0.2028] | 6.182 | 0.162 | loss |
| `agent.vector_index.cosine_2048x128_top10_filtered` | 0.2115 [0.2102, 0.2121] | 0.0839 [0.0837, 0.0841] | 2.521 | 0.397 | loss |

All four lose (geomean S = 0.075, R_t = 13.409), as measured. Disclosures:
Python tokenization is a pure-Python UTF-8 byte-list round trip (no tokenizer
library installed); Python JSON uses CPython's C-accelerated stdlib `json`;
Python vector search uses NumPy float64 dot/norm over prebuilt arrays with no
metadata handling while NYXO clones JSON metadata per hit. `nyx_json` and
the tokenizer are pure-Rust dependency-free implementations, and `nyx_agents`
is an in-crate, zero-dependency implementation of the same protocol.

## Domains B and E — NYXO-only rows (no reference on this host)

| Benchmark | Domain | NYXO ms (95% CI) | Key metrics |
|---|---|---:|---|
| `mlp.train_step.b128_512_512_10_adamw_f32` | B | 17.368 [17.193, 17.516] | 57.58 steps/s, 267,786 params, loss 1.975 -> 1.607 |
| `mlp.forward_backward.b128_512_512_10_f32` | B | 8.313 [8.173, 8.422] | 120.29 steps/s |
| `mlp.optimizer_step.adamw_512x512_f32` | B | 8.967 [8.928, 9.029] | 111.52 steps/s |
| `causal_lm.train_step.b1x32_f32` | B | 25.452 [25.083, 25.641] | 39.29 steps/s, 295,552 params, loss 5.535 -> 1.028 |
| `gradcheck.mlp.b4x8_8_12_4_f64` | B | 10.925 [10.580, 11.083] | 91.54 passes/s, checked 192/192, failed 0, max_abs_error 3.395e-09, max_rel_error 1.376e-05, self_verified=true |
| `gradcheck.causal_lm.b1x5_f64_sampled` | B | 5.278 [5.235, 5.385] | 189.47 passes/s, checked 8/1296, failed 0, max_abs_error 3.108e-10, max_rel_error 5.440e-07, self_verified=true |
| `causal_lm.lora_train_step.b1x32_f32` | B | 18.762 [18.495, 19.052] | 53.30 steps/s, 322,176 params, LoRA 26,624 params / 12 modules (rank 8), loss 6.039 -> 4.313 (decreased=true) |
| `trainer.grad_accum.b7x8_accum3_f32` | B | 5.840 [5.686, 5.905] | 171.23 epochs/s, params 2224, optimizer_steps 2, loss diff 0.00e+00, grad-norm diff 2.75e-08, weight diff 2.98e-08, self_verified=true |
| `trainer.checkpoint_roundtrip.b1x8_f32` | B | 19.015 [18.909, 19.381] | 52.59 roundtrips/s, checkpoint_bytes 3,552,383, optimizer_steps 3, weights diff 0.0, optimizer diff 0.0, dropout_state_restored=true (4 sites), self_verified=true |
| `agent.tool_dispatch.add_sequential` | E | 0.0023 [0.0023, 0.0023] | 434,783 calls/s |
| `agent.tool_dispatch.add_concurrent_8threads` | E | 5.183 [5.085, 5.283] | 1,543,612 calls/s (8 threads x 1,000 calls/iter) |
| `agent.streaming.mock_text_315bytes` | E | 0.0185 [0.0185, 0.0186] | 54,054 runs/s (27 events/run) |
| `agent.workflow.parallel8_plus1` | E | 0.7568 [0.7535, 0.7622] | 1,321 workflows/s (9 tool steps) |

No PyTorch/transformers/JAX/PEFT training baseline exists on this host, so
Domain B rows are single-host NYXO measurements without win/loss ratios.
Domain E has no external agent framework baseline. The 4 remaining CPU
NYXO-only rows are Domain D (data infrastructure): the 2 quantized model rows
tabled in the Domain C section and the 2 `agent.retriever.*` rows:
`agent.retriever.hashing256_search_top5` 0.2771 ms (3,609 queries/s, top doc
`doc-004`) and `agent.retriever.build_context_900chars` 0.2833 ms (3,530 contexts/s,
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
| `gpu.startup.open_context_cold` | 51.512 [43.988, 71.499] | same (host wall clock) | 19.4 | device self-test (`program_build_ms` median 3.78) |
| `gpu.startup.open_context_warm` | 29.986 [28.988, 46.073] | same (host wall clock) | 33.3 | device self-test (`program_build_ms` median 1.42) |
| `gpu.transfer.h2d_4MB_f32` | 1.427 [1.421, 1.437] | 1.703 | 700.9 | bit-exact round trip |
| `gpu.transfer.d2h_4MB_f32` | 1.450 [1.438, 1.462] | 1.657 | 689.8 | bit-exact round trip |
| `gpu.elementwise.add_1M_f32` | 1.005 [1.004, 1.006] | 1.067 | 995.1 | max abs diff 0.0 (tol 1e-06) |
| `gpu.elementwise.silu_1M_f32` | 0.7754 [0.7746, 0.7765] | 0.850 | 1,289.7 | max abs diff 0.0 (tol 1e-05) |
| `gpu.gemv.1024x1024_f32` | 0.4192 [0.4161, 0.4401] | 0.516 | 2,385.2 | max abs diff 1.5e-05 (tol 0.005) |
| `gpu.gemm.512x512_f32` | 9.302 [9.234, 9.479] | 9.828 | 107.5 | max abs diff 0.0 (tol 0.005) |
| `gpu.reduction.sum_1M_f32` | 0.4787 [0.4755, 0.4817] | 0.479 | 2,089.2 | max abs diff 0.0 (tol 0.25) |
| `gpu.softmax.256x1024_f32` | 0.3006 [0.2995, 0.3015] | 0.359 | 3,326.8 | max abs diff 0.0 (tol 1e-05) |
| `gpu.layernorm.256x512_f32` | 0.2369 [0.2362, 0.2376] | 0.291 | 4,220.4 | max abs diff 1e-06 (tol 0.001) |
| `gpu.attention.4x4x128x64_f32` | 40.269 [39.998, 40.813] | 40.682 | 24.8 | max abs diff 0.0 (tol 0.002) |

### NYXO GPU vs NYXO CPU on identical workloads (informational, not an external win/loss)

| GPU row | CPU row | GPU kernel ms | GPU e2e ms | NYXO CPU ms | S_cpu/gpu_kernel | S_cpu/gpu_e2e | GPU faster (kernel / e2e) |
|---|---|---:|---:|---:|---:|---:|---|
| `gpu.gemm.512x512_f32` | `tensor.matmul.512x512_f32` | 9.302 | 9.828 | 2.404 | 0.258 | 0.245 | no / no |
| `gpu.softmax.256x1024_f32` | `tensor.softmax.256x1024_f32` | 0.301 | 0.359 | 2.083 | 6.931 | 5.802 | yes / yes |
| `gpu.layernorm.256x512_f32` | `tensor.layernorm.256x512_f32` | 0.237 | 0.291 | 0.349 | 1.473 | 1.198 | yes / yes |
| `gpu.attention.4x4x128x64_f32` | `tensor.attention.4x4x128x64_f32` | 40.269 | 40.682 | 5.473 | 0.136 | 0.135 | no / no |

Interpretation: on this entry-level GT 730 (2 compute units, OpenCL 1.1) the
GPU beats NYXO's own CPU on softmax (6.93x kernel) and LayerNorm (1.47x kernel)
but is much slower on GEMM (0.258x) and on the attention kernel (0.136x) — the
latter is a straightforward per-query kernel and is not FlashAttention. No
external GPU baseline was run, so none of these are external wins.

## Files

- `benchmarks/ai/benchmark_protocol.json` — static 58-row protocol 2.2.
- `benchmarks/ai/AI_BENCHMARK_MANIFEST.json` — generated manifest 2.2 (protocol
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
  kernel is 3.34x faster there, but is not FlashAttention). Both are disclosed
  in the protocol and in the notes above.
- **No PyTorch/transformers/HF/llama.cpp/FAISS/hnswlib comparison.** Those
  packages are not installed offline. Model rows are vs ONNX Runtime 1.30.0
  CPU on a hand-encoded ONNX graph built from NYXO's own exported weights (the
  `onnx` Python package is absent; `onnx_graph.py` encodes IR 7/opset 17
  protobuf directly and ORT executes it). Quantized model rows are NYXO-only
  self-checks. Training, agent and retriever rows are NYXO-only. No GPU
  framework baseline exists.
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

