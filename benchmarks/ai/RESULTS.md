# NYXO AI Benchmark Results (protocol 2.5, Omniversal P9)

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
