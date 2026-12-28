# NYXO AI Benchmark Results (Mission 2)

Measured on 2026-12-28 for the P4 inference / quantization / interoperability
milestone (benchmark protocol 2.1, manifest 2.1) on the reference host. The
frozen 0.1.0 language baseline (`release/nyxo.exe`,
`benchmarks/NYXO_PERFORMANCE_REPORT.md`) is untouched and not part of these
numbers.

Three independent runs per harness were recorded in the same window, **all
three NYXO runs followed by all three Python runs** (not interleaved; runs 1-3
for each harness are fresh processes). Every measured iteration was timed
individually; the raw per-rep timings of all runs are pooled (n = 90 samples
for most matched rows). Raw runs are in
`results/raw/run{1..3}_{nyxo,python}.json`, pooled data in
`results/nyxo_ai_bench.json` and `results/python_numpy_bench.json`,
verification/comparison output in `results/comparison.md` and
`results/comparison.json`, and the full protocol + measured manifest in
`AI_BENCHMARK_MANIFEST.json` (manifest 2.1, 53 benchmark IDs: 41 CPU rows =
29 matched against a reference + 12 NYXO-only, plus 12 real GPU rows; 24 rows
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
visible in individual reps, e.g. softmax p95-style tails up to 2.25 ms against
a 0.356 ms median). In this window the three NYXO runs were internally stable
(e.g. NYXO matmul 2.365 / 2.333 / 2.371 ms, engine forward 1.632 / 1.632 /
1.684 ms), while the Python runs showed more variance on some rows (engine
forward 1.053 / 0.826 / 1.104 ms; model forward 1.042 / 1.032 / 0.769 ms).
Because the harnesses were run sequentially rather than interleaved, absolute
times from this window are not directly comparable with earlier windows (the
P2 window reported 44 rows and e.g. matmul 2.70 ms NYXO vs 2.34 ms NumPy and
embedding as a loss; this window reports matmul 2.352 vs 2.097 ms and
embedding as a narrow win 2.163 vs 2.307 ms). The pooled protocol-2.1 table in
this file is authoritative for this milestone; CIs and Mann-Whitney U / Welch
p-values are given per row so the reader can judge differences.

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

- Both harnesses use identical deterministic inputs, float32 inputs/outputs,
  shapes, warmup and iteration counts. Outputs are summarized as
  `(numel, first, sum, abs_sum)` (sums in float64) and compared using the
  pre-registered tolerance from `benchmark_protocol.json`:
  - default f32 fingerprint tolerance `2e-4 * max(1, |a|, |b|) + 1e-5`;
  - model logits fingerprints vs ONNX Runtime: same `2e-4` relative + `1e-5`
    absolute floor (NYXO's GELU uses the Abramowitz-Stegun 7.1.26 erf
    approximation; ORT uses exact erf);
  - greedy generation rows: exact equality of the 24 `generated_token_ids` and
    of `finish_reason` (`length`);
  - NYXO-only quantized model rows: protocol-declared `self_check` against the
    NYXO f32 engine on identical inputs plus `self_verified == true`.
- **All 29 matched rows PASS** (12 domain A, 13 domain C, 4 domain D);
  `compare_results.py` exits 0 only if every verification passes and the
  manifest covers all 53 protocol rows. Fingerprints are deterministic across
  all three runs (worst absolute drift 0.0; `nyxo_fingerprint_drift` and
  `python_fingerprint_drift` in `comparison.json`).
- Domain A verification: tensor fingerprints all PASS (largest differences:
  softmax sum 2.27e-5, layernorm abs-sum 5.21e-3 of ~1,203, attention abs-sum
  1.83e-4, MLP sum 2.39e-3 of ~662, transformer block sum 2.48e-3 / abs-sum
  4.13e-2 of ~808). Quantized matmul fingerprints match the NumPy mirror
  (max `|d_sum|` 2.76e-2 / 3.54e-2 / 8.93e-3 for INT8 per-channel, INT8 affine
  per-tensor and INT4 group-32; within the protocol tolerance). Fused causal
  GQA attention matches the materialised reference (`|d_sum|` 1.63e-6,
  `|d_abs_sum|` 8.82e-5).
- Domain C verification: all 10 f32 `model.*` rows match ONNX Runtime logits
  (largest `|d_sum|` 9.74e-5, `|d_abs_sum|` 1.33e-4, well inside `2e-4`
  relative + `1e-5` floor). `model.generate.greedy_24tok_f32` matches exactly:
  24 tokens, `finish_reason=length`; the 3 `model.engine.*` rows also PASS
  (`engine.forward` fp; `engine.decode_step` fp; `engine.generate` 24 exact
  tokens + `finish_reason=length`).
- Quantized model self-checks (NYXO-only, 2/2 PASS, never counted as
  wins/losses): INT8 per-channel engine max abs logit diff vs f32 engine
  0.00964 <= 0.05; INT4 group-32 engine 0.14421 <= 0.5; both
  `self_verified=true`.
- Domain D verification: tokenizer round trip and 240,000-byte length on both
  sides; JSON serialized length 71,967 bytes and round-trip equality on both
  sides; vector top-1 ids match (`doc-00001` unfiltered, `doc-00011` filtered)
  with scores within 1e-5.
- Throughput consistency (`R_throughput == 1/R_t` within 1e-3) is checked as a
  PASS condition for every matched row.
- GPU rows (12/12 output-verified + device self-test): GEMM `max_abs_diff=0.0`
  (tolerance 5e-3), softmax 0.0 (1e-5), LayerNorm 1e-6 (1e-3), attention 0.0
  (2e-3), GEMV 1.5e-5 (5e-3), add 0.0 (1e-6), SiLU 0.0 (1e-5), reduction sum
  0.0 (0.25); H2D/D2H 4 MiB transfers round-trip bit-exactly.
- No row failed, no protocol row is missing from the manifest, and no
  reference is missing for a matched row (`manifest_missing_measured_rows=[]`,
  `manifest_missing_reference_rows=[]`, `self_check_failures=[]`).

## Per-domain summary (no combined score)

| Domain | Matched rows | NYXO wins | NYXO losses | Geomean S (matched) | Geomean R_t | NYXO-only rows (no ratio) |
|---|---:|---:|---:|---:|---:|---:|
| `A_numerical_computing` | 12 | 6 | 6 | 0.657 | 1.523 | 0 |
| `B_machine_learning_training` | 0 | 0 | 0 | n/a | n/a | 4 |
| `C_model_inference` | 13 | 2 | 11 | 0.312 | 3.208 | 2 |
| `D_ai_data_infrastructure` | 4 | 0 | 4 | 0.084 | 11.902 | 2 |
| `E_agents_orchestration` | 0 | 0 | 0 | n/a | n/a | 4 |

Wins/losses count only matched rows with a reference implementation on this
host; NYXO-only rows are never counted as wins. Geomeans are computed only
inside a domain, never across domains. Total: **8 wins / 21 losses** out of 29
matched rows. Domain A breakdown:

- Tensor kernel rows: 5/8 wins, geomean S = 1.165, geomean R_t = 0.859
  (wins: bmm, softmax, LayerNorm, embedding, attention core; losses: matmul,
  MLP, transformer block).
- Quantized matmul rows: 0/3 wins, geomean S = 0.080, geomean R_t = 12.554
  (losses S = 0.114 / 0.080 / 0.055; not equal work, see notes).
- Fused attention row: 1/1 win, S = 3.764 vs a materialised NumPy reference
  (explicitly not FlashAttention).
- Domain C: module `CausalLM` rows 0/10 (S = 0.167..0.295); plain-tensor
  engine rows 2/3 (forward S = 0.640 loss; decode step ctx32 S = 1.183 win;
  greedy generate S = 1.198 win); 2 NYXO-only quantized model rows self-checked.
- Domain D: 0/4 wins (tokenizer S = 0.009, JSON S = 0.056, vector search
  S = 0.197, filtered vector search S = 0.512).

## Domain A — matched NYXO CPU vs NumPy/OpenBLAS

Release `nyx_ai_bench` vs Python 3.14.7 / NumPy 2.5.2 linked against
scipy-openblas 0.3.34.0.0 with `OPENBLAS_NUM_THREADS=8`; NYXO persistent pool
8 threads, AVX1 kernels. `R_t = T_NYXO / T_ref`; `S = T_ref / T_NYXO`.

| Benchmark | NYXO ms (95% CI) | Ref ms (95% CI) | R_t | S | Verdict |
|---|---:|---:|---:|---:|---|
| `tensor.matmul.512x512_f32` | 2.352 [2.286, 2.430] | 2.097 [2.073, 2.143] | 1.121 | 0.892 | loss |
| `tensor.bmm.8x128x128_f32` | 0.2789 [0.2507, 0.4023] | 0.7354 [0.7240, 0.7471] | 0.379 | 2.636 | **win** |
| `tensor.softmax.256x1024_f32` | 2.081 [2.056, 2.098] | 3.019 [2.971, 3.086] | 0.689 | 1.451 | **win** |
| `tensor.layernorm.256x512_f32` | 0.3265 [0.3243, 0.3312] | 0.5053 [0.5004, 0.5092] | 0.646 | 1.548 | **win** |
| `tensor.embedding.8192x256_idx128x64_f32` | 2.163 [2.135, 2.171] | 2.307 [2.271, 2.340] | 0.937 | 1.067 | **win** |
| `tensor.attention.4x4x128x64_f32` | 5.079 [4.995, 5.208] | 5.566 [5.489, 5.686] | 0.912 | 1.096 | **win** |
| `tensor.mlp.128x512_2048_relu_f32` | 7.711 [7.578, 7.923] | 5.966 [5.814, 6.128] | 1.292 | 0.774 | loss |
| `tensor.transformer_block.2x128x256_f32` | 13.02 [12.75, 13.29] | 9.232 [9.138, 9.344] | 1.410 | 0.709 | loss |
| `quant.matmul.int8_per_channel.256x512x256` | 5.391 [5.349, 5.439] | 0.6172 [0.6136, 0.6237] | 8.735 | 0.114 | loss |
| `quant.matmul.int8_affine_per_tensor.256x512x256` | 7.677 [7.623, 7.725] | 0.6150 [0.6097, 0.6259] | 12.482 | 0.080 | loss |
| `quant.matmul.int4_group32.256x512x256` | 11.33 [11.29, 11.38] | 0.6245 [0.6210, 0.6439] | 18.150 | 0.055 | loss |
| `attention.fused.causal_gqa.4x4x128x64_f32` | 3.452 [3.426, 3.537] | 12.99 [12.84, 13.14] | 0.266 | 3.764 | **win** |

Mann-Whitney U p for every row above is `< 0.0001` (all comparisons are
statistically significant in the direction shown).

Workload details for the new P4 rows:

- **Quantized matmul (3 rows, 256x512 @ 512x256 + bias, f32 activations,
  weight-only):** NYXO runs the fused `nyx_nn::quant::quantized_matmul` kernel
  that dequantizes packed weights inside every timed call (INT8 per-channel
  symmetric: 132,096 weight bytes = 3.97x vs 524,288 f32 bytes; INT8
  per-tensor affine: 131,080 bytes = 4.00x; INT4 group-32 symmetric: 81,920
  bytes = 6.40x). The NumPy reference mirrors the exact quantization rules
  once before timing and then runs OpenBLAS SGEMM on the pre-dequantized f32
  weight. This is **not equal work**: the Python side does 8x-18x better
  because it is a tuned SGEMM on already-dequantized weights while NYXO's
  scalar fused kernel has no integer GEMM or SIMD packing. The losses are
  reported as measured (geomean S = 0.080, R_t = 12.554); the fingerprint check
  verifies the quantization+matmul result numerically (not the speed).
- **Fused causal GQA attention (1 row):** B=4, Hq=4, Hkv=2, S=128, D=64, causal,
  `start_pos=0`. NYXO runs the real single-pass CPU online-softmax GQA kernel
  (`nyx_nn::attention::fused_attention`, row-parallel over the persistent
  pool, f32 only); it is **explicitly NOT FlashAttention** (no GPU, no tiling
  into SRAM, no vectorised exp, no backward). The reference materialises the
  `S x S` score matrix, applies the causal mask, softmaxes and runs batched
  OpenBLAS GEMMs. The 3.764x gap includes the reference's score-matrix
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
| `model.forward.b1x32_f32` | 4.697 [4.621, 4.778] | 0.8099 [0.7633, 0.9622] | 5.799 | 0.172 | loss |
| `model.forward.b4x32_f32` | 12.76 [12.62, 12.89] | 2.192 [2.075, 2.457] | 5.821 | 0.172 | loss |
| `model.kv_cache_decode.24steps_f32` | 33.60 [33.48, 33.78] | 9.915 [9.589, 10.98] | 3.389 | 0.295 | loss |
| `model.generate.greedy_24tok_f32` | 39.23 [38.93, 39.60] | 10.78 [10.21, 11.47] | 3.640 | 0.275 | loss |
| `model.prefill.t8_f32` | 2.272 [2.248, 2.296] | 0.4900 [0.4738, 0.5314] | 4.637 | 0.216 | loss |
| `model.prefill.t32_f32` | 4.624 [4.525, 4.752] | 1.033 [1.026, 1.044] | 4.475 | 0.223 | loss |
| `model.prefill.t64_f32` | 7.870 [7.789, 8.219] | 1.318 [1.278, 1.440] | 5.971 | 0.167 | loss |
| `model.decode_step.ctx8_f32` | 1.366 [1.354, 1.395] | 0.3841 [0.3688, 0.4951] | 3.557 | 0.281 | loss |
| `model.decode_step.ctx32_f32` | 1.749 [1.721, 1.798] | 0.3849 [0.3781, 0.3918] | 4.546 | 0.220 | loss |
| `model.decode_step.ctx60_f32` | 1.926 [1.837, 1.982] | 0.4652 [0.4280, 0.5414] | 4.141 | 0.241 | loss |
| `model.engine.forward.b1x32_f32` | 1.640 [1.621, 1.692] | 1.049 [1.043, 1.056] | 1.563 | 0.640 | loss |
| `model.engine.decode_step.ctx32_f32` | 0.3426 [0.3370, 0.3580] | 0.4053 [0.3912, 0.4193] | 0.845 | 1.183 | **win** |
| `model.engine.generate.greedy_24tok_f32` | 9.423 [9.298, 9.545] | 11.29 [10.45, 11.83] | 0.835 | 1.198 | **win** |

(All Mann-Whitney U p-values are `< 0.0001`.)

Reading these honestly:

- The existing module-level `CausalLM` loses every row to ONNX Runtime
  (S = 0.167..0.295, 3.4x-6.0x slower). This is the authoritative P4 result
  and is not hidden.
- The plain-tensor engine removes most of that overhead — forward 1.640 vs
  4.697 ms for the module — but still loses `engine.forward` to ORT
  (S = 0.640, 1.56x slower). It wins on single decode step at cached context
  32 (0.3426 vs 0.4053 ms, S = 1.183) and on end-to-end greedy generation of
  24 tokens (9.423 vs 11.29 ms, S = 1.198, 2.55x faster than NYXO's own module
  path). Both are statistically significant (p < 0.0001) and verified by
  exact token equality against ORT.
- The ONNX graph runs with exact erf GELU and NYXO uses the A&S 7.1.26 erf
  approximation; all logit fingerprints pass at the 2e-4 relative + 1e-5
  absolute protocol tolerance, and the 24 generated token ids and
  `finish_reason=length` are identical.

### NYXO-only quantized model rows (self-checked, never wins/losses)

| Benchmark | NYXO ms (95% CI) | Engine | Weight bytes (ratio vs f32 linear) | Max abs logit diff vs f32 engine | Bound | Self-check |
|---|---:|---|---:|---:|---:|---|
| `model.quant.int8_per_channel.forward.b1x32` | 2.636 [2.601, 2.704] | INT8 per-channel symmetric | 762,368 (1.895x) | 0.00964 | 0.05 | PASS |
| `model.quant.int4_group32.forward.b1x32` | 3.966 [3.892, 4.088] | INT4 group-32 symmetric | 670,208 (2.155x) | 0.14421 | 0.5 | PASS |

f32 linear weight bytes = 1,444,352 (229,376 of 295,552 parameters are in the
7 quantized linear layers; embeddings, tied LM head and norms remain f32, so
the whole-model ratio is smaller than the linear-only ratio). Throughput:
12,138 tokens/s (INT8) and 8,069 tokens/s (INT4) at B=1, S=32. The f32 engine
runs this workload in ~1.640 ms; quantization here is slower on this CPU
because the scalar packed dequantize-and-FMA kernel is not vectorised, and it
is not compared against an external quantized runtime because none is
installed. The measured value is accuracy/memory compression and a verified
numerical self-check, not a speed claim.

## Domain D — matched NYXO vs Python reference

| Benchmark | NYXO ms (95% CI) | Python ms (95% CI) | R_t | S | Verdict |
|---|---:|---:|---:|---:|---|
| `tokenizer.byte_level_encode_decode_240k` | 332.81 [332.49, 333.44] | 2.915 [2.880, 2.944] | 114.159 | 0.009 | loss |
| `agent.json.stringify_parse_512records` | 48.12 [48.07, 48.19] | 2.712 [2.699, 2.729] | 17.740 | 0.056 | loss |
| `agent.vector_index.cosine_2048x128_top10` | 1.023 [1.020, 1.025] | 0.2017 [0.2011, 0.2023] | 5.070 | 0.197 | loss |
| `agent.vector_index.cosine_2048x128_top10_filtered` | 0.1634 [0.1633, 0.1635] | 0.0836 [0.0834, 0.0845] | 1.955 | 0.512 | loss |

All four lose (geomean S = 0.084, R_t = 11.902), as measured. Disclosures:
Python tokenization is a pure-Python UTF-8 byte-list round trip (no tokenizer
library installed); Python JSON uses CPython's C-accelerated stdlib `json`;
Python vector search uses NumPy float64 dot/norm over prebuilt arrays with no
metadata handling while NYXO clones JSON metadata per hit. `nyx_json` and
the tokenizer are pure-Rust dependency-free implementations, and `nyx_agents`
is an in-crate, zero-dependency implementation of the same protocol.

## Domains B and E — NYXO-only rows (no reference on this host)

| Benchmark | Domain | NYXO ms (95% CI) | Key metrics |
|---|---|---:|---|
| `mlp.train_step.b128_512_512_10_adamw_f32` | B | 17.84 [17.70, 18.06] | 56.07 steps/s, 267,786 params, loss 1.975 → 1.607 |
| `mlp.forward_backward.b128_512_512_10_f32` | B | 8.436 [8.337, 8.592] | 118.54 steps/s |
| `mlp.optimizer_step.adamw_512x512_f32` | B | 9.210 [9.155, 9.239] | 108.58 steps/s |
| `causal_lm.train_step.b1x32_f32` | B | 25.60 [25.21, 25.78] | 39.07 steps/s, 295,552 params, loss 5.535 → 1.028 |
| `agent.tool_dispatch.add_sequential` | E | 0.0019 [0.0019, 0.0019] | 526,316 calls/s |
| `agent.tool_dispatch.add_concurrent_8threads` | E | 5.175 [5.106, 5.273] | 1,545,924 calls/s (8 threads × 1,000 calls/iter) |
| `agent.streaming.mock_text_315bytes` | E | 0.0137 [0.0137, 0.0137] | 72,993 runs/s (27 events) |
| `agent.workflow.parallel8_plus1` | E | 0.7575 [0.7525, 0.7635] | 1,320 workflows/s |

No PyTorch/transformers/JAX training baseline exists on this host, so Domain B
rows are single-host NYXO measurements without win/loss ratios. Domain E has
no external agent framework baseline. Also in the NYXO-only CPU set:
`agent.retriever.hashing256_search_top5` 0.2404 ms (4,159 queries/s, top doc
`doc-004`) and `agent.retriever.build_context_900chars` 0.2447 ms (4,087
contexts/s, 624 chars of 900 budget returned).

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
| `gpu.startup.open_context_cold` | 62.95 [41.78, 63.44] | same (host wall clock) | 15.89 opens/s | device self-test (`program_build_ms` median 3.66) |
| `gpu.startup.open_context_warm` | 33.35 [28.88, 40.14] | same (host wall clock) | 29.98 opens/s | device self-test (build median 1.38) |
| `gpu.transfer.h2d_4MB_f32` | 1.439 [1.430, 1.451] | 1.741 | 695.2 ops/s | bit-exact round trip |
| `gpu.transfer.d2h_4MB_f32` | 1.445 [1.439, 1.451] | 1.650 | 692.1 ops/s | bit-exact round trip |
| `gpu.elementwise.add_1M_f32` | 1.006 [1.005, 1.007] | 1.112 | 993.8 ops/s | max abs diff 0.0 (tol 1e-6) |
| `gpu.elementwise.silu_1M_f32` | 0.7775 [0.7755, 0.7938] | 0.8566 | 1,286.2 ops/s | 0.0 (1e-5) |
| `gpu.gemv.1024x1024_f32` | 0.4148 [0.4136, 0.4154] | 0.4733 | 2,410.9 ops/s | 1.5e-5 (5e-3) |
| `gpu.gemm.512x512_f32` | 9.237 [9.232, 9.247] | 9.614 | 108.3 ops/s | 0.0 (5e-3) |
| `gpu.reduction.sum_1M_f32` | 0.4462 [0.4405, 0.4512] | same (host wall clock, 2 launches) | 2,241.1 ops/s | 0.0 (0.25) |
| `gpu.softmax.256x1024_f32` | 0.2959 [0.2955, 0.2979] | 0.3560 | 3,379.3 ops/s | 0.0 (1e-5) |
| `gpu.layernorm.256x512_f32` | 0.2341 [0.2338, 0.2344] | 0.2895 | 4,271.2 ops/s | 1e-6 (1e-3) |
| `gpu.attention.4x4x128x64_f32` | 40.28 [40.26, 40.96] | 42.24 | 24.82 ops/s | 0.0 (2e-3) |

### NYXO GPU vs NYXO CPU on identical workloads (informational, not an external win/loss)

| GPU row | CPU row | GPU kernel ms | GPU e2e ms | NYXO CPU ms | S_cpu/gpu_kernel | S_cpu/gpu_e2e | GPU faster (kernel / e2e) |
|---|---|---:|---:|---:|---:|---:|---|
| `gpu.gemm.512x512_f32` | `tensor.matmul.512x512_f32` | 9.237 | 9.614 | 2.352 | 0.255 | 0.245 | no / no |
| `gpu.softmax.256x1024_f32` | `tensor.softmax.256x1024_f32` | 0.2959 | 0.3560 | 2.081 | 7.033 | 5.845 | yes / yes |
| `gpu.layernorm.256x512_f32` | `tensor.layernorm.256x512_f32` | 0.2341 | 0.2895 | 0.3265 | 1.394 | 1.127 | yes / yes |
| `gpu.attention.4x4x128x64_f32` | `tensor.attention.4x4x128x64_f32` | 40.28 | 42.24 | 5.079 | 0.126 | 0.120 | no / no |

Interpretation: on this entry-level GT 730 (2 compute units, OpenCL 1.1) the
GPU beats NYXO's own CPU on softmax (7.03x kernel) and LayerNorm (1.39x kernel)
but is much slower on GEMM (0.255x) and on the fused attention kernel
(0.126x) — the latter is a straightforward per-query kernel and is not
FlashAttention. No external GPU baseline was run, so none of these are
external wins.

## Files

- `benchmarks/ai/benchmark_protocol.json` — static 53-row protocol 2.1.
- `benchmarks/ai/AI_BENCHMARK_MANIFEST.json` — generated manifest 2.1 (protocol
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
  (8x-18x faster); the fused-attention reference materialises the score matrix
  and runs batched OpenBLAS GEMMs (NYXO's online-softmax kernel is 3.76x
  faster there, but is not FlashAttention). Both are disclosed in the
  protocol and in the notes above.
- **No PyTorch/transformers/HF/llama.cpp/FAISS/hnswlib comparison.** Those
  packages are not installed offline. Model rows are vs ONNX Runtime 1.30.0
  CPU on a hand-encoded ONNX graph built from NYXO's own exported weights (the
  `onnx` Python package is absent; `onnx_graph.py` encodes IR 7/opset 17
  protobuf directly and ORT executes it). Quantized model rows are NYXO-only
  self-checks. Training, agent and retriever rows are NYXO-only. No GPU
  framework baseline exists.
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
