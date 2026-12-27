# NYXO AI Benchmark Results (Mission 2)

Measured on 2026-12-27 for Mission 2 on top of commit `8335acc`
(`bench(ai): manifest-backed protocol, pooled raw timings, domains and CIs`)
with the P2 real GPU backend (OpenCL) and GPU benchmark section from this
commit.

Three independent runs per harness were recorded in interleaved order
(NYXO, Python, NYXO, Python, NYXO, Python). Every measured iteration was timed
individually; the raw per-rep timings of all runs are pooled (n = 90 samples
for most rows). Raw runs are in `results/raw/run{1..3}_{nyxo,python}.json`,
pooled data in `results/nyxo_ai_bench.json` and
`results/python_numpy_bench.json`, verification/comparison output in
`results/comparison.md` and `results/comparison.json`, and the full protocol +
measured manifest in `AI_BENCHMARK_MANIFEST.json` (44 benchmark IDs: 32 CPU/NYXO
rows + 12 real GPU rows).

## Environment

| Item | Value |
|---|---|
| Host OS / arch | Windows, x86_64 |
| Logical CPUs | 8 |
| CPU features detected by `nyx_tensor::cpu::detect_cpu` | SSE2, SSE4.1, SSE4.2, AVX; **no AVX2, no FMA** (runtime backend `avx1-runtime`) |
| NYXO build | `cargo build --release --offline -p nyx_ai_bench` (thin LTO, 1 codegen unit), rustc 1.101.0 (4fe83d837 2026-12-22), cargo 1.101.0 |
| NYXO thread settings | `NYXO_NUM_THREADS` unset; `nyx_tensor::cpu::configured_threads()` = 8 |
| Python baseline | Python 3.14.7, NumPy 2.5.2, scipy-openblas 0.3.34.0.0 (`DYNAMIC_ARCH Haswell MAX_THREADS=24`) |
| Python thread settings | `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8` |
| CUDA | `cuda_available=false`: CUDA driver 9.1 is loaded and reports 1 device (GeForce GT 730, 4096 MiB, compute capability 2.1), but no CUDA kernels are compiled into this build; CUDA requests fail explicitly |
| GPU used (OpenCL) | `GeForce GT 730` on platform `NVIDIA CUDA`, vendor `NVIDIA Corporation`, driver `391.35`, device version `OpenCL 1.1 CUDA`, `OpenCL C 1.1`, 2 compute units, 1400 MHz max clock, max work-group 1024, 48 KiB local memory, 4096 MiB global memory, 64-bit addresses |
| OpenCL runtime | dynamically loaded OpenCL runtime (zero Rust dependencies); kernels compiled at context open via `clBuildProgram` (`program_build_ms` recorded) |
| Excluded OpenCL CPU device | `Intel(R) Core(TM) i7-3770 CPU @ 3.40GHz [platform Intel(R) OpenCL]` — filtered out by `CL_DEVICE_TYPE_GPU` and never used |

The GPU backend is real and executed on the device above. Before any GPU row
is emitted, `GpuContext::verify_execution()` runs a device probe kernel and
checks its result on the host; every timed GPU row's output was then downloaded
and compared against the native CPU kernel (`result_verified=true` in the
manifest). CUDA has no compiled backend (driver probed, explicit error if
requested). CPU rows never include GPU numbers and are never labelled GPU.

Host load note: this benchmark window ran on a shared desktop with concurrent
background processes (two Unity processes plus other desktop apps). Run 1 was
the quietest, runs 2 and 3 were more loaded: for example GEMM device event time
stayed at 9.218-9.219 ms in all three runs while its host e2e time rose from
9.33 ms (run 1) to 10.74 ms (run 2) and 10.59 ms (run 3); matmul 512x512 was
2.68 / 2.65 / 3.17 ms for NYXO and 2.07 / 2.28 / 4.46 ms for NumPy in runs 1 /
2 / 3. Both harnesses were interleaved across the same window, the pooled
tables below use all 90 samples with distribution-free 95% CIs, and
Mann-Whitney U + Welch p-values are reported so the reader can judge
differences. Absolute times from this window are not directly comparable with
earlier windows (the earlier P1 window reported matmul 3.66 ms NYXO vs 4.37 ms
NumPy; this window reports 2.70 ms vs 2.34 ms, which flips that row from a
NYXO win to a NYXO loss). The pooled table of this window is authoritative.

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

Earlier Mission 1 tables used `NumPy/NYXO time` for `S`; this report always names
the ratio explicitly.

## Verification

- Both harnesses use identical deterministic inputs, float32 inputs/outputs,
  shapes, warmup and iteration counts (>= 30 reps per run on every matched row:
  30 for tensor/tokenizer, 60 for JSON, 400 for vector search). GPU kernel rows
  use 30 reps per run (3 warmups for GEMM/attention, 5 for the rest) and 2
  warmups for transfers; startup rows use 0 warmup + 1 sample (cold) and 1 + 5
  (warm) per run.
- Tensor outputs are summarized as `(numel, first, sum, abs_sum)` with sums in
  float64 and must agree within `2e-4 * max(1, |a|, |b|) + 1e-5`.
  Observed largest differences: softmax sum 2.27e-5, layernorm abs-sum 5.21e-3
  (of ~1,203), attention abs-sum 1.83e-4, MLP sum 2.39e-3 (of ~662),
  transformer block sum 2.48e-3 / abs-sum 4.13e-2 (of ~808).
  All 12 matched CPU rows PASS.
- Fingerprints are deterministic across all three runs (0.0 absolute drift on
  every fingerprinted row and both harnesses, including all GPU output rows).
- Tokenizer round trip and 240,000-byte length verified on both sides; JSON
  serialized length 71,967 bytes and round-trip equality verified on both sides;
  vector top-1 ids match (`doc-00001` unfiltered, `doc-00011` filtered) with
  scores within 1e-5.
- Throughput consistency (`R_throughput == 1/R_t` within 1e-3) is checked as a
  PASS condition for every matched row.
- GPU rows (12/12 PASS): every kernel row was downloaded and compared against
  the native CPU implementation: GEMM `max_abs_diff = 0.0` (tolerance 5e-3),
  softmax 0.0 (1e-5), LayerNorm 1e-6 (1e-3), attention 0.0 (2e-3), GEMV 1.5e-5
  (5e-3), add 0.0 (1e-6), SiLU 0.0 (1e-5), reduction sum 0.0 (0.25); H2D and
  D2H 4 MiB transfers round-tripped bit-exactly (`roundtrip_exact=true`).

## Per-domain summary (no combined score)

| Domain | Matched rows | NYXO wins | NYXO losses | Geomean S (matched) | Geomean R_t | NYXO-only rows (no ratio) |
|---|---:|---:|---:|---:|---:|---:|
| A numerical computing (CPU) | 8 | 4 | 4 | 1.108 | 0.902 | 0 |
| A numerical computing (GPU, OpenCL) | 0 | 0 | 0 | n/a | n/a | 12 |
| B ML training | 0 | 0 | 0 | n/a | n/a | 4 |
| C model inference | 0 | 0 | 0 | n/a | n/a | 10 |
| D AI data infrastructure | 4 | 0 | 4 | 0.077 | 12.963 | 2 |
| E agents | 0 | 0 | 0 | n/a | n/a | 4 |

Domains are scored separately and never combined into one score. Wins/losses
count only rows with a reference implementation on this host; NYXO-only rows
(including all GPU rows) are never reported as wins. Geomeans are computed
inside one domain only. GPU rows are listed separately and never enter the CPU
domain-A geomean.

## Domain A - matched NYXO CPU vs NumPy/OpenBLAS

| Benchmark | NYXO ms [95% CI] | NumPy ms [95% CI] | R_t | S | R_throughput | p (Mann-Whitney) | p (Welch) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `tensor.matmul.512x512_f32` | 2.702 [2.634, 2.765] | 2.342 [2.139, 2.650] | 1.154 | 0.867 | 0.867 | 0.0057 | 0.1877 | NumPy faster (MW significant; Welch n.s.) |
| `tensor.bmm.8x128x128_f32` | 0.5067 [0.4704, 0.5970] | 0.9059 [0.8745, 0.9318] | 0.559 | 1.788 | 1.788 | <0.0001 | <0.0001 | NYXO faster (significant) |
| `tensor.softmax.256x1024_f32` | 2.718 [2.455, 2.882] | 3.299 [3.220, 3.461] | 0.824 | 1.214 | 1.214 | <0.0001 | <0.0001 | NYXO faster (significant) |
| `tensor.layernorm.256x512_f32` | 0.5994 [0.5731, 0.6196] | 1.020 [0.9969, 1.081] | 0.587 | 1.702 | 1.702 | <0.0001 | <0.0001 | NYXO faster (significant) |
| `tensor.embedding.8192x256_idx128x64_f32` | 2.826 [2.688, 2.918] | 2.647 [2.578, 2.717] | 1.068 | 0.937 | 0.937 | 0.0088 | 0.0002 | NumPy faster (significant) |
| `tensor.attention.4x4x128x64_f32` | 5.433 [5.342, 6.065] | 5.949 [5.880, 6.080] | 0.913 | 1.095 | 1.095 | 0.0187 | 0.0106 | NYXO faster (significant) |
| `tensor.mlp.128x512_2048_relu_f32` | 10.85 [9.375, 11.85] | 8.284 [7.048, 9.007] | 1.309 | 0.764 | 0.764 | 0.0334 | 0.0096 | NumPy faster (significant) |
| `tensor.transformer_block.2x128x256_f32` | 14.65 [13.43, 16.55] | 13.32 [10.51, 16.27] | 1.100 | 0.909 | 0.909 | 0.0008 | 0.0145 | NumPy faster (significant) |

- **Wins (4/8)**: batched matmul 8x128x128 (S = 1.788), softmax 256x1024
  (S = 1.214), LayerNorm 256x512 (S = 1.702), attention core 4x4x128x64
  (S = 1.095).
- **Losses (4/8)**: matmul 512x512 (R_t = 1.154; Mann-Whitney p = 0.0057 but
  Welch p = 0.188 and CIs nearly touch, so the 15% gap is only weakly
  resolved under host load), embedding gather 8192x256 (S = 0.937, a 6.8%
  loss), MLP 128x512->2048->512 (S = 0.764), pre-norm transformer block
  2x128x256 (S = 0.909; CIs overlap broadly, Mann-Whitney p = 0.0008, Welch
  p = 0.0145).
- Geometric mean within domain A: `S = 1.108`, `R_t = 0.902` (median-based,
  pooled samples). This is a domain-level summary of the 8 matched rows, not a
  combined score with other domains.
- Derived NYXO kernel rates (median, pooled): matmul 100.0 GFLOP/s, batched
  matmul 70.5 GFLOP/s, attention core 12.5 GFLOP/s, MLP 49.5 GFLOP/s,
  transformer block 29.8 GFLOP/s, softmax 367.9 ops/s, LayerNorm 1,668.3 ops/s,
  embedding 353.8 ops/s.
- Run-to-run sensitivity: run 1 medians (NYXO / NumPy): matmul 2.684 / 2.074,
  bmm 0.476 / 0.751, softmax 2.082 / 3.077, LayerNorm 0.443 / 0.982, embedding
  2.674 / 2.573, attention 5.353 / 5.868, MLP 7.563 / 8.500, transformer block
  11.99 / 8.91 ms. Run 3 (most loaded) was slower for both sides: 3.169 / 4.464,
  0.672 / 1.242, 3.026 / 3.593, 0.643 / 0.974, 4.185 / 2.735, 9.816 / 6.071,
  15.15 / 12.89, 25.57 / 21.21 ms. Only the pooled table above is authoritative.

## Domain D - matched NYXO vs Python reference

| Benchmark | NYXO ms [95% CI] | Ref ms [95% CI] | R_t | S | R_throughput | p (Mann-Whitney) | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `tokenizer.byte_level_encode_decode_240k` | 368.66 [364.24, 371.69] | 3.387 [3.171, 3.704] | 108.847 | 0.009 | 0.009 | <0.0001 | Python reference faster |
| `agent.json.stringify_parse_512records` | 50.65 [50.23, 51.44] | 2.680 [2.660, 2.707] | 18.898 | 0.053 | 0.053 | <0.0001 | CPython json faster |
| `agent.vector_index.cosine_2048x128_top10` | 1.312 [1.305, 1.315] | 0.2167 [0.2149, 0.2200] | 6.051 | 0.165 | 0.165 | <0.0001 | NumPy faster (lower bound) |
| `agent.vector_index.cosine_2048x128_top10_filtered` | 0.1956 [0.1778, 0.1998] | 0.0862 [0.0850, 0.0892] | 2.268 | 0.441 | 0.441 | <0.0001 | NumPy faster (lower bound) |

- **Losses (4/4)**: NYXO is slower than the Python reference on all four
  matched domain D rows. Geometric mean within domain D: `S = 0.077`.
- The Python tokenizer row is a pure-Python UTF-8 byte-list round trip (no
  HuggingFace tokenizers/SentencePiece installed offline); the NYXO tokenizer
  runs at 656,866 tokens/s but is 109x slower than that Python loop and is
  reported as a loss.
- The Python JSON row uses CPython's C-accelerated stdlib `json`; NYXO's
  dependency-free `nyx_json` is 18.9x slower (1.42 MB/s round trip).
- Python vector rows use prebuilt float64 matrices and no JSON metadata;
  NYXO rows clone metadata per hit. Even so, NYXO is 2.3x-6.1x slower; the
  Python numbers are a lower bound for a metadata-aware implementation.

## Real GPU results (OpenCL 1.1, domain A, NYXO-only rows)

Pooled across the three interleaved runs. `Device ms` is OpenCL event profiling
time (n = 90 for kernel/transfer rows); `Host e2e ms` is the host wall time
from enqueue to event completion (also n = 90). Startup rows are host wall
clock: cold is n = 3 (one per run, cannot be repeated in-process), warm is
n = 15 (5 per run after 1 warmup). No reference GPU framework is installed, so
there is no GPU-vs-GPU ratio and no win/loss is claimed.

| Benchmark | Device ms [95% CI] | Host e2e ms [95% CI] | Rate (device) | Verified | Key extras |
|---|---:|---:|---:|---|---|
| `gpu.startup.open_context_cold` | 100.71 [41.42, 117.54] | same (host wall clock) | 9.93 opens/s | self-test PASS | `program_build_ms` median 7.63 (raw 3.54, 34.92, 7.63); 18 kernels |
| `gpu.startup.open_context_warm` | 90.55 [32.17, 112.31] | same (host wall clock) | 11.04 opens/s | self-test PASS | `program_build_ms` median 3.39 (raw 1.29..33.55); 1 warmup + 5 reps/run |
| `gpu.transfer.h2d_4MB_f32` | 1.445 [1.436, 1.464] | 1.765 [1.747, 1.807] | 2.90 GB/s | exact round trip | 4,194,304 bytes blocking write |
| `gpu.transfer.d2h_4MB_f32` | 1.441 [1.434, 1.448] | 1.657 [1.644, 1.673] | 2.91 GB/s | exact round trip | 4,194,304 bytes blocking read |
| `gpu.elementwise.add_1M_f32` | 0.9684 [0.9677, 0.9690] | 2.162 [1.323, 2.283] | 1,032.7 ops/s (1.08 GFLOP/s) | PASS diff 0.0 | 1,048,576 f32 |
| `gpu.elementwise.silu_1M_f32` | 0.7688 [0.7685, 0.7696] | 1.993 [1.069, 2.234] | 1,300.7 ops/s | PASS diff 0.0 | 1,048,576 f32 |
| `gpu.gemv.1024x1024_f32` | 0.4089 [0.4082, 0.4096] | 1.634 [0.6707, 1.854] | 2,445.6 ops/s (5.12 GFLOP/s) | PASS diff 1.5e-5 | 1024x1024 @ 1024 |
| `gpu.gemm.512x512_f32` | 9.218 [9.216, 9.220] | 10.36 [9.553, 10.49] | 108.5 ops/s (29.1 GFLOP/s) | PASS diff 0.0 | 2*512^3 FLOPs |
| `gpu.reduction.sum_1M_f32` | 1.402 [0.5974, 1.680] | same (complete op) | 713.3 ops/s | PASS diff 0.0 | two launches; last-stage event median 0.0060 ms |
| `gpu.softmax.256x1024_f32` | 0.3004 [0.2998, 0.3007] | 1.488 [0.5928, 1.694] | 3,328.7 ops/s | PASS diff 0.0 | 256 rows x 1024 cols |
| `gpu.layernorm.256x512_f32` | 0.2354 [0.2351, 0.2356] | 1.438 [0.4863, 1.644] | 4,248.8 ops/s | PASS diff 1e-6 | eps=1e-5, affine |
| `gpu.attention.4x4x128x64_f32` | 40.08 [40.08, 40.09] | 41.26 [40.43, 41.46] | 24.95 ops/s (1.67 GFLOP/s) | PASS diff 0.0 | fused online softmax (not FlashAttention) |

Notes on GPU rows:

- `gpu.startup.open_context_cold` is the first `GpuContext::open_default()` in
  a fresh process: context + profiling queue + `clCreateProgramWithSource` +
  `clBuildProgram` of the full 18-kernel OpenCL C source. The NVIDIA driver's
  on-disk shader cache was not cleared, so a truly cache-cold compile may be
  slower. The 3 cold samples span 41.4-117.5 ms, while the measured
  `program_build_ms` portion was 3.5-34.9 ms; the remainder is driver
  context/queue/program creation plus host scheduling under desktop load.
- Warm context opens include the same program build (driver-served from its
  cache): build median 3.39 ms, total open 32-112 ms under host load. The
  Linux-like "startup" split is explicit: driver/runtime + program build are
  both inside `open_default`, and `program_build_ms_raw` is recorded per open.
- `gpu.reduction.sum_1M_f32` performs two in-order kernel launches
  (1,048,576 -> 1,024 partials -> 1 scalar). Its headline is therefore the
  host wall time of the complete `sum_all` op (enqueue -> last kernel complete),
  with the tiny final-stage event duration reported separately
  (`last_stage_kernel_event_ms_median` = 0.0060 ms).
- Host e2e time is strongly affected by desktop load (runs 2-3): e.g. softmax
  device event time is 0.3004 ms in all runs, while its pooled host e2e median
  is 1.49 ms (run-1 median 0.348 ms). Device event times are the stable kernel
  metric; the host e2e column is the honest end-to-end cost observed on this
  loaded host.
- The attention kernel is a simple fused online-softmax kernel (one 64-thread
  work-group per head/query row, four dim accumulators per work-item,
  head_dim <= 256) compiled with OpenCL C 1.1. It is **not** FlashAttention.
- GEMM uses 16x16 local-memory tiles with one work-item per output element and
  no register blocking: 29.1 GFLOP/s on the 2-compute-unit GeForce GT 730.

### NYXO GPU vs NYXO CPU on identical workloads (informational, not an external win/loss)

CPU rows are the pooled medians from the same three runs (identical shapes,
inputs and seeds). `S_cpu/gpu_kernel = T_CPU / T_GPU_kernel`,
`S_cpu/gpu_e2e = T_CPU / T_GPU_e2e`; `> 1` means the GPU is faster.

| GPU row | CPU row | GPU kernel ms | GPU host e2e ms | NYXO CPU ms | S_cpu/gpu_kernel | S_cpu/gpu_e2e | GPU faster (kernel) | GPU faster (e2e) |
|---|---|---:|---:|---:|---:|---:|---|---|
| `gpu.gemm.512x512_f32` | `tensor.matmul.512x512_f32` | 9.218 | 10.36 | 2.702 | 0.293 | 0.261 | no | no |
| `gpu.softmax.256x1024_f32` | `tensor.softmax.256x1024_f32` | 0.3004 | 1.488 | 2.718 | 9.048 | 1.827 | yes | yes |
| `gpu.layernorm.256x512_f32` | `tensor.layernorm.256x512_f32` | 0.2354 | 1.438 | 0.5994 | 2.547 | 0.417 | yes | no |
| `gpu.attention.4x4x128x64_f32` | `tensor.attention.4x4x128x64_f32` | 40.08 | 41.26 | 5.433 | 0.136 | 0.132 | no | no |

This table is honest about where the GPU loses: on this 2-compute-unit
GeForce GT 730 the simple tiled OpenCL GEMM (29.1 GFLOP/s device) and the
fused attention kernel (1.67 GFLOP/s device) are much slower than the AVX1
multi-threaded CPU engine (99.3 GFLOP/s matmul; 12.4 GFLOP/s attention), while
memory-bound row softmax and LayerNorm are faster on the GPU at kernel level.
Because host e2e time includes per-call enqueue/wait overhead, only softmax is
faster end-to-end on the GPU in this window; LayerNorm is faster at kernel
level (2.55x) but slower end-to-end (0.42x) under host load.

## Domains B, C, E and NYXO-only CPU rows (no reference on this host)

PyTorch, TensorFlow, ONNX Runtime Python model runtimes, FAISS, hnswlib and
llama.cpp are not installed in this offline environment, so these rows are
single-host NYXO measurements and are **not** compared or counted as wins.

| Benchmark | Domain | NYXO ms [95% CI] | Key metrics |
|---|---|---:|---|
| `model.forward.b1x32_f32` | C | 5.492 [5.076, 5.740] | 5,827 tokens/s, 295,552 params |
| `model.forward.b4x32_f32` | C | 13.54 [13.31, 13.73] | 9,451 tokens/s |
| `model.prefill.t8_f32` | C | 2.538 [2.451, 2.617] | 3,151 tokens/s prefill |
| `model.prefill.t32_f32` | C | 5.821 [5.499, 6.108] | 5,497 tokens/s prefill |
| `model.prefill.t64_f32` | C | 8.403 [8.132, 8.935] | 7,616 tokens/s prefill |
| `model.decode_step.ctx8_f32` | C | 1.470 [1.442, 1.502] | 680 steps/s (1.453 ms/token) |
| `model.decode_step.ctx32_f32` | C | 1.850 [1.794, 1.882] | 541 steps/s (1.850 ms/token) |
| `model.decode_step.ctx60_f32` | C | 2.040 [1.989, 2.069] | 490 steps/s (2.030 ms/token) |
| `model.kv_cache_decode.24steps_f32` | C | 36.40 [35.83, 37.73] | 659 tokens/s decode, 1.524 ms/token, prefill avg 1.804 ms |
| `model.generate.greedy_24tok_f32` | C | 42.82 [42.17, 43.33] | 546 tokens/s e2e, TTFT avg 4.193 ms, decode 602 tokens/s, KV peak 43,008 B |
| `mlp.train_step.b128_512_512_10_adamw_f32` | B | 19.51 [19.29, 20.02] | 51.26 steps/s, loss 1.9748 -> 1.6067 |
| `mlp.forward_backward.b128_512_512_10_f32` | B | 9.739 [9.462, 9.930] | 102.68 steps/s, loss 2.3025 |
| `mlp.optimizer_step.adamw_512x512_f32` | B | 10.03 [9.905, 10.25] | 99.67 steps/s, 267,786 params |
| `causal_lm.train_step.b1x32_f32` | B | 29.76 [29.12, 29.97] | 33.60 steps/s, loss 5.5353 -> 1.0280 |
| `agent.tool_dispatch.add_sequential` | E | 0.0024 [0.0024, 0.0025] | 416,667 calls/s (2.4 us/call) |
| `agent.tool_dispatch.add_concurrent_8threads` | E | 6.738 [6.335, 7.172] | 1,187,243 calls/s (8,000 calls/rep) |
| `agent.streaming.mock_text_315bytes` | E | 0.0185 [0.0184, 0.0185] | 54,201 runs/s, 27 events/run |
| `agent.workflow.parallel8_plus1` | E | 0.9032 [0.8799, 0.9306] | 1,107 workflows/s (9 tool steps) |
| `agent.retriever.hashing256_search_top5` | D | 0.2811 [0.2782, 0.2817] | 3,558 queries/s, top_doc `doc-004` |
| `agent.retriever.build_context_900chars` | D | 0.2933 [0.2906, 0.2938] | 3,409 contexts/s, 624 chars |

Model configuration: `CausalLM`, 295,552 parameters, 2 layers, D=128, FF=256,
4 query heads / 2 KV heads, head dim 32, vocab 512, max_seq_len 64, RoPE,
RMSNorm, GELU, tied embeddings, f32, seed 7. Training rows use `nyx_autograd`
reverse-mode autograd and `nyx_nn::optim::AdamW`. Agent rows measure in-process
orchestration overhead (`MockProvider`) and exclude provider network latency.
All rows carry pooled raw timings, statistics and process memory in
`AI_BENCHMARK_MANIFEST.json`.

## Files

- `AI_BENCHMARK_MANIFEST.json` - 44 protocol entries (32 CPU/NYXO + 12 real GPU)
  merged with measured pooled raw timings, statistics, checksums, memory,
  threads, compiler/hardware/GPU config, `gpu_execution` verification block and
  `gpu_vs_cpu_nyxo` informational comparison.
- `benchmark_protocol.json` - static protocol (IDs, domains, workloads, dims,
  dtype, precision, batch, algorithms, expected outputs, tolerances,
  `requires_gpu`/`execution_backend`/`cpu_counterpart` for GPU rows).
- `results/comparison.md`, `results/comparison.json` - generated comparison
  including the real GPU section and NYXO GPU vs NYXO CPU table.
- `results/nyxo_ai_bench.json`, `results/python_numpy_bench.json` - pooled rows.
- `results/raw/run{1..3}_{nyxo,python}.json` - unmodified per-run records.

## Honest limitations

- GPU execution is real but limited: OpenCL 1.1 on an NVIDIA GeForce GT 730
  (Fermi-class, 2 compute units, 4096 MiB, driver 391.35, OpenCL C 1.1). CUDA
  driver/device is probed (`nvcuda.dll`, driver 9.1, compute capability 2.1)
  but no CUDA kernels are compiled, so `Device::Cuda`/CUDA requests fail
  explicitly; there is no CUDA performance claim.
- No reference GPU framework (PyTorch/CuPy/OpenCL reference) is installed, so
  GPU rows are NYXO-only; the NYXO-GPU vs NYXO-CPU table is informational and
  never counted as an external win. On this GPU the simple tiled GEMM and
  online-softmax attention kernels are slower than NYXO's CPU engine (see the
  table above); the GPU backend is not integrated into `Tensor`/`Device`,
  autograd or `nyx_nn` placement.
- No PyTorch/TensorFlow/FAISS/hnswlib/HF tokenizers/llama.cpp comparisons; rows
  without a reference are NYXO-only.
- Absolute timings are affected by concurrent desktop load (two Unity
  processes active; runs 2-3 more loaded than run 1); CIs, per-run medians and
  interleaved collection are reported instead of quiet-host best cases.
- Compilation time is reported only for the OpenCL program build
  (`program_build_ms`); there is no separate "cold disk-cache" compile
  measurement because the NVIDIA driver's shader cache was not cleared.
- The transformer block, attention, embedding gather, tokenizer, JSON and
  vector search losses are real measured losses and must not be hidden behind
  the domain-A geomean.
