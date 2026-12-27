# benchmarks/ai

Permanent AI benchmark suite for NYXO's native AI stack (Mission 2 protocol).

## Layout

- `harness/` - Rust benchmark binary (`nyx_ai_bench`) that links the workspace
  crates (`nyx_tensor`, `nyx_autograd`, `nyx_nn`, `nyx_agents`, `nyx_json`,
  `nyx_aig`) directly. It has no external dependencies and never downloads
  data; inputs are generated deterministically. Every measured iteration is
  timed individually and emitted as `raw_timings_ms` together with a
  `statistics` block (median, mean, std, min, max, distribution-free 95% CI of
  the median) and Windows process memory.
- `python_baseline.py` - Python/NumPy (OpenBLAS) baseline reproducing the exact
  same deterministic inputs, weights, float32 precision, shapes, warmup and
  per-rep counts for CPU kernels, the transformer block, byte-level
  tokenization, stdlib `json` and brute-force vector search.
- `benchmark_protocol.json` - static per-benchmark protocol: ID, domain,
  workload, framework, backend, dims, dtype, precision, batch, algorithm,
  thread policy, warmup, reps, expected output, tolerance and memory estimate.
- `compare_results.py` - merges three independent runs per harness by pooling
  all raw per-rep timings (`n = 90` typical), verifies numerical equivalence
  (fingerprints, top-1 ids, byte counts, throughput consistency), computes
  `R_t = T_NYXO / T_ref`, `S = T_ref / T_NYXO`, `R_throughput = P_NYXO / P_ref`,
  Mann-Whitney U and Welch tests, and writes:
  - `results/nyxo_ai_bench.json` and `results/python_numpy_bench.json` (pooled)
  - `results/comparison.md` and `results/comparison.json`
  - `AI_BENCHMARK_MANIFEST.json` (protocol + measured data + raw timings +
    statistics + checksums + memory + compiler/hardware config, 44 IDs: 32
    CPU/NYXO rows + 12 real GPU rows)
  It exits non-zero if any verification or manifest coverage check fails.
- `harness/src/gpu.rs` - real GPU (OpenCL 1.1, dynamically loaded runtime)
  benchmarks: cold/warm context + program build, H2D/D2H transfers, elementwise
  add/SiLU, GEMV, GEMM, reduction, softmax, LayerNorm and fused attention. Every
  GPU row requires `probe_opencl()` to discover a GPU device and
  `GpuContext::verify_execution()` to pass on the device; if not, the section
  prints the explicit reason and emits no GPU rows. Kernel/transfer headline is
  the OpenCL event profiling duration; host end-to-end wall time is recorded
  separately in `e2e_raw_timings_ms`/`e2e_statistics`; every output is downloaded
  and compared against the native CPU result.
- `results/` - measured outputs and `raw/run{1..3}_{nyxo,python}.json`.
- `RESULTS.md` - measured results, per-domain summaries (A-E, never combined),
  wins/losses, NYXO-only rows, environment, methodology and limitations.

## Metric definitions

- `T_NYXO`, `T_ref`: pooled median per-iteration wall time (ms).
- `R_t = T_NYXO / T_ref`: lower is better for NYXO (`< 1` NYXO faster).
- `S = T_ref / T_NYXO = 1 / R_t`: speedup of NYXO (`> 1` NYXO faster).
- `R_throughput = P_NYXO / P_ref`: `> 1` NYXO has higher throughput; checked
  against `1 / R_t` for every matched row.
- Close comparisons (`0.95 <= S <= 1.05`) and every matched row carry
  two-sided Mann-Whitney U (normal approximation, tie/continuity corrected) and
  Welch t-test p-values.

## Reproduce

```powershell
# NYXO harness (release, offline)
cargo build --release --offline -p nyx_ai_bench
# binary location follows .cargo/config.toml target-dir/triple, on this host:
# E:\nyxo-target\x86_64-pc-windows-gnu\release\nyx_ai_bench.exe

$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '8'
$env:OMP_NUM_THREADS = '8'
Remove-Item Env:NYXO_NUM_THREADS -ErrorAction SilentlyContinue

# Three independent runs per harness, interleaved so both see the same host load
foreach ($i in 1..3) {
  & "E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench.exe" `
      --out "benchmarks/ai/results/raw/run${i}_nyxo.json"
  python benchmarks/ai/python_baseline.py `
      --out "benchmarks/ai/results/raw/run${i}_python.json"
}

# Pool raw timings, verify outputs, write comparison tables and the manifest
python benchmarks/ai/compare_results.py
```

Single-section runs of the Rust harness are available with `--only numeric`,
`--only gpu`, `--only models`, `--only train` or `--only agents`.

## Sections and domains

Domains are reported separately and never combined into one score.

- **A numerical computing** (`numeric` section + Python baseline): f32 matmul
  512x512, batched matmul 8x128x128, softmax 256x1024, LayerNorm 256x512,
  embedding gather 8192x256 with 128x64 indices, attention core
  B=4/H=4/S=128/D=64, MLP 128x512->2048->512, full pre-norm transformer block
  B=2/S=128/D=256/H=4/FF=1024.
- **B ML training** (`train` section): MLP full training step
  (zero_grad/forward/cross-entropy/backward/AdamW), MLP forward+backward,
  AdamW step only, small CausalLM training step; loss decrease verified.
- **C model inference** (`models` section): `nyx_nn::CausalLM` (295,552
  parameters, 2 layers, D=128, 4 query heads, 2 KV heads, FF=256, vocab 512,
  max_seq_len 64, RoPE, RMSNorm, tied embeddings) under `no_grad`: full forward
  B=1x32 and B=4x32; KV-cache decode (24 single-token steps after 4-token
  prefill); greedy generation with first-token latency, decode tokens/s and
  end-to-end tokens/s; prompt prefill scaling T=8/32/64; single decode-step
  latency at cached context 8/32/60.
- **D AI data infrastructure**: byte-level tokenizer encode+decode (240,000
  bytes), `nyx_json` stringify+parse round trip (512 nested objects, 71,967
  bytes), `VectorIndex` exact cosine search (2048x128, top-10, unfiltered and
  metadata-filtered), `Retriever` hashing-embedding search and context
  construction (96 docs -> 480 chunks, dim 256).
- **E agents** (`agents` section): `ToolRegistry` dispatch (single-threaded and
  8-thread concurrent), in-process streaming Agent via `MockProvider`, 9-step
  workflow with an 8-way parallel fan-out.
- **Real GPU** (`gpu` section, domain A separately reported): OpenCL context
  open + program build (cold/warm), 4 MiB H2D/D2H transfers, add 1M f32, SiLU
  1M f32, GEMV 1024x1024, GEMM 512x512, sum 1M f32, softmax 256x1024, LayerNorm
  256x512 and fused attention B=4/H=4/S=128/D=64. All GPU rows are NYXO-only
  (no reference GPU framework installed). `gpu_vs_cpu_nyxo` in the manifest and
  the generated `comparison.md` compare a GPU row to the identical NYXO CPU
  workload as an informational NYXO-internal table, never as an external win.

## Fairness notes

- Both harnesses use the same deterministic generator (exact binary fractions),
  float32 inputs/outputs, shapes, warmup and per-rep iteration counts. Outputs
  are summarized as `(numel, first, sum, abs_sum)` with sums in float64 and
  compared with tolerance `2e-4 * max(1, |a|, |b|) + 1e-5`; all matched rows
  pass and fingerprints are deterministic across the three runs.
- NumPy uses OpenBLAS 0.3.34 with `OPENBLAS_NUM_THREADS=8`; the dependency-free
  NYXO Rust engine uses runtime-selected AVX1 kernels (no AVX2/FMA on this
  host), scalar fallbacks and a persistent thread pool (`NYXO_NUM_THREADS`
  unset -> 8 threads on this host).
- Python tokenization is a pure-Python UTF-8 byte-list round trip because no
  external tokenizer library is installed offline; Python JSON uses the CPython
  stdlib C `json` module.
- Model, training and agent rows are NYXO-only: no PyTorch/transformers/FAISS/
  hnswlib/llama.cpp runtime is installed in the offline environment, so no
  cross-framework comparison is claimed and those rows are never counted as
  wins.
- GPU execution is real OpenCL 1.1 on the discovered GPU device (NVIDIA
  GeForce GT 730 via the dynamically loaded OpenCL runtime; the OpenCL CPU
  device is explicitly excluded). CUDA is probed through the driver API but no
  CUDA kernels are compiled, so CUDA requests fail explicitly. Every GPU row is
  device-event-timed and verified against the native CPU kernel; host e2e time
  is reported separately. GPU numbers never appear in CPU rows and CPU results
  are never labelled as GPU.
- GPU rows with a `cpu_counterpart` (GEMM, softmax, LayerNorm, attention) are
  compared against the identically shaped NYXO CPU rows in `gpu_vs_cpu_nyxo`;
  this is an internal NYXO-GPU vs NYXO-CPU comparison, not a win/loss against
  an external framework.
