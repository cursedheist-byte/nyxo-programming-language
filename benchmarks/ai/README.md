# benchmarks/ai

Permanent AI benchmark suite for NYXO's native AI stack.

## Layout

- `harness/` - Rust benchmark binary (`nyx_ai_bench`) that links the workspace
  crates (`nyx_tensor`, `nyx_autograd`, `nyx_nn`, `nyx_agents`, `nyx_json`,
  `nyx_aig`) directly. It has no network access, no external dependencies and
  never downloads data; inputs are generated deterministically.
- `python_baseline.py` - Python/NumPy (OpenBLAS) baseline reproducing the exact
  same deterministic inputs, weights, float32 precision, shapes, warmup and
  iteration counts for CPU kernels, the transformer block, byte-level
  tokenization, stdlib `json` and brute-force vector search.
- `compare_results.py` - merges three independent runs per harness (median),
  verifies numerical equivalence (output fingerprints, top-1 search ids,
  byte counts), and writes `results/comparison.{md,json}`.
- `results/` - measured outputs: `nyxo_ai_bench.json`, `python_numpy_bench.json`
  (medians), `comparison.md`, `comparison.json`, and `raw/run{1..3}_*.json`.
- `RESULTS.md` - measured results, environment, methodology and honest
  interpretation for this host. No GPU results are present because the CUDA
  backend is not compiled in this build and no CUDA toolkit is installed.

## Reproduce

```powershell
# NYXO harness (release, offline)
cargo build --release --offline -p nyx_ai_bench
# binary location follows .cargo/config.toml target-dir/triple, on this host:
# E:\nyxo-target\x86_64-pc-windows-gnu\release\nyx_ai_bench.exe

# Three independent runs (median is used)
foreach ($i in 1..3) {
  & "E:/nyxo-target/x86_64-pc-windows-gnu/release/nyx_ai_bench.exe" `
      --out "benchmarks/ai/results/raw/run${i}_nyxo.json"
}

# Python baseline (requires NumPy; OpenBLAS thread count fixed for comparability)
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '8'
$env:OMP_NUM_THREADS = '8'
foreach ($i in 1..3) {
  python benchmarks/ai/python_baseline.py `
      --out "benchmarks/ai/results/raw/run${i}_python.json"
}

# Aggregate medians, verify outputs, write comparison tables
python benchmarks/ai/compare_results.py
```

Single-section runs of the Rust harness are available with
`--only numeric`, `--only models` or `--only agents`.

## Sections

- **numeric**: f32 matmul 512x512, batched matmul 8x128x128, softmax 256x1024,
  LayerNorm 256x512, embedding gather 8192x256 with 128x64 indices, attention
  core B=4/H=4/S=128/D=64, MLP 128x512->2048->512, full pre-norm transformer
  block B=2/S=128/D=256/H=4/FF=1024, byte-level tokenizer encode+decode
  (240,000 bytes).
- **models**: `nyx_nn::CausalLM` (295,552 parameters, 2 layers, D=128, 4 query
  heads, 2 KV heads, FF=256, vocab 512, max_seq_len 64, RoPE, RMSNorm, tied
  embeddings) under `no_grad`: full forward B=1x32 and B=4x32; KV-cache decode
  (24 single-token steps after 4-token prefill); greedy generation with
  first-token latency, decode tokens/s and end-to-end tokens/s; prompt prefill
  scaling T=8/32/64; single decode-step latency at cached context 8/32/60.
- **agents**: `nyx_json` stringify+parse round trip (512 nested objects,
  71,967 bytes), `ToolRegistry` dispatch (single-threaded and 8-thread
  concurrent), in-process streaming Agent via `MockProvider`, 9-step workflow
  with an 8-way parallel fan-out, `VectorIndex` cosine search (2048x128, top-10,
  unfiltered and metadata-filtered), `Retriever` hashing-embedding search and
  context construction (96 docs -> 480 chunks, dim 256).

## Fairness notes

- Both harnesses use the same deterministic generator (exact binary fractions),
  float32 inputs/outputs, shapes, warmup and iteration counts. Outputs are
  summarized as `(numel, first, sum, abs_sum)` with sums in float64 and compared
  with a tolerance of `2e-4 * max(1, |a|, |b|) + 1e-5`; all matched rows pass.
- NumPy uses OpenBLAS 0.3.34 (dynamic architecture, Haswell build) with
  `OPENBLAS_NUM_THREADS=8`; the NYXO Rust engine uses its runtime-selected AVX1
  kernels and `available_parallelism()` = 8 threads on this host. This compares
  against an optimized established CPU tensor backend, not just language syntax.
- Python tokenization is a pure-Python UTF-8 byte-list round trip because no
  external tokenizer library is installed offline; Python JSON uses the CPython
  stdlib `json` module.
- Model-level numbers are NYXO-only: no PyTorch/transformers runtime is
  installed in the offline environment, so no Python model comparison is
  claimed. Do not compare the model tables to PyTorch numbers from other hosts.
- GPU is unavailable and untested on this host (explicit `CudaProbe` reports
  unavailable). CPU results are never labelled as GPU.
