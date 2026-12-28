# ADR-0025: AI Performance Mission 3 - native fast paths and Protocol 3.0

- **Status:** Accepted (implementation record). Supersedes Protocol 2.5 for new
  measurements only via Protocol 3.0 (`benchmarks/ai/benchmark_protocol_m3.json`,
  `benchmarks/ai/AI_BENCHMARK_PROTOCOL_3.md`); historical Protocol 2.5 files,
  raw data, manifest and `NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md` remain
  byte-for-byte unchanged.
- **Date:** 2026-12-29
- **Deciders:** NYXO AI performance program (Mission 3, Operation Dominance)
- **Related:** [ADR-0011](0011-ai-hardware-backend.md),
  [ADR-0012](0012-native-ai-stack.md),
  [ADR-0013](0013-ai-graph-optimization-and-benchmarks.md),
  [ADR-0014](0014-nyxo-gpu-backend.md),
  [ADR-0016](0016-inference-quantization-interop.md),
  [ADR-0017](0017-training-engine-hardening.md),
  [ADR-0018](0018-agent-transport-streaming-ann-hardening.md),
  [ADR-0019](0019-omniversal-fast-paths-and-multimodal.md),
  [ADR-0020](0020-nyx-data-columnar-engine.md).

## Context

Protocol 2.5 measured 75 rows: 38 matched rows against external references
(13 wins, 24 losses, 1 close comparison) and 37 NYXO-only rows (25 CPU-only
rows, 12 OpenCL GPU rows). The mission was to remove the performance gap
without changing workloads, loosening tolerances, fabricating wins or
attributing external-library speed to NYXO.

Root causes found by inspection and profiling on the reference host:

1. **CPU tensor kernels:** the GEMM path repacked only at call boundaries with
   no cached packed-B, scalar fallbacks dominated small/irregular shapes, and
   f32 elementwise/normalisation/embedding/attention paths allocated and
   recomputed more than necessary. Shared-host variance also needed stronger
   statistics.
2. **Autograd and training:** backward ops rebuilt intermediates and AdamW
   updated parameters element-by-element through generic tensor indexing.
3. **Inference engine:** `CausalLM` rebuilt an execution engine on every call;
   the engine recomputed attention/MLP without reusable scratch buffers and
   copied f32 weights per forward; quantized inference repacked weights per
   call instead of caching the packed panel layout.
4. **Agents:** every `Agent::new` constructed and cloned a full default
   compute-tool registry even when the caller replaced it; mock providers
   cloned every request (including tool schemas) into a request log; built-in
   tool schemas were rebuilt on each registry creation; streaming allocated a
   temporary chunk vector.
5. **Media:** PNG decode used a bit-by-bit inflate with per-row allocations,
   audio log-mel used an unoptimised FFT, and image resize/decode lacked
   fast contiguous paths.
6. **Columnar data:** `nyx_data` was single-threaded, sorted through generic
   comparators and used generic row gathers; joins and filters could use typed
   column views, cached masks, an identity hash fast path and a bounded
   persistent worker pool for large value copies.
7. **Protocol gaps:** 25 CPU rows and 12 GPU rows had no external baseline,
   per-run repetitions were often < 30, statistics lacked ratio CIs and the
   old harness had no independent auditor.

## Decision

### 1. Native fast paths (all inside existing NYXO crates, no new dependencies)

- **`nyx_tensor` (`cpu.rs`, `ops.rs`, `nn_ops.rs`, `lib.rs`):**
  bounded persistent work-sharing thread pool; blocked/transposed B-panel
  packing with a size/entry-capped packed-B cache (16 entries / 64 MiB cap,
  16 KiB minimum) and an A-transposed packed GEMM entry point; blocked f32
  transpose and gather; fused f32 binary/scalar/relu/relu-backward and
  fast-exp/GELU helpers; in-place f32 scratch paths; storage-offset and
  shared-storage queries and `as_f32_slice_mut` for zero-copy views. AVX1 and
  scalar fallbacks remain numerically consistent with the existing paths.
- **`nyx_autograd` (`ops.rs`):** backward implementations call the fused f32
  kernels and avoid redundant contiguous copies when inputs are already
  contiguous/f32; no change to autograd semantics or gradient dtypes.
- **`nyx_nn` (`optim.rs`, `infer.rs`, `quant.rs`, `transformer.rs`):**
  fused/vectorised AdamW update; `CausalLM` keeps a weight-fingerprint-checked
  cached fast `CausalLMEngine` (`FastPathCache`) and falls back to the
  general path when weights/configuration change; `FastF32Model` holds packed
  weight panels, precomputed norm/activation helpers and reusable `FastScratch`
  buffers while preserving the public engine API and KV-cache semantics;
  `QuantPackedCache` caches packed INT8/INT4 panels per quantized weight and
  exposes `packed_cache_bytes`/`total_memory_bytes` (test updated for the new
  field).
- **`nyx_agents` (`agent.rs`, `provider.rs`, `tools.rs`):**
  `Agent::new_with_tools` accepts a caller-owned `Arc<ToolRegistry>` so callers
  can share an explicit registry without building the default compute tools;
  `Agent::new` keeps its previous behaviour; `MockProvider` gains
  `with_request_log(bool)` / `without_request_log()` (default recording
  unchanged); built-in calculator/JSON-query specs are cached with
  `OnceLock`; streaming walks chunks in place.
- **`nyx_media` (`inflate.rs`, `image.rs`, `audio.rs`):**
  fast zlib/DEFLATE decoder with 16-bit CRC tables, parallel Adler-32 for
  large blocks, 10-bit Huffman lookup with slow-path fallback and stored-block
  fast copy; PNG unfilter/row fast paths; typed complex/real FFT plans and
  reusable buffers for log-mel. Encoding/decoding output is unchanged
  bit-for-bit for existing fixtures.
- **`nyx_data` (`column.rs`, `table.rs`, `pool.rs`, `lib.rs`):**
  typed column views, cached predicate masks and `take_u32` gathers, identity
  hash for integer joins, typed sort views, and a bounded persistent worker
  pool (`NYXO_NUM_THREADS` respected) used for large deterministic gathers;
  results remain bit-identical to the serial paths (verified by tests and
  data-row fingerprints).

### 2. Protocol 3.0 and benchmark infrastructure

- New immutable-protocol artifacts: `benchmark_protocol_m3.json` (75 rows,
  63 matched = 38 carried-over + 25 new external manual references, 12 GPU
  `reference_available=false`), `AI_BENCHMARK_PROTOCOL_3.md`, 4-block ABBA
  campaign runner `run_campaign_m3.py`, independent comparator/auditor
  `compare_results_m3.py`, `results/raw_m3/`, `comparison_m3.{json,md}`,
  `methodology_audit_m3.json`, `mission3_manifest.json` and
  `MISSION_3_SCORECARD.md`.
- 25 new matched rows use executable NumPy/stdlib references authored in
  `python_m3_training.py` / `python_m3_agents.py` (explicitly not
  PyTorch/TensorFlow/JAX/PEFT/FAISS/hnswlib/LangChain/LangGraph because those
  frameworks are absent offline). Each row has a protocol validation object
  enforced by the auditor.
- Statistics: pooled medians over 4 blocks (≥30 reps/run, ≥120 pooled per
  side; cold OpenCL context 1/run), seeded bootstrap 95% CI for `S`,
  Mann-Whitney U at α = 0.01 as primary test, Welch diagnostic, strict
  WIN/LOSS requiring S outside 1, CI excluding 1 and p < 0.01; otherwise TIE.
- Phase separation and supplementary timings (model load cold/warm, prefill,
  TTFT, decode, training forward/backward/optimizer, samples/s, GPU
  event-vs-e2e and last-stage kernel time) are collected and validated
  separately, never used for headline classification.
- Harness fixes: `describe_samples` returns `(0, 0, "none_n1")` for n<2 like
  Python; GPU reduction last-stage median uses the sorted/statistics helper.

## Consequences

- All 63 matched rows are measured against executable external/manual
  references with strict correctness validation; 12 OpenCL GPU rows remain
  NYXO-only (no CUDA, no external GPU reference on the host) and are never
  counted as wins or losses.
- Final measured classification, per-row ratios/CIs and phase tables are in
  `benchmarks/ai/results/comparison_m3.json` / `.md`,
  `benchmarks/ai/MISSION_3_SCORECARD.md`, `benchmarks/ai/mission3_manifest.json`
  and `docs/ai/NYXO_AI_PERFORMANCE_MISSION_3_REPORT.md`.
- `checkpoint_bytes` and `file_bytes`/`persistence_format` are declared
  informational exclusions from cross-side/cross-block equality because
  serialized formats differ (and NYXO's JSON embeds untimed setup wall-time
  fields, giving 3,552,383–3,552,385 bytes); an audit check still verifies
  they are present, finite and non-negative.
- The shared host, missing AVX2/FMA, missing CUDA/OpenCL SDK and absent Python
  frameworks remain hard limits and are documented rather than worked around.
- `cargo fmt --check` cannot run on the GNU toolchain on this host (rustfmt
  absent); this is reported honestly. All other build/test gates are run.

## Alternatives considered

- **Adding external BLAS/GPU libraries to NYXO:** rejected; would blur
  native-vs-integrated attribution and violate zero-dependency/offline rules.
- **Only documenting losses / adding features:** rejected by mission scope.
- **Tuning tolerances or dropping slow rows:** rejected; all original
  workloads, dims and tolerances are preserved in Protocol 3.0.
- **Reporting uncached quantized/engine timings as wins:** rejected; caches
  are persistent implementation choices within each measured iteration and
  are disclosed; correctness checks validate outputs on every block.

## Revisit criteria

Revisit when AVX2/AVX-512 or a CUDA/OpenCL reference host is available, when
external frameworks (PyTorch, ONNX quantized runtime, FAISS/hnswlib, llama.cpp)
can be installed for stronger baselines, or when the remaining losses/ties
(notably `agent.ann.incremental_update_2048x128` structural graph insertion
vs flat update) can be reworked without changing the workload.
