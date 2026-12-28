# ADR-0019: Omniversal P7/P8 - fast JSON/tokenizer/vector/quantized matmul paths and dependency-free multimodal preprocessing (`nyx_media`)

- **Status:** Accepted (implementation record). Extends ADR-0012 (native AI
  stack), ADR-0013 (benchmark policy) and ADR-0016 (quantization). Benchmark
  protocol 2.4. Does not claim FlashAttention, GPU acceleration of media
  kernels, JPEG/WebP/Opus support, or parity with Pillow/libpng/zlib on every
  media row (three of four media rows are honest losses).
- **Date:** 2026-12-28
- **Deciders:** NYXO native AI stack / Omniversal program
- **Related:** [ADR-0012](0012-native-ai-stack.md),
  [ADR-0013](0013-ai-graph-optimization-and-benchmarks.md),
  [ADR-0014](0014-nyxo-gpu-backend.md),
  [ADR-0016](0016-inference-quantization-interop.md),
  [ADR-0018](0018-agent-transport-streaming-ann-hardening.md).

## Context

Protocol 2.3 measured four Python-side rows where NYXO was far behind CPython
or NumPy/OpenBLAS: the byte-level tokenizer (S = 0.008), JSON round trip
(S = 0.056), exact vector top-k (S = 0.155; filtered S = 0.379) and the fused
packed-weight quantized matmul (S = 0.117 / 0.082 / 0.054). The AI stack also
had no image or audio preprocessing at all, so multimodal input could not be
prepared without an external framework.

## Decision

1. **JSON parser/serializer (`nyx_json`)** - keep strict-parser semantics
   (i64/float classification, duplicate keys last-wins at first position,
   MAX_DEPTH=128, lone-surrogate rejection) while adding bulk string scanning
   with a single UTF-8 validation pass, an iterative escape/surrogate decoder,
   an integer fast path with overflow fallback to f64 and a direct i64 writer.
   Regression tests in `crates/nyx_json/tests/json_edge_test.rs` assert exact
   equivalence with the previous behaviour on edge inputs.
2. **Byte-level tokenizer (`nyx_nn::tokenizer`)** - zero-merge byte-level
   encode maps source bytes directly through a cached byte-to-id table (no
   pre-tokenisation or per-byte string allocation); decode buffers bytes and
   inverts the table in O(1). The BPE/HF `tokenizer.json` subset semantics and
   `added_tokens` are unchanged; `tokenizer_test.rs` covers fast-path,
   round-trip and malformed inputs.
3. **Vector top-k (`nyx_agents::vector`)** - bounded worst-first binary heap
   keeps only `k` hits with `(score desc, id asc)` tie-break and uses an AVX1
   f64 dot kernel when `dim >= 16` (scalar tail preserved). Verified against a
   brute-force reference in `rag_test.rs`; `to_json`/`from_json`/`save`/`load`
   persistence is unchanged.
4. **Quantized matmul (`nyx_nn::quant`)** - hybrid kernel: batches with
   `M >= 8`, `N >= 16`, `K >= 16` dequantise the weight once per full
   16-column panel into panel-major scratch panels consumed by the native AVX1
   4x16 GEMM microkernels (`nyx_tensor::cpu::gemm_f32_packed_panels`, 16-row
   task bands on the persistent thread pool); smaller batches and column tails
   accumulate directly from packed weights without materialising f32 rows.
   No row-major f32 weight copy is created. Dequantisation error and outputs
   are unchanged within f32 rounding; packed-panel parity tests cover odd
   `M/N/K` shapes.
5. **New crate `nyx_media`** - dependency-free (depends only on `nyx_tensor`
   and `std`):
   - images: PNG decode (8-bit truecolour/greyscale/alpha/palette with tRNS,
     1/2/4/8-bit greyscale and palette; CRC-32 per chunk, Adler-32 check, full
     DEFLATE stored/fixed/dynamic Huffman; explicit `Unsupported` errors for
     16-bit, Adam7 and non-PNG codecs), PNG encode (filter-0 scanlines,
     stored-block zlib, CRC-32 chunks), BMP 24/32 BI_RGB, PPM/PGM maxval 255;
     `resize_nearest`, `resize_bilinear` (half-pixel centres, clamp-to-edge,
     round half away from zero), `center_crop`, `to_rgb`, `to_grayscale`,
     `to_tensor` `[C,H,W]` in `[0,1]`, `to_tensor_normalized`, `patchify`, and
     `images_to_tensor` for stacking;
   - audio: WAV decode for PCM 8/16/24/32-bit, IEEE float32/64 and
     WAVE_FORMAT_EXTENSIBLE (PCM/float subformats), PCM16 encode, `to_mono`,
     `resample_linear`; radix-2 FFT, symmetric Hann window, power STFT, HTK
     mel filterbank, `log_mel_spectrogram` with `ln(max(E,1e-10))`, and
     orthonormal DCT-II (`dct_ii`) for MFCCs.
   All APIs validate sizes/checksums and return `MediaError` rather than
   approximating unsupported inputs.

## Consequences

- Protocol 2.4 adds four matched `media.*` rows (Domain D): PNG decode vs
  Pillow 12.3.0 (exact-byte fingerprint), bilinear resize vs a NumPy mirror of
  the identical formula (exact-byte), 10 s 16 kHz log-mel vs NumPy float64
  rfft (rel 1e-3 + abs 1e-2 tolerance for f32-vs-f64 rounding) and PNG encode
  vs NumPy + `zlib.compress(raw, 0)` (rel 1e-3 tolerance for stored-block
  boundaries; both outputs are valid PNGs of identical length on the fixture).
- Measured 3-run pooled protocol 2.4: quantized matmul losses shrink from
  S = 0.117/0.082/0.054 to 0.634/0.675/0.600 (still losses against OpenBLAS on
  pre-dequantized weights); tokenizer, JSON, vector and filtered vector rows
  become wins (S = 1.214, 1.648, 1.931, 1.107); media resize wins (S = 3.699)
  while PNG decode (S = 0.301), log-mel (S = 0.309) and PNG encode
  (S = 0.387) are reported losses to Pillow/zlib/NumPy.
- `nyx_media` is Rust API only (no `nyx_ai` runtime binding yet); formats are
  a documented subset; media kernels are single-threaded CPU code.

## Alternatives considered

- Linking system libpng/zlib or adding crates from the offline registry:
  rejected to keep the native stack zero-new-dependency and auditable;
  performance is reported honestly instead.
- Approximating 16-bit PNG as 8-bit: rejected (explicit `Unsupported`).
- Building a full JPEG/MP3 stack or GPU image kernels at this milestone:
  deferred; format and backend boundaries are explicit.

## References

- `crates/nyx_json`, `crates/nyx_nn/src/{quant,tokenizer}.rs`,
  `crates/nyx_agents/src/vector.rs`, `crates/nyx_media`,
  `benchmarks/ai/media_fixtures.py`, `benchmarks/ai/benchmark_protocol.json`
  (2.4), `benchmarks/ai/results/comparison.md`, `docs/ai/STATUS.md`.
