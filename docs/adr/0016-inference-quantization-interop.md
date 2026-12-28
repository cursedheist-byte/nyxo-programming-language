# ADR-0016: Inference engine, weight-only quantization and Hugging Face / ONNX interop

- **Status:** Accepted (implementation record). Extends ADR-0012 (native AI
  stack) and ADR-0013 (benchmark policy); benchmark protocol 2.1. Does not
  claim FlashAttention, quantized training or full Hugging Face coverage.
- **Date:** 2026-12-28
- **Deciders:** NYXO native AI stack / inference and interoperability programs
- **Related:** [ADR-0011](0011-ai-hardware-backend.md),
  [ADR-0012](0012-native-ai-stack.md),
  [ADR-0013](0013-ai-graph-optimization-and-benchmarks.md),
  [ADR-0014](0014-nyxo-gpu-backend.md),
  [ADR-0015](0015-aot-tensor-compiler.md).

## Context

Before this change, NYXO could train and generate with `nyx_nn::CausalLM`, but:

- every forward pass ran through `Var`/autograd nodes and allocated tape
  entries even in inference, with no dedicated inference path or weight-only
  quantized model;
- attention had no single-pass online-softmax kernel, and GQA/causal semantics
  existed only inside the training module;
- there was no Hugging Face Llama-style `config.json` / state-dict mapping or
  checkpoint reader/writer, and the crate's format tests were round trips of
  NYXO-authored files only;
- model benchmark rows were NYXO-only because PyTorch/transformers/`onnx` were
  not installed offline, even though ONNX Runtime 1.30.0 is available.

The mission requires INT8/INT4, per-tensor/per-channel/group-wise, symmetric
and affine, weight-only quantization; attention and KV-cache work with honest
FlashAttention limits; independently produced malformed format fixtures; and
model rows compared against an external runtime wherever one is available.

## Decision

### 1. Weight-only quantization (`nyx_nn::quant`)

- `QuantBits` (`Int8`, `Int4`) and `QuantGranularity` (`PerTensor`,
  `PerChannel`, `Group(usize)`); `QuantConfig { bits, granularity, symmetric }`
  with constructors `int8_per_channel()`, `int8_affine_per_channel()`,
  `int8_per_tensor()`, `int4_group(g)`, `int4_affine_group(g)` and a stable
  label parser (`int8_per_channel_sym`, `int8_per_tensor_affine`,
  `int4_group32_sym`, ...).
- Quantization is **weight-only**. Activations, biases, outputs, norms,
  embeddings, attention and KV cache stay f32. Linear-layer weights are
  quantized per output row (per-channel/group) or per tensor.
- Symmetric: `scale = max_abs / qmax` (`qmax` = 127 for INT8, 7 for INT4),
  `q = clamp(round_half_away_from_zero(w / scale), qmin, qmax)`; a zero group
  gets `scale = 1`, `q = 0`.
- Affine: `scale = (hi - lo) / (qmax - qmin)`,
  `zero_point = round_half_away(-qmin - lo / scale)` and
  `q = clamp(round_half_away(w / scale + zero_point), qmin, qmax)`, dequantized
  as `(q - zero_point) * scale`; constant weights get `scale = 1` and
  `zero_point = round(lo)` so they round trip.
- INT8 packs one signed byte per value plus f32 scale(s) and optional f32 zero
  point(s) (per-tensor affine: 4 + 1 + 4 bytes per 256 weights in the benchmark
  shape). INT4 packs two two's-complement nibbles per byte (low nibble first)
  plus one f32 scale per group (group 32: 16 bytes packed + 4 bytes scale per
  32 weights). `memory_bytes()`, `original_f32_bytes()` and
  `compression_ratio()` report the real packed footprint.
- `quantized_matmul(x, w, bias)` fuses packed-weight dequantization into the
  matmul: it scans the packed weight, dequantizes on the fly and accumulates
  in f32 in row-major group order. There is no integer-arithmetic GEMM or
  vectorized quantized kernel; this is a scalar dequantize-and-FMA kernel.
- `QuantizedTensor::quantize/dequantize/quantized_matmul` are exposed through
  `nyx_ai.nn` (`QuantConfig`, `quantize`, `dequantize`, `quantized_matmul`).

### 2. Attention kernels (`nyx_nn::attention`)

- `reference_attention(q, k, v, causal, start_pos)` materialises the score
  matrix, applies GQA head mapping (`kv_head = query_head / (Hq / Hkv)`),
  scale `1/sqrt(D)`, optional causal mask (`key_pos <= start_pos + query_pos`),
  softmax and `P @ V`.
- `fused_attention(...)` is a real single-pass CPU online-softmax kernel: one
  pass over keys/values per query row, running max/denominator/accumulator
  rescaling, row-parallel over the persistent thread pool, f32 only.
- It is **explicitly not FlashAttention**: no GPU kernel, no tiling into
  SRAM, no vectorised exp, no backward pass. The benchmark row discloses that
  its Python reference materialises the score matrix.

### 3. Plain-tensor inference engine (`nyx_nn::infer`)

- `CausalLMEngine` (alias `QuantizedCausalLM`) stores f32 embedding/norm/RoPE
  state and `InferLinear` layers whose weight is either f32 or a
  `QuantizedTensor`. `from_causal_lm(model, quantization)` and
  `from_pretrained(dir, quantization)` build it from an existing model or a
  NYXO checkpoint.
- `forward_tokens(&Tensor)` runs a full no-grad forward on plain tensors using
  `fused_attention`; `prefill(ids, &mut cache)`, `forward_cached(ids, &mut
  cache)` and `create_cache()` implement incremental KV-cache decoding;
  `generate_greedy(prompt, max_new_tokens, eos)` performs greedy generation
  with the cache.
- `weight_bytes()` / `f32_weight_bytes()` / `compression_ratio()` count the
  linear layers only (7 matrices, 229,376 of 295,552 parameters for the
  benchmark model); embeddings, tied LM head and norms remain f32, so the
  whole-model ratio is smaller than the linear-only ratio.
- Accuracy impact is measured, not assumed: on the seed-7 benchmark model the
  INT8 per-channel engine differs from the f32 engine by max abs 0.00964 on
  logits and the INT4 group-32 engine by 0.14421; the benchmark protocol
  pre-registers bounds 0.05 and 0.5.
- Runtime surface (`nyx_ai.nn`): `InferenceEngine`/`QuantizedCausalLM`,
  `from_model`, `from_pretrained`, `from_hf_pretrained`, `forward_tokens`,
  `prefill`, `forward_cached`, `generate_greedy`, `create_cache`.

### 4. Hugging Face-compatible config, state dict and checkpoints (`nyx_nn::hf`)

- `ModelConfig::from_hf_json` / `to_hf_json` map the validated Llama/Mistral
  subset that matches NYXO's architecture: RMSNorm pre-norm, RoPE
  (`rope_theta`, no scaling), MHA/GQA with `o_proj`, gated SiLU MLP
  (`gate_proj`/`up_proj`/`down_proj`), tied or untied `lm_head`.
- Unsupported features (MoE, sliding window, RoPE scaling, QK-norm, unsupported
  activations, unknown dtypes, sharded index files, missing/inconsistent
  fields) are rejected explicitly.
- `hf_to_nyxo_state_dict` / `nyxo_to_hf_state_dict` implement the documented
  name map (`model.embed_tokens.weight` -> `token_emb.weight`,
  `model.layers.N.self_attn.{q,k,v,o}_proj.*` -> `blocks.N.attn.*_proj.*`,
  norms, MLP gate/up/down, `model.norm.weight` -> `norm_f.weight`,
  `lm_head.weight`). Conversion is strict: missing or unexpected tensors,
  non-floating tensors, and a tied `lm_head.weight` differing from the
  embedding table are errors. Floating tensors are upcast to f32.
- `CausalLM::save_hf(dir)` writes `config.json` + `model.safetensors` with HF
  names; `CausalLM::load_hf(dir)` validates strictly and loads. Sharded
  checkpoints are rejected.

### 5. Independent fixtures and external validation

- `benchmarks/ai/interop_fixtures.py` generates 101 files from the public
  format specifications using only Python stdlib + NumPy (no third-party
  format packages): valid and malformed Safetensors, GGUF v2/v3, ONNX
  (protobuf wire encoded), Hugging Face BPE-subset `tokenizer.json`, and HF
  Llama-style checkpoint directories (valid, F16, tied, and malformed cases).
  The valid ONNX fixture is also executed with ONNX Runtime as a sanity check.
  `crates/nyx_nn/tests/p4_interop_test.rs` consumes every fixture.
- `benchmarks/ai/onnx_graph.py` hand-encodes an ONNX graph (IR 7, opset 17)
  directly from the exported `model.safetensors` + `config.json`, because the
  PyTorch/transformers/`onnx` Python packages are unavailable offline. ONNX
  Runtime 1.30.0 `CPUExecutionProvider` executes it with dynamic `[B, S]`
  inputs and per-layer `past_k_i`/`past_v_i` KV inputs, giving an independent
  reference for all f32 model rows and greedy generation.
- The ONNX graph uses exact erf GELU while NYXO's GELU uses the A&S 7.1.26
  erf approximation; observed logit fingerprint differences are ~1e-5..1e-4.
  The protocol uses a 2e-4 relative + 1e-5 absolute tolerance for logits
  fingerprints and exact equality for 24 greedy token ids and `finish_reason`.

### 6. Benchmark protocol 2.1

- Domain A gains three quantized matmul rows (INT8 per-channel symmetric, INT8
  per-tensor affine, INT4 group-32 symmetric) and one fused causal GQA
  attention row, all matched against NumPy/OpenBLAS mirrors. Quant rows
  compare NYXO's fused dequantize-inside-the-call kernel against a reference
  that dequantizes once before timing and runs OpenBLAS SGEMM; the rows are
  reported as measured (NYXO loses all three) and the different work is
  disclosed.
- Domain C: the 10 existing f32 model rows switch from NYXO-only to matched
  against ONNX Runtime; `model.engine.*` adds engine forward, decode-step and
  greedy rows matched against the same ORT graph/control flow; two
  `model.quant.*` rows (INT8 per-channel, INT4 group-32) remain NYXO-only
  (`reference_available=false`) with protocol-declared self-checks against the
  NYXO f32 engine (bounds 0.05 / 0.5; `self_verified=true` required).
- `compare_results.py` reads per-row tolerance, checks token ids and
  `finish_reason`, validates self-checks (failing the run if any fails),
  records ORT environment metadata and bumps the manifest to 2.1 (53 rows).

## Consequences

- The native stack now has a tested weight-only quantization path, a
  plain-tensor inference engine with KV cache and greedy decoding, and a
  documented Hugging Face Llama-subset loader/saver. All are exposed through
  `nyx_ai.nn` and exercised by `examples/ai/10_inference_quantization.nyx`
  and the `08_inference_quant` runtime case.
- Measured honestly on the reference host (SPARK 2.1): quantized matmul rows
  lose to the pre-dequantized OpenBLAS reference (S = 0.114 / 0.080 / 0.055);
  the fused causal attention row wins against the materialised reference
  (S = 3.76) but is not a FlashAttention claim; the module-level `CausalLM`
  rows lose to ORT (S = 0.17..0.30); the plain-tensor engine rows are close or
  faster (`engine.forward` S = 0.64, `engine.decode_step.ctx32` S = 1.18,
  `engine.generate` S = 1.20) while using the same weights. All matched rows
  verify numerically or by exact token equality.
- No external quantized runtime (ONNX Runtime quantized kernels, PyTorch,
  llama.cpp) was executed for the quantized model rows; they are self-checked
  and never counted as wins or losses.
- HF tokenizer `tokenizer.json` support is a ByteLevel BPE subset reader/writer
  (now independently validated by fixtures) rather than full Hugging Face
  tokenizer coverage: normalizers, post-processors, `byte_fallback`, SentencePiece
  and sharded checkpoints remain unsupported.
- Quantization is inference-only weight-only; there is no quantized training,
  no activation quantization and no integer-arithmetic GEMM.

## Alternatives considered

- **Post-training dynamic activation quantization** — larger accuracy risk
  and no external quantized runtime to verify against; deferred.
- **Using `onnx` Python package to export the graph** — not installed offline;
  the hand-written protobuf encoder is validated by ONNX Runtime execution and
  fingerprint agreement with NYXO.
- **Claiming FlashAttention** — rejected: the CPU online-softmax kernel is
  real and tested, but has no tiling/SRAM/vectorised-exp/backward; protocol
  notes state "not FlashAttention".
- **Silently rounding or clipping unsupported HF configs** — rejected; every
  unsupported feature or malformed asset is an explicit error.

## Revisit criteria

- Revisit when an external quantized runtime (ORT quantized ops, llama.cpp)
  or a real Hugging Face checkpoint/tokenizer is available to cross-validate.
- Add integer-arithmetic or SIMD quantized GEMM kernels and re-benchmark;
  current scalar fused kernel is disclosed as slower.
- Extend HF coverage only with tests: sharded checkpoints, additional
  architectures, rope scaling, and a fuller tokenizer JSON implementation.
- GPU fused attention or quantized GPU kernels require new ADR evidence.
