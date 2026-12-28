# Model and tensor interoperability

All format code lives in `crates/nyx_nn/src/formats/` (tokenizer JSON in
`tokenizer.rs`, Hugging Face mapping in `hf.rs`) and is re-exported to NYXO as
`nyx_ai.formats` and `nyx_ai.nn`. Every reader validates magic/version, header
bounds, shapes, dtypes, duplicate/overlapping offsets and payload sizes before
producing tensors, rejecting malformed input with explicit errors rather than
partial reads.

External validation performed on the reference host:

- ONNX Runtime 1.30.0 (`CPUExecutionProvider`) is installed and was used (a) to
  execute an independently encoded ONNX fixture and (b) as the external model
  reference for the 13 matched `model.*` / `model.engine.*` benchmark rows on a
  CausalLM ONNX graph hand-encoded by `benchmarks/ai/onnx_graph.py` from the
  exported `config.json` + `model.safetensors`.
- `crates/nyx_nn/tests/fixtures/p4/` contains 101 independently produced files
  from `benchmarks/ai/interop_fixtures.py` (Python standard library + NumPy
  only; no `safetensors`, `onnx`, `gguf`, `tokenizers` or `transformers`
  package is imported), including malformed inputs for every format, and
  expected outputs from independent implementations (raw protobuf/model math /
  BPE / NumPy Llama forward). `p4_interop_test.rs` consumes all of them.
- **Still not validated:** the Python `safetensors` package, `gguf` package,
  llama.cpp, Hugging Face `transformers` / `tokenizers`, SentencePiece and
  sharded multi-file checkpoints are not installed; no real third-party
  production model checkpoint or tokenizer was loaded. NYXO's own ONNX
  executor does not load the benchmark CausalLM ONNX graph (it remains a
  validated subset executor).

## Safetensors

- **Status:** read/write; `formats_test.rs`, `p4_interop_test.rs`, example 08.
- **Implementation:** 8-byte little-endian JSON header length, JSON header
  mapping tensor names to `{dtype, shape, data_offsets}` with optional
  `__metadata__` string map, followed by the raw little-endian data section.
- **Dtypes:** `F64`, `F32`, `F16`, `BF16`, `I64`, `I32`, `I16`, `I8`, `U8`,
  `BOOL`, `U32` where representable. Unknown dtype strings are rejected.
- **Validation:** duplicate names, overlapping/reversed/out-of-order offsets,
  offset/length mismatch with shape and itemsize, header-size limits,
  non-object/non-string metadata, missing data section and trailing bytes are
  rejected. `save_file`/`load_file` write/read whole files; `to_bytes`/
  `from_bytes` work in memory.
- **Independent evidence:** `safetensors/valid.safetensors` (F32/I64/F16/BOOL
  + metadata) loads bit-exactly; 12 malformed files are rejected; the exported
  benchmark checkpoint (`results/model_export/model.safetensors`, 17 tensors,
  1,183,832 bytes) is decoded by the independent reader in `onnx_graph.py` and
  fed to ONNX Runtime.
- Not supported: sharded index files (`.safetensors.index.json`).

## GGUF

- **Status:** partial; validated GGUF v3 subset (`gguf.rs`, `formats_test.rs`,
  `p4_interop_test.rs`, example 08).
- **Supported:** magic `GGUF`, version 3 only (version 2 is explicitly
  rejected), metadata value types (u8..u64, i8..i64, f32, f64, bool, string,
  arrays), `general.alignment` (default 32), tensor infos with GGML dimension
  order (`ne[0]` fastest), F32/F16/BF16 read/write, and Q8_0 (type 8)
  dequantisation to F32 (`dequantize_q8_0`) plus `quantize_q8_0` for
  32-element blocks (1 f32 scale + 32 i8 values).
- **Rejected explicitly:** every other GGML quantisation type (Q4_0, Q4_K,
  Q6_K, IQ*, etc.), bad magic/version, zero dimensions, duplicate metadata
  keys/tensor names, wrong scalar types, invalid UTF-8, bad alignment,
  misaligned/overlapping offsets, truncated payloads and bad Q8_0 block
  lengths.
- **Independent evidence:** valid fixtures with mixed metadata types, 64-byte
  alignment and F16/Q8_0 tensors load with expected bytes; `v2.gguf` and 14
  malformed files are rejected.
- **Not supported:** architecture-specific execution/loading (llama.cpp
  graphs), sharded multi-file GGUF, and writing Q8_0 directly as a file tensor
  type via the high-level builder.

## ONNX

### NYXO's own reader/writer/executor

- **Status:** partial protobuf reader/writer and in-process executor for a
  validated operator subset (`onnx.rs`, `formats_test.rs`, example 08).
- **Model schema:** focused subset of ONNX `ModelProto`/`GraphProto` (IR
  version, opset import, graph inputs/outputs, initializers, nodes with
  string/ints/floats/tensors attributes). Wire format is standard protobuf.
- **Operators (`SUPPORTED_OPS`):** `MatMul`, `Gemm`, `Add`, `Sub`, `Mul`,
  `Div`, `Relu`, `Sigmoid`, `Tanh`, `Softmax`, `Reshape`, `Transpose`,
  `Constant`. Dtypes `F32`, `F64`, `I32`, `I64`, `Bool`.
- **Builder:** `OnnxModel::mlp(input, input_dim, layers, activations)` exports
  an MLP; arbitrary models can be assembled from `OnnxNode` + `OnnxModel`.
  `validate()` checks op support, names, cycles and initializer shapes;
  `execute(feeds)` runs with `nyx_tensor`.
- **Rejected explicitly:** unsupported ops/attributes/element types/IR
  versions/opsets, missing inputs or outputs, duplicate outputs, dynamic/zero
  shapes, truncated raw payloads, external data, control flow.
- **Independent evidence:** `onnx/valid_mlp.onnx` (Gemm+Relu+Gemm+Sigmoid,
  hand-encoded protobuf) executes to the independent expected values and is
  also accepted by ONNX Runtime; 11 malformed files are rejected.
- **Not supported:** opset > 13 features, quantised ops, dynamic shapes,
  arbitrary PyTorch-exported graphs, ONNX Runtime execution inside NYXO.

### ONNX Runtime model reference (`benchmarks/ai/onnx_graph.py`)

- Hand-encodes a causal-LM ONNX graph (IR 7, opset 17) directly from the
  Safetensors checkpoint exported by `nyx_ai_bench --export-model`:
  dynamic `[B, S]` `input_ids` and scalar `past_len`, per-layer `past_k_i` /
  `past_v_i` inputs, `logits [B, S, V]` and `present_k_i` / `present_v_i`
  outputs. Ops: Gather, MatMul, Add, Sub, Mul, Div, Sqrt, ReduceMean, Concat,
  Slice, Reshape, Transpose, Softmax, Erf, Cast, Shape, Range, Squeeze,
  Unsqueeze, Identity.
- `OnnxCausalLM` in the same file runs ONNX Runtime 1.30.0
  `CPUExecutionProvider` with `forward`, `prefill_last`, `decode_last`,
  `generate_greedy` and `prompt_byte_ids`; `python_baseline.py --only models`
  exercises it. The protocol checks 10 f32 logits-fingerprint rows, greedy
  token equality and 3 `model.engine.*` rows against it.
- This graph is a **benchmark reference**, not a file NYXO's ONNX reader can
  load. It is built from NYXO's exported Safetensors weights (an independent
  Python reader + protobuf encoder), so weights, inputs and greedy control flow
  are identical; NYXO's GELU uses the A&S 7.1.26 erf approximation while ORT
  uses exact erf, hence logit differences ~1e-5..1e-4 within the 2e-4
  relative + 1e-5 absolute tolerance.

## Tokenizer JSON

- **Status:** partial — Hugging Face `tokenizer.json` ByteLevel BPE subset
  (`Tokenizer::to_json/save/load/from_json_str`), tokenizer tests,
  `p4_interop_test.rs`, examples 04/08.
- **Format written:** `version` `"1.0"`, `model` (`type: "BPE"`, `vocab`,
  `merges` as `"a b"` strings, `unk_token: null`), `added_tokens` (id,
  content, special flags), `pre_tokenizer`/`decoder` `ByteLevel`,
  `normalizer`/`post_processor`/`truncation`/`padding` null, plus optional
  `nyxo_eos_token_id`/`nyxo_bos_token_id`/`nyxo_pad_token_id` hints.
  Dynamically added special tokens are persisted in `added_tokens`.
- **Loaded:** version `1.x`, BPE model with contiguous vocabulary ids `0..N`,
  merges, added tokens consistent with the vocabulary, ByteLevel pre-tokenizer
  or omitted, `byte_fallback` absent/false.
- **Rejected explicitly:** non-null normalizer or post-processor, non-ByteLevel
  pre-tokenizer, non-BPE model types, `byte_fallback=true`, non-contiguous or
  duplicate ids, malformed merges, out-of-range/inconsistent added tokens,
  unsupported versions.
- **Independent evidence:** `tokenizer/valid.json` (GPT-2 byte-level alphabet
  + 9 merges, independent BPE implementation) encodes/decodes as expected; 15
  malformed files are rejected.
- **Not supported:** normalizers, post-processors, Unigram/WordPiece,
  SentencePiece, tiktoken, non-ByteLevel pre-tokenizers, full Hugging Face
  `tokenizer.json` feature set.

## Hugging Face-compatible assets (`nyx_nn::hf`)

- **Status:** partial — validated Llama/Mistral-style subset for `CausalLM`;
  `hf.rs`, `p4_test.rs`, `p4_interop_test.rs`, `10_inference_quantization.nyx`,
  example 08.
- **Config:** `ModelConfig::from_hf_json` / `to_hf_json` map `vocab_size`,
  `hidden_size`, `intermediate_size`, `num_hidden_layers`,
  `num_attention_heads`, `num_key_value_heads` (defaults to attention heads),
  `max_position_embeddings`, `rms_norm_eps`, `rope_theta`, `hidden_act`
  (must be `silu`), `tie_word_embeddings` (tied or untied supported),
  `torch_dtype` (floating upcast to f32) and `model_type`/`architectures`.
- **Required architecture:** pre-norm RMSNorm, RoPE without scaling, MHA/GQA,
  gated SiLU MLP, no attention bias unless declared. Rejected explicitly: MoE
  / expert fields, sliding-window attention, RoPE scaling, QK-norm, non-SwiGLU
  activations, unsupported `model_type`, sharded index files, inconsistent or
  missing fields, quantised checkpoints.
- **Weight names:** `model.embed_tokens.weight` -> `token_emb.weight`;
  `model.layers.N.self_attn.{q,k,v,o}_proj.{weight,bias}` ->
  `blocks.N.attn.{q,k,v,o}_proj.{weight,bias}`;
  `model.layers.N.input_layernorm.weight` -> `blocks.N.norm1.weight`;
  `model.layers.N.post_attention_layernorm.weight` -> `blocks.N.norm2.weight`;
  `model.layers.N.mlp.{gate,up,down}_proj.weight` ->
  `blocks.N.mlp.{gate,up,down}.weight`; `model.norm.weight` ->
  `norm_f.weight`; `lm_head.weight` -> `lm_head.weight`.
- **Strictness:** `hf_to_nyxo_state_dict` rejects missing keys, unexpected
  keys, non-floating tensors, and a tied `lm_head.weight` differing from
  `model.embed_tokens.weight`; `nyxo_to_hf_state_dict` rejects missing/extra
  keys. Floating tensors are converted to f32.
- **Checkpoints:** `CausalLM::save_hf(dir)` writes HF-style `config.json` +
  `model.safetensors` (HF names); `CausalLM::load_hf(dir)` validates strictly
  and loads. `InferenceEngine::from_hf_pretrained(dir, quant)` loads an HF
  directory and optionally quantizes linear weights.
- **Independent evidence:** `hf/valid_dir` (tiny 2-layer Llama: RMSNorm, RoPE
  rotate_half, GQA, SwiGLU, tied embeddings) loads and matches independent
  NumPy-forward logits and greedy tokens; `valid_f16_dir` (F16 upcast),
  `valid_no_lm_head_dir` (tied without lm_head) load; tied-mismatch, missing
  tensor, unexpected tensor, non-float tensor, sharded directories and 18
  malformed config files are rejected.
- **Not supported:** real production checkpoints (not available offline),
  sharded weights, tokenizer resolution from `tokenizer.json` inside a model
  directory, architectures beyond the documented Llama/Mistral subset.

## State-dict and checkpoint formats

- `Parameter`/module `state_dict()` returns named tensors; `CausalLM.save(dir)`
  stores NYXO config JSON + Safetensors weights; `CausalLM.save_hf(dir)` /
  `load_hf(dir)` use HF Llama names. `Trainer` checkpoints contain
  `model.safetensors`, `optimizer.safetensors`, `train_config.json` and
  `train_state.json` (trainer counters plus `dropout_state` seed/counter
  pairs, decimal strings; ADR-0017).

## Validation summary

| Format | Read | Write | Execute | External/independent validation |
|---|---|---|---|---|
| Safetensors | yes (supported dtypes, metadata) | yes | n/a | 1 valid + 12 malformed independent fixtures; export consumed by independent reader + ORT benchmark; `safetensors` package absent |
| GGUF v3 | F32/F16/BF16, Q8_0 dequant | F32/F16/BF16 + Q8_0 quantizer | n/a | valid (mixed metadata, align64, Q8_0) + v2 rejected + 14 malformed independent fixtures; llama.cpp absent |
| ONNX (own) | subset ops | subset ops + MLP builder | yes (subset) | 1 valid independent fixture executed in NYXO and ONNX Runtime; 11 malformed rejected |
| ONNX Runtime model reference | n/a | `onnx_graph.py` hand-encoded CausalLM graph | ORT 1.30.0 CPU | 13 matched model rows + greedy tokens verified vs NYXO |
| Tokenizer JSON | HF BPE subset | HF BPE subset | encode/decode | 1 valid independent fixture + 15 malformed; no `tokenizers` package |
| HF assets | Llama subset (`config.json` + `model.safetensors`) | same | load into `CausalLM` / `InferenceEngine` | 3 valid + 5 invalid dirs + 18 malformed configs, vs independent NumPy forward; no real HF checkpoint |
