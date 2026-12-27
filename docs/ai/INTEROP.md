# Model and tensor interoperability

All format code lives in `crates/nyx_nn/src/formats/` (plus tokenizer JSON in
`tokenizer.rs`) and is re-exported to NYXO as `nyx_ai.formats` and
`nyx_ai.nn.Tokenizer`. Every reader validates magic/version, header bounds,
shapes, dtypes, and payload sizes before producing tensors, rejecting malformed
input with explicit errors rather than partial reads.

**Important:** no external format validator (the Python `safetensors`,
`gguf`, `onnx`, `onnxruntime`, or Hugging Face `tokenizers` packages, nor
llama.cpp) is installed in the offline environment. Round-trip and
self-consistency tests pass, but cross-tool compatibility has **not** been
externally validated. Treat these as validated subsets for NYXO-owned files
and limited interchange, not as proof of full ecosystem compatibility.

## Safetensors

- **Status:** read/write, covered by `formats_test.rs` and example 08.
- **Implementation:** header is an 8-byte little-endian JSON length followed by
  a JSON object mapping tensor names to `{dtype, shape, data_offsets}` and a
  raw little-endian data section.
- **Dtypes:** the NYXO dtypes with a Safetensors spelling: `F64`, `F32`,
  `F16`, `BF16`, `I64`, `I32`, `I16`, `I8`, `U8`, `BOOL` (plus `U32` mapped to
  `U32` where supported). Unknown dtype strings are rejected.
- **Validation:** duplicate names, overlapping/out-of-order offsets,
  offset/length mismatch with shape and itemsize, missing data section, and
  trailing bytes are checked. `save_file`/`load_file` write/read whole files;
  `to_bytes`/`from_bytes` work in memory.
- Not supported: metadata header entries are ignored/not emitted, sharded
  index files (`.safetensors.index.json`) are not interpreted, and external
  models were not loaded.

## GGUF

- **Status:** partial, validated subset of GGUF v3 (`gguf.rs` tests and
  example 08).
- **Supported:** magic `GGUF`, version 3, metadata value types (u8..u64,
  i8..i64, f32, f64, bool, string, arrays), `general.alignment` (default 32),
  tensor infos with GGML dimension order (`ne[0]` fastest), F32/F16/BF16
  read/write, and Q8_0 (type 8) dequantisation to F32 via `dequantize_q8_0`
  plus `quantize_q8_0` for producing 32-element blocks (1 f32 scale + 32 i8
  values).
- **Rejected explicitly:** every other GGML quantisation type (Q4_0, Q4_K,
  Q6_K, IQ*, etc.), unsupported versions, truncated payloads, duplicate
  tensor names, and misaligned offsets.
- **Not supported:** architecture-specific execution/loading (llama.cpp
  graphs), sharded multi-file GGUF, and writing Q8_0 directly as a file tensor
  type via the high-level builder (quantise explicitly and store bytes through
  the provided API). No real third-party GGUF file was loaded in this
  environment.

## ONNX

- **Status:** partial protobuf reader/writer and in-process executor for a
  validated operator subset (`onnx.rs` tests and example 08).
- **Model schema:** a focused subset of ONNX `ModelProto`/`GraphProto`:
  IR version, opset import (opset >= 13 semantics for axis attributes),
  graph inputs/outputs with element types, initializers, nodes with string
  attributes/ints/floats/tensors. Wire format is standard protobuf (varints,
  length-delimited fields).
- **Operators (`SUPPORTED_OPS`):** `MatMul`, `Gemm`, `Add`, `Sub`, `Mul`,
  `Div`, `Relu`, `Sigmoid`, `Tanh`, `Softmax`, `Reshape`, `Transpose`,
  `Constant`.
- **Dtypes:** `F32`, `F64`, `I32`, `I64`, `Bool` in initializers/tensors.
- **Builder:** `OnnxModel::mlp(input, input_dim, layers, activations)`
  exports a fully connected MLP; arbitrary models can be assembled from
  `OnnxNode` + `OnnxModel`. `validate()` checks op support, input/output
  names, topological/cyclic issues and shape compatibility of initializers;
  `execute(feeds)` runs the graph with `nyx_tensor` and returns named outputs.
- **Rejected explicitly:** any op outside the list, unknown attributes where
  semantics would change, unsupported opset (< 13 for Softmax axis handling
  is rejected or handled per validator), dynamic/zero shapes, external data
  files, and training/control-flow ops (If/Loop/Scan).
- **Not supported:** ONNX Runtime execution, opset > 13 features,
  quantised ops, dynamic shapes, or loading arbitrary models exported from
  PyTorch. Real PyTorch-exported ONNX files were not tested offline.

## Tokenizer JSON

- **Status:** NYXO-owned schema (`Tokenizer::to_json` / `save` / `load`),
  tokenizer tests and example 08.
- **Format:** JSON object with tokenizer kind (byte-level or BPE learned from
  `train_bpe`), vocabulary, merges, added-token list and EOS id as produced by
  the crate.
- **Known limitation:** `to_json()`/`save()` omit *dynamically added* special
  tokens registered via `add_special_tokens`; call `add_special_tokens` after
  loading (example 08 shows this). It is **not** Hugging Face
  `tokenizer.json` compatible; there is no HF tokenizer/config loader.
- **Tokenizer coverage:** byte-level round trip for arbitrary UTF-8;
  BPE training on provided texts with special tokens; word-level
  pretokenisation for BPE. No SentencePiece model support, no tiktoken loader,
  no vocab files from external models.

## Hugging Face-compatible assets

**Unavailable.** NYXO can read/write Safetensors tensors (the container HF
uses), but it has no `config.json` mapper, no HF tokenizer loader, no
`model.safetensors.index.json` sharding, and no `from_pretrained` path.
Weight conversion from a real HF checkpoint was not attempted.

## State-dict and checkpoint formats

- `Parameter`/module `state_dict()` returns named tensors; `CausalLM.save(dir)`
  stores config JSON and a Safetensors weights file; `Trainer` checkpoints add
  `trainer.json`. Names follow the crate's own module paths, not HF or
  PyTorch conventions.

## Validation summary

| Format | Read | Write | Execute | External tool validation |
|---|---|---|---|---|
| Safetensors | yes (supported dtypes) | yes | n/a | none (package not installed) |
| GGUF v3 | F32/F16/BF16, Q8_0 dequant | F32/F16/BF16 + Q8_0 quantizer | n/a | none (llama.cpp not installed) |
| ONNX | subset ops | subset ops + MLP builder | yes (subset) | none (onnxruntime not installed) |
| Tokenizer JSON | own schema | own schema | encode/decode | none (not HF format) |
| HF assets | **no** | **no** | n/a | n/a |
