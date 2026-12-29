# NYXO AI examples

Ten executable `.nyx` programs that use only the real `nyx_ai` API. Run any
of them from the repository root with a built NYXO CLI on the interpreter/VM
tiers. Mission 4 adds six high-level `nyxo.ai` examples in
[`mission4/`](mission4/README.md) (classification, regression, image
classification, transformer LM, LoRA fine-tuning and inference). Example 09
(CPU tensor subset) also runs as a native AOT binary:

```powershell
cargo build --offline -p nyxo_cli
E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe run examples\ai\01_tensor_basics.nyx
# AOT-compiled tensor program (needs a C compiler via NYXO_CC):
nyxo build --aot examples\ai\09_aot_tensors.nyx -o .tmp\example09.exe
```

All ten examples exit with code 0 on the reference host and example 09's AOT
binary output is byte-identical to the interpreter (verified 2026-12-28).
Examples 03-08 and 10 write scratch files under `.tmp/nyxo_examples/`, which is
git-ignored.

| Example | What it demonstrates | Highlights from the verified run |
|---|---|---|
| `01_tensor_basics.nyx` | Construction, dtypes (f32/f64/f16/bf16/i32/i64/u8/bool), strided views (transpose, slice, narrow, select, permute, squeeze), broadcasting, arithmetic, matmul/bmm/dot, reductions, activations, softmax, LayerNorm/RMSNorm, concat/stack/embedding, deterministic `randn`, explicit device/CUDA reporting | Transpose strides `(1, 3)` non-contiguous; softmax row sums `[1.0, 1.0]`; `cuda available: False` with the note that CUDA requests raise instead of silently using CPU |
| `02_autograd_gradcheck.nyx` | `Var` graph, analytic gradients, finite-difference gradient check, MLP sampled gradient check, `zero_grad` vs accumulation, `no_grad`, `detach`, `retain_grad` on non-leaf | Finite-diff max error `8.4e-09`/`5.1e-09`; 9/9 MLP sampled checks pass; accumulated grad `[24.0, -36.0]` after 3 backwards |
| `03_neural_networks.nyx` | `Sequential(Linear, ReLU, Linear)`, AdamW, MSE training, state_dict save/load via Safetensors, cross-entropy classifier, Embedding, Conv2d+AvgPool2d, RNN/LSTM shapes and grads, TrainConfig JSON (cosine schedule), checkpoint round trip | MSE `279.0093 -> 0.0038` in 200 steps; restored weights identical; classifier accuracy `1.0`; conv+pool `(1,2,6,6) -> (1,2,3,3)` |
| `04_transformer_lm.nyx` | Byte-level and BPE (`train_bpe`) tokenizers, GQA `CausalLM` (13,944 params), causal-mask check, dataset split + trainer with checkpoint/resume, save/load logits identity, greedy/sampled generation, KV-cache prefill/step vs full forward | Causal mask preserved; resumed at epoch 2 with tokens/steps preserved; KV cache matches full forward; sampling deterministic by seed |
| `05_agents_tools.nyx` | Schema validation, `ToolRegistry` compute tools, `MockProvider` agent with tool loop, audit log, tool error isolation, streaming events, conversation save/restore, memory recall, sandbox write/read + escape blocked, `max_calls` policy, 8-step workflow with approval/parallel, denial stops, retry, failed-output detection, checkpoint/resume, OpenAI-compatible adapter request shape, redaction | Agent output "The answer is 42." in 2 steps; sandbox escape raises `OSError`; `max_calls` raises `RuntimeError`; workflow resumed `a=10 b=ok` |
| `06_rag_vector_search.nyx` | Documents, chunking, `HashingEmbedder`, `VectorIndex` (cosine/dot/euclidean, filters), upsert/batch search/remove, `Retriever` search + context with sources and budget, CSV/JSONL loading, streaming batches, document batching | Top hits match expected docs; context has source markers and is truncated to budget; cosine top `a` score 1.0, filtered `['b']` |
| `07_compiled_graph.nyx` | `nyx_aig` graph stats, `optimize()` (fold/simplify/CSE/fuse/dead), `CompiledGraph` execution vs tensor reference, run stats, memory plan, kernel plan (`cpu.matmul.f32.avx1`, `cpu.softmax.stable`, `cpu.elementwise.fused`), fusion/CSE graph, static specialisation, JSON save/load, CUDA device error boundary | Optimise `17 -> 11` nodes; output matches reference; memory plan saves 48 bytes (`peak 184` vs naive `232`); `cuda` request raises `RuntimeError`, graph device stays `cpu` |
| `08_interop_formats.nyx` | Safetensors bytes/file round trip, GGUF v3 metadata + F32 tensors + Q8_0 quantise/dequantise, ONNX MLP export/parse/execute vs direct tensor math, tokenizer JSON round trip with special tokens | All round trips `True`; Q8_0 dequant max abs error `0.0` for the constant block; ONNX graph equals `((x @ w1.T + b1).relu() @ w2.T + b2).relu()`; tokenizer vocab 259 both sides |
| `09_aot_tensors.nyx` | Native AOT tensor subset: fused elementwise chains (`AiFused`), reflected ops, non-contiguous views, zero-sized tensors, CPU device branch folding, allclose check; identical output under `nyxo run` and `nyxo build --aot` | Fused cell/chain outputs match interpreter byte-for-byte; `view strides: (1, 2)`, `is_contiguous: False`; `empty: (0, 3) 0 []`; `allclose: True` |
| `10_inference_quantization.nyx` | Weight-only quantization (INT8 per-channel/affine per-tensor, INT4 group-32 symmetric/affine, packed memory + compression ratio, fused `quantized_matmul` vs dequantized reference), fused online-softmax vs reference attention (causal, GQA, `start_pos`), HF `config.json` + state-dict + `save_hf`/`load_hf` round trip, `InferenceEngine` f32/INT8/INT4 with cached prefill/decode and greedy generation | INT8 per-channel `3.88x`, INT4 group-32 `6.4x` weight compression; fused vs reference attention max diff `0.0`; engine logits vs f32 diff `0.0049` (INT8) / `0.0739` (INT4); cached decode == full forward; greedy INT8 == f32 for 8 tokens |

## Notes and limits visible in the examples

- `Embedding(2, 3, padding_idx=0)` is constructed in example 03; the
  `padding_idx` attribute is stored but row 0 is **not** auto-zeroed by the
  constructor.
- Example 04 trains a tiny randomly initialised model on a five-sentence
  corpus. The output text is short and repetitive; the example verifies
  mechanics (masking, checkpoint/resume, KV-cache equivalence, deterministic
  sampling), not language quality.
- Example 05 uses `MockProvider` and local in-process tools. `OpenAIProvider`
  is only inspected for its request shape; no network request is made. The
  built-in HTTP transport supports plain `http://` only (no TLS).
- Example 08's tokenizer JSON round trip re-registers special tokens after
  loading because `to_json()` does not persist dynamically added special
  tokens.
- Formats in example 08 are NYXO's validated subsets; no external tool
  (safetensors, llama.cpp, onnxruntime) is invoked.
- Example 09 uses the AOT `nyx_ai` subset (CPU tensors, no `Var`/autograd,
  `nn`, formats, agents, exceptions or slices). `cuda_available()` and
  `gpu_available()` fold to `False` in AOT because no OpenCL/CUDA backend is
  linked into the AOT binary; the interpreter on this host reports
  `gpu_available() == True` through the separate OpenCL API.
- Example 10's "fused" attention is a single-pass CPU online-softmax kernel
  with GQA and causal masking; it is **not** FlashAttention (no shared-memory
  tiling, no GPU kernel). Quantization is weight-only: activations stay f32 and
  the `quantized_matmul` kernel dequantizes on the fly. Hugging Face export
  (`save_hf`) supports only the gated-SiLU + RMSNorm + RoPE Llama layout;
  GELU models are rejected explicitly. `compression_ratio` on an engine counts
  norms/embeddings too, so it is lower than the ratio of the quantized linear
  weights alone. Greedy generation from the INT8 engine happened to match the
  f32 engine on this tiny model; that is an observation, not a guarantee.
