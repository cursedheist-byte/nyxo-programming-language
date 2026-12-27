# NYXO AI stack

NYXO ships a native, CPU-first AI stack written in Rust with no new external
dependencies: tensor storage and kernels, reverse-mode autograd, neural
network layers and optimisers, a small transformer language model with KV cache
and sampling, an agent/tool/workflow framework, a RAG and vector-search
toolkit, validated model-format readers/writers, and a graph optimiser that is
also wired into the native compiler pipeline. Everything is reachable from NYXO
source through the `nyx_ai` package and is exercised by the executable examples
in [`examples/ai/`](../../examples/ai/README.md).

**Current status in one line:** all of the above is implemented and tested on
CPU; CUDA is an explicit, compiled-out boundary that fails loudly and is never
substituted with CPU; the tensor kernels are correct but slower than
NumPy/OpenBLAS on the reference host; model formats are validated subsets.
See [STATUS.md](STATUS.md) for the component-by-component matrix and
[NYXO_AI_ECOSYSTEM_REPORT.md](NYXO_AI_ECOSYSTEM_REPORT.md) for the full report.

## Quick start

```powershell
# build the CLI (workspace .cargo/config.toml redirects target-dir)
cargo build --offline -p nyxo_cli

# run any AI example
E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe run examples\ai\01_tensor_basics.nyx
E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe run examples\ai\04_transformer_lm.nyx

# run the AI test corpus (7 .nyx cases compared byte-for-byte)
cargo test --offline -p nyx_runtime --test ai_runtime
```

Eight examples live in [`examples/ai/`](../../examples/ai/README.md):

| Example | Shows |
|---|---|
| `01_tensor_basics.nyx` | shapes, dtypes, broadcasting, views, reductions, softmax/LayerNorm/RMSNorm, embedding, device reporting |
| `02_autograd_gradcheck.nyx` | `Var` graphs, finite-difference gradient checks, broadcasting gradients, `no_grad`, MLP training |
| `03_neural_networks.nyx` | `Sequential(Linear, ReLU, Linear)`, AdamW + MSE training loop, state_dict Safetensors round trip, cross-entropy classifier, Embedding, Conv2d+AvgPool2d, RNN/LSTM, `TrainConfig` JSON |
| `04_transformer_lm.nyx` | BPE tokenizer, tiny GQA `CausalLM`, KV cache equivalence, sampling, greedy generation, save/load |
| `05_agents_tools.nyx` | `MockProvider`, tool registry, policies/approval, workflows, checkpoints, streaming, memory |
| `06_rag_vector_search.nyx` | documents, chunking, hashing embeddings, vector search, metadata filters, retrieval context |
| `07_compiled_graph.nyx` | `nyx_aig` graph optimisation, kernel selection, memory plan, compiled execution, CUDA error boundary |
| `08_interop_formats.nyx` | Safetensors, GGUF (Q8_0), ONNX MLP subset, tokenizer JSON round trips |

## Documents

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Crate layout, runtime bridge, tensor/autograd/nn/transformer/agent/RAG/graph design, native compiler integration |
| [STATUS.md](STATUS.md) | Honest implemented / partial / untested / unavailable matrix per component |
| [TRAINING.md](TRAINING.md) | Datasets, training loop, optimisers, losses, schedules, checkpoints, LoRA/quantisation status |
| [AGENTS_AND_RAG.md](AGENTS_AND_RAG.md) | Agent loop, providers, tools and security policies, workflows, memory, RAG pipeline, vector search |
| [INTEROP.md](INTEROP.md) | Safetensors, GGUF, ONNX, tokenizer JSON: supported subsets, validation, and what was not externally validated |
| [BENCHMARKS.md](BENCHMARKS.md) | Methodology, how to reproduce, where raw results live, how to read the numbers |
| [NYXO_AI_ECOSYSTEM_REPORT.md](NYXO_AI_ECOSYSTEM_REPORT.md) | Final 16-item ecosystem report with measured results and limitations |

Related: [ADR-0011](../adr/0011-ai-hardware-backend.md) (hardware strategy),
[ADR-0012](../adr/0012-native-ai-stack.md) (native AI stack and runtime
bridge), [ADR-0013](../adr/0013-ai-graph-optimization-and-benchmarks.md)
(graph optimisation boundary and benchmark policy),
[`benchmarks/ai/`](../../benchmarks/ai/README.md) (permanent benchmark suite),
and [`benchmarks/ai/RESULTS.md`](../../benchmarks/ai/RESULTS.md) (measured
results for the reference host).

## Runtime API at a glance

```python
from nyx_ai import Tensor, Var, var, no_grad, nn, optim, losses, formats, graph
from nyx_ai import agents, generate, generate_greedy, train_bpe, split_tokens
```

- `nyx_ai.Tensor`: `Tensor(data, shape=..., dtype=...)`, module functions
  `zeros`, `ones`, `full`, `arange`, `eye`, `randn`, `rand`, `matmul`, `bmm`,
  `dot`, `relu`, `gelu`, `softmax`, `log_softmax`, `layer_norm`, `rms_norm`,
  `concat`, `stack`, `embedding`, `conv2d`, `pool2d`, device probes, etc.;
  operators, `matmul`, `reshape`, `transpose`, `permute`, `slice`, `narrow`,
  `select`, `contiguous`, `cast`, `float()`/`double()`/`half()`/`bfloat16()`,
  `to_device`, `tolist`, `item`, `allclose`, `shape`, `dtype`, `device`.
- `nyx_ai.Var` / `var(t, requires_grad=True)`: operators, `matmul`, `dot`,
  `sum`, `mean`, `max`, `softmax`, `log_softmax`, `relu`, `gelu`, `sigmoid`,
  `tanh`, `layer_norm`, `rms_norm`, `embedding`, `conv2d`, `pool2d`,
  `backward`, `grad`, `zero_grad`, `detach`, `set_data`, `no_grad()`.
- `nyx_ai.nn`: `Linear`, `Embedding`, `LayerNorm`, `RmsNorm`, `ReLU`,
  `Sigmoid`, `Tanh`, `SiLU`, `GELU`, `Softmax`, `Dropout`, `Flatten`,
  `Conv2d`, `MaxPool2d`, `AvgPool2d`, `Pool2d`, `RNN`, `LSTM`, `Sequential`,
  `Parameter`, `CausalLM`, `KvCache`, `ModelConfig`, `Tokenizer`, `Dataset`,
  `DataLoader`, `GenerationConfig`, `TrainConfig`, `Trainer` (plus
  `TransformerBlock`/`MultiHeadAttention`/`FeedForward` in the Rust crate).
- `nyx_ai.optim`: `SGD`, `Adam`, `AdamW`, `clip_grad_norm`, `clip_grad_value`;
  `nyx_ai.losses`: `mse_loss`, `l1_loss`, `cross_entropy_loss` (logits),
  `nll_loss`, `bce_with_logits_loss`, `binary_cross_entropy_loss`,
  `softmax_cross_entropy_loss`, `accuracy`, `perplexity`.
- `nyx_ai.formats`: `safetensors_save/load/to_bytes/from_bytes`,
  `gguf_load/from_bytes/quantize_q8_0/dequantize_q8_0/to_f32`, `onnx_load`,
  `onnx_from_bytes`, `onnx_mlp`; `GgufFile`/`OnnxModel` objects have
  `to_bytes`/`save`; `Tokenizer` has `save`/`load` JSON. Root `nyx_ai` also
  exposes `generate`, `generate_greedy`, `train_bpe`, `split_tokens`,
  `load_model`, `save_model`, `load_checkpoint`, `load_tokenizer`.
- `nyx_ai.agents`: classes `MockProvider`, `EchoProvider`,
  `OpenAIProvider`/`OpenAICompatibleProvider`, `ToolRegistry` (built-ins
  `calculate`, `json_query`, `read_file`, `write_file`, `list_dir`,
  registered via `register_tool`), `CallContext`, `Agent`, `HashingEmbedder`,
  `VectorIndex`, `Retriever`, `MemoryStore`, `Document`, `DocumentStream`,
  `Workflow`, `WorkflowRunner`, `Checkpoint`; helpers for schema validation,
  templates/conditions, redaction, chunking and JSON/JSONL/CSV loading.
  Policies (`ToolPolicy`, `SandboxPolicy`, `RetryPolicy`, `AgentLimits`) are
  accepted as JSON-style dicts/options in the runtime; the Rust crate also
  exports the custom-tool traits (`Tool`, `FnTool`, `ReadFileTool`,
  `WriteFileTool`, `ListDirTool`, `JsonQueryTool`, `CalculatorTool`).
- `nyx_ai.data`: the document/CSV/JSONL/chunking/schema helpers.
- `nyx_ai.graph`: `Graph`, `CompiledGraph`, `run_graph`, kernel-plan and
  memory-plan inspection. See `examples/ai/07_compiled_graph.nyx`.

Every method call into these objects is handled by the interpreter's native
object bridge (`crates/nyx_runtime/src/ai/`); ordinary Python/NYXO programs
that do not import `nyx_ai` do not enter that code path.

## Known limitations (short list)

- CUDA is not compiled or tested; `Device.parse("cuda")`, `Tensor.to_device`
  and `Graph.set_device("cuda")` all fail with explicit errors.
- The native AOT compiler (`nyxo build --aot`) accepts a CPU-only subset of
  `nyx_ai`: tensors, creation functions, elementwise operators/activations,
  views, reductions, softmax, matmul, concat/split and introspection, with
  static validation, device/branch folding and f32 elementwise fusion
  (`examples/ai/09_aot_tensors.nyx`). `Var`/autograd, `nn`, `optim`, `losses`,
  `formats`, `agents`, `data` and `graph` are rejected by AOT and run on the
  tiered interpreter/VM; AOT has no OpenCL backend (`gpu_available()` folds to
  `False`).
- Tensor kernels lose to NumPy/OpenBLAS on 8/8 kernel rows on the reference
  host (see `benchmarks/ai/RESULTS.md`); no GPU or PyTorch comparison exists.
- Model formats are validated subsets (see [INTEROP.md](INTEROP.md)) and were
  not cross-validated with external PyTorch/ONNX/GGUF readers offline.
- `Tokenizer.to_json()` does not persist dynamically added special tokens;
  call `add_special_tokens` after loading. `Embedding(padding_idx=i)` accepts
  the argument but does not zero row `i` at construction.
- No live-provider test was run against a hosted API: the built-in HTTP
  transport is plain `http://` only (no TLS in the standard library) and HTTPS
  requires injecting a TLS-capable `HttpTransport`.
