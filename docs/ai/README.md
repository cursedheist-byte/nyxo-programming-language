# NYXO AI stack

NYXO ships a native, CPU-first AI stack written in Rust with no new external
dependencies: tensor storage and kernels, reverse-mode autograd, neural
network layers and optimisers, a small transformer language model with KV cache
and sampling, a plain-tensor inference engine with weight-only INT8/INT4
quantization, fused CPU attention, Hugging Face Llama-subset / ONNX-adjacent
model interop, an agent/tool/workflow framework, a RAG and vector-search
toolkit, validated model-format readers/writers, and a graph optimiser that is
also wired into the native compiler pipeline. Everything is reachable from NYXO
source through the `nyx_ai` package and is exercised by the executable examples
in [`examples/ai/`](../../examples/ai/README.md).

**Current status in one line:** all of the above is implemented and tested on
CPU (protocol 2.5: 75 benchmark rows, 38 matched reference rows verified;
training includes a public finite-difference gradcheck API, fixed partial-group
gradient accumulation and exact dropout checkpoint resume, with F32-only
training and mixed precision explicitly rejected; agents/RAG add built-in
Windows HTTPS through WinHTTP with OS certificate validation, provider
retry/rate-limit/SSE streaming, typed tool arguments with atomic budgets and
bounded parallel tool batches, `VectorIndex` persistence and a from-scratch
HNSW ANN index; P7 fast paths accelerate JSON, tokenizer, exact vector top-k
and hybrid packed-panel quantized matmul; P8 adds the dependency-free
`nyx_media` crate for PNG/BMP/PPM image decode/encode/resize/crop/tensor and
WAV/STFT/log-mel/MFCC audio preprocessing, benchmarked against
Pillow/NumPy/zlib; P9 adds the dependency-free `nyx_data` columnar data
engine - RFC 4180 CSV/JSONL, typed columns with validity bits and a string
arena, filters, stable multi-key sort, hash group-by, hash join and
deterministic split - benchmarked against pandas 3.0.5; P10 adds explicit
OpenCL execution of an f32 `nyx_aig` graph subset through `GpuCompiledGraph`/
`run_graph_gpu` in Rust and `Graph.compile_gpu()`/`Graph.run_gpu()`/
`GpuCompiledGraph` in `nyx_ai.graph`, with compile-time rejection of every
unsupported op and no CPU fallback); P11 adds CLI deployment tooling
(`nyxo new`, `nyxo doctor`, `nyxo deploy`, `nyxo verify`: JSON project
manifest, verified SHA-256 bundles, optional native AOT, environment
diagnostics; ADR-0022); P12 extends the VS Code extension with CLI-backed
format/profile/test/deploy/doctor commands, GPU-graph hovers and a headless
smoke harness (ADR-0023); P13 hardens HTTP header/URL/framing validation
across both transports, enforces sandbox `allow_network` for Network tools,
normalises secret-key audit redaction, makes bundle verification
symlink-safe, guards WAV metadata/resampling against overflow, and adds 31
deterministic fuzz-style regression tests (ADR-0024); CUDA is an explicit,
compiled-out boundary that fails loudly and is never substituted with CPU;
NYXO loses most kernel/model rows to OpenBLAS and ONNX Runtime and wins a
minority honestly reported; the fused CPU attention kernel is not
FlashAttention; HF/ONNX support is a validated subset.
See [STATUS.md](STATUS.md) for the component-by-component matrix,
[NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md](NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md) for the
current final 20-topic report (P1-P13, protocol 2.5), and
[NYXO_AI_ECOSYSTEM_REPORT.md](NYXO_AI_ECOSYSTEM_REPORT.md) for the superseded
protocol-2.3 Mission-2 ecosystem report.

## Quick start

```powershell
# build the CLI (workspace .cargo/config.toml redirects target-dir)
cargo build --offline -p nyxo_cli

# run any AI example
E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe run examples\ai\01_tensor_basics.nyx
E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe run examples\ai\04_transformer_lm.nyx

# run the AI test corpus (10 .nyx cases compared byte-for-byte)
cargo test --offline -p nyx_runtime --test ai_runtime
```

Ten examples live in [`examples/ai/`](../../examples/ai/README.md):

| Example | Shows |
|---|---|
| `01_tensor_basics.nyx` | shapes, dtypes, broadcasting, views, reductions, softmax/LayerNorm/RMSNorm, embedding, device reporting |
| `02_autograd_gradcheck.nyx` | `Var` graphs, finite-difference gradient checks, broadcasting gradients, `no_grad`, MLP training |
| `03_neural_networks.nyx` | `Sequential(Linear, ReLU, Linear)`, AdamW + MSE training loop, state_dict Safetensors round trip, cross-entropy classifier, Embedding, Conv2d+AvgPool2d, RNN/LSTM, `TrainConfig` JSON |
| `04_transformer_lm.nyx` | BPE tokenizer, tiny GQA `CausalLM`, KV cache equivalence, sampling, greedy generation, save/load |
| `05_agents_tools.nyx` | `MockProvider`, tool registry, policies/approval, workflows, checkpoints, streaming, memory |
| `06_rag_vector_search.nyx` | documents, chunking, hashing embeddings, vector search, metadata filters, retrieval context |
| `07_compiled_graph.nyx` | `nyx_aig` graph optimisation, kernel selection, memory plan, compiled execution, CUDA error boundary, explicit OpenCL graph subset (`compile_gpu`/`run_gpu`, unsupported-op error) |
| `08_interop_formats.nyx` | Safetensors, GGUF (Q8_0), ONNX MLP subset, tokenizer JSON round trips |
| `09_aot_tensors.nyx` | CPU-only `nyx_ai` subset that runs under the interpreter and `nyxo build --aot` (static validation, device folding, f32 fusion) |
| `10_inference_quantization.nyx` | INT8/INT4 weight-only quantization, reference vs fused attention, HF config/state-dict/checkpoint interop, `InferenceEngine` cached decode and greedy generation |

## Documents

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Crate layout, runtime bridge, tensor/autograd/nn/transformer/agent/RAG/graph design, native compiler integration |
| [STATUS.md](STATUS.md) | Honest implemented / partial / untested / unavailable matrix per component |
| [TRAINING.md](TRAINING.md) | Datasets, training loop, optimisers, losses, schedules, checkpoints, LoRA/quantisation status |
| [AGENTS_AND_RAG.md](AGENTS_AND_RAG.md) | Agent loop, providers, tools and security policies, workflows, memory, RAG pipeline, vector search |
| [INTEROP.md](INTEROP.md) | Safetensors, GGUF, ONNX (own executor + ONNX Runtime reference), tokenizer JSON, Hugging Face Llama subset: supported subsets, independent fixtures, and remaining gaps |
| [BENCHMARKS.md](BENCHMARKS.md) | Methodology, how to reproduce, where raw results live, how to read the numbers |
| [NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md](NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md) | Current final 20-topic Omniversal report (P1-P13, protocol 2.5): architecture, capabilities, complete benchmark tables, verification, limitations and next priorities |
| [NYXO_AI_ECOSYSTEM_REPORT.md](NYXO_AI_ECOSYSTEM_REPORT.md) | Earlier 22-section Mission-2 ecosystem report (protocol 2.3, superseded by the Omniversal report) |

Related: [ADR-0011](../adr/0011-ai-hardware-backend.md) (hardware strategy),
[ADR-0012](../adr/0012-native-ai-stack.md) (native AI stack and runtime
bridge), [ADR-0013](../adr/0013-ai-graph-optimization-and-benchmarks.md)
(graph optimisation boundary and benchmark policy),
[ADR-0014](../adr/0014-nyxo-gpu-backend.md) (OpenCL GPU backend),
[ADR-0015](../adr/0015-aot-tensor-compiler.md) (AOT tensor compiler),
[ADR-0016](../adr/0016-inference-quantization-interop.md) (inference,
quantization and interop), [ADR-0017](../adr/0017-training-engine-hardening.md)
(training hardening, gradcheck, accumulation, dropout resume, F32-only),
[ADR-0018](../adr/0018-agent-transport-streaming-ann-hardening.md) (agent
transport, streaming, tool execution, vector persistence and ANN hardening),
[ADR-0019](../adr/0019-omniversal-fast-paths-and-multimodal.md) (P7/P8 fast
paths and `nyx_media`), [ADR-0020](../adr/0020-nyx-data-columnar-engine.md)
(P9 `nyx_data` columnar engine and data-engineering benchmark domain),
[ADR-0021](../adr/0021-aig-opencl-gpu-execution.md) (P10 explicit OpenCL
execution of the f32 `nyx_aig` graph subset),
[ADR-0022](../adr/0022-cli-project-deploy-and-doctor.md) (P11 CLI project
scaffold, doctor, verified deploy bundles),
[ADR-0023](../adr/0023-vscode-extension-cli-integration.md) (P12 VS Code
extension CLI integration and headless smoke harness),
[ADR-0024](../adr/0024-security-hardening-and-fuzz-regressions.md) (P13
security hardening and deterministic fuzz-style regression tests),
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
  `DataLoader`, `GenerationConfig`, `TrainConfig`, `Trainer`,
  `QuantConfig`, `QuantizedTensor`, `InferenceEngine`, `QuantizedCausalLM`
  (plus `TransformerBlock`/`MultiHeadAttention`/`FeedForward` in the Rust
  crate). `ModelConfig.from_hf_json`/`to_hf_json`, `CausalLM.save_hf`/
  `load_hf`/`hf_state_dict`, `nn.hf_to_nyxo_state_dict`/
  `nn.nyxo_to_hf_state_dict`; `nn.quantize`/`dequantize`/
  `quantized_matmul`, `nn.reference_attention`/`fused_attention`;
  `InferenceEngine.from_model`/`from_pretrained`/`from_hf_pretrained`/
  `forward_tokens`/`prefill`/`forward_cached`/`generate_greedy`/`create_cache`.
  Quantization is weight-only (linear layers) for inference; `fused_attention`
  is a CPU online-softmax kernel, not FlashAttention.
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
  memory-plan inspection; explicit OpenCL subset: `GpuCompiledGraph` (lazy
  `open()`, `run(inputs)`, `last_stats()`), `Graph.compile_gpu()`,
  `Graph.run_gpu(inputs)`, module helpers `run_graph_gpu(graph, inputs)` and
  `check_gpu_supported(graph)`. Supported: f32 Input/Const, equal-shape
  add/sub/mul, relu/sigmoid/tanh/silu/gelu, scalar add/sub/mul, 2-D matmul,
  reduce-all sum/mean/max, last-axis softmax/log_softmax and affine LayerNorm
  with 1-D tail; anything else raises `NotImplementedError` at compile time
  (no silent CPU fallback); CUDA is explicitly unavailable. See
  `examples/ai/07_compiled_graph.nyx`.

Every method call into these objects is handled by the interpreter's native
object bridge (`crates/nyx_runtime/src/ai/`); ordinary Python/NYXO programs
that do not import `nyx_ai` do not enter that code path.

## Known limitations (short list)

- CUDA is not compiled or tested; `Device.parse("cuda")`, `Tensor.to_device`
  and `Graph.set_device("cuda")` all fail with explicit errors.
- GPU graph execution (`nyx_aig::gpu`, ADR-0021) is an explicit f32 subset
  with no CPU fallback: equal-shape add/sub/mul, relu/sigmoid/tanh/silu/gelu,
  scalar add/sub/mul, 2-D matmul, reduce-all sum/mean/max, last-axis softmax/
  log_softmax and affine LayerNorm (1-D tail). Broadcasting, division, pow,
  exp/log/sqrt/neg/abs, axis reductions, reshape/transpose/permute/concat,
  rms_norm, embedding, clip and fused elementwise nodes are rejected at compile
  time with `NotImplementedError`/`UnsupportedOp`. No GPU autograd, training,
  quantized kernels or CUDA; on the reference GT 730 kernel-level GEMM and
  attention are slower than NYXO CPU, and no graph-execution speed claim is
  made (no GPU graph benchmark row exists in protocol 2.5).
- The native AOT compiler (`nyxo build --aot`) accepts a CPU-only subset of
  `nyx_ai`: tensors, creation functions, elementwise operators/activations,
  views, reductions, softmax, matmul, concat/split and introspection, with
  static validation, device/branch folding and f32 elementwise fusion
  (`examples/ai/09_aot_tensors.nyx`). `Var`/autograd, `nn`, `optim`, `losses`,
  `formats`, `agents`, `data` and `graph` are rejected by AOT and run on the
  tiered interpreter/VM; AOT has no OpenCL backend (`gpu_available()` folds to
  `False`).
- Protocol 2.5 pooled results on the reference host (see
  `benchmarks/ai/results/comparison.md` and `benchmarks/ai/RESULTS.md`; 75
  rows, 14 protocol self-checks PASS, 13/38 matched rows won): domain A 4/12
  wins, geomean S = 0.954 (tensor 3/8: bmm 1.416, softmax 1.093, LayerNorm
  1.101; quantized matmul 0/3 with S = 0.584/0.894/0.723 against pre-dequantized
  OpenBLAS SGEMM; fused attention 1/1 S = 2.727 vs a materialised reference);
  domain B 9 NYXO-only rows (including gradcheck, LoRA, accumulation and
  checkpoint rows); domain C 2/13 wins, geomean S = 0.485 vs ONNX Runtime
  1.30.0 (`engine.decode_step` S = 2.124 win, `engine.generate` S = 2.043 win;
  module rows and `engine.forward` 0.855 lose, plus 3 NYXO-only rows: 2
  quantized models and SSE); domain D 5/8 wins, geomean S = 0.984 (tokenizer
  1.244, JSON 2.324, vector 1.921, filtered vector 1.100, media resize 3.751;
  losses: media PNG decode 0.321, media log-mel 0.307, media PNG encode 0.388;
  plus 7 NYXO-only rows: 2 retriever + 5 ANN); domain E 6 NYXO-only rows (4
  prior + 2 tool-batch); domain F 2/5 wins vs pandas 3.0.5, geomean S = 1.023
  (CSV read 2.731, group-by 1.864 wins; filter 0.732, sort 0.984 close,
  inner join 0.306 losses); 12 GPU rows NYXO-only. No
  PyTorch/transformers, FAISS/hnswlib, Polars/DuckDB/PyArrow, external
  SSE/agent framework or hosted LLM provider comparison exists.
- `nyx_data` is a Rust API and benchmark harness (no `nyx_ai` runtime binding
  yet): flat scalar columnar tables only (Int/Float/Bool/Str + nulls), CSV
  (RFC 4180, type inference, quoted numerics), flat JSONL, filters, stable
  sort, single-key hash group-by with Sum/Mean/Min/Max/Count/CountAll, hash
  inner/left join on identical key types, seeded split. No Parquet/ORC/Arrow,
  streaming/out-of-core, SQL, multi-threaded operators, datetime/decimal/list
  types, or secondary index. The five benchmark rows cover only the
  documented workloads; filter/sort/join lose to pandas in protocol 2.5.
- Training is F32-only and `Trainer::new` rejects non-F32 models; mixed
  precision/AMP and loss scaling are not implemented. `nyx_autograd::gradcheck`
  is a public Rust API (not wrapped in the `nyx_ai` runtime bridge).
- Quantization is weight-only inference (INT8/INT4, per-tensor/per-channel/
  group, symmetric/affine) with a hybrid fused kernel (panel-major f32 scratch
  panels + AVX1 4x16 GEMM microkernels for M>=8, direct packed accumulation
  otherwise); no activation quantization, integer GEMM or quantized training.
  Externally quantized model rows are self-checked against the NYXO f32
  engine, not an external runtime.
- `nyx_media` is a Rust API subset (no `nyx_ai` runtime binding yet): PNG
  (8-bit, non-interlaced, 1/2/4/8-bit greyscale and palette), BMP 24/32
  BI_RGB, PPM/PGM, WAV PCM/float/extensible, linear resampling, radix-2
  FFT/STFT/log-mel/MFCC only; 16-bit/interlaced PNG, JPEG/WebP/GIF, MP3/FLAC
  and other codecs are explicitly rejected, and three of four media benchmark
  rows lose to Pillow/NumPy/zlib.
- Model formats are validated subsets (see [INTEROP.md](INTEROP.md)): the
  independent fixtures and ONNX Runtime model reference are real external
  checks, but no real production HF/GGUF/ONNX checkpoint was loaded offline.
- `Embedding(padding_idx=i)` accepts the argument but does not zero row `i` at
  construction.
- No live-provider test was run against a hosted LLM API (no API key is
  available). Built-in HTTPS exists on Windows through the dynamically loaded
  OS WinHTTP stack with system-trust-store certificate validation (verified
  against `https://httpbin.org/post` and local bad-certificate servers);
  non-Windows remains a plain `http://` fallback unless a TLS-capable
  `HttpTransport` is injected. Provider retries, rate limiting and SSE
  streaming are verified against local HTTP servers and in-memory fixtures.
- ANN (`AnnIndex`) and `VectorIndex` JSON persistence are Rust APIs and
  benchmark harness features; they are not yet exposed through
  `nyx_ai.agents` in the interpreter. ANN rows are NYXO-only self-checks
  against NYXO's own exact index (no FAISS/hnswlib baseline installed), and
  the persistence row uses a 128-vector index.
