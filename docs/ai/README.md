# NYXO AI stack

NYXO ships a native, CPU-first AI stack written in Rust with no new external
dependencies: tensor storage and kernels, reverse-mode autograd, neural
network layers and optimisers, a small transformer language model with KV cache
and sampling, a plain-tensor inference engine with weight-only INT8/INT4
quantization, fused CPU attention, Hugging Face Llama-subset / ONNX-adjacent
model interop, an agent/tool/workflow framework, a RAG and vector-search
toolkit, validated model-format readers/writers, a graph optimiser that is
also wired into the native compiler pipeline, (Mission 4) a high-level
`nyxo.ai` stdlib with a four-line model/compile/dataset/train workflow, and
(Mission 5) the unified `nyx_uir` typed-SSA compiler/runtime that both the
native pipeline and `nyx_aig` lower into, with a real MASM x86-64 AOT
backend, a tiered native JIT, an observable execution-strategy layer and the
`nyxo coverage`/`nyxo strategy` commands, (Project Eternity) targeted
UIR fused-elementwise/interpreter optimizations, a frozen Protocol 6.0
re-measurement and a static public website, and (Mission 7) a unified
AIG/UIR fused-elementwise evaluator, runtime-dispatched AVX1/scalar
`vecmath` and tensor row kernels, compiled AIG input caching and a frozen
five-side Protocol 7.0 campaign. Everything is reachable from NYXO
source through the inherited `nyx_ai` package and `nyxo.ai`, and is exercised
by the executable examples in [`examples/ai/`](../../examples/ai/README.md) and
[`examples/ai/mission4/`](../../examples/ai/mission4/README.md).

**Current status in one line:** all of the above is implemented and tested on
CPU, but the world-leading target is not met. **Protocol 7.0 (Mission 7)** is
the current protocol: it re-measures the 25 inherited rows unchanged (24
matched against the pinned executable **manual CPython 3.14.7 / NumPy 2.5.2 /
OpenBLAS 0.3.34** reference generator + 1 standalone-AOT row NYXO-ONLY) in a
five-side 2x2 code-vs-timing design (`m7`, `oldmethod`, `m6_frozen`,
`m7_baseline`, `python_m5`; 4 blocks x 30 reps/run, 20/20 steps exit 0,
25/25 rows valid, 332/332 row checks, 11/11 global, 9/9 audit,
`audit_ok=true`). Primary `m7` scorecard: **12 NYXO WIN / 3 NYXO LOSS /
9 STATISTICAL TIE / 1 NYXO-ONLY / 0 INVALID** over 24 matched rows. Tier
geomeans (matched verified): runtime 0.695734 (n=5: 1W/2L/2T), native
13.962046 (n=2: 2W), end-to-end 0.465432 (n=1: 1L), integrated 1.666976
(n=16: 9W/0L/7T); domains G 1.639034 (n=7), B 0.465432 (n=1), A 1.666976
(n=16); no cross-tier pooled headline and no GPU row. Winners: two UIR JIT
scalar loops (19.27x and 10.12x), fused `elem_chain` (1.77x vs NumPy,
bit-identical fusion), softmax (2.39x/2.19x), LayerNorm (5.50x/5.48x),
RMSNorm (3.29x/3.22x), attention (1.57x/1.29x) and UIR fused-elementwise
(1.31x). Strict losses: interpreter `sum_loop` (0.3919x), BigInt factorial-50
(0.2423x) and the CPU training step (0.4654x, `lowered_to_uir=false`); the
AOT row is NYXO-ONLY (7.733 ms). Contrasts (attribution only, never matched
verdicts): total `m7`/`m6_frozen` 16 FASTER / 3 SLOWER / 6 NSD (geomean
2.223529); code effect 12/4/9 (1.410204) under new timing and 15/0/10
(1.559890) under old timing; methodology effect 10/8/7 (1.425439) on new code
and 11/2/12 (1.576743) on old code. All 36 internal pair rows are
fingerprint-identical. Disclosures: `m6_frozen` re-measured 2 WIN / 15 LOSS /
7 TIE + 1 versus the historical Protocol 6.0 campaign (6/12/6 + 1); shared
host contention (Unity, Wazi Code, Blender installer, Chrome; no CPU pinning)
produced severe block effects; the methodology contrast is anomalous on JIT
rows. **Historical Protocol 6.0 (Project Eternity)**: 6 WIN / 12 LOSS / 6 TIE
+ 1 NYXO-ONLY (two `mlp_relu` wins contaminated by a disclosed bimodal Python
reference anomaly and not cited; honest 4/12/6); tier geomeans runtime
0.5480, native 14.2786, end-to-end 1.0627, integrated 0.7184. **Historical
Protocol 5.0 (Mission 5)**: 5 WIN / 19 LOSS / 0 TIE + 1 NYXO-ONLY, tier
geomeans runtime 0.2876, native 14.3542, end-to-end 0.6049, integrated
0.4435. **Historical Protocol 4.0 (Mission 4)**: 11 rows = 10 matched manual
NumPy float32 references + 1 AVI NYXO-ONLY; 3 WIN / 4 LOSS / 3 TIE + 1
NYXO-ONLY, 125/125 checks, `audit_ok=true`.

**Historical Protocol 3.0 (Mission 3 — Operation Dominance)** remains
preserved byte-for-byte and is not superseded for its own rows: 75 rows =
63 matched against executable external/manual references + 12 real OpenCL GPU
rows NYXO-ONLY (no CUDA, no external GPU framework); **59 NYXO WIN / 1 NYXO
LOSS / 3 STATISTICAL TIE / 12 NYXO-ONLY**; domain geomeans A 1.577, B 3.441,
C 5.421, D 1.651, E 2.029, F 2.128. All NYXO rows are native Rust with no
external math/inference library linked; references are NumPy/OpenBLAS, ONNX
Runtime 1.30.0, pandas 3.0.5, Pillow 12.3.0/zlib and CPython stdlib for the
original 38 rows, manual independent NumPy/stdlib references for the 25 new
rows, and manual NumPy float32 references for Protocol 4.0. PyTorch,
TensorFlow, JAX, PEFT, FAISS, hnswlib, LangChain, LangGraph and llama.cpp are
not installed offline and were not measured.

Training includes a public finite-difference gradcheck API, fixed partial-group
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
unsupported op and no CPU fallback; P11 adds CLI deployment tooling
(`nyxo new`, `nyxo doctor`, `nyxo deploy`, `nyxo verify`: JSON project
manifest, verified SHA-256 bundles, optional native AOT, environment
diagnostics; ADR-0022); P12 extends the VS Code extension with CLI-backed
format/profile/test/deploy/doctor commands, GPU-graph hovers and a headless
smoke harness (ADR-0023); P13 hardens HTTP header/URL/framing validation
across both transports, enforces sandbox `allow_network` for Network tools,
normalises secret-key audit redaction, makes bundle verification
symlink-safe, guards WAV metadata/resampling against overflow, and adds 31
deterministic fuzz-style regression tests (ADR-0024); CUDA is an explicit,
compiled-out boundary that fails loudly and is never substituted with CPU.
Under Protocol 3.0 the only non-wins are the ANN incremental-update loss
(HNSW structural mutations vs O(1) flat updates, S = 0.0187) and three
statistical ties (LayerNorm S = 1.041, filtered VectorIndex S = 0.971,
sequential tool batch S = 0.991). The fused CPU attention kernel is not
FlashAttention; HF/ONNX support is a validated subset.

**Mission 4 adds** the high-level `nyxo.ai` stdlib (64 direct names, 17
submodules; real forward/backward/optimizer parameter updates, Dataset, compile,
fit, evaluate, predict, save/load `nyxo.model.v1` checkpoints), `BatchNorm1d`,
label-smoothed cross-entropy, `MultiHeadAttention`/GQA/`TransformerBlock`
training, `Linear` LoRA attach/merge, image/audio/video runtime bindings
(PNG/BMP/PPM/PGM, WAV features, uncompressed 24-bit AVI), `nyxo ai
init|check|devices|doctor|benchmark|train|infer`, and VS Code AI commands.
CUDA is still not compiled, `nyxo.ai` runs on the interpreter/VM (not native
AOT), and `audio.transcribe`/`audio.speak` deliberately raise
`NotImplementedError`. Protocol 4.0's four losses and three ties are disclosed
in [NYXO_MISSION_4_FINAL_REPORT.md](NYXO_MISSION_4_FINAL_REPORT.md); the old
Protocol 3.0 non-wins above remain historical.

See [STATUS.md](STATUS.md) for the component-by-component matrix,
[NYXO_PROJECT_OMEGA_FINAL_REPORT.md](NYXO_PROJECT_OMEGA_FINAL_REPORT.md) for
the historical 27-topic Mission 5 final report (Protocol 5.0 + unified
compiler/runtime and inherited state),
[NYXO_MISSION_4_FINAL_REPORT.md](NYXO_MISSION_4_FINAL_REPORT.md) for the
historical 25-topic Mission 4 report (Protocol 4.0 + Mission 3 state),
[NYXO_AI_PERFORMANCE_MISSION_3_REPORT.md](NYXO_AI_PERFORMANCE_MISSION_3_REPORT.md)
for the historical final 20-topic Mission 3 report (Protocol 3.0),
[NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md](NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md) for
the historical final 20-topic report (P1-P13, Protocol 2.5; superseded for new
measurements, preserved byte-for-byte), and
[NYXO_AI_ECOSYSTEM_REPORT.md](NYXO_AI_ECOSYSTEM_REPORT.md) for the superseded
protocol-2.3 Mission-2 ecosystem report.

## Quick start

```powershell
# build the CLI (workspace .cargo/config.toml redirects target-dir)
cargo build --offline -p nyxo_cli

# Mission 4 four-line workflow example (interpreter/VM; AOT does not support it)
E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe run examples\ai\mission4\a_classification.nyx

# run any inherited AI example
E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe run examples\ai\01_tensor_basics.nyx
E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe run examples\ai\04_transformer_lm.nyx

# CLI AI workflow (nx = path to built nyxo.exe)
nx ai doctor
nx ai devices
nx ai benchmark --quick
nx ai check examples\ai\mission4\a_classification.nyx

# scaffolded project: check, train entry point, checkpoint, infer entry point
nx ai init demo-ai
cd demo-ai
nx ai check main.nyx train.nyx infer.nyx
nx ai train train.nyx --epochs 4 --batch-size 8 --lr 0.02 --checkpoint model.nyxk
nx ai infer infer.nyx --input "0.1,0.2" --checkpoint model.nyxk
cd ..

# run the AI test corpus (12 .nyx cases compared byte-for-byte)
cargo test --offline -p nyx_runtime --test ai_runtime

# Mission 5 unified compiler/runtime CLI
nx coverage examples\hello.nyx --json
nx strategy examples\hello.nyx --override auto --run --hot 1
nx strategy examples\hello.nyx --override aot --run
```

Ten inherited examples live in [`examples/ai/`](../../examples/ai/README.md):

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

Mission 4 adds six executed examples in
[`examples/ai/mission4/`](../../examples/ai/mission4/README.md):
`a_classification.nyx`, `b_regression.nyx`, `c_image_classification.nyx`,
`d_transformer_lm.nyx`, `e_finetune_lora.nyx` and `f_inference.nyx`. All six
run against the rebuilt release CLI and print their own computed `X_OK True`
check; recorded outputs/timings are in
[`examples/ai/mission4/results/EXAMPLES_M4_RESULTS.md`](../../examples/ai/mission4/results/EXAMPLES_M4_RESULTS.md).

## Documents

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Crate layout, runtime bridge, tensor/autograd/nn/transformer/agent/RAG/graph design, native compiler integration |
| [STATUS.md](STATUS.md) | Honest implemented / partial / untested / unavailable matrix per component |
| [TRAINING.md](TRAINING.md) | Datasets, training loop, optimisers, losses, schedules, checkpoints, LoRA/quantisation status |
| [AGENTS_AND_RAG.md](AGENTS_AND_RAG.md) | Agent loop, providers, tools and security policies, workflows, memory, RAG pipeline, vector search |
| [INTEROP.md](INTEROP.md) | Safetensors, GGUF, ONNX (own executor + ONNX Runtime reference), tokenizer JSON, Hugging Face Llama subset: supported subsets, independent fixtures, and remaining gaps |
| [BENCHMARKS.md](BENCHMARKS.md) | Methodology, how to reproduce, where raw results live, how to read the numbers (Protocol 7.0 rules first; Protocols 6.0, 5.0, 4.0, 3.0 and 2.5 labelled historical) |
| [`../NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md`](../NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md) | Current Mission 7 final report (Protocol 7.0): exact evidence commit, implemented/partial/unimplemented matrix, unified execution changes, full five-side statistics/matrix/contrasts, hardware/software, tests, benchmarks, limitations, reproduction and unmet-target statement |
| [`../NYXO_PROJECT_ETERNITY_FINAL_REPORT.md`](../NYXO_PROJECT_ETERNITY_FINAL_REPORT.md) | Historical 30-topic Project Eternity final report (Protocol 6.0): optimizations, UIR/AOT/JIT/strategy, scalar/tensor training/inference, agents/RAG/data, website, benchmark methodology, comparisons, numerical correctness, tests, security, docs, limitations, raw evidence and checksums |
| [NYXO_PROJECT_OMEGA_FINAL_REPORT.md](NYXO_PROJECT_OMEGA_FINAL_REPORT.md) | Historical 27-topic Mission 5 final report (Project Omega, Protocol 5.0 frozen baseline): unified compiler architecture/UIR/optimiser/AOT/JIT/strategy, scalar and tensor execution, CPU/GPU truthfulness, AI graph optimisation, training verification/results, LLM inference, interop, multimodal, agents, vector search, developer experience, benchmark methodology, C++/Rust and framework comparisons, numerical correctness, tests, limitations, compatibility work |
| [NYXO_MISSION_4_FINAL_REPORT.md](NYXO_MISSION_4_FINAL_REPORT.md) | Historical 25-topic Mission 4 report (Protocol 4.0 + Mission 3 state): four-line workflow, `nyxo.ai`, tensor/CPU/GPU, autograd, NN, training, transformers, inference, multimodal, interop, agents, vector, data, compiler, productivity, benchmarks, language/framework/GPU comparisons, correctness, security, tests, limits |
| [NYXO_AI_PERFORMANCE_MISSION_3_REPORT.md](NYXO_AI_PERFORMANCE_MISSION_3_REPORT.md) | Historical final 20-topic Mission 3 report (Protocol 3.0, preserved byte-for-byte): starting scorecard, all 24 former losses, optimizations, before/after, 63 matched rows, 12 GPU rows, training/inference/vector/agent results, numerical correctness, statistics, limitations and next priorities |
| [NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md](NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md) | Historical final 20-topic Omniversal report (P1-P13, Protocol 2.5; superseded for new measurements, preserved byte-for-byte): architecture, capabilities, benchmark tables at Protocol 2.5, verification, limitations and next priorities |
| [NYXO_AI_ECOSYSTEM_REPORT.md](NYXO_AI_ECOSYSTEM_REPORT.md) | Earlier 22-section Mission-2 ecosystem report (Protocol 2.3, historical) |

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
[ADR-0025](../adr/0025-ai-performance-mission-3-protocol-3.md) (Mission 3
native fast paths and Protocol 3.0),
[ADR-0026](../adr/0026-high-level-ai-workflow-mission-4-protocol-4.md) (Mission
4 high-level `nyxo.ai`, media/CLI/VS Code work, Protocol 4.0),
[ADR-0027](../adr/0027-unified-compiler-runtime-mission-5-protocol-5.md)
(Mission 5 unified `nyx_uir`, AOT/JIT/strategy, legacy/AIG bridges, Protocol
5.0),
[ADR-0028](../adr/0028-project-eternity-optimizations-protocol-6.md)
(Project Eternity UIR/interpreter optimizations, broadcast-aware fusion,
Protocol 6.0, website),
[ADR-0029](../adr/0029-unified-native-ai-execution-protocol-7.md)
(Mission 7 unified fused-elementwise evaluator, AVX1/scalar `vecmath`/row
kernels, five-side Protocol 7.0),
[`benchmarks/ai/`](../../benchmarks/ai/README.md) (permanent benchmark suite),
and [`benchmarks/ai/RESULTS.md`](../../benchmarks/ai/RESULTS.md) (historical
Protocol 3.0 measured results with Protocol 2.5 preserved below; Protocol 4.0
results are in `benchmarks/ai/results/comparison_m4.md` and
`benchmarks/ai/MISSION_4_SCORECARD.md`).

## Unified compiler and runtime (Mission 5)

`crates/nyx_uir` is the single typed SSA shared by the native compiler, AOT,
JIT and `nyx_aig` (ADR-0027). It represents general values (Int, BigInt,
Float32/64, Complex, Bool, Str, Bytes, containers, objects, functions,
closures, exceptions, modules) and tensors (dtype/shape/layout/device/
ownership/quantisation) with effect/assumption metadata, a verifier, a
reference semantics and SSA interpreter, a coordinated scalar/tensor/
cross-domain optimiser with liveness memory planning, a standalone x86-64
MASM AOT backend (`ml64` + GNU `ld` + MinGW CRT, no C compiler), and a tiered
JIT (profiling, hot threshold, MASM-to-DLL native code, optional argument
guards with deopt/invalidate/reprofile, bounded cache, interpreter fallback).

- **Legacy native bridge:** `lower_ir_to_uir` maps legacy SSA to UIR; `nyxo
  build --aot` uses UIR/MASM when `NYXO_AOT_BACKEND=uir` or no C compiler is
  present, otherwise the existing C backend. `NYXO_DUMP_UIR` dumps the module.
  Legacy range analysis marks unproven integer parameters as `Rep::Big`, so
  parameterised source functions become `BigInt` and run in the UIR
  interpreter while JIT/AOT explicitly reject them.
- **`nyx_aig` bridge:** all live AIG nodes lower to UIR (`run_uir`,
  `NYXO_AIG_BACKEND=uir|unified`); `run_legacy` stays explicit and is the
  default without the switch. Protocol 7.0 confirms bit-identical fingerprints
  for all 8 legacy/UIR pairs (and all 36 internal pair rows across five sides);
  on primary `m7`, UIR is faster on 4 pairs (`mlp_relu` -19.56%, softmax
  -5.96%, LayerNorm -5.53%, `fused_elementwise` -0.64%) and slower on 4
  (matmul +15.69%, embedding +40.73%, RMSNorm +1.86%, attention +5.05%).
  Legacy `nyx_aig::exec::eval_fused` now delegates to the shared
  `nyx_uir::eval::eval_fused` via `map_expr`.
- **Strategy and CLI:** `nyxo coverage <file> [--json]` and `nyxo strategy
  <file> [--override auto|interpreter|jit|tensor|gpu|aot] [--run] [--json]
  [--specialize] [--hot N] [--no-native] [-o PATH]` report/execute through the
  shared strategy engine. `Gpu` is not faked: UIR execution is CPU-only and
  the override records a fallback note; standalone AOT requires a zero-argument
  scalar entry and otherwise reports explicit unsupported errors.
- **Project Eternity optimizations (commit `0894692`, historical):** direct F64
  tensor slice kernels, a tiled vector-slot fused elementwise evaluator (flat
  slot ops, tile 256, at most 64 slots, recursive fallback), a broadcast-aware
  fusion cost check (declines fusion when any leaf needs multi-dimensional
  broadcasting) and a reusable interpreter phi buffer replacing per-back-edge
  `HashMap` allocation. Historical Protocol 6.0: 6 WIN / 12 LOSS / 6 TIE + 1
  NYXO-ONLY (two MLP wins contaminated and not cited).
- **Mission 7 additions (ADR-0029):** `nyx_tensor::vecmath` provides
  runtime-dispatched AVX1/SSE2/SSE4.x FP (no AVX2/FMA, no 256-bit integer
  intrinsics) plus scalar fallback kernels for elementwise math and F32<->F64
  conversion; `nyx_uir::eval::eval_fused` borrows contiguous F32/F64 leaves,
  widens F32 in tiles, reuses thread-local scratch and writes outputs directly;
  F64 `exp`/`tanh`/`sigmoid`/`silu` tensor ops route through `vecmath`
  (bit-identical fused vs unfused); AVX1+scalar F32 softmax/LayerNorm/RMSNorm
  row kernels; embedding borrows native index slices; `CompiledGraph` caches
  validated input specs/stats with borrowed interpreter operands. Protocol 7.0
  primary `m7`: 12 WIN / 3 LOSS / 9 TIE + 1 NYXO-ONLY (25/25 rows, 332 checks,
  11/11 global, 9/9 audit); strict losses remain interpreter `sum_loop`,
  BigInt factorial-50 and the CPU training step; fused `elem_chain` is 52.45%
  faster than unfused.
- **Honest limits:** UIR has no GPU backend; BigInt, tensors, containers,
  closures, exceptions and print/IO are ineligible for JIT/AOT (AOT only
  supports constant-string `Print`); `nyxo.ai` and training do not lower to
  UIR (`lowered_to_uir=false`); the UIR interpreter still loses to CPython on
  the measured scalar sum and BigInt loops; runtime tier geomean is 0.695734;
  memory planning reports no slot reuse / no peak reduction in the measured
  fused row; CUDA is not compiled/tested and OpenCL is inference-only; shared
  host contention, the `m6_frozen` re-measurement discrepancy and the JIT
  methodology anomaly are disclosed. See
  [`../NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md`](../NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md),
  [`../NYXO_PROJECT_ETERNITY_FINAL_REPORT.md`](../NYXO_PROJECT_ETERNITY_FINAL_REPORT.md),
  `benchmarks/ai/results/comparison_m7.md`,
  `benchmarks/ai/results/comparison_m6.md` and
  `benchmarks/ai/results/comparison_m5.md`.

## High-level AI workflow (`nyxo.ai`, Mission 4)

```python
import nyxo.ai as ai

model = ai.Sequential([ai.Dense(2, 16), ai.GELU(), ai.Dense(16, 3)])
model.compile(optimizer=ai.AdamW(lr=0.03), loss=ai.CrossEntropy(), metrics=["accuracy"])
data = ai.Dataset.from_csv(".tmp/mission4/a_classification.csv", target="label", normalize=True)
history = model.fit(data, epochs=80, batch_size=8, verbose=False, seed=7)
```

`nyxo.ai` is the Mission 4 high-level stdlib (64 direct names, 17 submodules:
`tensor`, `autograd`, `nn`, `optim`, `losses`, `data`, `models`, `inference`,
`agents`, `vector`, `train`, `device`, `graph`, `formats`, `vision`, `audio`,
`video`). The four lines perform real forward passes, backward passes and
optimizer parameter updates on the interpreter/VM tier 3; `compile`, `fit`,
`evaluate`, `predict`/`predict_classes`/`predict_proba`, `summary`,
`save`/`ai.load_model`, `save_checkpoint`/`load_checkpoint` (format
`nyxo.model.v1`, magic `NYXOMOD1`), `Dataset` (`from_csv`, `from_json`,
`from_jsonl`, `from_arrays`, `from_tensor`, `from_images`, `from_text`; split,
shuffle, normalize, take/head/tail, batch/batches, to_dict), SGD/Adam/AdamW,
8 losses including label smoothing, schedules, early stopping, metrics,
BatchNorm1D, LoRA `attach_lora`/`merge_lora`, and `vision`/`audio`/`video`
helpers over `nyx_media` are available. Limits: `nyxo.ai` is not supported by
native AOT, `audio.transcribe`/`audio.speak` raise `NotImplementedError`,
saving a model with unmerged LoRA adapters raises `NotImplementedError`, and
custom `ai.Model` subclass checkpoint save/load is explicitly unsupported
(the built-in model graph checkpoints). `nyxo ai check` is a front-end parse
check, not AI semantic analysis or graph capture.

CLI: `nyxo ai init [dir]`, `check <file>...`, `devices`, `doctor [path]`,
`benchmark [--quick]`, `train <file> [--epochs --batch-size --lr --checkpoint
--resume --quiet]`, `infer <file> [--input --checkpoint --max-new-tokens
--temperature --top-k --top-p --seed --quiet]`. All accept `--json` where
documented; `train` and `infer` execute the file on tier 3.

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
  made (no `nyx_aig` GPU graph benchmark row exists; the 12 benchmark GPU rows
  in Protocol 3.0 measure raw OpenCL operations and are NYXO-ONLY).
- The native AOT compiler (`nyxo build --aot`) accepts a CPU-only subset of
  `nyx_ai`: tensors, creation functions, elementwise operators/activations,
  views, reductions, softmax, matmul, concat/split and introspection, with
  static validation, device/branch folding and f32 elementwise fusion
  (`examples/ai/09_aot_tensors.nyx`). `Var`/autograd, `nn`, `optim`, `losses`,
  `formats`, `agents`, `data` and `graph` are rejected by AOT and run on the
  tiered interpreter/VM; AOT has no OpenCL backend (`gpu_available()` folds to
  `False`). The Mission 4 `nyxo.ai` stdlib is also interpreter/VM-only and is
  not accepted by AOT.
- Protocol 7.0 (Mission 7) matched results on the reference host (see
  `benchmarks/ai/MISSION_7_SCORECARD.md`, `mission7_manifest.json`,
  `benchmarks/ai/results/comparison_m7.md`, `benchmarks/ai/AI_BENCHMARK_PROTOCOL_7.md`
  and [`../NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md`](../NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md);
  25 rows, 24 matched against the pinned manual CPython 3.14.7/NumPy 2.5.2
  reference generator, 1 AOT row NYXO-ONLY, 332/332 row checks, 11/11 global,
  9/9 audit, `audit_ok=true`, 4 blocks x 5 sides at 30 reps/run): primary `m7`
  **12 WIN / 3 LOSS / 9 TIE / 1 NYXO-ONLY / 0 INVALID**; tier geomeans
  (matched): runtime 0.695734 (n=5), native 13.962046 (n=2), end-to-end
  0.465432 (n=1), integrated 1.666976 (n=16). Strict losses: interpreter
  `sum_loop`, BigInt factorial-50 and the CPU training step. Contrasts and
  host counterfactuals are attribution only: total `m7`/`m6_frozen` 16F/3S/6NSD
  (geomean 2.223529), code 12/4/9 and 15/0/10, methodology 10/8/7 and 11/2/12;
  all 36 internal pairs fingerprint-identical. Shared-host contention, the
  `m6_frozen` re-measurement discrepancy (2/15/7 + 1 vs historical 6/12/6 + 1)
  and the JIT methodology anomaly are disclosed in `comparison_m7.md` and the
  protocol.
- Historical Protocol 6.0 (Project Eternity) matched results on the reference
  host (`MISSION_6_SCORECARD.md`, `mission6_manifest.json`,
  `results/comparison_m6.md`, `AI_BENCHMARK_PROTOCOL_6.md`,
  `../NYXO_PROJECT_ETERNITY_FINAL_REPORT.md`): 25 rows, 24 matched, 1 AOT row
  NYXO-ONLY, 307/307 row checks, 9/9 global, 9/9 audit, `audit_ok=true`:
  **6 WIN / 12 LOSS / 6 TIE / 1 NYXO-ONLY**; the two `mlp_relu` wins are
  contaminated by a disclosed Python reference timing anomaly (0.6-39.3 ms
  samples) and are not cited, leaving an honest non-anomalous record of 4 WIN
  / 12 LOSS / 6 TIE. Tier geomeans: runtime 0.5480 (n=5), native 14.2786
  (n=2), end-to-end 1.0627 (n=1), integrated 0.7184 (n=16).
- Historical Protocol 5.0 (Mission 5) matched results on the reference host
  (see `benchmarks/ai/MISSION_5_SCORECARD.md`, `mission5_manifest.json`,
  `benchmarks/ai/results/comparison_m5.md`, `benchmarks/ai/AI_BENCHMARK_PROTOCOL_5.md`
  and `NYXO_PROJECT_OMEGA_FINAL_REPORT.md`; 25 rows, 24 matched against manual
  CPython 3.14.7/NumPy 2.5.2 references, 1 AOT row NYXO-ONLY, 307/307 row
  checks, 9/9 global, 9/9 audit, `audit_ok=true`, 4 ABBA blocks at 30
  reps/run): **5 WIN / 19 LOSS / 0 TIE / 1 NYXO-ONLY**. Tier geomeans
  (matched): runtime 0.2876 (n=5), native 14.3542 (n=2), end-to-end 0.6049
  (n=1), integrated 0.4435 (n=16). All 19 losses and the fusion/AIG->UIR pair
  regressions are disclosed in the report and `comparison_m5.md`.
- Historical Protocol 4.0 (Mission 4) matched results on the reference host
  (see `benchmarks/ai/MISSION_4_SCORECARD.md`, `mission4_manifest.json`,
  `benchmarks/ai/results/comparison_m4.md`, `benchmarks/ai/AI_BENCHMARK_PROTOCOL_4.md`
  and `NYXO_MISSION_4_FINAL_REPORT.md`; 11 rows, 10 matched against manual
  NumPy 2.5.2/OpenBLAS 0.3.34 float32 references, 1 AVI-encode row NYXO-ONLY,
  125/125 row checks, `audit_ok=true`, 4 ABBA blocks at 30 reps/run): **3 WIN
  / 4 LOSS / 3 STATISTICAL TIE / 1 NYXO-ONLY** — native geomean S 0.6736
  (n=1: BN forward loss 0.6736); integrated geomean 0.9450 (n=7: CE
  label-smoothing forward win 1.0127, GQA forward win 1.2038, block forward
  win 2.4144; BN1d forward_train loss 0.5347, CE backward loss 0.4776; MHA
  forward tie 0.9954, LoRA linear forward tie 0.8998); end-to-end geomean
  0.5414 (n=2: BN1d train step loss 0.2879, block train step tie 1.0180).
  Four losses are disclosed; no PyTorch/TensorFlow/JAX/PEFT/C++/GPU baseline
  was available. `nyx_ai` (inherited API) and `nyxo.ai` differ: the former is
  unchanged apart from M4 layer additions in `nyx_nn`; the latter is new.
- Historical Protocol 3.0 (Mission 3) matched results on the reference host (see
  `benchmarks/ai/MISSION_3_SCORECARD.md`, `mission3_manifest.json`,
  `benchmarks/ai/results/comparison_m3.md`, `benchmarks/ai/RESULTS.md` and
  `NYXO_AI_PERFORMANCE_MISSION_3_REPORT.md`; 75 rows, 75/75 validation PASS,
  785 checks, 0 failed, 4 ABBA blocks pooled, 59 WIN / 1 LOSS / 3 TIE over 63
  matched + 12 GPU NYXO-ONLY): domain A 11/12 wins + 1 tie, geomean S = 1.577
  (tensor 7/8 wins + LayerNorm tie; quantized matmul 3/3 wins S = 1.608 /
  1.525 / 1.502 against pre-dequantized OpenBLAS SGEMM with unequal work
  disclosed; fused attention 1/1 S = 2.029); domain B 9/9 wins, geomean 3.441
  vs manual NumPy training references; domain C 16/16 wins, geomean 5.421 (13
  rows vs ONNX Runtime 1.30.0 including all model/engine rows, plus 2
  quantized-model rows and 1 SSE row vs manual NumPy/stdlib references);
  domain D 13/15 wins + 1 loss + 1 tie, geomean 1.651 (tokenizer 1.205, JSON
  1.702, exact vector 1.325 win / filtered vector 0.971 tie, retriever 4.258 /
  4.142 wins, ANN search/persistence 4 wins, ANN incremental update 0.0187
  loss, media 4/4 wins); domain E 5/6 wins + 1 tie, geomean 2.029; domain F
  5/5 wins vs pandas 3.0.5, geomean 2.128. The 25 new matched rows use manual
  independent NumPy/stdlib references; no PyTorch/transformers, FAISS/hnswlib,
  Polars/DuckDB/PyArrow, external SSE/agent framework or hosted LLM provider
  comparison exists on this host.
- Historical Protocol 2.5 pooled results on the reference host (superseded;
  see `benchmarks/ai/results/comparison.md` and the historical results section
  of `benchmarks/ai/RESULTS.md`; 75 rows, 14 protocol self-checks PASS, 13/38
  matched rows won): domain A 4/12 wins, geomean S = 0.954 (tensor 3/8: bmm
  1.416, softmax 1.093, LayerNorm 1.101; quantized matmul 0/3 with S =
  0.584/0.894/0.723 against pre-dequantized OpenBLAS SGEMM; fused attention
  1/1 S = 2.727 vs a materialised reference); domain B 9 NYXO-only rows
  (including gradcheck, LoRA, accumulation and checkpoint rows); domain C 2/13
  wins, geomean S = 0.485 vs ONNX Runtime 1.30.0 (`engine.decode_step` S =
  2.124 win, `engine.generate` S = 2.043 win; module rows and `engine.forward`
  0.855 lose, plus 3 NYXO-only rows: 2 quantized models and SSE); domain D 5/8
  wins, geomean S = 0.984 (tokenizer 1.244, JSON 2.324, vector 1.921, filtered
  vector 1.100, media resize 3.751; losses: media PNG decode 0.321, media
  log-mel 0.307, media PNG encode 0.388; plus 7 NYXO-only rows: 2 retriever +
  5 ANN); domain E 6 NYXO-only rows (4 prior + 2 tool-batch); domain F 2/5
  wins vs pandas 3.0.5, geomean S = 1.023 (CSV read 2.731, group-by 1.864
  wins; filter 0.732, sort 0.984 close, inner join 0.306 losses); 12 GPU rows
  NYXO-only.
- `nyx_data` is a Rust API and benchmark harness (`nyx_ai` exposes no
  columnar/table binding; Mission 4 adds `nyxo.ai.Dataset` over CSV/JSON/JSONL
  and arrays/tensors/images/text, not the relational operators): flat scalar
  columnar tables only (Int/Float/Bool/Str + nulls), CSV
  (RFC 4180, type inference, quoted numerics), flat JSONL, filters, stable
  sort, single-key hash group-by with Sum/Mean/Min/Max/Count/CountAll, hash
  inner/left join on identical key types, seeded split. No Parquet/ORC/Arrow,
  streaming/out-of-core, SQL, arbitrary parallel operators (a bounded
  persistent worker pool only accelerates large deterministic gathers),
  datetime/decimal/list types, or secondary index. The five benchmark rows
  cover only the documented workloads; filter/sort/join lost to pandas in the
  historical Protocol 2.5, while all five rows now win in Protocol 3.0
  (geomean S = 2.128).
- Training is F32-only and `Trainer::new` rejects non-F32 models; mixed
  precision/AMP and loss scaling are not implemented. `nyx_autograd::gradcheck`
  is a public Rust API (not wrapped in the `nyx_ai` runtime bridge).
- Quantization is weight-only inference (INT8/INT4, per-tensor/per-channel/
  group, symmetric/affine) with a hybrid fused kernel (panel-major f32 scratch
  panels + AVX1 4x16 GEMM microkernels for M>=8, direct packed accumulation
  otherwise) and a per-weight packed-panel cache (`QuantPackedCache`); no
  activation quantization, integer GEMM or quantized training. The two
  quantized-model benchmark rows are matched against a manual independent
  NumPy dequantize+SGEMM reference (and self-checked against the NYXO f32
  engine); no external quantized runtime is installed offline.
- `nyx_media` is a Rust API subset; Mission 4 exposes `nyxo.ai.vision/audio/
  video` over it (`nyx_ai` itself has no media binding): PNG (8-bit,
  non-interlaced, 1/2/4/8-bit greyscale and palette), BMP 24/32 BI_RGB,
  PPM/PGM, WAV PCM/float/extensible, linear resampling, radix-2
  FFT/STFT/log-mel/MFCC only, and uncompressed 24-bit RGB AVI
  (`video.rs`, max 200,000 frames; temporal sampling + patch embedding, not a
  learned audio-visual model). 16-bit/interlaced PNG, JPEG/WebP/GIF,
  MP3/FLAC/Opus and compressed video codecs are explicitly rejected; there is
  no ASR or TTS (`audio.transcribe`/`audio.speak` raise `NotImplementedError`).
  All four inherited media benchmark rows win in Protocol 3.0 (image geomean
  2.062, log-mel 3.486); the M4 AVI encode row is NYXO-ONLY (1.2667 ms,
  727.82 MB/s, 8/8 checks). Three of four media rows lost in the historical
  Protocol 2.5.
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
  `nyx_ai.agents` in the interpreter. In Protocol 3.0 the five ANN rows and two
  vector-search rows are matched against manual independent NumPy/stdlib
  references (exact flat index and O(1) flat updates), not FAISS/hnswlib
  (absent offline); the incremental-update row is a genuine loss because HNSW
  structural mutations are compared with O(1) flat updates, and the
  persistence row uses a 128-vector index. The two retriever rows are matched
  against a manual Python retriever reference.
