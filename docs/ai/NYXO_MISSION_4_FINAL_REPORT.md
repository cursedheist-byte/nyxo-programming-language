# NYXO Mission 4 — Project Apollo: Final Report

**The state of the language after Mission 4: the four-line AI workflow, its native implementation, the Protocol 4.0 evidence, and the gaps that remain**

| Field | Value |
|---|---|
| Repository | `https://github.com/cursedheist-byte/nyxo-programming-language` (branch `main`) |
| Mission 3 baseline | `6c718868f862d6f28cf886811ff9563e4d31beaa` (`6c71886`) |
| Mission 4 implementation range | 12 commits, `66496f7`…`eea2d3f31739a7ad2d83e8e66e11a408f6145f31` (`eea2d3f`); 73 files, +30,107 / -38 lines |
| Report date | 2026-12-29 |
| Active benchmark protocol | Protocol 4.0, `benchmarks/ai/benchmark_protocol_m4.json`, SHA-256 `559eec70775c6b7669e768dd0a38c58d06c0329142376c5c08d3f503facf7f40` (67,330 bytes) |
| Official Protocol 4.0 campaign | 4 ABBA blocks, 2026-12-29 10:58:21.716114 → 10:58:39.779091 UTC; comparison generated 2026-12-29T10:59:46+00:00 |
| Protocol 4.0 outcome | 11 rows: 10 matched + 1 NYXO-ONLY; **3 WIN / 4 LOSS / 3 STATISTICAL TIE / 0 INVALID**; 125/125 row checks, 7/7 global checks, 7/7 audit checks |
| Historical protocols (unchanged) | Protocol 2.5 `benchmarks/ai/benchmark_protocol.json` SHA-256 `ebcefe0ab359b0ecd471f6711e53ddcd2baafbefeb18f8a7aaf7e0488df88b7e`; Protocol 3.0 `benchmarks/ai/benchmark_protocol_m3.json` SHA-256 `572005a9f816c3d51a58b6fc037dc71bafaa146035d34a703f92fccc454bd68c` |
| Frozen runtime (unchanged) | `release/nyxo.exe`, 14,569,919 bytes, SHA-256 `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13` |
| Evidence CLI used for examples | `E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe`, 19,524,519 bytes, SHA-256 `66c238393d840ebbd5091cf128a604886019cfcdff075d863980d25925af4c7c` (rebuilt from `eea2d3f`; not copied over the frozen `release/` binary) |
| Workspace test gate | `cargo test --offline --workspace`: 63 result lines, **464 passed, 0 failed, 0 ignored** |
| Examples A–F | All six pass against the rebuilt release CLI; recorded run 2026-12-29T11:22:53Z at commit `eea2d3f`; total example wall time 1.288 s plus CLI infer checks |
| Companion final report | `docs/ai/NYXO_MISSION_4_FINAL_REPORT.md`; byte-identical copy on the Windows Desktop as `NYXO_MISSION_4_FINAL_REPORT.md` |

## Scope, method and what is actually new

Mission 4's new implementation is concentrated in five places: the high-level
`nyxo.ai` standard library built directly on the existing native stack
(`crates/nyx_runtime/src/ai/nyxo/*`, +6,825 lines across six new files, plus
changes in `crates/nyx_runtime/src/ai/{mod,nn}.rs`, +487/-11), new neural-network
components in `nyx_nn` (+462/-19: `BatchNorm1d`, label-smoothed cross-entropy,
`MultiHeadAttention`, `GQA`, `TransformerBlock`, LoRA on `Linear`), a video
module in `nyx_media` (+619: uncompressed 24-bit AVI encode/decode, temporal
sampling, video tensors and patch embeddings), `nyxo ai` CLI subcommands
(`crates/nyxo_cli`, +699), VS Code AI features (+442/-6), six executable
examples A–F (+1,211), and a new, separately frozen Protocol 4.0 benchmark
suite (+17,048/-2 under `benchmarks/ai`). `Cargo.lock` grew by two lines only
to list the existing workspace crates `nyx_data` and `nyx_media` as
dependencies of `nyx_runtime`; no new external package was introduced.

Mission 4 did **not** rewrite the inherited Mission 3 subsystems. In
`6c71886..eea2d3f`, `crates/nyx_tensor`, `crates/nyx_autograd`,
`crates/nyx_agents`, `crates/nyx_aig`, `crates/nyx_data`, `crates/nyx_json` and
`crates/nyx_frontend` have **zero diff**. Their capabilities, benchmarks and
limitations described in this report are therefore the state inherited from
Mission 3, not newly built work. The M4 benchmark reference side is independent
manual float32 NumPy 2.5.2 code, not PyTorch, TensorFlow, JAX, PEFT, OpenCV,
ffmpeg or any other external AI framework; those frameworks are not installed
on this host and are never credited with NYXO measurements. Losses and
statistical ties are reported as such throughout.

## 1. Final language architecture

NYXO remains a layered Rust workspace with a Python-compatible front end, a
tiered runtime, a native AOT compiler for a documented subset, a CLI, a VS Code
extension, and a native AI stack. Mission 4 adds a thin, cohesive high-level
AI surface as a first-class namespace rather than a separate package or a
wrapper around an external runtime.

```text
.nyx source
  -> nyx_frontend (lexer, parser, AST, diagnostics; unchanged in M4)
  -> nyx_runtime
       tiers: interpreter (T0) / bytecode VM + integer specialization (T1-2)
              / x86-64 JIT for hot pure-integer code (T3) / AOT subset
       nyxo.ai bridge: crates/nyx_runtime/src/ai/nyxo/{mod,spec,dataset,train,device,media}.rs
         -> nyx_nn (layers, losses, optimisers, transformer, LoRA, formats)
              -> nyx_autograd (reverse-mode tape, gradcheck; unchanged in M4)
                   -> nyx_tensor (CPU kernels, OpenCL gpu module; unchanged in M4)
         -> nyx_data (columnar tables/CSV/JSONL; unchanged in M4)
         -> nyx_media (images, audio, new AVI video)
         -> nyx_agents / nyx_aig (agents, vector, RAG, graph; unchanged in M4)
  -> nyxo CLI (`nyxo ai init|check|devices|doctor|benchmark|train|infer`)
  -> VS Code extension (CLI-backed commands, completions, hovers, snippets)
```

| Crate | Responsibility | M4 diff (`6c71886..eea2d3f`) |
|---|---|---|
| `nyx_frontend` | Lexing, parsing, AST, diagnostics | 0 |
| `nyx_tensor` | Tensor storage, 11 dtypes, CPU kernels, runtime AVX1 dispatch, OpenCL inference module | 0 |
| `nyx_autograd` | Reverse-mode automatic differentiation, `Var`, `gradcheck` | 0 |
| `nyx_nn` | Layers, losses, optimisers, transformer, tokenizer, inference/quantization, formats | +462 / -19 (4 files) |
| `nyx_agents` | Agents, tools, providers, workflows, RAG, vector/ANN search | 0 |
| `nyx_aig` | Graph IR, optimisation passes, memory planning, CPU/OpenCL graph execution | 0 |
| `nyx_data` | Typed columnar tables, CSV/JSONL, filter/sort/group/join/split | 0 |
| `nyx_media` | Image/audio preprocessing; M4 adds AVI video encode/decode and helpers | +619 / -0 (3 files) |
| `nyx_json` | Dependency-free JSON value/parser/serializer with nesting limit | 0 |
| `nyx_runtime` | Interpreter, VM/JIT, runtime bridge; M4 adds the `nyxo.ai` modules and layer bindings | +9,624 / -11 (18 files) |
| `nyxo_cli` | CLI; M4 adds `nyxo ai` subcommands | +699 / -0 (2 files) |
| `editors/vscode` | VS Code language support; M4 adds `nyxo.ai` commands, completions, hovers, snippets, diagnostics | +442 / -6 (6 files) |

### 1.1 The `nyxo.ai` namespace

`nyxo.ai` is implemented in `crates/nyx_runtime/src/ai/nyxo/mod.rs`. It exports
**64 direct names** (`ai_items()`, `mod.rs:59-132`) and **17 submodule
namespaces** (`SUBMODULES`, `mod.rs:38-56`): `tensor`, `autograd`, `nn`,
`optim`, `losses`, `data`, `models`, `inference`, `agents`, `vector`, `train`,
`device`, `graph`, `formats`, `vision`, `audio`, `video`. The modules are also
reachable as both `nyxo.ai.<sub>` and `nyxo.<sub>` (`build_module`,
`mod.rs:260-281`; `module_for`, `mod.rs:284`). Attribute lookup, method calls,
static calls and construction dispatch through `get_attr`, `call_method`
(`mod.rs:360`), `static_call` (`mod.rs:404`) and `construct` (`mod.rs:424`).
Native objects are ordinary runtime values wrapping real Rust objects; they are
not stringly-typed stubs.

Direct names cover layer shortcuts (`Sequential`, `Dense`/`Linear`,
`Embedding`, `LayerNorm`, `BatchNorm1d`/`BatchNorm`, `RMSNorm`/`RmsNorm`,
`ReLU`, `Sigmoid`, `Tanh`, `SiLU`, `GELU`, `Softmax`, `Dropout`, `Flatten`,
`Conv2D`, `MaxPool2D`, `AvgPool2D`, `RNN`, `LSTM`, `MultiHeadAttention`/`MHA`,
`GQA`, `TransformerBlock`, `Model`, `Parameter`), inherited model/inference
objects (`ModelConfig`, `CausalLM`, `KvCache`, `Tokenizer`, `GenerationConfig`,
`TrainConfig`, `Trainer`, `QuantConfig`, `QuantizedCausalLM`,
`InferenceEngine`, `InferKvCache`), optimiser and loss specs (`SGD`, `Adam`,
`AdamW`; `CrossEntropy`, `SoftmaxCrossEntropy`, `NLL`, `MSE`, `MAE`,
`BCEWithLogits`, `BinaryCrossEntropy`, `Huber` and their aliases), `Dataset`,
`load_model` and `save_model`.

Execution tier honesty matters: the four-line high-level workflow and the
high-level `nyxo.ai` layers run on the interpreter/VM bridge, not through the
native AOT compiler. `nyxo ai check` is a front-end parse/lex check plus
`nyxo.ai` string detection, not an AI semantic type checker. `nyxo ai train`
and `nyxo ai infer` set the runtime tier to 3 and invoke a file's top-level
`train(...)`/`infer(...)` entry point through `run_file_call`
(`crates/nyx_runtime/src/lib.rs:193`). AOT support remains limited to the
pre-existing tensor-only subset described in §16.

## 2. Four-line AI development experience

The target experience is implemented as **four working lines after the import**
(five physical code lines including the import):

```python
import nyxo.ai as ai

model = ai.Sequential([ai.Dense(784, 256), ai.GELU(), ai.Dense(10)])
model.compile(optimizer=ai.AdamW(lr=0.001), loss=ai.CrossEntropy())
data = ai.Dataset.from_csv("train.csv", target="label")
model.fit(data, epochs=10, batch_size=64)
```

Model architecture is one line, compile configuration one line, dataset loading
one line and training one line. This is not a hard-coded demonstration: the
definitions live in real native objects and call paths. `model.compile` validates
and stores an optimizer, loss, metric list and optional LR schedule;
`Dataset.from_csv` parses the file through the native table/data stack before
converting columns into typed tensors; `fit` runs real forward/backward passes
and optimizer steps and returns a history dictionary.

### 2.1 Executable examples A–F (recorded release run)

Six deterministic `.nyx` programs live in `examples/ai/mission4/`; each uses
only the public API, prints a final `X_OK True` computed from actual checks, and
was re-run against the rebuilt release CLI at `eea2d3f` on 2026-12-29.

| Example | File (physical / code lines) | What is exercised | Recorded result |
|---|---|---|---|
| A Classification | `a_classification.nyx` (68 / 54) | Synthetic 3-class CSV (48 rows), `Sequential(Dense, GELU, Dense)`, `AdamW` + `CrossEntropy(label_smoothing=0.02)`, `fit`, `evaluate`, `predict_classes`, `predict_proba`, save/reload | 371 params; train loss 0.9285 → 0.0803; train acc 0.7222 → 1.0; val acc 1.0; reload loss/predictions equal; `A_OK True`; 0.088 s |
| B Regression | `b_regression.nyx` (90 / 68) | Synthetic regression CSV (84 rows) plus arrays; MSE, Huber, MAE; metrics `mse`/`mae`; checkpoint round-trip | MSE 3.9089 → 0.00069 (val 0.00153); Huber 1.1941 → 0.00083; MAE 1.6513 → 0.0419; reload prediction max diff 0.0; `B_OK True`; 0.371 s |
| C Image classification | `c_image_classification.nyx` (76 / 58) | 16 PNG 8×8×1 images written by the script, `Image`/`Image.open`/resize/to_tensor, `Dataset.from_images`, `Conv2D`/`ReLU`/`MaxPool2D`/`Flatten`/`Dense`, single-image inference | 402 params; loss 0.6133 → 0.0; train/val acc 1.0; reload equal; single-image logits `[-7.934, 8.3039]`, class `[1]`; `C_OK True`; 0.070 s |
| D Tiny transformer LM | `d_transformer_lm.nyx` (96 / 74) | Character corpus `abcdefgh`, `Dataset.from_text(seq_len=10, stride=3)`, `Embedding` + `TransformerBlock` (GQA + SwiGLU) + `Dense`, token-level cross-entropy, greedy generation, checkpoint round-trip | 56 windows (40 used), vocab 8, 2,216 params; loss 1.5173 → 0.0; acc 0.51 → 1.0; greedy continuation `ghabcdefghabcdef`; reload params/eval/logits/generation equal; `D_OK True`; 0.616 s |
| E LoRA fine-tune | `e_finetune_lora.nyx` (107 / 77) | Frozen base saved/reloaded, `attach_lora(rank=4, alpha=8.0)` on output `Dense`, flipped-label fine-tune, frozen-hidden check, unmerged-save guard, `merge_lora()` then save/reload | Base 354 params, source acc 1.0, new-task loss 10.4315 / acc 0.0; adapter 482 params (72 adapter); adapter loss 7.8782 → 0.0002, adapted acc 1.0; frozen hidden unchanged; unmerged save raises `NotImplementedError`; after merge 354 params, reload predictions equal, adapted acc 1.0; `E_OK True`; 0.109 s |
| F Inference | `f_inference.nyx` (96 / 72) | `ai.load_model` of saved 62-param checkpoint, batch/row inference, probability sums, batch-vs-single consistency, missing-checkpoint `OSError`, CLI `infer(...)` entry point | batch vs single max diff 0.0; argmax == `predict_classes`; missing checkpoint raises `OSError`; `infer(-1,-1)=0`, `infer(1,1)=1`; `F_OK True`; 0.034 s |

The runner `examples/ai/mission4/run_examples.py` also invoked the real CLI
entry point twice: `nyxo ai infer examples/ai/mission4/f_inference.nyx --input
"0.8,0.9" --checkpoint .tmp/mission4/f_model.nyxk --quiet` printed `1` and
`--input "-0.9,-0.8"` printed `0`, both exit 0 in 0.013 s. Recorded artifacts:
`examples/ai/mission4/results/EXAMPLES_M4_RESULTS.md` and
`examples/ai/mission4/results/examples_m4_results.json`.

### 2.2 CLI and editor workflow

`nyxo ai` (`crates/nyxo_cli/src/main.rs:659-1150`) implements seven real
subcommands: `init` (project scaffold, invoked through
`tooling::ai_scaffold`, `tooling.rs:1359`), `check` (parse diagnostics,
`crates/nyxo_cli/src/main.rs:769`), `devices` (detected vs usable devices), `doctor`
(hardware, backends, dependencies, models, media, limitations; JSON option),
`benchmark` (real timed native sanity rows; `--quick` uses 5 reps, full mode 30
reps and a 512×512 matmul), `train` (top-level `train(...)` entry point with
epochs/batch-size/lr/checkpoint/resume options) and `infer` (top-level
`infer(...)` with input, checkpoint, generation and sampling options). Flags
accept both `--flag value` and `--flag=value`. The VS Code extension exposes
five AI commands (`nyxo.aiInit`, `nyxo.aiCheck`, `nyxo.aiDoctor`,
`nyxo.aiDevices`, `nyxo.aiBenchmark`), 12 AI snippets (including `nyxai4` for the
four-line workflow) and AI hovers/completions/diagnostics; its headless smoke
test passes (16 total commands).

### 2.3 Errors are explicit and actionable

Probes against the release CLI all exit 1 and print the error type, line-numbered
traceback and source caret. Representative messages:

| Situation | Error (exact excerpt) |
|---|---|
| `fit` before `compile` | `RuntimeError: model is not compiled; call model.compile(optimizer=..., loss=...) first` |
| `compile` without loss | `TypeError: compile() missing required argument: 'loss' (e.g. loss=ai.CrossEntropy())` |
| Unknown `fit` keyword | `TypeError: fit() got an unexpected keyword argument 'bogus'` |
| Missing CSV target column | `KeyError: column 'missing' not found; available columns: a, b` |
| Explicit CUDA request on this build | `RuntimeError: CUDA device 'cuda' is not available on this host: CUDA backend is not compiled into this build (no CUDA kernels); CUDA driver 9.1 reports 1 device(s): GeForce GT 730 (4096 MiB, compute capability 2.1). Use the OpenCL GPU backend (nyx_tensor::gpu) or CPU.` |
| Save with unmerged LoRA | `NotImplementedError` directing the user to `merge_lora()` or `state_dict()` (`train.rs:513-515`) |

The curated error suite is
`errors_are_clear_and_never_silent` (`crates/nyx_runtime/tests/nyxo_api.rs:583`),
which covers not-compiled, missing loss/optimizer, unknown kwargs, unknown
metrics, invalid loss/metric combinations, CUDA, unsupported operations and
bad data; it asserts every case raises a non-empty actionable message.

### 2.4 Honest boundaries of the experience

The datasets are small and synthetic, chosen to prove mechanics and numerical
behaviour, not open-domain model quality. The example timings are supplementary
UX/correctness checks and are excluded from Protocol 4.0 verdicts. `fit` and
`evaluate` use scalar losses (`reduction="none"` is rejected with an actionable
error). High-level training is CPU only in this build; `model.to("cuda")` fails
loudly (§5). No semantic AI type checking exists behind `nyxo ai check`, and no
VS Code GUI session was exercised (headless smoke only).

## 3. Tensor engine

The tensor engine is the inherited `nyx_tensor` crate (zero diff in Mission 4),
documented in `crates/nyx_tensor/src/lib.rs:1-64`. It is dependency-free and
provides:

- a strided, copy-on-write tensor with views, broadcasting and reshaping;
- 11 numeric data types (`F16`, `BF16`, `F32`, `F64`, `I8`, `I16`, `I32`, `I64`,
  `U8`, `U32`, `Bool`; `DType::ALL`), including IEEE-754 float32/float64,
  binary16 and bfloat16;
- 64-byte aligned owned storage (`BUFFER_ALIGNMENT`, `lib.rs:48`);
- runtime-dispatched AVX1 f32 kernels with scalar fallback, tiled and
  multithreaded matrix multiplication for large shapes;
- elementwise, reduction, softmax/log-softmax, activation, normalization,
  convolution, pooling and embedding kernels (`lib.rs:20-35`);
- a separately exposed dynamic OpenCL 1.1 GPU module for explicit GPU execution
  (see §5); CUDA device requests fail explicitly and are never presented as GPU
  execution.

Mission 4 consumes the engine through `nyx_autograd` and `nyx_nn` and exposes it
to scripts via `nyxo.tensor`; it adds no new tensor kernels. The new benchmark
row `m4.native.batch_norm_forward` calls the pre-existing
`nyx_tensor::nn_ops::batch_norm` directly (no autograd graph, no running-stat
update); the integrated and end-to-end rows exercise the new `nyx_nn` consumers
of the engine. Measured quick sanity figures from the rebuilt CLI
(`nyxo ai benchmark --quick`; 1 warm-up, 5 reps, default single-threaded pool
reported by that command) were:

| Quick row | Mean | Min | Metric |
|---|---:|---:|---|
| `matmul.f32.256x256` | 0.405 ms | 0.381 ms | 82.949 GFLOP/s |
| `softmax.f32.256x512` | 0.934 ms | 0.898 ms | 140.358 M element/s |
| `layernorm.f32.256x512` | 0.433 ms | 0.384 ms | 302.959 M element/s |
| `mlp.train_step.b32` | 0.165 ms | 0.154 ms | 193,868.896 samples/s |

These quick numbers are sanity checks, not matched comparisons; the frozen
Protocol 4.0 results are in §18.

## 4. CPU backend

The reference host is a shared Windows 10 Pro (10.0.19045) x86-64 workstation
with an Intel Core i7-3770 at 3.40 GHz (4 cores / 8 logical CPUs), 17,133,076,480
bytes RAM, and CPU features SSE2, SSE4.1, SSE4.2 and AVX true; AVX2, FMA and NEON
are false (`mission4_manifest.json` `hardware`). Both NYXO and Python reference
sides run on the same 8 logical CPUs. There is no CPU pinning, VM isolation or
external BLAS/MKL/OpenBLAS linkage inside NYXO; the host is shared and cannot be
quieted, which is visible in the untrimmed reference timing spikes reported in
§18.

Compiler and runtime configuration for the official rows:

| Item | Value |
|---|---|
| Rust compiler | `rustc 1.101.0 (4fe83d837 2026-12-22)`, LLVM 23.1.8; `cargo 1.101.0 (6b5fa4792 2026-12-16)` |
| Target | `x86_64-pc-windows-gnu` |
| Build command | `cargo build --release --offline -p nyx_ai_bench` |
| Release profile | workspace `Cargo.toml:24-26`: `lto = "thin"`, `codegen-units = 1`, default `opt-level = 3`, debug assertions/overflow checks off |
| Environment | `RUSTFLAGS`, `NYXO_NUM_THREADS`, `RAYON_NUM_THREADS` unset for the harness; Python children get `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8` |
| SIMD dispatch | runtime CPUID: `avx1-runtime` on this host; scalar fallback otherwise; no AVX2/FMA kernels enabled on this CPU |
| Thread pool | `nyx_tensor` persistent pool; default logical CPUs (8) when `NYXO_NUM_THREADS` is unset; row-level threading recorded in the protocol |
| `nyxo.ai` training device | `cpu`; `nyxo ai devices` reports `usable training devices: cpu (best: cpu)` |

CPU is the only usable training backend in this build. The Protocol 4.0
results show a mixed picture that must not be smoothed over: the native
BatchNorm forward kernel and its integrated/end-to-end forms **lose** to manual
NumPy (S = 0.6736, 0.5347 and 0.2879), label-smoothed cross-entropy backward
**loses** (S = 0.4776), while CE forward, GQA and the pre-norm transformer block
forward **win** (S = 1.0127, 1.2038, 2.4144); MHA forward, LoRA forward and the
full transformer-block training step are strict statistical ties. The CPU
`nyxo ai doctor` report records `logical_cpus=8 simd=avx1-runtime sse2=true
avx=true avx2=false fma=false neon=false`, `jit: enabled=true
code_cache_limit=8388608`.

## 5. GPU backend

GPU status is deliberately narrow and honest on this host: **no GPU rows exist
in Protocol 4.0**, and `nyxo.ai` selects CPU for training. The machine has an
NVIDIA GeForce GT 730 (2 compute units, 4096 MiB global memory, 49,152 B local
memory, OpenCL C 1.1, CUDA compute capability 2.1, driver 391.35 / CUDA 9.1).
OpenCL execution is real and available through the inherited
`nyx_tensor::gpu` and `nyx_aig::gpu` / `nyx_ai.graph.compile_gpu` float32
inference subset; it is not integrated into autograd, training, the four-line
`nyxo.ai` workflow or `nyxo.ai` device selection. CUDA is **not compiled** into
this build, so the CUDA probe reports the driver and device but marks CUDA
unavailable. There is no Vulkan or DirectML backend.

Exact `nyxo ai doctor` output for the GPU/ai sections after the media honesty
fix (`eea2d3f`):

```text
opencl_gpu: available=true devices=1 reason=1 usable OpenCL GPU device(s) discovered (execution must still be verified per context); CPU OpenCL device(s) excluded: Intel(R) Core(TM) i7-3770 CPU @ 3.40GHz [platform Intel(R) OpenCL]
  device[0]: GeForce GT 730 | NVIDIA Corporation | compute_units=2 | opencl_c=OpenCL C 1.1 | global_mem_mib=4096 | compiler=true
cuda: available=false driver_loaded=true driver_version=9010 devices=1 reason=CUDA backend is not compiled into this build (no CUDA kernels); CUDA driver 9.1 reports 1 device(s): GeForce GT 730 (4096 MiB, compute capability 2.1). Use the OpenCL GPU backend (nyx_tensor::gpu) or CPU.
  device[0]: GeForce GT 730 (4096 MiB, cc 2.1)
ai training device: cpu
ai backends: native_cpu=yes opencl_inference=yes cuda_tensors=no vulkan=no directml=no
```

`nyxo ai devices` (`device.rs:31-143`) reports:

```text
device    type    index  training  detected  details
cpu       cpu     0      yes       yes       native tensor engine (CPU)
cuda:0    cuda    0      no        yes       GeForce GT 730; memory=4096 MB; detected via driver but this build has no compiled CUDA tensor kernels; use 'cpu' (OpenCL inference is available via nyx_ai.graph.compile_gpu)
opencl:0  opencl  0      no        yes       GeForce GT 730; memory=4096 MB; OpenCL is a separate static-shape float32 inference backend (nyx_ai.graph.compile_gpu), not a tensor/training device

usable training devices: cpu (best: cpu)
```

Device selection is explainable and automatic where a usable device exists:
only devices that can actually execute training are offered, `device.best()`
returns `"cpu"` here, requested unavailable devices raise explicit errors (the
CUDA probe text above is also the error text surfaced by `model.to("cuda")`),
and the doctor/devices commands expose hardware detection, backend state and
limitations. Protocol 3.0's 12 GPU rows (raw OpenCL operations, NYXO-ONLY) are
historical, untouched and not rerun in Protocol 4.0. No comparison against
CUDA PyTorch/TensorFlow/cupy or any GPU framework is claimed because none is
installed or usable on this host. GPU training, GPU autograd, CUDA kernels and
a fair GPU framework comparison remain open priorities (§21, §25).

## 6. Autograd

Automatic differentiation is the inherited `nyx_autograd` crate (zero diff in
Mission 4; `crates/nyx_autograd/src/lib.rs:1-24`). It implements reverse-mode
differentiation with a `Var` wrapping a tensor plus a node in a dynamically built
computation graph, leaf gradients accumulated in `.grad` on `backward()`,
intermediate gradients retained only on request (`retain_grad()`), broadcast
gradient reduction over broadcast axes, dtype/shape checks, `no_grad`, and the
public finite-difference `gradcheck` API. Mission 4 did not rebuild or replace
this engine; it connected new higher-level layers and losses to it.

What Mission 4 added around autograd:

- `BatchNorm1d` (new in `nyx_nn/src/layers.rs:656-...`) participates in the
  training graph and carries running-mean/running-variance buffers for eval and
  checkpoint round-trip; the autograd-aware integrated forward and a full
  training step are measured in rows 1 and 2.
- Label-smoothed cross-entropy has forward and backward implementations
  (`layers` path via `nyx_nn/src/losses.rs:100`,
  `cross_entropy_loss_smoothed`), with a dedicated gradient/reference test
  `label_smoothed_cross_entropy_matches_reference_and_gradient`
  (`crates/nyx_nn/tests/optim_losses_test.rs`). Forward/backward rows 3/4 check
  numeric fingerprints and the declared loss value.
- `MultiHeadAttention`, grouped-query attention (`nyxo.ai.GQA`) and the pre-norm
  `TransformerBlock` (`RMSNorm` + GQA + SwiGLU) execute through `Var` graphs;
  row 8 runs a complete sequential block training step (zero_grad → forward →
  loss → reverse-mode backward → optimizer update) with 147,712 parameters.
- LoRA adapters on `Linear` freeze the base weights (`set_requires_grad(False)`
  / adapter-only parameters) and backpropagate only through the low-rank
  branch; Example E verifies the frozen hidden layer is unchanged while adapter
  parameters train and merge.

Correctness evidence is both unit-level and numerical: optimiser tests cover
SGD/Adam/AdamW closed-form and convergence behaviour, resume equivalence,
gradient clipping and frozen-parameter filtering, LR schedules, loss numerical
stability, label-smoothed CE reference/gradient; workspace tests pass 464/464.
Protocol 4.0's training-step rows enforce identical parameter counts across
blocks and sides, `loss_decreased == true`, and cross-side first/last loss
agreement within 1e-4 (row 2: 0.702104 → 0.689927; row 8: 22.492752 → 2.100718
on both sides). Limits: training is F32-only; `gradcheck` is a Rust API and is
not exposed as a `nyx_ai` runtime call (documented inherited limit); no GPU
autograd exists. Performance of backward paths is not uniformly good — CE
backward loses (S = 0.4776) and the BatchNorm step is slower than the reference
(§18).

## 7. Neural networks

Mission 4 extended `nyx_nn` (+462/-19 across four files) and bound the new
components into `nyxo.ai` (`crates/nyx_runtime/src/ai/nn.rs`, +450/-10 + bridge
changes). The network surface is layered: direct `nyxo.ai` constructors for
common layers; `nyxo.nn`, `nyxo.models`, `nyxo.inference`, `nyxo.optim`,
`nyxo.losses` submodules; and the inherited lower-level `nyx_ai` Rust/runtime
objects.

New or newly bound M4 neural-network work:

| Component | Implementation | Behaviour and evidence |
|---|---|---|
| `BatchNorm1d` / `BatchNorm` | `nyx_nn/src/layers.rs:656` (`new` at 669); runtime constructor `ai/nn.rs:681`, layer key handling `ai/nn.rs:1151,4198` | Training/eval modes, running statistics, buffers; covered by `batchnorm_training_eval_buffers_and_checkpoint` (`nyxo_api.rs:727`); benchmark rows 0–2 |
| Label-smoothed cross-entropy | `nyx_nn/src/losses.rs:100`; loss spec validation `nyxo/spec.rs:488-501` | `label_smoothing` accepted only for `CrossEntropy`/`SoftmaxCrossEntropy` in `[0,1]`; test `label_smoothing_loss_spec_and_training` (`nyxo_api.rs:799`); benchmark rows 3–4 |
| Multi-head attention / GQA | `nyx_nn/src/transformer.rs:404` (`MultiHeadAttention`), `:821` (`TransformerBlock`), `forward_block` `:899`, CausalLM `forward_tokens` `:1242`; M4 additions include GQA and the pre-norm block | `ai.MultiHeadAttention`/`ai.MHA`, `ai.GQA`, `ai.TransformerBlock`; test `attention_gqa_transformer_block_forward_and_checkpoint` (`nyxo_api.rs:863`); benchmark rows 5–8 |
| LoRA on `Linear` | `LoraParts` (`layers.rs:202`), `attach_lora` (`:292`), `merge_lora` (`:350`); runtime `ai/nn.rs:1445,1465` | `layer.attach_lora(rank, alpha=..., seed=...)`, `merge_lora()`, `state_dict()`, `set_requires_grad(False)`; only defined on `Linear` (clear error otherwise); unmerged adapter save raises `NotImplementedError`; `merge_lora()` folds adapters back into base weights; Example E verifies frozen base hidden state and merged reload equality |
| Custom `ai.Model` | `ModelObj` in `ai/nn.rs:1558`; `Sequential`/`Model` handling in `train.rs` | `ai.Model(layers=[...], forward=fn)` works for forward/fit/evaluate; checkpoint save/load of a custom model is explicitly unsupported (clear errors at `train.rs:664,948`); covered by `custom_model_forward_fit_evaluate_and_limits` (`nyxo_api.rs:921`) |

Layer inventory available through the high-level namespace includes Dense /
Linear, Embedding, LayerNorm, RmsNorm/RMSNorm, BatchNorm1d, ReLU, Sigmoid, Tanh,
SiLU, GELU, Softmax, Dropout, Flatten, Conv2D, MaxPool2D, AvgPool2D, RNN, LSTM
and the attention/transformer blocks, plus `Parameter` and `Sequential`.
Optimisers are `SGD` (momentum, dampening, weight decay, Nesterov), `Adam` and
`AdamW` (beta1, beta2, eps, weight decay; AdamW decoupled), with validation of
invalid hyperparameters (`nyxo/spec.rs:230-277`). Losses are `CrossEntropy`,
`SoftmaxCrossEntropy`, `NLL`, `MSE`, `MAE`, `BCEWithLogits`,
`BinaryCrossEntropy` and `Huber`, with mean/sum reduction for training and
ignore-index/eps/delta/label-smoothing options validated in `spec.rs`.

The inherited `nyx_ai` neural-network and transformer stack (layers, `CausalLM`,
tokenizer, inference/quantization, format readers) remains available; details
and limitations are in §9–§12. Example A demonstrates a 371-parameter MLP with
real parameter updates and loss decrease (0.9285 → 0.0803); Example C a 402-
parameter CNN (loss 0.6133 → 0.0, both splits 1.0); Example D a 2,216-parameter
character transformer; Example E LoRA with 72 adapter parameters (adapter loss
7.8782 → 0.0002, adapted accuracy 1.0). These are mechanics proofs on small
synthetic tasks, not pretrained model quality claims.

## 8. Training

Training has two complementary layers: the new high-level
`compile`/`fit`/`evaluate`/`predict`/`save` workflow on `ai.Sequential` (and
custom `ai.Model` forward for fit/evaluate), and the inherited lower-level
trainer, autograd loops, optimisers, losses, schedules and serialization in
`nyx_nn`/`nyx_autograd`.

### 8.1 High-level training loop

`compile(optimizer=..., loss=..., metrics=[...], lr_schedule=...)`
(`train.rs:277`) rejects unknown keywords, requires optimizer and loss, rejects
a non-scalar `reduction="none"` loss for `fit`/`evaluate`, validates metrics
against the loss, and accepts loss/optimizer objects or names. It supports
`adam`, `adamw`, `sgd` and the named loss aliases. `fit(data, epochs=...,
batch_size=..., ...)` (`FIT_KWARGS`, `train.rs:1788-1808`; `do_fit`,
`train.rs:1829`) accepts `validation_split`, `validation_data`, `shuffle`,
`seed`, `verbose`, `early_stopping`, `patience`, `min_delta`,
`restore_best_weights`, `grad_clip`, `grad_accum`, `lr_schedule`,
`lr_step_size`, `lr_gamma`, `checkpoint` and `resume`. Learning-rate schedules
are `constant`/`none`, `cosine`, `linear` and `step` (`build_schedule`,
`train.rs:341`). `evaluate(data, batch_size=...)` (`do_evaluate`, `train.rs:1348`)
returns loss and metrics; `predict`/`predict_proba`/`predict_classes`
(`train.rs:1417` onward) run batch or single-item inference; `count_params()`
and `summary()` (`train.rs:1531`) report the architecture. `fit` returns a
history dictionary with `loss` and metric lists.

Four-line workflow metrics are real: Example A's train loss drops 0.9285 →
0.0803 with train accuracy 0.7222 → 1.0 and validation accuracy 1.0; Example B's
MSE drops 3.9089 → 0.00069 and validation MSE is 0.00153; Example C reaches
loss 0.0 with both train and validation accuracy 1.0; Example D token loss
1.5173 → 0.0 and accuracy 0.51 → 1.0; Example E adapter loss 7.8782 → 0.0002.
The underlying optimiser unit tests additionally verify single-step closed-form
updates, convergence, decoupled-vs-L2 weight decay differences, resume
equivalence, clipping, frozen-parameter filtering and schedule formulas
(`crates/nyx_nn/tests/optim_losses_test.rs`: 7 tests).

### 8.2 Datasets, validation and input types

`nyxo.ai.Dataset` (`crates/nyx_runtime/src/ai/nyxo/dataset.rs`, 1,621 lines)
loads CSV/JSON/JSONL via the native `nyx_data` table engine, arrays/tensors,
text windows and image folders. Dataset attributes include `n`,
`num_samples`, `num_features`, `task`, `features`/`feature_names`, `target`/
`target_name`, `classes`/`class_names`/`vocab`, `x`, `y`, `x_shape`/`shape`,
`y_shape`, `normalized`, `mean`, `std`, `source` (`dataset.rs:1376-1424`).
Methods include `split`/`train_test_split` (default 0.2, shuffle, seed 42),
`shuffle(seed)`, `normalize()`, `take`, `head`, `tail`, `batch`/`batches` and
`to_dict` (`dataset.rs:1427-...`). Constructors are `from_csv`, `from_json`,
`from_jsonl`, `from_arrays`, `from_tensor`, `from_images`, `from_text` and the
`Dataset(...)` constructor (`static_dataset`, `dataset.rs:1275`); text windowing
accepts `seq_len`/`stride` (Example D: 56 windows, 40 used); image loading reads
image folders into `[N,C,H,W]` tensors (Example C: 16×1×8×8). `normalize=True` on
CSV/arrays computes feature statistics; `from_arrays` supports classification
and regression targets. Unsupported formats or invalid columns/windows raise
explicit errors (e.g. `KeyError` with available column names; `errors_are_clear_and_never_silent`).

### 8.3 Checkpoints, resume and persistence

`model.save(path)` and `ai.load_model(path)` use the new M4 `nyxo.model.v1`
checkpoint container (`train.rs:977-1210`): 8-byte magic `NYXOMOD1`, JSON header
with architecture/compile config, SHA-256 hashes of the weights and optimizer
safetensors payloads, and length-prefixed sections; `load_model` validates the
magic, format string, hashes and trailing bytes, restores the layer
architecture/compile config/optimizer state and returns a compiled model.
Weights-only checkpoints are rejected by `load_model` with a message pointing to
`load_checkpoint()`/`load_state_dict()` (`train.rs:1186-1194`). A model with
unmerged LoRA adapters is rejected at save time with an explicit
`NotImplementedError` telling the user to call `merge_lora()` first or use
`state_dict()` (`train.rs:513-515`). Example A/B/C/D/E/F all exercise save/reload
equality where applicable; Example E verifies unmerged rejection and merged
round-trip; Example F verifies missing-checkpoint `OSError`. Resume/early
stopping/schedules and optimizer-state resume are covered by
`checkpoint_save_load_and_resume`, `early_stopping_and_schedules`
(`nyxo_api.rs:309,397`) and `optimizer_state_resume_matches_uninterrupted_training`.
The reference optimiser/checkpoint path is CPU F32; mixed precision, AMP and
distributed training are not implemented.

### 8.4 Training performance (Protocol 4.0)

The two end-to-end training-step rows are unflattering and are reported as
measured: `m4.bn1d.train_step` (BatchNorm1d, MSE, SGD lr 0.01, 128 parameters)
takes 0.67525 ms vs 0.1944 ms for the manual NumPy reference, **S = 0.2879,
NYXO LOSS**; `m4.block.train_step` (TransformerBlock, MSE, AdamW lr 1e-3,
147,712 parameters) takes 6.0422 ms vs 6.1507 ms, **S = 1.0180, STATISTICAL
TIE** under the strict alpha=0.01 rule (p = 0.0194). Both sides decrease loss as
required (row 2: 0.702104 → 0.689927; row 8: 22.492752 → 2.100718). The
end-to-end tier geomean is S = 0.5414 (n=2, matched verified rows) and is shown
only as tier context, never as a cross-tier headline. See §18 for full data.

## 9. Transformer development

Transformer building blocks now exist at both the native `nyx_nn` level and the
high-level `nyxo.ai` level. Mission 4 added `MultiHeadAttention` (MHA),
grouped-query attention (`GQA`), a pre-norm `TransformerBlock` combining
RMSNorm, GQA and a SwiGLU feed-forward network, and token-level cross-entropy
training through `Dataset.from_text`. The native definitions are in
`crates/nyx_nn/src/transformer.rs` (`MultiHeadAttention` at :404,
`TransformerBlock` at :821, `forward_attn`/`forward_cross`/`forward_cached` and
`forward_block` at :607/:613/:644/:899, `CausalLM::forward_tokens` at :1242);
the runtime constructors and layer keys are in `crates/nyx_runtime/src/ai/nn.rs`
(`is_layer_key` includes MHA/GQA/Block at :4191-4218). Scripts construct them as
`ai.MultiHeadAttention`/`ai.MHA`, `ai.GQA`, `ai.TransformerBlock` or through the
`ai.Sequential` layer list, and can use the inherited `ai.ModelConfig`,
`ai.CausalLM`, `ai.KvCache` and inference objects.

Two M4 examples/features demonstrate the workflow:

- **Character-level causal LM (Example D).** A 56-window dataset built with
  `ai.Dataset.from_text(seq_len=10, stride=3)` from the periodic corpus
  `abcdefgh` (vocab size 8). The model uses `Embedding`, `TransformerBlock`
  (GQA + SwiGLU), a final `Dense`, and token-level cross-entropy. It trains in
  0.616 s to loss 1.5173 → 0.0 and accuracy 0.51 → 1.0, greedily continues
  `ghabcdefghabcdef`, and reloads parameters, evaluation, logits and generation
  identically from a checkpoint. This proves windowing, token loss, block
  forward/backward, generation and serialization mechanics on a tiny synthetic
  alphabet; it says nothing about open-domain language quality.
- **Head-level controls.** `ai.MultiHeadAttention` and `ai.GQA` expose
  multi-head and grouped-query attention separately, including cached forward
  paths in `nyx_nn`, and checkpointed block models round-trip
  (`attention_gqa_transformer_block_forward_and_checkpoint`,
  `nyxo_api.rs:863`).

Protocol 4.0 measures the new transformer components honestly:

| Row | Workload | T_NYXO ms | T_ref ms | S | 95% CI S | MW p | Verdict |
|---|---|---:|---:|---:|---|---:|---|
| 5 | MHA forward, b2×64×256, h8 (integrated) | 3.6466 | 3.6297 | 0.9954 | [0.980, 1.007] | 0.4621 | STATISTICAL TIE |
| 6 | GQA forward, b2×64×256, h8 kv2 (integrated) | 3.0606 | 3.6845 | 1.2038 | [1.173, 1.234] | <1e-4 | NYXO WIN |
| 7 | TransformerBlock forward, b2×32×128 h4 kv2 FF256 (integrated) | 1.8678 | 4.5096 | 2.4144 | [1.225, 3.152] | 0.0032 | NYXO WIN |
| 8 | TransformerBlock train step, same shape, 147,712 params (end-to-end) | 6.0422 | 6.1507 | 1.0180 | [1.001, 1.030] | 0.0194 | STATISTICAL TIE |

Row 7's win carries a wide bootstrap CI because the manual NumPy reference
suffered shared-host spikes (max 39.6 ms vs median 4.51 ms, block medians
9.71/5.74/1.56/5.71 ms); no outlier trimming was performed, and the strict rule
(CI low > 1 and p < 0.01) is still met. Row 8 is a tie under the strict rule
because p = 0.0194 ≥ 0.01 despite S > 1 and CI low > 1. Row 6's reference also
spiked (max 12.98 ms). No GPU training or distributed transformer training
exists; the inherited tokenizer/LLM stack is described next.

## 10. LLM inference

Mission 4 did not rewrite the LLM inference engine; it retains the validated
Mission 3 stack (zero diff in `nyx_nn`'s inference, quantization, tokenizer and
format modules) and adds easier ways to save, load, run and inspect models.

Inherited and still available (state after Mission 4):

- `nyx_nn` transformer inference: `CausalLM`, `ModelConfig`, `KvCache`,
  `forward_cached`, `generate`/greedy sampling utilities, `GenerationConfig`;
  `nyx_ai`/`nyxo.ai.inference` expose `generate`, `generate_greedy`,
  `CausalLM`, `KvCache`, `InferKvCache`, `InferenceEngine`, `QuantConfig`,
  `QuantizedCausalLM` (`nyxo/mod.rs:164-173`). `nyx_nn` module list includes
  `infer`, `quant`, `generate`, `tokenizer`, `hf` (`crates/nyx_nn/src/lib.rs:6-22`).
- Weight-only INT8/INT4 inference quantization (per-tensor/per-channel/group,
  symmetric/affine; linear layers only), a hybrid packed-panel quantized matmul
  fast path, and a CPU online-softmax `fused_attention` (explicitly not
  FlashAttention). No activation quantization, integer GEMM or quantized
  training.
- Model formats/interop: validated subsets for Safetensors, GGUF (including
  Q8_0), ONNX MLP subset with its own executor, tokenizer JSON, and a Hugging
  Face Llama-subset config/state-dict/checkpoint bridge (`nyx_nn::hf`). No real
  production HF/GGUF/ONNX checkpoint was loaded offline in Mission 3/4; fixtures
  and independent parsers are documented in `docs/ai/INTEROP.md`.

Mission 4 additions relevant to inference:

- `model.save(path)` / `ai.load_model(path)` (`nyxo.model.v1`, §8.3) restore a
  compiled `Sequential` model with weights, compile config and optimizer state
  (when parameter counts match) in one call. Example F loads a 62-parameter
  classifier, checks batch-vs-single max diff 0.0, probability row sums,
  argmax/predict agreement and missing-file `OSError`, then exposes a top-level
  `infer(input=..., checkpoint=...)` entry point.
- `nyxo ai infer <file> [--input TEXT] [--checkpoint PATH]
  [--max-new-tokens N] [--temperature F] [--top-k N] [--top-p F] [--seed N]
  [--quiet]` (`crates/nyxo_cli/src/main.rs:1036`, usage at :659-678) invokes the
  file's top-level `infer(...)` function at runtime tier 3 and prints the
  returned result. In the recorded run it returned `1` for `0.8,0.9` and `0` for
  `-0.9,-0.8` in 0.013 s each. This is a thin runtime entry-point runner, not a
  standalone serving daemon.
- Example D's greedy continuation and checkpoint-equality checks exercise the
  transformer forward/inference path on the tiny character LM.

Honest LLM limits after Mission 4: no new LLM inference benchmark row was added
to Protocol 4.0 (Protocol 3.0's 75 rows remain authoritative for the M3
inference scope and are untouched); there is no live hosted LLM API key, no
llama.cpp, PyTorch, Transformers or TensorFlow installed, and no comparison
against those systems is claimed. High-level `nyxo.ai` does not expose a
`from_pretrained` downloader; model loading is local files only. Quantization
is inference-only and weight-only, and long-context/throughput claims are
limited to the inherited Protocol 3.0 evidence, not re-measured here.

## 11. Multimodal support

Mission 4 connected the native `nyx_media` crate to the language and extended it
with video. The runtime bindings are in `crates/nyx_runtime/src/ai/nyxo/media.rs`
(1,143 lines) exposing `nyxo.ai.vision`, `nyxo.ai.audio` and `nyxo.ai.video`
(aliased as `nyxo.vision`, `nyxo.audio`, `nyxo.video`).

| Modality | Public items (extracted from `media.rs:127-168`) | Native capability and M4 evidence |
|---|---|---|
| Vision | `Image`, `load_image`, `save_image`, `resize`, `grayscale`, `center_crop`, `to_tensor`, `patchify`, `patchify_tensor`, `images_to_tensor`, `images_from_tensor`, `vit_patch_embedding` | `nyx_media::image` (zero new M4 code) decodes/encodes PNG, BMP, PPM/PGM; resizes (nearest/bilinear), crops, grayscales, converts to `[C,H,W]`/batched float tensors and patches; `MAX_IMAGE_PIXELS = 100,000,000`. Example C builds 16 PNG 8×8×1 images, loads them through `Dataset.from_images`, trains a 402-parameter CNN to loss 0.0 / train and val accuracy 1.0, and classifies a single image; test `image_folder_dataset_and_classifier` (`nyxo_api.rs:1051`) and `vision_images_tensors_and_patches` (`nyxo_media.rs:71`). No JPEG/WebP/GIF support. |
| Audio | `Wav`, `load_wav`, `save_wav`, `from_samples`, `resample`, `to_mono`, `waveform`, `log_mel`, `mel_spectrogram`, `mfcc`, `summary_embedding`, `transcribe`, `speak` | WAV PCM/float/extensible decode and PCM16 encode, linear resampling (`MAX_RESAMPLE_FRAMES = 100,000,000`), mono conversion, radix-2 FFT/STFT, Hann window, mel filterbank, log-mel spectrogram, MFCC (DCT-II), summary embedding. `audio_features_roundtrip_and_honest_interfaces` and `audio_classification_with_four_line_workflow` (`nyxo_media.rs:116,228`) pass; audio classification uses the four-line `nyxo.ai` workflow. `transcribe` and `speak` are registered but deliberately raise `NotImplementedError` stating that no pretrained ASR/TTS model ships with the build (`media.rs:622-633`); they are not claimed to work. WAV only (no MP3/FLAC). |
| Video (new in M4) | `Video`, `load_avi`, `save_avi`, `from_tensor`, `sample_temporal`, `to_tensor`, `patch_embedding`, `embed`, `av_delta` | New `crates/nyx_media/src/video.rs` (540 lines) implements `Video::new`, `num_frames`, `duration_secs`, `decode_avi`, `decode_file`, `encode_avi`, `sample_temporal`, `to_tensor`, `from_tensor`, `patch_embedding`, `av_duration_delta` (`video.rs:43-350`). Only uncompressed 24-bit AVI (BI_RGB) is supported; `MAX_VIDEO_FRAMES = 200,000`; invalid/unsupported data returns explicit `MediaError`. `video.embed` is defined as temporal sampling plus patch embedding, and `video.av_delta` as the duration delta versus a `Wav`; neither is a learned joint audio-video model. Test `video_avi_roundtrip_sampling_and_sync` (`nyxo_media.rs:168`) and four native tests in `crates/nyx_media/tests/video_test.rs` cover encode/decode round-trip, sampling, tensor/patch conversion and A/V sync. |

Video is also the only new native-only Protocol 4.0 benchmark row:
`m4.video.avi_encode.4x320x240_rgb24` encodes 4 frames of 320×240 RGB24 at
30 fps in 1.2667 ms median (727.818742 MB/s of AVI output, 921,928 bytes),
passes 8/8 checks and a full decode round-trip check, and is **NYXO-ONLY**
(never a win or loss) because no external codec (OpenCV/PyAV/ffmpeg) exists on
the host and no C/C++ compiler is available to build a wrapper.

The `nyxo ai doctor` media line was corrected in `eea2d3f` to report exactly
`ai media: png, bmp, ppm, pgm, wav, avi` and the limitations line now states:
`tensor/autograd/training execution is CPU-only in this build, no compiled CUDA
tensor kernels; CUDA is probe-only, OpenCL is an inference-only graph backend
(nyx_ai.graph.compile_gpu), images: PNG/BMP/PPM/PGM only (JPEG/WebP/GIF
unsupported); audio: WAV only; video: uncompressed 24-bit AVI only`. Tests
assert the doctor output contains this limitation text and does not advertise
`jpeg`.

## 12. Model interoperability

Interoperability after Mission 4 is the union of the inherited validated format
stack and the new M4 training checkpoint format.

| Area | Status after Mission 4 | Evidence / references |
|---|---|---|
| `nyxo.model.v1` training checkpoints (new M4) | Real read/write; magic `NYXOMOD1`, JSON header, Safetensors weight/optimizer payloads, SHA-256 integrity fields, architecture + compile config; `model.save`, `ai.load_model`; weights-only rejected by `load_model`; custom `ai.Model` save/load explicitly unsupported | `crates/nyx_runtime/src/ai/nyxo/train.rs:977-1210`; Examples A–F, `checkpoint_save_load_and_resume`, `batchnorm_training_eval_buffers_and_checkpoint`, `attention_gqa_transformer_block_forward_and_checkpoint` |
| Safetensors | Inherited reader/writer/exchange; validator checks; used internally by the new checkpoint container | `nyx_nn::formats::safetensors`; `nyxo.formats`; doctor `safetensors=yes` |
| GGUF | Inherited validated reader/serializer and Q8_0 block quantization/dequantization subset | `nyx_nn::formats::gguf`; `nyxo.formats`; doctor `gguf=yes`; `docs/ai/INTEROP.md` |
| ONNX | Inherited ONNX MLP-subset parser/executor; not a general ONNX runtime | `nyx_nn::formats::onnx`; doctor `onnx=yes`; `docs/ai/INTEROP.md` |
| Tokenizer JSON | Inherited tokenizer save/load and BPE tokenizer | `nyx_nn::tokenizer`; doctor `tokenizer_json=yes` |
| Hugging Face Llama subset | Inherited config/state-dict/checkpoint mapping for a Llama subset; no full production checkpoint loaded offline | `nyx_nn::hf`; `docs/ai/INTEROP.md` |
| External frameworks (PyTorch/TensorFlow/JAX/PEFT/ONNX Runtime Python) | No conversion/inference bridge exercised by M4; PyTorch/TensorFlow/JAX/PEFT absent offline; onnxruntime 1.30.0 installed on the Python side but not used by Protocol 4.0 rows | `benchmarks/ai/mission4_manifest.json` `environment`/`blocked_external_references` |

`nyxo ai doctor` reports
`ai formats: nyxo_checkpoint=nyxo.model.v1 safetensors=yes gguf=yes onnx=yes
tokenizer_json=yes`. `nyxo.formats` exposes the inherited format helpers over
the runtime bridge (`nn::formats_items()` in `nyxo/mod.rs:210`). Mission 4 did
not add a new external file format beyond its own `nyxo.model.v1` container, and
it does not claim round-trip compatibility with full PyTorch or Hugging Face
training artifacts beyond the documented validated subsets. LoRA is the
in-repo `Linear` adapter; saving is intentionally limited to merged adapters or
state dictionaries, and no PEFT compatibility is claimed.

## 13. AI agents

Agents remain the inherited Mission 3 subsystem: `crates/nyx_agents` has zero
diff in Mission 4, and the runtime bridge `crates/nyx_runtime/src/ai/agents.rs`
(3,001 lines) is also unchanged. It is exposed through `nyxo.ai.agents` and
`nyxo.agents` (`nyxo/mod.rs:174`). Capabilities documented and tested in
Mission 3 include:

- message/role/tool-call types, mock/echo and OpenAI-compatible providers with
  an HTTP transport abstraction (built-in WinHTTP HTTPS with system certificate
  validation on Windows; non-Windows plain HTTP unless a TLS transport is
  injected), retry/rate-limit handling and SSE streaming;
- a tool registry with built-in calculator, JSON query, read/write/list file
  tools, typed arguments, permissions/approval policies, sandbox policies with
  `allow_network`, atomic budgets, retries and bounded parallel tool batches;
- agent loops with iteration/token/tool budgets, event streams and checkpoints;
  `Workflow`/`WorkflowRunner` with templates/conditions and checkpointing;
  `MemoryStore`, `HashingEmbedder`, `VectorIndex`, `Retriever`, `Document`,
  `DocumentStream` and document chunking/loading helpers;
- security hardening from P13 (header/URL/framing validation, secret redaction,
  symlink-safe bundle verification) inherited unchanged.

Mission 4 adds no new agent capability, protocol row or external agent
comparison. Protocol 3.0's agent rows (provider tool calls, workflow/tool
batches, RAG and ANN rows, benchmarked against manual Python references) remain
authoritative and unchanged. No LangGraph, LangChain, hosted LLM API key or live
provider test exists on this host; provider tests use mock/local HTTP fixtures.
`nyxo.ai` four-line training does not depend on agents, and agents are not
silently simulated with a fake provider for evaluation.

## 14. Vector search

Vector search and RAG also remain the inherited Mission 3 implementation
(`nyx_agents` zero diff; `nyx_runtime/src/ai/agents.rs` zero diff). The
`nyxo.vector` namespace filters `agents::api_items()` to vector/RAG-facing
names (`nyxo/mod.rs:175-200`): `HashingEmbedder`, `VectorIndex`, `Retriever`,
`MemoryStore`, `Document`, `DocumentStream`, `documents_from_json`,
`chunk_text`, `chunk_documents`, `tokenize_words`, `batch_documents`,
`load_json_file`, `parse_jsonl`, `load_jsonl_file`, `parse_csv`,
`load_csv_file`, `normalize_whitespace`, `preprocess_text`.

Underlying crate capabilities (`crates/nyx_agents/src/{vector,ann,retriever,memory,chunk,embed,data}.rs`)
include deterministic hashing embeddings, exact vector search with metadata
filters, JSON persistence, an exact top-k fast path, and a from-scratch HNSW
`AnnIndex` with persistence/incremental updates. Mission 3's Protocol 3.0
measured vector and RAG rows; the prominent non-win was
`agent.ann.incremental_update_2048x128`, where HNSW structural mutations lose
against an O(1) flat-update reference (S = 0.0187), plus a filtered-vector
statistical tie (S = 0.971). Those are inherited historical facts, not Mission 4
measurements. Mission 4 adds no vector-search feature and no Protocol 4.0
vector rows; Protocol 2.5/3.0 artifacts remain untouched. FAISS, hnswlib,
PyArrow and other external vector/data libraries are absent offline, so no new
comparison is claimed. Rust-only `AnnIndex` API details are not all exposed
through `nyxo.vector` (the runtime bridge predates M4 and was not extended).

## 15. Data engineering

Data engineering has two layers after Mission 4.

**Inherited native engine (`nyx_data`, zero diff in M4).** A dependency-light
typed columnar `Table` with null validity bitmaps and a string arena. From
`crates/nyx_data/src/lib.rs:1-25`: RFC 4180 CSV read/write with quoted fields,
embedded commas/newlines/escaped quotes, CRLF/LF/CR, UTF-8 BOM stripping and
per-column type inference (Int/Float/Bool/Str; unquoted empty = null); flat
JSONL read/write; selection/filtering, stable multi-key sort (nulls last),
slicing/taking, vertical stacking, null handling, distinct rows; hash group-by
with Sum/Mean/Min/Max/Count/CountAll; hash inner/left join; deterministic seeded
train/test split; large gathers parallelised with a bounded persistent worker
pool honouring `NYXO_NUM_THREADS`. Explicit limits: no Parquet/ORC/Arrow, no
streaming/out-of-core, no SQL, no datetime/decimal/list types, no secondary
index.

**New M4 runtime binding (`nyxo.ai.Dataset` / `nyxo.data`).**
`crates/nyx_runtime/src/ai/nyxo/dataset.rs` (1,621 lines) is new in Mission 4
and bridges the native table engine to training: `Dataset.from_csv`,
`from_json`, `from_jsonl` read local files through `nyx_data` (with target and
feature column selection, task inference, optional normalization); `from_arrays`
and `from_tensor` validate shapes/targets; `from_images` loads image folders via
`nyx_media` into `[N,C,H,W]`; `from_text` builds character-level fixed-length
windows (`seq_len`/`stride`) with vocabulary; `Dataset(...)` accepts arrays.
Attributes and methods (`n`, `task`, shapes, `classes`/`vocab`, `x`/`y`,
`normalize`, `shuffle`, `split`, `take`, `head`, `tail`, `batch`/`batches`,
`to_dict`) are listed in `dataset.rs:1376-1600`; Example A (CSV), B
(CSV/arrays), C (PNG images) and D (text windows) exercise them. The `nyxo.data`
submodule currently exposes `Dataset`/`TensorDataset` aliases
(`nyxo/mod.rs:146-149`), not the full `nyx_data` relational API; table
filter/join/group-by remain Rust APIs. The old claim that `nyx_data` has no
runtime binding is superseded by this training-data binding.

`nyxo.json` (unchanged) provides the dependency-free JSON parser/serializer
with a nesting-depth guard; checkpoint headers and tooling use it. Mission 4
adds no new protocol row for the data engine (the two B-domain rows are
end-to-end training steps); the five inherited Protocol 3.0 data rows
(CSV/JSONL/join/group/split-style workloads against pandas 3.0.5) remain
historical, unchanged and authoritative for their own scope.

## 16. Native AI compiler

The native AI graph compiler is inherited from Mission 3 and unchanged in
Mission 4: `crates/nyx_aig` has zero diff, and the runtime bridge
`crates/nyx_runtime/src/ai/graph.rs` (1,268 lines) is unchanged. `nyx_aig`
(`crates/nyx_aig/src/lib.rs:1-53`) implements a static-shape/static-dtype tensor
graph IR; shape/dtype validation; constant folding, algebraic simplification,
CSE, elementwise fusion and dead-code elimination; input specialisation;
liveness-based memory planning with buffer slot reuse; CPU kernel selection,
feature gating, persistent kernel cache and compiled graph execution; and an
explicit OpenCL f32 graph subset (`GpuCompiledGraph`, `run_graph_gpu`) with
compile-time rejection of unsupported ops and no CPU fallback. `nyxo.graph`
exposes `Graph`, `CompiledGraph`, `run_graph`, planning/inspection and the
explicit GPU helpers.

Relationship to the language compiler and to `nyxo.ai`:

- The inherited AOT path accepts the pre-existing CPU-only tensor subset of
  `nyx_ai` (tensors, elementwise ops/activations, views, reductions, softmax,
  matmul, concat/split, static validation, device/branch folding and f32
  elementwise fusion; `examples/ai/09_aot_tensors.nyx`). It rejects `Var`,
  `nn`, `optim`, `losses`, `formats`, `agents`, `data`, `graph` and the new
  high-level `nyxo.ai` workflow. The four-line workflow therefore runs on the
  interpreter/VM bridge, and `nyxo ai train`/`infer` explicitly set runtime tier
  3 around the top-level entry point; they do not AOT-compile model code.
- `nyxo ai check` is a front-end lex/parse check plus `nyxo.ai` import
  detection, not AI graph capture, shape/type inference or optimisation.
  `model.compile` is a runtime configuration step, not native machine-code
  generation.
- On the reference host the AOT C/C++ toolchain is absent:
  `nyxo ai doctor` reports `native_aot: available=false compiler=none`. The AOT
  graph/compiler code remains tested in the workspace, but `nyxo build --aot`
  cannot be exercised on this machine.
- Compiler configurations actually used for Mission 4 measurements are the
  release Rust build described in §4 (`opt-level=3`, `lto="thin"`,
  `codegen-units=1`, runtime AVX1 CPUID dispatch, `rustc 1.101.0`/LLVM 23.1.8)
  and the CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34 reference configuration
  (§18.1). Runtime JIT tier 3 is enabled with an 8,388,608-byte code cache limit
  (`nyxo ai doctor`); no energy profiling counters are available.

Mission 4 adds no new graph optimisation passes; its compiler work is the
runtime layer bindings, the `nyxo ai check` CLI front-end check, release build
configuration, and explicit separation between the interpreted four-line
workflow and the native AOT subset.

## 17. Developer productivity comparisons

The prompt asks for developer-productivity comparisons. What can be stated with
real evidence on this host is NYXO's measured workflow shape; competitor
frameworks and compiled-language frameworks are absent offline, so **no
competitor line-count, step-count or timing numbers are fabricated**. The
comparison table records NYXO facts and explicitly labels the missing external
side.

| Dimension | NYXO measured fact (Mission 4) | Competitor comparison status on this host |
|---|---|---|
| Lines of code | Four working lines after the import (5 code lines with import) define model, compile, CSV dataset and `fit`. Example A is 68 physical / 54 non-comment code lines including synthetic dataset creation, split, evaluation, save/reload checks and prints; B/C/D/E/F are 90/68, 76/58, 96/74, 107/77 and 96/72 physical/code lines. | Not measured — PyTorch/TensorFlow/Keras/JAX are not installed; no competitor LOC figures are asserted. |
| Steps to first training | Import → model → compile → dataset load → `fit`: 1 import + 4 working lines. CLI scaffold `nyxo ai init` creates a working project; `nyxo ai train file --epochs N` runs the `train(...)` entry point. | Not measured as an apples-to-apples competitor setup; manual NumPy reference code is a benchmark baseline, not a drop-in four-line framework. |
| Configuration complexity | One `compile(optimizer=..., loss=..., metrics=[...], lr_schedule=...)` call accepts objects or names; one `fit` call configures epochs, batch size, validation, shuffle/seed, early stopping, grad clip, accumulation, schedules, checkpoint/resume. Unknown keywords, invalid hyperparameters and invalid loss/metric combinations are rejected at call time (`nyxo/spec.rs`, `nyxo/train.rs:282-310`). | Not measured against competitor APIs offline. |
| Dependencies | No new external crates or packages: M4 adds only existing workspace crates `nyx_data` and `nyx_media` to `nyx_runtime` (`Cargo.lock` +2 lines); the stack is offline-built with `cargo ... --offline`. Runtime dep for matched benchmark reference is Python 3.14.7 + NumPy 2.5.2/OpenBLAS 0.3.34. | PyTorch/TensorFlow/JAX/PEFT/ONNX/transformers etc. absent offline; their dependency footprints were not measured. |
| Boilerplate | For the common case no manual training loop, no explicit zero_grad/backward/step, no manual metric accumulation and no manual checkpoint serialization are required. An escape hatch remains: `nyx_ai` exposes tensors, `Var`, layers, optimisers, losses, DataLoader/Trainer, graph and formats for hand-written loops (see `docs/ai/README.md`). | Not measured against competitor boilerplate offline. |
| Error messages | Six probe scenarios (§2.3) produce typed errors (`RuntimeError`, `TypeError`, `KeyError`, `NotImplementedError`), source line/caret, and actionable suggestions (compile first, missing argument example, available columns, CUDA backend explanation). `errors_are_clear_and_never_silent` covers the curated set. | No competitor error-message corpus was run; no qualitative comparison is claimed. |
| Training setup | High-level: `compile` + `fit` (two calls). CLI: `nyxo ai train file --epochs N --batch-size N --lr F --checkpoint PATH --resume PATH --quiet`. `nyxo ai init` scaffolds data/train/infer entry points. Dataset loading is one call (`Dataset.from_csv`, `from_images`, `from_text`, etc.). | Not measured against competitor training setup. |
| Model loading | `ai.load_model(path)` returns a compiled model (one call) and restores weights, architecture, compile config and optimizer state when parameter counts match; missing files raise `OSError` (Example F). Checkpoints are self-describing `nyxo.model.v1` with SHA-256 integrity fields. | Not measured against competitor loading; no PyTorch/TensorFlow checkpoint conversion was run. |
| Deployment setup | `model.save(path)` then `nyxo ai infer file --input ... --checkpoint ...` (CLI) or `infer(...)` entry point; `nyxo ai doctor` and `devices` report environment/backend readiness; VS Code exposes CLI-backed AI commands and snippets. No server/container/cloud deployment was built or claimed in M4. | Not measured against competitor serving/deployment stacks offline. |
| Execution performance | Protocol 4.0 gives 3 wins / 4 losses / 3 ties / 1 NYXO-ONLY on 11 rows (§18); whole-example wall times are 0.088/0.371/0.070/0.616/0.109/0.034 s (sum 1.288 s) and CLI infer 0.013 s each — correctness/UX timings, not matched verdicts. | Only manual NumPy 2.5.2/OpenBLAS references were run on this host; no competitor framework or C++/Rust framework was available. |

Tooling support that lowers friction: `nyxo ai doctor` is a single command
reporting CPU/SIMD/JIT/OpenCL/CUDA/AOT availability, 17 `ai` modules, training
device, backends, formats, media formats and limitations; `nyxo ai check`
reports parse diagnostics (with `--json`); `nyxo ai devices` distinguishes
detected from usable devices; `nyxo ai benchmark` runs real timed native sanity
rows. `nyxo ai doctor --json`, `devices --json`, `check --json` and
`benchmark --json` exist. VS Code contributes 16 commands total, five for AI,
AI snippets (including `nyxai4` for the four-line workflow), hovers,
completions and diagnostics; `node editors/vscode/test/extension_smoke.js`
passes against the fresh CLI (`extension smoke: OK (commands=16, ...)`), but no
interactive VS Code GUI session was tested.

**Automatic selection, fallback diagnostics and profiling observability.**
Selection is explainable rather than hidden: `device.best()` returns `cpu`
because it is the only device that can execute training here; `model.to("cuda")`
fails loudly with the probe reason instead of silently running on CPU;
`nyxo ai devices` distinguishes detected from usable devices; `nyxo ai doctor`
reports CPU/SIMD/JIT/OpenCL/CUDA/AOT/compiler state and the fixed training
device. At the language/tensor level, dispatch is runtime CPUID selection
(AVX1 here, scalar fallback elsewhere); explicit graph GPU execution rejects
unsupported ops at compile time with no silent CPU fallback; AOT compilation
rejects unsupported constructs with line-numbered diagnostics
(`error[NYX0001]`); and JIT-cooldown fallback is part of the inherited tiered
runtime. Performance is observable through `nyxo ai benchmark` (real timed rows
in quick/full mode, human or JSON output), `nyxo profile` (inherited tier/JIT
counters), `nyxo doctor`, and the full raw Protocol 4.0 timing artifacts. What
does **not** exist yet is a tensor/graph per-operator profiler, hardware
performance counters, energy measurement, or a cost-model-driven automatic
choice between CPU, OpenCL graph, and future CUDA for a given model; those are
honest instrumentation gaps, not hidden capabilities.

The honest productivity conclusion is: NYXO demonstrably makes the common path
four working lines with clear errors and zero new dependencies on this host;
superiority over other frameworks in developer productivity has **not** been
measured and cannot be declared from the evidence in this mission.

## 18. AI performance benchmarks

Protocol 4.0 is a new, separately frozen 11-row measurement for the new M4
components. It supersedes Protocol 3.0 only for new M4 measurements; Protocol
2.5 and 3.0 files, raw data, manifests and reports are byte-identical and remain
authoritative for their own rows. The 75 Protocol 3.0 rows are not re-run or
re-labelled. Protocol 4.0 ran 4 ABBA blocks (`N-P, P-N, N-P, P-N`), 30 measured
reps per row per process (120 pooled samples per side), no outlier trimming,
seed rule first 64 bits of SHA-256(row id), 2,000 bootstrap resamples per side
for the 95% percentile CI of S = median(T_ref)/median(T_NYXO), two-sided
tie/continuity-corrected Mann-Whitney U at alpha = 0.01 (Welch diagnostic only).
A matched row is `NYXO WIN` iff S > 1, CI low > 1 and p < 0.01; `NYXO LOSS`
iff S < 1, CI high < 1 and p < 0.01; otherwise `STATISTICAL TIE`. NYXO-ONLY
rows are never wins or losses, INVALID rows cannot win, and no cross-tier
headline is produced. Both sides ran on the same host, logical CPUs (8) and
deterministic inputs; row-wise `det_m4` inputs replaced the old flat generator
to avoid shape-period collapse. Compiler/runtime configuration is in §4;
protocol SHA-256 is `559eec70…f7f40`; campaign raw timestamps and environment are
in `mission4_manifest.json`.

### 18.1 Tier result (strict rules)

| Tier | Rows | Matched | NYXO-ONLY | WIN | LOSS | TIE | INVALID | Geomean S (matched verified, n) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| native | 2 | 1 | 1 | 0 | 1 | 0 | 0 | 0.6736 (n=1) |
| integrated | 7 | 7 | 0 | 3 | 2 | 2 | 0 | 0.9450 (n=7) |
| end-to-end | 2 | 2 | 0 | 0 | 1 | 1 | 0 | 0.5414 (n=2) |

By domain (context only): A numerical computing 8 matched, 3 WIN / 3 LOSS / 2
TIE, geomean 0.9059 (n=8); B machine-learning training 2 matched, 0 / 1 / 1,
geomean 0.5414 (n=2); D AI data infrastructure 1 NYXO-ONLY (AVI encode),
geomean not applicable.

### 18.2 All 11 rows — losses and ties shown explicitly

| # | Benchmark (short id) | Tier | T_NYXO ms | T_ref ms | S | 95% CI S | MW p | Verdict | Checks |
|---:|---|---|---:|---:|---:|---|---:|---|---|
| 0 | `m4.native.batch_norm_forward` b128×64 | native | 0.1838 | 0.1238 | 0.6736 | [0.667, 0.680] | <1e-4 | **NYXO LOSS** | 11/11 |
| 1 | `m4.bn1d.forward_train` b128×64 | integrated | 0.2301 | 0.1230 | 0.5347 | [0.532, 0.537] | <1e-4 | **NYXO LOSS** | 11/11 |
| 2 | `m4.bn1d.train_step` b128×64 | end-to-end | 0.6753 | 0.1944 | 0.2879 | [0.284, 0.291] | <1e-4 | **NYXO LOSS** | 13/13 |
| 3 | `m4.ce.label_smoothing.forward` b64×1000 | integrated | 0.9017 | 0.9131 | 1.0127 | [1.002, 1.028] | 0.0047 | **NYXO WIN** | 12/12 |
| 4 | `m4.ce.label_smoothing.backward` b64×1000 | integrated | 3.5310 | 1.6863 | 0.4776 | [0.471, 0.484] | <1e-4 | **NYXO LOSS** | 11/11 |
| 5 | `m4.mha.forward` b2×64×256 h8 | integrated | 3.6466 | 3.6297 | 0.9954 | [0.980, 1.007] | 0.4621 | STATISTICAL TIE | 12/12 |
| 6 | `m4.gqa.forward` b2×64×256 h8 kv2 | integrated | 3.0606 | 3.6845 | 1.2038 | [1.173, 1.234] | <1e-4 | **NYXO WIN** | 11/11 |
| 7 | `m4.block.forward` b2×32×128 h4 kv2 | integrated | 1.8678 | 4.5096 | 2.4144 | [1.225, 3.152] | 0.0032 | **NYXO WIN** | 11/11 |
| 8 | `m4.block.train_step` b2×32×128 h4 kv2 | end-to-end | 6.0422 | 6.1507 | 1.0180 | [1.001, 1.030] | 0.0194 | STATISTICAL TIE | 14/14 |
| 9 | `m4.lora.linear_forward` b64×256→512 r8 | integrated | 0.7886 | 0.7096 | 0.8998 | [0.882, 0.944] | 0.0193 | STATISTICAL TIE | 11/11 |
| 10 | `m4.video.avi_encode` 4×320×240 RGB24 | native | 1.2667 | — | — | — | — | **NYXO-ONLY** | 8/8 |

Per-row raw block medians (ms, blocks 1–4; showing untrimmed shared-host
variability) and extras:

| # | NYXO block medians | Reference block medians | Key extras / notes |
|---:|---|---|---|
| 0 | 0.1875, 0.1824, 0.1843, 0.1774 | 0.1232, 0.1235, 0.1258, 0.1237 | no autograd graph or running-stat update |
| 1 | 0.2361, 0.2271, 0.2306, 0.2297 | 0.1259, 0.1200, 0.1226, 0.1237 | integrated layer path |
| 2 | 0.6828, 0.6681, 0.6707, 0.6758 | 0.1890, 0.1949, 0.1941, 0.1949 | 128 params; loss 0.702104 → 0.689927 both sides |
| 3 | 0.8970, 0.9081, 0.9027, 0.9005 | 0.9087, 0.9127, 0.9092, 0.9350 | narrow win; CI low 1.002 |
| 4 | 3.5974, 3.5069, 3.5023, 3.5475 | 1.6209, 1.7534, 1.6998, 1.6350 | loss 7.477847 vs 7.477846 (within 1e-4) |
| 5 | 3.6350, 3.6591, 3.6278, 3.6588 | 3.7021, 3.6122, 3.5562, 3.6434 | CI spans 1; p = 0.4621 |
| 6 | 2.9991, 2.9909, 3.3329, 3.0286 | 3.5688, 3.9941, 3.5455, 3.8539 | reference max 12.976 ms (spike, untrimmed) |
| 7 | 1.8545, 1.8426, 1.9149, 1.8860 | 9.7132, 5.7399, 1.5591, 5.7054 | reference max 39.5996 ms; wide CI retained |
| 8 | 6.5038, 6.0155, 5.9309, 5.9665 | 6.1410, 6.1181, 6.2476, 6.0077 | 147,712 params; loss 22.492752 → 2.100718 both; ref max 30.9044 ms |
| 9 | 0.7808, 0.7821, 0.7865, 0.8063 | 0.6947, 0.6941, 4.5691, 0.7071 | ref block 3 spike 4.57 ms; max 22.9076 ms |
| 10 | 1.2285, 2.0198, 1.1742, 1.2914 | — | 921,928 bytes, 727.818742 MB/s, 4 frames, roundtrip verified |

**Why rows 8 and 9 are ties, not wins/losses:** row 8 has S = 1.0180 and CI low
1.001 > 1, but Mann-Whitney p = 0.0194 ≥ 0.01; row 9 has S = 0.8998 and CI high
0.944 < 1, but p = 0.0193 ≥ 0.01. The strict rule requires p < 0.01 as well as
the CI condition. Row 7 remains a WIN under the rule, but its wide CI
[1.225, 3.152] and reference spikes (max 39.6 ms, reference mean 7.46 ms, std
7.78 ms) are reported intact; no samples were removed. These are host-specific
results on a shared 2012-era AVX1-only workstation and support no claim about
other hardware, BLAS builds or GPUs.

### 18.3 Direct reference tier (external NumPy 2.5.2 / OpenBLAS 0.3.34; not NYXO)

This table reports the external manual NumPy reference runtime on the same host
for environment context only. It is never attributed to NYXO and is not a
separate NYXO tier. Reference source:
`benchmarks/ai/python_baseline_m4.py` (SHA-256 `66bb5576…51c52`).
PyTorch, TensorFlow, JAX and PEFT are not installed; these are independent
manual float32 implementations, not framework results.

| # | Reference function | T_ref ms | P_ref | 95% CI ms (n=120) |
|---:|---|---:|---:|---|
| 0 | `bn_forward_np` | 0.1238 | 8,078 ops/s | [0.1235, 0.1244] |
| 1 | `bn_forward_np` | 0.1230 | 8,130 ops/s | [0.1226, 0.1235] |
| 2 | `make_bn_step` | 0.1944 | 5,144 steps/s | [0.1925, 0.1950] |
| 3 | `smoothed_ce_forward` | 0.9131 | 1,095 ops/s | [0.9082, 0.9265] |
| 4 | `smoothed_ce_backward` | 1.6863 | 593 ops/s | [1.669, 1.707] |
| 5 | `attention_fwd` (kv=8) | 3.6297 | 275.5 ops/s | [3.603, 3.656] |
| 6 | `attention_fwd` (kv=2) | 3.6845 | 271.4 ops/s | [3.624, 3.763] |
| 7 | `block_fwd` | 4.5096 | 221.8 ops/s | [1.994, 5.906] |
| 8 | `make_block_train_step` | 6.1507 | 162.6 steps/s | [6.095, 6.202] |
| 9 | `make_lora_forward` | 0.7096 | 1,409 ops/s | [0.6975, 0.7389] |

Reference comparison caveat: integrated NYXO rows include real stdlib call-path
work (shape validation, running-stat/autograd bookkeeping) while manual NumPy
implements the equivalent bare math; native and end-to-end tiers give
kernel-level and full-step context. Only manual NumPy was available offline;
this is not a drop-in framework comparison.

### 18.4 Validation, raw artifacts and hashes

All 11 rows pass (11/11), row checks 125 total / 0 failed, global checks 7/7,
protocol audit checks 7/7, `audit_ok = true`, 0 INVALID / 0 NOT YET TESTED.
Artifact paths and SHA-256: protocol `benchmarks/ai/benchmark_protocol_m4.json`
`559eec70775c6b7669e768dd0a38c58d06c0329142376c5c08d3f503facf7f40` (67,330 B);
manifest `benchmarks/ai/mission4_manifest.json`
`7f0fba33d189948703324d75cada295a26627db52ffabb7c3f64f0857e916b1e` (214,672 B);
comparison `benchmarks/ai/results/comparison_m4.json`
`d3a5da60dd7cc5a8df1700202c6698ea47b0f0fa799c4e9cebe994fa125477bd` (91,261 B);
markdown `benchmarks/ai/results/comparison_m4.md`
`0ebec11dfc03c3ca830700f0fe4b0cd23f36f5b3e1672b487c36635eb92304dc` (6,835 B);
audit `benchmarks/ai/results/methodology_audit_m4.json`
`05b2ae7d05e46840e66174d7800b902cbb5f5e40fed018fba3ec5c9a7e15431a` (12,270 B);
scorecard `benchmarks/ai/MISSION_4_SCORECARD.md`
`afba8e472c698f612ff7e6e15614e4a99f7228117a5c026d8d8282a7080b502a` (7,709 B).
Raw block files, logs and `campaign_run.json` live in
`benchmarks/ai/results/raw_m4/`; campaign record SHA-256
`fc82223a20bd17a74ab4db32e0a35ca9a87150cbedff3074f1af644be8b79867` (10,276 B);
block file hashes are in Appendix A and `mission4_manifest.json`. No benchmark
row has a hidden missing check or untested dependency.

## 19. C++ and Rust comparisons

**C++:** no C or C++ compiler is available on this host. `nyxo ai doctor`
reports `native_aot: available=false compiler=none`, the environment manifest
has no compiler, and the workspace contains no C++ benchmark row. Protocol 4.0
therefore contains **no C++ comparison** and no C++ result is claimed. The AOT
path and any C++ runtime baseline could not be built or measured here. The
historical `benchmarks/NYXO_PERFORMANCE_REPORT.md` describes earlier language
performance work; it is not a Mission 4 measurement and was not rerun.

**Rust:** NYXO itself is implemented in Rust, and the official native harness is
the Rust crate `nyx_ai_bench` (`benchmarks/ai/harness/src/m4.rs`). The measured
Rust configuration is `rustc 1.101.0 (4fe83d837 2026-12-22)` / LLVM 23.1.8,
target `x86_64-pc-windows-gnu`, built release offline with workspace profile
`opt-level=3`, `lto="thin"`, `codegen-units=1`, runtime CPUID AVX1 dispatch,
no external BLAS/CUDA, and `RUSTFLAGS` unset. The resulting native Rust rows are
the 10 matched rows in §18 plus the Rust-only AVI encoder row. There is **no
separate Rust deep-learning framework** on the host to compare against; the
"Rust side" of Protocol 4.0 is the NYXO implementation, while the reference side
is manual NumPy/OpenBLAS. No apples-to-apples Rust-framework comparison exists
yet; adding one (for example Candle/tch-rs/burn or a minimal Rust ML baseline)
is a future priority, not a claimed result.

## 20. PyTorch and TensorFlow comparisons

PyTorch, TensorFlow, JAX, PEFT, Hugging Face Transformers, ONNX (Python package),
CuPy, pyOpenCL and SciPy are **not installed** in the offline environment
(confirmed by the Mission 4 manifest `environment` and `blocked_external_references`).
Consequently Protocol 4.0 contains **no PyTorch or TensorFlow comparison**. The
matched reference tier is independent manual float32 NumPy 2.5.2 with
OpenBLAS 0.3.34 code authored for this protocol; calling those rows
"PyTorch" or "TensorFlow" results would be false. ONNX Runtime 1.30.0 is
present on the Python side but is not used by any M4 row (its use was in the
historical Protocol 3.0 scope, which remains untouched).

This absence is a material limitation, especially for LoRA (PEFT would be a
stronger baseline) and for full training steps (a PyTorch eager/compiled baseline
would include framework overhead absent from bare NumPy). The integrated-tier
asymmetry is disclosed in §18.3, and the honest conclusion is narrow: on this
host and these 10 manual NumPy float32 workloads, the new M4 components measure
3 wins, 4 losses and 3 statistical ties; nothing is claimed about PyTorch,
TensorFlow or JAX speed, accuracy or developer experience. Installing those
frameworks on a dedicated host and adding a future frozen protocol (without
altering Protocol 4.0 artifacts) is a top priority in §25.

## 21. GPU comparisons

Protocol 4.0 has **zero GPU rows**. The host GPU is a GeForce GT 730 (2 compute
units, 4 GiB, OpenCL C 1.1, CUDA compute capability 2.1) behind a legacy driver.
OpenCL 1.1 inference execution exists in the inherited `nyx_tensor::gpu` and
`nyx_aig::gpu`/`nyx_ai.graph.compile_gpu` f32 subset and is reported by
`nyxo ai doctor` (`opencl_gpu: available=true devices=1`), but it is not wired
into tensor/training/autograd or the four-line `nyxo.ai` workflow. CUDA is not
compiled into the build (`cuda_tensors=no`); `model.to("cuda")` fails with an
explicit error; `nyxo.ai` picks CPU (`usable training devices: cpu (best: cpu)`).

No CUDA toolkit, nvcc, CuPy, PyOpenCL or GPU-enabled PyTorch/TensorFlow is
installed, so no GPU framework comparison is possible or claimed. Protocol 3.0's
12 GPU rows (raw OpenCL operations, NYXO-ONLY, no CUDA) remain historical,
untouched and explicitly not a matched GPU comparison; no M4 GPU performance
claim is made. The GPU priority is honest: compile and validate real CUDA
kernels on suitable hardware, integrate GPU execution into autograd/training
with clear fallback rules, then build matched GPU baselines under a new frozen
protocol. Until then, "GPU support" means the documented inference-only OpenCL
subset and honest CUDA-unavailable diagnostics, not GPU training.

## 22. Numerical correctness

Protocol 4.0 treats correctness as a gate for timing eligibility: any failed
check forces INVALID. The independent validator `compare_results_m4.py`
enforces:

- For numeric-fingerprint rows (0, 1, 3, 4, 5, 6, 7, 9): float64 reduction
  fingerprint `(numel, first, sum, abs_sum)`; exact `numel`; tolerance
  `|diff| ≤ 2e-4 * max(1, |nyxo|, |ref|) + 1e-5` on `first`, `sum`, `abs_sum`;
  fingerprints constant across all 4 blocks and both sides. Row 4's declared
  `loss_value` matches within 1e-4 (7.477847 vs 7.477846). No undeclared extras.
- For training-step rows (2, 8): parameter counts identical across blocks/sides
  and equal to protocol (128 for BatchNorm1d; 147,712 for TransformerBlock);
  `loss_decreased == true` and `loss_last_measured < loss_first_measured` on
  both sides; first/last loss cross-side within 1e-4 (row 2: 0.702104 →
  0.689927 on both; row 8: 22.492752 → 2.100718 on both).
- AVI row (10): `roundtrip_verified == true` through decode(encode(video)) with
  all 4 frames, 320×240, RGB24, fps within 0.01; exact `encoded_bytes = 921928`;
  deterministic byte fingerprint constant across all blocks.
- Determinism/schema: name, category, shape, dtype, warmup, iters, rate unit and
  non-timing extras identical across matched blocks/sides; all raw samples
  finite and positive; totals/medians/rates/statistics recomputed from raw
  samples; FLOP/work-rate consistency; campaign raw/source hashes checked;
  Protocol 2.5 and 3.0 protocol hashes unchanged; classifications recomputed.

Result: 11/11 rows valid, 125/125 row checks, 7/7 global checks, 7/7 audit
checks, 0 failed, 0 INVALID. On top of protocol checks, workspace tests cover
gradient correctness (finite-difference gradcheck in `nyx_autograd`),
label-smoothed CE gradient/reference agreement, numerical stability of losses,
optimizer closed-form/convergence/resume properties, BatchNorm train/eval buffer
and checkpoint behaviour, attention/GQA/block checkpoint round-trip, and
example loss-decrease/reload equality. Examples A–F independently verify
parameter updates and reload equality (A: loss 0.9285 → 0.0803; B: MSE 3.9089 →
0.00069; C: 0.6133 → 0.0; D: 1.5173 → 0.0; E adapter: 7.8782 → 0.0002; F:
batch-vs-single max diff 0.0). Limits: float32 arithmetic with declared
tolerances, deterministic synthetic workloads, one host platform; no formal
proof, exhaustive floating-point study or cross-architecture reproducibility is
claimed.

## 23. Security

Mission 4 security-relevant behaviour and limits:

- **Checkpoint safety.** `nyxo.model.v1` parsing (`train.rs:1047-1120`) is a
  bounded structured parse: 8-byte magic check, header length and blob bounds,
  UTF-8 and JSON parse, exact format-string check, section lengths, rejection of
  trailing bytes, SHA-256 verification of weights and optimizer payloads when
  present, then Safetensors parsing. It does not deserialize pickles or execute
  model code. Weights-only checkpoints are rejected by `load_model`; custom
  `ai.Model` save/load is explicitly unsupported rather than silently unsafe.
  However, no dedicated fuzz audit of the new checkpoint parser was performed in
  M4; inherited P13 fuzz-style regressions cover other components (JSON/tool/
  media/security surfaces).
- **No fake capabilities.** CUDA requests fail with an informative error;
  transcription/speech raise `NotImplementedError` instead of returning dummy
  output; unsupported media/codecs and unknown API keywords/arguments raise
  explicit errors; OpenCL unsupported graph ops are rejected at compile time
  with no silent CPU fallback; unmerged LoRA saving is blocked.
- **Media bounds and validation.** Image decode validates headers, sizes and
  checksums with `MAX_IMAGE_PIXELS = 100,000,000`; resampling uses
  `MAX_RESAMPLE_FRAMES = 100,000,000`; video caps frames at
  `MAX_VIDEO_FRAMES = 200,000` and validates RIFF/AVI structure in
  `video.rs:350-540`. Decoders return explicit errors for unsupported variants.
  No claim is made that these limits constitute a complete denial-of-service
  hardening; malformed-input fuzzing of the new AVI codec is still desirable.
- **Network, secrets and tooling.** M4 adds no network calls or hosted API keys.
  The CLI/benchmark/examples run offline on local files; examples write only
  under `.tmp/mission4/`. Inherited agent security (WinHTTP TLS validation on
  Windows, header/URL/framing checks, secret redaction, sandbox
  `allow_network`, symlink-safe bundle verification) is unchanged and tested in
  the inherited suite. VS Code extension commands shell out to the configured
  local CLI; no telemetry or remote service was added.
- **Arbitrary code execution boundary.** Running a `.nyx` script, including
  `nyxo ai train`/`infer`, executes user code with the user's OS permissions;
  NYXO is not a sandbox for untrusted scripts. Model files are data parsed by
  the checkpoint/Safetensors readers, but users should still treat untrusted
  models as untrusted input. Dependency surface did not grow externally
  (`Cargo.lock` +2 lines for workspace crates only).

## 24. Test evidence

All commands run offline from the repository root with `CARGO_TARGET_DIR=E:\nyxo-target`;
Cargo jobs were run one at a time to avoid overloading the shared host.

| Evidence | Result | Log/artifact |
|---|---|---|
| `cargo test --offline --workspace` (after `eea2d3f`) | exit 0; 63 result lines; **464 passed, 0 failed, 0 ignored**; +32 over Mission 3's 432 | `E:/nyxo-target/scratch_m4/test_ws_final_docs.log` (134,852 bytes, mtime 2026-12-29T11:19:15Z; UTF-16 PowerShell capture) |
| `cargo check --offline --workspace` | exit 0 | workspace gate |
| `cargo build --release --offline -p nyxo_cli` | exit 0; 3m08s; 79 `nyx_runtime` warnings, 0 errors; rebuilt `nyxo.exe` 19,524,519 bytes SHA-256 `66c23839…af4c7c` | `E:/nyxo-target/scratch_m4/build_release_docs.log` |
| M4-focused workspace tests | `nyxo_api.rs` 16 tests (four-line workflow, regression/Huber/MAE, BCE-with-logits, CSV/JSON/dataset methods, checkpoint/resume, early stopping/schedules, summary/model methods, clear errors, aliases/namespaces, BatchNorm1d, label smoothing, attention/GQA/block, custom Model, token-level transformer + from_text, image folder classifier); `nyxo_media.rs` 4; `mission4_examples.rs` 2; `ai_cli.rs` 2; `optim_losses_test.rs` 7; `video_test.rs` 4; +3 tooling inline tests | `crates/*/tests/*` |
| `.nyx` AI cases | 12 cases in `crates/nyx_runtime/tests/ai_cases/` (`01_tensors`…`12_nyxo_media`, including `11_nyxo_four_line`, `12_nyxo_media`); byte-for-byte expected output checks | `cargo test --offline -p nyx_runtime --test ai_runtime` |
| Examples A–F + CLI infer | all 6 exit 0, all `X_OK True`; CLI infer `0.8,0.9`→`1` (0.013 s), `-0.9,-0.8`→`0` (0.013 s); overall PASS, run 2026-12-29T11:22:53Z at `eea2d3f` | `examples/ai/mission4/results/EXAMPLES_M4_RESULTS.md`, `examples_m4_results.json` |
| CLI error probes | 5+ scenarios exit 1 with typed message, traceback line and caret; unmerged LoRA `NotImplementedError`; missing checkpoint `OSError` in Example F | §2.3; scratch `error_probe/`; `errors_are_clear_and_never_silent` |
| CLI diagnostics | `nyxo ai doctor` exit 0 (`status: ok`, 17 modules, training device cpu, actual media/limitations text); `devices`; `benchmark --quick` 4 timed rows | `E:/nyxo-target/scratch_m4/{doctor_after_fix.txt,doctor_after_fix_json.txt,devices_after_fix.txt,benchmark_quick_after_fix.txt}` |
| VS Code headless smoke | `node editors/vscode/test/extension_smoke.js` → `extension smoke: OK (commands=16, CLI=E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe)`; 5 `nyxo.ai*` commands, snippets including `nyxai4` | `editors/vscode/test/extension_smoke.js` |
| Protocol 4.0 audit | 11/11 rows, 125/125 row checks, 7/7 global, 7/7 audit checks, `audit_ok=true` | `results/methodology_audit_m4.json`, `mission4_manifest.json` |
| Historical immutability | Protocol 2.5 SHA `ebcefe0a…f88b7e`, Protocol 3.0 SHA `572005a9…bd68c`, frozen `release/nyxo.exe` SHA `ac77afc6…2db13` unchanged | §18, Appendix A |

Not verified/available in M4: `cargo fmt --check` could not run because `rustfmt`
is not installed; no interactive VS Code GUI session; no dedicated codec/media
fuzzing; build emits 79 `nyx_runtime` warnings (not cleaned up); no Windows
non-x86, Linux/macOS runtime or cross-platform test run; Python benchmark
environment is CPython 3.14.7 / NumPy 2.5.2 only. Test evidence is real but is
not a claim of exhaustive verification.

## 25. Remaining limitations and priorities

**P0 — measured performance losses and missing baselines**

1. Fix the four Protocol 4.0 losses: native BatchNorm forward (S = 0.6736),
   integrated `BatchNorm1d` forward (S = 0.5347), BatchNorm training step
   (S = 0.2879) and label-smoothed cross-entropy backward (S = 0.4776). The
   losses are substantial (3.47× slower end-to-end BatchNorm step), so the next
   step is profiling/removing overhead, vectorising/fusing reductions and
   backward passes, and re-measuring under a new frozen protocol without editing
   Protocol 4.0 artifacts.
2. Install and measure real PyTorch, TensorFlow (and JAX) baselines plus a PEFT
   LoRA baseline on a dedicated host; the current manual NumPy reference is the
   strongest offline equivalent but cannot support any claim against those
   frameworks. Also add C++ and Rust-framework baselines once a C/C++ toolchain
   and a Rust DL framework are available. Keep Protocol 2.5/3.0/4.0 immutable;
   new measurements belong in a later protocol.

**P1 — capability gaps hidden by the four-line workflow's CPU/small-scale scope**

3. GPU training does not exist: OpenCL 1.1 is inference-only; CUDA is not
   compiled and the GT 730 is compute capability 2.1. Compile/validate CUDA
   kernels on supported hardware, integrate GPU tensors/autograd/training with
   explicit fallback and profiling, and then add honest matched GPU rows.
4. Native AOT does not accept `nyxo.ai`/`nyx_ai` high-level models or the new
   layers; `nyxo ai check` is only a front-end parse check and
   `model.compile` is not graph capture. Add real semantic checking, graph
   capture/optimisation and AOT support for the high-level subset, or keep the
   boundary explicit. The host lacks a C/C++ compiler (`native_aot` unavailable).
5. High-level training is CPU F32 only: no mixed precision/AMP, distributed or
   multi-device training, data-loader streaming, full metric suite, or custom
   `ai.Model` checkpoint save/load. Word-level/BPE training at scale, larger
   transformer quality evaluation, and real long-context inference evidence are
   not part of M4; inherited LLM/quantization features remain limited to the
   documented subsets and Protocol 3.0 evidence.

**P2 — surface completeness and verification debt**

6. Media coverage is intentionally narrow: PNG/BMP/PPM/PGM images only (no
   JPEG/WebP/GIF), WAV audio only (no MP3/FLAC), uncompressed 24-bit AVI only
   (no real codecs); `audio.transcribe`/`audio.speak` raise
   `NotImplementedError` because no ASR/TTS model ships; no external codec
   baseline. Add codecs/models only with honest dependencies and matched tests.
7. Data/interop/agents/vector remain inherited subsets: `nyx_data` is flat
   scalar columnar only (no Parquet/Arrow/SQL/streaming), `nyxo.data` exposes
   Dataset only; model formats are validated subsets, no production HF/GGUF/ONNX
   checkpoint or PyTorch conversion was exercised; Rust-only ANN APIs are not
   all exposed via `nyxo.vector`; no new Protocol 4.0 agent/vector/data rows.
8. Verification/security/tooling debt: no `rustfmt` check, 79 release-build
   warnings, no dedicated fuzzing of the new checkpoint/AVI parsers, no
   interactive VS Code GUI test, no energy/profiling counters, no CPU pinning
   and shared-host timing spikes (rows 7–9); results are specific to this
   Windows x86-64 AVX1 host and cannot be generalized. Documented model/server
   deployment and hosted-LLM tests remain unverified (no API key/network
   provider in this environment).

The state of the language after Mission 4 is therefore real and usable for the
targeted four-line workflow on CPU with coherent namespaces, real training,
examples, CLI, editor support, tests and a fair, fully audited Protocol 4.0
scorecard that records 3 wins, 4 losses, 3 statistical ties and 1 NYXO-ONLY
row. It is **not** evidence of superiority over PyTorch/TensorFlow/CUDA stacks
or of production-scale LLM/multimodal capability; those remain explicit,
prioritized gaps rather than hidden claims.

## Appendix A — Reproduction commands and artifact hashes

PowerShell from repository root (run one Cargo job at a time):

```powershell
$env:CARGO_TARGET_DIR = 'E:\nyxo-target'
cargo test --offline --workspace
cargo build --release --offline -p nyxo_cli

$exe = 'E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe'
& $exe ai doctor
& $exe ai devices
& $exe ai benchmark --quick
$env:PYTHONUTF8 = '1'
python examples\ai\mission4\run_examples.py --bin $exe

cargo build --release --offline -p nyx_ai_bench
python benchmarks\ai\run_campaign_m4.py --pause-between-blocks 2 --pause-between-steps 0.3
python benchmarks\ai\compare_results_m4.py
node editors/vscode/test/extension_smoke.js
```

Raw Protocol 4.0 blocks (`benchmarks/ai/results/raw_m4/`) SHA-256: block1_nyxo
`98089218f34dc85506d2d4d253c3d1bf3b11a6e5e223b89773f185d5ac64e229` (15,956 B);
block1_python_m4 `5ec1f5aab1fbb28c8aa16216ce7bbc955035e7df4e5aeda4244a7df77dacd0da`
(19,337 B); block2_nyxo `2eaa40a43fab1ac79f1a2707e20e8241516aeea00ea8874f7fa54978fb0c0368`
(15,978 B); block2_python_m4 `edbac8dd3ee92ec035e7670b8a5f8aec3c788d2bca882ffa7e40b369385c2bd8`
(19,321 B); block3_nyxo `ab63be52f3f6b9d33af0d6fd90d30c5f703ebc1100d51b933a4f6af62c7bcb09`
(15,981 B); block3_python_m4 `bba4a779193b86bc8caed86c415e542aac5425f2af4422ae7cc1bdb5dee9969b`
(19,328 B); block4_nyxo `0ad98fe6134ce159fa57ac6a29efd17535c3bbaefa9802d9bb3b0bdd9368de81`
(15,960 B); block4_python_m4 `0613f81bacf0362bfad7a0f4fc8d7bc49e7247f8a27e151f2f2bd550bd2168ce`
(19,321 B); campaign_run.json `fc82223a20bd17a74ab4db32e0a35ca9a87150cbedff3074f1af644be8b79867`
(10,276 B). Campaign source hashes in `campaign_run.json` and
`methodology_audit_m4.json` are `python_baseline_m4.py`
`66bb557678f945e8182855958f6093a09886140748551c3349456c8b72351c52`,
`run_campaign_m4.py`
`fa8baa1738eba4a5db76ce86e535219b6ab68fb49e432633abbf5a3403cd6dc9`,
`harness/src/m4.rs`
`0358551e4937f4c11939edd5c719fec6c399106d78d985bde81edf9b53181004`,
`harness/src/main.rs`
`d55416a23ed2c0eec3bf50552e1e9950b14ec1a9177b78e0d74b802e60f8842d` and
`harness/src/common.rs`
`f05c5da70ea6dafe708a560e4bde1b9c3fd2fedbf7a65addfdb9a2cd08eb52ca`.
The auditor `compare_results_m4.py` SHA-256 is
`c3ad3be2ed0bd52cb0f11d0d9ef5e83fda60f06936ecbc7b4b84042d20337fac`
(76,509 B); the inherited `compare_results.py` recorded in the audit's
reference sources is `50299fadb8d92455e736c1a48d0f2ff456c801e4fe5139e0a102661c9834976d`.
Frozen `release/nyxo.exe` was never modified.

*End of report.*
