# ADR-0026: High-level AI workflow (Mission 4) and Protocol 4.0

- **Status:** Accepted (implementation record). Adds the high-level `nyxo.ai`
  stdlib, M4 neural-network/media/CLI/VS Code work and Protocol 4.0
  (`benchmarks/ai/benchmark_protocol_m4.json`,
  `benchmarks/ai/AI_BENCHMARK_PROTOCOL_4.md`). Historical Protocol 2.5 and
  Protocol 3.0 protocols, raw data, manifests, comparisons, scorecards and
  reports remain byte-for-byte unchanged and authoritative for their own rows;
  Protocol 4.0 supersedes neither.
- **Date:** 2026-12-29
- **Deciders:** NYXO AI program (Mission 4 — Project Apollo)
- **Related:** [ADR-0011](0011-ai-hardware-backend.md),
  [ADR-0012](0012-native-ai-stack.md),
  [ADR-0013](0013-ai-graph-optimization-and-benchmarks.md),
  [ADR-0014](0014-nyxo-gpu-backend.md),
  [ADR-0015](0015-aot-tensor-compiler.md),
  [ADR-0016](0016-inference-quantization-interop.md),
  [ADR-0017](0017-training-engine-hardening.md),
  [ADR-0018](0018-agent-transport-streaming-ann-hardening.md),
  [ADR-0019](0019-omniversal-fast-paths-and-multimodal.md),
  [ADR-0020](0020-nyx-data-columnar-engine.md),
  [ADR-0021](0021-aig-opencl-gpu-execution.md),
  [ADR-0022](0022-cli-project-deploy-and-doctor.md),
  [ADR-0023](0023-vscode-extension-cli-integration.md),
  [ADR-0025](0025-ai-performance-mission-3-protocol-3.md).

## Context

Mission 3 left a native, CPU-first stack (`nyx_tensor`, `nyx_autograd`,
`nyx_nn`, `nyx_agents`, `nyx_aig`, `nyx_media`, `nyx_data`) exposed through
the low-level `nyx_ai` bridge, with 432 tests and Protocol 3.0's 75 rows. A
beginner still had to write manual tensors/autograd/training loops, there was
no `nyxo.ai` package, no `nyxo ai` CLI, no M4 BatchNorm1d/label-smoothed
cross-entropy/GQA/LoRA bridge, no runtime image/audio/video binding, and no
AVI video support. The Mission 4 requirement was a four-line workflow
that performs real training, real parameter updates, loss decrease, checkpoint
save/load and single-item inference, with honest benchmarks for the new work.

Hard limits on the reference host: Windows 10 x86_64, Intel i7-3770 (AVX1
only), no CUDA toolkit or usable CUDA GPU (GT 730 cc 2.1, OpenCL 1.1
inference-only), no C/C++ compiler (`native_aot` compiler=none), no PyTorch,
TensorFlow, JAX, PEFT, transformers, FAISS, hnswlib, llama.cpp, SciPy, OpenCV,
PyAV or ffmpeg, no hosted LLM API key, and no live VS Code GUI. NumPy 2.5.2
(OpenBLAS 0.3.34), ONNX Runtime 1.30.0, pandas 3.0.5, Pillow 12.3.0 and
rapidocr-onnxruntime 1.2.3 are installed.

## Decision

### 1. High-level `nyxo.ai` stdlib and runtime bridge

- New bridge under `crates/nyx_runtime/src/ai/nyxo/{mod,spec,dataset,train,device,media}.rs`,
  registered as a native module with **64 direct names** and **17 submodules**
  (`tensor`, `autograd`, `nn`, `optim`, `losses`, `data`, `models`,
  `inference`, `agents`, `vector`, `train`, `device`, `graph`, `formats`,
  `vision`, `audio`, `video`). Instances use native Rust payloads dispatched by
  the interpreter; ordinary non-AI code does not enter this path.
- The four-line workflow (`Sequential` → `compile` → `Dataset.from_csv`/other
  constructors → `fit`) executes real forward/backward/optimizer parameter
  updates on the interpreter/VM (tier 3), not a wrapper or stub. Supported:
  `Sequential`, `Dense`, `Conv2D`, `MaxPool2D`, `Flatten`, `Embedding`,
  `BatchNorm1D`, `TransformerBlock`, activations, `compile` with SGD/Adam/AdamW
  and eight losses (including label smoothing and Huber), metrics, constant/
  cosine/linear/step schedules, `fit` with validation/early stopping/gradient
  clipping/accumulation/checkpoint/resume, `evaluate`, `predict`,
  `predict_classes`, `predict_proba`, `summary`, `save`/`load_model`,
  `save_checkpoint`/`load_checkpoint` (`nyxo.model.v1`, magic `NYXOMOD1`,
  SHA-256 checked), and LoRA `attach_lora`/`merge_lora`.
- `Dataset` supports CSV/JSON/JSONL via `nyx_data` plus arrays, tensors, image
  folders via `nyx_media`, and text windows; with split/shuffle/normalize/
  take/head/tail/batch/batches/to_dict. No streaming, Parquet/Arrow or SQL
  dataset; `nyx_data`'s relational API remains Rust-only.
- Explicit errors instead of silent fallback: calling an uncompiled model,
  missing `loss`, unknown `fit` keyword, missing CSV column, CUDA device,
  unmerged LoRA save and missing checkpoint all raise typed NYXO exceptions
  with actionable text. Custom `ai.Model` checkpoint save/load is explicitly
  unsupported. Saving unmerged LoRA adapters raises `NotImplementedError`
  directing the user to `merge_lora()` or `state_dict()`.
- `nyxo.ai` is interpreter/VM-only; native AOT does not accept it. `nyxo ai
  check` is a lex/parse + string-detection check, not semantic AI checking or
  graph capture.

### 2. New `nyx_nn` and `nyx_media` components

- `nyx_nn`: `BatchNorm1d` (train/eval running statistics, buffers in
  checkpoints), `cross_entropy_loss_smoothed` (validated 0 ≤ ε < 0.5),
  `MultiHeadAttention`/grouped-query attention/`TransformerBlock` training
  paths, and `Linear::attach_lora`/`merge_lora` with `LoraParts` (frozen base
  weights; unmerged adapters excluded from checkpoints). Existing M3 layers,
  autograd and tensor crates are not otherwise changed (the diff in
  `6c71886..HEAD` leaves `nyx_tensor`, `nyx_autograd`, `nyx_agents`, `nyx_aig`,
  `nyx_data`, `nyx_json` and `nyx_frontend` at zero lines changed; `nyx_nn`
  M4 additions are concentrated in `layers.rs`, `losses.rs`,
  `transformer.rs`, `optim_losses_test.rs`, plus the `ai/nn.rs` bridge).
- `nyx_media`: new `video.rs` (540 lines) implementing uncompressed 24-bit RGB
  AVI encode/decode, tensor conversion, uniform temporal sampling, patch
  embedding and A/V duration delta (`MAX_VIDEO_FRAMES = 200,000`). Images stay
  PNG/BMP/PPM/PGM; audio stays WAV PCM/float with radix-2 FFT/STFT/log-mel/
  MFCC. `audio.transcribe` and `audio.speak` deliberately raise
  `NotImplementedError` (no ASR/TTS model). `video.embed` is temporal sampling
  plus patch embedding, not a learned multimodal model.

### 3. CLI, VS Code and examples

- `nyxo ai` subcommands implemented in `crates/nyxo_cli/src/main.rs`:
  `init [dir]` (scaffold with overwrite refusal and name validation), `check
  <file>...`, `devices`, `doctor [path]` (hardware/software/backend/format/
  media compatibility and explicit limitations, human and `--json`),
  `benchmark [--quick]` (5-rep quick or 30-rep full; real tensor/MLP timings),
  `train <file>` and `infer <file>` (execute the file on tier 3 with
  `--input`, `--checkpoint`, generation flags, `--quiet`). The rebuilt release
  CLI is separate from the preserved frozen `release/nyxo.exe`.
- VS Code extension (`editors/vscode`) adds 5 AI commands (16 total), AI
  completions/hovers/snippets (21 snippets); verified only by the headless
  `node editors/vscode/test/extension_smoke.js` smoke test, not a live GUI.
- Six executed examples in `examples/ai/mission4/` (A classification, B
  regression, C image classification, D tiny transformer LM, E LoRA
  fine-tuning, F inference) run against the rebuilt release binary with
  recorded stdout/timings and computed `X_OK True` checks.

### 4. Protocol 4.0 benchmark and audit

- New immutable-protocol artifacts only: `benchmark_protocol_m4.json`
  (SHA-256 `559eec70…f7f40`, 11 rows), `AI_BENCHMARK_PROTOCOL_4.md`,
  `run_campaign_m4.py`, `python_baseline_m4.py`, `compare_results_m4.py`,
  `results/raw_m4/`, `results/comparison_m4.{json,md}`,
  `results/methodology_audit_m4.json`, `mission4_manifest.json`,
  `MISSION_4_SCORECARD.md`. Protocol 2.5/3.0 artifacts and frozen
  `release/nyxo.exe` are never written.
- Rows: 10 matched against executable manual NumPy 2.5.2/OpenBLAS 0.3.34
  float32 references (native BatchNorm forward; integrated BatchNorm1d forward/
  train step, label-smoothed CE forward/backward, MHA forward, GQA forward,
  TransformerBlock forward/train step, LoRA Linear forward) + 1 native AVI
  encode row NYXO-ONLY. Tiers are reported separately (native 1 matched + 1
  NYXO-ONLY, integrated 7, end-to-end 2); no cross-tier pooled headline.
- Protocol statistics: 30 reps/run, 4 ABBA blocks, 120 pooled samples/side for
  each matched row, no outlier trimming, 2,000-resample
  seeded percentile bootstrap 95% CI for S, two-sided tie/continuity-corrected
  Mann-Whitney U at α = 0.01, Welch diagnostic, strict WIN/LOSS requiring S
  outside 1, CI excluding 1 and p < 0.01; ties never count as wins.
- Final Protocol 4.0 outcome: **3 WIN / 4 LOSS / 3 STATISTICAL TIE / 1
  NYXO-ONLY / 0 INVALID**; 125/125 row checks, 7/7 global checks, 7/7 protocol
  audit checks, `audit_ok=true`. Winners: label-smoothed CE forward 1.0127,
  GQA forward 1.2038, block forward 2.4144. Losses: native BN forward 0.6736,
  BatchNorm1d forward_train 0.5347, BatchNorm1d train_step 0.2879,
  label-smoothed CE backward 0.4776. Ties: MHA forward 0.9954, block train
  step 1.0180, LoRA Linear forward 0.8998. NYXO-ONLY AVI encode 1.2667 ms,
  727.82 MB/s, 921,928 bytes, roundtrip true. Unavailable frameworks
  (PyTorch/TensorFlow/JAX/PEFT, C++/Rust DL frameworks, GPU references) are
  documented as not installed/not measured; no competitor productivity
  numbers are invented.

## Consequences

- The defining four-line workflow is real and testable; `cargo test --offline
  --workspace` reports **464 passed, 0 failed, 0 ignored** across 63 result
  lines (+32 over Mission 3), including 12 byte-exact `.nyx` AI cases and the
  six M4 examples; `cargo check --offline --workspace` exits 0. Release CLI
  build exits 0 with 79 `nyx_runtime` warnings (not cleaned up).
- `nyxo.ai` remains a high-level facade over native crates: training is F32
  CPU-only, there is no AMP/GPU/distributed training, no CUDA kernels, no
  ASR/TTS, no compressed image/video codecs, no streaming dataset, no custom
  `ai.Model` checkpoint save/load, and no AOT support. `nyxo ai check` is not
  an AI type checker; VS Code was only headless-smoke tested.
- Protocol 4.0 honestly reports four losses and three ties on new workloads;
  the M4 attention modifications are not a production LLM claim. References
  are manual NumPy, not PyTorch/TensorFlow. Shared-host scheduling spikes are
  retained untrimmed and documented.
- Documentation updated: `README.md`, `docs/ai/README.md`,
  `docs/ai/STATUS.md`, `docs/ai/ARCHITECTURE.md`, `docs/ai/TRAINING.md`,
  `docs/ai/BENCHMARKS.md`, this ADR, and
  `docs/ai/NYXO_MISSION_4_FINAL_REPORT.md` (with a byte-identical Desktop
  copy). Historical reports/benchmarks are preserved.

## Alternatives considered

- **A thin wrapper mapping `nyxo.ai` onto Python/PyTorch or a sidecar:**
  rejected; violates zero-dependency/offline rules and the mission's real
  native training requirement.
- **Only adding examples/tests around existing low-level APIs:** rejected; the
  high-level bridge, M4 layers, CLI/VSCode support and media/video runtime are
  implemented in the workspace crates.
- **Benchmarking against PyTorch/TensorFlow/JAX/PEFT:** impossible on this
  host (not installed offline); rejected instead of fabricating. Manual NumPy
  float32 references keep the comparisons fair and executable.
- **Trimming slow reference samples or loosening strict classification:**
  rejected; all raw samples are kept, spikes widen CIs, and ties remain ties.
- **Claiming GPU/CUDA or AOT support for `nyxo.ai`:** rejected; CUDA is not
  compiled, `nyxo.ai` is interpreter/VM-only, and errors are explicit.

## Revisit criteria

Revisit when CUDA tensor/autograd kernels or a usable GPU training backend
exist; when PyTorch/TensorFlow/JAX/PEFT and a C++/Rust deep-learning framework
are installed for stronger baselines; when `nyxo.ai` needs native AOT lowering
or custom `ai.Model` checkpointing; or when the measured losses (BatchNorm1d
forward/train step, label-smoothed CE backward) and ties can be optimized
without changing workloads or tolerances. Also revisit after live VS Code GUI
testing, streaming/Parquet datasets, production-scale LLM/multimodal training,
or ASR/TTS support are added.

## References

- `benchmarks/ai/benchmark_protocol_m4.json`, `AI_BENCHMARK_PROTOCOL_4.md`,
  `MISSION_4_SCORECARD.md`, `mission4_manifest.json`,
  `results/comparison_m4.md`, `results/comparison_m4.json`,
  `results/methodology_audit_m4.json`, `results/raw_m4/`.
- `docs/ai/NYXO_MISSION_4_FINAL_REPORT.md` (byte-identical Desktop copy).
- `examples/ai/mission4/` and `results/EXAMPLES_M4_RESULTS.md`.
- `docs/ai/STATUS.md`, `ARCHITECTURE.md`, `TRAINING.md`, `BENCHMARKS.md`,
  `README.md`; historical `NYXO_AI_PERFORMANCE_MISSION_3_REPORT.md` and
  `NYXO_ULTIMATE_AI_LANGUAGE_REPORT.md`.
