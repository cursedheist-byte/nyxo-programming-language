# 07 — AI training engine

> **Status:** Phase 0 design. First implementation Phase 8. Nothing in this document is implemented or benchmarked yet.
> **Promise:** a reproducible, inspectable training workflow with honest reports. **Not promised:** that an arbitrary dataset will produce a good model, or that automatic choices beat expert tuning.

## 1. User-facing contract

The brief's workflow is the design target:

```python
call locate("C:/datasets/example.json")

model = AI.create(
    type="language_model",
    parameters="auto"
)

train model
```

Each step has a distinct job:

| Step | Job | Does **not** do |
|---|---|---|
| `locate(path)` | Validate, fingerprint, inspect, and register a dataset | Download, mutate, or silently clean data |
| `AI.create(...)` | Infer/validate the task and produce a concrete model/training plan | Train, allocate a GPU indefinitely, or hide an unsupported task |
| `train model` | Execute the plan, checkpoint, evaluate, and write a report | Guarantee quality or silently change the plan on failure |

The canonical explicit form binds the handle:

```python
dataset = locate("data/train.jsonl")
model = AI.create(type="language_model", parameters="auto", dataset=dataset)
train model
```

Both forms are supported. Implicit dataset selection is convenient for the first example and forbidden when ambiguous (§4.2).

## 2. Objects and state

```text
Dataset ──> TaskSpec ──> ModelPlan ──> TrainingRun ──> TrainedModel
```

| Object | Stable fields | Mutable state |
|---|---|---|
| `Dataset` | id, path/URI, content hash, format, schema, row counts, split hashes, license metadata (user-supplied) | none after registration |
| `TaskSpec` | task kind, target, feature/text/image columns, metrics, class labels | none |
| `ModelPlan` | architecture, parameter count, tokenizer, optimizer, batch/epoch budget, device, seed, estimated memory/time | plan revisions are explicit and recorded |
| `TrainingRun` | run id, plan hash, environment, start time, seed | status, step, metrics, checkpoints, logs |
| `TrainedModel` | run id, weights path, tokenizer/config paths, model card, metrics | lifecycle: created → training → evaluating → ready/failed/interrupted |

`model.status` is one of `planned`, `training`, `evaluating`, `ready`, `failed`, `interrupted`. A failed or interrupted run preserves its last good checkpoint and report fragment. `model.report` is available only after evaluation completes.

## 3. Dataset acquisition: `locate`

### 3.1 Accepted inputs

Phase 8 supports local filesystem paths only:

| Format | Detection | Notes |
|---|---|---|
| JSON | `.json` | Top-level array of objects, or an object with a `data` array; newline-delimited JSON is preferred for large files |
| JSONL | `.jsonl`, `.ndjson` | One object per line; trailing blank lines ignored; malformed line reports line number |
| CSV | `.csv`, `.tsv` | Header required; delimiter detected conservatively; quoted fields per RFC 4180 |
| Parquet | `.parquet` | Columnar; schema read via the pinned Arrow implementation; no arbitrary codecs beyond the allowlist |
| Image directory | directory | Class-per-subdirectory (`root/cat/*.jpg`) for classification; supported extensions are allowlisted |
| Text directory | directory | `.txt` files; one document per file or one JSONL record per line; encoding must be UTF-8 |

Archives (`.zip`, `.tar`) are not auto-extracted. URLs are not fetched. A future `locate` may accept `https://` only with explicit consent and a pinned checksum; it is not in Phase 8.

### 3.2 Validation and fingerprinting

`locate` performs:

1. Path resolution, existence, readability, and regular-file/directory checks; symlinks are resolved and the resolved path is recorded.
2. Size and row-count limits from configuration; a dataset above the limit is rejected with instructions, not partially read.
3. Format sniffing by extension plus content; a mismatch is an error, not a guess.
4. UTF-8 validation for text formats; invalid bytes are reported with offsets. No lossy replacement.
5. Schema inference: field names, inferred types, nullability, cardinality estimates, min/max for numerics, text length distribution.
6. Content fingerprint: BLAKE3 over normalized content plus a format-specific structural hash. The manifest records both.
7. Duplicate detection where cheap (exact row hash); near-duplicate detection is a later, opt-in analysis.
8. A `dataset.json` manifest is written next to the cache (not next to the user's data) containing hash, schema, counts, and split hashes.

`locate` never rewrites the source dataset. Cleaning, filtering, and augmentation are explicit transformations that produce a new `Dataset` with a parent hash.

### 3.3 Registration and implicit selection

`locate` registers the returned handle in the run's dataset registry and returns a `Dataset`. Re-locating identical content returns the same handle; different content at the same path is a different dataset and is reported as such.

When `AI.create` or a training plan needs a dataset and `dataset=` is omitted:

| Registered datasets | Behavior |
|---|---|
| exactly one | Use it, and log the selected dataset id and hash |
| zero | `DatasetMissingError` (`NYX7101`) with a `locate(...)` example |
| two or more | `DatasetAmbiguousError` (`NYX7102`) listing ids, paths, and hashes; require `dataset=` |

The `call locate(...)` form with no binding is accepted for the brief's sketch and has the same registration effect. It is flagged by `nyxo check` as a style warning because the handle cannot be reused explicitly.

### 3.4 Splits

Unless the dataset provides explicit split columns/files, `AI.create` creates deterministic splits from a seed:

- default 80/10/10 train/validation/test for tabular and image data;
- 90/5/5 for language modeling by default, because tokens are the scarce resource (configurable);
- classification splits are stratified by target when class counts permit;
- group-aware splitting is used only when a group column is declared; otherwise grouping is not guessed;
- time-series splitting is explicit (`split="time"` with a time column), never silent.

Split assignment is by stable hash of a row key (or file path) so it does not depend on filesystem order. The test split is materialized but not touched during training or model selection.

### 3.5 Quality gates

Hard errors (stop before training):

- empty dataset, unreadable rows, missing target column, target with one class for classification, no text field for a language model;
- invalid labels, duplicate column names, schema changes between chunks;
- test-set overlap with training rows detected by exact hash (for grouped or duplicated data, a warning plus required confirmation if the user insists).

Warnings (reported, not silently fixed):

- very small data for the chosen architecture;
- severe class imbalance;
- high missing-value rate;
- potential target leakage (a feature nearly perfectly correlated with the target);
- text with excessive truncation under the proposed context length;
- images with inconsistent modes/sizes.

Defaults are configurable, but the report always states the thresholds used. The engine does not delete or impute rows without recording the transformation.

## 4. Model creation: `AI.create`

### 4.1 Signature

```python
model = AI.create(
    type="language_model",       # required
    parameters="auto",          # "auto" or a positive integer
    dataset=None,               # Dataset; otherwise the unique registered dataset
    *,
    target=None,                 # column name for supervised tasks
    task=None,                   # explicit task override where a type permits several
    text_column=None,
    image_column=None,
    base=None,                   # explicit fine-tune base; requires license consent
    device="auto",               # "auto", "cpu", "cuda:N", "mps"
    seed=0,
    budget=None,                 # mapping of limits; see §4.5
    pretrained=False,            # never enabled silently
)
```

`type` values: `language_model`, `image_classification`, `image_generation`, `regression`, `classification`, `speech`, `custom`. Unsupported types fail with the phase in which they are planned (`NYX7106`), not with a fake plan.

`parameters` is either `"auto"` or a positive integer parameter budget. The integer is a **target**, not a promise: the planner may select the nearest supported size and must report the actual count.

### 4.2 What creation does

1. Resolves and validates the dataset (§3).
2. Infers or validates the task; ambiguity is an error, not a coin flip.
3. Analyzes schema, label distribution, text lengths, image sizes, and dataset size.
4. Detects hardware and estimates memory/time for candidate architectures.
5. Selects an architecture, tokenizer/preprocessing, optimizer defaults, batch size, precision, and checkpoint policy.
6. Produces a `ModelPlan` with rationale, risks, and the estimated resource envelope.
7. Returns a model object with `status="planned"`. It does not start training.

`AI.create` may be slow (dataset scan, hardware probe), but it must not allocate the full training working set or hold a GPU context indefinitely. The plan is inspectable before training:

```python
print(model.plan.architecture, model.plan.parameters, model.plan.batch_size)
print(model.plan.rationale)
```

### 4.3 Task inference

| Requested type | Inferred task | Required evidence |
|---|---|---|
| `classification` | binary/multiclass classification | non-numeric low-cardinality target, or explicit `task="classification"` |
| `regression` | regression | numeric target with sufficient distinct values |
| `language_model` | causal language modeling | a text field/JSONL `text`, or `text_column` |
| `image_classification` | image classification | class directories or label column + image paths |
| `image_generation` | image generation | not supported in Phase 8; explicit `NYX7106` |
| `speech` | speech tasks | not supported in Phase 8; explicit `NYX7106` |
| `custom` | user-defined | explicit factory and trust acknowledgement; Phase 8.5 |

A numeric target with few distinct values is not automatically classification; the planner reports the ambiguity and requires `task=`. A target with thousands of classes is not automatically language modeling. Guessing is how silent mistakes happen.

### 4.4 Architecture selection

The auto planner picks from a small, supported matrix. The exact library versions are pinned by the sidecar lockfile.

| Task | Default | Alternatives | Selection notes |
|---|---|---|---|
| Tabular classification/regression | Gradient-boosted trees (LightGBM) | Regularized linear model; small MLP | Trees for tabular data; MLP when the user asks or the data is very wide/sparse and trees underperform the baseline |
| Text classification | TF-IDF + linear classifier | Fine-tune a small transformer | The linear baseline is fast and strong for small data; transformer fine-tuning requires enough data, an accepted base license, and hardware budget |
| Language modeling (from scratch) | Decoder-only Transformer (GPT-style), sizes from ~10M to ~200M parameters | Smaller n-gram/linear baseline for tiny corpora | Chosen when no explicit base model is given; tokenizer trained on the training split only |
| Language modeling (fine-tune) | Small pretrained decoder | None in Phase 8 unless explicitly available | Requires `base=` and `pretrained=True`; no silent download |
| Image classification | Small CNN/ResNet trained from scratch | Fine-tune a bundled permissively licensed checkpoint only when cached and consented | No automatic network fetch |
| Image generation | Diffusion | — | Phase 9, not Phase 8 |
| Speech | CTC/Whisper-family | — | Phase 9+ |
| Custom | User-provided | — | Phase 8.5; explicit trust and sandbox rules |

The planner always trains and reports a **baseline** (majority class, mean predictor, or unigram language model) so the report can say whether the selected model actually learned anything. A model that loses to the baseline is reported as such, not hidden.

Pretrained weights are never downloaded or used silently. `pretrained=False` is the default. Enabling it requires an explicit base identifier, a license acknowledgement, and a cached, hash-verified artifact.

### 4.5 Budgets and estimates

```python
budget = {
    "max_seconds": 600,
    "max_memory_gb": 8,
    "max_epochs": 3,
    "max_tokens": 20_000_000,
}
```

- The planner estimates parameter memory (weights, gradients, optimizer state) and activation memory for candidate batch sizes. The estimate is labeled an estimate and refined during the first steps.
- If the estimate exceeds the budget, it reduces batch size, sequence length, or model size in that order, recording every reduction. It does not silently switch task or dataset.
- A plan that cannot fit raises `ResourceEstimateError` (`NYX7107`) with the largest candidate that fits, if any.
- Time budgets are enforced between steps; a hard kill is a last resort after checkpointing.

## 5. Training: `train model`

### 5.1 Statement semantics

```python
train model
train model with {"epochs": 3, "learning_rate": 3e-4, "resume": True}
```

- `model` MUST be a bound local or global name holding an AI model object created by `AI.create`. Arbitrary expressions are not accepted in v1.0.
- The statement is synchronous and blocks the current thread, showing progress through `@display` or the terminal. It is forbidden inside `async def` (`NYX6201`); use `await AI.train_async(model)` in Phase 8.5.
- It mutates the model object: `status`, `history`, `checkpoints`, `report`. It returns no value.
- The `with` expression must be a mapping. Unknown keys are errors, not ignored. Allowed keys are training hyperparameters and run controls; architecture and dataset changes are not allowed here.
- If the run fails, the exception includes the last checkpoint path and a report fragment. A retry with `resume=True` continues from that checkpoint when the plan hash matches.

### 5.2 Run lifecycle

```text
planned -> validating -> preparing -> training -> evaluating -> ready
                                  |             |
                                  +-> interrupted / failed
```

1. **Validating:** re-check plan hash, dataset hash, environment, and checkpoint compatibility.
2. **Preparing:** provision/verify the sidecar environment, tokenizer, data loader, and output directory. Existing outputs require confirmation unless `overwrite=True`.
3. **Training:** steps/epochs, periodic validation, checkpointing, metrics, progress. OOM recovery is recorded (§5.5).
4. **Evaluating:** load the best checkpoint, evaluate on validation and then the untouched test split, compute baselines and confidence intervals where applicable.
5. **Ready:** write `report.json`, `report.md`, `model_card.md`, manifest, and export metadata. The model is loadable.

### 5.3 Defaults

| Setting | Default |
|---|---|
| Optimizer | AdamW |
| Learning rate | Task-specific; reported in the plan |
| Schedule | Linear warmup + cosine decay; warmup 5% of steps |
| Gradient clipping | 1.0 global norm |
| Precision | AMP on supported CUDA; fp32 otherwise |
| Epochs | Plan-specific; tabular 3, language model 1 pass over tokens by default |
| Batch size | Auto from memory estimate, capped by task defaults |
| Validation | Every epoch or every N steps for long runs |
| Checkpoint | Every N minutes and at the end of each epoch; keep last 2 plus best |
| Early stopping | Patience based on validation metric; reported when triggered |
| Seed | `0` unless set on the model |

Defaults are not claims of optimality. The plan records every default and the reason it was chosen.

### 5.4 Reproducibility

The report records: dataset hashes and split hashes; source/compiler version; sidecar and library versions; Python version; GPU model/driver/CUDA/cuDNN; CPU/RAM; OS; seed; determinism flags; batch size and accumulation; all hyperparameters; start/end time; and the exact command.

Bitwise reproducibility is promised only where the backend can deliver it. `deterministic=True` disables nondeterministic kernels, TF32, and benchmark autotuning where possible, and the report says whether the run was bitwise reproducible. Across different GPUs or library versions, identical results are not promised.

### 5.5 Out-of-memory and interruption

- On CUDA OOM, the trainer checkpoints if possible, frees caches, halves the batch size, and retries at most twice. Every retry is reported as a plan deviation. If it still fails, `TrainingOOMError` (`NYX7108`) explains the smallest batch attempted and suggests a smaller model, shorter sequence, or gradient accumulation.
- Gradient accumulation is preferred over an unchecked batch reduction when it preserves the effective batch size; the choice is recorded.
- Ctrl-C requests a graceful stop: finish the current step, checkpoint, mark `interrupted`, and exit. A second Ctrl-C kills the sidecar; the last complete checkpoint remains.
- The runtime never deletes a previous checkpoint to make room without keeping the best/last according to policy, and never deletes the user's dataset.

### 5.6 Progress and logs

Progress is real: completed steps/tokens over the planned total, current loss, validation metric, learning rate, elapsed/ETA, and checkpoint events. If the total is unknown, show steps and elapsed time, not a fake percentage.

Logs are JSONL (`run.jsonl`) with step records and a human-readable console view. TensorBoard-compatible event output is optional. Logs redact dataset paths only if configured; by default local paths are recorded for reproducibility.

## 6. Evaluation and reporting

### 6.1 Metrics

| Task | Primary | Additional |
|---|---|---|
| Classification | Macro F1 (multiclass), F1 (binary) | Accuracy, per-class precision/recall/F1, confusion matrix, calibration error, baseline comparison |
| Regression | MAE | RMSE, R², residual summary, baseline comparison |
| Language modeling | Validation loss / perplexity | Bits per byte, token accuracy, sample generations with seed and prompt |
| Image classification | Top-1 accuracy | Top-5 where applicable, per-class metrics, confusion matrix |

Metrics are computed on the declared split. The test split is evaluated once at the end; if the user tunes against it, the report labels it as a validation result.

For small test sets, the report includes bootstrap 95% confidence intervals for the primary metric where the metric supports it. It does not present a single number as certainty.

### 6.2 Model card

`model_card.md` includes: intended use, out-of-scope use, dataset description and known gaps, preprocessing, architecture and parameter count, training compute/time, metrics with split definitions and confidence intervals, baseline, limitations, license/usage restrictions supplied by the user, and contact/owner fields if provided. Missing fields are marked `not provided`, not invented.

### 6.3 Artifact format

A saved model is a directory (later optionally a `.nyxmodel` archive):

```text
model/
  manifest.json          # format version, hashes, plan, environment
  config.json            # architecture and preprocessing
  tokenizer.json         # if applicable
  weights.safetensors    # weights only; never pickle
  model_card.md
  report.json
  report.md
```

Loading validates every hash and rejects unknown formats. Pickle is never used for weights, tokenizers, or metadata. Archive extraction, when added, rejects absolute paths, `..`, symlinks, and duplicate entries.

ONNX export is optional and verified against the native model on a fixed input batch before it is reported as successful.

## 7. Sidecar architecture

### 7.1 Why a sidecar

Training depends on a mature ecosystem (PyTorch, tokenizers, data loaders, CUDA). Reimplementing it would delay the language and produce a worse result. The engine is therefore split:

```text
NYXO program
   |  stable NYXO API (Dataset, AI.create, train)
   v
Rust AI supervisor  <-- local IPC, versioned protocol -->  pinned Python sidecar
   |                                                         (PyTorch, tokenizers,
   |                                                          Arrow, LightGBM)
   v
checkpoints, metrics, model card, logs
```

The sidecar is an implementation detail. User code never imports PyTorch, and the NYXO runtime never embeds a Python interpreter for AI. The sidecar runs as a separate process so that GPU driver faults, library crashes, and memory pressure do not take down the editor or the NYXO program's runtime.

### 7.2 Environment provisioning

- The sidecar uses a pinned Python 3.12.x (not necessarily the language's CPython 3.13 compatibility target) and a lockfile with exact versions and hashes for every wheel.
- The environment lives in a per-user cache (`%LOCALAPPDATA%\NYXO\ai\envs\<lock-hash>` on Windows, `~/.cache/nyxo/ai/envs/<lock-hash>` elsewhere), not in the project and not in the system Python.
- First use requires network access unless an offline bundle is installed. The CLI explains the download size and asks for consent in interactive mode; CI can pre-provision with `nyxo ai env install --offline <bundle>`.
- No `sudo`, no global site-packages mutation, no arbitrary `pip install` into the managed environment. User-supplied packages are a separate, explicit custom-backend feature.
- Startup verifies hashes and a capability handshake. A mismatched or corrupt environment is rebuilt, not silently used.

### 7.3 Protocol

- Local only: Unix domain socket or Windows named pipe with user-only permissions. No TCP listener by default.
- Length-prefixed control messages (JSON) plus Arrow IPC streams for tabular batches and `safetensors` files for weights. No pickle on the wire.
- Versioned handshake: protocol version, sidecar version, backend capabilities, device list, memory. A mismatch is a clear error with an upgrade path.
- Requests carry a run id and cancellation token. The supervisor enforces heartbeats and timeouts; a hung sidecar is killed and reported.
- Errors are structured with a stable code, message, and optional traceback stored in the run log. Tracebacks never include dataset contents unless explicitly requested.

### 7.4 Security

Datasets are untrusted input. The sidecar:

- reads only the resolved dataset paths and the managed output directory;
- rejects archive extraction, pickle, and executable formats;
- limits JSON nesting, CSV field size, Parquet codecs, image dimensions, and total rows;
- uses hardened image decoders and does not fetch remote images;
- stores IPC sockets with user-only permissions and authenticates with a random per-run token;
- runs without inherited secrets; environment variables are allowlisted;
- treats model checkpoints as untrusted on load: safetensors plus validated JSON only.

Custom model code (Phase 8.5) is explicitly trusted user code and runs with a warning and the same sandbox capability model as the main process.

### 7.5 Alternatives considered

| Alternative | Why not first |
|---|---|
| Embed libtorch in Rust | Large binary, C++ ABI, slower access to the Python training ecosystem, harder GPU packaging |
| ONNX Runtime only | Excellent inference, weaker training/checkpointing ecosystem |
| Pure Rust ML | Immature for transformers and GPU training; would delay the product and likely underperform |
| Remote training service | Conflicts with local-first, offline, and privacy expectations; not in scope |

ADR-0006 records the decision and its revisit criteria: if sidecar startup or IPC overhead dominates small tabular runs, a native fast path for tabular models can be added behind the same API.

## 8. Safety, consent, and honesty

1. **No destructive defaults.** Training writes to a new run directory. Overwriting requires `overwrite=True` or an interactive confirmation. Datasets are never modified or deleted.
2. **No silent downloads.** Pretrained weights, tokenizers, and sidecar packages require consent unless pre-provisioned. The exact URL, size, license, and hash are shown before download.
3. **No silent quality claims.** Reports include the baseline, split definitions, sample sizes, and confidence intervals where applicable. A model that fails to beat the baseline is reported as such.
4. **No silent data mutation.** Cleaning, filtering, deduplication, and augmentation are explicit transformations with recorded parameters and a new dataset hash.
5. **Resource honesty.** Time/memory estimates are labeled estimates. Long runs warn before starting and honor budgets.
6. **Privacy.** Dataset paths and contents are local by default; telemetry is off. Logs record paths for reproducibility and can be redacted with `--redact-paths`. PII detection is a future advisory feature, not a guarantee.
7. **Licensing.** The user supplies dataset and base-model licenses; the model card records them or marks them unknown. The engine does not infer a license from a URL.
8. **Generated content.** Language-model samples are labeled as generated and may be wrong or offensive. Phase 8 does not include a content-safety classifier; the documentation says so.

## 9. CLI integration

| Command | Behavior |
|---|---|
| `nyxo run main.nyx` | Runs normally; `train` works with display/terminal progress |
| `nyxo train main.nyx` | Same program with AI logging defaults, resume prompt, and a final report summary; it does not magically find a `train` statement |
| `nyxo ai doctor` | Checks Python sidecar, packages, GPU/driver, disk, and memory; prints actionable fixes |
| `nyxo ai env install [--offline BUNDLE]` | Provisions or verifies the pinned environment |
| `nyxo ai datasets` | Lists registered dataset manifests for the project |
| `nyxo ai runs` | Lists runs, status, checkpoints, and report paths |
| `nyxo ai resume RUN_ID` | Resumes an interrupted run if the plan hash still matches |

`nyxo train` must not auto-download a sidecar or accept licenses non-interactively. In CI, consent and provisioning are explicit flags.

## 10. Error codes

| Code | Condition |
|---|---|
| `NYX7101` | Dataset missing or unreadable |
| `NYX7102` | Ambiguous implicit dataset |
| `NYX7103` | Unsupported/invalid dataset format or schema |
| `NYX7104` | Dataset quality gate failed |
| `NYX7105` | Task inference failed or ambiguous |
| `NYX7106` | Model type not supported in this phase |
| `NYX7107` | Hardware/resource estimate cannot fit the budget |
| `NYX7108` | Training OOM after recovery attempts |
| `NYX7109` | Sidecar unavailable, provisioning failed, or protocol mismatch |
| `NYX7110` | Checkpoint incompatible, corrupt, or plan hash mismatch |
| `NYX7111` | Run cancelled or interrupted |
| `NYX7112` | Time/token budget exceeded |
| `NYX7113` | Model save/load/export failure |
| `NYX7114` | Unsafe artifact (pickle, archive traversal, unknown format) |
| `NYX7115` | License/pretrained-weights consent required |

## 11. Phase 8 acceptance criteria

1. **Tabular end-to-end:** a generated fixture dataset trains a classifier through `locate` → `AI.create` → `train model`; the report includes baseline, metrics, split hashes, environment, and model card.
2. **Language model end-to-end:** a small text corpus trains a from-scratch decoder; validation loss decreases from the initial step; a seeded sample is generated; the run is resumable from a checkpoint.
3. **Implicit dataset rules:** zero datasets, one dataset, and multiple datasets behave exactly as §3.3; tests cover each.
4. **Task inference:** ambiguous numeric targets and missing text columns fail with actionable errors, not guesses.
5. **OOM guard:** a simulated allocation failure triggers checkpoint + batch reduction + report deviation; final failure is catchable.
6. **Reproducibility:** same seed/hardware/environment yields identical metrics in the deterministic test configuration, or the report states precisely why not. Cross-hardware bitwise equality is not claimed.
7. **Artifact safety:** no pickle anywhere in the bundle; corrupted hashes and malicious archive entries are rejected.
8. **Offline:** after provisioning, training runs with networking disabled.
9. **Sidecar isolation:** killing the sidecar mid-run leaves the NYXO process alive with a structured error and the last checkpoint intact.
10. **Cross-platform:** Windows and Linux tested; macOS tested if CI hardware is available, otherwise explicitly untested.
11. **No silent network:** a test asserts that no download occurs without consent.
12. **Honesty:** the report's claims are generated from measured values; no hard-coded "success" language.

## 12. Non-goals for Phase 8

- State-of-the-art results or beating expert-tuned baselines as a promise.
- Distributed, multi-node, cloud, or cluster training.
- AutoML over arbitrary search spaces.
- Image generation, speech, and video.
- A model-serving platform or hosted API.
- AGI, autonomous agents, or claims that the engine "understands" data.
- Training on remote URLs, databases as live datasets, or streaming sources. Datasets are local snapshots in Phase 8.

## 13. Open decisions

| Decision | Current proposal | Needed by |
|---|---|---|
| Bundle a small pretrained image checkpoint? | No silent bundle; offer a consent-gated download. Revisit size/licensing | Phase 8 |
| Tabular library | LightGBM primary, linear/MLP fallback; verify licenses and wheels | Phase 8 |
| Sidecar Python version | 3.12.x pinned; 3.13 when PyTorch wheels are stable | Phase 8 |
| Model archive format | Directory first; `.nyxmodel` zip later with hardening | Phase 8.5 |
| Async training API | `await AI.train_async(model)` after the synchronous path is stable | Phase 8.5 |
| PII scanning | Advisory only, opt-in; never a guarantee | Phase 9 |
| Telemetry | Off by default; no dataset contents ever | Phase 10 |

