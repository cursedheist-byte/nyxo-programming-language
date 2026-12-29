# Mission 4 examples — the NYXO AI-first workflow

Six executable NYXO programs (A–F) plus a runner and recorded results that exercise the Mission 4 AI stack end to end: dataset loading, model construction, compilation, native training with real gradients and parameter updates, checkpoint save/reload, LoRA fine-tuning, generation and inference.

Every example is a plain `.nyx` program using only the real public `nyxo.ai` API; there are no hidden test-only entry points. They are deterministic and write scratch data/checkpoints under `.tmp/mission4/` relative to the repository root.

## Four-line workflow

```python
import nyxo.ai as ai

model = ai.Sequential([ai.Dense(2, 16), ai.GELU(), ai.Dense(16, 3)])
model.compile(optimizer=ai.AdamW(lr=0.03), loss=ai.CrossEntropy(), metrics=["accuracy"])
data = ai.Dataset.from_csv(".tmp/mission4/a_classification.csv", target="label", normalize=True)
history = model.fit(data, epochs=80, batch_size=8, verbose=False, seed=7)
```

Example A (`a_classification.nyx`) creates its synthetic CSV first, then runs this workflow, evaluates on a held-out split, saves the model with `model.save(path)`, reloads it with `ai.load_model(path)` and compares losses and predictions.

## Examples

| Example | File | What it demonstrates | Recorded result (release binary) |
|---|---|---|---|
| A | `a_classification.nyx` | Tabular classification from CSV: `Dataset.from_csv`, `Sequential` + `Dense`/`GELU`, `compile` with `AdamW` + `CrossEntropy(label_smoothing=0.02)`, `fit`, `evaluate`, `predict_classes`, `predict_proba`, save/reload | 48 rows / 3 classes, 371 params; train loss 0.9285 → 0.0803; val acc 1.0; reload loss/preds equal; `A_OK True` |
| B | `b_regression.nyx` | Regression from CSV and from arrays: `MSE`, `Huber`, `MAE`; metrics `mae`/`mse`; checkpoint round-trip | MSE loss 3.9089 → 0.00069 (val 0.00153); Huber 1.1941 → 0.00083; MAE 1.6513 → 0.0419; reload predictions max diff 0.0; `B_OK True` |
| C | `c_image_classification.nyx` | PNG folders via `ai.vision.Image` (`open`, `resize`, `save`, `to_tensor`), `Dataset.from_images`, `Conv2D`/`ReLU`/`MaxPool2D`/`Flatten`/`Dense`, single-image tensor inference | 16 images of 8×8×1, 402 params; loss 0.6133 → 0.0; val acc 1.0; reload equal; `C_OK True` |
| D | `d_transformer_lm.nyx` | Character-level causal LM: `Dataset.from_text(seq_len=10, stride=3)`, `Embedding` + `TransformerBlock` (GQA + SwiGLU) + `Dense`, token-level `CrossEntropy`, greedy generation, checkpoint round-trip | 2,216 params; loss 1.5173 → 0.0; accuracy 0.51 → 1.0; greedy continuation `ghabcdefghabcdef`; reload logits/eval/generation equal; `D_OK True` |
| E | `e_finetune_lora.nyx` | LoRA fine-tuning: frozen base model saved/reloaded, `attach_lora(rank=4, alpha=8.0)` on the output `Dense`, recompile, fit on flipped labels; unmerged-save guard; `merge_lora()` then save/reload | base new-task acc 0.0 → adapted 1.0 (adapter loss 7.8782 → 0.0002, 72 adapter params); frozen hidden layer unchanged; unmerged save raises `NotImplementedError` mentioning `merge_lora`; merged reload predictions equal; `E_OK True` |
| F | `f_inference.nyx` | Inference only: `ai.load_model` of a saved checkpoint, batch/row inference, probability row sums, batch-vs-single consistency, missing-checkpoint `OSError`, and the CLI `infer(...)` entry point | 62 params; batch vs single max diff 0.0; CLI `nyxo ai infer` returns `1` for `0.8,0.9` and `0` for `-0.9,-0.8`; `F_OK True` |

Each script prints a final `X_OK True` line computed from its actual results (loss decrease, accuracy, reload equality, etc.), not a hard-coded constant.

## Running

The examples need a freshly built `nyxo` CLI (the historical frozen `release/nyxo.exe` predates the Mission 4/AI work and is not used). From the repository root:

```powershell
$env:CARGO_TARGET_DIR = 'E:\nyxo-target'
cargo build --release --offline -p nyxo_cli

# Run one example directly:
& E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe run examples\ai\mission4\a_classification.nyx

# Run all six examples + CLI infer checks and refresh the recorded results:
$env:PYTHONUTF8 = '1'
python examples\ai\mission4\run_examples.py --bin E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe
```

`run_examples.py` clears and recreates the scratch directory before the run, executes each example from the repository root, records exit code, wall time, stdout and the `X_OK` check, then runs the real CLI entry point:

```powershell
& E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe ai infer examples\ai\mission4\f_inference.nyx --input "0.8,0.9" --checkpoint .tmp/mission4/f_model.nyxk --quiet
```

Output files refreshed by the runner:

- `results/examples_m4_results.json` — full commands, timings, exit codes and captured stdout/stderr.
- `results/EXAMPLES_M4_RESULTS.md` — human-readable summary and recorded stdout.

## Recorded run

The latest recorded run (`results/EXAMPLES_M4_RESULTS.md`) used the release binary `E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe` (19,524,519 bytes) at git commit `eea2d3f` on 2026-12-29T11:22:53Z, Windows 10 x86_64:

| Item | Result |
|---|---|
| Example A | exit 0, 0.088 s, `ok=True` |
| Example B | exit 0, 0.371 s, `ok=True` |
| Example C | exit 0, 0.070 s, `ok=True` |
| Example D | exit 0, 0.616 s, `ok=True` |
| Example E | exit 0, 0.109 s, `ok=True` |
| Example F | exit 0, 0.034 s, `ok=True` |
| CLI `nyxo ai infer` | `0.8,0.9` → `1` (ok, 0.013 s), `-0.9,-0.8` → `0` (ok, 0.013 s) |
| Overall | **PASS** |

The same work is also covered by automated tests outside the runner:

```powershell
cargo test --offline -p nyx_runtime --test mission4_examples
cargo test --offline -p nyxo_cli --test ai_cli
cargo test --offline -p nyx_runtime --test nyxo_api
```

## `nyxo.ai` API surface used by these examples

| Area | Names used |
|---|---|
| Data | `ai.Dataset.from_csv`, `from_arrays`, `from_images`, `from_text`; `data.split`, `data.take`; attributes `n`, `task`, `x_shape`, `y_shape`, `classes`, `vocab`, `x`, `y` |
| Models / layers | `ai.Sequential`, `ai.Dense`, `ai.GELU`, `ai.Tanh`, `ai.ReLU`, `ai.Conv2D`, `ai.MaxPool2D`, `ai.Flatten`, `ai.Embedding`, `ai.TransformerBlock` |
| Losses / optimizers / metrics | `ai.CrossEntropy`, `ai.MSE`, `ai.Huber`, `ai.MAE`; `ai.Adam`, `ai.AdamW`; metrics `"accuracy"`, `"mae"`, `"mse"` |
| Training / evaluation | `model.compile`, `model.fit` (returns a history dict with `loss` and metric lists), `model.evaluate`, `model.predict`, `model.predict_classes`, `model.predict_proba`, `model.count_params` |
| Persistence / LoRA | `model.save`, `ai.load_model` (returns a compiled model; explicit `OSError` for missing files); `layer.set_requires_grad(False)`, `layer.attach_lora(rank, alpha=..., seed=...)`, `layer.merge_lora()`, `layer.state_dict()` |
| Vision | `ai.vision.Image(width, height, channels)`, `set_pixel`, `save`, `Image.open`, `resize(..., mode="bilinear")`, `to_tensor` |
| Tensors | `ai.tensor.Tensor(rows, dtype=...)` |
| CLI | `nyxo ai init`, `check`, `devices`, `doctor`, `benchmark`, `train`, `infer` |

Whole-workflow example timings above are supplementary correctness/UX checks only; they are not part of matched benchmark verdicts (see `benchmarks/ai/AI_BENCHMARK_PROTOCOL_4.md`).

## Limits and honest notes

- All examples use small synthetic, deterministic datasets (3-cluster tabular data, a sinusoidal regression grid, 12×12 block images, a periodic `abcdefgh` corpus, flipped-label fine-tuning) to verify mechanics, numerical behavior and API semantics. They are **not** evidence of open-domain language quality or production-scale accuracy.
- The language model in Example D is a tiny 2,216-parameter transformer trained on a periodic 8-character alphabet; it verifies token-level cross-entropy, `TransformerBlock`, windowing and greedy decoding, nothing more.
- Training and inference run on CPU in this build (`nyxo.ai` training device: `cpu`); CUDA kernels are not compiled in.
- LoRA is the in-repo `Linear` adapter implementation (no PEFT/PyTorch dependency or comparison). Saving a model with unmerged adapters is intentionally rejected with an explicit `NotImplementedError` directing the user to `merge_lora()`.
- `nyxo ai benchmark --quick` is a small built-in sanity benchmark; the official frozen Protocol 4.0 measurements live under `benchmarks/ai/` and are reported in `benchmarks/ai/MISSION_4_SCORECARD.md` and `docs/ai/NYXO_MISSION_4_FINAL_REPORT.md`.
