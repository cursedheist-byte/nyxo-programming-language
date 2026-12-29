# Mission 4 example run results

- Generated (UTC): 2026-12-29T11:04:49Z
- Git commit: `25ac62b62ba35de5e3253a833afa7710efc8c8de`
- Binary: `E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe` (19524519 bytes)
- Host: Windows-10-10.0.19045-SP0 / AMD64

| Example | Script | Exit | Seconds | OK |
|---|---|---:|---:|---|
| A | `examples/ai/mission4/a_classification.nyx` | 0 | 0.092 | True |
| B | `examples/ai/mission4/b_regression.nyx` | 0 | 0.357 | True |
| C | `examples/ai/mission4/c_image_classification.nyx` | 0 | 0.073 | True |
| D | `examples/ai/mission4/d_transformer_lm.nyx` | 0 | 0.619 | True |
| E | `examples/ai/mission4/e_finetune_lora.nyx` | 0 | 0.109 | True |
| F | `examples/ai/mission4/f_inference.nyx` | 0 | 0.035 | True |

| CLI infer input | Expected | Result | Exit | Seconds | OK |
|---|---|---|---:|---:|---|
| `0.8,0.9` | 1 | 1 | 0 | 0.013 | True |
| `-0.9,-0.8` | 0 | 0 | 0 | 0.012 | True |

Overall: **PASS**

## Recorded stdout

### Example A: Tabular classification (CSV, four-line workflow, checkpoint)

```text
data: Dataset(n=48, task=classification, x_shape=[48, 2], features=2, target=label)
classes: ['bird', 'cat', 'dog'] split: 36 12 params: 371
train loss: 0.9285 -> 0.0803
train acc: 0.7222 -> 1.0
val loss: 0.0804 val acc: 1.0
val labels: [1, 1, 2, 2, 0, 0, 0, 1, 2, 2, 2, 2]
pred labels: [1, 1, 2, 2, 0, 0, 0, 1, 2, 2, 2, 2]
perfect val: True
proba sum: (12, 3) 1.0
reload compiled/device/params: True cpu 371
reload loss equal: True
reload preds equal: True
A_OK True
```

### Example B: Regression (CSV/arrays, MSE/Huber/MAE, checkpoint)

```text
data: Dataset(n=84, task=regression, x_shape=[84, 2], features=2, target=y)
task/shapes: regression (84, 2) (84, 1) split: 67 17
mse loss: 3.9089 -> 0.00069
mse val: loss 0.00153 mae 0.03318 mse 0.00153
reload preds max diff: 0.0
reload eval equal: True
first 3 preds: [[1.3486], [2.3909], [-2.1408]]
huber loss: 1.1941 -> 0.00083 val: 0.00092
mae loss: 1.6513 -> 0.0419 val: 0.04879
arrays: regression (21, 1) (21, 1) 4.1702 -> 0.00129
B_OK True
```

### Example C: Image classification (PNG folders, vision, Conv2D)

```text
probe image: Image(8x8, channels=1) tensor: (1, 8, 8) dtype: float32
data: Dataset(n=16, task=classification, x_shape=[16, 1, 8, 8], features=0)
classes/shapes: ['bottom_right', 'top_left'] (16, 1, 8, 8) (16,)
params: 402 split: 12 4
loss: 0.6133 -> 0.0
train acc: 1.0 val acc: 1.0 val loss: 0.0
val labels: [1, 0, 1, 1] pred: [1, 0, 1, 1]
reload preds equal: True
reload eval equal: True
single image logits: [-7.934, 8.3039] pred class: [1]
C_OK True
```

### Example D: Tiny transformer LM (from_text, TransformerBlock, generation)

```text
data: Dataset(n=56, task=classification, x_shape=[56, 10], features=0) vocab: ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
shapes: (56, 10) (56, 10) windows: 56
using windows: 40
params: 2216
loss: 1.5173 -> 0.0
accuracy: 0.51 -> 1.0
eval keys: ['accuracy', 'loss'] eval acc: 1.0
greedy continuation: ghabcdefghabcdef
expected continuation: ghabcdefghabcdef
reload params: 2216
reload eval equal: True
reload logits equal: True
reload generation equal: True
D_OK True
```

### Example E: LoRA fine-tuning (frozen base, adapter, merge/save/load)

```text
base source acc: 1.0 params: 354
reloaded base new-task acc/loss: 0.0 10.4315
params with adapter: 482 adapter params: 72
adapter train loss: 7.8782 -> 0.0002
adapted new-task acc/loss: 1.0 0.0002
new-task preds: [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
frozen hidden layer unchanged: True
unmerged save: NotImplementedError True
params after merge: 354
merged reload params: 354
merged reload preds equal: True
merged reload acc: 1.0
source acc after adaptation: 0.0
E_OK True
```

### Example F: Inference (load_model, predict/proba/batch, CLI entry point)

```text
loaded: True cpu 62
shapes: (8, 2) (8, 2) (8,)
pred: [0, 0, 1, 1, 0, 1, 0, 1]
proba row sums ok: True
argmax(proba) == predict_classes: True
batch vs single max diff: 0.0
missing checkpoint: OSError True
infer(-1,-1): 0
infer(1,1): 1
F_OK True
```

