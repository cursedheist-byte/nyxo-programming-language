//! Integration tests for the high-level `nyxo.ai` four-line workflow.
//!
//! Every test runs real NYXO source through the full interpreter: datasets,
//! autograd, compiled models, optimizers, metrics, checkpoints and errors.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use nyx_frontend::source::SourceFile;
use nyx_frontend::Dialect;

static COUNTER: AtomicUsize = AtomicUsize::new(0);
/// `run_in` switches the process-wide working directory, so tests that touch
/// the filesystem serialize on this lock even though cargo runs tests in threads.
static CWD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Outcome {
    ok: bool,
    output: String,
    error: String,
}

fn scratch_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("nyxo_api_{}_{}_{}", std::process::id(), tag, n));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn run_in(dir: &Path, source: &str) -> Outcome {
    let dir = dir.to_path_buf();
    let source = source.to_string();
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(move || {
            let _cwd_guard = CWD_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            let prev = std::env::current_dir().expect("cwd");
            std::env::set_current_dir(&dir).expect("chdir");
            let file = SourceFile::new("test.nyx", source, Dialect::Nyxo);
            let exec = nyx_runtime::execute(&file);
            std::env::set_current_dir(prev).ok();
            Outcome {
                ok: exec.succeeded(),
                output: exec.output().replace("\r\n", "\n"),
                error: match &exec.error {
                    Some(e) => format!("{}: {}", e.class, e.message),
                    None => String::new(),
                },
            }
        })
        .expect("thread")
        .join()
        .expect("join")
}

fn run_ok(tag: &str, source: &str) -> String {
    let dir = scratch_dir(tag);
    let out = run_in(&dir, source);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        out.ok,
        "program failed: {}\n--- output ---\n{}",
        out.error, out.output
    );
    out.output
}

fn run_err(tag: &str, source: &str) -> String {
    let dir = scratch_dir(tag);
    let out = run_in(&dir, source);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!out.ok, "program unexpectedly succeeded:\n{}", out.output);
    out.error
}

fn f(line: &str) -> f64 {
    line.trim().parse::<f64>().expect("float line")
}

#[test]
fn four_line_classification_workflow() {
    let out = run_ok(
        "fourline",
        r#"
import nyxo.ai as ai

model = ai.Sequential([ai.Dense(2, 8), ai.GELU(), ai.Dense(8, 2)])
model.compile(optimizer=ai.AdamW(lr=0.05), loss=ai.CrossEntropy())
data = ai.Dataset.from_arrays(
    [[0.0, 0.0], [0.2, 0.1], [0.1, 0.3], [0.3, 0.0],
     [1.0, 1.0], [1.1, 0.9], [0.9, 1.2], [1.2, 1.0]],
    [0, 0, 0, 0, 1, 1, 1, 1],
)
h = model.fit(data, epochs=40, batch_size=4, verbose=False)
print(h["loss"][0])
print(h["loss"][-1])
print(h["accuracy"][-1])
print(model.evaluate(data)["accuracy"])
pred = model.predict_classes(data)
print(pred.tolist())
print(model.compiled, model.device)
"#,
    );
    let lines: Vec<&str> = out.trim().lines().collect();
    assert!(
        f(lines[0]) > 0.3,
        "initial loss should be high: {}",
        lines[0]
    );
    assert!(f(lines[1]) < 0.05, "final loss should be low: {}", lines[1]);
    assert!(
        f(lines[2]) >= 0.99,
        "training accuracy should reach 1.0: {}",
        lines[2]
    );
    assert!(f(lines[3]) >= 0.99, "evaluation accuracy: {}", lines[3]);
    assert_eq!(lines[4], "[0, 0, 0, 0, 1, 1, 1, 1]");
    assert_eq!(lines[5], "True cpu");
}

fn run_ok_in(dir: &Path, source: &str) -> String {
    let out = run_in(dir, source);
    assert!(
        out.ok,
        "program failed: {}\n--- output ---\n{}",
        out.error, out.output
    );
    out.output
}

#[test]
fn regression_huber_and_mae_losses() {
    let out = run_ok(
        "regression",
        r#"
import nyxo.ai as ai

x = []
y = []
for i in range(24):
    xi = -2.0 + i * 4.0 / 23.0
    x.append([xi])
    y.append(2.0 * xi + 1.0)
data = ai.Dataset.from_arrays(x, y)
print(data.task, data.x_shape, data.y_shape)

model = ai.Sequential([ai.Dense(1, 16), ai.Tanh(), ai.Dense(16, 1)])
model.compile(optimizer=ai.Adam(lr=0.05), loss=ai.Huber())
h = model.fit(data, epochs=200, batch_size=8, verbose=False)
print(h["loss"][0] > h["loss"][-1])
print(h["loss"][-1] < 0.02)
print(h["mae"][-1] < 0.15)
print("val_loss" in h)

m2 = ai.Sequential([ai.Dense(1, 8), ai.ReLU(), ai.Dense(8, 1)])
m2.compile(optimizer=ai.Adam(lr=0.05), loss="mse", metrics=["mae", "mse"])
h2 = m2.fit(data, epochs=120, batch_size=8, verbose=False)
print(h2["loss"][-1] < 0.1, h2["mae"][-1] < 0.25, h2["mse"][-1] < 0.1)
print(sorted(h2.keys()))

# String optimizer names use documented defaults (lr=0.001) and still train.
m3 = ai.Sequential([ai.Dense(1, 4), ai.Tanh(), ai.Dense(4, 1)])
m3.compile(optimizer="sgd", loss="mae")
h3 = m3.fit(data, epochs=2, batch_size=8, verbose=False)
print(len(h3["loss"]), h3["loss"][0] == h3["loss"][0])
"#,
    );
    let lines: Vec<&str> = out.trim().lines().collect();
    assert_eq!(lines[0], "regression (24, 1) (24, 1)");
    assert_eq!(lines[1], "True");
    assert_eq!(lines[2], "True");
    assert_eq!(lines[3], "True");
    assert_eq!(lines[4], "False");
    assert_eq!(lines[5], "True True True");
    assert_eq!(
        lines[6],
        "['best_epoch', 'epochs', 'loss', 'lr', 'mae', 'mse', 'stopped_epoch']"
    );
    assert_eq!(lines[7], "2 True");
}

#[test]
fn binary_classification_bce_with_logits() {
    let out = run_ok(
        "binary",
        r#"
import nyxo.ai as ai

x = [[i * 0.25 - 2.5, i * 0.1 - 1.0] for i in range(21)]
y = [1 if (i * 0.25 - 2.5) + 2.0 * (i * 0.1 - 1.0) > 0.0 else 0 for i in range(21)]
data = ai.Dataset.from_arrays(x, y)
model = ai.Sequential([ai.Dense(2, 12), ai.Tanh(), ai.Dense(12, 1)])
model.compile(optimizer=ai.AdamW(lr=0.03), loss=ai.BCEWithLogits())
h = model.fit(data, epochs=120, batch_size=7, verbose=False)
print(h["loss"][-1] < 0.1)
print(h["accuracy"][-1] >= 0.95)
proba = model.predict_proba(data)
p = proba[0, 0].item()
print(proba.shape, p >= 0.0 and p <= 1.0)
print(model.evaluate(data)["accuracy"] >= 0.95)
"#,
    );
    let lines: Vec<&str> = out.trim().lines().collect();
    assert_eq!(lines[0], "True");
    assert_eq!(lines[1], "True");
    assert_eq!(lines[2], "(21, 1) True");
    assert_eq!(lines[3], "True");
}

#[test]
fn csv_json_and_dataset_methods() {
    let dir = scratch_dir("csv");
    std::fs::write(
        dir.join("toy.csv"),
        "x1,x2,label\n\
         0.0,0.0,cat\n0.2,0.1,cat\n0.1,0.3,cat\n0.3,0.0,cat\n\
         1.0,1.0,dog\n1.1,0.9,dog\n0.9,1.2,dog\n1.2,1.0,dog\n\
         0.4,0.6,bird\n0.5,0.4,bird\n0.6,0.6,bird\n0.45,0.55,bird\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("toy.json"),
        "[{\"a\": 1.0, \"b\": 2.0, \"y\": 3.0}, {\"a\": 2.0, \"b\": 1.0, \"y\": 5.0}, \
         {\"a\": 3.0, \"b\": 0.5, \"y\": 6.0}, {\"a\": 0.5, \"b\": 3.0, \"y\": 2.0}]",
    )
    .unwrap();
    std::fs::write(
        dir.join("toy.jsonl"),
        "{\"a\": 1.0, \"y\": 0}\n{\"a\": 2.0, \"y\": 1}\n{\"a\": 3.0, \"y\": 1}\n{\"a\": 0.0, \"y\": 0}\n",
    )
    .unwrap();
    let out = run_ok_in(
        &dir,
        r#"
import nyxo.ai as ai

data = ai.Dataset.from_csv("toy.csv", target="label")
print(str(data))
print(len(data), data.n, data.task, data.features, data.target)
print(data.classes)
print(data.x_shape, data.y_shape)

train, val = data.split(0.25, seed=1)
print(len(train), len(val), train.x_shape, val.x_shape)
print(train.normalized, val.normalized)
nt = train.normalize()
col = [r[0] for r in nt.x.tolist()]
print(nt.normalized, len(nt.mean), abs(sum(col) / len(col)) < 1e-5)
tr_x = nt.x
print(tr_x.shape, tr_x.dtype)

batches = nt.batch(2, shuffle=True, seed=3)
print(len(batches), batches[0][0].shape, batches[-1][0].shape)
print(len(data.shuffle(seed=7).x), data.head(2).x_shape, data.tail(3).x_shape)
print(data.take([0, 4, 8]).y.tolist())
d = data.to_dict()
print(d["n"], d["task"], d["target"])

j = ai.Dataset.from_json("toy.json", target="y")
print(j.task, j.features, j.x_shape, j.y_shape)
jl = ai.Dataset.from_jsonl("toy.jsonl", target="y")
print(jl.task, jl.x_shape, jl.classes)
norm = ai.Dataset.from_csv("toy.csv", target="label", normalize=True)
print(norm.normalized, norm.mean[0] > 0.0 and norm.std[0] > 0.0)

m = ai.Sequential([ai.Dense(2, 8), ai.GELU(), ai.Dense(8, 3)])
m.compile(optimizer=ai.AdamW(lr=0.05), loss=ai.CrossEntropy())
h = m.fit(nt, epochs=30, validation_split=0.25, batch_size=2, verbose=False, seed=5)
print(h["loss"][-1] < h["loss"][0], len(h["val_loss"]))
ev = m.evaluate(val)
print(sorted(ev.keys()), ev["accuracy"] >= 0.0)
"#,
    );
    let _ = std::fs::remove_dir_all(&dir);
    let lines: Vec<&str> = out.trim().lines().collect();
    assert_eq!(
        lines[0],
        "Dataset(n=12, task=classification, x_shape=[12, 2], features=2, target=label)"
    );
    assert_eq!(lines[1], "12 12 classification ['x1', 'x2'] label");
    assert_eq!(lines[2], "['bird', 'cat', 'dog']");
    assert_eq!(lines[3], "(12, 2) (12,)");
    assert_eq!(lines[4], "9 3 (9, 2) (3, 2)");
    assert_eq!(lines[5], "False False");
    assert_eq!(lines[6], "True 2 True");
    assert_eq!(lines[7], "(9, 2) float32");
    assert_eq!(lines[8], "5 (2, 2) (1, 2)");
    assert_eq!(lines[9], "12 (2, 2) (3, 2)");
    assert_eq!(lines[10], "[1, 2, 0]");
    assert_eq!(lines[11], "12 classification label");
    assert_eq!(lines[12], "regression ['a', 'b'] (4, 2) (4, 1)");
    assert_eq!(lines[13], "classification (4, 1) None");
    assert_eq!(lines[14], "True True");
    assert_eq!(lines[15], "True 30");
    assert_eq!(lines[16], "['accuracy', 'loss'] True");
}

#[test]
fn checkpoint_save_load_and_resume() {
    let dir = scratch_dir("ckpt");
    std::fs::write(
        dir.join("toy.csv"),
        "x1,x2,label\n\
         0.0,0.0,cat\n0.2,0.1,cat\n0.1,0.3,cat\n0.3,0.0,cat\n\
         1.0,1.0,dog\n1.1,0.9,dog\n0.9,1.2,dog\n1.2,1.0,dog\n\
         0.4,0.6,bird\n0.5,0.4,bird\n0.6,0.6,bird\n0.45,0.55,bird\n",
    )
    .unwrap();
    let out = run_ok_in(
        &dir,
        r#"
import nyxo.ai as ai

data = ai.Dataset.from_csv("toy.csv", target="label")
model = ai.Sequential([
    ai.Dense(2, 8, seed=1), ai.ReLU(),
    ai.Dense(8, 3, seed=2),
])
model.compile(optimizer=ai.AdamW(lr=0.05), loss=ai.CrossEntropy())
h = model.fit(data, epochs=30, batch_size=3, verbose=False, seed=11)
acc = model.evaluate(data)["accuracy"]
p1 = model.predict(data).tolist()

model.save("saved.nyxk")
loaded = ai.load_model("saved.nyxk")
p2 = loaded.predict(data).tolist()
print(loaded.compiled, loaded.device, loaded.count_params())
print(loaded.evaluate(data)["accuracy"] == acc)
print(p1 == p2)
print(loaded.layers[0].in_features, loaded.layers[0].out_features)

ai.save_model(loaded, "saved2.nyxk")
loaded2 = ai.load_model("saved2.nyxk")
print(loaded2.predict_classes(data).tolist() == model.predict_classes(data).tolist())
print(loaded2.evaluate(data)["loss"] == model.evaluate(data)["loss"])

# Resume from a checkpoint with fresh, uncompiled weights.
model2 = ai.Sequential([
    ai.Dense(2, 8, seed=99), ai.ReLU(),
    ai.Dense(8, 3, seed=100),
])
h2 = model2.fit(data, epochs=4, batch_size=3, verbose=False, seed=12, resume="saved.nyxk")
print(len(h2["loss"]), h2["loss"][0] < h["loss"][-1] + 0.05)

# Per-epoch checkpointing writes every epoch.
m3 = ai.Sequential([ai.Dense(2, 4, seed=4), ai.GELU(), ai.Dense(4, 3, seed=5)])
m3.compile(optimizer=ai.SGD(lr=0.05), loss=ai.CrossEntropy())
h3 = m3.fit(data, epochs=3, batch_size=4, verbose=False, checkpoint="epoch.nyxk")
m4 = ai.load_model("epoch.nyxk")
print(m4.evaluate(data)["loss"] == m3.evaluate(data)["loss"])
print(h3["epochs"])

# Tampered checkpoint is rejected by the integrity check.
raw = open("saved.nyxk", "rb").read()
bad = bytearray(raw)
bad[120] = (bad[120] + 1) % 256
open("corrupt.nyxk", "wb").write(bytes(bad))
try:
    ai.load_model("corrupt.nyxk")
    print("corrupt: NOT DETECTED")
except Exception as e:
    print("corrupt:", "integrity" in str(e) or "checkpoint" in str(e))

try:
    ai.load_model("missing.nyxk")
    print("missing: NOT DETECTED")
except Exception as e:
    print("missing:", "not found" in str(e) or "cannot read" in str(e))
"#,
    );
    let _ = std::fs::remove_dir_all(&dir);
    let lines: Vec<&str> = out.trim().lines().collect();
    assert_eq!(lines[0], "True cpu 51");
    assert_eq!(lines[1], "True");
    assert_eq!(lines[2], "True");
    assert_eq!(lines[3], "2 8");
    assert_eq!(lines[4], "True");
    assert_eq!(lines[5], "True");
    assert_eq!(lines[6], "4 True");
    assert_eq!(lines[7], "True");
    assert_eq!(lines[8], "3");
    assert_eq!(lines[9], "corrupt: True");
    assert_eq!(lines[10], "missing: True");
}

#[test]
fn early_stopping_and_schedules() {
    let out = run_ok(
        "early",
        r#"
import nyxo.ai as ai

x = [[i * 0.25 - 2.5, i * 0.1 - 1.0] for i in range(21)]
y = [1 if (i * 0.25 - 2.5) + 2.0 * (i * 0.1 - 1.0) > 0.0 else 0 for i in range(21)]
data = ai.Dataset.from_arrays(x, y)

m = ai.Sequential([ai.Dense(2, 8, seed=3), ai.ReLU(), ai.Dense(8, 1, seed=4)])
m.compile(optimizer=ai.SGD(lr=1e-12), loss=ai.BCEWithLogits())
h = m.fit(data, epochs=20, batch_size=4, verbose=False, validation_split=0.25,
          early_stopping=True, patience=2, seed=1)
print(h["epochs"], h["stopped_epoch"], h["best_epoch"])

m2 = ai.Sequential([ai.Dense(2, 8, seed=3), ai.ReLU(), ai.Dense(8, 1, seed=4)])
m2.compile(optimizer=ai.SGD(lr=0.05), loss=ai.BCEWithLogits())
h2 = m2.fit(data, epochs=5, batch_size=4, verbose=False,
            lr_schedule="cosine", seed=2)
print(len(h2["lr"]), h2["lr"][0] > h2["lr"][-1], h2["lr"][-1] >= 0.0)

m3 = ai.Sequential([ai.Dense(2, 8, seed=3), ai.ReLU(), ai.Dense(8, 1, seed=4)])
m3.compile(optimizer=ai.SGD(lr=0.1), loss=ai.BCEWithLogits(), lr_schedule="step")
h3 = m3.fit(data, epochs=4, batch_size=21, verbose=False, lr_step_size=2, lr_gamma=0.5)
print(h3["lr"])

# Gradient accumulation: two micro-batches of 4 == one batch of 8 for one step.
# 16 rows divide evenly into both batch layouts.
d16 = data.head(16)
def build():
    return ai.Sequential([ai.Dense(2, 8, seed=7), ai.Tanh(), ai.Dense(8, 1, seed=8)])
a = build()
a.compile(optimizer=ai.SGD(lr=0.1), loss=ai.BCEWithLogits())
ha = a.fit(d16, epochs=1, batch_size=8, shuffle=False, verbose=False)
b = build()
b.compile(optimizer=ai.SGD(lr=0.1), loss=ai.BCEWithLogits())
hb = b.fit(d16, epochs=1, batch_size=4, shuffle=False, verbose=False, grad_accum=2)
print(round(ha["loss"][0], 6), round(hb["loss"][0], 6))
pa = a.predict(d16).tolist()
pb = b.predict(d16).tolist()
diff = max(abs(pa[i][0] - pb[i][0]) for i in range(len(pa)))
print(diff < 1e-5)

c = build()
c.compile(optimizer=ai.SGD(lr=0.5), loss=ai.BCEWithLogits())
hc = c.fit(data, epochs=3, batch_size=4, shuffle=False, verbose=False, grad_clip=0.01)
print(hc["loss"][-1] <= hc["loss"][0] or hc["loss"][-1] < 5.0)

m4 = ai.Sequential([ai.Dense(2, 8, seed=3), ai.ReLU(), ai.Dense(8, 1, seed=4)])
m4.compile(optimizer=ai.SGD(lr=0.05), loss=ai.BCEWithLogits())
h4 = m4.fit(data, epochs=3, batch_size=4, verbose=False, lr_schedule="linear")
print(round(h4["lr"][0], 3), h4["lr"][0] > h4["lr"][-1])
"#,
    );
    let lines: Vec<&str> = out.trim().lines().collect();
    assert_eq!(lines[0], "3 3 1");
    assert_eq!(lines[1], "5 True True");
    assert_eq!(lines[2], "[0.1, 0.1, 0.05, 0.05]");
    let losses: Vec<&str> = lines[3].split(' ').collect();
    assert_eq!(losses.len(), 2, "expected two losses: {}", lines[3]);
    assert_eq!(losses[0], losses[1], "accumulated losses differ");
    assert_eq!(lines[4], "True");
    assert_eq!(lines[5], "True");
    // The recorded lr is the value used by the last optimizer step of the
    // epoch, so epoch 1 ends at step 5 of 18: 0.05 * (1 - 5/18) = 0.036.
    assert_eq!(lines[6], "0.036 True");
}

#[test]
fn summary_and_model_methods() {
    let out = run_ok(
        "summary",
        r#"
import nyxo.ai as ai

model = ai.Sequential([
    ai.Dense(4, 8, seed=1),
    ai.GELU(),
    ai.Dense(8, 3, seed=2),
])
print(model.count_params(), model.num_parameters(), len(model), model.compiled)
text = model.summary()
print("Total params: 67" in text, "Trainable params: 67" in text)
print("Linear" in text, "(None, 8)" in text, "(None, 3)" in text)
print(str(model))
model.to("cpu")
print(model.device)
print(ai.device.best(), ai.device.list(), ai.device.is_available("cpu"))
print(ai.device.is_available("cuda"), ai.device.is_available("opencl"))
all_devs = ai.device.all()
print(all_devs[0]["name"], all_devs[0]["usable_for_training"])
info = ai.device.info()
print("cpu" in info, "cuda_available" in info)
"#,
    );
    let lines: Vec<&str> = out.trim().lines().collect();
    assert_eq!(lines[0], "67 67 3 False");
    // model.summary() prints the table immediately and also returns it; the
    // remaining prints form the final eight output lines.
    assert!(out.contains("Model: Sequential"), "{}", out);
    assert!(out.contains("Total params: 67"), "{}", out);
    let tail: Vec<&str> = lines[lines.len() - 8..].to_vec();
    assert_eq!(tail[0], "True True");
    assert_eq!(tail[1], "True True True");
    assert_eq!(
        tail[2],
        "Sequential(Linear(in_features=4, out_features=8, bias=true), GELU(approximate_tanh=false), Linear(in_features=8, out_features=3, bias=true))"
    );
    assert_eq!(tail[3], "cpu");
    assert_eq!(tail[4], "cpu ['cpu'] True");
    assert_eq!(tail[5], "False False");
    assert_eq!(tail[6], "cpu True");
    assert_eq!(tail[7], "True True");
}

#[test]
fn conv2d_embedding_and_normalization_models() {
    let out = run_ok(
        "conv",
        r#"
import nyxo.ai as ai

# Tiny 1-channel 4x4 images: class 0 has a bright top-left corner,
# class 1 has a bright bottom-right corner.
def img(kind, v):
    g = []
    for r in range(4):
        row = []
        for c in range(4):
            if kind == 0:
                on = r < 2 and c < 2
            else:
                on = r >= 2 and c >= 2
            row.append(v if on else 0.0)
        g.append(row)
    return [g]

x = []
y = []
for v in [0.8, 1.0, 1.2]:
    x.append(img(0, v))
    x.append(img(1, v))
    y.append(0)
    y.append(1)
data = ai.Dataset.from_arrays(x, y)
print(data.x_shape, data.y_shape)
m = ai.Sequential([
    ai.Conv2D(1, 2, 3, padding=1),
    ai.ReLU(),
    ai.Flatten(),
    ai.Dense(32, 2),
])
m.compile(optimizer=ai.AdamW(lr=0.05), loss=ai.CrossEntropy())
h = m.fit(data, epochs=30, batch_size=3, verbose=False)
print(h["loss"][-1] < 0.05, h["accuracy"][-1] >= 0.99)
m.summary()
print(m.predict_classes(data).tolist())

# Token ids through an Embedding + LayerNorm + RNN stack.
ids = [[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]]
lab = [0, 1, 2, 3]
tdata = ai.Dataset.from_arrays(ids, lab)
tm = ai.Sequential([
    ai.Embedding(8, 6, seed=1),
    ai.LayerNorm(6),
    ai.RNN(6, 5, seed=2),
    ai.Flatten(),
    ai.Dense(20, 4, seed=3),
])
tm.compile(optimizer=ai.Adam(lr=0.05), loss=ai.CrossEntropy())
th = tm.fit(tdata, epochs=40, batch_size=2, verbose=False)
print(th["loss"][-1] < th["loss"][0], th["accuracy"][-1] >= 0.75)
"#,
    );
    let lines: Vec<&str> = out.trim().lines().collect();
    assert_eq!(lines[0], "(6, 1, 4, 4) (6,)");
    assert_eq!(lines[1], "True True");
    assert!(out.contains("Model: Sequential"), "{}", out);
    assert!(out.contains("Total params: 86"), "{}", out);
    let n = lines.len();
    assert_eq!(lines[n - 2], "[0, 1, 0, 1, 0, 1]");
    assert_eq!(lines[n - 1], "True True");
}

#[test]
fn errors_are_clear_and_never_silent() {
    let cases: Vec<(&str, &str)> = vec![
        (
            "not_compiled",
            "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 2)])\nd = ai.Dataset.from_arrays([[1.0, 2.0]], [0])\nmodel.fit(d, epochs=1)\n",
        ),
        (
            "missing_loss",
            "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 2)])\nmodel.compile(optimizer=ai.AdamW(lr=0.01))\n",
        ),
        (
            "missing_optimizer",
            "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 2)])\nmodel.compile(loss=ai.CrossEntropy())\n",
        ),
        (
            "unknown_kwarg",
            "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 2)])\nd = ai.Dataset.from_arrays([[1.0, 2.0]], [0])\nmodel.fit(d, epochs=1, bogus=1)\n",
        ),
        (
            "unknown_metric",
            "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 2)])\nmodel.compile(optimizer='adam', loss='cross_entropy', metrics=['f1'])\n",
        ),
        (
            "ce_with_mae_metric",
            "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 2)])\nmodel.compile(optimizer='adam', loss=ai.CrossEntropy(), metrics=['mae'])\n",
        ),
        (
            "spec_no_params",
            "import nyxo.ai as ai\nai.AdamW(params=[])\n",
        ),
        (
            "bad_lr",
            "import nyxo.ai as ai\nai.AdamW(lr=-1.0)\n",
        ),
        (
            "bad_reduction",
            "import nyxo.ai as ai\nai.CrossEntropy(reduction='median')\n",
        ),
        (
            "cuda_device",
            "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 2)])\nmodel.to('cuda')\n",
        ),
        (
            "unknown_device",
            "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 2)])\nmodel.to('tpu')\n",
        ),
        (
            "missing_csv",
            "import nyxo.ai as ai\nai.Dataset.from_csv('nope.csv', target='y')\n",
        ),
        (
            "bad_column",
            "import nyxo.ai as ai\nopen('t.csv', 'w').write('a,b\\n1,2\\n3,4\\n')\nai.Dataset.from_csv('t.csv', target='missing')\n",
        ),
        (
            "unlabeled_fit",
            "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 2)])\nmodel.compile(optimizer='adam', loss='mse')\nd = ai.Dataset.from_arrays([[1.0, 2.0], [3.0, 4.0]])\nmodel.fit(d, epochs=1)\n",
        ),
        (
            "int_target_with_regression_loss",
            "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 1)])\nmodel.compile(optimizer='adam', loss='mse')\nd = ai.Dataset.from_arrays([[1.0, 2.0], [3.0, 4.0]], [0, 1])\nmodel.fit(d, epochs=1)\n",
        ),
        (
            "validation_both",
            "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 2)])\nmodel.compile(optimizer='adam', loss='cross_entropy')\nd = ai.Dataset.from_arrays([[1.0, 2.0], [3.0, 4.0], [1.0, 1.0], [2.0, 2.0]], [0, 1, 0, 1])\nmodel.fit(d, epochs=1, validation_split=0.25, validation_data=d)\n",
        ),
        (
            "non_sequential_fit",
            "import nyxo.ai as ai\nlayer = ai.Dense(2, 2)\nlayer.fit(None)\n",
        ),
        (
            "none_reduction",
            "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 2)])\nmodel.compile(optimizer='adam', loss=ai.CrossEntropy(reduction='none'))\n",
        ),
    ];
    let mut failures = Vec::new();
    for (tag, src) in cases {
        let dir = scratch_dir(tag);
        let out = run_in(&dir, src);
        let _ = std::fs::remove_dir_all(&dir);
        if out.ok {
            failures.push(format!("{} unexpectedly succeeded", tag));
        } else if out.error.is_empty() {
            failures.push(format!("{} produced no error message", tag));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));

    // Spot-check a few messages are actionable.
    let msg = run_err("msg_not_compiled", "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 2)])\nd = ai.Dataset.from_arrays([[1.0, 2.0]], [0])\nmodel.fit(d, epochs=1)\n");
    assert!(msg.contains("not compiled"), "{}", msg);
    let msg = run_err("msg_spec", "import nyxo.ai as ai\nai.AdamW(params=[])\n");
    assert!(msg.contains("takes no 'params'"), "{}", msg);
    let msg = run_err(
        "msg_cuda",
        "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 2)])\nmodel.to('cuda')\n",
    );
    assert!(msg.contains("CUDA") || msg.contains("cuda"), "{}", msg);
    let msg = run_err("msg_kwarg", "import nyxo.ai as ai\nmodel = ai.Sequential([ai.Dense(2, 2)])\nd = ai.Dataset.from_arrays([[1.0, 2.0]], [0])\nmodel.fit(d, epochs=1, bogus=1)\n");
    assert!(msg.contains("'bogus'"), "{}", msg);
}

#[test]
fn nyxo_package_aliases_and_namespaces() {
    let out = run_ok(
        "ns",
        r#"
import nyxo
import nyxo.ai as ai
from nyxo.ai import Sequential, Dense, AdamW, CrossEntropy, Dataset
from nyxo.ai import tensor, autograd as ag, nn as nnn, optim, losses, data, models, inference, agents, vector, train, device, graph, formats

print(nyxo.ai.Sequential is ai.Sequential)
print(hasattr(ai, "tensor"), hasattr(ai, "vision"), hasattr(ai, "train"), hasattr(ai, "audio"), hasattr(ai, "video"))
print(hasattr(tensor, "Tensor"), hasattr(tensor, "randn"), hasattr(ag, "no_grad"))
print(hasattr(nnn, "Linear"), hasattr(nnn, "LayerNorm"), hasattr(nnn, "BatchNorm1d"), hasattr(ai, "BatchNorm"), hasattr(optim, "AdamW"),
      hasattr(losses, "cross_entropy_loss"), hasattr(data, "Dataset"))
print(hasattr(models, "load_model"), hasattr(inference, "generate"), hasattr(agents, "Agent"),
      hasattr(vector, "VectorIndex"), hasattr(train, "clip_grad_norm"), hasattr(device, "best"),
      hasattr(graph, "Graph"), hasattr(formats, "gguf_load"))
m = Sequential([Dense(3, 2)])
m.compile(optimizer=AdamW(lr=0.01), loss=CrossEntropy())
d = Dataset.from_arrays([[1.0, 2.0, 3.0], [0.5, 0.2, 0.1]], [0, 1])
h = m.fit(d, epochs=2, batch_size=2, verbose=False)
print(len(h["loss"]))
print(str(ai.AdamW(lr=0.01)), str(ai.CrossEntropy()))
print(ai.Huber(delta=2.0).delta, ai.SGD(momentum=0.9).momentum, ai.Adam().weight_decay)
print(ai.BCEWithLogitsLoss().kind, ai.BCEWithLogits().kind == "BCEWithLogits")
print(type(m).__name__)
"#,
    );
    let lines: Vec<&str> = out.trim().lines().collect();
    assert_eq!(lines[0], "True");
    assert_eq!(lines[1], "True True True True True");
    assert_eq!(lines[2], "True True True");
    assert_eq!(lines[3], "True True True True True True True");
    assert_eq!(lines[4], "True True True True True True True True");
    assert_eq!(lines[5], "2");
    assert_eq!(
        lines[6],
        "ai.AdamW(lr=0.01, betas=(0.9, 0.999), eps=0.00000001, weight_decay=0.01) ai.CrossEntropy(reduction='mean')"
    );
    assert_eq!(lines[7], "2.0 0.9 0.0");
    assert_eq!(lines[8], "BCEWithLogits True");
}

#[test]
fn batchnorm_training_eval_buffers_and_checkpoint() {
    let out = run_ok(
        "bn",
        r#"
import nyxo.ai as ai

x = ai.tensor.Tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
bn = ai.BatchNorm1d(2)
y = bn(x)
print(str(bn))
print(round(y[0, 0].item(), 4), round(y[1, 0].item(), 4), round(y[0, 1].item(), 4))
print(round(bn.running_mean[0].item(), 4), round(bn.running_mean[1].item(), 4))
print(round(bn.running_var[0].item(), 4), round(bn.running_var[1].item(), 4))
rm = bn.running_mean.tolist()
bn.eval()
ye = bn(x)
print(bn.training, round(ye[0, 0].item(), 4), bn.running_mean.tolist() == rm)
sd = bn.state_dict()
print(sorted(sd.keys()))
bn2 = ai.BatchNorm1d(2)
bn2.load_state_dict(sd)
bn2.eval()
print(round(bn2(x)[2, 1].item(), 4), round(ye[2, 1].item(), 4))

model = ai.Sequential([ai.Dense(2, 8, seed=3), ai.BatchNorm(8), ai.ReLU(), ai.Dense(8, 2, seed=4)])
model.compile(optimizer=ai.Adam(lr=0.02), loss=ai.CrossEntropy())
data = ai.Dataset.from_arrays(
    [[0.0, 0.0], [0.2, 0.1], [0.1, 0.3], [0.3, 0.0],
     [1.0, 1.0], [1.1, 0.9], [0.9, 1.2], [1.2, 1.0]],
    [0, 0, 0, 0, 1, 1, 1, 1],
)
h = model.fit(data, epochs=30, batch_size=4, verbose=False, seed=7)
print(round(h["loss"][0], 3) > round(h["loss"][-1], 3), h["accuracy"][-1])
print(model.layers[1].running_mean.shape, model.layers[1].training)
model.eval()
p_before = model.predict(data).tolist()
model.save("bn.nyxk")
loaded = ai.load_model("bn.nyxk")
loaded.eval()
p_after = loaded.predict(data).tolist()
diff = 0.0
for i in range(len(p_before)):
    for j in range(len(p_before[i])):
        d = p_before[i][j] - p_after[i][j]
        if d < 0.0:
            d = -d
        if d > diff:
            diff = d
print(diff < 0.00001)
print(loaded.layers[1].running_var.tolist() == model.layers[1].running_var.tolist())
s = model.summary()
print(s)
"#,
    );

    let lines: Vec<&str> = out.trim().lines().collect();
    assert_eq!(
        lines[0],
        "BatchNorm1d(2, eps=0.00001, momentum=0.1, training=true)"
    );
    assert_eq!(lines[1], "-1.3416 -0.4472 -1.3416");
    assert_eq!(lines[2], "0.25 2.5");
    assert_eq!(lines[3], "1.0667 17.5667");
    assert_eq!(lines[4], "False 0.7262 True");
    assert_eq!(
        lines[5],
        "['bias', 'running_mean', 'running_var', 'weight']"
    );
    assert_eq!(lines[6], "6.5613 6.5613");
    assert_eq!(lines[7], "True 1.0");
    assert_eq!(lines[8], "(8,) True");
    assert_eq!(lines[9], "True");
    assert_eq!(lines[10], "True");
    assert!(
        out.contains("BatchNorm1d"),
        "summary missing BatchNorm1d: {}",
        out
    );
    assert!(out.contains("Total params: 58"), "summary params: {}", out);
}

#[test]
fn label_smoothing_loss_spec_and_training() {
    let out = run_ok(
        "label_smoothing",
        r#"
import nyxo.ai as ai

loss = ai.CrossEntropy(label_smoothing=0.1)
print(loss.label_smoothing)
print(str(loss))
print(loss.to_dict()["label_smoothing"])
print(ai.CrossEntropy().label_smoothing)

bad = []
try:
    ai.CrossEntropy(label_smoothing=1.5)
    bad.append("range")
except Exception as e:
    print("range:", "label_smoothing" in str(e))
try:
    ai.MSE(label_smoothing=0.1)
    bad.append("kind")
except Exception as e:
    print("kind:", "label_smoothing" in str(e))
print(len(bad))

data = ai.Dataset.from_arrays(
    [[0.0, 0.0], [0.2, 0.1], [0.1, 0.3], [0.3, 0.0],
     [1.0, 1.0], [1.1, 0.9], [0.9, 1.2], [1.2, 1.0]],
    [0, 0, 0, 0, 1, 1, 1, 1],
)
m = ai.Sequential([ai.Dense(2, 8, seed=3), ai.GELU(), ai.Dense(8, 2, seed=4)])
m.compile(optimizer=ai.AdamW(lr=0.05), loss=ai.CrossEntropy(label_smoothing=0.1))
h = m.fit(data, epochs=40, batch_size=4, verbose=False, seed=7)
print(round(h["loss"][-1], 3) < round(h["loss"][0], 3))
print(h["accuracy"][-1])
# Smoothed loss is strictly positive even for confident correct predictions.
print(m.evaluate(data)["loss"] > 0.0)
smoothed_loss = m.evaluate(data)["loss"]
m.save("ls.nyxk")
loaded = ai.load_model("ls.nyxk")
# The compile config (including label_smoothing) round-trips through the checkpoint.
print(loaded.evaluate(data)["accuracy"] == m.evaluate(data)["accuracy"])
print(loaded.evaluate(data)["loss"] == smoothed_loss)
# Recompiling with plain cross-entropy lowers the reported loss on the same weights.
m.compile(optimizer=ai.AdamW(lr=0.05), loss=ai.CrossEntropy())
print(m.evaluate(data)["loss"] < smoothed_loss)
"#,
    );
    let lines: Vec<&str> = out.trim().lines().collect();
    assert_eq!(lines[0], "0.1");
    assert_eq!(
        lines[1],
        "ai.CrossEntropy(reduction='mean', label_smoothing=0.1)"
    );
    assert_eq!(lines[2], "0.1");
    assert_eq!(lines[3], "0.0");
    assert_eq!(lines[4], "range: True");
    assert_eq!(lines[5], "kind: True");
    assert_eq!(lines[6], "0");
    assert_eq!(lines[7], "True");
    assert!(
        f(lines[8]) >= 0.875,
        "accuracy with smoothed loss: {}",
        lines[8]
    );
    assert_eq!(lines[9], "True");
    assert_eq!(lines[10], "True");
    assert_eq!(lines[11], "True");
    assert_eq!(lines[12], "True");
}
#[test]
fn attention_gqa_transformer_block_forward_and_checkpoint() {
    let out = run_ok(
        "attention",
        r#"
import nyxo.ai as ai

x = ai.tensor.randn([2, 3, 8], seed=7)
mha = ai.MultiHeadAttention(hidden_size=8, n_heads=2, n_kv_heads=2, causal=True, seed=11)
y = mha(x)
print(mha.kind, len(y.shape), y.shape[0], y.shape[1], y.shape[2])
print(str(mha))
print(len(mha.parameters()))
gqa = ai.GQA(hidden_size=8, n_heads=4, n_kv_heads=2, seed=12)
y2 = gqa(x)
print(gqa.kind, y2.shape[0], y2.shape[1], y2.shape[2])
print(str(gqa))
blk = ai.TransformerBlock(hidden_size=8, n_heads=2, n_kv_heads=2, intermediate_size=16, activation="gelu", rms_norm=False, seed=5)
z = blk(x)
print(blk.kind, z.shape[0], z.shape[1], z.shape[2], len(blk.parameters()))
blk.eval()
print(str(blk))

m = ai.Sequential([
    ai.TransformerBlock(hidden_size=8, n_heads=4, n_kv_heads=2, intermediate_size=16, activation="gelu", seed=5),
    ai.TransformerBlock(hidden_size=8, n_heads=4, n_kv_heads=2, intermediate_size=16, activation="silu", rms_norm=True, seed=6),
])
out = m(x)
print(len(m.parameters()), m.count_params() > 0)
m.save("blocks.nyxk")
loaded = ai.load_model("blocks.nyxk")
out2 = loaded(x)
print(out.tolist() == out2.tolist())
print(loaded.kind, len(loaded))
"#,
    );
    let lines: Vec<&str> = out.trim().lines().collect();
    assert_eq!(lines[0], "MultiHeadAttention 3 2 3 8");
    assert_eq!(
        lines[1],
        "MultiHeadAttention(hidden_size=8, n_heads=2, n_kv_heads=2, causal=true, dropout=0)"
    );
    assert_eq!(lines[2], "8");
    assert_eq!(lines[3], "GQA 2 3 8");
    assert_eq!(
        lines[4],
        "GQA(hidden_size=8, n_heads=4, n_kv_heads=2, causal=true, dropout=0)"
    );
    assert_eq!(lines[5], "TransformerBlock 2 3 8 16");
    assert_eq!(
        lines[6],
        "TransformerBlock(hidden_size=8, n_heads=2, n_kv_heads=2, training=false)"
    );
    assert_eq!(lines[7], "32 True");
    assert_eq!(lines[8], "True");
    assert_eq!(lines[9], "Sequential 2");
}

#[test]
fn custom_model_forward_fit_evaluate_and_limits() {
    let out = run_ok(
        "custom_model",
        r#"
import nyxo.ai as ai

fc1 = ai.Linear(1, 8, seed=1)
act = ai.Tanh()
fc2 = ai.Linear(8, 1, seed=2)

def forward(x):
    return fc2(act(fc1(x)))

model = ai.Model(layers=[fc1, act, fc2], forward=forward, name="mlp")
print(model.kind, model.count_params())
print(str(model)[0:6])

x = []
y = []
for i in range(24):
    xi = -2.0 + i * 4.0 / 23.0
    x.append([xi])
    y.append(2.0 * xi + 1.0)
data = ai.Dataset.from_arrays(x, y)
print(model(ai.tensor.Tensor([[0.0]])).shape[1])

seq = ai.Sequential([ai.Linear(1, 8, seed=1), ai.Tanh(), ai.Linear(8, 1, seed=2)])
model.compile(optimizer=ai.Adam(lr=0.05), loss=ai.MSE())
seq.compile(optimizer=ai.Adam(lr=0.05), loss=ai.MSE())
h1 = model.fit(data, epochs=60, batch_size=8, verbose=False, seed=3)
h2 = seq.fit(data, epochs=60, batch_size=8, verbose=False, seed=3)
print(h1["loss"][0] > h1["loss"][-1], h1["loss"][-1] < 0.02)
print(h1["loss"][-1] == h2["loss"][-1])
ev = model.evaluate(data)
print(sorted(ev.keys()), ev["loss"] < 0.02)
p = model.predict(data)
print(p.shape[0], p.shape[1])
print(model.eval().kind)

r1 = ai.Linear(2, 6, seed=4)
r2 = ai.Linear(6, 2, seed=5)
def res_forward(x):
    return x + r2(act(r1(x)))
res = ai.Model(layers=[r1, act, r2], forward=res_forward, name="residual")
x2 = ai.tensor.randn([4, 2], seed=9)
print(res.kind, res(x2).shape[0], res(x2).shape[1])
try:
    res.save("res.nyxk")
    print("save: False")
except NotImplementedError:
    print("save: True")
"#,
    );
    let lines: Vec<&str> = out.trim().lines().collect();
    assert_eq!(lines[0], "Model 25");
    assert_eq!(lines[1], "Model(");
    assert_eq!(lines[2], "1");
    assert_eq!(lines[3], "True True");
    assert_eq!(lines[4], "True");
    assert_eq!(lines[5], "['loss', 'mae'] True");
    assert_eq!(lines[6], "24 1");
    assert_eq!(lines[7], "Model");
    assert_eq!(lines[8], "Model 4 2");
    assert_eq!(lines[9], "save: True");
}
#[test]
fn token_level_transformer_training_and_from_text_dataset() {
    let dir = scratch_dir("token_lm");
    // A deterministic periodic string: next-character prediction is learnable.
    let text = "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc";
    std::fs::write(dir.join("tiny.txt"), text).unwrap();
    let out = run_ok_in(
        &dir,
        r#"
import nyxo.ai as ai

data = ai.Dataset.from_text("tiny.txt", seq_len=4, stride=2)
print(data.x_shape, data.y_shape, len(data.vocab), data.task)
print(data.x.tolist()[0], data.y.tolist()[0])

m = ai.Sequential([
    ai.Embedding(3, 16, seed=1),
    ai.TransformerBlock(hidden_size=16, n_heads=2, n_kv_heads=2, intermediate_size=32, activation="gelu", seed=2),
    ai.Linear(16, 3, seed=3),
])
m.compile(optimizer=ai.AdamW(lr=0.02), loss=ai.CrossEntropy())
h = m.fit(data, epochs=60, batch_size=4, verbose=False, seed=3)
print(len(h["loss"]), h["loss"][-1] < h["loss"][0], h["accuracy"][-1] > 0.8)
p = m.predict_classes(data)
print(p.shape[0], p.shape[1])
m.save("lm.nyxk")
loaded = ai.load_model("lm.nyxk")
print(loaded.predict_classes(data).tolist() == p.tolist())
print(round(loaded.evaluate(data)["loss"], 6) == round(m.evaluate(data)["loss"], 6))

# Token-level CE also works with a plain from_arrays sequence dataset.
x = [[0, 1, 2, 0], [1, 2, 0, 1], [2, 0, 1, 2], [0, 1, 2, 0]]
y = [[1, 2, 0, 1], [2, 0, 1, 2], [0, 1, 2, 0], [1, 2, 0, 1]]
d2 = ai.Dataset.from_arrays(x, y)
print(d2.x_shape, d2.y_shape)
m2 = ai.Sequential([ai.Embedding(3, 8, seed=4), ai.Linear(8, 3, seed=5)])
m2.compile(optimizer=ai.Adam(lr=0.05), loss=ai.SoftmaxCrossEntropy())
h2 = m2.fit(d2, epochs=30, batch_size=2, verbose=False, seed=6)
print(h2["loss"][-1] < h2["loss"][0], len(h2["loss"]))

# A target that does not match the logits' leading dimensions is rejected.
try:
    bad = ai.Dataset.from_arrays([[0, 1, 2, 3], [1, 2, 3, 0]], [[0, 1, 2], [1, 2, 3]])
    m3 = ai.Sequential([ai.Embedding(4, 8, seed=1), ai.Linear(8, 4, seed=2)])
    m3.compile(optimizer=ai.Adam(lr=0.01), loss=ai.CrossEntropy())
    m3.fit(bad, epochs=1, batch_size=2, verbose=False)
    print("bad: NOT REJECTED")
except ValueError as e:
    print("bad:", "leading dimensions" in str(e) or "shape" in str(e))
"#,
    );
    let _ = std::fs::remove_dir_all(&dir);
    let lines: Vec<&str> = out.trim().lines().collect();
    assert_eq!(lines[0], "(31, 4) (31, 4) 3 classification");
    assert_eq!(lines[1], "[0, 1, 2, 0] [1, 2, 0, 1]");
    assert_eq!(lines[2], "60 True True");
    assert_eq!(lines[3], "31 4");
    assert_eq!(lines[4], "True");
    assert_eq!(lines[5], "True");
    assert_eq!(lines[6], "(4, 4) (4, 4)");
    assert_eq!(lines[7], "True 30");
    assert_eq!(lines[8], "bad: True");
}

#[test]
fn image_folder_dataset_and_classifier() {
    let dir = scratch_dir("img_folder");
    let root = dir.join("imgs");
    for (class, base) in [("dark", 20u8), ("bright", 220u8)] {
        let cd = root.join(class);
        std::fs::create_dir_all(&cd).unwrap();
        for k in 0..4u8 {
            let data: Vec<u8> = (0..4 * 4 * 3)
                .map(|i| base.saturating_add(((i as u8) + k * 3) % 20))
                .collect();
            let img = nyx_media::Image::rgb(4, 4, data).unwrap();
            std::fs::write(cd.join(format!("{}.png", k)), img.encode_png()).unwrap();
        }
    }
    let out = run_ok_in(
        &dir,
        r#"
import nyxo.ai as ai

data = ai.Dataset.from_images("imgs", width=4, height=4, grayscale=True)
print(data.x_shape, data.y_shape, data.classes, data.task)
m = ai.Sequential([ai.Flatten(), ai.Dense(16, 2, seed=3)])
m.compile(optimizer=ai.AdamW(lr=0.05), loss=ai.CrossEntropy())
h = m.fit(data, epochs=30, batch_size=4, verbose=False, seed=4)
print(h["loss"][-1] < h["loss"][0], h["accuracy"][-1] >= 0.99)
print(m.predict_classes(data).tolist())
norm = ai.Dataset.from_images("imgs", width=4, height=4, grayscale=True, normalize=True, max_per_class=2)
print(norm.x_shape, norm.y_shape, norm.x.tolist()[0][0][0][0] > 0.0)
try:
    ai.Dataset.from_images("missing_dir")
    print("missing: NOT REJECTED")
except OSError as e:
    print("missing:", "not found" in str(e))
"#,
    );
    let _ = std::fs::remove_dir_all(&dir);
    let lines: Vec<&str> = out.trim().lines().collect();
    assert_eq!(
        lines[0],
        "(8, 1, 4, 4) (8,) ['bright', 'dark'] classification"
    );
    assert_eq!(lines[1], "True True");
    assert_eq!(lines[2], "[0, 0, 0, 0, 1, 1, 1, 1]");
    assert_eq!(lines[3], "(4, 1, 4, 4) (4,) True");
    assert_eq!(lines[4], "missing: True");
}
