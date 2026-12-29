//! Run the six Mission 4 example programs (examples/ai/mission4/A-F) through
//! the real interpreter in a scratch directory and check their result lines.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use nyx_frontend::source::SourceFile;
use nyx_frontend::Dialect;

static COUNTER: AtomicUsize = AtomicUsize::new(0);
static CWD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const EXAMPLE_A: &str = include_str!("../../../examples/ai/mission4/a_classification.nyx");
const EXAMPLE_B: &str = include_str!("../../../examples/ai/mission4/b_regression.nyx");
const EXAMPLE_C: &str = include_str!("../../../examples/ai/mission4/c_image_classification.nyx");
const EXAMPLE_D: &str = include_str!("../../../examples/ai/mission4/d_transformer_lm.nyx");
const EXAMPLE_E: &str = include_str!("../../../examples/ai/mission4/e_finetune_lora.nyx");
const EXAMPLE_F: &str = include_str!("../../../examples/ai/mission4/f_inference.nyx");

struct Outcome {
    ok: bool,
    output: String,
    error: String,
}

fn scratch_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "nyxo_m4_examples_{}_{}_{}",
        std::process::id(),
        tag,
        n
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn run_in(dir: &Path, name: &str, source: &str) -> Outcome {
    let dir = dir.to_path_buf();
    let name = name.to_string();
    let source = source.to_string();
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(move || {
            let _cwd_guard = CWD_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            let prev = std::env::current_dir().expect("cwd");
            std::env::set_current_dir(&dir).expect("chdir");
            let file = SourceFile::new(name, source, Dialect::Nyxo);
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

fn run_example(tag: &str, file: &str, source: &str, marker: &str) -> String {
    let dir = scratch_dir(tag);
    let out = run_in(&dir, file, source);
    assert!(
        out.ok,
        "example {} failed: {}\n--- output ---\n{}",
        file, out.error, out.output
    );
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        out.output.lines().any(|l| l.trim() == marker),
        "example {} did not print `{}`:\n{}",
        file,
        marker,
        out.output
    );
    out.output
}

#[test]
fn mission4_examples_a_to_f() {
    let a = run_example("a", "a_classification.nyx", EXAMPLE_A, "A_OK True");
    assert!(a.contains("val acc: 1.0"), "{}", a);
    assert!(a.contains("reload preds equal: True"), "{}", a);

    let b = run_example("b", "b_regression.nyx", EXAMPLE_B, "B_OK True");
    assert!(b.contains("reload preds max diff: 0.0"), "{}", b);
    assert!(b.contains("huber loss:"), "{}", b);
    assert!(b.contains("mae loss:"), "{}", b);

    let c = run_example("c", "c_image_classification.nyx", EXAMPLE_C, "C_OK True");
    assert!(
        c.contains("classes/shapes: ['bottom_right', 'top_left'] (16, 1, 8, 8)"),
        "{}",
        c
    );
    assert!(c.contains("reload preds equal: True"), "{}", c);

    let d = run_example("d", "d_transformer_lm.nyx", EXAMPLE_D, "D_OK True");
    assert!(d.contains("greedy continuation: ghabcdefghabcdef"), "{}", d);
    assert!(d.contains("reload generation equal: True"), "{}", d);

    let e = run_example("e", "e_finetune_lora.nyx", EXAMPLE_E, "E_OK True");
    assert!(e.contains("frozen hidden layer unchanged: True"), "{}", e);
    assert!(
        e.contains("unmerged save: NotImplementedError True"),
        "{}",
        e
    );
    assert!(e.contains("merged reload preds equal: True"), "{}", e);

    let f = run_example("f", "f_inference.nyx", EXAMPLE_F, "F_OK True");
    assert!(
        f.contains("argmax(proba) == predict_classes: True"),
        "{}",
        f
    );
    assert!(f.contains("batch vs single max diff: 0.0"), "{}", f);
    assert!(f.contains("missing checkpoint: OSError True"), "{}", f);
}

/// F's `infer` entry point works with the same keyword contract as the CLI
/// (`input`, `checkpoint`) without needing the CLI binary.
#[test]
fn mission4_example_f_entry_point_callable() {
    let dir = scratch_dir("f_call");
    // Train + save first by running the script top level once.
    let first = run_in(&dir, "f_inference.nyx", EXAMPLE_F);
    assert!(first.ok, "{}", first.error);
    let wrapped = format!(
        "{}\nprint(\"CALL1\", infer(input=\"0.8,0.9\", checkpoint=\".tmp/mission4/f_model.nyxk\"))\nprint(\"CALL0\", infer(\"-0.9,-0.8\", checkpoint=\".tmp/mission4/f_model.nyxk\"))\n",
        EXAMPLE_F
    );
    let second = run_in(&dir, "f_call.nyx", &wrapped);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(second.ok, "{}", second.error);
    assert!(second.output.contains("CALL1 1"), "{}", second.output);
    assert!(second.output.contains("CALL0 0"), "{}", second.output);
}
