//! Executes the NYXO-source AI test programs under `tests/ai_cases`.
//!
//! Each `NAME.nyx` program must run to completion and print exactly the text
//! recorded in `NAME.expected`.  The programs exercise the `nyx_ai` runtime
//! (tensors, autograd, neural networks, training, generation, formats, agents,
//! RAG/data tooling and the graph IR) through ordinary NYXO syntax only.

use std::fs;
use std::path::{Path, PathBuf};

fn cases_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("ai_cases")
}

struct Outcome {
    succeeded: bool,
    output: String,
    describe: String,
}

fn run(path: &Path) -> Outcome {
    let path = path.to_path_buf();
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(move || {
            let file = nyx_runtime::load(&path).expect("source file loads");
            let exec = nyx_runtime::execute(&file);
            let describe = if let Some(err) = &exec.error {
                format!("{}: {}", err.class, err.message)
            } else if !exec.diagnostics.is_empty() {
                format!("{} parse diagnostic(s)", exec.diagnostics.len())
            } else {
                String::new()
            };
            Outcome {
                succeeded: exec.succeeded(),
                output: exec.output(),
                describe,
            }
        })
        .expect("interpreter thread starts")
        .join()
        .expect("interpreter thread finishes")
}

/// Scratch working directory for AI cases that exercise checkpoint and file
/// based APIs.  The previous contents are removed so every run starts clean.
fn fresh_work_dir() -> PathBuf {
    let dir = std::env::temp_dir().join("nyxo_ai_runtime_cases");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join(".tmp")).expect("work directory is created");
    dir
}

#[test]
fn ai_cases_match_expected_output() {
    let dir = cases_dir();
    let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("ai_cases directory exists")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("nyx"))
        .collect();
    entries.sort();
    assert!(!entries.is_empty(), "no AI test cases found");
    let previous_dir = std::env::current_dir().expect("current directory");
    let work_dir = fresh_work_dir();
    std::env::set_current_dir(&work_dir).expect("switch to work directory");
    let mut failures = Vec::new();
    let mut checked = 0;
    for source in &entries {
        let expected_path = source.with_extension("expected");
        let expected = fs::read_to_string(&expected_path)
            .unwrap_or_else(|e| panic!("missing {}: {}", expected_path.display(), e));
        let outcome = run(source);
        checked += 1;
        let name = source.file_name().unwrap().to_string_lossy().to_string();
        if !outcome.succeeded {
            failures.push(format!("{}: failed: {}", name, outcome.describe));
            continue;
        }
        let expected_norm = expected.replace("\r\n", "\n");
        let actual_norm = outcome.output.replace("\r\n", "\n");
        if actual_norm.trim_end() != expected_norm.trim_end() {
            failures.push(format!(
                "{}: output mismatch\n--- expected ---\n{}\n--- actual ---\n{}",
                name, expected_norm, actual_norm
            ));
        }
    }
    let _ = std::env::set_current_dir(&previous_dir);
    let _ = fs::remove_dir_all(&work_dir);
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
    assert_eq!(checked, entries.len());
}
