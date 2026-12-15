//! Runs every source file under `tests/cases` and compares against its
//! recorded expectation. Cases ending in `.expected` must succeed and match
//! stdout exactly; cases ending in `.error` must fail and mention the text.

use std::fs;
use std::path::{Path, PathBuf};

fn cases_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("cases")
}

/// The parts of an execution the assertions need. `nyx_runtime::Execution` is
/// not `Send`, because every value uses `Rc`, so the outcome crosses threads as
/// plain text.
struct Outcome {
    succeeded: bool,
    output: String,
    describe: String,
    diagnostics: Vec<String>,
}

fn run(path: &Path) -> Outcome {
    // The interpreter is a recursive evaluator: the CLI runs it on a dedicated
    // 256 MiB thread for that reason. The test harness thread is much smaller,
    // so execute on a thread with the same reserved stack the CLI uses.
    let path = path.to_path_buf();
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(move || {
            let file = nyx_runtime::load(&path).expect("source file loads");
            let exec = nyx_runtime::execute(&file);
            Outcome {
                succeeded: exec.succeeded(),
                output: exec.output(),
                describe: describe(&exec),
                diagnostics: exec.diagnostics.iter().map(|d| d.code.clone()).collect(),
            }
        })
        .expect("interpreter thread starts")
        .join()
        .expect("interpreter thread finishes")
}

fn describe(exec: &nyx_runtime::Execution) -> String {
    if let Some(err) = &exec.error {
        return format!("{}: {}", err.class, err.message);
    }
    if !exec.diagnostics.is_empty() {
        return format!("{} parse diagnostic(s)", exec.diagnostics.len());
    }
    String::new()
}

#[test]
fn output_cases_match_expected_text() {
    let dir = cases_dir();
    let mut checked = 0;
    for entry in fs::read_dir(&dir).expect("cases directory exists") {
        let path = entry.expect("directory entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("nyx") {
            continue;
        }
        let expected_path = path.with_extension("expected");
        let Ok(expected) = fs::read_to_string(&expected_path) else {
            continue;
        };
        let exec = run(&path);
        assert!(
            exec.succeeded,
            "{} failed: {}",
            path.display(),
            exec.describe
        );
        assert_eq!(
            exec.output,
            expected,
            "{} produced unexpected output",
            path.display()
        );
        checked += 1;
    }
    assert!(checked >= 11, "only {} output cases ran", checked);
}

#[test]
fn error_cases_fail_with_the_documented_message() {
    let dir = cases_dir().join("errors");
    let mut checked = 0;
    for entry in fs::read_dir(&dir).expect("error cases directory exists") {
        let path = entry.expect("directory entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("nyx") {
            continue;
        }
        let expected_path = path.with_extension("error");
        let Ok(expected) = fs::read_to_string(&expected_path) else {
            continue;
        };
        let exec = run(&path);
        let actual = if exec.diagnostics.is_empty() {
            exec.describe.clone()
        } else {
            exec.diagnostics.join("\n")
        };
        assert!(
            !exec.succeeded,
            "{} was expected to fail but succeeded",
            path.display()
        );
        assert!(
            actual.contains(expected.trim()),
            "{} reported {:?}, expected {:?}",
            path.display(),
            actual,
            expected.trim()
        );
        checked += 1;
    }
    assert!(checked >= 7, "only {} error cases ran", checked);
}
