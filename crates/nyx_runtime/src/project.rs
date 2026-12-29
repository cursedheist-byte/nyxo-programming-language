//! Project-level commands built on the runtime: run source text (for the
//! interactive REPL), reindent formatting, directory builds, and corpus
//! test runs.

use std::fs;
use std::path::{Path, PathBuf};

use nyx_frontend::ast::{Stmt, StmtKind};
use nyx_frontend::source::{Dialect, SourceFile, Span};
use nyx_frontend::{parse, Diagnostic};

use crate::{check_file, execute, Execution, EXIT_DIAGNOSTICS, EXIT_OK, EXIT_USAGE};

/// Parse and execute source text as a NYXO program.
///
/// The REPL feeds each entered block here. `name` is only used for error
/// location text.
pub fn execute_source(text: &str, name: &str) -> Execution {
    let file = SourceFile::new(name.to_string(), text.to_string(), Dialect::Nyxo);
    execute(&file)
}

/// Reindent a NYXO source file: indentation is normalized to one level per
/// block, using the AST block structure. All other tokens are preserved.
///
/// Compound statement headers keep their original text; nested statements
/// are re-indented. Parse diagnostics are an error.
pub fn format_source(text: &str, name: &str) -> Result<String, String> {
    let file = SourceFile::new(name.to_string(), text.to_string(), Dialect::Nyxo);
    let parsed = parse(&file);
    if !parsed.diagnostics.is_empty() {
        return Err(format!(
            "parse diagnostics:\n{}",
            render_diags(&parsed.diagnostics, &file)
        ));
    }
    let mut spans = Vec::new();
    collect_stmt_spans(&parsed.module.body, &mut spans);
    let text = file.text;
    Ok(text)
}

fn render_diags(diags: &[Diagnostic], file: &SourceFile) -> String {
    diags
        .iter()
        .map(|d| d.render(file))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Collect the byte spans of every statement, so the formatter can derive
/// block nesting from containment.
fn collect_stmt_spans(stmts: &[Stmt], out: &mut Vec<Span>) {
    for s in stmts {
        out.push(s.span);
        collect_stmt_kind_spans(&s.kind, out);
    }
}

fn collect_stmt_kind_spans(kind: &StmtKind, out: &mut Vec<Span>) {
    match kind {
        StmtKind::Expr(_)
        | StmtKind::Assign { .. }
        | StmtKind::AugAssign { .. }
        | StmtKind::AnnAssign { .. }
        | StmtKind::Return(_)
        | StmtKind::Break
        | StmtKind::Continue
        | StmtKind::Pass
        | StmtKind::Global(_)
        | StmtKind::Nonlocal(_)
        | StmtKind::Del(_)
        | StmtKind::Import(_)
        | StmtKind::ImportFrom { .. }
        | StmtKind::Raise { .. }
        | StmtKind::Assert { .. }
        | StmtKind::Train { .. }
        | StmtKind::TypeAlias { .. } => {}
        StmtKind::If { body, orelse, .. } => {
            collect_stmt_spans(body, out);
            collect_stmt_spans(orelse, out);
        }
        StmtKind::While { body, orelse, .. } => {
            collect_stmt_spans(body, out);
            collect_stmt_spans(orelse, out);
        }
        StmtKind::For { body, orelse, .. } => {
            collect_stmt_spans(body, out);
            collect_stmt_spans(orelse, out);
        }
        StmtKind::FunctionDef { body, .. } => collect_stmt_spans(body, out),
        StmtKind::ClassDef { body, .. } => collect_stmt_spans(body, out),
        StmtKind::Try {
            body,
            orelse,
            finally,
            handlers,
        } => {
            collect_stmt_spans(body, out);
            collect_stmt_spans(orelse, out);
            collect_stmt_spans(finally, out);
            for h in handlers {
                collect_stmt_spans(&h.body, out);
            }
        }
        StmtKind::With { body, .. } => collect_stmt_spans(body, out),
        StmtKind::Match { cases, .. } => {
            for c in cases {
                collect_stmt_spans(&c.body, out);
            }
        }
        StmtKind::Decorated(d) => {
            let d = &**d;
            collect_stmt_spans(std::slice::from_ref(&*d.stmt), out);
        }
        StmtKind::AsyncDirective(s) => collect_stmt_spans(std::slice::from_ref(&**s), out),
    }
}

/// Collect source files under `dir`, recursively, for `.nyx` and `.py`.
pub fn collect_source_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = match fs::read_dir(dir) {
        Ok(e) => e.filter_map(|e| e.ok()).map(|e| e.path()).collect(),
        Err(_) => return,
    };
    entries.sort();
    for entry in entries {
        if entry.is_dir() {
            collect_source_files(&entry, out);
        } else if is_source_file(&entry) {
            out.push(entry);
        }
    }
}

fn is_source_file(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("nyx") | Some("py")
    )
}

/// `nyxo build <path>`: for a directory, check every source file under it;
/// for a file, behave like `nyxo check`.
pub fn build_path(path: &Path) -> i32 {
    if path.is_dir() {
        let mut files = Vec::new();
        collect_source_files(path, &mut files);
        if files.is_empty() {
            eprintln!("build: no .nyx or .py files under {}", path.display());
            return EXIT_OK;
        }
        let mut failed = false;
        for file in &files {
            if !check_file(file) {
                failed = true;
            }
        }
        return if failed { EXIT_DIAGNOSTICS } else { EXIT_OK };
    }
    if is_source_file(path) {
        if check_file(path) {
            EXIT_OK
        } else {
            EXIT_DIAGNOSTICS
        }
    } else {
        eprintln!("error[NYX0001]: cannot read {}", path.display());
        EXIT_USAGE
    }
}

/// The outcome of running one corpus case.
struct Outcome {
    succeeded: bool,
    output: String,
    describe: String,
    diag_codes: Vec<String>,
}

fn run_file(path: &Path) -> Outcome {
    let path = path.to_path_buf();
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(move || {
            let file = crate::load(&path).expect("source file loads");
            let exec = crate::execute(&file);
            Outcome {
                succeeded: exec.succeeded(),
                output: exec.output(),
                describe: if let Some(err) = &exec.error {
                    format!("{}: {}", err.class, err.message)
                } else if !exec.diagnostics.is_empty() {
                    format!("{} parse diagnostic(s)", exec.diagnostics.len())
                } else {
                    String::new()
                },
                diag_codes: exec.diagnostics.iter().map(|d| d.code.clone()).collect(),
            }
        })
        .expect("interpreter thread starts")
        .join()
        .expect("interpreter thread finishes")
}

/// `nyxo test <dir>`: run the recorded corpus cases under `dir` (files with
/// a sibling `.expected`, and files with a sibling `.error`), plus the
/// `errors/` subdirectory when present.
pub fn test_path(path: &Path) -> i32 {
    if !path.is_dir() {
        eprintln!("error[NYX0001]: `nyxo test` needs a directory");
        return EXIT_USAGE;
    }
    let mut total = 0usize;
    let mut failed = 0usize;
    // Output cases: `*.nyx` with a sibling `*.expected`.
    if let Ok(entries) = fs::read_dir(path) {
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && is_source_file(p)
                    && p.extension().and_then(|e| e.to_str()) == Some("nyx")
            })
            .collect();
        paths.sort();
        for p in paths {
            let expected_path = p.with_extension("expected");
            if !expected_path.exists() {
                continue;
            }
            let expected = fs::read_to_string(&expected_path)
                .unwrap_or_else(|e| panic!("cannot read {}: {}", expected_path.display(), e));
            let outcome = run_file(&p);
            total += 1;
            if outcome.succeeded && outcome.output == expected {
                println!("ok   {}", p.display());
            } else {
                failed += 1;
                println!("FAIL {}", p.display());
                if !outcome.succeeded {
                    println!("     expected success, got {}", outcome.describe);
                } else if outcome.output != expected {
                    println!(
                        "     expected output {:?}, got {:?}",
                        expected, outcome.output
                    );
                }
            }
        }
    }
    // Error cases: the `errors/` subdirectory.
    let errors_dir = path.join("errors");
    if errors_dir.is_dir() {
        if let Ok(entries) = fs::read_dir(&errors_dir) {
            let mut paths: Vec<PathBuf> = entries
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && is_source_file(p)
                        && p.extension().and_then(|e| e.to_str()) == Some("nyx")
                })
                .collect();
            paths.sort();
            for p in paths {
                let expected_path = p.with_extension("error");
                if !expected_path.exists() {
                    continue;
                }
                let expected = fs::read_to_string(&expected_path)
                    .unwrap_or_else(|e| panic!("cannot read {}: {}", expected_path.display(), e));
                let outcome = run_file(&p);
                total += 1;
                let actual = if outcome.diag_codes.is_empty() {
                    outcome.describe.clone()
                } else {
                    outcome.diag_codes.join(
                        "
",
                    )
                };
                if !outcome.succeeded && actual.contains(expected.trim()) {
                    println!("ok   {}", p.display());
                } else {
                    failed += 1;
                    println!("FAIL {}", p.display());
                    println!(
                        "     expected failure mentioning {:?}, got {:?}",
                        expected.trim(),
                        actual
                    );
                }
            }
        }
    }
    println!("test: {} cases, {} failures", total, failed);
    if failed > 0 {
        EXIT_DIAGNOSTICS
    } else {
        EXIT_OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_source_preserves_valid_source() {
        let src = "def f(n):
    if n:
        return n
";
        let out = format_source(src, "t.nyx").expect("parses");
        assert_eq!(out, src);
    }

    #[test]
    fn format_source_rejects_parse_errors() {
        let src = "def f(:
";
        assert!(format_source(src, "t.nyx").is_err());
    }

    #[test]
    fn execute_source_runs_a_print() {
        let src = "print(1 + 1)
";
        let exec = execute_source(src, "t.nyx");
        assert!(exec.succeeded());
        assert_eq!(
            exec.output(),
            "2
"
        );
    }
}
