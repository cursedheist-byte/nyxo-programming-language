//! NYXO runtime: the Tier 0 bootstrap interpreter.
//!
//! This is a tree-walking evaluator over the front-end AST. It exists to make
//! `nyxo run` usable while the bytecode VM (ADR-0011) is still blocked by the
//! open decisions D1-D6. It is not the reference value representation: values
//! here are Rust enums, not 16-byte tagged words.

pub mod builtins;
pub mod interp;
pub mod value;

use std::io::Write;
use std::path::Path;

use nyx_frontend::source::SourceFile;

pub use interp::Interp;
pub use value::{Env, NyxError, Value};

/// Exit codes shared by the CLI and the tests.
pub const EXIT_OK: i32 = 0;
pub const EXIT_DIAGNOSTICS: i32 = 1;
pub const EXIT_USAGE: i32 = 2;

/// Load a source file from disk.
pub fn load(path: &Path) -> Result<SourceFile, String> {
    let shown = path.display().to_string();
    let dialect = nyx_frontend::Dialect::from_path(&shown).ok_or_else(|| {
        format!("{} is not a NYXO source file (expected a .nyx or .py extension)", shown)
    })?;
    match std::fs::read(path) {
        Ok(bytes) => {
            let text = SourceFile::decode(&shown, &bytes)?;
            Ok(SourceFile::new(shown, text, dialect))
        }
        Err(err) => Err(format!("cannot read {}: {}", shown, err)),
    }
}

/// Parse a file and print any diagnostics. Returns true when the file is clean.
pub fn check_file(path: &Path) -> bool {
    let file = match load(path) {
        Ok(f) => f,
        Err(msg) => {
            eprintln!("error[NYX0001]: {}", msg);
            return false;
        }
    };
    let output = nyx_frontend::parse(&file);
    report(&file, &output.diagnostics)
}

fn report(file: &SourceFile, diagnostics: &[nyx_frontend::Diagnostic]) -> bool {
    if diagnostics.is_empty() {
        return true;
    }
    for d in diagnostics {
        eprint!("{}", d.render(file));
    }
    false
}

/// The complete result of running one source file.
pub struct Execution {
    pub diagnostics: Vec<nyx_frontend::Diagnostic>,
    pub error: Option<NyxError>,
    pub stdout: Vec<u8>,
}

impl Execution {
    /// True when the file parsed cleanly and ran to completion.
    pub fn succeeded(&self) -> bool {
        self.diagnostics.is_empty() && self.error.is_none()
    }

    pub fn output(&self) -> String {
        String::from_utf8_lossy(&self.stdout).to_string()
    }
}

/// Parse and execute an already-loaded source file.
pub fn execute(file: &SourceFile) -> Execution {
    let parsed = nyx_frontend::parse(file);
    if !parsed.diagnostics.is_empty() {
        return Execution {
            diagnostics: parsed.diagnostics,
            error: None,
            stdout: Vec::new(),
        };
    }
    let mut interp = Interp::new(file.clone());
    let error = interp.run_body(&parsed.module.body).err();
    Execution {
        diagnostics: Vec::new(),
        error,
        stdout: interp.stdout,
    }
}

/// Parse and execute a file. Returns a process exit code.
pub fn run_file(path: &Path) -> i32 {
    let file = match load(path) {
        Ok(f) => f,
        Err(msg) => {
            eprintln!("error[NYX0001]: {}", msg);
            return EXIT_USAGE;
        }
    };
    let result = execute(&file);
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    let _ = lock.write_all(&result.stdout);
    let _ = lock.flush();
    drop(lock);
    if !result.diagnostics.is_empty() {
        for d in &result.diagnostics {
            eprint!("{}", d.render(&file));
        }
        return EXIT_DIAGNOSTICS;
    }
    match result.error {
        None => EXIT_OK,
        Some(err) => {
            eprint!("{}", render_error(&file, &err));
            EXIT_DIAGNOSTICS
        }
    }
}
/// Render a runtime error as a Python-style traceback with NYXO framing.
pub fn render_error(file: &SourceFile, err: &NyxError) -> String {
    let mut out = String::new();
    out.push_str("Traceback (most recent call last):\n");
    for frame in err.trace.iter().rev() {
        out.push_str(&format!(
            "  File {}, line {}, in {}\n",
            file.path,
            frame.line,
            frame.function
        ));
    }
    out.push_str(&format!("{}: {}\n", err.class, err.message));
    if let Some(frame) = err.trace.first() {
        out.push_str(&format!(
            "  --> {}:{}:{}\n",
            file.path,
            frame.line,
            frame.column
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_source(text: &str) -> (i32, String) {
        let file = SourceFile::new("test.nyx".to_string(), text.to_string(), nyx_frontend::Dialect::Nyxo);
        let output = nyx_frontend::parse(&file);
        if !output.diagnostics.is_empty() {
            return (EXIT_DIAGNOSTICS, String::new());
        }
        let mut interp = Interp::new(file.clone());
        match interp.run_body(&output.module.body) {
            Ok(()) => (EXIT_OK, String::new()),
            Err(err) => (EXIT_DIAGNOSTICS, render_error(&file, &err)),
        }
    }

    #[test]
    fn parses_and_runs_a_function() {
        let (code, err) = run_source(
            "def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n",
        );
        assert_eq!(code, EXIT_OK, "{}", err);
    }

    #[test]
    fn missing_name_is_a_runtime_error() {
        let (code, err) = run_source("print(missing)\n");
        assert_eq!(code, EXIT_DIAGNOSTICS);
        assert!(err.contains("NameError"), "{}", err);
    }
}