//! NYXO runtime: the Tier 0 bootstrap interpreter.
//!
//! This is a tree-walking evaluator over the front-end AST. It exists to make
//! `nyxo run` usable while the bytecode VM (ADR-0011) is still blocked by the
//! open decisions D1-D6. It is not the reference value representation: values
//! here are Rust enums, not 16-byte tagged words.

pub mod ai;
pub mod aot;
pub mod astbridge;
pub mod binary;
pub mod builtins;
pub mod crypto;
pub mod dataclasses;
pub mod datetime_mod;
pub mod directives;
pub mod files;
pub mod interp;
pub mod jit;
pub mod json;
pub mod modules;
pub mod native;
pub mod project;
pub mod pysource;
pub mod re;
pub mod reduce;
pub mod stdlib;
pub mod tooling;
pub mod unicode;
pub mod unicode_ranges;
pub mod unified;
pub mod value;
pub mod vm;

use std::path::Path;

use nyx_frontend::source::SourceFile;

pub use interp::Interp;
pub use value::{Env, NyxError, Value};

/// Whether a module name can be imported.
///
/// One list answers this question for `importlib.util.find_spec`, for a dotted
/// `import a.b`, and for `__import__`, so a name cannot be importable through one
/// path and invisible through another.
pub fn module_exists(name: &str) -> bool {
    crate::crypto::import(name).is_some()
        || crate::binary::import(name).is_some()
        || crate::pysource::source(name).is_some()
        || crate::builtins::is_native_module(name)
        || crate::unicode::is_module(name)
}
/// Selects the execution tier ceiling: 0 = tree-walking interpreter only,
/// 1 = bytecode VM without specialization, 2 = VM with Tier 2 specialization,
/// 3 = all of the above plus Tier 3 native JIT (the default).
pub fn set_tier(tier: u8) {
    crate::vm::set_enabled(tier >= 1);
    crate::vm::set_specialization_enabled(tier >= 2);
    crate::jit::set_enabled(tier >= 3);
}

/// Exit codes shared by the CLI and the tests.
pub const EXIT_OK: i32 = 0;
pub const EXIT_DIAGNOSTICS: i32 = 1;
pub const EXIT_USAGE: i32 = 2;

/// Load a source file from disk.
pub fn load(path: &Path) -> Result<SourceFile, String> {
    let shown = path.display().to_string();
    let dialect = nyx_frontend::Dialect::from_path(&shown).ok_or_else(|| {
        format!(
            "{} is not a NYXO source file (expected a .nyx or .py extension)",
            shown
        )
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
    pub stderr: Vec<u8>,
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

/// Parse and execute an already-loaded source file, keeping the output.
pub fn execute(file: &SourceFile) -> Execution {
    run(file, false)
}

/// Parse and execute a file, writing each stream as the program produces it.
///
/// The command-line driver uses this so a program that writes to both standard
/// output and standard error is read back in the order it wrote them, which is
/// what an interactive reader expects from an unbuffered terminal.
pub fn execute_streaming(file: &SourceFile) -> Execution {
    run(file, true)
}

fn run(file: &SourceFile, live: bool) -> Execution {
    let parsed = nyx_frontend::parse(file);
    if !parsed.diagnostics.is_empty() {
        return Execution {
            diagnostics: parsed.diagnostics,
            error: None,
            stdout: Vec::new(),
            stderr: Vec::new(),
        };
    }
    let mut interp = Interp::new(file.clone());
    interp.flush_output = live;
    let error = interp.run_body(&parsed.module.body).err();
    Execution {
        diagnostics: Vec::new(),
        error,
        stdout: interp.stdout,
        stderr: interp.stderr,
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
    // Both streams were already written as the program produced them.
    let result = execute_streaming(&file);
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
/// Run a file and then call a top-level function it defines.
///
/// Used by `nyxo ai train` / `nyxo ai infer`: the file runs normally (imports,
/// helpers and any top-level statements), then `function(*args, **kwargs)` is
/// invoked in the interpreter's global scope.  When `print_result` is set and
/// the function returns something other than `None`, the result is printed.
pub fn run_file_call(
    path: &Path,
    function: &str,
    args: Vec<Value>,
    kwargs: Vec<(String, Value)>,
    print_result: bool,
) -> i32 {
    let file = match load(path) {
        Ok(f) => f,
        Err(msg) => {
            eprintln!("error[NYX0001]: {}", msg);
            return EXIT_USAGE;
        }
    };
    let parsed = nyx_frontend::parse(&file);
    if !parsed.diagnostics.is_empty() {
        for d in &parsed.diagnostics {
            eprint!("{}", d.render(&file));
        }
        return EXIT_DIAGNOSTICS;
    }
    let mut interp = Interp::new(file.clone());
    interp.flush_output = true;
    if let Err(err) = interp.run_body(&parsed.module.body) {
        eprint!("{}", render_error(&file, &err));
        return EXIT_DIAGNOSTICS;
    }
    let Some(func) = interp.globals.get(function) else {
        eprintln!(
            "error[NYX0001]: {} defines no top-level function `{}` (expected `def {}(...)`; \
             run `nyxo ai init <dir>` for a template)",
            file.path, function, function
        );
        return EXIT_DIAGNOSTICS;
    };
    match interp.call_value(&func, args, kwargs) {
        Ok(v) => {
            if print_result && !matches!(v, Value::None) {
                println!("{}", v.to_display());
            }
            EXIT_OK
        }
        Err(err) => {
            eprint!("{}", render_error(&file, &err));
            EXIT_DIAGNOSTICS
        }
    }
}

/// Ahead-of-time compiles `path` to a native executable (see [`aot`]).
/// Returns the process exit code.
pub fn aot_file(path: &Path, output: Option<&Path>) -> i32 {
    let file = match load(path) {
        Ok(f) => f,
        Err(msg) => {
            eprintln!("error[NYX0001]: {}", msg);
            return EXIT_USAGE;
        }
    };
    match native::compile_file(&file, output) {
        Ok(out) => {
            println!("aot: wrote {}", out.display());
            EXIT_OK
        }
        Err(msg) => {
            eprintln!("error[NYX0001]: {}", msg);
            EXIT_DIAGNOSTICS
        }
    }
}

/// Render a runtime error as a Python-style traceback with NYXO framing.
pub fn render_error(file: &SourceFile, err: &NyxError) -> String {
    let _ = file;
    let mut out = String::new();
    out.push_str("Traceback (most recent call last):\n");
    for frame in err.trace.iter().rev() {
        out.push_str(&format!(
            "  File {}, line {}, in {}\n",
            frame.path, frame.line, frame.function
        ));
    }
    out.push_str(&format!("{}: {}\n", err.class, err.message));
    if let Some(frame) = err.trace.first() {
        out.push_str(&format!(
            "  --> {}:{}:{}\n",
            frame.path, frame.line, frame.column
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_source(text: &str) -> (i32, String) {
        let file = SourceFile::new(
            "test.nyx".to_string(),
            text.to_string(),
            nyx_frontend::Dialect::Nyxo,
        );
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
        let (code, err) = run_source("def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n");
        assert_eq!(code, EXIT_OK, "{}", err);
    }

    #[test]
    fn missing_name_is_a_runtime_error() {
        let (code, err) = run_source("print(missing)\n");
        assert_eq!(code, EXIT_DIAGNOSTICS);
        assert!(err.contains("NameError"), "{}", err);
    }
}
