//! `nyxo` command line entry point.

use std::path::PathBuf;

const USAGE: &str = "usage: nyxo <command> [options]\n\
\n\
commands:\n\
  run <file>        parse and execute a .nyx or .py file\n\
  check <file>      parse a file and report diagnostics\n\
  build <path>      check every .nyx/.py file under a directory (or one file)\n\
  build --aot <file>  compile a numeric-subset program to a native executable\n\
  fmt <path>        print formatted source for a file, or rewrite files under a directory\n\
  test <dir>        run recorded corpus cases under a directory\n\
  repl              interactive read-eval loop over stdin\n\
  version           print the tool version\n\
\n\
options:\n\
  -h, --help        show this help\n\
  --version         print the tool version\n\
  --tier <0-3>      execution tier ceiling for `run`: 0 tree-walking\n\
                    interpreter, 1 bytecode VM, 2 VM + specialization,\n\
                    3 VM + specialization + native JIT (default 3)\n\
  --no-jit          disable Tier 3 native compilation (same as --tier 2)\n\
  --aot             with `build`, compile to a native executable";

/// Stack reserved for the interpreter thread.
///
/// The Tier 0 interpreter is a recursive evaluator, so every Nyxo call costs
/// several Rust frames. The Windows default of 1 MiB is exhausted after about
/// five nested calls, which is far below the interpreter's own recursion limit
/// (`max_depth` in `nyx_runtime::interp`). A dedicated thread with a large
/// stack keeps the language limit in charge of how deep recursion may go.
const INTERPRETER_STACK_BYTES: usize = 256 * 1024 * 1024;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let exit = std::thread::Builder::new()
        .name("nyxo".to_string())
        .stack_size(INTERPRETER_STACK_BYTES)
        .spawn(move || run(args))
        .map_err(|e| {
            eprintln!("error[NYX0001]: cannot start the interpreter thread: {}", e);
            nyx_runtime::EXIT_USAGE
        })
        .and_then(|handle| match handle.join() {
            Ok(code) => Ok(code),
            Err(_) => {
                eprintln!("error[NYX0001]: the interpreter thread panicked");
                Ok(nyx_runtime::EXIT_USAGE)
            }
        });
    std::process::exit(exit.unwrap_or(nyx_runtime::EXIT_USAGE));
}

fn run(args: Vec<String>) -> i32 {
    let Some(first) = args.first().cloned() else {
        eprintln!("{}", USAGE);
        return nyx_runtime::EXIT_USAGE;
    };
    match first.as_str() {
        "-h" | "--help" | "help" => {
            println!("{}", USAGE);
            nyx_runtime::EXIT_OK
        }
        "--version" | "version" => {
            println!(
                "nyxo {} (tiered: interpreter, bytecode VM, specialization, native JIT)",
                env!("CARGO_PKG_VERSION")
            );
            nyx_runtime::EXIT_OK
        }
        "run" => {
            let mut tier: u8 = 3;
            let mut target: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                let a = &args[i];
                if a == "--no-jit" {
                    tier = tier.min(2);
                } else if a == "--tier" {
                    i += 1;
                    match args.get(i).and_then(|s| s.parse::<u8>().ok()) {
                        Some(t) if t <= 3 => tier = t,
                        _ => {
                            eprintln!("error[NYX0001]: `--tier` expects 0, 1, 2 or 3");
                            return nyx_runtime::EXIT_USAGE;
                        }
                    }
                } else if let Some(rest) = a.strip_prefix("--tier=") {
                    match rest.parse::<u8>() {
                        Ok(t) if t <= 3 => tier = t,
                        _ => {
                            eprintln!("error[NYX0001]: `--tier` expects 0, 1, 2 or 3");
                            return nyx_runtime::EXIT_USAGE;
                        }
                    }
                } else if a.starts_with("--") {
                    eprintln!("error[NYX0001]: unknown option `{}`", a);
                    return nyx_runtime::EXIT_USAGE;
                } else if target.is_none() {
                    target = Some(a.clone());
                } else {
                    eprintln!("error[NYX0001]: unexpected argument `{}`", a);
                    return nyx_runtime::EXIT_USAGE;
                }
                i += 1;
            }
            let Some(target) = target else {
                eprintln!("error[NYX0001]: `nyxo run` needs a file");
                return nyx_runtime::EXIT_USAGE;
            };
            nyx_runtime::set_tier(tier);
            nyx_runtime::run_file(&PathBuf::from(target))
        }
        "check" => {
            let Some(target) = args.get(1) else {
                eprintln!("error[NYX0001]: `nyxo check` needs a file");
                return nyx_runtime::EXIT_USAGE;
            };
            if nyx_runtime::check_file(&PathBuf::from(target)) {
                nyx_runtime::EXIT_OK
            } else {
                nyx_runtime::EXIT_DIAGNOSTICS
            }
        }
        "build" => {
            let mut aot = false;
            let mut output: Option<PathBuf> = None;
            let mut target: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                let a = &args[i];
                if a == "--aot" {
                    aot = true;
                } else if a == "-o" || a == "--output" {
                    i += 1;
                    match args.get(i) {
                        Some(o) => output = Some(PathBuf::from(o)),
                        None => {
                            eprintln!("error[NYX0001]: `{}` needs a path", a);
                            return nyx_runtime::EXIT_USAGE;
                        }
                    }
                } else if a.starts_with("--") {
                    eprintln!("error[NYX0001]: unknown option `{}`", a);
                    return nyx_runtime::EXIT_USAGE;
                } else if target.is_none() {
                    target = Some(a.clone());
                } else {
                    eprintln!("error[NYX0001]: unexpected argument `{}`", a);
                    return nyx_runtime::EXIT_USAGE;
                }
                i += 1;
            }
            let Some(target) = target else {
                eprintln!("error[NYX0001]: `nyxo build` needs a path");
                return nyx_runtime::EXIT_USAGE;
            };
            let path = PathBuf::from(target);
            if aot {
                nyx_runtime::aot_file(&path, output.as_deref())
            } else {
                nyx_runtime::project::build_path(&path)
            }
        }
        "fmt" => {
            let Some(target) = args.get(1) else {
                eprintln!("error[NYX0001]: `nyxo fmt` needs a path");
                return nyx_runtime::EXIT_USAGE;
            };
            let path = PathBuf::from(target);
            run_fmt(&path)
        }
        "test" => {
            let Some(target) = args.get(1) else {
                eprintln!("error[NYX0001]: `nyxo test` needs a directory");
                return nyx_runtime::EXIT_USAGE;
            };
            let path = PathBuf::from(target);
            nyx_runtime::project::test_path(&path)
        }
        "repl" => run_repl(),
        other => {
            eprintln!("error[NYX0001]: unknown command `{}`", other);
            eprintln!("{}", USAGE);
            nyx_runtime::EXIT_USAGE
        }
    }
}

fn run_fmt(path: &std::path::Path) -> i32 {
    if path.is_dir() {
        let mut files = Vec::new();
        nyx_runtime::project::collect_source_files(path, &mut files);
        if files.is_empty() {
            eprintln!("fmt: no .nyx or .py files under {}", path.display());
            return nyx_runtime::EXIT_OK;
        }
        for file in files {
            let text = match std::fs::read_to_string(&file) {
                Ok(t) => t,
                Err(err) => {
                    eprintln!("error[NYX0001]: cannot read {}: {}", file.display(), err);
                    return nyx_runtime::EXIT_USAGE;
                }
            };
            match nyx_runtime::project::format_source(&text, &file.to_string_lossy()) {
                Ok(formatted) => {
                    if std::fs::write(&file, formatted).is_err() {
                        eprintln!("error[NYX0001]: cannot write {}", file.display());
                        return nyx_runtime::EXIT_USAGE;
                    }
                    println!("formatted {}", file.display());
                }
                Err(err) => {
                    eprintln!("error[NYX0001]: {}: {}", file.display(), err);
                    return nyx_runtime::EXIT_DIAGNOSTICS;
                }
            }
        }
        nyx_runtime::EXIT_OK
    } else if path.extension().and_then(|e| e.to_str()) == Some("nyx")
        || path.extension().and_then(|e| e.to_str()) == Some("py")
    {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(err) => {
                eprintln!("error[NYX0001]: cannot read {}: {}", path.display(), err);
                return nyx_runtime::EXIT_USAGE;
            }
        };
        match nyx_runtime::project::format_source(&text, &path.to_string_lossy()) {
            Ok(formatted) => {
                println!("{}", formatted);
                nyx_runtime::EXIT_OK
            }
            Err(err) => {
                eprintln!("error[NYX0001]: {}: {}", path.display(), err);
                nyx_runtime::EXIT_DIAGNOSTICS
            }
        }
    } else {
        eprintln!("error[NYX0001]: `nyxo fmt` needs a .nyx/.py file or a directory");
        nyx_runtime::EXIT_USAGE
    }
}

fn run_repl() -> i32 {
    use std::io::{self, BufRead, Write};
    let stdin = io::stdin();
    let mut handle = stdin.lock();
    let mut out = io::stdout();
    let mut buf = String::new();
    loop {
        print!("nyxo> ");
        let _ = out.flush();
        let mut line = String::new();
        match handle.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let line = line.trim_end_matches('\n').trim_end_matches('\r').to_string();
        if line.trim().is_empty() {
            if !buf.trim().is_empty() {
                let text = buf.trim_end().to_string();
                let exec = nyx_runtime::project::execute_source(&text, "<repl>");
                print!("{}", exec.output());
                let _ = out.flush();
                if let Some(err) = exec.error {
                    let file = nyx_frontend::SourceFile::new(
                        "<repl>".to_string(),
                        String::new(),
                        nyx_frontend::Dialect::Nyxo,
                    );
                    print!("{}", nyx_runtime::render_error(&file, &err));
                }
            }
            buf.clear();
            continue;
        }
        buf.push_str(&line);
        buf.push('\n');
    }
    if !buf.trim().is_empty() {
        let text = buf.trim_end().to_string();
        let exec = nyx_runtime::project::execute_source(&text, "<repl>");
        print!("{}", exec.output());
        if let Some(err) = exec.error {
            let file = nyx_frontend::SourceFile::new(
                "<repl>".to_string(),
                String::new(),
                nyx_frontend::Dialect::Nyxo,
            );
            print!("{}", nyx_runtime::render_error(&file, &err));
        }
    }
    nyx_runtime::EXIT_OK
}
