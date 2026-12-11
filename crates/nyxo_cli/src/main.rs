//! `nyxo` command line entry point.

use std::path::PathBuf;

const USAGE: &str = "usage: nyxo <command> [options]\n\
\n\
commands:\n\
  run <file>        parse and execute a .nyx or .py file\n\
  check <file>      parse a file and report diagnostics\n\
  version           print the tool version\n\
\n\
options:\n\
  -h, --help        show this help\n\
  --version         print the tool version";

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
            println!("nyxo {} (Tier 0 interpreter)", env!("CARGO_PKG_VERSION"));
            nyx_runtime::EXIT_OK
        }
        "run" | "check" => {
            let Some(target) = args.get(1) else {
                eprintln!("error[NYX0001]: `nyxo {}` needs a file", first);
                return nyx_runtime::EXIT_USAGE;
            };
            let path = PathBuf::from(target);
            if first == "run" {
                nyx_runtime::run_file(&path)
            } else if nyx_runtime::check_file(&path) {
                nyx_runtime::EXIT_OK
            } else {
                nyx_runtime::EXIT_DIAGNOSTICS
            }
        }
        other => {
            eprintln!("error[NYX0001]: unknown command `{}`", other);
            eprintln!("{}", USAGE);
            nyx_runtime::EXIT_USAGE
        }
    }
}
