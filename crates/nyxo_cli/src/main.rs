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

fn main() {
    std::process::exit(run(std::env::args().skip(1).collect()));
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