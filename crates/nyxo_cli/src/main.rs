//! `nyxo` command line entry point.

use std::path::PathBuf;

const USAGE: &str = "usage: nyxo <command> [options]\n\
\n\
commands:\n\
  run <file>        parse and execute a .nyx or .py file\n\
  profile <file>    run a file and print tier/JIT profile stats on stderr\n\
  check <file>      parse a file and report diagnostics\n\
  coverage <file>   report whole-program UIR lowering, AOT backend and source coverage\n\
  strategy <file>   show the unified UIR execution plan (and optionally run it)\n\
                    options: --override auto|interpreter|jit|tensor|gpu|aot,\n\
                    --run, --json, --specialize, --hot N, --no-native, -o PATH\n\
  build <path>      check every .nyx/.py file under a directory (or one file)\n\
  build --aot <file>  compile a program to a standalone native executable\n\
  fmt <path>        print formatted source for a file, or rewrite files under a directory\n\
  test <dir>        run recorded corpus cases under a directory\n\
  new <dir>         create a project scaffold (nyxo.json, main.nyx, tests, README)\n\
  doctor [path]     report tool/CPU/GPU/AOT environment and validate a project or bundle\n\
  deploy <path>     build a deployment bundle (app/, launchers, SHA-256 manifest)\n\
  verify <dir>      verify a deployment bundle manifest, sizes and SHA-256 checksums\n\
  ai <cmd>          AI workflow: init, check, devices, doctor, benchmark, train, infer\n\
  repl              interactive read-eval loop over stdin\n\
  version           print the tool version\n\
\n\
options:\n\
  -h, --help        show this help\n\
  --version         print the tool version\n\
  --tier <0-3>      execution tier ceiling for `run`/`profile`: 0 tree-walking\n\
                    interpreter, 1 bytecode VM, 2 VM + specialization,\n\
                    3 VM + specialization + native JIT (default 3)\n\
  --no-jit          disable Tier 3 native compilation (same as --tier 2)\n\
  --json            with `profile` (stderr) or `doctor` (stdout), print JSON\n\
  --cache-limit N   with `profile`, set the JIT code-cache byte budget\n\
  --aot             with `build`, compile to a native executable; with `deploy`,\n\
                    also compile the entry to a native executable\n\
  -o, --output PATH with `build --aot`, the executable path; with `deploy`,\n\
                    the bundle output directory (default dist/<name>)\n\
  --name NAME       with `new`/`deploy`, override the project/bundle name";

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
        "profile" => {
            let mut tier: u8 = 3;
            let mut target: Option<String> = None;
            let mut json = false;
            let mut cache_limit: Option<usize> = None;
            let mut i = 1;
            while i < args.len() {
                let a = &args[i];
                if a == "--no-jit" {
                    tier = tier.min(2);
                } else if a == "--json" {
                    json = true;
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
                } else if a == "--cache-limit" {
                    i += 1;
                    match args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                        Some(n) if n >= 4096 => cache_limit = Some(n),
                        _ => {
                            eprintln!(
                                "error[NYX0001]: `--cache-limit` expects a byte count >= 4096"
                            );
                            return nyx_runtime::EXIT_USAGE;
                        }
                    }
                } else if let Some(rest) = a.strip_prefix("--cache-limit=") {
                    match rest.parse::<usize>() {
                        Ok(n) if n >= 4096 => cache_limit = Some(n),
                        _ => {
                            eprintln!(
                                "error[NYX0001]: `--cache-limit` expects a byte count >= 4096"
                            );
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
                eprintln!("error[NYX0001]: `nyxo profile` needs a file");
                return nyx_runtime::EXIT_USAGE;
            };
            nyx_runtime::set_tier(tier);
            if let Some(limit) = cache_limit {
                nyx_runtime::jit::set_code_cache_limit(limit);
            }
            nyx_runtime::jit::reset_stats();
            let code = nyx_runtime::run_file(&PathBuf::from(target));
            print_profile(tier, json);
            code
        }
        "coverage" => cmd_coverage(&args),
        "strategy" => cmd_strategy(&args),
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
        "new" => cmd_new(&args),
        "doctor" => cmd_doctor(&args),
        "deploy" => cmd_deploy(&args),
        "verify" => cmd_verify(&args),
        "ai" => cmd_ai(&args),
        "repl" => run_repl(),
        other => {
            eprintln!("error[NYX0001]: unknown command `{}`", other);
            eprintln!("{}", USAGE);
            nyx_runtime::EXIT_USAGE
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn cmd_coverage(args: &[String]) -> i32 {
    let mut json = false;
    let mut target: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        if a == "--json" {
            json = true;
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
        eprintln!("error[NYX0001]: `nyxo coverage` needs a file");
        return nyx_runtime::EXIT_USAGE;
    };
    let file = match nyx_runtime::load(&PathBuf::from(target)) {
        Ok(f) => f,
        Err(msg) => {
            eprintln!("error[NYX0001]: {}", msg);
            return nyx_runtime::EXIT_USAGE;
        }
    };
    let report = nyx_runtime::unified::coverage_report(&file);
    if json {
        println!("{}", nyx_runtime::unified::coverage_json(&report));
    } else {
        print!("{}", report.explain());
    }
    nyx_runtime::EXIT_OK
}

fn cmd_strategy(args: &[String]) -> i32 {
    use nyx_runtime::unified;
    let mut json = false;
    let mut run = false;
    let mut specialize = false;
    let mut native = true;
    let mut hot: u64 = 16;
    let mut override_name: Option<String> = None;
    let mut output: Option<PathBuf> = None;
    let mut target: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        if a == "--json" {
            json = true;
        } else if a == "--run" {
            run = true;
        } else if a == "--specialize" {
            specialize = true;
        } else if a == "--no-native" {
            native = false;
        } else if a == "--override" || a == "--strategy" || a == "--backend" {
            i += 1;
            match args.get(i) {
                Some(v) => override_name = Some(v.clone()),
                None => {
                    eprintln!("error[NYX0001]: `{}` needs a strategy name", a);
                    return nyx_runtime::EXIT_USAGE;
                }
            }
        } else if let Some(rest) = a
            .strip_prefix("--override=")
            .or_else(|| a.strip_prefix("--strategy="))
            .or_else(|| a.strip_prefix("--backend="))
        {
            override_name = Some(rest.to_string());
        } else if a == "--hot" {
            i += 1;
            match args.get(i).and_then(|s| s.parse::<u64>().ok()) {
                Some(n) if n >= 1 => hot = n,
                _ => {
                    eprintln!("error[NYX0001]: `--hot` expects an integer >= 1");
                    return nyx_runtime::EXIT_USAGE;
                }
            }
        } else if let Some(rest) = a.strip_prefix("--hot=") {
            match rest.parse::<u64>() {
                Ok(n) if n >= 1 => hot = n,
                _ => {
                    eprintln!("error[NYX0001]: `--hot` expects an integer >= 1");
                    return nyx_runtime::EXIT_USAGE;
                }
            }
        } else if a == "-o" || a == "--output" {
            i += 1;
            match args.get(i) {
                Some(v) => output = Some(PathBuf::from(v)),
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
        eprintln!("error[NYX0001]: `nyxo strategy` needs a file");
        return nyx_runtime::EXIT_USAGE;
    };
    let name = override_name
        .or_else(|| std::env::var("NYXO_STRATEGY").ok())
        .unwrap_or_else(|| "auto".to_string());
    let preferred = match unified::parse_strategy_override(&name) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error[NYX0001]: {}", e);
            return nyx_runtime::EXIT_USAGE;
        }
    };
    let file = match nyx_runtime::load(&PathBuf::from(target)) {
        Ok(f) => f,
        Err(msg) => {
            eprintln!("error[NYX0001]: {}", msg);
            return nyx_runtime::EXIT_USAGE;
        }
    };
    if run {
        let outcome = match unified::run_with_strategy(
            &file,
            preferred,
            hot,
            specialize,
            native,
            output.as_deref(),
        ) {
            Ok(o) => o,
            Err(msg) => {
                eprintln!("error[NYX0001]: {}", msg);
                return nyx_runtime::EXIT_DIAGNOSTICS;
            }
        };
        if json {
            println!("{}", unified::outcome_json(&outcome));
        } else {
            print!("{}", outcome.plan.explain());
            println!(
                "run: entry={} strategy={} decision={}{} value={} steps={}",
                outcome.entry,
                outcome.actual_strategy,
                outcome.decision,
                if outcome.decision_detail.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", outcome.decision_detail)
                },
                outcome.value,
                outcome.steps
            );
            for n in &outcome.notes {
                println!("  note: {}", n);
            }
            if !outcome.runtime_output.is_empty() {
                println!("--- output ---");
                println!("{}", outcome.runtime_output);
                println!("--- end output ---");
            }
            if let Some(out) = &outcome.aot_output {
                print!("{}", out);
            }
        }
        if let Some(code) = outcome.aot_exit_code {
            if code != 0 {
                return nyx_runtime::EXIT_DIAGNOSTICS;
            }
        }
        nyx_runtime::EXIT_OK
    } else {
        let plan = match unified::strategy_plan(&file, preferred, hot, specialize) {
            Ok(p) => p,
            Err(msg) => {
                eprintln!("error[NYX0001]: {}", msg);
                return nyx_runtime::EXIT_DIAGNOSTICS;
            }
        };
        if json {
            println!("{}", unified::plan_json(&plan));
        } else {
            print!("{}", plan.explain());
        }
        nyx_runtime::EXIT_OK
    }
}

fn print_profile(tier: u8, json: bool) {
    let s = nyx_runtime::jit::stats();
    if json {
        let funcs: Vec<String> = s
            .functions
            .iter()
            .map(|f| {
                format!(
                    "{{\"name\":\"{}\",\"code_bytes\":{},\"executions\":{},\"bailouts\":{},\"cooldowns\":{}}}",
                    json_escape(&f.name),
                    f.code_bytes,
                    f.executions,
                    f.bailouts,
                    f.cooldowns
                )
            })
            .collect();
        eprintln!(
            "{{\"tier\":{},\"jit\":{{\"enabled\":{},\"compiled\":{},\"compile_failures\":{},\"executions\":{},\"bailouts\":{},\"cooldowns\":{},\"recursion_errors\":{},\"evictions\":{},\"cache_bytes\":{},\"cache_entries\":{},\"cache_limit\":{},\"functions\":[{}]}}}}",
            tier,
            s.enabled,
            s.compiled,
            s.compile_failures,
            s.executions,
            s.bailouts,
            s.cooldowns,
            s.recursion_errors,
            s.evictions,
            s.cache_bytes,
            s.cache_entries,
            s.cache_limit,
            funcs.join(",")
        );
    } else {
        eprintln!(
            "profile: tier={} jit={} compiled={} compile_failures={} executions={} bailouts={} cooldowns={} recursion_errors={} evictions={} cache_entries={} cache_bytes={} cache_limit={}",
            tier,
            if s.enabled { "on" } else { "off" },
            s.compiled,
            s.compile_failures,
            s.executions,
            s.bailouts,
            s.cooldowns,
            s.recursion_errors,
            s.evictions,
            s.cache_entries,
            s.cache_bytes,
            s.cache_limit
        );
        for f in &s.functions {
            eprintln!(
                "profile: fn {} code_bytes={} executions={} bailouts={} cooldowns={}",
                f.name, f.code_bytes, f.executions, f.bailouts, f.cooldowns
            );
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

fn cmd_new(args: &[String]) -> i32 {
    let mut name: Option<String> = None;
    let mut dir: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        if a == "--name" {
            i += 1;
            match args.get(i) {
                Some(n) => name = Some(n.clone()),
                None => {
                    eprintln!("error[NYX0001]: `--name` needs a value");
                    return nyx_runtime::EXIT_USAGE;
                }
            }
        } else if let Some(rest) = a.strip_prefix("--name=") {
            name = Some(rest.to_string());
        } else if a.starts_with("--") {
            eprintln!("error[NYX0001]: unknown option `{}`", a);
            return nyx_runtime::EXIT_USAGE;
        } else if dir.is_none() {
            dir = Some(a.clone());
        } else {
            eprintln!("error[NYX0001]: unexpected argument `{}`", a);
            return nyx_runtime::EXIT_USAGE;
        }
        i += 1;
    }
    let Some(dir) = dir else {
        eprintln!("error[NYX0001]: `nyxo new` needs a directory");
        return nyx_runtime::EXIT_USAGE;
    };
    match nyx_runtime::tooling::scaffold_project(&PathBuf::from(&dir), name.as_deref()) {
        Ok(r) => {
            println!("created project `{}` in {}", r.name, r.dir.display());
            for f in &r.files {
                println!("  {}", f);
            }
            nyx_runtime::EXIT_OK
        }
        Err(e) => {
            eprintln!("error[NYX0001]: {}", e);
            if e.contains("invalid name") {
                nyx_runtime::EXIT_USAGE
            } else {
                nyx_runtime::EXIT_DIAGNOSTICS
            }
        }
    }
}

fn cmd_doctor(args: &[String]) -> i32 {
    let mut json = false;
    let mut target: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        if a == "--json" {
            json = true;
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
    let target_path = target.as_deref().map(PathBuf::from);
    let (report, ok) = nyx_runtime::tooling::doctor_report(target_path.as_deref());
    if json {
        println!("{}", report.stringify());
    } else {
        print!("{}", nyx_runtime::tooling::doctor_text(&report));
    }
    if ok {
        nyx_runtime::EXIT_OK
    } else {
        nyx_runtime::EXIT_DIAGNOSTICS
    }
}

fn cmd_deploy(args: &[String]) -> i32 {
    let mut aot = false;
    let mut out: Option<PathBuf> = None;
    let mut name: Option<String> = None;
    let mut target: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        if a == "--aot" {
            aot = true;
        } else if a == "-o" || a == "--output" {
            i += 1;
            match args.get(i) {
                Some(o) => out = Some(PathBuf::from(o)),
                None => {
                    eprintln!("error[NYX0001]: `{}` needs a path", a);
                    return nyx_runtime::EXIT_USAGE;
                }
            }
        } else if let Some(rest) = a.strip_prefix("--output=") {
            out = Some(PathBuf::from(rest));
        } else if a == "--name" {
            i += 1;
            match args.get(i) {
                Some(n) => name = Some(n.clone()),
                None => {
                    eprintln!("error[NYX0001]: `--name` needs a value");
                    return nyx_runtime::EXIT_USAGE;
                }
            }
        } else if let Some(rest) = a.strip_prefix("--name=") {
            name = Some(rest.to_string());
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
        eprintln!("error[NYX0001]: `nyxo deploy` needs a source file or project directory");
        return nyx_runtime::EXIT_USAGE;
    };
    match nyx_runtime::tooling::deploy_bundle(
        &PathBuf::from(&target),
        out.as_deref(),
        name.as_deref(),
        aot,
    ) {
        Ok(r) => {
            let total: u64 = r.files.iter().map(|f| f.bytes).sum();
            println!(
                "deploy: wrote bundle `{}` to {}",
                r.name,
                r.output.display()
            );
            println!("  entry: {} (aot={})", r.entry, r.aot);
            println!("  files: {}, bytes: {}", r.files.len(), total);
            if let Some(exe) = &r.executable {
                println!("  executable: {} ({} bytes)", exe.path, exe.bytes);
            }
            println!("  manifest: {}", r.manifest.display());
            println!("  launchers: run.cmd, run.sh");
            nyx_runtime::EXIT_OK
        }
        Err(e) => {
            eprintln!("error[NYX0001]: {}", e);
            if e.contains("invalid name") {
                nyx_runtime::EXIT_USAGE
            } else {
                nyx_runtime::EXIT_DIAGNOSTICS
            }
        }
    }
}

fn cmd_verify(args: &[String]) -> i32 {
    let Some(target) = args.get(1) else {
        eprintln!("error[NYX0001]: `nyxo verify` needs a bundle directory");
        return nyx_runtime::EXIT_USAGE;
    };
    if let Some(extra) = args.get(2) {
        eprintln!("error[NYX0001]: unexpected argument `{}`", extra);
        return nyx_runtime::EXIT_USAGE;
    }
    match nyx_runtime::tooling::verify_bundle(&PathBuf::from(target)) {
        Ok(r) => {
            println!(
                "verify: ok `{}`: {} files, {} bytes (entry {}, aot={}{})",
                r.name,
                r.files_checked,
                r.bytes_total,
                r.entry,
                r.aot,
                if r.executable_checked {
                    ", executable checked"
                } else {
                    ""
                }
            );
            nyx_runtime::EXIT_OK
        }
        Err(e) => {
            eprintln!("error[NYX0001]: {}", e);
            nyx_runtime::EXIT_DIAGNOSTICS
        }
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
        let line = line
            .trim_end_matches('\n')
            .trim_end_matches('\r')
            .to_string();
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

// ---------------------------------------------------------------------------
// `nyxo ai ...`
// ---------------------------------------------------------------------------

const AI_USAGE: &str = "usage: nyxo ai <subcommand> [options]\n\
\n\
subcommands:\n\
  init [dir]              create an AI project (four-line workflow, data, train/infer entries)\n\
  check <file>...         parse AI source files and report diagnostics\n\
  devices                 list detected devices and which ones can run tensor/training work\n\
  doctor [path]           environment + nyxo.ai diagnostics, optionally validate a project\n\
  benchmark               run the native nyxo.ai benchmark suite\n\
  train <file>            run a file's top-level `train(...)` entry point\n\
  infer <file>            run a file's top-level `infer(...)` entry point and print its result\n\
\n\
options:\n\
  --json                  with `check`, `devices`, `doctor`, `benchmark`: print JSON\n\
  --quick                 with `benchmark`: 5 timed reps per row (full: 30 reps + 512x512 matmul)\n\
  --name NAME             with `init`: project name\n\
  train options: --epochs N  --batch-size N  --lr F  --checkpoint PATH  --resume PATH  --quiet\n\
  infer options: --input TEXT  --checkpoint PATH  --max-new-tokens N  --temperature F\n\
                 --top-k N  --top-p F  --seed N  --quiet\n\
\n\
`--flag=value` is accepted as well as `--flag value`.";

fn cmd_ai(args: &[String]) -> i32 {
    let Some(sub) = args.get(1).map(|s| s.as_str()) else {
        eprintln!("{}", AI_USAGE);
        return nyx_runtime::EXIT_USAGE;
    };
    // Expand `--flag=value` into `--flag value` once for every subcommand.
    let mut rest: Vec<String> = Vec::new();
    for a in &args[2..] {
        if a.starts_with("--") {
            if let Some((k, v)) = a.split_once('=') {
                rest.push(k.to_string());
                rest.push(v.to_string());
                continue;
            }
        }
        rest.push(a.clone());
    }
    match sub {
        "-h" | "--help" | "help" => {
            println!("{}", AI_USAGE);
            nyx_runtime::EXIT_OK
        }
        "init" => ai_init(&rest),
        "check" => ai_check(&rest),
        "devices" => ai_devices(&rest),
        "doctor" => ai_doctor(&rest),
        "benchmark" | "bench" => ai_benchmark(&rest),
        "train" => ai_train(&rest),
        "infer" => ai_infer(&rest),
        other => {
            eprintln!("error[NYX0001]: unknown `nyxo ai` subcommand `{}`", other);
            eprintln!("{}", AI_USAGE);
            nyx_runtime::EXIT_USAGE
        }
    }
}

fn ai_init(rest: &[String]) -> i32 {
    let mut name: Option<String> = None;
    let mut dir: Option<String> = None;
    let mut i = 0;
    while i < rest.len() {
        let a = &rest[i];
        if a == "--name" {
            i += 1;
            match rest.get(i) {
                Some(n) => name = Some(n.clone()),
                None => {
                    eprintln!("error[NYX0001]: `--name` needs a value");
                    return nyx_runtime::EXIT_USAGE;
                }
            }
        } else if a == "-h" || a == "--help" {
            println!("{}", AI_USAGE);
            return nyx_runtime::EXIT_OK;
        } else if a.starts_with("--") {
            eprintln!("error[NYX0001]: unknown option `{}`", a);
            return nyx_runtime::EXIT_USAGE;
        } else if dir.is_none() {
            dir = Some(a.clone());
        } else {
            eprintln!("error[NYX0001]: unexpected argument `{}`", a);
            return nyx_runtime::EXIT_USAGE;
        }
        i += 1;
    }
    let Some(dir) = dir else {
        eprintln!("error[NYX0001]: `nyxo ai init` needs a directory");
        return nyx_runtime::EXIT_USAGE;
    };
    match nyx_runtime::tooling::ai_scaffold(&PathBuf::from(&dir), name.as_deref()) {
        Ok(r) => {
            println!("created AI project `{}` in {}", r.name, r.dir.display());
            for f in &r.files {
                println!("  {}", f);
            }
            nyx_runtime::EXIT_OK
        }
        Err(e) => {
            eprintln!("error[NYX0001]: {}", e);
            if e.contains("invalid name") {
                nyx_runtime::EXIT_USAGE
            } else {
                nyx_runtime::EXIT_DIAGNOSTICS
            }
        }
    }
}

fn ai_check(rest: &[String]) -> i32 {
    let mut json = false;
    let mut files: Vec<String> = Vec::new();
    for a in rest {
        if a == "--json" {
            json = true;
        } else if a == "-h" || a == "--help" {
            println!("{}", AI_USAGE);
            return nyx_runtime::EXIT_OK;
        } else if a.starts_with("--") {
            eprintln!("error[NYX0001]: unknown option `{}`", a);
            return nyx_runtime::EXIT_USAGE;
        } else {
            files.push(a.clone());
        }
    }
    if files.is_empty() {
        eprintln!("error[NYX0001]: `nyxo ai check` needs at least one file");
        return nyx_runtime::EXIT_USAGE;
    }
    let mut ok_all = true;
    let mut json_parts: Vec<String> = Vec::new();
    for f in &files {
        let path = PathBuf::from(f);
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let uses_ai = text.contains("nyxo.ai");
        let clean = nyx_runtime::check_file(&path);
        if !clean {
            ok_all = false;
        }
        if json {
            json_parts.push(format!(
                "{{\"path\": \"{}\", \"ok\": {}, \"nyxo_ai\": {}}}",
                json_escape(f),
                clean,
                uses_ai
            ));
        } else if clean {
            println!(
                "ok: {} ({})",
                f,
                if uses_ai {
                    "uses nyxo.ai"
                } else {
                    "no nyxo.ai import"
                }
            );
        }
    }
    if json {
        println!("[{}]", json_parts.join(", "));
    }
    if ok_all {
        nyx_runtime::EXIT_OK
    } else {
        nyx_runtime::EXIT_DIAGNOSTICS
    }
}

fn ai_devices(rest: &[String]) -> i32 {
    let mut json = false;
    for a in rest {
        if a == "--json" {
            json = true;
        } else if a == "-h" || a == "--help" {
            println!("{}", AI_USAGE);
            return nyx_runtime::EXIT_OK;
        } else {
            eprintln!("error[NYX0001]: unknown option `{}`", a);
            return nyx_runtime::EXIT_USAGE;
        }
    }
    if json {
        println!(
            "{}",
            nyx_runtime::ai::nyxo::device::devices_json().stringify()
        );
    } else {
        print!("{}", nyx_runtime::ai::nyxo::device::devices_text());
    }
    nyx_runtime::EXIT_OK
}

fn ai_doctor(rest: &[String]) -> i32 {
    let mut json = false;
    let mut target: Option<String> = None;
    for a in rest {
        if a == "--json" {
            json = true;
        } else if a == "-h" || a == "--help" {
            println!("{}", AI_USAGE);
            return nyx_runtime::EXIT_OK;
        } else if a.starts_with("--") {
            eprintln!("error[NYX0001]: unknown option `{}`", a);
            return nyx_runtime::EXIT_USAGE;
        } else if target.is_none() {
            target = Some(a.clone());
        } else {
            eprintln!("error[NYX0001]: unexpected argument `{}`", a);
            return nyx_runtime::EXIT_USAGE;
        }
    }
    let target_path = target.as_deref().map(PathBuf::from);
    let (report, ok) = nyx_runtime::tooling::ai_doctor_report(target_path.as_deref());
    if json {
        println!("{}", report.stringify());
    } else {
        print!("{}", nyx_runtime::tooling::ai_doctor_text(&report));
    }
    if ok {
        nyx_runtime::EXIT_OK
    } else {
        nyx_runtime::EXIT_DIAGNOSTICS
    }
}

fn ai_benchmark(rest: &[String]) -> i32 {
    let mut json = false;
    let mut quick = false;
    for a in rest {
        if a == "--json" {
            json = true;
        } else if a == "--quick" {
            quick = true;
        } else if a == "-h" || a == "--help" {
            println!("{}", AI_USAGE);
            return nyx_runtime::EXIT_OK;
        } else {
            eprintln!("error[NYX0001]: unknown option `{}`", a);
            return nyx_runtime::EXIT_USAGE;
        }
    }
    let report = nyx_runtime::tooling::ai_benchmark_report(quick);
    if json {
        println!("{}", report.stringify());
    } else {
        print!("{}", nyx_runtime::tooling::ai_benchmark_text(&report));
    }
    nyx_runtime::EXIT_OK
}

fn ai_next_value(rest: &[String], i: &mut usize, flag: &str) -> Result<String, i32> {
    *i += 1;
    match rest.get(*i) {
        Some(v) => Ok(v.clone()),
        None => {
            eprintln!("error[NYX0001]: `{}` needs a value", flag);
            Err(nyx_runtime::EXIT_USAGE)
        }
    }
}

fn ai_train(rest: &[String]) -> i32 {
    let mut target: Option<String> = None;
    let mut kwargs: Vec<(String, nyx_runtime::Value)> = Vec::new();
    let mut quiet = false;
    let mut i = 0;
    while i < rest.len() {
        let a = &rest[i];
        match a.as_str() {
            "-h" | "--help" => {
                println!("{}", AI_USAGE);
                return nyx_runtime::EXIT_OK;
            }
            "--epochs" | "--batch-size" => {
                let v = match ai_next_value(rest, &mut i, a) {
                    Ok(v) => v,
                    Err(c) => return c,
                };
                match v.parse::<i64>() {
                    Ok(n) if n > 0 => kwargs.push((
                        if a == "--epochs" {
                            "epochs"
                        } else {
                            "batch_size"
                        }
                        .to_string(),
                        nyx_runtime::Value::Int(n),
                    )),
                    _ => {
                        eprintln!(
                            "error[NYX0001]: `{}` expects a positive integer, got `{}`",
                            a, v
                        );
                        return nyx_runtime::EXIT_USAGE;
                    }
                }
            }
            "--lr" => {
                let v = match ai_next_value(rest, &mut i, a) {
                    Ok(v) => v,
                    Err(c) => return c,
                };
                match v.parse::<f64>() {
                    Ok(x) if x > 0.0 && x.is_finite() => {
                        kwargs.push(("lr".to_string(), nyx_runtime::Value::Float(x)))
                    }
                    _ => {
                        eprintln!(
                            "error[NYX0001]: `--lr` expects a positive number, got `{}`",
                            v
                        );
                        return nyx_runtime::EXIT_USAGE;
                    }
                }
            }
            "--checkpoint" | "--resume" => {
                let v = match ai_next_value(rest, &mut i, a) {
                    Ok(v) => v,
                    Err(c) => return c,
                };
                kwargs.push((
                    if a == "--checkpoint" {
                        "checkpoint"
                    } else {
                        "resume"
                    }
                    .to_string(),
                    nyx_runtime::Value::str(&v),
                ));
            }
            "--quiet" => {
                quiet = true;
                kwargs.push(("quiet".to_string(), nyx_runtime::Value::Bool(true)));
            }
            other if other.starts_with("--") => {
                eprintln!("error[NYX0001]: unknown option `{}`", other);
                return nyx_runtime::EXIT_USAGE;
            }
            other => {
                if target.is_none() {
                    target = Some(other.to_string());
                } else {
                    eprintln!("error[NYX0001]: unexpected argument `{}`", other);
                    return nyx_runtime::EXIT_USAGE;
                }
            }
        }
        i += 1;
    }
    let Some(target) = target else {
        eprintln!("error[NYX0001]: `nyxo ai train` needs a file");
        return nyx_runtime::EXIT_USAGE;
    };
    nyx_runtime::set_tier(3);
    let start = std::time::Instant::now();
    let code =
        nyx_runtime::run_file_call(&PathBuf::from(&target), "train", Vec::new(), kwargs, false);
    if !quiet {
        let secs = start.elapsed().as_secs_f64();
        if code == nyx_runtime::EXIT_OK {
            eprintln!("ai train: {} completed in {:.3}s", target, secs);
        } else {
            eprintln!(
                "ai train: {} failed (exit {}) after {:.3}s",
                target, code, secs
            );
        }
    }
    code
}

fn ai_infer(rest: &[String]) -> i32 {
    let mut target: Option<String> = None;
    let mut kwargs: Vec<(String, nyx_runtime::Value)> = Vec::new();
    let mut quiet = false;
    let mut i = 0;
    while i < rest.len() {
        let a = &rest[i];
        match a.as_str() {
            "-h" | "--help" => {
                println!("{}", AI_USAGE);
                return nyx_runtime::EXIT_OK;
            }
            "--input" | "--checkpoint" => {
                let v = match ai_next_value(rest, &mut i, a) {
                    Ok(v) => v,
                    Err(c) => return c,
                };
                kwargs.push((
                    if a == "--input" {
                        "input"
                    } else {
                        "checkpoint"
                    }
                    .to_string(),
                    nyx_runtime::Value::str(&v),
                ));
            }
            "--max-new-tokens" | "--top-k" | "--seed" => {
                let v = match ai_next_value(rest, &mut i, a) {
                    Ok(v) => v,
                    Err(c) => return c,
                };
                let name = match a.as_str() {
                    "--max-new-tokens" => "max_new_tokens",
                    "--top-k" => "top_k",
                    _ => "seed",
                };
                match v.parse::<i64>() {
                    Ok(n) if n >= 0 => kwargs.push((name.to_string(), nyx_runtime::Value::Int(n))),
                    _ => {
                        eprintln!(
                            "error[NYX0001]: `{}` expects a non-negative integer, got `{}`",
                            a, v
                        );
                        return nyx_runtime::EXIT_USAGE;
                    }
                }
            }
            "--temperature" | "--top-p" => {
                let v = match ai_next_value(rest, &mut i, a) {
                    Ok(v) => v,
                    Err(c) => return c,
                };
                let name = if a == "--temperature" {
                    "temperature"
                } else {
                    "top_p"
                };
                match v.parse::<f64>() {
                    Ok(x) if x >= 0.0 && x.is_finite() => {
                        kwargs.push((name.to_string(), nyx_runtime::Value::Float(x)))
                    }
                    _ => {
                        eprintln!(
                            "error[NYX0001]: `{}` expects a non-negative number, got `{}`",
                            a, v
                        );
                        return nyx_runtime::EXIT_USAGE;
                    }
                }
            }
            "--quiet" => {
                quiet = true;
            }
            other if other.starts_with("--") => {
                eprintln!("error[NYX0001]: unknown option `{}`", other);
                return nyx_runtime::EXIT_USAGE;
            }
            other => {
                if target.is_none() {
                    target = Some(other.to_string());
                } else {
                    eprintln!("error[NYX0001]: unexpected argument `{}`", other);
                    return nyx_runtime::EXIT_USAGE;
                }
            }
        }
        i += 1;
    }
    let Some(target) = target else {
        eprintln!("error[NYX0001]: `nyxo ai infer` needs a file");
        return nyx_runtime::EXIT_USAGE;
    };
    nyx_runtime::set_tier(3);
    let start = std::time::Instant::now();
    let code =
        nyx_runtime::run_file_call(&PathBuf::from(&target), "infer", Vec::new(), kwargs, true);
    if !quiet {
        let secs = start.elapsed().as_secs_f64();
        if code == nyx_runtime::EXIT_OK {
            eprintln!("ai infer: {} completed in {:.3}s", target, secs);
        } else {
            eprintln!(
                "ai infer: {} failed (exit {}) after {:.3}s",
                target, code, secs
            );
        }
    }
    code
}
