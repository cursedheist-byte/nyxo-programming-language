//! End-to-end tests for the `nyxo coverage` and `nyxo strategy` commands.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_nyxo")
}

fn temp_dir(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("nyxo_unified_cli_{}_{}", std::process::id(), name));
    if dir.exists() {
        let _ = std::fs::remove_dir_all(&dir);
    }
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run(args: &[&str]) -> Output {
    Command::new(bin()).args(args).output().expect("run nyxo")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).replace("\r\n", "\n")
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).replace("\r\n", "\n")
}

fn write(dir: &Path, name: &str, src: &str) -> String {
    let p = dir.join(name);
    std::fs::write(&p, src).expect("write source");
    p.display().to_string()
}

const AOT_PROGRAM: &str =
    "s = 0\nfor i in range(100):\n    s = s + i\nprint(s)\nprint(2.5)\nprint(1.25 + 2.25)\n";

const BIGINT_PROGRAM: &str =
    "def fact(n):\n    r = 1\n    for i in range(1, n + 1):\n        r = r * i\n    return r\nprint(fact(30))\n";

#[test]
fn coverage_reports_lowered_uir_and_native_aot_for_scalar_program() {
    let dir = temp_dir("coverage_ok");
    let path = write(&dir, "ok.nyx", AOT_PROGRAM);
    let out = run(&["coverage", &path, "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("\"uir_lowered\":true"), "{}", text);
    assert!(text.contains("\"aot_supported\":true"), "{}", text);
    assert!(text.contains("\"source_coverage_percent\":100"), "{}", text);
    assert!(text.contains("\"aot_instructions\":"), "{}", text);
    assert!(text.contains("\"fallback\":\"none"), "{}", text);

    let human = run(&["coverage", &path]);
    assert!(human.status.success());
    let h = stdout(&human);
    assert!(h.contains("source coverage: 100.0% lines"), "{}", h);
    assert!(h.contains("AOT MASM x86-64: supported"), "{}", h);
}

#[test]
fn coverage_reports_explicit_fallback_for_bigint_program() {
    let dir = temp_dir("coverage_big");
    let path = write(&dir, "big.nyx", BIGINT_PROGRAM);
    let out = run(&["coverage", &path, "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("\"uir_lowered\":true"), "{}", text);
    assert!(text.contains("\"aot_supported\":false"), "{}", text);
    assert!(
        text.contains("outside the native MASM scalar subset"),
        "{}",
        text
    );
    assert!(
        text.contains("\"function_coverage_percent\":100"),
        "{}",
        text
    );
    assert!(
        text.contains("UIR interpreter is the valid fallback"),
        "{}",
        text
    );
    // The interpreter is the valid fallback: report it as such, never hide it.
    assert!(text.contains("\"jit_eligible\":false"), "{}", text);
}

#[test]
fn strategy_plan_marks_gpu_override_fallback_without_inventing_a_gpu_path() {
    let dir = temp_dir("plan_gpu");
    let path = write(&dir, "ok.nyx", AOT_PROGRAM);
    let out = run(&["strategy", &path, "--override", "gpu", "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("\"requested\":\"gpu\""), "{}", text);
    assert!(text.contains("no GPU-eligible ops"), "{}", text);
    assert!(text.contains("CPU"), "{}", text);
}

#[test]
fn strategy_run_interpreter_returns_captured_output_and_steps() {
    let dir = temp_dir("run_interp");
    let path = write(&dir, "ok.nyx", AOT_PROGRAM);
    let out = run(&[
        "strategy",
        &path,
        "--override",
        "interpreter",
        "--run",
        "--json",
    ]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.contains("\"actual_strategy\":\"interpreter\""),
        "{}",
        text
    );
    assert!(
        text.contains("\"runtime_output\":\"4950\\n2.5\\n3.5\""),
        "{}",
        text
    );
    assert!(!text.contains("\"steps\":0"), "{}", text);
}

#[test]
fn strategy_run_jit_falls_back_to_interpreter_when_io_prevents_jit() {
    let dir = temp_dir("run_jit_fallback");
    let path = write(&dir, "ok.nyx", AOT_PROGRAM);
    let out = run(&["strategy", &path, "--override", "jit", "--run", "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.contains("\"actual_strategy\":\"interpreter\""),
        "{}",
        text
    );
    assert!(text.contains("\"decision\":\"fallback\""), "{}", text);
    assert!(text.contains("print/builtin I/O"), "{}", text);
    assert!(
        text.contains("\"runtime_output\":\"4950\\n2.5\\n3.5\""),
        "{}",
        text
    );
}

#[test]
fn strategy_aot_run_executes_standalone_executable() {
    if !nyx_uir::asm_x64::toolchain_available() {
        eprintln!("skipping: ml64/ld not present");
        return;
    }
    let dir = temp_dir("run_aot");
    let path = write(&dir, "ok.nyx", AOT_PROGRAM);
    let exe = dir.join("ok.exe");
    let exe_s = exe.display().to_string();
    let out = run(&[
        "strategy",
        &path,
        "--override",
        "aot",
        "--run",
        "-o",
        &exe_s,
    ]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("strategy=aot-compiled"), "{}", text);
    assert!(text.contains("decision=standalone-executable"), "{}", text);
    assert!(text.contains("4950\n2.5\n3.5"), "{}", text);
    assert!(exe.exists(), "AOT executable was not kept at {}", exe_s);
    // The written executable must run on its own with identical output.
    let direct = Command::new(&exe).output().expect("run standalone exe");
    assert!(direct.status.success());
    assert_eq!(stdout(&direct), "4950\n2.5\n3.5\n");
}

#[test]
fn strategy_aot_override_for_bigint_reports_explicit_error() {
    let dir = temp_dir("aot_big");
    let path = write(&dir, "big.nyx", BIGINT_PROGRAM);
    let out = run(&["strategy", &path, "--override", "aot", "--run"]);
    assert!(
        !out.status.success(),
        "expected failure, stdout: {}",
        stdout(&out)
    );
    assert!(
        stderr(&out).contains("outside the native MASM scalar subset"),
        "stderr: {}",
        stderr(&out)
    );
}

#[test]
fn coverage_and_strategy_usage_errors_are_nonzero() {
    let a = run(&["coverage"]);
    assert_eq!(a.status.code(), Some(nyx_runtime::EXIT_USAGE));
    let b = run(&["strategy"]);
    assert_eq!(b.status.code(), Some(nyx_runtime::EXIT_USAGE));
    let dir = temp_dir("bad_override");
    let path = write(&dir, "ok.nyx", AOT_PROGRAM);
    let c = run(&["strategy", &path, "--override", "quantum"]);
    assert_eq!(c.status.code(), Some(nyx_runtime::EXIT_USAGE));
    assert!(stderr(&c).contains("unknown strategy"), "{}", stderr(&c));
    let d = run(&["strategy", "does_not_exist.nyx", "--run"]);
    assert_eq!(d.status.code(), Some(nyx_runtime::EXIT_USAGE));
}
