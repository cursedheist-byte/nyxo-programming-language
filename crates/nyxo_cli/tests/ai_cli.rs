use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_nyxo")
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("nyxo_ai_cli_{}_{}", std::process::id(), name));
    if dir.exists() {
        let _ = std::fs::remove_dir_all(&dir);
    }
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run_in(dir: &Path, args: &[&str]) -> Output {
    Command::new(bin())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run nyxo")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).replace("\r\n", "\n")
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).replace("\r\n", "\n")
}

#[test]
fn ai_init_check_doctor_train_infer_roundtrip() {
    let dir = temp_dir("roundtrip");
    let init = run_in(&dir, &["ai", "init", "proj", "--name", "demo-ai"]);
    assert!(init.status.success(), "stderr: {}", stderr(&init));
    let text = stdout(&init);
    assert!(text.contains("created AI project `demo-ai`"), "{}", text);
    let proj = dir.join("proj");
    for rel in [
        "nyxo.json",
        "main.nyx",
        "train.nyx",
        "infer.nyx",
        "data/points.csv",
        "tests/api.nyx",
        "tests/api.expected",
        "README.md",
        ".gitignore",
    ] {
        assert!(proj.join(rel).is_file(), "missing scaffold file {}", rel);
    }
    // Refuses to overwrite an existing project.
    let again = run_in(&dir, &["ai", "init", "proj"]);
    assert!(!again.status.success());
    // Rejects path-like names.
    let bad_name = run_in(&dir, &["ai", "init", "other", "--name", "../evil"]);
    assert_eq!(
        bad_name.status.code(),
        Some(2),
        "stderr: {}",
        stderr(&bad_name)
    );

    // check: human and JSON forms, plus a failing file.
    let check = run_in(
        &dir,
        &[
            "ai",
            "check",
            "proj/main.nyx",
            "proj/train.nyx",
            "proj/infer.nyx",
        ],
    );
    assert!(check.status.success(), "stderr: {}", stderr(&check));
    let text = stdout(&check);
    assert!(
        text.contains("ok: proj/main.nyx (uses nyxo.ai)"),
        "{}",
        text
    );
    assert_eq!(text.lines().count(), 3, "{}", text);
    let check_json = run_in(&dir, &["ai", "check", "proj/main.nyx", "--json"]);
    assert!(check_json.status.success());
    let text = stdout(&check_json);
    assert!(text.starts_with('['), "{}", text);
    assert!(text.contains("\"ok\": true"), "{}", text);
    assert!(text.contains("\"nyxo_ai\": true"), "{}", text);
    std::fs::write(proj.join("broken.nyx"), "def broken(\n").unwrap();
    let bad = run_in(&dir, &["ai", "check", "proj/broken.nyx"]);
    assert!(!bad.status.success());

    // doctor: project validity with embedded AI report.
    let doctor = run_in(&dir, &["ai", "doctor", "proj", "--json"]);
    assert!(doctor.status.success(), "stderr: {}", stderr(&doctor));
    let text = stdout(&doctor);
    assert!(text.contains("\"four_line_workflow\":true"), "{}", text);
    assert!(text.contains("\"api\":\"nyxo.ai\""), "{}", text);
    assert!(text.contains("\"training_device\":\"cpu\""), "{}", text);
    assert!(text.contains("\"valid\":true"), "{}", text);
    let doctor_text = run_in(&dir, &["ai", "doctor"]);
    assert!(doctor_text.status.success());
    let text = stdout(&doctor_text);
    assert!(text.contains("ai runtime: nyxo.ai"), "{}", text);
    assert!(text.contains("ai modules:"), "{}", text);

    // The scaffolded four-line workflow runs standalone.
    let run = run_in(&proj, &["run", "main.nyx"]);
    assert!(run.status.success(), "stderr: {}", stderr(&run));
    let text = stdout(&run);
    assert!(text.contains("final loss:"), "{}", text);
    assert!(text.contains("accuracy:"), "{}", text);

    // train: entry-point call with flags, writes a checkpoint.
    let train = run_in(
        &proj,
        &[
            "ai",
            "train",
            "train.nyx",
            "--epochs",
            "4",
            "--batch-size",
            "8",
            "--lr=0.02",
            "--checkpoint",
            "model.nyxk",
        ],
    );
    assert!(train.status.success(), "stderr: {}", stderr(&train));
    let text = stdout(&train);
    assert!(text.contains("Epoch 4/4"), "{}", text);
    assert!(text.contains("final loss:"), "{}", text);
    let timing = stderr(&train);
    assert!(
        timing.contains("ai train: train.nyx completed in"),
        "{}",
        timing
    );
    assert!(proj.join("model.nyxk").is_file());

    // infer: loads the checkpoint through the runtime and prints a prediction.
    let infer = run_in(
        &proj,
        &[
            "ai",
            "infer",
            "infer.nyx",
            "--input",
            "0.1,0.2",
            "--checkpoint",
            "model.nyxk",
        ],
    );
    assert!(infer.status.success(), "stderr: {}", stderr(&infer));
    let text = stdout(&infer);
    let pred = text.trim();
    assert!(
        pred == "0" || pred == "1",
        "unexpected prediction: {:?}",
        text
    );
    let timing = stderr(&infer);
    assert!(
        timing.contains("ai infer: infer.nyx completed in"),
        "{}",
        timing
    );

    // Failing train entry points report a diagnostic and a non-zero exit.
    std::fs::write(proj.join("nofn.nyx"), "x = 1\n").unwrap();
    let nofn = run_in(&proj, &["ai", "train", "nofn.nyx", "--quiet"]);
    assert!(!nofn.status.success());
    assert!(
        stderr(&nofn).contains("defines no top-level function `train`"),
        "{}",
        stderr(&nofn)
    );
    let usage = run_in(&proj, &["ai", "train", "train.nyx", "--epochs", "0"]);
    assert_eq!(usage.status.code(), Some(2));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ai_devices_and_benchmark_commands() {
    let dir = temp_dir("devices_bench");
    let devices = run_in(&dir, &["ai", "devices"]);
    assert!(devices.status.success());
    let text = stdout(&devices);
    assert!(
        text.contains("usable training devices: cpu (best: cpu)"),
        "{}",
        text
    );
    let devices_json = run_in(&dir, &["ai", "devices", "--json"]);
    assert!(devices_json.status.success());
    let text = stdout(&devices_json);
    assert!(text.starts_with('['), "{}", text);
    assert!(text.contains("\"name\":\"cpu\""), "{}", text);
    assert!(text.contains("\"usable_for_training\":true"), "{}", text);

    let bench = run_in(&dir, &["ai", "benchmark", "--quick", "--json"]);
    assert!(bench.status.success(), "stderr: {}", stderr(&bench));
    let text = stdout(&bench);
    assert!(text.contains("\"mode\":\"quick\""), "{}", text);
    assert!(text.contains("matmul.f32.256x256"), "{}", text);
    assert!(text.contains("\"errors\":[]"), "{}", text);
    let bench_text = run_in(&dir, &["ai", "benchmark", "--quick"]);
    assert!(bench_text.status.success());
    let text = stdout(&bench_text);
    assert!(text.contains("matmul.f32.256x256"), "{}", text);
    assert!(text.contains("GFLOP/s"), "{}", text);

    let unknown = run_in(&dir, &["ai", "frobnicate"]);
    assert_eq!(unknown.status.code(), Some(2));
    assert!(
        stderr(&unknown).contains("unknown `nyxo ai` subcommand"),
        "{}",
        stderr(&unknown)
    );
    let help = run_in(&dir, &["ai", "--help"]);
    assert!(help.status.success());
    assert!(
        stdout(&help).contains("nyxo ai <subcommand>"),
        "{}",
        stdout(&help)
    );

    let _ = std::fs::remove_dir_all(&dir);
}
