use std::process::Command;

fn temp_program(name: &str, body: &str) -> std::path::PathBuf {
    let path =
        std::env::temp_dir().join(format!("nyxo_profile_{}_{}.nyx", std::process::id(), name));
    std::fs::write(&path, body).expect("write temporary program");
    path
}

const HOT: &str = "def f(n):\n    s = 0\n    for i in range(n):\n        s += i\n    return s\nfor k in range(100):\n    f(10)\nprint(f(100))\n";

#[test]
fn profile_command_reports_hot_function_and_json() {
    let path = temp_program("hot", HOT);
    let bin = env!("CARGO_BIN_EXE_nyxo");

    let out = Command::new(bin)
        .arg("profile")
        .arg(&path)
        .output()
        .expect("run nyxo profile");
    assert!(out.status.success(), "profile failed: {:?}", out.status);
    assert_eq!(String::from_utf8_lossy(&out.stdout), "4950\n");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("profile: tier=3 jit=on compiled=1"), "{}", err);
    assert!(err.contains("compiled=1"), "{}", err);
    assert!(err.contains("profile: fn f code_bytes="), "{}", err);
    assert!(
        err.contains("executions=") && err.contains("bailouts=0"),
        "{}",
        err
    );

    let out = Command::new(bin)
        .arg("profile")
        .arg("--json")
        .arg(&path)
        .output()
        .expect("run nyxo profile --json");
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "4950\n");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.starts_with("{\"tier\":3,\"jit\":{"), "{}", err);
    assert!(err.contains("\"enabled\":true"), "{}", err);
    assert!(err.contains("\"compiled\":1"), "{}", err);
    assert!(err.contains("\"functions\":[{\"name\":\"f\""), "{}", err);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn profile_tier_two_reports_jit_disabled() {
    let path = temp_program("tier2", HOT);
    let bin = env!("CARGO_BIN_EXE_nyxo");
    let out = Command::new(bin)
        .arg("profile")
        .arg("--tier")
        .arg("2")
        .arg(&path)
        .output()
        .expect("run nyxo profile --tier 2");
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "4950\n");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("profile: tier=2 jit=off compiled=0"),
        "{}",
        err
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn profile_rejects_unknown_options() {
    let bin = env!("CARGO_BIN_EXE_nyxo");
    let out = Command::new(bin)
        .arg("profile")
        .arg("--nope")
        .arg("missing.nyx")
        .output()
        .expect("run nyxo profile --nope");
    assert_eq!(out.status.code(), Some(2));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("unknown option `--nope`"), "{}", err);
}
