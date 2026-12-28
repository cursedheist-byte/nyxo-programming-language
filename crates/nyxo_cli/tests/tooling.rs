use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_nyxo")
}

fn repo_example(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples")
        .join(name)
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "nyxo_tooling_cli_{}_{}",
        std::process::id(),
        name
    ));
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
fn new_scaffold_runs_tests_and_doctor() {
    let dir = temp_dir("new_scaffold");
    let out = run_in(&dir, &["new", "demo"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("created project `demo` in demo"), "{}", text);
    for rel in [
        "nyxo.json",
        "main.nyx",
        "tests/basic.nyx",
        "tests/basic.expected",
        "README.md",
        ".gitignore",
    ] {
        assert!(dir.join("demo").join(rel).is_file(), "missing {}", rel);
    }
    let manifest = std::fs::read_to_string(dir.join("demo/nyxo.json")).unwrap();
    assert!(manifest.contains("\"format\":\"nyxo.project\""), "{}", manifest);
    assert!(manifest.contains("\"name\":\"demo\""), "{}", manifest);
    assert!(manifest.contains("\"entry\":\"main.nyx\""), "{}", manifest);

    let run = run_in(&dir, &["run", "demo/main.nyx"]);
    assert!(run.status.success(), "stderr: {}", stderr(&run));
    assert_eq!(stdout(&run), "Hello, world!\nsum 1..10 = 55\n");

    let check = run_in(&dir, &["check", "demo/main.nyx"]);
    assert!(check.status.success(), "stderr: {}", stderr(&check));

    let test = run_in(&dir, &["test", "demo/tests"]);
    assert!(test.status.success(), "stderr: {}", stderr(&test));
    assert!(stdout(&test).contains("test: 1 cases, 0 failures"), "{}", stdout(&test));

    let doc = run_in(&dir, &["doctor", "--json", "demo"]);
    assert!(doc.status.success(), "stderr: {}", stderr(&doc));
    let json = stdout(&doc);
    assert!(json.starts_with("{\"status\":\"ok\",\"tool\":{"), "{}", json);
    assert!(json.contains("\"version\":\"0.1.0\""), "{}", json);
    assert!(json.contains("\"cpu\":{"), "{}", json);
    assert!(json.contains("\"opencl_gpu\":{"), "{}", json);
    assert!(json.contains("\"cuda\":{"), "{}", json);
    assert!(json.contains("\"native_aot\":{"), "{}", json);
    assert!(
        json.contains("\"project\":{\"kind\":\"project\",\"path\":\"demo\",\"valid\":true,\"name\":\"demo\",\"entry\":\"main.nyx\""),
        "{}",
        json
    );

    // Re-running `new` on a non-empty directory is refused.
    let again = run_in(&dir, &["new", "demo"]);
    assert_eq!(again.status.code(), Some(1));
    assert!(stderr(&again).contains("already exists and is not empty"), "{}", stderr(&again));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn new_name_rules_and_empty_existing_directory() {
    let dir = temp_dir("new_names");
    let empty = dir.join("empty-proj");
    std::fs::create_dir_all(&empty).unwrap();
    let out = run_in(&dir, &["new", "empty-proj", "--name", "custom_1"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("created project `custom_1` in empty-proj"));
    let manifest = std::fs::read_to_string(empty.join("nyxo.json")).unwrap();
    assert!(manifest.contains("\"name\":\"custom_1\""), "{}", manifest);

    let bad = run_in(&dir, &["new", "bad", "--name", "Bad/Name"]);
    assert_eq!(bad.status.code(), Some(2));
    assert!(stderr(&bad).contains("invalid name"), "{}", stderr(&bad));
    assert!(!dir.join("bad/nyxo.json").exists());

    let missing = run_in(&dir, &["new"]);
    assert_eq!(missing.status.code(), Some(2));
    assert!(stderr(&missing).contains("needs a directory"), "{}", stderr(&missing));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deploy_and_verify_project_bundle() {
    let dir = temp_dir("deploy_project");
    let created = run_in(&dir, &["new", "demo", "--name", "demo"]);
    assert!(created.status.success(), "stderr: {}", stderr(&created));
    let project = dir.join("demo");

    let out = run_in(&project, &["deploy", "."]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("deploy: wrote bundle `demo` to dist"), "{}", text);
    assert!(text.contains("entry: main.nyx (aot=false)"), "{}", text);
    assert!(text.contains("files: 1,"), "{}", text);
    let bundle = project.join("dist").join("demo");
    assert!(bundle.join("app").join("main.nyx").is_file());
    assert!(bundle.join("run.cmd").is_file());
    assert!(bundle.join("run.sh").is_file());
    assert!(bundle.join("nyxo-deploy.json").is_file());
    assert!(!bundle.join("app").join("tests").exists());
    assert!(!bundle.join("app").join("nyxo.json").exists());

    let manifest = std::fs::read_to_string(bundle.join("nyxo-deploy.json")).unwrap();
    assert!(manifest.contains("\"format\":\"nyxo.deploy\""), "{}", manifest);
    assert!(manifest.contains("\"aot\":false"), "{}", manifest);
    assert!(manifest.contains("\"path\":\"main.nyx\""), "{}", manifest);
    assert!(manifest.contains("\"executable\":null"), "{}", manifest);

    let cmd = std::fs::read_to_string(bundle.join("run.cmd")).unwrap();
    assert!(cmd.contains("nyxo run") && cmd.contains("app\\main.nyx"), "{}", cmd);
    let sh = std::fs::read_to_string(bundle.join("run.sh")).unwrap();
    assert!(
        sh.contains("exec nyxo run \"$(dirname \"$0\")/app/main.nyx\" \"$@\""),
        "{}",
        sh
    );

    let verify = run_in(&dir, &["verify", &bundle.to_string_lossy()]);
    assert!(verify.status.success(), "stderr: {}", stderr(&verify));
    let vtext = stdout(&verify);
    assert!(vtext.contains("verify: ok `demo`: 1 files"), "{}", vtext);
    assert!(vtext.contains("entry main.nyx, aot=false)"), "{}", vtext);

    let doc = run_in(&dir, &["doctor", "--json", &bundle.to_string_lossy()]);
    assert!(doc.status.success(), "stderr: {}", stderr(&doc));
    let json = stdout(&doc);
    assert!(json.contains("\"kind\":\"deploy_bundle\""), "{}", json);
    assert!(json.contains("\"valid\":true"), "{}", json);
    assert!(json.contains("\"files_checked\":1"), "{}", json);

    // Existing non-empty output directory is refused.
    let again = run_in(&project, &["deploy", "."]);
    assert_eq!(again.status.code(), Some(1));
    assert!(
        stderr(&again).contains("already exists and is not empty"),
        "{}",
        stderr(&again)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deploy_includes_resources_and_nested_sources_only() {
    let dir = temp_dir("deploy_resources");
    let project = dir.join("app-proj");
    let created = run_in(&dir, &["new", "app-proj"]);
    assert!(created.status.success(), "stderr: {}", stderr(&created));
    std::fs::create_dir_all(project.join("resources")).unwrap();
    std::fs::create_dir_all(project.join("lib")).unwrap();
    std::fs::write(project.join("resources/data.txt"), "payload\n").unwrap();
    std::fs::write(project.join("lib/helper.nyx"), "def two():\n    return 2\n").unwrap();
    std::fs::write(project.join(".hidden"), "skip\n").unwrap();
    std::fs::create_dir_all(project.join("dist/old")).unwrap();
    std::fs::write(project.join("dist/old/junk.txt"), "skip\n").unwrap();

    let out = run_in(&project, &["deploy", ".", "-o", "bundle"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let bundle = project.join("bundle");
    assert!(bundle.join("app/main.nyx").is_file());
    assert!(bundle.join("app/lib/helper.nyx").is_file());
    assert!(bundle.join("app/resources/data.txt").is_file());
    assert!(!bundle.join("app/.hidden").exists());
    assert!(!bundle.join("app/tests").exists());
    assert!(!bundle.join("app/README.md").exists());
    assert!(!bundle.join("app/dist").exists());
    let verify = run_in(&dir, &["verify", &bundle.to_string_lossy()]);
    assert!(verify.status.success(), "stderr: {}", stderr(&verify));
    let vtext = stdout(&verify);
    assert!(vtext.contains("verify: ok `app-proj`: 3 files"), "{}", vtext);
    let manifest = std::fs::read_to_string(bundle.join("nyxo-deploy.json")).unwrap();
    assert!(manifest.contains("\"path\":\"lib/helper.nyx\""), "{}", manifest);
    assert!(manifest.contains("\"path\":\"resources/data.txt\""), "{}", manifest);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deploy_single_file_default_output_and_verify_tamper_checks() {
    let dir = temp_dir("deploy_single");
    let src = repo_example("hello.nyx");
    let out = run_in(&dir, &["deploy", &src.to_string_lossy()]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("deploy: wrote bundle `hello` to dist"), "{}", text);
    let bundle = dir.join("dist").join("hello");
    let payload = bundle.join("app").join("hello.nyx");
    assert!(payload.is_file());

    let verify = run_in(&dir, &["verify", "dist/hello"]);
    assert!(verify.status.success(), "stderr: {}", stderr(&verify));
    assert!(stdout(&verify).contains("verify: ok `hello`: 1 files"), "{}", stdout(&verify));

    // Same-length content change -> SHA-256 mismatch.
    let original = std::fs::read_to_string(&payload).unwrap();
    assert!(original.contains("Hello"));
    std::fs::write(&payload, original.replace("Hello", "Jello")).unwrap();
    let v = run_in(&dir, &["verify", "dist/hello"]);
    assert_eq!(v.status.code(), Some(1));
    assert!(stderr(&v).contains("SHA-256 mismatch"), "{}", stderr(&v));

    // Restore, then append bytes -> size mismatch.
    std::fs::write(&payload, &original).unwrap();
    std::fs::write(&payload, format!("{}\n", original)).unwrap();
    let v = run_in(&dir, &["verify", "dist/hello"]);
    assert_eq!(v.status.code(), Some(1));
    assert!(stderr(&v).contains("size mismatch"), "{}", stderr(&v));

    // Restore, then delete -> missing.
    std::fs::remove_file(&payload).unwrap();
    let v = run_in(&dir, &["verify", "dist/hello"]);
    assert_eq!(v.status.code(), Some(1));
    assert!(stderr(&v).contains("missing or unreadable"), "{}", stderr(&v));

    // Restore payload, add an unlisted file -> rejected.
    std::fs::write(&payload, &original).unwrap();
    std::fs::write(bundle.join("app/extra.txt"), "extra\n").unwrap();
    let v = run_in(&dir, &["verify", "dist/hello"]);
    assert_eq!(v.status.code(), Some(1));
    assert!(stderr(&v).contains("unlisted file in bundle: app/extra.txt"), "{}", stderr(&v));
    std::fs::remove_file(bundle.join("app/extra.txt")).unwrap();

    // Tamper the manifest with a traversal path -> rejected before reading.
    let manifest_path = bundle.join("nyxo-deploy.json");
    let good_manifest = std::fs::read_to_string(&manifest_path).unwrap();
    std::fs::write(
        &manifest_path,
        good_manifest.replace("\"path\":\"hello.nyx\"", "\"path\":\"../evil.nyx\""),
    )
    .unwrap();
    let v = run_in(&dir, &["verify", "dist/hello"]);
    assert_eq!(v.status.code(), Some(1));
    assert!(stderr(&v).contains("unsafe path `../evil.nyx`"), "{}", stderr(&v));
    std::fs::write(&manifest_path, &good_manifest).unwrap();

    // Doctor validates the bundle and reports errors for a broken one.
    let doc = run_in(&dir, &["doctor", "dist/hello"]);
    assert!(doc.status.success(), "stderr: {}", stderr(&doc));
    assert!(stdout(&doc).contains("kind=deploy_bundle"), "{}", stdout(&doc));
    std::fs::write(&payload, "tampered\n").unwrap();
    let doc = run_in(&dir, &["doctor", "dist/hello"]);
    assert_eq!(doc.status.code(), Some(1));
    assert!(stdout(&doc).contains("valid=false"), "{}", stdout(&doc));
    assert!(stdout(&doc).contains("status: error"), "{}", stdout(&doc));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deploy_aot_either_builds_a_verified_exe_or_fails_explicitly() {
    let dir = temp_dir("deploy_aot");
    let src = repo_example("hello.nyx");
    let out_rel = "aot_bundle";
    let out = run_in(
        &dir,
        &["deploy", &src.to_string_lossy(), "-o", out_rel, "--aot"],
    );
    let bundle = dir.join(out_rel);
    if out.status.success() {
        let text = stdout(&out);
        assert!(text.contains("(aot=true)"), "{}", text);
        assert!(text.contains("executable: app/hello"), "{}", text);
        let verify = run_in(&dir, &["verify", out_rel]);
        assert!(verify.status.success(), "stderr: {}", stderr(&verify));
        assert!(stdout(&verify).contains("aot=true, executable checked"), "{}", stdout(&verify));
        let doc = run_in(&dir, &["doctor", "--json", out_rel]);
        assert!(doc.status.success(), "stderr: {}", stderr(&doc));
        assert!(stdout(&doc).contains("\"executable_checked\":true"), "{}", stdout(&doc));
    } else {
        assert_eq!(out.status.code(), Some(1));
        let err = stderr(&out);
        assert!(
            err.contains("no C compiler found") || err.contains("native code generation failed"),
            "unexpected AOT error: {}",
            err
        );
        assert!(!bundle.join("nyxo-deploy.json").exists());
        assert!(!bundle.join("app/hello.nyx").exists());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deploy_rejects_invalid_inputs_and_manifests() {
    let dir = temp_dir("deploy_invalid");
    let missing = run_in(&dir, &["deploy", "nope.nyx"]);
    assert_eq!(missing.status.code(), Some(1));
    assert!(stderr(&missing).contains("cannot read"), "{}", stderr(&missing));

    let empty_dir = dir.join("plain");
    std::fs::create_dir_all(&empty_dir).unwrap();
    let no_manifest = run_in(&dir, &["deploy", "plain"]);
    assert_eq!(no_manifest.status.code(), Some(1));
    assert!(stderr(&no_manifest).contains("has no nyxo.json"), "{}", stderr(&no_manifest));

    let not_source = dir.join("notes.txt");
    std::fs::write(&not_source, "hi\n").unwrap();
    let bad_src = run_in(&dir, &["deploy", "notes.txt"]);
    assert_eq!(bad_src.status.code(), Some(1));
    assert!(stderr(&bad_src).contains("not a .nyx or .py source file"), "{}", stderr(&bad_src));

    // Invalid manifest: unknown key, traversal entry, missing entry file.
    let proj = dir.join("proj");
    std::fs::create_dir_all(&proj).unwrap();
    std::fs::write(proj.join("main.nyx"), "print(1)\n").unwrap();
    std::fs::write(
        proj.join("nyxo.json"),
        "{\"format\":\"nyxo.project\",\"format_version\":1,\"name\":\"proj\",\"entry\":\"main.nyx\",\"bogus\":true}\n",
    )
    .unwrap();
    let unknown = run_in(&dir, &["deploy", "proj"]);
    assert_eq!(unknown.status.code(), Some(1));
    assert!(
        stderr(&unknown).contains("unknown project manifest key `bogus`"),
        "{}",
        stderr(&unknown)
    );

    std::fs::write(
        proj.join("nyxo.json"),
        "{\"format\":\"nyxo.project\",\"format_version\":1,\"name\":\"proj\",\"entry\":\"../evil.nyx\"}\n",
    )
    .unwrap();
    let escape = run_in(&dir, &["deploy", "proj"]);
    assert_eq!(escape.status.code(), Some(1));
    assert!(stderr(&escape).contains("unsafe entry path"), "{}", stderr(&escape));

    std::fs::write(
        proj.join("nyxo.json"),
        "{\"format\":\"nyxo.project\",\"format_version\":1,\"name\":\"proj\",\"entry\":\"missing.nyx\"}\n",
    )
    .unwrap();
    let absent = run_in(&dir, &["deploy", "proj"]);
    assert_eq!(absent.status.code(), Some(1));
    assert!(stderr(&absent).contains("does not exist"), "{}", stderr(&absent));

    let hello = repo_example("hello.nyx");
    let bad_name = run_in(
        &dir,
        &["deploy", &hello.to_string_lossy(), "--name", "Bad Name"],
    );
    assert_eq!(bad_name.status.code(), Some(2));
    assert!(stderr(&bad_name).contains("invalid name"), "{}", stderr(&bad_name));

    let no_verify = run_in(&dir, &["verify"]);
    assert_eq!(no_verify.status.code(), Some(2));
    assert!(stderr(&no_verify).contains("needs a bundle directory"), "{}", stderr(&no_verify));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn doctor_reports_environment_and_path_errors() {
    let dir = temp_dir("doctor_env");
    let text = run_in(&dir, &["doctor"]);
    assert!(text.status.success(), "stderr: {}", stderr(&text));
    let s = stdout(&text);
    assert!(s.contains("nyxo 0.1.0 (windows, x86_64)"), "{}", s);
    assert!(s.contains("cpu: logical_cpus="), "{}", s);
    assert!(s.contains("jit: enabled="), "{}", s);
    assert!(s.contains("opencl_gpu: available="), "{}", s);
    assert!(s.contains("cuda: available=false"), "{}", s);
    assert!(s.contains("native_aot: available="), "{}", s);
    assert!(s.trim_end().ends_with("status: ok"), "{}", s);

    let json = run_in(&dir, &["doctor", "--json"]);
    assert!(json.status.success(), "stderr: {}", stderr(&json));
    let j = stdout(&json);
    assert!(j.starts_with("{\"status\":\"ok\",\"tool\":{"), "{}", j);
    assert!(j.contains("\"project\":null"), "{}", j);
    assert!(j.trim_end().ends_with('}'), "{}", j);

    let missing = run_in(&dir, &["doctor", "does-not-exist"]);
    assert_eq!(missing.status.code(), Some(1));
    assert!(stdout(&missing).contains("status: error"), "{}", stdout(&missing));
    assert!(stdout(&missing).contains("does not exist"), "{}", stdout(&missing));

    let unknown = run_in(&dir, &["doctor", "--nope"]);
    assert_eq!(unknown.status.code(), Some(2));
    assert!(stderr(&unknown).contains("unknown option `--nope`"), "{}", stderr(&unknown));

    let help = run_in(&dir, &["--help"]);
    assert!(help.status.success());
    let h = stdout(&help);
    for needle in ["new <dir>", "doctor [path]", "deploy <path>", "verify <dir>"] {
        assert!(h.contains(needle), "help missing `{}`: {}", needle, h);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
