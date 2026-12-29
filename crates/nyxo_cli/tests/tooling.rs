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
    let dir =
        std::env::temp_dir().join(format!("nyxo_tooling_cli_{}_{}", std::process::id(), name));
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
    assert!(
        manifest.contains("\"format\":\"nyxo.project\""),
        "{}",
        manifest
    );
    assert!(manifest.contains("\"name\":\"demo\""), "{}", manifest);
    assert!(manifest.contains("\"entry\":\"main.nyx\""), "{}", manifest);

    let run = run_in(&dir, &["run", "demo/main.nyx"]);
    assert!(run.status.success(), "stderr: {}", stderr(&run));
    assert_eq!(stdout(&run), "Hello, world!\nsum 1..10 = 55\n");

    let check = run_in(&dir, &["check", "demo/main.nyx"]);
    assert!(check.status.success(), "stderr: {}", stderr(&check));

    let test = run_in(&dir, &["test", "demo/tests"]);
    assert!(test.status.success(), "stderr: {}", stderr(&test));
    assert!(
        stdout(&test).contains("test: 1 cases, 0 failures"),
        "{}",
        stdout(&test)
    );

    let doc = run_in(&dir, &["doctor", "--json", "demo"]);
    assert!(doc.status.success(), "stderr: {}", stderr(&doc));
    let json = stdout(&doc);
    assert!(
        json.starts_with("{\"status\":\"ok\",\"tool\":{"),
        "{}",
        json
    );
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
    assert!(
        stderr(&again).contains("already exists and is not empty"),
        "{}",
        stderr(&again)
    );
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
    assert!(
        stderr(&missing).contains("needs a directory"),
        "{}",
        stderr(&missing)
    );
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
    assert!(
        text.contains("deploy: wrote bundle `demo` to dist"),
        "{}",
        text
    );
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
    assert!(
        manifest.contains("\"format\":\"nyxo.deploy\""),
        "{}",
        manifest
    );
    assert!(manifest.contains("\"aot\":false"), "{}", manifest);
    assert!(manifest.contains("\"path\":\"main.nyx\""), "{}", manifest);
    assert!(manifest.contains("\"executable\":null"), "{}", manifest);

    let cmd = std::fs::read_to_string(bundle.join("run.cmd")).unwrap();
    assert!(
        cmd.contains("nyxo run") && cmd.contains("app\\main.nyx"),
        "{}",
        cmd
    );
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
    assert!(
        vtext.contains("verify: ok `app-proj`: 3 files"),
        "{}",
        vtext
    );
    let manifest = std::fs::read_to_string(bundle.join("nyxo-deploy.json")).unwrap();
    assert!(
        manifest.contains("\"path\":\"lib/helper.nyx\""),
        "{}",
        manifest
    );
    assert!(
        manifest.contains("\"path\":\"resources/data.txt\""),
        "{}",
        manifest
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deploy_single_file_default_output_and_verify_tamper_checks() {
    let dir = temp_dir("deploy_single");
    let src = repo_example("hello.nyx");
    let out = run_in(&dir, &["deploy", &src.to_string_lossy()]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.contains("deploy: wrote bundle `hello` to dist"),
        "{}",
        text
    );
    let bundle = dir.join("dist").join("hello");
    let payload = bundle.join("app").join("hello.nyx");
    assert!(payload.is_file());

    let verify = run_in(&dir, &["verify", "dist/hello"]);
    assert!(verify.status.success(), "stderr: {}", stderr(&verify));
    assert!(
        stdout(&verify).contains("verify: ok `hello`: 1 files"),
        "{}",
        stdout(&verify)
    );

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
    assert!(
        stderr(&v).contains("missing or unreadable"),
        "{}",
        stderr(&v)
    );

    // Restore payload, add an unlisted file -> rejected.
    std::fs::write(&payload, &original).unwrap();
    std::fs::write(bundle.join("app/extra.txt"), "extra\n").unwrap();
    let v = run_in(&dir, &["verify", "dist/hello"]);
    assert_eq!(v.status.code(), Some(1));
    assert!(
        stderr(&v).contains("unlisted file in bundle: app/extra.txt"),
        "{}",
        stderr(&v)
    );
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
    assert!(
        stderr(&v).contains("unsafe path `../evil.nyx`"),
        "{}",
        stderr(&v)
    );
    std::fs::write(&manifest_path, &good_manifest).unwrap();

    // Doctor validates the bundle and reports errors for a broken one.
    let doc = run_in(&dir, &["doctor", "dist/hello"]);
    assert!(doc.status.success(), "stderr: {}", stderr(&doc));
    assert!(
        stdout(&doc).contains("kind=deploy_bundle"),
        "{}",
        stdout(&doc)
    );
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
        assert!(
            stdout(&verify).contains("aot=true, executable checked"),
            "{}",
            stdout(&verify)
        );
        let doc = run_in(&dir, &["doctor", "--json", out_rel]);
        assert!(doc.status.success(), "stderr: {}", stderr(&doc));
        assert!(
            stdout(&doc).contains("\"executable_checked\":true"),
            "{}",
            stdout(&doc)
        );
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
    assert!(
        stderr(&missing).contains("cannot read"),
        "{}",
        stderr(&missing)
    );

    let empty_dir = dir.join("plain");
    std::fs::create_dir_all(&empty_dir).unwrap();
    let no_manifest = run_in(&dir, &["deploy", "plain"]);
    assert_eq!(no_manifest.status.code(), Some(1));
    assert!(
        stderr(&no_manifest).contains("has no nyxo.json"),
        "{}",
        stderr(&no_manifest)
    );

    let not_source = dir.join("notes.txt");
    std::fs::write(&not_source, "hi\n").unwrap();
    let bad_src = run_in(&dir, &["deploy", "notes.txt"]);
    assert_eq!(bad_src.status.code(), Some(1));
    assert!(
        stderr(&bad_src).contains("not a .nyx or .py source file"),
        "{}",
        stderr(&bad_src)
    );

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
    assert!(
        stderr(&escape).contains("unsafe entry path"),
        "{}",
        stderr(&escape)
    );

    std::fs::write(
        proj.join("nyxo.json"),
        "{\"format\":\"nyxo.project\",\"format_version\":1,\"name\":\"proj\",\"entry\":\"missing.nyx\"}\n",
    )
    .unwrap();
    let absent = run_in(&dir, &["deploy", "proj"]);
    assert_eq!(absent.status.code(), Some(1));
    assert!(
        stderr(&absent).contains("does not exist"),
        "{}",
        stderr(&absent)
    );

    let hello = repo_example("hello.nyx");
    let bad_name = run_in(
        &dir,
        &["deploy", &hello.to_string_lossy(), "--name", "Bad Name"],
    );
    assert_eq!(bad_name.status.code(), Some(2));
    assert!(
        stderr(&bad_name).contains("invalid name"),
        "{}",
        stderr(&bad_name)
    );

    let no_verify = run_in(&dir, &["verify"]);
    assert_eq!(no_verify.status.code(), Some(2));
    assert!(
        stderr(&no_verify).contains("needs a bundle directory"),
        "{}",
        stderr(&no_verify)
    );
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
    assert!(
        stdout(&missing).contains("status: error"),
        "{}",
        stdout(&missing)
    );
    assert!(
        stdout(&missing).contains("does not exist"),
        "{}",
        stdout(&missing)
    );

    let unknown = run_in(&dir, &["doctor", "--nope"]);
    assert_eq!(unknown.status.code(), Some(2));
    assert!(
        stderr(&unknown).contains("unknown option `--nope`"),
        "{}",
        stderr(&unknown)
    );

    let help = run_in(&dir, &["--help"]);
    assert!(help.status.success());
    let h = stdout(&help);
    for needle in [
        "new <dir>",
        "doctor [path]",
        "deploy <path>",
        "verify <dir>",
    ] {
        assert!(h.contains(needle), "help missing `{}`: {}", needle, h);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn try_symlink_file(src: &Path, dst: &Path) -> bool {
    #[cfg(windows)]
    {
        std::os::windows::fs::symlink_file(src, dst).is_ok()
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(src, dst).is_ok()
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = (src, dst);
        false
    }
}

fn try_symlink_dir(src: &Path, dst: &Path) -> bool {
    #[cfg(windows)]
    {
        std::os::windows::fs::symlink_dir(src, dst).is_ok()
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(src, dst).is_ok()
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = (src, dst);
        false
    }
}

#[test]
fn verify_rejects_malformed_manifest_paths_hashes_and_executables() {
    let dir = temp_dir("verify_manifest_edges");
    let src = repo_example("hello.nyx");
    let out = run_in(&dir, &["deploy", &src.to_string_lossy()]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let bundle = dir.join("dist").join("hello");
    let manifest_path = bundle.join("nyxo-deploy.json");
    let good = std::fs::read_to_string(&manifest_path).unwrap();
    let files_key = "\"files\":[";
    let fstart = good.find(files_key).expect("manifest files array") + files_key.len();
    let fend = fstart + good[fstart..].find(']').expect("manifest files end");
    let file_obj = good[fstart..fend].to_string();
    assert!(
        file_obj.starts_with("{\"path\":\"hello.nyx\""),
        "{}",
        file_obj
    );
    let sha_key = "\"sha256\":\"";
    let sha_start = file_obj.find(sha_key).expect("sha key") + sha_key.len();
    let sha = file_obj[sha_start..sha_start + 64].to_string();
    assert!(sha.bytes().all(|b| b.is_ascii_hexdigit()), "{}", sha);
    let bytes_text = file_obj
        .split("\"bytes\":")
        .nth(1)
        .and_then(|s| s.split(',').next())
        .expect("bytes field");
    let bytes_num: i64 = bytes_text.parse().expect("numeric bytes");

    let check_bad = |label: &str, manifest: &str, needle: &str| {
        std::fs::write(&manifest_path, manifest).unwrap();
        let v = run_in(&dir, &["verify", "dist/hello"]);
        assert_eq!(
            v.status.code(),
            Some(1),
            "{}: stdout={} stderr={}",
            label,
            stdout(&v),
            stderr(&v)
        );
        let err = stderr(&v);
        assert!(
            err.contains(needle),
            "{}: expected `{}` in stderr: {}",
            label,
            needle,
            err
        );
    };

    // Path traversal, Windows separators, drive prefixes and empty/dot
    // components are all rejected before any file is opened.
    let path_cases: &[(&str, &str)] = &[
        ("../evil.nyx", "unsafe path `../evil.nyx`"),
        ("a/../../evil.nyx", "unsafe path `a/../../evil.nyx`"),
        ("/hello.nyx", "unsafe path `/hello.nyx`"),
        ("./hello.nyx", "unsafe path `./hello.nyx`"),
        ("a//b.nyx", "unsafe path `a//b.nyx`"),
        ("hello.nyx/", "unsafe path `hello.nyx/`"),
        ("..", "unsafe path `..`"),
        ("C:hello.nyx", "unsafe path `C:hello.nyx`"),
        ("sub\\hello.nyx", "unsafe path"),
        ("..\\evil.nyx", "unsafe path"),
    ];
    for (raw, needle) in path_cases {
        let escaped = raw.replace('\\', "\\\\");
        let manifest = good.replace(
            "\"path\":\"hello.nyx\"",
            &format!("\"path\":\"{}\"", escaped),
        );
        assert_ne!(manifest, good, "replacement failed for {:?}", raw);
        check_bad(raw, &manifest, needle);
    }

    // Duplicate entries, even with identical metadata, are refused.
    check_bad(
        "duplicate path",
        &good.replace(&file_obj, &format!("{},{}", file_obj, file_obj)),
        "duplicate path `hello.nyx`",
    );

    // Invalid SHA-256 spellings (non-hex / wrong length).
    check_bad(
        "non-hex sha",
        &good.replace(
            &format!("\"sha256\":\"{}\"", sha),
            &format!("\"sha256\":\"z{}\"", &sha[1..]),
        ),
        "invalid sha256",
    );
    check_bad(
        "short sha",
        &good.replace(
            &format!("\"sha256\":\"{}\"", sha),
            &format!("\"sha256\":\"{}\"", &sha[..63]),
        ),
        "invalid sha256",
    );
    // A valid-length SHA-256 that does not match the payload fails the digest.
    let other_sha = if sha == "0".repeat(64) {
        "1".repeat(64)
    } else {
        "0".repeat(64)
    };
    check_bad(
        "sha mismatch",
        &good.replace(
            &format!("\"sha256\":\"{}\"", sha),
            &format!("\"sha256\":\"{}\"", other_sha),
        ),
        "SHA-256 mismatch",
    );

    // Invalid / missing `bytes`.
    check_bad(
        "negative bytes",
        &good.replace(&format!("\"bytes\":{}", bytes_num), "\"bytes\":-1"),
        "no valid `bytes`",
    );
    check_bad(
        "missing bytes",
        &good.replace(&format!("\"bytes\":{},", bytes_num), ""),
        "no valid `bytes`",
    );
    check_bad(
        "float bytes",
        &good.replace(&format!("\"bytes\":{}", bytes_num), "\"bytes\":1.5"),
        "no valid `bytes`",
    );

    // Entry must be safe (already checked) and listed among files.
    check_bad(
        "entry unlisted",
        &good.replace("\"entry\":\"hello.nyx\"", "\"entry\":\"other.nyx\""),
        "entry `other.nyx` is not listed",
    );
    check_bad(
        "entry traversal",
        &good.replace("\"entry\":\"hello.nyx\"", "\"entry\":\"../hello.nyx\""),
        "unsafe entry path",
    );

    // Intermediate path component that is a regular file, not a directory.
    check_bad(
        "non-directory parent",
        &good.replace("\"path\":\"hello.nyx\"", "\"path\":\"hello.nyx/sub.nyx\""),
        "non-directory parent component",
    );

    // AOT/executable consistency.
    let zero_sha = "0".repeat(64);
    check_bad(
        "aot without executable",
        &good.replace("\"aot\":false", "\"aot\":true"),
        "aot=true but no executable entry",
    );
    let with_exe = |path: &str, bytes: i64, sha: &str| {
        good.replace("\"aot\":false", "\"aot\":true").replace(
            "\"executable\":null",
            &format!(
                "\"executable\":{{\"path\":\"{}\",\"bytes\":{},\"sha256\":\"{}\"}}",
                path, bytes, sha
            ),
        )
    };
    check_bad(
        "executable with aot=false",
        &good.replace(
            "\"executable\":null",
            &format!(
                "\"executable\":{{\"path\":\"app/hello.exe\",\"bytes\":0,\"sha256\":\"{}\"}}",
                zero_sha
            ),
        ),
        "executable entry but aot=false",
    );
    check_bad(
        "executable wrong type",
        &good.replace("\"executable\":null", "\"executable\":\"app/hello.exe\""),
        "must be an object or null",
    );
    check_bad(
        "executable traversal",
        &with_exe("../evil.exe", 0, &zero_sha),
        "unsafe path `../evil.exe`",
    );
    check_bad(
        "executable missing sha",
        &with_exe("app/hello.exe", 0, &zero_sha)
            .replace(&format!("\"sha256\":\"{}\"}}", zero_sha), "\"bytes\":0}"),
        "missing `sha256`",
    );
    check_bad(
        "executable missing file",
        &with_exe("app/missing.exe", 0, &zero_sha),
        "bundle file `app/missing.exe` is missing or unreadable",
    );
    // Executable pointing at a directory is not a regular file.
    std::fs::create_dir_all(bundle.join("app").join("dir.exe")).unwrap();
    check_bad(
        "executable is directory",
        &with_exe("app/dir.exe", 0, &zero_sha),
        "must be a regular file",
    );
    std::fs::remove_dir(bundle.join("app").join("dir.exe")).unwrap();

    // Restore the valid manifest before checking on-disk bundle structure.
    std::fs::write(&manifest_path, &good).unwrap();
    let ok = run_in(&dir, &["verify", "dist/hello"]);
    assert!(ok.status.success(), "stderr: {}", stderr(&ok));

    // `app` must be a real directory.
    let app = bundle.join("app");
    let app_saved = bundle.join("app_saved");
    std::fs::rename(&app, &app_saved).unwrap();
    let missing = run_in(&dir, &["verify", "dist/hello"]);
    assert_eq!(missing.status.code(), Some(1));
    assert!(
        stderr(&missing).contains("is missing or unreadable"),
        "{}",
        stderr(&missing)
    );
    std::fs::write(&app, "not a directory").unwrap();
    let not_dir = run_in(&dir, &["verify", "dist/hello"]);
    assert_eq!(not_dir.status.code(), Some(1));
    assert!(
        stderr(&not_dir).contains("is not a directory"),
        "{}",
        stderr(&not_dir)
    );
    std::fs::remove_file(&app).unwrap();
    std::fs::rename(&app_saved, &app).unwrap();

    // A listed file that has become a directory is not a regular file.
    let payload = app.join("hello.nyx");
    let saved = std::fs::read(&payload).unwrap();
    std::fs::remove_file(&payload).unwrap();
    std::fs::create_dir(&payload).unwrap();
    let v = run_in(&dir, &["verify", "dist/hello"]);
    assert_eq!(v.status.code(), Some(1));
    assert!(
        stderr(&v).contains("must be a regular file"),
        "{}",
        stderr(&v)
    );
    std::fs::remove_dir(&payload).unwrap();
    std::fs::write(&payload, &saved).unwrap();

    let ok = run_in(&dir, &["verify", "dist/hello"]);
    assert!(ok.status.success(), "stderr: {}", stderr(&ok));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_rejects_symlinked_bundle_components_when_supported() {
    let dir = temp_dir("verify_symlinks");
    let src = repo_example("hello.nyx");
    let out = run_in(&dir, &["deploy", &src.to_string_lossy()]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let bundle = dir.join("dist").join("hello");
    let manifest_path = bundle.join("nyxo-deploy.json");
    let good = std::fs::read_to_string(&manifest_path).unwrap();
    let payload = bundle.join("app").join("hello.nyx");
    let original = std::fs::read(&payload).unwrap();
    let outside_file = dir.join("outside_hello.nyx");
    std::fs::write(&outside_file, &original).unwrap();

    // 1. Listed payload replaced by a symlink to identical outside content.
    std::fs::remove_file(&payload).unwrap();
    if try_symlink_file(&outside_file, &payload) {
        let v = run_in(&dir, &["verify", "dist/hello"]);
        assert_eq!(v.status.code(), Some(1), "stdout={}", stdout(&v));
        assert!(
            stderr(&v).contains("bundle file `hello.nyx` must not be a symlink"),
            "{}",
            stderr(&v)
        );
        std::fs::remove_file(&payload).unwrap();
        std::fs::write(&payload, &original).unwrap();
    } else {
        std::fs::write(&payload, &original).unwrap();
        eprintln!("skipping file symlink case: creating symlinks is not permitted on this host");
    }
    let ok = run_in(&dir, &["verify", "dist/hello"]);
    assert!(ok.status.success(), "stderr: {}", stderr(&ok));

    // 2. Unlisted symlink anywhere under `app/` is rejected by the walker.
    let extra_link = bundle.join("app").join("extra_link.txt");
    if try_symlink_file(&outside_file, &extra_link) {
        let v = run_in(&dir, &["verify", "dist/hello"]);
        assert_eq!(v.status.code(), Some(1), "stdout={}", stdout(&v));
        assert!(
            stderr(&v).contains("unexpected symlink in bundle"),
            "{}",
            stderr(&v)
        );
        std::fs::remove_file(&extra_link).unwrap();
    } else {
        eprintln!("skipping unlisted symlink case: symlinks are not permitted on this host");
    }

    // 3. `app` itself replaced by a directory symlink.
    let app = bundle.join("app");
    let real_app = dir.join("real_app");
    std::fs::rename(&app, &real_app).unwrap();
    if try_symlink_dir(&real_app, &app) {
        let v = run_in(&dir, &["verify", "dist/hello"]);
        assert_eq!(v.status.code(), Some(1), "stdout={}", stdout(&v));
        assert!(
            stderr(&v).contains("must not be a symlink"),
            "{}",
            stderr(&v)
        );
        assert!(stderr(&v).contains("bundle directory"), "{}", stderr(&v));
        let _ = std::fs::remove_dir(&app).or_else(|_| std::fs::remove_file(&app));
        std::fs::rename(&real_app, &app).unwrap();
    } else {
        std::fs::rename(&real_app, &app).unwrap();
        eprintln!("skipping app directory symlink case: symlinks are not permitted on this host");
    }

    // 4. Symlinked executable listed at bundle root (`app/hello.exe`).
    let outside_exe = dir.join("outside_hello.exe");
    std::fs::write(&outside_exe, b"fake-exe").unwrap();
    let exe_link = bundle.join("app").join("hello.exe");
    if try_symlink_file(&outside_exe, &exe_link) {
        let zero_sha = "0".repeat(64);
        let manifest = good.replace("\"aot\":false", "\"aot\":true").replace(
            "\"executable\":null",
            &format!(
                "\"executable\":{{\"path\":\"app/hello.exe\",\"bytes\":0,\"sha256\":\"{}\"}}",
                zero_sha
            ),
        );
        std::fs::write(&manifest_path, &manifest).unwrap();
        let v = run_in(&dir, &["verify", "dist/hello"]);
        assert_eq!(v.status.code(), Some(1), "stdout={}", stdout(&v));
        assert!(
            stderr(&v).contains("bundle file `app/hello.exe` must not be a symlink"),
            "{}",
            stderr(&v)
        );
        std::fs::write(&manifest_path, &good).unwrap();
        std::fs::remove_file(&exe_link).unwrap();
    } else {
        eprintln!("skipping executable symlink case: symlinks are not permitted on this host");
    }

    // 5. Symlinked intermediate directory containing a listed nested file.
    let project = dir.join("proj");
    let created = run_in(&dir, &["new", "proj"]);
    assert!(created.status.success(), "stderr: {}", stderr(&created));
    std::fs::create_dir_all(project.join("lib")).unwrap();
    std::fs::write(project.join("lib/helper.nyx"), "def two():\n    return 2\n").unwrap();
    let out2 = run_in(&project, &["deploy", ".", "-o", "dist"]);
    assert!(out2.status.success(), "stderr: {}", stderr(&out2));
    let bundle2 = project.join("dist");
    let lib = bundle2.join("app").join("lib");
    let outside_lib = dir.join("outside_lib");
    std::fs::rename(&lib, &outside_lib).unwrap();
    if try_symlink_dir(&outside_lib, &lib) {
        let v = run_in(&dir, &["verify", &bundle2.to_string_lossy()]);
        assert_eq!(v.status.code(), Some(1), "stdout={}", stdout(&v));
        assert!(
            stderr(&v).contains("bundle file `lib/helper.nyx` must not be a symlink"),
            "{}",
            stderr(&v)
        );
        let _ = std::fs::remove_dir(&lib).or_else(|_| std::fs::remove_file(&lib));
        std::fs::rename(&outside_lib, &lib).unwrap();
    } else {
        std::fs::rename(&outside_lib, &lib).unwrap();
        eprintln!(
            "skipping intermediate directory symlink case: symlinks are not permitted on this host"
        );
    }
    let ok = run_in(&dir, &["verify", &bundle2.to_string_lossy()]);
    assert!(ok.status.success(), "stderr: {}", stderr(&ok));

    let _ = std::fs::remove_dir_all(&dir);
}
