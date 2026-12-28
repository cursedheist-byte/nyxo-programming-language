//! Project scaffolding, environment diagnostics and deployment bundles.
//!
//! These back the `nyxo new`, `nyxo doctor`, `nyxo deploy` and `nyxo verify`
//! commands.  A project manifest is `nyxo.json` (format `nyxo.project`,
//! format version 1).  A deployment bundle is a directory containing
//! `nyxo-deploy.json` (format `nyxo.deploy`, format version 1), an `app/`
//! payload, launcher scripts and SHA-256 checksums for every payload file.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use nyx_json::Json;

use crate::crypto::sha256_hex;

pub const PROJECT_FORMAT: &str = "nyxo.project";
pub const DEPLOY_FORMAT: &str = "nyxo.deploy";
pub const FORMAT_VERSION: i64 = 1;
pub const MANIFEST_FILE: &str = "nyxo.json";
pub const DEPLOY_MANIFEST_FILE: &str = "nyxo-deploy.json";
pub const DEFAULT_TIER: u8 = 3;

/// Normalise an arbitrary directory name into a valid project/bundle name.
pub fn derive_name(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    match trimmed.find(|c: char| c.is_ascii_alphanumeric()) {
        Some(idx) => trimmed[idx..].to_string(),
        None => "nyxo-app".to_string(),
    }
}

/// Validate an explicit project/bundle name.  Names are restricted to
/// lowercase ASCII letters, digits, `-` and `_`, starting with a letter or
/// digit, so they are safe as directory, file and native-executable names.
pub fn validate_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > 64 {
        return Err("name must be 1..64 characters".to_string());
    }
    let bytes = name.as_bytes();
    if !(bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit()) {
        return Err(format!(
            "invalid name `{}`: must start with a lowercase letter or digit",
            name
        ));
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-' || *b == b'_')
    {
        return Err(format!(
            "invalid name `{}`: only lowercase letters, digits, `-` and `_` are allowed",
            name
        ));
    }
    Ok(())
}

/// Canonical relative path check: forward-slash separated, no empty, `.` or
/// `..` components, no backslashes, no drive letters / colons.
fn safe_relative(path: &str) -> Option<PathBuf> {
    if path.is_empty() || path.contains('\\') || path.contains('\0') {
        return None;
    }
    let mut out = PathBuf::new();
    for part in path.split('/') {
        if part.is_empty() || part == "." || part == ".." || part.contains(':') {
            return None;
        }
        out.push(part);
    }
    Some(out)
}

fn rel_to_path(rel: &str) -> PathBuf {
    let mut out = PathBuf::new();
    for part in rel.split('/') {
        out.push(part);
    }
    out
}

fn is_source_path(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("nyx") | Some("py")
    )
}

fn json_str<'a>(j: &'a Json, key: &str) -> Option<&'a str> {
    j.get(key).and_then(|v| v.as_str())
}

fn json_i64(j: &Json, key: &str) -> Option<i64> {
    j.get(key).and_then(|v| v.as_i64())
}

fn json_bool(j: &Json, key: &str) -> Option<bool> {
    j.get(key).and_then(|v| v.as_bool())
}

// ---------------------------------------------------------------------------
// Project manifest and `nyxo new`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectManifest {
    pub name: String,
    pub version: String,
    pub description: String,
    pub entry: String,
}

impl ProjectManifest {
    pub fn to_json(&self) -> Json {
        Json::Object(vec![
            ("format".into(), Json::str(PROJECT_FORMAT)),
            ("format_version".into(), Json::int(FORMAT_VERSION)),
            ("name".into(), Json::str(self.name.clone())),
            ("version".into(), Json::str(self.version.clone())),
            ("description".into(), Json::str(self.description.clone())),
            ("entry".into(), Json::str(self.entry.clone())),
            ("nyxo_version".into(), Json::str(env!("CARGO_PKG_VERSION"))),
        ])
    }

    pub fn to_json_string(&self) -> String {
        format!("{}\n", self.to_json().stringify())
    }

    /// Parse and validate a `nyxo.json` manifest.  Unknown keys, a wrong
    /// format tag/version, invalid names and unsafe entry paths are errors.
    pub fn parse(text: &str) -> Result<ProjectManifest, String> {
        let j = Json::parse(text).map_err(|e| format!("invalid project manifest: {}", e))?;
        let entries = j
            .as_object()
            .ok_or_else(|| "project manifest must be a JSON object".to_string())?;
        for (key, _) in entries {
            match key.as_str() {
                "format" | "format_version" | "name" | "version" | "description" | "entry"
                | "nyxo_version" => {}
                other => {
                    return Err(format!(
                        "unknown project manifest key `{}` (allowed: format, format_version, name, version, description, entry, nyxo_version)",
                        other
                    ))
                }
            }
        }
        let format = json_str(&j, "format")
            .ok_or_else(|| "project manifest is missing `format`".to_string())?;
        if format != PROJECT_FORMAT {
            return Err(format!(
                "unsupported project format `{}` (expected `{}`)",
                format, PROJECT_FORMAT
            ));
        }
        let fv = json_i64(&j, "format_version")
            .ok_or_else(|| "project manifest is missing `format_version`".to_string())?;
        if fv != FORMAT_VERSION {
            return Err(format!(
                "unsupported project format_version {} (expected {})",
                fv, FORMAT_VERSION
            ));
        }
        let name = json_str(&j, "name")
            .ok_or_else(|| "project manifest is missing `name`".to_string())?
            .to_string();
        validate_name(&name).map_err(|e| format!("project manifest: {}", e))?;
        let entry = json_str(&j, "entry")
            .ok_or_else(|| "project manifest is missing `entry`".to_string())?
            .to_string();
        let entry_path = safe_relative(&entry)
            .ok_or_else(|| format!("project manifest: unsafe entry path `{}`", entry))?;
        if !is_source_path(&entry_path) {
            return Err(format!(
                "project manifest: entry `{}` must be a .nyx or .py file",
                entry
            ));
        }
        let version = json_str(&j, "version").unwrap_or("0.1.0").to_string();
        let description = json_str(&j, "description").unwrap_or("").to_string();
        Ok(ProjectManifest {
            name,
            version,
            description,
            entry,
        })
    }
}

/// Result of `nyxo new`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaffoldResult {
    pub dir: PathBuf,
    pub name: String,
    pub files: Vec<String>,
}

const MAIN_TEMPLATE: &str = r#"# {NAME}: a new NYXO program.


def greet(who):
    return "Hello, " + who + "!"


def main():
    print(greet("world"))
    total = 0
    for i in range(1, 11):
        total += i
    print("sum 1..10 =", total)


main()
"#;

const TEST_TEMPLATE: &str = r#"# A recorded-output case for `nyxo test tests`.
assert "nyxo".upper() == "NYXO"
values = [i * i for i in range(1, 4)]
assert values == [1, 4, 9]
print("basic ok")
"#;

fn project_readme(name: &str) -> String {
    format!(
        "# {name}\n\nA NYXO project created with `nyxo new`.\n\n## Layout\n\n- `nyxo.json` - project manifest (`format: nyxo.project`, format version 1)\n- `main.nyx` - program entry point\n- `tests/` - recorded-output cases for `nyxo test`\n\n## Commands\n\n```sh\nnyxo run main.nyx\nnyxo check main.nyx\nnyxo test tests\nnyxo doctor .\nnyxo deploy .              # writes dist/{name}/ with a SHA-256 manifest and launchers\nnyxo deploy . --aot        # also compiles the entry with the native AOT backend\nnyxo verify dist/{name}    # re-checks the bundle manifest and checksums\n```\n"
    )
}

/// Create a minimal NYXO project in `dir` (which must not exist or be an empty
/// directory).  Writes `nyxo.json`, `main.nyx`, `tests/basic.nyx` +
/// `tests/basic.expected`, `README.md` and `.gitignore`.
pub fn scaffold_project(dir: &Path, name: Option<&str>) -> Result<ScaffoldResult, String> {
    let final_name = match name {
        Some(n) => {
            validate_name(n)?;
            n.to_string()
        }
        None => derive_name(
            dir.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("nyxo-app"),
        ),
    };
    if dir.exists() {
        if !dir.is_dir() {
            return Err(format!("`{}` exists and is not a directory", dir.display()));
        }
        let mut entries = fs::read_dir(dir)
            .map_err(|e| format!("cannot read `{}`: {}", dir.display(), e))?;
        if entries.next().is_some() {
            return Err(format!(
                "directory `{}` already exists and is not empty",
                dir.display()
            ));
        }
    }
    fs::create_dir_all(dir.join("tests"))
        .map_err(|e| format!("cannot create `{}`: {}", dir.display(), e))?;

    let manifest = ProjectManifest {
        name: final_name.clone(),
        version: "0.1.0".to_string(),
        description: format!("{} project", final_name),
        entry: "main.nyx".to_string(),
    };
    let main_src = MAIN_TEMPLATE.replace("{NAME}", &final_name);
    let readme = project_readme(&final_name);
    let gitignore = "dist/\n.nyxo/\n__pycache__/\n";
    let files: Vec<(&str, String)> = vec![
        (MANIFEST_FILE, manifest.to_json_string()),
        ("main.nyx", main_src),
        ("tests/basic.nyx", TEST_TEMPLATE.to_string()),
        ("tests/basic.expected", "basic ok\n".to_string()),
        ("README.md", readme),
        (".gitignore", gitignore.to_string()),
    ];
    let mut written = Vec::new();
    for (rel, content) in &files {
        let path = dir.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create `{}`: {}", parent.display(), e))?;
        }
        fs::write(&path, content)
            .map_err(|e| format!("cannot write `{}`: {}", path.display(), e))?;
        written.push(rel.to_string());
    }
    Ok(ScaffoldResult {
        dir: dir.to_path_buf(),
        name: final_name,
        files: written,
    })
}

// ---------------------------------------------------------------------------
// `nyxo deploy` and `nyxo verify`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BundleFile {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

impl BundleFile {
    fn to_json(&self) -> Json {
        Json::Object(vec![
            ("path".into(), Json::str(self.path.clone())),
            ("bytes".into(), Json::int(self.bytes as i64)),
            ("sha256".into(), Json::str(self.sha256.clone())),
        ])
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeployReport {
    pub output: PathBuf,
    pub name: String,
    pub entry: String,
    pub aot: bool,
    pub files: Vec<BundleFile>,
    pub executable: Option<BundleFile>,
    pub manifest: PathBuf,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyReport {
    pub name: String,
    pub entry: String,
    pub aot: bool,
    pub files_checked: usize,
    pub bytes_total: u64,
    pub executable_checked: bool,
}

/// Directories never copied into a deployment payload.
const SKIP_DIRS: &[&str] = &[
    ".git",
    ".nyxo",
    "dist",
    "node_modules",
    "target",
    "nyxo-target",
    "__pycache__",
];

fn collect_payload(
    root: &Path,
    dir: &Path,
    top: bool,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), String> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("cannot read `{}`: {}", dir.display(), e))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for p in entries {
        let file_name = match p.file_name().and_then(|n| n.to_str()) {
            Some(n) if !n.is_empty() => n.to_string(),
            _ => continue,
        };
        let meta = fs::symlink_metadata(&p)
            .map_err(|e| format!("cannot stat `{}`: {}", p.display(), e))?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "cannot deploy symlink `{}` (only regular files and directories are supported)",
                p.display()
            ));
        }
        if meta.is_dir() {
            if file_name.starts_with('.') || SKIP_DIRS.contains(&file_name.as_str()) {
                continue;
            }
            if top && file_name == "tests" {
                continue;
            }
            collect_payload(root, &p, false, out)?;
        } else if meta.is_file() {
            if file_name.starts_with('.') {
                continue;
            }
            if top && matches!(file_name.as_str(), MANIFEST_FILE | "README.md" | DEPLOY_MANIFEST_FILE)
            {
                continue;
            }
            let rel_path = p
                .strip_prefix(root)
                .map_err(|e| format!("cannot relativise `{}`: {}", p.display(), e))?;
            let rel = rel_path
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push((rel, p));
        }
    }
    Ok(())
}

fn collect_all_files(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), String> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("cannot read `{}`: {}", dir.display(), e))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for p in entries {
        let meta = fs::symlink_metadata(&p)
            .map_err(|e| format!("cannot stat `{}`: {}", p.display(), e))?;
        if meta.file_type().is_symlink() {
            return Err(format!("unexpected symlink in bundle: `{}`", p.display()));
        }
        if meta.is_dir() {
            collect_all_files(root, &p, out)?;
        } else if meta.is_file() {
            let rel_path = p
                .strip_prefix(root)
                .map_err(|e| format!("cannot relativise `{}`: {}", p.display(), e))?;
            let rel = rel_path
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push(rel);
        }
    }
    Ok(())
}

/// Directory on the current host where a native AOT compiler would be looked
/// up, mirroring `nyx_runtime::native::codegen::find_cc`.
fn find_c_compiler() -> Option<String> {
    if let Ok(cc) = std::env::var("NYXO_CC") {
        let cc = cc.trim().to_string();
        if !cc.is_empty() {
            return Some(cc);
        }
    }
    for cand in ["x86_64-w64-mingw32-clang", "clang", "gcc", "cc"] {
        if Command::new(cand)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            return Some(cand.to_string());
        }
    }
    None
}

fn clear_dir(dir: &Path) {
    if dir.exists() {
        let _ = fs::remove_dir_all(dir);
        let _ = fs::create_dir_all(dir);
    }
}

/// Build a self-contained deployment bundle from a project directory (with
/// `nyxo.json`) or a single `.nyx`/`.py` source file.
///
/// Layout: `<out>/app/<payload>`, `run.cmd`, `run.sh`, `nyxo-deploy.json`.
/// With `aot`, the entry is additionally compiled with the native AOT backend
/// into `app/<name>[.exe]`; if no C compiler is available the command fails
/// explicitly and leaves the output directory empty (never a partial bundle).
pub fn deploy_bundle(
    path: &Path,
    out: Option<&Path>,
    name: Option<&str>,
    aot: bool,
) -> Result<DeployReport, String> {
    let meta = fs::metadata(path).map_err(|e| format!("cannot read `{}`: {}", path.display(), e))?;
    let (default_name, entry, description, payload) = if meta.is_dir() {
        let manifest_path = path.join(MANIFEST_FILE);
        if !manifest_path.is_file() {
            return Err(format!(
                "project directory `{}` has no {} (create one with `nyxo new`)",
                path.display(),
                MANIFEST_FILE
            ));
        }
        let text = fs::read_to_string(&manifest_path)
            .map_err(|e| format!("cannot read `{}`: {}", manifest_path.display(), e))?;
        let manifest = ProjectManifest::parse(&text)?;
        let entry_path = rel_to_path(&manifest.entry);
        if !path.join(&entry_path).is_file() {
            return Err(format!(
                "entry `{}` from {} does not exist in `{}`",
                manifest.entry,
                MANIFEST_FILE,
                path.display()
            ));
        }
        let mut collected = Vec::new();
        collect_payload(path, path, true, &mut collected)?;
        collected.sort_by(|a, b| a.0.cmp(&b.0));
        if !collected.iter().any(|(rel, _)| rel == &manifest.entry) {
            return Err(format!(
                "entry `{}` is excluded from the deployment payload",
                manifest.entry
            ));
        }
        (
            manifest.name.clone(),
            manifest.entry.clone(),
            manifest.description.clone(),
            collected,
        )
    } else if meta.is_file() {
        if !is_source_path(path) {
            return Err(format!(
                "`{}` is not a .nyx or .py source file",
                path.display()
            ));
        }
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("source file name `{}` is not valid UTF-8", path.display()))?
            .to_string();
        if safe_relative(&file_name).is_none() {
            return Err(format!("unsupported source file name `{}`", file_name));
        }
        let default_name = derive_name(path.file_stem().and_then(|s| s.to_str()).unwrap_or(""));
        (
            default_name,
            file_name.clone(),
            String::new(),
            vec![(file_name, path.to_path_buf())],
        )
    } else {
        return Err(format!(
            "`{}` is neither a source file nor a project directory",
            path.display()
        ));
    };

    let final_name = match name {
        Some(n) => {
            validate_name(n)?;
            n.to_string()
        }
        None => default_name,
    };
    let output = match out {
        Some(p) => p.to_path_buf(),
        None => PathBuf::from("dist").join(&final_name),
    };
    if output.exists() {
        let is_empty = output.is_dir()
            && fs::read_dir(&output)
                .map(|mut it| it.next().is_none())
                .unwrap_or(false);
        if !is_empty {
            return Err(format!(
                "output directory `{}` already exists and is not empty",
                output.display()
            ));
        }
    }
    if let Err(e) = fs::create_dir_all(output.join("app")) {
        return Err(format!("cannot create `{}`: {}", output.display(), e));
    }

    let result = (|| -> Result<(Vec<BundleFile>, Option<BundleFile>), String> {
        let mut files = Vec::new();
        for (rel, src) in &payload {
            let bytes = fs::read(src)
                .map_err(|e| format!("cannot read `{}`: {}", src.display(), e))?;
            let dst = output.join("app").join(rel_to_path(rel));
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("cannot create `{}`: {}", parent.display(), e))?;
            }
            fs::write(&dst, &bytes)
                .map_err(|e| format!("cannot write `{}`: {}", dst.display(), e))?;
            files.push(BundleFile {
                path: rel.clone(),
                bytes: bytes.len() as u64,
                sha256: sha256_hex(&bytes),
            });
        }

        let mut executable = None;
        if aot {
            let entry_abs = output.join("app").join(rel_to_path(&entry));
            let source = crate::load(&entry_abs)?;
            let exe_name = if cfg!(windows) {
                format!("{}.exe", final_name)
            } else {
                final_name.clone()
            };
            let exe_dst = output.join("app").join(&exe_name);
            let produced = crate::native::compile_file(&source, Some(&exe_dst))
                .map_err(|e| format!("deploy --aot failed: {}", e))?;
            let bytes = fs::read(&produced)
                .map_err(|e| format!("cannot read built executable `{}`: {}", produced.display(), e))?;
            executable = Some(BundleFile {
                path: format!("app/{}", exe_name),
                bytes: bytes.len() as u64,
                sha256: sha256_hex(&bytes),
            });
        }
        Ok((files, executable))
    })();

    let (files, executable) = match result {
        Ok(v) => v,
        Err(e) => {
            clear_dir(&output);
            return Err(e);
        }
    };

    let entry_win = entry.replace('/', "\\");
    let (run_cmd, run_sh) = match &executable {
        Some(exe) => {
            let exe_name = exe.path.rsplit('/').next().unwrap_or(&exe.path);
            (
                format!("@echo off\r\n\"%~dp0app\\{}\" %*\r\n", exe_name),
                format!("#!/bin/sh\nexec \"$(dirname \"$0\")/app/{}\" \"$@\"\n", exe_name),
            )
        }
        None => (
            format!("@echo off\r\nnyxo run \"%~dp0app\\{}\" %*\r\n", entry_win),
            format!("#!/bin/sh\nexec nyxo run \"$(dirname \"$0\")/app/{}\" \"$@\"\n", entry),
        ),
    };
    if let Err(e) = fs::write(output.join("run.cmd"), run_cmd)
        .and_then(|_| fs::write(output.join("run.sh"), run_sh))
    {
        clear_dir(&output);
        return Err(format!("cannot write launchers in `{}`: {}", output.display(), e));
    }

    let manifest = Json::Object(vec![
        ("format".into(), Json::str(DEPLOY_FORMAT)),
        ("format_version".into(), Json::int(FORMAT_VERSION)),
        ("name".into(), Json::str(final_name.clone())),
        ("entry".into(), Json::str(entry.clone())),
        ("description".into(), Json::str(description)),
        ("aot".into(), Json::Bool(aot)),
        ("nyxo_version".into(), Json::str(env!("CARGO_PKG_VERSION"))),
        (
            "launchers".into(),
            Json::Object(vec![
                ("windows".into(), Json::str("run.cmd")),
                ("posix".into(), Json::str("run.sh")),
            ]),
        ),
        (
            "files".into(),
            Json::Array(files.iter().map(|f| f.to_json()).collect()),
        ),
        (
            "executable".into(),
            match &executable {
                Some(f) => f.to_json(),
                None => Json::Null,
            },
        ),
    ]);
    let manifest_path = output.join(DEPLOY_MANIFEST_FILE);
    if let Err(e) = fs::write(&manifest_path, format!("{}\n", manifest.stringify())) {
        clear_dir(&output);
        return Err(format!("cannot write `{}`: {}", manifest_path.display(), e));
    }

    Ok(DeployReport {
        output,
        name: final_name,
        entry,
        aot,
        files,
        executable,
        manifest: manifest_path,
    })
}

fn check_bundle_file(
    base: &Path,
    rel: &str,
    expected_bytes: Option<i64>,
    expected_sha: &str,
    label: &str,
) -> Result<u64, String> {
    let path = safe_relative(rel).ok_or_else(|| format!("unsafe path `{}` in deploy manifest", rel))?;
    let bytes = expected_bytes
        .filter(|n| *n >= 0)
        .ok_or_else(|| format!("deploy manifest entry `{}` has no valid `bytes`", label))? as u64;
    if expected_sha.len() != 64
        || !expected_sha
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(format!(
            "deploy manifest entry `{}` has an invalid sha256",
            label
        ));
    }
    // Walk the manifest path without following links: every intermediate
    // component must be a real directory and the final component a regular
    // file. This rejects symlinked payloads even when they point at content
    // whose SHA-256 matches the manifest.
    let component_count = path.components().count();
    let mut cur = base.to_path_buf();
    for (i, comp) in path.components().enumerate() {
        cur.push(comp.as_os_str());
        let meta = fs::symlink_metadata(&cur)
            .map_err(|e| format!("bundle file `{}` is missing or unreadable: {}", label, e))?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "bundle file `{}` must not be a symlink",
                label
            ));
        }
        if i + 1 == component_count {
            if !meta.is_file() {
                return Err(format!(
                    "bundle file `{}` must be a regular file",
                    label
                ));
            }
        } else if !meta.is_dir() {
            return Err(format!(
                "bundle file `{}` has a non-directory parent component",
                label
            ));
        }
    }
    let abs = base.join(&path);
    let data = fs::read(&abs)
        .map_err(|e| format!("bundle file `{}` is missing or unreadable: {}", label, e))?;
    if data.len() as u64 != bytes {
        return Err(format!(
            "bundle file `{}`: size mismatch (manifest {}, actual {})",
            label,
            bytes,
            data.len()
        ));
    }
    let actual = sha256_hex(&data);
    if actual != expected_sha {
        return Err(format!(
            "bundle file `{}`: SHA-256 mismatch (manifest {}, actual {})",
            label, expected_sha, actual
        ));
    }
    Ok(data.len() as u64)
}

/// Verify a deployment bundle: manifest structure, presence/size/SHA-256 of
/// every listed payload file and the optional native executable, and absence
/// of unlisted extra files under `app/`.
pub fn verify_bundle(dir: &Path) -> Result<VerifyReport, String> {
    let manifest_path = dir.join(DEPLOY_MANIFEST_FILE);
    let text = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("cannot read `{}`: {}", manifest_path.display(), e))?;
    let j = Json::parse(&text).map_err(|e| format!("invalid deploy manifest: {}", e))?;
    if j.as_object().is_none() {
        return Err("deploy manifest must be a JSON object".to_string());
    }
    let format = json_str(&j, "format")
        .ok_or_else(|| "deploy manifest is missing `format`".to_string())?;
    if format != DEPLOY_FORMAT {
        return Err(format!(
            "unsupported deploy format `{}` (expected `{}`)",
            format, DEPLOY_FORMAT
        ));
    }
    let fv = json_i64(&j, "format_version")
        .ok_or_else(|| "deploy manifest is missing `format_version`".to_string())?;
    if fv != FORMAT_VERSION {
        return Err(format!(
            "unsupported deploy format_version {} (expected {})",
            fv, FORMAT_VERSION
        ));
    }
    let name = json_str(&j, "name")
        .ok_or_else(|| "deploy manifest is missing `name`".to_string())?
        .to_string();
    validate_name(&name).map_err(|e| format!("deploy manifest: {}", e))?;
    let entry = json_str(&j, "entry")
        .ok_or_else(|| "deploy manifest is missing `entry`".to_string())?
        .to_string();
    if safe_relative(&entry).is_none() {
        return Err(format!("deploy manifest: unsafe entry path `{}`", entry));
    }
    let aot = json_bool(&j, "aot")
        .ok_or_else(|| "deploy manifest is missing `aot`".to_string())?;
    let files = j
        .get("files")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "deploy manifest is missing `files`".to_string())?;
    if files.is_empty() {
        return Err("deploy manifest lists no files".to_string());
    }
    let app = dir.join("app");
    match fs::symlink_metadata(&app) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(format!(
                "bundle directory `{}` must not be a symlink",
                app.display()
            ))
        }
        Ok(meta) if !meta.is_dir() => {
            return Err(format!(
                "bundle directory `{}` is not a directory",
                app.display()
            ))
        }
        Ok(_) => {}
        Err(e) => {
            return Err(format!(
                "bundle directory `{}` is missing or unreadable: {}",
                app.display(),
                e
            ))
        }
    }
    let mut listed = BTreeSet::new();
    let mut bytes_total = 0u64;
    for f in files {
        let path = json_str(f, "path")
            .ok_or_else(|| "deploy manifest file entry is missing `path`".to_string())?;
        if !listed.insert(path.to_string()) {
            return Err(format!("duplicate path `{}` in deploy manifest", path));
        }
        let sha = json_str(f, "sha256")
            .ok_or_else(|| format!("deploy manifest entry `{}` is missing `sha256`", path))?;
        bytes_total += check_bundle_file(&app, path, json_i64(f, "bytes"), sha, path)?;
    }
    if !listed.contains(&entry) {
        return Err(format!(
            "entry `{}` is not listed in the deploy manifest",
            entry
        ));
    }

    let mut executable_rel: Option<String> = None;
    let mut executable_checked = false;
    match j.get("executable") {
        None | Some(Json::Null) => {
            if aot {
                return Err("deploy manifest has aot=true but no executable entry".to_string());
            }
        }
        Some(ex) if ex.as_object().is_some() => {
            if !aot {
                return Err("deploy manifest has an executable entry but aot=false".to_string());
            }
            let path = json_str(ex, "path")
                .ok_or_else(|| "deploy manifest executable is missing `path`".to_string())?;
            let sha = json_str(ex, "sha256")
                .ok_or_else(|| "deploy manifest executable is missing `sha256`".to_string())?;
            check_bundle_file(dir, path, json_i64(ex, "bytes"), sha, path)?;
            executable_checked = true;
            executable_rel = Some(path.to_string());
        }
        Some(_) => return Err("deploy manifest `executable` must be an object or null".into()),
    }

    let mut actual = Vec::new();
    collect_all_files(&app, &app, &mut actual)?;
    for rel in actual {
        if listed.contains(&rel) {
            continue;
        }
        if executable_rel.as_deref() == Some(format!("app/{}", rel).as_str()) {
            continue;
        }
        return Err(format!("unlisted file in bundle: app/{}", rel));
    }

    Ok(VerifyReport {
        name,
        entry,
        aot,
        files_checked: listed.len(),
        bytes_total,
        executable_checked,
    })
}

// ---------------------------------------------------------------------------
// `nyxo doctor`
// ---------------------------------------------------------------------------

fn device_cc_string(cc: Option<(u32, u32)>) -> Json {
    match cc {
        Some((major, minor)) => Json::str(format!("{}.{}", major, minor)),
        None => Json::Null,
    }
}

/// Collect environment diagnostics and, when `path` is given, validate a
/// project directory or deployment bundle.  Returns the report as JSON and
/// whether the checked project/bundle (if any) is valid.
pub fn doctor_report(path: Option<&Path>) -> (Json, bool) {
    let cpu = nyx_tensor::detect_cpu();
    let jit = crate::jit::stats();
    let opencl = nyx_tensor::gpu::probe_opencl();
    let cuda = nyx_tensor::probe_cuda();
    let cc = find_c_compiler();

    let tool = Json::Object(vec![
        ("name".into(), Json::str("nyxo")),
        ("version".into(), Json::str(env!("CARGO_PKG_VERSION"))),
        ("os".into(), Json::str(std::env::consts::OS)),
        ("arch".into(), Json::str(std::env::consts::ARCH)),
        ("family".into(), Json::str(std::env::consts::FAMILY)),
        ("default_tier".into(), Json::int(DEFAULT_TIER as i64)),
    ]);
    let cpu_json = Json::Object(vec![
        ("logical_cpus".into(), Json::int(cpu.logical_cpus as i64)),
        ("architecture".into(), Json::str(cpu.architecture)),
        ("simd_backend".into(), Json::str(cpu.simd_backend)),
        ("sse2".into(), Json::Bool(cpu.features.sse2)),
        ("sse4_1".into(), Json::Bool(cpu.features.sse4_1)),
        ("sse4_2".into(), Json::Bool(cpu.features.sse4_2)),
        ("avx".into(), Json::Bool(cpu.features.avx)),
        ("avx2".into(), Json::Bool(cpu.features.avx2)),
        ("fma".into(), Json::Bool(cpu.features.fma)),
        ("neon".into(), Json::Bool(cpu.features.neon)),
    ]);
    let jit_json = Json::Object(vec![
        ("enabled".into(), Json::Bool(jit.enabled)),
        ("code_cache_limit".into(), Json::int(jit.cache_limit as i64)),
    ]);
    let opencl_devices: Vec<Json> = opencl
        .devices
        .iter()
        .map(|d| {
            Json::Object(vec![
                ("index".into(), Json::int(d.index as i64)),
                ("name".into(), Json::str(d.name.clone())),
                ("vendor".into(), Json::str(d.vendor.clone())),
                ("driver_version".into(), Json::str(d.driver_version.clone())),
                ("opencl_c_version".into(), Json::str(d.opencl_c_version.clone())),
                ("compute_units".into(), Json::int(d.compute_units as i64)),
                ("max_clock_mhz".into(), Json::int(d.max_clock_mhz as i64)),
                (
                    "global_memory_bytes".into(),
                    Json::int(d.global_memory_bytes as i64),
                ),
                ("compiler_available".into(), Json::Bool(d.compiler_available)),
            ])
        })
        .collect();
    let opencl_json = Json::Object(vec![
        ("available".into(), Json::Bool(opencl.available)),
        ("reason".into(), Json::str(opencl.reason.clone())),
        ("devices".into(), Json::Array(opencl_devices)),
    ]);
    let cuda_devices: Vec<Json> = cuda
        .devices
        .iter()
        .map(|d| {
            Json::Object(vec![
                ("index".into(), Json::int(d.index as i64)),
                ("name".into(), Json::str(d.name.clone())),
                (
                    "total_memory_bytes".into(),
                    Json::int(d.total_memory_bytes as i64),
                ),
                ("compute_capability".into(), device_cc_string(d.compute_capability)),
            ])
        })
        .collect();
    let cuda_json = Json::Object(vec![
        ("available".into(), Json::Bool(cuda.available)),
        ("driver_loaded".into(), Json::Bool(cuda.driver_loaded)),
        (
            "driver_version".into(),
            match cuda.driver_version {
                Some(v) => Json::int(v as i64),
                None => Json::Null,
            },
        ),
        ("reason".into(), Json::str(cuda.reason.clone())),
        ("devices".into(), Json::Array(cuda_devices)),
    ]);
    let aot_json = Json::Object(vec![
        ("available".into(), Json::Bool(cc.is_some())),
        (
            "compiler".into(),
            match &cc {
                Some(c) => Json::str(c.clone()),
                None => Json::Null,
            },
        ),
    ]);

    let mut ok = true;
    let project = match path {
        None => Json::Null,
        Some(p) => {
            let shown = p.display().to_string();
            if !p.exists() {
                ok = false;
                Json::Object(vec![
                    ("kind".into(), Json::str("unknown")),
                    ("path".into(), Json::str(shown)),
                    ("valid".into(), Json::Bool(false)),
                    (
                        "error".into(),
                        Json::str(format!("path `{}` does not exist", p.display())),
                    ),
                ])
            } else if !p.is_dir() {
                ok = false;
                Json::Object(vec![
                    ("kind".into(), Json::str("unknown")),
                    ("path".into(), Json::str(shown)),
                    ("valid".into(), Json::Bool(false)),
                    (
                        "error".into(),
                        Json::str(format!("`{}` is not a project or bundle directory", p.display())),
                    ),
                ])
            } else if p.join(DEPLOY_MANIFEST_FILE).is_file() {
                match verify_bundle(p) {
                    Ok(report) => Json::Object(vec![
                        ("kind".into(), Json::str("deploy_bundle")),
                        ("path".into(), Json::str(shown)),
                        ("valid".into(), Json::Bool(true)),
                        ("name".into(), Json::str(report.name)),
                        ("entry".into(), Json::str(report.entry)),
                        ("aot".into(), Json::Bool(report.aot)),
                        ("files_checked".into(), Json::int(report.files_checked as i64)),
                        ("bytes_total".into(), Json::int(report.bytes_total as i64)),
                        (
                            "executable_checked".into(),
                            Json::Bool(report.executable_checked),
                        ),
                    ]),
                    Err(e) => {
                        ok = false;
                        Json::Object(vec![
                            ("kind".into(), Json::str("deploy_bundle")),
                            ("path".into(), Json::str(shown)),
                            ("valid".into(), Json::Bool(false)),
                            ("error".into(), Json::str(e)),
                        ])
                    }
                }
            } else if p.join(MANIFEST_FILE).is_file() {
                let manifest_path = p.join(MANIFEST_FILE);
                let parsed = fs::read_to_string(&manifest_path)
                    .map_err(|e| format!("cannot read `{}`: {}", manifest_path.display(), e))
                    .and_then(|t| ProjectManifest::parse(&t));
                match parsed {
                    Ok(m) => {
                        let entry_path = rel_to_path(&m.entry);
                        if p.join(&entry_path).is_file() {
                            Json::Object(vec![
                                ("kind".into(), Json::str("project")),
                                ("path".into(), Json::str(shown)),
                                ("valid".into(), Json::Bool(true)),
                                ("name".into(), Json::str(m.name)),
                                ("entry".into(), Json::str(m.entry)),
                                ("version".into(), Json::str(m.version)),
                            ])
                        } else {
                            ok = false;
                            Json::Object(vec![
                                ("kind".into(), Json::str("project")),
                                ("path".into(), Json::str(shown)),
                                ("valid".into(), Json::Bool(false)),
                                (
                                    "error".into(),
                                    Json::str(format!(
                                        "entry `{}` does not exist in `{}`",
                                        m.entry,
                                        p.display()
                                    )),
                                ),
                            ])
                        }
                    }
                    Err(e) => {
                        ok = false;
                        Json::Object(vec![
                            ("kind".into(), Json::str("project")),
                            ("path".into(), Json::str(shown)),
                            ("valid".into(), Json::Bool(false)),
                            ("error".into(), Json::str(e)),
                        ])
                    }
                }
            } else {
                ok = false;
                Json::Object(vec![
                    ("kind".into(), Json::str("unknown")),
                    ("path".into(), Json::str(shown)),
                    ("valid".into(), Json::Bool(false)),
                    (
                        "error".into(),
                        Json::str(format!(
                            "no {} or {} found in `{}`",
                            MANIFEST_FILE,
                            DEPLOY_MANIFEST_FILE,
                            p.display()
                        )),
                    ),
                ])
            }
        }
    };

    let report = Json::Object(vec![
        ("status".into(), Json::str(if ok { "ok" } else { "error" })),
        ("tool".into(), tool),
        ("cpu".into(), cpu_json),
        ("jit".into(), jit_json),
        ("opencl_gpu".into(), opencl_json),
        ("cuda".into(), cuda_json),
        ("native_aot".into(), aot_json),
        ("project".into(), project),
    ]);
    (report, ok)
}

/// Render a doctor report as human-readable lines (without a trailing newline).
pub fn doctor_text(report: &Json) -> String {
    let mut out = String::new();
    if let Some(tool) = report.get("tool") {
        out.push_str(&format!(
            "nyxo {} ({}, {})\n",
            json_str(tool, "version").unwrap_or("?"),
            json_str(tool, "os").unwrap_or("?"),
            json_str(tool, "arch").unwrap_or("?")
        ));
    }
    if let Some(cpu) = report.get("cpu") {
        out.push_str(&format!(
            "cpu: logical_cpus={} simd={} sse2={} avx={} avx2={} fma={} neon={}\n",
            json_i64(cpu, "logical_cpus").unwrap_or(0),
            json_str(cpu, "simd_backend").unwrap_or("?"),
            json_bool(cpu, "sse2").unwrap_or(false),
            json_bool(cpu, "avx").unwrap_or(false),
            json_bool(cpu, "avx2").unwrap_or(false),
            json_bool(cpu, "fma").unwrap_or(false),
            json_bool(cpu, "neon").unwrap_or(false),
        ));
    }
    if let Some(jit) = report.get("jit") {
        out.push_str(&format!(
            "jit: enabled={} code_cache_limit={}\n",
            json_bool(jit, "enabled").unwrap_or(false),
            json_i64(jit, "code_cache_limit").unwrap_or(0)
        ));
    }
    if let Some(gpu) = report.get("opencl_gpu") {
        let devices = gpu.get("devices").and_then(|v| v.as_array()).unwrap_or(&[]);
        out.push_str(&format!(
            "opencl_gpu: available={} devices={} reason={}\n",
            json_bool(gpu, "available").unwrap_or(false),
            devices.len(),
            json_str(gpu, "reason").unwrap_or("")
        ));
        for d in devices {
            out.push_str(&format!(
                "  device[{}]: {} | {} | compute_units={} | opencl_c={} | global_mem_mib={} | compiler={}\n",
                json_i64(d, "index").unwrap_or(0),
                json_str(d, "name").unwrap_or("?"),
                json_str(d, "vendor").unwrap_or("?"),
                json_i64(d, "compute_units").unwrap_or(0),
                json_str(d, "opencl_c_version").unwrap_or("?"),
                json_i64(d, "global_memory_bytes").unwrap_or(0) / (1024 * 1024),
                json_bool(d, "compiler_available").unwrap_or(false),
            ));
        }
    }
    if let Some(cuda) = report.get("cuda") {
        let devices = cuda.get("devices").and_then(|v| v.as_array()).unwrap_or(&[]);
        out.push_str(&format!(
            "cuda: available={} driver_loaded={} driver_version={} devices={} reason={}\n",
            json_bool(cuda, "available").unwrap_or(false),
            json_bool(cuda, "driver_loaded").unwrap_or(false),
            cuda.get("driver_version")
                .and_then(|v| v.as_i64())
                .map(|v| v.to_string())
                .unwrap_or_else(|| "none".to_string()),
            devices.len(),
            json_str(cuda, "reason").unwrap_or("")
        ));
        for d in devices {
            out.push_str(&format!(
                "  device[{}]: {} ({} MiB, cc {})\n",
                json_i64(d, "index").unwrap_or(0),
                json_str(d, "name").unwrap_or("?"),
                json_i64(d, "total_memory_bytes").unwrap_or(0) / (1024 * 1024),
                json_str(d, "compute_capability").unwrap_or("n/a"),
            ));
        }
    }
    if let Some(aot) = report.get("native_aot") {
        out.push_str(&format!(
            "native_aot: available={} compiler={}\n",
            json_bool(aot, "available").unwrap_or(false),
            json_str(aot, "compiler").unwrap_or("none"),
        ));
    }
    if let Some(project) = report.get("project") {
        if project.as_object().is_some() {
            out.push_str(&format!(
                "project: kind={} path={} valid={}",
                json_str(project, "kind").unwrap_or("?"),
                json_str(project, "path").unwrap_or("?"),
                json_bool(project, "valid").unwrap_or(false)
            ));
            for key in ["name", "entry", "version", "files_checked", "bytes_total", "aot", "error"] {
                if let Some(v) = project.get(key) {
                    let rendered = match v {
                        Json::Str(s) => s.clone(),
                        Json::Bool(b) => b.to_string(),
                        Json::Int(n) => n.to_string(),
                        other => other.stringify(),
                    };
                    out.push_str(&format!(" {}={}", key, rendered));
                }
            }
            out.push('\n');
        }
    }
    out.push_str(&format!(
        "status: {}\n",
        json_str(report, "status").unwrap_or("?")
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derive_name_sanitizes() {
        assert_eq!(derive_name("My App!"), "my-app");
        assert_eq!(derive_name("___"), "nyxo-app");
        assert_eq!(derive_name("demo_1"), "demo_1");
        assert_eq!(derive_name("--Weird--Name--"), "weird-name");
    }

    #[test]
    fn validate_name_rejects_unsafe() {
        assert!(validate_name("demo").is_ok());
        assert!(validate_name("demo-2_x").is_ok());
        assert!(validate_name("").is_err());
        assert!(validate_name("Demo").is_err());
        assert!(validate_name("../evil").is_err());
        assert!(validate_name("-lead").is_err());
    }

    #[test]
    fn project_manifest_roundtrip_and_validation() {
        let m = ProjectManifest {
            name: "demo".into(),
            version: "0.1.0".into(),
            description: "d".into(),
            entry: "main.nyx".into(),
        };
        let text = m.to_json_string();
        assert_eq!(ProjectManifest::parse(&text).unwrap(), m);
        assert!(ProjectManifest::parse("{\"format\":\"nyxo.project\",\"format_version\":1,\"name\":\"demo\",\"entry\":\"main.nyx\",\"extra\":1}").unwrap_err().contains("unknown project manifest key `extra`"));
        assert!(ProjectManifest::parse("{\"format\":\"nyxo.project\",\"format_version\":1,\"name\":\"demo\",\"entry\":\"../x.nyx\"}").is_err());
        assert!(ProjectManifest::parse("{\"format\":\"nyxo.project\",\"format_version\":1,\"name\":\"Demo\",\"entry\":\"main.nyx\"}").is_err());
        assert!(ProjectManifest::parse("{\"format\":\"nyxo.project\",\"format_version\":1,\"name\":\"demo\",\"entry\":\"main.txt\"}").is_err());
    }

    #[test]
    fn safe_relative_rejects_traversal() {
        assert!(safe_relative("main.nyx").is_some());
        assert!(safe_relative("pkg/util.nyx").is_some());
        assert!(safe_relative("../x").is_none());
        assert!(safe_relative("/abs").is_none());
        assert!(safe_relative("a//b").is_none());
        assert!(safe_relative("a\\b").is_none());
        assert!(safe_relative("C:evil").is_none());
    }

    #[test]
    fn sha256_hex_matches_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
