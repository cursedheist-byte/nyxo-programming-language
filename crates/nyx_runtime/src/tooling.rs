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
        let mut entries =
            fs::read_dir(dir).map_err(|e| format!("cannot read `{}`: {}", dir.display(), e))?;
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
            if top
                && matches!(
                    file_name.as_str(),
                    MANIFEST_FILE | "README.md" | DEPLOY_MANIFEST_FILE
                )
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
    let meta =
        fs::metadata(path).map_err(|e| format!("cannot read `{}`: {}", path.display(), e))?;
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
            let bytes =
                fs::read(src).map_err(|e| format!("cannot read `{}`: {}", src.display(), e))?;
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
            let bytes = fs::read(&produced).map_err(|e| {
                format!(
                    "cannot read built executable `{}`: {}",
                    produced.display(),
                    e
                )
            })?;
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
                format!(
                    "#!/bin/sh\nexec \"$(dirname \"$0\")/app/{}\" \"$@\"\n",
                    exe_name
                ),
            )
        }
        None => (
            format!("@echo off\r\nnyxo run \"%~dp0app\\{}\" %*\r\n", entry_win),
            format!(
                "#!/bin/sh\nexec nyxo run \"$(dirname \"$0\")/app/{}\" \"$@\"\n",
                entry
            ),
        ),
    };
    if let Err(e) = fs::write(output.join("run.cmd"), run_cmd)
        .and_then(|_| fs::write(output.join("run.sh"), run_sh))
    {
        clear_dir(&output);
        return Err(format!(
            "cannot write launchers in `{}`: {}",
            output.display(),
            e
        ));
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
    let path =
        safe_relative(rel).ok_or_else(|| format!("unsafe path `{}` in deploy manifest", rel))?;
    let bytes = expected_bytes
        .filter(|n| *n >= 0)
        .ok_or_else(|| format!("deploy manifest entry `{}` has no valid `bytes`", label))?
        as u64;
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
            return Err(format!("bundle file `{}` must not be a symlink", label));
        }
        if i + 1 == component_count {
            if !meta.is_file() {
                return Err(format!("bundle file `{}` must be a regular file", label));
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
    let format =
        json_str(&j, "format").ok_or_else(|| "deploy manifest is missing `format`".to_string())?;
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
    let aot = json_bool(&j, "aot").ok_or_else(|| "deploy manifest is missing `aot`".to_string())?;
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
                (
                    "opencl_c_version".into(),
                    Json::str(d.opencl_c_version.clone()),
                ),
                ("compute_units".into(), Json::int(d.compute_units as i64)),
                ("max_clock_mhz".into(), Json::int(d.max_clock_mhz as i64)),
                (
                    "global_memory_bytes".into(),
                    Json::int(d.global_memory_bytes as i64),
                ),
                (
                    "compiler_available".into(),
                    Json::Bool(d.compiler_available),
                ),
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
                (
                    "compute_capability".into(),
                    device_cc_string(d.compute_capability),
                ),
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
                        Json::str(format!(
                            "`{}` is not a project or bundle directory",
                            p.display()
                        )),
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
                        (
                            "files_checked".into(),
                            Json::int(report.files_checked as i64),
                        ),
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
        let devices = cuda
            .get("devices")
            .and_then(|v| v.as_array())
            .unwrap_or(&[]);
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
            for key in [
                "name",
                "entry",
                "version",
                "files_checked",
                "bytes_total",
                "aot",
                "error",
            ] {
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

// ---------------------------------------------------------------------------
// `nyxo ai ...`: project scaffold, diagnostics and native benchmark suite
// ---------------------------------------------------------------------------

const AI_POINTS_CSV: &str = "x1,x2,label\n\
0.0,0.0,0\n0.1,0.2,0\n0.2,0.1,0\n0.3,0.0,0\n0.0,0.3,0\n0.2,0.3,0\n0.1,0.1,0\n0.3,0.2,0\n\
1.0,1.0,1\n1.1,0.9,1\n0.9,1.1,1\n1.2,1.0,1\n1.0,1.2,1\n1.1,1.1,1\n0.9,0.9,1\n1.2,0.8,1\n";

const AI_MAIN_TEMPLATE: &str = r#"# {NAME}: the NYXO four-line AI workflow.
import nyxo.ai as ai

model = ai.Sequential([ai.Dense(2, 16), ai.ReLU(), ai.Dense(16, 2)])
model.compile(optimizer=ai.AdamW(lr=0.02), loss=ai.CrossEntropy())
data = ai.Dataset.from_csv("data/points.csv", target="label")
history = model.fit(data, epochs=40, batch_size=8, verbose=False)
print("final loss:", round(history["loss"][-1], 4))
print("accuracy:", history["accuracy"][-1])
model.save("model.nyxk")
"#;

const AI_TRAIN_TEMPLATE: &str = r#"# {NAME}: training entry point for `nyxo ai train train.nyx --epochs 5 ...`.
import nyxo.ai as ai


def train(epochs=40, batch_size=8, lr=0.02, checkpoint=None, resume=None, quiet=False):
    model = ai.Sequential([ai.Dense(2, 16), ai.ReLU(), ai.Dense(16, 2)])
    model.compile(optimizer=ai.AdamW(lr=lr), loss=ai.CrossEntropy())
    data = ai.Dataset.from_csv("data/points.csv", target="label")
    history = model.fit(
        data,
        epochs=epochs,
        batch_size=batch_size,
        verbose=(not quiet),
        checkpoint=checkpoint,
        resume=resume,
    )
    final_loss = history["loss"][-1]
    final_acc = history["accuracy"][-1]
    if checkpoint is not None:
        model.save(checkpoint)
    print("final loss:", round(final_loss, 4))
    print("accuracy:", final_acc)
    return {"loss": final_loss, "accuracy": final_acc}
"#;

const AI_INFER_TEMPLATE: &str = r#"# {NAME}: inference entry point for `nyxo ai infer infer.nyx --input "0.1,0.1"`.
import nyxo.ai as ai


def infer(input="0.1,0.1", checkpoint="model.nyxk"):
    model = ai.load_model(checkpoint)
    parts = input.split(",")
    if len(parts) != 2:
        raise ValueError("input must be two comma-separated numbers, e.g. 0.1,0.1")
    row = [float(parts[0].strip()), float(parts[1].strip())]
    data = ai.Dataset.from_arrays([row], [0])
    proba = model.predict_proba(data).tolist()[0]
    if proba[1] > proba[0]:
        return 1
    return 0
"#;

const AI_TEST_NYX: &str = r#"import nyxo.ai as ai
assert hasattr(ai, "Sequential")
assert hasattr(ai, "Dataset")
print("ai ok")
"#;

fn ai_project_readme(name: &str) -> String {
    AI_README_TEMPLATE.replace("{NAME}", name)
}

const AI_README_TEMPLATE: &str = r#"# {NAME}

A NYXO AI project created with `nyxo ai init`.

## The four-line workflow

```python
import nyxo.ai as ai
model = ai.Sequential([ai.Dense(2, 16), ai.ReLU(), ai.Dense(16, 2)])
model.compile(optimizer=ai.AdamW(lr=0.02), loss=ai.CrossEntropy())
data = ai.Dataset.from_csv("data/points.csv", target="label")
history = model.fit(data, epochs=40, batch_size=8, verbose=False)
```

## Layout

- `nyxo.json` - project manifest (`format: nyxo.project`, format version 1)
- `main.nyx` - the four-line workflow; trains and writes `model.nyxk`
- `train.nyx` - defines `train(epochs=..., batch_size=..., lr=..., checkpoint=..., resume=..., quiet=False)`
- `infer.nyx` - defines `infer(input="0.1,0.1", checkpoint="model.nyxk")`
- `data/points.csv` - small two-class tabular dataset
- `tests/api.nyx` - recorded-output case for `nyxo test tests`

## Commands

```sh
nyxo ai check main.nyx train.nyx infer.nyx
nyxo run main.nyx
nyxo ai train train.nyx --epochs 5 --checkpoint model.nyxk
nyxo ai infer infer.nyx --input "0.1,0.2" --checkpoint model.nyxk
nyxo ai devices
nyxo ai doctor .
nyxo ai benchmark --quick
```
"#;

/// Create a minimal AI project for `nyxo ai init`.  Writes `nyxo.json`,
/// `main.nyx`, `train.nyx`, `infer.nyx`, `data/points.csv`, `tests/api.nyx` +
/// `tests/api.expected`, `README.md` and `.gitignore`.
pub fn ai_scaffold(dir: &Path, name: Option<&str>) -> Result<ScaffoldResult, String> {
    let final_name = match name {
        Some(n) => {
            validate_name(n)?;
            n.to_string()
        }
        None => derive_name(
            dir.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("nyxo-ai"),
        ),
    };
    if dir.exists() {
        if !dir.is_dir() {
            return Err(format!("`{}` exists and is not a directory", dir.display()));
        }
        let mut entries =
            fs::read_dir(dir).map_err(|e| format!("cannot read `{}`: {}", dir.display(), e))?;
        if entries.next().is_some() {
            return Err(format!(
                "directory `{}` already exists and is not empty",
                dir.display()
            ));
        }
    }
    fs::create_dir_all(dir.join("data"))
        .map_err(|e| format!("cannot create `{}`: {}", dir.display(), e))?;
    fs::create_dir_all(dir.join("tests"))
        .map_err(|e| format!("cannot create `{}`: {}", dir.display(), e))?;

    let manifest = ProjectManifest {
        name: final_name.clone(),
        version: "0.1.0".to_string(),
        description: format!("{} AI project", final_name),
        entry: "main.nyx".to_string(),
    };
    let files: Vec<(&str, String)> = vec![
        (MANIFEST_FILE, manifest.to_json_string()),
        ("main.nyx", AI_MAIN_TEMPLATE.replace("{NAME}", &final_name)),
        (
            "train.nyx",
            AI_TRAIN_TEMPLATE.replace("{NAME}", &final_name),
        ),
        (
            "infer.nyx",
            AI_INFER_TEMPLATE.replace("{NAME}", &final_name),
        ),
        ("data/points.csv", AI_POINTS_CSV.to_string()),
        ("tests/api.nyx", AI_TEST_NYX.to_string()),
        ("tests/api.expected", "ai ok\n".to_string()),
        ("README.md", ai_project_readme(&final_name)),
        (".gitignore", "dist/\n.nyxo/\n__pycache__/\n".to_string()),
    ];
    let mut written: Vec<String> = Vec::new();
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

/// `nyxo ai doctor`: the base environment report plus an honest `ai` section
/// (modules, devices, backends, formats and media support).
pub fn ai_doctor_report(path: Option<&Path>) -> (Json, bool) {
    use crate::ai::nyxo::device::device_records;
    let (base, ok) = doctor_report(path);
    let opencl_available = base
        .get("opencl_gpu")
        .and_then(|g| g.get("available"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let devices: Vec<Json> = device_records()
        .into_iter()
        .map(|d| {
            Json::Object(vec![
                ("name".into(), Json::str(d.name)),
                ("type".into(), Json::str(d.kind)),
                (
                    "usable_for_training".into(),
                    Json::Bool(d.usable_for_training),
                ),
                ("reason".into(), Json::str(d.reason)),
            ])
        })
        .collect();
    let modules: Vec<Json> = crate::ai::nyxo::SUBMODULES
        .iter()
        .map(|m| Json::str(*m))
        .collect();
    let ai = Json::Object(vec![
        ("api".into(), Json::str("nyxo.ai")),
        ("schema_version".into(), Json::int(1)),
        ("four_line_workflow".into(), Json::Bool(true)),
        ("training_device".into(), Json::str("cpu")),
        ("modules".into(), Json::Array(modules)),
        ("devices".into(), Json::Array(devices)),
        (
            "backends".into(),
            Json::Object(vec![
                ("native_cpu".into(), Json::Bool(true)),
                ("opencl_inference".into(), Json::Bool(opencl_available)),
                ("cuda_tensors".into(), Json::Bool(false)),
                ("vulkan".into(), Json::Bool(false)),
                ("directml".into(), Json::Bool(false)),
            ]),
        ),
        (
            "formats".into(),
            Json::Object(vec![
                ("nyxo_checkpoint".into(), Json::str("nyxo.model.v1")),
                ("safetensors".into(), Json::Bool(true)),
                ("gguf".into(), Json::Bool(true)),
                ("onnx".into(), Json::Bool(true)),
                ("tokenizer_json".into(), Json::Bool(true)),
            ]),
        ),
        (
            "media".into(),
            Json::Array(vec![
                Json::str("png"),
                Json::str("bmp"),
                Json::str("ppm"),
                Json::str("pgm"),
                Json::str("wav"),
                Json::str("avi"),
            ]),
        ),
        (
            "limitations".into(),
            Json::Array(vec![
                Json::str("tensor/autograd/training execution is CPU-only in this build"),
                Json::str("no compiled CUDA tensor kernels; CUDA is probe-only"),
                Json::str("OpenCL is an inference-only graph backend (nyx_ai.graph.compile_gpu)"),
                Json::str("images: PNG/BMP/PPM/PGM only (JPEG/WebP/GIF unsupported); audio: WAV only; video: uncompressed 24-bit AVI only"),
            ]),
        ),
    ]);
    let report = match base {
        Json::Object(mut entries) => {
            entries.push(("ai".into(), ai));
            Json::Object(entries)
        }
        other => other,
    };
    (report, ok)
}

fn json_str_list(j: &Json, key: &str) -> String {
    match j.get(key) {
        Some(Json::Array(items)) => items
            .iter()
            .filter_map(|v| v.as_str())
            .collect::<Vec<_>>()
            .join(", "),
        _ => String::new(),
    }
}

/// Human-readable rendering of [`ai_doctor_report`].
pub fn ai_doctor_text(report: &Json) -> String {
    let mut out = doctor_text(report);
    if let Some(ai) = report.get("ai") {
        out.push_str("ai runtime: nyxo.ai (four-line workflow: ");
        out.push_str(if json_bool(ai, "four_line_workflow").unwrap_or(false) {
            "yes"
        } else {
            "no"
        });
        out.push_str(")\n");
        out.push_str(&format!("ai modules: {}\n", json_str_list(ai, "modules")));
        out.push_str(&format!(
            "ai training device: {}\n",
            json_str(ai, "training_device").unwrap_or("?")
        ));
        if let Some(Json::Object(entries)) = ai.get("backends") {
            out.push_str("ai backends:");
            for (k, v) in entries {
                out.push_str(&format!(
                    " {}={}",
                    k,
                    if v.as_bool().unwrap_or(false) {
                        "yes"
                    } else {
                        "no"
                    }
                ));
            }
            out.push('\n');
        }
        if let Some(Json::Object(entries)) = ai.get("formats") {
            out.push_str("ai formats:");
            for (k, v) in entries {
                match v {
                    Json::Str(s) => out.push_str(&format!(" {}={}", k, s)),
                    other => out.push_str(&format!(
                        " {}={}",
                        k,
                        if other.as_bool().unwrap_or(false) {
                            "yes"
                        } else {
                            "no"
                        }
                    )),
                }
            }
            out.push('\n');
        }
        out.push_str(&format!("ai media: {}\n", json_str_list(ai, "media")));
        out.push_str(&format!(
            "ai limitations: {}\n",
            json_str_list(ai, "limitations")
        ));
    }
    out
}

fn bench_timing(
    reps: usize,
    mut f: impl FnMut() -> Result<(), String>,
) -> Result<(f64, f64), String> {
    f()?;
    let mut total = 0.0f64;
    let mut best = f64::MAX;
    for _ in 0..reps {
        let start = std::time::Instant::now();
        f()?;
        let dt = start.elapsed().as_secs_f64();
        total += dt;
        if dt < best {
            best = dt;
        }
    }
    let n = reps.max(1) as f64;
    Ok((total / n * 1000.0, best * 1000.0))
}

fn bench_row(
    name: &str,
    reps: usize,
    mean_ms: f64,
    min_ms: f64,
    metric: &str,
    value: f64,
    unit: &str,
) -> Json {
    Json::Object(vec![
        ("name".into(), Json::str(name)),
        ("reps".into(), Json::int(reps as i64)),
        ("mean_ms".into(), Json::float(mean_ms)),
        ("min_ms".into(), Json::float(min_ms)),
        ("metric".into(), Json::str(metric)),
        ("value".into(), Json::float(value)),
        ("unit".into(), Json::str(unit)),
    ])
}

fn bench_matmul(n: usize, reps: usize) -> Result<Json, String> {
    use nyx_autograd::{ops, Var};
    use nyx_tensor::Tensor;
    let size = n * n;
    let mut av = vec![0f32; size];
    let mut bv = vec![0f32; size];
    for i in 0..size {
        av[i] = (((i * 37) % 101) as f32 - 50.0) / 64.0;
        bv[i] = (((i * 53 + 7) % 97) as f32 - 48.0) / 64.0;
    }
    let a = Var::leaf(Tensor::from_slice_f32(&[n, n], &av).map_err(|e| e.to_string())?);
    let b = Var::leaf(Tensor::from_slice_f32(&[n, n], &bv).map_err(|e| e.to_string())?);
    let (mean, min) = bench_timing(reps, || {
        let out = ops::matmul(&a, &b).map_err(|e| e.to_string())?;
        std::hint::black_box(out.data().shape());
        Ok(())
    })?;
    let gflops = (2.0 * (n as f64).powi(3)) / (mean / 1000.0) / 1e9;
    Ok(bench_row(
        &format!("matmul.f32.{}x{}", n, n),
        reps,
        mean,
        min,
        "throughput",
        gflops,
        "GFLOP/s",
    ))
}

fn bench_softmax(rows: usize, cols: usize, reps: usize) -> Result<Json, String> {
    use nyx_autograd::{ops, Var};
    use nyx_tensor::Tensor;
    let mut xv = vec![0f32; rows * cols];
    for (i, slot) in xv.iter_mut().enumerate() {
        *slot = (((i * 17) % 89) as f32 - 44.0) / 16.0;
    }
    let x = Var::leaf(Tensor::from_slice_f32(&[rows, cols], &xv).map_err(|e| e.to_string())?);
    let (mean, min) = bench_timing(reps, || {
        let out = ops::softmax(&x, -1).map_err(|e| e.to_string())?;
        std::hint::black_box(out.data().shape());
        Ok(())
    })?;
    let rate = (rows * cols) as f64 / (mean / 1000.0) / 1e6;
    Ok(bench_row(
        &format!("softmax.f32.{}x{}", rows, cols),
        reps,
        mean,
        min,
        "throughput",
        rate,
        "M element/s",
    ))
}

fn bench_layernorm(rows: usize, cols: usize, reps: usize) -> Result<Json, String> {
    use nyx_autograd::{ops, Var};
    use nyx_tensor::Tensor;
    let mut xv = vec![0f32; rows * cols];
    for (i, slot) in xv.iter_mut().enumerate() {
        *slot = (((i * 13) % 83) as f32 - 41.0) / 16.0;
    }
    let x = Var::leaf(Tensor::from_slice_f32(&[rows, cols], &xv).map_err(|e| e.to_string())?);
    let (mean, min) = bench_timing(reps, || {
        let out = ops::layer_norm(&x, &[cols], None, None, 1e-5).map_err(|e| e.to_string())?;
        std::hint::black_box(out.data().shape());
        Ok(())
    })?;
    let rate = (rows * cols) as f64 / (mean / 1000.0) / 1e6;
    Ok(bench_row(
        &format!("layernorm.f32.{}x{}", rows, cols),
        reps,
        mean,
        min,
        "throughput",
        rate,
        "M element/s",
    ))
}

fn bench_mlp_step(reps: usize) -> Result<Json, String> {
    use nyx_autograd::Var;
    use nyx_nn::layers::{Linear, Module, ReLU, Sequential};
    use nyx_nn::losses;
    use nyx_nn::optim::{AdamW, Optimizer};
    use nyx_tensor::{DType, Tensor};
    let batch = 32usize;
    let layers: Vec<Box<dyn Module>> = vec![
        Box::new(Linear::new(32, 64, true, DType::F32, 11).map_err(|e| e.to_string())?),
        Box::new(ReLU),
        Box::new(Linear::new(64, 10, true, DType::F32, 12).map_err(|e| e.to_string())?),
    ];
    let model = Sequential::new(layers);
    let params = model.parameters();
    let mut opt = AdamW::new(params, 0.001).map_err(|e| e.to_string())?;
    let mut xv = vec![0f32; batch * 32];
    for (i, slot) in xv.iter_mut().enumerate() {
        *slot = (((i * 29) % 67) as f32 - 33.0) / 32.0;
    }
    let x = Var::leaf(Tensor::from_slice_f32(&[batch, 32], &xv).map_err(|e| e.to_string())?);
    let yv: Vec<i64> = (0..batch).map(|i| (i % 10) as i64).collect();
    let targets = Tensor::from_slice_i64(&[batch], &yv).map_err(|e| e.to_string())?;
    let (mean, min) = bench_timing(reps, || {
        opt.zero_grad();
        let logits = model.forward(&x).map_err(|e| e.to_string())?;
        let loss = losses::cross_entropy_loss(&logits, &targets, None, "mean")
            .map_err(|e| e.to_string())?;
        loss.backward().map_err(|e| e.to_string())?;
        opt.step();
        std::hint::black_box(loss.item_f64().unwrap_or(0.0));
        Ok(())
    })?;
    let sps = batch as f64 / (mean / 1000.0);
    Ok(bench_row(
        "mlp.train_step.b32",
        reps,
        mean,
        min,
        "throughput",
        sps,
        "samples/s",
    ))
}

/// Compact native benchmark suite behind `nyxo ai benchmark`
/// (quick: 5 timed reps per row; full: 30 reps plus a 512x512 matmul).
pub fn ai_benchmark_report(quick: bool) -> Json {
    let mut rows: Vec<Json> = Vec::new();
    let mut errors: Vec<Json> = Vec::new();
    let reps = if quick { 5 } else { 30 };
    let mut push =
        |res: Result<Json, String>, rows: &mut Vec<Json>, errors: &mut Vec<Json>| match res {
            Ok(r) => rows.push(r),
            Err(e) => errors.push(Json::str(e)),
        };
    push(bench_matmul(256, reps), &mut rows, &mut errors);
    push(bench_softmax(256, 512, reps), &mut rows, &mut errors);
    push(bench_layernorm(256, 512, reps), &mut rows, &mut errors);
    push(bench_mlp_step(reps), &mut rows, &mut errors);
    if !quick {
        push(bench_matmul(512, 10), &mut rows, &mut errors);
    }
    Json::Object(vec![
        ("suite".into(), Json::str("nyxo.ai native benchmark")),
        (
            "mode".into(),
            Json::str(if quick { "quick" } else { "full" }),
        ),
        ("warmup".into(), Json::int(1)),
        ("rows".into(), Json::Array(rows)),
        ("errors".into(), Json::Array(errors)),
    ])
}

/// Human-readable table for [`ai_benchmark_report`].
pub fn ai_benchmark_text(report: &Json) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{} ({}, 1 warm-up iteration per row, single-threaded default pool)\n",
        json_str(report, "suite").unwrap_or("nyxo.ai native benchmark"),
        json_str(report, "mode").unwrap_or("quick")
    ));
    out.push_str(&format!(
        "{:<24} {:>5} {:>10} {:>10} {:>12} {:>14}\n",
        "benchmark", "reps", "mean ms", "min ms", "metric", "value"
    ));
    if let Some(Json::Array(rows)) = report.get("rows") {
        for row in rows {
            let mean = row.get("mean_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let min = row.get("min_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let reps = row.get("reps").and_then(|v| v.as_i64()).unwrap_or(0);
            let value = row.get("value").and_then(|v| v.as_f64()).unwrap_or(0.0);
            out.push_str(&format!(
                "{:<24} {:>5} {:>10.3} {:>10.3} {:>12} {:>8.3} {}\n",
                json_str(row, "name").unwrap_or(""),
                reps,
                mean,
                min,
                json_str(row, "metric").unwrap_or(""),
                value,
                json_str(row, "unit").unwrap_or("")
            ));
        }
    }
    if let Some(Json::Array(errs)) = report.get("errors") {
        for e in errs {
            out.push_str(&format!("error: {}\n", e.as_str().unwrap_or("?")));
        }
    }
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

    #[test]
    fn ai_scaffold_writes_project_and_refuses_overwrite() {
        let dir = std::env::temp_dir().join(format!("nyxo_ai_scaffold_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let r = ai_scaffold(&dir, Some("demo-ai")).expect("scaffold");
        assert_eq!(r.name, "demo-ai");
        for f in [
            "nyxo.json",
            "main.nyx",
            "train.nyx",
            "infer.nyx",
            "data/points.csv",
            "tests/api.nyx",
            "README.md",
            ".gitignore",
        ] {
            assert!(
                r.files.iter().any(|x| x == f),
                "missing scaffold file {}",
                f
            );
            assert!(dir.join(f).exists());
        }
        let main = std::fs::read_to_string(dir.join("main.nyx")).unwrap();
        assert!(main.contains("import nyxo.ai as ai"));
        assert!(main.contains("model.fit("));
        let again = ai_scaffold(&dir, None);
        assert!(again.is_err());
        let bad = std::env::temp_dir().join("nyxo_ai_scaffold_bad");
        assert!(ai_scaffold(&bad, Some("../evil")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ai_doctor_reports_ai_section() {
        let (report, _ok) = ai_doctor_report(None);
        let ai = report.get("ai").expect("ai object");
        assert_eq!(ai.get("api").and_then(|v| v.as_str()), Some("nyxo.ai"));
        assert_eq!(
            ai.get("four_line_workflow").and_then(|v| v.as_bool()),
            Some(true)
        );
        let modules = ai
            .get("modules")
            .and_then(|v| v.as_array())
            .expect("modules");
        assert!(modules.len() >= 15);
        let devices = ai
            .get("devices")
            .and_then(|v| v.as_array())
            .expect("devices");
        assert!(!devices.is_empty());
        let media = ai.get("media").and_then(|v| v.as_array()).expect("media");
        let names: Vec<&str> = media.iter().filter_map(|v| v.as_str()).collect();
        assert!(names.contains(&"png") && names.contains(&"wav") && names.contains(&"avi"));
        assert!(
            !names.contains(&"jpeg"),
            "JPEG is rejected by nyx_media and must not be advertised"
        );
        let text = ai_doctor_text(&report);
        assert!(text.contains("ai runtime: nyxo.ai"));
        assert!(text.contains("images: PNG/BMP/PPM/PGM only (JPEG/WebP/GIF unsupported)"));
        // JSON round-trips through the stringifier.
        assert!(report.stringify().starts_with('{'));
    }

    #[test]
    fn ai_benchmark_quick_reports_rows() {
        let report = ai_benchmark_report(true);
        assert_eq!(report.get("mode").and_then(|v| v.as_str()), Some("quick"));
        let rows = report.get("rows").and_then(|v| v.as_array()).expect("rows");
        assert!(rows.len() >= 4, "expected at least four benchmark rows");
        for r in rows {
            assert!(r.get("name").is_some());
            assert!(r.get("reps").and_then(|v| v.as_i64()) == Some(5));
            assert!(r.get("unit").is_some());
        }
        let errors = report
            .get("errors")
            .and_then(|v| v.as_array())
            .expect("errors");
        assert!(errors.is_empty(), "benchmark errors: {:?}", errors);
        let text = ai_benchmark_text(&report);
        assert!(text.contains("matmul.f32.256x256"));
    }
}
