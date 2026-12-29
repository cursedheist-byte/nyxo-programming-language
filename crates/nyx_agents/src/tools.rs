//! Tool registration, capability/permission policies, sandboxing, approvals,
//! retries, timeouts, cancellation and audit logging.
//!
//! Security model:
//! * Only explicitly registered tools can be called; anything else is denied.
//! * Every tool declares the [`Capability`] set it needs.  A [`ToolPolicy`]
//!   must allow each capability, otherwise the call is refused.  The default
//!   policy only allows [`Capability::Compute`].
//! * File-system capabilities require a [`SandboxPolicy`], and the built-in
//!   file tools resolve every path through it (no `..`, no absolute paths, no
//!   symlink escapes).
//! * Tools marked `requires_approval` cannot run unless an approval handler is
//!   installed and returns `true`.
//! * Every call (including denials and validation failures) is recorded in an
//!   [`AuditLog`] with credentials redacted.

use std::collections::HashMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nyx_json::Json;

use crate::schema::{self, object_schema, simple_schema};
use crate::{AgentError, Result};

// ---------------------------------------------------------------------------
// Capabilities, specs and context
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Capability {
    Compute,
    ReadFiles,
    WriteFiles,
    Network,
}

impl Capability {
    pub fn as_str(self) -> &'static str {
        match self {
            Capability::Compute => "compute",
            Capability::ReadFiles => "read_files",
            Capability::WriteFiles => "write_files",
            Capability::Network => "network",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON schema for the arguments object.
    pub parameters: Json,
    pub capabilities: Vec<Capability>,
}

impl ToolSpec {
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Json,
        capabilities: Vec<Capability>,
    ) -> ToolSpec {
        ToolSpec {
            name: name.into(),
            description: description.into(),
            parameters,
            capabilities,
        }
    }
}

/// Cooperative cancellation token shared between callers, agents and tools.
/// Child tokens created with [`CancellationToken::child`] are cancelled when
/// any ancestor is cancelled; cancelling a child never cancels its parent.
#[derive(Clone, Debug)]
pub struct CancellationToken {
    inner: Arc<TokenInner>,
}

#[derive(Debug)]
struct TokenInner {
    flag: AtomicBool,
    parent: Option<Arc<TokenInner>>,
}

impl Default for CancellationToken {
    fn default() -> Self {
        CancellationToken::new()
    }
}

impl CancellationToken {
    pub fn new() -> CancellationToken {
        CancellationToken {
            inner: Arc::new(TokenInner {
                flag: AtomicBool::new(false),
                parent: None,
            }),
        }
    }
    pub fn cancel(&self) {
        self.inner.flag.store(true, Ordering::SeqCst);
    }
    pub fn is_cancelled(&self) -> bool {
        let mut cur = Some(&self.inner);
        while let Some(t) = cur {
            if t.flag.load(Ordering::SeqCst) {
                return true;
            }
            cur = t.parent.as_ref();
        }
        false
    }
    /// Derive a child token that is cancelled whenever this token (or any of
    /// its ancestors) is cancelled.
    pub fn child(&self) -> CancellationToken {
        CancellationToken {
            inner: Arc::new(TokenInner {
                flag: AtomicBool::new(false),
                parent: Some(Arc::clone(&self.inner)),
            }),
        }
    }
}

/// Per-call context: cancellation, absolute deadline and cooperative checks.
#[derive(Clone, Debug, Default)]
pub struct CallContext {
    pub cancel: CancellationToken,
    pub deadline: Option<Instant>,
}

impl CallContext {
    pub fn new() -> CallContext {
        CallContext::default()
    }
    pub fn with_cancel(cancel: CancellationToken) -> CallContext {
        CallContext {
            cancel,
            deadline: None,
        }
    }
    pub fn with_timeout(timeout: Duration) -> CallContext {
        CallContext {
            cancel: CancellationToken::new(),
            deadline: Some(Instant::now() + timeout),
        }
    }
    pub fn with_deadline(cancel: CancellationToken, deadline: Option<Instant>) -> CallContext {
        CallContext { cancel, deadline }
    }
    pub fn is_expired(&self) -> bool {
        self.deadline.map_or(false, |d| Instant::now() >= d)
    }
    pub fn remaining(&self) -> Option<Duration> {
        self.deadline
            .map(|d| d.saturating_duration_since(Instant::now()))
    }
    /// Check cancellation and deadline; returns [`AgentError::Cancelled`] or
    /// [`AgentError::Timeout`].
    pub fn check(&self) -> Result<()> {
        if self.cancel.is_cancelled() {
            return Err(AgentError::Cancelled("operation cancelled".to_string()));
        }
        if self.is_expired() {
            return Err(AgentError::Timeout("deadline exceeded".to_string()));
        }
        Ok(())
    }
    /// Derive a context with an additional relative timeout (the tighter of the
    /// existing deadline and `now + timeout_ms`).
    pub fn nest_timeout(&self, timeout_ms: Option<u64>) -> CallContext {
        let mut ctx = self.clone();
        if let Some(ms) = timeout_ms {
            let d = Instant::now() + Duration::from_millis(ms);
            ctx.deadline = Some(match ctx.deadline {
                Some(existing) if existing < d => existing,
                _ => d,
            });
        }
        ctx
    }
    /// Derive a child context with a linked cancellation token and an optional
    /// tighter relative timeout.
    pub fn child(&self, timeout_ms: Option<u64>) -> CallContext {
        let mut ctx = self.nest_timeout(timeout_ms);
        ctx.cancel = self.cancel.child();
        ctx
    }
}

// ---------------------------------------------------------------------------
// Sandboxing
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct SandboxPolicy {
    pub read_roots: Vec<PathBuf>,
    pub write_roots: Vec<PathBuf>,
    pub allow_network: bool,
    /// Maximum bytes a single tool call may read or write.
    pub max_bytes: usize,
}

fn has_unsafe_component(path: &Path) -> bool {
    path.components().any(|c| {
        matches!(
            c,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    })
}

impl SandboxPolicy {
    /// Sandbox rooted at `root`, read-only, 1 MiB limit.
    pub fn new(root: impl AsRef<Path>) -> Result<SandboxPolicy> {
        let canonical = fs::canonicalize(root.as_ref()).map_err(|e| {
            AgentError::Invalid(format!(
                "cannot canonicalize sandbox root '{}': {}",
                root.as_ref().display(),
                e
            ))
        })?;
        if !canonical.is_dir() {
            return Err(AgentError::Invalid(format!(
                "sandbox root '{}' is not a directory",
                canonical.display()
            )));
        }
        Ok(SandboxPolicy {
            read_roots: vec![canonical.clone()],
            write_roots: Vec::new(),
            allow_network: false,
            max_bytes: 1024 * 1024,
        })
    }

    /// Sandbox with both read and write access to `root`.
    pub fn workspace(root: impl AsRef<Path>) -> Result<SandboxPolicy> {
        let mut p = SandboxPolicy::new(root)?;
        p.write_roots = p.read_roots.clone();
        Ok(p)
    }

    pub fn with_read_root(mut self, root: impl AsRef<Path>) -> Result<SandboxPolicy> {
        let c = fs::canonicalize(root.as_ref())
            .map_err(|e| AgentError::Invalid(format!("bad read root: {}", e)))?;
        self.read_roots.push(c);
        Ok(self)
    }

    pub fn with_write_root(mut self, root: impl AsRef<Path>) -> Result<SandboxPolicy> {
        let c = fs::canonicalize(root.as_ref())
            .map_err(|e| AgentError::Invalid(format!("bad write root: {}", e)))?;
        self.write_roots.push(c);
        Ok(self)
    }

    pub fn with_network(mut self, allow: bool) -> SandboxPolicy {
        self.allow_network = allow;
        self
    }

    pub fn with_max_bytes(mut self, max_bytes: usize) -> SandboxPolicy {
        self.max_bytes = max_bytes;
        self
    }

    fn relative(path: &str) -> Result<PathBuf> {
        if path.trim().is_empty() {
            return Err(AgentError::Validation("path must not be empty".to_string()));
        }
        if path.contains('\0') {
            return Err(AgentError::Validation("path contains NUL byte".to_string()));
        }
        let p = Path::new(path);
        if p.is_absolute() || has_unsafe_component(p) {
            return Err(AgentError::PermissionDenied(format!(
                "path '{}' escapes the sandbox",
                path
            )));
        }
        Ok(p.to_path_buf())
    }

    /// Resolve an existing readable path inside one of the read roots.
    pub fn resolve_read(&self, path: &str) -> Result<PathBuf> {
        let rel = SandboxPolicy::relative(path)?;
        for root in &self.read_roots {
            let cand = root.join(&rel);
            if cand.exists() {
                let canon = fs::canonicalize(&cand).map_err(|e| {
                    AgentError::PermissionDenied(format!("cannot resolve '{}': {}", path, e))
                })?;
                if canon.starts_with(root) {
                    return Ok(canon);
                }
                return Err(AgentError::PermissionDenied(format!(
                    "path '{}' resolves outside the sandbox",
                    path
                )));
            }
        }
        Err(AgentError::NotFound(format!(
            "path '{}' was not found in any sandbox root",
            path
        )))
    }

    /// Resolve a writable path inside the first write root (creating it in the
    /// returned canonical form without touching the disk).
    pub fn resolve_write(&self, path: &str) -> Result<PathBuf> {
        let rel = SandboxPolicy::relative(path)?;
        let root = self.write_roots.first().ok_or_else(|| {
            AgentError::PermissionDenied("sandbox is read-only (no write roots)".to_string())
        })?;
        if rel.file_name().is_none() || rel.as_os_str().is_empty() {
            return Err(AgentError::Validation(format!(
                "path '{}' does not name a file",
                path
            )));
        }
        let cand = root.join(&rel);
        // If the target or its nearest existing ancestor resolves through a
        // symlink we re-check containment on the canonical path.
        if cand.exists() {
            let canon = fs::canonicalize(&cand).map_err(|e| {
                AgentError::PermissionDenied(format!("cannot resolve '{}': {}", path, e))
            })?;
            if !canon.starts_with(root) {
                return Err(AgentError::PermissionDenied(format!(
                    "path '{}' resolves outside the sandbox",
                    path
                )));
            }
            return Ok(canon);
        }
        let mut ancestor = cand.parent().map(|p| p.to_path_buf());
        while let Some(a) = ancestor {
            if a.exists() {
                let canon = fs::canonicalize(&a).map_err(|e| {
                    AgentError::PermissionDenied(format!("cannot resolve '{}': {}", path, e))
                })?;
                if !canon.starts_with(root) {
                    return Err(AgentError::PermissionDenied(format!(
                        "path '{}' resolves outside the sandbox",
                        path
                    )));
                }
                let tail = cand.strip_prefix(&a).unwrap_or(Path::new(""));
                return Ok(canon.join(tail));
            }
            ancestor = a.parent().map(|p| p.to_path_buf());
        }
        // root exists and was canonicalized at construction, so this is only
        // reachable for degenerate paths.
        Ok(cand)
    }
}

// ---------------------------------------------------------------------------
// Policies, approvals, audit
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct RetryPolicy {
    pub max_attempts: usize,
    pub backoff_ms: u64,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        RetryPolicy {
            max_attempts: 1,
            backoff_ms: 0,
        }
    }
}

impl RetryPolicy {
    pub fn attempts(max_attempts: usize) -> RetryPolicy {
        RetryPolicy {
            max_attempts: max_attempts.max(1),
            backoff_ms: 0,
        }
    }
    pub fn with_backoff(mut self, backoff_ms: u64) -> RetryPolicy {
        self.backoff_ms = backoff_ms;
        self
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolPolicy {
    pub enabled: bool,
    pub allowed_capabilities: Vec<Capability>,
    pub requires_approval: bool,
    pub timeout_ms: Option<u64>,
    /// Maximum invocations of this tool per agent run (`None` = unlimited).
    pub max_calls: Option<usize>,
    pub retry: RetryPolicy,
    pub sandbox: Option<SandboxPolicy>,
}

impl Default for ToolPolicy {
    fn default() -> Self {
        ToolPolicy {
            enabled: true,
            allowed_capabilities: vec![Capability::Compute],
            requires_approval: false,
            timeout_ms: None,
            max_calls: None,
            retry: RetryPolicy::default(),
            sandbox: None,
        }
    }
}

impl ToolPolicy {
    pub fn compute() -> ToolPolicy {
        ToolPolicy::default()
    }
    /// Read-only file access inside `sandbox`.
    pub fn read_files(sandbox: SandboxPolicy) -> ToolPolicy {
        ToolPolicy {
            allowed_capabilities: vec![Capability::Compute, Capability::ReadFiles],
            sandbox: Some(sandbox),
            ..ToolPolicy::default()
        }
    }
    /// Read + write file access inside `sandbox`.
    pub fn read_write_files(sandbox: SandboxPolicy) -> ToolPolicy {
        ToolPolicy {
            allowed_capabilities: vec![
                Capability::Compute,
                Capability::ReadFiles,
                Capability::WriteFiles,
            ],
            sandbox: Some(sandbox),
            ..ToolPolicy::default()
        }
    }
    pub fn network(sandbox: Option<SandboxPolicy>) -> ToolPolicy {
        ToolPolicy {
            allowed_capabilities: vec![Capability::Compute, Capability::Network],
            sandbox,
            ..ToolPolicy::default()
        }
    }
    pub fn requires_approval(mut self) -> ToolPolicy {
        self.requires_approval = true;
        self
    }
    pub fn with_timeout_ms(mut self, ms: u64) -> ToolPolicy {
        self.timeout_ms = Some(ms);
        self
    }
    pub fn with_max_calls(mut self, max_calls: usize) -> ToolPolicy {
        self.max_calls = Some(max_calls);
        self
    }
    pub fn with_retry(mut self, retry: RetryPolicy) -> ToolPolicy {
        self.retry = retry;
        self
    }
    pub fn disabled(mut self) -> ToolPolicy {
        self.enabled = false;
        self
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ApprovalRequest {
    pub tool: String,
    pub description: String,
    pub arguments: Json,
}

/// Callback deciding whether a tool marked `requires_approval` may run.
/// A missing handler is treated as denial.
pub type ApprovalHandler = Arc<dyn Fn(&ApprovalRequest) -> bool + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuditOutcome {
    Ok,
    Error,
    Denied,
    ApprovalDenied,
    InvalidArgs,
    NotFound,
    Timeout,
    Cancelled,
}

impl AuditOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            AuditOutcome::Ok => "ok",
            AuditOutcome::Error => "error",
            AuditOutcome::Denied => "denied",
            AuditOutcome::ApprovalDenied => "approval_denied",
            AuditOutcome::InvalidArgs => "invalid_args",
            AuditOutcome::NotFound => "not_found",
            AuditOutcome::Timeout => "timeout",
            AuditOutcome::Cancelled => "cancelled",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AuditEntry {
    pub seq: u64,
    /// Run correlation id assigned by [`ToolRegistry::begin_run`]
    /// (0 = executed before the first `begin_run`).
    pub run: u64,
    pub tool: String,
    /// Redacted, truncated JSON arguments.
    pub arguments: String,
    pub outcome: AuditOutcome,
    pub attempts: usize,
    pub duration_ms: f64,
    pub error: Option<String>,
}

impl AuditEntry {
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("seq", Json::int(self.seq as i64));
        o.set("run", Json::int(self.run as i64));
        o.set("tool", Json::str(self.tool.clone()));
        o.set("arguments", Json::str(self.arguments.clone()));
        o.set("outcome", Json::str(self.outcome.as_str()));
        o.set("attempts", Json::int(self.attempts as i64));
        o.set("duration_ms", Json::float(self.duration_ms));
        o.set(
            "error",
            self.error.clone().map(Json::str).unwrap_or(Json::Null),
        );
        o
    }
}

fn sensitive_key(key: &str) -> bool {
    // Normalise case and separators so `api-key`, `X-API-Key` and `api.key`
    // are treated like `api_key`.
    let k: String = key
        .chars()
        .map(|c| match c {
            '-' | '.' | ' ' => '_',
            other => other.to_ascii_lowercase(),
        })
        .collect();
    [
        "api_key",
        "apikey",
        "token",
        "secret",
        "password",
        "passwd",
        "authorization",
        "credential",
        "cookie",
        "auth",
    ]
    .iter()
    .any(|needle| k.contains(needle))
        || k == "key"
        || k.ends_with("_key")
        || k == "pwd"
        || k.ends_with("_pwd")
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push_str("...(truncated)");
        out
    }
}

/// Recursively redact values of credential-looking object keys and truncate
/// long strings so audit logs never leak secrets.
pub fn redact_json(v: &Json) -> Json {
    match v {
        Json::Str(s) => Json::Str(truncate_chars(s, 160)),
        Json::Array(items) => Json::Array(items.iter().map(redact_json).collect()),
        Json::Object(entries) => Json::Object(
            entries
                .iter()
                .map(|(k, val)| {
                    if sensitive_key(k) {
                        (k.clone(), Json::str("[REDACTED]"))
                    } else {
                        (k.clone(), redact_json(val))
                    }
                })
                .collect(),
        ),
        other => other.clone(),
    }
}

pub fn redact_arguments_string(args: &Json) -> String {
    truncate_chars(&redact_json(args).stringify(), 512)
}

#[derive(Default)]
struct AuditLog {
    entries: Vec<AuditEntry>,
    next_seq: u64,
    max_entries: usize,
}

impl AuditLog {
    fn push(&mut self, mut entry: AuditEntry) -> AuditEntry {
        self.next_seq += 1;
        entry.seq = self.next_seq;
        let max = if self.max_entries == 0 {
            10_000
        } else {
            self.max_entries
        };
        if self.entries.len() >= max {
            let drop = self.entries.len() + 1 - max;
            self.entries.drain(0..drop);
        }
        self.entries.push(entry.clone());
        entry
    }
}

/// Event emitted around tool execution for observability / streaming UIs.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolEvent {
    pub run: u64,
    pub tool: String,
    pub ok: bool,
    pub outcome: AuditOutcome,
    pub attempts: usize,
    pub duration_ms: f64,
    pub error: Option<String>,
}

// ---------------------------------------------------------------------------
// Typed tool arguments
// ---------------------------------------------------------------------------

/// Typed accessors over the JSON object passed to a tool.
///
/// Schema validation has already run by the time a tool executes, but this
/// wrapper lets tools written with `register_fn` / `FnTool` extract fields
/// without hand-writing `get`/`as_str` chains and produces consistent
/// [`AgentError::Validation`] messages when a caller invokes the tool
/// directly or the schema is permissive.  Strings returned borrow from the
/// underlying arguments.
#[derive(Clone, Copy, Debug)]
pub struct ToolArgs<'a> {
    value: &'a Json,
}

impl<'a> ToolArgs<'a> {
    pub fn new(value: &'a Json) -> ToolArgs<'a> {
        ToolArgs { value }
    }

    /// The raw underlying JSON value.
    pub fn raw(&self) -> &'a Json {
        self.value
    }

    /// All argument keys (empty when the arguments are not an object).
    pub fn keys(&self) -> Vec<&'a str> {
        match self.value {
            Json::Object(entries) => entries.iter().map(|(k, _)| k.as_str()).collect(),
            _ => Vec::new(),
        }
    }

    /// True when the key exists and is not JSON `null`.
    pub fn has(&self, key: &str) -> bool {
        self.value.get(key).map_or(false, |v| !v.is_null())
    }

    /// Raw value for `key` (including `null`), if present.
    pub fn get(&self, key: &str) -> Option<&'a Json> {
        self.value.get(key)
    }

    /// Reject keys that are not in `allowed` (guards against typos and
    /// silently ignored parameters in hand-written tools).
    pub fn reject_unknown_keys(&self, allowed: &[&str]) -> Result<()> {
        for key in self.keys() {
            if !allowed.contains(&key) {
                return Err(AgentError::Validation(format!(
                    "unknown argument '{}'",
                    key
                )));
            }
        }
        Ok(())
    }

    fn required(&self, key: &str) -> Result<&'a Json> {
        match self.value.get(key) {
            Some(v) if !v.is_null() => Ok(v),
            _ => Err(AgentError::Validation(format!("'{}' is required", key))),
        }
    }

    fn optional(&self, key: &str) -> Option<&'a Json> {
        self.value.get(key).filter(|v| !v.is_null())
    }

    pub fn str(&self, key: &str) -> Result<&'a str> {
        self.required(key)?
            .as_str()
            .ok_or_else(|| AgentError::Validation(format!("'{}' must be a string", key)))
    }

    pub fn opt_str(&self, key: &str) -> Result<Option<&'a str>> {
        match self.optional(key) {
            None => Ok(None),
            Some(v) => v
                .as_str()
                .map(Some)
                .ok_or_else(|| AgentError::Validation(format!("'{}' must be a string", key))),
        }
    }

    pub fn bool(&self, key: &str) -> Result<bool> {
        self.required(key)?
            .as_bool()
            .ok_or_else(|| AgentError::Validation(format!("'{}' must be a boolean", key)))
    }

    pub fn opt_bool(&self, key: &str) -> Result<Option<bool>> {
        match self.optional(key) {
            None => Ok(None),
            Some(v) => v
                .as_bool()
                .map(Some)
                .ok_or_else(|| AgentError::Validation(format!("'{}' must be a boolean", key))),
        }
    }

    pub fn i64(&self, key: &str) -> Result<i64> {
        self.required(key)?
            .as_i64()
            .ok_or_else(|| AgentError::Validation(format!("'{}' must be an integer", key)))
    }

    pub fn opt_i64(&self, key: &str) -> Result<Option<i64>> {
        match self.optional(key) {
            None => Ok(None),
            Some(v) => v
                .as_i64()
                .map(Some)
                .ok_or_else(|| AgentError::Validation(format!("'{}' must be an integer", key))),
        }
    }

    pub fn u64(&self, key: &str) -> Result<u64> {
        let n = self.i64(key)?;
        if n < 0 {
            return Err(AgentError::Validation(format!(
                "'{}' must be a non-negative integer",
                key
            )));
        }
        Ok(n as u64)
    }

    pub fn opt_u64(&self, key: &str) -> Result<Option<u64>> {
        match self.opt_i64(key)? {
            None => Ok(None),
            Some(n) if n >= 0 => Ok(Some(n as u64)),
            Some(_) => Err(AgentError::Validation(format!(
                "'{}' must be a non-negative integer",
                key
            ))),
        }
    }

    pub fn usize(&self, key: &str) -> Result<usize> {
        usize::try_from(self.u64(key)?)
            .map_err(|_| AgentError::Validation(format!("'{}' is out of range", key)))
    }

    pub fn f64(&self, key: &str) -> Result<f64> {
        self.required(key)?
            .as_f64()
            .ok_or_else(|| AgentError::Validation(format!("'{}' must be a number", key)))
    }

    pub fn opt_f64(&self, key: &str) -> Result<Option<f64>> {
        match self.optional(key) {
            None => Ok(None),
            Some(v) => v
                .as_f64()
                .map(Some)
                .ok_or_else(|| AgentError::Validation(format!("'{}' must be a number", key))),
        }
    }

    pub fn array(&self, key: &str) -> Result<&'a [Json]> {
        self.required(key)?
            .as_array()
            .ok_or_else(|| AgentError::Validation(format!("'{}' must be an array", key)))
    }

    pub fn opt_array(&self, key: &str) -> Result<Option<&'a [Json]>> {
        match self.optional(key) {
            None => Ok(None),
            Some(v) => v
                .as_array()
                .map(Some)
                .ok_or_else(|| AgentError::Validation(format!("'{}' must be an array", key))),
        }
    }

    pub fn object(&self, key: &str) -> Result<&'a [(String, Json)]> {
        self.required(key)?
            .as_object()
            .ok_or_else(|| AgentError::Validation(format!("'{}' must be an object", key)))
    }

    pub fn opt_object(&self, key: &str) -> Result<Option<&'a [(String, Json)]>> {
        match self.optional(key) {
            None => Ok(None),
            Some(v) => v
                .as_object()
                .map(Some)
                .ok_or_else(|| AgentError::Validation(format!("'{}' must be an object", key))),
        }
    }

    /// Array of strings; any non-string element is a validation error.
    pub fn str_list(&self, key: &str) -> Result<Vec<&'a str>> {
        let items = self.array(key)?;
        let mut out = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            let s = item.as_str().ok_or_else(|| {
                AgentError::Validation(format!("'{}'[{}] must be a string", key, i))
            })?;
            out.push(s);
        }
        Ok(out)
    }

    pub fn opt_str_list(&self, key: &str) -> Result<Option<Vec<&'a str>>> {
        match self.optional(key) {
            None => Ok(None),
            Some(_) => self.str_list(key).map(Some),
        }
    }
}

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;
    fn call(&self, args: &Json, ctx: &CallContext) -> Result<Json>;
}

/// Closure-backed tool.
pub struct FnTool {
    spec: ToolSpec,
    f: Box<dyn Fn(&Json, &CallContext) -> Result<Json> + Send + Sync>,
}

impl FnTool {
    pub fn new<F>(spec: ToolSpec, f: F) -> FnTool
    where
        F: Fn(&Json, &CallContext) -> Result<Json> + Send + Sync + 'static,
    {
        FnTool {
            spec,
            f: Box::new(f),
        }
    }
}

impl Tool for FnTool {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }
    fn call(&self, args: &Json, ctx: &CallContext) -> Result<Json> {
        ctx.check()?;
        (self.f)(args, ctx)
    }
}

fn get_str<'a>(args: &'a Json, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| AgentError::Validation(format!("'{}' must be a string", key)))
}

fn out_of_space(msg: impl Into<String>) -> AgentError {
    AgentError::Validation(msg.into())
}

pub struct ReadFileTool {
    sandbox: SandboxPolicy,
}

impl ReadFileTool {
    pub fn new(sandbox: SandboxPolicy) -> ReadFileTool {
        ReadFileTool { sandbox }
    }
}

impl Tool for ReadFileTool {
    fn spec(&self) -> ToolSpec {
        let mut path = simple_schema("string");
        path.set("minLength", Json::int(1));
        let mut max_bytes = simple_schema("integer");
        max_bytes.set("minimum", Json::int(1));
        let params = object_schema(vec![("path", path), ("max_bytes", max_bytes)], &["path"]);
        ToolSpec::new(
            "read_file",
            "Read a UTF-8 text file inside the sandbox.",
            params,
            vec![Capability::ReadFiles],
        )
    }

    fn call(&self, args: &Json, ctx: &CallContext) -> Result<Json> {
        ctx.check()?;
        let rel = get_str(args, "path")?;
        let path = self.sandbox.resolve_read(rel)?;
        let meta = fs::metadata(&path)?;
        if !meta.is_file() {
            return Err(AgentError::Validation(format!("'{}' is not a file", rel)));
        }
        let mut limit = self.sandbox.max_bytes;
        if let Some(mb) = args.get("max_bytes").and_then(|v| v.as_i64()) {
            if mb < 1 {
                return Err(AgentError::Validation(
                    "max_bytes must be positive".to_string(),
                ));
            }
            limit = limit.min(mb as usize);
        }
        if meta.len() > limit as u64 {
            return Err(out_of_space(format!(
                "file '{}' is {} bytes which exceeds the limit of {} bytes",
                rel,
                meta.len(),
                limit
            )));
        }
        let bytes = fs::read(&path)?;
        if bytes.len() > limit {
            return Err(out_of_space(format!(
                "file '{}' exceeds the {} byte limit",
                rel, limit
            )));
        }
        let content = String::from_utf8(bytes)
            .map_err(|_| AgentError::Validation(format!("file '{}' is not valid UTF-8", rel)))?;
        let mut o = Json::obj();
        o.set("path", Json::str(rel));
        o.set("bytes", Json::int(content.len() as i64));
        o.set("content", Json::str(content));
        Ok(o)
    }
}

pub struct WriteFileTool {
    sandbox: SandboxPolicy,
}

impl WriteFileTool {
    pub fn new(sandbox: SandboxPolicy) -> WriteFileTool {
        WriteFileTool { sandbox }
    }
}

impl Tool for WriteFileTool {
    fn spec(&self) -> ToolSpec {
        let mut path = simple_schema("string");
        path.set("minLength", Json::int(1));
        let params = object_schema(
            vec![
                ("path", path),
                ("content", simple_schema("string")),
                ("append", simple_schema("boolean")),
            ],
            &["path", "content"],
        );
        ToolSpec::new(
            "write_file",
            "Create or overwrite (or append to) a UTF-8 text file inside the sandbox.",
            params,
            vec![Capability::WriteFiles],
        )
    }

    fn call(&self, args: &Json, ctx: &CallContext) -> Result<Json> {
        ctx.check()?;
        let rel = get_str(args, "path")?;
        let content = get_str(args, "content")?;
        let append = args
            .get("append")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if content.len() > self.sandbox.max_bytes {
            return Err(out_of_space(format!(
                "content ({} bytes) exceeds the {} byte limit",
                content.len(),
                self.sandbox.max_bytes
            )));
        }
        let path = self.sandbox.resolve_write(rel)?;
        if append && path.exists() {
            let existing = fs::metadata(&path)?.len();
            if existing as usize + content.len() > self.sandbox.max_bytes {
                return Err(out_of_space(format!(
                    "appending would exceed the {} byte limit",
                    self.sandbox.max_bytes
                )));
            }
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        if append && path.exists() {
            use std::io::Write;
            let mut f = fs::OpenOptions::new().append(true).open(&path)?;
            f.write_all(content.as_bytes())?;
        } else {
            fs::write(&path, content.as_bytes())?;
        }
        let mut o = Json::obj();
        o.set("path", Json::str(rel));
        o.set("bytes", Json::int(content.len() as i64));
        Ok(o)
    }
}

pub struct ListDirTool {
    sandbox: SandboxPolicy,
}

impl ListDirTool {
    pub fn new(sandbox: SandboxPolicy) -> ListDirTool {
        ListDirTool { sandbox }
    }
}

impl Tool for ListDirTool {
    fn spec(&self) -> ToolSpec {
        let mut limit = simple_schema("integer");
        limit.set("minimum", Json::int(1));
        let mut path = simple_schema("string");
        path.set("minLength", Json::int(1));
        let params = object_schema(vec![("path", path), ("limit", limit)], &[]);
        ToolSpec::new(
            "list_dir",
            "List files and directories inside the sandbox (sorted by name).",
            params,
            vec![Capability::ReadFiles],
        )
    }

    fn call(&self, args: &Json, ctx: &CallContext) -> Result<Json> {
        ctx.check()?;
        let rel = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        let path = if rel == "." {
            self.sandbox.read_roots.first().cloned().ok_or_else(|| {
                AgentError::PermissionDenied("sandbox has no read roots".to_string())
            })?
        } else {
            self.sandbox.resolve_read(rel)?
        };
        if !path.is_dir() {
            return Err(AgentError::Validation(format!(
                "'{}' is not a directory",
                rel
            )));
        }
        let limit = args
            .get("limit")
            .and_then(|v| v.as_i64())
            .map(|v| v.max(1) as usize)
            .unwrap_or(1000);
        let mut rows: Vec<(String, &'static str, u64)> = Vec::new();
        for entry in fs::read_dir(&path)? {
            let entry = entry?;
            let md = entry.metadata()?;
            let name = entry.file_name().to_string_lossy().to_string();
            let kind = if md.is_dir() { "dir" } else { "file" };
            rows.push((name, kind, if md.is_dir() { 0 } else { md.len() }));
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        let total = rows.len();
        rows.truncate(limit);
        let entries: Vec<Json> = rows
            .into_iter()
            .map(|(name, kind, size)| {
                let mut o = Json::obj();
                o.set("name", Json::str(name));
                o.set("kind", Json::str(kind));
                o.set("size", Json::int(size as i64));
                o
            })
            .collect();
        let mut o = Json::obj();
        o.set("path", Json::str(rel));
        o.set("total", Json::int(total as i64));
        o.set("truncated", Json::Bool(total > entries.len()));
        o.set("entries", Json::Array(entries));
        Ok(o)
    }
}

/// RFC 6901 JSON Pointer lookup used by the `json_query` tool.
pub fn json_pointer<'a>(doc: &'a Json, pointer: &str) -> Result<&'a Json> {
    if pointer.is_empty() {
        return Ok(doc);
    }
    if !pointer.starts_with('/') {
        return Err(AgentError::Validation(format!(
            "JSON pointer '{}' must be empty or start with '/'",
            pointer
        )));
    }
    let mut cur = doc;
    for raw in pointer[1..].split('/') {
        let token = raw.replace("~1", "/").replace("~0", "~");
        cur = match cur {
            Json::Object(entries) => entries
                .iter()
                .find(|(k, _)| *k == token)
                .map(|(_, v)| v)
                .ok_or_else(|| {
                    AgentError::NotFound(format!("pointer '{}': no key '{}'", pointer, token))
                })?,
            Json::Array(items) => {
                if token == "-" || (token.len() > 1 && token.starts_with('0')) {
                    return Err(AgentError::Validation(format!(
                        "pointer '{}': invalid array index '{}'",
                        pointer, token
                    )));
                }
                let idx: usize = token.parse().map_err(|_| {
                    AgentError::Validation(format!(
                        "pointer '{}': invalid array index '{}'",
                        pointer, token
                    ))
                })?;
                items.get(idx).ok_or_else(|| {
                    AgentError::NotFound(format!(
                        "pointer '{}': array index {} out of range",
                        pointer, idx
                    ))
                })?
            }
            _ => {
                return Err(AgentError::NotFound(format!(
                    "pointer '{}': cannot descend into a scalar at '{}'",
                    pointer, token
                )))
            }
        };
    }
    Ok(cur)
}

pub struct JsonQueryTool;

impl Tool for JsonQueryTool {
    fn spec(&self) -> ToolSpec {
        // Built-in schemas are constant; cache the constructed spec so
        // repeated registry creation (e.g. per-request agents) only clones it.
        static SPEC: std::sync::OnceLock<ToolSpec> = std::sync::OnceLock::new();
        SPEC.get_or_init(|| {
            let mut ptr = simple_schema("string");
            ptr.set("minLength", Json::int(1));
            let params = object_schema(
                vec![("input", Json::obj()), ("pointer", ptr)],
                &["input", "pointer"],
            );
            ToolSpec::new(
                "json_query",
                "Select a value from a JSON document with an RFC 6901 pointer.",
                params,
                vec![Capability::Compute],
            )
        })
        .clone()
    }

    fn call(&self, args: &Json, _ctx: &CallContext) -> Result<Json> {
        let input = args.get("input").unwrap_or(&Json::Null);
        let pointer = get_str(args, "pointer")?;
        let found = json_pointer(input, pointer)?;
        let mut o = Json::obj();
        o.set("value", found.clone());
        Ok(o)
    }
}

// ---------------------------------------------------------------------------
// Safe arithmetic evaluator (calculator tool)
// ---------------------------------------------------------------------------

fn eval_expr(input: &str) -> Result<f64> {
    struct P<'a> {
        bytes: &'a [u8],
        pos: usize,
    }
    impl<'a> P<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
        }
        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.bytes.get(self.pos).copied()
        }
        fn expr(&mut self) -> Result<f64> {
            let mut v = self.term()?;
            loop {
                match self.peek() {
                    Some(b'+') => {
                        self.pos += 1;
                        v += self.term()?;
                    }
                    Some(b'-') => {
                        self.pos += 1;
                        v -= self.term()?;
                    }
                    _ => return Ok(v),
                }
            }
        }
        fn term(&mut self) -> Result<f64> {
            let mut v = self.unary()?;
            loop {
                match self.peek() {
                    Some(b'*') => {
                        self.pos += 1;
                        v *= self.unary()?;
                    }
                    Some(b'/') => {
                        self.pos += 1;
                        let d = self.unary()?;
                        if d == 0.0 {
                            return Err(AgentError::Validation("division by zero".to_string()));
                        }
                        v /= d;
                    }
                    Some(b'%') => {
                        self.pos += 1;
                        let d = self.unary()?;
                        if d == 0.0 {
                            return Err(AgentError::Validation("modulo by zero".to_string()));
                        }
                        v %= d;
                    }
                    _ => return Ok(v),
                }
            }
        }
        fn unary(&mut self) -> Result<f64> {
            match self.peek() {
                Some(b'-') => {
                    self.pos += 1;
                    Ok(-self.unary()?)
                }
                Some(b'+') => {
                    self.pos += 1;
                    self.unary()
                }
                _ => self.power(),
            }
        }
        fn power(&mut self) -> Result<f64> {
            let base = self.primary()?;
            if self.peek() == Some(b'^') {
                self.pos += 1;
                let exp = self.unary()?;
                Ok(base.powf(exp))
            } else {
                Ok(base)
            }
        }
        fn number(&mut self) -> Result<f64> {
            self.skip_ws();
            let start = self.pos;
            while self.pos < self.bytes.len()
                && (self.bytes[self.pos].is_ascii_digit() || self.bytes[self.pos] == b'.')
            {
                self.pos += 1;
            }
            if self.pos < self.bytes.len()
                && (self.bytes[self.pos] == b'e' || self.bytes[self.pos] == b'E')
            {
                self.pos += 1;
                if self.pos < self.bytes.len()
                    && (self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-')
                {
                    self.pos += 1;
                }
                let exp_start = self.pos;
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
                if self.pos == exp_start {
                    return Err(AgentError::Validation("malformed exponent".to_string()));
                }
            }
            let s = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| AgentError::Validation("invalid number".to_string()))?;
            s.parse::<f64>()
                .map_err(|_| AgentError::Validation(format!("invalid number '{}'", s)))
        }
        fn ident(&mut self) -> String {
            self.skip_ws();
            let start = self.pos;
            while self.pos < self.bytes.len()
                && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
            {
                self.pos += 1;
            }
            String::from_utf8_lossy(&self.bytes[start..self.pos]).to_string()
        }
        fn primary(&mut self) -> Result<f64> {
            match self.peek() {
                Some(b'(') => {
                    self.pos += 1;
                    let v = self.expr()?;
                    if self.peek() != Some(b')') {
                        return Err(AgentError::Validation("missing ')'".to_string()));
                    }
                    self.pos += 1;
                    Ok(v)
                }
                Some(c) if c.is_ascii_digit() || c == b'.' => self.number(),
                Some(c) if c.is_ascii_alphabetic() => {
                    let name = self.ident().to_ascii_lowercase();
                    if name == "pi" {
                        return Ok(std::f64::consts::PI);
                    }
                    if name == "e" {
                        return Ok(std::f64::consts::E);
                    }
                    if self.peek() != Some(b'(') {
                        return Err(AgentError::Validation(format!(
                            "unknown identifier '{}'",
                            name
                        )));
                    }
                    self.pos += 1;
                    let mut args = Vec::new();
                    if self.peek() != Some(b')') {
                        loop {
                            args.push(self.expr()?);
                            match self.peek() {
                                Some(b',') => {
                                    self.pos += 1;
                                }
                                _ => break,
                            }
                        }
                    }
                    if self.peek() != Some(b')') {
                        return Err(AgentError::Validation("missing ')' in call".to_string()));
                    }
                    self.pos += 1;
                    let arity = args.len();
                    let need = |n: usize| -> Result<()> {
                        if arity != n {
                            Err(AgentError::Validation(format!(
                                "function '{}' expects {} argument(s), got {}",
                                name, n, arity
                            )))
                        } else {
                            Ok(())
                        }
                    };
                    match name.as_str() {
                        "sqrt" => {
                            need(1)?;
                            Ok(args[0].sqrt())
                        }
                        "abs" => {
                            need(1)?;
                            Ok(args[0].abs())
                        }
                        "floor" => {
                            need(1)?;
                            Ok(args[0].floor())
                        }
                        "ceil" => {
                            need(1)?;
                            Ok(args[0].ceil())
                        }
                        "round" => {
                            need(1)?;
                            Ok(args[0].round())
                        }
                        "sin" => {
                            need(1)?;
                            Ok(args[0].sin())
                        }
                        "cos" => {
                            need(1)?;
                            Ok(args[0].cos())
                        }
                        "tan" => {
                            need(1)?;
                            Ok(args[0].tan())
                        }
                        "ln" => {
                            need(1)?;
                            Ok(args[0].ln())
                        }
                        "log10" => {
                            need(1)?;
                            Ok(args[0].log10())
                        }
                        "exp" => {
                            need(1)?;
                            Ok(args[0].exp())
                        }
                        "pow" => {
                            need(2)?;
                            Ok(args[0].powf(args[1]))
                        }
                        "min" => {
                            if arity == 0 {
                                return Err(AgentError::Validation(
                                    "min expects arguments".to_string(),
                                ));
                            }
                            Ok(args.iter().cloned().fold(f64::INFINITY, f64::min))
                        }
                        "max" => {
                            if arity == 0 {
                                return Err(AgentError::Validation(
                                    "max expects arguments".to_string(),
                                ));
                            }
                            Ok(args.iter().cloned().fold(f64::NEG_INFINITY, f64::max))
                        }
                        _ => Err(AgentError::Validation(format!(
                            "unknown function '{}'",
                            name
                        ))),
                    }
                }
                other => Err(AgentError::Validation(format!(
                    "unexpected token at position {}: {:?}",
                    self.pos, other
                ))),
            }
        }
    }
    if input.len() > 256 {
        return Err(AgentError::Validation(
            "expression exceeds 256 characters".to_string(),
        ));
    }
    let mut p = P {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let v = p.expr()?;
    if p.peek().is_some() {
        return Err(AgentError::Validation(format!(
            "unexpected trailing input at position {}",
            p.pos
        )));
    }
    if !v.is_finite() {
        return Err(AgentError::Validation(
            "expression result is not finite".to_string(),
        ));
    }
    Ok(v)
}

pub struct CalculatorTool;

impl Tool for CalculatorTool {
    fn spec(&self) -> ToolSpec {
        static SPEC: std::sync::OnceLock<ToolSpec> = std::sync::OnceLock::new();
        SPEC.get_or_init(|| {
            let mut expr = simple_schema("string");
            expr.set("minLength", Json::int(1));
            expr.set("maxLength", Json::int(256));
            let params = object_schema(vec![("expression", expr)], &["expression"]);
            ToolSpec::new(
                "calculate",
                "Evaluate an arithmetic expression supporting + - * / % ^, parentheses and common math functions (sqrt, abs, floor, ceil, round, sin, cos, tan, ln, log10, exp, pow, min, max).",
                params,
                vec![Capability::Compute],
            )
        })
        .clone()
    }

    fn call(&self, args: &Json, _ctx: &CallContext) -> Result<Json> {
        let expr = get_str(args, "expression")?;
        let v = eval_expr(expr)?;
        let mut o = Json::obj();
        o.set("value", Json::float(v));
        Ok(o)
    }
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

struct RegistryEntry {
    tool: Box<dyn Tool>,
    spec: ToolSpec,
    policy: ToolPolicy,
}

/// Per-run call budgets and run correlation id, guarded by a single mutex so
/// checking a budget and consuming a call happen atomically even when tool
/// calls run concurrently.
#[derive(Default)]
struct BudgetState {
    run: u64,
    call_counts: HashMap<String, usize>,
    total_calls: usize,
}

pub struct ToolRegistry {
    entries: Vec<RegistryEntry>,
    approval: Option<ApprovalHandler>,
    audit: Mutex<AuditLog>,
    events: Mutex<Option<Arc<dyn Fn(&ToolEvent) + Send + Sync>>>,
    default_timeout_ms: Option<u64>,
    budgets: Mutex<BudgetState>,
    run_call_limit: Option<usize>,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        ToolRegistry::new()
    }
}

impl ToolRegistry {
    pub fn new() -> ToolRegistry {
        ToolRegistry {
            entries: Vec::new(),
            approval: None,
            audit: Mutex::new(AuditLog::default()),
            events: Mutex::new(None),
            default_timeout_ms: None,
            budgets: Mutex::new(BudgetState::default()),
            run_call_limit: None,
        }
    }

    /// Registry pre-populated with the safe compute-only built-in tools
    /// (`calculate`, `json_query`).
    pub fn with_compute_tools() -> ToolRegistry {
        let mut r = ToolRegistry::new();
        r.register(Box::new(CalculatorTool), ToolPolicy::compute())
            .expect("calculator spec is valid");
        r.register(Box::new(JsonQueryTool), ToolPolicy::compute())
            .expect("json_query spec is valid");
        r
    }

    /// Registry with sandboxed file tools (`read_file`, `list_dir`,
    /// `write_file` when the sandbox has write roots).
    pub fn with_file_tools(sandbox: SandboxPolicy) -> ToolRegistry {
        let mut r = ToolRegistry::with_compute_tools();
        if !sandbox.write_roots.is_empty() {
            r.register(
                Box::new(WriteFileTool::new(sandbox.clone())),
                ToolPolicy::read_write_files(sandbox.clone()),
            )
            .expect("write_file spec is valid");
        }
        let read_policy = ToolPolicy::read_files(sandbox.clone());
        r.register(
            Box::new(ReadFileTool::new(sandbox.clone())),
            read_policy.clone(),
        )
        .expect("read_file spec is valid");
        r.register(Box::new(ListDirTool::new(sandbox)), read_policy)
            .expect("list_dir spec is valid");
        r
    }

    /// Register a tool with an explicit policy.  The policy must allow every
    /// capability declared by the tool and must carry a sandbox for file
    /// capabilities.
    pub fn register(&mut self, tool: Box<dyn Tool>, policy: ToolPolicy) -> Result<()> {
        let spec = tool.spec();
        Self::validate_registration(&spec, &policy)?;
        if self.entries.iter().any(|e| e.spec.name == spec.name) {
            return Err(AgentError::Invalid(format!(
                "tool '{}' is already registered",
                spec.name
            )));
        }
        self.entries.push(RegistryEntry { tool, spec, policy });
        Ok(())
    }

    fn validate_registration(spec: &ToolSpec, policy: &ToolPolicy) -> Result<()> {
        let name = &spec.name;
        if name.is_empty() || name.len() > 64 {
            return Err(AgentError::Invalid(format!("invalid tool name '{}'", name)));
        }
        if !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
        {
            return Err(AgentError::Invalid(format!(
                "tool name '{}' contains unsupported characters",
                name
            )));
        }
        if !matches!(spec.parameters, Json::Object(_) | Json::Bool(_)) {
            return Err(AgentError::Invalid(format!(
                "tool '{}' parameters must be a JSON schema object",
                name
            )));
        }
        if policy.retry.max_attempts == 0 {
            return Err(AgentError::Invalid(format!(
                "tool '{}' retry.max_attempts must be at least 1",
                name
            )));
        }
        for cap in &spec.capabilities {
            if matches!(cap, Capability::ReadFiles | Capability::WriteFiles)
                && policy.allowed_capabilities.contains(cap)
                && policy.sandbox.is_none()
            {
                return Err(AgentError::Invalid(format!(
                    "tool '{}' allows {:?} but has no sandbox policy",
                    name, cap
                )));
            }
        }
        // A sandbox attached to a network-enabled tool must itself permit
        // network access; `SandboxPolicy::new`/`workspace` default to false.
        if spec.capabilities.contains(&Capability::Network)
            && policy.allowed_capabilities.contains(&Capability::Network)
        {
            if let Some(sandbox) = &policy.sandbox {
                if !sandbox.allow_network {
                    return Err(AgentError::Invalid(format!(
                        "tool '{}' allows Network but its sandbox policy has allow_network=false",
                        name
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn register_fn<F>(&mut self, spec: ToolSpec, policy: ToolPolicy, f: F) -> Result<()>
    where
        F: Fn(&Json, &CallContext) -> Result<Json> + Send + Sync + 'static,
    {
        self.register(Box::new(FnTool::new(spec, f)), policy)
    }

    pub fn set_approval_handler(&mut self, handler: ApprovalHandler) {
        self.approval = Some(handler);
    }

    pub fn set_event_sink(&mut self, sink: Arc<dyn Fn(&ToolEvent) + Send + Sync>) {
        if let Ok(mut slot) = self.events.lock() {
            *slot = Some(sink);
        }
    }

    pub fn set_default_timeout_ms(&mut self, ms: Option<u64>) {
        self.default_timeout_ms = ms;
    }

    /// Maximum total tool calls between [`ToolRegistry::begin_run`] calls
    /// (`None` = unlimited).
    pub fn set_run_call_limit(&mut self, limit: Option<usize>) {
        self.run_call_limit = limit;
    }

    /// Reset per-run call counters and start a new audit run id.  Call at the
    /// start of every agent run; the audit log is kept across runs.
    pub fn begin_run(&self) {
        if let Ok(mut b) = self.budgets.lock() {
            b.run += 1;
            b.call_counts.clear();
            b.total_calls = 0;
        }
    }

    /// Current run id (0 before the first [`ToolRegistry::begin_run`]).
    pub fn run_id(&self) -> u64 {
        self.budgets.lock().map(|b| b.run).unwrap_or(0)
    }

    fn budget_check_locked(
        b: &BudgetState,
        name: &str,
        max_calls: Option<usize>,
        run_limit: Option<usize>,
    ) -> Result<()> {
        if let Some(max) = max_calls {
            let count = b.call_counts.get(name).copied().unwrap_or(0);
            if count >= max {
                return Err(AgentError::BudgetExceeded(format!(
                    "tool '{}' call budget exhausted ({} of {})",
                    name, count, max
                )));
            }
        }
        if let Some(limit) = run_limit {
            if b.total_calls >= limit {
                return Err(AgentError::BudgetExceeded(format!(
                    "tool call budget exhausted ({} of {})",
                    b.total_calls, limit
                )));
            }
        }
        Ok(())
    }

    /// Check both budgets without consuming anything (used before asking for
    /// approval so a doomed call never prompts the user).
    fn check_budget(&self, name: &str, max_calls: Option<usize>) -> Result<()> {
        let b = self
            .budgets
            .lock()
            .map_err(|_| AgentError::Invalid("tool budget lock poisoned".to_string()))?;
        Self::budget_check_locked(&b, name, max_calls, self.run_call_limit)
    }

    /// Atomically re-check both budgets and consume one call for `name`.
    fn reserve_budget(&self, name: &str, max_calls: Option<usize>) -> Result<()> {
        let mut b = self
            .budgets
            .lock()
            .map_err(|_| AgentError::Invalid("tool budget lock poisoned".to_string()))?;
        Self::budget_check_locked(&b, name, max_calls, self.run_call_limit)?;
        *b.call_counts.entry(name.to_string()).or_insert(0) += 1;
        b.total_calls += 1;
        Ok(())
    }

    pub fn specs(&self) -> Vec<ToolSpec> {
        self.entries
            .iter()
            .filter(|e| e.policy.enabled)
            .map(|e| e.spec.clone())
            .collect()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.iter().any(|e| e.spec.name == name)
    }

    pub fn policy(&self, name: &str) -> Option<&ToolPolicy> {
        self.entries
            .iter()
            .find(|e| e.spec.name == name)
            .map(|e| &e.policy)
    }

    pub fn set_policy(&mut self, name: &str, policy: ToolPolicy) -> Result<()> {
        let idx = self
            .entries
            .iter()
            .position(|e| e.spec.name == name)
            .ok_or_else(|| AgentError::ToolNotFound(name.to_string()))?;
        Self::validate_registration(&self.entries[idx].spec, &policy)?;
        self.entries[idx].policy = policy;
        Ok(())
    }

    pub fn audit_entries(&self) -> Vec<AuditEntry> {
        self.audit
            .lock()
            .map(|a| a.entries.clone())
            .unwrap_or_default()
    }

    pub fn audit_json(&self) -> Json {
        Json::Array(self.audit_entries().iter().map(|e| e.to_json()).collect())
    }

    pub fn clear_audit(&self) {
        if let Ok(mut a) = self.audit.lock() {
            a.entries.clear();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_event(
        &self,
        run: u64,
        tool: &str,
        args: &Json,
        outcome: AuditOutcome,
        attempts: usize,
        duration_ms: f64,
        error: Option<String>,
    ) -> ToolEvent {
        let entry = AuditEntry {
            seq: 0,
            run,
            tool: tool.to_string(),
            arguments: redact_arguments_string(args),
            outcome,
            attempts,
            duration_ms,
            error: error.clone(),
        };
        let stored = self
            .audit
            .lock()
            .map(|mut a| a.push(entry))
            .unwrap_or_else(|_| AuditEntry {
                seq: 0,
                run,
                tool: tool.to_string(),
                arguments: String::new(),
                outcome,
                attempts,
                duration_ms,
                error: error.clone(),
            });
        ToolEvent {
            run,
            tool: stored.tool,
            ok: outcome == AuditOutcome::Ok,
            outcome,
            attempts,
            duration_ms,
            error,
        }
    }

    pub(crate) fn emit_event(&self, event: &ToolEvent) {
        let sink = self.events.lock().ok().and_then(|g| g.clone());
        if let Some(sink) = sink {
            sink(event);
        }
    }

    /// Execute a tool by name under its policy.  All failures are audited and
    /// the registry event sink (if any) is invoked before returning.
    pub fn execute(&self, name: &str, args: &Json, ctx: &CallContext) -> Result<Json> {
        let (result, event) = self.execute_deferred(name, args, ctx);
        if let Some(ev) = &event {
            self.emit_event(ev);
        }
        result
    }

    /// Like [`ToolRegistry::execute`], but returns the telemetry event
    /// instead of invoking the registry event sink.  The agent's parallel
    /// tool scheduler uses this so the sink is called on the caller's thread
    /// in deterministic input order.
    pub fn execute_deferred(
        &self,
        name: &str,
        args: &Json,
        ctx: &CallContext,
    ) -> (Result<Json>, Option<ToolEvent>) {
        let started = Instant::now();
        // Capture the run id at call start so the audit entry and event are
        // attributed to the run that started this call even if another
        // `begin_run` happens while a tool is executing.
        let run = self.run_id();
        let fail = |outcome: AuditOutcome,
                    attempts: usize,
                    err: AgentError|
         -> (Result<Json>, Option<ToolEvent>) {
            let ms = started.elapsed().as_secs_f64() * 1000.0;
            let ev = self.record_event(
                run,
                name,
                args,
                outcome,
                attempts,
                ms,
                Some(err.to_string()),
            );
            (Err(err), Some(ev))
        };

        if ctx.cancel.is_cancelled() {
            return fail(
                AuditOutcome::Cancelled,
                0,
                AgentError::Cancelled(format!("call to '{}' cancelled", name)),
            );
        }
        if ctx.is_expired() {
            return fail(
                AuditOutcome::Timeout,
                0,
                AgentError::Timeout(format!("call to '{}' exceeded the deadline", name)),
            );
        }

        let entry = match self.entries.iter().find(|e| e.spec.name == name) {
            Some(e) => e,
            None => {
                return fail(
                    AuditOutcome::NotFound,
                    0,
                    AgentError::ToolNotFound(name.to_string()),
                )
            }
        };
        let policy = &entry.policy;
        if !policy.enabled {
            return fail(
                AuditOutcome::Denied,
                0,
                AgentError::PermissionDenied(format!("tool '{}' is disabled", name)),
            );
        }
        for cap in &entry.spec.capabilities {
            if !policy.allowed_capabilities.contains(cap) {
                return fail(
                    AuditOutcome::Denied,
                    0,
                    AgentError::PermissionDenied(format!(
                        "tool '{}' requires capability '{}' which its policy does not allow",
                        name,
                        cap.as_str()
                    )),
                );
            }
        }
        if entry.spec.capabilities.contains(&Capability::Network)
            && policy
                .sandbox
                .as_ref()
                .map(|s| !s.allow_network)
                .unwrap_or(false)
        {
            return fail(
                AuditOutcome::Denied,
                0,
                AgentError::PermissionDenied(format!(
                    "tool '{}' requires network access but its sandbox policy denies network (allow_network=false)",
                    name
                )),
            );
        }
        if entry
            .spec
            .capabilities
            .iter()
            .any(|c| matches!(c, Capability::ReadFiles | Capability::WriteFiles))
            && policy.sandbox.is_none()
        {
            return fail(
                AuditOutcome::Denied,
                0,
                AgentError::PermissionDenied(format!(
                    "tool '{}' needs file access but its policy has no sandbox",
                    name
                )),
            );
        }
        if let Err(e) = schema::validate_arguments(&entry.spec.parameters, args) {
            return fail(AuditOutcome::InvalidArgs, 0, e);
        }
        // Pre-check so a call whose budget is already exhausted never prompts
        // for approval.
        if let Err(e) = self.check_budget(name, policy.max_calls) {
            return fail(AuditOutcome::Denied, 0, e);
        }
        if policy.requires_approval {
            let request = ApprovalRequest {
                tool: name.to_string(),
                description: entry.spec.description.clone(),
                arguments: redact_json(args),
            };
            let approved = match &self.approval {
                Some(handler) => handler(&request),
                None => false,
            };
            if !approved {
                return fail(
                    AuditOutcome::ApprovalDenied,
                    0,
                    AgentError::ApprovalDenied(format!(
                        "tool '{}' requires human approval which was not granted",
                        name
                    )),
                );
            }
        }
        // Atomic re-check + consume after approval: concurrent calls can never
        // overshoot max_calls or the run limit.
        if let Err(e) = self.reserve_budget(name, policy.max_calls) {
            return fail(AuditOutcome::Denied, 0, e);
        }

        let timeout_ms = policy.timeout_ms.or(self.default_timeout_ms);
        let sub_ctx = ctx.nest_timeout(timeout_ms);
        let max_attempts = policy.retry.max_attempts.max(1);
        let mut attempts = 0usize;
        loop {
            attempts += 1;
            if let Err(e) = sub_ctx.check() {
                let outcome = if matches!(e, AgentError::Cancelled(_)) {
                    AuditOutcome::Cancelled
                } else {
                    AuditOutcome::Timeout
                };
                return fail(outcome, attempts, e);
            }
            match entry.tool.call(args, &sub_ctx) {
                Ok(value) => {
                    let ms = started.elapsed().as_secs_f64() * 1000.0;
                    let ev =
                        self.record_event(run, name, args, AuditOutcome::Ok, attempts, ms, None);
                    return (Ok(value), Some(ev));
                }
                Err(e) => {
                    let retryable = e.is_transient()
                        && attempts < max_attempts
                        && !sub_ctx.cancel.is_cancelled()
                        && !sub_ctx.is_expired();
                    if retryable {
                        if policy.retry.backoff_ms > 0 {
                            let backoff = Duration::from_millis(policy.retry.backoff_ms);
                            if let Some(rem) = sub_ctx.remaining() {
                                if rem <= backoff {
                                    let err = AgentError::Timeout(format!(
                                        "call to '{}' timed out before retry",
                                        name
                                    ));
                                    return fail(AuditOutcome::Timeout, attempts, err);
                                }
                            }
                            std::thread::sleep(backoff);
                        }
                        continue;
                    }
                    let outcome = match &e {
                        AgentError::Cancelled(_) => AuditOutcome::Cancelled,
                        AgentError::Timeout(_) => AuditOutcome::Timeout,
                        _ => AuditOutcome::Error,
                    };
                    return fail(outcome, attempts, e);
                }
            }
        }
    }
}
