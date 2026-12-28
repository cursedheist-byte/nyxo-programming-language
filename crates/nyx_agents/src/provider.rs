//! Provider-independent completion interface plus two kinds of adapters:
//!
//! * [`OpenAiCompatibleProvider`] speaks the OpenAI `/chat/completions` JSON
//!   wire format, including incremental SSE streaming (`stream: true`).  It
//!   never contains credentials: API keys are read from an environment
//!   variable at call time and only placed in the `Authorization` header
//!   (never logged, never included in error messages).
//!   Network I/O goes through the [`HttpTransport`] trait.  On Windows the
//!   default transport is [`crate::winhttp::WinHttpTransport`]: a
//!   zero-dependency HTTP/HTTPS client using the OS WinHTTP stack with system
//!   certificate validation, timeouts, chunk streaming, cancellation,
//!   connection reuse and response size caps.  On other platforms the default
//!   falls back to [`TcpHttpTransport`], which only supports plain `http://`
//!   (the standard library has no TLS client) and rejects `https://`
//!   explicitly.
//!   [`OpenAiCompatibleProvider`] also provides an opt-in transport-level
//!   retry policy (exponential backoff, `Retry-After` honoured for 429/503),
//!   an optional client-side sliding-window rate limiter, and deterministic
//!   mapping of HTTP status/transport failures to [`AgentError`].
//! * [`MockProvider`] and [`EchoProvider`] are deterministic offline providers
//!   for tests, examples and benchmarks.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nyx_json::Json;

use crate::message::{Message, Role, ToolCall};
use crate::sse::OpenAiStreamDecoder;
use crate::tools::{CallContext, CancellationToken, ToolSpec};
use crate::{AgentError, Result};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

impl Usage {
    pub fn add(&mut self, other: &Usage) {
        self.prompt_tokens += other.prompt_tokens;
        self.completion_tokens += other.completion_tokens;
        self.total_tokens += other.total_tokens;
    }
}

/// Rough token estimate (characters / 4, rounded up) used by offline providers.
/// This is an approximation for accounting only, never a real tokenizer count.
pub fn estimate_tokens(text: &str) -> u64 {
    ((text.chars().count() + 3) / 4) as u64
}

#[derive(Clone, Debug)]
pub struct CompletionRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u64>,
    pub stop: Vec<String>,
}

impl CompletionRequest {
    pub fn new(model: impl Into<String>, messages: Vec<Message>) -> CompletionRequest {
        CompletionRequest {
            model: model.into(),
            messages,
            tools: Vec::new(),
            temperature: None,
            max_tokens: None,
            stop: Vec::new(),
        }
    }
    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> CompletionRequest {
        self.tools = tools;
        self
    }
    pub fn with_temperature(mut self, temperature: f64) -> CompletionRequest {
        self.temperature = Some(temperature);
        self
    }
    pub fn with_max_tokens(mut self, max_tokens: u64) -> CompletionRequest {
        self.max_tokens = Some(max_tokens);
        self
    }
    pub fn with_stop(mut self, stop: Vec<String>) -> CompletionRequest {
        self.stop = stop;
        self
    }
}

#[derive(Clone, Debug)]
pub struct CompletionResponse {
    pub message: Message,
    pub usage: Usage,
    pub finish_reason: Option<String>,
    pub model: Option<String>,
}

pub trait Provider: Send + Sync {
    fn name(&self) -> &str;
    /// Model identifier sent with requests.
    fn model(&self) -> String {
        String::new()
    }
    fn complete(
        &self,
        request: &CompletionRequest,
        ctx: &CallContext,
    ) -> Result<CompletionResponse>;

    /// Stream a completion, invoking `on_delta` for each text fragment.
    /// Default implementation delegates to `complete` and emits the whole
    /// content as one delta.
    fn stream(
        &self,
        request: &CompletionRequest,
        ctx: &CallContext,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<CompletionResponse> {
        let resp = self.complete(request, ctx)?;
        if let Some(c) = &resp.message.content {
            if !c.is_empty() {
                on_delta(c);
            }
        }
        Ok(resp)
    }
}

/// Shared providers (`Arc<MockProvider>`, `Arc<EchoProvider>`, ...) implement
/// [`Provider`] themselves, so several agents can share one provider instance
/// and tests can keep inspecting it after moving a handle into an agent.
impl<T: Provider + ?Sized> Provider for Arc<T> {
    fn name(&self) -> &str {
        (**self).name()
    }
    fn model(&self) -> String {
        (**self).model()
    }
    fn complete(
        &self,
        request: &CompletionRequest,
        ctx: &CallContext,
    ) -> Result<CompletionResponse> {
        (**self).complete(request, ctx)
    }
    fn stream(
        &self,
        request: &CompletionRequest,
        ctx: &CallContext,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<CompletionResponse> {
        (**self).stream(request, ctx, on_delta)
    }
}

// ---------------------------------------------------------------------------
// HTTP transport
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    /// Response headers with lower-cased names (e.g. `content-type`,
    /// `retry-after`).
    pub headers: Vec<(String, String)>,
    pub body: String,
}

impl HttpResponse {
    /// First header value matching `name` (case-insensitive).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

pub trait HttpTransport: Send + Sync {
    /// POST a JSON body and return the full response.  `timeout` bounds the
    /// whole exchange when provided.
    fn post_json(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &str,
        timeout: Option<Duration>,
    ) -> Result<HttpResponse>;

    /// POST a JSON body and deliver response body chunks to `on_chunk` as they
    /// arrive (best effort; transports without incremental decoding may call
    /// it once with the full body).  The default implementation delegates to
    /// [`HttpTransport::post_json`] and delivers the completed body once.
    /// Returning an error from `on_chunk` aborts the read and is propagated.
    #[allow(unused_variables)]
    fn post_json_stream(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &str,
        timeout: Option<Duration>,
        cancel: Option<&CancellationToken>,
        on_chunk: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<HttpResponse> {
        let cancelled = || {
            cancel
                .map(|c| c.is_cancelled())
                .unwrap_or(false)
        };
        if cancelled() {
            return Err(AgentError::Cancelled("HTTP request cancelled".to_string()));
        }
        let response = self.post_json(url, headers, body, timeout)?;
        if cancelled() {
            return Err(AgentError::Cancelled("HTTP request cancelled".to_string()));
        }
        if !response.body.is_empty() {
            on_chunk(&response.body)?;
        }
        Ok(response)
    }
}

/// Default transport for a platform: WinHTTP-backed HTTP/HTTPS on Windows,
/// plain-HTTP `TcpHttpTransport` elsewhere (where `https://` is rejected
/// explicitly because no TLS backend ships with the standard library).
pub fn default_transport() -> Arc<dyn HttpTransport> {
    #[cfg(windows)]
    {
        Arc::new(crate::winhttp::WinHttpTransport::default())
    }
    #[cfg(not(windows))]
    {
        Arc::new(TcpHttpTransport::default())
    }
}

/// Minimal plain-HTTP/1.1 transport built on `std::net::TcpStream`.
/// It rejects `https://` URLs with a clear error because TLS is not available
/// in the standard library.
pub struct TcpHttpTransport {
    pub connect_timeout: Duration,
    pub max_response_bytes: usize,
}

impl Default for TcpHttpTransport {
    fn default() -> Self {
        TcpHttpTransport {
            connect_timeout: Duration::from_secs(10),
            max_response_bytes: 16 * 1024 * 1024,
        }
    }
}

struct ParsedUrl {
    host_port: String,
    host_header: String,
    path: String,
}

/// Validate request header names/values before they are placed on the wire.
/// Names must be non-empty ASCII tokens and values must not contain CR, LF or
/// NUL, so caller-supplied headers cannot inject additional header lines.
pub(crate) fn validate_http_headers(headers: &[(String, String)]) -> Result<()> {
    for (name, value) in headers {
        if name.is_empty()
            || name
                .bytes()
                .any(|b| b <= 0x20 || b >= 0x7f || b == b':')
        {
            return Err(AgentError::Transport(format!(
                "invalid HTTP header name '{}'",
                name
            )));
        }
        if value.contains('\r') || value.contains('\n') || value.contains('\0') {
            return Err(AgentError::Transport(format!(
                "invalid HTTP header value for '{}'",
                name
            )));
        }
    }
    Ok(())
}

/// Headers owned by the transport itself; caller copies are validated but not
/// forwarded.
pub(crate) fn is_reserved_request_header(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "host" | "content-length" | "transfer-encoding" | "connection"
    )
}

fn parse_http_url(url: &str) -> Result<ParsedUrl> {
    if url.is_empty() {
        return Err(AgentError::Transport("URL must not be empty".to_string()));
    }
    if url.chars().any(|c| c.is_control() || c == ' ' || c == '\t') {
        return Err(AgentError::Transport(
            "URL contains whitespace or control characters".to_string(),
        ));
    }
    let lower = url.to_ascii_lowercase();
    let rest = if lower.starts_with("https://") {
        return Err(AgentError::Transport(
            "https:// requires a TLS-capable HttpTransport; the built-in TcpHttpTransport only supports http://"
                .to_string(),
        ));
    } else if lower.starts_with("http://") {
        &url["http://".len()..]
    } else {
        return Err(AgentError::Transport(format!(
            "unsupported URL '{}': expected http:// or https://",
            url
        )));
    };
    // Fragments are never sent over HTTP.
    let rest = match rest.find('#') {
        Some(i) => &rest[..i],
        None => rest,
    };
    let authority_end = rest.find(|c| c == '/' || c == '?').unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let tail = &rest[authority_end..];
    if authority.is_empty() || authority.contains('@') {
        return Err(AgentError::Transport(format!(
            "invalid URL authority in '{}' (userinfo is not allowed)",
            url
        )));
    }
    let (host, port_text): (String, Option<&str>) =
        if let Some(after_bracket) = authority.strip_prefix('[') {
            let close = after_bracket.find(']').ok_or_else(|| {
                AgentError::Transport(format!("unterminated IPv6 literal in '{}'", url))
            })?;
            let host = after_bracket[..close].to_string();
            let remainder = &after_bracket[close + 1..];
            let port = if remainder.is_empty() {
                None
            } else if let Some(p) = remainder.strip_prefix(':') {
                Some(p)
            } else {
                return Err(AgentError::Transport(format!(
                    "invalid URL authority in '{}'",
                    url
                )));
            };
            if host.is_empty()
                || host
                    .chars()
                    .any(|c| !(c.is_ascii_hexdigit() || c == ':' || c == '.' || c == '%'))
            {
                return Err(AgentError::Transport(format!(
                    "invalid IPv6 literal in '{}'",
                    url
                )));
            }
            (host, port)
        } else {
            match authority.matches(':').count() {
                0 => (authority.to_string(), None),
                1 => {
                    let (h, p) = authority.split_once(':').unwrap();
                    (h.to_string(), Some(p))
                }
                _ => {
                    return Err(AgentError::Transport(format!(
                        "invalid URL authority in '{}' (IPv6 literals need brackets)",
                        url
                    )))
                }
            }
        };
    let host_is_ipv6 = authority.starts_with('[');
    if host.is_empty()
        || (!host_is_ipv6
            && !host
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_')))
    {
        return Err(AgentError::Transport(format!(
            "invalid host in URL '{}'",
            url
        )));
    }
    let port: u16 = match port_text {
        None | Some("") => 80,
        Some(p) => p.parse::<u16>().ok().filter(|p| *p > 0).ok_or_else(|| {
            AgentError::Transport(format!("invalid port '{}' in URL '{}'", p, url))
        })?,
    };
    let path = if tail.is_empty() {
        "/".to_string()
    } else if tail.starts_with('?') {
        format!("/{}", tail)
    } else {
        tail.to_string()
    };
    let host_display = if host.contains(':') {
        format!("[{}]", host)
    } else {
        host.clone()
    };
    let host_port = format!("{}:{}", host_display, port);
    let host_header = if port == 80 {
        host_display
    } else {
        host_port.clone()
    };
    Ok(ParsedUrl {
        host_port,
        host_header,
        path,
    })
}

fn decode_chunked(mut data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let line_end = data
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| AgentError::Transport("malformed chunked response".to_string()))?;
        let line = std::str::from_utf8(&data[..line_end])
            .map_err(|_| AgentError::Transport("malformed chunk size".to_string()))?;
        let size_str = line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|_| AgentError::Transport(format!("invalid chunk size '{}'", size_str)))?;
        data = &data[line_end + 2..];
        if size == 0 {
            break;
        }
        // Compare without `size + 2`, which can overflow for hostile sizes.
        if data.len() < 2 || size > data.len() - 2 {
            return Err(AgentError::Transport(
                "truncated chunked response".to_string(),
            ));
        }
        if &data[size..size + 2] != b"\r\n" {
            return Err(AgentError::Transport(
                "malformed chunked response (missing CRLF after chunk data)".to_string(),
            ));
        }
        out.extend_from_slice(&data[..size]);
        data = &data[size + 2..];
    }
    Ok(out)
}

/// Parse a raw HTTP/1.x response into `(status, headers, body)`.
pub fn parse_http_response(raw: &[u8]) -> Result<(u16, Vec<(String, String)>, Vec<u8>)> {
    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| AgentError::Transport("incomplete HTTP response headers".to_string()))?;
    let head = std::str::from_utf8(&raw[..header_end])
        .map_err(|_| AgentError::Transport("non-UTF-8 HTTP response headers".to_string()))?;
    let mut lines = head.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| AgentError::Transport("empty HTTP response".to_string()))?;
    let mut parts = status_line.split_whitespace();
    let version = parts.next().unwrap_or("");
    if !version.starts_with("HTTP/") {
        return Err(AgentError::Transport(format!(
            "malformed HTTP status line '{}'",
            status_line
        )));
    }
    let status_text = parts.next().unwrap_or("");
    let status: u16 = status_text.parse().map_err(|_| {
        AgentError::Transport(format!("malformed HTTP status '{}'", status_line))
    })?;
    // HTTP status codes are three digits; reject out-of-range status lines so
    // mutated/hostile responses cannot smuggle e.g. `HTTP/1.1 0`.
    if !(100..=999).contains(&status) || status_text.len() != 3 {
        return Err(AgentError::Transport(format!(
            "malformed HTTP status '{}'",
            status_line
        )));
    }
    let mut headers = Vec::new();
    let mut chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            }
            headers.push((key, val));
        }
    }
    let body_raw = &raw[header_end + 4..];
    let body = if chunked {
        decode_chunked(body_raw)?
    } else {
        body_raw.to_vec()
    };
    Ok((status, headers, body))
}

impl HttpTransport for TcpHttpTransport {
    fn post_json(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &str,
        timeout: Option<Duration>,
    ) -> Result<HttpResponse> {
        let parsed = parse_http_url(url)?;
        // Validate caller headers before any network I/O and never let a
        // caller override transport-owned framing headers.
        validate_http_headers(headers)?;
        let addr = parsed
            .host_port
            .parse()
            .or_else(|_| {
                use std::net::ToSocketAddrs;
                parsed
                    .host_port
                    .to_socket_addrs()
                    .map_err(|e| {
                        AgentError::Transport(format!(
                            "cannot resolve '{}': {}",
                            parsed.host_port, e
                        ))
                    })
                    .and_then(|mut it| {
                        it.next().ok_or_else(|| {
                            AgentError::Transport(format!("no address for '{}'", parsed.host_port))
                        })
                    })
            })
            .map_err(|e| match e {
                AgentError::Transport(m) => AgentError::Transport(m),
                other => AgentError::Transport(other.to_string()),
            })?;
        let connect_timeout = timeout
            .unwrap_or(self.connect_timeout)
            .min(self.connect_timeout);
        let mut stream =
            TcpStream::connect_timeout(&addr, connect_timeout.max(Duration::from_millis(1)))
                .map_err(|e| {
                    if e.kind() == std::io::ErrorKind::TimedOut {
                        AgentError::Timeout(format!("connection to {} timed out", parsed.host_port))
                    } else {
                        AgentError::Transport(format!(
                            "connect to {} failed: {}",
                            parsed.host_port, e
                        ))
                    }
                })?;
        if let Some(t) = timeout {
            let _ = stream.set_read_timeout(Some(t.max(Duration::from_millis(1))));
            let _ = stream.set_write_timeout(Some(t.max(Duration::from_millis(1))));
        }
        let mut req = String::new();
        req.push_str(&format!("POST {} HTTP/1.1\r\n", parsed.path));
        req.push_str(&format!("Host: {}\r\n", parsed.host_header));
        req.push_str(&format!("Content-Length: {}\r\n", body.len()));
        req.push_str("Connection: close\r\n");
        for (k, v) in headers {
            if is_reserved_request_header(k) {
                continue;
            }
            req.push_str(&format!("{}: {}\r\n", k, v));
        }
        req.push_str("\r\n");
        let io_err = |e: std::io::Error| -> AgentError {
            if matches!(
                e.kind(),
                std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
            ) {
                AgentError::Timeout("HTTP exchange timed out".to_string())
            } else {
                AgentError::Transport(format!("HTTP I/O error: {}", e))
            }
        };
        stream.write_all(req.as_bytes()).map_err(io_err)?;
        stream.write_all(body.as_bytes()).map_err(io_err)?;
        stream.flush().map_err(io_err)?;
        let mut raw = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            match stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    raw.extend_from_slice(&buf[..n]);
                    if raw.len() > self.max_response_bytes {
                        return Err(AgentError::Transport(format!(
                            "HTTP response exceeds {} bytes",
                            self.max_response_bytes
                        )));
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(io_err(e)),
            }
        }
        let (status, headers, body_bytes) = parse_http_response(&raw)?;
        let body = String::from_utf8(body_bytes).map_err(|_| {
            AgentError::Transport("HTTP response body is not valid UTF-8".to_string())
        })?;
        Ok(HttpResponse {
            status,
            headers,
            body,
        })
    }
}

// ---------------------------------------------------------------------------
// OpenAI-compatible wire format
// ---------------------------------------------------------------------------

pub fn openai_request_json(request: &CompletionRequest) -> Json {
    let mut o = Json::obj();
    o.set("model", Json::str(request.model.clone()));
    o.set(
        "messages",
        Json::Array(
            request
                .messages
                .iter()
                .map(|m| m.to_openai_json())
                .collect(),
        ),
    );
    if !request.tools.is_empty() {
        let tools: Vec<Json> = request
            .tools
            .iter()
            .map(|t| {
                let mut f = Json::obj();
                f.set("name", Json::str(t.name.clone()));
                f.set("description", Json::str(t.description.clone()));
                f.set("parameters", t.parameters.clone());
                let mut w = Json::obj();
                w.set("type", Json::str("function"));
                w.set("function", f);
                w
            })
            .collect();
        o.set("tools", Json::Array(tools));
        o.set("tool_choice", Json::str("auto"));
    }
    if let Some(t) = request.temperature {
        o.set("temperature", Json::float(t));
    }
    if let Some(m) = request.max_tokens {
        o.set("max_tokens", Json::int(m as i64));
    }
    if !request.stop.is_empty() {
        o.set(
            "stop",
            Json::Array(request.stop.iter().map(|s| Json::str(s.clone())).collect()),
        );
    }
    o
}

/// Parse an OpenAI-compatible `/chat/completions` response body.
pub fn parse_openai_response(body: &str) -> Result<CompletionResponse> {
    let j = Json::parse(body)
        .map_err(|e| AgentError::Provider(format!("response body is not valid JSON: {}", e)))?;
    if let Some(err) = j.get("error") {
        if !err.is_null() {
            let msg = err
                .get("message")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| err.stringify());
            return Err(AgentError::Provider(format!("API error: {}", msg)));
        }
    }
    let choices = j
        .get("choices")
        .and_then(|v| v.as_array())
        .ok_or_else(|| AgentError::Provider("response missing 'choices' array".to_string()))?;
    let first = choices
        .first()
        .ok_or_else(|| AgentError::Provider("response 'choices' is empty".to_string()))?;
    let msg_json = first
        .get("message")
        .ok_or_else(|| AgentError::Provider("choice missing 'message'".to_string()))?;
    let message = Message::from_openai_json(msg_json)?;
    let finish_reason = first
        .get("finish_reason")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let usage_json = j.get("usage");
    let u = |k: &str| -> u64 {
        usage_json
            .and_then(|u| u.get(k))
            .and_then(|v| v.as_i64())
            .unwrap_or(0)
            .max(0) as u64
    };
    let prompt_tokens = u("prompt_tokens");
    let completion_tokens = u("completion_tokens");
    let total = match usage_json
        .and_then(|u| u.get("total_tokens"))
        .and_then(|v| v.as_i64())
    {
        Some(t) if t >= 0 => t as u64,
        _ => prompt_tokens + completion_tokens,
    };
    let model = j
        .get("model")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    Ok(CompletionResponse {
        message,
        usage: Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: total,
        },
        finish_reason,
        model,
    })
}

fn extract_error_message(body: &str) -> String {
    let parsed = Json::parse(body).ok();
    let msg = parsed
        .as_ref()
        .and_then(|j| j.get("error"))
        .and_then(|e| {
            e.get("message")
                .and_then(|m| m.as_str())
                .map(|s| s.to_string())
                .or_else(|| e.as_str().map(|s| s.to_string()))
        })
        .unwrap_or_else(|| body.trim().to_string());
    let trimmed: String = msg.chars().take(300).collect();
    if trimmed.is_empty() {
        "(empty response body)".to_string()
    } else {
        trimmed
    }
}

/// Transport-level retry policy for [`OpenAiCompatibleProvider`].
///
/// The default is `max_attempts = 1` (no transport-level retry): the agent
/// loop already retries provider calls when configured with
/// `AgentLimits::provider_retries`, and callers of `Provider::complete`
/// directly keep the historical single-attempt behavior.  Set
/// `max_attempts > 1` to let the provider retry transient transport errors
/// and transient HTTP statuses (408/429/5xx) itself, honoring `Retry-After`
/// on 429/503 responses.
#[derive(Clone, Debug, PartialEq)]
pub struct ProviderRetryPolicy {
    pub max_attempts: usize,
    pub base_backoff_ms: u64,
    pub max_backoff_ms: u64,
    /// Upper bound applied to a server-provided `Retry-After` delay.
    pub max_retry_after_ms: u64,
}

impl Default for ProviderRetryPolicy {
    fn default() -> Self {
        ProviderRetryPolicy {
            max_attempts: 1,
            base_backoff_ms: 250,
            max_backoff_ms: 8_000,
            max_retry_after_ms: 60_000,
        }
    }
}

impl ProviderRetryPolicy {
    /// Retry policy with `max_attempts` total attempts (including the first).
    pub fn attempts(max_attempts: usize) -> ProviderRetryPolicy {
        ProviderRetryPolicy {
            max_attempts: max_attempts.max(1),
            ..ProviderRetryPolicy::default()
        }
    }
    pub fn with_backoff_ms(mut self, base_backoff_ms: u64, max_backoff_ms: u64) -> ProviderRetryPolicy {
        self.base_backoff_ms = base_backoff_ms;
        self.max_backoff_ms = max_backoff_ms.max(base_backoff_ms);
        self
    }
    pub fn with_max_retry_after_ms(mut self, max_retry_after_ms: u64) -> ProviderRetryPolicy {
        self.max_retry_after_ms = max_retry_after_ms;
        self
    }
}

/// Client-side sliding-window rate limit: at most `max_requests` provider
/// attempts (retries included) may start in any `window`.  Waiting is
/// interruptible by the call context's cancellation token and deadline.
#[derive(Clone, Debug, PartialEq)]
pub struct RateLimit {
    pub max_requests: usize,
    pub window: Duration,
}

impl RateLimit {
    pub fn new(max_requests: usize, window: Duration) -> RateLimit {
        RateLimit {
            max_requests: max_requests.max(1),
            window,
        }
    }
}

fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 } as i64;
    let doy = (153 * mp + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn parse_imf_fixdate(value: &str) -> Option<SystemTime> {
    // IMF-fixdate: "Sun, 06 Nov 1994 08:49:37 GMT"
    let parts: Vec<&str> = value.split_whitespace().collect();
    if parts.len() != 6 || !parts[5].eq_ignore_ascii_case("GMT") {
        return None;
    }
    let day: u32 = parts[1].parse().ok()?;
    let month: u32 = match parts[2].to_ascii_lowercase().as_str() {
        "jan" => 1,
        "feb" => 2,
        "mar" => 3,
        "apr" => 4,
        "may" => 5,
        "jun" => 6,
        "jul" => 7,
        "aug" => 8,
        "sep" => 9,
        "oct" => 10,
        "nov" => 11,
        "dec" => 12,
        _ => return None,
    };
    let year: i64 = parts[3].parse().ok()?;
    let hms: Vec<&str> = parts[4].split(':').collect();
    if hms.len() != 3 || !(1..=31).contains(&day) || !(1970..=9999).contains(&year) {
        return None;
    }
    let hour: u64 = hms[0].parse().ok()?;
    let minute: u64 = hms[1].parse().ok()?;
    let second: u64 = hms[2].parse().ok()?;
    if hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    let days = days_from_civil(year, month, day);
    if days < 0 {
        return None;
    }
    let secs = days as u64 * 86_400 + hour * 3_600 + minute * 60 + second.min(59);
    Some(UNIX_EPOCH + Duration::from_secs(secs))
}

/// Parse an HTTP `Retry-After` value: either delay-seconds or an IMF-fixdate.
/// A date in the past yields `Some(Duration::ZERO)`.
pub fn parse_retry_after(value: &str) -> Option<Duration> {
    let v = value.trim();
    if v.is_empty() {
        return None;
    }
    if v.bytes().all(|b| b.is_ascii_digit()) {
        let secs: u64 = v.parse().ok()?;
        return Some(Duration::from_secs(secs));
    }
    let when = parse_imf_fixdate(v)?;
    match when.duration_since(SystemTime::now()) {
        Ok(d) => Some(d),
        Err(_) => Some(Duration::ZERO),
    }
}

struct AttemptFailure {
    error: AgentError,
    retry_after: Option<Duration>,
    retryable: bool,
}

impl AttemptFailure {
    fn transient(error: AgentError) -> AttemptFailure {
        let retryable = error.is_transient();
        AttemptFailure {
            error,
            retry_after: None,
            retryable,
        }
    }
}

pub struct OpenAiCompatibleProvider {
    base_url: String,
    model: String,
    /// Name of the environment variable holding the API key (`None` for
    /// unauthenticated local servers).  The value is read at call time.
    api_key_env: Option<String>,
    transport: Arc<dyn HttpTransport>,
    extra_headers: Vec<(String, String)>,
    request_timeout: Duration,
    retry_policy: ProviderRetryPolicy,
    rate_limit: Option<RateLimit>,
    rate_window: Mutex<VecDeque<Instant>>,
    pub default_temperature: Option<f64>,
    pub default_max_tokens: Option<u64>,
}

impl OpenAiCompatibleProvider {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> OpenAiCompatibleProvider {
        OpenAiCompatibleProvider {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            model: model.into(),
            api_key_env: None,
            transport: default_transport(),
            extra_headers: Vec::new(),
            request_timeout: Duration::from_secs(60),
            retry_policy: ProviderRetryPolicy::default(),
            rate_limit: None,
            rate_window: Mutex::new(VecDeque::new()),
            default_temperature: None,
            default_max_tokens: None,
        }
    }

    /// Configure from `NYXO_OPENAI_BASE_URL`, `NYXO_OPENAI_MODEL` and the
    /// `NYXO_OPENAI_API_KEY` environment variable name.  No key value is
    /// stored in the provider or written to logs.
    pub fn from_env() -> OpenAiCompatibleProvider {
        let base = std::env::var("NYXO_OPENAI_BASE_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "https://api.openai.com/v1".to_string());
        let model = std::env::var("NYXO_OPENAI_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "gpt-4o-mini".to_string());
        let key_name = std::env::var("NYXO_OPENAI_API_KEY_ENV")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "NYXO_OPENAI_API_KEY".to_string());
        let mut p = OpenAiCompatibleProvider::new(base, model);
        p.api_key_env = Some(key_name);
        p
    }

    pub fn with_api_key_env(mut self, env_name: impl Into<String>) -> OpenAiCompatibleProvider {
        self.api_key_env = Some(env_name.into());
        self
    }

    pub fn with_transport(mut self, transport: Arc<dyn HttpTransport>) -> OpenAiCompatibleProvider {
        self.transport = transport;
        self
    }

    pub fn with_header(
        mut self,
        name: impl Into<String>,
        value: impl Into<String>,
    ) -> OpenAiCompatibleProvider {
        self.extra_headers.push((name.into(), value.into()));
        self
    }

    pub fn with_request_timeout(mut self, timeout: Duration) -> OpenAiCompatibleProvider {
        self.request_timeout = timeout;
        self
    }

    /// Configure transport-level retries (default: single attempt).
    pub fn with_retry_policy(mut self, policy: ProviderRetryPolicy) -> OpenAiCompatibleProvider {
        self.retry_policy = policy;
        self
    }

    /// Enable a client-side sliding-window rate limit on provider attempts.
    pub fn with_rate_limit(mut self, max_requests: usize, window: Duration) -> OpenAiCompatibleProvider {
        self.rate_limit = Some(RateLimit::new(max_requests, window));
        self
    }

    pub fn retry_policy(&self) -> &ProviderRetryPolicy {
        &self.retry_policy
    }

    pub fn rate_limit(&self) -> Option<&RateLimit> {
        self.rate_limit.as_ref()
    }

    pub fn endpoint(&self) -> String {
        format!("{}/chat/completions", self.base_url)
    }

    /// Build the JSON payload without sending it (used by tests and callers
    /// that want to inspect the exact wire request).
    pub fn build_payload(&self, request: &CompletionRequest) -> Json {
        let mut r = request.clone();
        if r.model.trim().is_empty() {
            r.model = self.model.clone();
        }
        if r.temperature.is_none() {
            r.temperature = self.default_temperature;
        }
        if r.max_tokens.is_none() {
            r.max_tokens = self.default_max_tokens;
        }
        openai_request_json(&r)
    }

    fn auth_headers(&self) -> Result<Vec<(String, String)>> {
        let mut headers = vec![("Content-Type".to_string(), "application/json".to_string())];
        if let Some(env_name) = &self.api_key_env {
            let key = std::env::var(env_name).map_err(|_| {
                AgentError::Provider(format!(
                    "API key environment variable '{}' is not set",
                    env_name
                ))
            })?;
            if key.trim().is_empty() {
                return Err(AgentError::Provider(format!(
                    "API key environment variable '{}' is empty",
                    env_name
                )));
            }
            headers.push((
                "Authorization".to_string(),
                format!("Bearer {}", key.trim()),
            ));
        }
        for (k, v) in &self.extra_headers {
            headers.push((k.clone(), v.clone()));
        }
        Ok(headers)
    }
}

/// Sleep for `duration` while observing cancellation and the call deadline.
/// Slices are short so cancellation is noticed promptly.
fn sleep_interruptible(duration: Duration, ctx: &CallContext) -> Result<()> {
    let target = Instant::now() + duration;
    loop {
        ctx.check()?;
        let now = Instant::now();
        if now >= target {
            return Ok(());
        }
        let mut slice = (target - now).min(Duration::from_millis(10));
        if let Some(deadline) = ctx.deadline {
            if deadline > now {
                slice = slice.min(deadline - now);
            }
        }
        std::thread::sleep(slice);
    }
}

impl OpenAiCompatibleProvider {
    /// Wait until the sliding-window rate limiter allows one more attempt.
    fn acquire_rate_slot(&self, ctx: &CallContext) -> Result<()> {
        let Some(limit) = &self.rate_limit else {
            return Ok(());
        };
        let window = limit.window.max(Duration::from_millis(1));
        let max_requests = limit.max_requests.max(1);
        loop {
            ctx.check()?;
            let wait = {
                let mut guard = self.rate_window.lock().map_err(|_| {
                    AgentError::Invalid("rate limiter lock poisoned".to_string())
                })?;
                let now = Instant::now();
                while let Some(front) = guard.front() {
                    if now.duration_since(*front) >= window {
                        guard.pop_front();
                    } else {
                        break;
                    }
                }
                if guard.len() < max_requests {
                    guard.push_back(now);
                    return Ok(());
                }
                let oldest = *guard.front().expect("non-empty when full");
                window.saturating_sub(now.duration_since(oldest))
            };
            sleep_interruptible(wait.max(Duration::from_millis(1)), ctx)?;
        }
    }

    fn status_failure(&self, response: &HttpResponse, streamed_body: Option<&str>) -> AttemptFailure {
        let body = match streamed_body {
            Some(b) if !b.trim().is_empty() => b,
            _ => response.body.as_str(),
        };
        let message = extract_error_message(body);
        let status = response.status;
        let retry_after = response
            .header("retry-after")
            .and_then(parse_retry_after)
            .or_else(|| {
                response
                    .header("retry-after-ms")
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .map(Duration::from_millis)
            });
        let retryable = status == 408 || status == 429 || status >= 500;
        AttemptFailure {
            error: AgentError::ProviderHttp { status, message },
            retry_after,
            retryable,
        }
    }

    fn timeout_for(&self, ctx: &CallContext) -> Duration {
        match ctx.remaining() {
            Some(rem) => rem.min(self.request_timeout),
            None => self.request_timeout,
        }
    }

    /// Run `attempt` under the transport retry policy and rate limiter.
    /// `attempt` returns `Ok` for a 2xx response and an [`AttemptFailure`]
    /// otherwise; transient failures are retried with exponential backoff
    /// (or the server's `Retry-After`, capped by the policy).
    fn run_attempts<F>(&self, ctx: &CallContext, mut attempt: F) -> Result<HttpResponse>
    where
        F: FnMut(usize, &CallContext) -> std::result::Result<HttpResponse, AttemptFailure>,
    {
        let policy = &self.retry_policy;
        let max_attempts = policy.max_attempts.max(1);
        for attempt_no in 1..=max_attempts {
            ctx.check()?;
            self.acquire_rate_slot(ctx)?;
            let failure = match attempt(attempt_no, ctx) {
                Ok(resp) => return Ok(resp),
                Err(f) => f,
            };
            if !failure.retryable
                || attempt_no >= max_attempts
                || matches!(failure.error, AgentError::Cancelled(_))
                || ctx.cancel.is_cancelled()
                || ctx.is_expired()
            {
                return Err(failure.error);
            }
            let delay = match failure.retry_after {
                Some(ra) => ra.min(Duration::from_millis(policy.max_retry_after_ms)),
                None => {
                    let shift = (attempt_no as u32 - 1).min(20);
                    let exp = policy.base_backoff_ms.saturating_mul(1u64 << shift);
                    Duration::from_millis(exp.min(policy.max_backoff_ms))
                }
            };
            if !delay.is_zero() {
                sleep_interruptible(delay, ctx)?;
            }
        }
        Err(AgentError::Provider(
            "retry policy configured with zero attempts".to_string(),
        ))
    }
}

impl Provider for OpenAiCompatibleProvider {
    fn name(&self) -> &str {
        "openai-compatible"
    }
    fn model(&self) -> String {
        self.model.clone()
    }

    fn complete(
        &self,
        request: &CompletionRequest,
        ctx: &CallContext,
    ) -> Result<CompletionResponse> {
        ctx.check()?;
        let headers = self.auth_headers()?;
        let payload = self.build_payload(request).stringify();
        let response = self.run_attempts(ctx, |_attempt, ctx| {
            let timeout = self.timeout_for(ctx);
            match self
                .transport
                .post_json(&self.endpoint(), &headers, &payload, Some(timeout))
            {
                Ok(resp) if (200..300).contains(&resp.status) => Ok(resp),
                Ok(resp) => Err(self.status_failure(&resp, None)),
                Err(e) => Err(AttemptFailure::transient(e)),
            }
        })?;
        ctx.check()?;
        parse_openai_response(&response.body)
    }

    fn stream(
        &self,
        request: &CompletionRequest,
        ctx: &CallContext,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<CompletionResponse> {
        ctx.check()?;
        let headers = self.auth_headers()?;
        let mut payload_json = self.build_payload(request);
        payload_json.set("stream", Json::Bool(true));
        let payload = payload_json.stringify();
        let mut decoder = OpenAiStreamDecoder::new();
        let response = self.run_attempts(ctx, |_attempt, ctx| {
            decoder = OpenAiStreamDecoder::new();
            let timeout = self.timeout_for(ctx);
            let mut cb_err: Option<AgentError> = None;
            let result = {
                let dec = &mut decoder;
                let mut on_chunk = |chunk: &str| -> Result<()> {
                    match dec.feed(chunk, &mut |d| on_delta(d)) {
                        Ok(()) => Ok(()),
                        Err(e) => {
                            let msg = e.to_string();
                            cb_err = Some(e);
                            Err(AgentError::Provider(msg))
                        }
                    }
                };
                self.transport.post_json_stream(
                    &self.endpoint(),
                    &headers,
                    &payload,
                    Some(timeout),
                    Some(&ctx.cancel),
                    &mut on_chunk,
                )
            };
            match result {
                Ok(resp) if (200..300).contains(&resp.status) => Ok(resp),
                Ok(resp) => Err(self.status_failure(&resp, Some(decoder.raw_body()))),
                Err(e) => match cb_err.take() {
                    Some(orig) => Err(AttemptFailure::transient(orig)),
                    None => Err(AttemptFailure::transient(e)),
                },
            }
        })?;
        ctx.check()?;
        // Transports are required to forward chunks, but if a custom transport
        // returned a body without invoking the callback, feed it now.
        if !decoder.saw_sse() && decoder.raw_body().is_empty() && !response.body.is_empty() {
            decoder.feed(&response.body, &mut |d| on_delta(d))?;
        }
        let content_type = response
            .header("content-type")
            .unwrap_or("")
            .to_ascii_lowercase();
        if decoder.saw_sse() {
            return match decoder.finish(&mut |d| on_delta(d))? {
                Some(resp) => Ok(resp),
                None => Err(AgentError::Provider("empty streaming response".to_string())),
            };
        }
        if content_type.contains("text/event-stream") {
            return Err(AgentError::Provider(
                "server advertised an event stream but sent no SSE events".to_string(),
            ));
        }
        // The server ignored `stream: true` and answered with a regular JSON
        // completion; parse it the same way as `complete`.
        let raw = decoder.raw_body();
        let body = if raw.trim().is_empty() {
            response.body.as_str()
        } else {
            raw
        };
        let resp = parse_openai_response(body)?;
        if let Some(content) = &resp.message.content {
            if !content.is_empty() {
                on_delta(content);
            }
        }
        Ok(resp)
    }
}

// ---------------------------------------------------------------------------
// Offline deterministic providers
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum MockTurn {
    /// Plain assistant text.
    Text(String),
    /// Assistant tool calls, optionally with preamble content.
    ToolCalls {
        content: Option<String>,
        calls: Vec<ToolCall>,
    },
    /// Return an error instead of a response (for retry/error tests).
    Error(AgentError),
}

pub struct MockProvider {
    name: String,
    turns: Mutex<VecDeque<MockTurn>>,
    requests: Mutex<Vec<CompletionRequest>>,
    record_requests: bool,
    delta_chars: usize,
}

impl MockProvider {
    pub fn new(name: impl Into<String>) -> MockProvider {
        MockProvider {
            name: name.into(),
            turns: Mutex::new(VecDeque::new()),
            requests: Mutex::new(Vec::new()),
            record_requests: true,
            delta_chars: 12,
        }
    }
    pub fn with_delta_chars(mut self, chars: usize) -> MockProvider {
        self.delta_chars = chars.max(1);
        self
    }
    /// Enable or disable the request log.  Recording clones every request
    /// (including tool schemas) into `requests()`; callers that only consume
    /// responses can turn it off to avoid that test-double bookkeeping.
    pub fn with_request_log(mut self, enabled: bool) -> MockProvider {
        self.record_requests = enabled;
        self
    }
    pub fn without_request_log(self) -> MockProvider {
        self.with_request_log(false)
    }
    pub fn push(&self, turn: MockTurn) {
        self.turns.lock().unwrap().push_back(turn);
    }
    pub fn push_text(&self, text: impl Into<String>) {
        self.push(MockTurn::Text(text.into()));
    }
    pub fn push_tool_call(&self, id: impl Into<String>, name: impl Into<String>, args: Json) {
        self.push(MockTurn::ToolCalls {
            content: None,
            calls: vec![ToolCall::new(id, name, args)],
        });
    }
    pub fn push_tool_calls(&self, calls: Vec<ToolCall>) {
        self.push(MockTurn::ToolCalls {
            content: None,
            calls,
        });
    }
    pub fn push_error(&self, err: AgentError) {
        self.push(MockTurn::Error(err));
    }
    pub fn pending_turns(&self) -> usize {
        self.turns.lock().unwrap().len()
    }
    pub fn requests(&self) -> Vec<CompletionRequest> {
        self.requests.lock().unwrap().clone()
    }
    pub fn clear_requests(&self) {
        self.requests.lock().unwrap().clear();
    }

    fn next(&self, request: &CompletionRequest) -> Result<CompletionResponse> {
        if self.record_requests {
            self.requests.lock().unwrap().push(request.clone());
        }
        let turn = self.turns.lock().unwrap().pop_front();
        let prompt_tokens: u64 = request
            .messages
            .iter()
            .map(|m| estimate_tokens(m.text()) + 4)
            .sum();
        match turn {
            Some(MockTurn::Text(text)) => {
                let completion_tokens = estimate_tokens(&text);
                Ok(CompletionResponse {
                    message: Message::assistant(text),
                    usage: Usage {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens + completion_tokens,
                    },
                    finish_reason: Some("stop".to_string()),
                    model: Some(self.name.clone()),
                })
            }
            Some(MockTurn::ToolCalls { content, calls }) => {
                let completion_tokens = calls
                    .iter()
                    .map(|c| {
                        estimate_tokens(&c.name) + estimate_tokens(&c.arguments.stringify()) + 4
                    })
                    .sum();
                Ok(CompletionResponse {
                    message: Message::assistant_tool_calls(content, calls),
                    usage: Usage {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens + completion_tokens,
                    },
                    finish_reason: Some("tool_calls".to_string()),
                    model: Some(self.name.clone()),
                })
            }
            Some(MockTurn::Error(e)) => Err(e),
            None => {
                // Deterministic fallback: echo the last user message.
                let last_user = request
                    .messages
                    .iter()
                    .rev()
                    .find(|m| m.role == Role::User)
                    .map(|m| m.text().to_string())
                    .unwrap_or_default();
                let text = format!("echo: {}", last_user);
                let completion_tokens = estimate_tokens(&text);
                Ok(CompletionResponse {
                    message: Message::assistant(text),
                    usage: Usage {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens + completion_tokens,
                    },
                    finish_reason: Some("stop".to_string()),
                    model: Some(self.name.clone()),
                })
            }
        }
    }
}

impl Provider for MockProvider {
    fn name(&self) -> &str {
        &self.name
    }
    fn model(&self) -> String {
        "mock".to_string()
    }
    fn complete(
        &self,
        request: &CompletionRequest,
        ctx: &CallContext,
    ) -> Result<CompletionResponse> {
        ctx.check()?;
        self.next(request)
    }
    fn stream(
        &self,
        request: &CompletionRequest,
        ctx: &CallContext,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<CompletionResponse> {
        ctx.check()?;
        let resp = self.next(request)?;
        if resp.message.tool_calls.is_empty() {
            if let Some(text) = &resp.message.content {
                // Walk chunks in place; no temporary Vec of chunk slices.
                let mut start = 0usize;
                let mut count = 0usize;
                for (idx, _) in text.char_indices() {
                    if count == self.delta_chars {
                        ctx.check()?;
                        on_delta(&text[start..idx]);
                        start = idx;
                        count = 0;
                    }
                    count += 1;
                }
                if start < text.len() {
                    ctx.check()?;
                    on_delta(&text[start..]);
                }
            }
        }
        Ok(resp)
    }
}

/// Split `text` into chunks of at most `n` chars on UTF-8 boundaries.
pub fn split_chunks(text: &str, n: usize) -> Vec<&str> {
    let n = n.max(1);
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut count = 0usize;
    for (idx, _) in text.char_indices() {
        if count == n {
            out.push(&text[start..idx]);
            start = idx;
            count = 0;
        }
        count += 1;
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// Deterministic offline provider that echoes the last user message with a
/// configurable prefix, streaming it in small deltas.
pub struct EchoProvider {
    name: String,
    pub prefix: String,
    pub delta_chars: usize,
    calls: Mutex<u64>,
}

impl Default for EchoProvider {
    fn default() -> Self {
        EchoProvider::new()
    }
}

impl EchoProvider {
    pub fn new() -> EchoProvider {
        EchoProvider {
            name: "echo".to_string(),
            prefix: "echo: ".to_string(),
            delta_chars: 8,
            calls: Mutex::new(0),
        }
    }
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> EchoProvider {
        self.prefix = prefix.into();
        self
    }
    pub fn call_count(&self) -> u64 {
        *self.calls.lock().unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_after_parses_seconds_and_http_dates() {
        assert_eq!(parse_retry_after("0"), Some(Duration::ZERO));
        assert_eq!(parse_retry_after(" 12 "), Some(Duration::from_secs(12)));
        assert_eq!(parse_retry_after(""), None);
        assert_eq!(parse_retry_after("-1"), None);
        assert_eq!(parse_retry_after("soon"), None);
        // Past fixed date -> zero.
        assert_eq!(
            parse_retry_after("Sun, 06 Nov 1994 08:49:37 GMT"),
            Some(Duration::ZERO)
        );
        // Future fixed date.
        let future = parse_retry_after("Wed, 21 Oct 2099 07:28:00 GMT").unwrap();
        assert!(future > Duration::from_secs(365 * 24 * 3600));
        // Wrong weekday/zone/format is rejected.
        assert_eq!(parse_retry_after("Sun, 06 Nov 1994 08:49:37 PST"), None);
        assert_eq!(parse_retry_after("1994-11-06T08:49:37Z"), None);
        // Sanity: a date one hour ahead is parsed as a positive delay below 2h.
        let when = SystemTime::now() + Duration::from_secs(3600);
        let secs = when
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let days = (secs / 86_400) as i64;
        let rem = secs % 86_400;
        // Convert days since epoch to civil date (Howard Hinnant's algorithm).
        let z = days + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = if m <= 2 { y + 1 } else { y };
        let months = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ];
        let text = format!(
            "Mon, {:02} {} {} {:02}:{:02}:{:02} GMT",
            d,
            months[(m - 1) as usize],
            year,
            rem / 3600,
            (rem % 3600) / 60,
            rem % 60
        );
        let parsed = parse_retry_after(&text).unwrap();
        assert!(
            parsed > Duration::from_secs(3500) && parsed <= Duration::from_secs(3700),
            "{} -> {:?}",
            text,
            parsed
        );
    }

    #[test]
    fn retry_policy_and_rate_limit_builders() {
        let d = ProviderRetryPolicy::default();
        assert_eq!(d.max_attempts, 1);
        let p = ProviderRetryPolicy::attempts(0);
        assert_eq!(p.max_attempts, 1);
        let p = ProviderRetryPolicy::attempts(4).with_backoff_ms(10, 5).with_max_retry_after_ms(0);
        assert_eq!(p.max_attempts, 4);
        assert_eq!(p.base_backoff_ms, 10);
        assert_eq!(p.max_backoff_ms, 10); // never below base
        assert_eq!(p.max_retry_after_ms, 0);
        let r = RateLimit::new(0, Duration::from_secs(1));
        assert_eq!(r.max_requests, 1);

        let prov = OpenAiCompatibleProvider::new("http://127.0.0.1:1/v1", "m");
        assert_eq!(prov.retry_policy().max_attempts, 1);
        assert!(prov.rate_limit().is_none());
        let prov = prov
            .with_retry_policy(ProviderRetryPolicy::attempts(3))
            .with_rate_limit(5, Duration::from_millis(500));
        assert_eq!(prov.retry_policy().max_attempts, 3);
        assert_eq!(prov.rate_limit().unwrap().max_requests, 5);
    }
}

impl Provider for EchoProvider {
    fn name(&self) -> &str {
        &self.name
    }
    fn model(&self) -> String {
        "echo".to_string()
    }
    fn complete(
        &self,
        request: &CompletionRequest,
        ctx: &CallContext,
    ) -> Result<CompletionResponse> {
        ctx.check()?;
        *self.calls.lock().unwrap() += 1;
        let last_user = request
            .messages
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .map(|m| m.text().to_string())
            .unwrap_or_default();
        let text = format!("{}{}", self.prefix, last_user);
        let prompt_tokens: u64 = request
            .messages
            .iter()
            .map(|m| estimate_tokens(m.text()) + 4)
            .sum();
        let completion_tokens = estimate_tokens(&text);
        Ok(CompletionResponse {
            message: Message::assistant(text),
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
            finish_reason: Some("stop".to_string()),
            model: Some("echo".to_string()),
        })
    }
    fn stream(
        &self,
        request: &CompletionRequest,
        ctx: &CallContext,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<CompletionResponse> {
        let resp = self.complete(request, ctx)?;
        if let Some(text) = &resp.message.content {
            for chunk in split_chunks(text, self.delta_chars) {
                ctx.check()?;
                on_delta(chunk);
            }
        }
        Ok(resp)
    }
}
