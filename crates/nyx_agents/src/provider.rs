//! Provider-independent completion interface plus two kinds of adapters:
//!
//! * [`OpenAiCompatibleProvider`] speaks the OpenAI `/chat/completions` JSON
//!   wire format.  It never contains credentials: API keys are read from an
//!   environment variable at call time and only placed in the `Authorization`
//!   header (never logged, never included in error messages).
//!   Because the standard library has no TLS client, network I/O goes through
//!   the [`HttpTransport`] trait.  [`TcpHttpTransport`] supports plain
//!   `http://` endpoints (for example a local llama.cpp/Ollama-style server or
//!   a mock server in tests); HTTPS endpoints require injecting a transport
//!   backed by a TLS client.
//! * [`MockProvider`] and [`EchoProvider`] are deterministic offline providers
//!   for tests, examples and benchmarks.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nyx_json::Json;

use crate::message::{Message, Role, ToolCall};
use crate::tools::{CallContext, ToolSpec};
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
    pub body: String,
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

fn parse_http_url(url: &str) -> Result<ParsedUrl> {
    let rest = if let Some(r) = url.strip_prefix("http://") {
        r
    } else if url.starts_with("https://") {
        return Err(AgentError::Transport(
            "https:// requires a TLS-capable HttpTransport; the built-in TcpHttpTransport only supports http://"
                .to_string(),
        ));
    } else {
        return Err(AgentError::Transport(format!(
            "unsupported URL '{}': expected http:// or https://",
            url
        )));
    };
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], rest[i..].to_string()),
        None => (rest, "/".to_string()),
    };
    if authority.is_empty() || authority.contains('@') {
        return Err(AgentError::Transport(format!(
            "invalid URL authority in '{}'",
            url
        )));
    }
    let host_port = if authority.contains(':') {
        authority.to_string()
    } else {
        format!("{}:80", authority)
    };
    Ok(ParsedUrl {
        host_port,
        host_header: authority.to_string(),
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
        if data.len() < size + 2 {
            return Err(AgentError::Transport(
                "truncated chunked response".to_string(),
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
    let status: u16 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| AgentError::Transport(format!("malformed HTTP status '{}'", status_line)))?;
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
            if k.eq_ignore_ascii_case("host") || k.eq_ignore_ascii_case("content-length") {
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
        let (status, _headers, body_bytes) = parse_http_response(&raw)?;
        let body = String::from_utf8(body_bytes).map_err(|_| {
            AgentError::Transport("HTTP response body is not valid UTF-8".to_string())
        })?;
        Ok(HttpResponse { status, body })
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

pub struct OpenAiCompatibleProvider {
    base_url: String,
    model: String,
    /// Name of the environment variable holding the API key (`None` for
    /// unauthenticated local servers).  The value is read at call time.
    api_key_env: Option<String>,
    transport: Arc<dyn HttpTransport>,
    extra_headers: Vec<(String, String)>,
    request_timeout: Duration,
    pub default_temperature: Option<f64>,
    pub default_max_tokens: Option<u64>,
}

impl OpenAiCompatibleProvider {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> OpenAiCompatibleProvider {
        OpenAiCompatibleProvider {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            model: model.into(),
            api_key_env: None,
            transport: Arc::new(TcpHttpTransport::default()),
            extra_headers: Vec::new(),
            request_timeout: Duration::from_secs(60),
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
        let timeout = match ctx.remaining() {
            Some(rem) => rem.min(self.request_timeout),
            None => self.request_timeout,
        };
        let response =
            self.transport
                .post_json(&self.endpoint(), &headers, &payload, Some(timeout));
        ctx.check()?;
        let response = response?;
        if (200..300).contains(&response.status) {
            return parse_openai_response(&response.body);
        }
        let message = extract_error_message(&response.body);
        if response.status == 408 || response.status == 429 || response.status >= 500 {
            return Err(AgentError::ProviderHttp {
                status: response.status,
                message,
            });
        }
        Err(AgentError::ProviderHttp {
            status: response.status,
            message,
        })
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
    delta_chars: usize,
}

impl MockProvider {
    pub fn new(name: impl Into<String>) -> MockProvider {
        MockProvider {
            name: name.into(),
            turns: Mutex::new(VecDeque::new()),
            requests: Mutex::new(Vec::new()),
            delta_chars: 12,
        }
    }
    pub fn with_delta_chars(mut self, chars: usize) -> MockProvider {
        self.delta_chars = chars.max(1);
        self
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
        self.requests.lock().unwrap().push(request.clone());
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
                for chunk in split_chunks(text, self.delta_chars) {
                    ctx.check()?;
                    on_delta(chunk);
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
