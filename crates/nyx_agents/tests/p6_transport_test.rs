//! P6 transport tests: Windows WinHTTP client (HTTP/HTTPS, chunked streaming,
//! cancellation, timeouts, retries, connection reuse, error mapping), SSE
//! streaming through `OpenAiCompatibleProvider`, retry/rate-limit behaviour
//! and error mapping.  All automated tests use loopback servers only; real
//! HTTPS validation tests are opt-in via `NYXO_LIVE_HTTPS=1`.
#![cfg(windows)]

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use nyx_agents::message::Message;
use nyx_agents::provider::{
    parse_retry_after, CompletionRequest, HttpTransport, OpenAiCompatibleProvider, Provider,
    ProviderRetryPolicy,
};
use nyx_agents::tools::{CallContext, CancellationToken};
use nyx_agents::winhttp::WinHttpTransport;
use nyx_agents::AgentError;
use nyx_json::Json;

// ---------------------------------------------------------------------------
// Loopback HTTP/1.1 test server
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: String,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
    fn json(&self) -> Json {
        Json::parse(&self.body).unwrap_or(Json::Null)
    }
}

struct ServerResponse {
    status: u16,
    reason: &'static str,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    chunk_size: Option<usize>,
    chunk_delay: Option<Duration>,
    delay_before_headers: Option<Duration>,
    close: bool,
}

impl ServerResponse {
    fn new(status: u16, reason: &'static str, body: impl AsRef<[u8]>) -> ServerResponse {
        ServerResponse {
            status,
            reason,
            headers: Vec::new(),
            body: body.as_ref().to_vec(),
            chunk_size: None,
            chunk_delay: None,
            delay_before_headers: None,
            close: false,
        }
    }
    fn json(status: u16, body: impl AsRef<[u8]>) -> ServerResponse {
        ServerResponse::new(status, "OK", body).header("Content-Type", "application/json")
    }
    fn header(mut self, name: &str, value: &str) -> ServerResponse {
        self.headers.push((name.to_string(), value.to_string()));
        self
    }
    fn chunked(mut self, size: usize, delay: Duration) -> ServerResponse {
        self.chunk_size = Some(size.max(1));
        self.chunk_delay = Some(delay);
        self
    }
    fn delay_headers(mut self, delay: Duration) -> ServerResponse {
        self.delay_before_headers = Some(delay);
        self
    }
    #[allow(dead_code)]
    fn close(mut self) -> ServerResponse {
        self.close = true;
        self
    }
}

struct TestServer {
    addr: SocketAddr,
    accepts: Arc<AtomicUsize>,
}

impl TestServer {
    fn url(&self, path: &str) -> String {
        format!("http://{}{}", self.addr, path)
    }
    fn accept_count(&self) -> usize {
        self.accepts.load(Ordering::SeqCst)
    }
}

fn read_request(stream: &mut TcpStream) -> Option<Request> {
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        match stream.read(&mut tmp) {
            Ok(0) | Err(_) => return None,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.split("\r\n");
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let mut headers = Vec::new();
    let mut content_length = 0usize;
    let mut expect_continue = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                content_length = val.parse().unwrap_or(0);
            }
            if key == "expect" && val.eq_ignore_ascii_case("100-continue") {
                expect_continue = true;
            }
            headers.push((key, val));
        }
    }
    let mut body = buf[header_end + 4..].to_vec();
    if expect_continue && body.len() < content_length {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }
    while body.len() < content_length {
        match stream.read(&mut tmp) {
            Ok(0) | Err(_) => break,
            Ok(n) => body.extend_from_slice(&tmp[..n]),
        }
    }
    body.truncate(content_length);
    Some(Request {
        method,
        path,
        headers,
        body: String::from_utf8_lossy(&body).to_string(),
    })
}

fn handle_connection<F>(mut stream: TcpStream, handler: Arc<F>)
where
    F: Fn(Request) -> ServerResponse + Send + Sync + 'static,
{
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    loop {
        let Some(req) = read_request(&mut stream) else {
            break;
        };
        let req_close = req
            .headers
            .iter()
            .any(|(k, v)| k == "connection" && v.eq_ignore_ascii_case("close"));
        let resp = handler(req);
        if let Some(d) = resp.delay_before_headers {
            thread::sleep(d);
        }
        let mut head = format!("HTTP/1.1 {} {}\r\n", resp.status, resp.reason);
        for (k, v) in &resp.headers {
            head.push_str(&format!("{}: {}\r\n", k, v));
        }
        let close = resp.close || req_close;
        let has = |name: &str| {
            resp.headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case(name))
        };
        if close && !has("connection") {
            head.push_str("Connection: close\r\n");
        }
        if resp.chunk_size.is_some() {
            if !has("transfer-encoding") {
                head.push_str("Transfer-Encoding: chunked\r\n");
            }
        } else if !has("content-length") {
            head.push_str(&format!("Content-Length: {}\r\n", resp.body.len()));
        }
        head.push_str("\r\n");
        if stream.write_all(head.as_bytes()).is_err() {
            break;
        }
        let _ = stream.flush();
        if let Some(chunk_size) = resp.chunk_size {
            let mut failed = false;
            for chunk in resp.body.chunks(chunk_size) {
                if let Some(d) = resp.chunk_delay {
                    thread::sleep(d);
                }
                let prefix = format!("{:X}\r\n", chunk.len());
                if stream.write_all(prefix.as_bytes()).is_err()
                    || stream.write_all(chunk).is_err()
                    || stream.write_all(b"\r\n").is_err()
                    || stream.flush().is_err()
                {
                    failed = true;
                    break;
                }
            }
            if failed || stream.write_all(b"0\r\n\r\n").is_err() {
                break;
            }
            let _ = stream.flush();
        } else if stream.write_all(&resp.body).is_err() {
            break;
        } else {
            let _ = stream.flush();
        }
        if close {
            break;
        }
    }
    let _ = stream.shutdown(Shutdown::Both);
}

fn spawn_server<F>(handler: F) -> TestServer
where
    F: Fn(Request) -> ServerResponse + Send + Sync + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let accepts = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&accepts);
    let handler = Arc::new(handler);
    thread::spawn(move || {
        for conn in listener.incoming() {
            match conn {
                Ok(stream) => {
                    counter.fetch_add(1, Ordering::SeqCst);
                    let handler = Arc::clone(&handler);
                    thread::spawn(move || handle_connection(stream, handler));
                }
                Err(_) => break,
            }
        }
    });
    TestServer { addr, accepts }
}

fn completion_json(content: &str) -> String {
    format!(
        r#"{{"id":"chatcmpl-1","model":"test-model","choices":[{{"index":0,"message":{{"role":"assistant","content":"{}"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}}}"#,
        content
    )
}

fn sse_delta(content: &str) -> String {
    format!(
        "data: {{\"model\":\"test-model\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n",
        content
    )
}

fn sse_done() -> &'static str {
    "data: [DONE]\n\n"
}

// ---------------------------------------------------------------------------
// WinHttpTransport tests
// ---------------------------------------------------------------------------

#[test]
fn winhttp_plain_http_post_roundtrip_and_headers() {
    let server = spawn_server(|req: Request| {
        let mut echo = Json::obj();
        echo.set("method", Json::str(req.method.clone()));
        echo.set("path", Json::str(req.path.clone()));
        echo.set("body", Json::str(req.body.clone()));
        echo.set(
            "auth",
            Json::str(req.header("authorization").unwrap_or("<none>")),
        );
        echo.set(
            "custom",
            Json::str(req.header("x-custom-header").unwrap_or("<none>")),
        );
        echo.set(
            "content_type",
            Json::str(req.header("content-type").unwrap_or("<none>")),
        );
        ServerResponse::json(201, echo.stringify())
            .header("X-Response-Id", "resp-42")
            .header("X-Multi", "one")
            .header("Retry-After", "3")
    });
    let transport = WinHttpTransport::new();
    let headers = vec![
        ("Content-Type".to_string(), "application/json".to_string()),
        (
            "Authorization".to_string(),
            "Bearer secret-token".to_string(),
        ),
        ("X-Custom-Header".to_string(), "custom-value".to_string()),
    ];
    let resp = transport
        .post_json(
            &server.url("/v1/echo?x=1"),
            &headers,
            r#"{"hello":"world"}"#,
            Some(Duration::from_secs(5)),
        )
        .unwrap();
    assert_eq!(resp.status, 201);
    assert_eq!(resp.header("x-response-id"), Some("resp-42"));
    assert_eq!(resp.header("X-RESPONSE-ID"), Some("resp-42"));
    assert_eq!(resp.header("retry-after"), Some("3"));
    let j = Json::parse(&resp.body).unwrap();
    assert_eq!(j.get("method").unwrap().as_str(), Some("POST"));
    assert_eq!(j.get("path").unwrap().as_str(), Some("/v1/echo?x=1"));
    assert_eq!(
        j.get("body").unwrap().as_str(),
        Some(r#"{"hello":"world"}"#)
    );
    assert_eq!(j.get("auth").unwrap().as_str(), Some("Bearer secret-token"));
    assert_eq!(j.get("custom").unwrap().as_str(), Some("custom-value"));
    assert_eq!(
        j.get("content_type").unwrap().as_str(),
        Some("application/json")
    );
    assert_eq!(server.accept_count(), 1);
}

#[test]
fn winhttp_rejects_header_injection_and_bad_urls_before_network() {
    let server = spawn_server(|_| ServerResponse::json(200, "{}"));
    let transport = WinHttpTransport::new();
    let url = server.url("/x");
    let bad_headers = vec![
        ("X-Test".to_string(), "ok\r\nX-Evil: 1".to_string()),
        ("Bad Name".to_string(), "v".to_string()),
        ("X-Colon:Name".to_string(), "v".to_string()),
        ("X-Test".to_string(), "a\0b".to_string()),
    ];
    for (name, value) in bad_headers {
        let err = transport
            .post_json(
                &url,
                &[(name.clone(), value.clone())],
                "{}",
                Some(Duration::from_secs(2)),
            )
            .unwrap_err();
        assert!(
            matches!(err, AgentError::Transport(ref m) if m.contains("header")),
            "unexpected error for {}={:?}: {:?}",
            name,
            value,
            err
        );
    }
    for bad_url in [
        "ftp://example.com/x",
        "http://user:pw@example.com/x",
        "http://exa mple.com/x",
        "",
        "http://example.com:0/x",
    ] {
        let err = transport
            .post_json(bad_url, &[], "{}", Some(Duration::from_secs(2)))
            .unwrap_err();
        assert!(
            matches!(err, AgentError::Transport(_)),
            "expected transport error for '{}', got {:?}",
            bad_url,
            err
        );
    }
    assert_eq!(server.accept_count(), 0);

    // Host/Content-Length/Connection are managed by the transport and are not
    // forwarded from caller headers (so they cannot corrupt framing).
    let resp = transport
        .post_json(
            &url,
            &[
                ("Host".to_string(), "evil.example".to_string()),
                ("Content-Length".to_string(), "999".to_string()),
                ("Connection".to_string(), "close".to_string()),
            ],
            "{}",
            Some(Duration::from_secs(2)),
        )
        .unwrap();
    assert_eq!(resp.status, 200);
}

#[test]
fn winhttp_response_size_cap_is_enforced() {
    let server = spawn_server(|_| ServerResponse::json(200, vec![b'x'; 512]));
    let transport = WinHttpTransport::new().with_max_response_bytes(64);
    let err = transport
        .post_json(&server.url("/big"), &[], "{}", Some(Duration::from_secs(3)))
        .unwrap_err();
    assert!(
        matches!(err, AgentError::Transport(ref m) if m.contains("exceeds")),
        "{:?}",
        err
    );
    let ok = WinHttpTransport::new()
        .with_max_response_bytes(4096)
        .post_json(&server.url("/big"), &[], "{}", Some(Duration::from_secs(3)))
        .unwrap();
    assert_eq!(ok.body.len(), 512);
}

#[test]
fn winhttp_streams_chunks_incrementally() {
    // 64 bytes streamed in 8-byte chunks with a delay between each chunk.
    let body: String = (0..64).map(|i| (b'a' + (i % 26) as u8) as char).collect();
    let body_for_server = body.clone();
    let server = spawn_server(move |_| {
        ServerResponse::new(200, "OK", body_for_server.as_bytes())
            .header("Content-Type", "text/plain")
            .chunked(8, Duration::from_millis(60))
    });
    let transport = WinHttpTransport::new().with_stream_poll_interval(Duration::from_millis(10));
    let started = Instant::now();
    let mut collected = String::new();
    let mut first_callback: Option<Duration> = None;
    let mut callback_count = 0usize;
    let resp = transport
        .post_json_stream(
            &server.url("/stream"),
            &[("Content-Type".to_string(), "application/json".to_string())],
            "{}",
            Some(Duration::from_secs(5)),
            None,
            &mut |chunk| {
                if first_callback.is_none() {
                    first_callback = Some(started.elapsed());
                }
                callback_count += 1;
                collected.push_str(chunk);
                Ok(())
            },
        )
        .unwrap();
    let total = started.elapsed();
    assert_eq!(resp.status, 200);
    assert_eq!(resp.body, body);
    assert_eq!(collected, body);
    assert!(
        callback_count >= 2,
        "expected incremental callbacks, got {}",
        callback_count
    );
    let first = first_callback.unwrap();
    // The first chunk must arrive well before the full 8 * 60ms transfer ends.
    assert!(
        first + Duration::from_millis(80) < total,
        "first callback at {:?}, total {:?}",
        first,
        total
    );
}

#[test]
fn winhttp_decodes_multibyte_utf8_split_across_chunks() {
    // "héllo 😀 wörld" — 4-byte emoji and 2-byte letters split mid-sequence.
    let text = "héllo 😀 wörld — done";
    let bytes = text.as_bytes().to_vec();
    let total = bytes.len();
    let server = spawn_server(move |_| {
        ServerResponse::new(200, "OK", bytes.clone())
            .chunked(1, Duration::from_millis(1))
            .header("Content-Type", "text/plain; charset=utf-8")
    });
    let transport = WinHttpTransport::new();
    let mut streamed = String::new();
    let resp = transport
        .post_json_stream(
            &server.url("/utf8"),
            &[],
            "{}",
            Some(Duration::from_secs(10)),
            None,
            &mut |chunk| {
                streamed.push_str(chunk);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(resp.body, text);
    assert_eq!(streamed, text);
    assert!(total > 4);
}

#[test]
fn winhttp_timeout_maps_to_timeout_error() {
    let server = spawn_server(|_| {
        ServerResponse::json(200, "{}").delay_headers(Duration::from_millis(1200))
    });
    let transport = WinHttpTransport::new();
    let started = Instant::now();
    let err = transport
        .post_json(
            &server.url("/slow"),
            &[],
            "{}",
            Some(Duration::from_millis(150)),
        )
        .unwrap_err();
    let elapsed = started.elapsed();
    assert!(matches!(err, AgentError::Timeout(_)), "{:?}", err);
    assert!(
        elapsed < Duration::from_millis(900),
        "elapsed {:?}",
        elapsed
    );
}

#[test]
fn winhttp_cancel_interrupts_a_slow_stream() {
    // 40 chunks * 80ms = 3.2s if left alone; cancellation stops the read.
    let body = "x".repeat(40 * 4);
    let server = spawn_server(move |_| {
        ServerResponse::new(200, "OK", body.clone()).chunked(4, Duration::from_millis(80))
    });
    let transport = WinHttpTransport::new().with_stream_poll_interval(Duration::from_millis(10));
    let token = CancellationToken::new();
    let token_for_cb = token.clone();
    let started = Instant::now();
    let mut chunks = 0usize;
    let err = transport
        .post_json_stream(
            &server.url("/slow-stream"),
            &[],
            "{}",
            Some(Duration::from_secs(10)),
            Some(&token),
            &mut |_chunk| {
                chunks += 1;
                if chunks >= 2 {
                    token_for_cb.cancel();
                }
                Ok(())
            },
        )
        .unwrap_err();
    let elapsed = started.elapsed();
    assert!(matches!(err, AgentError::Cancelled(_)), "{:?}", err);
    assert!(
        elapsed < Duration::from_millis(1200),
        "elapsed {:?}",
        elapsed
    );

    // A pre-cancelled token fails immediately without reading the body.
    let token2 = CancellationToken::new();
    token2.cancel();
    let err = transport
        .post_json_stream(
            &server.url("/slow-stream"),
            &[],
            "{}",
            Some(Duration::from_secs(10)),
            Some(&token2),
            &mut |_| Ok(()),
        )
        .unwrap_err();
    assert!(matches!(err, AgentError::Cancelled(_)), "{:?}", err);
}

#[test]
fn winhttp_connection_refused_is_typed_transport_error() {
    // Bind then drop to obtain a port with no listener.
    let addr = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap()
    };
    let transport = WinHttpTransport::new().with_connect_timeout(Duration::from_millis(500));
    let err = transport
        .post_json(
            &format!("http://{}/nobody", addr),
            &[],
            "{}",
            // Windows may spend ~2s retrying a refused loopback connect
            // before reporting ERROR_WINHTTP_CANNOT_CONNECT (12029).
            Some(Duration::from_secs(8)),
        )
        .unwrap_err();
    assert!(
        matches!(err, AgentError::Transport(ref m) if m.contains("cannot connect")),
        "{:?}",
        err
    );
}

#[test]
fn winhttp_reuses_connection_for_sequential_requests() {
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_for_server = Arc::clone(&hits);
    let server = spawn_server(move |req: Request| {
        let n = hits_for_server.fetch_add(1, Ordering::SeqCst) + 1;
        ServerResponse::json(200, format!(r#"{{"n":{},"path":"{}"}}"#, n, req.path))
            .header("X-Keep", "yes")
    });
    let transport = WinHttpTransport::new();
    assert_eq!(transport.cached_connect_count(), 0);
    for i in 1..=5 {
        let resp = transport
            .post_json(
                &server.url(&format!("/item/{}", i)),
                &[("Content-Type".to_string(), "application/json".to_string())],
                "{}",
                Some(Duration::from_secs(5)),
            )
            .unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(resp.header("x-keep"), Some("yes"));
        let j = Json::parse(&resp.body).unwrap();
        assert_eq!(j.get("n").unwrap().as_i64(), Some(i as i64));
    }
    assert_eq!(hits.load(Ordering::SeqCst), 5);
    assert_eq!(
        server.accept_count(),
        1,
        "sequential keep-alive requests should share one TCP connection"
    );
    assert_eq!(transport.cached_connect_count(), 1);
}

// ---------------------------------------------------------------------------
// Provider integration over WinHTTP
// ---------------------------------------------------------------------------

fn ctx_with_timeout(ms: u64) -> CallContext {
    CallContext::with_timeout(Duration::from_millis(ms))
}

fn user_req(text: &str) -> CompletionRequest {
    CompletionRequest::new("test-model", vec![Message::user(text)])
}

#[test]
fn provider_complete_over_winhttp_uses_api_key_env_at_call_time() {
    let server = spawn_server(|req: Request| {
        let auth = req.header("authorization").unwrap_or("<none>").to_string();
        let j = req.json();
        let stream = j.get("stream").and_then(|v| v.as_bool());
        let stream_flag = stream
            .map(|b| b.to_string())
            .unwrap_or("<absent>".to_string());
        ServerResponse::json(
            200,
            completion_json(&format!("auth={} stream={}", auth, stream_flag)),
        )
    });
    let env_name = "NYXO_P6_TRANSPORT_KEY_COMPLETE";
    std::env::set_var(env_name, "sk-test-key-123");
    let provider =
        OpenAiCompatibleProvider::new(server.url("/v1"), "test-model").with_api_key_env(env_name);
    assert_eq!(provider.endpoint(), server.url("/v1/chat/completions"));
    let resp = provider
        .complete(&user_req("hi"), &ctx_with_timeout(5000))
        .unwrap();
    assert_eq!(
        resp.message.content.as_deref(),
        Some("auth=Bearer sk-test-key-123 stream=<absent>")
    );
    assert_eq!(resp.usage.total_tokens, 10);
    assert_eq!(resp.model.as_deref(), Some("test-model"));

    // The key is not stored in provider state: changing the env var changes
    // what is sent on the next call, and unsetting it yields a Provider error
    // that names the variable but never a key value.
    std::env::set_var(env_name, "sk-test-key-456");
    let resp2 = provider
        .complete(&user_req("hi"), &ctx_with_timeout(5000))
        .unwrap();
    assert_eq!(
        resp2.message.content.as_deref(),
        Some("auth=Bearer sk-test-key-456 stream=<absent>")
    );
    std::env::remove_var(env_name);
    let err = provider
        .complete(&user_req("hi"), &ctx_with_timeout(5000))
        .unwrap_err();
    match err {
        AgentError::Provider(m) => {
            assert!(m.contains(env_name), "{}", m);
            assert!(!m.contains("sk-test-key"), "{}", m);
        }
        other => panic!("unexpected error: {:?}", other),
    }
    std::env::remove_var(env_name);
}

#[test]
fn provider_retries_transient_statuses_and_honours_capped_retry_after() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let a = Arc::clone(&attempts);
    let server = spawn_server(move |_| {
        let n = a.fetch_add(1, Ordering::SeqCst) + 1;
        match n {
            1 => ServerResponse::new(
                500,
                "Internal Server Error",
                r#"{"error":{"message":"boom 500"}}"#,
            ),
            2 => ServerResponse::new(
                429,
                "Too Many Requests",
                r#"{"error":{"message":"slow down"}}"#,
            )
            .header("Retry-After", "5"),
            3 => ServerResponse::new(
                503,
                "Service Unavailable",
                r#"{"error":{"message":"later"}}"#,
            )
            .header("Retry-After", "0"),
            _ => ServerResponse::json(200, completion_json("recovered")),
        }
    });
    let provider = OpenAiCompatibleProvider::new(server.url("/v1"), "test-model")
        .with_retry_policy(
            ProviderRetryPolicy::attempts(4)
                .with_backoff_ms(5, 20)
                .with_max_retry_after_ms(60),
        );
    let started = Instant::now();
    let resp = provider
        .complete(&user_req("hi"), &ctx_with_timeout(5000))
        .unwrap();
    let elapsed = started.elapsed();
    assert_eq!(resp.message.content.as_deref(), Some("recovered"));
    assert_eq!(attempts.load(Ordering::SeqCst), 4);
    // Attempt 2 asked for 5s but the cap (60ms) was applied.
    assert!(
        elapsed >= Duration::from_millis(50),
        "elapsed {:?}",
        elapsed
    );
    assert!(
        elapsed < Duration::from_millis(1500),
        "elapsed {:?}",
        elapsed
    );
}

#[test]
fn provider_default_policy_does_not_retry_and_non_transient_4xx_is_final() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let a = Arc::clone(&attempts);
    let long_message = "E".repeat(600);
    let server = spawn_server(move |req: Request| {
        let n = a.fetch_add(1, Ordering::SeqCst) + 1;
        if req.path == "/v1/chat/completions" && n == 1 {
            return ServerResponse::json(500, r#"{"error":{"message":"server exploded"}}"#);
        }
        if n == 2 {
            return ServerResponse::json(
                401,
                format!(r#"{{"error":{{"message":"{}"}}}}"#, long_message),
            );
        }
        ServerResponse::json(200, completion_json("ok"))
    });
    let provider = OpenAiCompatibleProvider::new(server.url("/v1"), "test-model");
    let err = provider
        .complete(&user_req("hi"), &ctx_with_timeout(5000))
        .unwrap_err();
    match err {
        AgentError::ProviderHttp { status, message } => {
            assert_eq!(status, 500);
            assert_eq!(message, "server exploded");
        }
        other => panic!("unexpected: {:?}", other),
    }
    assert_eq!(attempts.load(Ordering::SeqCst), 1);

    // Even with retries configured, 401 is not retried and the message is
    // truncated to 300 characters.
    let provider = OpenAiCompatibleProvider::new(server.url("/v1"), "test-model")
        .with_retry_policy(ProviderRetryPolicy::attempts(4).with_backoff_ms(1, 2));
    let err = provider
        .complete(&user_req("hi"), &ctx_with_timeout(5000))
        .unwrap_err();
    match err {
        AgentError::ProviderHttp { status, message } => {
            assert_eq!(status, 401);
            assert_eq!(message.chars().count(), 300);
            assert!(!err_is_transient_status(status));
        }
        other => panic!("unexpected: {:?}", other),
    }
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
}

fn err_is_transient_status(status: u16) -> bool {
    AgentError::ProviderHttp {
        status,
        message: String::new(),
    }
    .is_transient()
}

#[test]
fn provider_malformed_success_body_is_provider_error_not_retried() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let a = Arc::clone(&attempts);
    let server = spawn_server(move |_| {
        a.fetch_add(1, Ordering::SeqCst);
        ServerResponse::json(200, "this is not json")
    });
    let provider = OpenAiCompatibleProvider::new(server.url("/v1"), "test-model")
        .with_retry_policy(ProviderRetryPolicy::attempts(3).with_backoff_ms(1, 2));
    let err = provider
        .complete(&user_req("hi"), &ctx_with_timeout(5000))
        .unwrap_err();
    assert!(
        matches!(err, AgentError::Provider(ref m) if m.contains("not valid JSON")),
        "{:?}",
        err
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 1);
}

#[test]
fn provider_stream_sse_content_tool_calls_and_usage_over_http() {
    let captured: Arc<Mutex<Option<Request>>> = Arc::new(Mutex::new(None));
    let cap = Arc::clone(&captured);
    let server = spawn_server(move |req: Request| {
        *cap.lock().unwrap() = Some(req);
        let body = [
            "data: {\"id\":\"cmpl-1\",\"model\":\"stream-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n".to_string(),
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"}}]}\n\n".to_string(),
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo, \"}}]}\n\n".to_string(),
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"wörld 😀\"}}]}\n\n".to_string(),
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"calc\",\"arguments\":\"{\\\"expr\\\":\"}}]}}]}\n\n".to_string(),
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"1+2\\\"}\"}}]}}]}\n\n".to_string(),
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n".to_string(),
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":7,\"total_tokens\":18}}\n\n".to_string(),
            "data: [DONE]\n\n".to_string(),
        ]
        .concat();
        ServerResponse::new(200, "OK", body)
            .header("Content-Type", "text/event-stream")
            // Small chunks split SSE lines and multi-byte UTF-8 sequences.
            .chunked(17, Duration::from_millis(2))
    });
    let env_name = "NYXO_P6_TRANSPORT_KEY_STREAM";
    std::env::set_var(env_name, "sk-stream-key");
    let transport = WinHttpTransport::new().with_stream_poll_interval(Duration::from_millis(10));
    let provider = OpenAiCompatibleProvider::new(server.url("/v1"), "test-model")
        .with_api_key_env(env_name)
        .with_transport(Arc::new(transport));
    let mut deltas: Vec<String> = Vec::new();
    let resp = provider
        .stream(&user_req("say hello"), &ctx_with_timeout(5000), &mut |d| {
            deltas.push(d.to_string())
        })
        .unwrap();
    assert_eq!(deltas, vec!["Hel", "lo, ", "wörld 😀"]);
    assert_eq!(resp.message.content.as_deref(), Some("Hello, wörld 😀"));
    assert_eq!(resp.message.tool_calls.len(), 1);
    assert_eq!(resp.message.tool_calls[0].id, "call_1");
    assert_eq!(resp.message.tool_calls[0].name, "calc");
    assert_eq!(
        resp.message.tool_calls[0]
            .arguments
            .get("expr")
            .and_then(|v| v.as_str()),
        Some("1+2")
    );
    assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(resp.model.as_deref(), Some("stream-model"));
    assert_eq!(resp.usage.prompt_tokens, 11);
    assert_eq!(resp.usage.completion_tokens, 7);
    assert_eq!(resp.usage.total_tokens, 18);

    let req = captured.lock().unwrap().take().unwrap();
    assert_eq!(req.method, "POST");
    assert_eq!(req.path, "/v1/chat/completions");
    assert_eq!(req.header("authorization"), Some("Bearer sk-stream-key"));
    let j = req.json();
    assert_eq!(j.get("stream").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(j.get("model").and_then(|v| v.as_str()), Some("test-model"));
    std::env::remove_var(env_name);
}

#[test]
fn provider_stream_tool_call_only_and_non_sse_fallback() {
    let server = spawn_server(|req: Request| {
        if req.path == "/tools/chat/completions" {
            let body = [
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c9\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"id\\\":\"}}]}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"7}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                "data: [DONE]\n\n",
            ]
            .concat();
            ServerResponse::new(200, "OK", body).header("Content-Type", "text/event-stream")
        } else {
            // Server ignores stream:true and returns an ordinary JSON body.
            ServerResponse::json(200, completion_json("plain-json-answer"))
        }
    });
    let provider_tools = OpenAiCompatibleProvider::new(server.url("/tools"), "m");
    let mut deltas = Vec::new();
    let resp = provider_tools
        .stream(&user_req("x"), &ctx_with_timeout(5000), &mut |d| {
            deltas.push(d.to_string())
        })
        .unwrap();
    assert!(deltas.is_empty());
    assert!(resp.message.content.is_none());
    assert_eq!(resp.message.tool_calls.len(), 1);
    assert_eq!(resp.message.tool_calls[0].id, "c9");
    assert_eq!(resp.message.tool_calls[0].name, "lookup");
    assert_eq!(
        resp.message.tool_calls[0]
            .arguments
            .get("id")
            .and_then(|v| v.as_i64()),
        Some(7)
    );
    assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));

    let provider_plain = OpenAiCompatibleProvider::new(server.url("/plain"), "m");
    let mut deltas = Vec::new();
    let resp = provider_plain
        .stream(&user_req("x"), &ctx_with_timeout(5000), &mut |d| {
            deltas.push(d.to_string())
        })
        .unwrap();
    assert_eq!(deltas, vec!["plain-json-answer"]);
    assert_eq!(resp.message.content.as_deref(), Some("plain-json-answer"));
    assert_eq!(resp.usage.total_tokens, 10);
}

#[test]
fn provider_stream_malformed_sse_and_error_events_map_to_provider_errors() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let a = Arc::clone(&attempts);
    let server = spawn_server(move |req: Request| {
        a.fetch_add(1, Ordering::SeqCst);
        let body = if req.path == "/malformed/chat/completions" {
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\ndata: {not-json}\n\n"
        } else if req.path == "/apierr/chat/completions" {
            "data: {\"error\":{\"message\":\"upstream overloaded\"}}\n\n"
        } else {
            ""
        };
        ServerResponse::new(200, "OK", body).header("Content-Type", "text/event-stream")
    });

    let provider = OpenAiCompatibleProvider::new(server.url("/malformed"), "m")
        .with_retry_policy(ProviderRetryPolicy::attempts(3).with_backoff_ms(1, 2));
    let mut deltas = Vec::new();
    let err = provider
        .stream(&user_req("x"), &ctx_with_timeout(5000), &mut |d| {
            deltas.push(d.to_string())
        })
        .unwrap_err();
    assert!(
        matches!(err, AgentError::Provider(ref m) if m.contains("not valid JSON")),
        "{:?}",
        err
    );
    assert_eq!(
        attempts.load(Ordering::SeqCst),
        1,
        "malformed SSE must not retry"
    );

    let provider = OpenAiCompatibleProvider::new(server.url("/apierr"), "m");
    let err = provider
        .stream(&user_req("x"), &ctx_with_timeout(5000), &mut |_| {})
        .unwrap_err();
    assert!(
        matches!(err, AgentError::Provider(ref m) if m.contains("upstream overloaded")),
        "{:?}",
        err
    );

    let provider = OpenAiCompatibleProvider::new(server.url("/empty"), "m");
    let err = provider
        .stream(&user_req("x"), &ctx_with_timeout(5000), &mut |_| {})
        .unwrap_err();
    assert!(
        matches!(err, AgentError::Provider(ref m) if m.contains("no SSE events")),
        "{:?}",
        err
    );
}

#[test]
fn provider_stream_retries_transient_error_before_any_sse_event() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let phase = Arc::new(AtomicUsize::new(0));
    let a = Arc::clone(&attempts);
    let p = Arc::clone(&phase);
    let server = spawn_server(move |_| {
        let n = a.fetch_add(1, Ordering::SeqCst) + 1;
        if p.load(Ordering::SeqCst) == 0 {
            if n == 1 {
                ServerResponse::json(503, r#"{"error":{"message":"busy"}}"#)
            } else {
                ServerResponse::json(200, completion_json("server ignored stream"))
            }
        } else if n <= 2 {
            ServerResponse::json(503, r#"{"error":{"message":"busy"}}"#)
        } else {
            ServerResponse::new(
                200,
                "OK",
                format!("{}{}", sse_delta("streamed"), sse_done()),
            )
            .header("Content-Type", "text/event-stream")
        }
    });
    let provider = OpenAiCompatibleProvider::new(server.url("/v1"), "m")
        .with_retry_policy(ProviderRetryPolicy::attempts(3).with_backoff_ms(5, 10));
    let mut deltas = Vec::new();
    let resp = provider
        .stream(&user_req("x"), &ctx_with_timeout(5000), &mut |d| {
            deltas.push(d.to_string())
        })
        .unwrap();
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    // Attempt 2 got a non-SSE JSON 200: that counts as success (no retry).
    assert_eq!(deltas, vec!["server ignored stream"]);
    assert_eq!(
        resp.message.content.as_deref(),
        Some("server ignored stream")
    );

    // Now with a third attempt needed through SSE.
    phase.store(1, Ordering::SeqCst);
    attempts.store(0, Ordering::SeqCst);
    let provider = OpenAiCompatibleProvider::new(server.url("/v1"), "m")
        .with_retry_policy(ProviderRetryPolicy::attempts(4).with_backoff_ms(5, 10));
    let mut deltas = Vec::new();
    let resp = provider
        .stream(&user_req("x"), &ctx_with_timeout(5000), &mut |d| {
            deltas.push(d.to_string())
        })
        .unwrap();
    assert_eq!(attempts.load(Ordering::SeqCst), 3);
    assert_eq!(deltas, vec!["streamed"]);
    assert_eq!(resp.message.content.as_deref(), Some("streamed"));
}

#[test]
fn provider_stream_cancel_mid_stream_stops_promptly() {
    // Lots of delayed chunks so an uncancelled read would take several seconds.
    let mut body = String::new();
    for i in 0..60 {
        body.push_str(&sse_delta(&format!("chunk{} ", i)));
    }
    body.push_str(sse_done());
    let server = spawn_server(move |_| {
        ServerResponse::new(200, "OK", body.clone())
            .header("Content-Type", "text/event-stream")
            .chunked(9, Duration::from_millis(40))
    });
    let transport = WinHttpTransport::new().with_stream_poll_interval(Duration::from_millis(10));
    let provider =
        OpenAiCompatibleProvider::new(server.url("/v1"), "m").with_transport(Arc::new(transport));
    let token = CancellationToken::new();
    let cancel_from_cb = token.clone();
    let ctx = CallContext::with_cancel(token);
    let mut deltas = Vec::new();
    let started = Instant::now();
    let err = provider
        .stream(&user_req("x"), &ctx, &mut |d| {
            deltas.push(d.to_string());
            cancel_from_cb.cancel();
        })
        .unwrap_err();
    let elapsed = started.elapsed();
    assert!(matches!(err, AgentError::Cancelled(_)), "{:?}", err);
    assert!(
        !deltas.is_empty(),
        "first delta should have arrived before cancellation"
    );
    assert!(
        deltas.len() < 60,
        "stream should stop early, got {} deltas",
        deltas.len()
    );
    assert!(
        elapsed < Duration::from_millis(1500),
        "elapsed {:?}",
        elapsed
    );

    // A deadline also aborts a slow stream.
    let provider = OpenAiCompatibleProvider::new(server.url("/v1"), "m").with_transport(Arc::new(
        WinHttpTransport::new().with_stream_poll_interval(Duration::from_millis(10)),
    ));
    let started = Instant::now();
    let err = provider
        .stream(&user_req("x"), &ctx_with_timeout(250), &mut |_| {})
        .unwrap_err();
    let elapsed = started.elapsed();
    assert!(matches!(err, AgentError::Timeout(_)), "{:?}", err);
    assert!(
        elapsed < Duration::from_millis(1500),
        "elapsed {:?}",
        elapsed
    );
}

#[test]
fn provider_rate_limiter_spaces_attempts_and_is_cancellable() {
    let server = spawn_server(|_| ServerResponse::json(200, completion_json("ok")));
    let provider = OpenAiCompatibleProvider::new(server.url("/v1"), "m")
        .with_rate_limit(2, Duration::from_millis(220));
    let started = Instant::now();
    for _ in 0..3 {
        let resp = provider
            .complete(&user_req("x"), &ctx_with_timeout(5000))
            .unwrap();
        assert_eq!(resp.message.content.as_deref(), Some("ok"));
    }
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_millis(190),
        "third attempt should wait for the window, elapsed {:?}",
        elapsed
    );

    // A rate-limited wait is interruptible by the call deadline.
    let provider = OpenAiCompatibleProvider::new(server.url("/v1"), "m")
        .with_rate_limit(1, Duration::from_secs(30));
    provider
        .complete(&user_req("x"), &ctx_with_timeout(5000))
        .unwrap();
    let started = Instant::now();
    let err = provider
        .complete(&user_req("x"), &ctx_with_timeout(120))
        .unwrap_err();
    assert!(matches!(err, AgentError::Timeout(_)), "{:?}", err);
    assert!(started.elapsed() < Duration::from_millis(1000));
}

// ---------------------------------------------------------------------------
// Opt-in live HTTPS checks (manual evidence; skipped unless NYXO_LIVE_HTTPS=1)
// ---------------------------------------------------------------------------

#[test]
fn winhttp_live_https_certificate_validation() {
    if std::env::var("NYXO_LIVE_HTTPS").ok().as_deref() != Some("1") {
        eprintln!("skipping live HTTPS test (set NYXO_LIVE_HTTPS=1 to run)");
        return;
    }
    let transport = WinHttpTransport::new();
    let good_url =
        std::env::var("NYXO_LIVE_HTTPS_URL").unwrap_or_else(|_| "https://example.com/".to_string());
    // Any HTTP status proves the TLS handshake and certificate validation
    // succeeded; a certificate problem surfaces as a Transport error.
    let resp = transport
        .post_json(
            &good_url,
            &[("Content-Type".to_string(), "application/json".to_string())],
            "{}",
            Some(Duration::from_secs(20)),
        )
        .unwrap_or_else(|e| panic!("HTTPS request to {} failed: {:?}", good_url, e));
    assert!(resp.status >= 100, "unexpected status {}", resp.status);
    eprintln!("live HTTPS {} -> HTTP {}", good_url, resp.status);

    // Optional bad-certificate endpoint (self-signed / expired / wrong host)
    // supplied via environment: must be rejected with a certificate error.
    if let Ok(bad_url) = std::env::var("NYXO_LIVE_HTTPS_BAD_URL") {
        let err = transport
            .post_json(&bad_url, &[], "{}", Some(Duration::from_secs(20)))
            .expect_err("bad certificate endpoint must be rejected");
        match &err {
            AgentError::Transport(m) => {
                assert!(
                    m.contains("certificate") || m.contains("TLS"),
                    "expected certificate/TLS error, got: {}",
                    m
                );
                eprintln!("live HTTPS {} rejected: {}", bad_url, m);
            }
            other => panic!("expected Transport certificate error, got {:?}", other),
        }
    }
}

#[test]
fn retry_after_parsing_is_shared_with_provider() {
    // Cross-check through the public export used by provider retry logic.
    assert_eq!(parse_retry_after("1"), Some(Duration::from_secs(1)));
    let mut queue: VecDeque<&str> = VecDeque::new();
    queue.push_back("x");
    assert_eq!(queue.pop_front(), Some("x"));
    let _ = <WinHttpTransport as HttpTransport>::post_json;
}
