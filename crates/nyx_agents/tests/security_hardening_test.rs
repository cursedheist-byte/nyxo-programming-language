//! P13 security hardening regression tests for agent tool policy, secret
//! redaction, sandbox paths, HTTP transport validation, JSON pointers and SSE.

mod common;

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

use common::temp_dir;
use nyx_agents::provider::{parse_http_response, HttpTransport, TcpHttpTransport};
use nyx_agents::sse::{parse_sse_document, OpenAiStreamDecoder, SseEvent, SseParser};
use nyx_agents::tools::{
    json_pointer, redact_json, AuditOutcome, CallContext, Capability, FnTool, SandboxPolicy,
    ToolPolicy, ToolRegistry, ToolSpec,
};
use nyx_agents::AgentError;
use nyx_json::Json;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn network_spec() -> ToolSpec {
    ToolSpec::new(
        "net_tool",
        "test network tool",
        Json::obj(),
        vec![Capability::Network],
    )
}

fn register_network(reg: &mut ToolRegistry, policy: ToolPolicy) -> nyx_agents::Result<()> {
    reg.register(
        Box::new(FnTool::new(network_spec(), |_, _| Ok(Json::str("ok")))),
        policy,
    )
}

// ---------------------------------------------------------------------------
// SandboxPolicy::allow_network enforcement
// ---------------------------------------------------------------------------

#[test]
fn allow_network_is_enforced_for_sandboxed_network_tools() {
    let dir = temp_dir("net_sandbox");
    let sandbox = SandboxPolicy::new(&dir).unwrap();
    assert!(!sandbox.allow_network, "default sandbox must deny network");

    // Registering a Network tool with a sandbox that has not enabled network
    // access is rejected up front.
    let mut reg = ToolRegistry::new();
    let err = register_network(&mut reg, ToolPolicy::network(Some(sandbox.clone()))).unwrap_err();
    assert!(matches!(err, AgentError::Invalid(_)), "{:?}", err);
    assert!(err.to_string().contains("allow_network"), "{}", err);
    assert!(!reg.contains("net_tool"));

    // Explicitly enabling network on the sandbox admits the tool.
    let net_sandbox = sandbox.clone().with_network(true);
    register_network(&mut reg, ToolPolicy::network(Some(net_sandbox))).unwrap();
    assert_eq!(
        reg.execute("net_tool", &Json::obj(), &CallContext::new())
            .unwrap(),
        Json::str("ok")
    );

    // Tightening the sandbox through set_policy is rejected and leaves the
    // working policy unchanged.
    let err = reg
        .set_policy("net_tool", ToolPolicy::network(Some(sandbox.clone())))
        .unwrap_err();
    assert!(err.to_string().contains("allow_network"), "{}", err);
    assert_eq!(
        reg.execute("net_tool", &Json::obj(), &CallContext::new())
            .unwrap(),
        Json::str("ok")
    );

    // A capability-style network policy without a sandbox keeps working: the
    // explicit Network capability grant is the only constraint when no
    // sandbox is attached.
    let mut no_sandbox = ToolRegistry::new();
    register_network(&mut no_sandbox, ToolPolicy::network(None)).unwrap();
    assert_eq!(
        no_sandbox
            .execute("net_tool", &Json::obj(), &CallContext::new())
            .unwrap(),
        Json::str("ok")
    );

    // Compute-only policy still denies the Network capability at execution
    // and audits it as Denied.
    let mut compute_only = ToolRegistry::new();
    register_network(&mut compute_only, ToolPolicy::compute()).unwrap();
    let err = compute_only
        .execute("net_tool", &Json::obj(), &CallContext::new())
        .unwrap_err();
    assert!(matches!(err, AgentError::PermissionDenied(_)), "{:?}", err);
    assert_eq!(
        compute_only.audit_entries()[0].outcome,
        AuditOutcome::Denied
    );

    // A file-only policy never implicitly grants network either.
    let mut file_policy = ToolPolicy::read_files(sandbox.clone());
    file_policy.allowed_capabilities.push(Capability::Network);
    let mut mixed = ToolRegistry::new();
    let err = register_network(&mut mixed, file_policy).unwrap_err();
    assert!(err.to_string().contains("allow_network"), "{}", err);

    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Audit redaction
// ---------------------------------------------------------------------------

#[test]
fn redaction_covers_hyphenated_and_cookie_style_secret_keys() {
    let secrets = [
        "v-api-key",
        "v-x-api-key",
        "v-api-dotkey",
        "v-passwd",
        "v-user-pwd",
        "v-pwd",
        "v-cookie",
        "v-set-cookie",
        "v-private-key",
        "v-client-secret",
        "v-refresh-token",
        "v-auth-header",
        "v-password",
        "v-nested-secret",
        "v-array-secret",
    ];
    let mut o = Json::obj();
    o.set("api-key", Json::str(secrets[0]));
    o.set("X-API-Key", Json::str(secrets[1]));
    o.set("api.key", Json::str(secrets[2]));
    o.set("passwd", Json::str(secrets[3]));
    o.set("user_pwd", Json::str(secrets[4]));
    o.set("pwd", Json::str(secrets[5]));
    o.set("Cookie", Json::str(secrets[6]));
    o.set("set-cookie", Json::str(secrets[7]));
    o.set("private-key", Json::str(secrets[8]));
    o.set("client-secret", Json::str(secrets[9]));
    o.set("refresh_token", Json::str(secrets[10]));
    o.set("Authorization", Json::str(secrets[11]));
    o.set("password", Json::str(secrets[12]));
    o.set("nested", {
        let mut n = Json::obj();
        n.set("x-api-key", Json::str(secrets[13]));
        n
    });
    o.set("items", {
        let mut item = Json::obj();
        item.set("client_secret", Json::str(secrets[14]));
        Json::Array(vec![item])
    });
    // Non-secret names must survive.
    o.set("query", Json::str("hello world"));
    o.set("computer", Json::str("terminal"));
    o.set("keyboard", Json::str("qwerty"));
    o.set("monkey", Json::str("banana"));

    let redacted = redact_json(&o);
    let text = redacted.stringify();
    for secret in secrets {
        assert!(!text.contains(secret), "leaked {} in {}", secret, text);
    }
    for benign in ["hello world", "terminal", "qwerty", "banana"] {
        assert!(
            text.contains(benign),
            "benign value {} redacted in {}",
            benign,
            text
        );
    }
    // Redaction happened at every depth, not just top level.
    assert_eq!(
        redacted.get("nested").and_then(|n| n.get("x-api-key")),
        Some(&Json::str("[REDACTED]"))
    );
    assert_eq!(
        redacted
            .get("items")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|i| i.get("client_secret")),
        Some(&Json::str("[REDACTED]"))
    );
}

// ---------------------------------------------------------------------------
// Sandbox path confinement
// ---------------------------------------------------------------------------

fn try_symlink_dir(src: &std::path::Path, dst: &std::path::Path) -> bool {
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
fn sandbox_rejects_traversal_absolute_nul_and_symlink_escapes() {
    let dir = temp_dir("sandbox_escape");
    let outside = temp_dir("sandbox_outside");
    fs::write(outside.join("secret.txt"), "top secret").unwrap();
    let sandbox = SandboxPolicy::workspace(&dir).unwrap();
    let readonly = SandboxPolicy::new(&dir).unwrap();

    for bad in [
        "../secret.txt",
        "..\\secret.txt",
        "sub/../../secret.txt",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "\\\\server\\share\\file",
        "a\0b",
        "",
        "   ",
    ] {
        assert!(
            sandbox.resolve_read(bad).is_err(),
            "resolve_read accepted {:?}",
            bad
        );
        assert!(
            sandbox.resolve_write(bad).is_err(),
            "resolve_write accepted {:?}",
            bad
        );
    }
    // Absolute POSIX-looking paths are unsafe components on every platform;
    // drive-relative oddities such as `C:file` are not absolute but include a
    // prefix component and must also be rejected.
    assert!(sandbox.resolve_read("C:secret.txt").is_err());

    assert!(matches!(
        readonly.resolve_write("new.txt"),
        Err(AgentError::PermissionDenied(_))
    ));

    // A real file inside the root resolves fine.
    fs::write(dir.join("ok.txt"), "ok").unwrap();
    assert!(sandbox.resolve_read("ok.txt").unwrap().ends_with("ok.txt"));
    assert!(sandbox
        .resolve_write("sub/new.txt")
        .unwrap()
        .ends_with("new.txt"));

    // Symlink inside the sandbox pointing outside must not be traversable.
    let link = dir.join("link");
    if try_symlink_dir(&outside, &link) {
        let err = sandbox.resolve_read("link/secret.txt").unwrap_err();
        assert!(matches!(err, AgentError::PermissionDenied(_)), "{:?}", err);
        assert!(err.to_string().contains("outside the sandbox"), "{}", err);
        let err = sandbox.resolve_write("link/new.txt").unwrap_err();
        assert!(matches!(err, AgentError::PermissionDenied(_)), "{:?}", err);
        // Writing through the built-in tool must also fail and leave no file.
        let reg = ToolRegistry::with_file_tools(sandbox.clone());
        let mut args = Json::obj();
        args.set("path", Json::str("link/pwned.txt"));
        args.set("content", Json::str("x"));
        assert!(reg
            .execute("write_file", &args, &CallContext::new())
            .is_err());
        assert!(!outside.join("pwned.txt").exists());
    }

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&outside);
}

// ---------------------------------------------------------------------------
// HTTP transport: header injection, reserved headers, URL validation, chunked
// ---------------------------------------------------------------------------

#[test]
fn tcp_transport_rejects_header_injection_and_bad_urls_before_io() {
    let transport = TcpHttpTransport::default();
    let timeout = Some(Duration::from_millis(100));

    let bad_headers: &[(&str, &str)] = &[
        ("X-Test", "ok\r\nX-Injected: 1"),
        ("X-Test", "ok\nX-Injected: 1"),
        ("X-Test", "ok\rX-Injected: 1"),
        ("X-Test", "ok\0evil"),
        ("Bad Name", "v"),
        ("Bad:Name", "v"),
        ("", "v"),
        ("Bad\nName", "v"),
    ];
    for (name, value) in bad_headers {
        let err = transport
            .post_json(
                "http://127.0.0.1:1/",
                &[(name.to_string(), value.to_string())],
                "{}",
                timeout,
            )
            .unwrap_err();
        assert!(matches!(err, AgentError::Transport(_)), "{:?}", err);
        let msg = err.to_string();
        assert!(
            msg.contains("invalid HTTP header"),
            "unexpected error for {:?}/{:?}: {}",
            name,
            value,
            msg
        );
    }

    let bad_urls = [
        "",
        "ftp://example.com/x",
        "https://example.com/v1",
        "http://exa mple.com/x",
        "http://exa\tmple.com/x",
        "http://example.com\r\nX: y/",
        "http://user:pw@example.com/x",
        "http://example.com:0/x",
        "http://example.com:65536/x",
        "http://example.com:abc/x",
        "http://example.com:80:90/x",
        "http://example.com\\evil/x",
        "http://exa\"mple.com/x",
        "http://exa<mple.com/x",
        "http://[::1/x",
        "http://[zz::1]/x",
        "http://[::1]suffix/x",
        "http:///no-host",
    ];
    for url in bad_urls {
        let err = transport.post_json(url, &[], "{}", timeout).unwrap_err();
        assert!(matches!(err, AgentError::Transport(_)), "{url}: {:?}", err);
    }
}

fn read_request(stream: &mut std::net::TcpStream) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    if buf.len() >= pos + 4 + 2 {
                        // Test body is "{}" (Content-Length: 2).
                        break;
                    }
                }
            }
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

#[test]
fn tcp_transport_does_not_forward_reserved_framing_headers_or_fragments() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_millis(500)))
            .unwrap();
        let req = read_request(&mut stream);
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
            .unwrap();
        stream.flush().unwrap();
        req
    });
    let transport = TcpHttpTransport::default();
    let headers = vec![
        ("X-Ok".to_string(), "yes".to_string()),
        ("Host".to_string(), "evil.example".to_string()),
        ("Content-Length".to_string(), "999".to_string()),
        ("Transfer-Encoding".to_string(), "chunked".to_string()),
        ("Connection".to_string(), "keep-alive".to_string()),
    ];
    let url = format!("http://{}/path?q=1#fragment", addr);
    let resp = transport
        .post_json(&url, &headers, "{}", Some(Duration::from_secs(2)))
        .unwrap();
    assert_eq!(resp.status, 200);
    assert_eq!(resp.body, "ok");
    let req = server.join().unwrap();
    let lower = req.to_ascii_lowercase();
    assert!(
        req.starts_with("POST /path?q=1 HTTP/1.1\r\n"),
        "request line: {:?}",
        req
    );
    assert!(!req.contains("fragment"), "{}", req);
    assert!(!req.contains("evil.example"), "{}", req);
    assert_eq!(lower.matches("content-length:").count(), 1, "{}", req);
    assert!(req.contains("Content-Length: 2\r\n"), "{}", req);
    assert!(!lower.contains("transfer-encoding"), "{}", req);
    assert!(!lower.contains("keep-alive"), "{}", req);
    assert!(req.contains("\r\nX-Ok: yes\r\n"), "{}", req);
}

#[test]
fn parse_http_response_rejects_hostile_chunk_framing_without_panicking() {
    let errors = [
        // Chunk size = usize::MAX: must fail without `size + 2` overflow.
        format!(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{}\r\nabc",
            "f".repeat(16)
        ),
        // Chunk size larger than usize: parse error.
        format!(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{}\r\nabc",
            "f".repeat(40)
        ),
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\nabc\r\n0\r\n\r\n".to_string(),
        // Missing CRLF after chunk payload.
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabcXY\r\n0\r\n\r\n".to_string(),
        // Truncated payload.
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nabc".to_string(),
        // Missing terminating chunk line.
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc".to_string(),
        // No header terminator.
        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n".to_string(),
        // Bad status lines.
        "HTTP/1.1 abc OK\r\n\r\n".to_string(),
        "JUNK 200 OK\r\n\r\n".to_string(),
        "HTTP/1.1\r\n\r\n".to_string(),
    ];
    for raw in &errors {
        let err = parse_http_response(raw.as_bytes()).unwrap_err();
        assert!(matches!(err, AgentError::Transport(_)), "{:?}", err);
    }
    // Non-UTF-8 headers are rejected.
    assert!(parse_http_response(b"HTTP/1.1 200 OK\r\nX: \xff\r\n\r\n").is_err());

    // Valid framing variants.
    let (status, headers, body) = parse_http_response(
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nX-A: 1\r\n\r\n5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\n\r\n",
    )
    .unwrap();
    assert_eq!(status, 200);
    assert_eq!(
        headers
            .iter()
            .find(|(k, _)| k == "x-a")
            .map(|(_, v)| v.as_str()),
        Some("1")
    );
    assert_eq!(body, b"hello world");
    let (status, _, body) = parse_http_response(
        b"HTTP/1.0 204 No Content\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
    )
    .unwrap();
    assert_eq!(status, 204);
    assert!(body.is_empty());

    // Deterministic byte mutations of valid responses must never panic.
    let seeds: &[&[u8]] = &[
        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n",
        b"HTTP/1.1 404 Not Found\r\nX-Test: 1\r\n\r\n",
    ];
    let alphabet = b"HTTP/1.1 200 OK\r\n:chunked0123456789abcdefABCDEF \t{}[];\x00\xff";
    let mut rng = Rng::new(0x4854_5450_1337_0001);
    for _ in 0..3_000 {
        let seed = seeds[rng.below(seeds.len())];
        let mut bytes = seed.to_vec();
        for _ in 0..(1 + rng.below(5)) {
            match rng.below(4) {
                0 if !bytes.is_empty() => {
                    let i = rng.below(bytes.len());
                    bytes[i] = alphabet[rng.below(alphabet.len())];
                }
                1 => {
                    let i = rng.below(bytes.len() + 1);
                    bytes.insert(i, alphabet[rng.below(alphabet.len())]);
                }
                2 if !bytes.is_empty() => {
                    let i = rng.below(bytes.len());
                    bytes.remove(i);
                }
                _ => {
                    let n = rng.below(bytes.len() + 1);
                    bytes.truncate(n);
                }
            }
        }
        if let Ok((status, headers, body)) = parse_http_response(&bytes) {
            assert!(!headers.is_empty() || status >= 100);
            assert!(body.len() <= bytes.len());
        }
    }
}

// ---------------------------------------------------------------------------
// JSON pointer
// ---------------------------------------------------------------------------

#[test]
fn json_pointer_handles_escapes_and_rejects_bad_tokens() {
    let doc =
        Json::parse(r#"{"a/ b":{"~key":[10,{"":null}]},"arr":[1,2,3],"":{"x":true},"é":"u"}"#)
            .unwrap();
    assert_eq!(json_pointer(&doc, "").unwrap(), &doc);
    assert_eq!(json_pointer(&doc, "/a~1 b/~0key/1/").unwrap(), &Json::Null);
    assert_eq!(
        json_pointer(&doc, "/a~1 b/~0key/0").unwrap(),
        &Json::Int(10)
    );
    assert_eq!(json_pointer(&doc, "/").unwrap(), doc.get("").unwrap());
    assert_eq!(json_pointer(&doc, "/é").unwrap(), &Json::str("u"));

    let bad = [
        "a",                                   // missing leading slash
        "/missing",                            // key not found
        "/arr/3",                              // out of range
        "/arr/-",                              // append token is invalid for lookup
        "/arr/01",                             // leading zero
        "/arr/-1",                             // negative
        "/arr/x",                              // non numeric
        "/arr/999999999999999999999999999999", // overflow
        "/arr/0/deeper",                       // descend into scalar
        "/a/0",                                // scalar key lookup fails
    ];
    for p in bad {
        let err = json_pointer(&doc, p).unwrap_err();
        assert!(
            matches!(err, AgentError::NotFound(_) | AgentError::Validation(_)),
            "pointer {:?}: {:?}",
            p,
            err
        );
    }
}

// ---------------------------------------------------------------------------
// SSE parser and streaming decoder
// ---------------------------------------------------------------------------

#[test]
fn sse_parser_is_chunk_boundary_independent() {
    let doc = ": comment\r\nretry: 1000\r\nevent: message\r\nid: 7\r\ndata: line1\r\ndata:line2\r\n\r\ndata: {\"a\":1}\r\n\r\nevent: ping\n\nid: bad\0id\ndata: x\r\rdata\n\n";
    let whole = parse_sse_document(doc);
    assert_eq!(whole.len(), 4, "{:?}", whole);
    assert_eq!(whole[0].data, "line1\nline2");
    assert_eq!(whole[0].event.as_deref(), Some("message"));
    assert_eq!(whole[0].id.as_deref(), Some("7"));
    assert_eq!(whole[1].data, "{\"a\":1}");
    assert_eq!(whole[2].data, "x");
    assert_eq!(whole[3].data, "");

    // Feed one character at a time (splits CRLF pairs and lines).
    let mut parser = SseParser::new();
    let mut incremental = Vec::new();
    for ch in doc.chars() {
        let mut one = [0u8; 4];
        incremental.extend(parser.feed(ch.encode_utf8(&mut one)));
    }
    if let Some(ev) = parser.finish() {
        incremental.push(ev);
    }
    assert_eq!(incremental, whole);
    assert!(parser.events_dispatched() >= 4);

    // Feeding arbitrary chunks yields the same events.
    let mut parser = SseParser::new();
    let mut chunked = Vec::new();
    for chunk in doc.as_bytes().chunks(3) {
        let s = std::str::from_utf8(chunk).unwrap();
        chunked.extend(parser.feed(s));
    }
    if let Some(ev) = parser.finish() {
        chunked.push(ev);
    }
    assert_eq!(chunked, whole);
}

#[test]
fn sse_parser_random_inputs_never_panic_and_are_chunk_invariant() {
    let mut rng = Rng::new(0x5353_4500_0bad_f00d);
    let pieces = [
        "data:", "data: ", "event:", "id:", "retry:", ":", "\r\n", "\r", "\n", " ", "a", "{", "}",
        "\0", "é", "😀", "[DONE]", "\"", "\\",
    ];
    for _ in 0..2_000 {
        let n = rng.below(30);
        let mut doc = String::new();
        for _ in 0..n {
            doc.push_str(pieces[rng.below(pieces.len())]);
        }
        let whole = parse_sse_document(&doc);
        let mut parser = SseParser::new();
        let mut inc: Vec<SseEvent> = Vec::new();
        for ch in doc.chars() {
            let mut one = [0u8; 4];
            inc.extend(parser.feed(ch.encode_utf8(&mut one)));
        }
        if let Some(ev) = parser.finish() {
            inc.push(ev);
        }
        assert_eq!(inc, whole, "doc={:?}", doc);
        assert!(whole.len() <= doc.matches('\n').count() + doc.matches('\r').count() + 2);
    }
}

fn decode_stream_in_pieces(
    parts: &[&str],
) -> nyx_agents::Result<Option<nyx_agents::provider::CompletionResponse>> {
    let mut dec = OpenAiStreamDecoder::new();
    let mut text = String::new();
    for part in parts {
        dec.feed(part, &mut |d| text.push_str(d))?;
    }
    // Deltas are delivered via callback; the assembled content is compared by
    // the caller through the returned response.
    let _ = text;
    dec.finish(&mut |_| {})
}

#[test]
fn openai_stream_decoder_handles_split_chunks_and_errors() {
    let stream = concat!(
        "data: {\"id\":\"x\",\"model\":\"nyx-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hel\"}}]}\r\n\r\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"}}]}\r\n\r\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}\r\n\r\n",
        "data: [DONE]\r\n\r\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"AFTER DONE\"}}]}\r\n\r\n",
    );

    // Whole stream.
    let mut dec = OpenAiStreamDecoder::new();
    let mut deltas = String::new();
    dec.feed(stream, &mut |d| deltas.push_str(d)).unwrap();
    let resp = dec.finish(&mut |_| {}).unwrap().expect("SSE response");
    assert_eq!(deltas, "Hello");
    assert_eq!(resp.message.content.as_deref(), Some("Hello"));
    assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
    assert_eq!(resp.model.as_deref(), Some("nyx-model"));
    assert_eq!(resp.usage.total_tokens, 5);
    assert!(dec.saw_sse());
    assert_eq!(dec.raw_body().len(), stream.len());

    // Split into every possible single byte (valid UTF-8: stream is ASCII).
    for cut in 1..stream.len() {
        let (a, b) = stream.split_at(cut);
        let mut dec = OpenAiStreamDecoder::new();
        let mut text = String::new();
        dec.feed(a, &mut |d| text.push_str(d)).unwrap();
        dec.feed(b, &mut |d| text.push_str(d)).unwrap();
        let r = dec.finish(&mut |_| {}).unwrap().unwrap();
        assert_eq!(text, "Hello");
        assert_eq!(r.message.content.as_deref(), Some("Hello"));
    }

    // Char-by-char streaming produces the same result.
    let mut dec = OpenAiStreamDecoder::new();
    let mut text = String::new();
    for ch in stream.chars() {
        let mut one = [0u8; 4];
        dec.feed(ch.encode_utf8(&mut one), &mut |d| text.push_str(d))
            .unwrap();
    }
    let r = dec.finish(&mut |_| {}).unwrap().unwrap();
    assert_eq!(text, "Hello");
    assert_eq!(r.message.content.as_deref(), Some("Hello"));

    // Non-SSE JSON body falls back to non-streaming handling.
    let mut dec = OpenAiStreamDecoder::new();
    dec.feed("{\"choices\":[]}", &mut |_| {}).unwrap();
    assert!(dec.finish(&mut |_| {}).unwrap().is_none());
    assert!(!dec.saw_sse());

    // Malformed SSE payload is an explicit provider error.
    let mut dec = OpenAiStreamDecoder::new();
    let feed_err = dec.feed("data: {not json}\n\n", &mut |_| {});
    let err = match feed_err {
        Err(e) => e,
        Ok(()) => dec.finish(&mut |_| {}).unwrap_err(),
    };
    assert!(matches!(err, AgentError::Provider(_)), "{:?}", err);

    // Error events surface at finish.
    let mut dec = OpenAiStreamDecoder::new();
    dec.feed(
        "data: {\"error\":{\"message\":\"quota exceeded\"}}\n\n",
        &mut |_| {},
    )
    .unwrap();
    let err = dec.finish(&mut |_| {}).unwrap_err();
    assert!(matches!(err, AgentError::Provider(_)));
    assert!(err.to_string().contains("quota exceeded"), "{}", err);

    // Streamed tool-call arguments are assembled and parsed at finish.
    let tool_stream = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"calc\",\"arguments\":\"{\\\"x\\\":\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"2}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n",
    );
    let mut dec = OpenAiStreamDecoder::new();
    dec.feed(tool_stream, &mut |_| {}).unwrap();
    let resp = dec.finish(&mut |_| {}).unwrap().unwrap();
    assert_eq!(resp.message.tool_calls.len(), 1);
    assert_eq!(resp.message.tool_calls[0].name, "calc");
    assert_eq!(
        resp.message.tool_calls[0].arguments.get("x"),
        Some(&Json::Int(2))
    );

    // Invalid streamed tool-call JSON fails at finish.
    let bad_tool = "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":\"{bad\"}}]}}]}\n\n";
    let mut dec = OpenAiStreamDecoder::new();
    dec.feed(bad_tool, &mut |_| {}).unwrap();
    assert!(dec.finish(&mut |_| {}).is_err());

    // Random garbage never panics.
    let mut rng = Rng::new(0x0a11_5e00_1234_9999);
    let alphabet = b"data:{}\"[],: \n\r0123456789abcdefghijklmnopqrstuvwxyz.-_";
    for _ in 0..500 {
        let len = rng.below(200);
        let mut s = String::new();
        for _ in 0..len {
            s.push(alphabet[rng.below(alphabet.len())] as char);
        }
        let mut dec = OpenAiStreamDecoder::new();
        let mut deltas = String::new();
        let _ = dec.feed(&s, &mut |d| deltas.push_str(d));
        let _ = dec.finish(&mut |_| {});
        let _ = decode_stream_in_pieces(&[&s[..s.len() / 2], &s[s.len() / 2..]]);
    }
}
