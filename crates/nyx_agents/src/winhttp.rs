//! Zero-dependency HTTP/HTTPS transport for Windows built on the operating
//! system's WinHTTP stack (`winhttp.dll`), loaded dynamically at runtime.
//!
//! Why WinHTTP: the Rust standard library has no TLS client and the offline
//! crate registry for this project contains no TLS crates, so a native HTTP
//! client built on `std::net` cannot speak HTTPS.  WinHTTP is shipped with
//! every supported Windows version, performs certificate chain, hostname,
//! expiry and revocation validation with the system trust store, supports
//! connection reuse and HTTP/1.1 chunked responses, and requires no extra
//! dependency or import library (the DLL is resolved with
//! `LoadLibraryW`/`GetProcAddress` from `kernel32`).
//!
//! Properties relied on by [`crate::provider::OpenAiCompatibleProvider`]:
//! * `https://` requests are sent with `WINHTTP_FLAG_SECURE`; afterwards the
//!   negotiated security flags are checked: the connection must be marked
//!   secure and none of the "ignore certificate" flags may be set.
//! * TLS 1.2 (and TLS 1.3 when the OS supports it) is requested; the
//!   permissive legacy defaults are never enabled.
//! * Every exchange runs on a worker thread while the calling thread enforces
//!   the total timeout and cancellation token.  On expiry the caller closes
//!   the request handle through `WinHttpCloseHandle`, which aborts the
//!   blocking WinHTTP call (`ERROR_WINHTTP_OPERATION_CANCELLED`) without
//!   touching the process-global WinHTTP configuration.  Streaming chunks
//!   are delivered to the callback on the calling thread, in order.
//! * Responses are size-capped (`max_response_bytes`) and decoded
//!   incrementally as UTF-8 so multi-byte characters split across reads are
//!   handled correctly.
//! * Session and connect handles are cached inside the transport, which lets
//!   WinHTTP reuse persistent connections across requests to the same host.
//! * Credentials are never stored or logged here; headers are passed through
//!   unchanged for each request and rejected if they contain CR/LF/NUL.
//!
//! This module is compiled only on Windows; on other platforms the crate
//! falls back to [`crate::provider::TcpHttpTransport`] (plain HTTP only).

#![cfg(windows)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::provider::{HttpResponse, HttpTransport};
use crate::tools::CancellationToken;
use crate::{AgentError, Result};

// ---------------------------------------------------------------------------
// WinHTTP constants (winhttp.h)
// ---------------------------------------------------------------------------

type Handle = *mut c_void;
type Bool = i32;
type Dword = u32;
type Word = u16;

const WINHTTP_ACCESS_TYPE_DEFAULT_PROXY: Dword = 0;
const WINHTTP_ACCESS_TYPE_NO_PROXY: Dword = 1;
const WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY: Dword = 4;
const WINHTTP_FLAG_SECURE: Dword = 0x0080_0000;

const WINHTTP_OPTION_SECURITY_FLAGS: Dword = 31;
const WINHTTP_OPTION_DISABLE_FEATURE: Dword = 63;
const WINHTTP_OPTION_SECURE_PROTOCOLS: Dword = 84;
const WINHTTP_DISABLE_COOKIES: Dword = 0x0000_0001;

const WINHTTP_QUERY_STATUS_CODE: Dword = 19;
const WINHTTP_QUERY_RAW_HEADERS_CRLF: Dword = 22;
const WINHTTP_QUERY_FLAG_NUMBER: Dword = 0x2000_0000;

const SECURITY_FLAG_SECURE: Dword = 0x0000_0001;
const SECURITY_FLAG_IGNORE_UNKNOWN_CA: Dword = 0x0000_0100;
const SECURITY_FLAG_IGNORE_CERT_WRONG_USAGE: Dword = 0x0000_0200;
const SECURITY_FLAG_IGNORE_CERT_CN_INVALID: Dword = 0x0000_1000;
const SECURITY_FLAG_IGNORE_CERT_DATE_INVALID: Dword = 0x0000_2000;
const SECURITY_IGNORE_MASK: Dword = SECURITY_FLAG_IGNORE_UNKNOWN_CA
    | SECURITY_FLAG_IGNORE_CERT_WRONG_USAGE
    | SECURITY_FLAG_IGNORE_CERT_CN_INVALID
    | SECURITY_FLAG_IGNORE_CERT_DATE_INVALID;

// TLS 1.2 (0x800) and TLS 1.3 (0x2000).  Older Windows versions reject the
// combined mask, in which case TLS 1.2 is requested explicitly.
const SECURE_PROTOCOLS_TLS12: Dword = 0x0000_0800;
const SECURE_PROTOCOLS_TLS13: Dword = 0x0000_2000;

const ERROR_INSUFFICIENT_BUFFER: Dword = 122;
const ERROR_WINHTTP_TIMEOUT: Dword = 12002;
const ERROR_WINHTTP_NAME_NOT_RESOLVED: Dword = 12007;
const ERROR_WINHTTP_OPERATION_CANCELLED: Dword = 12017;
const ERROR_WINHTTP_CANNOT_CONNECT: Dword = 12029;
const ERROR_WINHTTP_CONNECTION_ERROR: Dword = 12030;
const ERROR_WINHTTP_SECURE_CERT_DATE_INVALID: Dword = 12037;
const ERROR_WINHTTP_SECURE_CERT_CN_INVALID: Dword = 12038;
const ERROR_WINHTTP_CLIENT_AUTH_CERT_NEEDED: Dword = 12044;
const ERROR_WINHTTP_SECURE_INVALID_CA: Dword = 12045;
const ERROR_WINHTTP_SECURE_CERT_REV_FAILED: Dword = 12057;
const ERROR_WINHTTP_SECURE_CHANNEL_ERROR: Dword = 12157;
const ERROR_WINHTTP_SECURE_INVALID_CERT: Dword = 12169;
const ERROR_WINHTTP_SECURE_CERT_REVOKED: Dword = 12170;
const ERROR_WINHTTP_SECURE_FAILURE: Dword = 12175;
const ERROR_WINHTTP_SECURE_CERT_WRONG_USAGE: Dword = 12179;
const ERROR_WINHTTP_CLIENT_CERT_NO_PRIVATE_KEY: Dword = 12185;
const ERROR_WINHTTP_CLIENT_CERT_NO_ACCESS_PRIVATE_KEY: Dword = 12186;
const ERROR_WINHTTP_CLIENT_AUTH_CERT_NEEDED_PROXY: Dword = 12187;
const ERROR_WINHTTP_SECURE_FAILURE_PROXY: Dword = 12188;

// ---------------------------------------------------------------------------
// kernel32 imports (always linked with the Rust standard library on Windows)
// ---------------------------------------------------------------------------

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryW(lp_lib_file_name: *const u16) -> Handle;
    fn GetProcAddress(h_module: Handle, lp_proc_name: *const u8) -> *const c_void;
    fn GetLastError() -> Dword;
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

type FnOpen = unsafe extern "system" fn(*const u16, Dword, *const u16, *const u16, Dword) -> Handle;
type FnConnect = unsafe extern "system" fn(Handle, *const u16, Word, Dword) -> Handle;
type FnOpenRequest = unsafe extern "system" fn(
    Handle,
    *const u16,
    *const u16,
    *const u16,
    *const u16,
    *const *const u16,
    Dword,
) -> Handle;
type FnSetTimeouts = unsafe extern "system" fn(Handle, i32, i32, i32, i32) -> Bool;
type FnSetOption = unsafe extern "system" fn(Handle, Dword, *mut c_void, Dword) -> Bool;
type FnQueryOption = unsafe extern "system" fn(Handle, Dword, *mut c_void, *mut Dword) -> Bool;
type FnSendRequest = unsafe extern "system" fn(
    Handle,
    *const u16,
    Dword,
    *mut c_void,
    Dword,
    Dword,
    usize,
) -> Bool;
type FnReceiveResponse = unsafe extern "system" fn(Handle, *mut c_void) -> Bool;
type FnQueryHeaders =
    unsafe extern "system" fn(Handle, Dword, *const u16, *mut c_void, *mut Dword, *mut Dword) -> Bool;
type FnQueryDataAvailable = unsafe extern "system" fn(Handle, *mut Dword) -> Bool;
type FnReadData = unsafe extern "system" fn(Handle, *mut c_void, Dword, *mut Dword) -> Bool;
type FnCloseHandle = unsafe extern "system" fn(Handle) -> Bool;

struct WinApi {
    open: FnOpen,
    connect: FnConnect,
    open_request: FnOpenRequest,
    set_timeouts: FnSetTimeouts,
    set_option: FnSetOption,
    query_option: FnQueryOption,
    send_request: FnSendRequest,
    receive_response: FnReceiveResponse,
    query_headers: FnQueryHeaders,
    query_data_available: FnQueryDataAvailable,
    read_data: FnReadData,
    close_handle: FnCloseHandle,
}

fn load_api() -> std::result::Result<WinApi, String> {
    let dll = wide("winhttp.dll");
    let module = unsafe { LoadLibraryW(dll.as_ptr()) };
    if module.is_null() {
        return Err(format!(
            "winhttp.dll could not be loaded (Windows error {})",
            unsafe { GetLastError() }
        ));
    }
    unsafe fn sym<T: Copy>(module: Handle, name: &str) -> std::result::Result<T, String> {
        let cname = format!("{}\0", name);
        let ptr = unsafe { GetProcAddress(module, cname.as_ptr()) };
        if ptr.is_null() {
            return Err(format!("winhttp.dll does not export '{}'", name));
        }
        Ok(unsafe { std::mem::transmute_copy::<*const c_void, T>(&ptr) })
    }
    unsafe {
        Ok(WinApi {
            open: sym(module, "WinHttpOpen")?,
            connect: sym(module, "WinHttpConnect")?,
            open_request: sym(module, "WinHttpOpenRequest")?,
            set_timeouts: sym(module, "WinHttpSetTimeouts")?,
            set_option: sym(module, "WinHttpSetOption")?,
            query_option: sym(module, "WinHttpQueryOption")?,
            send_request: sym(module, "WinHttpSendRequest")?,
            receive_response: sym(module, "WinHttpReceiveResponse")?,
            query_headers: sym(module, "WinHttpQueryHeaders")?,
            query_data_available: sym(module, "WinHttpQueryDataAvailable")?,
            read_data: sym(module, "WinHttpReadData")?,
            close_handle: sym(module, "WinHttpCloseHandle")?,
        })
    }
}

fn api() -> Result<&'static WinApi> {
    static API: OnceLock<std::result::Result<WinApi, String>> = OnceLock::new();
    match API.get_or_init(load_api) {
        Ok(a) => Ok(a),
        Err(msg) => Err(AgentError::Transport(msg.clone())),
    }
}

fn last_error() -> Dword {
    unsafe { GetLastError() }
}

fn close_handle_raw(handle: Handle) {
    if handle.is_null() {
        return;
    }
    if let Ok(win) = api() {
        unsafe {
            (win.close_handle)(handle);
        }
    }
}

fn os_error_text(code: Dword) -> String {
    let e = std::io::Error::from_raw_os_error(code as i32);
    let text = e.to_string();
    if text.is_empty() || text == format!("OS error {}", code) {
        format!("Windows error {}", code)
    } else {
        format!("Windows error {}: {}", code, text)
    }
}

// ---------------------------------------------------------------------------
// URL parsing (HTTP/HTTPS only)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HttpUrl {
    pub https: bool,
    /// Host name without brackets (IPv6 literals keep no brackets).
    pub host: String,
    pub port: u16,
    /// Origin-form request target: path plus optional query, always starts `/`.
    pub object: String,
    pub host_header: String,
    /// Loopback targets bypass any system proxy.
    pub loopback: bool,
}

fn parse_http_url_any(url: &str) -> Result<HttpUrl> {
    if url.is_empty() {
        return Err(AgentError::Transport("URL must not be empty".to_string()));
    }
    if url
        .chars()
        .any(|c| c.is_control() || c == ' ' || c == '\t')
    {
        return Err(AgentError::Transport(
            "URL contains whitespace or control characters".to_string(),
        ));
    }
    let lower_prefix: String = url.chars().take(8).collect::<String>().to_ascii_lowercase();
    let (https, rest) = if lower_prefix.starts_with("https://") {
        (true, &url[8..])
    } else if lower_prefix.starts_with("http://") {
        (false, &url[7..])
    } else {
        return Err(AgentError::Transport(format!(
            "unsupported URL '{}': expected http:// or https://",
            url
        )));
    };
    // Strip a fragment; fragments are never sent over HTTP.
    let rest = match rest.find('#') {
        Some(i) => &rest[..i],
        None => rest,
    };
    let authority_end = rest
        .find(|c| c == '/' || c == '?')
        .unwrap_or(rest.len());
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
    if host.is_empty()
        || host.contains('/')
        || host.contains('\\')
        || host.contains('@')
        || host.contains('?')
        || host.contains('#')
    {
        return Err(AgentError::Transport(format!(
            "invalid host in URL '{}'",
            url
        )));
    }
    let default_port = if https { 443u16 } else { 80u16 };
    let port = match port_text {
        None | Some("") => default_port,
        Some(p) => p.parse::<u16>().ok().filter(|p| *p > 0).ok_or_else(|| {
            AgentError::Transport(format!("invalid port '{}' in URL '{}'", p, url))
        })?,
    };
    let object = if tail.is_empty() {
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
    let host_header = if port == default_port {
        host_display
    } else {
        format!("{}:{}", host_display, port)
    };
    let loopback = host.eq_ignore_ascii_case("localhost")
        || host == "127.0.0.1"
        || host == "::1"
        || host.starts_with("127.");
    Ok(HttpUrl {
        https,
        host,
        port,
        object,
        host_header,
        loopback,
    })
}

// ---------------------------------------------------------------------------
// Transport
// ---------------------------------------------------------------------------

struct OwnedHandle(Handle);
// Handles are closed explicitly through WinHTTP (never while a request that
// uses them is in flight: requests hold an `Arc` to the connect handle, and
// request handles have their own abort-aware owner).
unsafe impl Send for OwnedHandle {}
unsafe impl Sync for OwnedHandle {}

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        close_handle_raw(self.0);
    }
}

struct Sessions {
    direct: Option<Arc<OwnedHandle>>,
    proxied: Option<Arc<OwnedHandle>>,
}

type ConnectKey = (String, u16, bool);

struct Inner {
    sessions: Mutex<Sessions>,
    connects: Mutex<HashMap<ConnectKey, Arc<OwnedHandle>>>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        // Close connect handles before the sessions that own their pools.
        self.connects.lock().ok().map(|mut c| c.clear());
        self.sessions.lock().ok().map(|mut s| {
            s.direct = None;
            s.proxied = None;
        });
    }
}

impl Inner {
    fn new() -> Inner {
        Inner {
            sessions: Mutex::new(Sessions {
                direct: None,
                proxied: None,
            }),
            connects: Mutex::new(HashMap::new()),
        }
    }

    fn session(&self, direct: bool) -> Result<Arc<OwnedHandle>> {
        let win = api()?;
        let mut guard = self
            .sessions
            .lock()
            .map_err(|_| AgentError::Transport("WinHTTP session lock poisoned".to_string()))?;
        let slot = if direct {
            &mut guard.direct
        } else {
            &mut guard.proxied
        };
        if let Some(h) = slot {
            return Ok(Arc::clone(h));
        }
        let agent = wide("NYXO-AI/2.0");
        let access = if direct {
            WINHTTP_ACCESS_TYPE_NO_PROXY
        } else {
            WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY
        };
        let mut raw = unsafe {
            (win.open)(
                agent.as_ptr(),
                access,
                std::ptr::null(),
                std::ptr::null(),
                0,
            )
        };
        if raw.is_null() && access == WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY {
            // Windows 7 / 8.0 do not know AUTOMATIC_PROXY; fall back to the
            // registry-configured default proxy.
            raw = unsafe {
                (win.open)(
                    agent.as_ptr(),
                    WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                )
            };
        }
        if raw.is_null() {
            let code = last_error();
            return Err(AgentError::Transport(format!(
                "WinHttpOpen failed: {}",
                os_error_text(code)
            )));
        }
        let handle = OwnedHandle(raw);
        // Prefer TLS 1.2 + TLS 1.3 where available, then TLS 1.2.  Never
        // enable SSL 2.0/3.0, TLS 1.0 or TLS 1.1.
        let mut mask = SECURE_PROTOCOLS_TLS12 | SECURE_PROTOCOLS_TLS13;
        let ok = unsafe {
            (win.set_option)(
                handle.0,
                WINHTTP_OPTION_SECURE_PROTOCOLS,
                &mut mask as *mut Dword as *mut c_void,
                4,
            )
        };
        if ok == 0 {
            let mut tls12 = SECURE_PROTOCOLS_TLS12;
            unsafe {
                (win.set_option)(
                    handle.0,
                    WINHTTP_OPTION_SECURE_PROTOCOLS,
                    &mut tls12 as *mut Dword as *mut c_void,
                    4,
                );
            }
        }
        // API clients do not need a cookie jar; disabling it avoids state
        // leaking between requests sharing the session.
        let mut cookies = WINHTTP_DISABLE_COOKIES;
        unsafe {
            (win.set_option)(
                handle.0,
                WINHTTP_OPTION_DISABLE_FEATURE,
                &mut cookies as *mut Dword as *mut c_void,
                4,
            );
        }
        let arc = Arc::new(handle);
        *slot = Some(Arc::clone(&arc));
        Ok(arc)
    }

    /// Returns a connect handle and whether it is cached (cached handles stay
    /// open until the transport is dropped).
    fn connect(&self, url: &HttpUrl) -> Result<(Arc<OwnedHandle>, bool)> {
        let key = (url.host.clone(), url.port, url.https);
        if let Ok(map) = self.connects.lock() {
            if let Some(h) = map.get(&key) {
                return Ok((Arc::clone(h), true));
            }
        }
        let win = api()?;
        let session = self.session(url.loopback)?;
        let host = wide(&url.host);
        let raw = unsafe { (win.connect)(session.0, host.as_ptr(), url.port as Word, 0) };
        if raw.is_null() {
            let code = last_error();
            return Err(AgentError::Transport(format!(
                "cannot connect to {}: {}",
                url.host,
                os_error_text(code)
            )));
        }
        let handle = Arc::new(OwnedHandle(raw));
        let mut cached = false;
        if let Ok(mut map) = self.connects.lock() {
            if map.len() < 256 {
                map.insert(key, Arc::clone(&handle));
                cached = true;
            }
        }
        Ok((handle, cached))
    }
}

/// Ownership and abort state shared between the calling thread and the
/// WinHTTP worker thread for one request handle.
struct RequestCtl {
    state: Mutex<CtlState>,
}

struct CtlState {
    handle: Option<Handle>,
    abort_requested: bool,
}

// The raw handle is only read/written while holding the `Mutex` in
// `RequestCtl`, and WinHTTP handles are valid across threads.
unsafe impl Send for CtlState {}

impl RequestCtl {
    fn new() -> RequestCtl {
        RequestCtl {
            state: Mutex::new(CtlState {
                handle: None,
                abort_requested: false,
            }),
        }
    }

    /// Publish the request handle.  Returns `false` (and leaves the caller to
    /// close it) when the request was already aborted before it was opened.
    fn install(&self, handle: Handle) -> bool {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if st.abort_requested {
            return false;
        }
        st.handle = Some(handle);
        true
    }

    fn is_aborted(&self) -> bool {
        self.state
            .lock()
            .map(|st| st.abort_requested)
            .unwrap_or(true)
    }

    /// Abort from the calling thread: remembers the abort so no further
    /// WinHTTP calls can start, and closes the request handle (which cancels
    /// a blocking WinHTTP call in the worker).
    fn abort(&self) {
        let handle = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            st.abort_requested = true;
            st.handle.take()
        };
        if let Some(h) = handle {
            close_handle_raw(h);
        }
    }

    /// Close from the worker thread when the exchange is over.  A no-op if
    /// the calling thread already aborted and closed the handle.
    fn finish(&self) {
        let handle = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            st.handle.take()
        };
        if let Some(h) = handle {
            close_handle_raw(h);
        }
    }
}

/// Guard that guarantees the request handle is closed when a worker exits,
/// even on panic.
struct FinishOnDrop(Arc<RequestCtl>);

impl Drop for FinishOnDrop {
    fn drop(&mut self) {
        self.0.finish();
    }
}

/// HTTP/HTTPS transport for Windows built on dynamically loaded WinHTTP.
pub struct WinHttpTransport {
    /// Upper bound hint for TCP/TLS connection establishment (the hard total
    /// timeout passed to `post_json`/`post_json_stream` takes precedence).
    pub connect_timeout: Duration,
    /// Upper bound for a single response body.
    pub max_response_bytes: usize,
    /// Polling slice used while waiting for the worker, so cancellation and
    /// deadlines are observed while chunks are pending.
    pub stream_poll_interval: Duration,
    inner: Arc<Inner>,
}

impl Default for WinHttpTransport {
    fn default() -> Self {
        WinHttpTransport {
            connect_timeout: Duration::from_secs(10),
            max_response_bytes: 16 * 1024 * 1024,
            stream_poll_interval: Duration::from_millis(50),
            inner: Arc::new(Inner::new()),
        }
    }
}

impl WinHttpTransport {
    pub fn new() -> WinHttpTransport {
        WinHttpTransport::default()
    }

    pub fn with_connect_timeout(mut self, timeout: Duration) -> WinHttpTransport {
        self.connect_timeout = timeout;
        self
    }

    pub fn with_max_response_bytes(mut self, bytes: usize) -> WinHttpTransport {
        self.max_response_bytes = bytes;
        self
    }

    pub fn with_stream_poll_interval(mut self, interval: Duration) -> WinHttpTransport {
        self.stream_poll_interval = interval.max(Duration::from_millis(5));
        self
    }

    /// Number of cached connect handles (diagnostic used by connection-reuse
    /// and lifecycle tests).
    pub fn cached_connect_count(&self) -> usize {
        self.inner
            .connects
            .lock()
            .map(|m| m.len())
            .unwrap_or(0)
    }

    fn post_inner(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &str,
        timeout: Option<Duration>,
        cancel: Option<&CancellationToken>,
        mut on_chunk: Option<&mut dyn FnMut(&str) -> Result<()>>,
    ) -> Result<HttpResponse> {
        let parsed = parse_http_url_any(url)?;
        // Validate headers before touching the network (header injection).
        let mut header_block = String::new();
        for (name, value) in headers {
            if name.is_empty()
                || name.bytes().any(|b| {
                    b <= 0x20 || b >= 0x7f || b == b':' || b == b'\r' || b == b'\n'
                })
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
            let lower = name.to_ascii_lowercase();
            if matches!(
                lower.as_str(),
                "host" | "content-length" | "transfer-encoding" | "connection"
            ) {
                continue;
            }
            header_block.push_str(name);
            header_block.push_str(": ");
            header_block.push_str(value);
            header_block.push_str("\r\n");
        }
        let now = Instant::now();
        let deadline: Option<Instant> = timeout.map(|t| {
            now + if t.is_zero() {
                Duration::from_millis(1)
            } else {
                t
            }
        });
        if let Some(c) = cancel {
            if c.is_cancelled() {
                return Err(AgentError::Cancelled(
                    "HTTP request cancelled before start".to_string(),
                ));
            }
        }
        if let Some(d) = deadline {
            if Instant::now() >= d {
                return Err(AgentError::Timeout(
                    "HTTP request timed out before start".to_string(),
                ));
            }
        }
        let (connect_handle, _cached) = self.inner.connect(&parsed)?;
        let streaming = on_chunk.is_some();
        let params = WorkerParams {
            url: parsed,
            header_block,
            body: body.as_bytes().to_vec(),
            connect: connect_handle,
            connect_timeout: self.connect_timeout,
            max_response_bytes: self.max_response_bytes,
            streaming,
            deadline,
        };
        let ctl = Arc::new(RequestCtl::new());
        let (tx, rx) = mpsc::sync_channel::<WorkerMsg>(4);
        let worker_ctl = Arc::clone(&ctl);
        let worker_tx = tx.clone();
        let spawn = thread::Builder::new()
            .name("nyxo-winhttp".to_string())
            .spawn(move || {
                let _finish = FinishOnDrop(Arc::clone(&worker_ctl));
                let result = run_exchange(&params, &worker_ctl, &worker_tx);
                // Close the request handle before announcing completion so a
                // caller that returns immediately has no live handle left.
                worker_ctl.finish();
                let _ = worker_tx.send(WorkerMsg::Done(result));
            });
        if let Err(e) = spawn {
            return Err(AgentError::Transport(format!(
                "cannot start WinHTTP worker thread: {}",
                e
            )));
        }
        drop(tx);

        let poll = self.stream_poll_interval.max(Duration::from_millis(5));
        loop {
            if let Some(c) = cancel {
                if c.is_cancelled() {
                    ctl.abort();
                    return Err(AgentError::Cancelled("HTTP request cancelled".to_string()));
                }
            }
            let wait = match deadline {
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        ctl.abort();
                        return Err(AgentError::Timeout("HTTP request timed out".to_string()));
                    }
                    poll.min(d - now)
                }
                None => poll,
            };
            let wait = wait.max(Duration::from_millis(1));
            match rx.recv_timeout(wait) {
                Ok(WorkerMsg::Chunk(chunk)) => {
                    if let Some(cb) = on_chunk.as_mut() {
                        if let Err(e) = cb(&chunk) {
                            ctl.abort();
                            return Err(e);
                        }
                    }
                }
                Ok(WorkerMsg::Done(result)) => return result,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => {
                    if let Some(c) = cancel {
                        if c.is_cancelled() {
                            return Err(AgentError::Cancelled(
                                "HTTP request cancelled".to_string(),
                            ));
                        }
                    }
                    if let Some(d) = deadline {
                        if Instant::now() >= d {
                            return Err(AgentError::Timeout(
                                "HTTP request timed out".to_string(),
                            ));
                        }
                    }
                    return Err(AgentError::Transport(
                        "WinHTTP worker stopped unexpectedly".to_string(),
                    ));
                }
            }
        }
    }
}

impl HttpTransport for WinHttpTransport {
    fn post_json(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &str,
        timeout: Option<Duration>,
    ) -> Result<HttpResponse> {
        self.post_inner(url, headers, body, timeout, None, None)
    }

    fn post_json_stream(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &str,
        timeout: Option<Duration>,
        cancel: Option<&CancellationToken>,
        on_chunk: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<HttpResponse> {
        self.post_inner(url, headers, body, timeout, cancel, Some(on_chunk))
    }
}

// ---------------------------------------------------------------------------
// Worker-thread exchange
// ---------------------------------------------------------------------------

enum WorkerMsg {
    Chunk(String),
    Done(Result<HttpResponse>),
}

struct WorkerParams {
    url: HttpUrl,
    header_block: String,
    body: Vec<u8>,
    connect: Arc<OwnedHandle>,
    connect_timeout: Duration,
    max_response_bytes: usize,
    streaming: bool,
    deadline: Option<Instant>,
}

fn timeout_ms(deadline: Option<Instant>, cap: Duration) -> i32 {
    let cap = cap.as_millis().clamp(1, i32::MAX as u128) as u64;
    let ms = match deadline {
        Some(d) => {
            let now = Instant::now();
            if now >= d {
                1
            } else {
                (d - now).as_millis().clamp(1, cap as u128) as u64
            }
        }
        None => cap,
    };
    ms.clamp(1, i32::MAX as u64) as i32
}

fn run_exchange(
    params: &WorkerParams,
    ctl: &RequestCtl,
    tx: &SyncSender<WorkerMsg>,
) -> Result<HttpResponse> {
    let win = api()?;
    let parsed = &params.url;
    if ctl.is_aborted() {
        return Err(AgentError::Cancelled("HTTP request cancelled".to_string()));
    }
    let headers_wide = wide(&params.header_block);
    let verb = wide("POST");
    let object = wide(&parsed.object);
    let flags = if parsed.https { WINHTTP_FLAG_SECURE } else { 0 };
    let request = unsafe {
        (win.open_request)(
            params.connect.0,
            verb.as_ptr(),
            object.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            flags,
        )
    };
    if request.is_null() {
        let code = last_error();
        return Err(AgentError::Transport(format!(
            "WinHttpOpenRequest failed: {}",
            os_error_text(code)
        )));
    }
    if !ctl.install(request) {
        close_handle_raw(request);
        return Err(AgentError::Cancelled("HTTP request cancelled".to_string()));
    }
    let cancel_check = || -> Result<()> {
        if ctl.is_aborted() {
            Err(AgentError::Cancelled("HTTP request cancelled".to_string()))
        } else {
            Ok(())
        }
    };

    // Best-effort native timeouts.  The authoritative deadline and
    // cancellation are enforced by the calling thread closing the request
    // handle, which works even on Windows builds where synchronous WinHTTP
    // ignores its per-handle receive timeout while waiting for headers.
    let resolve_ms = timeout_ms(params.deadline, Duration::from_secs(10));
    let connect_ms = timeout_ms(params.deadline, params.connect_timeout);
    let send_ms = timeout_ms(params.deadline, Duration::from_secs(30));
    let receive_ms = timeout_ms(params.deadline, Duration::from_secs(60));
    unsafe {
        (win.set_timeouts)(request, resolve_ms, connect_ms, send_ms, receive_ms);
    }

    cancel_check()?;
    let body_ptr = if params.body.is_empty() {
        std::ptr::null_mut()
    } else {
        params.body.as_ptr() as *mut c_void
    };
    let headers_arg = if params.header_block.is_empty() {
        std::ptr::null()
    } else {
        headers_wide.as_ptr()
    };
    let hdr_len = if params.header_block.is_empty() {
        0
    } else {
        u32::MAX
    };
    let sent = unsafe {
        (win.send_request)(
            request,
            headers_arg,
            hdr_len,
            body_ptr,
            params.body.len() as Dword,
            params.body.len() as Dword,
            0,
        )
    };
    if sent == 0 {
        let code = last_error();
        if ctl.is_aborted() {
            return Err(AgentError::Cancelled("HTTP request cancelled".to_string()));
        }
        return Err(map_io_error("WinHttpSendRequest", code, parsed));
    }
    cancel_check()?;

    let received = unsafe { (win.receive_response)(request, std::ptr::null_mut()) };
    if received == 0 {
        let code = last_error();
        if ctl.is_aborted() {
            return Err(AgentError::Cancelled("HTTP request cancelled".to_string()));
        }
        return Err(map_io_error("WinHttpReceiveResponse", code, parsed));
    }
    cancel_check()?;

    // Status code.
    let mut status: Dword = 0;
    let mut status_len: Dword = std::mem::size_of::<Dword>() as Dword;
    let ok_status = unsafe {
        (win.query_headers)(
            request,
            WINHTTP_QUERY_FLAG_NUMBER | WINHTTP_QUERY_STATUS_CODE,
            std::ptr::null(),
            &mut status as *mut Dword as *mut c_void,
            &mut status_len,
            std::ptr::null_mut(),
        )
    };
    if ok_status == 0 {
        let code = last_error();
        if ctl.is_aborted() {
            return Err(AgentError::Cancelled("HTTP request cancelled".to_string()));
        }
        return Err(AgentError::Transport(format!(
            "WinHttpQueryHeaders(status) failed: {}",
            os_error_text(code)
        )));
    }
    let status_u16 = status.min(u16::MAX as Dword) as u16;

    // Defence in depth: on HTTPS the connection must be flagged secure and
    // none of the certificate-ignoring flags may be present.
    if parsed.https {
        let mut sec_flags: Dword = 0;
        let mut sec_len: Dword = std::mem::size_of::<Dword>() as Dword;
        let ok_sec = unsafe {
            (win.query_option)(
                request,
                WINHTTP_OPTION_SECURITY_FLAGS,
                &mut sec_flags as *mut Dword as *mut c_void,
                &mut sec_len,
            )
        };
        if ok_sec == 0 {
            let code = last_error();
            if ctl.is_aborted() {
                return Err(AgentError::Cancelled("HTTP request cancelled".to_string()));
            }
            return Err(AgentError::Transport(format!(
                "cannot verify TLS security flags: {}",
                os_error_text(code)
            )));
        }
        if sec_flags & SECURITY_FLAG_SECURE == 0 {
            return Err(AgentError::Transport(
                "TLS connection was not marked secure by WinHTTP".to_string(),
            ));
        }
        if sec_flags & SECURITY_IGNORE_MASK != 0 {
            return Err(AgentError::Transport(format!(
                "insecure TLS configuration: certificate validation flags {:#x} would ignore validation errors",
                sec_flags & SECURITY_IGNORE_MASK
            )));
        }
    }

    let headers_out = query_raw_headers(request, win);

    // Read body (WinHTTP de-chunks chunked transfer encoding for us).
    let mut raw: Vec<u8> = Vec::new();
    let mut body_text = String::new();
    let mut pending: Vec<u8> = Vec::new();
    let mut read_buf = vec![0u8; 16 * 1024];
    loop {
        cancel_check()?;
        let mut available: Dword = 0;
        let ok_avail = unsafe { (win.query_data_available)(request, &mut available) };
        if ok_avail == 0 {
            let code = last_error();
            if ctl.is_aborted() {
                return Err(AgentError::Cancelled("HTTP request cancelled".to_string()));
            }
            return Err(map_io_error("WinHttpQueryDataAvailable", code, parsed));
        }
        if available == 0 {
            break;
        }
        let to_read = available.min(read_buf.len() as Dword);
        let mut got: Dword = 0;
        let ok_read = unsafe {
            (win.read_data)(
                request,
                read_buf.as_mut_ptr() as *mut c_void,
                to_read,
                &mut got,
            )
        };
        if ok_read == 0 {
            let code = last_error();
            if ctl.is_aborted() {
                return Err(AgentError::Cancelled("HTTP request cancelled".to_string()));
            }
            return Err(map_io_error("WinHttpReadData", code, parsed));
        }
        if got == 0 {
            break;
        }
        raw.extend_from_slice(&read_buf[..got as usize]);
        if raw.len() > params.max_response_bytes {
            return Err(AgentError::Transport(format!(
                "HTTP response exceeds {} bytes",
                params.max_response_bytes
            )));
        }
        emit_utf8(
            &read_buf[..got as usize],
            &mut pending,
            &mut body_text,
            params.streaming,
            tx,
        )?;
    }
    if !pending.is_empty() {
        return Err(AgentError::Transport(
            "HTTP response body is not valid UTF-8".to_string(),
        ));
    }
    Ok(HttpResponse {
        status: status_u16,
        headers: headers_out,
        body: body_text,
    })
}

/// Incrementally decode UTF-8 across arbitrary read boundaries, appending to
/// `body_text` and (when streaming) sending each completed text piece to the
/// calling thread.  A channel disconnect means the caller aborted, so the
/// worker stops promptly.
fn emit_utf8(
    bytes: &[u8],
    pending: &mut Vec<u8>,
    body_text: &mut String,
    streaming: bool,
    tx: &SyncSender<WorkerMsg>,
) -> Result<()> {
    let mut emit = |s: &str| -> Result<()> {
        body_text.push_str(s);
        if streaming && !s.is_empty() {
            tx.send(WorkerMsg::Chunk(s.to_string())).map_err(|_| {
                AgentError::Cancelled("HTTP stream consumer disconnected".to_string())
            })?;
        }
        Ok(())
    };
    if pending.is_empty() {
        match std::str::from_utf8(bytes) {
            Ok(s) => return emit(s),
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let s = std::str::from_utf8(&bytes[..valid]).map_err(|_| {
                        AgentError::Transport("internal UTF-8 decoding error".to_string())
                    })?;
                    emit(s)?;
                }
                if e.error_len().is_some() {
                    return Err(AgentError::Transport(
                        "HTTP response body is not valid UTF-8".to_string(),
                    ));
                }
                pending.extend_from_slice(&bytes[valid..]);
                return Ok(());
            }
        }
    }
    let mut combined = std::mem::take(pending);
    combined.extend_from_slice(bytes);
    match std::str::from_utf8(&combined) {
        Ok(s) => emit(s)?,
        Err(e) => {
            let valid = e.valid_up_to();
            if valid > 0 {
                let s = std::str::from_utf8(&combined[..valid]).map_err(|_| {
                    AgentError::Transport("internal UTF-8 decoding error".to_string())
                })?;
                emit(s)?;
            }
            if e.error_len().is_some() {
                return Err(AgentError::Transport(
                    "HTTP response body is not valid UTF-8".to_string(),
                ));
            }
            pending.extend_from_slice(&combined[valid..]);
        }
    }
    Ok(())
}

fn query_raw_headers(request: Handle, win: &WinApi) -> Vec<(String, String)> {
    let mut bytes: Dword = 0;
    unsafe {
        (win.query_headers)(
            request,
            WINHTTP_QUERY_RAW_HEADERS_CRLF,
            std::ptr::null(),
            std::ptr::null_mut(),
            &mut bytes,
            std::ptr::null_mut(),
        );
    }
    if bytes == 0 {
        return Vec::new();
    }
    let mut buf: Vec<u16> = vec![0u16; (bytes as usize) / 2 + 2];
    let mut len: Dword = (buf.len() * 2) as Dword;
    let ok = unsafe {
        (win.query_headers)(
            request,
            WINHTTP_QUERY_RAW_HEADERS_CRLF,
            std::ptr::null(),
            buf.as_mut_ptr() as *mut c_void,
            &mut len,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        // ERROR_INSUFFICIENT_BUFFER can still occur if the header grew
        // between calls (unlikely); fall back to the supplied length.
        if last_error() != ERROR_INSUFFICIENT_BUFFER {
            return Vec::new();
        }
        buf = vec![0u16; (len as usize) / 2 + 2];
        len = (buf.len() * 2) as Dword;
        let retry = unsafe {
            (win.query_headers)(
                request,
                WINHTTP_QUERY_RAW_HEADERS_CRLF,
                std::ptr::null(),
                buf.as_mut_ptr() as *mut c_void,
                &mut len,
                std::ptr::null_mut(),
            )
        };
        if retry == 0 {
            return Vec::new();
        }
    }
    let used = ((len as usize) / 2).min(buf.len());
    let text = String::from_utf16_lossy(&buf[..used]);
    let text = text.trim_end_matches('\0');
    let mut out = Vec::new();
    for (i, line) in text.split("\r\n").enumerate() {
        if i == 0 || line.is_empty() {
            continue;
        }
        if let Some((k, v)) = line.split_once(':') {
            out.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    out
}

fn map_io_error(op: &str, code: Dword, url: &HttpUrl) -> AgentError {
    match code {
        ERROR_WINHTTP_TIMEOUT => {
            AgentError::Timeout(format!("{} timed out for '{}'", op, url.host))
        }
        ERROR_WINHTTP_OPERATION_CANCELLED => {
            AgentError::Cancelled(format!("{} cancelled", op))
        }
        ERROR_WINHTTP_SECURE_FAILURE
        | ERROR_WINHTTP_SECURE_CERT_DATE_INVALID
        | ERROR_WINHTTP_SECURE_CERT_CN_INVALID
        | ERROR_WINHTTP_SECURE_INVALID_CA
        | ERROR_WINHTTP_SECURE_CERT_REV_FAILED
        | ERROR_WINHTTP_SECURE_CHANNEL_ERROR
        | ERROR_WINHTTP_SECURE_INVALID_CERT
        | ERROR_WINHTTP_SECURE_CERT_REVOKED
        | ERROR_WINHTTP_SECURE_CERT_WRONG_USAGE
        | ERROR_WINHTTP_SECURE_FAILURE_PROXY => AgentError::Transport(format!(
            "{} failed: TLS certificate validation failed for '{}' ({})",
            op,
            url.host,
            os_error_text(code)
        )),
        ERROR_WINHTTP_CLIENT_AUTH_CERT_NEEDED
        | ERROR_WINHTTP_CLIENT_CERT_NO_PRIVATE_KEY
        | ERROR_WINHTTP_CLIENT_CERT_NO_ACCESS_PRIVATE_KEY
        | ERROR_WINHTTP_CLIENT_AUTH_CERT_NEEDED_PROXY => AgentError::Transport(format!(
            "{} failed: TLS client certificate error for '{}' ({})",
            op,
            url.host,
            os_error_text(code)
        )),
        ERROR_WINHTTP_NAME_NOT_RESOLVED => AgentError::Transport(format!(
            "{} failed: cannot resolve '{}' ({})",
            op,
            url.host,
            os_error_text(code)
        )),
        ERROR_WINHTTP_CANNOT_CONNECT | ERROR_WINHTTP_CONNECTION_ERROR => {
            AgentError::Transport(format!(
                "{} failed: cannot connect to '{}' ({})",
                op,
                url.host,
                os_error_text(code)
            ))
        }
        _ => AgentError::Transport(format!(
            "{} failed for '{}': {}",
            op,
            url.host,
            os_error_text(code)
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_http_and_https_urls() {
        let u = parse_http_url_any("https://api.openai.com/v1/chat/completions").unwrap();
        assert!(u.https);
        assert_eq!(u.host, "api.openai.com");
        assert_eq!(u.port, 443);
        assert_eq!(u.object, "/v1/chat/completions");
        assert_eq!(u.host_header, "api.openai.com");
        assert!(!u.loopback);

        let u = parse_http_url_any("http://127.0.0.1:8080/v1?x=1#frag").unwrap();
        assert!(!u.https);
        assert_eq!(u.port, 8080);
        assert_eq!(u.object, "/v1?x=1");
        assert_eq!(u.host_header, "127.0.0.1:8080");
        assert!(u.loopback);

        let u = parse_http_url_any("https://[::1]/x").unwrap();
        assert_eq!(u.host, "::1");
        assert_eq!(u.port, 443);
        assert_eq!(u.host_header, "[::1]");
        assert!(u.loopback);

        let u = parse_http_url_any("https://example.com?q=1").unwrap();
        assert_eq!(u.object, "/?q=1");

        let u = parse_http_url_any("HTTPS://Example.COM:8443/a").unwrap();
        assert!(u.https);
        assert_eq!(u.port, 8443);

        assert!(parse_http_url_any("ftp://example.com/x").is_err());
        assert!(parse_http_url_any("http://user:pw@example.com/x").is_err());
        assert!(parse_http_url_any("http://example.com:0/x").is_err());
        assert!(parse_http_url_any("http://example.com:99999/x").is_err());
        assert!(parse_http_url_any("http://exa mple.com/x").is_err());
        assert!(parse_http_url_any("").is_err());
    }

    #[test]
    fn timeout_ms_clamps_against_deadline_and_cap() {
        assert_eq!(timeout_ms(None, Duration::from_millis(500)), 500);
        let past = Instant::now() - Duration::from_millis(50);
        assert_eq!(timeout_ms(Some(past), Duration::from_secs(5)), 1);
        let future = Instant::now() + Duration::from_millis(200);
        let v = timeout_ms(Some(future), Duration::from_secs(5));
        assert!((1..=200).contains(&v), "{}", v);
        let v = timeout_ms(Some(future), Duration::from_millis(10));
        assert!((1..=10).contains(&v), "{}", v);
    }
}
