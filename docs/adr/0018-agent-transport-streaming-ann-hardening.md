# ADR-0018: Agent transport, streaming, tool execution and ANN hardening — built-in WinHTTP HTTPS, provider retry/rate limiting/SSE, typed tools with atomic budgets and bounded parallel batches, vector persistence and HNSW

- **Status:** Accepted (implementation record). Extends ADR-0012 (native AI
  stack) and ADR-0013 (benchmark policy); benchmark protocol 2.3. Does not
  claim a hosted-LLM API test, non-Windows HTTPS, ANN speed parity with
  FAISS/hnswlib, or asynchronous workflow execution.
- **Date:** 2026-12-28
- **Deciders:** NYXO native AI stack / agents and RAG program
- **Related:** [ADR-0011](0011-ai-hardware-backend.md),
  [ADR-0012](0012-native-ai-stack.md),
  [ADR-0013](0013-ai-graph-optimization-and-benchmarks.md),
  [ADR-0016](0016-inference-quantization-interop.md),
  [ADR-0017](0017-training-engine-hardening.md).

## Context

Before this change the `nyx_agents` crate was a useful in-process agent/RAG
toolkit, but five capabilities were not acceptable for a production-oriented
claim:

1. **No built-in HTTPS.** `TcpHttpTransport` spoke plain `http://` only and
   rejected `https://` with an explicit error because the Rust standard
   library has no TLS client and the offline registry contains no TLS crate.
   A built-in OpenAI-compatible provider that cannot call an `https://`
   endpoint without an injected third-party transport is incomplete.
2. **Fragile provider behaviour on real networks.** `OpenAiCompatibleProvider`
   made one best-effort HTTP attempt per call, had no retry policy, no
   `Retry-After` handling, no client-side rate limiting and no streaming
   path. `Provider::stream` simply called `complete` and emitted the whole
   answer as one delta. There was no SSE parser or streamed tool-call/usage
   decoding.
3. **Untyped tool arguments, weak audit correlation and racy budgets.** Tools
   manually walked `Json` values; the audit log and tool events had no run
   correlation id; per-run `max_calls` checks and increments were not one
   atomic step across concurrent calls; there was no tool event for
   registered budget denials; the agent executed every tool call from one
   assistant message strictly one-by-one even when calls were independent.
4. **In-memory exact-only vector search.** `VectorIndex` could not be saved or
   loaded, and search was always O(n·d) brute force. There was no approximate
   nearest-neighbour (ANN) index, so RAG over larger corpora had no scalable
   option.
5. **No measured evidence for these features.** The protocol had no rows for
   SSE decoding, ANN recall/search/update/persistence or bounded parallel tool
   batches, and the six existing self-checks did not cover them.

The mission requires: built-in HTTPS with real certificate validation when a
zero-dependency solution exists; robust provider retries, rate limiting and
streaming; safe tool execution with typed arguments, atomic budgets, audit,
and bounded concurrency; persistent vector search plus an ANN index with
recall checks; and honest protocol rows that reveal losses and NYXO-only
status instead of inventing external baselines.

## Decision

### 1. Built-in HTTPS via dynamically loaded WinHTTP (Windows), zero new crates

New module `crates/nyx_agents/src/winhttp.rs` (`#![cfg(windows)]`),
exported as `nyx_agents::winhttp`; `provider::default_transport()` returns
`Arc<WinHttpTransport>` on Windows and `Arc<TcpHttpTransport>` elsewhere.
No crate dependency is added: `winhttp.dll` is loaded with
`LoadLibraryW`/`GetProcAddress` (only `kernel32` is linked, which `std`
already links).

- **TLS validation is delegated to Windows and not bypassable by this code.**
  `https://` requests use `WinHttpOpenRequest` with `WINHTTP_FLAG_SECURE`;
  the secure protocols option requests TLS 1.2 (and TLS 1.3 when the OS
  accepts the combined mask; older systems fall back to TLS 1.2) and never
  enables permissive legacy defaults. After the request is opened the code
  queries `WINHTTP_OPTION_SECURITY_FLAGS` and rejects a response unless the
  connection is marked secure and none of
  `IGNORE_UNKNOWN_CA`/`IGNORE_CERT_WRONG_USAGE`/`IGNORE_CERT_CN_INVALID`/
  `IGNORE_CERT_DATE_INVALID` are set. The module never calls
  `WinHttpSetOption` to ignore certificate errors.
- **URL handling** (`parse_http_url_any`): rejects empty URLs, whitespace,
  control characters, embedded userinfo (`@` in the authority), non
  `http`/`https` schemes, missing hosts, invalid ports and malformed IPv6
  literals; supports hostnames, IPv4, bracketed IPv6 literals, default ports
  (80/443) and path+query (default `/`). Loopback hosts bypass any proxy
  (`WINHTTP_ACCESS_TYPE_NO_PROXY`); other hosts use
  `WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY` when supported and fall back to
  `WINHTTP_ACCESS_TYPE_DEFAULT_PROXY`.
- **Headers:** request header names must be visible ASCII without separators;
  values must not contain CR, LF or NUL; `Host`, `Content-Length`,
  `Transfer-Encoding` and `Connection` supplied by callers are ignored
  (WinHTTP computes them). Cookies are disabled
  (`WINHTTP_DISABLE_COOKIES`). Response headers are parsed from the raw CRLF
  header block, lower-cased and exposed through `HttpResponse::headers` and
  `header(name)`.
- **Connection reuse:** the transport owns a cached `WinHttpOpen` session
  and caches connect handles per `(host, port, https)` origin, so sequential
  requests to the same endpoint reuse the persistent connection
  (`cached_connect_count()` is a diagnostic). Cached handles are closed on
  drop.
- **Body handling:** the body is decoded incrementally as UTF-8 (multi-byte
  characters split across reads are buffered), total response bytes are
  capped (`with_max_response_bytes`, default 16 MiB) and exceeding the cap is
  a typed transport error. Chunked and non-chunked responses are both read
  through WinHTTP; a `post_json_stream` call delivers body chunks to the
  callback in order on the calling thread.

### 2. Deadline and cancellation architecture: worker thread + closable request handle

Windows experience during implementation: synchronous `WinHttpSendRequest`
blocks until response headers arrive, `WinHttpSetTimeouts` is ignored for
that wait on this stack, and connect timeouts configured on the connect
handle are not a reliable substitute. A transport that cannot honour
`CallContext` deadlines/cancellation is not acceptable.

- Each exchange runs on a short-lived `nyxo-winhttp` worker thread. The
  calling thread receives `Chunk`/`Done` messages over a bounded
  `sync_channel(4)`, waiting with `recv_timeout(stream_poll_interval)`
  (default 50 ms, minimum 5 ms) and checks the total deadline and the
  `CancellationToken` on every wake-up. Chunks are forwarded to the caller's
  callback on the calling thread, preserving order and back-pressure.
- `RequestCtl { state: Mutex<CtlState { handle, abort_requested }> }` is
  shared with the worker. The worker publishes the request handle immediately
  after `WinHttpOpenRequest`; `abort()` sets `abort_requested` and calls
  `WinHttpCloseHandle` on the handle. Closing the handle from another thread
  unblocks the blocked WinHTTP call (observed as error 12017,
  `ERROR_WINHTTP_OPERATION_CANCELLED`). `FinishOnDrop` plus an explicit
  `finish()` close the handle exactly once on every exit path, including
  panics.
- `WinHttpSetTimeouts` is still set best-effort from the remaining deadline
  (resolve/connect/send/receive) for cooperation, but the caller's worker
  wait is authoritative for total time and cancellation.
- **Error mapping** (`map_io_error`): certificate failures (12037, 12038,
  12044, 12045, 12057, 12157, 12169, 12170, 12175, 12179, 12185-12188)
  become `AgentError::Transport("WinHttpSendRequest failed: TLS certificate
  validation failed for '<host>' (Windows error N: ...)")`; 12007 is a
  resolve failure, 12029/12030 connect failures, 12002 maps to
  `AgentError::Timeout`, 12017 to `AgentError::Cancelled`, and other codes
  to a generic transport error. Callers can therefore distinguish
  certificate rejection, timeout, cancellation and connectivity failures.

### 3. Provider hardening: retries, `Retry-After`, sliding-window rate limit, secrets

In `crates/nyx_agents/src/provider.rs`:

- `ProviderRetryPolicy { max_attempts: 1, base_backoff_ms: 250,
  max_backoff_ms: 8_000, max_retry_after_ms: 60_000 }` with
  `attempts(n)`, `with_backoff_ms(base, max)` (max clamped to >= base) and
  `with_max_retry_after_ms`. **Default is one attempt** so existing callers
  and the agent loop's own `AgentLimits::provider_retries` behaviour are
  unchanged; `with_retry_policy` opts into transport-level retries.
- `RateLimit { max_requests, window }` / `with_rate_limit(max_requests,
  window)` enforces at most `max_requests` provider *attempts* (retries
  included) in any sliding window. Waiting uses an interruptible sleep that
  checks the `CallContext` cancellation token and deadline every <= 10 ms, so
  a rate-limited call cannot ignore cancellation.
- `parse_retry_after` accepts delay-seconds or an IMF-fixdate
  (`Sun, 06 Nov 1994 08:49:37 GMT`; past dates mean zero delay).
- Retryable failures: HTTP 408, 429, 5xx, and transport/timeout/transient
  errors. Non-retryable: cancellation, other 4xx, malformed success bodies
  (`AgentError::Parse` etc.). A retry honours `Retry-After` (seconds or
  IMF-fixdate) and `Retry-After-ms`, capped by `max_retry_after_ms`;
  otherwise exponential backoff `base * 2^(attempt-1)` capped at
  `max_backoff_ms`. Retries stop immediately when the context is cancelled or
  expired, and `Cancelled` is never retried.
- Non-2xx responses become `AgentError::ProviderHttp { status, message }`
  where `message` is extracted from an OpenAI-style error body or a
  300-character excerpt; streamed error bodies are used when present.
- **Secrets:** only environment variable *names* are stored. `from_env()`
  reads `NYXO_OPENAI_BASE_URL` (default `https://api.openai.com/v1`),
  `NYXO_OPENAI_MODEL` (default `gpt-4o-mini`) and
  `NYXO_OPENAI_API_KEY_ENV` (default `NYXO_OPENAI_API_KEY`); the key value is
  read from the environment at call time, is never placed in request JSON,
  and is only added as the `Authorization: Bearer ...` header. The runtime
  bridge exposes `api_key_env`, never the key.

### 4. Provider streaming: SSE parser and OpenAI stream decoder

New module `crates/nyx_agents/src/sse.rs`:

- `SseParser` is incremental over `&str` chunks: it handles LF, CRLF and CR
  line endings (including CRLF split across chunks via `pending_cr`), comment
  lines, `event:`/`data:`/`id:` fields, multi-line `data` joined with `\n`,
  dispatch on a blank line, and `finish()` flushes a trailing block without a
  final blank line. `parse_sse_document(text)` is the whole-document helper.
- `OpenAiStreamDecoder` consumes SSE events and accumulates a
  `CompletionResponse`: ignores `[DONE]`, surfaces streamed error objects as
  provider errors, records `model` and `usage` (falling back to
  `total_tokens = prompt + completion` when absent), accepts
  `choices[].delta` and `choices[].message` content, merges tool-call
  fragments by `index` with name de-duplication and a `call_{idx}` fallback
  id, parses accumulated JSON arguments at `finish()`, tracks
  `saw_sse()`/`events()`/`raw_body()`, and `estimate_stream_tokens(response)`
  provides an estimate when usage is absent.
- `HttpTransport::post_json_stream` has a default implementation that calls
  `post_json` and then the callback with the whole body, so custom transports
  keep compiling; WinHTTP and `TcpHttpTransport` implement real incremental
  streaming. `HttpResponse` gained `headers: Vec<(String, String)>` and
  `header(name)` (lower-cased).
- `OpenAiCompatibleProvider::stream` sends `"stream": true`, calls
  `post_json_stream` with the context's cancellation token, feeds chunks into
  the decoder and forwards content deltas to `on_delta` as they arrive. A
  callback error is captured and returned as a non-retryable
  `AgentError::Provider`. A non-SSE JSON body is parsed with
  `parse_openai_response` and its content emitted as one delta (servers that
  ignore `stream` still work). If the content type is `text/event-stream`
  but no SSE events arrived, it is an error. If a custom transport returned a
  body without invoking the callback, the body is fed to the decoder.

### 5. Typed tool arguments, run-correlated audit/events, atomic budgets, bounded parallel batches

In `crates/nyx_agents/src/tools.rs` and `agent.rs`:

- `ToolArgs<'a>` wraps the JSON argument object with typed accessors (`str`,
  `opt_str`, `bool`, `opt_bool`, `i64`, `opt_i64`, `u64`, `opt_u64`,
  `usize`, `f64`, `opt_f64`, `array`, `opt_array`, `object`, `opt_object`,
  `str_list`, `opt_str_list`, `new`, `raw`, `keys`, `has`, `get`,
  `reject_unknown_keys`) producing consistent `AgentError::Validation`
  messages (`'k' is required`, `'k' must be a string`, ...). It composes with
  schema validation rather than replacing it.
- `ToolRegistry` keeps run/budget state in one `Mutex<BudgetState { run,
  call_counts, total_calls }>`; budget checks and reservations are atomic
  under that lock (`check_budget`/`reserve_budget`) and `begin_run()`
  assigns a new run id. `set_run_call_limit` caps calls for the current run.
  Budget denials are audited as `Denied` with `BudgetExceeded` and emitted as
  tool events.
- `AuditEntry` and `ToolEvent` carry the `run` id. `record_event(...)`
  builds and records a `ToolEvent { run, tool, ok, outcome, attempts,
  duration_ms, error }` (no argument payload, avoiding secret leakage).
  `execute` = `execute_deferred` + `emit_event`; the public
  `execute_deferred` returns `(Result<Json>, Option<ToolEvent>)` so parallel
  batches can emit events on the agent thread in input order.
- Audit argument redaction keeps masking sensitive keys (`api_key`,
  `password`, `secret`, `token`, `authorization`, and now `key`) before
  truncation.
- `AgentLimits::max_parallel_tools` (default 1 = sequential) bounds how many
  tool calls from one assistant message may run concurrently. A batch is
  capped by `max_parallel_tools` and by the remaining `max_tool_calls`
  budget, so a parallel batch never executes a call that would have been
  rejected sequentially.
- In `Agent::run_with_options`: `tools.begin_run()` starts a correlated run.
  All `ToolCallStarted` events for a batch are emitted before execution.
  Batches of size 1 run inline; larger batches use `std::thread::scope` with
  `tools.execute_deferred`. After joining, registry `ToolEvent`s are emitted
  on the main thread in input order. Results are processed in input order and
  produce exactly one `ToolCallFinished` event and one tool-call record per
  started call. Non-fatal tool errors become error tool-result payloads
  (unchanged). Fatal errors (`Cancelled`, `BudgetExceeded`, context expired)
  are deferred until all events/records for the batch are emitted; the first
  fatal error is then returned, rolling back conversation/runs/records while
  side effects, audit entries and already-emitted events remain visible.
  Worker panics propagate.

### 6. VectorIndex persistence and HNSW ANN index

- `VectorIndex` gains `to_json`/`from_json`/`save`/`load` with format
  `nyxo.vector_index.v1` (dimension, metric, vectors, metadata). Vectors
  round-trip bit-exactly as f32 via f64 widening; loads validate format,
  dimension, metric, finiteness, duplicate ids and metadata shape. Writes go
  through `write_json_atomic` (temporary file + rename).
- New module `crates/nyx_agents/src/ann.rs`, exported as `nyx_agents::ann`:
  a from-scratch, zero-dependency Hierarchical Navigable Small World graph
  over the same metrics, filters, scoring formulas and tie-break
  (`score desc, id asc`) as `VectorIndex`:
  - `AnnConfig { dim, metric, m = 16, ef_construction = 200,
    ef_search = 64, seed = 0x243F6A8885A308D3 }` with validation
    (dim 1..=16,777,216, m 2..=1024, ef 1..=100,000).
  - Deterministic level generation via SplitMix64 seeded by the config; the
    RNG state is persisted so continuing to insert after a reload produces
    the same graph as an uninterrupted build. Layer cap 63.
  - Insertion: greedy descent to the entry layer, beam search with
    `ef_construction` per visited layer, diversity heuristic neighbour
    selection, bidirectional links, pruning to `2*m` neighbours on layer 0
    and `m` above.
  - Search: greedy descent through upper layers then beam search with
    `ef_search` on layer 0; `search_with_ef` overrides the beam width;
    `search_batch` runs queries sequentially inside one call.
  - Deletion is a tombstone: deleted nodes stay as routing hops but are never
    returned. `add`, `upsert`, `remove`, `len`, `is_empty`, `contains`,
    `vector`, `metadata`, `node_count`, `deleted_count`, `max_level`,
    `clear` are exposed.
  - Metadata filters are evaluated only on collected candidates; non-matching
    nodes still route (so recall does not collapse under selective filters).
  - Persistence format `nyxo.ann_index.v1` includes vectors, metadata,
    adjacency lists, levels, tombstones, entry point, RNG state and config.
    Load performs strict graph validation: empty index requires
    `entry: null`, `max_level: 0`, `active: 0`; non-empty requires `max_level`
    to equal the maximum node level and the entry node to be at `max_level`;
    deleted nodes may share an id with a live node; neighbour degrees are
    bounded (`2*m` at layer 0, `m` above); vectors are checked for dimension
    and finiteness.
- **Scope limits:** no product-quantisation/SIMD distance kernel, no GPU ANN,
  no compaction/rebuild API for tombstones, no concurrent mutation, no
  external vector database adapter.

### 7. Runtime bridge knobs and AI case

`crates/nyx_runtime/src/ai/agents.rs`:

- `apply_openai_kwargs` accepts `retry_attempts`, `retry_base_backoff_ms`,
  `retry_max_backoff_ms`, `retry_max_retry_after_ms` and
  `rate_limit=[max_requests, window_ms]` (positive max_requests, 2-element
  pair, errors otherwise), in addition to `api_key_env`,
  `request_timeout_ms`, `header`, `default_temperature` and
  `default_max_tokens`.
- `agent_limits_from_value` accepts `max_parallel_tools` (minimum 1);
  `limits_to_json` includes it; `Agent.limits()`/`get_limits()` returns the
  limits dictionary.
- New runtime case `crates/nyx_runtime/tests/ai_cases/09_p6_agents.nyx`
  exercises the provider kwargs (including error cases), the limits getter
  and setter, and 8-call parallel batches at `max_parallel_tools = 1` and
  `4` with identical ordered results. The AI case corpus is now 9 programs.

### 8. Tests and live evidence

New tests (all passing with `cargo test --offline --workspace`):

- `nyx_agents/tests/p6_transport_test.rs` (21 tests): WinHTTP plain-HTTP POST
  roundtrip + response headers, header-injection/bad-URL rejection before
  network, response size cap, incremental chunk streaming, UTF-8 multibyte
  split across chunks, timeout mapping, cancellation of a slow stream,
  connection-refused as typed transport error, sequential connection reuse,
  provider API key via env at call time, retry of transient statuses with
  capped `Retry-After`, default single-attempt and non-transient 4xx final,
  malformed success body not retried, SSE streaming of content/tool
  calls/usage over HTTP, tool-call-only stream and non-SSE fallback,
  malformed SSE/error events, transient retry before any SSE event,
  mid-stream cancellation stopping promptly, rate limiter spacing and
  cancellation, shared `Retry-After` parsing, and the env-gated live HTTPS
  test.
- `nyx_agents/tests/p6_ann_test.rs` (5 tests): recall vs exact for all
  metrics, mutations/upsert/tombstones/validation, filters/ties/empty
  queries, persistence roundtrip and continuation, corrupted-document
  rejection.
- `nyx_agents/tests/p6_agents_test.rs` (10 tests): `ToolArgs` accessors and
  errors, `ToolArgs` in a registered tool plus audit, run ids/events/deferred
  execution, atomic budget under concurrency, parallel batch execution,
  `max_parallel_tools` bound, input-ordered results/events/audit, remaining
  tool-budget cap, fatal error ordering, sequential/parallel equivalence.
- In-crate unit tests: 2 ANN, 2 provider (retry/rate-limit builders,
  `Retry-After`), 6 SSE, 2 WinHTTP (12 total).
- **Live HTTPS evidence (2026-12-28):** the env-gated test
  `winhttp_live_https_certificate_validation` (run with `NYXO_LIVE_HTTPS=1`;
  skipped by default) passed a real POST to `https://httpbin.org/post`
  returning HTTP 200. A local Python TLS server with self-signed, expired
  and wrong-host certificates observed the TLS connection attempt
  (`server_connections=1` in each case) and the client rejected each with
  Windows error 12175 and the mapped `TLS certificate validation failed for
  '<host>'` message. A POST to `https://example.com/` established valid TLS
  and returned HTTP 405 (method not allowed), confirming the request reached
  the server over validated HTTPS. No hosted LLM API request was executed
  because no API key is available on the reference host; provider streaming
  and retries are verified against local HTTP servers.
- **Not tested / not available:** non-Windows TLS (the fallback
  `TcpHttpTransport` remains plain HTTP only), proxy authentication, client
  certificates, HTTP/2, redirects, chunked trailers, and the interpreter
  bridge for `VectorIndex.save/load`/`AnnIndex` (Rust API only, not exposed
  through `nyx_ai.agents` in this milestone).

### 9. Benchmark protocol 2.3

`benchmarks/ai/benchmark_protocol.json` / manifest 2.3 add 8 protocol rows
(inserted before the first `gpu.` row), bringing the protocol to **66 rows =
54 CPU (29 matched + 25 NYXO-only) + 12 GPU NYXO-only; 37 NYXO-only total**.
All 8 new rows are NYXO-only (`reference_available=false`, never counted as
wins/losses) with protocol-declared self-checks:

| Row | Domain | What is measured | Self-check |
|---|---|---|---|
| `agent.ann.cosine_2048x128_top10` | D | HNSW search over 2,048 dim-128 clustered vectors, 32 held-out queries, recall vs exact | `ann_recall_at_10_error <= 0.05`, `self_verified=true` |
| `agent.ann.cosine_2048x128_top10_filtered` | D | Same index, metadata filter `group=3` (256 matching) | `ann_filtered_recall_at_10_error <= 0.05`, `self_verified=true` |
| `agent.ann.cosine_2048x128_batch32_top10` | D | `search_batch` of 32 queries per iteration | `ann_recall_at_10_error <= 0.05`, `self_verified=true` |
| `agent.ann.persistence_save_load_128x128` | D | `AnnIndex::save` + `load` roundtrip on a 128-vector index | `ann_persistence_mismatches == 0`, `self_verified=true` |
| `agent.ann.incremental_update_2048x128` | D | 48 mutations/iteration (16 remove + 16 insert + 16 upsert) | `ann_update_errors == 0`, `self_verified=true` |
| `agent.sse.decode_openai_stream_128deltas` | C | In-memory SSE decode of a 128-delta stream fed in 97-byte chunks | `sse_decode_mismatches == 0`, `self_verified=true` |
| `agent.tool_batch.mock8_sleep2ms_sequential` | E | Agent run with 8 tool calls each sleeping 2 ms, `max_parallel_tools=1` | `tool_batch_mismatches == 0`, `self_verified=true` |
| `agent.tool_batch.mock8_sleep2ms_workers4` | E | Same batch with `max_parallel_tools=4` | `tool_batch_mismatches == 0`, `self_verified=true` |

`compare_results.py` was updated for manifest 2.3 (P6 detail/structural
fields and NYXO-only markdown columns, pooled-n wording, two new policy
paragraphs documenting the ANN and tool-batch measurement boundaries). The
P6 harness code is in `benchmarks/ai/harness/src/agents.rs`.

**Measured protocol 2.3 results (reference host, 3 pooled runs, 2026-12-28):**
all rows were re-measured in one window; protocol 2.3 is authoritative for
this milestone and supersedes protocol 2.2 numbers for current documentation
(ADR-0017 stays as history).

- **All 29 matched rows PASS** (12 A, 13 C, 4 D); **8 wins / 21 losses**;
  fingerprint drift across runs 0.0; **all 14 protocol self-checks PASS**
  (4 P5 training, 2 quantized model, 8 P6).
- Domain A (12 matched): **6/12 wins, geomean S = 0.627** (R_t 1.594).
  Tensor 5/8 wins (geomean S = 1.082; wins: bmm 1.578, softmax 1.471,
  LayerNorm 1.531, embedding 1.056, attention 1.074; losses: matmul 0.878,
  MLP 0.679, transformer block 0.783). Quantized matmul 0/3 (S = 0.117 /
  0.082 / 0.054, geomean 0.080; not equal work). Fused attention 1/1
  (S = 3.801 vs a materialised reference; **not FlashAttention**).
- Domain B: 0 matched, 9 NYXO-only; P5 row medians in this window:
  gradcheck.mlp 10.869 ms (max_abs_error 3.395e-09), gradcheck.causal_lm
  5.151 ms (3.108e-10), LoRA train step 18.839 ms (loss 6.039 -> 4.313),
  grad-accum 5.983 ms (weight diff 2.98e-08), checkpoint roundtrip
  19.237 ms (3,552,383 bytes, weights diff 0.0).
- Domain C (13 matched vs ONNX Runtime 1.30.0 CPU): **2/13 wins, geomean
  S = 0.294** (R_t 3.406). Module `CausalLM` rows 0/10 (S = 0.143..0.273);
  engine rows: forward 1.626 ms vs 0.833 ms, S = 0.512 (loss), decode step
  ctx32 0.3515 vs 0.3846 ms, S = 1.094 (win), greedy 24 tokens 9.702 vs
  9.895 ms, S = 1.020 (win, flagged close, p = 0.0015). 3 NYXO-only:
  2 quantized model rows (INT8 2.513 ms, weight bytes 762,368 = 1.895x,
  max abs logit diff 0.00964 <= 0.05; INT4 group-32 3.847 ms, 670,208 bytes =
  2.155x, 0.14421 <= 0.5) and the SSE row. **P6 SSE row:** 0.8164 ms
  [0.8129, 0.8284], 156,795 delta events/s, 21,946 input bytes in 97-byte
  chunks, 128 deltas / 130 events, 786 output bytes, mismatches 0, n = 360.
- Domain D (4 matched vs Python): **0/4 wins, geomean S = 0.072**
  (R_t 13.974): tokenizer 0.008, JSON 0.056, vector search 0.155, filtered
  vector search 0.379. 7 NYXO-only (5 ANN + 2 retriever). **P6 ANN rows:**
  unfiltered search 0.0788 ms [0.0786, 0.0801], 12,690 queries/s, recall@10
  1.000 (error 0.0 <= 0.05) over 32 queries, top-1 `doc-00515` score
  0.998667, n = 1,200 (build 454.8 ms untimed); filtered search 0.0842 ms
  [0.0841, 0.0843], 11,876 queries/s, recall 1.000, n = 1,200; batch32
  2.721 ms [2.710, 2.737] per 32-query batch (85.1 us/query), n = 360;
  persistence (128-vector index, `nyxo.ann_index.v1`, 262,587 bytes)
  48.392 ms [48.182, 48.614], 20.66 roundtrips/s, mismatches 0, n = 30;
  incremental 13.469 ms [12.764, 15.834] per 48 mutations, 3,564
  mutations/s, live 2064, nodes 3088, tombstones 1024, errors 0, n = 90.
  The persistence row uses 128 vectors (not 2,048) because JSON save+load of
  the larger index costs about 10 s per roundtrip. The 0.0788 ms single-query
  HNSW time vs 1.284 ms exact `VectorIndex` is an in-engine informational
  comparison only (the exact row is the matched Python row).
- Domain E: 0 matched, 6 NYXO-only (4 prior + 2 P6 tool-batch rows).
  **P6 tool-batch rows:** sequential 20.094 ms [19.577, 20.656], 398 calls/s;
  workers=4 7.064 ms [6.772, 7.218], 1,132 calls/s, 0 mismatches, n = 45
  each; ~2.84x wall reduction from 8 x 2 ms sleep-bound calls (scheduling
  and ordered fan-in, not a CPU-throughput claim).
- GPU: 12 NYXO-only rows unchanged in kind; GPU-vs-CPU NYXO-internal
  information: softmax 7.001x kernel, LayerNorm 1.420x, GEMM 0.253x,
  attention 0.134x (GT 730, OpenCL 1.1, not FlashAttention).
- Matched-row significance: all 29 matched rows have Mann-Whitney U
  p < 0.05; all except `model.engine.generate.greedy_24tok_f32`
  (p = 0.0015, flagged close) are below 0.0001 in this window. Domain A rows
  are all p < 0.0001.

## Consequences

- `OpenAiCompatibleProvider` can call real `https://` endpoints on Windows
  with OS trust-store validation, cancellation/deadline enforcement and
  failure classification, without adding a crate or vendored TLS code.
- Certificate validation is not weakened by transport code; the remaining
  trust boundary is the Windows trust store and WinHTTP itself.
- The worker-thread + handle-close architecture adds one thread per in-flight
  request and a bounded channel, and makes synchronous WinHTTP calls
  interruptible for both deadline and cancellation.
- Provider retries are off by default at the transport layer, so existing
  retry semantics and tests are preserved; users opt in via
  `ProviderRetryPolicy` (or runtime kwargs).
- Tool calls from one assistant message can run concurrently when
  `max_parallel_tools > 1`, with deterministic input-order events, records
  and audit correlation; default behaviour is unchanged (sequential).
- `VectorIndex` and `AnnIndex` can be persisted and reloaded; ANN recall is
  measured against NYXO's own exact index, not an external library.
- Protocol 2.3 exposes P6 behaviour through eight pre-registered self-check
  rows; they are NYXO-only and do not change the matched win/loss count
  (still 8/29 wins), which is reported as measured.
- No hosted-LLM API request was executed; no external ANN/SSE/agent
  framework baseline exists on the reference host.

## Alternatives considered

1. **Vendor a TLS stack or add `rustls`/`ureq`/`reqwest`.** Rejected: the
   offline registry has no TLS crates and adding a dependency would break the
   zero-dependency policy for a capability the OS already provides on the
   only host class with a tested build. Non-Windows remains an explicit
   plain-HTTP fallback (documented, not faked).
2. **Implement TLS from scratch in Rust.** Rejected: hand-rolled X.509 path
   validation and TLS record handling would be a security liability and could
   not be responsibly verified here.
3. **Disable certificate checks or make them an option for convenience.**
   Rejected: the transport rejects a connection whose security flags contain
   any ignore-certificate bit; there is no insecure knob.
4. **Rely on `WinHttpSetTimeouts` only for deadlines.** Rejected after
   observing that synchronous `WinHttpSendRequest` ignores the receive/connect
   timeout while waiting for headers on this stack. Worker thread + closing
   the request handle is the tested mechanism.
5. **Spawn a thread per request without cancellable handle close.** Rejected:
   a blocked WinHTTP call would leak a thread until the server responded; the
   shared `RequestCtl` + `WinHttpCloseHandle` path prevents that.
6. **Make transport retries default-on.** Rejected: it would multiply with
   `AgentLimits::provider_retries`, change existing behaviour and surprise
   callers of `Provider::complete`; opt-in policy keeps semantics explicit.
7. **Stream by buffering the whole response and splitting it.** Rejected:
   not real streaming; SSE is parsed incrementally as chunks arrive, and
   cancellation mid-stream is tested.
8. **Run parallel tool batches detached/async and collect by completion
   order.** Rejected: events, audit and tool results must be deterministic
   and in input order; scoped threads joined before processing give
   concurrency without changing observable order. Fatal errors roll back the
   run after all batch events/records are emitted.
9. **Approximate vector search by brute force only.** Rejected: exact search
   remains (and is the recall oracle), and a from-scratch HNSW adds a
   scalable option with persistence and strict load validation.
10. **Report ANN/SSE/tool-batch rows as wins or add unverified numbers.**
    Rejected: policy (ADR-0013) forbids counting NYXO-only rows as wins and
    forbids inventing external references; the rows are self-checked and
    labelled NYXO-only.

## Revisit criteria

- Revisit non-Windows HTTPS if a zero-dependency platform API path
  (e.g. Security.framework/SChannel) or an approved TLS dependency becomes
  available; the trait boundary is already in place.
- Revisit proxy handling/authentication, HTTP/2, redirect following and
  client certificates only with real tests; they are not claimed.
- Revisit provider retry defaults if multiple production callers need
  transport-level retries without opting in.
- Revisit ANN compaction/rebuild, SIMD distance kernels, parallel batch
  search or external ANN baselines (FAISS/hnswlib) if such a baseline is
  installed on the reference host; rows would then gain a matched reference
  and leave the NYXO-only set.
- Revisit exposing `VectorIndex.save/load` and `AnnIndex` through the
  runtime bridge when a language-level use case is specified; currently the
  Rust API and benchmark harness exercise them.
- Revisit the live-provider question when a hosted API key and network path
  can be made available in a reproducible test; today only transport-level
  HTTPS/streaming/retry behaviour is verified.

## References

- `crates/nyx_agents/src/{winhttp,sse,provider,tools,agent,vector,ann,lib}.rs`
- `crates/nyx_agents/tests/{p6_transport_test,p6_ann_test,p6_agents_test}.rs`
- `crates/nyx_runtime/src/ai/agents.rs`,
  `crates/nyx_runtime/tests/ai_cases/09_p6_agents.nyx`
- `benchmarks/ai/harness/src/agents.rs`,
  `benchmarks/ai/benchmark_protocol.json` (protocol 2.3),
  `benchmarks/ai/compare_results.py`, `benchmarks/ai/RESULTS.md`
- `docs/ai/{STATUS,AGENTS_AND_RAG,ARCHITECTURE,BENCHMARKS,README}.md`
- ADR-0012, ADR-0013, ADR-0016, ADR-0017.
