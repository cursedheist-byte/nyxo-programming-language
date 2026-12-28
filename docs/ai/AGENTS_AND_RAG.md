# Agents, workflows, tools and RAG

`crates/nyx_agents` is a provider-independent agent and retrieval toolkit with
zero external crate dependencies (it depends only on `nyx_json` and
`nyx_tensor`). It is exposed to NYXO as `nyx_ai.agents` (see
`examples/ai/05_agents_tools.nyx` and `examples/ai/06_rag_vector_search.nyx`).

## Layers

### Messages and providers

- `Role` (`System`, `User`, `Assistant`, `Tool`), `Message` (role, content,
  tool calls, tool call id, name), `ToolCall` (id, name, JSON arguments).
- `Provider` trait: `name()`, `model()`, `complete(&CompletionRequest) ->
  CompletionResponse` and streaming `stream(&CompletionRequest, &CallContext,
  on_delta)`. `CompletionRequest` carries model, messages, tool specs,
  temperature, max tokens and stop sequences. Structured outputs are enforced
  on the tool/agent side (JSON-schema validation of tool arguments and workflow
  `ValidateOutput` steps), not by a provider-side `response_format` field.
- `MockProvider` (scripted turns for deterministic tests, streaming chunking),
  `EchoProvider` (diagnostics), and `OpenAiCompatibleProvider` for any
  OpenAI-style `/chat/completions` endpoint (`openai_request_json`,
  `parse_openai_response`).
- **Credentials:** only environment variable *names* are stored. The provider
  reads the key from the named variable at call time
  (`with_api_key_env`, `from_env()`); there is no hardcoded key, the key is
  never added to request JSON, redaction discourages logging it, and the
  runtime wrapper exposes `api_key_env` rather than key values. `from_env()`
  reads `NYXO_OPENAI_BASE_URL` (default `https://api.openai.com/v1`),
  `NYXO_OPENAI_MODEL` (default `gpt-4o-mini`) and
  `NYXO_OPENAI_API_KEY_ENV` (default `NYXO_OPENAI_API_KEY`).
- **Retries, `Retry-After`, rate limiting:** `ProviderRetryPolicy
  { max_attempts = 1, base_backoff_ms = 250, max_backoff_ms = 8_000,
  max_retry_after_ms = 60_000 }` (`attempts(n)`, `with_backoff_ms`,
  `with_max_retry_after_ms`). The default is one attempt, so existing callers
  and `AgentLimits::provider_retries` semantics are unchanged; opt in with
  `with_retry_policy`. Retryable: HTTP 408/429/5xx, transport, timeout and
  transient errors. Never retried: cancellation, other 4xx, malformed success
  bodies, or any failure once the context is cancelled/expired. Backoff is
  exponential `base * 2^(attempt-1)` capped at `max_backoff_ms`; a server
  `Retry-After` (delay-seconds or IMF-fixdate) or `Retry-After-ms` is honoured
  and capped at `max_retry_after_ms`. `RateLimit { max_requests, window }`
  (`with_rate_limit(max_requests, window)`) limits provider *attempts* in a
  sliding window; waiting is interruptible and observes `CallContext`
  cancellation and deadline. Non-2xx responses become
  `AgentError::ProviderHttp { status, message }` (OpenAI-style error message
  or 300-character excerpt).
- **Streaming:** `OpenAiCompatibleProvider::stream` sends `"stream": true`,
  streams the response through `HttpTransport::post_json_stream` with the
  call's cancellation token, feeds `SseParser`/`OpenAiStreamDecoder`, and
  forwards content deltas to `on_delta` as they arrive. It decodes `[DONE]`,
  streamed error objects, `model`, `usage` (with a total fallback), content
  deltas/messages and fragmented `tool_calls` (merged by index; JSON
  arguments parsed at finish). A non-SSE JSON response is parsed normally and
  emitted as one delta (servers that ignore `stream` still work); a
  `text/event-stream` response with zero SSE events is an error. A callback
  error is returned as a non-retryable `AgentError::Provider`.
- **Transport:** `HttpTransport` (`post_json`, `post_json_stream` with a
  default whole-body implementation for custom transports, `HttpResponse
  { status, headers, body }` with lower-cased `header(name)`).
  `default_transport()` returns `WinHttpTransport` on Windows and
  `TcpHttpTransport` elsewhere.
  - **WinHTTP (Windows, default):** dynamically loads `winhttp.dll`
    (`LoadLibraryW`/`GetProcAddress`; no crate or import library added).
    `https://` uses `WINHTTP_FLAG_SECURE`; TLS 1.2/1.3 are requested and the
    negotiated `WINHTTP_OPTION_SECURITY_FLAGS` are rejected if not secure or
    if any ignore-certificate bit is set. Certificate chain, hostname and
    expiry validation uses the Windows trust store; there is no insecure
    knob. URL parsing supports `http`/`https`, hostnames, IPv4, bracketed
    IPv6, default ports and path+query; rejects whitespace/control
    characters, userinfo (`@`), bad schemes/ports. Loopback bypasses proxies;
    other hosts use automatic proxy configuration with a default-proxy
    fallback. Cookies are disabled, session/connect handles are cached for
    connection reuse, the body is capped (16 MiB default) and decoded
    incrementally as UTF-8 across chunk boundaries. P13 (ADR-0024): header
    validation is shared with the TCP transport and rejects empty/non-token
    header names (including `:` and bytes `<= 0x20` / `>= 0x7f`) and CR/LF/NUL
    in values before any network I/O; URL validation rejects whitespace and
    control characters, userinfo, unbracketed IPv6, invalid ports and
    hostnames outside `[A-Za-z0-9._-]` (IPv6 literals allow hex, `:`, `.`,
    `%`), strips fragments, normalises `?`-only queries to `/?...` and always
    derives `Host` from the parsed URL. Each exchange runs on a `nyxo-winhttp`
    worker thread while the calling thread enforces the total deadline and
    `CancellationToken`; abort/cancel closes the request handle from the
    caller (unblocking synchronous WinHTTP) and the handle is closed exactly
    once. Errors are classified: TLS certificate failures include "TLS
    certificate validation failed for '<host>'" with the Windows error code;
    timeouts map to `AgentError::Timeout`, cancellation to
    `AgentError::Cancelled`, and resolve/connect/other failures to
    `AgentError::Transport`.
  - **`TcpHttpTransport` (non-Windows fallback, or Windows when constructed
    explicitly):** plain `http://` only, rejects `https://` with an explicit
    error (the Rust standard library has no TLS). It still implements
    incremental streaming and response headers; HTTPS on non-Windows requires
    injecting a TLS-capable `HttpTransport`. P13 (ADR-0024): caller headers
    are validated with the shared validator, but transport-owned framing
    headers (`Host`, `Content-Length`, `Transfer-Encoding`, `Connection`)
    are never forwarded from caller input - the transport sends its own
    `Host` and `Content-Length` derived from the parsed URL/body.
  - **Shared response parsing (P13, ADR-0024):** `parse_http_response`
    requires a three-digit status code in `100..=999`; chunked decoding
    (`decode_chunked`) checks the chunk size against remaining bytes without
    `size + 2` overflow and requires CRLF after chunk data. Seeded byte
    mutations of valid responses never panic and any accepted body is bounded
    by the input length.
  - `HttpResponse` carries status, lower-cased headers and the decoded body;
    timeouts are applied to connect/read/write when supplied.

**Verified live, and what is not:** on 2026-12-28 the env-gated test
`winhttp_live_https_certificate_validation` (`NYXO_LIVE_HTTPS=1`) passed a
real POST to `https://httpbin.org/post` (HTTP 200). A local Python TLS server
with self-signed, expired and wrong-host certificates was contacted and the
client rejected each with Windows error 12175 and the mapped certificate
error; `https://example.com/` completed TLS validation and returned HTTP 405
for the POST. **No hosted LLM API request was executed** (no API key is
available); provider retries, rate limiting and SSE streaming are verified
against local HTTP servers and fixtures. Proxies requiring authentication,
client certificates, HTTP/2, redirects and chunked trailers are not tested or
claimed.

### Tools and safety policies

- `Tool` trait (`spec()`, `call(CallContext, Json) -> Result<Json>`),
  `FnTool` adapter, and built-in tools: `ReadFileTool`, `WriteFileTool`,
  `ListDirTool`, `JsonQueryTool` (JSON pointer), `CalculatorTool`.
- **Typed arguments:** `ToolArgs<'a>` wraps the JSON object passed to a tool
  and provides `new`, `raw`, `keys`, `has`, `get`, `reject_unknown_keys`,
  `str`/`opt_str`, `bool`/`opt_bool`, `i64`/`opt_i64`, `u64`/`opt_u64`,
  `usize`, `f64`/`opt_f64`, `array`/`opt_array`, `object`/`opt_object`,
  `str_list`/`opt_str_list`. Missing required fields and wrong types produce
  consistent `AgentError::Validation` messages (`'k' is required`,
  `'k' must be a string`, ...). It complements schema validation for tools
  invoked directly or with permissive schemas.
- `ToolRegistry`: registration, tool specs, dispatch by name with JSON
  argument validation against the tool's parameter schema (`validate_schema` /
  `validate_arguments`, required fields, types, enums, nested objects/arrays).
- `ToolPolicy` per tool: `enabled`, `allowed_capabilities` (Compute,
  ReadFiles, WriteFiles, Network), `requires_approval`, `timeout_ms`,
  `max_calls`, `RetryPolicy` (max attempts, backoff), `SandboxPolicy`
  (root directory, writable flag, `allow_network`).
  **Network policy (P13, ADR-0024):** `allow_network` defaults to `false`.
  Whenever a tool has the `Network` capability and a sandbox is attached,
  `ToolRegistry::register`/`set_policy` reject a sandbox with
  `allow_network=false` (`AgentError::Invalid`), and `execute_deferred`
  re-checks at runtime (denying with `PermissionDenied`). Without a sandbox,
  the explicit `Network` capability allow-list remains the only network
  constraint. There is no implicit network access and no OS-level network
  isolation.
- **Budgets and runs:** run id, per-tool call counts and total calls live in
  one `Mutex<BudgetState>`; budget check-and-reserve is atomic, so concurrent
  calls can never exceed `max_calls` or `set_run_call_limit`. `begin_run()`
  starts a new correlation id (the agent loop calls it per run; direct
  executions before any run use run 0). Budget failures are audited as
  `Denied` with `BudgetExceeded` and emitted as tool events.
- **Execution and events:** `ToolRegistry::execute` runs a call and invokes
  the registry event sink; `execute_deferred` performs the same work and
  returns `(Result<Json>, Option<ToolEvent>)` so a scheduler can emit events
  on its own thread in deterministic order. `ToolEvent { run, tool, ok,
  outcome, attempts, duration_ms, error }` deliberately carries no argument
  payload; `set_event_sink(Arc<dyn Fn(&ToolEvent) + Send + Sync>)` installs a
  listener. Audit entries carry `seq`, `run`, `tool`, redacted arguments,
  outcome, duration, error and attempt count.
- `ApprovalHandler` callback receives an `ApprovalRequest` and decides
  whether a restricted tool runs; a rejection produces a structured error
  visible to the agent. Budget exhaustion is checked before approval so an
  exhausted call never prompts.
- `CallContext`: call id, cancellation token (`CancellationToken`),
  deadline/timeout, metadata. Timeouts are enforced around tool execution;
  cancellation is cooperative (checked at tool/step boundaries, honoured by
  built-in tools, the HTTP transport and the test slow-tool fixture) and is
  never presented as pre-emptive thread termination.
- `SandboxPolicy` is required for file-system capabilities. `SandboxPolicy::new(root)`
  is read-only with a 1 MiB default byte limit, `workspace(root)` adds write
  access, and `with_read_root`/`with_write_root`/`with_network`/`with_max_bytes`
  refine it. Built-in file tools canonicalise paths and reject anything outside
  the configured roots, writes when no write root is set, or payloads over the
  limit. This is application-level confinement, not an OS/container sandbox.
- **Audit log:** every call appends an `AuditEntry` (run, tool, redacted and
  truncated arguments, outcome, duration, error, attempts).
  `redact_json`/`redact_arguments_string` mask keys such as `api_key`,
  `password`, `secret`, `token`, `authorization` and `key`. P13 (ADR-0024)
  normalises `-`, `.` and spaces to `_` and lowercases before matching, so
  `api-key`, `X-API-Key`, `api.key`, `set-cookie` and hyphenated header
  names are redacted, and adds `passwd`, `cookie`, `pwd`/`_pwd` markers;
  benign names (`query`, `computer`, `keyboard`, `monkey`) are preserved.

### Agent loop

`Agent` bundles name, system prompt, provider, model, `ToolRegistry`,
`AgentLimits`, optional `MemoryStore`. Entry points are `run(&str)`,
`run_streaming(&str, emit)` and `run_with_options(&str, &RunOptions, emit)`;
`RunOptions` carries a `CancellationToken`, deadline or timeout.
Conversation state can be snapshotted with `to_state_json`/`save_state` and
restored with `load_state_json`/`load_state`; `reset_conversation` clears it.
`AgentLimits` defaults: `max_steps` 8 provider calls, `max_tool_calls` 16,
`max_history_messages` 50, `provider_retries` 1,
`provider_retry_backoff_ms` 0, `memory_recall` 3, `max_parallel_tools` 1.

Each run:

1. calls `tools.begin_run()` so audit entries and tool events carry the run;
2. builds the message list (system prompt, recalled memory, history, user
   message);
3. calls the provider (streaming when available); transient failures retry up
   to the limit with backoff, honouring cancellation/deadline;
4. if the reply has tool calls, validates arguments, checks policy/approval,
   executes within timeout/cancellation, appends `Tool` messages, loops;
5. otherwise returns `AgentRun` with final text, steps, usage/token estimates,
   tool call records (name, arguments, ok, error, duration), and audit entries.

**Bounded parallel tool batches:** `max_parallel_tools` (default 1 =
sequential) bounds how many tool calls from one assistant message may run
concurrently. A batch is also capped by the remaining `max_tool_calls`
budget, so parallel execution never runs a call that sequential execution
would have rejected. All `ToolCallStarted` events for the batch are emitted
before execution. A batch of one runs inline; larger batches run on
`std::thread::scope` workers calling `tools.execute_deferred`. After joining,
the registry `ToolEvent`s are emitted on the main thread in input order;
results are processed in input order and produce exactly one
`ToolCallFinished` event and one tool-call record per started call. Non-fatal
tool errors become error tool-result payloads (the model sees them and can
recover). Fatal errors (`Cancelled`, `BudgetExceeded`, context expired) are
deferred until every batch event/record is emitted, then the first fatal
error is returned and the run rolls back conversation/runs/records; side
effects, audit entries and already-emitted events remain. Worker panics
propagate. Sequential and parallel runs are verified to be equivalent for
side-effect-free tools.

Events (`AgentEvent`) cover run start, step start, text deltas, tool call
start/finish, and completion, enabling streaming UIs and logging. Errors are
typed in `AgentError` (provider, `ProviderHttp`, tool, schema, policy/approval
denied, timeout, cancelled, limit exceeded, parse, transport, IO).

### Workflows and checkpoints

`Workflow` is an ordered list of `Step`s (constructors `Step::tool`, `set`,
`template`, `sequence`, `parallel`, `conditional`, `retry`, `approval`,
`validate`, `function`, `fail`; serialisable to/from JSON, except
`Step::Function`). `StepKind` variants:

- `Tool { tool, arguments, save_as }` - render JSON templates against workflow
  variables, call a registered tool, optionally save result;
- `Set { value, save_as }` / `Template { template, save_as }`;
- `Conditional { condition, then_steps, else_steps }` - conditions evaluated by
  `evaluate_condition`;
- `Sequence { steps }`;
- `Parallel { steps }` - branches run on scoped threads over copies of the
  variables merged afterwards (branches must not write conflicting keys);
- `Retry { steps, max_attempts, backoff_ms }` - retries a nested block on
  transient errors;
- `HumanApproval { prompt, save_as }` - asks the approval handler and stores
  the boolean decision;
- `ValidateOutput { value, schema, save_as }` - validates rendered output
  against a JSON schema before continuing;
- `Function(StepFn)` - Rust closure step (not serialisable);
- `Fail { message }`.

`WorkflowRunner::new(workflow, Arc<ToolRegistry>)` plus `with_approval`,
`with_checkpoint(path)`, `with_cancel`, `with_deadline`, `with_observer`;
`run(initial_vars)` returns step logs, outputs and context. With
`with_checkpoint(path)`, progress is snapshotted as an atomic-write JSON
`Checkpoint`; `resume()` / `resume_from(&checkpoint)` continues from the
recorded step and does not re-execute completed steps. A workflow
`output_schema` and `ValidateOutput` steps reject malformed structured results;
schema helpers (`validate_schema`, `json_eq`, `render_json`) are shared with
tool argument validation. Workflow branches inside one run are not merged into
the agent's parallel tool scheduler; the agent-level batching applies to tool
calls returned by a provider.

### Memory

`MemoryStore` (`new(dim, max_entries)` or `with_embedder(embedder, max_entries)`)
keeps bounded `MemoryEntry` records (content, metadata, optional embedding) and
recalls by keyword overlap and/or embedding similarity (cosine).
`remember(content, metadata)` returns an id, `recall(query, k)` returns
`MemoryHit { entry, score }`, and `entries`/`clear`/`len` inspect or reset it.
It is in-process only; no persistent backend ships in the crate (the runtime
example persists state around it with JSON).

## RAG and vector search

- **Documents:** `Document { id, text, metadata }`; loaders for JSON arrays,
  JSONL (streaming `DocumentStream`), CSV (`parse_csv`, typed columns) and
  files (`load_*_file`), plus `preprocess_text` / `normalize_whitespace` and
  `batch_documents`.
- **Chunking:** `ChunkStrategy` supports `Fixed { size_chars, overlap_chars }`,
  `Words { max_words, overlap_words }`, `Paragraphs { max_chars }` (packs whole
  paragraphs, hard-splits oversized ones) and `Markdown { max_chars }` (splits
  at headings outside code fences); `chunk_text`/`chunk_documents` produce
  `Chunk { id, doc_id, index, text, metadata }` with deterministic ids
  (`chunk_key`).
- **Embeddings:** `Embedder` trait (`name`, `dim`, `embed`, `embed_batch`).
  Built-in `HashingEmbedder` (word/char n-gram hashing into a fixed-dimension
  normalised vector) is dependency-free and deterministic; the trait is the
  extension point for learned embeddings (no transformer embedding model is
  bundled).
- **Exact vector index (`VectorIndex`):** stores f32 vectors with JSON
  metadata and supports `Metric::Cosine`, `Dot`, `Euclidean`, top-k search
  (`search`, `search_batch`) with `Filter` (`Eq`, `Ne`, `In`, `Nin`, `Gt`,
  `Gte`, `Lt`, `Lte`, `Exists`, `Contains`, and `And`/`Or`/`Not` combinators),
  `add`, `upsert`, `remove`, `len`, `contains`, `metadata`, `vector`. Ties
  are broken by ascending id; search is exact brute force (`O(n*d)`).
  **Persistence:** `to_json`/`from_json`/`save`/`load` use format
  `nyxo.vector_index.v1`; vectors round-trip bit-exactly (f32 via f64
  widening); loads validate tag, dimension, metric, finiteness, unique ids and
  metadata shape; saves are atomic (temporary file + rename). Exposed through
  `nyx_ai.agents.VectorIndex` in the runtime (`to_json`/`save`/`load` are Rust
  API only at this milestone).
- **Approximate index (`AnnIndex`, `nyx_agents::ann`):** from-scratch HNSW
  graph over the same metrics, filters, scoring formulas and `(score desc,
  id asc)` tie-break. `AnnConfig { dim, metric, m = 16,
  ef_construction = 200, ef_search = 64, seed = 0x243F6A8885A308D3 }`
  (`with_m`, `with_ef_construction`, `with_ef_search`, `with_seed`,
  `validate`). Deterministic SplitMix64 level assignment (max level 63);
  heuristic neighbour selection; bidirectional links pruned to `2*m` on layer
  0 and `m` above; greedy descent + beam search (`ef_search`) on layer 0.
  API: `new`, `with_config`, `config`, `dim`, `metric`, `add`, `upsert`,
  `remove`, `len`, `is_empty`, `contains`, `vector`, `metadata`, `node_count`,
  `deleted_count`, `max_level`, `clear`, `search`, `search_with_ef`,
  `search_batch`, `to_json`, `from_json`, `save`, `load`. Deletion is a
  tombstone (deleted nodes still route, never returned); metadata filters are
  evaluated only on collected candidates while non-matching nodes still route.
  Persistence format `nyxo.ann_index.v1` stores vectors, metadata, adjacency,
  levels, tombstones, entry point, RNG state and config; the RNG state is
  restored so insertion can continue identically after a reload; loads perform
  strict graph validation (entry/max-level consistency, degree bounds,
  dimension/finiteness, unique live ids). `search_batch` is sequential inside
  one call; there is no compaction/rebuild API, SIMD distance kernel or
  external-backend comparison.
- **Retriever:** `Retriever::new(embedder)`/`with_metric`; index documents
  (chunk + embed + store), `search(query, k, filter)` -> `Retrieved { chunk,
  score }`, `remove_document`, `build_context(results, char_budget, ...)`
  producing a `RetrievalContext { text, sources, used_chars, truncated }`
  with bracketed source markers and a hard character budget. The retriever
  uses the exact `VectorIndex`; `AnnIndex` is a standalone index API at this
  milestone.
- **External vector databases:** none bundled; integrate by adding an adapter
  over the same `Embedder`/filter concepts (see STATUS.md).

## Security and reliability summary

- No credentials in code or provider state; API key read from the environment
  at call time; env-var names exposed, not values.
- Windows HTTPS through OS WinHTTP with system trust-store certificate
  validation, hostname/expiry checks, secure protocols, no ignore-certificate
  option, header-injection rejection, size caps and hard
  deadline/cancellation via worker-thread handle close.
- Per-tool capability allow-lists, enable/disable, atomic call budgets,
  approvals, timeouts, retries, sandbox root/writable/network confinement for
  built-in file tools (`allow_network=false` blocks Network-capability tools
  when a sandbox is attached, both at registration and execution).
- Shared header/URL validation across WinHTTP and TCP transports (token header
  names, CR/LF/NUL rejection, reserved framing headers never forwarded from
  caller input), overflow-safe chunked parsing, three-digit response status
  checks, and seeded response mutation tests (P13, ADR-0024).
- Argument schema validation before tool execution; typed argument accessors;
  run-correlated audit and tool events with redacted arguments (normalised
  secret-key matching including hyphens/dots/spaces, `passwd`, `cookie`,
  `pwd`).
- Agent/workflow/model-generated output is data: NYXO does not evaluate model
  text as code. Tools are explicitly registered by the host program.
- Limits: cooperative tool cancellation; no process/VM isolation for tools;
  no built-in TLS on non-Windows (plain-HTTP fallback only); no proxy
  authentication/client certificates/HTTP/2; no distributed workflow
  execution; no ANN compaction; fuzz-style tests are bounded deterministic
  seeds, not exhaustive proofs; `verify_bundle` checks integrity, not
  authenticity (no signing/key trust).

## Tests

`nyx_agents` has 107 tests: 12 in-crate unit tests (2 ANN, 2 provider,
6 SSE, 2 WinHTTP) and 95 integration tests in
`provider_tools_test.rs` (18), `rag_test.rs` (12), `agent_workflow_test.rs`
(19), `p6_transport_test.rs` (21), `p6_ann_test.rs` (5),
`p6_agents_test.rs` (10) and `security_hardening_test.rs` (10, P13: sandbox
network policy, redaction, path/symlink confinement, header injection,
reserved headers, URL/chunked/status validation, response mutations, JSON
Pointer, SSE chunking/stream decoding). The runtime cases are
`crates/nyx_runtime/tests/ai_cases/05_agents_rag.nyx` and
`09_p6_agents.nyx`; examples 05 and 06 exercise the NYXO-level APIs.
Benchmarks for JSON, tool dispatch, streaming, workflows, vector search,
retrieval, SSE decoding, ANN search/update/persistence and bounded tool
batches are in `benchmarks/ai/RESULTS.md` (protocol 2.3; all agent/RAG rows
are NYXO-only, except four matched Domain-D rows that lose as measured).
