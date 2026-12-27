# Agents, workflows, tools and RAG

`crates/nyx_agents` is a provider-independent agent and retrieval toolkit with
no network dependency in its default build path. It is exposed to NYXO as
`nyx_ai.agents` (see `examples/ai/05_agents_tools.nyx` and
`examples/ai/06_rag_vector_search.nyx`).

## Layers

### Messages and providers

- `Role` (`System`, `User`, `Assistant`, `Tool`), `Message` (role, content,
  tool calls, tool call id, name), `ToolCall` (id, name, JSON arguments).
- `Provider` trait: `name()`, `complete(&CompletionRequest) -> CompletionResponse`,
  optional streaming hook (`stream` emits deltas through a callback).
  `CompletionRequest` carries model, messages, tool specs, temperature,
  max tokens and stop sequences. Structured outputs are enforced on the
  tool/agent side (JSON-schema validation of tool arguments and workflow
  `ValidateOutput` steps), not by a provider-side `response_format` field.
- `MockProvider` (scripted turns for deterministic tests, streaming chunking),
  `EchoProvider` (diagnostics), and `OpenAiCompatibleProvider` for any
  OpenAI-style `/chat/completions` endpoint (`openai_request_json`,
  `parse_openai_response`).
- Credentials: the provider reads its API key from a named environment
  variable at call time (`with_api_key_env`); there is no hardcoded key, the
  key is never added to request JSON, redaction discourages logging it, and
  the runtime wrapper exposes `api_key_env` rather than key values.
- Transport: `HttpTransport` trait with a built-in `TcpHttpTransport` that
  speaks plain `http://` only and rejects `https://` with an explicit error
  (the Rust standard library has no TLS). HTTPS requires injecting a
  TLS-capable transport. `HttpResponse`/`parse_http_response` handle status,
  headers and body; timeouts are applied to connect/read/write when supplied.

**Not done in this environment:** no live hosted-model request was executed.
Provider behavior is tested against local/mock transports and response
fixtures, not against an external inference service.

### Tools and safety policies

- `Tool` trait (`spec()`, `call(CallContext, Json) -> Result<Json>`),
  `FnTool` adapter, and built-in tools: `ReadFileTool`, `WriteFileTool`,
  `ListDirTool`, `JsonQueryTool` (JSON pointer), `CalculatorTool`.
- `ToolRegistry`: registration, tool specs, dispatch by name with JSON
  argument validation against the tool's parameter schema (`validate_schema` /
  `validate_arguments`, required fields, types, enums, nested objects/arrays).
- `ToolPolicy` per tool: `enabled`, `allowed_capabilities` (Compute,
  ReadFiles, WriteFiles, Network), `requires_approval`, `timeout_ms`,
  `max_calls` per run, `RetryPolicy` (max attempts, backoff), `SandboxPolicy`
  (root directory, writable flag).
- `ApprovalHandler` callback receives an `ApprovalRequest` and decides
  whether a restricted tool runs; a rejection produces a structured error
  visible to the agent.
- `CallContext`: call id, cancellation token (`CancellationToken`),
  deadline/timeout, metadata. Timeouts are enforced around tool execution;
  cancellation is cooperative (checked at tool/step boundaries, honoured by
  built-in tools and the test slow-tool fixture) and is never presented as
  pre-emptive thread termination.
- `SandboxPolicy` is required for file-system capabilities. `SandboxPolicy::new(root)`
  is read-only with a 1 MiB default byte limit, `workspace(root)` adds write
  access, and `with_read_root`/`with_write_root`/`with_network`/`with_max_bytes`
  refine it. Built-in file tools canonicalise paths and reject anything outside
  the configured roots, writes when no write root is set, or payloads over the
  limit. This is application-level confinement, not an OS/container sandbox.
- Audit log: every call appends an `AuditEntry` (tool, redacted arguments,
  outcome, duration, error). `redact_json`/`redact_arguments_string` mask
  keys such as `api_key`, `password`, `secret`, `token`, `authorization`.

### Agent loop

`Agent` bundles name, system prompt, provider, model, `ToolRegistry`,
`AgentLimits`, optional `MemoryStore`. Entry points are `run(&str)`,
`run_streaming(&str, emit)` and `run_with_options(&str, &RunOptions)`;
`RunOptions` carries a `CancellationToken`, deadline or timeout.
Conversation state can be snapshotted with `to_state_json`/`save_state` and
restored with `load_state_json`/`load_state`; `reset_conversation` clears it.
`AgentLimits` defaults: `max_steps` 8 provider calls, `max_tool_calls` 16,
`max_history_messages` 50, provider retries/backoff, memory recall count.

Each run:

1. builds the message list (system prompt, recalled memory, history, user
   message);
2. calls the provider; transient failures retry up to the limit with backoff;
3. if the reply has tool calls, validates arguments, checks policy/approval,
   executes within timeout/cancellation, appends `Tool` messages, loops;
4. otherwise returns `AgentRun` with final text, steps, usage/token estimates,
   tool call records (name, arguments, ok, error, duration), and audit entries.

Events (`AgentEvent`) cover run start, step start, text deltas, tool call
start/finish, and completion, enabling streaming UIs and logging. Errors are
typed in `AgentError` (provider, tool, schema, policy/approval denied, timeout,
cancelled, limit exceeded, parse).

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
tool argument validation.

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
- **Vector index:** `VectorIndex` stores f32 vectors with JSON metadata and
  supports `Metric::Cosine`, `Dot`, `Euclidean`, top-k search (`search`,
  `search_batch`) with `Filter` (`Eq`, `Ne`, `In`, `Nin`, `Gt`, `Gte`, `Lt`,
  `Lte`, `Exists`, `Contains`, and `And`/`Or`/`Not` combinators), `add`,
  `upsert`, `remove`, `len`. Ties are broken by ascending id. Search is exact
  brute force (`O(n*d)`); no approximate nearest-neighbour index exists.
- **Retriever:** `Retriever::new(embedder)`/`with_metric`; index documents
  (chunk + embed + store), `search(query, k, filter)` -> `Retrieved { chunk,
  score }`, `remove_document`, `build_context(results, char_budget, ...)`
  producing a `RetrievalContext { text, sources, used_chars, truncated }`
  with bracketed source markers and a hard character budget.
- **External vector databases:** none bundled; integrate by adding an adapter
  over the same `Embedder`/filter concepts (see STATUS.md).

## Security and reliability summary

- No credentials in code; API key from environment at call time.
- Per-tool capability allow-lists, enable/disable, max calls, approvals,
  timeouts, retries, sandbox root/writable confinement for built-in file tools.
- Argument schema validation before tool execution; typed error returns.
- Redacted audit logging.
- Agent/workflow/model-generated output is data: NYXO does not evaluate model
  text as code. Tools are explicitly registered by the host program.
- Limits: cooperative cancellation; no process/VM isolation for tools; no
  built-in TLS; no distributed workflow execution.

## Tests

`crates/nyx_agents/tests/provider_tools_test.rs`, `rag_test.rs`,
`agent_workflow_test.rs` (47 tests total), the runtime case
`crates/nyx_runtime/tests/ai_cases/05_agents_rag.nyx`, and examples 05 and 06.
Benchmarks for JSON, tool dispatch, streaming, workflows, vector search and
retrieval are in `benchmarks/ai/RESULTS.md`.
