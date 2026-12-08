# 06 — Built-in features and directives

> **Status:** Phase 0 draft. Semantics below are normative for Phases 7–9. Phase scopes are explicit; nothing here is claimed as implemented.
> **Scope:** `@display`, `@web`, `@database`, `@async`, `@parallel`, `@ui`, `@gpu`, `@test`, `@speed`, plus their runtime APIs.

## 1. Common rules

### 1.1 Availability and naming

Built-in directives are available in the `nyxo` dialect without an import. They are ordinary runtime objects with documented decorator behavior, with one exception: `async` is a Python reserved keyword, so `@async` is a **keyword directive** recognized by the parser in `.nyx` only. It cannot be shadowed. See §7.

In `.py`, the same functionality is available through explicit imports where a safe equivalent exists (`from nyxo.web import web`, `from nyxo.database import database`, `from nyxo.async_ import async_`). Compiler-only requests such as `@speed` and `@parallel` have no equivalent that would change semantics in `.py`; they are `.nyx` features.

Directive names other than `async` follow Python name resolution. If a program binds its own `web`, `display`, or `speed`, the user object is used; NYXO does not hijack the spelling. Compiler behavior that depends on a directive is guarded by the directive object's identity or by a statically proven binding. When that proof is unavailable, the generic path is used and the build report says so.

### 1.2 Failure philosophy

Integrated features MUST fail loudly when an explicitly requested mode is unavailable. Silent degradation is allowed only when the caller selected `auto` mode, and even then it produces a warning with a stable code. Examples:

- `@display(mode="window")` on a headless machine raises `DisplayUnavailableError`;
- `@display` with no arguments (default `auto`) falls back to the terminal with one warning;
- `@gpu(mode="require")` without a device raises `DeviceUnavailableError`;
- `@gpu` default mode falls back to CPU and reports it in the run's capability report.

### 1.3 Capabilities and security

Each feature checks capabilities at the runtime boundary: filesystem for datasets and database files, network for web binding/outbound calls, process creation for worker pools, GPU for device access, and AI training for datasets. `--sandbox` starts from deny. `call` (document 01) makes a capability request explicit and auditable; it does not bypass policy.

### 1.4 Threading and async affinity

| Feature | Affinity |
|---|---|
| `@display` | Any thread may write; rendering is serialized on the UI thread |
| `@web` | Handlers run on the loop (async) or a bounded executor (sync); server lifecycle on the main thread |
| `@database` | Synchronous API; connections are thread-affine; do not share a connection across threads without the pool |
| `@async` | Worker pool; result awaited on the event loop |
| `@parallel` | Isolated worker processes or native worker threads |
| `@ui` | Single UI thread; callbacks run there |
| `@gpu` | Device queue; host coordination is thread-safe |
| `@test` | Test runner owns execution; async tests use the runtime loop |

## 2. `@display`

### 2.1 Purpose

Route program output to a dedicated graphical display surface without rewriting `print` calls or shipping a second logging API. The terminal remains the fallback and the source of truth for CI.

### 2.2 Forms

```python
@display
print("Hello NYXO")

@display
for row in rows:
    print(row)

@display
def render_report():
    print("generated", len(rows), "rows")
```

| Form | Semantics |
|---|---|
| Statement decorator | Enters a display sink for the dynamic extent of the statement; `sys.stdout` writes are routed to the display while the sink is active |
| Function decorator | Each call executes under a fresh sink; nested calls share the innermost active sink |
| Context manager | `with display.capture(): ...` is the `.py`-compatible equivalent |

The display sink captures Python-level writes to `sys.stdout` (including `print`) and, if configured, `sys.stderr`. It does not capture writes to raw file descriptors 1/2 made by native libraries. That limitation is documented and reported by `display.capabilities`.

### 2.3 Output model

```python
display.write("plain text")
display.markdown("# Report\n\n| a | b |\n|---|---|\n| 1 | 2 |")
display.table(rows, headers=["name", "score"])
display.image("plot.png", alt="training loss")
display.progress(total=100, label="epochs")
```

- Text is line-buffered. Writes from different threads are serialized into complete lines or complete formatted blocks; interleaving inside a line does not occur.
- Supported formats in the Phase 7 MVP: plain text, tables, progress, Markdown subset (headings, lists, emphasis, code blocks, simple tables). Images and plots are Phase 7.5; interactive widgets later.
- ANSI SGR sequences are interpreted, not displayed literally. Unknown escape sequences are stripped or escaped according to configuration.
- The sink has a bounded queue (default 10,000 records or 32 MiB). On overflow, the oldest non-error records are dropped with a visible notice; blocking the writer is not allowed by default.
- `display.flush()` waits for rendering; program exit flushes with a timeout.

### 2.4 Window lifecycle and modes

| Mode | Behavior |
|---|---|
| `auto` (default) | Window when a graphical display is available; terminal otherwise, with one warning |
| `window` | Window required; `DisplayUnavailableError` if it cannot be created |
| `terminal` | Never create a window; render plain text/ANSI to the terminal |
| `off` | Discard display output; useful for tests; still captures and counts |

Configuration: `[display] mode`, `theme` (`dark`, `light`, `system`), `font_size`, `max_lines`, `capture_stderr`, `queue_limit`. Environment overrides: `NYXO_DISPLAY`. CLI: `--display=auto|window|terminal|off`.

Closing the window detaches the sink and falls back to the terminal for that run, with a warning. It does not terminate the program unless `close_behavior="exit"` is configured. Multiple windows are not supported in v1.0.

### 2.5 Themes and accessibility

- Themes control foreground/background, syntax/markup colors, and spacing; they do not alter program output text.
- `NO_COLOR` and `TERM=dumb` force plain output.
- The window supports selectable text, copy/paste of text, and keyboard scrolling. Screen-reader exposure for the display surface is a Phase 9 accessibility item; the terminal fallback is always available.
- Rendering text is HTML-escaped where applicable; no program output can inject scripts or remote resources.

### 2.6 Errors

| Code | Condition |
|---|---|
| `NYX6301` | Display unavailable in `window` mode |
| `NYX6302` | Invalid theme/mode configuration |
| `NYX6303` | Sink closed while writes are pending (warning) |
| `NYX6304` | Image/format exceeds configured limits |

### 2.7 Phase 7 acceptance

1. Statement and function forms route `print` output, preserve normal return values, and restore the previous sink on exceptions.
2. Terminal fallback produces byte-identical output to running without `@display` in `terminal` mode.
3. Multi-threaded writers produce no interleaved partial lines in deterministic tests.
4. Window close and program exit flush within the documented timeout.
5. Headless tests cover every mode and error code.
6. No program output can execute script/HTML in the window.

## 3. `@web`

### 3.1 Purpose

Provide the ordinary FastAPI/Flask use cases — routes, validation, JSON, middleware, auth, WebSockets, docs — without requiring a separate framework.

### 3.2 Forms

```python
@web
def home():
    return "Hello World"

@web.get("/users/{user_id}")
def get_user(user_id: int):
    user = db.get("users", user_id)
    if user is None:
        raise web.NotFound("user not found")
    return user

@web.post("/users")
def create_user(body: UserCreate):
    return web.JSON(db.insert("users", body), status=201)

@web.websocket("/events")
async def events(ws: web.WebSocket):
    await ws.accept()
    await ws.send_json({"ready": True})
```

Decorator forms: `@web` (method GET, path from function name), `@web.get/post/put/patch/delete(path)`, `@web.route(path, methods=[...])`, `@web.websocket(path)`, `@web.middleware`, `@web.static(prefix, directory)`. Path parameters use `{name}` and must match handler parameter names.

Plain `@web` path mapping: `/` for a function named `index`, otherwise `/` plus the exact function name (`home` → `/home`). No case conversion or underscore rewriting. Explicit paths are strongly recommended for anything public.

### 3.3 Automatic server start

- Running an entry `.nyx` file that has registered routes starts the server after module execution, prints the bound URL, and serves until interrupted. `NYXO_NO_SERVE=1`, `--no-serve`, or `[web] serve=false` disables this.
- Importing a module with routes does not start a server. `nyxo dev` always serves and enables reload.
- `web.run(host=..., port=..., workers=...)` is the explicit programmatic API; calling it twice is an error.
- Default bind: `127.0.0.1:8000`. Binding a non-loopback address requires an explicit flag or config and a warning.

### 3.4 Requests and responses

**Parameter binding**

| Parameter | Source | Rules |
|---|---|---|
| Name appears in the path template | Path | Converted using the annotation. Failure → 422 |
| Has a default value | Query | Missing uses default; repeated values for `list[T]` are supported |
| Annotated with a dataclass, `TypedDict`, `dict`, or `list` and not a path/query name | JSON body | Exactly one body parameter is allowed in v1.0 |
| `request: web.Request` | Request object | Headers, query, body bytes, client, state |
| `response: web.Response` | Response builder | For streaming/advanced use |
| `ws: web.WebSocket` | WebSocket | Only in WebSocket handlers |

Unknown annotations degrade to string/JSON with a warning at startup; they do not silently accept arbitrary objects. Request body size is limited (default 1 MiB; configurable). Content type must be `application/json` for body models; malformed JSON → 400 with a structured error.

**Responses**

| Return value | Response |
|---|---|
| `str` | `text/plain; charset=utf-8`, 200 |
| `bytes` | `application/octet-stream`, 200 |
| `dict`, `list`, dataclass, `TypedDict` | `application/json`, 200 |
| `None` | 204 No Content |
| `web.JSON(value, status=...)` | Explicit JSON/status/headers |
| `web.Response` | Full control |
| `web.HTTPError` subclass raised | Corresponding status, structured body |

`web.HTML(str)` is explicit; strings are not assumed to be HTML. This avoids Flask's implicit HTML behavior and the injection surprises that come with it.

**Validation errors** use HTTP 422 with a stable JSON shape:

```json
{"detail": [{"loc": ["body", "age"], "msg": "expected int", "type": "int_parsing"}], "request_id": "..."}
```

### 3.5 Execution model

- The HTTP server core is Rust (Tokio/Hyper-class), with timeouts, header/body limits, keep-alive, HTTP/1.1 and HTTP/2 where supported.
- `async def` handlers run on the event loop; blocking calls inside them are warned about, not silently moved.
- Synchronous handlers run in a bounded executor under the GIL-equivalent execution lock. They do not run Python code in parallel with each other.
- `workers=1` is the default. `workers=N` starts N processes with SO_REUSEPORT or a shared listener; process-local state is **not** shared. Sessions and counters must use the database or another external store. The server prints this warning when workers > 1.
- Graceful shutdown stops accepting, waits for in-flight requests up to a timeout, then closes.
- Per-request timeout defaults to 30 seconds; configurable. A handler that exceeds it is cancelled on the async path; a blocking sync handler cannot be forcibly stopped and is reported as stuck.

### 3.6 Middleware, auth, and WebSockets

```python
@web.middleware
async def timing(request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["x-duration-ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
    return response
```

- Middleware order is registration order: first registered is outermost. Middleware may be sync or async; sync middleware runs in the executor and cannot call an async `call_next` without an adapter. The compiler warns on that mismatch.
- Errors raised in middleware follow the normal error path. A middleware can short-circuit by returning a response.
- Authentication in Phase 7: bearer-token and cookie-session verifiers registered with `web.auth.bearer(verify)` and `web.auth.session(load)`, attaching `request.user`. OpenAPI security schemes are generated. Password storage, OAuth provider flows, and CSRF token generation are Phase 9+; the docs state the missing pieces.
- WebSockets: origin checks, max message size (default 1 MiB), per-connection backpressure, close codes, and graceful close on shutdown. `send_*` is awaitable; synchronous handlers cannot use WebSockets.
- Static files: `web.static("/assets", "public")` with path-traversal prevention, no directory listing by default, MIME sniffing off for user uploads, and cache headers configurable.

### 3.7 OpenAPI and documentation

- OpenAPI 3.1 is generated from routes, annotations, docstrings, and validation metadata. Operation IDs are stable from module + function name.
- `/openapi.json` and a documentation UI are enabled in development. They are disabled by default in production (`[web] docs=false`) and can be enabled explicitly.
- Schemas are generated for supported annotations; unsupported annotations produce a startup warning and an opaque schema, never a false precise schema.
- The docs describe the actual route table and validation rules; they are not hand-maintained.

### 3.8 Development and production modes

| Concern | `nyxo dev` / development | Production (`nyxo build` + serve) |
|---|---|---|
| Reload | Watch source, rebuild, restart | No reload |
| Errors | Debug page with request ID and traceback | Generic 500 body, full log server-side |
| Bind | localhost default | Explicit host required for non-loopback |
| Docs | Enabled | Disabled unless configured |
| Workers | 1 | Configured; default 1, `auto` available |
| Logging | Human-readable | Structured JSON option |
| TLS | Reverse proxy recommended | Reverse proxy recommended; built-in TLS later |
| Limits | Permissive defaults | Configurable body/header/timeout limits enforced |

Production security defaults: no CORS unless configured, no directory listing, `X-Content-Type-Options: nosniff`, conservative `Referrer-Policy`, and request IDs. CSRF protection is required for cookie-auth state-changing routes; the framework can enforce same-site cookies and an origin check, and documents the remaining application responsibility.

### 3.9 Testing

`web.TestClient(app)` exercises routing, middleware, validation, and responses in-process without opening a socket. WebSocket testing is supported through an in-memory transport in Phase 7.5. The test client is the recommended way to test handlers; load tests use the real server.

### 3.10 Phase 7 acceptance

1. CRUD JSON API example works end-to-end, including 404/422/500 behavior and request IDs.
2. All five HTTP methods, path/query/body binding, headers, status codes, and streaming-free responses are covered by tests.
3. Middleware ordering, auth rejection, WebSocket echo, and static-file traversal tests pass.
4. OpenAPI output validates against the 3.1 schema and matches the route table.
5. Dev reload works; production mode disables docs/debug and enforces body/time limits.
6. Multi-worker mode is tested for shared-nothing behavior and documented.
7. Load test reports throughput and p99 latency on declared hardware; no claim is made without it.
8. Every error path returns a structured response and logs a request ID; no traceback leaks in production.

### 3.11 Non-goals for the first release

GraphQL, server-rendered template engines, file uploads, OAuth provider flows, built-in TLS termination, HTTP/3, and full ASGI/WSGI compatibility. These are explicit later items, not hidden promises.

## 4. `@database`

### 4.1 Purpose

A small, safe, integrated database layer for ordinary applications, starting with SQLite. It is not a SQLAlchemy clone in Phase 7; it is a parameterized, transactional API with managed lifecycle and migrations.

### 4.2 Connection and decoration

```python
@database
db = connect("app.db")

db.insert("users", {"name": "Varun", "age": 16})
```

- Bare paths and `sqlite:///...` DSNs select SQLite. `postgres://`/`postgresql://` are Phase 9; attempting them before support raises `DatabaseUnsupportedError` with the phase.
- `connect()` opens SQLite immediately, enables foreign keys, sets a busy timeout, and configures WAL in development. It does not create missing parent directories.
- `@database` requires a plain assignment to a `Database` value. It wraps the handle in a managed proxy, registers it for orderly shutdown, and closes it idempotently. It does not start a transaction or migrate implicitly.
- Rebinding a managed handle closes the previous one at shutdown, not immediately; the report lists both.

### 4.3 API

| Call | Semantics |
|---|---|
| `db.execute(sql, params=())` | Execute DDL/DML; returns affected-row count |
| `db.query(sql, params=())` | Return a list of read-only `Row` mappings |
| `db.insert(table, mapping)` | Insert one row; returns the new primary key (SQLite rowid; Postgres `RETURNING` later) |
| `db.get(table, pk, columns=None)` | Return one row or `None` |
| `db.update(table, pk, mapping)` | Update by primary key; returns affected count |
| `db.delete(table, pk)` | Delete by primary key; returns affected count |
| `db.transaction()` | Context manager; commit on success, rollback on exception; nests with savepoints |
| `db.raw(sql, params=())` | Explicit raw SQL; still parameterized; requires an explicit opt-in flag in production |

SQL values use driver-native parameter binding (`?` for SQLite, `%s`/`$1` for Postgres). APIs never accept a preformatted SQL string built from user data. Identifiers passed to CRUD helpers are validated against the schema or quoted using the driver's identifier rules; they are never concatenated from untrusted input.

`Row` supports mapping access, key iteration, and equality. Attribute access (`row.name`) is provided only when it does not collide with mapping methods; it is convenience, not a separate schema type. ORM models are a Phase 9 item.

### 4.4 Transactions and concurrency

- Autocommit is per statement outside `db.transaction()`. A write inside a transaction is visible to that connection only until commit.
- Nested transactions use savepoints. A rollback of an inner savepoint does not abort the outer transaction unless the driver marks it failed (Postgres); that state is surfaced as `TransactionAborted`.
- SQLite uses one writer at a time. The pool serializes writes and allows concurrent readers under WAL. `busy_timeout` defaults to 5 seconds; timeout raises `DatabaseBusyError`, never a silent drop.
- Connections are not shared across threads. The pool hands a connection to one thread for the duration of a request/operation.
- Postgres will use a real connection pool with health checks, statement timeouts, and TLS verification. Phase 9.

### 4.5 Migrations

- Migrations live in `migrations/` as ordered files (`0001_init.sql`, `0002_add_users.sql`) or NYXO migration modules when data transforms are needed.
- A `nyxo_migrations` table records version, checksum, applied timestamp, and duration. Editing an applied migration is a hard error; create a new one.
- Commands: `nyxo db init`, `nyxo db migrate`, `nyxo db status`, `nyxo db rollback --to VERSION`, `nyxo db check`.
- Each migration runs in a transaction where the database supports transactional DDL. SQLite is supported; Postgres later. A failed migration rolls back completely.
- Destructive operations (drop table/column, truncate) require an explicit `--allow-destructive` or a confirmation in an interactive TTY. There is no automatic destructive migration.
- Development auto-migrate is opt-in (`[database] auto_migrate="dev"`); production never auto-migrates. Starting an app with pending migrations in production fails with instructions.
- Rollback is best-effort for destructive migrations; the user must supply a down migration. The tool refuses to invent one.

### 4.6 Security

- Parameterized queries by default; `db.raw` is explicit and audited.
- DSNs are redacted in logs. Passwords come from environment variables, `.env` only if explicitly loaded, or a secret provider; never from checked-in config.
- SQLite files are created with user-only permissions where the OS supports it; the app should run with least privilege.
- Database errors shown to web clients are generic; details stay in logs. Query text may contain values; slow-query logs redact parameters.
- Backups and file copies are the user's responsibility in Phase 7; `nyxo db backup` is a later convenience.

### 4.7 Async and web integration

The database API is synchronous in Phase 7. Async web handlers must offload blocking calls:

```python
users = await web.to_thread(db.query, "SELECT * FROM users")
```

A native async driver is a Phase 9 item. The specification does not pretend that a synchronous call is non-blocking.

### 4.8 Phase 7 acceptance

1. SQLite CRUD, transactions, nested savepoints, rollback, and busy-timeout tests pass.
2. Migration apply/rollback/checksum tests pass, including concurrent migrators (one wins, the other reports clearly).
3. Injection attempts through parameters and identifiers are blocked or safely quoted; fuzz tests cover SQL construction.
4. Web example uses the database through the documented API and offloads blocking calls in async handlers.
5. `@database` lifecycle closes handles on exit and is idempotent.
6. No destructive migration without explicit opt-in.

## 5. `@async`

### 5.1 Semantics

`@async` marks a **synchronous** function whose body runs on the runtime's bounded worker pool. Calling it returns an awaitable; the body starts only when awaited or scheduled, matching coroutine laziness.

```python
@async
def hash_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

async def main():
    digest = await hash_file("data.bin")
```

Thus:

- `@async def f(): ...` is not `async def`; it is an offload wrapper.
- `@async` MUST be the sole decorator on the function. Combining it with other decorators is `NYX6402`; compose explicitly inside the body or at the call site instead.
- The body must be synchronous. Applying `@async` to `async def`, a generator, or a class raises `DirectiveError` (`NYX6401`).
- There is no statement form. Use `await f(...)` inside async code, or `async_.run(f(...))` from synchronous code.
- Calling `f()` creates an awaitable and does not start work. Awaiting twice raises `RuntimeError`; unawaited coroutine warnings are emitted like Python's.

### 5.2 Cancellation and context

- Cancellation before start prevents execution. Cancellation during execution marks the result as cancelled; the worker thread cannot be forcibly interrupted, so the body may keep running. Side effects may therefore occur after cancellation; callers must make offloaded work idempotent or cooperate through explicit cancellation checks.
- `contextvars.ContextVar` values are captured at call time and propagated into the worker.
- Exceptions propagate to the awaiter with the original traceback plus a worker-pool frame.
- The pool size defaults to `min(32, cpu_count + 4)`, with a bounded queue. Saturation applies backpressure to the submitting coroutine; it does not block the event loop.

### 5.3 Why not make all blocking calls async automatically

Automatic green-threading changes observable interleaving and can deadlock libraries that assume thread affinity. NYXO does not silently move code off the event loop. The compiler warns about known blocking calls in `async def`; `@async` is the explicit offload.

### 5.4 Phase 7 acceptance

1. Lazy start, single-await, exception propagation, and contextvar propagation are tested.
2. Cancellation tests document that running work may continue and ensure results are discarded safely.
3. Pool saturation does not block the event loop; backpressure is measured.
4. `@async` on invalid targets fails with `NYX6401`.

## 6. `@parallel`

### 6.1 Semantics

`@parallel` is a **checked safety marker** on a function. It does not make ordinary calls concurrent. Actual parallelism is requested through the `parallel` APIs:

```python
@parallel
def normalize(text):
    return text.strip().lower()

results = parallel.map(normalize, documents)
total = parallel.reduce(add, numbers)
```

The marker asserts that the function is race-free; the compiler verifies it and emits a certificate. If the proof fails, compilation fails with `NYX6501`, naming the effect or shared access that prevented certification. A function that cannot be certified cannot be used with `parallel.map`.

A race-free function:

1. does not write to globals, nonlocals, or objects reachable from its closure;
2. does not perform I/O, network, database, display, or device access;
3. does not read clocks, randomness, process IDs, or other nondeterministic sources;
4. calls only other certified race-free functions or pure built-ins;
5. does not raise nondeterministic exceptions based on shared state;
6. returns values that are serializable by the selected backend (or are native-safe for the native backend).

Reading immutable captured values is allowed. Mutating a locally constructed object is allowed. Mutating an argument is rejected unless ownership analysis proves the argument is uniquely owned by that iteration, which v1 does not attempt.

### 6.2 APIs

| API | Semantics |
|---|---|
| `parallel.map(fn, iterable, *, workers=None, chunk=1)` | Returns a list in input order; `fn` must be certified race-free |
| `parallel.reduce(fn, iterable, combine, *, initial=...)` | Deterministic tree reduction; `combine` must be associative and race-free; floats are rejected unless the combine is explicitly marked deterministic |

Ordered results mean the returned list's order does not depend on scheduling. Exceptions are collected for all iterations and raised as an `ExceptionGroup` in input order after workers finish; cancellation on first error is best-effort.

### 6.3 Backends

- **Process pool (default):** Python-level functions run in worker processes. Arguments and results are serialized with the runtime's versioned format; unsupported objects raise `ParallelSerializationError` before work starts when possible. Python object identity is not preserved across the boundary.
- **Native threads (later):** used only for functions the compiler has lowered to native code with no shared Python objects, under the certificate. This is an optimization, not a separate user-facing mode.
- Small workloads fall back to sequential execution when the estimated serialization/startup cost exceeds the work; this is reported under `--report=parallel` and does not change results.

### 6.4 Determinism

`parallel.map` result order is deterministic. `parallel.reduce` uses a fixed tree shape independent of worker count. Reduction order can differ from a sequential left fold; therefore `combine` must be associative, and floating-point addition is not accepted silently. A user who wants a specific float order uses `map` and sums sequentially.

### 6.5 Phase 7 acceptance

1. Race-free certification rejects global writes, I/O, time/random, and uncertified calls with precise diagnostics.
2. `map` results match sequential results under randomized scheduling, including exception aggregation order.
3. Worker processes have no shared Python state; serialization failures are explicit.
4. Native thread backend, when added, preserves the same semantics and is tested against the process backend.
5. Worker resource limits and sandbox capability restrictions are tested.

## 7. `@async` keyword note (normative parse rule)

Because `async` is a Python keyword, `@async` is not a valid Python decorator and cannot be parsed as a name. In `nyxo` dialect, the parser recognizes `@` immediately followed by the `async` keyword token, followed by NEWLINE, as the async directive. It is valid only before a synchronous `def` in v1.0. In `python` dialect, the same text remains a `SyntaxError`. This is the one directive whose spelling cannot be shadowed; the keyword exception is deliberate and documented.

## 8. `@ui`

### 8.1 Purpose

A desktop user interface built into the language: declarative widgets, a single UI thread, native rendering, and no web/JS runtime.

### 8.2 Form

```python
@ui
def counter():
    count = ui.state(0)

    def increment():
        count.set(count.get() + 1)

    return ui.Column([
        ui.Text(f"Count: {count.get()}"),
        ui.Button("Increment", on_click=increment),
    ])

ui.run(counter, title="Counter")
```

`@ui` marks a function returning a widget tree. `nyxo run app.nyx` mounts it when it is the entry UI; `ui.run` mounts explicitly. The function must be called on the UI thread by the runtime. `@ui` does not make a function runnable from arbitrary threads.

### 8.3 Model

- **State:** `ui.state(initial)` returns a signal with `get`, `set`, and subscription. Setting state schedules a re-render; it does not synchronously redraw.
- **Events:** callbacks run on the UI thread. Async callbacks are scheduled as tasks; blocking work must be offloaded explicitly (`@async` or `ui.to_thread`).
- **Layout:** `Row`, `Column`, `Stack`, `Scroll`, `Spacer`, padding/size constraints. Layout is deterministic and responsive to window resizing.
- **Widgets (Phase 7 MVP):** `Text`, `Button`, `TextInput`, `Checkbox`, `Progress`, `Image`, `Spinner`, `ListView` (later), `Select` (later).
- **Theming:** dark/light/system, font scaling, high contrast. Colors are semantic tokens, not hard-coded.
- **Accessibility:** every interactive widget accepts a label/name; keyboard focus order is defined; screen-reader exposure via AccessKit is a Phase 9 gate. The UI is not considered complete without it.
- **Lifecycle:** closing the window ends `ui.run`; cleanup callbacks run in reverse registration order. A second `ui.run` is an error.

### 8.4 Threading and errors

- Only the UI thread may call widget/state mutation APIs. Cross-thread calls are routed through `ui.invoke`.
- An exception in a callback is logged, reported to the display/terminal, and does not crash the process by default. Development mode shows an error banner; production logs and keeps the window alive unless `fatal_errors=true`.
- Blocking the UI thread for more than 100 ms triggers a development warning.
- Images are decoded with size limits; remote URLs require explicit opt-in and are never loaded automatically.

### 8.5 Phase 7 acceptance

1. Counter, form/validation, and scrollable list examples work on all three desktop targets.
2. State updates re-render in the documented order; event callbacks run on the UI thread.
3. Keyboard navigation and labels exist for every MVP widget; accessibility audit is scheduled, not claimed.
4. Headless/CI tests use a virtual surface and cover layout and event dispatch.
5. No HTML/JS injection surface exists.

## 9. `@gpu`

### 9.1 Scope and status

`@gpu` is a Phase 9 feature, not a Phase 7 one. The AI engine's GPU support in Phase 8 uses the PyTorch sidecar, not this directive. Keeping the two separate avoids promising a general GPU compiler before the array runtime exists.

### 9.2 Semantics

```python
from nyxo import gpu

@gpu
def affine(x: gpu.Array, scale: float, bias: float) -> gpu.Array:
    return x * scale + bias
```

- `gpu.Array` is a typed, dense array (initially `f32` and `f64`, 1–2 dimensions). Python lists/NumPy-like objects are copied in explicitly unless a zero-copy interop is documented.
- The compiler recognizes supported elementwise, reduction, and matrix operations. Unsupported Python constructs inside a `@gpu` function are a compile-time error (`NYX6601`), not a silent CPU execution.
- Modes: `auto` (GPU if available, otherwise CPU with a warning), `require` (`DeviceUnavailableError`), `off` (CPU).
- Device transfers are explicit in the API profile: `gpu.to_device`, `gpu.to_host`, or documented implicit copies with timing in the report. No hidden copies in a loop are allowed.
- Floating-point behavior follows the selected dtype. f32 results are not silently compared to f64 Python floats; conversions are explicit.
- Determinism: reduction order is fixed for a given device/backend or reported as nondeterministic. `gpu.require_deterministic()` rejects nondeterministic algorithms.
- Backends: CUDA on NVIDIA, Metal on macOS, Vulkan/wgpu where viable; CPU fallback is the reference implementation. The first release may support one backend and declares the matrix.

### 9.3 Phase 9 acceptance

1. Elementwise and matrix operations match the CPU reference within declared tolerances across devices.
2. Unsupported constructs fail at compile time; no silent fallback.
3. Device loss, OOM, and driver errors are catchable and do not corrupt host state.
4. Determinism mode passes; nondeterministic operations are labeled.
5. Benchmarks report transfer and kernel time separately.

## 10. `@test`

### 10.1 Semantics

`@test` registers a function with the test runner. Test functions take no required parameters unless parametrized. Sync and async tests are supported.

```python
@test
def test_addition():
    assert 1 + 1 == 2

@test.parametrize("x,expected", [(1, 1), (2, 4), (3, 9)])
def test_square(x, expected):
    assert x * x == expected

@test
async def test_async_fetch():
    assert await fetch_value() == 42
```

- `@test.skip(reason=...)`, `@test.expected(exception)`, and `@test.timeout(seconds=...)` are part of the initial runner.
- Test discovery uses file naming (`test_*.nyx`, `*_test.nyx`) and explicit paths. Importing a test module is not enough; the runner owns collection.
- Tests run in the same process by default, in file order, with a fresh temporary directory per test. Process isolation is available (`--isolate`) for tests that mutate module state or global runtime settings.
- Assertions are rewritten in test modules to report subexpression values. `-O` does not disable assertions in tests; the test runner compiles them with assertion support even when `__debug__` is false. This is a deliberate divergence from Python's `-O` for test code and is documented.
- Failures produce a readable diff for common containers and a source span. Output supports JSON for CI.
- Fixtures are Phase 9. Phase 7 tests use setup/teardown functions or context managers explicitly; no hidden fixture magic.

### 10.2 Phase 7 acceptance

1. Discovery, sync/async tests, parametrization, skip, expected exception, timeout, and isolation work.
2. Assertion output shows values without requiring user-written messages.
3. Exit codes and JSON output are stable.
4. Tests can fail on timeouts without hanging the runner.

## 11. `@speed`

### 11.1 Semantics

`@speed` requests aggressive optimization for a function. It is a **performance hint with an audit trail**, not a semantic mode and not a guarantee.

```python
@speed
def spectral_norm(n):
    ...
```

- The compiler attempts inlining, unboxing, loop optimization, escape analysis, and specialization where legal.
- It MUST preserve observable behavior, including exceptions, identity, finalization, tracing, and threading semantics.
- If a requested optimization cannot be applied, the build report lists the function, the missed optimization, and the reason. `--require-speed` turns such warnings into build errors.
- `@speed` does not relax effects, enable unsafe math, ignore Python semantics, or disable guards. There is no "fast but different" mode.
- The directive is recognized as the built-in object. If a program shadows `speed` with its own decorator, the user's object wins and no compiler request is made.

### 11.2 Reporting

`nyxo build --report=optimizations` emits machine-readable remarks and a human summary: functions requested, functions optimized, inlining decisions, deopt sites, and missed requests. Benchmarks can correlate requests with measured changes, but the directive itself makes no speed claim.

### 11.3 Phase 4/7 acceptance

1. `@speed` on a provably optimizable function yields measurable improvement over the same build without it.
2. `@speed` on a function that cannot be optimized still produces correct results and an explanatory remark.
3. Optimized and unoptimized outputs match across the conformance suite.
4. `--require-speed` fails the build when a request is unmet.

## 12. `.py` equivalents

| NYXO form | `.py` equivalent | Notes |
|---|---|---|
| `@display` | `from nyxo.display import display` + `with display.capture():` | Window modes/config honored; no statement decorator |
| `@web` | `from nyxo.web import web` | Ordinary decorator registration; no auto-serve on import |
| `@database` | `from nyxo.database import database` + `db = database(connect(...))` | No assignment-decorator syntax |
| `@async` | `from nyxo.async_ import async_` | Identifier `async_` because `async` is a keyword |
| `@parallel` | No safe equivalent | Certification requires `.nyx` compile-time analysis |
| `@ui` | `from nyxo.ui import ui` + `ui.run(main)` | Decorator is optional metadata |
| `@gpu` | `from nyxo.gpu import gpu` + explicit array API | No compile-time kernel selection in `.py` initially |
| `@test` | `from nyxo.test import test` | Test runner required for discovery/rewrites |
| `@speed` | No equivalent | Compiler request only; no runtime meaning |

## 13. Cross-feature integration rules

1. **Display + web:** web handlers must not write to a display window by default; route logs through `logging`/structured output. A `@display` inside a server handler is allowed but groups output per request and warns under multi-worker mode.
2. **Database + web:** blocking DB calls must be offloaded in async handlers; sync handlers already run in the executor. A shared connection is never passed across threads.
3. **UI + async:** UI callbacks that await offload work; they do not block the UI thread.
4. **AI + display:** training progress uses display when available and structured logs otherwise; checkpoints and metrics are files, not UI state.
5. **`@parallel` + database/web/display:** rejected. Race-free certification forbids I/O and shared mutable services by construction.
6. **Test + web/database:** the test runner provides ephemeral ports, temporary databases, and a test client; tests must not depend on developer machine state.

## 14. Feature phase map

| Feature | Specified | First implementation | Hardening |
|---|---|---|---|
| `@speed` | Phase 0 | Phase 4 | Phase 7+ |
| `@test` | Phase 0 | Phase 7 | Phase 9 |
| `@display` | Phase 0 | Phase 7 | Phase 9 |
| `@web` | Phase 0 | Phase 7 | Phase 9–10 |
| `@database` | Phase 0 | Phase 7 (SQLite) | Postgres Phase 9 |
| `@async` | Phase 0 | Phase 7 | Phase 9 |
| `@parallel` | Phase 0 | Phase 7 (process backend) | Native backend Phase 9 |
| `@ui` | Phase 0 | Phase 7 (MVP) | Accessibility/Phase 9 |
| `@gpu` | Phase 0 | Phase 9 | Phase 10 |
| AI engine | Phase 0 | Phase 8 | Phase 10 |

## 15. Known limitations to state in the documentation

1. `@web` is not a drop-in FastAPI/Flask replacement; middleware, auth, and test-client APIs are NYXO-specific.
2. `@database` is not a full ORM in Phase 7; migrations and typed rows are the core.
3. `@parallel` certifies purity conservatively; many functions that are logically safe will be rejected until the analysis improves. That is preferable to a race.
4. `@display` captures Python-level stdout, not raw native file-descriptor writes.
5. `@ui` is desktop-only and has a limited widget set in its first release.
6. `@gpu` is not required for AI training; the AI sidecar has its own accelerator path.
7. `@speed` cannot make arbitrary dynamic Python fast; it reports what it cannot do.

