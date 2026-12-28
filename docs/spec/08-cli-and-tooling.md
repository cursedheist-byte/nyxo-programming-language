# 08 — CLI, tooling, packages, and editor integration

> **Status:** Phase 0 design, with 0.1.0 implementation notes. The 0.1.0 CLI implements `run` (with tier flags), `profile` (tier/JIT statistics), `check`, `build` (directory/file check plus the typed-SSA native `--aot` route, which compiles all 18 canonical benchmark suites within its static subset), `fmt`, `test`, `repl`, `version` and `help`; Omniversal P11 additionally implements `new`, `doctor`, `deploy` and `verify` (section 21, ADR-0022). The other commands and flags below remain the Phase 9 design unless marked implemented. See sections 3.1, 3.2, 4.1 and 21 for the exact 0.1.0 surface.
> **Goal:** the familiar `python file.py` gesture, with first-class build/test/package/debug workflows and no hidden magic.

## 1. Invocation model

```text
nyxo main.py                 # run a script (Python-compatible invocation)
nyxo main.nyx                # run a NYXO script
nyxo run main.py             # explicit form
nyxo -m package.module       # run a module
nyxo -c "print('hi')"        # run a command
nyxo -                       # run from stdin
nyxo --help
nyxo --version
```

The first non-option argument is treated as a script path unless it is a known subcommand. A file literally named `build` can be run as `nyxo ./build`; subcommands take precedence only in the first position. This matches Python's convenience without making scripts unlaunchable.

### 1.1 Python-compatible runtime flags

| Flag | Behavior |
|---|---|
| `-O` | Set `__debug__ = False`; strip assertions in user code |
| `-OO` | `-O`, and strip docstrings |
| `-B` | Do not write the NYXO module cache |
| `-u` | Unbuffered stdout/stderr (line-buffered where possible) |
| `-I` | Isolated mode: ignore `PYTHON*`/`NYXO*` environment except explicitly documented ones, do not add user config |
| `-E` | Ignore `PYTHON*` environment variables |
| `-s` | Accepted; NYXO never adds a user site directory, so this is a documented no-op with a debug-note |
| `-W action:category:module` | Warning filter; basic Python-compatible semantics |
| `-X key[=value]` | Only documented keys; unknown keys are an error, not silently ignored |

Unsupported Python flags fail with a clear message rather than being ignored. `-O` controls Python's `__debug__`; it does **not** select compiler optimization. Compiler optimization uses `--opt=0..3` so the two concepts cannot be confused.

`sys.argv[0]`: script path for a script, `-c` for `-c`, and the module's file path for `-m`, matching Python. `sys.path[0]`: script directory for a script, current directory for `-c`/`-m`. `__main__` setup follows Python, including `__spec__ = None` for a script and package context for `-m`.

### 1.2 Environment

NYXO reads `NYXO_*` variables for its own configuration. From the Python environment it honors only a documented minimum:

| Variable | Support |
|---|---|
| `PYTHONPATH` | Dynamic `.py` profile only, unless `--python-path` is explicitly enabled for a native project |
| `PYTHONHASHSEED` | Honored for string/bytes hash randomization in both profiles; unset means per-process random seed |
| `PYTHONWARNINGS` | Parsed as a warning filter, like `-W` |
| `PYTHONDONTWRITEBYTECODE` | No effect; NYXO does not write `.pyc` |
| `PYTHONHOME`, `PYTHONSTARTUP`, `PYTHONUSERSITE` | Not supported; ignored with a warning in Dynamic profile, error in `-I` if explicitly set |

`NYXOPATH` adds package/source roots. `NYXO_HOME` relocates the per-user cache/config. `NYXO_OFFLINE=1` forbids network access for package and AI operations.

## 2. Command map

| Command | Purpose | Phase |
|---|---|---|
| `nyxo run FILE` | Execute a program | 1 |
| `nyxo profile FILE` | Run a program and print tier/JIT profile statistics on stderr (0.1.0) | 1/9 |
| `nyxo build FILE` | AOT compile a native executable | 3 |
| `nyxo dev FILE` | Watch/rebuild/restart; web development | 7 |
| `nyxo train FILE` | AI-oriented run with run management | 8 |
| `nyxo test [PATHS]` | Run tests | 7 |
| `nyxo check [PATHS]` | Parse/resolve/analyze without executing | 1/4 |
| `nyxo fmt [PATHS]` | Deterministic formatter | 2 |
| `nyxo doc [PATHS]` | Generate API documentation | 9 |
| `nyxo bench [SUITE]` | Run benchmark suite | 9 |
| `nyxo repl` | Interactive shell | 2 |
| `nyxo add/remove/install/lock/update` | Package management | 9 |
| `nyxo publish` | Publish an NYXO package | 9+ (registry dependent) |
| `nyxo db init/migrate/status/rollback/check` | Database migrations | 7 |
| `nyxo ai doctor/env/datasets/runs/resume` | AI environment and run management | 8 |
| `nyxo lsp` | Language server over stdio | 9 |
| `nyxo dap` | Debug adapter over stdio | 9 |
| `nyxo doctor` | Diagnose installation/project problems | 9 |
| `nyxo compat` | Run the conformance harness/report | 10 |
| `nyxo version` | Version/build information | 1 |

## 3. `nyxo run`

```text
nyxo run [OPTIONS] FILE [ARGS...]
nyxo run [OPTIONS] -m MODULE [ARGS...]
nyxo run [OPTIONS] -c CODE [ARGS...]
```

- Recognizes `.py` (Python dialect) and `.nyx` (NYXO dialect). A file with an unknown extension requires `--dialect=python|nyxo`; it is not guessed from content.
- `--` ends NYXO options; everything after is passed to the program. Arguments are not re-parsed by NYXO.
- Planned options (Phase 0 design, not implemented in 0.1.0): `--opt=0..3`, `--jit=auto|off|baseline`, `--profile`, `--pgo=FILE`, `--sandbox`, `--allow=CAPABILITY`, `--no-cache`, `--color=auto|always|never`, `--log-level`, `--json-errors`.
- Exit behavior is Python-compatible for user programs: `SystemExit(n)` exits with `n`; an uncaught exception exits 1; `KeyboardInterrupt` exits 130; a signal terminates by signal where the OS allows.
- Startup diagnostics go to stderr, never stdout, so program output remains pipeable.

### 3.1 `nyxo run` implemented in 0.1.0

```text
nyxo run [--tier N | --tier=N] [--no-jit] FILE
```

| Flag | Behavior |
|---|---|
| `--tier 0` / `--tier=0` | Tier 0 only: the original tree-walking interpreter (semantic reference and fallback). |
| `--tier 1` | Tier 1: bytecode compiler, verifier and stack VM with slot frames and guarded top-level loop promotion; no integer feedback specialization or JIT. |
| `--tier 2` | Tier 1 plus Tier 2 integer feedback specialization (`BinaryInt`/`CompareInt`); JIT disabled. |
| `--tier 3` | Default: Tier 1 + Tier 2 + Tier 3 native x86-64 JIT for hot pure-integer functions/regions (`while`, `for i in range(...)`, `break`/`continue`, nested loops, `if`/`ifexp`, integer arithmetic/comparisons, assignments/augassign, `return`, direct self-recursion), with per-call integer/range guards, bailout to the VM, cooldown/re-profile, W^X executable memory and a bounded code cache (default 8 MiB). |
| `--no-jit` | Same effect as `--tier 2` (disables Tier 3). |

- `--tier` is applied to the whole process before the file runs; the CLI accepts
  only `0`, `1`, `2` or `3` and exits with usage error 2 otherwise.
- `--help` currently documents `run`, `profile`, `check`, `build`, `fmt`,
  `test`, `repl` and `version`; `--version` prints
  `nyxo 0.1.0 (tiered: interpreter, bytecode VM, specialization, native JIT)`.
- Not yet implemented from the Phase 0 design: `-m`, `-c`, stdin `-`, Python
  runtime flags (`-O`, `-B`, `-u`, `-I`, ...), `--opt`, `--jit`, sampling CPU
  profiling/`--pgo`, sandbox/capability flags, `--color`, `--json-errors`.
  Unknown options are rejected with `error[NYX0001]`, not silently ignored.
- `nyxo profile` (Section 3.2) reports tier/JIT statistics; it is not a
  sampling CPU profiler.
- See `docs/performance/ARCHITECTURE_AUDIT.md` and
  `docs/adr/0009-tiered-execution-implementation.md` for what each tier does
  and its limits. Tier 3 is an incomplete general JIT: no floats, strings,
  BigInt, containers, classes, exceptions, cross-function calls, OSR or PGO;
  Windows x86-64 ABI only.

### 3.2 `nyxo profile` implemented in 0.1.0

```text
nyxo profile [--tier N | --tier=N] [--no-jit] [--json] [--cache-limit N] FILE
```

- Runs the file at the selected tier (default 3), resets JIT statistics before
  the run, leaves the program's stdout unchanged, and writes the profile to
  **stderr**.
- `--json` prints one JSON object instead of text:
  `{"tier":3,"jit":{"enabled":true,"compiled":…,"compile_failures":…,
  "executions":…,"bailouts":…,"cooldowns":…,"recursion_errors":…,
  "evictions":…,"cache_bytes":…,"cache_entries":…,"cache_limit":…,
  "functions":[{"name":…,"code_bytes":…,"executions":…,"bailouts":…,
  "cooldowns":…}]}}`.
- Text mode prints a summary line
  `profile: tier=<0-3> jit=<on|off> compiled=… compile_failures=… executions=…
  bailouts=… cooldowns=… recursion_errors=… evictions=… cache_entries=…
  cache_bytes=… cache_limit=…` followed by one
  `profile: fn <name> code_bytes=… executions=… bailouts=… cooldowns=…` line
  per tracked JIT function. For example:
  `profile: tier=3 jit=on compiled=1 compile_failures=0 executions=38
  bailouts=0 cooldowns=0 recursion_errors=0 evictions=0 cache_entries=1
  cache_bytes=4096 cache_limit=8388608`.
- `--tier` accepts only `0`, `1`, `2` or `3`; `--cache-limit N` sets the
  per-process JIT code-cache byte budget and requires `N >= 4096`; bad values,
  unknown options, missing files and extra arguments exit with usage code 2 and
  an `error[NYX0001]` message.
- The profile reports per-function JIT counters, not per-line CPU samples, and
  functions outside the pure-integer JIT subset never appear as compiled.

## 4. `nyxo build`

```text
nyxo build main.nyx --release --out dist/app
```

| Option | Behavior |
|---|---|
| `--release` | Tier 2 optimization, stripped debug info by default |
| `--opt=0..3` | Explicit optimization level; conflicts with `--release` resolved by error, not precedence |
| `--debug` | Include DWARF/PDB debug info and runtime checks |
| `--debuginfo=full\|line\|none` | Debug information detail |
| `--target TRIPLE` | Host-supported target only in v1.0; cross-compilation is not supported |
| `--out PATH` | Output file/directory |
| `--name NAME` | Artifact name |
| `--onefile` | Single executable embedding runtime and stdlib subset |
| `--aot=auto\|strict` | `strict` rejects unresolved dynamic imports at build time |
| `--locked` | Require `nyxo.lock` and fail if it would change |
| `--offline` | No network; fail if dependencies are missing |
| `--reproducible` | Enforce deterministic output and reject non-reproducible inputs |
| `--strip` | Strip non-essential symbols (not Python source lines unless debug info is off) |
| `--jobs N` | Parallel codegen; deterministic output regardless |

Artifacts: standalone executable by default; `--emit=dir` produces an executable plus runtime resources. Static libraries and embedding APIs are a later feature; they are not promised in v1.0.

Supported build hosts/targets initially: Windows 10+ x86_64, Linux glibc 2.35+ x86_64, macOS 12+ x86_64/arm64. Each target is built on its own runner. Building for a different OS from Windows is not supported and says so.

### 4.1 `nyxo build` implemented in 0.1.0

```text
nyxo build PATH                      # check every .nyx/.py file under PATH (or one file)
nyxo build --aot FILE [-o OUT]       # compile the supported static subset to a standalone native executable
nyxo build --aot FILE --output OUT
```

- Without `--aot`, `nyxo build PATH` is the original project check pass: it
  parses every `.nyx`/`.py` file under the path (or the single file) and reports
  diagnostics; it does not produce a binary.
- With `--aot`, the source goes through the typed-SSA native compiler in
  `crates/nyx_runtime/src/native/`: AST → typed SSA IR with line-numbered
  errors → constraint type inference → optimisation/range/representation passes
  → C code generation with an embedded runtime → host C compiler selected by
  `NYXO_CC` (or `x86_64-w64-mingw32-clang`/`clang`/`gcc`/`cc` on `PATH`). C
  compiler flags are `-O3 -DNDEBUG -march=native -flto -static -std=gnu11 -w
  ... -lm`. The output is a standalone static native executable with no
  interpreter or VM linked. The default output is derived from the input file
  name; `-o/--output` selects the path. Compilation time is separate from
  program run time (the benchmark runner records it in `environment.json` /
  `aot_info.json`: 1.034–1.936 s per canonical suite on the reference machine,
  sum 23.008 s for all 18).
- **Supported subset:** module-level functions (including recursion), classes
  with fields/methods (no inheritance/decorators), lists/dicts/sets/tuples
  (tuples lowered as generic lists), strings and common string methods,
  integer (arbitrary precision via `NxInt`/BigInt promotion) / float / bool /
  `None` arithmetic and control flow, bitwise operators, comparisons
  `and`/`or`, conditional expressions, `if`/`elif`/`else`, `while`, `for`
  over ranges/lists/strings/dicts/sets with `break`/`continue`, assignment and
  augmented assignment, `return`, `pass`, `print(...)`, explicit `raise`
  lowered to a runtime panic where supported, file `open/write/read/close/
  flush/readline` plus `os.remove`, and `time.perf_counter/monotonic/time`.
  All 18 canonical benchmark suites compile and pass checksums; see
  `benchmarks/results/build/aot_info.json`.
- **Rejected constructs:** `while/else`, `for/else`, comprehensions, generator
  expressions/generators, lambdas, closures/nested definitions, first-class
  function/class values, slices, starred expressions/keyword arguments,
  dict/set unpacking, default parameters, `*args`/`**kwargs`,
  `try/except/finally`, `async`/`await`/`yield`, `with`, `del` other than
  `del container[key]`, imports other than the supported `time`/`os.remove`
  forms, `bytes`, complex numbers, `Ellipsis`, matrix multiplication `@`,
  inheritance/decorators and other unsupported constructs fail at compile time
  with a line-numbered `error[NYX0001]` diagnostic such as
  `error[NYX0001]: line 3: nested function definitions are not supported by
  native AOT`. It is not a whole-language AOT compiler and does not embed the
  interpreter; there is no per-function compiled-vs-helper summary report.
- **Known AOT semantic limits:** bump-arena allocation never frees (no
  refcount/GC); dict iteration follows open-address table order rather than
  Python insertion order; runtime errors abort via `nx_panic` instead of
  exception unwinding; `float <-> huge int` conversions follow C double
  semantics where Python raises `OverflowError`; only the reciprocal-AP loop
  helper uses AVX1 (guarded by `#if defined(__AVX__)`, scalar fallback) with
  no fast-math. Full details are in
  `docs/adr/0010-native-compiler-backend.md` and
  `benchmarks/NYXO_PERFORMANCE_REPORT.md` §4.5.
- Other Phase 0 build options (`--release`, `--opt`, `--debug`, `--target`,
  `--onefile`, `--aot=auto|strict`, `--locked`, `--offline`, `--reproducible`,
  `--strip`, `--jobs`, `--emit`) are not implemented in 0.1.0 and are rejected
  as unknown options.

## 5. `nyxo dev`

```text
nyxo dev main.nyx --port 8000
```

- Watches the project's source roots and `nyxo.toml`; debounces changes (default 200 ms); rebuilds and restarts the process. In-flight requests are dropped on restart; this is development-only behavior and is documented.
- For a program with `@web` routes, serves automatically and prints the URL. Reload is a process restart, not an in-place module patch; this avoids stale state and half-applied changes.
- For `@ui`, restarts the window; UI state is not hot-reloaded in v1.0.
- Compile errors appear in the terminal and, for web/UI, in a development error page. The previous process is not restarted with broken code.
- Flags: `--host`, `--port`, `--no-reload`, `--open`, `--workers`, `--log-level`. Reload watches only files inside the project root and explicit `NYXOPATH` roots; it does not watch the whole filesystem.

## 6. `nyxo test`

```text
nyxo test tests/ -k user --fail-fast --json
```

- Discovery follows the `@test` rules in [06](06-builtins.md#10-test): `test_*.nyx` and `*_test.nyx` under the given paths. `.py` tests are a Phase 9 extension.
- Options: `-k EXPR` (substring match on test id), `--fail-fast`, `--isolate`, `--timeout SECONDS`, `--json`, `--verbose`, `--no-color`, `--seed`.
- Exit 0 when all selected tests pass, 4 when any fail, 2 for usage/discovery errors, 1 for a compiler error in a test module.
- Test output is captured and shown only on failure; interactive tests can request no-capture in Phase 9. The runner never hangs indefinitely: a global timeout is enforced, and per-test timeouts are available.
- Assertion rewriting is enabled for test modules regardless of `-O` (documented divergence for test code).

## 7. `nyxo check`

```text
nyxo check src/ --strict --json
```

Runs the front end, resolver, semantic analysis, type/effect checks, directive validation, and capability audit without executing user code. `--strict` enables the strictest type checks; it still does not change runtime semantics. Exit 1 on diagnostics, 0 when clean, 2 on bad invocation.

`--json` emits stable diagnostic objects (code, severity, message, spans, notes, fixes). `--explain CODE` prints the long-form explanation locally; no network is required.

## 8. `nyxo fmt`

```text
nyxo fmt src/ --check --diff
```

- Deterministic and idempotent: formatting formatted code again changes nothing.
- AST-preserving: formatting never changes semantics. A formatter bug that changes the AST is a release blocker.
- Preserves comments, blank-line structure within limits, string contents, and magic trailing commas.
- Default line length 100 (configurable); 4-space indentation; no tabs in output; final newline; LF line endings by default.
- Supports `.py` and `.nyx`; does not sort imports in v1.0 (a separate, opt-in action later).
- `--check` exits 1 if changes are needed; `--diff` prints a unified diff; `--stdin` works for editor integration.

## 9. `nyxo doc`

Extracts public modules, classes, functions, signatures, docstrings, and cross-references into Markdown and a static HTML site. It does not execute user modules. Optional `--serve` serves the generated site on localhost. OpenAPI docs are generated by `@web`, not by this command. Full Sphinx compatibility is not promised.

## 10. `nyxo bench`

Runs the benchmark suite or a user benchmark module, records a machine manifest, and writes raw JSON plus a summary. It refuses cross-machine comparisons unless the manifest matches. See [09 — Performance and benchmarks](09-performance-and-benchmarks.md).

## 11. `nyxo repl`

Line-edited, multiline-aware REPL with history, completion from the compiler front end, and `_` for the last result. It uses the same parser as files; incomplete input prompts for continuation. `Ctrl-D` exits. It is not a notebook and does not promise IPython compatibility. History is stored under the user cache, never in the project.

## 12. Package management

### 12.1 Manifest

```toml
[project]
name = "example"
version = "0.1.0"
description = "Example project"
requires-nyxo = ">=0.1,<0.2"
license = "Apache-2.0"
entry = "main.nyx"

[dependencies]
requests = "2.32.3"                 # PyPI package, pure-Python wheel
mylib = { nyxo = "1.2.0" }          # NYXO package

[dev-dependencies]
pytest-like = { nyxo = "0.3.0" }

[tool.nyxo]
opt = 2
dialect = "nyxo"

[web]
host = "127.0.0.1"
port = 8000

[database]
url = "sqlite:///app.db"

[display]
mode = "auto"

[ai]
device = "auto"
```

Unknown keys are errors, not ignored. A plain version string means PyPI; NYXO packages are explicit. This removes the dependency-confusion ambiguity.

### 12.2 Interoperability policy

Python compatibility requires consuming Python packages, but NYXO is not a CPython wrapper. Phase 9 supports:

- **PyPI pure-Python wheels** (`py3-none-any` and compatible tags), installed with hash verification;
- **NYXO packages** served by an NYXO registry or a local path;
- **no `setup.py` execution and no source builds**, because arbitrary build backends run code and are not reproducible;
- **no native CPython extension wheels** in Phase 9. They require the C ABI bridge planned for Phase 10, and the CLI says so before failing.

This is a real limitation: many popular packages depend on native wheels. It is documented rather than hidden. A CPython process fallback is not used because it would undermine the language's runtime guarantees, though a separately installed CPython is still used for the AI sidecar.

### 12.3 Lockfile and installs

- `nyxo.lock` is deterministic TOML: resolved versions, sources, hashes, markers, and dependency edges, plus a content hash of the manifest's relevant inputs.
- Resolution prefers the highest compatible version and backtracks on conflicts. It implements PEP 440 versions and the common subset of PEP 508 markers needed for pure-Python wheels; unsupported markers are an error, not an ignored constraint.
- Packages install into the project's `.nyxo/packages/` content-addressed store, plus a metadata index. There is no global site-packages mutation.
- Lockfiles are required for builds by default; `--locked` makes a mismatch fatal. `nyxo install --offline` works from the cache.
- Every artifact is hash-checked at install and load. Registry signatures are verified when configured; unsigned packages are allowed only from an explicitly trusted local index.
- `nyxo add NAME[@VERSION]`, `nyxo remove NAME`, `nyxo install`, `nyxo lock`, `nyxo update [NAME]`, `nyxo tree`, `nyxo why NAME`. `update` is explicit; normal installs do not silently upgrade.

### 12.4 Publishing

`nyxo publish` packages source, manifest, license, README, and tests metadata, then uploads to a configured registry over HTTPS with a token from the environment or credential store. The public registry is not operated as part of Phase 0. Until one exists, `publish` requires `--index URL` and works with a self-hosted index; the command never pretends a public service exists. Package names are normalized per PEP 503; NYXO package names are lowercase and may not shadow stdlib modules.

### 12.5 Security

- No arbitrary code execution during resolution or installation; metadata is parsed, not imported.
- Archive extraction rejects absolute paths, `..`, symlinks, device files, and duplicate entries.
- Hashes are mandatory; TLS is verified; credentials are never written to `nyxo.lock` or logs.
- Dependency confusion is mitigated by explicit source syntax and per-index trust configuration.
- `nyxo audit` (Phase 10) checks known-vulnerability feeds when online; offline use is clearly reported as unchecked.

## 13. Database and AI subcommands

```text
nyxo db init
nyxo db migrate [--to VERSION] [--allow-destructive]
nyxo db status
nyxo db rollback --to VERSION
nyxo db check

nyxo ai doctor
nyxo ai env install [--offline BUNDLE]
nyxo ai datasets
nyxo ai runs
nyxo ai resume RUN_ID
```

Database commands read `[database]` configuration and never invent a DSN. AI commands follow [07](07-ai-engine.md); they do not download environments or accept licenses without explicit consent.

## 14. Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | User-code failure or compile/check diagnostics |
| 2 | Command-line usage or configuration error |
| 3 | Internal compiler/runtime error (a bug; report requested) |
| 4 | Test failures |
| 5 | Build/link/toolchain failure |
| 6 | Package/network/registry failure |
| 7 | Capability/permission denied |
| 8 | AI training/provisioning failure |
| 130 | Interrupted by SIGINT (matching Python) |

For `nyxo run`, `SystemExit` overrides these codes, and an uncaught exception is 1. A signal that terminates the process is reported by the shell as a signal, as with Python. Tooling commands use their category codes; they never return 0 on failure to make CI green.

## 15. Configuration

Precedence, highest first:

1. command-line flags;
2. `NYXO_*` environment variables;
3. project `nyxo.toml`;
4. user config (`%APPDATA%\NYXO\config.toml`, `~/.config/nyxo/config.toml`, or `NYXO_HOME`);
5. built-in defaults.

Configuration is parsed strictly; unknown keys and invalid types are errors with the file, line, and key. Secrets are never accepted in project config; use environment variables or a credential store. `nyxo config show --effective` prints the merged result with secrets redacted.

Project layout:

```text
myproject/
  nyxo.toml
  nyxo.lock
  main.nyx
  src/
  tests/
  migrations/
  .nyxo/            # cache, packages, profiles; safe to delete
  dist/             # build output; safe to delete
```

## 16. Diagnostics UX

```text
error[NYX1201]: expected ':' after if condition
  --> main.nyx:12:9
   |
12 |     if ready
   |        ^^^^^ expected ':'
   = help: add ':' at the end of the line
```

- Stable codes, primary/secondary spans, notes, and machine-applicable fixes where safe.
- `--json-errors` for editors and CI; `--color=never` for logs.
- No network lookup is needed to understand an error; `nyxo explain CODE` ships with the binary.
- Compiler crashes print a bug-report template with version, target, source hash, and a minimal reproduction prompt. Source contents are not uploaded.

## 17. LSP and DAP

### 17.1 Language server

`nyxo lsp` speaks LSP over stdio and reuses the compiler front end. Initial capabilities: diagnostics, completion, hover, signature help, go-to-definition, find references, document symbols, rename (safe symbols only), formatting, semantic tokens, inlay hints for inferred types, and code actions for safe fixes. The server never executes project code or imports user modules. It indexes incrementally and reports analysis progress; a full workspace scan is cancellable.

### 17.2 Debug adapter

`nyxo dap` supports launch (not attach in v1.0), source breakpoints, conditional breakpoints, stepping in/over/out, call stacks, locals/globals, watch expressions, and expression evaluation. Debug builds preserve Python-level frames; optimized builds may materialize fewer locals and say so. Evaluation runs user code and is therefore a privileged debugger action; no silent "safe mode" is claimed.

## 18. Installation and updates

Installers: Windows MSI/zip, macOS signed/notarized pkg, Linux tarball plus distro packages where maintainers adopt them. Installation does not require admin for a per-user install and does not modify a system Python. `nyxo doctor` verifies PATH, cache permissions, runtime files, and optional AI sidecar. Self-update is checksum- and signature-verified and is not enabled by default in package-manager installs.

## 19. Phase 9 acceptance criteria

1. On Windows, Linux, and macOS: `nyxo new` (or the documented scaffold), `nyxo run`, `nyxo test`, `nyxo build`, and `nyxo fmt --check` work from a clean install.
2. A pure-Python PyPI dependency installs reproducibly from `nyxo.lock`, works offline from the cache, and fails clearly for a native wheel.
3. Two independent installs from the same lockfile produce identical package trees and lock hashes.
4. `nyxo check --json` and `nyxo fmt` are stable and idempotent; formatter tests prove AST preservation.
5. LSP diagnostics/completion/hover/definition work in VS Code and one other LSP client; DAP stepping works in VS Code.
6. Every documented exit code is covered by a test.
7. `nyxo doctor` finds a deliberately broken PATH/cache/permission setup and proposes a fix.
8. No command writes outside the project, user cache, or explicit output path without consent.
9. Help text and errors are accurate for every command listed as implemented; unimplemented commands say "planned" and exit 2.

## 20. Known limitations

- No native CPython extension wheels in Phase 9; the C ABI bridge is Phase 10.
- No public NYXO registry at Phase 0; publishing requires a configured index.
- No cross-compilation.
- No in-place hot reload for UI/backend state; development restarts the process.
- No full Sphinx/pytest/IPython compatibility; the documented subsets are the contract.
- The formatter and LSP are new code, not forks of existing Python tools; feature parity with Black/Pylance is not claimed.

## 21. Omniversal 0.1.0 additions (`new`, `doctor`, `deploy`, `verify`)

Implemented in `crates/nyx_runtime/src/tooling.rs`, `crates/nyxo_cli/src/main.rs` and documented in [ADR-0022](../adr/0022-cli-project-deploy-and-doctor.md). This is a deliberate, narrow subset; the TOML package manager, lockfile, registry and publishing sections above remain unimplemented design.

```text
nyxo new <dir> [--name NAME]
nyxo doctor [--json] [path]
nyxo deploy <path> [-o DIR | --output DIR] [--name NAME] [--aot]
nyxo verify <dir>
```

- `new` creates `nyxo.json` (format `nyxo.project`, format version 1), `main.nyx`, `tests/basic.nyx` + `.expected`, `README.md` and `.gitignore` in a missing or empty directory. Names are `[a-z0-9][a-z0-9_-]*` (default derived from the directory name).
- `doctor` prints tool/CPU/JIT/OpenCL/CUDA/native-AOT diagnostics; `--json` prints the same compact JSON on stdout. With a path it validates a project (`nyxo.json`) or deployment bundle (`nyxo-deploy.json`); an invalid/unrecognised path exits 1. Absence of a GPU or C compiler is reported, not an error.
- `deploy` writes `app/` payload, `run.cmd`, `run.sh` and `nyxo-deploy.json` (format `nyxo.deploy`, format version 1, per-file bytes + SHA-256, optional `executable`). Project payloads exclude hidden files, top-level `tests/`, `README.md`, `nyxo.json`, `dist/`, `.nyxo/`, `node_modules/`, `target/`, `nyxo-target/`, `__pycache__/`; symlinks are rejected. `--aot` uses the ADR-0010 native backend and fails explicitly (exit 1, empty output directory) if unavailable. Output defaults to `dist/<name>`; a non-empty output directory is refused.
- `verify` checks manifest structure, safe relative paths, duplicate entries, file sizes, SHA-256 checksums, the optional executable entry, entry presence and unlisted extra files under `app/`.
- P13 hardening (ADR-0024): `verify` walks manifest paths with `symlink_metadata` and rejects symlinks at any component (the `app` directory, listed payloads, the optional executable, intermediate directories), requires intermediate components to be directories and listed files to be regular files, and the `app/` scan rejects any unexpected symlink.
- Checksums provide integrity, not authenticity (no signing/key trust). Non-AOT bundles need `nyxo` on `PATH`. Single-file deploys copy only that file. See ADR-0022 and ADR-0024 for tests and limitations.

