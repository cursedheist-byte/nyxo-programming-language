# 02 — Python compatibility contract

> **Status:** Phase 0 draft. The compatibility commitments here are binding on Phases 1–6 and on every release that claims a Python compatibility level.
> **Anchor:** CPython 3.13.x. The exact patch is pinned by the conformance harness and reported with every result.

## 1. What "compatible" means

Syntax compatibility is the easy part. A language can accept Python's grammar and still be incompatible because it evaluates names in a different order, rounds a float differently, finalizes an object at a different time, or exposes a different `sys` module. NYXO therefore defines compatibility in four levels, an explicit observable-behavior contract, and a divergence register with owners.

The governing rule is simple: **the observable behavior of a valid Python program is the specification.** The compiler's convenience, optimization opportunities, and internal representation are not permission to change it.

## 2. Observable behavior

For the purposes of the compatibility suite, observable behavior is:

1. bytes written to stdout and stderr, in order;
2. the process exit status and the type/arguments of an uncaught exception;
3. exception types raised and caught inside the program, including `BaseException` subclasses;
4. the return value and side effects of library calls;
5. files, directories, sockets, and subprocess effects;
6. values returned to an embedding host;
7. the status of synchronization primitives and thread-safe operations as documented by Python;
8. environment-visible metadata explicitly promised below (`sys.version_info`, `__debug__`, and similar).

Not observable for compatibility purposes unless a test explicitly targets it: wall-clock duration, memory addresses, reference counts, allocation sizes, garbage-collection timing, scheduler interleaving, hash values across processes, and the exact text of exception messages or tracebacks. These are L3 details; see §7.

## 3. The semantic surface that must match

The following inventory is the minimum L1 checklist. Each row becomes a labeled conformance suite; no row is considered implemented because the parser accepts its syntax.

| Area | Required behavior |
|---|---|
| Evaluation order | Left-to-right evaluation of expressions, call arguments, assignment targets, decorators, comprehensions, and augmented assignments; short-circuiting of `and`/`or`; conditional expressions; walrus scope |
| Names and scope | LEGB lookup, class-body scope quirks, global/nonlocal semantics, cell variables, comprehension scopes (including the walrus exception), name mangling, `UnboundLocalError` |
| Numbers | Arbitrary-precision `int`, IEEE-754 binary64 `float`, `complex`; `bool` as an `int` subclass; true division; floor division and modulo sign rules; power edge cases; NaN/infinity behavior; conversions and `OverflowError`; correctly rounded float parsing and shortest round-trip `repr` |
| Strings | Unicode code-point semantics, not grapheme clusters; UTF-8/UTF-16/UTF-32 encode/decode errors; raw, bytes, and f-string behavior; `%` formatting; method behavior; no implicit normalization |
| Containers | `list`, `tuple`, `dict`, `set`, `frozenset`; insertion-ordered dictionaries; mutation-during-iteration detection where CPython raises; hashing/equality contracts; slicing; unpacking |
| Functions | Default evaluation once, keyword binding rules (including positional-only and keyword-only), closures, recursion, `*args`/`**kwargs`, annotations evaluated at definition time in 3.13, decorators applied bottom-up |
| Classes | C3 MRO, metaclasses, descriptors, `super()` with the `__class__` cell, `__set_name__`, `__init_subclass__`, slots, properties, class decorators, dataclasses/attrs semantics at library level |
| Exceptions | Exception hierarchy and `except` matching, chaining (`__cause__`/`__context__`), `finally` control flow, exception groups and `except*`, `ExceptionGroup` splitting, `__notes__` |
| `with` | Context-manager protocol, suppression, multiple managers, parenthesized managers, `__exit__` return rules |
| Generators | Lazy start, `yield`, `yield from` delegation, `send`/`throw`/`close`, `StopIteration` values, `GeneratorExit`, finalization |
| Async | Coroutine/await semantics, async iteration and context managers, async comprehensions, cancellation propagation at await points, async generators, `contextvars` |
| Pattern matching | Capture/value patterns, class/mapping/sequence patterns, guards, OR patterns, irrefutable-pattern rules, `match` failure behavior |
| Imports | Module caching, package and namespace-package resolution, relative imports, `__name__`/`__package__`/`__spec__`, circular imports, import lock, `__main__` |
| Runtime services | `sys`, `builtins`, `types`, `operator`, `functools`, `itertools`, `collections`, `math`, `json`, `datetime`, `pathlib`, `os`, `io`, `re`, `threading`, `asyncio` (the supported subset), and the rest of the declared module matrix |
| Execution flags | `-O`, `-OO`, `__debug__`, `assert` removal, `sys.argv`, `sys.path` construction, `-m` module execution |
| Finalization | `__del__` invocation for reference-count-zero and cyclic containers, weakref clearing order, `atexit`, interpreter shutdown |

This table is not a promise that all rows are complete in Phase 2. It defines the target that Phases 2–6 close, row by row, with tests.

## 4. Compatibility levels and release claims

### 4.1 L1 — Core language

Required for any release that calls itself Python-compatible. A release note may say "L1 compatible for the declared corpus" only when:

- the mandatory L1 suite passes completely, or every exception is a published D2 waiver;
- the parser and runtime pass the optimization-equivalence suite;
- no known crash exists in the corpus;
- the compatibility report lists the CPython patch used as the oracle.

### 4.2 L2 — Standard library

L2 is a **matrix**, not a blanket statement. Each shipped module has one status:

| Status | Meaning |
|---|---|
| **Supported** | The documented API subset is implemented and passes its conformance suite |
| **Partial** | A named subset works; unsupported parameters, functions, or behaviors raise `NotImplementedError` with a message naming the gap |
| **Experimental** | Implemented but not compatibility-tested; not recommended for production |
| **Unsupported** | Not shipped; imports fail with an actionable error |

`nyxo compat` prints the matrix for the current build. A package is never marked Supported because it imports; it is marked Supported when its declared tests pass.

### 4.3 L3 — CPython implementation details

Not promised. Programs that inspect refcounts, object addresses, GC generation thresholds, bytecode, or exact error text are outside the compatibility contract even if they run on both implementations by accident. Where NYXO's behavior differs in a way users commonly notice, it is documented in §7.

### 4.4 L4 — C ABI and extension modules

Not supported in v1.0. See §9.

## 5. Version and identity reporting

Python libraries routinely branch on implementation identity. NYXO tells the truth:

```python
sys.version_info      # (3, 13, 12, 'final', 0)  -- compatibility anchor
sys.version           # '3.13.12 (NYXO 1.0.0) ...'
sys.implementation.name       # 'nyxo'
sys.implementation.version    # NYXO version tuple
platform.python_implementation()  # 'NYXO'
```

`sys.version_info` reports the compatibility anchor because code uses it for feature gating. `sys.implementation.name` reports `nyxo` because it is used for implementation gating. NYXO MUST NOT claim to be CPython; setting `NYXO_EMULATE_CPYTHON=1` is not a supported compatibility mode. A package that refuses to run on anything but CPython is correctly reporting that it has not been tested on NYXO.

The release build reports its own version separately (`nyxo.__version__`, `nyxo build --version-json`). Compatibility and implementation versions advance independently: NYXO 1.2 may implement Python 3.13 semantics.

## 6. The compatibility oracle

### 6.1 Differential execution

The primary test is differential: the same source, data, and environment are executed by CPython 3.13.x and by NYXO, and the observable outputs are compared.

```text
            +-------------------+        +-------------------+
  program-->| CPython 3.13      |        | NYXO              |
            | pinned container  |        | built from commit |
            +---------+---------+        +---------+---------+
                      |                            |
                 normalized artifacts        normalized artifacts
                      \                           /
                       +-------- compare ---------+
                                   |
                        pass / divergence / crash
```

Harness rules:

1. Run in a clean temporary directory with a fixed working directory layout, fixed `TZ=UTC`, fixed locale (UTF-8), fixed hash seed, and no network unless the test declares it.
2. Give both implementations the same `argv`, stdin, environment, fixture files, and clock policy. Tests that depend on real time use a fake clock or are excluded.
3. Compare stdout bytes, stderr category, exit status, exception type and `args`, declared file effects, and declared socket effects.
4. Do not normalize away semantic differences. Normalization is limited to: temporary root paths, process IDs, randomized hash seeds (when the test asks for deterministic ordering), and memory addresses in diagnostics. Every normalizer is unit-tested.
5. A test that is nondeterministic under CPython is not a conformance test. Fix it, seed it, or remove it.
6. Timeouts and resource limits are enforced. A timeout is a failure, not a skip.

### 6.2 Corpus layers

| Layer | Contents | Purpose |
|---|---|---|
| C0 — Micro | Hand-written snippets, one behavior per test, tagged by language feature | Fast, precise L1 coverage |
| C1 — Standard library | Selected CPython 3.13 `Lib/test` cases that do not depend on CPython internals, plus NYXO-written module tests | L2 coverage |
| C2 — Packages | Pure-Python packages and their own test suites, pinned by version and hash | Real-world compatibility |
| C3 — Applications | Small complete programs: CLI tools, web services, data pipelines, async workers | Integration and startup |
| C4 — Generated | Grammar-based program generation plus differential execution, shrinking failures | Unknown-unknowns |

CPython test files are used under PSF-2.0 with attribution. Tests that assert CPython-specific implementation details are either adapted to the documented contract or excluded with a written reason; exclusion lists are reviewed, not silently grown.

### 6.3 Divergence triage

| Class | Definition | Action |
|---|---|---|
| Crash | NYXO panics, aborts, or hangs | P0; blocks release |
| Wrong behavior | Observable difference | P0/P1 by severity; fix |
| Wrong exception | Different type/args | P1; fix unless D2 waiver |
| Missing API | Documented API absent | Matrix downgrade or implementation |
| Fragile test | Depends on L3 behavior | Rewrite or exclude with justification |
| Harness bug | Normalization or environment error | Fix harness; rerun both |

Every failure is automatically linked to a feature tag and an owner. The dashboard shows pass rate by feature, not only a headline number.

### 6.4 Waivers

A waiver is a YAML record:

```yaml
id: W-0017
test: c0/classes/descriptor_priority
reason: "CPython-specific descriptor corner case; see ADR-00xx"
owner: runtime-team
expires: 2027-06-30
issue: NYXO-412
```

Waivers expire. An expired waiver fails CI. A release cannot ship with an expired or unowned waiver.

## 7. Divergence register

This is the initial register. It is expected to grow only through the ADR/waiver process, and to shrink as compatibility improves. "D3" entries are not deviations from Python's contract; they are behaviors Python itself does not promise.

| ID | Behavior | CPython | NYXO | Class | Rationale / mitigation |
|---|---|---|---|---|---|
| D-01 | Implementation identity | `sys.implementation.name == 'cpython'` | `'nyxo'` | D2 | Truthful identity is required; code gated on CPython internals is out of contract |
| D-02 | C extension modules | Loads `.pyd`/`.so` extension modules | Not supported in v1.0 | D2 | ABI safety and architecture; research lane in §9 |
| D-03 | Refcount timing and `sys.getrefcount` | Deterministic refcounts exposed | Refcounts may differ; `getrefcount` is diagnostic only | D3 | Optimizations elide/merge refcount operations; Python does not promise counts |
| D-04 | `__del__` timing | Usually immediate at refcount zero | Immediate for simple acyclic cases; cycle collection may defer | D2/D3 | RC + cycle collector; exact timing is implementation-defined, but common cases are aligned |
| D-05 | Small-int/string identity | Some literals shared | Not guaranteed | D3 | `is` on equal immutables is not language behavior; interned identifiers only |
| D-06 | Exception message text | Specific wording | Best-effort wording | D3 | Type and args are contractual; messages are not |
| D-07 | Traceback text | CPython format | NYXO format with standard frames | D2 | Tools should use traceback objects, not parse text; format is documented |
| D-08 | Bytecode and `.pyc` | CPython bytecode/marshal | NYXO IR/cache; no `.pyc` reading | D2 | Bytecode is explicitly not a compatibility surface |
| D-09 | `dis`, `marshal`, `code` object layout | CPython-defined | Not compatible | D2 | Tooling uses NYXO's IR; source-level compatibility remains |
| D-10 | `gc.get_objects`, thresholds, stats | CPython GC model | RC + cycle collector; stats differ | D2 | `gc.collect()` and enable/disable work; introspection is approximate and documented |
| D-11 | `sys.settrace` / frame locals | Full tracing | Supported by deoptimizing; optimized frames materialize on demand | D2 | Debugging must work; tracing forces the interpreter tier |
| D-12 | Object sizes, `sys.getsizeof` | Exact per CPython layout | Different | D3 | Not a language guarantee |
| D-13 | Recursion depth | Platform-dependent ~1000 | Different stack budget, always `RecursionError` | D3 | Depth is not guaranteed; recursion-limit APIs are honored as closely as safe |
| D-14 | Thread switching | GIL switch interval | GIL-equivalent lock; scheduling differs | D3 | Interleaving is not guaranteed; documented synchronization APIs work |
| D-15 | Hash values and set iteration order | Randomized per process | Randomized; values differ | D3 | Set order is not promised by Python; tests must not assert it |
| D-16 | `sys.executable`, prefix, paths | CPython installation layout | NYXO layout | D2 | Programs that re-exec `sys.executable` need testing; `nyxo run` is the replacement |
| D-17 | `.pth` files and site customization | `site` behavior | Only explicit `NYXOPATH`/project paths | D2 | No silent global Python environment mutation |
| D-18 | Pickle interoperability | CPython protocols | Planned subset; cross-implementation loading tested separately | D2 | Needed for ecosystem; not silently claimed until tested |
| D-19 | `multiprocessing` | fork/spawn/forkserver per platform | Spawn-first; fork only where specified | D2 | Fork after threads is unsafe; documented per platform |
| D-20 | `asyncio` internals | CPython implementation | Public API subset, own loop | D2 | Public behavior tested; private APIs out of scope |
| D-21 | `inspect` internals | Bytecode/code-object inspection | Source/frame/signature support; no bytecode | D2 | Source-level introspection works; bytecode-level does not |
| D-22 | `PYTHON*` environment variables | Many recognized | `PYTHONPATH` (dynamic profile), `PYTHONHASHSEED`; others not | D2 | Avoid surprising behavior; documented in CLI spec |
| D-23 | Startup/shutdown order | `atexit`, module teardown | Equivalent guarantees for atexit; teardown order may differ | D2 | Finalization during shutdown is inherently fragile; documented |
| D-24 | `id()` values | Addresses | Unique while alive; values differ | D3 | Only uniqueness during lifetime is contractual |

Each D2 entry requires a compatibility-document section, a conformance waiver where applicable, and a release note. D3 entries are still tested for *uniqueness/type* properties, not specific values.

## 8. Standard library strategy

NYXO does not port the standard library by copying CPython's C modules. The strategy is:

1. **Core runtime modules** (`sys`, `builtins`, `types`, `operator`, `_thread`, `errno`, `time`) are native Rust modules with a small, audited ABI.
2. **Pure logic** (`json`, `re`, `datetime`, `pathlib`, `collections`, `itertools`, `functools`, `textwrap`, `difflib`, ...) is implemented in NYXO source, with CPython's documented behavior as the test oracle. This also dogfoods the language.
3. **Performance/security-sensitive modules** (`hashlib`, `ssl`, `socket`, `zlib`, `sqlite3`, `select`, `asyncio` core) use vetted Rust crates behind safe interfaces, with feature flags for platform support.
4. **Integrated services** (`web`, `database`, `display`, `ui`, `gpu`) are NYXO-owned APIs, not stdlib clones.
5. **Unsupported modules** fail at import with a message naming the replacement or the compatibility status. Silent partial stubs are forbidden.

The initial Phase 6 target matrix (subject to revision by test reality) is:

| Tier | Modules |
|---|---|
| Must ship | `sys`, `builtins`, `types`, `operator`, `collections`, `itertools`, `functools`, `math`, `cmath`, `io`, `os`, `pathlib`, `json`, `re`, `datetime`, `time`, `random`, `string`, `textwrap`, `traceback`, `warnings`, `contextlib`, `dataclasses`, `typing` (runtime subset), `abc`, `enum`, `copy`, `pickle` (subset), `hashlib`, `hmac`, `secrets`, `uuid`, `base64`, `binascii`, `struct`, `threading`, `queue`, `concurrent.futures`, `asyncio` (subset), `subprocess`, `socket`, `ssl`, `http` (subset), `urllib.parse`, `logging` |
| Should ship | `argparse`, `csv`, `configparser`, `sqlite3`, `decimal`, `fractions`, `statistics`, `bisect`, `heapq`, `weakref`, `inspect`, `ast` (NYXO AST), `importlib` (subset), `tempfile`, `shutil`, `glob`, `fnmatch`, `getpass`, `platform`, `locale`, `gettext`, `unittest` (subset), `email` (subset), `mimetypes`, `zipfile`, `tarfile`, `gzip`, `bz2`, `lzma` |
| Explicitly later | `ctypes`, `multiprocessing` (beyond spawn), `tkinter`, `curses`, `dbm`, `distutils` (removed), `ensurepip`, `venv`, `pdb` (replaced by DAP initially) |

Shipping a module means its documented API is tested on all supported platforms. Platform-specific gaps are declared in the matrix, not discovered by users at runtime.

## 9. C extensions and the ABI lane

CPython extension modules depend on the CPython object layout, C-API functions, refcount rules, and GIL. NYXO's runtime is not ABI-compatible; pretending otherwise would be unsafe and unstable.

Options under research, with no v1.0 commitment:

| Option | Benefit | Cost / risk |
|---|---|---|
| Embedded CPython worker | Immediate compatibility for extension-heavy packages | Two runtimes, two object models, IPC/marshaling, crashes, security, poor performance for fine-grained calls |
| ABI shim | In-process calls, better performance | Reimplementing a large, unstable ABI; memory-safety burden; version treadmill |
| Native reimplementation of key extensions | Performance and safety | Enormous scope; only worth it for the most-used packages |
| Documented unsupported | Honest and safe | Ecosystem gaps |

Decision criteria for any future lane: a measured package-demand threshold, a security review, a documented object-marshaling contract, and compatibility tests that prove failures are contained. "Just load it" is not an option.

## 10. Release and reporting contract

- Every release publishes a compatibility report: anchor patch, corpus versions, pass counts, new waivers, expired waivers, performance profile used, and known D2s.
- Compatibility claims are per level and per matrix, never "fully Python compatible."
- The Python anchor changes only in a minor release, with a delta report and migration notes.
- Removing a Supported module or behavior requires a deprecation cycle of at least one minor release.
- A security fix may change behavior in a patch release, but only with a CVE-style advisory and a compatibility note.

## 11. Phase 6 exit gate

Phase 6 is complete when:

1. **C0/L1:** 100% of the mandatory core suite passes. Any D2 waiver is published, owned, and expires within 12 months.
2. **C1/L2:** every module marked Supported passes its full conformance suite; Partial modules have explicit unsupported-feature tests that fail loudly.
3. **C2:** at least 15 pure-Python packages on the published support list pass their own test suites (or a declared subset) under NYXO. The list is chosen before implementation and not trimmed to flatter the result.
4. **C3:** the application suite (CLI, async worker, JSON service, import-heavy app) passes with identical output.
5. **C4:** the generated-program differential campaign has run at the declared budget with zero unresolved P0 divergences.
6. **Optimization equivalence:** the same corpus passes with JIT/AOT enabled and with optimization disabled.
7. **No cheating:** no test is waived merely because it is slow, flaky under CPython, or depends on undefined behavior. Such tests are reclassified and documented.

## 12. Hard problems and current stance

| Problem | Stance |
|---|---|
| GIL/refcount-dependent code | Preserve GIL-observable semantics; refcounts are not exposed. C-level tricks are out of scope. |
| Metaclass and descriptor edge cases | Implement the object protocol generically first; specialize only where guards preserve behavior. |
| Async ecosystem | Provide public `asyncio` behavior; do not chase private internals. Third-party async libraries are tested package by package. |
| Pickle across implementations | Support standard protocols for core types; test object graphs against CPython-produced fixtures. |
| Dynamic `sys.modules` and import hooks | Implement normal import semantics first; import hooks are a Phase 6+ compatibility item. |
| Frame locals and debuggers | Materialize frames on tracing; `sys.settrace` deoptimizes the affected code. |
| C extensions | Not solved in v1.0; research lane only. |
| Platform behavior (`os`, signals, paths) | Test on all three OS targets; document platform-specific differences. |

