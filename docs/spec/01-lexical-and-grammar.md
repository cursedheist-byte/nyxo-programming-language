# 01 — Lexical structure and grammar

> **Status:** Phase 0 draft. Normative for Phase 1 implementation and review.
> **Normative reference:** CPython 3.13 `Grammar/python.gram` and the Python 3.13 Language Reference. This document specifies how NYXO implements that grammar, where it extends it, and what the parser guarantees.

## 1. Scope

NYXO does not invent a Python-like grammar. It implements the CPython 3.13 grammar and adds statement syntax only where CPython rejects the source. Decorator directives on functions and classes are ordinary names resolved by Python's normal rules, not grammar changes. This document covers:

1. source decoding and tokenization rules that differ from a naive lexer;
2. the full Python 3.13 grammar surface the parser must accept;
3. the NYXO extension grammar and its conflict analysis;
4. statement-decorator, `train`, and `call` semantics at the syntactic boundary;
5. the AST/source-span contract used by the compiler, formatter, LSP, and error reporter;
6. parser error recovery and limits;
7. Phase 1 acceptance tests.

Semantics of the built-in directives are in [06 — Built-in features](06-builtins.md). This document defines only how they are recognized and applied.

## 2. Source units

### 2.1 Encoding and decoding

- Source files are Unicode text decoded according to PEP 263: a UTF-8 BOM is honored; otherwise the first two lines may contain a `coding` declaration; the default is UTF-8.
- `.py` and `.nyx` use the same decoding rules.
- A NUL byte in a source file is a lexical error. Invalid UTF-8 is a lexical error with the byte offset, not a replacement-character recovery.
- Line endings are normalized to `\n` inside the source map. CRLF, CR, and LF all end a line. A source map retains original byte offsets for diagnostics and LSP positions.
- The compiler does not execute code or import modules while parsing. Encoding detection is the only file-content heuristic.

### 2.2 Lines and indentation

- Tabs advance to the next multiple of 8 columns. Indentation comparisons use the resulting column count, matching CPython.
- Python's ambiguity check applies: if a line's indentation is consistent under both tab-size-1 and tab-size-8 interpretations but differs, the compiler MUST raise `TabError` (or the NYXO equivalent diagnostic `NYX1010`) rather than guessing.
- Blank lines and comment-only lines do not produce `INDENT`/`DEDENT` tokens and may be indented arbitrarily.
- An unexpected indent and an unindent that does not match any open block produce `IndentationError`-class diagnostics with the offending line and a note showing the expected indentation levels.
- The lexer validates that indentation uses the same block structure as CPython. The parser never repairs indentation.

### 2.3 Logical lines

- A backslash at the end of a physical line joins it to the next, except inside a string or comment.
- Open brackets suppress logical-newline generation until the matching close. Mismatched or unclosed brackets produce targeted errors at the opening bracket and at end of input.
- Comments begin with `#` outside a string and end at the physical newline.
- `NEWLINE` (logical) and `NL` (non-logical) are distinct tokens, as in CPython's tokenizer. Decorators and soft-keyword recognition depend on this distinction.

## 3. Tokens

The lexer is a hand-written state machine. A regular-expression tokenizer is insufficient because indentation, f-string nesting (PEP 701), and soft keywords are context-sensitive.

| Token class | Required behavior |
|---|---|
| `NAME` | Python identifier grammar, including Unicode XID characters. Identifiers are NFKC-normalized for name identity, as CPython does; the original spelling is retained for diagnostics and formatter output. |
| `NUMBER` | Integer (binary/octal/decimal/hex, underscores), float (fraction/exponent, underscores), imaginary. Arbitrary-precision integer literals are represented losslessly at parse time. |
| `STRING` | Short and long strings, raw/bytes/f-strings, all quote styles. Escape validity is checked; invalid escapes in non-raw strings are errors where Python reports them. Adjacent string literal concatenation is a parser concern. |
| `FSTRING_START/MIDDLE/END` | PEP 701 tokenization: nested quotes, nested replacement fields, format specs, conversions, and comments inside multi-line f-strings are handled by recursive tokenization. The parser must not treat an f-string as a single opaque string. |
| `OP` | All Python operators and delimiters, including `:=`, `->`, `@`, `**`, `//`, `...`, `[]`, `()`, `{}`, `,`, `:`, `;`, `=`. Maximal munch applies; the parser decides between unary/binary/delayed forms. |
| `COMMENT` | Retained as trivia for the formatter and tooling; not semantic. |
| `NEWLINE`, `NL`, `INDENT`, `DEDENT`, `ENDMARKER` | Exactly CPython's logical-line structure. |

### 3.1 Numeric correctness

- Integer literals are parsed without overflow. A literal too large to represent is still a valid `int` in Python semantics; the runtime represents it as arbitrary precision.
- Float literals must be correctly rounded to binary64, matching CPython on all finite values. The lexer records the literal text; conversion is a single correctly-rounded parse, not a sequence of operations.
- Imaginary literals follow Python's float parsing and produce a `complex` with zero real part.
- Underscore placement rules are exactly Python's; malformed numeric literals are lexical errors with the offending span.

### 3.2 Soft keywords

CPython's soft keywords (`match`, `case`, `_`, and `type` in 3.12+ contexts) retain their exact contextual behavior. NYXO adds two soft keywords:

| Token | Recognized when | Not recognized when |
|---|---|---|
| `train` | At statement start, on one logical line, followed by a `NAME` (optionally then `with` and an expression) | `train` is a name in any expression, assignment target, attribute, keyword argument, or call |
| `call` | On one logical line, followed by a call expression whose callee starts with `NAME`; only in the `nyxo` dialect | `call` alone, `call(x)`, `call` followed by a newline, or any use not matching the capability-call pattern |

These are deliberately the *only* contextual additions. A parser MUST resolve them with bounded lookahead on the same logical line; it MUST NOT consume a newline while deciding.

## 4. Python 3.13 grammar coverage

The parser MUST accept every construct in CPython 3.13's grammar. The following table groups the surface and the conformance obligations; it is not a substitute for the grammar reference.

| Area | Constructs that MUST parse and lower correctly |
|---|---|
| Statements | expression statements, assignment targets (including starred and chained), annotated and augmented assignment, `del`, `pass`, `return`, `yield`, `raise`, `assert`, `break`, `continue`, `global`, `nonlocal`, `import`, `from ... import ...` |
| Functions | positional-only `/`, positional-or-keyword, `*args`, keyword-only, `**kwargs`, defaults, annotations, decorators, `async def` |
| Classes | bases, keyword arguments (metaclass/`__init_subclass__`), decorators, class-body scoping quirks |
| Control flow | `if`/`elif`/`else`, `while`/`else`, `for`/`else`, `try`/`except`/`except*`/`else`/`finally`, `with` and parenthesized context managers |
| Pattern matching | `match`, `case`, literals, captures, wildcard, value patterns, class patterns, mapping/sequence patterns, guards, `as`, OR patterns |
| Expressions | walrus, conditional, lambda, comprehensions (sync and async), generator expressions, starred expressions, chained comparisons, boolean short-circuiting, attribute/subscript/call trailers, slices |
| Literals | strings, f-strings (PEP 701), bytes, numbers, `True/False/None`, `...` |
| Type parameters | PEP 695 `type` aliases, generic functions/classes, bounds, constraints; PEP 696 type-parameter defaults where the 3.13 grammar accepts them |
| Exceptions | exception groups, `except*`, chaining syntax via `raise ... from ...` |
| Async | `async for`, `async with`, `await`, async comprehensions, async generators |
| Imports | dotted modules, relative imports, aliases, parenthesized import lists |

`__future__` imports are accepted with CPython 3.13's semantics. NYXO-specific behavior MUST NOT be controlled by a `__future__` name; dialect selection is a compile-time input, not a source import.

### 4.1 Parser strategy

Phase 1 implements a hand-written recursive-descent parser with Pratt/precedence-climbing expression parsing. Rationale:

- Python's grammar is context-sensitive in indentation, soft keywords, and f-string nesting; PEG generation alone does not provide the error recovery and diagnostics NYXO needs.
- A hand-written parser can attach spans and recovery sets consistently and can enforce dialect gating without grammar duplication.
- CPython's `python.gram` remains the normative checklist. The Phase 1 test corpus compares accept/reject behavior against CPython 3.13.

The parser produces an AST plus a token/trivia table. It does not emit bytecode or execute decorators.

## 5. NYXO extensions

All extensions in this section are gated on the `nyxo` dialect. In the `python` dialect they MUST produce a syntax error, with a diagnostic that names the dialect and the `.nyx` alternative.

### 5.1 Formal grammar

The authoritative delta is [grammar-extensions.ebnf](grammar-extensions.ebnf). In summary:

1. A decorator list may precede a statement other than `def`, `class`, or `async def` (statement decorators).
2. `train NAME [with EXPR]` is a statement.
3. `call CALL_EXPR` is an expression form for audited capability invocation.

Everything else is CPython 3.13. No new operators, precedence levels, literal forms, or implicit semicolons are added.

### 5.2 Conflict analysis: why valid Python is unaffected

| NYXO form | Example | CPython 3.13 result | Why there is no collision |
|---|---|---|---|
| Statement decorator | `@database db = connect("app.db")` | `SyntaxError`: decorators may only precede `def`/`class` | The extension begins in already-invalid syntax |
| Statement decorator on compound | `@display`<br>`for row in rows:` ... | `SyntaxError` for the same reason | Same |
| `train` statement | `train model` | `SyntaxError`: two adjacent names/atoms | The only valid uses of the name `train` are expressions, assignments, calls, attributes, and arguments, which are untouched |
| Capability call | `call locate("data.jsonl")` | `SyntaxError`: two adjacent primaries | `call(x)`, bare `call`, and `call` followed by a newline remain ordinary Python |
| Extended decorator semantics on `@web` | `@web def home(): ...` | Valid Python if `web` is defined; otherwise `NameError` | NYXO's `web` object is a normal decorator; user bindings shadow it |

The last row is the subtle one. NYXO does not reserve the identifier `web`, and does not compile `@web` specially based on spelling alone. It resolves the name using Python's normal rules. If the resolved object is the NYXO built-in directive, its documented behavior applies; if it is a user object, normal Python decorator behavior applies. This is what preserves P2 for programs that define their own `web`, `display`, or `speed`.

For extended statement decorators, the syntax is invalid Python, so NYXO may require the built-in directive and raise `DirectiveError` if the name resolves to something else.

### 5.3 Statement decorators

#### Form

```python
@database
db = connect("app.db")

@display
print("rendered in the output window")

@display
for row in rows:
    print(row)
```

The decorator lines use Python's decorator grammar. The decorated target MUST be exactly one statement; a semicolon-separated line is rejected with `NYX1002`.

#### Application order

For execution decorators (`display` on a non-declaration statement), decorator expressions are evaluated top to bottom. The resulting context managers are entered top to bottom and exited bottom to top, exactly like nested `with` statements:

```python
@outer
@inner
statement
```

is equivalent to:

```python
with outer, inner:
    statement
```

If entering a context or executing the statement raises, already-entered contexts receive the exception in reverse order. If a context suppresses the exception, the statement completes normally. This is Python's context-manager protocol, not a new exception model.

For value decorators (`database` on an assignment), the right-hand side is evaluated first, then decorators are applied bottom-up to the value, then the final value is assigned to the target. This matches Python's function-decorator application order: `@a @b x = value` is `x = a(b(value))`.

#### Restrictions

- Only built-in NYXO directives are permitted on extended statements. User-defined statement decorators are a future extension; until specified, they are compile errors.
- A value decorator requires a plain assignment with exactly one target. Augmented and annotated assignments are rejected (`NYX1003`).
- `break`, `continue`, and `return` inside an execution-decorated statement follow the same legality rules as inside a `with` block; the context exits on the way out.
- Decorators on `def`/`class`/`async def` remain Python decorators. The built-in directive object decides whether it wraps the function, registers it, or marks it; the parser does not add a second application.

### 5.4 `train` statement

```python
model = AI.create(type="language_model", parameters="auto", dataset=dataset)
train model

train model with {"epochs": 3, "resume": True}
```

Grammar: `train NAME [with EXPR] NEWLINE`.

- `model` is resolved by normal Python name lookup at the point the statement executes; it is not a compile-time constant requirement.
- `EXPR` is evaluated after the model binding is resolved and must produce a mapping; it is validated against the model plan before any resource allocation.
- `train` is a statement, not an expression. It has no return value. The plan object is updated with status, metrics, checkpoint paths, and report location.
- `train` MUST NOT appear inside `async def` in v1.0 (`NYX6201`). Training is long-running and progress-driven; the asynchronous API is `await AI.train_async(model)` (Phase 8.5), not a blocking statement on the event loop.
- If `model` is not a valid `ModelPlan` at runtime, the call raises `AIError` with the actual type and the expected construction path. Static analysis SHOULD warn when the type is provably wrong.

### 5.5 Capability call

```python
dataset = call locate("C:/datasets/example.json")
call db.migrate()
```

Grammar: `call CALL_EXPR`, usable as a named expression.

Semantics:

1. Evaluate the callee expression and the arguments exactly once, in Python's normal order.
2. Resolve the callee as a capability-enabled callable. If it is not, raise `TypeError` (or the compile-time diagnostic when statically known).
3. Check the active capability policy. In restricted mode, a denied request raises `CapabilityError` before any side effect. `CapabilityError` is a subclass of `PermissionError`.
4. Emit an audit record (timestamp, capability, callee, arguments summary, allow/deny, process, and, when available, the source span).
5. Perform the call and return its value.

`call` is an explicit-intent marker. Capability checks also run for ordinary calls to capability built-ins; `call` is required in explicit-capability mode and is always audited. It does not grant anything.

The brief's sketch `call locate("C:/datasets/example.json")` discards the returned handle. NYXO accepts it, performs validation and auditing, and registers the dataset in the run's dataset registry. Implicit training requires exactly one registered dataset; zero or multiple datasets raise `NYX7101`/`NYX7102`. See [07 — AI engine](07-ai-engine.md#33-registration-and-implicit-selection). The canonical, reproducible form binds the handle: `dataset = locate(...)`.

### 5.6 Directive placement and recognition

Full semantics are in [06 — Built-in features](06-builtins.md). Syntactically:

| Directive | `def` | `class` | assignment | expression/compound statement | Notes |
|---|---|---|---|---|---|
| `@display` | yes | no | no | yes | On a function it wraps each call; on a statement it creates a display sink for the dynamic extent |
| `@web` | yes (sync or async) | no | no | no | Registers an HTTP route; function name and decorator arguments define method/path |
| `@database` | no | no | yes (plain only) | no | Wraps the assigned value in a managed database handle |
| `@async` | yes (sync only) | no | no | no | Runs a synchronous function on the runtime worker pool and returns an awaitable |
| `@parallel` | yes | no | no | no | Declares/validates a concurrency-safe function; no direct call-site parallelism change |
| `@ui` | yes | no | no | no | Marks a UI entry function; the runtime opens the window when invoked by the UI runner |
| `@gpu` | yes | no | no | no | Requests GPU dispatch for supported array operations; CPU fallback is explicit |
| `@test` | yes | no | no | no | Registers a test for `nyxo test` |
| `@speed` | yes | no | no | no | Requests aggressive optimization with a build report; never changes semantics |

Directive objects are available in the `nyxo` dialect's runtime namespace as if imported. With the single exception of `@async`, they are ordinary names and may be shadowed. Compiler optimizations that depend on a directive MUST be guarded by the directive object's identity at runtime or by a statically proven binding; otherwise the generic path is used. This prevents a user-defined `@speed` from silently acquiring NYXO semantics.

**The `@async` keyword exception.** `async` is a reserved keyword in Python 3.13, so `@async` is not a syntactically valid Python decorator and can never be a user binding. In the `nyxo` dialect the parser recognizes `@` followed by the `async` keyword and a NEWLINE immediately before a synchronous `funcdef` as the async directive. It MUST be the sole decorator on that function; combining it with other decorators is rejected with `NYX6402`. In the `python` dialect the same text remains a `SyntaxError`. This is the only directive recognized by spelling rather than by resolved object identity.

## 6. AST and source-map contract

The parser exposes:

- **`SourceFile`** — path, decoded text, normalized-newline text, line-start table, original byte-offset map, encoding, dialect.
- **Token stream** — tokens with kind, exact text, byte span, and trivia attachment for comments and blank lines.
- **AST** — typed nodes with stable node IDs, full byte spans (start inclusive, end exclusive), and parent-independent construction.
- **Diagnostics** — code, severity, message, primary span, notes, optional fix-its, and a machine-readable JSON form.

Rules:

1. Every AST node produced by the parser has a non-empty span covering its source text. Synthetic nodes created during lowering carry the span of their source origin and a `synthetic` flag.
2. Byte offsets are authoritative. Line/UTF-8-column and LSP UTF-16 positions are derived, never stored as the source of truth.
3. UTF-8 byte offsets are not valid LSP character offsets. The tooling layer converts through the line table; tests cover astral-plane characters and combining marks.
4. The formatter must be able to reproduce comments and blank-line placement from the token/trivia table. AST-only formatting is not sufficient.
5. Docstrings remain literal expression nodes at parse time. Lowering may mark them as documentation, but must not remove them before `__doc__` semantics are implemented.
6. `# type:` comments are preserved as trivia and recognized by the optional type-comment reader. They do not change runtime behavior.
7. The parser does not evaluate decorators, default arguments, annotations, or f-string expressions. These happen at runtime under Python's evaluation order.

## 7. Error handling and recovery

### 7.1 Requirements

- Lexical errors are reported with an exact span and, where possible, a concrete fix (unterminated string, stray character, bad indent, mismatched bracket).
- The parser synchronizes at statement boundaries, at block boundaries, and before `else`/`elif`/`except`/`finally`/`case` clauses. It must report multiple independent errors rather than stopping at the first one.
- It MUST NOT panic, hang, or allocate unbounded memory on malformed input. Internal errors are `ICE` diagnostics, never process aborts.
- Error recovery never changes the meaning of a successfully parsed program. If any error is emitted, the compiler does not execute the program.
- Diagnostics expose an ANSI-colored human format and a stable JSON schema for LSP and CI.

### 7.2 Diagnostic code ranges

| Range | Area |
|---|---|
| `NYX1xxx` | Source decoding, lexing, parsing, dialect gating |
| `NYX2xxx` | Name resolution, class/MRO, scoping |
| `NYX3xxx` | Static types, guards, optimization diagnostics |
| `NYX4xxx` | Runtime/library misuse detected at compile time |
| `NYX5xxx` | Build, package, toolchain, configuration |
| `NYX6xxx` | Web, database, display, UI, async/parallel directives |
| `NYX7xxx` | AI engine and training plans |
| `NYX9xxx` | Internal compiler errors (always a bug) |

Codes are stable once shipped. A code is never reused for a different meaning; a retired code remains documented.

### 7.3 Examples

```text
error[NYX1001]: NYXO statement decorators require the `nyxo` dialect
  --> main.py:3:1
   |
 3 | @database
   | ^^^^^^^^^
   = help: rename the file to `main.nyx` or run with `--dialect=nyxo`

error[NYX1004]: `@cache` cannot decorate a statement
  --> app.nyx:12:1
   |
12 | @cache
   | ^^^^^^
   = note: only built-in directives support statement decoration
   = help: use `@cache` on a `def`, or wrap the statement in a `with` block
```

Messages name the actual construct and the smallest useful fix. They do not say "invalid syntax" alone.

## 8. Limits

Limits are resource-protection measures, not language semantics:

| Limit | Default | Behavior |
|---|---|---|
| Nesting depth (parser) | 200 | `NYX1090` with the opening span; configurable up to a hard safety cap |
| Token count per file | 10,000,000 | Compile error, not OOM; configurable |
| Diagnostic count per file | 100 | Further errors summarized; `--max-errors` raises it |
| Identifier length | 1,000,000 bytes | Compile error |
| Line length | no limit | Scanner remains linear; tooling may warn separately |

These defaults must be validated against real code and adjusted only with tests. They are not part of the compatibility contract.

## 9. Phase 1 acceptance criteria

Phase 1 is accepted only when all of the following are demonstrated on the pinned toolchain:

1. **Python corpus parsing.** The parser accepts the Phase 1 curated corpus of pure-Python CPython 3.13 standard-library files and selected third-party pure-Python files. Exclusion list and reasons are committed.
2. **Accept/reject parity.** For files in the corpus, NYXO's `python` dialect accepts exactly the files CPython 3.13 accepts (parse-level), except documented resource limits. Differences are test failures.
3. **Extension tests.** Every extension in `grammar-extensions.ebnf` has positive tests, negative dialect-gating tests, and conflict tests proving the corresponding valid-Python forms behave unchanged.
4. **AST integrity.** Every node parsed from the corpus has a span within the file; joining spans of tokens covers the source; no node has a reversed span.
5. **Error quality.** A committed set of malformed programs produces the expected codes, spans, and at least one actionable note; no panic occurs.
6. **Fuzzing.** Grammar-based and byte/token fuzzing run for a defined budget (minimum 24 CPU-hours in CI) with zero panics, hangs, or unbounded allocations; all discovered crashes are fixed or documented.
7. **Incremental foundation.** Parsing the same source twice produces structurally identical ASTs and stable diagnostic ordering.
8. **Performance sanity.** Parsing is linear in token count on large generated files; no accidental quadratic behavior in f-string nesting or bracket matching.

## 10. Non-goals for the front end

- Accepting Python 2 syntax, C preprocessor directives, or macro systems.
- Recovering from arbitrary malformed syntax with a guarantee of meaningful semantic analysis. Recovery is for diagnostics, not execution.
- Matching CPython's exact error message text. Codes and spans are NYXO's; the error type/category matches Python where applicable.
- Parsing Python code from a string with an unknown encoding without an explicit encoding parameter; `compile()`-style APIs must state the encoding.

