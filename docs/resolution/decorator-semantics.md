# Statement decorator semantics (IR-01 resolution proposal)

> **Status:** PROPOSED. Awaiting project-owner approval. This document does not modify `docs/spec/01-lexical-and-grammar.md`, `docs/spec/05-compiler-pipeline.md`, or `docs/spec/06-builtins.md`; it states the normative model those documents would adopt.
> **Resolves:** IR-01 (Critical). Companion documents: [critical-findings-resolution.md](critical-findings-resolution.md), [grammar-corrections.ebnf](grammar-corrections.ebnf), [proposed-adr-register.md](proposed-adr-register.md) (ADR-0010).
> **Scope:** the runtime model for `@directive` on statements in the `nyxo` dialect, the classification of all nine integrated directives, and the lowering contract. It does not define what each service does (that remains `06-builtins.md`).

## Problem being resolved

`01` §5.3 defines two mechanisms for one syntactic form and never says which directive uses which:

1. **Execution decorators** — expressions evaluated top to bottom; results entered as context managers; `@outer @inner stmt` equals `with outer, inner: stmt` (`01:155–170`).
2. **Value decorators** — right-hand side evaluated first, decorators applied bottom-up, result assigned; `@a @b x = value` equals `x = a(b(value))` (`01:172`).

`05` §3.2 defers the choice to `06`, and `06` classifies nothing. The result is that the parser, the HIR lowering, and each directive can pick a different model, and nothing in the specification forbids it.

## The normative model

### Rule D1 — Python decorators are unchanged

On `def`, `class`, and `async def`, decorators keep CPython semantics exactly: expressions evaluate top to bottom, the object is created, decorators apply bottom to top, the name is rebound to the final result. The compiler adds no second application and no special case. A directive is an ordinary object; it decides whether it wraps the function, registers it, or returns it unchanged.

This preserves P2: a user-defined `web`, `display`, or `speed` receives normal Python decorator behavior.

### Rule D2 — Exactly one decorator per extended statement

An extended statement (a decorated statement that is not `def`/`class`/`async def`) takes **exactly one** decorator. `decorators` is `decorator+`, so the parser reads the list, then decides:

- next token begins `funcdef`, `classdef`, or `async_funcdef` → Python decorator list, any length, unchanged;
- otherwise → extended statement; a list of two or more is rejected with **NYX1005** (multiple statement decorators are not supported in NYXO 0.1); zero is impossible by construction.

Why one rather than ordered composition: every built-in statement decorator is single-purpose, so composition buys nothing today, while composition would force the specification to define partial-failure semantics when the second context manager fails to enter, mixed-class ordering, and exception attribution across two wrappers. One decorator makes all four questions disappear. The restriction is revisitable (see Revisit criteria).

### Rule D3 — The directive's class is a property of the resolved object

After name resolution, the directive object declares its statement class. There are exactly two classes for extended statements:

| Class | Statement form means | Lowering (HIR) | Protocol the object must satisfy |
|---|---|---|---|
| **execution** | run the statement inside the directive's dynamic extent | `with D: S` | `__enter__`/`__exit__` (Python context manager) |
| **value** | transform the assigned value | `T = D(RHS)` | `__call__(value) -> value` |

Nothing else exists. There is no third protocol, no compiler-private hook, and no directive-specific lowering.

### Rule D4 — Evaluation order

**Execution class.** The decorator expression is evaluated once, before the statement runs; `__enter__` is called; the statement executes; `__exit__` is called with the usual `(type, value, tb)` arguments. `return`, `break`, and `continue` inside `S` exit the context exactly as they exit a `with` block, because the lowering *is* a `with` block. A context that suppresses the exception makes the decorated statement complete normally — Python's rule, not a new one.

**Value class.** In this order: (1) the decorator expression is evaluated; (2) the right-hand side is evaluated; (3) the decorator is called with the RHS value; (4) the result is assigned to the single target. Step (1) before (2) matches the `def` rule and makes the directive binding independent of RHS side effects.

This corrects the sentence at `01:172` ("the right-hand side is evaluated first"): that sentence describes *application* order, not *expression* order, and the two were conflated. Application remains bottom-up; with one decorator, application order is unobservable.

### Rule D5 — Identity and shadowing

The extended statement form is reserved to built-in directives. At HIR, after resolution:

- resolves to the built-in directive object → the documented statement semantics apply;
- resolves to anything else → **NYX1004**, with a note that `with <name>: <statement>` is the `.py`-compatible spelling and is unaffected.

This is the rule `01:133` already anticipated and `01:176` requires. It is *not* a new restriction on Python: the extended form is invalid Python, so no valid program changes behavior. The `with` form remains ordinary Python and is untouched by identity checks.

The single spelling-based exception remains `@async`, which is a keyword and cannot be a user binding (`01:237`, `06` §7).

### Rule D6 — Placement is validated after parsing, not during it

The parser accepts any `decorator` before an `extended_stmt`; the HIR rejects a directive used on a target it does not support, with a specific code (see the placement matrix below). This keeps the parser dialect-only and keeps placement diagnostics precise (they can name the directive and the target).

Two shape diagnostics fire in the parser instead, because the grammar cannot derive the form at all: `NYX1005` (a second decorator) and `NYX1008` (an assignment target that is not a single target). Shape is checked before placement, so `@display a, b = f()` reports `NYX1008`, not `NYX1006`.

## Classification of every integrated directive

Statement class applies to the extended-statement form. The `def` column states what the object does when applied to a function; `class` is unsupported for all nine in v1.0.

| Directive | Statement class | `def` form effect | `class` | Notes |
|---|---|---|---|---|
| `@display` | execution | wrapper: each call runs under a fresh sink; metadata preserved | no | statement form is `with display:` |
| `@database` | value | placement error (NYX1006) | no | requires a single plain assignment |
| `@web` | none | registration: adds a route, returns the function unchanged | no | route table is module state |
| `@async` | none | wrapper returning an awaitable; sole decorator | no | keyword directive |
| `@parallel` | none | marker: verifies certificate, returns the function unchanged | no | no call-site change |
| `@ui` | none | marker: returns unchanged; the runtime mounts it | no | `ui.run` mounts explicitly |
| `@gpu` | none | marker: attaches dispatch policy, returns unchanged | no | CPU fallback reported |
| `@test` | none | registration: adds to the test registry, returns unchanged | no | runner owns execution |
| `@speed` | none | marker: records an optimization request, returns unchanged | no | never changes semantics |

Only two directives have statement forms. That is the entire surface the disputed text had to cover.

### Placement matrix (statement forms)

| Target statement | `@display` | `@database` |
|---|---|---|
| expression statement (`print(x)`, `f()`) | yes | no (NYX1006) |
| plain single-target assignment (`db = connect(...)`) | no (NYX1006) | yes |
| chained, tuple, or multiple targets (`a = b = ...`, `a, b = ...`) | no (NYX1008) | no (NYX1008) |
| annotated assignment (`db: DB = ...`) | no (NYX1006) | no (NYX1003) |
| augmented assignment (`db += ...`) | no (NYX1006) | no (NYX1003) |
| `if` / `while` / `for` / `try` / `with` / `match` | yes | no (NYX1006) |
| `async for` / `async with` | no (NYX1007) | no |
| `return` / `yield` / `raise` / `import` / `del` / `assert` / `pass` / `global` / `nonlocal` | no (NYX1007) | no |
| `def` / `class` / `async def` | Python decorator (not this table) | same |

`async for` and `async with` are excluded in v1.0 because the statement form exists to give `.py` code a direct equivalent, and the direct equivalent inside `async def` is plain `with display:` — adding the decorated form buys nothing and would require a second lowering rule for async contexts.

## Directive protocols

### execution class

The directive object is a context manager. `@display` on a statement is exactly `with display:`. The object's `__enter__` returns whatever `with display:` returns (ignored by the statement form); `__exit__` follows Python's suppression rule.

Consequences:

- thread routing is the object's concern (`06` §2.3 already requires per-thread sink stacks);
- nesting is impossible in the statement form (one decorator) and available through `with`;
- the formatter can round-trip the source because the AST keeps a `DecoratedStmt` node, not the lowered `With`.

### value class

The directive object is callable: `D(value) -> value`. It may raise `DirectiveError` (a `TypeError` subclass) when the value has the wrong type; the assignment does not occur. `@database` therefore equals `db = database(connect(...))`, which is also its `.py` equivalent (`06` §12).

Registration side effects (shutdown list) remain legal in a value transform; value means "the statement's effect is the assignment of a transformed value", not "pure".

## Lowering examples (normative)

```python
# source (.nyx)
@display
for row in rows:
    print(row)

# HIR lowering
with display:
    for row in rows:
        print(row)
```

```python
# source (.nyx)
@database
db = connect("app.db")

# HIR lowering
db = database(connect("app.db"))
```

```python
# source (.nyx)
@display
def render():
    print("hi")

# HIR lowering: ordinary Python decorator application
def render():
    print("hi")
render = display(render)
```

## `.py` equivalents

| `.nyx` | `.py` |
|---|---|
| `@display` + statement | `with display.capture():` (or `with display:`) |
| `@database` + assignment | `db = database(connect(...))` |
| `@display` + `def` | `from nyxo.display import display` then `@display` |
| `@web` / `@test` / `@ui` | explicit imports from `nyxo.web`, `nyxo.testing`, `nyxo.ui` |
| `@async` / `@parallel` / `@speed` | no equivalent; `.nyx` only (`06` §1.1) |

## Diagnostics introduced or fixed by this proposal

| Code | Meaning | Where raised |
|---|---|---|
| `NYX1004` | statement decorator does not resolve to a built-in directive | HIR, after resolution |
| `NYX1005` | more than one decorator on an extended statement | parser, at the second decorator |
| `NYX1006` | directive used on a target it does not support (placement) | HIR |
| `NYX1007` | statement form not permitted in this statement context | parser/HIR |
| `NYX1008` | assignment target is not a single target (chained, tuple, or multiple) | parser, before placement |
| `NYX1003` | value-directive target is annotated or augmented (existing code, now reachable) | HIR |
| `NYX1002` | semicolon-separated statement after a decorator (unchanged from `01`) | parser |

Codes are allocated in the `NYX1xxx` range, consistent with `01` §7.2. `NYX1003` keeps its meaning (augmented or annotated assignment); `NYX1008` covers chained and multiple-target forms. The two are disjoint.

## Introspection and tooling requirements

1. A `def`-form wrapper MUST preserve `__name__`, `__qualname__`, `__module__`, `__doc__`, `__dict__`, and set `__wrapped__`, so `inspect.signature` and `help()` behave. This is a hard requirement because `@display` is invisible in source otherwise.
2. A registration or marker directive MUST return the original callable unchanged, not a copy. `f is original` holds.
3. The formatter MUST print the decorator form for `DecoratedStmt` nodes and the `with` form for `With` nodes; it never rewrites one into the other.
4. The LSP must be able to answer "what directive is this" from the HIR binding, not from spelling.

## Test matrix (acceptance evidence)

| # | Test | Expected |
|---|---|---|
| T1 | `@display` on expression statement, exception raised inside | sink restored; exception propagates |
| T2 | `@display` on `for`, `break` inside | context exits once; loop exits normally |
| T3 | `@display` on `for`, exception inside | `__exit__` called once with the exception |
| T4 | `@display` on `def`, call twice | two fresh sinks; `__name__` preserved; `__wrapped__` set |
| T5 | `@database` on plain assignment | handle replaced by proxy; original closed at shutdown |
| T6 | `@database` on annotated/augmented, then on chained assignment | `NYX1003`, then `NYX1008` |
| T7 | user binds `display = my_logger`, then `@display print(1)` | `NYX1004`; `with display: print(1)` still works as Python |
| T8 | `@display @database db = connect(...)` | `NYX1005` |
| T9 | `@display` on `return` / `import` | `NYX1007` |
| T10 | `@display` on `async for` inside `async def` | `NYX1007`, with the `with display:` suggestion |
| T11 | `@web` route registered twice for same method+path | documented duplicate-route error (defined by `06`, not here) |
| T12 | `@parallel` on a function that writes a global | `NYX6501` certificate failure, unchanged |
| T13 | `@speed` shadowed by a user function | user function runs; build report says the hint was not applied |
| T14 | formatter round-trip of every decorated form | byte-identical source |
| T15 | `@display` on a generator or `async def` | `NYX6305` with the `with` alternative |

## Implementation consequences

1. **Parser:** unchanged except the post-decorator-list decision (D2) and the new `extended_stmt` production. No new expression grammar.
2. **HIR:** one `DecoratedStmt { decorator: Expr, target: Stmt, class: Execution | Value }` node; lowering emits `With` or `Assign(Call(D, rhs))`. `05` §3.2's single Decorator row becomes two rows pointing here.
3. **Runtime:** `display` must implement `__enter__`/`__exit__` *and* `__call__`; `database` must implement `__call__`. No other directive changes.
4. **Formatter/LSP:** rely on the parse AST node, which is preserved because lowering happens after the AST boundary.
5. **`@display` on generator/async functions** is rejected (T15): the wrapper would return a generator without executing the body, so the sink would cover creation rather than iteration. This is a limitation, not an accident; it is listed here so it is not discovered later as a bug.

## Explicit non-goals of this proposal

- user-defined statement decorators (still a compile error; `01:176` unchanged);
- statement decorators on `async for`/`async with` (v1.0);
- block decorators spanning multiple statements (the `with` form covers it);
- multiple decorators on one extended statement (NYX1005).

## Revisit criteria

Lift D2 (one decorator) if, and only if: (a) a concrete use case needs two built-in statement decorators on one statement, and (b) the specification defines enter-failure ordering and exception attribution for the mixed case. Absent both, the restriction stands.

## Open questions for the owner

1. **Accept D2 (one decorator per extended statement)?** Recommended. Alternative: allow N decorators of the same class with nested `with` / chained application; costs one more page of normative text and two failure-ordering rules.
2. **Accept the `@display` generator/async rejection (T15)?** Recommended for v1.0. Alternative: sink per `__next__`, which requires generator wrappers to proxy `send`/`throw`/`close`.
3. **Accept `NYX1005`–`NYX1008` allocations?** Recommended; they are new codes in an unused range and do not collide with the codes named in `01`/`06`.
