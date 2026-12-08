# ADR-0005: Dialect model and extension syntax

- **Status:** Accepted for Phase 0 planning.
- **Date:** 2026-12-07
- **Deciders:** Project owner
- **Supersedes:** none

## Context

NYXO must run existing Python and add integrated features without forking the language into something that only looks like Python. Extensions need a place to live that does not silently change the meaning of valid Python code.

Three broad options existed: a new syntax that abandons Python compatibility, magic comments/imports that hide behavior, or a superset that combines new statement grammar where Python is invalid with ordinary decorator names that resolve to NYXO built-ins.

## Decision

Use two dialects selected by file extension:

- **`.py` — `python` dialect:** strict CPython 3.13 syntax and semantics; NYXO features only through explicit imports where a safe equivalent exists.
- **`.nyx` — `nyxo` dialect:** the same Python grammar plus extended statement-decorator syntax on non-`def` statements, `train NAME`, capability `call`, and `@async`, plus built-in directive objects used through Python's ordinary decorator syntax.

Rules:

1. No valid Python token sequence receives a new parse. New statement grammar begins where CPython raises `SyntaxError`; directives on `def`/`class` are ordinary decorator expressions whose resolved object is a documented NYXO built-in.
2. `train` and `call` are soft keywords: ordinary names and valid expressions using them are unchanged.
3. Directive names such as `web`, `display`, and `speed` resolve normally and can be shadowed; compiler behavior is guarded by the resolved object's identity or a proven binding.
4. `@async` is the sole spelling-based exception because `async` is a reserved keyword and `@async` is invalid Python. It is recognized only in `.nyx`, only as the sole decorator on a synchronous `def`.
5. There is no block-decorator syntax; use `with display.capture():` for multi-statement scopes.
6. Extensions lower to ordinary runtime calls and explicit contracts; they do not get a second execution semantics.

## Consequences

**Positive**

- Existing Python files can be renamed to `.nyx` and keep parsing; definitions continue to shadow built-ins.
- Adoption is incremental: start with `.py`, opt into `.nyx` for integrated features.
- Tooling has one AST/grammar with a dialect flag.
- Extension syntax is visible in the source, not hidden in comments.

**Negative**

- Two dialects mean two test matrices and documentation paths.
- Adding names to the `.nyx` builtin namespace can change a program that intentionally relies on `NameError`; this is a documented superset effect, not a guarantee for such probes.
- `@async` is an exception to the identity rule and must be documented prominently.
- `.py` files cannot use statement decorators or `train`; this may frustrate users who expect all features everywhere.

**Neutral**

- `.nyx` is not a separate language; the semantic contract is shared.

## Alternatives considered

| Alternative | Why rejected |
|---|---|
| New syntax only | Abandons the Python compatibility promise |
| Magic comments/imports | Hidden behavior, poor tooling, easy to ship accidentally |
| Fork the grammar broadly | Risks changing valid Python and multiplying incompatibilities |
| Require imports for every feature | Verbose, and statement syntax still needs a grammar extension |

## Revisit criteria

Revisit only if a proposed extension cannot be expressed without changing valid Python. In that case, prefer a library API over a new syntax.

## References

- [01 — Lexical and grammar](../spec/01-lexical-and-grammar.md)
- [grammar-extensions.ebnf](../spec/grammar-extensions.ebnf)
- [06 — Built-in features](../spec/06-builtins.md)
