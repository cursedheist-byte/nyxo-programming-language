# ADR-0002: Anchor compatibility to CPython 3.13

- **Status:** Accepted for Phase 0 planning.
- **Date:** 2026-12-07
- **Deciders:** Project owner
- **Supersedes:** none

## Context

NYXO promises Python syntax and semantics. "Python" is not a single frozen specification: grammar, stdlib behavior, and implementation details change across versions. The project needs one precise anchor for tests, documentation, and error messages.

Candidates were CPython 3.12, 3.13, and 3.14. 3.13 provides PEP 695 type parameters, PEP 701 f-string grammar, PEP 667 frame-locals behavior, and a stable, widely adopted grammar. 3.14 adds deferred annotations (PEP 649/749), template strings, and a new REPL, with a younger ecosystem and more semantic churn.

## Decision

Target **CPython 3.13.x semantics**, with the exact patch version pinned in the conformance harness and release reports.

- `sys.version_info` reports `(3, 13, patch, ...)`; `sys.implementation.name` is `nyxo`; `platform.python_implementation()` is `NYXO`.
- Compatibility is defined at four levels: L1 core language, L2 standard library, L3 CPython implementation details, L4 C ABI/extensions.
- L1/L2 are the v1.0 target; L3 is documented where observable but not promised; L4 is out of scope for v1.0.
- The NYXO dialect remains a superset built on the same 3.13 grammar.
- Upgrades are deliberate: a future version may move the anchor after a conformance campaign, never silently.

## Consequences

**Positive**

- A stable, modern grammar with the features users expect in 2026.
- A large ecosystem and test corpus for differential validation.
- PEP 667 and PEP 701 remove known compatibility ambiguities.
- Clear reporting: users know which Python behavior is being matched.

**Negative**

- Newer 3.14 features are not available in v1.0.
- Some libraries will require newer Python versions and will not be installable until the anchor moves.
- CPython patch-level behavior can still change; the harness must pin and test.

**Neutral**

- Reporting `3.13` while `sys.implementation.name == "nyxo"` is honest but will confuse code that checks `platform.python_implementation() == "CPython"`. That is a documented divergence, not a bug.

## Alternatives considered

| Alternative | Why rejected |
|---|---|
| CPython 3.12 | Older grammar and fewer modern features; no compelling stability advantage |
| CPython 3.14 | Newer semantics and deferred annotations add work before v1.0; ecosystem adoption is younger |
| "Python-like" without a version | Untestable and encourages silent divergence |
| Multiple anchors simultaneously | Multiplies the conformance matrix and confuses users |

## Revisit criteria

Review annually after v1.0. Move the anchor only with a published compatibility report, a migration note, and a full conformance run. Never change semantics in a patch release.

## References

- [02 — Python compatibility](../spec/02-python-compatibility.md)
- [01 — Lexical and grammar](../spec/01-lexical-and-grammar.md)
