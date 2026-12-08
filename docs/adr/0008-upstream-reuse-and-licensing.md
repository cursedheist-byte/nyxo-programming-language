# ADR-0008: Upstream reuse, attribution, and licensing

- **Status:** Proposed; final license requires owner approval before public code.
- **Date:** 2026-12-07
- **Deciders:** Project owner
- **Supersedes:** none

## Context

NYXO will use CPython's grammar, test corpus, and behavior as a compatibility reference. It will link LLVM/Cranelift, use Rust crates, and (for AI) ship a sidecar with PyTorch and other libraries. Each has license obligations. The project also needs its own license.

Copying code without attribution or mixing incompatible licenses would create legal risk and undermine trust.

## Decision

1. **Project license:** Apache-2.0 is the proposal. It is permissive, includes an express patent grant, and is compatible with the planned dependencies. Final approval is required before Phase 1 code is published.
2. **CPython:** use the 3.13 grammar and tests as a reference and differential oracle under the PSF License 2.0. Do not copy implementation code into the runtime without a documented notice and license review. Include the PSF notice and attribute derived grammar/tests.
3. **LLVM:** Apache-2.0 with the LLVM exception; Cranelift uses the same exception. Preserve notices and comply with the exception terms for generated code.
4. **Sidecar and libraries:** PyTorch (BSD-3-Clause), LightGBM (MIT), Arrow (Apache-2.0), tokenizers (Apache-2.0), and other pinned packages are distributed under their own licenses. The installer and NOTICE file include them; NYXO does not relicense them.
5. **SQLite:** public domain; no license file required, but attribution is included as a courtesy.
6. **No GPL/AGPL code in the runtime or shipped binary.** A GPL tool may be invoked as an optional external process only if legal review confirms it does not create a derivative-work obligation; the default build does not depend on one.
7. **User packages and datasets:** the user is responsible for their licenses; NYXO records declared licenses but does not infer them.
8. **Dependency policy:** every new dependency requires a license check, a security review, and a NOTICE update. Unknown or non-commercial licenses are rejected by default.
9. **Test data:** only data with clear redistribution rights is committed. Public datasets used in tests are downloaded with checksums and licenses, or replaced with generated fixtures.
10. **Contributions:** a DCO or CLA decision is required before accepting external contributions; it is recorded separately.

## Consequences

**Positive**

- Clear legal footing for compatibility work and binary distribution.
- Patent grant protects users and contributors.
- Attribution builds trust with upstream projects.

**Negative**

- Apache-2.0 is incompatible with GPLv2-only code; some libraries cannot be linked.
- NOTICE and source-offer bookkeeping add release work.
- The AI sidecar's dependency tree is large and must be audited each update.

**Neutral**

- The final license choice may be MIT or dual-licensed; if so, this ADR is superseded and all notices are revisited.

## Alternatives considered

| Alternative | Why rejected |
|---|---|
| MIT | Simpler, but no express patent grant; weaker for a language runtime |
| GPL/AGPL | Restricts commercial adoption and conflicts with the ecosystem strategy |
| Proprietary | Undermines the open language/community goal |
| Clean-room, no CPython reference | Slower, more divergent, and still needs a test oracle |

## Revisit criteria

Before the first public release and before accepting outside contributions. Re-audit on every major dependency upgrade and at Phase 10.

## References

- [README](../../README.md)
- [02 — Python compatibility](../spec/02-python-compatibility.md)
- [07 — AI engine](../spec/07-ai-engine.md)
