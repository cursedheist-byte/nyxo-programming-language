# Architecture decision records

ADRs record decisions that are expensive to reverse, the alternatives considered, and the conditions under which the decision should be revisited. They are normative for implementation unless a later ADR supersedes them.

Phase 0 records are **accepted for planning**; the project owner's formal sign-off and the license decision remain open.

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-implementation-language-rust.md) | Implement the compiler and runtime in Rust | Accepted for planning |
| [0002](0002-python-3-13-semantics-target.md) | Anchor compatibility to CPython 3.13 | Accepted for planning |
| [0003](0003-tiered-execution.md) | Tier 0 interpreter, Tier 1 Cranelift, Tier 2 LLVM, AOT | Accepted for planning |
| [0004](0004-memory-model-refcount-cycle-gc.md) | Non-moving objects, reference counting, cycle collector, 16-byte values | Accepted for planning |
| [0005](0005-dialect-model-and-extensions.md) | `.py` strict Python; `.nyx` superset with constrained extensions | Accepted for planning |
| [0006](0006-ai-engine-python-sidecar.md) | AI training in a pinned Python/PyTorch sidecar | Accepted for planning; revisit after Phase 8 |
| [0007](0007-concurrency-single-threaded-semantics.md) | GIL-equivalent execution lock; opt-in checked parallelism | Accepted for planning |
| [0008](0008-upstream-reuse-and-licensing.md) | Upstream reuse, attribution, and proposed Apache-2.0 license | Proposed; owner approval required |

## Adding an ADR

1. Use the next four-digit number and a short kebab-case title.
2. Include status, date, context, decision, consequences, alternatives, revisit criteria, and references.
3. Link it from this index and from any specification section it governs.
4. Never rewrite an accepted ADR's decision; supersede it with a new ADR that links back.
