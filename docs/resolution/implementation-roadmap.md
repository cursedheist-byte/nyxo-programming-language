# Implementation roadmap: from this repository to a running NYXO program

> **Status:** PLANNING INPUT. No step below has started. This document changes no gate and authorises no work.
> **Basis:** the phase gates in [10-roadmap.md](../spec/10-roadmap.md) and `requirements-traceability.yaml`, the open decisions in [approval-sheet.md](approval-sheet.md), and the repository inventory in [implementation-readiness-audit.md](implementation-readiness-audit.md).

## 1. The two milestones that matter

| Milestone | What it means | Phase | Gate reference |
|---|---|---|---|
| **S0 — Hello World by interpretation** | `nyxo run hello.nyx` prints `Hello, World!` and exits 0 | Phase 2 | 10 §§5 exit criterion 1, restricted to one program |
| **S1 — Hello World as a native binary** | `nyxo build hello.nyx` produces an executable that runs with no NYXO, Python or LLVM installed | Phase 3 | 10 §§6 exit criterion 1 |

S0 is the first honest answer to “does NYXO work”. S1 is the first honest answer to “is NYXO fast, independent, and a real compiler”.

## 2. Phase dependencies, as recorded by the roadmap

| Phase | Depends on | Why |
|---|---|---|
| 0 | — | specification |
| 1 | 0 | the parser encodes the grammar |
| 2 | 1 | an interpreter needs an AST |
| 3 | 2 | the AOT backend is validated against the interpreter's output |
| 4 | 3 | the JIT shares the MIR the AOT backend defines |
| 5 | 2 | full runtime objects are needed by both 3 and 4 |
| 6 | 5 | stdlib needs the full object model |
| 7 | 6 | built-ins build on the stdlib |
| 8 | 6 | the AI engine is a library consumer |
| 9–10 | all | ecosystem and release |

## 3. From the current state to S0 (Hello World by interpretation)

| # | Step | Deliverable | Acceptance test |
|---|---|---|---|
| S0.1 | Close Phase 0: owner approves the 13 decisions, the licence decision, and the review verdict | signed approval sheet; ADRs 0009–0022 filed from the register | the approval sheet has no `_pending_` field |
| S0.2 | Create the Rust workspace: `Cargo.toml`, pinned toolchain file, CI skeleton | a workspace that builds an empty binary | `cargo build` succeeds on the pinned toolchain, in CI |
| S0.3 | **Spike** the Tier 1 rooting question under D5 and D6 | a spike report answering C1–C10 or failing them explicitly | JIT-01 is closed by evidence, or ADR-0012 is re-decided |
| S0.4 | Phase 1: source map, tokenizer, Unicode/indentation, f-strings | `nyxo check --parse-only` | 10 §§4 criteria 1–8: corpus parity, span round-trip, 24 CPU-hours of fuzzing, no panic |
| S0.5 | Phase 1: recursive-descent parser and AST with stable spans | the same command, on full Python 3.13 syntax | same gate |
| S0.6 | Phase 1: the NYXO extensions — `train`, `call`, statement decorators, `@async` | extension tests per [parser-recovery-rules.md](parser-recovery-rules.md) | every production covered in its applicable categories (D4) |
| S0.7 | Phase 2: HIR and name resolution | nothing user-visible yet | a lowered program can be printed back |
| S0.8 | Phase 2: `Value`, object header, the three immediate kinds | a unit test suite | `size_of::<Value>() == 16` and a tag-partition test, per ADR-0011 |
| S0.9 | Phase 2: strings, lists, dicts, tuples, slices, exact int/float | objects usable from tests | arithmetic differential tests against CPython |
| S0.10 | Phase 2: the Tier 0 bytecode VM — calls, conditionals, loops | executes the subset | Phase 2 differential subset (100+ programs) byte-for-byte on stdout and exit status |
| S0.11 | Phase 2: `nyxo run`, `nyxo repl`, `nyxo check` | the CLI exists | `nyxo run hello.nyx` prints and exits 0 |
| S0.12 | Phase 2: RC plus a first cycle collector, frames for tracebacks | GC that does not free live objects | refcount-balance and cycle tests in debug builds |

### 3.1 The irreducible minimum for Hello World

`print("Hello, World!")` needs, in strict dependency order:

| # | Capability | Because without it |
|---|---|---|
| 1 | a tokenizer and a parser for one statement and one call expression | there is no program |
| 2 | an AST with spans | there is nothing to execute |
| 3 | name resolution for a global call | `print` is not yet a known object |
| 4 | a `str` object type and its literal form | the argument is a string |
| 5 | a `Value` layout capable of holding a heap pointer | the string must be reachable by the collector |
| 6 | a call protocol to a built-in function | nothing is called |
| 7 | `stdout` and process exit status | there is no output |
| 8 | a frame stack, or at least one frame | a built-in call needs somewhere to return from |
| 9 | an entry point that reads a file and runs it | there is no process |

Notice what is **not** required for Hello World: the JIT, the AOT backend, type inference, the AI engine, `@web`, `@database`, `@ui`, and any optimisation. Hello World is a Phase 2 artifact with the interpreter and cannot arrive before it, whatever is prototyped earlier.

## 4. From S0 to S1, and why S1 is the real compiler test

| # | Step | Acceptance test |
|---|---|---|
| S1.1 | Phase 3: MIR with explicit ownership and safepoints, plus a verifier | the verifier rejects a hand-corrupted MIR fixture |
| S1.2 | Phase 3: LLVM AOT backend for the Phase 2 subset | `nyxo build hello.nyx` on three OSes |
| S1.3 | Phase 3: runtime linking and startup/shutdown | the binary runs with no NYXO, Python or LLVM installed |
| S1.4 | Phase 3: DWARF/PDB line mapping | a deliberate division-by-zero maps to the right source line |
| S1.5 | Phase 3: reproducible builds | the CI double build is byte-identical, or the non-reproducible input is named |

## 5. Blockers, classified

| Class | Blocker | Who unblocks it |
|---|---|---|
| **Decision** | five Phase-1-gating decisions (D1, D2, D3, D4, D12) | the owner, via [approval-sheet.md](approval-sheet.md) |
| **Decision** | the licence is `unresolved`; `open_decisions` lists it as blocking phases 1 and 10 | the owner |
| **Decision** | the independent review's verdict is “approved with conditions”; conditions not yet formally accepted | the owner |
| **Decision** | D5/D6 must precede any spike | the owner, via [cranelift-spike-decision-brief.md](cranelift-spike-decision-brief.md) |
| **Evidence** | C1, CA, C5a — root preservation and the ABI observation | the spike (S0.3) |
| **Evidence** | F3 — worker entry-point parity | Phase 7 |
| **Environment** | no Rust toolchain and no LLVM installed where this package was written | whoever schedules implementation |
| **Scope** | PERF-01 envelope targets are still unvalidated | the owner, before the perf workstream |

## 6. What the audit answers, in one table

| Statement | Answer |
|---|---|
| Does a Hello World program exist? | **No.** There is no `.nyx` file and no executable. |
| Could one be written today and run? | **No.** Nothing in the repository can read or execute it. |
| Is the design complete enough to implement? | **Yes for the front end**, once five decisions are approved. The Tier 1 rooting question still needs a spike before Phase 4. |
| Does documentation completeness imply readiness? | **No.** The audit found 0 of 53 requirements `implemented` and 0 `verified`. |
| What would a real progress number be? | Not computable. This roadmap counts steps and gates, and states no percentage. |

## 7. Summary table

| Milestone | Reached today | Blocked by |
|---|---|---|
| Phase 0 closed | no (documents pass; sign-off pending) | owner approvals |
| Phase 1 parser | no | five decisions plus workspace bootstrap |
| S0 Hello World by interpretation | no | Phases 1 and 2 in full |
| S1 native binary | no | Phases 1–3 |
| Anything using `@web`, `@database`, `@ui` | no | Phase 7 |
| Anything using the AI engine | no | Phase 8 |
