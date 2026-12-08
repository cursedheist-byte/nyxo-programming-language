# Parser recovery rules (A of the second-level review)

> **Status:** PROPOSED. Normative supplement to [grammar-corrections.ebnf](grammar-corrections.ebnf) and [decorator-semantics.md](decorator-semantics.md). It adds no syntax and changes no decision; it fixes the *procedure* the first-level package left implicit. Original specifications are unmodified.
> **Resolves:** A of the second-level review (recovery for `NYX1005`, `NYX1007`, `NYX1008`; spans; precedence; P4 coverage).
> **Reads with:** [critical-findings-resolution.md](critical-findings-resolution.md) (P4) and [second-level-review-corrections.md](second-level-review-corrections.md) (register).

## 1. Why this document exists

The first-level package named three shape diagnostics and left their *production* undefined. A parser implementer could satisfy every sentence of it and still emit `NYX1005` where the next implementer emits `NYX1008`, or emit two diagnostics for one syntax error. That is not implementation freedom: it changes the diagnostic set, and the diagnostic set is tested (P9), fuzzed (P8), and deoptimized on by tooling.

Two rules make recovery decidable:

1. **One primary diagnostic per malformed statement.** Later diagnostics in the same recovery region are pre-existing CPython-level errors marked `secondary`, never new codes. If two *new* codes compete for one statement, the earlier stage wins (§8).
2. **A diagnostic is emitted only after the statement has been consumed to a checkpoint.** The parser never reports into a half-consumed statement, so recovery is the same for every diagnostic and is decided by the checkpoint table (§3), not by the diagnostic.

## 2. Terminology

| Term | Definition |
|---|---|
| **Lenient parse** | The mode used while a statement is under suspicion. Violations of the §5 shape rules and of the §7 placement rules are *recorded on the statement*, not emitted, and consume nothing extra. |
| **Check D** | On the first logical-line NEWLINE after the opener: the decorator list is longer than 1 **and** the target is not a definition. |
| **Check T** | At the statement start: the computed target is not an `extended_stmt` alternative. |
| **Check S** | In `plain_assignment`: the chain has more than one `=` **or** the target is not `single_target`. |
| **Recovery region** | From the statement opener to its §3 checkpoint, inclusive. |
| **Dictionary** | The ordered list in §6.1: the complete set of directives for diagnostics only. It is not an authoritative name set. |
| **Pre-pass** | A lookup-only walk of the statement's own text (no execution) that answers “`display` is written anywhere in this statement” (§5.2). |

## 3. Checkpoint table

Recovery needs one function. `C(T)` is the next token index the parser resumes from after a malformed target `T`.

```text
C(T):
  if T is a plain block compound statement (if/while/for/try/with/match):
      return index of the first token of the next statement at the
             same indentation, after skipping the whole block body
             (the block may be partially parsed; skip by INDENT/DEDENT depth)
  else:
      return index of the token after the first logical-line NEWLINE
             at or after the statement start, skipping bracketed NEWLINEs
```

Bracketed newlines never count: `@display share(f(),\n  g())` is one statement. A continuation-only region (one whose first line ends while a bracket is open) is not a checkpoint; the scan continues.

| Diagnostic | Checkpoint the parser resynchronizes at | Rationale |
|---|---|---|
| `NYX1005` | `C(T)` for the statement after the decorator list | the whole decorated statement is invalid; do not repair it as a Python decorator list |
| `NYX1007` | `C(T)` | the target cannot carry the directive; keep its own recovery so inner errors (e.g. a missing colon) stay attributable to the target |
| `NYX1008` | `C(T)`; for a plain compound target, also the compound's **header** before the body is parsed | the target shape is wrong before the body is known; the body is then parsed normally |
| `NYX1003`/`NYX1006` | none in the parser — HIR decides after a successful parse | placement depends on the resolved directive; the parse tree is valid |
| `NYX1002` | `C(T)`, as `01` §5.3 already states | unchanged from the first-level package |

## 4. Multiple statement decorators — `NYX1005`

For `@D1 @D2 <target>`, where `<target>` is **not** `def`/`class`/`async def`.

| Aspect | Rule |
|---|---|
| Recognition | Two consecutive complete decorators: `'@' <expr> NEWLINE` at the same statement start. The definition test happens at the NEWLINE of the **last** decorator line, so `@a\n@b\ndef f(): ...` is a Python decorator list of length 2 (no check D) and `@a\n@b\nx = 1` is `NYX1005`. |
| Consumption | Decorators 1..n fully; the target in lenient mode (§5); `C(T)`. Covered bytes are exact. |
| Primary span | **Opener to end of the second decorator line** (its NEWLINE exclusive; the definition test needs that line's last token). It is one diagnostic, not one per extra decorator. |
| Secondary spans | Failure 1: the *first* decorator line (`note: the supported form has exactly one statement decorator`). Failure 2: the second decorator line (`note: this decorator is not supported here`). |
| Precedence | **First**, `NYX1001` (`.py` dialect: the form is not a Python decorator list, so the dialect gate fires before any shape check). Then `NYX1002` (semicolon on a decorator line — a decoration of the malformed decorator, not of the target). Then `NYX1005`, before any target-derived code. |
| Precedence within failure 2 | If the target is not an `extended_stmt` alternative, failure 2 is **`NYX1005`, not `NYX1007`**. One decorator is rejected today for the same reason diamond C would be; two do not change the reason. `NYX1007` describes a statement form, and a rejected decorator list never becomes one. |
| Recovery | Consume decorators 1..n and the target; resynchronize at `C(T)`. Do not repurpose the list as a Python decorator list. Errors inside a decorator expression or inside the target are `secondary`. |
| Determinism | The emitted code does not depend on which extra decorator is “the second”; the primary span always ends at the second decorator. P7 holds. |

```nyxo
@display @database
db = connect("app.db")          # NYX1005, primary 1:1-2:12

@display @speed @test
x = 1                          # NYX1005, primary 1:1-3:10 (ends at line 2)
```

## 5. Unsupported placements — `NYX1007`

### 5.1 Check T — the target cannot carry a statement directive

| Aspect | Rule |
|---|---|
| Recognition | Exactly one decorator, and the token after the decorator's NEWLINE does not begin any `extended_stmt` alternative. |
| Consumption | The decorator, then the target parsed leniently to `C(T)`. |
| Primary span | The **first token of the target name**. |
| Secondary span | The **decorator line**, its `@` to the end of its expression, same line. |
| Recovery | `C(T)`. A compound CPython statement among the excluded ones (`async for`, `async with`) is still consumed as a block. |
| Notes | The note must offer the `.py` spelling when one exists. |

| Target the parser sees | Message shape |
|---|---|
| `return`, `yield`, `raise`, `import`, `from`, `del`, `assert`, `pass`, `global`, `nonlocal`, `break`, `continue` | “`@<written>` does not apply to a `<keyword>` statement” |
| `async for`, `async with` (inside `async def`) | “… does not apply to `async for` in v1.0” + note: use `with <name>:` inside the loop |

### 5.2 Check S — the value form's right-hand side needs its directive's own name

This is the one target-derived check, and it is deliberately narrow.

- **Recognition.** A `plain_assignment` parsed leniently, with a target that is provably a value directive's target (§5.3), whose **value expression** contains a **plain load** of a name written identically to one of the two value directives (`database`).
- **Consumption.** None beyond the conventional `C(T)`.
- **Primary span.** The name reference, not the statement.
- **Secondary span.** The decorator line.
- **Recovery.** `C(T)`; the statement is discarded and not lowered.
- **Why it must exist.** `@database db = database(connect("app.db"))` is exactly the `.py` equivalent this package recommends ([decorator-semantics.md](decorator-semantics.md) §`.py equivalents`). Silently compiling it would make an extended statement evaluate the RHS twice, which contradicts *exact-once* ([directive-binding-semantics.md](directive-binding-semantics.md) §4). Rejecting it is the only honest option and it costs no new code.
- **What counts as a load.** A pre-pass, not execution: identifier references in the statement's own text that are not preceded by `.`, not attribute names, not string/token payloads. A load that is provably a rebinding (`database = ...` first) still triggers the check: the parser does not guess the runtime value. A load through an attribute (`mod.database(...)`) does not trigger it.

```nyxo
@database
db = database(connect("app.db"))   # NYX1007 at the `database(...)` load

@database
db = connect("app.db")             # accepted (NYX1006 for a user directive only)
```

### 5.3 The directive dictionary (diagnostics only)

Ranking used by checks D and S. It is an ordered list used for *diagnostic wording only*. It is **not** an authoritative name set: whether a name is the built-in directive is decided by identity at runtime (§4 of the binding document). A user object bound to one of these names is a dictionary hit for wording and an identity miss for behavior.

| Rank | Written spelling | Statement form | Definition form |
|---|---|---|---|
| 1 | `display` | execution | wrapper |
| 2 | `database` | value | none |
| 3 | `web`, `test` | none | registration |
| 4 | `parallel`, `ui`, `gpu`, `speed` | none | marker |
| 5 | `async` | none | wrapper (keyword; cannot be a user binding) |

Explicit consequences of the distinction, so no reader concludes the dictionary is a name list:

- `@speed` on `x = 1` is `NYX1007` **even when `speed` is a user object**; the recommendation is `speed(x = 1)`, which is not even a Python expression, so no replacement is offered.
- `@<dictionary name>` on `if`/`for`/`while`/`try`/`with`/`match`: the **only** accepted form is `@display` (§6).
- Neither the dictionary nor the accepted-form rule is an extension point: adding a directive is a specification change, by the arms-length rule that identity is runtime.

## 6. Chained and tuple assignment targets — `NYX1008`

### 6.1 Header check versus target-shape check

Two different things are being said and they must not share a code:

| Situation | Code | Stage |
|---|---|---|
| The statement is a compound with an `@` on it and that compound is not a display form | `NYX1007` | parse |
| The statement is an ordinary assignment whose *target shape* is not one single target | `NYX1008` | parse |
| The *assignment form* itself is annotated or augmented | `NYX1003` (value) or `NYX1006` (execution) | HIR |

### 6.2 Check D — decoration of an unsupported compound

Recognition: on the first logical-line NEWLINE after the decorator, the accumulated decorator list is non-empty **and** the target token is not `def`/`class`/`async def` **and** the statement is a block compound (`if`/`while`/`for`/`try`/`with`/`match`).

| Aspect | Rule |
|---|---|
| Consumption | Decorator list, compound header, whole body (parsed normally), `C(T)`. |
| Primary span | The **first token of the compound's header** (the keyword), not the decorator. |
| Secondary span | The decorator line. |
| Accepted forms | One decorator, written `display`, and the compound is not `async for`/`async with`. Accepted forms are fixed by the grammar; there is no second look. |
| Why it is checked here | The decorator comes *before* the header, so a diagnostic emitted at the decorator would name the directive while pretending to know the target. Waiting for the NEWLINE is one token of state and always names the real target. |

```nyxo
@display
if ready:           # accepted: display form
    go()

@speed
while going:        # NYX1007, underlines `while`
    step()
```

### 6.3 Check S — target shape

| Aspect | Rule |
|---|---|
| Recognition | `assignment` after lenient parsing with more than one top-level `=`, or whose left-hand side is not `single_target` (the subset of `single_target`: `NAME`, `attribute`, one-level subscript). Without a decorator this is an ordinary CPython-syntax statement and gets **no** `NYX1008`. |
| Consumption | The whole statement, tuple targets and all; `C(T)`. |
| Primary span | The **whole target** (`a = b` for a chain, `a, b` for a tuple), not the statement. |
| Secondary span | The `@` decorator line. |
| Recovery | `C(T)`. `a, b = f()` and `a = b = f()` inside a larger malformed statement must not desynchronize the enclosing block: the scanner skips to the first logical-line NEWLINE, so it may resynchronize at the next statement. |
| Relation to `NYX1003` | Disjoint by shape: a chain or tuple has no `:`/`+=` and is `NYX1008`; an annotated or augmented assignment has a single target and is `NYX1003` or `NYX1006`. Closing (a) of the first-level package's dependency chain depends on this being true of the *implementation*, not only of the table. |

## 7. Error precedence (normative order)

Applied in this order; the first rule that applies decides the primary code. Later rules may add `secondary` diagnostics, never a second primary code for the same statement.

| # | Condition | Code / action |
|---|---|---|
| 0 | `.py` dialect and any NYXO-only production is involved | `NYX1001`, then stop |
| 1 | Lexical, indentation or bracket errors in the statement | the lexical code, then stop (§3 recovery still applies) |
| 2 | The parser's length limit is hit | `NYX1090`, then stop |
| 3 | A decorator line ends with `;` | `NYX1002` |
| 4 | `train`/`call` written where the two-token rule fails | none; it is an ordinary Python parse |
| 5 | Decorator list length greater than 1 and the target is not a definition | `NYX1005` (§4) |
| 6 | Exactly one decorator, and the target is a block compound that is not the display form | `NYX1007` (§6.2) |
| 7 | The target cannot carry a directive at all (§5.1) | `NYX1007` (§5.1) |
| 8 | Target shape is not one single target (§6.3) | `NYX1008` |
| 9 | The value form's RHS loads its directive's own name (§5.2) | `NYX1007` |
| 10 | The statement parses | no parser diagnostic; HIR decides `NYX1003`, `NYX1004`, `NYX1006` |
| 11 | The statement does not parse for ordinary Python reasons | the ordinary syntax error at its own position |

Two consequences worth stating because they are not obvious:

- Rule 5 precedes rule 7, so `@a @b return 1` is `NYX1005`, not `NYX1007`.
- Rule 6 precedes rule 8, so `@speed for a, b in rows:` is `NYX1007`, not `NYX1008`: the placement is wrong before the loop target is examined. `NYX1008` is reachable only on an **assignment**.

## 8. What recovery must produce, and what it must not

| Requirement | Statement |
|---|---|
| No execution | Recovery is for diagnostics only; any error suppresses compilation of the unit (`01` §7.1). |
| No re-diagnosis | A region already claimed by a diagnostic is not scanned for the later checks of §7. |
| No silent acceptance | A statement consumed leniently is never lowered, even if no code is finally emitted for it. |
| Progress | Every recovery path advances the cursor past at least one token, and `C(T)` is monotone. This is the mechanical guarantee behind P8's “no hang” requirement. |
| Bounded lookahead | The parser holds at most 2 tokens of lookahead, plus “inside a block” and “decorator list open” state. |
| Determinism | The same input produces the same codes, spans and order on every run (P7). |
| LSP usability | Primary spans are worth underlining; secondary spans are informative and may point at a different line. |

## 9. Test categories for P4

The first-level P4 required, for every production: positive, dialect-gated, **shadowed**, misuse. That reads well except that *shadowed* is meaningless for productions which cannot contain a name. Requiring it manufactures a test the parser cannot fail, which is worse than a gap. P4 is therefore restated as:

> **P4 (corrected).** Every production `P` in `grammar-corrections.ebnf` has at least one test in every **applicable category** of §9.2, and at least one test in every category of its own §9.5 cell. The coverage matrix is generated from the grammar file. A category is marked *not established* for `P` only with a written reason, and each such entry fails the gate if the reason names a feature the grammar file actually contains.

### 9.1 Categories

| Code | Category | Any production? |
|---|---|---|
| `POS` | accepts the construct, binds the expected node | yes |
| `GATE` | accepts in `nyxo`, rejected in `python` **if** the construct cannot occur in valid Python | if the construct can occur in valid Python, `GATE` becomes a `SHADOW`/`NEG` entry instead |
| `SHADOW` | a same-spelling construct that is valid Python parses identically (`train = 1`, `call(x)`, `@web def f()`) | **no** — a production that contains **no identifier** cannot shadow |
| `NEG` | a near-miss is rejected | no — a production whose shape is purely structural has no name to near-miss, but it still has a structural near-miss; see the note |
| `MISUSE` | the production parses and a later stage produces the documented diagnostic | if the surrounding rule can be violated (an assignment can be mis-shaped; a `match` header cannot) |
| `REC` | a malformed instance recovers at `C(T)` and emits the code decided by §7 | if recovery is defined for the production |
| `SPAN` | every node built by the production has a span inside the file and covering its tokens | yes |

`SHADOW` is the category that motivated this section. Naming a production whose only content is a nonterminal which cannot appear in valid Python, or which contains no `NAME` token, and demanding a shadowing test is demanding a test with no possible failing input.

### 9.2 Applicability rule

A production `P` is **shadow-applicable** iff `P` mentions a `NAME` terminal and a substitution of that name yields a valid-Python statement or expression. By that rule, over the productions the package adds:

| Production | Shadow-applicable | Why |
|---|---|---|
| `train_stmt` | yes | `train = 1`, `train(x)`, `train.x` |
| `capability_expr` / `capability_callee` | yes | `call(x)`, `call (f)(x)`, `call[0]`, `call.foo()` |
| `async_directive_def` | yes, one test in total for both dialects | `@async` is the single spelling exception, already covered by the grammar split |
| `extended_decorated_stmt` / `statement_decorator` | yes | `@web def f()` and `@display` on a decorated `def` |
| `plain_assignment` | yes | unchanged Python assignment |
| `annotated_assignment` / `augmented_assignment` | yes | unchanged Python; accepted then rejected in HIR |
| `expression_only_stmt` | yes | unchanged Python |
| `extended_stmt` | covered through its alternatives | no test of its own; an alternative is exercised by every `POS` case |

### 9.3 Gate

The gate is mechanical: a generated matrix with one row per production and one column per category. A missing cell is a failure; a cell marked *not established* must carry a reason; a reason of the form “this production cannot appear in valid Python” is rejected by the generator, because it is only legal for `SHADOW` and only when `P` contains no `NAME`.

### 9.4 Mapping to the first-level P4

The first level's four categories map as `positive → POS`, `dialect-gated → GATE`, `shadowed → SHADOW`, `misuse → MISUSE`, plus two that were implied but unstated: `REC` (because this document defines it) and `SPAN` (because `01` §9 criterion 4 needs a per-production witness). No acceptance criterion is weakened: every first-level category is retained wherever it is applicable.

## 10. Acceptance criteria

| # | Criterion | Measurement |
|---|---|---|
| A1 | Checks are implemented once | one function per check (`D`, `T`, `S`) and a code-structure test that fails on a second implementation |
| A2 | Precedence | a committed case table with one case per row of §7 plus one case for each “two rules compete” note; 100% match |
| A3 | Recovery | for each `REC` case, the token index the parser resumes from equals `C(T)`; fuzzing shows no hang (P8) |
| A4 | Spans | each diagnostic case asserts primary and secondary spans byte-exactly |
| A5 | One primary per statement | a test asserts exactly one primary diagnostic per malformed statement in the case table |
| A6 | No silent execution | recovered statements appear in no MIR; a test checks the HIR for their node ids |

## 11. Open questions for the owner

| # | Question | Recommended | Consequence if declined |
|---|---|---|---|
| 1 | Accept the check D / check T / check S split, with `NYX1005` before any target-derived code? | yes | the case table of §7 has no single answer for `@a @b return 1` |
| 2 | Accept §5.2 (rejecting `@database db = database(...)` as `NYX1007`)? | yes | the `.py` equivalent recommendation becomes a trap |
| 3 | Accept the §9 P4 restatement? | yes | the gate contains tests that cannot fail |
| 4 | Accept “Opener to end of second decorator line” as the `NYX1005` primary span? | yes | an underline covering the target contradicts “reject the decorator list” |

## 12. What this document does not do

- It does not amend `docs/spec/*`. The sentences it would replace are listed in [second-level-review-corrections.md](second-level-review-corrections.md) §14.
- It does not choose an error-recovery algorithm beyond `C(T)`; how to re-parse the statement leniently is an implementation detail with no observable difference.
- It makes no claim that any of this was tested against a parser; none exists.
