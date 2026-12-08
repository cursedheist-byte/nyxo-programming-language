# Directive binding semantics (B of the second-level review)

> **Status:** PROPOSED. Binding contract referenced by [decorator-semantics.md](decorator-semantics.md) D3/D4/D5 and by ADR-0010. It adds no syntax and no directive.
> **Resolves:** B of the second-level review (compile-time identity, runtime lookup, rebinding, exact-once, capture versus identity verification, aliases and imports).
> **Depends on:** [parser-recovery-rules.md](parser-recovery-rules.md), §5, for the two-way split between “so the syntax is legal” and “so the semantics are correct”.

## 1. The question being answered

`01` §5.2 says NYXO “does not reserve the identifier `web`” and resolves names by Python's rules, but it never says what “is the built-in directive” is compared against, at compile time or at run time; nor what happens when the name is rebound between module load and use; nor whether the decorator expression is evaluated once or twice. Those questions decide whether the feature is cheap or subtle, and they cannot be answered after the compiler exists.

## 2. The two layers, separated

| Layer | Question | Answer | Cost of getting it wrong |
|---|---|---|---|
| **Identity** | may this syntax exist here at all? | parser and HIR | a program compiles that has no meaning |
| **Binding** | which object runs? | ordinary Python lookup | a program runs something the user did not write |

The syntax is invalid Python, so a *spelling* rule for extended statements is a dialect rule, not a semantic one, and cannot break P2. What can break P2 is attaching semantics to a spelling. Therefore the syntax is decided by the wrote-it-this-way rule, and the semantics are decided only by the identity test. The two use different sources of truth and are kept apart below.

## 3. Compile-time directive identity

| Stage | Rule |
|---|---|
| Parser | Reads `statement_decorator ::= '@' named_expression NEWLINE`. It resolves nothing and rejects nothing by spelling. |
| Parser, shape only | `NYX1005` needs an unambiguous message, so it consults the **directive dictionary**: an ordered list used for diagnostics only, never as a name set. |
| Parse-AST marker | Every `DecoratedStmt` carries a boolean `dictionary_written` (the written decorator is in the dictionary). No name comparison in lowering, HIR or the runtime. |
| HIR | Resolves through the scope graph. A module-level store to a dictionary name is recorded as a *claim*, never a verdict: the name may legitimately be a user function. |
| Lowering | Emits the same unbound code for every decorator (§4). Not keyed on the resolved binding, not keyed on spelling. |

Consequences: the compiler can never disagree with the runtime about identity, because the compiler never forms an opinion that affects the emitted code. `nyxo check` is a tool, not an execution path (§9).

## 4. Runtime lowering is one expression, evaluated once

```text
class A (execution, e.g. display)   @D <stmt>   ->   with D: <stmt>
class B (value,     e.g. database)  @D v = e    ->   v = D(e)
```

Replacing the `@` by `with D:` or `D(e)` is the entire transformation. Downstream the directive is an ordinary object used by ordinary code, including CPython's own decorator machinery for `def` and `class`, where no rule of this document applies at all.

## 5. Runtime lookup

Lookup is Python's: the decorator expression is evaluated at the statement's position, in its scope, at the moment it executes, before the target's own effects (§7). No caching, no inlining, no snapshot at import.

| Situation | What runs |
|---|---|
| resolves to the built-in directive and nothing rebound it | the documented semantics (D3/D4 of the decorator document) |
| resolves to anything else, including a user object with the same name | ordinary Python: `with U:` and `U(e)` |
| the built-in is rebound (`display = my_logger`) | whatever `my_logger` does, exactly as the `.py` spelling would. See §6 for the static half |

The two branches are ordinary Python, so the only thing the specification must get exactly right is the emitted code.

## 6. Rebinding

| Rebinding | Behavior | Rationale |
|---|---|---|
| `display = other` at module level in a `.nyx` file | executes `other`; `nyxo check` reports `NYX1004` and states that `other` will run | matches Python; the object model is the compatibility contract |
| same, comparing against the `.py` projection | identical | `01` §5.2 exists to preserve this |
| alias bound to the built-in (`my_logger = display`) | executes as the built-in | identity, not spelling; §5.2's exact promise |
| the same alias direction reversed | `NYX1004` | dictionary hit, identity miss |
| an `@display`-annotated local name | `NYX1004` | local lookup cannot reach the module built-in; the message never claims the name is undefined |

## 7. Exact-once evaluation

In both classes the decorator expression is evaluated exactly once, and that object is the one that runs.

| # | Binding | Advantage | Disadvantage or cost | Verdict |
|---|---|---|---|---|
| 1 | Evaluate the decorator expression exactly once, before the RHS | observable identity; monkey-patching (`database = mock`) is honoured on the next iteration | none found | adopted |
| 2 | Evaluate once at first use and reuse | slightly cheaper | differs from the `.py` equivalent in unobvious ways; hides monkey-patching | rejected |
| 3 | In the value form, evaluate the RHS first | conforms to one sentence at `01:172` | makes the two orders observably different once the RHS rebinds the directive | superseded by rule D4 of the decorator document, which reads that sentence as application order; left here so the ruling is visible |
| 4 | Evaluate the decorator, then the RHS, then call | exact-once; matches the reading of `@a x = value`; the `NYX1004` check can run before the RHS | one documented order | adopted |

## 8. Aliases and imports

| Form | Runs as |
|---|---|
| `from nyxo.display import display as log`, then `@log` | identity holds: the alias resolves to the directive object |
| `import nyxo.display as display`, then `@display` | a module object; the value form calls it and raises `TypeError` as ordinary Python |
| a star import that bound the directive | identity holds |
| a star import that bound something else | identity fails, ordinary Python applies |

One line covers all of them: the object must be the directive object, or the code is ordinary Python. No special case, and no way to affect P2.

## 9. The parity argument, stated once

A `.py` equivalent exists for every statement form (`with display: <stmt>`, `db = database(...)`). The NYXO form is valid only in `.nyx`, so the question of whether a `.py` file behaves the same has no subject: there is no `.py` spelling of it. What must be equal is the emitted code, and it is, by §4.

The one place a user can observe a difference is a static tool: `nyxo check` resolves identities and reports `NYX1004` for a rebinding even though the runtime would execute the user object. That report is a warning: the compiler does not refuse the program. Criterion B6 below makes that observable.

## 10. Acceptance criteria

| # | Criterion | Measurement |
|---|---|---|
| B1 | One lowering, name-independent | a code-shape test shows a custom decorator and the built-in lower to the same shape |
| B2 | Exact-once | an evaluation counter shows one evaluation per executed statement, both classes, including inside a loop |
| B3 | Rebinding parity | `display = other` gives a program whose output equals the `.py` projection's |
| B4 | Aliases | `log = display`, then `@log`, behaves as `@display`; asserted on identity and on behavior |
| B5 | The compiler never knows | with the dictionary removed from HIR, lowering and the runtime, everything except diagnostics still compiles the same code |
| B6 | Honest diagnostics | `nyxo check` on a rebound name reports `NYX1004` and states what will actually run |

## 11. Open questions for the owner

| # | Question | Recommended |
|---|---|---|
| 1 | Accept identity, not spelling, with the dictionary used only by diagnostics? | yes |
| 2 | Accept `.py`-identical rebinding (§6, first row) instead of a compile error? | yes; a compile error cannot be enforced without a whole-program alias analysis, and Python users expect rebinding to work |

## 12. What this document does not do

- It does not define the internals of the `def` and `class` forms: those are ordinary decorators, and `06` owns the objects.
- It does not add a directive, a keyword or a syntax.
- It makes no performance claim.
