# Implementation log

This log records what was actually built, what was executed, and what remains
unverified. It deliberately separates four states that are easy to conflate:

* **Designed** - written down in `docs/spec` or `docs/adr`, no code.
* **Implemented** - code exists in this repository and compiles.
* **Tested** - an automated test exercises the code and passes.
* **Verified** - the behaviour matches the specification on evidence stronger than
  one hand-run example (a corpus case, a differential check against CPython, or a
  conformance test).

Nothing in this repository is marked *verified* unless it has a passing test that
asserts the specified behaviour.

## Session 1 - bootstrap front end and Tier 0 interpreter

Authorisation: build the language from its documentation to a working, tested
state, without touching the frozen specification, ADRs or phase documents.

### What was built

| Crate | Path | Contents |
| --- | --- | --- |
| `nyx_frontend` | `crates/nyx_frontend` | `source` (source files, spans, dialects), `token`, `lexer`, `ast`, `parser`, `diagnostic` |
| `nyx_runtime` | `crates/nyx_runtime` | `value` (values, scopes, errors), `builtins` (built-in functions, methods, modules), `interp` (tree-walking evaluator) |
| `nyxo_cli` | `crates/nyxo_cli` | `nyxo run FILE`, `nyxo check FILE`, `nyxo --version` |

Rough size at the end of the session: 7,641 lines across 13 Rust files, plus 36
corpus fixtures (about 4 KB of `.nyx`, `.expected` and `.error` files).

### Milestone

```text
> nyxo run examples\hello.nyx
Hello, World!
```

Exit status 0. `nyxo run examples\smoke.nyx` exercises imports, recursion, classes
with inheritance, a `try`/`except` block, comprehensions, sorting with a key,
f-strings and format specifiers, and exits 0 with the expected output.

### Component status

| Component | Designed | Implemented | Tested | Notes |
| --- | --- | --- | --- | --- |
| Source model, spans, dialects | yes | yes | unit | `.py` selects `python`, `.nyx` selects `nyxo` |
| Lexer (indentation, literals, f-strings) | yes | yes | corpus | newline/indent/dedent, string escapes, f-string parts |
| Parser (statements, expressions) | yes | yes | corpus | see coverage below |
| Diagnostics and rendering | yes | yes | manual + corpus | caret rendering, `NYXnnnn` codes |
| Tree-walking interpreter | partial | yes | corpus | bootstrap tier, not the ADR-0011 VM |
| Built-in functions | yes | partial | corpus | 30 functions; `input` reads stdin |
| `math`, `sys`, `time`, `random` | yes | partial | one case | other modules raise `ImportError` |
| Exceptions | yes | partial | corpus | class-name matching, message strings |
| Classes and inheritance | yes | yes | corpus | single dispatch via MRO walk, no descriptors |
| Modules and imports | yes | partial | not tested | module namespace is a tagged `Dict` |
| `with` statement | yes | partial | not tested | calls `__enter__`/`__exit__`, no built-in context managers |
| `assert` | yes | yes | not tested | raises `AssertionError` |
| `train` statement | yes | stub | not tested | raises `NotImplementedError` |
| Statement decorators | yes | yes | not tested | ordinary callables, no directive compilation |
| Cranelift / LLVM back ends | yes | no | no | blocked on decisions D5 and D6 |
| Python interop | yes | no | no | blocked on decisions D1-D4 |
| AI engine, `@display`, `@web`, `@database`, `@ui`, `@gpu` | yes | no | no | directives are not compiled or dispatched |

### Language coverage actually exercised

Parsed and executed: assignments (plain, augmented, annotated), `if`/`elif`/`else`,
`while`/`else`, `for`/`else`, `break`, `continue`, `pass`, `def` (positional-only,
keyword-only, `*args`, `**kwargs`, defaults), `return`, `lambda`, `class` with
base classes, `del`, `global`, `nonlocal`, `import`, `from ... import`, `raise`,
`try`/`except ... as`/`else`/`finally`, `with`, `assert`, decorators, and the
full expression grammar the lexer can produce: literals, names, tuples, lists,
sets, dicts, slicing, calls with `*`/`**` unpacking, attributes, unary and binary
operators, boolean operators, comparison chains, conditional expressions, the
walrus operator, and list/set/dict/generator comprehensions with filters.

Parsed but not executed: `await`/`async` (executed synchronously), starred
assignment targets in `for`, `bytes` literals (raise `NotImplementedError`),
`@` matrix multiplication (raises `NotImplementedError`), and `train` (raises
`NotImplementedError`).

Not parsed: `match`, `type` statements, `except*`, and PEP 695 type parameters.

### Deviations from the frozen design

These are deliberate, recorded here because the specification does not describe
the bootstrap tier. Each one is a known gap, not an accepted final state.

1. **Tree-walking interpreter, not the ADR-0011 bytecode VM.** The bootstrap
   tier evaluates the AST directly. The bytecode VM, 16-byte `Value` and
   generator frames remain the target design.
2. **`Value` is a Rust enum, not a 16-byte tagged union.** Layout, NaN-boxing
   and the ABI contract in ADR-0011 do not apply to this tier.
3. **Integers are `i64` only.** Arbitrary-precision integers are not implemented;
   overflow raises `OverflowError` (`NYX1207` covers literals that do not fit).
4. **Dictionaries are a linear-scan vector of pairs.** Lookup is O(n) and
   insertion order is preserved. The specified hash map is not built yet.
5. **No cycle collector.** Memory is reference counted, so reference cycles leak.
6. **`except` binds the raised user exception itself, but built-in errors bind a
   message string.** `raise AppError("x")` keeps its class and attributes, so
   `type(e).__name__` and `e.code` work; a `ValueError` produced by the runtime has
   no object in this tier and is bound as its message text.
7. **Exception classes are not objects.** `Exception`, `ValueError` and friends are
   bound as built-in names, so `isinstance` and `except` compare names along the
   class hierarchy instead of using real type objects.
8. **The interpreter runs on a 256 MiB thread stack.** The Tier 0 evaluator is
   recursive, so a small thread stack would overflow before the language
   recursion limit (`max_depth`, 900 frames) is reached.
9. **Modules are dictionaries tagged `__nyx_module__`,** so `import math` yields a
   value that attribute access understands. Only `math`, `sys`, `time` and
   `random` exist.
10. **f-strings are lexed as a single token** and re-parsed at evaluation time.
   Nested quotes and conversion flags have gaps.
11. **Identifiers use Unicode `is_alphabetic`/`is_alphanumeric`,** not the exact
   XID_Start/XID_Continue tables.
12. **Source offsets are byte offsets with LF-only line starts.** A CRLF file
    still parses (the lexer normalises it) but column numbers can be off by one
    inside strings that contain CR.

### Test evidence

`cargo test` runs:

* 2 runtime unit tests (`parses_and_runs_a_function`, `missing_name_is_a_runtime_error`),
* `tests/corpus.rs`, which walks `crates/nyx_runtime/tests/cases` and compares
  stdout byte-for-byte against a `.expected` file (11 cases), and walks
  `tests/cases/errors`, asserting the failure class and message (7 cases).

The corpus covers: hello world, arithmetic and operator precedence, strings and
formatting, collections, control flow, functions, classes and inheritance,
exceptions, comprehensions, closures, and the `math` module. The error corpus
covers `NameError`, `TypeError`, `ZeroDivisionError`, `IndexError`,
`AttributeError`, `ImportError` and a syntax diagnostic.

Two bugs were found and fixed by writing the corpus, which is the argument for
having it: class-body assignments leaked into module globals because scope
assignment walked up to the root instead of binding locally, and conditional
expressions were constructed with their branches in the wrong order (every
`a if c else b` evaluated to `c`).

### Blocked

The decisions listed in `docs/resolution/decision-register.md` are still open.
D1-D4 and D12 block Phase 1 work (Python interop surface, packaging, ownership);
D5 and D6 block the Cranelift and LLVM tiers. The licence is unresolved, so this
repository must not be published or distributed.

### Next executable task

Extend the corpus to imports from two modules at once and to `with`, then
implement `match` parsing behind the dialect check (it is a `SyntaxError` in
CPython 3.13 only when malformed, so it belongs to both dialects). The
immediate engineering goal is a stable, tested L1 subset before any JIT work.

## Session 2 - Python-compatibility hardening of the Tier 0 runtime

Authorisation: continue the same mandate. No specification, ADR or phase file
was touched; every change below is code, a corpus fixture, or this log.

### Starting point

`nyxo run examples\hello.nyx` and `examples\smoke.nyx` already worked. A
hand-written probe of about forty constructs (strings, numbers, iterators,
dicts, sets, scoping) was run through both the local CPython sidecar (3.14.7) and `nyxo` and the two
outputs were diffed line by line. Every line where they disagreed was treated
as a defect in the bootstrap runtime, not as a documented deviation, unless the
deviation was already listed in Session 1.

### What was built

| Area | Change | File |
| --- | --- | --- |
| Built-ins | `divmod` implemented (quotient from floor division, remainder from `%`) | `crates/nyx_runtime/src/builtins.rs` |
| Built-ins | `int(text, base)` honours a positional or keyword base, prefixes for base 0, `_` separators and a sign | same |
| Built-ins | `enumerate(iterable, start)` accepts both positional and keyword start | same |
| Built-ins | `round` is banker's rounding with an exact decimal algorithm (see below) | same |
| Built-ins | `sorted` accepts `key` and `reverse`, and `list.sort` reuses it | same |
| Strings | `center`, `ljust`, `rjust`, `expandtabs`, `partition`, `rpartition`, `removeprefix`, `removesuffix`, `splitlines`, `swapcase`, `isupper`, `islower`, `istitle` | same |
| Strings | `%`-formatting with `%s %d %i %f %e %E %x %X %o %%`, width, zero-padding, left alignment and precision | `interp.rs` (`percent_format`) |
| Sets | union, intersection, symmetric-difference and difference operators plus the four `*_update` methods | `interp.rs` (`union_of`), `builtins.rs` |
| Exceptions | `ValueError`, `TypeError`, `RuntimeError`, `NotImplementedError`, `OverflowError` and friends are bound as names so `except ValueError:` matches | `interp.rs` |
| Tooling | `tools/diff_corpus.py` runs each corpus case through CPython, the `.expected` file and `nyxo`, and reports disagreements | `tools/` |
| Build | `.cargo/config.toml` pins `target-dir` to `E:/nyxo-target` so builds never fill the C: drive | `.cargo/` |

### Bugs found and fixed

1. `divmod` was listed in `BUILTIN_NAMES` but had no dispatch arm, so it raised
   `NameError`. A name in the table and an arm in `call_builtin` are two
   independent facts; the corpus did not cover it.
2. `int("ff", 16)` returned a base-10 `ValueError` because only the keyword
   base was read. CPython allows `int(x, base)` positionally.
3. `a | b` on two sets reached the integer path and raised
   `'set' object cannot be interpreted as an integer`, and `a - b` raised
   `TypeError` because set subtraction lives in the arithmetic arm, not the
   bitwise arm. Both operators now check for sets before converting.
4. `list.sort()` panicked with `RefCell already borrowed` because the snapshot
   was taken inside the same expression that mutably borrowed the list.
5. `round(2.5)` printed `3` and `round(2.675, 2)` printed `2.68`. CPython gives
   `2` and `2.67`. A correct implementation has to reproduce `dtoa`-based
   decimal rounding of the *binary* value: 2.675 is stored as
   2.67499999999999982236..., so it rounds down, while 0.125 is exact and is a
   genuine tie that keeps the even neighbour (`0.12`). `round_digits` now takes
   the exact 400-digit expansion, keeps `int_len + ndigits` digits, compares the
   remainder with one half by digit value, and applies ties-to-even.

### Test evidence

```text
$ cargo test
test result: ok. 2 passed   (nyx_runtime unit tests)
test result: ok. 2 passed   (corpus: 19 output cases, 11 error cases)
```

```text
$ python tools/diff_corpus.py --nyxo E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe
PASS arithmetic   PASS classes      PASS closures  PASS collections
PASS compat       PASS comprehensions  PASS control  PASS exceptions
PASS exceptions2
PASS flow         PASS functions    PASS hello     PASS match
PASS mathmodule   PASS numbers      PASS oop       PASS slices
PASS stdlib       PASS strings

19/19 cases agree with the CPython sidecar (3.14.7)
```

The corpus gained two cases this session:

* `numbers.nyx` - `divmod`, `int` with bases, banker's rounding in both
  directions, `%`-formatting, set algebra, `enumerate(start=...)`.
* `compat.nyx` - the 57-line differential probe, 38 output lines covering
  string methods, slices, `repr`, numeric formatting, iterators, dict mutation,
  set operations and `global`/`nonlocal` scoping. Its `.expected` file is
  the sidecar CPython's own stdout, so the case is a standing differential test.

All 38 probe lines agreed with the CPython sidecar (3.14.7) before the case was installed, so
the file is evidence rather than an aspiration.

### `match` statement (built this session)

`match` and `case` are soft keywords, so `match` and `case` remain usable as
ordinary names. The parser decides a statement is a `match` by scanning ahead
for a depth-0 `:` that ends the line, which keeps expressions such as
`match(1)`, `match = 2` and `match.x` working as before.

| Piece | Where |
| --- | --- |
| `Pattern`, `MatchCase`, `StmtKind::Match` | `crates/nyx_frontend/src/ast.rs` |
| `match_statement_ahead`, `parse_match`, pattern parsers | `crates/nyx_frontend/src/parser.rs` |
| `Interp::pattern_matches`, `builtin_type_matches`, `class_is_subclass` | `crates/nyx_runtime/src/interp.rs` |

Pattern forms implemented: wildcard `_`, capture names, literal patterns
(numbers, strings, `True`/`False`/`None`, `...`, negative numbers), dotted value
patterns (`Color.RED`), OR patterns (`a | b`), `as` patterns, sequence patterns
with one `*rest`, mapping patterns with `**rest`, class patterns with positional
and keyword sub-patterns, and `if` guards on every case.

Semantics that follow CPython: cases are tried in order and the first match wins;
bindings are committed only when a pattern (and its guard) succeeds; positional
sub-patterns read `__match_args__` from the class; `str()`, `int()`, `float()`,
`bool()`, `list()`, `tuple()`, `dict()`, `set()`, `range()`, `type()` and
`object()` work as type patterns even though this tier binds built-ins as
function values rather than type objects.

Static checks, added in the same pass and matching CPython's three `SyntaxError`
classes:

| Code | Condition |
| --- | --- |
| `NYX1212` | one name bound twice inside one pattern |
| `NYX1213` | alternatives of an OR pattern bind different names |
| `NYX1214` | a case follows an unguarded pattern that always matches |

A guarded case is never treated as irrefutable, because its guard can fail.

Known gaps, all of them recorded rather than hidden:

* the `NYX1214` wording is generic; CPython names the capturing variable,
* class patterns only read `__match_args__` from the class itself and its bases,
  and built-in containers expose no attribute patterns beyond their type test.

Evidence: `crates/nyx_runtime/tests/cases/match.nyx` (27 output lines) plus four
error cases under `tests/cases/errors/`: `match_no_match_args` (the CPython
`TypeError`), `match_duplicate_binding`, `match_or_binding` and
`match_unreachable`. The output case was diffed against the CPython sidecar before
being installed, and `match` is one of the 14 cases the differential runner
reports as agreeing.

### Descriptors, `super()` and class attributes (built this session)

| Feature | Behaviour |
| --- | --- |
| `@property`, `.setter`, `.deleter`, `property(fget, fset)` | getter runs on read, setter on assignment, deleter on `del`; a read-only property raises CPython's `AttributeError: property 'x' of 'C' object has no setter` |
| `@staticmethod` | plain function, not bound to the instance or class |
| `@classmethod` | binds to the class, and to the subclass when inherited |
| `super()` | zero arguments inside a method, or `super(Class, obj)`; lookup restarts *after* the defining class in the MRO |
| class attribute assignment | `C.attr = v` and `C.attr += 1` now mutate the class |
| `type(x)` | returns the class object for a user instance, so `type(x).__name__` works |

The implementation adds `Value::StaticMethod`, `Value::ClassMethod`, `Value::Property`,
`Value::Super` and `Value::BoundMethodOf`. The last one exists because a bound method
taken through `super()` must remember *which* class to restart lookup from; resolving by
name alone made `super().greet()` call the overriding method again and blew the stack.
The interpreter keeps a stack of `(defining class, receiver)` pairs so zero-argument
`super()` knows its context; the owner is matched by function identity, not by name.

Recorded deviations: the MRO is depth-first with duplicates removed, not C3
linearisation (identical for diamond-free hierarchies); `repr()` of a plain function is
`<function name>` with no address, so `print(C.method)` cannot be byte-identical;
`type()` of a built-in value still returns its type name as a string.

Evidence: `crates/nyx_runtime/tests/cases/oop.nyx` (13 output lines, diffed against the
CPython sidecar before installation).
### Standard-library conformance pass (built this session)

A 50-line differential probe over formatting, string methods, dict/set methods and
the built-in functions found seven real gaps, all now fixed:

| Gap | Fix |
| --- | --- |
| `format()` was not a global | added, delegating to the same spec engine as f-strings |
| float `repr` never used exponents | scientific notation below 1e-4 and from 1e16 up, with a signed two-digit exponent |
| `1_234_567` printed with commas | the grouping separator now follows the spec (`_` or `,`) |
| `str.endswith(("a", "b"))` raised `TypeError` | tuple/list of prefixes and suffixes accepted |
| `dict.popitem()` missing | added, LIFO like CPython 3.7+ |
| `hex`, `oct`, `bin` missing | added, with signs and prefixes |
| `isinstance(x, (list, tuple))` and class operands rejected | a type, a type name, a built-in type name, or a tuple/list of those |

Evidence: `crates/nyx_runtime/tests/cases/stdlib.nyx` (50 output lines) was diffed
against the CPython sidecar before installation.
### Grammar and slicing gaps closed (built this session)

A control-flow probe found four more holes, all now implemented:

| Gap | Fix |
| --- | --- |
| `def f(a, *, b=2, c)` was a parse error | a bare `*` now marks every following parameter keyword-only |
| `sum(x * x for x in r)` was a parse error | a generator expression is accepted as the sole call argument |
| `l[1:3] = [...]`, `l[::2] = [...]`, `del l[1:3]` raised | contiguous splice assignment, extended-slice assignment with CPython's size check, and slice deletion |
| `t[1:]` returned a string; `t * 2` was a `TypeError` | tuple slices stay tuples and sequence repetition works for lists and tuples in both operand orders |

`nyxo run` still evaluates generator expressions eagerly into lists and has no `yield`;
that remains a recorded deviation, not an oversight.

Evidence: `crates/nyx_runtime/tests/cases/flow.nyx` (37 lines) and `slices.nyx` (10 lines),
both diffed against the CPython sidecar before installation.
### Exception semantics (built this session)

A differential probe over exception handling found that user-defined exceptions
behaved like plain objects: `super().__init__` raised, `except AppError` did not
match a `DbError`, and `except ... as e` bound a string. All of it is now
implemented:

| Behaviour | Evidence |
| --- | --- |
| `class E(Exception)` accepts constructor arguments and stores `args` | `exceptions2.nyx` |
| `super().__init__(msg)` works even though `Exception` is only a built-in name | `exceptions2.nyx` |
| `except AppError` catches `DbError`, `isinstance(e, Exception)` is true | `exceptions2.nyx` |
| `type(e).__name__`, `e.code` and other attributes survive the raise | `exceptions2.nyx` |
| `str(e)` is the message, `repr(e)` is `DbError('msg')`, `str(KeyError('k'))` is `"'k'"` | `exceptions2.nyx` |
| `"a" + 1` reports CPython's `can only concatenate str (not "int") to str` | `exceptions2.nyx` |

The runtime now carries the original exception instance and the class chain on
`NyxError`, so `except` matches ancestors and binds the same object CPython
would bind.

While testing this, deep recursion turned out to overflow the native stack after
about five nested calls, because the Windows default thread stack (1 MiB) is
smaller than what a recursive debug-build evaluator needs. `nyxo` now runs the
interpreter on a 256 MiB thread, so the language limit is what stops recursion:
`RecursionError: maximum recursion depth exceeded` at 900 frames.

### Object protocol and numeric exactness (built this session)

A differential probe over the Python data model found that user classes did not
participate in the protocols at all: `with`, `in`, subscripting, `+`, `<`,
`len()` and `print()` all ignored the dunders that define them. They work now:

| Behaviour | Evidence |
| --- | --- |
| `with` runs `__enter__`, passes the value to `as`, calls `__exit__` on every path, and a truthy return suppresses the exception | `protocols.nyx` |
| `for`/`in` use `__iter__`/`__next__`, and fall back to `__getitem__` iteration | `protocols.nyx`, `dunders.nyx` |
| `+ - * / // % ** & \| ^ << >> @` dispatch to `__add__`, `__radd__` and the other reflected dunders | `dunders.nyx` |
| `< <= > >= == !=` dispatch to `__lt__`, `__eq__` and friends | `dunders.nyx` |
| `in` uses `__contains__`, else iterates | `dunders.nyx` |
| `x[k]`, `x[k] = v` and `del x[k]` use `__getitem__`, `__setitem__`, `__delitem__` | `dunders.nyx` |
| `len(x)` uses `__len__`; `print(x)` uses `__str__`, `repr(x)` uses `__repr__`, including inside lists and dicts | `protocols.nyx` |
| `for ... else` no longer runs `else` after `break` | `ctrl_probe` check |

Three numeric and container results were simply wrong and are fixed:

| Gap | Before | Now |
| --- | --- | --- |
| Integer floor division and modulo with a negative divisor | `-7 // 2` gave `-3`, `7 % -3` gave `1` | `-4` and `-2`, matching CPython's floor rule and divisor-signed remainder |
| `range(10)[::2]` and `range(10)[1:8:3]` | `range(0, 20, 2)`, `range(1, 10, 3)` | `range(0, 10, 2)`, `range(1, 8, 3)` — the adjusted indices are mapped back through the original range |
| `range(0) == range(2, 2)` | `False` | `True`; non-empty ranges compare by the sequence they generate |

### Statements, strings and containers (built this session)

| Gap | Detail |
| --- | --- |
| `a = 1; b = 2` ran only the first statement | the parser parsed the rest of the line and then discarded them; they are now queued and executed |
| `"Hello".find("o", 5)` returned `4` | `find`, `rfind`, `index`, `rindex` and `count` now honour the optional character-based start/end bounds |
| `"abc".rindex("z")` did not raise | `rindex` exists and raises `ValueError: substring not found` like `index` |
| `"a b c".rsplit(None, 1)` dropped spacing | whitespace `split`/`rsplit` now follow CPython's rule: the untouched prefix or suffix keeps its spacing, and `maxsplit=` is accepted |
| `{"a": 1} \| {"b": 2}` raised | PEP 584 dict union is implemented |
| `"abc".__len__()` raised `AttributeError` | built-in containers answer `__len__`, `__str__`, `__repr__`, `__contains__` and `__iter__` |
| `pow(2, -1, 5)` raised | a negative exponent now returns the modular inverse (`3`), and a negative modulus keeps its sign |
| `min()` raised `ValueError` | no-argument `min`/`max` raise `TypeError`, while `min([])` keeps the ValueError |

Evidence: `protocols.nyx`, `dunders.nyx`, `range.nyx`, `stdlib2.nyx` and
`numbers2.nyx`, each with a `.expected` recorded from CPython. The corpus is now
24 cases and `python tools/diff_corpus.py` reports 24/24 agreeing with CPython
3.14.7; `cargo test` passes.

### Exception objects and chaining (built this session)

A third differential probe, this time over what `except ... as e` actually
binds, found that runtime-raised built-in exceptions were still only a message
string. They are now real exception objects, and `raise` implements CPython's
chaining rules:

| Behaviour | Evidence |
| --- | --- |
| `e.args` is the original constructor tuple, and `repr(e)` is `KeyError('k')` while `str(e)` stays `'k'` | `exceptions3.nyx` |
| `e.__cause__` is `None` unless `raise ... from other`, which also sets `__suppress_context__` | `exceptions4.nyx` |
| `raise` inside an `except` block records the handled exception as `e.__context__` | `exceptions3.nyx` |
| a bare `raise` re-raises the exception the innermost handler is processing | `exceptions4.nyx` |
| `raise ... from 1` reports `TypeError: exception causes must derive from BaseException` | `exceptions4.nyx` |
| `AssertionError` is an exception class, so `except AssertionError` matches and `str(e)` is the assert message | `exceptions3.nyx` |
| `issubclass(ZeroDivisionError, ArithmeticError)` and `isinstance(KeyError('k'), LookupError)` walk the CPython hierarchy | `exceptions4.nyx` |
| built-in exceptions answer `__class__`, `__cause__`, `__context__`, `__traceback__` and `__suppress_context__`, even when a subclass `__init__` never calls `super().__init__` | `exceptions3.nyx` |

The single name list in `value.rs` (`BUILTIN_EXCEPTIONS`) is now the only table
of built-in exception names; the interpreter, `isinstance`/`issubclass`, class
creation and `BUILTIN_NAMES` all read it. `ArithmeticError`, `LookupError`,
`OSError`, `UnicodeError`, `FloatingPointError`, `EOFError` and
`AssertionError` were missing from the bindings and are now bound. Missing-key
errors keep the original key on `NyxError` so `e.args` is not a pre-formatted
string.

The corpus test harness now executes each case on a thread with the CLI's
256 MiB stack. The interpreter is a recursive debug-build evaluator, and the
default 2 MiB test thread was already at the edge; adding one statement arm
tipped `functions2.nyx` into a stack overflow even though `nyxo run` was fine.

Evidence: `exceptions3.nyx` (19 lines) and `exceptions4.nyx` (7 lines), both
recorded from CPython. The corpus is now 28 cases and
`python tools/diff_corpus.py` reports 28/28 agreeing with CPython 3.14.7;
`cargo test` passes.

### Deviation recorded this session

11. **The method resolution order is depth first with duplicates removed, not C3.**
    For diamond-free hierarchies (every case in the corpus) the two orders agree;
    a diamond with conflicting bases resolves to the left-most path instead of
    raising CPython's `TypeError: Cannot create a consistent MRO`.

12. **`type()` of a built-in value returns its type name as a string.**
    User instances return their real class object, so `type(x).__name__` works.
    Built-in type objects would be needed for the rest and are not in this tier.

13. **Set iteration and binary set results are deterministic, not hash-random.**
    `{1, 2, 3}` iterates in insertion order and `a | b` returns a stably ordered
    list. CPython's order for the same expression is an implementation detail
    that changes per run, so matching it is neither possible nor meaningful; the
    corpus therefore sorts before printing sets.

14. **`e.__traceback__` is always `None`, and an uncaught chained exception
    prints only the outermost traceback.** Exception chaining (`__cause__`,
    `__context__`, `__suppress_context__`) is recorded and readable, but this
    tier does not build a traceback object and the CLI's traceback printer does
    not render CPython's "During handling ..."/"The above exception was the
    direct cause ..." sections.

### Still not implemented

`bytes` literals (raise `NotImplementedError`), `@` matrix multiplication
(raises `NotImplementedError`), `train` (raises `NotImplementedError`),
`type` statements, `except*`, PEP 695 type parameters, arbitrary
precision integers, a cycle collector, and every Cranelift/LLVM path. The
extension modules beyond `math`, `sys`, `time` and `random` raise
`ImportError`.

### Blocked

Unchanged: the decision register is still the gate. D1-D4 and D12 block Python
interop and packaging, D5 and D6 block both native back ends, and the licence is
unresolved, so this tree stays private.

### Next executable task

Grow the corpus with a `generators` case (`yield`, `yield from`, generator
expressions, and `send`/`throw` if the interpreter grows them), then close the
remaining exception gaps (`except*`, exception groups). Both are language-level
work inside the bootstrap tier and need no decision from the register.
