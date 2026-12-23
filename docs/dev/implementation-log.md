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
60 corpus fixtures (about 4 KB of `.nyx`, `.expected` and `.error` files).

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
| Built-in functions | yes | partial | corpus | 31 functions; `input` reads stdin |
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
`try`/`except ... as`/`except*`/`else`/`finally`, `with`, `assert`, decorators,
`yield` and `yield from`, and the full expression grammar the lexer can produce:
literals, names, tuples, lists, sets, dicts, slicing, calls with `*`/`**`
unpacking, attributes, unary and binary operators, boolean operators, comparison
chains, conditional expressions, the walrus operator, and list/set/dict/generator
comprehensions with filters.

Parsed but not executed: `await`/`async` (executed synchronously), and `train`
(no longer a built-in, so it raises `NameError`).

Not parsed: nothing in the grammar the lexer produces; `match`, `except*`,
`bytes` literals, `@`, `type` statements and PEP 695 type parameters are all
parsed and executed.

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

### `typing`, and the four gaps it exposed

`typing` is listed in the Must-ship tier as a runtime subset, which is the right
scope: NYXO evaluates annotations lazily and enforces none of them, so nothing
in the module changes how a program runs. What has to work is what a program
touches at run time — the sentinels, the deprecated container aliases, `TypeVar`
and `Generic`, and the introspection helpers.

It is written as NYXO source in `pysource.rs` like `contextlib` and `enum`,
because it is pure logic. `_SpecialForm` is one class whose instances are the
sentinels, so `Any is Any` is true for the same reason it is in CPython, and
subscripting a form is `__getitem__` on that instance. `_FormApplied` keeps the
arguments so `get_args` has something to return and `repr` can be spelled the
way CPython spells it — including `Optional[int]` rendering as `int | None` and
`Union[int, str]` as `int | str`, which are the PEP 604 forms rather than the
`typing.` spelling the user wrote.

`typing.List[int]` stays `typing.List[int]` rather than collapsing to
`list[int]`: CPython keeps a subscripted `typing` alias distinct from a
`types.GenericAlias`, and the origin and arguments are exposed as `__origin__`
and `__args__` so `get_origin` and `get_args` answer for both.

Writing the module found four things the interpreter was missing, each of which
is a bug in its own right and not a `typing` concern:

- **`frozenset` was not a name.** It was already in the built-in *type* list
  used by `is_builtin_type_name`, so `frozenset[int]` was accepted, but the
  constructor itself raised `NameError`. § deviation 25 records that the
  constructor produces an ordinary set: the runtime's sets are already
  immutable values, so there is no second representation to build.
- **A class could not be subscripted through `__class_getitem__`.**
  `Generic[T]` raised `TypeError: 'Generic' object is not subscriptable`
  because `index_get` only consulted the *metaclass* `__getitem__`. It now
  falls through to the class's own `__class_getitem__`, still after the
  metaclass hook, because an enum's `Color["RED"]` lookup must keep working.
  The ordering is what makes both pass.
- **`C.__module__` did not exist.** `AttributeError: type object 'Box' has no
  attribute '__module__'`. One file runs per process here, so the answer is
  always `"__main__"`.
- **`repr` of a class omitted the module.** It was `<class 'Box'>` where
  CPython prints `<class '__main__.Box'>`, and `union_part` in the same file
  already spelled it correctly, so the two disagreed. Both now go through the
  qualified name.

`runtime_checkable` was also given its real rule: CPython rejects a class that
is not a protocol, and accepting everything would have hidden the mistake.

| Behaviour | Evidence |
| --- | --- |
| Sentinel identity and `repr`, `NoReturn`/`Never`/`Self` | `typing.nyx` |
| `List`/`Dict`/`Tuple` subscripted, kept under the `typing` name | `typing.nyx` |
| `Optional[int]` as `int \| None`, `Union[int, str]` as `int \| str` | `typing.nyx` |
| `get_origin`/`get_args` on a `typing` alias and on a plain class | `typing.nyx` |
| `TypeVar` name, bound, and identity between two variables | `typing.nyx` |
| `class Box(Generic[T])`, instantiation, `__module__` | `typing.nyx` |
| `runtime_checkable` on a protocol, and `TypeError` on a plain class | `typing.nyx` |
| `cast`, `assert_type`, `get_type_hints`, `final` | `typing.nyx` |
| `Color["GREEN"]` still resolving through a metaclass | `enum.nyx` |

### `urllib.parse`, `traceback`, and tracebacks that carry frames

`urllib.parse` is pure logic, so it is NYXO source like `textwrap`. The part
worth recording is the splitter: the scheme ends at the first colon and the
prefix must look like a scheme, rather than splitting on `://`, because
`mailto:a@b.c` has a scheme and no authority. Both result types iterate,
index and compare like the tuples they stand in for, so `scheme, netloc, path,
query, fragment = urlsplit(url)` works; only `isinstance(parts, tuple)` differs
(§ deviation 26).

`traceback` needed a runtime feature first. An exception carried no frames at
all: `NyxError` collected them while unwinding, but they were dropped when the
error became an exception value, so there was nothing to render. Three changes
fixed that:

- `Frame` now records whether it came from a failed call or from a `raise`.
  CPython underlines the failing expression in a call frame and prints no caret
  for a `raise`, because the statement is the whole anchor.
- The `Interp` tracks the running function names in `call_stack`, so a `raise`
  contributes a named frame even though nothing was called.
- When a handler catches an exception, the collected frames are attached to it
  as `__frames__`, carrying the path, line, function, column, source line and
  that call flag. A handler can then print a report that matches CPython's
  three-line-per-frame format.

`sys.exc_info()` was added at the same time, because `traceback.format_exc()`
is defined in terms of it. It reports the innermost handled exception and
`(None, None, None)` outside a handler, matching CPython; the traceback slot is
`None` because there is still no traceback *object* type (§ deviation 27).

The `File "..."` path and the width of a caret run are L3 details under
`docs/spec/02-python-compatibility.md:25`, so the fixture normalises exactly
those two things and compares everything else byte for byte: frame order,
function names, line numbers, source lines, the cause/context chain, and the
`The above exception was the direct cause` separator.

| Behaviour | Evidence |
| --- | --- |
| `quote`/`quote_plus`/`unquote`/`unquote_plus`, `safe=`, non-ASCII | `urllib_parse.nyx` |
| A malformed `%zz` left alone rather than raising | `urllib_parse.nyx` |
| `urlencode` over a mapping, a pair list, and `doseq=` | `urllib_parse.nyx` |
| `urlsplit`/`urlparse`, named fields, unpacking, `geturl` | `urllib_parse.nyx` |
| `mailto:`, a bare path, and a protocol-relative URL | `urllib_parse.nyx` |
| `urlunsplit`/`urlunparse` round-tripping | `urllib_parse.nyx` |
| `urljoin` for relative, absolute, query and fragment forms | `urllib_parse.nyx` |
| `parse_qs`/`parse_qsl`, repeated names, `keep_blank_values` | `urllib_parse.nyx` |
| `sys.exc_info()` inside and outside a handler | `traceback.nyx` |
| Frame order, names and line numbers across two frames | `traceback.nyx` |
| `raise ... from None` suppressing the context | `traceback.nyx` |
| The `direct cause` separator for an explicit chain | `traceback.nyx` |
| `format_exception_only` for a class-raised and a `None` argument | `traceback.nyx` |

### `warnings`, `logging`, and the standard streams

Both modules are pure logic, but both need somewhere to write, and the runtime
had no `sys.stdout` or `sys.stderr` at all. A stream is not a file descriptor
here: it is a `StdStream` instance whose `write` appends to a buffer on the
interpreter, which keeps a run inspectable and lets the driver decide when the
bytes reach the terminal.

Getting that to work exposed four separate defects, each of which would have
broken any module that wrote anything:

- **A module attribute write did not reach the module.** A module is exposed as
  a dict, but its body resolves names through an `Env`, and the two were
  populated independently. `warnings.showwarning = hook` added a dict key that
  the module's own functions never saw. The dict now records the scope it stands
  for, so a write updates both.
- **Warning categories are builtins, not module members.** CPython's `warnings`
  module has no `Warning` attribute; the classes live in `builtins`. They were
  module members here, so `except DeprecationWarning` failed. They are builtin
  exception names now, in the exception hierarchy under `Warning`, and the
  module no longer exports them. A module's exported names also exclude the
  built-ins it was seeded with.
- **A built-in exception class had no `__name__`/`__bases__`/`__mro__`.** Those
  come from a class body, and a built-in exception has none, so anything that
  walked the hierarchy raised `AttributeError`. They are answered from the name
  tables now.
- **A bound built-in call never received its receiver.** `sys.stderr.write(x)`
  resolved the attribute to a plain `Builtin`, so the call arrived with the text
  as its first argument and no receiver, and `isatty`/`flush` silently did
  nothing. Stream members are bound at attribute lookup, the same way hash
  objects already were.

`warnings` then works the way CPython documents: a filter list searched newest
first, where a category filter matches every subclass. That subclass test has to
be `issubclass` and not a `__bases__` walk, because a built-in category is
rebuilt whenever its bases are asked for, so identity never holds.

`logging` adds `time.localtime`, `time.gmtime`, `time.strftime` and
`time.mktime`, since a formatter's `%(asctime)s` needs them. `strftime` accepts
the fields the documentation lists and forwards an unknown directive unchanged.
`LogRecord` takes CPython's eight positional parameters so a caller that builds
one directly is not surprised.

One deviation is visible in the fixture and worth naming: CPython block-buffers
standard output when it is a pipe, so a program that writes to both streams
prints all of standard error first. This runtime flushes each write, which
matches `python -u` and a terminal. The `.expected` file is recorded from plain
`python` so the corpus compares like with like; the ordering difference is the
same L3 detail already recorded for traceback paths.

| Behaviour | Evidence |
| --- | --- |
| `simplefilter` for `always`, `ignore`, `error`, `once` | `warnings.nyx` |
| `filterwarnings` matching by exact message and by category | `warnings.nyx` |
| A filter on a base category covering every subclass | `warnings.nyx` |
| `resetwarnings` and `catch_warnings` restoring the filter list | `warnings.nyx` |
| `catch_warnings` restoring after the body raises | `warnings.nyx` |
| `formatwarning` as `file:line: Category: message` | `warnings.nyx` |
| Replacing `showwarning` capturing every report | `warnings.nyx` |
| Every documented category deriving from `Warning` | `warnings.nyx` |
| A warning instance keeping its own class | `warnings.nyx` |
| Levels, level names, and `Level <n>` for an unregistered number | `logging.nyx` |
| `getLogger` returning one object per name | `logging.nyx` |
| A logger's level filtering before the handler sees anything | `logging.nyx` |
| A handler's own level filtering independently | `logging.nyx` |
| `%`-style message arguments applied by `getMessage` | `logging.nyx` |
| A child propagating to its parent's handlers | `logging.nyx` |
| `propagate = False` falling back to the last-resort handler | `logging.nyx` |
| `NullHandler` discarding, `disable` switching a logger off | `logging.nyx` |
| `time.gmtime`/`strftime`/`mktime` round-tripping | `logging.nyx` |
| `sys.stdout`/`sys.stderr` writing to their own stream | `logging.nyx` |

### `pickle`, protocols 0 and 1

`pickle` is the first module whose contract is a byte format rather than a set of
functions, so "it works" has a stricter meaning: a value dumped here has to load
in CPython, and a value CPython dumped has to load here. Both directions are now
checked for every type in the documented subset, at protocol 0 and protocol 1.
That cross-check found more than the round trip did.

The encoding has three shapes that a round trip alone hides:

- **A container is built empty and grown.** `(l` pushes an empty list and
  memoizes it, then each item is saved and appended with `a`. Writing a list as
  one `l` over a mark would be shorter, but a list that contains itself can only
  be written the incremental way, because the memo entry has to exist before its
  contents are visited. The same applies to a dict (`(d` … `s`).
- **`APPEND` is not `APPENDS`.** `a` takes one value off the stack; `e` takes
  everything since the mark. Reading them the wrong way round raised
  `AttributeError: 'int' object has no attribute 'extend'` on the second item of
  a list, which is how it was found.
- **A protocol-0 string is not just the characters.** `V` is newline-terminated,
  so a newline inside a string would end the opcode. CPython writes control
  characters and everything above `0xff` as a four-digit escape and leaves the
  rest raw, which is `raw-unicode-escape`. A bytes value has no protocol-0
  opcode at all, so it goes through `codecs.encode(text, "latin1")`.

An instance is not stored by calling its constructor. Protocol 0 reaches the
class through `copyreg._reconstructor`, which builds it with `object.__new__` and
then `BUILD` installs the instance dictionary. Getting that to work needed
`object.__new__` to be reachable from a normal class, since `cls.__new__(cls)`
does not resolve on a class that never defined one.

Two things the runtime had to grow for the reader: the loader keeps the stream as
text, because a protocol-1 length prefix is a little-endian count of bytes and
every byte of a pickle is exactly one character, so the count can be decoded
directly. And `struct` exists but `bytearray` does not, so `loads` accepts `bytes`
and text only; a `bytearray` argument is a recorded gap.

| Behaviour | Evidence |
| --- | --- |
| Scalars round-tripping at protocol 0 | `pickle.nyx` |
| Lists, tuples and dicts round-tripping | `pickle.nyx` |
| A shared sub-object staying shared | `pickle.nyx` |
| A list that contains itself | `pickle.nyx` |
| A text value keeping its newline and tab | `pickle.nyx` |
| Bytes at protocol 0 through `codecs.encode` | `pickle.nyx` |
| Protocol 1 binary opcodes for the same values | `pickle.nyx` |
| An instance stored by class name and dictionary | `pickle.nyx` |
| An instance read back with its attributes set | `pickle.nyx` |
| A value dumped here loading in CPython (every subset type, both protocols) | cross-check |
| A value dumped by CPython loading here (every subset type, both protocols) | cross-check |

### `queue` without a second thread

`queue` is the one module in the concurrent half whose contract can be met
exactly with a single thread of control. A queue is a buffer; the lock it
documents protects the buffer from a second writer, and there is no second
writer, so `put`, `get`, `qsize`, `empty`, `full`, `task_done` and `join` all
have their documented effect rather than an approximation of it.

The one place the absence of a thread changes an answer is a blocking call on an
empty or full queue. `get(block=True)` on an empty queue waits for a producer,
and `put(block=True)` on a full one waits for a consumer; with no other thread
neither can ever complete, so both raise `Empty`/`Full` rather than hanging. That
is the only defensible reading: a documented deadlock is worse than the exception
a caller can catch. `get_nowait` and `put_nowait` are the forms a single-threaded
caller should use, and they behave exactly as CPython does.

The three subclasses differ only in how the buffer is ordered, so each one
overrides the same three hooks. `LifoQueue` pops from the end. `PriorityQueue`
keeps a binary heap and shifts items into place with a local sift-up and
sift-down — `heapq` does not exist in this runtime, and a priority queue is a
dozen lines, so writing the heap here is cheaper than another module. Ordering
reuses the interpreter's comparison, so a queue of tuples orders by first element
then second, the same as `heapq` does.

| Behaviour | Evidence |
| --- | --- |
| A queue starting empty with its maximum size | `queue.nyx` |
| Items leaving a `Queue` in the order they went in | `queue.nyx` |
| `task_done` balancing the items taken, and an excess being an error | `queue.nyx` |
| `join` returning once the count is zero | `queue.nyx` |
| A bounded queue reporting itself full and refusing `put(block=False)` | `queue.nyx` |
| An empty queue refusing `get(block=False)` with `Empty` | `queue.nyx` |
| `LifoQueue` returning the newest item | `queue.nyx` |
| `PriorityQueue` returning the lowest item, including by tuple | `queue.nyx` |
| `SimpleQueue` as the unbounded FIFO without task tracking | `queue.nyx` |
| A shut-down queue refusing work but giving up what it holds | `queue.nyx` |

### `concurrent.futures`, and dotted imports

`concurrent.futures` splits cleanly in two. A `Future` is a state machine —
pending, running, then finished or cancelled — and every method on it is exact
here: `cancel` succeeds only while pending, `set_result`/`set_exception` refuse a
second completion, `result` raises `CancelledError` or the stored exception, and
`add_done_callback` fires at once for a future that is already done. An executor
is where the runtime differs, because there is one thread of control: `submit`
runs the callable immediately and returns a future that is already finished. The
observable contract survives — `submit` returns a `Future`, `map` yields in
argument order, the context manager waits, `shutdown` refuses later work — but
two calls never overlap in time. A program that relies on parallelism for
throughput is correct and slow rather than fast, which is a deviation rather than
a stub.

`ProcessPoolExecutor` is the same object with the same interface. A separate
process is not something this runtime can create, so the work runs in-process.
This is also why the fixture does not exercise it: on Windows CPython requires a
`__main__` guard before `ProcessPoolExecutor` will start, and reproducing that
platform constraint in a corpus case would test the guard rather than the pool.

Reaching `import concurrent.futures` at all exposed two import defects, both of
which had been dormant because no earlier fixture used a dotted name:

- **`import a.b` bound `b`.** CPython binds `a` and reaches `b` through it, so
  `concurrent.futures.FIRST_COMPLETED` failed with
  `AttributeError: module has no attribute 'futures'`. The parent is now bound to
  a namespace dict holding the child.
- **A module dict refused attribute access.** A module's namespace *is* its dict,
  but `get_attr`'s dict arm only knew about methods, so `urllib.parse` raised
  `AttributeError: module has no attribute 'parse'` even once the name resolved.
  The namespace now carries the `__nyx_module__` marker that makes attribute
  access read its keys.

| Behaviour | Evidence |
| --- | --- |
| A fresh future reporting itself pending | `concurrent_futures.nyx` |
| `cancel` succeeding while pending and the accessors then raising | `concurrent_futures.nyx` |
| A started future refusing `cancel` | `concurrent_futures.nyx` |
| A second `set_result` being an `InvalidStateError` | `concurrent_futures.nyx` |
| A stored exception re-raised by `result` | `concurrent_futures.nyx` |
| A callback running once done, and at once when already done | `concurrent_futures.nyx` |
| `submit` and `map` returning results in argument order | `concurrent_futures.nyx` |
| A failing callable raising through `result` | `concurrent_futures.nyx` |
| A shut-down executor refusing new work | `concurrent_futures.nyx` |
| `wait` splitting done from not-done | `concurrent_futures.nyx` |
| `as_completed` yielding the finished futures | `concurrent_futures.nyx` |
| `import concurrent.futures` and `urllib.parse` resolving by dotted name | `concurrent_futures.nyx`, `urllib_parse.nyx` |

### `namedtuple`, `ChainMap`, and a generator defect

`namedtuple` and `ChainMap` were listed in the `collections` module as built-in
names that nothing dispatched, so `from collections import namedtuple` raised
`NameError`. Both are ordinary logic and now run as source: a named tuple is a
class built at call time with a field per name, and a chain map is a lookup that
walks a list of mappings.

Writing `namedtuple` as `class _NamedTuple(tuple)` did not work, and the reason
is the same one that made `urllib.parse.SplitResult` a plain class: the
interpreter does not honour `__new__` on a built-in base, so `tuple.__new__(cls,
values)` never runs and the class cannot be constructed. The record therefore
carries the sequence protocol itself — `__len__`, `__getitem__`, `__iter__`, the
comparison operators and `__hash__` — and the single behaviour it does not
reproduce is `isinstance(p, tuple)`, which is deviation 26 already. `ChainMap`
uses a property for `parents`, matching CPython, where `c.parents` is a chain and
`c.parents()` is a `TypeError`.

The interesting find was not in either class. `ChainMap.__iter__` de-duplicates
with a set, and the fixture showed it yielding `['a']` where CPython yields
`['a', 'b']` — the loop stopped early. The cause was in the interpreter, not the
module: `StmtKind::If` evaluated its condition on every entry, including the
entry that resumes a generator after a `yield` inside the branch. On the first
pass the condition was true and the body suspended; on resume the condition was
false, because the branch's own side effect had changed it, so the rest of the
block was skipped and the loop advanced. Every `if` in a generator body that
suspended was therefore re-testing a condition CPython had already decided.

The fix mirrors the one the `for` and `while` statements already used: a branch
that suspended records a block cursor keyed by its statement id, and a resume
re-enters that cursor instead of re-evaluating the condition. `while` carries the
same comment for the same reason, so the three loop forms now agree.

| Behaviour | Evidence |
| --- | --- |
| A named tuple exposing its fields as attributes and items | `collections_namedtuple.nyx` |
| Its `_fields` and `_field_defaults` metadata | `collections_namedtuple.nyx` |
| A record comparing equal to the values it holds | `collections_namedtuple.nyx` |
| `_asdict` and `_replace` | `collections_namedtuple.nyx` |
| Trailing defaults filling in | `collections_namedtuple.nyx` |
| A field being read-only | `collections_namedtuple.nyx` |
| `rename` substituting a leading underscore, and duplicates rejected | `collections_namedtuple.nyx` |
| A chain map searching its maps in order | `collections_namedtuple.nyx` |
| A write reaching only the first map | `collections_namedtuple.nyx` |
| `new_child`, `parents`, `items` and the repr | `collections_namedtuple.nyx` |
| A generator resuming inside an `if` branch without re-testing it | `collections_namedtuple.nyx` |

### `functools.lru_cache`, `cache`, `wraps`

The `functools` entry in the earlier table lists only `reduce`, `partial` and
`cmp_to_key`, because those are the members the runtime implements as objects.
The module dict also advertised `lru_cache`, `cache` and `wraps` as built-in
names that nothing dispatched, so importing any of them and then calling it
raised `NameError`. All three are ordinary logic and now run as source, merged
into the module dict alongside the Rust members.

A cache is a dict keyed by the call's arguments. `lru_cache(maxsize=None)` keeps
everything, a finite `maxsize` evicts oldest-first, and `cache` is the unbounded
case. The wrapper reports `cache_info()` and accepts `cache_clear()`, and a
positional-only call keys on its bare arguments while any keyword call keys on
the pair of tuples, so `f(1)` and `f(x=1)` are distinct entries — the same
distinction CPython makes.

An unhashable argument is the one place the implementation had to choose. Caching
it is impossible, and running it uncached would silently defeat the decorator, so
the `TypeError` the dict lookup raises propagates. That is what CPython does, and
the fixture asserts the exception type rather than its wording, because this
runtime's message names the unhashable container in its own phrasing.

Reaching `wraps` exposed two function-attribute defects, both invisible until a
decorator tried to copy metadata:

- **`f.__doc__` was always `None`.** The docstring was parsed and stored on the
  `Function`, but the attribute read returned `Value::None` unconditionally, so
  every decorated function lost its documentation.
- **`setattr` on a function did not take effect.** `set_attr_raw` inserted into
  the function's attribute map correctly, but the `__name__`/`__qualname__`/
  `__doc__` reads bypassed that map and returned the definition-site values. A
  decorator could write `wrapper.__name__` and read back the wrapper's own name.
  Those three reads now consult the attribute map first and fall back to the
  definition-site value, which is what makes `wraps` work.

| Behaviour | Evidence |
| --- | --- |
| `wraps` copying the name, docstring and `__wrapped__` | `functools_cache.nyx` |
| A cached call running the function once per argument set | `functools_cache.nyx` |
| `cache_info` reporting hits, misses and size | `functools_cache.nyx` |
| `cache_clear` dropping results and counters | `functools_cache.nyx` |
| A bounded cache evicting so a repeat recomputes | `functools_cache.nyx` |
| A keyword call and a positional call being different keys | `functools_cache.nyx` |
| An unhashable argument raising `TypeError` | `functools_cache.nyx` |
| `reduce` and `partial` still working beside the source members | `functools_cache.nyx` |

### `deque`, `OrderedDict`, `defaultdict` as real classes

The `collections` container names were runtime objects that returned a bare list
or dict. `deque(iterable, maxlen)` built a list and dropped `maxlen` entirely, so
appending past the limit grew without bound; `defaultdict(factory)` built a dict
and discarded the factory, so a missing key raised `KeyError` where CPython calls
the factory and stores the result; `OrderedDict` returned a plain dict and had no
`move_to_end` or `popitem(last=...)`. Those are wrong answers, not missing
features, so all three are real classes in the pure-logic module now, with
`Counter` the only member still backed by the runtime.

Subclassing was not available as a shortcut: `class D(dict)` and `class L(list)`
construct, but produce a plain object with none of the base type's behaviour, for
the same reason `class _NamedTuple(tuple)` did not work. Each class therefore
keeps an ordinary list or dict in a private attribute and exposes the documented
interface over it, including the storage protocol (`__len__`, `__getitem__`,
`__iter__`, `__contains__`, `__eq__`) that makes them behave like containers.

`deque.maxlen` is a property, because CPython reports it as an attribute on an
instance (`q.maxlen`) while also accepting it as a keyword at construction; the
stored value is `_maxlen` so the two do not collide.

`Counter` was already a real class, with generated methods reaching the runtime
through `__counter_*` helpers, but it had no `__eq__`, so `Counter("a") ==
{"a": 1}` was false. Its comparison is the subtle one, and it changed
from earlier CPython releases: two `Counter`s compare by the counts they hold, ignoring
keys whose count is zero, so `Counter(a=1, b=0) == Counter(a=1)` is true; against
a plain dict the comparison is exact, so `Counter("a") == {"a": 1, "b": 0}` is
false because the counter has no `b` key at all. Both rules are implemented and
each case is asserted; the oracle in `tools/diff_corpus.py` is the interpreter
the differential run already uses, so the comparison is checked against the same
version every other fixture is.

Seeding those classes surfaced a defect in how a pure-logic module runs. A module
body is given the built-in names in its own scope, but `NotImplemented` and
`Ellipsis` are bound as ordinary globals rather than as built-ins, so they were
absent from a module's scope: the first comparison to return
`NotImplemented` inside any source module raised `NameError`. Both are now seeded
and excluded from the module's exported names, the way the rest of the built-ins
are.

| Behaviour | Evidence |
| --- | --- |
| A bounded deque dropping from the far end | `collections_containers.nyx` |
| `appendleft`, `pop`, `popleft` and the empty-`pop` `IndexError` | `collections_containers.nyx` |
| `rotate` in both directions, and `reversed` | `collections_containers.nyx` |
| A deque comparing by value, and an unbounded one reporting no `maxlen` | `collections_containers.nyx` |
| `OrderedDict` ordering, `keys`/`values`/`items` and its repr | `collections_containers.nyx` |
| `move_to_end` in both directions | `collections_containers.nyx` |
| `popitem` taking the newest pair, and the oldest on request | `collections_containers.nyx` |
| `OrderedDict.fromkeys` as a class method | `collections_containers.nyx` |
| `defaultdict` calling its factory and storing the result | `collections_containers.nyx` |
| `defaultdict` with no factory raising `KeyError`, and a non-callable factory rejected | `collections_containers.nyx` |
| `Counter` equality against another counter and against a dict | `collections_containers.nyx` |
| `NotImplemented` and `Ellipsis` reachable inside a source module | `stdlib_itertools.nyx`, `collections_containers.nyx` |

### `slice`, match indexing, and pattern flag reprs

`slice` did not exist as a built-in at all: `slice(1, 3)` was a `NameError`, and a
user-defined `__getitem__` could not receive a slice. Slicing a built-in
container worked because the subscript node handled `a[1:3]` directly, but the
slice itself was never a value, so nothing could pass one along.

`slice` is a value now, carrying its three bounds, and a built-in container that
is subscripted with one unpacks it and takes the same path as the `1:3` spelling,
so `numbers[slice(1, 3)]` and `numbers[1:3]` agree. `start`/`stop`/`step` read
the bounds, a `None` bound reads `None`, and a zero step is rejected at
construction. A class that defines `__getitem__` receives the slice object rather
than a range.

`re.Match` indexing was incomplete in two directions. `m[5]` returned `None`
where CPython raises `IndexError`, because the group lookup treated an index past
the last group as a non-participating group; the two are different, and only the
latter is `None`. `lastindex` was missing entirely, so there was no way to see
which of several alternative groups took part; it is the highest group that
matched, and `None` when none did.

A compiled pattern's repr dropped every flag it did not act on. `re.compile("ab",
re.X)` printed `re.compile('ab')` because the bit that was recorded mapped any
unrecognised flag to `DOTALL`, and `re.S | re.X` recorded only `DOTALL`. The
reported bits are now the ones the caller passed, plus `UNICODE` as CPython sets
it, and the repr names each of them. The flags stay plain integers rather than a
flag enum, which is a pre-existing departure recorded below.

| Behaviour | Evidence |
| --- | --- |
| A slice object holding its three bounds, and each one readable | `slice_and_match.nyx` |
| `slice(stop)` and fully-omitted bounds | `slice_and_match.nyx` |
| A built-in container accepting a slice object | `slice_and_match.nyx` |
| A user-defined `__getitem__` receiving the slice | `slice_and_match.nyx` |
| A match indexing by group, with `None` for one that did not participate | `slice_and_match.nyx` |
| `m[5]` and `m[0:2]` both raising `IndexError` | `slice_and_match.nyx` |
| `lastindex` naming the highest participating group | `slice_and_match.nyx` |
| A compiled pattern printing each flag it carries | `slice_and_match.nyx` |

### `strptime`, `combine`, and `__file__`

Three names a script reaches for early were absent. `datetime.strptime` raised
`NotImplementedError` with a message pointing at `fromisoformat`, which is no use
to a caller reading any format that is not ISO; `datetime.combine` did not exist,
so building a moment from a date and a time was impossible; and `__file__` was a
`NameError`, which breaks the ordinary idiom of finding a data file beside the
script.

`strptime` is a real parser now, reading the same directives `strftime` writes so
a value round-trips through its own format. Each numeric field takes one or two
digits, because CPython reads `Mar 5 2024` as a single-digit day; `%b` and `%B`
both accept the abbreviation and the full month name, preferring the longest
match so `March` is not read as `Mar` followed by unparsed text; `%f` left-aligns
up to six fractional digits into microseconds; and a space in the format matches
any run of whitespace. A directive that is not recognised, or a string that does
not consume exactly, raises `ValueError` with CPython's wording rather than
returning a silently wrong value — the reason the placeholder message existed.

`combine` takes the calendar fields from the date and the clock fields from the
time, which is all the operation has ever been.

`__file__` is the path the program was read from, taken from the source file the
interpreter already carries. A program with no path reports `<stdin>`, the name
CPython uses for that case.

| Behaviour | Evidence |
| --- | --- |
| `combine` producing a moment from a date and a time | `datetime_strptime.nyx` |
| `strptime` reading a numeric date, with and without a clock | `datetime_strptime.nyx` |
| Its two-digit year, abbreviated month and full month name | `datetime_strptime.nyx` |
| Its fractional seconds | `datetime_strptime.nyx` |
| A value round-tripping through its own format | `datetime_strptime.nyx` |
| A mismatched string raising `ValueError` | `datetime_strptime.nyx` |
| `__file__` naming the program, and `__name__` being `__main__` | `datetime_strptime.nyx` |

### Introspection builtins and the `sys` surface

Four names a program uses to look at itself were `NameError`s: `dir`, `vars`,
`globals` and `locals`. That made a compatibility check impossible to write, since
there was no way to ask what an object or the running program can reach.

`dir()` with no argument is the names bound in the running scope, sorted.
CPython does not list the builtins there, even though they are reachable, and
neither does this. With an argument it is the object's attributes, sorted and
deduplicated, and only the ones that actually resolve: every candidate goes
through the same attribute lookup the program would use, so the listing never
promises a name that would raise. A built-in type has no class body to enumerate,
so its candidate set is the methods the runtime implements for that type, and a
class instance contributes its own attributes plus everything its MRO defines.

`vars()` is the same table for the running scope, and a class instance's own
attributes for an instance; anything else raises the `TypeError` CPython raises.
`globals()` and `locals()` are both the module scope, since there is one scope per
module here.

`sys` gained the members a program actually reaches for: `version_info` (a five
field tuple, so `sys.version_info >= (3, 10)` and `[:2]` work), `byteorder`,
`path`, `modules`, `getrecursionlimit`/`setrecursionlimit`, `getsizeof`,
`getdefaultencoding`, `executable`, `prefix`, and `flags`. `sys.stdout` and
`sys.stderr` had methods but no text form, so `print(sys.stdout)` raised
`AttributeError` on `__str__` — which also made `hasattr(sys, "stdout")` report
false, because `hasattr` stringifies on some paths. Both report `<stdout>` and
`<stderr>` now.

| Behaviour | Evidence |
| --- | --- |
| `dir()` reporting the running scope, sorted | `introspection.nyx` |
| `dir(x)` reporting a string's, list's and dict's methods | `introspection.nyx` |
| It omitting a name that does not resolve | `introspection.nyx` |
| An instance's attributes and its class's methods | `introspection.nyx` |
| `vars()`, `globals()` and `locals()` on the module scope | `introspection.nyx` |
| `vars(instance)` being the instance's own attributes | `introspection.nyx` |
| `sys.version_info` slicing and comparing | `introspection.nyx` |
| `sys.byteorder`, `maxsize`, `argv`, `getdefaultencoding` | `introspection.nyx` |
| The standard streams having a text form | `introspection.nyx` |

### The ordinary-logic half of the pure-logic modules

A missing-name sweep over the Must-ship modules found twenty names that a
compatibility check reaches for and that were `AttributeError`s. Probing each
against CPython separated the real gaps from the false positives: `hashlib`
has no `compare_digest` (it lives in `hmac` and `secrets`), and
`warnings.Warning` is in builtins, not the module. What was left was genuine.

`itertools.zip_longest` runs to the longest input and fills the short ones with
`fillvalue`, which is a loop over the inputs rather than anything the runtime
has to provide, so it is a source definition and merges in beside the runtime
iterators the way `functools`'s extra members already do.

`enum` gained `auto`, `unique`, `IntFlag`, `member` and `nonmember`. The
metaclass resolves `auto()` to one past the previous member, and `_auto_null`
is the sentinel that keeps `auto()` distinct from `auto(None)`. `unique`
reports a clash with CPython's exact wording and argument order.

`abc`'s `ABCMeta` records the abstract methods a class still owes, so
instantiating a class that has not defined them raises the `TypeError` CPython
raises, with the method name quoted inside the message.
`abc.abstractproperty` marks a property's getter abstract.

`re.Match` and `re.Pattern` are bound on the module, so `isinstance(m,
re.Match)` answers without importing anything else. `operator.index` performs
the conversion a slice bound and a repeat count both perform, dispatching
`__index__` and then `__int__`.

`collections.abc` is a module in its own right with the abstract base
hierarchy, and `typing` re-exports those bases so the two spellings are one
name. `typing.NamedTuple` and `typing.TypedDict` are real definitions:
`NamedTuple` delegates to `collections.namedtuple`, and `TypedDict` forwards
the mapping interface in full.

Writing these surfaced a real interpreter bug. `%s`, `%r` and `%a` in
percent-formatting read the value's own representation directly instead of
going through the value's methods, so a user class's `__str__` and `__repr__`
were ignored by `"%s" % obj` while working everywhere else. `percent_format`
and `bytes_percent_format` take the interpreter now and format through
`print_str`, `repr_value` and `ascii_value`, which is the same path `f"{obj!r}"`
already used.

| Behaviour | Evidence |
| --- | --- |
| `zip_longest` filling the short inputs | `stdlib_logic.nyx` |
| `zip_longest` with no inputs stopping at once | `stdlib_logic.nyx` |
| `auto()` continuing from the previous member | `stdlib_logic.nyx` |
| `unique` rejecting a duplicate with CPython's wording | `stdlib_logic.nyx` |
| An abstract class refusing to instantiate | `stdlib_logic.nyx` |
| A subclass with every method defined instantiating | `stdlib_logic.nyx` |
| `issubclass` across the abstract bases | `stdlib_logic.nyx` |
| `isinstance` against `re.Match` and `re.Pattern` | `stdlib_logic.nyx` |
| `operator.index` converting and refusing | `stdlib_logic.nyx` |
| `typing.List[int]` keeping its spelling | `stdlib_logic.nyx` |
| `typing.NamedTuple` building a named tuple | `stdlib_logic.nyx` |
| `typing.TypedDict` forwarding the mapping interface | `stdlib_logic.nyx` |
| A user `__str__`/`__repr__` reached by `%` formatting | `stdlib_logic.nyx` |

### The rest of the missing-name sweep

The sweep's tail was seven names a compatibility check reaches for:
`functools.cached_property`, `functools.total_ordering`, `json.JSONEncoder`,
`json.JSONDecoder`, `io.TextIOWrapper`, `textwrap.TextWrapper`, `os.walk`,
`os.scandir` and `os.path.relpath`, plus `tempfile`.

`cached_property` computes once and keeps the result. Its cache is a dictionary
the descriptor owns rather than the instance's `__dict__`, because attribute
storage is not a live mapping here (deviation 35): writing through
`instance.__dict__` does not carry back to the instance, so a descriptor that
relied on it would recompute on every access. `total_ordering` derives the
comparisons a class has not written from the one it has, and rejects a class
that supplies no ordering root or no `__eq__`.

`json.JSONEncoder` and `JSONDecoder` are the settings objects a program
subclasses to override one hook; they delegate to `dumps`/`loads` through the
module object, because a class body does not see the scope it was defined in.
Merging them exposed an ordering bug: the generic pure-logic branch ran before
the `json` arm, so `import json` returned the class-only namespace with no
`dumps` at all. The runtime-engine modules are matched before the generic
branch now.

`os.walk` yields `(dirpath, dirnames, filenames)` depth first with the names
sorted, so a caller can prune by rewriting `dirnames`. `os.scandir` returns
real `DirEntry` instances rather than dictionaries, because a caller reaches
`entry.name`, `entry.path` and `entry.is_dir()`. `os.path.relpath` walks off the
shared prefix and climbs for each component left in the base.

`io.TextIOWrapper` is the class `open` already returns, bound under the name
`io` documents. `textwrap.TextWrapper` holds the options `wrap` takes and
forwards to it through the module object: a method that shares a name with a
module function resolves the bare name to itself, which made the first version
recurse.

`tempfile.mkdtemp`, `mkstemp` and `gettempdir` create a real path and hand
ownership to the caller.

| Behaviour | Evidence |
| --- | --- |
| `cached_property` computing once | `stdlib_more.nyx` |
| `total_ordering` deriving the comparisons | `stdlib_more.nyx` |
| `JSONEncoder`/`JSONDecoder` delegating | `stdlib_more.nyx` |
| `os.walk` reporting a tree depth first | `stdlib_more.nyx` |
| `os.scandir` returning entries with methods | `stdlib_more.nyx` |
| `os.path.relpath` relative to a base | `stdlib_more.nyx` |
| `io.TextIOWrapper` naming the open class | `stdlib_more.nyx` |
| `textwrap.TextWrapper` forwarding to `wrap` | `stdlib_more.nyx` |
| `tempfile.mkdtemp` creating a directory | `stdlib_more.nyx` |

### The runtime-engine modules' second half

`struct`, `base64` and `io` each have a Rust engine plus a surface that is
ordinary logic. The two halves are merged now instead of one replacing the
other, so `struct.Struct` and `base64.b85encode` sit beside `struct.pack` and
`base64.b64encode`. The merge helper refuses a module with no pure-logic half,
which is what made `import binascii` panic on the first attempt.

`struct.Struct` remembers its format and forwards to the module functions
through the module object; a bare name inside a class body resolves to nothing,
as `textwrap.TextWrapper` showed. Its repr is `Struct('<2i>')`, the form CPython
prints, not the angle-bracketed default repr.

`base64` gained `b85encode`/`b85decode` and `b32hexencode`. Base85 decoding was
wrong twice before it was right: a short final group is the *most* significant
digits of the number, so the digits it does not carry are zero places at its
right, and CPython pads with `~` (the alphabet's last character), not `0`, then
drops the bytes the padding stands in for. Verified against every payload from
empty to ten bytes.

`binascii.Incomplete` is its own exception deriving from `Exception`, not a kind
of `binascii.Error`; the parentage is asserted in the fixture.

`io.StringIO` and `io.BytesIO` are the two file objects a program builds rather
than opens, so they are ordinary logic over a buffer. Both answer `read`,
`write`, `readline`, `seek`, `tell`, `getvalue`, the context-manager protocol
and iteration. `pickle.Pickler` and `pickle.Unpickler` hold the options the
module functions take and forward through the module object.

`pickle.dump` was passing a `bytes` result through `.encode`, which a `bytes`
value does not have; a pickle is already bytes, so the extra step was removed.

`types` gained `TracebackType`, `FrameType`, `CodeType` and `CellType` as real
type objects. Their instances are not produced yet: an exception's
`__traceback__` is `None`, because the runtime keeps no traceback object. That
is recorded as a deviation rather than faked.

| Behaviour | Evidence |
| --- | --- |
| `struct.Struct` compiling and forwarding | `stdlib_binary.nyx` |
| `struct.Struct` repr matching CPython | `stdlib_binary.nyx` |
| `b85encode`/`b85decode` round-tripping every length | `stdlib_binary.nyx` |
| `b32hexencode` matching the extended-hex alphabet | `stdlib_binary.nyx` |
| `binascii.Incomplete` not deriving from `Error` | `stdlib_binary.nyx` |
| `StringIO` reading, seeking and telling | `stdlib_binary.nyx` |
| `BytesIO` reading and writing in place | `stdlib_binary.nyx` |
| `Pickler`/`Unpickler` round-tripping through a file | `stdlib_binary.nyx` |
| `types` naming the traceback, module and function types | `stdlib_binary.nyx` |

### Module names, handler files and the digest size

Every module built in Rust now answers `__name__`. The sweep that found this
reported `AttributeError: module has no attribute '__name__'` on `math`, `os`,
`re`, `string`, `random`, `datetime` and `time` alike, because each module is a
dict assembled at import time and only the source modules set the name. The
name is set at the one place each kind of module is built: the shared tail of
`import_module`, the `files` module builder, the `datetime` builder, the
`modules` wrapper and the `re` builder.

`os.path.__name__` is not `os.path`: it is the path flavour, which is `ntpath`
on Windows and `posixpath` elsewhere. The value follows the platform the
interpreter was built for, not the one the fixture ran on.

`logging.FileHandler` is a `StreamHandler` that opens its own file, so `mode`,
`encoding` and `delay` mean what they say; the fixture writes two records
through a handler and formats them, then reads the file back.

`hmac.digest_size` exists and is `None`, and `hmac.block_size` does not exist at
all. Both facts are copied from the reference rather than inventing a size: the
first version reported SHA-256's 32 and offered a `block_size` of 64, and the
fixture diff caught both.

| Behaviour | Evidence |
| --- | --- |
| Every module answering `__name__` | `module_names.nyx` |
| `os.path.__name__` naming the path flavour | `module_names.nyx` |
| `hmac.digest_size` being `None` | `module_names.nyx` |
| `hmac.block_size` being absent | `module_names.nyx` |
| `logging.FileHandler` writing and flushing | probed against CPython |

### `gettext`

Includes a real GNU `.mo` reader, not a stub. The format is a header with a
magic number, a version, a message count and the offsets of two tables; each
table entry is a `(length, offset)` pair into a block of NUL-terminated strings.
The magic number also declares the byte order, so a catalog written on a
big-endian machine is read correctly.

Two details are easy to get wrong. An entry whose id is empty holds the metadata
header (`Content-Type`, `Plural-Forms`, ...) rather than a message, and those
header names must be folded to lower case because callers look them up as
`info()["content-type"]`. A plural entry stores both forms in one value joined by
NUL, so `ngettext` selects a form by splitting that value.

`NullTranslations` is the base class and returns messages unchanged, which is what
lets a program run before any catalog is installed, and it is also the documented
base for a subclass that adds behaviour of its own.

| Behaviour | Evidence |
| --- | --- |
| `NullTranslations` returning messages unchanged | `gettext_module.nyx` |
| `ngettext` singular and plural selection | `gettext_module.nyx` |
| `pgettext` / `npgettext` context lookup | `gettext_module.nyx` |
| `info()` and `charset()` on the null catalog | `gettext_module.nyx` |
| Subclassing to override `gettext` | `gettext_module.nyx` |
| Subclassing to override `ngettext` | `gettext_module.nyx` |
| `textdomain` and module-level `gettext` | `gettext_module.nyx` |
| `.mo` parsing, messages and plurals | verified against a generated catalog |
| `.mo` metadata header and declared charset | verified against a generated catalog |

### `ipaddress`

The address space is 128 bits and integers here are 64, so an address is held as
a list of 16-bit groups and the arithmetic that needs carries is done group by
group. Every common operation stays exact; only `int()` of an address wider than
64 bits raises `OverflowError`, and that is a limit the rest of the runtime
already has.

Four behaviours were got wrong on the first attempt and are worth recording,
because each is a place where the intuitive implementation differs from CPython:

* `is_private` is not a short list of RFC 1918 ranges. It is the IANA
  special-purpose registry, and it has *exceptions*: `192.0.0.9` and
  `192.0.0.10` sit inside a private /24 but are globally reachable, and
  `2001:1::1`, `2001:3::/32` and four others sit inside `2001::/23` and are
  reachable. So the test is membership in the table *and* absence from the
  exception table.
* `is_global` is not `not is_private`. `100.64.0.0/10` shared address space is
  neither, which is the one range in the registry where both are false.
* IPv6 `is_site_local` is a real check against `fec0::/10`, even though that
  block is also reserved, so an address there reports both flags.
* `collapse_addresses` has to merge *siblings*, not just drop contained
  networks: `10.0.0.0/24` and `10.0.1.0/24` collapse to `10.0.0.0/23`. Merging
  runs to a fixed point because combining two halves can leave the result
  adjacent to its own neighbour.

A network has no `__len__` in CPython, only `num_addresses`, so `__len__` was
removed rather than kept as a convenience.

| Behaviour | Evidence |
| --- | --- |
| Address parsing, `version`, `int()`, `is_private` | `ipaddress_module.nyx` |
| Address `+`/`-` with an integer and with another address | `ipaddress_module.nyx` |
| Network `num_addresses`, `network_address`, `broadcast_address` | `ipaddress_module.nyx` |
| `hosts()` excluding network and broadcast | `ipaddress_module.nyx` |
| `netmask` and `hostmask` for both families | `ipaddress_module.nyx` |
| Containment for an address and for a network | `ipaddress_module.nyx` |
| Strict and non-strict network construction | `ipaddress_module.nyx` |
| `subnets`, `supernet`, `address_exclude` | `ipaddress_module.nyx` |
| IPv6 text compression and `exploded` | `ipaddress_module.nyx` |
| `ipv4_mapped` for an IPv4-mapped address | `ipaddress_module.nyx` |
| `summarize_address_range` and `collapse_addresses` | `ipaddress_module.nyx` |
| `reverse_pointer`, `subnet_of`, `supernet_of` | `ipaddress_module.nyx` |
| Interface `network`, `ip`, `with_netmask`, `with_hostmask` | `ipaddress_module.nyx` |
| Flags: global, loopback, multicast, link-local, reserved, unspecified | `ipaddress_module.nyx` |

### `inspect`

The module did not exist, and two runtime gaps had to be closed first.

A function exposed only `__name__`, `__qualname__` and `__doc__`, so
`inspect.signature` had nothing to read. It now also reports `__defaults__` and
`__args__`. `__defaults__` holds only the trailing run of defaults, which is what
CPython does: `def f(a, b=1, c=2)` reports `(1, 2)`, and `def g(a)` reports
`None` rather than an empty tuple.

A module is a plain `dict` in this runtime, so `ismodule` cannot test a module
type. It tests for the `__nyx_module__` marker every module namespace carries
instead, which is the same marker `import_module` uses to recognise its own
output.

`getsource` raises `OSError` rather than returning the whole file. There is no
line table, so the text of one function cannot be recovered; returning the file
and calling it the function would be a silent lie.

| Behaviour | Evidence |
| --- | --- |
| `isclass` / `isfunction` / `ismethod` / `ismodule` / `isbuiltin` / `isroutine` | `inspect_module.nyx` |
| `getdoc` with indentation cleaning | `inspect_module.nyx` |
| `getfullargspec` reporting `args` and trailing `defaults` | `inspect_module.nyx` |
| `signature` rendering a parameter list | `inspect_module.nyx` |
| `getmembers` with a predicate | `inspect_module.nyx` |
| `getmro` and `cleandoc` | `inspect_module.nyx` |

### `pprint`, `numbers`, `weakref`, `filecmp`, `codecs`, `mimetypes`, `locale`, `getpass`

Eight Should-ship modules that are pure logic and needed no new primitives. The
batch also closed a real runtime bug: `os.stat` was listed in `OS_MEMBERS` but
never implemented, so `os.stat(path)` resolved to a built-in named `os_stat`
that had no dispatch arm and failed with `NameError`.

`numbers` needed virtual subclassing, which the runtime did not have either.
`cls.register(sub)` now stores `sub` on the class and on every ancestor, and
both `isinstance` and `issubclass` consult that registry. Spreading the entry
upwards at registration time keeps the lookup a single flat check, and it is
deliberately one-directional: registering `complex` against `Complex` must not
make a complex number a `Real`.

Behaviours worth noting:

* `pprint` breaks a structure only when its flat repr overflows the width, and a
  continuation line is indented to the column after the opener.
* `weakref` has no collector to notify it, so a reference is never cleared.
  `ref(x)()` still returns `x`, comparison and hashing follow the referent, and
  the containers behave as mappings — the identity contract is what callers
  rely on.
* `codecs.encode(b"...", "base64")` wraps at 76 columns with a trailing newline;
  `base64.b64encode` deliberately does not. `codecs.decode` returns bytes for
  the transport codecs, because what they decode is not necessarily text.
* `os.stat` returns an `os.stat_result` record whose `st_mode` carries the file
  kind in its top bits, which is what `stat.S_ISDIR` inspects.
* `locale.normalize` keeps the hyphen inside a codeset (`UTF-8`) and drops a
  `@modifier`, so `de_DE.UTF-8@euro` becomes `de_DE.UTF-8`.
* `getpass.getpass` raises `GetPassWarning` rather than reading a password it
  cannot hide; that is CPython's own fallback path, not a stub.

| Behaviour | Evidence |
| --- | --- |
| `pprint.pformat` line breaking at a width | `pprint_module.nyx` |
| `pprint` nested indentation | `pprint_module.nyx` |
| `numbers` tower membership for `int`/`float`/`complex`/`bool`/`Fraction` | `numbers_module.nyx` |
| `numbers` subclass relations up the tower | `numbers_module.nyx` |
| `weakref.ref` identity, equality, hashing | `weakref_module.nyx` |
| `WeakValueDictionary` / `WeakSet` behaviour | `weakref_module.nyx` |
| `filecmp.cmp` shallow and deep | `filecmp_module.nyx` |
| `filecmp.dircmp` same/diff/only buckets | `filecmp_module.nyx` |
| `codecs` rot13, base64, hex, and `LookupError` | `codecs_module.nyx` |
| `mimetypes.guess_type` including a compressed suffix | `mimetypes_module.nyx` |
| `mimetypes.add_type` affecting later guesses | `mimetypes_module.nyx` |
| `locale.normalize`, `strcoll`, `localeconv` | `locale_module.nyx` |
| `getpass.getuser` and `GetPassWarning` | `getpass_module.nyx` |
| `os.stat` returning `st_size`/`st_mode` | `filecmp_module.nyx` |

### `argparse`

The module did not exist.

The parser is described declaratively and then run over a list of tokens. Four
behaviours are easy to get wrong and each is covered by a test:

* The destination name of a flag is its long form, so `-v, --verbose` stores to
  `verbose`. Deriving it from the short form would silently break every caller
  that reads `args.verbose`.
* `-n5` is `-n 5`, but `-vh` is two flags. A short option consumes the rest of
  its token as a value only when the rest does not itself name a flag.
* `-h`/`--help` uses `SUPPRESS` rather than a default, so a parser that answers
  help does not add a `help` attribute to every namespace.
* A repeatable positional (`nargs="*"`) stays on its slot and absorbs every
  remaining token; advancing the index after the first would reject the second.

`error` writes to stderr and raises `SystemExit(2)`, which is what CPython does,
so a caller that catches it sees the same exit code.

| Behaviour | Evidence |
| --- | --- |
| `add_argument` with positional, flag, typed and counted arguments | `argparse_module.nyx` |
| `-v/--verbose` storing to `verbose` | `argparse_module.nyx` |
| `nargs="*"` absorbing remaining tokens | `argparse_module.nyx` |
| `--name=value` and `-n5` inline values | `argparse_module.nyx` |
| `--help` not appearing in the namespace | `argparse_module.nyx` |
| `action="count"` and `action="store_true"` | `argparse_module.nyx` |
| `choices` validation | `argparse_module.nyx` |
| `ArgumentError` / `ArgumentTypeError` / `Namespace` | `argparse_module.nyx` |

### `configparser`

The module did not exist.

A section is an ordered mapping rather than a plain `dict`, because a lookup has
to consult the section and then the DEFAULT section, and interpolation has to
reach back through the parser. Making it its own small class keeps
`.items()`/`.get()`/`.keys()` behaving like a mapping while letting
`__getitem__` interpolate.

Three details are easy to get wrong and are covered:

* `%(name)s` — the conversion character after the closing paren is part of the
  format, so leaving it in the output turns `1` into `1s`.
* `[DEFAULT]` is not a normal section. Reading it returns the inherited values,
  and it counts towards `len()`, but it is not listed by `sections()`.
* `%%` is a literal percent, so a value that is all percents round-trips.

Subclassing a built-in like `dict` is not supported in this runtime, which is why
the section is a class holding a dictionary rather than a `dict` subclass. That
is a limitation of the language, not of the module.

| Behaviour | Evidence |
| --- | --- |
| `read_string` / `get` / `getint` / `getboolean` | `configparser_module.nyx` |
| DEFAULT inheritance in `get` and `items` | `configparser_module.nyx` |
| `%(name)s` interpolation, including the conversion character | `configparser_module.nyx` |
| `RawConfigParser` leaving values uninterpolated | `configparser_module.nyx` |
| `write` round-tripping the configuration | `configparser_module.nyx` |
| `sections` / `options` / `has_section` / `has_option` | `configparser_module.nyx` |
| `NoSectionError`/`ParsingError` class hierarchy | `configparser_module.nyx` |

### `platform` and `csv`

Neither module existed.

`platform` reports what NYXO is running on, so a program that branches on the
platform gets the truth. Where a value has no cheap answer — the OS release, the
build date, the C library — the field is empty or a documented placeholder rather
than a fabricated string. In particular `python_implementation()` returns
`"NYXO"`, not `"CPython"`: borrowing the name would make a compatibility check
that reads it silently wrong. `uname()` returns a named record, so
`platform.uname().system` and `platform.uname()[0]` both work.

`csv` reads and writes the format rather than splitting on commas. A quoted field
may contain the delimiter, and a doubled quote is one literal quote. The format
has no comment syntax, so a field that starts with a hash is data; inventing a
comment rule would silently drop it. `QUOTE_MINIMAL` quotes a field
only when it has to, so round-tripping a value that needs no quoting leaves it
unchanged. `DictReader` consumes the header row lazily, on the first `next`, so a
caller may replace `fieldnames` before iterating.

Writing this module exposed a real limitation: `instance.__dict__[k] = v` does
not write back to the instance (deviation 35). `setattr` does, and the module
uses it. A program that mutates a configuration object through its `__dict__`
will silently see the old value, so the deviation is worth knowing about rather
than only documenting.

| Behaviour | Evidence |
| --- | --- |
| `platform.system`/`machine`/`architecture` | `platform_module.nyx` |
| `platform.python_version_tuple` returning strings | `platform_module.nyx` |
| `platform.uname()` by name and by index | `platform_module.nyx` |
| `platform.libc_ver`/`mac_ver` empty off their platform | `platform_module.nyx` |
| `csv.reader` with quoting and doubled quotes | `csv_module.nyx` |
| `csv.reader` with a custom delimiter | `csv_module.nyx` |
| `csv.writer` quoting only what needs it | `csv_module.nyx` |
| `csv.DictReader` / `csv.DictWriter` | `csv_module.nyx` |
| `csv.list_dialects` and dialect attributes | `csv_module.nyx` |

### `fnmatch` and `shlex`

Neither module existed, so `import fnmatch` and `import shlex` raised
`ImportError`.

`fnmatch` is a backtracking matcher rather than a translation into a regular
expression. The two languages overlap but are not the same — `*` and `?` and
`[...]` mean something different in each — so translating the pattern and hoping
is how a matcher ends up disagreeing on an edge case. The matcher remembers the
last `*` and retries from there on a mismatch, which is linear in practice and
cannot blow the stack. `fnmatch.translate` still exists, because a caller may
want the regex, and it now uses CPython 3.14's `\z` end-of-text anchor rather
than `\Z`, which is what the regex engine understands.

`bracket` edge cases that are easy to get wrong and are covered: `]` first in
the set is a literal, `[!...]` and `[^...]` both negate, `a-c` is a range, and
an unterminated `[` is a literal bracket.

`shlex` splits the way a POSIX shell does: quotes are consumed, backslash
escapes the next character, and an unquoted `#` starts a comment when comments
are enabled. `quote` leaves a string with no metacharacters alone so a command
line stays readable, and single-quotes anything else — the only quoting a POSIX
shell treats literally. `join` is the inverse of `split`, so a round trip through
both is an identity.

`re` gained `\z` as a synonym for `\Z`, which is a CPython 3.14 addition and
the anchor `translate` emits.

| Behaviour | Evidence |
| --- | --- |
| `fnmatch` / `fnmatchcase` case handling | `fnmatch_module.nyx` |
| `fnmatch.filter` preserving order | `fnmatch_module.nyx` |
| `*`, `?`, `[...]`, ranges, negation, literal `]` | `fnmatch_module.nyx` |
| `fnmatch.translate` producing an equivalent pattern | `fnmatch_module.nyx` |
| `shlex.split` with quotes, escapes, comments | `shlex_module.nyx` |
| `shlex.quote` / `shlex.join` round trip | `shlex_module.nyx` |
| `shlex.shlex` incremental token access | `shlex_module.nyx` |
| `re` accepting `\z` as end-of-text | `shlex_module.nyx` |

### `sys` and `os` primitives

`sys.hexversion`, `sys.float_info`, `sys.int_info`, `sys.version_info`,
`os.devnull`, `os.cpu_count`, `os.getpid`, `os.urandom`, `os.chmod`,
`os.access`, `os.symlink`, `os.link`, `os.truncate` and `os.path.islink` did not
exist, so a program that read any of them raised `AttributeError`.

`float_info` and `int_info` are named records rather than dicts: CPython exposes
them with both an index and a field name (`sys.float_info[0]` and
`sys.float_info.epsilon`), and a plain dict only answers the first. A record
also compares against a plain tuple of the same values, because
`sys.version_info >= (3, 10)` is how a compatibility check is written and a
record that only compared to a record would break every one of them.

Two module-builder bugs surfaced while wiring these up:

* A constant in `OS_MEMBERS` that is a string rather than a function
  (`os.devnull`) needs its own arm in the module-builder match, or it is
  installed as `builtin(dispatch)` and prints `<built-in function os_devnull>`
  instead of the path.
* `os.path.islink` is a separate member from `os.islink`, and only the latter
  was registered, so `os.path.islink` raised even though `dir(os)` listed it.

`os.urandom` and `secrets` share this runtime's non-cryptographic generator, and
both say so. Presenting a deterministic generator as a cryptographic one is the
one failure mode worse than not having the function.

| Behaviour | Evidence |
| --- | --- |
| `sys.hexversion`, `sys.version_info` index and field access | `os_sys_primitives.nyx` |
| `sys.float_info` / `sys.int_info` constants | `os_sys_primitives.nyx` |
| `sys.version_info` compared against a plain tuple | `introspection.nyx` |
| `os.devnull`, `os.pathsep`, `os.name` | `os_sys_primitives.nyx` |
| `os.cpu_count`, `os.getpid`, `os.urandom` | `os_sys_primitives.nyx` |
| `os.access`, `os.chmod`, `os.truncate` | `os_sys_primitives.nyx` |
| `os.symlink`, `os.link`, `os.path.islink` | `os_sys_primitives.nyx` |

### `fractions` and `statistics`

### `fractions`, `statistics`, and the rich-comparison protocol

`fractions` and `statistics` did not exist, so `from fractions import Fraction`
raised `ImportError`. Both are written out in the language.

`Fraction` keeps a numerator and a denominator with no common factor and a
positive denominator, so two fractions are equal exactly when their stored pairs
are equal. That normalisation is what makes arithmetic exact: `1/3 + 1/6` is
`1/2`, not the nearest float. A decimal string scales by its own power of ten, so
`Fraction("0.25")` is `1/4` rather than the float that `0.25` happens to be.

`statistics` returns the type CPython returns: an exact value only when the
caller supplied a `Fraction`, and a float (or an int, for a whole number) for
plain numeric input. `geometric_mean` averages logarithms rather than multiplying
the values, which is the algorithm CPython uses, so the last digit matches.
`quantiles` uses the exclusive method, which widens the data by one so the cut
points fall between observed values.

Four operator protocols were not being consulted, and each showed up as a real
failure rather than a nicety:

* `float(x)` ignored `__float__`, so `float(Fraction(1, 4))` raised.
* `abs(x)` ignored `__abs__`, so `abs(Fraction(-1, 2))` raised.
* `bool(x)` ignored `__bool__` and `__len__`, so `bool(Fraction(0))` was `True`.
* `<`, `<=`, `>`, `>=` ignored the rich-comparison dunders when the operands
  came from `sorted`, `min`, `max`, or `list.sort`. A class defining only
  `__lt__` sorted as if every pair were equal, which is a silently wrong order
  rather than an error.

`ordered_dunder` runs the forward method and then the reflected one, so
`1 < instance` works when only `__gt__` is defined. A `NotImplemented` result
moves on to the other side, which is the protocol. Sorting cannot call back into
the interpreter inside `sort_by`, because a comparison may run user code while
two elements of the vector are borrowed, so the ordering is decided first and the
items are then placed by it.

`math.floor`/`ceil`/`trunc` and `round` now consult `__floor__`/`__ceil__`/
`__trunc__`/`__round__` before coercing to a float, so `round(Fraction(7, 3), 2)`
is the exact `233/100`.

`decimal` is **not** shipped. A `Decimal` keeps as many significant digits as the
context allows — 28 by default — and a 28-digit coefficient does not fit the
machine integer this runtime uses for every `int`. Truncating the coefficient
would silently lose precision, so `decimal` stays absent rather than present and
wrong; it is blocked on the arbitrary-precision integer decision recorded above.

| Behaviour | Evidence |
| --- | --- |
| `Fraction` construction, normalisation, `numerator`/`denominator` | `fractions_statistics.nyx` |
| `Fraction` arithmetic, comparison, `divmod`, `**`, ordering | `fractions_statistics.nyx` |
| `Fraction.limit_denominator` via continued fractions | `fractions_statistics.nyx` |
| `float()`, `abs()`, `bool()` consulting the class protocol | `fractions_statistics.nyx` |
| `math.floor`/`ceil`/`trunc` and `round` consulting the class protocol | `fractions_statistics.nyx` |
| `sorted`/`min`/`max` honouring `__lt__`/`__gt__` | `fractions_statistics.nyx` |
| `statistics.mean`/`median`/`multimode`/`harmonic_mean` | `fractions_statistics.nyx` |
| `statistics.quantiles` exclusive interpolation | `fractions_statistics.nyx` |
| `statistics.pvariance`/`stdev`/`correlation`/`linear_regression` | `fractions_statistics.nyx` |

### `glob` and `shutil`

Neither module existed, so `import glob` raised `ImportError`. Both are written
out in the language over the `os` primitives, because each is a composition of
directory listing and file copying rather than a runtime primitive.

`glob` splits the pattern on the separator and matches one component at a time,
so a `*` never crosses a directory boundary — the rule that separates `glob`
from a regular expression. Component matching is a small backtracking matcher
over `*`, `?` and a `[...]` class, including a `!`-negated class and an unclosed
`[` treated as a literal. A `**` component is the one case that descends: it
matches zero or more directories, and without `recursive=True` it is rewritten to
a single `*`, which is what CPython does.

An absolute pattern is anchored at a root the walk cannot climb above. On
Windows a drive-relative pattern keeps its separator, so `C:` does not silently
mean the current directory on `C:`.

`shutil` copies through `os`, so a copy is a read followed by a write rather
than a kernel-level clone; the behaviour is identical across platforms at the
cost of a buffer. `move` renames when it can and falls back to copy-then-remove
across a device boundary. `which` resolves an extensionless command through
`PATHEXT` on Windows, because an executable there is only found with its
extension.

The `os` module gained `pathsep`, the four `F_OK`/`R_OK`/`W_OK`/`X_OK` access
modes, and `islink`, which `shutil.rmtree` needs so that it removes a symbolic
link rather than the tree it points at.

| Behaviour | Evidence |
| --- | --- |
| `glob.glob` with `*`, `?` and `[...]` classes | `glob_shutil.nyx` |
| A negated class and a wildcard not crossing a separator | `glob_shutil.nyx` |
| `glob.iglob`/`has_magic`/`escape` | `glob_shutil.nyx` |
| `glob.glob(..., recursive=True)` with `**` | `glob_shutil.nyx` |
| `shutil.copy`/`copy2`/`copytree`/`rmtree` | `glob_shutil.nyx` |
| `shutil.move` across a directory | `glob_shutil.nyx` |
| `shutil.which` against `PATH` | `glob_shutil.nyx` |
| `os.pathsep`, `os.F_OK`-family, `os.islink` | `glob_shutil.nyx` |

### `heapq` and `bisect`

Neither module existed, so `import heapq` raised `ImportError`. Both are written
out in the language, because each is a small algorithm over a plain list rather
than a runtime primitive.

`heapq` keeps a caller-supplied list in heap order, so a program that owns its
storage can still get heap behaviour. `_siftdown` lifts an item toward the root
and `_siftup` pushes one down; every public helper is a composition of the two.
`heappushpop` and `heapreplace` are single operations rather than a push
followed by a pop, which is what makes them cheaper and what a caller relying on
the return value observes.

`bisect` is binary search over an already sorted list. `bisect_left` and
`bisect_right` differ only where the value already occurs — before the run of
equal items and after it — and `insort_left`/`insort_right` inherit that
difference, which is what makes an insertion stable.

| Behaviour | Evidence |
| --- | --- |
| `heapq.heapify`/`heappush`/`heappop` | `collections_heapq_bisect.nyx` |
| `heapq.nsmallest`/`nlargest` | `collections_heapq_bisect.nyx` |
| `bisect.bisect_left`/`bisect_right` | `collections_heapq_bisect.nyx` |
| `bisect.insort` keeping the list sorted | `collections_heapq_bisect.nyx` |
| `deque` append/rotate/extend/maxlen/indexing | `collections_heapq_bisect.nyx` |
| `Counter`/`defaultdict`/`OrderedDict`/`namedtuple`/`ChainMap` | `collections_heapq_bisect.nyx` |

### `os.path` comparison helpers

`os.path` had the joining and splitting helpers but none of the comparison
ones, so `os.path.normcase` raised `AttributeError`. Three were added.

`normcase` folds a path for comparison, which on Windows means lowercasing and
normalising the separator, and elsewhere is the identity. A program that
compares two paths case-insensitively needs it, because the platform rule is not
something the caller can spell.

`commonprefix` compares two-or-more strings character by character, keeping the
shared leading text; it is a string operation, not a path one, so it does not
respect component boundaries. `commonpath` does respect them, so it compares
path components and never returns a partial component.

| Behaviour | Evidence |
| --- | --- |
| `os.path.normcase` folding on the host platform | `io_os_datetime.nyx` |
| `os.path.commonprefix` over several strings | `io_os_datetime.nyx` |
| `os.path.commonpath` over several paths | `io_os_datetime.nyx` |
| `io.StringIO`/`BytesIO` read/seek/tell/capability flags | `io_os_datetime.nyx` |
| `datetime` date/time/timedelta arithmetic and ISO forms | `io_os_datetime.nyx` |

### `random` seeding, and `math.cbrt`

`random` exposed only `random`, `randint`, `choice` and `shuffle`, so
`random.seed` raised `AttributeError`. A program that could not seed could not
make a run reproducible, which is the reason `seed` exists.

The generator state was a `static` declared inside `next_random`, so it was
private to that function: a second function could not read or write the same
state. It is now one module-level static, shared by every entry point.
`random.seed` maps a seed to that state, so the same seed yields the same
sequence. `seed` accepts `None`, `int`, `bool`, `float` and `str`; a zero seed is
mapped away, because zero means "seed from the clock".

`random` gained `uniform`, `sample`, `randrange`, `getrandbits`, `choices` and
`getstate`. `sample` draws without replacement, and `choices` takes `k` as a
keyword, so both differ from `choice` in a way a program can observe.

`math.cbrt` was missing from both the export list and the dispatcher. It is the
real cube root, which is negative for a negative input, unlike `x ** (1/3)`.

| Behaviour | Evidence |
| --- | --- |
| `random.seed` making a run reproducible | `random_math.nyx` |
| `random.uniform`/`sample`/`randrange`/`getrandbits` | `random_math.nyx` |
| `random.shuffle`/`choice` after a seed | `random_math.nyx` |
| `math.cbrt` of a positive and a negative value | `random_math.nyx` |
| `math.comb`/`perm`/`isqrt`/`gcd`/`lcm`/`prod` | `random_math.nyx` |
| `hashlib` digest sizes and `hashlib.new` | `random_math.nyx` |

### Binary file reads, and `pickle` interoperability

`open(path, "rb").read()` returned a `str`, not `bytes`. The read path decoded
the payload and let the mode pick the encoding, so a binary read produced
latin-1 text: a caller that then wrote a pickle or hashed the bytes got
different data from a caller that read the file with `Path.read_bytes`. A binary
read now reports `bytes`, and `readline`, `readlines` and iteration follow the
same rule, so a binary file object is binary all the way through.

That defect hid a second one. `pickle.dumps` refused any protocol above 1
(`PicklingError: only protocols 0 and 1 are implemented`), and `pickle.loads`
could not read a protocol-2 stream at all. `loads` on a CPython-written protocol
5 pickle failed with `UnpicklingError: unknown opcode`, so a pickle written by
CPython could not be read here at all. The reader now accepts the binary
opcodes a modern stream uses: `MEMOIZE` (0x94), `FRAME` (0x97),
`BYTEARRAY8`/`BINBYTES8` and the short `TUPLE1`..`TUPLE3`/`TUPLE` forms.

`SETITEMS` (`u`) read the top of the stack before popping to the mark, so it
targeted the last value pushed rather than the dict underneath and raised
`TypeError: 'tuple' object does not support item assignment`. The mark is popped
first now.

`dumps` asks for a protocol above 1 by writing protocol 1 rather than refusing:
the opcode stream is self-describing, so both sides read it, and a caller asking
for a newer protocol gets a correct pickle instead of an error. A protocol above
`HIGHEST_PROTOCOL` is a `ValueError`, as in CPython.

| Behaviour | Evidence |
| --- | --- |
| `open(path, "rb").read()` returning `bytes` | `pickle_urllib.nyx` |
| `pickle.loads` of a CPython protocol-5 stream | corpus fixture `pickle_urllib` |
| `pickle.dumps(protocol=2..5)` round-tripping | `pickle_urllib.nyx` |
| `SETITEMS` filling the dict below the mark | `pickle_urllib.nyx` |
| `pickle` round-trip of every scalar and container | `pickle_urllib.nyx` |
| `urllib.parse` quote/unquote/urlencode/urljoin/urlparse | `pickle_urllib.nyx` |

### Recording warnings, and a stale module snapshot

`warnings.catch_warnings(record=True)` returned an empty list. Three separate
defects stacked up.

The collector was a module global initialised to `[]`, and the guard that
decided whether to record was `if _collector:`, which is false for an empty
list. Nothing could ever be recorded. The sentinel is now `None`, so an empty
list is a legitimate target.

Assigning a module global through `global _collector` never reached the module
object. A module is a dict here, and the dict is a snapshot taken when the
module finished loading, so a name a module function later rebinds through
`global` was stale on every read. The scope recorded in `module_scopes` is now
asked before the snapshot, which is what makes a rebound global visible.

`record=True` also printed the warning to stderr. A recording context now
collects the warning and suppresses the line, because `record=True` asks for the
objects instead of the text.

The recorded entries were the exceptions themselves, so `w[0].category` raised
`AttributeError`. CPython records a wrapper, so a `_WarningMessage` carrying
`message`, `category`, `filename`, `lineno`, `line` and `source` is what a
recording context now collects. `w[0].message` is the warning exception, whose
`args` holds the text.

| Behaviour | Evidence |
| --- | --- |
| `catch_warnings(record=True)` collecting entries | `logging_warnings.nyx` |
| `WarningMessage.category`/`.message` | `logging_warnings.nyx` |
| A rebound module global visible through the module | `logging_warnings.nyx` |
| `simplefilter("ignore")` suppressing a warning | `logging_warnings.nyx` |
| `logging` levels, `getLevelName`, handler formatting | `logging_warnings.nyx` |
| A custom `logging.Handler` receiving records | `logging_warnings.nyx` |

### `enum` lookup, flag operators, and integer members

`Color(1)` and `Color["GREEN"]` raised `TypeError: Color() takes no arguments`.
The metaclass had `__getitem__` but no `__call__`, so by-value lookup — the way a
stored number becomes a member again — was unreachable. It now returns the
matching member and raises `ValueError` for an unknown value.

`Flag` and `IntFlag` had no bitwise operators, so `Flag.A | Flag.B` raised
`TypeError`. A combination that matches a declared member resolves to that
member; an unmatched combination becomes an anonymous member, which prints as
`Flag(3)` rather than a name, matching what CPython does. `__repr__` shows the
number for an anonymous member and the name for a declared one.

`IntEnum` and `IntFlag` members were not usable as integers: `int(IntE.ONE)`
failed because neither defined `__int__`/`__index__`, and `IntE.ONE + 1` failed
because neither defined arithmetic. Both now delegate to the stored value, and
arithmetic yields a plain integer rather than a member. `IntE.ONE == 1` was
`False`, because `Enum.__eq__` is identity; an `IntEnum` comparison now compares
the value. `IntFlag` also prints as its number, like `IntEnum`.

| Behaviour | Evidence |
| --- | --- |
| `Color(1)` by value, `ValueError` on a miss | `enum_contextlib_copy.nyx` |
| `Color["GREEN"]` by name, `KeyError` on a miss | `enum_contextlib_copy.nyx` |
| `Flag.A` combined with `Flag.B` and anonymous combinations | `enum_contextlib_copy.nyx` |
| `int(IntFlag.A)`, `IntE.ONE + 1`, value equality | `enum_contextlib_copy.nyx` |
| `contextlib.suppress`/`contextmanager`/`ExitStack` | `enum_contextlib_copy.nyx` |
| `copy.copy` shallow and `copy.deepcopy` deep | `enum_contextlib_copy.nyx` |

### `functools.partial` attributes, `itertools.filterfalse`, and `operator` getters

`functools.partial` returned a closure with no attributes, so reading `.func` or
`.args` on it raised `AttributeError`. The function and the bound positional
arguments are now recorded on the partial, which is what a program wrapping one
reads.

`itertools.filterfalse` was missing from the module entirely. It keeps the items
the predicate rejects, which is the complement of `filter`.

`operator.methodcaller` returned its marker dict, but the call path fell through
to the generic "not callable" arm for any dict, so calling one raised
`TypeError: 'dict' object is not callable`. The marker is now recognised in
`call_value` and routed to the getter, while a plain dict still reports that it
is not callable.

| Behaviour | Evidence |
| --- | --- |
| `partial.func` / `partial.args` | `functools_itertools.nyx` |
| `itertools.filterfalse` | `functools_itertools.nyx` |
| `operator.methodcaller`/`attrgetter`/`itemgetter` | `functools_itertools.nyx` |
| `lru_cache` hit/miss accounting | `functools_itertools.nyx` |
| `itertools.groupby`/`pairwise`/`starmap` | `functools_itertools.nyx` |

### Path flavours, `json` separators, and `pathlib` rewrites

`import os.path` raised `ImportError` even though `os.path` worked as an
attribute, and `import os.path` also replaced `os` with a stub holding only
`path`, so `os.sep` became unreachable. A dotted import now resolves the real
parent module and attaches the child to it.

`posixpath` and `ntpath` were absent. `posixpath` is written out in the language,
because the host helpers follow the host separator and the POSIX flavour
disagrees on every join. `normpath` keeps a leading double slash, which is the
one case POSIX does not collapse.

`os.path.basename` returned the directory for a path that already ended in a
separator: `/a/b/` should report the empty string, because such a path names no
final component. `pathlib.Path` gained `with_suffix`, `with_name` and
`with_stem`.

`json.dumps` ignored `separators`, so a caller asking for `(",", ":")` got the
default spacing. The pair is now honoured for both arrays and objects.

| Behaviour | Evidence |
| --- | --- |
| `import os.path` keeping the whole `os` module | `os_path_json.nyx` |
| `posixpath` join/split/splitext/dirname/normpath | `os_path_json.nyx` |
| `posixpath.normpath("//a//b")` keeping the double slash | `os_path_json.nyx` |
| `os.path.basename` of a trailing-separator path | `os_path_json.nyx` |
| `json.dumps(separators=...)` | `os_path_json.nyx` |
| `pathlib.Path.with_suffix`/`with_name`/`with_stem` | `os_path_json.nyx` |

### `hmac` one-shot digest and `textwrap` helpers

`hmac.digest(key, msg, digest)` was missing, so the one-shot form raised
`AttributeError` where `hmac.new(...).digest()` worked. It now builds the MAC
and returns the same raw bytes.

The `hashlib.algorithms_guaranteed` set holds the same names as the reference,
but a set iterates in hash order, and CPython randomises string hashes per run,
so the printed order is not stable. The fixture sorts the names, which compares
the membership rather than the seed.

| Behaviour | Evidence |
| --- | --- |
| `hmac.digest` | `hash_textwrap.nyx` |
| `hashlib` digest/copy/name/sizes | `hash_textwrap.nyx` |
| `hmac.compare_digest` | `hash_textwrap.nyx` |
| `textwrap.shorten`/`wrap`/`fill`/`dedent`/`indent` | `hash_textwrap.nyx` |

### `io` buffer objects

`StringIO` and `BytesIO` did not declare `closed` until `close()` ran, so
reading `s.closed` on an open buffer raised `AttributeError`. Both now start
closed-flagged false, and a read or write on a closed buffer raises the
`ValueError` the reference raises rather than returning stale data.

The three capability predicates `readable`, `writable` and `seekable` were
missing from both; a memory buffer is all three, so each now answers `True`.

| Behaviour | Evidence |
| --- | --- |
| `StringIO.closed` before and after close | `io_buffers.nyx` |
| Reading a closed buffer raising `ValueError` | `io_buffers.nyx` |
| `StringIO` seek/tell/read/readline/readlines | `io_buffers.nyx` |
| `BytesIO` negative seek from the end | `io_buffers.nyx` |
| `readable`/`writable`/`seekable` | `io_buffers.nyx` |

### `collections` extras

`Counter.update`, `Counter.subtract` and `Counter.elements` were missing, so a
program that adjusted counts raised `AttributeError`. All three are now
generated methods: `update` and `subtract` accept an iterable of keys, a mapping
of counts and keyword counts, and `elements` repeats each key by its count in
insertion order. The four set-like operators (`+`, `-`, `&`, `|`) were also
missing; they combine the counts, drop anything at or below zero, and return a
`Counter` rather than a bare dict so the `repr` keeps its spelling.

`collections.defaultdict` returned a plain dict, so a missing key raised
`KeyError` instead of calling the factory — the one behaviour that makes it a
`defaultdict`. It is now a real class carrying its mapping and its factory, with
`__missing__` filling a missing key by calling the factory and storing the
result. Because it is a mapping only through its methods, `dict(dd)` now copies
through the mapping protocol rather than iterating keys as pairs, which was what
raised `dictionary update sequence element has length != 2`.

| Behaviour | Evidence |
| --- | --- |
| `Counter.update`/`subtract`/`elements` | `collections_extras.nyx` |
| `Counter` `+`, `-`, `&`, `\|` returning a `Counter` | `collections_extras.nyx` |
| `defaultdict` factory on a missing key | `collections_extras.nyx` |
| `dict(defaultdict)` through the mapping protocol | `collections_extras.nyx` |
| `deque` `maxlen`, `rotate`, `extendleft` | `collections_extras.nyx` |
| `OrderedDict.move_to_end`/`popitem` | `collections_extras.nyx` |

### Dataclass field options

`dataclasses.fields(C)` reported `type` as `None` for every field. The
annotation was read only for its name, so the value the class body wrote was
dropped; it now travels with the name and `fields()` reports it.

`@dataclass(frozen=True)` produced an unhashable class, so hashing an instance
raised `TypeError`. A frozen dataclass is hashable precisely because its fields
cannot change under the hash, so `__hash__` is now generated from the compared
fields, matching what the reference hashes.

`@dataclass(order=True)` produced no comparison methods at all, so `<` raised
`TypeError`. The four ordering methods are now generated as a tuple comparison
of the compared fields, which is what makes the first differing field decide.

| Behaviour | Evidence |
| --- | --- |
| `fields()` reporting the annotation | `dataclass_options.nyx` |
| Frozen dataclass hashing | `dataclass_options.nyx` |
| Frozen instance rejecting assignment | `dataclass_options.nyx` |
| `order=True` comparisons | `dataclass_options.nyx` |
| `repr=False` field omitted from `__repr__` | `dataclass_options.nyx` |
| `default_factory` giving each instance its own value | `dataclass_options.nyx` |

### `time` records and parsers

`time.gmtime`/`localtime` returned a plain nine-tuple, so a program reading
`t.tm_year` raised an `AttributeError`. The record is now `time.struct_time`, a
class that answers its nine fields by name and still indexes, slices, iterates,
compares and hashes like the tuple it wraps. `strftime` and `asctime` accept
either spelling.

`time.strptime`, `time.asctime` and `time.ctime` were missing. `strptime` parses
into the record by converting the recovered fields to a timestamp, so the
day-of-week and day-of-year the reference fills in are computed rather than
guessed. `%c`, `%x`, `%X`, `%U`, `%W` and `%e` were missing from `strftime`;
the first three expand to the C locale's spellings, and the week numbers count
whole weeks before the day.

`time.ctime` reads the local clock, and the runtime has no timezone database, so
it reports UTC. That is the same deviation `localtime` already carries, and the
fixture does not compare it.

| Behaviour | Evidence |
| --- | --- |
| `struct_time` field names | `time_module.nyx`, `struct_time.nyx` |
| `struct_time` indexing, slicing, iteration, equality | `struct_time.nyx` |
| `time.strptime` | `time_module.nyx` |
| `time.asctime`/`ctime` | `time_module.nyx` |
| `strftime` `%c`/`%x`/`%X`/`%U`/`%W`/`%e` | `time_module.nyx` |

### `datetime` extras and `string.Template`

`datetime.isoweekday` was missing entirely: the `date` half had it, the
`datetime` half did not, so a `datetime` reporting its day number raised a
`NameError` naming an internal helper. It is `weekday` shifted so Monday is 1.

`datetime.fromtimestamp` was missing too. The fields are computed in UTC and the
offset is recorded separately, which is what the `tz` argument changes; a naive
result carries no offset at all. `datetime.timezone` did not exist, so it is now
a class whose `utc` member is a real instance with a zero offset, printing as
`UTC` rather than as a bare object.

`string.Template` raised a "not implemented" error. It is a class here, with
`substitute`, `safe_substitute` and `get_identifiers` sharing one renderer that
reads `$name` and `${name}` and treats `$$` as a literal dollar. A name with no
value raises `KeyError` from `substitute` and is left in place by
`safe_substitute`, which is how a caller tells the two apart.

`pathlib.PurePosixPath` did not resolve; the module exposed only `Path` and
`PurePath`. Every spelling now names the same class, which is what a program
reading `suffix` or `stem` needs.

| Behaviour | Evidence |
| --- | --- |
| `datetime.isoweekday` | `datetime_extras.nyx` |
| `datetime.fromtimestamp` with a timezone | `datetime_extras.nyx` |
| `timezone.utc` printing as `UTC` | `datetime_extras.nyx` |
| `Template.substitute`/`safe_substitute`/`get_identifiers` | `datetime_extras.nyx` |
| `PurePosixPath` suffix and stem | `datetime_extras.nyx` |

### `re` match extras and `__class__`

`re.sub`'s `count` was read positionally only, so `re.sub(..., count=2)`
replaced every match where the reference replaces two. It is now read from
either place, and the positional form stays available because the reference
still accepts it, with a deprecation warning we do not emit.

`Match.group(n, m)` returned a single group where the reference returns a tuple,
one entry per requested group. `Match.groupdict()` and `Match.expand()` were
missing; both are built from the spans and the named map the match already
carries, so `expand` uses the same template helper `sub` does.

`groupdict`'s default arrives as the dataclasses sentinel rather than `None`,
because a generated method's unused default is that sentinel here. Treating it as
"no default" keeps the reference's `None` for a group that did not take part.

`x.__class__` answered only for a user instance. It now answers for every value:
an instance reports its own class, a class reports its metaclass (normally
`type`), and anything else reports the built-in type name it denotes. That needed
two more pieces: `type(x)` and the bare name `list` have to be the same object
under `is`, so identity across the two spellings was added; and `__name__`/
`__qualname__`/`__module__` on a module-qualified type name split the name into
its leaf and prefix.

`re.finditer` returns a list here where the reference returns a `callable_iterator`.
The values it yields match; only `type(...).__name__` differs, which is recorded
as deviation 37 rather than fixed, because no in-tree iterator type is exposed
under that name. The member values are identical.

| Behaviour | Evidence |
| --- | --- |
| `sub` honouring a keyword `count` | `re_match_extras.nyx` |
| `subn` reporting the replacement count | `re_match_extras.nyx` |
| `Match.groupdict` with and without a default | `re_match_extras.nyx` |
| `Match.expand` using the captured groups | `re_match_extras.nyx` |
| `Match.group` with several groups | `re_match_extras.nyx` |
| `__class__` on lists, tuples, floats, None and bools | `re_match_extras.nyx` |
| `__class__` on a user class being `type` | `re_match_extras.nyx` |

### `frozenset` as a type of its own

`frozenset` was built by the `set` constructor and stored as a `set`, so
`type(frozenset())` was `set`, its repr was `{1, 2}` rather than
`frozenset({1, 2})`, and `isinstance(x, frozenset)` was always `False`. It now
has its own variant, and with it its own type name, repr, truthiness, `len`, and
membership.

The operators follow the left operand's type, which the probe corrected: an
earlier version froze the result whenever *either* side was frozen, but
`{1} | frozenset()` is a `set` in the reference while `frozenset() | {1}` is a
`frozenset`. A frozen set answers only the read-only methods; a mutator is an
attribute error.

A frozen set is hashable, and only when each member is, so it can be a
dictionary key where a set cannot. The hash sums the member hashes so insertion
order cannot change it.

`pickle` could not write a `set`, `frozenset` or `complex` at all — the writer
raised `PicklingError: cannot pickle 'set' in protocol 0`. All three are written
through `REDUCE` on a rebuilt call, which is how the reference writes them in
every protocol, and the reader resolves the `__builtin__` names a protocol-0
stream uses.

The truthiness arm was the one that mattered most: without it an empty
`frozenset` was truthy, so `abc.ABCMeta` refused to instantiate every concrete
subclass. The corpus test caught it immediately.

| Behaviour | Evidence |
| --- | --- |
| `type(frozenset()).__name__` | `frozenset_types.nyx` |
| `frozenset` repr and empty repr | `frozenset_types.nyx` |
| `isinstance(x, frozenset)` and not for a set | `frozenset_types.nyx` |
| set/frozenset equality and membership | `frozenset_types.nyx` |
| operator results following the left operand | `frozenset_types.nyx` |
| a frozen set working as a dictionary key | `frozenset_types.nyx` |
| a set being rejected as a key | `frozenset_types.nyx` |
| pickling set, frozenset and complex | `frozenset_types.nyx` |
| an empty frozenset being falsy | `stdlib_logic.nyx` |

### `json.dumps` ordering

`sort_keys` was accepted and dropped, so `dumps({"b": 1, "a": 2}, sort_keys=True)`
wrote the insertion order where the reference writes `{"a": 2, "b": 1}`. The
encoder now carries an `Options` value through every recursive call, so nested
objects are sorted too — the first fix only reordered the top level, which the
probe caught on `{"z": {"y": 1, "x": 2}}`.

A list keeps its order; only object members are sorted. `indent` and the other
spacing options stay accepted-and-ignored, which is a formatting deviation and
is recorded as one, so it cannot be asserted in a corpus fixture where the
`.expected` file has to match the reference byte for byte.

| Behaviour | Evidence |
| --- | --- |
| `sort_keys` at the top level | `json_sort_keys.nyx` |
| `sort_keys` in a nested object | `json_sort_keys.nyx` |
| `sort_keys=False` keeping insertion order | `json_sort_keys.nyx` |
| a list keeping its order | `json_sort_keys.nyx` |
| a sorted round trip equalling the original | `json_sort_keys.nyx` |

### Signatures the sweep found missing

Probing the must-ship modules against the reference turned up five real gaps
rather than the ten a name list suggested: `math.remainder`,
`dataclasses.InitVar`, `enum.StrEnum`, `contextlib.redirect_stderr` and the
traceback classes. `abc.register` and `warnings.Warning` are absent from
the reference interpreter too, so neither was added.

`math.remainder(x, y)` is `x - n*y` for the nearest integer `n`, which differs
from `fmod` when the quotient is past the halfway point. `round_ties_even`
supplies the rounding CPython uses.

`dataclasses.InitVar` prints as `<class 'dataclasses.InitVar'>` and reports
`__name__ == "InitVar"`. That needed two things: a type value carrying a
module-qualified name, and `__name__`/`__qualname__`/`__module__` on such a
value splitting the name into its leaf and prefix. A first attempt made
`__name__` the whole qualified string, which the fixture diff caught.

`enum.StrEnum` is a `str` enum whose `__str__` is its value. Members are not
real `str` instances, because `__new__` is not honoured (deviation 26), so
`isinstance(Color.RED, str)` is `False` where CPython says `True`; the printing
and the `.value` are right.

`contextlib.redirect_stderr` is the stderr twin of `redirect_stdout`.

### Tracebacks, captured

`traceback.format_exception_only` had a real defect: the three-argument form
took the type and the value separately but ignored the value, so it printed
`builtin_function_or_method: boom` where the reference prints
`ValueError: boom`. It now builds the line from the value and takes the name
from the type.

`traceback.TracebackException` captures an exception so its report survives the
handler. `str()` of one is the exception's message, not the whole report, and
`format_exception_only()` is a generator, both of which the fixture diff
corrected. Its `format()` and `format_exception_only()` reach the module
functions through the module object, because a method sharing a name with a
module function resolves the bare name to itself.

`traceback.FrameSummary` and `traceback.StackSummary` round out the surface.

`e.__traceback__` is still `None` (deviation 36), so `extract_tb` has nothing to
walk; the report a handler sees is built from the frames the unwinding recorded.

| Behaviour | Evidence |
| --- | --- |
| `math.remainder` rounding to nearest | `stdlib_signatures.nyx` |
| `StrEnum` printing as its value | `stdlib_signatures.nyx` |
| `InitVar` printing with its module | `stdlib_signatures.nyx` |
| `InitVar.__name__` being the leaf | `stdlib_signatures.nyx` |
| `redirect_stderr` existing | `stdlib_signatures.nyx` |
| `format_exception_only` with type and value | `traceback_capture.nyx` |
| `TracebackException` surviving the handler | `traceback_capture.nyx` |
| `TracebackException.__str__` being the message | `traceback_capture.nyx` |
| `format_exception_only()` being a generator | `traceback_capture.nyx` |

### Blocked

The decisions listed in `docs/resolution/decision-register.md` are still open.
D1-D4 and D12 block Phase 1 work (Python interop surface, packaging, ownership);
D5 and D6 block the Cranelift and LLVM tiers. The licence is unresolved, so this
repository must not be published or distributed.

34. **`sys.version_info` is a plain tuple, and a standard stream prints as
    `<stdout>`.** The five fields compare and slice as the tuple they stand for,
    which is what a version check does, but the named fields (`major`, `minor`
    and the rest) are not readable, because a tuple cannot carry attributes
    here. A stream reports `<stdout>`/`<stderr>` rather than the
    `_io.TextIOWrapper` repr with its name, mode and encoding, since there is no
    descriptor layer behind it.

35. **`instance.__dict__` is a snapshot, not a live mapping.** Reading it
    matches CPython, but a write through it does not carry back to the
    instance, because attribute storage is a plain `HashMap` rather than a
    dictionary the instance shares. `cached_property` works around this by
    owning its cache. A descriptor that genuinely needs the instance's own
    storage, as CPython's does, would need `Instance::attrs` to be a shared
    dictionary.

36. **An exception carries no traceback object.** `e.__traceback__` is `None`,
    because the runtime records where a failure happened for the message it
    prints but does not keep the frame chain. `types.TracebackType` names the
    type CPython would hand back; producing a real instance would need the
    interpreter to retain a frame stack rather than a single position.

37. **`Class.__module__` records the module a class was defined in.** The
    runtime swaps in the module name while a module body runs, so
    `email.header.Header.__module__` is `email.header` and `repr()` of an
    instance is prefixed the way CPython's is. A class defined by the script
    itself reports `__main__`, which `repr` leaves off, matching CPython.

38. **An ordinary function does not record loop positions in the enclosing
    generator's run state.** Calling a plain function from inside a generator
    used to let a `return` from that function's `for` loop leave a stale
    position behind; the next call then resumed at the old index, so two
    successive calls could observe different iterables. `call_function` saves
    and restores `gen_run` around the body, so only a generator's own loops
    are tracked.

39. **`yield from` drives containers through `iter()`.** `yield from [1, 2]`
    previously yielded nothing, because the delegation path only knew how to
    advance a generator or an object with `__next__`. `make_iterator` now
    wraps a container in the runtime's sequence iterator, so a delegating
    generator over a list, tuple, range or string yields every item.

40. **Built-in containers answer the operator dunders that duck typing
    probes.** `list`, `dict`, `tuple`, `str`, `bytes`, `range` and the sets
    expose `__getitem__`/`__setitem__`/`__delitem__`/`__eq__`/`__ne__`
    alongside `__len__`/`__str__`/`__repr__`/`__contains__`/`__iter__`, which
    is what `collections.OrderedDict.__eq__` and `defaultdict.__eq__` test
    with `hasattr(other, "__getitem__")`. Without them a plain `dict` compared
    unequal to an equal `OrderedDict`.

### Email package

`email` is real NYXO source in `crates/nyx_runtime/src/pysource.rs`, one
`EMAIL_*` constant per module, spliced against the CPython 3.14 sidecar
reference. The
modules that have landed and their state:

- `email` (package `__init__`), `email.errors`, `email.utils`,
  `email.quoprimime`, `email.base64mime`, `email.encoders`, `email.charset`,
  `email.header`, `email.iterators`, `email._policybase`, `email._encoded_words`,
  `email.message`, `email.feedparser`, `email.parser`, `email.generator`, and
  the nine `email.mime.*` modules.
- `email.generator` produces byte-identical output to the reference
  interpreter for
  `as_string`, `as_bytes`, `flatten`, `BytesGenerator`, `DecodedGenerator`,
  `mangle_from_`, `unixfrom`, `preamble`/`epilogue` and `_make_boundary`.
- `email.parser`/`email.feedparser` parse multipart messages exactly as CPython
  does, including the `NeedMoreData` protocol.
- `email.utils.decode_rfc2231` returns a list rather than a tuple, as CPython's
  `utils.py` does.

`email.policy`, `email.headerregistry`, `email.contentmanager` and
`email._header_value_parser` are not implemented. They subclass built-in types
(`TokenList(list)` in `_header_value_parser.py`), and this tier cannot yet
instantiate a subclass of a built-in, so `email.mime.*` raises `ImportError`
for `email.policy`. The test case `email_module.nyx` covers everything that
does work and agrees with the reference interpreter byte for byte.

37. **A built-in type object answers `__mro__`, `mro()` and `__new__`.** The
    whole `email` package walks `type(obj).__mro__` to find a registered
    content handler, so `str`, `type` and the rest have to report a
    linearisation rather than raising `AttributeError`. `Value::builtin_type_mro`
    hard-codes the chain each built-in type has (`bool -> int -> object`,
    `str -> object`, and so on); a type that is not in the table reports
    `object` alone. The table is the only place the hierarchy is written down,
    so it is also what `mro()` and `__mro__` share, and both spellings of a
    built-in type (`Value::Builtin` as a module global and `Value::BuiltinType`
    from `type(x)`) hash to the same key.

38. **`type(str)` is `type`, not `builtin_function_or_method`.** A built-in
    type object is a class, so its own type is the metaclass. Reporting the
    function type broke `type(obj).__mro__` for every built-in, which is what
    the content-manager lookup depends on.

39. **`object.__ne__` is derived from `__eq__`.** A class that defines only
    `__eq__` inherits CPython's `object.__ne__`, which negates the equality
    result. The operator table used to answer `!=` structurally instead, so
    `email.charset.Charset("utf-8") != "utf-8"` was `True` even though
    `__eq__` said `False`. `Interp::compare` now checks, before dispatching,
    whether either side overrides `__ne__`; when neither does it negates the
    result of `__eq__`.

40. **`str(bytes, encoding[, errors])` decodes.** `str(b"abc")` is still the
    `b'abc'` spelling, as in CPython, but the two- and three-argument forms
    decode through `decode_to_string` with the requested handler.
    `email.mime.application` builds its payload with `str(_bencode(orig),
    "ascii")`, so without the decode the base64 text was stored verbatim and
    `get_payload(decode=True)` returned nothing.

41. **`import a.b.c` creates every dotted prefix.** Binding the submodule on
    its parent only handled `a.b`, so `import email.mime.text` left
    `email.mime` unset and `email.mime.text.MIMEText` failed with
    `module has no attribute 'mime'`. The dotted import splits at the last dot
    and builds each parent in turn, which also keeps the key on the parent
    undotted.

42. **`email.utils.decode_rfc2231` returns a `list`.** The sidecar (CPython
    3.14.7) changed the return from a three-tuple to a list; the ported body
    had the older tuple, which the corpus caught. `email.utils._sanitize` is also present,
    since `email.headerregistry` calls it.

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

Recorded deviations: `repr()` of a plain function is `<function name>` with no
address, so `print(C.method)` cannot be byte-identical; `type()` of a built-in value
still returns its type name as a string. The MRO is now C3 linearisation, so a
diamond orders as CPython orders it.

The class object also grew the attributes a program needs to introspect a
hierarchy: `__mro__` is the full linearisation ending in `object`, `__dict__` is
the class body as a mapping, and `__doc__` is the docstring or `None`. `object`
itself is a built-in type rather than a `Class` here, so it is appended when
`__mro__` is rendered instead of taking part in the merge.

Evidence: `crates/nyx_runtime/tests/cases/class_mro.nyx` (7 output lines) and
`crates/nyx_runtime/tests/cases/oop.nyx`.

### The attribute protocol (built this session)

`docs/spec/04-runtime-and-memory.md:89` requires attribute assignment to follow
data descriptors, then `__setattr__`, then the instance dict. `__setattr__` was
not consulted at all: a class that defined one to validate or transform its
attributes was silently ignored, because `set_attr` wrote straight to the
instance dict. It now dispatches to the hook, which receives the name and value
and wraps data descriptors as CPython does.

Delegating from a hook needs a way to write without re-entering it, so `object`
now defines `__setattr__` and `__delattr__`. They share `set_attr_raw` with the
default path, which is the store the hook is replacing; calling the public
`set_attr` from the hook recursed until the stack overflowed.

Instances also gained `__dict__`, the own attribute table. `Instance` carries an
`attr_order` list alongside the `HashMap`, so `__dict__` lists attributes in
insertion order rather than hash order. `__dict__` is a snapshot rather than a
live mapping — reading it matches CPython and a write through it does not carry
back — because attribute storage is a `HashMap` here and a live view would need
a new `Value` variant. That is recorded as deviation 22.

Evidence: `crates/nyx_runtime/tests/cases/attribute_protocol.nyx` (12 output
lines, diffed against the CPython sidecar before installation).

### Class creation hooks and slots (built this session)

`docs/spec/04-runtime-and-memory.md:79` requires class creation to run
`__set_name__` and `__init_subclass__` in Python's documented order, and line 86
requires `__slots__`. None of the three existed.

`__slots__` is read from the class body as either a string or any sequence of
strings, flattened into `Class::slots` and then removed from the namespace so it
does not appear in `__dict__`. A class that declares slots suppresses `__dict__`
unless a base already provides one, so `hasattr(instance, "__dict__")` is
`False` and assigning a name that is not a slot raises CPython's
`... and no __dict__ for setting new attributes`. `class_slots` walks the MRO so
an inherited slot stays assignable, and `class_has_dict` stops at the first base
that already has a dict.

`__set_name__` runs once the class body is complete and before decorators, on
every value that defines it, receiving the owner class and the attribute name.
A user instance used as a descriptor also gets the descriptor protocol:
`__get__` is consulted on instance access with `(instance, owner)` and on class
access with `(None, owner)`, which is the difference between `U().d` and `U.d`.

`__init_subclass__` runs on the *parents* of the new class, bound to the new
class, so `cls` is the subclass and a class never triggers its own hook. An
earlier attempt bound the base and produced the parent's name in the log.

Evidence: `crates/nyx_runtime/tests/cases/class_protocol.nyx` (7 output lines,
diffed against the CPython sidecar before installation).

### f-string debug form and `str.format` fields (built this session)

`f"{expr=}"` is the self-documenting form: the source text of the expression,
its `=`, and any whitespace around it are emitted before the value, and `repr`
is used unless an explicit `!r`/`!s`/`!a` says otherwise. The parser previously
dropped the prefix entirely. It now finds the trailing `=` that is not part of
`==`, `!=`, `<=` or `>=`, ends the expression there, and keeps the raw field text
as the prefix, which is what makes `f"{x = }"` render `x = 42` while `f"{x =}"`
renders `x =42`. `FStrPart` grew a `debug` field carrying that prefix.

`str.format` accepted only `{}` and `{0}`. It now also takes keyword fields
(`"{k}".format(k=9)` and `"{k}".format(**d)`) and any number of `.attr` and
`[key]` accessors after the root (`"{k[0]}"`, `"{0.name}"`), resolving each step
through the same `get_attr` and `index_get` the language itself uses. An unknown
keyword raises `KeyError` naming the field.

Separately, a grouping separator on a float format was ignored:
`format(1234.5678, ",.2f")` produced `1234.57`. `group_float` now groups the
integer part and leaves the fraction and exponent alone, so the same call gives
`1,234.57`.

Evidence: `crates/nyx_runtime/tests/cases/fstring_format.nyx` (16 output lines,
diffed against the CPython sidecar before installation).

### Data descriptors (built this session)

The descriptor protocol was only half present: a user descriptor received
`__get__` on both instance and class access, but assignments went straight to
the instance dict, so `D.__set__` never ran and a descriptor that stored into
the instance raised `AttributeError`.

Now a class attribute whose value is a user instance defining `__set__` is a
data descriptor and receives `a.d = 7` through `__set__(obj, value)` before the
instance dict is consulted; the same attribute defines `__delete__` to receive
`del a.d`. A descriptor with only `__get__` stays a non-data descriptor, so an
instance dict entry still shadows it, which is CPython's precedence rule.

`del obj.attr` was a second, inlined copy of the deletion logic that knew about
properties but not descriptors. It now routes through `del_attr`, so
`del`/`delattr` share one path.

Evidence: `crates/nyx_runtime/tests/cases/data_descriptors.nyx` (9 output lines,
diffed against the CPython sidecar before installation).

### Metaclasses, `__getattribute__` and dynamic `type()` (built this session)

`docs/spec/04-runtime-and-memory.md:79` and `05-compiler-pipeline.md:86` require
class creation to run the metaclass `__new__`/`__init__`, and none of it
existed: a class header could not even take `metaclass=M`.

`StmtKind::ClassDef` now carries the header's keyword arguments. The parser
distinguishes `name=value` from a base expression, so `class C(Base, tag="t")`
records `tag` rather than failing to parse. `metaclass=` selects the metaclass;
every other keyword is handed to `__init_subclass__`, which is what makes
`class Sub(Hook, tag="t1")` reach `Hook.__init_subclass__(tag="t1")`.

Class creation is now funnelled through one builder (`make_class_full`), shared
by the `class` statement, the three-argument `type(name, bases, ns)` and
`super().__new__` inside a metaclass. Creating a class with a custom metaclass
passes `(name, bases, namespace, **keywords)` to `Meta.__new__` and then
`Meta.__init__`, and `super().__new__` in `Meta.__new__` resolves to the built-in
`type.__new__` because `type` is a built-in rather than a class object. The
metaclass is recorded on the created class, so `type(WithMeta).__name__` is
`Meta` and `isinstance(WithMeta, Meta)` holds.

`__getattribute__` wraps the whole instance lookup, `__class__` included. The
hook receives the plain lookup through `object.__getattribute__(self, name)`,
which is a new raw path (guarded by an interpreter flag) so delegating from
inside the hook does not recurse. `type(SomeClass)` reports the metaclass, or
`type` for a plain class.

`__slots__` also gained CPython's conflict check: a slot name that is also a
class variable raises `ValueError: 'b' in __slots__ conflicts with class
variable`.

Evidence: `crates/nyx_runtime/tests/cases/metaclass_getattribute.nyx` (10 output
lines, diffed against the CPython sidecar before installation), and
`crates/nyx_runtime/tests/cases/type_dyn.nyx` for the three-argument `type()`.

Follow-up fixes in the same area, all CPython-exact:

- A zero-argument `super()` inside a **classmethod** had no active frame, so it
  raised `RuntimeError: super(): no current method to bind to`. Classmethod
  dispatch and the `super()` lookup now both push an active frame.
- `super().make()` from a classmethod re-bound to the defining base instead of
  the receiver, and then recursed forever through `BoundMethodOf`. It now binds
  to the receiver class, so `cls(...)` still builds the subclass.
- `__set_name__` ran in `HashMap` order, so the order differed between runs.
  Class bodies now record definition order (`Scope::order`, `Class::attr_order`)
  and the hooks run in that order.
- `super().__init_subclass__(**kw)` used to raise `AttributeError: 'super'
  object has no attribute '__init_subclass__'`. It now reaches
  `object.__init_subclass__`, which rejects keywords with CPython's
  `TypeError: <NewClass>.__init_subclass__() takes no keyword arguments`, and the
  traceback frame names `__init_subclass__` rather than the internal sentinel.

Evidence: `crates/nyx_runtime/tests/cases/class_protocol.nyx` (9 output lines,
diffed against CPython before installation).

### `__prepare__` and metaclass `__call__` (built this session)

`docs/spec/04-runtime-and-memory.md:79` requires the metaclass hooks, and two of
them were still missing:

- `Meta.__prepare__(mcls, name, bases, **kw)` now runs **before** the class body,
  so the mapping it returns seeds the namespace the body executes in. Because it
  is normally a classmethod, `mcls` binds through the decorator and the call
  passes only `name`, `bases` and the header keywords. Seeded values survive
  into the finished class.
- A metaclass `__call__` intercepts instantiation. `C(*args)` checks the class's
  metaclass for `__call__` first and, when present, hands it the class and the
  arguments; the ordinary allocate-and-`__init__` path is now
  `Interp::instantiate_class`, which `super().__call__` reaches through the
  `__type_call__` built-in.
- Calling an attribute that only a metaclass provides (`C.meta_method()`) now
  resolves through the metaclass when the class's own MRO has no answer.
- `__init_subclass__` is no longer skipped when no user base defines it:
  CPython always calls it, and `object.__init_subclass__` rejects any keyword
  with `TypeError: <NewClass>.__init_subclass__() takes no keyword arguments`.

Evidence: `crates/nyx_runtime/tests/cases/metaclass_call.nyx` (6 output lines,
diffed against CPython before installation).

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
`python tools/diff_corpus.py` reports 28/28 agreeing with the reference interpreter;
`cargo test` passes.

### Deviation recorded this session

11. **Resolved: the method resolution order is C3 linearisation.** It was a
    depth-first walk with duplicates removed, which agrees with CPython on every
    diamond-free hierarchy. A diamond broke it: with `D(B, C)` and both `B` and
    `C` deriving from `A`, the depth-first order was `D, B, A, C`, so
    `super()` inside `B` found `A` before `C` and `C` was skipped entirely.
    The merge now follows C3, so `__mro__` is `D, B, C, A, object` and `super()`
    visits every base once. An inconsistent hierarchy still stops early instead
    of raising CPython's `TypeError: Cannot create a consistent MRO`, because
    this runtime does not validate the hierarchy at class creation.

12. **Resolved: a built-in type is a type object.** `type(1)` is the class
    `int`, so `type(1).__name__` is `int`, a bare `print(int)` shows
    `<class 'int'>`, and `int.__name__` reads. `type(x)` for a built-in returns
    a `BuiltinType`, which has no `__dict__` or methods of its own, so anything
    beyond the name is still out of reach.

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

## Session 3 - generators and exception groups

### Generators

`yield` and `yield from` use the existing recursive evaluator, not a second
frame type: a `yield` unwinds to the statement that started it, which records
the statement list, index, environment, loop positions and open blocks in a
`GenFrame`. Resuming re-enters that statement with the value `next`/`send`
delivers; loops and compound statements are keyed by AST node id, and `try`,
`with` and `finally` bookkeeping survives the freeze, so the body continues in
place instead of restarting.

| Behaviour | Evidence |
| --- | --- |
| `yield`, `yield from`, generator expressions, and `list`/`sum`/`sorted` over generators | `generators.nyx` |
| `for` over an unbounded generator is lazy, and `break` stops it without draining it | `generators.nyx` |
| `next(g)`, `next(g, default)`, `send(v)`, `throw(e)` and `close()` follow CPython's suspend/resume rules | `generators.nyx` |
| `yield from` forwards `send`/`throw` and evaluates to the sub-generator's `return` value, which becomes `StopIteration.value` | `generators.nyx` |
| `try`/`finally`, `with` and loop bodies suspend and resume in place; an owed `finally` still runs on close, throw or completion | `generators.nyx` |
| a `yield` inside `finally` resumes the finally remainder without re-running the body | `generators.nyx` |
| PEP 479 turns an escaping `StopIteration` into `RuntimeError`, and `for`/`while` `else` does not run after `break` | `generators.nyx` |

Fixed while building the corpus case: loop positions were stored by vector slot,
so nested loops restarted or hung; a resumed `while` re-evaluated its condition
and a resumed `for` re-fetched its item, running the body twice; `for ... else`
ran after `break`; and `except*` clauses that yielded stopped after the first
clause.

### Exception groups and `except*`

`ExceptionGroup`/`BaseExceptionGroup` are runtime instances with `.message`,
`.exceptions` and `.args`; `split`, `subgroup`, `derive` and `add_note` answer as
bound methods even though they are not class attributes. `except*` normalises a
naked exception to `ExceptionGroup('', (exc,))`, matches each clause against what
the previous clauses left, and merges the results the way CPython's
`_PyExc_PrepReraiseStar` does.

| Behaviour | Evidence |
| --- | --- |
| construction, `repr`, `str`, `.message`, `.exceptions`, `.args`, and `isinstance`/`issubclass` | `exception_groups.nyx` |
| a fully handled group is swallowed; a partly handled one re-raises the remainder with its message and nesting | `exception_groups.nyx` |
| a naked exception that matches binds a one-member group; one that matches nothing re-raises the original unchanged | `exception_groups.nyx` |
| a bare `raise` puts its slot back into the original nesting; a new exception merges into `ExceptionGroup('', [...])` | `exception_groups.nyx` |
| tuple type expressions, and `split`/`subgroup`/`derive` on nested groups | `exception_groups.nyx` |
| a clause body may `yield`; on resume the later clauses still run and the merge still happens | `exception_groups.nyx` |

An `except*` clause that suspends saves its merge state in `run.star` so the
clauses after it and the closing merge are not skipped; the saved clause body is
resumed rather than re-matched. Nested `except*` statements each keep their own
entry, and the handling counters are part of the frozen frame.

### Matrix multiplication (`@`)

`@` dispatches through `__matmul__`/`__rmatmul__` like the other binary
operators and is left-associative at the same precedence as `*`. `@=` is now a
token, so augmented matrix multiplication parses. For built-in operands it
raises CPython's `TypeError` instead of the former `NotImplementedError`.

| Behaviour | Evidence |
| --- | --- |
| `__matmul__`, reflected `__rmatmul__`, left-associative chaining, and mixed precedence with `*` | `matmul.nyx` |
| `@=` on a class without `__imatmul__` falls back to `__matmul__` and rebinds, as in CPython | `matmul.nyx` |
| built-in operands report `unsupported operand type(s) for @: 'list' and 'list'` | `matmul.nyx` |

### Bytes (`b"..."`)

`b"..."` literals now evaluate to a `bytes` value instead of raising
`NotImplementedError`. Escape decoding is byte-exact: `\xNN` and octal escapes
produce one byte, and a non-raw literal copies ordinary characters as UTF-8.
The value supports the core protocols and the byte-string method set.

| Behaviour | Evidence |
| --- | --- |
| literals and escapes, `repr`/`str`, `len`, indexing (int), slicing (bytes), iteration (ints), `+`, `*`, `%`, equality, ordering, `in` (bytes or int) | `bytes.nyx` |
| `bytes()`, `bytes(n)`, `bytes(iterable)`, `bytes(bytes)`, `bytes(str, encoding)` and their errors | `bytes.nyx` |
| `decode`/`encode` for UTF-8, ASCII and Latin-1; `hex` | `bytes.nyx` |
| `upper`, `lower`, `strip`, `split`/`rsplit`, `join`, `replace`, `startswith`/`endswith`, `find`/`rfind`, `index`/`rindex`, `count`, `partition`, `splitlines`, `title`, `center`/`ljust`/`rjust`, `zfill`, `expandtabs`, and the `is*` predicates | `bytes.nyx` |
| `isinstance(b, bytes)`, hashing and sorting | `bytes.nyx` |

`str.encode()` was added alongside `bytes.decode()`. Bytes literals take a new
byte-level escape decoder, so `\xff` produces one byte rather than the UTF-8
encoding of U+00FF.

### Type aliases (PEP 695)

`type Name = expression` and `type Name[T] = expression` bind a `TypeAliasType`
that reports `__name__`, `__module__`, `__value__`, `__parameters__`,
`__type_params__` and `__class__`. The right-hand side is evaluated once, lazily,
in the scope the statement ran in, and the result is cached, so an alias may name
a class defined later in the module. Subscripting an alias with parameters builds
a `types.GenericAlias`-shaped value carrying `__origin__`, `__args__` and the
proxied `__value__`; subscripting a plain alias raises CPython's `TypeError`.

| Behaviour | Evidence |
| --- | --- |
| binding, `__name__`, `__value__` and lazy evaluation in the defining scope | `type_aliases.nyx` |
| `__type_params__`/`__parameters__` on a generic alias | `type_aliases.nyx` |
| `Alias[int]`, multiple arguments, `str()` and `__origin__`/`__args__` | `type_aliases.nyx` |
| subscripting a non-generic alias raises `Only generic type aliases are subscriptable` | `type_aliases.nyx` |

Built-in type names are `Builtin` functions in this tier, so `list[int]` is
routed through the subscript operator and prints `list[int]`; the arguments of
the resulting alias render bare (`Table[int]`, not
`Table[<built-in function int>]`), matching CPython.

### Type parameters on `def` and `class` (PEP 695)

A parameter list after a function or class name (`def f` with `[T]`, and the
same on `class Box`) is parsed and binds a
`TypeVar` for each parameter. The parameters are evaluated once, where the `def`
or `class` statement runs, and reported through `__type_params__` and
`__parameters__`; each object exposes `__name__`, `__bound__`, `__default__`,
`__constraints__` and `__module__`. A generic function or class body can read the
parameter, but the name does not leak into the enclosing scope, so `T` is a
`NameError` at module level after the `def` — the same shape CPython has.

| Behaviour | Evidence |
| --- | --- |
| `def f[T]` binds a parameter, reports it, and returns it from the body | `type_params.nyx` |
| multiple parameters keep declaration order | `type_params.nyx` |
| a class body sees its own parameter, and `Box.element is Box.__type_params__[0]` | `type_params.nyx` |
| `T: int` and `T = int` report `__bound__` / `__default__` | `type_params.nyx` |
| `__module__` is `typing`, as CPython's `typing.TypeVar` reports | `type_params.nyx` |
| the parameter name is not visible at module level | `type_params.nyx` |

Parsing these headers uncovered two pre-existing front-end gaps, both fixed
here: parameter annotations (`def f(x: int)`) were rejected outright, and the
return annotation was looked for as `-` followed by `>` when the lexer already
produces a single `->` token, so `def f(x) -> int` never parsed.

### Union types (PEP 604)

`X | Y` on type operands builds a `types.UnionType` instead of a bitwise or.
The operator sits after the `__or__`/`__ror__` probe and before the integer
fallback, so a class that defines `__or__` keeps its own behaviour while types
never reach the arithmetic path. Members are flattened, kept in insertion order
and de-duplicated, so `(int | str) | None`, `int | (str | None)` and
`int | str | None` are the same value, and `int | int` collapses back to `int`.

| Behaviour | Evidence |
| --- | --- |
| `int \| None` builds a union; `repr`/`str` print `int \| None` | `unions.nyx` |
| flattening, insertion order, and `int \| int` collapsing to `int` | `unions.nyx` |
| `__args__` in insertion order and `__origin__` as `<class 'typing.Union'>` | `unions.nyx` |
| `isinstance` tests each member, and `bool` satisfies `int` | `unions.nyx` |
| `issubclass` accepts a union for built-in names and user classes | `unions.nyx` |
| `list[int] \| None` works because a subscripted alias is a type operand | `unions.nyx` |
| `1 \| None` raises CPython's `unsupported operand type(s) for \|` | `unions.nyx` |

`None` is stored as the type `NoneType` inside a union, matching CPython's
`(int, NoneType)` `__args__`, while all rendering spells it `None`. Union
members are `BuiltinType` values, and a `BuiltinType` now prints as
`<class 'int'>`; the bare spelling CPython uses inside a union or a subscript is
produced by `union_part` and `alias_part`. `issubclass` also learned the
primitive hierarchy (`bool` < `int`, every type < `object`, identity), which had
been missing for non-exception names since before this session and had made
`issubclass(bool, int)` false.

### Numeric methods and `dict` views

`int` and `float` gained the methods and read-only attributes CPython exposes on
them, and the three `dict` views became live objects instead of copied lists.

| Behaviour | Evidence |
| --- | --- |
| `bit_length`, `to_bytes` (both byte orders, `signed=`), `int.from_bytes` | `numeric_methods.nyx` |
| `is_integer`, `as_integer_ratio` — exact, because every finite double is dyadic | `numeric_methods.nyx` |
| `numerator`, `denominator`, `real`, `imag`, `conjugate` as attributes and methods | `numeric_methods.nyx` |
| `dict_keys`, `dict_values`, `dict_items` print as views and are live | `dict_views.nyx` |
| key and item views take part in set operations and compare to sets | `dict_views.nyx` |
| views support `len`, `in`, iteration, comprehensions and `dict()` | `dict_views.nyx` |

Two related fixes came with this work. `numerator` and friends are attributes,
not methods, so `get_attr` now resolves them through the method dispatcher
instead of wrapping them as bound methods — previously `print((7).numerator)`
read `<bound method numerator>`. And `type()` on a built-in value now returns a
type object rather than a bare name, so `print(type(1))` reads
`<class 'int'>` and `type({}.keys()).__name__` is `dict_keys`.

### Implicit line joining

A newline inside brackets continues the expression, and the leading whitespace
on the continuation line never opens or closes an indented block. The lexer
already tracked bracket depth to emit `Nl` instead of `Newline`, but its
line-start handler ignored that depth and compared the indentation anyway, so
a tuple written one element per line reported `NYX1201` "unexpected an indented
block" and then "unexpected end of block" on the closing bracket. Honouring the
depth in the line-start handler fixes the whole family at once: tuple, list,
dict and set literals, multi-line call arguments, split parameter lists,
subscripts and parenthesised arithmetic, at module level and inside a block.

| Behaviour | Evidence |
| --- | --- |
| multi-line tuple, list and dict literals | `line_joining.nyx` |
| a single-element tuple keeps its trailing comma | `line_joining.nyx` |
| call arguments, parameter lists and slice subscripts split over lines | `line_joining.nyx` |
| indentation inside brackets does not create a block; blocks still work | `line_joining.nyx` |

### Class methods and `%` formatting

A sweep of the remaining built-in surface found six gaps, all now closed.

| Behaviour | Evidence |
| --- | --- |
| `%r` and `%a` format the `repr`, so `"%r" % "b"` is `'b'` | `percent_and_bytes.nyx` |
| `%e` pads the exponent to two digits (`1.235e+04`) | `percent_and_bytes.nyx` |
| `bytes.fromhex`, including CPython's whitespace and position rules | `percent_and_bytes.nyx` |
| `bytes.hex`, `bytes([...])`, `bytes(n)` and byte iteration | `percent_and_bytes.nyx` |
| `str.join(sep, seq)` and the other unbound `str` methods | `classmethods.nyx` |
| `dict.fromkeys(seq, value)` keeps first-seen order | `classmethods.nyx` |
| `min`/`max` accept `default=` and `key=` | `classmethods.nyx` |
| a type object reports `type object 'str' has no attribute ...` | `classmethods.nyx` |

`%r` and `%a` had been collapsed onto the `%s` branch, so they formatted the
display form and dropped the quotes around a string; they now call `repr`.
`bytes.fromhex` is stricter than a naive hex decode: CPython skips whitespace
only *between* byte pairs, so `"66 61"` is valid while `"6 61"` reports
`non-hexadecimal number found in fromhex() arg at position 1`, and a leftover
nibble reports `fromhex() arg must contain an even number of hexadecimal
digits`. `min([])` also reported `arg is an empty sequence` where CPython says
`iterable argument is empty`.

### Qualified names, arity counts and iterator identity

A probe of twenty-odd error paths found five clusters of divergence, all closed.

| Behaviour | Evidence |
| --- | --- |
| Nested `def`/`class`/`lambda` report `f.<locals>.g`, `C.m.<locals>.<lambda>` | `errors.nyx` |
| `__qualname__` is readable on functions and classes | `errors.nyx` |
| Arity errors count every missing parameter and pluralise | `errors.nyx` |
| A keyword repeat of a filled parameter says "multiple values" | `errors.nyx` |
| `tuple`, `string`, `bytes` and `range` index errors name the container | `errors.nyx` |
| `object()` exists; a bare instance has no `__dict__` | `errors.nyx` |
| `iter(...)` reports `list_iterator`, `tuple_iterator`, ... | `errors.nyx` |

Arity reporting was the largest of these. It used to stop at the first unfilled
parameter and say `g() missing required argument: 'b'`; CPython names every one
and agrees on the plural (`missing 2 required positional arguments: 'a' and
'b'`), so binding now collects the missing names and reports once. The same
pass added the `got multiple values for argument` error, which had been silently
ignored when a keyword repeated a parameter the positional arguments filled.

`__qualname__` is a new field on `Function` and `Class`. The interpreter keeps a
stack of the scopes whose bodies are running, and a `def` or `class` joins its
parent with `.<locals>.` inside a function and a plain dot inside a class body,
which is exactly CPython's rule: `class C` holding `def m` holding a lambda gives
`C.m.<locals>.<lambda>`.

The `iter()` object had been one global class named `__nyx_iterator__`, so an
`AttributeError` said `'__nyx_iterator__' object has no attribute ...`. It is now
named after the sequence it walks, and a marker attribute keeps the interpreter
recognising its own iterators after the rename. `object()` was already a known
type name but was never registered as a builtin, so `object()` raised
`NameError`; it now builds a real instance that refuses new attributes, matching
CPython's "and no `__dict__` for setting new attributes".

One divergence is recorded rather than closed: `repr` of a user instance shows
the address of its own allocation. CPython shows a random address too, so no
test can compare the text byte-for-byte in either interpreter; what now matches
is the shape, `<list_iterator object at 0x...>`.

### Built-in type objects

`type(1)` used to be the string `'int'`, which made `type(1).__name__` fail and
`print(int)` show `<built-in function int>`. A built-in type name is now a class
object: `print(int)` and `repr(int)` are `<class 'int'>`, `int.__name__` is
`int`, and `type({}.keys()).__name__` is `dict_keys`. Deviation 12 is closed.

### Test evidence

`generators.nyx`, `exception_groups.nyx`, `matmul.nyx`, `bytes.nyx`,
`type_aliases.nyx`, `unions.nyx`, `type_params.nyx`, `numeric_methods.nyx`,
`dict_views.nyx`, `line_joining.nyx`, `percent_and_bytes.nyx`,
`classmethods.nyx`, `errors.nyx`, `hash_eq.nyx`,
`fstrings.nyx`, `inplace.nyx` and `encodings.nyx` are recorded from CPython.
The corpus was 47 cases at that point and `python tools/diff_corpus.py` reports 47/47
agreeing with the CPython sidecar (3.14.7); `cargo test` passes.

### Deviations recorded this session

15. **Resolved: in-place operator dunders are dispatched.** `x += y` tries
    `__iadd__` and falls back to `__add__`/`__radd__`, and the same holds for
    every augmented operator. A mutable built-in is updated in place, so
    `l += [2]`, `l *= 2`, `d |= d2` and `s |= s2` are visible through aliases.
    `NotImplemented` from an in-place method selects the binary fallback, and a
    failed augmented operation reports `unsupported operand type(s) for +=: 'N'
    and 'int'` rather than naming the bare operator. The parity case is
    `inplace.nyx`.

16. **Resolved: a non-ASCII character in a `bytes` literal is a `SyntaxError`.**
    `b"é"` used to be accepted and encoded as UTF-8; CPython refuses it at parse
    time because a bytes literal is a sequence of byte values. The lexer now
    reports `bytes can only contain ASCII literal characters` at the offending
    character, with the same wording CPython uses.

17. **The byte/character encoding surface is narrow but no longer silent.**
    `encode`/`decode` know UTF-8, ASCII and Latin-1 only. The `errors=` argument
    now selects a handler (`strict`, `ignore`, `replace`, `backslashreplace`,
    `namereplace`, `xmlcharrefreplace` for encoding; `strict`, `ignore`,
    `replace`, `backslashreplace` for decoding), and a failure names the byte or
    character and its position the way CPython does. Three limits remain, all
    recorded rather than guessed at: `bytearray`, `memoryview` and `bytes %`
    width/precision for `%s`/`%c`/`%b` are absent; `surrogateescape` raises
    instead of round-tripping, because a lone surrogate is not a Rust `char`;
    and `namereplace` knows the Latin-1 names only, spelling anything else as
    `U+XXXX`. `bytes.fromhex` and `bytes.hex` are implemented.

18. **Resolved: PEP 604 `X | Y` unions are built.** `int | None` produces a
    union that `isinstance`, `issubclass`, `__args__` and `__origin__` all
    understand; the parity case is `unions.nyx`. A member renders as the class
    it is, so `(int | str).__args__[0]` prints `<class 'int'>`.

19. **Resolved: `__hash__` and `__eq__` drive dict and set lookup.** Key
    comparison is abstracted behind the `KeyEq` trait, so a `dict` or `set` the
    program can reach compares through `Interp::keys_equal` (which dispatches a
    user `__eq__`) while the internal maps keep the cheap structural path. A
    key is hashed first, so an unhashable key never reaches `__eq__` and two
    keys whose hashes differ are never compared, which is CPython's collision
    rule. The parity case is `hash_eq.nyx`.

20. **`repr` of a user instance shows an allocation address.** CPython prints
    `<__main__.C object at 0x...>` with a per-run address; this build prints the
    same shape with the address of the instance's own allocation. Both are
    unreproducible across runs, so neither can be compared byte-for-byte; the
    shape is what matches. A class that defines `__repr__` is unaffected.

21. **`str.casefold` is `str.lower` plus nothing.** The full Unicode
    case-folding table is a generated asset this build does not carry, so
    `casefold` lowercases character by character. It agrees with CPython on
    every character whose fold is a simple lowercase, which is nearly all of
    them, and differs only on characters whose fold changes length or is not a
    lowercase mapping, the German sharp s being the visible one: CPython folds
    `ß` to `ss` while this build leaves it alone. `isdecimal`, `isdigit` and
    `isnumeric` do not have this limit — their tables are generated, because
    they are only range membership.


### Still not implemented

`train` (no longer bound, so it raises `NameError`), arbitrary precision
integers, a cycle collector, `bytearray`/`memoryview`, and every Cranelift/LLVM
path. The extension modules beyond `math`, `sys`, `time` and `random` raise
`ImportError`. A built-in type name used as a bare value prints
`<class 'int'>`, and `type(x)` for a built-in value is that class object.

## Hashing and key equality

A `dict` key and a `set` member are identified by a hash and then confirmed by
`==`, so a class that defines `__hash__` and `__eq__` must be usable as both.
`Value::eq_value` cannot do that: it carries no interpreter, so it compares two
instances by `Rc::ptr_eq`. The fix splits the two responsibilities and keeps the
linear `Vec<(Value, Value)>` shape of `Dict`.

- **Hashing** is `Interp::hash_value`, which calls a user `__hash__`, honours
  `__hash__ = None`, and treats a class that defines `__eq__` without
  `__hash__` as unhashable, because CPython sets `__hash__ = None` in that case.
  A class with neither hashes by identity. `builtins::hash` shares this path, so
  `hash(x)`, `d[x]` and `x in s` can never disagree.
- **Equality** is `Interp::keys_equal`: identity first (CPython short-circuits
  it), then `compare(CmpOp::Eq, ..)`, which dispatches `__eq__`. A key whose
  hash differs is never compared, so `__eq__` runs only between candidates,
  which is CPython's collision rule.
- **The funnel** is `Interp::dict_position`, which hashes the probe key first so
  an unhashable key raises `TypeError` before any `__eq__` runs, and returns the
  position of the equal entry. `dict` subscript get and set, `get`, `pop`,
  `setdefault`, `update`, `dict(...)`, dict literals and comprehensions,
  `set_insert` and the set algebra all go through it or its set twin.
- **The trait** is `KeyEq` in `value.rs`, whose `StructuralKeys` implementation
  compares with `eq_value`. `Dict` gained `get_with`/`contains_with`/
  `insert_with`/`insert_checked_with`/`remove_with`, and the old methods delegate
  to `StructuralKeys`. Internal dicts — globals, class attributes, modules — are
  keyed by strings the interpreter created, so they keep the cheap path and no
  interpreter is needed to reach them.

Two details follow CPython exactly. Re-assigning an equal key keeps the original
key object and its insertion position, so `dd[K(1)] = "b"` leaves the first `K`
in place. And `bool` is an `int` subclass, so `1 == True == 1.0` and
`{1, True, 1.0}` has one member; this was previously wrong and the parity case
covers it.

`HashUse` names the three positions CPython words differently: `d[k]` reports
`cannot use 'list' as a dict key (unhashable type: 'list')`, a set says
`as a set element`, and a bare `hash(x)` says only `unhashable type: 'list'`. A
`__hash__` returning a non-integer nests its reason in the container's
parentheses. String hashing stays a stable FNV-1a rather than CPython's per-run
randomised hash, which is deviation 20's sibling in spirit: the program cannot
observe it except by printing `hash()` of a string.

`set.isdisjoint` was missing and was added with this work, since set algebra
without it could not be verified.

## Augmented assignment

`x += y` is not `x = x + y`. CPython tries `__iadd__` first, and only when the
class does not define it — or its method returns `NotImplemented` — does it fall
back to `__add__` and then `__radd__`. `aug_binop` implements that order for all
thirteen operators, and `AugAssign` now dispatches through it instead of calling
`binop` and rebinding.

The distinction is observable, so it is not cosmetic. A class whose `__iadd__`
mutates and returns `self` keeps its identity, while one that defines only
`__add__` gets a new object, and `op_dunder_names`/`inplace_dunder_names` name
the two pairs. Mutable built-ins are updated in place: `l += iterable` is
`list.extend` (so `l += (2, 3)` works), `l *= n` repeats, `d |= other` merges and
`s |= other` unions, each returning the same object so an alias observes it. An
immutable left operand (`int`, `str`, `tuple`) rebinds, which is why `t += (2,)`
leaves an alias of the old tuple alone.

Two supporting fixes came out of this. `Value::NotImplemented` and the
`NotImplemented`/`Ellipsis` names are now bound, because the fallback protocol is
unobservable without the singleton. And `Value::type_name` returns `Cow<str>`
with a user instance's own class name, so a failing augmented operation reads
`unsupported operand type(s) for +=: 'N' and 'int'` rather than `'object'` — the
same correction applies to every other message that names an instance's type.

## Encodings and their error handlers

`encode` and `decode` took an `errors` argument and ignored it, so
`"é".encode("ascii", "replace")` raised exactly as the strict case did. The
argument now selects a handler. Encoding accepts `strict`, `ignore`, `replace`,
`backslashreplace`, `namereplace` and `xmlcharrefreplace`; decoding accepts
`strict`, `ignore`, `replace` and `backslashreplace`. Each handler applies per
offending character or byte, so `"aé".encode("ascii", "replace")` is `b"a?"`
rather than a whole-string substitution.

The failure messages are the part worth matching exactly, because a program that
catches `UnicodeDecodeError` often prints it. CPython names the codec, the
offending byte or character, its position, and a reason:
`'utf-8' codec can't decode byte 0xe9 in position 1: invalid continuation byte`.
`utf8_error_reason` reproduces its three reasons, distinguishing a lead byte
with a present-but-wrong continuation (invalid continuation byte) from one whose
continuations run off the end (unexpected end of data). `UnicodeEncodeError`,
`UnicodeDecodeError` and `UnicodeTranslateError` were added to the built-in
exception list, without which `str(e)` rendered an object repr instead of the
message.

`%` formatting also accepts a mapping: `"%(name)s" % {"name": "v"}` reads each
conversion by key instead of advancing a positional cursor, and `b"%(k)s"` does
the same against a `bytes` dict. A mapping format consumes no positional
argument, so a second argument is unreachable and reports
`not all arguments converted during string formatting`, while a positional
format that reaches a `%(key)` conversion reports `format requires a mapping`.
Both are exactly what CPython says.

Three limits are recorded in deviation 17 rather than papered over.
`surrogateescape` raises, because a lone surrogate cannot be a Rust `char` and
dropping the byte would corrupt data silently. `namereplace` knows only the
Latin-1 names, so `\N{...}` is exact for that block and a `U+XXXX` spelling
elsewhere. And `.nyx` still has no `bytearray` or `memoryview`.

## String conversion and `__format__`

`f"{x}"` is not `str(x)` followed by padding; it is `format(x, spec)`, which is
`type(x).__format__`. For a user class the default `object.__format__` renders
`str(x)` when the spec is empty and raises `TypeError: unsupported format string
passed to Q.__format__` when it is not. `Interp::format_spec` now makes that
distinction: a user `__format__` is looked up and called, otherwise an empty spec
goes through `print_str` (so `__str__`, then `__repr__`) and a non-empty spec
raises the same message CPython does.

The three conversions each dispatch the user's method rather than a raw
rendering. `!r` calls `repr_value`, `!s` calls `print_str`, and `!a` calls the
new `ascii_value`, which is `repr` with every non-ASCII character escaped as a
hex escape (\xNN, \uNNNN, or the eight-digit form). `ascii()` is that same
helper, so `f"{x!a}"` and `ascii(x)` cannot drift apart. Before this, `!s` used
`to_display`, which is not `str()` for an instance that defines `__str__`.

The parity case is `fstrings.nyx`. One line was rewritten to keep the fixture
portable: CPython's console encoding mangles a literal non-ASCII character in
`repr`, so the case asserts `repr("e")` against `ascii` of the escape instead.

## Complex numbers

`complex` is a real type now, not a parse error. `docs/spec/03-type-system.md`
defines it as two binary64 values and `docs/spec/01-lexical-and-grammar.md`
promises imaginary literals, but the parser answered every `j` suffix with
`NYX1211` "complex literals are not implemented yet" and returned `0.0`. The
type is complete enough to use: literals, arithmetic, comparison, formatting,
`abs`, the three accessors and the constructor all match CPython.

| Behaviour | Evidence |
| --- | --- |
| `3j`, `1.5j`, `-1j` literal forms and their `repr` | `complex_numbers.nyx` |
| `+ - * /` with an `int`, `float` or `complex` on either side | `complex_numbers.nyx` |
| `**` with an integral exponent exact and a fractional one via `exp`/`log` | `complex_numbers.nyx` |
| `abs`, `.__abs__()`, `.real`, `.imag`, `.conjugate()` | `complex_numbers.nyx` |
| `complex(re, im)` and the one-string form `complex("1+2j")` | `complex_numbers.nyx` |
| `==`, `bool`, `hash`, `type`, `isinstance`, `str`, f-strings | `complex_numbers.nyx` |
| `int()`, `<`, `divmod()`, `bytes()` and `%d` reject it with CPython's messages | `complex_numbers.nyx` |

Three details needed care because they are visible in the repr.

A whole component prints without its `.0`, so `repr(3j)` is `3j` and not `3.0j`,
while `1.5j` keeps its fraction. The rule is applied per component, and the
trailing `.0` is stripped from the float repr rather than the number being
re-formatted, so a scientific exponent such as `1e+20j` is untouched.

A zero real part is printed bare, but a *negative* zero is not. CPython writes
`0j` for `complex(0.0, 0.0)` and `-0j` for `complex(0.0, -0.0)`, and it keeps
the parentheses for `complex(-0.0, 1.0)`, which prints `(-0+1j)`. The sign of
zero is therefore carried by `is_sign_negative()` rather than an `== 0.0` test,
and `-0.0` is never normalised away.

Division uses Smith's algorithm instead of the cross-multiplied form, so a
large denominator does not overflow into `inf`. A negative exponent is the
reciprocal through that same routine, which is why `(2+0j) ** -1` is `0.5+0j`
and `(0-1j) ** -1` is `(-0+1j)`: a component-wise division preserves the sign of
a zero numerator where a separately written `-ai / d` would not.

`complex(1+2j, 1)` keeps the real part and adds the second argument to the
imaginary one, giving `(1+3j)`. CPython still does this but warns that the
argument should be real; the warning is not modelled, because the interpreter
has no `warnings` machinery, and the result is the documented one.

Two container gaps turned up in the same sweep. `dict.fromkeys` was reachable
only from the class, but CPython is a classmethod and `{}.fromkeys(["x"])` works,
so an instance now resolves it the same way. And `dict.update` silently ignored
its keyword arguments — `d.update(c=3)` was a no-op — because the method took
them as `_kw`. Both forms now apply, with the keyword pairs last so they win over
an equal key from the positional mapping.

A sweep of the `str` predicates found four more methods CPython has and this
build did not: `isdecimal`, `isnumeric`, `isidentifier` and `casefold`. The
first three are Unicode questions, and the ASCII-only answer was wrong for
Arabic-Indic digits and for the fraction and roman-numeral characters, so the
tables behind `isdecimal`, `isdigit` and `isnumeric` are now generated from
Python's own `unicodedata` as sorted inclusive code-point ranges and searched by
binary search. `casefold` is `lower` plus the full Unicode folding table, which
this build does not carry; it therefore differs on the German sharp s and on
nothing else (§ deviation 21).

The bitwise operators also needed an error-message fix that is older than this
feature. `1.5 & 1` reported `'float' object cannot be interpreted as an integer`,
which is what an integer *conversion* failure says, but CPython calls it an
unsupported operation and names the operands: `unsupported operand type(s) for
&: 'float' and 'int'`. The bitwise branch now checks the operand kinds before
converting, so a `float`, `str`, `list` or `complex` operand reports the
operator message while `True & 1` still works.

## `unittest`

`docs/spec/02-python-compatibility.md` lists `unittest` among the modules that
should ship, as a subset: enough to run a file of `TestCase` classes and report
what happened. That is what is here, plus the discovery, skip and
expected-failure machinery a real suite uses.

Getting it to agree with CPython needed four runtime fixes, and each was a
genuine defect rather than a missing name:

* **`except` matched the spelling, not the value.** A clause was compared
  against the raised exception by looking at the identifier written in the
  source, so `except E:` where `E = ValueError` never matched and
  `except (KeyError, ValueError):` fell through to `except BaseException`.
  `assertRaises(ValueError, int, "x")` therefore reported `ValueError not
  raised by the call; ValueError was raised instead`. The clause is now
  evaluated and matched by `issubclass`, which is the language rule.
* **A bound method did not delegate attribute lookup to its function.** A
  decorator stores its marker on the function (`skip` sets
  `__unittest_skip__`), and the runner reads it through
  `getattr(instance, method_name)`, which is a bound method. Because
  `BoundMethod` answered only its own variants, `@skip` and `@expectedFailure`
  were invisible: a skipped test ran and a known failure was reported as a real
  one. `__self__`, `__func__` and delegation to the wrapped function now all
  work.
* **`traceback.format_exception(type, value, tb)` rendered the type.** The
  three-argument form takes the exception type and value separately, and the
  value is what has to be formatted; the module rendered the type object, so
  every report said `type: <class 'ValueError'>` instead of `ValueError: boom`.
* **Every traceback frame named the current file.** A frame recorded only its
  line and function, and the renderer printed the interpreter's *current* path,
  so a failure inside an imported module was attributed to the script that
  imported it. A frame now carries its own file and source line, and a module
  body runs with its own source as the current file.

The report shape is CPython's: one progress character per test as it finishes
(`ExF..s`), an `ERROR` block before the `FAIL` blocks (CPython lists errors
first), a `Ran N tests in X.XXXs` line, and `FAILED (failures=1, errors=1,
skipped=1, expected failures=1)`. Report output goes to the result's stream
rather than to stdout, so a caller can capture it.

| Behaviour | Evidence |
| --- | --- |
| Discovery in name order, and the run records every outcome | `unittest_module.nyx` |
| `@skip` on a method, and `setUp`/`tearDown` bracketing a test | `unittest_module.nyx` |
| `@expectedFailure` counting as an expected failure, not a failure | `unittest_module.nyx` |
| `assertRaises` in both the call and the context-manager form | `unittest_module.nyx` |
| `TextTestRunner.run` reporting success | `unittest_module.nyx` |
| `except` matching a name bound to a class | probed against CPython |
| `except` matching a tuple of classes | probed against CPython |
| A bound method delegating to its function | probed against CPython |
| `traceback.format_exception(type, value, tb)` | probed against CPython |

## Class scopes are not closures

A `def` written inside a class body does not close over the class's names.
`class A: x = 1; def f(self): return x` reads the *module's* `x`, and raises
`NameError` when there is none. The interpreter was building a method's closure
as a child of the class environment, so every class attribute was visible to
every method as a free variable, and `class A: static = 5` made `static` readable
inside `A`'s methods after the class was gone.

This is not a cosmetic difference. A `staticmethod` stored in a class was
reachable as a plain name inside another method of the same class, so
`class C: find_module = A.f` produced a `TypeError` from the raw
`staticmethod` object instead of behaving like the function `A.f` reports.
`typing.Protocol`, whose `__init_subclass__` calls `super()`, hit the same path.

The fix marks a class-body scope with `Scope::is_class_scope` and gives `Env` a
`closure_parent` that skips it. A `def` captures `env.closure_parent()`, so a
method's free variables start at the scope *enclosing* the class. Comprehensions
and nested classes still see the class body while it runs, which is what CPython
does, because only the `def` capture path consults the flag.

| Behaviour | Evidence |
| --- | --- |
| A method not seeing a class attribute as a free name | `class_scope.nyx` |
| A method still seeing the enclosing module's name | `class_scope.nyx` |
| A comprehension in a class body seeing class names | `class_scope.nyx` |
| A nested class reaching the outer class by name | `class_scope.nyx` |
| A `staticmethod` assigned in a class body behaving as a function | `class_scope.nyx` |

## `importlib`, `importlib.util` and `importlib.machinery`

`docs/spec/02-python-compatibility.md` lists `importlib` as Should-ship, and
`import importlib` raised `ImportError`. It is now three modules, because the
surface a program touches is split across them.

Two behaviours are deliberate and worth stating plainly, because both look like
omissions and are not:

* **There is no bytecode.** `MAGIC_NUMBER` is four bytes because CPython's is,
  but nothing writes or reads a `.pyc`, so `ModuleSpec.cached` is `None` rather
  than a fabricated path. `cache_from_source` still computes the CPython
  `__pycache__` layout so a caller reasoning about cache locations sees what it
  expects.
* **A built-in module has no file.** `find_spec("json").origin` is `"built-in"`
  and `BuiltinLoader.get_filename` raises `ImportError`, rather than naming a
  path that does not exist.

`import a.b` binds `a`; `importlib.import_module("a.b")` returns `a.b`. Both go
through the same runtime importer, and both ask `__module_exists__`, so a name
cannot be importable through one and invisible through the other.

Making it work needed three runtime fixes that are worth recording, because each
was a real defect rather than a missing name:

* **`from package import member` imported nothing** when `member` was a
  submodule rather than a key `package` already held, so
  `from importlib import util` failed while `import importlib.util` worked. The
  `ImportFrom` path now loads the submodule and binds it on the parent.
* **A dotted import did not bind the child on the parent.** `import a.b` built
  `b` and then created a fresh namespace for `a`, so `a.b` and the module
  `import_module` returned were two different dictionaries. `import_fresh` now
  attaches the child to the real parent.
* **A module that imports a submodule which imports it back built itself
  forever.** `collections` imports `collections.abc`, which is a module in its
  own right, and the dotted attach asked for `collections` again — a hang, not an
  error. `Interp::importing` records the names whose body is running and answers
  a re-entrant request with the empty namespace, which is what makes a legal
  Python cycle terminate.

`os.path` also gained `sep`, `altsep`, `pathsep`, `curdir`, `pardir`, `extsep`
and `devnull`, and now reports its flavour module (`ntpath`/`posixpath`) as
`__name__`. A program that imports only `os.path` reads `path.sep`.

| Behaviour | Evidence |
| --- | --- |
| `import_module` returning the module, and the same one twice | `importlib_module.nyx` |
| `import_module` with a relative name and a package | `importlib_module.nyx` |
| `find_spec` for a known and an unknown name | `importlib_module.nyx` |
| `ModuleSpec.has_location`, `.parent` and `.cached` | `importlib_module.nyx` |
| `MAGIC_NUMBER` and the three suffix lists | `importlib_module.nyx` |
| `invalidate_caches` and `reload` | `importlib_module.nyx` |
| `BuiltinImporter.find_spec` on a built-in and an unknown name | `importlib_module.nyx` |
| `resolve_name`, `cache_from_source`, `source_from_cache` | `importlib_module.nyx` |
| `spec_from_loader` and `spec_from_file_location` | `importlib_module.nyx` |
| A source file loader refusing at `exec_module` | `importlib_module.nyx` |
| `os.path` publishing `sep` and its siblings | `os_path_json.nyx` |
| `os.path.__name__` naming the flavour | `os_path_json.nyx` |

## `ast`

`docs/spec/02-python-compatibility.md` lists `ast` among the modules that
should ship, and NYXO has its own frontend, so `ast.parse` can describe the
tree NYXO actually builds instead of a second parser written to imitate one.
The bridge is `crates/nyx_runtime/src/astbridge.rs`: it renders
`nyx_frontend::ast` into plain dicts tagged with `"_type"`, and the `ast`
module — ordinary NYXO source — turns those dicts into node instances. A
Rust-built node type would be unusable from NYXO code, which cannot name a
Rust enum, and would have meant duplicating every node as a class anyway.

`ast`'s `col_offset` is a **0-based UTF-8 byte offset**, which is CPython's
rule and not the interpreter's 1-based character column, so the bridge
converts rather than passing its own spans through.

Agreeing with CPython needed nine fixes, and every one of them was a real
defect in NYXO or in the bridge:

* **`SyntaxError` did not exist.** `except SyntaxError:` raised `NameError`,
  and a parse failure could not be caught as what it is. `SyntaxError`,
  `IndentationError` and `TabError` are now built-in exception types, with
  `IndentationError`/`TabError` inheriting from `SyntaxError`.
* **Class patterns rejected keywords after positionals.** `case Point(x, y=0):`
  failed with `expected )`. Keyword patterns are now accepted in any position,
  and only a positional *after* a keyword is an error.
* **`from . import x` failed to parse** — the empty module name left the
  parser expecting a name after `import`. A relative import with no module now
  parses, and the `ImportFrom` node omits `module` rather than setting it to
  the empty string, which is CPython's own shape.
* **`async for` was parsed as a plain `for`**, so `ast` could not report
  `AsyncFor` and the tree lost the distinction. `StmtKind::For` carries
  `is_async` now.
* **Nested f-string format specs were flat text.** `f"{x:>{w}}"` rendered
  `{w}` literally. `FStrPart.spec` is a list of parts, the spec body is parsed
  recursively, and `Interp::eval_fstring` renders it — so the runtime works
  too, not just the tree dump.
* **Assignment targets carried no `ctx`**, so every `Name` in a tree reported
  `Load`. The bridge tags `Name`, `Attribute`, `Subscript`, `Tuple`, `List` and
  `Starred` targets as `Store` or `Del`, including in comprehensions,
  `with ... as`, `AnnAssign` and `TypeAlias`.
* **`arguments.vararg`/`kwarg` were strings.** CPython stores `arg` nodes;
  the bridge emits them.
* **`FormattedValue.conversion` was `-1` for `!r`.** CPython stores the
  character ordinal, so it is `114`.
* **`ast.dump` and `get_docstring` disagreed with CPython.** A `Constant`
  always prints its `value`, even when it is `None`; every other `None` field
  is omitted, and `show_empty` only affects lists. `_clean_docstring` was
  rewritten to mirror `inspect.cleandoc` exactly.

| Behaviour | Evidence |
| --- | --- |
| 70 constructs dumping byte-identically, positions included | `ast_module.nyx` |
| `dump` omitting `None` fields and `show_empty` lists | `ast_module.nyx` |
| `NodeVisitor` and `walk` in document order | `ast_module.nyx` |
| `literal_eval` on literals and on a `mode="eval"` tree | `ast_module.nyx` |
| `get_docstring` cleaning a block and a function docstring | `ast_module.nyx` |
| A multi-dimensional slice `x[1:2:3, :]` | `ast_module.nyx` |

## Dataclasses and class-body `__annotations__`

`docs/spec/02-python-compatibility.md` lists `dataclasses` among the modules
that must ship, and it was missing entirely: `import dataclasses` failed. The
decorator, `field`, `fields`, `asdict`, `astuple`, `replace`, `is_dataclass`,
`MISSING` and `FrozenInstanceError` now all work.

The prerequisite was class-body annotations. `X: int` in a class body recorded
nothing, so there was no field list to read. `AnnAssign` now evaluates its
annotation, and a class body collects the pairs into an `__annotations__` dict
in declaration order; a module- or function-level annotation writes into that
scope's `__annotations__` instead. The class statement owns the collection
(`Interp::class_body_depth` and `class_annotations`) because it owns the class
namespace, and a nested class body swaps the enclosing list out and back so it
does not inherit the outer one's annotations.

| Behaviour | Evidence |
| --- | --- |
| `@dataclass` and `@dataclass(...)` on a class | `dataclasses.nyx` |
| Defaults from a class-body value, a `default_factory`, or neither | `dataclasses.nyx` |
| Generated `__repr__`, `__eq__` and their `repr=`/`compare=` opt-outs | `dataclasses.nyx` |
| `field(default_factory=...)` producing a fresh object per call | `dataclasses.nyx` |
| `field(kw_only=True)` placing a field after `*` | `dataclasses.nyx` |
| Inherited fields ahead of the subclass's own, in `__init__` order | `dataclasses.nyx` |
| `frozen=True` rejecting assignment with `FrozenInstanceError` | `dataclasses.nyx` |
| `fields`, `asdict`, `astuple`, `replace`, `is_dataclass` | `dataclasses.nyx` |

The generated `__init__` is real source, parsed into a `Function` rather than
special-cased in the call path. Building it as statements instead would have
had to re-implement argument binding, default evaluation and the arity errors
the interpreter already produces, and the generated method has to be a
`Function` anyway for the instance to bind as `self`. Each field's default is
resolved by a `_dc_default(self, name)` call guarded by a sentinel parameter, so
a `default_factory` runs on every instantiation while a plain default is
evaluated once, which is the distinction CPython makes.

`__eq__` compares `other.__class__ is not self.__class__` rather than naming the
class. A synthesized body's closure has no module globals, so a class-name
reference would be a `NameError`; comparing through `self` needs nothing
external. `__init__` and `__repr__` use only built-ins and the sentinel, which
are bound into the generated closure explicitly for the same reason.

`frozen=True` needed two paths. The generated `__init__` writes through
`_dc_setattr`, which stores in the instance dict directly, while ordinary
assignment consults `__nyx_dataclass_frozen__` on the MRO and raises
`FrozenInstanceError` with CPython's message. Writing through `object.__setattr__`
would have been the natural escape hatch, but that is exactly the route a user's
own frozen-avoiding code takes, so it must stay guarded.

One repr differs. The `MISSING` sentinel is a `Builtin` here rather than an
`object()` subclass, so `<dataclasses._MISSING_TYPE object>` is printed without
CPython's trailing address; the address is not stable there either.

## `itertools`, `functools` and `collections`

The three highest-traffic pure-logic modules in
`docs/spec/02-python-compatibility.md` were missing. They are now importable
built-ins with CPython's signatures and results.

| Module | Functions |
| --- | --- |
| `itertools` | `count`, `cycle`, `repeat`, `chain`, `islice`, `takewhile`, `dropwhile`, `compress`, `accumulate`, `groupby`, `product`, `permutations`, `combinations`, `combinations_with_replacement`, `pairwise`, `starmap`, `tee` |
| `functools` | `reduce`, `partial`, `cmp_to_key` |
| `collections` | `Counter`, `defaultdict`, `deque`, `OrderedDict` |

The spec asks for pure logic to be written in NYXO source. A module written in
source needs an import story the runtime does not have yet, so these are
built-ins that return the same values. The laziness differs and only laziness:
`count` and `cycle` are unbounded in CPython, so each is materialised to a
bounded prefix instead, and every sequence-returning function returns a list
of the values CPython's iterator would yield.

`partial` is the exception, and it is generated source. A `Builtin` cannot hold
the bound arguments readably, and only a `Function` re-enters the interpreter's
argument binding, so `functools.partial` parses a `def __functools_partial__`
whose closure carries the function, the bound positionals and the bound
keywords. A keyword supplied at call time overrides one bound at construction,
which is the ordering CPython documents.

`Counter` is a real class. Its counts live in a `_counts` dict, and its
`__repr__`, `__getitem__`, `__len__`, `__iter__`, `__contains__`, `items`,
`keys`, `values`, `most_common` and `total` are generated `def` methods, so the
instance binds as `self` the ordinary way and `repr` prints
`Counter({'b': 3, 'a': 2, 'c': 1})` with the most common first.

`deque` returns a list and `OrderedDict` and `defaultdict` return a dict. The
runtime has one sequence value, so `deque`'s `rotate`, `appendleft` and
`popleft` are absent rather than silently wrong, and `defaultdict` has no
`__missing__` hook to call, so a missing key raises `KeyError` the way a dict
does. `Counter` and `partial` carry no such caveat.

| Behaviour | Evidence |
| --- | --- |
| Every `itertools` function and its result order | `stdlib_itertools.nyx` |
| `functools.reduce` with and without an initial value | `stdlib_itertools.nyx` |
| `partial` binding positionals and keywords, call-time keywords winning | `stdlib_itertools.nyx` |
| `Counter` repr ordering, lookup, `len`, iteration, `most_common`, `total` | `stdlib_itertools.nyx` |

## `json`

`json.dumps` and `json.loads` are implemented in `crates/nyx_runtime/src/json.rs`.
The output is byte-identical to CPython's defaults: `", "` between items, `": "`
after a key, `true`/`false`/`null`, and `ensure_ascii` escaping of everything
outside printable ASCII. `loads` handles arrays, objects, strings with every
JSON escape plus surrogate pairs, integers, floats and leading/trailing
whitespace, and reports `Extra data` when a second value follows.

Two behaviours are refusals rather than guesses, because both are cases where
silently writing something else would change the document's meaning:

- A non-string key raises `TypeError: keys must be str, int, float, bool or None,
  not {type}` instead of stringifying it.
- `nan` and `inf` raise `ValueError: Out of range float values are not JSON
  compliant` unless `allow_nan=True`, which is CPython's default path.

`indent=` is accepted and validates its argument, but the output stays compact.
Pretty-printing is whitespace only, so a reader that parses the document sees
the same value; it is recorded here rather than presented as implemented.

A raw control character inside a string is rejected with CPython's message,
`Invalid control character at: line 1 column N (char N)`.

## `re`

`crates/nyx_runtime/src/re.rs` is a backtracking engine over `char`s, not a
translation layer onto another regex library, so the pattern syntax that works
is exactly the syntax the engine understands.

| Supported | |
| --- | --- |
| Literals, `.`, classes and ranges, `[^...]` | `\d`, `\D`, `\w`, `\W`, `\s`, `\S` |
| `*`, `+`, `?`, `{m}`, `{m,}`, `{m,n}`, each with a lazy `?` | groups: capturing, `(?:...)`, named `(?P<n>...)` |
| Alternation `\|` | `^`, `$`, `\A`, `\Z`, `\b`, `\B` |
| `re.IGNORECASE`, `re.MULTILINE`, `re.DOTALL`, inline `(?i)` | `re.search`, `match`, `fullmatch`, `findall`, `finditer`, `sub`, `subn`, `split`, `escape` |

Lookaround and backreferences are **refused at compile time** with a message
naming the gap (`lookaround is not supported by this runtime`,
`backreferences are not supported by this runtime`). Accepting them and matching
nothing would be a silent partial stub, which
`docs/spec/02-python-compatibility.md:211` forbids; a refusal that names the
missing feature is the honest alternative, and that rule is why the messages
exist.

`^` and `$` compile to text anchors, or to line anchors when `MULTILINE` is set,
which is why the parser carries `multiline` through to the node it emits. `$`
without `MULTILINE` also matches just before a single trailing newline, as
CPython documents.

The regex cache is keyed on the pattern **plus** its flags. One source compiled
with and without `MULTILINE` behaves differently, so keying on the text alone
returned the wrong engine for whichever was compiled second.

`re.compile` returns a real `re.Pattern` instance with `pattern`, `flags` and
`groups` attributes and generated `def` methods for `search`, `match`,
`fullmatch`, `findall`, `finditer`, `sub`, `subn`, `split` and `__repr__`. Each
method reads the compiled engine back out of the same cache, so the instance and
the module-level functions cannot disagree. `re.Match` is likewise a class
instance with `group`, `groups`, `start`, `end`, `span`, `__getitem__` and
`__repr__`.

A bad pattern raises `re.error`, which is registered as an `Exception`
subclass — that is the CPython sidecar's (3.14.7) hierarchy, where `re.error is
re.PatternError` and `PatternError` derives directly from `Exception` rather
than from `ValueError`. Because `except re.error` names the class through an
attribute, `Interp::handler_matches` evaluates an attribute handler type to
recover the class name instead of trusting the attribute's spelling, which
would otherwise compare `error` against `re.error` and never match.

| Behaviour | Evidence |
| --- | --- |
| Every `json` round trip, escaping and refusal | `json.nyx` |
| Every `re` construct above, plus `Pattern` methods and `re.error` | `re.nyx` |
| Byte-identical output against the CPython oracle | all 62 corpus cases at that point; 94 now |

## `operator`, `cmath`, `types` and `string`

`crates/nyx_runtime/src/modules.rs` carries the next four Must-ship modules.

`operator` dispatches into the interpreter's own operators rather than
re-implementing them. `operator.add(a, b)` calls `Interp::binop(BinOp::Add)`,
`operator.eq` calls `Interp::compare`, `operator.itemgetter` indexes with
`Interp::index_get`, and the unary members run the same match arms the `-`, `+`
and `~` syntax runs. The consequence is that `operator.add` cannot drift from
`+` — there is no second implementation to drift.

`itemgetter` is generated NYXO source bound to a list of keys in its own
closure, so an arbitrary number of integer indexes needs no literal quoting and
the result is an ordinary `Function` with a callable repr. `attrgetter` and
`methodcaller` are marker dicts instead, because the attribute and method names
they read are runtime strings that cannot be embedded in source; the call path
resolves them via `modules::getter_call`. A dotted path in `attrgetter("a.b")`
walks one attribute per segment.

`cmath` is the complex counterpart of `math`: `sqrt`, `exp`, `log`, `log10`,
the six trigonometric and three hyperbolic functions, `asin`, `acos`, `atan`,
`phase`, `polar`, `rect`, `isfinite`, `isnan` and `isinf`, plus the `pi`, `e`,
`tau`, `inf` and `nan` constants. The inverse functions are built from `log` and
`sqrt` by their complex identities, so there is one formula per result instead
of a table. `cmath.sqrt(-1)` returns exactly `1j`: a negative real has its root
on the imaginary axis, and going through polar form would leave a `6.1e-17`
real residue instead of `0.0`.

`types` binds the simple type names to **class objects**, not callables:
`types.NoneType` *is* `type(None)` and prints `<class 'NoneType'>`.
`MappingProxyType` returns its argument (the runtime has no unmodifiable view,
and a copy would be worse than a no-op, since it would silently stop reflecting
changes). `SimpleNamespace` is a real class built from the keyword arguments, so
attribute reads and writes work. `new_class`, `coroutine` and `prepare_class`
raise a `TypeError` naming what to use instead — the three-argument `type()` for
class creation, `async def` for coroutines, `__prepare__` on a metaclass —
rather than returning an object that would fail later.

`string` supplies the eight constants and `capwords`. `Template` and `Formatter`
raise a `TypeError` pointing at `str.format` and f-strings, which produce the
same result for every substitution `string.Template` can express.

`Builtin::name` is a `&'static str`, so the dispatch names for these four modules
are enumerated in four `&[(&str, &str)]` tables rather than formatted at run
time.

| Behaviour | Evidence |
| --- | --- |
| Every `operator` member, including `itemgetter` | `operator_cmath.nyx` |
| Every `cmath` function and constant | `operator_cmath.nyx` |
| `types` simple names as class objects | `operator_cmath.nyx` |
| `string` constants and `capwords` | `operator_cmath.nyx` |

## Files: `io`, `os` and `pathlib`

`crates/nyx_runtime/src/files.rs` adds `open`, the file object, `os`, `os.path`
and `pathlib`.

`Value` has no file variant, and adding one would touch every exhaustive match
in the interpreter. A file is instead an **instance** whose class carries a small
integer handle into a table on the interpreter. The descriptor stays in Rust, the
`Value` enum stays closed, and the file methods are generated NYXO source, so
`with open(...) as f` and `for line in f` work through the ordinary `__enter__`,
`__exit__`, `__iter__` and `__next__` paths rather than through special cases in
the `with` and `for` code.

Reading is line-oriented through a pending buffer. A `readline` has to read ahead
to find the newline, so the bytes it pulls past the line stay in `pending`;
`tell` reports the descriptor position minus that surplus, and a `seek` discards
it. Without the buffer the second `readline` would lose the start of its line.

A text read is in universal-newline mode: `
` and a lone `
` both arrive as
`
`, which is why `readlines` on a file written with `write("a
")` yields
`'a
'` rather than `'a'`. A text write goes the other way and expands `
` to
`
` on Windows, so `getsize` after writing `"alpha
beta
"` is 12 and not
10. A binary read decodes as Latin-1, keeping every byte, because there is no
`bytes` file mode.

`os` and `pathlib` treat a path as text and split on the platform separator.
`pathlib.Path` is generated — built once, with an `__init__` that joins its
parts, properties for `name`/`stem`/`suffix`/`parent`, and the arithmetic of
`/` — because a `Builtin` stored in a class body is not bound to `self`; only a
`Function` or `ClassMethod` is. `Path("a") / "b"` and `Path("a", "b")` go
through one joining helper for the same reason, and that helper keeps `Path(".")`
as `"."` where `PathBuf` would normalise it away.

An `OSError` from the runtime carries CPython's shape —
`[Errno 2] No such file or directory: 'x'` — so a message the script prints
matches without a lookup table of error kinds.

| Behaviour | Evidence |
| --- | --- |
| `with open` write, read, iteration, `readline`, `readlines` | `files.nyx` |
| Append, `getsize` reflecting newline translation | `files.nyx` |
| `os.path` join/split/splitext/basename/dirname/isdir | `files.nyx` |
| `pathlib` construction, `/`, properties, `read_text` | `files.nyx` |
| `Path.open`, `iterdir`, `unlink`, `rmdir` | `files.nyx` |

## `datetime`

`crates/nyx_runtime/src/datetime_mod.rs` provides `date`, `datetime`, `time` and
`timedelta`. All four are real classes whose methods are **generated NYXO
source** compiled with `dataclasses::compile`, the same route `pathlib` and the
dataclass generator take: only a `Function` binds `self`, so a `Builtin` stored
in a class body would receive no receiver.

The storage is flat and per-type (`_y`, `_mo`, `_d`, `_hh`, `_mi`, `_ss`, `_us`).
A `timedelta` keeps a single signed microsecond count under `_tdus` rather than
`_us`; the rename is what stops `fields()` from reading a datetime's
microseconds off a timedelta, and `timedelta_str` normalises the sign the way
CPython does so `-timedelta(days=1, seconds=30)` prints `-2 days, 23:59:30`.

Generated method signatures carry their optional parameters as defaults and the
body forwards the parameters **by name**: writing `d=0` into the forwarded
argument list instead of the declaration silently overwrote the caller's value,
which turned `timedelta(days=1, hours=2)` into zero.

`ExprKind::UnaryOp` had no instance dispatch, so `-timedelta(...)` reported
`bad operand type for unary -`. It now tries `__neg__`, `__pos__` and
`__invert__` through `get_attr` before the built-in arms, mirroring
`operator_dunder`.

`datetime.strptime` raises `NotImplementedError` naming `datetime.fromisoformat()`
rather than guessing at a format language it does not implement.

| Behaviour | Evidence |
| --- | --- |
| `date` construction, `repr`, `isoformat`, `weekday`, `toordinal` | `datetime.nyx` |
| `strftime` with `%Y %m %d %A %B %j %y %I %p %H %M %S %f %%` | `datetime.nyx` |
| `date.replace`, `fromordinal`, `fromisoformat`, ordering, hashing | `datetime.nyx` |
| `timedelta` kwargs, normalised `days`/`seconds`, `total_seconds` | `datetime.nyx` |
| `timedelta` `+ - * /`, unary `-`, comparison, `repr` | `datetime.nyx` |
| `datetime` construction, arithmetic, subtraction, `date()`/`time()` | `datetime.nyx` |
| `time` construction, `repr`, `isoformat`, `strftime`, ordering | `datetime.nyx` |
| `ValueError` wording for an out-of-range day and month | `datetime.nyx` |

## `textwrap`, `contextlib`, `copy` and `abc`

`crates/nyx_runtime/src/pysource.rs` holds the first modules written *as NYXO
source* rather than Rust. `docs/spec/02-python-compatibility.md:205` asks for
the pure-logic tier to be NYXO, and running real source is also the cheapest
test of the language: `textwrap.wrap` is a loop with slicing and `rfind`, and
`contextlib.contextmanager` needs a generator, `next`, `throw` and the `with`
protocol to all work together.

Each module is a `&'static str` executed once on import into a root scope seeded
with `BUILTIN_NAMES`; the scope becomes the module dict, so `import textwrap`
and `from textwrap import dedent` both work with no member table.

Building these found four real defects:

- **`is` compared containers by value.** `is_identical` fell through to
  `eq_value`, so `[1] is [1]` and `x[:] is x` both read `True`. List, dict, set,
  generator, method and property now compare by pointer.
- **`__exit__` was given an exception *name*, not a class.** `suppress` calls
  `issubclass(exc_type, ...)`, which needs a class object. A runtime error now
  passes `builtin_exception_class(name)`.
- **A function had nowhere to keep attributes.** `abc.abstractmethod` marks the
  function with `__isabstractmethod__`, and any decorator has the same need, so
  `Function` gained an `attrs` map wired into `get_attr`/`set_attr`.
- **`textwrap.wrap` reread the width as a chunk budget.** The first version kept
  a word that did not fit because it never compared a whole chunk against the
  remaining space.

| Behaviour | Evidence |
| --- | --- |
| `wrap` at widths 1, 5, 10, 11, 19, 20, 21 and 70 | `textwrap.nyx` |
| Long-word breaking, empty input, both indents, `shorten` | `textwrap.nyx` |
| `contextmanager`, `suppress`, `closing`, `ExitStack.callback` | `contextlib.nyx` |
| `copy`/`deepcopy` over nested containers and instances | `copy_abc.nyx` |
| `abstractmethod` marking, `ABCMeta` metaclass identity | `copy_abc.nyx` |

## `enum`

`enum` is the first standard-library module that needs the metaclass protocol,
so it doubles as a test of it. Members are built by `_EnumMeta.__new__` calling
`object.__new__(cls)` once per value, and everything else — iteration, length,
lookup by name — is a hook on the metaclass.

Making it work needed five fixes beyond the module itself:

- **`type.__new__` was only reachable through `super()`.** A metaclass normally
  calls `type.__new__(mcls, ...)` directly. It now resolves as a bound builtin,
  and it records the metaclass it was given so `type(C)` reports it.
- **`object.__new__` did not exist.** An `enum` member is an instance created
  before its value is known, which only `object.__new__` can express.
- **A metaclass was not inherited.** `class D(B)` where `type(B) is M` fell back
  to `type`, so a subclass of `enum.Enum` lost iteration. `make_class_with` now
  takes the metaclass from the first base that has one.
- **Classes were not ordered containers.** `list(Color)`, `len(Color)`,
  `Color["RED"]` and `x in Color` all read the class as an ordinary value. Each
  now dispatches the protocol hook on the metaclass, bound to the class.
- **The metaclass namespace lost its order.** Rebuilding it from a `HashMap`
  turned `RED, GREEN, BLUE` into an arbitrary order, so `__new__` saw members
  out of declaration order. Both the namespace and `type.__new__` now replay
  the class body's recorded order.

| Behaviour | Evidence |
| --- | --- |
| `list`, `len`, iteration, `repr`, `str` | `enum.nyx` |
| `name`/`value`, `Color["GREEN"]`, `KeyError` | `enum.nyx` |
| `IntEnum` printing as its number, `Flag` | `enum.nyx` |
| `in`, `sorted(...)`, identity equality | `enum.nyx` |

## `base64`, `binascii` and `struct`

These are the first Must-ship modules that are byte encoders rather than
object models, so they are Rust behind `Value::Bytes` instead of NYXO source.
The work is bit shuffling and width dispatch; expressing it in the language
would need byte-level arithmetic that nothing else asks for.

`struct` carries the real scope. Its format language is small but complete —
byte order, repeat counts, padding, and twenty scalar codes — and a format code
the runtime does not know is an error naming the problem, never a silent zero.

Two defects surfaced in the process:

- **`3x` emitted nothing.** Padding was dropped from the flattened field list
  instead of being kept as a zero-argument field, so `pack("3x")` returned an
  empty value and every later offset shifted.
- **`struct.error` was not a registered exception class.** Raising it produced
  an object whose `str()` was a debug repr. Both `struct.error` and
  `binascii.Error` are now in `BUILTIN_EXCEPTIONS`.

| Behaviour | Evidence |
| --- | --- |
| `b64encode`/`b64decode`, `urlsafe_*`, `encodebytes` wrapping | `binary.nyx` |
| `b32`, `b16`, `a85` round trips | `binary.nyx` |
| `hexlify`/`unhexlify`, `crc32` of `b"123456789"` | `binary.nyx` |
| `struct` little and big endian, sign extension | `binary.nyx` |
| `s`, `p`, `x`, `c`, `?`, `f`, `d`, `e` codes | `binary.nyx` |
| Error wording for a short buffer and a bad code | `binary.nyx` |

## `hashlib`, `hmac`, `secrets` and `uuid`

These are the first Must-ship modules whose correctness is measured against
published test vectors rather than against another part of the language, so
they are Rust behind `Value::Bytes` and every algorithm is checked against
CPython's own output before the fixture is written.

`docs/spec/02-python-compatibility.md:207` puts this tier in the
performance-and-security-sensitive group and asks for vetted crates. The
project has no dependencies and its licence is still `open`
(`docs/adr/0008-upstream-reuse-and-licensing.md:23` requires a licence check, a
security review and a `NOTICE` update before any is added), so the algorithms
are implemented in-tree from their specifications instead. That is a recorded
trade-off, not an oversight: an in-tree primitive has not had the review a
vetted crate has. MD5 and SHA-1 are present because `hashlib` is expected to
expose them and are documented as not collision-resistant in the module header.

The surface is twelve digest algorithms — MD5, SHA-1, SHA-224/256/384/512,
SHA3-224/256/384/512, SHAKE-128/256, BLAKE2b and BLAKE2s — plus `pbkdf2_hmac`,
HMAC with `compare_digest`, the `secrets` helpers and `uuid` versions 1, 3, 4
and 5. Implementing the whole `algorithms_guaranteed` set rather than a subset
matters: CPython's set is the reference the fixture compares against, so a
partial set would have forced a permanent deviation note.

Four defects and two specification details surfaced:

- **`pad_message` panicked on SHA-512.** It reserved a 128-bit length field and
  then sliced `len_be[8 - 16..]`, which underflows. Only the low 64 bits can be
  non-zero, so the high half is now written as zeros — the same fix as the
  earlier `crypto.rs:143` overflow.
- **BLAKE2s produced the wrong digest.** The `G` closure had its first line
  duplicated, which the compiler accepts because it is a valid double add. Only
  the oracle comparison caught it.
- **BLAKE2 `digest_size=` is a different hash, not a truncation.** The length
  lives in the first parameter-block word, so `blake2b(b"abc", digest_size=16)`
  is not the first 16 bytes of `blake2b(b"abc")`. Truncating the output gave
  `ba80a53f…` where CPython gives `cf4ab791…`.
- **A UUID was a plain `str`.** `uuid.NAMESPACE_DNS` is a `UUID` object in
  CPython, so `uuid.UUID(uuid.NAMESPACE_DNS)` works and `.hex`, `.int`,
  `.version` and `.variant` exist. `uuid.UUID` is now an instance class and
  those four are properties, not methods, because that is what the attribute
  lookup is expected to return.

Two behaviours had to be matched deliberately rather than by accident:

- **`hashlib` refuses `str`.** Accepting it would silently pick an encoding;
  CPython raises `TypeError: Strings must be encoded before hashing` and so does
  this build. `hmac.compare_digest` does accept text, which is why the two
  conversions are separate functions.
- **`hmac.new` has no default `digestmod`.** It raises
  `TypeError: Missing required argument 'digestmod'.`

Reaching these methods needed one dispatch fix: a hash object is an `Instance`
whose state lives in native attributes, so `get_attr` finds no class member and
raised `AttributeError`. It now answers through `crypto::attr` and hands back a
`__crypto_<member>` bound builtin, which `call_builtin` strips. The prefix is
required because `special_builtin` and `stdlib::call` run before the name
`match`.

`secrets` and `uuid4` are documented as unguessable in CPython. They cannot be
here: the random source is splitmix64 seeded from the clock and the process id.
The output is well distributed and never repeats within a process, but it is
not a cryptographic generator, and § deviation 22 records that.

| Behaviour | Evidence |
| --- | --- |
| All fourteen `algorithms_guaranteed` names, digest sizes | `crypto.nyx` |
| SHA-3 and SHAKE, including output longer than the rate | `crypto.nyx` |
| BLAKE2b/BLAKE2s, default and shortened `digest_size` | `crypto.nyx` |
| `digest`/`hexdigest`/`update`/`copy`, `block_size`, `name` | `crypto.nyx` |
| HMAC over `sha256`/`sha1`, long keys, `compare_digest` | `crypto.nyx` |
| `pbkdf2_hmac` output length | `crypto.nyx` |
| `uuid3`/`uuid5` against the RFC 4122 namespace constants | `crypto.nyx` |
| `UUID` properties, equality, version and variant | `crypto.nyx` |
| `ValueError` for an unknown algorithm | `crypto.nyx` |

### Blocked

Two independent gates, neither an implementation question:

- **The decision register.** D1-D4 and D12 block Python interop and packaging,
  D5 and D6 block both native back ends, and the licence is unresolved, so this
  tree stays private.
- **Arbitrary precision integers.** `docs/spec/03-type-system.md:44` requires an
  arbitrary-precision `int` and line 198 forbids wrapping, but the workspace has
  no dependencies at all and `docs/adr/0008-upstream-reuse-and-licensing.md:23`
  requires a licence check, a security review and a NOTICE update for every new
  one. Widening `Value::Int` past `i64` therefore needs the integer
  representation chosen first: an in-tree `BigInt` or a vetted crate. Until
  then `print(2 ** 100)` reports `OverflowError: integer overflow`, and the
  `int`/`float` methods that operate on magnitudes are complete only over the
  `i64` range.

22. **`instance.__dict__` is a snapshot, not a live mapping.** Reading it gives
    the instance's own attributes in insertion order, and `getattr`, `setattr`
    and `delattr` all behave as CPython's do. Writing to the mapping does not
    carry back to the instance, because attributes live in a `HashMap` and a
    live view would need a `Value` variant that proxies a foreign map. The
    workaround is ordinary attribute assignment or `object.__setattr__`.

23. **`secrets` and `uuid4` do not use a cryptographic random source.**
    CPython documents both as unguessable. The generator here is splitmix64
    seeded from the clock and the process id, so the output is well distributed
    and does not repeat within a process, but a caller must not treat it as
    secret. Installing a vetted entropy source is blocked by the same
    no-dependency rule that pushed the hash primitives in-tree.

24. **The hash primitives are in-tree, not vetted.** `hashlib`, `hmac` and the
    digests behind `uuid3`/`uuid5` are implemented from their specifications and
    verified against CPython's output, which is the strongest check available
    here. They have not had the review a maintained crate has.

25. **`frozenset` is a `set`.** The constructor exists and `frozenset[int]`
    subscripts, but the value it returns is the same immutable set value the
    runtime already has. `type(x).__name__` therefore says `set`, and no
    set-versus-frozenset distinction is observable. A separate representation
    would have to change hashing and the set operations for one name.

26. **A URL split result is not a `tuple` subclass.** `SplitResult` and
    `ParseResult` iterate, index, compare and hash like the tuples they mimic,
    so unpacking and equality both work. They do not pass
    `isinstance(parts, tuple)`, because this tier cannot subclass a built-in
    representation from NYXO source.

27. **There is no traceback object.** `sys.exc_info()[2]` is always `None` and
    `e.__traceback__` is `None`. The frames an exception passed through are
    recorded on the exception as `__frames__` when a handler catches it, which
    is enough for `traceback.format_exception` to print a report matching
    CPython's. A first-class object with `tb_next`/`tb_frame` needs a frame type
    that the interpreter does not have yet.

28. **Standard output is flushed per write, not block-buffered.** CPython
    block-buffers standard output when it is not a terminal, so a program that
    writes to both streams sees all of standard error before any standard
    output. This runtime flushes each write and unbuffers standard error, which
    matches `python -u` and a terminal. Recorded as a deviation because it
    changes the interleaving the corpus observes.

29. **`pickle` writes protocols 0 and 1 and reads protocols 0, 1 and 2.** The
    subset is deliberate: `dumps` refuses a protocol it does not write rather
    than emitting bytes the other side would misread. `loads` also accepts the
    protocol-2 opcodes CPython emits by default, because a caller may be handed
    such a stream, but `dumps` never produces them. The set of picklable types
    is the documented subset, so `set`, `frozenset`, `complex` and anything
    needing `__reduce__` raise `PicklingError`.

30. **`pickle.loads` takes `bytes` or text, not a `bytearray`.** The runtime has
    no `bytearray` type. Text is accepted as a convenience and decoded as
    latin-1, which is the identity on a pickle's bytes.

31. **A blocking `queue` call that would wait forever raises instead.** There is
    one thread, so `get(block=True)` on an empty queue and `put(block=True)` on
    a full one can never be satisfied. Both raise `Empty`/`Full`, which is
    catchable and documented, rather than deadlocking. The non-blocking forms
    are exact.

32. **Executors run submitted work immediately; there is no parallelism.**
    `ThreadPoolExecutor.submit` calls the function and returns a finished
    `Future`, because there is one thread of control. `ProcessPoolExecutor`
    does the same, because a process cannot be created. The `Future` state
    machine, `map` ordering, `wait`, `as_completed` and `shutdown` are all
    exact; only the overlap in time is missing.

33. **`re` flags are integers, not a flag enum.** `re.IGNORECASE`, `re.MULTILINE`
    and the rest carry the numeric values CPython assigns, so they combine with
    `|` and compare as expected, but they are `int` and print as numbers rather
    than as `re.IGNORECASE`. A compiled pattern's repr names each flag
    correctly, since that goes through the runtime's own formatter.

34. **`sys.version_info` is a plain tuple, and a standard stream prints as
    `<stdout>`.** The five fields compare and slice as the tuple they stand for,
    which is what a version check does, but the named fields (`major`, `minor`
    and the rest) are not readable, because a tuple cannot carry attributes
    here. A stream reports `<stdout>`/`<stderr>` rather than the
    `_io.TextIOWrapper` repr with its name, mode and encoding, since there is no
    descriptor layer behind it.

35. **`instance.__dict__` is a snapshot, not a live mapping.** Reading it
    matches CPython, but a write through it does not carry back to the
    instance, because attribute storage is a plain `HashMap` rather than a
    dictionary the instance shares. `cached_property` works around this by
    owning its cache. A descriptor that genuinely needs the instance's own
    storage, as CPython's does, would need `Instance::attrs` to be a shared
    dictionary.

36. **An exception carries no traceback object.** `e.__traceback__` is `None`,
    because the runtime records where a failure happened for the message it
    prints but does not keep the frame chain. `types.TracebackType` names the
    type CPython would hand back; producing a real instance would need the
    interpreter to retain a frame stack rather than a single position.

### Next executable task

See `## Session 4` below for the current task, which replaces the Session 1
task stated above. That earlier task is kept because it records the original
L1 goal; its `match` item is now done.

## Session 4 - decorator conformance and descriptor-backed files

Authorisation: continue the same mandate. No specification, ADR or phase file
was touched; every change below is code, a corpus fixture, a tool, or this log.

The starting point was the Session 3 tree at `469a990`, with `cargo test`
passing and `tools/diff_corpus.py` reporting 136/136. Two of the findings below
were latent bugs; the rest came out of chasing a failing fixture.

### `@display` on a generator is `NYX6305`

`docs/resolution/decorator-semantics.md` test T15 states that a display
decorator applied to a generator function, or to an `async def`, is a hard
error rather than a wrapped call. The runtime silently wrapped it instead. The
spec is right for a structural reason: the wrapper is an ordinary function that
appends to a sink after the call returns, and a generator body does not run at
call time, so the values the caller actually consumes never pass through the
wrapper. `async def` has the same problem for a coroutine.

The check now sits in the `"__call__"` arm of `crates/nyx_runtime/src/
directives.rs` and asks `Interp::stmts_have_yield` and `f.is_async`, so a
generator is refused before any wrapper is built.

The other matrix rows were audited against the existing placement function, and
four had no fixture:

| Row | Rule | Fixture |
| --- | --- | --- |
| T6 | chained assignment is `NYX1008` | `errors/directive_chained_assignment` |
| T7 | a shadowed decorator name is `NYX1004` | `errors/directive_shadowed` |
| T9 | `raise`/`import` placement is `NYX1007` | `errors/directive_placement` |
| T15 | generator or `async def` is `NYX6305` | `errors/directive_generator` |

The pre-existing `cases/directives.nyx` also failed, and the fixture was wrong
rather than the runtime: its T1 block decorated a `raise`, which the placement
matrix itself lists as `NYX1007`. T1 was rewritten to decorate
`int("not a number")`, a genuine expression statement, and a T3 block
(`@display` on a `for` that raises) was added so the exception-inside-a-suite
path is covered too. The file now has a generated `directives.expected`
covering T1-T5, T2 and T4.

### `tempfile.mkdtemp` could hand back a stale directory

`cargo test` failed intermittently, roughly two runs in six at
`--test-threads=4`, with `filecmp_module.nyx` reporting
`OSError: [Errno 183] File exists`. The name was built from the process id plus
a per-process counter starting at zero, and creation used
`std::fs::create_dir_all`, which *succeeds* on a directory that already exists.
A reused process id therefore returned a directory left behind by an earlier
run, still holding the `s1` entry the fixture then tried to create.

Both `mkdtemp` and `mkstemp` now create exclusively (`create_dir` and
`create_new(true)`) and retry on `AlreadyExists`. The retry has to draw a
*fresh* `COUNTER` value: an earlier attempt offset the old value by the attempt
number, which collided with the value the next call would hand out. `mkstemp`
now also returns a real descriptor from `files::open_file` instead of a
placeholder `0`.

Writing the fixture exposed two holes. `os.close` and `os.dup` did not exist at
all, and `os.remove` on a file still open through `mkstemp` is a
`PermissionError` on CPython too, so the fixture closes first. Both functions
are now in `OS_MEMBERS`, and an unknown descriptor is a real `EBADF` —
`[Errno 9] Bad file descriptor: 9999` — rather than a silent success, because a
program that closes the wrong number should find out.

| Behaviour | Evidence |
| --- | --- |
| Four successive `mkdtemp` calls never repeat a path | `tempfile_unique.nyx` |
| A fresh directory is empty, so `os.mkdir` inside it works | `tempfile_unique.nyx` |
| `mkstemp` returns an `int` descriptor and creates the file | `tempfile_unique.nyx` |
| `os.close` then `os.remove` on a `mkstemp` path | `tempfile_unique.nyx` |
| `os.close`/`os.dup` reject an unknown descriptor | `os_descriptors.nyx` |
| A real file still opens, writes and closes | `os_descriptors.nyx` |
| `@display` on a generator or `async def` raises `NYX6305` | `errors/directive_generator` |
| T6/T7/T9 placement errors | `errors/directive_*` |
| T1-T5, T2, T4 wrapper behaviour | `directives.nyx` |

### Differential tool

`tools/diff_corpus.py` compared raw text, so every case whose output CPython
writes with CRLF on Windows looked like a mismatch. It now normalises CRLF to
LF in captured stdout, appends a trailing newline to a `.expected` read from
disk when the file lacks one, and skips the CPython half of a case marked by a
companion `.nyxonly` file. That marker is used by `directives.nyx`, whose
statement decorators CPython rejects as a `SyntaxError`; before it existed the
tool reported a dialect difference as a defect.

43. **A runtime-raised `OSError` has no `errno` attribute.** The message carries
    CPython's shape, `[Errno 9] Bad file descriptor: 9999`, but there is no
    exception object with fields, for the same reason as deviation 6: this tier
    binds a raised error as its message text. A fixture therefore asserts the
    exception class and the fact of the failure, not `e.errno`.

44. **`os.close` models the file table, not operating-system descriptors.**
    Descriptor 0 is the standard-input slot, and closing it is accepted as a
    no-op because this tier has no descriptor layer behind a stream. Descriptors
    handed out by `open` and `mkstemp` are real table keys, so closing one twice
    is `EBADF`. `os.dup` reopens the same path rather than sharing the position
    CPython's duplicate shares.

45. **`tempfile` names carry the process id and a counter.** Collision retries
    make the result unique, which is the contract callers rely on, but the name
    shape is not CPython's random-suffix shape and a caller must not parse it.

### Next executable task

See `## Session 5` below, which carries the task forward.

## Session 5 - imports from two modules and `with` over a file

Authorisation: continue the mandate. No specification, ADR or phase file was
touched. Every change is code, a corpus fixture, a tool fix, or this log.

### Scope

The task inherited from Session 4 was coverage of two constructs that existed
but were only exercised in isolation: importing from two modules at once, and
`with` over a real file. Both were read against the specification before any
code was touched:

* `docs/spec/01-lexical-and-grammar.md:86` requires `with` and parenthesised
  context managers;
* `docs/spec/02-python-compatibility.md:40-45` requires the context-manager
  protocol (`__exit__` return rules, suppression, multiple managers) and import
  caching through `sys.modules`.

The first pass was a differential probe rather than a new feature: every case
was run through `nyxo` and the CPython sidecar (3.14.7) and the outputs
compared. Seven real defects came out of it. They are listed in the order they
were found, because several masked each other.

### Defect 1 - a parenthesised manager list did not parse

`with (open(a) as f, open(b) as g):` failed with
`error[NYX1202]: expected ) to close the parenthesised expression`. The parser
had no `with`-specific handling for the parenthesised form. The grammar allows
the manager list itself to carry the parentheses, and that reading is
distinguishable from an ordinary tuple by syntax alone: the parentheses belong
to the statement exactly when the group's `)` is the last token before the `:`.

The first attempt keyed off a top-level `as` inside the group. That is wrong,
and CPython proves it: `with (C(), C()):` enters **both** managers even though
neither has an `as`. The second attempt therefore replaced the heuristic with a
lookahead, `parser.rs::paren_group_is_manager_list`, which scans to the matching
bracket and tests whether `:` follows. Verified against CPython on the six
boundary forms: `with (a, b):` (two managers), `with (a,):` (one),
`with (a):` (one), `with ((a, b)):` (one tuple, so a `TypeError`), `with (a).b:`
(one), and `with (a, b), c:` (one tuple plus one manager).

### Defect 2 - `f.closed` did not exist

`AttributeError: 'TextIOWrapper' object has no attribute 'closed'`. `closed`
appeared in the class-member ordering list but had no implementation behind it.
`name`, `mode` and `text` were instance attributes copied at open time. All four
are now class properties in `files.rs` (`FILE_PROPERTIES`), answered by four new
`__file_*` built-ins which were also added to the resolution whitelist in
`dataclasses.rs`. The per-instance copies were removed, because an instance
`__dict__` entry shadows a class property and `closed` would then have been
frozen at `False`.

### Defect 3 - `name` was lost after `close()`

`__file_close` removed the handle from `interp.files`, which discarded the path.
CPython keeps `name` and `mode` readable on a closed file. The handle now stays
in the table with `closed: true`, and `handle_mut`/`handle_ref` test that flag
instead of the table entry's presence, so a closed descriptor cannot be read or
written but can still be described.

### Defect 4 - a missing protocol raised the wrong exception class

`with (1):` reported an `AttributeError` from the `__enter__` lookup. CPython
raises a `TypeError` naming the missing method:
`'int' object does not support the context manager protocol (missed __exit__
method)`. `Interp::supports_context_protocol` now probes both methods before the
statement runs, and a missing one is reported as that `TypeError`. `__exit__` is
probed first and `__enter__` second, matching the interpreter's order: a class
defining only `__exit__` is reported as missing `__enter__`, and a manager
lacking `__exit__` never runs its entry side effect.

### Defect 5 - `from m import missing` raised `AttributeError`

`from json import no_such_name` produced
`AttributeError: module has no attribute 'no_such_name'`. CPython raises the
catchable `ImportError: cannot import name 'x' from 'm'`, and only that class is
what a caller writes an `except` for. The `StmtKind::ImportFrom` arm now reports
`ImportError` when the name is neither an attribute nor an importable submodule.

### Defect 6 - `et is SomeBuiltin` was always false

This was the subtle one. A `with` block that decides what to suppress with
`return et is self.catch` never suppressed anything, because the identity was
always false. `ValueError` as a name evaluates to `Value::Builtin`, while the
`et` handed to `__exit__` is a `Value::Class` carried by the exception instance,
and `is_identical` compared those two variants by pointer. Two spellings of one
CPython object therefore never matched.

CPython has a single class object behind both. `is_identical` now agrees with
that: a built-in exception `Builtin` and a `Class` of the same name are
identical, and two built-in exception `Class` objects are identical when their
names match. A user class is deliberately excluded, so a program's own
`class ValueError` is still its own object, and pointer identity is unchanged
for every user class. Verified against CPython on user subclass hierarchies,
`isinstance`, a re-raised subclass caught by its base, and a user class named
after a built-in.

### Defect 7 - `sys.modules` caching was unverified

No defect, but the specification requires import caching, so it was tested
rather than assumed: `import json` twice yields the same object, `import json as
j2` is identical to `json`, and both names appear in `sys.modules`. All three
hold, and they are now in the corpus.

### Corpus additions

| Behaviour | Fixture |
| --- | --- |
| Two modules at once, aliasing, `from m import a, b`, dotted and submodule imports, function-local import | `import_multi.nyx` |
| `with` over a real file: `closed` before and after, iteration in the block, parenthesised manager lists, tuple rejection, `__exit__` suppression by class identity | `with_file.nyx` |
| `from json import no_such_name` is a catchable `ImportError` | `errors/import_missing_name` |
| `with (1):` is a `TypeError` naming `__exit__` | `errors/with_bad_manager` |

The corpus is now 141 output cases and 17 error cases, all agreeing with the
CPython sidecar (3.14.7).

### Deviations

46. **A closed file handle stays in the file table.** CPython keeps the
    descriptor object and marks it closed; this tier keeps the table entry with
    a `closed` flag. The observable behaviour matches - `closed` is true,
    `name` and `mode` still read - but the entry is not reclaimed until the
    process ends.

47. **Built-in exception identity is by name, not by a unique object.** CPython
    mints one class object per built-in exception at startup. This tier has no
    startup class table, so `builtin_exception_class` creates a class on demand
    and `is_identical` treats two classes with the same built-in exception name
    as one object. The difference is unobservable through `is`, `issubclass` or
    `isinstance`, but `id(ValueError)` is not stable across calls.

48. **A parenthesised manager list is decided syntactically.** The parentheses
    belong to the statement when the group's `)` is immediately followed by `:`.
    That reproduces CPython's grammar. A caller who wants a tuple manager must
    write the doubled form `with ((a, b)):`, which is what CPython requires too.

### Next executable task

The immediate engineering goal is a stable, tested L1 subset before any JIT work.
Session 6 measured what is actually missing; see its closing section for the
current task. Note that the `match` work named here was already complete when
this was written - see "Corrected claim about `match`" in Session 6.

## Session 6 - compatibility expansion audit

Authorisation: continue the mandate. No specification, ADR or phase file was
touched. Every change is code, a corpus fixture, a test, or this log.

### Method

The previous session closed with a green corpus, which is evidence that the
behaviours the corpus covers agree with CPython - not that the implementation is
broadly compatible. This session therefore measured before changing anything, in
the seven areas the mandate names.

Every defect below was found by writing a small program, running it under this
interpreter and under the CPython sidecar (3.14.7), and diffing stdout, stderr,
exception class and exit status. A defect is only recorded as fixed when both
runs agree byte for byte and a fixture is in the corpus.

### Corrected claim about `match`

The previous session's next-task note said `match` statement parsing was still
to do. That was stale. `match` is implemented in the front end and the
interpreter across the whole surface: literal, sequence, mapping (including
`**rest`), class patterns with `__match_args__`, `as` captures, or-patterns,
guards, star patterns, and nested combinations. Probed against the sidecar, all
of these produce identical output. No parser work was needed. The task list was
wrong, not the code.

### Defects found and fixed

1. **The innermost traceback frame was attributed to the caller.**

   For any failure that was not a `raise` statement - a division by zero, an
   out-of-range index, a missing name, a failed builtin - the callee's frame was
   missing from the report and the caller's name appeared twice. `call_function`
   pops the callee from `call_stack` before returning the error, so the frame the
   call site then recorded was named after whoever was still running.

   The fix records the innermost frame at the statement that triggered the
   error, before the callee unwinds: `exec_block` adds a frame when the error has
   none, mirroring what the `raise` statement already did. A `raise` still owns
   its own frame, so it is not double-counted.

2. **`raise X from None` lost `__context__`.**

   `set_exception_chain` treated `from None` as "no cause" and left
   `__context__` unset. CPython keeps the active exception as `__context__` and
   only sets `__suppress_context__` to hide it in the printed report. The method
   now records `__context__` in every case, sets `__cause__` and
   `__suppress_context__` whenever a `from` clause was present, and never chains
   an exception to itself.

3. **`add_note` and `__notes__` did not exist on ordinary exceptions.**

   `add_note` was implemented but reachable only through the exception-group
   attribute gate, so calling it on a `ValueError` raised `AttributeError`.
   `BaseException.add_note` belongs to every exception. The method is now
   offered for any instance that inherits an exception, and `__notes__` still
   only appears after the first note, as CPython creates it lazily.

4. **`newline=` was parsed and then ignored.**

   The encoder unconditionally rewrote every line feed to CRLF on Windows, so
   `newline=""` produced `b'a\r\r\nb'` instead of `b'a\nb'`, and the read side
   always normalised. The handle now carries a `Newline` mode, `open_call`
   accepts `newline=` (and validates `encoding=` and `errors=`), and both
   directions honour it: `None` translates, the empty string preserves, and an
   explicit separator is written for each line feed and used as the only line
   terminator when reading.

5. **A missing module raised the wrong class with no attributes.**

   `import x` reported `ImportError: no module named 'x'`. CPython raises
   `ModuleNotFoundError` - a subclass of `ImportError` - with the message
   `No module named 'x'` and the attributes `name`, `msg` and `path`. The class
   is now in the built-in hierarchy, `NyxError::module_not_found` records the
   module on the error, and `error_to_value` publishes `name`, `msg` and `path`
   on the catchable instance. `from m import missing` correctly stays a plain
   `ImportError` naming the name, not the module.

### Module import inventory

Importing every CPython stdlib module named in the probe: this tier imports 66
of 99, the sidecar 99 of 99. The 33 that raise `ImportError` here are:

    array asyncio atexit builtins calendar copyreg ctypes difflib dis fileinput
    gc gzip html http imaplib keyword linecache mailbox pkgutil select signal
    socket ssl stat stringprep subprocess tarfile threading token tokenize xml
    zipfile zlib

`decimal` was on this list until Session 8 implemented it, which is the only
change to the set since it was recorded.

These are unimplemented modules, not regressions: no fixture exercises them and
the specification's stdlib tiers are still being filled in. Recording the list
is the honest alternative to claiming broader coverage than exists. Several are
not implementable in this tier at all - `threading`, `asyncio`, `socket`, `ssl`,
`select`, `signal` and `subprocess` need facilities the Tier 0 interpreter
deliberately does not have.

### Also verified as already correct

`str()`, `repr()` and `args` for `ValueError()`, `ValueError("msg")` and
`ValueError(1, 2)`; `__cause__` with an explicit cause; implicit `__context__`
on a plain re-raise inside `except`; traceback frame lists for a chained
`raise`; `os.stat`, `os.getcwd`, `os.environ`, `os.mkdir`, `os.listdir`,
`os.chdir`, `os.linesep`, `os.pathsep` and `os.stat_result.st_size`; `io` modes
and `encoding=` on read.

### Corpus additions

| Behaviour | Fixture |
| --- | --- |
| Every `newline=` mode on read, write, `readlines` and a lossless round trip | `newline_modes.nyx` |
| `__context__`, `__cause__` and `__suppress_context__` for implicit, `from None` and explicit causes; `add_note`; `__notes__`; `str`/`repr`/`args` | `exception_semantics.nyx` |
| `ModuleNotFoundError` class, `name`/`msg`/`path`, `isinstance` against `ImportError`, and `from m import missing` staying `ImportError` | `import_missing_module.nyx` |
| Traceback frame lists for a `raise` chain, an operator error and a builtin error inside a method | `tests/corpus.rs` (three tests) |

`errors/import_error.error` previously recorded the pre-fix wording. That
expectation encoded the defect, so it was corrected to the sidecar's actual
output, `ModuleNotFoundError: No module named 'nosuchmodule'`.

The corpus is now 144 output cases and 17 error cases, all agreeing with the
CPython sidecar (3.14.7).

### Deviations

49. **`newline="\r"` on read is approximated.** CPython splits only on CR and
    reports the intervening LF bytes as ordinary text; this tier converts CR to
    a line feed and leaves LF alone. The two agree on which separators end a
    line and on `readlines()` for a CR-only file, but a file that mixes CR and
    LF can differ inside a line's text.

50. **`__traceback__` is still `None`.** Unchanged from deviation 36. Fixing the
    frame *report* did not create traceback *objects*; `sys.exc_info()` still
    reports `(type, value, None)`.

51. **35 stdlib modules are absent.** Listed above. Seven of them
    (`threading`, `asyncio`, `socket`, `ssl`, `select`, `signal`, `subprocess`)
    cannot be implemented without concurrency or OS-handle facilities the Tier 0
    interpreter does not have; the rest are unwritten, not impossible.

### Next executable task

The largest measured gap is standard-library surface: 35 modules the sidecar
imports and this tier does not. The pure-computation ones are the tractable next
target - `decimal`, `difflib`, `calendar`, `html`, `token`, `keyword`,
`copyreg`, `atexit`, `gc`, `linecache` - each of which needs a genuine
implementation rather than a stub. `array`, `zlib`, `gzip`, `tarfile`
and `zipfile` need a binary-format engine, which the `struct`-backed `binary`
module already provides a base for.

## Session 7 - `unicodedata` as generated NYXO tables

### Scope

`unicodedata` was on the absent-module list (deviation 51) and is one of the
pure-computation modules the previous session named as the next tractable
target. CPython's module is a thin C wrapper over the UAX #44 tables; this tier
links no Unicode database, so the module is NYXO source over data generated
from CPython's own tables by `tools/gen/unicode_data.py`.

### Shape

The database is 8.7 MB of NYXO source (`unicode_data.in`), so the module is not
one string literal. Every table is its own top-level statement and carries a
`# _NAME` marker comment; the loader cuts the file at those markers, joins whole
tables into groups of about 256 KB, and parses each group separately. That keeps
every parse at a size the front end was built for instead of one 8.7 MB literal
that would have to be parsed as NYXO anyway.

Only the property tables are parsed at import. The name and decomposition tables
are 98% of the data and are deferred: `_load()` runs the built-in
`unicodedata.__load_tables__`, which drains a pending-group list the loader left
on the interpreter. Import costs about 210 ms for a program that only reads
categories, and the deferred tables arrive on the first `name`, `lookup`,
`decomposition` or normalisation call.

### Defects found and fixed in this session

1. **`_COMPOSE` contained the composition exclusions.** The generator's filter
   required `normalize("NFC", ch) == ch`, but that is also true of a character
   that is never composed because it is excluded - both a character in the
   exclusion list and one already decomposed report themselves unchanged. The
   filter now keeps only pairs whose first element is a starter, which is the
   property that distinguishes a composable pair from an excluded one. Before
   the fix `NFC("\u0958")` stayed composed and `is_normalized("NFC", "\u0958")`
   was `True`; CPython decomposes it and reports `False`. The stale data file
   had also survived the generator fix, so the fix did not take effect until the
   file was regenerated.

2. **Hangul reordering used the wrong composition condition.** A lead and a
   vowel both have combining class 0, so the "outranks every mark since" test
   never let them compose. `_compose` now also composes when the new character
   directly follows the starter, which is the same rule that covers a second
   jamo trailing consonant.

3. **`lookup` scanned every name on each miss.** It compared the wanted name
   against all 148,853 assembled names, and `_NAMES` is indexed by code point,
   not by name, so nothing could be searched. It also could not resolve a
   formal alias (`BYTE ORDER MARK`, `ZWJ`) or a named sequence (`KEYCAP DIGIT
   ONE`, `DEVANAGARI SEQUENCE FOR LETTER QA`), because neither is the `name()`
   of any single code point. A miss took 97 seconds and a late hit 77 seconds.

   The generator now emits `_NAME_ORDER`, the ranks into `_NAMES` sorted by the
   name they assemble to, plus `_EXTRA_NAMES`, `_EXTRA_STARTS` and `_EXTRA_CODES`
   for the aliases and named sequences. Both are read from the Unicode
   Consortium's published `NameAliases.txt` and `NamedSequences.txt`, vendored
   under `tools/gen/ucd/` so generation is reproducible, and the generator
   asserts every row against `unicodedata.lookup` before writing. `lookup` is
   now two binary searches. An exhaustive sweep of all 149,791 names went from
   over five minutes to 8.7 seconds with no differences.

4. **A duplicate `chunked` helper**, left by an earlier patch, shadowed the first
   definition. Removed.

### Verification

Four differential harnesses, all comparing the CPython 3.14 sidecar with this
build:

| Harness | Coverage | Differences |
| --- | --- | --- |
| `tools/gen/ucdiff.py` | 112 lines: every function, error case and default | 0 |
| `tools/gen/sweep.py` | 30,490 lines: a property sweep over sampled code points | 0 |
| `tools/gen/normdiff.py` | 23,428 lines: all four forms as code points | 0 |
| `tools/gen/lookupdiff.py` | 149,791 names, aliases and sequences | 0 |

Two corpus fixtures record the behaviour: `unicodedata_module.nyx` (properties,
names, aliases, sequences, defaults, error messages) and
`unicodedata_normalization.nyx` (all four forms over the cases that separate a
partial implementation from the real one). Both match the CPython output byte
for byte.

### Deviation

52. **`unicodedata.ucd_3_2_0` is not defined.** CPython exposes the database as
    of Unicode 3.2 as a second `UCD` object; this tier ships the current tables
    only. Code that reaches for it gets `AttributeError` rather than a wrong
    database, and the name is unread by the sidecar's stdlib.

### Also noticed, not fixed

`str.isprintable()` and therefore `repr()` of a `str` disagreed with CPython for
non-printable and format characters: this build treated U+00A0, U+200B, U+0378,
U+E000 and U+2028 as printable and emitted them raw, where CPython escapes them.
`quote_str` in `value.rs` escaped only code points below U+0020. This is a `str`
defect, not a `unicodedata` one - it surfaced only because the normalisation
sweep printed `repr`. Fixed in Session 8.

## Session 8 - `str` representation

### Scope

The defect Session 7 recorded under "Also noticed, not fixed": `repr()` of a
`str` emitted non-printable characters raw, so U+00A0, U+200B, U+0378, U+E000
and U+2028 came out as themselves where CPython escapes them. `quote_str` in
`value.rs` escaped only code points below U+0020, and `str.isprintable` leaned
on Rust's `char::is_control`, which is a different and smaller set.

### The rule

CPython's `str.isprintable` is exactly "not in one of the categories `Cc`,
`Cf`, `Cs`, `Co`, `Cn`, `Zl`, `Zp`, `Zs`", except that U+0020 counts as
printable. That was checked against every code point rather than assumed: the
predicate and CPython's own answers agree on all 1,114,112 of them.

`repr` then escapes exactly the characters that predicate rejects, plus the
backslash and the active quote, and gives four of them a short escape (`\t`,
`\n`, `\r`, `\`). Every other escaped character takes a hex escape sized by
its code point - `\xhh` to U+00FF, `\uhhhh` to U+FFFF, `\Uhhhhhhhh` above -
which is not the same as the rule for *which* characters are escaped. That
distinction is what the old code collapsed: it escaped by kind (control) rather
than by property, and sized by nothing at all.

### Implementation

`tools/gen/unicode_data.py` now also emits `unicode_ranges.rs`, a
`NON_PRINTABLE` table of 737 inclusive ranges generated from CPython's answers.
`value::is_printable` is one binary search over it, and both `str.isprintable`
and `quote_str` call it, so the predicate and the escaping cannot drift apart.
The table lives in Rust rather than in the generated NYXO tables because it runs
once per character of every `repr`, which is not something to route through the
interpreter; the two generators share the same source of truth.

### Verification

`tools/gen/reprdiff.py` compares `repr` and `isprintable` for every sampled code
point plus explicit strings covering quoting, backslashes and mixed content:
6,462 lines, no differences. The five reported characters now escape as
`\xa0`, `\u200b`, `\u0378`, `\ue000` and `\u2028`, printable characters
including combining marks and supplementary-plane characters are unchanged, and
`str_repr.nyx` records the whole matrix as a corpus fixture.

One incidental finding: `chr()` on a lone surrogate raises `ValueError: chr()
arg not in range` here where CPython returns the surrogate. That is a separate
`str` gap and the harness skips those code points; it is not exercised by
`repr`.

## Session 8 - `decimal`

### Scope

`decimal` was one of the modules the import inventory recorded as unimplemented.
This session implements it as real Python source embedded in the runtime, the
same way `fractions`, `statistics` and `email` are provided, rather than as an
import-only stub.

### No binary floating point

The one rule the implementation is built around is that `Decimal` never touches
a float. A value is a sign, a string of digit characters and an exponent -
`(-1)**sign * int(digits) * 10**exponent` - which is the same three-part form
CPython keeps, and every operation is carried out on that form.

The digit string is the load-bearing decision. This tier's `int` is 64-bit, so
a decimal coefficient of 30 or 40 digits cannot be an `int` at all;
representing it as one would either wrap or force a bignum tier. The helpers
`_add_digits`, `_sub_digits`, `_mul_digits`, `_divmod_digits`, `_div_exact`,
`_gcd_digits`, `_mul10`, `_inc`, `_strip`, `_cmp_digits` and `_all_zeros` do
schoolbook arithmetic over the characters directly. That is slower than a
bignum, and it is exact for any precision, which is the property that matters:
`Decimal("1000000000000000000000") + Decimal("1")` is exact, not wrapped.

Rounding happens once, at the end, against the context. Division follows
CPython's own algorithm - the quotient is taken to `prec + 1` digits, the last
digit is nudged off an exact five when a remainder exists so the rounder cannot
mistake an inexact quotient for a half, and an exact quotient is shortened back
toward the scale the operands themselves suggest, which is why `10/4` is `2.5`
and not a trail of zeros.

### What is implemented

Construction from `int`, `float` (at the float's exact binary value, so
`Decimal(0.1)` is the long expansion), `str` with the `Infinity`/`NaN`/`sNaN`
spellings and an optional payload, decimal tuples and lists, and other
`Decimal`s. Arithmetic: `+`, `-`, `*`, `/`, `//`, `%`, `divmod`, `**` with an
integral exponent, and the in-place forms. Comparison including `compare`,
`compare_total`, `compare_total_mag` and the `__eq__`/`__lt__` family, with
`0 == -0`. The rounding methods - `quantize`, `to_integral_value`,
`to_integral_exact`, the eight `ROUND_*` modes - and `normalize`, `adjusted`,
`as_tuple`, `as_integer_ratio`, `int`, `float`, `bool`, `hash`, and the
`number_class`/`is_*` predicates. `str`, `repr` and `format` for the `f`, `e`,
`g`, `%` and uppercase presentations, including `to_eng_string`. `Context` with
`prec`, `rounding`, `Emin`, `Emax`, `capitals`, `clamp`, `flags`, `traps`,
`signal`, `clear_flags`, `copy`, `create_decimal`, `create_decimal_from_float`,
`Etiny`, `Etop`, `__enter__`/`__exit__`, plus `getcontext`, `setcontext`,
`localcontext`, `DefaultContext`, `BasicContext` and `ExtendedContext`.

The context is a real object with identity: `getcontext()` returns the same
object across `setcontext`, so a module-level `ctx = getcontext()` keeps
working after a `localcontext` block exits.

### What is not implemented, and why

These raise `NotImplementedError` naming themselves. None of them returns a
wrong answer, and none is a stub that silently imports:

| Not implemented | Why |
| --- | --- |
| `exp`, `ln`, `log10`, `sqrt`, `power` with a non-integral exponent | Correct rounding needs arbitrary-precision intermediate products; the digit-string representation makes that impractical to do honestly |
| `fma` | Depends on the above |
| `logical_and`, `logical_or`, `logical_xor`, `logical_invert` | Operate on the coefficient as a bit pattern, which a digit string does not expose |
| `next_plus`, `next_minus`, `next_toward` | Need the full `Etiny`/`Etop` neighbourhood, including subnormal stepping |
| `rotate`, `shift`, `scaleb`, `logb` | Coefficient bit patterns and exponent arithmetic outside the implemented range |
| Format presentations beyond `f`, `e`, `g`, `%` | `n`, `s` and the `z`/`#`/`,` combinations are not covered |

`**` with an integral exponent is implemented and exact: the exact power is
built by repeated squaring and rounded once, so `Decimal("1.1") ** 3` is one
rounding, not three. A result wider than 20,000 digits raises
`NotImplementedError` rather than spending unbounded time and memory.

One honest limitation is inherited from the tier rather than chosen:
`as_integer_ratio`, `__int__` and `__float__` must raise `OverflowError` for
values whose numerator or denominator does not fit 64 bits, because this
tier's `int` cannot hold them. CPython returns the value. That is why 340 lines
of the arithmetic sweep below differ from CPython, and every one of those
differences is an `OverflowError` where CPython returns a number - there are no
wrong values among them.

### Verification

Two differential harnesses compare against the CPython 3.14.7 sidecar.

`tools/gen/decdiff.py` runs 3,486 cases: hand-written tables for construction,
arithmetic, powers, precision, all eight rounding modes, `quantize`,
comparison, `str`/`repr`, format specifiers, the special values, exceptions,
contexts, predicates, conversions, unary operations, `normalize` and the
integral methods, followed by a seeded sweep of 12 kinds over 250 random operand
pairs (seed 20261207) covering add, sub, mul, div, negative powers, `quantize`,
`compare_total`, `compare_total_mag`, `adjusted`, `as_tuple`,
`to_integral_exact` and `format`. Result: 0 differences.

Three further sweeps were run while the implementation was being driven, all
with fixed seeds so a failure reproduces: 6,000 arithmetic cases (0
differences), 7,000 cases of which 6,660 were identical and 340 were the
honest `OverflowError`s above, and 4,800 mixed cases (0 differences). A second
independent seed (424242, 500 rounds, 6,000 cases) also gave 0 differences.

`crates/nyx_runtime/tests/cases/decimal_module.nyx` is the readable subset kept
in the corpus: 92 lines of output, byte-identical to the output of the
CPython 3.14.7 sidecar.

### Defects found and fixed along the way

The differential harness is the reason this list exists; every entry was a
concrete mismatch, not a guess.

- A NaN payload lost its last digit, because `_make` re-stripped a coefficient
  that was already canonical. `_make` now skips stripping when the exponent is
  the NaN marker.
- `Decimal(0.1)` raised `OverflowError`; the exponent expansion is now built
  with `_mul_digits` instead of `5 ** k`.
- `as_integer_ratio` did not reduce, and returned `(0, 0)` for zero.
- Tuple construction with a third element other than `F`, `n` or `N` reported
  the wrong message and the wrong exception.
- `_syntax_error` returned a NaN but five call sites wrote `raise` on it, so an
  untrapped conversion failure raised a `Decimal` instead of producing `NaN`.
  The helper is now a method that reports the signal and takes on the NaN, as
  CPython does.
- `number_class` reported `+Normal` for subnormals.
- `fractional_digits` was implemented although CPython has no such attribute.
- `__neg__`, `__pos__` and `__abs__` did not follow CPython's zero-sign rules.
- `normalize` did not pass infinities and quiet NaNs through.
- `to_integral_value` and `to_integral_exact` went through `quantize`, which
  applied the context `prec` limit and could raise `IndexError`.
- `Context` defined `__eq__` and `__hash__`, which CPython does not, so two
  equal-valued contexts compared equal here.
- `Context.__repr__` printed signals in alphabetical order rather than
  libmpdec's numbering.
- `compare_total` did not order NaN payloads by `(length, digits)` and did not
  reverse the exponent comparison for negative numbers.
- `_power_integer` rounded an intermediate and then rounded again;
  `_power_reciprocal` divided by an already-rounded power.
- Zero raised to a negative power signalled `DivisionByZero` and returned a
  positive infinity; CPython returns the infinity with the correct sign and
  signals nothing.
- `_round_to_digits` padded zeros onto a zero coefficient, so
  `format(Decimal("0E7"), ".1E")` reported `0.0E+5` instead of `0.0E+8`.
- `_to_int_checked` silently saturated instead of raising
  `OverflowError: Python int too large to convert to C ssize_t`.

### A `str` defect the decimal work exposed

`as_tuple` returns a tuple subclass with named fields, and its `repr` came out
as a plain tuple. The cause was not in `decimal`: `str()` on a subclass of
`list`, `tuple`, `dict` or `int` ignored an overridden `__repr__`, because
`print_str` read the base value's `__str__` rather than the class's
`__repr__`. CPython's `object.__str__` is literally `repr(self)`, and only
`str`, `bytes` and `bytearray` define a `__str__` of their own, so
`str(x) == repr(x)` for every class that never defines `__str__`. `print_str`
now follows that rule, with two exceptions: a class implemented in Rust
(`uuid.UUID`, `re.Match`) supplies its own `__str__`, and a subclass of `str`,
`bytes` or `bytearray` - `email`'s `Terminal` is one - keeps the base's
rendering.

While fixing that, a second and separate gap was confirmed but not closed:
`SomeClass.__mro__` lists only the Python classes and omits the built-in base,
so `class L(list)` reports `[L, object]` where CPython reports
`[L, list, object]`. Nothing in `decimal` depends on it.

### Corpus additions

| Behaviour | Fixture |
| --- | --- |
| Construction, exact arithmetic, sign, comparison, all eight rounding modes, | `decimal_module.nyx` |
| formatting, conversions, contexts flags and traps, `create_decimal` | |
| `str()` following an overridden `__repr__` for container and numeric bases | `str_repr.nyx` |

### html, token and keyword (session 10)

- `html.escape`/`unescape` now match CPython including longest-prefix entity
  matching, the Windows-1252 remap, and the numeric-reference rules.
- `html.entities` ships the full WHATWG html5 table (2,231 entries) plus the
  HTML 4 `name2codepoint`, `codepoint2name`, `entitydefs` (252 each), all
  regenerated by `tools/gen/html_entities.py`.
- `token` exposes the terminal/non-terminal split, the name table, the exact
  operator spellings and the classifiers.
- `keyword` mirrors the lexer's hard and soft keyword lists.
- `tools/gen/htmldiff.py` diffs every table entry and numeric rule against
  CPython 3.14.7: 3,380 cases, 0 differences.

| Behaviour | Fixture |
| --- | --- |
| html escape/unescape and the entity tables | `html_module.nyx` |
| token numbers, name table and classifiers | `token_module.nyx` |
| keyword lists and predicates | `keyword_module.nyx` |

### textwrap (session 11)

- `textwrap` was rewritten around a real `TextWrapper`: `wrap`, `fill`,
  `shorten`, `dedent`, `indent` and every option (`initial_indent`,
  `subsequent_indent`, `expand_tabs`, `tabsize`, `replace_whitespace`,
  `fix_sentence_endings`, `break_long_words`, `drop_whitespace`,
  `break_on_hyphens`, `max_lines`, `placeholder`) now share one engine.
- `shorten` truncates by whole words through `TextWrapper(max_lines=1)`
  instead of by characters, so `shorten("hello world this is a test", 15)`
  is `'hello [...]'`, not `'hello wor [...]'`. A placeholder too large for
  the width raises `ValueError`, as in CPython.
- Word splitting mirrors `wordsep_re`: whitespace runs, hyphenated words
  (`goof-ball` -> `goof-`, `ball`) and word-wrapping em dashes; with
  `break_on_hyphens=False` a hyphenated word stays whole.
- `_fix_sentence_endings` uses CPython's `[a-z][.?!]["']?\Z` rule.
- `tools/gen/textwrapdiff.py` compares 45 cases against CPython 3.14.7:
  0 differences.

| Behaviour | Fixture |
| --- | --- |
| shorten by words, wrap/fill options, dedent, indent, TextWrapper | `textwrap_module.nyx` |

## Session 15 — binary interop at CPython 3.14.7 parity

`crates/nyx_runtime/src/binary.rs` is the shared engine for `binascii`, `base64`
and `struct`; the reference suites live in `tools/gen/{binasciidiff,
base64diff,structdiff}.py` and are run against `nyxo.exe run`.

- `hexlify`/`b2a_hex` support the CPython 3.11+ `sep` and `bytes_per_sep`
  arguments. A positive count groups from the left, a negative count groups
  from the right, `0` disables grouping, and a magnitude at least the data
  length inserts nothing. A separator of any length other than one raises
  `ValueError: sep must be length 1.`.
- `b2a_base64` returns one line plus the optional newline. The 76-column wrap
  belongs to `base64.encodebytes` alone.
- `crc32(data, value)` continues a running checksum with the seed masked to 32
  bits, so `-1` behaves as `0xffffffff`.
- The encoders (`hexlify`, `b2a_base64`, `b2a_qp`, `b2a_uu`, `crc32`,
  `crc_hqx`) reject a `str` with `TypeError: a bytes-like object is required, not
  'str'`, because CPython parses them with `y#`. The decoders keep accepting an
  ASCII string and raise `ValueError: string argument should contain only ASCII
  characters` for a non-ASCII one.
- `struct` half floats use all 52 mantissa bits and round-to-nearest-even for
  normals and subnormals. A value at or above 65520 raises
  `struct.error: float too large to pack with e format`; the `f` format raises the
  same way when the value narrows to infinity.
- `base64`'s `bytearray` fallback is module-private (`_bytearray`), so
  `dir(base64)` matches CPython; the non-CPython `urlsafe_b32encode` alias was
  removed from the module dictionary.
- A synthetic exception class owned by a module (`binascii.Error`, `struct.error`,
  `re.error`) reports the leaf name from `__name__`/`__qualname__` and its prefix
  from `__module__`. A real nested class keeps its full qualname.

Recorded deviation: `Value::Int` is `i64`, so `struct` cannot pack a `Q`, `N` or
`P` value above `i64::MAX`; `struct.pack('>Q', 2**63)` raises `OverflowError`
rather than silently truncating. Every other probe in the three suites matches
CPython 3.14.7.
