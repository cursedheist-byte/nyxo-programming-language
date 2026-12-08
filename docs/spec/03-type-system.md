# 03 — Type system and program analysis

> **Status:** Phase 0 draft. Normative for the Phase 4 type system and optimizer.
> **One-sentence rule:** NYXO's type system exists to make optimization provable and development clearer; it never turns Python's optional annotations into a runtime requirement unless the programmer explicitly asks for strict checking.

## 1. Why a gradual type system

Python annotations are primarily metadata. At runtime, a function annotated `def f(x: int)` accepts a string; nothing enforces the annotation. A compiler that trusts annotations for unboxing would silently change behavior. A compiler that ignores them leaves performance on the table.

NYXO resolves this with **gradual, flow-sensitive analysis plus guards**:

- It infers types wherever semantics permit.
- It uses annotations as *hints* that still require a guard or a proven call-site contract.
- It specializes on exact built-in types and class versions, not on nominal subclass assumptions.
- When a proof is impossible, it emits generic code. When a proof is probabilistic, it emits a guard and a deoptimization path.

The static checker (`nyxo check`) reports inconsistencies for humans. It is diagnostic only; it does not change runtime behavior. `nyxo check --strict` may fail a CI build, but the binary still runs Python semantics unless compiled with an explicitly documented strict mode (not part of v1.0).

## 2. Type language

### 2.1 Source-level types

NYXO accepts Python 3.13's annotation syntax and runtime typing objects, including `list[int]`, `int | None`, `Callable[[int], str]`, `Literal`, `Annotated`, `TypedDict`, `Protocol`, `Final`, `ClassVar`, `TypeVar`, PEP 695 generic parameters and `type` aliases. Runtime annotation evaluation follows Python 3.13: eagerly at definition time unless `from __future__ import annotations` is active. Forward references are resolved using the defining module's namespace.

Static analysis additionally recognizes `typing.TypeGuard`/`TypeIs` for narrowing. It does not require a third-party type checker and does not execute arbitrary annotation expressions at compile time.

### 2.2 Internal type lattice

```text
              Dynamic (gradual top; no information)
                 /        |         \
        concrete types   unions   Unknown (analysis gap)
                 \        |         /
                     Never (bottom)
```

| Type | Meaning and notes |
|---|---|
| `Dynamic` | Python-visible value of unknown type; all operations fall back to generic runtime dispatch |
| `Unknown` | Compiler analysis gap; treated conservatively, not exposed to users |
| `Never` | No value reaches this point (unreachable, always raises) |
| `NoneType` | The singleton `None` |
| `bool` | Exact `bool`; subtype of `int` in Python, but distinct representation |
| `int` | Arbitrary-precision integer; representation refinements below |
| `float` | IEEE-754 binary64 |
| `complex` | Two binary64 values |
| `str` | Unicode code points |
| `bytes`, `bytearray`, `memoryview` | Byte-oriented built-ins |
| `list[T]`, `dict[K, V]`, `set[T]`, `frozenset[T]` | Mutable/immutable containers; precise element types when known |
| `tuple[...]` | Fixed-length heterogeneous or homogeneous tuple |
| `Callable[P, R]`, class objects, instances | Function and object types |
| `Union[T1, ..., Tn]` | Normalized, deduplicated, with `bool`/`int` subtyping |
| `Literal[...]` | Exact constant values, used for narrowing and constant dispatch |
| `Annotated[T, ...]` | Metadata-carrying type; metadata does not affect optimization |
| `TypeVar`, `ParamSpec`, generic aliases | Static only; erased in optimized code |

`bool` is a subtype of `int` for source compatibility, but specialization MUST distinguish exact `bool` from exact `int`: `True + 1` is `2`, while a user subclass of `int` may override `__add__` and must not be unboxed.

### 2.3 Representation types

The optimizer refines source types into representations. These are internal; they must be observationally invisible.

| Representation | When used | Constraints |
|---|---|---|
| `i64` / `u64` | Integer values proven to fit, including loop counters and small literals | Checked arithmetic; overflow promotes to boxed `int` and continues with Python semantics |
| `BigInt` | Arbitrary-precision values | Full Python integer behavior; no wraparound |
| `f64` | Any Python `float` (and `complex` components) | No fast-math, no reassociation that changes NaN/rounding/exception behavior |
| `bool` | Exact `bool` | Distinct from `i64`; operations follow Python truth/integer rules |
| `str` | Exact `str` | Code-point indexing, Unicode semantics; representation is runtime-private |
| `list_shape(T, len?)` | Exact built-in list with known element type and, optionally, length | Guards on type and length; mutation invalidates or guards |
| `dict_shape(K, V)` | Exact built-in dict | Insertion-order semantics; guards on class version and mutation where needed |
| `tuple_shape(...)` | Exact tuple with known arity | Immutable; element specialization safe under exact-type checks |
| `instance_shape(C, layout)` | Instances of a known class with a stable layout | Only when the class and its descriptor/attribute behavior are proven stable; class version guard required |
| `Value` | Fallback 16-byte tagged runtime value | Always correct; used at generic boundaries |

**Exact built-in rule:** specialization may unbox a built-in only when the runtime value is the exact built-in type (`type(x) is int`), not a subclass. The one exception is `bool`, which is handled explicitly. This is the difference between an optimization and a semantic bug: a subclass may override any dunder.

`float` and `complex` are never silently narrowed to 32-bit. A future explicit `float32` array type is a different type with its own semantics, not an optimization of Python `float`.

## 3. Inference

### 3.1 Local flow analysis

The compiler builds SSA for each function. Types flow through assignments, branches, loops, `try`/`except`/`finally`, pattern matching, comprehensions, and generator suspension points. Phis merge with unions; union size is capped (default 8 members) with widening to `Dynamic` to avoid analysis blowups.

Refinements applied on the true/false edge:

- `x is None`, `x is not None`;
- `isinstance(x, C)` and exact `type(x) is C`;
- truthiness (`x`, `not x`) for known types;
- `x == literal` for literal types when equality is side-effect-free;
- sequence length and membership for immutable tuples/literals;
- pattern matching captures and guards;
- exception-type narrowing inside `except`;
- user `TypeGuard`/`TypeIs` returns.

Refinement is discarded when the narrowed value could be mutated between the test and the use, or when `__eq__`/`__bool__`/`__instancecheck__` may execute user code. Built-in exact types have trusted, side-effect-free refinements.

### 3.2 Interprocedural inference

| Context | What is proven |
|---|---|
| JIT, per function | Runtime type feedback plus local flow; speculative guards; deopt |
| AOT, whole program | Types inferred across statically known call edges and module globals; dynamic imports/monkeypatching force guarded or generic paths |
| AOT, library boundary | Annotations are not trusted; guards or generic dispatch |
| Recursive functions | Fixpoint with widening; exact recursion depth is not relevant to types |

Functions with `*args`, `**kwargs`, `exec`, `eval`, `globals()` mutation, dynamic attribute access, metaclass magic, or unknown decorators degrade to conservative analysis. That is expected; it is not a diagnostic by default. `@speed` may report that a requested specialization was unavailable.

### 3.3 Annotations versus enforcement

An annotation can justify a specialization only if one of the following holds:

1. **Proven call sites.** The function is internal, not exported/dynamic, and every observed call passes the annotated type; the compiled function still guards at dynamic entry points.
2. **Runtime guard.** The optimized entry checks the type (and class version) before entering; failure deoptimizes or falls back.
3. **Explicit contract.** A future strict mode or a native-only API explicitly states that violations are errors. This is opt-in and changes semantics by design, so it cannot be the default.

Otherwise, the annotation is documentation. The static checker may prove that a call is wrong, but the runtime still accepts it.

## 4. Guards and invalidation

Specialization depends on facts that can change while the program runs. NYXO guards the facts, not just the value:

| Guard | Invalidated by |
|---|---|
| Exact value type tag | Value replacement at the same program point (covered by SSA); no global invalidation |
| Class version | Adding/removing/replacing methods or attributes, changing bases, `__slots__`, or the metaclass |
| Attribute version | Instance dict mutations when shape specialization assumes a layout |
| Module/global version | Rebinding a global, `globals()` mutation, `exec`, import hooks |
| Function identity/defaults | Reassignment of the callable, changes to `__defaults__`/`__code__` |
| Container length/shape | Mutation; length guards are checked at use sites |
| Dunder implementation | Descriptor or special-method replacement; covered by class version |
| Hash/equality behavior | Class version plus exact-type checks |
| Exception type set | Code edits/class mutation; guard where folding depends on it |

Guard failure triggers **deoptimization**: execution transfers to the generic version at a safepoint, with the same live values and side-effect state. Deopt MUST NOT:

- repeat an observable side effect;
- skip a side effect;
- change the exception that reaches the program;
- expose uninitialized or duplicated references.

Code can also be invalidated wholesale when a class or global version changes. Invalidation is conservative: it may cost performance, but it may not cost correctness. The invalidation machinery is tested with monkeypatching, dynamic class mutation, `__getattr__`, metaclass changes, and module reloads.

## 5. Effects and purity

Each callable carries an effect summary:

```text
Effects = read(local | heap | global | env)
        + write(local | heap | global | io | env)
        + alloc
        + raise(exception-set)
        + io(network | filesystem | display | database | gpu)
        + block(lock | io | sleep | unknown)
        + nondet(random | time | pid | hash-seed)
        + escape(argument indices)
        + unknown
```

Rules:

- Built-ins have curated effect summaries. Unknown Python callables default to `unknown`, which is treated as "may do anything."
- Effect inference walks the call graph. Recursion uses fixpoints.
- `@parallel` requires a **race-free** function: no writes to shared mutable state, no I/O, no nondeterminism, no `global`/`nonlocal` mutation, and only calls that are themselves race-free or explicitly isolated. Raising deterministic exceptions is permitted; results are collected and raised after the parallel operation.
- `@speed` does not relax effects. It requests more optimization within the same semantics.
- Constant folding is allowed only for operations with no user-observable effects and only when exceptions would not change the program's behavior. Folding `1/0` to an exception is allowed; reordering it across I/O is not.

Effects are also used to warn about blocking calls inside `async def` (for example, synchronous file I/O or `time.sleep`). The warning is advisory in v1.0; a future strict async checker may make it an error.

## 6. Escape, ownership, and allocation

NYXO uses reference counting as the semantic default (see [04 — Runtime and memory](04-runtime-and-memory.md)). The optimizer may remove or defer reference-count operations only when it proves that the object cannot be observed by:

- a finalizer (`__del__`),
- a weak reference,
- a reflected reference (`id`, `gc`, `sys.getrefcount`, frame inspection),
- an escape to another thread or a native callback.

Objects proven non-escaping may be stack-allocated, scalar-replaced, or freed by scope. If any observation escapes the proof, the object is heap-allocated with normal semantics. `@speed` reports allocation optimizations that were not applied and why, when `--report=optimizations` is enabled.

## 7. Strictness and diagnostics

`nyxo check` runs the static checker with these levels:

| Level | Behavior |
|---|---|
| `off` | No type diagnostics |
| `warn` (default) | Report probable type errors as warnings; exit 0 unless `--warnings-as-errors` |
| `strict` | Report the same set as errors; intended for CI on code that opts in |

Diagnostics include the inferred type, the conflicting annotation, the call path, and a fix-it. `Dynamic` is not an error; it is a coverage gap. A future `--report=coverage` will report untyped regions.

## 8. Numeric semantics that specialization must preserve

| Case | Required result |
|---|---|
| Integer overflow | Promote to arbitrary precision; never wrap |
| `bool` arithmetic | `True + True == 2`; `True` prints as `True`, not `1` |
| `/` | Always true division returning `float`; `ZeroDivisionError` for zero |
| `//` / `%` | Floor division and modulo with Python's sign rules; `divmod` consistency |
| `0 ** -1` | `ZeroDivisionError`; `0.0 ** -1` also raises |
| Large int to float | `OverflowError` when not representable; no infinity substitution |
| Float printing | Shortest string that round-trips; `-0.0`, `inf`, `nan` formats match Python |
| NaN comparisons | All ordered comparisons false, `!=` true, except identity semantics |
| Complex | Real/imag floats; comparisons other than equality raise `TypeError` |
| Subclasses | User-defined numeric subclasses are never unboxed; dunder methods run |
| Decimal/Fraction | Not converted to float; generic object operations |

## 9. Soundness policy

The optimizer is allowed to miss an optimization. It is not allowed to be wrong.

1. Every transformation is documented with its preconditions and tested for semantic equivalence.
2. Analysis code has no `unsafe` access to Python objects; it operates on compiler IR.
3. Guard elaboration is verified by a differential suite with optimization on/off.
4. A miscompilation is a P0 bug and a release blocker, even if the benchmark is excellent.
5. No undefined behavior is introduced for invalid user annotations.
6. `unsafe` Rust in the runtime is isolated, audited, and covered by Miri or equivalent where feasible.

## 10. Phase 4 acceptance criteria

1. Type inference handles the C0 core corpus with no compiler crashes; untypable constructs degrade to `Dynamic`.
2. Exact-type and class-version guards deoptimize correctly under monkeypatching tests.
3. Optimized vs unoptimized differential suite: zero semantic differences.
4. Three canonical numeric kernels show measured speedups over Tier 1, reported with hardware and variance.
5. Overflow, NaN, floor-division, subclass, and descriptor tests pass in specialized and generic paths.
6. `@speed` produces an optimization report; unavailable requests are warnings, not silent no-ops.
7. Escape analysis never removes a refcount that a finalizer/weakref test can observe.

