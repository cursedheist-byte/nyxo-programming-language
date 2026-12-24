# SESSION 16 — Arbitrary-Precision Integers

Status: in progress (bigint core committed; datetime timedelta rewrite finished in the current session).

Status legend: **done**, **in progress**, **blocked**, **known limitation**.

---

## Phase 0 — Architecture audit

### Current representation

Integers are a single payload variant on `Value` (`crates/nyx_runtime/src/value.rs:920`):

```rust
#[derive(Clone)]
pub enum Value {
    ...
    Int(i64),
    ...
    Range(i64, i64, i64),
```

`Value` is a plain `enum` with a hand-written `Clone`; it is not `Copy`, and it
is passed by `&Value` everywhere. `Range` carries three `i64` too, because
CPython's `range` stores its arguments as Python `int` objects and its
`__len__` result is an `int`.

The **front end** has the same limit one layer earlier
(`crates/nyx_frontend/src/ast.rs:117`): `ExprKind::Int(i64)`. The parser
(`parser.rs:3254`, `:3310`) produces it through `i64::from_str_radix` /
`str::parse::<i64>`, and a value that does not fit reports compile error
`NYX1207 "integer literal is outside the supported range"`. So a large literal
never reaches the runtime at all; it is a **compile-time** rejection.

### Where integers enter, move and leave

**Enter (construction)**

| Path | Location | Bound today |
| --- | --- | --- |
| Decimal literal | `parser.rs:3310` `parse::<i64>` | `NYX1207` outside `i64` |
| `0x` / `0o` / `0b` literal | `parser.rs:3254` `from_str_radix` | `NYX1207` outside `i64` |
| AST → runtime constant | `astbridge.rs:772` `ExprKind::Int(v) => Value::Int(*v)` | inherits |
| `int(x)` | `builtins.rs:1338` `construct`/`seed` | `i64` |
| `int(s, base)` | `builtins.rs:8300` `parse_int_text` → `i64` | silently saturates |
| `float → int` | `interp.rs:8281` `float_to_int` | `OverflowError` outside `i64` |
| `bool → int` | `Value::Bool(b) => Value::Int(b as i64)` | exact |
| `int.from_bytes` | `builtins.rs:778` bound builtin | accumulates into `i64`, wraps |
| indexing results | `interp.rs` `index_get`… | `as i64` |
| `len()` | many | `usize` → `i64`, fine |
| arithmetic | `interp.rs:9448` `numeric`, `:7761` bitwise, `:7230` unary | `checked_*` → `OverflowError` |

**Move (arithmetic / comparison / hashing)**

| Operation | Location | Today |
| --- | --- | --- |
| `+ - *` | `numeric` `checked_add/sub/mul` | `OverflowError` |
| `/` | `numeric` `a as f64 / b as f64` | float; fine (It's f64 either way) |
| `// %` | `numeric` widen to `i128`, then `i64::try_from` | `OverflowError` on `MIN // -1` |
| `**` | `numeric` `checked_pow`, `b > u32::MAX` errors | `OverflowError` |
| `~ - +` | `eval_unary` `checked_neg`, `!i` | `OverflowError` on `-MIN` |
| `& \| ^ << >>` | `binop` `wrapping_shl`, `>> b>=64` | **silently wraps / truncates** |
| compare | `cmp_values` `interp.rs:9427` | exact within `i64` |
| equality | `value.rs:1310` … | exact within `i64` |
| `hash` | `value.rs:191` `Value::Int(i) => *i` | `i64`; CPython's is mod `2**61-1` |
| repr / str | `value.rs:1477` `i.to_string()` | exact |
| `bin`/`oct`/`hex`/`format` | `builtins.rs` | `i64` |
| `struct` `q/Q/i/I/...` | `binary.rs` | field-range validated *after* the `i64` limit |
| `to_bytes` | `builtins.rs:5444` | two's complement over `i128` |

### Measured dependency counts

510 `i64` references and 608 `Value::Int` references across 15 files.
Of the `Value::Int` references, **322 destructure the payload into a local
binding**, 65 are literal constructions, and 24 are bare variant tests
(`Value::Int(_)`). By file, destructures concentrate in:

```
100  datetime_mod.rs      62  interp.rs        49  builtins.rs
 25  stdlib.rs            20  re.rs            18  crypto.rs
 13  value.rs             12  files.rs         11  modules.rs
  4  reduce.rs             3  binary.rs         2  directives.rs
  2  astbridge.rs          1  json.rs
```

`crates/nyx_frontend`: 8 `ExprKind::Int` sites.

### Classification

**(1) Must become arbitrary precision.** Literal parsing, `int()`,
`int(str, base)`, `int.from_bytes`, `+ - * // % ** ~ & | ^ << >>`,
comparison, equality, hashing, `repr`/`str`, `bin`/`oct`/`hex`/`format`,
`bit_length`/`bit_count`/`to_bytes`, `divmod`/`pow`/`abs`, `math` functions
that accept `int` and return `int`, `struct` *source* values, `range`
arguments, and every container index/slice derived from a Python `int`.

**(2) Legitimately bounded — convert explicitly, never wrap.** Sequence
index → `usize` (raise `IndexError` outside), slice bounds (clamp, as CPython
does), `len()` result (`Py_ssize_t`; `OverflowError` for a container longer
than `isize::MAX`, unreachable in practice), allocation sizes (`MemoryError`
guards), `to_bytes`/`int.from_bytes` lengths, `chr()` range, shift counts
(`<<` count bounded by available memory → `MemoryError`/`OverflowError`),
`struct` destination field ranges (**must keep rejecting**), regex lengths,
`time`/`datetime` fields.

**(3) Floating-point boundary.** `float(int)` (may raise `OverflowError` for
values beyond `f64` on *some* paths — CPython returns `inf` for
`float(10**400)`, so this must be **`inf`, not an error**), `/`, comparison
`int` vs `float` (must compare *exactly*, not through `f64`; CPython pins a
correctly-rounded algorithm), `**` with a float operand, `round()`, `math.*`.

**(4) Python exception on overflow at the destination.** `struct` field
ranges, `chr()` (`ValueError`), `to_bytes` (`OverflowError`), sequence index
(`IndexError`), slice step zero (`ValueError`), shift count negative
(`ValueError: negative shift count`), `int()` of a huge float string,
`sys.setrecursionlimit` etc.

Two behaviours differ from Rust today and are **bugs**, not limits:

- `<<` with `b >= 64` returns `0`, and `>>` with `b >= 64` returns `0`/`-1`;
  in CPython they are exact results (`1 << 100` is a real number).
- `int(s, base)` saturates via `i64`, so a long digit string silently yields
  the wrong number instead of the exact one.

---

## Phase 1 — Dependency choice

**Decision: `num-bigint 0.4.8`**, plus its three pure-Rust transitive crates
(`num-integer 0.1.47`, `num-traits 0.2.19`, `autocfg 1.5.2`).

Evidence gathered before committing to it:

- The workspace has **zero** external dependencies today (three member crates
  only), so this is the first one and has to be justified.
- The offline registry cache was **empty** (0 `.crate` files), but the network
  works: `cargo fetch` resolved and downloaded the four crates, and a scratch
  program that does `BigInt::from_str(...) * &a` **built and ran offline**
  (`cargo run --offline`) printing
  `15241578753238836750495351562536198787501905199875019052100`. So the
  dependency is genuinely available offline once fetched, not aspirational.
- Licences are `MIT OR Apache-2.0` on all four, compatible with this project's
  `MIT` `LICENSE`.
- `docs/spec/05-compiler-pipeline.md:69` permits "vetted ecosystem crates" when
  a license/security reason is recorded in the PR; this file is that record.
- Pure Rust, no `cc`/`bindgen`/network/`unsafe` build step, so the
  ubuntu/windows/macos CI matrix needs nothing beyond `cargo build`.

Rejected: `rug` (GMP, needs a C toolchain), `malachite` (large, slower to
build, heavier dependency tree), `ibig`, `dashu` (mature but less widespread
than `num-bigint`, more crates to audit), and a hand-written bignum (the task
explicitly prefers a mature implementation; a from-scratch limb bignum would
be a much larger correctness risk for `// % ** <<` semantics than vendoring
four audited crates).

`Value` size: `BigInt` is **32 bytes** (so does `Option<BigInt>`), versus 8 for
`i64`. That is why the representation below keeps small integers inline.

---

## Phase 2 — Representation

**Hybrid small/large, normalised so both variants never describe the same
number.**

```rust
Int(i64),      // every value that fits i64, including i64::MIN/MAX
Big(BigInt),   // only values outside i64
```

Invariant: a `Big` is **always** outside `[i64::MIN, i64::MAX]`; a value that
fits is stored as `Int`. A single normalising constructor enforces it:

```rust
fn int_value(n: BigInt) -> Value   // collapses to Int when it fits
```

Why this over `Int(BigInt)`:

- `Value` keeps its 8-byte inline integer; every existing small-int operation
  stays allocation-free and the ~510 `i64` call sites that read payloads keep
  reading an `i64`.
- Destructuring sites have to be *visited deliberately* (the compiler finds
  them), which is exactly the audit the task demands — no silent truncation.
- All 19 existing differential suites keep their current exact output by
  construction, because nothing that fits `i64` changes representation or
  path.

Cost: every unmatched `Value::Big` needs an arm. That is the work, and it is
visible rather than hidden behind a 32-byte payload.

`Range` keeps `Value::Range(i64, i64, i64)` (CPython stores ints there, but a
`range` argument beyond `i64` is a separate, large surface). See Known
limitations.

---

## Phases 3–9 — work plan (see `SESSION_16_LOG.md` for results)

3. Parsing/construction: frontend `ExprKind::Int` → a wide literal type; the
   runtime `int()`, `int(str, base)`, `int.from_bytes`.
4. Arithmetic/operator semantics in `numeric`, bitwise and `eval_unary`.
5. Integer methods: `bit_length`, `bit_count`, `to_bytes`,
   `as_integer_ratio`, `__index__`, `__int__`, `__trunc__`.
6. Runtime integration: containers, slicing, `range`, truth, hashing, struct.
7. `struct` case 36, with field-range validation preserved.
8. Hashing/equality: CPython's modulus rule, not `num-bigint`'s `Hash`.
9. Pickle/serialisation: large positive, large negative, nested, round trip.

## Phase 10–13

10. `tools/gen/bigintdiff.py`, CPython-generated expectations, boundaries at
    `2**31`, `2**32`, `2**63`, `2**64`, `2**127`, `2**255` and negatives.
11. Performance measurement (small-int path must not regress) and the full
    existing suite battery.
12. Documentation: compatibility inventory, known limitations, logs.
13. Commits and push (fast-forward only).
