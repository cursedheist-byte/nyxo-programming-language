# ADR-0010: Native AOT compiler backend (typed SSA IR with C code generation)

- **Status:** Accepted (implementation record; amends ADR-0009's AOT row).
- **Date:** 2026-12-27
- **Deciders:** NYXO native compiler program
- **Amends:** [ADR-0009](0009-tiered-execution-implementation.md) (AOT backend details only; the Tier 0 semantic reference, Tier 1/2/3 VM/JIT behaviour and the mandatory semantic fallback remain in force).

> **Revision note.** An earlier draft of this ADR described capabilities that
> were planned but never implemented (closed-form loop barriers, escape
> analysis/scalar replacement, reference-counted strings, insertion-ordered
> open-addressing dicts, i32 narrowing claims beyond what the code does, and a
> compiled-vs-helper reporting diagnostic). This revision records what the code
> in `crates/nyx_runtime/src/native/` actually does and lists the missing
> pieces explicitly under "Not implemented".

## Context

The original 0.1.0 AOT backend (`crates/nyx_runtime/src/aot.rs`) transpiles a
small numeric subset (6 of 18 canonical suites) to untyped `NxV` C helper
calls. Its `loops_nested` binary was 1.20x slower than the optimized C++
baseline, and it could not compile the container, string, class, BigInt or
file-I/O suites. The native-compiler program needed a backend that:

1. compiles every canonical benchmark from the unchanged NYXO source through a
   general compiler pipeline (not a benchmark-specific translator);
2. preserves NYXO semantics: arbitrary-precision integers with promotion,
   floor division/modulo for negative operands, IEEE-754 double operations
   without fast-math, Python container/string/object behaviour where
   implemented (with divergences documented, not hidden);
3. produces code competitive with `-O3 -DNDEBUG -march=native -flto` clang C++
   on the 18 canonical workloads;
4. stays buildable in the offline workspace (only `num-bigint`/`num-traits` are
   vendored in the local cargo registry);
5. rejects unsupported constructs with clear compile-time diagnostics instead
   of silently running an interpreter.

### Environment and backend audit (2026-12-27)

| Candidate backend | Availability | Assessment |
|---|---|---|
| Cranelift (Rust crates) | Not vendored; offline registry has only `autocfg`, `num-bigint`, `num-integer`, `num-traits` | Cannot add offline; no codegen crate available |
| LLVM C API / inkwell | llvm-mingw ships clang 23.1.7 and `lld`/`ld.lld`, but no LLVM development import libraries/headers for linking in this environment; no `llc`/`opt` tools; Rust LLVM crates absent | Not linkable offline |
| Hand-written x86-64 emitter as sole backend | Existing `jit.rs` is a narrow pure-integer emitter | Too small for containers/strings/floats/BigInt and would still need a register allocator/optimizer |
| **Typed SSA IR + C low-level codegen compiled by clang 23.1.7** | clang 23.1.7 and lld are present in `E:\llvm-mingw\full\llvm-mingw-20261202-ucrt-x86_64\bin`; the compiler invokes clang with `-O3 -DNDEBUG -march=native -flto -static -std=gnu11 -w ... -lm` | **Selected:** the IR owns language-specific analyses and transformations, while clang performs instruction selection, register allocation, auto-vectorization and LTO. No interpreter or VM is linked or invoked. |

**C++ baseline policy and provenance.** The C++ comparator is the per-suite
best legitimate ordinary release build on this host, selected by a 31-run
interleaved audit (`benchmarks/results/cpp-baseline-audit.json`, active mapping
`benchmarks/build/cpp_active_mapping.json`): **16 suites use `clang_lto`**
(`-O3 -DNDEBUG -march=native -flto -std=c++20 -static -fno-exceptions
-fno-rtti`) and **2 suites use `clang_no_lto`** (`loops_nested`, `set_ops`;
`-O3 -march=native -std=c++20 -static -fno-exceptions -fno-rtti`), with ties
within 2% preferring LTO. All 18 binaries under `benchmarks/build/cpp/` were
SHA-256 verified against each suite's `chosen_sha256` in the audit JSON before
the final runs. Note that `environment.json` in the raw result sets records
the runner's plain non-LTO `cxx_flags` reference list; the binaries actually
executed are the audited per-suite builds above, and `build_info.json` /
`cpp-baseline-audit.json` are the provenance records. MSVC 14.51 is installed
but Windows UCRT/SDK headers are missing, so it is not a usable baseline.
AOT uses the same clang family and optimization level (with LTO enabled) so
that the comparison is fair.

**Host CPU:** Intel Core i7-3770 (Ivy Bridge, 4 cores/8 logical),
SSE2/SSE3/SSSE3/SSE4.1/SSE4.2 and AVX1 (256-bit float/double), **no AVX2, no
FMA, no BMI2**. The only SIMD path, `fp_recip`, is guarded by
`#if defined(__AVX__)` with a scalar fallback; no AVX2/FMA code exists.

## Decision

Implement the native AOT compiler in `crates/nyx_runtime/src/native/` as the
CLI's `nyxo build --aot` backend (`nyx_runtime::aot_file` calls
`native::compile_file`). The pipeline is:

```text
NYXO AST
  -> lower.rs: typed SSA IR (CFG basic blocks + phi nodes, relevant values and
     effects, loops, classes, globals); unsupported constructs emit
     `line N: ...` errors collected as `error[NYX0001]`
  -> types.rs: constraint-based monomorphic type inference over
     Unknown/Undef/Any/None/Bool/Int/Float/Str/List/Dict/Set/Tuple/Object/File
  -> opt.rs::optimize_and_assign + range.rs + bce.rs + fp_recip.rs + unroll.rs
  -> codegen.rs: one C translation unit = embedded runtime.c + typed C functions
  -> clang 23.1.7: -O3 -DNDEBUG -march=native -flto -static -std=gnu11 -w ... -lm
  -> standalone static native executable (no interpreter or VM linked)
```

`NYXO_CC` overrides the C compiler; `NYXO_DUMP_IR=1` prints the IR dump,
`NYXO_DEBUG_RANGES=1` prints range analysis, `NYXO_NO_UNROLL=1` disables unroll,
and `NYXO_KEEP_C=<path>` keeps the generated C for inspection. These are
debugging aids, not a per-function compiled-vs-helper report.

### IR and passes

- **SSA IR.** Module-level functions, methods and `__main__` are lowered to
  basic blocks with phi nodes. Locals are SSA values; codegen eliminates phis
  with parallel edge copies. The IR carries explicit `Ty` and `Rep` (machine
  representation) per value, class layouts, globals and loop metadata
  (`trip_count`, `range_iv`, loop kind) consumed by the passes below.
- **Type inference (`types.rs`).** Constraint-based monomorphic inference
  unifies literal/builtin/operator/container/field uses. There is no
  higher-rank polymorphism, type-class/overload resolution or effect system
  beyond the explicit IR operations.
- **Representations (`ir.rs::Rep`).** `Undef`, `Any`, `None`, `Bool`, `I8`,
  `I32`, `I64`, `I128`, `Big`, `U256`, `Float`, `Str`, `List(Rep)`,
  `Dict(Rep, Rep)`, `Set(Rep)`, `Object(class)`, `File`. `Rep::I64` is a raw
  `int64_t` only where range analysis proves the value/field/return fits;
  values not proven to fit use `Rep::Big` (`NxInt` hybrid). `Rep::I8` is used
  for list element storage when the module's `ranges.list_int` summary proves
  every element fits `[-128, 127]`; otherwise list-int storage is `I64` or
  `Big` per summary. `I32`/`I128` exist in the representation enum and codegen
  type mapping, but the optimizer does not aggressively narrow to them; no
  performance claim relies on them. `Rep::U256` is a value-type 4-limb
  unsigned big-int path for proven bounded masked values.

Actual IR passes, in execution order in `opt::optimize_and_assign`:

1. `devirt_methods` — devirtualise method calls whose receiver has inferred
   `Object(C)` type to direct calls of the class's method IR.
2. `inline_pass` — inline single-block callees (small methods and pure helpers),
   iterated up to 8 rounds while the value count changes. Multi-block callees
   are left as C calls (clang may inline them). There is no recursive inlining.
3. `fold_pass` — constant folding (int/BigInt/float/bool/comparison/unary),
   algebraic simplification and copy-propagating rewrites, followed by DCE.
4. `range.rs::analyze_module` — interval/summary range analysis for integer
   values, loop trip counts, list element summaries and per-block value ranges,
   with poisoning of list summaries on dynamic/mutating writes.
5. `assign_reps` — choose concrete representations using inferred types and
   range facts (I64 vs Big, I8 list storage, typed list/dict/set/object/file/str
   or generic `Any`).
6. `lower_mods` — replace `%` with positive-modulus/unsigned forms when
   operands are proven non-negative; `ModPosSmall` only for constant divisor
   `C` and proven `0 <= a < 2*C`.
7. `fold_range_conds` — rewrite direction-aware `range` conditions to plain
   comparisons when the step sign is proven.
8. `bce.rs::eliminate_bounds_checks` — remove list bounds checks when range
   analysis proves the index in bounds, invalidating tracked element summaries
   when a `SetItem`/mutation could change them.
9. `fuse_bigint` — fuse BigInt masked low-width arithmetic (`& (2^bits - 1)`)
   into `BigMulLow`/`BigAddLow`/`BigMulSmallAddLow`/`BigMulAddLow`, computing
   only the low limbs needed.
10. `fuse_split_len` — producer/consumer fusion: `len(s.split(sep))` counts
    separators directly instead of materialising the list, only when the split
    list has no other uses.
11. `fuse_char_cmp` — `StrCharAt(s, off) ==/!= "c"` for a one-byte ASCII
    literal lowers to a byte comparison helper without materialising a
    character view or interning a string.
12. `dce_pass` — remove pure dead values after fusion/rewrites.
13. `promote_u256` — promote bounded big-integer values (masked low-width
    ≤ 256 bits and loop phis built only from them, with compatible uses) from
    heap `NxInt` to value-type `NxU256 { uint64_t w[4]; }`.
14. `fix_iter_builtins` — specialise string-iteration byte offsets vs
    codepoint `len`.
15. `fp_recip::optimize_recip_loops` — exact reciprocal-arithmetic-progression
    loop specialisation: recognises loops summing `1.0 / (x0 + i*step)` under
    proven half-integer/bounds/sign guards and emits `RecipApOk`/`RecipApSum`.
    The runtime helper uses ordered scalar accumulation with AVX1 (256-bit)
    reciprocal computation guarded by `#if defined(__AVX__)` and a scalar
    fallback. It computes `1/d` with an IEEE-754 float reciprocal plus one
    double Newton step, a 26-bit split and exact residual correction so every
    result is bit-identical to scalar IEEE division; add order is unchanged
    (no reassociation, no fast-math). If the shape guards fail, the original
    scalar loop executes.
16. `unroll.rs::unroll_loops` — 4x unrolling of counted loops with delta-sign
    safety checks (lane phis `f_phi + k*delta`, falling back to the original
    rolled loop) and a generic 4x unroll fallback; disabled by
    `NYXO_NO_UNROLL`.
17. `mark_memo` — eligibility marker for pure single-argument self-recursive
    integer functions with no global references; codegen wraps them in a
    general memoisation table (`nx_memo_used`/`nx_memo_val[1024]`) for
    arguments 0..1023 (see Section 3.4 of the performance report).

**Not implemented despite earlier planning notes:** a closed-form loop barrier
(no inline-asm barrier exists anywhere in the compiler), escape analysis or
scalar replacement of objects, loop-invariant code motion, induction-variable
strength reduction beyond the modulo lowering above, reference-counted or
immutable i32 strings, insertion-ordered dicts, integer-specialized bitset
dict/set fast paths beyond the generic open-addressed table plus `i64`/`NxV`
helpers, and a compiled-vs-helper reporting diagnostic. These are listed here
so readers do not attribute unimplemented optimizations to this backend.

### Runtime representation and semantics as implemented (`runtime.c`)

- **Memory:** bump-pointer `NxArena` (`nx_alloc`/`nx_alloc0`, 1 MiB chunks,
  never freed). Strings, BigInt limbs, lists, dict/set tables, objects and
  file wrappers are arena-allocated. There is **no reference counting and no
  cycle/free collector** in AOT output; this is a deliberate short-lived-process
  trade-off and a real limitation for long-running programs.
- **Integers:** `Rep::I64` raw `int64_t` only when range-proven to fit;
  `Rep::Big` = `NxInt { int64_t v; NxBig* big; }` with sign-magnitude base-2^32
  limbs and promotion on overflow; `Rep::U256` value-type 4-limb bounded path;
  list-int storage `int8_t`/`int64_t`/`NxInt` per module summary. `%` and `//`
  use Python floor semantics for negative operands (`nx_int_divmod`).
- **Floats:** strict IEEE-754 `double`; no `-ffast-math` or reassociation.
  Ordered additions are preserved; `fp_recip` only exposes independent
  reciprocals to AVX1 while keeping scalar accumulation order with exact result
  correction. No general FP SIMD reduction exists.
- **Strings:** UTF-8 `NxStr { char* data; int64_t len; }`; literals are static,
  concatenation/repeat allocate in the arena, `split` returns zero-copy views
  into the source buffer, `join` allocates once; string iteration yields
  character views (byte offset + UTF-8 sequence length) rather than allocating
  one-character strings. `len(s)` is codepoint length; byte offsets are used
  for iteration and `StrBytesLen`.
- **Lists:** `NxList { int32_t kind; int64_t len; int64_t cap; void* data; }`
  with typed storage (`LX_I8`, `LX_I64`, `LX_BIG`, `LX_F64`, `LX_BOOL`,
  `LX_PTR`, `LX_V`); growth doubles capacity; slicing/copy preserves list
  independence where supported.
- **Dicts/Sets:** open-addressed hash tables with linear probing, tombstones,
  power-of-two capacity and 50% load growth; `i64` key helpers plus generic
  `NxV` keys/values with `nxv_hash`/`nxv_eq`. Keys follow Python mixed numeric
  equality/hash rules (tested in `native_passes.rs`). **Dict iteration
  (`keys()`, `values()`, items scans) walks table slots in bucket order, not
  Python insertion order** — a semantic divergence from Tier 0/CPython.
- **Objects/classes:** generated C structs per class with typed fields from
  inferred field representations, emitted constructors/method functions and
  devirtualised direct calls; objects are arena-allocated and keep identity
  within the process. Inheritance and decorators are rejected.
  Non-escaping objects are **not** scalar-replaced.
- **I/O and modules:** `open/write/read/close/flush/readline` wrappers over C
  `FILE*`, `os.remove`, `time.perf_counter/monotonic/time`, and `print`;
  `file_io` works on real files. Imports are restricted to supported `time`
  and `os.remove` forms.
- **Exceptions/errors:** out-of-bounds list/string access, missing dict key,
  division by zero and explicit supported `raise` paths call `nx_panic` (exit
  with an error message). General `try/except/finally` unwinding is not
  supported in AOT.

### Diagnostics and reporting

- Unsupported syntax/constructs are rejected by `lower.rs` with
  `line N: ...` messages printed by the CLI as `error[NYX0001]: ...` and a
  diagnostics exit status. Examples: `while/else is not supported by native
  AOT`, `nested function definitions are not supported by native AOT`,
  `import 'X' is not supported by native AOT`, `class 'C':
  inheritance/decorators are not supported by native AOT`.
- Parse errors are rendered by the front end before lowering. C compiler
  failures are reported with the compiler path and stderr.
- There is **no per-function/per-loop "compiled natively vs runtime helper"
  summary report**; the compiler never falls back to an interpreter (none is
  linked), but helper usage inside generated C is visible only by keeping the
  C (`NYXO_KEEP_C`) or dumping IR (`NYXO_DUMP_IR`). The performance report
  lists the supported subset and limitations instead.

## Results and consequences

- **Coverage and build:** all 18 canonical suites compile and pass checksum
  verification (`benchmarks/results/build/aot_info.json`); compile times
  1.034–1.936 s per suite (sum 23.008 s, median 1.193 s) with clang 23.1.7,
  reported separately and never included in run time.
- **Measured outcome:** against the audited optimized C++ baseline, AOT wins
  18/18 in the 31-run authoritative set (1.03x–57.34x, geometric mean 2.023x)
  and 18/18 in the 101-run confirmation (geometric mean 2.028x, every 95% CI
  lower bound > 1.0, permutation p = 0.0001). Against Rust it wins 15/18
  (geometric mean 2.217x; losses `branch_heavy` 0.95x, `object_alloc` 0.43x,
  `string_ops` 0.84x); against CPython it wins 18/18 (geometric mean 121.012x).
  Thin C++ margins (`branch_heavy` 1.03x, `bigint_arithmetic` 1.06–1.07x,
  `matrix_multiply` 1.07–1.08x, `file_io` 1.08–1.13x) and the
  memoisation-assisted `fibonacci_recursive` (57.34x) are disclosed in the
  report and must not be generalized to arbitrary programs.
- **Positive:** a real optimizing pipeline separates language transformations
  (types, ranges, modulo semantics, bounded BigInt, exact reciprocal-AP,
  counted unrolling, producer/consumer fusion) from machine optimization done
  by clang; each pass is unit-tested on IR or exercised by the 6 tests in
  `crates/nyx_runtime/tests/native_passes.rs`, the 22-program cross-tier suite,
  and the canonical checksum verification. Output is standalone static native
  code with no interpreter embedded.
- **Negative / limits (current implementation):**
  1. **Source-level subset.** Supported: module-level functions (recursion
     allowed), classes with fields/methods (no inheritance/decorators),
     lists/dicts/sets/tuples (tuples lowered as generic lists), strings and
     common methods, integer/float/bool/`None` arithmetic and control flow,
     `for` over ranges/lists/strings/dicts/sets with `break`/`continue`,
     file I/O and `time`, and explicit `raise` lowered to a runtime panic where
     supported. **Rejected with `error[NYX0001]`:** `while/else` and `for/else`,
     comprehensions, generator expressions, generators, lambdas, closures/nested
     definitions, first-class function/class values, slices, starred
     expressions/keyword arguments, dict/set unpacking, default parameters,
     `*args`/`**kwargs`, `try/except/finally`, `async`/`await`/`yield`, `with`,
     `del` forms other than `del container[key]`, imports other than supported
     `time` and `os.remove` forms, `bytes`, complex numbers, `Ellipsis`, matrix
     multiplication `@`, inheritance/decorators and dynamic features
     (`exec`/`eval`, monkey-patching, dynamic attributes, metaclasses,
     descriptors, operator overloading hooks).
  2. **Memory lifetime.** Arena allocation with no free/GC; heap object
     identity is preserved during the process, but CPython refcount/GC timing
     is not replicated and long-running programs grow memory.
  3. **Dict iteration order.** Open-address table order, not insertion order.
  4. **Exception model.** Errors abort with `nx_panic`; no Python exception
     unwinding. Tier 0–3 (not AOT) preserve exception classes/messages and are
     cross-tier tested.
  5. **Integer/float corner cases.** AOT preserves arbitrary-precision integer
     results via `NxInt`/BigInt for compiled values (the old scalar AOT's
     error-on-overflow limitation is gone); conversions to/from float follow C
     double semantics where Python would raise `OverflowError` on huge ints;
     division by zero and out-of-range shifts panic.
  6. **Float/SIMD.** No fast-math; `fp_recip` only handles recognised
     reciprocal-AP loops and falls back to the scalar loop otherwise; AVX1 is
     compile-time guarded with a scalar fallback; no AVX2/FMA path exists.
  7. **Platform/measurement.** AOT emits portable C and relies on a host C
     compiler; it was built and measured only on Windows x86-64 with llvm-mingw
     clang 23.1.7. The C++ baseline's per-suite selection and provenance are
     described above and in the performance report.
  8. **Not implemented from the earlier draft:** closed-form loop barrier,
     escape analysis/scalar replacement, loop-invariant code motion, refcounted
     strings, insertion-ordered dicts, compiled-vs-helper report.
- **Backend form:** this is C code generation compiled by clang, not direct
  LLVM IR selection; the low-level stage is isolated behind `codegen.rs`, so
  LLVM IR emission could replace it later without changing the typed SSA IR or
  the language-level passes.

## Alternatives considered

- **Extend the existing untyped `NxV`-only `aot.rs` transpiler.** Retained in
  the tree for provenance but rejected as the backend: it cannot represent
  typed ranges or typed container storage, its helper calls leave every
  operation polymorphic, and it only covered 6/18 suites.
- **Benchmark-specific source recognition.** Rejected: violates the unchanged
  canonical benchmark rule and is not a general compiler.
- **Direct machine-code backend.** Rejected for this phase: high cost and
  lower code quality than clang for float/vector/register allocation; the
  IR/optimizer remains reusable if a direct backend is added later.

## Revisit criteria

- An offline-vendored Cranelift/LLVM backend becomes available.
- A new CPU baseline makes the emitted codegen flags or SIMD dispatch stale.
- Whole-language AOT (closures, exceptions, comprehensions, imports, real
  memory management, insertion-ordered dicts) becomes a release requirement;
  the arena/panic/table-order limitations then need a real runtime design.
- Native coverage/limits in the performance report show helper-dominated
  suites or thin C++ margins that no longer hold under compiler/machine changes.
