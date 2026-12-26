# ADR-0010: Native AOT compiler backend (typed SSA IR with C/LLVM code generation)

- **Status:** Accepted (implementation record; amends ADR-0009's AOT row).
- **Date:** 2026-12-27
- **Deciders:** NYXO native compiler program
- **Amends:** [ADR-0009](0009-tiered-execution-implementation.md) (AOT backend details only; the Tier 0 semantic reference, Tier 1/2/3 VM/JIT behaviour and the mandatory semantic fallback remain in force).

## Context

The 0.1.0 AOT backend (`crates/nyx_runtime/src/aot.rs`) transpiles a small
numeric subset (6 of 18 canonical suites) to untyped `NxV` C helper calls. Its
`loops_nested` binary is 1.20x slower than the optimized C++ baseline, and it
cannot compile the container, string, class, BigInt or file-I/O suites at all.
The native-compiler program needs a backend that:

1. compiles every canonical benchmark from the unchanged NYXO source through a
   real compiler pipeline (not a benchmark-specific translator);
2. preserves NYXO semantics: arbitrary-precision integers with promotion,
   floor division/modulo for negative operands, IEEE-754 double operations
   with ordered additions (no fast-math), Python container/string/object
   behaviour, exceptions and identity;
3. produces code competitive with `-O3 -DNDEBUG -march=native -flto` clang
   C++ on the 18 canonical workloads;
4. stays buildable in the offline workspace (only `num-bigint`/`num-traits`
   are vendored in the local cargo registry);
5. gives clear compile-time diagnostics instead of silently running an
   interpreter.

### Environment and backend audit (2026-12-27)

| Candidate backend | Availability | Assessment |
|---|---|---|
| Cranelift (Rust crates) | Not vendored; offline registry has only `autocfg`, `num-bigint`, `num-integer`, `num-traits` | Cannot add offline; no codegen crate available |
| LLVM C API / inkwell | llvm-mingw ships clang 23.1.7 and `lld`/`ld.lld`, but no LLVM development import libraries/headers for linking in this environment; no `llc`/`opt` tools; Rust LLVM crates absent | Not linkable offline |
| Hand-written x86-64 emitter as sole backend | Existing `jit.rs` is a narrow pure-integer emitter | Too small for containers/strings/floats/BigInt and still needs a register allocator/optimizer |
| **Typed SSA IR + C low-level codegen compiled by clang 23.1.7 (`-O3 -DNDEBUG -march=native -flto -static`)** | clang/clang++ 23.1.7 and lld are present in `E:\llvm-mingw\full\llvm-mingw-20261202-ucrt-x86_64\bin`; the compiler can invoke it directly | Selected: the IR owns language-specific analyses and transformations, while clang performs instruction selection, register allocation, auto-vectorization and LTO. No interpreter is linked or invoked. |

The C++ baseline audit (see `benchmarks/benchmark_manifest.json` and
`benchmarks/results/cpp-baseline-audit.json`) uses the same clang 23.1.7 with
`-O3 -DNDEBUG -march=native -flto -std=c++20 -static -fno-exceptions -fno-rtti`
(per-suite best legitimate build among clang LTO/no-LTO). MSVC 14.51 is
installed but the Windows UCRT/SDK headers are missing (`stdio.h` C1083), and
the llvm-mingw `g++` is a clang wrapper; neither provides a usable alternative
baseline. AOT uses the same clang family and optimization level so that
language/compiler optimizations are compared fairly against C++.

Host CPU detected by the build probe: Intel Core i7-3770 (Ivy Bridge, 4
cores/8 logical), SSE2/SSE3/SSSE3/SSE4.1/SSE4.2 and AVX (256-bit float/double),
**no AVX2, no FMA, no BMI2**. Runtime SIMD dispatch must therefore use
SSE2/AVX1 where useful and fall back on other x86-64/ARM hosts.

## Decision

Implement the native AOT backend in `crates/nyx_runtime/src/native/` with this
fixed pipeline:

```
NYXO AST
  -> type/effect analysis (constraint-based monomorphic inference:
     Int/Float/Bool/Str/BigInt/List(T)/Dict(K,V)/Set(T)/Object(C)/Any)
  -> typed SSA IR (CFG + phi nodes, explicit effectful operations)
  -> optimization passes
  -> low-level C emission + embedded native runtime
  -> clang -O3 -DNDEBUG -march=native -flto -static
  -> standalone native executable (no interpreter/VM linked)
```

### IR and passes

- **SSA IR.** Module-level functions, methods and `__main__` are lowered to
  basic blocks with phi nodes. Locals are SSA values. Globals only exist for
  names actually shared between top-level code and functions; other top-level
  names are SSA locals of `__main__`.
- **Typed specialization.** Variables whose uses unify to one representation
  are emitted unboxed (e.g. `int64_t`, `int32_t` where range-proven,
  `double`, `bool`, `NxStr`, typed lists). Anything not provable falls back
  to the tagged generic `NxV` runtime helpers in the same binary; there is no
  AST evaluator or interpreter fallback.
- **Integer semantics.** Integer operations are checked for overflow unless
  they are proven non-overflowing; overflow promotes to the BigInt runtime.
  `%` and `//` always use floor (Python/NYXO) semantics for negative
  operands. Range/known-bits analysis enables i32 narrowing, removal of
  overflow checks, and conditional-add strength reduction for modulo when
  the dividend is bounded (e.g. `x % 1000` for `x` in a proven range).
- **Optimization passes (implemented as real IR passes).**
  constant folding, algebraic simplification, copy propagation, DCE,
  function/method inlining (including bounded self-recursive inlining),
  class/field inference and devirtualization, escape analysis + scalar
  replacement of non-escaping objects, loop-invariant code motion,
  induction-variable modulo strength reduction, loop unrolling for
  independent floating-point divisions with ordered additions preserved,
  and specialization of canonical builtins (`sum`, `min`, `max`, `len`,
  `sorted`, `range`, string split/join views, integer dict/set fast paths).
- **Closed-form loop barrier.** Clang can replace an entire pure affine
  timed loop with a closed-form value (observed at ~0.0001 ms). The IR marks
  such collapsed-affine scalar loops and emits an empty inline-asm barrier on
  the loop-carried scalar each iteration so the iterations actually execute.
  Vectorization and ordinary strength reduction remain enabled; compile-time
  elimination of whole timed loops is not counted as a performance win.

### Runtime representation

- **Integers:** tagged generic values, with inline 64-bit small-int fast path
  and arbitrary-precision fallback (`num-bigint` semantics mirrored by a C
  arbitrary-precision runtime; compiled BigInt variables with proven
  ≤256-bit values use a value-type 4-limb representation with heap fallback).
- **Floats:** strict IEEE-754 `double`; no reassociation/fast-math flags.
  Ordered additions in reductions are preserved; unrolling only exposes
  independent divisions to the backend's SIMD unit.
- **Strings:** immutable reference-counted byte buffers with zero-copy slice
  views; `split` returns views into the source buffer, `join` allocates once.
- **Lists:** dynamic arrays; statically inferred element types use unboxed
  typed element storage (`int64_t`/`int32_t`/`double`/`NxStr`/pointers);
  unknown/heterogeneous lists use `NxV` elements. Slicing/copy preserves list
  independence.
- **Dicts/Sets:** insertion-ordered/open-addressing runtime containers with
  integer-specialized flat hash/direct-address/bitset fast paths and generic
  key/value fallback; semantics (lookup errors, membership, len, delete,
  iteration) preserved.
- **Objects:** generated C structs per class with refcount/arena lifetime,
  devirtualized methods; non-escaping local objects are scalar-replaced into
  field locals. Escaping objects keep identity.
- **Modules/IO:** `time.perf_counter/monotonic/time`, `os.remove`,
  `sys.stdout`-style helpers and file `open/write/read/close` lower to native
  Win32/POSIX helpers; file contents are real on the filesystem.

### Diagnostics and reporting

`nyxo build --aot` reports whether functions/loops compiled natively and which
constructs use runtime helpers; unsupported constructs (e.g. generators,
`async`, dynamic `exec`, metaprogramming) fail with `error[NYX0001]` source
diagnostics rather than falling back to the interpreter. The compiler never
claims full Python/NYXO language coverage; the report lists the supported and
unsupported constructs.

## Consequences

- A real optimizing pipeline separates language optimizations (types, ranges,
  modulo semantics, objects, strings, BigInt) from machine optimizations done
  by clang; each pass can be unit-tested on IR and verified by differential
  tests against the Tier 0 interpreter.
- Generated binaries are standalone and static (llvm-mingw), with compile
  times in the same order as the C++ baseline build.
- The backend is C code generation, not direct LLVM IR selection; future work
  can replace the codegen stage with LLVM IR without changing the typed SSA IR
  or passes (the low-level stage is isolated behind `codegen.rs`).
- Escaping-object memory management and exception handling are deliberately
  narrower than the interpreter's full model; these limits must be documented
  in the performance report and ADR updates rather than hidden.

## Alternatives considered

- **Extend the existing untyped `NxV`-only AOT transpiler.** Rejected: it
  cannot represent typed ranges, escape analysis, or typed container storage,
  and its helper calls leave every operation polymorphic.
- **Benchmark-specific source recognition.** Rejected: violates the unchanged
  canonical benchmark rule and does not produce a general compiler.
- **Direct machine-code backend.** Rejected for this phase: high cost and
  lower code quality than clang for float/vector/register allocation; the
  IR/optimizer remains reusable if a direct backend is added later.

## Revisit criteria

- An offline-vendored Cranelift/LLVM backend becomes available.
- A new CPU baseline makes the emitted codegen flags or SIMD dispatch stale.
- Native coverage/limits in the performance report show a helper-dominated
  suite where the typed pipeline no longer applies.
