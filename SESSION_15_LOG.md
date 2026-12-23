# Session 15 Log

## Starting point
- Branch: `main`
- Starting commit: `891156e feat(binary): add binascii uu/hex aliases/crc_hqx and structdiff harness`
- Remote: `origin https://github.com/cursedheist-byte/nyxo-programming-language.git`
- Uncommitted at start: `crates/nyx_runtime/src/binary.rs`, `tools/gen/structdiff.py` (Session 14 follow-up fixes)

## Phase 0 — Audit
- `git status --short`: only the two expected uncommitted files.
- Toolchain present: `cargo 1.100.1`, `rustc 1.100.1` (`~/.cargo/bin/`), CPython `3.14.7` (`python3`).
- Preserved existing uncommitted work; no reset/clean.

## Phase 1 — UU / struct hardening (this milestone)

### 1.1 UU encoding (`binascii.b2a_uu`)
- Verified existing uncommitted fix in `crates/nyx_runtime/src/binary.rs`: input bytes are consumed only when `remaining > 0` inside the 3-byte encoding loop, preventing usize underflow/OOB on padded encodes.
- CPython reference check (3.14.7): 45-byte round-trip OK; empty input encodes as `b' \n'`; backtick mode encodes zero bytes as `` b'#````\n' ``.

### 1.2 UU decoding (`binascii.a2b_uu`)
- Fixed analogous exhaustion case: when decoded output bytes remain (`bin_len > 0`) but source chars are exhausted (`r == 0`), the decoder no longer decrements `r` or advances `i` past the buffer; it pads with zero bits (same class of underflow/OOB risk as b2a_uu).
- CPython reference check (3.14.7): normal decode OK; truncated `b'!9'` yields `b'd'` (missing chars padded); empty input raises `binascii.Error: Missing length byte`; `` b' \n' `` decodes to empty bytes.

### 1.3 Struct format parsing
- `parse_format` now skips whitespace between format characters (CPython-compatible for supported standard-layout forms, e.g. `'> I'`, `'> 2h'`).
- Invalid `x`/`X` suffix-count forms are rejected (`x3` now errors: repeat count given without format specifier).
- A repeat count followed by whitespace is rejected as a bad format character.

### 1.4 Struct integer validation
- Added `check_int_range()` and range/type validation in `struct.pack` integer path.
- Non-integer args for integer codes raise `struct.error` (`required argument is not an integer`).
- Out-of-range signed/unsigned values raise `struct.error` with format/bounds (CPython-style shape).
- Negative values rejected for unsigned codes including `Q/N/P`.
- Limitation preserved/documented: NYXO runtime integers are `Value::Int(i64)`, so `Q` values above `i64::MAX` cannot be represented/packed without a BigInt path; no silent wrap/truncation added.

### 1.5 Differential harness
- Extended `tools/gen/structdiff.py` with CPython-validated cases: whitespace formats, `x3` invalid format, unsigned/signed overflow, negative unsigned, and non-integer type error.
- Kept existing byte-literal normalization (`bytes([..])`) for NYXO-side execution.

### Verification (available in this environment)
- `~/.cargo/bin/cargo.exe check --offline -p nyx_runtime` — PASS (pre-existing warnings only).
- `~/.cargo/bin/cargo.exe check --offline` (workspace) — PASS.
- `python3 -m py_compile tools/gen/structdiff.py tools/gen/base64diff.py tools/gen/diffkit.py tools/gen/binasciidiff.py` — PASS.
- CPython 3.14.7 sanity probes for new struct/uu cases — PASS (reference behavior confirmed).

### Not run (blocker)
- No runnable NYXO executable / Windows GNU linker not confirmed available (`x86_64-w64-mingw32-gcc` was missing in Session 14). `structdiff.py`/`base64diff.py`/runtime smoke tests were NOT executed against NYXO in this session; they are not reported as passing.

## Next task
- Phase 2: investigate/resolve Windows linker for the configured target (`.cargo/config.toml`), locate/install/select compatible toolchain without changing target architecture randomly, then build `cargo build --offline` and run runtime smoke/differential suites.

## Phase 2 — Windows GNU linker resolved, runtime executes

- Toolchain: `~/.rustup/toolchains/stable-x86_64-pc-windows-gnu/bin/cargo.exe` (cargo/rustc 1.100.1); target directory `E:/nyxo-target` from `.cargo/config.toml`.
- Binary: `E:/nyxo-target/x86_64-pc-windows-gnu/debug/nyxo.exe`; run a source file with `nyxo.exe run <file.nyx>`.
- All differential harnesses below now execute NYXO for real; none are reported as passing without execution.
- `crates/nyx_runtime/src/pysource.rs`: module bodies get `__name__` bound before execution, so `if __name__ == '__main__':` at the end of `pylib/base64.py` no longer raises `NameError`.

## Phase 3 — `binascii` at parity (86 cases, 0 differences)

`tools/gen/binasciidiff.py` was rewritten on `diffkit` with 86 probes (it previously
compared raw `print` lines and mis-parsed exceptions).

Runtime fixes in `crates/nyx_runtime/src/binary.rs`:
- `hexlify`/`b2a_hex` implemented `sep` + `bytes_per_sep`: a negative count groups
  from the right, `0` disables grouping, a magnitude at or above the data length
  inserts nothing, and any `sep` whose length is not 1 raises
  `ValueError: sep must be length 1.` (the `str`/bytes distinction is preserved:
  a `str` separator is used as-is, as CPython does).
- `b2a_base64` emits a *single* line plus the optional trailing newline; it does not
  wrap at 76 columns (`base64.encodebytes` wraps itself, as in CPython).
- `crc32` honours the 32-bit seed mask, both positionally and as `value=`.
- Encoders now distinguish their argument types the way CPython does: `hexlify`,
  `b2a_base64`, `b2a_qp`, `b2a_uu`, `crc32` and `crc_hqx` reject a `str` with
  `TypeError: a bytes-like object is required, not 'str'`, while the decoders
  (`unhexlify`, `a2b_base64`, `a2b_qp`, `a2b_uu`) keep accepting an ASCII string and
  raise `ValueError: string argument should contain only ASCII characters` for a
  non-ASCII one.
- New helpers: `HEX_LOWER`, `kwarg_bytes`, `kwarg_int`, `want_buffer`.

## Phase 4 — `base64` at parity (470 cases, 0 differences)

`tools/gen/base64diff.py` covers every documented encoder/decoder, both alphabets,
padding, line wrapping, empty input, binary payloads, every length mod 3 and mod 5,
large payloads, alternate alphabets, `casefold`, `map01`, `validate`, and malformed
input.

Fixes:
- `crates/nyx_runtime/src/pylib/base64.py`: the `bytearray` fallback is now the
  module-private `_bytearray` (CPython's `dir(base64)` has no `bytearray` entry), and
  the two in-place buffers use it.
- `crates/nyx_runtime/src/binary.rs`: dropped the non-CPython `urlsafe_b32encode`
  alias from the `base64` module dictionary.
- `crates/nyx_runtime/src/interp.rs`: `Value::Class.__name__`/`__qualname__` report the
  leaf name only for a synthetic module-owned exception (no module and no
  `<locals>` marker in the qualname); a real nested class such as
  `nested.<locals>.Inner` keeps its full qualname, and `__module__` derives from the
  qualified name only for those synthetic classes.

## Phase 5 — `struct` at parity except the documented i64 limit (78 cases, 1 difference)

- `f64_to_f16_bits` rewritten from CPython's `_PyFloat_Pack2`: it now uses all 52
  mantissa bits (the earlier mask kept only 20), rounds to nearest even for both
  normals and subnormals, preserves NaN payloads, and reports `None` at or above
  65520.0 so `pack('e', ...)` raises `struct.error: float too large to pack with e format`.
- `'f'` now raises `struct.error: float too large to pack with f format` when the value
  narrows to infinity, matching CPython instead of silently packing `inf`.
- Remaining difference (documented architectural limit): `Value::Int(i64)` cannot hold
  `2**63`, so `struct.pack('>Q', 2**63)` raises `OverflowError: integer overflow`
  where CPython packs the full 64-bit value.

## Regression status

- `cargo test --offline` — all suites pass (including the `.nyx` corpus).
- Differential harnesses, all executed against `nyxo.exe`: `base64` 470/0,
  `binascii` 86/0, `struct` 78/1 (documented), `re` 45942/0, `decimal` 3486/0,
  `difflib` 333/0, `calendar` 86/0, `html` 3380/0, `unicodedata.names` 149791/0,
  `normalization` 23428/0, `json` 393/0, `mro` 57/0, `repr` 6462/0,
  `textwrap` 45/0, `unicode` 112/0.

## Phase 6 — struct native layout closed (153 cases, 1 documented difference)

Case 36 (`struct.unpack('>Q', struct.pack('>Q', 2**63))`) was investigated to
ground. The format string is not the problem: integers are `Value::Int(i64)`
throughout the runtime, so `2**63` cannot be constructed at all. `print(2**63)`
raises `OverflowError`, and the literal `123456789012345678901234567890` is
rejected at compile time with `NYX1207: integer literal is outside the
supported range`. The probe is therefore unreachable rather than mis-parsed,
and it is recorded as an architectural limit.

Probing around it exposed four genuine defects, all now fixed:

1. **Native alignment was never implemented.** `@` was aliased onto `=`, so
   `calcsize` did `let _ = order;` and every format was standard-sized. `@` is
   now its own mode: it pads *before* a field to that field's alignment (the
   smaller of its size and `max_align_t`), while `s`/`p`/`x`/`c`/`b`/`B`/`?`
   never align and the total is not rounded up. `@bq` goes 9 → 16, `@bhd`
   11 → 16, `@bi` 5 → 8, `@cl` 5 → 8, while `@qqb` stays 17.
2. **`pack`/`unpack` appended fields contiguously**, so even with a correct
   size the bytes landed in the wrong places. Both now read and write at the
   offsets `layout` returns, which puts the padding between fields.
3. **`n`, `N` and `P` were accepted with every prefix.** They are
   pointer-sized and have no standard size, so `=n`, `<n`, `>n`, `=N`, `<P`
   and the rest are now `struct.error: bad char in struct format`.
4. **`unpack('n', ...)` sign-extended from 32 bits**, sharing `i`/`l`'s arm
   although `n` is a signed `size_t`. `-1` now unpacks as `-1` rather than 0.
   `unpack('@n', pack('@n', -(2**40)))` round-trips as well.

Also fixed while there: exactly one byte-order character may appear and only
as the first token (`'<@b'`, `'=@'`, `'b='` are bad chars), and an unsigned
`Q`/`N`/`P` above `i64::MAX` now raises `OverflowError` instead of silently
unpacking to a negative integer.

`tools/gen/structdiff.py` grew from 78 to 153 probes covering native and
standard layout, `s`/`p` alignment, the pointer-sized codes, sign extension,
order-character placement, and the padding-only cases `@xq`, `@qx`, `@0q`.
`crates/nyx_runtime/tests/cases/struct_native_layout.{nyx,expected}` is the
corpus regression (35 lines, byte-identical to CPython).

## Phase 7 — copy/copyreg and the reduce protocol

The `copy`/`copyreg` work from the previous stretch is committed with its
dependencies:

- `crates/nyx_runtime/src/pylib/copyreg.py` — the CPython 3.14 source.
- `crates/nyx_runtime/src/reduce.rs` — the object reduce protocol.
- Instance attributes now live in a real `Dict` (`Dict::get_name`,
  `insert_name`, `remove_name`), so `self.__dict__` is the table the
  interpreter reads rather than a copy. `vars()` mutations now take effect,
  which `copy`/`pickle` depend on.
- `__reduce_ex__` checks a class-defined `__reduce__` *before* the
  `inherits_exception()` branch; otherwise an exception that defines its own
  reducer round-trips through the exception path.
- Mutable built-in bases (`list`, `dict`, `set`, `bytearray`) ignore the seed
  in `__new__` and seed in `__init__`, while `tuple`, `frozenset`, `str`,
  `bytes`, `int`, `float` and `complex` seed in `__new__`. `L2([1, 2])` is
  two items.
- `set`/`frozenset` subclasses name themselves in `repr` (`S4({1, 2})`) —
  the only two built-in reprs that do.
- `dataclasses.replace` raises `TypeError` (not `ValueError`) for an
  `init=False` field.

`tools/gen/copydiff.py` covers 95 probes with no differences, and
`copy_replace_sorted.{nyx,expected}` locks it into the corpus.

## Phase 8 — full regression run (all executed)

`cargo test --offline` — 5 corpus binaries, 318 cases, all pass.

Differential harnesses against `nyxo.exe`, each run to completion:

| suite | size | differences |
|---|---|---|
| `base64diff` | 470 cases | 0 |
| `binasciidiff` | 86 cases | 0 |
| `bisectdiff` | 58 cases | 0 |
| `caldiff` | 86 cases | 0 |
| `copydiff` | 95 cases | 0 |
| `decdiff` | — | 0 |
| `difflibdiff` | 333 cases / 1567 lines | 0 |
| `heapqdiff` | 70 cases | 0 |
| `htmldiff` | 3380 cases | 0 |
| `justdiff` | 393 lines | 0 |
| `lookupdiff` | 149791 names | 0 |
| `mrodiff` | 57 cases / 115 lines | 0 |
| `normdiff` | 23428 cases | 0 |
| `rediff` | 45942 cases | 0 |
| `reprdiff` | 6462 lines | 0 |
| `structdiff` | 153 cases | 1 (documented i64 limit) |
| `textwrapdiff` | 45 cases | 0 |
| `ucdiff` | 112 cases | 0 |

`normdiff` previously hit a 300 s timeout and was reported as unfinished; with
a 2400 s budget it completes with 0 differences.

## Phase 9 — integer overflow stops lying

While documenting the `struct` limit the audit checked the assumption behind
it ("`2**63` is simply unreachable"). It is reachable in spirit: several
operations produced **silently wrong** integers instead of refusing.

Probed against CPython 3.14.7 (`s43.py`/`s45.py` in the scratch directory):

| expression | before | CPython |
|---|---|---|
| `abs(i64::MIN)` | `-9223372036854775808` | `9223372036854775808` |
| `-i64::MIN` | `-9223372036854775808` | `9223372036854775808` |
| `int(2.0**63)` | `9223372036854775807` (saturated) | `9223372036854775808` |
| `int(float('inf'))` | `9223372036854775807` | `OverflowError` |
| `int(float('nan'))` | `0` | `ValueError` |
| `int(1e30)` | `9223372036854775807` | `1000000000000000019884624838656` |

`abs`, unary minus (`interp.rs` and `modules.rs`) and `int(float)` now report
`OverflowError`, and `int(nan)` reports `ValueError`. One `float_to_int`
helper owns the conversion rule so a built-in subclass payload converts the
same way. Operations that already failed loudly (`max + 1`, `2 ** 63`,
`sum`) are unchanged, and the exact ones (`~min`, `min % -1`, `hex`, `bin`,
`str`) are untouched.

`int_overflow.nyx` is added to the corpus as a **deviation lock**: the
`OverflowError` lines print exact numbers under CPython, and the test asserts
this runtime refuses them out loud. A regression to wrapping or saturating
would print a number and fail.

## Phase 10 — spec status for the integer representation

`docs/spec/04-runtime-and-memory.md` §2.1 tagged `BIGINT` as a payload of
`OBJECT`, and `03-type-system.md` §8 requires promotion "never wrap". Neither
is implemented, and nothing said so. The value-representation table now
carries an explicit **current implementation status** note: integers are
`Value::Int(i64)`, a literal outside `i64` is `NYX1207` at compile time,
promotion cannot be honoured yet, and the `struct` `Q`/`N`/`P` limit is the
same gap, closing together when `BIGINT` lands.

## Phase 11 — `bytearray`, and the two defects the round trip exposed

`bytearray` was a Must-ship builtin that did not exist. It is now its own
`Value` variant holding `Rc<RefCell<Vec<u8>>>`, so it shares the entire `bytes`
method table through `bytes_method_as(..., mutable)` and adds only the
mutating half. `bytes + bytearray` stays `bytes`, `bytearray + bytes` stays a
`bytearray`, and `+=`/`*=` mutate in place, which an alias sees.

`struct.pack_into` had been a `NotImplementedError` stub for want of a
writable buffer. A `bytearray` is one, so it now writes over the caller's
buffer, refuses anything else, and reports a short buffer instead of growing
it. `unpack_from` reports offsets and sizes; `unpack` keeps its shorter
message.

`copy.copy`, `copy.deepcopy` and `pickle` each needed a `bytearray` case.
CPython 3.14 gives the type its own `__reduce__`, returning `(cls, args, None)`
rather than the `__newobj__` shape, because `__new__` allocates empty and
`__init__` seeds. That single fact explained all three failures.

Two pre-existing defects surfaced while checking the round trip, and both are
real parity bugs rather than test artefacts:

- `str.find`/`rfind`/`index`/`rindex` added a *byte* offset from
  `str::find` to a *character* offset, so `"aÈ\nb".find("\n")` gave 3 instead
  of 2. Any non-ASCII text before a match reported the wrong index.
- Protocol-0 pickling escaped every control character, growing a 256-byte
  buffer to 314 bytes of wire that then failed to read back. CPython escapes
  only `\`, `\0`, `\n`, `\r` and `\x1a`; the writer now does the same, and
  `bytes` round trips at every byte value.

A protocol-4+ *reader* (opcodes `\x93`, `\x95`, `\x96`) remains unimplemented;
`dumps` already clamps to protocol 1. That is unrelated to `bytearray` and is
noted here only so it is not mistaken for one.

`tools/gen/bytearraydiff.py` runs 195 probes with 0 differences. All 19 diff
suites pass; `struct` keeps its single documented case-36 `i64` limit.
