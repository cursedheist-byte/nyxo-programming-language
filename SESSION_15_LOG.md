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
