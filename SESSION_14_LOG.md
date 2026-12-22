# Session 14 Log — NYXO Binary Stack (struct / binascii / base64 / bytes)

Reference: CPython 3.14.7 (verified via `python3 --version`).

## Phase 0 — Baseline
- Toolchain: `~/.cargo/bin/rustc.exe` / `~/.cargo/bin/cargo.exe` (Windows rustup proxies); rustc 1.x. `cargo check --offline` green for `nyx_runtime` after each milestone.
- Linker `x86_64-w64-mingw32-gcc` is NOT installed → cannot produce the `nyxo.exe` runtime binary. Therefore NO runtime/differential verification was performed this session; `cargo check --offline` is the only compile-level verification available. Harnesses are authored but cannot be executed locally.
- Git: HEAD at session-13 commit `9191ac2` (pushed before the no-push rule). Working tree had uncommitted binascii alias/crc_hqx + builtins translate fixes.
- `git status --short` clean at session start.

## Milestones (local only — no push)

### M1 — binascii hex aliases + crc_hqx (already present at start, verified)
- `binascii_call`: added `"hexlify" | "b2a_hex"` and `"unhexlify" | "a2b_hex"` match arms (aliases of hex/unhex).
- `"crc_hqx"` arm with embedded `CRC_HQX_TABLE` (256-entry u16, generated from `binascii.crc_hqx(bytes([i]), 0)`; update rule `crc = ((crc<<8)&0xff00) ^ table[((crc>>8)^byte)&0xff]`, verified against CPython for `b''`, `b'a'`, `b'hello'`, `bytes(range(256))`).
- `binascii` module member list updated to include `b2a_hex`, `a2b_hex`, `crc_hqx`, `a2b_uu`, `b2a_uu`.

### M2 — binascii.a2b_uu / b2a_uu (NEW this session)
- Ported from CPython 3.14.7 `Modules/binascii.c` (`binascii_a2b_uu_impl` / `binascii_b2a_uu_impl`).
- `a2b_uu`: first byte is binary length (mod 8); `"Missing length byte"` on empty input; `"Illegal char"` for out-of-range chars; `"Trailing garbage"` for non-whitespace trailing chars; all verified vs the CPython algorithm via a Python prototype (`_uu_proto_check.py`).
- `b2a_uu`: cap 45 bytes (`"At most 45 bytes at once"`), backtick option emits `` ` `` for zero 6-bit groups, appends trailing `\n`; prototype round-trips all lengths 0..45 against CPython.
- Byte-literal escapes fixed (`b'\n'`, `b'\r'`) — the helper initially had unescaped newlines in byte constants, which failed to compile.
- Underflow safety: `data[0] - b' '` and `ch - b' '` use `wrapping_sub` to avoid debug-mode panics on malformed input.
- `cargo check --offline` passes (0 errors).

### M3 — struct code_size (NO CHANGE NEEDED)
- Verified against CPython 3.14.7: `'L'` is 4 bytes (standard size), not 8. The previous plan's "must be 8" note was incorrect. `code_size` already returns 4 for `b'i' | b'I' | b'l' | b'L' | b'f'`, matching CPython.
- `n`/`N`/`P` are treated as 8 bytes (64-bit native), matching this target platform. No change made — the runtime's `Value::Int(i64)` cannot represent unsigned 64-bit values above i64::MAX exactly; this is a known runtime limitation, not addressed this session (would require a BigInt type).

### M4 — harness artifacts
- `tools/gen/structdiff.py` (NEW): differential suite for struct covering calcsize, pack/unpack round trips, unpack_from, Struct object, and error cases. Excludes `pack_into` (NotImplementedError in NYXO — no writable buffer).
- `tools/gen/structdiff.py` passes `py_compile`.

### M5 — session log
- This file.

## Known limitations (not fixed this session)
- No runtime binary available → no differential harness execution; only `cargo check --offline`.
- `struct.pack_into` → NotImplementedError (no writable buffer abstraction in NYXO runtime).
- `struct` signed/unsigned range validation not enforced (CPython raises `struct.error` for out-of-range values; NYXO silently truncates). Deferred — needs runtime BigInt for `Q` above 2^63.
- `binascii.a2b_base64` strict_mode + padding rules already ported in prior session (a2b_base64_impl).
- `bytes.translate(table, delete=...)` support added in prior session (builtins.rs).
- `base64.py` replaced with verbatim CPython 3.14 source in prior session.

## Verification evidence
- `cargo check --offline` → 0 errors (only pre-existing warnings in re.rs/interp.rs).
- Python prototype `_uu_proto_check.py` round-trips all lengths 0..45 and compares b2a_uu output byte-for-byte against CPython 3.14.7.
- `struct.calcsize('L')` == 4 in CPython 3.14.7 (confirmed).
- `python3 -m py_compile tools/gen/structdiff.py` → OK.
