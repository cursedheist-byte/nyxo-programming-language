# Session 13 log

Starting point: HEAD bcc4060 (Session 12 complete).

## Milestone 1 — base64 module completion
- `crates/nyx_runtime/src/pylib/base64.py` replaced with the verbatim CPython
  3.14 `Lib/base64.py` source (625 lines). The Python source is overlaid on
  the native Rust base64 engine by `binary.rs::merge_extra`, so the Python
  definitions take precedence for shared names.
- This adds the missing surface: `b32hexencode`/`b32hexdecode`, `z85encode`/
  `z85decode`, a85 `pad`/`foldspaces`/`adobe`/`wrapcol`, b64/b16 `validate`/
  `casefold`/`map01`/`altchars`, strict decode options, type errors for
  str/int inputs, and the module surface (`z85*`, `MAXBINSIZE`,
  `MAXLINESIZE`).
- The base64 source depends on three native pieces; each was fixed:
  - `bytes.translate` in `builtins.rs` now supports CPython's signature
    `translate(table, /, delete=b'...')`: `table` may be `None` (identity)
    and `delete` removes the listed byte values (used by `b16decode`).
  - `binascii.b2a_base64` now honors the `newline` kwarg (default `True`);
    output is wrapped into lines of at most 76 characters, each ending
    with `\n`.
  - `binascii.a2b_base64` now honors `strict_mode` (default `False`) via a
    port of CPython's `binascii_a2b_base64_impl`, enforcing CPython
    padding/character rules and error messages.
  - `binascii.crc32` now returns the unsigned 32-bit CRC value.
- `unhexlify`/`hexlify` re-checked: odd-length and non-hex errors match
  CPython.

## Differential harnesses
- `tools/gen/base64diff.py` and its helper `tools/gen/diffkit.py` are now
  present (they were untracked).

## Line endings
- `crates/nyx_runtime/src/builtins.rs` and `crates/nyx_runtime/src/binary.rs`
  are LF, matching every other `.rs` file in the repo (the working copies
  had drifted to CRLF, which made the diff show every line as changed).

## Verification status
- base64.py syntax-checked with `ast.parse`.
- crc32 algorithm verified against `binascii.crc32`.
- a2b_base64 port traced against CPython probes for `Zg`, `Z`, `====`,
  `Zg==Zg==`, `-_8=`, `Z!==`, `Zg==\n` and strict_mode variants.
- Could not run `cargo build`/`base64diff.py` here: no Rust toolchain or
  Windows runtime in this environment.

## Remaining tasks
- Run `cargo build` and the base64/binascii differential suites in an
  environment with the NYXO runtime.
- struct support needed by a85/b85 (dynamic `struct.Struct('!NI...')`,
  pack overflow → `struct.error`).
- Full binascii parity for a2b_qp/b2a_qp/crc_hqx/a2b_uu/b2a_uu.
- heapq, bisect, copy, and verification of fractions/statistics/pprint/enum/csv.

## Commits (Session 13)
- base64/binascii compatibility changes, bytes.translate delete support,
  and the base64 differential harness, plus this log.
