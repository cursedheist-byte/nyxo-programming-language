# NYXO 0.1.0 — Release Notes

## Summary
NYXO 0.1.0 is a Tier 0 bootstrap release of the NYXO programming language
runtime and tooling. The runtime is a recursive tree-walking interpreter over
the Python-compatible NYXO front-end, with arbitrary-precision integers, a
CPython-compatible datetime/timedelta implementation, and a broad set of
standard-library modules.

## Artifacts
- `release/nyxo.exe` — runtime executable (Tier 0 interpreter).
- `release/nyxo-language-support-0.1.0.vsix` — Visual Studio Code extension.
- `release/nyxo-source-0.1.0.zip` — source archive of `main`.
- `installer/nyxo.iss` — Inno Setup 6 installer script (compile on Windows with ISCC).
- `release/checksums.txt` — SHA-256 checksums for the above artifacts.

## CLI commands
`run`, `check`, `build`, `fmt`, `test`, `repl`, `version`.

## Verification
- `cargo test --offline`: 2 unit + 5 corpus tests pass.
- Differential suites (base64, binascii, bisect, calendar, copy, difflib, heapq,
  html, lookup, mro, norm, re, repr, struct, textwrap, unicodedata, just,
  bytearray, decimal, bigint): all pass (0 differences).
- VS Code extension compiled with `tsc` and packaged with `vsce`; installed
  under `~/.vscode/extensions/nyxo.nyxo-language-support-0.1.0`.
- `nyxo build examples`, `nyxo test crates/nyx_runtime/tests/cases` (180 cases,
  0 failures), `nyxo repl`, `nyxo fmt` smoke-tested.

## Known limitations
- CLI lacks a project build system beyond directory-wide checking; `fmt` is a
  parse-validating identity formatter (does not reflow code).
- No Windows installer binary is produced in this environment; the Inno Setup
  script is provided and must be compiled on Windows.
- Full CPython parity is not claimed; only the exercised differential suites
  pass.
