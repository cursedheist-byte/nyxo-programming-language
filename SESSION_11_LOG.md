# Session 11 log

## Milestone 1 - module source architecture

- Audited `crates/nyx_runtime/src/pysource.rs`: 86 embedded module sources as
  Rust raw-string literals (990,551 characters).
- Moved every one into `crates/nyx_runtime/src/pylib/` as real `.py` files,
  mirroring the module namespace (`email/mime/text.py`, `html/entities.py`,
  `collections/abc.py`, ...). Packages get an `__init__.py`.
- Replaced each literal with `include_str!("pylib/<path>")`. Module names,
  registration order and dependencies in `source()` are unchanged.
- The sources are compiled into the binary, so no runtime file access is
  needed.
- Verified: `cargo build`, the full corpus (5/5), `htmldiff.py` (3,380 cases,
  0 differences) and `lookupdiff.py` (149,791 names, 0 differences).
