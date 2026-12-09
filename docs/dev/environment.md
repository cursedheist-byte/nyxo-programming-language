# Development environment

This file records the machine, toolchain and workarounds used to build NYXO on the
current development host. It is not a specification; it is an engineering log.

## Host

| Item | Value |
| --- | --- |
| OS | Windows 10 Pro 19045, AMD64 |
| CPU | Intel Core i7-3770 (4 cores / 8 threads) |
| RAM | 16 GB |
| Rust | rustc / cargo 1.100.1 |
| Default host toolchain | `stable-x86_64-pc-windows-gnu` |
| Additional toolchains | `stable-x86_64-pc-windows-msvc`, `1.100.1-x86_64-pc-windows-msvc` |
| Linker | `E:\llvm-mingw\llvm-mingw-20261202-ucrt-x86_64` (clang 23.1.7 shim) |
| Git | bundled with the editor at `...\resources\git\cmd\git.exe` |

`rust-toolchain.toml` pins the stable channel and the `x86_64-pc-windows-gnu` target.

## Why the GNU target

The MSVC toolchain is installed, but `link.exe` resolves to Git's `link.exe`, so the
real MSVC linker is not on `PATH`. The GNU target avoids that: it needs
`x86_64-w64-mingw32-gcc`, which llvm-mingw supplies.

Two libraries that Rust's GNU target expects are missing from llvm-mingw:

* `libgcc.a` - created as an empty archive with `llvm-ar rcs libgcc.a`.
* `libgcc_eh.a` - copied from `libunwind.a`, because the runtime is built with
  `panic = unwind` by default and the linker looks for the unwinder by that name.

Both live in `E:\llvm-mingw\llvm-mingw-...\x86_64-w64-mingw32\lib`. They are host
workarounds, not part of the repository.

## Build

```powershell
$env:PATH='E:\llvm-mingw\llvm-mingw-20261202-ucrt-x86_64\bin;C:\Users\hp\.cargo\bin;'+$env:PATH
$env:CARGO_TARGET_DIR='E:\nyxo-target'   # C: is nearly full on this host
cargo build
```

Artifacts land in `$env:CARGO_TARGET_DIR\x86_64-pc-windows-gnu\debug\` (or
`target\...` without that variable); the CLI is `nyxo.exe`. The checkout itself is on
`C:`, which has under 200 MB free, so build output is directed to `E:\nyxo-target`.
This is a host workaround: `CARGO_TARGET_DIR` is an environment variable, not a
repository setting.

## Test

```powershell
cargo test
python tools/validate_docs.py
```

`cargo test` runs the runtime unit tests and the corpus harness described in
`docs/dev/implementation-log.md`. The documentation validator is unchanged from
Phase 0 and still passes with its one informational warning about ADR-0002.

## Disk

`C:` has under 200 MB free, so the build directory lives on `E:`. A clean build of
the workspace is roughly 130 MB in debug configuration. Incremental builds are
preferred; `cargo clean` should be a deliberate act.

`rustfmt` and `clippy` are not installed for the GNU toolchain: `rustup component add`
fails while unpacking because the C: drive is full. Code is therefore formatted by
hand and reviewed by reading it. Installing those components is a prerequisite for
the formatting and lint jobs the CI configuration describes.
