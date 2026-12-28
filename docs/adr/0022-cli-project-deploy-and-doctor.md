# ADR-0022: Omniversal P11 - project scaffolding, environment doctor and verified deployment bundles

- **Status:** Accepted (implementation record). Extends the 0.1.0 CLI
  (ADR-0009, ADR-0010) and implements a narrow, honest subset of the
  Phase 9 tooling design in `docs/spec/08-cli-and-tooling.md` (sections 12
  and 18). Does not implement the TOML package manager, dependency
  resolution, a registry, signing or cross-compilation.
- **Date:** 2026-12-28
- **Deciders:** NYXO tooling / Omniversal program
- **Related:** [ADR-0009](0009-tiered-execution-implementation.md),
  [ADR-0010](0010-native-compiler-backend.md),
  [ADR-0021](0021-aig-opencl-gpu-execution.md).

## Context

The 0.1.0 CLI implemented `run`, `profile`, `check`, `build` (check pass and
the `--aot` native compiler), `fmt`, `test`, `repl`, `version` and `help`.
The Omniversal program asks for real deployment and productivity capabilities
rather than documentation-only stubs. The host has no network access to a
package registry, no C compiler on PATH (so `--aot` fails explicitly), and the
spec's `nyxo.toml` package manager / lockfile / publishing design is a large
Phase 9 surface that cannot be honestly claimed as a complete implementation.

## Decision

Add four real commands, backed by `crates/nyx_runtime/src/tooling.rs` and
dispatched from `crates/nyxo_cli/src/main.rs`:

1. **`nyxo new <dir> [--name NAME]`** creates a minimal project scaffold:
   `nyxo.json`, `main.nyx`, `tests/basic.nyx` + `tests/basic.expected`,
   `README.md`, `.gitignore`. The target must not exist or must be an empty
   directory. Names are restricted to `[a-z0-9][a-z0-9_-]{0,63}`; the default
   derives from the directory name (`derive_name`). The scaffolded program
   runs with `nyxo run main.nyx` (`Hello, world!` / `sum 1..10 = 55`) and its
   test passes with `nyxo test tests`.
2. **Project manifest `nyxo.json`** (`format: "nyxo.project"`,
   `format_version: 1`; fields `name`, `version`, `description`, `entry`,
   `nyxo_version`). Unknown keys, wrong format/version, invalid names and
   unsafe entry paths (absolute, `..`, backslash, non-`.nyx`/`.py`) are
   rejected. This is a JSON project manifest for the 0.1.0 tooling subset,
   **not** the Phase 9 `nyxo.toml` package manifest; no dependency section is
   parsed or claimed.
3. **`nyxo doctor [--json] [path]`** reports tool version/OS/arch, CPU
   logical count + detected features + SIMD backend, JIT state/code-cache
   limit, OpenCL GPU probe (devices, vendor, driver, OpenCL C version,
   compute units, memory, compiler availability, reason), CUDA probe
   (`available: false` because no CUDA kernels are compiled; driver/library
   facts and device list are still reported), and native AOT C-compiler
   availability (same lookup as `native::codegen`: `NYXO_CC`, then
   `x86_64-w64-mingw32-clang`/`clang`/`gcc`/`cc`). With a path it also
   validates a project directory (`nyxo.json`, entry exists) or a deployment
   bundle (`nyxo-deploy.json` via the same verifier as `nyxo verify`); an
   invalid or unrecognised project/bundle exits 1. Missing GPU/compiler is
   informational, not an error. `--json` prints the compact JSON report on
   stdout.
4. **`nyxo deploy <path> [-o DIR] [--name NAME] [--aot]`** builds a
   deployment bundle from a project directory (uses `nyxo.json` entry) or a
   single `.nyx`/`.py` file:
   - output defaults to `dist/<name>`; a non-empty existing output directory
     is refused (no `--force` in this pass);
   - payload is copied to `app/` preserving relative paths. For projects,
     hidden files/directories, `tests/` (top level), `dist`, `.nyxo`,
     `.git`, `node_modules`, `target`, `nyxo-target`, `__pycache__`,
     `nyxo.json`, `nyxo-deploy.json` and top-level `README.md` are excluded;
     symlinks are rejected with an explicit error;
   - every payload file's size and SHA-256 is recorded in
     `nyxo-deploy.json` (`format: "nyxo.deploy"`, `format_version: 1`, plus
     `name`, `entry`, `description`, `aot`, `nyxo_version`, `launchers`,
     `files`, `executable`);
   - `run.cmd` and `run.sh` launchers invoke `nyxo run app/<entry>` (or the
     native executable when `--aot` succeeded);
   - `--aot` compiles the entry with the existing typed-SSA native backend
     into `app/<name>[.exe]` and records it as `executable` (root-relative
     path). If no C compiler is available or compilation fails, the command
     exits 1 with the backend's error and clears the output directory (no
     partial bundle, no silent fallback).
5. **`nyxo verify <dir>`** re-reads `nyxo-deploy.json`, rejects malformed
   manifests, unsafe/duplicate paths, missing files, size mismatches,
   SHA-256 mismatches, a missing/unexpected executable entry, a missing
   entry, and any unlisted extra file under `app/`, exiting 1 with the first
   failure. `sha256_hex` is a small public wrapper over the existing
   dependency-free SHA-256 implementation in `crates/nyx_runtime/src/crypto.rs`.

## Tests

- `crates/nyx_runtime/src/tooling.rs` unit tests (5): `derive_name`,
  `validate_name`, manifest roundtrip and rejection cases, `safe_relative`
  traversal rejection, SHA-256 known vector.
- `crates/nyxo_cli/tests/tooling.rs` integration tests (8): scaffold runs and
  passes `nyxo test` and `doctor`; name rules and empty existing directory;
  project deploy + launchers + verify + doctor bundle check; nested sources
  and resources with exclusions; single-file deploy, default output, tamper
  detection (size, SHA-256, missing, unlisted file, manifest traversal);
  `--aot` either builds a verified executable or fails explicitly and leaves
  no partial bundle; invalid inputs/manifests/names and usage errors; doctor
  human/JSON output, path errors, unknown options and help text.

## Consequences

- The CLI now has working project creation, environment diagnostics,
  packaged deployment and integrity verification without new dependencies.
- SHA-256 checksums provide **integrity**, not authenticity: there is no
  signing or trusted-key verification, so a bundle whose manifest and files
  are both replaced would verify. This is documented rather than implied.
- A non-AOT bundle requires `nyxo` on `PATH` at run time; it is a portable
  source bundle with launchers, not a standalone binary. Native standalone
  output still depends on the ADR-0010 AOT subset and a host C compiler.
- Single-file deployment copies only that file (local imports are not
  resolved); use a project directory for multi-file payloads.

## Alternatives considered

- Implementing the full `nyxo.toml` package manager / lockfile / registry:
  rejected for this pass — no offline registry, high risk of half-working
  packaging claims; the JSON manifest + bundle is real end-to-end.
- Emitting a zip/tar archive for bundles: rejected — a directory bundle is
  directly inspectable and verifiable without adding a compression/archive
  dependency; no archive-extraction attack surface is added.
- Signing bundles: deferred — no key management or trust store exists, and
  claiming signature verification without one would be misleading.
- Adding `--force` to overwrite output: rejected for safety; callers choose a
  fresh directory.

## Limitations

- No `nyxo.toml`, dependency resolution, lockfile, package cache, registry,
  publishing, `nyxo dev`, `nyxo doc`, `nyxo bench` or `nyxo lsp`/`dap` CLI
  subcommands in this pass.
- `nyxo new` writes a fixed template; no interactive prompts or templates.
- `nyxo doctor` checks project/bundle structure, not PATH/cache permissions
  or installer state (the Phase 9 acceptance item).
- `--aot` inherits the ADR-0010 subset limits and is unavailable on the
  reference host (no C compiler installed); the non-AOT path and explicit
  AOT failure are what is exercised locally.
- Bundle format version 1 is not a stable cross-version interchange promise.
