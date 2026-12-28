# ADR-0024: Omniversal P13 - security hardening and deterministic fuzz-style regression tests

- **Status:** Accepted (implementation record). Hardens existing parsers,
  transports, tool policies, bundle verification and media encoders without
  new dependencies or public API breaks. No benchmark or protocol change
  (protocol 2.5 data remains authoritative).
- **Date:** 2026-12-28
- **Deciders:** NYXO security / Omniversal program
- **Related:** [ADR-0018](0018-agent-transport-streaming-ann-hardening.md),
  [ADR-0022](0022-cli-project-deploy-and-doctor.md),
  [ADR-0023](0023-vscode-extension-cli-integration.md).

## Context

The Omniversal program completed the functional AI platform layers (P1-P12)
and is closing with a security pass over the code paths that consume
untrusted input: JSON, CSV/JSONL, image/WAV/zlib decoders, HTTP response
framing, URL/header construction for outbound providers, tool policy and
audit redaction, and deployment-bundle verification. The build host is
offline with no new crates allowed, so fuzz coverage must be deterministic and
self-contained (fixed seeds, fixed corpora, no external fuzzers).

The audit was code-review driven and found no confirmed exploitable memory
unsafety (all crates are safe Rust). It did find several hardening gaps and
one class of debug-build panic on hostile metadata:

1. `Wav::encode_pcm16` computed `block_align` as `u16` multiplication and
   `byte_rate` as `u32` multiplication; a decoded WAV with 65,535 channels or
   a huge sample rate panics in debug builds. `resample_linear` computed the
   output allocation without a bound, so a one-frame WAV at sample rate 1
   resampled to a huge rate could attempt an enormous allocation.
2. `TcpHttpTransport` forwarded caller-supplied `Host`,
   `Content-Length`, `Transfer-Encoding` and `Connection` headers (framing
   override) and accepted non-token header names and fragments/odd URLs.
3. `decode_chunked` used `size + 2` (overflow on `usize::MAX`) and did not
   require CRLF after chunk data. `parse_http_response` accepted status codes
   outside 100-999.
4. `SandboxPolicy::allow_network` was not enforced: a Network-capability tool
   attached to a sandbox with `allow_network=false` could still run.
5. Audit redaction checked raw lowercase substrings, missing hyphenated /
   dotted / spaced secret keys (`api-key`, `X-API-Key`, `api.key`,
   `set-cookie`) and `passwd`/`pwd` spellings.
6. `verify_bundle` followed symlinks via `fs::read`; a bundle file symlink
   pointing at outside content with a matching hash (or `app` itself being a
   symlink) was not rejected.

## Decision

Fix the gaps in place and lock them in with deterministic tests:

1. **HTTP framing and transport (`nyx_agents/src/provider.rs`,
   `winhttp.rs`).**
   - Add shared `validate_http_headers` (rejects empty names, bytes
     `<= 0x20`/`>= 0x7f`/`:` in names, and CR/LF/NUL in values) and
     `is_reserved_request_header` (`host`, `content-length`,
     `transfer-encoding`, `connection`); both WinHTTP and TCP transports use
     them, and the TCP transport validates every caller header but never
     forwards transport-owned framing headers.
   - `parse_http_url` and `parse_http_url_any` reject empty URLs, whitespace
     and control characters, userinfo, unbracketed IPv6, invalid ports,
     fragments (stripped instead of sent), `?`-only query (normalised to
     `/?...`) and hostnames outside `[A-Za-z0-9._-]` (IPv6 literals are
     limited to hex digits, `:`, `.`, `%`). The `Host` header is always
     derived from the parsed host/port.
   - `decode_chunked` checks `data.len() < 2 || size > data.len() - 2`
     before slicing and requires CRLF after chunk data.
   - `parse_http_response` requires a three-digit status in `100..=999`.
2. **Tool policy and audit (`nyx_agents/src/tools.rs`).**
   - `sensitive_key` normalises `-`, `.` and spaces to `_`, lowercases, and
     adds `passwd`, `cookie`, `pwd`/`_pwd` in addition to the existing
     secret markers, so `api-key`, `X-API-Key`, `api.key`, `set-cookie` and
     `user_pwd` redact while benign names (`query`, `computer`, `keyboard`,
     `monkey`) survive.
   - `SandboxPolicy::allow_network` is enforced when a sandbox is attached:
     registration/`set_policy` rejects a Network-capability tool against a
     sandbox with `allow_network=false`, and `execute_deferred` re-checks at
     runtime (returning `PermissionDenied`). A policy without a sandbox still
     relies on the explicit Network capability grant.
3. **Bundle verification (`nyx_runtime/src/tooling.rs`).**
   - `check_bundle_file` walks each manifest path component with
     `symlink_metadata`, rejects symlinks at any component, requires
     intermediate components to be real directories and the final component
     to be a regular file before reading.
   - `verify_bundle` requires `app` itself to be a real non-symlink directory.
     Checksums remain integrity-only, not signatures.
4. **Media metadata hardening (`nyx_media/src/audio.rs`).**
   - `encode_pcm16` uses saturating multiplication for `byte_rate` and
     `block_align`.
   - `resample_linear` rejects non-finite/out-of-range frame counts, caps
     output at `MAX_RESAMPLE_FRAMES` (100,000,000 frames), uses
     `checked_mul` + `Vec::try_reserve_exact` and returns
     `MediaError::Format` on overflow/allocation failure.
5. **Deterministic regression suites (31 new `#[test]` functions, seeded
   xorshift PRNG, no dependencies).**
   - `crates/nyx_json/tests/json_fuzz_security.rs` (6 tests): depth limits,
     malformed documents, exact integer/escape handling, large flat inputs,
     seeded byte mutations and random alphabet strings, with
     parse/stringify round-trip checks for accepted values.
   - `crates/nyx_data/tests/data_fuzz_security.rs` (7 tests): malformed CSV
     and JSONL, round-trips, seeded mutations, nested-JSONL stack safety.
   - `crates/nyx_agents/tests/security_hardening_test.rs` (10 tests):
     `allow_network` enforcement, hyphenated/dotted key redaction, sandbox
     traversal and symlink escapes, TCP header injection and reserved
     headers, URL rejection, chunked framing hostile cases and response-byte
     mutations, JSON Pointer edge cases, SSE chunk-boundary invariance,
     random SSE input and OpenAI stream delta splitting.
   - `crates/nyx_media/tests/media_fuzz_security.rs` (6 tests): malformed
     image headers/dimension limits, seeded PNG/BMP/PPM mutations with
     re-encode round-trip, hostile WAV metadata for `encode_pcm16` and
     `resample_linear`, malformed WAV headers, seeded WAV mutations, zlib/raw
     inflate hostile streams and seeded mutations with output-cap checks.
   - `crates/nyxo_cli/tests/tooling.rs` (+2 tests, 10 total): manifest path
     traversal/backslash/colon/empty/dot cases, duplicate paths, invalid
     SHA-256/length, negative/missing/float bytes, unlisted entry, unsafe
     entry, non-directory parent, AOT/executable consistency, missing or
     directory executable, `app` missing/non-directory, and (when the OS
     permits symlink creation) symlinked payload, unlisted symlink, `app`
     directory symlink, executable symlink and nested directory symlink.
     On Windows the symlink test ran all cases on the reference host (the
     harness skips explicitly if `symlink_file`/`symlink_dir` is denied).

## Consequences

- Hostile headers can no longer inject request smuggling headers or override
  framing through the TCP transport; both transports share one validator.
- Sandboxed agent tools cannot use the network unless the sandbox explicitly
  allows it, closing a policy bug.
- Deployment verification no longer follows links out of the bundle.
- Debug and release builds agree on hostile WAV metadata and overlarge
  resampling requests fail explicitly instead of allocating or panicking.
- Test count grows from 401 to 432 (see `docs/ai/STATUS.md`); the benchmark
  suite and protocol 2.5 measurements are unchanged.

## Alternatives

- **Add `proptest`/`cargo-fuzz`/`libfuzzer` dependencies:** rejected for this
  release (offline, zero-new-dependency policy, no nightly toolchain);
  deterministic seeded tests run on stable and are reproducible.
- **Reject trailing bytes after a zlib stream / trailing HTTP bytes:** not
  changed because existing consumers tolerate them and they are not a memory
  safety issue; can be tightened with a compatibility review.
- **Rely on filesystem canonicalisation for bundle verification:** rejected;
  canonicalisation follows symlinks and cannot detect a link whose target
  matches the manifest hash.

## Revisit criteria

- A real fuzzing harness becomes available in CI (then port the deterministic
  corpora into it).
- Symlinks must be permitted in bundles (then hash the link target text, not
  the followed file, and re-document).
- Process/OS-level sandboxing is introduced for tools (this ADR only closes
  the logical `allow_network` hole; it is not OS isolation).
- HTTP/2, redirects, proxies or chunked trailers are added to the transports,
  which would require broader framing tests.

## Residual risks

- No OS/container sandbox: tool sandboxing is path-canonicalisation
  confinement; a malicious in-process tool can still do anything the host
  process can.
- `nyx_json`, `nyx_data`, `nyx_media`, `nyx_agents` are safe Rust; panics on
  hostile input are DoS-class bugs, not memory corruption. The fuzz tests
  cover bounded deterministic corpora, not exhaustive proof.
- Media decoders enforce `MAX_IMAGE_PIXELS` and `MAX_RESAMPLE_FRAMES`, but
  `Vec` allocations inside a panic-free parser can still fail with an
  allocation abort under extreme memory pressure.
- `verify_bundle` checks integrity, not authenticity; an attacker who can
  rewrite both payload and manifest can produce a valid bundle.
- Concurrency primitives and the SHA-256 implementation were not part of this
  audit beyond existing round-trip/known-vector tests.
- Hosted-LLM and live VS Code-window behavior remain untested on this host
  (see STATUS.md).

## References

- `crates/nyx_agents/src/provider.rs`, `winhttp.rs`, `tools.rs`
- `crates/nyx_runtime/src/tooling.rs`
- `crates/nyx_media/src/audio.rs`
- New tests: `crates/nyx_json/tests/json_fuzz_security.rs`,
  `crates/nyx_data/tests/data_fuzz_security.rs`,
  `crates/nyx_agents/tests/security_hardening_test.rs`,
  `crates/nyx_media/tests/media_fuzz_security.rs`,
  `crates/nyxo_cli/tests/tooling.rs`.
- Baseline commits: `a46b698` (P12), `01fdb6a` (P11), `b05b13e` (P10).
