# ADR-0028: Project Eternity optimizations, Protocol 6.0 and public website

- **Status:** Accepted (implementation record). Optimizes the Mission 5 UIR
  fused-elementwise and interpreter hot paths, adds frozen Protocol 6.0 with
  an explicit contamination/rerun disclosure, adds the static website and
  reconciles current documentation. Does not modify ADR-0027's architecture,
  any frozen Protocol 2.5/3.0/4.0/5.0 artifact, or the frozen
  `release/nyxo.exe`.
- **Date:** 2026-12-29
- **Deciders:** NYXO program (Project Eternity)
- **Related:** [ADR-0011](0011-ai-hardware-backend.md),
  [ADR-0013](0013-ai-graph-optimization-and-benchmarks.md),
  [ADR-0014](0014-nyxo-gpu-backend.md),
  [ADR-0025](0025-ai-performance-mission-3-protocol-3.md),
  [ADR-0026](0026-high-level-ai-workflow-mission-4-protocol-4.md),
  [ADR-0027](0027-unified-compiler-runtime-mission-5-protocol-5.md).

## Context

Mission 5 delivered a working unified typed-SSA compiler/runtime (`nyx_uir`),
but its frozen Protocol 5.0 measurement exposed concrete performance gaps:
the UIR scalar interpreter took 84.1705 ms vs CPython 17.30525 ms
(S = 0.2056), BigInt factorial-50 took 0.03405 vs 0.0074 ms (S = 0.2173),
F64 `elem_chain` unfused/fused took 2.4134/3.27475 vs 0.552/0.54735 ms, and
fusion itself was **35.69% slower** than unfused execution with bit-identical
results. Seven of eight AIG legacy-vs-UIR pairs were also slower. The Mission
5 tree passed 505 workspace tests, but Project Eternity was asked to make real
compiler/runtime improvements, re-measure them in a new frozen protocol
without touching historical artifacts, and build an accurate public website.

The reference host is unchanged: Windows 10 Pro x86_64 build 19045, Intel
i7-3770 (4 cores / 8 logical CPUs, AVX1 only, no AVX2/FMA), 17,133,076,480 B
RAM, no usable CUDA GPU (GT 730, compute capability 2.1, OpenCL 1.1 only), no
C/C++ compiler, offline; Python 3.14.7 with NumPy 2.5.2/OpenBLAS 0.3.34,
ONNX Runtime 1.30.0, pandas 3.0.5, Pillow 12.3.0, OpenCV 5.0.0, ffmpeg 9.0.1
and RapidOCR 1.2.3; PyTorch, TensorFlow, JAX, PEFT, Transformers, FAISS,
hnswlib, LangChain, llama.cpp, Polars, PyArrow, DuckDB, SciPy, PyAV, CuPy and
pyopencl are not installed.

## Decision

### 1. Targeted UIR and tensor optimizations (commit `0894692`)

Eight files changed (+878/-12): `nyx_tensor` (`lib.rs`, `ops.rs`,
`nn_ops.rs`, tests) and `nyx_uir` (`eval.rs`, `interp.rs`, `opt.rs`, tests).

- **Direct F64 tensor slices/kernels.** Add borrowed contiguous
  `Tensor::as_f64_slice`/`as_f64_slice_mut` and direct F64 scalar binary/unary
  paths (`scalar_op`, `unary_map`, `map_f64`), avoiding per-element dtype
  dispatch while preserving the existing generic fallback for non-contiguous
  or non-F64 tensors.
- **Tiled vector-slot fused-elementwise evaluator (`nyx_uir::eval`).** Add
  `compile_vec_ops` and `eval_fused_tiled_slots` (tile size 256, at most 64
  slots) that compile supported `FusedElementwise` expression trees into flat
  slot operations and evaluate contiguous F64 tiles with borrowed input slices
  and direct output writes. Unsupported forms fall back to the existing
  recursive tree evaluator. Semantics are unchanged and covered by
  bit-identical fingerprint checks.
- **Broadcast-aware fusion cost check (`nyx_uir::opt`).** Automatic fusion is
  declined when any leaf input requires multi-dimensional broadcasting, since
  that makes the single fused loop pay per-element index arithmetic that the
  dedicated strided kernels avoid. Same-shape and scalar-broadcast chains
  remain fusible. Fusion eligibility still requires F64, non-quantised,
  single-use producers in the same block.
- **Reusable interpreter phi storage (`nyx_uir::interp`).** Replace the
  per-back-edge `HashMap<ValueId, Value>` allocation with a reusable
  `Vec<Value>` and `prepare_phis`; the interpreter loop installs phi values by
  index. Missing incoming values still error explicitly.
- **Tests.** Add two new `nyx_uir` integration tests
  (`fused_evaluator_handles_borrowed_scalar_broadcast_and_f32_leaves` and
  `fusion_cost_model_skips_multi_dim_broadcast_but_keeps_scalar_broadcast`),
  extend an existing `nyx_tensor` test with F64 slice/view accessor assertions,
  and exercise the reusable phi buffer through existing loop/recursion tests.
  Workspace total rises from 505 to 507 passed, 0 failed, 0 ignored across 71
  result lines.

These optimize UIR tensor and interpreter paths; they do not add new IR
instructions, change AOT/JIT scalar-subset coverage, lower `nyxo.ai`/training
to UIR, or add a GPU backend. `elem_chain` remains slower than NumPy even
though fusion now beats unfused.

### 2. Protocol 6.0: new frozen post-optimization campaign

A new protocol re-measures the 25 `m5.*` workload rows unchanged, avoiding
re-labeling or rewriting Protocol 5.0. It pins
`benchmarks/ai/python_baseline_m5.py` as the external reference and executes
it fresh inside each Protocol 6.0 block; raw reference files keep the
`python_m5` suffix and `protocol: "5.0"` field intentionally. Protocol 6.0
uses 4 fresh ABBA blocks, 30 measured reps/run (120 pooled samples/side), the
same strict bootstrap-CI + Mann-Whitney U classification (ties are never
wins; NYXO-ONLY rows are never wins/losses), no outlier trimming, and an
independent comparator/auditor. New artifacts only: `*_m6` files and
`results/raw_m6/`; historical protocols/outputs are hash-checked and
untouched.

Frozen outcome: 25/25 rows valid, 307/307 row checks, 9/9 global checks, 9/9
audit checks, `audit_ok=true`, 0 INVALID, 8/8 campaign steps exit 0. Strict
verdicts: **6 WIN / 12 LOSS / 6 TIE + 1 NYXO-ONLY** over 24 matched rows.
Tier geomeans: runtime 0.548002 (n=5), native 14.278561 (n=2), end-to-end
1.062716 (n=1), integrated 0.718364 (n=16). The two `mlp_relu` wins are
caused by a bimodal Python reference timing anomaly (0.6-39.3 ms samples) and
are not cited as NYXO wins; the honest non-anomalous matched record is 4 WIN /
12 LOSS / 6 TIE. All 9 supplementary pairs remain bit-identical; UIR/fused is
faster on 3 pairs (`fused_elementwise` -60.40%, `elem_chain` -27.75%,
`mlp_relu` -17.21%) and slower on 6.

The frozen `raw_m6/` directory is the second complete Protocol 6.0 campaign;
an earlier complete campaign was superseded after showing the same MLP
anomaly and concurrent desktop/browser load. Both campaigns used the same
binaries and scripts; every row of the frozen campaign is reported without
row-level selection. Shared-host noise also moved unchanged rows across
campaigns; cross-campaign deltas are disclosed as not a controlled
single-process A/B.

### 3. Static public website and documentation

Add `website/` generated by `website/tools/build_site.py` from frozen
Protocol 6.0/5.0 JSON and Mission 4 example results: `index.html`,
`docs.html`, `examples.html`, `benchmarks.html`, `comparisons.html`,
`404.html`, `sitemap.xml`, `robots.txt`, `site.webmanifest`, `.nojekyll`,
local CSS/JS, SVG favicon and OG card. No trackers, external fonts, external
scripts, sponsored links or invented rankings. Pages use canonical/OG/Twitter
metadata, JSON-LD, breadcrumbs, skip links and mobile navigation; `404.html`
uses root-relative `/nyxo-programming-language/...` asset links and
`noindex,follow`. `website/tools/validate_site.py` checks static
requirements, internal links/anchors, sitemap/robots/manifest and all 25
Protocol 6.0 row IDs. Local headless Chromium QA passed at desktop and 390 px
mobile widths with 0 console errors, 0 failed requests, 0 horizontal overflow,
working mobile navigation, copy buttons, anchor navigation and 404 metadata.

An orphan `gh-pages` branch with the built site was pushed to `origin`
(commit `3bf0b7cd9cfad8ba4f3e2eba2470e47e3a5ab695`). GitHub Pages was then
enabled for the repository; at final verification the GitHub API reported
`has_pages=true` (`private=false`), the public URL
`https://cursedheist-byte.github.io/nyxo-programming-language/` returned
HTTP 200, all 15 checked URLs matched the local files by SHA-256, and a
missing path returned the custom 404 page with `noindex,follow`. Live status
was recorded only after that verification.

### 4. Verification and truthful evidence

- `cargo fmt --all -- --check` exits 0.
- `cargo test --offline --workspace -j 1` exits 0: **507 passed, 0 failed,
  0 ignored** across 71 result lines.
- Release CLI and harness builds exit 0: `nyxo.exe` 20,386,398 B SHA-256
  `5b95b3d527b92aa38825ad5f2262845167f667f6783a37ae393dd42b5ba343ec`;
  `nyx_ai_bench.exe` 4,491,787 B SHA-256
  `8ad67a85fcda921ca1f0ba59c4340b7e4e152c4260f9bc8b2986570c184636a5`.
- Four-line workflow probe with the rebuilt release binary: 99 parameters,
  4/4 tensors changed, loss 1.110178 -> 0.000506, accuracy 0.3333 -> 1.0,
  checkpoint reload identical predictions/loss, separate-process inference
  loaded, body/header/missing checkpoint errors correct, exit 0.
- Mission 4 examples A-F refreshed with the release binary; all exit 0 and
  `ok=True`, CLI inference checks pass, overall PASS.
- Protocol 6.0 campaign/audit: 25/25 rows, 307 checks, `audit_ok=true`.
- Website static validator PASS; local headless browser QA PASS as above.

## Consequences

**Positive.** Fusion now helps rather than regresses its target `elem_chain`
pair; interpreter `sum_loop` improves from 84.17 to 51.24 ms and BigInt
factorial from 0.03405 to 0.0266 ms; `fused_elementwise` UIR is 60.40% faster
than legacy AIG. The new protocol preserves all historical evidence and makes
contamination, noise and non-wins explicit. The website is generated from
frozen JSON and cannot silently drift from the audited numbers.

**Negative / limits.** Most matched rows still lose or tie: UIR and fused
scalar/tensor paths remain slower than CPython/NumPy, 6 of 9 internal pairs
are slower on the UIR side, and training/`nyxo.ai` still do not lower to UIR.
CUDA is still not compiled/tested; no C compiler exists for legacy C AOT;
OpenCL is inference-only and not integrated into UIR/autograd/training.
Protocol 6.0 has no GPU, C++/Rust or DL-framework baselines; no hosted LLM API
key exists; no energy counters are available. Shared-host noise and the
Python MLP anomaly require careful reading of the frozen rows. The website is live on
GitHub Pages and verified byte-identical to the local build; it remains a
static site that must be rebuilt and re-verified when its frozen inputs change.

**Neutral.** The 25 workload IDs retain the `m5.` prefix as stable identifiers;
the pinned reference retains its `python_m5`/`protocol: "5.0"` metadata inside
the new campaign. Protocol 6.0 is authoritative for its own rows only and does
not erase Protocol 5.0's historical results.

## Alternatives considered

1. **Rewrite Protocol 5.0 in place.** Rejected: frozen historical evidence
   must remain byte-identical; a new versioned protocol with fresh raw data is
   required.
2. **Report only the improved rows or the strict scorecard without anomaly
   disclosure.** Rejected: both MLP wins and optimistic interpretation of
   moved unchanged rows would be misleading. All rows and the rerun/anomaly
   disclosure are reported.
3. **Extend fusion to every shape or force-fuse F32 chains.** Rejected:
   multi-dimensional broadcast leaves slow the fused loop, and F32 fusion can
   change rounding; the cost check declines such chains.
4. **Replace the recursive fused evaluator entirely.** Rejected: unsupported
   expression forms need the existing fallback; tiling is used only for the
   compiled vector-slot subset.
5. **Publish a hand-maintained site or claim a live URL before verification.**
   Rejected: the site is generated from frozen JSON, and live status was
   claimed only after GitHub reported `has_pages=true` and every checked URL
   matched the local bytes.

## Revisit criteria

Revisit when (a) a C/C++ compiler or usable CUDA GPU is available, allowing
more matrix rows or native C AOT; (b) a reference DL framework (PyTorch,
TensorFlow, JAX) or GPU benchmark framework is installed offline; (c) the
interpreter/fused evaluator is extended to F32 or arbitrary broadcasts with a
new cost model; (d) training/`nyxo.ai` is lowered to UIR or AOT; (e) the
website content, canonical base URL or deployment changes, requiring a
rebuild, push and fresh live byte-identity verification and record.

## References

- [`AI_BENCHMARK_PROTOCOL_6.md`](../../benchmarks/ai/AI_BENCHMARK_PROTOCOL_6.md),
  [`benchmark_protocol_m6.json`](../../benchmarks/ai/benchmark_protocol_m6.json),
  [`MISSION_6_SCORECARD.md`](../../benchmarks/ai/MISSION_6_SCORECARD.md)
- [`results/comparison_m6.md`](../../benchmarks/ai/results/comparison_m6.md),
  [`results/comparison_m5.md`](../../benchmarks/ai/results/comparison_m5.md)
- [`docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md`](../NYXO_PROJECT_ETERNITY_FINAL_REPORT.md)
- [`website/`](../../website/index.html) and
  [`website/tools/build_site.py`](../../website/tools/build_site.py)
- ADR-0027 and the frozen Mission 5 report
  [`docs/ai/NYXO_PROJECT_OMEGA_FINAL_REPORT.md`](../ai/NYXO_PROJECT_OMEGA_FINAL_REPORT.md)
