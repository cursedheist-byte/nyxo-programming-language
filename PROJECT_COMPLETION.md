# NYXO Project Completion Record

This document is the current summary of what exists in this repository and
which checks were actually executed. Historical `SESSION_*_LOG.md` /
`SESSION_*_PLAN.md` files, the earlier 2026-06-13 revision of this record
(preserved in git history), and the frozen protocol artifacts remain history;
they are not the current inventory. The full Project Eternity evidence,
numbers, hashes and limitations are in
[`docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md`](docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md).

Last updated: **2026-12-29** (Project Eternity, Protocol 6.0, website).

## 1. Evidence policy

- "Pass" means the named command completed with exit code 0 in this workspace
  on the reference host.
- "Implemented" means working code exists and is covered by automated tests or
  recorded executed probes; "Partial" means a documented subset; "Unavailable"
  means an explicit error or a component that is not compiled/tested.
- No CPython parity, PyTorch parity, CUDA capability or production-readiness is
  claimed beyond the tests and protocols cited here.
- Historical protocol evidence is never rewritten. All Project Eternity
  benchmark output is in new Protocol 6.0 artifacts (`*_m6`, `raw_m6`).

## 2. Current inventory

### Language core and execution tiers

- Rust workspace (`Cargo.toml`) with twelve library/CLI crates:
  `nyx_runtime`, `nyxo_cli`, `nyx_frontend`, `nyx_uir`, `nyx_tensor`,
  `nyx_autograd`, `nyx_nn`, `nyx_aig`, `nyx_agents`, `nyx_media`, `nyx_data`,
  `nyx_json`; plus the benchmark-only `benchmarks/ai/harness` member.
- Tree-walking interpreter (Tier 0), bytecode VM (Tier 1), integer
  specialisation (Tier 2) and native x86-64 JIT for hot pure-integer functions
  and loops (Tier 3, default). `nyxo run/profile/check` expose the tiers.
- Typed-SSA native compiler (`nyx_frontend`) and the unified typed-SSA
  compiler/runtime `nyx_uir`: verifier, reference evaluator, SSA interpreter,
  optimiser with broadcast-aware cost checking, memory planning, standalone
  MASM/COFF AOT backend (`ml64` + GNU `ld` + MinGW CRT, no C compiler needed),
  tiered JIT (profiling, guards, deopt, bounded cache, interpreter fallback),
  legacy-IR and `nyx_aig` bridges, and the observable strategy/coverage layer.
- BigInt integer model, classes/objects, exceptions, containers, closures,
  generators/iterators, modules and the implemented stdlib/import set. Full
  CPython standard-library coverage is not claimed.

### CLI

`nyxo` implements `run`, `profile`, `check`, `coverage`, `strategy`,
`build --aot`, `build` (parse/check only), `fmt` (parse-validating identity
formatter), `test`, `new`, `doctor`, `deploy`, `verify`,
`ai init|check|devices|doctor|benchmark|train|infer`, `repl` and `version`.
The earlier note in the June 2026 record that no AI integration runtime existed
is obsolete: Mission 4 added the high-level `nyxo.ai` package and `nyxo ai`
commands, and Mission 5 added UIR/strategy/coverage. `@web` and `@database`
directives remain unimplemented; deploy bundles provide SHA-256 integrity, not
signatures.

### AI stack (native, CPU-first)

- `nyx_tensor`: dtypes, views/broadcasting, AVX1/scalar runtime dispatch,
  packed-B GEMM microkernel and work-sharing pool, tensor ops, explicit
  OpenCL 1.1 buffer/ops API.
- `nyx_autograd`: reverse-mode autograd, gradient accumulation, `no_grad`,
  broadcast gradients and finite-difference `gradcheck`; no higher-order
  gradients.
- `nyx_nn`: layers, losses, optimisers, schedules, Trainer with checkpoint /
  dropout-state resume, LoRA, BPE tokenizer, `CausalLM` (RoPE, MHA/GQA,
  SwiGLU, KV cache), plain-tensor inference engines, weight-only INT8/INT4
  quantisation, Safetensors, GGUF subset (F32/F16/BF16/Q8_0), ONNX subset and
  executor, partial Hugging Face Llama-subset config/state-dict loader.
- `nyx_aig`: graph optimiser, compiled CPU executor, explicit OpenCL 1.1 f32
  graph subset, UIR bridge (`run_uir`, `NYXO_AIG_BACKEND=uir|unified`).
- `nyx_agents`: Mock/Echo and OpenAI-compatible providers, retry/rate-limit/SSE
  streaming, tools with schemas, budgets, approvals, path confinement and
  redacted audit logs, workflows, memory, RAG/retrieval, exact `VectorIndex`,
  from-scratch HNSW-style `AnnIndex`. Hosted LLM calls and external vector DB
  adapters are untested/absent.
- `nyx_media`: PNG/BMP/PPM image decode/encode/ops, WAV, FFT/STFT/log-mel/MFCC,
  AVI video subset; no ASR/TTS and no JPEG/GIF/WebP/MP3/FLAC/Opus.
- `nyx_data`: columnar table engine with CSV/JSONL, typed columns, filter,
  stable sort, group-by, hash join and deterministic split; no Parquet/Arrow/
  SQL/out-of-core.
- `nyxo.ai`: high-level four-line workflow (`Sequential`, `compile`,
  `Dataset`, `fit`) with real optimiser updates, metrics, checkpoints and
  reload, plus lower-level `nyx_ai` training APIs. `nyxo.ai` runs on the
  interpreter/VM tier and does not lower to UIR or native AOT. Mission 4
  examples A-F in `examples/ai/mission4/` were refreshed with the Project
  Eternity release binary and all pass.

### Compiler/runtime and AI benchmarks

- Language-level tiered/AOT benchmarks are reported separately in
  `benchmarks/NYXO_PERFORMANCE_REPORT.md`: Tier 3 JIT 10.009x geomean over the
  frozen original 0.1.0 interpreter (17/18 faster); native AOT 18/18 wins over
  optimised C++ (geomean 2.023x on the 31-run set, 2.028x on the 101-run
  confirmation) with the documented static-subset caveats.
- Current AI/compiler Protocol 6.0 (Project Eternity): **25/25 rows valid,
  307/307 row checks, 9/9 global checks, 9/9 audit checks, `audit_ok=true`,
  0 INVALID**, 8/8 campaign steps exit 0. Strict scorecard: **6 NYXO WIN / 12
  NYXO LOSS / 6 STATISTICAL TIE + 1 NYXO-ONLY**, where two `mlp_relu` wins are
  caused by a disclosed bimodal Python reference anomaly and are **not cited
  as NYXO wins** (honest non-anomalous matched record: 4 WIN / 12 LOSS / 6
  TIE). Tier geomeans: runtime 0.5480 (n=5), native 14.2786 (n=2), end-to-end
  1.0627 (n=1), integrated 0.7184 (n=16). No cross-tier pooled score and no
  GPU rows.
- Frozen Protocol 5.0 baseline: 25/25 valid, **5 WIN / 19 LOSS / 0 TIE + 1
  NYXO-ONLY**, tier geomeans runtime 0.2876, native 14.3542, end-to-end
  0.6049, integrated 0.4435. Protocols 2.5/3.0/4.0 and all historical reports
  remain byte-identical for their own rows.
- Project Eternity code changes (commit `0894692`) added direct F64 slice
  kernels, a tiled vector-slot fused elementwise evaluator, broadcast-aware
  fusion cost checks and reusable interpreter phi storage. Same-campaign
  Protocol 6.0 pairs: all 9 fingerprints bit-identical; UIR/fused faster on 3
  (`fused_elementwise` -60.40%, `elem_chain` -27.75%, `mlp_relu` -17.21%) and
  slower on 6 (matmul +46.62%, LayerNorm +6.49%, RMSNorm +5.45%, embedding
  +3.92%, attention +2.53%, softmax +0.53%).

### Website

- Static site under [`website/`](website/index.html): Overview, Docs,
  Examples, Benchmarks, Comparisons & limits and 404, with local CSS/JS, SVG
  favicon and OG card, canonical/OG/Twitter metadata, JSON-LD, sitemap.xml,
  robots.txt, web manifest and `.nojekyll`. No external scripts, fonts,
  analytics, ads or backlinks.
- Built from frozen JSON by `website/tools/build_site.py`; static validator
  `website/tools/validate_site.py` passes (6 pages, metadata/JSON-LD, links,
  anchors, sitemap/robots, manifest, all 25 Protocol 6.0 rows). Local headless
  Chromium QA passed at desktop and 390px mobile widths with 0 console errors,
  0 failed requests, 0 horizontal overflow, working mobile menu, copy button,
  and anchor navigation.
- Deployment status: live at
  <https://cursedheist-byte.github.io/nyxo-programming-language/> from an
  orphan `gh-pages` branch (commit `3bf0b7cd9cfad8ba4f3e2eba2470e47e3a5ab695`)
  pushed to `origin`. At final verification the GitHub API reported
  `private=false` and `has_pages=true`; the root URL and all checked pages,
  assets, sitemap, robots and manifest returned HTTP 200 with SHA-256 matching
  the local files, and a missing path returned the custom 404 page with
  `noindex,follow` (`E:/nyxo-target/scratch_eternity/live_site_check.log`).

### VS Code extension and distribution

- `editors/vscode` compiles with `npm run compile` and has a headless smoke
  harness; a `.vsix` was produced and installed in an earlier session. No live
  VS Code GUI session was tested.
- Release binaries built on the reference host: `nyxo.exe` 20,386,398 B,
  SHA-256 `5b95b3d527b92aa38825ad5f2262845167f667f6783a37ae393dd42b5ba343ec`;
  `nyx_ai_bench.exe` 4,491,787 B, SHA-256
  `8ad67a85fcda921ca1f0ba59c4340b7e4e152c4260f9bc8b2986570c184636a5`.
  Frozen historical `release/nyxo.exe` (14,569,919 B, SHA-256
  `ac77afc6d4441a0de621b69ff41232e334e46a5883c6c7b4f620d4e8d942db13`) is
  untouched. No Windows installer or packaged release archive is produced.

## 3. Checks executed for Project Eternity (2026-12-29)

- `cargo test --offline --workspace -j 1`: exit 0, **507 passed, 0 failed, 0
  ignored** across 71 result lines (`E:/nyxo-target/scratch_eternity/full_test_final.log`).
- `cargo fmt --all -- --check`: exit 0 (run during the optimization/build
  sequence).
- Release builds of `nyxo_cli` and `nyx_ai_bench`: exit 0
  (`E:/nyxo-target/scratch_eternity/build_release_final.log`).
- Four-line workflow release probe (`E:/nyxo-target/scratch_eternity/eternity_probe/`):
  99 parameters, 4/4 parameter tensors changed, loss 1.110178 -> 0.000506,
  accuracy 0.3333 -> 1.0, checkpoint reload identical predictions/loss,
  separate-process inference loaded on CPU, probabilities sum 1.0, body and
  header tamper rejected, missing checkpoint rejected, exit 0.
- Mission 4 examples A-F refreshed with the release binary: all exit 0 and
  `ok=True`, CLI inference checks pass, overall PASS
  (`examples/ai/mission4/results/EXAMPLES_M4_RESULTS.md`).
- Protocol 6.0 campaign and audit: 8/8 steps exit 0, 25/25 rows valid,
  307/307 row checks, 9/9 global, 9/9 audit, `audit_ok=true`; frozen artifacts
  and hashes are listed in the final report and protocol document.
- Website static validation and local headless Chromium QA: PASS as described
  above.

The June 2026 record's language/CPython differential suites and corpus runs
remain historical evidence in git history and the reports under `docs/`; they
were not re-executed for Project Eternity.

## 4. Known limits

- No CUDA compilation/testing (GT 730 is compute capability 2.1, unusable for
  CUDA). OpenCL 1.1 is inference-only for raw tensor ops and an explicit f32
  graph subset; it is not integrated with autograd, training, UIR or `nyxo.ai`.
- No C/C++ compiler on the host: legacy C AOT and `nyxo deploy --aot` cannot
  run; UIR MASM AOT works for the scalar subset.
- Unavailable references/packages include PyTorch, TensorFlow, JAX, PEFT,
  Transformers, Python `onnx`, FAISS, hnswlib, LangChain, LangGraph,
  llama.cpp, Polars, PyArrow, DuckDB, scipy, PyAV, CuPy and pyopencl. OpenCV
  5.0.0, ffmpeg 9.0.1, Pillow 12.3.0, pandas 3.0.5, ONNX Runtime 1.30.0 and
  RapidOCR 1.2.3 are installed but not used by Protocol 6.0. No hosted LLM API
  key exists, so the OpenAI-compatible adapter is tested only against local
  servers/fixtures.
- UIR AOT/JIT are scalar-subset only; no GPU backend; `nyxo.ai`/training are
  not lowered to UIR; the UIR interpreter still loses to CPython on measured
  scalar/BigInt loops and fused/unfused `elem_chain` still loses to NumPy.
- Measurements come from one shared offline Windows 10 host (i7-3770, 4C/8T,
  AVX1 only, ~16 GiB RAM), with no energy counters; shared-host noise is
  disclosed, one earlier Protocol 6.0 campaign was superseded, and the Python
  MLP reference anomaly is disclosed.
- Licence remains unresolved.

## 5. Key documents

- [`docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md`](docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md)
  — full Project Eternity 30-topic report, evidence, checksums and limits.
- [`docs/ai/NYXO_PROJECT_OMEGA_FINAL_REPORT.md`](docs/ai/NYXO_PROJECT_OMEGA_FINAL_REPORT.md)
  — frozen Mission 5 report (Protocol 5.0).
- [`benchmarks/ai/AI_BENCHMARK_PROTOCOL_6.md`](benchmarks/ai/AI_BENCHMARK_PROTOCOL_6.md)
  and [`benchmarks/ai/MISSION_6_SCORECARD.md`](benchmarks/ai/MISSION_6_SCORECARD.md)
  — frozen Protocol 6.0 rules, results and audit.
- [`docs/ai/STATUS.md`](docs/ai/STATUS.md) and
  [`docs/ai/BENCHMARKS.md`](docs/ai/BENCHMARKS.md) — component matrix and
  benchmark interpretation.
- [`docs/adr/0028-project-eternity-optimizations-protocol-6.md`](docs/adr/0028-project-eternity-optimizations-protocol-6.md)
  — architecture decision record for this phase.
