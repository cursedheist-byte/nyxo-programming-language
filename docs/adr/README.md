# Architecture decision records

ADRs record decisions that are expensive to reverse, the alternatives considered, and the conditions under which the decision should be revisited. They are normative for implementation unless a later ADR supersedes them.

Phase 0 records are **accepted for planning**; the project owner's formal sign-off and the license decision remain open.

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-implementation-language-rust.md) | Implement the compiler and runtime in Rust | Accepted for planning |
| [0002](0002-python-3-13-semantics-target.md) | Anchor compatibility to CPython 3.13 | Accepted for planning |
| [0003](0003-tiered-execution.md) | Tier 0 interpreter, Tier 1 Cranelift, Tier 2 LLVM, AOT | Accepted for planning; backend/tier naming superseded by ADR-0009 |
| [0004](0004-memory-model-refcount-cycle-gc.md) | Non-moving objects, reference counting, cycle collector, 16-byte values | Accepted for planning |
| [0005](0005-dialect-model-and-extensions.md) | `.py` strict Python; `.nyx` superset with constrained extensions | Accepted for planning |
| [0006](0006-ai-engine-python-sidecar.md) | AI training in a pinned Python/PyTorch sidecar | Accepted for planning; revisit after Phase 8 |
| [0007](0007-concurrency-single-threaded-semantics.md) | GIL-equivalent execution lock; opt-in checked parallelism | Accepted for planning |
| [0008](0008-upstream-reuse-and-licensing.md) | Upstream reuse, attribution, and proposed Apache-2.0 license | Proposed; owner approval required |
| [0009](0009-tiered-execution-implementation.md) | 0.1.0 implementation: Tier 0 tree-walker, Tier 1 bytecode VM (with slot frames and top-level loop promotion), Tier 2 integer specialization, Tier 3 x86-64 JIT, C AOT | Accepted (implementation record; supersedes ADR-0003 backend/tier naming) |
| [0010](0010-native-compiler-backend.md) | Native AOT compiler: typed SSA IR + optimization passes + C low-level codegen via clang 23.1.7, with embedded native runtime | Accepted (implementation record; amends ADR-0009 AOT row) |
| [0011](0011-ai-hardware-backend.md) | AI hardware backend: CPU-first with runtime AVX1/scalar dispatch; CUDA is an explicit compiled-out boundary | Accepted (implementation record; CUDA not compiled/tested; hardware findings amended by ADR-0014) |
| [0012](0012-native-ai-stack.md) | Native AI stack as zero-dependency workspace crates exposed through the `nyx_ai` runtime bridge; sidecar superseded for this release | Accepted (implementation record; amends the AI backend row of ADR-0006) |
| [0013](0013-ai-graph-optimization-and-benchmarks.md) | AI graph optimisation boundary (explicit `nyx_aig` graphs; analysis-only compiler hooks) and AI benchmark policy | Accepted (implementation record) |
| [0014](0014-nyxo-gpu-backend.md) | Real GPU backend via dynamically loaded OpenCL 1.1 runtime (runtime-compiled kernels, GPU-only discovery, explicit errors/transfers/streams/events, verified execution); amends ADR-0011 hardware findings | Accepted (implementation record; CUDA still not compiled) |
| [0015](0015-aot-tensor-compiler.md) | AOT tensor compiler integration: `import nyx_ai` in `nyxo build --aot` with static analysis, device specialisation, constant-branch elimination, static validation and f32 elementwise fusion; supersedes ADR-0012 §4 | Accepted (implementation record; ordinary 18/18 AOT checksums preserved) |
| [0016](0016-inference-quantization-interop.md) | Weight-only INT8/INT4 quantization, fused online-softmax CPU attention (not FlashAttention), plain-tensor inference engine with KV cache, Hugging Face Llama-subset config/checkpoint interop, independent format fixtures and ONNX Runtime model benchmark reference (protocol 2.1) | Accepted (implementation record) |
| [0017](0017-training-engine-hardening.md) | Training engine hardening: public finite-difference `nyx_autograd::gradcheck` with explicit dtype tolerances, partial-group gradient-accumulation fix, exact dropout checkpoint/resume state, explicit F32-only training (mixed precision unavailable), protocol 2.2 Domain-B rows | Accepted (implementation record) |
| [0018](0018-agent-transport-streaming-ann-hardening.md) | Agent/RAG hardening: built-in WinHTTP HTTPS with OS certificate validation and worker-thread deadline/cancel, provider retry/`Retry-After`/rate limiting/SSE streaming, typed tool arguments with run-correlated audit and atomic budgets, bounded parallel tool batches, `VectorIndex` persistence and HNSW `AnnIndex`, protocol 2.3 rows | Accepted (implementation record) |
| [0019](0019-omniversal-fast-paths-and-multimodal.md) | Omniversal P7/P8: JSON/tokenizer/vector top-k fast paths, hybrid packed-panel quantized matmul, dependency-free `nyx_media` crate (PNG/BMP/PPM, WAV, resize/crop/grayscale/tensor/patchify, FFT/STFT/log-mel/MFCC), protocol 2.4 rows | Accepted (implementation record) |
| [0020](0020-nyx-data-columnar-engine.md) | Omniversal P9: dependency-light columnar data engine `nyx_data` (typed nullable columns with string arena, RFC 4180 CSV/JSONL, filters, stable multi-key sort, hash group-by, hash join, seeded split), protocol 2.5 Domain F rows vs pandas 3.0.5 | Accepted (implementation record) |
| [0021](0021-aig-opencl-gpu-execution.md) | Omniversal P10: explicit OpenCL execution of an f32 `nyx_aig` graph subset (`GpuCompiledGraph`/`run_graph_gpu`, compile-time `UnsupportedOp`/no CPU fallback, device-resident path) and `nyx_ai.graph` runtime bridge (`compile_gpu`/`run_gpu`/`GpuCompiledGraph`) | Accepted (implementation record; protocol 2.5 unchanged) |
| [0022](0022-cli-project-deploy-and-doctor.md) | Omniversal P11: `nyxo new` scaffold (`nyxo.json`), `nyxo doctor` environment/project/bundle diagnostics (human + JSON), `nyxo deploy` bundles with SHA-256 manifest/launchers/optional AOT, `nyxo verify` integrity checks | Accepted (implementation record; integrity, not signing) |
| [0023](0023-vscode-extension-cli-integration.md) | Omniversal P12: VS Code extension commands for format/profile/test/deploy/doctor backed by the real CLI, P10 GPU-graph hovers, and a headless `npm run smoke` harness against `out/extension.js` | Accepted (implementation record; no live VS Code window tested) |
| [0024](0024-security-hardening-and-fuzz-regressions.md) | Omniversal P13: security hardening - shared HTTP header/URL/chunked/status validation, sandbox `allow_network` enforcement, audit-redaction normalisation, symlink-safe bundle verification, WAV metadata/resample guards, deterministic seeded fuzz-style regression suites | Accepted (implementation record; protocol 2.5 unchanged) |
| [0025](0025-ai-performance-mission-3-protocol-3.md) | AI Performance Mission 3: native fast paths across tensor/autograd/nn/agents/media/data crates (thread pool, packed-B cache, fast f32 engine/scratch, quant packed cache, fast inflate/FFT, typed columnar paths) and Protocol 3.0 (63 matched rows with 25 new manual NumPy/stdlib references, 12 GPU NYXO-only, ABBA campaign, bootstrap CIs, strict classification, independent auditor, manifest/scorecard) | Accepted (implementation record; supersedes Protocol 2.5 for new measurements only) |
| [0026](0026-high-level-ai-workflow-mission-4-protocol-4.md) | AI Mission 4: high-level `nyxo.ai` stdlib (four-line workflow with real training, Dataset, compile/fit/evaluate/predict, `nyxo.model.v1` checkpoints, LoRA, vision/audio/video bindings), `nyx_nn` M4 components (BatchNorm1d, label-smoothed CE, MHA/GQA/TransformerBlock training, Linear LoRA), `nyx_media` AVI video, `nyxo ai` CLI subcommands, VS Code AI support, and Protocol 4.0 (10 manual NumPy float32 rows + 1 AVI NYXO-ONLY; 3 WIN / 4 LOSS / 3 TIE; 125 checks, `audit_ok=true`) | Accepted (implementation record; Protocol 2.5/3.0 preserved unchanged) |

## Adding an ADR

1. Use the next four-digit number and a short kebab-case title.
2. Include status, date, context, decision, consequences, alternatives, revisit criteria, and references.
3. Link it from this index and from any specification section it governs.
4. Never rewrite an accepted ADR's decision; supersede it with a new ADR that links back.
