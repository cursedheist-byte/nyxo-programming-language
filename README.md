# NYXO

**A Python-compatible language with a native compiler, an integrated runtime, and built-in application and AI tooling.**

> **Status: 0.1.0 tiered runtime, native AOT compiler and native AI stack.** A Rust front end (lexer, parser, diagnostics) and runtime live under `crates/`. The original tree-walking interpreter is retained as **Tier 0** (reference/fallback); the default build adds a verified bytecode VM and integer specialization (Tiers 1-2), a native x86-64 JIT for hot pure-integer functions and loops (Tier 3), and a typed-SSA native AOT compiler (`nyxo build --aot`) that compiles all 18 canonical benchmark suites within its documented static subset. `nyxo run examples/hello.nyx` prints `Hello, World!` and the test corpus passes. Performance is measured against CPython, optimized C++ and Rust in [`benchmarks/NYXO_PERFORMANCE_REPORT.md`](benchmarks/NYXO_PERFORMANCE_REPORT.md). A native, CPU-first AI stack (`nyx_tensor`, `nyx_autograd`, `nyx_nn`, `nyx_agents`, `nyx_aig`, `nyx_media`, `nyx_data`, exposed to NYXO as `nyx_ai` and, since Mission 4, the high-level `nyxo.ai` four-line workflow) adds tensors, autograd, neural networks, a transformer language model, training, agents, RAG, validated model formats and media/data tooling; see [AI stack](#ai-stack-native-cpu-first) and [`docs/ai/`](docs/ai/README.md). Mission 5 adds `nyx_uir`, one typed-SSA compiler/runtime shared by the native pipeline and `nyx_aig`, with a working MASM x86-64 AOT backend, a tiered native JIT, observable execution-strategy selection and `nyxo coverage`/`nyxo strategy`. Mission 7 unified the legacy and UIR fused-elementwise evaluators, added runtime-dispatched AVX1/scalar `vecmath` and tensor row kernels and compiled AIG input caching; current benchmark results are Protocol 7.0 (25/25 rows valid, 332/332 row checks, 12 WIN / 3 LOSS / 9 TIE + 1 NYXO-ONLY; tier geomeans runtime 0.6957, native 13.9620, end-to-end 0.4654, integrated 1.6670; frozen five-side code-vs-timing contrasts; all losses, host contention and the `m6_frozen` re-measurement discrepancy disclosed). Project Eternity optimised the UIR fused elementwise path and interpreter hot paths, and the static website under `website/` is live at <https://cursedheist-byte.github.io/nyxo-programming-language/> (published from an orphan `gh-pages` branch; its benchmark pages remain the historical Protocol 6.0 build and were not republished for Protocol 7.0). CUDA is not compiled or tested, the Python/PyTorch sidecar and integrated directives (`@web`, `@database` extensions, etc.) are not implemented, the target of a world-leading AI-first language is not met, and the licence remains unresolved.

## Getting started

```powershell
cargo build
E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe run examples\hello.nyx
E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe run examples\smoke.nyx
E:\nyxo-target\x86_64-pc-windows-gnu\debug\nyxo.exe check examples\hello.nyx
cargo test
```

The workspace `.cargo/config.toml` redirects `target-dir` to `E:/nyxo-target`
(remove it or override `CARGO_TARGET_DIR` to build under `./target`).
Building on Windows needs the GNU target with llvm-mingw on `PATH`; see
[docs/dev/environment.md](docs/dev/environment.md). What is implemented, tested and
still missing is tracked in [docs/dev/implementation-log.md](docs/dev/implementation-log.md),
and the diagnostic codes the front end emits are listed in
[docs/dev/diagnostics.md](docs/dev/diagnostics.md).

## Performance (0.1.0)

```powershell
# `cargo build --release --offline`; workspace .cargo/config.toml redirects target-dir to E:/nyxo-target
E:\nyxo-target\x86_64-pc-windows-gnu\release\nyxo.exe --version
nyxo run --tier 3 examples\hello.nyx     # default: VM + specialization + native JIT
nyxo run --tier 0 examples\hello.nyx     # original tree-walking interpreter
nyxo run --no-jit examples\hello.nyx     # same as --tier 2
nyxo profile examples\hello.nyx          # run + tier/JIT profile stats on stderr
nyxo profile --json --cache-limit 65536 examples\hello.nyx
nyxo build --aot examples\hello.nyx -o hello.exe
nyxo new demo                            # scaffold nyxo.json, main.nyx, tests/basic.nyx, README
nyxo doctor --json                       # CPU, JIT, OpenCL/CUDA probes and AOT compiler availability
nyxo deploy demo                         # bundle in dist\demo\ (app/, run.cmd, run.sh, SHA-256 manifest)
nyxo verify dist\demo                    # re-check manifest, sizes, checksums and unlisted files
nyxo coverage examples\hello.nyx --json  # unified compiler: legacy->UIR lowering + AOT coverage
nyxo strategy examples\hello.nyx --override auto --run --hot 1   # observable strategy
nyxo strategy examples\hello.nyx --override aot --run            # standalone MASM AOT executable
```

- **Unified compiler/runtime (Mission 5 + Project Eternity + Mission 7):**
  `nyx_uir` defines one typed SSA covering general values (Int, BigInt,
  Float32/64, Complex, Bool, Str, Bytes, containers, objects, functions,
  closures, exceptions, modules) and tensors (dtype/shape/layout/device/
  ownership/quantisation) with effect/assumption metadata, a verifier,
  reference evaluator/interpreter, shared scalar/tensor/cross-domain optimiser
  with memory planning, a standalone MASM x86-64 AOT backend (`ml64` + GNU
  `ld` + MinGW CRT, no C compiler) and a tiered JIT (profiling, hot threshold,
  argument guards, deopt/invalidate/reprofile, bounded cache, interpreter
  fallback). Legacy native IR and `nyx_aig` lower into it; `nyxo build --aot`
  uses UIR/MASM when `NYXO_AOT_BACKEND=uir` or no C compiler is found.
  Project Eternity (commit `0894692`) added direct F64 slice kernels, a tiled
  vector-slot fused elementwise evaluator (64 slots, tile 256), broadcast-aware
  fusion cost checks and reusable interpreter phi storage. Mission 7 replaced
  the last two fused-elementwise implementations with the shared UIR evaluator
  (borrowed F32/F64 leaves, tiled widening, thread-local scratch) backed by
  runtime-dispatched AVX1/scalar `vecmath` and F32 softmax/LayerNorm/RMSNorm row
  kernels, plus compiled AIG input caching and borrowed interpreter operands.
  Protocol 7.0 is a frozen five-side campaign with a disclosed timing revision
  (correctness checks untimed in the four NYXO sides; Python reference
  unchanged): **25/25 rows valid, 332/332 row checks, 11/11 global, 9/9 audit,
  `audit_ok=true`; primary `m7`: 12 WIN / 3 LOSS / 9 TIE + 1 NYXO-ONLY /
  0 INVALID**. Tier geomeans: runtime 0.6957 (n=5), native 13.9620 (n=2),
  end-to-end 0.4654 (n=1), integrated 1.6670 (n=16). Strict losses remain the
  scalar interpreter `sum_loop` (S=0.3919), BigInt factorial-50 (S=0.2423)
  and the CPU training step (S=0.4654, `lowered_to_uir=false`); fused
  `elem_chain` is 52.45% faster than unfused with bit-identical fingerprint;
  all 36 internal pair rows are fingerprint-identical. The 2x2 code/timing
  contrasts show total 16 FASTER / 3 SLOWER / 6 NSD (geomean 2.2235), code
  effects 12/4/9 and 15/0/10, methodology effects 10/8/7 and 11/2/12; these are
  attribution only, never matched verdicts, and no pooled cross-tier headline
  is used. The preserved Protocol 6.0 binary re-measured 2 WIN / 15 LOSS /
  7 TIE + 1 NYXO-ONLY in this campaign (historical campaign: 6/12/6 + 1), a
  disclosed run/context difference. Honest limits: AOT/JIT cover only the
  scalar subset (no BigInt, tensors, containers, closures, exceptions or
  general I/O; float `Mod` unsupported; no interpreter fallback inside AOT
  output); UIR execution is CPU-only; `nyxo.ai` and training do not lower to
  UIR; untouched legacy range inference makes parameterised source functions
  interpreter-only; shared-host contention affected block timing. See
  [`docs/NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md`](docs/NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md),
  [`docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md`](docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md),
  [ADR-0029](docs/adr/0029-unified-native-ai-execution-protocol-7.md),
  [ADR-0028](docs/adr/0028-project-eternity-optimizations-protocol-6.md) and
  [ADR-0027](docs/adr/0027-unified-compiler-runtime-mission-5-protocol-5.md).

- **Project and deployment tooling (`new`/`doctor`/`deploy`/`verify`):**
  `nyxo new <dir>` creates a project with a `nyxo.json` manifest
  (`format: nyxo.project`), a runnable `main.nyx` and a passing recorded-output
  test. `nyxo doctor [--json] [path]` reports tool/CPU/JIT/OpenCL/CUDA/AOT
  status and validates a project or bundle. `nyxo deploy <path> [-o DIR]
  [--aot]` writes `app/`, `run.cmd`/`run.sh` and `nyxo-deploy.json` with
  per-file sizes and SHA-256 checksums; `nyxo verify <dir>` checks them and
  rejects missing, modified or unlisted payload files. Checksums are integrity
  only (no signing); non-AOT bundles require `nyxo` on `PATH`; `--aot` uses the
  native backend and fails explicitly without a C compiler. On this host
  `native_aot` is unavailable. See
  [`docs/adr/0022-cli-project-deploy-and-doctor.md`](docs/adr/0022-cli-project-deploy-and-doctor.md).
- **Default Tier 3 speedup:** 10.009x geometric mean over the frozen original
  0.1.0 interpreter across 18 suites (17/18 faster, 0.889x–421.56x; `file_io`
  is 12.5% slower than the committed baseline median but 1.022x the
  same-session frozen original, and 9.709x geometric mean vs that same-session
  original with 18/18 faster). Raw data: 31 runs, `benchmarks/results/raw/optimized-0.1.0-native/`.
- **Default Tier 3 vs CPython 3.14.7:** faster on 4/18 suites
  (`fibonacci_recursive` 19.14x, `loops_nested` 1.53x, `integer_arithmetic`
  1.41x, `branch_heavy` 1.24x), statistical tie on `set_ops` (1.00x), slower
  on 13; geometric mean 0.664x (1.51x slower overall). Startup is 5.12x/7.15x
  faster than CPython (`empty`/`imports`).
- **Default Tier 3 vs optimized C++/Rust:** slower on all 18 suites (0 wins,
  geometric mean 0.011x vs C++ and 0.012x vs Rust).
- **Native AOT (`nyxo build --aot`):** the typed-SSA compiler covers all 18
  canonical suites within its documented static subset. Against the audited
  per-suite optimized C++ baseline (clang 23.1.7, 16 LTO + 2 non-LTO builds),
  AOT wins **18/18** in the 31-run set (1.03x–57.34x, geometric mean 2.023x)
  and **18/18** in the 101-run confirmation (geometric mean 2.028x, every
  paired-bootstrap CI lower bound > 1.0, permutation p = 0.0001). Margins are
  thin on `branch_heavy` (1.03x), `bigint_arithmetic` (1.06–1.07x),
  `matrix_multiply` (1.07–1.08x) and `file_io` (1.08–1.13x), and the
  `fibonacci_recursive` 57.34x ratio includes memoisation of the pure
  self-recursive integer function. Against CPython AOT wins 18/18 (geometric
  mean 121.012x); against Rust it wins 15/18 (geometric mean 2.217x; losses
  `branch_heavy` 0.95x, `object_alloc` 0.43x, `string_ops` 0.84x).
- **Native paths:** the Tier 3 JIT covers hot pure-integer functions/regions
  including `while`, `for i in range(...)`, `break`/`continue`, nested loops and
  direct self-recursion, with per-call guards, bailout to the VM,
  cooldown/re-profile, W^X executable memory, a bounded code cache and the
  `nyxo profile` command. It does not cover floats, strings, BigInt,
  containers, classes, exceptions, cross-function calls, OSR or PGO, and is
  not a complete general JIT. AOT compiles the documented static subset
  (functions, classes without inheritance, lists/dicts/sets, strings, BigInt
  promotion, file I/O, `time`); it rejects unsupported constructs with
  `error[NYX0001]`, uses a non-freeing arena, iterates dicts in table order
  rather than insertion order, and has no `try/except`, closures, generators,
  comprehensions or arbitrary imports.
- **Docs:** [`benchmarks/NYXO_PERFORMANCE_REPORT.md`](benchmarks/NYXO_PERFORMANCE_REPORT.md),
  [`docs/performance/ARCHITECTURE_AUDIT.md`](docs/performance/ARCHITECTURE_AUDIT.md),
  [`docs/performance/BENCHMARK_AUDIT.md`](docs/performance/BENCHMARK_AUDIT.md),
  [`docs/performance/OPTIMIZATION_LOG.md`](docs/performance/OPTIMIZATION_LOG.md),
  [`docs/adr/0009-tiered-execution-implementation.md`](docs/adr/0009-tiered-execution-implementation.md),
  [`docs/adr/0010-native-compiler-backend.md`](docs/adr/0010-native-compiler-backend.md),
  [`benchmarks/README.md`](benchmarks/README.md),
  [`docs/spec/08-cli-and-tooling.md`](docs/spec/08-cli-and-tooling.md).

## AI stack (native, CPU-first)

A permanent, dependency-free AI stack lives in eleven workspace crates (plus
the benchmark-only `benchmarks/ai/harness` and `benchmarks/ai/harness_m7`
members) and is exposed to NYXO
programs through the inherited native `nyx_ai` package and the Mission 4
high-level `nyxo.ai` package (64 direct names, 17 submodules; four-line
model/compile/dataset/train workflow that runs on interpreter/VM tier 3, not
AOT):

| Area | What ships | Status |
|---|---|---|
| Tensors (`nyx_tensor`) | 11 dtypes, views/broadcasting, matmul/bmm, softmax/log-softmax, LayerNorm/RMSNorm/BatchNorm, embedding, conv2d/pool2d, aligned pooled storage, runtime-dispatched AVX1/scalar `vecmath` (elementwise + F32->F64 conversion), AVX1 softmax/LayerNorm/RMSNorm row kernels, borrowed index embedding, packed-B cache and persistent work-sharing pool; OpenCL 1.1 backend (`GpuTensor`, separate API) with 12 verified GPU benchmark rows | Implemented, tested, benchmarked; Protocol 7.0: softmax, LayerNorm, RMSNorm wins vs manual NumPy, matmul/MLP/embedding ties, fused `elem_chain` win vs unfused bit-identical; historical Protocol 3.0: 11/12 wins + 1 tie vs NumPy/OpenBLAS; 12 OpenCL GPU rows NYXO-ONLY (no CUDA); M4 batch-norm forward row is an honest loss (S = 0.6736) |
| Autograd (`nyx_autograd`) | Reverse-mode `Var` graphs, `backward`/`grad`/`zero_grad`/`no_grad`, broadcasting gradients, finite-difference checked, fused f32 backward kernels | Implemented, tested |
| Neural networks (`nyx_nn`) | Linear/Embedding/LayerNorm/RmsNorm/BatchNorm1d/activations/Dropout/Conv2d/Pool2d/RNN/LSTM/Sequential, SGD/Adam/AdamW, losses incl. label-smoothed cross-entropy and Huber, LR schedules, datasets, trainer with checkpoint/resume, byte-level/BPE tokenizer, LoRA adapters (M4 attach/merge on `Linear`), weight-only INT8/INT4 quantization with fused packed-cache kernel, plain-tensor `CausalLMEngine`/`QuantizedCausalLM`, M4 `MultiHeadAttention`/GQA/`TransformerBlock` training paths | Implemented, tested; f32-only training, LoRA partial; historical Protocol 3.0: all 13 model/engine rows win vs ONNX Runtime 1.30.0, 2 quantized-model rows win vs manual NumPy reference, 9 training rows win; Protocol 4.0: GQA forward win, label-smoothed CE forward win, CE backward / BatchNorm1d rows losses, MHA forward / LoRA forward / block train tie |
| Transformers | RoPE, multi-head and grouped-query attention, causal mask, KV cache, `CausalLM`, temperature/top-k/top-p/repetition/stop/streaming generation, cached fast engine (`FastPathCache`/`FastF32Model`) | Implemented, tested; CPU-only, no FlashAttention |
| Agents and RAG (`nyx_agents`) | Providers (`Mock`, `Echo`, OpenAI-compatible HTTP), tool registry with schemas/capabilities/approval/sandbox/audit/redaction, multi-step agent loop, workflows with parallel/conditional/retry/approval/checkpoint/resume, memory, documents/chunking/embeddings/vector index/retriever, from-scratch HNSW ANN index | Implemented, tested with mock/local transports; no live hosted-provider test, no external vector DB; historical Protocol 3.0 agent/vector/ANN rows matched vs manual stdlib/NumPy references (4 ANN wins / 1 loss, 5 WIN + 1 TIE agents) |
| Multimodal (`nyx_media`) | Dependency-free PNG/BMP/PPM/PGM image decode/encode/resize/crop/tensor, WAV/STFT/log-mel/MFCC audio preprocessing, M4 uncompressed 24-bit RGB AVI encode/decode, temporal sampling and patch embedding | Implemented, tested; historical Protocol 3.0 media 4/4 wins vs Pillow/NumPy/zlib; M4 AVI encode row NYXO-ONLY (727.82 MB/s, 8/8 checks); no ASR/TTS |
| Data (`nyx_data`) | Dependency-free columnar engine: RFC 4180 CSV/JSONL, typed columns, filter, stable multi-key sort, hash group-by/join, split, bounded worker pool for large deterministic gathers | Implemented, tested; historical Protocol 3.0 data 5/5 wins vs pandas 3.0.5; M4 `nyxo.ai.Dataset` wraps loading for training only |
| Formats (`nyx_nn::formats` / `nyx_nn::hf`) | Safetensors read/write, GGUF v3 subset (F32/F16/BF16, Q8_0), ONNX subset + executor, tokenizer JSON, Hugging Face Llama-subset config/state-dict loader, M4 `nyxo.model.v1` checkpoints | Validated subsets with independent fixtures; ONNX Runtime 1.30.0 used as reference; no real production checkpoint loaded offline |
| Graph optimiser (`nyx_aig`) | Constant folding, simplification, CSE, elementwise fusion, dead elimination, static specialisation, kernel selection/cache, memory planning, compiled execution; compiled-graph input-spec/stat caching; legacy native compiler hooks; explicit OpenCL f32 graph subset (`GpuCompiledGraph`); UIR bridge (`run_uir`, cached module, `NYXO_AIG_BACKEND=uir\|unified`, explicit `run_legacy`) with legacy `eval_fused` delegated to the shared UIR evaluator | Implemented, tested; Protocol 7.0: all 8 AIG legacy/UIR pairs bit-identical; UIR faster on 4 (`mlp_relu` -19.56%, softmax -5.96%, LayerNorm -5.53%, `fused_elementwise` -0.64%) and slower on 4 (matmul +15.69%, embedding +40.73%, RMSNorm +1.86%, attention +5.05%) versus legacy in the same campaign; native AOT still cannot `import nyx_ai` (accepts a CPU-only tensor subset directly) and does not accept `nyxo.ai` |
| Unified compiler/runtime (`nyx_uir`, Mission 5 + Project Eternity + Mission 7) | Typed SSA (language + tensor values, metadata, ownership, device, quantisation), verifier, reference interpreter, shared optimiser + memory plan, broadcast-aware cost check, standalone MASM x86-64 AOT, tiered JIT (guards/deopt/cache/fallback), strategy/coverage engine, `nyxo coverage`/`nyxo strategy`; legacy-IR and AIG bridges; one shared fused-elementwise evaluator with borrowed leaves, tiled F32 widening, thread-local scratch and AVX1/scalar `vecmath`, borrowed interpreter operands, cached compiled AIG specs/stats | Implemented and tested; Protocol 7.0: JIT wins 19.27x/10.12x on two scalar loops, fused `elem_chain` 1.77x vs NumPy, cross-domain/scalar-tensor tie; runtime still loses on interpreter `sum_loop` (0.39x) and BigInt factorial-50 (0.24x); standalone AOT row correct and NYXO-ONLY (7.73 ms); training loses (0.47x, `lowered_to_uir=false`); UIR is CPU-only; AOT/JIT scalar subset only |
| Hardware | CPU backend with runtime AVX1/scalar dispatch; OpenCL 1.1 GPU backend (GT 730, dynamically loaded runtime); explicit CUDA probe that reports unavailable and fails requests | **CUDA unavailable**: not compiled, not tested, never substituted with CPU; `nyxo.ai` device selection is CPU-only here |
| High-level API & tooling (Mission 4) | `nyxo.ai` stdlib (`Sequential`, `Dense`, `compile`/`fit`/`evaluate`/`predict`, `Dataset`, `save`/`load_model`, LoRA, vision/audio/video); `nyxo ai` subcommands init, check, devices, doctor, benchmark, train, infer; VS Code AI commands/completions/snippets | Implemented and tested (64 direct names, 17 submodules; 6 examples A–F; headless VS Code smoke only) |

- **Examples:** [`examples/ai/`](examples/ai/README.md) contains 10 inherited
  executable `.nyx` programs (tensors, autograd gradcheck, neural networks,
  transformer LM, agents/tools, RAG/vector search, compiled graph, interop
  formats, AOT tensors, inference/quantization), and
  [`examples/ai/mission4/`](examples/ai/mission4/README.md) adds six executed
  Mission 4 programs (A classification, B regression, C image classification,
  D transformer LM, E LoRA fine-tune, F inference) — 16 executable AI examples
  in total. Run with `nyxo run examples/ai/01_tensor_basics.nyx` or
  `nyxo run examples/ai/mission4/a_classification.nyx`; the M4 runner is
  `python examples/ai/mission4/run_examples.py --bin <release nyxo.exe>`.
- **Tests:** `cargo test --offline --workspace -j 1` runs 522 tests (0 failures,
  0 ignored) across 73 result lines, 15 more than the Project Eternity
  507-test gate (5 `vecmath` unit tests, 5 `nyx_tensor` row-kernel tests, 5 new
  `nyx_uir` fused-evaluator edge tests), including `tests/corpus.rs` (163
  output + 17 error cases), 12 byte-exact `.nyx` AI cases in
  `tests/ai_runtime.rs`, GPU graph tests, Mission 4/5 tests and Mission 7
  vector/SIMD tests. `cargo fmt --all -- --check` exits 0; the release CLI
  build exits 0 with 80 pre-existing `nyx_runtime` warnings and produces
  `nyxo.exe` (20,414,501 B, SHA-256
  `be4cbcb5bccf1bd46b80add887bbdbdc645d7d66fa2e938b111e0a8f58f0a289`).
- **Benchmarks:** The current **Protocol 7.0 (Mission 7)** scorecard lives in
  [`benchmarks/ai/MISSION_7_SCORECARD.md`](benchmarks/ai/MISSION_7_SCORECARD.md),
  [`benchmarks/ai/results/comparison_m7.md`](benchmarks/ai/results/comparison_m7.md)
  and [`benchmarks/ai/AI_BENCHMARK_PROTOCOL_7.md`](benchmarks/ai/AI_BENCHMARK_PROTOCOL_7.md);
  Protocol 6.0 and earlier are frozen historical artifacts preserved unchanged.
  Protocol 7.0: 25 rows = 24 matched against the pinned executable **manual
  CPython 3.14.7 / NumPy 2.5.2 / OpenBLAS 0.3.34** reference + 1
  standalone-AOT row NYXO-ONLY, run as a five-side 2x2 code/timing control
  (`m7`, `oldmethod`, `m6_frozen`, `m7_baseline`, `python_m5`) over 4 ABBA
  blocks x 30 reps/run (20/20 steps exit 0, campaign 2026-12-29T21:02:02Z to
  21:05:06Z, 332/332 row checks, 11/11 global, 9/9 audit, `audit_ok=true`).
  Primary `m7`: **12 WIN / 3 LOSS / 9 TIE / 1 NYXO-ONLY / 0 INVALID**; tier
  geomeans runtime 0.6957 (n=5, 1W/2L/2T), native 13.9620 (n=2, 2W),
  end-to-end 0.4654 (n=1, 1L), integrated 1.6670 (n=16, 9W/0L/7T); domains:
  G 1.6390, B 0.4654, A 1.6670; no pooled cross-tier headline and no GPU row.
  Winners: JIT `sum_loop` S=19.27 (1.649 vs 31.76 ms), JIT `float_loop` S=10.12
  (2.783 vs 28.15 ms), fused `elem_chain` S=1.77 (0.409 vs 0.723 ms), softmax
  2.39/2.19, LayerNorm 5.50/5.48, RMSNorm 3.29/3.22, attention 1.57/1.29 and
  UIR fused-elementwise 1.31. Losses: interpreter `sum_loop` 0.392 (70.77 vs
  27.74 ms), BigInt factorial-50 0.242, training step 0.465 (0.232 vs
  0.108 ms; loss decreased, `lowered_to_uir=false`). AOT `sum_loop`
  NYXO-ONLY 7.733 ms. Contrasts (attribution only, never matched verdicts):
  total `m7`/`m6_frozen` 16F/3S/6NSD (geomean 2.2235); code effect 12F/4S/9NSD
  (1.4102) and 15F/0S/10NSD (1.5599); methodology effect 10F/8S/7NSD (1.4254)
  and 11F/2S/12NSD (1.5767). All 36 internal pair rows are fingerprint-identical.
  Disclosures: `m6_frozen` re-measured 2W/15L/7T+1 versus historical Protocol
  6.0 6W/12L/6T+1; shared-host contention (Unity, Wazi Code, Blender installer,
  Chrome, no pinning) caused severe block effects; the methodology contrast is
  anomalous on JIT rows. Historical Protocol 6.0 (Project Eternity): 6 WIN /
  12 LOSS / 6 TIE + 1 NYXO-ONLY (two MLP wins contaminated and not cited;
  honest 4/12/6). Historical Protocol 5.0: 5 WIN / 19 LOSS / 0 TIE + 1
  NYXO-ONLY. Historical Protocol 4.0: 3 WIN / 4 LOSS / 3 TIE + 1 NYXO-ONLY.
  Historical Protocol 3.0: 59 WIN / 1 LOSS / 3 TIE + 12 OpenCL GPU NYXO-ONLY.
  PyTorch/TensorFlow/JAX/PEFT/FAISS/hnswlib/LangChain/LangGraph/llama.cpp/
  Polars/PyArrow/DuckDB/SciPy/CuPy/pyopencl and C++/Rust DL baselines are not
  installed or not measured; OpenCV 5.0.0, ffmpeg 9.0.1 and RapidOCR 1.2.3 are
  present on the host but not used by Protocol 7.0. See
  [`benchmarks/ai/MISSION_7_SCORECARD.md`](benchmarks/ai/MISSION_7_SCORECARD.md),
  [`benchmarks/ai/MISSION_6_SCORECARD.md`](benchmarks/ai/MISSION_6_SCORECARD.md),
  [`benchmarks/ai/MISSION_5_SCORECARD.md`](benchmarks/ai/MISSION_5_SCORECARD.md),
  [`benchmarks/ai/MISSION_4_SCORECARD.md`](benchmarks/ai/MISSION_4_SCORECARD.md),
  [`benchmarks/ai/MISSION_3_SCORECARD.md`](benchmarks/ai/MISSION_3_SCORECARD.md),
  [`docs/NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md`](docs/NYXO_WORLD_LEADING_AI_LANGUAGE_REPORT.md),
  [`docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md`](docs/NYXO_PROJECT_ETERNITY_FINAL_REPORT.md),
  [`docs/adr/0029-unified-native-ai-execution-protocol-7.md`](docs/adr/0029-unified-native-ai-execution-protocol-7.md),
  [`docs/adr/0028-project-eternity-optimizations-protocol-6.md`](docs/adr/0028-project-eternity-optimizations-protocol-6.md),
  [`docs/adr/0027-unified-compiler-runtime-mission-5-protocol-5.md`](docs/adr/0027-unified-compiler-runtime-mission-5-protocol-5.md),
  [`docs/adr/0026-high-level-ai-workflow-mission-4-protocol-4.md`](docs/adr/0026-high-level-ai-workflow-mission-4-protocol-4.md)
  and [`docs/adr/0025-ai-performance-mission-3-protocol-3.md`](docs/adr/0025-ai-performance-mission-3-protocol-3.md).
- **Website:** [`website/`](website/index.html) is a static, tracker-free
  documentation site generated from the frozen JSON artifacts by
  `website/tools/build_site.py` and checked by `website/tools/validate_site.py`
  (6 pages, metadata/JSON-LD, internal links/anchors, sitemap/robots, manifest,
  all 25 Protocol 6.0 rows; local headless Chromium QA passed with no console
  errors or failed requests). It is live at
  <https://cursedheist-byte.github.io/nyxo-programming-language/> from an
  orphan `gh-pages` branch (commit `3bf0b7c`) pushed on 2026-12-29; the
  GitHub API reports `has_pages=true`, and final verification found all 15
  checked URLs returned HTTP 200 with SHA-256 matching the local files
  (missing paths return the custom 404 page with `noindex,follow`). The site
  was **not** rebuilt or republished for Mission 7 / Protocol 7.0, so its
  benchmark pages remain the historical Protocol 6.0 build. No analytics,
  external fonts, sponsored links, backlinks or ranking claims are used.
- **Docs and decisions:** [`docs/ai/`](docs/ai/README.md) (architecture, status
  matrix, training, agents/RAG, interoperability, benchmarks, reports, M4
  final report), [ADR-0011](docs/adr/0011-ai-hardware-backend.md),
  [ADR-0012](docs/adr/0012-native-ai-stack.md),
  [ADR-0013](docs/adr/0013-ai-graph-optimization-and-benchmarks.md),
  [ADR-0025](docs/adr/0025-ai-performance-mission-3-protocol-3.md),
  [ADR-0026](docs/adr/0026-high-level-ai-workflow-mission-4-protocol-4.md),
  [ADR-0027](docs/adr/0027-unified-compiler-runtime-mission-5-protocol-5.md),
  [ADR-0028](docs/adr/0028-project-eternity-optimizations-protocol-6.md),
  [ADR-0029](docs/adr/0029-unified-native-ai-execution-protocol-7.md).
- **Honest limits:** Protocol 7.0 has 3 strict losses (interpreter `sum_loop`,
  BigInt factorial-50, CPU training step), 9 ties and 1 NYXO-ONLY row; the
  runtime tier still loses overall (geomean 0.696); no GPU rows and no
  PyTorch/TensorFlow/JAX/PEFT reference (not installed, not measured);
  productivity versus other frameworks is not quantitatively measured; shared
  host contention, the `m6_frozen` re-measurement discrepancy and the JIT
  methodology anomaly are disclosed; the target of a world-leading AI-first
  language is **not met**. The high-level `nyxo.ai` API runs on the
  interpreter/VM only (not AOT and not lowered to UIR); `nyxo ai check` is
  parse-only; `audio.transcribe`/`audio.speak` deliberately raise
  `NotImplementedError` (no ASR/TTS); custom `ai.Model` checkpoint save/load
  and saving unmerged LoRA adapters are unsupported; images are PNG/BMP/PPM/PGM,
  audio WAV, video uncompressed 24-bit AVI only; VS Code was smoke-tested
  headlessly (no GUI session). CUDA is not built or tested; OpenCL 1.1 remains
  an explicit inference-only backend not wired into UIR/autograd/training; the
  12 OpenCL GPU rows in historical Protocol 3.0 are NYXO-ONLY on a GT 730;
  formats are validated subsets; mixed precision/quantized training and real
  hosted-provider calls are not implemented or not tested; no Windows
  installer/archive, C AOT on this host, LSP/package manager or resolved
  licence. The static website is live on GitHub Pages and was verified
  byte-identical to the local build, but still shows the historical Protocol
  6.0 campaign.
  Historical non-wins remain: Protocol 6.0 6 WIN / 12 LOSS / 6 TIE + 1
  NYXO-ONLY (two MLP wins contaminated and not cited; honest 4/12/6);
  Protocol 5.0 5 WIN / 19 LOSS / 0 TIE + 1 NYXO-ONLY; Protocol 4.0 3 WIN /
  4 LOSS / 3 TIE + 1 AVI NYXO-ONLY; Protocol 3.0 59 WIN / 1 LOSS / 3 TIE +
  12 GPU NYXO-ONLY (ANN incremental-update loss S = 0.0187; three ties).

## The contract in one paragraph

NYXO accepts **CPython 3.13 language semantics** as its compatibility anchor. A valid Python program using supported L1/L2 features, compiled in the `python` dialect (`.py`), must produce the same observable behavior. The `nyxo` dialect (`.nyx`) adds statement grammar only where CPython would already raise a `SyntaxError`; directive names such as `@web` use Python's ordinary decorator resolution and are shadowed by user bindings. Valid Python remains parseable as NYXO. Native performance comes from a tiered compiler — interpreter, baseline JIT, optimizing JIT/AOT — using type inference, runtime feedback, guards, and deoptimization. It never comes from silently changing Python behavior. Integrated features (`@display`, `@web`, `@database`, AI training, and the rest) are opt-in, specified extensions with explicit failure modes, not hidden rewrites of Python.

## Design principles

1. **Semantics before speed.** Optimizations are valid only when they preserve the Python behavior the program can observe. When proof is impossible, NYXO inserts guards or stays generic.
2. **Python is the compatibility baseline, not a suggestion.** Syntax is taken from CPython, not approximated. Divergences are bugs unless documented, justified, and tested.
3. **Extensions extend, never reinterpret.** New statement grammar is accepted only where Python fails to parse. Decorator directives such as `@web` reuse Python's ordinary decorator resolution; user bindings shadow them.
4. **Fast when proven, generic when not.** Every function has a correct generic path. Specialization is an optimization with a deoptimization route, never a separate meaning.
5. **Integrated does not mean entangled.** Web, database, display, UI, GPU, and AI are layered on a small core through explicit interfaces. A program that uses none of them pays only for the core runtime.
6. **Automatic must be inspectable.** The AI engine and optimizer report what they chose, why, and what they could not do. No hidden downloads, migrations, or destructive overwrites.
7. **Claims require measurements.** Benchmarks are reproducible, machine-described, and published in full. No universal 'faster than C++' claim is permitted.

## Status and scope

**The Phase 0 package defined the language, compatibility contract, type system, runtime model, compiler pipeline, built-in features, AI workflow, CLI, benchmark methodology, and the gates for Phases 1–10.** It contained no compiler code; the bootstrap implementation that followed it is described in [docs/dev/implementation-log.md](docs/dev/implementation-log.md), which separates what is designed from what is implemented, tested and verified.

What NYXO is not, at this stage or in v1.0:

- Not a fork of CPython and not a Python wrapper. The compiler, runtime, and standard library are NYXO-owned.
- Not bytecode- or C-ABI-compatible with CPython in v1.0. Pure-Python compatibility is the first target; C extensions are a later compatibility lane.
- Not a promise that every PyPI package works on day one.
- Not free-threaded Python semantics. The default execution model preserves GIL-observable behavior; true parallelism is opt-in through `@parallel` and `parallel` APIs.
- Not an 'automatic good model' button. The AI engine automates configuration, validation, and reporting; it cannot manufacture signal from data that does not contain it.

## Specification map

| Document | Contents |
|---|---|
| [00 — Overview](docs/spec/00-overview.md) | Goals, non-goals, compatibility levels, dialects, execution profiles, quality bars, glossary |
| [01 — Lexical and grammar](docs/spec/01-lexical-and-grammar.md) | Source handling, full Python 3.13 coverage, NYXO grammar extensions and their conflict analysis |
| [02 — Python compatibility](docs/spec/02-python-compatibility.md) | The compatibility contract, divergence policy, differential testing, C-extension strategy |
| [03 — Type system](docs/spec/03-type-system.md) | Gradual typing, flow-sensitive inference, representation types, guards, effects |
| [04 — Runtime and memory](docs/spec/04-runtime-and-memory.md) | Object model, value representation, reference counting plus cycle collection, exceptions, generators, async, modules, threads |
| [05 — Compiler pipeline](docs/spec/05-compiler-pipeline.md) | AST → HIR → TIR → MIR, interpreter, JIT tiers, AOT, optimizer passes, diagnostics, reproducibility |
| [06 — Built-in features](docs/spec/06-builtins.md) | Exact semantics for `@display`, `@web`, `@database`, `@async`, `@parallel`, `@ui`, `@gpu`, `@test`, `@speed` |
| [07 — AI engine](docs/spec/07-ai-engine.md) | Dataset validation, task inference, planning, training, checkpoints, evaluation, sidecar architecture, guardrails |
| [08 — CLI and tooling](docs/spec/08-cli-and-tooling.md) | Commands, manifest, packages, exit codes, LSP/DAP, install and distribution |
| [09 — Performance and benchmarks](docs/spec/09-performance-and-benchmarks.md) | Benchmark suite, methodology, result schema, anti-cheating rules, claims policy |
| [10 — Roadmap and gates](docs/spec/10-roadmap.md) | Phases 1–10 objectives, deliverables, acceptance criteria, risks, open decisions |
| [Grammar extensions](docs/spec/grammar-extensions.ebnf) | Formal EBNF for the NYXO additions and their integration points |
| [Requirements traceability](docs/spec/requirements-traceability.yaml) | Master-brief requirements mapped to a specification section and a phase gate |
| [Phase 0 report](docs/phases/phase-0-report.md) | Objective, decisions, files, validation performed, limitations, next phase |

Architecture decisions are recorded as [ADRs](docs/adr/). The specification is normative only where it is implemented and tested; the documents mark draft behavior clearly.

## Architecture at a glance

```text
  .py / .nyx source
        |
        v
  lexer + parser (CPython 3.13 grammar + NYXO extensions)
        |
        v
  AST -> resolver -> HIR -> typed TIR -> MIR
        |                    |
        |                    +--> Tier 0 bytecode VM (full semantics, fast startup)
        |                    +--> Tier 1 Cranelift JIT (baseline, low compile latency)
        |                    +--> Tier 2 LLVM JIT / AOT (optimistic, guarded, deoptimizing)
        |
        v
  runtime: objects, refcount + cycle collector, exceptions, frames,
           modules/imports, generators, async, GIL-equivalent execution lock
        |
        +--> standard library (NYXO + native Rust modules)
        +--> @display  @web  @database  @ui  @gpu  @test  @speed
        +--> AI engine (Rust supervisor + pinned PyTorch sidecar)
```

The diagram above is the long-term specification architecture (the Phase 0 design). For the **0.1.0 implementation**, [ADR-0009](docs/adr/0009-tiered-execution-implementation.md) supersedes the planned backend names and tier numbering: Tier 0 is the original tree-walking interpreter (semantic reference/fallback), Tier 1 is the verified stack bytecode VM (with slot frames and guarded top-level loop promotion), Tier 2 adds runtime integer specialization, Tier 3 is a narrow x86-64 JIT for hot pure-integer functions and loops, and AOT is the typed-SSA native compiler in `crates/nyx_runtime/src/native/` that emits C with an embedded runtime and invokes the host C compiler (see [ADR-0010](docs/adr/0010-native-compiler-backend.md)). No Cranelift or LLVM backend is linked. The tiers differ only in how aggressively execution is specialized; they do not differ in language semantics.

## Key decisions

| Area | Decision | ADR |
|---|---|---|
| Implementation language | Rust for compiler, runtime, CLI, and service layers | [0001](docs/adr/0001-implementation-language-rust.md) |
| Compatibility anchor | CPython 3.13 semantics, with a versioned upgrade process | [0002](docs/adr/0002-python-3-13-semantics-target.md) |
| Execution | 0.1.0: Tier 0 tree-walking interpreter, Tier 1 bytecode VM, Tier 2 integer specialization, Tier 3 x86-64 JIT, typed-SSA native AOT compiled by clang (planning: Tier 0/1/2 + Cranelift/LLVM per ADR-0003) | [0003](docs/adr/0003-tiered-execution.md), [0009](docs/adr/0009-tiered-execution-implementation.md), [0010](docs/adr/0010-native-compiler-backend.md) |
| Memory | Non-moving objects, reference counting plus cycle collection; 16-byte tagged `Value`; unboxed specialized paths | [0004](docs/adr/0004-memory-model-refcount-cycle-gc.md) |
| Extensions | `.py` is strict Python; `.nyx` adds statement grammar only where Python is invalid, plus directive built-ins that use ordinary decorator resolution | [0005](docs/adr/0005-dialect-model-and-extensions.md) |
| AI backend | Phase 0 planning: Rust supervisor launching a pinned Python/PyTorch sidecar. Current release: native zero-dependency workspace crates (`nyx_tensor`, `nyx_autograd`, `nyx_json`, `nyx_nn`, `nyx_agents`, `nyx_aig`, `nyx_media`, `nyx_data`) exposed as `nyx_ai`, plus Mission 4 high-level `nyxo.ai`; the sidecar is not implemented. Current M4 protocol 4.0: 11 rows (3 WIN / 4 LOSS / 3 TIE matched + 1 AVI NYXO-ONLY, manual NumPy references); historical Protocol 3.0: 75 rows (59 WIN / 1 LOSS / 3 TIE matched + 12 GPU NYXO-ONLY) | [0006](docs/adr/0006-ai-engine-python-sidecar.md), [0012](docs/adr/0012-native-ai-stack.md), [0025](docs/adr/0025-ai-performance-mission-3-protocol-3.md), [0026](docs/adr/0026-high-level-ai-workflow-mission-4-protocol-4.md) |
| AI hardware | CPU-first with runtime AVX1/scalar dispatch; CUDA is an explicit compiled-out boundary that fails loudly | [0011](docs/adr/0011-ai-hardware-backend.md) |
| AI graphs and benchmarks | Explicit `nyx_aig` graphs for optimisation/planning; compiler hooks are analysis-only; permanent benchmark suite with matched inputs and verified outputs; Mission 7 unified the AIG/UIR fused-elementwise evaluator, added runtime AVX1/scalar `vecmath` and tensor row kernels, and froze a five-side Protocol 7.0 with a disclosed timing revision and code-vs-timing contrasts | [0013](docs/adr/0013-ai-graph-optimization-and-benchmarks.md), [0029](docs/adr/0029-unified-native-ai-execution-protocol-7.md) |
| Concurrency | GIL-observable semantics by default; `@parallel` is opt-in, checked, and isolated | [0007](docs/adr/0007-concurrency-single-threaded-semantics.md) |
| Upstream reuse | CPython grammar and tests used as references under PSF-2.0 with attribution; license decision pending | [0008](docs/adr/0008-upstream-reuse-and-licensing.md) |

## Compatibility at a glance

| Level | Meaning | v1.0 commitment |
|---|---|---|
| L1 — Core language | Syntax, evaluation order, numeric behavior, object model, exceptions, scoping | Required |
| L2 — Standard library | Documented behavior of shipped modules | Required for the declared module matrix |
| L3 — CPython implementation details | Refcount timing, small-int identity, exact messages, GC internals | Not promised; documented where observable |
| L4 — C ABI / C extensions | Binary compatibility with CPython extension modules | Not in v1.0; research lane |

See [02 — Python compatibility](docs/spec/02-python-compatibility.md) for the divergence list and the testing oracle.

## What the 0.1.0 runtime does not claim

- The tiered paths are partial by design: the Tier 3 JIT covers hot pure-integer functions/regions with `while`/`range` loops and self-recursion, but no floats, strings, BigInt, containers, classes, exceptions, cross-function calls, OSR or PGO, and is not a complete general JIT. `nyxo build --aot` compiles all 18 canonical benchmark suites within its documented static subset, rejects unsupported constructs with line-numbered `error[NYX0001]` diagnostics, and is not a whole-language native compiler: it has no GC/free (bump arena), iterates dicts in table order, and lacks `try/except`, closures, generators, comprehensions, slices, inheritance and arbitrary imports. Generators and `async` stay on Tier 0. See `benchmarks/NYXO_PERFORMANCE_REPORT.md` for measured results and the full limitations list.
- Performance is measured honestly against CPython 3.14.7, optimized C++ and Rust. The default Tier 3 runtime is 10.009x faster (geometric mean) than the frozen original 0.1.0 interpreter (17/18 faster; `file_io` is 0.889x of the committed baseline but 1.022x the same-session original), beats CPython on 4 of 18 suites with 1 tie, and is slower than C++ and Rust on all 18. The native AOT compiler wins 18/18 against the audited optimized C++ baseline (geometric mean 2.023x; 101-run confirmation 18/18, 2.028x, all CI lower bounds > 1.0) and 15/18 against Rust, but several C++ margins are thin and `fibonacci_recursive` is memoisation-assisted; these results apply to the canonical suites examined, not to arbitrary programs or the default runtime.
- The planned Cranelift/LLVM tiers, typed MIR pipeline, package manager, LSP/DAP, sampling CPU profiler (`nyxo profile` reports tier/JIT statistics only), and the Phase 0 integrated AI engine (PyTorch sidecar and the `@web`, `@database`, `@ui`, `@gpu`, `@test`, `@speed` directives beyond the minimal `@display`/`@database` behavior already documented) are not implemented. The native `nyx_ai`/`nyxo.ai` stacks described above are separate from those directives: current Protocol 7.0 has 3 strict losses (interpreter `sum_loop`, BigInt factorial-50, CPU training step), 9 ties, 12 wins and 1 NYXO-ONLY AOT row (manual CPython/NumPy references; no GPU rows; all 36 internal pairs fingerprint-identical; five-side contrasts separate code from the disclosed timing-methodology revision); Protocol 6.0 and 5.0 are frozen historical baselines; historical Protocol 4.0 has four losses and three ties plus one AVI NYXO-ONLY row, and Protocol 3.0 has one ANN incremental-update loss and three ties with 12 OpenCL GPU rows NYXO-ONLY on a GT 730 (no CUDA). Training is f32-only, formats are validated subsets, the full `import nyx_ai` surface and `nyxo.ai` are not usable from the native AOT compiler (a CPU-only `nyx_ai` tensor subset is), `audio.transcribe`/`speak` are not implemented, `nyxo.ai`/training do not lower to UIR, and shared-host block variance, the `m6_frozen` re-measurement discrepancy and the JIT methodology anomaly are recorded in the reports and frozen protocols. The target of a world-leading AI-first language is not met.
- Python interop does not exist. `.py` files parse under the `python` dialect, but nothing imports a CPython module or shares a C ABI.
- The licence is unresolved (ADR-0008).

## Repository status

The Rust workspace has twelve crates. The language/compiler crates are `nyx_frontend` (source model, lexer, parser, diagnostics), `nyx_runtime` (values, built-ins, tree-walking interpreter, `vm.rs` bytecode VM + verifier, `jit.rs` Tier 3 x86-64 JIT, `native/` typed-SSA AOT compiler and runtime, plus the earlier `aot.rs` scalar-subset C backend; its `ai/` module bridges the `nyx_ai` package and the Mission 4 `nyxo.ai` high-level package), `nyx_uir` (Mission 5 unified typed-SSA compiler/runtime, upgraded by Project Eternity), and `nyxo_cli` (the `nyxo` binary, including `nyxo ai`, `nyxo coverage` and `nyxo strategy`). The AI crates are `nyx_tensor`, `nyx_autograd`, `nyx_json`, `nyx_nn`, `nyx_agents`, `nyx_aig`, `nyx_media` and `nyx_data`; `benchmarks/ai/harness` (`nyx_ai_bench`, frozen Protocol 6.0) and `benchmarks/ai/harness_m7` (`nyx_ai_bench_m7`, Protocol 7.0) are benchmark-only workspace members. A corpus harness under `crates/nyx_runtime/tests` runs the 180-case corpus (163 output + 17 error cases) byte-for-byte, `tests/ai_runtime.rs` runs 12 AI `.nyx` cases byte-for-byte, `tests/tiers.rs` checks tiers 0-3 for matching output and errors on 22 inline programs, `tests/native_passes.rs` tests AOT IR passes, runtime semantics and AI regression checks, and `crates/nyxo_cli/tests/profile.rs` tests the `profile` command. Project Eternity's regression gate is `cargo test --offline --workspace -j 1`: 507 tests, 0 failures, 0 ignored across 71 result lines (+2 over the Mission 5 505-test baseline); Mission 4 added 32 tests over the Mission 3 432-test baseline. The 18-suite six-configuration benchmark (`nyxo`, `nyxo-base`, `python`, `cpp`, `rust`, `nyxo-aot`) and raw results live under `benchmarks/`; findings are in [`benchmarks/NYXO_PERFORMANCE_REPORT.md`](benchmarks/NYXO_PERFORMANCE_REPORT.md). The AI benchmark suite and its current Protocol 7.0 results (25 rows: 24 matched, primary `m7` 12 WIN / 3 LOSS / 9 TIE + 1 AOT NYXO-ONLY, 332/332 row checks, 11/11 global, 9/9 audit, `audit_ok=true`, five-side code-vs-timing contrasts) plus frozen historical Protocol 6.0, 5.0, 4.0, 3.0 and 2.5 artifacts and `harness_m7/` live in [`benchmarks/ai/`](benchmarks/ai/README.md); Mission 7's workspace test gate is 522 tests, 0 failures, 0 ignored across 73 result lines. `tools/validate_docs.py` checks links, YAML, EBNF and traceability for the documentation set.

The traceability tables in the specification still describe the design baseline rather than every 0.1.0 implementation detail.

## Next milestone

Extend native coverage and close the remaining gaps: a general optimizing JIT (Cranelift/LLVM or an expanded emitter with GC safepoints and heap/string/container/cross-function support), broader AOT language coverage (closures, exceptions, comprehensions, imports) with real memory management and Python dict order, faster UIR interpreter/AIG paths (Protocol 7.0 still has 3 strict losses and 9 ties, the runtime tier geomean is 0.696, and the AIG legacy-vs-UIR pairs split 4 faster / 4 slower), faster default-runtime BigInt/containers/objects/strings, and the remaining L1/CLI specification items. The JIT/AOT engineering record and revisit criteria are in [ADR-0009](docs/adr/0009-tiered-execution-implementation.md), [ADR-0010](docs/adr/0010-native-compiler-backend.md), [ADR-0028](docs/adr/0028-project-eternity-optimizations-protocol-6.md) and [ADR-0029](docs/adr/0029-unified-native-ai-execution-protocol-7.md). For the AI stack (Mission 4 report §25): rebuild, push and live-verify the `gh-pages` site whenever frozen benchmark or site content changes (the site still shows Protocol 6.0), compile CUDA tensor/training kernels or add a real GPU training backend, lower `nyxo.ai`/training to UIR when semantics allow, resolve the remaining measured losses (interpreter, BigInt, training step, embedding, matmul) on an isolated measurement host, add custom `ai.Model` checkpointing, streaming datasets, multimodal codecs and real ASR/TTS, and install PyTorch/TensorFlow/JAX/PEFT and a C++/Rust DL framework for fair next-round comparisons.

## License

Unresolved. The recommended position and the obligations created by using CPython's grammar and test corpus as references are recorded in [ADR-0008](docs/adr/0008-upstream-reuse-and-licensing.md). No license file is added until the project owner approves one.

