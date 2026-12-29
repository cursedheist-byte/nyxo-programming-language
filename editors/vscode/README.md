# NYXO Language Support for Visual Studio Code

Extension ID: `nyxo.nyxo-language-support`

This extension adds `.nyx` language recognition, NYXO syntax highlighting, indentation and bracket support, snippets, completions and hovers, parser diagnostics from `nyxo check`, formatting via `nyxo fmt`, profiling, test execution, deployment bundles and environment diagnostics through the real NYXO CLI.

## Requirements

- Visual Studio Code 1.85 or newer.
- A built NYXO CLI executable, or a Rust/Cargo toolchain and the NYXO source workspace if you need to build it from the extension.

The CLI commands used by the extension are verified from the current CLI help output:

```text
nyxo run <file>
nyxo check <file>
nyxo fmt <file>
nyxo profile <file>
nyxo test <dir>
nyxo deploy <path> [--aot]
nyxo doctor [path]
nyxo version
```

## Install from source

From this directory:

```powershell
npm install
npm run compile
npm run package
code --install-extension .\nyxo-language-support-0.1.0.vsix
```

Or install the generated `.vsix` through **Extensions: Install from VSIX...** in VS Code. Reload the window after installation if VS Code asks.

## Select the NYXO runtime

The extension searches `nyxo.executablePath`, `NYXO_CLI`, and the system `PATH` for `nyxo.exe`/`nyxo`. To select an executable, run **NYXO: Select NYXO Runtime** from the Command Palette. The selection is saved to workspace settings when a workspace is open, otherwise to user settings.

You can also set the path directly:

```json
{
  "nyxo.executablePath": "E:\\tools\\nyxo\\nyxo.exe"
}
```

An empty value uses automatic discovery. The status bar shows whether the CLI was found and its selected executable name.

## Build the CLI

Run **NYXO: Build NYXO CLI**. The extension looks for a workspace containing `crates/nyxo_cli/Cargo.toml`, or asks you to select the NYXO Rust workspace. It then runs:

```powershell
cargo build -p nyxo_cli
```

Successful builds are detected in the workspace `target/debug` or `target/release` directory and selected as the runtime. If Cargo or the platform linker is missing, the integrated terminal reports the actual build error; the extension does not alter Rust or linker configuration.

## Run a program

Open a `.nyx` file and use **NYXO: Run File**, the Run button in the editor title, or `Ctrl+F5`. The extension saves the active file first and invokes the selected executable as:

```text
nyxo run <absolute-file-path>
```

Output appears in the **NYXO** Output channel. Standard error is prefixed with [stderr]; completion prints the actual process exit code. Use **NYXO: Stop Execution** to terminate a running process. **NYXO: Open NYXO Terminal** opens the normal integrated shell in the active workspace.

The extension's check command runs `nyxo check <file>` on open and save by default. Turn this off with `nyxo.checkOnSave: false`, or run **NYXO: Check File** manually. Parser errors use the CLI's own diagnostic codes and locations in the Problems panel. Runtime tracebacks are also mapped to Problems when the CLI provides a source location. The current CLI does not report general undefined-name or static type diagnostics, so the extension does not invent them.

## Profile, format, test, deploy and doctor

All of these commands call the real CLI and print its actual stdout/stderr and exit code in the **NYXO** Output channel:

- **NYXO: Profile File** (`nyxo profile <file>`) runs the active file with the default tier-3 runtime and shows the profile on stderr.
- **NYXO: Format File (nyxo fmt)** saves the active file, runs `nyxo fmt <file>` and applies the returned source as a workspace edit. It is also registered as the document formatter for `.nyx`. On failure the CLI diagnostics are shown in the Problems panel and the file is left unchanged.
- **NYXO: Run Tests** runs `nyxo test <tests>` from the workspace root (or the active file's directory). The test directory is configurable with `nyxo.testDirectory` (default `tests`); a passing/failed notification reports the result.
- **NYXO: Deploy Bundle** deploys the workspace project (`nyxo.json`) or active `.nyx` file. A Quick Pick chooses a **Source bundle** (`nyxo deploy <path>`) or **Native AOT bundle** (`nyxo deploy <path> --aot`; requires a C compiler on `PATH`). Output defaults to `dist/<name>` and an existing non-empty output directory is refused by the CLI.
- **NYXO: Run Doctor** runs `nyxo doctor [workspace]` (or validates the bundle when the workspace is a deployment bundle) and reports tool, CPU, JIT, OpenCL/CUDA and native-AOT diagnostics, plus project validation. Missing GPUs or compilers are reported as information by `doctor`; an invalid project or bundle exits 1 and shows a warning.

## Language features and support status

Syntax rules follow the current NYXO front end: its lexer is based on CPython syntax, with NYXO's `.nyx` statement forms. The extension includes Python-compatible lexical patterns plus NYXO language registration; highlighting is editor grammar support, not a replacement parser.

- `@display`: implemented in the current runtime. The current CLI falls back to terminal output; this extension preserves that actual output.
- `@database`: implemented in the current runtime as a value-transform directive.
- `@web`: present in design specifications, but not implemented by the current CLI/runtime. The extension marks it unavailable and does not claim to run it.
- Structured display records are not emitted by the CLI as a machine-readable stream; output is plain stdout/stderr. No synthetic rich-display protocol is added.

Completions include the verified lexer keywords, core runtime built-ins and native modules. Function signatures and variable names are collected from the open document using lightweight source patterns. Hover provides those signatures and verified notes for directives. A full LSP is deferred until the parser exposes a stable editor-facing service; diagnostics use the real CLI in the meantime.

## AI support (`nyx_ai`)

The native AI stack is available to `.nyx` programs through `import nyx_ai` / `from nyx_ai import ...` when run with the current NYXO CLI on the interpreter/VM tiers (the native AOT compiler does not support `nyx_ai` imports). The extension provides editor support only; it does not bundle an AI runtime or GPU backend:

- `nyx_ai` appears in module completions, and `from nyx_ai import ...` offers top-level exports (`Tensor`, `Var`, `var`, `no_grad`, `nn`, `optim`, `losses`, `formats`, `agents`, `graph`, `generate`, `generate_greedy`, `train_bpe`, `split_tokens`).
- Hovering `nyx_ai.<name>` (or the exported names) shows a short, verified description, e.g. that CUDA is unavailable in this build. This includes the `nyx_ai.graph` GPU subset: `GpuCompiledGraph` / `graph.GpuCompiledGraph`, `compile_gpu`, `run_gpu`, `run_graph_gpu` and `check_gpu_supported` (float32 OpenCL subset; unsupported ops raise `NotImplementedError` at compile time; no CPU fallback; CUDA is not compiled into this build).
- Snippets (`nyxai`, `tensor`, `aistep`, `causallm`, `nyxagents`) insert working API shapes based on the executable examples in `examples/ai/`.
- Running an AI example works through the normal **NYXO: Run File** command, e.g. `examples/ai/01_tensor_basics.nyx`. Output appears in the NYXO Output channel. Full AI documentation is in `docs/ai/` in the NYXO repository.

## Mission 4 AI support (`nyxo.ai`)

The Mission 4 high-level API (`import nyxo.ai as ai`) gets first-class editor support, backed only by symbols that exist in the runtime:

- **Completions**: `import nyxo` / `from nyxo` module names; `from nyxo.ai import ...` offers the high-level exports (`Sequential`, `Dense`, `Linear`, `Embedding`, `LayerNorm`, `RmsNorm`, `BatchNorm1d`, `Dropout`, `Flatten`, `Conv2D`, `MaxPool2D`, `AvgPool2D`, activation layers, `MultiHeadAttention`, `MHA`, `GQA`, `TransformerBlock`, `Model`, `Dataset`, losses, optimizers, `load_model`, `save_model`, ...) plus the submodules (`tensor`, `autograd`, `nn`, `optim`, `losses`, `data`, `models`, `inference`, `agents`, `vector`, `train`, `device`, `graph`, `formats`, `vision`, `audio`, `video`). `from nyxo.ai.vision import ...`, `ai.<symbol>` and `ai.<submodule>.<item>` complete the corresponding items.
- **Hovers**: signatures and behavior notes for the four-line workflow (`Sequential`, `Dense`, `compile`, `fit`, `evaluate`, `predict*`, `save`, `summary`), `Dataset.from_csv/from_json/from_jsonl/from_text/from_images/from_arrays/from_tensor` and `split`, LoRA (`attach_lora`, `merge_lora`, `set_requires_grad`), `BatchNorm1d`, `label_smoothing`, `TransformerBlock`/`MultiHeadAttention`/`GQA`, `Model`, checkpoint I/O, media (`Image`, `Wav`, `Video`) and `device` helpers. Notes state real limits (e.g. custom `ai.Model` and unmerged LoRA adapters cannot be saved, CUDA is not compiled in).
- **Snippets**: `importai`, `nyxoai4` (complete four-line workflow), `nyxoaitransformer`, `nyxoaitext`, `nyxoaiimages`, `nyxoailora`, `nyxoaiinfer`, `nyxoaicustom`, `nyxoaimedia`, `nyxoaisave`.
- **Commands** (all call the real CLI and stream output to the **NYXO** Output channel):
  - **NYXO AI: New AI Project** — `nyxo ai init <name>` (prompts for a project directory name).
  - **NYXO AI: Check File with nyxo ai check** — `nyxo ai check <file> --json`.
  - **NYXO AI: Run AI Doctor** — `nyxo ai doctor [workspace]` (runtime, CPU/RAM, GPU/driver, backend and dependency report; exits 1 when `nyxo ai check` fails for a project).
  - **NYXO AI: Show Training Devices** — `nyxo ai devices`.
  - **NYXO AI: Quick Benchmark** — `nyxo ai benchmark --quick`.
  - **NYXO: Profile File** continues to work for AI scripts (`nyxo profile <file>`).
- **Diagnostics**: `nyxo check` stays the primary parser diagnostic source. For files that import `nyxo.ai` or `nyxo`, saving, opening or running **Check File** also runs `nyxo ai check <file> --json`; if it reports a problem not already shown by the syntax check, a warning diagnostic is added so the Problems panel is not silent.

The extension still does not bundle an AI runtime or GPU backend; it drives the selected `nyxo` executable. The smoke test (`npm run smoke`) verifies the new commands, completions, hovers, snippets and AI diagnostics headlessly against a real `nyxo` binary.

## Examples

See the sample files `examples/hello.nyx` and `examples/display.nyx`. These use syntax and runtime behavior verified against the current NYXO CLI. AI programs from the repository's `examples/ai/` directory (tensors, autograd, neural networks, transformer LM, agents, RAG, compiled graph, formats) can be run the same way.

## Troubleshooting

- **NYXO: CLI missing:** set `nyxo.executablePath`, select the runtime from the Command Palette, or add its directory to `PATH`.
- **Build reports a missing linker:** install/configure the Rust target's supported linker and rerun **NYXO: Build NYXO CLI**. The extension reports the build output without modifying toolchain settings.
- **No output from a bare expression:** NYXO does not implicitly echo expression values. Use `print(value)` or a supported `display` call.
- **`@web` does not run:** it is specified but unavailable in the current runtime implementation.
- **Stale parser diagnostics:** save the file or run **NYXO: Check File**. The CLI is the source of diagnostic truth.

## Development and packaging

```powershell
npm install
npm run compile
npm run smoke          # headless checks against a real nyxo executable (set NYXO_TEST_EXE if not on PATH)
npm run package
```

The packaged file is `nyxo-language-support-0.1.0.vsix` in this directory (rebuilt from the current `src/extension.ts` and `out/extension.js`). `npm run compile` type-checks the TypeScript extension source, and `npm run smoke` (`test/extension_smoke.js`) loads the compiled `out/extension.js` with a minimal `vscode` API stub. It verifies command registration, package contributions, completions, hovers, format diagnostics/edits, and runs the CLI-backed commands (`nyxo test`, `nyxo deploy` + `nyxo verify`, `nyxo doctor`, `nyxo profile`) against the scaffolded project and a real `nyxo` executable. The build host does not have the VS Code desktop application installed, so interactive UI behavior inside a live VS Code window was not exercised; the smoke harness covers activation, providers and command wiring headlessly.
