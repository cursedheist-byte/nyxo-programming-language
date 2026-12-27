# NYXO Language Support for Visual Studio Code

Extension ID: `nyxo.nyxo-language-support`

This extension adds `.nyx` language recognition, NYXO syntax highlighting, indentation and bracket support, snippets, completions and hovers, parser diagnostics from `nyxo check`, and execution through the real NYXO CLI.

## Requirements

- Visual Studio Code 1.85 or newer.
- A built NYXO CLI executable, or a Rust/Cargo toolchain and the NYXO source workspace if you need to build it from the extension.

The supported CLI commands were verified from the current CLI source and help output:

```text
nyxo run <file>
nyxo check <file>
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
- Hovering `nyx_ai.<name>` (or the exported names) shows a short, verified description, e.g. that CUDA is unavailable in this build.
- Snippets (`nyxai`, `tensor`, `aistep`, `causallm`, `nyxagents`) insert working API shapes based on the executable examples in `examples/ai/`.
- Running an AI example works through the normal **NYXO: Run File** command, e.g. `examples/ai/01_tensor_basics.nyx`. Output appears in the NYXO Output channel. Full AI documentation is in `docs/ai/` in the NYXO repository.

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
npm run package
```

The packaged file is `nyxo-language-support-0.1.0.vsix` in this directory. `npm run compile` checks the TypeScript extension source; package and manual VS Code execution are separate verification steps.
