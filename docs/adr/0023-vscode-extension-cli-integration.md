# ADR-0023: Omniversal P12 - VS Code extension CLI integration and headless smoke verification

- **Status:** Accepted (implementation record). Extends the existing
  `editors/vscode/` extension; no new npm dependencies and no VS Code API
  additions beyond stable providers/menus. Depends on the P10 GPU-graph
  runtime bridge (ADR-0021) and P11 CLI commands (ADR-0022).
- **Date:** 2026-12-28
- **Deciders:** NYXO tooling / Omniversal program
- **Related:** [ADR-0009](0009-tiered-execution-implementation.md),
  [ADR-0010](0010-native-compiler-backend.md),
  [ADR-0021](0021-aig-opencl-gpu-execution.md),
  [ADR-0022](0022-cli-project-deploy-and-doctor.md).

## Context

The existing extension (0.1.0 package) contributed six commands
(`runFile`, `stopExecution`, `selectRuntime`, `buildCli`, `openTerminal`,
`checkFile`), language registration, snippets, completions, hovers and
`nyxo check` diagnostics. The Omniversal program asks for real productivity
integration with the newly implemented CLI capabilities (`nyxo fmt`,
`nyxo profile`, `nyxo test`, `nyxo deploy`, `nyxo doctor`) and for the
`nyx_ai.graph` explicit OpenCL subset to be discoverable in the editor.

The build host does not have the VS Code desktop application installed and no
extension-host test runner (`@vscode/test-electron`) is available offline.
The extension must therefore be verified without claiming an interactive VS
Code UI session.

## Decision

Extend `editors/vscode/src/extension.ts` and `package.json` (extension package
version remains 0.1.0):

1. **New commands contributed and registered** (11 total):
   - `nyxo.formatDocument` - **NYXO: Format File (nyxo fmt)**; saves the file,
     runs `nyxo fmt <file>`, applies the returned source as a `WorkspaceEdit`
     when it differs, reports parse diagnostics to the Problems panel on
     failure, and is also registered as the `.nyx` document formatting
     provider.
   - `nyxo.profileFile` - **NYXO: Profile File**; runs `nyxo profile <file>`
     through the shared output-channel process runner (actual stdout/stderr
     and exit code).
   - `nyxo.runTests` - **NYXO: Run Tests**; runs `nyxo test <dir>` from the
     workspace folder (or active file's directory) with the test directory
     from new setting `nyxo.testDirectory` (default `tests`), reporting a
     pass/failure notification.
   - `nyxo.deployBundle` - **NYXO: Deploy Bundle**; picks the workspace
     project (`nyxo.json`) or the active `.nyx` file and asks via Quick Pick
     for a source bundle or a native AOT bundle (`nyxo deploy <path>` or
     `nyxo deploy <path> --aot`). It relies on the CLI's own output directory
     rules (`dist/<name>`, non-empty output refused).
   - `nyxo.runDoctor` - **NYXO: Run Doctor**; runs `nyxo doctor [workspace]`
     for environment diagnostics and project/bundle validation.
2. **Menu contributions** add the profile and format commands to the editor
   context menu for `.nyx` files (joining run and check); the editor/title
   menu keeps the Run button, and command-palette entries exist for all 11
   commands.
3. **Hover/completion updates** for the P10 GPU graph surface:
   `nyxAiSymbols` includes `graph.Graph`, `graph.GpuCompiledGraph`,
   `compile_gpu`, `run_gpu`, `run_graph_gpu` and `check_gpu_supported` (plus
   the updated `graph` description). Hover resolves full dotted names first
   (e.g. `nyx_ai.graph.check_gpu_supported` strips `nyx_ai.`), then the last
   segment, so module-qualified references also show documentation.
4. **Headless smoke harness** (`editors/vscode/test/extension_smoke.js`,
   `npm run smoke`): loads the compiled `out/extension.js` with a minimal
   `vscode` API stub (no new dependencies; plain Node `assert`) and checks:
   - activation registers all 11 commands, 1 completion provider, 1 hover
     provider, 1 formatting provider, and `package.json` contributes the new
     commands;
   - `from nyx_ai import` completions include `graph`;
   - hovers for `graph.GpuCompiledGraph`, `nyx_ai.graph.check_gpu_supported`
     and `run_graph_gpu` return the documented text (the first run exposed
     that multi-segment `nyx_ai.graph.check_gpu_supported` did not resolve;
     fixed in the hover provider);
   - `nyxo.formatDocument` on an invalid file shows an error message and
     populates diagnostics; on the scaffolded `main.nyx` it succeeds and
     leaves the already-formatted source unchanged; the formatting provider
     returns edits without throwing;
   - `nyxo.runTests` on a scaffolded project (`nyxo new`) completes through
     the real CLI with `test: 1 cases, 0 failures` in the output channel;
   - `nyxo.deployBundle` (Source bundle) creates `dist/demo/nyxo-deploy.json`
     and `nyxo verify` accepts the result;
   - `nyxo.runDoctor` prints `opencl_gpu: available=`, `project: kind=project`
     and `status: ok`;
   - `nyxo.profileFile` prints `Hello, world!` and `profile: tier=3` and the
     exit code line.
   The harness exit is 0 on success, 1 on failure, and fails clearly if no
   `nyxo` executable is found unless `NYXO_TEST_EXE` is set (the default
   lookups are the debug target, then `release/nyxo.exe`).
5. Recompile `out/extension.js` with the local `node_modules/.bin/tsc.cmd`
   (TypeScript 5.9.3) and repackage
   `nyxo-language-support-0.1.0.vsix` with `vsce.cmd` 3.9.2
   (`--allow-missing-repository`), which embeds the updated manifest,
   `out/extension.js`, README and providers.
6. Documentation updates: `editors/vscode/README.md` documents the new
   commands, hover coverage, the `nyxo.testDirectory` setting, the smoke
   harness and explicitly states that no live VS Code window was exercised on
   the build host.

## Verification

On 2026-12-28, `tsc -p .` exited 0, `node test/extension_smoke.js` (with
`NYXO_TEST_EXE` pointing at the P11 debug `nyxo.exe`) printed
`extension smoke: OK (commands=11, CLI=...)` and exited 0, and `vsce package`
produced a VSIX containing the updated `extension/out/extension.js` (the
packaged file was unzipped in memory and checked for `nyxo.runDoctor`,
`nyxo.formatDocument` and `deployBundle`). The extension smoke is a manual
npm script, not part of `cargo test --offline --workspace`, so the workspace
test count (401 after P11) is unchanged.

## Consequences

- Users get format, profile, test, deploy and doctor actions inside VS Code,
  all executing the real CLI with its real diagnostics and exit codes.
- Native AOT deployment from the editor fails explicitly when no C compiler is
  available (as on the build host); the source bundle path works without one.
- Extension package version stays 0.1.0 to match the language release; the
  committed `.vsix` is rebuilt from the updated source. No marketplace
  publishing, signing or installation on the build host is claimed.
- The smoke harness stubs the `vscode` module rather than running inside an
  Electron extension host; features that depend on real Quick Pick focus,
  editor rendering or workspace trust were not exercised interactively.

## Alternatives considered

- Adding `@vscode/test-electron` and launching a real VS Code instance:
  rejected because VS Code is not installed and the test runner cannot be
  fetched offline; a stub harness still exercises the compiled extension and
  the real CLI end to end.
- Implementing an in-extension AI runtime or formatting engine: rejected -
  the CLI is the single source of truth for diagnostics, formatting, testing,
  deployment and doctor output.
- Bumping the extension version and retaining the old VSIX: deferred to keep
  the tracked package name and installer instructions stable for this pass.

## Limitations

- Not tested interactively in a VS Code window on the build host.
- `deployBundle` uses the CLI default output directory (`dist/<name>`); there
  is no output path picker in the editor command, and a non-empty existing
  bundle directory must be removed/replaced by the user before re-deploying.
- `runTests` runs the configured test directory only; it does not discover
  Cargo/Rust tests or run coverage.
- `nyxo fmt` in 0.1.0 is a simple line printer (no configuration, no import
  sorting, no range formatting); the provider formats the whole document.
- No `nyxo lsp`/DAP integration, inlay hints or semantic tokens; language
  intelligence remains keyword/builtin/document-symbol based.
