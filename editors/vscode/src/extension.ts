import * as vscode from 'vscode';
import { ChildProcessWithoutNullStreams, spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { delimiter, dirname, join, resolve } from 'node:path';

const diagnosticCollectionName = 'nyxo';
const keywordList = [
  'False', 'None', 'True', 'and', 'as', 'assert', 'async', 'await', 'break', 'class', 'continue',
  'def', 'del', 'elif', 'else', 'except', 'finally', 'for', 'from', 'global', 'if', 'import',
  'in', 'is', 'lambda', 'nonlocal', 'not', 'or', 'pass', 'raise', 'return', 'try', 'while',
  'with', 'yield', 'match', 'case', 'type'
];
const builtinList = [
  'abs', 'all', 'any', 'bool', 'bytes', 'callable', 'chr', 'classmethod', 'dict', 'dir', 'divmod',
  'enumerate', 'filter', 'float', 'format', 'frozenset', 'getattr', 'hasattr', 'hash', 'id', 'input',
  'int', 'isinstance', 'issubclass', 'iter', 'len', 'list', 'map', 'max', 'min', 'next', 'object',
  'open', 'pow', 'print', 'property', 'range', 'repr', 'reversed', 'round', 'set', 'setattr', 'slice',
  'sorted', 'staticmethod', 'str', 'sum', 'super', 'tuple', 'type', 'vars', 'zip'
];
const runtimeModules = [
  'ast', 'cmath', 'collections', 'dataclasses', 'datetime', 'functools', 'io', 'itertools', 'json',
  'math', 'ntpath', 'operator', 'os', 'os.path', 'pathlib', 'posixpath', 'random', 're', 'string',
  'sys', 'tempfile', 'time', 'types', 'nyx_ai'
];
const nyxAiSymbols: Record<string, string> = {
  Tensor: 'nyx_ai tensor: `Tensor(data, shape=..., dtype=...)` with operators, `matmul`, `reshape`, `tolist`, `dtype`, `device`.',
  Var: 'nyx_ai autograd variable: `var(tensor, requires_grad=True)`, `backward()`, `grad()`, `zero_grad()`, `detach()`.',
  var: 'nyx_ai helper that wraps a Tensor as an autograd Var.',
  no_grad: 'nyx_ai helper/context manager that disables autograd graph recording.',
  nn: 'nyx_ai neural networks: Linear, Embedding, LayerNorm, RmsNorm, Dropout, Sequential, CausalLM, ModelConfig, Tokenizer, Trainer.',
  optim: 'nyx_ai optimizers: SGD, Adam, AdamW.',
  losses: 'nyx_ai losses: mse_loss, l1_loss, cross_entropy_loss, nll_loss, bce_with_logits_loss.',
  formats: 'nyx_ai model formats: Safetensors, GGUF subset, ONNX subset, tokenizer JSON.',
  agents: 'nyx_ai agents and RAG: providers, ToolRegistry, Agent, workflows, memory, VectorIndex, Retriever.',
  graph: 'nyx_ai graph optimizer: Graph, CompiledGraph, run_graph (CPU kernels; CUDA is unavailable in this build).',
  generate: 'nyx_ai sampling helper for CausalLM (temperature, top-k, top-p, repetition penalty, stop sequences).',
  generate_greedy: 'nyx_ai greedy generation helper for CausalLM.',
  train_bpe: 'nyx_ai BPE tokenizer trainer.',
  split_tokens: 'nyx_ai dataset split helper returning train/validation CausalLmDatasets.'
};

let activeProcess: ChildProcessWithoutNullStreams | undefined;
let diagnostics: vscode.DiagnosticCollection;
let status: vscode.StatusBarItem;
let output: vscode.OutputChannel;

function config() { return vscode.workspace.getConfiguration('nyxo'); }

function workspaceFor(uri: vscode.Uri): vscode.WorkspaceFolder | undefined {
  return vscode.workspace.getWorkspaceFolder(uri);
}

function workingDirectory(uri?: vscode.Uri): string {
  if (uri) return workspaceFor(uri)?.uri.fsPath ?? dirname(uri.fsPath);
  return vscode.workspace.workspaceFolders?.[0]?.uri.fsPath ?? process.cwd();
}

function executableCandidates(): string[] {
  const configured = config().get<string>('executablePath', '').trim();
  const envConfigured = process.env.NYXO_CLI?.trim();
  const names = process.platform === 'win32' ? ['nyxo.exe', 'nyxo'] : ['nyxo'];
  const found: string[] = [];
  if (configured) found.push(resolve(configured));
  if (envConfigured) found.push(resolve(envConfigured));
  for (const dir of (process.env.PATH ?? '').split(delimiter).filter(Boolean)) {
    for (const name of names) found.push(join(dir, name));
  }
  return [...new Set(found)];
}

function findExecutable(): string | undefined {
  return executableCandidates().find(candidate => existsSync(candidate));
}

function updateStatus(): void {
  const exe = findExecutable();
  status.text = exe ? `$(check) NYXO: ${basenameForStatus(exe)}` : '$(warning) NYXO: CLI missing';
  status.tooltip = exe ? `NYXO runtime: ${exe}` : 'Select NYXO Runtime or set nyxo.executablePath';
  status.command = 'nyxo.selectRuntime';
  status.backgroundColor = exe ? undefined : new vscode.ThemeColor('statusBarItem.warningBackground');
  status.show();
}

function basenameForStatus(path: string): string {
  return path.split(/[\\/]/).pop() || path;
}

function ensureNyxoEditor(): vscode.TextEditor | undefined {
  const editor = vscode.window.activeTextEditor;
  if (!editor || editor.document.languageId !== 'nyxo') {
    void vscode.window.showInformationMessage('Open a .nyx file to use this NYXO command.');
    return undefined;
  }
  return editor;
}

function diagnosticFromCliLine(text: string, filePath: string, severity: vscode.DiagnosticSeverity): vscode.Diagnostic[] {
  const out: vscode.Diagnostic[] = [];
  let pending: { severity: vscode.DiagnosticSeverity; code: string; message: string } | undefined;
  for (const line of text.split(/\r?\n/)) {
    const head = line.match(/^\s*(error|warning)\[([^\]]+)\]:\s*(.*)$/i);
    if (head) {
      pending = {
        severity: head[1].toLowerCase() === 'warning' ? vscode.DiagnosticSeverity.Warning : severity,
        code: head[2], message: head[3]
      };
      continue;
    }
    const location = line.match(/^\s*(?:→|-->)\s+(.+):(\d+):(\d+)\s*$/);
    if (pending && location) {
      const sourcePath = resolve(location[1]);
      if (sourcePath.toLowerCase() === resolve(filePath).toLowerCase()) {
        const lineNumber = Math.max(0, Number(location[2]) - 1);
        const column = Math.max(0, Number(location[3]) - 1);
        const range = new vscode.Range(lineNumber, column, lineNumber, column + 1);
        const item = new vscode.Diagnostic(range, pending.message, pending.severity);
        item.code = pending.code;
        item.source = 'NYXO';
        out.push(item);
      }
      pending = undefined;
    }
  }
  return out;
}

async function checkDocument(document: vscode.TextDocument): Promise<void> {
  if (document.languageId !== 'nyxo' || document.isUntitled) return;
  const executable = findExecutable();
  if (!executable) {
    diagnostics.delete(document.uri);
    updateStatus();
    return;
  }
  const result = await collectProcess(executable, ['check', document.uri.fsPath], workingDirectory(document.uri));
  const items = diagnosticFromCliLine(result.stderr + result.stdout, document.uri.fsPath, vscode.DiagnosticSeverity.Error);
  diagnostics.set(document.uri, items);
}

type ProcessResult = { stdout: string; stderr: string; code: number | null };

function collectProcess(command: string, args: string[], cwd: string): Promise<ProcessResult> {
  return new Promise(resolveResult => {
    let stdout = '';
    let stderr = '';
    let child: ChildProcessWithoutNullStreams;
    try { child = spawn(command, args, { cwd, shell: false, windowsHide: true }); }
    catch (error) { resolveResult({ stdout, stderr: String(error), code: 1 }); return; }
    child.stdout.on('data', chunk => stdout += chunk.toString());
    child.stderr.on('data', chunk => stderr += chunk.toString());
    child.on('error', error => { stderr += `${error.message}\n`; });
    child.on('close', code => resolveResult({ stdout, stderr, code }));
  });
}

function startOutputProcess(command: string, args: string[], cwd: string, onExit?: (result: ProcessResult) => void): void {
  output.clear();
  output.appendLine('$ ' + command + ' ' + args.join(' '));
  output.appendLine('');
  output.show(true);
  let stdout = '';
  let stderr = '';
  let child: ChildProcessWithoutNullStreams;
  try {
    child = spawn(command, args, { cwd, shell: false, windowsHide: true });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    output.appendLine('[stderr] ' + message);
    output.appendLine('[process exited with code 1]');
    onExit?.({ stdout, stderr: message, code: 1 });
    return;
  }
  activeProcess = child;
  child.stdout.on('data', chunk => { const text = chunk.toString(); stdout += text; output.append(text); });
  child.stderr.on('data', chunk => { const text = chunk.toString(); stderr += text; output.append('[stderr] ' + text); });
  child.on('error', error => { stderr += error.message + '\n'; output.appendLine('[stderr] ' + error.message); });
  child.on('close', (code, signal) => {
    if (activeProcess === child) activeProcess = undefined;
    if (code === null) output.appendLine('\n[process terminated' + (signal ? ' by ' + signal : '') + ']');
    else output.appendLine('\n[process exited with code ' + code + ']');
    onExit?.({ stdout, stderr, code });
  });
}

async function runFile(): Promise<void> {
  const editor = ensureNyxoEditor();
  if (!editor) return;
  if (!await editor.document.save()) return;
  const executable = findExecutable();
  if (!executable) {
    updateStatus();
    void vscode.window.showErrorMessage('NYXO CLI was not found. Select a runtime or set nyxo.executablePath.');
    return;
  }
  if (activeProcess) {
    void vscode.window.showWarningMessage('A NYXO process is already running. Stop it before starting another.');
    return;
  }
  diagnostics.delete(editor.document.uri);
  startOutputProcess(executable, ['run', editor.document.uri.fsPath], workingDirectory(editor.document.uri), result => {
    const runtimeErrors = parseRuntimeError(result.stderr, editor.document.uri.fsPath);
    if (runtimeErrors.length) diagnostics.set(editor.document.uri, runtimeErrors);
  });
}

function parseRuntimeError(text: string, filePath: string): vscode.Diagnostic[] {
  const frames = [...text.matchAll(/^\s*-->\s+(.+):(\d+):(\d+)\s*$/gm)];
  const finalError = [...text.matchAll(/^([A-Za-z_][\w.]*Error|[A-Za-z_][\w.]*Exception):\s*(.*)$/gm)].pop();
  if (!frames.length || !finalError) return [];
  const frame = frames[frames.length - 1];
  if (resolve(frame[1]).toLowerCase() !== resolve(filePath).toLowerCase()) return [];
  const line = Math.max(0, Number(frame[2]) - 1);
  const col = Math.max(0, Number(frame[3]) - 1);
  const item = new vscode.Diagnostic(new vscode.Range(line, col, line, col + 1), `${finalError[1]}: ${finalError[2]}`, vscode.DiagnosticSeverity.Error);
  item.source = 'NYXO runtime';
  return [item];
}

async function selectRuntime(): Promise<void> {
  const selected = await vscode.window.showOpenDialog({ canSelectFiles: true, canSelectFolders: false, canSelectMany: false, title: 'Select the NYXO CLI executable', filters: process.platform === 'win32' ? { 'NYXO CLI': ['exe'] } : undefined });
  if (!selected?.[0]) return;
  const folder = vscode.workspace.workspaceFolders?.[0];
  await config().update('executablePath', selected[0].fsPath, folder ? vscode.ConfigurationTarget.Workspace : vscode.ConfigurationTarget.Global);
  updateStatus();
  void vscode.window.showInformationMessage(`NYXO runtime selected: ${selected[0].fsPath}`);
}

function locateRuntimeWorkspace(): string | undefined {
  const configured = config().get<string>('runtimeWorkspace', '').trim();
  if (configured && existsSync(join(configured, 'crates', 'nyxo_cli', 'Cargo.toml'))) return resolve(configured);
  for (const folder of vscode.workspace.workspaceFolders ?? []) {
    const candidate = folder.uri.fsPath;
    if (existsSync(join(candidate, 'crates', 'nyxo_cli', 'Cargo.toml'))) return candidate;
  }
  return undefined;
}

async function buildCli(): Promise<void> {
  const root = locateRuntimeWorkspace();
  if (!root) {
    const selected = await vscode.window.showOpenDialog({ canSelectFiles: false, canSelectFolders: true, canSelectMany: false, title: 'Select NYXO Rust workspace (contains crates/nyxo_cli)' });
    if (!selected?.[0]) return;
    const path = selected[0].fsPath;
    if (!existsSync(join(path, 'crates', 'nyxo_cli', 'Cargo.toml'))) {
      void vscode.window.showErrorMessage('The selected folder does not contain crates/nyxo_cli/Cargo.toml.');
      return;
    }
    await config().update('runtimeWorkspace', path, vscode.workspace.workspaceFolders?.[0] ? vscode.ConfigurationTarget.Workspace : vscode.ConfigurationTarget.Global);
    startBuild(path);
    return;
  }
  startBuild(root);
}

function startBuild(root: string): void {
  const cargo = process.platform === 'win32' ? 'cargo.exe' : 'cargo';
  startOutputProcess(cargo, ['build', '-p', 'nyxo_cli'], root, result => {
    if (result.code === 0) {
      const built = [join(root, 'target', 'debug', process.platform === 'win32' ? 'nyxo.exe' : 'nyxo'), join(root, 'target', 'release', process.platform === 'win32' ? 'nyxo.exe' : 'nyxo')].find(existsSync);
      if (built) void config().update('executablePath', built, vscode.workspace.workspaceFolders?.[0] ? vscode.ConfigurationTarget.Workspace : vscode.ConfigurationTarget.Global);
      updateStatus();
      void vscode.window.showInformationMessage('NYXO CLI build completed.');
    } else {
      void vscode.window.showErrorMessage(`NYXO CLI build failed with exit code ${result.code ?? 1}.`);
    }
  });
}

function openNyxoTerminal(): void {
  const editor = vscode.window.activeTextEditor;
  const terminal = vscode.window.createTerminal({ name: 'NYXO Terminal', cwd: editor ? workingDirectory(editor.document.uri) : workingDirectory() });
  terminal.show();
}

function stopExecution(): void {
  if (!activeProcess) {
    void vscode.window.showInformationMessage('No NYXO process is currently running.');
    return;
  }
  activeProcess.kill();
}

function documentSymbols(document: vscode.TextDocument): Array<{ name: string; signature: string; line: number; detail: string }> {
  const text = document.getText();
  const functions: Array<{ name: string; signature: string; line: number; detail: string }> = [];
  const regex = /^\s*def\s+([\p{L}_][\p{L}\p{N}_]*)\s*\(([^\n]*)\)\s*(?:->\s*([^:\n]+))?:/gmu;
  for (const match of text.matchAll(regex)) {
    const before = text.slice(0, match.index ?? 0);
    const line = before.split('\n').length - 1;
    const signature = `${match[1]}(${match[2].trim()})${match[3] ? ` -> ${match[3].trim()}` : ''}`;
    const lineText = document.lineAt(line).text;
    const docLine = line > 0 ? document.lineAt(line - 1).text.trim() : '';
    functions.push({ name: match[1], signature, line, detail: docLine.startsWith('#') ? docLine.replace(/^#\s?/, '') : lineText.trim() });
  }
  return functions;
}

class NyxoCompletionProvider implements vscode.CompletionItemProvider {
  provideCompletionItems(document: vscode.TextDocument, position: vscode.Position): vscode.CompletionItem[] {
    const linePrefix = document.lineAt(position.line).text.slice(0, position.character);
    const items: vscode.CompletionItem[] = [];
    if (/^\s*(?:from\s+[\w.]*|import\s+[\w.]*)$/.test(linePrefix)) {
      for (const name of runtimeModules) {
        const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Module);
        item.detail = name === 'nyx_ai' ? 'NYXO native AI stack (CPU-first; CUDA unavailable in this build)' : 'NYXO runtime module';
        items.push(item);
      }
      return items;
    }
    if (/^\s*from\s+nyx_ai\s+import\s+[\w,\s]*$/.test(linePrefix)) {
      for (const [name, description] of Object.entries(nyxAiSymbols)) {
        const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Module);
        item.detail = 'nyx_ai export';
        item.documentation = new vscode.MarkdownString(description);
        items.push(item);
      }
      return items;
    }
    for (const word of keywordList) {
      const item = new vscode.CompletionItem(word, vscode.CompletionItemKind.Keyword);
      item.insertText = word;
      items.push(item);
    }
    for (const name of builtinList) {
      const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Function);
      item.detail = 'NYXO built-in';
      items.push(item);
    }
    for (const [name, description] of Object.entries({
      display: 'Implemented: captures output to the terminal in this runtime tier.',
      database: 'Implemented value-transform directive in the NYXO runtime.',
      web: 'Not implemented in the current NYXO CLI/runtime.'
    })) {
      const item = new vscode.CompletionItem(`@${name}`, vscode.CompletionItemKind.Keyword);
      item.insertText = `@${name}`;
      item.detail = description;
      items.push(item);
    }
    for (const symbol of documentSymbols(document)) {
      const item = new vscode.CompletionItem(symbol.name, vscode.CompletionItemKind.Function);
      item.detail = symbol.signature;
      item.documentation = symbol.detail;
      item.insertText = new vscode.SnippetString(`${symbol.name}($0)`);
      items.push(item);
    }
    const defined = new Set<string>();
    const variableRegex = /^\s*([\p{L}_][\p{L}\p{N}_]*)\s*(?::[^=]+)?=/gmu;
    for (const match of document.getText().matchAll(variableRegex)) defined.add(match[1]);
    for (const name of defined) {
      const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Variable);
      item.detail = 'Variable in this document';
      items.push(item);
    }
    return items;
  }
}

class NyxoHoverProvider implements vscode.HoverProvider {
  provideHover(document: vscode.TextDocument, position: vscode.Position): vscode.Hover | undefined {
    const range = document.getWordRangeAtPosition(position, /@?[\p{L}_][\p{L}\p{N}_.]*/u);
    if (!range) return undefined;
    const word = document.getText(range).replace(/^@/, '');
    const fn = documentSymbols(document).find(symbol => symbol.name === word);
    if (fn) return new vscode.Hover(new vscode.MarkdownString(`**NYXO function**\n\n\`${fn.signature}\`\n\n${fn.detail}`), range);
    const descriptions: Record<string, string> = {
      display: '`@display` captures stdout from a decorated function or statement and routes it to the terminal. The current CLI exposes plain text output.',
      database: '`@database` is implemented as a NYXO value-transform directive. See `docs/spec/06-builtins.md` for its runtime behavior.',
      web: '`@web` is specified in the design documents but is not implemented in the current runtime.',
      print: 'Writes values to the NYXO process standard output.',
      len: 'Returns the number of items in a sequence or collection.',
      range: 'Produces an integer range for iteration.'
    };
    const aiKey = word.startsWith('nyx_ai.') ? word.slice('nyx_ai.'.length) : word;
    const aiDescription = nyxAiSymbols[aiKey];
    if (aiDescription) return new vscode.Hover(new vscode.MarkdownString(aiDescription), range);
    const description = descriptions[word];
    if (description) return new vscode.Hover(new vscode.MarkdownString(description), range);
    const builtin = builtinList.find(name => name === word);
    if (builtin) return new vscode.Hover(new vscode.MarkdownString(`NYXO built-in function \`${builtin}\`.`), range);
    return undefined;
  }
}

export function activate(context: vscode.ExtensionContext): void {
  output = vscode.window.createOutputChannel('NYXO');
  diagnostics = vscode.languages.createDiagnosticCollection(diagnosticCollectionName);
  status = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 20);
  context.subscriptions.push(diagnostics, status, output);
  updateStatus();

  context.subscriptions.push(
    vscode.commands.registerCommand('nyxo.runFile', runFile),
    vscode.commands.registerCommand('nyxo.stopExecution', stopExecution),
    vscode.commands.registerCommand('nyxo.selectRuntime', selectRuntime),
    vscode.commands.registerCommand('nyxo.buildCli', buildCli),
    vscode.commands.registerCommand('nyxo.openTerminal', openNyxoTerminal),
    vscode.commands.registerCommand('nyxo.checkFile', async () => {
      const editor = ensureNyxoEditor();
      if (editor) await checkDocument(editor.document);
    }),
    vscode.languages.registerCompletionItemProvider({ language: 'nyxo' }, new NyxoCompletionProvider(), '.', '@'),
    vscode.languages.registerHoverProvider({ language: 'nyxo' }, new NyxoHoverProvider()),
    vscode.workspace.onDidSaveTextDocument(document => {
      if (document.languageId === 'nyxo' && config().get<boolean>('checkOnSave', true)) void checkDocument(document);
    }),
    vscode.workspace.onDidOpenTextDocument(document => {
      if (document.languageId === 'nyxo' && config().get<boolean>('checkOnSave', true)) void checkDocument(document);
    }),
    vscode.workspace.onDidChangeConfiguration(event => {
      if (event.affectsConfiguration('nyxo')) updateStatus();
    })
  );
}

export function deactivate(): void {
  activeProcess?.kill();
  output?.dispose();
  diagnostics?.dispose();
  status?.dispose();
}
