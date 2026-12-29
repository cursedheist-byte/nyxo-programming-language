#!/usr/bin/env node
// Headless smoke test for the compiled VS Code extension (out/extension.js).
// VS Code is not installed on the build host, so this script loads the real
// compiled extension with a minimal `vscode` API stub and exercises command
// registration, completions, hover on the GPU graph symbols, formatting
// diagnostics and the CLI-backed commands (test/profile/deploy/doctor) against
// a real `nyxo` executable.
'use strict';

const assert = require('node:assert');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const Module = require('node:module');
const { execFileSync } = require('node:child_process');

function findNyxoExe() {
  // Prefer a fresh cargo build (release, then debug) over the frozen historical
  // release/nyxo.exe, which predates the `nyxo ai` commands used by this smoke test.
  const candidates = [
    process.env.NYXO_TEST_EXE,
    'E:\\nyxo-target\\x86_64-pc-windows-gnu\\release\\nyxo.exe',
    'E:\\nyxo-target\\x86_64-pc-windows-gnu\\debug\\nyxo.exe',
    path.resolve(__dirname, '..', '..', '..', 'target', 'release', 'nyxo.exe'),
    path.resolve(__dirname, '..', '..', '..', 'target', 'debug', 'nyxo.exe'),
    path.resolve(__dirname, '..', '..', '..', 'release', 'nyxo.exe'),
  ].filter(Boolean);
  for (const c of candidates) if (fs.existsSync(c)) return c;
  return undefined;
}
const nyxoExe = findNyxoExe();
if (!nyxoExe) {
  console.log('extension smoke: no nyxo executable found (set NYXO_TEST_EXE); skipping CLI-backed checks');
  process.exit(0);
}

// ---------------------------------------------------------------------------
// Minimal vscode API stub
// ---------------------------------------------------------------------------
class Position {
  constructor(line, character) { this.line = line; this.character = character; }
}
class Range {
  constructor(startLine, startChar, endLine, endChar) {
    // Accept either (Position, Position) or (line, char, line, char).
    if (typeof startLine === 'object') {
      this.start = startLine; this.end = startChar;
    } else {
      this.start = new Position(startLine, startChar);
      this.end = new Position(endLine, endChar);
    }
  }
}
class Diagnostic {
  constructor(range, message, severity) { this.range = range; this.message = message; this.severity = severity; }
}
class CompletionItem {
  constructor(label, kind) { this.label = label; this.kind = kind; }
}
class MarkdownString {
  constructor(value) { this.value = value; }
}
class Hover {
  constructor(contents, range) { this.contents = contents; this.range = range; }
}
class SnippetString {
  constructor(value) { this.value = value; }
}
class WorkspaceEdit {
  constructor() { this.edits = []; }
  replace(uri, range, newText) { this.edits.push({ uri, range, newText }); }
}
class ThemeColor {
  constructor(id) { this.id = id; }
}

const commands = new Map();
const completionProviders = [];
const hoverProviders = [];
const formattingProviders = [];
const messages = { info: [], error: [], warning: [] };
const diagnosticsMap = new Map();
let outputText = '';
const outputChannel = {
  clear() { outputText = ''; },
  append(s) { outputText += s; },
  appendLine(s) { outputText += s + '\n'; },
  show() {},
  dispose() {},
};
const statusItem = { text: '', tooltip: '', command: '', backgroundColor: undefined, show() {}, dispose() {} };
const configValues = { executablePath: '', runtimeWorkspace: '', checkOnSave: true, testDirectory: 'tests' };
let workspaceFolders = [];
let activeEditor;
let quickPickChoice;
let inputBoxValue;
let appliedEdits = 0;

const vscode = {
  DiagnosticSeverity: { Error: 0, Warning: 1, Information: 2, Hint: 3 },
  StatusBarAlignment: { Left: 1, Right: 2 },
  CompletionItemKind: { Module: 1, Keyword: 2, Function: 3, Variable: 4 },
  Position, Range, Diagnostic, CompletionItem, MarkdownString, Hover, SnippetString,
  WorkspaceEdit, ThemeColor,
  TextEdit: { replace(range, newText) { return { range, newText }; } },
  commands: {
    registerCommand(name, fn) { commands.set(name, fn); return { dispose() {} }; },
  },
  languages: {
    createDiagnosticCollection() {
      return {
        set(uri, items) { diagnosticsMap.set(uri.fsPath, items); },
        delete(uri) { diagnosticsMap.delete(uri.fsPath); },
        dispose() {},
      };
    },
    registerCompletionItemProvider(selector, provider) { completionProviders.push(provider); return { dispose() {} }; },
    registerHoverProvider(selector, provider) { hoverProviders.push(provider); return { dispose() {} }; },
    registerDocumentFormattingEditProvider(selector, provider) { formattingProviders.push(provider); return { dispose() {} }; },
  },
  workspace: {
    getConfiguration() {
      return {
        get(key, def) { return key in configValues ? configValues[key] : def; },
        update(key, value) { configValues[key] = value; return Promise.resolve(); },
      };
    },
    get workspaceFolders() { return workspaceFolders; },
    getWorkspaceFolder(uri) {
      return workspaceFolders.find(f => uri.fsPath.toLowerCase().startsWith(f.uri.fsPath.toLowerCase()));
    },
    onDidSaveTextDocument() { return { dispose() {} }; },
    onDidOpenTextDocument() { return { dispose() {} }; },
    onDidChangeConfiguration() { return { dispose() {} }; },
    applyEdit(edit) { appliedEdits += edit.edits.length; return Promise.resolve(true); },
  },
  window: {
    createOutputChannel() { return outputChannel; },
    createStatusBarItem() { return statusItem; },
    get activeTextEditor() { return activeEditor; },
    showInformationMessage(msg) { messages.info.push(msg); return Promise.resolve(undefined); },
    showErrorMessage(msg) { messages.error.push(msg); return Promise.resolve(undefined); },
    showWarningMessage(msg) { messages.warning.push(msg); return Promise.resolve(undefined); },
    showQuickPick() { return Promise.resolve(quickPickChoice); },
    showInputBox() { return Promise.resolve(inputBoxValue); },
    showOpenDialog() { return Promise.resolve(undefined); },
    createTerminal() { return { show() {} }; },
  },
};

const origLoad = Module._load;
Module._load = function (request, parent, isMain) {
  if (request === 'vscode') return vscode;
  return origLoad.apply(this, arguments);
};

// ---------------------------------------------------------------------------
// Fake document helper
// ---------------------------------------------------------------------------
class FakeDocument {
  constructor(filePath, text, languageId = 'nyxo') {
    this.uri = { fsPath: filePath };
    this._text = text;
    this.languageId = languageId;
    this.isUntitled = false;
  }
  getText(range) {
    if (!range) return this._text;
    return this._text.slice(this._offsetAt(range.start), this._offsetAt(range.end));
  }
  _offsetAt(pos) {
    const lines = this._text.split('\n');
    let offset = 0;
    for (let i = 0; i < pos.line; i++) offset += lines[i].length + 1;
    return offset + pos.character;
  }
  positionAt(offset) {
    const before = this._text.slice(0, offset);
    const lines = before.split('\n');
    return new Position(lines.length - 1, lines[lines.length - 1].length);
  }
  lineAt(line) {
    return { text: this._text.split('\n')[line] ?? '' };
  }
  getWordRangeAtPosition(position, regex) {
    const line = this.lineAt(position.line).text;
    const flags = regex.flags.includes('g') ? regex.flags : regex.flags + 'g';
    const re = new RegExp(regex.source, flags);
    let m;
    while ((m = re.exec(line))) {
      if (position.character >= m.index && position.character <= m.index + m[0].length) {
        return new Range(position.line, m.index, position.line, m.index + m[0].length);
      }
      if (m[0].length === 0) re.lastIndex++;
    }
    return undefined;
  }
  async save() { fs.writeFileSync(this.uri.fsPath, this._text); return true; }
}

function waitFor(predicate, label, timeoutMs = 15000) {
  return new Promise((resolve, reject) => {
    const start = Date.now();
    const tick = () => {
      if (predicate()) return resolve();
      if (Date.now() - start > timeoutMs) return reject(new Error('timed out waiting for ' + label));
      setTimeout(tick, 25);
    };
    tick();
  });
}

// ---------------------------------------------------------------------------
// Run checks
// ---------------------------------------------------------------------------
async function main() {
  process.env.NYXO_CLI = nyxoExe;
  const extension = require('../out/extension.js');
  const context = { subscriptions: [] };
  extension.activate(context);

  // 1. Command registration and providers.
  for (const name of [
    'nyxo.runFile', 'nyxo.stopExecution', 'nyxo.selectRuntime', 'nyxo.buildCli',
    'nyxo.openTerminal', 'nyxo.checkFile', 'nyxo.formatDocument', 'nyxo.profileFile',
    'nyxo.runTests', 'nyxo.deployBundle', 'nyxo.runDoctor',
    'nyxo.aiInit', 'nyxo.aiCheck', 'nyxo.aiDoctor', 'nyxo.aiDevices', 'nyxo.aiBenchmark',
  ]) {
    assert.ok(commands.has(name), 'missing command ' + name);
  }
  assert.strictEqual(completionProviders.length, 1);
  assert.strictEqual(hoverProviders.length, 1);
  assert.strictEqual(formattingProviders.length, 1);
  assert.ok(statusItem.text.includes('nyxo.exe') || statusItem.text.includes('NYXO:'), 'status: ' + statusItem.text);

  const pkg = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'package.json'), 'utf8'));
  const contributed = pkg.contributes.commands.map(c => c.command);
  for (const name of ['nyxo.formatDocument', 'nyxo.profileFile', 'nyxo.runTests', 'nyxo.deployBundle', 'nyxo.runDoctor',
    'nyxo.aiInit', 'nyxo.aiCheck', 'nyxo.aiDoctor', 'nyxo.aiDevices', 'nyxo.aiBenchmark']) {
    assert.ok(contributed.includes(name), 'package.json does not contribute ' + name);
  }
  const snippets = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'snippets', 'nyxo.json'), 'utf8'));
  for (const prefix of ['importai', 'nyxoai4', 'nyxoaitransformer', 'nyxoaitext', 'nyxoaiimages', 'nyxoailora', 'nyxoaiinfer', 'nyxoaicustom', 'nyxoaimedia', 'nyxoaisave']) {
    assert.ok(Object.values(snippets).some(s => s.prefix === prefix), 'missing snippet ' + prefix);
  }

  // 2. Completions and GPU graph hover.
  const importDoc = new FakeDocument('C:\\tmp\\a.nyx', 'from nyx_ai import \n');
  const importItems = completionProviders[0].provideCompletionItems(importDoc, new Position(0, 19));
  assert.ok(importItems.some(i => i.label === 'graph'));
  const hoverDoc = new FakeDocument('C:\\tmp\\b.nyx', 'g = graph.GpuCompiledGraph\ny = nyx_ai.graph.check_gpu_supported(g)\nz = run_graph_gpu(g, xs)\n');
  const h1 = hoverProviders[0].provideHover(hoverDoc, new Position(0, 12));
  assert.ok(h1 && h1.contents.value.includes('GpuCompiledGraph'));
  assert.ok(h1.contents.value.includes('NotImplementedError'));
  const h2 = hoverProviders[0].provideHover(hoverDoc, new Position(1, 24));
  assert.ok(h2 && h2.contents.value.includes('check_gpu_supported'), JSON.stringify(h2));
  const h3 = hoverProviders[0].provideHover(hoverDoc, new Position(2, 6));
  assert.ok(h3 && h3.contents.value.includes('run_graph_gpu'));

  // 2b. Mission 4 nyxo.ai completions and hovers.
  const aiImportDoc = new FakeDocument('C:\\tmp\\ai_a.nyx', 'from nyxo.ai import \n');
  const aiImportItems = completionProviders[0].provideCompletionItems(aiImportDoc, new Position(0, 20));
  for (const name of ['Sequential', 'Dense', 'TransformerBlock', 'BatchNorm1d', 'Dataset', 'AdamW', 'CrossEntropy', 'load_model', 'device', 'vision', 'audio', 'video']) {
    assert.ok(aiImportItems.some(i => i.label === name), 'nyxo.ai import completion missing ' + name);
  }
  const aiAttrDoc = new FakeDocument('C:\\tmp\\ai_b.nyx', 'import nyxo.ai as ai\nmodel = ai.Seq\n');
  const aiAttrItems = completionProviders[0].provideCompletionItems(aiAttrDoc, new Position(1, 15));
  assert.ok(aiAttrItems.some(i => i.label === 'Sequential'));
  const visionImportDoc = new FakeDocument('C:\\tmp\\ai_c.nyx', 'from nyxo.ai.vision import \n');
  const visionItems = completionProviders[0].provideCompletionItems(visionImportDoc, new Position(0, 27));
  assert.ok(visionItems.some(i => i.label === 'Image'));
  const visionAttrDoc = new FakeDocument('C:\\tmp\\ai_d.nyx', 'import nyxo.ai as ai\nim = ai.vision.Im\n');
  const visionAttrItems = completionProviders[0].provideCompletionItems(visionAttrDoc, new Position(1, 18));
  assert.ok(visionAttrItems.some(i => i.label === 'Image'));
  const aiHoverDoc = new FakeDocument('C:\\tmp\\ai_e.nyx',
    'import nyxo.ai as ai\nm = ai.Sequential([ai.Dense(2, 2), ai.GELU()])\nloss = ai.CrossEntropy(label_smoothing=0.1)\nd = ai.Dataset.from_text("x.txt", seq_len=8)\nd2 = ai.Dataset.from_arrays([], [])\nft.layers[2].attach_lora(4)\nbr = ai.MultiHeadAttention(16, 2, n_kv_heads=1)\nblock = ai.TransformerBlock(16, 2)\ncn = ai.BatchNorm1d(4)\n');
  assert.ok(hoverProviders[0].provideHover(aiHoverDoc, new Position(1, 6)).contents.value.includes('Sequential'));
  assert.ok(hoverProviders[0].provideHover(aiHoverDoc, new Position(2, 21)).contents.value.includes('label_smoothing'));
  assert.ok(hoverProviders[0].provideHover(aiHoverDoc, new Position(3, 18)).contents.value.includes('from_text'));
  assert.ok(hoverProviders[0].provideHover(aiHoverDoc, new Position(4, 8)).contents.value.includes('Dataset'));
  assert.ok(hoverProviders[0].provideHover(aiHoverDoc, new Position(5, 20)).contents.value.includes('attach_lora'));
  assert.ok(hoverProviders[0].provideHover(aiHoverDoc, new Position(6, 6)).contents.value.includes('MultiHeadAttention'));
  assert.ok(hoverProviders[0].provideHover(aiHoverDoc, new Position(7, 9)).contents.value.includes('TransformerBlock'));
  assert.ok(hoverProviders[0].provideHover(aiHoverDoc, new Position(8, 8)).contents.value.includes('BatchNorm1d'));

  // 3. Format diagnostics on an invalid file (valid files are checked for syntax only).
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'nyxo_vscode_smoke_'));
  const proj = path.join(tmp, 'demo');
  execFileSync(nyxoExe, ['new', proj], { cwd: tmp, stdio: 'pipe' });
  const badFile = path.join(tmp, 'bad.nyx');
  fs.writeFileSync(badFile, 'def f(:\n');
  activeEditor = { document: new FakeDocument(badFile, 'def f(:\n') };
  messages.error.length = 0;
  await commands.get('nyxo.formatDocument')();
  assert.ok(messages.error.some(m => m.includes('nyxo fmt failed')), JSON.stringify(messages.error));
  const badDiags = diagnosticsMap.get(badFile) || [];
  assert.ok(badDiags.length > 0, 'expected parse diagnostics for bad.nyx');

  // Formatting provider on a valid file returns no edits (source preserved) without throwing.
  const mainFile = path.join(proj, 'main.nyx');
  const mainText = fs.readFileSync(mainFile, 'utf8');
  const goodDoc = new FakeDocument(mainFile, mainText);
  const edits = await formattingProviders[0].provideDocumentFormattingEdits(goodDoc);
  assert.ok(Array.isArray(edits));
  activeEditor = { document: goodDoc };
  messages.error.length = 0;
  await commands.get('nyxo.formatDocument')();
  assert.strictEqual(messages.error.length, 0, 'unexpected format error: ' + JSON.stringify(messages.error));
  assert.strictEqual(fs.readFileSync(mainFile, 'utf8'), mainText);

  // 4. CLI-backed commands inside the scaffolded project workspace.
  workspaceFolders = [{ uri: { fsPath: proj } }];
  activeEditor = undefined;

  messages.info.length = 0;
  await commands.get('nyxo.runTests')();
  await waitFor(() => messages.info.some(m => m.includes('NYXO tests passed')), 'runTests completion');
  assert.ok(outputText.includes('test: 1 cases, 0 failures'), outputText);

  quickPickChoice = { label: 'Source bundle' };
  messages.info.length = 0;
  await commands.get('nyxo.deployBundle')();
  await waitFor(() => messages.info.some(m => m.includes('deployment bundle created')), 'deployBundle completion');
  const bundle = path.join(proj, 'dist', 'demo');
  assert.ok(fs.existsSync(path.join(bundle, 'nyxo-deploy.json')));
  const verifyOut = execFileSync(nyxoExe, ['verify', bundle], { encoding: 'utf8' });
  assert.ok(verifyOut.includes('verify: ok `demo`'), verifyOut);

  messages.info.length = 0;
  await commands.get('nyxo.runDoctor')();
  await waitFor(() => messages.info.some(m => m.includes('NYXO doctor report complete')), 'runDoctor completion');
  assert.ok(outputText.includes('opencl_gpu: available='), outputText);
  assert.ok(outputText.includes('project: kind=project'), outputText);
  assert.ok(outputText.includes('status: ok'), outputText);

  activeEditor = { document: goodDoc };
  messages.info.length = 0;
  await commands.get('nyxo.profileFile')();
  await waitFor(() => outputText.includes('[process exited with code 0]') && outputText.includes('profile: tier=3'), 'profileFile completion');
  assert.ok(outputText.includes('Hello, world!'), outputText);

  // 5. Mission 4: `nyxo ai ...` commands, AI-aware diagnostics, profiling
  // stays available for examples/ai/mission4 scripts.
  const aiOkFile = path.join(proj, 'ai_ok.nyx');
  const aiOkText = 'import nyxo.ai as ai\nm = ai.Sequential([ai.Dense(2, 2, seed=1)])\nprint(m.kind)\n';
  fs.writeFileSync(aiOkFile, aiOkText);
  const aiOkDoc = new FakeDocument(aiOkFile, aiOkText);
  activeEditor = { document: aiOkDoc };
  messages.info.length = 0;
  messages.error.length = 0;
  await commands.get('nyxo.aiCheck')();
  await waitFor(() => messages.info.some(m => m.includes('NYXO AI check passed')), 'aiCheck completion');
  assert.ok(messages.info.some(m => m.includes('uses nyxo.ai')), JSON.stringify(messages.info));
  await commands.get('nyxo.checkFile')();
  assert.deepStrictEqual(diagnosticsMap.get(aiOkFile) || [], [], 'valid AI file should have no diagnostics');

  const aiBadFile = path.join(proj, 'ai_bad.nyx');
  const aiBadText = 'import nyxo.ai as ai\ndef broken(:\n';
  fs.writeFileSync(aiBadFile, aiBadText);
  activeEditor = { document: new FakeDocument(aiBadFile, aiBadText) };
  messages.error.length = 0;
  await commands.get('nyxo.aiCheck')();
  await waitFor(() => messages.error.some(m => m.includes('NYXO AI check failed')), 'aiCheck failure');
  await commands.get('nyxo.checkFile')();
  assert.ok((diagnosticsMap.get(aiBadFile) || []).length > 0, 'expected diagnostics for invalid AI file');

  activeEditor = { document: aiOkDoc };
  messages.error.length = 0;
  await commands.get('nyxo.profileFile')();
  await waitFor(() => outputText.includes('profile: tier=3'), 'profileFile on AI example');

  workspaceFolders = [{ uri: { fsPath: tmp } }];
  inputBoxValue = 'nyxo-ai-app';
  messages.info.length = 0;
  await commands.get('nyxo.aiInit')();
  await waitFor(() => messages.info.some(m => m.includes('NYXO AI project created')), 'aiInit completion');
  assert.ok(fs.existsSync(path.join(tmp, 'nyxo-ai-app', 'main.nyx')) || fs.existsSync(path.join(tmp, 'nyxo-ai-app', 'nyxo.json')) ||
    fs.readdirSync(path.join(tmp, 'nyxo-ai-app')).length > 0, 'nyxo ai init did not create project files');

  messages.info.length = 0;
  await commands.get('nyxo.aiDevices')();
  await waitFor(() => messages.info.some(m => m.includes('NYXO AI device report complete')), 'aiDevices completion');
  assert.ok(outputText.includes('cpu'), outputText);

  messages.info.length = 0;
  await commands.get('nyxo.aiBenchmark')();
  await waitFor(() => messages.info.some(m => m.includes('NYXO AI quick benchmark complete')), 'aiBenchmark completion');
  assert.ok(outputText.includes('matmul.f32'), outputText);

  workspaceFolders = [{ uri: { fsPath: proj } }];
  messages.info.length = 0;
  await commands.get('nyxo.aiDoctor')();
  await waitFor(() => messages.info.some(m => m.includes('NYXO AI doctor report complete')), 'aiDoctor completion');
  assert.ok(outputText.includes('runtime') || outputText.includes('nyxo.ai'), outputText);

  fs.rmSync(tmp, { recursive: true, force: true });
  console.log('extension smoke: OK (commands=16, CLI=' + nyxoExe + ')');
}

main().catch(error => {
  console.error('extension smoke FAILED:', error && error.stack ? error.stack : error);
  process.exit(1);
});
