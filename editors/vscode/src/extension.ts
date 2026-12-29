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
  'sys', 'tempfile', 'time', 'types', 'nyx_ai',
  'nyxo', 'nyxo.ai', 'nyxo.ai.tensor', 'nyxo.ai.autograd', 'nyxo.ai.nn', 'nyxo.ai.optim',
  'nyxo.ai.losses', 'nyxo.ai.data', 'nyxo.ai.models', 'nyxo.ai.inference', 'nyxo.ai.agents',
  'nyxo.ai.vector', 'nyxo.ai.train', 'nyxo.ai.device', 'nyxo.ai.graph', 'nyxo.ai.formats',
  'nyxo.ai.vision', 'nyxo.ai.audio', 'nyxo.ai.video'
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
  graph: 'nyx_ai graph optimizer: Graph, CompiledGraph, run_graph (CPU kernels). Explicit OpenCL subset: GpuCompiledGraph, compile_gpu(), run_gpu(), run_graph_gpu(), check_gpu_supported() (float32 only; unsupported ops raise NotImplementedError; CUDA is unavailable in this build).',
  'graph.Graph': 'nyx_ai.graph.Graph: build an explicit computation graph (input, constant, ops, set_outputs); compile()/run_graph() for CPU, compile_gpu()/run_gpu() for the explicit OpenCL subset. set_device("cuda") fails explicitly in this build.',
  'graph.GpuCompiledGraph': 'nyx_ai.graph.GpuCompiledGraph: compiled float32 graph for the OpenCL subset. Construct with compile_gpu() or GpuCompiledGraph(graph); open()/is_open(), run(inputs), last_stats(), inputs(), report(), stats(), graph(). Unsupported ops fail at compile time with NotImplementedError (no silent CPU fallback).',
  compile_gpu: 'Graph.compile_gpu(): validate and compile a float32 graph for the explicit OpenCL subset without opening a GPU device.',
  run_gpu: 'Graph.run_gpu(inputs): compile for the explicit OpenCL subset and run on the default OpenCL context, returning CPU tensors.',
  run_graph_gpu: 'nyx_ai.graph.run_graph_gpu(graph, inputs): compile and run a graph on the default OpenCL context in one call.',
  check_gpu_supported: 'nyx_ai.graph.check_gpu_supported(graph): raise NotImplementedError naming the first node outside the f32 OpenCL subset, otherwise return True.',
  generate: 'nyx_ai sampling helper for CausalLM (temperature, top-k, top-p, repetition penalty, stop sequences).',
  generate_greedy: 'nyx_ai greedy generation helper for CausalLM.',
  train_bpe: 'nyx_ai BPE tokenizer trainer.',
  split_tokens: 'nyx_ai dataset split helper returning train/validation CausalLmDatasets.'
};

// Mission 4 high-level `nyxo.ai` surface.  Keys are looked up after stripping
// `nyxo.ai.`, `nyxo.`, `ai.` and `nyx_ai.` prefixes.
const nyxoAiModuleSymbols: Record<string, string> = {
  Sequential: 'nyxo.ai.Sequential(layers=[...]): high-level model container. Call `compile(...)`, then `fit(...)`, `evaluate(...)`, `predict*`, `summary()`, `save(path)`. Also exposes `.layers`, `.compiled`, `.device`, `.kind`.',
  Dense: 'nyxo.ai.Dense(in_features, out_features, bias=True, seed=...): alias for `nyxo.ai.Linear`.',
  Linear: 'nyxo.ai.Linear(in_features, out_features, bias=True, seed=...): fully connected layer. Supports `attach_lora(rank, alpha=..., seed=...)` and `merge_lora()` for adapter fine-tuning.',
  Embedding: 'nyxo.ai.Embedding(vocab_size, dim, padding_idx=None, seed=...): integer token-id embedding for `[B, T]` inputs.',
  LayerNorm: 'nyxo.ai.LayerNorm(normalized_shape, eps=1e-5).',
  RmsNorm: 'nyxo.ai.RmsNorm(normalized_shape, eps=1e-5).',
  BatchNorm1d: 'nyxo.ai.BatchNorm1d(num_features, eps=1e-5, momentum=0.1, affine=True): running mean/var buffers persist in checkpoints; `model.eval()` switches to inference statistics.',
  Dropout: 'nyxo.ai.Dropout(p): active in training mode, disabled after `model.eval()`.',
  Flatten: 'nyxo.ai.Flatten(): flatten all dimensions after the batch dimension.',
  Conv2D: 'nyxo.ai.Conv2D(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True, seed=...): 2D convolution for `[B, C, H, W]` inputs.',
  MaxPool2D: 'nyxo.ai.MaxPool2D(kernel_size, stride=None, padding=0).',
  AvgPool2D: 'nyxo.ai.AvgPool2D(kernel_size, stride=None, padding=0).',
  ReLU: 'nyxo.ai.ReLU(): elementwise rectified linear unit.',
  GELU: 'nyxo.ai.GELU(): Gaussian error linear unit.',
  SiLU: 'nyxo.ai.SiLU(): sigmoid linear unit (Swish).',
  Tanh: 'nyxo.ai.Tanh(): hyperbolic tangent activation.',
  Sigmoid: 'nyxo.ai.Sigmoid(): elementwise logistic sigmoid.',
  Softmax: 'nyxo.ai.Softmax(dim=-1).',
  MultiHeadAttention: 'nyxo.ai.MultiHeadAttention(hidden_size, n_heads, n_kv_heads=None, causal=True, bias=True, dropout=0.0, seed=...): multi-head / grouped-query self-attention (`n_kv_heads < n_heads` is GQA).',
  MHA: 'nyxo.ai.MHA(...): alias for `ai.MultiHeadAttention`.',
  GQA: 'nyxo.ai.GQA(hidden_size, n_heads, n_kv_heads=None, causal=True, seed=...): grouped-query attention; `n_kv_heads` defaults to `n_heads / 2`.',
  TransformerBlock: 'nyxo.ai.TransformerBlock(hidden_size, n_heads, n_kv_heads=None, intermediate_size=None, activation="gelu", rms_norm=False, dropout=0.0, seed=...): pre/post-norm attention + MLP block for `[B, T, hidden]` tensors. `activation="silu"` uses SwiGLU.',
  Model: 'nyxo.ai.Model(layers=[...], forward=fn, name=...): custom model whose NYXO `forward(x)` function must return a Tensor or Var. `model.kind` is a property; saving custom models raises NotImplementedError (use Sequential).',
  Dataset: 'nyxo.ai.Dataset: labeled data with `.x`, `.y`, `.task`, `.classes`/`.vocab`, `.x_shape`, `.y_shape`, `.n`. Loaders: from_csv, from_json, from_jsonl, from_text, from_images, from_arrays, from_tensor. Methods: split, shuffle, normalize, take, head, tail, batch/batches, to_dict.',
  CrossEntropy: 'nyxo.ai.CrossEntropy(ignore_index=-100, label_smoothing=0.0): softmax cross-entropy over logits `[N, C]` or token logits `[B, T, C]` with integer targets. `label_smoothing` must be in [0, 1].',
  SoftmaxCrossEntropy: 'nyxo.ai.SoftmaxCrossEntropy(ignore_index=-100, label_smoothing=0.0): alias semantics of CrossEntropy for logits.',
  NLL: 'nyxo.ai.NLL(ignore_index=-100): negative log-likelihood over log-probabilities [N, C] or [B, T, C].',
  MSE: 'nyxo.ai.MSE(reduction="mean"): mean squared error for regression.',
  MAE: 'nyxo.ai.MAE(reduction="mean"): L1 / absolute error loss.',
  Huber: 'nyxo.ai.Huber(delta=1.0, reduction="mean"): smooth L1 loss.',
  BCEWithLogits: 'nyxo.ai.BCEWithLogits(reduction="mean"): binary cross-entropy on logits with float {0,1} targets.',
  SGD: 'nyxo.ai.SGD(lr, momentum=0.0, weight_decay=0.0): optimizer spec passed to `model.compile(optimizer=...)`.',
  Adam: 'nyxo.ai.Adam(lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0): optimizer spec.',
  AdamW: 'nyxo.ai.AdamW(lr=0.001, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8): decoupled weight-decay optimizer spec.',
  load_model: 'nyxo.ai.load_model(path): load a saved Sequential checkpoint (weights + architecture + compile config) and return a ready model. Missing/corrupt files raise OSError/ValueError; custom ai.Model checkpoints are rejected.',
  save_model: 'nyxo.ai.save_model(model, path): save a compiled Sequential to a .nyxk checkpoint; also available as `model.save(path)`.',
  ModelConfig: 'nyxo.ai.ModelConfig(vocab_size, hidden_size, intermediate_size, num_layers, num_heads, ...): low-level CausalLM configuration.',
  CausalLM: 'nyxo.ai.CausalLM(cfg, seed=...): low-level causal transformer language model.',
  Tokenizer: 'nyxo.ai.Tokenizer: byte-level/BPE tokenizers.',
  GenerationConfig: 'nyxo.ai.GenerationConfig: sampling settings for generation.',
  TrainConfig: 'nyxo.ai.TrainConfig: low-level training configuration.',
  Trainer: 'nyxo.ai.Trainer: low-level training loop with DataLoader/schedules/checkpoints.'
};
const nyxoAiNamespaceDescriptions: Record<string, string> = {
  'nyxo.ai': 'High-level AI API: `import nyxo.ai as ai` gives layers, optimizer/loss specs, Dataset, checkpoint I/O and the submodules tensor, autograd, nn, optim, losses, data, models, inference, agents, vector, train, device, graph, formats, vision, audio, video.',
  tensor: 'nyxo.ai.tensor: Tensor constructors and ops (`Tensor`, `zeros`, `ones`, `randn`, `rand`, `arange`, `matmul`, `softmax`, `argmax`, `reshape`, ...).',
  autograd: 'nyxo.ai.autograd: Var, `grad`, `no_grad`, `backward`, gradient checking.',
  nn: 'nyxo.ai.nn: native layers and model building blocks.',
  optim: 'nyxo.ai.optim: optimizer classes (`SGD`, `Adam`, `AdamW`).',
  losses: 'nyxo.ai.losses: functional losses and metrics.',
  data: 'nyxo.ai.data: Dataset and data loading utilities.',
  models: 'nyxo.ai.models: Sequential, Dense/Linear, MultiHeadAttention, MHA, GQA, TransformerBlock, Model, CausalLM, load_model, save_model.',
  inference: 'nyxo.ai.inference: generation helpers (`generate`, `generate_greedy`), CausalLM inference engine and quantization configs.',
  train: 'nyxo.ai.train: gradient clipping, Trainer, TrainConfig, DataLoader.',
  device: 'nyxo.ai.device: device discovery and reporting (`devices()`, `best()`, `cpu_info()`, `cuda_available()`, `gpu_available()`, `gpu_self_test()`). This host reports CPU as the only usable training device; CUDA is unavailable.',
  graph: 'nyxo.ai.graph: native graph optimizer and CPU/OpenCL static-shape execution.',
  formats: 'nyxo.ai.formats: Safetensors, GGUF subset, ONNX subset, tokenizer JSON interop.',
  agents: 'nyxo.ai.agents: tools, providers, Agent, workflows and memory.',
  vector: 'nyxo.ai.vector: HashingEmbedder, VectorIndex, Retriever, MemoryStore, document chunking/loading.',
  vision: 'nyxo.ai.vision: `Image`, `load_image`, `save_image`, `resize`, `grayscale`, `center_crop`, `to_tensor`, `patchify`, `patchify_tensor`, `images_to_tensor`, `images_from_tensor` (PNG/BMP/PPM).',
  audio: 'nyxo.ai.audio: `Wav`, `load_wav`, `save_wav`, `from_samples`, `resample`, `to_mono`, `waveform`, `log_mel`, `mel_spectrogram`, `mfcc`, `summary_embedding`. `transcribe` and `speak` raise NotImplementedError (no pretrained ASR/TTS models).',
  video: 'nyxo.ai.video: `Video`, `load_avi`, `save_avi`, `from_tensor`, `sample_temporal`, `to_tensor`, `patch_embedding`, `embed`, `av_delta` (uncompressed AVI only).'
};
const nyxoAiSubmoduleItems: Record<string, string[]> = {
  vision: ['Image', 'load_image', 'save_image', 'resize', 'grayscale', 'center_crop', 'to_tensor', 'patchify', 'patchify_tensor', 'images_to_tensor', 'images_from_tensor', 'vit_patch_embedding'],
  audio: ['Wav', 'load_wav', 'save_wav', 'from_samples', 'resample', 'to_mono', 'waveform', 'log_mel', 'mel_spectrogram', 'mfcc', 'summary_embedding', 'transcribe', 'speak'],
  video: ['Video', 'load_avi', 'save_avi', 'from_tensor', 'sample_temporal', 'to_tensor', 'patch_embedding', 'embed', 'av_delta'],
  device: ['best', 'best_device', 'list', 'devices', 'available', 'count', 'all', 'is_available', 'info', 'cpu_info', 'cuda_info', 'cuda_available', 'gpu_info', 'gpu_available', 'opencl_available', 'gpu_self_test', 'self_test'],
  tensor: ['Tensor', 'Var', 'zeros', 'ones', 'full', 'randn', 'rand', 'arange', 'eye', 'matmul', 'softmax', 'log_softmax', 'argmax', 'reshape', 'concat', 'stack', 'embedding'],
  models: ['Sequential', 'Dense', 'Linear', 'MultiHeadAttention', 'MHA', 'GQA', 'TransformerBlock', 'Model', 'CausalLM', 'ModelConfig', 'load_model', 'save_model'],
  inference: ['generate', 'generate_greedy', 'CausalLM', 'KvCache', 'InferKvCache', 'InferenceEngine', 'QuantConfig', 'QuantizedCausalLM'],
  train: ['clip_grad_norm', 'clip_grad_value', 'Trainer', 'TrainConfig', 'DataLoader']
};
const nyxoAiMethods: Record<string, string> = {
  'Sequential.compile': 'model.compile(optimizer=..., loss=..., metrics=[...], lr_schedule="constant"|"cosine"|"step"): configure the optimizer, loss spec and metrics. Must be called before fit/evaluate.',
  'Sequential.fit': 'model.fit(data, epochs=10, batch_size=32, validation_split=0.0, validation_data=None, shuffle=True, verbose=True, seed=None, checkpoint=None, resume=None, early_stopping=False, patience=..., lr_schedule=..., gradient_accumulation=1): train and return a history dict with loss/accuracy/val_* keys. Deterministic with seed.',
  'Sequential.evaluate': 'model.evaluate(data, batch_size=64): return {"loss": ..., metric...} on a labeled Dataset in eval mode.',
  'Sequential.predict': 'model.predict(data, batch_size=64): raw model outputs as a Tensor; accepts a Dataset or tensor/list input.',
  'Sequential.predict_proba': 'model.predict_proba(data): softmax class probabilities for classification models.',
  'Sequential.predict_classes': 'model.predict_classes(data): argmax class indices (for token models shape [B, T]).',
  'Sequential.save': 'model.save(path): write a .nyxk checkpoint (architecture + weights + compile config + optimizer state). Custom ai.Model and unmerged LoRA adapters raise NotImplementedError.',
  'Sequential.summary': 'model.summary(): print layer table and parameter counts.',
  'Dataset.from_csv': 'ai.Dataset.from_csv(path, target=..., features=None, task=None, normalize=False): load tabular CSV with a class-label or numeric target column.',
  'Dataset.from_json': 'ai.Dataset.from_json(path, target=..., features=None, task=None, normalize=False): load a JSON array of row objects.',
  'Dataset.from_jsonl': 'ai.Dataset.from_jsonl(path, target=..., features=None, task=None, normalize=False): load JSON Lines rows.',
  'Dataset.from_text': 'ai.Dataset.from_text(path, seq_len=32, stride=seq_len, lowercase=False, vocab=None): character-level next-token windows; x and y are int64 [n, seq_len] (y shifted by one) for Embedding + TransformerBlock + CrossEntropy training.',
  'Dataset.from_images': 'ai.Dataset.from_images(root, width=8, height=8, grayscale=True, normalize=False, max_per_class=None): folder-per-class PNG/BMP/PPM dataset; x is float32 [n, C, H, W], y class indices.',
  'Dataset.from_arrays': 'ai.Dataset.from_arrays(x, y=None, task=None, normalize=False): build from nested lists; int y is classification (1-D or sequence [B, T]), float y is regression.',
  'Dataset.from_tensor': 'ai.Dataset.from_tensor(x, y=None, task=None, normalize=False): build from Tensor inputs.',
  'Dataset.split': 'data.split(fraction, seed=None): stratified/random train/validation Dataset split.',
  'Dataset.normalize': 'data.normalize(): return a normalized copy of the features (records mean/std).',
  'attach_lora': 'layer.attach_lora(rank, alpha=1.0, seed=None): attach a LoRA adapter to a Linear/Dense layer (rank is positional). Recompile after attaching so the optimizer sees the adapter parameters; `save()` rejects unmerged adapters.',
  'merge_lora': 'layer.merge_lora(): fold the LoRA adapter into the base weight and remove the adapter parameters, so the model can be saved and reloaded.',
  'set_requires_grad': 'layer.set_requires_grad(flag): freeze (`False`) or unfreeze (`True`) a layer during fine-tuning. `layer.trainable` reports the flag.',
  'state_dict': 'layer.state_dict(): dictionary of parameter tensors (`weight`, `bias`, running buffers for BatchNorm1d).',
  'count_params': 'model.count_params(): total number of scalar parameters (includes trainable LoRA adapter parameters).',
  'eval': 'model.eval(): switch to inference mode (Dropout disabled, BatchNorm1d uses running statistics). `model.train()` restores training mode.',
  'train_mode': 'model.train(): switch back to training mode.',
  'fit': 'model.fit(data, epochs=10, batch_size=32, validation_split=0.0, validation_data=None, shuffle=True, verbose=True, seed=None, checkpoint=None, resume=None, early_stopping=False, patience=..., lr_schedule=..., gradient_accumulation=1): train and return a history dict. See also `Sequential.fit`.',
  'compile': 'model.compile(optimizer=..., loss=..., metrics=[...], lr_schedule="constant"|"cosine"|"step"): configure optimizer, loss and metrics before fit/evaluate.',
  'evaluate': 'model.evaluate(data, batch_size=64): return {"loss": ..., metric...} in eval mode.',
  'predict': 'model.predict(data, batch_size=64): raw model outputs as a Tensor.',
  'predict_proba': 'model.predict_proba(data): softmax class probabilities.',
  'predict_classes': 'model.predict_classes(data): argmax class indices.',
  'Image.open': 'ai.vision.Image.open(path): decode PNG/BMP/PPM image file.',
  'Image.save': 'img.save(path): encode the image as PNG.',
  'Image.to_tensor': 'img.to_tensor(): float32 [C, H, W] tensor in [0, 1]; `ai.vision.to_tensor(img, normalize=True)` additionally standardizes.',
  'Wav.from_samples': 'ai.audio.Wav.from_samples(samples, sample_rate=16000): build a mono WAV object from float samples.',
  'Wav.summary_embedding': 'wav.summary_embedding(n_mels=16, n_fft=256, hop=64): deterministic fixed-size audio feature tensor for four-line workflows.'
};
const nyxoAiAttributeHelp: Record<string, string> = {
  label_smoothing: 'Label smoothing for `ai.CrossEntropy` / `ai.SoftmaxCrossEntropy` (default 0.0, must be finite in [0, 1]); q = (1 - eps) * onehot + eps / C. Ignored rows stay masked. Unsupported for other losses.',
  n_kv_heads: 'Number of key/value heads for `ai.MultiHeadAttention`, `ai.GQA` and `ai.TransformerBlock`; when < `n_heads` uses grouped-query attention. GQA defaults to `n_heads / 2`.',
  n_heads: 'Number of attention query heads (alias `num_heads`).',
  hidden_size: 'Model/attention width (aliases `embed_dim`, `d_model`).',
  causal: 'Causal attention mask flag (default True for MHA/GQA/TransformerBlock).',
  epochs: 'Number of passes over the training Dataset for `model.fit(...)`.',
  batch_size: 'Mini-batch size for `fit`/`evaluate`/`predict`.'
};
const nyxoAiSymbols: Record<string, string> = {
  ...nyxoAiModuleSymbols,
  ...nyxoAiNamespaceDescriptions,
  ...nyxoAiMethods,
  ...nyxoAiAttributeHelp
};

function nyxoAiDocFor(word: string): string | undefined {
  const raw = word.replace(/^@/, '');
  if (nyxoAiSymbols[raw]) return nyxoAiSymbols[raw];
  const normalized = raw.replace(/^nyxo\.ai\./, '').replace(/^nyxo\./, '').replace(/^nyx_ai\./, '').replace(/^ai\./, '');
  if (nyxoAiSymbols[normalized]) return nyxoAiSymbols[normalized];
  const parts = normalized.split('.');
  if (parts.length >= 2) {
    const two = parts.slice(-2).join('.');
    if (nyxoAiSymbols[two]) return nyxoAiSymbols[two];
  }
  const last = parts[parts.length - 1];
  return nyxoAiSymbols[last];
}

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
  const cwd = workingDirectory(document.uri);
  const result = await collectProcess(executable, ['check', document.uri.fsPath], cwd);
  const items = diagnosticFromCliLine(result.stderr + result.stdout, document.uri.fsPath, vscode.DiagnosticSeverity.Error);
  // AI-aware diagnostics: for files that import nyxo.ai / nyxo, also run
  // `nyxo ai check --json`; if it reports a problem not already covered by the
  // syntax check, surface a diagnostic so the Problems panel stays accurate.
  const text = document.getText();
  if (/import\s+nyxo(?:\.ai)?\b|from\s+nyxo(?:\.ai)?\b/.test(text)) {
    const aiResult = await collectProcess(executable, ['ai', 'check', document.uri.fsPath, '--json'], cwd);
    const failed = aiResult.code !== 0 || /"ok"\s*:\s*false/.test(aiResult.stdout);
    if (failed && items.length === 0) {
      const item = new vscode.Diagnostic(
        new vscode.Range(0, 0, 0, 1),
        'nyxo ai check reported a problem for this AI file; run "NYXO AI: Check File with nyxo ai check" for details.',
        vscode.DiagnosticSeverity.Warning
      );
      item.source = 'NYXO AI';
      items.push(item);
    }
  }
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

function requireExecutable(): string | undefined {
  const executable = findExecutable();
  if (!executable) {
    updateStatus();
    void vscode.window.showErrorMessage('NYXO CLI was not found. Select a runtime or set nyxo.executablePath.');
  }
  return executable;
}

function busyWarning(): boolean {
  if (activeProcess) {
    void vscode.window.showWarningMessage('A NYXO process is already running. Stop it before starting another.');
    return true;
  }
  return false;
}

async function runFileWith(command: 'run' | 'profile'): Promise<void> {
  const editor = ensureNyxoEditor();
  if (!editor) return;
  if (!await editor.document.save()) return;
  const executable = requireExecutable();
  if (!executable) return;
  if (busyWarning()) return;
  diagnostics.delete(editor.document.uri);
  startOutputProcess(executable, [command, editor.document.uri.fsPath], workingDirectory(editor.document.uri), result => {
    const runtimeErrors = parseRuntimeError(result.stderr, editor.document.uri.fsPath);
    if (runtimeErrors.length) diagnostics.set(editor.document.uri, runtimeErrors);
  });
}

async function runFile(): Promise<void> {
  return runFileWith('run');
}

async function profileFile(): Promise<void> {
  return runFileWith('profile');
}

async function formatDocument(): Promise<boolean> {
  const editor = ensureNyxoEditor();
  if (!editor) return false;
  if (!await editor.document.save()) return false;
  const executable = requireExecutable();
  if (!executable) return false;
  const result = await collectProcess(executable, ['fmt', editor.document.uri.fsPath], workingDirectory(editor.document.uri));
  if (result.code !== 0) {
    const items = diagnosticFromCliLine(result.stderr + result.stdout, editor.document.uri.fsPath, vscode.DiagnosticSeverity.Error);
    diagnostics.set(editor.document.uri, items);
    output.show(true);
    output.appendLine('$ ' + executable + ' fmt ' + editor.document.uri.fsPath);
    if (result.stderr.trim()) output.appendLine('[stderr] ' + result.stderr.trimEnd());
    void vscode.window.showErrorMessage('nyxo fmt failed; see the Problems panel and the NYXO output.');
    return false;
  }
  diagnostics.delete(editor.document.uri);
  const formatted = result.stdout;
  if (formatted === editor.document.getText()) return true;
  const edit = new vscode.WorkspaceEdit();
  const fullRange = new vscode.Range(editor.document.positionAt(0), editor.document.positionAt(editor.document.getText().length));
  edit.replace(editor.document.uri, fullRange, formatted);
  return vscode.workspace.applyEdit(edit);
}

class NyxoFormattingProvider implements vscode.DocumentFormattingEditProvider {
  async provideDocumentFormattingEdits(document: vscode.TextDocument): Promise<vscode.TextEdit[]> {
    if (document.languageId !== 'nyxo' || document.isUntitled) return [];
    const executable = findExecutable();
    if (!executable) return [];
    const result = await collectProcess(executable, ['fmt', document.uri.fsPath], workingDirectory(document.uri));
    if (result.code !== 0) return [];
    if (result.stdout === document.getText()) return [];
    return [vscode.TextEdit.replace(new vscode.Range(document.positionAt(0), document.positionAt(document.getText().length)), result.stdout)];
  }
}

async function runTests(): Promise<void> {
  const executable = requireExecutable();
  if (!executable) return;
  if (busyWarning()) return;
  const active = vscode.window.activeTextEditor?.document;
  const editorDoc = active && active.languageId === 'nyxo' ? active : undefined;
  const folder = (editorDoc ? workspaceFor(editorDoc.uri) : undefined) ?? vscode.workspace.workspaceFolders?.[0];
  const configured = (config().get<string>('testDirectory', 'tests') || 'tests').trim() || 'tests';
  let cwd: string;
  if (folder) cwd = folder.uri.fsPath;
  else if (editorDoc) cwd = dirname(editorDoc.uri.fsPath);
  else {
    void vscode.window.showErrorMessage('Open a NYXO project folder or .nyx file before running tests.');
    return;
  }
  const target = resolve(cwd, configured);
  startOutputProcess(executable, ['test', target], cwd, result => {
    if (result.code === 0) void vscode.window.showInformationMessage('NYXO tests passed.');
    else void vscode.window.showErrorMessage(`NYXO tests failed with exit code ${result.code ?? 1}.`);
  });
}

async function deployBundle(): Promise<void> {
  const executable = requireExecutable();
  if (!executable) return;
  if (busyWarning()) return;
  const folder = vscode.workspace.workspaceFolders?.[0];
  const editor = vscode.window.activeTextEditor;
  let source: string | undefined;
  let cwd: string;
  if (folder && existsSync(join(folder.uri.fsPath, 'nyxo.json'))) {
    source = folder.uri.fsPath;
    cwd = folder.uri.fsPath;
  } else if (editor && editor.document.languageId === 'nyxo' && !editor.document.isUntitled) {
    if (!await editor.document.save()) return;
    source = editor.document.uri.fsPath;
    cwd = workspaceFor(editor.document.uri)?.uri.fsPath ?? dirname(source);
  } else if (folder) {
    source = folder.uri.fsPath;
    cwd = folder.uri.fsPath;
  } else {
    void vscode.window.showErrorMessage('Open a NYXO project folder (with nyxo.json) or a .nyx file before deploying.');
    return;
  }
  const choice = await vscode.window.showQuickPick([
    { label: 'Source bundle', description: 'app/ payload, run.cmd/run.sh launchers, SHA-256 manifest (needs nyxo on PATH)' },
    { label: 'Native AOT bundle', description: 'also compiles the entry with the native backend (needs a C compiler)' }
  ], { placeHolder: 'NYXO deploy: choose bundle type' });
  if (!choice) return;
  const args = ['deploy', source];
  if (choice.label === 'Native AOT bundle') args.push('--aot');
  startOutputProcess(executable, args, cwd, result => {
    if (result.code === 0) void vscode.window.showInformationMessage('NYXO deployment bundle created; see the NYXO output for the output directory.');
    else void vscode.window.showErrorMessage(`NYXO deploy failed with exit code ${result.code ?? 1}.`);
  });
}

async function runDoctor(): Promise<void> {
  const executable = requireExecutable();
  if (!executable) return;
  if (busyWarning()) return;
  const folder = vscode.workspace.workspaceFolders?.[0];
  const cwd = folder?.uri.fsPath ?? workingDirectory();
  const args = ['doctor'];
  if (folder && (existsSync(join(folder.uri.fsPath, 'nyxo.json')) || existsSync(join(folder.uri.fsPath, 'nyxo-deploy.json')))) {
    args.push(folder.uri.fsPath);
  }
  startOutputProcess(executable, args, cwd, result => {
    if (result.code === 0) void vscode.window.showInformationMessage('NYXO doctor report complete.');
    else void vscode.window.showWarningMessage(`NYXO doctor reported a problem (exit code ${result.code ?? 1}); see the NYXO output.`);
  });
}

// --- Mission 4: `nyxo ai ...` commands -------------------------------------

async function aiCheckFile(): Promise<void> {
  const editor = ensureNyxoEditor();
  if (!editor) return;
  if (!await editor.document.save()) return;
  const executable = requireExecutable();
  if (!executable) return;
  if (busyWarning()) return;
  startOutputProcess(executable, ['ai', 'check', editor.document.uri.fsPath, '--json'], workingDirectory(editor.document.uri), result => {
    if (result.code === 0) {
      const usesAi = /"nyxo_ai":\s*true/.test(result.stdout);
      void vscode.window.showInformationMessage(usesAi ? 'NYXO AI check passed: file uses nyxo.ai.' : 'NYXO AI check passed (no nyxo.ai usage detected).');
    } else {
      void vscode.window.showErrorMessage(`NYXO AI check failed with exit code ${result.code ?? 1}.`);
    }
  });
}

async function aiDoctor(): Promise<void> {
  const executable = requireExecutable();
  if (!executable) return;
  if (busyWarning()) return;
  const folder = vscode.workspace.workspaceFolders?.[0];
  const cwd = folder?.uri.fsPath ?? workingDirectory();
  const args = ['ai', 'doctor'];
  if (folder) args.push(folder.uri.fsPath);
  startOutputProcess(executable, args, cwd, result => {
    if (result.code === 0) void vscode.window.showInformationMessage('NYXO AI doctor report complete.');
    else void vscode.window.showWarningMessage(`NYXO AI doctor reported a problem (exit code ${result.code ?? 1}); see the NYXO output.`);
  });
}

async function aiDevices(): Promise<void> {
  const executable = requireExecutable();
  if (!executable) return;
  if (busyWarning()) return;
  startOutputProcess(executable, ['ai', 'devices'], workingDirectory(), result => {
    if (result.code === 0) void vscode.window.showInformationMessage('NYXO AI device report complete.');
    else void vscode.window.showErrorMessage(`NYXO AI devices failed with exit code ${result.code ?? 1}.`);
  });
}

async function aiBenchmark(): Promise<void> {
  const executable = requireExecutable();
  if (!executable) return;
  if (busyWarning()) return;
  const folder = vscode.workspace.workspaceFolders?.[0];
  startOutputProcess(executable, ['ai', 'benchmark', '--quick'], folder?.uri.fsPath ?? workingDirectory(), result => {
    if (result.code === 0) void vscode.window.showInformationMessage('NYXO AI quick benchmark complete.');
    else void vscode.window.showErrorMessage(`NYXO AI benchmark failed with exit code ${result.code ?? 1}.`);
  });
}

async function aiInitProject(): Promise<void> {
  const executable = requireExecutable();
  if (!executable) return;
  if (busyWarning()) return;
  const folder = vscode.workspace.workspaceFolders?.[0];
  const cwd = folder?.uri.fsPath ?? workingDirectory();
  const name = await vscode.window.showInputBox({
    prompt: 'New NYXO AI project directory (created with `nyxo ai init`)',
    value: 'nyxo-ai-app',
    validateInput: value => /^[A-Za-z0-9._-]+$/.test(value) && value !== '.' && value !== '..'
      ? undefined : 'Use letters, digits, dot, dash or underscore (not . or ..)'
  });
  if (!name) return;
  if (!/^[A-Za-z0-9._-]+$/.test(name) || name === '.' || name === '..') {
    void vscode.window.showErrorMessage('Invalid NYXO AI project name.');
    return;
  }
  startOutputProcess(executable, ['ai', 'init', name], cwd, result => {
    if (result.code === 0) void vscode.window.showInformationMessage(`NYXO AI project created: ${name}`);
    else void vscode.window.showErrorMessage(`NYXO AI init failed with exit code ${result.code ?? 1}.`);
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
    // Mission 4 `nyxo.ai` completions: `from nyxo.ai import ...`, submodule
    // imports, `ai.<symbol>` and `ai.<submodule>.<item>` attribute access.
    if (/^\s*from\s+nyxo\.ai\s+import\s+[\w,\s]*$/.test(linePrefix)) {
      for (const [name, description] of Object.entries(nyxoAiModuleSymbols)) {
        const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Module);
        item.detail = 'nyxo.ai export';
        item.documentation = new vscode.MarkdownString(description);
        items.push(item);
      }
      for (const [name, description] of Object.entries(nyxoAiNamespaceDescriptions)) {
        if (name === 'nyxo.ai') continue;
        const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Module);
        item.detail = 'nyxo.ai submodule';
        item.documentation = new vscode.MarkdownString(description);
        items.push(item);
      }
      return items;
    }
    const subImport = linePrefix.match(/^\s*from\s+nyxo(?:\.ai)?\.(\w+)\s+import\s+[\w,\s]*$/);
    if (subImport && nyxoAiSubmoduleItems[subImport[1]]) {
      for (const name of nyxoAiSubmoduleItems[subImport[1]]) {
        const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Module);
        item.detail = `nyxo.ai.${subImport[1]} export`;
        const doc = nyxoAiDocFor(`${subImport[1]}.${name}`) || nyxoAiSymbols[name];
        if (doc) item.documentation = new vscode.MarkdownString(doc);
        items.push(item);
      }
      return items;
    }
    const subAccess = linePrefix.match(/(?:^|[^\w.])(?:nyxo\.ai|ai)\.(\w+)\.\w*$/);
    if (subAccess && nyxoAiSubmoduleItems[subAccess[1]]) {
      for (const name of nyxoAiSubmoduleItems[subAccess[1]]) {
        const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Module);
        item.detail = `nyxo.ai.${subAccess[1]}`;
        const doc = nyxoAiDocFor(`${subAccess[1]}.${name}`) || nyxoAiSymbols[name];
        if (doc) item.documentation = new vscode.MarkdownString(doc);
        items.push(item);
      }
      return items;
    }
    if (/(?:^|[^\w.])(?:nyxo\.ai|ai)\.\w*$/.test(linePrefix)) {
      for (const [name, description] of Object.entries(nyxoAiModuleSymbols)) {
        const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Module);
        item.detail = 'nyxo.ai';
        item.documentation = new vscode.MarkdownString(description);
        items.push(item);
      }
      for (const [name, description] of Object.entries(nyxoAiNamespaceDescriptions)) {
        if (name === 'nyxo.ai') continue;
        const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Module);
        item.detail = 'nyxo.ai submodule';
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
    if (/^(?:nyxo\.ai|ai)\./.test(word) || word === 'nyxo.ai') {
      const doc = nyxoAiDocFor(word);
      if (doc) return new vscode.Hover(new vscode.MarkdownString(doc), range);
    }
    const aiKey = word.startsWith('nyx_ai.') ? word.slice('nyx_ai.'.length) : word;
    let aiDescription = nyxAiSymbols[aiKey];
    if (!aiDescription && aiKey.includes('.')) {
      aiDescription = nyxAiSymbols[aiKey.slice(aiKey.lastIndexOf('.') + 1)];
    }
    if (aiDescription) return new vscode.Hover(new vscode.MarkdownString(aiDescription), range);
    const nyxoAiDescription = nyxoAiDocFor(word);
    if (nyxoAiDescription) return new vscode.Hover(new vscode.MarkdownString(nyxoAiDescription), range);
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
    vscode.commands.registerCommand('nyxo.formatDocument', async () => { await formatDocument(); }),
    vscode.commands.registerCommand('nyxo.profileFile', profileFile),
    vscode.commands.registerCommand('nyxo.runTests', runTests),
    vscode.commands.registerCommand('nyxo.deployBundle', deployBundle),
    vscode.commands.registerCommand('nyxo.runDoctor', runDoctor),
    vscode.commands.registerCommand('nyxo.aiInit', aiInitProject),
    vscode.commands.registerCommand('nyxo.aiCheck', aiCheckFile),
    vscode.commands.registerCommand('nyxo.aiDoctor', aiDoctor),
    vscode.commands.registerCommand('nyxo.aiDevices', aiDevices),
    vscode.commands.registerCommand('nyxo.aiBenchmark', aiBenchmark),
    vscode.languages.registerCompletionItemProvider({ language: 'nyxo' }, new NyxoCompletionProvider(), '.', '@'),
    vscode.languages.registerHoverProvider({ language: 'nyxo' }, new NyxoHoverProvider()),
    vscode.languages.registerDocumentFormattingEditProvider({ language: 'nyxo' }, new NyxoFormattingProvider()),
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
