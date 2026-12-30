//! Automatic execution-strategy selection with observable decisions.
//!
//! The strategy layer inspects the typed UIR module once, classifies each
//! function, and then routes execution through the shared engines:
//!
//! * scalar functions eligible for native code use `JitTiered` (interpreter
//!   profiling first, then native x86-64 JIT code with guards/deopt/fallback);
//! * tensor functions use `TensorInterpreter` because the interpreter executes
//!   every tensor op through `nyx_tensor` kernels (CPU);
//! * functions outside both subsets use the reference `Interpreter`;
//! * a standalone executable can be produced through the AOT backend when the
//!   module has a zero-argument scalar entry (`compile_aot`).
//!
//! Explicit overrides (`StrategyOverride`) are honoured when possible and
//! otherwise produce a visible fallback note — never a silent switch.  GPU
//! dispatch is deliberately not claimed here: UIR tensors are CPU-resident in
//! the interpreter, so even an explicit GPU request records a fallback reason
//! and executes correctly on CPU.  GPU graphs live in `nyx_aig`.

use std::path::Path;

use crate::asm_x64;
use crate::interp::Value;
use crate::ir::*;
use crate::jit::{jit_unsupported_reason, JitConfig, JitDecision, JitEngine};
use crate::{Result, UirError};

/// High-level strategy assigned to a function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrategyKind {
    /// Reference tree/SSA interpreter only.
    Interpreter,
    /// Profiling interpreter + hot native x86-64 JIT.
    JitTiered,
    /// Tensor operations executed as `nyx_tensor` kernels in the interpreter.
    TensorInterpreter,
    /// Function is the entry of a standalone AOT executable request.
    AotCompiled,
}

impl StrategyKind {
    pub fn name(self) -> &'static str {
        match self {
            StrategyKind::Interpreter => "interpreter",
            StrategyKind::JitTiered => "jit-tiered",
            StrategyKind::TensorInterpreter => "tensor-interpreter",
            StrategyKind::AotCompiled => "aot-compiled",
        }
    }
}

/// Explicit strategy override requested by a caller or CLI flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrategyOverride {
    Auto,
    Interpreter,
    Jit,
    Tensor,
    Gpu,
    Aot,
}

/// Strategy configuration.
#[derive(Clone, Debug)]
pub struct StrategyConfig {
    pub preferred: StrategyOverride,
    pub hot_threshold: u64,
    pub specialize_args: bool,
    pub max_cache_entries: usize,
    pub native_enabled: bool,
}

impl Default for StrategyConfig {
    fn default() -> Self {
        StrategyConfig {
            preferred: StrategyOverride::Auto,
            hot_threshold: 16,
            specialize_args: false,
            max_cache_entries: 16,
            native_enabled: true,
        }
    }
}

impl StrategyConfig {
    fn jit_config(&self) -> JitConfig {
        JitConfig {
            hot_threshold: self.hot_threshold,
            max_cache_entries: self.max_cache_entries,
            native_enabled: self.native_enabled,
            specialize_args: self.specialize_args,
            cache_dir: None,
        }
    }
}

/// Observable plan for one function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionPlan {
    pub function: String,
    pub kind: StrategyKind,
    pub tensor_ops: usize,
    pub scalar_ops: usize,
    pub control_ops: usize,
    pub side_effecting_ops: usize,
    pub has_fused_tensor_expr: bool,
    pub jit_eligible: bool,
    pub jit_reason: Option<String>,
    pub gpu_candidates: Vec<String>,
    pub notes: Vec<String>,
}

/// Observable module-wide execution plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPlan {
    pub module: String,
    pub requested: StrategyOverride,
    pub functions: Vec<FunctionPlan>,
    pub notes: Vec<String>,
}

impl ExecutionPlan {
    pub fn function(&self, name: &str) -> Option<&FunctionPlan> {
        self.functions.iter().find(|f| f.function == name)
    }
    pub fn explain(&self) -> String {
        let mut s = format!(
            "strategy plan for '{}' (requested={:?})\n",
            self.module, self.requested
        );
        for f in &self.functions {
            s.push_str(&format!(
                "  {}: {} [tensor={} scalar={} control={} side_effects={} fused={} jit_eligible={}]\n",
                f.function,
                f.kind.name(),
                f.tensor_ops,
                f.scalar_ops,
                f.control_ops,
                f.side_effecting_ops,
                f.has_fused_tensor_expr,
                f.jit_eligible
            ));
            if let Some(r) = &f.jit_reason {
                s.push_str(&format!("    jit: {}\n", r));
            }
            for n in &f.notes {
                s.push_str(&format!("    note: {}\n", n));
            }
        }
        for n in &self.notes {
            s.push_str(&format!("  note: {}\n", n));
        }
        s
    }
}

/// Result of a strategy-routed invocation.
#[derive(Clone, Debug)]
pub struct StrategyRun {
    pub value: Value,
    pub strategy: StrategyKind,
    pub decision: JitDecision,
    pub notes: Vec<String>,
    /// Captured `Print` output when the call ran in the interpreter.
    pub output: String,
    /// Interpreter steps when interpreted (0 for native execution).
    pub steps: u64,
}

/// Classify tensor/scalar/control operations in a function.
fn classify(f: &Function) -> (usize, usize, usize, usize, bool, Vec<String>) {
    let mut tensor = 0usize;
    let mut scalar = 0usize;
    let mut control = 0usize;
    let mut side = 0usize;
    let mut fused = false;
    let mut gpu_candidates = Vec::new();
    for v in &f.values {
        match &v.inst {
            Inst::TensorConst(_)
            | Inst::Splat { .. }
            | Inst::MakeTensor { .. }
            | Inst::TensorToScalar { .. }
            | Inst::TensorBin { .. }
            | Inst::TensorUnary { .. }
            | Inst::TensorScalar { .. }
            | Inst::Clamp { .. }
            | Inst::MatMul { .. }
            | Inst::MatMulBias { .. }
            | Inst::Reshape { .. }
            | Inst::Transpose { .. }
            | Inst::Permute { .. }
            | Inst::Flatten { .. }
            | Inst::Broadcast { .. }
            | Inst::Concat { .. }
            | Inst::Reduce { .. }
            | Inst::Softmax { .. }
            | Inst::LogSoftmax { .. }
            | Inst::LayerNorm { .. }
            | Inst::RmsNorm { .. }
            | Inst::Embedding { .. }
            | Inst::TensorCast { .. }
            | Inst::Quantize { .. }
            | Inst::Dequantize { .. }
            | Inst::DeviceTransfer { .. }
            | Inst::Free(_) => tensor += 1,
            Inst::FusedElementwise { .. } => {
                tensor += 1;
                fused = true;
            }
            Inst::Phi(_) | Inst::Call { .. } | Inst::CallValue { .. } => control += 1,
            Inst::Const(_)
            | Inst::Copy(_)
            | Inst::Cast { .. }
            | Inst::Bin { .. }
            | Inst::Un { .. }
            | Inst::Cmp { .. }
            | Inst::Param(_, _) => scalar += 1,
            Inst::Builtin { op, .. } => {
                if matches!(op, Builtin::Print | Builtin::Assert) {
                    side += 1;
                } else {
                    scalar += 1;
                }
            }
            _ => side += 1,
        }
        match &v.inst {
            Inst::MatMul { .. } => gpu_candidates.push("matmul".to_string()),
            Inst::MatMulBias { .. } => gpu_candidates.push("matmul_bias".to_string()),
            Inst::FusedElementwise { .. } => gpu_candidates.push("fused_elementwise".to_string()),
            Inst::Softmax { .. } | Inst::LogSoftmax { .. } => {
                gpu_candidates.push("softmax".to_string())
            }
            Inst::LayerNorm { .. } | Inst::RmsNorm { .. } => {
                gpu_candidates.push("norm".to_string())
            }
            Inst::Quantize { .. } | Inst::Dequantize { .. } => {
                gpu_candidates.push("quantized".to_string())
            }
            _ => {}
        }
    }
    (tensor, scalar, control, side, fused, gpu_candidates)
}

fn build_plan(module: &Module, config: &StrategyConfig) -> ExecutionPlan {
    let mut notes = Vec::new();
    let mut functions = Vec::new();
    for (idx, f) in module.funcs.iter().enumerate() {
        let (tensor, scalar, control, side, fused, gpu_candidates) = classify(f);
        let jit_reason = jit_unsupported_reason(module, idx);
        let jit_eligible = jit_reason.is_none();
        let mut fnotes = Vec::new();
        let mut kind = if tensor > 0 {
            StrategyKind::TensorInterpreter
        } else if jit_eligible && config.native_enabled {
            StrategyKind::JitTiered
        } else {
            StrategyKind::Interpreter
        };
        if tensor > 0 && scalar > 0 {
            fnotes.push("mixed scalar/tensor function runs in the tensor interpreter".to_string());
        }
        if tensor > 0 && !gpu_candidates.is_empty() {
            fnotes.push(format!(
                "GPU candidates [{}] are not dispatched by UIR (CPU kernels only); nyx_aig owns OpenCL graph dispatch",
                gpu_candidates.join(", ")
            ));
        }
        match config.preferred {
            StrategyOverride::Auto => {}
            StrategyOverride::Interpreter => {
                kind = StrategyKind::Interpreter;
                fnotes.push("override: interpreter".to_string());
            }
            StrategyOverride::Jit => {
                if jit_eligible && config.native_enabled {
                    kind = StrategyKind::JitTiered;
                    fnotes.push("override: jit".to_string());
                } else {
                    kind = StrategyKind::Interpreter;
                    fnotes.push(format!(
                        "override jit unavailable ({}); falling back to interpreter",
                        jit_reason
                            .clone()
                            .unwrap_or_else(|| "native disabled".to_string())
                    ));
                }
            }
            StrategyOverride::Tensor => {
                if tensor > 0 {
                    kind = StrategyKind::TensorInterpreter;
                    fnotes.push("override: tensor interpreter".to_string());
                } else {
                    fnotes.push(
                        "override tensor requested but function has no tensor ops; using auto strategy"
                            .to_string(),
                    );
                }
            }
            StrategyOverride::Gpu => {
                let fallback = if tensor > 0 && !gpu_candidates.is_empty() {
                    "override gpu unavailable: UIR interpreter has no GPU tensor dispatch (OpenCL graphs execute through nyx_aig); falling back to CPU tensor interpreter"
                } else {
                    "override gpu unavailable: no GPU-eligible ops; falling back to CPU strategy"
                };
                fnotes.push(fallback.to_string());
                if tensor > 0 {
                    kind = StrategyKind::TensorInterpreter;
                } else if jit_eligible && config.native_enabled {
                    kind = StrategyKind::JitTiered;
                } else {
                    kind = StrategyKind::Interpreter;
                }
            }
            StrategyOverride::Aot => {
                if module.entry.as_deref() == Some(f.name.as_str())
                    && f.params.is_empty()
                    && tensor == 0
                {
                    kind = StrategyKind::AotCompiled;
                    fnotes.push("override: standalone AOT entry".to_string());
                } else {
                    fnotes.push(
                        "override aot applies only to the zero-argument scalar entry; using auto strategy for this function"
                            .to_string(),
                    );
                }
            }
        }
        functions.push(FunctionPlan {
            function: f.name.clone(),
            kind,
            tensor_ops: tensor,
            scalar_ops: scalar,
            control_ops: control,
            side_effecting_ops: side,
            has_fused_tensor_expr: fused,
            jit_eligible,
            jit_reason,
            gpu_candidates,
            notes: fnotes,
        });
    }
    if config.preferred == StrategyOverride::Gpu {
        notes.push(
            "GPU override fell back to CPU: UIR execution is CPU-only; use nyx_aig for OpenCL graph execution"
                .to_string(),
        );
    }
    ExecutionPlan {
        module: module.name.clone(),
        requested: config.preferred,
        functions,
        notes,
    }
}

/// Strategy engine coupling an observable plan with the shared JIT/interpreter
/// and standalone AOT backend.
pub struct StrategyEngine {
    pub config: StrategyConfig,
    pub plan: ExecutionPlan,
    jit: JitEngine,
}

impl StrategyEngine {
    /// Build an engine for `module`.  The caller normally runs `verify` and
    /// `optimize` first; the strategy layer does not mutate the module.
    pub fn new(module: Module, config: StrategyConfig) -> StrategyEngine {
        let plan = build_plan(&module, &config);
        let mut jcfg = config.jit_config();
        if matches!(
            config.preferred,
            StrategyOverride::Jit | StrategyOverride::Interpreter
        ) {
            // Explicit overrides take effect immediately instead of waiting for
            // profiler warmth.
            jcfg.hot_threshold = 1;
        }
        if config.preferred == StrategyOverride::Interpreter {
            jcfg.native_enabled = false;
        }
        let jit = JitEngine::new(module, jcfg);
        StrategyEngine { config, plan, jit }
    }

    pub fn module(&self) -> &Module {
        &self.jit.module
    }

    pub fn config_mut(&mut self) -> &mut JitConfig {
        &mut self.jit.config
    }

    pub fn replan(&mut self) {
        self.plan = build_plan(&self.jit.module, &self.config);
    }

    /// Execute a function following the selected strategy.
    pub fn run_function(&mut self, function: &str, args: &[Value]) -> Result<StrategyRun> {
        let (plan_kind, plan_jit_eligible, mut notes) = {
            let plan = self
                .plan
                .function(function)
                .ok_or_else(|| UirError::runtime(format!("unknown function '{}'", function)))?;
            (plan.kind, plan.jit_eligible, plan.notes.clone())
        };
        match self.config.preferred {
            StrategyOverride::Interpreter => {
                let idx =
                    self.jit.module.func_index(function).ok_or_else(|| {
                        UirError::runtime(format!("unknown function '{}'", function))
                    })?;
                let mut interp = self.jit.new_interpreter();
                let value = interp.call_index(idx, args)?;
                let output = std::mem::take(&mut interp.output);
                let steps = interp.steps;
                return Ok(StrategyRun {
                    value,
                    strategy: StrategyKind::Interpreter,
                    decision: JitDecision::Interpreted,
                    notes,
                    output,
                    steps,
                });
            }
            StrategyOverride::Jit if !plan_jit_eligible || !self.config.native_enabled => {
                notes.push("requested jit unavailable; running interpreter".to_string());
            }
            _ => {}
        }
        let run = self.jit.run_function(function, args)?;
        let mut strategy = plan_kind;
        // If the plan expected jit-tiered but the engine recorded a fallback,
        // surface the actual engine used in this call.
        match &run.decision {
            JitDecision::Fallback { reason } => {
                notes.push(format!("jit fallback: {}", reason));
                if strategy == StrategyKind::JitTiered {
                    strategy = StrategyKind::Interpreter;
                }
            }
            JitDecision::Deopt { reason } => {
                notes.push(format!("deopt: {}", reason));
            }
            _ => {}
        }
        Ok(StrategyRun {
            value: run.value,
            strategy,
            decision: run.decision,
            notes,
            output: run.output,
            steps: run.steps,
        })
    }

    /// Compile the module's zero-argument scalar entry into a standalone
    /// executable using the AOT backend, returning the emitter report.
    pub fn compile_aot(&self, exe_path: &Path) -> Result<asm_x64::AotReport> {
        asm_x64::compile_module(&self.jit.module, exe_path)
    }

    /// True when the selected plan marks `function` as standalone-AOT ready.
    pub fn aot_selected(&self, function: &str) -> bool {
        self.plan
            .function(function)
            .map(|f| f.kind == StrategyKind::AotCompiled)
            .unwrap_or(false)
    }

    pub fn jit_engine(&self) -> &JitEngine {
        &self.jit
    }
}
