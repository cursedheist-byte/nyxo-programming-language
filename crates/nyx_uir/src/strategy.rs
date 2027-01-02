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
            | Inst::MatMulBiasAct { .. }
            | Inst::Reshape { .. }
            | Inst::Transpose { .. }
            | Inst::Permute { .. }
            | Inst::Flatten { .. }
            | Inst::Broadcast { .. }
            | Inst::Concat { .. }
            | Inst::Reduce { .. }
            | Inst::Softmax { .. }
            | Inst::SoftmaxScaled { .. }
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
            Inst::MatMulBiasAct { .. } => gpu_candidates.push("matmul_bias_act".to_string()),
            Inst::FusedElementwise { .. } => gpu_candidates.push("fused_elementwise".to_string()),
            Inst::Softmax { .. } | Inst::LogSoftmax { .. } => {
                gpu_candidates.push("softmax".to_string())
            }
            Inst::SoftmaxScaled { .. } => gpu_candidates.push("softmax_scaled".to_string()),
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
                let mut fast_steps = 0u64;
                if let Some(outcome) = self.jit.try_run_fast_typed(idx, args, &mut fast_steps) {
                    let value = outcome?;
                    return Ok(StrategyRun {
                        value,
                        strategy: StrategyKind::Interpreter,
                        decision: JitDecision::Interpreted,
                        notes,
                        output: String::new(),
                        steps: fast_steps,
                    });
                }
                let mut interp = self.jit.new_interpreter();
                let value = interp.call_index_after_fast_typed(idx, args)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::Interpreter;
    use crate::verify::verify;

    fn finish(m: &mut Module) {
        m.refresh_metadata();
        verify(m).unwrap();
    }

    fn sum_module(n: i64) -> Module {
        let mut m = Module::new("strategy_sum");
        let mut f = Function::new("main", &[], Ty::Int);
        let n_v = f.emit(0, Inst::Const(Const::Int(n)), Ty::Int);
        let zero = f.emit(0, Inst::Const(Const::Int(0)), Ty::Int);
        let one = f.emit(0, Inst::Const(Const::Int(1)), Ty::Int);
        let c0 = f.emit(
            0,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: one,
                rhs: n_v,
            },
            Ty::Bool,
        );
        let loop_b = f.add_block("loop");
        let exit_b = f.add_block("exit");
        f.set_term(
            0,
            Term::CondBr {
                cond: c0,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        let i_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
        let s_phi = f.emit(loop_b, Inst::Phi(vec![]), Ty::Int);
        let next_i = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Add,
                lhs: i_phi,
                rhs: one,
            },
            Ty::Int,
        );
        let next_s = f.emit(
            loop_b,
            Inst::Bin {
                op: BinOp::Add,
                lhs: s_phi,
                rhs: i_phi,
            },
            Ty::Int,
        );
        let cond = f.emit(
            loop_b,
            Inst::Cmp {
                op: CmpOp::LtE,
                lhs: next_i,
                rhs: n_v,
            },
            Ty::Bool,
        );
        f.set_term(
            loop_b,
            Term::CondBr {
                cond,
                then_block: loop_b,
                else_block: exit_b,
            },
        );
        f.values[i_phi as usize].inst = Inst::Phi(vec![(0, one), (loop_b, next_i)]);
        f.values[s_phi as usize].inst = Inst::Phi(vec![(0, zero), (loop_b, next_s)]);
        let res = f.emit(exit_b, Inst::Phi(vec![]), Ty::Int);
        f.values[res as usize].inst = Inst::Phi(vec![(0, zero), (loop_b, next_s)]);
        f.set_term(exit_b, Term::Return(Some(res)));
        m.add_function(f);
        m.entry = Some("main".into());
        m
    }

    fn add_pair_module() -> Module {
        let mut m = Module::new("strategy_pair");
        let mut f = Function::new("add", &[("a", Ty::Int), ("b", Ty::Int)], Ty::Int);
        let a = f.params[0];
        let b = f.params[1];
        let s = f.emit(
            0,
            Inst::Bin {
                op: BinOp::Add,
                lhs: a,
                rhs: b,
            },
            Ty::Int,
        );
        f.set_term(0, Term::Return(Some(s)));
        m.add_function(f);
        m.entry = Some("add".into());
        m
    }

    fn print_module() -> Module {
        let mut m = Module::new("strategy_print");
        let mut f = Function::new("main", &[], Ty::None);
        let s = f.emit(0, Inst::Const(Const::Str("hi".into())), Ty::Str);
        let _ = f.emit(
            0,
            Inst::Builtin {
                op: Builtin::Print,
                args: vec![s],
            },
            Ty::None,
        );
        f.set_term(0, Term::Return(None));
        m.add_function(f);
        m.entry = Some("main".into());
        m
    }

    fn interpreter_config() -> StrategyConfig {
        StrategyConfig {
            preferred: StrategyOverride::Interpreter,
            ..StrategyConfig::default()
        }
    }

    fn same_value(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Float64(x), Value::Float64(y)) => x.to_bits() == y.to_bits(),
            (Value::Float32(x), Value::Float32(y)) => x.to_bits() == y.to_bits(),
            _ => format!("{a:?}") == format!("{b:?}"),
        }
    }

    #[test]
    fn interpreter_override_fast_path_matches_interpreter_and_repeats() {
        let mut m = sum_module(1000);
        finish(&mut m);
        let mut eng = StrategyEngine::new(m.clone(), interpreter_config());
        for _ in 0..3 {
            let run = eng.run_function("main", &[]).unwrap();
            assert_eq!(run.strategy, StrategyKind::Interpreter);
            assert!(matches!(run.decision, JitDecision::Interpreted));
            assert!(run.output.is_empty());
            assert_eq!(run.steps, 1002);
            assert!(
                matches!(run.value, Value::Int(500_500)),
                "got {:?}",
                run.value
            );

            let mut reference = Interpreter::new(&m);
            let want = reference.run_entry(&[]).unwrap();
            assert!(same_value(&want, &run.value));
            assert_eq!(reference.steps, run.steps);
            assert_eq!(reference.output, run.output);
        }

        // Wrong argument count keeps the general interpreter's error text.
        let err_engine = eng.run_function("main", &[Value::Int(1)]).unwrap_err();
        let mut reference = Interpreter::new(&m);
        let err_ref = reference.run_entry(&[Value::Int(1)]).unwrap_err();
        assert_eq!(format!("{err_engine:?}"), format!("{err_ref:?}"));
        assert!(format!("{err_engine:?}").contains("expects 0 argument(s), got 1"));
    }

    #[test]
    fn interpreter_override_falls_back_for_prints_and_kind_mismatch() {
        // Side-effecting functions are outside the verified scalar plan and
        // must still capture interpreter print output.
        let mut pm = print_module();
        finish(&mut pm);
        let mut peng = StrategyEngine::new(pm.clone(), interpreter_config());
        let prun = peng.run_function("main", &[]).unwrap();
        assert_eq!(prun.output, "hi");
        assert_eq!(prun.strategy, StrategyKind::Interpreter);
        let mut prefer = Interpreter::new(&pm);
        prefer.run_entry(&[]).unwrap();
        assert_eq!(prefer.output, prun.output);
        assert_eq!(prefer.steps, prun.steps);

        // Matching kinds take the fast path; mismatched kinds decline it and
        // fall back to the dynamic reference executor with identical results.
        let mut am = add_pair_module();
        finish(&mut am);
        let mut aeng = StrategyEngine::new(am.clone(), interpreter_config());
        let fast = aeng
            .run_function("add", &[Value::Int(2), Value::Int(3)])
            .unwrap();
        let mut aref = Interpreter::new(&am);
        let want_fast = aref.run_entry(&[Value::Int(2), Value::Int(3)]).unwrap();
        assert!(same_value(&fast.value, &want_fast));
        assert_eq!(fast.steps, aref.steps);
        assert!(matches!(fast.value, Value::Int(5)));

        let slow = aeng.run_function("add", &[Value::Float64(1.5), Value::Int(3)]);
        let mut aref2 = Interpreter::new(&am);
        let want_slow = aref2.run_entry(&[Value::Float64(1.5), Value::Int(3)]);
        match (&slow, &want_slow) {
            (Err(a), Err(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}")),
            (Ok(a), Ok(b)) => {
                assert!(same_value(&a.value, b));
                assert_eq!(a.steps, aref2.steps);
                assert_eq!(a.output, aref2.output);
            }
            _ => panic!("slow={slow:?} reference={want_slow:?}"),
        }
        assert!(slow.is_err());
    }
}
