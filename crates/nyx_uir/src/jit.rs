//! Native x86-64 SSA JIT with profiling, hot-function compilation, value
//! guards, deoptimisation, a bounded code cache and interpreter fallback.
//!
//! The JIT consumes the same verified, optimized UIR as the interpreter and
//! the standalone AOT backend.  Code generation is provided by the scalar
//! x86-64 backend (`asm_x64`): a hot function is lowered to MASM, assembled
//! with `ml64`, linked into a small export-only DLL with GNU `ld`, and loaded
//! into the current process with `LoadLibraryA`/`GetProcAddress`.  No C
//! compiler is involved.  Functions outside the scalar subset stay in the
//! interpreter and the reason is recorded in their profile.
//!
//! Tiering policy:
//! * calls below `hot_threshold` run in the interpreter while the profiler
//!   counts calls, interpreted/native executions and observed argument shapes;
//! * on the call that reaches `hot_threshold`, the function is compiled (or
//!   fetched from the code cache) and starts running natively;
//! * optional value specialisation records the argument bit pattern the native
//!   entry was compiled for.  A guard check precedes every native call; a
//!   mismatch deoptimises back to the interpreter, invalidates that entry,
//!   resets the call counter and triggers reprofiling;
//! * runtime traps in native code are confirmed by the interpreter so trap
//!   semantics stay identical to the reference engine;
//! * native compilation failures or cache-capacity evictions fall back to the
//!   interpreter and are counted, never hidden.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::asm_x64;
use crate::interp::{CompiledModule, Interpreter, Value};
use crate::ir::*;
use crate::types::Ty;
use crate::{Result, UirError};

static JIT_SEQ: AtomicU64 = AtomicU64::new(0);

/// Compilation/tiering configuration.
#[derive(Clone, Debug)]
pub struct JitConfig {
    /// Calls in the interpreter before native compilation is attempted.
    pub hot_threshold: u64,
    /// Maximum number of loaded native code entries.
    pub max_cache_entries: usize,
    /// Enable the native backend (when false the engine is interpreter-only).
    pub native_enabled: bool,
    /// Key compiled code on observed argument bit patterns and guard calls.
    pub specialize_args: bool,
    /// Directory used for generated DLLs; defaults to the system temp dir.
    pub cache_dir: Option<PathBuf>,
}

impl Default for JitConfig {
    fn default() -> Self {
        JitConfig {
            hot_threshold: 16,
            max_cache_entries: 16,
            native_enabled: true,
            specialize_args: false,
            cache_dir: None,
        }
    }
}

/// Per-function runtime profile.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FunctionProfile {
    pub calls: u64,
    pub interpreted: u64,
    pub native: u64,
    pub deopts: u64,
    pub traps: u64,
    pub native_failures: u64,
    pub compiled: u64,
    pub guard_mismatches: u64,
    pub last_native_ns: u64,
    pub total_native_ns: u64,
    /// Why native compilation was skipped, when applicable.
    pub unsupported_reason: Option<String>,
    /// Argument signatures observed (bounded to the last 16 distinct shapes).
    pub observed_signatures: Vec<ArgSignature>,
}

/// Type/shape guard for one call.  For the scalar JIT subset all arguments
/// are numeric scalars and `bits` holds their raw 64-bit representations.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArgSignature {
    pub bits: Vec<u64>,
}

/// Observable tiering decision for one invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JitDecision {
    Interpreted,
    Native {
        cache_key: String,
        compiled_this_call: bool,
    },
    Deopt {
        reason: String,
    },
    Fallback {
        reason: String,
    },
}

#[derive(Clone, Debug)]
pub struct JitRun {
    pub value: Value,
    pub decision: JitDecision,
    /// Captured `Print` output when the call ran in the interpreter.
    pub output: String,
    /// Interpreter instruction steps when the call ran in the interpreter.
    pub steps: u64,
}

/// Coarse aggregate counters for reporting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JitStats {
    pub compilations: u64,
    pub failed_compilations: u64,
    pub cache_hits: u64,
    pub cache_evictions: u64,
    pub deopts: u64,
    pub native_calls: u64,
    pub interpreted_calls: u64,
    pub guard_mismatches: u64,
}

#[cfg(windows)]
mod native {
    use std::ffi::CString;
    use std::os::raw::{c_char, c_void};

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    pub type JitEntry = unsafe extern "system" fn(i64, *const i64, *mut i64) -> i64;

    pub struct LoadedCode {
        pub module: *mut c_void,
        pub entry: JitEntry,
    }

    // The DLL stays loaded for the lifetime of the handle; all calls are
    // serialised by `JitEngine::run_function(&mut self)`.
    unsafe impl Send for LoadedCode {}

    impl Drop for LoadedCode {
        fn drop(&mut self) {
            if !self.module.is_null() {
                unsafe {
                    FreeLibrary(self.module);
                }
            }
        }
    }

    pub fn load(path: &std::path::Path, symbol: &str) -> Result<LoadedCode, String> {
        let p =
            CString::new(path.to_string_lossy().as_bytes()).map_err(|_| "bad path".to_string())?;
        let s = CString::new(symbol).map_err(|_| "bad symbol".to_string())?;
        unsafe {
            let module = LoadLibraryA(p.as_ptr());
            if module.is_null() {
                return Err(format!("LoadLibraryA failed for {}", path.display()));
            }
            let proc = GetProcAddress(module, s.as_ptr());
            if proc.is_null() {
                FreeLibrary(module);
                return Err(format!(
                    "export '{}' not found in {}",
                    symbol,
                    path.display()
                ));
            }
            let entry: JitEntry = std::mem::transmute(proc);
            Ok(LoadedCode { module, entry })
        }
    }
}

#[cfg(not(windows))]
mod native {
    use std::path::Path;
    pub type JitEntry = unsafe extern "system" fn(i64, *const i64, *mut i64) -> i64;
    pub struct LoadedCode;
    pub fn load(_path: &Path, _symbol: &str) -> Result<LoadedCode, String> {
        Err("native JIT is only supported on Windows x86-64 hosts".into())
    }
}

struct CacheEntry {
    code: native::LoadedCode,
    dll_path: PathBuf,
    signature: Option<ArgSignature>,
    uses: u64,
}

/// Profiling, code-cache and tiering engine for one verified UIR module.
pub struct JitEngine {
    pub module: Module,
    pub config: JitConfig,
    profiles: BTreeMap<String, FunctionProfile>,
    cache: HashMap<String, CacheEntry>,
    cache_order: Vec<String>,
    stats: JitStats,
    scratch_dir: PathBuf,
    engine_id: u64,
    compiled: Arc<CompiledModule>,
}

impl JitEngine {
    pub fn new(module: Module, config: JitConfig) -> JitEngine {
        let id = JIT_SEQ.fetch_add(1, Ordering::Relaxed);
        let base = config
            .cache_dir
            .clone()
            .unwrap_or_else(|| std::env::temp_dir().join("nyxo_uir_jit"));
        let scratch_dir = base.join(format!("e{}_{}", std::process::id(), id));
        let compiled = Arc::new(CompiledModule::compile(&module));
        JitEngine {
            module,
            config,
            profiles: BTreeMap::new(),
            cache: HashMap::new(),
            cache_order: Vec::new(),
            stats: JitStats::default(),
            scratch_dir,
            engine_id: id,
            compiled,
        }
    }

    /// Build an interpreter sharing this engine's pre-decoded module plan.
    pub(crate) fn new_interpreter(&self) -> Interpreter<'_> {
        Interpreter::with_compiled(&self.module, Arc::clone(&self.compiled))
    }

    /// Try the verified scalar fast path without constructing an interpreter.
    pub(crate) fn try_run_fast_typed(
        &self,
        idx: usize,
        args: &[Value],
        steps: &mut u64,
    ) -> Option<Result<Value>> {
        crate::interp::try_run_fast_typed(&self.module, &self.compiled, idx, args, steps)
    }

    pub fn stats(&self) -> &JitStats {
        &self.stats
    }

    pub fn profile(&self, function: &str) -> Option<&FunctionProfile> {
        self.profiles.get(function)
    }

    pub fn profiles(&self) -> &BTreeMap<String, FunctionProfile> {
        &self.profiles
    }

    /// Drop every compiled entry (for example after mutating the module).
    pub fn invalidate_all(&mut self) {
        self.cache.clear();
        self.cache_order.clear();
    }

    /// Drop compiled entries for one function.
    pub fn invalidate_function(&mut self, function: &str) {
        let prefix = format!("{}#", function);
        let keys: Vec<String> = self
            .cache
            .keys()
            .filter(|k| k.starts_with(&prefix))
            .cloned()
            .collect();
        for k in keys {
            if let Some(entry) = self.cache.remove(&k) {
                let _ = std::fs::remove_file(&entry.dll_path);
            }
        }
        self.cache_order.retain(|k| !k.starts_with(&prefix));
    }

    /// True when native code for `function` is currently cached for the given
    /// argument signature (or any signature when `specialize_args` is off).
    pub fn is_compiled(&self, function: &str) -> bool {
        self.cache_order
            .iter()
            .any(|k| k.starts_with(&format!("{}#", function)))
    }

    /// Reset interpreter call counters while keeping code and statistics;
    /// models a reprofiling epoch after deoptimisation.
    pub fn reset_profile(&mut self, function: &str) {
        if let Some(p) = self.profiles.get_mut(function) {
            p.calls = 0;
            p.compiled = 0;
        }
    }

    /// Run a function with automatic tiering.
    /// Run a function with automatic tiering.
    pub fn run_function(&mut self, function: &str, args: &[Value]) -> Result<JitRun> {
        let idx = self.module.func_index(function).ok_or_else(|| {
            UirError::runtime(format!("call to undefined function '{}'", function))
        })?;
        let func = &self.module.funcs[idx];
        if args.len() != func.params.len() {
            return Err(UirError::runtime(format!(
                "function '{}' expects {} argument(s), got {}",
                func.name,
                func.params.len(),
                args.len()
            )));
        }
        // Only numeric scalar arguments can be guarded/passed natively.  The
        // signature is computed into a stack buffer for small argument lists so
        // interpreted calls do not allocate a `Vec<u64>` per call; heap storage
        // is only created when a new distinct signature is recorded, a native
        // cache guard is compared, or hot compilation stores it.
        let signature = small_arg_signature(&func.params, func, args);
        let sig_bits = signature.bits();

        // Observed signature tracking and call counters.  Update the existing
        // profile in place to avoid allocating the function-name key on every
        // call.
        let (calls, already_failed) = match self.profiles.get_mut(function) {
            Some(p) => {
                p.calls += 1;
                if !sig_bits.is_empty()
                    && !p
                        .observed_signatures
                        .iter()
                        .any(|s| s.bits.as_slice() == sig_bits)
                {
                    if p.observed_signatures.len() < 16 {
                        p.observed_signatures.push(signature.to_arg_signature());
                    }
                }
                (p.calls, p.unsupported_reason.is_some())
            }
            None => {
                let mut p = FunctionProfile::default();
                p.calls = 1;
                if !sig_bits.is_empty() {
                    p.observed_signatures.push(signature.to_arg_signature());
                }
                let calls = p.calls;
                let failed = p.unsupported_reason.is_some();
                self.profiles.insert(function.to_string(), p);
                (calls, failed)
            }
        };

        // Existing code: guard it before calling.  A function whose native
        // compilation already failed can never hold a cache entry, and an
        // empty cache cannot hit, so skip the cache-key allocation on those
        // interpreted paths.
        if !already_failed && !self.cache.is_empty() {
            // In specialized mode the cache holds at most one compiled entry
            // per function; the entry stores the argument signature it was
            // built for and is guarded at every call.  Generic mode holds a
            // shape-independent entry with no value guard.
            let cache_key = if self.config.specialize_args {
                format!("{}#{}#specialized", function, self.engine_id)
            } else {
                format!("{}#{}#generic", function, self.engine_id)
            };
            if let Some(entry) = self.cache.get_mut(&cache_key) {
                let guard_ok = match &entry.signature {
                    Some(expected) => expected.bits.as_slice() == sig_bits,
                    None => true,
                };
                if !guard_ok {
                    let reason = "argument guard mismatch".to_string();
                    if let Some(entry) = self.cache.remove(&cache_key) {
                        let _ = std::fs::remove_file(&entry.dll_path);
                    }
                    self.cache_order.retain(|k| k != &cache_key);
                    let p = self.profiles.entry(function.to_string()).or_default();
                    p.deopts += 1;
                    p.guard_mismatches += 1;
                    p.compiled = 0;
                    p.calls = 0;
                    self.stats.deopts += 1;
                    self.stats.guard_mismatches += 1;
                    return self.run_interpreted(
                        function,
                        idx,
                        args,
                        JitDecision::Deopt { reason },
                    );
                }
                entry.uses += 1;
                self.stats.cache_hits += 1;
                let compiled_this_call = false;
                return self.run_native(function, idx, args, &cache_key, compiled_this_call);
            }
        }

        let hot = self.config.native_enabled
            && !already_failed
            && calls >= self.config.hot_threshold
            && self.config.hot_threshold > 0;

        if !hot {
            return self.run_interpreted(function, idx, args, JitDecision::Interpreted);
        }

        let cache_key = if self.config.specialize_args {
            format!("{}#{}#specialized", function, self.engine_id)
        } else {
            format!("{}#{}#generic", function, self.engine_id)
        };
        // Hot: compile (or report why we cannot).
        let owned_signature = signature.to_arg_signature();
        match self.compile_native(idx, &cache_key, &owned_signature) {
            Ok(()) => {
                self.stats.compilations += 1;
                if let Some(p) = self.profiles.get_mut(function) {
                    p.compiled += 1;
                }
                self.run_native(function, idx, args, &cache_key, true)
            }
            Err(err) => {
                let msg = err.to_string();
                self.stats.failed_compilations += 1;
                if let Some(p) = self.profiles.get_mut(function) {
                    p.native_failures += 1;
                    p.unsupported_reason = Some(msg.clone());
                }
                self.run_interpreted(function, idx, args, JitDecision::Fallback { reason: msg })
            }
        }
    }

    fn run_interpreted(
        &mut self,
        function: &str,
        idx: usize,
        args: &[Value],
        decision: JitDecision,
    ) -> Result<JitRun> {
        let mut steps = 0u64;
        let (value, output) = if let Some(outcome) = self.try_run_fast_typed(idx, args, &mut steps)
        {
            (outcome?, String::new())
        } else {
            let mut interp = self.new_interpreter();
            // `try_run_fast_typed` already returned `None` above, so skip its
            // duplicate check inside the interpreter entry wrapper.
            let value = interp.call_index_after_fast_typed(idx, args)?;
            let output = std::mem::take(&mut interp.output);
            steps = interp.steps;
            (value, output)
        };
        if let Some(p) = self.profiles.get_mut(function) {
            p.interpreted += 1;
        } else {
            let mut p = FunctionProfile::default();
            p.interpreted = 1;
            self.profiles.insert(function.to_string(), p);
        }
        self.stats.interpreted_calls += 1;
        Ok(JitRun {
            value,
            decision,
            output,
            steps,
        })
    }

    fn run_native(
        &mut self,
        function: &str,
        idx: usize,
        args: &[Value],
        cache_key: &str,
        compiled_this_call: bool,
    ) -> Result<JitRun> {
        let ret_ty = self.module.funcs[idx].ret_ty.clone();
        // Build the ABI argument word array.
        let mut words = Vec::with_capacity(args.len());
        for (i, a) in args.iter().enumerate() {
            let pty = &self.module.funcs[idx].values[self.module.funcs[idx].params[i] as usize].ty;
            words.push(value_to_word(pty, a)? as i64);
        }
        let mut out: i64 = 0;
        let start = std::time::Instant::now();
        let status = {
            let entry = self.cache.get(cache_key).ok_or_else(|| {
                UirError::runtime("JIT cache entry disappeared before invocation")
            })?;
            unsafe { (entry.code.entry)(words.len() as i64, words.as_ptr(), &mut out) }
        };
        let elapsed = start.elapsed().as_nanos() as u64;
        if status != 0 {
            // Confirm the trap through the reference interpreter so error
            // messages and semantics match exactly; never silently mask it.
            self.profiles.entry(function.to_string()).or_default().traps += 1;
            self.stats.deopts += 1;
            let reason = format!("native trap status {}", status);
            let mut interp = self.new_interpreter();
            let result = interp.call_index(idx, args);
            let output = std::mem::take(&mut interp.output);
            let steps = interp.steps;
            return match result {
                Ok(value) => {
                    self.profiles
                        .entry(function.to_string())
                        .or_default()
                        .interpreted += 1;
                    Ok(JitRun {
                        value,
                        decision: JitDecision::Deopt { reason },
                        output,
                        steps,
                    })
                }
                Err(e) => Err(e),
            };
        }
        let value = word_to_value(&ret_ty, out)?;
        {
            let p = self.profiles.entry(function.to_string()).or_default();
            p.native += 1;
            p.last_native_ns = elapsed;
            p.total_native_ns = p.total_native_ns.saturating_add(elapsed);
        }
        self.stats.native_calls += 1;
        Ok(JitRun {
            value,
            decision: JitDecision::Native {
                cache_key: cache_key.to_string(),
                compiled_this_call,
            },
            output: String::new(),
            steps: 0,
        })
    }

    fn compile_native(
        &mut self,
        idx: usize,
        cache_key: &str,
        signature: &ArgSignature,
    ) -> Result<()> {
        let func = &self.module.funcs[idx];
        if let Some(reason) = jit_unsupported_reason(&self.module, idx) {
            return Err(UirError::unsupported(reason));
        }
        let tc = asm_x64::find_toolchain()?;
        let asm = asm_x64::emit_jit_dll_masm(&self.module, idx)?;
        std::fs::create_dir_all(&self.scratch_dir)
            .map_err(|e| UirError::backend(format!("cannot create JIT directory: {}", e)))?;
        let seq = JIT_SEQ.fetch_add(1, Ordering::Relaxed);
        let safe_name: String = func
            .name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let stem = format!("{}_{}_{}", safe_name, seq, self.engine_id);
        let asm_path = self.scratch_dir.join(format!("{}.asm", stem));
        let obj_path = self.scratch_dir.join(format!("{}.obj", stem));
        let dll_path = self.scratch_dir.join(format!("{}.dll", stem));
        std::fs::write(&asm_path, &asm)
            .map_err(|e| UirError::backend(format!("cannot write JIT assembly: {}", e)))?;
        asm_x64::assemble_object(&tc, &asm_path, &obj_path)?;
        let out = std::process::Command::new(&tc.ld)
            .arg("-m")
            .arg("i386pep")
            .arg("--dll")
            .arg("--entry")
            .arg("0")
            .arg("-o")
            .arg(&dll_path)
            .arg(&obj_path)
            .arg("--export-all-symbols")
            .output()
            .map_err(|e| UirError::backend(format!("failed to launch ld for JIT: {}", e)))?;
        if !out.status.success() {
            return Err(UirError::backend(format!(
                "JIT link failed: {}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            )));
        }
        let code = native::load(&dll_path, "uir_jit_entry").map_err(UirError::backend)?;
        let _ = std::fs::remove_file(&obj_path);
        // Enforce bounded code cache, evicting the oldest entries first.
        while self.cache.len() >= self.config.max_cache_entries.max(1) {
            let Some(oldest) = self.cache_order.first().cloned() else {
                break;
            };
            self.cache_order.remove(0);
            if let Some(entry) = self.cache.remove(&oldest) {
                let _ = std::fs::remove_file(&entry.dll_path);
                self.stats.cache_evictions += 1;
            }
        }
        let stored_sig = if self.config.specialize_args {
            Some(signature.clone())
        } else {
            None
        };
        self.cache_order.push(cache_key.to_string());
        self.cache.insert(
            cache_key.to_string(),
            CacheEntry {
                code,
                dll_path,
                signature: stored_sig,
                uses: 0,
            },
        );
        Ok(())
    }
}

impl Drop for JitEngine {
    fn drop(&mut self) {
        self.invalidate_all();
        let _ = std::fs::remove_dir(&self.scratch_dir);
    }
}

/// Explain why a function cannot use the scalar native backend, or `None`.
pub fn jit_unsupported_reason(module: &Module, idx: usize) -> Option<String> {
    let f = module.funcs.get(idx)?;
    match &f.ret_ty {
        Ty::None | Ty::Bool | Ty::Int | Ty::Float32 | Ty::Float64 => {}
        other => {
            return Some(format!(
                "return type {} is outside the native JIT subset",
                other
            ))
        }
    }
    for p in &f.params {
        let ty = &f.values[*p as usize].ty;
        if !matches!(ty, Ty::Bool | Ty::Int | Ty::Float32 | Ty::Float64) {
            return Some(format!(
                "parameter type {} is outside the native JIT subset",
                ty
            ));
        }
    }
    for (vi, v) in f.values.iter().enumerate() {
        if matches!(v.ty, Ty::Str | Ty::None) {
            // String constants are allowed for print only; print itself is
            // rejected below, so any other use will be rejected by codegen.
        }
        if let Inst::Builtin { op, .. } = &v.inst {
            match op {
                Builtin::Print => {
                    return Some(
                        "print/builtin I/O is not linked into in-process JIT DLLs".to_string(),
                    )
                }
                Builtin::Len | Builtin::ToStr => {
                    return Some(format!(
                        "builtin {} is outside the native JIT subset",
                        op.name()
                    ))
                }
                _ => {}
            }
        }
        if let Inst::Call { callee, .. } = &v.inst {
            if module.func_index(callee).is_none() {
                return Some(format!("call to external function '{}'", callee));
            }
        }
        if matches!(
            v.inst,
            Inst::CallValue { .. }
                | Inst::MakeClosure { .. }
                | Inst::MakeObject { .. }
                | Inst::MakeList(_)
                | Inst::MakeTuple(_)
                | Inst::MakeDict(_)
                | Inst::MakeSet(_)
                | Inst::GetAttr { .. }
                | Inst::SetAttr { .. }
                | Inst::GetItem { .. }
                | Inst::SetItem { .. }
                | Inst::TensorConst(_)
                | Inst::Splat { .. }
                | Inst::MakeTensor { .. }
                | Inst::TensorToScalar { .. }
                | Inst::TensorBin { .. }
                | Inst::TensorUnary { .. }
                | Inst::TensorScalar { .. }
                | Inst::Clamp { .. }
                | Inst::FusedElementwise { .. }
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
                | Inst::Free(_)
        ) {
            return Some(format!(
                "instruction {} at v{} is outside the scalar JIT subset",
                v.inst.op_name(),
                vi
            ));
        }
        if let Inst::Const(Const::Str(_)) = &v.inst {
            return Some("string constants are outside the in-process JIT subset".to_string());
        }
    }
    // Validate all called callees are themselves JIT-compatible; recursion is
    // handled by the DLL containing the whole module.
    for fv in &f.values {
        if let Inst::Call { callee, .. } = &fv.inst {
            let ci = module.func_index(callee)?;
            if !callee_supported(module, ci) {
                return Some(format!(
                    "call to function '{}' which is outside the native JIT subset",
                    callee
                ));
            }
        }
    }
    None
}

fn callee_supported(module: &Module, idx: usize) -> bool {
    let f = &module.funcs[idx];
    if !matches!(
        f.ret_ty,
        Ty::None | Ty::Bool | Ty::Int | Ty::Float32 | Ty::Float64
    ) {
        return false;
    }
    for v in &f.values {
        match &v.inst {
            Inst::Builtin { op, .. } => {
                if matches!(op, Builtin::Print | Builtin::Len | Builtin::ToStr) {
                    return false;
                }
            }
            Inst::Const(Const::Str(_) | Const::Bytes(_) | Const::Complex(_, _)) => return false,
            Inst::Const(Const::BigInt(_)) => return false,
            Inst::Call { .. } => {}
            _ if v.ty.is_scalar()
                && !matches!(v.ty, Ty::Str | Ty::BigInt | Ty::Bytes | Ty::Complex) => {}
            _ => return false,
        }
    }
    true
}

/// Argument signature that avoids a heap allocation for small scalar argument
/// lists.  `Empty` matches the historical `ArgSignature { bits: Vec::new() }`
/// produced when any argument is not a native-subset scalar.
enum SmallSig {
    Empty,
    Inline {
        len: usize,
        bits: [u64; INLINE_SIG_LEN],
    },
    Heap(Vec<u64>),
}

const INLINE_SIG_LEN: usize = 8;

impl SmallSig {
    #[inline]
    fn bits(&self) -> &[u64] {
        match self {
            SmallSig::Empty => &[],
            SmallSig::Inline { len, bits } => &bits[..*len],
            SmallSig::Heap(bits) => bits,
        }
    }

    fn to_arg_signature(&self) -> ArgSignature {
        ArgSignature {
            bits: self.bits().to_vec(),
        }
    }
}

fn small_arg_signature(params: &[ValueId], func: &Function, args: &[Value]) -> SmallSig {
    if args.len() <= INLINE_SIG_LEN && args.len() == params.len() {
        let mut bits = [0u64; INLINE_SIG_LEN];
        for (i, (p, a)) in params.iter().zip(args.iter()).enumerate() {
            match value_to_word(&func.values[*p as usize].ty, a) {
                Ok(word) => bits[i] = word,
                Err(_) => return SmallSig::Empty,
            }
        }
        return SmallSig::Inline {
            len: args.len(),
            bits,
        };
    }
    match arg_signature(params, func, args) {
        Ok(sig) if sig.bits.is_empty() => SmallSig::Empty,
        Ok(sig) => SmallSig::Heap(sig.bits),
        Err(_) => SmallSig::Empty,
    }
}

fn arg_signature(params: &[ValueId], func: &Function, args: &[Value]) -> Result<ArgSignature> {
    let mut bits = Vec::with_capacity(args.len());
    for (p, a) in params.iter().zip(args.iter()) {
        let ty = &func.values[*p as usize].ty;
        bits.push(value_to_word(ty, a)?);
    }
    Ok(ArgSignature { bits })
}

fn value_to_word(ty: &Ty, v: &Value) -> Result<u64> {
    match (ty, v) {
        (Ty::Int, Value::Int(x)) => Ok(*x as u64),
        (Ty::Bool, Value::Bool(b)) => Ok(*b as u64),
        (Ty::Float64, Value::Float64(x)) => Ok(x.to_bits()),
        (Ty::Float32, Value::Float32(x)) => Ok(x.to_bits() as u64),
        (Ty::None, Value::None) => Ok(0),
        _ => Err(UirError::unsupported(format!(
            "argument {:?} does not match native JIT parameter type {}",
            v, ty
        ))),
    }
}

fn word_to_value(ty: &Ty, bits: i64) -> Result<Value> {
    match ty {
        Ty::Int => Ok(Value::Int(bits)),
        Ty::Bool => Ok(Value::Bool(bits != 0)),
        Ty::Float64 => Ok(Value::Float64(f64::from_bits(bits as u64))),
        Ty::Float32 => Ok(Value::Float32(f32::from_bits(bits as u32))),
        Ty::None => Ok(Value::None),
        other => Err(UirError::unsupported(format!(
            "native JIT cannot return type {}",
            other
        ))),
    }
}
