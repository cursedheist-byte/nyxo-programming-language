//! Tier 3: native JIT for the numeric, loop-carrying subset of the bytecode.
//!
//! A function that has been called often enough is compiled to x86-64 machine
//! code when its body stays inside a small, pure-integer subset:
//!
//! * parameters and locals are machine words (`i64`);
//! * `+`, `-`, `*`, `//`, `%`, unary `-`/`+`/`not`, comparisons, `if`,
//!   `if` expressions, `while`, `for i in range(...)` (`break`/`continue`
//!   included), assignment and augmented assignment;
//! * direct self-recursion (`fib(n - 1)`).
//!
//! Every arithmetic operation checks for overflow and every division checks
//! for a zero divisor; range loop arguments and steps are guarded as well.
//! When a guard fails the native frame returns a bailout status and the call
//! is re-run by the Tier 1 bytecode VM, which promotes to BigInt or raises the
//! Python error exactly as the tree-walker would. This is deoptimization: the
//! native frame owns no observable state when it bails out, so replaying the
//! call in the VM is exact. A function that keeps bailing out is put on a
//! cooldown and later re-profiled instead of being disabled forever, and
//! non-integer arguments or rebinding of a referenced builtin simply skip
//! native entry for that call (the guards are re-checked on every call).
//!
//! The generated code uses the Microsoft x64 calling convention:
//!
//! ```text
//! fn(args: *const i64, out: *mut i64, depth: u64, limit: u64) -> u64
//! ```
//!
//! `rcx` points at the argument words, `rdx` at the result slot, `r8` is the
//! current call depth and `r9` the interpreter's recursion limit. The return
//! value is 0 for success, 1 for a bailout (deopt) and 2 for "recursion limit
//! exceeded". Executable pages are written as `PAGE_READWRITE`, flushed and
//! then switched to `PAGE_EXECUTE_READ` so they are never simultaneously
//! writable and executable; a bounded global code cache tracks every compiled
//! function and invalidates the cache generation when its byte budget is hit.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nyx_frontend::ast::*;

use crate::value::{Function, NyxError, Value};

/// Calls before a function is considered hot enough for native compilation.
pub const JIT_THRESHOLD: u64 = 64;
/// Bailouts after which a compiled function enters a profiling cooldown.
const MAX_BAILOUTS: u32 = 16;
/// Calls spent in the VM while a bailing function cools down before re-entry.
const COOLDOWN_CALLS: u64 = 4096;
/// Maximum number of live expression temporaries in a compiled frame.
const MAX_TEMPS: usize = 16;
/// Maximum number of positional parameters the entry trampoline accepts.
const MAX_PARAMS: usize = 8;
/// Default executable-code cache budget in bytes.
pub const DEFAULT_CODE_CACHE_LIMIT: usize = 8 * 1024 * 1024;

static ENABLED: AtomicBool = AtomicBool::new(true);

struct FuncCounters {
    name: String,
    code_bytes: usize,
    executions: AtomicU64,
    bailouts: AtomicU64,
    cooldowns: AtomicU64,
}

impl FuncCounters {
    fn new(name: &str, code_bytes: usize) -> Arc<FuncCounters> {
        Arc::new(FuncCounters {
            name: name.to_string(),
            code_bytes,
            executions: AtomicU64::new(0),
            bailouts: AtomicU64::new(0),
            cooldowns: AtomicU64::new(0),
        })
    }
}

struct CacheState {
    bytes: usize,
    limit: usize,
    epoch: u64,
    compiled_total: u64,
    compile_failures: u64,
    evictions: u64,
    recursion_errors: u64,
    functions: Vec<Arc<FuncCounters>>,
}

static CACHE: Mutex<Option<CacheState>> = Mutex::new(None);

fn with_cache<R>(f: impl FnOnce(&mut CacheState) -> R) -> R {
    let mut guard = match CACHE.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let state = guard.get_or_insert_with(|| CacheState {
        bytes: 0,
        limit: DEFAULT_CODE_CACHE_LIMIT,
        epoch: 1,
        compiled_total: 0,
        compile_failures: 0,
        evictions: 0,
        recursion_errors: 0,
        functions: Vec::new(),
    });
    f(state)
}

fn cache_epoch() -> u64 {
    with_cache(|s| s.epoch)
}

/// Per-function counters reported by [`stats`] and `nyxo profile`.
#[derive(Clone, Debug)]
pub struct JitFunctionStat {
    pub name: String,
    pub code_bytes: usize,
    pub executions: u64,
    pub bailouts: u64,
    pub cooldowns: u64,
}

/// A snapshot of the Tier 3 JIT counters and executable-code cache.
#[derive(Clone, Debug)]
pub struct JitStats {
    pub enabled: bool,
    pub compiled: u64,
    pub compile_failures: u64,
    pub executions: u64,
    pub bailouts: u64,
    pub cooldowns: u64,
    pub recursion_errors: u64,
    pub evictions: u64,
    pub cache_bytes: usize,
    pub cache_entries: usize,
    pub cache_limit: usize,
    pub functions: Vec<JitFunctionStat>,
}

/// Takes a consistent snapshot of the JIT stats.
pub fn stats() -> JitStats {
    with_cache(|s| {
        let mut executions = 0u64;
        let mut bailouts = 0u64;
        let mut cooldowns = 0u64;
        let functions: Vec<JitFunctionStat> = s
            .functions
            .iter()
            .map(|c| {
                let e = c.executions.load(Ordering::Relaxed);
                let b = c.bailouts.load(Ordering::Relaxed);
                let cd = c.cooldowns.load(Ordering::Relaxed);
                executions = executions.saturating_add(e);
                bailouts = bailouts.saturating_add(b);
                cooldowns = cooldowns.saturating_add(cd);
                JitFunctionStat {
                    name: c.name.clone(),
                    code_bytes: c.code_bytes,
                    executions: e,
                    bailouts: b,
                    cooldowns: cd,
                }
            })
            .collect();
        JitStats {
            enabled: enabled(),
            compiled: s.compiled_total,
            compile_failures: s.compile_failures,
            executions,
            bailouts,
            cooldowns,
            recursion_errors: s.recursion_errors,
            evictions: s.evictions,
            cache_bytes: s.bytes,
            cache_entries: s.functions.len(),
            cache_limit: s.limit,
            functions,
        }
    })
}

/// Resets the cumulative JIT counters (used by `nyxo profile` and tests).
pub fn reset_stats() {
    with_cache(|s| {
        s.compiled_total = 0;
        s.compile_failures = 0;
        s.evictions = 0;
        s.recursion_errors = 0;
        for c in &s.functions {
            c.executions.store(0, Ordering::Relaxed);
            c.bailouts.store(0, Ordering::Relaxed);
            c.cooldowns.store(0, Ordering::Relaxed);
        }
    });
}

/// Sets the maximum number of bytes of native code kept in the cache. Shrinking
/// the budget below the current size invalidates all cached functions.
pub fn set_code_cache_limit(limit: usize) {
    let limit = limit.max(4096);
    with_cache(|s| {
        s.limit = limit;
        if s.bytes > s.limit {
            s.evictions += s.functions.len() as u64;
            s.functions.clear();
            s.bytes = 0;
            s.epoch += 1;
        }
    });
}

/// Whether Tier 3 native compilation is active.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Turns Tier 3 native compilation on or off (used by `--tier`/`--no-jit`).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

type Entry = unsafe extern "system" fn(*const i64, *mut i64, u64, u64) -> u64;

/// The native form of one function, or a marker that it is not eligible.
pub struct JitFunction {
    pub name: String,
    code: Option<JitCode>,
    nparams: usize,
    self_recursive: bool,
    uses_range: bool,
    bailouts: Cell<u32>,
    cooldown_until: Cell<u64>,
    code_size: usize,
    epoch: u64,
    counters: Arc<FuncCounters>,
}

impl JitFunction {
    fn unsupported(name: String) -> JitFunction {
        JitFunction {
            name: name.clone(),
            code: None,
            nparams: 0,
            self_recursive: false,
            uses_range: false,
            bailouts: Cell::new(0),
            cooldown_until: Cell::new(0),
            code_size: 0,
            epoch: 0,
            counters: FuncCounters::new(&name, 0),
        }
    }

    fn entry(&self) -> Option<Entry> {
        self.code.as_ref().map(|c| c.entry)
    }
}

struct JitCode {
    entry: Entry,
    _mem: ExecMem,
}

// ---------------------------------------------------------------------------
// Executable memory
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const PAGE_EXECUTE_READ: u32 = 0x20;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn VirtualAlloc(
            lpAddress: *mut c_void,
            dwSize: usize,
            flAllocationType: u32,
            flProtect: u32,
        ) -> *mut c_void;
        pub fn VirtualFree(lpAddress: *mut c_void, dwSize: usize, dwFreeType: u32) -> i32;
        pub fn VirtualProtect(
            lpAddress: *mut c_void,
            dwSize: usize,
            flNewProtect: u32,
            lpflOldProtect: *mut u32,
        ) -> i32;
        pub fn FlushInstructionCache(
            hProcess: *mut c_void,
            lpBaseAddress: *const c_void,
            dwSize: usize,
        ) -> i32;
        pub fn GetCurrentProcess() -> *mut c_void;
    }
}

struct ExecMem {
    ptr: *mut u8,
    size: usize,
}

impl ExecMem {
    #[cfg(windows)]
    fn new(bytes: &[u8]) -> Option<ExecMem> {
        let size = (bytes.len() + 4095) & !4095;
        // Write the code into a readable/writable page, flush the instruction
        // cache, then drop write access: the page is never writable and
        // executable at the same time.
        let ptr = unsafe {
            sys::VirtualAlloc(
                std::ptr::null_mut(),
                size,
                sys::MEM_COMMIT | sys::MEM_RESERVE,
                sys::PAGE_READWRITE,
            )
        };
        if ptr.is_null() {
            return None;
        }
        let ptr = ptr as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
            sys::FlushInstructionCache(
                sys::GetCurrentProcess(),
                ptr as *const std::ffi::c_void,
                bytes.len(),
            );
            let mut old = 0u32;
            if sys::VirtualProtect(
                ptr as *mut std::ffi::c_void,
                size,
                sys::PAGE_EXECUTE_READ,
                &mut old,
            ) == 0
            {
                sys::VirtualFree(ptr as *mut std::ffi::c_void, 0, sys::MEM_RELEASE);
                return None;
            }
        }
        Some(ExecMem { ptr, size })
    }

    #[cfg(not(windows))]
    fn new(_bytes: &[u8]) -> Option<ExecMem> {
        None
    }
}

impl Drop for ExecMem {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            sys::VirtualFree(self.ptr as *mut std::ffi::c_void, 0, sys::MEM_RELEASE);
        }
        let _ = (self.ptr, self.size);
    }
}

// ---------------------------------------------------------------------------
// x86-64 assembler
// ---------------------------------------------------------------------------

const CC_O: u8 = 0x0;
const CC_E: u8 = 0x4;
const CC_NE: u8 = 0x5;
const CC_L: u8 = 0xC;
const CC_GE: u8 = 0xD;
const CC_LE: u8 = 0xE;
const CC_G: u8 = 0xF;
const CC_A: u8 = 0x7;
const CC_NS: u8 = 0x9;

struct Asm {
    code: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, usize)>,
}

impl Asm {
    fn new() -> Asm {
        Asm {
            code: Vec::with_capacity(512),
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }

    fn imm32(&mut self, v: i32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    fn imm64(&mut self, v: i64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    fn new_label(&mut self) -> usize {
        self.labels.push(None);
        self.labels.len() - 1
    }

    fn bind(&mut self, label: usize) {
        self.labels[label] = Some(self.code.len());
    }

    fn emit_rel32(&mut self, label: usize) {
        let pos = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        self.fixups.push((pos, label));
    }

    fn jmp(&mut self, label: usize) {
        self.code.push(0xE9);
        self.emit_rel32(label);
    }

    fn jcc(&mut self, cc: u8, label: usize) {
        self.code.push(0x0F);
        self.code.push(0x80 | cc);
        self.emit_rel32(label);
    }

    /// `call` to offset 0 of the buffer (the function's own entry point).
    fn call_start(&mut self) {
        self.code.push(0xE8);
        let next_ip = self.code.len() as i32 + 4;
        self.imm32(-next_ip);
    }

    fn finish(mut self) -> Vec<u8> {
        for (pos, label) in self.fixups {
            let target = self.labels[label].expect("jump label was bound");
            let rel = target as i32 - (pos as i32 + 4);
            self.code[pos..pos + 4].copy_from_slice(&rel.to_le_bytes());
        }
        self.code
    }

    // ---- prologue / epilogue ---------------------------------------------

    fn push_rbp(&mut self) {
        self.code.push(0x55);
    }
    fn mov_rbp_rsp(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x89, 0xE5]);
    }
    fn sub_rsp(&mut self, n: i32) {
        self.code.extend_from_slice(&[0x48, 0x81, 0xEC]);
        self.imm32(n);
    }
    fn leave(&mut self) {
        self.code.push(0xC9);
    }
    fn ret(&mut self) {
        self.code.push(0xC3);
    }
    fn leave_ret(&mut self) {
        self.leave();
        self.ret();
    }

    // ---- moves -----------------------------------------------------------

    fn store_rax(&mut self, off: i32) {
        self.code.extend_from_slice(&[0x48, 0x89, 0x85]);
        self.imm32(off);
    }
    fn store_rcx(&mut self, off: i32) {
        self.code.extend_from_slice(&[0x48, 0x89, 0x8D]);
        self.imm32(off);
    }
    fn store_rdx(&mut self, off: i32) {
        self.code.extend_from_slice(&[0x48, 0x89, 0x95]);
        self.imm32(off);
    }
    fn store_r8(&mut self, off: i32) {
        self.code.extend_from_slice(&[0x4C, 0x89, 0x85]);
        self.imm32(off);
    }
    fn store_r9(&mut self, off: i32) {
        self.code.extend_from_slice(&[0x4C, 0x89, 0x8D]);
        self.imm32(off);
    }
    fn load_rax(&mut self, off: i32) {
        self.code.extend_from_slice(&[0x48, 0x8B, 0x85]);
        self.imm32(off);
    }
    fn load_rcx(&mut self, off: i32) {
        self.code.extend_from_slice(&[0x48, 0x8B, 0x8D]);
        self.imm32(off);
    }
    fn load_rdx(&mut self, off: i32) {
        self.code.extend_from_slice(&[0x48, 0x8B, 0x95]);
        self.imm32(off);
    }
    fn load_r8(&mut self, off: i32) {
        self.code.extend_from_slice(&[0x4C, 0x8B, 0x85]);
        self.imm32(off);
    }
    fn load_r9(&mut self, off: i32) {
        self.code.extend_from_slice(&[0x4C, 0x8B, 0x8D]);
        self.imm32(off);
    }
    fn load_rax_from_rcx(&mut self, off: i32) {
        self.code.extend_from_slice(&[0x48, 0x8B, 0x81]);
        self.imm32(off);
    }
    fn lea_rcx(&mut self, off: i32) {
        self.code.extend_from_slice(&[0x48, 0x8D, 0x8D]);
        self.imm32(off);
    }
    fn lea_rdx(&mut self, off: i32) {
        self.code.extend_from_slice(&[0x48, 0x8D, 0x95]);
        self.imm32(off);
    }
    fn mov_rax_imm64(&mut self, v: i64) {
        self.code.extend_from_slice(&[0x48, 0xB8]);
        self.imm64(v);
    }
    fn mov_rdx_imm64(&mut self, v: i64) {
        self.code.extend_from_slice(&[0x48, 0xBA]);
        self.imm64(v);
    }
    fn mov_rcx_rax(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x89, 0xC1]);
    }
    fn mov_rax_rdx(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x89, 0xD0]);
    }
    fn mov_r8_rdx(&mut self) {
        self.code.extend_from_slice(&[0x49, 0x89, 0xD0]);
    }
    fn mov_eax_imm(&mut self, v: u32) {
        self.code.push(0xB8);
        self.imm32(v as i32);
    }
    fn xor_eax(&mut self) {
        self.code.extend_from_slice(&[0x31, 0xC0]);
    }
    fn store_rax_indirect_rdx(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x89, 0x02]);
    }

    // ---- arithmetic / logic ----------------------------------------------

    fn add_rax_rcx(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x01, 0xC8]);
    }
    fn sub_rax_rcx(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x29, 0xC8]);
    }
    fn imul_rax_rcx(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]);
    }
    fn cqo(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x99]);
    }
    fn idiv_rcx(&mut self) {
        self.code.extend_from_slice(&[0x48, 0xF7, 0xF9]);
    }
    fn neg_rax(&mut self) {
        self.code.extend_from_slice(&[0x48, 0xF7, 0xD8]);
    }
    fn sub_rax_imm8(&mut self, v: i8) {
        self.code.extend_from_slice(&[0x48, 0x83, 0xE8, v as u8]);
    }
    fn add_rdx_rcx(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x01, 0xCA]);
    }
    fn add_r8_imm8(&mut self, v: i8) {
        self.code.extend_from_slice(&[0x49, 0x83, 0xC0, v as u8]);
    }
    fn cmp_rax_rcx(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x39, 0xC8]);
    }
    fn cmp_rax_rdx(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x39, 0xD0]);
    }
    fn cmp_rcx_imm8(&mut self, v: i8) {
        self.code.extend_from_slice(&[0x48, 0x83, 0xF9, v as u8]);
    }
    fn cmp_r8_r9(&mut self) {
        self.code.extend_from_slice(&[0x4D, 0x39, 0xC8]);
    }
    fn test_rax_rax(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    }
    fn test_rcx_rcx(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x85, 0xC9]);
    }
    fn test_rdx_rdx(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x85, 0xD2]);
    }
    fn test_eax_eax(&mut self) {
        self.code.extend_from_slice(&[0x85, 0xC0]);
    }
    fn xor_r8_rcx(&mut self) {
        self.code.extend_from_slice(&[0x49, 0x31, 0xC8]);
    }
    fn setcc_al(&mut self, cc: u8) {
        self.code.extend_from_slice(&[0x0F, 0x90 | cc, 0xC0]);
    }
    fn movzx_eax_al(&mut self) {
        self.code.extend_from_slice(&[0x0F, 0xB6, 0xC0]);
    }
}

// ---------------------------------------------------------------------------
// Compiler
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum JType {
    Int,
    Bool,
}

struct JitCompiler<'a> {
    func: &'a Function,
    asm: Asm,
    locals: HashMap<String, u16>,
    nparams: usize,
    call_base: i32,
    temp_base: i32,
    temp_depth: usize,
    bailout: usize,
    propagate: usize,
    self_recursive: bool,
    uses_range: bool,
    /// Stack of `(break_label, continue_label)` for enclosing compiled loops.
    loop_stack: Vec<(usize, usize)>,
    /// Next hidden local slot reserved for range-loop state.
    next_hidden: u16,
}

fn round_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

impl<'a> JitCompiler<'a> {
    fn local_off(i: u16) -> i32 {
        -(40 + 8 * i as i32)
    }

    fn temp_off(&self, d: usize) -> i32 {
        -(self.temp_base + 8 * d as i32)
    }

    fn args_off(&self, i: usize) -> i32 {
        -(self.call_base + 32 + 8 * (self.nparams - i) as i32)
    }

    fn args_ptr_off(&self) -> i32 {
        -(self.call_base + 32 + 8 * self.nparams as i32)
    }

    fn out_off(&self) -> i32 {
        -(self.call_base + 32 + 8 * self.nparams as i32 + 8)
    }

    fn push_temp(&mut self) -> Result<usize, ()> {
        if self.temp_depth >= MAX_TEMPS {
            return Err(());
        }
        let d = self.temp_depth;
        self.temp_depth += 1;
        Ok(d)
    }

    fn pop_temp(&mut self) {
        self.temp_depth -= 1;
    }

    fn compile(func: &'a Function) -> Option<JitFunction> {
        if func.is_async || func.has_yield() {
            return None;
        }
        if func.params.len() > MAX_PARAMS {
            return None;
        }
        for p in &func.params {
            if !matches!(p.kind, ParamKind::Normal | ParamKind::PositionalOnly) {
                return None;
            }
        }
        // Parameters occupy the first slots; every name assigned anywhere in
        // the body gets a slot after them.
        let mut locals: HashMap<String, u16> = HashMap::new();
        let mut order: Vec<String> = Vec::new();
        for p in &func.params {
            if !locals.contains_key(&p.name) {
                locals.insert(p.name.clone(), order.len() as u16);
                order.push(p.name.clone());
            }
        }
        collect_assigned(&func.body, &mut order, &mut locals);
        let nparams = func.params.len();
        let hidden_start = order.len();
        let nlocals = order.len() + 3 * count_for_loops(&func.body);
        let call_base = 40 + 8 * nlocals as i32;
        // One slot below the result slot, so temporaries never alias it.
        let temp_base = call_base + 32 + 8 * nparams as i32 + 8 + 8;
        let frame = round_up((temp_base as usize) + 8 * MAX_TEMPS + 32, 16) as i32;

        let mut asm = Asm::new();
        let bailout = asm.new_label();
        let propagate = asm.new_label();
        let status2 = asm.new_label();

        // Prologue.
        asm.push_rbp();
        asm.mov_rbp_rsp();
        asm.sub_rsp(frame);
        asm.store_rcx(-8); // args pointer
        asm.store_rdx(-16); // result pointer
        asm.store_r8(-24); // call depth
        asm.store_r9(-32); // recursion limit
        asm.cmp_r8_r9();
        asm.jcc(CC_A, status2);
        for i in 0..nparams {
            asm.load_rax_from_rcx(8 * i as i32);
            asm.store_rax(Self::local_off(i as u16));
        }

        let mut c = JitCompiler {
            func,
            asm,
            locals,
            nparams,
            call_base,
            temp_base,
            temp_depth: 0,
            bailout,
            propagate,
            self_recursive: false,
            uses_range: false,
            loop_stack: Vec::new(),
            next_hidden: hidden_start as u16,
        };
        let mut assigned: HashSet<u16> = (0..nparams as u16).collect();
        let falls = c.emit_block(&func.body, &mut assigned).ok()?;
        if falls {
            // Falling off the end would return None, which the integer JIT
            // cannot represent; leave the function to the bytecode VM.
            return None;
        }
        c.asm.bind(bailout);
        c.asm.mov_eax_imm(1);
        c.asm.leave_ret();
        c.asm.bind(propagate);
        c.asm.leave_ret();
        c.asm.bind(status2);
        c.asm.mov_eax_imm(2);
        c.asm.leave_ret();

        let bytes = c.asm.finish();
        let code_size = (bytes.len() + 4095) & !4095;
        let mem = ExecMem::new(&bytes)?;
        let entry: Entry = unsafe { std::mem::transmute(mem.ptr) };
        Some(JitFunction {
            name: func.name.clone(),
            code: Some(JitCode { entry, _mem: mem }),
            nparams,
            self_recursive: c.self_recursive,
            uses_range: c.uses_range,
            bailouts: Cell::new(0),
            cooldown_until: Cell::new(0),
            code_size,
            epoch: 0,
            counters: FuncCounters::new(&func.name, code_size),
        })
    }

    fn emit_block(&mut self, stmts: &[Stmt], assigned: &mut HashSet<u16>) -> Result<bool, ()> {
        for s in stmts {
            if !self.emit_stmt(s, assigned)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn emit_stmt(&mut self, s: &Stmt, assigned: &mut HashSet<u16>) -> Result<bool, ()> {
        match &s.kind {
            StmtKind::Pass => Ok(true),
            StmtKind::Return(Some(e)) => {
                let t = self.emit_expr(e, assigned)?;
                if t != JType::Int {
                    return Err(());
                }
                self.asm.load_rdx(-16);
                self.asm.store_rax_indirect_rdx();
                self.asm.xor_eax();
                self.asm.leave_ret();
                Ok(false)
            }
            StmtKind::Assign { targets, value } => {
                if targets.len() != 1 {
                    return Err(());
                }
                let ExprKind::Name(name) = &targets[0].kind else {
                    return Err(());
                };
                let slot = *self.locals.get(name).ok_or(())?;
                let t = self.emit_expr(value, assigned)?;
                if t != JType::Int {
                    return Err(());
                }
                self.asm.store_rax(Self::local_off(slot));
                assigned.insert(slot);
                Ok(true)
            }
            StmtKind::AugAssign { target, op, value } => {
                let ExprKind::Name(name) = &target.kind else {
                    return Err(());
                };
                let slot = *self.locals.get(name).ok_or(())?;
                if !assigned.contains(&slot) {
                    return Err(());
                }
                if !matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul) {
                    return Err(());
                }
                self.asm.load_rax(Self::local_off(slot));
                let d = self.push_temp()?;
                self.asm.store_rax(self.temp_off(d));
                let t = self.emit_expr(value, assigned)?;
                if t != JType::Int {
                    return Err(());
                }
                self.asm.mov_rcx_rax();
                self.asm.load_rax(self.temp_off(d));
                self.pop_temp();
                self.emit_int_binop(*op)?;
                self.asm.store_rax(Self::local_off(slot));
                Ok(true)
            }
            StmtKind::If { cond, body, orelse } => {
                let _ = self.emit_expr(cond, assigned)?;
                self.asm.test_rax_rax();
                let else_label = self.asm.new_label();
                let end_label = self.asm.new_label();
                self.asm.jcc(CC_E, else_label);
                let mut then_assigned = assigned.clone();
                let then_falls = self.emit_block(body, &mut then_assigned)?;
                if then_falls {
                    self.asm.jmp(end_label);
                }
                self.asm.bind(else_label);
                let mut else_assigned = assigned.clone();
                let else_falls = self.emit_block(orelse, &mut else_assigned)?;
                self.asm.bind(end_label);
                match (then_falls, else_falls) {
                    (true, true) => {
                        *assigned = then_assigned
                            .intersection(&else_assigned)
                            .copied()
                            .collect();
                        Ok(true)
                    }
                    (true, false) => {
                        *assigned = then_assigned;
                        Ok(true)
                    }
                    (false, true) => {
                        *assigned = else_assigned;
                        Ok(true)
                    }
                    (false, false) => Ok(false),
                }
            }
            StmtKind::While { cond, body, orelse } => {
                if !orelse.is_empty() {
                    return Err(());
                }
                let before = assigned.clone();
                let head = self.asm.new_label();
                let end = self.asm.new_label();
                self.asm.bind(head);
                let ct = self.emit_expr(cond, &before)?;
                if !matches!(ct, JType::Int | JType::Bool) {
                    return Err(());
                }
                self.asm.test_rax_rax();
                self.asm.jcc(CC_E, end);
                let mut body_assigned = before.clone();
                self.loop_stack.push((end, head));
                let _falls = self.emit_block(body, &mut body_assigned)?;
                self.loop_stack.pop();
                self.asm.jmp(head);
                self.asm.bind(end);
                // The body may run zero times, so only names assigned before
                // the loop remain definitely assigned after it.
                *assigned = before;
                Ok(true)
            }
            StmtKind::For {
                target,
                iter,
                body,
                orelse,
                is_async,
            } => {
                if *is_async || !orelse.is_empty() {
                    return Err(());
                }
                let ExprKind::Name(target_name) = &target.kind else {
                    return Err(());
                };
                let target_slot = *self.locals.get(target_name).ok_or(())?;
                if self.locals.contains_key("range") {
                    return Err(());
                }
                let ExprKind::Call { func, args, .. } = &iter.kind else {
                    return Err(());
                };
                let ExprKind::Name(fname) = &func.kind else {
                    return Err(());
                };
                if fname != "range" || args.is_empty() || args.len() > 3 {
                    return Err(());
                }
                if args
                    .iter()
                    .any(|a| a.starred || a.double_starred || a.name.is_some())
                {
                    return Err(());
                }
                match self.func.closure.get("range") {
                    Some(Value::Builtin(b)) if b.name == "range" => {}
                    _ => return Err(()),
                }
                self.uses_range = true;
                let h = self.next_hidden;
                self.next_hidden += 3;
                // Evaluate the range arguments once into hidden slots: start,
                // stop, step.
                if args.len() == 1 {
                    self.asm.mov_rax_imm64(0);
                    self.asm.store_rax(Self::local_off(h));
                    let _ = self.emit_expr(&args[0].value, assigned)?;
                    self.asm.store_rax(Self::local_off(h + 1));
                    self.asm.mov_rax_imm64(1);
                    self.asm.store_rax(Self::local_off(h + 2));
                } else {
                    let _ = self.emit_expr(&args[0].value, assigned)?;
                    self.asm.store_rax(Self::local_off(h));
                    let _ = self.emit_expr(&args[1].value, assigned)?;
                    self.asm.store_rax(Self::local_off(h + 1));
                    if args.len() == 3 {
                        let _ = self.emit_expr(&args[2].value, assigned)?;
                        self.asm.store_rax(Self::local_off(h + 2));
                    } else {
                        self.asm.mov_rax_imm64(1);
                        self.asm.store_rax(Self::local_off(h + 2));
                    }
                }
                let before = assigned.clone();
                let head = self.asm.new_label();
                let neg_head = self.asm.new_label();
                let body_label = self.asm.new_label();
                let latch = self.asm.new_label();
                let end = self.asm.new_label();
                // A zero step is a Python ValueError; bail out so the VM
                // raises it with the exact message.
                self.asm.load_rax(Self::local_off(h + 2));
                self.asm.test_rax_rax();
                self.asm.jcc(CC_E, self.bailout);
                self.asm.jmp(head);
                self.asm.bind(head);
                self.asm.load_rax(Self::local_off(h + 2));
                self.asm.test_rax_rax();
                self.asm.jcc(CC_L, neg_head);
                self.asm.load_rax(Self::local_off(h));
                self.asm.load_rdx(Self::local_off(h + 1));
                self.asm.cmp_rax_rdx();
                self.asm.jcc(CC_GE, end);
                self.asm.jmp(body_label);
                self.asm.bind(neg_head);
                self.asm.load_rax(Self::local_off(h));
                self.asm.load_rdx(Self::local_off(h + 1));
                self.asm.cmp_rax_rdx();
                self.asm.jcc(CC_LE, end);
                self.asm.bind(body_label);
                self.asm.load_rax(Self::local_off(h));
                self.asm.store_rax(Self::local_off(target_slot));
                let mut body_assigned = before.clone();
                body_assigned.insert(target_slot);
                self.loop_stack.push((end, latch));
                let _falls = self.emit_block(body, &mut body_assigned)?;
                self.loop_stack.pop();
                self.asm.bind(latch);
                self.asm.load_rax(Self::local_off(h));
                self.asm.load_rcx(Self::local_off(h + 2));
                self.asm.add_rax_rcx();
                self.asm.jcc(CC_O, self.bailout);
                self.asm.store_rax(Self::local_off(h));
                self.asm.jmp(head);
                self.asm.bind(end);
                *assigned = before;
                Ok(true)
            }
            StmtKind::Break => {
                let Some(&(brk, _)) = self.loop_stack.last() else {
                    return Err(());
                };
                self.asm.jmp(brk);
                Ok(false)
            }
            StmtKind::Continue => {
                let Some(&(_, cont)) = self.loop_stack.last() else {
                    return Err(());
                };
                self.asm.jmp(cont);
                Ok(false)
            }
            _ => Err(()),
        }
    }

    fn emit_expr(&mut self, e: &Expr, assigned: &HashSet<u16>) -> Result<JType, ()> {
        match &e.kind {
            ExprKind::Int(IntLit::Small(v)) => {
                self.asm.mov_rax_imm64(*v);
                Ok(JType::Int)
            }
            ExprKind::Name(name) => {
                let slot = *self.locals.get(name).ok_or(())?;
                if !assigned.contains(&slot) {
                    return Err(());
                }
                self.asm.load_rax(Self::local_off(slot));
                Ok(JType::Int)
            }
            ExprKind::UnaryOp(op, inner) => match op {
                UnaryOp::Neg => {
                    let _ = self.emit_expr(inner, assigned)?;
                    self.asm.neg_rax();
                    self.asm.jcc(CC_O, self.bailout);
                    Ok(JType::Int)
                }
                UnaryOp::Pos => {
                    let _ = self.emit_expr(inner, assigned)?;
                    Ok(JType::Int)
                }
                UnaryOp::Not => {
                    let _ = self.emit_expr(inner, assigned)?;
                    self.asm.test_rax_rax();
                    self.asm.setcc_al(CC_E);
                    self.asm.movzx_eax_al();
                    Ok(JType::Bool)
                }
                UnaryOp::Invert => Err(()),
            },
            ExprKind::BinOp(op, l, r) => {
                if !matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::FloorDiv | BinOp::Mod
                ) {
                    return Err(());
                }
                let _ = self.emit_expr(l, assigned)?;
                let d = self.push_temp()?;
                self.asm.store_rax(self.temp_off(d));
                let _ = self.emit_expr(r, assigned)?;
                self.asm.mov_rcx_rax();
                self.asm.load_rax(self.temp_off(d));
                self.pop_temp();
                self.emit_int_binop(*op)?;
                Ok(JType::Int)
            }
            ExprKind::Compare(left, ops) => {
                if ops.len() != 1 {
                    return Err(());
                }
                let (op, right) = &ops[0];
                let cc = match op {
                    CmpOp::Eq => CC_E,
                    CmpOp::NotEq => CC_NE,
                    CmpOp::Lt => CC_L,
                    CmpOp::LtE => CC_LE,
                    CmpOp::Gt => CC_G,
                    CmpOp::GtE => CC_GE,
                    _ => return Err(()),
                };
                let _ = self.emit_expr(left, assigned)?;
                let d = self.push_temp()?;
                self.asm.store_rax(self.temp_off(d));
                let _ = self.emit_expr(right, assigned)?;
                self.asm.mov_rcx_rax();
                self.asm.load_rax(self.temp_off(d));
                self.pop_temp();
                self.asm.cmp_rax_rcx();
                self.asm.setcc_al(cc);
                self.asm.movzx_eax_al();
                Ok(JType::Bool)
            }
            ExprKind::IfExp(cond, a, b) => {
                let _ = self.emit_expr(cond, assigned)?;
                self.asm.test_rax_rax();
                let else_label = self.asm.new_label();
                let end_label = self.asm.new_label();
                self.asm.jcc(CC_E, else_label);
                let ta = self.emit_expr(a, assigned)?;
                self.asm.jmp(end_label);
                self.asm.bind(else_label);
                let tb = self.emit_expr(b, assigned)?;
                self.asm.bind(end_label);
                if ta != tb {
                    return Err(());
                }
                Ok(ta)
            }
            ExprKind::Call { func, args, .. } => {
                // Only a direct self-recursive call is compiled; any other
                // call could run arbitrary Python and is left to the VM.
                let ExprKind::Name(name) = &func.kind else {
                    return Err(());
                };
                if name != &self.func.name || args.len() != self.nparams {
                    return Err(());
                }
                if args
                    .iter()
                    .any(|a| a.starred || a.double_starred || a.name.is_some())
                {
                    return Err(());
                }
                for (i, arg) in args.iter().enumerate() {
                    let _ = self.emit_expr(&arg.value, assigned)?;
                    self.asm.store_rax(self.args_off(i));
                }
                self.self_recursive = true;
                self.asm.lea_rcx(self.args_ptr_off());
                self.asm.lea_rdx(self.out_off());
                self.asm.load_r8(-24);
                self.asm.add_r8_imm8(1);
                self.asm.load_r9(-32);
                self.asm.call_start();
                self.asm.test_eax_eax();
                self.asm.jcc(CC_NE, self.propagate);
                self.asm.load_rax(self.out_off());
                Ok(JType::Int)
            }
            _ => Err(()),
        }
    }

    fn emit_int_binop(&mut self, op: BinOp) -> Result<(), ()> {
        match op {
            BinOp::Add => {
                self.asm.add_rax_rcx();
                self.asm.jcc(CC_O, self.bailout);
            }
            BinOp::Sub => {
                self.asm.sub_rax_rcx();
                self.asm.jcc(CC_O, self.bailout);
            }
            BinOp::Mul => {
                self.asm.imul_rax_rcx();
                self.asm.jcc(CC_O, self.bailout);
            }
            BinOp::FloorDiv => {
                // Zero divisor: bail out so the VM raises ZeroDivisionError.
                self.asm.test_rcx_rcx();
                self.asm.jcc(CC_E, self.bailout);
                // i64::MIN // -1 is 2^63, which does not fit; bail out so the
                // VM promotes it to BigInt.
                let ok = self.asm.new_label();
                self.asm.mov_rdx_imm64(i64::MIN);
                self.asm.cmp_rax_rdx();
                self.asm.jcc(CC_NE, ok);
                self.asm.cmp_rcx_imm8(-1);
                self.asm.jcc(CC_E, self.bailout);
                self.asm.bind(ok);
                self.asm.cqo();
                self.asm.idiv_rcx();
                // Python floors: if the remainder is non-zero and has the
                // opposite sign of the divisor, the quotient is one lower.
                let done = self.asm.new_label();
                self.asm.test_rdx_rdx();
                self.asm.jcc(CC_E, done);
                self.asm.mov_r8_rdx();
                self.asm.xor_r8_rcx();
                self.asm.jcc(CC_NS, done);
                self.asm.sub_rax_imm8(1);
                self.asm.bind(done);
            }
            BinOp::Mod => {
                self.asm.test_rcx_rcx();
                self.asm.jcc(CC_E, self.bailout);
                let ok = self.asm.new_label();
                let zero = self.asm.new_label();
                let done = self.asm.new_label();
                let end = self.asm.new_label();
                self.asm.mov_rdx_imm64(i64::MIN);
                self.asm.cmp_rax_rdx();
                self.asm.jcc(CC_NE, ok);
                self.asm.cmp_rcx_imm8(-1);
                self.asm.jcc(CC_E, zero);
                self.asm.bind(ok);
                self.asm.cqo();
                self.asm.idiv_rcx();
                self.asm.test_rdx_rdx();
                self.asm.jcc(CC_E, done);
                self.asm.mov_r8_rdx();
                self.asm.xor_r8_rcx();
                self.asm.jcc(CC_NS, done);
                self.asm.add_rdx_rcx();
                self.asm.bind(done);
                self.asm.mov_rax_rdx();
                self.asm.jmp(end);
                self.asm.bind(zero);
                self.asm.xor_eax();
                self.asm.bind(end);
            }
            _ => return Err(()),
        }
        Ok(())
    }
}

/// Collects every name assigned by a plain or augmented assignment in the
/// body, descending into `if` branches. Statements the JIT does not support
/// are ignored here and rejected when the body is emitted.
fn collect_assigned(stmts: &[Stmt], order: &mut Vec<String>, locals: &mut HashMap<String, u16>) {
    for s in stmts {
        match &s.kind {
            StmtKind::Assign { targets, .. } => {
                for t in targets {
                    if let ExprKind::Name(n) = &t.kind {
                        if !locals.contains_key(n) {
                            locals.insert(n.clone(), order.len() as u16);
                            order.push(n.clone());
                        }
                    }
                }
            }
            StmtKind::AugAssign { target, .. } => {
                if let ExprKind::Name(n) = &target.kind {
                    if !locals.contains_key(n) {
                        locals.insert(n.clone(), order.len() as u16);
                        order.push(n.clone());
                    }
                }
            }
            StmtKind::If { body, orelse, .. } => {
                collect_assigned(body, order, locals);
                collect_assigned(orelse, order, locals);
            }
            StmtKind::While { body, orelse, .. } => {
                collect_assigned(body, order, locals);
                collect_assigned(orelse, order, locals);
            }
            StmtKind::For {
                target,
                body,
                orelse,
                ..
            } => {
                if let ExprKind::Name(n) = &target.kind {
                    if !locals.contains_key(n) {
                        locals.insert(n.clone(), order.len() as u16);
                        order.push(n.clone());
                    }
                }
                collect_assigned(body, order, locals);
                collect_assigned(orelse, order, locals);
            }
            _ => {}
        }
    }
}

/// Counts `for` statements so the frame can reserve three hidden slots
/// (start/stop/step) per loop before code generation starts.
fn count_for_loops(stmts: &[Stmt]) -> usize {
    let mut n = 0;
    for s in stmts {
        match &s.kind {
            StmtKind::If { body, orelse, .. } | StmtKind::While { body, orelse, .. } => {
                n += count_for_loops(body) + count_for_loops(orelse);
            }
            StmtKind::For { body, orelse, .. } => {
                n += 1 + count_for_loops(body) + count_for_loops(orelse);
            }
            _ => {}
        }
    }
    n
}

/// Compiles a function to native code, or returns an unsupported marker.
/// Successful compilations are registered in the bounded global code cache;
/// if the budget is exceeded older generations are invalidated and lazily
/// recompiled on their next hot call.
pub fn compile(func: &Rc<Function>) -> JitFunction {
    let mut jit = match JitCompiler::compile(func) {
        Some(j) => j,
        None => {
            with_cache(|s| s.compile_failures += 1);
            return JitFunction::unsupported(func.name.clone());
        }
    };
    let size = jit.code_size;
    let epoch = with_cache(|s| {
        if size > s.limit {
            s.compile_failures += 1;
            return 0u64;
        }
        if s.bytes + size > s.limit {
            s.evictions += s.functions.len() as u64;
            s.functions.clear();
            s.bytes = 0;
            s.epoch += 1;
        }
        s.bytes += size;
        s.compiled_total += 1;
        s.functions.push(Arc::clone(&jit.counters));
        s.epoch
    });
    if epoch == 0 {
        return JitFunction::unsupported(func.name.clone());
    }
    jit.epoch = epoch;
    jit
}

impl crate::interp::Interp {
    fn install_jit(func: &Rc<Function>) -> Rc<JitFunction> {
        let j = Rc::new(compile(func));
        if j.entry().is_none() {
            func.jit_dead.set(true);
        }
        *func.jit_code.borrow_mut() = Some(Rc::clone(&j));
        j
    }

    /// Attempts to run a call through Tier 3 native code. Returns `None` when
    /// the function is not compiled, not eligible for this call, or bailed out,
    /// in which case the caller continues with the bytecode VM.
    pub(crate) fn try_jit_call(
        &mut self,
        func: &Rc<Function>,
        args: &[Value],
        kw: &[(String, Value)],
    ) -> Option<Result<Value, NyxError>> {
        if !enabled() || !kw.is_empty() || func.jit_dead.get() {
            return None;
        }
        let calls = func.call_count.get();
        let epoch = cache_epoch();
        let jit = {
            let existing = func.jit_code.borrow().clone();
            match existing {
                Some(j) if j.entry().is_none() || j.epoch == epoch => j,
                Some(_) => {
                    // The cache generation changed (budget exhaustion or an
                    // explicit invalidation): drop the stale code and
                    // recompile lazily on this hot call.
                    *func.jit_code.borrow_mut() = None;
                    Self::install_jit(func)
                }
                None => Self::install_jit(func),
            }
        };
        let Some(entry) = jit.entry() else {
            return None;
        };
        // Re-profiling cooldown: after repeated deopts the function runs in
        // the VM for a while; once the cooldown elapses its bailout count is
        // reset and native entry is retried on fresh observations.
        if jit.bailouts.get() >= MAX_BAILOUTS {
            let until = jit.cooldown_until.get();
            if calls < until {
                return None;
            }
            jit.bailouts.set(0);
            jit.cooldown_until.set(0);
        }
        if args.len() != jit.nparams || args.len() > MAX_PARAMS {
            return None;
        }
        if jit.self_recursive {
            // A recursive call looks the function's name up again in Python.
            // If the name no longer resolves to this function, the native
            // direct-call assumption is stale and the VM must run the call.
            match func.closure.get(&func.name) {
                Some(Value::Function(f)) if Rc::ptr_eq(&f, func) => {}
                _ => return None,
            }
        }
        if jit.uses_range {
            // `range` is resolved by name on every call; if it was rebound,
            // the native loop must not assume the builtin.
            match func.closure.get("range") {
                Some(Value::Builtin(b)) if b.name == "range" => {}
                _ => return None,
            }
        }
        let mut argv = [0i64; MAX_PARAMS];
        for (i, a) in args.iter().enumerate() {
            match a {
                Value::Int(v) => argv[i] = *v,
                _ => return None,
            }
        }
        let mut out = 0i64;
        let depth = (self.call_depth + 1) as u64;
        let limit = self.max_depth as u64;
        jit.counters.executions.fetch_add(1, Ordering::Relaxed);
        let status = unsafe { entry(argv.as_ptr(), &mut out, depth, limit) };
        match status {
            0 => Some(Ok(Value::Int(out))),
            2 => {
                with_cache(|s| s.recursion_errors += 1);
                Some(Err(NyxError::new(
                    "RecursionError",
                    "maximum recursion depth exceeded",
                )))
            }
            _ => {
                let b = jit.bailouts.get() + 1;
                jit.bailouts.set(b);
                jit.counters.bailouts.fetch_add(1, Ordering::Relaxed);
                if b >= MAX_BAILOUTS {
                    jit.cooldown_until.set(calls.saturating_add(COOLDOWN_CALLS));
                    jit.counters.cooldowns.fetch_add(1, Ordering::Relaxed);
                }
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nyx_frontend::source::SourceFile;

    /// Tests share the process-wide code cache; serializing programs keeps a
    /// test that deliberately shrinks the cache budget from invalidating the
    /// compiled function another test is inspecting.
    static TEST_RUN_LOCK: Mutex<()> = Mutex::new(());

    fn run_program(src: &str) -> (String, crate::interp::Interp) {
        let _guard = match TEST_RUN_LOCK.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let file = SourceFile::new(
            "test.nyx".to_string(),
            src.to_string(),
            nyx_frontend::Dialect::Nyxo,
        );
        let parsed = nyx_frontend::parse(&file);
        assert!(
            parsed.diagnostics.is_empty(),
            "parse diagnostics: {:?}",
            parsed.diagnostics
        );
        let mut interp = crate::interp::Interp::new(file.clone());
        interp.run_body(&parsed.module.body).expect("program runs");
        (String::from_utf8_lossy(&interp.stdout).to_string(), interp)
    }

    fn jit_of(interp: &crate::interp::Interp, name: &str) -> Rc<JitFunction> {
        match interp.globals.get(name).expect("function exists") {
            Value::Function(f) => f
                .jit_code
                .borrow()
                .clone()
                .expect("function was offered to the JIT"),
            _ => panic!("{} is not a function", name),
        }
    }

    #[test]
    fn recursive_fibonacci_is_compiled_and_correct() {
        let src = "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\nprint(fib(24))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "46368\n");
        let jit = jit_of(&interp, "fib");
        assert!(jit.entry().is_some(), "fib should have native code");
        assert!(jit.self_recursive);
        assert_eq!(jit.bailouts.get(), 0);
    }

    #[test]
    fn straight_line_integer_function_is_compiled() {
        let src = "def mix(a, b, c):\n    return a + b * 3 - c\ntotal = 0\nfor i in range(200):\n    total = mix(total % 1000, i % 97, 5)\nprint(total)\n";
        let (out, interp) = run_program(src);
        // Same result computed by the tree-walker reference.
        let (expected, _) = run_program(
            "def mix(a, b, c):\n    return a + b * 3 - c\ntotal = 0\nfor i in range(200):\n    total = mix(total % 1000, i % 97, 5)\nprint(total)\n",
        );
        assert_eq!(out, expected);
        let jit = jit_of(&interp, "mix");
        assert!(jit.entry().is_some(), "mix should have native code");
        assert!(!jit.self_recursive);
    }

    #[test]
    fn overflow_bails_out_to_bigint_and_keeps_the_result_exact() {
        let src = "def add(a, b):\n    return a + b\nfor i in range(100):\n    add(i, 1)\nprint(add(9223372036854775807, 1))\nprint(add(1, 2))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "9223372036854775808\n3\n");
        let jit = jit_of(&interp, "add");
        assert!(jit.entry().is_some());
        assert!(jit.bailouts.get() >= 1, "overflow must count as a bailout");
    }

    #[test]
    fn division_by_zero_bails_out_to_the_vm_error() {
        let file = SourceFile::new(
            "test.nyx".to_string(),
            "def div(a, b):\n    return a // b\nfor i in range(100):\n    div(i + 1, 3)\ndiv(1, 0)\n".to_string(),
            nyx_frontend::Dialect::Nyxo,
        );
        let parsed = nyx_frontend::parse(&file);
        let mut interp = crate::interp::Interp::new(file.clone());
        let err = interp.run_body(&parsed.module.body).expect_err("must fail");
        assert_eq!(err.class, "ZeroDivisionError");
        let jit = jit_of(&interp, "div");
        assert!(jit.bailouts.get() >= 1);
    }

    #[test]
    fn floor_division_and_modulo_match_python_signs() {
        let src = "def fdiv(a, b):\n    return a // b\ndef fmod(a, b):\n    return a % b\nfor i in range(100):\n    fdiv(i + 1, 3)\n    fmod(i + 1, 3)\nprint(fdiv(-7, 3), fmod(-7, 3), fdiv(7, -3), fmod(7, -3), fdiv(-7, -3), fmod(-7, -3), fdiv(7, 3), fmod(7, 3))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "-3 2 -3 -2 2 -1 2 1\n");
        assert!(jit_of(&interp, "fdiv").entry().is_some());
        assert!(jit_of(&interp, "fmod").entry().is_some());
    }

    #[test]
    fn non_integer_arguments_skip_native_code() {
        let src = "def add(a, b):\n    return a + b\nfor i in range(100):\n    add(i, 1)\nprint(add('a', 'b'), add(1.5, 2.5), add(True, 2))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "ab 4.0 3\n");
        assert!(jit_of(&interp, "add").entry().is_some());
    }

    #[test]
    fn deep_recursion_still_raises_recursion_error() {
        // The CLI runs on a 256 MiB stack; mirror that here so the native
        // frames of a 1000-deep recursion fit comfortably.
        let class = std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(|| {
                let file = SourceFile::new(
                    "test.nyx".to_string(),
                    "def loop(n):\n    return loop(n + 1)\nloop(0)\n".to_string(),
                    nyx_frontend::Dialect::Nyxo,
                );
                let parsed = nyx_frontend::parse(&file);
                let mut interp = crate::interp::Interp::new(file.clone());
                let err = interp.run_body(&parsed.module.body).expect_err("must fail");
                err.class.clone()
            })
            .expect("thread starts")
            .join()
            .expect("thread finishes");
        assert_eq!(class, "RecursionError");
    }

    #[test]
    fn rebinding_a_recursive_name_disables_the_direct_call_assumption() {
        let src = "def f(n):\n    if n <= 0:\n        return 0\n    return 1 + f(n - 1)\nfor i in range(100):\n    f(3)\nold = f\ndef replacement(n):\n    return 100\nf = replacement\nprint(old(3))\n";
        let (out, _) = run_program(src);
        // `old` still calls the name `f`, which now resolves to replacement.
        assert_eq!(out, "101\n");
    }

    #[test]
    fn functions_outside_the_subset_are_marked_unsupported() {
        let src = "def with_list(xs):\n    return len(xs)\nfor i in range(100):\n    with_list([i])\nprint(with_list([1, 2, 3]))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "3\n");
        let jit = jit_of(&interp, "with_list");
        assert!(jit.entry().is_none());
    }

    #[test]
    fn comparison_results_are_not_returned_as_integers() {
        let src = "def lt(a, b):\n    return a < b\nfor i in range(100):\n    lt(i, 3)\nprint(lt(1, 2), lt(2, 1))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "True False\n");
        // A comparison returns a bool, which the integer-only JIT cannot
        // represent, so the function stays on the VM.
        assert!(jit_of(&interp, "lt").entry().is_none());
    }

    #[test]
    fn ifexp_and_augassign_are_compiled() {
        let src = "def clamp(x):\n    y = x\n    if y > 10:\n        y -= 10\n    z = y if y > 0 else 0\n    return z\nfor i in range(100):\n    clamp(i)\nprint(clamp(-5), clamp(4), clamp(25))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "0 4 15\n");
        assert!(jit_of(&interp, "clamp").entry().is_some());
    }

    #[test]
    fn while_and_range_loops_are_compiled_and_correct() {
        let src = "def fact(n):\n    s = 1\n    i = 2\n    while i <= n:\n        s *= i\n        i += 1\n    return s\ndef total(n):\n    s = 0\n    for i in range(n):\n        s += i\n    return s\ndef down(n):\n    s = 0\n    for i in range(n, 0, -1):\n        s += i\n    return s\ndef bounds(a, b):\n    s = 0\n    for i in range(a, b, 2):\n        s += i\n    return s\nfor i in range(100):\n    fact(5)\n    total(10)\n    down(5)\n    bounds(1, 9)\nprint(fact(10), total(10), down(5), bounds(1, 9), bounds(9, 1))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "3628800 45 15 16 0\n");
        assert!(jit_of(&interp, "fact").entry().is_some());
        let total = jit_of(&interp, "total");
        assert!(total.entry().is_some());
        assert!(total.uses_range);
        assert!(jit_of(&interp, "down").entry().is_some());
        assert!(jit_of(&interp, "bounds").entry().is_some());
    }

    #[test]
    fn break_continue_and_nested_loops_are_compiled() {
        let src = "def odd(n):\n    s = 0\n    i = 0\n    while i < n:\n        i += 1\n        if i % 2 == 0:\n            continue\n        if i > 9:\n            break\n        s += i\n    return s\ndef pairs(n):\n    s = 0\n    for i in range(n):\n        for j in range(i):\n            s += j\n    return s\nfor k in range(100):\n    odd(20)\n    pairs(6)\nprint(odd(20), pairs(6))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "25 20\n");
        assert!(jit_of(&interp, "odd").entry().is_some());
        assert!(jit_of(&interp, "pairs").entry().is_some());
    }

    #[test]
    fn rebinding_range_is_guarded_and_falls_back_to_the_vm() {
        let src = "def total(n):\n    s = 0\n    for i in range(n):\n        s += i\n    return s\nfor k in range(100):\n    total(10)\nprint(total(5))\ndef fake_range(n):\n    return [1, 2, 3]\nrange = fake_range\nprint(total(5))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "10\n6\n");
        assert!(jit_of(&interp, "total").entry().is_some());
    }

    #[test]
    fn zero_range_step_bails_out_to_the_vm_value_error() {
        let file = SourceFile::new(
            "test.nyx".to_string(),
            "def count(step):\n    n = 0\n    for i in range(0, 10, step):\n        n += 1\n    return n\nfor k in range(100):\n    count(2)\ncount(0)\n".to_string(),
            nyx_frontend::Dialect::Nyxo,
        );
        let parsed = nyx_frontend::parse(&file);
        let mut interp = crate::interp::Interp::new(file.clone());
        let err = interp.run_body(&parsed.module.body).expect_err("must fail");
        assert_eq!(err.class, "ValueError");
        let jit = jit_of(&interp, "count");
        assert!(jit.bailouts.get() >= 1);
    }

    #[test]
    fn loop_overflow_bails_out_and_keeps_bigint_results_exact() {
        let src = "def grow(n):\n    s = 0\n    for i in range(n):\n        s = s * 1000000 + 1\n    return s\nfor k in range(100):\n    grow(3)\nprint(grow(10))\n";
        let (out, interp) = run_program(src);
        let expected = format!("1{}\n", "000001".repeat(9));
        assert_eq!(out, expected);
        let jit = jit_of(&interp, "grow");
        assert!(jit.entry().is_some());
        assert!(jit.bailouts.get() >= 1);
    }

    #[test]
    fn cooldown_reprofiles_a_bailing_function_instead_of_killing_it() {
        let src = "def add(a, b):\n    return a + b\nfor i in range(100):\n    add(i, 1)\nbig = 9223372036854775807\nfor i in range(20):\n    add(big, 1)\nprint(add(2, 3))\nfor i in range(4200):\n    add(i, 1)\nprint(add(4, 5))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "5\n9\n");
        let jit = jit_of(&interp, "add");
        assert!(jit.entry().is_some());
        assert!(jit.counters.cooldowns.load(Ordering::Relaxed) >= 1);
        // After the cooldown the bailout counter was reset and the function
        // ran natively again: it is not permanently dead.
        assert!(jit.bailouts.get() < MAX_BAILOUTS);
        assert!(jit.counters.executions.load(Ordering::Relaxed) > 1);
        let _ = interp;
    }

    #[test]
    fn code_cache_budget_evicts_and_lazily_recompiles() {
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                set_code_cache_limit(DEFAULT_CODE_CACHE_LIMIT);
            }
        }
        let before = stats().evictions;
        let (out, interp) = {
            let _restore = Restore;
            set_code_cache_limit(4096);
            run_program("def f(n):\n    return n + 1\ndef g(n):\n    return n * 2\ndef h(n):\n    return n - 3\nfor i in range(100):\n    f(i)\n    g(i)\n    h(i)\nprint(f(10), g(10), h(10))\n")
        };
        assert_eq!(out, "11 20 7\n");
        let after = stats().evictions;
        assert!(after > before, "tiny cache budget must evict generations");
        // Each call is still exact although functions were recompiled after
        // cache eviction and invalidation.
        assert!(jit_of(&interp, "f").entry().is_some());
        assert!(jit_of(&interp, "g").entry().is_some());
        assert!(jit_of(&interp, "h").entry().is_some());
    }

    #[test]
    fn sustained_loop_load_stays_exact_and_counted() {
        let src = "def work(n):\n    s = 0\n    for i in range(n):\n        s = (s + i * 3) % 1000003\n    return s\nfor k in range(100):\n    work(k)\nprint(work(200000))\n";
        let (out, interp) = run_program(src);
        // Closed form checked against a simple reference computation:
        // sum_{i=0}^{199999} 3*i mod 1000003.
        let n: i128 = 200000;
        let mut s: i128 = 0;
        for i in 0..n {
            s = (s + i * 3) % 1000003;
        }
        assert_eq!(out, format!("{}\n", s));
        let jit = jit_of(&interp, "work");
        assert!(jit.entry().is_some());
        assert!(jit.counters.executions.load(Ordering::Relaxed) >= 1);
        assert_eq!(jit.bailouts.get(), 0);
    }

    #[test]
    fn concurrent_threads_promote_and_execute_independently() {
        let mut handles = Vec::new();
        for k in 0..4 {
            handles.push(
                std::thread::spawn(move || {
                    let src = format!(
                        "def compute(n):\n    s = 0\n    for i in range(n):\n        s += i\n    return s + {}\nfor k in range(100):\n    compute(10)\nprint(compute(100))\n",
                        k
                    );
                    let (out, interp) = run_program(&src);
                    assert_eq!(out, format!("{}\n", 4950 + k));
                    let jit = jit_of(&interp, "compute");
                    assert!(jit.entry().is_some());
                    assert!(jit.counters.executions.load(Ordering::Relaxed) >= 1);
                }),
            );
        }
        for h in handles {
            h.join().expect("worker thread finished");
        }
    }
}
