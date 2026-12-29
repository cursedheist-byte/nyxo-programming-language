//! Tier 1: bytecode compiler, verifier and stack VM.
//!
//! The tree-walking evaluator in `interp.rs` is the reference semantics (Tier
//! 0). This module compiles the same AST into a compact stack bytecode that is
//! verified before it runs and then executed by a tight dispatch loop.
//!
//! Two compilation modes exist:
//!
//! * **Slot mode** — used for ordinary functions whose whole body is
//!   expressible in bytecode. Parameters and locals live in a flat `Vec` of
//!   slots, no `Env` is allocated per call, and no AST fallback is allowed. A
//!   function that uses closures, generators, `try`, comprehensions and the
//!   like is simply not eligible and falls back to env mode.
//! * **Env mode** — used for module bodies and for functions with constructs
//!   the compiler does not lower. Names resolve through the frame's `Env`, and
//!   any statement or expression outside the compiled subset is executed by the
//!   tree-walker through `ExecStmt`/`EvalExpr`, so semantics are identical.
//!
//! Tier 2 specialization lives in the dispatch loop: a generic `Binary` or
//! `Compare` site that keeps seeing machine-word integers is patched in place
//! to `BinaryInt`/`CompareInt`, which guard their operand types and deoptimize
//! back to the generic instruction when a guard fails (non-int operand or
//! overflow into BigInt).

use std::cell::{Cell, UnsafeCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};

use nyx_frontend::ast::*;
use nyx_frontend::source::Span;

use crate::interp::{Control, Interp};
use crate::value::*;

/// Number of consecutive integer-specializable executions before a generic
/// `Binary`/`Compare` site is patched to its Tier 2 form.
const SPEC_THRESHOLD: u16 = 8;

static VM_ENABLED: AtomicBool = AtomicBool::new(true);
static SPEC_ENABLED: AtomicBool = AtomicBool::new(true);

/// Whether Tier 1 bytecode execution is active.
pub fn enabled() -> bool {
    VM_ENABLED.load(Ordering::Relaxed)
}

/// Turns Tier 1 bytecode execution on or off (used by `--tier`).
pub fn set_enabled(on: bool) {
    VM_ENABLED.store(on, Ordering::Relaxed);
}

/// Whether Tier 2 in-place specialization is active.
pub fn specialization_enabled() -> bool {
    SPEC_ENABLED.load(Ordering::Relaxed)
}

/// Turns Tier 2 specialization on or off (used by `--tier`).
pub fn set_specialization_enabled(on: bool) {
    SPEC_ENABLED.store(on, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instr {
    /// Push `constants[i]`.
    Const(u32),
    /// Push a small integer literal inline.
    Int(i32),
    None,
    True,
    False,
    Pop,
    Dup,
    /// Push `env.get(names[i])`, raising `NameError` when absent.
    LoadName(u32),
    /// Pop a value and store it through `env.set(names[i], v)`.
    StoreName(u32),
    /// Push `slots[i]` (slot mode).
    LoadSlot(u16),
    /// Pop a value into `slots[i]` (slot mode).
    StoreSlot(u16),
    /// Push a `global`-declared name from the module scope (slot mode).
    LoadGlobal(u32),
    /// Pop a value into a `global`-declared name (slot mode).
    StoreGlobal(u32),
    /// Peek at the iterable on top of the stack and push whether it is a
    /// machine-word `range` (whose iteration can never run user code).
    IsRange,
    /// Guarded slot preload used by promoted top-level loops: copy
    /// `env.get(names[name])` into `slots[slot]` and push whether the value is
    /// absent or a plain scalar that no operator can dispatch user code on.
    PreloadSlot(u32, u16),
    /// Write `slots[slot]` back to `env.set(names[name], v)` and clear the
    /// slot. A slot that was never bound leaves the environment unchanged.
    FlushSlot(u16, u32),
    Binary(BinOp),
    /// Tier 2 specialized integer binary op with a guard and deopt.
    BinaryInt(BinOp),
    /// In-place binary op (`aug_binop`), used by `x += y`.
    AugBinary(BinOp),
    Unary(UnaryOp),
    Compare(CmpOp),
    /// Tier 2 specialized integer comparison with a guard and deopt.
    CompareInt(CmpOp),
    /// Chained comparison step: pop `r`, `l`; if `l op r` is false push
    /// `False` and jump, otherwise push `r` and fall through.
    CompareJumpIfFalse(CmpOp, u32),
    Jump(u32),
    JumpIfFalse(u32),
    JumpIfTrue(u32),
    JumpIfFalseOrPop(u32),
    JumpIfTrueOrPop(u32),
    BuildList(u32),
    BuildTuple(u32),
    BuildSet(u32),
    /// Pops `2 * n` values (key, value pairs) and builds a dict.
    BuildDict(u32),
    /// Pops the present slice bounds (bit 0 lower, bit 1 upper, bit 2 step)
    /// and the object, then pushes `slice_value(...)`.
    SliceSubscript(u8),
    Subscript,
    StoreSubscript,
    LoadAttr(u32),
    StoreAttr(u32),
    Call(u16),
    CallMethod(u32, u16),
    /// Pop an iterable and push an iterator onto the iterator stack.
    GetIter,
    /// Advance the innermost iterator: push the next item, or pop the
    /// iterator and jump to the target when exhausted.
    ForNext(u32),
    PopIter,
    Return,
    /// Execute an AST statement through the tree-walker (env mode only).
    ExecStmt(u32),
    /// Evaluate an AST expression through the tree-walker (env mode only).
    EvalExpr(u32),
}

/// Where a `break`/`continue` returned by a fallback statement jumps.
#[derive(Clone, Copy, Debug)]
pub struct LoopTargets {
    pub break_pc: u32,
    pub continue_pc: u32,
    pub pop_iter: bool,
}

impl Default for LoopTargets {
    fn default() -> Self {
        LoopTargets {
            break_pc: u32::MAX,
            continue_pc: u32::MAX,
            pop_iter: false,
        }
    }
}

/// A verified unit of bytecode: a function body or a module body.
pub struct Chunk {
    /// Instruction stream. Interior mutability lets the dispatch loop patch
    /// generic ops into their Tier 2 specialized forms in place.
    instrs: UnsafeCell<Vec<Instr>>,
    pub constants: Vec<Value>,
    pub names: Vec<String>,
    /// Source span of every instruction, for tracebacks.
    pub spans: Vec<Span>,
    /// AST statements referenced by `ExecStmt`.
    pub stmts: Vec<Stmt>,
    /// AST expressions referenced by `EvalExpr`.
    pub exprs: Vec<Expr>,
    /// Per-instruction specialization feedback counter.
    pub feedback: Vec<Cell<u16>>,
    /// Loop targets for `ExecStmt` instructions that can return `break` or
    /// `continue`.
    pub fallback_loops: Vec<LoopTargets>,
    pub num_slots: u16,
    pub slot_mode: bool,
    pub param_count: u16,
    /// Slot index to source name, for `UnboundLocal`-style diagnostics.
    pub local_names: Vec<String>,
    pub uses_globals: bool,
    pub name: String,
}

impl Chunk {
    /// Reads one instruction. The returned `Instr` is a copy; no reference
    /// into the instruction vector escapes.
    #[inline(always)]
    pub fn instr(&self, ip: usize) -> Instr {
        // SAFETY: `Chunk` is only reachable through `Rc` (single-threaded),
        // and the copy completes before any potential patch.
        unsafe {
            let vec = &*self.instrs.get();
            *vec.get_unchecked(ip)
        }
    }

    /// Replaces one instruction in place (Tier 2 specialization).
    #[inline(always)]
    pub fn patch(&self, ip: usize, instr: Instr) {
        // SAFETY: called only at instruction boundaries in the dispatch loop,
        // where no reference into the vector is alive.
        unsafe {
            let vec = &mut *self.instrs.get();
            *vec.get_unchecked_mut(ip) = instr;
        }
    }

    pub fn len(&self) -> usize {
        // SAFETY: single-threaded access, no reference escapes.
        unsafe { (*self.instrs.get()).len() }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A copy of the instruction stream, for the verifier and tests.
    pub fn instrs_snapshot(&self) -> Vec<Instr> {
        // SAFETY: single-threaded access, no reference escapes.
        unsafe { (*self.instrs.get()).clone() }
    }
}

impl std::fmt::Debug for Chunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Chunk")
            .field("name", &self.name)
            .field("slot_mode", &self.slot_mode)
            .field("num_slots", &self.num_slots)
            .field("len", &self.len())
            .finish()
    }
}

/// One live iterator on the VM's iterator stack.
pub(crate) enum IterState {
    Range {
        next: i64,
        stop: i64,
        step: i64,
    },
    List {
        items: Rc<std::cell::RefCell<Vec<Value>>>,
        idx: usize,
    },
    Tuple {
        items: Rc<Vec<Value>>,
        idx: usize,
    },
    Str {
        s: RcStr,
        byte: usize,
    },
    Bytes {
        bytes: Rc<Vec<u8>>,
        idx: usize,
    },
    Items {
        items: Vec<Value>,
        idx: usize,
    },
    Streaming {
        iter: Value,
        done: bool,
    },
}

// ---------------------------------------------------------------------------
// Compiler
// ---------------------------------------------------------------------------

struct LoopCtx {
    id: usize,
    is_for: bool,
    break_jumps: Vec<usize>,
    continue_jumps: Vec<usize>,
}

struct Compiler {
    instrs: Vec<Instr>,
    constants: Vec<Value>,
    names: Vec<String>,
    name_map: HashMap<String, u32>,
    spans: Vec<Span>,
    stmts: Vec<Stmt>,
    exprs: Vec<Expr>,
    span: Span,
    slot_mode: bool,
    allow_fallback: bool,
    locals: HashMap<String, u16>,
    local_names: Vec<String>,
    globals: HashSet<String>,
    uses_globals: bool,
    loops: Vec<LoopCtx>,
    loop_targets: Vec<LoopTargets>,
    fallback_loop_refs: Vec<(usize, usize)>,
}

type CResult = Result<(), ()>;

impl Compiler {
    fn new(slot_mode: bool) -> Compiler {
        Compiler {
            instrs: Vec::new(),
            constants: Vec::new(),
            names: Vec::new(),
            name_map: HashMap::new(),
            spans: Vec::new(),
            stmts: Vec::new(),
            exprs: Vec::new(),
            span: Span::default(),
            slot_mode,
            allow_fallback: !slot_mode,
            locals: HashMap::new(),
            local_names: Vec::new(),
            globals: HashSet::new(),
            uses_globals: false,
            loops: Vec::new(),
            loop_targets: Vec::new(),
            fallback_loop_refs: Vec::new(),
        }
    }

    #[inline]
    fn emit(&mut self, instr: Instr) -> usize {
        self.instrs.push(instr);
        self.spans.push(self.span);
        self.instrs.len() - 1
    }

    #[inline]
    fn here(&self) -> usize {
        self.instrs.len()
    }

    fn patch_jump(&mut self, idx: usize, target: usize) {
        let t = target as u32;
        match &mut self.instrs[idx] {
            Instr::Jump(x)
            | Instr::JumpIfFalse(x)
            | Instr::JumpIfTrue(x)
            | Instr::JumpIfFalseOrPop(x)
            | Instr::JumpIfTrueOrPop(x)
            | Instr::ForNext(x) => *x = t,
            Instr::CompareJumpIfFalse(_, x) => *x = t,
            _ => unreachable!("patch_jump on non-jump instruction"),
        }
    }

    fn name_idx(&mut self, name: &str) -> u32 {
        if let Some(&i) = self.name_map.get(name) {
            return i;
        }
        let i = self.names.len() as u32;
        self.names.push(name.to_string());
        self.name_map.insert(name.to_string(), i);
        i
    }

    fn const_idx(&mut self, v: Value) -> u32 {
        let i = self.constants.len() as u32;
        self.constants.push(v);
        i
    }

    fn push_loop(&mut self, is_for: bool) -> usize {
        let id = self.loop_targets.len();
        self.loop_targets.push(LoopTargets {
            break_pc: u32::MAX,
            continue_pc: u32::MAX,
            pop_iter: is_for,
        });
        self.loops.push(LoopCtx {
            id,
            is_for,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
        });
        id
    }

    fn pop_loop(&mut self) -> LoopCtx {
        self.loops.pop().expect("loop stack underflow")
    }

    fn finish(mut self, name: String, slot_mode: bool, param_count: u16) -> Chunk {
        let n = self.instrs.len();
        let mut fallback_loops = vec![LoopTargets::default(); n];
        for (ip, loop_id) in self.fallback_loop_refs.drain(..) {
            fallback_loops[ip] = self.loop_targets[loop_id];
        }
        let feedback = (0..n).map(|_| Cell::new(0)).collect();
        Chunk {
            instrs: UnsafeCell::new(self.instrs),
            constants: self.constants,
            names: self.names,
            spans: self.spans,
            stmts: self.stmts,
            exprs: self.exprs,
            feedback,
            fallback_loops,
            num_slots: self.local_names.len() as u16,
            slot_mode,
            param_count,
            local_names: self.local_names,
            uses_globals: self.uses_globals,
            name,
        }
    }

    // ---- expressions -----------------------------------------------------

    fn expr(&mut self, e: &Expr) -> CResult {
        let saved = self.span;
        self.span = e.span;
        let r = self.expr_inner(e);
        self.span = saved;
        r
    }

    fn expr_inner(&mut self, e: &Expr) -> CResult {
        match &e.kind {
            ExprKind::Name(name) => {
                self.load_name(name);
                Ok(())
            }
            ExprKind::Int(i) => {
                match i {
                    IntLit::Small(v) if *v >= i32::MIN as i64 && *v <= i32::MAX as i64 => {
                        self.emit(Instr::Int(*v as i32));
                    }
                    _ => {
                        let v = crate::value::int_lit_value(i);
                        let idx = self.const_idx(v);
                        self.emit(Instr::Const(idx));
                    }
                }
                Ok(())
            }
            ExprKind::Float(f) => {
                let idx = self.const_idx(Value::Float(*f));
                self.emit(Instr::Const(idx));
                Ok(())
            }
            ExprKind::Complex(re, im) => {
                let idx = self.const_idx(Value::Complex(*re, *im));
                self.emit(Instr::Const(idx));
                Ok(())
            }
            ExprKind::Str(s) => {
                let idx = self.const_idx(Value::str(s));
                self.emit(Instr::Const(idx));
                Ok(())
            }
            ExprKind::Bytes(b) => {
                let idx = self.const_idx(Value::bytes(b.clone()));
                self.emit(Instr::Const(idx));
                Ok(())
            }
            ExprKind::Bool(b) => {
                self.emit(if *b { Instr::True } else { Instr::False });
                Ok(())
            }
            ExprKind::None => {
                self.emit(Instr::None);
                Ok(())
            }
            ExprKind::Ellipsis => {
                let idx = self.const_idx(Value::Ellipsis);
                self.emit(Instr::Const(idx));
                Ok(())
            }
            ExprKind::Tuple(items) | ExprKind::List(items) | ExprKind::Set(items) => {
                if items.iter().any(|i| matches!(i.kind, ExprKind::Starred(_))) {
                    return self.fallback_expr(e);
                }
                for item in items {
                    self.expr(item)?;
                }
                let n = items.len() as u32;
                let instr = match &e.kind {
                    ExprKind::Tuple(_) => Instr::BuildTuple(n),
                    ExprKind::List(_) => Instr::BuildList(n),
                    _ => Instr::BuildSet(n),
                };
                self.emit(instr);
                Ok(())
            }
            ExprKind::Dict(entries) => {
                if entries.iter().any(|(k, _)| k.is_none()) {
                    return self.fallback_expr(e);
                }
                for (k, v) in entries {
                    self.expr(k.as_ref().unwrap())?;
                    self.expr(v)?;
                }
                self.emit(Instr::BuildDict(entries.len() as u32));
                Ok(())
            }
            ExprKind::BinOp(op, l, r) => {
                self.expr(l)?;
                self.expr(r)?;
                self.emit(Instr::Binary(*op));
                Ok(())
            }
            ExprKind::UnaryOp(op, inner) => {
                self.expr(inner)?;
                self.emit(Instr::Unary(*op));
                Ok(())
            }
            ExprKind::BoolOp(kind, items) => {
                if items.is_empty() {
                    return self.fallback_expr(e);
                }
                let mut jumps = Vec::with_capacity(items.len().saturating_sub(1));
                for item in &items[..items.len() - 1] {
                    self.expr(item)?;
                    let j = match kind {
                        BoolOpKind::And => self.emit(Instr::JumpIfFalseOrPop(0)),
                        BoolOpKind::Or => self.emit(Instr::JumpIfTrueOrPop(0)),
                    };
                    jumps.push(j);
                }
                self.expr(&items[items.len() - 1])?;
                let end = self.here();
                for j in jumps {
                    self.patch_jump(j, end);
                }
                Ok(())
            }
            ExprKind::Compare(left, ops) => {
                self.expr(left)?;
                let mut jumps = Vec::new();
                for (i, (op, right)) in ops.iter().enumerate() {
                    self.expr(right)?;
                    if i + 1 < ops.len() {
                        jumps.push(self.emit(Instr::CompareJumpIfFalse(*op, 0)));
                    } else {
                        self.emit(Instr::Compare(*op));
                    }
                }
                let end = self.here();
                for j in jumps {
                    self.patch_jump(j, end);
                }
                Ok(())
            }
            ExprKind::Call { func, args, .. } => {
                let simple = args
                    .iter()
                    .all(|a| !a.starred && !a.double_starred && a.name.is_none());
                if !simple {
                    return self.fallback_expr(e);
                }
                if let ExprKind::Attribute(obj, name) = &func.kind {
                    self.expr(obj)?;
                    for arg in args {
                        self.expr(&arg.value)?;
                    }
                    let idx = self.name_idx(name);
                    self.emit(Instr::CallMethod(idx, args.len() as u16));
                } else {
                    self.expr(func)?;
                    for arg in args {
                        self.expr(&arg.value)?;
                    }
                    self.emit(Instr::Call(args.len() as u16));
                }
                Ok(())
            }
            ExprKind::Attribute(obj, name) => {
                self.expr(obj)?;
                let idx = self.name_idx(name);
                self.emit(Instr::LoadAttr(idx));
                Ok(())
            }
            ExprKind::Subscript(obj, index) => {
                self.expr(obj)?;
                if let ExprKind::Slice { lower, upper, step } = &index.kind {
                    let mut mask = 0u8;
                    if let Some(lo) = lower {
                        self.expr(lo)?;
                        mask |= 1;
                    }
                    if let Some(hi) = upper {
                        self.expr(hi)?;
                        mask |= 2;
                    }
                    if let Some(st) = step {
                        self.expr(st)?;
                        mask |= 4;
                    }
                    self.emit(Instr::SliceSubscript(mask));
                } else {
                    self.expr(index)?;
                    self.emit(Instr::Subscript);
                }
                Ok(())
            }
            ExprKind::IfExp(cond, a, b) => {
                self.expr(cond)?;
                let jf = self.emit(Instr::JumpIfFalse(0));
                self.expr(a)?;
                let j = self.emit(Instr::Jump(0));
                let else_pc = self.here();
                self.patch_jump(jf, else_pc);
                self.expr(b)?;
                let end = self.here();
                self.patch_jump(j, end);
                Ok(())
            }
            _ => self.fallback_expr(e),
        }
    }

    fn fallback_expr(&mut self, e: &Expr) -> CResult {
        if !self.allow_fallback {
            return Err(());
        }
        let idx = self.exprs.len() as u32;
        self.exprs.push(e.clone());
        self.emit(Instr::EvalExpr(idx));
        Ok(())
    }

    // ---- names -----------------------------------------------------------

    fn load_name(&mut self, name: &str) {
        // `locals` is populated for slot-mode functions and, inside a promoted
        // top-level loop, for the variables that loop keeps in a slot frame.
        if let Some(&slot) = self.locals.get(name) {
            self.emit(Instr::LoadSlot(slot));
            return;
        }
        if self.slot_mode && self.globals.contains(name) {
            let idx = self.name_idx(name);
            self.emit(Instr::LoadGlobal(idx));
            return;
        }
        let idx = self.name_idx(name);
        self.emit(Instr::LoadName(idx));
    }

    fn store_name(&mut self, name: &str) {
        if let Some(&slot) = self.locals.get(name) {
            self.emit(Instr::StoreSlot(slot));
            return;
        }
        if self.slot_mode && self.globals.contains(name) {
            let idx = self.name_idx(name);
            self.emit(Instr::StoreGlobal(idx));
            return;
        }
        let idx = self.name_idx(name);
        self.emit(Instr::StoreName(idx));
    }

    // ---- statements ------------------------------------------------------

    fn block(&mut self, body: &[Stmt]) -> CResult {
        for s in body {
            self.stmt(s)?;
        }
        Ok(())
    }

    fn stmt(&mut self, s: &Stmt) -> CResult {
        let saved = self.span;
        self.span = s.span;
        let r = self.stmt_inner(s);
        self.span = saved;
        r
    }

    fn simple_target(&self, t: &Expr) -> bool {
        match &t.kind {
            ExprKind::Name(_) | ExprKind::Attribute(..) => true,
            ExprKind::Subscript(_, idx) => !matches!(idx.kind, ExprKind::Slice { .. }),
            _ => false,
        }
    }

    fn assign_target(&mut self, t: &Expr) -> CResult {
        match &t.kind {
            ExprKind::Name(name) => {
                self.store_name(name);
                Ok(())
            }
            ExprKind::Attribute(obj, name) => {
                self.expr(obj)?;
                let idx = self.name_idx(name);
                self.emit(Instr::StoreAttr(idx));
                Ok(())
            }
            ExprKind::Subscript(obj, index) => {
                self.expr(obj)?;
                self.expr(index)?;
                self.emit(Instr::StoreSubscript);
                Ok(())
            }
            _ => Err(()),
        }
    }

    fn stmt_inner(&mut self, s: &Stmt) -> CResult {
        match &s.kind {
            StmtKind::Expr(e) => {
                self.expr(e)?;
                self.emit(Instr::Pop);
                Ok(())
            }
            StmtKind::Assign { targets, value } => {
                if targets.is_empty() || !targets.iter().all(|t| self.simple_target(t)) {
                    return self.fallback_stmt(s);
                }
                self.expr(value)?;
                for (i, t) in targets.iter().enumerate() {
                    if i + 1 < targets.len() {
                        self.emit(Instr::Dup);
                    }
                    self.assign_target(t)?;
                }
                Ok(())
            }
            StmtKind::AugAssign { target, op, value } => match &target.kind {
                ExprKind::Name(name) => {
                    self.load_name(name);
                    self.expr(value)?;
                    self.emit(Instr::AugBinary(*op));
                    self.store_name(name);
                    Ok(())
                }
                _ => self.fallback_stmt(s),
            },
            StmtKind::If { cond, body, orelse } => {
                self.expr(cond)?;
                let jf = self.emit(Instr::JumpIfFalse(0));
                self.block(body)?;
                if orelse.is_empty() {
                    let end = self.here();
                    self.patch_jump(jf, end);
                } else {
                    let j = self.emit(Instr::Jump(0));
                    let else_pc = self.here();
                    self.patch_jump(jf, else_pc);
                    self.block(orelse)?;
                    let end = self.here();
                    self.patch_jump(j, end);
                }
                Ok(())
            }
            StmtKind::While { cond, body, orelse } => {
                let head = self.here();
                self.expr(cond)?;
                let jf = self.emit(Instr::JumpIfFalse(0));
                let loop_id = self.push_loop(false);
                self.block(body)?;
                self.emit(Instr::Jump(head as u32));
                let else_pc = self.here();
                self.patch_jump(jf, else_pc);
                self.block(orelse)?;
                let end = self.here();
                let ctx = self.pop_loop();
                for j in ctx.break_jumps {
                    self.patch_jump(j, end);
                }
                for j in ctx.continue_jumps {
                    self.patch_jump(j, head);
                }
                self.loop_targets[loop_id] = LoopTargets {
                    break_pc: end as u32,
                    continue_pc: head as u32,
                    pop_iter: false,
                };
                Ok(())
            }
            StmtKind::For {
                target,
                iter,
                body,
                orelse,
                is_async,
            } => {
                if *is_async || !self.simple_target(target) {
                    return self.fallback_stmt(s);
                }
                self.expr(iter)?;
                self.emit(Instr::GetIter);
                let head = self.here();
                let fornext = self.emit(Instr::ForNext(0));
                let loop_id = self.push_loop(true);
                self.assign_target(target)?;
                self.block(body)?;
                self.emit(Instr::Jump(head as u32));
                let else_pc = self.here();
                self.patch_jump(fornext, else_pc);
                self.block(orelse)?;
                let end = self.here();
                let ctx = self.pop_loop();
                for j in ctx.break_jumps {
                    self.patch_jump(j, end);
                }
                for j in ctx.continue_jumps {
                    self.patch_jump(j, head);
                }
                self.loop_targets[loop_id] = LoopTargets {
                    break_pc: end as u32,
                    continue_pc: head as u32,
                    pop_iter: true,
                };
                Ok(())
            }
            StmtKind::Return(value) => {
                match value {
                    Some(e) => self.expr(e)?,
                    None => {
                        self.emit(Instr::None);
                    }
                }
                self.emit(Instr::Return);
                Ok(())
            }
            StmtKind::Break => {
                let ctx = self.loops.last().ok_or(())?;
                if ctx.is_for {
                    self.emit(Instr::PopIter);
                }
                let j = self.emit(Instr::Jump(0));
                self.loops.last_mut().unwrap().break_jumps.push(j);
                Ok(())
            }
            StmtKind::Continue => {
                if self.loops.is_empty() {
                    return Err(());
                }
                let j = self.emit(Instr::Jump(0));
                self.loops.last_mut().unwrap().continue_jumps.push(j);
                Ok(())
            }
            StmtKind::Pass => Ok(()),
            StmtKind::Global(_) if self.slot_mode => Ok(()),
            _ => self.fallback_stmt(s),
        }
    }

    /// Promotes a top-level module loop into a slot frame when the loop is
    /// written entirely in the pure scalar subset. Returns `false` (emitting
    /// nothing) when the statement is not eligible.
    ///
    /// Correctness does not depend on static type information. A runtime guard
    /// checks that the iterable is a machine-word `range` and that every
    /// variable read or written by the loop currently holds an immutable
    /// scalar. While those guards hold, no operation in the loop can dispatch
    /// to user code (`__add__`, `__bool__`, `__next__`, ...), so nothing can
    /// observe that the variables live in slots instead of the module
    /// dictionary. The dictionary is synchronised when the loop finishes and
    /// the same loop compiled in env mode runs when a guard fails.
    fn try_promoted_loop(&mut self, s: &Stmt) -> bool {
        let mut names: Vec<String> = Vec::new();
        let ok = match &s.kind {
            StmtKind::For {
                target,
                iter,
                body,
                orelse,
                is_async: false,
            } => {
                pure_range_iter(iter, &mut names)
                    && add_target_name(target, &mut names)
                    && pure_body(body, &mut names)
                    && pure_body(orelse, &mut names)
            }
            StmtKind::While { cond, body, orelse } => {
                pure_expr(cond, &mut names)
                    && pure_body(body, &mut names)
                    && pure_body(orelse, &mut names)
            }
            _ => false,
        };
        if !ok || names.is_empty() {
            return false;
        }
        let is_for = matches!(s.kind, StmtKind::For { .. });
        let mut guard_jumps: Vec<usize> = Vec::new();
        // A `for` loop evaluates its iterable first, under ordinary name
        // resolution. A user function bound to `range` runs here and may
        // change globals, so the preload below has to come after it.
        if is_for {
            let StmtKind::For { iter, .. } = &s.kind else {
                unreachable!()
            };
            let emitted = self.expr(iter);
            debug_assert!(emitted.is_ok(), "pure iterable must compile");
            self.emit(Instr::IsRange);
            guard_jumps.push(self.emit(Instr::JumpIfFalse(0)));
        }
        // Give every name in the loop its own slot and install the mapping so
        // the body compiles to LoadSlot/StoreSlot.
        let mut vars: Vec<(String, u16)> = Vec::new();
        for name in &names {
            let slot = self.local_names.len() as u16;
            self.local_names.push(name.clone());
            vars.push((name.clone(), slot));
        }
        for (name, slot) in &vars {
            self.locals.insert(name.clone(), *slot);
        }
        for (name, slot) in &vars {
            let ni = self.name_idx(name);
            self.emit(Instr::PreloadSlot(ni, *slot));
            guard_jumps.push(self.emit(Instr::JumpIfFalse(0)));
        }
        // Fast path.
        let fast_end_jump;
        match &s.kind {
            StmtKind::For {
                target,
                body,
                orelse,
                ..
            } => {
                self.emit(Instr::GetIter);
                let head = self.here();
                let fornext = self.emit(Instr::ForNext(0));
                let loop_id = self.push_loop(true);
                let assigned = self.assign_target(target);
                debug_assert!(assigned.is_ok());
                let compiled = self.block(body);
                debug_assert!(compiled.is_ok(), "pure body must compile");
                self.emit(Instr::Jump(head as u32));
                let else_pc = self.here();
                self.patch_jump(fornext, else_pc);
                let compiled = self.block(orelse);
                debug_assert!(compiled.is_ok(), "pure body must compile");
                self.finish_loop(loop_id, head, true, self.here());
                for (name, slot) in vars.iter().rev() {
                    let ni = self.name_idx(name);
                    self.emit(Instr::FlushSlot(*slot, ni));
                }
                fast_end_jump = self.emit(Instr::Jump(0));
            }
            StmtKind::While { cond, body, orelse } => {
                let head = self.here();
                let emitted = self.expr(cond);
                debug_assert!(emitted.is_ok());
                let jf = self.emit(Instr::JumpIfFalse(0));
                let loop_id = self.push_loop(false);
                let compiled = self.block(body);
                debug_assert!(compiled.is_ok(), "pure body must compile");
                self.emit(Instr::Jump(head as u32));
                let else_pc = self.here();
                self.patch_jump(jf, else_pc);
                let compiled = self.block(orelse);
                debug_assert!(compiled.is_ok(), "pure body must compile");
                self.finish_loop(loop_id, head, false, self.here());
                for (name, slot) in vars.iter().rev() {
                    let ni = self.name_idx(name);
                    self.emit(Instr::FlushSlot(*slot, ni));
                }
                fast_end_jump = self.emit(Instr::Jump(0));
            }
            _ => unreachable!(),
        }
        // Slow path: guard failed, run the same loop against the dictionary.
        let slow = self.here();
        for j in guard_jumps {
            self.patch_jump(j, slow);
        }
        for (name, _) in &vars {
            self.locals.remove(name);
        }
        match &s.kind {
            StmtKind::For {
                target,
                body,
                orelse,
                ..
            } => {
                // The iterable evaluated above is still on the stack, so it is
                // not evaluated a second time.
                self.emit(Instr::GetIter);
                let head = self.here();
                let fornext = self.emit(Instr::ForNext(0));
                let loop_id = self.push_loop(true);
                let assigned = self.assign_target(target);
                debug_assert!(assigned.is_ok());
                let compiled = self.block(body);
                debug_assert!(compiled.is_ok());
                self.emit(Instr::Jump(head as u32));
                let else_pc = self.here();
                self.patch_jump(fornext, else_pc);
                let compiled = self.block(orelse);
                debug_assert!(compiled.is_ok());
                self.finish_loop(loop_id, head, true, self.here());
            }
            _ => {
                let compiled = self.stmt_inner(s);
                debug_assert!(compiled.is_ok());
            }
        }
        let after = self.here();
        self.patch_jump(fast_end_jump, after);
        true
    }

    /// Closes a loop that ends at `end` with back edge `head`, patching break
    /// and continue jumps and recording the target table for fallback ops.
    fn finish_loop(&mut self, loop_id: usize, head: usize, is_for: bool, end: usize) {
        let ctx = self.pop_loop();
        for j in ctx.break_jumps {
            self.patch_jump(j, end);
        }
        for j in ctx.continue_jumps {
            self.patch_jump(j, head);
        }
        self.loop_targets[loop_id] = LoopTargets {
            break_pc: end as u32,
            continue_pc: head as u32,
            pop_iter: is_for,
        };
    }

    fn fallback_stmt(&mut self, s: &Stmt) -> CResult {
        if !self.allow_fallback {
            return Err(());
        }
        let idx = self.stmts.len() as u32;
        self.stmts.push(s.clone());
        let ip = self.emit(Instr::ExecStmt(idx));
        if let Some(ctx) = self.loops.last() {
            self.fallback_loop_refs.push((ip, ctx.id));
        }
        Ok(())
    }
}

/// Collects the names a slot-mode function binds, rejecting any statement
/// shape slot mode does not support.
fn collect_slot_locals(
    stmts: &[Stmt],
    locals: &mut Vec<String>,
    globals: &mut HashSet<String>,
) -> bool {
    for s in stmts {
        match &s.kind {
            StmtKind::Assign { targets, .. } => {
                for t in targets {
                    if !collect_target(t, locals) {
                        return false;
                    }
                }
            }
            StmtKind::AugAssign { target, .. } => {
                if !collect_target(target, locals) {
                    return false;
                }
            }
            StmtKind::For {
                target,
                body,
                orelse,
                is_async,
                ..
            } => {
                if *is_async || !collect_target(target, locals) {
                    return false;
                }
                if !collect_slot_locals(body, locals, globals)
                    || !collect_slot_locals(orelse, locals, globals)
                {
                    return false;
                }
            }
            StmtKind::If { body, orelse, .. } => {
                if !collect_slot_locals(body, locals, globals)
                    || !collect_slot_locals(orelse, locals, globals)
                {
                    return false;
                }
            }
            StmtKind::While { body, orelse, .. } => {
                if !collect_slot_locals(body, locals, globals)
                    || !collect_slot_locals(orelse, locals, globals)
                {
                    return false;
                }
            }
            StmtKind::Global(names) => {
                for n in names {
                    globals.insert(n.clone());
                }
            }
            StmtKind::Expr(_)
            | StmtKind::Return(_)
            | StmtKind::Break
            | StmtKind::Continue
            | StmtKind::Pass => {}
            _ => return false,
        }
    }
    true
}

fn collect_target(t: &Expr, locals: &mut Vec<String>) -> bool {
    match &t.kind {
        ExprKind::Name(n) => {
            if !locals.iter().any(|x| x == n) {
                locals.push(n.clone());
            }
            true
        }
        ExprKind::Attribute(..) => true,
        ExprKind::Subscript(_, idx) => !matches!(idx.kind, ExprKind::Slice { .. }),
        _ => false,
    }
}

/// Compiles a function body, preferring slot mode. Returns `None` when neither
/// mode produces a verified chunk, in which case the caller keeps using the
/// tree-walker.
pub fn compile_function(func: &Rc<Function>) -> Option<Rc<Chunk>> {
    if func.is_async || func.has_yield() {
        return None;
    }
    if let Some(chunk) = compile_slots(func) {
        return Some(Rc::new(chunk));
    }
    let mut c = Compiler::new(false);
    c.allow_fallback = true;
    for s in &func.body {
        c.stmt(s).ok()?;
    }
    c.emit(Instr::None);
    c.emit(Instr::Return);
    let chunk = c.finish(func.name.clone(), false, 0);
    if verify_chunk(&chunk).is_ok() {
        Some(Rc::new(chunk))
    } else {
        None
    }
}

fn compile_slots(func: &Rc<Function>) -> Option<Chunk> {
    for p in &func.params {
        if !matches!(
            p.kind,
            ParamKind::Normal | ParamKind::PositionalOnly | ParamKind::KeywordOnly
        ) {
            return None;
        }
    }
    let mut bound: Vec<String> = func.params.iter().map(|p| p.name.clone()).collect();
    let mut globals = HashSet::new();
    if !collect_slot_locals(&func.body, &mut bound, &mut globals) {
        return None;
    }
    let mut c = Compiler::new(true);
    c.allow_fallback = false;
    c.globals = globals;
    c.uses_globals = !c.globals.is_empty();
    // Parameters occupy the first slots, in declaration order.
    let mut slot_names: Vec<String> = Vec::with_capacity(bound.len());
    for p in &func.params {
        slot_names.push(p.name.clone());
    }
    for name in &bound {
        if slot_names.iter().any(|x| x == name) {
            continue;
        }
        if c.globals.contains(name) {
            continue;
        }
        slot_names.push(name.clone());
    }
    for (i, name) in slot_names.iter().enumerate() {
        c.locals.insert(name.clone(), i as u16);
    }
    c.local_names = slot_names;
    for s in &func.body {
        c.stmt(s).ok()?;
    }
    c.emit(Instr::None);
    c.emit(Instr::Return);
    let chunk = c.finish(func.name.clone(), true, func.params.len() as u16);
    if verify_chunk(&chunk).is_ok() {
        Some(chunk)
    } else {
        None
    }
}

/// Compiles a module body in env mode. Every statement is supported (through
/// fallback when needed), so this only returns `None` if verification fails.
/// Top-level pure scalar loops are promoted to a slot frame (see
/// [`Compiler::try_promoted_loop`]); everything else uses the dictionary.
pub fn compile_module(body: &[Stmt]) -> Option<Rc<Chunk>> {
    let mut c = Compiler::new(false);
    c.allow_fallback = true;
    for s in body {
        if !c.try_promoted_loop(s) {
            c.stmt(s).ok()?;
        }
    }
    c.emit(Instr::None);
    c.emit(Instr::Return);
    let chunk = c.finish("<module>".to_string(), false, 0);
    if verify_chunk(&chunk).is_ok() {
        Some(Rc::new(chunk))
    } else {
        None
    }
}

/// Records `name` in a loop's variable list if it is not there yet.
fn add_name(names: &mut Vec<String>, name: &str) {
    if !names.iter().any(|n| n == name) {
        names.push(name.to_string());
    }
}

fn add_target_name(target: &Expr, names: &mut Vec<String>) -> bool {
    match &target.kind {
        ExprKind::Name(n) => {
            add_name(names, n);
            true
        }
        _ => false,
    }
}

/// Expressions the promoted loop may evaluate. Only names, literals and
/// operators whose runtime implementation never calls user code are allowed;
/// anything that can reach an attribute, subscript, call or f-string is
/// rejected so a failed assumption can never be observed mid-loop.
fn pure_expr(e: &Expr, names: &mut Vec<String>) -> bool {
    match &e.kind {
        ExprKind::Name(n) => {
            add_name(names, n);
            true
        }
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Complex(..)
        | ExprKind::Str(_)
        | ExprKind::Bytes(_)
        | ExprKind::Bool(_)
        | ExprKind::None => true,
        ExprKind::BinOp(_, l, r) => pure_expr(l, names) && pure_expr(r, names),
        ExprKind::UnaryOp(_, x) => pure_expr(x, names),
        ExprKind::BoolOp(_, xs) => xs.iter().all(|x| pure_expr(x, names)),
        ExprKind::Compare(l, ops) => {
            pure_expr(l, names) && ops.iter().all(|(_, r)| pure_expr(r, names))
        }
        ExprKind::IfExp(c, a, b) => {
            pure_expr(c, names) && pure_expr(a, names) && pure_expr(b, names)
        }
        _ => false,
    }
}

/// `range(...)` with positional pure arguments. The runtime guard still
/// checks that the value produced is a machine-word `range`, so a program that
/// rebinds `range` keeps working through the env-mode copy of the loop.
fn pure_range_iter(e: &Expr, names: &mut Vec<String>) -> bool {
    match &e.kind {
        ExprKind::Call { func, args, .. } => {
            matches!(&func.kind, ExprKind::Name(n) if n == "range")
                && args
                    .iter()
                    .all(|a| a.name.is_none() && !a.starred && !a.double_starred)
                && args.iter().all(|a| pure_expr(&a.value, names))
        }
        _ => false,
    }
}

fn pure_body(body: &[Stmt], names: &mut Vec<String>) -> bool {
    body.iter().all(|s| pure_stmt(s, names))
}

fn pure_stmt(s: &Stmt, names: &mut Vec<String>) -> bool {
    match &s.kind {
        StmtKind::Assign { targets, value } => {
            if targets.is_empty() || !pure_expr(value, names) {
                return false;
            }
            targets.iter().all(|t| add_target_name(t, names))
        }
        StmtKind::AugAssign { target, value, .. } => {
            if !pure_expr(value, names) {
                return false;
            }
            add_target_name(target, names)
        }
        StmtKind::If { cond, body, orelse } => {
            pure_expr(cond, names) && pure_body(body, names) && pure_body(orelse, names)
        }
        StmtKind::While { cond, body, orelse } => {
            pure_expr(cond, names) && pure_body(body, names) && pure_body(orelse, names)
        }
        StmtKind::For {
            target,
            iter,
            body,
            orelse,
            is_async: false,
        } => {
            pure_range_iter(iter, names)
                && add_target_name(target, names)
                && pure_body(body, names)
                && pure_body(orelse, names)
        }
        StmtKind::Break | StmtKind::Continue | StmtKind::Pass => true,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Verifier
// ---------------------------------------------------------------------------

fn popcount(mask: u8) -> u32 {
    (mask & 1).count_ones() + ((mask >> 1) & 1).count_ones() + ((mask >> 2) & 1).count_ones()
}

/// Statically checks a chunk before it is allowed to run.
///
/// The verifier walks every reachable path from instruction 0 and tracks the
/// operand-stack depth and iterator-stack depth at each instruction. It rejects
/// chunks with out-of-range operands, stack underflow, inconsistent stack
/// depth at a merge point, an iterator operation without an iterator, or
/// control falling off the end of the code.
pub fn verify_chunk(chunk: &Chunk) -> Result<(), String> {
    let instrs = chunk.instrs_snapshot();
    let n = instrs.len();
    if n == 0 {
        return Err("empty chunk".to_string());
    }
    // Pass 1: operand bounds for every instruction, reachable or not.
    for (ip, ins) in instrs.iter().enumerate() {
        match *ins {
            Instr::Const(i) => {
                if i as usize >= chunk.constants.len() {
                    return Err(format!("ip {ip}: constant index {i} out of range"));
                }
            }
            Instr::LoadName(i) | Instr::StoreName(i) | Instr::LoadAttr(i) | Instr::StoreAttr(i) => {
                if i as usize >= chunk.names.len() {
                    return Err(format!("ip {ip}: name index {i} out of range"));
                }
            }
            Instr::LoadGlobal(i) | Instr::StoreGlobal(i) => {
                if !chunk.slot_mode {
                    return Err(format!("ip {ip}: global opcode in env-mode chunk"));
                }
                if i as usize >= chunk.names.len() {
                    return Err(format!("ip {ip}: name index {i} out of range"));
                }
            }
            Instr::CallMethod(i, _) => {
                if i as usize >= chunk.names.len() {
                    return Err(format!("ip {ip}: name index {i} out of range"));
                }
            }
            Instr::LoadSlot(i) | Instr::StoreSlot(i) => {
                if !chunk.slot_mode && chunk.num_slots == 0 {
                    return Err(format!("ip {ip}: slot opcode in env-mode chunk"));
                }
                if i as usize >= chunk.num_slots as usize {
                    return Err(format!("ip {ip}: slot index {i} out of range"));
                }
            }
            Instr::PreloadSlot(name, slot) => {
                if chunk.slot_mode {
                    return Err(format!("ip {ip}: promoted-loop opcode in slot-mode chunk"));
                }
                if name as usize >= chunk.names.len() {
                    return Err(format!("ip {ip}: name index {name} out of range"));
                }
                if slot as usize >= chunk.num_slots as usize {
                    return Err(format!("ip {ip}: slot index {slot} out of range"));
                }
            }
            Instr::FlushSlot(slot, name) => {
                if chunk.slot_mode {
                    return Err(format!("ip {ip}: promoted-loop opcode in slot-mode chunk"));
                }
                if name as usize >= chunk.names.len() {
                    return Err(format!("ip {ip}: name index {name} out of range"));
                }
                if slot as usize >= chunk.num_slots as usize {
                    return Err(format!("ip {ip}: slot index {slot} out of range"));
                }
            }
            Instr::ExecStmt(i) => {
                if chunk.slot_mode {
                    return Err(format!("ip {ip}: fallback statement in slot-mode chunk"));
                }
                if i as usize >= chunk.stmts.len() {
                    return Err(format!("ip {ip}: statement index {i} out of range"));
                }
                let lt = chunk.fallback_loops[ip];
                if lt.break_pc != u32::MAX && lt.break_pc as usize >= n {
                    return Err(format!("ip {ip}: fallback break target out of range"));
                }
                if lt.continue_pc != u32::MAX && lt.continue_pc as usize >= n {
                    return Err(format!("ip {ip}: fallback continue target out of range"));
                }
            }
            Instr::EvalExpr(i) => {
                if chunk.slot_mode {
                    return Err(format!("ip {ip}: fallback expression in slot-mode chunk"));
                }
                if i as usize >= chunk.exprs.len() {
                    return Err(format!("ip {ip}: expression index {i} out of range"));
                }
            }
            Instr::Jump(t)
            | Instr::JumpIfFalse(t)
            | Instr::JumpIfTrue(t)
            | Instr::JumpIfFalseOrPop(t)
            | Instr::JumpIfTrueOrPop(t)
            | Instr::ForNext(t)
            | Instr::CompareJumpIfFalse(_, t) => {
                if t as usize >= n {
                    return Err(format!("ip {ip}: jump target {t} out of range"));
                }
            }
            Instr::BinaryInt(op) => {
                if !matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Mod | BinOp::FloorDiv
                ) {
                    return Err(format!("ip {ip}: unsupported specialized binary op"));
                }
            }
            Instr::CompareInt(op) => {
                if !matches!(
                    op,
                    CmpOp::Eq | CmpOp::NotEq | CmpOp::Lt | CmpOp::LtE | CmpOp::Gt | CmpOp::GtE
                ) {
                    return Err(format!("ip {ip}: unsupported specialized compare op"));
                }
            }
            Instr::SliceSubscript(mask) => {
                if mask & !7 != 0 {
                    return Err(format!("ip {ip}: bad slice mask {mask}"));
                }
            }
            _ => {}
        }
    }

    // Pass 2: abstract interpretation of (value stack depth, iterator depth).
    let mut state: Vec<Option<(u32, u32)>> = vec![None; n];
    let mut work: Vec<(usize, u32, u32)> = vec![(0, 0, 0)];
    while let Some((ip, sp, it)) = work.pop() {
        if ip >= n {
            return Err(format!("control falls off the end at ip {ip}"));
        }
        if let Some((s0, i0)) = state[ip] {
            if s0 != sp || i0 != it {
                return Err(format!(
                    "ip {ip}: inconsistent stack state ({s0},{i0}) vs ({sp},{it})"
                ));
            }
            continue;
        }
        state[ip] = Some((sp, it));
        let ins = instrs[ip];
        // (pops, pushes) on the value stack.
        let (pops, pushes): (u32, u32) = match ins {
            Instr::Const(_)
            | Instr::Int(_)
            | Instr::None
            | Instr::True
            | Instr::False
            | Instr::LoadName(_)
            | Instr::LoadSlot(_)
            | Instr::LoadGlobal(_)
            | Instr::IsRange
            | Instr::PreloadSlot(..) => (0, 1),
            Instr::FlushSlot(..) => (0, 0),
            Instr::Pop | Instr::StoreName(_) | Instr::StoreSlot(_) | Instr::StoreGlobal(_) => {
                (1, 0)
            }
            Instr::Dup => (1, 2),
            Instr::Binary(_)
            | Instr::BinaryInt(_)
            | Instr::AugBinary(_)
            | Instr::Compare(_)
            | Instr::CompareInt(_)
            | Instr::Subscript => (2, 1),
            Instr::Unary(_) | Instr::LoadAttr(_) => (1, 1),
            Instr::CompareJumpIfFalse(..) => (2, 1),
            Instr::Jump(_) => (0, 0),
            Instr::JumpIfFalse(_) | Instr::JumpIfTrue(_) => (1, 0),
            Instr::JumpIfFalseOrPop(_) | Instr::JumpIfTrueOrPop(_) => (1, 0),
            Instr::BuildList(n) | Instr::BuildTuple(n) | Instr::BuildSet(n) => (n, 1),
            Instr::BuildDict(n) => (n.saturating_mul(2), 1),
            Instr::SliceSubscript(mask) => (1 + popcount(mask), 1),
            Instr::StoreSubscript => (3, 0),
            Instr::StoreAttr(_) => (2, 0),
            Instr::Call(argc) | Instr::CallMethod(_, argc) => (argc as u32 + 1, 1),
            Instr::GetIter => (1, 0),
            Instr::ForNext(_) => (0, 1),
            Instr::PopIter => (0, 0),
            Instr::Return => (1, 0),
            Instr::ExecStmt(_) => (0, 0),
            Instr::EvalExpr(_) => (0, 1),
        };
        if sp < pops {
            return Err(format!("ip {ip}: stack underflow ({sp} < {pops})"));
        }
        let sp_after = sp - pops + pushes;
        let mut push_edge = |target: usize, s: u32, i: u32, work: &mut Vec<(usize, u32, u32)>| {
            work.push((target, s, i));
        };
        match ins {
            Instr::Jump(t) => push_edge(t as usize, sp_after, it, &mut work),
            Instr::JumpIfFalse(t) | Instr::JumpIfTrue(t) => {
                push_edge(t as usize, sp_after, it, &mut work);
                push_edge(ip + 1, sp_after, it, &mut work);
            }
            Instr::JumpIfFalseOrPop(t) | Instr::JumpIfTrueOrPop(t) => {
                // Jumping keeps the tested value; falling through pops it.
                push_edge(t as usize, sp, it, &mut work);
                push_edge(ip + 1, sp - 1, it, &mut work);
            }
            Instr::CompareJumpIfFalse(_, t) => {
                // Both edges leave one value (the right operand or False).
                push_edge(t as usize, sp_after, it, &mut work);
                push_edge(ip + 1, sp_after, it, &mut work);
            }
            Instr::GetIter => {
                push_edge(ip + 1, sp_after, it + 1, &mut work);
            }
            Instr::ForNext(t) => {
                if it == 0 {
                    return Err(format!("ip {ip}: ForNext without an iterator"));
                }
                // Fallthrough pushes the next item; exhaustion pops the iterator.
                push_edge(ip + 1, sp + 1, it, &mut work);
                push_edge(t as usize, sp, it - 1, &mut work);
            }
            Instr::PopIter => {
                if it == 0 {
                    return Err(format!("ip {ip}: PopIter without an iterator"));
                }
                push_edge(ip + 1, sp_after, it - 1, &mut work);
            }
            Instr::Return => {}
            Instr::ExecStmt(_) => {
                push_edge(ip + 1, sp_after, it, &mut work);
                let lt = chunk.fallback_loops[ip];
                if lt.break_pc != u32::MAX {
                    if lt.pop_iter {
                        if it == 0 {
                            return Err(format!("ip {ip}: fallback break without an iterator"));
                        }
                        push_edge(lt.break_pc as usize, sp_after, it - 1, &mut work);
                    } else {
                        push_edge(lt.break_pc as usize, sp_after, it, &mut work);
                    }
                }
                if lt.continue_pc != u32::MAX {
                    push_edge(lt.continue_pc as usize, sp_after, it, &mut work);
                }
            }
            _ => push_edge(ip + 1, sp_after, it, &mut work),
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Runtime helpers
// ---------------------------------------------------------------------------

#[inline(always)]
fn int_binop(op: BinOp, a: i64, b: i64) -> Option<i64> {
    match op {
        BinOp::Add => a.checked_add(b),
        BinOp::Sub => a.checked_sub(b),
        BinOp::Mul => a.checked_mul(b),
        BinOp::Mod => {
            if b == 0 {
                return None;
            }
            if a == i64::MIN && b == -1 {
                return Some(0);
            }
            let r = a % b;
            if r != 0 && ((r < 0) != (b < 0)) {
                r.checked_add(b)
            } else {
                Some(r)
            }
        }
        BinOp::FloorDiv => {
            if b == 0 || (a == i64::MIN && b == -1) {
                return None;
            }
            let q = a / b;
            let r = a % b;
            if r != 0 && ((r < 0) != (b < 0)) {
                q.checked_sub(1)
            } else {
                Some(q)
            }
        }
        _ => None,
    }
}

#[inline(always)]
fn int_compare(op: CmpOp, a: i64, b: i64) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::NotEq => a != b,
        CmpOp::Lt => a < b,
        CmpOp::LtE => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::GtE => a >= b,
        _ => false,
    }
}

macro_rules! try_vm {
    ($self:ident, $chunk:ident, $ip:expr, $e:expr) => {
        match $e {
            Ok(v) => v,
            Err(err) => return Err($self.vm_error($chunk, $ip, err, false)),
        }
    };
}

macro_rules! try_vm_call {
    ($self:ident, $chunk:ident, $ip:expr, $e:expr) => {
        match $e {
            Ok(v) => v,
            Err(err) => return Err($self.vm_error($chunk, $ip, err, true)),
        }
    };
}

impl Interp {
    /// Attaches a traceback frame for a VM error, mirroring what `exec_block`
    /// and the call expression do in the tree-walker.
    fn vm_error(&self, chunk: &Chunk, ip: usize, mut err: NyxError, is_call: bool) -> NyxError {
        let span = chunk.spans[ip];
        if is_call {
            let (line, column) = self.line_col(span);
            err.trace.push(self.frame_for(span, line, column, true));
        } else if err.trace.is_empty() && !err.is_suspension() {
            let (line, column) = self.line_col(span);
            err.trace.push(self.frame_for(span, line, column, false));
        }
        err
    }

    fn make_iter_state(&mut self, v: Value) -> Result<IterState, NyxError> {
        match v {
            Value::Range(start, stop, step) => Ok(IterState::Range {
                next: start,
                stop,
                step,
            }),
            Value::List(items) => Ok(IterState::List { items, idx: 0 }),
            Value::Tuple(items) => Ok(IterState::Tuple { items, idx: 0 }),
            Value::Str(s) => Ok(IterState::Str { s, byte: 0 }),
            Value::Bytes(bytes) => Ok(IterState::Bytes { bytes, idx: 0 }),
            Value::Generator(_) | Value::Instance(_) => {
                if let Some(it) = self.streaming_iterator(&v) {
                    return Ok(IterState::Streaming {
                        iter: it,
                        done: false,
                    });
                }
                let items = self.iter_values(&v)?;
                Ok(IterState::Items { items, idx: 0 })
            }
            other => {
                let items = self.iter_values(&other)?;
                Ok(IterState::Items { items, idx: 0 })
            }
        }
    }

    /// Executes a verified chunk. `env` is the scope for name resolution (the
    /// function's closure in slot mode, the frame scope in env mode); `slots`
    /// holds the locals in slot mode; `globals` is the module scope used by
    /// `global`-declared names in slot mode.
    pub(crate) fn run_chunk(
        &mut self,
        chunk: &Chunk,
        env: Option<&Env>,
        slots: &mut [Option<Value>],
        globals: Option<&Env>,
    ) -> Result<Value, NyxError> {
        let mut stack = self
            .stack_pool
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(16));
        stack.clear();
        let result = self.run_chunk_inner(chunk, env, slots, globals, &mut stack);
        stack.clear();
        if self.stack_pool.len() < 64 {
            self.stack_pool.push(stack);
        }
        result
    }

    /// Runs an env-mode chunk (a module body), lending it a pooled frame for
    /// the slots that promoted top-level loops declare. Chunks without slots
    /// take the zero-allocation path.
    pub(crate) fn run_chunk_env(
        &mut self,
        chunk: &Chunk,
        env: Option<&Env>,
        globals: Option<&Env>,
    ) -> Result<Value, NyxError> {
        if chunk.num_slots == 0 {
            return self.run_chunk(chunk, env, &mut [], globals);
        }
        let mut slots = self.slot_pool.pop().unwrap_or_default();
        slots.resize(chunk.num_slots as usize, None);
        for s in slots.iter_mut() {
            *s = None;
        }
        let result = self.run_chunk(chunk, env, &mut slots, globals);
        for s in slots.iter_mut() {
            *s = None;
        }
        if self.slot_pool.len() < 64 {
            self.slot_pool.push(slots);
        }
        result
    }

    fn run_chunk_inner(
        &mut self,
        chunk: &Chunk,
        env: Option<&Env>,
        slots: &mut [Option<Value>],
        globals: Option<&Env>,
        stack: &mut Vec<Value>,
    ) -> Result<Value, NyxError> {
        let mut iters: Vec<IterState> = Vec::new();
        let mut ip: usize = 0;
        let n = chunk.len();
        loop {
            if ip >= n {
                // The verifier guarantees every path ends in `Return`.
                return Ok(Value::None);
            }
            let cur = ip;
            let instr = chunk.instr(cur);
            ip += 1;
            match instr {
                Instr::Const(i) => stack.push(chunk.constants[i as usize].clone()),
                Instr::Int(v) => stack.push(Value::Int(v as i64)),
                Instr::None => stack.push(Value::None),
                Instr::True => stack.push(Value::Bool(true)),
                Instr::False => stack.push(Value::Bool(false)),
                Instr::Pop => {
                    stack.pop();
                }
                Instr::Dup => {
                    let v = stack.last().unwrap().clone();
                    stack.push(v);
                }
                Instr::LoadName(i) => {
                    let name = &chunk.names[i as usize];
                    match env.unwrap().get(name) {
                        Some(v) => stack.push(v),
                        None => {
                            return Err(self.vm_error(
                                chunk,
                                cur,
                                NyxError::name_error(format!("name '{}' is not defined", name)),
                                false,
                            ))
                        }
                    }
                }
                Instr::StoreName(i) => {
                    let v = stack.pop().unwrap();
                    env.unwrap().set(&chunk.names[i as usize], v);
                }
                Instr::LoadSlot(i) => {
                    let idx = i as usize;
                    match &slots[idx] {
                        Some(v) => stack.push(v.clone()),
                        None => {
                            // Match the tree-walker: an unassigned local falls
                            // through to the closure chain, then NameError.
                            let name = &chunk.local_names[idx];
                            match env.and_then(|e| e.get(name)) {
                                Some(v) => stack.push(v),
                                None => {
                                    return Err(self.vm_error(
                                        chunk,
                                        cur,
                                        NyxError::name_error(format!(
                                            "name '{}' is not defined",
                                            name
                                        )),
                                        false,
                                    ))
                                }
                            }
                        }
                    }
                }
                Instr::StoreSlot(i) => {
                    let v = stack.pop().unwrap();
                    slots[i as usize] = Some(v);
                }
                Instr::LoadGlobal(i) => {
                    let name = &chunk.names[i as usize];
                    match globals.unwrap().get(name) {
                        Some(v) => stack.push(v),
                        None => {
                            return Err(self.vm_error(
                                chunk,
                                cur,
                                NyxError::name_error(format!("name '{}' is not defined", name)),
                                false,
                            ))
                        }
                    }
                }
                Instr::StoreGlobal(i) => {
                    let v = stack.pop().unwrap();
                    globals.unwrap().set_local(&chunk.names[i as usize], v);
                }
                Instr::IsRange => {
                    let ok = matches!(stack.last(), Some(Value::Range(..)));
                    stack.push(Value::Bool(ok));
                }
                Instr::PreloadSlot(name, slot) => {
                    let present = match env {
                        Some(e) => e.get(&chunk.names[name as usize]),
                        None => None,
                    };
                    let ok = match &present {
                        None => true,
                        Some(v) => v.is_scalar_primitive(),
                    };
                    slots[slot as usize] = present;
                    stack.push(Value::Bool(ok));
                }
                Instr::FlushSlot(slot, name) => {
                    if let Some(v) = slots[slot as usize].take() {
                        if let Some(e) = env {
                            e.set(&chunk.names[name as usize], v);
                        }
                    }
                }
                Instr::Binary(op) => {
                    let r = stack.pop().unwrap();
                    let l = stack.pop().unwrap();
                    if let (Value::Int(a), Value::Int(b)) = (&l, &r) {
                        if let Some(v) = int_binop(op, *a, *b) {
                            stack.push(Value::Int(v));
                            if specialization_enabled() {
                                let f = chunk.feedback[cur].get();
                                if f >= SPEC_THRESHOLD {
                                    chunk.patch(cur, Instr::BinaryInt(op));
                                } else {
                                    chunk.feedback[cur].set(f + 1);
                                }
                            }
                            continue;
                        }
                    }
                    let v = try_vm!(self, chunk, cur, self.binop(op, &l, &r));
                    stack.push(v);
                }
                Instr::BinaryInt(op) => {
                    let r = stack.pop().unwrap();
                    let l = stack.pop().unwrap();
                    if let (Value::Int(a), Value::Int(b)) = (&l, &r) {
                        if let Some(v) = int_binop(op, *a, *b) {
                            stack.push(Value::Int(v));
                            continue;
                        }
                    }
                    // Guard failed (non-int operand or overflow): deoptimize
                    // this site and run the generic operation.
                    chunk.patch(cur, Instr::Binary(op));
                    chunk.feedback[cur].set(0);
                    let v = try_vm!(self, chunk, cur, self.binop(op, &l, &r));
                    stack.push(v);
                }
                Instr::AugBinary(op) => {
                    let r = stack.pop().unwrap();
                    let l = stack.pop().unwrap();
                    let v = try_vm!(self, chunk, cur, self.aug_binop(op, &l, &r));
                    stack.push(v);
                }
                Instr::Unary(op) => {
                    let v = stack.pop().unwrap();
                    let v = try_vm!(self, chunk, cur, self.unary_value(op, v));
                    stack.push(v);
                }
                Instr::Compare(op) => {
                    let r = stack.pop().unwrap();
                    let l = stack.pop().unwrap();
                    if let (Value::Int(a), Value::Int(b)) = (&l, &r) {
                        stack.push(Value::Bool(int_compare(op, *a, *b)));
                        if specialization_enabled() {
                            let f = chunk.feedback[cur].get();
                            if f >= SPEC_THRESHOLD {
                                chunk.patch(cur, Instr::CompareInt(op));
                            } else {
                                chunk.feedback[cur].set(f + 1);
                            }
                        }
                        continue;
                    }
                    let ok = try_vm!(self, chunk, cur, self.compare(op, &l, &r));
                    stack.push(Value::Bool(ok));
                }
                Instr::CompareInt(op) => {
                    let r = stack.pop().unwrap();
                    let l = stack.pop().unwrap();
                    if let (Value::Int(a), Value::Int(b)) = (&l, &r) {
                        stack.push(Value::Bool(int_compare(op, *a, *b)));
                        continue;
                    }
                    chunk.patch(cur, Instr::Compare(op));
                    chunk.feedback[cur].set(0);
                    let ok = try_vm!(self, chunk, cur, self.compare(op, &l, &r));
                    stack.push(Value::Bool(ok));
                }
                Instr::CompareJumpIfFalse(op, target) => {
                    let r = stack.pop().unwrap();
                    let l = stack.pop().unwrap();
                    let ok = if let (Value::Int(a), Value::Int(b)) = (&l, &r) {
                        int_compare(op, *a, *b)
                    } else {
                        try_vm!(self, chunk, cur, self.compare(op, &l, &r))
                    };
                    if ok {
                        stack.push(r);
                    } else {
                        stack.push(Value::Bool(false));
                        ip = target as usize;
                    }
                }
                Instr::Jump(t) => {
                    let t = t as usize;
                    if t <= cur {
                        self.steps += 1;
                        if self.steps > self.step_limit {
                            return Err(self.vm_error(
                                chunk,
                                cur,
                                NyxError::runtime_error(
                                    "step limit exceeded; possible infinite loop",
                                ),
                                false,
                            ));
                        }
                    }
                    ip = t;
                }
                Instr::JumpIfFalse(t) => {
                    let v = stack.pop().unwrap();
                    if !v.is_truthy() {
                        let t = t as usize;
                        if t <= cur {
                            self.steps += 1;
                            if self.steps > self.step_limit {
                                return Err(self.vm_error(
                                    chunk,
                                    cur,
                                    NyxError::runtime_error(
                                        "step limit exceeded; possible infinite loop",
                                    ),
                                    false,
                                ));
                            }
                        }
                        ip = t;
                    }
                }
                Instr::JumpIfTrue(t) => {
                    let v = stack.pop().unwrap();
                    if v.is_truthy() {
                        let t = t as usize;
                        if t <= cur {
                            self.steps += 1;
                            if self.steps > self.step_limit {
                                return Err(self.vm_error(
                                    chunk,
                                    cur,
                                    NyxError::runtime_error(
                                        "step limit exceeded; possible infinite loop",
                                    ),
                                    false,
                                ));
                            }
                        }
                        ip = t;
                    }
                }
                Instr::JumpIfFalseOrPop(t) => {
                    if !stack.last().unwrap().is_truthy() {
                        let t = t as usize;
                        if t <= cur {
                            self.steps += 1;
                            if self.steps > self.step_limit {
                                return Err(self.vm_error(
                                    chunk,
                                    cur,
                                    NyxError::runtime_error(
                                        "step limit exceeded; possible infinite loop",
                                    ),
                                    false,
                                ));
                            }
                        }
                        ip = t;
                    } else {
                        stack.pop();
                    }
                }
                Instr::JumpIfTrueOrPop(t) => {
                    if stack.last().unwrap().is_truthy() {
                        let t = t as usize;
                        if t <= cur {
                            self.steps += 1;
                            if self.steps > self.step_limit {
                                return Err(self.vm_error(
                                    chunk,
                                    cur,
                                    NyxError::runtime_error(
                                        "step limit exceeded; possible infinite loop",
                                    ),
                                    false,
                                ));
                            }
                        }
                        ip = t;
                    } else {
                        stack.pop();
                    }
                }
                Instr::BuildList(k) => {
                    let items = stack.split_off(stack.len() - k as usize);
                    stack.push(Value::list(items));
                }
                Instr::BuildTuple(k) => {
                    let items = stack.split_off(stack.len() - k as usize);
                    stack.push(Value::tuple(items));
                }
                Instr::BuildSet(k) => {
                    let items = stack.split_off(stack.len() - k as usize);
                    let mut out: Vec<Value> = Vec::with_capacity(items.len());
                    for v in items {
                        try_vm!(self, chunk, cur, self.set_insert(&mut out, v));
                    }
                    stack.push(Value::set(out));
                }
                Instr::BuildDict(k) => {
                    let items = stack.split_off(stack.len() - 2 * k as usize);
                    let mut d = Dict::new();
                    let mut it = items.into_iter();
                    while let (Some(key), Some(val)) = (it.next(), it.next()) {
                        try_vm!(self, chunk, cur, self.dict_insert_keyed(&mut d, key, val));
                    }
                    stack.push(Value::Dict(Rc::new(std::cell::RefCell::new(d))));
                }
                Instr::SliceSubscript(mask) => {
                    let step = if mask & 4 != 0 {
                        Some(stack.pop().unwrap())
                    } else {
                        None
                    };
                    let upper = if mask & 2 != 0 {
                        Some(stack.pop().unwrap())
                    } else {
                        None
                    };
                    let lower = if mask & 1 != 0 {
                        Some(stack.pop().unwrap())
                    } else {
                        None
                    };
                    let obj = stack.pop().unwrap();
                    let v = try_vm!(self, chunk, cur, self.slice_value(&obj, lower, upper, step));
                    stack.push(v);
                }
                Instr::Subscript => {
                    let idx = stack.pop().unwrap();
                    let obj = stack.pop().unwrap();
                    let v = try_vm!(self, chunk, cur, self.index_get(&obj, &idx));
                    stack.push(v);
                }
                Instr::StoreSubscript => {
                    let idx = stack.pop().unwrap();
                    let obj = stack.pop().unwrap();
                    let value = stack.pop().unwrap();
                    try_vm!(self, chunk, cur, self.index_set(&obj, &idx, value));
                }
                Instr::LoadAttr(i) => {
                    let obj = stack.pop().unwrap();
                    let name = &chunk.names[i as usize];
                    let v = try_vm!(self, chunk, cur, self.get_attr(&obj, name));
                    stack.push(v);
                }
                Instr::StoreAttr(i) => {
                    let obj = stack.pop().unwrap();
                    let value = stack.pop().unwrap();
                    let name = &chunk.names[i as usize];
                    try_vm!(self, chunk, cur, self.set_attr(&obj, name, value));
                }
                Instr::Call(argc) => {
                    let args = stack.split_off(stack.len() - argc as usize);
                    let f = stack.pop().unwrap();
                    let v = try_vm_call!(self, chunk, cur, self.call_value(&f, args, Vec::new()));
                    stack.push(v);
                }
                Instr::CallMethod(name_idx, argc) => {
                    let args = stack.split_off(stack.len() - argc as usize);
                    let recv = stack.pop().unwrap();
                    let name = &chunk.names[name_idx as usize];
                    let v = try_vm_call!(
                        self,
                        chunk,
                        cur,
                        self.call_method_value(&recv, name, args, Vec::new())
                    );
                    stack.push(v);
                }
                Instr::GetIter => {
                    let v = stack.pop().unwrap();
                    let st = try_vm!(self, chunk, cur, self.make_iter_state(v));
                    iters.push(st);
                }
                Instr::ForNext(end) => {
                    self.steps += 1;
                    if self.steps > self.step_limit {
                        return Err(self.vm_error(
                            chunk,
                            cur,
                            NyxError::runtime_error("step limit exceeded; possible infinite loop"),
                            false,
                        ));
                    }
                    let outcome = match iters.last_mut().unwrap() {
                        IterState::Range { next, stop, step } => {
                            let cur_v = *next;
                            let done = if *step > 0 {
                                cur_v >= *stop
                            } else if *step < 0 {
                                cur_v <= *stop
                            } else {
                                true
                            };
                            if done {
                                None
                            } else {
                                *next = match cur_v.checked_add(*step) {
                                    Some(n) => n,
                                    None => *stop,
                                };
                                Some(Value::Int(cur_v))
                            }
                        }
                        IterState::List { items, idx } => {
                            let b = items.borrow();
                            if *idx < b.len() {
                                let v = b[*idx].clone();
                                *idx += 1;
                                Some(v)
                            } else {
                                None
                            }
                        }
                        IterState::Tuple { items, idx } => {
                            if *idx < items.len() {
                                let v = items[*idx].clone();
                                *idx += 1;
                                Some(v)
                            } else {
                                None
                            }
                        }
                        IterState::Str { s, byte } => {
                            if *byte < s.len() {
                                let ch = s[*byte..].chars().next().unwrap();
                                *byte += ch.len_utf8();
                                Some(Value::str(&ch.to_string()))
                            } else {
                                None
                            }
                        }
                        IterState::Bytes { bytes, idx } => {
                            if *idx < bytes.len() {
                                let v = Value::Int(bytes[*idx] as i64);
                                *idx += 1;
                                Some(v)
                            } else {
                                None
                            }
                        }
                        IterState::Items { items, idx } => {
                            if *idx < items.len() {
                                let v = items[*idx].clone();
                                *idx += 1;
                                Some(v)
                            } else {
                                None
                            }
                        }
                        IterState::Streaming { iter, done } => {
                            if *done {
                                None
                            } else {
                                match self.next_via_protocol(iter) {
                                    Ok(Some(v)) => Some(v),
                                    Ok(None) => {
                                        *done = true;
                                        None
                                    }
                                    Err(e) => {
                                        return Err(self.vm_error(chunk, cur, e, false));
                                    }
                                }
                            }
                        }
                    };
                    match outcome {
                        Some(v) => stack.push(v),
                        None => {
                            iters.pop();
                            ip = end as usize;
                        }
                    }
                }
                Instr::PopIter => {
                    iters.pop();
                }
                Instr::Return => {
                    let v = stack.pop().unwrap();
                    return Ok(v);
                }
                Instr::ExecStmt(idx) => {
                    let stmt = &chunk.stmts[idx as usize];
                    let scope = env.unwrap();
                    match self.exec_stmt(stmt, scope) {
                        Ok(Control::Normal) => {}
                        Ok(Control::Return(v)) => return Ok(v),
                        Ok(Control::Break) => {
                            let lt = chunk.fallback_loops[cur];
                            if lt.break_pc == u32::MAX {
                                return Err(self.vm_error(
                                    chunk,
                                    cur,
                                    NyxError::runtime_error("'break' outside loop"),
                                    false,
                                ));
                            }
                            if lt.pop_iter {
                                iters.pop();
                            }
                            ip = lt.break_pc as usize;
                        }
                        Ok(Control::Continue) => {
                            let lt = chunk.fallback_loops[cur];
                            if lt.continue_pc == u32::MAX {
                                return Err(self.vm_error(
                                    chunk,
                                    cur,
                                    NyxError::runtime_error("'continue' not properly in loop"),
                                    false,
                                ));
                            }
                            ip = lt.continue_pc as usize;
                        }
                        Ok(Control::Suspend) => {
                            return Err(self.vm_error(
                                chunk,
                                cur,
                                NyxError::runtime_error("yield outside generator"),
                                false,
                            ));
                        }
                        Err(err) => return Err(self.vm_error(chunk, cur, err, false)),
                    }
                }
                Instr::EvalExpr(idx) => {
                    let expr = &chunk.exprs[idx as usize];
                    let v = try_vm!(self, chunk, cur, self.eval(expr, env.unwrap()));
                    stack.push(v);
                }
            }
        }
    }

    /// Compiles (once) and caches the Tier 1 chunk for a function.
    pub(crate) fn function_chunk(&mut self, func: &Rc<Function>) -> Option<Rc<Chunk>> {
        if !enabled() {
            return None;
        }
        let existing = func.vm_chunk.borrow().clone();
        if let Some(c) = existing {
            return Some(c);
        }
        let compiled = compile_function(func)?;
        *func.vm_chunk.borrow_mut() = Some(Rc::clone(&compiled));
        Some(compiled)
    }

    /// Runs a slot-mode function: parameters and locals live in a flat slot
    /// vector and no `Env` is allocated for the call.
    pub(crate) fn call_vm_slots(
        &mut self,
        func: &Rc<Function>,
        chunk: &Rc<Chunk>,
        args: Vec<Value>,
        kw: Vec<(String, Value)>,
    ) -> Result<Value, NyxError> {
        self.call_depth += 1;
        self.qual_stack
            .push(crate::interp::QualFrame::Function(Rc::clone(func)));
        self.call_stack.push(Rc::clone(func));
        let saved_gen_run = self.gen_run.take();
        let mut slots = self
            .slot_pool
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(chunk.num_slots as usize));
        slots.resize(chunk.num_slots as usize, None);
        for s in slots.iter_mut() {
            *s = None;
        }
        let result = (|| -> Result<Value, NyxError> {
            bind_params_slots(func, args, kw, &mut slots)?;
            let globals = if chunk.uses_globals {
                Some(func.closure.global_env())
            } else {
                None
            };
            self.run_chunk(chunk, Some(&func.closure), &mut slots, globals.as_ref())
        })();
        for s in slots.iter_mut() {
            *s = None;
        }
        if self.slot_pool.len() < 64 {
            self.slot_pool.push(slots);
        }
        self.gen_run = saved_gen_run;
        self.call_stack.pop();
        self.qual_stack.pop();
        self.call_depth -= 1;
        result
    }
}

/// Binds arguments to slot-mode parameters, mirroring `Interp::bind_params`
/// (including its error messages) for the parameter kinds slot mode accepts.
fn bind_params_slots(
    func: &Rc<Function>,
    args: Vec<Value>,
    kw: Vec<(String, Value)>,
    slots: &mut [Option<Value>],
) -> Result<(), NyxError> {
    let nparams = func.params.len();
    // Fast path: exact positional call with no keyword arguments.
    if kw.is_empty() && args.len() == nparams {
        let all_positional = func
            .params
            .iter()
            .all(|p| matches!(p.kind, ParamKind::Normal | ParamKind::PositionalOnly));
        if all_positional {
            for (i, a) in args.into_iter().enumerate() {
                slots[i] = Some(a);
            }
            return Ok(());
        }
    }
    let mut pos_index = 0usize;
    let mut kw = kw;
    let mut missing: Vec<String> = Vec::new();
    for (i, p) in func.params.iter().enumerate() {
        match p.kind {
            ParamKind::KeywordOnly => {
                if let Some(pos) = kw.iter().position(|(n, _)| n == &p.name) {
                    let (_, v) = kw.remove(pos);
                    slots[i] = Some(v);
                } else if let Some(default) = &func.defaults[i] {
                    slots[i] = Some(default.clone());
                } else {
                    return Err(NyxError::type_error(format!(
                        "{}() missing required keyword-only argument: '{}'",
                        func.qualname, p.name
                    )));
                }
            }
            ParamKind::Normal | ParamKind::PositionalOnly => {
                if pos_index < args.len() {
                    if kw.iter().any(|(n, _)| n == &p.name) {
                        return Err(NyxError::type_error(format!(
                            "{}() got multiple values for argument '{}'",
                            func.qualname, p.name
                        )));
                    }
                    slots[i] = Some(args[pos_index].clone());
                    pos_index += 1;
                } else if let Some(pos) = kw.iter().position(|(n, _)| n == &p.name) {
                    if p.kind == ParamKind::PositionalOnly {
                        return Err(NyxError::type_error(format!(
                            "{}() got some positional-only arguments passed as keyword arguments: '{}'",
                            func.qualname, p.name
                        )));
                    }
                    let (_, v) = kw.remove(pos);
                    slots[i] = Some(v);
                } else if let Some(default) = &func.defaults[i] {
                    slots[i] = Some(default.clone());
                } else {
                    missing.push(p.name.clone());
                }
            }
            _ => unreachable!("slot mode excludes varargs/kwargs"),
        }
    }
    if !missing.is_empty() {
        let names = match missing.len() {
            1 => format!("'{}'", missing[0]),
            2 => format!("'{}' and '{}'", missing[0], missing[1]),
            _ => {
                let head: Vec<String> = missing[..missing.len() - 1]
                    .iter()
                    .map(|n| format!("'{}'", n))
                    .collect();
                format!("{} and '{}'", head.join(", "), missing[missing.len() - 1])
            }
        };
        return Err(NyxError::type_error(format!(
            "{}() missing {} required positional argument{}: {}",
            func.qualname,
            missing.len(),
            if missing.len() == 1 { "" } else { "s" },
            names
        )));
    }
    if pos_index < args.len() {
        return Err(NyxError::type_error(format!(
            "{}() takes {} positional arguments but {} were given",
            func.qualname,
            pos_index,
            args.len()
        )));
    }
    if !kw.is_empty() {
        let names: Vec<String> = kw.iter().map(|(n, _)| n.clone()).collect();
        return Err(NyxError::type_error(format!(
            "{}() got an unexpected keyword argument '{}'",
            func.qualname,
            names.join("', '")
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nyx_frontend::source::SourceFile;

    fn run_program(src: &str) -> (String, Interp) {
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
        let mut interp = Interp::new(file.clone());
        interp.run_body(&parsed.module.body).expect("program runs");
        (String::from_utf8_lossy(&interp.stdout).to_string(), interp)
    }

    fn function_chunk(interp: &Interp, name: &str) -> Rc<Chunk> {
        match interp.globals.get(name).expect("function exists") {
            Value::Function(f) => f
                .vm_chunk
                .borrow()
                .clone()
                .expect("function was compiled to a chunk"),
            _ => panic!("{} is not a function", name),
        }
    }

    fn chunk_of(instrs: Vec<Instr>, slot_mode: bool) -> Chunk {
        let n = instrs.len();
        Chunk {
            instrs: UnsafeCell::new(instrs),
            constants: Vec::new(),
            names: Vec::new(),
            spans: vec![Span::default(); n],
            stmts: Vec::new(),
            exprs: Vec::new(),
            feedback: (0..n).map(|_| Cell::new(0)).collect(),
            fallback_loops: vec![LoopTargets::default(); n],
            num_slots: 0,
            slot_mode,
            param_count: 0,
            local_names: Vec::new(),
            uses_globals: false,
            name: "test".to_string(),
        }
    }

    // ---- verifier ---------------------------------------------------------

    #[test]
    fn verifier_rejects_empty_chunk() {
        let c = chunk_of(vec![], false);
        assert!(verify_chunk(&c).is_err());
    }

    #[test]
    fn verifier_rejects_out_of_range_jump() {
        let c = chunk_of(vec![Instr::Jump(5), Instr::None, Instr::Return], false);
        assert!(verify_chunk(&c).is_err());
    }

    #[test]
    fn verifier_rejects_stack_underflow() {
        let c = chunk_of(vec![Instr::Pop, Instr::None, Instr::Return], false);
        assert!(verify_chunk(&c).is_err());
    }

    #[test]
    fn verifier_rejects_inconsistent_stack_at_merge() {
        // 0: True (sp 1); 1: JumpIfFalse(5) -> sp 0 at 5, fallthrough sp 0
        // 2: Int(1) (sp 1); 3: Int(2) (sp 2); 4: Jump(6) -> sp 2 at 6
        // 5: Int(3) (sp 1); 6: Pop -> reached with sp 2 and sp 1
        let c = chunk_of(
            vec![
                Instr::True,
                Instr::JumpIfFalse(5),
                Instr::Int(1),
                Instr::Int(2),
                Instr::Jump(6),
                Instr::Int(3),
                Instr::Pop,
                Instr::None,
                Instr::Return,
            ],
            false,
        );
        let err = verify_chunk(&c).expect_err("inconsistent merge must be rejected");
        assert!(err.contains("inconsistent stack state"), "{}", err);
    }

    #[test]
    fn verifier_accepts_a_consistent_merge() {
        let c = chunk_of(
            vec![
                Instr::True,
                Instr::JumpIfFalse(4),
                Instr::Int(1),
                Instr::Jump(5),
                Instr::Int(2),
                Instr::Pop,
                Instr::None,
                Instr::Return,
            ],
            false,
        );
        assert!(verify_chunk(&c).is_ok());
    }

    #[test]
    fn verifier_rejects_for_next_without_iterator() {
        let c = chunk_of(
            vec![Instr::ForNext(2), Instr::Pop, Instr::None, Instr::Return],
            false,
        );
        assert!(verify_chunk(&c).is_err());
    }

    #[test]
    fn verifier_rejects_slot_ops_in_env_mode() {
        let c = chunk_of(vec![Instr::LoadSlot(0), Instr::Return], false);
        assert!(verify_chunk(&c).is_err());
        let c = chunk_of(vec![Instr::LoadGlobal(0), Instr::Return], false);
        assert!(verify_chunk(&c).is_err());
    }

    #[test]
    fn verifier_rejects_fallback_in_slot_mode() {
        let c = chunk_of(vec![Instr::ExecStmt(0), Instr::None, Instr::Return], true);
        assert!(verify_chunk(&c).is_err());
        let c = chunk_of(vec![Instr::EvalExpr(0), Instr::Return], true);
        assert!(verify_chunk(&c).is_err());
    }

    #[test]
    fn verifier_rejects_out_of_range_operands() {
        let c = chunk_of(vec![Instr::Const(0), Instr::Return], false);
        assert!(verify_chunk(&c).is_err());
        let c = chunk_of(vec![Instr::LoadName(0), Instr::Return], false);
        assert!(verify_chunk(&c).is_err());
        let c = chunk_of(vec![Instr::LoadSlot(0), Instr::Return], true);
        assert!(verify_chunk(&c).is_err());
        let c = chunk_of(vec![Instr::ExecStmt(0), Instr::None, Instr::Return], false);
        assert!(verify_chunk(&c).is_err());
    }

    #[test]
    fn verifier_rejects_falling_off_the_end() {
        let c = chunk_of(vec![Instr::None], false);
        assert!(verify_chunk(&c).is_err());
    }

    // ---- compilation modes ------------------------------------------------

    #[test]
    fn simple_functions_compile_to_slot_mode() {
        let (out, interp) = run_program("def add(a, b):\n    return a + b\nprint(add(2, 3))\n");
        assert_eq!(out, "5\n");
        let chunk = function_chunk(&interp, "add");
        assert!(chunk.slot_mode);
        assert_eq!(chunk.num_slots, 2);
        assert_eq!(chunk.param_count, 2);
    }

    fn module_chunk(src: &str) -> Rc<Chunk> {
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
        compile_module(&parsed.module.body).expect("module compiles")
    }

    #[test]
    fn top_level_pure_loops_are_promoted_to_slots() {
        let chunk = module_chunk("total = 0\nfor i in range(10):\n    total = total + i\n");
        assert!(!chunk.slot_mode);
        assert!(chunk.num_slots >= 2, "i and total get slots");
        let instrs: Vec<Instr> = (0..chunk.len()).map(|ip| chunk.instr(ip)).collect();
        assert!(instrs.iter().any(|i| matches!(i, Instr::IsRange)));
        assert!(instrs.iter().any(|i| matches!(i, Instr::PreloadSlot(..))));
        assert!(instrs.iter().any(|i| matches!(i, Instr::FlushSlot(..))));
        assert!(instrs.iter().any(|i| matches!(i, Instr::LoadSlot(_))));
        assert!(instrs.iter().any(|i| matches!(i, Instr::StoreSlot(_))));
    }

    #[test]
    fn top_level_loops_outside_the_pure_subset_are_not_promoted() {
        let chunk = module_chunk("out = []\nfor i in range(10):\n    out.append(i)\n");
        assert!(!chunk.slot_mode);
        assert_eq!(chunk.num_slots, 0);
        let instrs: Vec<Instr> = (0..chunk.len()).map(|ip| chunk.instr(ip)).collect();
        assert!(!instrs.iter().any(|i| matches!(i, Instr::PreloadSlot(..))));
    }

    #[test]
    fn functions_with_try_use_env_mode_and_keep_semantics() {
        let (out, interp) = run_program(
            "def safe(x):\n    try:\n        return 10 // x\n    except ZeroDivisionError:\n        return -1\nprint(safe(2), safe(0))\n",
        );
        assert_eq!(out, "5 -1\n");
        let chunk = function_chunk(&interp, "safe");
        assert!(!chunk.slot_mode);
    }

    #[test]
    fn generators_stay_on_the_tree_walker() {
        let (out, interp) = run_program(
            "def gen(n):\n    for i in range(n):\n        yield i * i\nprint(list(gen(4)))\n",
        );
        assert_eq!(out, "[0, 1, 4, 9]\n");
        match interp.globals.get("gen").expect("gen exists") {
            Value::Function(f) => assert!(f.vm_chunk.borrow().is_none()),
            _ => panic!("gen is not a function"),
        }
    }

    #[test]
    fn loops_break_continue_and_else() {
        let src = "def f():\n    out = []\n    for i in range(10):\n        if i == 2:\n            continue\n        if i == 6:\n            break\n        out.append(i)\n    else:\n        out.append(99)\n    j = 0\n    while j < 3:\n        j += 1\n    return out, j\nprint(f())\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "([0, 1, 3, 4, 5], 3)\n");
        assert!(function_chunk(&interp, "f").slot_mode);
    }

    #[test]
    fn for_else_runs_when_the_iterator_is_exhausted() {
        let src = "def f():\n    out = []\n    for i in range(3):\n        out.append(i)\n    else:\n        out.append(99)\n    return out\nprint(f())\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "[0, 1, 2, 99]\n");
        assert!(function_chunk(&interp, "f").slot_mode);
    }

    #[test]
    fn chained_comparisons_and_slices() {
        let src = "def f(a, b, c):\n    ok = a < b < c\n    xs = [0, 1, 2, 3, 4, 5]\n    return ok, xs[1:5:2], xs[::-1]\nprint(f(1, 2, 3))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "(True, [1, 3], [5, 4, 3, 2, 1, 0])\n");
        assert!(function_chunk(&interp, "f").slot_mode);
    }

    #[test]
    fn short_circuit_boolean_operators() {
        let src =
            "def f(a, b):\n    return a and b, a or b\nprint(f(0, 5), f(3, 5), f(0, 0), f(3, 0))\n";
        let (out, _) = run_program(src);
        assert_eq!(out, "(0, 5) (5, 3) (0, 0) (0, 3)\n");
    }

    #[test]
    fn global_declarations_write_the_module_scope() {
        let src = "count = 0\ndef bump(n):\n    global count\n    count = count + n\n    return count\nprint(bump(2), bump(3), count)\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "2 5 5\n");
        let chunk = function_chunk(&interp, "bump");
        assert!(chunk.slot_mode);
        assert!(chunk.uses_globals);
    }

    #[test]
    fn unbound_local_reads_outer_scope_like_the_tree_walker() {
        let src = "x = 40\ndef f():\n    y = x + 2\n    x = 1\n    return y\nprint(f())\n";
        let (out, _) = run_program(src);
        assert_eq!(out, "42\n");
    }

    #[test]
    fn closures_fall_back_to_env_mode() {
        let src = "def outer(a):\n    def inner(b):\n        return a + b\n    return inner(10)\nprint(outer(5))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "15\n");
        let chunk = function_chunk(&interp, "outer");
        assert!(!chunk.slot_mode);
    }

    #[test]
    fn collection_literals_deduplicate_like_the_interpreter() {
        let src = "def f():\n    s = {1, 2, 2, 3}\n    d = {1: 'a', 2: 'b', 1: 'c'}\n    return len(s), d[1], len(d)\nprint(f())\n";
        let (out, _) = run_program(src);
        assert_eq!(out, "(3, 'c', 2)\n");
    }

    #[test]
    fn slot_mode_binds_defaults_and_keywords() {
        let src = "def f(a, b=10, *, c=100):\n    return a + b + c\nprint(f(1), f(1, 2), f(1, c=5), f(a=1, b=2, c=3))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "111 103 16 6\n");
        assert!(function_chunk(&interp, "f").slot_mode);
    }

    #[test]
    fn slot_mode_arity_errors_match_the_interpreter() {
        let file = SourceFile::new(
            "test.nyx".to_string(),
            "def f(a, b):\n    return a + b\nf(1)\n".to_string(),
            nyx_frontend::Dialect::Nyxo,
        );
        let parsed = nyx_frontend::parse(&file);
        let mut interp = Interp::new(file.clone());
        let err = interp.run_body(&parsed.module.body).expect_err("must fail");
        assert_eq!(err.class, "TypeError");
        assert!(
            err.message
                .contains("f() missing 1 required positional argument: 'b'"),
            "{}",
            err.message
        );
    }

    #[test]
    fn fallback_statements_inside_loops_propagate_break_and_continue() {
        let src = "def f():\n    out = []\n    for i in range(10):\n        try:\n            if i == 2:\n                continue\n            if i == 5:\n                break\n            out.append(i)\n        finally:\n            pass\n    return out\nprint(f())\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "[0, 1, 3, 4]\n");
        let chunk = function_chunk(&interp, "f");
        assert!(!chunk.slot_mode);
    }

    #[test]
    fn vm_errors_carry_traceback_frames() {
        let file = SourceFile::new(
            "test.nyx".to_string(),
            "def f():\n    return 1 // 0\nf()\n".to_string(),
            nyx_frontend::Dialect::Nyxo,
        );
        let parsed = nyx_frontend::parse(&file);
        let mut interp = Interp::new(file.clone());
        let err = interp.run_body(&parsed.module.body).expect_err("must fail");
        let rendered = crate::render_error(&file, &err);
        assert!(rendered.contains("ZeroDivisionError"), "{}", rendered);
        assert!(rendered.contains("in f"), "{}", rendered);
        assert!(rendered.contains("in <module>"), "{}", rendered);
    }

    // ---- Tier 2 specialization -------------------------------------------

    #[test]
    fn tier2_patches_hot_integer_sites() {
        let src = "def add(a, b):\n    return a + b\ns = 0\nfor i in range(50):\n    s = add(s, i)\nprint(s)\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "1225\n");
        let chunk = function_chunk(&interp, "add");
        let instrs = chunk.instrs_snapshot();
        assert!(
            instrs
                .iter()
                .any(|i| matches!(i, Instr::BinaryInt(BinOp::Add))),
            "{:?}",
            instrs
        );
    }

    #[test]
    fn tier2_deoptimizes_on_overflow_and_keeps_bigint_semantics() {
        let src = "def add(a, b):\n    return a + b\ns = 0\nfor i in range(100):\n    s = add(s, i)\nprint(s)\nprint(add(9223372036854775807, 1))\nprint(add(1, 2))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "4950\n9223372036854775808\n3\n");
        let chunk = function_chunk(&interp, "add");
        let instrs = chunk.instrs_snapshot();
        assert!(
            instrs
                .iter()
                .any(|i| matches!(i, Instr::Binary(BinOp::Add))),
            "{:?}",
            instrs
        );
        assert!(!instrs.iter().any(|i| matches!(i, Instr::BinaryInt(_))));
    }

    #[test]
    fn tier2_deoptimizes_on_non_integer_operands() {
        let src = "def add(a, b):\n    return a + b\ns = 0\nfor i in range(50):\n    s = add(s, i)\nprint(s)\nprint(add('a', 'b'))\nprint(add(1.5, 2.5))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "1225\nab\n4.0\n");
        let chunk = function_chunk(&interp, "add");
        let instrs = chunk.instrs_snapshot();
        assert!(instrs
            .iter()
            .any(|i| matches!(i, Instr::Binary(BinOp::Add))));
        assert!(!instrs.iter().any(|i| matches!(i, Instr::BinaryInt(_))));
    }

    #[test]
    fn tier2_specializes_comparisons_and_deoptimizes() {
        let src = "def lt(a, b):\n    return a < b\nn = 0\nfor i in range(50):\n    if lt(i, 25):\n        n += 1\nprint(n, lt('a', 'b'))\n";
        let (out, interp) = run_program(src);
        assert_eq!(out, "25 True\n");
        let chunk = function_chunk(&interp, "lt");
        let instrs = chunk.instrs_snapshot();
        assert!(instrs
            .iter()
            .any(|i| matches!(i, Instr::Compare(CmpOp::Lt))));
        assert!(!instrs.iter().any(|i| matches!(i, Instr::CompareInt(_))));
    }

    #[test]
    fn tier2_floor_division_and_modulo_follow_python_signs() {
        let src = "def f(a, b):\n    return a // b, a % b\nfor i in range(20):\n    f(i + 1, 3)\nprint(f(-7, 3), f(7, -3), f(-7, -3))\n";
        let (out, _) = run_program(src);
        assert_eq!(out, "(-3, 2) (-3, -2) (2, -1)\n");
    }
}
