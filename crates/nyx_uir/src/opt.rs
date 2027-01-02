//! Coordinated scalar / tensor / cross-domain optimizer for UIR.
//!
//! Passes are deliberately explicit and each one reports how many changes it
//! made so benchmarks and reports can show measured, not claimed, effects:
//!
//! * scalar constant folding/propagation, copy propagation, algebraic
//!   simplification and strength reduction,
//! * branch simplification and unreachable-block elimination,
//! * tensor constant folding and view simplification (reshape/transpose/
//!   permute/flatten/broadcast) and redundant device-transfer elimination,
//! * dtype-homogeneous F32/F64 elementwise region fusion into
//!   `FusedElementwise` (F32 fusion is bit-identical to the unfused F32 chain;
//!   F64 fusion evaluates in f64 and rounds once to the output dtype),
//! * `MatMul` + broadcast `Add` fusion into `MatMulBias`, and a following
//!   elementwise unary activation (or elementwise-fused `act(add(matmul, bias))`
//!   expression) into `MatMulBiasAct`, bit-identical to the unfused chain and
//!   letting the CPU GEMM apply bias and activation in the epilogue,
//! * `TensorScalar Mul` + `Softmax` fusion into `SoftmaxScaled`, which is
//!   bit-identical to the unfused multiply-then-softmax chain and fuses the
//!   multiply into the contiguous f32 last-axis softmax row kernels,
//! * dominance-aware in-block common subexpression elimination,
//! * dead-code elimination and liveness/interference-based buffer-slot reuse.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use nyx_tensor::{DType, Tensor};

use crate::eval::{eval_bin, eval_cast, eval_cmp, eval_un, execute_tensor_inst, parse_bigint};
use crate::ir::*;
use crate::types::infer_inst_type;
use crate::verify::verify;
use crate::{Result, UirError};

/// Per-module optimization statistics.  Every counter is a measured count of
/// transformations actually applied by [`optimize`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OptReport {
    pub constant_folds: usize,
    pub copy_propagations: usize,
    pub algebraic_simplifications: usize,
    pub strength_reductions: usize,
    pub branches_simplified: usize,
    pub unreachable_blocks_removed: usize,
    pub cse_eliminated: usize,
    pub dead_code_eliminated: usize,
    pub tensor_constant_folds: usize,
    pub view_simplifications: usize,
    pub device_transfers_eliminated: usize,
    pub device_transfers_inserted: usize,
    pub fused_regions_created: usize,
    pub elementwise_ops_fused: usize,
    /// `matmul` results folded into a following broadcast `add` as
    /// `Inst::MatMulBias`.
    pub matmul_bias_fused: usize,
    /// `matmul + bias` chains folded together with a following elementwise
    /// unary activation into `Inst::MatMulBiasAct`.
    pub matmul_bias_act_fused: usize,
    /// `TensorScalar Mul` results folded into a following `Softmax` as
    /// `Inst::SoftmaxScaled`.
    pub softmax_scaled_fused: usize,
    pub memory_slots_reused: usize,
    pub memory_allocatable_values: usize,
    pub memory_peak_bytes: usize,
    pub memory_naive_bytes: usize,
    pub functions_processed: usize,
    pub optimizer_rounds: usize,
}

impl OptReport {
    fn progress(&self) -> usize {
        self.constant_folds
            + self.copy_propagations
            + self.algebraic_simplifications
            + self.strength_reductions
            + self.branches_simplified
            + self.unreachable_blocks_removed
            + self.cse_eliminated
            + self.dead_code_eliminated
            + self.tensor_constant_folds
            + self.view_simplifications
            + self.device_transfers_eliminated
            + self.device_transfers_inserted
            + self.fused_regions_created
            + self.elementwise_ops_fused
            + self.matmul_bias_fused
            + self.matmul_bias_act_fused
            + self.softmax_scaled_fused
    }
}

/// Run the coordinated optimizer over a verified module, then restore the
/// effect metadata and verify the result again.
pub fn optimize(module: &mut Module) -> Result<OptReport> {
    verify(module)?;
    let snapshot = module.clone();
    let mut report = OptReport::default();
    for fidx in 0..module.funcs.len() {
        let func = module.funcs[fidx].clone();
        let mut opt = FnOpt {
            module: &snapshot,
            func,
            rewrite: Vec::new(),
            deleted: Vec::new(),
            report: &mut report,
        };
        opt.init();
        opt.run()?;
        module.funcs[fidx] = opt.func;
    }
    report.functions_processed = module.funcs.len();
    module.refresh_metadata();
    verify(module)?;
    Ok(report)
}

struct FnOpt<'a, 'r> {
    module: &'a Module,
    func: Function,
    rewrite: Vec<Option<ValueId>>,
    deleted: Vec<bool>,
    report: &'r mut OptReport,
}

impl<'a, 'r> FnOpt<'a, 'r> {
    fn init(&mut self) {
        self.rewrite = vec![None; self.func.values.len()];
        self.deleted = vec![false; self.func.values.len()];
    }

    fn run(&mut self) -> Result<()> {
        for _round in 0..8 {
            let before = self.report.progress();
            self.report.optimizer_rounds += 1;
            self.canonicalize();
            self.pass_scalar()?;
            self.canonicalize();
            self.pass_tensor()?;
            self.canonicalize();
            self.pass_fuse()?;
            self.canonicalize();
            self.pass_fuse_matmul_bias()?;
            self.canonicalize();
            self.pass_fuse_matmul_bias_act()?;
            self.canonicalize();
            self.pass_fuse_softmax_scaled()?;
            self.canonicalize();
            self.pass_cse();
            self.canonicalize();
            self.pass_branches();
            self.canonicalize();
            self.pass_dce();
            if self.report.progress() == before {
                break;
            }
        }
        self.compact()?;
        let plan = plan_memory(&self.func);
        self.report.memory_slots_reused += plan.reused_values;
        self.report.memory_allocatable_values += plan.allocatable_values;
        if plan.peak_bytes > self.report.memory_peak_bytes {
            self.report.memory_peak_bytes = plan.peak_bytes;
        }
        if plan.naive_bytes > self.report.memory_naive_bytes {
            self.report.memory_naive_bytes = plan.naive_bytes;
        }
        self.func.memory = Some(plan);
        self.func.refresh_effects();
        Ok(())
    }

    fn resolve(&self, mut v: ValueId) -> ValueId {
        let limit = self.rewrite.len();
        let mut hops = 0usize;
        while hops <= limit {
            match self.rewrite.get(v as usize).and_then(|x| *x) {
                Some(r) if r != v => {
                    v = r;
                    hops += 1;
                }
                _ => break,
            }
        }
        v
    }

    fn replace(&mut self, from: ValueId, to: ValueId) {
        if from == to || self.deleted[from as usize] {
            return;
        }
        self.rewrite[from as usize] = Some(to);
        self.deleted[from as usize] = true;
    }

    fn canonicalize(&mut self) {
        for b in 0..self.func.blocks.len() {
            let mut term = self.func.blocks[b].term.clone();
            term.map_uses(&mut |u| *u = self.resolve(*u));
            self.func.blocks[b].term = term;
        }
        for v in 0..self.func.values.len() {
            if self.deleted[v] {
                continue;
            }
            let mut inst = self.func.values[v].inst.clone();
            inst.map_uses(&mut |u| *u = self.resolve(*u));
            self.func.values[v].inst = inst;
        }
    }

    fn const_of(&self, v: ValueId) -> Option<(Const, Ty)> {
        let r = self.resolve(v);
        if self.deleted.get(r as usize).copied().unwrap_or(true) {
            return None;
        }
        let val = &self.func.values[r as usize];
        match &val.inst {
            Inst::Const(c) => Some((c.clone(), val.ty.clone())),
            _ => None,
        }
    }

    fn set_const(&mut self, v: ValueId, c: Const) -> bool {
        if c.ty() != self.func.values[v as usize].ty {
            return false;
        }
        self.func.values[v as usize].inst = Inst::Const(c);
        true
    }

    fn intern_const(&mut self, block: BlockId, before: ValueId, c: Const) -> ValueId {
        let id = self.func.values.len() as ValueId;
        let ty = c.ty();
        self.func.values.push(Value {
            ty,
            inst: Inst::Const(c),
            block: Some(block),
            name: None,
        });
        self.rewrite.push(None);
        self.deleted.push(false);
        if let Some(pos) = self.func.blocks[block as usize]
            .insts
            .iter()
            .position(|x| *x == before)
        {
            self.func.blocks[block as usize].insts.insert(pos, id);
        } else {
            self.func.blocks[block as usize].insts.push(id);
        }
        id
    }

    // -----------------------------------------------------------------
    // Scalar pass
    // -----------------------------------------------------------------
    fn pass_scalar(&mut self) -> Result<()> {
        let blocks = self.func.blocks.len();
        for bi in 0..blocks {
            let ids: Vec<ValueId> = self.func.blocks[bi].insts.clone();
            for v in ids {
                if self.deleted[v as usize] {
                    continue;
                }
                let inst = self.func.values[v as usize].inst.clone();
                match inst {
                    Inst::Copy(x) => {
                        let x = self.resolve(x);
                        if x != v {
                            self.replace(v, x);
                            self.report.copy_propagations += 1;
                        }
                    }
                    Inst::Cast { value, to } => {
                        let value = self.resolve(value);
                        if let Some((c, from)) = self.const_of(value) {
                            if let Ok(out) = eval_cast(&from, &to, &c) {
                                if self.set_const(v, out) {
                                    self.report.constant_folds += 1;
                                }
                            }
                        } else {
                            // Cast to the same type is a copy.
                            let vt = self.func.values[value as usize].ty.clone();
                            if vt == to {
                                self.replace(v, value);
                                self.report.copy_propagations += 1;
                            } else if v != value {
                                self.func.values[v as usize].inst = Inst::Cast { value, to };
                            }
                        }
                    }
                    Inst::Bin { op, lhs, rhs } => {
                        let lhs = self.resolve(lhs);
                        let rhs = self.resolve(rhs);
                        self.func.values[v as usize].inst = Inst::Bin { op, lhs, rhs };
                        let vty = self.func.values[v as usize].ty.clone();
                        if let (Some((a, at)), Some((b, _))) =
                            (self.const_of(lhs), self.const_of(rhs))
                        {
                            if let Ok(c) = eval_bin(op, &at, &a, &b) {
                                if self.set_const(v, c) {
                                    self.report.constant_folds += 1;
                                    continue;
                                }
                            }
                        }
                        self.simplify_bin(v, bi as BlockId, op, lhs, rhs, &vty)?;
                    }
                    Inst::Un { op, value } => {
                        let value = self.resolve(value);
                        self.func.values[v as usize].inst = Inst::Un { op, value };
                        if let Some((a, at)) = self.const_of(value) {
                            if let Ok(c) = eval_un(op, &at, &a) {
                                if self.set_const(v, c) {
                                    self.report.constant_folds += 1;
                                    continue;
                                }
                            }
                        }
                        match op {
                            UnOp::Pos => {
                                self.replace(v, value);
                                self.report.algebraic_simplifications += 1;
                            }
                            UnOp::Neg => {
                                let inner_ty = self.func.values[value as usize].ty.clone();
                                if inner_ty == Ty::Int || inner_ty == Ty::BigInt {
                                    if let Inst::Un {
                                        op: UnOp::Neg,
                                        value: x,
                                    } = self.func.values[value as usize].inst.clone()
                                    {
                                        self.replace(v, x);
                                        self.report.algebraic_simplifications += 1;
                                    }
                                }
                            }
                            UnOp::Invert => {
                                let inner_ty = self.func.values[value as usize].ty.clone();
                                if inner_ty == Ty::Int {
                                    if let Inst::Un {
                                        op: UnOp::Invert,
                                        value: x,
                                    } = self.func.values[value as usize].inst.clone()
                                    {
                                        self.replace(v, x);
                                        self.report.algebraic_simplifications += 1;
                                    }
                                }
                            }
                            UnOp::Not => {}
                        }
                    }
                    Inst::Cmp { op, lhs, rhs } => {
                        let lhs = self.resolve(lhs);
                        let rhs = self.resolve(rhs);
                        self.func.values[v as usize].inst = Inst::Cmp { op, lhs, rhs };
                        if let (Some((a, at)), Some((b, _))) =
                            (self.const_of(lhs), self.const_of(rhs))
                        {
                            if let Ok(c) = eval_cmp(op, &at, &a, &b) {
                                if self.set_const(v, c) {
                                    self.report.constant_folds += 1;
                                    continue;
                                }
                            }
                        }
                        if lhs == rhs {
                            let ty = self.func.values[lhs as usize].ty.clone();
                            if !matches!(ty, Ty::Float32 | Ty::Float64 | Ty::Complex) {
                                let res = matches!(op, CmpOp::Eq | CmpOp::LtE | CmpOp::GtE);
                                if self.set_const(v, Const::Bool(res)) {
                                    self.report.algebraic_simplifications += 1;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn simplify_bin(
        &mut self,
        v: ValueId,
        bi: BlockId,
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
        vty: &Ty,
    ) -> Result<()> {
        let li = match self.const_of(lhs) {
            Some((Const::Int(i), _)) => Some(i),
            _ => None,
        };
        let ri = match self.const_of(rhs) {
            Some((Const::Int(i), _)) => Some(i),
            _ => None,
        };
        let lf = match self.const_of(lhs) {
            Some((Const::Float64(x), _)) => Some(x),
            _ => None,
        };
        let rf = match self.const_of(rhs) {
            Some((Const::Float64(x), _)) => Some(x),
            _ => None,
        };
        let lbig = match self.const_of(lhs) {
            Some((Const::BigInt(s), _)) => parse_bigint(&s).ok(),
            _ => None,
        };
        let rbig = match self.const_of(rhs) {
            Some((Const::BigInt(s), _)) => parse_bigint(&s).ok(),
            _ => None,
        };
        let assign_const = |this: &mut Self, c: Const, kind: usize| {
            // kind: 0 = algebraic, 1 = strength reduction
            if this.set_const(v, c) {
                if kind == 1 {
                    this.report.strength_reductions += 1;
                } else {
                    this.report.algebraic_simplifications += 1;
                }
                true
            } else {
                false
            }
        };
        match vty {
            Ty::Int => {
                match op {
                    BinOp::Add => {
                        if li == Some(0) {
                            self.replace(v, rhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if ri == Some(0) {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                    }
                    BinOp::Sub => {
                        if ri == Some(0) {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if lhs == rhs {
                            assign_const(self, Const::Int(0), 0);
                            return Ok(());
                        }
                    }
                    BinOp::Mul => {
                        if ri == Some(0) || li == Some(0) {
                            assign_const(self, Const::Int(0), 0);
                            return Ok(());
                        }
                        if ri == Some(1) {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if li == Some(1) {
                            self.replace(v, rhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if ri == Some(-1) {
                            self.func.values[v as usize].inst = Inst::Un {
                                op: UnOp::Neg,
                                value: lhs,
                            };
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if li == Some(-1) {
                            self.func.values[v as usize].inst = Inst::Un {
                                op: UnOp::Neg,
                                value: rhs,
                            };
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        // Strength reduction: x * 2^k -> x << k.
                        let shift = |x: Option<i64>| -> Option<i64> {
                            x.and_then(|k| {
                                if k >= 2 && (k as u64).is_power_of_two() {
                                    Some((k as u64).trailing_zeros() as i64)
                                } else {
                                    None
                                }
                            })
                        };
                        if let Some(k) = shift(ri) {
                            let c = self.intern_const(bi, v, Const::Int(k));
                            self.func.values[v as usize].inst = Inst::Bin {
                                op: BinOp::Shl,
                                lhs,
                                rhs: c,
                            };
                            self.report.strength_reductions += 1;
                            return Ok(());
                        }
                        if let Some(k) = shift(li) {
                            let c = self.intern_const(bi, v, Const::Int(k));
                            self.func.values[v as usize].inst = Inst::Bin {
                                op: BinOp::Shl,
                                lhs: rhs,
                                rhs: c,
                            };
                            self.report.strength_reductions += 1;
                            return Ok(());
                        }
                    }
                    BinOp::Div => {
                        if ri == Some(1) {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                    }
                    BinOp::FloorDiv => {
                        if ri == Some(1) {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                    }
                    BinOp::Mod => {
                        if matches!(ri, Some(1) | Some(-1)) {
                            assign_const(self, Const::Int(0), 0);
                            return Ok(());
                        }
                    }
                    BinOp::Pow => {
                        if ri == Some(0) {
                            assign_const(self, Const::Int(1), 0);
                            return Ok(());
                        }
                        if ri == Some(1) {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if li == Some(1) && matches!(ri, Some(k) if k >= 0) {
                            assign_const(self, Const::Int(1), 0);
                            return Ok(());
                        }
                        if li == Some(0) && matches!(ri, Some(k) if k > 0) {
                            assign_const(self, Const::Int(0), 0);
                            return Ok(());
                        }
                    }
                    BinOp::BitAnd => {
                        if lhs == rhs {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if ri == Some(0) || li == Some(0) {
                            assign_const(self, Const::Int(0), 0);
                            return Ok(());
                        }
                        if ri == Some(-1) {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if li == Some(-1) {
                            self.replace(v, rhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                    }
                    BinOp::BitOr => {
                        if lhs == rhs {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if ri == Some(0) {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if li == Some(0) {
                            self.replace(v, rhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                    }
                    BinOp::BitXor => {
                        if lhs == rhs {
                            assign_const(self, Const::Int(0), 0);
                            return Ok(());
                        }
                        if ri == Some(0) {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if li == Some(0) {
                            self.replace(v, rhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                    }
                    BinOp::Shl | BinOp::Shr => {
                        if ri == Some(0) {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                    }
                }
            }
            Ty::Float64 => match op {
                BinOp::Sub if rf == Some(0.0) => {
                    self.replace(v, lhs);
                    self.report.algebraic_simplifications += 1;
                }
                BinOp::Mul if rf == Some(1.0) => {
                    self.replace(v, lhs);
                    self.report.algebraic_simplifications += 1;
                }
                BinOp::Mul if lf == Some(1.0) => {
                    self.replace(v, rhs);
                    self.report.algebraic_simplifications += 1;
                }
                BinOp::Div if rf == Some(1.0) => {
                    self.replace(v, lhs);
                    self.report.algebraic_simplifications += 1;
                }
                _ => {}
            },
            Ty::BigInt => {
                use num_traits::Zero;
                let lz = lbig.as_ref().map(|x| x.is_zero()).unwrap_or(false);
                let rz = rbig.as_ref().map(|x| x.is_zero()).unwrap_or(false);
                let lo = lbig
                    .as_ref()
                    .map(|x| *x == num_bigint::BigInt::from(1))
                    .unwrap_or(false);
                let ro = rbig
                    .as_ref()
                    .map(|x| *x == num_bigint::BigInt::from(1))
                    .unwrap_or(false);
                match op {
                    BinOp::Add => {
                        if lz {
                            self.replace(v, rhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if rz {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                    }
                    BinOp::Sub => {
                        if rz {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if lhs == rhs {
                            assign_const(self, Const::BigInt("0".into()), 0);
                            return Ok(());
                        }
                    }
                    BinOp::Mul => {
                        if lz || rz {
                            assign_const(self, Const::BigInt("0".into()), 0);
                            return Ok(());
                        }
                        if ro {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if lo {
                            self.replace(v, rhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                    }
                    BinOp::Div | BinOp::FloorDiv => {
                        if ro {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                    }
                    BinOp::Pow => {
                        if rz {
                            assign_const(self, Const::BigInt("1".into()), 0);
                            return Ok(());
                        }
                        if ro {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                    }
                    BinOp::BitAnd => {
                        if lz || rz {
                            assign_const(self, Const::BigInt("0".into()), 0);
                            return Ok(());
                        }
                    }
                    BinOp::BitOr => {
                        if lz {
                            self.replace(v, rhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if rz {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                    }
                    BinOp::BitXor => {
                        if lz {
                            self.replace(v, rhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                        if rz {
                            self.replace(v, lhs);
                            self.report.algebraic_simplifications += 1;
                            return Ok(());
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // Tensor constant folding + view simplification
    // -----------------------------------------------------------------
    fn tensor_const(&self, v: ValueId) -> Option<Tensor> {
        let r = self.resolve(v);
        if self.deleted.get(r as usize).copied().unwrap_or(true) {
            return None;
        }
        match &self.func.values[r as usize].inst {
            Inst::TensorConst(t) => Some(t.clone()),
            _ => None,
        }
    }

    fn pass_tensor(&mut self) -> Result<()> {
        let blocks = self.func.blocks.len();
        for bi in 0..blocks {
            let ids: Vec<ValueId> = self.func.blocks[bi].insts.clone();
            for v in ids {
                if self.deleted[v as usize] {
                    continue;
                }
                let inst = self.func.values[v as usize].inst.clone();
                match &inst {
                    Inst::Reshape { value, shape } => {
                        let value = self.resolve(*value);
                        let tty = self.func.values[v as usize].ty.tensor().cloned();
                        let oty = self.func.values[value as usize].ty.tensor().cloned();
                        if let (Some(t), Some(o)) = (tty, oty) {
                            if t.shape == o.shape {
                                self.replace(v, value);
                                self.report.view_simplifications += 1;
                                continue;
                            }
                            if let Inst::Reshape { value: inner, .. } =
                                self.func.values[value as usize].inst.clone()
                            {
                                let inner = self.resolve(inner);
                                let ivty = self.func.values[inner as usize].ty.clone();
                                let cand = Inst::Reshape {
                                    value: inner,
                                    shape: shape.clone(),
                                };
                                if let Ok(cty) = infer_inst_type(self.module, &self.func, &cand) {
                                    if cty == self.func.values[v as usize].ty {
                                        let _ = ivty;
                                        self.func.values[v as usize].inst = cand;
                                        self.report.view_simplifications += 1;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    Inst::Flatten { value } => {
                        let value = self.resolve(*value);
                        let tty = self.func.values[v as usize].ty.tensor().cloned();
                        let oty = self.func.values[value as usize].ty.tensor().cloned();
                        if let (Some(t), Some(o)) = (tty, oty) {
                            // Only flattening an already 1-D value is an identity;
                            // flattening a multi-dimensional tensor changes its shape
                            // and must never be replaced by its operand.
                            if t.shape.len() == 1 && o.shape.len() == 1 {
                                debug_assert_eq!(t.shape, o.shape);
                                // Replacing a value with a differently typed operand
                                // would invalidate consumers that rely on the old type.
                                if self.func.values[v as usize].ty
                                    == self.func.values[value as usize].ty
                                {
                                    self.replace(v, value);
                                    self.report.view_simplifications += 1;
                                    continue;
                                }
                            }
                            // Flattening a view through transpose/permute/broadcast
                            // would change element order or duplicate elements, so
                            // only the identity case above is simplified.
                        }
                    }
                    Inst::Transpose { value, dim0, dim1 } => {
                        let value = self.resolve(*value);
                        if dim0 == dim1 {
                            self.replace(v, value);
                            self.report.view_simplifications += 1;
                            continue;
                        }
                        if let Inst::Transpose {
                            value: inner,
                            dim0: a,
                            dim1: b,
                        } = self.func.values[value as usize].inst.clone()
                        {
                            if a == *dim0 && b == *dim1 {
                                let inner = self.resolve(inner);
                                if self.func.values[inner as usize].ty
                                    == self.func.values[v as usize].ty
                                {
                                    self.replace(v, inner);
                                    self.report.view_simplifications += 1;
                                    continue;
                                }
                            }
                        }
                    }
                    Inst::Permute { value, axes } => {
                        let value = self.resolve(*value);
                        if axes.iter().enumerate().all(|(i, a)| i == *a) {
                            self.replace(v, value);
                            self.report.view_simplifications += 1;
                            continue;
                        }
                    }
                    Inst::Broadcast { value, shape } => {
                        let value = self.resolve(*value);
                        if self.func.values[value as usize]
                            .ty
                            .tensor()
                            .map(|t| &t.shape)
                            == Some(shape)
                        {
                            self.replace(v, value);
                            self.report.view_simplifications += 1;
                            continue;
                        }
                    }
                    Inst::DeviceTransfer { value, to } => {
                        let value = self.resolve(*value);
                        let oty = self.func.values[value as usize].ty.tensor().cloned();
                        if let Some(o) = oty {
                            if o.device == *to {
                                self.replace(v, value);
                                self.report.device_transfers_eliminated += 1;
                                continue;
                            }
                            if let Inst::DeviceTransfer { value: inner, .. } =
                                self.func.values[value as usize].inst.clone()
                            {
                                let inner = self.resolve(inner);
                                let cand = Inst::DeviceTransfer {
                                    value: inner,
                                    to: *to,
                                };
                                if let Ok(cty) = infer_inst_type(self.module, &self.func, &cand) {
                                    if cty == self.func.values[v as usize].ty {
                                        self.func.values[v as usize].inst = cand;
                                        self.report.device_transfers_eliminated += 1;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }

                // Constant folding for materialising tensor kernels.
                if is_foldable_tensor_op(&inst) {
                    let uses = inst.uses();
                    let mut args = Vec::with_capacity(uses.len());
                    let mut all_const = true;
                    for u in &uses {
                        match self.tensor_const(*u) {
                            Some(t) => args.push(t),
                            None => {
                                all_const = false;
                                break;
                            }
                        }
                    }
                    if all_const {
                        let tt = match self.func.values[v as usize].ty.tensor() {
                            Some(t) => t.clone(),
                            None => continue,
                        };
                        let arg_refs: Vec<&Tensor> = args.iter().collect();
                        if let Ok(t) = execute_tensor_inst(&inst, &arg_refs, &tt.shape, tt.dtype) {
                            let cand = Inst::TensorConst(t);
                            if let Ok(cty) = infer_inst_type(self.module, &self.func, &cand) {
                                if cty == self.func.values[v as usize].ty {
                                    self.func.values[v as usize].inst = cand;
                                    self.report.tensor_constant_folds += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // Elementwise fusion
    //
    // Only dtype-homogeneous, unquantized F32 or F64 regions are fused.  For
    // F32 the fused evaluator runs each operation in f32 with the same per-op
    // kernels as the unfused tensor chain, so fusion is bit-identical.  For
    // F64 the expression is evaluated in f64 and rounded once to the output
    // dtype, which is also exact because every operand and intermediate is
    // f64.  Mixed-dtype expressions are left unfused.
    // -----------------------------------------------------------------
    fn pass_fuse(&mut self) -> Result<()> {
        let nvals = self.func.values.len();
        let mut use_counts = vec![0usize; nvals];
        for v in 0..nvals {
            if self.deleted[v] {
                continue;
            }
            let used = self.func.values[v].inst.uses();
            for u in used {
                let r = self.resolve(u) as usize;
                if r < nvals {
                    use_counts[r] += 1;
                }
            }
        }
        for b in &self.func.blocks {
            let mut term = b.term.clone();
            term.map_uses(&mut |u| {
                let r = self.resolve(*u) as usize;
                if r < nvals {
                    use_counts[r] += 1;
                }
            });
        }
        for a in &self.func.assumptions {
            match a {
                Assumption::IntRange { value, .. }
                | Assumption::Device { value, .. }
                | Assumption::Aligned { value, .. } => {
                    let r = self.resolve(*value) as usize;
                    if r < nvals {
                        use_counts[r] += 1;
                    }
                }
                Assumption::PureFunction { .. } => {}
            }
        }

        let mut inlined = vec![false; nvals];
        let blocks = self.func.blocks.len();
        // Consumers before producers so whole chains fuse into the final node.
        for bi in 0..blocks {
            let ids: Vec<ValueId> = self.func.blocks[bi].insts.clone();
            for &v in ids.iter().rev() {
                if self.deleted[v as usize] || inlined[v as usize] {
                    continue;
                }
                if use_counts.get(v as usize).copied().unwrap_or(0) == 0 {
                    continue;
                }
                let tt = match self.func.values[v as usize].ty.tensor() {
                    Some(t) => t.clone(),
                    None => continue,
                };
                let root_dtype = tt.dtype;
                if !matches!(root_dtype, DType::F32 | DType::F64) || tt.quant.is_some() {
                    continue;
                }
                if !is_fuse_op(&self.func.values[v as usize].inst) {
                    continue;
                }
                let mut inputs: Vec<ValueId> = Vec::new();
                let mut internal = 0usize;
                let expr = match self.build_expr(
                    v,
                    root_dtype,
                    &use_counts,
                    &mut inlined,
                    &mut inputs,
                    &mut internal,
                    true,
                ) {
                    Some(e) => e,
                    None => continue,
                };
                if internal < 2 {
                    continue;
                }
                let out_shape = tt.shape.clone();
                // Cost model: fuse only when every leaf input is either the
                // same shape as the output (direct contiguous scan) or a
                // scalar broadcast.  A multi-dimensional broadcast leaf makes
                // the single fused loop pay per-element index arithmetic that
                // the dedicated strided tensor kernels avoid, so leave those
                // chains unfused rather than forcing a slowdown.
                let direct_inputs = inputs.iter().all(|&u| {
                    match self
                        .func
                        .values
                        .get(self.resolve(u) as usize)
                        .map(|v| &v.ty)
                    {
                        Some(Ty::Tensor(t)) => t.shape == out_shape || t.numel() == 1,
                        _ => false,
                    }
                });
                if !direct_inputs {
                    continue;
                }
                let out_dtype = tt.dtype;
                let fused = Inst::FusedElementwise {
                    inputs,
                    expr,
                    out_shape,
                    out_dtype,
                };
                match infer_inst_type(self.module, &self.func, &fused) {
                    Ok(cty) if cty == self.func.values[v as usize].ty => {
                        self.func.values[v as usize].inst = fused;
                        self.report.fused_regions_created += 1;
                        self.report.elementwise_ops_fused += internal - 1;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // MatMul + broadcast Add -> MatMulBias fusion
    // -----------------------------------------------------------------

    /// Fuse `TensorBin Add(MatMul(a, b), bias)` into `MatMulBias` with the
    /// exact same operand order.  The matmul must be defined earlier in the
    /// same block, must have exactly one use (this add), and the add itself
    /// must be live.  Candidate validity is checked with the ordinary type
    /// inference so broadcasting, dtype promotion, device and quantization
    /// rules are identical to the unfused pair.
    ///
    /// Elementwise fusion (`pass_fuse`) runs before this pass, so an `add`
    /// that is already part of a fused elementwise expression is left there.
    /// A broadcast bias (for example a `[cols]` row vector with
    /// `numel > 1`) is declined by the elementwise cost model, so the
    /// `matmul + bias` add remains available here for F32 and F64 MLP chains.
    fn pass_fuse_matmul_bias(&mut self) -> Result<()> {
        let nvals = self.func.values.len();
        let mut use_counts = vec![0usize; nvals];
        for v in 0..nvals {
            if self.deleted[v] {
                continue;
            }
            for u in self.func.values[v].inst.uses() {
                let r = self.resolve(u) as usize;
                if r < nvals {
                    use_counts[r] += 1;
                }
            }
        }
        for b in &self.func.blocks {
            let mut term = b.term.clone();
            term.map_uses(&mut |u| {
                let r = self.resolve(*u) as usize;
                if r < nvals {
                    use_counts[r] += 1;
                }
            });
        }
        for a in &self.func.assumptions {
            match a {
                Assumption::IntRange { value, .. }
                | Assumption::Device { value, .. }
                | Assumption::Aligned { value, .. } => {
                    let r = self.resolve(*value) as usize;
                    if r < nvals {
                        use_counts[r] += 1;
                    }
                }
                Assumption::PureFunction { .. } => {}
            }
        }

        let blocks = self.func.blocks.len();
        for bi in 0..blocks {
            let ids: Vec<ValueId> = self.func.blocks[bi].insts.clone();
            for (pos, &v) in ids.iter().enumerate() {
                if self.deleted[v as usize] || use_counts[v as usize] == 0 {
                    continue;
                }
                let (add_lhs, add_rhs) = match &self.func.values[v as usize].inst {
                    Inst::TensorBin {
                        op: TensorBinOp::Add,
                        lhs,
                        rhs,
                    } => (*lhs, *rhs),
                    _ => continue,
                };
                let mat = self.resolve(add_lhs);
                let bias = self.resolve(add_rhs);
                if mat == v || bias == mat || bias == v {
                    continue;
                }
                if use_counts[mat as usize] != 1 || self.deleted[mat as usize] {
                    continue;
                }
                if self.func.values[mat as usize].block != Some(bi as BlockId) {
                    continue;
                }
                // The matmul must precede the add in this block so replacing
                // the add keeps every operand definition earlier in the block.
                let Some(mpos) = ids.iter().position(|&x| x == mat) else {
                    continue;
                };
                if mpos >= pos {
                    continue;
                }
                let (ma, mb) = match &self.func.values[mat as usize].inst {
                    Inst::MatMul { lhs, rhs } => (self.resolve(*lhs), self.resolve(*rhs)),
                    _ => continue,
                };
                let cand = Inst::MatMulBias {
                    lhs: ma,
                    rhs: mb,
                    bias,
                };
                let cur_ty = self.func.values[v as usize].ty.clone();
                match infer_inst_type(self.module, &self.func, &cand) {
                    Ok(cty) if cty == cur_ty => {
                        self.func.values[v as usize].inst = cand;
                        // Any residual reference to the old matmul value now
                        // resolves to the fused add value (which has the same
                        // value for the exact same operands).
                        self.replace(mat, v);
                        self.report.matmul_bias_fused += 1;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // MatMulBias + elementwise unary -> MatMulBiasAct fusion
    // -----------------------------------------------------------------

    /// Fuse `TensorUnary(act, MatMulBias(a, b, bias))`, a raw
    /// `TensorUnary(act, TensorBin Add(MatMul(a, b), bias))` chain, or an
    /// elementwise-fused `FusedElementwise(Unary(act, Bin(Add, Input(i),
    /// Input(j))))` whose left leaf is a single-use `MatMul` into
    /// `Inst::MatMulBiasAct`.
    ///
    /// The matmul (and raw add) must be defined earlier in the same block,
    /// have exactly one use (this chain), and the add operand order must be
    /// exactly `matmul_result, bias`: reversing it is not equivalent for NaN
    /// payload or signed-zero propagation.  Candidate validity is checked by
    /// ordinary type inference so broadcasting, dtype promotion, device and
    /// quantization rules match the unfused chain exactly.
    fn pass_fuse_matmul_bias_act(&mut self) -> Result<()> {
        let nvals = self.func.values.len();
        let mut use_counts = vec![0usize; nvals];
        for v in 0..nvals {
            if self.deleted[v] {
                continue;
            }
            for u in self.func.values[v].inst.uses() {
                let r = self.resolve(u) as usize;
                if r < nvals {
                    use_counts[r] += 1;
                }
            }
        }
        for b in &self.func.blocks {
            let mut term = b.term.clone();
            term.map_uses(&mut |u| {
                let r = self.resolve(*u) as usize;
                if r < nvals {
                    use_counts[r] += 1;
                }
            });
        }
        for a in &self.func.assumptions {
            match a {
                Assumption::IntRange { value, .. }
                | Assumption::Device { value, .. }
                | Assumption::Aligned { value, .. } => {
                    let r = self.resolve(*value) as usize;
                    if r < nvals {
                        use_counts[r] += 1;
                    }
                }
                Assumption::PureFunction { .. } => {}
            }
        }

        let blocks = self.func.blocks.len();
        for bi in 0..blocks {
            let ids: Vec<ValueId> = self.func.blocks[bi].insts.clone();
            for (pos, &v) in ids.iter().enumerate() {
                if self.deleted[v as usize] || use_counts[v as usize] == 0 {
                    continue;
                }
                // Elementwise-fused whole chain: act(add(matmul, bias)).
                let fused_leaves = match &self.func.values[v as usize].inst {
                    Inst::FusedElementwise { inputs, expr, .. } => match expr {
                        ElemExpr::Unary(act, inner) => match inner.as_ref() {
                            ElemExpr::Bin(TensorBinOp::Add, left, right) => {
                                match (left.as_ref(), right.as_ref()) {
                                    (ElemExpr::Input(i), ElemExpr::Input(j)) if i != j => {
                                        let (i, j) = (*i as usize, *j as usize);
                                        if i < inputs.len() && j < inputs.len() {
                                            Some((*act, inputs[i], inputs[j]))
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                }
                            }
                            _ => None,
                        },
                        _ => None,
                    },
                    _ => None,
                };
                if let Some((act, mat_in, bias_in)) = fused_leaves {
                    let mat = self.resolve(mat_in);
                    let bias = self.resolve(bias_in);
                    if mat as usize >= nvals || bias as usize >= nvals {
                        continue;
                    }
                    if mat == v || bias == v || mat == bias {
                        continue;
                    }
                    if self.deleted[mat as usize] || use_counts[mat as usize] != 1 {
                        continue;
                    }
                    if self.func.values[mat as usize].block != Some(bi as BlockId) {
                        continue;
                    }
                    let Some(mpos) = ids.iter().position(|&x| x == mat) else {
                        continue;
                    };
                    if mpos >= pos {
                        continue;
                    }
                    let (ma, mb) = match &self.func.values[mat as usize].inst {
                        Inst::MatMul { lhs, rhs } => (self.resolve(*lhs), self.resolve(*rhs)),
                        _ => continue,
                    };
                    if ma == v || mb == v || ma == bias || mb == bias {
                        continue;
                    }
                    let cand = Inst::MatMulBiasAct {
                        lhs: ma,
                        rhs: mb,
                        bias,
                        act,
                    };
                    let cur_ty = self.func.values[v as usize].ty.clone();
                    if let Ok(cty) = infer_inst_type(self.module, &self.func, &cand) {
                        if cty == cur_ty {
                            self.func.values[v as usize].inst = cand;
                            self.replace(mat, v);
                            self.report.matmul_bias_act_fused += 1;
                        }
                    }
                    continue;
                }
                // Raw unary over MatMulBias or add(matmul, bias).
                let (act, inner_in) = match &self.func.values[v as usize].inst {
                    Inst::TensorUnary { op, value } => (*op, *value),
                    _ => continue,
                };
                let inner = self.resolve(inner_in);
                if inner as usize >= nvals || inner == v {
                    continue;
                }
                if self.deleted[inner as usize] || use_counts[inner as usize] != 1 {
                    continue;
                }
                if self.func.values[inner as usize].block != Some(bi as BlockId) {
                    continue;
                }
                let Some(ipos) = ids.iter().position(|&x| x == inner) else {
                    continue;
                };
                if ipos >= pos {
                    continue;
                }
                let (ma, mb, bias, replace_mat) = match &self.func.values[inner as usize].inst {
                    Inst::MatMulBias { lhs, rhs, bias } => {
                        let ma = self.resolve(*lhs);
                        let mb = self.resolve(*rhs);
                        let bias = self.resolve(*bias);
                        (ma, mb, bias, None)
                    }
                    Inst::TensorBin {
                        op: TensorBinOp::Add,
                        lhs,
                        rhs,
                    } => {
                        let mat = self.resolve(*lhs);
                        let bias = self.resolve(*rhs);
                        if mat as usize >= nvals || bias as usize >= nvals {
                            continue;
                        }
                        if mat == v || bias == v || mat == inner || bias == inner || mat == bias {
                            continue;
                        }
                        if self.deleted[mat as usize] || use_counts[mat as usize] != 1 {
                            continue;
                        }
                        if self.func.values[mat as usize].block != Some(bi as BlockId) {
                            continue;
                        }
                        let Some(mpos) = ids.iter().position(|&x| x == mat) else {
                            continue;
                        };
                        if mpos >= ipos {
                            continue;
                        }
                        match &self.func.values[mat as usize].inst {
                            Inst::MatMul { lhs, rhs } => {
                                let ma = self.resolve(*lhs);
                                let mb = self.resolve(*rhs);
                                (ma, mb, bias, Some(mat))
                            }
                            _ => continue,
                        }
                    }
                    _ => continue,
                };
                if ma == v
                    || mb == v
                    || bias == v
                    || ma == inner
                    || mb == inner
                    || bias == inner
                    || ma == bias
                    || mb == bias
                {
                    continue;
                }
                let cand = Inst::MatMulBiasAct {
                    lhs: ma,
                    rhs: mb,
                    bias,
                    act,
                };
                let cur_ty = self.func.values[v as usize].ty.clone();
                if let Ok(cty) = infer_inst_type(self.module, &self.func, &cand) {
                    if cty == cur_ty {
                        self.func.values[v as usize].inst = cand;
                        if let Some(mat) = replace_mat {
                            self.replace(mat, v);
                        }
                        self.replace(inner, v);
                        self.report.matmul_bias_act_fused += 1;
                    }
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // TensorScalar Mul + Softmax -> SoftmaxScaled fusion
    // -----------------------------------------------------------------

    /// Fuse `Softmax(TensorScalar Mul(x, scale), axis)` into
    /// `Inst::SoftmaxScaled { value: x, axis, scale }` when the scalar multiply
    /// is in the same block before the softmax, has exactly one use (the
    /// softmax), and is live.  Type inference of the fused instruction must
    /// equal the old softmax type, preserving dtype promotion and axis checks.
    /// The fused op is bit-identical to the unfused chain: contiguous f32
    /// last-axis rows round each `x * scale` product inside the fused row
    /// kernels, and all other shapes/axes/dtypes use the exact unfused
    /// multiply-then-softmax fallback.
    fn pass_fuse_softmax_scaled(&mut self) -> Result<()> {
        let nvals = self.func.values.len();
        let mut use_counts = vec![0usize; nvals];
        for v in 0..nvals {
            if self.deleted[v] {
                continue;
            }
            for u in self.func.values[v].inst.uses() {
                let r = self.resolve(u) as usize;
                if r < nvals {
                    use_counts[r] += 1;
                }
            }
        }
        for b in &self.func.blocks {
            let mut term = b.term.clone();
            term.map_uses(&mut |u| {
                let r = self.resolve(*u) as usize;
                if r < nvals {
                    use_counts[r] += 1;
                }
            });
        }
        for a in &self.func.assumptions {
            match a {
                Assumption::IntRange { value, .. }
                | Assumption::Device { value, .. }
                | Assumption::Aligned { value, .. } => {
                    let r = self.resolve(*value) as usize;
                    if r < nvals {
                        use_counts[r] += 1;
                    }
                }
                Assumption::PureFunction { .. } => {}
            }
        }
        let blocks = self.func.blocks.len();
        for bi in 0..blocks {
            let ids: Vec<ValueId> = self.func.blocks[bi].insts.clone();
            for (pos, &v) in ids.iter().enumerate() {
                if self.deleted[v as usize] || use_counts[v as usize] == 0 {
                    continue;
                }
                let (soft_in, axis) = match &self.func.values[v as usize].inst {
                    Inst::Softmax { value, axis } => (*value, *axis),
                    _ => continue,
                };
                let s = self.resolve(soft_in);
                if s == v || s as usize >= nvals {
                    continue;
                }
                if self.deleted[s as usize] || use_counts[s as usize] != 1 {
                    continue;
                }
                if self.func.values[v as usize].block != Some(bi as BlockId)
                    || self.func.values[s as usize].block != Some(bi as BlockId)
                {
                    continue;
                }
                let Some(spos) = ids.iter().position(|&x| x == s) else {
                    continue;
                };
                if spos >= pos {
                    continue;
                }
                let (x, scale) = match &self.func.values[s as usize].inst {
                    Inst::TensorScalar {
                        op: TensorScalarOp::Mul,
                        value,
                        scalar,
                    } => (self.resolve(*value), *scalar),
                    _ => continue,
                };
                if x == v || x == s || x as usize >= nvals {
                    continue;
                }
                let cand = Inst::SoftmaxScaled {
                    value: x,
                    axis,
                    scale,
                };
                let cur_ty = self.func.values[v as usize].ty.clone();
                match infer_inst_type(self.module, &self.func, &cand) {
                    Ok(cty) if cty == cur_ty => {
                        self.func.values[v as usize].inst = cand;
                        self.replace(s, v);
                        self.report.softmax_scaled_fused += 1;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Lower the single-use elementwise chain rooted at `v` into an
    /// [`ElemExpr`].  Every inlined node and every leaf input must have the
    /// root's `dtype` and be unquantized, so the fused expression stays
    /// dtype-homogeneous (F32 nodes take the bit-identical all-F32 evaluator;
    /// F64 nodes take the f64 single-rounding evaluator).  Tensor constants
    /// stay as leaf inputs rather than embedding `ElemExpr::Const`, so an
    /// F32 fused node never contains an F64 constant.
    fn build_expr(
        &self,
        v: ValueId,
        dtype: DType,
        use_counts: &[usize],
        inlined: &mut [bool],
        inputs: &mut Vec<ValueId>,
        internal: &mut usize,
        force: bool,
    ) -> Option<ElemExpr> {
        let r = self.resolve(v);
        let ri = r as usize;
        let val = self.func.values.get(ri)?;
        if self.deleted.get(ri).copied().unwrap_or(true) {
            return None;
        }
        let can_inline = (force || (use_counts.get(ri).copied().unwrap_or(0) == 1 && !inlined[ri]))
            && is_fuse_op(&val.inst)
            && matches!(&val.ty, Ty::Tensor(t) if t.dtype == dtype && t.quant.is_none());
        if can_inline {
            let expr = match &val.inst {
                Inst::TensorUnary { op, value } => {
                    let child = self
                        .build_expr(*value, dtype, use_counts, inlined, inputs, internal, false)?;
                    ElemExpr::Unary(*op, Box::new(child))
                }
                Inst::TensorScalar { op, value, scalar } => {
                    let child = self
                        .build_expr(*value, dtype, use_counts, inlined, inputs, internal, false)?;
                    ElemExpr::Scalar(*op, *scalar, Box::new(child))
                }
                Inst::Clamp { value, min, max } => {
                    let child = self
                        .build_expr(*value, dtype, use_counts, inlined, inputs, internal, false)?;
                    ElemExpr::Clamp(Box::new(child), *min, *max)
                }
                Inst::TensorBin { op, lhs, rhs } => {
                    let a =
                        self.build_expr(*lhs, dtype, use_counts, inlined, inputs, internal, false)?;
                    let b =
                        self.build_expr(*rhs, dtype, use_counts, inlined, inputs, internal, false)?;
                    ElemExpr::Bin(*op, Box::new(a), Box::new(b))
                }
                _ => return None,
            };
            *internal += 1;
            inlined[ri] = true;
            Some(expr)
        } else {
            let t = match &val.ty {
                Ty::Tensor(t) => t,
                _ => return None,
            };
            if t.dtype != dtype || t.quant.is_some() {
                return None;
            }
            let idx = if let Some(pos) = inputs.iter().position(|x| *x == r) {
                pos
            } else {
                inputs.push(r);
                inputs.len() - 1
            };
            Some(ElemExpr::Input(idx as u32))
        }
    }

    // -----------------------------------------------------------------
    // CSE (within a basic block, pure removable instructions)
    // -----------------------------------------------------------------
    fn pass_cse(&mut self) {
        let blocks = self.func.blocks.len();
        for bi in 0..blocks {
            let ids: Vec<ValueId> = self.func.blocks[bi].insts.clone();
            let mut table: HashMap<String, ValueId> = HashMap::new();
            for v in ids {
                if self.deleted[v as usize] {
                    continue;
                }
                let val = &self.func.values[v as usize];
                if !cse_eligible(&val.inst) {
                    continue;
                }
                let mut inst = val.inst.clone();
                inst.map_uses(&mut |u| *u = self.resolve(*u));
                canonicalize_commutative(&mut inst);
                let key = format!("{:?}|{}", inst, ty_key(&val.ty));
                if let Some(&first) = table.get(&key) {
                    if first != v && !self.deleted[first as usize] {
                        self.replace(v, first);
                        self.report.cse_eliminated += 1;
                    }
                } else {
                    table.insert(key, v);
                }
            }
        }
    }

    // -----------------------------------------------------------------
    // Branch simplification + unreachable blocks
    // -----------------------------------------------------------------
    fn pass_branches(&mut self) {
        let nblocks = self.func.blocks.len();
        for bi in 0..nblocks {
            let term = self.func.blocks[bi].term.clone();
            if let Term::CondBr {
                cond,
                then_block,
                else_block,
            } = term
            {
                let cond = self.resolve(cond);
                let c = self.const_of(cond);
                let new_term = match c {
                    Some((Const::Bool(b), _)) => {
                        self.report.branches_simplified += 1;
                        Some(Term::Br(if b { then_block } else { else_block }))
                    }
                    _ => {
                        if then_block == else_block {
                            self.report.branches_simplified += 1;
                            Some(Term::Br(then_block))
                        } else {
                            None
                        }
                    }
                };
                if let Some(t) = new_term {
                    self.func.blocks[bi].term = t;
                }
            }
        }
        // Reachability from entry.
        let mut reach = vec![false; nblocks];
        let mut stack = vec![0u32];
        reach[0] = true;
        while let Some(b) = stack.pop() {
            for s in self.func.blocks[b as usize].term.successors() {
                if (s as usize) < nblocks && !reach[s as usize] {
                    reach[s as usize] = true;
                    stack.push(s);
                }
            }
        }
        for bi in 0..nblocks {
            if !reach[bi] {
                let mut had_live = self.func.blocks[bi].term != Term::Unreachable;
                for &v in &self.func.blocks[bi].insts {
                    if !self.deleted[v as usize] {
                        self.deleted[v as usize] = true;
                        had_live = true;
                    }
                }
                if had_live {
                    self.report.unreachable_blocks_removed += 1;
                }
                self.func.blocks[bi].term = Term::Unreachable;
            }
        }
    }

    // -----------------------------------------------------------------
    // Dead code elimination
    // -----------------------------------------------------------------
    fn pass_dce(&mut self) {
        let nvals = self.func.values.len();
        loop {
            let mut uses = vec![0usize; nvals];
            for b in &self.func.blocks {
                for &v in &b.insts {
                    if self.deleted[v as usize] {
                        continue;
                    }
                    for u in self.func.values[v as usize].inst.uses() {
                        let r = self.resolve(u) as usize;
                        if r < nvals {
                            uses[r] += 1;
                        }
                    }
                }
                let mut term = b.term.clone();
                term.map_uses(&mut |u| {
                    let r = self.resolve(*u) as usize;
                    if r < nvals {
                        uses[r] += 1;
                    }
                });
            }
            for a in &self.func.assumptions {
                match a {
                    Assumption::IntRange { value, .. }
                    | Assumption::Device { value, .. }
                    | Assumption::Aligned { value, .. } => {
                        let r = self.resolve(*value) as usize;
                        if r < nvals {
                            uses[r] += 1;
                        }
                    }
                    Assumption::PureFunction { .. } => {}
                }
            }
            let mut removed = false;
            for v in 0..nvals {
                if self.deleted[v] || uses[v] != 0 {
                    continue;
                }
                let val = &self.func.values[v];
                if matches!(val.inst, Inst::Param(_, _)) {
                    continue;
                }
                let removable = val.inst.is_removable() || matches!(val.inst, Inst::Phi(_));
                if removable && val.block.is_some() {
                    self.deleted[v] = true;
                    self.report.dead_code_eliminated += 1;
                    removed = true;
                }
            }
            if !removed {
                break;
            }
        }
    }

    // -----------------------------------------------------------------
    // Rebuild compacted function (drop deleted values/blocks, remap ids,
    // resolve phi predecessors and renumber).
    // -----------------------------------------------------------------
    fn compact(&mut self) -> Result<()> {
        self.canonicalize();
        let nblocks = self.func.blocks.len();
        let nvals = self.func.values.len();
        // Reachable blocks in BFS order (entry first).  A block's new id is
        // its position in `order_ids`.
        let mut order_ids: Vec<BlockId> = Vec::new();
        let mut bmap: Vec<Option<BlockId>> = vec![None; nblocks];
        let mut queue = std::collections::VecDeque::new();
        bmap[0] = Some(0);
        queue.push_back(0u32);
        let mut next_block: BlockId = 0;
        while let Some(b) = queue.pop_front() {
            let idx = next_block;
            next_block += 1;
            bmap[b as usize] = Some(idx);
            order_ids.push(b);
            for s in self.func.blocks[b as usize].term.successors() {
                if (s as usize) >= nblocks {
                    return Err(UirError::verify(format!(
                        "optimizer produced branch to missing block bb{}",
                        s
                    )));
                }
                if bmap[s as usize].is_none() {
                    // Reserve a slot to avoid duplicate enqueue; the real id
                    // is assigned when popped.
                    bmap[s as usize] = Some(u32::MAX);
                    queue.push_back(s);
                }
            }
        }
        // Values were set to u32::MAX only to mark "queued"; recompute the
        // final ids from pop order.
        for (idx, &old_b) in order_ids.iter().enumerate() {
            bmap[old_b as usize] = Some(idx as BlockId);
        }

        // Predecessors in new ids, old ids tracked too.
        let mut preds_old: Vec<Vec<BlockId>> = vec![Vec::new(); nblocks];
        for &b in &order_ids {
            for s in self.func.blocks[b as usize].term.successors() {
                if (s as usize) >= nblocks {
                    return Err(UirError::verify(format!(
                        "optimizer produced branch to missing block bb{}",
                        s
                    )));
                }
                preds_old[s as usize].push(b);
            }
        }

        // Value mapping: parameters keep their order first.
        let mut vmap: Vec<Option<ValueId>> = vec![None; nvals];
        let mut next: ValueId = 0;
        for p in &self.func.params {
            if vmap[*p as usize].is_some() {
                return Err(UirError::verify("duplicate parameter in function"));
            }
            vmap[*p as usize] = Some(next);
            next += 1;
        }
        for &b in &order_ids {
            for &v in &self.func.blocks[b as usize].insts {
                if self.deleted[v as usize] {
                    continue;
                }
                if vmap[v as usize].is_some() {
                    return Err(UirError::verify(format!(
                        "optimizer found value v{} defined twice",
                        v
                    )));
                }
                vmap[v as usize] = Some(next);
                next += 1;
            }
        }
        // Any live value not mapped must have been in an unreachable block
        // (already marked deleted by pass_branches); otherwise it is an error.
        for v in 0..nvals {
            if !self.deleted[v] && vmap[v].is_none() {
                return Err(UirError::verify(format!(
                    "optimizer left live value v{} outside reachable blocks",
                    v
                )));
            }
        }

        let remap_val = |u: ValueId| -> Result<ValueId> {
            let r = self.resolve(u);
            vmap.get(r as usize).and_then(|x| *x).ok_or_else(|| {
                UirError::verify(format!(
                    "optimizer removed value v{} that is still referenced",
                    r
                ))
            })
        };
        let remap_block = |b: BlockId| -> Result<BlockId> {
            bmap.get(b as usize).and_then(|x| *x).ok_or_else(|| {
                UirError::verify(format!("optimizer references removed block bb{}", b))
            })
        };

        // Build new values and blocks.
        let mut new_values: Vec<Value> = Vec::new();
        for p in &self.func.params {
            let old = &self.func.values[*p as usize];
            new_values.push(Value {
                ty: old.ty.clone(),
                inst: old.inst.clone(),
                block: None,
                name: old.name.clone(),
            });
        }
        let mut new_blocks: Vec<Block> = Vec::with_capacity(order_ids.len());
        for &old_b in &order_ids {
            let nb = new_blocks.len() as BlockId;
            let old_block = &self.func.blocks[old_b as usize];
            let mut new_insts: Vec<ValueId> = Vec::new();
            for &v in &old_block.insts {
                if self.deleted[v as usize] {
                    continue;
                }
                let old = &self.func.values[v as usize];
                let mut inst = old.inst.clone();
                if let Inst::Phi(incoming) = inst {
                    let mut rebuilt: Vec<(BlockId, ValueId)> = Vec::new();
                    for &p in &preds_old[old_b as usize] {
                        let entry =
                            incoming
                                .iter()
                                .find(|(pred, _)| *pred == p)
                                .ok_or_else(|| {
                                    UirError::verify(format!(
                                        "phi v{} lost incoming entry for predecessor bb{}",
                                        v, p
                                    ))
                                })?;
                        rebuilt.push((remap_block(p)?, remap_val(entry.1)?));
                    }
                    inst = Inst::Phi(rebuilt);
                } else {
                    let mut bad: Option<UirError> = None;
                    inst.map_uses(&mut |u| {
                        if bad.is_some() {
                            return;
                        }
                        match remap_val(*u) {
                            Ok(r) => *u = r,
                            Err(e) => bad = Some(e),
                        }
                    });
                    if let Some(e) = bad {
                        return Err(e);
                    }
                }
                let new_id = new_values.len() as ValueId;
                debug_assert_eq!(vmap[v as usize], Some(new_id));
                new_values.push(Value {
                    ty: old.ty.clone(),
                    inst,
                    block: Some(nb),
                    name: old.name.clone(),
                });
                new_insts.push(new_id);
            }
            let mut term = old_block.term.clone();
            match &mut term {
                Term::Br(b) => *b = remap_block(*b)?,
                Term::CondBr {
                    cond,
                    then_block,
                    else_block,
                } => {
                    *cond = remap_val(*cond)?;
                    *then_block = remap_block(*then_block)?;
                    *else_block = remap_block(*else_block)?;
                }
                Term::Return(Some(v)) => *v = remap_val(*v)?,
                Term::Throw(v) => *v = remap_val(*v)?,
                Term::Return(None) | Term::Unreachable => {}
            }
            new_blocks.push(Block {
                label: old_block.label.clone(),
                insts: new_insts,
                term,
            });
        }
        // Unreachable blocks must have become empty. If any block was dropped
        // while still referenced, remap_block above already errored.
        let mut new_assumptions = Vec::with_capacity(self.func.assumptions.len());
        for a in &self.func.assumptions {
            new_assumptions.push(match a {
                Assumption::IntRange { value, min, max } => Assumption::IntRange {
                    value: remap_val(*value)?,
                    min: *min,
                    max: *max,
                },
                Assumption::Device { value, device } => Assumption::Device {
                    value: remap_val(*value)?,
                    device: *device,
                },
                Assumption::Aligned { value, bytes } => Assumption::Aligned {
                    value: remap_val(*value)?,
                    bytes: *bytes,
                },
                Assumption::PureFunction { name } => {
                    Assumption::PureFunction { name: name.clone() }
                }
            });
        }
        let nparams = self.func.params.len() as ValueId;
        self.func.values = new_values;
        self.func.blocks = new_blocks;
        self.func.params = (0..nparams).collect();
        self.func.assumptions = new_assumptions;
        self.func.memory = None;
        self.rewrite = vec![None; self.func.values.len()];
        self.deleted = vec![false; self.func.values.len()];
        self.func.refresh_effects();
        Ok(())
    }
}

fn is_foldable_tensor_op(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::TensorBin { .. }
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
    )
}

fn is_fuse_op(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::TensorBin { .. }
            | Inst::TensorUnary { .. }
            | Inst::TensorScalar { .. }
            | Inst::Clamp { .. }
    )
}

fn cse_eligible(inst: &Inst) -> bool {
    // Deliberately scalar-only: tensor instructions allocate owned buffers
    // (merging them would break ownership/Free semantics), and container /
    // builtin instructions may observe mutation or allocation identity.
    match inst {
        Inst::Const(c) => !const_has_nan(c),
        Inst::Cast { .. } | Inst::Un { .. } | Inst::Cmp { .. } | Inst::Bin { .. } => true,
        _ => false,
    }
}

fn const_has_nan(c: &Const) -> bool {
    match c {
        Const::Float32(x) => x.is_nan(),
        Const::Float64(x) => x.is_nan(),
        Const::Complex(a, b) => a.is_nan() || b.is_nan(),
        _ => false,
    }
}

fn canonicalize_commutative(inst: &mut Inst) {
    let order = match inst {
        Inst::Bin { op, lhs, rhs } => {
            if matches!(
                op,
                BinOp::Add | BinOp::Mul | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor
            ) && *lhs > *rhs
            {
                std::mem::swap(lhs, rhs);
            }
            return;
        }
        Inst::Cmp { op, lhs, rhs } => {
            if matches!(op, CmpOp::Eq | CmpOp::NotEq) && *lhs > *rhs {
                std::mem::swap(lhs, rhs);
            }
            return;
        }
        Inst::TensorBin { op, lhs, rhs } => {
            if matches!(
                op,
                TensorBinOp::Add | TensorBinOp::Mul | TensorBinOp::Max | TensorBinOp::Min
            ) && *lhs > *rhs
            {
                std::mem::swap(lhs, rhs);
            }
            return;
        }
        _ => false,
    };
    let _ = order;
}

fn ty_key(ty: &Ty) -> String {
    let mut s = String::new();
    let _ = write!(s, "{}", ty);
    s
}

// ---------------------------------------------------------------------------
// Static memory planner
// ---------------------------------------------------------------------------

/// Compute a conservative liveness/interference plan for owned tensor values.
/// Values whose intervals do not overlap may share a buffer slot; the plan
/// reports naive bytes (sum of all allocatable values) and peak bytes (maximum
/// simultaneously live slot capacity).
pub fn plan_memory(func: &Function) -> MemoryPlan {
    let nb = func.blocks.len();
    let nv = func.values.len();
    let mut plan = MemoryPlan::empty(nv);
    if nb == 0 {
        return plan;
    }
    let mut defs: Vec<HashSet<ValueId>> = vec![HashSet::new(); nb];
    let mut uses: Vec<HashSet<ValueId>> = vec![HashSet::new(); nb];
    let mut last_use: HashMap<ValueId, (usize, usize)> = HashMap::new();
    let mut block_len: Vec<usize> = Vec::with_capacity(nb);

    for (b, block) in func.blocks.iter().enumerate() {
        block_len.push(block.insts.len());
        let mut defined: HashSet<ValueId> = HashSet::new();
        // Phi definitions and their incoming uses in predecessor blocks.
        for &v in &block.insts {
            match &func.values[v as usize].inst {
                Inst::Phi(incoming) => {
                    defs[b].insert(v);
                    defined.insert(v);
                    for (pred, u) in incoming {
                        let pi = *pred as usize;
                        if pi < nb {
                            uses[pi].insert(*u);
                            let key = (pi, block_len_placeholder(func, pi));
                            let entry = last_use.entry(*u).or_insert(key);
                            if key > *entry {
                                *entry = key;
                            }
                        }
                    }
                }
                _ => break,
            }
        }
        for (idx, &v) in block.insts.iter().enumerate() {
            if matches!(func.values[v as usize].inst, Inst::Phi(_)) {
                continue;
            }
            for u in func.values[v as usize].inst.uses() {
                if !defined.contains(&u) {
                    uses[b].insert(u);
                }
                let key = (b, idx);
                let entry = last_use.entry(u).or_insert(key);
                if key > *entry {
                    *entry = key;
                }
            }
            defs[b].insert(v);
            defined.insert(v);
        }
        let term_pos = (b, block.insts.len());
        let mut term = block.term.clone();
        term.map_uses(&mut |u| {
            uses[b].insert(*u);
            let entry = last_use.entry(*u).or_insert(term_pos);
            if term_pos > *entry {
                *entry = term_pos;
            }
        });
    }

    // Liveness dataflow.
    let succs: Vec<Vec<usize>> = func
        .blocks
        .iter()
        .map(|b| {
            b.term
                .successors()
                .into_iter()
                .filter(|s| (*s as usize) < nb)
                .map(|s| s as usize)
                .collect()
        })
        .collect();
    let mut live_in: Vec<HashSet<ValueId>> = vec![HashSet::new(); nb];
    let mut live_out: Vec<HashSet<ValueId>> = vec![HashSet::new(); nb];
    loop {
        let mut changed = false;
        for b in (0..nb).rev() {
            let mut out: HashSet<ValueId> = HashSet::new();
            for &s in &succs[b] {
                out.extend(live_in[s].iter().copied());
            }
            let mut in_set = uses[b].clone();
            for v in &out {
                if !defs[b].contains(v) {
                    in_set.insert(*v);
                }
            }
            if out != live_out[b] || in_set != live_in[b] {
                live_out[b] = out;
                live_in[b] = in_set;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Intervals for owned, non-constant, non-empty tensor values.
    struct Interval {
        v: ValueId,
        start: (usize, usize),
        end: (usize, usize),
        bytes: usize,
    }
    let mut intervals: Vec<Interval> = Vec::new();
    for v in 0..nv {
        let val = &func.values[v];
        let Some(db) = val.block else { continue };
        if matches!(val.inst, Inst::TensorConst(_) | Inst::Param(_, _)) {
            continue;
        }
        let Ty::Tensor(tt) = &val.ty else { continue };
        if tt.ownership != Ownership::Owned {
            continue;
        }
        let bytes = tt.byte_size();
        if bytes == 0 {
            continue;
        }
        let db = db as usize;
        if db >= nb {
            continue;
        }
        let di = func.blocks[db]
            .insts
            .iter()
            .position(|x| *x == v as ValueId)
            .unwrap_or(0);
        let start = (db, di);
        let mut end = start;
        if let Some(&lu) = last_use.get(&(v as ValueId)) {
            if lu > end {
                end = lu;
            }
        }
        let block_end = |b: usize| (b, block_len[b] + 1);
        for b in 0..nb {
            if live_in[b].contains(&(v as ValueId)) || live_out[b].contains(&(v as ValueId)) {
                let e = block_end(b);
                if e > end {
                    end = e;
                }
            }
        }
        if end < start {
            end = block_end(nb - 1);
        }
        intervals.push(Interval {
            v: v as ValueId,
            start,
            end,
            bytes,
        });
    }
    intervals.sort_by(|a, b| a.start.cmp(&b.start).then(a.end.cmp(&b.end)));

    struct SlotState {
        bytes: usize,
        end: (usize, usize),
        values: Vec<ValueId>,
    }
    let mut slots: Vec<SlotState> = Vec::new();
    let mut assigned: Vec<(usize, (usize, usize), (usize, usize), usize)> = Vec::new();
    let mut naive = 0usize;
    for iv in &intervals {
        naive += iv.bytes;
        let mut best_sufficient: Option<(usize, usize)> = None;
        let mut smallest_free: Option<(usize, usize)> = None;
        for (i, s) in slots.iter().enumerate() {
            if s.end < iv.start {
                if s.bytes >= iv.bytes && best_sufficient.map(|(_, b)| s.bytes < b).unwrap_or(true)
                {
                    best_sufficient = Some((i, s.bytes));
                }
                if smallest_free.map(|(_, b)| s.bytes < b).unwrap_or(true) {
                    smallest_free = Some((i, s.bytes));
                }
            }
        }
        let chosen = best_sufficient
            .map(|(i, _)| i)
            .or_else(|| smallest_free.map(|(i, _)| i));
        let si = match chosen {
            Some(i) => {
                let s = &mut slots[i];
                s.bytes = s.bytes.max(iv.bytes);
                s.end = iv.end;
                s.values.push(iv.v);
                i
            }
            None => {
                slots.push(SlotState {
                    bytes: iv.bytes,
                    end: iv.end,
                    values: vec![iv.v],
                });
                slots.len() - 1
            }
        };
        plan.value_slot[iv.v as usize] = Some(si);
        assigned.push((si, iv.start, iv.end, iv.bytes));
    }

    // Peak live slot capacity via sweep over interval endpoints.
    const STRIDE: u64 = 1_000_000;
    let key = |p: (usize, usize)| -> u64 { p.0 as u64 * STRIDE + p.1 as u64 };
    let mut events: Vec<(u64, i64)> = Vec::new();
    for (si, start, end, _) in &assigned {
        let cap = slots[*si].bytes as i64;
        events.push((key(*start), cap));
        events.push((key(*end) + 0, -cap));
    }
    events.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    let mut active: i64 = 0;
    let mut peak: i64 = 0;
    for (_, delta) in events {
        active += delta;
        if active > peak {
            peak = active;
        }
    }

    plan.slots = slots
        .into_iter()
        .enumerate()
        .map(|(id, s)| BufferSlot {
            id,
            bytes: s.bytes,
            constant: false,
            values: s.values,
        })
        .collect();
    plan.peak_bytes = peak.max(0) as usize;
    plan.naive_bytes = naive;
    plan.allocatable_values = intervals.len();
    plan.reused_values = intervals.len().saturating_sub(plan.slots.len());
    plan
}

fn block_len_placeholder(func: &Function, b: usize) -> usize {
    func.blocks[b].insts.len()
}
