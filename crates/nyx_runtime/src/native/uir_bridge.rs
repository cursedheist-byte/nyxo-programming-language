//! Bridge from the legacy NYXO native SSA IR to the unified UIR.
//!
//! The bridge is intentionally explicit about its scalar subset.  It maps
//! 64-bit integers, arbitrary-precision integers (`Rep::Big` -> `Ty::BigInt`),
//! booleans, `f64`, `None` and strings plus the scalar control flow and
//! instructions that the unified optimizer, interpreter and (for the I64 /
//! float / bool subset) the JIT and MASM x64 AOT backend understand.
//! Containers, classes, closures, exceptions and tensor graphs are rejected
//! with a precise reason so callers can fall back to the C backend (when a
//! compiler exists) or the tree-walking interpreter instead of receiving
//! silently wrong code.
//!
//! Legacy representation inference freely mixes `I64` and `Big` operands in
//! one instruction (the C backend converts implicitly) and leaves dead values
//! behind.  The bridge therefore
//!  * drops unreferenced values from the translated instruction stream while
//!    keeping SSA ids stable (unused ids become typed `Const(None)` slots),
//!  * inserts explicit UIR `Cast` instructions at the definition site of any
//!    operand whose type differs from the type expected by the user, and
//!  * lowers `Rep::Big` to UIR `BigInt` so the interpreter and optimizer handle
//!    arbitrary-precision programs exactly.  The native MASM/JIT backends only
//!    accept the fixed-width scalar subset and report an explicit
//!    unsupported-type error for BigInt kernels.

use std::collections::HashMap;
use std::path::Path;

use nyx_uir::asm_x64::{self, AotReport};
use nyx_uir::interp::Value as UValue;
use nyx_uir::ir as uir;
use nyx_uir::jit::{JitConfig, JitDecision, JitEngine};
use nyx_uir::opt::OptReport;

use super::ir as legacy;

/// Summary of a UIR-backend run of a program entry.
#[derive(Clone, Debug)]
pub struct UirRunSummary {
    pub value: String,
    pub decision: String,
    pub strategy: &'static str,
    pub output: String,
    pub steps: u64,
    pub uir_functions: usize,
    pub uir_blocks: usize,
    pub uir_values: usize,
}

fn unsupported(context: &str, msg: impl AsRef<str>) -> String {
    format!("UIR bridge cannot lower {}: {}", context, msg.as_ref())
}

#[derive(Clone, Debug)]
struct Sig {
    params: Vec<uir::Ty>,
    ret: uir::Ty,
}

fn map_ty(ctx: &str, ty: &legacy::Ty, rep: &legacy::Rep) -> Result<uir::Ty, String> {
    match (ty, rep) {
        (legacy::Ty::None, _) | (_, legacy::Rep::None) => Ok(uir::Ty::None),
        (legacy::Ty::Bool, _) | (_, legacy::Rep::Bool) => Ok(uir::Ty::Bool),
        (legacy::Ty::Int, legacy::Rep::I64) => Ok(uir::Ty::Int),
        (legacy::Ty::Int, legacy::Rep::Big) => Ok(uir::Ty::BigInt),
        (legacy::Ty::Int, other) => Err(unsupported(
            ctx,
            format!(
                "integer representation {:?} (only 64-bit I64 and arbitrary Big map to UIR integers)",
                other
            ),
        )),
        (legacy::Ty::Float, legacy::Rep::Float) => Ok(uir::Ty::Float64),
        (legacy::Ty::Str, legacy::Rep::Str) => Ok(uir::Ty::Str),
        (t, r) => Err(unsupported(
            ctx,
            format!("type {:?} / representation {:?}", t, r),
        )),
    }
}

fn map_bin(op: &legacy::BinOp) -> uir::BinOp {
    match op {
        legacy::BinOp::Add => uir::BinOp::Add,
        legacy::BinOp::Sub => uir::BinOp::Sub,
        legacy::BinOp::Mul => uir::BinOp::Mul,
        legacy::BinOp::Div => uir::BinOp::Div,
        legacy::BinOp::FloorDiv => uir::BinOp::FloorDiv,
        legacy::BinOp::Mod => uir::BinOp::Mod,
        legacy::BinOp::Pow => uir::BinOp::Pow,
        legacy::BinOp::LShift => uir::BinOp::Shl,
        legacy::BinOp::RShift => uir::BinOp::Shr,
        legacy::BinOp::BitOr => uir::BinOp::BitOr,
        legacy::BinOp::BitXor => uir::BinOp::BitXor,
        legacy::BinOp::BitAnd => uir::BinOp::BitAnd,
    }
}

fn map_un(op: &legacy::UnOp) -> uir::UnOp {
    match op {
        legacy::UnOp::Neg => uir::UnOp::Neg,
        legacy::UnOp::Pos => uir::UnOp::Pos,
        legacy::UnOp::Not => uir::UnOp::Not,
        legacy::UnOp::Invert => uir::UnOp::Invert,
    }
}

/// Map scalar comparisons; `is`/`is not` on scalars have the same semantics as
/// numeric/string equality in the legacy backend, while membership tests are
/// container operations and outside the scalar bridge subset.
fn map_cmp(op: &legacy::CmpOp) -> Option<uir::CmpOp> {
    Some(match op {
        legacy::CmpOp::Eq | legacy::CmpOp::Is => uir::CmpOp::Eq,
        legacy::CmpOp::NotEq | legacy::CmpOp::IsNot => uir::CmpOp::NotEq,
        legacy::CmpOp::Lt => uir::CmpOp::Lt,
        legacy::CmpOp::LtE => uir::CmpOp::LtE,
        legacy::CmpOp::Gt => uir::CmpOp::Gt,
        legacy::CmpOp::GtE => uir::CmpOp::GtE,
        _ => return None,
    })
}

fn is_numeric(ty: &uir::Ty) -> bool {
    matches!(
        ty,
        uir::Ty::Bool | uir::Ty::Int | uir::Ty::BigInt | uir::Ty::Float32 | uir::Ty::Float64
    )
}

fn can_cast(from: &uir::Ty, to: &uir::Ty) -> bool {
    is_numeric(from) && is_numeric(to)
}

/// Common numeric type for a binary/comparison operation, mirroring the
/// implicit conversions of the legacy C backend (float > bigint > int).
fn arith_common(a: &uir::Ty, b: &uir::Ty) -> Option<uir::Ty> {
    if !is_numeric(a) || !is_numeric(b) {
        return None;
    }
    if matches!(a, uir::Ty::Float64) || matches!(b, uir::Ty::Float64) {
        Some(uir::Ty::Float64)
    } else if matches!(a, uir::Ty::Float32) || matches!(b, uir::Ty::Float32) {
        Some(uir::Ty::Float32)
    } else if matches!(a, uir::Ty::BigInt) || matches!(b, uir::Ty::BigInt) {
        Some(uir::Ty::BigInt)
    } else {
        Some(uir::Ty::Int)
    }
}

fn placeholder_const(ty: &uir::Ty) -> uir::Inst {
    match ty {
        uir::Ty::Bool => uir::Inst::Const(uir::Const::Bool(false)),
        uir::Ty::Int => uir::Inst::Const(uir::Const::Int(0)),
        uir::Ty::BigInt => uir::Inst::Const(uir::Const::BigInt("0".to_string())),
        uir::Ty::Float32 => uir::Inst::Const(uir::Const::Float32(0.0)),
        uir::Ty::Float64 => uir::Inst::Const(uir::Const::Float64(0.0)),
        uir::Ty::Str => uir::Inst::Const(uir::Const::Str(String::new())),
        _ => uir::Inst::Const(uir::Const::None),
    }
}

fn mark_supported_uses(kind: &legacy::InstKind, referenced: &mut [bool]) {
    let mut mark = |v: legacy::ValueId| {
        if let Some(slot) = referenced.get_mut(v as usize) {
            *slot = true;
        }
    };
    match kind {
        legacy::InstKind::Phi(incoming) => {
            for (_, v) in incoming {
                mark(*v);
            }
        }
        legacy::InstKind::Copy(v) => mark(*v),
        legacy::InstKind::Bin { a, b, .. } | legacy::InstKind::Cmp { a, b, .. } => {
            mark(*a);
            mark(*b);
        }
        legacy::InstKind::Un { a, .. } => mark(*a),
        legacy::InstKind::Truthy { val } => mark(*val),
        legacy::InstKind::Call { args, .. } | legacy::InstKind::Builtin { args, .. } => {
            for a in args {
                mark(*a);
            }
        }
        _ => {}
    }
}

#[derive(Clone, Copy, Debug)]
enum Slot {
    /// Parameter of the function; casts are anchored at the start of bb0.
    Param,
    /// Phi node; casts are anchored after the phi group of this block.
    Phi(usize),
    /// Casts are anchored immediately after the defining value with this id.
    After(uir::ValueId),
}

struct FuncLower<'a> {
    ctx: String,
    f: &'a legacy::Func,
    sigs: &'a HashMap<String, Sig>,
    values: Vec<uir::Value>,
    orig_insts: Vec<Vec<uir::ValueId>>,
    /// Maps original legacy block ids to compacted UIR block ids; `None` marks
    /// blocks unreachable from the function entry (dropped during lowering).
    block_map: Vec<Option<uir::BlockId>>,
    slots: Vec<Option<Slot>>,
    param_casts: Vec<uir::ValueId>,
    phi_casts: Vec<Vec<uir::ValueId>>,
    casts_after: HashMap<uir::ValueId, Vec<uir::ValueId>>,
    extra_before: HashMap<uir::ValueId, Vec<uir::ValueId>>,
    cast_cache: Vec<(uir::ValueId, uir::Ty, uir::ValueId)>,
    skipped: Vec<uir::ValueId>,
}

impl<'a> FuncLower<'a> {
    fn err(&self, msg: impl AsRef<str>) -> String {
        unsupported(&self.ctx, msg)
    }

    fn uir_ty(&self, v: uir::ValueId) -> Result<uir::Ty, String> {
        self.values
            .get(v as usize)
            .map(|val| val.ty.clone())
            .ok_or_else(|| self.err(format!("value v{} out of range", v)))
    }

    fn map_block(&self, b: usize) -> Result<uir::BlockId, String> {
        self.block_map
            .get(b)
            .copied()
            .flatten()
            .ok_or_else(|| self.err(format!("reference to unreachable block bb{}", b)))
    }

    /// Return `v` converted to `to`, materialising an explicit `Cast` at the
    /// definition site of `v` when required.
    fn resolve(&mut self, v: uir::ValueId, to: &uir::Ty) -> Result<uir::ValueId, String> {
        let from = self.uir_ty(v)?;
        if &from == to {
            return Ok(v);
        }
        if let Some((_, _, id)) = self
            .cast_cache
            .iter()
            .find(|(src, target, _)| *src == v && target == to)
        {
            return Ok(*id);
        }
        if !can_cast(&from, to) {
            return Err(self.err(format!(
                "operand v{} of type {} cannot be converted to {} (outside scalar casts)",
                v, from, to
            )));
        }
        let slot = self.slots.get(v as usize).and_then(|s| *s).ok_or_else(|| {
            self.err(format!(
                "operand v{} has no definition (undefined or dead value)",
                v
            ))
        })?;
        let block = match slot {
            Slot::Param => 0u32,
            Slot::Phi(b) => b as uir::BlockId,
            Slot::After(owner) => self.values[owner as usize]
                .block
                .ok_or_else(|| self.err(format!("definition of v{} has no block", owner)))?,
        };
        let id = self.values.len() as uir::ValueId;
        self.values.push(uir::Value {
            ty: to.clone(),
            inst: uir::Inst::Cast {
                value: v,
                to: to.clone(),
            },
            block: Some(block),
            name: Some(format!("cast_v{}", v)),
        });
        self.slots.push(Some(Slot::After(id)));
        match slot {
            Slot::Param => self.param_casts.push(id),
            Slot::Phi(b) => self.phi_casts[b].push(id),
            Slot::After(owner) => self.casts_after.entry(owner).or_default().push(id),
        }
        self.cast_cache.push((v, to.clone(), id));
        Ok(id)
    }

    /// Allocate a helper instruction emitted immediately before `before`.
    fn alloc_before(
        &mut self,
        before: uir::ValueId,
        ty: uir::Ty,
        inst: uir::Inst,
    ) -> Result<uir::ValueId, String> {
        let block = self.values[before as usize].block.ok_or_else(|| {
            self.err(format!(
                "cannot place helper before v{} which has no defining block",
                before
            ))
        })?;
        let id = self.values.len() as uir::ValueId;
        self.values.push(uir::Value {
            ty,
            inst,
            block: Some(block),
            name: Some(format!("tmp_v{}", before)),
        });
        self.slots.push(Some(Slot::After(id)));
        self.extra_before.entry(before).or_default().push(id);
        Ok(id)
    }

    fn cast_to(&mut self, v: uir::ValueId, to: &uir::Ty) -> Result<uir::Inst, String> {
        let from = self.uir_ty(v)?;
        if &from == to {
            Ok(uir::Inst::Copy(v))
        } else {
            let c = self.resolve(v, to)?;
            Ok(uir::Inst::Copy(c))
        }
    }

    fn translate_value(&mut self, v: uir::ValueId, bi: usize) -> Result<uir::Inst, String> {
        let lv = v as legacy::ValueId;
        let kind = self
            .f
            .insts
            .get(&lv)
            .cloned()
            .ok_or_else(|| self.err(format!("value v{} has no instruction payload", v)))?;
        let ty = self.uir_ty(v)?;
        let vi = self
            .f
            .values
            .get(lv as usize)
            .cloned()
            .ok_or_else(|| self.err(format!("value v{} out of range", v)))?;
        Ok(match kind {
            legacy::InstKind::Phi(incoming) => {
                let mut edges = Vec::with_capacity(incoming.len());
                for (b, iv) in incoming {
                    // Predecessor edges from unreachable blocks are not part
                    // of the reachable CFG and must not survive compaction.
                    let Some(nb) = self.block_map.get(b).copied().flatten() else {
                        continue;
                    };
                    let rv = self
                        .resolve(iv as uir::ValueId, &ty)
                        .map_err(|e| format!("{} (phi edge bb{} -> bb{})", e, b, bi))?;
                    edges.push((nb, rv));
                }
                if edges.is_empty() {
                    return Err(self.err(format!(
                        "phi value v{} has no incoming edges from reachable blocks",
                        v
                    )));
                }
                uir::Inst::Phi(edges)
            }
            legacy::InstKind::ConstInt(n) => match ty {
                uir::Ty::Int => uir::Inst::Const(uir::Const::Int(n)),
                uir::Ty::BigInt => uir::Inst::Const(uir::Const::BigInt(n.to_string())),
                other => {
                    return Err(self.err(format!("ConstInt with result type {}", other)));
                }
            },
            legacy::InstKind::ConstBigInt(s) => match ty {
                uir::Ty::BigInt => uir::Inst::Const(uir::Const::BigInt(s)),
                uir::Ty::Int => {
                    let n = s.trim().parse::<i64>().map_err(|_| {
                        self.err(format!(
                            "big integer literal '{}' assigned I64 representation does not fit i64",
                            s
                        ))
                    })?;
                    uir::Inst::Const(uir::Const::Int(n))
                }
                other => {
                    return Err(self.err(format!("ConstBigInt with result type {}", other)));
                }
            },
            legacy::InstKind::ConstFloat(x) => match ty {
                uir::Ty::Float64 => uir::Inst::Const(uir::Const::Float64(x)),
                uir::Ty::Float32 => uir::Inst::Const(uir::Const::Float32(x as f32)),
                other => {
                    return Err(self.err(format!("ConstFloat with result type {}", other)));
                }
            },
            legacy::InstKind::ConstBool(b) => match ty {
                uir::Ty::Bool => uir::Inst::Const(uir::Const::Bool(b)),
                other => {
                    return Err(self.err(format!("ConstBool with result type {}", other)));
                }
            },
            legacy::InstKind::ConstStr(s) => match ty {
                uir::Ty::Str => uir::Inst::Const(uir::Const::Str(s)),
                other => {
                    return Err(self.err(format!("ConstStr with result type {}", other)));
                }
            },
            legacy::InstKind::ConstNone => uir::Inst::Const(uir::Const::None),
            legacy::InstKind::Undef => {
                return Err(self.err("Undef placeholder value is still live"));
            }
            legacy::InstKind::Copy(x) => {
                let rx = self.resolve(x as uir::ValueId, &ty)?;
                uir::Inst::Copy(rx)
            }
            legacy::InstKind::Bin { op, a, b } => {
                let at = self.uir_ty(a as uir::ValueId)?;
                let bt = self.uir_ty(b as uir::ValueId)?;
                let uop = map_bin(&op);
                if matches!(at, uir::Ty::Str) && matches!(bt, uir::Ty::Str) {
                    if !matches!(op, legacy::BinOp::Add) || !matches!(ty, uir::Ty::Str) {
                        return Err(self.err(format!(
                            "binary {:?} on str producing {} (only string concatenation lowers)",
                            op, ty
                        )));
                    }
                    let la = self.resolve(a as uir::ValueId, &ty)?;
                    let rb = self.resolve(b as uir::ValueId, &ty)?;
                    uir::Inst::Bin {
                        op: uop,
                        lhs: la,
                        rhs: rb,
                    }
                } else {
                    let common = arith_common(&at, &bt).ok_or_else(|| {
                        self.err(format!(
                            "binary {:?} between {} and {} producing {}",
                            op, at, bt, ty
                        ))
                    })?;
                    let la = self.resolve(a as uir::ValueId, &common)?;
                    let rb = self.resolve(b as uir::ValueId, &common)?;
                    if common == ty {
                        uir::Inst::Bin {
                            op: uop,
                            lhs: la,
                            rhs: rb,
                        }
                    } else if can_cast(&common, &ty) {
                        let raw = self.alloc_before(
                            v,
                            common,
                            uir::Inst::Bin {
                                op: uop,
                                lhs: la,
                                rhs: rb,
                            },
                        )?;
                        uir::Inst::Cast { value: raw, to: ty }
                    } else {
                        return Err(self.err(format!(
                            "binary {:?} computes {} but is assigned {}",
                            op, common, ty
                        )));
                    }
                }
            }
            legacy::InstKind::Un { op, a } => {
                let ra = self.resolve(a as uir::ValueId, &ty)?;
                uir::Inst::Un {
                    op: map_un(&op),
                    value: ra,
                }
            }
            legacy::InstKind::Cmp { op, a, b } => {
                if !matches!(ty, uir::Ty::Bool) {
                    return Err(self.err(format!("comparison with non-bool result type {}", ty)));
                }
                let cop = map_cmp(&op)
                    .ok_or_else(|| self.err(format!("comparison operator {:?}", op)))?;
                let at = self.uir_ty(a as uir::ValueId)?;
                let bt = self.uir_ty(b as uir::ValueId)?;
                if matches!(at, uir::Ty::None) || matches!(bt, uir::Ty::None) {
                    if matches!(at, uir::Ty::None) && matches!(bt, uir::Ty::None) {
                        return Ok(match op {
                            legacy::CmpOp::Eq | legacy::CmpOp::Is => {
                                uir::Inst::Const(uir::Const::Bool(true))
                            }
                            legacy::CmpOp::NotEq | legacy::CmpOp::IsNot => {
                                uir::Inst::Const(uir::Const::Bool(false))
                            }
                            _ => {
                                return Err(self.err(format!("ordered comparison {:?} on None", op)))
                            }
                        });
                    }
                    return Ok(match op {
                        legacy::CmpOp::Eq | legacy::CmpOp::Is => {
                            uir::Inst::Const(uir::Const::Bool(false))
                        }
                        legacy::CmpOp::NotEq | legacy::CmpOp::IsNot => {
                            uir::Inst::Const(uir::Const::Bool(true))
                        }
                        _ => {
                            return Err(self.err(format!(
                                "ordered comparison {:?} between None and {}",
                                op,
                                if matches!(at, uir::Ty::None) { bt } else { at }
                            )))
                        }
                    });
                }
                let common = if at == bt {
                    at.clone()
                } else {
                    arith_common(&at, &bt).ok_or_else(|| {
                        self.err(format!("comparison {:?} between {} and {}", op, at, bt))
                    })?
                };
                let la = self.resolve(a as uir::ValueId, &common)?;
                let rb = self.resolve(b as uir::ValueId, &common)?;
                uir::Inst::Cmp {
                    op: cop,
                    lhs: la,
                    rhs: rb,
                }
            }
            legacy::InstKind::Truthy { val } => {
                if !matches!(ty, uir::Ty::Bool) {
                    return Err(self.err(format!("truthiness with non-bool result type {}", ty)));
                }
                let vt = self.uir_ty(val as uir::ValueId)?;
                match vt {
                    uir::Ty::Bool
                    | uir::Ty::Int
                    | uir::Ty::BigInt
                    | uir::Ty::Float32
                    | uir::Ty::Float64 => {
                        let rv = self.resolve(val as uir::ValueId, &uir::Ty::Bool)?;
                        uir::Inst::Cast {
                            value: rv,
                            to: uir::Ty::Bool,
                        }
                    }
                    uir::Ty::None => uir::Inst::Const(uir::Const::Bool(false)),
                    other => {
                        return Err(self.err(format!("truthiness of {} value", other)));
                    }
                }
            }
            legacy::InstKind::Call { func, args } => {
                let sig =
                    self.sigs.get(&func).cloned().ok_or_else(|| {
                        self.err(format!("call to undefined function '{}'", func))
                    })?;
                if args.len() != sig.params.len() {
                    return Err(self.err(format!(
                        "call to '{}' passes {} argument(s), callee expects {}",
                        func,
                        args.len(),
                        sig.params.len()
                    )));
                }
                let mut nargs = Vec::with_capacity(args.len());
                for (a, p) in args.iter().zip(sig.params.iter()) {
                    nargs.push(self.resolve(*a as uir::ValueId, p)?);
                }
                if ty == sig.ret_ty() {
                    uir::Inst::Call {
                        callee: func,
                        args: nargs,
                    }
                } else if can_cast(&sig.ret_ty(), &ty) {
                    let raw = self.alloc_before(
                        v,
                        sig.ret_ty(),
                        uir::Inst::Call {
                            callee: func,
                            args: nargs,
                        },
                    )?;
                    uir::Inst::Cast { value: raw, to: ty }
                } else {
                    return Err(self.err(format!(
                        "call to '{}' returns {} but result v{} is typed {}",
                        func,
                        sig.ret_ty(),
                        v,
                        ty
                    )));
                }
            }
            legacy::InstKind::Builtin { kind, args } => match kind {
                legacy::Builtin::Print => {
                    for a in &args {
                        let at = self.uir_ty(*a as uir::ValueId)?;
                        if !matches!(
                            at,
                            uir::Ty::None
                                | uir::Ty::Bool
                                | uir::Ty::Int
                                | uir::Ty::BigInt
                                | uir::Ty::Float32
                                | uir::Ty::Float64
                                | uir::Ty::Str
                        ) {
                            return Err(self.err(format!("print argument of type {}", at)));
                        }
                    }
                    if !matches!(ty, uir::Ty::None) {
                        return Err(self.err("print with non-None result type"));
                    }
                    uir::Inst::Builtin {
                        op: uir::Builtin::Print,
                        args: args.iter().map(|a| *a as uir::ValueId).collect(),
                    }
                }
                legacy::Builtin::Abs | legacy::Builtin::AbsNum => {
                    let a = *args
                        .first()
                        .ok_or_else(|| self.err("abs with no argument"))?;
                    if args.len() != 1
                        || !matches!(
                            ty,
                            uir::Ty::Int | uir::Ty::BigInt | uir::Ty::Float32 | uir::Ty::Float64
                        )
                    {
                        return Err(self.err(format!("abs producing {}", ty)));
                    }
                    let ra = self.resolve(a as uir::ValueId, &ty)?;
                    uir::Inst::Builtin {
                        op: uir::Builtin::Abs,
                        args: vec![ra],
                    }
                }
                legacy::Builtin::Min | legacy::Builtin::Max => {
                    if args.len() != 2 {
                        return Err(self.err("min/max with non-2 arguments"));
                    }
                    if !matches!(
                        ty,
                        uir::Ty::Int | uir::Ty::BigInt | uir::Ty::Float32 | uir::Ty::Float64
                    ) {
                        return Err(self.err(format!("min/max producing {}", ty)));
                    }
                    let ra = self.resolve(args[0] as uir::ValueId, &ty)?;
                    let rb = self.resolve(args[1] as uir::ValueId, &ty)?;
                    uir::Inst::Builtin {
                        op: if matches!(kind, legacy::Builtin::Min) {
                            uir::Builtin::Min
                        } else {
                            uir::Builtin::Max
                        },
                        args: vec![ra, rb],
                    }
                }
                legacy::Builtin::RangeCond => {
                    if args.len() != 3 || !matches!(ty, uir::Ty::Bool) {
                        return Err(self.err("range_cond expects 3 integer arguments"));
                    }
                    for a in &args {
                        let at = self.uir_ty(*a as uir::ValueId)?;
                        if !matches!(at, uir::Ty::Int) {
                            return Err(self.err(format!(
                                "range_cond bound of type {} (only 64-bit loop bounds lower)",
                                at
                            )));
                        }
                    }
                    uir::Inst::Builtin {
                        op: uir::Builtin::RangeCond,
                        args: args.iter().map(|a| *a as uir::ValueId).collect(),
                    }
                }
                legacy::Builtin::IntCast => {
                    let a = *args
                        .first()
                        .ok_or_else(|| self.err("int cast with no argument"))?;
                    let from = self.uir_ty(a as uir::ValueId)?;
                    if !matches!(ty, uir::Ty::Int | uir::Ty::BigInt) || !is_numeric(&from) {
                        return Err(self.err(format!("int() from {} to {}", from, ty)));
                    }
                    self.cast_to(a as uir::ValueId, &ty)?
                }
                legacy::Builtin::FloatCast => {
                    let a = *args
                        .first()
                        .ok_or_else(|| self.err("float cast with no argument"))?;
                    let from = self.uir_ty(a as uir::ValueId)?;
                    if !matches!(ty, uir::Ty::Float32 | uir::Ty::Float64) || !is_numeric(&from) {
                        return Err(self.err(format!("float() from {} to {}", from, ty)));
                    }
                    self.cast_to(a as uir::ValueId, &ty)?
                }
                legacy::Builtin::BoolCast => {
                    let a = *args
                        .first()
                        .ok_or_else(|| self.err("bool cast with no argument"))?;
                    let from = self.uir_ty(a as uir::ValueId)?;
                    if !matches!(ty, uir::Ty::Bool) {
                        return Err(self.err(format!("bool() producing {}", ty)));
                    }
                    if matches!(from, uir::Ty::None) {
                        uir::Inst::Const(uir::Const::Bool(false))
                    } else if is_numeric(&from) {
                        self.cast_to(a as uir::ValueId, &uir::Ty::Bool)?
                    } else {
                        return Err(self.err(format!("bool() from {}", from)));
                    }
                }
                // `lower_mods` rewrites `a % b` to these positive-modulus
                // builtins only after range analysis proved `a >= 0` and
                // `b > 0`.  For such operands unsigned/single-subtraction
                // forms and floor modulo are identical, so the bridge lowers
                // them to the ordinary integer modulo instruction (which the
                // UIR interpreter, optimizer and MASM backend all implement).
                legacy::Builtin::ModPos
                | legacy::Builtin::ModPosSmall
                | legacy::Builtin::ModPosU32 => {
                    if args.len() != 2 {
                        return Err(self.err(format!(
                            "{:?} expects 2 arguments, got {}",
                            kind,
                            args.len()
                        )));
                    }
                    if !matches!(ty, uir::Ty::Int | uir::Ty::BigInt) {
                        return Err(self.err(format!(
                            "positive modulo builtin producing non-integer type {}",
                            ty
                        )));
                    }
                    let a = args[0] as uir::ValueId;
                    let b = args[1] as uir::ValueId;
                    let at = self.uir_ty(a)?;
                    let bt = self.uir_ty(b)?;
                    let common = arith_common(&at, &bt).ok_or_else(|| {
                        self.err(format!(
                            "positive modulo between {} and {} producing {}",
                            at, bt, ty
                        ))
                    })?;
                    if !matches!(common, uir::Ty::Int | uir::Ty::BigInt) {
                        return Err(self.err(format!(
                            "positive modulo between {} and {} is not an integer operation",
                            at, bt
                        )));
                    }
                    let la = self.resolve(a, &common)?;
                    let rb = self.resolve(b, &common)?;
                    let modulo = uir::Inst::Bin {
                        op: uir::BinOp::Mod,
                        lhs: la,
                        rhs: rb,
                    };
                    if common == ty {
                        modulo
                    } else if can_cast(&common, &ty) {
                        let raw = self.alloc_before(v, common, modulo)?;
                        uir::Inst::Cast { value: raw, to: ty }
                    } else {
                        return Err(self.err(format!(
                            "positive modulo computes {} but is assigned {}",
                            common, ty
                        )));
                    }
                }
                other => {
                    return Err(self.err(format!(
                        "builtin {:?} (not part of the scalar UIR bridge)",
                        other
                    )));
                }
            },
            other => {
                return Err(self.err(format!(
                    "instruction {} / {:?} (outside the scalar UIR bridge subset; value v{} rep {:?})",
                    variant_name(&other),
                    other,
                    v,
                    vi.rep
                )));
            }
        })
    }

    fn translate_term(
        &mut self,
        term: &legacy::Term,
        ret_ty: &uir::Ty,
    ) -> Result<uir::Term, String> {
        Ok(match term {
            legacy::Term::Goto(t) => uir::Term::Br(self.map_block(*t)?),
            legacy::Term::Branch {
                cond,
                then_b,
                else_b,
            } => {
                let ct = self.uir_ty(*cond as uir::ValueId)?;
                let c = if matches!(ct, uir::Ty::Bool) {
                    *cond as uir::ValueId
                } else if is_numeric(&ct) {
                    self.resolve(*cond as uir::ValueId, &uir::Ty::Bool)?
                } else {
                    return Err(self.err(format!("branch condition of type {}", ct)));
                };
                let then_block = self.map_block(*then_b)?;
                let else_block = self.map_block(*else_b)?;
                uir::Term::CondBr {
                    cond: c,
                    then_block,
                    else_block,
                }
            }
            legacy::Term::Return(None) => {
                if !matches!(ret_ty, uir::Ty::None) {
                    return Err(
                        self.err(format!("function returning {} has a bare return", ret_ty))
                    );
                }
                uir::Term::Return(None)
            }
            legacy::Term::Return(Some(v)) => {
                let rv = self.resolve(*v as uir::ValueId, ret_ty)?;
                uir::Term::Return(Some(rv))
            }
            legacy::Term::Unreachable => uir::Term::Unreachable,
        })
    }
}

impl Sig {
    fn ret_ty(&self) -> uir::Ty {
        self.ret.clone()
    }
}

fn emit_with_casts(
    list: &mut Vec<uir::ValueId>,
    v: uir::ValueId,
    casts_after: &HashMap<uir::ValueId, Vec<uir::ValueId>>,
) {
    list.push(v);
    if let Some(cs) = casts_after.get(&v) {
        for &c in cs {
            emit_with_casts(list, c, casts_after);
        }
    }
}

fn lower_func(f: &legacy::Func, sigs: &HashMap<String, Sig>) -> Result<uir::Function, String> {
    let ctx = format!("function '{}'", f.name);
    if f.is_method || f.class_name.is_some() {
        return Err(unsupported(&ctx, "class methods"));
    }
    if !f.global_refs.is_empty() {
        return Err(unsupported(&ctx, "module globals (LoadGlobal/StoreGlobal)"));
    }
    let n = f.values.len();
    let nblocks = f.blocks.len();
    if nblocks == 0 {
        return Err(unsupported(&ctx, "function has no blocks"));
    }
    if f.entry >= nblocks {
        return Err(unsupported(
            &ctx,
            format!("entry block bb{} is out of range", f.entry),
        ));
    }
    // Compact to blocks reachable from the entry.  Legacy IR can retain
    // statically unreachable blocks (for example branches folded by constant
    // propagation); UIR's verifier requires every emitted block to be
    // reachable, so unreachable blocks and their dead values/phi edges are
    // dropped here.  The reachable block order starts at the entry block
    // (compacted id 0) and otherwise preserves discovery order.
    let mut block_order: Vec<usize> = Vec::with_capacity(nblocks);
    let mut block_map: Vec<Option<uir::BlockId>> = vec![None; nblocks];
    block_order.push(f.entry);
    block_map[f.entry] = Some(0);
    let mut head = 0usize;
    while head < block_order.len() {
        let cur = block_order[head];
        head += 1;
        for succ in f.succs(cur) {
            if succ < nblocks && block_map[succ].is_none() {
                block_map[succ] = Some(block_order.len() as uir::BlockId);
                block_order.push(succ);
            }
        }
    }
    let new_nblocks = block_order.len();
    let orig_insts: Vec<Vec<uir::ValueId>> = block_order
        .iter()
        .map(|&old| {
            f.blocks[old]
                .insts
                .iter()
                .map(|v| *v as uir::ValueId)
                .collect()
        })
        .collect();

    // ---- liveness: only values used by block instructions / terminators,
    // parameters and block-defined payloads need to be translated. ----
    let mut defined = vec![false; n];
    let mut is_param = vec![false; n];
    let mut referenced = vec![false; n];
    for (_, &p) in f.param_values.iter().enumerate() {
        if (p as usize) < n {
            is_param[p as usize] = true;
        }
    }
    for &old_bi in &block_order {
        let b = &f.blocks[old_bi];
        for &v in &b.insts {
            if (v as usize) < n {
                defined[v as usize] = true;
            }
            if let Some(kind) = f.insts.get(&v) {
                if let legacy::InstKind::Phi(incoming) = kind {
                    // Only phi operands arriving from reachable predecessors
                    // are live after block compaction.
                    for (pred, pv) in incoming {
                        if block_map.get(*pred).copied().flatten().is_some() && (*pv as usize) < n {
                            referenced[*pv as usize] = true;
                        }
                    }
                } else {
                    mark_supported_uses(kind, &mut referenced);
                }
            }
        }
        match &b.term {
            legacy::Term::Branch { cond, .. } => {
                if (*cond as usize) < n {
                    referenced[*cond as usize] = true;
                }
            }
            legacy::Term::Return(Some(v)) => {
                if (*v as usize) < n {
                    referenced[*v as usize] = true;
                }
            }
            _ => {}
        }
    }

    let mut ty_of: Vec<uir::Ty> = Vec::with_capacity(n);
    let mut skipped: Vec<uir::ValueId> = Vec::new();
    for i in 0..n {
        let live = defined[i] || is_param[i] || referenced[i];
        if live {
            let t = map_ty(
                &format!("{} value v{}", ctx, i),
                &f.values[i].ty,
                &f.values[i].rep,
            )?;
            ty_of.push(t);
        } else {
            ty_of.push(uir::Ty::None);
            skipped.push(i as uir::ValueId);
        }
    }
    let ret_ty = map_ty(&format!("{} return", ctx), &f.ret_ty, &f.ret_rep)?;

    let mut values: Vec<uir::Value> = Vec::with_capacity(n);
    for i in 0..n {
        let ty = ty_of[i].clone();
        let inst = if skipped.contains(&(i as uir::ValueId)) {
            uir::Inst::Const(uir::Const::None)
        } else {
            placeholder_const(&ty)
        };
        values.push(uir::Value {
            ty,
            inst,
            block: None,
            name: f.values[i].debug_name.clone(),
        });
    }

    let mut slots: Vec<Option<Slot>> = vec![None; n];
    let mut params: Vec<uir::ValueId> = Vec::with_capacity(f.param_values.len());
    for (i, &pv) in f.param_values.iter().enumerate() {
        let id = pv as uir::ValueId;
        let name = f
            .param_names
            .get(i)
            .cloned()
            .unwrap_or_else(|| format!("arg{}", i));
        if let Some(slot) = values.get_mut(id as usize) {
            slot.inst = uir::Inst::Param(i as u32, name);
            slot.block = None;
        } else {
            return Err(unsupported(&ctx, format!("parameter v{} out of range", pv)));
        }
        slots[id as usize] = Some(Slot::Param);
        params.push(id);
    }
    for (bi, block_vals) in orig_insts.iter().enumerate() {
        for &v in block_vals {
            if (v as usize) >= n {
                return Err(unsupported(
                    &ctx,
                    format!("block {} references missing value v{}", bi, v),
                ));
            }
            let slot = match f.insts.get(&(v as legacy::ValueId)) {
                Some(legacy::InstKind::Phi(_)) => Slot::Phi(bi),
                _ => Slot::After(v),
            };
            if slots[v as usize].is_some() {
                return Err(unsupported(
                    &ctx,
                    format!("value v{} is defined more than once", v),
                ));
            }
            slots[v as usize] = Some(slot);
        }
    }
    for &d in &skipped {
        if slots[d as usize].is_some() {
            return Err(unsupported(
                &ctx,
                format!("dead value v{} collides with a live definition", d),
            ));
        }
        values[d as usize].block = Some(0);
    }

    let mut lower = FuncLower {
        ctx,
        f,
        sigs,
        values,
        orig_insts,
        block_map: block_map.clone(),
        slots,
        param_casts: Vec::new(),
        phi_casts: vec![Vec::new(); new_nblocks],
        casts_after: HashMap::new(),
        extra_before: HashMap::new(),
        cast_cache: Vec::new(),
        skipped,
    };

    for (bi, block_vals) in lower.orig_insts.clone().iter().enumerate() {
        for &v in block_vals {
            // Mark the defining block first so helper values anchored before
            // this instruction know where to live.
            lower.values[v as usize].block = Some(bi as uir::BlockId);
            let inst = lower.translate_value(v, bi)?;
            lower.values[v as usize].inst = inst;
        }
    }

    let mut terms: Vec<uir::Term> = Vec::with_capacity(new_nblocks);
    for &old_bi in &block_order {
        terms.push(lower.translate_term(&f.blocks[old_bi].term, &ret_ty)?);
    }

    let mut blocks: Vec<uir::Block> = Vec::with_capacity(new_nblocks);
    for bi in 0..new_nblocks {
        let old_bi = block_order[bi];
        let orig = &lower.orig_insts[bi];
        let mut list: Vec<uir::ValueId> = Vec::new();
        let mut idx = 0usize;
        while idx < orig.len() && matches!(lower.values[orig[idx] as usize].inst, uir::Inst::Phi(_))
        {
            list.push(orig[idx]);
            idx += 1;
        }
        if bi == 0 {
            for &c in &lower.param_casts {
                emit_with_casts(&mut list, c, &lower.casts_after);
            }
        }
        for &c in &lower.phi_casts[bi] {
            emit_with_casts(&mut list, c, &lower.casts_after);
        }
        while idx < orig.len() {
            let v = orig[idx];
            if let Some(pres) = lower.extra_before.get(&v) {
                for &r in pres {
                    emit_with_casts(&mut list, r, &lower.casts_after);
                }
            }
            emit_with_casts(&mut list, v, &lower.casts_after);
            idx += 1;
        }
        if bi == 0 {
            for &d in &lower.skipped {
                list.push(d);
            }
        }
        blocks.push(uir::Block {
            label: f.blocks[old_bi].label.clone(),
            insts: list,
            term: terms[bi].clone(),
        });
    }

    let mut func = uir::Function {
        name: f.name.clone(),
        params,
        ret_ty,
        blocks,
        values: lower.values,
        assumptions: Vec::new(),
        effects: uir::Effects::default(),
        memory: None,
    };
    func.refresh_effects();
    Ok(func)
}

fn variant_name(k: &legacy::InstKind) -> &'static str {
    match k {
        legacy::InstKind::Phi(_) => "Phi",
        legacy::InstKind::ConstInt(_) => "ConstInt",
        legacy::InstKind::ConstBigInt(_) => "ConstBigInt",
        legacy::InstKind::ConstFloat(_) => "ConstFloat",
        legacy::InstKind::ConstBool(_) => "ConstBool",
        legacy::InstKind::ConstStr(_) => "ConstStr",
        legacy::InstKind::ConstNone => "ConstNone",
        legacy::InstKind::Undef => "Undef",
        legacy::InstKind::Bin { .. } => "Bin",
        legacy::InstKind::Un { .. } => "Un",
        legacy::InstKind::Cmp { .. } => "Cmp",
        legacy::InstKind::Truthy { .. } => "Truthy",
        legacy::InstKind::LoadGlobal { .. } => "LoadGlobal",
        legacy::InstKind::StoreGlobal { .. } => "StoreGlobal",
        legacy::InstKind::Call { .. } => "Call",
        legacy::InstKind::Builtin { .. } => "Builtin",
        legacy::InstKind::MethodCall { .. } => "MethodCall",
        legacy::InstKind::AiCall { .. } => "AiCall",
        legacy::InstKind::AiMethod { .. } => "AiMethod",
        legacy::InstKind::AiFused { .. } => "AiFused",
        legacy::InstKind::MakeList { .. } => "MakeList",
        legacy::InstKind::MakeDict { .. } => "MakeDict",
        legacy::InstKind::MakeSet { .. } => "MakeSet",
        legacy::InstKind::MakeObject { .. } => "MakeObject",
        legacy::InstKind::GetAttr { .. } => "GetAttr",
        legacy::InstKind::SetAttr { .. } => "SetAttr",
        legacy::InstKind::GetItem { .. } => "GetItem",
        legacy::InstKind::SetItem { .. } => "SetItem",
        legacy::InstKind::GetItemUnchecked { .. } => "GetItemUnchecked",
        legacy::InstKind::SetItemUnchecked { .. } => "SetItemUnchecked",
        legacy::InstKind::DelItem { .. } => "DelItem",
        legacy::InstKind::BigMulLow { .. } => "BigMulLow",
        legacy::InstKind::BigAddLow { .. } => "BigAddLow",
        legacy::InstKind::BigMulSmallAddLow { .. } => "BigMulSmallAddLow",
        legacy::InstKind::BigMulAddLow { .. } => "BigMulAddLow",
        legacy::InstKind::Copy(_) => "Copy",
    }
}

/// Lower a legacy native IR module to UIR, without verifying yet.
pub fn lower_ir_to_uir(module: &legacy::IrModule) -> Result<uir::Module, String> {
    if !module.classes.is_empty() {
        return Err(unsupported(
            "module",
            "classes/objects (the current UIR bridge covers scalar functions only)",
        ));
    }
    let mod_name = format!("{}_uir", module_name(module));
    let mut out = uir::Module::new(&mod_name);
    let mut sigs: HashMap<String, Sig> = HashMap::new();
    for f in &module.funcs {
        if out.func_index(&f.name).is_some() || sigs.contains_key(&f.name) {
            return Err(unsupported(
                "module",
                format!("duplicate function name '{}'", f.name),
            ));
        }
        let mut params = Vec::with_capacity(f.param_values.len());
        for (i, pv) in f.param_values.iter().enumerate() {
            let vi = f.values.get(*pv as usize).ok_or_else(|| {
                unsupported(
                    &format!("function '{}' parameter {}", f.name, i),
                    format!("value v{} out of range", pv),
                )
            })?;
            params.push(map_ty(
                &format!("function '{}' parameter {}", f.name, i),
                &vi.ty,
                &vi.rep,
            )?);
        }
        let ret = map_ty(
            &format!("function '{}' return", f.name),
            &f.ret_ty,
            &f.ret_rep,
        )?;
        sigs.insert(f.name.clone(), Sig { params, ret });
    }
    for f in &module.funcs {
        let uf = lower_func(f, &sigs)?;
        out.add_function(uf);
    }
    let entry = module.funcs.iter().find(|f| f.is_main).or_else(|| {
        module
            .funcs
            .iter()
            .find(|f| f.name == "__main__" || f.name == "main")
    });
    out.entry = entry.map(|f| f.name.clone());
    if out.entry.is_none() {
        return Err(unsupported("module", "no main/entry function found"));
    }
    // Validate that every call target exists.
    for f in &out.funcs {
        for v in &f.values {
            if let uir::Inst::Call { callee, .. } = &v.inst {
                if out.func_index(callee).is_none() {
                    return Err(unsupported(
                        &format!("function '{}'", f.name),
                        format!("call to undefined function '{}'", callee),
                    ));
                }
            }
        }
    }
    out.refresh_metadata();
    Ok(out)
}

fn module_name(_module: &legacy::IrModule) -> &'static str {
    "nyxo_program"
}

/// Lower, verify and optimize a legacy native IR module through UIR.
pub fn prepare_uir(module: &legacy::IrModule) -> Result<(uir::Module, OptReport), String> {
    let mut m = lower_ir_to_uir(module)?;
    nyx_uir::verify(&m).map_err(|e| format!("UIR verification failed: {}", e))?;
    let report = nyx_uir::optimize(&mut m).map_err(|e| format!("UIR optimize failed: {}", e))?;
    nyx_uir::verify(&m).map_err(|e| format!("UIR verification after optimize failed: {}", e))?;
    Ok((m, report))
}

/// Compile legacy IR to a standalone executable through the UIR optimizer and
/// MASM x64 AOT backend.
pub fn compile_ir_with_uir(
    module: &legacy::IrModule,
    exe_path: &Path,
) -> Result<AotReport, String> {
    let (m, _opt) = prepare_uir(module)?;
    asm_x64::compile_module(&m, exe_path).map_err(|e| e.to_string())
}

/// Compile legacy IR to a standalone executable, returning the UIR reference
/// output captured before native compilation for optional cross-checking.
pub fn compile_ir_with_uir_and_interp(
    module: &legacy::IrModule,
    exe_path: &Path,
) -> Result<(AotReport, String, nyx_uir::OptReport), String> {
    let (m, opt) = prepare_uir(module)?;
    let mut interp = nyx_uir::interp::Interpreter::new(&m);
    let _ = interp.run_entry(&[]);
    let reference = interp.output.clone();
    let report = asm_x64::compile_module(&m, exe_path).map_err(|e| e.to_string())?;
    Ok((report, reference, opt))
}

/// Run the entry of legacy IR through the UIR JIT with a chosen hot threshold.
/// `hot_threshold = 1` compiles the scalar entry before its first call.
pub fn run_ir_via_uir_jit(
    module: &legacy::IrModule,
    hot_threshold: u64,
    specialize_args: bool,
) -> Result<UirRunSummary, String> {
    let (m, _opt) = prepare_uir(module)?;
    let entry = m
        .entry
        .clone()
        .ok_or_else(|| "UIR module has no entry".to_string())?;
    let cfg = JitConfig {
        hot_threshold,
        specialize_args,
        ..JitConfig::default()
    };
    let mut engine = JitEngine::new(m, cfg);
    let run = engine
        .run_function(&entry, &[])
        .map_err(|e| format!("UIR JIT run failed: {}", e))?;
    let decision = match &run.decision {
        JitDecision::Interpreted => "interpreted".to_string(),
        JitDecision::Native {
            cache_key,
            compiled_this_call,
        } => format!(
            "native(key={}, compiled_this_call={})",
            cache_key, compiled_this_call
        ),
        JitDecision::Deopt { reason } => format!("deopt({})", reason),
        JitDecision::Fallback { reason } => format!("fallback({})", reason),
    };
    let f = engine.module.funcs.iter().find(|f| f.name == entry);
    Ok(UirRunSummary {
        value: format!("{:?}", run.value),
        decision,
        strategy: "uir-jit",
        output: String::new(),
        steps: 0,
        uir_functions: engine.module.funcs.len(),
        uir_blocks: f.map(|f| f.blocks.len()).unwrap_or(0),
        uir_values: f.map(|f| f.values.len()).unwrap_or(0),
    })
}

/// Convenience helper for tests/tools: format a UIR scalar value.
pub fn describe_uir_value(v: &UValue) -> String {
    format!("{:?}", v)
}
