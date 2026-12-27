//! Typed SSA intermediate representation for the native AOT compiler.
//!
//! The front-end lowers the NYXO AST into this CFG-based SSA IR.  Language
//! types are inferred first (`Ty`); representation analysis then assigns a
//! concrete machine representation (`Rep`) to every SSA value.  Optimisation
//! passes transform this IR before the C low-level code generator emits the
//! final translation unit.

use std::collections::HashMap;
use std::fmt;

pub type BlockId = usize;
pub type ValueId = usize;

/// Language-level types inferred for SSA values.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Ty {
    Unknown,
    /// Bottom / not-yet-assigned placeholder; unifies with any type.
    Undef,
    Any,
    None,
    Bool,
    Int,
    Float,
    Str,
    List(Box<Ty>),
    Dict(Box<Ty>, Box<Ty>),
    Set(Box<Ty>),
    Tuple(Vec<Ty>),
    Object(String),
    File,
}

impl Ty {
    pub fn list(elem: Ty) -> Ty {
        Ty::List(Box::new(elem))
    }
    pub fn dict(k: Ty, v: Ty) -> Ty {
        Ty::Dict(Box::new(k), Box::new(v))
    }
    pub fn set(elem: Ty) -> Ty {
        Ty::Set(Box::new(elem))
    }
    pub fn is_concrete(&self) -> bool {
        !matches!(self, Ty::Unknown | Ty::Undef | Ty::Any)
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Ty::Unknown | Ty::Undef => write!(f, "?"),
            Ty::Any => write!(f, "Any"),
            Ty::None => write!(f, "None"),
            Ty::Bool => write!(f, "bool"),
            Ty::Int => write!(f, "int"),
            Ty::Float => write!(f, "float"),
            Ty::Str => write!(f, "str"),
            Ty::List(e) => write!(f, "list[{}]", e),
            Ty::Dict(k, v) => write!(f, "dict[{},{}]", k, v),
            Ty::Set(e) => write!(f, "set[{}]", e),
            Ty::Tuple(es) => {
                write!(f, "(")?;
                for (i, e) in es.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", e)?;
                }
                write!(f, ")")
            }
            Ty::Object(c) => write!(f, "{}", c),
            Ty::File => write!(f, "file"),
        }
    }
}

/// Concrete low-level representations assigned after range/type analysis.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Rep {
    Undef,
    Any,
    None,
    Bool,
    I8,
    I32,
    I64,
    I128,
    Big,
    /// Fixed-width unsigned 256-bit register value (4 x u64 limbs).  Used for
    /// integers proven to stay inside [0, 2^256) across masked arithmetic.
    U256,
    Float,
    Str,
    List(Box<Rep>),
    Dict(Box<Rep>, Box<Rep>),
    Set(Box<Rep>),
    Object(String),
    File,
}

impl Rep {
    pub fn is_int(&self) -> bool {
        matches!(self, Rep::I8 | Rep::I32 | Rep::I64 | Rep::I128 | Rep::Big)
    }
    pub fn int_rank(&self) -> Option<u8> {
        match self {
            Rep::I8 | Rep::I32 => Some(0),
            Rep::I64 => Some(1),
            Rep::I128 => Some(2),
            Rep::Big => Some(3),
            _ => None,
        }
    }
    pub fn int_join(a: &Rep, b: &Rep) -> Rep {
        match (a.int_rank(), b.int_rank()) {
            (Some(x), Some(y)) => match x.max(y) {
                0 => Rep::I32,
                1 => Rep::I64,
                2 => Rep::I128,
                _ => Rep::Big,
            },
            _ => Rep::Any,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ValueInfo {
    pub ty: Ty,
    pub rep: Rep,
    pub debug_name: Option<String>,
}

#[derive(Clone, Debug)]
pub enum InstKind {
    Phi(Vec<(BlockId, ValueId)>),
    ConstInt(i64),
    /// A large integer literal as decimal text (may exceed i64).
    ConstBigInt(String),
    ConstFloat(f64),
    ConstBool(bool),
    ConstStr(String),
    ConstNone,
    /// Placeholder for a variable that is read before being assigned on some
    /// path.  Type inference unifies it away; codegen emits a zero value.
    Undef,
    Bin { op: BinOp, a: ValueId, b: ValueId },
    Un { op: UnOp, a: ValueId },
    Cmp { op: CmpOp, a: ValueId, b: ValueId },
    /// Python truthiness conversion to Bool.
    Truthy { val: ValueId },
    LoadGlobal { name: String },
    StoreGlobal { name: String, val: ValueId },
    /// Direct call of a user function by its IR name.
    Call { func: String, args: Vec<ValueId> },
    Builtin { kind: Builtin, args: Vec<ValueId> },
    /// Method call on a value (class method, list/str/dict/set/file method).
    MethodCall { obj: ValueId, method: String, args: Vec<ValueId> },
    /// Call into the `nyx_ai` tensor runtime (constructor or module function).
    AiCall {
        name: String,
        args: Vec<ValueId>,
        kwargs: Vec<(String, ValueId)>,
    },
    /// Method call on a `nyx_ai` tensor/value, with optional keyword arguments.
    AiMethod {
        obj: ValueId,
        name: String,
        args: Vec<ValueId>,
        kwargs: Vec<(String, ValueId)>,
    },
    /// Fused elementwise f32 kernel produced by the tensor optimiser.
    AiFused {
        out_shape: Vec<i64>,
        inputs: Vec<ValueId>,
        ops: Vec<FusedOp>,
    },
    MakeList { elems: Vec<ValueId> },
    MakeDict { pairs: Vec<(ValueId, ValueId)> },
    MakeSet { elems: Vec<ValueId> },
    MakeObject { class: String, args: Vec<ValueId> },
    GetAttr { obj: ValueId, name: String },
    SetAttr { obj: ValueId, name: String, val: ValueId },
    GetItem { obj: ValueId, key: ValueId },
    SetItem { obj: ValueId, key: ValueId, val: ValueId },
    /// List indexing proven in bounds by range + list-length analysis.
    GetItemUnchecked { obj: ValueId, key: ValueId },
    SetItemUnchecked { obj: ValueId, key: ValueId, val: ValueId },
    DelItem { obj: ValueId, key: ValueId },
    /// Low-bit-width arithmetic under a mask `(1 << bits) - 1` for BigInts.
    BigMulLow { a: ValueId, b: ValueId, bits: u32, square: bool },
    BigAddLow { a: ValueId, b: ValueId, bits: u32 },
    BigMulSmallAddLow { a: ValueId, small: i64, add: ValueId, bits: u32, add_small: bool },
    BigMulAddLow { a: ValueId, b: ValueId, add: ValueId, bits: u32, square: bool, add_small: bool },
    /// Identity/reference copy inserted by optimisation passes.
    Copy(ValueId),
}

#[derive(Clone, Debug)]
pub struct Inst {
    pub kind: InstKind,
    pub debug: Option<String>,
}

/// Stack-machine opcode for a fused elementwise f32 kernel.  Numeric literals
/// are carried inline so a fused region needs no side tables at runtime.
#[derive(Clone, Debug, PartialEq)]
pub enum FusedOp {
    /// Push operand `index` of the `AiFused` input list.
    Input(u32),
    /// Push a constant (rounded to f32 by the runtime).
    Const(f64),
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Max,
    Min,
    Neg,
    Abs,
    Sqrt,
    Exp,
    Log,
    Relu,
    Sigmoid,
    Tanh,
    Silu,
    Gelu,
    GeluTanh,
    LeakyRelu(f64),
    Clamp(f64, f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    LShift,
    RShift,
    BitOr,
    BitXor,
    BitAnd,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnOp {
    Neg,
    Pos,
    Not,
    Invert,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq,
    NotEq,
    Lt,
    LtE,
    Gt,
    GtE,
    Is,
    IsNot,
    In,
    NotIn,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Builtin {
    Print,
    Len,
    Range,
    Sum,
    Min,
    Max,
    Sorted,
    IntCast,
    FloatCast,
    StrCast,
    BoolCast,
    TimePerf,
    TimeTime,
    TimeMonotonic,
    ListRepeat,
    Contains,
    Open,
    OsRemove,
    SetNew,
    DictNew,
    Abs,
    Chr,
    Ord,
    StrFormat,
    Repr,
    Id,
    /// `(iv < end)` if step > 0 else `(iv > end)` (step must be non-zero).
    RangeCond,
    /// Byte length of a string (for UTF-8 iteration).
    StrBytesLen,
    /// One-codepoint view starting at a byte offset.
    StrCharAt,
    /// Byte offset of the next codepoint.
    StrNext,
    /// Compare the one-codepoint view at a byte offset with a single ASCII
    /// byte literal: args = [str, byte_offset, literal].  The boolean flag is
    /// true for `!=`.  Bounds errors from the character access are preserved.
    StrCharCmpAscii(bool),
    /// `list.append`-like direct builtin (used by desugared comprehensions).
    ListAppend,
    /// Join a list of strings with a separator: args = [sep, list].
    StrJoin,
    /// Number of parts `s.split(sep)` would produce: args = [s, sep].
    StrSplitCount,
    /// Abort with an error message (assertion failures).
    Raise,
    /// Numeric absolute value (typed integers/floats).
    AbsNum,
    /// Floor-modulo helper `(x % m)` with a known positive modulus.
    ModPos,
    /// Floor-modulo with proven `0 <= x < 2 * m`: one conditional subtract.
    ModPosSmall,
    /// Floor-modulo with `x` and `m` proven to fit in unsigned 32 bits.
    ModPosU32,
    /// Runtime precheck for the ordered reciprocal-sum loop specialisation.
    /// args = [x0, step, i0, end]; true when the vector fast path is exact.
    RecipApOk,
    /// Ordered reciprocal sum over the guarded arithmetic progression.
    /// args = [s0, x0, step, i0, end].
    RecipApSum,
    /// Python `round(x)` / `round(x, ndigits)`.
    Round,
    /// Python `all(iterable)`.
    All,
    /// Python `any(iterable)`.
    Any,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Term {
    Goto(BlockId),
    Branch {
        cond: ValueId,
        then_b: BlockId,
        else_b: BlockId,
    },
    Return(Option<ValueId>),
    Unreachable,
}

#[derive(Clone, Debug)]
pub struct Block {
    pub label: String,
    pub insts: Vec<ValueId>,
    pub term: Term,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoopKind {
    Range,
    While,
    StrIter,
    ListIter,
    DictIter,
    SetIter,
}

#[derive(Clone, Debug)]
pub struct LoopMeta {
    pub header: BlockId,
    pub exit: BlockId,
    pub parent: Option<usize>,
    pub kind: LoopKind,
    /// Header phi values with their variable names.
    pub phis: Vec<(String, ValueId)>,
    /// For each header phi: the initial value coming from outside the loop.
    pub init: HashMap<ValueId, ValueId>,
    /// For each header phi: values carried on backedges (continue/latch).
    pub backedge: HashMap<ValueId, Vec<ValueId>>,
    /// Range-loop bounds (start, end, step, loop-variable phi).
    pub range_iv: Option<(ValueId, ValueId, ValueId, ValueId)>,
    /// Block that evaluates the loop condition (range/while).
    pub cond_block: BlockId,
    /// For iterating loops: the iterable SSA value.
    pub iterable: Option<ValueId>,
    /// Assigned body blocks (including nested loops) computed after lowering.
    pub blocks: Vec<BlockId>,
    /// Marked by the barrier pass: a closed-form-collapsible scalar loop whose
    /// iterations must still execute (fairness against whole-loop collapse).
    pub barrier: bool,
    /// Constant trip count when the range bounds are compile-time constants.
    pub trip_count: Option<i64>,
}

#[derive(Clone, Debug)]
pub struct ClassInfo {
    pub name: String,
    pub fields: Vec<(String, Ty)>,
    pub methods: Vec<(String, String)>, // source method name -> IR function name
    pub init: Option<String>,           // IR name of __init__
    pub field_rep: HashMap<String, Rep>,
}

#[derive(Clone, Debug)]
pub struct GlobalInfo {
    pub name: String,
    pub ty: Ty,
    pub rep: Rep,
}

#[derive(Clone, Debug)]
pub struct Func {
    pub name: String,
    pub cname: String,
    pub source_name: Option<String>,
    pub is_main: bool,
    pub is_method: bool,
    pub class_name: Option<String>,
    pub param_names: Vec<String>,
    pub param_values: Vec<ValueId>,
    pub param_tys: Vec<Ty>,
    pub ret_ty: Ty,
    pub ret_rep: Rep,
    pub blocks: Vec<Block>,
    pub values: Vec<ValueInfo>,
    pub entry: BlockId,
    pub loops: Vec<LoopMeta>,
    /// Names of variables shared with the module (globals).
    pub global_refs: Vec<String>,
    /// True if the function has no side effects observable outside its return
    /// value and does not mutate arguments/globals (used for speculation).
    pub pure: bool,
    /// Small functions eligible for inlining.
    pub small: bool,
    /// Functions with a memo cache (pure recursive integer functions).
    pub memo: bool,
    /// Instruction payload for every SSA value.
    pub insts: HashMap<ValueId, InstKind>,
}

impl Func {
    pub fn new(name: &str, cname: &str) -> Func {
        Func {
            name: name.to_string(),
            cname: cname.to_string(),
            source_name: None,
            is_main: false,
            is_method: false,
            class_name: None,
            param_names: Vec::new(),
            param_values: Vec::new(),
            param_tys: Vec::new(),
            ret_ty: Ty::Undef,
            ret_rep: Rep::Undef,
            blocks: Vec::new(),
            values: Vec::new(),
            entry: 0,
            loops: Vec::new(),
            global_refs: Vec::new(),
            pure: false,
            small: false,
            memo: false,
            insts: HashMap::new(),
        }
    }

    pub fn new_block(&mut self, label: &str) -> BlockId {
        let id = self.blocks.len();
        self.blocks.push(Block {
            label: format!("{}_{}", label, id),
            insts: Vec::new(),
            term: Term::Unreachable,
        });
        id
    }

    pub fn new_value(&mut self, ty: Ty) -> ValueId {
        let id = self.values.len();
        self.values.push(ValueInfo {
            ty,
            rep: Rep::Undef,
            debug_name: None,
        });
        id
    }

    pub fn add_inst(&mut self, block: BlockId, kind: InstKind) -> ValueId {
        let ty = match &kind {
            InstKind::ConstInt(_) | InstKind::ConstBigInt(_) => Ty::Int,
            InstKind::ConstFloat(_) => Ty::Float,
            InstKind::ConstBool(_) => Ty::Bool,
            InstKind::ConstStr(_) => Ty::Str,
            InstKind::ConstNone => Ty::None,
            InstKind::Phi(_) => Ty::Undef,
            _ => Ty::Undef,
        };
        let v = self.new_value(ty);
        self.blocks[block].insts.push(v);
        // We store instruction data separately to keep ValueInfo small.
        self.set_inst(v, kind);
        v
    }

    pub fn set_inst(&mut self, v: ValueId, kind: InstKind) {
        self.insts.insert(v, kind);
    }

    pub fn inst(&self, v: ValueId) -> &InstKind {
        self.insts.get(&v).expect("value has no instruction")
    }

    pub fn inst_opt(&self, v: ValueId) -> Option<&InstKind> {
        self.insts.get(&v)
    }

    pub fn inst_mut(&mut self, v: ValueId) -> Option<&mut InstKind> {
        self.insts.get_mut(&v)
    }

    pub fn ty(&self, v: ValueId) -> &Ty {
        &self.values[v].ty
    }

    pub fn rep(&self, v: ValueId) -> &Rep {
        &self.values[v].rep
    }
}

// The instruction table lives in a side map to avoid borrow conflicts while
// building; it is stored on Func via a helper struct in the final definition.
// (Rust does not allow extra fields on the struct above without declaring
// them, so the real `Func` definition below includes `insts`.)

#[derive(Clone, Debug)]
pub struct IrModule {
    pub funcs: Vec<Func>,
    pub classes: Vec<ClassInfo>,
    pub globals: Vec<GlobalInfo>,
}

impl IrModule {
    pub fn func_index(&self, name: &str) -> Option<usize> {
        self.funcs.iter().position(|f| f.name == name)
    }
    pub fn class(&self, name: &str) -> Option<&ClassInfo> {
        self.classes.iter().find(|c| c.name == name)
    }
}

impl Func {
    pub fn term(&self, b: BlockId) -> &Term {
        &self.blocks[b].term
    }
    pub fn succs(&self, b: BlockId) -> Vec<BlockId> {
        match &self.blocks[b].term {
            Term::Goto(t) => vec![*t],
            Term::Branch {
                then_b, else_b, ..
            } => vec![*then_b, *else_b],
            _ => Vec::new(),
        }
    }
    pub fn preds(&self) -> Vec<Vec<BlockId>> {
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for s in match &blk.term {
                Term::Goto(t) => vec![*t],
                Term::Branch {
                    then_b, else_b, ..
                } => vec![*then_b, *else_b],
                _ => Vec::new(),
            } {
                preds[s].push(b);
            }
        }
        preds
    }
    /// Value ids defined in a block, in order.
    pub fn block_values(&self, b: BlockId) -> &[ValueId] {
        &self.blocks[b].insts
    }
}
