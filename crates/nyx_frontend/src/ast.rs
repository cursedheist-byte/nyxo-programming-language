//! The NYXO abstract syntax tree (spec `01` §6).
//!
//! Every node carries a byte span covering its source text and a stable id.
//! Node ids are assigned by the parser in construction order.

use crate::source::Span;

pub type NodeId = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    MatMul,
    LShift,
    RShift,
    BitOr,
    BitXor,
    BitAnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Not,
    Neg,
    Pos,
    Invert,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    /// The `: T` annotation, if any. Evaluated where the `def` runs, as PEP 563
    /// is not in force here.
    pub annotation: Option<Expr>,
    pub default: Option<Expr>,
    pub kind: ParamKind,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    Normal,
    VarArgs,
    KwArgs,
    KeywordOnly,
    PositionalOnly,
}

#[derive(Debug, Clone)]
pub struct Arg {
    pub value: Expr,
    /// `None` for a positional argument.
    pub name: Option<String>,
    pub starred: bool,
    pub double_starred: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoolOpKind {
    And,
    Or,
}

#[derive(Debug, Clone)]
pub struct Comprehension {
    pub target: Expr,
    pub iter: Box<Expr>,
    pub conditions: Vec<Expr>,
    pub is_async: bool,
}

#[derive(Debug, Clone)]
pub struct FStrPart {
    /// Literal text, or `Some(expr)` for a replacement field.
    pub text: Option<String>,
    pub value: Option<Box<Expr>>,
    /// The format spec is itself an f-string body, so `f"{x:>{w}}"` keeps the
    /// nested `{w}` as its own part instead of a literal `{w}`.
    pub spec: Option<Vec<FStrPart>>,
    pub conversion: Option<char>,
    /// The `f"{expr=}"` self-documenting form: the source text of the
    /// expression, with its surrounding whitespace, is emitted before the
    /// value and `repr` is used unless an explicit conversion says otherwise.
    pub debug: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub id: NodeId,
    pub span: Span,
    pub kind: ExprKind,
}

/// The value of an integer literal.
///
/// Python integers are arbitrary precision, so a literal is not required to fit
/// a machine word: `2 ** 64` written out in full is a valid literal. The small
/// variant keeps every literal that fits inline and allocation-free, and the
/// large one holds the magnitude as decimal text, which the runtime parses into
/// its own arbitrary-precision integer when it needs the number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntLit {
    /// A value that fits a signed 64-bit integer.
    Small(i64),
    /// A value outside that range, as decimal text with an optional sign.
    Large(String),
}

impl IntLit {
    /// The literal as decimal text, without a leading `+` or leading zeros.
    pub fn to_decimal(&self) -> String {
        match self {
            IntLit::Small(v) => v.to_string(),
            IntLit::Large(s) => s.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    Name(String),
    Int(IntLit),
    Float(f64),
    /// An imaginary literal such as `3j` or `1.5j`; the real part is zero.
    Complex(f64, f64),
    Str(String),
    Bytes(Vec<u8>),
    Bool(bool),
    None,
    Ellipsis,
    FString(Vec<FStrPart>),
    Tuple(Vec<Expr>),
    List(Vec<Expr>),
    Set(Vec<Expr>),
    Dict(Vec<(Option<Expr>, Expr)>),
    BinOp(BinOp, Box<Expr>, Box<Expr>),
    UnaryOp(UnaryOp, Box<Expr>),
    BoolOp(BoolOpKind, Vec<Expr>),
    Compare(Box<Expr>, Vec<(CmpOp, Expr)>),
    Call {
        func: Box<Expr>,
        args: Vec<Arg>,
        /// True when written as `call f(...)`, the audited capability form.
        capability: bool,
    },
    Attribute(Box<Expr>, String),
    Subscript(Box<Expr>, Box<Expr>),
    Slice {
        lower: Option<Box<Expr>>,
        upper: Option<Box<Expr>>,
        step: Option<Box<Expr>>,
    },
    Lambda(Vec<Param>, Box<Expr>),
    IfExp(Box<Expr>, Box<Expr>, Box<Expr>),
    ListComp(Box<Expr>, Vec<Comprehension>),
    SetComp(Box<Expr>, Vec<Comprehension>),
    DictComp(Box<Expr>, Box<Expr>, Vec<Comprehension>),
    GeneratorExp(Box<Expr>, Vec<Comprehension>),
    Starred(Box<Expr>),
    NamedExpr(String, Box<Expr>),
    Await(Box<Expr>),
    /// `yield [value]` or `yield from value` (CPython's `yield_expr`).
    ///
    /// `from` distinguishes `yield from value` from `yield (value)`. A floating
    /// `yield` with no operand yields `None`; a bare `yield v` takes a single
    /// item, so `yield 1, 2` parses as `Yield(Some(Tuple([1, 2])))`.
    Yield {
        value: Option<Box<Expr>>,
        from: bool,
    },
}

#[derive(Debug, Clone)]
pub struct Stmt {
    pub id: NodeId,
    pub span: Span,
    pub kind: StmtKind,
}

#[derive(Debug, Clone)]
pub struct ExceptHandler {
    pub ty: Option<Expr>,
    pub name: Option<String>,
    pub body: Vec<Stmt>,
    pub span: Span,
    pub is_star: bool,
}

#[derive(Debug, Clone)]
pub struct WithItem {
    pub context: Expr,
    pub target: Option<Expr>,
}

#[derive(Debug, Clone)]
pub struct DecoratedStmt {
    /// Exactly one decorator expression (spec: single statement decorator).
    pub decorator: Expr,
    pub stmt: Box<Stmt>,
}

/// A `match` structural pattern (CPython 3.10 `match` statement).
#[derive(Debug, Clone)]
pub enum Pattern {
    /// `_`
    Wildcard,
    /// A bare name other than `_`: binds the subject.
    Capture(String),
    /// A literal: numbers, strings, `True`, `False`, `None`, `...`.
    Literal(Expr),
    /// A dotted value pattern such as `Color.RED`.
    Value(Expr),
    /// `p1 | p2 | ...`
    Or(Vec<Pattern>),
    /// `pattern as name`
    As(Box<Pattern>, String),
    /// `[a, b]`, `(a, b)` or `a, b`, with at most one `*rest`.
    Sequence {
        items: Vec<Pattern>,
        star: Option<Box<Pattern>>,
        star_index: usize,
    },
    /// `{"k": p, ..., **rest}`
    Mapping {
        items: Vec<(Expr, Pattern)>,
        rest: Option<String>,
    },
    /// `Point(x, y=0)`: positional sub-patterns use `__match_args__`.
    Class {
        cls: Expr,
        positional: Vec<Pattern>,
        keyword: Vec<(String, Pattern)>,
    },
}

#[derive(Debug, Clone)]
pub struct MatchCase {
    pub pattern: Pattern,
    pub guard: Option<Expr>,
    pub body: Vec<Stmt>,
}

/// One entry of a PEP 695 type parameter list (`[T, *Ts, **P]`).
#[derive(Debug, Clone)]
pub struct TypeParam {
    pub name: String,
    pub kind: TypeParamKind,
    /// `T: bound`; a bound expression stays unevaluated, like the alias value.
    pub bound: Option<Expr>,
    /// `T = default`; kept unevaluated for the same reason.
    pub default: Option<Expr>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeParamKind {
    /// `T`: a plain `TypeVar`.
    TypeVar,
    /// `*Ts`: a `TypeVarTuple`.
    TypeVarTuple,
    /// `**P`: a `ParamSpec`.
    ParamSpec,
}
#[derive(Debug, Clone)]
pub enum StmtKind {
    Expr(Expr),
    Assign {
        targets: Vec<Expr>,
        value: Expr,
    },
    AugAssign {
        target: Expr,
        op: BinOp,
        value: Expr,
    },
    AnnAssign {
        target: Expr,
        annotation: Expr,
        value: Option<Expr>,
    },
    If {
        cond: Expr,
        body: Vec<Stmt>,
        orelse: Vec<Stmt>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
        orelse: Vec<Stmt>,
    },
    For {
        target: Expr,
        iter: Expr,
        body: Vec<Stmt>,
        orelse: Vec<Stmt>,
        /// `async for` runs against an asynchronous iterator; the tree records
        /// which form was written so `ast` can report `AsyncFor`.
        is_async: bool,
    },
    FunctionDef {
        name: String,
        /// PEP 695 type parameters: the `[T]` in `def f[T]()`.
        type_params: Vec<TypeParam>,
        params: Vec<Param>,
        body: Vec<Stmt>,
        decorators: Vec<Expr>,
        returns: Option<Expr>,
        is_async: bool,
    },
    ClassDef {
        name: String,
        /// PEP 695 type parameters: the `[T]` in `class C[T]`.
        type_params: Vec<TypeParam>,
        bases: Vec<Expr>,
        /// Keyword arguments in the header, such as `metaclass=M`.
        kwargs: Vec<(String, Expr)>,
        body: Vec<Stmt>,
        decorators: Vec<Expr>,
    },
    Return(Option<Expr>),
    Break,
    Continue,
    Pass,
    Global(Vec<String>),
    Nonlocal(Vec<String>),
    Del(Vec<Expr>),
    Import(Vec<(String, Option<String>)>),
    ImportFrom {
        module: String,
        names: Vec<(String, Option<String>)>,
        level: usize,
    },
    Raise {
        exc: Option<Expr>,
        cause: Option<Expr>,
    },
    Try {
        body: Vec<Stmt>,
        handlers: Vec<ExceptHandler>,
        orelse: Vec<Stmt>,
        finally: Vec<Stmt>,
    },
    With {
        items: Vec<WithItem>,
        body: Vec<Stmt>,
        is_async: bool,
    },
    Assert {
        test: Expr,
        msg: Option<Expr>,
    },
    /// `train NAME [with EXPR]` (spec `01` §5.4).
    Train {
        model: Expr,
        config: Option<Expr>,
    },
    /// `match SUBJECT:` with one or more `case` clauses.
    Match {
        subject: Expr,
        cases: Vec<MatchCase>,
    },
    /// `type NAME[PARAMS] = VALUE` (PEP 695).
    ///
    /// The right-hand side is kept unevaluated: a type alias value is lazy, so
    /// a forward reference such as `type R = R` only fails when `__value__` is
    /// read, never at the `type` statement itself.
    TypeAlias {
        name: String,
        type_params: Vec<TypeParam>,
        value: Expr,
    },
    /// A statement carrying one NYXO statement decorator (spec `01` §5.3).
    Decorated(Box<DecoratedStmt>),
    /// `@async` before a synchronous `funcdef` (spec `01` §5.6).
    AsyncDirective(Box<Stmt>),
}

#[derive(Debug, Clone)]
pub struct Module {
    pub body: Vec<Stmt>,
    pub span: Span,
}
