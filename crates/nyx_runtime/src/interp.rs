//! Tree-walking evaluator for the bootstrap language (Tier 0 reference).

use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::rc::Rc;

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};

use nyx_frontend::ast::*;
use nyx_frontend::source::{SourceFile, Span};

use crate::builtins;
use crate::value::*;

/// Names pre-bound in the global scope of every program.
pub const BUILTIN_NAMES: &[&str] = &[
    "print",
    "len",
    "str",
    "repr",
    "ascii",
    "int",
    "float",
    "complex",
    "bool",
    "abs",
    "min",
    "max",
    "sum",
    "range",
    "object",
    "enumerate",
    "zip",
    "sorted",
    "reversed",
    "iter",
    "next",
    "list",
    "tuple",
    "dict",
    "set",
    "frozenset",
    "slice",
    "bytes",
    "bytearray",
    "type",
    "isinstance",
    "hasattr",
    "getattr",
    "setattr",
    "delattr",
    "callable",
    "id",
    "hash",
    "ord",
    "chr",
    "round",
    "any",
    "all",
    "map",
    "filter",
    "input",
    "open",
    "divmod",
    "pow",
    "issubclass",
    "dir",
    "vars",
    "globals",
    "locals",
    "__import__",
    "__module_exists__",
    "__parse_ast__",
    "format",
    "hex",
    "oct",
    "bin",
    "property",
    "staticmethod",
    "classmethod",
    "super",
    "ValueError",
    "TypeError",
    "RuntimeError",
    "ZeroDivisionError",
    "IndexError",
    "KeyError",
    "AttributeError",
    "NameError",
    "NotImplementedError",
    "OverflowError",
    "RecursionError",
    "ImportError",
    "ModuleNotFoundError",
    "StopIteration",
    "SystemExit",
    "Exception",
    "BaseException",
    "ArithmeticError",
    "AssertionError",
    "EOFError",
    "FloatingPointError",
    "LookupError",
    "OSError",
    "UnicodeError",
    "SyntaxError",
    "IndentationError",
    "TabError",
    "ExceptionGroup",
    "BaseExceptionGroup",
    "Warning",
    "UserWarning",
    "DeprecationWarning",
    "PendingDeprecationWarning",
    "SyntaxWarning",
    "RuntimeWarning",
    "FutureWarning",
    "ImportWarning",
    "UnicodeWarning",
    "BytesWarning",
    "ResourceWarning",
    "EncodingWarning",
];

/// The warning categories. CPython exposes them as builtins rather than as
/// attributes of `warnings`, so `except DeprecationWarning` works with no
/// import and `warnings.DeprecationWarning` does not exist.
pub const WARNING_NAMES: &[&str] = &[
    "Warning",
    "UserWarning",
    "DeprecationWarning",
    "PendingDeprecationWarning",
    "SyntaxWarning",
    "RuntimeWarning",
    "FutureWarning",
    "ImportWarning",
    "UnicodeWarning",
    "BytesWarning",
    "ResourceWarning",
    "EncodingWarning",
];

impl Interp {
    /// Does this statement list contain a `yield`, making its function a
    /// generator function?
    ///
    /// Bodies of nested `def`, `class` and `lambda` belong to the inner scope
    /// and are not descended into, which is also CPython's rule.
    pub(crate) fn stmts_have_yield(stmts: &[Stmt]) -> bool {
        stmts.iter().any(Interp::stmt_has_yield)
    }

    fn stmt_has_yield(s: &Stmt) -> bool {
        match &s.kind {
            StmtKind::Expr(e) => Interp::expr_has_yield(e),
            StmtKind::Assign { targets, value } => {
                Interp::expr_has_yield(value) || targets.iter().any(Interp::expr_has_yield)
            }
            StmtKind::AugAssign { target, value, .. } => {
                Interp::expr_has_yield(target) || Interp::expr_has_yield(value)
            }
            StmtKind::AnnAssign { target, value, .. } => {
                Interp::expr_has_yield(target)
                    || value.as_ref().is_some_and(|v| Interp::expr_has_yield(v))
            }
            StmtKind::If { cond, body, orelse } => {
                Interp::expr_has_yield(cond)
                    || Interp::stmts_have_yield(body)
                    || Interp::stmts_have_yield(orelse)
            }
            StmtKind::While { cond, body, orelse } => {
                Interp::expr_has_yield(cond)
                    || Interp::stmts_have_yield(body)
                    || Interp::stmts_have_yield(orelse)
            }
            StmtKind::For {
                target,
                iter,
                body,
                orelse,
                is_async: _,
            } => {
                Interp::expr_has_yield(target)
                    || Interp::expr_has_yield(iter)
                    || Interp::stmts_have_yield(body)
                    || Interp::stmts_have_yield(orelse)
            }
            StmtKind::FunctionDef {
                decorators,
                params,
                returns,
                ..
            } => {
                decorators.iter().any(Interp::expr_has_yield)
                    || returns.as_ref().is_some_and(|r| Interp::expr_has_yield(r))
                    || params.iter().any(|p| {
                        p.default
                            .as_ref()
                            .is_some_and(|d| Interp::expr_has_yield(d))
                    })
            }
            StmtKind::ClassDef {
                bases, decorators, ..
            } => {
                bases.iter().any(Interp::expr_has_yield)
                    || decorators.iter().any(Interp::expr_has_yield)
            }
            StmtKind::Return(e) => e.as_ref().is_some_and(|e| Interp::expr_has_yield(e)),
            StmtKind::Del(targets) => targets.iter().any(Interp::expr_has_yield),
            StmtKind::Raise { exc, cause } => {
                exc.as_ref().is_some_and(|e| Interp::expr_has_yield(e))
                    || cause.as_ref().is_some_and(|e| Interp::expr_has_yield(e))
            }
            StmtKind::Try {
                body,
                handlers,
                orelse,
                finally,
            } => {
                Interp::stmts_have_yield(body)
                    || handlers.iter().any(|h| {
                        h.ty.as_ref().is_some_and(|t| Interp::expr_has_yield(t))
                            || Interp::stmts_have_yield(&h.body)
                    })
                    || Interp::stmts_have_yield(orelse)
                    || Interp::stmts_have_yield(finally)
            }
            StmtKind::With { items, body, .. } => {
                items.iter().any(|i| {
                    Interp::expr_has_yield(&i.context)
                        || i.target.as_ref().is_some_and(|t| Interp::expr_has_yield(t))
                }) || Interp::stmts_have_yield(body)
            }
            StmtKind::Assert { test, msg } => {
                Interp::expr_has_yield(test)
                    || msg.as_ref().is_some_and(|m| Interp::expr_has_yield(m))
            }
            StmtKind::Train { model, config } => {
                Interp::expr_has_yield(model)
                    || config.as_ref().is_some_and(|c| Interp::expr_has_yield(c))
            }
            StmtKind::Match { subject, cases } => {
                Interp::expr_has_yield(subject)
                    || cases.iter().any(|c| {
                        c.guard.as_ref().is_some_and(|g| Interp::expr_has_yield(g))
                            || Interp::stmts_have_yield(&c.body)
                    })
            }
            StmtKind::Decorated(d) => {
                Interp::expr_has_yield(&d.decorator) || Interp::stmt_has_yield(&d.stmt)
            }
            StmtKind::AsyncDirective(inner) => Interp::stmt_has_yield(inner),
            // A type alias evaluates its value lazily, so a `yield` inside it
            // belongs to no scope and is not legal; nothing to report here.
            StmtKind::TypeAlias { .. } => false,
            StmtKind::Break
            | StmtKind::Continue
            | StmtKind::Pass
            | StmtKind::Global(_)
            | StmtKind::Nonlocal(_)
            | StmtKind::Import(_)
            | StmtKind::ImportFrom { .. } => false,
        }
    }

    /// Does this expression contain a `yield`?
    fn expr_has_yield(e: &Expr) -> bool {
        // Comprehension, lambda and `def` bodies are their own scopes, so a
        // `yield` inside them does not make the enclosing function a
        // generator. Everything else is searched structurally.
        let items: Vec<&Expr> = match &e.kind {
            ExprKind::Yield { .. } => return true,
            ExprKind::Name(_)
            | ExprKind::Int(_)
            | ExprKind::Float(_)
            | ExprKind::Complex(_, _)
            | ExprKind::Str(_)
            | ExprKind::Bytes(_)
            | ExprKind::Bool(_)
            | ExprKind::None
            | ExprKind::Ellipsis => Vec::new(),
            ExprKind::Attribute(a, _)
            | ExprKind::Await(a)
            | ExprKind::Starred(a)
            | ExprKind::NamedExpr(_, a) => vec![a],
            ExprKind::UnaryOp(_, a) => vec![a],
            ExprKind::BinOp(_, a, b) | ExprKind::Subscript(a, b) => vec![a, b],
            ExprKind::Slice { lower, upper, step } => [lower, upper, step]
                .into_iter()
                .flatten()
                .map(|b| &**b)
                .collect(),
            ExprKind::Tuple(items) | ExprKind::List(items) | ExprKind::Set(items) => {
                items.iter().collect()
            }
            ExprKind::Dict(entries) => entries
                .iter()
                .flat_map(|(k, v)| k.iter().chain(std::iter::once(v)))
                .collect(),
            ExprKind::BoolOp(_, items) => items.iter().collect(),
            ExprKind::Compare(a, ops) => std::iter::once(&**a)
                .chain(ops.iter().map(|(_, r)| r))
                .collect(),
            ExprKind::Call { func, args, .. } => std::iter::once(&**func)
                .chain(args.iter().map(|a| &a.value))
                .collect(),
            ExprKind::IfExp(c, a, b) => vec![c, a, b],
            ExprKind::FString(parts) => parts.iter().filter_map(|p| p.value.as_deref()).collect(),
            // Their bodies are separate scopes.
            ExprKind::Lambda(..)
            | ExprKind::ListComp(..)
            | ExprKind::SetComp(..)
            | ExprKind::DictComp(..)
            | ExprKind::GeneratorExp(..) => Vec::new(),
        };
        items.iter().any(|i| Interp::expr_has_yield(i))
    }
}

impl Interp {
    /// `iter(v)` for a non-generator: wrap the sequence in a small iterator
    /// object (an instance of the built-in `__nyx_iterator__` class) that
    /// remembers its items and position, so `next()` advances it.
    pub fn make_builtin_iterator(&mut self, v: &Value) -> Result<Value, NyxError> {
        if let Value::Instance(_) = v {
            // A user iterator is returned as-is; an iterable is asked for its
            // iterator, exactly like `for` does.
            if self.get_attr(v, "__next__").is_ok() {
                return Ok(v.clone());
            }
            if self.get_attr(v, "__iter__").is_ok() {
                let m = self.get_attr(v, "__iter__")?;
                return self.call_value(&m, Vec::new(), Vec::new());
            }
        }
        // CPython names the iterator after the sequence it walks, which is what
        // an `AttributeError` on an iterator reports, so keep that name.
        let kind = match v {
            Value::Str(_) => "str_ascii_iterator",
            Value::Bytes(_) => "bytes_iterator",
            Value::ByteArray(_) => "bytearray_iterator",
            Value::List(_) => "list_iterator",
            Value::Tuple(_) => "tuple_iterator",
            Value::Set(_) | Value::FrozenSet(_) => "set_iterator",
            Value::Dict(_) => "dict_keyiterator",
            Value::DictView(_, DictViewKind::Keys) => "dict_keyiterator",
            Value::DictView(_, DictViewKind::Values) => "dict_valueiterator",
            Value::DictView(_, DictViewKind::Items) => "dict_itemiterator",
            Value::Range(..) => "range_iterator",
            _ => "iterator",
        };
        let items = self.iter_values(v)?;
        Ok(self.make_list_iterator(items, kind))
    }

    /// An iterator over `items`, as an instance of the runtime's
    /// `__nyx_iterator__` class (see `builtin_iterator_class`) named after the
    /// sequence CPython would have named it after.
    pub fn make_list_iterator(&mut self, items: Vec<Value>, kind: &str) -> Value {
        let class = builtin_iterator_class(kind);
        let inst = Rc::new(RefCell::new(Instance::new(class)));
        inst.borrow_mut()
            .attrs.borrow_mut().insert_str("__nyx_items__", Value::list(items));
        inst.borrow_mut()
            .attrs.borrow_mut().insert_str("__nyx_pos__", Value::Int(0));
        Value::Instance(inst)
    }
}

/// The class behind `iter(sequence)`: an iterator over a stored list.
///
/// It is created on demand and cached for the interpreter's lifetime; it has
/// `__iter__` (returns itself) and `__next__` (advances the stored position).
/// The class behind `object()`: no attributes, so `setattr` on an instance
/// reports CPython's "and no `__dict__` for setting new attributes" message.
pub fn builtin_object_class() -> Rc<Class> {
    thread_local! {
        static CLASS: RefCell<Option<Rc<Class>>> = const { RefCell::new(None) };
    }
    CLASS.with(|c| {
        if let Some(class) = c.borrow().as_ref() {
            return Rc::clone(class);
        }
        let class = Rc::new(Class {
            name: "object".to_string(),
            qualname: "object".to_string(),
            module: RefCell::new(String::new()),
            type_params: Vec::new(),
            bases: Vec::new(),
            attrs: RefCell::new(StrMap::default()),
            attr_order: RefCell::new(Vec::new()),
            slots: RefCell::new(Vec::new()),
            has_dict: RefCell::new(true),
            metaclass: RefCell::new(None),
            mro_cache: RefCell::new(None),
            plain_cache: Cell::new(0),
        });
        *c.borrow_mut() = Some(Rc::clone(&class));
        class
    })
}

pub fn builtin_iterator_class(kind: &str) -> Rc<Class> {
    thread_local! {
        static CLASSES: RefCell<Vec<(String, Rc<Class>)>> = const { RefCell::new(Vec::new()) };
    }
    CLASSES.with(|c| {
        if let Some((_, class)) = c.borrow().iter().find(|(k, _)| k == kind) {
            return Rc::clone(class);
        }
        let mut attrs = std::collections::HashMap::new();
        // The marker keeps `iter()` recognition working even though the class
        // name now comes from the sequence it walks.
        attrs.insert("__nyx_builtin_iterator__".to_string(), Value::Bool(true));
        let class = Rc::new(Class {
            name: kind.to_string(),
            qualname: kind.to_string(),
            module: RefCell::new(String::new()),
            type_params: Vec::new(),
            bases: Vec::new(),
            attrs: RefCell::new(attrs.into_iter().collect()),
            attr_order: RefCell::new(Vec::new()),
            slots: RefCell::new(Vec::new()),
            has_dict: RefCell::new(true),
            metaclass: RefCell::new(None),
            mro_cache: RefCell::new(None),
            plain_cache: Cell::new(0),
        });
        c.borrow_mut().push((kind.to_string(), Rc::clone(&class)));
        class
    })
}

impl Interp {
    /// The `__qualname__` a `def` or `class` named `name` gets at this point in
    /// the program: the enclosing scopes plus the CPython separator, which is a
    /// plain dot inside a class body and `.<locals>.` inside a function.
    fn qualified_name(&self, name: &str) -> String {
        match self.qual_stack.last() {
            None => name.to_string(),
            Some(QualFrame::Class(parent)) => format!("{}.{}", parent, name),
            Some(QualFrame::Function(parent)) => {
                format!("{}.<locals>.{}", parent.qualname, name)
            }
        }
    }

    /// The methods of the built-in iterator returned by `iter(sequence)`.
    pub(crate) fn builtin_iterator_method(
        &mut self,
        recv: &Value,
        name: &str,
    ) -> Option<Result<Value, NyxError>> {
        let Value::Instance(inst) = recv else {
            return None;
        };
        let is_iter = {
            let class = Rc::clone(&inst.borrow().class);
            let marked = class
                .attrs
                .borrow()
                .contains_key("__nyx_builtin_iterator__");
            marked
        };
        if !is_iter {
            return None;
        }
        let result = match name {
            "__iter__" => Ok(recv.clone()),
            "__next__" => {
                let (items, pos) = {
                    let b = inst.borrow();
                    let slots = b.attrs.borrow();
                    match (slots.get_str("__nyx_items__"), slots.get_str("__nyx_pos__")) {
                        (Some(Value::List(items)), Some(Value::Int(pos))) => (items.clone(), pos),
                        _ => return Some(Err(NyxError::runtime_error("corrupt iterator"))),
                    }
                };
                let len = items.borrow().len() as i64;
                if pos >= len {
                    return Some(Err(NyxError::new("StopIteration", "")));
                }
                let item = items.borrow()[pos as usize].clone();
                inst.borrow_mut()
                    .attrs.borrow_mut().insert_str("__nyx_pos__", Value::Int(pos + 1));
                Ok(item)
            }
            _ => return None,
        };
        Some(result)
    }
}

/// The methods a generator object has (besides `__name__`).
pub const GEN_METHODS: &[&str] = &["__next__", "__iter__", "send", "throw", "close"];

pub enum Control {
    Normal,
    Return(Value),
    Break,
    Continue,
    /// A generator body reached a `yield`. `Interp::gen_yield` has already
    /// recorded the yielded value and the continuation; blocks propagate this
    /// unchanged so the outermost body can freeze its frame.
    Suspend,
}

pub type Exec = Result<Control, NyxError>;

/// The statement class a resolved directive declares
/// (docs/resolution/decorator-semantics.md rule D3).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DirectiveKind {
    /// `with D: S` — `@display`.
    Execution,
    /// `T = D(rhs)` — `@database`.
    Value,
}

/// A statement-decorator diagnostic (`NYX1003`–`NYX1008`).
///
/// These are compile-time errors in the specification, raised here as a
/// `DirectiveError` (a `TypeError` subclass) so a program sees a documented
/// exception class and a stable code.
/// The diagnostic code for an `@display` target the placement matrix rejects,
/// or `None` when the target is supported
/// (docs/resolution/decorator-semantics.md, placement matrix).
///
/// An expression statement and the six compound statements are supported. A
/// plain assignment is `NYX1006` (`@display` is not a value directive), a
/// chained or multiple target is `NYX1008`, an annotated or augmented
/// assignment is `NYX1003`, and a simple statement that transfers control or
/// declares names is `NYX1007`.
pub fn execution_placement_error(kind: &StmtKind) -> Option<&'static str> {
    match kind {
        // `async for` and `async with` are excluded in v1.0: the direct
        // equivalent inside `async def` is plain `with display:`.
        StmtKind::With { is_async, .. } | StmtKind::For { is_async, .. } if *is_async => {
            Some("NYX1007")
        }
        StmtKind::Expr(_)
        | StmtKind::If { .. }
        | StmtKind::While { .. }
        | StmtKind::For { .. }
        | StmtKind::With { .. }
        | StmtKind::Try { .. }
        | StmtKind::Match { .. } => None,
        StmtKind::Assign { targets, .. } => {
            if targets.len() != 1 {
                Some("NYX1008")
            } else {
                Some("NYX1006")
            }
        }
        StmtKind::AnnAssign { .. } | StmtKind::AugAssign { .. } => Some("NYX1003"),
        _ => Some("NYX1007"),
    }
}

pub fn directive_error(code: &str, message: &str, help: &str) -> NyxError {
    let mut err = NyxError::new(
        "DirectiveError",
        format!("[{}] {} (help: {})", code, message, help),
    );
    err.code = Some(code.to_string());
    err
}

/// One step in a linearisation: a Python class, or a built-in type a class
/// inherits from.
///
/// The two are separate variants rather than one `Value` because a built-in
/// base has no attribute table of its own; an instance of the subclass holds the
/// underlying built-in value, and a lookup consults that.
pub use crate::value::MroItem;

/// One entry of the qualified-name stack: a running function (borrowed from
/// the call frame, so no string is cloned) or a class body being executed.
pub(crate) enum QualFrame {
    Function(Rc<Function>),
    Class(Rc<str>),
}

pub struct Interp {
    pub globals: Env,
    pub file: SourceFile,
    /// Everything the program has written to standard output so far.
    pub stdout: Vec<u8>,
    /// Everything the program has written to standard error. Kept separate from
    /// `stdout` so a caller can inspect it, and flushed to the real stream by
    /// the driver at the end of the run.
    pub stderr: Vec<u8>,
    /// Whether each write also goes straight to the real stream. A library
    /// caller wants the buffered result and nothing printed; the command-line
    /// driver wants both streams in the order the program wrote them.
    pub flush_output: bool,
    /// The scope each imported module's dict stands for. A module is exposed as
    /// a dict, but its body resolves names through an `Env`, so an attribute
    /// write such as `warnings.showwarning = f` has to reach both.
    ///
    /// The entry keeps its own `Rc` to the dict alongside the scope, so the
    /// address used as the key can never be handed to a different dict later.
    /// Holding only the address let a dropped module dict's slot be reused by
    /// an unrelated module, which then read the old module's scope.
    pub module_scopes:
        std::collections::HashMap<usize, (Rc<RefCell<crate::value::Dict>>, crate::value::Env)>,
    /// Tables a module deferred until a function needs them, with the scope
    /// they belong to: `unicodedata` holds back its name and decomposition
    /// tables, which are most of its bulk and which its property lookups never
    /// read, so importing it parses only the tables those lookups use.
    pub pending_tables: Vec<(String, crate::value::Env)>,
    pub call_depth: usize,
    pub max_depth: usize,
    pub steps: u64,
    pub step_limit: u64,
    /// The class and receiver of every method call currently on the stack;
    /// zero-argument `super()` reads the innermost entry.
    pub active_method: Vec<(Rc<Class>, Value)>,
    /// How many metaclass `__new__` calls are on the stack. A `super().__new__`
    /// there means `type.__new__`, which is the ordinary class builder.
    pub meta_reentering: u32,
    /// How many class bodies are currently executing. Annotated assignments
    /// inside one feed `__annotations__` rather than the module namespace.
    pub class_body_depth: u32,
    /// The `__annotations__` of the innermost class body, in declaration order.
    pub class_annotations: Vec<(String, Value)>,
    /// True while a user  runs, so the lookups it performs
    /// do not re-enter the hook.
    pub in_getattribute: bool,
    /// The exception instance each active `except` handler is processing;
    /// `raise` inside a handler records it as `__context__`.
    pub handling: Vec<Value>,
    /// The functions currently running, innermost last. A `raise` is not a
    /// call, so the frame it contributes to a traceback is named from here
    /// rather than from a callable. Storing the `Rc<Function>` makes pushing
    /// a frame a refcount bump instead of a `String` allocation.
    pub call_stack: Vec<Rc<Function>>,

    /// How many `except*` clause bodies are on the stack. A bare `raise` in one
    /// is a re-raise that the closing merge must restore, not a new exception.
    pub star_handling: u32,
    /// The generator body currently running, if any. Only a generator body can
    /// yield, and while it runs `eval`/`exec_block` route their suspension
    /// bookkeeping here (see the generator section at the end of this file).
    pub(crate) gen_run: Option<GenRun>,
    /// The generator whose body is executing. `eval_yield` freezes the frame
    /// into it when the body suspends.
    pub(crate) current_generator: Option<Rc<RefCell<Generator>>>,
    /// The value a resumed `yield` evaluates to (`send(v)`'s argument, or
    /// `None` for `next`).
    pub(crate) resume_value: Value,
    /// The qualified names of the classes and functions whose bodies are
    /// executing, innermost last. A `def` or `class` inside one of them gets a
    /// `__qualname__` prefixed with it, so a nested `def g` reports
    /// `f.<locals>.g` in an arity error. The flag marks a class body, whose
    /// members join with a plain dot.
    /// Compiled `re` patterns, keyed by their source text so `re.compile`
    /// followed by `pattern.search(...)` reuses one engine.
    pub regex_cache: std::collections::HashMap<String, crate::re::Regex>,
    /// Open files, keyed by the handle a file instance carries. `Value` has no
    /// file variant, so the descriptor lives here and the instance holds only
    /// the integer key.
    pub files: crate::files::FileTable,
    pub next_file_id: i64,
    /// The `io.TextIOWrapper` class a file instance is built from, made once.
    pub file_class: std::cell::RefCell<Option<Rc<Class>>>,
    /// The one `pathlib.Path` class, made on first use.
    pub path_class: std::cell::RefCell<Option<Rc<Class>>>,
    pub date_class: std::cell::RefCell<Option<Rc<Class>>>,
    pub datetime_class: std::cell::RefCell<Option<Rc<Class>>>,
    pub timezone_class: std::cell::RefCell<Option<Rc<Class>>>,
    pub template_class: std::cell::RefCell<Option<Rc<Class>>>,
    pub struct_time_class: std::cell::RefCell<Option<Rc<Class>>>,
    /// Every module this interpreter has imported, so `sys.modules` reports
    /// what was actually loaded and a repeat import hands back the same object
    /// rather than rebuilding it.
    pub module_cache: std::cell::RefCell<std::collections::HashMap<String, Value>>,
    /// Names whose module body is running right now, so a second import of one
    /// answers with the empty namespace instead of rebuilding it forever.
    pub importing: std::collections::HashSet<String>,
    pub defaultdict_class: std::cell::RefCell<Option<Rc<Class>>>,
    pub time_class: std::cell::RefCell<Option<Rc<Class>>>,
    pub timedelta_class: std::cell::RefCell<Option<Rc<Class>>>,
    pub(crate) qual_stack: Vec<QualFrame>,
    /// The module name of the file being run, used for `__module__` on type
    /// aliases. A script run by the CLI is `__main__`, as in CPython.
    pub main_module: String,
    /// Recycled slot vectors for slot-mode VM calls: a call takes one out,
    /// clears it, runs and returns it, so steady-state calls allocate no frame.
    pub(crate) slot_pool: Vec<Vec<Option<Value>>>,
    /// Recycled operand stacks for `run_chunk`.
    pub(crate) stack_pool: Vec<Vec<Value>>,
}

/// Bookkeeping for the generator body that is executing right now.
///
/// While a body runs, the recursive evaluator is still used for expressions
/// that contain no `yield`. A `yield` inside an expression aborts that
/// evaluation with `Control::Suspend`, unwinding the Rust stack up to the
/// statement that started it, which records here how to get back in.
pub(crate) struct GenRun {
    /// The value of the most recent `yield`, waiting for the frame to freeze.
    pub yielded: Option<Value>,
    /// Loops that are currently running, innermost last, with the position
    /// they had reached. A loop that suspends stores itself here; the resume
    /// path re-enters it in place instead of restarting it.
    pub loops: Vec<LoopPos>,
    /// Compound-statement blocks that are currently running, innermost last,
    /// with the index of the statement being executed in each. A `yield`
    /// inside `if`/`try`/`with`/loop bodies suspends there; the resume path
    /// re-enters the block at that statement rather than at its start.
    pub blocks: Vec<(BlockKey, usize)>,
    /// `finally` blocks entered so far that have not run yet, innermost last:
    /// `(statement id, environment, body, pending exception)`.
    pub finally: Vec<(NodeId, Env, Rc<Vec<Stmt>>, Option<NyxError>)>,
    /// `with` managers entered so far whose `__exit__` has not run yet,
    /// innermost last: `(owning statement id, manager)`.
    pub managers: Vec<(NodeId, Value)>,
    /// The iterator being driven by an in-flight `yield from`.
    pub yield_from_iter: Option<Value>,
    /// The `except*` merge state while a clause body is suspended at a
    /// `yield`, so the remaining clauses still run on resume, innermost last.
    pub star: Vec<StarRun>,
    /// The `finally` bodies that have *started* running (their remainder is
    /// what runs on resume) — currently unused, kept for symmetry.
    pub running_finally: bool,
    /// The value this resumption delivers to the suspended `yield`, waiting to
    /// be consumed by it. `None` means "not resuming"; a `Some` is taken by
    /// the first `yield` the re-running statement reaches.
    pub resume: Option<Value>,
    /// An exception `throw()`/`close()` injected at the suspended `yield`.
    /// The first `yield` the resumed statement reaches raises it.
    pub throw: Option<NyxError>,
    /// Set while a `yield from` delegation is being resumed: the delegation
    /// continues the sub-iterator rather than starting it again.
    pub resuming_yield_from: bool,
}

/// Identifies one executable block (`if` body, `try` handler, ...) inside a
/// generator body: the id of its owning statement plus a small tag.
pub(crate) type BlockKey = (NodeId, u32);

/// The `except*` merge state that must survive a `yield` inside a clause.
#[derive(Clone)]
pub(crate) struct StarRun {
    /// The `try` statement this belongs to.
    pub node: NodeId,
    /// The group the clauses are matched against.
    pub content: Value,
    /// Whether the original exception already was a group (affects a naked
    /// non-match, which re-raises the original exception unchanged).
    pub was_group: bool,
    /// The projection of `content` no clause has claimed yet.
    pub remaining: Option<Value>,
    /// Slots a clause re-raised with a bare `raise`.
    pub reraised: Vec<Value>,
    /// New exceptions the clauses raised.
    pub raised: Vec<Value>,
    /// Whether any clause matched (for the naked non-match rule).
    pub matched_any: bool,
    /// The clause whose body is running; `remaining` etc. are the state just
    /// before that body started.
    pub clause: usize,
    /// The subgroup `clause` matched, when its body suspended: resuming must
    /// continue that body instead of matching the clause again.
    pub clause_matched: Option<Value>,
}

/// A running loop's position inside a generator body.
#[derive(Clone)]
pub(crate) enum LoopPos {
    /// A `for` loop over a materialised sequence: the items it is running and
    /// how far it got. `pos` is the index of the item being run; `usize::MAX`
    /// means the loop is exhausted and only its `else` block is left.
    For {
        node: NodeId,
        items: Vec<Value>,
        pos: usize,
    },
    /// A `for` loop over a generator. Generators are driven lazily so an
    /// unbounded one does not have to be materialised, and `break` stops it
    /// without draining it. `current` is the item whose body is running;
    /// `done` says the generator is exhausted and only the `else` block is
    /// left (needed when a `yield` inside that block suspends).
    ForGen {
        node: NodeId,
        iter: Value,
        current: Option<Value>,
        done: bool,
    },
    /// A `while` loop identified by its node.
    While { node: NodeId },
}

impl Default for GenRun {
    fn default() -> GenRun {
        GenRun {
            yielded: None,
            loops: Vec::new(),
            blocks: Vec::new(),
            finally: Vec::new(),
            managers: Vec::new(),
            yield_from_iter: None,
            star: Vec::new(),
            running_finally: false,
            resume: None,
            throw: None,
            resuming_yield_from: false,
        }
    }
}

impl Interp {
    pub fn new(file: SourceFile) -> Interp {
        let globals = Env::root();
        for name in BUILTIN_NAMES {
            globals.define(name, crate::builtins::builtin(name));
        }
        // The two singletons CPython binds as ordinary names.
        globals.define("Ellipsis", Value::Ellipsis);
        globals.define("NotImplemented", Value::NotImplemented);
        // The two statement directives are ordinary module-level objects, so a
        // program can shadow them and the shadowing is detectable (rule D5 of
        // docs/resolution/decorator-semantics.md).
        crate::directives::reset();
        globals.define("display", crate::directives::make_display());
        globals.define("database", crate::directives::make_database());
        Interp {
            globals: globals.clone(),
            file,
            stdout: Vec::new(),
            stderr: Vec::new(),
            flush_output: false,
            module_scopes: std::collections::HashMap::new(),
            pending_tables: Vec::new(),
            call_depth: 0,
            max_depth: 900,
            steps: 0,
            step_limit: 200_000_000,
            active_method: Vec::new(),
            meta_reentering: 0,
            class_body_depth: 0,
            class_annotations: Vec::new(),
            in_getattribute: false,
            handling: Vec::new(),
            call_stack: Vec::new(),
            star_handling: 0,
            gen_run: None,
            current_generator: None,
            resume_value: Value::None,
            regex_cache: std::collections::HashMap::new(),
            files: std::collections::HashMap::new(),
            next_file_id: 1,
            file_class: std::cell::RefCell::new(None),
            path_class: std::cell::RefCell::new(None),
            date_class: std::cell::RefCell::new(None),
            datetime_class: std::cell::RefCell::new(None),
            timezone_class: std::cell::RefCell::new(None),
            template_class: std::cell::RefCell::new(None),
            struct_time_class: std::cell::RefCell::new(None),
            module_cache: std::cell::RefCell::new(std::collections::HashMap::new()),
            importing: std::collections::HashSet::new(),
            defaultdict_class: std::cell::RefCell::new(None),
            time_class: std::cell::RefCell::new(None),
            timedelta_class: std::cell::RefCell::new(None),
            qual_stack: Vec::new(),
            main_module: "__main__".to_string(),
            slot_pool: Vec::new(),
            stack_pool: Vec::new(),
        }
    }

    /// The module a `type` statement in `env` belongs to: `__main__` for the
    /// script, which is what CPython reports for a `TypeAliasType` created at
    /// any depth of that script.
    pub fn current_module(&self, _env: &Env) -> String {
        self.main_module.clone()
    }

    /// A traceback frame at `span`, with the file and source line it names.
    ///
    /// The frame records its own file because a failure inside an imported
    /// module belongs to that module's source, not to whichever script happened
    /// to call it.
    pub(crate) fn frame_for(&self, span: Span, line: u32, column: u32, is_call: bool) -> Frame {
        Frame {
            function: self
                .call_stack
                .last()
                .map(|f| f.name.clone())
                .unwrap_or_else(|| "<module>".to_string()),
            span,
            line,
            column,
            path: self.file.path.clone(),
            text: self.file.line_text(line).trim_end().to_string(),
            end_column: self.file.position(span.end).column,
            is_call,
        }
    }

    pub fn line_col(&self, span: Span) -> (u32, u32) {
        let pos = self.file.position(span.start);
        (pos.line, pos.column)
    }

    /// Execute a module body that the caller has already parsed.
    pub fn run_body(&mut self, body: &[Stmt]) -> Result<(), NyxError> {
        let env = self.globals.clone();
        // The body run here is the program the user asked for, so it is
        // `__main__`; a module reached through `import` carries its own name
        // instead. Both also see their docstring.
        env.define("__name__", Value::str("__main__"));
        // `__file__` is the path the program was read from, which a script uses
        // to find files beside itself. A program fed on standard input has no
        // path, so the name CPython reports for that case is used instead.
        let path = self.file.path.clone();
        env.define(
            "__file__",
            Value::str(if path.is_empty() { "<stdin>" } else { &path }),
        );
        if let Some(doc) = extract_docstring(body) {
            env.define("__doc__", Value::str(&doc));
        }
        // Tier 1: run the module body as verified bytecode when it compiles.
        if crate::vm::enabled() {
            if let Some(chunk) = crate::vm::compile_module(body) {
                self.run_chunk_env(&chunk, Some(&env), None)?;
                return Ok(());
            }
        }
        self.exec_block(body, &env)?;
        Ok(())
    }

    /// Execute a module body the runtime supplies, into a scope the caller owns.
    ///
    /// A pure-logic standard library module is real NYXO source, and its scope
    /// becomes the module dict, so the body needs `__name__` just as an
    /// imported file's does.
    pub fn run_module_body(&mut self, body: &[Stmt], env: &Env) -> Result<(), NyxError> {
        if let Some(doc) = extract_docstring(body) {
            env.define("__doc__", Value::str(&doc));
        }
        let outer = std::mem::replace(&mut self.globals, env.clone());
        let result = match if crate::vm::enabled() {
            crate::vm::compile_module(body)
        } else {
            None
        } {
            Some(chunk) => self.run_chunk_env(&chunk, Some(env), None).map(|_| ()),
            None => self.exec_block(body, env).map(|_| ()),
        };
        self.globals = outer;
        result?;
        Ok(())
    }

    /// `run_module_body` with the module's own source as the current file.
    ///
    /// A traceback records the file each frame ran in, so a failure inside an
    /// imported module has to name that module's source rather than the script
    /// that imported it. The file is put back afterwards, which is what keeps
    /// the next import honest.
    pub fn run_module_body_in(
        &mut self,
        file: nyx_frontend::source::SourceFile,
        body: &[Stmt],
        env: &Env,
    ) -> Result<(), NyxError> {
        // The module's own name is what `__module__` reports for the classes it
        // defines, so it is swapped in alongside the file it came from.
        let module = file.path.trim_matches(['<', '>']).to_string();
        let outer = std::mem::replace(&mut self.file, file);
        let outer_module = std::mem::replace(&mut self.main_module, module);
        let result = self.run_module_body(body, env);
        self.main_module = outer_module;
        self.file = outer;
        result
    }

    pub fn exec_block(&mut self, body: &[Stmt], env: &Env) -> Exec {
        for stmt in body {
            self.steps += 1;
            if self.steps > self.step_limit {
                return Err(NyxError::runtime_error(
                    "step limit exceeded; possible infinite loop",
                ));
            }
            match self.exec_stmt(stmt, env) {
                Ok(Control::Normal) => continue,
                Ok(other) => return Ok(other),
                Err(mut err) => {
                    // The innermost traceback frame is where the failure
                    // actually happened. A `raise` records its own frame, but
                    // an error raised by an operator, an attribute lookup or a
                    // builtin has none yet, so the statement that triggered it
                    // supplies one. Without this the callee frame was lost and
                    // the caller's name was printed in its place.
                    if err.trace.is_empty() && !err.is_suspension() {
                        let (line, column) = self.line_col(stmt.span);
                        err.trace
                            .push(self.frame_for(stmt.span, line, column, false));
                    }
                    return Err(err);
                }
            }
        }
        Ok(Control::Normal)
    }

    /// Execute a compound statement's body, remembering where it got to so a
    /// `yield` inside it resumes at that statement instead of re-running the
    /// block from the start.
    ///
    /// `key` is unique to the block within the generator body. Outside a
    /// generator (`gen_run` is `None`) this is just `exec_block`.
    pub(crate) fn exec_block_keyed(&mut self, key: BlockKey, body: &[Stmt], env: &Env) -> Exec {
        if self.gen_run.is_none() {
            return self.exec_block(body, env);
        }
        let mut i = {
            let run = self.gen_run.as_ref().unwrap();
            match run.blocks.iter().rev().find(|(k, _)| *k == key) {
                Some((_, idx)) => *idx,
                None => 0,
            }
        };
        if i >= body.len() {
            // The whole block already ran; only its completion is left.
            self.gen_run
                .as_mut()
                .unwrap()
                .blocks
                .retain(|(k, _)| *k != key);
            return Ok(Control::Normal);
        }
        if !self
            .gen_run
            .as_ref()
            .unwrap()
            .blocks
            .iter()
            .any(|(k, _)| *k == key)
        {
            self.gen_run.as_mut().unwrap().blocks.push((key, 0));
        }
        loop {
            if i >= body.len() {
                self.gen_run
                    .as_mut()
                    .unwrap()
                    .blocks
                    .retain(|(k, _)| *k != key);
                return Ok(Control::Normal);
            }
            self.steps += 1;
            if self.steps > self.step_limit {
                return Err(NyxError::runtime_error(
                    "step limit exceeded; possible infinite loop",
                ));
            }
            if let Some((_, idx)) = self
                .gen_run
                .as_mut()
                .unwrap()
                .blocks
                .iter_mut()
                .find(|(k, _)| *k == key)
            {
                *idx = i;
            }
            match self.exec_stmt(&body[i], env) {
                Ok(Control::Normal) => i += 1,
                Ok(Control::Suspend) => return Ok(Control::Suspend),
                Ok(other) => {
                    self.gen_run
                        .as_mut()
                        .unwrap()
                        .blocks
                        .retain(|(k, _)| *k != key);
                    return Ok(other);
                }
                Err(e) if e.is_suspension() => return Err(e),
                Err(e) => {
                    self.gen_run
                        .as_mut()
                        .unwrap()
                        .blocks
                        .retain(|(k, _)| *k != key);
                    return Err(e);
                }
            }
        }
    }

    pub fn exec_stmt(&mut self, stmt: &Stmt, env: &Env) -> Exec {
        match &stmt.kind {
            StmtKind::Expr(e) => {
                self.eval(e, env)?;
                Ok(Control::Normal)
            }
            StmtKind::Assign { targets, value } => {
                let v = self.eval(value, env)?;
                for t in targets {
                    self.assign(t, v.clone(), env)?;
                }
                Ok(Control::Normal)
            }
            StmtKind::AugAssign { target, op, value } => {
                let current = self.eval(target, env)?;
                let rhs = self.eval(value, env)?;
                let result = self.aug_binop(*op, &current, &rhs)?;
                self.assign(target, result, env)?;
                Ok(Control::Normal)
            }
            StmtKind::AnnAssign {
                target,
                annotation,
                value,
            } => {
                if let Some(v) = value {
                    let v = self.eval(v, env)?;
                    self.assign(target, v, env)?;
                }
                // An annotated assignment records the annotation, and a class
                // body keeps those on `__annotations__` in declaration order,
                // which is what `dataclasses` reads.
                let ann = self.eval(annotation, env)?;
                if let ExprKind::Name(n) = &target.kind {
                    if self.class_body_depth > 0 {
                        self.note_class_annotation(n, ann);
                    } else {
                        self.note_module_annotation(env, n, ann);
                    }
                }
                Ok(Control::Normal)
            }
            StmtKind::If { cond, body, orelse } => {
                // A branch that suspended at a `yield` resumes inside that
                // branch. The condition was already decided on the pass that
                // entered it, so it must not be evaluated again: re-testing it
                // could now be false and would skip the suspended statement
                // entirely.
                let body_key = (stmt.id, 0);
                let else_key = (stmt.id, 1);
                let resuming_body = self
                    .gen_run
                    .as_ref()
                    .is_some_and(|r| r.blocks.iter().any(|(k, _)| *k == body_key));
                let resuming_else = self
                    .gen_run
                    .as_ref()
                    .is_some_and(|r| r.blocks.iter().any(|(k, _)| *k == else_key));
                if resuming_body {
                    return self.exec_block_keyed(body_key, body, env);
                }
                if resuming_else {
                    return self.exec_block_keyed(else_key, orelse, env);
                }
                let c = self.eval(cond, env)?;
                if c.is_truthy() {
                    self.exec_block_keyed(body_key, body, env)
                } else {
                    self.exec_block_keyed(else_key, orelse, env)
                }
            }
            StmtKind::While { cond, body, orelse } => {
                let mut broken = false;
                // Inside a generator body the loop's position is recorded in
                // `gen_run.loops`, so a `yield` in the body can resume the loop
                // where it stopped instead of restarting it. Record it by node
                // id and only once: a later resume re-enters this statement.
                let tracked = self.gen_run.is_some();
                if tracked {
                    let run = self.gen_run.as_mut().unwrap();
                    if !run.loops.iter().any(|l| l.node() == stmt.id) {
                        run.loops.push(LoopPos::While { node: stmt.id });
                    }
                }
                // Re-entering after a `yield` must continue at the suspension
                // point. The body (or `else`) block still has a cursor, so the
                // condition already tested on the previous pass must not be
                // evaluated again: that would consume the value sent in before
                // the suspended `yield` sees it, and could re-run the loop
                // head's side effects.
                let body_key = (stmt.id, 0);
                let else_key = (stmt.id, 1);
                let resuming_body = self
                    .gen_run
                    .as_ref()
                    .is_some_and(|r| r.blocks.iter().any(|(k, _)| *k == body_key));
                let resuming_else = self
                    .gen_run
                    .as_ref()
                    .is_some_and(|r| r.blocks.iter().any(|(k, _)| *k == else_key));
                let mut skip_head = resuming_body || resuming_else;
                loop {
                    if !skip_head {
                        let c = self.eval(cond, env)?;
                        if !c.is_truthy() {
                            break;
                        }
                    }
                    skip_head = false;
                    // A suspension in `else` resumes straight into it.
                    if resuming_else {
                        break;
                    }
                    self.steps += 1;
                    if self.steps > self.step_limit {
                        return Err(NyxError::runtime_error(
                            "step limit exceeded; possible infinite loop",
                        ));
                    }
                    match self.exec_block_keyed(body_key, body, env)? {
                        Control::Normal => {}
                        Control::Break => {
                            broken = true;
                            break;
                        }
                        Control::Continue => continue,
                        Control::Return(v) => return Ok(Control::Return(v)),
                        // The loop is still running; the frame keeps the
                        // recorded position and re-enters this statement.
                        Control::Suspend => return Ok(Control::Suspend),
                    }
                }
                // `else` runs only when the loop was not cut short by `break`.
                let result = if broken {
                    Ok(Control::Normal)
                } else {
                    self.exec_block_keyed((stmt.id, 1), orelse, env)
                };
                let suspended = match &result {
                    Ok(Control::Suspend) => true,
                    Err(e) => e.is_suspension(),
                    _ => false,
                };
                if !suspended {
                    if let Some(run) = self.gen_run.as_mut() {
                        run.loops.retain(|l| l.node() != stmt.id);
                    }
                }
                result
            }
            StmtKind::For {
                target,
                iter,
                body,
                orelse,
                is_async: _,
            } => {
                // Inside a generator body this loop may be re-entered after a
                // `yield` in its body: if a position is recorded for this
                // statement, continue from it instead of restarting.
                let resumed = self.take_loop_pos(stmt.id);
                let tracked = self.gen_run.is_some();
                enum ForRun {
                    Items(Vec<Value>, usize),
                    /// A machine-word `range` walked without materialising a
                    /// `Vec<Value>` of every element. Only used outside
                    /// generator bodies, where a loop position has to be
                    /// serialisable into `gen_run`.
                    Range(i64, i64, i64),
                    Gen(Value, Option<Value>, bool),
                }
                let mut run = match resumed {
                    Some(LoopPos::For { items, pos, .. }) => ForRun::Items(items, pos),
                    Some(LoopPos::ForGen {
                        iter,
                        current,
                        done,
                        ..
                    }) => ForRun::Gen(iter, current, done),
                    _ => {
                        let it = self.eval(iter, env)?;
                        // A generator or a user iterator is only advanced as
                        // far as the loop body consumes it, so `break` leaves
                        // the iterator part-used and an unbounded iterator does
                        // not hang the loop. Built-in containers are still
                        // materialised, which is free because they are already
                        // materialised.
                        match self.streaming_iterator(&it) {
                            Some(it) => ForRun::Gen(it, None, false),
                            None => match it {
                                Value::Range(start, stop, step) if !tracked => {
                                    ForRun::Range(start, stop, step)
                                }
                                other => ForRun::Items(self.iter_values(&other)?, 0),
                            },
                        }
                    }
                };
                // Record this loop by node id, not by vector index: a nested
                // loop that resumes removes its own entry, which would shift
                // any later index out from under this loop.
                if tracked {
                    let entry = match &run {
                        ForRun::Items(items, pos) => LoopPos::For {
                            node: stmt.id,
                            items: items.clone(),
                            pos: *pos,
                        },
                        ForRun::Gen(iter, current, done) => LoopPos::ForGen {
                            node: stmt.id,
                            iter: iter.clone(),
                            current: current.clone(),
                            done: *done,
                        },
                        // Range loops are only built when `tracked` is false.
                        ForRun::Range(..) => unreachable!(),
                    };
                    self.gen_run.as_mut().unwrap().loops.push(entry);
                }
                let mut broke = false;
                match &mut run {
                    ForRun::Items(items, start) => {
                        // An exhausted loop (recorded with `usize::MAX`) has
                        // only its `else` block left to run.
                        if *start == usize::MAX {
                            *start = items.len();
                        }
                        let mut idx = *start;
                        // A body suspended at a `yield` resumes where it
                        // stopped; the item it was processing is not fetched
                        // or bound again.
                        let mut resuming_body = self
                            .gen_run
                            .as_ref()
                            .is_some_and(|r| r.blocks.iter().any(|(k, _)| *k == (stmt.id, 0)));
                        while idx < items.len() {
                            let item = items[idx].clone();
                            if tracked {
                                if let Some(run) = self.gen_run.as_mut() {
                                    if let Some(LoopPos::For { pos, .. }) =
                                        run.loops.iter_mut().find(|l| l.node() == stmt.id)
                                    {
                                        *pos = idx;
                                    }
                                }
                            }
                            if !resuming_body {
                                self.assign(target, item, env)?;
                            }
                            resuming_body = false;
                            self.steps += 1;
                            if self.steps > self.step_limit {
                                return Err(NyxError::runtime_error(
                                    "step limit exceeded; possible infinite loop",
                                ));
                            }
                            match self.exec_block_keyed((stmt.id, 0), body, env)? {
                                Control::Normal => {}
                                Control::Break => {
                                    broke = true;
                                    break;
                                }
                                Control::Continue => {}
                                Control::Return(v) => return Ok(Control::Return(v)),
                                Control::Suspend => return Ok(Control::Suspend),
                            }
                            idx += 1;
                        }
                        // Before running `else`, mark the loop exhausted so a
                        // `yield` inside `else` resumes past the loop.
                        if tracked && !broke {
                            if let Some(run) = self.gen_run.as_mut() {
                                if let Some(LoopPos::For { pos, .. }) =
                                    run.loops.iter_mut().find(|l| l.node() == stmt.id)
                                {
                                    *pos = usize::MAX;
                                }
                            }
                        }
                    }
                    ForRun::Range(cur, stop, step) => {
                        // `tracked` is false here, so there is no generator
                        // position to maintain and no resumption state.
                        let mut resuming_body = false;
                        while if *step > 0 {
                            *cur < *stop
                        } else {
                            *cur > *stop
                        } {
                            let item = Value::Int(*cur);
                            if !resuming_body {
                                self.assign(target, item, env)?;
                            }
                            resuming_body = false;
                            self.steps += 1;
                            if self.steps > self.step_limit {
                                return Err(NyxError::runtime_error(
                                    "step limit exceeded; possible infinite loop",
                                ));
                            }
                            match self.exec_block_keyed((stmt.id, 0), body, env)? {
                                Control::Normal => {}
                                Control::Break => {
                                    broke = true;
                                    break;
                                }
                                Control::Continue => {}
                                Control::Return(v) => return Ok(Control::Return(v)),
                                Control::Suspend => return Ok(Control::Suspend),
                            }
                            match cur.checked_add(*step) {
                                Some(next) => *cur = next,
                                None => break,
                            }
                        }
                    }
                    ForRun::Gen(iter, current, done) => {
                        // A body suspended at a `yield` keeps the item it was
                        // processing: it is neither re-fetched nor re-bound.
                        let mut resuming_body = self
                            .gen_run
                            .as_ref()
                            .is_some_and(|r| r.blocks.iter().any(|(k, _)| *k == (stmt.id, 0)));
                        while !*done {
                            if current.is_none() {
                                match self.next_via_protocol(iter)? {
                                    Some(v) => {
                                        if tracked {
                                            if let Some(run) = self.gen_run.as_mut() {
                                                if let Some(LoopPos::ForGen { current, .. }) = run
                                                    .loops
                                                    .iter_mut()
                                                    .find(|l| l.node() == stmt.id)
                                                {
                                                    *current = Some(v.clone());
                                                }
                                            }
                                        }
                                        *current = Some(v);
                                    }
                                    None => {
                                        *done = true;
                                        if tracked {
                                            if let Some(run) = self.gen_run.as_mut() {
                                                if let Some(LoopPos::ForGen { done, .. }) = run
                                                    .loops
                                                    .iter_mut()
                                                    .find(|l| l.node() == stmt.id)
                                                {
                                                    *done = true;
                                                }
                                            }
                                        }
                                        break;
                                    }
                                }
                            }
                            let item = current.clone().unwrap();
                            if !resuming_body {
                                self.assign(target, item, env)?;
                            }
                            resuming_body = false;
                            self.steps += 1;
                            if self.steps > self.step_limit {
                                return Err(NyxError::runtime_error(
                                    "step limit exceeded; possible infinite loop",
                                ));
                            }
                            let outcome = self.exec_block_keyed((stmt.id, 0), body, env);
                            match outcome {
                                Ok(Control::Normal) | Ok(Control::Continue) => {
                                    // The item is finished; the next pass
                                    // advances the iterator.
                                    *current = None;
                                    if tracked {
                                        if let Some(run) = self.gen_run.as_mut() {
                                            if let Some(LoopPos::ForGen { current, .. }) =
                                                run.loops.iter_mut().find(|l| l.node() == stmt.id)
                                            {
                                                *current = None;
                                            }
                                        }
                                    }
                                }
                                Ok(Control::Break) => {
                                    broke = true;
                                    break;
                                }
                                Ok(Control::Return(v)) => return Ok(Control::Return(v)),
                                Ok(Control::Suspend) => return Ok(Control::Suspend),
                                Err(e) => return Err(e),
                            }
                        }
                    }
                }
                // `else` runs only when the loop was not cut short by `break`.
                let result = if broke {
                    Ok(Control::Normal)
                } else {
                    self.exec_block_keyed((stmt.id, 1), orelse, env)
                };
                // A finished loop no longer owes its position, but a loop
                // whose `else` suspended must keep it: the frozen frame is
                // restored by re-entering this statement. A suspension reaches
                // here either as `Control::Suspend` or as the sentinel error.
                let suspended = match &result {
                    Ok(Control::Suspend) => true,
                    Err(e) => e.is_suspension(),
                    _ => false,
                };
                if !suspended {
                    if let Some(run) = self.gen_run.as_mut() {
                        run.loops.retain(|l| l.node() != stmt.id);
                    }
                }
                result
            }
            StmtKind::FunctionDef {
                name,
                type_params,
                params,
                body,
                decorators,
                returns: _,
                is_async,
            } => {
                let mut defaults = Vec::new();
                for p in params {
                    let d = match &p.default {
                        Some(e) => Some(self.eval(e, env)?),
                        None => None,
                    };
                    defaults.push(d);
                }
                // PEP 695: the parameters are evaluated once, here, in the scope
                // the `def` runs in; they do not leak into that scope afterwards.
                let mut param_values = Vec::new();
                for p in type_params {
                    param_values.push(type_var_from_param(self, p, env)?);
                }
                // PEP 695: the body can read the parameter (`def g[T](x):
                // return T`), but the name must not leak into the enclosing
                // scope, so the parameters live in a child of the defining
                // scope that becomes the function's closure.
                let captured = env.closure_parent();
                let closure = if param_values.is_empty() {
                    captured.clone()
                } else {
                    let child = Env::child(&captured);
                    for p in &param_values {
                        if let Value::TypeVar(tv) = p {
                            child.define(&tv.name, p.clone());
                        }
                    }
                    child
                };
                let doc = extract_docstring(body);
                let qualname = self.qualified_name(name);
                let func = Rc::new(Function {
                    name: name.clone(),
                    qualname,
                    type_params: param_values,
                    params: params.clone(),
                    body: body.clone(),
                    closure,
                    defaults,
                    is_async: *is_async,
                    doc,
                    attrs: RefCell::new(std::collections::HashMap::new()),
                    has_yield: std::cell::Cell::new(None),
                    vm_chunk: RefCell::new(None),
                    jit_code: RefCell::new(None),
            jit_dead: std::cell::Cell::new(false),
                    call_count: std::cell::Cell::new(0),
                });
                let mut value = Value::Function(func);
                for deco in decorators.iter().rev() {
                    let dv = self.eval(deco, env)?;
                    value = self.call_value(&dv, vec![value], Vec::new())?;
                }
                env.define(name, value);
                Ok(Control::Normal)
            }
            StmtKind::ClassDef {
                name,
                type_params,
                bases,
                body,
                decorators,
                kwargs,
            } => {
                let mut base_values = Vec::new();
                for b in bases {
                    base_values.push(self.eval(b, env)?);
                }
                // PEP 695: a class body sees its own parameters, so they are
                // bound in the class scope rather than the enclosing one.
                let mut param_values = Vec::new();
                for p in type_params {
                    param_values.push(type_var_from_param(self, p, env)?);
                }
                let class_env = Env::class_child(env);
                for p in &param_values {
                    if let Value::TypeVar(tv) = p {
                        class_env.define(&tv.name, p.clone());
                    }
                }
                let qualname = self.qualified_name(name);
                // `Meta.__prepare__` runs before the body, so it sees the
                // header keywords and can seed the namespace.
                let (meta, keywords) = self.split_class_keywords(kwargs, env)?;
                let prepared = self.call_prepare(&meta, name, &base_values, &keywords)?;
                let class = Rc::new(Class {
                    name: name.clone(),
                    qualname: qualname.clone(),
                    module: RefCell::new(String::new()),
                    type_params: param_values,
                    bases: base_values.clone(),
                    attrs: RefCell::new(StrMap::default()),
                    attr_order: RefCell::new(Vec::new()),
                    slots: RefCell::new(Vec::new()),
                    has_dict: RefCell::new(true),
                    metaclass: RefCell::new(None),
                    mro_cache: RefCell::new(None),
                    plain_cache: Cell::new(0),
                });
                class_env.define("__name__", Value::str(name));
                for (k, v) in prepared.unwrap_or_default() {
                    class_env.define(&k, v);
                }
                // Restore whatever the enclosing scope was collecting, so a
                // nested class body does not inherit this one's annotations.
                let outer_annotations = std::mem::take(&mut self.class_annotations);
                self.class_body_depth += 1;
                // A docstring is the class's `__doc__`, taken from the body
                // before the statements run so a later rebinding does not
                // change it.
                if let Some(doc) = extract_docstring(body) {
                    class_env.define("__doc__", Value::str(&doc));
                }
                self.qual_stack.push(QualFrame::Class(Rc::from(qualname.as_str())));
                for s in body {
                    if let StmtKind::FunctionDef { .. } = &s.kind {
                        self.exec_stmt(s, &class_env)?;
                    } else if let StmtKind::Pass = &s.kind {
                    } else {
                        self.exec_stmt(s, &class_env)?;
                    }
                }
                self.qual_stack.pop();
                self.class_body_depth -= 1;
                let annotations = std::mem::replace(&mut self.class_annotations, outer_annotations);
                if !annotations.is_empty() {
                    let mut ann = Dict::new();
                    for (k, v) in &annotations {
                        ann.insert(Value::str(k), v.clone());
                    }
                    class_env.define("__annotations__", Value::Dict(Rc::new(RefCell::new(ann))));
                }
                let mut collected = HashMap::new();
                let mut order = Vec::new();
                {
                    let scope = class_env.0.borrow();
                    for k in scope.order.iter() {
                        if k == "__name__" {
                            continue;
                        }
                        if let Some(v) = scope.vars.get(k) {
                            collected.insert(k.clone(), v.clone());
                            order.push(k.clone());
                        }
                    }
                }
                // Keyword arguments reach the metaclass and the class hooks;
                // `metaclass=` was split out above for `__prepare__`.
                let value = self.make_class_with(
                    &class,
                    base_values,
                    collected,
                    Some(qualname.clone()),
                    meta,
                    keywords,
                    order,
                )?;
                let mut value = value;
                for deco in decorators.iter().rev() {
                    let dv = self.eval(deco, env)?;
                    value = self.call_value(&dv, vec![value], Vec::new())?;
                }
                env.define(name, value);
                Ok(Control::Normal)
            }
            StmtKind::Return(e) => {
                let v = match e {
                    Some(e) => self.eval(e, env)?,
                    None => Value::None,
                };
                Ok(Control::Return(v))
            }
            StmtKind::Break => Ok(Control::Break),
            StmtKind::Continue => Ok(Control::Continue),
            StmtKind::Pass => Ok(Control::Normal),
            StmtKind::Global(names) => {
                for n in names {
                    env.declare_global(n);
                }
                Ok(Control::Normal)
            }
            StmtKind::Nonlocal(names) => {
                for n in names {
                    env.declare_nonlocal(n);
                }
                Ok(Control::Normal)
            }
            StmtKind::Del(targets) => {
                for t in targets {
                    match &t.kind {
                        ExprKind::Name(n) => {
                            env.0.borrow_mut().vars.remove(n);
                        }
                        ExprKind::Subscript(obj, idx) => {
                            let o = self.eval(obj, env)?;
                            if let ExprKind::Slice { lower, upper, step } = &idx.kind {
                                let lo = match lower {
                                    Some(e) => Some(self.eval(e, env)?),
                                    None => None,
                                };
                                let hi = match upper {
                                    Some(e) => Some(self.eval(e, env)?),
                                    None => None,
                                };
                                let st = match step {
                                    Some(e) => Some(self.eval(e, env)?),
                                    None => None,
                                };
                                self.slice_delete(&o, lo, hi, st)?;
                            } else {
                                let i = self.eval(idx, env)?;
                                self.del_item(&o, &i)?;
                            }
                        }
                        ExprKind::Attribute(obj, name) => {
                            // One path for `del`, so data-descriptor
                            // `__delete__`, property deleters and plain
                            // instance/class deletion all agree with
                            // `delattr`.
                            let o = self.eval(obj, env)?;
                            self.del_attr(&o, name)?;
                        }
                        _ => {
                            return Err(NyxError::runtime_error("invalid del target"));
                        }
                    }
                }
                Ok(Control::Normal)
            }
            StmtKind::Import(names) => {
                for (module, alias) in names {
                    let v = builtins::import_module(module, self)?;
                    // `import a.b` binds `a`, not `b`, and the caller reaches
                    // `b` through it. Without a real package object the parent
                    // is a dict holding just the child, which is enough for the
                    // attribute access the statement promises.
                    let name = match alias {
                        Some(alias) => alias.clone(),
                        None => match module.split_once('.') {
                            Some((parent, child)) => {
                                // The parent is the real module when one exists,
                                // so `import os.path` still reaches `os.sep`; only
                                // an unknown parent falls back to a namespace.
                                let pkg = match builtins::import_module(parent, self) {
                                    Ok(Value::Dict(d)) => {
                                        d.borrow_mut().insert(Value::str(child), v);
                                        Value::Dict(d)
                                    }
                                    _ => {
                                        let mut d = crate::value::Dict::default();
                                        d.insert(Value::str("__nyx_module__"), Value::Bool(true));
                                        d.insert(Value::str(child), v);
                                        Value::Dict(Rc::new(RefCell::new(d)))
                                    }
                                };
                                env.define(parent, pkg);
                                continue;
                            }
                            None => module.clone(),
                        },
                    };
                    env.define(&name, v);
                }
                Ok(Control::Normal)
            }
            StmtKind::ImportFrom {
                module,
                names,
                level: _,
            } => {
                // `from a.b import c` imports the submodule, and also makes
                // `a.b` reachable through the parent package, so a later
                // `a.b.c` resolves the way CPython allows.
                let m = builtins::import_module(module, self)?;
                if let Some((parent, child)) = module.split_once('.') {
                    if let Some(existing) = env.get(parent) {
                        if let Value::Dict(d) = existing {
                            d.borrow_mut().insert(Value::str(child), m.clone());
                        }
                    }
                }
                for (name, alias) in names {
                    if name == "*" {
                        continue;
                    }
                    // `from package import member` imports the submodule when
                    // the attribute is not there yet, which is what makes
                    // `from importlib import util` work before anything has
                    // imported `importlib.util`.
                    let v = match self.get_attr(&m, name) {
                        Ok(v) => v,
                        Err(_) => {
                            let submodule = format!("{}.{}", module, name);
                            if name.contains('.') || !crate::module_exists(&submodule) {
                                // A name that is neither an attribute nor a
                                // submodule is `ImportError`, not the
                                // `AttributeError` the lookup raised: CPython
                                // reports "cannot import name 'x' from 'm'", and
                                // only `ImportError` is catchable the way a
                                // caller writes it.
                                return Err(NyxError::new(
                                    "ImportError",
                                    format!("cannot import name '{}' from '{}'", name, module),
                                ));
                            }
                            let loaded = builtins::import_module(&submodule, self)?;
                            if let Value::Dict(d) = &m {
                                d.borrow_mut().insert(Value::str(name), loaded.clone());
                            }
                            loaded
                        }
                    };
                    env.define(alias.as_deref().unwrap_or(name), v);
                }
                Ok(Control::Normal)
            }
            // A `raise` is the innermost frame of its own traceback, which a
            // call never records because nothing was called.
            StmtKind::Raise { exc, cause } => match self.exec_raise(exc, cause, env) {
                Ok(c) => Ok(c),
                Err(mut err) => {
                    if err.trace.is_empty() {
                        let (line, column) = self.line_col(stmt.span);
                        err.trace
                            .push(self.frame_for(stmt.span, line, column, false));
                    }
                    Err(err)
                }
            },
            StmtKind::Try {
                body,
                handlers,
                orelse,
                finally,
            } => self.exec_try(stmt.id, body, handlers, orelse, finally, env),
            StmtKind::With {
                items,
                body,
                is_async: _,
            } => self.exec_with(stmt.id, items, body, env),
            StmtKind::Match { subject, cases } => {
                let value = self.eval(subject, env)?;
                for (ci, case) in cases.iter().enumerate() {
                    let mut binds: Vec<(String, Value)> = Vec::new();
                    if !self.pattern_matches(&case.pattern, &value, &mut binds, env)? {
                        continue;
                    }
                    for (name, bound) in binds {
                        env.set(&name, bound);
                    }
                    if let Some(guard) = &case.guard {
                        if !self.eval(guard, env)?.is_truthy() {
                            continue;
                        }
                    }
                    return self.exec_block_keyed((stmt.id, ci as u32), &case.body, env);
                }
                Ok(Control::Normal)
            }
            StmtKind::Assert { test, msg } => {
                let v = self.eval(test, env)?;
                if v.is_truthy() {
                    return Ok(Control::Normal);
                }
                let message = match msg {
                    Some(m) => {
                        let mv = self.eval(m, env)?;
                        mv.to_display()
                    }
                    None => String::new(),
                };
                Err(NyxError::new("AssertionError", message))
            }
            StmtKind::Train { model, config } => {
                let _ = model;
                if let Some(c) = config {
                    let _ = self.eval(c, env)?;
                }
                Err(NyxError::new(
                    "NotImplementedError",
                    "train statements require the AI engine, which is not implemented yet",
                ))
            }
            StmtKind::Decorated(d) => self.exec_decorated(stmt.id, d, env),
            StmtKind::AsyncDirective(inner) => self.exec_stmt(inner, env),
            // `type NAME[P] = VALUE` binds a lazy alias and introduces the type
            // parameters in the surrounding scope first, exactly like CPython:
            // the statement itself evaluates no part of `VALUE`.
            StmtKind::TypeAlias {
                name,
                type_params,
                value,
            } => {
                let module = self.current_module(env);
                let mut params = Vec::new();
                let mut param_values = Vec::new();
                for p in type_params {
                    params.push(TypeParam {
                        name: p.name.clone(),
                        kind: p.kind,
                        bound: p.bound.clone(),
                        default: p.default.clone(),
                    });
                    let tv = type_var_from_param(self, p, env)?;
                    // PEP 695 does not leak the parameter name into the
                    // enclosing scope, but the alias body still has to see it,
                    // so the alias keeps its own scope for `__value__` and
                    // `T` is hidden by evaluating in a child of `env`.
                    param_values.push(tv);
                }
                let alias = TypeAliasType {
                    name: name.clone(),
                    value: value.clone(),
                    env: env.clone(),
                    module,
                    type_params: params,
                    type_param_values: param_values,
                    evaluated: false,
                    cached: None,
                };
                env.define(name, Value::TypeAlias(Rc::new(RefCell::new(alias))));
                Ok(Control::Normal)
            }
        }
    }
}

/// Build the runtime `TypeVar` object for a PEP 695 parameter.
///
/// `bound` and `default` are expressions in the declaring scope, so they are
/// evaluated here, once, at the point the parameter comes into being — exactly
/// when CPython evaluates them.
pub fn type_var_from_param(
    interp: &mut Interp,
    p: &TypeParam,
    env: &Env,
) -> Result<Value, NyxError> {
    // A bound or default written as a built-in type name (`T: int`) is bound to
    // the `Builtin` function in this tier, so it is normalized to the type
    // object that CPython reports.
    let as_type = |interp: &mut Interp, e: &Expr| -> Result<Value, NyxError> {
        let v = interp.eval(e, env)?;
        Ok(match &v {
            Value::Builtin(b) if is_builtin_type_name(b.name) => {
                Value::BuiltinType(Rc::from(&*b.name))
            }
            other => other.clone(),
        })
    };
    let bound = match &p.bound {
        Some(e) => Some(as_type(interp, e)?),
        None => None,
    };
    let default = match &p.default {
        Some(e) => Some(as_type(interp, e)?),
        None => None,
    };
    // PEP 695 builds the parameter through `typing`, so CPython reports
    // `__module__` as `'typing'` rather than the declaring module.
    let module = "typing".to_string();
    Ok(Value::TypeVar(Rc::new(TypeVarObj {
        name: p.name.clone(),
        kind: p.kind,
        bound,
        default,
        module,
    })))
}

pub fn extract_docstring(body: &[Stmt]) -> Option<String> {
    if let Some(first) = body.first() {
        if let StmtKind::Expr(Expr {
            kind: ExprKind::Str(s),
            ..
        }) = &first.kind
        {
            return Some(s.clone());
        }
    }
    None
}

/// The type a PEP 695 parameter object reports as its own type name.
pub fn type_var_type_name(kind: TypeParamKind) -> &'static str {
    match kind {
        TypeParamKind::TypeVar => "TypeVar",
        TypeParamKind::TypeVarTuple => "TypeVarTuple",
        TypeParamKind::ParamSpec => "ParamSpec",
    }
}

/// A generic alias produced by subscripting a type alias: `Alias[int]`.
///
/// CPython builds a `types.GenericAlias` (`list[T]`, `dict[T, U]`); other alias
/// values are opaque, so this tier reports their origin as the alias itself.
pub struct TypeAliasInstance {
    pub origin: Value,
    pub args: Vec<Value>,
}

impl TypeAliasInstance {
    /// `repr` and `str` of a subscripted alias: `Alias[int, str]`.
    ///
    /// CPython renders a type argument by its bare name (`list[int]`, not
    /// `list[<class 'int'>]`). This tier binds built-in type names to `Builtin`
    /// functions, whose `repr` is the function form, so those are unwrapped
    /// here to match.
    pub fn text(&self) -> String {
        let origin = alias_part(&self.origin);
        let args: Vec<String> = self.args.iter().map(alias_part).collect();
        format!("{}[{}]", origin, args.join(", "))
    }
}

/// One component of a generic alias: a built-in type name prints bare.
fn alias_part(v: &Value) -> String {
    match v {
        Value::Builtin(b) if is_builtin_type_name(b.name) => b.name.to_string(),
        // A built-in type object prints bare inside a subscript.
        Value::BuiltinType(name) => name.to_string(),
        other => other.repr(),
    }
}

/// Is `v` something CPython accepts as an operand of a PEP 604 union?
///
/// A type object, a built-in type name, or a `None` literal all qualify; `int |
/// None` is a union, while `1 | None` is a plain `TypeError`.
/// Is `v` one of the set-like containers the bitwise operators accept?
///
/// A dict view is set-like too, which is why `{1} | d.keys()` is a set.
fn set_like(v: &Value) -> bool {
    matches!(
        v,
        Value::Set(_) | Value::FrozenSet(_) | Value::DictView(_, _)
    )
}

fn is_union_operand(v: &Value) -> bool {
    match v {
        Value::BuiltinType(_)
        | Value::Class(_)
        | Value::Union(_)
        | Value::TypeAlias(_)
        | Value::TypeAliasInstance(_)
        | Value::None => true,
        Value::Builtin(b) => is_builtin_type_name(b.name),
        // An instance that defines `__or__`/`__ror__` keeps its own behaviour;
        // this predicate only covers the built-in fallback below.
        _ => false,
    }
}

/// The explicit `NoneType` a `None` operand stands for in a union.
///
/// CPython records `int | None` as `(int, NoneType)`, so a `__args__` entry is a
/// type object rather than the singleton; rendering still says `None`.
fn none_type() -> Value {
    Value::BuiltinType(Rc::from("NoneType"))
}

/// `l | r` for type operands: a PEP 604 `types.UnionType`.
///
/// Members are flattened, kept in insertion order and de-duplicated, so
/// `int | str | None` and `(int | str) | None` produce the same value, and
/// `int | int` collapses to `int`.
fn build_union(l: &Value, r: &Value) -> Value {
    // `None` is a union member as the type `NoneType`, not the singleton, and a
    // built-in type name is recorded as a type object rather than the function
    // this tier binds the name to.
    let normalize = |v: &Value| -> Value {
        match v {
            Value::None => none_type(),
            Value::Builtin(b) if is_builtin_type_name(b.name) => {
                Value::BuiltinType(Rc::from(&*b.name))
            }
            other => other.clone(),
        }
    };
    let mut members: Vec<Value> = Vec::new();
    let push = |v: &Value, out: &mut Vec<Value>| {
        let v = &normalize(v);
        if let Value::Union(inner) = v {
            for one in inner.iter() {
                if !out.iter().any(|x| x.eq_value(one)) {
                    out.push(one.clone());
                }
            }
        } else if !out.iter().any(|x| x.eq_value(v)) {
            out.push(v.clone());
        }
    };
    push(l, &mut members);
    push(r, &mut members);
    // A union of one member is that member, exactly as CPython flattens
    // `int | int` back to `int`.
    if members.len() == 1 {
        return members.pop().expect("a single union member");
    }
    Value::Union(Rc::new(members))
}

/// `Alias[args]` for any value: a generic alias is instantiated, an ordinary
/// type is asked for its own subscript, and anything else is a `TypeError`.
pub fn type_subscription(
    interp: &mut Interp,
    origin: &Value,
    args: Vec<Value>,
) -> Result<Value, NyxError> {
    if let Value::TypeAlias(alias) = origin {
        let borrowed = alias.borrow();
        if borrowed.type_params.is_empty() {
            return Err(NyxError::type_error(
                "Only generic type aliases are subscriptable",
            ));
        }
        return Ok(Value::TypeAliasInstance(Rc::new(TypeAliasInstance {
            origin: origin.clone(),
            args,
        })));
    }
    let _ = interp;
    if args.len() == 1 {
        return Err(NyxError::type_error(format!(
            "'{}' object is not subscriptable",
            origin.repr()
        )));
    }
    Err(NyxError::type_error(format!(
        "'{}' object is not subscriptable",
        origin.repr()
    )))
}

/// Is this one of the names CPython binds to a built-in type object?
pub(crate) fn is_builtin_type_name(name: &str) -> bool {
    matches!(
        name,
        "int"
            | "float"
            | "bool"
            | "str"
            | "bytes"
            | "bytearray"
            | "list"
            | "dict"
            | "set"
            | "tuple"
            | "frozenset"
            | "range"
            | "object"
            | "type"
            | "complex"
    )
}

impl Interp {
    /// `list[T]`, `dict[str, int]`: a `types.GenericAlias` over a built-in type.
    /// The subject of the subscript is the builtin type name, so it prints as
    /// `list[T]` and `type()` reports `GenericAlias`.
    pub fn builtin_type_subscript(&self, name: &str, args: Vec<Value>) -> Value {
        Value::TypeAliasInstance(Rc::new(TypeAliasInstance {
            origin: Value::BuiltinType(Rc::from(name)),
            args,
        }))
    }

    /// `Alias.__value__`: evaluate the right-hand side once, in the scope the
    /// statement ran in, and remember the result.
    pub fn type_alias_value(
        &mut self,
        alias: &Rc<RefCell<TypeAliasType>>,
    ) -> Result<Value, NyxError> {
        if alias.borrow().evaluated {
            return Ok(alias.borrow().cached.clone().unwrap_or(Value::None));
        }
        let (expr, env, params) = {
            let a = alias.borrow();
            (a.value.clone(), a.env.clone(), a.type_param_values.clone())
        };
        // PEP 695 evaluates the alias value in a scope where the parameters are
        // bound, which is why `type Pair[T] = dict[T, T]` can name `T` while
        // `T` is invisible to the rest of the module.
        let scope = if params.is_empty() {
            env
        } else {
            let child = Env::child(&env);
            for p in &params {
                if let Value::TypeVar(tv) = p {
                    child.define(&tv.name, p.clone());
                }
            }
            child
        };
        let value = self.eval(&expr, &scope)?;
        let mut a = alias.borrow_mut();
        a.evaluated = true;
        a.cached = Some(value.clone());
        Ok(value)
    }
}

impl Interp {
    pub fn eval(&mut self, e: &Expr, env: &Env) -> Result<Value, NyxError> {
        self.steps += 1;
        if self.steps > self.step_limit {
            return Err(NyxError::runtime_error(
                "step limit exceeded; possible infinite loop",
            ));
        }
        match &e.kind {
            ExprKind::Name(name) => env
                .get(name)
                .ok_or_else(|| NyxError::name_error(format!("name '{}' is not defined", name))),
            ExprKind::Int(i) => Ok(crate::value::int_lit_value(i)),
            ExprKind::Float(f) => Ok(Value::Float(*f)),
            ExprKind::Complex(re, im) => Ok(Value::Complex(*re, *im)),
            ExprKind::Str(s) => Ok(Value::str(s)),
            ExprKind::Bool(b) => Ok(Value::Bool(*b)),
            ExprKind::None => Ok(Value::None),
            ExprKind::Ellipsis => Ok(Value::Ellipsis),
            ExprKind::Bytes(bytes) => Ok(Value::bytes(bytes.clone())),
            ExprKind::FString(parts) => Ok(Value::str(&self.eval_fstring(parts, env)?)),
            ExprKind::Tuple(items) => {
                let mut out = Vec::new();
                for item in items {
                    if let ExprKind::Starred(inner) = &item.kind {
                        let v = self.eval(inner, env)?;
                        out.extend(self.iter_values(&v)?);
                    } else {
                        out.push(self.eval(item, env)?);
                    }
                }
                Ok(Value::tuple(out))
            }
            ExprKind::List(items) => {
                let mut out = Vec::new();
                for item in items {
                    if let ExprKind::Starred(inner) = &item.kind {
                        let v = self.eval(inner, env)?;
                        out.extend(self.iter_values(&v)?);
                    } else {
                        out.push(self.eval(item, env)?);
                    }
                }
                Ok(Value::list(out))
            }
            ExprKind::Set(items) => {
                let mut out: Vec<Value> = Vec::new();
                for item in items {
                    let v = self.eval(item, env)?;
                    self.set_insert(&mut out, v)?;
                }
                Ok(Value::set(out))
            }
            ExprKind::Dict(entries) => {
                let mut d = Dict::new();
                for (key, value) in entries {
                    match key {
                        Some(k) => {
                            let kv = self.eval(k, env)?;
                            let vv = self.eval(value, env)?;
                            self.dict_insert_keyed(&mut d, kv, vv)?;
                        }
                        None => {
                            let vv = self.eval(value, env)?;
                            if let Value::Dict(other) = vv {
                                let pairs = other.borrow().entries.clone();
                                for (k, v) in pairs {
                                    self.dict_insert_keyed(&mut d, k, v)?;
                                }
                            } else {
                                return Err(NyxError::type_error(
                                    "a dict unpacking target must be a mapping",
                                ));
                            }
                        }
                    }
                }
                Ok(Value::Dict(Rc::new(RefCell::new(d))))
            }
            ExprKind::BinOp(op, left, right) => {
                let l = self.eval(left, env)?;
                let r = self.eval(right, env)?;
                self.binop(*op, &l, &r)
            }
            ExprKind::UnaryOp(op, inner) => {
                let v = self.eval(inner, env)?;
                self.unary_value(*op, v)
            }
            ExprKind::BoolOp(kind, items) => {
                let mut last = Value::None;
                for item in items {
                    last = self.eval(item, env)?;
                    match kind {
                        BoolOpKind::And => {
                            if !last.is_truthy() {
                                return Ok(last);
                            }
                        }
                        BoolOpKind::Or => {
                            if last.is_truthy() {
                                return Ok(last);
                            }
                        }
                    }
                }
                Ok(last)
            }
            ExprKind::Compare(left, ops) => {
                let mut l = self.eval(left, env)?;
                for (op, right_expr) in ops {
                    let r = self.eval(right_expr, env)?;
                    let ok = self.compare(*op, &l, &r)?;
                    if !ok {
                        return Ok(Value::Bool(false));
                    }
                    l = r;
                }
                Ok(Value::Bool(true))
            }
            ExprKind::Call {
                func,
                args,
                capability,
            } => {
                // The overwhelmingly common call has only positional
                // arguments. Evaluate it without allocating the keyword and
                // unpacking vectors the general path needs, and call a method
                // directly when the callee is `obj.name`.
                let simple = args
                    .iter()
                    .all(|a| !a.starred && !a.double_starred && a.name.is_none());
                if simple {
                    let result = if let ExprKind::Attribute(obj, name) = &func.kind {
                        let recv = self.eval(obj, env)?;
                        let mut pos = Vec::with_capacity(args.len());
                        for arg in args {
                            pos.push(self.eval(&arg.value, env)?);
                        }
                        self.call_method_value(&recv, name, pos, Vec::new())
                    } else {
                        let f = self.eval(func, env)?;
                        let mut pos = Vec::with_capacity(args.len());
                        for arg in args {
                            pos.push(self.eval(&arg.value, env)?);
                        }
                        self.call_value(&f, pos, Vec::new())
                    };
                    return match result {
                        Ok(v) => Ok(v),
                        Err(mut err) => {
                            let (line, column) = self.line_col(e.span);
                            err.trace.push(self.frame_for(e.span, line, column, true));
                            let _ = capability;
                            Err(err)
                        }
                    };
                }
                let f = self.eval(func, env)?;
                let mut pos = Vec::new();
                let mut kw: Vec<(String, Value)> = Vec::new();
                let mut star_args: Vec<Value> = Vec::new();
                let mut star_kw: Vec<(String, Value)> = Vec::new();
                for arg in args {
                    if arg.double_starred {
                        let v = self.eval(&arg.value, env)?;
                        if let Value::Dict(d) = v {
                            for (k, val) in d.borrow().entries.iter() {
                                match k {
                                    Value::Str(s) => star_kw.push((s.to_string(), val.clone())),
                                    _ => {
                                        return Err(NyxError::type_error(
                                            "keywords must be strings",
                                        ))
                                    }
                                }
                            }
                        } else {
                            return Err(NyxError::type_error(
                                "argument after ** must be a mapping",
                            ));
                        }
                    } else if arg.starred {
                        let v = self.eval(&arg.value, env)?;
                        star_args.extend(self.iter_values(&v)?);
                    } else {
                        let v = self.eval(&arg.value, env)?;
                        match &arg.name {
                            Some(n) => kw.push((n.clone(), v)),
                            None => pos.push(v),
                        }
                    }
                }
                pos.extend(star_args);
                kw.extend(star_kw);
                let result = self.call_value(&f, pos, kw);
                match result {
                    Ok(v) => Ok(v),
                    Err(mut err) => {
                        let (line, column) = self.line_col(e.span);
                        // The frame being left is the caller's, so its name is
                        // the function that is running, not the callee's.
                        err.trace.push(self.frame_for(e.span, line, column, true));
                        let _ = capability;
                        Err(err)
                    }
                }
            }
            ExprKind::Attribute(obj, name) => {
                let v = self.eval(obj, env)?;
                self.get_attr(&v, name)
            }
            ExprKind::Subscript(obj, index) => {
                let o = self.eval(obj, env)?;
                match &index.kind {
                    ExprKind::Slice { lower, upper, step } => {
                        let lo = match lower {
                            Some(e) => Some(self.eval(e, env)?),
                            None => None,
                        };
                        let hi = match upper {
                            Some(e) => Some(self.eval(e, env)?),
                            None => None,
                        };
                        let st = match step {
                            Some(e) => Some(self.eval(e, env)?),
                            None => None,
                        };
                        self.slice_value(&o, lo, hi, st)
                    }
                    _ => {
                        let i = self.eval(index, env)?;
                        self.index_get(&o, &i)
                    }
                }
            }
            ExprKind::Slice { .. } => {
                Err(NyxError::runtime_error("slice used outside a subscript"))
            }
            ExprKind::Lambda(params, body) => {
                let mut defaults = Vec::new();
                for p in params {
                    let d = match &p.default {
                        Some(e) => Some(self.eval(e, env)?),
                        None => None,
                    };
                    defaults.push(d);
                }
                Ok(Value::Function(Rc::new(Function {
                    name: "<lambda>".to_string(),
                    qualname: self.qualified_name("<lambda>"),
                    type_params: Vec::new(),
                    params: params.clone(),
                    body: vec![Stmt {
                        id: 0,
                        span: body.span,
                        kind: StmtKind::Return(Some((**body).clone())),
                    }],
                    closure: env.clone(),
                    defaults,
                    is_async: false,
                    doc: None,
                    attrs: RefCell::new(std::collections::HashMap::new()),
                    has_yield: std::cell::Cell::new(Some(false)),
                    vm_chunk: RefCell::new(None),
                    jit_code: RefCell::new(None),
            jit_dead: std::cell::Cell::new(false),
                    call_count: std::cell::Cell::new(0),
                })))
            }
            ExprKind::IfExp(cond, then, orelse) => {
                let c = self.eval(cond, env)?;
                if c.is_truthy() {
                    self.eval(then, env)
                } else {
                    self.eval(orelse, env)
                }
            }
            ExprKind::ListComp(expr, comps) => {
                let mut scopes = Vec::new();
                self.comprehension_envs(comps, 0, env, &mut scopes)?;
                let mut out = Vec::with_capacity(scopes.len());
                for scope in scopes {
                    out.push(self.eval(expr, &scope)?);
                }
                Ok(Value::list(out))
            }
            ExprKind::SetComp(expr, comps) => {
                let mut scopes = Vec::new();
                self.comprehension_envs(comps, 0, env, &mut scopes)?;
                let mut out: Vec<Value> = Vec::new();
                for scope in scopes {
                    let v = self.eval(expr, &scope)?;
                    self.set_insert(&mut out, v)?;
                }
                Ok(Value::set(out))
            }
            ExprKind::GeneratorExp(expr, comps) => {
                let mut scopes = Vec::new();
                self.comprehension_envs(comps, 0, env, &mut scopes)?;
                let mut out = Vec::with_capacity(scopes.len());
                for scope in scopes {
                    out.push(self.eval(expr, &scope)?);
                }
                Ok(Value::list(out))
            }
            ExprKind::DictComp(key, value, comps) => {
                let mut scopes = Vec::new();
                self.comprehension_envs(comps, 0, env, &mut scopes)?;
                let mut d = Dict::new();
                for scope in scopes {
                    let k = self.eval(key, &scope)?;
                    let v = self.eval(value, &scope)?;
                    self.dict_insert_keyed(&mut d, k, v)?;
                }
                Ok(Value::Dict(Rc::new(RefCell::new(d))))
            }
            ExprKind::Yield { value, from } => self.eval_yield(value.as_deref(), *from, env),
            ExprKind::Starred(inner) => self.eval(inner, env),
            ExprKind::NamedExpr(name, value) => {
                let v = self.eval(value, env)?;
                env.set_local(name, v.clone());
                Ok(v)
            }
            ExprKind::Await(inner) => {
                let v = self.eval(inner, env)?;
                Ok(v)
            }
        }
    }

    fn comprehension_envs(
        &mut self,
        comps: &[Comprehension],
        index: usize,
        env: &Env,
        out: &mut Vec<Env>,
    ) -> Result<(), NyxError> {
        if index >= comps.len() {
            out.push(env.snapshot());
            return Ok(());
        }
        let comp = &comps[index];
        let iterable = self.eval(&comp.iter, env)?;
        let items = self.iter_values(&iterable)?;
        let inner = Env::child(env);
        for item in items {
            self.assign(&comp.target, item, &inner)?;
            let mut ok = true;
            for cond in &comp.conditions {
                let c = self.eval(cond, &inner)?;
                if !c.is_truthy() {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            self.comprehension_envs(comps, index + 1, &inner, out)?;
        }
        Ok(())
    }

    pub fn assign(&mut self, target: &Expr, value: Value, env: &Env) -> Result<(), NyxError> {
        match &target.kind {
            ExprKind::Name(name) => {
                env.set(name, value);
                Ok(())
            }
            ExprKind::Attribute(obj, name) => {
                let o = self.eval(obj, env)?;
                self.set_attr(&o, name, value)
            }
            ExprKind::Subscript(obj, index) => {
                let o = self.eval(obj, env)?;
                if let ExprKind::Slice { lower, upper, step } = &index.kind {
                    let lo = match lower {
                        Some(e) => Some(self.eval(e, env)?),
                        None => None,
                    };
                    let hi = match upper {
                        Some(e) => Some(self.eval(e, env)?),
                        None => None,
                    };
                    let st = match step {
                        Some(e) => Some(self.eval(e, env)?),
                        None => None,
                    };
                    return self.slice_assign(&o, lo, hi, st, value);
                }
                let i = self.eval(index, env)?;
                self.index_set(&o, &i, value)
            }
            ExprKind::Tuple(items) | ExprKind::List(items) => {
                let values = self.iter_values(&value)?;
                let star_pos = items
                    .iter()
                    .position(|i| matches!(i.kind, ExprKind::Starred(_)));
                match star_pos {
                    Some(pos) => {
                        let after = items.len() - pos - 1;
                        if values.len() < items.len() - 1 {
                            return Err(NyxError::value_error(format!(
                                "not enough values to unpack (expected at least {}, got {})",
                                items.len() - 1,
                                values.len()
                            )));
                        }
                        for i in 0..pos {
                            self.assign(&items[i], values[i].clone(), env)?;
                        }
                        let rest: Vec<Value> = values[pos..values.len() - after].to_vec();
                        if let ExprKind::Starred(inner) = &items[pos].kind {
                            self.assign(inner, Value::list(rest), env)?;
                        }
                        for k in 0..after {
                            self.assign(
                                &items[pos + 1 + k],
                                values[values.len() - after + k].clone(),
                                env,
                            )?;
                        }
                    }
                    None => {
                        if values.len() != items.len() {
                            return Err(NyxError::value_error(format!(
                                "cannot unpack {} values into {} targets",
                                values.len(),
                                items.len()
                            )));
                        }
                        for (t, v) in items.iter().zip(values.into_iter()) {
                            self.assign(t, v, env)?;
                        }
                    }
                }
                Ok(())
            }
            ExprKind::Starred(inner) => self.assign(inner, value, env),
            _ => Err(NyxError::runtime_error("cannot assign to this expression")),
        }
    }

    pub fn del_item(&mut self, obj: &Value, index: &Value) -> Result<(), NyxError> {
        if let Value::Instance(_) = obj {
            if let Ok(method) = self.get_attr(obj, "__delitem__") {
                self.call_value(&method, vec![index.clone()], Vec::new())?;
                return Ok(());
            }
        }
        match obj {
            Value::List(items) => {
                let i = self.normalize_index(index, items.borrow().len())?;
                items.borrow_mut().remove(i);
                Ok(())
            }
            Value::Dict(d) => {
                if d.borrow_mut().remove(index).is_some() {
                    Ok(())
                } else {
                    Err(NyxError::key_error_with(
                        index.clone(),
                        builtins::repr_value(self, index)?,
                    ))
                }
            }
            // `del b[i]` removes one byte; `del b[a:b:c]` removes the slice.
            Value::ByteArray(b) => {
                if let Value::Slice(..) = index {
                    let (lo, hi, step) = {
                        let mut buf = b.borrow_mut();
                        self.slice_bounds_tuple(&mut buf, index)?
                    };
                    let mut targets: Vec<usize> = Vec::new();
                    {
                        let buf = b.borrow();
                        let n = buf.len() as i64;
                        let mut i = lo;
                        if step > 0 {
                            while i < hi && i < n {
                                targets.push(i as usize);
                                i += step;
                            }
                        } else {
                            while i > hi && i >= 0 {
                                targets.push(i as usize);
                                i += step;
                            }
                        }
                    }
                    targets.sort_unstable();
                    let mut buf = b.borrow_mut();
                    for index in targets.into_iter().rev() {
                        buf.remove(index);
                    }
                    return Ok(());
                }
                let i = self.normalize_index_in(index, b.borrow().len(), "bytearray")?;
                b.borrow_mut().remove(i);
                Ok(())
            }
            _ => Err(NyxError::type_error(format!(
                "'{}' object does not support item deletion",
                obj.type_name()
            ))),
        }
    }
}
impl Interp {
    /// Set algebra for `| & - ^`; results keep a deterministic order.
    fn union_of(&mut self, op: &BinOp, l: &Value, r: &Value) -> Result<Vec<Value>, NyxError> {
        // A `dict` key or item view is set-like, so it participates in the
        // same `|`, `&`, `-` and `^` operations CPython allows.
        let items = |v: &Value| -> Vec<Value> {
            match v {
                Value::Set(s) => s.borrow().to_vec(),
                Value::FrozenSet(s) => (**s).clone(),
                Value::DictView(d, kind) => {
                    let d = d.borrow();
                    d.entries
                        .iter()
                        .map(|(k, val)| match kind {
                            DictViewKind::Keys => k.clone(),
                            DictViewKind::Items => Value::tuple(vec![k.clone(), val.clone()]),
                            DictViewKind::Values => val.clone(),
                        })
                        .collect()
                }
                _ => Vec::new(),
            }
        };
        let (left, right) = (items(l), items(r));
        match op {
            BinOp::BitOr => {
                // `|` keeps the left set's members first, then adds the right
                // set's unseen members, so the result is itself a set.
                let mut out: Vec<Value> = Vec::new();
                for v in left.iter().chain(right.iter()) {
                    self.set_insert(&mut out, v.clone())?;
                }
                Ok(out)
            }
            BinOp::BitAnd => {
                // `&` keeps order from the left operand.
                let mut out: Vec<Value> = Vec::new();
                for v in left.iter() {
                    if self.set_member(&right, v)? {
                        self.set_insert(&mut out, v.clone())?;
                    }
                }
                Ok(out)
            }
            BinOp::BitXor => {
                let mut out: Vec<Value> = Vec::new();
                for v in left.iter() {
                    if !self.set_member(&right, v)? {
                        self.set_insert(&mut out, v.clone())?;
                    }
                }
                for v in right.iter() {
                    if !self.set_member(&left, v)? {
                        self.set_insert(&mut out, v.clone())?;
                    }
                }
                Ok(out)
            }
            _ => {
                // `-` removes the right operand's members from the left.
                let mut out: Vec<Value> = Vec::new();
                for v in left.iter() {
                    if !self.set_member(&right, v)? {
                        self.set_insert(&mut out, v.clone())?;
                    }
                }
                Ok(out)
            }
        }
    }

    /// Whether `item` is a member of `items`, hashing and comparing a set member
    /// the way `set_insert` does.
    pub fn set_member(&mut self, items: &[Value], item: &Value) -> Result<bool, NyxError> {
        let wanted = self.hash_value(item, HashUse::SetElement)?;
        for existing in items.iter() {
            let stored = match self.hash_value(existing, HashUse::SetElement) {
                Ok(h) => h,
                Err(_) => continue,
            };
            if stored == wanted && self.keys_equal(existing, item) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn call_value(
        &mut self,
        f: &Value,
        args: Vec<Value>,
        kw: Vec<(String, Value)>,
    ) -> Result<Value, NyxError> {
        match f {
            Value::Function(func) => self.call_function(func, args, kw),
            Value::Builtin(b) => builtins::call_builtin(b.name, args, kw, self),
            Value::BoundBuiltin(receiver, name) => {
                let mut bound = Vec::with_capacity(args.len() + 1);
                bound.push((**receiver).clone());
                bound.extend(args);
                builtins::call_builtin(name, bound, kw, self)
            }
            Value::BoundMethodOf(recv, name, start) => {
                for candidate in self.mro(start) {
                    let found = candidate.attrs.borrow().get(name).cloned();
                    let Some(attr) = found else { continue };
                    match attr {
                        Value::Function(func) => {
                            let mut bound = Vec::with_capacity(args.len() + 1);
                            bound.push((**recv).clone());
                            bound.extend(args);
                            self.active_method
                                .push((Rc::clone(&candidate), (**recv).clone()));
                            let result = self.call_function(&func, bound, kw);
                            self.active_method.pop();
                            return result;
                        }
                        Value::ClassMethod(f) => {
                            // `super().m()` inside a classmethod binds the
                            // found method to the receiver class, so
                            // `cls(...)` still builds the subclass.
                            let bound_class = match &**recv {
                                Value::Class(_) => (**recv).clone(),
                                _ => Value::Class(Rc::clone(&candidate)),
                            };
                            let mut bound = vec![bound_class];
                            bound.extend(args);
                            self.active_method
                                .push((Rc::clone(&candidate), (**recv).clone()));
                            let result = self.call_function(&f, bound, kw);
                            self.active_method.pop();
                            return result;
                        }
                        other => return self.bind_member(&candidate, recv, other, name),
                    }
                }
                Err(NyxError::attribute_error(format!(
                    "'super' object has no attribute '{}'",
                    name
                )))
            }
            Value::BoundMethod(recv, name) => {
                if let Value::Generator(g) = &**recv {
                    return self.gen_method(g, name, args);
                }
                if let Some(r) = self.builtin_iterator_method(recv, name) {
                    return r;
                }
                let receiver_class = match &**recv {
                    Value::Instance(inst) => Some(Rc::clone(&inst.borrow().class)),
                    Value::Class(c) => Some(Rc::clone(c)),
                    _ => None,
                };
                if let Some(class) = receiver_class {
                    // A class object is an instance of its metaclass, so a
                    // metaclass method such as `__call__` resolves here once
                    // the class's own MRO has no answer.
                    if matches!(&**recv, Value::Class(_)) {
                        if let Some(Value::Class(meta_class)) = &class.metaclass.borrow().clone() {
                            if self.class_lookup(&class, name).is_none() {
                                if let Some(Value::Function(func)) =
                                    self.class_lookup(meta_class, name)
                                {
                                    let mut bound = Vec::with_capacity(args.len() + 1);
                                    bound.push((**recv).clone());
                                    bound.extend(args);
                                    // A zero-argument `super()` inside the
                                    // metaclass method needs an active frame.
                                    self.active_method.push((
                                        Rc::clone(meta_class),
                                        Value::Class(Rc::clone(&class)),
                                    ));
                                    let result = self.call_function(&func, bound, kw);
                                    self.active_method.pop();
                                    return result;
                                }
                            }
                        }
                    }
                    if let Some(Value::ClassMethod(f)) = self.class_lookup(&class, name) {
                        let mut bound = Vec::with_capacity(args.len() + 1);
                        bound.push(Value::Class(Rc::clone(&class)));
                        bound.extend(args);
                        // A zero-argument `super()` inside a classmethod needs
                        // an active frame too, bound to the class rather than
                        // to an instance.
                        let owner = self
                            .mro(&class)
                            .into_iter()
                            .find(|c| {
                                matches!(c.attrs.borrow().get(name), Some(Value::ClassMethod(_)))
                            })
                            .unwrap_or_else(|| Rc::clone(&class));
                        self.active_method
                            .push((owner, Value::Class(Rc::clone(&class))));
                        let result = self.call_function(&f, bound, kw);
                        self.active_method.pop();
                        return result;
                    }
                    if let Some(Value::Function(func)) = self.class_lookup(&class, name) {
                        // The owner is the class that actually defines this
                        // function, not merely the first class with that name,
                        // so `super()` inside an inherited method resolves
                        // from the right place in the MRO.
                        let owner = self
                            .mro(&class)
                            .into_iter()
                            .find(|c| {
                                matches!(
                                    c.attrs.borrow().get(name),
                                    Some(Value::Function(g)) if Rc::ptr_eq(g, &func)
                                )
                            })
                            .unwrap_or_else(|| Rc::clone(&class));
                        let mut bound = Vec::with_capacity(args.len() + 1);
                        bound.push((**recv).clone());
                        bound.extend(args);
                        self.active_method.push((owner, (**recv).clone()));
                        let result = self.call_function(&func, bound, kw);
                        self.active_method.pop();
                        return result;
                    }
                }
                builtins::call_method(recv, name, args, kw, self)
            }
            Value::Class(class) => {
                // Native AI classes (tensors, layers, models, agents, ...) are
                // constructed by the Rust runtime rather than by running a
                // NYXO `__init__`.
                if let Some(key) = crate::ai::class_ctor_key(class) {
                    return crate::ai::construct(&key, args, kw, self);
                }
                // A metaclass `__call__` intercepts instantiation entirely, so
                // it sees the class and the arguments and decides what to
                // return.
                let meta = class.metaclass.borrow().clone();
                let meta_call = meta.and_then(|m| {
                    let meta_class = match &m {
                        Value::Class(c) => Rc::clone(c),
                        _ => return None,
                    };
                    self.class_lookup(&meta_class, "__call__")
                });
                if let Some(callable) = meta_call {
                    let meta_class = match class.metaclass.borrow().clone() {
                        Some(Value::Class(c)) => c,
                        _ => Rc::clone(class),
                    };
                    let bound = self.bind_member(
                        &meta_class,
                        &Value::Class(Rc::clone(class)),
                        callable,
                        "__call__",
                    )?;
                    self.meta_reentering += 1;
                    let result = self.call_value(&bound, args, kw);
                    self.meta_reentering -= 1;
                    return result;
                }
                self.instantiate_class(class, args, kw)
            }
            Value::Instance(_) => {
                let callable = self.get_attr(f, "__call__");
                match callable {
                    Ok(c) => self.call_value(&c, args, kw),
                    Err(_) => Err(NyxError::type_error(format!(
                        "'{}' object is not callable",
                        f.type_name()
                    ))),
                }
            }
            // An `operator` getter is a marker dict whose name is a runtime
            // string, so the call reaches it here rather than as a `Function`.
            Value::Dict(_) => match crate::modules::getter_call(f, &args, self) {
                Some(r) => r,
                None => Err(NyxError::type_error("'dict' object is not callable")),
            },
            // CPython spells this `'typing.TypeAliasType' object is not
            // callable`, which names the module too.
            Value::TypeAlias(_) => Err(NyxError::type_error(
                "'typing.TypeAliasType' object is not callable",
            )),
            // A built-in type object is a constructor: `set([1])` and
            // `list(x)` reach the same implementation whether the name was
            // written in the source or obtained from `type(x)`.
            Value::BuiltinType(name) => {
                builtins::call_builtin_type_name(name, args, kw, self)
            }
            _ => Err(NyxError::type_error(format!(
                "'{}' object is not callable",
                f.type_name()
            ))),
        }
    }

    /// Whether `class` or an ancestor defines `__call__`, which is what makes
    /// an instance of it callable.
    pub fn class_has_call(&self, class: &Rc<Class>) -> bool {
        self.class_lookup(class, "__call__").is_some()
    }

    /// The attribute names an object exposes, which is what `dir(x)` reports.
    pub fn attr_names(&mut self, target: &Value) -> Vec<String> {
        let mut names = Vec::new();
        match target {
            Value::Instance(inst) => {
                let inst_ref = inst.borrow();
                for k in inst_ref.attr_order.iter() {
                    names.push(k.clone());
                }
                let class = Rc::clone(&inst_ref.class);
                drop(inst_ref);
                for owner in self.mro(&class) {
                    for k in owner.attrs.borrow().keys() {
                        names.push(k.clone());
                    }
                }
            }
            Value::Class(class) => {
                let class = Rc::clone(class);
                for owner in self.mro(&class) {
                    for k in owner.attrs.borrow().keys() {
                        names.push(k.clone());
                    }
                }
            }
            Value::Dict(d) => {
                // A dictionary's own string keys are attributes of it, which is
                // how `d.keys` and `d["keys"]` can both be reached.
                let keys: Vec<String> = {
                    let d = d.borrow();
                    d.entries
                        .iter()
                        .filter_map(|(k, _)| match k {
                            Value::Str(s) => Some(s.to_string()),
                            _ => None,
                        })
                        .collect()
                };
                names.extend(keys);
                names.extend(crate::builtins::instance_dunders(target));
            }
            other => names.extend(crate::builtins::instance_dunders(other)),
        }
        names
    }

    pub fn class_lookup(&self, class: &Rc<Class>, name: &str) -> Option<Value> {
        for item in self.mro_items(class).iter() {
            if let MroItem::Class(owner) = item {
                if let Some(v) = owner.attrs.borrow().get(name) {
                    return Some(v.clone());
                }
            }
        }
        None
    }

    /// The cached linearisation of `class` (built-in steps included). The
    /// returned `Rc` is shared, so a cache hit allocates nothing.
    pub fn mro_items(&self, class: &Rc<Class>) -> Rc<Vec<MroItem>> {
        if let Some(cached) = class.mro_cache.borrow().as_ref() {
            return Rc::clone(cached);
        }
        let mut cache = HashMap::new();
        let out = self.mro_c3_named(class, &mut cache);
        Rc::clone(class.mro_cache.borrow().as_ref().expect("mro cache filled"))
    }

    /// Whether `class` is a plain user class: no bases, slots, attribute
    /// hooks, descriptors or runtime-provided members. Attribute reads and
    /// writes on instances of a plain class take a short path that skips the
    /// general lookup machinery. The answer is cached on the class.
    pub fn is_plain_class(&self, class: &Rc<Class>) -> bool {
        match class.plain_cache.get() {
            1 => return true,
            2 => return false,
            _ => {}
        }
        let plain = self.compute_plain_class(class);
        class.plain_cache.set(if plain { 1 } else { 2 });
        plain
    }

    fn compute_plain_class(&self, class: &Rc<Class>) -> bool {
        if !class.bases.is_empty()
            || !class.slots.borrow().is_empty()
            || !*class.has_dict.borrow()
            || class.metaclass.borrow().is_some()
        {
            return false;
        }
        match class.name.as_str() {
            "object" | "StdStream" | "hash" | "hmac.HMAC" | "uuid.UUID" => return false,
            name if crate::value::BUILTIN_EXCEPTIONS.contains(&name) => return false,
            name if is_builtin_type_name(name) => return false,
            _ => {}
        }
        let attrs = class.attrs.borrow();
        for hook in [
            "__getattribute__",
            "__getattr__",
            "__setattr__",
            "__delattr__",
            "__slots__",
            "__nyx_builtin_iterator__",
            "__nyx_directive__",
            "__nyx_dataclass_frozen__",
        ] {
            if attrs.contains_key(hook) {
                return false;
            }
        }
        for v in attrs.values() {
            match v {
                // Descriptors need the general protocol; runtime-provided
                // builtins (directives, crypto, streams) are marked with a
                // dunder name.
                Value::Property(_) | Value::Instance(_) => return false,
                Value::Builtin(b) if b.name.starts_with("__") => return false,
                _ => {}
            }
        }
        true
    }

    /// The first built-in step in the linearisation, which is the built-in base
    /// a lookup reaches before any later Python class.
    pub fn first_builtin_before(
        &self,
        class: &Rc<Class>,
        name: &str,
    ) -> Option<(Value, Option<Rc<Class>>)> {
        let mut seen_python = None;
        for item in self.mro_named(class) {
            match item {
                MroItem::Class(c) => {
                    if c.attrs.borrow().contains_key(name) {
                        return None;
                    }
                    seen_python = Some(c);
                }
                MroItem::BuiltinType(_) => return Some((Value::None, seen_python)),
            }
        }
        None
    }

    /// Method resolution order by C3 linearisation: the class, then a merge of
    /// its bases' linearisations and the base list itself, always taking the
    /// head of the first sequence that appears in no other sequence's tail.
    ///
    /// A diamond needs this. With `D(B, C)` where both derive from `A`, a
    /// depth-first walk yields `D, B, A, C` and finds `A.who` before `C.who`,
    /// so `super()` inside `B.who` would skip `C` entirely. C3 gives
    /// `D, B, C, A`, which is what `super()` and `__mro__` both report.
    /// Whether instances of `class` carry a `__dict__`, following `__slots__`
    /// up the hierarchy: a class hides `__dict__` only when it declares slots
    /// and no base provides one.
    /// Split a class header's keyword arguments into the metaclass (if any)
    /// and the remaining `(name, value)` pairs handed to `__init_subclass__`.
    fn split_class_keywords(
        &mut self,
        kwargs: &[(String, Expr)],
        env: &Env,
    ) -> Result<(Option<Value>, Vec<(String, Value)>), NyxError> {
        let mut meta = None;
        let mut rest = Vec::new();
        for (k, e) in kwargs {
            let v = self.eval(e, env)?;
            if k == "metaclass" {
                meta = Some(v);
            } else {
                rest.push((k.clone(), v));
            }
        }
        Ok((meta, rest))
    }

    /// Finish creating a class that already exists as a shell: inherit a real
    /// metaclass from the bases, run the metaclass `__new__`/`__init__` when a
    /// custom one applies, then run the ordinary class-creation hooks.
    fn make_class_with(
        &mut self,
        shell: &Rc<Class>,
        bases: Vec<Value>,
        attrs: HashMap<String, Value>,
        qualname: Option<String>,
        meta: Option<Value>,
        keywords: Vec<(String, Value)>,
        order: Vec<String>,
    ) -> Result<Value, NyxError> {
        let _ = shell;
        // A class inherits its bases' metaclass when the header names none, the
        // way `class D(B)` keeps `type(B)`. Without this a subclass of an enum
        // falls back to `type` and loses the metaclass protocol.
        let meta = match meta {
            Some(m) => Some(m),
            None => bases.iter().find_map(|b| match b {
                Value::Class(c) => c.metaclass.borrow().clone(),
                _ => None,
            }),
        };
        // `type` as the metaclass is the default path, so it takes no part in
        // hook dispatch; anything else is a user metaclass.
        let custom_meta = match &meta {
            Some(Value::Builtin(b)) if b.name == "type" => None,
            Some(Value::Class(c)) if c.name == "type" => None,
            other => other.clone(),
        };
        if let Some(Value::Class(meta_class)) = &custom_meta {
            // The metaclass gets `(name, bases, namespace, **keywords)`.
            // The namespace a metaclass receives is ordered like the class
            // body, since `enum` and friends read the declaration order back
            // out of it.
            let mut ns = Dict::new();
            for k in order.iter() {
                if let Some(v) = attrs.get(k) {
                    ns.insert(Value::str(k), v.clone());
                }
            }
            for (k, v) in attrs.iter() {
                if !order.iter().any(|o| o == k) {
                    ns.insert(Value::str(k), v.clone());
                }
            }
            let mut args = vec![
                Value::str(&shell.name),
                Value::tuple(bases.clone()),
                Value::Dict(Rc::new(RefCell::new(ns))),
            ];
            for (k, v) in &keywords {
                args.push(Value::str(k));
                args.push(v.clone());
            }
            // A metaclass that delegates to `type.__new__` gets the built-in
            // creation path back, so the resulting class is a real class.
            self.meta_reentering += 1;
            if let Some(new) = self.class_lookup(meta_class, "__new__") {
                let callable =
                    self.bind_member(meta_class, &custom_meta.clone().unwrap(), new, "__new__")?;
                let made = self.call_value(&callable, args.clone(), Vec::new())?;
                self.meta_reentering -= 1;
                if let Some(init) = self.class_lookup(meta_class, "__init__") {
                    let init = self.bind_member(
                        meta_class,
                        &custom_meta.clone().unwrap(),
                        init,
                        "__init__",
                    )?;
                    self.call_value(&init, args, Vec::new())?;
                }
                Self::note_metaclass(&made, &custom_meta);
                return Ok(made);
            }
            self.meta_reentering -= 1;
        }
        let made = self.make_class_full(
            &shell.name,
            bases,
            attrs,
            qualname,
            keywords,
            shell.type_params.clone(),
            order,
        )?;
        // A metaclass with only `__call__` (or `__prepare__`) still has to be
        // recorded, or instantiation would bypass it.
        Self::note_metaclass(&made, &custom_meta);
        Ok(made)
    }

    /// Run `Meta.__prepare__(mcls, name, bases, **keywords)` and turn the
    /// returned mapping into the class body namespace. CPython calls this
    /// before the body executes, which is how `__prepare__` controls the
    /// namespace's ordering or contents.
    /// Record a class-body annotation on the innermost body, replacing an
    /// earlier annotation for the same name in place.
    fn note_class_annotation(&mut self, name: &str, value: Value) {
        if let Some(slot) = self.class_annotations.iter_mut().find(|(k, _)| k == name) {
            slot.1 = value;
        } else {
            self.class_annotations.push((name.to_string(), value));
        }
    }

    /// Record a module- or function-level annotation on that scope's
    /// `__annotations__`.
    fn note_module_annotation(&mut self, env: &Env, name: &str, value: Value) {
        let target = env.global_env();
        let existing = target.get("__annotations__");
        let dict = match existing {
            Some(Value::Dict(d)) => d,
            _ => {
                let d = Rc::new(RefCell::new(Dict::new()));
                target.define("__annotations__", Value::Dict(Rc::clone(&d)));
                d
            }
        };
        dict.borrow_mut().insert(Value::str(name), value);
    }

    fn call_prepare(
        &mut self,
        meta: &Option<Value>,
        name: &str,
        bases: &[Value],
        keywords: &[(String, Value)],
    ) -> Result<Option<Vec<(String, Value)>>, NyxError> {
        let Some(Value::Class(meta_class)) = meta else {
            return Ok(None);
        };
        let Some(prepare) = self.class_lookup(meta_class, "__prepare__") else {
            return Ok(None);
        };
        // `__prepare__` is normally a classmethod, so `mcls` binds through the
        // decorator and only the name and bases are passed here.
        let is_classmethod = matches!(prepare, Value::ClassMethod(_));
        let mut args = vec![Value::str(name), Value::tuple(bases.to_vec())];
        if !is_classmethod {
            args.insert(0, Value::Class(Rc::clone(meta_class)));
        }
        let callable = self.bind_member(
            meta_class,
            &Value::Class(Rc::clone(meta_class)),
            prepare,
            "__prepare__",
        )?;
        let ns = self.call_value(&callable, args, keywords.to_vec())?;
        // The namespace `__prepare__` returned becomes the body's mapping; only
        // its keys matter here because the body still assigns through `Env`.
        let seeded: Vec<(String, Value)> = match &ns {
            Value::Dict(d) => d
                .borrow()
                .entries
                .iter()
                .filter_map(|(k, v)| match k {
                    Value::Str(s) => Some((s.to_string(), v.clone())),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        Ok(Some(seeded))
    }

    /// Build a class from an explicit name, base list and body namespace.
    /// `class` statements and the three-argument `type(name, bases, ns)` both
    /// funnel through here so slots, `__set_name__` and `__init_subclass__`
    /// behave identically either way.
    /// The field descriptors a generated dataclass carries, in declaration
    /// order. `None` for a class that is not a dataclass.
    pub fn dataclass_fields_of(&self, value: &Value) -> Option<Vec<crate::value::DcField>> {
        let class = match value {
            Value::Class(c) => Rc::clone(c),
            Value::Instance(i) => Rc::clone(&i.borrow().class),
            _ => return None,
        };
        value_dataclass_fields(&class)
    }

    /// Run a built-in by name with the given arguments, which is how a
    /// generated method body reaches the runtime helpers.
    pub fn call_builtin_named(
        &mut self,
        name: &str,
        args: Vec<Value>,
        kw: Vec<(String, Value)>,
    ) -> Result<Value, NyxError> {
        builtins::call_builtin(name, args, kw, self)
    }

    pub fn make_class(
        &mut self,
        name: &str,
        bases: Vec<Value>,
        attrs: HashMap<String, Value>,
        qualname: Option<String>,
    ) -> Result<Value, NyxError> {
        self.make_class_kw(name, bases, attrs, qualname, Vec::new())
    }

    /// `make_class` with the class-header keyword arguments that
    /// `__init_subclass__` receives.
    pub fn make_class_kw(
        &mut self,
        name: &str,
        bases: Vec<Value>,
        attrs: HashMap<String, Value>,
        qualname: Option<String>,
        keywords: Vec<(String, Value)>,
    ) -> Result<Value, NyxError> {
        self.make_class_full(
            name,
            bases,
            attrs,
            qualname,
            keywords,
            Vec::new(),
            Vec::new(),
        )
    }

    /// The full builder, including the PEP 695 parameters a `class C[T]`
    /// header declared.
    pub fn make_class_full(
        &mut self,
        name: &str,
        bases: Vec<Value>,
        attrs: HashMap<String, Value>,
        qualname: Option<String>,
        keywords: Vec<(String, Value)>,
        type_params: Vec<Value>,
        order: Vec<String>,
    ) -> Result<Value, NyxError> {
        self.make_class_meta(
            name,
            bases,
            attrs,
            qualname,
            keywords,
            type_params,
            order,
            None,
        )
    }

    /// `make_class_full` with the metaclass recorded, which is the path
    /// `type.__new__(mcls, ...)` takes when a metaclass builds a class itself.
    #[allow(clippy::too_many_arguments)]
    pub fn make_class_meta(
        &mut self,
        name: &str,
        bases: Vec<Value>,
        attrs: HashMap<String, Value>,
        qualname: Option<String>,
        keywords: Vec<(String, Value)>,
        type_params: Vec<Value>,
        order: Vec<String>,
        metaclass: Option<Value>,
    ) -> Result<Value, NyxError> {
        let qualname = qualname.unwrap_or_else(|| self.qualified_name(name));
        // CPython rejects a hierarchy whose C3 merge has no valid order at class
        // creation, rather than producing a class whose lookup silently skips a
        // base. `class X(A, B)` where `B` derives from `A` is the simple case:
        // `A` must come before `B` from one base and after it from the other.
        {
            let probe = Rc::new(Class {
                name: name.to_string(),
                qualname: qualname.clone(),
                module: RefCell::new(self.current_module(&self.globals)),
                type_params: type_params.clone(),
                bases: bases.clone(),
                attrs: RefCell::new(StrMap::default()),
                attr_order: RefCell::new(Vec::new()),
                slots: RefCell::new(Vec::new()),
                has_dict: RefCell::new(true),
                metaclass: RefCell::new(None),
                mro_cache: RefCell::new(None),
                plain_cache: Cell::new(0),
            });
            if !self.mro_is_consistent(&probe) {
                let names: Vec<String> = bases
                    .iter()
                    .map(|b| match b {
                        Value::Class(c) => c.name.clone(),
                        Value::Builtin(b) => b.name.to_string(),
                        other => other.type_name().to_string(),
                    })
                    .collect();
                return Err(NyxError::type_error(format!(
                    "Cannot create a consistent method resolution order (MRO) for bases {}",
                    names.join(", ")
                )));
            }
        }
        let class = Rc::new(Class {
            name: name.to_string(),
            qualname,
            module: RefCell::new(self.current_module(&self.globals)),
            type_params,
            bases,
            attrs: RefCell::new(attrs.into_iter().collect()),
            attr_order: RefCell::new(order),
            slots: RefCell::new(Vec::new()),
            has_dict: RefCell::new(true),
            metaclass: RefCell::new(metaclass.filter(|m| match m {
                // `type` as the metaclass is the default, so recording it would
                // only make `class_attr` searches find it.
                Value::Builtin(b) => b.name != "type",
                Value::Class(c) => c.name != "type",
                _ => true,
            })),
            mro_cache: RefCell::new(None),
            plain_cache: Cell::new(0),
        });
        // `__slots__` may be a string or any sequence of strings. The names are
        // flattened here so lookup does not re-walk them.
        let declared = class.attrs.borrow().get("__slots__").cloned();
        if let Some(declared) = declared {
            let mut slots = Vec::new();
            let items = match &declared {
                Value::Str(s) => vec![Value::str(s)],
                other => self.iter_values(other).unwrap_or_default(),
            };
            for item in items {
                match &item {
                    Value::Str(slot) => {
                        // A slot sharing a name with anything else in the
                        // class namespace is a conflict CPython rejects.
                        if class.attrs.borrow().contains_key(&**slot) {
                            return Err(NyxError::value_error(format!(
                                "'{}' in __slots__ conflicts with class variable",
                                slot
                            )));
                        }
                        slots.push(slot.to_string())
                    }
                    _ => return Err(NyxError::type_error("__slots__ items must be strings")),
                }
            }
            // A base that already provides a `__dict__` keeps providing it;
            // slots on a subclass only add fixed offsets.
            let base_has_dict = class.bases.iter().any(|b| match b {
                Value::Class(b) => self.class_has_dict(b),
                _ => true,
            });
            // `__slots__` stays in the class namespace: CPython keeps it there,
            // so `S.__slots__` and `S.__dict__["__slots__"]` answer it, and
            // `copy`/`pickle` read the declared names back off the class.
            *class.slots.borrow_mut() = slots;
            *class.has_dict.borrow_mut() = base_has_dict;
        }
        self.call_set_name(&class)?;
        let value = Value::Class(class);
        self.call_init_subclass_with(&value, keywords)?;
        Ok(value)
    }

    /// Whether the C3 merge over `class`'s bases yields a complete order.
    ///
    /// `mro_c3_named` gives up when no sequence head is free, which is exactly
    /// the inconsistent case, so a result that is missing a reachable type means
    /// the hierarchy has no valid linearisation.
    ///
    /// Identity, not name, decides membership: a class may legitimately share a
    /// name with one of its own ancestors, as `class Flag(enum.IntFlag)` does,
    /// since `IntFlag` inherits from a different class also called `Flag`.
    fn mro_is_consistent(&self, class: &Rc<Class>) -> bool {
        let order = self.mro_named(class);
        // A step emitted twice means the merge stalled or looped.
        for i in 0..order.len() {
            for j in (i + 1)..order.len() {
                if order[i].same(&order[j]) {
                    return false;
                }
            }
        }
        let mut required: Vec<Rc<Class>> = Vec::new();
        let mut required_builtins: Vec<String> = vec!["object".to_string()];
        fn collect(class: &Rc<Class>, out: &mut Vec<Rc<Class>>, builtins: &mut Vec<String>) {
            for base in class.bases.iter() {
                match base {
                    Value::Class(c) => {
                        if !out.iter().any(|seen| Rc::ptr_eq(seen, c)) {
                            out.push(Rc::clone(c));
                        }
                        collect(c, out, builtins);
                    }
                    Value::Builtin(b) => {
                        let name = b.name.to_string();
                        if !builtins.contains(&name) {
                            builtins.push(name);
                        }
                    }
                    _ => {}
                }
            }
        }
        collect(class, &mut required, &mut required_builtins);
        for want in &required {
            let found = order.iter().any(|item| match item {
                MroItem::Class(c) => Rc::ptr_eq(c, want),
                _ => false,
            });
            if !found {
                return false;
            }
        }
        for want in &required_builtins {
            let found = order.iter().any(|item| match item {
                MroItem::BuiltinType(Value::BuiltinType(t)) => &**t == want.as_str(),
                _ => false,
            });
            if !found {
                return false;
            }
        }
        true
    }

    /// Record the metaclass a finished class object was made with, so
    /// `type(C)` can report it.
    fn note_metaclass(value: &Value, meta: &Option<Value>) {
        if let (Value::Class(class), Some(meta)) = (value, meta) {
            if let Value::Class(meta_class) = meta {
                if meta_class.name != "type" {
                    *class.metaclass.borrow_mut() = Some(meta.clone());
                }
            }
        }
    }

    /// `object.__new__(cls)`: an instance with no attributes beyond the ones
    /// its class may fill in afterwards.
    pub fn object_new(&mut self, target: &Value) -> Result<Value, NyxError> {
        match target {
            Value::Class(class) => {
                let inst = Instance::new(Rc::clone(class));
                Ok(Value::Instance(Rc::new(RefCell::new(inst))))
            }
            _ => Err(NyxError::type_error(
                "object.__new__() argument must be a class",
            )),
        }
    }

    pub fn class_has_dict(&self, class: &Rc<Class>) -> bool {
        for owner in self.mro(class) {
            if *owner.has_dict.borrow() {
                return true;
            }
            if !owner.slots.borrow().is_empty() {
                continue;
            }
        }
        *class.has_dict.borrow()
    }

    /// Every slot name visible to `class`, inherited slots included.
    pub fn class_slots(&self, class: &Rc<Class>) -> Vec<String> {
        let mut out = Vec::new();
        for owner in self.mro(class) {
            for slot in owner.slots.borrow().iter() {
                if !out.contains(slot) {
                    out.push(slot.clone());
                }
            }
        }
        out
    }

    /// Call `__init_subclass__` on each base of `value`, which a class that
    /// defines the hook uses to react to being subclassed.
    /// `__init_subclass__` receives the class-header keywords, so
    /// `class Sub(Base, tag="t")` calls `Base.__init_subclass__(tag="t")`.
    fn call_init_subclass_with(
        &mut self,
        value: &Value,
        keywords: Vec<(String, Value)>,
    ) -> Result<(), NyxError> {
        let Value::Class(class) = value else {
            return Ok(());
        };
        let bases: Vec<Value> = class.bases.clone();
        // CPython always calls `__init_subclass__` on the immediate bases, and
        // `object`'s rejects any keyword. A class with no bases gets the
        // `object` behaviour directly.
        if bases.is_empty() {
            if !keywords.is_empty() {
                return Err(NyxError::type_error(format!(
                    "{}.__init_subclass__() takes no keyword arguments",
                    class.name
                )));
            }
            return Ok(());
        }
        for base in bases {
            let Value::Class(base_class) = &base else {
                continue;
            };
            // The hook belongs to the base, but its receiver is the new
            // subclass, which is what `cls` means inside it.
            let mut called = false;
            for owner in self.mro(base_class) {
                if owner.attrs.borrow().contains_key("__init_subclass__") {
                    let bound = Value::BoundMethod(
                        Box::new(value.clone()),
                        "__init_subclass__".to_string(),
                    );
                    self.call_value(&bound, Vec::new(), keywords.clone())?;
                    called = true;
                    break;
                }
            }
            if !called && !keywords.is_empty() {
                return Err(NyxError::type_error(format!(
                    "{}.__init_subclass__() takes no keyword arguments",
                    class.name
                )));
            }
        }
        Ok(())
    }

    /// Call `__set_name__` on each class-body value that defines it, which is
    /// how a descriptor learns the attribute name it was assigned to.
    fn call_set_name(&mut self, class: &Rc<Class>) -> Result<(), NyxError> {
        let entries: Vec<(String, Value)> = {
            let attrs = class.attrs.borrow();
            let order = class.attr_order.borrow();
            let mut ordered: Vec<(String, Value)> = Vec::new();
            for name in order.iter() {
                if let Some(v) = attrs.get(name) {
                    ordered.push((name.clone(), v.clone()));
                }
            }
            // Anything added after the body (a metaclass hook, say) still gets
            // a `__set_name__` call, in `HashMap` order.
            for (k, v) in attrs.iter() {
                if !order.iter().any(|n| n == k) {
                    ordered.push((k.clone(), v.clone()));
                }
            }
            ordered
        };
        for (name, attr) in entries {
            let hook = match self.attr_of_class_value(&attr, "__set_name__") {
                Some(hook) => hook,
                None => continue,
            };
            let args = vec![Value::Class(Rc::clone(class)), Value::str(&name)];
            self.call_value(&hook, args, Vec::new())?;
        }
        Ok(())
    }

    /// Bind a `__set_name__`-style hook found on a class-body value, whether it
    /// is a user instance or a built-in type with methods.
    fn attr_of_class_value(&mut self, value: &Value, name: &str) -> Option<Value> {
        match value {
            Value::Instance(inst) => {
                let class = Rc::clone(&inst.borrow().class);
                let hook = self.class_lookup(&class, name)?;
                self.bind_member(&class, value, hook, name).ok()
            }
            Value::Builtin(_) => self.get_attr(value, name).ok(),
            _ => None,
        }
    }

    pub fn mro(&self, class: &Rc<Class>) -> Vec<Rc<Class>> {
        self.mro_named(class)
            .into_iter()
            .filter_map(|item| match item {
                MroItem::Class(c) => Some(c),
                MroItem::BuiltinType(_) => None,
            })
            .collect()
    }

    /// The linearisation including built-in bases, which `mro()` drops because
    /// most callers walk `Rc<Class>` attribute tables.
    ///
    /// A built-in base is a real step in the order, not decoration. In
    /// `class C(list, A)`, CPython finds `list.append` before `A.append` and a
    /// lookup that skipped straight to `A` would be wrong, so this sequence is
    /// what attribute resolution walks. It ends with `object`.
    pub fn mro_named(&self, class: &Rc<Class>) -> Vec<MroItem> {
        if let Some(cached) = class.mro_cache.borrow().as_ref() {
            return (**cached).clone();
        }
        let mut cache = HashMap::new();
        self.mro_c3_named(class, &mut cache)
    }

    fn mro_c3_named(
        &self,
        class: &Rc<Class>,
        cache: &mut HashMap<usize, Vec<MroItem>>,
    ) -> Vec<MroItem> {
        if let Some(cached) = class.mro_cache.borrow().as_ref() {
            return (**cached).clone();
        }
        let key = Rc::as_ptr(class) as usize;
        if let Some(done) = cache.get(&key) {
            return done.clone();
        }
        // Each base contributes its own linearisation, and the base list is one
        // more sequence that has to be merged in order. A built-in base has no
        // `Class` to recurse into, so its linearisation is the fixed chain its
        // type reports, `list, object` for `list`.
        let mut sequences: Vec<Vec<MroItem>> = Vec::new();
        let mut base_list: Vec<MroItem> = Vec::new();
        for base in class.bases.iter() {
            match base {
                Value::Class(b) => {
                    let item = MroItem::Class(Rc::clone(b));
                    sequences.push(self.mro_c3_named(b, cache));
                    base_list.push(item);
                }
                Value::Builtin(b) => {
                    // The direct base is the built-in type itself; its own
                    // linearisation, `list, object` for `list`, is a separate
                    // sequence. Putting the whole chain in `base_list` would
                    // claim `object` came before every later base.
                    let mut seq: Vec<MroItem> = Vec::new();
                    for entry in crate::value::builtin_type_mro(&b.name) {
                        if let Value::BuiltinType(_) = entry {
                            seq.push(MroItem::BuiltinType(entry));
                        }
                    }
                    // A built-in type without a recorded chain reports only
                    // `object`, so its own name has to be put in front; a base
                    // must always precede what it inherits from.
                    let own = MroItem::BuiltinType(Value::BuiltinType(Rc::from(&*b.name)));
                    if !seq.first().is_some_and(|item| item.same(&own)) {
                        seq.insert(0, own.clone());
                    }
                    sequences.push(seq);
                    base_list.push(own);
                }
                _ => {}
            }
        }
        if base_list.is_empty() {
            base_list.push(MroItem::BuiltinType(Value::BuiltinType(Rc::from("object"))));
        }
        sequences.push(base_list);

        let mut out = vec![MroItem::Class(Rc::clone(class))];
        loop {
            sequences.retain(|seq| !seq.is_empty());
            if sequences.is_empty() {
                break;
            }
            let mut picked: Option<MroItem> = None;
            for seq in sequences.iter() {
                let head = &seq[0];
                let in_tail = sequences
                    .iter()
                    .any(|other| other.iter().skip(1).any(|c| c.same(head)));
                if !in_tail {
                    picked = Some(head.clone());
                    break;
                }
            }
            match picked {
                Some(head) => {
                    for seq in sequences.iter_mut() {
                        if seq.first().is_some_and(|c| c.same(&head)) {
                            seq.remove(0);
                        }
                    }
                    out.push(head);
                }
                // An inconsistent hierarchy, which CPython rejects at class
                // creation. Rendering is best effort here rather than looping.
                None => break,
            }
        }
        cache.insert(key, out.clone());
        *class.mro_cache.borrow_mut() = Some(Rc::new(out.clone()));
        out
    }

    fn mro_c3(
        &self,
        class: &Rc<Class>,
        cache: &mut HashMap<usize, Vec<Rc<Class>>>,
    ) -> Vec<Rc<Class>> {
        let key = Rc::as_ptr(class) as usize;
        if let Some(done) = cache.get(&key) {
            return done.clone();
        }
        let bases: Vec<Rc<Class>> = class
            .bases
            .iter()
            .filter_map(|b| match b {
                Value::Class(b) => Some(Rc::clone(b)),
                _ => None,
            })
            .collect();
        // Each base contributes its own linearisation, and the base list is
        // one more sequence that has to be merged in order.
        let mut sequences: Vec<Vec<Rc<Class>>> = Vec::new();
        for base in bases.iter() {
            sequences.push(self.mro_c3(base, cache));
        }
        sequences.push(bases.clone());

        let mut out = vec![Rc::clone(class)];
        loop {
            sequences.retain(|seq| !seq.is_empty());
            if sequences.is_empty() {
                break;
            }
            let mut picked: Option<Rc<Class>> = None;
            for seq in sequences.iter() {
                let head = &seq[0];
                let in_tail = sequences
                    .iter()
                    .any(|other| other.iter().skip(1).any(|c| Rc::ptr_eq(c, head)));
                if !in_tail {
                    picked = Some(Rc::clone(head));
                    break;
                }
            }
            match picked {
                Some(head) => {
                    for seq in sequences.iter_mut() {
                        if seq.first().is_some_and(|c| Rc::ptr_eq(c, &head)) {
                            seq.remove(0);
                        }
                    }
                    out.push(head);
                }
                // An inconsistent hierarchy, which CPython rejects at class
                // creation. Rendering is best effort here rather than looping.
                None => break,
            }
        }
        cache.insert(key, out.clone());
        out
    }

    /// Turn a class attribute into the value an instance sees: functions bind
    /// to the instance, `staticmethod` stays plain, `classmethod` binds to the
    /// class, and `property` runs its getter.
    pub fn bind_member(
        &mut self,
        owner: &Rc<Class>,
        receiver: &Value,
        attr: Value,
        name: &str,
    ) -> Result<Value, NyxError> {
        let _ = owner;
        match attr {
            Value::Function(_) => Ok(Value::BoundMethod(
                Box::new(receiver.clone()),
                name.to_string(),
            )),
            Value::StaticMethod(f) => Ok(Value::Function(f)),
            Value::ClassMethod(f) => {
                let _ = f;
                let bound = match receiver {
                    Value::Instance(inst) => Value::Class(Rc::clone(&inst.borrow().class)),
                    other => other.clone(),
                };
                Ok(Value::BoundMethod(Box::new(bound), name.to_string()))
            }
            Value::Property(p) => match &p.fget {
                Some(getter) => {
                    // A property getter is a method body, so a zero-argument
                    // `super()` in it binds to the class that defines the
                    // property.
                    let defining = match receiver {
                        Value::Instance(inst) => self
                            .mro(&inst.borrow().class)
                            .into_iter()
                            .find(|c| c.attrs.borrow().contains_key(name)),
                        _ => None,
                    };
                    match defining {
                        Some(owner) => {
                            self.active_method.push((owner, receiver.clone()));
                            let out = self.call_value(getter, vec![receiver.clone()], Vec::new());
                            self.active_method.pop();
                            out
                        }
                        None => self.call_value(getter, vec![receiver.clone()], Vec::new()),
                    }
                }
                None => Err(NyxError::attribute_error(format!(
                    "unreadable attribute '{}'",
                    name
                ))),
            },
            other => Ok(other),
        }
    }

    /// Calls `recv.name(args, kw)` without materialising a bound-method
    /// `Value` when the receiver is a plain user instance and the attribute is
    /// a Python function on its class. Every other shape (properties,
    /// descriptors, built-in bases, hooks, exceptions, directives, crypto
    /// objects) falls back to `get_attr` + `call_value`, so the semantics are
    /// exactly those of `(recv.name)(args, kw)`.
    pub fn call_method_value(
        &mut self,
        recv: &Value,
        name: &str,
        args: Vec<Value>,
        kw: Vec<(String, Value)>,
    ) -> Result<Value, NyxError> {
        if let Value::Instance(inst) = recv {
            let (class, plain) = {
                let b = inst.borrow();
                (
                    Rc::clone(&b.class),
                    b.builtin.is_none()
                        && b.native.is_none()
                        && !b.inherits_exception()
                        && !b.is_exception_group()
                        && b.class.name != "StdStream",
                )
            };
            // Plain classes have no hooks, descriptors, slots or runtime
            // members, so a method call resolves in the instance dict or the
            // class table alone; no linearisation walk is needed.
            if plain && !self.in_getattribute && self.is_plain_class(&class) {
                let inst_attr = inst.borrow().attrs.borrow().get_name(name);
                if let Some(v) = inst_attr {
                    return self.call_value(&v, args, kw);
                }
                let attr = class.attrs.borrow().get(name).cloned();
                match attr {
                    Some(Value::Function(func)) => {
                        let mut bound = Vec::with_capacity(args.len() + 1);
                        bound.push(recv.clone());
                        bound.extend(args);
                        self.active_method
                            .push((Rc::clone(&class), recv.clone()));
                        let result = self.call_function(&func, bound, kw);
                        self.active_method.pop();
                        return result;
                    }
                    Some(Value::ClassMethod(f)) => {
                        let cls = Value::Class(Rc::clone(&class));
                        let mut bound = Vec::with_capacity(args.len() + 1);
                        bound.push(cls.clone());
                        bound.extend(args);
                        self.active_method.push((Rc::clone(&class), cls));
                        let result = self.call_function(&f, bound, kw);
                        self.active_method.pop();
                        return result;
                    }
                    Some(Value::StaticMethod(f)) => {
                        return self.call_function(&f, args, kw);
                    }
                    _ => {}
                }
            }
            if plain
                && !self.in_getattribute
                && self.class_lookup(&class, "__getattribute__").is_none()
                && crate::directives::directive_name(recv).is_none()
                && crate::crypto::attr_or_error(recv, name).is_none()
                && !class.attrs.borrow().contains_key("__nyx_builtin_iterator__")
            {
                // An instance attribute shadows any class method, and calling
                // it is just a call of that value.
                let attr = inst.borrow().attrs.borrow().get_name(name);
                if let Some(v) = attr {
                    return self.call_value(&v, args, kw);
                }
                for candidate in self.mro(&class) {
                    let found = candidate.attrs.borrow().get(name).cloned();
                    match found {
                        Some(Value::Function(func)) => {
                            let mut bound = Vec::with_capacity(args.len() + 1);
                            bound.push(recv.clone());
                            bound.extend(args);
                            self.active_method
                                .push((Rc::clone(&candidate), recv.clone()));
                            let result = self.call_function(&func, bound, kw);
                            self.active_method.pop();
                            return result;
                        }
                        Some(Value::ClassMethod(f)) => {
                            let cls = Value::Class(Rc::clone(&class));
                            let mut bound = Vec::with_capacity(args.len() + 1);
                            bound.push(cls.clone());
                            bound.extend(args);
                            self.active_method.push((Rc::clone(&candidate), cls));
                            let result = self.call_function(&f, bound, kw);
                            self.active_method.pop();
                            return result;
                        }
                        Some(Value::StaticMethod(f)) => {
                            return self.call_function(&f, args, kw);
                        }
                        // Properties, descriptors and built-in values need
                        // the full binding protocol.
                        Some(_) => break,
                        None => {}
                    }
                }
            }
        }
        let method = self.get_attr(recv, name)?;
        self.call_value(&method, args, kw)
    }

    fn call_function(
        &mut self,
        func: &Rc<Function>,
        args: Vec<Value>,
        kw: Vec<(String, Value)>,
    ) -> Result<Value, NyxError> {
        if self.call_depth >= self.max_depth {
            return Err(NyxError::new(
                "RecursionError",
                "maximum recursion depth exceeded",
            ));
        }
        // A function whose body contains `yield` is a generator function:
        // calling it binds the arguments and returns the generator without
        // running the body.
        if func.has_yield() {
            return self.make_generator(func, args, kw);
        }
        // Tier 3: once a function is hot, try its native code first.
        let calls = func.call_count.get().wrapping_add(1);
        func.call_count.set(calls);
        if calls >= crate::jit::JIT_THRESHOLD {
            if let Some(result) = self.try_jit_call(func, &args, &kw) {
                return result;
            }
        }
        // Tier 1: run the verified bytecode chunk when one is available.
        if let Some(chunk) = self.function_chunk(func) {
            if chunk.slot_mode {
                return self.call_vm_slots(func, &chunk, args, kw);
            }
            self.call_depth += 1;
            let env = Env::child(&func.closure);
            self.qual_stack.push(QualFrame::Function(Rc::clone(func)));
            self.call_stack.push(Rc::clone(func));
            let saved_gen_run = self.gen_run.take();
            let result = (|| -> Result<Value, NyxError> {
                self.bind_params(func, args, kw, &env)?;
                self.run_chunk_env(&chunk, Some(&env), None)
            })();
            self.gen_run = saved_gen_run;
            self.call_stack.pop();
            self.qual_stack.pop();
            self.call_depth -= 1;
            return result;
        }
        // Tier 0: tree-walking fallback.
        self.call_depth += 1;
        let env = Env::child(&func.closure);
        self.qual_stack.push(QualFrame::Function(Rc::clone(func)));
        self.call_stack.push(Rc::clone(func));
        // An ordinary function runs to completion, so its loops and blocks must
        // not be recorded in the enclosing generator's run state. Otherwise a
        // `return` from inside a `for` leaves a stale loop position behind, and
        // the next call to that function resumes at the old index instead of
        // starting over.
        let saved_gen_run = self.gen_run.take();
        let result = (|| -> Result<Value, NyxError> {
            self.bind_params(func, args, kw, &env)?;
            match self.exec_block(&func.body, &env)? {
                Control::Return(v) => Ok(v),
                _ => Ok(Value::None),
            }
        })();
        self.gen_run = saved_gen_run;
        self.call_stack.pop();
        self.qual_stack.pop();
        self.call_depth -= 1;
        result
    }

    fn bind_params(
        &mut self,
        func: &Rc<Function>,
        args: Vec<Value>,
        kw: Vec<(String, Value)>,
        env: &Env,
    ) -> Result<(), NyxError> {
        let mut pos_index = 0usize;
        let mut kw = kw;
        let mut varargs: Option<Vec<Value>> = None;
        let mut kwargs: Option<Vec<(String, Value)>> = None;
        let mut missing: Vec<String> = Vec::new();
        for (i, p) in func.params.iter().enumerate() {
            match p.kind {
                ParamKind::VarArgs => {
                    varargs = Some(args[pos_index..].to_vec());
                    pos_index = args.len();
                }
                ParamKind::KwArgs => {
                    kwargs = Some(kw.clone());
                    kw.clear();
                }
                ParamKind::KeywordOnly => {
                    if let Some(pos) = kw.iter().position(|(n, _)| n == &p.name) {
                        let (_, v) = kw.remove(pos);
                        env.set_local(&p.name, v);
                    } else if let Some(default) = &func.defaults[i] {
                        env.set_local(&p.name, default.clone());
                    } else {
                        return Err(NyxError::type_error(format!(
                            "{}() missing required keyword-only argument: '{}'",
                            func.qualname, p.name
                        )));
                    }
                }
                ParamKind::Normal | ParamKind::PositionalOnly => {
                    if pos_index < args.len() {
                        // A keyword for a parameter the positional arguments
                        // already filled is CPython's "multiple values" error.
                        if kw.iter().any(|(n, _)| n == &p.name) {
                            return Err(NyxError::type_error(format!(
                                "{}() got multiple values for argument '{}'",
                                func.qualname, p.name
                            )));
                        }
                        env.set_local(&p.name, args[pos_index].clone());
                        pos_index += 1;
                    } else if let Some(pos) = kw.iter().position(|(n, _)| n == &p.name) {
                        if p.kind == ParamKind::PositionalOnly {
                            return Err(NyxError::type_error(format!(
                                "{}() got some positional-only arguments passed as keyword arguments: '{}'",
                                func.qualname, p.name
                            )));
                        }
                        let (_, v) = kw.remove(pos);
                        env.set_local(&p.name, v);
                    } else if let Some(default) = &func.defaults[i] {
                        env.set_local(&p.name, default.clone());
                    } else {
                        // CPython reports every unfilled positional parameter in
                        // one message, pluralised, so collect and report at the
                        // end of parameter binding.
                        missing.push(p.name.clone());
                    }
                }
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
        if pos_index < args.len() && varargs.is_none() {
            return Err(NyxError::type_error(format!(
                "{}() takes {} positional arguments but {} were given",
                func.qualname,
                pos_index,
                args.len()
            )));
        }
        if !kw.is_empty() && kwargs.is_none() {
            let names: Vec<String> = kw.iter().map(|(n, _)| n.clone()).collect();
            return Err(NyxError::type_error(format!(
                "{}() got an unexpected keyword argument '{}'",
                func.qualname,
                names.join("', '")
            )));
        }
        if let Some(rest) = varargs {
            if let Some(p) = func.params.iter().find(|p| p.kind == ParamKind::VarArgs) {
                env.set_local(&p.name, Value::tuple(rest));
            }
        }
        if let Some(rest) = kwargs {
            if let Some(p) = func.params.iter().find(|p| p.kind == ParamKind::KwArgs) {
                let mut d = Dict::new();
                for (k, v) in rest {
                    d.insert(Value::str(&k), v);
                }
                env.set_local(&p.name, Value::Dict(Rc::new(RefCell::new(d))));
            }
        }
        Ok(())
    }

    /// The ordinary instantiation path: allocate, then run `__init__`.
    /// `super().__call__` in a metaclass lands here through `__type_call__`.
    pub fn instantiate_class(
        &mut self,
        class: &Rc<Class>,
        args: Vec<Value>,
        kw: Vec<(String, Value)>,
    ) -> Result<Value, NyxError> {
        // Plain user classes have no bases, `__new__` or built-in storage, so
        // construction is an allocation plus a direct call of `__init__`.
        if self.is_plain_class(class) {
            let (has_new, init) = {
                let attrs = class.attrs.borrow();
                (
                    attrs.contains_key("__new__"),
                    attrs.get("__init__").cloned(),
                )
            };
            if !has_new {
                match init {
                    Some(Value::Function(func)) => {
                        let inst = Rc::new(RefCell::new(Instance::new(Rc::clone(class))));
                        let value = Value::Instance(Rc::clone(&inst));
                        let mut bound = Vec::with_capacity(args.len() + 1);
                        bound.push(value.clone());
                        bound.extend(args);
                        self.active_method.push((Rc::clone(class), value));
                        let result = self.call_function(&func, bound, kw);
                        self.active_method.pop();
                        result?;
                        return Ok(Value::Instance(inst));
                    }
                    None => {
                        if args.is_empty() {
                            return Ok(Value::Instance(Rc::new(RefCell::new(Instance::new(
                                Rc::clone(class),
                            )))));
                        }
                        return Err(NyxError::type_error(format!(
                            "{}() takes no arguments",
                            class.name
                        )));
                    }
                    Some(_) => {}
                }
            }
        }
        // A class that defines `__new__` decides for itself what the instance
        // is; `object.__new__` and a built-in base's `__new__` both end up in
        // the ordinary allocation path below, and the result is returned
        // without running `__init__` when it is not an instance of the class.
        let new_owner = self
            .mro(class)
            .into_iter()
            .find(|c| c.attrs.borrow().contains_key("__new__"));
        if let (Some(new), Some(new_owner)) = (self.class_lookup(class, "__new__"), new_owner) {
            // `__new__` is implicitly a static method: it receives the class
            // rather than a bound instance.
            let callable = match new {
                Value::Function(_) | Value::Builtin(_) => new,
                other => other,
            };
            let mut new_args = vec![Value::Class(Rc::clone(class))];
            new_args.extend(args.iter().cloned());
            // A zero-argument `super()` inside `__new__` binds to the class
            // that defines it, not the one being built, exactly as CPython's
            // implicit `__class__` cell does for an inherited `__new__`.
            self.active_method
                .push((Rc::clone(&new_owner), Value::Class(Rc::clone(class))));
            let made = self.call_value(&callable, new_args, kw.clone());
            self.active_method.pop();
            let made = made?;
            let is_this_class = match &made {
                Value::Instance(inst) => {
                    Rc::ptr_eq(&inst.borrow().class, class)
                        || class_is_subclass(&inst.borrow().class, class)
                }
                _ => false,
            };
            if !is_this_class {
                return Ok(made);
            }
            if self.class_lookup(class, "__init__").is_some() {
                let bound = Value::BoundMethod(Box::new(made.clone()), "__init__".to_string());
                self.call_value(&bound, args, kw)?;
            } else if let (Value::Instance(inst), Some(base)) =
                (&made, builtin_base_of(class))
            {
                // `type.__call__` still runs the base's initializer after a
                // class-defined `__new__`. For the mutable containers that is
                // where the argument lands: `list.__new__` only allocates, so
                // `list.__init__` is what makes `L2([1, 2])` two items long
                // even though `list.__new__(L2, [1, 2])` alone is empty. An
                // immutable base already seeded itself in `__new__`.
                if matches!(base, Value::List(_) | Value::Dict(_) | Value::Set(_)) {
                    let current = inst.borrow().builtin.clone().unwrap_or(base);
                    let seeded = match args.first() {
                        Some(arg0) => {
                            self.construct_builtin_base(&current, arg0, args.len())?
                        }
                        None => crate::interp::seed_empty(&current),
                    };
                    inst.borrow_mut().builtin = Some(seeded);
                }
            }
            return Ok(made);
        }
        let inst = Rc::new(RefCell::new(Instance::new(Rc::clone(class))));
        // A subclass of a built-in carries that built-in's storage. The base
        // value is only seeded when the class does not define `__new__`, since
        // a `__new__` of its own decides what the instance holds.
        if let Some(base) = builtin_base_of(class) {
            // A constructor argument seeds the base value the way the base's own
            // constructor would: `L([1, 2])` is a two-item list, `S("ab")` is
            // that text, and `D({"k": 1})` is that mapping. A `__new__` of the
            // class's own decides for itself, so it suppresses this.
            let has_own_new = self.class_lookup(class, "__new__").is_none();
            let base = if args.len() == 1 && has_own_new {
                self.seed_builtin_base(&base, &args[0], 1)?
            } else {
                base
            };
            // `dict` accepts a positional mapping *and* keywords, and a
            // subclass inherits that: `D(a=1)` is `{'a': 1}`. The generic seed
            // above only sees one positional, so the keywords are merged into
            // the mapping here rather than dropped.
            let base = if let Value::Dict(_) = &base {
                if has_own_new && (!kw.is_empty() || args.len() > 1) {
                    let mut d = Dict::new();
                    for source in args.iter() {
                        match source {
                            Value::Dict(m) => {
                                let pairs = m.borrow().entries.clone();
                                for (k, v) in pairs {
                                    self.dict_insert_keyed(&mut d, k, v)?;
                                }
                            }
                            // A mapping is read through its own `keys`, which is
                            // how a class implementing only the protocol works.
                            other if self.get_attr(other, "keys").is_ok() => {
                                let keys = self.call_method(other, "keys", Vec::new())?;
                                for k in self.iter_values(&keys)? {
                                    let v =
                                        self.call_method(other, "__getitem__", vec![k.clone()])?;
                                    self.dict_insert_keyed(&mut d, k, v)?;
                                }
                            }
                            other => {
                                for item in self.iter_values(other)? {
                                    let pair = self.iter_values(&item)?;
                                    if pair.len() != 2 {
                                        return Err(NyxError::value_error(
                                            "dictionary update sequence element has length != 2",
                                        ));
                                    }
                                    self.dict_insert_keyed(
                                        &mut d,
                                        pair[0].clone(),
                                        pair[1].clone(),
                                    )?;
                                }
                            }
                        }
                    }
                    for (k, v) in kw.iter() {
                        self.dict_insert_keyed(&mut d, Value::str(k), v.clone())?;
                    }
                    Value::Dict(Rc::new(RefCell::new(d)))
                } else {
                    base
                }
            } else {
                base
            };
            inst.borrow_mut().builtin = Some(base);
        }
        let value = Value::Instance(inst);
        // `BaseException.__new__` records the arguments before `__init__` runs,
        // so an exception subclass sees `self.args` even when its own
        // `__init__` never calls the base one. A subclass that does call
        // `super().__init__(...)` overwrites this with its own arguments.
        if inherits_builtin_exception(class) {
            if let Value::Instance(inst) = &value {
                inst.borrow_mut()
                    .attrs.borrow_mut().insert_str("args", Value::tuple(args.clone()));
            }
        }
        if self.class_lookup(class, "__init__").is_some() {
            let bound = Value::BoundMethod(Box::new(value.clone()), "__init__".to_string());
            self.call_value(&bound, args, kw)?;
        } else if inherits_builtin_exception(class) {
            // Nothing more to do: the arguments are already recorded above.
        } else if !args.is_empty() && builtin_base_of(class).is_none() {
            // A subclass of a built-in takes the base's constructor arguments,
            // which were already used to seed the value; anything else takes
            // none.
            return Err(NyxError::type_error(format!(
                "{}() takes no arguments",
                class.name
            )));
        }
        Ok(value)
    }

    pub fn describe_callable(&self, f: &Value) -> String {
        match f {
            Value::Function(func) => func.name.clone(),
            Value::Builtin(b) => b.name.to_string(),
            Value::BoundMethod(_, name) => name.clone(),
            // A sentinel built-in stands in for a real attribute, so the frame
            // names the attribute rather than the sentinel.
            Value::BoundBuiltin(_, name) => name
                .strip_prefix("__object_")
                .map(|rest| format!("__{}", rest))
                .unwrap_or_else(|| name.clone()),
            Value::Class(c) => c.name.clone(),
            _ => f.type_name().to_string(),
        }
    }

    /// Does `subject` match `pattern`? Bindings are collected into `binds` and
    /// committed by the caller only when the whole pattern (and its guard)
    /// succeeds, so a failed case never leaves partial bindings behind.
    fn pattern_matches(
        &mut self,
        pattern: &Pattern,
        subject: &Value,
        binds: &mut Vec<(String, Value)>,
        env: &Env,
    ) -> Result<bool, NyxError> {
        match pattern {
            Pattern::Wildcard => Ok(true),
            Pattern::Capture(name) => {
                binds.push((name.clone(), subject.clone()));
                Ok(true)
            }
            Pattern::As(inner, name) => {
                if !self.pattern_matches(inner, subject, binds, env)? {
                    return Ok(false);
                }
                binds.push((name.clone(), subject.clone()));
                Ok(true)
            }
            Pattern::Literal(e) | Pattern::Value(e) => {
                let expected = self.eval(e, env)?;
                Ok(values_equal(&expected, subject))
            }
            Pattern::Or(alternatives) => {
                for alternative in alternatives {
                    let mut trial = Vec::new();
                    if self.pattern_matches(alternative, subject, &mut trial, env)? {
                        binds.extend(trial);
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Pattern::Sequence {
                items,
                star,
                star_index,
            } => {
                let elements = match subject {
                    Value::List(items) => items.borrow().clone(),
                    Value::Tuple(items) => items.as_ref().clone(),
                    // CPython matches sequences only against sequences; a
                    // string or range never matches a sequence pattern.
                    _ => return Ok(false),
                };
                let fixed = items.len();
                match star {
                    None => {
                        if elements.len() != fixed {
                            return Ok(false);
                        }
                        for (pat, value) in items.iter().zip(elements.iter()) {
                            if !self.pattern_matches(pat, value, binds, env)? {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    }
                    Some(star_pat) => {
                        if elements.len() < fixed {
                            return Ok(false);
                        }
                        let tail = elements.len() - fixed;
                        for (index, pat) in items.iter().enumerate() {
                            let value = if index < *star_index {
                                &elements[index]
                            } else {
                                &elements[index + tail]
                            };
                            if !self.pattern_matches(pat, value, binds, env)? {
                                return Ok(false);
                            }
                        }
                        let middle = elements[*star_index..*star_index + tail].to_vec();
                        self.pattern_matches(star_pat, &Value::list(middle), binds, env)
                    }
                }
            }
            Pattern::Mapping { items, rest } => {
                let dict = match subject {
                    Value::Dict(d) => d.borrow().clone(),
                    _ => return Ok(false),
                };
                // `dict` is an owned clone, so the interpreter can be borrowed
                // mutably while its keys are compared.
                let mut used: Vec<Value> = Vec::new();
                for (key_expr, pat) in items {
                    let key = self.eval(key_expr, env)?;
                    let mut found = None;
                    for (k, v) in dict.entries.iter() {
                        if self.keys_equal(k, &key) {
                            found = Some(v.clone());
                            break;
                        }
                    }
                    let Some(value) = found else {
                        return Ok(false);
                    };
                    if !self.pattern_matches(pat, &value, binds, env)? {
                        return Ok(false);
                    }
                    used.push(key);
                }
                if let Some(name) = rest {
                    let mut remainder = Dict::new();
                    for (k, v) in dict.entries.iter() {
                        let mut matched = false;
                        for u in used.iter() {
                            if self.keys_equal(u, k) {
                                matched = true;
                                break;
                            }
                        }
                        if !matched {
                            remainder.insert(k.clone(), v.clone());
                        }
                    }
                    binds.push((name.clone(), Value::Dict(Rc::new(RefCell::new(remainder)))));
                }
                Ok(true)
            }
            Pattern::Class {
                cls,
                positional,
                keyword,
            } => {
                // Built-in type names such as `str()` or `int()` are bound to
                // built-in functions here, not type objects, so they are tested
                // by value kind before the user-class path.
                if let ExprKind::Name(name) = &cls.kind {
                    if let Some(matched) = builtin_type_matches(name, subject) {
                        if !matched {
                            return Ok(false);
                        }
                        if !positional.is_empty() {
                            return Err(NyxError::type_error(format!(
                                "{}() accepts 0 positional sub-patterns ({} given)",
                                name,
                                positional.len()
                            )));
                        }
                        for (attr, pat) in keyword {
                            let value = self.get_attr(subject, attr)?;
                            if !self.pattern_matches(pat, &value, binds, env)? {
                                return Ok(false);
                            }
                        }
                        return Ok(true);
                    }
                }
                let class_value = self.eval(cls, env)?;
                let class = match &class_value {
                    Value::Class(c) => Rc::clone(c),
                    _ => {
                        return Err(NyxError::type_error(format!(
                            "called match pattern must be a type, not '{}'",
                            class_value.type_name()
                        )))
                    }
                };
                let instance = match subject {
                    Value::Instance(inst) => Rc::clone(inst),
                    _ => return Ok(false),
                };
                let subject_class = Rc::clone(&instance.borrow().class);
                if !class_is_subclass(&subject_class, &class) {
                    return Ok(false);
                }
                let match_args = match self.class_lookup(&class, "__match_args__") {
                    Some(Value::Tuple(names)) => names.as_ref().clone(),
                    Some(Value::List(names)) => names.borrow().clone(),
                    _ => Vec::new(),
                };
                if !positional.is_empty() && match_args.is_empty() {
                    return Err(NyxError::type_error(format!(
                        "{}() accepts 0 positional sub-patterns ({} given)",
                        class.name,
                        positional.len()
                    )));
                }
                if positional.len() > match_args.len() {
                    return Err(NyxError::type_error(format!(
                        "{}() accepts {} positional sub-patterns ({} given)",
                        class.name,
                        match_args.len(),
                        positional.len()
                    )));
                }
                for (pat, arg_name) in positional.iter().zip(match_args.iter()) {
                    let arg_name = match arg_name {
                        Value::Str(s) => s.to_string(),
                        _ => continue,
                    };
                    let value = self.get_attr(subject, &arg_name)?;
                    if !self.pattern_matches(pat, &value, binds, env)? {
                        return Ok(false);
                    }
                }
                for (name, pat) in keyword {
                    let value = self.get_attr(subject, name)?;
                    if !self.pattern_matches(pat, &value, binds, env)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }

    /// The hash of `v` as a dict key or set member.
    ///
    /// A user class supplies `__hash__`; the interpreter defines one (an
    /// identity hash) only when the class left `__hash__` alone. A class that
    /// defines `__eq__` without `__hash__` is unhashable, exactly as CPython
    /// sets `__hash__ = None` in that case.
    /// Stores `key` in a `dict` being built, honouring a user `__hash__` and
    /// `__eq__` and raising `TypeError` for an unhashable key.
    /// Position of `key` in a live dictionary: the built-in scalar index when
    /// it can answer, the exact interpreter-aware scan otherwise.
    pub fn dict_lookup_indexed(
        &mut self,
        d: &mut Dict,
        key: &Value,
    ) -> Result<Option<usize>, NyxError> {
        match d.lookup_builtin(key) {
            IndexLookup::Found(pos) => return Ok(Some(pos)),
            IndexLookup::Absent => return Ok(None),
            IndexLookup::Fallback => {}
        }
        self.dict_position(&d.entries, key)
    }

    pub fn dict_insert_keyed(
        &mut self,
        d: &mut Dict,
        key: Value,
        value: Value,
    ) -> Result<(), NyxError> {
        let pos = self.dict_lookup_indexed(d, &key)?;
        match pos {
            // Re-assigning an existing key keeps the original key object and
            // its position.
            Some(pos) => d.entries[pos].1 = value,
            None => d.push_entry(key, value),
        }
        Ok(())
    }

    /// Adds `item` to a set if no member already equals it.
    ///
    /// A set member is hashed and compared exactly like a dict key, so an
    /// unhashable item raises `TypeError` and a user `__eq__` decides
    /// membership. The existing member is kept, as CPython does.
    pub fn set_insert(&mut self, items: &mut Vec<Value>, item: Value) -> Result<(), NyxError> {
        let wanted = self.hash_value(&item, HashUse::SetElement)?;
        for existing in items.iter() {
            let stored = match self.hash_value(existing, HashUse::SetElement) {
                Ok(h) => h,
                Err(_) => continue,
            };
            if stored == wanted && self.keys_equal(existing, &item) {
                return Ok(());
            }
        }
        items.push(item);
        Ok(())
    }

    /// Membership test on a live `set`, using its scalar hash index when it
    /// has one and the exact interpreter-aware scan otherwise.
    pub fn set_contains_nx(&mut self, set: &mut NxSet, item: &Value) -> Result<bool, NyxError> {
        match set.lookup_builtin(item) {
            IndexLookup::Found(_) => return Ok(true),
            IndexLookup::Absent => return Ok(false),
            IndexLookup::Fallback => {}
        }
        let wanted = self.hash_value(item, HashUse::SetElement)?;
        for existing in set.items().iter() {
            let stored = match self.hash_value(existing, HashUse::SetElement) {
                Ok(h) => h,
                Err(_) => continue,
            };
            if stored == wanted && self.keys_equal(existing, item) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Adds `item` to a live `set` in place, keeping its index in step.
    pub fn set_add_nx(&mut self, set: &mut NxSet, item: Value) -> Result<(), NyxError> {
        match set.lookup_builtin(&item) {
            IndexLookup::Found(_) => return Ok(()),
            IndexLookup::Absent => {
                set.push_item(item);
                return Ok(());
            }
            IndexLookup::Fallback => {}
        }
        let wanted = self.hash_value(&item, HashUse::SetElement)?;
        for existing in set.items().iter() {
            let stored = match self.hash_value(existing, HashUse::SetElement) {
                Ok(h) => h,
                Err(_) => continue,
            };
            if stored == wanted && self.keys_equal(existing, &item) {
                return Ok(());
            }
        }
        set.push_item(item);
        Ok(())
    }

    /// Removes `item` from a live `set`, returning the removed member.
    /// `Ok(None)` means it was not present.
    pub fn set_remove_nx(
        &mut self,
        set: &mut NxSet,
        item: &Value,
    ) -> Result<Option<Value>, NyxError> {
        match set.lookup_builtin(item) {
            IndexLookup::Found(pos) => return Ok(Some(set.remove_at(pos))),
            IndexLookup::Absent => return Ok(None),
            IndexLookup::Fallback => {}
        }
        let wanted = self.hash_value(item, HashUse::SetElement)?;
        let mut found = None;
        for (i, existing) in set.items().iter().enumerate() {
            let stored = match self.hash_value(existing, HashUse::SetElement) {
                Ok(h) => h,
                Err(_) => continue,
            };
            if stored == wanted && self.keys_equal(existing, item) {
                found = Some(i);
                break;
            }
        }
        Ok(found.map(|pos| set.remove_at(pos)))
    }

    /// The position of the entry in `entries` whose key equals `key`, or `None`.
    ///
    /// The key is hashed first, so an unhashable key raises the `TypeError`
    /// CPython raises before any `__eq__` runs. A stored key whose hash differs
    /// cannot be equal, so only equal-hash candidates reach `__eq__`, which is
    /// CPython's collision rule. `entries` is a snapshot because the comparison
    /// may run user code.
    pub fn dict_position(
        &mut self,
        entries: &[(Value, Value)],
        key: &Value,
    ) -> Result<Option<usize>, NyxError> {
        let wanted = self.hash_value(key, HashUse::DictKey)?;
        for (pos, (k, _)) in entries.iter().enumerate() {
            // A stored key that is unhashable cannot have been inserted, but a
            // container holding an instance still resolves here.
            let stored = match self.hash_value(k, HashUse::DictKey) {
                Ok(h) => h,
                Err(_) => continue,
            };
            if stored == wanted && self.keys_equal(k, key) {
                return Ok(Some(pos));
            }
        }
        Ok(None)
    }

    pub fn hash_value(&mut self, v: &Value, usage: HashUse) -> Result<i64, NyxError> {
        if let Value::Instance(inst) = v {
            let class = Rc::clone(&inst.borrow().class);
            if let Some(hook) = self.class_lookup(&class, "__hash__") {
                // `__hash__ = None` marks the class unhashable.
                if matches!(hook, Value::None) {
                    return Err(NyxError::type_error(usage.message(&class.name)));
                }
                let result = self.bind_member(&class, v, hook, "__hash__")?;
                let hashed = self.call_value(&result, Vec::new(), Vec::new())?;
                return match hashed {
                    Value::Int(i) => Ok(i),
                    Value::Bool(b) => Ok(b as i64),
                    // The container context wraps the reason, as in CPython,
                    // which names the bad type only for the bare `hash()` call.
                    other => Err(NyxError::type_error(match usage {
                        HashUse::Plain => format!(
                            "__hash__ method should return an integer, not '{}'",
                            other.type_name()
                        ),
                        _ => usage
                            .message_with(&class.name, "__hash__ method should return an integer"),
                    })),
                };
            }
            // No `__hash__` in the class or its bases. CPython supplies
            // `object.__hash__` unless the class defines `__eq__`, in which case
            // the hash is explicitly dropped.
            if self.class_lookup(&class, "__eq__").is_some() {
                return Err(NyxError::type_error(usage.message(&class.name)));
            }
            // A subclass of a hashable built-in hashes as the value it holds,
            // so `hash(MyStr("x")) == hash("x")`. Only an ordinary object
            // falls back to its identity.
            return match builtin_hash(v, usage)? {
                Some(h) => Ok(h),
                None => Ok(Rc::as_ptr(inst) as *const u8 as i64),
            };
        }
        match builtin_hash(v, usage)? {
            Some(h) => Ok(h),
            // A container holding an instance: hash it element by element.
            None => match v {
                Value::Tuple(items) => {
                    let mut h: i64 = 0x345678;
                    for item in items.iter() {
                        h = h.wrapping_mul(1000003) ^ self.hash_value(item, usage)?;
                    }
                    Ok(h)
                }
                _ => Ok(0),
            },
        }
    }

    /// Key equality for `dict` and `set`: `==` with a user `__eq__` honoured.
    pub fn keys_equal(&mut self, a: &Value, b: &Value) -> bool {
        // CPython short-circuits identical objects before calling `__eq__`.
        if is_identical(a, b) {
            return true;
        }
        match self.compare(CmpOp::Eq, a, b) {
            Ok(r) => r,
            // An `__eq__` that raises propagates in CPython; a comparison the
            // runtime cannot order falls back to structural equality so a
            // container operation never fails on an exotic key.
            Err(_) => a.eq_value(b),
        }
    }

    /// The attribute lookup without a user `__getattribute__`, which is what
    /// `object.__getattribute__` gives a hook that delegates to it.
    pub fn get_attr_raw(&mut self, value: &Value, name: &str) -> Result<Value, NyxError> {
        let was = self.in_getattribute;
        self.in_getattribute = true;
        let out = self.get_attr(value, name);
        self.in_getattribute = was;
        out
    }

    pub fn get_attr(&mut self, value: &Value, name: &str) -> Result<Value, NyxError> {
        // `x.__class__` is the type object for every value, not just an
        // instance, so it is answered before the per-variant arms. A user
        // instance is left to its own arm, which returns the real class.
        if name == "__class__" {
            match value {
                Value::Instance(inst) => return Ok(Value::Class(Rc::clone(&inst.borrow().class))),
                // A class is an instance of `type`, unless a metaclass says
                // otherwise.
                Value::Class(c) => {
                    if let Some(meta) = c.metaclass.borrow().clone() {
                        return Ok(meta);
                    }
                    return Ok(Value::Builtin(Rc::new(Builtin { name: "type" })));
                }
                // A built-in type object such as `str` is an instance of
                // `type`, not of the function type its payload resembles.
                Value::Builtin(b) if is_builtin_type_name(b.name) => {
                    return Ok(Value::Builtin(Rc::new(Builtin { name: "type" })))
                }
                Value::BuiltinType(_) => {
                    return Ok(Value::Builtin(Rc::new(Builtin { name: "type" })))
                }
                // Every other value reports the built-in type its name denotes,
                // which is the class object `type()` would return.
                other => return Ok(Value::BuiltinType(Rc::from(other.type_name().into_owned()))),
            }
        }
        // Every built-in value answers `__doc__` with its type's docstring.
        // The interpreter has no built-in docstrings to hand out, so `None`
        // stands in; the reflective code in `email._policybase` only tests it
        // for truthiness.
        if name == "__doc__"
            && matches!(
                value,
                Value::Str(_)
                    | Value::Bytes(_)
                    | Value::ByteArray(_)
                    | Value::Int(_)
                    | Value::Float(_)
                    | Value::Bool(_)
                    | Value::None
                    | Value::BuiltinType(_)
                    | Value::Builtin(_)
            )
        {
            return Ok(Value::None);
        }
        // Native AI classes (Tensor, nn.Linear, ...) expose their static
        // constructors through bound method values dispatched by the AI
        // runtime. Ordinary classes never reach this hook.
        if let Some(v) = crate::ai::class_member(value, name) {
            return Ok(v);
        }
        // The `object` reduce protocol, reachable from every plain value: a
        // list, dict or int reduces through the type it reports. A user
        // instance answers in its own arm and a class through its metaclass,
        // so only the non-instance values are handled here.
        let type_object = match value {
            Value::Builtin(b) => {
                is_builtin_type_name(b.name) || crate::value::BUILTIN_EXCEPTIONS.contains(&b.name)
            }
            Value::BuiltinType(_) => true,
            _ => false,
        };
        if !type_object
            && !matches!(value, Value::Instance(_) | Value::Class(_))
            && matches!(name, "__getstate__" | "__reduce__" | "__reduce_ex__")
        {
            return Ok(Value::BoundBuiltin(
                Box::new(value.clone()),
                format!("__object_{}__", &name[2..name.len() - 2]),
            ));
        }
        match value {
            // A PEP 695 alias exposes only `__name__`, `__module__`,
            // `__value__` (evaluated on first read) and `__type_params__`.
            Value::TypeAlias(alias) => match name {
                "__name__" => Ok(Value::str(&alias.borrow().name)),
                "__module__" => Ok(Value::str(&alias.borrow().module)),
                "__value__" => self.type_alias_value(alias),
                "__type_params__" => Ok(Value::tuple(alias.borrow().type_param_values.clone())),
                "__parameters__" => {
                    // A generic alias reports its parameters, read-only; a
                    // plain one reports the empty tuple.
                    Ok(Value::tuple(alias.borrow().type_param_values.clone()))
                }
                "__class__" => Ok(Value::str("TypeAliasType")),
                _ => Err(NyxError::attribute_error(format!(
                    "'TypeAliasType' object has no attribute '{}'",
                    name
                ))),
            },
            Value::TypeVar(tv) => match name {
                "__name__" => Ok(Value::str(&tv.name)),
                "__bound__" => Ok(tv.bound.clone().unwrap_or(Value::None)),
                "__constraints__" => Ok(Value::tuple(Vec::new())),
                "__default__" => Ok(tv.default.clone().unwrap_or(Value::None)),
                "__module__" => Ok(Value::str(&tv.module)),
                _ => Err(NyxError::attribute_error(format!(
                    "'{}' object has no attribute '{}'",
                    type_var_type_name(tv.kind),
                    name
                ))),
            },
            // A `types.GenericAlias` exposes its origin and its arguments.
            Value::TypeAliasInstance(g) => match name {
                "__origin__" => Ok(g.origin.clone()),
                "__args__" => Ok(Value::tuple(g.args.clone())),
                // CPython proxies `__value__` to the subject, so
                // `Pair[int].__value__` is `Pair.__value__` with the type
                // variables left in place.
                "__value__" => match &g.origin {
                    Value::TypeAlias(alias) => {
                        let alias = Rc::clone(alias);
                        self.type_alias_value(&alias)
                    }
                    _ => Err(NyxError::attribute_error(format!(
                        "'GenericAlias' object has no attribute '{}'",
                        name
                    ))),
                },
                _ => Err(NyxError::attribute_error(format!(
                    "'GenericAlias' object has no attribute '{}'",
                    name
                ))),
            },
            // A built-in type name stands in for the type object itself, so it
            // reports the attributes `list[int].__origin__` needs.
            Value::BuiltinType(b) => match name {
                // A built-in type's namespace is not modelled, but the mapping
                // exists: `copyreg._slotnames` walks the linearisation and
                // reads `__slots__` from each step.
                "__dict__" => Ok(Value::Dict(Rc::new(RefCell::new(Dict::new())))),
                // A module-qualified name such as `dataclasses.InitVar` reports
                // the leaf as its name and qualified name, and the module as the
                // prefix, which is what its repr is built from.
                "__name__" | "__qualname__" => Ok(Value::str(b.rsplit('.').next().unwrap_or(&**b))),
                "__module__" => Ok(Value::str(match b.rfind('.') {
                    Some(i) => &b[..i],
                    None => "builtins",
                })),
                // `str.__new__(cls, value)` and friends allocate through the
                // same path a subclass of a built-in uses.
                "__new__" if crate::interp::is_builtin_type_name(b) => Ok(Value::BoundBuiltin(
                    Box::new(Value::BuiltinType(Rc::clone(b))),
                    "__builtin_base_new__".to_string(),
                )),
                "__mro__" => Ok(Value::tuple(crate::value::builtin_type_mro(b))),
                "mro" => Ok(Value::BoundBuiltin(
                    Box::new(Value::BuiltinType(Rc::clone(b))),
                    "__builtin_type_mro__".to_string(),
                )),
                m if builtins::unbound_method(&format!("{}.{}", b, m)).is_some() => {
                    Ok(Value::BoundBuiltin(
                        Box::new(value.clone()),
                        format!("{}.{}", b, m),
                    ))
                }
                _ => Err(NyxError::attribute_error(format!(
                    "type object '{}' has no attribute '{}'",
                    b, name
                ))),
            },
            // A PEP 604 union reports its members the way CPython's
            // `types.UnionType` does: `__args__` in insertion order and
            // `__origin__` as `typing.Union`.
            Value::Union(members) => match name {
                "__args__" => Ok(Value::tuple(members.as_ref().clone())),
                "__origin__" => Ok(Value::str("<class 'typing.Union'>")),
                _ => Err(NyxError::attribute_error(format!(
                    "'types.UnionType' object has no attribute '{}'",
                    name
                ))),
            },
            // A generator exposes `__next__`, `__iter__`, `send`, `throw`,
            // `close` and `__name__`; every other attribute is missing.
            Value::Generator(g) => {
                if name == "__name__" {
                    return Ok(Value::str(&g.borrow().func.name));
                }
                if GEN_METHODS.contains(&name) {
                    return Ok(Value::BoundMethod(
                        Box::new(value.clone()),
                        name.to_string(),
                    ));
                }
                Err(NyxError::attribute_error(format!(
                    "'generator' object has no attribute '{}'",
                    name
                )))
            }
            Value::Instance(inst) => {
                // Objects backed by the native AI runtime answer their
                // attributes and methods from Rust rather than from a class
                // body.  Instance attributes set by the program are still
                // visible as a fallback.
                if inst.borrow().native.is_some() {
                    return crate::ai::get_attr(value, name);
                }
                // A user `__getattribute__` wraps the whole lookup, including
                // `__class__`. While it runs, the flag sends the recursive
                // lookups it performs through the plain path below.
                let class = Rc::clone(&inst.borrow().class);
                // Fast path for plain classes: instance dict, then the class
                // table. Anything not found (dunders, native members, the
                // object reduce protocol) falls through to the general path.
                if self.is_plain_class(&class) {
                    if let Some(v) = inst.borrow().attrs.borrow().get_name(name) {
                        return Ok(v);
                    }
                    if let Some(attr) = class.attrs.borrow().get(name).cloned() {
                        if !matches!(attr, Value::Instance(_)) {
                            return self.bind_member(&class, value, attr, name);
                        }
                    }
                }
                let hook = if self.in_getattribute {
                    None
                } else {
                    self.class_lookup(&class, "__getattribute__")
                };
                if let Some(hook) = hook {
                    self.in_getattribute = true;
                    let callable = self.bind_member(&class, value, hook, "__getattribute__")?;
                    let result = self.call_value(&callable, vec![Value::str(name)], Vec::new());
                    self.in_getattribute = false;
                    return result;
                }
                // `x.__class__` is the class object itself, not an attribute.
                if name == "__class__" {
                    return Ok(Value::Class(Rc::clone(&inst.borrow().class)));
                }
                // A hash or HMAC object is an instance whose state lives in
                // native attributes, so its methods and read-only fields are
                // answered before the class search finds nothing.
                if let Some(result) = crate::crypto::attr_or_error(value, name) {
                    return result;
                }
                // A directive's members are native, so they are bound to the
                // instance here rather than found on a class body. This sits
                // before the ordinary class search so `display.write` resolves
                // to the runtime implementation.
                if crate::directives::directive_name(value).is_some() {
                    let (member, class_name) = {
                        let inst_ref = inst.borrow();
                        let found = match inst_ref.class.attrs.borrow().get(name) {
                            Some(Value::Builtin(b)) if b.name.starts_with("__directive_") => {
                                Some(b.name.to_string())
                            }
                            _ => None,
                        };
                        (found, inst_ref.class.name.clone())
                    };
                    return match member {
                        Some(m) => Ok(Value::BoundBuiltin(Box::new(value.clone()), m)),
                        None => Err(NyxError::attribute_error(format!(
                            "'{}' object has no attribute '{}'",
                            class_name, name
                        ))),
                    };
                }
                // A standard stream's members are native, so they are bound to
                // the instance here rather than found on a class body.
                if inst.borrow().class.name == "StdStream" {
                    return Ok(Value::BoundBuiltin(
                        Box::new(value.clone()),
                        format!("__stream_{}", name),
                    ));
                }
                if crate::crypto::method(value, name, &[]).is_some() {
                    return Ok(Value::BoundBuiltin(
                        Box::new(value.clone()),
                        format!("__crypto_{}", name),
                    ));
                } // The runtime's `iter(sequence)` iterator has `__iter__` and
                  // `__next__` provided by the interpreter, not by Python code.
                let builtin_iter = {
                    let class = Rc::clone(&inst.borrow().class);
                    let marked = class
                        .attrs
                        .borrow()
                        .contains_key("__nyx_builtin_iterator__");
                    marked
                };
                if builtin_iter && (name == "__iter__" || name == "__next__") {
                    return Ok(Value::BoundMethod(
                        Box::new(value.clone()),
                        name.to_string(),
                    ));
                }
                // `__dict__` is the instance's own attribute table: the very
                // `Dict` the interpreter reads, so `a.__dict__ is a.__dict__`,
                // `vars(a) is a.__dict__`, and a write through the returned
                // mapping sets the attribute (all CPython guarantees).
                if name == "__dict__" {
                    let class = Rc::clone(&inst.borrow().class);
                    if !self.class_has_dict(&class) {
                        return Err(NyxError::attribute_error(format!(
                            "'{}' object has no attribute '__dict__'",
                            class.name
                        )));
                    }
                    let table = Rc::clone(inst.borrow().attrs());
                    return Ok(Value::Dict(table));
                }
                let attr = inst.borrow().attrs.borrow().get_name(&name);
                if let Some(v) = attr {
                    return Ok(v);
                }
                // Exception groups implement `split`, `subgroup`, `derive` and
                // `add_note` in the runtime rather than as class attributes.
                if inst.borrow().is_exception_group()
                    && matches!(name, "split" | "subgroup" | "derive" | "add_note")
                {
                    return Ok(Value::BoundMethod(
                        Box::new(value.clone()),
                        name.to_string(),
                    ));
                }
                // `BaseException.add_note` is a method of every exception, not
                // just a group, so `e.add_note("...")` works on a plain
                // `ValueError` too. It is answered here because no class body
                // defines it.
                if name == "add_note" && inst.borrow().inherits_exception() {
                    return Ok(Value::BoundMethod(
                        Box::new(value.clone()),
                        name.to_string(),
                    ));
                }
                // `BaseException` always defines these, even when a subclass
                // `__init__` never calls `super().__init__()`.
                if inst.borrow().inherits_exception() {
                    match name {
                        "__cause__" | "__context__" | "__traceback__" => return Ok(Value::None),
                        "__suppress_context__" => return Ok(Value::Bool(false)),
                        // CPython creates `__notes__` lazily: it only exists
                        // once a note has been added, and reading it before
                        // then raises `AttributeError`.
                        _ => {}
                    }
                }
                let class = Rc::clone(&inst.borrow().class);
                // Walk the linearisation in order, built-in steps included. A
                // built-in base that comes before a Python class answers first,
                // which is what `class C(list, A)` requires: CPython finds
                // `list.append` there and never sees `A.append`.
                let base_value = inst.borrow().builtin.clone();
                let mut found_owner: Option<Rc<Class>> = None;
                let mut found_builtin: Option<Value> = None;
                for item in self.mro_named(&class) {
                    match item {
                        MroItem::Class(candidate) => {
                            if candidate.attrs.borrow().contains_key(name) {
                                found_owner = Some(candidate);
                                break;
                            }
                        }
                        MroItem::BuiltinType(_) => {
                            // The `object` reduce protocol is not inherited
                            // from a built-in container: CPython defines
                            // `list.__reduce__` but inherits `__reduce_ex__`
                            // from `object`, which reports the subclass. The
                            // block below answers those names for the
                            // instance's own class.
                            if matches!(
                                name,
                                "__reduce__" | "__reduce_ex__" | "__getstate__" | "__setstate__"
                            ) {
                                continue;
                            }
                            if let Some(base) = &base_value {
                                // `set.__repr__` and `frozenset.__repr__` name
                                // the subclass they run for, so they are bound
                                // to the instance rather than to the plain
                                // value it holds. Every other built-in repr
                                // spells the value alone.
                                if matches!(name, "__repr__" | "__str__")
                                    && matches!(base, Value::Set(_) | Value::FrozenSet(_))
                                {
                                    found_builtin = Some(Value::BoundBuiltin(
                                        Box::new(value.clone()),
                                        format!("__set_subclass_{}__", &name[2..name.len() - 2]),
                                    ));
                                    break;
                                }
                                if let Ok(found) = self.get_attr(base, name) {
                                    found_builtin = Some(found);
                                    break;
                                }
                            }
                        }
                    }
                }
                if let Some(found) = found_builtin {
                    return Ok(found);
                }
                if let Some(owner) = found_owner {
                    let attr = self.class_lookup(&class, name).unwrap_or(Value::None);
                    // A class-body value that is not one of the runtime's own
                    // descriptors can still implement the descriptor protocol
                    // itself; `__get__` wins over plain attribute return.
                    if let Some(Value::Instance(desc)) = Some(&attr) {
                        let desc_class = Rc::clone(&desc.borrow().class);
                        let _ = &desc_class;
                        if let Some(getter) = self.class_lookup(&desc_class, "__get__") {
                            let callable =
                                self.bind_member(&desc_class, &attr, getter, "__get__")?;
                            return self.call_value(
                                &callable,
                                vec![value.clone(), Value::Class(Rc::clone(&class))],
                                Vec::new(),
                            );
                        }
                    }
                    return self.bind_member(&owner, value, attr, name);
                }
                // The `object` reduce protocol. `__getstate__`,
                // `__reduce__` and `__reduce_ex__` are inherited by every
                // class from `object`. `__setstate__` is not, so it only
                // exists on an exception (which `BaseException` defines) or
                // on a class that defines one itself; the class lookup below
                // has already had its chance at that.
                if matches!(
                    name,
                    "__getstate__" | "__reduce__" | "__reduce_ex__"
                ) {
                    return Ok(Value::BoundBuiltin(
                        Box::new(value.clone()),
                        format!("__object_{}__", &name[2..name.len() - 2]),
                    ));
                }
                if name == "__setstate__" && inst.borrow().inherits_exception() {
                    return Ok(Value::BoundBuiltin(
                        Box::new(value.clone()),
                        "__object_setstate__".to_string(),
                    ));
                }
                // A subclass of a built-in inherits the base's attributes, so
                // a lookup the class body and its Python bases do not answer is
                // served by the built-in value the instance holds. The bound
                // method operates on that value, which is the instance's own
                // storage, so `L().append` writes into the list `L()` is.
                if let Some(base) = base_value {
                    // `set.__repr__` and `frozenset.__repr__` are the two
                    // built-in reprs that name the subclass
                    // (`S4({1, 2})`, not `{1, 2}`), so they are bound to the
                    // instance rather than to the plain value it holds.
                    if matches!(name, "__repr__" | "__str__")
                        && matches!(base, Value::Set(_) | Value::FrozenSet(_))
                    {
                        return Ok(Value::BoundBuiltin(
                            Box::new(value.clone()),
                            format!("__set_subclass_{}__", &name[2..name.len() - 2]),
                        ));
                    }
                    if let Ok(found) = self.get_attr(&base, name) {
                        return Ok(found);
                    }
                }
                // `__getattr__` is the last resort, called only when normal
                // lookup fails; it is looked up on the class, never on the
                // instance, exactly as CPython does.
                if let Some(hook) = self.class_lookup(&class, "__getattr__") {
                    let callable = self.bind_member(&class, value, hook, "__getattr__")?;
                    return self.call_value(&callable, vec![Value::str(name)], Vec::new());
                }
                Err(NyxError::attribute_error(format!(
                    "'{}' object has no attribute '{}'",
                    class.name, name
                )))
            }
            // Functions carry the metadata CPython exposes, at least the name
            // decorators and tracebacks need.
            Value::Function(f) => match name {
                // A decorator may have rebound these through `setattr`, so the
                // recorded value wins over the definition-site one. `wraps`
                // relies on this to give a wrapper its target's name.
                "__name__" | "__qualname__" | "__doc__" => {
                    if let Some(v) = f.attrs.borrow().get(name) {
                        return Ok(v.clone());
                    }
                    match name {
                        "__name__" => Ok(Value::str(&f.name)),
                        "__qualname__" => Ok(Value::str(&f.qualname)),
                        _ => Ok(f.doc.clone().map(|d| Value::str(&d)).unwrap_or(Value::None)),
                    }
                }
                // PEP 695: `f.__type_params__` is the parameter tuple, and a
                // generic function also reports it as `__parameters__`.
                "__type_params__" | "__parameters__" => Ok(Value::tuple(f.type_params.clone())),
                // The default values, in the same order as `__code__.co_varnames`
                // and with holes for parameters that have none. This is what
                // `inspect.signature` reads to render `b=1`, so it has to be the
                // real list rather than a count.
                "__defaults__" => {
                    // CPython keeps only the trailing run of defaults: a
                    // parameter without one starts a fresh group, so `def
                    // f(a, b=1, c=2)` reports `(1, 2)` and `def g(a=1, b)`
                    // would report `(1,)`. The holes are therefore trimmed
                    // from the front rather than represented as `None`.
                    let first = f.defaults.iter().position(|d| d.is_some());
                    let items: Vec<Value> = match first {
                        Some(start) => f.defaults[start..]
                            .iter()
                            .map(|d| d.clone().unwrap_or(Value::None))
                            .collect(),
                        None => Vec::new(),
                    };
                    if items.is_empty() {
                        return Ok(Value::None);
                    }
                    Ok(Value::tuple(items))
                }
                // The parameter names, which `inspect.getfullargspec` reports as
                // `args`. A parameter with a default is still a positional name
                // here; the default travels in `__defaults__`.
                "__args__" => {
                    // Every parameter that can be filled positionally. A varargs
                    // or keyword-only parameter is not one, so it is excluded
                    // here and reported separately by `getfullargspec`.
                    let names: Vec<Value> = f
                        .params
                        .iter()
                        .filter(|p| {
                            matches!(
                                p.kind,
                                nyx_frontend::ast::ParamKind::Normal
                                    | nyx_frontend::ast::ParamKind::PositionalOnly
                                    | nyx_frontend::ast::ParamKind::KeywordOnly
                            )
                        })
                        .map(|p| Value::str(&p.name))
                        .collect();
                    Ok(Value::tuple(names))
                }
                // A decorator can record what it saw on the function itself, so
                // `abc.abstractmethod` has somewhere to put
                // `__isabstractmethod__`.
                _ => match f.attrs.borrow().get(name) {
                    Some(v) => Ok(v.clone()),
                    None => Err(NyxError::attribute_error(format!(
                        "'function' object has no attribute '{}'",
                        name
                    ))),
                },
            },
            // A `slice` carries only the three bounds, which are its documented
            // attributes; `start`/`stop`/`step` read them directly.
            Value::Slice(lo, hi, st) => match name {
                "start" => Ok(lo.map(Value::Int).unwrap_or(Value::None)),
                "stop" => Ok(hi.map(Value::Int).unwrap_or(Value::None)),
                "step" => Ok(st.map(Value::Int).unwrap_or(Value::None)),
                _ => Err(NyxError::attribute_error(format!(
                    "'slice' object has no attribute '{}'",
                    name
                ))),
            },
            Value::Class(class) => {
                // A synthetic class standing in for a module-owned exception
                // (`binascii.Error`, `struct.error`, `re.error`) is stored under
                // its qualified name, but CPython's `type(e).__name__` reports
                // only the leaf and `__module__` reports the prefix.
                if name == "__name__" || name == "__qualname__" {
                    let full = if name == "__name__" {
                        &class.name
                    } else {
                        &class.qualname
                    };
                    // Only a synthetic module-owned exception (`binascii.Error`)
                    // carries a dotted name without a module of its own; a real
                    // nested class such as `nested.<locals>.Inner` keeps the
                    // qualname it was defined with.
                    if class.module.borrow().is_empty() {
                        if let Some((prefix, leaf)) = full.rsplit_once('.') {
                            // The prefix is a module path only when nothing in
                            // it is a scope marker.
                            if !prefix.contains("<locals>") {
                                return Ok(Value::str(leaf));
                            }
                        }
                    }
                    return Ok(Value::str(full));
                }
                if name == "__bases__" {
                    return Ok(Value::tuple(class.bases.clone()));
                }
                // `__new__` is inherited from the nearest built-in step:
                // `object.__new__` for a plain class, `list.__new__` for a
                // subclass of `list`. `copyreg.__newobj__` and unpickling
                // depend on it producing an instance with the base's storage.
                if name == "__new__" {
                    if builtin_base_of(class).is_some() {
                        return Ok(Value::BoundBuiltin(
                            Box::new(Value::Class(Rc::clone(class))),
                            "__builtin_base_new__".to_string(),
                        ));
                    }
                    return Ok(Value::BoundBuiltin(
                        Box::new(Value::Builtin(Rc::new(Builtin { name: "object" }))),
                        "__object_new__".to_string(),
                    ));
                }
                // The full linearisation, which callers inspect to reason
                // about method resolution.
                if name == "__mro__" {
                    // Built-in bases are real steps in the order, so they are
                    // listed where they fall rather than appended at the end.
                    let chain: Vec<Value> = self
                        .mro_named(class)
                        .into_iter()
                        .map(|item| match item {
                            MroItem::Class(c) => Value::Class(c),
                            MroItem::BuiltinType(t) => t,
                        })
                        .collect();
                    return Ok(Value::tuple(chain));
                }
                // `type.mro()` returns the same linearisation as a list, which
                // is what `email._policybase._extend_docstrings` walks.
                if name == "mro" {
                    return Ok(Value::BoundBuiltin(
                        Box::new(Value::Class(Rc::clone(class))),
                        "__type_mro__".to_string(),
                    ));
                }
                // The class body as a mapping, without the implicit `__name__`
                // binding the class environment carries.
                if name == "__dict__" {
                    // `object.__dict__` has no entries but is a mapping, which
                    // is what `copyreg._slotnames` reads to find the slots of
                    // each step in the linearisation.
                    let mut out = Dict::new();
                    for (k, v) in class.attrs.borrow().iter() {
                        out.insert(Value::str(k), v.clone());
                    }
                    return Ok(Value::Dict(Rc::new(RefCell::new(out))));
                }
                if name == "__doc__" {
                    return Ok(class
                        .attrs
                        .borrow()
                        .get("__doc__")
                        .cloned()
                        .unwrap_or(Value::None));
                }
                // PEP 3119 virtual subclassing. A class that has been
                // `register`ed against `cls` satisfies `isinstance` and
                // `issubclass` without inheriting from it, which is how the
                // numeric tower reports `int` as an `Integral`. The registry
                // lives on the class as a list of names so it survives the
                // class being copied into a module's snapshot.
                if name == "register" {
                    return Ok(Value::BoundMethod(
                        Box::new(Value::Class(Rc::clone(class))),
                        "__class_register__".to_string(),
                    ));
                }
                if name == "__subclasshook__" {
                    // Not consulted by this runtime's `isinstance`, which walks
                    // real classes; returning `None` is the honest answer.
                    return Ok(Value::None);
                }
                // Every class reports the module it was defined in, which
                // `repr` of a nested class and pickling both read. This tier
                // runs one file at a time, so a class body's `__name__` is the
                // module and the answer is always `"__main__"`.
                if name == "__module__" {
                    let module = class.module.borrow();
                    if module.is_empty() {
                        // A module-owned exception class carries no module of
                        // its own, so the qualified name supplies it.
                        if let Some((prefix, _)) = class.name.rsplit_once('.') {
                            return Ok(Value::str(prefix));
                        }
                    }
                    return Ok(Value::str(&*module));
                }
                // PEP 695: a generic class reports its parameters, and so does
                // `__parameters__` (`typing.Generic.__parameters__`).
                if name == "__type_params__" || name == "__parameters__" {
                    return Ok(Value::tuple(class.type_params.clone()));
                }
                if let Some(v) = self.class_lookup(class, name) {
                    // A user descriptor sees `__get__(None, cls)` through the
                    // class object, which is how a class-level read differs
                    // from an instance read.
                    if let Value::Instance(desc) = &v {
                        let desc_class = Rc::clone(&desc.borrow().class);
                        if let Some(getter) = self.class_lookup(&desc_class, "__get__") {
                            let callable = self.bind_member(&desc_class, &v, getter, "__get__")?;
                            return self.call_value(
                                &callable,
                                vec![Value::None, Value::Class(Rc::clone(class))],
                                Vec::new(),
                            );
                        }
                    }
                    // `C.method` returns the plain function; static and class
                    // methods resolve the same way they do through an instance.
                    return match v {
                        Value::StaticMethod(f) => Ok(Value::Function(f)),
                        Value::ClassMethod(f) => {
                            let _ = f;
                            Ok(Value::BoundMethod(
                                Box::new(value.clone()),
                                name.to_string(),
                            ))
                        }
                        other => Ok(other),
                    };
                }
                // The `object` reduce protocol is inherited by every class,
                // so `A.__reduce__` is the unbound `object` descriptor and
                // `A.__reduce__(a)` reduces `a`. An exception class reports the
                // `BaseException` spelling, and `__setstate__` exists there
                // too but not on `object`.
                let owner = if inherits_builtin_exception(class) {
                    "BaseException"
                } else {
                    "object"
                };
                let known = matches!(
                    name,
                    "__reduce__" | "__reduce_ex__" | "__getstate__" | "__setstate__"
                );
                if known && (owner == "BaseException" || name != "__setstate__") {
                    return Ok(Value::BoundBuiltin(
                        Box::new(value.clone()),
                        format!("{}.{}", owner, name),
                    ));
                }
                Err(NyxError::attribute_error(format!(
                    "type object '{}' has no attribute '{}'",
                    class.name, name
                )))
            }
            Value::Super(sup) => {
                let start = match &sup.instance {
                    Value::Instance(inst) => Rc::clone(&inst.borrow().class),
                    Value::Class(c) => Rc::clone(c),
                    _ => Rc::clone(&sup.class),
                };
                let order = self.mro(&start);
                let after = order
                    .iter()
                    .position(|c| Rc::ptr_eq(c, &sup.class))
                    .map(|i| i + 1)
                    .unwrap_or(0);
                // Built-in exception classes are bound to `Value::Builtin`, not
                // to class objects, so they never appear in the MRO; the base
                // list has to be walked instead.
                let reaches_builtin_exception = order
                    .iter()
                    .skip(after)
                    .any(|c| is_builtin_exception_name(&c.name) || inherits_builtin_exception(c));
                for candidate in order.into_iter().skip(after) {
                    let found = candidate.attrs.borrow().get(name).cloned();
                    if let Some(attr) = found {
                        // Lookup must restart at `candidate`, not at the
                        // receiver's own class, or `super()` would call the
                        // overriding method again. A classmethod needs the same
                        // restart, and `BoundMethodOf` binds it to that class.
                        if matches!(attr, Value::Function(_) | Value::ClassMethod(_)) {
                            return Ok(Value::BoundMethodOf(
                                Box::new(sup.instance.clone()),
                                name.to_string(),
                                candidate,
                            ));
                        }
                        return self.bind_member(&candidate, &sup.instance, attr, name);
                    }
                }
                // A metaclass `__new__` delegating to `type.__new__` lands
                // here: `type` is a built-in, not a class object, so the MRO
                // above never contains it.
                if self.meta_reentering > 0 && name == "__new__" {
                    return Ok(Value::BoundBuiltin(
                        Box::new(sup.instance.clone()),
                        "__type_new__".to_string(),
                    ));
                }
                // `super().__call__` from a metaclass `__call__` reaches
                // `type.__call__`, the built-in instantiation path.
                if self.meta_reentering > 0 && name == "__call__" {
                    return Ok(Value::BoundBuiltin(
                        Box::new(sup.instance.clone()),
                        "__type_call__".to_string(),
                    ));
                }
                // The chain ends at a built-in exception class, which has real
                // attributes in CPython but no class object here.
                // The class the `super()` was taken from is itself part of the
                // check: `class E(Exception)` has no class-level base at all.
                if is_builtin_exception_name(&sup.class.name)
                    || inherits_builtin_exception(&sup.class)
                    || reaches_builtin_exception
                {
                    if name == "__init__" {
                        return Ok(Value::BoundBuiltin(
                            Box::new(sup.instance.clone()),
                            "__exception_init__".to_string(),
                        ));
                    }
                }
                // `super().__str__()` and `super().__repr__()` reach the
                // built-in base's own rendering, which is what
                // `TokenList.__repr__` needs from `list.__repr__`.
                if matches!(
                    name,
                    "__str__"
                        | "__repr__"
                        | "__len__"
                        | "__iter__"
                        | "__contains__"
                        | "__getitem__"
                        | "__setitem__"
                        | "__delitem__"
                ) {
                    if let Value::Instance(inst) = &sup.instance {
                        let base = inst.borrow().builtin.clone();
                        if let Some(base) = base {
                            if name == "__str__" {
                                return Ok(Value::BoundBuiltin(
                                    Box::new(base),
                                    "__base_str__".to_string(),
                                ));
                            }
                            if name == "__repr__" {
                                // `repr` of a `str` subclass is the quoted
                                // string, so the base value renders itself.
                                return Ok(Value::BoundBuiltin(
                                    Box::new(base),
                                    "__base_repr__".to_string(),
                                ));
                            }
                            if let Ok(found) = self.get_attr(&base, name) {
                                return Ok(found);
                            }
                        }
                    }
                }
                // `super().__new__(cls, ...)` in a subclass of a built-in
                // allocates an instance of `cls` carrying the base's initial
                // value, which is what `str.__new__(cls, "abc")` does.
                if name == "__new__" {
                    let target = match &sup.instance {
                        Value::Class(c) => Some(Rc::clone(c)),
                        _ => None,
                    };
                    if let Some(target) = target {
                        if builtin_base_of(&target).is_some() {
                            return Ok(Value::BoundBuiltin(
                                Box::new(Value::Class(target)),
                                "__builtin_base_new__".to_string(),
                            ));
                        }
                    }
                }
                // A subclass of a built-in that calls `super().__init__(...)`
                // reaches the base's own initializer, which re-seeds the value
                // the instance holds from the arguments.
                if name == "__init__" {
                    if let Value::Instance(inst) = &sup.instance {
                        if inst.borrow().builtin.is_some() {
                            return Ok(Value::BoundBuiltin(
                                Box::new(sup.instance.clone()),
                                "__builtin_base_init__".to_string(),
                            ));
                        }
                    }
                }
                // `super().__init_subclass__(**kw)` walks off the end of the
                // user classes into `object.__init_subclass__`, which CPython
                // declares with no parameters, so any keyword is a `TypeError`
                // naming the class being created.
                if name == "__init_subclass__" {
                    return Ok(Value::BoundBuiltin(
                        Box::new(sup.instance.clone()),
                        "__object_init_subclass__".to_string(),
                    ));
                }
                Err(NyxError::attribute_error(format!(
                    "'super' object has no attribute '{}'",
                    name
                )))
            }
            Value::Dict(d) if d.borrow().contains(&Value::str("__nyx_module__")) => {
                // The dict is a snapshot taken when the module finished
                // loading, so a name the module's own functions later rebind
                // through `global` would be stale. The scope it stands for is
                // the authority, so the lookup asks it first.
                let key = Rc::as_ptr(d) as usize;
                let scope = self
                    .module_scopes
                    .get(&key)
                    // Only trust the entry when it belongs to this very dict;
                    // the stored `Rc` keeps other dicts out of this address.
                    .filter(|(owner, _)| Rc::ptr_eq(owner, d))
                    .map(|(_, env)| env.clone());
                if let Some(env) = scope {
                    if let Some(v) = env.0.borrow().vars.get(name) {
                        return Ok(v.clone());
                    }
                }
                let found = d.borrow().get(&Value::str(name));
                match found {
                    Some(v) => Ok(v),
                    None => Err(NyxError::attribute_error(format!(
                        "module has no attribute '{}'",
                        name
                    ))),
                }
            }
            // Class-level built-ins carry a few classmethods, notably
            // `int.from_bytes`. They resolve to a bound built-in whose name
            // encodes the receiver so `call_builtin` can dispatch on it.
            // A built-in type object carries the class metadata CPython exposes.
            Value::Builtin(b) if is_builtin_type_name(b.name) && name == "__name__" => {
                Ok(Value::str(b.name))
            }
            // `object` defines the attribute primitives every class delegates
            // up to, which is how a user `__setattr__` writes without
            // recursing into itself.
            Value::Builtin(b)
                if b.name == "object"
                    && matches!(name, "__setattr__" | "__delattr__" | "__getattribute__") =>
            {
                Ok(Value::BoundMethod(
                    Box::new(value.clone()),
                    name.to_string(),
                ))
            }
            Value::Builtin(b) => match (b.name, name) {
                // An exception class is a built-in rather than a `Class`, so its
                // dunder metadata comes from the name tables instead of a class
                // body. `__bases__` reports the ancestors as class objects,
                // which is what a subclass walk needs.
                (n, "__name__") if crate::value::BUILTIN_EXCEPTIONS.contains(&n) => {
                    Ok(Value::str(n))
                }
                (n, "__qualname__") if crate::value::BUILTIN_EXCEPTIONS.contains(&n) => {
                    Ok(Value::str(n))
                }
                (n, "__module__") if crate::value::BUILTIN_EXCEPTIONS.contains(&n) => {
                    Ok(Value::str("builtins"))
                }
                (n, "__bases__") if crate::value::BUILTIN_EXCEPTIONS.contains(&n) => {
                    let mut bases = Vec::new();
                    let mut current = n;
                    while let Some(parent) = builtin_exception_base(current) {
                        bases.push(Value::Class(builtin_exception_class(parent)));
                        current = parent;
                    }
                    Ok(Value::tuple(bases))
                }
                // An explicit `ValueError.__init__(self, msg)` is how a
                // subclass reaches the built-in constructor without `super`,
                // so the class object has to offer one.
                (n, "__init__") if crate::value::BUILTIN_EXCEPTIONS.contains(&n) => {
                    Ok(crate::builtins::builtin("__exception_init__"))
                }
                (n, "__mro__") if crate::value::BUILTIN_EXCEPTIONS.contains(&n) => {
                    let mut chain = vec![Value::Class(builtin_exception_class(n))];
                    let mut current = n;
                    while let Some(parent) = builtin_exception_base(current) {
                        chain.push(Value::Class(builtin_exception_class(parent)));
                        current = parent;
                    }
                    Ok(Value::tuple(chain))
                }
                // A built-in exception class reports the `BaseException`
                // reduce protocol, so `ValueError.__reduce__` and
                // `ValueError.__setstate__` are the descriptors CPython has.
                (n, m) if crate::value::BUILTIN_EXCEPTIONS.contains(&n)
                    && matches!(
                        m,
                        "__reduce__" | "__reduce_ex__" | "__getstate__" | "__setstate__"
                    ) =>
                {
                    let owner = if n == "BaseException" || n == "Exception" {
                        n
                    } else {
                        "BaseException"
                    };
                    Ok(Value::BoundBuiltin(
                        Box::new(value.clone()),
                        format!("{}.{}", owner, m),
                    ))
                }
                ("int", "from_bytes") => Ok(Value::BoundBuiltin(
                    Box::new(value.clone()),
                    "int.from_bytes".to_string(),
                )),
                // `str.maketrans` and `bytes.maketrans` build a translation
                // table, so they are classmethods rather than instance methods.
                ("str", "maketrans")
                | ("bytes", "maketrans")
                | ("bytearray", "maketrans") => Ok(Value::BoundBuiltin(
                    Box::new(value.clone()),
                    format!("{}.maketrans", b.name),
                )),
                // `bytes.fromhex` and `bytearray.fromhex` are the same parser;
                // only the constructor of the result differs.
                ("bytes", "fromhex") | ("bytearray", "fromhex") => Ok(Value::BoundBuiltin(
                    Box::new(value.clone()),
                    format!("{}.fromhex", b.name),
                )),
                ("object", "__new__") => Ok(Value::BoundBuiltin(
                    Box::new(value.clone()),
                    "__object_new__".to_string(),
                )),
                // A metaclass commonly calls `type.__new__(mcls, ...)` directly
                // rather than through `super()`, which is the documented way to
                // build a class from a metaclass.
                ("type", "__new__") => Ok(Value::BoundBuiltin(
                    Box::new(value.clone()),
                    "__type_new__".to_string(),
                )),
                ("type", "__call__") => Ok(Value::BoundBuiltin(
                    Box::new(value.clone()),
                    "__type_call__".to_string(),
                )),
                // `dict.fromkeys(seq, value)` is a classmethod.
                ("dict", "fromkeys") => Ok(Value::BoundBuiltin(
                    Box::new(value.clone()),
                    "dict.fromkeys".to_string(),
                )),
                // The unbound string methods: `str.join(sep, seq)` calls the
                // method with the separator as its receiver.
                ("str", m) if builtins::has_method(&Value::str(""), m) => Ok(Value::BoundBuiltin(
                    Box::new(value.clone()),
                    format!("str.{}", m),
                )),
                // `str.__new__(cls, value)` builds the base value directly, and
                // any other built-in type object allocates through the same
                // path a subclass of it would use.
                (t, "__new__") if is_builtin_type_name(t) => Ok(Value::BoundBuiltin(
                    Box::new(Value::BuiltinType(Rc::from(t))),
                    "__builtin_base_new__".to_string(),
                )),
                // A built-in type's linearisation, which
                // `email.contentmanager` walks to find a content handler.
                (t, "__mro__") if is_builtin_type_name(t) => {
                    Ok(Value::tuple(crate::value::builtin_type_mro(t)))
                }
                ("type", "__mro__") => Ok(Value::tuple(crate::value::builtin_type_mro("type"))),
                ("type", "mro") => Ok(Value::BoundBuiltin(
                    Box::new(Value::BuiltinType(Rc::from("type"))),
                    "__builtin_type_mro__".to_string(),
                )),
                (t, "mro") if is_builtin_type_name(t) => Ok(Value::BoundBuiltin(
                    Box::new(Value::BuiltinType(Rc::from(t))),
                    "__builtin_type_mro__".to_string(),
                )),
                // The unbound built-in methods, so `list.copy(seq)` and
                // `dict.get(mapping, key)` reach the same implementation the
                // bound form does. CPython exposes them as method descriptors
                // on the type object.
                (t, m) if builtins::unbound_method(&format!("{}.{}", t, m)).is_some() => {
                    Ok(Value::BoundBuiltin(
                        Box::new(value.clone()),
                        format!("{}.{}", t, m),
                    ))
                }
                // A type object reports a different message from an instance.
                _ => Err(NyxError::attribute_error(format!(
                    "type object '{}' has no attribute '{}'",
                    b.name, name
                ))),
            },
            // `numerator`, `denominator`, `real` and `imag` are read-only
            // attributes on numbers, not methods, so they must resolve to
            // values instead of falling through to the bound-method branch.
            // `fromkeys` is a classmethod, so it reads the same from an
            // instance as from the class, matching CPython.
            Value::Dict(_) if name == "fromkeys" => Ok(Value::BoundBuiltin(
                Box::new(value.clone()),
                "dict.fromkeys".to_string(),
            )),
            Value::Complex(_, _) if matches!(name, "real" | "imag") => {
                Ok(builtins::complex_member(value, name)
                    .expect("complex_member covers real and imag"))
            }
            Value::Int(_) | Value::Big(_) | Value::Bool(_) | Value::Float(_)
            | Value::Complex(_, _)
                if matches!(name, "numerator" | "denominator" | "real" | "imag") =>
            {
                builtins::call_method(value, name, Vec::new(), Vec::new(), self)
            }
            // `range` bounds are attributes, not methods.
            Value::Range(start, stop, step) => match name {
                "start" => Ok(Value::Int(*start)),
                "stop" => Ok(Value::Int(*stop)),
                "step" => Ok(Value::Int(*step)),
                _ => Err(NyxError::attribute_error(format!(
                    "'range' object has no attribute '{}'",
                    name
                ))),
            },
            // A range beyond the machine word keeps every digit of its bounds.
            Value::WideRange(r) => match name {
                "start" => Ok(crate::value::int_value(r.start.clone())),
                "stop" => Ok(crate::value::int_value(r.stop.clone())),
                "step" => Ok(crate::value::int_value(r.step.clone())),
                _ => Err(NyxError::attribute_error(format!(
                    "'range' object has no attribute '{}'",
                    name
                ))),
            },
            // A bound method is a thin pair of a receiver and a function name,
            // so it reports `__self__` and `__func__` and delegates every other
            // attribute to the function it wraps. Without the delegation a
            // decorator that stored a marker on the function (`skip`,
            // `expectedFailure`) is invisible through `getattr(instance, name)`,
            // which is exactly what a test runner reads.
            Value::BoundMethod(recv, method_name) | Value::BoundMethodOf(recv, method_name, _) => {
                // `__func__` is the *unbound* function, so the receiver's
                // class is searched directly rather than through `get_attr`,
                // which would bind it again and never reach the function's own
                // attributes. Every other name delegates to that function.
                match name {
                    "__self__" => Ok(recv.as_ref().clone()),
                    "__name__" | "__qualname__" => Ok(Value::str(method_name)),
                    _ => {
                        let func = self.raw_member(recv, method_name).ok_or_else(|| {
                            NyxError::attribute_error(format!(
                                "'method' object has no attribute '{}'",
                                method_name
                            ))
                        })?;
                        if name == "__func__" {
                            return Ok(func);
                        }
                        self.get_attr(&func, name)
                    }
                }
            }
            _ => {
                if builtins::has_method(value, name) {
                    return Ok(Value::BoundMethod(
                        Box::new(value.clone()),
                        name.to_string(),
                    ));
                }
                Err(NyxError::attribute_error(format!(
                    "'{}' object has no attribute '{}'",
                    value.type_name(),
                    name
                )))
            }
        }
    }

    /// The attribute as stored, without binding a function to the receiver.
    ///
    /// A bound method delegates to the function it wraps, and the class holds
    /// that function unbound; going through `get_attr` would bind it again and
    /// never reach the function's own attributes.
    fn raw_member(&mut self, recv: &Value, name: &str) -> Option<Value> {
        match recv {
            Value::Instance(inst) => {
                let class = Rc::clone(&inst.borrow().class);
                self.class_lookup(&class, name)
            }
            Value::Class(class) => {
                let class = Rc::clone(class);
                self.class_lookup(&class, name)
            }
            _ => None,
        }
    }

    pub fn set_attr(&mut self, obj: &Value, name: &str, value: Value) -> Result<(), NyxError> {
        // A user-defined `__setattr__` wraps the whole assignment, data
        // descriptors included, so it runs first. `object` has none, which is
        // what stops the delegation below from recursing forever.
        if let Value::Instance(inst) = obj {
            let class = Rc::clone(&inst.borrow().class);
            // Fast path for plain classes: no `__setattr__` hook, no frozen
            // dataclass marker and no data descriptors, so the value lands
            // straight in the instance dict.
            if self.is_plain_class(&class) {
                let descriptor = matches!(
                    class.attrs.borrow().get(name),
                    Some(Value::Property(_)) | Some(Value::Instance(_))
                );
                if !descriptor {
                    inst.borrow_mut().set_attr(name, value);
                    return Ok(());
                }
            }
            if class.name != "object" {
                if let Some(hook) = self.class_lookup(&class, "__setattr__") {
                    let callable = self.bind_member(&class, obj, hook, "__setattr__")?;
                    self.call_value(&callable, vec![Value::str(name), value], Vec::new())?;
                    return Ok(());
                }
                // A frozen dataclass rejects assignment once decorated; its
                // generated `__init__` writes through `_dc_setattr` instead.
                let frozen = self.mro(&class).iter().any(|c| {
                    matches!(
                        c.attrs.borrow().get("__nyx_dataclass_frozen__"),
                        Some(Value::Bool(true))
                    )
                });
                if frozen {
                    return Err(crate::dataclasses::frozen_error(name));
                }
            }
        }
        self.set_attr_raw(obj, name, value)
    }

    /// The store `object.__setattr__` performs: data descriptors first, then
    /// the instance dict. It never dispatches to a user `__setattr__`, so it is
    /// the escape hatch a hook uses to avoid calling itself.
    pub fn set_attr_raw(&mut self, obj: &Value, name: &str, value: Value) -> Result<(), NyxError> {
        match obj {
            Value::Instance(inst) => {
                // A property with a setter takes over assignment; every other
                // attribute lands in the instance dict.
                let class = Rc::clone(&inst.borrow().class);
                // A user descriptor that defines `__set__` is a data
                // descriptor and receives the assignment before the instance
                // dict does, exactly like a `property`.
                if let Some(hook) = self.class_lookup(&class, name) {
                    if matches!(&hook, Value::Instance(_)) {
                        let desc_class = match &hook {
                            Value::Instance(d) => Rc::clone(&d.borrow().class),
                            _ => unreachable!(),
                        };
                        if let Some(setter) = self.class_lookup(&desc_class, "__set__") {
                            let callable =
                                self.bind_member(&desc_class, &hook, setter, "__set__")?;
                            self.call_value(
                                &callable,
                                vec![obj.clone(), value.clone()],
                                Vec::new(),
                            )?;
                            return Ok(());
                        }
                    }
                }
                if let Some(Value::Property(p)) = self.class_lookup(&class, name) {
                    return match &p.fset {
                        Some(setter) => {
                            self.call_value(setter, vec![obj.clone(), value], Vec::new())?;
                            Ok(())
                        }
                        None => Err(NyxError::attribute_error(format!(
                            "property '{}' of '{}' object has no setter",
                            name,
                            inst.borrow().class.name
                        ))),
                    };
                }
                // An instance with slots and no `__dict__` cannot take an
                // attribute that is not one of its slots.
                if !self.class_has_dict(&class)
                    && !self.class_slots(&class).iter().any(|s| s == name)
                {
                    return Err(NyxError::attribute_error(format!(
                        "'{}' object has no attribute '{}' and no __dict__ for setting new attributes",
                        class.name, name
                    )));
                }
                // A bare `object()` instance has no `__dict__`, so it cannot
                // take new attributes; CPython says so explicitly.
                if class.name == "object" {
                    return Err(NyxError::attribute_error(format!(
                        "'object' object has no attribute '{}' and no __dict__ for setting new attributes",
                        name
                    )));
                }
                inst.borrow_mut().set_attr(name, value);
                Ok(())
            }
            Value::Class(class) => {
                class.attrs.borrow_mut().insert(name.to_string(), value);
                Ok(())
            }
            Value::Function(f) => {
                f.attrs.borrow_mut().insert(name.to_string(), value);
                Ok(())
            }
            // A module is a dict here, so setting one of its attributes is the
            // same store as adding a key. CPython's `warnings.showwarning = f`
            // and the `sys.ps1`-style hooks rely on this, and the module's own
            // body has to see the new binding, so the scope behind the dict is
            // updated too.
            Value::Dict(d) => {
                d.borrow_mut().insert(Value::str(name), value.clone());
                let key = Rc::as_ptr(d) as usize;
                let scope = self
                    .module_scopes
                    .get(&key)
                    .filter(|(owner, _)| Rc::ptr_eq(owner, d))
                    .map(|(_, env)| env.clone());
                if let Some(env) = scope {
                    env.define(name, value);
                }
                Ok(())
            }
            _ => Err(NyxError::attribute_error(format!(
                "'{}' object has no attribute '{}'",
                obj.type_name(),
                name
            ))),
        }
    }

    /// Deletes an instance or class attribute, as `delattr` and `del obj.x` do.
    pub fn del_attr(&mut self, obj: &Value, name: &str) -> Result<(), NyxError> {
        match obj {
            Value::Instance(inst) => {
                let class = Rc::clone(&inst.borrow().class);
                // A user data descriptor's `__delete__` handles `del obj.x`
                // before the instance dict is touched.
                if let Some(hook) = self.class_lookup(&class, name) {
                    if let Value::Instance(d) = &hook {
                        let desc_class = Rc::clone(&d.borrow().class);
                        if let Some(deleter) = self.class_lookup(&desc_class, "__delete__") {
                            let callable =
                                self.bind_member(&desc_class, &hook, deleter, "__delete__")?;
                            self.call_value(&callable, vec![obj.clone()], Vec::new())?;
                            return Ok(());
                        }
                    }
                }
                if let Some(Value::Property(p)) = self.class_lookup(&class, name) {
                    return match &p.fdel {
                        Some(deleter) => {
                            self.call_value(deleter, vec![obj.clone()], Vec::new())?;
                            Ok(())
                        }
                        None => Err(NyxError::attribute_error(format!(
                            "property '{}' of '{}' object has no deleter",
                            name, class.name
                        ))),
                    };
                }
                if inst.borrow_mut().remove_attr(name).is_some() {
                    Ok(())
                } else {
                    Err(NyxError::attribute_error(format!(
                        "'{}' object has no attribute '{}'",
                        class.name, name
                    )))
                }
            }
            Value::Class(class) => {
                if class.attrs.borrow_mut().remove(name).is_some() {
                    Ok(())
                } else {
                    Err(NyxError::attribute_error(format!(
                        "type object '{}' has no attribute '{}'",
                        class.name, name
                    )))
                }
            }
            _ => Err(NyxError::attribute_error(format!(
                "'{}' object has no attribute '{}'",
                obj.type_name(),
                name
            ))),
        }
    }

    pub fn call_method(
        &mut self,
        recv: &Value,
        name: &str,
        args: Vec<Value>,
    ) -> Result<Value, NyxError> {
        if let Some(r) = self.builtin_iterator_method(recv, name) {
            return r;
        }
        match recv {
            // Exception groups answer `split`/`subgroup`/`derive`/`add_note`
            // from the runtime; they are not attributes of the instance.
            Value::Instance(inst) if inst.borrow().is_exception_group() => {
                builtins::call_method(recv, name, args, Vec::new(), self)
            }
            Value::Instance(_) => {
                let f = self.get_attr(recv, name)?;
                self.call_value(&f, args, Vec::new())
            }
            _ => builtins::call_method(recv, name, args, Vec::new(), self),
        }
    }
}
impl Interp {
    /// Whether a value can be used as a `with` manager for the named protocol
    /// method.
    ///
    /// Only an instance can answer today: a file object carries the protocol as
    /// generated class members, and a user class defines it itself, so both
    /// resolve through `class_lookup` or the instance dictionary. A built-in
    /// value such as a tuple or an `int` has no protocol, and probing it up front
    /// is what lets that be reported as CPython's `TypeError` before any part of
    /// the statement runs.
    fn supports_context_protocol(&mut self, value: &Value, name: &str) -> bool {
        match value {
            Value::Instance(inst) => {
                // Native runtime payloads (for example the `no_grad` guard)
                // answer protocol methods through the AI attribute hook rather
                // than through class members of a NYXO class body.
                if inst.borrow().native.is_some() {
                    return crate::ai::get_attr(value, name).is_ok();
                }
                let class = Rc::clone(&inst.borrow().class);
                self.class_lookup(&class, name).is_some() || inst.borrow().attrs.borrow().contains_name(name)
            }
            _ => false,
        }
    }

    /// Executes a `with` statement.
    ///
    /// Every manager is entered in order and exited in reverse order. `__exit__`
    /// receives the exception that escaped the body (or three `None`s), and a
    /// truthy result suppresses it. Contexts are remembered rather than
    /// re-evaluated, so `with open(x) as f` registers one manager per item.
    pub fn exec_with(
        &mut self,
        node: NodeId,
        items: &[nyx_frontend::ast::WithItem],
        body: &[Stmt],
        env: &Env,
    ) -> Result<Control, NyxError> {
        // On a resume, the managers were entered on the previous pass; re-enter
        // them from the recorded state instead of calling `__enter__` again.
        let resumed: Vec<Value> = self
            .gen_run
            .as_ref()
            .map(|r| {
                r.managers
                    .iter()
                    .filter(|(id, _)| *id == node)
                    .map(|(_, v)| v.clone())
                    .collect()
            })
            .unwrap_or_default();
        let mut entered: Vec<Value> = Vec::new();
        let mut failure: Option<NyxError> = None;
        let was_resumed = !resumed.is_empty();
        if was_resumed {
            entered = resumed;
        } else {
            for item in items {
                let ctx = match self.eval(&item.context, env) {
                    Ok(ctx) => ctx,
                    Err(e) => {
                        failure = Some(e);
                        break;
                    }
                };
                // CPython reports a missing protocol method as a `TypeError`
                // naming the method and the type, not as the `AttributeError` a
                // plain attribute read would raise, so `except TypeError`
                // catches it. `__exit__` is looked up first, and `__enter__`
                // only after it, which is the order the interpreter uses: a
                // manager that lacks `__exit__` never runs its entry side
                // effect, and a class that defines only `__exit__` is reported
                // as missing `__enter__`.
                if !self.supports_context_protocol(&ctx, "__exit__") {
                    failure = Some(NyxError::new(
                        "TypeError",
                        format!(
                            "'{}' object does not support the context manager protocol (missed __exit__ method)",
                            ctx.type_name()
                        ),
                    ));
                    break;
                }
                if !self.supports_context_protocol(&ctx, "__enter__") {
                    failure = Some(NyxError::new(
                        "TypeError",
                        format!(
                            "'{}' object does not support the context manager protocol (missed __enter__ method)",
                            ctx.type_name()
                        ),
                    ));
                    break;
                }
                match self.call_method(&ctx, "__enter__", Vec::new()) {
                    Ok(value) => {
                        entered.push(ctx);
                        if let Some(t) = &item.target {
                            if let Err(e) = self.assign(t, value, env) {
                                failure = Some(e);
                                break;
                            }
                        }
                    }
                    Err(e) => {
                        failure = Some(e);
                        break;
                    }
                }
            }
        }
        let mut result = match failure {
            Some(e) => Err(e),
            None => {
                // The managers are recorded in `gen_run` so that a `yield` in
                // the body leaves their `__exit__` owed; `exec_block` returns
                // `Suspend` and the exits below are deferred to close/throw.
                if self.gen_run.is_some() && !was_resumed {
                    for ctx in &entered {
                        self.gen_run
                            .as_mut()
                            .unwrap()
                            .managers
                            .push((node, ctx.clone()));
                    }
                }
                let r = self.exec_block_keyed((node, 0), body, env);
                if let Ok(Control::Suspend) = r {
                    return r;
                }
                if let Err(e) = &r {
                    if e.is_suspension() {
                        return r;
                    }
                }
                if self.gen_run.is_some() {
                    self.gen_run
                        .as_mut()
                        .unwrap()
                        .managers
                        .retain(|(id, _)| *id != node);
                }
                r
            }
        };
        for ctx in entered.into_iter().rev() {
            let exception = result.as_ref().err().cloned();
            self.exit_manager(&ctx, exception.as_ref(), &mut result)?;
        }
        result
    }

    /// Call `__exit__(type, value, traceback)` on one `with` manager.
    ///
    /// A truthy result suppresses the exception recorded in `result`; an
    /// exception raised by `__exit__` replaces it. `traceback` is always
    /// `None`, which is what CPython passes to `__exit__`.
    fn exit_manager(
        &mut self,
        ctx: &Value,
        exception: Option<&NyxError>,
        result: &mut Exec,
    ) -> Result<(), NyxError> {
        let (ty, value) = match exception {
            None => (Value::None, Value::None),
            Some(e) => match &e.instance {
                Some(Value::Instance(inst)) => {
                    let class = Value::Class(Rc::clone(&inst.borrow().class));
                    (class, Value::Instance(Rc::clone(inst)))
                }
                // An exception raised by the runtime itself has no instance, so
                // `__exit__` gets the class object for `issubclass` and a
                // string for the value.
                Some(other) => (exception_type_value(&e.class), other.clone()),
                None => (exception_type_value(&e.class), Value::str(&e.message)),
            },
        };
        match self.call_method(ctx, "__exit__", vec![ty, value, Value::None]) {
            Ok(suppressed) => {
                if result.is_err() && suppressed.is_truthy() {
                    *result = Ok(Control::Normal);
                }
            }
            Err(exit_error) => {
                if result.is_err() {
                    *result = Err(exit_error);
                }
            }
        }
        Ok(())
    }

    /// Executes a statement decorator (`DecoratedStmt`).
    ///
    /// Two classes exist, and which one applies is a property of the *resolved*
    /// decorator object, not of its spelling (docs/resolution/decorator-semantics.md
    /// rule D3):
    ///
    /// * **execution** lowers to `with D: S`, so `__enter__`/`__exit__` bracket
    ///   the dynamic extent of `S`;
    /// * **value** lowers to `T = D(rhs)`, so the decorator transforms the value
    ///   being assigned.
    ///
    /// `def`/`class`/`async def` targets keep plain Python decorator semantics
    /// (rule D1) and never reach this function.
    pub fn exec_decorated(
        &mut self,
        node: NodeId,
        d: &nyx_frontend::ast::DecoratedStmt,
        env: &Env,
    ) -> Result<Control, NyxError> {
        // The decorator expression is evaluated once, before the statement runs,
        // whichever class it turns out to be (rule D4).
        let deco = self.eval(&d.decorator, env)?;
        // A shadowed name is NYX1004: the extended form is reserved to the
        // built-in directives, and `with <name>: <stmt>` is the spelling that
        // still works for a user object (rule D5).
        let directive = self.directive_kind(&d.decorator, &deco)?;
        match directive {
            DirectiveKind::Execution => {
                // Placement is validated after parsing (rule D6), so the
                // diagnostic can name the directive and the unsupported target.
                if let Some(code) = execution_placement_error(&d.stmt.kind) {
                    let (message, help) = match code {
                        "NYX1007" => (
                            "`@display` cannot decorate this statement",
                            "move it out of the decorated block, or use `with display:`",
                        ),
                        "NYX1006" => (
                            "`@display` is an execution directive and needs a statement that runs",
                            "assign first and wrap the statements that use the value",
                        ),
                        _ => (
                            "`@display` cannot decorate this statement",
                            "use `with display:` inside `async def` instead",
                        ),
                    };
                    return Err(directive_error(code, message, help));
                }
                let items = [nyx_frontend::ast::WithItem {
                    context: d.decorator.clone(),
                    target: None,
                }];
                // Reuse the `with` engine so enter/exit ordering, exception
                // suppression and generator suspension behave identically.
                self.exec_with_items(node, &items, std::slice::from_ref(&d.stmt), env, &deco)
            }
            DirectiveKind::Value => self.exec_value_directive(d, &deco, env),
        }
    }

    /// Which statement class a resolved decorator declares.
    ///
    /// Identity, not spelling, decides: a program that binds its own `display`
    /// gets `NYX1004` instead of the built-in behaviour, so no directive's
    /// runtime semantics are produced by a compiler rewrite (rule D5).
    fn directive_kind(
        &mut self,
        source: &Expr,
        resolved: &Value,
    ) -> Result<DirectiveKind, NyxError> {
        let name = match &source.kind {
            ExprKind::Name(n) => n.as_str(),
            _ => {
                return Err(directive_error(
                    "NYX1004",
                    "a statement decorator must be a built-in directive name",
                    "write `with <name>: <statement>` for an expression decorator",
                ))
            }
        };
        let expected = match name {
            "display" => DirectiveKind::Execution,
            "database" => DirectiveKind::Value,
            _ => {
                return Err(directive_error(
                    "NYX1004",
                    &format!(
                        "`{}` is not a statement directive; only `@display` and \
                         `@database` have a statement form",
                        name
                    ),
                    "write `with <name>: <statement>` instead",
                ))
            }
        };
        // The built-in directive objects are single shared instances, so a user
        // rebinding the name cannot masquerade as one.
        if !self.is_builtin_directive(name, resolved) {
            return Err(directive_error(
                "NYX1004",
                &format!(
                    "`{}` was rebound, so `@{}` no longer names the built-in directive",
                    name, name
                ),
                &format!("write `with {}: <statement>` to use your own object", name),
            ));
        }
        Ok(expected)
    }

    /// True when `v` is the shared built-in object for directive `name`.
    fn is_builtin_directive(&self, name: &str, v: &Value) -> bool {
        match v {
            Value::Instance(inst) => {
                let inst = inst.borrow();
                if inst.class.name != name {
                    return false;
                }
                // The module-level singleton is the only instance whose body
                // marker matches its class, so a user subclass is rejected.
                matches!(inst.builtin.as_ref(), Some(Value::Str(tag)) if &**tag == name)
            }
            _ => false,
        }
    }

    /// Executes a value-class directive: `T = D(RHS)` (rule D3).
    fn exec_value_directive(
        &mut self,
        d: &nyx_frontend::ast::DecoratedStmt,
        deco: &Value,
        env: &Env,
    ) -> Result<Control, NyxError> {
        match &d.stmt.kind {
            StmtKind::Assign { targets, value } => {
                // Annotated and augmented assignments are NYX1003; chained or
                // multiple targets are NYX1008 (shape is checked first, so
                // `@display a, b = f()` reports NYX1008 rather than NYX1006).
                if targets.len() != 1 {
                    return Err(directive_error(
                        "NYX1008",
                        "a value directive needs a single assignment target",
                        "split the assignment into one statement per target",
                    ));
                }
                let target = &targets[0];
                // The RHS is evaluated once, then transformed, then assigned, so
                // a failing transform leaves the target untouched.
                let raw = self.eval(value, env)?;
                let transformed = self.call_value(deco, vec![raw], Vec::new())?;
                self.assign(target, transformed, env)?;
                Ok(Control::Normal)
            }
            StmtKind::AnnAssign { .. } | StmtKind::AugAssign { .. } => Err(directive_error(
                "NYX1003",
                "a value directive requires a plain single-target assignment",
                "write `db = database(connect(...))` instead",
            )),
            _ => Err(directive_error(
                "NYX1006",
                "`@database` is a value directive and needs an assignment",
                "write `db = database(connect(...))`",
            )),
        }
    }

    /// The `with` engine, taking the already-evaluated manager for the first
    /// item so a directive is not evaluated twice.
    fn exec_with_items(
        &mut self,
        node: NodeId,
        items: &[nyx_frontend::ast::WithItem],
        body: &[Stmt],
        env: &Env,
        first: &Value,
    ) -> Result<Control, NyxError> {
        let mut entered: Vec<Value> = Vec::new();
        let mut failure: Option<NyxError> = None;
        for (index, item) in items.iter().enumerate() {
            let ctx = if index == 0 {
                first.clone()
            } else {
                match self.eval(&item.context, env) {
                    Ok(ctx) => ctx,
                    Err(e) => {
                        failure = Some(e);
                        break;
                    }
                }
            };
            match self.call_method(&ctx, "__enter__", Vec::new()) {
                Ok(value) => {
                    entered.push(ctx);
                    if let Some(t) = &item.target {
                        if let Err(e) = self.assign(t, value, env) {
                            failure = Some(e);
                            break;
                        }
                    }
                }
                Err(e) => {
                    failure = Some(e);
                    break;
                }
            }
        }
        let mut result = match failure {
            Some(e) => Err(e),
            None => {
                let r = self.exec_block_keyed((node, 0), body, env);
                if let Ok(Control::Suspend) = r {
                    return r;
                }
                if let Err(e) = &r {
                    if e.is_suspension() {
                        return r;
                    }
                }
                r
            }
        };
        for ctx in entered.into_iter().rev() {
            let exception = result.as_ref().err().cloned();
            self.exit_manager(&ctx, exception.as_ref(), &mut result)?;
        }
        result
    }

    pub fn iter_values(&mut self, v: &Value) -> Result<Vec<Value>, NyxError> {
        match v {
            // A generator is drained by resuming it; `for`, `list()`, `sum()`,
            // `sorted()` and unpacking all come through here.
            Value::Generator(g) => {
                let g = Rc::clone(g);
                let mut out = Vec::new();
                while let Some(item) = self.resume_generator(&g, Send::Next)? {
                    out.push(item);
                    if out.len() > 50_000_000 {
                        return Err(NyxError::runtime_error(
                            "iterator is too large to materialise",
                        ));
                    }
                    self.steps += 1;
                    if self.steps > self.step_limit {
                        return Err(NyxError::runtime_error(
                            "step limit exceeded; possible infinite loop",
                        ));
                    }
                }
                Ok(out)
            }
            Value::List(items) => Ok(items.borrow().clone()),
            Value::Tuple(items) => Ok(items.as_ref().clone()),
            Value::Set(items) => Ok(items.borrow().to_vec()),
            Value::FrozenSet(items) => Ok((**items).clone()),
            Value::Dict(d) => Ok(d.borrow().entries.iter().map(|(k, _)| k.clone()).collect()),
            Value::DictView(d, kind) => {
                let d = d.borrow();
                Ok(d.entries
                    .iter()
                    .map(|(k, v)| match kind {
                        DictViewKind::Keys => k.clone(),
                        DictViewKind::Values => v.clone(),
                        DictViewKind::Items => Value::tuple(vec![k.clone(), v.clone()]),
                    })
                    .collect())
            }
            Value::Range(start, stop, step) => {
                let n = range_len(*start, *stop, *step);
                if n > 50_000_000 {
                    return Err(NyxError::runtime_error("range is too large to materialise"));
                }
                let mut out = Vec::with_capacity(n as usize);
                let mut cur = *start;
                if *step > 0 {
                    while cur < *stop {
                        out.push(Value::Int(cur));
                        cur += *step;
                    }
                } else if *step < 0 {
                    while cur > *stop {
                        out.push(Value::Int(cur));
                        cur += *step;
                    }
                }
                Ok(out)
            }
            // A range beyond the machine word is walked at arbitrary
            // precision; only the materialised buffer is bounded.
            Value::WideRange(r) => {
                let n = r.length();
                if n > BigInt::from(50_000_000) {
                    return Err(NyxError::runtime_error("range is too large to materialise"));
                }
                let mut out = Vec::with_capacity(n.to_usize().unwrap_or(0));
                let mut cur = r.start.clone();
                if r.step > BigInt::zero() {
                    while cur < r.stop {
                        out.push(crate::value::int_value(cur.clone()));
                        cur += &r.step;
                    }
                } else if r.step < BigInt::zero() {
                    while cur > r.stop {
                        out.push(crate::value::int_value(cur.clone()));
                        cur += &r.step;
                    }
                }
                Ok(out)
            }
            Value::Str(s) => Ok(s.chars().map(|c| Value::str(&c.to_string())).collect()),
            Value::Bytes(b) => Ok(b.iter().map(|&x| Value::Int(x as i64)).collect()),
            Value::ByteArray(b) => Ok(b
                .borrow()
                .iter()
                .map(|&x| Value::Int(x as i64))
                .collect()),
            // A metaclass can make a class iterable, which is how `enum.Enum`
            // yields its members. The lookup starts at the metaclass because
            // the class's own attributes are its members, not its protocol.
            Value::Class(class) => {
                let meta = class.metaclass.borrow().clone();
                let owner = match meta {
                    // A metaclass is recorded as a `Value`, since it may be a
                    // class or a built-in.
                    Some(Value::Class(m)) => m,
                    _ => {
                        return Err(NyxError::type_error(format!(
                            "'{}' object is not iterable",
                            class.name
                        )))
                    }
                };
                let Some(hook) = self.class_lookup(&owner, "__iter__") else {
                    return Err(NyxError::type_error(format!(
                        "'{}' object is not iterable",
                        class.name
                    )));
                };
                let callable = self.bind_member(&owner, v, hook, "__iter__")?;
                let iterator = self.call_value(&callable, Vec::new(), Vec::new())?;
                self.iter_values(&iterator)
            }
            // A class that defines `__iter__` but no `__next__` is not an
            // iterator itself, so `for`/`list()`/unpacking ask `__iter__` for
            // the iterator first. This keeps iterables that return a separate
            // iterator object working.
            Value::Instance(_)
                if self.get_attr(v, "__next__").is_err()
                    && self.get_attr(v, "__iter__").is_ok() =>
            {
                let method = self.get_attr(v, "__iter__")?;
                let iterator = self.call_value(&method, Vec::new(), Vec::new())?;
                if is_identical(&iterator, v) {
                    return Err(NyxError::type_error(format!(
                        "'{}' object is not iterable",
                        v.type_name()
                    )));
                }
                self.iter_values(&iterator)
            }
            // A user object that implements the iterator protocol is drained
            // here: `__iter__` first (when present) and then `__next__` until
            // it raises `StopIteration`.
            Value::Instance(_) => {
                let mut cursor = v.clone();
                if self.get_attr(&cursor, "__iter__").is_ok() {
                    let method = self.get_attr(&cursor, "__iter__")?;
                    cursor = self.call_value(&method, Vec::new(), Vec::new())?;
                }
                if self.get_attr(&cursor, "__next__").is_err() {
                    // CPython's fallback for objects that only define
                    // `__getitem__`: call it with 0, 1, 2, ... until it raises
                    // `IndexError`. This is how `list(v)` works for a class
                    // that behaves like a sequence.
                    let Ok(getitem) = self.get_attr(&cursor, "__getitem__") else {
                        return Err(NyxError::type_error(format!(
                            "'{}' object is not iterable",
                            v.type_name()
                        )));
                    };
                    let mut out: Vec<Value> = Vec::new();
                    let mut index: i64 = 0;
                    loop {
                        match self.call_value(&getitem, vec![Value::Int(index)], Vec::new()) {
                            Ok(item) => {
                                out.push(item);
                                if out.len() > 50_000_000 {
                                    return Err(NyxError::runtime_error(
                                        "iterator is too large to materialise",
                                    ));
                                }
                            }
                            Err(e) if e.class == "IndexError" => break,
                            Err(e) => return Err(e),
                        }
                        index += 1;
                        self.steps += 1;
                        if self.steps > self.step_limit {
                            return Err(NyxError::runtime_error(
                                "step limit exceeded; possible infinite loop",
                            ));
                        }
                    }
                    return Ok(out);
                }
                let mut out: Vec<Value> = Vec::new();
                loop {
                    let next = self.get_attr(&cursor, "__next__")?;
                    match self.call_value(&next, Vec::new(), Vec::new()) {
                        Ok(item) => {
                            out.push(item);
                            if out.len() > 50_000_000 {
                                return Err(NyxError::runtime_error(
                                    "iterator is too large to materialise",
                                ));
                            }
                        }
                        Err(e) if e.class == "StopIteration" => break,
                        Err(e) => return Err(e),
                    }
                    self.steps += 1;
                    if self.steps > self.step_limit {
                        return Err(NyxError::runtime_error(
                            "step limit exceeded; possible infinite loop",
                        ));
                    }
                }
                Ok(out)
            }
            _ => Err(NyxError::type_error(format!(
                "'{}' object is not iterable",
                v.type_name()
            ))),
        }
    }

    fn normalize_index(&mut self, index: &Value, len: usize) -> Result<usize, NyxError> {
        self.normalize_index_in(index, len, "list")
    }

    /// As `normalize_index`, but names the container in the error the way
    /// CPython does: tuples and strings get their own wording, bytes and
    /// ranges get a generic one.
    fn normalize_index_in(
        &mut self,
        index: &Value,
        len: usize,
        kind: &str,
    ) -> Result<usize, NyxError> {
        // CPython accepts anything with `__index__` here, which is how an
        // `IntEnum` member such as `calendar.Month.MARCH` subscripts a table.
        // A value beyond the indexing type's range is an `IndexError` that
        // names the failure, not a `TypeError`: the object *is* an integer, it
        // just cannot be an index.
        let raw = match index {
            Value::Int(i) => *i,
            Value::Bool(b) => *b as i64,
            Value::Big(_) => {
                return Err(NyxError::index_error(
                    "cannot fit 'int' into an index-sized integer".to_string(),
                ))
            }
            Value::Instance(_) => match index_of_value(self, index) {
                Some(n) => n,
                None => {
                    return Err(NyxError::type_error(format!(
                        "indices must be integers, not '{}'",
                        index.type_name()
                    )))
                }
            },
            _ => {
                return Err(NyxError::type_error(format!(
                    "indices must be integers, not '{}'",
                    index.type_name()
                )))
            }
        };
        let n = len as i64;
        let mut i = raw;
        if i < 0 {
            i += n;
        }
        if i < 0 || i >= n {
            return Err(NyxError::index_error(if kind.is_empty() {
                "index out of range".to_string()
            } else {
                format!("{} index out of range", kind)
            }));
        }
        Ok(i as usize)
    }

    pub fn index_get(&mut self, obj: &Value, index: &Value) -> Result<Value, NyxError> {
        // `s[slice(1, 3)]` is the same operation as `s[1:3]`, so a slice object
        // built by the program is unpacked and handled the same way.
        if let Value::Slice(lo, hi, st) = index {
            let as_value = |v: Option<i64>| v.map(Value::Int);
            return self.slice_value(obj, as_value(*lo), as_value(*hi), as_value(*st));
        }
        if let Value::Instance(_) = obj {
            if let Ok(method) = self.get_attr(obj, "__getitem__") {
                return self.call_value(&method, vec![index.clone()], Vec::new());
            }
        }
        // `Alias[int]` with several arguments is one subscript, not a chained
        // index, so `Alias[int, str]` reaches this branch as a tuple.
        if let Value::TypeAlias(_) = obj {
            let args = match index {
                Value::Tuple(items) => items.as_ref().clone(),
                other => vec![other.clone()],
            };
            return type_subscription(self, obj, args);
        }
        // Built-in type names are `Builtin` functions here (recorded
        // deviation), so `list[int]` and `dict[str, int]` are routed through the
        // subscript operator instead of reaching a type object.
        if let Value::Builtin(b) = obj {
            if is_builtin_type_name(b.name) {
                let args = match index {
                    Value::Tuple(items) => items.as_ref().clone(),
                    other => vec![other.clone()],
                };
                return Ok(self.builtin_type_subscript(b.name, args));
            }
        }
        // A subscripted alias is a `GenericAlias`, which CPython does not make
        // subscriptable either.
        if let Value::TypeAliasInstance(g) = obj {
            return Err(NyxError::type_error(format!(
                "'{}' object is not subscriptable",
                g.origin.repr()
            )));
        }
        match obj {
            Value::List(items) => {
                let items = items.borrow();
                let i = self.normalize_index(index, items.len())?;
                Ok(items[i].clone())
            }
            Value::Tuple(items) => {
                let i = self.normalize_index_in(index, items.len(), "tuple")?;
                Ok(items[i].clone())
            }
            Value::Str(s) => {
                let chars: Vec<char> = s.chars().collect();
                let i = self.normalize_index_in(index, chars.len(), "string")?;
                Ok(Value::str(&chars[i].to_string()))
            }
            Value::Bytes(b) => {
                // CPython says plain `index out of range` for bytes.
                let i = self.normalize_index_in(index, b.len(), "")?;
                Ok(Value::Int(b[i] as i64))
            }
            Value::ByteArray(b) => {
                let b = b.borrow();
                let i = self.normalize_index_in(index, b.len(), "bytearray")?;
                Ok(Value::Int(b[i] as i64))
            }
            // `range(0, 10, 2)[3]` indexes the sequence without building it.
            Value::Range(start, stop, step) => {
                let len = range_len(*start, *stop, *step);
                let index = match index {
                    Value::Bool(b) => *b as i64,
                    Value::Int(i) => *i,
                    Value::Big(_) => {
                        return Err(NyxError::index_error(
                            "range object index out of range",
                        ))
                    }
                    other => {
                        return Err(NyxError::type_error(format!(
                            "range indices must be integers, not '{}'",
                            other.type_name()
                        )))
                    }
                };
                let idx = if index < 0 { index + len } else { index };
                if idx < 0 || idx >= len {
                    return Err(NyxError::index_error("range object index out of range"));
                }
                Ok(Value::Int(*start + idx * *step))
            }
            Value::WideRange(r) => {
                let len = r.length();
                let index = match index {
                    Value::Bool(b) => BigInt::from(*b as i64),
                    Value::Int(i) => BigInt::from(*i),
                    Value::Big(b) => b.clone(),
                    other => {
                        return Err(NyxError::type_error(format!(
                            "range indices must be integers, not '{}'",
                            other.type_name()
                        )))
                    }
                };
                let idx = if index < BigInt::zero() {
                    index + &len
                } else {
                    index
                };
                if idx < BigInt::zero() || idx >= len {
                    return Err(NyxError::index_error("range object index out of range"));
                }
                Ok(crate::value::int_value(r.start.clone() + idx * &r.step))
            }
            Value::Dict(d) => {
                // The scalar index answers plain int/str/bytes keys without
                // copying the table. Anything else falls back to the snapshot
                // scan so a user `__eq__` can run with no borrow held.
                let lookup = d.borrow_mut().lookup_builtin(index);
                match lookup {
                    IndexLookup::Found(pos) => {
                        return Ok(d.borrow().entries[pos].1.clone());
                    }
                    IndexLookup::Absent => {}
                    IndexLookup::Fallback => {
                        let entries = d.borrow().entries.clone();
                        for (k, v) in entries {
                            if self.keys_equal(&k, index) {
                                return Ok(v.clone());
                            }
                        }
                    }
                }
                Err(NyxError::key_error_with(
                    index.clone(),
                    builtins::repr_value(self, index)?,
                ))
            }
            // A metaclass `__getitem__` makes a class subscriptable, which is
            // how `Color["RED"]` looks a member up by name.
            Value::Class(class) => {
                // A metaclass `__getitem__` takes precedence; without one,
                // `Generic[T]` reaches the class's own `__class_getitem__`,
                // which runs with the class as the subject rather than as a
                // bound method of an instance.
                let meta = match class.metaclass.borrow().clone() {
                    Some(Value::Class(meta)) => Some(meta),
                    _ => None,
                };
                let hook = match &meta {
                    Some(meta) => self.class_lookup(meta, "__getitem__"),
                    None => None,
                };
                let hook = match hook {
                    Some(hook) => hook,
                    None => match self.class_lookup(class, "__class_getitem__") {
                        Some(hook) => {
                            let callable =
                                self.bind_member(class, obj, hook, "__class_getitem__")?;
                            return self.call_value(&callable, vec![index.clone()], Vec::new());
                        }
                        // Neither hook exists, so the class is not subscriptable
                        // and CPython names it in the same message.
                        None => {
                            return Err(NyxError::type_error(format!(
                                "'{}' object is not subscriptable",
                                class.name
                            )));
                        }
                    },
                };
                let owner = meta.as_ref().unwrap_or(class);
                let callable = self.bind_member(owner, obj, hook, "__getitem__")?;
                self.call_value(&callable, vec![index.clone()], Vec::new())
            }
            _ => Err(NyxError::type_error(format!(
                "'{}' object is not subscriptable",
                obj.qualname_or_type_name()
            ))),
        }
    }

    pub fn index_set(&mut self, obj: &Value, index: &Value, value: Value) -> Result<(), NyxError> {
        if let Value::Instance(_) = obj {
            if let Ok(method) = self.get_attr(obj, "__setitem__") {
                self.call_value(&method, vec![index.clone(), value], Vec::new())?;
                return Ok(());
            }
        }
        match obj {
            Value::List(items) => {
                let len = items.borrow().len();
                let i = self.normalize_index(index, len)?;
                items.borrow_mut()[i] = value;
                Ok(())
            }
            Value::Dict(d) => {
                let mut d = d.borrow_mut();
                let found = self.dict_lookup_indexed(&mut d, index)?;
                match found {
                    Some(pos) => d.entries[pos].1 = value,
                    None => d.push_entry(index.clone(), value),
                }
                Ok(())
            }
            // A bytearray assigns a byte, or a byte-like value over a slice.
            Value::ByteArray(b) => {
                let mut buf = b.borrow_mut();
                match index {
                    Value::Slice(..) => {
                        let slice = self.slice_bounds_tuple(&mut buf, index)?;
                        drop(buf);
                        self.bytearray_slice_set(b, slice, value)
                    }
                    _ => {
                        let i = self.normalize_index_in(index, buf.len(), "bytearray")?;
                        buf[i] = self.want_byte(&value)?;
                        Ok(())
                    }
                }
            }
            _ => Err(NyxError::type_error(format!(
                "'{}' object does not support item assignment",
                obj.type_name()
            ))),
        }
    }

    /// The byte an assignment into a bytearray must be, refusing everything
    /// CPython refuses with a `TypeError`.
    fn want_byte(&mut self, value: &Value) -> Result<u8, NyxError> {
        let n = crate::interp::as_int(value)?;
        if (0..=255).contains(&n) {
            Ok(n as u8)
        } else {
            Err(NyxError::value_error("byte must be in range(0, 256)"))
        }
    }

    /// `(lo, hi, step)` for a slice index over `buf`, in CPython's adjusted
    /// form, so the slice-assignment paths share it.
    fn slice_bounds_tuple(
        &mut self,
        buf: &mut Vec<u8>,
        index: &Value,
    ) -> Result<(i64, i64, i64), NyxError> {
        let (lower, upper, step) = match index {
            Value::Slice(a, b, c) => (
                a.map(|v| Value::Int(v)),
                b.map(|v| Value::Int(v)),
                c.map(|v| Value::Int(v)),
            ),
            _ => (None, None, None),
        };
        let n = buf.len() as i64;
        self.slice_bounds(n, &lower, &upper, &step)
    }

    /// Assign a byte-like value to a bytearray slice, matching CPython's
    /// contiguous and extended-slice rules.
    fn bytearray_slice_set(
        &mut self,
        b: &Rc<RefCell<Vec<u8>>>,
        (lo, hi, step): (i64, i64, i64),
        value: Value,
    ) -> Result<(), NyxError> {
        let mut replacement: Vec<u8> = Vec::new();
        match &value {
            Value::Bytes(x) => replacement.extend_from_slice(x),
            Value::ByteArray(x) => replacement.extend_from_slice(&x.borrow()),
            other => {
                for item in self.iter_values(other)? {
                    replacement.push(self.want_byte(&item)?);
                }
            }
        }
        let mut buf = b.borrow_mut();
        let n = buf.len() as i64;
        // A step of one replaces the whole span; a larger step requires an
        // exact-length value and writes each target in place.
        if step == 1 {
            let start = hi.min(lo);
            buf.splice(start as usize..hi as usize, replacement);
            return Ok(());
        }
        let indices: Vec<usize> = if step > 0 {
            let mut out = Vec::new();
            let mut i = lo;
            while i < hi && i < n {
                out.push(i as usize);
                i += step;
            }
            out
        } else {
            let mut out = Vec::new();
            let mut i = lo;
            while i > hi && i >= 0 {
                out.push(i as usize);
                i += step;
            }
            out
        };
        if indices.len() != replacement.len() {
            return Err(NyxError::value_error(format!(
                "attempt to assign bytes of size {} to extended slice of size {}",
                replacement.len(),
                indices.len()
            )));
        }
        for (index, byte) in indices.iter().zip(replacement.iter()) {
            buf[*index] = *byte;
        }
        Ok(())
    }

    pub fn slice_value(
        &mut self,
        obj: &Value,
        lower: Option<Value>,
        upper: Option<Value>,
        step: Option<Value>,
    ) -> Result<Value, NyxError> {
        // A user-defined `__getitem__` receives the slice as an object, so it has
        // to be given the chance before the built-in containers handle it.
        if let Value::Instance(_) = obj {
            if let Ok(method) = self.get_attr(obj, "__getitem__") {
                let as_int = |v: &Option<Value>| -> Option<i64> {
                    match v {
                        Some(Value::Int(i)) => Some(*i),
                        Some(Value::Bool(b)) => Some(*b as i64),
                        // `__getitem__` receives the slice CPython would build,
                        // which for an oversized bound is the saturated value.
                        Some(Value::Big(b)) => Some(if b.sign() == num_bigint::Sign::Minus {
                            i64::MIN
                        } else {
                            i64::MAX
                        }),
                        _ => None,
                    }
                };
                let slice = Value::Slice(as_int(&lower), as_int(&upper), as_int(&step));
                return self.call_value(&method, vec![slice], Vec::new());
            }
        }
        let step_raw = step.clone();
        let step = match step {
            Some(Value::Int(i)) => {
                if i == 0 {
                    return Err(NyxError::value_error("slice step cannot be zero"));
                }
                i
            }
            // A step too large for the machine word still selects one element,
            // because the clamp below and the stride only ever compare it with
            // the sequence length; saturating preserves that.
            Some(Value::Big(b)) => {
                if b.is_zero() {
                    return Err(NyxError::value_error("slice step cannot be zero"));
                }
                if b.sign() == num_bigint::Sign::Minus {
                    i64::MIN + 1
                } else {
                    i64::MAX
                }
            }
            Some(v) => {
                return Err(NyxError::type_error(format!(
                    "slice indices must be integers, not '{}'",
                    v.type_name()
                )))
            }
            None => 1,
        };
        let as_int = |v: &Value| -> Result<i64, NyxError> {
            match v {
                Value::Int(i) => Ok(*i),
                Value::Bool(b) => Ok(*b as i64),
                // A bound beyond the indexing range behaves exactly like the
                // largest (or smallest) bound, because it is clamped to the
                // sequence length anyway: `[1, 2, 3][2**70:3]` is empty and
                // `[1, 2, 3][-(2**70):]` is the whole list.
                Value::Big(b) => Ok(if b.sign() == num_bigint::Sign::Minus {
                    i64::MIN
                } else {
                    i64::MAX
                }),
                _ => Err(NyxError::type_error("slice indices must be integers")),
            }
        };
        // A range slice is rebuilt from its bounds, so it must be recognised
        // before the item buffer is built: a range longer than the machine word
        // has no buffer to build.
        if let Some(v) = self.slice_range(obj, &lower, &upper, &step_raw) {
            return Ok(v);
        }
        let (items, is_str, is_tuple, is_bytes) = match obj {
            Value::List(items) => (items.borrow().clone(), false, false, false),
            Value::Tuple(items) => (items.as_ref().clone(), false, true, false),
            Value::Str(s) => {
                let chars: Vec<Value> = s.chars().map(|c| Value::str(&c.to_string())).collect();
                (chars, true, false, false)
            }
            Value::Bytes(b) => {
                let bytes: Vec<Value> = b.iter().map(|&x| Value::Int(x as i64)).collect();
                (bytes, false, false, true)
            }
            // A bytearray slice is a bytearray, so it shares the byte path and
            // only the rebuilt type differs.
            Value::ByteArray(b) => {
                let bytes: Vec<Value> = b
                    .borrow()
                    .iter()
                    .map(|&x| Value::Int(x as i64))
                    .collect();
                (bytes, false, false, true)
            }
            // The items are only used for the length and the non-range path;
            // a range slice is rebuilt from its bounds below.
            Value::Range(a, b, st) => {
                let len = range_len(*a, *b, *st) as usize;
                (vec![Value::None; len], false, false, false)
            }
            _ => {
                return Err(NyxError::type_error(format!(
                    "'{}' object is not subscriptable",
                    obj.qualname_or_type_name()
                )))
            }
        };
        let seq: Vec<Value> = match obj {
            Value::Str(s) => s.chars().map(|c| Value::str(&c.to_string())).collect(),
            _ => items.clone(),
        };
        let n = seq.len() as i64;
        let lo_raw = match &lower {
            Some(v) => as_int(v)?,
            None => {
                if step > 0 {
                    0
                } else {
                    n - 1
                }
            }
        };
        let hi_raw = match &upper {
            Some(v) => as_int(v)?,
            None => {
                if step > 0 {
                    n
                } else {
                    -n - 1
                }
            }
        };
        let clamp = |mut i: i64, low: i64, high: i64| -> i64 {
            if i < 0 {
                i += n;
            }
            if i < low {
                i = low;
            }
            if i > high {
                i = high;
            }
            i
        };
        let mut out: Vec<Value> = Vec::new();
        if let Some(v) = self.slice_range(obj, &lower, &upper, &step_raw) {
            return Ok(v);
        }
        if step > 0 {
            let start = clamp(lo_raw, 0, n);
            let stop = clamp(hi_raw, 0, n);
            {
                let mut i = start;
                while i < stop {
                    out.push(seq[i as usize].clone());
                    i += step;
                }
            }
        } else {
            let mut start = if lo_raw < 0 { lo_raw + n } else { lo_raw };
            if start >= n {
                start = n - 1;
            }
            let mut stop = if hi_raw < 0 { hi_raw + n } else { hi_raw };
            if stop < -1 {
                stop = -1;
            }
            {
                let mut i = start;
                while i > stop {
                    if i >= 0 && i < n {
                        out.push(seq[i as usize].clone());
                    }
                    i += step;
                }
            }
        }
        if is_str {
            let joined: String = out.iter().map(|v| v.to_display()).collect();
            return Ok(Value::str(&joined));
        }
        if is_bytes {
            let bytes: Vec<u8> = out
                .iter()
                .map(|v| match v {
                    Value::Int(i) => *i as u8,
                    _ => 0,
                })
                .collect();
            return Ok(match obj {
                Value::ByteArray(_) => Value::bytearray(bytes),
                _ => Value::bytes(bytes),
            });
        }
        if is_tuple {
            return Ok(Value::tuple(out));
        }
        Ok(Value::list(out))
    }
    /// `range(a, b, s)[lo:hi:k]` as the equivalent range, or `None` when `obj`
    /// is not a range. A range slice never materialises its items.
    fn slice_range(
        &self,
        obj: &Value,
        lower: &Option<Value>,
        upper: &Option<Value>,
        step: &Option<Value>,
    ) -> Option<Value> {
        let r = crate::value::range_parts(obj)?;
        let len = r.length();
        let (lo, hi, stride) = self.wide_slice_bounds(&len, lower, upper, step).ok()?;
        // CPython maps the adjusted indices back through the original range:
        // `range(a, b, s)[i:j:k]` is `range(a + i*s, a + j*s, s*k)`, so
        // `range(10)[::2]` is `range(0, 10, 2)` and `range(10)[1:8:3]` is
        // `range(1, 8, 3)`. Items are never materialised, and the arithmetic is
        // exact past the machine word.
        let new_start = &r.start + lo * &r.step;
        let new_stop = &r.start + hi * &r.step;
        Some(crate::value::range_value(new_start, new_stop, r.step * stride))
    }

    /// Normalised `(start, stop, step)` for a slice over `n` items, at
    /// arbitrary precision, so a range longer than the machine word can be
    /// sliced without an overflow.
    fn wide_slice_bounds(
        &self,
        n: &BigInt,
        lower: &Option<Value>,
        upper: &Option<Value>,
        step: &Option<Value>,
    ) -> Result<(BigInt, BigInt, BigInt), NyxError> {
        let as_big = |v: &Value| -> Result<BigInt, NyxError> {
            match v {
                Value::Int(i) => Ok(BigInt::from(*i)),
                Value::Bool(b) => Ok(BigInt::from(*b as i64)),
                Value::Big(b) => Ok(b.clone()),
                // A bound beyond the range of the index type is clamped to the
                // sequence anyway, so its exact value does not matter here.
                _ => Err(NyxError::type_error("slice indices must be integers")),
            }
        };
        let zero = BigInt::zero();
        let one = BigInt::from(1);
        let step = match step {
            Some(v) => {
                let s = as_big(v)?;
                if s.is_zero() {
                    return Err(NyxError::value_error("slice step cannot be zero"));
                }
                s
            }
            None => one.clone(),
        };
        let clamp = |i: &BigInt, low: &BigInt, high: &BigInt| -> BigInt {
            let mut i = i.clone();
            if i.is_negative() {
                i += n;
            }
            if i < *low {
                i = low.clone();
            }
            if i > *high {
                i = high.clone();
            }
            i
        };
        let (lo_raw, hi_raw) = if step > zero {
            (
                match lower {
                    Some(v) => as_big(v)?,
                    None => zero.clone(),
                },
                match upper {
                    Some(v) => as_big(v)?,
                    None => n.clone(),
                },
            )
        } else {
            (
                match lower {
                    Some(v) => as_big(v)?,
                    None => n - &one,
                },
                match upper {
                    Some(v) => as_big(v)?,
                    None => -n - &one,
                },
            )
        };
        if step > zero {
            Ok((clamp(&lo_raw, &zero, n), clamp(&hi_raw, &zero, n), step))
        } else {
            // A negative step runs from the last index down to -1.
            let high = n - &one;
            let mut start = if lo_raw.is_negative() { lo_raw + n } else { lo_raw };
            if start > high {
                start = high.clone();
            }
            let mut stop = if hi_raw.is_negative() { hi_raw + n } else { hi_raw };
            if stop < -&one {
                stop = -one.clone();
            }
            Ok((start, stop, step))
        }
    }

    /// Normalised `(start, stop, step)` for a slice over a sequence of `n` items.
    fn slice_bounds(
        &self,
        n: i64,
        lower: &Option<Value>,
        upper: &Option<Value>,
        step: &Option<Value>,
    ) -> Result<(i64, i64, i64), NyxError> {
        let as_int = |v: &Value| -> Result<i64, NyxError> {
            match v {
                Value::Int(i) => Ok(*i),
                Value::Bool(b) => Ok(*b as i64),
                // Saturated the same way as in `index_get`.
                Value::Big(b) => Ok(if b.sign() == num_bigint::Sign::Minus {
                    i64::MIN
                } else {
                    i64::MAX
                }),
                _ => Err(NyxError::type_error("slice indices must be integers")),
            }
        };
        let step = match step {
            Some(v) => {
                let s = as_int(v)?;
                if s == 0 {
                    return Err(NyxError::value_error("slice step cannot be zero"));
                }
                s
            }
            None => 1,
        };
        let clamp = |mut i: i64, low: i64, high: i64| -> i64 {
            if i < 0 {
                i += n;
            }
            i.max(low).min(high)
        };
        let lo_raw = match lower {
            Some(v) => as_int(v)?,
            None => {
                if step > 0 {
                    0
                } else {
                    n - 1
                }
            }
        };
        let hi_raw = match upper {
            Some(v) => as_int(v)?,
            None => {
                if step > 0 {
                    n
                } else {
                    -n - 1
                }
            }
        };
        if step > 0 {
            Ok((clamp(lo_raw, 0, n), clamp(hi_raw, 0, n), step))
        } else {
            let mut start = if lo_raw < 0 { lo_raw + n } else { lo_raw };
            if start >= n {
                start = n - 1;
            }
            let mut stop = if hi_raw < 0 { hi_raw + n } else { hi_raw };
            if stop < -1 {
                stop = -1;
            }
            Ok((start, stop, step))
        }
    }

    /// Indices touched by a slice, in slice order.
    fn slice_targets(
        &self,
        n: usize,
        lower: &Option<Value>,
        upper: &Option<Value>,
        step: &Option<Value>,
    ) -> Result<Vec<usize>, NyxError> {
        let (start, stop, step) = self.slice_bounds(n as i64, lower, upper, step)?;
        let mut out = Vec::new();
        let mut i = start;
        if step > 0 {
            while i < stop {
                if i >= 0 && (i as usize) < n {
                    out.push(i as usize);
                }
                i += step;
            }
        } else {
            while i > stop {
                if i >= 0 && (i as usize) < n {
                    out.push(i as usize);
                }
                i += step;
            }
        }
        Ok(out)
    }

    /// `seq[a:b] = value` and `seq[a:b:c] = value` for lists.
    pub fn slice_assign(
        &mut self,
        obj: &Value,
        lower: Option<Value>,
        upper: Option<Value>,
        step: Option<Value>,
        value: Value,
    ) -> Result<(), NyxError> {
        let items = match obj {
            Value::List(items) => items,
            // A subclass of `list` stores its items in the value it holds, so
            // the slice writes through to that list.
            Value::Instance(inst) => match inst.borrow().builtin.clone() {
                Some(Value::List(items)) => {
                    let inner = Value::List(Rc::clone(&items));
                    return self.slice_assign(&inner, lower, upper, step, value);
                }
                _ => {
                    return Err(NyxError::type_error(format!(
                        "'{}' object does not support slice assignment",
                        obj.type_name()
                    )))
                }
            },
            // A bytearray slice takes a byte-like value and its own
            // contiguous/extended-slice rules rather than a list splice.
            Value::ByteArray(b) => {
                let (lo, hi, step_value) = {
                    let n = b.borrow().len() as i64;
                    self.slice_bounds(n, &lower, &upper, &step)?
                };
                return self.bytearray_slice_set(b, (lo, hi, step_value), value);
            }
            _ => {
                return Err(NyxError::type_error(format!(
                    "'{}' object does not support slice assignment",
                    obj.type_name()
                )))
            }
        };
        let n = items.borrow().len();
        let replacement = self.iter_values(&value)?;
        let (_, _, step_value) = self.slice_bounds(n as i64, &lower, &upper, &step)?;
        if step_value == 1 {
            let (start, stop, _) = self.slice_bounds(n as i64, &lower, &upper, &None)?;
            let start = start as usize;
            let stop = (stop as usize).max(start);
            items.borrow_mut().splice(start..stop, replacement);
            return Ok(());
        }
        let targets = self.slice_targets(n, &lower, &upper, &step)?;
        if targets.len() != replacement.len() {
            return Err(NyxError::value_error(format!(
                "attempt to assign sequence of size {} to extended slice of size {}",
                replacement.len(),
                targets.len()
            )));
        }
        let mut list = items.borrow_mut();
        for (index, new_value) in targets.iter().zip(replacement.into_iter()) {
            list[*index] = new_value;
        }
        Ok(())
    }

    /// `del seq[a:b]` and `del seq[a:b:c]` for lists.
    pub fn slice_delete(
        &mut self,
        obj: &Value,
        lower: Option<Value>,
        upper: Option<Value>,
        step: Option<Value>,
    ) -> Result<(), NyxError> {
        let items = match obj {
            Value::List(items) => items,
            // `del b[a:b:c]` removes bytes from the mutable buffer.
            Value::ByteArray(b) => {
                let (lo, hi, step_value) = {
                    let n = b.borrow().len() as i64;
                    self.slice_bounds(n, &lower, &upper, &step)?
                };
                let mut targets: Vec<usize> = Vec::new();
                {
                    let buf = b.borrow();
                    let n = buf.len() as i64;
                    let mut i = lo;
                    if step_value > 0 {
                        while i < hi && i < n {
                            targets.push(i as usize);
                            i += step_value;
                        }
                    } else {
                        while i > hi && i >= 0 {
                            targets.push(i as usize);
                            i += step_value;
                        }
                    }
                }
                targets.sort_unstable();
                let mut buf = b.borrow_mut();
                for index in targets.into_iter().rev() {
                    buf.remove(index);
                }
                return Ok(());
            }
            _ => {
                return Err(NyxError::type_error(format!(
                    "'{}' object does not support item deletion",
                    obj.type_name()
                )))
            }
        };
        let n = items.borrow().len();
        let mut targets = self.slice_targets(n, &lower, &upper, &step)?;
        targets.sort_unstable();
        let mut list = items.borrow_mut();
        for index in targets.into_iter().rev() {
            list.remove(index);
        }
        Ok(())
    }

    /// Operator overloading: `__add__` on the left operand, then the reflected
    /// `__radd__` on the right operand.
    /// The operator itself, for a value the program did not have to supply a
    /// method for. `-x`, `+x`, `~x` and `not x` all land here.
    /// Applies a unary operator to an evaluated operand, consulting a user
    /// class's `__neg__`/`__pos__`/`__invert__` first. Shared by the tree
    /// walker and the bytecode VM so both agree on every type.
    pub(crate) fn unary_value(&mut self, op: UnaryOp, v: Value) -> Result<Value, NyxError> {
        // A class may define `__neg__`/`__pos__`/`__invert__`, and the
        // built-in arms below only know the numeric scalars.
        let dunder = match op {
            UnaryOp::Neg => "__neg__",
            UnaryOp::Pos => "__pos__",
            UnaryOp::Invert => "__invert__",
            UnaryOp::Not => "",
        };
        if !dunder.is_empty() && matches!(v, Value::Instance(_)) {
            if let Ok(method) = self.get_attr(&v, dunder) {
                return self.call_value(&method, Vec::new(), Vec::new());
            }
            // No method of its own: negate the value the instance holds, as
            // CPython does for a numeric built-in subclass.
            if let Some(payload) = builtin_payload(&v) {
                return self.eval_unary(op, payload);
            }
        }
        self.eval_unary(op, v)
    }

    pub(crate) fn eval_unary(&mut self, op: UnaryOp, v: Value) -> Result<Value, NyxError> {
        match op {
            UnaryOp::Not => Ok(Value::Bool(!v.is_truthy())),
            UnaryOp::Neg => match v {
                // Negating the smallest i64 leaves the machine range, which is
                // an ordinary Python value rather than an overflow, so it
                // promotes to the arbitrary-precision form.
                Value::Int(i) => match i.checked_neg() {
                    Some(v) => Ok(Value::Int(v)),
                    None => Ok(crate::value::int_value(-BigInt::from(i))),
                },
                Value::Big(b) => Ok(crate::value::int_value(-b)),
                Value::Float(f) => Ok(Value::Float(-f)),
                Value::Complex(re, im) => Ok(Value::Complex(-re, -im)),
                Value::Bool(b) => Ok(Value::Int(-(b as i64))),
                _ => Err(NyxError::type_error(format!(
                    "bad operand type for unary -: '{}'",
                    v.type_name()
                ))),
            },
            UnaryOp::Pos => match v {
                Value::Int(_) | Value::Float(_) | Value::Bool(_) | Value::Complex(_, _)
                | Value::Big(_) => Ok(v),
                _ => Err(NyxError::type_error(format!(
                    "bad operand type for unary +: '{}'",
                    v.type_name()
                ))),
            },
            UnaryOp::Invert => match v {
                // `~x` is `-x - 1`, so it widens with the value.
                Value::Int(i) => Ok(crate::value::int_value(BigInt::from(!i))),
                Value::Big(b) => Ok(crate::value::int_value(-b - 1)),
                Value::Bool(b) => Ok(Value::Int(!(b as i64))),
                _ => Err(NyxError::type_error(format!(
                    "bad operand type for unary ~: '{}'",
                    v.type_name()
                ))),
            },
        }
    }

    /// The built-in value an instance holds, if it is a subclass of one.
    pub fn builtin_payload_of(&self, v: &Value) -> Option<Value> {
        builtin_payload(v)
    }

    /// Re-seeds a built-in subclass's value from constructor arguments, the way
    /// the base type's own constructor would. `count` is the number of
    /// arguments supplied, so a base that takes exactly one can tell it apart
    /// from a call with none or several.
    pub fn construct_builtin_base(
        &mut self,
        current: &Value,
        arg0: &Value,
        count: usize,
    ) -> Result<Value, NyxError> {
        if count != 1 {
            return Ok(seed_empty(current));
        }
        self.seed_builtin_base(current, arg0, count)
    }

    /// The value `T.__new__(T, arg)` allocates for a built-in `T`.
    ///
    /// `__new__` differs from `__init__` for the mutable containers: CPython's
    /// `list_new`, `dict_new` and `set_new` only allocate an empty container
    /// and hand the argument to the initializer, so `list.__new__(list, [1, 2])`
    /// is `[]` even though `list([1, 2])` is `[1, 2]`. Every immutable base
    /// seeds its value right there, because it has no `__init__` to do it.
    pub fn allocate_builtin_base(
        &mut self,
        current: &Value,
        arg0: &Value,
        count: usize,
    ) -> Result<Value, NyxError> {
        if matches!(current, Value::List(_) | Value::Dict(_) | Value::Set(_)) {
            return Ok(seed_empty(current));
        }
        self.construct_builtin_base(current, arg0, count)
    }

    fn seed_builtin_base(
        &mut self,
        base: &Value,
        arg0: &Value,
        _count: usize,
    ) -> Result<Value, NyxError> {
        // A scalar base has no `__init__` to convert its argument, so its
        // `__new__` runs the type's own constructor. Delegating there keeps
        // every conversion and every error `T(arg)` gives, which is what
        // `float.__new__(float, "1.5")` and `int.__new__(int, "17")` do.
        let scalar = match base {
            Value::Str(_) => Some("str"),
            Value::Bytes(_) => Some("bytes"),
            Value::ByteArray(_) => Some("bytearray"),
            Value::Int(_) => Some("int"),
            Value::Float(_) => Some("float"),
            Value::Complex(_, _) => Some("complex"),
            _ => None,
        };
        if let Some(name) = scalar {
            return crate::builtins::call_builtin(name, vec![arg0.clone()], Vec::new(), self);
        }
        let direct = match (base, arg0) {
            (Value::Dict(_), Value::Dict(_)) => Some(arg0.clone()),
            _ => None,
        };
        if let Some(v) = direct {
            return Ok(v);
        }
        let items = match self.iter_values(arg0) {
            Ok(items) => items,
            Err(_) => return Ok(seed_empty(base)),
        };
        Ok(match base {
            Value::FrozenSet(_) => Value::frozen_set(items),
            Value::Set(_) => Value::set(items),
            Value::Tuple(_) => Value::tuple(items),
            Value::Dict(_) => Value::dict(),
            Value::Str(_) | Value::Bytes(_) | Value::Int(_) | Value::Float(_) => seed_empty(base),
            _ => Value::list(items),
        })
    }

    fn operator_dunder(
        &mut self,
        op: &BinOp,
        l: &Value,
        r: &Value,
    ) -> Option<Result<Value, NyxError>> {
        if !matches!(l, Value::Instance(_)) && !matches!(r, Value::Instance(_)) {
            return None;
        }
        let (forward, reflected) = op_dunder_names(op);
        self.binary_dunder(l, r, forward, reflected, op, false)
    }

    /// Calls `forward` on `l`, then `reflected` on `r`, falling back to the
    /// plain binary dunders for an augmented assignment.
    ///
    /// For `x += y` CPython tries `__iadd__` first and, if the result is absent
    /// or `NotImplemented`, retries with `__add__`/`__radd__`. Passing
    /// `inplace` swaps in the in-place name and, when nothing matched, retries
    /// the binary pair so a class with only `__add__` still works.
    fn binary_dunder(
        &mut self,
        l: &Value,
        r: &Value,
        forward: &str,
        reflected: &str,
        op: &BinOp,
        inplace: bool,
    ) -> Option<Result<Value, NyxError>> {
        if let Ok(method) = self.get_attr(l, forward) {
            let result = match self.call_value(&method, vec![r.clone()], Vec::new()) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            // `NotImplemented` from an in-place method means "use the binary
            // one", which is what a subclass that declines to mutate does.
            if !(inplace && matches!(result, Value::NotImplemented)) {
                return Some(Ok(result));
            }
        }
        if !inplace {
            if let Ok(method) = self.get_attr(r, reflected) {
                return Some(self.call_value(&method, vec![l.clone()], Vec::new()));
            }
            return None;
        }
        // No `__iadd__` (or it declined): retry with the binary pair.
        let (fwd, refl) = op_dunder_names(op);
        self.binary_dunder(l, r, fwd, refl, op, false)
    }

    /// `x += y` and the other augmented assignments.
    ///
    /// A mutable built-in is updated in place, which is observable because
    /// `x += [2]` extends the list `x` already aliases; everything else falls
    /// back to the binary operator and rebinds, which is what CPython does for
    /// an immutable left operand and for a class without an in-place method.
    pub fn aug_binop(&mut self, op: BinOp, l: &Value, r: &Value) -> Result<Value, NyxError> {
        // `bytearray += bytes-like` extends the same object, so an alias sees
        // the change and `id` does not move.
        if let (BinOp::Add, Value::ByteArray(b)) = (&op, l) {
            let extra = match r {
                Value::ByteArray(o) => o.borrow().clone(),
                Value::Bytes(o) => o.as_ref().clone(),
                other => {
                    return Err(NyxError::type_error(format!(
                        "can't concat {} to bytearray",
                        other.type_name()
                    )))
                }
            };
            b.borrow_mut().extend_from_slice(&extra);
            return Ok(Value::ByteArray(Rc::clone(b)));
        }
        if let (BinOp::Mul, Value::ByteArray(b)) = (&op, l) {
            let n = match r {
                Value::Int(n) => *n,
                Value::Bool(v) => *v as i64,
                other => {
                    return Err(NyxError::type_error(format!(
                        "'{}' object cannot be interpreted as an integer",
                        other.type_name()
                    )))
                }
            };
            let base = b.borrow().clone();
            let mut target = b.borrow_mut();
            target.clear();
            for _ in 0..n.max(0) {
                target.extend_from_slice(&base);
            }
            drop(target);
            return Ok(Value::ByteArray(Rc::clone(b)));
        }
        // `list += iterable` is `list.extend`, so it accepts a tuple or any
        // other iterable, not just another list.
        if let (BinOp::Add, Value::List(items)) = (&op, l) {
            let added = self.iter_values(r)?;
            items.borrow_mut().extend(added);
            return Ok(Value::List(Rc::clone(items)));
        }
        // `list *= n` repeats in place, which `l *= 2` observes through an
        // alias of `l`.
        if let (BinOp::Mul, Value::List(items)) = (&op, l) {
            if let Value::Int(n) = r {
                let base = items.borrow().clone();
                let mut target = items.borrow_mut();
                if *n <= 0 {
                    target.clear();
                } else {
                    target.clear();
                    for _ in 0..*n {
                        target.extend(base.iter().cloned());
                    }
                }
                return Ok(Value::List(Rc::clone(items)));
            }
        }
        // `dict |= mapping` and `set |= set` update in place, so an alias of the
        // left operand sees the change.
        if let (BinOp::BitOr, Value::Dict(a), Value::Dict(b)) = (&op, l, r) {
            let pairs = b.borrow().entries.clone();
            for (k, v) in pairs {
                let mut target = a.borrow_mut();
                let pos = self.dict_lookup_indexed(&mut target, &k)?;
                match pos {
                    Some(pos) => target.entries[pos].1 = v,
                    None => target.push_entry(k, v),
                }
            }
            return Ok(Value::Dict(Rc::clone(a)));
        }
        if let (BinOp::BitOr, Value::Set(items), right) = (&op, l, r) {
            if matches!(
                right,
                Value::Set(_) | Value::FrozenSet(_) | Value::DictView(_, _)
            ) {
                let mut merged = NxSet::from_vec(items.borrow().to_vec());
                for v in self.union_of(&BinOp::BitOr, l, r)? {
                    self.set_add_nx(&mut merged, v)?;
                }
                *items.borrow_mut() = merged;
                return Ok(Value::Set(Rc::clone(items)));
            }
        }
        if matches!(l, Value::Instance(_)) || matches!(r, Value::Instance(_)) {
            let (forward, reflected) = inplace_dunder_names(&op);
            if let Some(result) = self.binary_dunder(l, r, forward, reflected, &op, true) {
                return result;
            }
            // `i += 1` on a subclass of `int` is an `int` operation that
            // rebinds the name; `l += [1]` on a subclass of `list` mutates the
            // held list so an alias of the instance sees the new items.
            if let (Value::Instance(inst), Some(right)) = (l, builtin_payload(r)) {
                // The borrow has to end before the result is stored back, so the
                // base value is cloned out rather than borrowed in the `if let`.
                let base = inst.borrow().builtin.clone();
                if let Some(base) = base {
                    let updated = self.aug_binop(op, &base, &right)?;
                    if std::mem::discriminant(&updated) == std::mem::discriminant(&base) {
                        inst.borrow_mut().builtin = Some(updated);
                        return Ok(Value::Instance(Rc::clone(inst)));
                    }
                    return Ok(updated);
                }
            }
            return Err(NyxError::type_error(format!(
                "unsupported operand type(s) for {}: '{}' and '{}'",
                aug_symbol(&op),
                l.type_name(),
                r.type_name()
            )));
        }
        self.binop(op, l, r)
    }

    pub fn binop(&mut self, op: BinOp, l: &Value, r: &Value) -> Result<Value, NyxError> {
        // PEP 584 dict union: `a | b | c` never needs the dict dunders on an
        // instance, so it is handled before operator overloading is consulted.
        if let (BinOp::BitOr, Value::Dict(a), Value::Dict(b)) = (&op, l, r) {
            let mut merged = Dict::new();
            for (k, v) in a.borrow().entries.iter() {
                merged.insert_checked(k.clone(), v.clone())?;
            }
            for (k, v) in b.borrow().entries.iter() {
                merged.insert_checked(k.clone(), v.clone())?;
            }
            return Ok(Value::Dict(Rc::new(RefCell::new(merged))));
        }
        if let Some(result) = self.operator_dunder(&op, l, r) {
            return result;
        }
        // An instance of a built-in subclass with no operator method of its own
        // is operated on as the value it holds: `I(7) + 1` is `7 + 1`. The
        // result is a plain built-in, as it is in CPython.
        if matches!(l, Value::Instance(_)) || matches!(r, Value::Instance(_)) {
            // Unwrapping an instance that holds no built-in value leaves
            // nothing to operate on, so the operator reports the type error.
            if let (Some(lu), Some(ru)) = (builtin_payload(l), builtin_payload(r)) {
                return self.binop(op, &lu, &ru);
            }
        }
        // PEP 604: `int | None` builds a union type. This sits after the dunder
        // probe so a class that defines `__or__` keeps its own behaviour, and
        // before the integer fallback so types never reach the bitwise path.
        if let BinOp::BitOr = op {
            let (lu, ru) = (is_union_operand(l), is_union_operand(r));
            if lu && ru {
                return Ok(build_union(l, r));
            }
            // One side is a type and the other is not: CPython reports the
            // operand pair rather than falling through to the integer path,
            // whose error would name an unrelated operation.
            if lu || ru {
                let name = |v: &Value| -> String {
                    match v {
                        Value::None => "NoneType".to_string(),
                        other => other.type_name().into_owned(),
                    }
                };
                return Err(NyxError::type_error(format!(
                    "unsupported operand type(s) for |: '{}' and '{}'",
                    name(l),
                    name(r)
                )));
            }
        }
        match op {
            BinOp::Add => match (l, r) {
                // Small integers add in the machine word; a sum that leaves it
                // widens to arbitrary precision rather than failing.
                (Value::Int(a), Value::Int(b)) => match a.checked_add(*b) {
                    Some(v) => Ok(Value::Int(v)),
                    None => numeric(op, l, r),
                },
                (Value::Str(a), Value::Str(b)) => {
                    let mut s = String::with_capacity(a.len() + b.len());
                    s.push_str(a);
                    s.push_str(b);
                    Ok(Value::str(&s))
                }
                (Value::Bytes(a), Value::Bytes(b)) => {
                    let mut v = Vec::with_capacity(a.len() + b.len());
                    v.extend_from_slice(a);
                    v.extend_from_slice(b);
                    Ok(Value::bytes(v))
                }
                // A bytearray on the right is a buffer too, so `bytes + bytearray`
                // is a `bytes` concatenation rather than a refusal.
                (Value::Bytes(a), Value::ByteArray(b)) => {
                    let mut v = a.as_ref().clone();
                    v.extend_from_slice(&b.borrow());
                    Ok(Value::bytes(v))
                }
                (Value::Bytes(_), other) => Err(NyxError::type_error(format!(
                    "can't concat {} to bytes",
                    other.type_name()
                ))),
                // `bytearray + bytes-like` extends the bytearray and returns a
                // bytearray; `bytes + bytearray` returns a `bytes` value.
                (Value::ByteArray(a), b_right) => {
                    let extra = match b_right {
                        Value::ByteArray(b) => b.borrow().clone(),
                        Value::Bytes(b) => b.as_ref().clone(),
                        other => {
                            return Err(NyxError::type_error(format!(
                                "can't concat {} to bytearray",
                                other.type_name()
                            )))
                        }
                    };
                    let mut v = a.borrow().clone();
                    v.extend_from_slice(&extra);
                    Ok(Value::bytearray(v))
                }
                (Value::List(a), Value::List(b)) => {
                    let mut v = a.borrow().clone();
                    v.extend(b.borrow().iter().cloned());
                    Ok(Value::list(v))
                }
                (Value::Tuple(a), Value::Tuple(b)) => {
                    let mut v = a.as_ref().clone();
                    v.extend(b.iter().cloned());
                    Ok(Value::tuple(v))
                }
                // CPython has a dedicated message for the string case.
                (Value::Str(_), other) => Err(NyxError::type_error(format!(
                    "can only concatenate str (not \"{}\") to str",
                    other.type_name()
                ))),
                _ => numeric(op, l, r),
            },
            BinOp::Mod => {
                if let (Value::Int(a), Value::Int(b)) = (l, r) {
                    if *b == 0 {
                        return Err(NyxError::zero_division());
                    }
                    if let Some(v) = int_mod_i64(*a, *b) {
                        return Ok(Value::Int(v));
                    }
                }
                if let (Value::Str(fmt), other) = (l, r) {
                    let values = match other {
                        Value::Tuple(items) => items.as_ref().clone(),
                        single => vec![single.clone()],
                    };
                    return Ok(Value::str(&percent_format(self, fmt, &values)?));
                }
                if let (Value::Bytes(fmt), other) = (l, r) {
                    let values = match other {
                        Value::Tuple(items) => items.as_ref().clone(),
                        single => vec![single.clone()],
                    };
                    return Ok(Value::bytes(bytes_percent_format(self, fmt, &values)?));
                }
                // A bytearray formats like bytes and keeps its own type.
                if let (Value::ByteArray(fmt), other) = (l, r) {
                    let values = match other {
                        Value::Tuple(items) => items.as_ref().clone(),
                        single => vec![single.clone()],
                    };
                    let fmt = fmt.borrow().clone();
                    return Ok(Value::bytearray(bytes_percent_format(
                        self, &fmt, &values,
                    )?));
                }
                numeric(op, l, r)
            }
            BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::FloorDiv | BinOp::Pow => {
                // Machine-word fast paths. Anything that would leave the i64
                // range (or needs Python's exact big-int true division) falls
                // through to the arbitrary-precision implementation below.
                if let (Value::Int(a), Value::Int(b)) = (l, r) {
                    match op {
                        BinOp::Sub => {
                            if let Some(v) = a.checked_sub(*b) {
                                return Ok(Value::Int(v));
                            }
                        }
                        BinOp::Mul => {
                            if let Some(v) = a.checked_mul(*b) {
                                return Ok(Value::Int(v));
                            }
                        }
                        BinOp::FloorDiv => {
                            if *b == 0 {
                                return Err(NyxError::zero_division());
                            }
                            if let Some(v) = int_floordiv_i64(*a, *b) {
                                return Ok(Value::Int(v));
                            }
                        }
                        BinOp::Div => {
                            if *b == 0 {
                                return Err(NyxError::zero_division());
                            }
                            // Both operands exactly representable as f64:
                            // the hardware quotient is then the correctly
                            // rounded result Python produces.
                            if a.unsigned_abs() <= (1u64 << 53)
                                && b.unsigned_abs() <= (1u64 << 53)
                            {
                                return Ok(Value::Float(*a as f64 / *b as f64));
                            }
                        }
                        BinOp::Pow => {
                            if *b >= 0 && *b <= 62 {
                                if let Some(v) = a.checked_pow(*b as u32) {
                                    return Ok(Value::Int(v));
                                }
                            }
                        }
                        _ => {}
                    }
                }
                // `set - set` and the set-like dict views.
                if set_like(l) && set_like(r) {
                    // The result follows the left operand: a frozen set on the
                    // left yields a frozen one, a set yields a set.
                    let members = self.union_of(&op, l, r)?;
                    if matches!(l, Value::FrozenSet(_)) {
                        return Ok(Value::frozen_set(members));
                    }
                    return Ok(Value::set(members));
                }
                if let BinOp::Mul = op {
                    // A repetition count is only interpreted as one when the
                    // other operand really is repeatable, so `2**70 * 2**70` is
                    // multiplication rather than a size overflow.
                    let count = |s: &Value, n: &Value| -> Result<Option<i64>, NyxError> {
                        let repeatable = matches!(
                            s,
                            Value::Str(_)
                                | Value::Bytes(_)
                                | Value::ByteArray(_)
                                | Value::List(_)
                                | Value::Tuple(_)
                        );
                        if !repeatable {
                            return Ok(None);
                        }
                        repeat_count(n)
                    };
                    if let (Value::Str(s), Some(n)) = (l, count(l, r)?) {
                        return Ok(Value::str(&s.repeat(n.max(0) as usize)));
                    }
                    if let (Some(n), Value::Str(s)) = (count(r, l)?, r) {
                        return Ok(Value::str(&s.repeat(n.max(0) as usize)));
                    }
                    if let (Value::Bytes(s), Some(n)) = (l, count(l, r)?) {
                        let mut v = Vec::with_capacity((s.len() as i64 * n.max(0)) as usize);
                        for _ in 0..n.max(0) {
                            v.extend_from_slice(s);
                        }
                        return Ok(Value::bytes(v));
                    }
                    if let (Some(n), Value::Bytes(s)) = (count(r, l)?, r) {
                        let mut v = Vec::with_capacity((s.len() as i64 * n.max(0)) as usize);
                        for _ in 0..n.max(0) {
                            v.extend_from_slice(s);
                        }
                        return Ok(Value::bytes(v));
                    }
                    // A bytearray repeats like bytes and keeps its own type.
                    let count = |v: &Value| match v {
                        Value::Int(n) => Some(*n),
                        Value::Bool(b) => Some(*b as i64),
                        _ => None,
                    };
                    if let (Value::ByteArray(s), Some(n)) = (l, count(r)) {
                        let base = s.borrow().clone();
                        let mut v = Vec::with_capacity(base.len() * n.max(0) as usize);
                        for _ in 0..n.max(0) {
                            v.extend_from_slice(&base);
                        }
                        return Ok(Value::bytearray(v));
                    }
                    if let (Some(n), Value::ByteArray(s)) = (count(l), r) {
                        let base = s.borrow().clone();
                        let mut v = Vec::with_capacity(base.len() * n.max(0) as usize);
                        for _ in 0..n.max(0) {
                            v.extend_from_slice(&base);
                        }
                        return Ok(Value::bytearray(v));
                    }
                    // Sequence repetition is symmetric: `[1] * 2` and `2 * [1]`.
                    let repeat = |l: &Value, r: &Value| -> Result<Option<(Vec<Value>, i64, bool)>, NyxError> {
                        let found = match (l, r) {
                            (Value::List(items), r) => {
                                repeat_count(r)?.map(|n| (items.borrow().clone(), n, false))
                            }
                            (l, Value::List(items)) => {
                                repeat_count(l)?.map(|n| (items.borrow().clone(), n, false))
                            }
                            (Value::Tuple(items), r) => {
                                repeat_count(r)?.map(|n| (items.as_ref().clone(), n, true))
                            }
                            (l, Value::Tuple(items)) => {
                                repeat_count(l)?.map(|n| (items.as_ref().clone(), n, true))
                            }
                            _ => None,
                        };
                        Ok(found)
                    };
                    if let Some((base, n, is_tuple)) = repeat(l, r)? {
                        let mut out = Vec::new();
                        for _ in 0..n.max(0) {
                            out.extend(base.iter().cloned());
                        }
                        return Ok(if is_tuple {
                            Value::tuple(out)
                        } else {
                            Value::list(out)
                        });
                    }
                }
                numeric(op, l, r)
            }
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::LShift | BinOp::RShift => {
                // Two's-complement bitwise ops on machine words agree with
                // Python's infinite-width semantics for every in-range result.
                if let (Value::Int(a), Value::Int(b)) = (l, r) {
                    match op {
                        BinOp::BitAnd => return Ok(Value::Int(a & b)),
                        BinOp::BitOr => return Ok(Value::Int(a | b)),
                        BinOp::BitXor => return Ok(Value::Int(a ^ b)),
                        BinOp::LShift => {
                            if *b >= 0 && *b < 63 {
                                if *a == 0 {
                                    return Ok(Value::Int(0));
                                }
                                if let Some(v) = a.checked_mul(1i64 << *b) {
                                    return Ok(Value::Int(v));
                                }
                            }
                        }
                        BinOp::RShift => {
                            if *b >= 0 {
                                if *b >= 63 {
                                    return Ok(Value::Int(if *a < 0 { -1 } else { 0 }));
                                }
                                return Ok(Value::Int(a >> *b));
                            }
                        }
                        _ => {}
                    }
                }
                if set_like(l) && set_like(r) {
                    if matches!(op, BinOp::LShift | BinOp::RShift) {
                        return Err(NyxError::type_error(format!(
                            "unsupported operand type(s) for {}: 'set' and 'set'",
                            op_symbol(op)
                        )));
                    }
                    // The result follows the left operand's type.
                    let members = self.union_of(&op, l, r)?;
                    if matches!(l, Value::FrozenSet(_)) {
                        return Ok(Value::frozen_set(members));
                    }
                    return Ok(Value::set(members));
                }
                // A non-integer operand is an unsupported *operation*, not an
                // integer-conversion failure, so CPython names the operator
                // and the operand types here.
                let int_like = crate::value::is_int_value as fn(&Value) -> bool;
                if !int_like(l) || !int_like(r) {
                    return Err(NyxError::type_error(format!(
                        "unsupported operand type(s) for {}: '{}' and '{}'",
                        op_symbol(op),
                        l.type_name(),
                        r.type_name()
                    )));
                }
                // The bitwise operators are exact for any width in Python:
                // `1 << 100` is a real number and `-5 >> 1` is `-3`, so the
                // operands are widened rather than masked to 64 bits.
                let a = want_bigint(l)?;
                let b = want_bigint(r)?;
                let value = match op {
                    BinOp::BitAnd => a & b,
                    BinOp::BitOr => a | b,
                    BinOp::BitXor => a ^ &b,
                    BinOp::LShift => {
                        let shift = shift_count(&b)?;
                        shifted_left(&a, shift)?
                    }
                    BinOp::RShift => {
                        let shift = shift_count(&b)?;
                        a >> shift
                    }
                    _ => unreachable!(),
                };
                Ok(crate::value::int_value(value))
            }
            BinOp::MatMul => Err(NyxError::type_error(format!(
                "unsupported operand type(s) for @: '{}' and '{}'",
                l.type_name(),
                r.type_name()
            ))),
        }
    }

    /// Whether `value`'s class supplies its own `name` before `object` does.
    /// Used to decide whether `object`'s derived comparison applies.
    fn defines_rich_cmp(&self, value: &Value, name: &str) -> bool {
        let Value::Instance(inst) = value else {
            return false;
        };
        let class = inst.borrow().class.clone();
        for base in self.mro(&class) {
            if base.name == "object" {
                return false;
            }
            if base.attrs.borrow().contains_key(name) {
                return true;
            }
        }
        false
    }

    pub fn compare(&mut self, op: CmpOp, l: &Value, r: &Value) -> Result<bool, NyxError> {
        // Scalar fast paths: two machine numbers have no dunders and no
        // structural comparison to consult.
        match (l, r) {
            (Value::Int(a), Value::Int(b)) => match op {
                CmpOp::Eq => return Ok(a == b),
                CmpOp::NotEq => return Ok(a != b),
                CmpOp::Lt => return Ok(a < b),
                CmpOp::LtE => return Ok(a <= b),
                CmpOp::Gt => return Ok(a > b),
                CmpOp::GtE => return Ok(a >= b),
                _ => {}
            },
            (Value::Float(a), Value::Float(b)) => match op {
                CmpOp::Eq => return Ok(a == b),
                CmpOp::NotEq => return Ok(a != b),
                CmpOp::Lt => return Ok(a < b),
                CmpOp::LtE => return Ok(a <= b),
                CmpOp::Gt => return Ok(a > b),
                CmpOp::GtE => return Ok(a >= b),
                _ => {}
            },
            _ => {}
        }
        // Rich comparison methods win over structural equality, as in CPython.
        let dunder = match op {
            CmpOp::Eq => Some("__eq__"),
            CmpOp::NotEq => Some("__ne__"),
            CmpOp::Lt => Some("__lt__"),
            CmpOp::LtE => Some("__le__"),
            CmpOp::Gt => Some("__gt__"),
            CmpOp::GtE => Some("__ge__"),
            _ => None,
        };
        // Equality is symmetric: CPython tries the left operand's `__eq__`,
        // and when that returns `NotImplemented` (which a built-in type always
        // does against a foreign instance) it tries the right operand's. That
        // is what lets `"us-ascii" == charset_instance` defer to the instance,
        // and therefore what makes `charset_instance in ("us-ascii",)` true.
        if matches!(op, CmpOp::Eq | CmpOp::NotEq) {
            // `object.__ne__` is defined in terms of `__eq__`, so a class that
            // overrides only `__eq__` must still see `!=` inverted rather than
            // compared structurally. Deriving it here keeps the operator table
            // honest for every user class.
            if op == CmpOp::NotEq
                && !self.defines_rich_cmp(l, "__ne__")
                && !self.defines_rich_cmp(r, "__ne__")
            {
                return Ok(!self.compare(CmpOp::Eq, l, r)?);
            }
            if let Some(name) = dunder {
                for (subject, other) in [(l, r), (r, l)] {
                    if !matches!(subject, Value::Instance(_)) {
                        continue;
                    }
                    let Ok(method) = self.get_attr(subject, name) else {
                        continue;
                    };
                    let result = self.call_value(&method, vec![other.clone()], Vec::new())?;
                    // `NotImplemented` asks for the other side; `None` is a
                    // real answer that happens to be falsy.
                    if matches!(result, Value::NotImplemented) {
                        continue;
                    }
                    return Ok(result.is_truthy());
                }
            }
        } else if let (Some(name), Value::Instance(_)) = (dunder, l) {
            if let Ok(method) = self.get_attr(l, name) {
                let result = self.call_value(&method, vec![r.clone()], Vec::new())?;
                return Ok(result.is_truthy());
            }
        }
        match op {
            // `==` on a `dict` or `set` compares keys and members, so a user
            // `__eq__` decides just as it does for lookup.
            CmpOp::Eq => Ok(self.values_equal(l, r)),
            CmpOp::NotEq => Ok(!self.values_equal(l, r)),
            CmpOp::Is => Ok(is_identical(l, r)),
            CmpOp::IsNot => Ok(!is_identical(l, r)),
            CmpOp::In => self.contains(r, l),
            CmpOp::NotIn => Ok(!self.contains(r, l)?),
            CmpOp::Lt | CmpOp::LtE | CmpOp::Gt | CmpOp::GtE => {
                // Sets compare by subset/superset, not by element order.
                if let (Value::Set(a), Value::Set(b)) = (l, r) {
                    let left = a.borrow().clone();
                    let right = b.borrow().clone();
                    let mut subset = true;
                    for x in left.iter() {
                        if !self.set_member(&right, x)? {
                            subset = false;
                            break;
                        }
                    }
                    let mut superset = true;
                    for y in right.iter() {
                        if !self.set_member(&left, y)? {
                            superset = false;
                            break;
                        }
                    }
                    return Ok(match op {
                        CmpOp::Lt => left.len() < right.len() && subset,
                        CmpOp::LtE => subset,
                        CmpOp::Gt => left.len() > right.len() && superset,
                        CmpOp::GtE => superset,
                        _ => unreachable!(),
                    });
                }
                // A class that defines an ordering comparison decides its own
                // result, which is how `sorted()` orders instances and how
                // `__lt__` drives `>` through the reflected method.
                if let Some(result) = self.ordering_dunder(op, l, r)? {
                    return Ok(result);
                }
                // A subclass of a built-in orders as the value it holds, so
                // `I(7) < 8` is `7 < 8`.
                if matches!(l, Value::Instance(_)) || matches!(r, Value::Instance(_)) {
                    if let (Some(lu), Some(ru)) = (builtin_payload(l), builtin_payload(r)) {
                        if !matches!(lu, Value::Instance(_)) && !matches!(ru, Value::Instance(_)) {
                            return self.compare(op, &lu, &ru);
                        }
                    }
                }
                let ord = cmp_values(l, r).ok_or_else(|| {
                    NyxError::type_error(format!(
                        "'<' not supported between instances of '{}' and '{}'",
                        l.type_name(),
                        r.type_name()
                    ))
                })?;
                Ok(match op {
                    CmpOp::Lt => ord == Ordering::Less,
                    CmpOp::LtE => ord != Ordering::Greater,
                    CmpOp::Gt => ord == Ordering::Greater,
                    CmpOp::GtE => ord != Ordering::Less,
                    _ => unreachable!(),
                })
            }
        }
    }

    /// Runs the rich-comparison dunder for `op`, when either operand defines
    /// one. The reflected method is tried second, which is what makes
    /// `1 < instance` work when only `__gt__` is defined on the class.
    fn ordering_dunder(
        &mut self,
        op: CmpOp,
        l: &Value,
        r: &Value,
    ) -> Result<Option<bool>, NyxError> {
        let (forward, reflected) = match op {
            CmpOp::Lt => ("__lt__", "__gt__"),
            CmpOp::LtE => ("__le__", "__ge__"),
            CmpOp::Gt => ("__gt__", "__lt__"),
            CmpOp::GtE => ("__ge__", "__le__"),
            _ => return Ok(None),
        };
        for (subject, other, dunder) in [(l, r, forward), (r, l, reflected)] {
            if !matches!(subject, Value::Instance(_)) {
                continue;
            }
            if let Ok(method) = self.get_attr(subject, dunder) {
                let out = self.call_value(&method, vec![other.clone()], Vec::new())?;
                // `NotImplemented` means "try the other side", which is the
                // protocol; a plain falsy value is a real answer.
                if matches!(out, Value::Builtin(_) | Value::None) {
                    continue;
                }
                return Ok(Some(out.is_truthy()));
            }
        }
        Ok(None)
    }

    pub fn contains(&mut self, container: &Value, item: &Value) -> Result<bool, NyxError> {
        if let Value::Instance(_) = container {
            if let Ok(method) = self.get_attr(container, "__contains__") {
                let result = self.call_value(&method, vec![item.clone()], Vec::new())?;
                return Ok(result.is_truthy());
            }
            // Fall back to iteration, like CPython's `in` without `__contains__`.
            let items = self.iter_values(container)?;
            return Ok(items.iter().any(|v| v.eq_value(item)));
        }
        // A class is only a container when its metaclass says so, and the
        // lookup has to start at the metaclass; the class's own attributes are
        // its members.
        if let Value::Class(class) = container {
            if let Some(Value::Class(meta)) = class.metaclass.borrow().clone() {
                if let Some(hook) = self.class_lookup(&meta, "__contains__") {
                    let m = self.bind_member(&meta, container, hook, "__contains__")?;
                    let r = self.call_value(&m, vec![item.clone()], Vec::new())?;
                    return Ok(r.is_truthy());
                }
            }
            // Without a hook, fall back to `__iter__` on the metaclass, the
            // same way `list()` works.
            let items = self.iter_values(container)?;
            let mut found = false;
            for v in items.iter() {
                if self.keys_equal(v, item) {
                    found = true;
                    break;
                }
            }
            return Ok(found);
        }
        match container {
            Value::Str(s) => match item {
                Value::Str(needle) => Ok(s.contains(&**needle)),
                _ => Err(NyxError::type_error(
                    "'in <string>' requires string as left operand",
                )),
            },
            Value::Bytes(b) => match item {
                Value::Bytes(needle) => {
                    Ok(needle.is_empty() || b.windows(needle.len()).any(|w| w == &needle[..]))
                }
                Value::Int(i) => Ok((0..=255).contains(i) && b.contains(&(*i as u8))),
                _ => Err(NyxError::type_error(
                    "a bytes-like object is required, not a non-bytes value",
                )),
            },
            // `in` on a bytearray accepts the same needle types as bytes, and
            // reports the type name CPython 3.14 uses in the refusal.
            Value::ByteArray(b) => {
                let b = b.borrow();
                match item {
                    Value::Bytes(needle) => {
                        Ok(needle.is_empty() || b.windows(needle.len()).any(|w| w == &needle[..]))
                    }
                    Value::ByteArray(needle) => {
                        let needle = needle.borrow();
                        Ok(needle.is_empty()
                            || b.windows(needle.len()).any(|w| w == needle.as_slice()))
                    }
                    Value::Int(i) => {
                        // CPython raises rather than answering `False` for a
                        // byte outside 0..=255, matching `bytes`.
                        if !(0..=255).contains(i) {
                            return Err(NyxError::value_error("byte must be in range(0, 256)"));
                        }
                        Ok(b.contains(&(*i as u8)))
                    }
                    other => Err(NyxError::type_error(format!(
                        "a bytes-like object is required, not '{}'",
                        other.type_name()
                    ))),
                }
            }
            // Sequence and set membership compares every element, so a user
            // `__eq__` is honoured the way `==` would be.
            Value::List(items) => {
                let items = items.borrow().clone();
                for v in items.iter() {
                    if self.keys_equal(v, item) {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Value::Tuple(items) => {
                for v in items.iter() {
                    if self.keys_equal(v, item) {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Value::Set(s) => {
                // The in-place fast path is only taken when neither the set
                // nor the probe can reach user `__hash__`/`__eq__` code, so
                // no RefCell borrow is held across a callback.
                let fast = {
                    let b = s.borrow();
                    !b.is_unindexed() && crate::value::scalar_key_hash(item).is_some()
                };
                if fast {
                    self.set_contains_nx(&mut s.borrow_mut(), item)
                } else {
                    let items = s.borrow().to_vec();
                    for v in items.iter() {
                        if self.keys_equal(v, item) {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                }
            }
            Value::FrozenSet(s) => {
                for v in s.iter() {
                    if self.keys_equal(v, item) {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Value::Dict(d) => {
                let entries = d.borrow().entries.clone();
                Ok(self.dict_position(&entries, item)?.is_some())
            }
            Value::DictView(d, kind) => {
                let entries = d.borrow().entries.clone();
                for (k, v) in entries.iter() {
                    let found = match kind {
                        DictViewKind::Keys => self.keys_equal(k, item),
                        DictViewKind::Values => self.keys_equal(v, item),
                        DictViewKind::Items => match item {
                            Value::Tuple(t) if t.len() == 2 => {
                                self.keys_equal(k, &t[0]) && self.keys_equal(v, &t[1])
                            }
                            _ => false,
                        },
                    };
                    if found {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            // `x in range(a, b, s)` is exact arithmetic on the bounds, so a
            // member beyond the machine word is found (or not) exactly.
            Value::Range(..) | Value::WideRange(_) => match crate::value::as_bigint(item) {
                Some(x) => {
                    let r = crate::value::range_parts(container).expect("matched a range");
                    let zero = BigInt::zero();
                    if r.step > zero {
                        Ok(x >= r.start && x < r.stop && (&x - &r.start) % &r.step == zero)
                    } else {
                        Ok(x <= r.start && x > r.stop && (&x - &r.start) % &r.step == zero)
                    }
                }
                None => Ok(false),
            },
            _ => Err(NyxError::type_error(format!(
                "argument of type '{}' is not iterable",
                container.type_name()
            ))),
        }
    }

    /// `format(v, spec)`, which is also what an f-string interpolation uses.
    ///
    /// A user instance is formatted through its own `__format__`, so
    /// `f"{p}"` reaches `__str__` (via `object.__format__`) and `f"{p:>8}"`
    /// pads whatever that produced.
    /// Render the parts of an f-string.
    ///
    /// The spec of a replacement field is itself an f-string body, so a nested
    /// field such as the `{w}` in `f"{x:>{w}}"` is rendered here and the result
    /// becomes the spec of the outer field.
    fn eval_fstring(&mut self, parts: &[FStrPart], env: &Env) -> Result<String, NyxError> {
        let mut out = String::new();
        for part in parts {
            let expr = match &part.value {
                Some(expr) => expr,
                None => {
                    if let Some(text) = &part.text {
                        out.push_str(text);
                    }
                    continue;
                }
            };
            let mut v = self.eval(expr, env)?;
            // The self-documenting form prints the source text and the `=`
            // before the value.
            if let Some(prefix) = &part.debug {
                out.push_str(prefix);
            }
            if let Some(conv) = part.conversion {
                // `!s` is `str(v)` and `!r` is `repr(v)`, both of which
                // dispatch the user's own method.
                v = match conv {
                    'r' => Value::str(&builtins::repr_value(self, &v)?),
                    's' => Value::str(&builtins::print_str(self, &v)?),
                    'a' => Value::str(&builtins::ascii_value(self, &v)?),
                    _ => v,
                };
            }
            let spec = match &part.spec {
                Some(inner) => self.eval_fstring(inner, env)?,
                None => String::new(),
            };
            out.push_str(&self.format_spec(&v, &spec)?);
        }
        Ok(out)
    }

    pub fn format_spec(&mut self, v: &Value, spec: &str) -> Result<String, NyxError> {
        if let Value::Instance(inst) = v {
            // Only a user-defined `__format__` is honoured. `object.__format__`
            // is not modelled as a real method, so without this probe the
            // default would fall through to `repr` instead of `str`.
            let class = Rc::clone(&inst.borrow().class);
            if let Some(hook) = self.class_lookup(&class, "__format__") {
                let method = self.bind_member(&class, v, hook, "__format__")?;
                let result = self.call_value(&method, vec![Value::str(spec)], Vec::new())?;
                return Ok(result.to_display());
            }
            // `object.__format__`: the empty spec is `str(v)`, and a non-empty
            // one is a `TypeError` for an object that defines no formatting.
            if spec.is_empty() {
                // `str(v)`, which is `__str__` when the class defines one and
                // otherwise falls back to `__repr__`.
                let text = builtins::print_str(self, v)?;
                return Ok(text);
            } else {
                return Err(NyxError::type_error(format!(
                    "unsupported format string passed to {}.__format__",
                    class.name
                )));
            }
        }
        builtins::format_with_spec(v, spec)
    }

    fn handler_matches(
        &mut self,
        h: &ExceptHandler,
        err: &NyxError,
        env: &Env,
    ) -> Result<bool, NyxError> {
        let ty = match &h.ty {
            None => return Ok(true),
            Some(t) => t,
        };
        // `except` matches the raised class and all of its ancestors, including
        // the built-in hierarchy (`except ArithmeticError` catches
        // ZeroDivisionError) and any user class descended from it.
        let matches = |name: &str| -> bool {
            name == err.class
                || err.chain.iter().any(|c| c == name)
                || builtin_name_is_subclass(&err.class, name)
        };
        // `except re.error` names the class through an attribute, so the value
        // is evaluated to recover the class name rather than trusting the
        // attribute's own spelling.
        if let ExprKind::Attribute(_, _) = &ty.kind {
            if let Ok(Value::Builtin(b)) = self.eval(ty, env) {
                let target: &str = b.name.as_ref();
                if target == err.class || builtin_name_is_subclass(&err.class, target) {
                    return Ok(true);
                }
            }
        }
        // The clause names an *expression*, not an identifier. `except E` where
        // `E = ValueError` has to match, and `except MyError.Some` names a class
        // through an attribute, so the value is what decides. Only a name or an
        // attribute can be resolved without running user code, which is what the
        // cheap spelling check above does; a tuple or any other expression is
        // evaluated below.
        match &ty.kind {
            ExprKind::Name(n) => {
                // The spelling fast path is right only when the name is not
                // rebound; when it is, the bound value is authoritative.
                if matches(n) {
                    return Ok(true);
                }
                self.handler_matches_value(ty, err, env)
            }
            ExprKind::Attribute(_, _) => {
                // A bound attribute is a class object; its name is what the
                // chain compares against, but only when the object really is
                // the class the spelling suggests.
                self.handler_matches_value(ty, err, env)
            }
            ExprKind::Tuple(items) => {
                for item in items {
                    if self.handler_matches_value(item, err, env)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            _ => Ok(true),
        }
    }

    /// Does the class `ty` evaluates to cover `err`?
    ///
    /// `except` matches by `issubclass`, so the answer comes from the class
    /// object rather than from how the clause was spelled.
    fn handler_matches_value(
        &mut self,
        ty: &Expr,
        err: &NyxError,
        env: &Env,
    ) -> Result<bool, NyxError> {
        let value = match self.eval(ty, env) {
            Ok(v) => v,
            // A clause that cannot be evaluated is not this handler's match; the
            // original failure is what the caller should see.
            Err(_) => return Ok(false),
        };
        let class = match &value {
            Value::Class(c) => c.clone(),
            Value::Builtin(b) => builtin_exception_class(b.name),
            _ => {
                return Err(NyxError::type_error(
                    "catching classes that do not inherit from BaseException is not allowed",
                ));
            }
        };
        // A raised exception is a class name plus the chain of its ancestors, so
        // the target covers it when the target is the class or one of its
        // bases. Comparing names covers the user class a `raise E(...)` recorded;
        // `builtin_name_is_subclass` covers the built-in hierarchy, and
        // `class_is_subclass` the case where the target is a real class object.
        if err.class == class.name
            || err.chain.iter().any(|c| &**c == class.name)
            || builtin_name_is_subclass(&err.class, &class.name)
        {
            return Ok(true);
        }
        let raised = builtin_exception_class(&err.class);
        Ok(class_is_subclass(&raised, &class))
    }

    /// `raise ...`, kept out of `exec_stmt` so the giant statement match keeps
    /// a small stack frame: this interpreter is a recursive evaluator, and
    /// every Python call nests several Rust frames.
    #[inline(never)]
    fn exec_raise(&mut self, exc: &Option<Expr>, cause: &Option<Expr>, env: &Env) -> Exec {
        let cause_value = match cause {
            Some(c) => {
                let v = self.eval(c, env)?;
                if !matches!(&v, Value::None) && !is_exception_value(&v) {
                    return Err(NyxError::type_error(
                        "exception causes must derive from BaseException",
                    ));
                }
                Some(v)
            }
            None => None,
        };
        match exc {
            Some(e) => {
                let v = self.eval(e, env)?;
                self.set_exception_chain(&v, cause_value.as_ref());
                Err(self.value_to_error(&v))
            }
            // A bare `raise` re-raises the exception the innermost `except`
            // handler is processing. Inside an `except*` clause that is a
            // *re-raise*: the closing merge must put the slot back into its
            // original nesting instead of treating it as freshly raised, which
            // is what `star_reraise` tells it.
            None => match self.handling.last().cloned() {
                Some(active) => {
                    let err = self.value_to_error(&active);
                    if self.star_handling > 0 {
                        Err(NyxError::star_reraise(err))
                    } else {
                        Err(err)
                    }
                }
                None => Err(NyxError::runtime_error("No active exception to reraise")),
            },
        }
    }

    /// `try`/`except`/`else`/`finally`, kept out of `exec_stmt` for the same
    /// stack-frame reason as `exec_raise`.
    ///
    /// Inside a generator body a `yield` in the `try` body suspends the frame
    /// with the `finally` still owed (CPython does the same: the handler block
    /// stays on the frame's block stack). The owed `finally` is recorded in
    /// `gen_run.finally` and runs when the generator is closed, thrown into,
    /// or resumed to completion.
    #[inline(never)]
    fn exec_try(
        &mut self,
        node: NodeId,
        body: &[Stmt],
        handlers: &[ExceptHandler],
        orelse: &[Stmt],
        finally: &[Stmt],
        env: &Env,
    ) -> Exec {
        let tracked = self.gen_run.is_some() && !finally.is_empty();
        let body_key = (node, 0);
        let orelse_key = (node, 0x10000);
        let fin_key = (node, 0x10001);
        // Which sub-block is suspended? A live cursor is the authoritative
        // phase marker: `exec_block_keyed` drops it as soon as that block
        // finishes, so its presence means "resume here".
        let body_live = self.block_live(body_key);
        let orelse_live = self.block_live(orelse_key);
        let live_handler = handlers
            .iter()
            .enumerate()
            .find(|(hi, _)| self.block_live((node, 1 + *hi as u32)))
            .map(|(hi, _)| hi);
        let resuming = tracked
            && self
                .gen_run
                .as_ref()
                .is_some_and(|r| r.finally.iter().any(|(id, _, _, _)| *id == node));
        let first_pass = !resuming && !body_live && !orelse_live && live_handler.is_none();
        if first_pass && tracked {
            let fin: Rc<Vec<Stmt>> = Rc::new(finally.to_vec());
            self.gen_run
                .as_mut()
                .unwrap()
                .finally
                .push((node, env.clone(), fin, None));
        }
        let result = if body_live || first_pass {
            self.exec_try_core(node, body, handlers, orelse, env)
        } else if orelse_live {
            self.exec_block_keyed(orelse_key, orelse, env)
        } else if let Some(hi) = live_handler {
            if handlers[hi].is_star {
                // The clause body suspended at a `yield`: re-enter the merge so
                // the clauses after it and the closing merge still run. The
                // handling stack and the saved clause state come back with the
                // frame.
                self.exec_except_star(node, handlers, env, None)
            } else {
                // The handler was selected before the frame suspended; its
                // exception is already bound and pushed back by the frame.
                let r = self.exec_block_keyed((node, 1 + hi as u32), &handlers[hi].body, env);
                if !Self::suspended(&r) {
                    self.handling.pop();
                }
                r
            }
        } else {
            // The body/`else`/handler finished before the frame suspended in
            // `finally`; the outcome they produced is still pending.
            match self
                .gen_run
                .as_ref()
                .and_then(|r| r.finally.iter().find(|(id, _, _, _)| *id == node))
                .and_then(|(_, _, _, pending)| pending.clone())
            {
                Some(e) => Err(e),
                None => Ok(Control::Normal),
            }
        };
        // The frame is suspended: leave the `finally` queued and let the
        // suspension propagate.
        if Self::suspended(&result) {
            return result;
        }
        if tracked {
            // Remember the outcome the `finally` must preserve across a
            // suspension of its own (an exception it has to re-raise).
            if let Some(run) = self.gen_run.as_mut() {
                if let Some(entry) = run.finally.iter_mut().find(|(id, _, _, _)| *id == node) {
                    entry.3 = result.as_ref().err().cloned();
                }
            }
        }
        let fin = self.exec_block_keyed(fin_key, finally, env);
        if Self::suspended(&fin) {
            // A `yield` inside `finally`: it stays owed until the frame
            // finishes or is closed; the resume path continues its remainder.
            return fin;
        }
        if tracked {
            if let Some(run) = self.gen_run.as_mut() {
                run.finally.retain(|(id, _, _, _)| *id != node);
            }
        }
        match fin {
            Ok(Control::Normal) => result,
            Ok(other) => Ok(other),
            Err(e) => Err(e),
        }
    }

    /// Whether an execution outcome is a `yield` suspension rather than a real
    /// result. `yield` unwinds as either `Control::Suspend` or the sentinel
    /// `NyxError::suspension()`, depending on how deep it is when it unwinds.
    fn suspended(result: &Result<Control, NyxError>) -> bool {
        match result {
            Ok(Control::Suspend) => true,
            Err(e) => e.is_suspension(),
            _ => false,
        }
    }

    /// Whether `key` names a block that is currently suspended.
    fn block_live(&self, key: BlockKey) -> bool {
        self.gen_run
            .as_ref()
            .is_some_and(|r| r.blocks.iter().any(|(k, _)| *k == key))
    }

    /// The `try` body, its `except` clauses, and its `else`: everything but
    /// `finally`. Re-entering a suspended one continues at the cursor.
    fn exec_try_core(
        &mut self,
        node: NodeId,
        body: &[Stmt],
        handlers: &[ExceptHandler],
        orelse: &[Stmt],
        env: &Env,
    ) -> Exec {
        let first = self.exec_block_keyed((node, 0), body, env);
        match first {
            Ok(Control::Normal) => self.exec_block_keyed((node, 0x10000), orelse, env),
            Ok(other) => Ok(other),
            // A `yield` is not an exception: it must pass every handler.
            Err(e) if e.is_suspension() => Err(e),
            // A `try` statement is either all `except` or all `except*`; the
            // parser rejects a mix, so the first clause decides the mode.
            Err(e) if handlers.first().is_some_and(|h| h.is_star) => {
                self.exec_except_star(node, handlers, env, Some(e))
            }
            Err(e) => {
                let mut handled = None;
                for (hi, h) in handlers.iter().enumerate() {
                    if self.handler_matches(h, &e, env)? {
                        let caught = self.error_to_value(&e);
                        // The frames collected while the exception unwound are
                        // attached where `traceback` can read them, as a list of
                        // `(file, line, function, column)` tuples, matching the
                        // order CPython prints (innermost call last).
                        if let Value::Instance(inst) = &caught {
                            if !e.trace.is_empty() {
                                let mut frames = Vec::new();
                                let path = self.file.path.clone();
                                let _ = &path;
                                for f in e.trace.iter().rev() {
                                    // The source line travels with the frame so
                                    // `traceback` can print it under the `File`
                                    // line, the way CPython's 3.11+ format does.
                                    frames.push(Value::tuple(vec![
                                        Value::str(&f.path),
                                        Value::Int(f.line as i64),
                                        Value::str(&f.function),
                                        Value::Int(f.column as i64),
                                        Value::str(&f.text),
                                        Value::Bool(f.is_call),
                                        Value::Int(f.end_column as i64),
                                    ]));
                                }
                                inst.borrow_mut()
                                    .attrs.borrow_mut().insert_str("__frames__", Value::list(frames));
                            }
                        }
                        if let Some(name) = &h.name {
                            env.define(name, caught.clone());
                        }
                        self.handling.push(caught);
                        let r = self.exec_block_keyed((node, 1 + hi as u32), &h.body, env);
                        if !Self::suspended(&r) {
                            self.handling.pop();
                        }
                        handled = Some(r);
                        break;
                    }
                }
                match handled {
                    Some(r) => r,
                    None => Err(e),
                }
            }
        }
    }

    /// `except*`: CPython's exception-group matching.
    ///
    /// The pending exception is normalised to a group (a naked exception is
    /// wrapped as `ExceptionGroup('', (exc,))`), then each clause in turn is
    /// evaluated against the *remaining* group: its type expression is
    /// evaluated only when that clause is reached, so a clause whose body
    /// raises never evaluates the clauses after it. Whatever each clause
    /// leaves behind becomes the input to the next one.
    ///
    /// At the end the pieces are merged as CPython's `_PyExc_PrepReraiseStar`
    /// does: exceptions raised and not handled are collected, a bare `raise`
    /// re-raises slots back into the original nesting, and a single leftover is
    /// raised as-is while several become a new group.
    fn exec_except_star(
        &mut self,
        node: NodeId,
        handlers: &[ExceptHandler],
        env: &Env,
        err: Option<NyxError>,
    ) -> Exec {
        // A clause body that suspended at a `yield` kept its merge state in
        // `run.star`; pick it up so the clauses after it still run.
        let saved = self.gen_run.as_mut().and_then(|r| {
            let pos = r.star.iter().position(|s| s.node == node)?;
            Some(r.star.remove(pos))
        });
        if let Some(state) = saved {
            return self.exec_except_star_from(node, handlers, env, state, None);
        }
        let err = err.expect("a fresh `except*` has a pending exception");
        let caught = self.error_to_value(&err);
        // A naked exception is wrapped into a one-member group for matching.
        // CPython binds that wrapper (not the original) to `as`, and a clause
        // that re-raises it hands the wrapper on; only a total non-match
        // re-raises the original unchanged.
        let was_group = group_members(&caught).is_some();
        let content = if was_group {
            caught.clone()
        } else {
            make_exception_group("", vec![caught.clone()], false)
        };
        let state = StarRun {
            node,
            content: content.clone(),
            was_group,
            remaining: Some(content),
            reraised: Vec::new(),
            raised: Vec::new(),
            matched_any: false,
            clause: 0,
            clause_matched: None,
        };
        self.exec_except_star_from(node, handlers, env, state, Some(err))
    }

    /// One pass of `except*` matching and merging, starting at `state.clause`.
    ///
    /// When `state.clause_matched` is set, that clause's body suspended at a
    /// `yield` on an earlier pass: the body is resumed, not re-matched, and
    /// the clauses after it still run.
    fn exec_except_star_from(
        &mut self,
        node: NodeId,
        handlers: &[ExceptHandler],
        env: &Env,
        mut state: StarRun,
        orig: Option<NyxError>,
    ) -> Exec {
        let pending = orig
            .as_ref()
            .map(|e| self.error_to_value(e))
            .unwrap_or_else(|| state.content.clone());
        let mut hi = state.clause;
        while hi < handlers.len() {
            let h = &handlers[hi];
            // Resume the suspended clause, or select this one.
            let matched = match state.clause_matched.take() {
                Some(matched) => matched,
                None => {
                    // The clause's type expression is evaluated here, in program
                    // order, and only when this clause is reached. That is why a
                    // clause whose body raises never evaluates the clauses after
                    // it, while a clause reached with nothing left still
                    // type-checks (CPython raises for `except* ExceptionGroup`
                    // even with no pending exception).
                    let names = match &h.ty {
                        Some(ty) => self.star_type_names(ty, env)?,
                        None => Vec::new(),
                    };
                    if names.iter().any(|n| self.name_is_exception_group(n)) {
                        let mut e = NyxError::type_error(
                            "catching ExceptionGroup with except* is not allowed. Use except instead.",
                        );
                        e.instance = Some(pending.clone());
                        return Err(e);
                    }
                    let Some(current) = state.remaining.clone() else {
                        // Everything has already been handled; only the type
                        // check above still applies to the clauses that follow.
                        hi += 1;
                        state.clause = hi;
                        continue;
                    };
                    let (matched, rest) = split_group_recursive(&current, &names, true);
                    let Some(matched) = matched else {
                        hi += 1;
                        state.clause = hi;
                        continue;
                    };
                    state.remaining = rest;
                    state.matched_any = true;
                    // CPython binds the matched subgroup, even for a naked
                    // exception (bound as `ExceptionGroup('', (exc,))`).
                    if let Some(bind) = &h.name {
                        env.define(bind, matched.clone());
                    }
                    self.handling.push(matched.clone());
                    self.star_handling += 1;
                    matched
                }
            };
            let r = self.exec_block_keyed((node, 1 + hi as u32), &h.body, env);
            if Self::suspended(&r) {
                // Leave `handling`/`star_handling` pushed for the frozen frame
                // and remember where the merge got to.
                state.clause = hi;
                state.clause_matched = Some(matched);
                if let Some(run) = self.gen_run.as_mut() {
                    run.star.push(state);
                }
                return r;
            }
            self.star_handling -= 1;
            self.handling.pop();
            match r {
                Ok(Control::Normal) => {}
                Ok(other) => return Ok(other),
                // A bare `raise` hands the slot back; it is not a new
                // exception the clause produced.
                Err(e) if e.star_reraise => {
                    state
                        .reraised
                        .push(e.instance.clone().unwrap_or_else(|| matched.clone()));
                }
                Err(e) => state.raised.push(self.error_to_value(&e)),
            }
            hi += 1;
            state.clause = hi;
        }
        // A naked exception no clause matched propagates unchanged.
        if !state.was_group && !state.matched_any {
            return match orig {
                Some(e) => Err(e),
                None => Err(self.value_to_error(&state.content)),
            };
        }
        // Rebuild the unhandled part of the original tree, keeping only what
        // no clause consumed plus the slots that were re-raised. This preserves
        // the original group's message, nesting, and member order.
        let leftover = {
            let mut keep: Vec<Value> = Vec::new();
            if let Some(rest) = &state.remaining {
                group_leaves(rest, &mut keep);
            }
            for piece in &state.reraised {
                group_leaves(piece, &mut keep);
            }
            group_projection(&state.content, &keep)
        };
        let mut pieces = state.raised;
        if let Some(left) = leftover {
            pieces.push(left);
        }
        match pieces.len() {
            0 => Ok(Control::Normal),
            1 => {
                let only = pieces.remove(0);
                Err(self.value_to_error(&only))
            }
            _ => {
                // Newly raised exceptions and re-raised slots merge into a
                // fresh group, as CPython's `_PyExc_PrepReraiseStar` does.
                let merged = make_exception_group("", pieces, true);
                Err(self.value_to_error(&merged))
            }
        }
    }

    /// The name of the class `v` denotes, when it is one `except*` can catch.
    fn class_name_of(&self, v: &Value) -> Option<String> {
        match v {
            Value::Builtin(b) => Some(b.name.to_string()),
            Value::Class(c) => Some(c.name.clone()),
            _ => None,
        }
    }

    /// Every class name a type expression denotes (one for a name, several for
    /// a tuple), rejecting anything that is not an exception class.
    fn star_type_names(&mut self, ty: &Expr, env: &Env) -> Result<Vec<String>, NyxError> {
        let v = self.eval(ty, env)?;
        let mut out = Vec::new();
        for item in match v {
            Value::Tuple(items) => items.as_ref().clone(),
            other => vec![other],
        } {
            match self.class_name_of(&item) {
                Some(n) => out.push(n),
                None => {
                    return Err(NyxError::type_error(
                        "catching classes that do not inherit from BaseException is not allowed",
                    ))
                }
            }
        }
        Ok(out)
    }

    /// Does `name` denote `BaseExceptionGroup` or one of its subclasses?
    fn name_is_exception_group(&self, name: &str) -> bool {
        name == "BaseExceptionGroup"
            || name == "ExceptionGroup"
            || builtin_name_is_subclass(name, "BaseExceptionGroup")
    }

    /// Record CPython's exception chaining: a `raise` inside an `except` block
    /// keeps the handled exception as `__context__`, while
    /// `raise ... from ...` sets `__cause__` (and `from None` suppresses the
    /// context display).
    /// Record the chain an exception carries. `cause` is `Some` whenever the
    /// `raise` had a `from` clause, including `from None`, which suppresses the
    /// implicit context rather than pretending no exception was in flight.
    /// CPython keeps `__context__` pointing at the active exception in every
    /// case; only `__suppress_context__` decides whether the report prints it.
    fn set_exception_chain(&self, value: &Value, cause: Option<&Value>) {
        let Value::Instance(inst) = value else {
            return;
        };
        // `__context__` is the exception the innermost handler is processing,
        // whether the `raise` names a cause, names `None`, or names nothing.
        let active = self.handling.last().cloned();
        let mut inst = inst.borrow_mut();
        if let Some(ctx) = active {
            // Never chain an exception to itself: CPython leaves
            // `__context__` alone in that case.
            if !is_identical(value, &ctx) {
                inst.attrs.borrow_mut().insert_str("__context__", ctx);
            }
        }
        // An explicit cause, including `from None`, always suppresses the
        // context in a printed traceback.
        if let Some(c) = cause {
            inst.attrs.borrow_mut().insert_str("__cause__", c.clone());
            inst.attrs.borrow_mut().insert_str("__suppress_context__", Value::Bool(true));
        }
    }

    /// The class name an exception value reports: `type(e).__name__`.
    pub fn exception_class_name(&self, v: &Value) -> String {
        match v {
            Value::Instance(inst) => inst.borrow().class.name.clone(),
            Value::Builtin(b) => b.name.to_string(),
            Value::Class(c) => c.name.clone(),
            other => other.type_name().to_string(),
        }
    }

    fn value_to_error(&mut self, v: &Value) -> NyxError {
        match v {
            // `raise ValueError` (the class itself) carries no message.
            Value::Builtin(b) if crate::value::BUILTIN_EXCEPTIONS.contains(&b.name) => {
                NyxError::new(b.name, "")
            }
            Value::Class(c) if inherits_builtin_exception(c) => NyxError::new(&c.name, ""),
            Value::Instance(inst) => {
                let (class, args, chain) = {
                    let inst = inst.borrow();
                    let mut chain = Vec::new();
                    collect_class_names(&inst.class, &mut chain);
                    let args = inst.attrs.borrow().get_str("args");
                    (inst.class.name.clone(), args, chain)
                };
                let mut err = NyxError::new(&class, exception_message(args));
                err.chain = chain;
                err.instance = Some(v.clone());
                err
            }
            Value::Str(s) => NyxError::new("RuntimeError", s.to_string()),
            _ => NyxError::new("RuntimeError", v.to_display()),
        }
    }

    fn error_to_value(&mut self, e: &NyxError) -> Value {
        // A raised user exception keeps its identity, so `except E as x` binds
        // the object CPython would bind (attributes and all).
        if let Some(value) = &e.instance {
            return value.clone();
        }
        // Built-in exceptions become real objects too: `e.args`, `str(e)`,
        // `repr(e)` and `type(e).__name__` all behave as in CPython, and a
        // later `raise e` still re-raises the same class.
        let class = builtin_exception_class(&e.class);
        let args = if let Some(args) = &e.args {
            args.clone()
        } else if e.message.is_empty() {
            Value::tuple(Vec::new())
        } else {
            Value::tuple(vec![Value::str(&e.message)])
        };
        class
            .attrs
            .borrow_mut()
            .insert("args".to_string(), args.clone());
        let mut attrs = crate::value::Dict::new();
        attrs.insert_str("args", args.clone());
        // `StopIteration.value` is the first constructor argument (the value a
        // generator body returned), matching CPython.
        if e.class == "StopIteration" {
            let value = match &args {
                Value::Tuple(items) if items.len() == 1 => items[0].clone(),
                _ => Value::None,
            };
            attrs.insert_str("value", value);
        }
        // `ModuleNotFoundError` adds `name` (the module that was missing) and
        // `msg` (the message without it), and leaves `path` as `None`.
        if e.class == "ModuleNotFoundError" {
            if let Some(name) = e.missing_module.as_ref() {
                attrs.insert_str("name", Value::str(name));
                attrs.insert_str(
                    "msg",
                    Value::str(format!("No module named '{}'", name).as_str()),
                );
                attrs.insert_str("path", Value::None);
            }
        }
        let attr_order = attrs.names();
        Value::Instance(Rc::new(RefCell::new(Instance {
            class,
            attrs: Rc::new(RefCell::new(attrs)),
            attr_order,
            builtin: None,
            native: None,
        })))
    }
}

/// `%` formatting for strings: `"%s-%d" % ("x", 3)`. A deliberately small,
/// well-defined subset; unsupported conversions are an error, not a guess.
/// The value a `%(key)s` conversion reads out of a mapping argument.
fn lookup_percent_key(mapping: &Value, key: &str) -> Result<Value, NyxError> {
    match mapping {
        Value::Dict(d) => {
            let entries = d.borrow();
            for (k, v) in entries.entries.iter() {
                if let Value::Str(ks) = k {
                    if ks.as_ref() == key {
                        return Ok(v.clone());
                    }
                }
            }
            Err(NyxError::key_error(key.to_string()))
        }
        // CPython's message names no type here, unlike the positional form.
        _ => Err(NyxError::type_error(
            "format requires a mapping".to_string(),
        )),
    }
}

fn percent_format(interp: &mut Interp, fmt: &str, values: &[Value]) -> Result<String, NyxError> {
    let mut out = String::new();
    let mut used = 0usize;
    let mut saw_key = false;
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        // `%(key)s` reads from the single mapping argument rather than
        // advancing a positional cursor.
        let mut key: Option<String> = None;
        if chars.peek() == Some(&'(') {
            chars.next();
            let mut name = String::new();
            loop {
                match chars.next() {
                    Some(')') => break,
                    Some(ch) => name.push(ch),
                    None => return Err(NyxError::value_error("incomplete format key")),
                }
            }
            saw_key = true;
            key = Some(name);
        }
        let mut spec = String::new();
        loop {
            match chars.next() {
                Some(next) => {
                    spec.push(next);
                    if next.is_alphabetic() || next == '%' {
                        break;
                    }
                }
                None => return Err(NyxError::value_error("incomplete format specifier")),
            }
        }
        let conversion = spec.chars().last().unwrap_or('s');
        if conversion == '%' {
            out.push('%');
            continue;
        }
        let owned;
        let value = match &key {
            Some(name) => {
                let mapping = values
                    .first()
                    .ok_or_else(|| NyxError::type_error("format requires a mapping".to_string()))?;
                owned = lookup_percent_key(mapping, name)?;
                &owned
            }
            None => {
                let v = values.get(used).ok_or_else(|| {
                    NyxError::type_error("not enough arguments for format string".to_string())
                })?;
                used += 1;
                v
            }
        };
        let flags = spec.get(..spec.len() - 1).unwrap_or("").to_string();
        // `%r` and `%a` format the `repr` of the value, so `"%r" % "b"` is
        // `'b'` with the quotes, while `%s` is the plain display form.
        let numeric = !matches!(conversion, 's' | 'r' | 'a' | 'c');
        let mut body = match conversion {
            // `%s` and `%r` go through the value's own methods, so a user
            // class sees its `__str__`/`__repr__` the way it does everywhere
            // else.
            's' => builtins::print_str(interp, value)?,
            // `%c` takes a one-character string or a code point.
            'c' => match value {
                Value::Str(s) if s.chars().count() == 1 => s.to_string(),
                Value::Int(_) | Value::Bool(_) | Value::Big(_) => {
                    let code = crate::value::as_bigint(value).unwrap_or_default();
                    match code.to_u32().and_then(char::from_u32) {
                        Some(c) => c.to_string(),
                        None => {
                            return Err(NyxError::value_error(format!(
                                "%c arg not in range(0x110000)"
                            )))
                        }
                    }
                }
                other => {
                    return Err(NyxError::type_error(format!(
                        "%c requires an int or a unicode character, not {}",
                        other.type_name()
                    )))
                }
            },
            'r' => builtins::repr_value(interp, value)?,
            'a' => builtins::ascii_value(interp, value)?,
            // `%d` accepts anything with `__index__`, which is how an
            // `IntEnum` member formats as the number it holds.
            'd' | 'i' => match int_from_index(interp, value) {
                Some(n) => n.to_string(),
                None => {
                    return Err(NyxError::type_error(format!(
                        "%{} format: a real number is required, not {}",
                        conversion,
                        value.type_name()
                    )))
                }
            },
            'f' | 'e' | 'E' => {
                let number = as_float(value)?;
                let precision = flags
                    .split('.')
                    .nth(1)
                    .and_then(|p| p.parse::<usize>().ok())
                    .unwrap_or(6);
                // CPython's `%e` pads the exponent to at least two digits
                // (`1.235e+04`), while Rust's `{:e}` writes `1.235e4`.
                let pad_exp = |text: String, upper: bool| -> String {
                    let marker = if upper { 'E' } else { 'e' };
                    match text.rfind(marker) {
                        Some(i) => {
                            let (head, tail) = text.split_at(i + 1);
                            let (sign, digits) = match tail.chars().next() {
                                Some(c @ ('+' | '-')) => {
                                    (c.to_string(), tail[c.len_utf8()..].to_string())
                                }
                                _ => ("+".to_string(), tail.to_string()),
                            };
                            format!("{}{}{:0>2}", head, sign, digits)
                        }
                        None => text,
                    }
                };
                match conversion {
                    'f' => format!("{:.*}", precision, number),
                    'E' => pad_exp(format!("{:.*E}", precision, number), true),
                    _ => pad_exp(format!("{:.*e}", precision, number), false),
                }
            }
            'x' | 'X' | 'o' => {
                let n = as_int(value)?;
                match conversion {
                    'x' => format!("{:x}", n),
                    'X' => format!("{:X}", n),
                    _ => format!("{:o}", n),
                }
            }
            other => {
                return Err(NyxError::value_error(format!(
                    "unsupported format character '{}'",
                    other
                )))
            }
        };
        // `%+d` and `% d` force a sign on a non-negative number.
        if numeric && !body.starts_with('-') {
            if flags.contains('+') {
                body.insert(0, '+');
            } else if flags.contains(' ') {
                body.insert(0, ' ');
            }
        }
        let width = flags
            .trim_start_matches(['-', '0', '+', ' '])
            .split('.')
            .next()
            .and_then(|w| w.parse::<usize>().ok());
        let padded = match width {
            Some(w) if body.chars().count() < w => {
                let pad = w - body.chars().count();
                let fill = if flags.contains('0') && !flags.contains('-') {
                    '0'
                } else {
                    ' '
                };
                if flags.contains('-') {
                    format!("{}{}", body, fill.to_string().repeat(pad))
                } else if fill == '0' {
                    // Zero padding follows the sign: `%+05d` is `+0005`.
                    let (sign, rest) = match body.chars().next() {
                        Some(c @ ('+' | '-' | ' ')) => {
                            (c.to_string(), body[c.len_utf8()..].to_string())
                        }
                        _ => (String::new(), body.clone()),
                    };
                    format!("{}{}{}", sign, fill.to_string().repeat(pad), rest)
                } else {
                    format!("{}{}", fill.to_string().repeat(pad), body)
                }
            }
            _ => body,
        };
        out.push_str(&padded);
    }
    if saw_key {
        // A mapping format never consumes the positional cursor, so any extra
        // argument is unreachable and CPython reports it instead.
        if values.len() > 1 {
            return Err(NyxError::type_error(
                "not all arguments converted during string formatting".to_string(),
            ));
        }
    } else if used < values.len() {
        return Err(NyxError::type_error(
            "not all arguments converted during string formatting".to_string(),
        ));
    }
    Ok(out)
}

/// The value a `b"%(key)s"` conversion reads out of a bytes mapping.
fn bytes_mapping_lookup(mapping: &Value, key: &[u8]) -> Result<Value, NyxError> {
    if let Value::Dict(d) = mapping {
        let entries = d.borrow();
        for (k, v) in entries.entries.iter() {
            if let Value::Bytes(kb) = k {
                if kb.as_ref().as_slice() == key {
                    return Ok(v.clone());
                }
            }
        }
    }
    Err(NyxError::key_error(
        String::from_utf8_lossy(key).into_owned(),
    ))
}

/// `bytes % args`: CPython's byte-string formatting. `%s`/`%b` insert bytes
/// verbatim, `%c` inserts one byte, and the numeric codes reuse the string
/// formatter.
fn bytes_percent_format(
    interp: &mut Interp,
    fmt: &[u8],
    values: &[Value],
) -> Result<Vec<u8>, NyxError> {
    let mut out: Vec<u8> = Vec::new();
    let mut used = 0usize;
    let mut saw_key = false;
    let mut i = 0usize;
    while i < fmt.len() {
        if fmt[i] != b'%' {
            out.push(fmt[i]);
            i += 1;
            continue;
        }
        i += 1;
        // `b"%(key)s"` reads from a bytes mapping, the same way the string
        // form feeds `lookup_percent_key`.
        let mut key: Option<Vec<u8>> = None;
        if i < fmt.len() && fmt[i] == b'(' {
            i += 1;
            let key_start = i;
            while i < fmt.len() && fmt[i] != b')' {
                i += 1;
            }
            if i >= fmt.len() {
                return Err(NyxError::value_error("incomplete format key"));
            }
            saw_key = true;
            key = Some(fmt[key_start..i].to_vec());
            i += 1;
        }
        let start = i;
        while i < fmt.len() && matches!(fmt[i], b'-' | b'+' | b' ' | b'#' | b'0') {
            i += 1;
        }
        while i < fmt.len() && fmt[i].is_ascii_digit() {
            i += 1;
        }
        if i < fmt.len() && fmt[i] == b'.' {
            i += 1;
            while i < fmt.len() && fmt[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i >= fmt.len() {
            return Err(NyxError::value_error("incomplete format"));
        }
        let conv = fmt[i];
        let spec = std::str::from_utf8(&fmt[start..=i]).unwrap_or("");
        i += 1;
        if conv == b'%' {
            out.push(b'%');
            continue;
        }
        let owned;
        let value = match &key {
            Some(k) => {
                let mapping = values
                    .first()
                    .ok_or_else(|| NyxError::type_error("format requires a mapping".to_string()))?;
                owned = bytes_mapping_lookup(mapping, k)?;
                &owned
            }
            None => {
                let v = values.get(used).ok_or_else(|| {
                    NyxError::type_error("not enough arguments for format string".to_string())
                })?;
                used += 1;
                v
            }
        };
        let text: Vec<u8> = match conv {
            // A `bytearray` inserts its bytes under `%s`/`%b` like `bytes`
            // does, rather than its `repr`.
            b's' | b'b' => match value {
                Value::Bytes(b) => b.as_ref().clone(),
                Value::ByteArray(b) => b.borrow().clone(),
                other => other.to_display().into_bytes(),
            },
            b'c' => match value {
                Value::Int(n) => {
                    if !(0..=255).contains(n) {
                        return Err(NyxError::new("OverflowError", "%c arg not in range(256)"));
                    }
                    vec![*n as u8]
                }
                Value::Bytes(b) if b.len() == 1 => b.as_ref().clone(),
                Value::ByteArray(b) if b.borrow().len() == 1 => b.borrow().clone(),
                _ => {
                    return Err(NyxError::type_error(
                        "%c requires an integer in range(256) or a single byte",
                    ))
                }
            },
            _ => percent_format(interp, &format!("%{}", spec), std::slice::from_ref(value))?
                .into_bytes(),
        };
        out.extend_from_slice(&text);
    }
    // A mapping format leaves the positional cursor at zero, so a second
    // argument is unreachable.
    if saw_key {
        if values.len() > 1 {
            return Err(NyxError::type_error(
                "not all arguments converted during string formatting".to_string(),
            ));
        }
    } else if used < values.len() {
        return Err(NyxError::type_error(
            "not all arguments converted during string formatting".to_string(),
        ));
    }
    Ok(out)
}

/// The count a sequence repetition uses.
///
/// A count that does not fit the machine word cannot size a buffer, and CPython
/// raises rather than truncating it: the integer is real, the allocation is not.
fn repeat_count(v: &Value) -> Result<Option<i64>, NyxError> {
    match v {
        Value::Bool(b) => Ok(Some(*b as i64)),
        Value::Int(n) => Ok(Some(*n)),
        Value::Big(b) => match b.to_i64() {
            Some(n) => Ok(Some(n)),
            None => Err(NyxError::new(
                "OverflowError",
                "cannot fit 'int' into an index-sized integer",
            )),
        },
        _ => Ok(None),
    }
}

/// `range`, `enumerate` and the repeat count of a sequence all accept an
/// object with `__index__`, so an `IntEnum` member such as
/// `calendar.Month.MARCH` works where a plain `int` does.
/// The exact integer a value stands for, following `__index__`.
///
/// `range` bounds and other places that only need an integer, not an index into
/// a machine-sized container, use this so an arbitrarily large bound survives.
pub fn as_index_value(interp: &mut Interp, v: &Value) -> Result<Value, NyxError> {
    if let Some(b) = crate::value::as_bigint(v) {
        return Ok(crate::value::int_value(b));
    }
    match index_of_value(interp, v) {
        Some(n) => Ok(Value::Int(n)),
        None => Err(NyxError::type_error(format!(
            "'{}' object cannot be interpreted as an integer",
            v.type_name()
        ))),
    }
}

pub fn as_index(interp: &mut Interp, v: &Value) -> Result<i64, NyxError> {
    match as_int(v) {
        Ok(n) => Ok(n),
        Err(e) => match index_of_value(interp, v) {
            Some(n) => Ok(n),
            None => Err(e),
        },
    }
}

/// The integer a value stands for, following `__index__`.
///
/// CPython accepts anything with `__index__` wherever an integer is required,
/// so an `IntEnum` member such as `calendar.Month.MARCH` works as a month
/// number. `None` means the value does not provide one.
pub fn index_of_value(interp: &mut Interp, v: &Value) -> Option<i64> {
    // Callers want a machine index, so an exact value that does not fit is
    // reported as "no index" and the caller raises its own error.
    int_from_index(interp, v).and_then(|b| b.to_i64())
}

/// The exact integer a value stands for, following `__index__`.
///
/// Unlike `index_of_value` this keeps the whole value, so a caller that
/// compares against a wide bound sees the real number. A value without an
/// `__index__` raises the same `TypeError` CPython does at that boundary.
pub fn index_of_exact(interp: &mut Interp, v: &Value) -> Result<BigInt, NyxError> {
    match int_from_index(interp, v) {
        Some(n) => Ok(n),
        None => Err(NyxError::type_error(format!(
            "'{}' object cannot be interpreted as an integer",
            v.type_name()
        ))),
    }
}

/// The integer a value stands for, following `__index__` and `__int__`.
///
/// `%d` accepts anything with `__index__`, so an `IntEnum` member formats as
/// the number it holds instead of raising.
fn int_from_index(interp: &mut Interp, v: &Value) -> Option<BigInt> {
    match v {
        Value::Int(_) | Value::Bool(_) | Value::Big(_) => crate::value::as_bigint(v),
        Value::Instance(_) => {
            for dunder in ["__index__", "__int__"] {
                if let Ok(f) = interp.get_attr(v, dunder) {
                    if let Ok(out) = interp.call_value(&f, Vec::new(), Vec::new()) {
                        // `%d` is exact, so a class whose `__index__` returns a
                        // value past the machine word formats in full.
                        if let Some(n) = crate::value::as_bigint(&out) {
                            return Some(n);
                        }
                    }
                }
            }
            match interp.builtin_payload_of(v) {
                Some(p) => crate::value::as_bigint(&p),
                _ => None,
            }
        }
        _ => None,
    }
}

pub fn as_int(v: &Value) -> Result<i64, NyxError> {
    match v {
        Value::Int(i) => Ok(*i),
        Value::Bool(b) => Ok(*b as i64),
        // A value outside the machine word cannot masquerade as an index, an
        // allocation size or a field width. The caller decided it needs an
        // `i64`; saying so is the only honest answer, and it is what CPython
        // does at the same boundaries (`IndexError`/`OverflowError`).
        Value::Big(b) => i64::try_from(b).map_err(|_| int_too_large()),
        _ => Err(NyxError::type_error(format!(
            "'{}' object cannot be interpreted as an integer",
            v.type_name()
        ))),
    }
}

/// The error CPython raises when it needs a machine integer and the value does
/// not fit, as an index into a sequence.
pub fn int_too_large() -> NyxError {
    NyxError::new(
        "OverflowError",
        "Python int too large to convert to C ssize_t",
    )
}

/// Reads a value as an arbitrary-precision integer, accepting `bool` because it
/// is an `int` subclass.
pub fn want_bigint(v: &Value) -> Result<BigInt, NyxError> {
    match v {
        Value::Int(i) => Ok(BigInt::from(*i)),
        Value::Big(b) => Ok(b.clone()),
        Value::Bool(b) => Ok(BigInt::from(*b as i64)),
        _ => Err(NyxError::type_error(format!(
            "'{}' object cannot be interpreted as an integer",
            v.type_name()
        ))),
    }
}

/// A shift count, which CPython accepts as any non-negative integer. A negative
/// count raises `ValueError`; one too large to fit a `usize` raises
/// `OverflowError` rather than being truncated.
pub fn shift_count(b: &BigInt) -> Result<usize, NyxError> {
    if b.is_negative() {
        return Err(NyxError::value_error("negative shift count"));
    }
    usize::try_from(b).map_err(|_| {
        NyxError::new("OverflowError", "shift count too large")
    })
}

/// `a << n` for an arbitrary-precision integer.
///
/// Python has no width limit, but the result has to fit in memory. A count that
/// would allocate more than a gigabyte of magnitude is refused with
/// `MemoryError`, which is what CPython eventually does, instead of aborting
/// the process.
pub fn shifted_left(a: &BigInt, n: usize) -> Result<BigInt, NyxError> {
    const MAX_SHIFT: usize = 8 * 1024 * 1024 * 1024;
    if n > MAX_SHIFT {
        return Err(NyxError::new("MemoryError", "shift count too large"));
    }
    Ok(a << n)
}

pub fn as_float(v: &Value) -> Result<f64, NyxError> {
    match v {
        Value::Int(i) => Ok(*i as f64),
        // A value beyond `f64`'s range widens to an infinity rather than
        // failing, which is what `float(10**400)` does in CPython.
        Value::Big(b) => Ok(crate::value::int_to_f64(&Value::Big(b.clone())).unwrap_or(f64::INFINITY)),
        Value::Float(f) => Ok(*f),
        Value::Bool(b) => Ok(*b as i64 as f64),
        _ => Err(NyxError::type_error(format!(
            "must be real number, not {}",
            v.type_name()
        ))),
    }
}

pub fn is_number(v: &Value) -> bool {
    matches!(
        v,
        Value::Int(_)
            | Value::Big(_)
            | Value::Float(_)
            | Value::Bool(_)
            | Value::Complex(_, _)
    )
}

pub fn is_identical(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::None, Value::None) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        // An integer is one object by value however it is stored, so `a is b`
        // for two equal large integers follows the same rule the small ones do.
        (Value::Big(x), Value::Big(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Bytes(x), Value::Bytes(y)) => x == y,
        // Two bytearrays are two objects even with equal contents, as with
        // every mutable built-in.
        (Value::ByteArray(x), Value::ByteArray(y)) => Rc::ptr_eq(x, y),
        (Value::Range(x1, x2, x3), Value::Range(y1, y2, y3)) => x1 == y1 && x2 == y2 && x3 == y3,
        (Value::Function(x), Value::Function(y)) => Rc::ptr_eq(x, y),
        (Value::Builtin(x), Value::Builtin(y)) => x.name == y.name,
        // Two built-in exception classes are one object per name. The runtime
        // mints a class on demand for a raised error, so without this
        // `type(a) is type(b)` for two `ValueError`s created on separate paths
        // would be false.
        (Value::Class(x), Value::Class(y))
            if BUILTIN_EXCEPTIONS.contains(&x.name.as_str())
                && BUILTIN_EXCEPTIONS.contains(&y.name.as_str()) =>
        {
            x.name == y.name
        }
        (Value::Class(x), Value::Class(y)) => Rc::ptr_eq(x, y),
        (Value::Instance(x), Value::Instance(y)) => Rc::ptr_eq(x, y),
        (Value::Tuple(x), Value::Tuple(y)) => Rc::ptr_eq(x, y),
        // The mutable containers compare by identity, not by contents:
        // `[1] is [1]` is False and `x[:] is x` is False even when the slice
        // has the same elements. Falling back to `eq_value` here made both
        // read True.
        (Value::List(x), Value::List(y)) => Rc::ptr_eq(x, y),
        (Value::Dict(x), Value::Dict(y)) => Rc::ptr_eq(x, y),
        (Value::Set(x), Value::Set(y)) => Rc::ptr_eq(x, y),
        (Value::FrozenSet(x), Value::FrozenSet(y)) => Rc::ptr_eq(x, y),
        (Value::Generator(x), Value::Generator(y)) => Rc::ptr_eq(x, y),
        (Value::BuiltinType(x), Value::BuiltinType(y)) => x == y,
        // `type(x) is list` compares the object `type()` returned with the
        // built-in name the program used, so the two spellings are one object.
        (Value::BuiltinType(x), Value::Builtin(y)) | (Value::Builtin(y), Value::BuiltinType(x)) => {
            &**x == y.name
        }
        // A built-in exception is one object however it is reached: the bare
        // name `ValueError` binds a built-in, while `type(e)` of a raised
        // exception yields the `Class` its instance carries. CPython has a
        // single class object behind both, so `et is ValueError` is true and
        // the idiom `__exit__` uses to pick what it suppresses works.
        (Value::Class(c), Value::Builtin(b)) | (Value::Builtin(b), Value::Class(c)) => {
            BUILTIN_EXCEPTIONS.contains(&&*b.name) && c.name == b.name
        }
        (Value::ClassMethod(x), Value::ClassMethod(y)) => Rc::ptr_eq(x, y),
        (Value::StaticMethod(x), Value::StaticMethod(y)) => Rc::ptr_eq(x, y),
        (Value::Property(x), Value::Property(y)) => Rc::ptr_eq(x, y),
        _ => std::mem::discriminant(a) == std::mem::discriminant(b) && a.eq_value(b),
    }
}

pub fn cmp_values(a: &Value, b: &Value) -> Option<Ordering> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Some(x.cmp(y)),
        // Every integer pair, and every integer/float pair, is compared
        // exactly. A large integer cannot be widened to `f64` without losing
        // bits, so the float is decomposed instead of the integer rounded.
        (Value::Int(x), Value::Big(y)) => Some(BigInt::from(*x).cmp(y)),
        (Value::Big(x), Value::Int(y)) => Some(x.cmp(&BigInt::from(*y))),
        (Value::Big(x), Value::Big(y)) => Some(x.cmp(y)),
        (Value::Big(x), Value::Float(y)) => crate::value::cmp_big_f64(x, *y),
        (Value::Float(x), Value::Big(y)) => {
            crate::value::cmp_big_f64(y, *x).map(std::cmp::Ordering::reverse)
        }
        (Value::Float(x), Value::Float(y)) => x.partial_cmp(y),
        (Value::Int(x), Value::Float(y)) => (*x as f64).partial_cmp(y),
        (Value::Float(x), Value::Int(y)) => x.partial_cmp(&(*y as f64)),
        (Value::Bool(x), Value::Bool(y)) => Some(x.cmp(y)),
        // `bool` is a subclass of `int`, so it orders by its numeric value:
        // `True < 2` and `sorted([True, False, 1, 0])` follow that.
        (Value::Bool(x), Value::Int(y)) => Some((*x as i64).cmp(y)),
        (Value::Int(x), Value::Bool(y)) => Some(x.cmp(&(*y as i64))),
        (Value::Bool(x), Value::Big(y)) => Some(BigInt::from(*x as i64).cmp(y)),
        (Value::Big(x), Value::Bool(y)) => Some(x.cmp(&BigInt::from(*y as i64))),
        (Value::Bool(x), Value::Float(y)) => (*x as i64 as f64).partial_cmp(y),
        (Value::Float(x), Value::Bool(y)) => x.partial_cmp(&(*y as i64 as f64)),
        (Value::Str(x), Value::Str(y)) => Some(x.cmp(y)),
        (Value::Bytes(x), Value::Bytes(y)) => Some(x.cmp(y)),
        // A bytearray orders by its contents, and compares to a `bytes` with
        // the same bytes, which is what CPython's buffer comparison does.
        (Value::ByteArray(x), Value::ByteArray(y)) => Some(x.borrow().cmp(&y.borrow())),
        (Value::ByteArray(x), Value::Bytes(y)) => Some(x.borrow().as_slice().cmp(y.as_slice())),
        (Value::Bytes(x), Value::ByteArray(y)) => Some(x.as_slice().cmp(y.borrow().as_slice())),
        (Value::List(x), Value::List(y)) => {
            let x = x.borrow();
            let y = y.borrow();
            seq_cmp(&x, &y)
        }
        (Value::Tuple(x), Value::Tuple(y)) => seq_cmp(x, y),
        _ => None,
    }
}

fn seq_cmp(a: &[Value], b: &[Value]) -> Option<Ordering> {
    for (x, y) in a.iter().zip(b.iter()) {
        match cmp_values(x, y)? {
            Ordering::Equal => continue,
            other => return Some(other),
        }
    }
    Some(a.len().cmp(&b.len()))
}

pub fn numeric(op: BinOp, l: &Value, r: &Value) -> Result<Value, NyxError> {
    if !is_number(l) || !is_number(r) {
        return Err(NyxError::type_error(format!(
            "unsupported operand type(s) for {}: '{}' and '{}'",
            op_symbol(op),
            l.type_name(),
            r.type_name()
        )));
    }
    let both_int = crate::value::is_int_value(l) && crate::value::is_int_value(r);
    if both_int {
        // Integer arithmetic is exact. The small case stays in the machine word
        // and only widens when the result actually leaves it, so ordinary code
        // keeps its allocation-free path.
        let a = want_bigint(l)?;
        let b = want_bigint(r)?;
        return int_arithmetic(op, a, b);
    }
    // A complex operand widens the other side, so `1 + 2j` is `(1+2j)`.
    if matches!(l, Value::Complex(_, _)) || matches!(r, Value::Complex(_, _)) {
        return complex_numeric(op, l, r);
    }
    let a = as_float(l)?;
    let b = as_float(r)?;
    match op {
        BinOp::Add => Ok(Value::Float(a + b)),
        BinOp::Sub => Ok(Value::Float(a - b)),
        BinOp::Mul => Ok(Value::Float(a * b)),
        BinOp::Div => {
            if b == 0.0 {
                Err(NyxError::zero_division())
            } else {
                Ok(Value::Float(a / b))
            }
        }
        BinOp::FloorDiv => {
            if b == 0.0 {
                Err(NyxError::zero_division())
            } else {
                Ok(Value::Float((a / b).floor()))
            }
        }
        BinOp::Mod => {
            if b == 0.0 {
                Err(NyxError::zero_division())
            } else {
                Ok(Value::Float(a - b * (a / b).floor()))
            }
        }
        BinOp::Pow => Ok(Value::Float(a.powf(b))),
        _ => Err(NyxError::runtime_error("unsupported float operator")),
    }
}

/// `+ - * / // % **` for two integers, exact and with Python's sign rules.
///
/// Floor division rounds towards minus infinity and the remainder takes the
/// sign of the divisor, which is not what Rust's `/` and `%` do for a negative
/// divisor, so both are derived from one rounding decision. Division that does
/// not divide exactly promotes to `float`, as it does in Python.
fn int_arithmetic(op: BinOp, a: BigInt, b: BigInt) -> Result<Value, NyxError> {
    let small = |x: BigInt| crate::value::int_value(x);
    match op {
        BinOp::Add => Ok(small(a + b)),
        BinOp::Sub => Ok(small(a - b)),
        BinOp::Mul => Ok(small(a * b)),
        BinOp::Div => {
            if b.is_zero() {
                return Err(NyxError::zero_division());
            }
            // True division is always a float, even for two exact integers.
            let fa = int_ratio_f64(&a);
            let fb = int_ratio_f64(&b);
            Ok(Value::Float(fa / fb))
        }
        BinOp::FloorDiv => {
            if b.is_zero() {
                return Err(NyxError::zero_division());
            }
            Ok(small(floor_div(&a, &b)))
        }
        BinOp::Mod => {
            if b.is_zero() {
                return Err(NyxError::zero_division());
            }
            Ok(small(floor_rem(&a, &b)))
        }
        BinOp::Pow => int_pow(a, b),
        _ => Err(NyxError::runtime_error("unsupported integer operator")),
    }
}

/// `a // b` for two machine-word integers, or `None` when the result would
/// leave the i64 range (the caller then widens to BigInt). `b` must be
/// non-zero.
#[inline]
fn int_floordiv_i64(a: i64, b: i64) -> Option<i64> {
    if a == i64::MIN && b == -1 {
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

/// `a % b` for two machine-word integers with Python's sign rule. `b` must be
/// non-zero.
#[inline]
fn int_mod_i64(a: i64, b: i64) -> Option<i64> {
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

/// The quotient rounded towards minus infinity.
fn floor_div(a: &BigInt, b: &BigInt) -> BigInt {
    let q = a / b;
    let r = a % b;
    // `r` takes the sign of `a` under truncating division; Python's remainder
    // takes the sign of `b`. The two differ exactly when `r` is non-zero and
    // the signs disagree.
    if !r.is_zero() && ((r.is_negative()) != (b.is_negative())) {
        q - 1
    } else {
        q
    }
}

/// The remainder whose sign follows the divisor.
fn floor_rem(a: &BigInt, b: &BigInt) -> BigInt {
    let r = a % b;
    if !r.is_zero() && ((r.is_negative()) != (b.is_negative())) {
        r + b
    } else {
        r
    }
}

/// `a ** b` for integers.
///
/// A non-negative exponent is exact, growing only as large as the result.
/// A negative exponent is a float reciprocal, matching Python, where
/// `2 ** -1` is `0.5`. A result too large to hold raises `MemoryError` rather
/// than exhausting the machine, and `0 ** 0` is `1` as Python requires.
fn int_pow(a: BigInt, b: BigInt) -> Result<Value, NyxError> {
    if b.is_negative() {
        if a.is_zero() {
            // CPython: 0 ** -n raises ZeroDivisionError; only
            // |base| == 1 maps to +/- zero/inf by the usual rule.
            return Err(crate::value::NyxError::zero_division());
        }
        let base = int_ratio_f64(&a);
        let exponent = b.to_i32().unwrap_or(i32::MIN);
        if exponent == i32::MIN {
            // Far beyond what an f64 exponent means: the result is a signed
            // zero or an infinity by the usual rule.
            return Ok(Value::Float(if base.abs() > 1.0 {
                if exponent < 0 { 0.0 } else { f64::INFINITY }
            } else {
                0.0
            }));
        }
        return Ok(Value::Float(base.powi(exponent)));
    }
    let Some(exp) = b.to_u32() else {
        return Err(NyxError::new(
            "MemoryError",
            "exponent too large to compute",
        ));
    };
    // The result's size is roughly `bit_length(a) * exp`, so a cheap estimate
    // refuses an allocation that could not fit before attempting it.
    let bits = a.bits().saturating_mul(exp as u64);
    if bits > 8 * 1024 * 1024 * 1024 {
        return Err(NyxError::new(
            "MemoryError",
            "result too large to compute",
        ));
    }
    Ok(crate::value::int_value(num_traits::Pow::pow(a, exp)))
}

/// The closest `f64` to `n`, saturating to an infinity outside its range.
fn int_ratio_f64(n: &BigInt) -> f64 {
    use num_traits::ToPrimitive;
    n.to_f64().unwrap_or_else(|| {
        if n.is_negative() {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }
    })
}

/// Reads a value as a complex pair, widening an int, float or bool.
pub fn as_complex(v: &Value) -> Result<(f64, f64), NyxError> {
    match v {
        Value::Complex(re, im) => Ok((*re, *im)),
        Value::Float(f) => Ok((*f, 0.0)),
        Value::Int(i) => Ok((*i as f64, 0.0)),
        Value::Big(b) => Ok((
            crate::value::int_to_f64(&Value::Big(b.clone())).unwrap_or(f64::INFINITY),
            0.0,
        )),
        Value::Bool(b) => Ok((*b as i64 as f64, 0.0)),
        other => Err(NyxError::type_error(format!(
            "complex() argument must be a string or a number, not '{}'",
            other.type_name()
        ))),
    }
}

/// `+`, `-`, `*`, `/` and `**` where at least one side is a complex. Ordering
/// and the bitwise operators are not defined for complex, so they raise the
/// same `TypeError` CPython does.
fn complex_numeric(op: BinOp, l: &Value, r: &Value) -> Result<Value, NyxError> {
    let (a, b) = (as_complex(l)?, as_complex(r)?);
    let pair = |re: f64, im: f64| Value::Complex(re, im);
    match op {
        BinOp::Add => Ok(pair(a.0 + b.0, a.1 + b.1)),
        BinOp::Sub => Ok(pair(a.0 - b.0, a.1 - b.1)),
        BinOp::Mul => Ok(pair(a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)),
        BinOp::Div => Ok(complex_div(a, b)),
        BinOp::Pow => {
            // `a ** b` is `exp(b * log(a))`, with a real base and an integral
            // exponent kept exact so `(1+2j) ** 2` does not lose precision.
            if b.1 == 0.0 && b.0.fract() == 0.0 && b.0.abs() <= 100.0 {
                let n = b.0 as i32;
                return Ok(complex_powi(a.0, a.1, n));
            }
            // CPython's `_Py_c_pow`: the magnitude is `pow(|a|, b.real)`, not
            // `exp(b.real * log(|a|))`. The two differ in the last bit, and the
            // corpus compares exact text, so the reference form is used.
            if a.0 == 0.0 && a.1 == 0.0 {
                if b.1 != 0.0 || b.0 < 0.0 {
                    return Err(NyxError::value_error("math domain error"));
                }
                return Ok(pair(0.0, 0.0));
            }
            let vabs = a.0.hypot(a.1);
            let mut len = vabs.powf(b.0);
            let at = a.1.atan2(a.0);
            let mut phase = at * b.0;
            if b.1 != 0.0 {
                len /= (at * b.1).exp();
                phase += b.1 * vabs.ln();
            }
            Ok(pair(len * phase.cos(), len * phase.sin()))
        }
        _ => Err(NyxError::type_error(format!(
            "unsupported operand type(s) for {}: '{}' and '{}'",
            op_symbol(op),
            l.type_name(),
            r.type_name()
        ))),
    }
}

/// Integral powers by squaring, so a negative exponent is an exact reciprocal
/// rather than an `inf` from repeated division.
fn complex_powi(re: f64, im: f64, n: i32) -> Value {
    if n == 0 {
        return Value::Complex(1.0, 0.0);
    }
    let (mut br, mut bi) = (re, im);
    let mut exp = n.unsigned_abs();
    let (mut ar, mut ai) = (1.0f64, 0.0f64);
    while exp > 0 {
        if exp & 1 == 1 {
            let nr = ar * br - ai * bi;
            let ni = ar * bi + ai * br;
            (ar, ai) = (nr, ni);
        }
        let sr = br * br - bi * bi;
        let si = 2.0 * br * bi;
        (br, bi) = (sr, si);
        exp >>= 1;
    }
    if n < 0 {
        // A negative exponent is the reciprocal, computed with the same
        // algorithm as `/` so the signs of a zero component match CPython.
        match complex_div((1.0, 0.0), (ar, ai)) {
            Value::Complex(re, im) => Value::Complex(re, im),
            other => other,
        }
    } else {
        Value::Complex(ar, ai)
    }
}

/// Smith's algorithm: scaling by the larger denominator component avoids the
/// overflow and spurious infinities of the naive cross-multiplied form.
fn complex_div(a: (f64, f64), b: (f64, f64)) -> Value {
    let (x, y) = a;
    let (c, d) = b;
    if c.abs() >= d.abs() {
        if c == 0.0 && d == 0.0 {
            return Value::Complex(x / c, y / d);
        }
        let ratio = d / c;
        let denom = c + d * ratio;
        Value::Complex((x + y * ratio) / denom, (y - x * ratio) / denom)
    } else {
        let ratio = c / d;
        let denom = c * ratio + d;
        Value::Complex((x * ratio + y) / denom, (y * ratio - x) / denom)
    }
}

/// The `(forward, reflected)` dunder pair CPython tries for a binary operator.
pub fn op_dunder_names(op: &BinOp) -> (&'static str, &'static str) {
    match op {
        BinOp::Add => ("__add__", "__radd__"),
        BinOp::Sub => ("__sub__", "__rsub__"),
        BinOp::Mul => ("__mul__", "__rmul__"),
        BinOp::Div => ("__truediv__", "__rtruediv__"),
        BinOp::FloorDiv => ("__floordiv__", "__rfloordiv__"),
        BinOp::Mod => ("__mod__", "__rmod__"),
        BinOp::Pow => ("__pow__", "__rpow__"),
        BinOp::BitAnd => ("__and__", "__rand__"),
        BinOp::BitOr => ("__or__", "__ror__"),
        BinOp::BitXor => ("__xor__", "__rxor__"),
        BinOp::LShift => ("__lshift__", "__rlshift__"),
        BinOp::RShift => ("__rshift__", "__rrshift__"),
        BinOp::MatMul => ("__matmul__", "__rmatmul__"),
    }
}

/// The `(forward, reflected)` dunder pair for an augmented assignment. The
/// reflected name is the in-place name as well, because a class that defines
/// only `__iadd__` still uses it when it is the right-hand operand's method.
fn inplace_dunder_names(op: &BinOp) -> (&'static str, &'static str) {
    match op {
        BinOp::Add => ("__iadd__", "__radd__"),
        BinOp::Sub => ("__isub__", "__rsub__"),
        BinOp::Mul => ("__imul__", "__rmul__"),
        BinOp::Div => ("__itruediv__", "__rtruediv__"),
        BinOp::FloorDiv => ("__ifloordiv__", "__rfloordiv__"),
        BinOp::Mod => ("__imod__", "__rmod__"),
        BinOp::Pow => ("__ipow__", "__rpow__"),
        BinOp::BitAnd => ("__iand__", "__rand__"),
        BinOp::BitOr => ("__ior__", "__ror__"),
        BinOp::BitXor => ("__ixor__", "__rxor__"),
        BinOp::LShift => ("__ilshift__", "__rlshift__"),
        BinOp::RShift => ("__irshift__", "__rrshift__"),
        BinOp::MatMul => ("__imatmul__", "__rmatmul__"),
    }
}

/// The source spelling of an augmented assignment operator, for its error.
fn aug_symbol(op: &BinOp) -> String {
    format!("{}=", op_symbol(*op))
}

pub fn op_symbol(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::FloorDiv => "//",
        BinOp::Mod => "%",
        BinOp::Pow => "**",
        BinOp::MatMul => "@",
        BinOp::BitAnd => "&",
        BinOp::BitOr => "|",
        BinOp::BitXor => "^",
        BinOp::LShift => "<<",
        BinOp::RShift => ">>",
    }
}

pub fn range_len(start: i64, stop: i64, step: i64) -> i64 {
    if step > 0 {
        if stop > start {
            (stop - start + step - 1) / step
        } else {
            0
        }
    } else if step < 0 {
        if start > stop {
            (start - stop - step - 1) / (-step)
        } else {
            0
        }
    } else {
        0
    }
}
fn exception_message(args: Option<Value>) -> String {
    match args {
        Some(Value::Tuple(items)) => match items.len() {
            0 => String::new(),
            1 => items[0].to_display(),
            _ => items
                .iter()
                .map(|v| v.to_display())
                .collect::<Vec<_>>()
                .join(", "),
        },
        Some(other) => other.to_display(),
        None => String::new(),
    }
}

/// Equality used by structural patterns: `==` semantics for scalars and
/// element-wise for containers.
fn values_equal(a: &Value, b: &Value) -> bool {
    a.eq_value(b)
}

/// Structural equality for the containers whose elements are compared with
/// `keys_equal`; everything else uses `eq_value`.
impl Interp {
    /// `==` for two values, honouring a user `__eq__` inside the `dict` and
    /// `set` containers. Anything else compares structurally, which is what
    /// `eq_value` already does and avoids re-entering `compare`.
    pub fn values_equal(&mut self, l: &Value, r: &Value) -> bool {
        // A subclass of a built-in compares equal to the equivalent plain
        // value, so `I(7) == 7` and `L([1]) == [1]` hold as they do in CPython.
        if matches!(l, Value::Instance(_)) || matches!(r, Value::Instance(_)) {
            if let (Some(lu), Some(ru)) = (builtin_payload(l), builtin_payload(r)) {
                if !matches!(lu, Value::Instance(_)) && !matches!(ru, Value::Instance(_)) {
                    return self.values_equal(&lu, &ru);
                }
            }
        }
        match (l, r) {
            (Value::Dict(a), Value::Dict(b)) => {
                let left = a.borrow().entries.clone();
                let right = b.borrow().entries.clone();
                if left.len() != right.len() {
                    return false;
                }
                for (k, v) in left.iter() {
                    let found = match self.dict_position(&right, k) {
                        Ok(pos) => pos.map(|pos| right[pos].1.clone()),
                        Err(_) => return false,
                    };
                    match found {
                        Some(other) => {
                            if !self.values_equal(v, &other) {
                                return false;
                            }
                        }
                        None => return false,
                    }
                }
                true
            }
            (Value::Set(_) | Value::FrozenSet(_), Value::Set(_) | Value::FrozenSet(_)) => {
                let left = l.set_members().unwrap_or_default();
                let right = r.set_members().unwrap_or_default();
                if left.len() != right.len() {
                    return false;
                }
                for x in left.iter() {
                    if !matches!(self.set_member(&right, x), Ok(true)) {
                        return false;
                    }
                }
                true
            }
            // A sequence compares element by element, so an instance inside a
            // tuple key gets its `__eq__` called just as a top-level key would.
            // `compare` is reused rather than `eq_value` because only `compare`
            // dispatches a user `__eq__`.
            (Value::Tuple(a), Value::Tuple(b)) => {
                if a.len() != b.len() {
                    return false;
                }
                for (x, y) in a.iter().zip(b.iter()) {
                    if !matches!(self.compare(CmpOp::Eq, x, y), Ok(true)) {
                        return false;
                    }
                }
                true
            }
            (Value::List(a), Value::List(b)) => {
                let left = a.borrow().clone();
                let right = b.borrow().clone();
                if left.len() != right.len() {
                    return false;
                }
                for (x, y) in left.iter().zip(right.iter()) {
                    if !matches!(self.compare(CmpOp::Eq, x, y), Ok(true)) {
                        return false;
                    }
                }
                true
            }
            _ => l.eq_value(r),
        }
    }
}

/// Match a built-in type pattern such as `str()`, `int()` or `object()`.
/// Returns `None` when `name` is not a built-in type name.
fn builtin_type_matches(name: &str, subject: &Value) -> Option<bool> {
    let matched = match name {
        "object" => true,
        "str" => matches!(subject, Value::Str(_)),
        "bytes" => matches!(subject, Value::Bytes(_)),
        // `bool` is a subclass of `int` in CPython.
        "int" => matches!(subject, Value::Int(_) | Value::Big(_) | Value::Bool(_)),
        "bool" => matches!(subject, Value::Bool(_)),
        "float" => matches!(subject, Value::Float(_)),
        "complex" => matches!(subject, Value::Complex(_, _)),
        "list" => matches!(subject, Value::List(_)),
        "tuple" => matches!(subject, Value::Tuple(_)),
        "dict" => matches!(subject, Value::Dict(_)),
        "set" => matches!(subject, Value::Set(_)),
        "frozenset" => matches!(subject, Value::FrozenSet(_)),
        "range" => matches!(subject, Value::Range(..) | Value::WideRange(_)),
        "type" => matches!(subject, Value::Class(_)),
        _ => return None,
    };
    Some(matched)
}

/// Is `class` equal to, or derived from, `target`?
/// Names of the built-in exception classes this tier ships.
fn is_builtin_exception_name(name: &str) -> bool {
    crate::value::BUILTIN_EXCEPTIONS.contains(&name)
}

/// True when `v` is an exception *instance* (not a class): what
/// `ExceptionGroup(...)` accepts as a member and what `raise` can raise.
pub fn is_exception_instance(v: &Value) -> bool {
    matches!(v, Value::Instance(i) if i.borrow().inherits_exception())
}

/// True when the value can be raised: an exception instance, class or the
/// built-in exception name.
fn is_exception_value(v: &Value) -> bool {
    match v {
        Value::Instance(i) => i.borrow().inherits_exception(),
        Value::Builtin(b) => crate::value::BUILTIN_EXCEPTIONS.contains(&b.name),
        Value::Class(c) => inherits_builtin_exception(c),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// EXCEPTION GROUPS (`except*`, `ExceptionGroup`)
//
// An `ExceptionGroup` is an ordinary exception instance that carries two extra
// attributes: `message` (a str) and `exceptions` (a tuple of member
// exceptions). `args` keeps the constructor arguments, so `repr()` prints
// `ExceptionGroup('m', [ValueError('a')])` when the caller passed a list and
// `ExceptionGroup('m', (ValueError('a'),))` when it passed a tuple, exactly as
// CPython's `BaseException_repr` renders `args`.
//
// The members themselves are never copied: splitting a group builds new
// *group* objects that reference the same leaf instances, so a handler's
// `e.exceptions[0] is original.exceptions[0]` holds, as it does in CPython.

/// The member exceptions of a group instance, or `None` when `v` is not a
/// group.
pub fn group_members(v: &Value) -> Option<Vec<Value>> {
    let Value::Instance(inst) = v else {
        return None;
    };
    let inst = inst.borrow();
    if !inst.is_exception_group() {
        return None;
    }
    let found = inst.attrs.borrow().get_str("exceptions");
    match found {
        Some(Value::Tuple(items)) => Some(items.as_ref().clone()),
        Some(Value::List(items)) => Some(items.borrow().clone()),
        _ => Some(Vec::new()),
    }
}

/// Build a `ExceptionGroup`/`BaseExceptionGroup` instance with `message` and
/// `members`. `as_list` controls only how `repr()` renders the second
/// argument: a synthesized group (implicit wrap, `except*` merge) mirrors the
/// tuple form, while `derive`/`split` keep the list form.
///
/// The concrete class follows CPython: an all-`Exception` group is an
/// `ExceptionGroup`, anything else is a `BaseExceptionGroup`.
pub fn make_exception_group(message: &str, members: Vec<Value>, as_list: bool) -> Value {
    let has_base = members.iter().any(|m| !is_plain_exception(m));
    let class_name = if has_base {
        "BaseExceptionGroup"
    } else {
        "ExceptionGroup"
    };
    let class = builtin_exception_class(class_name);
    let arg1 = if as_list {
        Value::list(members.clone())
    } else {
        Value::tuple(members.clone())
    };
    let mut attrs = crate::value::Dict::new();
    attrs.insert_str(
        "args",
        Value::tuple(vec![Value::str(message), arg1]),
    );
    attrs.insert_str("message", Value::str(message));
    attrs.insert_str("exceptions", Value::tuple(members));
    attrs.insert_str("__cause__", Value::None);
    attrs.insert_str("__context__", Value::None);
    attrs.insert_str("__traceback__", Value::None);
    attrs.insert_str("__suppress_context__", Value::Bool(false));
    let attr_order = attrs.names();
    Value::Instance(Rc::new(RefCell::new(Instance {
        class,
        attrs: Rc::new(RefCell::new(attrs)),
        attr_order,
        builtin: None,
        native: None,
    })))
}

/// True when the instance descends from `Exception` (so it may live inside an
/// `ExceptionGroup`; `BaseException`/`SystemExit` may not).
pub fn is_plain_exception(v: &Value) -> bool {
    let Value::Instance(inst) = v else {
        return false;
    };
    let class = Rc::clone(&inst.borrow().class);
    if class_is_subclass(&class, &builtin_exception_class("Exception")) {
        return true;
    }
    class_reaches_name(&class, "Exception")
}

/// Does `exc` match the exception class named `name` (or, when `spec` is a
/// tuple, any of its members)? `except*` evaluates its type expression to
/// either a class or a tuple of classes, like `except` does.
fn exc_matches_name(exc: &Value, names: &[String]) -> bool {
    let Value::Instance(inst) = exc else {
        return false;
    };
    let class = Rc::clone(&inst.borrow().class);
    names.iter().any(|name| {
        class_reaches_name(&class, name)
            || class.name == *name
            || builtin_name_is_subclass(&class.name, name)
    })
}

/// CPython's `split()`/`subgroup()` matcher: a leaf matches when its class
/// matches; a nested group is split recursively and only its matching part is
/// kept (with the original group's message restored).
///
/// Returns `(matched, rest)` where either side may be absent. Members keep
/// their identity, and a group whose members all match is returned unchanged
/// (this is what makes `g.split(Exception)[0] is g` true in CPython).
fn split_group_recursive(
    exc: &Value,
    names: &[String],
    want_rest: bool,
) -> (Option<Value>, Option<Value>) {
    if exc_matches_name(exc, names) {
        return (Some(exc.clone()), None);
    }
    let Some(members) = group_members(exc) else {
        return (None, if want_rest { Some(exc.clone()) } else { None });
    };
    let mut matched = Vec::new();
    let mut rest = Vec::new();
    for member in &members {
        let (m, r) = split_group_recursive(member, names, want_rest);
        if let Some(m) = m {
            matched.push(m);
        }
        if let Some(r) = r {
            rest.push(r);
        }
    }
    // A group whose members are all matched is the same object, not a copy.
    if matched.len() == members.len() && rest.is_empty() {
        return (Some(exc.clone()), None);
    }
    let message = group_message(exc);
    let match_part = if matched.len() == members.len() {
        Some(exc.clone())
    } else if matched.is_empty() {
        None
    } else {
        Some(make_exception_group(&message, matched, true))
    };
    let rest_part = if !want_rest || rest.is_empty() {
        None
    } else {
        Some(make_exception_group(&message, rest, true))
    };
    (match_part, rest_part)
}

/// The `message` attribute of a group instance.
fn group_message(v: &Value) -> String {
    let Value::Instance(inst) = v else {
        return String::new();
    };
    let inst = inst.borrow();
    let found = inst.attrs.borrow().get_str("message");
    match found {
        Some(Value::Str(s)) => s.to_string(),
        Some(other) => other.to_display(),
        None => String::new(),
    }
}

/// `group_message` for the builtins module, which lives in another file.
pub fn group_message_public(v: &Value) -> String {
    group_message(v)
}

/// `split`/`subgroup` entry point for the builtins module.
pub fn split_group_public(v: &Value, names: &[String]) -> (Option<Value>, Option<Value>) {
    split_group_recursive(v, names, true)
}

/// The leaf exceptions of a group, recursively, in order.
pub fn group_leaves(v: &Value, out: &mut Vec<Value>) {
    match group_members(v) {
        Some(members) => {
            for m in &members {
                group_leaves(m, out);
            }
        }
        None => out.push(v.clone()),
    }
}

/// Rebuild `orig` keeping only the leaves whose identity appears in `keep`,
/// mirroring CPython's `exception_group_projection`. Nested groups collapse
/// away when they contribute nothing, and a group with one member group left
/// is returned as that member.
fn group_projection(orig: &Value, keep: &[Value]) -> Option<Value> {
    let Some(members) = group_members(orig) else {
        // `Value::eq_value` compares instance identity, matching CPython's
        // pointer-set membership test.
        let hit = keep.iter().any(|k| k.eq_value(orig));
        return if hit { Some(orig.clone()) } else { None };
    };
    let kept: Vec<Value> = members
        .iter()
        .filter_map(|m| group_projection(m, keep))
        .collect();
    if kept.is_empty() {
        None
    } else if kept.len() == members.len() {
        Some(orig.clone())
    } else {
        Some(make_exception_group(&group_message(orig), kept, true))
    }
}

/// Base-class names of `class`, innermost first, including built-in bases.
pub fn collect_class_names_public(class: &Rc<Class>, out: &mut Vec<String>) {
    collect_class_names(class, out)
}

fn collect_class_names(class: &Rc<Class>, out: &mut Vec<String>) {
    for base in &class.bases {
        match base {
            Value::Class(c) => {
                out.push(c.name.clone());
                collect_class_names(c, out);
            }
            Value::Builtin(b) => out.push(b.name.to_string()),
            _ => {}
        }
    }
}

/// True when the class (or one of its bases) inherits a built-in exception.
fn inherits_builtin_exception(class: &Rc<Class>) -> bool {
    // A synthetic class for a built-in exception (`binascii.Error`,
    // `struct.error`, `re.error`) has no `Value::Builtin` bases: it records its
    // ancestors by name in `__nyx_builtin_base__`, so it has to be recognised
    // here or it would be constructed like an ordinary user class and reject
    // its arguments.
    if is_builtin_exception_name(&class.name) {
        return true;
    }
    if let Some(Value::List(names)) = class.attrs.borrow().get("__nyx_builtin_base__") {
        if !names.borrow().is_empty() {
            return true;
        }
    }
    for base in &class.bases {
        match base {
            Value::Builtin(b) => {
                if is_builtin_exception_name(b.name) {
                    return true;
                }
            }
            Value::Class(c) => {
                if is_builtin_exception_name(&c.name) || inherits_builtin_exception(c) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// The built-in types a user class may inherit from.
///
/// CPython lets a class subclass any of these and keeps the base's storage, so
/// an instance of a subclass is a real value of the base type. The remaining
/// built-in names are functions (`len`, `print`) or exception classes, which
/// already have their own inheritance path.
pub const BUILTIN_SUBCLASSABLE: &[&str] = &[
    "list",
    "dict",
    "str",
    "bytes",
    "tuple",
    "set",
    "frozenset",
    "int",
    "float",
    "complex",
];

/// The built-in value a class inherits from, if it inherits from one.
///
/// A `class L(list)` instance is a real list underneath, so `L()`, the
/// operations `list` supports and the base's methods all have to reach that
/// value. The first built-in in the MRO wins, which is the one `super()` would
/// find first.
pub fn builtin_base_of(class: &Rc<Class>) -> Option<Value> {
    let mut seen: Vec<*const Class> = Vec::new();
    fn walk(class: &Rc<Class>, seen: &mut Vec<*const Class>) -> Option<Value> {
        let ptr = Rc::as_ptr(class);
        if seen.contains(&ptr) {
            return None;
        }
        seen.push(ptr);
        for base in &class.bases {
            match base {
                Value::Builtin(b) => {
                    if BUILTIN_SUBCLASSABLE.contains(&&*b.name) {
                        return Some(Value::builtin_base(&b.name));
                    }
                }
                Value::Class(c) => {
                    if let Some(v) = walk(c, seen) {
                        return Some(v);
                    }
                }
                _ => {}
            }
        }
        None
    }
    walk(class, &mut seen)
}

/// The built-in value an operand stands for, when it is a subclass of one.
///
/// An ordinary value is its own payload, so an operator on two plain values
/// takes the same path as one where a built-in subclass was unwrapped. `None`
/// only when an instance holds no built-in value, which makes the caller fall
/// through to the usual error.
pub fn seed_empty(base: &Value) -> Value {
    match base {
        Value::List(_) => Value::list(Vec::new()),
        Value::Dict(_) => Value::dict(),
        Value::Str(_) => Value::str(""),
        Value::Bytes(_) => Value::bytes(Vec::new()),
        Value::Tuple(_) => Value::tuple(Vec::new()),
        Value::Set(_) => Value::set(Vec::new()),
        Value::FrozenSet(_) => Value::frozen_set(Vec::new()),
        Value::Int(_) => Value::Int(0),
        Value::Big(_) => Value::Int(0),
        Value::Float(_) => Value::Float(0.0),
        other => other.clone(),
    }
}

fn builtin_payload(v: &Value) -> Option<Value> {
    match v {
        Value::Instance(inst) => inst.borrow().builtin.clone(),
        other => Some(other.clone()),
    }
}

/// True when `class` is, or inherits from, a class called `name`.
///
/// `issubclass` accepts a name (a built-in like `Exception`) as its second
/// argument, and a user class may inherit from a built-in either as a
/// `Value::Builtin` base or through the `__nyx_builtin_base__` names of a
/// synthetic exception class, so all three routes are checked here.
pub fn class_reaches_name(class: &Rc<Class>, name: &str) -> bool {
    if class.name == name {
        return true;
    }
    if let Some(Value::List(names)) = class.attrs.borrow().get("__nyx_builtin_base__").cloned() {
        if names
            .borrow()
            .iter()
            .any(|n| matches!(n, Value::Str(s) if &**s == name))
        {
            return true;
        }
    }
    for base in &class.bases {
        match base {
            Value::Class(b) if class_reaches_name(b, name) => return true,
            Value::Builtin(b) if b.name == name => return true,
            Value::Builtin(b) if builtin_name_is_subclass(b.name, name) => return true,
            _ => {}
        }
    }
    false
}

pub fn class_is_subclass(class: &Rc<Class>, target: &Rc<Class>) -> bool {
    // Synthetic built-in classes are recreated on demand, so identity alone is
    // not enough: compare their names, but only for built-in exceptions, so two
    // unrelated user classes that happen to share a name stay distinct.
    if Rc::ptr_eq(class, target)
        || (class.name == target.name && is_builtin_exception_name(&class.name))
    {
        return true;
    }
    // A synthetic built-in exception class keeps its ancestors as names.
    let builtin_bases = class.attrs.borrow().get("__nyx_builtin_base__").cloned();
    if let Some(Value::List(names)) = builtin_bases {
        let hit = names
            .borrow()
            .iter()
            .any(|n| matches!(n, Value::Str(s) if &**s == target.name));
        if hit {
            return true;
        }
    }
    for base in &class.bases {
        match base {
            Value::Class(b) if class_is_subclass(b, target) => return true,
            // `class E(ValueError)` stores the base as a built-in name, so a
            // synthetic class stands in for the built-in hierarchy.
            Value::Builtin(b) => {
                if builtin_name_is_subclass(b.name, &target.name) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Parent of each built-in exception, as in CPython's hierarchy.
pub fn builtin_exception_base(name: &str) -> Option<&'static str> {
    Some(match name {
        "BaseException" => return None,
        "Exception" => "BaseException",
        "SystemExit" => "BaseException",
        "BaseExceptionGroup" => "BaseException",
        "ExceptionGroup" => "BaseExceptionGroup",
        "StopIteration"
        | "ArithmeticError"
        | "LookupError"
        | "RuntimeError"
        | "AttributeError"
        | "NameError"
        | "UnicodeError"
        | "SyntaxError"
        | "TypeError"
        | "ValueError"
        | "AssertionError"
        | "NotImplementedError"
        | "ImportError"
        | "re.error"
        | "OSError" => "Exception",
        "ZeroDivisionError" | "OverflowError" | "FloatingPointError" => "ArithmeticError",
        "IndexError" | "KeyError" => "LookupError",
        "ModuleNotFoundError" => "ImportError",
        "IndentationError" | "TabError" => "SyntaxError",
        "RecursionError" => "RuntimeError",
        "Warning" => "Exception",
        "UserWarning"
        | "DeprecationWarning"
        | "PendingDeprecationWarning"
        | "SyntaxWarning"
        | "RuntimeWarning"
        | "FutureWarning"
        | "ImportWarning"
        | "UnicodeWarning"
        | "BytesWarning"
        | "ResourceWarning"
        | "EncodingWarning" => "Warning",
        _ => "Exception",
    })
}

/// A stand-in class for a built-in exception name, used so `isinstance` and
/// `issubclass` can walk the built-in hierarchy. The ancestors are recorded in
/// `__nyx_builtin_base__` because a built-in class cannot be a `Value::Class`
/// base.
/// The object `__exit__` and `sys.exc_info` should see as an exception's type.
///
/// A runtime error carries only the class name, but `__exit__` implementations
/// call `issubclass(exc_type, ...)`, which needs a class object.
fn exception_type_value(name: &str) -> Value {
    if crate::value::BUILTIN_EXCEPTIONS.contains(&name) {
        Value::Class(builtin_exception_class(name))
    } else {
        Value::str(name)
    }
}

pub fn builtin_exception_class(name: &str) -> Rc<Class> {
    let class = Class {
        name: name.to_string(),
        qualname: name.to_string(),
        module: RefCell::new(String::new()),
        type_params: Vec::new(),
        bases: Vec::new(),
        attrs: RefCell::new(StrMap::default()),
        attr_order: RefCell::new(Vec::new()),
        slots: RefCell::new(Vec::new()),
        has_dict: RefCell::new(true),
        metaclass: RefCell::new(None),
        mro_cache: RefCell::new(None),
        plain_cache: Cell::new(0),
    };
    let mut bases = Vec::new();
    if name == "ExceptionGroup" {
        // CPython's MRO is `ExceptionGroup -> BaseExceptionGroup -> Exception
        // -> BaseException`, which a single-parent walk cannot express. The
        // linear list below answers every `issubclass`/`isinstance` query the
        // same way that MRO does.
        bases.push(Value::str("BaseExceptionGroup"));
        bases.push(Value::str("Exception"));
    }
    let mut current = name;
    while let Some(parent) = builtin_exception_base(current) {
        if !bases
            .iter()
            .any(|b| matches!(b, Value::Str(s) if &**s == parent))
        {
            bases.push(Value::str(parent));
        }
        current = parent;
    }
    class
        .attrs
        .borrow_mut()
        .insert("__nyx_builtin_base__".to_string(), Value::list(bases));
    Rc::new(class)
}

/// True when `sub` names the same built-in exception as, or a subclass of, `name`.
pub fn builtin_name_is_subclass(sub: &str, name: &str) -> bool {
    if name == "BaseException" {
        return BUILTIN_EXCEPTIONS.contains(&sub);
    }
    // Primitive built-in types form their own small hierarchy, which the
    // exception walk above cannot express: `bool` is an `int`, every type is an
    // `object`, and a name is always a subclass of itself.
    if sub == name || name == "object" {
        return builtin_type_name_exists(sub);
    }
    if (sub == "bool" && name == "int") || (sub == "int" && name == "float") {
        return true;
    }
    class_is_subclass(
        &builtin_exception_class(sub),
        &builtin_exception_class(name),
    )
}

/// Does `name` denote a built-in type this build knows about?
///
/// Used to keep `issubclass(1, object)`-style nonsense out while still letting
/// `issubclass(int, object)` answer `True`.
fn builtin_type_name_exists(name: &str) -> bool {
    is_builtin_type_name(name) || BUILTIN_EXCEPTIONS.contains(&name)
}

// ---------------------------------------------------------------------------
// GENERATORS
//
// A function whose body contains `yield` is a generator function: calling it
// binds the arguments and returns a `Value::Generator` without running the
// body, and the body starts at the first `next()`.
//
// A generator cannot keep the Rust stack of the recursive evaluator (`Value`
// holds `Rc`s, so it cannot run on its own thread) and it cannot re-run its
// body (`for x in g: yield x` would repeat side effects). So the body runs on
// the ordinary evaluator while it executes, and a `yield` freezes a `GenFrame`:
// the statement list, the index of the statement that yielded, the
// environment, and the position of every enclosing `for`/`while`.
//
// Resuming re-runs that statement. Nothing is repeated: evaluating a `yield`
// aborts the evaluation of its expression at once, so no operand before the
// `yield` was evaluated in the pass that suspended; evaluating them on resume
// is their first evaluation. Enclosing loops are re-entered at the position
// recorded in `LoopPos`, so they continue. Cleanup owed at the suspension
// (`finally`, `with`) is recorded and runs on close, on throw, or on
// completion, as CPython does.
// ---------------------------------------------------------------------------

impl LoopPos {
    fn node(&self) -> NodeId {
        match self {
            LoopPos::For { node, .. } => *node,
            LoopPos::ForGen { node, .. } => *node,
            LoopPos::While { node } => *node,
        }
    }
}

impl Interp {
    /// Take the recorded position of the loop with this node id, if the frame
    /// being resumed was suspended inside it.
    fn take_loop_pos(&mut self, node: NodeId) -> Option<LoopPos> {
        let run = self.gen_run.as_mut()?;
        let idx = run.loops.iter().position(|l| l.node() == node)?;
        // Every enclosing loop below this one has already finished; the frames
        // below it belong to the same statement, so keep them.
        Some(run.loops.remove(idx))
    }

    /// Evaluate a `yield` or `yield from` expression. It never returns
    /// normally: it records the yielded value and unwinds with a suspension.
    fn eval_yield(
        &mut self,
        value: Option<&Expr>,
        from: bool,
        env: &Env,
    ) -> Result<Value, NyxError> {
        if self.gen_run.is_none() {
            return Err(NyxError::type_error(
                "'yield' outside of a generator function",
            ));
        }
        if from {
            let Some(inner) = value else {
                return Err(NyxError::type_error("'yield from' requires an iterable"));
            };
            return self.eval_yield_from(inner, env);
        }
        // A resumed `yield` raises the exception `throw()`/`close()` injected,
        // or evaluates to the value sent in.
        if let Some(e) = self.gen_run.as_mut().and_then(|r| r.throw.take()) {
            return Err(e);
        }
        if let Some(run) = self.gen_run.as_mut() {
            if let Some(sent) = run.resume.take() {
                return Ok(sent);
            }
        }
        let yielded = match value {
            Some(e) => self.eval(e, env)?,
            None => Value::None,
        };
        self.gen_run.as_mut().unwrap().yielded = Some(yielded);
        Err(NyxError::suspension())
    }

    /// `yield from it`: yield every item of `it`, remembering the iterator so
    /// a resume continues the delegation rather than restarting it.
    ///
    /// The value sent into the generator is forwarded to the delegate (as
    /// CPython's `yield from` does), so `yield from` over a generator that
    /// uses `send()` works. This tier does not model `StopIteration.value`, so
    /// an exhausted delegation evaluates to `None`.
    fn eval_yield_from(&mut self, inner: &Expr, env: &Env) -> Result<Value, NyxError> {
        let existing = self
            .gen_run
            .as_ref()
            .and_then(|r| r.yield_from_iter.clone());
        // A resumed delegation forwards the value sent in to the sub-iterator.
        let forwarded = if existing.is_some() {
            self.gen_run.as_mut().and_then(|r| r.resume.take())
        } else {
            None
        };
        let iter = match existing {
            Some(it) => it,
            None => {
                let v = self.eval(inner, env)?;
                let it = self.make_iterator(&v)?;
                self.gen_run.as_mut().unwrap().yield_from_iter = Some(it.clone());
                it
            }
        };
        let next = match (&iter, forwarded) {
            (Value::Generator(g), Some(v)) => {
                let g = Rc::clone(g);
                self.resume_generator(&g, Send::Value(v))?
            }
            (Value::Generator(g), None) => {
                let g = Rc::clone(g);
                self.resume_generator(&g, Send::Next)?
            }
            // A non-generator iterator has no `send`, so its `next` is used;
            // the value sent in is discarded, as CPython does for plain
            // iterators.
            _ => self.next_via_protocol(&iter)?,
        };
        match next {
            Some(item) => {
                self.gen_run.as_mut().unwrap().yielded = Some(item);
                Err(NyxError::suspension())
            }
            None => {
                if let Some(run) = self.gen_run.as_mut() {
                    run.yield_from_iter = None;
                }
                // The delegated iterator's completion value: a generator's
                // `return X` (CPython's `StopIteration.value`); `None` for
                // plain iterators.
                let value = match &iter {
                    Value::Generator(g) => g.borrow().returned.clone().unwrap_or(Value::None),
                    _ => Value::None,
                };
                Ok(value)
            }
        }
    }

    /// The iterator a `for` loop or `yield from` drives.
    fn make_iterator(&mut self, v: &Value) -> Result<Value, NyxError> {
        if let Value::Generator(_) = v {
            return Ok(v.clone());
        }
        // A container has no `__next__`, so it has to be wrapped in the
        // runtime's sequence iterator; otherwise `yield from [1, 2]` would look
        // exhausted on its first step.
        self.make_builtin_iterator(v)
    }

    /// One `next()` on an iterator, or `None` when it is exhausted.
    fn iterator_next(&mut self, it: &Value) -> Result<Option<Value>, NyxError> {
        if let Value::Generator(g) = it {
            let g = Rc::clone(g);
            return self.resume_generator(&g, Send::Next);
        }
        match self.next_via_protocol(it)? {
            Some(v) => Ok(Some(v)),
            None => Ok(None),
        }
    }

    /// `next()` for any iterator the tier supports, without materialising it.
    /// The iterator a `for` loop should advance one item at a time, if the
    /// value has one.
    ///
    /// A generator is its own iterator. A user object is one when it defines
    /// `__next__`, or when `__iter__` returns something other than the object
    /// itself. Everything else is not streamed: a container is already fully
    /// materialised, and an object that only defines `__getitem__` has no
    /// marker for its end other than `IndexError`.
    pub(crate) fn streaming_iterator(&mut self, it: &Value) -> Option<Value> {
        match it {
            Value::Generator(_) => Some(it.clone()),
            Value::Instance(_) => {
                if self.get_attr(it, "__next__").is_ok() {
                    return Some(it.clone());
                }
                let method = self.get_attr(it, "__iter__").ok()?;
                let iterator = self.call_value(&method, Vec::new(), Vec::new()).ok()?;
                if is_identical(&iterator, it) {
                    None
                } else if matches!(iterator, Value::Generator(_))
                    || self.get_attr(&iterator, "__next__").is_ok()
                {
                    Some(iterator)
                } else {
                    // `__iter__` answered with a container rather than an
                    // iterator. Nothing here can advance it, so let the caller
                    // materialise it through `iter_values`.
                    None
                }
            }
            _ => None,
        }
    }

    pub(crate) fn next_via_protocol(&mut self, it: &Value) -> Result<Option<Value>, NyxError> {
        if let Value::Generator(g) = it {
            let g = Rc::clone(g);
            return self.resume_generator(&g, Send::Next);
        }
        if self.get_attr(it, "__next__").is_ok() {
            let next = self.get_attr(it, "__next__")?;
            return match self.call_value(&next, Vec::new(), Vec::new()) {
                Ok(v) => Ok(Some(v)),
                Err(e) if e.class == "StopIteration" && !e.is_suspension() => Ok(None),
                Err(e) => Err(e),
            };
        }
        Ok(None)
    }

    /// Start a generator function: arguments are bound now (CPython checks
    /// them at the call) and the body does not run.
    pub(crate) fn make_generator(
        &mut self,
        func: &Rc<Function>,
        args: Vec<Value>,
        kw: Vec<(String, Value)>,
    ) -> Result<Value, NyxError> {
        let env = Env::child(&func.closure);
        self.bind_params(func, args, kw, &env)?;
        Ok(Value::Generator(Rc::new(RefCell::new(Generator {
            func: Rc::clone(func),
            env,
            state: GenState::NotStarted,
            frame: None,
            thrown: None,
            returned: None,
        }))))
    }

    /// Resume `g`: run until it yields (`Ok(Some(v))`) or finishes
    /// (`Ok(None)`).
    pub fn resume_generator(
        &mut self,
        g: &Rc<RefCell<Generator>>,
        send: Send,
    ) -> Result<Option<Value>, NyxError> {
        let state = g.borrow().state;
        match state {
            GenState::Closed => {
                // An exhausted generator is just an empty iterator; the
                // callers that must raise `StopIteration` (the `__next__`
                // method, `send`) do so themselves. A `throw` still raises the
                // thrown exception at the call.
                return match send {
                    Send::Throw(e) => Err(e),
                    _ => Ok(None),
                };
            }
            GenState::Running => return Err(NyxError::value_error("generator already executing")),
            _ => {}
        }
        if state == GenState::NotStarted {
            match send {
                Send::Close => {
                    g.borrow_mut().state = GenState::Closed;
                    return Ok(None);
                }
                Send::Throw(e) => {
                    g.borrow_mut().state = GenState::Closed;
                    return Err(e);
                }
                _ => {}
            }
        }

        self.resume_value = match &send {
            Send::Value(v) => v.clone(),
            _ => Value::None,
        };

        // A suspended frame that is resumed (not thrown into) delivers this
        // value to the `yield` that suspended it.
        let delivers = matches!(send, Send::Next | Send::Value(_));

        // Restore the frame.
        let (env, body, index, frame) = if state == GenState::NotStarted {
            let b = g.borrow();
            (b.env.clone(), Rc::new(b.func.body.clone()), 0usize, None)
        } else {
            let frame = g.borrow_mut().frame.take();
            let env = g.borrow().env.clone();
            match frame {
                Some(f) => (env, Rc::clone(&f.body), f.index, Some(*f)),
                None => {
                    g.borrow_mut().state = GenState::Closed;
                    return Ok(None);
                }
            }
        };

        let saved_handling = std::mem::take(&mut self.handling);
        let saved_star_handling = std::mem::take(&mut self.star_handling);
        let saved_methods = std::mem::take(&mut self.active_method);
        let saved_current = self.current_generator.replace(Rc::clone(g));
        // The generator doing the resuming (if any) is paused while this one
        // runs, so its loop/`finally`/`yield from` bookkeeping is set aside and
        // put back afterwards. Without this a `yield from` inner generator
        // would clobber the outer generator's run state.
        let saved_gen_run = self.gen_run.take();
        self.gen_run = Some(GenRun::default());
        if let Some(f) = &frame {
            self.handling = f.handling.clone();
            self.star_handling = f.star_handling;
            self.active_method = f.methods.clone();
            let run = self.gen_run.as_mut().unwrap();
            run.loops = f.loops.clone();
            run.blocks = f.blocks.clone();
            run.finally = f.finally.clone();
            run.managers = f.managers.clone();
            run.yield_from_iter = f.yield_from_iter.clone();
            run.star = f.star.clone();
            if delivers {
                run.resume = Some(self.resume_value.clone());
            }
        }
        // `throw()` and `close()` resume the frozen frame with an exception
        // waiting at the suspended `yield`, so `try`/`except`/`finally` inside
        // the generator sees it exactly as CPython does.
        let injected = match &send {
            Send::Throw(e) => Some(e.clone()),
            Send::Close => Some(NyxError::new("GeneratorExit", "")),
            _ => None,
        };
        if let Some(e) = injected {
            if let Some(run) = self.gen_run.as_mut() {
                run.throw = Some(e);
            }
        }
        g.borrow_mut().state = GenState::Running;

        let result = self.run_frozen_body(g, body, index, env, frame);

        self.gen_run = saved_gen_run;
        self.current_generator = saved_current;
        self.handling = saved_handling;
        self.star_handling = saved_star_handling;
        self.active_method = saved_methods;
        result
    }

    /// Run a frame normally from statement `index`.
    fn run_frozen_body(
        &mut self,
        g: &Rc<RefCell<Generator>>,
        body: Rc<Vec<Stmt>>,
        index: usize,
        env: Env,
        frame: Option<GenFrame>,
    ) -> Result<Option<Value>, NyxError> {
        let _ = frame;
        match self.exec_generator_body(&body, index, &env) {
            Ok(Control::Suspend) => {
                // The frame was frozen by `exec_generator_body`.
                g.borrow_mut().state = GenState::Suspended;
                let yielded = self
                    .gen_run
                    .as_mut()
                    .and_then(|r| r.yielded.take())
                    .unwrap_or(Value::None);
                Ok(Some(yielded))
            }
            Ok(Control::Return(v)) => {
                // A `return` value becomes `StopIteration.value`, which a
                // `yield from` around this generator evaluates to.
                g.borrow_mut().returned = Some(v);
                let mut pending = Ok(());
                self.run_owed_cleanups(&mut pending)?;
                g.borrow_mut().state = GenState::Closed;
                match pending {
                    Ok(()) => Ok(None),
                    Err(e) => Err(e),
                }
            }
            Ok(_) => {
                // Finished: run any cleanup still owed, then close.
                let mut pending = Ok(());
                self.run_owed_cleanups(&mut pending)?;
                g.borrow_mut().state = GenState::Closed;
                match pending {
                    Ok(()) => Ok(None),
                    Err(e) => Err(e),
                }
            }
            Err(e) if e.is_suspension() => {
                g.borrow_mut().state = GenState::Suspended;
                let yielded = self
                    .gen_run
                    .as_mut()
                    .and_then(|r| r.yielded.take())
                    .unwrap_or(Value::None);
                Ok(Some(yielded))
            }
            Err(e) => {
                g.borrow_mut().state = GenState::Closed;
                Err(self.pep479(e))
            }
        }
    }

    /// Run a frame that is being thrown into: run its owed cleanup with the
    /// exception in flight, then close.
    #[allow(dead_code)]
    fn run_throwing(
        &mut self,
        g: &Rc<RefCell<Generator>>,
        body: Rc<Vec<Stmt>>,
        index: usize,
        env: Env,
        frame: Option<GenFrame>,
        err: NyxError,
    ) -> Result<Option<Value>, NyxError> {
        let _ = (&body, index, &env, frame);
        let is_close = err.class == "GeneratorExit";
        let mut pending: Result<(), NyxError> = Err(err);
        self.run_owed_cleanups(&mut pending)?;
        g.borrow_mut().state = GenState::Closed;
        match pending {
            Ok(()) => Ok(None),
            // `close()` swallows GeneratorExit once cleanup has run.
            Err(e) if is_close && e.class == "GeneratorExit" => Ok(None),
            Err(e) => Err(self.pep479(e)),
        }
    }

    /// PEP 479: a `StopIteration` escaping a generator body becomes
    /// `RuntimeError`, so iteration protocols cannot be confused with an
    /// exhausted generator.
    fn pep479(&self, e: NyxError) -> NyxError {
        if e.class == "StopIteration" {
            let mut err = NyxError::new("RuntimeError", "generator raised StopIteration");
            err.trace = e.trace.clone();
            return err;
        }
        e
    }

    /// Run the `finally` blocks and `with` exits the frame still owes, from the
    /// innermost out. `pending` is the exception (or success) in flight; an
    /// exception raised by a cleanup replaces it, as in CPython.
    fn run_owed_cleanups(&mut self, pending: &mut Result<(), NyxError>) -> Result<(), NyxError> {
        let Some(run) = self.gen_run.take() else {
            return Ok(());
        };
        let mut finally = run.finally;
        let mut managers = run.managers;
        let mut iter_finally = finally.len();
        let mut iter_managers = managers.len();
        while iter_finally > 0 || iter_managers > 0 {
            // CPython keeps one block stack; the two are interleaved there, so
            // run whichever was entered last. This tier tracks them separately
            // and runs all `finally` blocks after all `with` exits, which only
            // differs when a `with` is nested inside a `finally` (or back).
            if iter_finally > 0 {
                iter_finally -= 1;
                let (env, body) = {
                    let slot = std::mem::replace(
                        &mut finally[iter_finally],
                        (0, self.globals.clone(), Rc::new(Vec::new()), None),
                    );
                    (slot.1, slot.2)
                };
                match self.exec_block(&body, &env) {
                    Ok(_) => {}
                    Err(e) => {
                        *pending = Err(e);
                    }
                }
            } else {
                iter_managers -= 1;
                let ctx = managers.pop().unwrap().1;
                let exception = pending.as_ref().err().cloned();
                let mut result: Exec = match &exception {
                    Some(e) => Err(e.clone()),
                    None => Ok(Control::Normal),
                };
                self.exit_manager(&ctx, exception.as_ref(), &mut result)?;
                match result {
                    Ok(_) => *pending = Ok(()),
                    Err(e) => *pending = Err(e),
                }
            }
        }
        Ok(())
    }

    /// Run the body of `g` from statement `index`, freezing a frame if it
    /// suspends.
    fn exec_generator_body(&mut self, body: &Rc<Vec<Stmt>>, index: usize, env: &Env) -> Exec {
        let mut i = index;
        while i < body.len() {
            self.steps += 1;
            if self.steps > self.step_limit {
                return Err(NyxError::runtime_error(
                    "step limit exceeded; possible infinite loop",
                ));
            }
            let stmt = &body[i];
            match self.exec_stmt(stmt, env) {
                Ok(Control::Normal) => i += 1,
                Ok(Control::Suspend) => {
                    // A nested block (`for`/`while`/`try`/`with`) already
                    // propagated the suspension; freeze this statement so it
                    // re-enters the block, which continues in place.
                    self.freeze_frame(body, i, env);
                    return Ok(Control::Suspend);
                }
                Ok(other) => return Ok(other),
                Err(e) if e.is_suspension() => {
                    self.freeze_frame(body, i, env);
                    return Ok(Control::Suspend);
                }
                Err(e) => return Err(e),
            }
        }
        Ok(Control::Normal)
    }

    /// Store the frozen frame in the running generator.
    fn freeze_frame(&mut self, body: &Rc<Vec<Stmt>>, index: usize, env: &Env) {
        let Some(run) = self.gen_run.as_ref() else {
            return;
        };
        let frame = GenFrame {
            body: Rc::clone(body),
            index,
            env: env.clone(),
            loops: run.loops.clone(),
            blocks: run.blocks.clone(),
            finally: run.finally.clone(),
            managers: run.managers.clone(),
            methods: self.active_method.clone(),
            handling: self.handling.clone(),
            yield_from_iter: run.yield_from_iter.clone(),
            star: run.star.clone(),
            star_handling: self.star_handling,
        };
        if let Some(g) = &self.current_generator {
            g.borrow_mut().frame = Some(Box::new(frame));
        }
    }
}

/// How a generator is resumed.
#[derive(Clone)]
pub(crate) enum Send {
    /// `next(g)`: the suspended `yield` evaluates to `None`.
    Next,
    /// `g.send(v)`: it evaluates to `v`.
    Value(Value),
    /// `g.throw(e)`: `e` is raised at the `yield`.
    Throw(NyxError),
    /// `g.close()`: `GeneratorExit` is raised at the `yield`.
    Close,
}

impl Interp {
    /// The methods of a generator object.
    ///
    /// `close()` and `throw()` are supported, but a generator that has not
    /// started yet does not run its body for either, exactly as CPython.
    fn gen_method(
        &mut self,
        g: &Rc<RefCell<Generator>>,
        name: &str,
        args: Vec<Value>,
    ) -> Result<Value, NyxError> {
        let arity = |want: usize| -> Result<(), NyxError> {
            if args.len() == want {
                Ok(())
            } else {
                Err(NyxError::type_error(format!(
                    "{}(), takes {} argument{} ({} given)",
                    name,
                    want,
                    if want == 1 { "" } else { "s" },
                    args.len()
                )))
            }
        };
        match name {
            "__next__" | "__iter__" => {
                if name == "__iter__" {
                    arity(0)?;
                    // A generator is its own iterator.
                    return Ok(Value::Generator(Rc::clone(g)));
                }
                arity(0)?;
                match self.resume_generator(g, Send::Next)? {
                    Some(v) => Ok(v),
                    None => Err(self.generator_stop(g)),
                }
            }
            "send" => {
                arity(1)?;
                let v = args.into_iter().next().unwrap_or(Value::None);
                // CPython refuses to send a value into a generator that has
                // not started; sending `None` is the same as `next()`.
                if g.borrow().state == GenState::NotStarted && !matches!(v, Value::None) {
                    return Err(NyxError::type_error(
                        "can't send non-None value to a just-started generator",
                    ));
                }
                match self.resume_generator(g, Send::Value(v))? {
                    Some(v) => Ok(v),
                    None => Err(self.generator_stop(g)),
                }
            }
            "throw" => {
                if args.is_empty() || args.len() > 3 {
                    return Err(NyxError::type_error(format!(
                        "throw expected 1 to 3 arguments, got {}",
                        args.len()
                    )));
                }
                let err = self.value_to_error(&args[0]);
                if err.suspend {
                    return Err(err);
                }
                match self.resume_generator(g, Send::Throw(err))? {
                    Some(v) => Ok(v),
                    None => Err(self.generator_stop(g)),
                }
            }
            "close" => {
                arity(0)?;
                // CPython swallows `GeneratorExit` once cleanup has run; it is
                // a `RuntimeError` if the generator yields instead.
                match self.resume_generator(g, Send::Close) {
                    Ok(None) => Ok(Value::None),
                    Ok(Some(_)) => Err(NyxError::runtime_error("generator ignored GeneratorExit")),
                    Err(e) if e.class == "GeneratorExit" => Ok(Value::None),
                    Err(e) => Err(e),
                }
            }
            _ => Err(NyxError::attribute_error(format!(
                "'generator' object has no attribute '{}'",
                name
            ))),
        }
    }

    /// The `StopIteration` raised when a generator is exhausted. When the body
    /// returned a value, it is carried as `args`/`.value`, as CPython does.
    fn generator_stop(&self, g: &Rc<RefCell<Generator>>) -> NyxError {
        match g.borrow().returned.clone() {
            Some(v) => {
                let mut e = NyxError::new("StopIteration", "");
                e.args = Some(Value::tuple(vec![v]));
                e
            }
            None => NyxError::new("StopIteration", ""),
        }
    }

    /// `next(iterator)` and `next(iterator, default)`.
    pub fn builtin_next(&mut self, args: Vec<Value>) -> Result<Value, NyxError> {
        if args.is_empty() || args.len() > 2 {
            return Err(NyxError::type_error(format!(
                "next expected at most 2 arguments, got {}",
                args.len()
            )));
        }
        let target = &args[0];
        if let Value::Generator(g) = target {
            let g = Rc::clone(g);
            return match self.resume_generator(&g, Send::Next) {
                Ok(Some(v)) => Ok(v),
                Ok(None) => match args.get(1) {
                    Some(default) => Ok(default.clone()),
                    None => Err(self.generator_stop(&g)),
                },
                Err(e) => Err(e),
            };
        }
        let result = self.next_via_protocol(target);
        match result {
            Ok(Some(v)) => Ok(v),
            Ok(None) => match args.get(1) {
                // With a default, exhaustion is not an error.
                Some(default) => Ok(default.clone()),
                None => Err(NyxError::new("StopIteration", "")),
            },
            Err(e) => Err(e),
        }
    }
}
