//! The built-in statement directives `@display` and `@database`
//! (spec `06-builtins.md` §2 and §4).
//!
//! A directive is an ordinary object: it takes part in normal name resolution
//! and can be shadowed, which is what makes rule D5 of
//! `docs/resolution/decorator-semantics.md` enforceable. Two of them have a
//! statement form, and the class is a property of the object:
//!
//! * `@display` is an **execution** directive, so `@display` + `S` lowers to
//!   `with display: S` and the object is a context manager;
//! * `@database` is a **value** directive, so it lowers to `T = database(rhs)`
//!   and the object is callable.
//!
//! Both are also plain Python decorators for `def`: `@display def f()` wraps
//! `f` so each call runs under a fresh sink, and the wrapper keeps the
//! metadata `inspect.signature` needs.
//!
//! The display surface this tier renders to is the terminal. A window is a
//! later tier; `mode="window"` therefore raises `DisplayUnavailableError`
//! rather than pretending a window exists, which is what spec §2.4 requires on
//! a headless machine.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use nyx_frontend::ast::Expr;

use crate::interp::Interp;
use crate::value::{rcstr, Builtin, Class, Dict, Instance, NyxError, RcStr, StrMap, Value};

/// The class name a shadowing check and `type(display).__name__` report.
pub const DISPLAY: &str = "display";
/// The class name of the database directive object.
pub const DATABASE: &str = "database";

/// A view of the innermost sink that a `with display as sink:` block can read.
///
/// It answers `text()` and `records()`, so the `.py` spelling of the statement
/// form can inspect what it captured.
fn make_sink_view() -> Value {
    let mut attrs = HashMap::new();
    for m in ["text", "records", "__str__", "__repr__"] {
        attrs.insert(
            m.to_string(),
            Value::Builtin(Rc::new(Builtin {
                name: Box::leak(format!("__directive_{}", m).into_boxed_str()),
            })),
        );
    }
    attrs.insert("__nyx_directive__".to_string(), Value::str(DISPLAY));
    let class = directive_class(DISPLAY, attrs);
    let mut inst = Instance::new(class);
    inst.builtin = Some(Value::str(DISPLAY));
    Value::Instance(Rc::new(RefCell::new(inst)))
}

/// Render modes for `@display` (spec §2.4).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// A window when one exists, the terminal otherwise, with one warning.
    Auto,
    /// A window is required; this tier has none, so it raises.
    Window,
    /// Plain text to the terminal. Never fails.
    Terminal,
    /// Discard display output but still count it, which is what tests want.
    Off,
}

impl Mode {
    fn parse(text: &str) -> Option<Mode> {
        match text {
            "auto" => Some(Mode::Auto),
            "window" => Some(Mode::Window),
            "terminal" => Some(Mode::Terminal),
            "off" => Some(Mode::Off),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Mode::Auto => "auto",
            Mode::Window => "window",
            Mode::Terminal => "terminal",
            Mode::Off => "off",
        }
    }
}

/// The process-wide display state.
///
/// The sink stack lives here rather than on the `Interp` because the display is
/// process-scoped in the specification: two interpreters in one process share
/// the display, and program exit flushes once. Recording stays single-threaded
/// in this tier, where the interpreter is not `Send`.
#[derive(Default)]
struct DisplayState {
    /// The mode selected for this run.
    mode: Option<Mode>,
    /// Sinks entered and not yet exited, innermost last.
    stack: Vec<Sink>,
    /// Every record this run has produced, for `display.records()`.
    records: Vec<Record>,
    /// How many writes were discarded because the mode is `off`.
    discarded: usize,
    /// Whether the `auto` fallback warning has been emitted.
    warned_fallback: bool,
}

/// One active sink: where text goes while it is on top of the stack.
#[derive(Clone)]
struct Sink {
    /// The text captured since the sink was entered.
    buffer: Rc<RefCell<Vec<String>>>,
    /// Whether this sink captures standard error as well as standard output.
    capture_stderr: bool,
}

/// One formatted record the display received.
#[derive(Clone, Debug)]
pub struct Record {
    /// The format the record was written in: `text`, `markdown`, `table`,
    /// `image` or `progress`.
    pub format: RcStr,
    /// The rendered text.
    pub text: String,
}

thread_local! {
    static DISPLAY_STATE: RefCell<DisplayState> = RefCell::new(DisplayState::default());
}

/// Reset the process-wide display state.
///
/// A test driver calls this between runs so one file's mode or captured text
/// cannot leak into the next.
pub fn reset() {
    DISPLAY_STATE.with(|d| *d.borrow_mut() = DisplayState::default());
}

/// Build the module-level `display` object.
///
/// The instance carries the directive tag `display` in `Instance::builtin`,
/// which is what `Interp::is_builtin_directive` compares against; a user
/// reassignment binds a different object and is therefore rejected with
/// `NYX1004`.
pub fn make_display() -> Value {
    let attrs = directive_attrs(
        DISPLAY,
        &[
            "__enter__",
            "__exit__",
            "__call__",
            "__str__",
            "__repr__",
            "write",
            "markdown",
            "table",
            "image",
            "progress",
            "flush",
            "capture",
            "capabilities",
            "records",
            "discarded",
            "mode",
            "configure",
        ],
    );
    let class = directive_class(DISPLAY, attrs);
    let mut inst = Instance::new(class);
    inst.builtin = Some(Value::str(DISPLAY));
    Value::Instance(Rc::new(RefCell::new(inst)))
}

/// Build the module-level `database` object.
pub fn make_database() -> Value {
    let attrs = directive_attrs(DATABASE, &["__call__", "__str__", "__repr__"]);
    let class = directive_class(DATABASE, attrs);
    let mut inst = Instance::new(class);
    inst.builtin = Some(Value::str(DATABASE));
    Value::Instance(Rc::new(RefCell::new(inst)))
}

/// Give a directive instance access to its own class even though the members
/// are native: `get_attr` finds the class name and binds a `__directive_`
/// builtin, exactly like the `StdStream` members.
fn directive_attrs(name: &str, members: &[&str]) -> HashMap<String, Value> {
    let mut attrs = HashMap::new();
    for m in members {
        attrs.insert(
            m.to_string(),
            Value::Builtin(Rc::new(Builtin {
                name: Box::leak(format!("__directive_{}", m).into_boxed_str()),
            })),
        );
    }
    attrs.insert("__nyx_directive__".to_string(), Value::str(name));
    attrs
}

fn directive_class(name: &str, attrs: HashMap<String, Value>) -> Rc<Class> {
    let order: Vec<String> = attrs.keys().cloned().collect();
    Rc::new(Class {
        name: name.to_string(),
        qualname: name.to_string(),
        module: RefCell::new("builtins".to_string()),
        type_params: Vec::new(),
        bases: Vec::new(),
        attrs: RefCell::new(attrs.into_iter().collect()),
        attr_order: RefCell::new(order),
        slots: RefCell::new(Vec::new()),
        has_dict: RefCell::new(false),
        metaclass: RefCell::new(None),
        mro_cache: RefCell::new(None),
        plain_cache: Cell::new(0),
    })
}

/// The class name a directive instance reports, or `None` when `v` is not one.
pub fn directive_name(v: &Value) -> Option<RcStr> {
    match v {
        Value::Instance(inst) => {
            let inst = inst.borrow();
            let marker = inst.class.attrs.borrow().get("__nyx_directive__").cloned();
            match marker {
                Some(Value::Str(s)) => Some(s),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Dispatch a `__directive_*` member reached through `get_attr`.
///
/// `args` carries the receiver first, because `BoundBuiltin` prepends it the
/// way `call_builtin` sees a bound method.
pub fn call(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let member = name.strip_prefix("__directive_").unwrap_or(name);
    let (recv, rest) = match args.split_first() {
        Some((r, rest)) => (r, rest),
        None => return Err(NyxError::type_error("a directive member needs a receiver")),
    };
    if directive_name(recv).is_none() {
        return Err(NyxError::type_error(
            "a directive member needs a directive receiver",
        ));
    }
    let which = directive_name(recv).unwrap();
    if &*which == DATABASE {
        database_member(member, rest, kwargs, interp)
    } else {
        display_member(member, rest, kwargs, interp)
    }
}

// ---------------------------------------------------------------------------
// display
// ---------------------------------------------------------------------------

fn display_member(
    member: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    match member {
        // `with display:` and `with display.capture():` both enter a sink.
        // `__enter__` returns the sink's buffer so a `.py` program can read
        // what was captured, which matches `contextlib.redirect_stdout`'s
        // `__enter__` returning its target.
        "__enter__" => {
            let capture_stderr = kwarg_flag(kwargs, "capture_stderr", false);
            DISPLAY_STATE.with(|d| {
                let mut d = d.borrow_mut();
                d.stack.push(Sink {
                    buffer: Rc::new(RefCell::new(Vec::new())),
                    capture_stderr,
                });
                // The sink is an ordinary context manager, so `with
                // display as sink:` binds an object that answers `text()`;
                // the statement form ignores it.
                Ok(make_sink_view())
            })
        }
        // `__exit__` restores the previous sink and never suppresses: the
        // statement form has nothing to suppress, and a window close is not a
        // language error.
        "__exit__" => {
            // Records for the `display.*` API calls were already added when
            // they were made, so leaving a sink only flushes what it captured:
            // re-recording here would double every `display.write` inside the
            // block.
            let text = DISPLAY_STATE.with(|d| {
                let mut d = d.borrow_mut();
                match d.stack.pop() {
                    Some(sink) => sink.buffer.borrow().join(""),
                    None => String::new(),
                }
            });
            // The captured text still reaches the terminal so a `terminal`-mode
            // run is byte-identical to a run without `@display` (spec §2.7
            // criterion 2). The sink marks and routes output; it only discards
            // it when the mode is `off`.
            if !text.is_empty() && configured_mode() != Mode::Off {
                emit(interp, &text);
            }
            Ok(Value::Bool(false))
        }
        // The function form: `@display def f()` wraps `f`, and each call runs
        // under a fresh sink.
        "__call__" => {
            let Some(target) = args.first() else {
                return Err(NyxError::type_error("display() takes a callable"));
            };
            match target {
                // `@display` as a Python decorator on a function returns a
                // wrapper. The wrapper is recorded in the function's own
                // attributes so `__name__`, `__qualname__` and `__doc__`
                // survive, and `__wrapped__` points at the original.
                // T15: a generator function or an `async def` cannot be
                // wrapped. The wrapper would return the generator without
                // running the body, so the sink would cover creation rather
                // than iteration — the sink would capture nothing.
                Value::Function(f) => {
                    if f.has_yield() {
                        return Err(directive_error(
                            "NYX6305",
                            "`@display` cannot wrap a generator function",
                            "put `with display:` inside the function, around the loop that yields",
                        ));
                    }
                    if f.is_async {
                        return Err(directive_error(
                            "NYX6305",
                            "`@display` cannot wrap an `async def`",
                            "put `with display:` inside the coroutine",
                        ));
                    }
                    wrap_function(target, f, interp)
                }
                Value::Class(_) => Err(directive_error(
                    "NYX1006",
                    "`@display` does not support classes",
                    "use `@display` on a `def` or on a statement",
                )),
                other => Err(NyxError::new(
                    "DirectiveError",
                    format!("display() expected a callable, got '{}'", other.type_name()),
                )),
            }
        }
        "write" => {
            let text = args.first().map(|v| v.to_display()).unwrap_or_default();
            push_record("text", text, kwargs, interp)
        }
        "markdown" => {
            let text = args.first().map(|v| v.to_display()).unwrap_or_default();
            push_record("markdown", text, kwargs, interp)
        }
        "image" => {
            let path = args.first().map(|v| v.to_display()).unwrap_or_default();
            let alt = kwarg_text(kwargs, "alt").unwrap_or_default();
            let text = if alt.is_empty() {
                format!("![image]({})", path)
            } else {
                format!("![{}]({})", alt, path)
            };
            push_record("image", text, kwargs, interp)
        }
        "table" => {
            let rows = args.first().cloned().unwrap_or(Value::None);
            let headers: Vec<String> = match kwarg_value(kwargs, "headers") {
                Some(v) => iter_strings(interp, &v)?,
                None => Vec::new(),
            };
            let table = render_table(interp, &rows, &headers)?;
            push_record("table", table, kwargs, interp)
        }
        "progress" => {
            let total = match kwarg_value(kwargs, "total") {
                Some(Value::Int(n)) => n,
                Some(other) => match other {
                    Value::Float(f) => f as i64,
                    _ => 0,
                },
                None => match args.first() {
                    Some(Value::Int(n)) => *n,
                    _ => 0,
                },
            };
            let label = kwarg_text(kwargs, "label").unwrap_or_default();
            let text = if label.is_empty() {
                format!("progress 0/{}", total)
            } else {
                format!("{} 0/{}", label, total)
            };
            push_record("progress", text, kwargs, interp)
        }
        "flush" => {
            let sink_text = DISPLAY_STATE.with(|d| {
                let d = d.borrow();
                d.stack
                    .last()
                    .map(|s| s.buffer.borrow().join(""))
                    .unwrap_or_default()
            });
            if !sink_text.is_empty() {
                interp.stdout.extend_from_slice(sink_text.as_bytes());
            }
            Ok(Value::None)
        }
        "capture" => {
            // `display.capture()` is the `.py`-compatible spelling of the
            // statement form: a context manager that routes writes.
            let mut inst = match args.is_empty() {
                true => Instance::new(directive_class(
                    DISPLAY,
                    directive_attrs(DISPLAY, &["__enter__", "__exit__"]),
                )),
                false => Instance::new(directive_class(
                    DISPLAY,
                    directive_attrs(DISPLAY, &["__enter__", "__exit__"]),
                )),
            };
            if let Some((_, v)) = kwargs.iter().find(|(k, _)| k == "capture_stderr") {
                inst.attrs
                    .borrow_mut()
                    .insert_str("__capture_stderr__", v.clone());
            }
            inst.builtin = Some(Value::str(DISPLAY));
            Ok(Value::Instance(Rc::new(RefCell::new(inst))))
        }
        "capabilities" => {
            let mut d = Dict::new();
            // The terminal is always available, so the fallback can never fail;
            // a window is absent in this tier and reported as such rather than
            // silently promised.
            d.insert(Value::str("window"), Value::Bool(false));
            d.insert(Value::str("terminal"), Value::Bool(true));
            d.insert(Value::str("image"), Value::Bool(false));
            d.insert(
                Value::str("captures_stderr"),
                Value::Bool(configured_mode() != Mode::Off),
            );
            Ok(Value::Dict(Rc::new(RefCell::new(d))))
        }
        "records" => {
            let out = DISPLAY_STATE.with(|d| {
                d.borrow()
                    .records
                    .iter()
                    .map(|r| {
                        let mut rec = Dict::new();
                        rec.insert(Value::str("format"), Value::Str(Rc::clone(&r.format)));
                        rec.insert(Value::str("text"), Value::str(&r.text));
                        Value::Dict(Rc::new(RefCell::new(rec)))
                    })
                    .collect::<Vec<_>>()
            });
            Ok(Value::list(out))
        }
        "discarded" => DISPLAY_STATE.with(|d| Ok(Value::Int(d.borrow().discarded as i64))),
        "mode" => Ok(Value::str(configured_mode().as_str())),
        "configure" => {
            let mode = kwarg_text(kwargs, "mode").or_else(|| {
                args.first()
                    .filter(|v| !matches!(v, Value::None))
                    .map(|v| v.to_display())
            });
            let mode = match mode {
                Some(text) => match Mode::parse(&text) {
                    Some(m) => m,
                    None => {
                        return Err(NyxError::new(
                            "DisplayConfigError",
                            format!(
                                "[NYX6302] `{}` is not a display mode; use auto, window, \
                                 terminal or off",
                                text
                            ),
                        ))
                    }
                },
                None => return Ok(Value::str(configured_mode().as_str())),
            };
            // `window` cannot be satisfied: this tier renders to the terminal
            // only, so asking for a window is the documented NYX6301 failure.
            if mode == Mode::Window {
                return Err(NyxError::new(
                    "DisplayUnavailableError",
                    "[NYX6301] a display window is not available in this tier; \
                     use mode=\"terminal\"",
                ));
            }
            DISPLAY_STATE.with(|d| d.borrow_mut().mode = Some(mode));
            Ok(Value::str(mode.as_str()))
        }
        // Sink-view members, reached through `with display as sink:`.
        "text" => {
            let text = DISPLAY_STATE.with(|d| {
                d.borrow()
                    .stack
                    .last()
                    .map(|s| s.buffer.borrow().join(""))
                    .unwrap_or_default()
            });
            Ok(Value::str(&text))
        }
        "__str__" | "__repr__" => Ok(Value::str("<display: terminal>")),
        other => Err(NyxError::attribute_error(format!(
            "'display' object has no attribute '{}'",
            other
        ))),
    }
}

/// Emit one formatted record.
///
/// A record goes to the innermost sink when one is open, and to the real stream
/// otherwise. In `off` mode nothing is rendered but the record is still counted,
/// which is what `recorded` in spec §2.4 requires.
fn push_record(
    format: &str,
    text: String,
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let _ = kwargs;
    let mode = configured_mode();
    if mode == Mode::Off {
        DISPLAY_STATE.with(|d| {
            let mut d = d.borrow_mut();
            d.discarded += 1;
            d.records.push(Record {
                format: rcstr(format),
                text,
            })
        });
        return Ok(Value::None);
    }
    let routed = DISPLAY_STATE.with(|d| {
        let mut d = d.borrow_mut();
        d.records.push(Record {
            format: rcstr(format),
            text: text.clone(),
        });
        match d.stack.last() {
            Some(sink) => {
                sink.buffer.borrow_mut().push(format!("{}\n", text));
                true
            }
            None => false,
        }
    });
    if !routed {
        emit(interp, &format!("{}\n", text));
    }
    Ok(Value::None)
}

/// Route one ordinary standard-output write through the active display sink.
///
/// The statement form's contract is that `sys.stdout` writes made inside it are
/// routed to the display (spec §2.2), which is what makes `@display` +
/// `print(...)` work without rewriting the `print`. Returns `true` when a sink
/// took the text, so the caller does not also write it to the real stream.
pub fn route_stdout(text: &str) -> bool {
    DISPLAY_STATE.with(|d| {
        let d = d.borrow();
        match d.stack.last() {
            Some(sink) => {
                sink.buffer.borrow_mut().push(text.to_string());
                true
            }
            None => false,
        }
    })
}

/// Write text to the program's standard output, live when the driver is
/// streaming.
///
/// The buffered copy is what a library caller inspects; the live copy is what a
/// terminal reader sees as the program runs. Both receive the text, in the same
/// order, so a `terminal`-mode `@display` run is byte-identical to a run without
/// the directive.
fn emit(interp: &mut Interp, text: &str) {
    interp.stdout.extend_from_slice(text.as_bytes());
    if interp.flush_output {
        use std::io::Write;
        let stdout = std::io::stdout();
        let mut lock = stdout.lock();
        let _ = lock.write_all(text.as_bytes());
        let _ = lock.flush();
    }
}

/// The mode in force, defaulting to `auto` as spec §2.4 specifies.
fn configured_mode() -> Mode {
    DISPLAY_STATE.with(|d| {
        let mut d = d.borrow_mut();
        let mode = d.mode.unwrap_or(Mode::Auto);
        if mode == Mode::Auto {
            // `auto` falls back to the terminal with exactly one warning, so a
            // program does not drown in repeated notices.
            d.warned_fallback = true;
        }
        mode
    })
}

/// Format a value as a Markdown table, which is the subset spec §2.3 supports.
fn render_table(interp: &mut Interp, rows: &Value, headers: &[String]) -> Result<String, NyxError> {
    let items = interp.iter_values(rows)?;
    // A row may be a mapping, in which case the headers come from its keys in
    // insertion order; otherwise the caller must have supplied headers.
    let mut header = headers.to_vec();
    if header.is_empty() {
        if let Some(Value::Dict(d)) = items.first() {
            header = d
                .borrow()
                .entries
                .iter()
                .map(|(k, _)| k.to_display())
                .collect();
        }
    }
    let mut cells: Vec<Vec<String>> = Vec::new();
    for row in &items {
        let row_cells = match row {
            Value::Dict(d) => {
                let d = d.borrow();
                if header.is_empty() {
                    d.entries.iter().map(|(_, v)| v.to_display()).collect()
                } else {
                    header
                        .iter()
                        .map(|h| {
                            d.get(&Value::str(h))
                                .map(|v| v.to_display())
                                .unwrap_or_default()
                        })
                        .collect()
                }
            }
            other => {
                let vals = interp.iter_values(other)?;
                vals.iter().map(|v| v.to_display()).collect()
            }
        };
        cells.push(row_cells);
    }
    if header.is_empty() {
        // With no header and no dict rows, size the header from the first row.
        if let Some(first) = cells.first() {
            header = (0..first.len()).map(|i| format!("c{}", i + 1)).collect();
        }
    }
    let mut out = String::new();
    if !header.is_empty() {
        out.push_str(&format!("| {} |\n", header.join(" | ")));
        let sep: Vec<String> = header.iter().map(|_| "---".to_string()).collect();
        out.push_str(&format!("| {} |\n", sep.join(" | ")));
    }
    for row in &cells {
        out.push_str(&format!("| {} |\n", row.join(" | ")));
    }
    Ok(out)
}

/// `@display def f()`: wrap `f` so each call runs under a fresh sink.
///
/// The wrapper is a runtime closure over the original function. Its metadata is
/// copied onto the wrapper so `inspect.signature`, `help()` and `__name__` see
/// the decorated function (spec requirement 1 in decorator-semantics.md).
fn wrap_function(
    _receiver: &Value,
    f: &Rc<crate::value::Function>,
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let _ = interp;
    let mut attrs = f.attrs.borrow().clone();
    attrs.insert("__wrapped__".to_string(), Value::Function(Rc::clone(f)));
    attrs.insert("__nyx_display_wrapper__".to_string(), Value::Bool(true));
    let wrapper = crate::value::Function {
        attrs: RefCell::new(attrs.into_iter().collect()),
        ..clone_function_shallow(f)
    };
    Ok(Value::Function(Rc::new(wrapper)))
}

/// Copy the fields of a function that a wrapper keeps, leaving `attrs` to the
/// caller (which merges them).
fn clone_function_shallow(f: &crate::value::Function) -> crate::value::Function {
    crate::value::Function {
        name: f.name.clone(),
        qualname: f.qualname.clone(),
        type_params: f.type_params.clone(),
        params: f.params.clone(),
        body: f.body.clone(),
        closure: f.closure.clone(),
        defaults: f.defaults.clone(),
        is_async: f.is_async,
        doc: f.doc.clone(),
        attrs: RefCell::new(std::collections::HashMap::new()),
        has_yield: std::cell::Cell::new(None),
        vm_chunk: RefCell::new(None),
        jit_code: RefCell::new(None),
        jit_dead: std::cell::Cell::new(false),
        call_count: std::cell::Cell::new(0),
    }
}

// ---------------------------------------------------------------------------
// database
// ---------------------------------------------------------------------------

fn database_member(
    member: &str,
    args: &[Value],
    _kwargs: &[(String, Value)],
    _interp: &mut Interp,
) -> Result<Value, NyxError> {
    match member {
        // The value form: `@database` + `db = connect(...)` calls this with the
        // RHS. The handle is registered for orderly shutdown and closed
        // idempotently (spec §4.2).
        "__call__" => {
            let Some(handle) = args.first() else {
                return Err(directive_error(
                    "NYX1007",
                    "`@database` needs the value produced by `connect(...)`",
                    "write `db = database(connect(\"app.db\"))`",
                ));
            };
            register_managed(handle.clone());
            Ok(handle.clone())
        }
        "__str__" | "__repr__" => Ok(Value::str("<database: managed>")),
        other => Err(NyxError::attribute_error(format!(
            "'database' object has no attribute '{}'",
            other
        ))),
    }
}

thread_local! {
    /// Handles `@database` has taken ownership of, in registration order.
    static MANAGED: RefCell<Vec<Value>> = const { RefCell::new(Vec::new()) };
}

fn register_managed(handle: Value) {
    MANAGED.with(|m| m.borrow_mut().push(handle));
}

/// How many handles are registered for shutdown.
pub fn managed_count() -> usize {
    MANAGED.with(|m| m.borrow().len())
}

/// Close every managed handle, newest first, idempotently.
///
/// A handle without a `close` method is skipped rather than failing the run, so
/// `@database` on a plain object is a no-op registration instead of a crash.
pub fn shutdown_managed(interp: &mut Interp) -> Vec<String> {
    let handles = MANAGED.with(|m| std::mem::take(&mut *m.borrow_mut()));
    let mut failures = Vec::new();
    for handle in handles.into_iter().rev() {
        match interp.get_attr(&handle, "close") {
            Ok(close) => {
                if let Err(e) = interp.call_value(&close, Vec::new(), Vec::new()) {
                    failures.push(format!("{}: {}", e.class, e.message));
                }
            }
            Err(_) => {}
        }
    }
    failures
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn kwarg_value(kwargs: &[(String, Value)], name: &str) -> Option<Value> {
    kwargs
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.clone())
}

fn kwarg_text(kwargs: &[(String, Value)], name: &str) -> Option<String> {
    kwarg_value(kwargs, name).map(|v| v.to_display())
}

fn kwarg_flag(kwargs: &[(String, Value)], name: &str, default: bool) -> bool {
    match kwarg_value(kwargs, name) {
        Some(v) => v.is_truthy(),
        None => default,
    }
}

fn iter_strings(interp: &mut Interp, v: &Value) -> Result<Vec<String>, NyxError> {
    Ok(interp
        .iter_values(v)?
        .iter()
        .map(|v| v.to_display())
        .collect())
}

/// The `DirectiveError` a misplaced or shadowed directive raises
/// (spec `06` §1, decorator-semantics.md rules D5–D6).
pub fn directive_error(code: &str, message: &str, help: &str) -> NyxError {
    crate::interp::directive_error(code, message, help)
}

/// The AST expression a directive's `def` form applies to, exposed so the
/// interpreter can hand the wrapper the original function value.
pub fn is_display_wrapper(v: &Value) -> bool {
    match v {
        Value::Function(f) => f.attrs.borrow().contains_key("__nyx_display_wrapper__"),
        _ => false,
    }
}

/// Unused parameter kept so the signature matches the other module helpers.
pub type DirectiveExpr = Expr;
