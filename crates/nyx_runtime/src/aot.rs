//! Ahead-of-time compilation for the numeric subset of NYXO.
//!
//! `nyxo build --aot file.nyx` transpiles a program that stays inside a
//! documented scalar subset to C, compiles that C with clang (or another C
//! compiler named by `NYXO_CC`) and writes a standalone native executable.
//! The interpreter is not involved at run time: the produced binary contains
//! only the generated C and the small runtime below.
//!
//! The subset is deliberately small and checked at compile time. It supports:
//!
//! * integer, float, bool, string and `None` values;
//! * module-level functions (including recursion) and module-level variables;
//! * `+ - * / // %`, bitwise `& | ^ ~`, unary `- + not`, comparisons,
//!   `and`/`or`, `if` expressions;
//! * `if`/`elif`/`else`, `while`, `for i in range(...)`, `break`, `continue`,
//!   `return`, `pass`, assignments and augmented assignments;
//! * `print(...)` of scalar expressions and calls to user functions.
//!
//! Anything else (lists, dicts, classes, imports, exceptions, generators,
//! arbitrary-precision integers, ...) is rejected with a diagnostic instead of
//! being silently miscompiled. Integer arithmetic is checked: an overflow past
//! `i64` terminates the compiled program with an error rather than wrapping,
//! because BigInt promotion is outside the AOT subset.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use nyx_frontend::ast::*;
use nyx_frontend::source::{SourceFile, Span};

const RUNTIME: &str = r#"#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

typedef struct { int tag; int64_t i; double f; const char *s; } NxV;
/* tag: 0 int, 1 float, 2 bool, 3 str, 4 none */

static void nx_die(const char *msg) {
    fprintf(stderr, "AOT runtime error: %s\n", msg);
    exit(1);
}
static void nx_overflow(void) {
    nx_die("integer overflow outside the compiled numeric subset");
}
static inline NxV nx_int(int64_t v) { NxV r; r.tag = 0; r.i = v; r.f = 0.0; r.s = 0; return r; }
static inline NxV nx_float(double v) { NxV r; r.tag = 1; r.i = 0; r.f = v; r.s = 0; return r; }
static inline NxV nx_bool(int v) { NxV r; r.tag = 2; r.i = v ? 1 : 0; r.f = 0.0; r.s = 0; return r; }
static inline NxV nx_str(const char *v) { NxV r; r.tag = 3; r.i = 0; r.f = 0.0; r.s = v; return r; }
static inline NxV nx_none(void) { NxV r; r.tag = 4; r.i = 0; r.f = 0.0; r.s = 0; return r; }
static inline int nx_truthy(NxV v) {
    switch (v.tag) {
        case 0: return v.i != 0;
        case 1: return v.f != 0.0;
        case 2: return v.i != 0;
        case 3: return v.s && v.s[0] != 0;
        default: return 0;
    }
}
static inline double nx_as_f(NxV v) {
    if (v.tag == 1) return v.f;
    if (v.tag == 0 || v.tag == 2) return (double)v.i;
    nx_die("non-numeric value where a number was expected");
    return 0.0;
}
static inline int64_t nx_as_i(NxV v) {
    if (v.tag == 0 || v.tag == 2) return v.i;
    if (v.tag == 1) nx_die("float where an integer was expected");
    nx_die("non-numeric value where an integer was expected");
    return 0;
}
static inline NxV nx_add(NxV a, NxV b) {
    if (a.tag == 3 || b.tag == 3) nx_die("string operations are outside the compiled subset");
    if (a.tag == 1 || b.tag == 1) return nx_float(nx_as_f(a) + nx_as_f(b));
    int64_t r;
    if (__builtin_add_overflow(nx_as_i(a), nx_as_i(b), &r)) nx_overflow();
    return nx_int(r);
}
static inline NxV nx_sub(NxV a, NxV b) {
    if (a.tag == 1 || b.tag == 1) return nx_float(nx_as_f(a) - nx_as_f(b));
    int64_t r;
    if (__builtin_sub_overflow(nx_as_i(a), nx_as_i(b), &r)) nx_overflow();
    return nx_int(r);
}
static inline NxV nx_mul(NxV a, NxV b) {
    if (a.tag == 1 || b.tag == 1) return nx_float(nx_as_f(a) * nx_as_f(b));
    int64_t r;
    if (__builtin_mul_overflow(nx_as_i(a), nx_as_i(b), &r)) nx_overflow();
    return nx_int(r);
}
static inline NxV nx_div(NxV a, NxV b) {
    double y = nx_as_f(b);
    if (y == 0.0) nx_die("ZeroDivisionError: division by zero");
    return nx_float(nx_as_f(a) / y);
}
static inline NxV nx_floordiv(NxV a, NxV b) {
    if (a.tag == 1 || b.tag == 1) {
        double x = nx_as_f(a), y = nx_as_f(b);
        if (y == 0.0) nx_die("ZeroDivisionError: float floor division by zero");
        return nx_float(floor(x / y));
    }
    int64_t x = nx_as_i(a), y = nx_as_i(b);
    if (y == 0) nx_die("ZeroDivisionError: integer division or modulo by zero");
    if (x == INT64_MIN && y == -1) nx_overflow();
    int64_t q = x / y, r = x % y;
    if (r != 0 && ((r < 0) != (y < 0))) q -= 1;
    return nx_int(q);
}
static inline NxV nx_mod(NxV a, NxV b) {
    if (a.tag == 1 || b.tag == 1) {
        double x = nx_as_f(a), y = nx_as_f(b);
        if (y == 0.0) nx_die("ZeroDivisionError: float modulo");
        double r = fmod(x, y);
        if (r != 0.0 && ((r < 0) != (y < 0))) r += y;
        return nx_float(r);
    }
    int64_t x = nx_as_i(a), y = nx_as_i(b);
    if (y == 0) nx_die("ZeroDivisionError: integer division or modulo by zero");
    if (x == INT64_MIN && y == -1) return nx_int(0);
    int64_t r = x % y;
    if (r != 0 && ((r < 0) != (y < 0))) r += y;
    return nx_int(r);
}
static inline NxV nx_neg(NxV a) {
    if (a.tag == 1) return nx_float(-a.f);
    int64_t x = nx_as_i(a);
    if (x == INT64_MIN) nx_overflow();
    return nx_int(-x);
}
static inline NxV nx_pos(NxV a) {
    if (a.tag == 1) return a;
    return nx_int(nx_as_i(a));
}
static inline NxV nx_invert(NxV a) {
    if (a.tag == 1) nx_die("float invert is outside the compiled subset");
    return nx_int(~nx_as_i(a));
}
static inline NxV nx_not(NxV a) { return nx_bool(!nx_truthy(a)); }
static inline NxV nx_bitand(NxV a, NxV b) {
    if (a.tag == 1 || b.tag == 1) nx_die("float bitwise operation");
    return nx_int(nx_as_i(a) & nx_as_i(b));
}
static inline NxV nx_bitor(NxV a, NxV b) {
    if (a.tag == 1 || b.tag == 1) nx_die("float bitwise operation");
    return nx_int(nx_as_i(a) | nx_as_i(b));
}
static inline NxV nx_bitxor(NxV a, NxV b) {
    if (a.tag == 1 || b.tag == 1) nx_die("float bitwise operation");
    return nx_int(nx_as_i(a) ^ nx_as_i(b));
}
static inline int nx_cmp(NxV a, NxV b) {
    if (a.tag == 3 || b.tag == 3) {
        if (a.tag != 3 || b.tag != 3) nx_die("mixed string comparison");
        int c = strcmp(a.s, b.s);
        return c < 0 ? -1 : (c > 0 ? 1 : 0);
    }
    if (a.tag == 1 || b.tag == 1) {
        double x = nx_as_f(a), y = nx_as_f(b);
        return x < y ? -1 : (x > y ? 1 : 0);
    }
    int64_t x = nx_as_i(a), y = nx_as_i(b);
    return x < y ? -1 : (x > y ? 1 : 0);
}
static inline NxV nx_eq(NxV a, NxV b) { return nx_bool(nx_cmp(a, b) == 0); }
static inline NxV nx_ne(NxV a, NxV b) { return nx_bool(nx_cmp(a, b) != 0); }
static inline NxV nx_lt(NxV a, NxV b) { return nx_bool(nx_cmp(a, b) < 0); }
static inline NxV nx_le(NxV a, NxV b) { return nx_bool(nx_cmp(a, b) <= 0); }
static inline NxV nx_gt(NxV a, NxV b) { return nx_bool(nx_cmp(a, b) > 0); }
static inline NxV nx_ge(NxV a, NxV b) { return nx_bool(nx_cmp(a, b) >= 0); }

#ifdef _WIN32
#include <windows.h>
static double nx_perf_counter(void) {
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart / (double)freq.QuadPart;
}
#else
#include <time.h>
static double nx_perf_counter(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}
#endif
static inline NxV nx_to_int(NxV v) {
    if (v.tag == 1) {
        if (v.f != v.f || v.f >= 9223372036854775808.0 || v.f < -9223372036854775808.0)
            nx_die("cannot convert float to int");
        return nx_int((int64_t)v.f);
    }
    if (v.tag == 0 || v.tag == 2) return nx_int(v.i);
    nx_die("int() of this value is outside the compiled subset");
    return nx_int(0);
}
static inline NxV nx_to_float(NxV v) {
    if (v.tag == 1) return v;
    if (v.tag == 0 || v.tag == 2) return nx_float((double)v.i);
    nx_die("float() of this value is outside the compiled subset");
    return nx_float(0.0);
}

static void nx_print_float(double d) {
    if (d != d) { fputs("nan", stdout); return; }
    if (d == (1.0 / 0.0)) { fputs("inf", stdout); return; }
    if (d == (-1.0 / 0.0)) { fputs("-inf", stdout); return; }
    char buf[64];
    for (int prec = 1; prec <= 17; prec++) {
        snprintf(buf, sizeof buf, "%.*g", prec, d);
        if (strtod(buf, NULL) == d) break;
    }
    if (!strpbrk(buf, ".eE")) strcat(buf, ".0");
    fputs(buf, stdout);
}
static void nx_print(NxV v) {
    switch (v.tag) {
        case 0: printf("%lld", (long long)v.i); break;
        case 1: nx_print_float(v.f); break;
        case 2: fputs(v.i ? "True" : "False", stdout); break;
        case 3: fputs(v.s, stdout); break;
        default: fputs("None", stdout); break;
    }
}
"#;

fn line_of(file: &SourceFile, span: Span) -> usize {
    let end = (span.start as usize).min(file.text.len());
    file.text.as_bytes()[..end]
        .iter()
        .filter(|b| **b == b'\n')
        .count()
        + 1
}

fn cname(name: &str) -> String {
    let mut s = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            s.push(ch);
        } else {
            s.push('_');
        }
    }
    s
}

fn c_i64(v: i64) -> String {
    if v == i64::MIN {
        "(-INT64_C(9223372036854775807) - 1)".to_string()
    } else {
        format!("INT64_C({})", v)
    }
}

fn c_string(s: &str) -> String {
    let mut out = String::from("\"");
    for b in s.bytes() {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x20..=0x7e => out.push(b as char),
            other => out.push_str(&format!("\\{:03o}", other)),
        }
    }
    out.push('"');
    out
}

fn collect_targets(stmts: &[Stmt], out: &mut HashSet<String>) {
    for s in stmts {
        match &s.kind {
            StmtKind::Assign { targets, .. } => {
                for t in targets {
                    if let ExprKind::Name(n) = &t.kind {
                        out.insert(n.clone());
                    }
                }
            }
            StmtKind::AugAssign { target, .. } => {
                if let ExprKind::Name(n) = &target.kind {
                    out.insert(n.clone());
                }
            }
            StmtKind::If { body, orelse, .. } => {
                collect_targets(body, out);
                collect_targets(orelse, out);
            }
            StmtKind::While { body, orelse, .. } => {
                collect_targets(body, out);
                collect_targets(orelse, out);
            }
            StmtKind::For {
                target,
                body,
                orelse,
                ..
            } => {
                if let ExprKind::Name(n) = &target.kind {
                    out.insert(n.clone());
                }
                collect_targets(body, out);
                collect_targets(orelse, out);
            }
            _ => {}
        }
    }
}

struct Gen<'a> {
    file: &'a SourceFile,
    globals: &'a HashSet<String>,
    funcs: &'a HashMap<String, usize>,
    locals: HashSet<String>,
    /// Names bound to `time` functions by `from time import ...`.
    time_funcs: HashSet<String>,
    in_function: bool,
    loop_depth: usize,
    out: String,
    indent: usize,
}

impl<'a> Gen<'a> {
    fn err<T>(&self, span: Span, msg: &str) -> Result<T, String> {
        Err(format!("line {}: {}", line_of(self.file, span), msg))
    }

    fn line(&mut self, text: &str) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(text);
        self.out.push('\n');
    }

    fn name_ref(&self, name: &str, span: Span) -> Result<String, String> {
        if self.in_function && self.locals.contains(name) {
            return Ok(format!("v_{}", cname(name)));
        }
        if self.globals.contains(name) {
            return Ok(format!("g_{}", cname(name)));
        }
        if self.funcs.contains_key(name) {
            return self.err(
                span,
                &format!(
                    "function '{}' used as a value is outside the AOT subset",
                    name
                ),
            );
        }
        self.err(
            span,
            &format!("name '{}' is not defined in the AOT subset", name),
        )
    }

    fn lvalue(&self, name: &str) -> String {
        if self.in_function {
            format!("v_{}", cname(name))
        } else {
            format!("g_{}", cname(name))
        }
    }

    fn block(&mut self, stmts: &[Stmt]) -> Result<(), String> {
        for s in stmts {
            self.stmt(s)?;
        }
        Ok(())
    }

    fn stmt(&mut self, s: &Stmt) -> Result<(), String> {
        match &s.kind {
            StmtKind::FunctionDef { .. } => {
                if self.in_function {
                    self.err(
                        s.span,
                        "nested function definitions are outside the AOT subset",
                    )
                } else {
                    Ok(())
                }
            }
            StmtKind::Pass => {
                self.line(";");
                Ok(())
            }
            StmtKind::Import(names) => {
                for (module, alias) in names {
                    if module != "time" || alias.is_some() {
                        return self
                            .err(s.span, "only `import time` is supported by the AOT subset");
                    }
                }
                Ok(())
            }
            StmtKind::ImportFrom {
                module,
                names,
                level,
            } => {
                if module != "time" || *level != 0 {
                    return self.err(
                        s.span,
                        "only `from time import ...` is supported by the AOT subset",
                    );
                }
                for (name, alias) in names {
                    if alias.is_some()
                        || !matches!(name.as_str(), "perf_counter" | "monotonic" | "time")
                    {
                        return self.err(
                            s.span,
                            "only perf_counter/monotonic/time can be imported from time",
                        );
                    }
                    self.time_funcs.insert(name.clone());
                }
                Ok(())
            }
            StmtKind::Expr(e) => match &e.kind {
                ExprKind::Str(_) => Ok(()),
                ExprKind::Call { func, args, .. } => {
                    let ExprKind::Name(fname) = &func.kind else {
                        return self.err(e.span, "only calls to named functions are supported");
                    };
                    if args
                        .iter()
                        .any(|a| a.starred || a.double_starred || a.name.is_some())
                    {
                        return self.err(
                            e.span,
                            "keyword/starred arguments are outside the AOT subset",
                        );
                    }
                    if fname == "print" {
                        if args.is_empty() {
                            self.line("putchar('\\n');");
                            return Ok(());
                        }
                        for (i, a) in args.iter().enumerate() {
                            let v = self.expr(&a.value)?;
                            if i + 1 < args.len() {
                                self.line(&format!("nx_print({}); putchar(' ');", v));
                            } else {
                                self.line(&format!("nx_print({}); putchar('\\n');", v));
                            }
                        }
                        Ok(())
                    } else if let Some(&arity) = self.funcs.get(fname) {
                        if args.len() != arity {
                            return self.err(
                                e.span,
                                &format!(
                                    "{}() takes {} positional argument(s) but {} were given",
                                    fname,
                                    arity,
                                    args.len()
                                ),
                            );
                        }
                        let mut vals = Vec::new();
                        for a in args {
                            vals.push(self.expr(&a.value)?);
                        }
                        self.line(&format!("(void)fn_{}({});", cname(fname), vals.join(", ")));
                        Ok(())
                    } else {
                        self.err(
                            e.span,
                            &format!("call to '{}' is outside the AOT subset", fname),
                        )
                    }
                }
                _ => self.err(e.span, "expression statements are outside the AOT subset"),
            },
            StmtKind::Assign { targets, value } => {
                if targets.len() != 1 {
                    return self.err(s.span, "chained assignment is outside the AOT subset");
                }
                let ExprKind::Name(name) = &targets[0].kind else {
                    return self.err(s.span, "only assignment to a plain name is supported");
                };
                let rhs = self.expr(value)?;
                let lhs = self.lvalue(name);
                self.line(&format!("{} = {};", lhs, rhs));
                Ok(())
            }
            StmtKind::AugAssign { target, op, value } => {
                let ExprKind::Name(name) = &target.kind else {
                    return self.err(
                        s.span,
                        "only augmented assignment to a plain name is supported",
                    );
                };
                let helper = match op {
                    BinOp::Add => "nx_add",
                    BinOp::Sub => "nx_sub",
                    BinOp::Mul => "nx_mul",
                    BinOp::Div => "nx_div",
                    BinOp::FloorDiv => "nx_floordiv",
                    BinOp::Mod => "nx_mod",
                    BinOp::BitAnd => "nx_bitand",
                    BinOp::BitOr => "nx_bitor",
                    BinOp::BitXor => "nx_bitxor",
                    _ => {
                        return self
                            .err(s.span, "this augmented operator is outside the AOT subset")
                    }
                };
                let rhs = self.expr(value)?;
                let lhs = self.lvalue(name);
                self.line(&format!("{} = {}({}, {});", lhs, helper, lhs, rhs));
                Ok(())
            }
            StmtKind::If { cond, body, orelse } => {
                let c = self.expr(cond)?;
                self.line(&format!("if (nx_truthy({})) {{", c));
                self.indent += 1;
                self.block(body)?;
                self.indent -= 1;
                if orelse.is_empty() {
                    self.line("}");
                } else {
                    self.line("} else {");
                    self.indent += 1;
                    self.block(orelse)?;
                    self.indent -= 1;
                    self.line("}");
                }
                Ok(())
            }
            StmtKind::While { cond, body, orelse } => {
                if !orelse.is_empty() {
                    return self.err(s.span, "while/else is outside the AOT subset");
                }
                let c = self.expr(cond)?;
                self.line(&format!("while (nx_truthy({})) {{", c));
                self.indent += 1;
                self.loop_depth += 1;
                self.block(body)?;
                self.loop_depth -= 1;
                self.indent -= 1;
                self.line("}");
                Ok(())
            }
            StmtKind::For {
                target,
                iter,
                body,
                orelse,
                is_async,
            } => {
                if *is_async {
                    return self.err(s.span, "async for is outside the AOT subset");
                }
                if !orelse.is_empty() {
                    return self.err(s.span, "for/else is outside the AOT subset");
                }
                let ExprKind::Name(var) = &target.kind else {
                    return self.err(s.span, "only a plain name as the for target is supported");
                };
                let ExprKind::Call { func, args, .. } = &iter.kind else {
                    return self.err(s.span, "only `for ... in range(...)` is supported");
                };
                let ExprKind::Name(rname) = &func.kind else {
                    return self.err(s.span, "only `for ... in range(...)` is supported");
                };
                if rname != "range" || args.is_empty() || args.len() > 3 {
                    return self.err(s.span, "only `for ... in range(...)` is supported");
                }
                if args
                    .iter()
                    .any(|a| a.starred || a.double_starred || a.name.is_some())
                {
                    return self.err(
                        s.span,
                        "keyword/starred arguments are outside the AOT subset",
                    );
                }
                let mut bounds = Vec::new();
                for a in args {
                    bounds.push(self.expr(&a.value)?);
                }
                let (start, end, step) = match bounds.len() {
                    1 => (
                        "0".to_string(),
                        format!("nx_as_i({})", bounds[0]),
                        "1".to_string(),
                    ),
                    2 => (
                        format!("nx_as_i({})", bounds[0]),
                        format!("nx_as_i({})", bounds[1]),
                        "1".to_string(),
                    ),
                    _ => (
                        format!("nx_as_i({})", bounds[0]),
                        format!("nx_as_i({})", bounds[1]),
                        format!("nx_as_i({})", bounds[2]),
                    ),
                };
                let lhs = self.lvalue(var);
                self.line("{");
                self.indent += 1;
                self.line(&format!("int64_t __start = {};", start));
                self.line(&format!("int64_t __end = {};", end));
                self.line(&format!("int64_t __step = {};", step));
                self.line(
                    "if (__step == 0) nx_die(\"ValueError: range() arg 3 must not be zero\");",
                );
                self.line("for (int64_t __i = __start; __step > 0 ? __i < __end : __i > __end; __i += __step) {");
                self.indent += 1;
                self.line(&format!("{} = nx_int(__i);", lhs));
                self.loop_depth += 1;
                self.block(body)?;
                self.loop_depth -= 1;
                self.indent -= 1;
                self.line("}");
                self.indent -= 1;
                self.line("}");
                Ok(())
            }
            StmtKind::Return(value) => {
                if !self.in_function {
                    return self.err(s.span, "return outside a function");
                }
                match value {
                    Some(e) => {
                        let v = self.expr(e)?;
                        self.line(&format!("return {};", v));
                    }
                    None => self.line("return nx_none();"),
                }
                Ok(())
            }
            StmtKind::Break => {
                if self.loop_depth == 0 {
                    return self.err(s.span, "break outside a loop");
                }
                self.line("break;");
                Ok(())
            }
            StmtKind::Continue => {
                if self.loop_depth == 0 {
                    return self.err(s.span, "continue outside a loop");
                }
                self.line("continue;");
                Ok(())
            }
            _ => self.err(s.span, "this statement is outside the AOT numeric subset"),
        }
    }

    fn expr(&mut self, e: &Expr) -> Result<String, String> {
        match &e.kind {
            ExprKind::Int(IntLit::Small(v)) => Ok(format!("nx_int({})", c_i64(*v))),
            ExprKind::Int(IntLit::Large(_)) => self.err(
                e.span,
                "integer literals outside i64 are outside the AOT subset",
            ),
            ExprKind::Float(f) => Ok(format!("nx_float({:?})", f)),
            ExprKind::Bool(b) => Ok(format!("nx_bool({})", if *b { 1 } else { 0 })),
            ExprKind::Str(s) => Ok(format!("nx_str({})", c_string(s))),
            ExprKind::None => Ok("nx_none()".to_string()),
            ExprKind::Name(n) => self.name_ref(n, e.span),
            ExprKind::UnaryOp(op, inner) => {
                let v = self.expr(inner)?;
                let helper = match op {
                    UnaryOp::Neg => "nx_neg",
                    UnaryOp::Pos => "nx_pos",
                    UnaryOp::Not => "nx_not",
                    UnaryOp::Invert => "nx_invert",
                };
                Ok(format!("{}({})", helper, v))
            }
            ExprKind::BinOp(op, l, r) => {
                let helper = match op {
                    BinOp::Add => "nx_add",
                    BinOp::Sub => "nx_sub",
                    BinOp::Mul => "nx_mul",
                    BinOp::Div => "nx_div",
                    BinOp::FloorDiv => "nx_floordiv",
                    BinOp::Mod => "nx_mod",
                    BinOp::BitAnd => "nx_bitand",
                    BinOp::BitOr => "nx_bitor",
                    BinOp::BitXor => "nx_bitxor",
                    _ => return self.err(e.span, "this operator is outside the AOT subset"),
                };
                let a = self.expr(l)?;
                let b = self.expr(r)?;
                Ok(format!("{}({}, {})", helper, a, b))
            }
            ExprKind::BoolOp(kind, items) => {
                if items.is_empty() {
                    return self.err(e.span, "empty boolean operation");
                }
                self.boolop(*kind, items)
            }
            ExprKind::Compare(left, ops) => {
                if ops.len() != 1 {
                    return self.err(e.span, "chained comparisons are outside the AOT subset");
                }
                let (op, right) = &ops[0];
                let helper = match op {
                    CmpOp::Eq => "nx_eq",
                    CmpOp::NotEq => "nx_ne",
                    CmpOp::Lt => "nx_lt",
                    CmpOp::LtE => "nx_le",
                    CmpOp::Gt => "nx_gt",
                    CmpOp::GtE => "nx_ge",
                    _ => return self.err(e.span, "this comparison is outside the AOT subset"),
                };
                let a = self.expr(left)?;
                let b = self.expr(right)?;
                Ok(format!("{}({}, {})", helper, a, b))
            }
            ExprKind::IfExp(cond, a, b) => {
                let c = self.expr(cond)?;
                let x = self.expr(a)?;
                let y = self.expr(b)?;
                Ok(format!("(nx_truthy({}) ? {} : {})", c, x, y))
            }
            ExprKind::Call { func, args, .. } => {
                if args
                    .iter()
                    .any(|a| a.starred || a.double_starred || a.name.is_some())
                {
                    return self.err(
                        e.span,
                        "keyword/starred arguments are outside the AOT subset",
                    );
                }
                // time.perf_counter() / time.time() / time.monotonic()
                if let ExprKind::Attribute(obj, attr) = &func.kind {
                    if matches!(obj.kind, ExprKind::Name(ref n) if n == "time")
                        && matches!(attr.as_str(), "perf_counter" | "monotonic" | "time")
                        && args.is_empty()
                    {
                        return Ok("nx_float(nx_perf_counter())".to_string());
                    }
                    return self.err(e.span, "only time.* calls are supported on attributes");
                }
                let ExprKind::Name(fname) = &func.kind else {
                    return self.err(e.span, "only calls to named functions are supported");
                };
                if self.time_funcs.contains(fname) && args.is_empty() {
                    return Ok("nx_float(nx_perf_counter())".to_string());
                }
                if fname == "int" || fname == "float" {
                    if args.len() != 1 {
                        return self.err(e.span, "int()/float() take exactly one argument here");
                    }
                    let v = self.expr(&args[0].value)?;
                    let helper = if fname == "int" {
                        "nx_to_int"
                    } else {
                        "nx_to_float"
                    };
                    return Ok(format!("{}({})", helper, v));
                }
                let Some(&arity) = self.funcs.get(fname) else {
                    return self.err(
                        e.span,
                        &format!("call to '{}' is outside the AOT subset", fname),
                    );
                };
                if args.len() != arity {
                    return self.err(
                        e.span,
                        &format!(
                            "{}() takes {} positional argument(s) but {} were given",
                            fname,
                            arity,
                            args.len()
                        ),
                    );
                }
                let mut vals = Vec::new();
                for a in args {
                    vals.push(self.expr(&a.value)?);
                }
                Ok(format!("fn_{}({})", cname(fname), vals.join(", ")))
            }
            _ => self.err(e.span, "this expression is outside the AOT numeric subset"),
        }
    }

    fn boolop(&mut self, kind: BoolOpKind, items: &[Expr]) -> Result<String, String> {
        if items.len() == 1 {
            return self.expr(&items[0]);
        }
        let first = self.expr(&items[0])?;
        let rest = self.boolop(kind, &items[1..])?;
        Ok(match kind {
            BoolOpKind::And => {
                format!("({{ NxV _t = {}; nx_truthy(_t) ? {} : _t; }})", first, rest)
            }
            BoolOpKind::Or => format!("({{ NxV _t = {}; nx_truthy(_t) ? _t : {}; }})", first, rest),
        })
    }
}

fn param_list(params: &[Param], file: &SourceFile, span: Span) -> Result<String, String> {
    let mut out = Vec::new();
    for p in params {
        if !matches!(p.kind, ParamKind::Normal | ParamKind::PositionalOnly) {
            return Err(format!(
                "line {}: parameter '{}' uses a kind outside the AOT subset",
                line_of(file, span),
                p.name
            ));
        }
        if p.default.is_some() {
            return Err(format!(
                "line {}: default arguments are outside the AOT subset",
                line_of(file, span)
            ));
        }
        out.push(format!("NxV v_{}", cname(&p.name)));
    }
    Ok(out.join(", "))
}

fn find_cc() -> Option<String> {
    if let Ok(cc) = std::env::var("NYXO_CC") {
        let cc = cc.trim().to_string();
        if !cc.is_empty() {
            return Some(cc);
        }
    }
    for cand in ["x86_64-w64-mingw32-clang", "clang", "gcc", "cc"] {
        if Command::new(cand)
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            return Some(cand.to_string());
        }
    }
    None
}

/// Transpiles `file` to a complete C translation unit, or returns a
/// human-readable diagnostic when the program leaves the AOT subset.
pub fn transpile(file: &SourceFile) -> Result<String, String> {
    let parsed = nyx_frontend::parse(file);
    if !parsed.diagnostics.is_empty() {
        return Err(format!(
            "source has {} parse diagnostic(s); run `nyxo check` first",
            parsed.diagnostics.len()
        ));
    }
    let body = &parsed.module.body;
    let mut funcs: HashMap<String, usize> = HashMap::new();
    let mut defs: Vec<(&str, &[Param], &[Stmt], Span)> = Vec::new();
    for s in body {
        if let StmtKind::FunctionDef {
            name,
            params,
            body: fbody,
            decorators,
            is_async,
            type_params,
            returns,
        } = &s.kind
        {
            if *is_async || !decorators.is_empty() || !type_params.is_empty() || returns.is_some() {
                return Err(format!(
                    "line {}: function '{}' uses a feature outside the AOT numeric subset",
                    line_of(file, s.span),
                    name
                ));
            }
            if funcs.insert(name.clone(), params.len()).is_some() {
                return Err(format!(
                    "line {}: duplicate function '{}'",
                    line_of(file, s.span),
                    name
                ));
            }
            defs.push((name.as_str(), params.as_slice(), fbody.as_slice(), s.span));
        }
    }
    let mut globals: HashSet<String> = HashSet::new();
    collect_targets(body, &mut globals);
    for f in funcs.keys() {
        globals.remove(f);
    }

    let mut c_src = String::new();
    c_src.push_str(RUNTIME);
    c_src.push('\n');
    let mut gnames: Vec<&String> = globals.iter().collect();
    gnames.sort();
    for g in &gnames {
        c_src.push_str(&format!("static NxV g_{};\n", cname(g)));
    }
    for (name, params, _, span) in &defs {
        let plist = param_list(params, file, *span)?;
        c_src.push_str(&format!("static NxV fn_{}({});\n", cname(name), plist));
    }
    for (name, params, fbody, span) in &defs {
        let plist = param_list(params, file, *span)?;
        let mut locals: HashSet<String> = HashSet::new();
        for p in *params {
            locals.insert(p.name.clone());
        }
        collect_targets(fbody, &mut locals);
        let mut g = Gen {
            file,
            globals: &globals,
            funcs: &funcs,
            locals,
            time_funcs: HashSet::new(),
            in_function: true,
            loop_depth: 0,
            out: String::new(),
            indent: 1,
        };
        let mut lnames: Vec<String> = g
            .locals
            .iter()
            .filter(|n| !params.iter().any(|p| &p.name == *n))
            .cloned()
            .collect();
        lnames.sort();
        for l in lnames {
            g.line(&format!("NxV v_{} = nx_none();", cname(&l)));
        }
        g.block(fbody)?;
        c_src.push_str(&format!(
            "static NxV fn_{}({}) {{\n{}}}\n",
            cname(name),
            plist,
            g.out
        ));
    }

    let mut g = Gen {
        file,
        globals: &globals,
        funcs: &funcs,
        locals: HashSet::new(),
        time_funcs: HashSet::new(),
        in_function: false,
        loop_depth: 0,
        out: String::new(),
        indent: 1,
    };
    for gname in &gnames {
        g.line(&format!("g_{} = nx_none();", cname(gname)));
    }
    for s in body {
        if matches!(s.kind, StmtKind::FunctionDef { .. }) {
            continue;
        }
        g.stmt(s)?;
    }
    c_src.push_str("int main(void) {\n");
    c_src.push_str(&g.out);
    c_src.push_str("    return 0;\n}\n");
    Ok(c_src)
}

/// Transpiles `file` to C and compiles it into a native executable. Returns the
/// path of the produced binary.
pub fn compile_aot(file: &SourceFile, output: Option<&Path>) -> Result<PathBuf, String> {
    let c_src = transpile(file)?;
    let out_path = match output {
        Some(p) => p.to_path_buf(),
        None => {
            let mut p = PathBuf::from(&file.path);
            if cfg!(windows) {
                p.set_extension("exe");
            } else {
                p.set_extension("");
            }
            p
        }
    };
    let cc = find_cc().ok_or_else(|| {
        "no C compiler found: set NYXO_CC to a clang/gcc executable or put one on PATH".to_string()
    })?;
    let tmp = std::env::temp_dir().join(format!("nyxo_aot_{}.c", std::process::id()));
    std::fs::write(&tmp, &c_src).map_err(|e| format!("cannot write {}: {}", tmp.display(), e))?;
    let mut cmd = Command::new(&cc);
    cmd.arg("-O3")
        .arg("-march=native")
        .arg("-std=gnu11")
        .arg("-static")
        .arg(&tmp)
        .arg("-o")
        .arg(&out_path);
    let result = cmd.output();
    let _ = std::fs::remove_file(&tmp);
    match result {
        Ok(out) if out.status.success() => Ok(out_path),
        Ok(out) => Err(format!(
            "C compiler `{}` failed:\n{}",
            cc,
            String::from_utf8_lossy(&out.stderr)
        )),
        Err(e) => Err(format!("cannot run C compiler `{}`: {}", cc, e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nyx_frontend::Dialect;

    fn src(text: &str) -> SourceFile {
        SourceFile::new("aot_test.nyx".to_string(), text.to_string(), Dialect::Nyxo)
    }

    #[test]
    fn transpiles_recursion_and_loops() {
        let c = transpile(&src(
            "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\nprint(fib(10))\n",
        ))
        .expect("in subset");
        assert!(c.contains("static NxV fn_fib(NxV v_n)"));
        assert!(c.contains("fn_fib(nx_sub(v_n, nx_int(INT64_C(1))))"));
        assert!(c.contains("nx_print(fn_fib(nx_int(INT64_C(10))))"));
    }

    #[test]
    fn transpiles_time_and_int_conversion() {
        let c = transpile(&src(
            "import time\nt0 = time.perf_counter()\nprint(int((t0 - t0) * 1000000000.0))\n",
        ))
        .expect("in subset");
        assert!(c.contains("nx_perf_counter()"));
        assert!(c.contains("nx_to_int("));
    }

    #[test]
    fn rejects_constructs_outside_the_subset() {
        for (program, needle) in [
            ("x = [1, 2, 3]\n", "expression"),
            ("class A:\n    pass\n", "statement"),
            ("import os\n", "import time"),
            ("def f(x):\n    return x\nf(1, 2)\n", "positional argument"),
            ("def f(x):\n    return x + 1\nprint(f)\n", "value"),
            ("x = 2 ** 10\n", "operator"),
            ("def f():\n    return 1\nprint(f())\n", ""),
        ] {
            let r = transpile(&src(program));
            if needle.is_empty() {
                assert!(r.is_ok(), "expected ok for {program:?}");
            } else {
                let err = r.expect_err(&format!("expected rejection for {program:?}"));
                assert!(
                    err.contains(needle),
                    "error for {program:?} was {err:?}, expected to mention {needle:?}"
                );
            }
        }
    }

    #[test]
    fn compiled_binary_matches_the_interpreter() {
        if find_cc().is_none() {
            eprintln!("skipping: no C compiler on PATH or NYXO_CC");
            return;
        }
        let text = "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\ndef mix(a, b, c):\n    return a + b * 3 - c\n\ntotal = 0\nfor i in range(500):\n    total = mix(total % 1000, i % 97, 5)\nprint(total, fib(15), -7 // 3, -7 % 3, 7 // -3, 7 % -3)\nprint(1.5 * 2 + 0.25, 7 / 2, 1 < 2, not 0)\n";
        let file = src(text);
        let parsed = nyx_frontend::parse(&file);
        let mut interp = crate::interp::Interp::new(file.clone());
        interp
            .run_body(&parsed.module.body)
            .expect("interpreter runs");
        let expected = String::from_utf8_lossy(&interp.stdout).to_string();

        let out = std::env::temp_dir().join(format!("nyxo_aot_test_{}.exe", std::process::id()));
        let built = compile_aot(&file, Some(&out)).expect("aot compiles");
        let run = Command::new(&built).output().expect("aot binary runs");
        let _ = std::fs::remove_file(&built);
        assert!(run.status.success(), "aot binary failed: {:?}", run.status);
        let actual = String::from_utf8_lossy(&run.stdout).replace("\r\n", "\n");
        assert_eq!(actual, expected);
    }
}
