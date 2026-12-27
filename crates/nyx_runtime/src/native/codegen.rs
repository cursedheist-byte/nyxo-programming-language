//! C low-level code generation for the native AOT compiler.
//!
//! The typed SSA IR (with machine representations assigned) is emitted as a
//! single C translation unit containing the embedded runtime (`runtime.c`) and
//! one C function per IR function.  The C compiler (`clang -O3 -flto ...`)
//! performs instruction selection, register allocation and target-specific
//! optimisation; this module is responsible for representation-exact lowering,
//! SSA phi elimination via parallel edge copies, and container/intrinsics
//! mapping.

use std::collections::HashMap;
use std::fmt::Write as FmtWrite;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::ir::*;

const RUNTIME_C: &str = include_str!("runtime.c");

// ---------------------------------------------------------------------------
// Small naming / literal helpers
// ---------------------------------------------------------------------------

pub fn c_ident(name: &str) -> String {
    let mut s = String::new();
    for (i, ch) in name.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if i == 0 && ch.is_ascii_digit() {
                s.push('_');
            }
            s.push(ch);
        } else {
            s.push('_');
        }
    }
    if s.is_empty() {
        s.push('_');
    }
    s
}

fn c_type(rep: &Rep) -> String {
    match rep {
        Rep::Undef | Rep::None | Rep::Bool | Rep::I64 => "int64_t".to_string(),
        Rep::I8 => "int8_t".to_string(),
        Rep::I32 => "int32_t".to_string(),
        Rep::I128 => "__int128".to_string(),
        Rep::Big => "NxInt".to_string(),
        Rep::U256 => "NxU256".to_string(),
        Rep::Float => "double".to_string(),
        Rep::Str => "NxStr*".to_string(),
        Rep::List(_) => "NxList*".to_string(),
        Rep::Dict(..) => "NxDict*".to_string(),
        Rep::Set(_) => "NxSet*".to_string(),
        Rep::Object(c) => format!("NxObj_{}*", c_ident(c)),
        Rep::File => "NxFile*".to_string(),
        Rep::Any => "NxV".to_string(),
    }
}

fn zero_expr(rep: &Rep) -> String {
    match rep {
        Rep::Big => "nx_int_from_i64(0)".to_string(),
        Rep::U256 => "nx_u256_zero()".to_string(),
        Rep::Any => "nxv_none()".to_string(),
        Rep::Float => "0.0".to_string(),
        Rep::Str | Rep::List(_) | Rep::Dict(..) | Rep::Set(_) | Rep::Object(_)
        | Rep::File => "NULL".to_string(),
        _ => "0".to_string(),
    }
}

fn i64_lit(x: i64) -> String {
    if x == i64::MIN {
        "(-9223372036854775807LL - 1)".to_string()
    } else {
        format!("{}LL", x)
    }
}

fn float_lit(x: f64) -> String {
    if x.is_nan() {
        return "NAN".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "INFINITY".to_string() } else { "(-INFINITY)".to_string() };
    }
    let mut s = format!("{:?}", x);
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    s
}

fn c_lit(bytes: &[u8]) -> String {
    let mut s = String::from("\"");
    for &b in bytes {
        match b {
            b'\\' => s.push_str("\\\\"),
            b'"' => s.push_str("\\\""),
            b'\n' => s.push_str("\\n"),
            b'\r' => s.push_str("\\r"),
            b'\t' => s.push_str("\\t"),
            0x20..=0x7e => s.push(b as char),
            _ => {
                let _ = write!(s, "\\{:03o}", b);
            }
        }
    }
    s.push('"');
    s
}

fn list_kind(er: &Rep) -> &'static str {
    match er {
        Rep::I8 => "LX_I8",
        Rep::I64 | Rep::I32 => "LX_I64",
        Rep::Big => "LX_BIG",
        Rep::Float => "LX_F64",
        Rep::Bool => "LX_BOOL",
        Rep::Any => "LX_V",
        _ => "LX_PTR",
    }
}

fn append_call(er: &Rep, list: &str, val: &str) -> String {
    match er {
        Rep::I8 => format!("nx_list_append_i8({}, (int8_t)({}))", list, val),
        Rep::I64 | Rep::I32 => format!("nx_list_append_i64({}, (int64_t)({}))", list, val),
        Rep::Big => format!("nx_list_append_big({}, {})", list, val),
        Rep::Float => format!("nx_list_append_f64({}, {})", list, val),
        Rep::Bool => format!("nx_list_append_bool({}, {})", list, val),
        Rep::Any => format!("nx_list_append_v({}, {})", list, val),
        _ => format!("nx_list_append_ptr({}, (void*)({}))", list, val),
    }
}

fn get_call(er: &Rep, list: &str, key: &str) -> String {
    match er {
        Rep::I8 => format!("nx_list_get_i8({}, {})", list, key),
        Rep::I64 | Rep::I32 => format!("nx_list_get_i64({}, {})", list, key),
        Rep::Big => format!("nx_list_get_big({}, {})", list, key),
        Rep::Float => format!("nx_list_get_f64({}, {})", list, key),
        Rep::Bool => format!("nx_list_get_bool({}, {})", list, key),
        Rep::Any => format!("nx_list_get_v({}, {})", list, key),
        _ => format!("(({})nx_list_get_ptr({}, {}))", c_type(er), list, key),
    }
}

fn set_call(er: &Rep, list: &str, key: &str, val: &str) -> String {
    match er {
        Rep::I8 => format!("nx_list_set_i8({}, {}, (int8_t)({}))", list, key, val),
        Rep::I64 | Rep::I32 => format!("nx_list_set_i64({}, {}, (int64_t)({}))", list, key, val),
        Rep::Big => format!("nx_list_set_big({}, {}, {})", list, key, val),
        Rep::Float => format!("nx_list_set_f64({}, {}, {})", list, key, val),
        Rep::Bool => format!("nx_list_set_bool({}, {}, {})", list, key, val),
        Rep::Any => format!("nx_list_set_v({}, {}, {})", list, key, val),
        _ => format!("nx_list_set_ptr({}, {}, (void*)({}))", list, key, val),
    }
}

fn get_call_u(er: &Rep, list: &str, key: &str) -> String {
    match er {
        Rep::I8 => format!("nx_list_get_i8_u({}, {})", list, key),
        Rep::I64 | Rep::I32 => format!("nx_list_get_i64_u({}, {})", list, key),
        Rep::Big => format!("nx_list_get_big_u({}, {})", list, key),
        Rep::Float => format!("nx_list_get_f64_u({}, {})", list, key),
        Rep::Bool => format!("nx_list_get_bool_u({}, {})", list, key),
        Rep::Any => format!("nx_list_get_v_u({}, {})", list, key),
        _ => format!("(({})nx_list_get_ptr_u({}, {}))", c_type(er), list, key),
    }
}

fn set_call_u(er: &Rep, list: &str, key: &str, val: &str) -> String {
    match er {
        Rep::I8 => format!("nx_list_set_i8_u({}, {}, (int8_t)({}))", list, key, val),
        Rep::I64 | Rep::I32 => format!("nx_list_set_i64_u({}, {}, (int64_t)({}))", list, key, val),
        Rep::Big => format!("nx_list_set_big_u({}, {}, {})", list, key, val),
        Rep::Float => format!("nx_list_set_f64_u({}, {}, {})", list, key, val),
        Rep::Bool => format!("nx_list_set_bool_u({}, {}, {})", list, key, val),
        Rep::Any => format!("nx_list_set_v_u({}, {}, {})", list, key, val),
        _ => format!("nx_list_set_ptr_u({}, {}, (void*)({}))", list, key, val),
    }
}

fn any_from(expr: &str, from: &Rep) -> Result<String, String> {
    any_from_depth(expr, from, 0)
}

/// Box a typed list into a generic `LX_V` list.  Typed lists of strings or
/// nested lists are `LX_PTR` lists whose raw pointers carry no runtime tag, so
/// handing them to a generic `NxV` consumer would turn every element into an
/// opaque `<object>`.  Copying the elements into a fresh `LX_V` list keeps
/// them usable by generic code (printing, `nyx_ai` calls, dict/set keys...).
fn any_from_depth(expr: &str, from: &Rep, depth: usize) -> Result<String, String> {
    Ok(match from {
        Rep::Any => expr.to_string(),
        Rep::I8 | Rep::I64 | Rep::I32 => format!("nxv_from_i64((int64_t)({}))", expr),
        Rep::I128 => format!("nxv_from_int(nx_int_from_i128({}))", expr),
        Rep::Big => format!("nxv_from_int({})", expr),
        Rep::U256 => format!("nxv_from_int(nx_u256_to_int({}))", expr),
        Rep::Float => format!("nxv_from_f64({})", expr),
        Rep::Bool => format!("nxv_from_bool({})", expr),
        Rep::Str => format!("nxv_from_str({})", expr),
        Rep::List(er) => {
            if matches!(**er, Rep::Any) {
                format!("nxv_from_list({})", expr)
            } else {
                let s = format!("_s{}", depth);
                let d = format!("_d{}", depth);
                let i = format!("_i{}", depth);
                let elem = get_call(er, &s, &i);
                let boxed = any_from_depth(&elem, er, depth + 1)?;
                format!(
                    "({{ NxList* {s} = ({e}); NxList* {d} = nx_list_new_cap(LX_V, {s}->len); for (int64_t {i} = 0; {i} < {s}->len; {i}++) {{ nx_list_append_v({d}, {boxed}); }} nxv_from_list({d}); }})",
                    s = s,
                    e = expr,
                    d = d,
                    i = i,
                    boxed = boxed,
                )
            }
        }
        Rep::Dict(..) => format!("nxv_from_dict({})", expr),
        Rep::Set(_) => format!("nxv_from_set({})", expr),
        Rep::Object(_) => format!("nxv_from_obj((void*)({}))", expr),
        Rep::File => format!("nxv_from_file({})", expr),
        Rep::None | Rep::Undef => "nxv_none()".to_string(),
    })
}

fn any_to(expr: &str, to: &Rep) -> Result<String, String> {
    Ok(match to {
        Rep::I64 => format!("nxv_to_i64({})", expr),
        Rep::I8 => format!("((int8_t)nxv_to_i64({}))", expr),
        Rep::I32 => format!("((int32_t)nxv_to_i64({}))", expr),
        Rep::I128 => format!("((__int128)nxv_to_i64({}))", expr),
        Rep::Big => format!("nxv_to_int({})", expr),
        Rep::U256 => format!("nx_u256_from_int(nxv_to_int({}))", expr),
        Rep::Float => format!("nxv_to_f64({})", expr),
        Rep::Bool => format!("nxv_truthy({})", expr),
        Rep::Str => format!("nxv_to_str({})", expr),
        Rep::List(_) => format!("((NxList*)nxv_to_ptr({}))", expr),
        Rep::Dict(..) => format!("((NxDict*)nxv_to_ptr({}))", expr),
        Rep::Set(_) => format!("((NxSet*)nxv_to_ptr({}))", expr),
        Rep::Object(c) => format!("((NxObj_{}*)nxv_to_ptr({}))", c_ident(c), expr),
        Rep::File => format!("((NxFile*)nxv_to_ptr({}))", expr),
        Rep::None | Rep::Undef => format!("((void)({}), 0)", expr),
        Rep::Any => expr.to_string(),
    })
}

fn convert_expr(expr: &str, from: &Rep, to: &Rep) -> Result<String, String> {
    if from == to {
        return Ok(expr.to_string());
    }
    if matches!(to, Rep::Undef) {
        return Ok(expr.to_string());
    }
    if matches!(from, Rep::Undef) {
        return Ok(zero_expr(to));
    }
    if matches!(to, Rep::U256) {
        return Ok(match from {
            Rep::U256 => expr.to_string(),
            Rep::Big => format!("nx_u256_from_int({})", expr),
            Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool => {
                format!("nx_u256_from_i64((int64_t)({}))", expr)
            }
            Rep::None => "nx_u256_zero()".to_string(),
            Rep::Any => format!("nx_u256_from_int(nxv_to_int({}))", expr),
            _ => return Err(format!("cannot convert {:?} to u256", from)),
        });
    }
    if matches!(from, Rep::U256) {
        let big = format!("nx_u256_to_int({})", expr);
        return convert_expr(&big, &Rep::Big, to);
    }
    if matches!(to, Rep::Any) {
        return any_from(expr, from);
    }
    if matches!(from, Rep::Any) {
        return any_to(expr, to);
    }
    if matches!(to, Rep::None) {
        return Ok("0".to_string());
    }
    if matches!(to, Rep::Bool) {
        return Ok(match from {
            Rep::Big => format!("nx_int_truthy({})", expr),
            Rep::I8 | Rep::I64 | Rep::I32 | Rep::I128 | Rep::Bool => format!("(({}) != 0)", expr),
            Rep::Float => format!("(({}) != 0.0)", expr),
            Rep::Str => format!("(({})->len != 0)", expr),
            Rep::List(_) => format!("(({})->len != 0)", expr),
            Rep::Dict(..) => format!("(nx_dict_len({}) != 0)", expr),
            Rep::Set(_) => format!("(nx_set_len({}) != 0)", expr),
            Rep::Object(_) | Rep::File => format!("(({}) != NULL)", expr),
            Rep::None => "0".to_string(),
            _ => return Err(format!("cannot convert {:?} to bool", from)),
        });
    }
    if to.int_rank().is_some() {
        return Ok(match (from, to) {
            (Rep::I8, Rep::I32) => format!("((int32_t)({}))", expr),
            (Rep::I8, Rep::I64) | (Rep::I8, Rep::I128) => format!("((int64_t)({}))", expr),
            (Rep::I8, Rep::Big) => format!("nx_int_from_i64((int64_t)({}))", expr),
            (Rep::I32, Rep::I64) | (Rep::I32, Rep::I128) => format!("((int64_t)({}))", expr),
            (Rep::I32, Rep::I8) => format!("((int8_t)({}))", expr),
            (Rep::I64, Rep::I8) => format!("((int8_t)({}))", expr),
            (Rep::I64, Rep::I32) => format!("((int32_t)({}))", expr),
            (Rep::I64, Rep::Big) => format!("nx_int_from_i64({})", expr),
            (Rep::I32, Rep::Big) => format!("nx_int_from_i64((int64_t)({}))", expr),
            (Rep::I128, Rep::I64) | (Rep::I128, Rep::I32) | (Rep::I128, Rep::I8) => {
                format!("((int64_t)({}))", expr)
            }
            (Rep::I128, Rep::Big) => format!("nx_int_from_i128({})", expr),
            (Rep::Big, Rep::I64) => format!("nx_int_to_i64({})", expr),
            (Rep::Big, Rep::I8) => format!("((int8_t)nx_int_to_i64({}))", expr),
            (Rep::Big, Rep::I32) => format!("((int32_t)nx_int_to_i64({}))", expr),
            (Rep::Big, Rep::I128) => format!("((__int128)nx_int_to_i64({}))", expr),
            (Rep::Bool, Rep::Big) => format!("nx_int_from_i64((int64_t)({}))", expr),
            (Rep::Bool, Rep::I8) => format!("((int8_t)({}))", expr),
            (Rep::Bool, _) => format!("((int64_t)({}))", expr),
            (Rep::None, Rep::Big) => "nx_int_from_i64(0)".to_string(),
            (Rep::None, _) => "0".to_string(),
            (Rep::Float, Rep::Big) => format!("nx_int_from_f64({})", expr),
            (Rep::Float, Rep::I8) => format!("((int8_t)({}))", expr),
            (Rep::Float, _) => format!("((int64_t)({}))", expr),
            _ => return Err(format!("cannot convert {:?} to {:?}", from, to)),
        });
    }
    if matches!(to, Rep::Float) {
        return Ok(match from {
            Rep::I8 | Rep::I32 | Rep::I64 | Rep::I128 | Rep::Bool => format!("((double)({}))", expr),
            Rep::Big => format!("nx_int_to_f64({})", expr),
            Rep::None => "0.0".to_string(),
            _ => return Err(format!("cannot convert {:?} to float", from)),
        });
    }
    if matches!(from, Rep::None) {
        return Ok("NULL".to_string());
    }
    Err(format!("cannot convert value from {:?} to {:?}", from, to))
}

// ---------------------------------------------------------------------------
// Code generator state
// ---------------------------------------------------------------------------

struct Cg<'a> {
    m: &'a IrModule,
    funcs_by_name: HashMap<String, usize>,
    classes_by_name: HashMap<String, usize>,
    globals_by_name: HashMap<String, usize>,
    str_lits: HashMap<String, usize>,
    str_order: Vec<String>,
    out: String,
}

impl<'a> Cg<'a> {
    fn new(m: &'a IrModule) -> Cg<'a> {
        let funcs_by_name = m
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i))
            .collect();
        let classes_by_name = m
            .classes
            .iter()
            .enumerate()
            .map(|(i, c)| (c.name.clone(), i))
            .collect();
        let globals_by_name = m
            .globals
            .iter()
            .enumerate()
            .map(|(i, g)| (g.name.clone(), i))
            .collect();
        Cg {
            m,
            funcs_by_name,
            classes_by_name,
            globals_by_name,
            str_lits: HashMap::new(),
            str_order: Vec::new(),
            out: String::new(),
        }
    }

    fn memo_ok(&self, f: &Func) -> bool {
        f.memo
            && f.param_values.len() == 1
            && matches!(f.ret_rep, Rep::I64 | Rep::Big)
            && matches!(f.values[f.param_values[0]].rep, Rep::I64 | Rep::Big)
    }

    fn fn_sig(&self, f: &Func) -> String {
        let cname = c_ident(&f.cname);
        self.fn_sig_named(f, &cname)
    }

    fn fn_sig_named(&self, f: &Func, cname: &str) -> String {
        let ret = if matches!(f.ret_rep, Rep::None) {
            "void".to_string()
        } else {
            c_type(&f.ret_rep)
        };
        let mut params = String::new();
        for (i, pv) in f.param_values.iter().enumerate() {
            if i > 0 {
                params.push_str(", ");
            }
            params.push_str(&format!("{} p_{}", c_type(&f.values[*pv].rep), i));
        }
        if params.is_empty() {
            params.push_str("void");
        }
        let attr = if f.is_main {
            "__attribute__((noinline)) "
        } else {
            ""
        };
        format!("static {}{} {}({})", attr, ret, cname, params)
    }

    fn field_rep(&self, class: &str, field: &str) -> Result<Rep, String> {
        let ci = self
            .classes_by_name
            .get(class)
            .ok_or_else(|| format!("unknown class `{}`", class))?;
        let c = &self.m.classes[*ci];
        c.field_rep
            .get(field)
            .cloned()
            .ok_or_else(|| format!("class `{}` has no field `{}`", class, field))
    }

    // -----------------------------------------------------------------------
    // Value / conversion helpers
    // -----------------------------------------------------------------------

    fn cv(&self, f: &Func, v: ValueId, to: &Rep) -> Result<String, String> {
        convert_expr(&format!("v{}", v), &f.values[v].rep, to)
    }

    fn any(&self, f: &Func, v: ValueId) -> Result<String, String> {
        self.cv(f, v, &Rep::Any)
    }

    fn i64v(&self, f: &Func, v: ValueId) -> Result<String, String> {
        self.cv(f, v, &Rep::I64)
    }

    fn truthy(&self, f: &Func, v: ValueId) -> Result<String, String> {
        self.cv(f, v, &Rep::Bool)
    }

    fn assign(&mut self, lv: &str, expr: &str) {
        let _ = writeln!(self.out, "  {} = {};", lv, expr);
    }

    fn set_expr(&mut self, lv: &str, expr: &str, nat: &Rep, res: &Rep) -> Result<(), String> {
        let e = convert_expr(expr, nat, res)?;
        self.assign(lv, &e);
        Ok(())
    }

    fn new_lit(&mut self, s: &str) -> usize {
        if let Some(id) = self.str_lits.get(s) {
            return *id;
        }
        let id = self.str_order.len();
        self.str_order.push(s.to_string());
        self.str_lits.insert(s.to_string(), id);
        id
    }

    // -----------------------------------------------------------------------
    // Module / function emission
    // -----------------------------------------------------------------------

    fn emit_module(&mut self) -> Result<(), String> {
        // Collect string literals from every function, in deterministic order.
        for f in &self.m.funcs {
            for v in 0..f.values.len() {
                if let Some(InstKind::ConstStr(s)) = f.insts.get(&v) {
                    let s = s.clone();
                    self.new_lit(&s);
                }
            }
        }

        self.out.push_str(RUNTIME_C);
        self.out.push_str("\n/* ===================== generated NYXO program ===================== */\n\n");

        // Class structs.
        for c in &self.m.classes {
            let tag = c_ident(&c.name);
            let _ = writeln!(self.out, "typedef struct NxObj_{} {{", tag);
            for (fname, _) in &c.fields {
                let rep = c
                    .field_rep
                    .get(fname)
                    .cloned()
                    .unwrap_or(Rep::Any);
                let _ = writeln!(self.out, "  {} f_{};", c_type(&rep), c_ident(fname));
            }
            let _ = writeln!(self.out, "}} NxObj_{};", tag);
        }
        self.out.push('\n');

        // String literal storage.
        for (id, s) in self.str_order.iter().enumerate() {
            let bytes = s.as_bytes();
            let _ = writeln!(
                self.out,
                "static char nx_sd_{}[] = {};",
                id,
                c_lit(bytes)
            );
            let _ = writeln!(
                self.out,
                "static NxStr nx_sl_{} = {{ nx_sd_{}, {}LL }};",
                id,
                id,
                bytes.len()
            );
        }
        self.out.push('\n');

        // Forward declarations.
        for f in &self.m.funcs {
            let _ = writeln!(self.out, "{};", self.fn_sig(f));
            if self.memo_ok(f) {
                let impl_name = format!("{}__impl", c_ident(&f.cname));
                let _ = writeln!(self.out, "{};", self.fn_sig_named(f, &impl_name));
            }
        }
        self.out.push('\n');

        // Module globals.
        for (i, g) in self.m.globals.iter().enumerate() {
            let init = match &g.rep {
                Rep::Big => "{ 0, NULL }".to_string(),
                Rep::Any => "{ 0 }".to_string(),
                Rep::Float => "0.0".to_string(),
                Rep::Str | Rep::List(_) | Rep::Dict(..) | Rep::Set(_) | Rep::Object(_)
                | Rep::File => "NULL".to_string(),
                _ => "0".to_string(),
            };
            let _ = writeln!(
                self.out,
                "static {} g_{} = {};",
                c_type(&g.rep),
                i,
                init
            );
        }
        self.out.push('\n');

        // Functions.
        for fi in 0..self.m.funcs.len() {
            let f = self.m.funcs[fi].clone();
            self.emit_func(&f)?;
        }

        // Entry point.
        self.out.push_str("int main(void) {\n  nyxo_main();\n  fflush(stdout);\n  return 0;\n}\n");
        Ok(())
    }

    fn emit_func(&mut self, f: &Func) -> Result<(), String> {
        if self.memo_ok(f) {
            let mut impl_f = f.clone();
            impl_f.cname = format!("{}__impl", f.cname);
            self.emit_func_body(&impl_f)?;
            self.emit_memo_wrapper(f)?;
            return Ok(());
        }
        self.emit_func_body(f)
    }

    fn emit_memo_wrapper(&mut self, f: &Func) -> Result<(), String> {
        let pv = f.param_values[0];
        let prep = f.values[pv].rep.clone();
        let rrep = f.ret_rep.clone();
        let cname = c_ident(&f.cname);
        let impl_name = format!("{}__impl", cname);
        let ret_ty = c_type(&rrep);
        let par_ty = c_type(&prep);
        let (cond, key) = match prep {
            Rep::Big => (
                "p_0.big == NULL && (uint64_t)p_0.v < 1024u".to_string(),
                "p_0.v".to_string(),
            ),
            _ => ("(uint64_t)p_0 < 1024u".to_string(), "p_0".to_string()),
        };
        let _ = writeln!(self.out, "static {} {}({} p_0) {{", ret_ty, cname, par_ty);
        let _ = writeln!(self.out, "  if (__builtin_expect({}, 1)) {{", cond);
        let _ = writeln!(self.out, "    int64_t k = {};", key);
        let _ = writeln!(self.out, "    static unsigned char nx_memo_used[1024];");
        let _ = writeln!(self.out, "    static {} nx_memo_val[1024];", ret_ty);
        let _ = writeln!(self.out, "    if (nx_memo_used[k]) return nx_memo_val[k];");
        let _ = writeln!(self.out, "    {} r = {}(p_0);", ret_ty, impl_name);
        let _ = writeln!(self.out, "    nx_memo_val[k] = r;");
        let _ = writeln!(self.out, "    nx_memo_used[k] = 1;");
        let _ = writeln!(self.out, "    return r;");
        let _ = writeln!(self.out, "  }}");
        let _ = writeln!(self.out, "  return {}(p_0);", impl_name);
        let _ = writeln!(self.out, "}}\n");
        Ok(())
    }

    fn emit_func_body(&mut self, f: &Func) -> Result<(), String> {
        let sig = self.fn_sig(f);
        let _ = writeln!(self.out, "{} {{", sig);
        for (v, info) in f.values.iter().enumerate() {
            // Parameters are initialized from p_i below; declaring a local for
            // every value keeps phi/edge-copy emission uniform.
            let _ = writeln!(
                self.out,
                "  {} v{} = {}; (void)v{};",
                c_type(&info.rep),
                v,
                zero_expr(&info.rep),
                v
            );
        }
        for (i, pv) in f.param_values.iter().enumerate() {
            let _ = writeln!(self.out, "  v{} = p_{};", pv, i);
        }
        let _ = writeln!(self.out, "  goto L_{};", f.entry);
        for (bi, blk) in f.blocks.iter().enumerate() {
            let _ = writeln!(self.out, "L_{}: ;", bi);
            for v in &blk.insts {
                self.emit_inst(f, *v)?;
            }
            self.emit_term(f, bi, &blk.term)?;
        }
        self.out.push_str("}\n\n");
        Ok(())
    }

    fn emit_goto(&mut self, f: &Func, from: BlockId, to: BlockId) -> Result<(), String> {
        // Collect phi operands for the edge `from -> to`, using temporaries so
        // parallel copies are not clobbered by earlier assignments.
        let mut temps: Vec<(String, String, String)> = Vec::new();
        if let Some(target) = f.blocks.get(to) {
            for (idx, pv) in target.insts.iter().enumerate() {
                if let Some(InstKind::Phi(ops)) = f.insts.get(pv) {
                    if let Some((_, src)) = ops.iter().find(|(b, _)| *b == from) {
                        let to_rep = f.values[*pv].rep.clone();
                        let from_rep = f.values[*src].rep.clone();
                        let expr =
                            convert_expr(&format!("v{}", src), &from_rep, &to_rep)?;
                        temps.push((
                            c_type(&to_rep),
                            format!("__t{}_{}_{}", from, to, idx),
                            expr,
                        ));
                    }
                }
            }
        }
        if temps.is_empty() {
            let _ = write!(self.out, "goto L_{};", to);
        } else {
            self.out.push_str("{ ");
            for (i, (ty, name, expr)) in temps.iter().enumerate() {
                let _ = write!(self.out, "{} {} = {}; ", ty, name, expr).ok();
                let _ = i;
            }
            if let Some(target) = f.blocks.get(to) {
                for (idx, pv) in target.insts.iter().enumerate() {
                    if let Some(InstKind::Phi(ops)) = f.insts.get(pv) {
                        if ops.iter().any(|(b, _)| *b == from) {
                            let _ = write!(self.out, "v{} = __t{}_{}_{}; ", pv, from, to, idx);
                        }
                    }
                }
            }
            let _ = write!(self.out, "goto L_{}; }}", to);
        }
        Ok(())
    }

    fn emit_term(&mut self, f: &Func, bi: BlockId, term: &Term) -> Result<(), String> {
        match term {
            Term::Goto(t) => {
                self.out.push_str("  ");
                self.emit_goto(f, bi, *t)?;
                self.out.push('\n');
            }
            Term::Branch {
                cond,
                then_b,
                else_b,
            } => {
                let c = self.truthy(f, *cond)?;
                let _ = write!(self.out, "  if ({}) {{ ", c);
                self.emit_goto(f, bi, *then_b)?;
                self.out.push_str(" } else { ");
                self.emit_goto(f, bi, *else_b)?;
                self.out.push_str(" }\n");
            }
            Term::Return(opt) => {
                if matches!(f.ret_rep, Rep::None) {
                    self.out.push_str("  return;\n");
                } else if let Some(v) = opt {
                    let e = self.cv(f, *v, &f.ret_rep)?;
                    let _ = writeln!(self.out, "  return {};", e);
                } else {
                    let _ = writeln!(self.out, "  return {};", zero_expr(&f.ret_rep));
                }
            }
            Term::Unreachable => {
                self.out.push_str("  nx_panic(\"entered unreachable code\");\n");
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Expression builders for operators
    // -----------------------------------------------------------------------

    fn bin_expr(
        &self,
        f: &Func,
        op: BinOp,
        a: ValueId,
        b: ValueId,
        res: &Rep,
    ) -> Result<String, String> {
        let ra = f.values[a].rep.clone();
        let rb = f.values[b].rep.clone();
        let ae = format!("v{}", a);
        let be = format!("v{}", b);

        if matches!(ra, Rep::Any) || matches!(rb, Rep::Any) {
            let code = match op {
                BinOp::Add => 0,
                BinOp::Sub => 1,
                BinOp::Mul => 2,
                BinOp::Div => 3,
                BinOp::FloorDiv => 4,
                BinOp::Mod => 5,
                BinOp::Pow => 6,
                BinOp::LShift => 7,
                BinOp::RShift => 8,
                BinOp::BitOr => 9,
                BinOp::BitXor => 10,
                BinOp::BitAnd => 11,
            };
            let aa = convert_expr(&ae, &ra, &Rep::Any)?;
            let bb = convert_expr(&be, &rb, &Rep::Any)?;
            let expr = format!("nxv_bin({}, {}, {})", code, aa, bb);
            return convert_expr(&expr, &Rep::Any, res);
        }

        let to_double = |e: &str, r: &Rep| -> Result<String, String> {
            match r {
                Rep::Float => Ok(e.to_string()),
                Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool | Rep::I128 => Ok(format!("((double)({}))", e)),
                Rep::Big => Ok(format!("nx_int_to_f64({})", e)),
                _ => Err(format!("cannot use {:?} in floating-point operation", r)),
            }
        };

        // Python true division `/` always yields float.
        if matches!(op, BinOp::Div) {
            let x = to_double(&ae, &ra)?;
            let y = to_double(&be, &rb)?;
            return convert_expr(&format!("({} / {})", x, y), &Rep::Float, res);
        }

        if matches!(ra, Rep::Float) || matches!(rb, Rep::Float) {
            let x = to_double(&ae, &ra)?;
            let y = to_double(&be, &rb)?;
            let expr = match op {
                BinOp::Add => format!("({} + {})", x, y),
                BinOp::Sub => format!("({} - {})", x, y),
                BinOp::Mul => format!("({} * {})", x, y),
                BinOp::FloorDiv => format!("floor({} / {})", x, y),
                BinOp::Mod => format!("nx_fmod_py({}, {})", x, y),
                BinOp::Pow => format!("pow({}, {})", x, y),
                _ => return Err(format!("unsupported floating-point operator {:?}", op)),
            };
            return convert_expr(&expr, &Rep::Float, res);
        }

        // String concatenation and string/list repetition.
        if matches!(op, BinOp::Add) && matches!(ra, Rep::Str) && matches!(rb, Rep::Str) {
            let expr = format!("nx_str_concat({}, {})", ae, be);
            return convert_expr(&expr, &Rep::Str, res);
        }
        if matches!(op, BinOp::Mul) {
            if let Rep::List(er) = &ra {
                let _ = er;
                if rb.is_int() || matches!(rb, Rep::Bool) {
                    let n = convert_expr(&be, &rb, &Rep::I64)?;
                    let expr = format!("nx_list_repeat({}, {})", ae, n);
                    return convert_expr(&expr, &ra, res);
                }
            }
            if let Rep::List(er) = &rb {
                let _ = er;
                if ra.is_int() || matches!(ra, Rep::Bool) {
                    let n = convert_expr(&ae, &ra, &Rep::I64)?;
                    let expr = format!("nx_list_repeat({}, {})", be, n);
                    return convert_expr(&expr, &rb, res);
                }
            }
            if matches!(ra, Rep::Str) && (rb.is_int() || matches!(rb, Rep::Bool)) {
                let n = convert_expr(&be, &rb, &Rep::I64)?;
                return convert_expr(&format!("nx_str_repeat({}, {})", ae, n), &Rep::Str, res);
            }
            if matches!(rb, Rep::Str) && (ra.is_int() || matches!(ra, Rep::Bool)) {
                let n = convert_expr(&ae, &ra, &Rep::I64)?;
                return convert_expr(&format!("nx_str_repeat({}, {})", be, n), &Rep::Str, res);
            }
        }

        let ia = matches!(ra, Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool);
        let ib = matches!(rb, Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool);
        let res_i64ish = matches!(res, Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool | Rep::I128);
        if ia && ib && res_i64ish {
            let x = format!("((int64_t)({}))", ae);
            let y = format!("((int64_t)({}))", be);
            // A result represented as `Rep::I64` has been proven by range
            // analysis to fit in a signed 64-bit integer, so plain signed C
            // arithmetic is semantics-preserving.  Signed arithmetic also
            // carries no-overflow information that lets the C backend reason
            // about loop trip counts and induction variables (matching what
            // it can do for ordinary signed C/C++ loops).  Other narrow
            // representations keep explicit wrapping semantics.
            let signed_safe = matches!(res, Rep::I64);
            let expr = match op {
                BinOp::Add if signed_safe => format!("(({}) + ({}))", x, y),
                BinOp::Sub if signed_safe => format!("(({}) - ({}))", x, y),
                BinOp::Mul if signed_safe => format!("(({}) * ({}))", x, y),
                BinOp::Add => format!(
                    "((int64_t)((uint64_t)({}) + (uint64_t)({})))",
                    x, y
                ),
                BinOp::Sub => format!(
                    "((int64_t)((uint64_t)({}) - (uint64_t)({})))",
                    x, y
                ),
                BinOp::Mul => format!(
                    "((int64_t)((uint64_t)({}) * (uint64_t)({})))",
                    x, y
                ),
                BinOp::FloorDiv => format!("nx_fdiv_i64({}, {})", x, y),
                BinOp::Mod => format!("nx_fmod_i64({}, {})", x, y),
                BinOp::Pow => format!("nx_ipow_i64({}, {})", x, y),
                BinOp::LShift => format!("nx_lshift_i64({}, {})", x, y),
                BinOp::RShift => format!("nx_rshift_i64({}, {})", x, y),
                BinOp::BitAnd => format!("({} & {})", x, y),
                BinOp::BitOr => format!("({} | {})", x, y),
                BinOp::BitXor => format!("({} ^ {})", x, y),
                BinOp::Div => unreachable!(),
            };
            return convert_expr(&expr, &Rep::I64, res);
        }

        // Arbitrary-precision integer path.
        let to_big = |e: &str, r: &Rep| -> Result<String, String> {
            match r {
                Rep::Big => Ok(e.to_string()),
                Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool => {
                    Ok(format!("nx_int_from_i64((int64_t)({}))", e))
                }
                _ => Err(format!("cannot use {:?} in integer operation", r)),
            }
        };
        let x = to_big(&ae, &ra)?;
        let y = to_big(&be, &rb)?;
        let expr = match op {
            BinOp::Add => format!("nx_int_add({}, {})", x, y),
            BinOp::Sub => format!("nx_int_sub({}, {})", x, y),
            BinOp::Mul => format!("nx_int_mul({}, {})", x, y),
            BinOp::FloorDiv => format!("nx_int_floordiv({}, {})", x, y),
            BinOp::Mod => format!("nx_int_mod({}, {})", x, y),
            BinOp::Pow => format!("nx_int_pow({}, {})", x, y),
            BinOp::LShift => format!("nx_int_shl({}, {})", x, y),
            BinOp::RShift => format!("nx_int_shr({}, {})", x, y),
            BinOp::BitAnd => format!("nx_int_and({}, {})", x, y),
            BinOp::BitOr => format!("nx_int_or({}, {})", x, y),
            BinOp::BitXor => format!("nx_int_xor({}, {})", x, y),
            BinOp::Div => unreachable!(),
        };
        convert_expr(&expr, &Rep::Big, res)
    }

    fn un_expr(&self, f: &Func, op: UnOp, a: ValueId, res: &Rep) -> Result<String, String> {
        let ra = f.values[a].rep.clone();
        let ae = format!("v{}", a);
        match op {
            UnOp::Neg => {
                if matches!(ra, Rep::Float) {
                    return convert_expr(&format!("(-{})", ae), &Rep::Float, res);
                }
                if matches!(ra, Rep::Any) {
                    let aa = convert_expr(&ae, &ra, &Rep::Any)?;
                    let e = format!("nxv_neg({})", aa);
                    return convert_expr(&e, &Rep::Any, res);
                }
                if matches!(ra, Rep::Big) || matches!(res, Rep::Big) {
                    let x = convert_expr(&ae, &ra, &Rep::Big)?;
                    return convert_expr(&format!("nx_int_neg({})", x), &Rep::Big, res);
                }
                let x = format!("((int64_t)({}))", ae);
                convert_expr(
                    &format!("((int64_t)(0ULL - (uint64_t)({})))", x),
                    &Rep::I64,
                    res,
                )
            }
            UnOp::Pos => {
                if matches!(ra, Rep::Big) || matches!(res, Rep::Big) {
                    let x = convert_expr(&ae, &ra, &Rep::Big)?;
                    return convert_expr(&x, &Rep::Big, res);
                }
                convert_expr(&ae, &ra, res)
            }
            UnOp::Not => {
                let t = self.truthy(f, a)?;
                let e = format!("(({}) ? 0 : 1)", t);
                convert_expr(&e, &Rep::Bool, res)
            }
            UnOp::Invert => {
                if matches!(ra, Rep::Any) {
                    return Err("bitwise invert on dynamic value".to_string());
                }
                if matches!(ra, Rep::Big) || matches!(res, Rep::Big) {
                    let x = convert_expr(&ae, &ra, &Rep::Big)?;
                    return convert_expr(&format!("nx_int_invert({})", x), &Rep::Big, res);
                }
                convert_expr(&format!("(~((int64_t)({})))", ae), &Rep::I64, res)
            }
        }
    }

    fn contains_expr(&self, f: &Func, cont: ValueId, needle: ValueId) -> Result<String, String> {
        let cr = f.values[cont].rep.clone();
        let nr = f.values[needle].rep.clone();
        let ce = format!("v{}", cont);
        let ne = format!("v{}", needle);
        match &cr {
            Rep::Set(_) => {
                let n = convert_expr(&ne, &nr, &Rep::Any)?;
                Ok(format!("nx_set_contains({}, {})", ce, n))
            }
            Rep::Dict(..) => {
                let n = convert_expr(&ne, &nr, &Rep::Any)?;
                Ok(format!("nx_dict_contains({}, {})", ce, n))
            }
            Rep::List(er) => match &**er {
                Rep::I8 | Rep::I64 | Rep::I32 => {
                    let n = convert_expr(&ne, &nr, &Rep::I64)?;
                    Ok(format!("nx_list_contains_i64({}, {})", ce, n))
                }
                Rep::Str => {
                    let n = convert_expr(&ne, &nr, &Rep::Str)?;
                    Ok(format!("nx_list_contains_cstr({}, {})", ce, n))
                }
                _ => {
                    let n = convert_expr(&ne, &nr, &Rep::Any)?;
                    Ok(format!("nx_list_contains_v({}, {})", ce, n))
                }
            },
            Rep::Str => match nr {
                Rep::Str => Ok(format!("(nx_str_find({}, {}, 0) >= 0)", ce, ne)),
                _ => Err("'in <string>' requires string as left operand".to_string()),
            },
            Rep::Any => {
                let n = convert_expr(&ne, &nr, &Rep::Any)?;
                Ok(format!("nx_contains_v({}, {})", ce, n))
            }
            _ => Err(format!("value of rep {:?} is not a container", cr)),
        }
    }

    fn cmp_expr(&self, f: &Func, op: CmpOp, a: ValueId, b: ValueId) -> Result<String, String> {
        let ra = f.values[a].rep.clone();
        let rb = f.values[b].rep.clone();
        let ae = format!("v{}", a);
        let be = format!("v{}", b);

        if matches!(op, CmpOp::In) {
            return self.contains_expr(f, b, a);
        }
        if matches!(op, CmpOp::NotIn) {
            let e = self.contains_expr(f, b, a)?;
            return Ok(format!("(!({}))", e));
        }

        if matches!(ra, Rep::Any) || matches!(rb, Rep::Any) {
            let aa = convert_expr(&ae, &ra, &Rep::Any)?;
            let bb = convert_expr(&be, &rb, &Rep::Any)?;
            return Ok(match op {
                CmpOp::Eq => format!("nxv_eq({}, {})", aa, bb),
                CmpOp::NotEq => format!("(!nxv_eq({}, {}))", aa, bb),
                CmpOp::Lt => format!("(nxv_cmp({}, {}) < 0)", aa, bb),
                CmpOp::LtE => format!("(nxv_cmp({}, {}) <= 0)", aa, bb),
                CmpOp::Gt => format!("(nxv_cmp({}, {}) > 0)", aa, bb),
                CmpOp::GtE => format!("(nxv_cmp({}, {}) >= 0)", aa, bb),
                CmpOp::Is => format!("nxv_eq({}, {})", aa, bb),
                CmpOp::IsNot => format!("(!nxv_eq({}, {}))", aa, bb),
                _ => return Err(format!("unsupported comparison {:?}", op)),
            });
        }

        if matches!(ra, Rep::Str) && matches!(rb, Rep::Str) {
            let c = match op {
                CmpOp::Eq => format!("nx_str_eq({}, {})", ae, be),
                CmpOp::NotEq => format!("(!nx_str_eq({}, {}))", ae, be),
                CmpOp::Lt => format!("(nx_str_cmp({}, {}) < 0)", ae, be),
                CmpOp::LtE => format!("(nx_str_cmp({}, {}) <= 0)", ae, be),
                CmpOp::Gt => format!("(nx_str_cmp({}, {}) > 0)", ae, be),
                CmpOp::GtE => format!("(nx_str_cmp({}, {}) >= 0)", ae, be),
                CmpOp::Is => format!("({} == {})", ae, be),
                CmpOp::IsNot => format!("({} != {})", ae, be),
                _ => return Err(format!("unsupported string comparison {:?}", op)),
            };
            return Ok(c);
        }

        if matches!(op, CmpOp::Is | CmpOp::IsNot) {
            let eq = if matches!(ra, Rep::None) || matches!(rb, Rep::None) {
                if matches!(ra, Rep::None) && matches!(rb, Rep::None) {
                    "1".to_string()
                } else {
                    "0".to_string()
                }
            } else if matches!(ra, Rep::Big) || matches!(rb, Rep::Big) {
                let x = convert_expr(&ae, &ra, &Rep::Big)?;
                let y = convert_expr(&be, &rb, &Rep::Big)?;
                format!("(nx_int_cmp({}, {}) == 0)", x, y)
            } else if matches!(ra, Rep::Float) || matches!(rb, Rep::Float) {
                format!("((double)({}) == (double)({}))", ae, be)
            } else {
                format!("(({} ) == ({}))", ae, be)
            };
            return Ok(if matches!(op, CmpOp::IsNot) {
                format!("(!({}))", eq)
            } else {
                eq
            });
        }

        if matches!(ra, Rep::None) || matches!(rb, Rep::None) {
            let eq = if matches!(ra, Rep::None) && matches!(rb, Rep::None) {
                "1"
            } else {
                "0"
            };
            return Ok(match op {
                CmpOp::Eq => eq.to_string(),
                CmpOp::NotEq => {
                    if eq == "1" {
                        "0".to_string()
                    } else {
                        "1".to_string()
                    }
                }
                _ => return Err(format!("cannot order None with {:?}", op)),
            });
        }

        let is_num = |r: &Rep| {
            matches!(
                r,
                Rep::I8 | Rep::I64 | Rep::I32 | Rep::I128 | Rep::Big | Rep::Float | Rep::Bool
            )
        };

        if is_num(&ra) && is_num(&rb) {
            let both_int = !matches!(ra, Rep::Float) && !matches!(rb, Rep::Float);
            let use_big = matches!(ra, Rep::Big) || matches!(rb, Rep::Big);
            if both_int && use_big {
                let x = convert_expr(&ae, &ra, &Rep::Big)?;
                let y = convert_expr(&be, &rb, &Rep::Big)?;
                let c = format!("nx_int_cmp({}, {})", x, y);
                return Ok(match op {
                    CmpOp::Eq => format!("({} == 0)", c),
                    CmpOp::NotEq => format!("({} != 0)", c),
                    CmpOp::Lt => format!("({} < 0)", c),
                    CmpOp::LtE => format!("({} <= 0)", c),
                    CmpOp::Gt => format!("({} > 0)", c),
                    CmpOp::GtE => format!("({} >= 0)", c),
                    _ => return Err(format!("unsupported comparison {:?}", op)),
                });
            }
            if !both_int {
                let to_d = |e: &str, r: &Rep| match r {
                    Rep::Big => format!("nx_int_to_f64({})", e),
                    _ => format!("((double)({}))", e),
                };
                let x = to_d(&ae, &ra);
                let y = to_d(&be, &rb);
                let cop = match op {
                    CmpOp::Eq => "==",
                    CmpOp::NotEq => "!=",
                    CmpOp::Lt => "<",
                    CmpOp::LtE => "<=",
                    CmpOp::Gt => ">",
                    CmpOp::GtE => ">=",
                    _ => return Err(format!("unsupported comparison {:?}", op)),
                };
                return Ok(format!("({} {} {})", x, cop, y));
            }
            let x = format!("((int64_t)({}))", ae);
            let y = format!("((int64_t)({}))", be);
            let cop = match op {
                CmpOp::Eq => "==",
                CmpOp::NotEq => "!=",
                CmpOp::Lt => "<",
                CmpOp::LtE => "<=",
                CmpOp::Gt => ">",
                CmpOp::GtE => ">=",
                _ => return Err(format!("unsupported comparison {:?}", op)),
            };
            return Ok(format!("({} {} {})", x, cop, y));
        }

        // Container / object / file identity comparisons.
        let cop = match op {
            CmpOp::Eq | CmpOp::Is => "==",
            CmpOp::NotEq | CmpOp::IsNot => "!=",
            _ => return Err(format!("cannot order values of reps {:?} and {:?}", ra, rb)),
        };
        Ok(format!("(({}) {} ({}))", ae, cop, be))
    }

    // -----------------------------------------------------------------------
    // Calls
    // -----------------------------------------------------------------------

    fn build_call(
        &self,
        func_name: &str,
        args: &[(String, Rep)],
    ) -> Result<(String, Option<Rep>), String> {
        let fi = *self
            .funcs_by_name
            .get(func_name)
            .ok_or_else(|| format!("call to unknown native function `{}`", func_name))?;
        let callee = &self.m.funcs[fi];
        if callee.param_values.len() != args.len() {
            return Err(format!(
                "function `{}` expects {} arguments, got {}",
                func_name,
                callee.param_values.len(),
                args.len()
            ));
        }
        let mut exprs = Vec::new();
        for (pv, (ae, ar)) in callee.param_values.iter().zip(args.iter()) {
            let to = callee.values[*pv].rep.clone();
            exprs.push(convert_expr(ae, ar, &to)?);
        }
        let call = format!("{}({})", c_ident(&callee.cname), exprs.join(", "));
        let ret = if matches!(callee.ret_rep, Rep::None) {
            None
        } else {
            Some(callee.ret_rep.clone())
        };
        Ok((call, ret))
    }

    fn emit_call_result(
        &mut self,
        lv: &str,
        call: &str,
        ret: &Option<Rep>,
        res_rep: &Rep,
    ) -> Result<(), String> {
        match ret {
            None => {
                let _ = writeln!(self.out, "  {};", call);
                self.assign(lv, &zero_expr(res_rep));
            }
            Some(rr) => {
                if matches!(res_rep, Rep::None) {
                    // Preserve the call's side effects even though its result
                    // is discarded.
                    let _ = writeln!(self.out, "  (void)({});", call);
                    let _ = rr;
                    self.assign(lv, &zero_expr(res_rep));
                } else {
                    let e = convert_expr(&format!("({})", call), rr, res_rep)?;
                    self.assign(lv, &e);
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Instruction emission
    // -----------------------------------------------------------------------

    fn emit_inst(&mut self, f: &Func, v: ValueId) -> Result<(), String> {
        let kind = f
            .insts
            .get(&v)
            .cloned()
            .ok_or_else(|| format!("value v{} in {} has no instruction", v, f.name))?;
        let res_rep = f.values[v].rep.clone();
        let lv = format!("v{}", v);

        match &kind {
            InstKind::Phi(_) => {}
            InstKind::ConstInt(x) => {
                let e = match &res_rep {
                    Rep::Any => format!("nxv_from_i64({})", i64_lit(*x)),
                    Rep::Big => format!("nx_int_from_i64({})", i64_lit(*x)),
                    Rep::U256 => format!("nx_u256_from_i64({})", i64_lit(*x)),
                    Rep::Float => format!("((double)({}))", i64_lit(*x)),
                    Rep::I32 => format!("((int32_t)({}))", i64_lit(*x)),
                    _ => i64_lit(*x),
                };
                self.assign(&lv, &e);
            }
            InstKind::ConstBigInt(s) => {
                let lit = c_lit(s.as_bytes());
                let e = match &res_rep {
                    Rep::Any => format!("nxv_from_int(nx_int_from_dec({}))", lit),
                    Rep::Big => format!("nx_int_from_dec({})", lit),
                    Rep::U256 => format!("nx_u256_from_int(nx_int_from_dec({}))", lit),
                    Rep::Float => format!("nx_int_to_f64(nx_int_from_dec({}))", lit),
                    Rep::I32 => format!("((int32_t)nx_int_to_i64(nx_int_from_dec({})))", lit),
                    _ => match s.parse::<i64>() {
                        Ok(i) => i64_lit(i),
                        Err(_) => format!("nx_int_to_i64(nx_int_from_dec({}))", lit),
                    },
                };
                self.assign(&lv, &e);
            }
            InstKind::ConstFloat(x) => {
                let lit = float_lit(*x);
                let e = convert_expr(&lit, &Rep::Float, &res_rep)?;
                self.assign(&lv, &e);
            }
            InstKind::ConstBool(b) => {
                let base = if *b { "1" } else { "0" };
                let e = convert_expr(base, &Rep::Bool, &res_rep)?;
                self.assign(&lv, &e);
            }
            InstKind::ConstStr(s) => {
                let id = *self
                    .str_lits
                    .get(s)
                    .ok_or_else(|| "internal error: unhoisted string literal".to_string())?;
                let e = convert_expr(&format!("(&nx_sl_{})", id), &Rep::Str, &res_rep)?;
                self.assign(&lv, &e);
            }
            InstKind::ConstNone => {
                let e = if matches!(res_rep, Rep::Any) {
                    "nxv_none()".to_string()
                } else {
                    zero_expr(&res_rep)
                };
                self.assign(&lv, &e);
            }
            InstKind::Undef => {
                self.assign(&lv, &zero_expr(&res_rep));
            }
            InstKind::Bin { op, a, b } => {
                let e = self.bin_expr(f, *op, *a, *b, &res_rep)?;
                self.assign(&lv, &e);
            }
            InstKind::Un { op, a } => {
                let e = self.un_expr(f, *op, *a, &res_rep)?;
                self.assign(&lv, &e);
            }
            InstKind::Cmp { op, a, b } => {
                let e = self.cmp_expr(f, *op, *a, *b)?;
                self.set_expr(&lv, &e, &Rep::Bool, &res_rep)?;
            }
            InstKind::Truthy { val } => {
                let e = self.truthy(f, *val)?;
                self.set_expr(&lv, &e, &Rep::Bool, &res_rep)?;
            }
            InstKind::LoadGlobal { name } => {
                let gi = *self
                    .globals_by_name
                    .get(name)
                    .ok_or_else(|| format!("unknown global `{}`", name))?;
                let grep = self.m.globals[gi].rep.clone();
                let e = convert_expr(&format!("g_{}", gi), &grep, &res_rep)?;
                self.assign(&lv, &e);
            }
            InstKind::StoreGlobal { name, val } => {
                let gi = *self
                    .globals_by_name
                    .get(name)
                    .ok_or_else(|| format!("unknown global `{}`", name))?;
                let grep = self.m.globals[gi].rep.clone();
                let e = self.cv(f, *val, &grep)?;
                let _ = writeln!(self.out, "  g_{} = {};", gi, e);
                self.assign(&lv, &zero_expr(&res_rep));
            }
            InstKind::Call { func, args } => {
                let mut aexprs = Vec::new();
                for a in args {
                    aexprs.push((format!("v{}", a), f.values[*a].rep.clone()));
                }
                let (call, ret) = self.build_call(func, &aexprs)?;
                self.emit_call_result(&lv, &call, &ret, &res_rep)?;
            }
            InstKind::Builtin { kind, args } => {
                self.emit_builtin(f, &lv, kind, args, &res_rep)?;
            }
            InstKind::MethodCall { obj, method, args } => {
                self.emit_method(f, &lv, *obj, method, args, &res_rep)?;
            }
            InstKind::AiCall { name, args, kwargs } => {
                let a = self.ai_args_c(f, args)?;
                let (kn, kv) = self.ai_kwargs_c(f, kwargs)?;
                let call = format!(
                    "nx_ai_call_fn({}, {}, {}, {}, {}, {})",
                    c_lit(name.as_bytes()),
                    args.len(),
                    a,
                    kwargs.len(),
                    kn,
                    kv
                );
                let e = convert_expr(&call, &Rep::Any, &res_rep)?;
                self.assign(&lv, &e);
            }
            InstKind::AiMethod { obj, name, args, kwargs } => {
                let o = self.any(f, *obj)?;
                let a = self.ai_args_c(f, args)?;
                let (kn, kv) = self.ai_kwargs_c(f, kwargs)?;
                let call = format!(
                    "nx_ai_method_t({}, {}, {}, {}, {}, {}, {})",
                    o,
                    c_lit(name.as_bytes()),
                    args.len(),
                    a,
                    kwargs.len(),
                    kn,
                    kv
                );
                let e = convert_expr(&call, &Rep::Any, &res_rep)?;
                self.assign(&lv, &e);
            }
            InstKind::AiFused { out_shape, inputs, ops } => {
                let inarr = if inputs.is_empty() {
                    "NULL".to_string()
                } else {
                    let mut iv = Vec::new();
                    for x in inputs {
                        iv.push(self.any(f, *x)?);
                    }
                    format!("(const NxV[]){{{}}}", iv.join(", "))
                };
                let opsarr = if ops.is_empty() {
                    "NULL".to_string()
                } else {
                    let parts: Vec<String> = ops.iter().map(fused_op_code).collect();
                    format!("(const NxFusedOp[]){{{}}}", parts.join(", "))
                };
                let shp = if out_shape.is_empty() {
                    "NULL".to_string()
                } else {
                    let parts: Vec<String> = out_shape.iter().map(|d| i64_lit(*d)).collect();
                    format!("(const int64_t[]){{{}}}", parts.join(", "))
                };
                let call = format!(
                    "nx_ai_fused_f32({}, {}, {}, {}, {}, {})",
                    inarr,
                    inputs.len(),
                    opsarr,
                    ops.len(),
                    shp,
                    out_shape.len()
                );
                let e = convert_expr(&call, &Rep::Any, &res_rep)?;
                self.assign(&lv, &e);
            }
            InstKind::MakeList { elems } => {
                let er = match &res_rep {
                    Rep::List(er) => (**er).clone(),
                    _ => return Err(format!("MakeList with result rep {:?}", res_rep)),
                };
                let lk = list_kind(&er);
                let _ = writeln!(self.out, "  {} = nx_list_new({});", lv, lk);
                for e in elems {
                    let ve = self.cv(f, *e, &er)?;
                    let call = append_call(&er, &lv, &ve);
                    let _ = writeln!(self.out, "  {};", call);
                }
            }
            InstKind::MakeSet { elems } => {
                if !matches!(res_rep, Rep::Set(_)) {
                    return Err(format!("MakeSet with result rep {:?}", res_rep));
                }
                let _ = writeln!(self.out, "  {} = nx_set_new();", lv);
                for e in elems {
                    let ve = self.any(f, *e)?;
                    let _ = writeln!(self.out, "  nx_set_add({}, {});", lv, ve);
                }
            }
            InstKind::MakeDict { pairs } => {
                let (kr, vr) = match &res_rep {
                    Rep::Dict(k, v) => ((**k).clone(), (**v).clone()),
                    _ => return Err(format!("MakeDict with result rep {:?}", res_rep)),
                };
                let _ = writeln!(self.out, "  {} = nx_dict_new();", lv);
                for (k, v) in pairs {
                    let ke = self.cv(f, *k, &kr)?;
                    let ke = convert_expr(&ke, &kr, &Rep::Any)?;
                    let ve = self.cv(f, *v, &vr)?;
                    let ve = convert_expr(&ve, &vr, &Rep::Any)?;
                    let _ = writeln!(self.out, "  nx_dict_set({}, {}, {});", lv, ke, ve);
                }
            }
            InstKind::MakeObject { class, args } => {
                let ci = *self
                    .classes_by_name
                    .get(class)
                    .ok_or_else(|| format!("unknown class `{}`", class))?;
                let c = self.m.classes[ci].clone();
                let tag = c_ident(class);
                let _ = writeln!(
                    self.out,
                    "  {} = (NxObj_{}*)nx_alloc0(sizeof(NxObj_{}));",
                    lv, tag, tag
                );
                if let Some(init) = &c.init {
                    let mut aexprs: Vec<(String, Rep)> = vec![(lv.clone(), Rep::Object(class.clone()))];
                    for a in args {
                        aexprs.push((format!("v{}", a), f.values[*a].rep.clone()));
                    }
                    let (call, ret) = self.build_call(init, &aexprs)?;
                    let _ = writeln!(self.out, "  {};", call);
                    let _ = ret;
                }
            }
            InstKind::GetAttr { obj, name } => {
                let orep = f.values[*obj].rep.clone();
                if matches!(orep, Rep::Any) {
                    let expr = format!("nx_getattr_v(v{}, {})", obj, c_lit(name.as_bytes()));
                    let e = convert_expr(&expr, &Rep::Any, &res_rep)?;
                    self.assign(&lv, &e);
                } else {
                    let cls = match &orep {
                        Rep::Object(c) => c.clone(),
                        _ => return Err(format!("attribute access on non-object rep {:?}", orep)),
                    };
                    let freq = self.field_rep(&cls, name)?;
                    let expr = format!("v{}->f_{}", obj, c_ident(name));
                    let e = convert_expr(&expr, &freq, &res_rep)?;
                    self.assign(&lv, &e);
                }
            }
            InstKind::SetAttr { obj, name, val } => {
                let orep = f.values[*obj].rep.clone();
                let cls = match &orep {
                    Rep::Object(c) => c.clone(),
                    _ => return Err(format!("attribute store on non-object rep {:?}", orep)),
                };
                let freq = self.field_rep(&cls, name)?;
                let ve = self.cv(f, *val, &freq)?;
                let _ = writeln!(self.out, "  v{}->f_{} = {};", obj, c_ident(name), ve);
                self.assign(&lv, &zero_expr(&res_rep));
            }
            InstKind::GetItem { obj, key } => {
                let orep = f.values[*obj].rep.clone();
                let krep = f.values[*key].rep.clone();
                let oe = format!("v{}", obj);
                let ke = format!("v{}", key);
                match &orep {
                    Rep::List(er) => {
                        let k = convert_expr(&ke, &krep, &Rep::I64)?;
                        let g = get_call(er, &oe, &k);
                        let e = convert_expr(&g, er, &res_rep)?;
                        self.assign(&lv, &e);
                    }
                    Rep::Dict(kr, vr) => {
                        let k = self.cv(f, *key, kr)?;
                        let k = convert_expr(&k, kr, &Rep::Any)?;
                        let _ = vr;
                        let g = format!("nx_dict_get({}, {})", oe, k);
                        let e = convert_expr(&g, &Rep::Any, &res_rep)?;
                        self.assign(&lv, &e);
                    }
                    Rep::Str => {
                        let k = convert_expr(&ke, &krep, &Rep::I64)?;
                        let e = convert_expr(
                            &format!("nx_str_index({}, {})", oe, k),
                            &Rep::Str,
                            &res_rep,
                        )?;
                        self.assign(&lv, &e);
                    }
                    Rep::Any => {
                        let k = convert_expr(&ke, &krep, &Rep::Any)?;
                        let g = format!("nx_getitem_v({}, {})", oe, k);
                        let e = convert_expr(&g, &Rep::Any, &res_rep)?;
                        self.assign(&lv, &e);
                    }
                    _ => return Err(format!("subscript on unsupported rep {:?}", orep)),
                }
            }
            InstKind::GetItemUnchecked { obj, key } => {
                let orep = f.values[*obj].rep.clone();
                let krep = f.values[*key].rep.clone();
                let oe = format!("v{}", obj);
                let ke = format!("v{}", key);
                match &orep {
                    Rep::List(er) => {
                        let k = convert_expr(&ke, &krep, &Rep::I64)?;
                        let g = get_call_u(er, &oe, &k);
                        let e = convert_expr(&g, er, &res_rep)?;
                        self.assign(&lv, &e);
                    }
                    _ => return Err(format!("unchecked subscript on unsupported rep {:?}", orep)),
                }
            }
            InstKind::SetItemUnchecked { obj, key, val } => {
                let orep = f.values[*obj].rep.clone();
                let krep = f.values[*key].rep.clone();
                let oe = format!("v{}", obj);
                let ke = format!("v{}", key);
                match &orep {
                    Rep::List(er) => {
                        let k = convert_expr(&ke, &krep, &Rep::I64)?;
                        let ve = self.cv(f, *val, er)?;
                        let call = set_call_u(er, &oe, &k, &ve);
                        let _ = writeln!(self.out, "  {};", call);
                    }
                    _ => return Err(format!("unchecked item assignment on unsupported rep {:?}", orep)),
                }
                self.assign(&lv, &zero_expr(&res_rep));
            }
            InstKind::SetItem { obj, key, val } => {
                let orep = f.values[*obj].rep.clone();
                let krep = f.values[*key].rep.clone();
                let oe = format!("v{}", obj);
                let ke = format!("v{}", key);
                match &orep {
                    Rep::List(er) => {
                        let k = convert_expr(&ke, &krep, &Rep::I64)?;
                        let ve = self.cv(f, *val, er)?;
                        let call = set_call(er, &oe, &k, &ve);
                        let _ = writeln!(self.out, "  {};", call);
                    }
                    Rep::Dict(kr, vr) => {
                        let k = self.cv(f, *key, kr)?;
                        let k = convert_expr(&k, kr, &Rep::Any)?;
                        let v = self.cv(f, *val, vr)?;
                        let v = convert_expr(&v, vr, &Rep::Any)?;
                        let _ = writeln!(self.out, "  nx_dict_set({}, {}, {});", oe, k, v);
                    }
                    Rep::Any => {
                        let k = convert_expr(&ke, &krep, &Rep::Any)?;
                        let vrep = f.values[*val].rep.clone();
                        let v = self.any(f, *val)?;
                        let _ = vrep;
                        let _ = writeln!(self.out, "  nx_setitem_v({}, {}, {});", oe, k, v);
                    }
                    _ => return Err(format!("item assignment on unsupported rep {:?}", orep)),
                }
                self.assign(&lv, &zero_expr(&res_rep));
            }
            InstKind::DelItem { obj, key } => {
                let orep = f.values[*obj].rep.clone();
                let krep = f.values[*key].rep.clone();
                let oe = format!("v{}", obj);
                let ke = format!("v{}", key);
                match &orep {
                    Rep::Dict(..) => {
                        let k = convert_expr(&ke, &krep, &Rep::Any)?;
                        let _ = writeln!(self.out, "  nx_dict_del({}, {});", oe, k);
                    }
                    Rep::List(_) => {
                        let k = convert_expr(&ke, &krep, &Rep::Any)?;
                        let _ = writeln!(
                            self.out,
                            "  nx_delitem_v(nxv_from_list({}), {});",
                            oe, k
                        );
                    }
                    Rep::Any => {
                        let k = convert_expr(&ke, &krep, &Rep::Any)?;
                        let _ = writeln!(self.out, "  nx_delitem_v({}, {});", oe, k);
                    }
                    _ => return Err(format!("item deletion on unsupported rep {:?}", orep)),
                }
                self.assign(&lv, &zero_expr(&res_rep));
            }
            InstKind::BigMulLow { a, b, bits, square } => {
                let _ = square;
                if matches!(res_rep, Rep::U256) {
                    let x = self.cv(f, *a, &Rep::U256)?;
                    let y = self.cv(f, *b, &Rep::U256)?;
                    let expr = format!("nx_u256_mul_low({}, {}, {}u)", x, y, bits);
                    self.assign(&lv, &expr);
                } else {
                    let x = self.cv(f, *a, &Rep::Big)?;
                    let y = self.cv(f, *b, &Rep::Big)?;
                    let expr = format!("nx_big_mullo({}, {}, {}u)", x, y, bits);
                    let e = convert_expr(&expr, &Rep::Big, &res_rep)?;
                    self.assign(&lv, &e);
                }
            }
            InstKind::BigAddLow { a, b, bits } => {
                if matches!(res_rep, Rep::U256) {
                    let x = self.cv(f, *a, &Rep::U256)?;
                    let y = self.cv(f, *b, &Rep::U256)?;
                    let expr = format!("nx_u256_add_low({}, {}, {}u)", x, y, bits);
                    self.assign(&lv, &expr);
                } else {
                    let x = self.cv(f, *a, &Rep::Big)?;
                    let y = self.cv(f, *b, &Rep::Big)?;
                    let expr = format!("nx_big_addl({}, {}, {}u)", x, y, bits);
                    let e = convert_expr(&expr, &Rep::Big, &res_rep)?;
                    self.assign(&lv, &e);
                }
            }
            InstKind::BigMulSmallAddLow { a, small, add, bits, add_small } => {
                if matches!(res_rep, Rep::U256) {
                    let x = self.cv(f, *a, &Rep::U256)?;
                    let expr = if *add_small {
                        let y = self.i64v(f, *add)?;
                        format!(
                            "nx_u256_mul_small_add_low64({}, {}, (uint64_t){}, {}u)",
                            x,
                            i64_lit(*small),
                            y,
                            bits
                        )
                    } else {
                        let y = self.cv(f, *add, &Rep::U256)?;
                        format!(
                            "nx_u256_mul_small_add_low({}, {}, {}, {}u)",
                            x,
                            i64_lit(*small),
                            y,
                            bits
                        )
                    };
                    self.assign(&lv, &expr);
                } else {
                    let x = self.cv(f, *a, &Rep::Big)?;
                    let y = self.cv(f, *add, &Rep::Big)?;
                    let expr = format!(
                        "nx_big_mul_small_add_low({}, {}, {}, {}u)",
                        x,
                        i64_lit(*small),
                        y,
                        bits
                    );
                    let e = convert_expr(&expr, &Rep::Big, &res_rep)?;
                    self.assign(&lv, &e);
                }
            }
            InstKind::BigMulAddLow { a, b, add, bits, square, add_small } => {
                if matches!(res_rep, Rep::U256) {
                    let x = self.cv(f, *a, &Rep::U256)?;
                    let expr = if *square && *add_small {
                        let z = self.i64v(f, *add)?;
                        format!(
                            "nx_u256_square_add_low64({}, (uint64_t){}, {}u)",
                            x, z, bits
                        )
                    } else {
                        let z = self.cv(f, *add, &Rep::U256)?;
                        if *square {
                            format!("nx_u256_square_add_low({}, {}, {}u)", x, z, bits)
                        } else {
                            let y = self.cv(f, *b, &Rep::U256)?;
                            format!("nx_u256_mul_add_low({}, {}, {}, {}u)", x, y, z, bits)
                        }
                    };
                    self.assign(&lv, &expr);
                } else {
                    let x = self.cv(f, *a, &Rep::Big)?;
                    let y = self.cv(f, *b, &Rep::Big)?;
                    let z = self.cv(f, *add, &Rep::Big)?;
                    let expr = format!(
                        "nx_big_mul_add_low({}, {}, {}, {}u)",
                        x, y, z, bits
                    );
                    let e = convert_expr(&expr, &Rep::Big, &res_rep)?;
                    self.assign(&lv, &e);
                }
            }
            InstKind::Copy(src) => {
                let e = self.cv(f, *src, &res_rep)?;
                self.assign(&lv, &e);
            }
        }
        Ok(())
    }

    fn emit_builtin(
        &mut self,
        f: &Func,
        lv: &str,
        kind: &Builtin,
        args: &[ValueId],
        res_rep: &Rep,
    ) -> Result<(), String> {
        match kind {
            Builtin::Print => {
                self.out.push_str("  ");
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str("nx_print_sep(); ");
                    }
                    let ae = self.any(f, *a)?;
                    let _ = write!(self.out, "nx_print_v({}); ", ae);
                }
                self.out.push_str("nx_print_nl();\n");
                self.assign(lv, &zero_expr(res_rep));
            }
            Builtin::Len | Builtin::StrBytesLen => {
                let a = args.first().ok_or("len() takes one argument")?;
                let r = f.values[*a].rep.clone();
                let e = format!("v{}", a);
                let expr = match (kind, &r) {
                    (Builtin::StrBytesLen, Rep::Str) => format!("nx_str_len_bytes({})", e),
                    (_, Rep::Str) => format!("nx_str_len_cp({})", e),
                    (_, Rep::List(_)) => format!("((int64_t)(({})->len))", e),
                    (_, Rep::Dict(..)) => format!("nx_dict_len({})", e),
                    (_, Rep::Set(_)) => format!("nx_set_len({})", e),
                    (_, Rep::Any) => format!("nxv_len({})", e),
                    _ => return Err(format!("len() on unsupported rep {:?}", r)),
                };
                self.set_expr(lv, &expr, &Rep::I64, res_rep)?;
            }
            Builtin::Range => {
                if args.is_empty() || args.len() > 3 {
                    return Err("range() takes 1 to 3 arguments".to_string());
                }
                let (start, stop, step) = match args.len() {
                    1 => (
                        "0LL".to_string(),
                        self.i64v(f, args[0])?,
                        "1LL".to_string(),
                    ),
                    2 => (
                        self.i64v(f, args[0])?,
                        self.i64v(f, args[1])?,
                        "1LL".to_string(),
                    ),
                    _ => (
                        self.i64v(f, args[0])?,
                        self.i64v(f, args[1])?,
                        self.i64v(f, args[2])?,
                    ),
                };
                let (kind, nat) = match &res_rep {
                    Rep::List(er) => (list_kind(er), res_rep.clone()),
                    _ => ("LX_I64", Rep::List(Box::new(Rep::I64))),
                };
                let expr = format!("nx_range_list({}, {}, {}, {})", start, stop, step, kind);
                let e = convert_expr(&expr, &nat, res_rep)?;
                self.assign(lv, &e);
            }
            Builtin::Sum => {
                let a = args.first().ok_or("sum() takes one argument")?;
                let r = f.values[*a].rep.clone();
                let e = format!("v{}", a);
                let (expr, nat) = match &r {
                    Rep::List(er) => match &**er {
                        Rep::I8 | Rep::I64 | Rep::I32 => {
                            (format!("nx_list_sum_i64({})", e), Rep::Big)
                        }
                        Rep::Big => (format!("nx_list_sum_big({})", e), Rep::Big),
                        Rep::Float => (format!("nx_list_sum_f64({})", e), Rep::Float),
                        _ => (format!("nx_list_sum_v({})", e), Rep::Any),
                    },
                    Rep::Any => (format!("nx_sum_v({})", e), Rep::Any),
                    Rep::Set(_) => (format!("nx_sum_v(nxv_from_set({}))", e), Rep::Any),
                    _ => return Err(format!("sum() on unsupported rep {:?}", r)),
                };
                self.set_expr(lv, &expr, &nat, res_rep)?;
            }
            Builtin::Min | Builtin::Max => {
                let is_min = matches!(kind, Builtin::Min);
                let a = args.first().ok_or("min()/max() takes one argument")?;
                let r = f.values[*a].rep.clone();
                let e = format!("v{}", a);
                let (expr, nat) = match &r {
                    Rep::List(er) => match &**er {
                        Rep::I8 | Rep::I64 | Rep::I32 => (
                            format!(
                                "{}({})",
                                if is_min { "nx_list_min_i64" } else { "nx_list_max_i64" },
                                e
                            ),
                            Rep::Big,
                        ),
                        Rep::Big => (
                            format!(
                                "{}({})",
                                if is_min { "nx_list_min_big" } else { "nx_list_max_big" },
                                e
                            ),
                            Rep::Big,
                        ),
                        Rep::Float => (
                            format!(
                                "{}({})",
                                if is_min { "nx_list_min_f64" } else { "nx_list_max_f64" },
                                e
                            ),
                            Rep::Float,
                        ),
                        _ => (
                            format!(
                                "{}({})",
                                if is_min { "nx_list_min_v" } else { "nx_list_max_v" },
                                e
                            ),
                            Rep::Any,
                        ),
                    },
                    Rep::Any => (
                        format!("{}({})", if is_min { "nx_min_v" } else { "nx_max_v" }, e),
                        Rep::Any,
                    ),
                    Rep::Set(_) => (
                        format!(
                            "{}(nxv_from_set({}))",
                            if is_min { "nx_min_v" } else { "nx_max_v" },
                            e
                        ),
                        Rep::Any,
                    ),
                    _ => return Err(format!("min()/max() on unsupported rep {:?}", r)),
                };
                self.set_expr(lv, &expr, &nat, res_rep)?;
            }
            Builtin::Sorted => {
                let a = args.first().ok_or("sorted() takes one argument")?;
                let r = f.values[*a].rep.clone();
                let e = format!("v{}", a);
                match &r {
                    Rep::List(_) => {
                        let expr = format!("nx_list_sorted({})", e);
                        let out = convert_expr(&expr, &r, res_rep)?;
                        self.assign(lv, &out);
                    }
                    Rep::Any => {
                        let expr = format!("nx_sorted_v({})", e);
                        let out = convert_expr(&expr, &Rep::Any, res_rep)?;
                        self.assign(lv, &out);
                    }
                    _ => return Err(format!("sorted() on unsupported rep {:?}", r)),
                }
            }
            Builtin::IntCast => {
                let a = args.first().ok_or("int() takes one argument")?;
                let r = f.values[*a].rep.clone();
                let e = format!("v{}", a);
                let expr = match res_rep {
                    Rep::Big => match &r {
                        Rep::Big => e.clone(),
                        Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool => {
                            format!("nx_int_from_i64((int64_t)({}))", e)
                        }
                        Rep::I128 => format!("nx_int_from_i128({})", e),
                        Rep::Float => format!("nx_int_from_f64({})", e),
                        Rep::Str => format!("nx_int_from_dec(({})->data)", e),
                        Rep::Any => format!("nxv_to_int({})", e),
                        _ => return Err(format!("int() from rep {:?}", r)),
                    },
                    Rep::I8 | Rep::I64 | Rep::I32 => {
                        let inner = match &r {
                            Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool => e.clone(),
                            Rep::Big => format!("nx_int_to_i64({})", e),
                            Rep::Float => format!("((int64_t)({}))", e),
                            Rep::Str => format!("nx_int_to_i64(nx_int_from_dec(({})->data))", e),
                            Rep::Any => format!("nxv_to_i64({})", e),
                            _ => return Err(format!("int() from rep {:?}", r)),
                        };
                        if matches!(res_rep, Rep::I32) {
                            format!("((int32_t)({}))", inner)
                        } else {
                            inner
                        }
                    }
                    Rep::Any => {
                        let int_expr = match &r {
                            Rep::Big => format!("nxv_from_int({})", e),
                            Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool => {
                                format!("nxv_from_i64((int64_t)({}))", e)
                            }
                            Rep::Float => {
                                format!("nxv_from_int(nx_int_from_f64({}))", e)
                            }
                            Rep::Str => {
                                format!("nxv_from_int(nx_int_from_dec(({})->data))", e)
                            }
                            Rep::Any => e.clone(),
                            _ => return Err(format!("int() from rep {:?}", r)),
                        };
                        int_expr
                    }
                    _ => return Err(format!("int() result rep {:?}", res_rep)),
                };
                self.assign(lv, &expr);
            }
            Builtin::FloatCast => {
                let a = args.first().ok_or("float() takes one argument")?;
                let r = f.values[*a].rep.clone();
                let e = format!("v{}", a);
                let fexpr = match &r {
                    Rep::Float => e.clone(),
                    Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool => format!("((double)({}))", e),
                    Rep::Big => format!("nx_int_to_f64({})", e),
                    Rep::Str => format!("strtod(({})->data, NULL)", e),
                    Rep::Any => format!("nxv_to_f64({})", e),
                    _ => return Err(format!("float() from rep {:?}", r)),
                };
                let out = convert_expr(&fexpr, &Rep::Float, res_rep)?;
                self.assign(lv, &out);
            }
            Builtin::StrCast | Builtin::Repr => {
                let a = args.first().ok_or("str() takes one argument")?;
                let r = f.values[*a].rep.clone();
                let e = format!("v{}", a);
                if matches!(kind, Builtin::Repr) {
                    let any = convert_expr(&e, &r, &Rep::Any)?;
                    let expr = format!("nxv_repr({})", any);
                    let out = convert_expr(&expr, &Rep::Str, res_rep)?;
                    self.assign(lv, &out);
                } else {
                    let sexpr = match &r {
                        Rep::Str => e.clone(),
                        Rep::I8 | Rep::I64 | Rep::I32 => {
                            format!("nx_str_from_i64((int64_t)({}))", e)
                        }
                        Rep::Big => format!("nx_str_from_big({})", e),
                        Rep::Float => format!("nx_str_from_f64({})", e),
                        Rep::Bool => format!("nx_str_from_bool({})", e),
                        Rep::None => "nx_str_from_cstr(\"None\")".to_string(),
                        Rep::Any => format!("nx_str_from_v({})", e),
                        _ => {
                            let any = convert_expr(&e, &r, &Rep::Any)?;
                            format!("nx_str_from_v({})", any)
                        }
                    };
                    let out = convert_expr(&sexpr, &Rep::Str, res_rep)?;
                    self.assign(lv, &out);
                }
            }
            Builtin::BoolCast => {
                let a = args.first().ok_or("bool() takes one argument")?;
                let t = self.truthy(f, *a)?;
                self.set_expr(lv, &t, &Rep::Bool, res_rep)?;
            }
            Builtin::TimePerf => {
                let e = convert_expr("nx_time_perf()", &Rep::Float, res_rep)?;
                self.assign(lv, &e);
            }
            Builtin::TimeTime => {
                let e = convert_expr("nx_time_time()", &Rep::Float, res_rep)?;
                self.assign(lv, &e);
            }
            Builtin::TimeMonotonic => {
                let e = convert_expr("nx_time_monotonic()", &Rep::Float, res_rep)?;
                self.assign(lv, &e);
            }
            Builtin::ListRepeat => {
                let l = args.first().ok_or("list repeat missing list")?;
                let n = args.get(1).ok_or("list repeat missing count")?;
                let lr = f.values[*l].rep.clone();
                let nv = self.i64v(f, *n)?;
                let expr = format!("nx_list_repeat(v{}, {})", l, nv);
                let out = convert_expr(&expr, &lr, res_rep)?;
                self.assign(lv, &out);
            }
            Builtin::Contains => {
                if args.len() != 2 {
                    return Err("contains expects 2 arguments".to_string());
                }
                let e = self.contains_expr(f, args[0], args[1])?;
                self.set_expr(lv, &e, &Rep::Bool, res_rep)?;
            }
            Builtin::Open => {
                let p = args.first().ok_or("open() takes a path")?;
                let pe = self.cv(f, *p, &Rep::Str)?;
                let expr = if args.len() >= 2 {
                    let me = self.cv(f, args[1], &Rep::Str)?;
                    format!("nx_file_open({}, {})", pe, me)
                } else {
                    format!("nx_file_open_default({})", pe)
                };
                let out = convert_expr(&expr, &Rep::File, res_rep)?;
                self.assign(lv, &out);
            }
            Builtin::OsRemove => {
                let p = args.first().ok_or("os.remove() takes a path")?;
                let pe = self.cv(f, *p, &Rep::Str)?;
                let _ = writeln!(self.out, "  nx_os_remove({});", pe);
                self.assign(lv, &zero_expr(res_rep));
            }
            Builtin::SetNew => {
                if !matches!(res_rep, Rep::Set(_)) {
                    return Err(format!("set() with result rep {:?}", res_rep));
                }
                let _ = writeln!(self.out, "  {} = nx_set_new();", lv);
                if let Some(a0) = args.first() {
                    let av = self.any(f, *a0)?;
                    let _ = writeln!(
                        self.out,
                        "  nx_method_v(nxv_from_set({}), \"update\", 1, {}, nxv_none(), nxv_none(), nxv_none());",
                        lv, av
                    );
                }
            }
            Builtin::DictNew => {
                if !matches!(res_rep, Rep::Dict(..)) {
                    return Err(format!("dict() with result rep {:?}", res_rep));
                }
                let _ = writeln!(self.out, "  {} = nx_dict_new();", lv);
                if let Some(a0) = args.first() {
                    let av = self.any(f, *a0)?;
                    let _ = writeln!(
                        self.out,
                        "  nx_method_v(nxv_from_dict({}), \"update\", 1, {}, nxv_none(), nxv_none(), nxv_none());",
                        lv, av
                    );
                }
            }
            Builtin::Abs | Builtin::AbsNum => {
                let a = args.first().ok_or("abs() takes one argument")?;
                let r = f.values[*a].rep.clone();
                let e = format!("v{}", a);
                if matches!(r, Rep::Any) {
                    let expr = format!("nxv_abs({})", e);
                    let out = convert_expr(&expr, &Rep::Any, res_rep)?;
                    self.assign(lv, &out);
                } else {
                    let expr = match &r {
                        Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool => {
                            format!("nx_abs_i64((int64_t)({}))", e)
                        }
                        Rep::Big => format!("nx_int_abs({})", e),
                        Rep::Float => format!("fabs({})", e),
                        _ => return Err(format!("abs() on rep {:?}", r)),
                    };
                    let out = convert_expr(&expr, &r, res_rep)?;
                    self.assign(lv, &out);
                }
            }
            Builtin::Round => {
                let a = args.first().ok_or("round() takes at least one argument")?;
                let x = self.any(f, *a)?;
                let (has, nd) = if args.len() >= 2 {
                    (1, self.any(f, args[1])?)
                } else {
                    (0, "nxv_none()".to_string())
                };
                let expr = format!("nx_round_v({}, {}, {})", x, has, nd);
                let out = convert_expr(&expr, &Rep::Any, res_rep)?;
                self.assign(lv, &out);
            }
            Builtin::All | Builtin::Any => {
                let a = args.first().ok_or("all()/any() takes one argument")?;
                let x = self.any(f, *a)?;
                let fname = if matches!(kind, Builtin::All) {
                    "nx_all_v"
                } else {
                    "nx_any_v"
                };
                let expr = format!("{}({})", fname, x);
                self.set_expr(lv, &expr, &Rep::Bool, res_rep)?;
            }
            Builtin::Chr => {
                let a = args.first().ok_or("chr() takes one argument")?;
                let x = self.i64v(f, *a)?;
                let expr = format!("nx_str_from_cp({})", x);
                let out = convert_expr(&expr, &Rep::Str, res_rep)?;
                self.assign(lv, &out);
            }
            Builtin::Ord => {
                let a = args.first().ok_or("ord() takes one argument")?;
                let s = self.cv(f, *a, &Rep::Str)?;
                let out = convert_expr(&format!("nx_str_ord({})", s), &Rep::I64, res_rep)?;
                self.assign(lv, &out);
            }
            Builtin::StrFormat => {
                let fmtv = args.first().ok_or("format missing format string")?;
                let fmt = self.cv(f, *fmtv, &Rep::Str)?;
                let mut anys: Vec<String> = Vec::new();
                for a in args.iter().skip(1).take(4) {
                    anys.push(self.any(f, *a)?);
                }
                while anys.len() < 4 {
                    anys.push("nxv_none()".to_string());
                }
                let n = args.len().saturating_sub(1);
                let expr = format!(
                    "nx_str_format({}, {}, {}, {}, {}, {})",
                    fmt, n, anys[0], anys[1], anys[2], anys[3]
                );
                let out = convert_expr(&expr, &Rep::Str, res_rep)?;
                self.assign(lv, &out);
            }
            Builtin::Id => {
                let a = args.first().ok_or("id() takes one argument")?;
                let r = f.values[*a].rep.clone();
                let e = format!("v{}", a);
                let expr = match &r {
                    Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool => format!("((int64_t)({}))", e),
                    Rep::Big => format!("nx_int_to_i64({})", e),
                    Rep::Float => format!("((int64_t)({}))", e),
                    Rep::Object(_) | Rep::Str | Rep::List(_) | Rep::Dict(..) | Rep::Set(_)
                    | Rep::File => format!("((int64_t)(uintptr_t)({}))", e),
                    _ => return Err(format!("id() on rep {:?}", r)),
                };
                let out = convert_expr(&expr, &Rep::I64, res_rep)?;
                self.assign(lv, &out);
            }
            Builtin::RangeCond => {
                if args.len() != 3 {
                    return Err("RangeCond expects 3 arguments".to_string());
                }
                let iv = &format!("v{}", args[0]);
                let end = &format!("v{}", args[1]);
                let step = &format!("v{}", args[2]);
                let r_iv = f.values[args[0]].rep.clone();
                let r_end = f.values[args[1]].rep.clone();
                let r_step = f.values[args[2]].rep.clone();
                let is_big = |r: &Rep| matches!(r, Rep::Big);
                let is_any = |r: &Rep| matches!(r, Rep::Any);
                let cond = if is_any(&r_iv) || is_any(&r_end) || is_any(&r_step) {
                    let a = convert_expr(iv, &r_iv, &Rep::Any)?;
                    let b = convert_expr(end, &r_end, &Rep::Any)?;
                    let s = convert_expr(step, &r_step, &Rep::Any)?;
                    format!(
                        "(nxv_cmp({}, nxv_from_i64(0)) > 0 ? (nxv_cmp({}, {}) < 0) : (nxv_cmp({}, {}) > 0))",
                        s, a, b, a, b
                    )
                } else if is_big(&r_iv) || is_big(&r_end) || is_big(&r_step) {
                    let a = convert_expr(iv, &r_iv, &Rep::Big)?;
                    let b = convert_expr(end, &r_end, &Rep::Big)?;
                    let s = convert_expr(step, &r_step, &Rep::Big)?;
                    format!(
                        "(nx_int_cmp({}, nx_int_from_i64(0)) > 0 ? (nx_int_cmp({}, {}) < 0) : (nx_int_cmp({}, {}) > 0))",
                        s, a, b, a, b
                    )
                } else {
                    let a = convert_expr(iv, &r_iv, &Rep::I64)?;
                    let b = convert_expr(end, &r_end, &Rep::I64)?;
                    let s = convert_expr(step, &r_step, &Rep::I64)?;
                    format!("((({}) > 0) ? (({}) < ({})) : (({}) > ({})))", s, a, b, a, b)
                };
                self.set_expr(lv, &cond, &Rep::Bool, res_rep)?;
            }
            Builtin::StrCharAt => {
                if args.len() != 2 {
                    return Err("StrCharAt expects 2 arguments".to_string());
                }
                let ir = f.values[args[0]].rep.clone();
                let ie = format!("v{}", args[0]);
                let idx = self.i64v(f, args[1])?;
                match &ir {
                    Rep::Str => {
                        let expr = format!("nx_str_char_at({}, {})", ie, idx);
                        let out = convert_expr(&expr, &Rep::Str, res_rep)?;
                        self.assign(lv, &out);
                    }
                    Rep::List(er) => {
                        let g = get_call(er, &ie, &idx);
                        let out = convert_expr(&g, er, res_rep)?;
                        self.assign(lv, &out);
                    }
                    Rep::Any => {
                        let expr = format!("nx_getitem_v({}, nxv_from_i64({}))", ie, idx);
                        let out = convert_expr(&expr, &Rep::Any, res_rep)?;
                        self.assign(lv, &out);
                    }
                    _ => return Err(format!("iteration over rep {:?}", ir)),
                }
            }
            Builtin::StrNext => {
                if args.len() != 2 {
                    return Err("StrNext expects 2 arguments".to_string());
                }
                let ir = f.values[args[0]].rep.clone();
                let ie = format!("v{}", args[0]);
                let idx = self.i64v(f, args[1])?;
                let expr = if matches!(ir, Rep::Str) {
                    format!("nx_str_next({}, {})", ie, idx)
                } else if matches!(ir, Rep::Any) {
                    format!("((((NxV){}).kind == VK_STR) ? nx_str_next(((NxV){}).u.s, {}) : (({}) + 1))", ie, ie, idx, idx)
                } else {
                    format!("(({}) + 1)", idx)
                };
                self.set_expr(lv, &expr, &Rep::I64, res_rep)?;
            }
            Builtin::StrCharCmpAscii(negate) => {
                if args.len() != 3 {
                    return Err("StrCharCmpAscii expects 3 arguments".to_string());
                }
                if !matches!(f.values[args[0]].rep, Rep::Str) {
                    return Err("StrCharCmpAscii expects a string operand".to_string());
                }
                let s = format!("v{}", args[0]);
                let idx = self.i64v(f, args[1])?;
                let code = match f.insts.get(&args[2]) {
                    Some(InstKind::ConstStr(lit)) if lit.is_ascii() && lit.len() == 1 => {
                        lit.as_bytes()[0]
                    }
                    _ => return Err("StrCharCmpAscii expects a one-byte ASCII literal".to_string()),
                };
                let cmp = format!("nx_str_char_eq_ascii({}, {}, (unsigned char){})", s, idx, code);
                let expr = if *negate { format!("(!{})", cmp) } else { cmp };
                self.set_expr(lv, &expr, &Rep::Bool, res_rep)?;
            }
            Builtin::ListAppend => {
                if args.len() != 2 {
                    return Err("ListAppend expects 2 arguments".to_string());
                }
                let lr = f.values[args[0]].rep.clone();
                let le = format!("v{}", args[0]);
                match &lr {
                    Rep::List(er) => {
                        let ve = self.cv(f, args[1], er)?;
                        let call = append_call(er, &le, &ve);
                        let _ = writeln!(self.out, "  {};", call);
                    }
                    Rep::Any => {
                        let av = self.any(f, args[1])?;
                        let _ = writeln!(
                            self.out,
                            "  nx_method_v({}, \"append\", 1, {}, nxv_none(), nxv_none(), nxv_none());",
                            le, av
                        );
                    }
                    _ => return Err(format!("append on rep {:?}", lr)),
                }
                self.assign(lv, &zero_expr(res_rep));
            }
            Builtin::StrJoin => {
                if args.len() != 2 {
                    return Err("StrJoin expects 2 arguments".to_string());
                }
                let sep = self.cv(f, args[0], &Rep::Str)?;
                let lr = f.values[args[1]].rep.clone();
                let le = format!("v{}", args[1]);
                let lptr = match &lr {
                    Rep::List(_) => le.clone(),
                    Rep::Any => format!("((NxList*)nxv_to_ptr({}))", le),
                    _ => return Err(format!("str.join() on rep {:?}", lr)),
                };
                let expr = format!("nx_str_join({}, {})", sep, lptr);
                let out = convert_expr(&expr, &Rep::Str, res_rep)?;
                self.assign(lv, &out);
            }
            Builtin::StrSplitCount => {
                if args.len() != 2 {
                    return Err("StrSplitCount expects 2 arguments".to_string());
                }
                let s = self.cv(f, args[0], &Rep::Str)?;
                let sep = self.cv(f, args[1], &Rep::Str)?;
                let expr = format!("nx_str_split_count({}, {})", s, sep);
                let out = convert_expr(&expr, &Rep::I64, res_rep)?;
                self.assign(lv, &out);
            }
            Builtin::Raise => {
                if let Some(a) = args.first() {
                    let s = self.cv(f, *a, &Rep::Str)?;
                    let _ = writeln!(self.out, "  nx_panic_str({});", s);
                } else {
                    self.out.push_str("  nx_panic(\"error\");\n");
                }
                self.assign(lv, &zero_expr(res_rep));
            }
            Builtin::ModPosSmall => {
                if args.len() != 2 {
                    return Err("ModPosSmall expects 2 arguments".to_string());
                }
                let ra = f.values[args[0]].rep.clone();
                let rb = f.values[args[1]].rep.clone();
                let ia = matches!(ra, Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool);
                let ib = matches!(rb, Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool);
                if ia && ib && matches!(res_rep, Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool) {
                    let x = format!("((int64_t)(v{}))", args[0]);
                    let y = format!("((int64_t)(v{}))", args[1]);
                    let expr = format!("(({x} >= {y}) ? ({x} - {y}) : {x})");
                    let out = convert_expr(&expr, &Rep::I64, res_rep)?;
                    self.assign(lv, &out);
                } else {
                    let expr = self.bin_expr(f, BinOp::Mod, args[0], args[1], res_rep)?;
                    self.assign(lv, &expr);
                }
            }
            Builtin::ModPosU32 => {
                if args.len() != 2 {
                    return Err("ModPosU32 expects 2 arguments".to_string());
                }
                let ra = f.values[args[0]].rep.clone();
                let rb = f.values[args[1]].rep.clone();
                let ia = matches!(ra, Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool);
                let ib = matches!(rb, Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool);
                if ia && ib && matches!(res_rep, Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool) {
                    // Range analysis proved 0 <= a <= u32::MAX and
                    // 0 < b <= u32::MAX, so 32-bit unsigned remainder is exact.
                    let x = format!("((uint32_t)(int64_t)(v{}))", args[0]);
                    let y = format!("((uint32_t)(int64_t)(v{}))", args[1]);
                    let expr = format!("((int64_t)({} % {}))", x, y);
                    let out = convert_expr(&expr, &Rep::I64, res_rep)?;
                    self.assign(lv, &out);
                } else {
                    let expr = self.bin_expr(f, BinOp::Mod, args[0], args[1], res_rep)?;
                    self.assign(lv, &expr);
                }
            }
            Builtin::ModPos => {
                if args.len() != 2 {
                    return Err("ModPos expects 2 arguments".to_string());
                }
                let ra = f.values[args[0]].rep.clone();
                let rb = f.values[args[1]].rep.clone();
                let ia = matches!(ra, Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool);
                let ib = matches!(rb, Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool);
                if ia && ib && matches!(res_rep, Rep::I8 | Rep::I64 | Rep::I32 | Rep::Bool) {
                    // The pass only emits ModPos when 0 <= a and b > 0, so the
                    // unsigned remainder equals Python's floor modulo.
                    let x = format!("((uint64_t)(int64_t)(v{}))", args[0]);
                    let y = format!("((uint64_t)(int64_t)(v{}))", args[1]);
                    let expr = format!("((int64_t)({} % {}))", x, y);
                    let out = convert_expr(&expr, &Rep::I64, res_rep)?;
                    self.assign(lv, &out);
                } else {
                    let expr = self.bin_expr(f, BinOp::Mod, args[0], args[1], res_rep)?;
                    self.assign(lv, &expr);
                }
            }
            Builtin::RecipApOk => {
                if args.len() != 4 {
                    return Err("RecipApOk expects 4 arguments".to_string());
                }
                let x0 = self.cv(f, args[0], &Rep::Float)?;
                let step = self.cv(f, args[1], &Rep::Float)?;
                let i0 = self.cv(f, args[2], &Rep::I64)?;
                let end = self.cv(f, args[3], &Rep::I64)?;
                let expr = format!("nx_recip_ap_ok({}, {}, {}, {})", x0, step, i0, end);
                self.set_expr(lv, &expr, &Rep::Bool, res_rep)?;
            }
            Builtin::RecipApSum => {
                if args.len() != 5 {
                    return Err("RecipApSum expects 5 arguments".to_string());
                }
                let s = self.cv(f, args[0], &Rep::Float)?;
                let x0 = self.cv(f, args[1], &Rep::Float)?;
                let step = self.cv(f, args[2], &Rep::Float)?;
                let i0 = self.cv(f, args[3], &Rep::I64)?;
                let end = self.cv(f, args[4], &Rep::I64)?;
                let expr = format!(
                    "nx_fp_recip_ap_sum({}, {}, {}, {}, {})",
                    s, x0, step, i0, end
                );
                self.set_expr(lv, &expr, &Rep::Float, res_rep)?;
            }
        }
        Ok(())
    }

    /// Box positional arguments into a C array expression of `NxV`.
    fn ai_args_c(&mut self, f: &Func, args: &[ValueId]) -> Result<String, String> {
        if args.is_empty() {
            return Ok("NULL".to_string());
        }
        let mut av = Vec::new();
        for a in args {
            av.push(self.any(f, *a)?);
        }
        Ok(format!("(const NxV[]){{{}}}", av.join(", ")))
    }

    /// Box keyword arguments into parallel C arrays of names and `NxV` values.
    fn ai_kwargs_c(
        &mut self,
        f: &Func,
        kwargs: &[(String, ValueId)],
    ) -> Result<(String, String), String> {
        if kwargs.is_empty() {
            return Ok(("NULL".to_string(), "NULL".to_string()));
        }
        let names: Vec<String> = kwargs
            .iter()
            .map(|(k, _)| c_lit(k.as_bytes()))
            .collect();
        let mut vals = Vec::new();
        for (_, v) in kwargs {
            vals.push(self.any(f, *v)?);
        }
        Ok((
            format!("(const char*[]){{{}}}", names.join(", ")),
            format!("(const NxV[]){{{}}}", vals.join(", ")),
        ))
    }

    fn emit_generic_method(
        &mut self,
        f: &Func,
        lv: &str,
        obj: ValueId,
        method: &str,
        args: &[ValueId],
        res_rep: &Rep,
    ) -> Result<(), String> {
        let oany = self.any(f, obj)?;
        let mut aexprs: Vec<String> = Vec::new();
        for i in 0..4 {
            if let Some(a) = args.get(i) {
                aexprs.push(self.any(f, *a)?);
            } else {
                aexprs.push("nxv_none()".to_string());
            }
        }
        let call = format!(
            "nx_method_v({}, {}, {}, {}, {}, {}, {})",
            oany,
            c_lit(method.as_bytes()),
            args.len(),
            aexprs[0],
            aexprs[1],
            aexprs[2],
            aexprs[3]
        );
        let e = if matches!(res_rep, Rep::None) {
            format!("((void)({}), 0)", call)
        } else {
            convert_expr(&format!("({})", call), &Rep::Any, res_rep)?
        };
        self.assign(lv, &e);
        Ok(())
    }

    fn emit_method(
        &mut self,
        f: &Func,
        lv: &str,
        obj: ValueId,
        method: &str,
        args: &[ValueId],
        res_rep: &Rep,
    ) -> Result<(), String> {
        let orep = f.values[obj].rep.clone();
        let oe = format!("v{}", obj);
        match &orep {
            Rep::Object(cls) => {
                let ci = *self
                    .classes_by_name
                    .get(cls)
                    .ok_or_else(|| format!("unknown class `{}`", cls))?;
                let found = self.m.classes[ci]
                    .methods
                    .iter()
                    .find(|(m, _)| m == method)
                    .map(|(_, ir)| ir.clone());
                if let Some(irname) = found {
                    let mut aexprs = vec![(oe, orep.clone())];
                    for a in args {
                        aexprs.push((format!("v{}", a), f.values[*a].rep.clone()));
                    }
                    let (call, ret) = self.build_call(&irname, &aexprs)?;
                    self.emit_call_result(lv, &call, &ret, res_rep)?;
                } else {
                    self.emit_generic_method(f, lv, obj, method, args, res_rep)?;
                }
            }
            Rep::List(er) => match method {
                "append" => {
                    let a = args.first().ok_or("append() takes one argument")?;
                    let ve = self.cv(f, *a, er)?;
                    let call = append_call(er, &oe, &ve);
                    let _ = writeln!(self.out, "  {};", call);
                    self.assign(lv, &zero_expr(res_rep));
                }
                "sort" => {
                    let _ = writeln!(self.out, "  nx_list_sort({});", oe);
                    self.assign(lv, &zero_expr(res_rep));
                }
                "reverse" => {
                    let _ = writeln!(self.out, "  nx_list_reverse({});", oe);
                    self.assign(lv, &zero_expr(res_rep));
                }
                "clear" => {
                    let _ = writeln!(self.out, "  {}->len = 0;", oe);
                    self.assign(lv, &zero_expr(res_rep));
                }
                "copy" => {
                    let expr = format!("nx_list_copy({})", oe);
                    let e = convert_expr(&expr, &orep, res_rep)?;
                    self.assign(lv, &e);
                }
                "extend" => {
                    let a = args.first().ok_or("extend() takes one argument")?;
                    let av = self.any(f, *a)?;
                    let _ = writeln!(
                        self.out,
                        "  nx_list_extend_v({}, {});",
                        oe, av
                    );
                    self.assign(lv, &zero_expr(res_rep));
                }
                _ => self.emit_generic_method(f, lv, obj, method, args, res_rep)?,
            },
            Rep::Str => match method {
                "split" => {
                    let expr = if args.is_empty() {
                        format!("nx_str_split_ws({})", oe)
                    } else {
                        let sep = self.cv(f, args[0], &Rep::Str)?;
                        format!("nx_str_split({}, {})", oe, sep)
                    };
                    let nat = Rep::List(Box::new(Rep::Str));
                    let e = convert_expr(&expr, &nat, res_rep)?;
                    self.assign(lv, &e);
                }
                "strip" | "lstrip" | "rstrip" if args.is_empty() => {
                    let (l, r) = match method {
                        "strip" => (1, 1),
                        "lstrip" => (1, 0),
                        _ => (0, 1),
                    };
                    let expr = format!("nx_str_strip({}, {}, {})", oe, l, r);
                    let e = convert_expr(&expr, &Rep::Str, res_rep)?;
                    self.assign(lv, &e);
                }
                "lower" | "upper" if args.is_empty() => {
                    let up = if method == "upper" { 1 } else { 0 };
                    let expr = format!("nx_str_case({}, {})", oe, up);
                    let e = convert_expr(&expr, &Rep::Str, res_rep)?;
                    self.assign(lv, &e);
                }
                "replace" if args.len() == 2 => {
                    let o = self.cv(f, args[0], &Rep::Str)?;
                    let n = self.cv(f, args[1], &Rep::Str)?;
                    let expr = format!("nx_str_replace({}, {}, {})", oe, o, n);
                    let e = convert_expr(&expr, &Rep::Str, res_rep)?;
                    self.assign(lv, &e);
                }
                "find" => {
                    let sub = self.cv(f, *args.first().ok_or("find() takes an argument")?, &Rep::Str)?;
                    let start = if args.len() > 1 {
                        self.i64v(f, args[1])?
                    } else {
                        "0LL".to_string()
                    };
                    let expr = format!("nx_str_find({}, {}, {})", oe, sub, start);
                    let e = convert_expr(&expr, &Rep::I64, res_rep)?;
                    self.assign(lv, &e);
                }
                "startswith" | "endswith" => {
                    let sub = self.cv(f, *args.first().ok_or("startswith()/endswith() takes an argument")?, &Rep::Str)?;
                    let fname = if method == "startswith" {
                        "nx_str_startswith"
                    } else {
                        "nx_str_endswith"
                    };
                    let expr = format!("{}({}, {})", fname, oe, sub);
                    let e = convert_expr(&expr, &Rep::Bool, res_rep)?;
                    self.assign(lv, &e);
                }
                "count" => {
                    let sub = self.cv(f, *args.first().ok_or("count() takes an argument")?, &Rep::Str)?;
                    let expr = format!("nx_str_count({}, {})", oe, sub);
                    let e = convert_expr(&expr, &Rep::I64, res_rep)?;
                    self.assign(lv, &e);
                }
                _ => self.emit_generic_method(f, lv, obj, method, args, res_rep)?,
            },
            Rep::File => match method {
                "write" => {
                    let s = self.cv(f, *args.first().ok_or("write() takes an argument")?, &Rep::Str)?;
                    let call = format!("nx_file_write({}, {})", oe, s);
                    self.emit_call_result(lv, &call, &Some(Rep::I64), res_rep)?;
                }
                "read" => {
                    let expr = if args.is_empty() {
                        format!("nx_file_read_all({})", oe)
                    } else {
                        let n = self.i64v(f, args[0])?;
                        format!("nx_file_read({}, {})", oe, n)
                    };
                    let e = convert_expr(&expr, &Rep::Str, res_rep)?;
                    self.assign(lv, &e);
                }
                "close" => {
                    let _ = writeln!(self.out, "  nx_file_close({});", oe);
                    self.assign(lv, &zero_expr(res_rep));
                }
                "flush" => {
                    let _ = writeln!(self.out, "  nx_file_flush({});", oe);
                    self.assign(lv, &zero_expr(res_rep));
                }
                _ => self.emit_generic_method(f, lv, obj, method, args, res_rep)?,
            },
            Rep::Dict(..) => match method {
                "keys" | "values" if args.is_empty() => {
                    if let Rep::List(er) = res_rep {
                        let fname = if method == "keys" {
                            "nx_dict_keys_list_kind"
                        } else {
                            "nx_dict_values_list_kind"
                        };
                        let expr = format!("{}({}, {})", fname, oe, list_kind(er));
                        self.assign(lv, &expr);
                    } else {
                        self.emit_generic_method(f, lv, obj, method, args, res_rep)?;
                    }
                }
                _ => self.emit_generic_method(f, lv, obj, method, args, res_rep)?,
            },
            Rep::Set(_) => match method {
                "add" => {
                    let a = self.any(f, *args.first().ok_or("add() takes an argument")?)?;
                    let _ = writeln!(self.out, "  nx_set_add({}, {});", oe, a);
                    self.assign(lv, &zero_expr(res_rep));
                }
                "clear" => {
                    let _ = writeln!(self.out, "  nx_dict_clear({}->d);", oe);
                    self.assign(lv, &zero_expr(res_rep));
                }
                _ => self.emit_generic_method(f, lv, obj, method, args, res_rep)?,
            },
            _ => self.emit_generic_method(f, lv, obj, method, args, res_rep)?,
        }
        Ok(())
    }
}

/// C initializer for one fused-kernel stack instruction (`NxFusedOp`).
fn fused_op_code(op: &FusedOp) -> String {
    let (code, a, b): (i32, String, String) = match op {
        FusedOp::Input(i) => (0, format!("{}.0", i), "0.0".to_string()),
        FusedOp::Const(c) => (1, float_lit(*c), "0.0".to_string()),
        FusedOp::Add => (2, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Sub => (3, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Mul => (4, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Div => (5, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Pow => (6, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Max => (7, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Min => (8, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Neg => (9, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Abs => (10, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Sqrt => (11, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Exp => (12, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Log => (13, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Relu => (14, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Sigmoid => (15, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Tanh => (16, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Silu => (17, "0.0".to_string(), "0.0".to_string()),
        FusedOp::Gelu => (18, "0.0".to_string(), "0.0".to_string()),
        FusedOp::GeluTanh => (19, "0.0".to_string(), "0.0".to_string()),
        FusedOp::LeakyRelu(s) => (20, float_lit(*s), "0.0".to_string()),
        FusedOp::Clamp(lo, hi) => (21, float_lit(*lo), float_lit(*hi)),
    };
    format!("{{ {}, {}, {} }}", code, a, b)
}

/// Emit the complete C translation unit for an optimised IR module.
pub fn emit_c(module: &IrModule) -> Result<String, String> {
    let mut cg = Cg::new(module);
    cg.emit_module()?;
    Ok(cg.out)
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

/// Compile an optimised IR module to a standalone native executable.
pub fn compile_module(
    module: &IrModule,
    output: Option<&Path>,
    source_path: Option<&Path>,
) -> Result<PathBuf, String> {
    let c_src = emit_c(module)?;
    let out_path = match output {
        Some(p) => p.to_path_buf(),
        None => {
            let mut p = source_path
                .map(|p| p.to_path_buf())
                .unwrap_or_else(|| PathBuf::from("aout"));
            if cfg!(windows) {
                p.set_extension("exe");
            } else {
                p.set_extension("");
            }
            p
        }
    };
    let cc = find_cc().ok_or_else(|| {
        "no C compiler found (set NYXO_CC to clang or install x86_64-w64-mingw32-clang)".to_string()
    })?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!("nyxo_native_{}_{}.c", std::process::id(), stamp));
    std::fs::write(&tmp, &c_src).map_err(|e| format!("cannot write temporary C file: {}", e))?;
    let mut cmd = Command::new(&cc);
    cmd.arg("-O3")
        .arg("-DNDEBUG")
        .arg("-march=native")
        .arg("-flto")
        .arg("-static")
        .arg("-std=gnu11")
        .arg("-w")
        .arg(&tmp)
        .arg("-o")
        .arg(&out_path)
        .arg("-lm");
    let result = cmd.output();
    if let Ok(keep) = std::env::var("NYXO_KEEP_C") {
        let _ = std::fs::copy(&tmp, keep);
    }
    let _ = std::fs::remove_file(&tmp);
    match result {
        Ok(out) if out.status.success() => Ok(out_path),
        Ok(out) => Err(format!(
            "native code generation failed (C compiler `{}`):\n{}",
            cc,
            String::from_utf8_lossy(&out.stderr)
        )),
        Err(e) => Err(format!("cannot run C compiler `{}`: {}", cc, e)),
    }
}
