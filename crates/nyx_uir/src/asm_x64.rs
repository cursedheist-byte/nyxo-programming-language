//! Standalone x86-64 Windows AOT backend for the scalar UIR subset.
//!
//! The backend emits Microsoft MASM (ml64) assembly for functions whose values
//! are 64-bit integers, booleans, `f64`/`f32` scalars, or constant strings
//! (for `print`), then assembles and links a standalone console executable
//! against the MinGW-w64 CRT bundled with the Rust GNU toolchain.  It is
//! intentionally a strict subset: tensor, container, closure, exception,
//! BigInt, dynamic value or unsupported scalar operations return an explicit
//! `Unsupported` error instead of silently falling back.
//!
//! Calling convention between generated UIR functions is private:
//!   `rcx` = pointer to an array of 64-bit argument slots
//!   `rdx` = pointer to a 64-bit return slot
//!   `eax` = 0 on success, non-zero on a runtime trap
//!
//! Values live in fixed stack slots ("stack-slot SSA"); this favours
//! correctness and small code size over register allocation.  Phi nodes are
//! destroyed with parallel edge copies through dedicated temporary slots.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::ir::*;
use crate::types::{BinOp, CmpOp, Const, Ty, UnOp};
use crate::{Result, UirError};

/// Statistics and provenance for one standalone AOT compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AotReport {
    pub backend: &'static str,
    pub functions: Vec<String>,
    pub instructions: usize,
    pub entry_printed_result: bool,
    pub assembly_bytes: usize,
}

/// A located MASM assembler, GNU linker and MinGW CRT library directory.
#[derive(Clone, Debug)]
pub struct MasmToolchain {
    pub ml64: PathBuf,
    pub ld: PathBuf,
    pub lib_dir: PathBuf,
}

fn which_candidates(names: &[&str]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Some(path) = std::env::var_os("PATH") else {
        return out;
    };
    for dir in std::env::split_paths(&path) {
        for name in names {
            out.push(dir.join(name));
        }
    }
    out
}

fn find_ml64() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("NYXO_ML64") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut cands = which_candidates(&["ml64.exe"]);
    for root in [
        r"C:\Program Files\Microsoft Visual Studio",
        r"C:\Program Files (x86)\Microsoft Visual Studio",
    ] {
        let root = Path::new(root);
        let Ok(years) = std::fs::read_dir(root) else {
            continue;
        };
        for year in years.flatten() {
            let Ok(editions) = std::fs::read_dir(year.path()) else {
                continue;
            };
            for ed in editions.flatten() {
                let msvc = ed.path().join("VC").join("Tools").join("MSVC");
                let Ok(vers) = std::fs::read_dir(&msvc) else {
                    continue;
                };
                for ver in vers.flatten() {
                    cands.push(
                        ver.path()
                            .join("bin")
                            .join("Hostx64")
                            .join("x64")
                            .join("ml64.exe"),
                    );
                }
            }
        }
    }
    cands.into_iter().find(|p| p.is_file())
}

fn find_gnu_linker() -> Option<(PathBuf, PathBuf)> {
    let mut ld_cands: Vec<PathBuf> = Vec::new();
    let mut lib_cands: Vec<PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("NYXO_LD") {
        ld_cands.push(PathBuf::from(p));
    }
    if let Some(p) = std::env::var_os("NYXO_GNU_LIB") {
        lib_cands.push(PathBuf::from(p));
    }
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        let tc = PathBuf::from(home).join(".rustup").join("toolchains");
        if let Ok(entries) = std::fs::read_dir(&tc) {
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if !name.contains("windows-gnu") {
                    continue;
                }
                let target = e
                    .path()
                    .join("lib")
                    .join("rustlib")
                    .join("x86_64-pc-windows-gnu");
                ld_cands.push(target.join("bin").join("self-contained").join("ld.exe"));
                ld_cands.push(target.join("bin").join("ld.exe"));
                lib_cands.push(target.join("lib").join("self-contained"));
            }
        }
    }
    ld_cands.extend(which_candidates(&["ld.exe", "x86_64-w64-mingw32-ld.exe"]));
    let lib = lib_cands.into_iter().find(|d| d.join("crt2.o").is_file())?;
    let ld = ld_cands.into_iter().find(|p| p.is_file())?;
    Some((ld, lib))
}

/// Locate `ml64.exe`, `ld.exe` and the MinGW CRT directory on this host.
pub fn find_toolchain() -> Result<MasmToolchain> {
    if !cfg!(windows) {
        return Err(UirError::unsupported(
            "MASM x64 backend is only available on Windows hosts",
        ));
    }
    let ml64 = find_ml64().ok_or_else(|| {
        UirError::unsupported(
            "ml64.exe not found (set NYXO_ML64 or install the Visual Studio C++ build tools)",
        )
    })?;
    let (ld, lib_dir) = find_gnu_linker().ok_or_else(|| {
        UirError::unsupported(
            "GNU ld.exe / MinGW CRT not found (set NYXO_LD and NYXO_GNU_LIB, or install the x86_64-pc-windows-gnu Rust target)",
        )
    })?;
    Ok(MasmToolchain { ml64, ld, lib_dir })
}

/// True when the host has both the assembler and linker needed by this backend.
pub fn toolchain_available() -> bool {
    find_toolchain().is_ok()
}

fn slot_mem(slot: usize) -> String {
    format!("QWORD PTR [rbp - {}]", 8 * (slot + 1))
}

fn val_mem(v: ValueId) -> String {
    slot_mem(v as usize)
}

fn data_bytes(label: &str, bytes: &[u8], out: &mut String) {
    let mut parts: Vec<String> = bytes.iter().map(|b| b.to_string()).collect();
    parts.push("0".to_string());
    let _ = writeln!(out, "{} db {}", label, parts.join(","));
}

fn scalar_ty_supported(ty: &Ty) -> bool {
    matches!(
        ty,
        Ty::None | Ty::Bool | Ty::Int | Ty::Float32 | Ty::Float64 | Ty::Str | Ty::Tensor(_)
    )
}

struct ModuleEmitter {
    data: String,
    code: String,
    strings: BTreeMap<(usize, ValueId), String>,
    call_targets: BTreeMap<String, usize>,
    label_count: usize,
    print_symbols: bool,
}

impl ModuleEmitter {
    fn new() -> Self {
        ModuleEmitter {
            data: String::new(),
            code: String::new(),
            strings: BTreeMap::new(),
            call_targets: BTreeMap::new(),
            label_count: 0,
            print_symbols: false,
        }
    }

    fn fresh(&mut self, prefix: &str) -> String {
        self.label_count += 1;
        format!("L_{}_{}", prefix, self.label_count)
    }

    fn collect_strings(&mut self, fidx: usize, f: &Function) {
        for (vi, val) in f.values.iter().enumerate() {
            if let Inst::Const(Const::Str(s)) = &val.inst {
                let label = format!("uir_s_{}_{}", fidx, vi);
                data_bytes(&label, s.as_bytes(), &mut self.data);
                self.strings.insert((fidx, vi as ValueId), label);
            }
        }
    }

    fn str_label_of(&self, fidx: usize, f: &Function, v: ValueId) -> Option<String> {
        let mut cur = v;
        for _ in 0..64 {
            if let Some(l) = self.strings.get(&(fidx, cur)) {
                return Some(l.clone());
            }
            match &f.values.get(cur as usize)?.inst {
                Inst::Copy(x) => cur = *x,
                _ => return None,
            }
        }
        None
    }

    fn emit_function(&mut self, fidx: usize, f: &Function) -> Result<()> {
        let nslots_values = f.values.len();
        let max_phis = f
            .blocks
            .iter()
            .map(|b| {
                b.insts
                    .iter()
                    .filter(|v| matches!(f.values[**v as usize].inst, Inst::Phi(_)))
                    .count()
            })
            .max()
            .unwrap_or(0);
        let max_call_args = f
            .values
            .iter()
            .filter_map(|v| match &v.inst {
                Inst::Call { args, .. } => Some(args.len()),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let call_ret_slot = nslots_values;
        let phi_tmp_base = nslots_values + 1;
        let out_slot = nslots_values + 1 + max_phis;
        let total_slots = out_slot + 1;
        // The bottom 32 bytes are the Win64 shadow space; above that sits the
        // outgoing argument array for nested UIR calls at [rsp + 32].
        let raw_frame = 8 * total_slots + 32 + 8 * max_call_args;
        let frame = (raw_frame + 15) & !15;
        let epi = format!("L_f{}_epi", fidx);
        let trap = format!("L_f{}_trap", fidx);
        let _ = writeln!(self.code, "; UIR function {} ({})", fidx, f.name);
        let _ = writeln!(self.code, "uir_fn_{} PROC", fidx);
        self.code.push_str("  push rbp\n  mov rbp, rsp\n");
        let _ = writeln!(self.code, "  sub rsp, {}", frame);
        let _ = writeln!(self.code, "  mov {}, rdx", slot_mem(out_slot));
        for (i, p) in f.params.iter().enumerate() {
            let _ = writeln!(self.code, "  mov rax, QWORD PTR [rcx + {}]", 8 * i);
            let _ = writeln!(self.code, "  mov {}, rax", val_mem(*p));
        }
        let _ = writeln!(self.code, "  jmp L_f{}_bb0", fidx);

        for (bi, block) in f.blocks.iter().enumerate() {
            let _ = writeln!(self.code, "L_f{}_bb{}:", fidx, bi);
            for &v in &block.insts {
                self.emit_inst(fidx, f, v, call_ret_slot, &epi, &trap)?;
            }
            match &block.term {
                Term::Br(t) => {
                    self.emit_phi_copies(f, bi as BlockId, *t, phi_tmp_base, max_phis)?;
                    let _ = writeln!(self.code, "  jmp L_f{}_bb{}", fidx, t);
                }
                Term::CondBr {
                    cond,
                    then_block,
                    else_block,
                } => {
                    let else_edge = self.fresh(&format!("f{}_else", fidx));
                    let _ = writeln!(self.code, "  mov rax, {}", val_mem(*cond));
                    self.code.push_str("  test rax, rax\n");
                    let _ = writeln!(self.code, "  jz {}", else_edge);
                    self.emit_phi_copies(f, bi as BlockId, *then_block, phi_tmp_base, max_phis)?;
                    let _ = writeln!(self.code, "  jmp L_f{}_bb{}", fidx, then_block);
                    let _ = writeln!(self.code, "{}:", else_edge);
                    self.emit_phi_copies(f, bi as BlockId, *else_block, phi_tmp_base, max_phis)?;
                    let _ = writeln!(self.code, "  jmp L_f{}_bb{}", fidx, else_block);
                }
                Term::Return(Some(v)) => {
                    let _ = writeln!(self.code, "  mov rax, {}", val_mem(*v));
                    let _ = writeln!(self.code, "  mov rcx, {}", slot_mem(out_slot));
                    self.code
                        .push_str("  mov QWORD PTR [rcx], rax\n  xor eax, eax\n");
                    let _ = writeln!(self.code, "  jmp {}", epi);
                }
                Term::Return(None) => {
                    self.code.push_str("  xor eax, eax\n");
                    let _ = writeln!(self.code, "  jmp {}", epi);
                }
                Term::Unreachable => {
                    let _ = writeln!(self.code, "  jmp {}", trap);
                }
                Term::Throw(_) => {
                    return Err(UirError::unsupported(format!(
                        "fn '{}' uses exceptions, which the native MASM backend does not support",
                        f.name
                    )));
                }
            }
        }
        let _ = writeln!(self.code, "{}:", trap);
        self.code.push_str("  mov eax, 1\n");
        let _ = writeln!(self.code, "  jmp {}", epi);
        let _ = writeln!(self.code, "{}:", epi);
        self.code.push_str("  mov rsp, rbp\n  pop rbp\n  ret\n");
        let _ = writeln!(self.code, "uir_fn_{} ENDP", fidx);
        Ok(())
    }

    fn emit_phi_copies(
        &mut self,
        f: &Function,
        from: BlockId,
        to: BlockId,
        tmp_base: usize,
        max_phis: usize,
    ) -> Result<()> {
        let target = f
            .blocks
            .get(to as usize)
            .ok_or_else(|| UirError::unsupported(format!("branch to missing bb{}", to)))?;
        let mut phis: Vec<(ValueId, ValueId)> = Vec::new();
        for &v in &target.insts {
            if let Inst::Phi(incoming) = &f.values[v as usize].inst {
                let src = incoming
                    .iter()
                    .find(|(p, _)| *p == from)
                    .map(|(_, s)| *s)
                    .ok_or_else(|| {
                        UirError::unsupported(format!(
                            "phi v{} in bb{} has no incoming edge from bb{}",
                            v, to, from
                        ))
                    })?;
                phis.push((v, src));
            }
        }
        if phis.is_empty() {
            return Ok(());
        }
        if phis.len() > max_phis {
            return Err(UirError::unsupported("phi copy scratch overflow"));
        }
        for (k, (_, src)) in phis.iter().enumerate() {
            let _ = writeln!(self.code, "  mov rax, {}", val_mem(*src));
            let _ = writeln!(self.code, "  mov {}, rax", slot_mem(tmp_base + k));
        }
        for (k, (dst, _)) in phis.iter().enumerate() {
            let _ = writeln!(self.code, "  mov rax, {}", slot_mem(tmp_base + k));
            let _ = writeln!(self.code, "  mov {}, rax", val_mem(*dst));
        }
        Ok(())
    }

    fn emit_inst(
        &mut self,
        fidx: usize,
        f: &Function,
        v: ValueId,
        call_ret_slot: usize,
        _epi: &str,
        trap: &str,
    ) -> Result<()> {
        let val = &f.values[v as usize];
        let ty = &val.ty;
        if !scalar_ty_supported(ty) {
            return Err(UirError::unsupported(format!(
                "value v{} of type {} in fn '{}' is outside the native MASM scalar subset",
                v, ty, f.name
            )));
        }
        let dst = val_mem(v);
        match &val.inst {
            Inst::Param(_, _) | Inst::Phi(_) => Ok(()),
            Inst::Const(c) => {
                match c {
                    Const::Int(x) => {
                        let _ = writeln!(self.code, "  mov rax, 0{:016X}h", *x as u64);
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    Const::Bool(b) => {
                        let _ = writeln!(self.code, "  mov eax, {}", if *b { 1 } else { 0 });
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    Const::Float64(x) => {
                        let _ = writeln!(self.code, "  mov rax, 0{:016X}h", x.to_bits());
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    Const::Float32(x) => {
                        let _ = writeln!(self.code, "  mov eax, 0{:08X}h", x.to_bits());
                        let _ = writeln!(self.code, "  mov DWORD PTR {}, eax", dst);
                    }
                    Const::None | Const::Str(_) => {
                        // Strings are resolved by `print` directly from their data
                        // label; the slot itself holds a harmless placeholder.
                        self.code.push_str("  xor eax, eax\n");
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    other => {
                        return Err(UirError::unsupported(format!(
                            "constant {:?} in fn '{}' is not supported by the native MASM scalar backend",
                            other, f.name
                        )))
                    }
                }
                Ok(())
            }
            Inst::Copy(x) => {
                let _ = writeln!(self.code, "  mov rax, {}", val_mem(*x));
                let _ = writeln!(self.code, "  mov {}, rax", dst);
                Ok(())
            }
            Inst::Cast { value, to } => {
                let from = &f.values[*value as usize].ty;
                let src = val_mem(*value);
                match (from, to) {
                    (Ty::Int, Ty::Int) | (Ty::Bool, Ty::Bool) => {
                        let _ = writeln!(self.code, "  mov rax, {}", src);
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (Ty::Bool, Ty::Int) => {
                        let _ = writeln!(self.code, "  mov rax, {}", src);
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (Ty::Int, Ty::Bool) => {
                        let _ = writeln!(self.code, "  mov rax, {}", src);
                        self.code
                            .push_str("  cmp rax, 0\n  setne al\n  movzx eax, al\n");
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (Ty::Int | Ty::Bool, Ty::Float64) => {
                        let _ = writeln!(self.code, "  mov rax, {}", src);
                        self.code.push_str("  cvtsi2sd xmm0, rax\n");
                        let _ = writeln!(self.code, "  movsd QWORD PTR {}, xmm0", dst);
                    }
                    (Ty::Int | Ty::Bool, Ty::Float32) => {
                        let _ = writeln!(self.code, "  mov rax, {}", src);
                        self.code.push_str("  cvtsi2ss xmm0, rax\n");
                        let _ = writeln!(self.code, "  movss DWORD PTR {}, xmm0", dst);
                    }
                    (Ty::Float32, Ty::Float64) => {
                        let _ = writeln!(self.code, "  movss xmm0, DWORD PTR {}", src);
                        self.code.push_str("  cvtss2sd xmm0, xmm0\n");
                        let _ = writeln!(self.code, "  movsd QWORD PTR {}, xmm0", dst);
                    }
                    (Ty::Float64, Ty::Float32) => {
                        let _ = writeln!(self.code, "  movsd xmm0, QWORD PTR {}", src);
                        self.code.push_str("  cvtsd2ss xmm0, xmm0\n");
                        let _ = writeln!(self.code, "  movss DWORD PTR {}, xmm0", dst);
                    }
                    (Ty::Float64, Ty::Int) => {
                        let _ = writeln!(self.code, "  movsd xmm0, QWORD PTR {}", src);
                        // cvttsd2si matches Rust `as i64` for in-range values;
                        // out-of-range and NaN map to i64::MIN here (disclosed
                        // subset difference; normal numeric programs agree).
                        self.code.push_str("  cvttsd2si rax, xmm0\n");
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (Ty::Float32, Ty::Int) => {
                        let _ = writeln!(self.code, "  movss xmm0, DWORD PTR {}", src);
                        self.code.push_str("  cvttss2si rax, xmm0\n");
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (Ty::Float64 | Ty::Float32, Ty::Bool) => {
                        let (mv, ucom, mem) = if matches!(from, Ty::Float64) {
                            ("movsd", "ucomisd", "QWORD PTR")
                        } else {
                            ("movss", "ucomiss", "DWORD PTR")
                        };
                        let _ = writeln!(self.code, "  {} xmm0, {} {}", mv, mem, src);
                        self.code
                            .push_str("  xorps xmm1, xmm1\n  xor eax, eax\n  xor edx, edx\n");
                        let _ = writeln!(self.code, "  {} xmm0, xmm1", ucom);
                        self.code
                            .push_str("  setne al\n  setp dl\n  or al, dl\n  movzx eax, al\n");
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (a, b) if a == b && matches!(a, Ty::Str | Ty::None) => {
                        self.code.push_str("  xor eax, eax\n");
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (a, b) => {
                        return Err(UirError::unsupported(format!(
                            "cast {} -> {} in fn '{}' is not supported by the native MASM backend",
                            a, b, f.name
                        )))
                    }
                }
                Ok(())
            }
            Inst::Un { op, value } => {
                let src = val_mem(*value);
                match (ty, op) {
                    (Ty::Int, UnOp::Neg) => {
                        let _ = writeln!(self.code, "  mov rax, {}", src);
                        self.code.push_str("  neg rax\n");
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (Ty::Int, UnOp::Pos) => {
                        let _ = writeln!(self.code, "  mov rax, {}", src);
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (Ty::Int, UnOp::Invert) => {
                        let _ = writeln!(self.code, "  mov rax, {}", src);
                        self.code.push_str("  not rax\n");
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (Ty::Bool, UnOp::Not) => {
                        let _ = writeln!(self.code, "  mov rax, {}", src);
                        self.code.push_str("  xor rax, 1\n");
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (Ty::Float64, UnOp::Neg) => {
                        let _ =
                            writeln!(self.code, "  mov rax, 0{:016X}h", 0x8000_0000_0000_0000u64);
                        let _ = writeln!(self.code, "  mov rdx, {}", src);
                        self.code.push_str("  xor rax, rdx\n");
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (Ty::Float32, UnOp::Neg) => {
                        let _ = writeln!(self.code, "  mov eax, DWORD PTR {}", src);
                        self.code.push_str("  xor eax, 80000000h\n");
                        let _ = writeln!(self.code, "  mov DWORD PTR {}, eax", dst);
                    }
                    (Ty::Float64 | Ty::Float32, UnOp::Pos) => {
                        let _ = writeln!(self.code, "  mov rax, {}", src);
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (t, o) => {
                        return Err(UirError::unsupported(format!(
                        "unary {:?} on {} in fn '{}' is not supported by the native MASM backend",
                        o, t, f.name
                    )))
                    }
                }
                Ok(())
            }
            Inst::Bin { op, lhs, rhs } => match ty {
                Ty::Int => self.emit_int_bin(*op, *lhs, *rhs, v, trap, f),
                Ty::Float64 => self.emit_float_bin(true, *op, *lhs, *rhs, v, trap, f),
                Ty::Float32 => self.emit_float_bin(false, *op, *lhs, *rhs, v, trap, f),
                t => Err(UirError::unsupported(format!(
                    "binary {:?} on {} in fn '{}' is not supported by the native MASM backend",
                    op, t, f.name
                ))),
            },
            Inst::Cmp { op, lhs, rhs } => {
                if !matches!(ty, Ty::Bool) {
                    return Err(UirError::unsupported(format!(
                        "comparison producing {} in fn '{}' is not supported by the native MASM backend",
                        ty, f.name
                    )));
                }
                let lt = &f.values[*lhs as usize].ty;
                let rt = &f.values[*rhs as usize].ty;
                match (lt, rt) {
                    (Ty::Int | Ty::Bool, Ty::Int | Ty::Bool) => {
                        let _ = writeln!(self.code, "  mov rax, {}", val_mem(*lhs));
                        let _ = writeln!(self.code, "  mov rcx, {}", val_mem(*rhs));
                        self.code.push_str("  cmp rax, rcx\n");
                        let set = match op {
                            CmpOp::Eq => "sete",
                            CmpOp::NotEq => "setne",
                            CmpOp::Lt => "setl",
                            CmpOp::LtE => "setle",
                            CmpOp::Gt => "setg",
                            CmpOp::GtE => "setge",
                        };
                        let _ = writeln!(self.code, "  {} al", set);
                        self.code.push_str("  movzx eax, al\n");
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (Ty::Float64, Ty::Float64) | (Ty::Float32, Ty::Float32) => {
                        let is64 = matches!(lt, Ty::Float64);
                        let mem = if is64 { "QWORD PTR" } else { "DWORD PTR" };
                        let mov = if is64 { "movsd" } else { "movss" };
                        let ucom = if is64 { "ucomisd" } else { "ucomiss" };
                        let _ = writeln!(self.code, "  {} xmm0, {} {}", mov, mem, val_mem(*lhs));
                        let _ = writeln!(self.code, "  {} xmm0, {} {}", ucom, mem, val_mem(*rhs));
                        match op {
                            CmpOp::Eq => self.code.push_str("  sete al\n  setnp dl\n  and al, dl\n"),
                            CmpOp::NotEq => self.code.push_str("  setne al\n  setp dl\n  or al, dl\n"),
                            CmpOp::Lt => self.code.push_str("  setb al\n  setnp dl\n  and al, dl\n"),
                            CmpOp::LtE => self.code.push_str("  setbe al\n  setnp dl\n  and al, dl\n"),
                            CmpOp::Gt => self.code.push_str("  seta al\n"),
                            CmpOp::GtE => self.code.push_str("  setae al\n"),
                        }
                        self.code.push_str("  movzx eax, al\n");
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    (a, b) => {
                        return Err(UirError::unsupported(format!(
                            "comparison between {} and {} in fn '{}' is not supported by the native MASM backend",
                            a, b, f.name
                        )))
                    }
                }
                Ok(())
            }
            Inst::Call { callee, args } => {
                let target = *self.call_targets.get(callee).ok_or_else(|| {
                    UirError::unsupported(format!(
                        "fn '{}' calls unknown function '{}'",
                        f.name, callee
                    ))
                })?;
                // Outgoing argument array lives at [rsp + 32], above the 32-byte
                // shadow space reserved at the bottom of the frame.
                for (i, a) in args.iter().enumerate() {
                    let _ = writeln!(self.code, "  mov rax, {}", val_mem(*a));
                    let _ = writeln!(self.code, "  mov QWORD PTR [rsp + {}], rax", 32 + 8 * i);
                }
                self.code.push_str("  lea rcx, [rsp + 32]\n");
                let _ = writeln!(self.code, "  lea rdx, {}", slot_mem(call_ret_slot));
                let _ = writeln!(self.code, "  call uir_fn_{}", target);
                self.code.push_str("  test eax, eax\n");
                let _ = writeln!(self.code, "  jne {}", trap);
                let _ = writeln!(self.code, "  mov rax, {}", slot_mem(call_ret_slot));
                let _ = writeln!(self.code, "  mov {}, rax", dst);
                Ok(())
            }
            Inst::Builtin { op, args } => self.emit_builtin(fidx, f, op, args, v, trap),
            other => Err(UirError::unsupported(format!(
                "instruction {} in fn '{}' is not supported by the native MASM backend",
                other.op_name(),
                f.name
            ))),
        }
    }

    fn emit_builtin(
        &mut self,
        fidx: usize,
        f: &Function,
        op: &Builtin,
        args: &[ValueId],
        v: ValueId,
        trap: &str,
    ) -> Result<()> {
        self.print_symbols = true;
        let dst = val_mem(v);
        match op {
            Builtin::Print => {
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        self.code
                            .push_str("  lea rcx, uir_fmt_space\n  xor eax, eax\n  call printf\n");
                    }
                    let aty = &f.values[*a as usize].ty;
                    match aty {
                        Ty::Int => {
                            let _ = writeln!(self.code, "  lea rcx, uir_fmt_i64");
                            let _ = writeln!(self.code, "  mov rdx, {}", val_mem(*a));
                            self.code.push_str("  xor eax, eax\n  call printf\n");
                        }
                        Ty::Bool => {
                            let lfalse = self.fresh(&format!("f{}_pfalse", fidx));
                            let ldone = self.fresh(&format!("f{}_pdone", fidx));
                            let _ = writeln!(self.code, "  mov rax, {}", val_mem(*a));
                            self.code.push_str("  test rax, rax\n");
                            let _ = writeln!(self.code, "  jz {}", lfalse);
                            self.code.push_str("  lea rdx, uir_str_true\n");
                            let _ = writeln!(self.code, "  jmp {}", ldone);
                            let _ = writeln!(self.code, "{}:", lfalse);
                            self.code.push_str("  lea rdx, uir_str_false\n");
                            let _ = writeln!(self.code, "{}:", ldone);
                            self.code
                                .push_str("  lea rcx, uir_fmt_s\n  xor eax, eax\n  call printf\n");
                        }
                        Ty::Str => {
                            let label = self.str_label_of(fidx, f, *a).ok_or_else(|| {
                                UirError::unsupported(format!(
                                    "print of a non-constant string in fn '{}' is not supported by the native MASM backend",
                                    f.name
                                ))
                            })?;
                            let _ = writeln!(self.code, "  lea rcx, uir_fmt_s");
                            let _ = writeln!(self.code, "  lea rdx, {}", label);
                            self.code.push_str("  xor eax, eax\n  call printf\n");
                        }
                        Ty::None => {
                            self.code.push_str("  lea rcx, uir_fmt_s\n  lea rdx, uir_str_none\n  xor eax, eax\n  call printf\n");
                        }
                        Ty::Float64 => {
                            // Windows x64 varargs: a floating-point argument is
                            // passed in the matching integer slot (RDX here)
                            // *and* in XMM1, so the callee's va_arg reads the
                            // same bit pattern from either side.
                            let _ = writeln!(self.code, "  lea rcx, uir_fmt_f64");
                            let _ = writeln!(self.code, "  mov rdx, QWORD PTR {}", val_mem(*a));
                            let _ = writeln!(self.code, "  movsd xmm1, QWORD PTR {}", val_mem(*a));
                            self.code.push_str("  mov eax, 1\n  call printf\n");
                        }
                        Ty::Float32 => {
                            let _ = writeln!(self.code, "  lea rcx, uir_fmt_f32");
                            let _ = writeln!(self.code, "  movss xmm1, DWORD PTR {}", val_mem(*a));
                            self.code
                                .push_str("  cvtss2sd xmm1, xmm1\n  movsd QWORD PTR [rsp + 8], xmm1\n  mov rdx, QWORD PTR [rsp + 8]\n  mov eax, 1\n  call printf\n");
                        }
                        other => {
                            return Err(UirError::unsupported(format!(
                            "print of {} in fn '{}' is not supported by the native MASM backend",
                            other, f.name
                        )))
                        }
                    }
                }
                self.code.push_str(
                    "  lea rcx, uir_fmt_nl\n  xor eax, eax\n  call printf\n  xor eax, eax\n",
                );
                let _ = writeln!(self.code, "  mov {}, rax", dst);
                Ok(())
            }
            Builtin::Abs => {
                let a = args
                    .first()
                    .ok_or_else(|| UirError::runtime("abs expects 1 argument"))?;
                let aty = &f.values[*a as usize].ty;
                match aty {
                    Ty::Int => {
                        let l_neg = self.fresh("abs_neg");
                        let l_done = self.fresh("abs_done");
                        let _ = writeln!(self.code, "  mov rax, {}", val_mem(*a));
                        self.code.push_str("  test rax, rax\n");
                        let _ = writeln!(self.code, "  jns {}", l_done);
                        self.code.push_str("  neg rax\n");
                        let _ = writeln!(self.code, "{}:", l_neg);
                        let _ = writeln!(self.code, "{}:", l_done);
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    Ty::Float64 => {
                        let _ = writeln!(self.code, "  mov rax, {}", val_mem(*a));
                        self.code
                            .push_str("  mov rcx, 7FFFFFFFFFFFFFFFh\n  and rax, rcx\n");
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    Ty::Float32 => {
                        let _ = writeln!(self.code, "  mov eax, DWORD PTR {}", val_mem(*a));
                        self.code.push_str("  and eax, 7FFFFFFFh\n");
                        let _ = writeln!(self.code, "  mov DWORD PTR {}, eax", dst);
                    }
                    _ => {
                        return Err(UirError::unsupported(format!(
                            "abs on {} is not supported by the native MASM backend",
                            aty
                        )))
                    }
                }
                Ok(())
            }
            Builtin::Min | Builtin::Max => {
                if args.len() != 2 {
                    return Err(UirError::runtime("min/max expect 2 arguments"));
                }
                let aty = &f.values[args[0] as usize].ty;
                let is_min = matches!(op, Builtin::Min);
                match aty {
                    Ty::Int => {
                        let _ = writeln!(self.code, "  mov rax, {}", val_mem(args[0]));
                        let _ = writeln!(self.code, "  mov rcx, {}", val_mem(args[1]));
                        self.code.push_str("  cmp rax, rcx\n");
                        let _ = writeln!(
                            self.code,
                            "  {} rax, rcx",
                            if is_min { "cmovg" } else { "cmovl" }
                        );
                        let _ = writeln!(self.code, "  mov {}, rax", dst);
                    }
                    Ty::Float64 => {
                        let mem = "QWORD PTR";
                        let _ = writeln!(self.code, "  movsd xmm0, {} {}", mem, val_mem(args[0]));
                        let _ = writeln!(self.code, "  movsd xmm1, {} {}", mem, val_mem(args[1]));
                        let _ = writeln!(
                            self.code,
                            "  {} xmm0, xmm1",
                            if is_min { "minsd" } else { "maxsd" }
                        );
                        let _ = writeln!(self.code, "  movsd {} {}, xmm0", mem, dst);
                    }
                    Ty::Float32 => {
                        let _ = writeln!(self.code, "  movss xmm0, DWORD PTR {}", val_mem(args[0]));
                        let _ = writeln!(self.code, "  movss xmm1, DWORD PTR {}", val_mem(args[1]));
                        let _ = writeln!(
                            self.code,
                            "  {} xmm0, xmm1",
                            if is_min { "minss" } else { "maxss" }
                        );
                        let _ = writeln!(self.code, "  movss DWORD PTR {}, xmm0", dst);
                    }
                    _ => {
                        return Err(UirError::unsupported(format!(
                            "min/max on {} is not supported by the native MASM backend",
                            aty
                        )))
                    }
                }
                Ok(())
            }
            Builtin::Sqrt => {
                let a = args
                    .first()
                    .ok_or_else(|| UirError::runtime("sqrt expects 1 argument"))?;
                let aty = &f.values[*a as usize].ty;
                match aty {
                    Ty::Float64 => {
                        let _ = writeln!(self.code, "  movsd xmm0, QWORD PTR {}", val_mem(*a));
                        self.code.push_str("  sqrtsd xmm0, xmm0\n");
                        let _ = writeln!(self.code, "  movsd QWORD PTR {}, xmm0", dst);
                    }
                    Ty::Float32 => {
                        let _ = writeln!(self.code, "  movss xmm0, DWORD PTR {}", val_mem(*a));
                        self.code.push_str("  sqrtss xmm0, xmm0\n");
                        let _ = writeln!(self.code, "  movss DWORD PTR {}, xmm0", dst);
                    }
                    _ => {
                        return Err(UirError::unsupported(format!(
                            "sqrt on {} is not supported by the native MASM backend",
                            aty
                        )))
                    }
                }
                Ok(())
            }
            Builtin::RangeCond => {
                if args.len() != 3 {
                    return Err(UirError::runtime("range_cond expects 3 arguments"));
                }
                let l_pos = self.fresh("rc_pos");
                let l_neg = self.fresh("rc_neg");
                let l_done = self.fresh("rc_done");
                let _ = writeln!(self.code, "  mov rax, {}", val_mem(args[0]));
                let _ = writeln!(self.code, "  mov rcx, {}", val_mem(args[1]));
                let _ = writeln!(self.code, "  mov rdx, {}", val_mem(args[2]));
                self.code.push_str("  test rdx, rdx\n");
                let _ = writeln!(self.code, "  js {}", l_neg);
                self.code.push_str("  cmp rax, rcx\n  setl al\n");
                let _ = writeln!(self.code, "  jmp {}", l_done);
                let _ = writeln!(self.code, "{}:", l_neg);
                self.code.push_str("  cmp rdx, 0\n");
                let l_zero = self.fresh("rc_zero");
                let _ = writeln!(self.code, "  je {}", l_zero);
                self.code.push_str("  cmp rax, rcx\n  setg al\n");
                let _ = writeln!(self.code, "  jmp {}", l_done);
                let _ = writeln!(self.code, "{}:", l_zero);
                self.code.push_str("  xor eax, eax\n");
                let _ = writeln!(self.code, "{}:", l_done);
                self.code.push_str("  movzx eax, al\n");
                let _ = writeln!(self.code, "  mov {}, rax", dst);
                let _ = l_pos;
                Ok(())
            }
            Builtin::Assert => {
                let a = args
                    .first()
                    .ok_or_else(|| UirError::runtime("assert expects a condition"))?;
                let _ = writeln!(self.code, "  mov rax, {}", val_mem(*a));
                self.code.push_str("  test rax, rax\n");
                let _ = writeln!(self.code, "  jz {}", trap);
                self.code.push_str("  xor eax, eax\n");
                let _ = writeln!(self.code, "  mov {}, rax", dst);
                Ok(())
            }
            Builtin::Len | Builtin::ToStr => Err(UirError::unsupported(format!(
                "builtin {} in fn '{}' is not supported by the native MASM backend",
                op.name(),
                f.name
            ))),
        }
    }

    fn emit_int_bin(
        &mut self,
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
        v: ValueId,
        trap: &str,
        f: &Function,
    ) -> Result<()> {
        let dst = val_mem(v);
        let _ = writeln!(self.code, "  mov rax, {}", val_mem(lhs));
        let _ = writeln!(self.code, "  mov rcx, {}", val_mem(rhs));
        match op {
            BinOp::Add => self.code.push_str("  add rax, rcx\n"),
            BinOp::Sub => self.code.push_str("  sub rax, rcx\n"),
            BinOp::Mul => self.code.push_str("  imul rax, rcx\n"),
            BinOp::Div | BinOp::FloorDiv | BinOp::Mod => {
                let l_ok = self.fresh("div_ok");
                let l_store = self.fresh("div_store");
                self.code.push_str("  test rcx, rcx\n");
                let _ = writeln!(self.code, "  jz {}", trap);
                // Overflow corner i64::MIN / -1: `idiv` traps, while UIR defines
                // Div/FloorDiv as MIN and Mod as 0.
                self.code
                    .push_str("  mov r8, 8000000000000000h\n  cmp rax, r8\n");
                let _ = writeln!(self.code, "  jne {}", l_ok);
                self.code.push_str("  cmp rcx, -1\n");
                if matches!(op, BinOp::Mod) {
                    let _ = writeln!(self.code, "  jne {}", l_ok);
                    self.code.push_str("  xor eax, eax\n");
                    let _ = writeln!(self.code, "  jmp {}", l_store);
                } else {
                    let _ = writeln!(self.code, "  jne {}", l_ok);
                    let _ = writeln!(self.code, "  jmp {}", l_store);
                }
                let _ = writeln!(self.code, "{}:", l_ok);
                self.code.push_str("  cqo\n  idiv rcx\n");
                match op {
                    BinOp::FloorDiv => {
                        self.code.push_str("  test rdx, rdx\n");
                        let _ = writeln!(self.code, "  jz {}", l_store);
                        // If remainder and divisor have opposite signs, q -= 1.
                        self.code.push_str(
                            "  mov r8, rdx\n  shr r8, 63\n  mov r9, rcx\n  shr r9, 63\n  cmp r8, r9\n",
                        );
                        let _ = writeln!(self.code, "  je {}", l_store);
                        self.code.push_str("  sub rax, 1\n");
                    }
                    BinOp::Mod => {
                        self.code.push_str("  mov rax, rdx\n  test rdx, rdx\n");
                        let _ = writeln!(self.code, "  jz {}", l_store);
                        self.code.push_str(
                            "  mov r8, rdx\n  shr r8, 63\n  mov r9, rcx\n  shr r9, 63\n  cmp r8, r9\n",
                        );
                        let _ = writeln!(self.code, "  je {}", l_store);
                        self.code.push_str("  add rax, rcx\n");
                    }
                    BinOp::Div => {}
                    _ => unreachable!(),
                }
                let _ = writeln!(self.code, "{}:", l_store);
            }
            BinOp::Pow => {
                let l_loop = self.fresh("pow_loop");
                let l_skip = self.fresh("pow_skip");
                let l_done = self.fresh("pow_done");
                self.code.push_str("  test rcx, rcx\n");
                let _ = writeln!(self.code, "  js {}", trap);
                self.code.push_str("  mov rdx, 1\n");
                let _ = writeln!(self.code, "  jz {}", l_done);
                let _ = writeln!(self.code, "{}:", l_loop);
                self.code.push_str("  test rcx, 1\n");
                let _ = writeln!(self.code, "  jz {}", l_skip);
                self.code.push_str("  imul rdx, rax\n");
                let _ = writeln!(self.code, "{}:", l_skip);
                self.code.push_str("  shr rcx, 1\n");
                let _ = writeln!(self.code, "  jz {}", l_done);
                self.code.push_str("  imul rax, rax\n");
                let _ = writeln!(self.code, "  jmp {}", l_loop);
                let _ = writeln!(self.code, "{}:", l_done);
                self.code.push_str("  mov rax, rdx\n");
            }
            BinOp::Shl | BinOp::Shr => {
                self.code.push_str("  cmp rcx, 64\n");
                let _ = writeln!(self.code, "  jae {}", trap);
                if matches!(op, BinOp::Shl) {
                    self.code.push_str("  shl rax, cl\n");
                } else {
                    self.code.push_str("  sar rax, cl\n");
                }
            }
            BinOp::BitAnd => self.code.push_str("  and rax, rcx\n"),
            BinOp::BitOr => self.code.push_str("  or rax, rcx\n"),
            BinOp::BitXor => self.code.push_str("  xor rax, rcx\n"),
        }
        let _ = writeln!(self.code, "  mov {}, rax", dst);
        let _ = f;
        Ok(())
    }

    fn emit_float_bin(
        &mut self,
        is64: bool,
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
        v: ValueId,
        trap: &str,
        f: &Function,
    ) -> Result<()> {
        let dst = val_mem(v);
        let (mov, suffix, mem) = if is64 {
            ("movsd", "sd", "QWORD PTR")
        } else {
            ("movss", "ss", "DWORD PTR")
        };
        match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                // UIR traps on float division by zero (see eval::eval_float_bin).
                if matches!(op, BinOp::Div) {
                    let _ = writeln!(self.code, "  {} xmm1, {} {}", mov, mem, val_mem(rhs));
                    let zero = if is64 {
                        "xorpd xmm2, xmm2"
                    } else {
                        "xorps xmm2, xmm2"
                    };
                    self.code.push_str("  ");
                    self.code.push_str(zero);
                    self.code.push('\n');
                    let _ = writeln!(
                        self.code,
                        "  {} xmm1, xmm2",
                        if is64 { "ucomisd" } else { "ucomiss" }
                    );
                    let l_ok = self.fresh("fdiv_ok");
                    let _ = writeln!(self.code, "  jne {}", l_ok);
                    let _ = writeln!(self.code, "  jp {}", l_ok);
                    let _ = writeln!(self.code, "  jmp {}", trap);
                    let _ = writeln!(self.code, "{}:", l_ok);
                }
                let insn = match op {
                    BinOp::Add => "add",
                    BinOp::Sub => "sub",
                    BinOp::Mul => "mul",
                    BinOp::Div => "div",
                    _ => unreachable!(),
                };
                let _ = writeln!(self.code, "  {} xmm0, {} {}", mov, mem, val_mem(lhs));
                let _ = writeln!(
                    self.code,
                    "  {}{} xmm0, {} {}",
                    insn,
                    suffix,
                    mem,
                    val_mem(rhs)
                );
                let _ = writeln!(self.code, "  {} {} {}, xmm0", mov, mem, dst);
                Ok(())
            }
            BinOp::Mod => {
                // fmod via CRT `fmod`/`fmodf` would require the C runtime; keep
                // the native subset explicit.
                Err(UirError::unsupported(format!(
                    "floating-point Mod in fn '{}' is not supported by the native MASM backend",
                    f.name
                )))
            }
            other => Err(UirError::unsupported(format!(
                "floating-point {:?} in fn '{}' is not supported by the native MASM backend",
                other, f.name
            ))),
        }
    }

    fn emit_main(&mut self, entry_idx: usize, entry: &Function) -> Result<bool> {
        if !entry.params.is_empty() {
            return Err(UirError::unsupported(format!(
                "entry function '{}' has parameters; standalone AOT requires a zero-argument entry",
                entry.name
            )));
        }
        let print_result = match &entry.ret_ty {
            Ty::None => None,
            Ty::Int => Some(Ty::Int),
            Ty::Bool => Some(Ty::Bool),
            other => {
                return Err(UirError::unsupported(format!(
                "entry function '{}' returns {}; standalone AOT can only return None, Int or Bool",
                entry.name, other
            )))
            }
        };
        self.print_symbols = true;
        self.code.push_str("main PROC\n  sub rsp, 40\n");
        self.code
            .push_str("  lea rdx, [rsp + 32]\n  xor ecx, ecx\n");
        let _ = writeln!(self.code, "  call uir_fn_{}", entry_idx);
        self.code.push_str("  test eax, eax\n  jne uir_main_fail\n");
        match print_result {
            None => {}
            Some(Ty::Int) => {
                self.code.push_str(
                    "  lea rcx, uir_fmt_i64\n  mov rdx, QWORD PTR [rsp + 32]\n  xor eax, eax\n  call printf\n  lea rcx, uir_fmt_nl\n  xor eax, eax\n  call printf\n",
                );
            }
            Some(Ty::Bool) => {
                self.code.push_str(
                    "  mov rax, QWORD PTR [rsp + 32]\n  test rax, rax\n  jz uir_main_bfalse\n  lea rdx, uir_str_true\n  jmp uir_main_bdone\nuir_main_bfalse:\n  lea rdx, uir_str_false\nuir_main_bdone:\n  lea rcx, uir_fmt_s\n  xor eax, eax\n  call printf\n  lea rcx, uir_fmt_nl\n  xor eax, eax\n  call printf\n",
                );
            }
            _ => unreachable!(),
        }
        self.code.push_str(
            "  xor eax, eax\n  add rsp, 40\n  ret\nuir_main_fail:\n  mov eax, 1\n  add rsp, 40\n  ret\nmain ENDP\n",
        );
        Ok(print_result.is_some())
    }

    /// JIT DLL entry `int64_t uir_jit_entry(int64_t argc, const int64_t* argv, int64_t* out)`.
    fn emit_jit_wrapper(&mut self, entry_idx: usize, entry: &Function) -> Result<()> {
        let n = entry.params.len();
        let raw_frame = 8 * n + 96;
        let frame = (raw_frame + 15) & !15;
        // Outgoing args sit above the 32-byte shadow area at [rsp + 32]; the
        // frame is large enough that they never overlap the two locals at
        // [rbp - 8]/[rbp - 16].
        let args_off = 32usize;
        self.code
            .push_str("uir_jit_entry PROC\n  push rbp\n  mov rbp, rsp\n");
        let _ = writeln!(self.code, "  sub rsp, {}", frame);
        let _ = writeln!(self.code, "  mov QWORD PTR [rbp - 8], rdx");
        let _ = writeln!(self.code, "  mov QWORD PTR [rbp - 16], r8");
        let _ = writeln!(self.code, "  cmp rcx, {}", n);
        self.code.push_str("  jne uir_jit_bad_arity\n");
        for i in 0..n {
            let _ = writeln!(self.code, "  mov rax, QWORD PTR [rdx + {}]", 8 * i);
            let _ = writeln!(
                self.code,
                "  mov QWORD PTR [rsp + {}], rax",
                args_off + 8 * i
            );
        }
        let _ = writeln!(self.code, "  lea rcx, [rsp + {}]", args_off);
        let _ = writeln!(self.code, "  mov rdx, QWORD PTR [rbp - 16]");
        let _ = writeln!(self.code, "  call uir_fn_{}", entry_idx);
        self.code.push_str("  mov rsp, rbp\n  pop rbp\n  ret\nuir_jit_bad_arity:\n  mov eax, 2\n  mov rsp, rbp\n  pop rbp\n  ret\nuir_jit_entry ENDP\n");
        Ok(())
    }

    fn finish(self) -> String {
        let mut out = String::new();
        out.push_str("option casemap:none\n");
        if self.print_symbols {
            out.push_str("printf PROTO :QWORD, :VARARG\n");
        }
        out.push_str(".data\n");
        out.push_str("uir_fmt_i64 db \"%lld\",0\n");
        out.push_str("uir_fmt_s db \"%s\",0\n");
        out.push_str("uir_fmt_space db \" \",0\n");
        out.push_str("uir_fmt_nl db 10,0\n");
        out.push_str("uir_fmt_f64 db \"%.17g\",0\n");
        out.push_str("uir_fmt_f32 db \"%.9g\",0\n");
        out.push_str("uir_str_true db \"True\",0\n");
        out.push_str("uir_str_false db \"False\",0\n");
        out.push_str("uir_str_none db \"None\",0\n");
        out.push_str(&self.data);
        out.push_str(".code\n");
        out.push_str(&self.code);
        out.push_str("END\n");
        out
    }
}

fn prepare(module: &Module) -> Result<ModuleEmitter> {
    let mut em = ModuleEmitter::new();
    em.call_targets = module
        .funcs
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name.clone(), i))
        .collect();
    for (fidx, f) in module.funcs.iter().enumerate() {
        em.collect_strings(fidx, f);
    }
    Ok(em)
}

/// Emit complete MASM source for a scalar UIR module with a standalone `main`.
/// The module must have a zero-argument entry function.
pub fn emit_masm(module: &Module) -> Result<(String, AotReport)> {
    let entry_name = module
        .entry
        .as_ref()
        .ok_or_else(|| UirError::unsupported("module has no entry function for AOT"))?;
    let entry_idx = module
        .func_index(entry_name)
        .ok_or_else(|| UirError::verify(format!("entry function '{}' not found", entry_name)))?;
    let mut em = prepare(module)?;
    let mut instr_count = 0usize;
    let mut names = Vec::new();
    for (fidx, f) in module.funcs.iter().enumerate() {
        instr_count += f.blocks.iter().map(|b| b.insts.len()).sum::<usize>();
        em.emit_function(fidx, f)?;
        names.push(f.name.clone());
    }
    let printed = em.emit_main(entry_idx, &module.funcs[entry_idx])?;
    let src = em.finish();
    let report = AotReport {
        backend: "uir-masm-x64",
        functions: names,
        instructions: instr_count,
        entry_printed_result: printed,
        assembly_bytes: src.len(),
    };
    Ok((src, report))
}

/// Emit MASM source for a JIT shared library exporting `uir_jit_entry`.
/// `entry_idx` is the index of the function wrapped by the entry point.
pub(crate) fn emit_jit_dll_masm(module: &Module, entry_idx: usize) -> Result<String> {
    let mut em = prepare(module)?;
    // Emit only functions transitively reachable from the JIT entry: unrelated
    // functions in the module (for example a `main` that prints) must not pull
    // imports such as printf into the in-process DLL.
    let mut reachable = vec![false; module.funcs.len()];
    let mut stack = vec![entry_idx];
    while let Some(fi) = stack.pop() {
        if fi >= module.funcs.len() || reachable[fi] {
            continue;
        }
        reachable[fi] = true;
        for v in &module.funcs[fi].values {
            if let Inst::Call { callee, .. } = &v.inst {
                if let Some(ci) = module.func_index(callee) {
                    stack.push(ci);
                }
            }
        }
    }
    for (fidx, f) in module.funcs.iter().enumerate() {
        if reachable[fidx] {
            em.emit_function(fidx, f)?;
        }
    }
    em.emit_jit_wrapper(entry_idx, &module.funcs[entry_idx])?;
    Ok(em.finish())
}

/// Assemble a MASM source file to a COFF object with `ml64`.
pub fn assemble_object(tc: &MasmToolchain, asm_path: &Path, obj_path: &Path) -> Result<()> {
    let out = Command::new(&tc.ml64)
        .arg("/nologo")
        .arg("/c")
        .arg(format!("/Fo{}", obj_path.display()))
        .arg(asm_path)
        .output()
        .map_err(|e| UirError::backend(format!("failed to launch ml64: {}", e)))?;
    if !out.status.success() {
        return Err(UirError::backend(format!(
            "ml64 failed ({}): {}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(())
}

/// Assemble and link MASM source into a standalone Windows console executable.
pub fn assemble_and_link(asm: &str, exe_path: &Path) -> Result<AotReport> {
    let tc = find_toolchain()?;
    let exe_path = std::path::absolute(exe_path)
        .map_err(|e| UirError::backend(format!("bad output path: {}", e)))?;
    let stem = exe_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("uir_aot");
    let dir = exe_path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&dir)
        .map_err(|e| UirError::backend(format!("cannot create output directory: {}", e)))?;
    // Assemble in a private scratch directory so no `.asm`/`.obj` files are
    // left next to the output executable (deployment bundles verify every file
    // under the bundle directory against their manifest).
    static NEXT_SCRATCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT_SCRATCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let scratch = std::env::temp_dir().join(format!(
        "nyxo_uir_aot_{}_{}_{}",
        std::process::id(),
        n,
        stem
    ));
    std::fs::create_dir_all(&scratch)
        .map_err(|e| UirError::backend(format!("cannot create scratch directory: {}", e)))?;
    let build = (|| -> Result<()> {
        let asm_path = scratch.join("module.asm");
        let obj_path = scratch.join("module.obj");
        std::fs::write(&asm_path, asm).map_err(|e| {
            UirError::backend(format!("cannot write {}: {}", asm_path.display(), e))
        })?;
        assemble_object(&tc, &asm_path, &obj_path)?;
        let crt2 = tc.lib_dir.join("crt2.o");
        let mut cmd = Command::new(&tc.ld);
        cmd.arg("-m")
            .arg("i386pep")
            .arg("--entry")
            .arg("mainCRTStartup")
            .arg("-o")
            .arg(&exe_path)
            .arg(&crt2)
            .arg(&obj_path)
            .arg(format!("-L{}", tc.lib_dir.display()))
            .args([
                "-lmingw32",
                "-lmsvcrt",
                "-lgcc",
                "-lkernel32",
                "-lmingwex",
                "-luser32",
                "-ladvapi32",
                "-lshell32",
            ]);
        let out = cmd
            .output()
            .map_err(|e| UirError::backend(format!("failed to launch ld: {}", e)))?;
        if !out.status.success() {
            return Err(UirError::backend(format!(
                "ld failed ({}): {}\n{}",
                out.status,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            )));
        }
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&scratch);
    build?;
    Ok(AotReport {
        backend: "uir-masm-x64",
        functions: Vec::new(),
        instructions: 0,
        entry_printed_result: false,
        assembly_bytes: asm.len(),
    })
}

/// Emit, assemble and link `module` into a standalone executable.  Returns the
/// emitter report plus the output path.
pub fn compile_module(module: &Module, exe_path: &Path) -> Result<AotReport> {
    let (src, report) = emit_masm(module)?;
    let _ = assemble_and_link(&src, exe_path)?;
    Ok(report)
}
