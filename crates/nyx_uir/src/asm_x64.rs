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
//! Scalar SSA values are assigned to callee-saved GPR/XMM registers by CFG
//! liveness analysis and greedy graph colouring; values that cannot be
//! coloured (or functions above the analysis bound) stay in dedicated stack
//! slots.  Phi nodes are destroyed with parallel edge copies through
//! dedicated temporary slots, with cycle breaking when registers are swapped.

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

/// Callee-saved general-purpose registers on the Windows x64 ABI.  `rbp` is
/// reserved as the frame pointer and `rsp` is the stack pointer; values that
/// are live across calls stay in these registers because every generated
/// function saves/restores the subset it uses.
const CALLEE_GPRS: [&str; 7] = ["rbx", "rsi", "rdi", "r12", "r13", "r14", "r15"];
/// Callee-saved XMM registers (low 128 bits) on the Windows x64 ABI.
const CALLEE_XMMS: [&str; 10] = [
    "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
];

const GPR_SAVE_SLOTS: usize = CALLEE_GPRS.len();
const XMM_SAVE_SLOTS: usize = CALLEE_XMMS.len() * 2; // 16 bytes per saved XMM
/// Upper bound on per-function values considered for graph-colouring register
/// allocation.  Larger functions fall back cleanly to stack slots so emitter
/// memory stays bounded.
const MAX_REGALLOC_VALUES: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Loc {
    Gpr(u8),
    Xmm(u8),
    Stack(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValueClass {
    Gpr,
    Xmm,
    Other,
}

fn value_class(ty: &Ty) -> ValueClass {
    match ty {
        Ty::None | Ty::Bool | Ty::Int | Ty::Str | Ty::Tensor(_) => ValueClass::Gpr,
        Ty::Float32 | Ty::Float64 => ValueClass::Xmm,
        _ => ValueClass::Other,
    }
}

#[derive(Clone, Debug)]
struct Allocation {
    locs: Vec<Loc>,
    used_gprs: u16,
    used_xmms: u16,
}

fn bitset_words(n: usize) -> usize {
    (n + 63) / 64
}

fn bs_set(bits: &mut [u64], i: usize) {
    if i / 64 < bits.len() {
        bits[i / 64] |= 1u64 << (i % 64);
    }
}

fn bs_clear(bits: &mut [u64], i: usize) {
    if i / 64 < bits.len() {
        bits[i / 64] &= !(1u64 << (i % 64));
    }
}

fn bs_test(bits: &[u64], i: usize) -> bool {
    bits.get(i / 64)
        .map(|w| (w >> (i % 64)) & 1 != 0)
        .unwrap_or(false)
}

fn bs_or(dst: &mut [u64], src: &[u64]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d |= *s;
    }
}

fn add_interference(adj: &mut [u64], w: usize, a: usize, b: usize) {
    if a == b {
        return;
    }
    adj[a * w + b / 64] |= 1u64 << (b % 64);
    adj[b * w + a / 64] |= 1u64 << (a % 64);
}

/// Perform a linear-scan-independent graph-colouring pass for scalar values.
///
/// Liveness is computed exactly over the CFG (with phi operands modelled as
/// uses on incoming edges), an interference graph is built from live sets at
/// every definition and every phi/parameter entry, and each class is coloured
/// greedily in descending-degree order.  Uncoloured values remain in their
/// dedicated stack slot, so register pressure only changes speed, never
/// semantics.
fn allocate_registers(f: &Function) -> Allocation {
    let n = f.values.len();
    let mut alloc = Allocation {
        locs: (0..n).map(Loc::Stack).collect(),
        used_gprs: 0,
        used_xmms: 0,
    };
    if n == 0 || n > MAX_REGALLOC_VALUES {
        return alloc;
    }
    let nb = f.blocks.len();
    if nb == 0 {
        return alloc;
    }
    let w = bitset_words(n);
    let classes: Vec<ValueClass> = f.values.iter().map(|v| value_class(&v.ty)).collect();
    let mut used = vec![false; n];
    for block in &f.blocks {
        for &v in &block.insts {
            f.values[v as usize].inst.for_each_use(&mut |u| {
                if let Some(slot) = used.get_mut(u as usize) {
                    *slot = true;
                }
            });
        }
        block.term.for_each_use(&mut |u| {
            if let Some(slot) = used.get_mut(u as usize) {
                *slot = true;
            }
        });
    }
    let eligible: Vec<bool> = (0..n)
        .map(|v| used[v] && classes[v] != ValueClass::Other)
        .collect();

    // Phi sources are uses on the edge from their predecessor block.
    let mut phi_src = vec![vec![0u64; w]; nb];
    for target in &f.blocks {
        for &v in &target.insts {
            if let Inst::Phi(incoming) = &f.values[v as usize].inst {
                for (pred, src) in incoming {
                    if (*pred as usize) < nb {
                        bs_set(&mut phi_src[*pred as usize], *src as usize);
                    }
                }
            }
        }
    }

    let mut use_local = vec![vec![0u64; w]; nb];
    let mut defs = vec![vec![0u64; w]; nb];
    for b in 0..nb {
        let block = &f.blocks[b];
        let mut local_def = vec![0u64; w];
        for &v in &block.insts {
            if matches!(f.values[v as usize].inst, Inst::Phi(_)) {
                bs_set(&mut defs[b], v as usize);
                bs_set(&mut local_def, v as usize);
            }
        }
        for &v in &block.insts {
            let inst = &f.values[v as usize].inst;
            if matches!(inst, Inst::Phi(_)) {
                continue;
            }
            inst.for_each_use(&mut |u| {
                if !bs_test(&local_def, u as usize) {
                    bs_set(&mut use_local[b], u as usize);
                }
            });
            bs_set(&mut defs[b], v as usize);
            bs_set(&mut local_def, v as usize);
        }
        block.term.for_each_use(&mut |u| {
            if !bs_test(&local_def, u as usize) {
                bs_set(&mut use_local[b], u as usize);
            }
        });
    }

    let mut in_sets = vec![vec![0u64; w]; nb];
    let mut out_sets = vec![vec![0u64; w]; nb];
    loop {
        let mut changed = false;
        for b in 0..nb {
            let mut out = vec![0u64; w];
            for s in f.blocks[b].term.successors() {
                if (s as usize) < nb {
                    bs_or(&mut out, &in_sets[s as usize]);
                }
            }
            bs_or(&mut out, &phi_src[b]);
            let mut inn = use_local[b].clone();
            for i in 0..w {
                inn[i] |= out[i] & !defs[b][i];
            }
            if out != out_sets[b] || inn != in_sets[b] {
                out_sets[b] = out;
                in_sets[b] = inn;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut adj = vec![0u64; n * w];
    let add_live_edges = |v: usize, live: &[u64], adj: &mut [u64]| {
        if !eligible[v] {
            return;
        }
        for (wi, &word) in live.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let q = wi * 64 + tz;
                if q != v && q < n && eligible[q] && classes[q] == classes[v] {
                    add_interference(adj, w, v, q);
                }
            }
        }
    };
    for b in 0..nb {
        let block = &f.blocks[b];
        let mut live = out_sets[b].clone();
        block.term.for_each_use(&mut |u| {
            if (u as usize) < n {
                bs_set(&mut live, u as usize);
            }
        });
        for &v in block.insts.iter().rev() {
            let val = &f.values[v as usize];
            if matches!(val.inst, Inst::Phi(_)) {
                continue;
            }
            let vi = v as usize;
            add_live_edges(vi, &live, &mut adj);
            bs_clear(&mut live, vi);
            val.inst.for_each_use(&mut |u| {
                if (u as usize) < n {
                    bs_set(&mut live, u as usize);
                }
            });
        }
        let mut phi_vals: Vec<usize> = block
            .insts
            .iter()
            .map(|v| *v as usize)
            .filter(|v| matches!(f.values[*v].inst, Inst::Phi(_)))
            .collect();
        for &p in &phi_vals {
            add_live_edges(p, &live, &mut adj);
        }
        // All phi destinations in a block are written on entry; keep them in
        // distinct registers even when one is dead so an edge copy cannot
        // clobber a live phi result.
        phi_vals.sort_unstable();
        for i in 0..phi_vals.len() {
            for j in (i + 1)..phi_vals.len() {
                let (a, b) = (phi_vals[i], phi_vals[j]);
                if eligible[a] && eligible[b] && classes[a] == classes[b] {
                    add_interference(&mut adj, w, a, b);
                }
            }
        }
    }
    // Parameters are materialised together in the prologue, so every pair of
    // same-class parameters must occupy different locations.
    for i in 0..f.params.len() {
        for j in (i + 1)..f.params.len() {
            let (a, b) = (f.params[i] as usize, f.params[j] as usize);
            if a < n && b < n && eligible[a] && eligible[b] && classes[a] == classes[b] {
                add_interference(&mut adj, w, a, b);
            }
        }
    }

    for (class, k) in [
        (ValueClass::Gpr, CALLEE_GPRS.len()),
        (ValueClass::Xmm, CALLEE_XMMS.len()),
    ] {
        let mut order: Vec<usize> = (0..n)
            .filter(|&v| eligible[v] && classes[v] == class)
            .collect();
        let mut deg = vec![0u32; n];
        for &v in &order {
            deg[v] = adj[v * w..(v + 1) * w]
                .iter()
                .map(|x| x.count_ones())
                .sum::<u32>();
        }
        order.sort_by_key(|&v| (std::cmp::Reverse(deg[v]), v));
        let mut colors = vec![-1i16; n];
        for &v in &order {
            let mut forbidden = 0u32;
            let row = &adj[v * w..(v + 1) * w];
            for (wi, &word) in row.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let q = wi * 64 + tz;
                    if q < n {
                        let c = colors[q];
                        if c >= 0 {
                            forbidden |= 1u32 << (c as u32);
                        }
                    }
                }
            }
            for c in 0..k {
                if forbidden & (1u32 << c as u32) == 0 {
                    colors[v] = c as i16;
                    break;
                }
            }
        }
        for &v in &order {
            let c = colors[v];
            if c < 0 {
                continue;
            }
            let c = c as u8;
            match class {
                ValueClass::Gpr => {
                    alloc.locs[v] = Loc::Gpr(c);
                    alloc.used_gprs |= 1u16 << c;
                }
                ValueClass::Xmm => {
                    alloc.locs[v] = Loc::Xmm(c);
                    alloc.used_xmms |= 1u16 << c;
                }
                ValueClass::Other => {}
            }
        }
    }
    alloc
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
    locs: Vec<Loc>,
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
            locs: Vec::new(),
        }
    }

    fn loc(&self, v: ValueId) -> Loc {
        self.locs
            .get(v as usize)
            .copied()
            .unwrap_or(Loc::Stack(v as usize))
    }

    fn gpr_operand_for(&self, loc: Loc) -> String {
        match loc {
            Loc::Gpr(r) => CALLEE_GPRS[r as usize].to_string(),
            Loc::Stack(s) => slot_mem(s),
            Loc::Xmm(_) => unreachable!("XMM location used as GPR operand"),
        }
    }

    fn gpr_operand(&self, v: ValueId) -> String {
        self.gpr_operand_for(self.loc(v))
    }

    fn float_operand(&self, f: &Function, v: ValueId) -> String {
        let ty = &f.values[v as usize].ty;
        let mem = match ty {
            Ty::Float32 => "DWORD PTR",
            _ => "QWORD PTR",
        };
        match self.loc(v) {
            Loc::Xmm(r) => CALLEE_XMMS[r as usize].to_string(),
            Loc::Stack(s) => format!("{} [rbp - {}]", mem, 8 * (s + 1)),
            Loc::Gpr(_) => unreachable!("GPR location used as float operand"),
        }
    }

    fn float_move(&self, ty: &Ty) -> &'static str {
        if matches!(ty, Ty::Float32) {
            "movss"
        } else {
            "movsd"
        }
    }

    fn emit_load_gpr(&mut self, v: ValueId, reg: &str) {
        let op = self.gpr_operand(v);
        let _ = writeln!(self.code, "  mov {}, {}", reg, op);
    }

    fn emit_store_gpr(&mut self, v: ValueId, reg: &str) {
        let op = self.gpr_operand(v);
        let _ = writeln!(self.code, "  mov {}, {}", op, reg);
    }

    fn emit_load_float(&mut self, f: &Function, v: ValueId, xmm: &str) {
        let insn = self.float_move(&f.values[v as usize].ty);
        let op = self.float_operand(f, v);
        let _ = writeln!(self.code, "  {} {}, {}", insn, xmm, op);
    }

    fn emit_store_float(&mut self, f: &Function, v: ValueId, xmm: &str) {
        let insn = self.float_move(&f.values[v as usize].ty);
        let op = self.float_operand(f, v);
        let _ = writeln!(self.code, "  {} {}, {}", insn, op, xmm);
    }

    fn float_slot_operand(ty: &Ty, slot: usize) -> String {
        let width = if matches!(ty, Ty::Float32) {
            "DWORD PTR"
        } else {
            "QWORD PTR"
        };
        format!("{} [rbp - {}]", width, 8 * (slot + 1))
    }

    /// Move one scalar value between arbitrary allocated locations.  Scratch
    /// registers are volatile only; callee-saved values are never touched.
    fn emit_move_loc(&mut self, ty: &Ty, dst: Loc, src: Loc) -> Result<()> {
        if dst == src {
            return Ok(());
        }
        match (value_class(ty), src, dst) {
            (ValueClass::Gpr, Loc::Gpr(s), Loc::Gpr(d)) => {
                let _ = writeln!(
                    self.code,
                    "  mov {}, {}",
                    CALLEE_GPRS[d as usize], CALLEE_GPRS[s as usize]
                );
            }
            (ValueClass::Gpr, Loc::Gpr(s), Loc::Stack(d)) => {
                let _ = writeln!(
                    self.code,
                    "  mov {}, {}",
                    slot_mem(d),
                    CALLEE_GPRS[s as usize]
                );
            }
            (ValueClass::Gpr, Loc::Stack(s), Loc::Gpr(d)) => {
                let _ = writeln!(
                    self.code,
                    "  mov {}, {}",
                    CALLEE_GPRS[d as usize],
                    slot_mem(s)
                );
            }
            (ValueClass::Gpr, Loc::Stack(s), Loc::Stack(d)) => {
                let _ = writeln!(self.code, "  mov rax, {}", slot_mem(s));
                let _ = writeln!(self.code, "  mov {}, rax", slot_mem(d));
            }
            (ValueClass::Xmm, Loc::Xmm(s), Loc::Xmm(d)) => {
                let insn = self.float_move(ty);
                let _ = writeln!(
                    self.code,
                    "  {} {}, {}",
                    insn, CALLEE_XMMS[d as usize], CALLEE_XMMS[s as usize]
                );
            }
            (ValueClass::Xmm, Loc::Xmm(s), Loc::Stack(d)) => {
                let insn = self.float_move(ty);
                let dst_op = Self::float_slot_operand(ty, d);
                let _ = writeln!(
                    self.code,
                    "  {} {}, {}",
                    insn, dst_op, CALLEE_XMMS[s as usize]
                );
            }
            (ValueClass::Xmm, Loc::Stack(s), Loc::Xmm(d)) => {
                let insn = self.float_move(ty);
                let src_op = Self::float_slot_operand(ty, s);
                let _ = writeln!(
                    self.code,
                    "  {} {}, {}",
                    insn, CALLEE_XMMS[d as usize], src_op
                );
            }
            (ValueClass::Xmm, Loc::Stack(s), Loc::Stack(d)) => {
                let insn = self.float_move(ty);
                let src_op = Self::float_slot_operand(ty, s);
                let dst_op = Self::float_slot_operand(ty, d);
                let _ = writeln!(self.code, "  {} xmm0, {}", insn, src_op);
                let _ = writeln!(self.code, "  {} {}, xmm0", insn, dst_op);
            }
            (ValueClass::Other, _, _) => {
                return Err(UirError::unsupported(format!(
                    "cannot move value of type {} between registers",
                    ty
                )));
            }
            (ValueClass::Gpr, _, _) | (ValueClass::Xmm, _, _) => {
                return Err(UirError::unsupported(format!(
                    "misclassified value of type {} in register allocator",
                    ty
                )));
            }
        }
        Ok(())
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
        let alloc = allocate_registers(f);
        let used_gprs = alloc.used_gprs;
        let used_xmms = alloc.used_xmms;
        self.locs = alloc.locs;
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
        let gpr_save_base = out_slot + 1;
        let xmm_save_base = gpr_save_base + GPR_SAVE_SLOTS;
        let total_slots = xmm_save_base + XMM_SAVE_SLOTS;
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
        for (gi, reg) in CALLEE_GPRS.iter().enumerate() {
            if used_gprs & (1u16 << gi) != 0 {
                let _ = writeln!(self.code, "  mov {}, {}", slot_mem(gpr_save_base + gi), reg);
            }
        }
        for (xi, reg) in CALLEE_XMMS.iter().enumerate() {
            if used_xmms & (1u16 << xi) != 0 {
                let off = 8 * (xmm_save_base + 2 * xi + 2);
                let _ = writeln!(self.code, "  movups XMMWORD PTR [rbp - {}], {}", off, reg);
            }
        }
        let _ = writeln!(self.code, "  mov {}, rdx", slot_mem(out_slot));
        for (i, p) in f.params.iter().enumerate() {
            let ty = &f.values[*p as usize].ty;
            if value_class(ty) == ValueClass::Xmm {
                let (insn, width) = if matches!(ty, Ty::Float32) {
                    ("movss", "DWORD PTR")
                } else {
                    ("movsd", "QWORD PTR")
                };
                let _ = writeln!(self.code, "  {} xmm0, {} [rcx + {}]", insn, width, 8 * i);
                self.emit_store_float(f, *p, "xmm0");
            } else {
                let _ = writeln!(self.code, "  mov rax, QWORD PTR [rcx + {}]", 8 * i);
                self.emit_store_gpr(*p, "rax");
            }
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
                    self.emit_load_gpr(*cond, "rax");
                    self.code.push_str("  test rax, rax\n");
                    let _ = writeln!(self.code, "  jz {}", else_edge);
                    self.emit_phi_copies(f, bi as BlockId, *then_block, phi_tmp_base, max_phis)?;
                    let _ = writeln!(self.code, "  jmp L_f{}_bb{}", fidx, then_block);
                    let _ = writeln!(self.code, "{}:", else_edge);
                    self.emit_phi_copies(f, bi as BlockId, *else_block, phi_tmp_base, max_phis)?;
                    let _ = writeln!(self.code, "  jmp L_f{}_bb{}", fidx, else_block);
                }
                Term::Return(Some(v)) => {
                    let ty = &f.values[*v as usize].ty;
                    match value_class(ty) {
                        ValueClass::Xmm => {
                            self.emit_load_float(f, *v, "xmm0");
                            let _ = writeln!(self.code, "  mov rcx, {}", slot_mem(out_slot));
                            if matches!(ty, Ty::Float32) {
                                self.code.push_str("  movd eax, xmm0\n");
                                self.code.push_str("  mov QWORD PTR [rcx], rax\n");
                            } else {
                                self.code.push_str("  movsd QWORD PTR [rcx], xmm0\n");
                            }
                        }
                        _ => {
                            self.emit_load_gpr(*v, "rax");
                            let _ = writeln!(self.code, "  mov rcx, {}", slot_mem(out_slot));
                            self.code.push_str("  mov QWORD PTR [rcx], rax\n");
                        }
                    }
                    self.code.push_str("  xor eax, eax\n");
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
        for (xi, reg) in CALLEE_XMMS.iter().enumerate() {
            if used_xmms & (1u16 << xi) != 0 {
                let off = 8 * (xmm_save_base + 2 * xi + 2);
                let _ = writeln!(self.code, "  movups {}, XMMWORD PTR [rbp - {}]", reg, off);
            }
        }
        for (gi, reg) in CALLEE_GPRS.iter().enumerate() {
            if used_gprs & (1u16 << gi) != 0 {
                let _ = writeln!(self.code, "  mov {}, {}", reg, slot_mem(gpr_save_base + gi));
            }
        }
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
        struct Pending {
            dst: Loc,
            src: Loc,
            dst_v: ValueId,
        }
        let mut pending: Vec<Pending> = phis
            .iter()
            .map(|&(dst, src)| Pending {
                dst: self.loc(dst),
                src: self.loc(src),
                dst_v: dst,
            })
            .collect();
        let mut temps_used = 0usize;
        loop {
            pending.retain(|m| m.dst != m.src);
            if pending.is_empty() {
                break;
            }
            let ready = pending
                .iter()
                .position(|m| !pending.iter().any(|o| o.src == m.dst));
            if let Some(i) = ready {
                let m = pending.remove(i);
                let ty = f.values[m.dst_v as usize].ty.clone();
                self.emit_move_loc(&ty, m.dst, m.src)?;
            } else {
                if temps_used >= max_phis {
                    return Err(UirError::unsupported("phi copy scratch overflow"));
                }
                let old_src = pending[0].src;
                let dst_v = pending[0].dst_v;
                let ty = f.values[dst_v as usize].ty.clone();
                let tmp = Loc::Stack(tmp_base + temps_used);
                temps_used += 1;
                self.emit_move_loc(&ty, tmp, old_src)?;
                for m in pending.iter_mut() {
                    if m.src == old_src {
                        m.src = tmp;
                    }
                }
            }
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
        match &val.inst {
            Inst::Param(_, _) | Inst::Phi(_) => Ok(()),
            Inst::Const(c) => {
                match c {
                    Const::Int(x) => {
                        let _ = writeln!(self.code, "  mov rax, 0{:016X}h", *x as u64);
                        self.emit_store_gpr(v, "rax");
                    }
                    Const::Bool(b) => {
                        let _ = writeln!(self.code, "  mov eax, {}", if *b { 1 } else { 0 });
                        self.emit_store_gpr(v, "rax");
                    }
                    Const::Float64(x) => {
                        let _ = writeln!(self.code, "  mov rax, 0{:016X}h", x.to_bits());
                        self.code.push_str("  movq xmm0, rax\n");
                        self.emit_store_float(f, v, "xmm0");
                    }
                    Const::Float32(x) => {
                        let _ = writeln!(self.code, "  mov eax, 0{:08X}h", x.to_bits());
                        self.code.push_str("  movd xmm0, eax\n");
                        self.emit_store_float(f, v, "xmm0");
                    }
                    Const::None | Const::Str(_) => {
                        // Strings are resolved by `print` directly from their data
                        // label; the slot itself holds a harmless placeholder.
                        self.code.push_str("  xor eax, eax\n");
                        self.emit_store_gpr(v, "rax");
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
                let xty = f.values[*x as usize].ty.clone();
                self.emit_move_loc(&xty, self.loc(v), self.loc(*x))
            }
            Inst::Cast { value, to } => {
                let from = f.values[*value as usize].ty.clone();
                match (from.clone(), to.clone()) {
                    (Ty::Int, Ty::Int) | (Ty::Bool, Ty::Bool) | (Ty::Bool, Ty::Int) => {
                        self.emit_load_gpr(*value, "rax");
                        self.emit_store_gpr(v, "rax");
                    }
                    (Ty::Int, Ty::Bool) => {
                        self.emit_load_gpr(*value, "rax");
                        self.code
                            .push_str("  cmp rax, 0\n  setne al\n  movzx eax, al\n");
                        self.emit_store_gpr(v, "rax");
                    }
                    (Ty::Int | Ty::Bool, Ty::Float64) => {
                        self.emit_load_gpr(*value, "rax");
                        self.code.push_str("  cvtsi2sd xmm0, rax\n");
                        self.emit_store_float(f, v, "xmm0");
                    }
                    (Ty::Int | Ty::Bool, Ty::Float32) => {
                        self.emit_load_gpr(*value, "rax");
                        self.code.push_str("  cvtsi2ss xmm0, rax\n");
                        self.emit_store_float(f, v, "xmm0");
                    }
                    (Ty::Float32, Ty::Float64) => {
                        self.emit_load_float(f, *value, "xmm0");
                        self.code.push_str("  cvtss2sd xmm0, xmm0\n");
                        self.emit_store_float(f, v, "xmm0");
                    }
                    (Ty::Float64, Ty::Float32) => {
                        self.emit_load_float(f, *value, "xmm0");
                        self.code.push_str("  cvtsd2ss xmm0, xmm0\n");
                        self.emit_store_float(f, v, "xmm0");
                    }
                    (Ty::Float64, Ty::Int) => {
                        self.emit_load_float(f, *value, "xmm0");
                        // cvttsd2si matches Rust `as i64` for in-range values;
                        // out-of-range and NaN map to i64::MIN here (disclosed
                        // subset difference; normal numeric programs agree).
                        self.code.push_str("  cvttsd2si rax, xmm0\n");
                        self.emit_store_gpr(v, "rax");
                    }
                    (Ty::Float32, Ty::Int) => {
                        self.emit_load_float(f, *value, "xmm0");
                        self.code.push_str("  cvttss2si rax, xmm0\n");
                        self.emit_store_gpr(v, "rax");
                    }
                    (Ty::Float64 | Ty::Float32, Ty::Bool) => {
                        let ucom = if matches!(from, Ty::Float64) {
                            "ucomisd"
                        } else {
                            "ucomiss"
                        };
                        self.emit_load_float(f, *value, "xmm0");
                        self.code
                            .push_str("  xorps xmm1, xmm1\n  xor eax, eax\n  xor edx, edx\n");
                        let _ = writeln!(self.code, "  {} xmm0, xmm1", ucom);
                        self.code
                            .push_str("  setne al\n  setp dl\n  or al, dl\n  movzx eax, al\n");
                        self.emit_store_gpr(v, "rax");
                    }
                    (a, b) if a == b && matches!(a, Ty::Str | Ty::None) => {
                        self.code.push_str("  xor eax, eax\n");
                        self.emit_store_gpr(v, "rax");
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
                match (ty, op) {
                    (Ty::Int, UnOp::Neg) => {
                        self.emit_load_gpr(*value, "rax");
                        self.code.push_str("  neg rax\n");
                        self.emit_store_gpr(v, "rax");
                    }
                    (Ty::Int, UnOp::Pos) => {
                        self.emit_load_gpr(*value, "rax");
                        self.emit_store_gpr(v, "rax");
                    }
                    (Ty::Int, UnOp::Invert) => {
                        self.emit_load_gpr(*value, "rax");
                        self.code.push_str("  not rax\n");
                        self.emit_store_gpr(v, "rax");
                    }
                    (Ty::Bool, UnOp::Not) => {
                        self.emit_load_gpr(*value, "rax");
                        self.code.push_str("  xor rax, 1\n");
                        self.emit_store_gpr(v, "rax");
                    }
                    (Ty::Float64, UnOp::Neg) => {
                        self.emit_load_float(f, *value, "xmm0");
                        self.code.push_str(
                            "  movq rax, xmm0\n  mov rcx, 8000000000000000h\n  xor rax, rcx\n  movq xmm0, rax\n",
                        );
                        self.emit_store_float(f, v, "xmm0");
                    }
                    (Ty::Float32, UnOp::Neg) => {
                        self.emit_load_float(f, *value, "xmm0");
                        self.code
                            .push_str("  movd eax, xmm0\n  xor eax, 80000000h\n  movd xmm0, eax\n");
                        self.emit_store_float(f, v, "xmm0");
                    }
                    (Ty::Float64 | Ty::Float32, UnOp::Pos) => {
                        let vty = f.values[*value as usize].ty.clone();
                        self.emit_move_loc(&vty, self.loc(v), self.loc(*value))?;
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
                        self.emit_load_gpr(*lhs, "rax");
                        self.emit_load_gpr(*rhs, "rcx");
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
                        self.emit_store_gpr(v, "rax");
                    }
                    (Ty::Float64, Ty::Float64) | (Ty::Float32, Ty::Float32) => {
                        let is64 = matches!(lt, Ty::Float64);
                        let ucom = if is64 { "ucomisd" } else { "ucomiss" };
                        let rhs_op = self.float_operand(f, *rhs);
                        self.emit_load_float(f, *lhs, "xmm0");
                        let _ = writeln!(self.code, "  {} xmm0, {}", ucom, rhs_op);
                        match op {
                            CmpOp::Eq => self.code.push_str("  sete al\n  setnp dl\n  and al, dl\n"),
                            CmpOp::NotEq => self.code.push_str("  setne al\n  setp dl\n  or al, dl\n"),
                            CmpOp::Lt => self.code.push_str("  setb al\n  setnp dl\n  and al, dl\n"),
                            CmpOp::LtE => self.code.push_str("  setbe al\n  setnp dl\n  and al, dl\n"),
                            CmpOp::Gt => self.code.push_str("  seta al\n"),
                            CmpOp::GtE => self.code.push_str("  setae al\n"),
                        }
                        self.code.push_str("  movzx eax, al\n");
                        self.emit_store_gpr(v, "rax");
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
                    let aty = &f.values[*a as usize].ty;
                    let off = 32 + 8 * i;
                    if value_class(aty) == ValueClass::Xmm {
                        self.emit_load_float(f, *a, "xmm0");
                        let insn = self.float_move(aty);
                        let width = if matches!(aty, Ty::Float32) {
                            "DWORD PTR"
                        } else {
                            "QWORD PTR"
                        };
                        let _ = writeln!(self.code, "  {} {} [rsp + {}], xmm0", insn, width, off);
                    } else {
                        self.emit_load_gpr(*a, "rax");
                        let _ = writeln!(self.code, "  mov QWORD PTR [rsp + {}], rax", off);
                    }
                }
                self.code.push_str("  lea rcx, [rsp + 32]\n");
                let _ = writeln!(self.code, "  lea rdx, {}", slot_mem(call_ret_slot));
                let _ = writeln!(self.code, "  call uir_fn_{}", target);
                self.code.push_str("  test eax, eax\n");
                let _ = writeln!(self.code, "  jne {}", trap);
                match value_class(ty) {
                    ValueClass::Xmm => {
                        let insn = self.float_move(ty);
                        let width = if matches!(ty, Ty::Float32) {
                            "DWORD PTR"
                        } else {
                            "QWORD PTR"
                        };
                        let raw = format!("[rbp - {}]", 8 * (call_ret_slot + 1));
                        let _ = writeln!(self.code, "  {} xmm0, {} {}", insn, width, raw);
                        self.emit_store_float(f, v, "xmm0");
                    }
                    _ => {
                        let _ = writeln!(self.code, "  mov rax, {}", slot_mem(call_ret_slot));
                        self.emit_store_gpr(v, "rax");
                    }
                }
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
        match op {
            Builtin::Print => {
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        self.code
                            .push_str("  lea rcx, uir_fmt_space\n  xor eax, eax\n  call printf\n");
                    }
                    let aty = f.values[*a as usize].ty.clone();
                    match &aty {
                        Ty::Int => {
                            self.code.push_str("  lea rcx, uir_fmt_i64\n");
                            self.emit_load_gpr(*a, "rdx");
                            self.code.push_str("  xor eax, eax\n  call printf\n");
                        }
                        Ty::Bool => {
                            let lfalse = self.fresh(&format!("f{}_pfalse", fidx));
                            let ldone = self.fresh(&format!("f{}_pdone", fidx));
                            self.emit_load_gpr(*a, "rax");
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
                            self.code.push_str("  lea rcx, uir_fmt_f64\n");
                            self.emit_load_float(f, *a, "xmm1");
                            self.code
                                .push_str("  movq rdx, xmm1\n  mov eax, 1\n  call printf\n");
                        }
                        Ty::Float32 => {
                            self.code.push_str("  lea rcx, uir_fmt_f32\n");
                            self.emit_load_float(f, *a, "xmm1");
                            self.code.push_str(
                                "  cvtss2sd xmm1, xmm1\n  movq rdx, xmm1\n  mov eax, 1\n  call printf\n",
                            );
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
                self.emit_store_gpr(v, "rax");
                Ok(())
            }
            Builtin::Abs => {
                let a = args
                    .first()
                    .ok_or_else(|| UirError::runtime("abs expects 1 argument"))?;
                let aty = f.values[*a as usize].ty.clone();
                match &aty {
                    Ty::Int => {
                        let l_done = self.fresh("abs_done");
                        self.emit_load_gpr(*a, "rax");
                        self.code.push_str("  test rax, rax\n");
                        let _ = writeln!(self.code, "  jns {}", l_done);
                        self.code.push_str("  neg rax\n");
                        let _ = writeln!(self.code, "{}:", l_done);
                        self.emit_store_gpr(v, "rax");
                    }
                    Ty::Float64 => {
                        self.emit_load_float(f, *a, "xmm0");
                        self.code.push_str(
                            "  movq rax, xmm0\n  mov rcx, 7FFFFFFFFFFFFFFFh\n  and rax, rcx\n  movq xmm0, rax\n",
                        );
                        self.emit_store_float(f, v, "xmm0");
                    }
                    Ty::Float32 => {
                        self.emit_load_float(f, *a, "xmm0");
                        self.code
                            .push_str("  movd eax, xmm0\n  and eax, 7FFFFFFFh\n  movd xmm0, eax\n");
                        self.emit_store_float(f, v, "xmm0");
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
                let aty = f.values[args[0] as usize].ty.clone();
                let is_min = matches!(op, Builtin::Min);
                match &aty {
                    Ty::Int => {
                        self.emit_load_gpr(args[0], "rax");
                        self.emit_load_gpr(args[1], "rcx");
                        self.code.push_str("  cmp rax, rcx\n");
                        let _ = writeln!(
                            self.code,
                            "  {} rax, rcx",
                            if is_min { "cmovg" } else { "cmovl" }
                        );
                        self.emit_store_gpr(v, "rax");
                    }
                    Ty::Float64 => {
                        self.emit_load_float(f, args[0], "xmm0");
                        self.emit_load_float(f, args[1], "xmm1");
                        let _ = writeln!(
                            self.code,
                            "  {} xmm0, xmm1",
                            if is_min { "minsd" } else { "maxsd" }
                        );
                        self.emit_store_float(f, v, "xmm0");
                    }
                    Ty::Float32 => {
                        self.emit_load_float(f, args[0], "xmm0");
                        self.emit_load_float(f, args[1], "xmm1");
                        let _ = writeln!(
                            self.code,
                            "  {} xmm0, xmm1",
                            if is_min { "minss" } else { "maxss" }
                        );
                        self.emit_store_float(f, v, "xmm0");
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
                let aty = f.values[*a as usize].ty.clone();
                match &aty {
                    Ty::Float64 => {
                        self.emit_load_float(f, *a, "xmm0");
                        self.code.push_str("  sqrtsd xmm0, xmm0\n");
                        self.emit_store_float(f, v, "xmm0");
                    }
                    Ty::Float32 => {
                        self.emit_load_float(f, *a, "xmm0");
                        self.code.push_str("  sqrtss xmm0, xmm0\n");
                        self.emit_store_float(f, v, "xmm0");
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
                let l_neg = self.fresh("rc_neg");
                let l_zero = self.fresh("rc_zero");
                let l_done = self.fresh("rc_done");
                self.emit_load_gpr(args[0], "rax");
                self.emit_load_gpr(args[1], "rcx");
                self.emit_load_gpr(args[2], "rdx");
                self.code.push_str("  test rdx, rdx\n");
                let _ = writeln!(self.code, "  js {}", l_neg);
                let _ = writeln!(self.code, "  jz {}", l_zero);
                self.code.push_str("  cmp rax, rcx\n  setl al\n");
                let _ = writeln!(self.code, "  jmp {}", l_done);
                let _ = writeln!(self.code, "{}:", l_neg);
                self.code.push_str("  cmp rax, rcx\n  setg al\n");
                let _ = writeln!(self.code, "  jmp {}", l_done);
                let _ = writeln!(self.code, "{}:", l_zero);
                self.code.push_str("  xor eax, eax\n");
                let _ = writeln!(self.code, "{}:", l_done);
                self.code.push_str("  movzx eax, al\n");
                self.emit_store_gpr(v, "rax");
                Ok(())
            }
            Builtin::Assert => {
                let a = args
                    .first()
                    .ok_or_else(|| UirError::runtime("assert expects a condition"))?;
                self.emit_load_gpr(*a, "rax");
                self.code.push_str("  test rax, rax\n");
                let _ = writeln!(self.code, "  jz {}", trap);
                self.code.push_str("  xor eax, eax\n");
                self.emit_store_gpr(v, "rax");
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
        self.emit_load_gpr(lhs, "rax");
        self.emit_load_gpr(rhs, "rcx");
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
        self.emit_store_gpr(v, "rax");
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
        let suffix = if is64 { "sd" } else { "ss" };
        let ucom = if is64 { "ucomisd" } else { "ucomiss" };
        match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                // UIR traps on float division by zero (see eval::eval_float_bin).
                if matches!(op, BinOp::Div) {
                    self.emit_load_float(f, rhs, "xmm1");
                    let zero = if is64 {
                        "xorpd xmm2, xmm2"
                    } else {
                        "xorps xmm2, xmm2"
                    };
                    self.code.push_str("  ");
                    self.code.push_str(zero);
                    self.code.push('\n');
                    let _ = writeln!(self.code, "  {} xmm1, xmm2", ucom);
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
                self.emit_load_float(f, lhs, "xmm0");
                let rhs_op = self.float_operand(f, rhs);
                let _ = writeln!(self.code, "  {}{} xmm0, {}", insn, suffix, rhs_op);
                self.emit_store_float(f, v, "xmm0");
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
