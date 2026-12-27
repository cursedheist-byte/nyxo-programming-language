//! Native AOT compiler for NYXO.
//!
//! Pipeline: AST -> typed SSA IR (lower.rs) -> constraint type inference
//! (types.rs) -> optimisation passes + range analysis (opt.rs / range.rs) ->
//! C low-level code generation (codegen.rs) -> clang -> standalone native
//! executable.

pub mod ai_opt;
pub mod bce;
pub mod codegen;
pub mod fp_recip;
pub mod ir;
pub mod lower;
pub mod opt;
pub mod range;
pub mod tensor_opt;
pub mod types;
pub mod unroll;

pub use ir::*;

use std::path::{Path, PathBuf};

use nyx_frontend::ast::Module;
use nyx_frontend::source::SourceFile;

/// Lower, type-check and optimise a parsed module into typed SSA IR.
pub fn lower_and_optimize(file: &SourceFile, module: &Module) -> Result<IrModule, String> {
    let mut ir = lower::lower_module(file, module)?;
    types::infer_types(&mut ir);
    opt::optimize_and_assign(&mut ir)?;
    Ok(ir)
}

/// Compile a NYXO source file through the full native pipeline
/// (AST -> typed SSA IR -> optimisations -> C codegen -> clang -> executable).
pub fn compile_file(file: &SourceFile, output: Option<&Path>) -> Result<PathBuf, String> {
    let parsed = nyx_frontend::parse(file);
    if !parsed.diagnostics.is_empty() {
        let mut msg = String::new();
        for d in &parsed.diagnostics {
            msg.push_str(&d.render(file));
        }
        return Err(msg);
    }
    let ir = lower_and_optimize(file, &parsed.module)?;
    if std::env::var("NYXO_DUMP_IR").is_ok() {
        eprintln!("{}", dump_ir(&ir));
    }
    let src = PathBuf::from(&file.path);
    codegen::compile_module(&ir, output, Some(&src))
}

/// Human-readable IR dump used by compiler tests and `NYXO_DUMP_IR`.
pub fn dump_ir(module: &IrModule) -> String {
    let mut out = String::new();
    for c in &module.classes {
        out.push_str(&format!(
            "class {} fields={:?} reps={:?}\n",
            c.name, c.fields, c.field_rep
        ));
    }
    for f in &module.funcs {
        out.push_str(&format!(
            "func {} ({}): ret {:?} {:?}\n",
            f.name, f.cname, f.ret_ty, f.ret_rep
        ));
        for p in &f.param_values {
            out.push_str(&format!(
                "  param v{} ty={:?} rep={:?}\n", p, f.values[*p].ty, f.values[*p].rep
            ));
        }
        for (bi, b) in f.blocks.iter().enumerate() {
            out.push_str(&format!("  bb{} {}:\n", bi, b.label));
            for v in &b.insts {
                out.push_str(&format!(
                    "    v{} [{} / {:?}]: {:?}\n",
                    v, f.values[*v].ty, f.values[*v].rep, f.insts.get(v)
                ));
            }
            out.push_str(&format!("    term: {:?}\n", b.term));
        }
        for (li, m) in f.loops.iter().enumerate() {
            out.push_str(&format!(
                "  loop{} header={} exit={} kind={:?} trips={:?} iv={:?}\n",
                li, m.header, m.exit, m.kind, m.trip_count, m.range_iv
            ));
        }
    }
    out
}
