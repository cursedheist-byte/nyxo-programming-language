//! Unified-compiler integration surface for the runtime and CLI.
//!
//! This module connects the front end and the legacy native IR to the UIR
//! pipeline added in Mission 5:
//!
//! * [`coverage_report`] lowers a source file to legacy IR and then attempts
//!   the whole-module UIR bridge, verifier, optimizer, standalone MASM/AOT
//!   backend check and per-function JIT eligibility check.  Every stage is
//!   reported explicitly; failures keep their exact reason and are never hidden
//!   behind a success flag.
//! * [`run_with_strategy`] executes a source file's entry function through
//!   [`nyx_uir::strategy::StrategyEngine`] with an observable execution plan,
//!   explicit overlay overrides and valid CPU/interpreter/AOT fallbacks.
//!
//! The functions here do not replace the existing runtime tiers.  They make
//! the unified UIR path selectable, inspectable and measurable from the CLI
//! (`nyxo strategy`, `nyxo coverage`).

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::process::Command;

use nyx_frontend::ast::{Module as AstModule, StmtKind};
use nyx_frontend::source::SourceFile;
use nyx_json::Json;
use nyx_uir::jit::jit_unsupported_reason;
use nyx_uir::strategy::{
    ExecutionPlan, StrategyConfig, StrategyEngine, StrategyKind, StrategyOverride,
};
use nyx_uir::{Inst, Module as UirModule, OptReport, Ty};

use crate::native::uir_bridge::{lower_ir_to_uir, prepare_uir};
use crate::native::{lower_and_optimize, IrModule};

/// Parse a strategy name accepted by the CLI and environment overrides.
pub fn parse_strategy_override(name: &str) -> Result<StrategyOverride, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "auto" | "" => Ok(StrategyOverride::Auto),
        "interpreter" | "interp" => Ok(StrategyOverride::Interpreter),
        "jit" => Ok(StrategyOverride::Jit),
        "tensor" => Ok(StrategyOverride::Tensor),
        "gpu" => Ok(StrategyOverride::Gpu),
        "aot" => Ok(StrategyOverride::Aot),
        other => Err(format!(
            "unknown strategy '{}' (expected auto, interpreter, jit, tensor, gpu or aot)",
            other
        )),
    }
}

/// Canonical name for an override (used in JSON/report output).
pub fn strategy_override_name(s: StrategyOverride) -> &'static str {
    match s {
        StrategyOverride::Auto => "auto",
        StrategyOverride::Interpreter => "interpreter",
        StrategyOverride::Jit => "jit",
        StrategyOverride::Tensor => "tensor",
        StrategyOverride::Gpu => "gpu",
        StrategyOverride::Aot => "aot",
    }
}

/// Per-function coverage record.
#[derive(Clone, Debug)]
pub struct FunctionCoverage {
    pub name: String,
    /// `entry`, `helper` or `unreachable` (with respect to the entry call graph).
    pub role: String,
    pub legacy_blocks: usize,
    pub legacy_values: usize,
    pub in_uir: bool,
    pub uir_blocks: usize,
    pub uir_values: usize,
    pub jit_eligible: bool,
    pub jit_reason: Option<String>,
    pub is_method: bool,
    pub references_globals: bool,
}

impl FunctionCoverage {
    fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("name", Json::str(&self.name));
        o.set("role", Json::str(&self.role));
        o.set("legacy_blocks", Json::int(self.legacy_blocks as i64));
        o.set("legacy_values", Json::int(self.legacy_values as i64));
        o.set("in_uir", Json::Bool(self.in_uir));
        o.set("uir_blocks", Json::int(self.uir_blocks as i64));
        o.set("uir_values", Json::int(self.uir_values as i64));
        o.set("jit_eligible", Json::Bool(self.jit_eligible));
        o.set(
            "jit_reason",
            self.jit_reason
                .as_ref()
                .map(|s| Json::str(s))
                .unwrap_or(Json::Null),
        );
        o.set("is_method", Json::Bool(self.is_method));
        o.set("references_globals", Json::Bool(self.references_globals));
        o
    }
}

/// Whole-program lowering, backend and source coverage report.
#[derive(Clone, Debug)]
pub struct CoverageReport {
    pub source_path: String,
    pub source_bytes: usize,
    pub source_lines: usize,
    /// Top-level (and nested) `def` statements found in the AST.
    pub source_functions: usize,
    /// Functions in the parsed AST that also exist in the lowered UIR module.
    pub lowered_source_functions: usize,
    /// Unique source lines inside function definitions.
    pub function_source_lines: usize,
    /// Function-definition lines whose function exists in the lowered UIR.
    pub lowered_function_lines: usize,
    /// Non-function source lines attributed to the module entry.
    pub module_level_lines: usize,
    pub module_level_lines_lowered: usize,
    /// All source lines covered by the lowered UIR module (function bodies +
    /// module entry lines when the entry was lowered).
    pub covered_source_lines: usize,
    pub legacy_functions: usize,
    pub legacy_blocks: usize,
    pub legacy_values: usize,
    pub legacy_classes: usize,
    pub legacy_globals: usize,
    pub entry: Option<String>,
    /// Legacy native IR lowering error, if any.
    pub legacy_error: Option<String>,
    pub uir_lowered: bool,
    /// Exact bridge/verifier/optimizer error when `uir_lowered` is false.
    pub uir_error: Option<String>,
    pub uir_functions: usize,
    pub uir_blocks: usize,
    pub uir_values: usize,
    pub uir_instructions: usize,
    pub entry_uir_instructions: usize,
    pub helper_uir_instructions: usize,
    pub opt: Option<OptReport>,
    /// Standalone MASM x86-64 AOT backend accepted the whole optimized module.
    pub aot_supported: bool,
    pub aot_error: Option<String>,
    /// Instructions emitted by `nyx_uir::asm_x64::emit_masm` (0 when unsupported).
    pub aot_instructions: usize,
    pub aot_entry_prints_result: bool,
    /// Human-readable description of what runs when AOT is not available.
    pub fallback: String,
    pub functions: Vec<FunctionCoverage>,
}

impl CoverageReport {
    pub fn source_coverage_percent(&self) -> f64 {
        if self.source_lines == 0 {
            0.0
        } else {
            (self.covered_source_lines as f64) * 100.0 / (self.source_lines as f64)
        }
    }

    pub fn function_coverage_percent(&self) -> f64 {
        if self.source_functions == 0 {
            0.0
        } else {
            (self.lowered_source_functions as f64) * 100.0 / (self.source_functions as f64)
        }
    }

    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("source_path", Json::str(&self.source_path));
        o.set("source_bytes", Json::int(self.source_bytes as i64));
        o.set("source_lines", Json::int(self.source_lines as i64));
        o.set("source_functions", Json::int(self.source_functions as i64));
        o.set(
            "lowered_source_functions",
            Json::int(self.lowered_source_functions as i64),
        );
        o.set(
            "function_source_lines",
            Json::int(self.function_source_lines as i64),
        );
        o.set(
            "lowered_function_lines",
            Json::int(self.lowered_function_lines as i64),
        );
        o.set(
            "module_level_lines",
            Json::int(self.module_level_lines as i64),
        );
        o.set(
            "module_level_lines_lowered",
            Json::int(self.module_level_lines_lowered as i64),
        );
        o.set(
            "covered_source_lines",
            Json::int(self.covered_source_lines as i64),
        );
        o.set(
            "source_coverage_percent",
            Json::Float(self.source_coverage_percent()),
        );
        o.set(
            "function_coverage_percent",
            Json::Float(self.function_coverage_percent()),
        );
        o.set("legacy_functions", Json::int(self.legacy_functions as i64));
        o.set("legacy_blocks", Json::int(self.legacy_blocks as i64));
        o.set("legacy_values", Json::int(self.legacy_values as i64));
        o.set("legacy_classes", Json::int(self.legacy_classes as i64));
        o.set("legacy_globals", Json::int(self.legacy_globals as i64));
        o.set(
            "entry",
            self.entry
                .as_ref()
                .map(|s| Json::str(s))
                .unwrap_or(Json::Null),
        );
        o.set(
            "legacy_error",
            self.legacy_error
                .as_ref()
                .map(|s| Json::str(s))
                .unwrap_or(Json::Null),
        );
        o.set("uir_lowered", Json::Bool(self.uir_lowered));
        o.set(
            "uir_error",
            self.uir_error
                .as_ref()
                .map(|s| Json::str(s))
                .unwrap_or(Json::Null),
        );
        o.set("uir_functions", Json::int(self.uir_functions as i64));
        o.set("uir_blocks", Json::int(self.uir_blocks as i64));
        o.set("uir_values", Json::int(self.uir_values as i64));
        o.set("uir_instructions", Json::int(self.uir_instructions as i64));
        o.set(
            "entry_uir_instructions",
            Json::int(self.entry_uir_instructions as i64),
        );
        o.set(
            "helper_uir_instructions",
            Json::int(self.helper_uir_instructions as i64),
        );
        o.set(
            "opt",
            match &self.opt {
                Some(r) => opt_report_json(r),
                None => Json::Null,
            },
        );
        o.set("aot_supported", Json::Bool(self.aot_supported));
        o.set(
            "aot_error",
            self.aot_error
                .as_ref()
                .map(|s| Json::str(s))
                .unwrap_or(Json::Null),
        );
        o.set("aot_instructions", Json::int(self.aot_instructions as i64));
        o.set(
            "aot_entry_prints_result",
            Json::Bool(self.aot_entry_prints_result),
        );
        o.set("fallback", Json::str(&self.fallback));
        o.set(
            "functions",
            Json::Array(self.functions.iter().map(|f| f.to_json()).collect()),
        );
        o
    }

    /// Human-readable coverage report.
    pub fn explain(&self) -> String {
        use std::fmt::Write as _;
        let mut s = String::new();
        let _ = writeln!(
            s,
            "source: {} ({} bytes, {} lines, {} AST functions)",
            self.source_path, self.source_bytes, self.source_lines, self.source_functions
        );
        let _ = writeln!(
            s,
            "source coverage: {:.1}% lines ({}/{}), {:.1}% functions ({}/{})",
            self.source_coverage_percent(),
            self.covered_source_lines,
            self.source_lines,
            self.function_coverage_percent(),
            self.lowered_source_functions,
            self.source_functions
        );
        let _ = writeln!(
            s,
            "legacy IR: functions={} blocks={} values={} classes={} globals={} entry={}",
            self.legacy_functions,
            self.legacy_blocks,
            self.legacy_values,
            self.legacy_classes,
            self.legacy_globals,
            self.entry.as_deref().unwrap_or("<none>")
        );
        if let Some(e) = &self.legacy_error {
            let _ = writeln!(s, "legacy IR error: {}", e);
        }
        if self.uir_lowered {
            let _ = writeln!(
                s,
                "UIR: lowered functions={} blocks={} values={} instructions={} entry_instructions={} helper_instructions={}",
                self.uir_functions,
                self.uir_blocks,
                self.uir_values,
                self.uir_instructions,
                self.entry_uir_instructions,
                self.helper_uir_instructions
            );
            if let Some(r) = &self.opt {
                let _ = writeln!(s, "UIR optimizer: {}", opt_summary(r));
            }
        } else {
            let _ = writeln!(
                s,
                "UIR: NOT lowered ({})",
                self.uir_error.as_deref().unwrap_or("legacy lower failed")
            );
        }
        if self.aot_supported {
            let _ = writeln!(
                s,
                "AOT MASM x86-64: supported ({} instructions, entry_prints_result={})",
                self.aot_instructions, self.aot_entry_prints_result
            );
        } else {
            let _ = writeln!(
                s,
                "AOT MASM x86-64: unsupported ({})",
                self.aot_error.as_deref().unwrap_or("UIR lowering failed")
            );
        }
        let _ = writeln!(s, "fallback: {}", self.fallback);
        for f in &self.functions {
            let _ = writeln!(
                s,
                "  function {}: role={} legacy[blocks={}, values={}] uir={} uir[blocks={}, values={}] jit_eligible={}{}",
                f.name,
                f.role,
                f.legacy_blocks,
                f.legacy_values,
                if f.in_uir { "yes" } else { "no" },
                f.uir_blocks,
                f.uir_values,
                f.jit_eligible,
                f.jit_reason
                    .as_ref()
                    .map(|r| format!(" (reason: {})", r))
                    .unwrap_or_default()
            );
        }
        s
    }
}

fn opt_report_json(r: &OptReport) -> Json {
    let mut o = Json::obj();
    let fields: [(&str, usize); 23] = [
        ("constant_folds", r.constant_folds),
        ("copy_propagations", r.copy_propagations),
        ("algebraic_simplifications", r.algebraic_simplifications),
        ("strength_reductions", r.strength_reductions),
        ("branches_simplified", r.branches_simplified),
        ("unreachable_blocks_removed", r.unreachable_blocks_removed),
        ("cse_eliminated", r.cse_eliminated),
        ("dead_code_eliminated", r.dead_code_eliminated),
        ("tensor_constant_folds", r.tensor_constant_folds),
        ("view_simplifications", r.view_simplifications),
        ("device_transfers_eliminated", r.device_transfers_eliminated),
        ("device_transfers_inserted", r.device_transfers_inserted),
        ("fused_regions_created", r.fused_regions_created),
        ("elementwise_ops_fused", r.elementwise_ops_fused),
        ("matmul_bias_fused", r.matmul_bias_fused),
        ("matmul_bias_act_fused", r.matmul_bias_act_fused),
        ("softmax_scaled_fused", r.softmax_scaled_fused),
        ("memory_slots_reused", r.memory_slots_reused),
        ("memory_allocatable_values", r.memory_allocatable_values),
        ("memory_peak_bytes", r.memory_peak_bytes),
        ("memory_naive_bytes", r.memory_naive_bytes),
        ("functions_processed", r.functions_processed),
        ("optimizer_rounds", r.optimizer_rounds),
    ];
    for (name, value) in fields {
        o.set(name, Json::int(value as i64));
    }
    o
}

pub fn opt_summary(r: &OptReport) -> String {
    format!(
        "rounds={} folds={} tensor_folds={} views={} devices_elim={} fused_regions={} fused_ops={} bias_fused={} bias_act_fused={} softmax_scaled_fused={} cse={} dce={} slots_reused={} peak_bytes={}",
        r.optimizer_rounds,
        r.constant_folds,
        r.tensor_constant_folds,
        r.view_simplifications,
        r.device_transfers_eliminated,
        r.fused_regions_created,
        r.elementwise_ops_fused,
        r.matmul_bias_fused,
        r.matmul_bias_act_fused,
        r.softmax_scaled_fused,
        r.cse_eliminated,
        r.dead_code_eliminated,
        r.memory_slots_reused,
        r.memory_peak_bytes
    )
}

fn line_of_offset(text: &str, offset: usize) -> usize {
    let end = offset.min(text.len());
    1 + text.as_bytes()[..end]
        .iter()
        .filter(|&&b| b == b'\n')
        .count()
}

/// Collect every `def` statement in the AST (recursively through blocks).
fn collect_function_spans(
    body: &[nyx_frontend::ast::Stmt],
    out: &mut Vec<(String, nyx_frontend::source::Span)>,
) {
    for st in body {
        match &st.kind {
            StmtKind::FunctionDef { name, body, .. } => {
                out.push((name.clone(), st.span));
                collect_function_spans(body, out);
            }
            StmtKind::If { body, orelse, .. } => {
                collect_function_spans(body, out);
                collect_function_spans(orelse, out);
            }
            StmtKind::While { body, orelse, .. } | StmtKind::For { body, orelse, .. } => {
                collect_function_spans(body, out);
                collect_function_spans(orelse, out);
            }
            StmtKind::With { body, .. } => collect_function_spans(body, out),
            StmtKind::Try {
                body,
                handlers,
                orelse,
                finally,
                ..
            } => {
                collect_function_spans(body, out);
                for h in handlers {
                    collect_function_spans(&h.body, out);
                }
                collect_function_spans(orelse, out);
                collect_function_spans(finally, out);
            }
            _ => {}
        }
    }
}

fn span_lines(text: &str, span: nyx_frontend::source::Span) -> BTreeSet<usize> {
    let start = line_of_offset(text, span.start as usize);
    let end = line_of_offset(text, span.end.saturating_sub(1) as usize);
    (start..=end.max(start)).collect()
}

/// Find functions reachable from `entry` in the UIR call graph.
fn reachable_uir_functions(module: &UirModule, entry: &str) -> std::collections::HashSet<String> {
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![entry.to_string()];
    while let Some(name) = stack.pop() {
        if !seen.insert(name.clone()) {
            continue;
        }
        let Some(f) = module.funcs.iter().find(|f| f.name == name) else {
            continue;
        };
        for v in &f.values {
            match &v.inst {
                Inst::Call { callee, .. } => {
                    if !seen.contains(callee) {
                        stack.push(callee.clone());
                    }
                }
                Inst::CallValue { .. } => {
                    // A closure call may reach any function with a matching
                    // signature; be conservative and include all functions.
                    for other in &module.funcs {
                        if !seen.contains(&other.name) && other.name != name {
                            stack.push(other.name.clone());
                        }
                    }
                }
                _ => {}
            }
        }
    }
    seen
}

/// Build the whole-program coverage report for an already-parsed source file.
pub fn coverage_report(file: &SourceFile) -> CoverageReport {
    let parsed = nyx_frontend::parse(file);
    let mut ast_spans = Vec::new();
    collect_function_spans(&parsed.module.body, &mut ast_spans);

    let source_lines = file.line_count() as usize;
    let mut all_fn_lines: BTreeSet<usize> = BTreeSet::new();
    let mut fn_lines_by_name: HashMap<String, BTreeSet<usize>> = HashMap::new();
    let mut source_fn_names: BTreeSet<String> = BTreeSet::new();
    for (name, span) in &ast_spans {
        source_fn_names.insert(name.clone());
        let lines = span_lines(&file.text, *span);
        all_fn_lines.extend(lines.iter().copied());
        fn_lines_by_name
            .entry(name.clone())
            .or_default()
            .extend(lines);
    }
    let function_source_lines = all_fn_lines.len();
    let module_level_lines = source_lines.saturating_sub(function_source_lines);

    let mut report = CoverageReport {
        source_path: file.path.clone(),
        source_bytes: file.text.len(),
        source_lines,
        source_functions: source_fn_names.len(),
        lowered_source_functions: 0,
        function_source_lines,
        lowered_function_lines: 0,
        module_level_lines,
        module_level_lines_lowered: 0,
        covered_source_lines: 0,
        legacy_functions: 0,
        legacy_blocks: 0,
        legacy_values: 0,
        legacy_classes: 0,
        legacy_globals: 0,
        entry: None,
        legacy_error: None,
        uir_lowered: false,
        uir_error: None,
        uir_functions: 0,
        uir_blocks: 0,
        uir_values: 0,
        uir_instructions: 0,
        entry_uir_instructions: 0,
        helper_uir_instructions: 0,
        opt: None,
        aot_supported: false,
        aot_error: None,
        aot_instructions: 0,
        aot_entry_prints_result: false,
        fallback: String::new(),
        functions: Vec::new(),
    };

    if !parsed.diagnostics.is_empty() {
        report.legacy_error = Some(format!(
            "{} parse diagnostic(s); source not lowered",
            parsed.diagnostics.len()
        ));
        report.uir_error = Some("legacy lowering failed".to_string());
        report.fallback =
            "parse diagnostics present: fix source before UIR/AOT compilation".to_string();
        return report;
    }

    let ir: IrModule = match lower_and_optimize(file, &parsed.module) {
        Ok(ir) => ir,
        Err(e) => {
            report.legacy_error = Some(e);
            report.uir_error = Some("legacy lowering failed".to_string());
            report.fallback =
                "legacy native IR lowering failed: runtime tiers only, no UIR/AOT module"
                    .to_string();
            return report;
        }
    };

    report.legacy_functions = ir.funcs.len();
    report.legacy_blocks = ir.funcs.iter().map(|f| f.blocks.len()).sum();
    report.legacy_values = ir.funcs.iter().map(|f| f.values.len()).sum();
    report.legacy_classes = ir.classes.len();
    report.legacy_globals = ir.globals.len();
    let entry_func = ir.funcs.iter().find(|f| f.is_main).or_else(|| {
        ir.funcs
            .iter()
            .find(|f| f.name == "__main__" || f.name == "main")
    });
    report.entry = entry_func.map(|f| f.name.clone());

    // Attempt the unified lowering for reporting.  Diagnostics are always
    // captured; `prepare_uir` re-runs lowering/verification/optimization below.
    let lowered = lower_ir_to_uir(&ir);
    let mut uir_module: Option<UirModule> = None;
    match lowered {
        Ok(m) => uir_module = Some(m),
        Err(e) => report.uir_error = Some(e),
    }

    let mut opt_report: Option<OptReport> = None;
    if report.uir_error.is_none() {
        match prepare_uir(&ir) {
            Ok((m, opt)) => {
                opt_report = Some(opt);
                uir_module = Some(m);
            }
            Err(e) => report.uir_error = Some(e),
        }
    }

    let mut reachable = std::collections::HashSet::new();
    let mut entry_insts = 0usize;
    if let Some(m) = &uir_module {
        if report.uir_error.is_none() {
            report.uir_lowered = true;
            report.uir_functions = m.funcs.len();
            report.uir_blocks = m.funcs.iter().map(|f| f.blocks.len()).sum();
            report.uir_values = m.funcs.iter().map(|f| f.values.len()).sum();
            report.uir_instructions = m
                .funcs
                .iter()
                .map(|f| f.blocks.iter().map(|b| b.insts.len()).sum::<usize>())
                .sum();
            report.opt = opt_report;
            let entry_name = m.entry.clone().or_else(|| report.entry.clone());
            if let Some(en) = &entry_name {
                reachable = reachable_uir_functions(m, en);
                if let Some(ef) = m.funcs.iter().find(|f| f.name == *en) {
                    entry_insts = ef.blocks.iter().map(|b| b.insts.len()).sum();
                }
            }
            report.entry_uir_instructions = entry_insts;
            report.helper_uir_instructions = report.uir_instructions.saturating_sub(entry_insts);

            // Standalone AOT support check: emitting MASM checks the complete
            // backend subset without invoking the assembler/linker.
            match nyx_uir::asm_x64::emit_masm(m) {
                Ok((_asm, aot)) => {
                    report.aot_supported = true;
                    report.aot_instructions = aot.instructions;
                    report.aot_entry_prints_result = aot.entry_printed_result;
                }
                Err(e) => {
                    report.aot_error = Some(e.to_string());
                }
            }

            // Source coverage: functions from the AST whose source name maps
            // to a function present in the UIR module (directly or through the
            // legacy `__fn_<name>` convention), plus module-level lines when
            // the entry module function exists.
            let mut uir_source_names: BTreeSet<String> = BTreeSet::new();
            for uf in &m.funcs {
                uir_source_names.insert(uf.name.clone());
                if let Some(sn) = uf.name.strip_prefix("__fn_") {
                    uir_source_names.insert(sn.to_string());
                }
                if let Some(lf) = ir.funcs.iter().find(|lf| lf.name == uf.name) {
                    if let Some(sn) = &lf.source_name {
                        uir_source_names.insert(sn.clone());
                    }
                }
            }
            let mut covered_fn_lines: BTreeSet<usize> = BTreeSet::new();
            let mut lowered_names_count = 0usize;
            for name in &source_fn_names {
                if uir_source_names.contains(name.as_str()) {
                    lowered_names_count += 1;
                    if let Some(lines) = fn_lines_by_name.get(name) {
                        covered_fn_lines.extend(lines.iter().copied());
                    }
                }
            }
            report.lowered_source_functions = lowered_names_count;
            report.lowered_function_lines = covered_fn_lines.len();
            report.module_level_lines_lowered = if entry_name.is_some() {
                module_level_lines
            } else {
                0
            };
            report.covered_source_lines =
                covered_fn_lines.len() + report.module_level_lines_lowered;
        }
    }

    // Per-function records.
    for (idx, f) in ir.funcs.iter().enumerate() {
        let uf = uir_module
            .as_ref()
            .filter(|_| report.uir_lowered)
            .and_then(|m| m.funcs.iter().find(|u| u.name == f.name));
        let uidx = uir_module
            .as_ref()
            .filter(|_| report.uir_lowered)
            .and_then(|m| m.func_index(&f.name));
        let (jit_eligible, jit_reason) =
            match (uir_module.as_ref().filter(|_| report.uir_lowered), uidx) {
                (Some(m), Some(i)) => {
                    let reason = jit_unsupported_reason(m, i);
                    (reason.is_none(), reason)
                }
                _ => (
                    false,
                    Some("function is not in a lowered UIR module".to_string()),
                ),
            };
        let role = if report.entry.as_deref() == Some(f.name.as_str()) {
            "entry"
        } else if reachable.contains(&f.name) {
            "helper"
        } else if report.uir_lowered {
            "unreachable"
        } else {
            "legacy-only"
        };
        report.functions.push(FunctionCoverage {
            name: f.name.clone(),
            role: role.to_string(),
            legacy_blocks: f.blocks.len(),
            legacy_values: f.values.len(),
            in_uir: uf.is_some(),
            uir_blocks: uf.map(|u| u.blocks.len()).unwrap_or(0),
            uir_values: uf.map(|u| u.values.len()).unwrap_or(0),
            jit_eligible,
            jit_reason,
            is_method: f.is_method,
            references_globals: !f.global_refs.is_empty(),
        });
        let _ = idx;
    }

    report.fallback = if report.legacy_error.is_some() {
        "no lowered legacy IR: program runs through the existing runtime tiers only".to_string()
    } else if !report.uir_lowered {
        format!(
            "UIR lowering unsupported ({}); existing runtime tiers remain available",
            report.uir_error.as_deref().unwrap_or("unknown reason")
        )
    } else if report.aot_supported {
        "none: standalone MASM x86-64 AOT executable can be emitted".to_string()
    } else {
        format!(
            "AOT unsupported ({}); UIR interpreter is the valid fallback (JIT for eligible scalar functions)",
            report.aot_error.as_deref().unwrap_or("unknown reason")
        )
    };
    report
}

/// Lower a source file to optimized UIR for the strategy layer.
pub fn source_to_uir(file: &SourceFile) -> Result<(IrModule, UirModule, OptReport), String> {
    let parsed = nyx_frontend::parse(file);
    if !parsed.diagnostics.is_empty() {
        let mut msg = String::new();
        for d in &parsed.diagnostics {
            msg.push_str(&d.render(file));
        }
        return Err(msg);
    }
    let ir = lower_and_optimize(file, &parsed.module)?;
    let (module, opt) = prepare_uir(&ir)?;
    Ok((ir, module, opt))
}

/// Observable execution plan for a source file.
pub fn strategy_plan(
    file: &SourceFile,
    preferred: StrategyOverride,
    hot_threshold: u64,
    specialize_args: bool,
) -> Result<ExecutionPlan, String> {
    let (_ir, module, _opt) = source_to_uir(file)?;
    let config = StrategyConfig {
        preferred,
        hot_threshold: hot_threshold.max(1),
        specialize_args,
        ..StrategyConfig::default()
    };
    let engine = StrategyEngine::new(module, config);
    Ok(engine.plan)
}

fn json_decision(decision: &nyx_uir::jit::JitDecision) -> (&'static str, String) {
    match decision {
        nyx_uir::jit::JitDecision::Interpreted => ("interpreted", String::new()),
        nyx_uir::jit::JitDecision::Native {
            cache_key,
            compiled_this_call,
        } => (
            "native",
            format!(
                "key={} compiled_this_call={}",
                cache_key, compiled_this_call
            ),
        ),
        nyx_uir::jit::JitDecision::Deopt { reason } => ("deopt", reason.clone()),
        nyx_uir::jit::JitDecision::Fallback { reason } => ("fallback", reason.clone()),
    }
}

/// Result of executing a source file through the strategy layer.
#[derive(Clone, Debug)]
pub struct StrategyOutcome {
    pub requested: StrategyOverride,
    pub entry: String,
    pub actual_strategy: String,
    pub decision: String,
    pub decision_detail: String,
    pub value: String,
    /// `Print` output captured from the interpreter/strategy execution.
    pub runtime_output: String,
    /// Interpreter steps for interpreted execution (0 for native/AOT).
    pub steps: u64,
    pub notes: Vec<String>,
    pub plan: ExecutionPlan,
    pub aot_output: Option<String>,
    pub aot_exit_code: Option<i32>,
    pub aot_executable: Option<String>,
}

impl StrategyOutcome {
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set(
            "requested",
            Json::str(strategy_override_name(self.requested)),
        );
        o.set("entry", Json::str(&self.entry));
        o.set("actual_strategy", Json::str(&self.actual_strategy));
        o.set("decision", Json::str(&self.decision));
        o.set("decision_detail", Json::str(&self.decision_detail));
        o.set("value", Json::str(&self.value));
        o.set("runtime_output", Json::str(&self.runtime_output));
        o.set("steps", Json::int(self.steps as i64));
        o.set(
            "notes",
            Json::Array(self.notes.iter().map(|n| Json::str(n)).collect()),
        );
        o.set(
            "aot_output",
            self.aot_output
                .as_ref()
                .map(|s| Json::str(s))
                .unwrap_or(Json::Null),
        );
        o.set(
            "aot_exit_code",
            self.aot_exit_code
                .map(|c| Json::int(c as i64))
                .unwrap_or(Json::Null),
        );
        o.set(
            "aot_executable",
            self.aot_executable
                .as_ref()
                .map(|s| Json::str(s))
                .unwrap_or(Json::Null),
        );
        o.set("plan", crate::unified::plan_to_json(&self.plan));
        o
    }
}

pub fn plan_to_json(plan: &ExecutionPlan) -> Json {
    let mut o = Json::obj();
    o.set("module", Json::str(&plan.module));
    o.set(
        "requested",
        Json::str(strategy_override_name(plan.requested)),
    );
    o.set(
        "notes",
        Json::Array(plan.notes.iter().map(|n| Json::str(n)).collect()),
    );
    let funcs = plan
        .functions
        .iter()
        .map(|f| {
            let mut fo = Json::obj();
            fo.set("function", Json::str(&f.function));
            fo.set("strategy", Json::str(f.kind.name()));
            fo.set("tensor_ops", Json::int(f.tensor_ops as i64));
            fo.set("scalar_ops", Json::int(f.scalar_ops as i64));
            fo.set("control_ops", Json::int(f.control_ops as i64));
            fo.set("side_effecting_ops", Json::int(f.side_effecting_ops as i64));
            fo.set("has_fused_tensor_expr", Json::Bool(f.has_fused_tensor_expr));
            fo.set("jit_eligible", Json::Bool(f.jit_eligible));
            fo.set(
                "jit_reason",
                f.jit_reason
                    .as_ref()
                    .map(|s| Json::str(s))
                    .unwrap_or(Json::Null),
            );
            fo.set(
                "gpu_candidates",
                Json::Array(f.gpu_candidates.iter().map(|g| Json::str(g)).collect()),
            );
            fo.set(
                "notes",
                Json::Array(f.notes.iter().map(|n| Json::str(n)).collect()),
            );
            fo
        })
        .collect();
    o.set("functions", Json::Array(funcs));
    o
}

/// Execute the source file's entry through the UIR strategy engine.
///
/// `preferred == StrategyOverride::Aot` compiles a standalone executable with
/// the MASM x64 backend, runs it, and returns its captured output.  When the
/// AOT override cannot select the entry (for example, a parameterised or
/// tensor entry) the plan records the fallback and the normal engine runs.
pub fn run_with_strategy(
    file: &SourceFile,
    preferred: StrategyOverride,
    hot_threshold: u64,
    specialize_args: bool,
    native_enabled: bool,
    aot_output: Option<&Path>,
) -> Result<StrategyOutcome, String> {
    let (_ir, module, _opt) = source_to_uir(file)?;
    let config = StrategyConfig {
        preferred,
        hot_threshold: hot_threshold.max(1),
        specialize_args,
        native_enabled,
        ..StrategyConfig::default()
    };
    let mut engine = StrategyEngine::new(module, config);
    let plan = engine.plan.clone();
    let entry = engine
        .module()
        .entry
        .clone()
        .ok_or_else(|| "UIR module has no entry function".to_string())?;
    let entry_plan = plan
        .function(&entry)
        .cloned()
        .ok_or_else(|| format!("entry function '{}' is missing from the plan", entry))?;

    if preferred == StrategyOverride::Aot
        && entry_plan.kind == StrategyKind::AotCompiled
        && native_enabled
    {
        let tmp_path;
        let exe_path: &Path = match aot_output {
            Some(p) => p,
            None => {
                tmp_path = std::env::temp_dir().join(format!(
                    "nyxo_uir_strategy_{}_{}.exe",
                    std::process::id(),
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_nanos())
                        .unwrap_or(0)
                ));
                &tmp_path
            }
        };
        let report = engine
            .compile_aot(exe_path)
            .map_err(|e| format!("AOT compilation failed: {}", e))?;
        let output = Command::new(exe_path).output().map_err(|e| {
            format!(
                "cannot run compiled executable {}: {}",
                exe_path.display(),
                e
            )
        })?;
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        let code = output.status.code();
        let mut notes = entry_plan.notes.clone();
        notes.extend(plan.notes.iter().cloned());
        let outcome = StrategyOutcome {
            requested: preferred,
            entry: entry.clone(),
            actual_strategy: StrategyKind::AotCompiled.name().to_string(),
            decision: "standalone-executable".to_string(),
            decision_detail: format!(
                "{} instructions, assembly_bytes={}",
                report.instructions, report.assembly_bytes
            ),
            value: match code {
                Some(c) => format!("exit={}", c),
                None => "terminated".to_string(),
            },
            runtime_output: String::new(),
            steps: 0,
            notes,
            plan,
            aot_output: Some(if stderr.is_empty() {
                stdout
            } else {
                format!("{}\n[stderr]\n{}", stdout, stderr)
            }),
            aot_exit_code: code,
            aot_executable: Some(exe_path.display().to_string()),
        };
        if aot_output.is_none() {
            let _ = std::fs::remove_file(exe_path);
        }
        return Ok(outcome);
    }

    let run = engine
        .run_function(&entry, &[])
        .map_err(|e| format!("UIR strategy execution failed: {}", e))?;
    let (dkind, ddetail) = json_decision(&run.decision);
    let mut notes = run.notes.clone();
    for n in &plan.notes {
        if !notes.contains(n) {
            notes.push(n.clone());
        }
    }
    let actual = run.strategy.name().to_string();
    Ok(StrategyOutcome {
        requested: preferred,
        entry,
        actual_strategy: actual,
        decision: dkind.to_string(),
        decision_detail: ddetail,
        value: run.value.display_str(),
        runtime_output: run.output,
        steps: run.steps,
        notes,
        plan,
        aot_output: None,
        aot_exit_code: None,
        aot_executable: None,
    })
}

/// Serialize a coverage report as compact JSON.
pub fn coverage_json(report: &CoverageReport) -> String {
    report.to_json().stringify()
}

/// Serialize an execution plan as compact JSON.
pub fn plan_json(plan: &ExecutionPlan) -> String {
    plan_to_json(plan).stringify()
}

/// Serialize a strategy outcome as compact JSON.
pub fn outcome_json(outcome: &StrategyOutcome) -> String {
    outcome.to_json().stringify()
}

/// Whether a type is an allowed zero-argument module entry result for reporting.
#[allow(dead_code)]
pub fn ty_is_scalar_scalar(ty: &Ty) -> bool {
    matches!(
        ty,
        Ty::Int | Ty::Bool | Ty::Float32 | Ty::Float64 | Ty::None
    )
}

/// Silence an unused import warning if `AstModule` is not referenced.
#[allow(dead_code)]
fn _ast_module_ty(_m: &AstModule) {}
