//! Central finite-difference gradient verification.
//!
//! The checker compares analytic gradients produced by [`Var::backward`] with
//! central finite differences `(f(x + eps) - f(x - eps)) / (2 * eps)` computed
//! under `no_grad`.  Every element passes when
//!
//! ```text
//! |analytic - numeric| <= atol + rtol * max(|analytic|, |numeric|)
//! ```
//!
//! Default tolerances are dtype-specific ([`GradCheckConfig::for_dtype`]):
//! float64 uses `eps = 1e-6, atol = 1e-5, rtol = 1e-4`; float32 uses
//! `eps = 1e-2, atol = 2e-3, rtol = 2e-2`.  Float32 finite differences are
//! inherently noisy, so the wider tolerance is explicit rather than hidden.
//!
//! The graph builder must be deterministic and free of stateful stochastic
//! modules (for example, dropout disabled or configured with a fixed seed).
//! Input tensors are temporarily perturbed and restored; their accumulated
//! gradients are cleared afterwards.

use nyx_tensor::{DType, Tensor};

use crate::{with_no_grad, AutogradError, VResult, Var};

/// Finite-difference verification parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct GradCheckConfig {
    /// Symmetric perturbation applied to each scalar input element.
    pub eps: f64,
    /// Absolute tolerance term.
    pub atol: f64,
    /// Relative tolerance term multiplied by `max(|analytic|, |numeric|)`.
    pub rtol: f64,
    /// If set, check at most this many evenly spread elements per input
    /// instead of every element.  Deterministic across runs.
    pub max_elements_per_input: Option<usize>,
}

impl GradCheckConfig {
    /// Tolerances appropriate for float64 inputs.
    pub fn f64_default() -> GradCheckConfig {
        GradCheckConfig {
            eps: 1e-6,
            atol: 1e-5,
            rtol: 1e-4,
            max_elements_per_input: None,
        }
    }

    /// Tolerances appropriate for float32 inputs.
    pub fn f32_default() -> GradCheckConfig {
        GradCheckConfig {
            eps: 1e-2,
            atol: 2e-3,
            rtol: 2e-2,
            max_elements_per_input: None,
        }
    }

    /// Select the tolerance preset for a floating-point dtype.
    pub fn for_dtype(dtype: DType) -> VResult<GradCheckConfig> {
        match dtype {
            DType::F64 => Ok(Self::f64_default()),
            DType::F32 => Ok(Self::f32_default()),
            other => Err(AutogradError::Invalid(format!(
                "finite-difference gradient checks support F32/F64 inputs, got {}",
                other.name()
            ))),
        }
    }

    /// Validate the parameters before running a check.
    pub fn validate(&self) -> VResult<()> {
        if !(self.eps > 0.0 && self.eps.is_finite()) {
            return Err(AutogradError::Invalid(format!(
                "gradcheck eps must be finite and positive, got {}",
                self.eps
            )));
        }
        if !(self.atol >= 0.0 && self.atol.is_finite()) {
            return Err(AutogradError::Invalid(format!(
                "gradcheck atol must be finite and non-negative, got {}",
                self.atol
            )));
        }
        if !(self.rtol >= 0.0 && self.rtol.is_finite()) {
            return Err(AutogradError::Invalid(format!(
                "gradcheck rtol must be finite and non-negative, got {}",
                self.rtol
            )));
        }
        if let Some(n) = self.max_elements_per_input {
            if n == 0 {
                return Err(AutogradError::Invalid(
                    "gradcheck max_elements_per_input must be positive".to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// One element comparison between analytic and numeric gradients.
#[derive(Clone, Debug, PartialEq)]
pub struct GradCheckElement {
    /// Index of the input variable in the slice passed to [`gradcheck`].
    pub input_index: usize,
    /// Flat element index inside that input.
    pub flat_index: usize,
    /// Gradient from reverse-mode autodiff.
    pub analytic: f64,
    /// Central finite-difference estimate.
    pub numeric: f64,
    /// `|analytic - numeric|`.
    pub abs_error: f64,
    /// `abs_error / max(|analytic|, |numeric|, 1e-12)`.
    pub rel_error: f64,
    /// Allowed error `atol + rtol * max(|analytic|, |numeric|)`.
    pub tolerance: f64,
    /// Whether this element satisfies the tolerance.
    pub passed: bool,
}

/// Aggregate result of a gradient check.
#[derive(Clone, Debug)]
pub struct GradCheckReport {
    /// True when every checked element passed and all values were finite.
    pub passed: bool,
    /// Scalar value of the graph at the unperturbed inputs.
    pub output_value: f64,
    /// Number of input tensors.
    pub inputs: usize,
    /// Total elements across all inputs.
    pub total_elements: usize,
    /// Elements actually compared with finite differences.
    pub checked_elements: usize,
    /// Number of failing elements among checked elements.
    pub failed_elements: usize,
    /// Largest absolute error across checked elements (NaN if non-finite).
    pub max_abs_error: f64,
    /// Largest relative error across checked elements (NaN if non-finite).
    pub max_rel_error: f64,
    /// Worst failing element, if any.
    pub worst: Option<GradCheckElement>,
    /// All failing elements (capped at 32 entries; `failed_elements` is exact).
    pub failures: Vec<GradCheckElement>,
    /// Configuration used for the check.
    pub config: GradCheckConfig,
}

impl GradCheckReport {
    /// One-line summary suitable for logs and assertion messages.
    pub fn summary(&self) -> String {
        format!(
            "gradcheck {}: {}/{} elements checked ({} inputs), failed={}, max_abs={:.3e}, max_rel={:.3e}, eps={:.1e}, atol={:.1e}, rtol={:.1e}",
            if self.passed { "PASS" } else { "FAIL" },
            self.checked_elements,
            self.total_elements,
            self.inputs,
            self.failed_elements,
            self.max_abs_error,
            self.max_rel_error,
            self.config.eps,
            self.config.atol,
            self.config.rtol
        )
    }

    /// Return an error when the check failed, including the worst element.
    pub fn into_result(self) -> VResult<GradCheckReport> {
        if self.passed {
            Ok(self)
        } else {
            let detail = match &self.worst {
                Some(w) => format!(
                    "input {} element {} analytic={:.8e} numeric={:.8e} abs={:.3e} rel={:.3e} tol={:.3e}",
                    w.input_index, w.flat_index, w.analytic, w.numeric, w.abs_error, w.rel_error, w.tolerance
                ),
                None => format!("{} failing elements", self.failed_elements),
            };
            Err(AutogradError::Invalid(format!(
                "{}; worst: {}",
                self.summary(),
                detail
            )))
        }
    }
}

fn deterministic_indices(len: usize, limit: Option<usize>) -> Vec<usize> {
    match limit {
        Some(n) if n < len => {
            let mut out = Vec::with_capacity(n);
            for j in 0..n {
                // Evenly spread coverage of the tensor, including first and
                // near-last positions without duplicates for n <= len.
                let idx = j * len / n;
                out.push(idx);
            }
            out
        }
        _ => (0..len).collect(),
    }
}

fn typed_tensor(shape: &[usize], values: &[f64], dtype: DType) -> VResult<Tensor> {
    Ok(Tensor::from_slice_with_dtype(shape, values, dtype)?)
}

/// Verify analytic gradients of a scalar-valued graph against central finite
/// differences.
///
/// `build` receives the same input variables every time it is called and must
/// return a scalar variable.  Inputs must be floating-point leaf variables
/// with `requires_grad == true`.  All graph construction during finite
/// differences happens under `no_grad`; each input's data is restored even if
/// an evaluation fails.
pub fn gradcheck<F>(build: F, inputs: &[Var], config: &GradCheckConfig) -> VResult<GradCheckReport>
where
    F: Fn(&[Var]) -> VResult<Var>,
{
    config.validate()?;
    if inputs.is_empty() {
        return Err(AutogradError::Invalid(
            "gradcheck requires at least one input".to_string(),
        ));
    }
    let mut total_elements = 0usize;
    for (i, input) in inputs.iter().enumerate() {
        if !input.dtype().is_float() {
            return Err(AutogradError::Invalid(format!(
                "gradcheck input {} has non-floating dtype {}",
                i,
                input.dtype().name()
            )));
        }
        if !input.requires_grad() {
            return Err(AutogradError::Invalid(format!(
                "gradcheck input {} must require gradients",
                i
            )));
        }
        if !input.is_leaf() {
            return Err(AutogradError::Invalid(format!(
                "gradcheck input {} must be a leaf variable",
                i
            )));
        }
        total_elements = total_elements.checked_add(input.numel()).ok_or_else(|| {
            AutogradError::Invalid("gradcheck element count overflow".to_string())
        })?;
    }

    // Preserve original typed data so cleanup is unconditional even when a
    // graph evaluation fails part-way through a perturbation.
    let originals: Vec<Tensor> = inputs.iter().map(|v| v.data()).collect();

    // Analytic pass.
    for input in inputs {
        input.zero_grad();
    }
    let output = build(inputs)?;
    if output.numel() != 1 {
        return Err(AutogradError::Invalid(format!(
            "gradcheck target must be scalar, got shape {:?}",
            output.shape()
        )));
    }
    let output_value = output.item_f64()?;
    if !output_value.is_finite() {
        return Err(AutogradError::Invalid(format!(
            "gradcheck forward result is not finite: {}",
            output_value
        )));
    }
    if !output.requires_grad() {
        return Err(AutogradError::Invalid(
            "gradcheck target does not require gradients (it does not depend on the inputs)"
                .to_string(),
        ));
    }
    output.backward()?;
    let mut analytic: Vec<Vec<f64>> = Vec::with_capacity(inputs.len());
    let mut shapes: Vec<Vec<usize>> = Vec::with_capacity(inputs.len());
    for (i, input) in inputs.iter().enumerate() {
        let grad = input.grad().ok_or_else(|| {
            AutogradError::Invalid(format!(
                "gradcheck input {} ({:?}) received no gradient",
                i,
                input.shape()
            ))
        })?;
        analytic.push(grad.contiguous().to_vec_f64());
        shapes.push(input.shape());
    }
    for input in inputs {
        input.zero_grad();
    }

    // Numeric pass.  Restore inputs unconditionally afterwards.
    let numeric_result: VResult<GradCheckReport> = (|| {
        let mut checked_elements = 0usize;
        let mut failed_elements = 0usize;
        let mut max_abs_error = 0.0f64;
        let mut max_rel_error = 0.0f64;
        let mut worst: Option<(f64, GradCheckElement)> = None;
        let mut failures: Vec<GradCheckElement> = Vec::new();
        let mut nonfinite = false;

        for (input_index, input) in inputs.iter().enumerate() {
            let base = originals[input_index].contiguous().to_vec_f64();
            let shape = shapes[input_index].clone();
            let dtype = inputs[input_index].dtype();
            let indices = deterministic_indices(base.len(), config.max_elements_per_input);
            for flat in indices {
                let mut plus = base.clone();
                plus[flat] += config.eps;
                input.set_data(typed_tensor(&shape, &plus, dtype)?)?;
                let fp = with_no_grad(|| -> VResult<f64> {
                    let out = build(inputs)?;
                    if out.numel() != 1 {
                        return Err(AutogradError::Invalid(
                            "gradcheck target changed shape between evaluations".to_string(),
                        ));
                    }
                    out.item_f64()
                })?;

                let mut minus = base.clone();
                minus[flat] -= config.eps;
                input.set_data(typed_tensor(&shape, &minus, dtype)?)?;
                let fm = with_no_grad(|| -> VResult<f64> {
                    let out = build(inputs)?;
                    if out.numel() != 1 {
                        return Err(AutogradError::Invalid(
                            "gradcheck target changed shape between evaluations".to_string(),
                        ));
                    }
                    out.item_f64()
                })?;

                // Restore this input before continuing so other inputs see
                // the original graph on every evaluation.
                input.set_data(typed_tensor(&shape, &base, dtype)?)?;

                let numeric = (fp - fm) / (2.0 * config.eps);
                let a = analytic[input_index][flat];
                let finite =
                    fp.is_finite() && fm.is_finite() && numeric.is_finite() && a.is_finite();
                let abs_error = (a - numeric).abs();
                let rel_error = if finite {
                    abs_error / a.abs().max(numeric.abs()).max(1e-12)
                } else {
                    f64::NAN
                };
                let tolerance = config.atol + config.rtol * a.abs().max(numeric.abs());
                let passed = finite && abs_error <= tolerance;
                let element = GradCheckElement {
                    input_index,
                    flat_index: flat,
                    analytic: a,
                    numeric,
                    abs_error,
                    rel_error,
                    tolerance,
                    passed,
                };
                checked_elements += 1;
                if !finite {
                    nonfinite = true;
                    max_abs_error = f64::NAN;
                    max_rel_error = f64::NAN;
                } else if !max_abs_error.is_nan() {
                    max_abs_error = max_abs_error.max(abs_error);
                    max_rel_error = max_rel_error.max(rel_error);
                }
                if !passed {
                    failed_elements += 1;
                    let score = if finite {
                        abs_error / tolerance.max(1e-30)
                    } else {
                        f64::INFINITY
                    };
                    let replace = match &worst {
                        None => true,
                        Some((w, _)) => score > *w,
                    };
                    if replace {
                        worst = Some((score, element.clone()));
                    }
                    if failures.len() < 32 {
                        failures.push(element);
                    }
                }
            }
        }

        Ok(GradCheckReport {
            passed: failed_elements == 0 && !nonfinite,
            output_value,
            inputs: inputs.len(),
            total_elements,
            checked_elements,
            failed_elements,
            max_abs_error,
            max_rel_error,
            worst: worst.map(|(_, e)| e),
            failures,
            config: config.clone(),
        })
    })();

    // Unconditional cleanup: restore original typed data and clear gradients.
    // Only reached if an evaluation failed before the inner restore ran; on
    // the normal path data is already identical to `originals`.
    for (input, original) in inputs.iter().zip(originals.iter()) {
        input.set_data(original.clone())?;
        input.zero_grad();
    }
    numeric_result
}
