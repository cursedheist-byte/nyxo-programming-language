//! Weight quantization primitives and fused weight-only quantized matmul.
//!
//! Supported schemes:
//!
//! * **INT8** (signed 8-bit, range `[-128, 127]`) and **INT4** (signed 4-bit,
//!   range `[-8, 7]`, two nibbles per byte).
//! * **Symmetric** (`q = round(x / scale)`, `x ~= q * scale`) and **affine /
//!   asymmetric** (`q = clamp(round(x / scale) + zp)`, `x ~= (q - zp) * scale`),
//!   where `zp` is an integer zero point stored as f32.
//! * **Granularity**: per-tensor (one scale for the whole tensor),
//!   per-channel (one scale per row of a matrix, i.e. per output channel for a
//!   `[out, in]` weight) and group-wise (one scale per contiguous group of `g`
//!   elements along the input dimension of each row).
//!
//! Quantized values are stored packed (`u8` for INT8 two's complement, two
//! signed nibbles per byte for INT4) together with f32 scales and zero points.
//! [`quantized_matmul`] computes `x @ W^T (+ bias)` in two ways:
//!
//! * Small batches (fewer than 8 rows, or an output width below one 16-column
//!   panel) accumulate directly from the packed weight, applying scales per
//!   group in the accumulator and never materialising an f32 weight copy.
//! * Larger batches dequantise the weight once into panel-major 16-column
//!   scratch panels and reuse the native AVX1 4x16 GEMM microkernels.  The
//!   scratch buffer is `ceil(N/16)*16 * K` f32 values (comparable in size to a
//!   row-major f32 weight) and is freed at the end of the call; no row-major
//!   f32 weight copy is built.
//!
//! The error of dequantisation is bounded by half a quantisation step
//! (`scale / 2`) per element, which the tests check empirically and
//! analytically.  Quantization is a lossy transform: outputs differ from the
//! f32 reference and this is reported, never hidden.

use std::fmt;
use std::sync::{Arc, OnceLock};

use nyx_tensor::cpu::configured_threads;
use nyx_tensor::{cpu, AlignedVec, DType, Storage, Tensor};

use crate::{NnError, Result};

/// Lazily-built panel-major f32 dequantisation cache for a quantized weight.
///
/// The cache is derived data: it is ignored by `PartialEq`, not counted by
/// [`QuantizedTensor::memory_bytes`] (which reports the stored quantized
/// representation), and its size is reported separately by
/// [`QuantizedTensor::packed_cache_bytes`] / [`QuantizedTensor::total_memory_bytes`].
#[derive(Clone, Default)]
pub struct QuantPackedCache {
    inner: Arc<OnceLock<Arc<PackedPanels>>>,
}

impl fmt::Debug for QuantPackedCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = match self.inner.get() {
            Some(p) => format!("packed {} bytes", p.data.len() * 4),
            None => "empty".to_string(),
        };
        write!(f, "QuantPackedCache({})", state)
    }
}

impl PartialEq for QuantPackedCache {
    fn eq(&self, _other: &Self) -> bool {
        // Derived cache; equality of the quantized tensor compares the stored
        // packed values/scales/zero points only.
        true
    }
}

struct PackedPanels {
    n_full: usize,
    data: Vec<f32>,
}

impl QuantPackedCache {
    fn bytes(&self) -> usize {
        self.inner
            .get()
            .map(|p| p.data.len() * 4)
            .unwrap_or(0)
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Quantized storage width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantBits {
    Int8,
    Int4,
}

impl QuantBits {
    pub fn qmin(self) -> i32 {
        match self {
            QuantBits::Int8 => -128,
            QuantBits::Int4 => -8,
        }
    }
    pub fn qmax(self) -> i32 {
        match self {
            QuantBits::Int8 => 127,
            QuantBits::Int4 => 7,
        }
    }
    pub fn bits(self) -> usize {
        match self {
            QuantBits::Int8 => 8,
            QuantBits::Int4 => 4,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            QuantBits::Int8 => "int8",
            QuantBits::Int4 => "int4",
        }
    }
    pub fn from_name(s: &str) -> Result<QuantBits> {
        match s.to_ascii_lowercase().as_str() {
            "int8" | "i8" => Ok(QuantBits::Int8),
            "int4" | "i4" => Ok(QuantBits::Int4),
            other => Err(NnError::Invalid(format!(
                "unsupported quantization width '{}' (expected int8 or int4)",
                other
            ))),
        }
    }
}

/// Scale sharing granularity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantGranularity {
    /// One scale / zero point for the whole tensor.
    PerTensor,
    /// One scale / zero point per row (outer dimension) for matrices; for a
    /// 1-D tensor this is a single group over the vector.
    PerChannel,
    /// One scale / zero point per contiguous group of `g` elements along the
    /// innermost dimension.  The innermost dimension must be divisible by `g`.
    Group(usize),
}

impl QuantGranularity {
    pub fn describe(self) -> String {
        match self {
            QuantGranularity::PerTensor => "per_tensor".to_string(),
            QuantGranularity::PerChannel => "per_channel".to_string(),
            QuantGranularity::Group(g) => format!("group{}", g),
        }
    }
}

/// Complete quantization recipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QuantConfig {
    pub bits: QuantBits,
    pub granularity: QuantGranularity,
    /// Symmetric (`zp = 0`) when true, affine when false.
    pub symmetric: bool,
}

impl QuantConfig {
    pub fn new(bits: QuantBits, granularity: QuantGranularity, symmetric: bool) -> QuantConfig {
        QuantConfig {
            bits,
            granularity,
            symmetric,
        }
    }
    /// INT8, per-channel symmetric weights (the common weight-only default).
    pub fn int8_per_channel() -> QuantConfig {
        QuantConfig::new(QuantBits::Int8, QuantGranularity::PerChannel, true)
    }
    /// INT8, per-channel affine.
    pub fn int8_affine_per_channel() -> QuantConfig {
        QuantConfig::new(QuantBits::Int8, QuantGranularity::PerChannel, false)
    }
    /// INT8, per-tensor symmetric.
    pub fn int8_per_tensor() -> QuantConfig {
        QuantConfig::new(QuantBits::Int8, QuantGranularity::PerTensor, true)
    }
    /// INT4, group-wise symmetric with group size `g`.
    pub fn int4_group(g: usize) -> QuantConfig {
        QuantConfig::new(QuantBits::Int4, QuantGranularity::Group(g), true)
    }
    /// INT4, group-wise affine with group size `g`.
    pub fn int4_affine_group(g: usize) -> QuantConfig {
        QuantConfig::new(QuantBits::Int4, QuantGranularity::Group(g), false)
    }
    /// Short stable label, e.g. `int8_per_channel_sym` or `int4_group32_sym`.
    pub fn label(&self) -> String {
        format!(
            "{}_{}_{}",
            self.bits.name(),
            self.granularity.describe(),
            if self.symmetric { "sym" } else { "affine" }
        )
    }
}

// ---------------------------------------------------------------------------
// Quantized tensor
// ---------------------------------------------------------------------------

/// A quantized tensor in packed form: values, scales and zero points.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantizedTensor {
    pub bits: QuantBits,
    pub granularity: QuantGranularity,
    pub symmetric: bool,
    pub shape: Vec<usize>,
    /// Packed quantized values.  INT8: one two's-complement byte per element.
    /// INT4: two signed nibbles per byte, low nibble first; padded to an even
    /// element count when `numel` is odd.
    pub q: Vec<u8>,
    /// Dequantisation scale per group (`x ~= (q - zp) * scale`).
    pub scales: Vec<f32>,
    /// Zero point in the quantized integer domain per group (0 if symmetric).
    pub zero_points: Vec<f32>,
    /// Groups per row for per-channel / group-wise schemes (1 for per-tensor).
    pub groups_per_row: usize,
    /// Elements per group for per-channel / group-wise schemes (`numel` for
    /// per-tensor).
    pub group_size: usize,
    /// Derived panel-major f32 dequantisation cache populated on the first
    /// large-batch [`quantized_matmul`] call.  Ignored by `PartialEq`.
    pub packed_cache: QuantPackedCache,
}

impl QuantizedTensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn num_groups(&self) -> usize {
        self.scales.len()
    }
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }
    pub fn rows(&self) -> usize {
        let last = self.shape.last().copied().unwrap_or(1).max(1);
        self.numel() / last
    }
    /// Bytes held by the packed representation (values + f32 scales + f32 zero
    /// points), excluding allocator/struct overhead.
    pub fn memory_bytes(&self) -> usize {
        self.q.len() + self.scales.len() * 4 + self.zero_points.len() * 4
    }
    /// Bytes the same tensor occupies as contiguous f32.
    pub fn original_f32_bytes(&self) -> usize {
        self.numel() * 4
    }
    /// Compression ratio relative to an f32 tensor (including scale/zp
    /// overhead).  Values > 1 mean smaller than f32.
    pub fn compression_ratio(&self) -> f64 {
        self.original_f32_bytes() as f64 / self.memory_bytes().max(1) as f64
    }
    pub fn config(&self) -> QuantConfig {
        QuantConfig {
            bits: self.bits,
            granularity: self.granularity,
            symmetric: self.symmetric,
        }
    }

    /// Bytes currently held by the derived panel-major f32 cache (0 until the
    /// first large-batch `quantized_matmul` call populates it).
    pub fn packed_cache_bytes(&self) -> usize {
        self.packed_cache.bytes()
    }

    /// Stored quantized bytes plus any derived packed-panel cache bytes.
    pub fn total_memory_bytes(&self) -> usize {
        self.memory_bytes() + self.packed_cache_bytes()
    }

    #[inline]
    fn q_at(&self, idx: usize) -> f32 {
        match self.bits {
            QuantBits::Int8 => self.q[idx] as i8 as f32,
            QuantBits::Int4 => {
                let byte = self.q[idx >> 1];
                let nib = if idx & 1 == 0 { byte & 0x0f } else { byte >> 4 };
                (((nib as i8) << 4) >> 4) as f32
            }
        }
    }

    fn group_layout(shape: &[usize], granularity: QuantGranularity) -> Result<(usize, usize)> {
        // Returns (groups_per_row, group_size) for per-channel / group-wise.
        let last = *shape
            .last()
            .ok_or_else(|| NnError::Invalid("cannot quantize a scalar".to_string()))?;
        match granularity {
            QuantGranularity::PerTensor => Ok((1, shape.iter().product::<usize>().max(1))),
            QuantGranularity::PerChannel => Ok((1, last)),
            QuantGranularity::Group(g) => {
                if g == 0 {
                    return Err(NnError::Invalid("group size must be positive".to_string()));
                }
                if last % g != 0 {
                    return Err(NnError::Invalid(format!(
                        "last dimension {} is not divisible by group size {}",
                        last, g
                    )));
                }
                Ok((last / g, g))
            }
        }
    }

    /// Quantize a float tensor.
    pub fn quantize(t: &Tensor, cfg: QuantConfig) -> Result<QuantizedTensor> {
        if !t.dtype().is_float() {
            return Err(NnError::Invalid(format!(
                "quantization requires a floating-point tensor, got {}",
                t.dtype().name()
            )));
        }
        let shape = t.shape().to_vec();
        if shape.is_empty() || shape.iter().any(|&d| d == 0) {
            return Err(NnError::Shape(format!(
                "cannot quantize tensor with shape {:?}",
                shape
            )));
        }
        let numel: usize = shape.iter().product();
        if numel == 0 {
            return Err(NnError::Invalid(
                "cannot quantize an empty tensor".to_string(),
            ));
        }
        let (groups_per_row, group_size) = Self::group_layout(&shape, cfg.granularity)?;
        let rows = numel / *shape.last().unwrap();
        let total_groups = match cfg.granularity {
            QuantGranularity::PerTensor => 1,
            _ => rows * groups_per_row,
        };
        let x = t.contiguous().to_vec_f32();
        let qmin = cfg.bits.qmin();
        let qmax = cfg.bits.qmax();
        let mut scales = vec![0.0f32; total_groups];
        // Symmetric quantization has no zero point; do not store any.
        let mut zero_points = if cfg.symmetric {
            Vec::new()
        } else {
            vec![0.0f32; total_groups]
        };

        // Pass 1: group scales / zero points.
        for gi in 0..total_groups {
            let (start, len) = if cfg.granularity == QuantGranularity::PerTensor {
                (0usize, numel)
            } else {
                let r = gi / groups_per_row;
                let g = gi % groups_per_row;
                let last = *shape.last().unwrap();
                (r * last + g * group_size, group_size)
            };
            let slice = &x[start..start + len];
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            let mut max_abs = 0.0f32;
            for &v in slice {
                if !v.is_finite() {
                    return Err(NnError::Invalid(
                        "cannot quantize tensor containing NaN or infinity".to_string(),
                    ));
                }
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if cfg.symmetric {
                let mut scale = max_abs / qmax as f32;
                if !(scale > 0.0) {
                    scale = 1.0;
                }
                scales[gi] = scale;
            } else if hi == lo {
                // Constant group: any scale works.  Pick scale 1 and an offset
                // that makes the single quantized value reproduce `lo` exactly.
                let qc = lo.round().clamp(qmin as f32, qmax as f32);
                scales[gi] = 1.0;
                zero_points[gi] = qc - lo;
            } else {
                let mut scale = (hi - lo) / (qmax - qmin) as f32;
                if !(scale > 0.0) {
                    scale = 1.0;
                }
                let zp = ((qmin as f32) - lo / scale)
                    .round()
                    .clamp(qmin as f32, qmax as f32);
                scales[gi] = scale;
                zero_points[gi] = zp;
            }
        }

        // Pass 2: quantize values.
        let mut values = vec![0i32; numel];
        for i in 0..numel {
            let gi = match cfg.granularity {
                QuantGranularity::PerTensor => 0,
                _ => {
                    let last = *shape.last().unwrap();
                    let row = i / last;
                    let col = i % last;
                    row * groups_per_row + col / group_size
                }
            };
            let scale = scales[gi];
            let zp = if cfg.symmetric { 0.0 } else { zero_points[gi] };
            let qf = if cfg.symmetric {
                (x[i] / scale).round()
            } else {
                (x[i] / scale + zp).round()
            };
            let q = (qf as i64).clamp(qmin as i64, qmax as i64) as i32;
            values[i] = q;
        }
        let mut q = Vec::with_capacity(match cfg.bits {
            QuantBits::Int8 => numel,
            QuantBits::Int4 => numel.div_ceil(2),
        });
        match cfg.bits {
            QuantBits::Int8 => {
                for v in &values {
                    q.push(*v as i8 as u8);
                }
            }
            QuantBits::Int4 => {
                let mut i = 0usize;
                while i < numel {
                    let lo = ((values[i] as i8 as u8) & 0x0f) as u8;
                    let hi = if i + 1 < numel {
                        ((values[i + 1] as i8 as u8) & 0x0f) as u8
                    } else {
                        0
                    };
                    q.push(lo | (hi << 4));
                    i += 2;
                }
            }
        }
        Ok(QuantizedTensor {
            bits: cfg.bits,
            granularity: cfg.granularity,
            symmetric: cfg.symmetric,
            shape,
            q,
            scales,
            zero_points,
            groups_per_row,
            group_size,
            packed_cache: QuantPackedCache::default(),
        })
    }

    /// Dequantize back to an f32 tensor of the original shape.
    pub fn dequantize(&self) -> Result<Tensor> {
        let numel = self.numel();
        let mut out = vec![0.0f32; numel];
        match self.granularity {
            QuantGranularity::PerTensor => {
                let s = self.scales[0];
                let zp = if self.symmetric {
                    0.0
                } else {
                    self.zero_points[0]
                };
                if self.symmetric {
                    for (i, o) in out.iter_mut().enumerate() {
                        *o = self.q_at(i) * s;
                    }
                } else {
                    for (i, o) in out.iter_mut().enumerate() {
                        *o = (self.q_at(i) - zp) * s;
                    }
                }
            }
            _ => {
                let last = *self.shape.last().unwrap();
                let rows = numel / last;
                let mut idx = 0usize;
                for r in 0..rows {
                    for g in 0..self.groups_per_row {
                        let gi = r * self.groups_per_row + g;
                        let s = self.scales[gi];
                        let zp = if self.symmetric {
                            0.0
                        } else {
                            self.zero_points[gi]
                        };
                        for k in 0..self.group_size {
                            let v = self.q_at(r * last + g * self.group_size + k);
                            out[idx] = if self.symmetric { v * s } else { (v - zp) * s };
                            idx += 1;
                        }
                    }
                }
            }
        }
        Ok(Tensor::from_slice_f32(&self.shape, &out)?)
    }
}

/// Quantize a tensor with a [`QuantConfig`].
pub fn quantize(t: &Tensor, cfg: QuantConfig) -> Result<QuantizedTensor> {
    QuantizedTensor::quantize(t, cfg)
}

/// Dequantize a tensor produced by [`quantize`].
pub fn dequantize(q: &QuantizedTensor) -> Result<Tensor> {
    q.dequantize()
}

// ---------------------------------------------------------------------------
// Fused weight-only quantized matmul
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SendConstF32(*const f32);
// SAFETY: the pointer refers to an immutable input slice that outlives the job.
unsafe impl Send for SendConstF32 {}
unsafe impl Sync for SendConstF32 {}

#[derive(Clone, Copy)]
struct SendMutF32(*mut f32);
// SAFETY: every task writes a disjoint output slice.
unsafe impl Send for SendMutF32 {}
unsafe impl Sync for SendMutF32 {}

#[inline]
fn dot_i8_sym(x: &[f32], q: &[u8]) -> f32 {
    let mut s = 0.0f32;
    for (a, b) in x.iter().zip(q.iter()) {
        s += *a * ((*b as i8) as f32);
    }
    s
}

#[inline]
fn dot_i8_affine(x: &[f32], q: &[u8]) -> (f32, f32) {
    let mut sq = 0.0f32;
    let mut sx = 0.0f32;
    for (a, b) in x.iter().zip(q.iter()) {
        let a = *a;
        sq += a * ((*b as i8) as f32);
        sx += a;
    }
    (sq, sx)
}

#[inline]
fn nibble_signed(byte: u8, high: bool) -> f32 {
    let n = if high { byte >> 4 } else { byte & 0x0f };
    (((n as i8) << 4) >> 4) as f32
}

/// `sum_k x[k] * q[start + k]` for INT4 packed weights.  Also returns
/// `sum_k x[k]` (needed only for affine schemes).
#[inline]
fn dot_i4(x: &[f32], q: &[u8], start: usize, want_sumx: bool) -> (f32, f32) {
    let n = x.len();
    let mut sq = 0.0f32;
    let mut sx = 0.0f32;
    let mut k = 0usize;
    if start & 1 == 1 && n > 0 {
        // Leading odd element.
        let v = nibble_signed(q[start >> 1], true);
        sq += x[0] * v;
        if want_sumx {
            sx += x[0];
        }
        k = 1;
    }
    let mut flat = start + k;
    while k + 2 <= n {
        let byte = q[flat >> 1];
        let lo = nibble_signed(byte, false);
        let hi = nibble_signed(byte, true);
        sq += x[k] * lo + x[k + 1] * hi;
        if want_sumx {
            sx += x[k] + x[k + 1];
        }
        k += 2;
        flat += 2;
    }
    if k < n {
        let v = nibble_signed(q[flat >> 1], flat & 1 == 1);
        sq += x[k] * v;
        if want_sumx {
            sx += x[k];
        }
    }
    (sq, sx)
}

#[inline]
fn q4_at(q: &[u8], idx: usize) -> f32 {
    let byte = q[idx >> 1];
    let nib = if idx & 1 == 0 { byte & 0x0f } else { byte >> 4 };
    (((nib as i8) << 4) >> 4) as f32
}

/// Dequantise one weight row `nn` into the 16-column panel-major layout used
/// by [`nyx_tensor::cpu::gemm_f32_packed_panels`] (only columns `< n_full`,
/// where `n_full = panels * 16`, are packed).
fn pack_weight_panels_full(w: &QuantizedTensor, panels: usize) -> Vec<f32> {
    let k = w.shape[1];
    let n_full = panels * 16;
    let mut packed = vec![0.0f32; n_full * k];
    let q = &w.q;
    let scales = &w.scales;
    let zps = &w.zero_points;
    let sym = w.symmetric;
    let gpr = w.groups_per_row;
    let gsize = w.group_size;
    for jp in 0..panels {
        let panel = &mut packed[jp * k * 16..(jp + 1) * k * 16];
        for lane in 0..16 {
            let nn = jp * 16 + lane;
            macro_rules! put {
                ($p:expr, $v:expr) => {
                    // SAFETY: `$p < k`, `lane < 16`, and `panel` is `k * 16`.
                    unsafe {
                        *panel.get_unchecked_mut($p * 16 + lane) = $v;
                    }
                };
            }
            match w.bits {
                QuantBits::Int8 => {
                    let qrow = &q[nn * k..(nn + 1) * k];
                    if sym {
                        match w.granularity {
                            QuantGranularity::PerTensor => {
                                let s = scales[0];
                                for p in 0..k {
                                    put!(p, (qrow[p] as i8 as f32) * s);
                                }
                            }
                            _ => {
                                for g in 0..gpr {
                                    let s = scales[nn * gpr + g];
                                    let k0 = g * gsize;
                                    for p in k0..k0 + gsize {
                                        put!(p, (qrow[p] as i8 as f32) * s);
                                    }
                                }
                            }
                        }
                    } else {
                        match w.granularity {
                            QuantGranularity::PerTensor => {
                                let s = scales[0];
                                let zp = zps[0];
                                for p in 0..k {
                                    put!(p, ((qrow[p] as i8 as f32) - zp) * s);
                                }
                            }
                            _ => {
                                for g in 0..gpr {
                                    let gi = nn * gpr + g;
                                    let s = scales[gi];
                                    let zp = zps[gi];
                                    let k0 = g * gsize;
                                    for p in k0..k0 + gsize {
                                        put!(p, ((qrow[p] as i8 as f32) - zp) * s);
                                    }
                                }
                            }
                        }
                    }
                }
                QuantBits::Int4 => {
                    let row_base = nn * k;
                    if sym {
                        match w.granularity {
                            QuantGranularity::PerTensor => {
                                let s = scales[0];
                                for p in 0..k {
                                    put!(p, q4_at(q, row_base + p) * s);
                                }
                            }
                            _ => {
                                for g in 0..gpr {
                                    let s = scales[nn * gpr + g];
                                    let k0 = g * gsize;
                                    for p in k0..k0 + gsize {
                                        put!(p, q4_at(q, row_base + p) * s);
                                    }
                                }
                            }
                        }
                    } else {
                        match w.granularity {
                            QuantGranularity::PerTensor => {
                                let s = scales[0];
                                let zp = zps[0];
                                for p in 0..k {
                                    put!(p, (q4_at(q, row_base + p) - zp) * s);
                                }
                            }
                            _ => {
                                for g in 0..gpr {
                                    let gi = nn * gpr + g;
                                    let s = scales[gi];
                                    let zp = zps[gi];
                                    let k0 = g * gsize;
                                    for p in k0..k0 + gsize {
                                        put!(p, (q4_at(q, row_base + p) - zp) * s);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    packed
}

/// Direct dot product of one f32 input row with quantized weight row `nn`.
/// Uses the same group order and dequantisation arithmetic as `dequantize()`
/// and the original scalar accumulator (used for decode batches and column
/// tails).
#[allow(clippy::too_many_arguments)]
#[inline]
fn dot_quant_row(
    xrow: &[f32],
    wq: &[u8],
    scales: &[f32],
    zps: &[f32],
    bits: QuantBits,
    gran: QuantGranularity,
    sym: bool,
    gsize: usize,
    gpr: usize,
    k: usize,
    nn: usize,
) -> f32 {
    let mut acc = 0.0f32;
    match (bits, gran) {
        (QuantBits::Int8, QuantGranularity::PerTensor) => {
            let qrow = &wq[nn * k..(nn + 1) * k];
            if sym {
                acc = dot_i8_sym(xrow, qrow) * scales[0];
            } else {
                let (sq, sx) = dot_i8_affine(xrow, qrow);
                acc = (sq - zps[0] * sx) * scales[0];
            }
        }
        (QuantBits::Int8, _) => {
            let qrow = &wq[nn * k..(nn + 1) * k];
            for g in 0..gpr {
                let k0 = g * gsize;
                let xs = &xrow[k0..k0 + gsize];
                let qs = &qrow[k0..k0 + gsize];
                let gi = nn * gpr + g;
                if sym {
                    acc += dot_i8_sym(xs, qs) * scales[gi];
                } else {
                    let (sq, sx) = dot_i8_affine(xs, qs);
                    acc += (sq - zps[gi] * sx) * scales[gi];
                }
            }
        }
        (QuantBits::Int4, QuantGranularity::PerTensor) => {
            let start = nn * k;
            let (sq, sx) = dot_i4(xrow, wq, start, !sym);
            acc = if sym {
                sq * scales[0]
            } else {
                (sq - zps[0] * sx) * scales[0]
            };
        }
        (QuantBits::Int4, _) => {
            let row_base = nn * k;
            for g in 0..gpr {
                let k0 = g * gsize;
                let xs = &xrow[k0..k0 + gsize];
                let gi = nn * gpr + g;
                let (sq, sx) = dot_i4(xs, wq, row_base + k0, !sym);
                acc += if sym {
                    sq * scales[gi]
                } else {
                    (sq - zps[gi] * sx) * scales[gi]
                };
            }
        }
    }
    acc
}

/// Compute `y = x @ W^T + bias` from a quantized 2-D weight `W` (`[N, K]`).
///
/// `x` must be f32 with last dimension `K` (any leading dimensions, e.g.
/// `[M, K]` or `[B, T, K]`).  `bias` is optional f32 `[N]`.
///
/// Small batches (e.g. single-token decode) use a direct packed-weight
/// accumulator that applies scales per group.  Batches of at least 8 rows
/// dequantise the weight once into panel-major 16-column panels and reuse the
/// native AVX1 4x16 GEMM microkernels; no unpacked row-major f32 weight copy
/// is built.  Both paths are deterministic and match a
/// dequantize-then-matmul reference up to f32 rounding.
pub fn quantized_matmul(x: &Tensor, w: &QuantizedTensor, bias: Option<&Tensor>) -> Result<Tensor> {
    if w.ndim() != 2 {
        return Err(NnError::Shape(format!(
            "quantized_matmul weight must be 2-D [out, in], got {:?}",
            w.shape
        )));
    }
    if x.dtype() != DType::F32 {
        return Err(NnError::Invalid(format!(
            "quantized_matmul input must be f32, got {}",
            x.dtype().name()
        )));
    }
    let xshape = x.shape().to_vec();
    if xshape.is_empty() {
        return Err(NnError::Shape(
            "quantized_matmul input must have at least one dimension".to_string(),
        ));
    }
    let (n, k) = (w.shape[0], w.shape[1]);
    let xlast = *xshape.last().unwrap();
    if xlast != k {
        return Err(NnError::Shape(format!(
            "quantized_matmul input last dim {} does not match weight in_features {}",
            xlast, k
        )));
    }
    if let Some(b) = bias {
        if b.shape() != [n] {
            return Err(NnError::Shape(format!(
                "quantized_matmul bias shape {:?} does not match out_features {}",
                b.shape(),
                n
            )));
        }
        if b.dtype() != DType::F32 {
            return Err(NnError::Invalid(format!(
                "quantized_matmul bias must be f32, got {}",
                b.dtype().name()
            )));
        }
    }
    let m = x.numel() / k;
    if m == 0 {
        return Err(NnError::Invalid(
            "quantized_matmul input has zero rows".to_string(),
        ));
    }
    let xc = x.contiguous();
    let xv: &[f32] = xc.as_f32_slice().ok_or_else(|| {
        NnError::Invalid(
            "quantized_matmul input could not be materialised as contiguous f32".to_string(),
        )
    })?;
    let bv: Option<Vec<f32>> = bias.map(|b| b.contiguous().to_vec_f32());
    // Every output element is written by the packed GEMM + tail loop or by
    // the direct quantized row loop below, followed by the optional bias add;
    // keep the result in aligned storage directly instead of zero-filling and
    // copying through a temporary Vec.
    let mut storage = Storage::F32(unsafe { AlignedVec::uninit(m * n) });
    let out: &mut [f32] = storage.as_f32_slice_mut().expect("F32 output storage");
    let wq: &[u8] = &w.q;
    let scales: &[f32] = &w.scales;
    let zps: &[f32] = &w.zero_points;
    let (bits, gran, sym, gsize, gpr) = (
        w.bits,
        w.granularity,
        w.symmetric,
        w.group_size,
        w.groups_per_row,
    );

    let n_full = (n / 16) * 16;
    let use_packed = m >= 8 && n_full >= 16 && k >= 16;
    if use_packed {
        // Pack only the full 16-column panels; any column tail is handled
        // directly below so the GEMM kernel never writes out of bounds.  The
        // panel-major f32 copy is derived from the quantized payload and is
        // reused across calls with the same weight (first large batch pays
        // the dequantisation/packing cost; later calls skip it).
        let panels = n_full / 16;
        let packed = w.packed_cache.inner.get_or_init(|| {
            Arc::new(PackedPanels {
                n_full,
                data: pack_weight_panels_full(w, panels),
            })
        });
        cpu::gemm_f32_packed_panels(xv, &packed.data, out, m, k, packed.n_full, n);
        if n_full < n {
            for row in 0..m {
                let xrow = &xv[row * k..(row + 1) * k];
                for nn in n_full..n {
                    out[row * n + nn] = dot_quant_row(
                        xrow, wq, scales, zps, bits, gran, sym, gsize, gpr, k, nn,
                    );
                }
            }
        }
    } else {
        let threads = configured_threads();
        // Task layout: rows when there are enough of them, otherwise output-column
        // blocks so single-token decode (M=1) still uses the thread pool.
        let use_blocks = m < threads && n >= 16;
        let block_n = if use_blocks { 8usize } else { n };
        let nblocks = n.div_ceil(block_n).max(1);
        let tasks = m * nblocks;

        let x_ptr = SendConstF32(xv.as_ptr());
        let o_ptr = SendMutF32(out.as_mut_ptr());
        let job = move |task: usize| {
            let (x_ptr, o_ptr) = (x_ptr, o_ptr);
            let row = task / nblocks;
            let nb = task % nblocks;
            let n0 = nb * block_n;
            let n1 = (n0 + block_n).min(n);
            // SAFETY: `xv` and `out` outlive this synchronous call; each task
            // writes a disjoint range out[row*n + n0 .. row*n + n1].
            let xrow = unsafe { std::slice::from_raw_parts(x_ptr.0.add(row * k), k) };
            let orow =
                unsafe { std::slice::from_raw_parts_mut(o_ptr.0.add(row * n + n0), n1 - n0) };
            for ni in 0..(n1 - n0) {
                let nn = n0 + ni;
                orow[ni] =
                    dot_quant_row(xrow, wq, scales, zps, bits, gran, sym, gsize, gpr, k, nn);
            }
        };
        if threads <= 1 || tasks <= 1 || m * n * k < 4096 {
            for t in 0..tasks {
                job(t);
            }
        } else {
            cpu::parallel_for(tasks, threads, job);
        }
    }
    if let Some(b) = bv.as_deref() {
        for row in 0..m {
            let orow = &mut out[row * n..(row + 1) * n];
            for j in 0..n {
                orow[j] += b[j];
            }
        }
    }
    let mut yshape = xshape;
    let last = yshape.len() - 1;
    yshape[last] = n;
    Tensor::from_storage_checked(storage, &yshape)
        .map_err(|e| NnError::Shape(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(shape: &[usize], seed: u64) -> Tensor {
        let n: usize = shape.iter().product();
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xABCD_1234;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            v.push(u * 2.0 - 1.0);
        }
        Tensor::from_slice_f32(shape, &v).unwrap()
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        let (av, bv) = (a.to_vec_f32(), b.to_vec_f32());
        assert_eq!(av.len(), bv.len());
        av.iter()
            .zip(bv.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn roundtrip_bounds_all_schemes() {
        let w = det(&[13, 64], 3);
        let wv = w.to_vec_f32();
        for cfg in [
            QuantConfig::int8_per_tensor(),
            QuantConfig::int8_per_channel(),
            QuantConfig::int8_affine_per_channel(),
            QuantConfig::new(QuantBits::Int8, QuantGranularity::PerTensor, false),
            QuantConfig::int4_affine_group(8),
            QuantConfig::int4_group(16),
            QuantConfig::int4_group(64),
        ] {
            let qt = quantize(&w, cfg).unwrap();
            let dq = qt.dequantize().unwrap();
            assert_eq!(dq.shape(), &[13, 64]);
            assert_eq!(qt.numel(), 13 * 64);
            let dv = dq.to_vec_f32();
            // Per-element error is bounded by half a step of its group scale.
            let last = 64usize;
            for i in 0..wv.len() {
                let gi = match cfg.granularity {
                    QuantGranularity::PerTensor => 0,
                    QuantGranularity::PerChannel => i / last,
                    QuantGranularity::Group(g) => (i / last) * (last / g) + (i % last) / g,
                };
                let step = qt.scales[gi];
                let err = (wv[i] - dv[i]).abs();
                assert!(
                    err <= step * 0.5 + 1e-6 * wv[i].abs().max(1.0),
                    "{:?}: err {} exceeds half step {} at {}",
                    cfg,
                    err,
                    step,
                    i
                );
            }
        }
    }

    #[test]
    fn scales_and_zero_points_are_valid() {
        let w = det(&[8, 32], 5);
        let qt = quantize(&w, QuantConfig::int4_affine_group(8)).unwrap();
        assert_eq!(qt.num_groups(), 8 * 4);
        assert_eq!(qt.groups_per_row, 4);
        assert_eq!(qt.group_size, 8);
        for (&s, &zp) in qt.scales.iter().zip(qt.zero_points.iter()) {
            assert!(s > 0.0 && s.is_finite());
            assert!(zp >= -8.0 && zp <= 7.0 && zp.fract() == 0.0);
        }
        let q8 = quantize(&w, QuantConfig::int8_per_channel()).unwrap();
        assert_eq!(q8.num_groups(), 8);
        assert_eq!(q8.q.len(), 8 * 32);
        assert!(q8.zero_points.is_empty());
        // 8*32 values: 256 data bytes + 8*4 scale bytes = 288 vs 1024 f32 bytes.
        assert!(q8.compression_ratio() > 3.5);
        let q4 = quantize(&w, QuantConfig::int4_group(32)).unwrap();
        assert_eq!(q4.q.len(), 8 * 16);
        // 128 data bytes + 8*4 scale bytes = 160 vs 1024 -> 6.4x.
        assert!(q4.compression_ratio() > 6.0);
    }

    #[test]
    fn constant_and_zero_tensors_roundtrip_exactly() {
        let c = Tensor::full(&[4, 16], 2.5, DType::F32);
        for cfg in [
            QuantConfig::int8_per_channel(),
            QuantConfig::int8_affine_per_channel(),
            QuantConfig::int4_group(8),
            QuantConfig::int4_affine_group(8),
        ] {
            let dq = quantize(&c, cfg).unwrap().dequantize().unwrap();
            for v in dq.to_vec_f64() {
                assert!((v - 2.5).abs() < 1e-5, "{:?} got {}", cfg, v);
            }
        }
        let z = Tensor::zeros(&[3, 8], DType::F32);
        let dq = quantize(&z, QuantConfig::int4_affine_group(4))
            .unwrap()
            .dequantize()
            .unwrap();
        assert!(dq.to_vec_f32().iter().all(|&v| v == 0.0));
    }

    #[test]
    fn int4_packing_uses_two_nibbles_low_first() {
        let t = Tensor::from_slice_f32(&[4], &[-1.0, 0.0, 1.0, 0.25]).unwrap();
        let qt = quantize(
            &t,
            QuantConfig::new(QuantBits::Int4, QuantGranularity::Group(2), true),
        )
        .unwrap();
        assert_eq!(qt.q.len(), 2);
        // Group 0: max_abs=1, scale=1/7, q=[-7, 0] -> 0x90 (low=0x9, high=0x0)
        // Group 1: max_abs=1, scale=1/7, q=[7, 2] -> 0x27 (low=0x7, high=0x2)
        assert_eq!(qt.q[0] & 0x0f, 0x9);
        assert_eq!(qt.q[0] >> 4, 0x0);
        assert_eq!(qt.q[1] & 0x0f, 0x7);
        assert_eq!(qt.q[1] >> 4, 0x2);
        let back = qt.dequantize().unwrap().to_vec_f32();
        assert!((back[0] + 1.0).abs() < 1e-6);
        assert!((back[2] - 1.0).abs() < 1e-6);
        // Negative nibble sign extension: -7 stored as 0x9 low nibble.
        assert!((back[1]).abs() < 1e-6);
        assert!((back[3] - 2.0 / 7.0).abs() < 1e-6);
    }

    #[test]
    fn odd_numel_int4_pads_last_nibble() {
        let t = Tensor::from_slice_f32(&[3], &[0.5, -0.25, 0.75]).unwrap();
        let qt = quantize(&t, QuantConfig::int4_group(3)).unwrap();
        assert_eq!(qt.q.len(), 2);
        assert_eq!(qt.dequantize().unwrap().shape(), &[3]);
    }

    #[test]
    fn matmul_matches_dequantize_reference() {
        for cfg in [
            QuantConfig::int8_per_tensor(),
            QuantConfig::int8_per_channel(),
            QuantConfig::int8_affine_per_channel(),
            QuantConfig::new(QuantBits::Int8, QuantGranularity::PerTensor, false),
            QuantConfig::int4_group(16),
            QuantConfig::int4_affine_group(32),
            QuantConfig::new(QuantBits::Int4, QuantGranularity::PerTensor, false),
        ] {
            let w = det(&[24, 64], 11);
            let x = det(&[3, 64], 12);
            let bias = det(&[24], 13);
            let qt = quantize(&w, cfg).unwrap();
            let dq = qt.dequantize().unwrap();
            let dq_t = dq.t().unwrap();
            let reference = nyx_tensor::ops::matmul(&x, &dq_t).unwrap();
            let y = quantized_matmul(&x, &qt, None).unwrap();
            assert_eq!(y.shape(), &[3, 24]);
            let (rv, yv) = (reference.to_vec_f32(), y.to_vec_f32());
            let max_diff = rv
                .iter()
                .zip(yv.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "{:?} max diff {}", cfg, max_diff);

            let yb = quantized_matmul(&x, &qt, Some(&bias)).unwrap();
            let yv_no_bias = y.to_vec_f32();
            let yb_v = yb.to_vec_f32();
            let b_v = bias.to_vec_f32();
            for m in 0..3 {
                for n in 0..24 {
                    let want = yv_no_bias[m * 24 + n] + b_v[n];
                    assert!((yb_v[m * 24 + n] - want).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn matmul_batched_and_decode_layouts() {
        let w = det(&[128, 32], 21);
        let qt = quantize(&w, QuantConfig::int4_group(32)).unwrap();
        // 3-D input [B,T,K]
        let x3 = det(&[2, 5, 32], 22);
        let y = quantized_matmul(&x3, &qt, None).unwrap();
        assert_eq!(y.shape(), &[2, 5, 128]);
        // Single row (decode) must match the f32 path of the same input.
        let x1 = det(&[1, 32], 23);
        let qt8 = quantize(&w, QuantConfig::int8_per_channel()).unwrap();
        let dq = qt8.dequantize().unwrap();
        let wt = dq.t().unwrap();
        let reference = nyx_tensor::ops::matmul(&x1, &wt).unwrap();
        let y1 = quantized_matmul(&x1, &qt8, None).unwrap();
        let md = reference
            .to_vec_f32()
            .iter()
            .zip(y1.to_vec_f32().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(md < 1e-4, "decode max diff {}", md);
    }

    #[test]
    fn rejects_invalid_inputs() {
        let w = det(&[4, 8], 1);
        // Bad group size.
        assert!(quantize(&w, QuantConfig::int4_group(3)).is_err());
        assert!(quantize(&w, QuantConfig::int4_group(0)).is_err());
        // Integer tensor.
        let ints = Tensor::from_slice_i64(&[2, 2], &[1, 2, 3, 4]).unwrap();
        assert!(quantize(&ints, QuantConfig::int8_per_channel()).is_err());
        // Empty and scalar.
        let empty = Tensor::zeros(&[0, 4], DType::F32);
        assert!(quantize(&empty, QuantConfig::int8_per_channel()).is_err());
        let scalar = Tensor::scalar(1.0, DType::F32);
        assert!(quantize(&scalar, QuantConfig::int8_per_channel()).is_err());
        // NaN.
        let nan = Tensor::from_slice_f32(&[2, 4], &[1.0, f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .unwrap();
        assert!(quantize(&nan, QuantConfig::int8_per_channel()).is_err());
        // Matmul shape / dtype errors.
        let qt = quantize(&w, QuantConfig::int8_per_channel()).unwrap();
        let bad_x = det(&[2, 7], 2);
        assert!(quantized_matmul(&bad_x, &qt, None).is_err());
        let wrong_bias = det(&[3], 3);
        let ok_x = det(&[2, 8], 4);
        assert!(quantized_matmul(&ok_x, &qt, Some(&wrong_bias)).is_err());
        let x64 =
            Tensor::from_slice_with_dtype(ok_x.shape(), &ok_x.to_vec_f64(), DType::F64).unwrap();
        assert!(quantized_matmul(&x64, &qt, None).is_err());
        // Weight must be 2-D.
        let v = det(&[8], 5);
        let qv = quantize(&v, QuantConfig::int8_per_channel()).unwrap();
        assert!(quantized_matmul(&ok_x, &qv, None).is_err());
    }

    #[test]
    fn packed_panel_gemm_matches_scalar_quant_path_for_odd_shapes() {
        let schemes = [
            QuantConfig::int8_per_tensor(),
            QuantConfig::int8_per_channel(),
            QuantConfig::int8_affine_per_channel(),
            QuantConfig::new(QuantBits::Int8, QuantGranularity::PerTensor, false),
            QuantConfig::int4_group(16),
            QuantConfig::int4_group(32),
            QuantConfig::int4_affine_group(16),
            QuantConfig::int4_affine_group(32),
            QuantConfig::new(QuantBits::Int4, QuantGranularity::PerTensor, true),
            QuantConfig::new(QuantBits::Int4, QuantGranularity::PerChannel, false),
        ];
        // N covers full panels plus column tails (37 = 2*16+5, 17 = 16+1),
        // exact panels (16) and sub-panel widths (15, 5); M covers the packed
        // threshold (8) and odd row counts; K is not always a multiple of 16
        // and always divisible by the configured group size.
        for cfg in schemes {
            let ks: &[usize] = match cfg.granularity {
                QuantGranularity::Group(g) if g == 32 => &[96, 64],
                QuantGranularity::Group(_) => &[48, 64],
                _ => &[68, 64],
            };
            for &k in ks {
                for n in [37usize, 17, 16, 15, 5] {
                    let w = det(&[n, k], 101 + (n * 7 + k) as u64);
                    let qt = quantize(&w, cfg).unwrap();
                    let dq = qt.dequantize().unwrap();
                    let dq_t = dq.t().unwrap().contiguous();
                    for &m in &[8usize, 9, 17] {
                        let x = det(&[m, k], 202 + (m * 13 + n) as u64);
                        let bias = det(&[n], 303 + n as u64);
                        let reference = nyx_tensor::ops::matmul(&x, &dq_t).unwrap();
                        let y = quantized_matmul(&x, &qt, None).unwrap();
                        assert_eq!(y.shape(), &[m, n]);
                        let md = max_diff(&reference, &y);
                        assert!(
                            md < 5e-3,
                            "{:?} n={} k={} m={}: dequant ref max diff {}",
                            cfg,
                            n,
                            k,
                            m,
                            md
                        );
                        // Compare against the scalar quantized accumulator
                        // used for decode and column tails.
                        let xv = x.to_vec_f32();
                        let yv = y.to_vec_f32();
                        let mut against_scalar = 0.0f32;
                        for r in 0..m {
                            let xrow = &xv[r * k..(r + 1) * k];
                            for nn in 0..n {
                                let want = dot_quant_row(
                                    xrow,
                                    &qt.q,
                                    &qt.scales,
                                    &qt.zero_points,
                                    qt.bits,
                                    qt.granularity,
                                    qt.symmetric,
                                    qt.group_size,
                                    qt.groups_per_row,
                                    k,
                                    nn,
                                );
                                against_scalar =
                                    against_scalar.max((yv[r * n + nn] - want).abs());
                            }
                        }
                        assert!(
                            against_scalar < 5e-3,
                            "{:?} n={} k={} m={}: scalar quant path max diff {}",
                            cfg,
                            n,
                            k,
                            m,
                            against_scalar
                        );
                        // Bias is added identically after either path.
                        let yb = quantized_matmul(&x, &qt, Some(&bias)).unwrap();
                        let ybv = yb.to_vec_f32();
                        let bv = bias.to_vec_f32();
                        for r in 0..m {
                            for nn in 0..n {
                                let want = yv[r * n + nn] + bv[nn];
                                assert!(
                                    (ybv[r * n + nn] - want).abs() < 1e-4,
                                    "{:?}: bias mismatch at {},{}",
                                    cfg,
                                    r,
                                    nn
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_panel_path_handles_three_dimensional_and_permuted_inputs() {
        // 3-D [B, T, K] with B*T >= 8 uses the packed panel GEMM across all
        // leading rows; a transposed (non-contiguous) input is materialised
        // first and gives the same result as its contiguous copy.
        let k = 64usize;
        let n = 35usize;
        let w = det(&[n, k], 411);
        let qt = quantize(&w, QuantConfig::int4_affine_group(32)).unwrap();
        let x = det(&[3, 5, k], 412);
        let y = quantized_matmul(&x, &qt, None).unwrap();
        assert_eq!(y.shape(), &[3, 5, n]);
        let flat = x.reshape(&[15, k]).unwrap();
        let y2 = quantized_matmul(&flat, &qt, None).unwrap();
        let d = max_diff(
            &y.reshape(&[15, n]).unwrap().contiguous(),
            &y2,
        );
        assert!(d < 1e-5, "3-D vs 2-D diff {}", d);
        // Wrong input width is still rejected.
        let xt = x.reshape(&[15, k]).unwrap().t().unwrap(); // [K, 15]
        assert!(quantized_matmul(&xt, &qt, None).is_err());
        // A non-contiguous transposed view [15, k] is materialised by
        // quantized_matmul and matches the contiguous copy.
        let xt_view = det(&[k, 15], 413).t().unwrap();
        assert_eq!(xt_view.shape(), &[15, k]);
        assert!(!xt_view.is_contiguous());
        let yv = quantized_matmul(&xt_view, &qt, None).unwrap();
        let yc = quantized_matmul(&xt_view.contiguous(), &qt, None).unwrap();
        assert!(max_diff(&yv, &yc) < 1e-6);
    }
}
