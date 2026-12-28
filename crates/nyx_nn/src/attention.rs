//! Attention kernels for inference.
//!
//! Two implementations of scaled dot-product attention over f32 tensors are
//! provided:
//!
//! * [`reference_attention`] materialises the `[B, H, Tq, S]` score and
//!   probability matrices.  It is deliberately simple and serves as the
//!   numerical reference (and as the "naive" kernel in benchmarks).
//! * [`fused_attention`] is a CPU fused online-softmax kernel (Milakov &
//!   Gimelshein style single-pass softmax): it never materialises the
//!   `Tq x S` score/probability matrices, keeps only `O(D)` running state per
//!   query row and handles grouped-query attention (GQA) plus causal masking
//!   directly.  This is *not* FlashAttention: it is a plain f32 CPU kernel
//!   without tiling into shared memory or Tensor Cores, and is documented as
//!   such.
//!
//! Both kernels use the same GQA head mapping as the autograd transformer:
//! query head `h` reads KV head `h / (Hq / Hkv)`.

use nyx_tensor::cpu::{configured_threads, parallel_for};
use nyx_tensor::{DType, Tensor};

use crate::{NnError, Result};

#[derive(Clone, Copy)]
struct SendConstF32(*const f32);
// SAFETY: the pointer refers to an immutable slice that outlives the job.
unsafe impl Send for SendConstF32 {}
unsafe impl Sync for SendConstF32 {}

#[derive(Clone, Copy)]
struct SendMutF32(*mut f32);
// SAFETY: every task writes a disjoint slice of the output buffer.
unsafe impl Send for SendMutF32 {}
unsafe impl Sync for SendMutF32 {}

struct AttnShape {
    b: usize,
    hq: usize,
    hkv: usize,
    tq: usize,
    s: usize,
    d: usize,
}

fn validate(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
    start_pos: usize,
) -> Result<AttnShape> {
    for (name, t) in [("q", q), ("k", k), ("v", v)] {
        if t.dtype() != DType::F32 {
            return Err(NnError::Invalid(format!(
                "attention '{}' must be f32, got {}",
                name,
                t.dtype().name()
            )));
        }
        if t.ndim() != 4 {
            return Err(NnError::Shape(format!(
                "attention '{}' must be 4-D [B,H,T,D], got {:?}",
                name,
                t.shape()
            )));
        }
    }
    let qs = q.shape();
    let ks = k.shape();
    let vs = v.shape();
    if ks != vs {
        return Err(NnError::Shape(format!(
            "attention k shape {:?} differs from v shape {:?}",
            ks, vs
        )));
    }
    let (b, hq, tq, d) = (qs[0], qs[1], qs[2], qs[3]);
    let (bk, hkv, s, dk) = (ks[0], ks[1], ks[2], ks[3]);
    if bk != b {
        return Err(NnError::Shape(format!(
            "attention batch mismatch: q has {}, k/v has {}",
            b, bk
        )));
    }
    if dk != d {
        return Err(NnError::Shape(format!(
            "attention head_dim mismatch: q has {}, k/v has {}",
            d, dk
        )));
    }
    if hq == 0 || hkv == 0 || hq % hkv != 0 {
        return Err(NnError::Shape(format!(
            "attention requires Hq to be a positive multiple of Hkv, got Hq={} Hkv={}",
            hq, hkv
        )));
    }
    if tq == 0 || d == 0 || b == 0 {
        return Err(NnError::Invalid(
            "attention q must have positive batch, query length and head_dim".to_string(),
        ));
    }
    if s == 0 {
        return Err(NnError::Invalid(
            "attention cannot run with an empty key/value sequence".to_string(),
        ));
    }
    if causal && start_pos + tq > s {
        return Err(NnError::Invalid(format!(
            "causal attention needs S >= start_pos + Tq, got S={} start_pos={} Tq={}",
            s, start_pos, tq
        )));
    }
    Ok(AttnShape {
        b,
        hq,
        hkv,
        tq,
        s,
        d,
    })
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= n {
        a0 += a[i] * b[i];
        a1 += a[i + 1] * b[i + 1];
        a2 += a[i + 2] * b[i + 2];
        a3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = (a0 + a1) + (a2 + a3);
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

/// Naive reference attention: materialises scores/probabilities.
///
/// `q`: `[B, Hq, Tq, D]`, `k`/`v`: `[B, Hkv, S, D]` (f32, contiguous or not).
/// When `causal` is set, query `i` (absolute position `start_pos + i`) attends
/// only to keys `j <= start_pos + i`.  Returns `[B, Hq, Tq, D]` f32.
pub fn reference_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
    start_pos: usize,
) -> Result<Tensor> {
    let sh = validate(q, k, v, causal, start_pos)?;
    let qc = q.contiguous();
    let kc = k.contiguous();
    let vc = v.contiguous();
    let qv = qc.to_vec_f32();
    let kv = kc.to_vec_f32();
    let vv = vc.to_vec_f32();
    let group = sh.hq / sh.hkv;
    let scale = 1.0f32 / (sh.d as f32).sqrt();
    let mut out = vec![0.0f32; sh.b * sh.hq * sh.tq * sh.d];
    let mut scores = Vec::with_capacity(sh.s);
    for bi in 0..sh.b {
        for hi in 0..sh.hq {
            let hk = hi / group;
            for ti in 0..sh.tq {
                let qoff = ((bi * sh.hq + hi) * sh.tq + ti) * sh.d;
                let qrow = &qv[qoff..qoff + sh.d];
                let allowed = if causal {
                    (start_pos + ti + 1).min(sh.s)
                } else {
                    sh.s
                };
                scores.clear();
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..allowed {
                    let koff = ((bi * sh.hkv + hk) * sh.s + j) * sh.d;
                    let s = dot(qrow, &kv[koff..koff + sh.d]) * scale;
                    scores.push(s);
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum;
                let orow = &mut out[qoff..qoff + sh.d];
                for (j, &p) in scores.iter().enumerate() {
                    let w = p * inv;
                    let voff = ((bi * sh.hkv + hk) * sh.s + j) * sh.d;
                    let vrow = &vv[voff..voff + sh.d];
                    for d in 0..sh.d {
                        orow[d] += w * vrow[d];
                    }
                }
            }
        }
    }
    Ok(Tensor::from_slice_f32(&[sh.b, sh.hq, sh.tq, sh.d], &out)?)
}

/// Fused online-softmax attention (single pass, no materialised score matrix).
///
/// Semantics are identical to [`reference_attention`]; results agree to f32
/// rounding.  Work is parallelised across `(batch, head, query)` rows using
/// NYXO's persistent thread pool for sufficiently large shapes.
pub fn fused_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
    start_pos: usize,
) -> Result<Tensor> {
    let sh = validate(q, k, v, causal, start_pos)?;
    let qc = q.contiguous();
    let kc = k.contiguous();
    let vc = v.contiguous();
    let qv = qc.to_vec_f32();
    let kv = kc.to_vec_f32();
    let vv = vc.to_vec_f32();
    let group = sh.hq / sh.hkv;
    let scale = 1.0f32 / (sh.d as f32).sqrt();
    let rows = sh.b * sh.hq * sh.tq;
    let mut out = vec![0.0f32; rows * sh.d];
    let work = rows * sh.s * sh.d;
    let threads = if work >= 131_072 {
        configured_threads().min(rows).max(1)
    } else {
        1
    };
    let q_ptr = SendConstF32(qv.as_ptr());
    let k_ptr = SendConstF32(kv.as_ptr());
    let v_ptr = SendConstF32(vv.as_ptr());
    let o_ptr = SendMutF32(out.as_mut_ptr());
    let task = move |row: usize| {
        let (q_ptr, k_ptr, v_ptr, o_ptr) = (q_ptr, k_ptr, v_ptr, o_ptr);
        let ti = row % sh.tq;
        let bh = row / sh.tq;
        let hi = bh % sh.hq;
        let bi = bh / sh.hq;
        let hk = hi / group;
        let allowed = if causal {
            (start_pos + ti + 1).min(sh.s)
        } else {
            sh.s
        };
        // SAFETY: `qv`, `kv`, `vv` are immutable and outlives this call; each
        // row writes a disjoint `d`-element slice of `out`.
        let qrow = unsafe { std::slice::from_raw_parts(q_ptr.0.add(row * sh.d), sh.d) };
        let kbase = (bi * sh.hkv + hk) * sh.s * sh.d;
        let vbase = kbase;
        let orow = unsafe { std::slice::from_raw_parts_mut(o_ptr.0.add(row * sh.d), sh.d) };
        let mut acc = vec![0.0f32; sh.d];
        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        for j in 0..allowed {
            // SAFETY: `j < allowed <= S`; the slices stay inside k/v.
            let krow = unsafe { std::slice::from_raw_parts(k_ptr.0.add(kbase + j * sh.d), sh.d) };
            let s = dot(qrow, krow) * scale;
            if s > m {
                let alpha = if m == f32::NEG_INFINITY {
                    0.0
                } else {
                    (m - s).exp()
                };
                for a in acc.iter_mut() {
                    *a *= alpha;
                }
                l *= alpha;
                m = s;
            }
            let w = (s - m).exp();
            l += w;
            // SAFETY: same bound as above.
            let vrow = unsafe { std::slice::from_raw_parts(v_ptr.0.add(vbase + j * sh.d), sh.d) };
            for d in 0..sh.d {
                acc[d] += w * vrow[d];
            }
        }
        let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
        for d in 0..sh.d {
            orow[d] = acc[d] * inv;
        }
    };
    if threads <= 1 {
        for r in 0..rows {
            task(r);
        }
    } else {
        parallel_for(rows, threads, task);
    }
    Ok(Tensor::from_slice_f32(&[sh.b, sh.hq, sh.tq, sh.d], &out)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(shape: &[usize], seed: u64) -> Tensor {
        let n: usize = shape.iter().product();
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678;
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

    #[test]
    fn fused_matches_reference_mha_gqa_causal_and_cross() {
        for &(b, hq, hkv, tq, s, d, causal, start) in &[
            (1usize, 2usize, 2usize, 4usize, 4usize, 8usize, true, 0usize),
            (2, 4, 2, 3, 5, 16, true, 2),
            (1, 4, 1, 5, 7, 16, false, 0),
            (2, 2, 1, 1, 9, 32, true, 8),
        ] {
            let q = det(&[b, hq, tq, d], 1);
            let k = det(&[b, hkv, s, d], 2);
            let v = det(&[b, hkv, s, d], 3);
            let r = reference_attention(&q, &k, &v, causal, start).unwrap();
            let f = fused_attention(&q, &k, &v, causal, start).unwrap();
            assert_eq!(r.shape(), f.shape());
            let (rv, fv) = (r.to_vec_f32(), f.to_vec_f32());
            let max_diff = rv
                .iter()
                .zip(fv.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 2e-5,
                "max diff {} for {:?}",
                max_diff,
                (b, hq, hkv, tq, s, d)
            );
        }
    }

    #[test]
    fn attention_validates_shapes_and_causal_bounds() {
        let q = det(&[1, 2, 3, 4], 1);
        let k = det(&[1, 1, 3, 4], 2);
        let v = det(&[1, 1, 3, 4], 3);
        assert!(reference_attention(&q, &k, &v, true, 1).is_err()); // start 1 + 3 > 3
        assert!(fused_attention(&q, &k, &v, false, 0).is_ok());
        let bad = det(&[1, 3, 3, 4], 4); // Hq % Hkv != 0
        assert!(fused_attention(&q, &bad, &bad, false, 0).is_err());
        let wrong_d = det(&[1, 1, 3, 5], 5);
        assert!(fused_attention(&q, &wrong_d, &wrong_d, false, 0).is_err());
        let f64q = Tensor::from_slice_with_dtype(q.shape(), &q.to_vec_f64(), DType::F64).unwrap();
        assert!(fused_attention(&f64q, &k, &v, false, 0).is_err());
    }
}
