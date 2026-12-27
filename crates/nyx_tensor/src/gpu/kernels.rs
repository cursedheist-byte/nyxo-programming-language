//! OpenCL C kernel sources for the NYXO GPU backend.
//!
//! The sources are written against OpenCL C 1.1 (the level exposed by the
//! reference NVIDIA Fermi driver) and compiled at run time on the selected
//! device with `clBuildProgram`.  No vendor compiler (`nvcc`, `glslc`, ...)
//! is needed.  Kernels use plain scalar loads and explicit local-memory
//! reductions so they port across OpenCL 1.1+ GPUs; no relaxed-math or
//! contraction flags are enabled.

/// Fixed group sizes shared between the kernel source and host launchers.
pub const GEMV_LOCAL: usize = 64;
pub const REDUCE_LOCAL: usize = 256;
pub const REDUCE_CHUNK: usize = REDUCE_LOCAL * 4;
pub const SOFTMAX_LOCAL: usize = 256;
pub const LAYERNORM_LOCAL: usize = 256;
pub const ATTENTION_LOCAL: usize = 64;
pub const ATTENTION_MAX_DIM: usize = ATTENTION_LOCAL * 4;
pub const GEMM_TILE: usize = 16;

/// Names of every kernel defined in [`KERNEL_SOURCE`].
pub const KERNEL_NAMES: &[&str] = &[
    "nyx_fill_f32",
    "nyx_add_f32",
    "nyx_sub_f32",
    "nyx_mul_f32",
    "nyx_add_scalar_f32",
    "nyx_mul_scalar_f32",
    "nyx_relu_f32",
    "nyx_sigmoid_f32",
    "nyx_tanh_f32",
    "nyx_silu_f32",
    "nyx_gelu_f32",
    "nyx_gemm_f32",
    "nyx_gemv_f32",
    "nyx_reduce_sum_stage",
    "nyx_reduce_max_stage",
    "nyx_softmax_f32",
    "nyx_layernorm_f32",
    "nyx_attention_f32",
];

pub const KERNEL_SOURCE: &str = r#"
// ---------------------------------------------------------------------------
// NYXO GPU kernels (OpenCL C 1.1)
// ---------------------------------------------------------------------------
#define NYX_NEG_INF (-3.4028234663852886e+38f)

static float nyx_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + exp(-x));
    } else {
        float e = exp(x);
        return e / (1.0f + e);
    }
}

// Abramowitz & Stegun 7.1.26 erf approximation, identical to nyx_tensor::erf_approx.
static float nyx_erf_approx(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return sign * y;
}

// ---- elementwise ----------------------------------------------------------

__kernel void nyx_fill_f32(__global float* out, int n, float value) {
    int gid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    for (int i = gid; i < n; i += stride) {
        out[i] = value;
    }
}

__kernel void nyx_add_f32(__global const float* a, __global const float* b, __global float* out, int n) {
    int gid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    for (int i = gid; i < n; i += stride) {
        out[i] = a[i] + b[i];
    }
}

__kernel void nyx_sub_f32(__global const float* a, __global const float* b, __global float* out, int n) {
    int gid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    for (int i = gid; i < n; i += stride) {
        out[i] = a[i] - b[i];
    }
}

__kernel void nyx_mul_f32(__global const float* a, __global const float* b, __global float* out, int n) {
    int gid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    for (int i = gid; i < n; i += stride) {
        out[i] = a[i] * b[i];
    }
}

__kernel void nyx_add_scalar_f32(__global const float* a, __global float* out, int n, float s) {
    int gid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    for (int i = gid; i < n; i += stride) {
        out[i] = a[i] + s;
    }
}

__kernel void nyx_mul_scalar_f32(__global const float* a, __global float* out, int n, float s) {
    int gid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    for (int i = gid; i < n; i += stride) {
        out[i] = a[i] * s;
    }
}

__kernel void nyx_relu_f32(__global const float* a, __global float* out, int n) {
    int gid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    for (int i = gid; i < n; i += stride) {
        float x = a[i];
        out[i] = (x > 0.0f) ? x : 0.0f;
    }
}

__kernel void nyx_sigmoid_f32(__global const float* a, __global float* out, int n) {
    int gid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    for (int i = gid; i < n; i += stride) {
        out[i] = nyx_sigmoid(a[i]);
    }
}

__kernel void nyx_tanh_f32(__global const float* a, __global float* out, int n) {
    int gid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    for (int i = gid; i < n; i += stride) {
        out[i] = tanh(a[i]);
    }
}

__kernel void nyx_silu_f32(__global const float* a, __global float* out, int n) {
    int gid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    for (int i = gid; i < n; i += stride) {
        float x = a[i];
        out[i] = x * nyx_sigmoid(x);
    }
}

__kernel void nyx_gelu_f32(__global const float* a, __global float* out, int n, int approximate_tanh) {
    int gid = (int)get_global_id(0);
    int stride = (int)get_global_size(0);
    const float c = 0.7978845608028654f;   // sqrt(2/pi)
    const float inv_sqrt2 = 0.7071067811865476f;
    for (int i = gid; i < n; i += stride) {
        float x = a[i];
        if (approximate_tanh) {
            out[i] = 0.5f * x * (1.0f + tanh(c * (x + 0.044715f * x * x * x)));
        } else {
            out[i] = 0.5f * x * (1.0f + nyx_erf_approx(x * inv_sqrt2));
        }
    }
}

// ---- GEMM: C[M,N] = A[M,K] * B[K,N], row-major, 16x16 local tiles --------

__kernel void nyx_gemm_f32(
    __global const float* A,
    __global const float* B,
    __global float* C,
    int M, int N, int K)
{
    const int lx = (int)get_local_id(0);   // column inside tile (N)
    const int ly = (int)get_local_id(1);   // row inside tile (M)
    const int col_base = (int)get_group_id(0) * 16;
    const int row_base = (int)get_group_id(1) * 16;

    __local float As[16][16];
    __local float Bs[16][16];

    float acc = 0.0f;
    const int tiles = (K + 15) / 16;
    for (int t = 0; t < tiles; ++t) {
        const int k0 = t * 16;
        const int ar = row_base + ly;
        const int ak = k0 + lx;
        As[ly][lx] = (ar < M && ak < K) ? A[(long)ar * K + ak] : 0.0f;
        const int bk = k0 + ly;
        const int bc = col_base + lx;
        Bs[ly][lx] = (bk < K && bc < N) ? B[(long)bk * N + bc] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int p = 0; p < 16; ++p) {
            acc += As[ly][p] * Bs[p][lx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int cr = row_base + ly;
    const int cc = col_base + lx;
    if (cr < M && cc < N) {
        C[(long)cr * N + cc] = acc;
    }
}

// ---- GEMV: y[M] = A[M,N] * x[N]; one 64-thread work-group per row --------

__kernel void nyx_gemv_f32(
    __global const float* A,
    __global const float* x,
    __global float* y,
    int M, int N)
{
    const int row = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    __local float buf[64];
    float acc = 0.0f;
    if (row < M) {
        __global const float* ar = A + (long)row * N;
        for (int i = tid; i < N; i += 64) {
            acc += ar[i] * x[i];
        }
    }
    buf[tid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            buf[tid] += buf[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0 && row < M) {
        y[row] = buf[0];
    }
}

// ---- reductions: each stage maps n inputs to ceil(n / 1024) outputs ------

__kernel void nyx_reduce_sum_stage(
    __global const float* in,
    __global float* out,
    int n)
{
    const int g = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    __local float buf[256];
    const int base = g * 1024;
    float acc = 0.0f;
    for (int j = 0; j < 4; ++j) {
        int i = base + tid + j * 256;
        if (i < n) {
            acc += in[i];
        }
    }
    buf[tid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            buf[tid] += buf[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        out[g] = buf[0];
    }
}

__kernel void nyx_reduce_max_stage(
    __global const float* in,
    __global float* out,
    int n)
{
    const int g = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    __local float buf[256];
    const int base = g * 1024;
    float acc = NYX_NEG_INF;
    for (int j = 0; j < 4; ++j) {
        int i = base + tid + j * 256;
        if (i < n) {
            acc = fmax(acc, in[i]);
        }
    }
    buf[tid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            buf[tid] = fmax(buf[tid], buf[tid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        out[g] = buf[0];
    }
}

// ---- softmax / log-softmax along the last dimension of a [rows, cols] view -

__kernel void nyx_softmax_f32(
    __global const float* x,
    __global float* out,
    int rows, int cols, int do_log)
{
    const int row = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    __local float buf[256];
    if (row >= rows) {
        return;
    }
    __global const float* xr = x + (long)row * cols;
    __global float* orow = out + (long)row * cols;

    float m = NYX_NEG_INF;
    for (int i = tid; i < cols; i += 256) {
        m = fmax(m, xr[i]);
    }
    buf[tid] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            buf[tid] = fmax(buf[tid], buf[tid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mx = buf[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float s = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        s += exp(xr[i] - mx);
    }
    buf[tid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            buf[tid] += buf[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float sum = buf[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (do_log) {
        float lse = mx + log(sum);
        for (int i = tid; i < cols; i += 256) {
            orow[i] = xr[i] - lse;
        }
    } else {
        float inv = 1.0f / sum;
        for (int i = tid; i < cols; i += 256) {
            orow[i] = exp(xr[i] - mx) * inv;
        }
    }
}

// ---- LayerNorm over rows of length cols with affine weight/bias ----------

__kernel void nyx_layernorm_f32(
    __global const float* x,
    __global const float* weight,
    __global const float* bias,
    __global float* out,
    int rows, int cols, float eps)
{
    const int row = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    __local float buf[256];
    if (row >= rows) {
        return;
    }
    __global const float* xr = x + (long)row * cols;
    __global float* orow = out + (long)row * cols;
    float inv_cols = 1.0f / (float)cols;

    float acc = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        acc += xr[i];
    }
    buf[tid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            buf[tid] += buf[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mean = buf[0] * inv_cols;
    barrier(CLK_LOCAL_MEM_FENCE);

    float v = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        float d = xr[i] - mean;
        v += d * d;
    }
    buf[tid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            buf[tid] += buf[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float var = buf[0] * inv_cols;
    float inv_std = 1.0f / sqrt(var + eps);
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int i = tid; i < cols; i += 256) {
        orow[i] = (xr[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

// ---- fused attention: one 64-thread group per (head, query row) ----------
// Online-softmax single-pass attention over head-major [heads, seq, dim]
// tensors.  This is a straightforward fused kernel (not a tiled, IO-aware
// FlashAttention implementation).

__kernel void nyx_attention_f32(
    __global const float* q,
    __global const float* k,
    __global const float* v,
    __global float* out,
    int seq, int seq_kv, int dim, float scale, int causal)
{
    const int group = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const int head = group / seq;
    const int row = group - head * seq;

    __local float rbuf[64];
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    __global const float* qr = q + ((long)head * seq + row) * dim;
    float m = NYX_NEG_INF;
    float l = 0.0f;

    int nkeys = seq_kv;
    if (causal && row + 1 < nkeys) {
        nkeys = row + 1;
    }

    for (int j = 0; j < nkeys; ++j) {
        __global const float* kj = k + ((long)head * seq_kv + j) * dim;
        float dot = 0.0f;
        for (int d = tid; d < dim; d += 64) {
            dot += qr[d] * kj[d];
        }
        rbuf[tid] = dot;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int stride = 32; stride > 0; stride >>= 1) {
            if (tid < stride) {
                rbuf[tid] += rbuf[tid + stride];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float s = rbuf[0] * scale;
        barrier(CLK_LOCAL_MEM_FENCE);

        float new_m = fmax(m, s);
        float alpha = exp(m - new_m);
        float beta = exp(s - new_m);
        l = l * alpha + beta;

        __global const float* vj = v + ((long)head * seq_kv + j) * dim;
        int d0 = tid;
        if (d0 < dim) acc0 = acc0 * alpha + beta * vj[d0];
        int d1 = tid + 64;
        if (d1 < dim) acc1 = acc1 * alpha + beta * vj[d1];
        int d2 = tid + 128;
        if (d2 < dim) acc2 = acc2 * alpha + beta * vj[d2];
        int d3 = tid + 192;
        if (d3 < dim) acc3 = acc3 * alpha + beta * vj[d3];
        m = new_m;
    }

    __global float* orow = out + ((long)head * seq + row) * dim;
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    int d0 = tid;
    if (d0 < dim) orow[d0] = acc0 * inv_l;
    int d1 = tid + 64;
    if (d1 < dim) orow[d1] = acc1 * inv_l;
    int d2 = tid + 128;
    if (d2 < dim) orow[d2] = acc2 * inv_l;
    int d3 = tid + 192;
    if (d3 < dim) orow[d3] = acc3 * inv_l;
}
"#;
