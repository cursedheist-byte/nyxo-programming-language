//! NYXO native tensor engine.
//!
//! The crate is dependency-free and provides:
//! * a strided, copy-on-write tensor with views, broadcasting and reshaping;
//! * ten numeric data types including IEEE-754 float32/float64, IEEE-754
//!   binary16, bfloat16, signed/unsigned integers and boolean;
//! * 64-byte aligned owned storage (`AlignedVec`);
//! * runtime-dispatched AVX1 f32 kernels with scalar fallback, tiled and
//!   multithreaded matrix multiplication for large shapes;
//! * elementwise, reduction, softmax/log-softmax, activation, normalization,
//!   convolution, pooling and embedding kernels.
//!
//! CPU [`Tensor`] operations always execute on the CPU.  Real GPU execution is
//! provided separately by the [`gpu`] module (dynamically loaded OpenCL 1.1:
//! `GpuContext`/`GpuTensor`, H2D/D2H, streams, event profiling and native
//! kernels).  `Device::Cuda` requests fail explicitly because this build
//! compiles no CUDA kernels; CPU execution is never silently presented as GPU
//! execution.  See `docs/adr/0014-nyxo-gpu-backend.md`.

pub mod cpu;
pub mod gpu;
pub mod nn_ops;
pub mod ops;
pub mod vecmath;

pub use nn_ops::{
    allclose, batch_norm, concat, conv2d, dot_flat, embedding, erf_approx, exp, gelu, layer_norm,
    leaky_relu, log, log_softmax, max_abs_diff, pool2d, relu, rms_norm, sigmoid, silu, softmax,
    softmax_scaled, split, stack, tanh,
};
pub use ops::{
    abs, add, add_scalar, arange, argmax, clamp, compare_scalar, div, div_scalar, dot, equal, eye,
    matmul, matmul_bias, matmul_bias_act, max_all, max_axis, maximum, mean_all, mean_axis, min_all,
    min_axis, minimum, mul, mul_scalar, neg, pow, pow_scalar, rand, randn, scalar_op, sqrt, sub,
    sub_scalar, sum_all, sum_axis, unary_map, BinaryOp, CompareKind, Rng,
};

use std::alloc::{alloc, alloc_zeroed, dealloc, Layout};
use std::collections::HashMap;
use std::fmt;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};

pub use cpu::{
    configured_threads, detect_cpu, dot_f32, dot_f32_scalar, physical_cores, pool_stats,
    probe_cuda, reset_pool_stats, CpuFeatures, CpuInfo, CudaDeviceInfo, CudaProbe, F32UnaryOp,
    PoolStats, ROW_PARALLEL_MIN_ELEMS,
};

/// Alignment of every owned tensor buffer, in bytes.
pub const BUFFER_ALIGNMENT: usize = 64;

/// Tensor numeric data type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F16,
    BF16,
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U32,
    Bool,
}

impl DType {
    pub const ALL: [DType; 11] = [
        DType::F32,
        DType::F64,
        DType::F16,
        DType::BF16,
        DType::I8,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::U8,
        DType::U32,
        DType::Bool,
    ];

    pub fn name(self) -> &'static str {
        match self {
            DType::F16 => "float16",
            DType::BF16 => "bfloat16",
            DType::F32 => "float32",
            DType::F64 => "float64",
            DType::I8 => "int8",
            DType::I16 => "int16",
            DType::I32 => "int32",
            DType::I64 => "int64",
            DType::U8 => "uint8",
            DType::U32 => "uint32",
            DType::Bool => "bool",
        }
    }

    pub fn from_name(name: &str) -> Option<DType> {
        match name.to_ascii_lowercase().as_str() {
            "f16" | "float16" | "half" => Some(DType::F16),
            "bf16" | "bfloat16" => Some(DType::BF16),
            "f32" | "float" | "float32" | "single" => Some(DType::F32),
            "f64" | "double" | "float64" => Some(DType::F64),
            "i8" | "int8" => Some(DType::I8),
            "i16" | "int16" => Some(DType::I16),
            "i32" | "int" | "int32" => Some(DType::I32),
            "i64" | "long" | "int64" => Some(DType::I64),
            "u8" | "uint8" | "byte" => Some(DType::U8),
            "u32" | "uint32" => Some(DType::U32),
            "bool" | "boolean" => Some(DType::Bool),
            _ => None,
        }
    }

    pub fn itemsize(self) -> usize {
        match self {
            DType::F16 | DType::BF16 | DType::I16 => 2,
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::F64 | DType::I64 => 8,
            DType::I8 | DType::U8 | DType::Bool => 1,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, DType::F16 | DType::BF16 | DType::F32 | DType::F64)
    }

    pub fn is_int(self) -> bool {
        matches!(
            self,
            DType::I8 | DType::I16 | DType::I32 | DType::I64 | DType::U8 | DType::U32
        )
    }

    /// Promotion rank used by binary elementwise operations.
    pub fn rank(self) -> u8 {
        match self {
            DType::Bool => 0,
            DType::U8 => 1,
            DType::I8 => 2,
            DType::I16 => 3,
            DType::U32 => 4,
            DType::I32 => 5,
            DType::I64 => 6,
            DType::BF16 => 7,
            DType::F16 => 8,
            DType::F32 => 9,
            DType::F64 => 10,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Where a tensor's data lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu,
    Cuda(usize),
}

impl Device {
    pub fn name(self) -> String {
        match self {
            Device::Cpu => "cpu".to_string(),
            Device::Cuda(i) => format!("cuda:{}", i),
        }
    }

    pub fn parse(name: &str) -> Result<Device> {
        match name.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Device::Cpu),
            s if s == "cuda" || s.starts_with("cuda:") => {
                let probe = cpu::probe_cuda();
                if !probe.available {
                    Err(TensorError::UnsupportedDevice(probe.reason))
                } else {
                    let idx = s
                        .strip_prefix("cuda:")
                        .and_then(|n| n.parse::<usize>().ok())
                        .unwrap_or(0);
                    Ok(Device::Cuda(idx))
                }
            }
            other => Err(TensorError::InvalidArgument(format!(
                "unknown device '{}' (expected cpu, cuda or cuda:N)",
                other
            ))),
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

/// Tensor error type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorError {
    ShapeMismatch(String),
    InvalidArgument(String),
    UnsupportedDType(DType),
    UnsupportedDevice(String),
    IndexOutOfBounds(String),
    Io(String),
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorError::ShapeMismatch(m) => write!(f, "shape error: {}", m),
            TensorError::InvalidArgument(m) => write!(f, "invalid argument: {}", m),
            TensorError::UnsupportedDType(d) => write!(f, "unsupported dtype: {}", d),
            TensorError::UnsupportedDevice(m) => write!(f, "device unavailable: {}", m),
            TensorError::IndexOutOfBounds(m) => write!(f, "index out of bounds: {}", m),
            TensorError::Io(m) => write!(f, "io error: {}", m),
        }
    }
}

impl std::error::Error for TensorError {}

pub type Result<T> = std::result::Result<T, TensorError>;

/// 64-byte aligned, owned, contiguous primitive buffer.
///
/// Only trivially copyable numeric types are used with this container; every
/// element is zero-initialised on allocation, so there is no uninitialised
/// memory to drop.
pub struct AlignedVec<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
    _marker: std::marker::PhantomData<T>,
}

// SAFETY: AlignedVec owns its allocation exclusively and exposes it only
// through slices; T is a primitive numeric type.
unsafe impl<T: Copy + Send> Send for AlignedVec<T> {}
unsafe impl<T: Copy + Sync> Sync for AlignedVec<T> {}

// ---------------------------------------------------------------------------
// Reusable aligned-buffer pool
// ---------------------------------------------------------------------------
//
// Tensor operations allocate a fresh output buffer for every op and drop the
// previous intermediate immediately.  Round-tripping large (>= 64 KiB) blocks
// through the OS allocator on every op forced repeated page faults (~tens of
// microseconds per 128 KiB tensor on Windows), which dominated elementwise
// chains.  Freed buffers are therefore retained in a bounded, exact-size pool
// and reused.  `zeros` always zeroes a recycled block and `uninit` never
// exposes stale contents unless the caller initialises every element.

const DEFAULT_ALLOC_POOL_BYTES: usize = 64 * 1024 * 1024;
const ALLOC_POOL_MAX_BLOCKS_PER_SIZE: usize = 16;

struct BlockPool {
    buckets: HashMap<usize, Vec<*mut u8>>,
    bytes: usize,
    hits: u64,
    misses: u64,
    returns: u64,
    max_bytes: usize,
}

// SAFETY: every stored pointer came from `alloc`/`alloc_zeroed` with
// `BUFFER_ALIGNMENT` and the recorded byte size, and is handed out at most once
// at a time; the pool owns each stored block exclusively.
unsafe impl Send for BlockPool {}

static ALLOC_POOL: OnceLock<Mutex<BlockPool>> = OnceLock::new();

fn alloc_pool() -> &'static Mutex<BlockPool> {
    ALLOC_POOL.get_or_init(|| {
        let max_bytes = std::env::var("NYXO_ALLOC_POOL_BYTES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_ALLOC_POOL_BYTES);
        Mutex::new(BlockPool {
            buckets: HashMap::new(),
            bytes: 0,
            hits: 0,
            misses: 0,
            returns: 0,
            max_bytes,
        })
    })
}

fn block_layout(size: usize) -> Layout {
    Layout::from_size_align(size, BUFFER_ALIGNMENT).expect("valid tensor allocation layout")
}

fn take_block(size: usize, zeroed: bool) -> *mut u8 {
    debug_assert!(size > 0);
    let mut g = match alloc_pool().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(ptr) = g.buckets.get_mut(&size).and_then(|v| v.pop()) {
        g.bytes -= size;
        g.hits += 1;
        drop(g);
        if zeroed {
            // SAFETY: `ptr` is an owned allocation of `size` bytes, exclusively
            // handed to this caller; writing `size` zero bytes initialises it.
            unsafe { std::ptr::write_bytes(ptr, 0, size) };
        }
        return ptr;
    }
    g.misses += 1;
    drop(g);
    let layout = block_layout(size);
    // SAFETY: `size > 0` so the layout has non-zero size.
    let raw = if zeroed {
        unsafe { alloc_zeroed(layout) }
    } else {
        unsafe { alloc(layout) }
    };
    if raw.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    raw
}

fn give_block(ptr: *mut u8, size: usize) {
    debug_assert!(size > 0);
    let mut g = match alloc_pool().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let fits = size <= g.max_bytes
        && g.bytes + size <= g.max_bytes
        && g.buckets
            .get(&size)
            .map_or(true, |v| v.len() < ALLOC_POOL_MAX_BLOCKS_PER_SIZE);
    if fits {
        g.bytes += size;
        g.returns += 1;
        g.buckets.entry(size).or_default().push(ptr);
        return;
    }
    drop(g);
    // SAFETY: `ptr` was allocated by `take_block` with this exact size/layout.
    unsafe { dealloc(ptr, block_layout(size)) };
}

/// Snapshot of the aligned-buffer pool counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocPoolStats {
    pub hits: u64,
    pub misses: u64,
    pub returns: u64,
    pub cached_bytes: usize,
    pub max_bytes: usize,
}

/// Current aligned-buffer pool statistics.
pub fn alloc_pool_stats() -> AllocPoolStats {
    let g = match alloc_pool().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    AllocPoolStats {
        hits: g.hits,
        misses: g.misses,
        returns: g.returns,
        cached_bytes: g.bytes,
        max_bytes: g.max_bytes,
    }
}

/// Reset the hit/miss/return counters (keeps cached blocks).
pub fn reset_alloc_pool_stats() {
    let mut g = match alloc_pool().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    g.hits = 0;
    g.misses = 0;
    g.returns = 0;
}

impl<T: Copy> AlignedVec<T> {
    fn byte_len(len: usize) -> usize {
        len.checked_mul(std::mem::size_of::<T>())
            .expect("tensor allocation size overflow")
    }

    pub fn zeros(len: usize) -> Self {
        if len == 0 {
            return Self {
                ptr: NonNull::dangling(),
                len: 0,
                _marker: std::marker::PhantomData,
            };
        }
        let raw = take_block(Self::byte_len(len), true) as *mut T;
        // SAFETY: `take_block` only returns non-null pointers.
        let ptr = unsafe { NonNull::new_unchecked(raw) };
        Self {
            ptr,
            len,
            _marker: std::marker::PhantomData,
        }
    }

    pub fn from_slice(data: &[T]) -> Self {
        if data.is_empty() {
            return Self::zeros(0);
        }
        // SAFETY: every element is written by `copy_from_slice` before `out` is
        // returned or read.
        let mut out = unsafe { Self::uninit(data.len()) };
        out.as_mut_slice().copy_from_slice(data);
        out
    }

    /// Allocate uninitialised storage for callers whose kernel writes every
    /// element before any read.  Avoids the redundant zero-fill of `zeros` for
    /// large GEMM output buffers.
    ///
    /// # Safety
    /// The caller must initialise every element of the returned buffer before
    /// reading from it or exposing it through a safe API.
    pub unsafe fn uninit(len: usize) -> Self {
        if len == 0 {
            return Self {
                ptr: NonNull::dangling(),
                len: 0,
                _marker: std::marker::PhantomData,
            };
        }
        let raw = take_block(Self::byte_len(len), false) as *mut T;
        // SAFETY: `take_block` only returns non-null pointers.
        let ptr = NonNull::new_unchecked(raw);
        Self {
            ptr,
            len,
            _marker: std::marker::PhantomData,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: ptr is valid for `len` initialised T values.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: unique ownership, ptr is valid for `len` T values.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }

    pub fn alignment(&self) -> usize {
        (self.ptr.as_ptr() as usize) % BUFFER_ALIGNMENT
    }
}

impl<T: Copy> Clone for AlignedVec<T> {
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice())
    }
}

impl<T: Copy> Drop for AlignedVec<T> {
    fn drop(&mut self) {
        if self.len != 0 {
            give_block(self.ptr.as_ptr() as *mut u8, Self::byte_len(self.len));
        }
    }
}

impl<T: Copy> std::ops::Deref for AlignedVec<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy> std::ops::DerefMut for AlignedVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy + fmt::Debug> fmt::Debug for AlignedVec<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "AlignedVec(len={}, align64_rem={})",
            self.len,
            self.alignment()
        )
    }
}

/// Type-erased typed storage.  Each variant owns a 64-byte aligned buffer.
#[derive(Clone)]
pub enum Storage {
    F16(AlignedVec<u16>),
    BF16(AlignedVec<u16>),
    F32(AlignedVec<f32>),
    F64(AlignedVec<f64>),
    I8(AlignedVec<i8>),
    I16(AlignedVec<i16>),
    I32(AlignedVec<i32>),
    I64(AlignedVec<i64>),
    U8(AlignedVec<u8>),
    U32(AlignedVec<u32>),
    Bool(AlignedVec<u8>),
}

impl fmt::Debug for Storage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Storage({}, len={})", self.dtype(), self.len())
    }
}

impl Storage {
    pub fn zeros(dtype: DType, len: usize) -> Storage {
        match dtype {
            DType::F16 => Storage::F16(AlignedVec::zeros(len)),
            DType::BF16 => Storage::BF16(AlignedVec::zeros(len)),
            DType::F32 => Storage::F32(AlignedVec::zeros(len)),
            DType::F64 => Storage::F64(AlignedVec::zeros(len)),
            DType::I8 => Storage::I8(AlignedVec::zeros(len)),
            DType::I16 => Storage::I16(AlignedVec::zeros(len)),
            DType::I32 => Storage::I32(AlignedVec::zeros(len)),
            DType::I64 => Storage::I64(AlignedVec::zeros(len)),
            DType::U8 => Storage::U8(AlignedVec::zeros(len)),
            DType::U32 => Storage::U32(AlignedVec::zeros(len)),
            DType::Bool => Storage::Bool(AlignedVec::zeros(len)),
        }
    }

    /// Build storage from little-endian raw bytes in the given dtype.
    ///
    /// Used by model-format readers (Safetensors, GGUF, ONNX).  The byte length
    /// must equal `len * dtype.itemsize()`; multi-byte values are decoded with
    /// explicit little-endian conversion rather than transmuting the buffer.
    pub fn from_raw_bytes(dtype: DType, bytes: &[u8]) -> Result<Storage> {
        let item = dtype.itemsize();
        if bytes.len() % item != 0 {
            return Err(TensorError::ShapeMismatch(format!(
                "raw byte length {} is not a multiple of {} for {}",
                bytes.len(),
                item,
                dtype.name()
            )));
        }
        let n = bytes.len() / item;
        fn chunks<const N: usize>(bytes: &[u8]) -> Vec<[u8; N]> {
            bytes
                .chunks_exact(N)
                .map(|c| {
                    let mut a = [0u8; N];
                    a.copy_from_slice(c);
                    a
                })
                .collect()
        }
        let st = match dtype {
            DType::F16 => Storage::F16(AlignedVec::from_slice(
                &chunks::<2>(bytes)
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect::<Vec<_>>(),
            )),
            DType::BF16 => Storage::BF16(AlignedVec::from_slice(
                &chunks::<2>(bytes)
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect::<Vec<_>>(),
            )),
            DType::F32 => Storage::F32(AlignedVec::from_slice(
                &chunks::<4>(bytes)
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect::<Vec<_>>(),
            )),
            DType::F64 => Storage::F64(AlignedVec::from_slice(
                &chunks::<8>(bytes)
                    .iter()
                    .map(|c| f64::from_le_bytes(*c))
                    .collect::<Vec<_>>(),
            )),
            DType::I8 => Storage::I8(AlignedVec::from_slice(
                &bytes.iter().map(|&b| b as i8).collect::<Vec<_>>(),
            )),
            DType::I16 => Storage::I16(AlignedVec::from_slice(
                &chunks::<2>(bytes)
                    .iter()
                    .map(|c| i16::from_le_bytes(*c))
                    .collect::<Vec<_>>(),
            )),
            DType::I32 => Storage::I32(AlignedVec::from_slice(
                &chunks::<4>(bytes)
                    .iter()
                    .map(|c| i32::from_le_bytes(*c))
                    .collect::<Vec<_>>(),
            )),
            DType::I64 => Storage::I64(AlignedVec::from_slice(
                &chunks::<8>(bytes)
                    .iter()
                    .map(|c| i64::from_le_bytes(*c))
                    .collect::<Vec<_>>(),
            )),
            DType::U8 => Storage::U8(AlignedVec::from_slice(bytes)),
            DType::U32 => Storage::U32(AlignedVec::from_slice(
                &chunks::<4>(bytes)
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect::<Vec<_>>(),
            )),
            DType::Bool => {
                let mut v = Vec::with_capacity(n);
                for &b in bytes {
                    match b {
                        0 => v.push(0u8),
                        1 => v.push(1u8),
                        _ => {
                            return Err(TensorError::InvalidArgument(format!(
                                "invalid boolean byte {}",
                                b
                            )))
                        }
                    }
                }
                Storage::Bool(AlignedVec::from_slice(&v))
            }
        };
        debug_assert_eq!(st.len(), n);
        Ok(st)
    }

    pub fn dtype(&self) -> DType {
        match self {
            Storage::F16(_) => DType::F16,
            Storage::BF16(_) => DType::BF16,
            Storage::F32(_) => DType::F32,
            Storage::F64(_) => DType::F64,
            Storage::I8(_) => DType::I8,
            Storage::I16(_) => DType::I16,
            Storage::I32(_) => DType::I32,
            Storage::I64(_) => DType::I64,
            Storage::U8(_) => DType::U8,
            Storage::U32(_) => DType::U32,
            Storage::Bool(_) => DType::Bool,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Storage::F16(v) => v.len(),
            Storage::BF16(v) => v.len(),
            Storage::F32(v) => v.len(),
            Storage::F64(v) => v.len(),
            Storage::I8(v) => v.len(),
            Storage::I16(v) => v.len(),
            Storage::I32(v) => v.len(),
            Storage::I64(v) => v.len(),
            Storage::U8(v) => v.len(),
            Storage::U32(v) => v.len(),
            Storage::Bool(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the raw f32 buffer when this storage is F32.
    #[inline]
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Storage::F32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Mutably borrow the raw f32 buffer when this storage is F32.
    #[inline]
    pub fn as_f32_slice_mut(&mut self) -> Option<&mut [f32]> {
        match self {
            Storage::F32(v) => Some(v.as_mut_slice()),
            _ => None,
        }
    }

    /// Borrow the raw f64 buffer when this storage is F64.
    #[inline]
    pub fn as_f64_slice(&self) -> Option<&[f64]> {
        match self {
            Storage::F64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Mutably borrow the raw f64 buffer when this storage is F64.
    #[inline]
    pub fn as_f64_slice_mut(&mut self) -> Option<&mut [f64]> {
        match self {
            Storage::F64(v) => Some(v.as_mut_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn get_f64(&self, i: usize) -> f64 {
        match self {
            Storage::F16(v) => f16_to_f32(v[i]) as f64,
            Storage::BF16(v) => bf16_to_f32(v[i]) as f64,
            Storage::F32(v) => v[i] as f64,
            Storage::F64(v) => v[i],
            Storage::I8(v) => v[i] as f64,
            Storage::I16(v) => v[i] as f64,
            Storage::I32(v) => v[i] as f64,
            Storage::I64(v) => v[i] as f64,
            Storage::U8(v) => v[i] as f64,
            Storage::U32(v) => v[i] as f64,
            Storage::Bool(v) => (v[i] != 0) as i64 as f64,
        }
    }

    #[inline]
    pub fn set_f64(&mut self, i: usize, x: f64) {
        match self {
            Storage::F16(v) => v[i] = f32_to_f16(x as f32),
            Storage::BF16(v) => v[i] = f32_to_bf16(x as f32),
            Storage::F32(v) => v[i] = x as f32,
            Storage::F64(v) => v[i] = x,
            Storage::I8(v) => v[i] = float_to_int(x) as i8,
            Storage::I16(v) => v[i] = float_to_int(x) as i16,
            Storage::I32(v) => v[i] = float_to_int(x) as i32,
            Storage::I64(v) => v[i] = float_to_int(x),
            Storage::U8(v) => v[i] = float_to_int(x) as u8,
            Storage::U32(v) => v[i] = float_to_int(x) as u32,
            Storage::Bool(v) => v[i] = (x != 0.0 && !x.is_nan()) as u8,
        }
    }

    #[inline]
    pub fn get_i64(&self, i: usize) -> i64 {
        match self {
            Storage::F16(v) => f16_to_f32(v[i]) as i64,
            Storage::BF16(v) => bf16_to_f32(v[i]) as i64,
            Storage::F32(v) => v[i] as i64,
            Storage::F64(v) => v[i] as i64,
            Storage::I8(v) => v[i] as i64,
            Storage::I16(v) => v[i] as i64,
            Storage::I32(v) => v[i] as i64,
            Storage::I64(v) => v[i],
            Storage::U8(v) => v[i] as i64,
            Storage::U32(v) => v[i] as i64,
            Storage::Bool(v) => (v[i] != 0) as i64,
        }
    }

    #[inline]
    pub fn set_i64(&mut self, i: usize, x: i64) {
        match self {
            Storage::I8(v) => v[i] = x as i8,
            Storage::I16(v) => v[i] = x as i16,
            Storage::I32(v) => v[i] = x as i32,
            Storage::I64(v) => v[i] = x,
            Storage::U8(v) => v[i] = x as u8,
            Storage::U32(v) => v[i] = x as u32,
            Storage::Bool(v) => v[i] = (x != 0) as u8,
            // Casting an integer into a float tensor goes through f64; for
            // f32/f16/bf16 the normal rounding rules apply.
            Storage::F16(v) => v[i] = f32_to_f16(x as f32),
            Storage::BF16(v) => v[i] = f32_to_bf16(x as f32),
            Storage::F32(v) => v[i] = x as f32,
            Storage::F64(v) => v[i] = x as f64,
        }
    }

    pub fn raw_bytes(&self) -> Vec<u8> {
        match self {
            Storage::F16(v) => v.as_slice().iter().flat_map(|x| x.to_le_bytes()).collect(),
            Storage::BF16(v) => v.as_slice().iter().flat_map(|x| x.to_le_bytes()).collect(),
            Storage::F32(v) => v.as_slice().iter().flat_map(|x| x.to_le_bytes()).collect(),
            Storage::F64(v) => v.as_slice().iter().flat_map(|x| x.to_le_bytes()).collect(),
            Storage::I8(v) => v.as_slice().iter().map(|x| *x as u8).collect(),
            Storage::I16(v) => v.as_slice().iter().flat_map(|x| x.to_le_bytes()).collect(),
            Storage::I32(v) => v.as_slice().iter().flat_map(|x| x.to_le_bytes()).collect(),
            Storage::I64(v) => v.as_slice().iter().flat_map(|x| x.to_le_bytes()).collect(),
            Storage::U8(v) => v.as_slice().to_vec(),
            Storage::U32(v) => v.as_slice().iter().flat_map(|x| x.to_le_bytes()).collect(),
            Storage::Bool(v) => v.as_slice().to_vec(),
        }
    }

    pub fn alignment(&self) -> usize {
        match self {
            Storage::F16(v) => v.alignment(),
            Storage::BF16(v) => v.alignment(),
            Storage::F32(v) => v.alignment(),
            Storage::F64(v) => v.alignment(),
            Storage::I8(v) => v.alignment(),
            Storage::I16(v) => v.alignment(),
            Storage::I32(v) => v.alignment(),
            Storage::I64(v) => v.alignment(),
            Storage::U8(v) => v.alignment(),
            Storage::U32(v) => v.alignment(),
            Storage::Bool(v) => v.alignment(),
        }
    }
}

#[inline]
pub fn float_to_int(x: f64) -> i64 {
    if x.is_nan() {
        0
    } else if x >= i64::MAX as f64 {
        i64::MAX
    } else if x <= i64::MIN as f64 {
        i64::MIN
    } else {
        x.trunc() as i64
    }
}

/// Convert an IEEE-754 binary32 to binary16 bits (round to nearest, ties to
/// even), handling subnormals, infinities and NaN.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        // Inf or NaN (keep a quiet NaN payload).
        let payload = if frac != 0 {
            0x0200 | ((frac >> 13) as u16 & 0x03ff)
        } else {
            0
        };
        return sign | 0x7c00 | payload;
    }
    let mut e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - e) as u32;
        let mut half = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (half & 1) == 1) {
            half += 1;
        }
        return sign | half as u16;
    }
    let mut mant = frac >> 13;
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (mant & 1) == 1) {
        mant += 1;
        if mant == 0x0400 {
            mant = 0;
            e += 1;
            if e >= 31 {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((e as u32) << 10) as u16 | mant as u16
}

/// Convert binary16 bits to binary32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal half: normalise it.
            let mut e = -1i32;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            // After the normalising shifts `m` has its leading bit at bit 10
            // and the value is `(m / 2^10) * 2^(-14 - k)` where `e = -1 - k`;
            // the binary32 exponent field is therefore `127 - 15 + e + 2`.
            sign | (((127 - 15 + e + 2) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | (((exp as i32 - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Convert binary32 to bfloat16 bits (round to nearest, ties to even).
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0 {
        // Preserve NaN payload as a quiet bf16 NaN.
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Convert bfloat16 bits to binary32.
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// A strided, copy-on-write n-dimensional array.
///
/// Views (`transpose`, `slice`, `broadcast_to`) share the same `Arc<Storage>`
/// and keep an offset plus arbitrary strides.  Any in-place mutation goes
/// through `Arc::make_mut`, so a view can never change another tensor's data.
#[derive(Clone)]
pub struct Tensor {
    pub(crate) storage: Arc<Storage>,
    pub(crate) shape: Vec<usize>,
    pub(crate) strides: Vec<usize>,
    pub(crate) offset: usize,
    pub(crate) device: Device,
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Tensor(shape={:?}, dtype={}, device={})",
            self.shape,
            self.dtype(),
            self.device
        )
    }
}

impl Tensor {
    pub(crate) fn from_storage(
        storage: Storage,
        shape: Vec<usize>,
        strides: Vec<usize>,
        offset: usize,
        device: Device,
    ) -> Tensor {
        Tensor {
            storage: Arc::new(storage),
            shape,
            strides,
            offset,
            device,
        }
    }

    /// Build a contiguous tensor from a storage buffer.  The storage length
    /// must equal the product of `shape`.
    pub fn from_storage_checked(storage: Storage, shape: &[usize]) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        if n != storage.len() {
            return Err(TensorError::ShapeMismatch(format!(
                "shape {:?} needs {} elements, storage has {}",
                shape,
                n,
                storage.len()
            )));
        }
        let strides = contiguous_strides(shape);
        Ok(Tensor::from_storage(
            storage,
            shape.to_vec(),
            strides,
            0,
            Device::Cpu,
        ))
    }

    pub fn zeros(shape: &[usize], dtype: DType) -> Tensor {
        let n: usize = shape.iter().product();
        Tensor::from_storage(
            Storage::zeros(dtype, n),
            shape.to_vec(),
            contiguous_strides(shape),
            0,
            Device::Cpu,
        )
    }

    /// Allocate an uninitialised contiguous CPU F32 tensor.
    ///
    /// Kernels that write every output element (for example the fused
    /// elementwise evaluator) use this to avoid the redundant zero-fill and
    /// second-copy of `zeros`/`from_slice_f32`.
    ///
    /// # Safety
    /// The caller must initialise every element through
    /// [`Tensor::as_f32_slice_mut`] before the tensor is read or exposed to
    /// safe code.
    pub unsafe fn uninit_f32(shape: &[usize]) -> Tensor {
        let n: usize = shape.iter().product();
        Tensor::from_storage(
            Storage::F32(AlignedVec::<f32>::uninit(n)),
            shape.to_vec(),
            contiguous_strides(shape),
            0,
            Device::Cpu,
        )
    }

    /// Allocate an uninitialised contiguous CPU F64 tensor.
    ///
    /// # Safety
    /// The caller must initialise every element through
    /// [`Tensor::as_f64_slice_mut`] before the tensor is read or exposed to
    /// safe code.
    pub unsafe fn uninit_f64(shape: &[usize]) -> Tensor {
        let n: usize = shape.iter().product();
        Tensor::from_storage(
            Storage::F64(AlignedVec::<f64>::uninit(n)),
            shape.to_vec(),
            contiguous_strides(shape),
            0,
            Device::Cpu,
        )
    }

    pub fn ones(shape: &[usize], dtype: DType) -> Tensor {
        Tensor::full(shape, 1.0, dtype)
    }

    pub fn full(shape: &[usize], value: f64, dtype: DType) -> Tensor {
        let n: usize = shape.iter().product();
        let storage = match dtype {
            DType::F32 => {
                // SAFETY: every element is initialised by `fill` before the
                // buffer is exposed.
                let mut v = unsafe { AlignedVec::<f32>::uninit(n) };
                v.as_mut_slice().fill(value as f32);
                Storage::F32(v)
            }
            DType::F64 => {
                // SAFETY: as above.
                let mut v = unsafe { AlignedVec::<f64>::uninit(n) };
                v.as_mut_slice().fill(value);
                Storage::F64(v)
            }
            DType::I64 => {
                // SAFETY: as above; matches `Storage::set_f64` conversion.
                let mut v = unsafe { AlignedVec::<i64>::uninit(n) };
                v.as_mut_slice().fill(float_to_int(value));
                Storage::I64(v)
            }
            _ => {
                let mut t = Storage::zeros(dtype, n);
                for i in 0..n {
                    t.set_f64(i, value);
                }
                t
            }
        };
        Tensor::from_storage(
            storage,
            shape.to_vec(),
            contiguous_strides(shape),
            0,
            Device::Cpu,
        )
    }

    pub fn scalar(value: f64, dtype: DType) -> Tensor {
        Tensor::full(&[], value, dtype)
    }

    pub fn from_slice_f32(shape: &[usize], data: &[f32]) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(TensorError::ShapeMismatch(format!(
                "shape {:?} needs {} elements, got {}",
                shape,
                n,
                data.len()
            )));
        }
        Tensor::from_storage_checked(Storage::F32(AlignedVec::from_slice(data)), shape)
    }

    /// Allocate a contiguous CPU F32 tensor whose elements are produced by
    /// `f(index)`.  Every element is written exactly once, so the backing buffer
    /// never needs a redundant zero-fill or intermediate `Vec` copy.
    pub fn from_fn_f32(shape: &[usize], mut f: impl FnMut(usize) -> f32) -> Tensor {
        let n: usize = shape.iter().product();
        // SAFETY: the loop below initialises every element before the buffer is
        // exposed through `Storage::F32`.
        let mut v = unsafe { AlignedVec::<f32>::uninit(n) };
        {
            let out = v.as_mut_slice();
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = f(i);
            }
        }
        Tensor::from_storage(
            Storage::F32(v),
            shape.to_vec(),
            contiguous_strides(shape),
            0,
            Device::Cpu,
        )
    }

    pub fn from_slice_f64(shape: &[usize], data: &[f64]) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(TensorError::ShapeMismatch(format!(
                "shape {:?} needs {} elements, got {}",
                shape,
                n,
                data.len()
            )));
        }
        Tensor::from_storage_checked(Storage::F64(AlignedVec::from_slice(data)), shape)
    }

    pub fn from_slice_i64(shape: &[usize], data: &[i64]) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(TensorError::ShapeMismatch(format!(
                "shape {:?} needs {} elements, got {}",
                shape,
                n,
                data.len()
            )));
        }
        Tensor::from_storage_checked(Storage::I64(AlignedVec::from_slice(data)), shape)
    }

    pub fn from_slice_bool(shape: &[usize], data: &[bool]) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(TensorError::ShapeMismatch(format!(
                "shape {:?} needs {} elements, got {}",
                shape,
                n,
                data.len()
            )));
        }
        let bytes: Vec<u8> = data.iter().map(|b| *b as u8).collect();
        Tensor::from_storage_checked(Storage::Bool(AlignedVec::from_slice(&bytes)), shape)
    }

    /// Build from an `f64` slice with an explicit dtype.
    pub fn from_slice_with_dtype(shape: &[usize], data: &[f64], dtype: DType) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(TensorError::ShapeMismatch(format!(
                "shape {:?} needs {} elements, got {}",
                shape,
                n,
                data.len()
            )));
        }
        let mut storage = Storage::zeros(dtype, n);
        for (i, x) in data.iter().enumerate() {
            storage.set_f64(i, *x);
        }
        Tensor::from_storage_checked(storage, shape)
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    pub fn dtype(&self) -> DType {
        self.storage.dtype()
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Element offset of this view inside its underlying storage.
    pub fn storage_offset(&self) -> usize {
        self.offset
    }

    /// Opaque identity of the underlying storage allocation (pointer
    /// identity).  Used by caches and compiled plans to detect that a tensor
    /// buffer has been replaced; copy-on-write mutations (`set_f64`,
    /// `as_f32_slice_mut`, `fill_`, ...) change this identity when the buffer
    /// is shared, and cloning a `Tensor` reuses the same allocation.
    pub fn storage_identity(&self) -> usize {
        Arc::as_ptr(&self.storage) as usize
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_scalar(&self) -> bool {
        self.shape.is_empty()
    }

    pub fn is_contiguous(&self) -> bool {
        // Allocation-free equivalent of comparing `self.strides` against
        // `contiguous_strides(&self.shape)`: this runs on every op dispatch
        // (including each `as_f32_slice`), so the former temporary `Vec` was
        // a measurable per-call cost on small tensors.
        let mut n = 1usize;
        for &dim in &self.shape {
            n *= dim;
        }
        if n <= 1 {
            return true;
        }
        let mut acc = 1usize;
        for d in (0..self.shape.len()).rev() {
            let dim = self.shape[d];
            if dim != 1 && self.strides[d] != acc {
                return false;
            }
            acc *= dim.max(1);
        }
        true
    }

    /// Byte alignment of the underlying allocation (0 means 64-byte aligned).
    pub fn alignment_remainder(&self) -> usize {
        self.storage.alignment()
    }

    pub(crate) fn storage_mut(&mut self) -> &mut Storage {
        if Arc::strong_count(&self.storage) > 1 {
            // A packed-panel cache entry may be the only extra owner; drop it
            // first so the mutation can proceed in place, and so no cached
            // panels can describe the old contents afterwards.
            crate::ops::invalidate_packed_b_for_storage(Arc::as_ptr(&self.storage) as usize);
        }
        Arc::make_mut(&mut self.storage)
    }

    /// Row-major offset of a multi-index.  Indices must be in bounds.
    #[inline]
    pub fn offset_of(&self, index: &[usize]) -> usize {
        let mut off = self.offset;
        for (i, &idx) in index.iter().enumerate() {
            off += idx * self.strides[i];
        }
        off
    }

    /// Logical index -> storage index with bounds checks.
    pub fn flat_index(&self, index: &[usize]) -> Result<usize> {
        if index.len() != self.shape.len() {
            return Err(TensorError::IndexOutOfBounds(format!(
                "index has {} dimensions, tensor has {}",
                index.len(),
                self.shape.len()
            )));
        }
        let mut off = self.offset;
        for (dim, &idx) in index.iter().enumerate() {
            if idx >= self.shape[dim] {
                return Err(TensorError::IndexOutOfBounds(format!(
                    "index {} out of bounds for axis {} with size {}",
                    idx, dim, self.shape[dim]
                )));
            }
            off += idx * self.strides[dim];
        }
        Ok(off)
    }

    #[inline]
    pub(crate) fn get_f64_flat(&self, flat: usize) -> f64 {
        self.storage.get_f64(flat)
    }

    /// Read logical multi-index element as f64.
    pub fn get_f64(&self, index: &[usize]) -> Result<f64> {
        Ok(self.storage.get_f64(self.flat_index(index)?))
    }

    /// Set logical multi-index element.
    pub fn set_f64(&mut self, index: &[usize], x: f64) -> Result<()> {
        let off = self.flat_index(index)?;
        self.storage_mut().set_f64(off, x);
        Ok(())
    }

    /// Read logical multi-index element as i64.
    pub fn get_i64(&self, index: &[usize]) -> Result<i64> {
        Ok(self.storage.get_i64(self.flat_index(index)?))
    }

    /// Borrow `self` when it is already compact contiguous (contiguous layout,
    /// zero offset, storage length equal to `numel`), otherwise return an owned
    /// contiguous copy.  Kernels that only need a contiguous slice use this to
    /// avoid cloning the tensor header (two `Vec` allocations) on the common
    /// compact case while preserving exactly [`Tensor::contiguous`]'s layout.
    #[inline]
    pub fn compact_cow(&self) -> std::borrow::Cow<'_, Tensor> {
        if self.is_contiguous() && self.offset == 0 && self.storage.len() == self.numel() {
            std::borrow::Cow::Borrowed(self)
        } else {
            std::borrow::Cow::Owned(self.contiguous())
        }
    }

    /// Return a contiguous copy in the same dtype.
    pub fn contiguous(&self) -> Tensor {
        if self.is_contiguous() && self.offset == 0 && self.storage.len() == self.numel() {
            return self.clone();
        }
        let n = self.numel();
        let ndim = self.ndim();
        // Native f32 gather: copies raw values without per-element f64
        // round-trips.  This is the hot path for transposed attention views.
        if let Some(src) = self.storage.as_f32_slice() {
            // SAFETY: `gather_f32` writes every one of the `n` destination
            // elements on all of its paths (and `n == 0` is skipped).
            let mut st = Storage::F32(unsafe { AlignedVec::uninit(n) });
            if n > 0 {
                let dst = st.as_f32_slice_mut().expect("F32 output storage");
                crate::cpu::gather_f32(src, self.offset, &self.shape, &self.strides, dst);
            }
            return Tensor::from_storage(
                st,
                self.shape.clone(),
                contiguous_strides(&self.shape),
                0,
                self.device,
            );
        }
        let mut out = Tensor::zeros(&self.shape, self.dtype());
        if n == 0 {
            return out;
        }
        let mut idx = vec![0usize; ndim];
        for flat in 0..n {
            let mut off = self.offset;
            for d in 0..ndim {
                off += idx[d] * self.strides[d];
            }
            out.storage_mut().set_f64(flat, self.storage.get_f64(off));
            // Advance multi-index.
            for d in (0..ndim).rev() {
                idx[d] += 1;
                if idx[d] < self.shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        out
    }

    /// First logical element as f64, or `None` when the tensor is empty.
    ///
    /// The first row-major logical index is all zeros, so its storage location
    /// is always `self.offset` regardless of strides or view layout.
    #[inline]
    pub fn first_f64(&self) -> Option<f64> {
        if self.numel() == 0 {
            None
        } else {
            Some(self.storage.get_f64(self.offset))
        }
    }

    /// Read all logical elements in row-major order as f64.
    pub fn to_vec_f64(&self) -> Vec<f64> {
        let n = self.numel();
        if n == 0 {
            return Vec::new();
        }
        if self.is_contiguous() {
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(self.storage.get_f64(self.offset + i));
            }
            return out;
        }
        let c = self.contiguous();
        (0..n).map(|i| c.storage.get_f64(i)).collect()
    }

    /// Borrow the contiguous f32 values of this tensor (respecting a view
    /// offset) without copying.  Returns `None` for non-f32 or non-contiguous
    /// tensors.  Callers that need a contiguous layout should call
    /// [`Tensor::contiguous`] first and keep the returned tensor alive.
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        if !self.is_contiguous() {
            return None;
        }
        let n = self.numel();
        let src = self.storage.as_f32_slice()?;
        if self.offset > src.len() || self.offset + n > src.len() {
            return None;
        }
        Some(&src[self.offset..self.offset + n])
    }

    /// Borrow the whole underlying f32 storage buffer, ignoring the tensor's
    /// shape/strides/offset.  Intended for layout-aware kernels that index a
    /// view directly using [`Tensor::shape`], [`Tensor::strides`] and
    /// [`Tensor::storage_offset`].  Returns `None` for non-f32 storage.
    pub fn as_f32_storage_slice(&self) -> Option<&[f32]> {
        self.storage.as_f32_slice()
    }

    /// Borrow the contiguous f64 values of this tensor (respecting a view
    /// offset) without copying.  Returns `None` for non-f64 or non-contiguous
    /// tensors.  Callers that need a contiguous layout should materialise a
    /// copy first and keep it alive.
    pub fn as_f64_slice(&self) -> Option<&[f64]> {
        if !self.is_contiguous() {
            return None;
        }
        let n = self.numel();
        let src = self.storage.as_f64_slice()?;
        if self.offset > src.len() || self.offset + n > src.len() {
            return None;
        }
        Some(&src[self.offset..self.offset + n])
    }

    /// Whether two tensors point at the same underlying allocation (ignoring
    /// view offsets/shapes).  Useful for cheap cache-invalidation checks:
    /// replacing a parameter's storage (or mutating through `Arc::make_mut`)
    /// breaks sharing, while clones of an unchanged tensor keep it.
    pub fn shares_storage_with(&self, other: &Tensor) -> bool {
        std::sync::Arc::ptr_eq(&self.storage, &other.storage)
    }

    /// Writable contiguous f32 slice for a CPU F32 tensor.  Non-compact views
    /// are first materialised into a private contiguous copy.
    pub fn as_f32_slice_mut(&mut self) -> Option<&mut [f32]> {
        if self.dtype() != DType::F32 || self.device != Device::Cpu {
            return None;
        }
        let n = self.numel();
        if !(self.is_contiguous() && self.offset == 0 && self.storage.len() == n) {
            *self = self.contiguous();
        }
        if Arc::strong_count(&self.storage) > 1 {
            crate::ops::invalidate_packed_b_for_storage(Arc::as_ptr(&self.storage) as usize);
        }
        let st = Arc::make_mut(&mut self.storage);
        st.as_f32_slice_mut().map(|s| &mut s[..n])
    }

    /// Writable contiguous f64 slice for a CPU F64 tensor.  Non-compact views
    /// are first materialised into a private contiguous copy.
    pub fn as_f64_slice_mut(&mut self) -> Option<&mut [f64]> {
        if self.dtype() != DType::F64 || self.device != Device::Cpu {
            return None;
        }
        let n = self.numel();
        if !(self.is_contiguous() && self.offset == 0 && self.storage.len() == n) {
            *self = self.contiguous();
        }
        if Arc::strong_count(&self.storage) > 1 {
            crate::ops::invalidate_packed_b_for_storage(Arc::as_ptr(&self.storage) as usize);
        }
        let st = Arc::make_mut(&mut self.storage);
        st.as_f64_slice_mut().map(|s| &mut s[..n])
    }

    pub fn to_vec_f32(&self) -> Vec<f32> {
        if let Some(src) = self.storage.as_f32_slice() {
            let n = self.numel();
            if n == 0 {
                return Vec::new();
            }
            if self.is_contiguous() {
                return src[self.offset..self.offset + n].to_vec();
            }
            let c = self.contiguous();
            return c.storage.as_f32_slice().expect("F32 storage").to_vec();
        }
        self.to_vec_f64().into_iter().map(|x| x as f32).collect()
    }

    pub fn to_vec_i64(&self) -> Vec<i64> {
        let n = self.numel();
        if n == 0 {
            return Vec::new();
        }
        if self.is_contiguous() {
            return (0..n)
                .map(|i| self.storage.get_i64(self.offset + i))
                .collect();
        }
        let c = self.contiguous();
        (0..n).map(|i| c.storage.get_i64(i)).collect()
    }

    pub fn to_vec_bool(&self) -> Vec<bool> {
        self.to_vec_i64().into_iter().map(|x| x != 0).collect()
    }

    /// Scalar extraction: exactly one element.
    /// Little-endian raw bytes of the logical elements in row-major order.
    ///
    /// Exact for every dtype (including F16/BF16 bit patterns and Int64 values
    /// above 2^53) even for non-contiguous views, because no float conversion
    /// is involved.  Used by model-format writers.
    pub fn to_raw_bytes(&self) -> Vec<u8> {
        let n = self.numel();
        if n == 0 {
            return Vec::new();
        }
        let offsets: Option<Vec<usize>> =
            if self.is_contiguous() && self.offset == 0 && self.storage.len() == n {
                None
            } else {
                let mut offs = Vec::with_capacity(n);
                let ndim = self.ndim();
                let mut idx = vec![0usize; ndim];
                for _ in 0..n {
                    let mut off = self.offset;
                    for d in 0..ndim {
                        off += idx[d] * self.strides[d];
                    }
                    offs.push(off);
                    for d in (0..ndim).rev() {
                        idx[d] += 1;
                        if idx[d] < self.shape[d] {
                            break;
                        }
                        idx[d] = 0;
                    }
                }
                Some(offs)
            };
        macro_rules! gather {
            ($v:expr, $t:ty) => {{
                let mut out = Vec::with_capacity(n * std::mem::size_of::<$t>());
                match &offsets {
                    None => {
                        for x in $v.iter().take(n) {
                            out.extend_from_slice(&(*x as $t).to_le_bytes());
                        }
                    }
                    Some(offs) => {
                        for &i in offs {
                            out.extend_from_slice(&($v[i] as $t).to_le_bytes());
                        }
                    }
                }
                out
            }};
        }
        match &*self.storage {
            Storage::F16(v) => gather!(v.as_slice(), u16),
            Storage::BF16(v) => gather!(v.as_slice(), u16),
            Storage::F32(v) => gather!(v.as_slice(), f32),
            Storage::F64(v) => gather!(v.as_slice(), f64),
            Storage::I8(v) => gather!(v.as_slice(), i8),
            Storage::I16(v) => gather!(v.as_slice(), i16),
            Storage::I32(v) => gather!(v.as_slice(), i32),
            Storage::I64(v) => gather!(v.as_slice(), i64),
            Storage::U8(v) => gather!(v.as_slice(), u8),
            Storage::U32(v) => gather!(v.as_slice(), u32),
            Storage::Bool(v) => gather!(v.as_slice(), u8),
        }
    }

    pub fn item_f64(&self) -> Result<f64> {
        if self.numel() != 1 {
            return Err(TensorError::InvalidArgument(format!(
                "only one-element tensors can be converted to a scalar (shape {:?})",
                self.shape
            )));
        }
        Ok(self.get_f64_flat(self.flat_index(&vec![0; self.ndim()])?))
    }

    pub fn item_i64(&self) -> Result<i64> {
        if self.numel() != 1 {
            return Err(TensorError::InvalidArgument(format!(
                "only one-element tensors can be converted to a scalar (shape {:?})",
                self.shape
            )));
        }
        Ok(self
            .storage
            .get_i64(self.flat_index(&vec![0; self.ndim()])?))
    }

    /// Copy with an explicit dtype.
    pub fn cast(&self, dtype: DType) -> Tensor {
        if dtype == self.dtype() {
            return self.clone();
        }
        let n = self.numel();
        let src = self.contiguous();
        // Typed contiguous conversions avoid per-element Storage dispatch and
        // preserve the exact rounding of the generic set_f64/get_i64 paths.
        match (src.storage.as_ref(), dtype) {
            (Storage::Bool(v), DType::F32) => {
                let vals = &v[src.offset..src.offset + n];
                let mut outv = vec![0.0f32; n];
                for i in 0..n {
                    outv[i] = (vals[i] != 0) as i64 as f32;
                }
                return Tensor::from_storage(
                    Storage::F32(AlignedVec::from_slice(&outv)),
                    self.shape.clone(),
                    contiguous_strides(&self.shape),
                    0,
                    Device::Cpu,
                );
            }
            (Storage::Bool(v), DType::F64) => {
                let vals = &v[src.offset..src.offset + n];
                let mut outv = vec![0.0f64; n];
                for i in 0..n {
                    outv[i] = (vals[i] != 0) as i64 as f64;
                }
                return Tensor::from_storage(
                    Storage::F64(AlignedVec::from_slice(&outv)),
                    self.shape.clone(),
                    contiguous_strides(&self.shape),
                    0,
                    Device::Cpu,
                );
            }
            (Storage::F32(v), DType::F64) => {
                let vals = &v[src.offset..src.offset + n];
                let mut outv = vec![0.0f64; n];
                for i in 0..n {
                    outv[i] = vals[i] as f64;
                }
                return Tensor::from_storage(
                    Storage::F64(AlignedVec::from_slice(&outv)),
                    self.shape.clone(),
                    contiguous_strides(&self.shape),
                    0,
                    Device::Cpu,
                );
            }
            (Storage::F64(v), DType::F32) => {
                let vals = &v[src.offset..src.offset + n];
                let mut outv = vec![0.0f32; n];
                for i in 0..n {
                    outv[i] = vals[i] as f32;
                }
                return Tensor::from_storage(
                    Storage::F32(AlignedVec::from_slice(&outv)),
                    self.shape.clone(),
                    contiguous_strides(&self.shape),
                    0,
                    Device::Cpu,
                );
            }
            (Storage::U8(v), DType::F32) => {
                let vals = &v[src.offset..src.offset + n];
                let mut outv = vec![0.0f32; n];
                for i in 0..n {
                    outv[i] = vals[i] as f64 as f32;
                }
                return Tensor::from_storage(
                    Storage::F32(AlignedVec::from_slice(&outv)),
                    self.shape.clone(),
                    contiguous_strides(&self.shape),
                    0,
                    Device::Cpu,
                );
            }
            (Storage::U8(v), DType::F64) => {
                let vals = &v[src.offset..src.offset + n];
                let mut outv = vec![0.0f64; n];
                for i in 0..n {
                    outv[i] = vals[i] as f64;
                }
                return Tensor::from_storage(
                    Storage::F64(AlignedVec::from_slice(&outv)),
                    self.shape.clone(),
                    contiguous_strides(&self.shape),
                    0,
                    Device::Cpu,
                );
            }
            (Storage::I64(v), DType::F64) => {
                let vals = &v[src.offset..src.offset + n];
                let mut outv = vec![0.0f64; n];
                for i in 0..n {
                    outv[i] = vals[i] as f64;
                }
                return Tensor::from_storage(
                    Storage::F64(AlignedVec::from_slice(&outv)),
                    self.shape.clone(),
                    contiguous_strides(&self.shape),
                    0,
                    Device::Cpu,
                );
            }
            _ => {}
        }
        let mut out = Tensor::zeros(&self.shape, dtype);
        for i in 0..n {
            if self.dtype().is_float() {
                out.storage_mut().set_f64(i, src.storage.get_f64(i));
            } else if dtype.is_float() {
                out.storage_mut().set_f64(i, src.storage.get_f64(i));
            } else {
                out.storage_mut().set_i64(i, src.storage.get_i64(i));
            }
        }
        out
    }

    /// Move to a device.  CPU is always available; CUDA fails loudly unless
    /// the compiled backend supports it.
    pub fn to_device(&self, device: Device) -> Result<Tensor> {
        match device {
            Device::Cpu => {
                if self.device == Device::Cpu {
                    Ok(self.clone())
                } else {
                    Ok(self.contiguous())
                }
            }
            Device::Cuda(i) => {
                let probe = cpu::probe_cuda();
                if probe.available {
                    Err(TensorError::UnsupportedDevice(format!(
                        "CUDA device {} transfer is not implemented in this build",
                        i
                    )))
                } else {
                    Err(TensorError::UnsupportedDevice(probe.reason))
                }
            }
        }
    }

    /// Reshape to a new shape (product must match).  Contiguous tensors share
    /// storage; non-contiguous tensors are made contiguous first.
    pub fn reshape(&self, shape: &[usize]) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        if n != self.numel() {
            return Err(TensorError::ShapeMismatch(format!(
                "cannot reshape tensor of shape {:?} ({} elements) to {:?}",
                self.shape,
                self.numel(),
                shape
            )));
        }
        let base = if self.is_contiguous() && self.offset == 0 && self.storage.len() == self.numel()
        {
            self.clone()
        } else if self.is_contiguous() {
            // Keep a contiguous sub-view's storage/offset only if the storage
            // size matches; otherwise copy to a compact buffer.
            self.contiguous()
        } else {
            self.contiguous()
        };
        Ok(Tensor {
            storage: base.storage,
            shape: shape.to_vec(),
            strides: contiguous_strides(shape),
            offset: base.offset,
            device: base.device,
        })
    }

    /// Return a transposed view (dimensions swapped, no copy).
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Tensor> {
        if dim0 >= self.ndim() || dim1 >= self.ndim() {
            return Err(TensorError::InvalidArgument(format!(
                "transpose dimensions {},{} out of range for rank {}",
                dim0,
                dim1,
                self.ndim()
            )));
        }
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape.swap(dim0, dim1);
        strides.swap(dim0, dim1);
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            shape,
            strides,
            offset: self.offset,
            device: self.device,
        })
    }

    /// 2-D transpose convenience (`T`).
    pub fn t(&self) -> Result<Tensor> {
        if self.ndim() != 2 {
            return Err(TensorError::InvalidArgument(format!(
                "T requires a 2-D tensor, got shape {:?}",
                self.shape
            )));
        }
        self.transpose(0, 1)
    }

    /// Permute dimensions (view).
    pub fn permute(&self, axes: &[usize]) -> Result<Tensor> {
        if axes.len() != self.ndim() {
            return Err(TensorError::InvalidArgument(format!(
                "permute needs {} axes, got {}",
                self.ndim(),
                axes.len()
            )));
        }
        let mut seen = vec![false; self.ndim()];
        let mut shape = Vec::with_capacity(self.ndim());
        let mut strides = Vec::with_capacity(self.ndim());
        for &a in axes {
            if a >= self.ndim() || seen[a] {
                return Err(TensorError::InvalidArgument(format!(
                    "invalid permutation {:?} for rank {}",
                    axes,
                    self.ndim()
                )));
            }
            seen[a] = true;
            shape.push(self.shape[a]);
            strides.push(self.strides[a]);
        }
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            shape,
            strides,
            offset: self.offset,
            device: self.device,
        })
    }

    /// Half-open slicing `ranges[dim] = (start, end)`.  Out-of-range bounds
    /// are clamped to the dimension size.
    pub fn slice(&self, ranges: &[(usize, usize)]) -> Result<Tensor> {
        if ranges.len() != self.ndim() {
            return Err(TensorError::InvalidArgument(format!(
                "slice needs {} ranges, got {}",
                self.ndim(),
                ranges.len()
            )));
        }
        let mut shape = Vec::with_capacity(self.ndim());
        let mut strides = Vec::with_capacity(self.ndim());
        let mut offset = self.offset;
        for (d, &(start, end)) in ranges.iter().enumerate() {
            let dim = self.shape[d];
            let s = start.min(dim);
            let e = end.min(dim).max(s);
            shape.push(e - s);
            strides.push(self.strides[d]);
            offset += s * self.strides[d];
        }
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            shape,
            strides,
            offset,
            device: self.device,
        })
    }

    /// Keep a contiguous range of `len` along `dim`.
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Tensor> {
        if dim >= self.ndim() || start + len > self.shape[dim] {
            return Err(TensorError::IndexOutOfBounds(format!(
                "narrow(dim={}, start={}, len={}) out of range for shape {:?}",
                dim, start, len, self.shape
            )));
        }
        let mut shape = self.shape.clone();
        let offset = self.offset + start * self.strides[dim];
        shape[dim] = len;
        // Offset is already adjusted by start; callers must not also slice.
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            shape,
            strides: self.strides.clone(),
            offset,
            device: self.device,
        })
    }

    /// Select a single index along `dim`, removing that dimension.
    pub fn select(&self, dim: usize, index: usize) -> Result<Tensor> {
        if dim >= self.ndim() || index >= self.shape[dim] {
            return Err(TensorError::IndexOutOfBounds(format!(
                "select(dim={}, index={}) out of range for shape {:?}",
                dim, index, self.shape
            )));
        }
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        let offset = self.offset + index * strides[dim];
        shape.remove(dim);
        strides.remove(dim);
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            shape,
            strides,
            offset,
            device: self.device,
        })
    }

    /// Insert a size-1 dimension (view).
    pub fn unsqueeze(&self, dim: usize) -> Result<Tensor> {
        if dim > self.ndim() {
            return Err(TensorError::InvalidArgument(format!(
                "unsqueeze dim {} out of range for rank {}",
                dim,
                self.ndim()
            )));
        }
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape.insert(dim, 1);
        let stride = if dim < strides.len() {
            strides[dim] * self.shape[dim]
        } else {
            1
        };
        strides.insert(dim, stride);
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            shape,
            strides,
            offset: self.offset,
            device: self.device,
        })
    }

    /// Remove all size-1 dimensions (view if no copy needed).
    pub fn squeeze(&self) -> Tensor {
        let mut shape = Vec::new();
        let mut strides = Vec::new();
        for (d, &s) in self.shape.iter().enumerate() {
            if s != 1 {
                shape.push(s);
                strides.push(self.strides[d]);
            }
        }
        Tensor {
            storage: Arc::clone(&self.storage),
            shape,
            strides,
            offset: self.offset,
            device: self.device,
        }
    }

    /// Broadcast to `shape` (view with zero strides) after standard
    /// right-aligned NumPy broadcasting rules.
    pub fn broadcast_to(&self, target: &[usize]) -> Result<Tensor> {
        let out_shape = broadcast_shape(&self.shape, target)?;
        if out_shape != target {
            return Err(TensorError::ShapeMismatch(format!(
                "cannot broadcast shape {:?} to {:?}",
                self.shape, target
            )));
        }
        if target.len() < self.ndim() {
            return Err(TensorError::ShapeMismatch(format!(
                "cannot broadcast shape {:?} to lower-rank {:?}",
                self.shape, target
            )));
        }
        let mut strides = vec![0usize; target.len()];
        let offset = target.len() - self.ndim();
        for d in 0..self.ndim() {
            let td = offset + d;
            if self.shape[d] == target[td] {
                strides[td] = self.strides[d];
            } else if self.shape[d] == 1 {
                strides[td] = 0;
            } else {
                return Err(TensorError::ShapeMismatch(format!(
                    "cannot broadcast shape {:?} to {:?}",
                    self.shape, target
                )));
            }
        }
        Ok(Tensor {
            storage: Arc::clone(&self.storage),
            shape: target.to_vec(),
            strides,
            offset: self.offset,
            device: self.device,
        })
    }

    /// Copy-on-write mutation of one element.
    pub fn fill_(&mut self, value: f64) {
        let n = self.numel();
        if self.is_contiguous() && self.offset == 0 && self.storage.len() == n {
            let st = self.storage_mut();
            for i in 0..n {
                st.set_f64(i, value);
            }
        } else {
            *self = Tensor::full(&self.shape, value, self.dtype());
        }
    }

    /// Clone (deep-copying the storage only when shared is left to Arc).
    pub fn clone_data(&self) -> Tensor {
        let c = self.contiguous();
        Tensor::from_storage(
            (*c.storage).clone(),
            c.shape.clone(),
            c.strides.clone(),
            0,
            c.device,
        )
    }

    /// Iterate logical elements as f64.
    pub fn iter_f64(&self) -> impl Iterator<Item = f64> + '_ {
        let v = self.to_vec_f64();
        v.into_iter()
    }
}

/// Row-major contiguous strides for a shape.
pub fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    let mut acc = 1usize;
    for d in (0..shape.len()).rev() {
        strides[d] = acc;
        acc *= shape[d].max(1);
    }
    strides
}

/// Validate and compute the broadcast result of two shapes.
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let ndim = a.len().max(b.len());
    let mut out = vec![0usize; ndim];
    for i in 0..ndim {
        let da = if i < ndim - a.len() {
            1
        } else {
            a[i - (ndim - a.len())]
        };
        let db = if i < ndim - b.len() {
            1
        } else {
            b[i - (ndim - b.len())]
        };
        if da == db {
            out[i] = da;
        } else if da == 1 {
            out[i] = db;
        } else if db == 1 {
            out[i] = da;
        } else {
            return Err(TensorError::ShapeMismatch(format!(
                "operands could not be broadcast together with shapes {:?} and {:?}",
                a, b
            )));
        }
    }
    Ok(out)
}

/// Type promotion for binary elementwise ops.
pub fn promote_dtype(a: DType, b: DType) -> DType {
    if a == b {
        return a;
    }
    if a == DType::Bool {
        return b;
    }
    if b == DType::Bool {
        return a;
    }
    let a_float = a.is_float();
    let b_float = b.is_float();
    if a_float && !b_float {
        return match a {
            DType::F16 | DType::BF16 => DType::F32,
            other => other,
        };
    }
    if b_float && !a_float {
        return match b {
            DType::F16 | DType::BF16 => DType::F32,
            other => other,
        };
    }
    if a_float && b_float {
        if a == DType::F64 || b == DType::F64 {
            DType::F64
        } else if a == DType::F32 || b == DType::F32 {
            DType::F32
        } else if a == DType::F16 || b == DType::F16 {
            DType::F16
        } else {
            DType::BF16
        }
    } else if a.rank() >= b.rank() {
        a
    } else {
        b
    }
}
