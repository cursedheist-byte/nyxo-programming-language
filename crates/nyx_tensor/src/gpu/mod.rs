//! Real GPU backend via a dynamically loaded OpenCL 1.1 runtime.
//!
//! Design (see ADR-0014):
//! * **Zero link-time dependencies.**  `OpenCL.dll` / `libOpenCL.so` is opened
//!   lazily with `LoadLibraryA` / `dlopen`; CPU-only machines never touch it.
//! * **GPU-only discovery.**  `probe_opencl()` enumerates every platform but
//!   only accepts devices of type `CL_DEVICE_TYPE_GPU` with an available
//!   compiler.  CPU OpenCL devices (e.g. Intel's CPU runtime) are listed as
//!   excluded and never used, so "GPU" always means a real GPU execution.
//! * **Runtime kernel compilation.**  OpenCL C sources in [`kernels`] are
//!   compiled on the selected device with `clBuildProgram`; build time is
//!   measured and reported separately.  No `nvcc`/`glslc` toolchain is needed.
//! * **Explicit device boundary.**  Tensors of [`crate::Tensor`] stay on the
//!   CPU; [`GpuContext`]/[`GpuTensor`] own device buffers with RAII cleanup,
//!   explicit H2D/D2H transfers, reusable pooled buffers, per-stream event
//!   profiling and typed errors.  Nothing is ever silently run on the CPU and
//!   reported as GPU; callers that want CPU fallback must ask for it (see
//!   [`GpuContext::open_default`] returning a typed `Unavailable` reason).
//! * **Streams.**  Every stream is an in-order OpenCL command queue.  The
//!   context owns a profiling-enabled default stream; `create_stream` creates
//!   additional queues.  Each enqueue records an event exposed through
//!   `GpuStream::last_event` for kernel/transfer timing.

pub mod cuda;
mod dynlib;
pub mod kernels;
mod opencl;

use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use crate::{DType, Tensor, TensorError};

use self::kernels::*;
use self::opencl::*;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed GPU backend error.  Every OpenCL failure carries the API entry point
/// and numeric `cl_int` code; unavailable hardware/compilers produce
/// `Unavailable`/`Build` with an explicit reason instead of silent fallback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuError {
    Unavailable(String),
    OpenCl { api: &'static str, code: i32 },
    Build { log: String },
    InvalidArgument(String),
    Shape(String),
    UnsupportedDType(String),
}

impl GpuError {
    /// The numeric OpenCL error code, when this error came from an OpenCL call.
    pub fn code(&self) -> Option<i32> {
        match self {
            GpuError::OpenCl { code, .. } => Some(*code),
            _ => None,
        }
    }
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::Unavailable(m) => write!(f, "GPU unavailable: {}", m),
            GpuError::OpenCl { api, code } => write!(
                f,
                "OpenCL call {} failed: {} ({})",
                api,
                opencl::error_name(*code),
                code
            ),
            GpuError::Build { log } => write!(f, "OpenCL kernel build failed: {}", log),
            GpuError::InvalidArgument(m) => write!(f, "invalid GPU argument: {}", m),
            GpuError::Shape(m) => write!(f, "GPU shape error: {}", m),
            GpuError::UnsupportedDType(m) => write!(f, "unsupported GPU dtype: {}", m),
        }
    }
}

impl std::error::Error for GpuError {}

impl From<GpuError> for TensorError {
    fn from(e: GpuError) -> TensorError {
        match e {
            GpuError::Unavailable(m) => TensorError::UnsupportedDevice(m),
            GpuError::Build { log } => {
                TensorError::UnsupportedDevice(format!("OpenCL kernel compilation failed: {}", log))
            }
            GpuError::OpenCl { api, code } => TensorError::InvalidArgument(format!(
                "OpenCL call {} failed: {} ({})",
                api,
                opencl::error_name(code),
                code
            )),
            GpuError::InvalidArgument(m) => TensorError::InvalidArgument(m),
            GpuError::Shape(m) => TensorError::ShapeMismatch(m),
            GpuError::UnsupportedDType(m) => TensorError::InvalidArgument(m),
        }
    }
}

fn ocl(api: &'static str, code: ClInt) -> GpuError {
    GpuError::OpenCl { api, code }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

// ---------------------------------------------------------------------------
// Discovery
// ---------------------------------------------------------------------------

/// Metadata for one OpenCL platform (including platforms that only expose CPU
/// devices, which the GPU backend excludes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenClPlatformInfo {
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub version: String,
    pub devices_gpu: usize,
    pub devices_cpu: usize,
}

/// Metadata for one usable OpenCL GPU device.  `index` is the dense GPU-only
/// index accepted by [`GpuContext::open`] (CPU devices never occupy an index).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenClDeviceInfo {
    pub index: usize,
    pub platform_index: usize,
    pub platform_name: String,
    pub name: String,
    pub vendor: String,
    pub driver_version: String,
    pub device_version: String,
    pub opencl_c_version: String,
    pub compute_units: u32,
    pub max_clock_mhz: u32,
    pub max_work_group_size: usize,
    pub max_work_item_sizes: [usize; 3],
    pub address_bits: u32,
    pub global_memory_bytes: u64,
    pub max_alloc_bytes: u64,
    pub local_memory_bytes: u64,
    pub device_available: bool,
    pub compiler_available: bool,
}

/// Result of probing for OpenCL GPU hardware.  `available` means at least one
/// usable GPU device (available + compiler present) was discovered; actual
/// execution is verified separately by [`GpuContext::verify_execution`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenClProbe {
    pub available: bool,
    pub devices: Vec<OpenClDeviceInfo>,
    pub reason: String,
    pub platforms: Vec<OpenClPlatformInfo>,
    pub excluded_cpu_devices: Vec<String>,
}

fn gpu_disabled_by_env() -> bool {
    match std::env::var("NYXO_DISABLE_GPU") {
        Ok(v) => {
            let t = v.trim();
            t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("yes")
        }
        Err(_) => false,
    }
}

fn cl_info_raw<F: FnMut(usize, *mut c_void, *mut usize) -> ClInt>(mut f: F) -> Option<Vec<u8>> {
    let mut size = 0usize;
    let rc = f(0, ptr::null_mut(), &mut size);
    if rc != CL_SUCCESS || size == 0 {
        return None;
    }
    let mut buf = vec![0u8; size];
    let rc = f(size, buf.as_mut_ptr() as *mut c_void, &mut size);
    if rc != CL_SUCCESS {
        return None;
    }
    Some(buf)
}

fn cstring_from_bytes(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_string()
}

fn read_u32(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 4 {
        return None;
    }
    Some(u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn read_u64(bytes: &[u8]) -> Option<u64> {
    if bytes.len() < 8 {
        return None;
    }
    let mut a = [0u8; 8];
    a.copy_from_slice(&bytes[..8]);
    Some(u64::from_ne_bytes(a))
}

fn read_usize(bytes: &[u8]) -> Option<usize> {
    let w = std::mem::size_of::<usize>();
    if bytes.len() < w {
        return None;
    }
    let mut a = [0u8; std::mem::size_of::<usize>()];
    a.copy_from_slice(&bytes[..w]);
    Some(usize::from_ne_bytes(a))
}

unsafe fn platform_info_string(api: &OpenClApi, platform: ClHandle, param: ClUint) -> Option<String> {
    let raw = cl_info_raw(|sz, p, r| (api.clGetPlatformInfo)(platform, param, sz, p, r))?;
    Some(cstring_from_bytes(&raw))
}

unsafe fn device_info_string(api: &OpenClApi, device: ClHandle, param: ClUint) -> Option<String> {
    let raw = cl_info_raw(|sz, p, r| (api.clGetDeviceInfo)(device, param, sz, p, r))?;
    Some(cstring_from_bytes(&raw))
}

unsafe fn device_u32(api: &OpenClApi, device: ClHandle, param: ClUint) -> Option<u32> {
    let raw = cl_info_raw(|sz, p, r| (api.clGetDeviceInfo)(device, param, sz, p, r))?;
    read_u32(&raw)
}

unsafe fn device_u64(api: &OpenClApi, device: ClHandle, param: ClUint) -> Option<u64> {
    let raw = cl_info_raw(|sz, p, r| (api.clGetDeviceInfo)(device, param, sz, p, r))?;
    read_u64(&raw)
}

unsafe fn device_usize(api: &OpenClApi, device: ClHandle, param: ClUint) -> Option<usize> {
    let raw = cl_info_raw(|sz, p, r| (api.clGetDeviceInfo)(device, param, sz, p, r))?;
    read_usize(&raw)
}

struct RawGpuDevice {
    platform: ClHandle,
    device: ClHandle,
    info: OpenClDeviceInfo,
}

struct Enumeration {
    platforms: Vec<OpenClPlatformInfo>,
    gpus: Vec<RawGpuDevice>,
    excluded_cpu: Vec<String>,
    skipped_gpu: Vec<String>,
}

unsafe fn query_device_info(
    api: &OpenClApi,
    device: ClHandle,
    index: usize,
    platform_index: usize,
    platform_name: &str,
) -> OpenClDeviceInfo {
    let name = device_info_string(api, device, CL_DEVICE_NAME)
        .unwrap_or_else(|| format!("OpenCL GPU {}", index));
    let vendor = device_info_string(api, device, CL_DEVICE_VENDOR).unwrap_or_default();
    let driver_version = device_info_string(api, device, CL_DRIVER_VERSION).unwrap_or_default();
    let device_version = device_info_string(api, device, CL_DEVICE_VERSION).unwrap_or_default();
    let opencl_c_version =
        device_info_string(api, device, CL_DEVICE_OPENCL_C_VERSION).unwrap_or_default();
    let mut work_sizes = [0usize; 3];
    if let Some(raw) = cl_info_raw(|sz, p, r| {
        (api.clGetDeviceInfo)(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, sz, p, r)
    }) {
        let w = std::mem::size_of::<usize>();
        for (i, slot) in work_sizes.iter_mut().enumerate() {
            if raw.len() >= (i + 1) * w {
                if let Some(v) = read_usize(&raw[i * w..(i + 1) * w]) {
                    *slot = v;
                }
            }
        }
    }
    OpenClDeviceInfo {
        index,
        platform_index,
        platform_name: platform_name.to_string(),
        name,
        vendor,
        driver_version,
        device_version,
        opencl_c_version,
        compute_units: device_u32(api, device, CL_DEVICE_MAX_COMPUTE_UNITS).unwrap_or(0),
        max_clock_mhz: device_u32(api, device, CL_DEVICE_MAX_CLOCK_FREQUENCY).unwrap_or(0),
        max_work_group_size: device_usize(api, device, CL_DEVICE_MAX_WORK_GROUP_SIZE).unwrap_or(0),
        max_work_item_sizes: work_sizes,
        address_bits: device_u32(api, device, CL_DEVICE_ADDRESS_BITS).unwrap_or(0),
        global_memory_bytes: device_u64(api, device, CL_DEVICE_GLOBAL_MEM_SIZE).unwrap_or(0),
        max_alloc_bytes: device_u64(api, device, CL_DEVICE_MAX_MEM_ALLOC_SIZE).unwrap_or(0),
        local_memory_bytes: device_u64(api, device, CL_DEVICE_LOCAL_MEM_SIZE).unwrap_or(0),
        device_available: device_u32(api, device, CL_DEVICE_AVAILABLE).unwrap_or(0) != 0,
        compiler_available: device_u32(api, device, CL_DEVICE_COMPILER_AVAILABLE).unwrap_or(0) != 0,
    }
}

/// Enumerate all platforms and their GPU/CPU devices.  GPU devices are listed
/// in dense GPU-only order; CPU devices are recorded as excluded names.
unsafe fn enumerate(api: &OpenClApi) -> Result<Enumeration, String> {
    let mut nplat: ClUint = 0;
    let mut rc = (api.clGetPlatformIDs)(0, ptr::null_mut(), &mut nplat);
    if rc != CL_SUCCESS {
        return Err(format!(
            "clGetPlatformIDs failed: {} ({})",
            opencl::error_name(rc),
            rc
        ));
    }
    let mut plat_handles: Vec<ClHandle> = vec![ptr::null_mut(); nplat as usize];
    if nplat > 0 {
        let mut got: ClUint = 0;
        rc = (api.clGetPlatformIDs)(nplat, plat_handles.as_mut_ptr(), &mut got);
        if rc != CL_SUCCESS {
            return Err(format!(
                "clGetPlatformIDs(list) failed: {} ({})",
                opencl::error_name(rc),
                rc
            ));
        }
        plat_handles.truncate(got as usize);
    }

    let mut platforms = Vec::new();
    let mut gpus = Vec::new();
    let mut excluded_cpu = Vec::new();
    let mut skipped_gpu = Vec::new();

    for (pi, &plat) in plat_handles.iter().enumerate() {
        let pname = platform_info_string(api, plat, CL_PLATFORM_NAME)
            .unwrap_or_else(|| format!("platform {}", pi));
        let pvendor = platform_info_string(api, plat, CL_PLATFORM_VENDOR).unwrap_or_default();
        let pversion = platform_info_string(api, plat, CL_PLATFORM_VERSION).unwrap_or_default();

        let mut gpu_n: ClUint = 0;
        let rc_gpu = (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut gpu_n);
        let gpu_n = if rc_gpu == CL_SUCCESS { gpu_n } else { 0 };
        let mut gpu_handles = vec![ptr::null_mut(); gpu_n as usize];
        if gpu_n > 0 {
            let mut got: ClUint = 0;
            let rc = (api.clGetDeviceIDs)(
                plat,
                CL_DEVICE_TYPE_GPU,
                gpu_n,
                gpu_handles.as_mut_ptr(),
                &mut got,
            );
            if rc != CL_SUCCESS {
                gpu_handles.clear();
            } else {
                gpu_handles.truncate(got as usize);
            }
        }

        let mut cpu_n: ClUint = 0;
        let rc_cpu = (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_CPU, 0, ptr::null_mut(), &mut cpu_n);
        let cpu_n = if rc_cpu == CL_SUCCESS { cpu_n } else { 0 };
        if cpu_n > 0 {
            let mut cpu_handles = vec![ptr::null_mut(); cpu_n as usize];
            let mut got: ClUint = 0;
            let rc = (api.clGetDeviceIDs)(
                plat,
                CL_DEVICE_TYPE_CPU,
                cpu_n,
                cpu_handles.as_mut_ptr(),
                &mut got,
            );
            if rc == CL_SUCCESS {
                for &ch in cpu_handles.iter().take(got as usize) {
                    let name = device_info_string(api, ch, CL_DEVICE_NAME)
                        .unwrap_or_else(|| "OpenCL CPU device".to_string());
                    excluded_cpu.push(format!("{} [platform {}]", name, pname));
                }
            }
        }

        for &dev in &gpu_handles {
            let info = query_device_info(api, dev, gpus.len(), pi, &pname);
            if info.device_available && info.compiler_available {
                gpus.push(RawGpuDevice {
                    platform: plat,
                    device: dev,
                    info,
                });
            } else {
                let why = if !info.compiler_available {
                    "no OpenCL C compiler"
                } else {
                    "device reports CL_DEVICE_AVAILABLE = false"
                };
                skipped_gpu.push(format!("{} [{}: {}]", info.name, pname, why));
            }
        }

        platforms.push(OpenClPlatformInfo {
            index: pi,
            name: pname,
            vendor: pvendor,
            version: pversion,
            devices_gpu: gpu_handles.len(),
            devices_cpu: cpu_n as usize,
        });
    }
    Ok(Enumeration {
        platforms,
        gpus,
        excluded_cpu,
        skipped_gpu,
    })
}

static OPENCL_PROBE: OnceLock<OpenClProbe> = OnceLock::new();

fn probe_opencl_uncached() -> OpenClProbe {
    if gpu_disabled_by_env() {
        return OpenClProbe {
            available: false,
            devices: Vec::new(),
            reason: "GPU backend disabled by NYXO_DISABLE_GPU".to_string(),
            platforms: Vec::new(),
            excluded_cpu_devices: Vec::new(),
        };
    }
    let api = match opencl::api() {
        Ok(a) => a,
        Err(e) => {
            return OpenClProbe {
                available: false,
                devices: Vec::new(),
                reason: format!("OpenCL runtime unavailable: {}", e),
                platforms: Vec::new(),
                excluded_cpu_devices: Vec::new(),
            }
        }
    };
    // SAFETY: enumeration only queries driver metadata using valid handles
    // returned by the OpenCL runtime.
    match unsafe { enumerate(api) } {
        Err(e) => OpenClProbe {
            available: false,
            devices: Vec::new(),
            reason: format!("OpenCL device enumeration failed: {}", e),
            platforms: Vec::new(),
            excluded_cpu_devices: Vec::new(),
        },
        Ok(en) => {
            let devices: Vec<OpenClDeviceInfo> = en.gpus.iter().map(|g| g.info.clone()).collect();
            let mut reason;
            if devices.is_empty() {
                reason = "no usable OpenCL GPU device found".to_string();
                if !en.skipped_gpu.is_empty() {
                    reason.push_str(&format!(
                        "; unusable GPU device(s): {}",
                        en.skipped_gpu.join(", ")
                    ));
                }
                if !en.excluded_cpu.is_empty() {
                    reason.push_str(&format!(
                        "; CPU OpenCL device(s) excluded by the GPU-only backend: {}",
                        en.excluded_cpu.join(", ")
                    ));
                }
                if en.platforms.is_empty() {
                    reason.push_str("; no OpenCL platforms reported");
                }
            } else {
                reason = format!(
                    "{} usable OpenCL GPU device(s) discovered (execution must still be verified per context)",
                    devices.len()
                );
                if !en.excluded_cpu.is_empty() {
                    reason.push_str(&format!(
                        "; CPU OpenCL device(s) excluded: {}",
                        en.excluded_cpu.join(", ")
                    ));
                }
                if !en.skipped_gpu.is_empty() {
                    reason.push_str(&format!(
                        "; skipped unusable GPU device(s): {}",
                        en.skipped_gpu.join(", ")
                    ));
                }
            }
            OpenClProbe {
                available: !devices.is_empty(),
                devices,
                reason,
                platforms: en.platforms,
                excluded_cpu_devices: en.excluded_cpu,
            }
        }
    }
}

/// Probe OpenCL GPU hardware (cached for the process lifetime).
///
/// Only real GPU devices (`CL_DEVICE_TYPE_GPU`) with an available OpenCL C
/// compiler are returned in `devices`; CPU OpenCL devices are reported under
/// `excluded_cpu_devices` and never used.  Set `NYXO_DISABLE_GPU=1` to force
/// the unavailable result (used to exercise explicit CPU fallback).
pub fn probe_opencl() -> OpenClProbe {
    OPENCL_PROBE.get_or_init(probe_opencl_uncached).clone()
}

// ---------------------------------------------------------------------------
// Buffer pool and context
// ---------------------------------------------------------------------------

const MAX_POOLED_BUFFERS: usize = 64;
const MAX_POOLED_BYTES: usize = 256 * 1024 * 1024;

#[derive(Default)]
struct PoolState {
    free: Vec<(usize, usize)>, // (len_bytes, cl_mem)
    pooled_bytes: usize,
    live_buffers: usize,
    live_bytes: usize,
    allocs: u64,
    reuses: u64,
    releases: u64,
}

/// Memory / allocation counters for one GPU context.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuMemoryStats {
    pub live_buffers: usize,
    pub live_bytes: usize,
    pub pooled_buffers: usize,
    pub pooled_bytes: usize,
    /// `clCreateBuffer` calls actually issued.
    pub allocs: u64,
    /// Allocations served from the reuse pool without calling the driver.
    pub reuses: u64,
    /// Buffers released back to the driver (evicted or over pool budget).
    pub releases: u64,
    pub kernels_launched: u64,
    pub bytes_h2d: u64,
    pub bytes_d2h: u64,
}

struct GpuContextInner {
    api: &'static OpenClApi,
    info: OpenClDeviceInfo,
    device: usize,
    context: usize,
    program: usize,
    kernels: Mutex<HashMap<&'static str, usize>>,
    launch_lock: Mutex<()>,
    pool: Mutex<PoolState>,
    build_ms: f64,
    kernels_launched: AtomicU64,
    bytes_h2d: AtomicU64,
    bytes_d2h: AtomicU64,
}

impl fmt::Debug for GpuContextInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuContextInner")
            .field("device", &self.info.name)
            .field("context", &self.context)
            .field("program", &self.program)
            .finish()
    }
}

impl Drop for GpuContextInner {
    fn drop(&mut self) {
        let api = self.api;
        // Release kernels and program before the context.
        {
            let mut ks = lock(&self.kernels);
            for (_, k) in ks.drain() {
                // SAFETY: kernel handles were created from `self.program`.
                unsafe {
                    (api.clReleaseKernel)(k as ClHandle);
                }
            }
        }
        if self.program != 0 {
            // SAFETY: program is owned by this context.
            unsafe {
                (api.clReleaseProgram)(self.program as ClHandle);
            }
        }
        {
            let mut pool = lock(&self.pool);
            for (_, raw) in pool.free.drain(..) {
                // SAFETY: pooled buffers are no longer referenced anywhere.
                unsafe {
                    (api.clReleaseMemObject)(raw as ClHandle);
                }
            }
            pool.pooled_bytes = 0;
        }
        if self.context != 0 {
            // SAFETY: all queues/buffers hold an Arc to this inner and have
            // been dropped before the final Arc drops the context.
            unsafe {
                (api.clReleaseContext)(self.context as ClHandle);
            }
        }
    }
}

impl GpuContextInner {
    fn kernel_handle(&self, name: &'static str) -> Result<usize, GpuError> {
        {
            let ks = lock(&self.kernels);
            if let Some(&k) = ks.get(name) {
                return Ok(k);
            }
        }
        let mut cname = Vec::with_capacity(name.len() + 1);
        cname.extend_from_slice(name.as_bytes());
        cname.push(0);
        let mut rc: ClInt = 0;
        // SAFETY: valid program handle and NUL-terminated kernel name.
        let raw = unsafe {
            (self.api.clCreateKernel)(self.program as ClHandle, cname.as_ptr(), &mut rc)
        };
        if raw.is_null() || rc != CL_SUCCESS {
            return Err(ocl(
                "clCreateKernel",
                if rc == CL_SUCCESS {
                    CL_INVALID_KERNEL_NAME
                } else {
                    rc
                },
            ));
        }
        let mut ks = lock(&self.kernels);
        if let Some(&existing) = ks.get(name) {
            drop(ks);
            // SAFETY: duplicate handle created concurrently; release ours.
            unsafe {
                (self.api.clReleaseKernel)(raw);
            }
            return Ok(existing);
        }
        ks.insert(name, raw as usize);
        Ok(raw as usize)
    }

    fn launch(
        &self,
        stream: &GpuStream,
        name: &'static str,
        global: &[usize],
        local: &[usize],
        args: &[Arg],
    ) -> Result<(), GpuError> {
        if !ptr::eq(self, Arc::as_ptr(&stream.ctx)) {
            return Err(GpuError::InvalidArgument(
                "stream belongs to a different GPU context".to_string(),
            ));
        }
        let kernel = self.kernel_handle(name)?;
        // Serialize argument setup + enqueue for the shared kernel object.
        // OpenCL copies argument values into the command when enqueued while
        // the launch lock is held, so concurrent streams cannot observe a
        // partially-updated argument list.
        let _guard = lock(&self.launch_lock);
        let api = self.api;
        let khandle = kernel as ClHandle;
        for (idx, arg) in args.iter().enumerate() {
            let rc = match *arg {
                Arg::Buf(raw) => {
                    let v: ClHandle = raw as ClHandle;
                    // SAFETY: arg_size matches the kernel parameter (cl_mem).
                    unsafe {
                        (api.clSetKernelArg)(
                            khandle,
                            idx as ClUint,
                            std::mem::size_of::<ClHandle>(),
                            &v as *const ClHandle as *const c_void,
                        )
                    }
                }
                Arg::Int(v) => unsafe {
                    (api.clSetKernelArg)(
                        khandle,
                        idx as ClUint,
                        4,
                        &v as *const i32 as *const c_void,
                    )
                },
                Arg::Float(v) => unsafe {
                    (api.clSetKernelArg)(
                        khandle,
                        idx as ClUint,
                        4,
                        &v as *const f32 as *const c_void,
                    )
                },
            };
            if rc != CL_SUCCESS {
                return Err(ocl("clSetKernelArg", rc));
            }
        }
        let mut ev: ClHandle = ptr::null_mut();
        let dims = global.len() as ClUint;
        let local_ptr = if local.is_empty() {
            ptr::null()
        } else {
            local.as_ptr()
        };
        // SAFETY: global/local slices outlive the call; queue and kernel are
        // valid handles owned by this context.
        let rc = unsafe {
            (api.clEnqueueNDRangeKernel)(
                stream.raw as ClHandle,
                khandle,
                dims,
                ptr::null(),
                global.as_ptr(),
                local_ptr,
                0,
                ptr::null(),
                &mut ev,
            )
        };
        if rc != CL_SUCCESS {
            return Err(ocl("clEnqueueNDRangeKernel", rc));
        }
        if !ev.is_null() {
            stream.record_event(ev as usize);
        }
        self.kernels_launched.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn memory_stats(&self) -> GpuMemoryStats {
        let pool = lock(&self.pool);
        GpuMemoryStats {
            live_buffers: pool.live_buffers,
            live_bytes: pool.live_bytes,
            pooled_buffers: pool.free.len(),
            pooled_bytes: pool.pooled_bytes,
            allocs: pool.allocs,
            reuses: pool.reuses,
            releases: pool.releases,
            kernels_launched: self.kernels_launched.load(Ordering::Relaxed),
            bytes_h2d: self.bytes_h2d.load(Ordering::Relaxed),
            bytes_d2h: self.bytes_d2h.load(Ordering::Relaxed),
        }
    }
}

fn alloc_buffer(ctx: &Arc<GpuContextInner>, len_bytes: usize) -> Result<GpuBuffer, GpuError> {
    if len_bytes == 0 {
        return Ok(GpuBuffer {
            ctx: ctx.clone(),
            raw: 0,
            len_bytes: 0,
        });
    }
    {
        let mut pool = lock(&ctx.pool);
        if let Some(pos) = pool.free.iter().rposition(|&(sz, _)| sz == len_bytes) {
            let (_, raw) = pool.free.swap_remove(pos);
            pool.pooled_bytes = pool.pooled_bytes.saturating_sub(len_bytes);
            pool.reuses += 1;
            pool.live_buffers += 1;
            pool.live_bytes += len_bytes;
            return Ok(GpuBuffer {
                ctx: ctx.clone(),
                raw,
                len_bytes,
            });
        }
    }
    let mut rc: ClInt = 0;
    // SAFETY: valid context handle; asks the driver for a fresh read/write
    // device buffer of `len_bytes` (no host pointer).
    let raw = unsafe {
        (ctx.api.clCreateBuffer)(
            ctx.context as ClHandle,
            CL_MEM_READ_WRITE,
            len_bytes,
            ptr::null_mut(),
            &mut rc,
        )
    };
    if raw.is_null() || rc != CL_SUCCESS {
        return Err(ocl(
            "clCreateBuffer",
            if rc == CL_SUCCESS {
                CL_INVALID_BUFFER_SIZE
            } else {
                rc
            },
        ));
    }
    let mut pool = lock(&ctx.pool);
    pool.allocs += 1;
    pool.live_buffers += 1;
    pool.live_bytes += len_bytes;
    Ok(GpuBuffer {
        ctx: ctx.clone(),
        raw: raw as usize,
        len_bytes,
    })
}

// ---------------------------------------------------------------------------
// Streams and events
// ---------------------------------------------------------------------------

/// A GPU command stream: an in-order OpenCL command queue owned by a context
/// (see [`GpuContext::create_stream`]).  Dropping the stream finishes queued
/// work and releases the queue.
pub struct GpuStream {
    ctx: Arc<GpuContextInner>,
    raw: usize,
    profiling: bool,
    last_event: Mutex<Option<usize>>,
}

impl fmt::Debug for GpuStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuStream")
            .field("profiling", &self.profiling)
            .finish()
    }
}

impl GpuStream {
    /// Whether this stream's queue was created with `CL_QUEUE_PROFILING_ENABLE`.
    pub fn profiling_enabled(&self) -> bool {
        self.profiling
    }

    /// Block until all commands enqueued on this stream have completed.
    pub fn finish(&self) -> Result<(), GpuError> {
        // SAFETY: queue handle is owned by this stream.
        let rc = unsafe { (self.ctx.api.clFinish)(self.raw as ClHandle) };
        if rc != CL_SUCCESS {
            return Err(ocl("clFinish", rc));
        }
        Ok(())
    }

    /// Submit queued commands to the device without waiting for completion.
    pub fn flush(&self) -> Result<(), GpuError> {
        // SAFETY: queue handle is owned by this stream.
        let rc = unsafe { (self.ctx.api.clFlush)(self.raw as ClHandle) };
        if rc != CL_SUCCESS {
            return Err(ocl("clFlush", rc));
        }
        Ok(())
    }

    /// Event for the most recently enqueued command (kernel, H2D or D2H) on
    /// this stream, or `None` if nothing has been enqueued yet.  The returned
    /// [`GpuEvent`] retains the underlying OpenCL event.
    pub fn last_event(&self) -> Option<GpuEvent> {
        let last = lock(&self.last_event);
        let raw = (*last)?;
        // SAFETY: retaining a live event handle before handing it to GpuEvent.
        let rc = unsafe { (self.ctx.api.clRetainEvent)(raw as ClHandle) };
        if rc != CL_SUCCESS {
            return None;
        }
        Some(GpuEvent {
            ctx: self.ctx.clone(),
            raw,
        })
    }

    fn record_event(&self, raw: usize) {
        if raw == 0 {
            return;
        }
        let mut last = lock(&self.last_event);
        if let Some(old) = last.replace(raw) {
            // SAFETY: the stream no longer references the previous event.
            unsafe {
                (self.ctx.api.clReleaseEvent)(old as ClHandle);
            }
        }
    }
}

impl Drop for GpuStream {
    fn drop(&mut self) {
        let api = self.ctx.api;
        // SAFETY: drain the queue before releasing it so no command keeps
        // using buffers after their release, then release our event + queue.
        unsafe {
            (api.clFinish)(self.raw as ClHandle);
        }
        {
            let mut last = lock(&self.last_event);
            if let Some(old) = last.take() {
                unsafe {
                    (api.clReleaseEvent)(old as ClHandle);
                }
            }
        }
        if self.raw != 0 {
            // SAFETY: queue handle is owned exclusively by this stream.
            unsafe {
                (api.clReleaseCommandQueue)(self.raw as ClHandle);
            }
        }
    }
}

/// OpenCL event execution status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventStatus {
    Complete,
    Running,
    Submitted,
    Queued,
    Error(i32),
}

/// OpenCL event profiling timestamps in nanoseconds (device clock domain).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventProfiling {
    pub queued_ns: u64,
    pub submit_ns: u64,
    pub start_ns: u64,
    pub end_ns: u64,
}

impl EventProfiling {
    /// Device execution duration (`end - start`) in nanoseconds.
    pub fn duration_ns(&self) -> u64 {
        self.end_ns.saturating_sub(self.start_ns)
    }
    /// Device execution duration in milliseconds.
    pub fn duration_ms(&self) -> f64 {
        self.duration_ns() as f64 / 1e6
    }
    /// Time between queue submission and the command starting on device.
    pub fn queue_wait_ns(&self) -> u64 {
        self.start_ns.saturating_sub(self.submit_ns)
    }
    /// Time between host enqueue and submission to the device.
    pub fn host_submit_ns(&self) -> u64 {
        self.submit_ns.saturating_sub(self.queued_ns)
    }
}

/// A retained OpenCL event.  Dropping it releases the event handle.
pub struct GpuEvent {
    ctx: Arc<GpuContextInner>,
    raw: usize,
}

impl fmt::Debug for GpuEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuEvent").field("raw", &self.raw).finish()
    }
}

impl GpuEvent {
    /// Wait on the host until this event has completed.
    pub fn wait(&self) -> Result<(), GpuError> {
        let handles = [self.raw as ClHandle];
        // SAFETY: valid event handle; wait list has one element.
        let rc = unsafe { (self.ctx.api.clWaitForEvents)(1, handles.as_ptr()) };
        if rc != CL_SUCCESS {
            return Err(ocl("clWaitForEvents", rc));
        }
        Ok(())
    }

    /// Query command execution status without blocking.
    pub fn status(&self) -> Result<EventStatus, GpuError> {
        let mut status: ClInt = 0;
        let mut size: usize = 0;
        // SAFETY: writes one cl_int into `status`.
        let rc = unsafe {
            (self.ctx.api.clGetEventInfo)(
                self.raw as ClHandle,
                CL_EVENT_COMMAND_EXECUTION_STATUS,
                std::mem::size_of::<ClInt>(),
                &mut status as *mut ClInt as *mut c_void,
                &mut size,
            )
        };
        if rc != CL_SUCCESS {
            return Err(ocl("clGetEventInfo", rc));
        }
        Ok(match status {
            CL_COMPLETE => EventStatus::Complete,
            CL_RUNNING => EventStatus::Running,
            CL_SUBMITTED => EventStatus::Submitted,
            CL_QUEUED => EventStatus::Queued,
            other => EventStatus::Error(other),
        })
    }

    /// Read device-side profiling timestamps.  Requires a queue created with
    /// profiling enabled (the default stream and `create_stream(true)` are);
    /// otherwise OpenCL returns `CL_PROFILING_INFO_NOT_AVAILABLE`.
    pub fn profiling(&self) -> Result<EventProfiling, GpuError> {
        let mut vals = [0u64; 4];
        for (slot, param) in vals.iter_mut().zip([
            CL_PROFILING_COMMAND_QUEUED,
            CL_PROFILING_COMMAND_SUBMIT,
            CL_PROFILING_COMMAND_START,
            CL_PROFILING_COMMAND_END,
        ]) {
            let mut size: usize = 0;
            // SAFETY: writes one cl_ulong (8 bytes) into `slot`.
            let rc = unsafe {
                (self.ctx.api.clGetEventProfilingInfo)(
                    self.raw as ClHandle,
                    param,
                    std::mem::size_of::<u64>(),
                    slot as *mut u64 as *mut c_void,
                    &mut size,
                )
            };
            if rc != CL_SUCCESS {
                return Err(ocl("clGetEventProfilingInfo", rc));
            }
        }
        Ok(EventProfiling {
            queued_ns: vals[0],
            submit_ns: vals[1],
            start_ns: vals[2],
            end_ns: vals[3],
        })
    }
}

impl Drop for GpuEvent {
    fn drop(&mut self) {
        // SAFETY: event was retained for this handle.
        unsafe {
            (self.ctx.api.clReleaseEvent)(self.raw as ClHandle);
        }
    }
}

// ---------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------

/// An OpenCL GPU context with a compiled kernel program, a profiling-enabled
/// default stream and a size-keyed device buffer pool.
pub struct GpuContext {
    // Field order matters: the default stream (queue handle) must be dropped
    // before `inner` releases the OpenCL context.
    default_stream: GpuStream,
    inner: Arc<GpuContextInner>,
}

impl fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuContext")
            .field("device", &self.inner.info.name)
            .finish()
    }
}

/// Result of executing a small real workload on the GPU and comparing it with
/// a host-computed reference.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuSelfTest {
    pub device_name: String,
    pub n: usize,
    pub max_abs_error: f32,
    pub sum_out: f32,
    pub expected_sum: f32,
    pub sum_abs_error: f32,
    /// Device duration of the final reduction kernel (profiling event), ms.
    pub kernel_ms: f64,
    /// Host wall time for upload + add + sum + download, ms.
    pub e2e_ms: f64,
    pub passed: bool,
}

impl GpuContext {
    /// Open the first usable GPU device and compile the kernel program.
    pub fn open_default() -> Result<GpuContext, GpuError> {
        Self::open(0)
    }

    /// Open a specific GPU device (dense GPU-only index from [`probe_opencl`]).
    /// Fails with an explicit reason if no GPU is usable, the OpenCL C
    /// compiler is missing, or the kernel program fails to build.  There is no
    /// hidden CPU fallback; callers decide whether to fall back to CPU.
    pub fn open(device_index: usize) -> Result<GpuContext, GpuError> {
        if gpu_disabled_by_env() {
            return Err(GpuError::Unavailable(
                "GPU backend disabled by NYXO_DISABLE_GPU".to_string(),
            ));
        }
        let api = opencl::api().map_err(GpuError::Unavailable)?;
        // SAFETY: enumeration only reads driver metadata through valid API calls.
        let en = unsafe { enumerate(api) }.map_err(GpuError::Unavailable)?;
        let raw = en
            .gpus
            .iter()
            .find(|g| g.info.index == device_index)
            .ok_or_else(|| {
                GpuError::Unavailable(format!(
                    "OpenCL GPU device {} not found ({} usable GPU device(s) discovered)",
                    device_index,
                    en.gpus.len()
                ))
            })?;
        let info = raw.info.clone();
        if !info.device_available {
            return Err(GpuError::Unavailable(format!(
                "OpenCL GPU device {} ({}) reports CL_DEVICE_AVAILABLE = false",
                device_index, info.name
            )));
        }
        if !info.compiler_available {
            return Err(GpuError::Unavailable(format!(
                "OpenCL GPU device {} ({}) has no OpenCL C compiler; runtime kernel compilation is impossible",
                device_index, info.name
            )));
        }
        // Kernel launch requirements: 256-thread groups for softmax/layernorm/
        // reductions, 256-thread 16x16 GEMM tiles, 64-thread GEMV/attention.
        if info.max_work_group_size < SOFTMAX_LOCAL
            || info.max_work_item_sizes[0] < SOFTMAX_LOCAL
            || info.max_work_item_sizes[1] < GEMM_TILE
        {
            return Err(GpuError::Unavailable(format!(
                "OpenCL GPU device {} ({}) work-group limits (max {} threads, item sizes {:?}) are below the kernel minimum (256 threads, 16x16 tiles)",
                device_index, info.name, info.max_work_group_size, info.max_work_item_sizes
            )));
        }

        let props: [isize; 3] = [CL_CONTEXT_PLATFORM, raw.platform as isize, 0];
        let mut rc: ClInt = 0;
        // SAFETY: properties terminate with 0; one valid device handle.
        let ctx_handle = unsafe {
            (api.clCreateContext)(
                props.as_ptr(),
                1,
                &raw.device,
                ptr::null(),
                ptr::null_mut(),
                &mut rc,
            )
        };
        if ctx_handle.is_null() || rc != CL_SUCCESS {
            return Err(ocl("clCreateContext", rc));
        }
        let mut rc: ClInt = 0;
        // SAFETY: valid context/device handles.
        let queue_handle = unsafe {
            (api.clCreateCommandQueue)(
                ctx_handle,
                raw.device,
                CL_QUEUE_PROFILING_ENABLE,
                &mut rc,
            )
        };
        if queue_handle.is_null() || rc != CL_SUCCESS {
            // SAFETY: clean up the context we just created.
            unsafe {
                (api.clReleaseContext)(ctx_handle);
            }
            return Err(ocl("clCreateCommandQueue", rc));
        }
        let mut rc: ClInt = 0;
        let src_ptr = KERNEL_SOURCE.as_ptr();
        let src_len = KERNEL_SOURCE.len();
        // SAFETY: one source string with explicit byte length.
        let program = unsafe {
            (api.clCreateProgramWithSource)(ctx_handle, 1, &src_ptr, &src_len, &mut rc)
        };
        if program.is_null() || rc != CL_SUCCESS {
            let e = ocl("clCreateProgramWithSource", rc);
            // SAFETY: release handles created above.
            unsafe {
                (api.clReleaseCommandQueue)(queue_handle);
                (api.clReleaseContext)(ctx_handle);
            }
            return Err(e);
        }
        let build_options = "";
        let opts = CString::new(build_options).expect("static build options contain no NUL");
        let t0 = Instant::now();
        // SAFETY: valid program/device handles; options is NUL-terminated.
        let rc = unsafe {
            (api.clBuildProgram)(
                program,
                1,
                &raw.device,
                opts.as_ptr() as *const u8,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if rc != CL_SUCCESS {
            // SAFETY: program and device handles are valid.
            let log = unsafe { build_log(api, program, raw.device) };
            // SAFETY: release handles created above.
            unsafe {
                (api.clReleaseProgram)(program);
                (api.clReleaseCommandQueue)(queue_handle);
                (api.clReleaseContext)(ctx_handle);
            }
            return Err(GpuError::Build {
                log: format!(
                    "clBuildProgram failed: {} ({})\n{}",
                    opencl::error_name(rc),
                    rc,
                    log
                ),
            });
        }
        let inner = Arc::new(GpuContextInner {
            api,
            info,
            device: raw.device as usize,
            context: ctx_handle as usize,
            program: program as usize,
            kernels: Mutex::new(HashMap::new()),
            launch_lock: Mutex::new(()),
            pool: Mutex::new(PoolState::default()),
            build_ms,
            kernels_launched: AtomicU64::new(0),
            bytes_h2d: AtomicU64::new(0),
            bytes_d2h: AtomicU64::new(0),
        });
        let default_stream = GpuStream {
            ctx: inner.clone(),
            raw: queue_handle as usize,
            profiling: true,
            last_event: Mutex::new(None),
        };
        Ok(GpuContext {
            default_stream,
            inner,
        })
    }

    /// Metadata for the device this context runs on.
    pub fn device_info(&self) -> &OpenClDeviceInfo {
        &self.inner.info
    }

    /// Wall time spent in `clBuildProgram` while opening this context, ms.
    pub fn program_build_ms(&self) -> f64 {
        self.inner.build_ms
    }

    /// Build options passed to `clBuildProgram` (currently none: IEEE-compliant
    /// defaults, no relaxed-math or contraction flags).
    pub fn build_options(&self) -> &'static str {
        ""
    }

    /// The profiling-enabled stream owned by this context.
    pub fn default_stream(&self) -> &GpuStream {
        &self.default_stream
    }

    /// Create an additional in-order command queue.  Set `profiling` to false
    /// only when event timing is not needed.
    pub fn create_stream(&self, profiling: bool) -> Result<GpuStream, GpuError> {
        let mut rc: ClInt = 0;
        let props = if profiling {
            CL_QUEUE_PROFILING_ENABLE
        } else {
            0
        };
        // SAFETY: valid context/device handles owned by this context.
        let q = unsafe {
            (self.inner.api.clCreateCommandQueue)(
                self.inner.context as ClHandle,
                self.inner.device as ClHandle,
                props,
                &mut rc,
            )
        };
        if q.is_null() || rc != CL_SUCCESS {
            return Err(ocl("clCreateCommandQueue", rc));
        }
        Ok(GpuStream {
            ctx: self.inner.clone(),
            raw: q as usize,
            profiling,
            last_event: Mutex::new(None),
        })
    }

    /// Snapshot of buffer pool, transfer and kernel counters.
    pub fn memory_stats(&self) -> GpuMemoryStats {
        self.inner.memory_stats()
    }

    /// Upload a contiguous float32 tensor (H2D).  Host tensors of other
    /// dtypes are rejected explicitly; cast to F32 first.
    pub fn upload_f32(
        &self,
        shape: &[usize],
        data: &[f32],
        stream: &GpuStream,
    ) -> Result<GpuTensor, GpuError> {
        check_stream(&self.inner, stream)?;
        let n = checked_numel(shape)?;
        if n != data.len() {
            return Err(GpuError::Shape(format!(
                "shape {:?} needs {} elements, got {}",
                shape,
                n,
                data.len()
            )));
        }
        let buffer = alloc_buffer(&self.inner, n * 4)?;
        if !data.is_empty() {
            buffer.write_f32(stream, data)?;
        }
        Ok(GpuTensor {
            buffer,
            shape: shape.to_vec(),
        })
    }

    /// Upload a CPU [`Tensor`] (H2D).  Supports F32 tensors of any shape,
    /// contiguous or strided (logical row-major order is preserved).
    pub fn upload_tensor(&self, t: &Tensor, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        check_stream(&self.inner, stream)?;
        if t.dtype() != DType::F32 {
            return Err(GpuError::UnsupportedDType(format!(
                "GPU kernels execute float32 only; tensor has dtype {} (cast to float32 explicitly before upload)",
                t.dtype()
            )));
        }
        let data = t.to_vec_f32();
        self.upload_f32(t.shape(), &data, stream)
    }

    /// Download a GPU tensor to host memory (D2H, blocking) and check that it
    /// belongs to this context.
    pub fn download_f32(&self, t: &GpuTensor, stream: &GpuStream) -> Result<Vec<f32>, GpuError> {
        check_stream(&self.inner, stream)?;
        if !Arc::ptr_eq(&self.inner, &t.buffer.ctx) {
            return Err(GpuError::InvalidArgument(
                "tensor belongs to a different GPU context".to_string(),
            ));
        }
        t.to_vec_f32(stream)
    }

    /// Download a GPU tensor as a CPU [`Tensor`] with the same shape (D2H).
    pub fn download_tensor(&self, t: &GpuTensor, stream: &GpuStream) -> Result<Tensor, GpuError> {
        let v = self.download_f32(t, stream)?;
        Tensor::from_slice_f32(t.shape(), &v).map_err(|e| GpuError::Shape(e.to_string()))
    }

    /// Run a small real elementwise + reduction workload on the device and
    /// compare it against a host reference.  Benchmarks and reports call this
    /// before labelling anything as GPU-executed.
    pub fn verify_execution(&self) -> Result<GpuSelfTest, GpuError> {
        let stream = &self.default_stream;
        let n = 4096usize;
        let a: Vec<f32> = (0..n)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.125)
            .collect();
        let b: Vec<f32> = (0..n)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.25)
            .collect();
        let expected: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        let expected_sum: f32 = expected.iter().sum();

        let e2e_start = Instant::now();
        let ga = self.upload_f32(&[n], &a, stream)?;
        let gb = self.upload_f32(&[n], &b, stream)?;
        let gc = ga.add(&gb, stream)?;
        let gsum = gc.sum_all(stream)?;
        let sum_event = stream.last_event();
        let out = self.download_f32(&gc, stream)?;
        let sum_out = self.download_f32(&gsum, stream)?;
        let e2e_ms = e2e_start.elapsed().as_secs_f64() * 1000.0;
        let kernel_ms = match sum_event {
            Some(ev) => {
                ev.wait()?;
                ev.profiling().map(|p| p.duration_ms()).unwrap_or(f64::NAN)
            }
            None => f64::NAN,
        };
        let mut max_abs_error = 0.0f32;
        for (got, want) in out.iter().zip(&expected) {
            let d = (got - want).abs();
            if d.is_nan() {
                max_abs_error = f32::NAN;
                break;
            }
            if d > max_abs_error {
                max_abs_error = d;
            }
        }
        let got_sum = sum_out.first().copied().unwrap_or(f32::NAN);
        let sum_abs_error = (got_sum - expected_sum).abs();
        let passed = out.len() == expected.len()
            && max_abs_error <= 1e-4
            && sum_out.len() == 1
            && sum_abs_error <= expected_sum.abs().max(1.0) * 1e-4;
        Ok(GpuSelfTest {
            device_name: self.inner.info.name.clone(),
            n,
            max_abs_error,
            sum_out: got_sum,
            expected_sum,
            sum_abs_error,
            kernel_ms,
            e2e_ms,
            passed,
        })
    }
}

unsafe fn build_log(api: &OpenClApi, program: ClHandle, device: ClHandle) -> String {
    let mut size = 0usize;
    let rc = (api.clGetProgramBuildInfo)(
        program,
        device,
        CL_PROGRAM_BUILD_LOG,
        0,
        ptr::null_mut(),
        &mut size,
    );
    if rc != CL_SUCCESS || size == 0 {
        return "(no build log)".to_string();
    }
    let mut buf = vec![0u8; size];
    let rc = (api.clGetProgramBuildInfo)(
        program,
        device,
        CL_PROGRAM_BUILD_LOG,
        size,
        buf.as_mut_ptr() as *mut c_void,
        &mut size,
    );
    if rc != CL_SUCCESS {
        return "(failed to read build log)".to_string();
    }
    cstring_from_bytes(&buf).trim().to_string()
}

// ---------------------------------------------------------------------------
// Buffers and tensors
// ---------------------------------------------------------------------------

fn check_stream(ctx: &Arc<GpuContextInner>, stream: &GpuStream) -> Result<(), GpuError> {
    if Arc::ptr_eq(ctx, &stream.ctx) {
        Ok(())
    } else {
        Err(GpuError::InvalidArgument(
            "stream belongs to a different GPU context".to_string(),
        ))
    }
}

fn check_same_ctx(a: &GpuContextInner, b: &GpuContextInner) -> Result<(), GpuError> {
    if ptr::eq(a, b) {
        Ok(())
    } else {
        Err(GpuError::InvalidArgument(
            "tensors belong to different GPU contexts".to_string(),
        ))
    }
}

fn checked_numel(shape: &[usize]) -> Result<usize, GpuError> {
    shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            GpuError::Shape(format!("shape {:?} overflows the element count", shape))
        })
    })
}

fn to_i32(n: usize, what: &str) -> Result<i32, GpuError> {
    i32::try_from(n).map_err(|_| {
        GpuError::InvalidArgument(format!(
            "{} = {} exceeds the 32-bit kernel index limit",
            what, n
        ))
    })
}

/// A device buffer owned by a [`GpuContext`].  Dropping it returns the memory
/// to the context's size-keyed reuse pool (or releases it to the driver when
/// the pool budget is exceeded).  Buffers are not aliased: reuse happens only
/// after the previous owner has been dropped.
pub struct GpuBuffer {
    ctx: Arc<GpuContextInner>,
    raw: usize,
    len_bytes: usize,
}

impl fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuBuffer")
            .field("len_bytes", &self.len_bytes)
            .finish()
    }
}

impl GpuBuffer {
    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    /// Blocking host-to-device copy (H2D).  The slice length must match the
    /// buffer size exactly.  On success the transfer's OpenCL event becomes
    /// `stream.last_event()`.
    pub fn write_f32(&self, stream: &GpuStream, data: &[f32]) -> Result<(), GpuError> {
        check_stream(&self.ctx, stream)?;
        let bytes = data.len().checked_mul(4).ok_or_else(|| {
            GpuError::InvalidArgument("input slice byte length overflows".to_string())
        })?;
        if bytes != self.len_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "write_f32 got {} bytes but buffer holds {} bytes",
                bytes, self.len_bytes
            )));
        }
        if self.len_bytes == 0 {
            return Ok(());
        }
        let mut ev: ClHandle = ptr::null_mut();
        // SAFETY: buffer/queue handles are valid; host slice is readable for
        // `bytes` and blocking=1 keeps it alive until the copy completes.
        let rc = unsafe {
            (self.ctx.api.clEnqueueWriteBuffer)(
                stream.raw as ClHandle,
                self.raw as ClHandle,
                1,
                0,
                bytes,
                data.as_ptr() as *const c_void,
                0,
                ptr::null(),
                &mut ev,
            )
        };
        if rc != CL_SUCCESS {
            return Err(ocl("clEnqueueWriteBuffer", rc));
        }
        stream.record_event(ev as usize);
        self.ctx.bytes_h2d.fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Blocking device-to-host copy (D2H).  The slice length must match the
    /// buffer size exactly.
    pub fn read_f32(&self, stream: &GpuStream, out: &mut [f32]) -> Result<(), GpuError> {
        check_stream(&self.ctx, stream)?;
        let bytes = out.len().checked_mul(4).ok_or_else(|| {
            GpuError::InvalidArgument("output slice byte length overflows".to_string())
        })?;
        if bytes != self.len_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "read_f32 got {} bytes but buffer holds {} bytes",
                bytes, self.len_bytes
            )));
        }
        if self.len_bytes == 0 {
            return Ok(());
        }
        let mut ev: ClHandle = ptr::null_mut();
        // SAFETY: buffer/queue handles are valid; host slice is writable for
        // `bytes` and blocking=1 waits for completion before returning.
        let rc = unsafe {
            (self.ctx.api.clEnqueueReadBuffer)(
                stream.raw as ClHandle,
                self.raw as ClHandle,
                1,
                0,
                bytes,
                out.as_mut_ptr() as *mut c_void,
                0,
                ptr::null(),
                &mut ev,
            )
        };
        if rc != CL_SUCCESS {
            return Err(ocl("clEnqueueReadBuffer", rc));
        }
        stream.record_event(ev as usize);
        self.ctx.bytes_d2h.fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(())
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        if self.raw == 0 {
            return;
        }
        let api = self.ctx.api;
        let mut pool = lock(&self.ctx.pool);
        pool.live_buffers = pool.live_buffers.saturating_sub(1);
        pool.live_bytes = pool.live_bytes.saturating_sub(self.len_bytes);
        if pool.free.len() < MAX_POOLED_BUFFERS
            && pool.pooled_bytes.saturating_add(self.len_bytes) <= MAX_POOLED_BYTES
        {
            pool.free.push((self.len_bytes, self.raw));
            pool.pooled_bytes += self.len_bytes;
        } else {
            pool.releases += 1;
            drop(pool);
            // SAFETY: last owner dropped; no command references this buffer
            // beyond commands the driver itself keeps alive until completion.
            unsafe {
                (api.clReleaseMemObject)(self.raw as ClHandle);
            }
        }
    }
}

/// A float32 tensor stored in GPU device memory.  All operations are executed
/// by OpenCL kernels on the owning context and enqueued on an explicit
/// [`GpuStream`]; results are returned as new `GpuTensor`s (inputs are never
/// modified).
pub struct GpuTensor {
    buffer: GpuBuffer,
    shape: Vec<usize>,
}

impl fmt::Debug for GpuTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuTensor")
            .field("shape", &self.shape)
            .field("bytes", &self.buffer.len_bytes)
            .finish()
    }
}

#[derive(Clone, Copy, Debug)]
enum Arg {
    Buf(usize),
    Int(i32),
    Float(f32),
}

fn elementwise_config(n: usize) -> (usize, usize) {
    let local = if n >= 256 {
        256
    } else if n >= 128 {
        128
    } else if n >= 64 {
        64
    } else if n >= 32 {
        32
    } else if n >= 16 {
        16
    } else {
        1
    };
    let cap = n.min(65_536).max(local);
    let global = ((cap + local - 1) / local) * local;
    (global.max(local), local)
}

fn out_of(shape: &[usize]) -> Vec<usize> {
    shape.to_vec()
}

impl GpuTensor {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn len_bytes(&self) -> usize {
        self.buffer.len_bytes()
    }

    /// Raw device-buffer length in bytes (same as [`GpuTensor::len_bytes`]).
    pub fn dtype(&self) -> DType {
        DType::F32
    }

    fn ctx(&self) -> &Arc<GpuContextInner> {
        &self.buffer.ctx
    }

    fn new_empty(ctx: &Arc<GpuContextInner>, shape: &[usize]) -> Result<GpuTensor, GpuError> {
        let n = checked_numel(shape)?;
        let buffer = alloc_buffer(ctx, n * 4)?;
        Ok(GpuTensor {
            buffer,
            shape: out_of(shape),
        })
    }

    fn launch_fill(&self, out: &GpuBuffer, n: usize, value: f32, stream: &GpuStream) -> Result<(), GpuError> {
        let (global, local) = elementwise_config(n);
        let n32 = to_i32(n, "element count")?;
        self.ctx().launch(
            stream,
            "nyx_fill_f32",
            &[global],
            &[local],
            &[Arg::Buf(out.raw), Arg::Int(n32), Arg::Float(value)],
        )
    }

    // ---- host transfer helpers ---------------------------------------------

    /// Blocking D2H copy of the logical contents to host memory.
    pub fn to_vec_f32(&self, stream: &GpuStream) -> Result<Vec<f32>, GpuError> {
        check_stream(self.ctx(), stream)?;
        let n = self.numel();
        let mut v = vec![0f32; n];
        self.buffer.read_f32(stream, &mut v)?;
        Ok(v)
    }

    /// Blocking D2H copy into a caller-provided host slice (length must equal
    /// `numel()`).  Avoids a fresh allocation per transfer.
    pub fn read_into(&self, out: &mut [f32], stream: &GpuStream) -> Result<(), GpuError> {
        check_stream(self.ctx(), stream)?;
        self.buffer.read_f32(stream, out)
    }

    /// Blocking D2H copy as a CPU [`Tensor`] with the same shape.
    pub fn to_tensor(&self, stream: &GpuStream) -> Result<Tensor, GpuError> {
        let v = self.to_vec_f32(stream)?;
        Tensor::from_slice_f32(&self.shape, &v).map_err(|e| GpuError::Shape(e.to_string()))
    }

    // ---- elementwise binary ------------------------------------------------

    fn binary(
        &self,
        rhs: &GpuTensor,
        kernel: &'static str,
        stream: &GpuStream,
    ) -> Result<GpuTensor, GpuError> {
        let ctx = self.ctx().clone();
        check_stream(&ctx, stream)?;
        check_same_ctx(self.ctx(), rhs.ctx())?;
        if self.shape != rhs.shape {
            return Err(GpuError::Shape(format!(
                "elementwise op requires equal shapes, got {:?} and {:?}",
                self.shape, rhs.shape
            )));
        }
        let n = self.numel();
        if n == 0 {
            return Self::new_empty(&ctx, &self.shape);
        }
        let n32 = to_i32(n, "element count")?;
        let out = alloc_buffer(&ctx, n * 4)?;
        let (global, local) = elementwise_config(n);
        ctx.launch(
            stream,
            kernel,
            &[global],
            &[local],
            &[
                Arg::Buf(self.buffer.raw),
                Arg::Buf(rhs.buffer.raw),
                Arg::Buf(out.raw),
                Arg::Int(n32),
            ],
        )?;
        Ok(GpuTensor {
            buffer: out,
            shape: out_of(&self.shape),
        })
    }

    fn unary(
        &self,
        kernel: &'static str,
        extra: &[Arg],
        stream: &GpuStream,
    ) -> Result<GpuTensor, GpuError> {
        let ctx = self.ctx().clone();
        check_stream(&ctx, stream)?;
        let n = self.numel();
        if n == 0 {
            return Self::new_empty(&ctx, &self.shape);
        }
        let n32 = to_i32(n, "element count")?;
        let out = alloc_buffer(&ctx, n * 4)?;
        let (global, local) = elementwise_config(n);
        let mut args = Vec::with_capacity(4 + extra.len());
        args.push(Arg::Buf(self.buffer.raw));
        args.push(Arg::Buf(out.raw));
        args.push(Arg::Int(n32));
        args.extend_from_slice(extra);
        ctx.launch(stream, kernel, &[global], &[local], &args)?;
        Ok(GpuTensor {
            buffer: out,
            shape: out_of(&self.shape),
        })
    }

    /// Elementwise `self + rhs` (equal shapes required).
    pub fn add(&self, rhs: &GpuTensor, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        self.binary(rhs, "nyx_add_f32", stream)
    }
    /// Elementwise `self - rhs` (equal shapes required).
    pub fn sub(&self, rhs: &GpuTensor, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        self.binary(rhs, "nyx_sub_f32", stream)
    }
    /// Elementwise `self * rhs` (equal shapes required).
    pub fn mul(&self, rhs: &GpuTensor, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        self.binary(rhs, "nyx_mul_f32", stream)
    }
    /// Elementwise `self + scalar`.
    pub fn add_scalar(&self, s: f32, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        self.unary("nyx_add_scalar_f32", &[Arg::Float(s)], stream)
    }
    /// Elementwise `self * scalar`.
    pub fn mul_scalar(&self, s: f32, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        self.unary("nyx_mul_scalar_f32", &[Arg::Float(s)], stream)
    }
    /// Elementwise ReLU (`max(x, 0)`).
    pub fn relu(&self, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        self.unary("nyx_relu_f32", &[], stream)
    }
    /// Elementwise logistic sigmoid (numerically stable).
    pub fn sigmoid(&self, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        self.unary("nyx_sigmoid_f32", &[], stream)
    }
    /// Elementwise hyperbolic tangent.
    pub fn tanh(&self, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        self.unary("nyx_tanh_f32", &[], stream)
    }
    /// Elementwise SiLU (`x * sigmoid(x)`).
    pub fn silu(&self, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        self.unary("nyx_silu_f32", &[], stream)
    }
    /// Elementwise GELU; `approximate_tanh = false` uses the same
    /// Abramowitz–Stegun erf approximation as the CPU tensor kernel.
    pub fn gelu(&self, approximate_tanh: bool, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        self.unary(
            "nyx_gelu_f32",
            &[Arg::Int(if approximate_tanh { 1 } else { 0 })],
            stream,
        )
    }

    // ---- GEMM / GEMV -------------------------------------------------------

    /// 2-D matrix multiplication `[M, K] x [K, N] -> [M, N]` using a tiled
    /// 16x16 local-memory OpenCL GEMM kernel.
    pub fn matmul(&self, rhs: &GpuTensor, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        let ctx = self.ctx().clone();
        check_stream(&ctx, stream)?;
        check_same_ctx(self.ctx(), rhs.ctx())?;
        if self.shape.len() != 2 || rhs.shape.len() != 2 {
            return Err(GpuError::Shape(format!(
                "GPU matmul expects 2-D tensors, got {:?} and {:?}",
                self.shape, rhs.shape
            )));
        }
        let (m, k) = (self.shape[0], self.shape[1]);
        let (k2, n) = (rhs.shape[0], rhs.shape[1]);
        if k != k2 {
            return Err(GpuError::Shape(format!(
                "matmul inner dimensions differ: {:?} x {:?}",
                self.shape, rhs.shape
            )));
        }
        let out_shape = [m, n];
        if m == 0 || n == 0 {
            return Self::new_empty(&ctx, &out_shape);
        }
        let total = checked_numel(&out_shape)?;
        let out = alloc_buffer(&ctx, total * 4)?;
        if k == 0 {
            // Empty inner dimension: the sum over K is zero.
            self.launch_fill(&out, total, 0.0, stream)?;
        } else {
            let m32 = to_i32(m, "M")?;
            let n32 = to_i32(n, "N")?;
            let k32 = to_i32(k, "K")?;
            let global = [
                ((n + GEMM_TILE - 1) / GEMM_TILE) * GEMM_TILE,
                ((m + GEMM_TILE - 1) / GEMM_TILE) * GEMM_TILE,
            ];
            let local = [GEMM_TILE, GEMM_TILE];
            ctx.launch(
                stream,
                "nyx_gemm_f32",
                &global,
                &local,
                &[
                    Arg::Buf(self.buffer.raw),
                    Arg::Buf(rhs.buffer.raw),
                    Arg::Buf(out.raw),
                    Arg::Int(m32),
                    Arg::Int(n32),
                    Arg::Int(k32),
                ],
            )?;
        }
        Ok(GpuTensor {
            buffer: out,
            shape: out_shape.to_vec(),
        })
    }

    /// Matrix-vector product `[M, K] x [K] -> [M]` using a row-per-work-group
    /// GEMV kernel.
    pub fn gemv(&self, x: &GpuTensor, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        let ctx = self.ctx().clone();
        check_stream(&ctx, stream)?;
        check_same_ctx(self.ctx(), x.ctx())?;
        if self.shape.len() != 2 {
            return Err(GpuError::Shape(format!(
                "GPU gemv expects a 2-D matrix, got {:?}",
                self.shape
            )));
        }
        let (m, k) = (self.shape[0], self.shape[1]);
        if x.shape.len() != 1 || x.shape[0] != k {
            return Err(GpuError::Shape(format!(
                "GPU gemv expects a [{}] vector, got {:?}",
                k, x.shape
            )));
        }
        let out_shape = [m];
        if m == 0 {
            return Self::new_empty(&ctx, &out_shape);
        }
        let out = alloc_buffer(&ctx, m * 4)?;
        if k == 0 {
            self.launch_fill(&out, m, 0.0, stream)?;
        } else {
            let m32 = to_i32(m, "M")?;
            let k32 = to_i32(k, "K")?;
            let groups = to_i32(m, "M")? as usize;
            ctx.launch(
                stream,
                "nyx_gemv_f32",
                &[groups * GEMV_LOCAL],
                &[GEMV_LOCAL],
                &[
                    Arg::Buf(self.buffer.raw),
                    Arg::Buf(x.buffer.raw),
                    Arg::Buf(out.raw),
                    Arg::Int(m32),
                    Arg::Int(k32),
                ],
            )?;
        }
        Ok(GpuTensor {
            buffer: out,
            shape: out_shape.to_vec(),
        })
    }

    // ---- reductions --------------------------------------------------------

    fn reduce_stage(
        &self,
        stage_kernel: &'static str,
        stream: &GpuStream,
    ) -> Result<(Arc<GpuContextInner>, GpuBuffer), GpuError> {
        let ctx = self.ctx().clone();
        check_stream(&ctx, stream)?;
        let n = self.numel();
        if n == 0 {
            return Err(GpuError::InvalidArgument(format!(
                "{} called on an empty GPU tensor",
                stage_kernel
            )));
        }
        let mut src_raw = self.buffer.raw;
        let mut src_n = n;
        let mut keep_alive: Vec<GpuBuffer> = Vec::new();
        loop {
            let groups = (src_n + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
            let src_n32 = to_i32(src_n, "reduction length")?;
            if groups == 1 {
                let result = alloc_buffer(&ctx, 4)?;
                ctx.launch(
                    stream,
                    stage_kernel,
                    &[REDUCE_LOCAL],
                    &[REDUCE_LOCAL],
                    &[Arg::Buf(src_raw), Arg::Buf(result.raw), Arg::Int(src_n32)],
                )?;
                return Ok((ctx, result));
            }
            let tmp = alloc_buffer(&ctx, groups * 4)?;
            ctx.launch(
                stream,
                stage_kernel,
                &[groups * REDUCE_LOCAL],
                &[REDUCE_LOCAL],
                &[Arg::Buf(src_raw), Arg::Buf(tmp.raw), Arg::Int(src_n32)],
            )?;
            src_raw = tmp.raw;
            src_n = groups;
            keep_alive.push(tmp);
        }
    }

    /// Sum of all elements, returned as a scalar GPU tensor (shape `[]`).
    /// Empty tensors produce `0.0`.
    pub fn sum_all(&self, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        let ctx = self.ctx().clone();
        check_stream(&ctx, stream)?;
        if self.numel() == 0 {
            let buffer = alloc_buffer(&ctx, 4)?;
            self.launch_fill(&buffer, 1, 0.0, stream)?;
            return Ok(GpuTensor {
                buffer,
                shape: Vec::new(),
            });
        }
        let (_ctx, buffer) = self.reduce_stage("nyx_reduce_sum_stage", stream)?;
        Ok(GpuTensor {
            buffer,
            shape: Vec::new(),
        })
    }

    /// Mean of all elements as a scalar GPU tensor (shape `[]`).
    pub fn mean_all(&self, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        let n = self.numel();
        if n == 0 {
            return Err(GpuError::InvalidArgument(
                "mean_all called on an empty GPU tensor".to_string(),
            ));
        }
        let sum = self.sum_all(stream)?;
        sum.mul_scalar(1.0 / n as f32, stream)
    }

    /// Maximum of all elements as a scalar GPU tensor (shape `[]`).
    pub fn max_all(&self, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        if self.numel() == 0 {
            return Err(GpuError::InvalidArgument(
                "max_all called on an empty GPU tensor".to_string(),
            ));
        }
        let (_ctx, buffer) = self.reduce_stage("nyx_reduce_max_stage", stream)?;
        Ok(GpuTensor {
            buffer,
            shape: Vec::new(),
        })
    }

    // ---- softmax / layernorm / attention -----------------------------------

    fn softmax_impl(&self, do_log: bool, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        let ctx = self.ctx().clone();
        check_stream(&ctx, stream)?;
        if self.shape.is_empty() {
            return Err(GpuError::Shape(
                "GPU softmax requires at least a 1-D tensor".to_string(),
            ));
        }
        let n = self.numel();
        if n == 0 {
            return Self::new_empty(&ctx, &self.shape);
        }
        let cols = *self.shape.last().unwrap_or(&1);
        let rows = n / cols;
        let rows32 = to_i32(rows, "rows")?;
        let cols32 = to_i32(cols, "cols")?;
        let out = alloc_buffer(&ctx, n * 4)?;
        let global = rows
            .checked_mul(SOFTMAX_LOCAL)
            .ok_or_else(|| GpuError::InvalidArgument("softmax launch size overflows".to_string()))?;
        ctx.launch(
            stream,
            "nyx_softmax_f32",
            &[global],
            &[SOFTMAX_LOCAL],
            &[
                Arg::Buf(self.buffer.raw),
                Arg::Buf(out.raw),
                Arg::Int(rows32),
                Arg::Int(cols32),
                Arg::Int(if do_log { 1 } else { 0 }),
            ],
        )?;
        Ok(GpuTensor {
            buffer: out,
            shape: out_of(&self.shape),
        })
    }

    /// Numerically stable softmax along the last dimension (leading dimensions
    /// are flattened into rows).
    pub fn softmax(&self, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        self.softmax_impl(false, stream)
    }

    /// Numerically stable log-softmax along the last dimension.
    pub fn log_softmax(&self, stream: &GpuStream) -> Result<GpuTensor, GpuError> {
        self.softmax_impl(true, stream)
    }

    /// LayerNorm over the last dimension with affine `weight` and `bias`
    /// (both `[cols]`), biased variance and epsilon `eps`.
    pub fn layer_norm(
        &self,
        weight: &GpuTensor,
        bias: &GpuTensor,
        eps: f32,
        stream: &GpuStream,
    ) -> Result<GpuTensor, GpuError> {
        let ctx = self.ctx().clone();
        check_stream(&ctx, stream)?;
        check_same_ctx(self.ctx(), weight.ctx())?;
        check_same_ctx(self.ctx(), bias.ctx())?;
        if self.shape.is_empty() {
            return Err(GpuError::Shape(
                "GPU layer_norm requires at least a 1-D tensor".to_string(),
            ));
        }
        let cols = *self.shape.last().unwrap_or(&0);
        if cols == 0 {
            return Err(GpuError::InvalidArgument(
                "layer_norm over zero-sized dimension".to_string(),
            ));
        }
        if weight.numel() != cols {
            return Err(GpuError::Shape(format!(
                "layer_norm weight has {} elements, expected {}",
                weight.numel(),
                cols
            )));
        }
        if bias.numel() != cols {
            return Err(GpuError::Shape(format!(
                "layer_norm bias has {} elements, expected {}",
                bias.numel(),
                cols
            )));
        }
        let n = self.numel();
        if n == 0 {
            return Self::new_empty(&ctx, &self.shape);
        }
        let rows = n / cols;
        let rows32 = to_i32(rows, "rows")?;
        let cols32 = to_i32(cols, "cols")?;
        let out = alloc_buffer(&ctx, n * 4)?;
        let global = rows
            .checked_mul(LAYERNORM_LOCAL)
            .ok_or_else(|| GpuError::InvalidArgument("layernorm launch size overflows".to_string()))?;
        ctx.launch(
            stream,
            "nyx_layernorm_f32",
            &[global],
            &[LAYERNORM_LOCAL],
            &[
                Arg::Buf(self.buffer.raw),
                Arg::Buf(weight.buffer.raw),
                Arg::Buf(bias.buffer.raw),
                Arg::Buf(out.raw),
                Arg::Int(rows32),
                Arg::Int(cols32),
                Arg::Float(eps),
            ],
        )?;
        Ok(GpuTensor {
            buffer: out,
            shape: out_of(&self.shape),
        })
    }

    /// Fused scaled dot-product attention for head-major tensors:
    /// `q: [heads, seq, dim]`, `k: [heads, seq_kv, dim]`, `v: [heads, seq_kv, dim]`
    /// -> `[heads, seq, dim]`.  One work-group handles one (head, query row)
    /// and performs an online-softmax pass over the keys; `causal` masks keys
    /// with index > query row.  `scale` is applied to the logits (use
    /// `1/sqrt(dim)` for standard attention).  `dim` must be <= 256.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        k: &GpuTensor,
        v: &GpuTensor,
        heads: usize,
        seq: usize,
        seq_kv: usize,
        dim: usize,
        causal: bool,
        scale: f32,
        stream: &GpuStream,
    ) -> Result<GpuTensor, GpuError> {
        let ctx = self.ctx().clone();
        check_stream(&ctx, stream)?;
        check_same_ctx(self.ctx(), k.ctx())?;
        check_same_ctx(self.ctx(), v.ctx())?;
        if heads == 0 || seq == 0 || seq_kv == 0 || dim == 0 {
            return Err(GpuError::InvalidArgument(format!(
                "attention requires positive heads/seq/seq_kv/dim, got heads={} seq={} seq_kv={} dim={}",
                heads, seq, seq_kv, dim
            )));
        }
        if dim > ATTENTION_MAX_DIM {
            return Err(GpuError::InvalidArgument(format!(
                "fused attention kernel supports head_dim <= {}, got {}",
                ATTENTION_MAX_DIM, dim
            )));
        }
        let q_shape = [heads, seq, dim];
        let kv_shape = [heads, seq_kv, dim];
        if self.shape != q_shape {
            return Err(GpuError::Shape(format!(
                "attention query shape must be {:?}, got {:?}",
                q_shape, self.shape
            )));
        }
        if k.shape != kv_shape || v.shape != kv_shape {
            return Err(GpuError::Shape(format!(
                "attention key/value shapes must be {:?}, got {:?} and {:?}",
                kv_shape, k.shape, v.shape
            )));
        }
        let total = checked_numel(&q_shape)?;
        let out = alloc_buffer(&ctx, total * 4)?;
        let groups = heads
            .checked_mul(seq)
            .and_then(|g| g.checked_mul(ATTENTION_LOCAL))
            .ok_or_else(|| GpuError::InvalidArgument("attention launch size overflows".to_string()))?;
        let seq32 = to_i32(seq, "seq")?;
        let seq_kv32 = to_i32(seq_kv, "seq_kv")?;
        let dim32 = to_i32(dim, "dim")?;
        ctx.launch(
            stream,
            "nyx_attention_f32",
            &[groups],
            &[ATTENTION_LOCAL],
            &[
                Arg::Buf(self.buffer.raw),
                Arg::Buf(k.buffer.raw),
                Arg::Buf(v.buffer.raw),
                Arg::Buf(out.raw),
                Arg::Int(seq32),
                Arg::Int(seq_kv32),
                Arg::Int(dim32),
                Arg::Float(scale),
                Arg::Int(if causal { 1 } else { 0 }),
            ],
        )?;
        Ok(GpuTensor {
            buffer: out,
            shape: q_shape.to_vec(),
        })
    }
}
