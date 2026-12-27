//! CUDA driver discovery (no CUDA execution).
//!
//! The public `probe_cuda()` keeps `available: false` because this build
//! compiles no CUDA kernels: CUDA requests must never be reported as
//! executable.  The probe does, however, dynamically query the vendor driver
//! (`nvcuda.dll` / `libcuda.so.1`) so the hardware inventory is truthful
//! instead of claiming no driver exists.  Actual GPU execution is implemented
//! separately in the OpenCL backend ([`crate::gpu`]).

use std::ffi::c_void;
use std::sync::OnceLock;

use crate::cpu::{CudaDeviceInfo, CudaProbe};
use crate::gpu::dynlib::DynLib;

type CuResult = i32;
type CuDevice = i32;

const CUDA_SUCCESS: CuResult = 0;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;

struct CudaApi {
    _lib: DynLib,
    cu_init: unsafe extern "system" fn(u32) -> CuResult,
    cu_driver_get_version: unsafe extern "system" fn(*mut i32) -> CuResult,
    cu_device_get_count: unsafe extern "system" fn(*mut i32) -> CuResult,
    cu_device_get: unsafe extern "system" fn(*mut CuDevice, i32) -> CuResult,
    cu_device_get_name: unsafe extern "system" fn(*mut u8, i32, CuDevice) -> CuResult,
    cu_device_total_mem: unsafe extern "system" fn(*mut usize, CuDevice) -> CuResult,
    cu_device_get_attribute: unsafe extern "system" fn(*mut i32, i32, CuDevice) -> CuResult,
}

unsafe fn sym_fn<T: Copy>(lib: &DynLib, name: &str) -> Result<T, String> {
    let p = lib
        .sym(name)
        .ok_or_else(|| format!("missing driver symbol {}", name))?;
    Ok(std::mem::transmute_copy::<*const c_void, T>(&p))
}

impl CudaApi {
    fn load() -> Result<CudaApi, String> {
        #[cfg(windows)]
        let lib = DynLib::load(&["nvcuda.dll"])?;
        #[cfg(target_os = "macos")]
        let lib = DynLib::load(&["/System/Library/Frameworks/CUDA.framework/CUDA"])?;
        #[cfg(all(unix, not(target_os = "macos")))]
        let lib = DynLib::load(&["libcuda.so.1", "libcuda.so"])?;
        #[cfg(not(any(windows, unix)))]
        let lib = DynLib::load(&["nvcuda.dll"])?;
        // SAFETY: each symbol has the documented CUDA driver API signature;
        // `lib` is kept alive for the process lifetime once cached.
        unsafe {
            Ok(CudaApi {
                cu_init: sym_fn(&lib, "cuInit")?,
                cu_driver_get_version: sym_fn(&lib, "cuDriverGetVersion")?,
                cu_device_get_count: sym_fn(&lib, "cuDeviceGetCount")?,
                cu_device_get: sym_fn(&lib, "cuDeviceGet")?,
                cu_device_get_name: sym_fn(&lib, "cuDeviceGetName")?,
                // CUDA 9+ exports the 64-bit `cuDeviceTotalMem_v2`; older
                // drivers use the 32-bit `cuDeviceTotalMem`.  Prefer v2.
                cu_device_total_mem: match sym_fn(&lib, "cuDeviceTotalMem_v2") {
                    Ok(f) => f,
                    Err(_) => sym_fn(&lib, "cuDeviceTotalMem")?,
                },
                cu_device_get_attribute: sym_fn(&lib, "cuDeviceGetAttribute")?,
                _lib: lib,
            })
        }
    }
}

static CACHE: OnceLock<CudaProbe> = OnceLock::new();

/// Cached CUDA driver probe.  `available` is always `false` in this build:
/// devices may be listed (with real driver metadata) but no CUDA kernel
/// execution path exists, so CUDA placement requests still fail explicitly.
pub(crate) fn probe() -> CudaProbe {
    CACHE.get_or_init(probe_uncached).clone()
}

fn probe_uncached() -> CudaProbe {
    let api = match CudaApi::load() {
        Ok(a) => a,
        Err(e) => {
            return CudaProbe {
                available: false,
                devices: Vec::new(),
                reason: format!(
                    "CUDA backend is not compiled into this build (no CUDA kernels; driver probe: {})",
                    e
                ),
                driver_loaded: false,
                driver_version: None,
            }
        }
    };
    // SAFETY: driver functions are called with valid pointers to local storage.
    unsafe {
        let rc = (api.cu_init)(0);
        if rc != CUDA_SUCCESS {
            return CudaProbe {
                available: false,
                devices: Vec::new(),
                reason: format!(
                    "CUDA backend is not compiled into this build; nvcuda driver loaded but cuInit(0) failed with CUresult {}",
                    rc
                ),
                driver_loaded: true,
                driver_version: None,
            };
        }
        let mut version: i32 = 0;
        let drv_ok = (api.cu_driver_get_version)(&mut version) == CUDA_SUCCESS;
        let driver_version = if drv_ok { Some(version) } else { None };
        let mut count: i32 = 0;
        let rc = (api.cu_device_get_count)(&mut count);
        if rc != CUDA_SUCCESS || count <= 0 {
            return CudaProbe {
                available: false,
                devices: Vec::new(),
                reason: format!(
                    "CUDA backend is not compiled into this build; CUDA driver present (CUDA {}) but no CUDA devices were reported (CUresult {}, count {})",
                    fmt_version(driver_version),
                    rc,
                    count
                ),
                driver_loaded: true,
                driver_version,
            };
        }
        let mut devices = Vec::new();
        for i in 0..count {
            let mut dev: CuDevice = 0;
            if (api.cu_device_get)(&mut dev, i) != CUDA_SUCCESS {
                continue;
            }
            let mut name_buf = [0u8; 256];
            let name = if (api.cu_device_get_name)(name_buf.as_mut_ptr(), 256, dev) == CUDA_SUCCESS
            {
                let end = name_buf.iter().position(|&b| b == 0).unwrap_or(256);
                String::from_utf8_lossy(&name_buf[..end]).trim().to_string()
            } else {
                format!("CUDA device {}", i)
            };
            let mut mem: usize = 0;
            if (api.cu_device_total_mem)(&mut mem, dev) != CUDA_SUCCESS {
                mem = 0;
            }
            let mut major: i32 = 0;
            let mut minor: i32 = 0;
            let mj = (api.cu_device_get_attribute)(
                &mut major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                dev,
            );
            let mn = (api.cu_device_get_attribute)(
                &mut minor,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                dev,
            );
            let compute_capability = if mj == CUDA_SUCCESS && mn == CUDA_SUCCESS {
                Some((major as u32, minor as u32))
            } else {
                None
            };
            devices.push(CudaDeviceInfo {
                index: i as usize,
                name,
                total_memory_bytes: mem as u64,
                compute_capability,
            });
        }
        let summary: Vec<String> = devices
            .iter()
            .map(|d| {
                let cc = match d.compute_capability {
                    Some((maj, min)) => format!(", compute capability {}.{}", maj, min),
                    None => String::new(),
                };
                format!(
                    "{} ({} MiB{})",
                    d.name,
                    d.total_memory_bytes / (1024 * 1024),
                    cc
                )
            })
            .collect();
        CudaProbe {
            available: false,
            devices,
            reason: format!(
                "CUDA backend is not compiled into this build (no CUDA kernels); CUDA driver {} reports {} device(s): {}. Use the OpenCL GPU backend (nyx_tensor::gpu) or CPU.",
                fmt_version(driver_version),
                count,
                summary.join("; ")
            ),
            driver_loaded: true,
            driver_version,
        }
    }
}

fn fmt_version(v: Option<i32>) -> String {
    match v {
        Some(ver) => format!("{}.{}", ver / 1000, (ver % 1000) / 10),
        None => "unknown".to_string(),
    }
}
