//! Raw OpenCL 1.1 C API bindings, resolved dynamically at run time.
//!
//! Only the subset needed by NYXO's GPU backend is declared.  The OpenCL
//! library is opened lazily (`OpenCL.dll`, `libOpenCL.so.1`, ...) so builds
//! and CPU-only runs never require an OpenCL runtime to be installed.  Every
//! function pointer has the documented OpenCL C signature; calls are made
//! from the safe wrapper in `gpu::mod`, which validates arguments and maps
//! non-zero `cl_int` results to typed errors.
#![allow(non_snake_case, dead_code)]

use std::ffi::c_void;
use std::sync::OnceLock;

use crate::gpu::dynlib::DynLib;

pub type ClInt = i32;
pub type ClUint = u32;
pub type ClUlong = u64;
pub type ClHandle = *mut c_void;

// ---- error codes -----------------------------------------------------------

pub const CL_SUCCESS: ClInt = 0;
pub const CL_DEVICE_NOT_FOUND: ClInt = -1;
pub const CL_DEVICE_NOT_AVAILABLE: ClInt = -2;
pub const CL_COMPILER_NOT_AVAILABLE: ClInt = -3;
pub const CL_MEM_OBJECT_ALLOCATION_FAILURE: ClInt = -4;
pub const CL_OUT_OF_RESOURCES: ClInt = -5;
pub const CL_OUT_OF_HOST_MEMORY: ClInt = -6;
pub const CL_PROFILING_INFO_NOT_AVAILABLE: ClInt = -7;
pub const CL_BUILD_PROGRAM_FAILURE: ClInt = -11;
pub const CL_INVALID_VALUE: ClInt = -30;
pub const CL_INVALID_DEVICE_TYPE: ClInt = -31;
pub const CL_INVALID_PLATFORM: ClInt = -32;
pub const CL_INVALID_DEVICE: ClInt = -33;
pub const CL_INVALID_CONTEXT: ClInt = -34;
pub const CL_INVALID_COMMAND_QUEUE: ClInt = -36;
pub const CL_INVALID_MEM_OBJECT: ClInt = -38;
pub const CL_INVALID_PROGRAM: ClInt = -44;
pub const CL_INVALID_KERNEL_NAME: ClInt = -46;
pub const CL_INVALID_KERNEL: ClInt = -48;
pub const CL_INVALID_ARG_INDEX: ClInt = -49;
pub const CL_INVALID_ARG_VALUE: ClInt = -50;
pub const CL_INVALID_ARG_SIZE: ClInt = -51;
pub const CL_INVALID_WORK_GROUP_SIZE: ClInt = -54;
pub const CL_INVALID_WORK_ITEM_SIZE: ClInt = -55;
pub const CL_INVALID_EVENT: ClInt = -58;
pub const CL_INVALID_OPERATION: ClInt = -59;
pub const CL_INVALID_BUFFER_SIZE: ClInt = -61;
pub const CL_INVALID_GLOBAL_WORK_SIZE: ClInt = -63;

pub fn error_name(code: ClInt) -> &'static str {
    match code {
        CL_SUCCESS => "CL_SUCCESS",
        CL_DEVICE_NOT_FOUND => "CL_DEVICE_NOT_FOUND",
        CL_DEVICE_NOT_AVAILABLE => "CL_DEVICE_NOT_AVAILABLE",
        CL_COMPILER_NOT_AVAILABLE => "CL_COMPILER_NOT_AVAILABLE",
        CL_MEM_OBJECT_ALLOCATION_FAILURE => "CL_MEM_OBJECT_ALLOCATION_FAILURE",
        CL_OUT_OF_RESOURCES => "CL_OUT_OF_RESOURCES",
        CL_OUT_OF_HOST_MEMORY => "CL_OUT_OF_HOST_MEMORY",
        CL_PROFILING_INFO_NOT_AVAILABLE => "CL_PROFILING_INFO_NOT_AVAILABLE",
        CL_BUILD_PROGRAM_FAILURE => "CL_BUILD_PROGRAM_FAILURE",
        CL_INVALID_VALUE => "CL_INVALID_VALUE",
        CL_INVALID_DEVICE_TYPE => "CL_INVALID_DEVICE_TYPE",
        CL_INVALID_PLATFORM => "CL_INVALID_PLATFORM",
        CL_INVALID_DEVICE => "CL_INVALID_DEVICE",
        CL_INVALID_CONTEXT => "CL_INVALID_CONTEXT",
        CL_INVALID_COMMAND_QUEUE => "CL_INVALID_COMMAND_QUEUE",
        CL_INVALID_MEM_OBJECT => "CL_INVALID_MEM_OBJECT",
        CL_INVALID_PROGRAM => "CL_INVALID_PROGRAM",
        CL_INVALID_KERNEL_NAME => "CL_INVALID_KERNEL_NAME",
        CL_INVALID_KERNEL => "CL_INVALID_KERNEL",
        CL_INVALID_ARG_INDEX => "CL_INVALID_ARG_INDEX",
        CL_INVALID_ARG_VALUE => "CL_INVALID_ARG_VALUE",
        CL_INVALID_ARG_SIZE => "CL_INVALID_ARG_SIZE",
        CL_INVALID_WORK_GROUP_SIZE => "CL_INVALID_WORK_GROUP_SIZE",
        CL_INVALID_WORK_ITEM_SIZE => "CL_INVALID_WORK_ITEM_SIZE",
        CL_INVALID_EVENT => "CL_INVALID_EVENT",
        CL_INVALID_OPERATION => "CL_INVALID_OPERATION",
        CL_INVALID_BUFFER_SIZE => "CL_INVALID_BUFFER_SIZE",
        CL_INVALID_GLOBAL_WORK_SIZE => "CL_INVALID_GLOBAL_WORK_SIZE",
        _ => "CL_UNKNOWN_ERROR",
    }
}

// ---- constants -------------------------------------------------------------

pub const CL_DEVICE_TYPE_GPU: ClUlong = 1 << 2;
pub const CL_DEVICE_TYPE_CPU: ClUlong = 1 << 1;

pub const CL_PLATFORM_PROFILE: ClUint = 0x0900;
pub const CL_PLATFORM_VERSION: ClUint = 0x0901;
pub const CL_PLATFORM_NAME: ClUint = 0x0902;
pub const CL_PLATFORM_VENDOR: ClUint = 0x0903;
pub const CL_PLATFORM_EXTENSIONS: ClUint = 0x0904;

pub const CL_DEVICE_TYPE: ClUint = 0x1000;
pub const CL_DEVICE_MAX_COMPUTE_UNITS: ClUint = 0x1002;
pub const CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS: ClUint = 0x1003;
pub const CL_DEVICE_MAX_WORK_GROUP_SIZE: ClUint = 0x1004;
pub const CL_DEVICE_MAX_WORK_ITEM_SIZES: ClUint = 0x1005;
pub const CL_DEVICE_MAX_CLOCK_FREQUENCY: ClUint = 0x100C;
pub const CL_DEVICE_ADDRESS_BITS: ClUint = 0x100D;
pub const CL_DEVICE_MAX_MEM_ALLOC_SIZE: ClUint = 0x1010;
pub const CL_DEVICE_GLOBAL_MEM_SIZE: ClUint = 0x101F;
pub const CL_DEVICE_LOCAL_MEM_SIZE: ClUint = 0x1023;
pub const CL_DEVICE_AVAILABLE: ClUint = 0x1027;
pub const CL_DEVICE_COMPILER_AVAILABLE: ClUint = 0x1028;
pub const CL_DEVICE_NAME: ClUint = 0x102B;
pub const CL_DEVICE_VENDOR: ClUint = 0x102C;
pub const CL_DRIVER_VERSION: ClUint = 0x102D;
pub const CL_DEVICE_VERSION: ClUint = 0x102F;
pub const CL_DEVICE_OPENCL_C_VERSION: ClUint = 0x103D;

pub const CL_CONTEXT_PLATFORM: isize = 0x1084;
pub const CL_QUEUE_PROFILING_ENABLE: ClUlong = 1 << 1;

pub const CL_MEM_READ_WRITE: ClUlong = 1 << 0;

pub const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;

pub const CL_EVENT_COMMAND_EXECUTION_STATUS: ClUint = 0x11D3;
pub const CL_PROGRAM_BUILD_STATUS: ClUint = 0x1181;

pub const CL_PROFILING_COMMAND_QUEUED: ClUint = 0x1280;
pub const CL_PROFILING_COMMAND_SUBMIT: ClUint = 0x1281;
pub const CL_PROFILING_COMMAND_START: ClUint = 0x1282;
pub const CL_PROFILING_COMMAND_END: ClUint = 0x1283;

// Execution status values (cl.h: cl_command_execution_status).
pub const CL_COMPLETE: ClInt = 0x0;
pub const CL_RUNNING: ClInt = 0x1;
pub const CL_SUBMITTED: ClInt = 0x2;
pub const CL_QUEUED: ClInt = 0x3;

// ---- function pointer types ------------------------------------------------

pub type FnGetPlatformIDs =
    unsafe extern "system" fn(ClUint, *mut ClHandle, *mut ClUint) -> ClInt;
pub type FnGetPlatformInfo =
    unsafe extern "system" fn(ClHandle, ClUint, usize, *mut c_void, *mut usize) -> ClInt;
pub type FnGetDeviceIDs =
    unsafe extern "system" fn(ClHandle, ClUlong, ClUint, *mut ClHandle, *mut ClUint) -> ClInt;
pub type FnGetDeviceInfo =
    unsafe extern "system" fn(ClHandle, ClUint, usize, *mut c_void, *mut usize) -> ClInt;
pub type FnCreateContext = unsafe extern "system" fn(
    *const isize,
    ClUint,
    *const ClHandle,
    *const c_void,
    *mut c_void,
    *mut ClInt,
) -> ClHandle;
pub type FnReleaseContext = unsafe extern "system" fn(ClHandle) -> ClInt;
pub type FnCreateCommandQueue =
    unsafe extern "system" fn(ClHandle, ClHandle, ClUlong, *mut ClInt) -> ClHandle;
pub type FnReleaseCommandQueue = unsafe extern "system" fn(ClHandle) -> ClInt;
pub type FnCreateProgramWithSource = unsafe extern "system" fn(
    ClHandle,
    ClUint,
    *const *const u8,
    *const usize,
    *mut ClInt,
) -> ClHandle;
pub type FnBuildProgram = unsafe extern "system" fn(
    ClHandle,
    ClUint,
    *const ClHandle,
    *const u8,
    *const c_void,
    *mut c_void,
) -> ClInt;
pub type FnGetProgramBuildInfo = unsafe extern "system" fn(
    ClHandle,
    ClHandle,
    ClUint,
    usize,
    *mut c_void,
    *mut usize,
) -> ClInt;
pub type FnReleaseProgram = unsafe extern "system" fn(ClHandle) -> ClInt;
pub type FnCreateKernel =
    unsafe extern "system" fn(ClHandle, *const u8, *mut ClInt) -> ClHandle;
pub type FnReleaseKernel = unsafe extern "system" fn(ClHandle) -> ClInt;
pub type FnSetKernelArg =
    unsafe extern "system" fn(ClHandle, ClUint, usize, *const c_void) -> ClInt;
pub type FnCreateBuffer =
    unsafe extern "system" fn(ClHandle, ClUlong, usize, *mut c_void, *mut ClInt) -> ClHandle;
pub type FnReleaseMemObject = unsafe extern "system" fn(ClHandle) -> ClInt;
pub type FnEnqueueWriteBuffer = unsafe extern "system" fn(
    ClHandle,
    ClHandle,
    ClUint,
    usize,
    usize,
    *const c_void,
    ClUint,
    *const ClHandle,
    *mut ClHandle,
) -> ClInt;
pub type FnEnqueueReadBuffer = unsafe extern "system" fn(
    ClHandle,
    ClHandle,
    ClUint,
    usize,
    usize,
    *mut c_void,
    ClUint,
    *const ClHandle,
    *mut ClHandle,
) -> ClInt;
pub type FnEnqueueNDRangeKernel = unsafe extern "system" fn(
    ClHandle,
    ClHandle,
    ClUint,
    *const usize,
    *const usize,
    *const usize,
    ClUint,
    *const ClHandle,
    *mut ClHandle,
) -> ClInt;
pub type FnFinish = unsafe extern "system" fn(ClHandle) -> ClInt;
pub type FnFlush = unsafe extern "system" fn(ClHandle) -> ClInt;
pub type FnWaitForEvents = unsafe extern "system" fn(ClUint, *const ClHandle) -> ClInt;
pub type FnGetEventInfo = unsafe extern "system" fn(
    ClHandle,
    ClUint,
    usize,
    *mut c_void,
    *mut usize,
) -> ClInt;
pub type FnGetEventProfilingInfo = unsafe extern "system" fn(
    ClHandle,
    ClUint,
    usize,
    *mut c_void,
    *mut usize,
) -> ClInt;
pub type FnRetainEvent = unsafe extern "system" fn(ClHandle) -> ClInt;
pub type FnReleaseEvent = unsafe extern "system" fn(ClHandle) -> ClInt;

/// Resolved OpenCL entry points.
pub struct OpenClApi {
    _lib: DynLib,
    pub clGetPlatformIDs: FnGetPlatformIDs,
    pub clGetPlatformInfo: FnGetPlatformInfo,
    pub clGetDeviceIDs: FnGetDeviceIDs,
    pub clGetDeviceInfo: FnGetDeviceInfo,
    pub clCreateContext: FnCreateContext,
    pub clReleaseContext: FnReleaseContext,
    pub clCreateCommandQueue: FnCreateCommandQueue,
    pub clReleaseCommandQueue: FnReleaseCommandQueue,
    pub clCreateProgramWithSource: FnCreateProgramWithSource,
    pub clBuildProgram: FnBuildProgram,
    pub clGetProgramBuildInfo: FnGetProgramBuildInfo,
    pub clReleaseProgram: FnReleaseProgram,
    pub clCreateKernel: FnCreateKernel,
    pub clReleaseKernel: FnReleaseKernel,
    pub clSetKernelArg: FnSetKernelArg,
    pub clCreateBuffer: FnCreateBuffer,
    pub clReleaseMemObject: FnReleaseMemObject,
    pub clEnqueueWriteBuffer: FnEnqueueWriteBuffer,
    pub clEnqueueReadBuffer: FnEnqueueReadBuffer,
    pub clEnqueueNDRangeKernel: FnEnqueueNDRangeKernel,
    pub clFinish: FnFinish,
    pub clFlush: FnFlush,
    pub clWaitForEvents: FnWaitForEvents,
    pub clGetEventInfo: FnGetEventInfo,
    pub clGetEventProfilingInfo: FnGetEventProfilingInfo,
    pub clRetainEvent: FnRetainEvent,
    pub clReleaseEvent: FnReleaseEvent,
}

unsafe fn sym_fn<T: Copy>(lib: &DynLib, name: &str) -> Result<T, String> {
    let p = lib
        .sym(name)
        .ok_or_else(|| format!("OpenCL library is loaded but symbol {} is missing", name))?;
    Ok(std::mem::transmute_copy::<*const c_void, T>(&p))
}

impl OpenClApi {
    fn load() -> Result<OpenClApi, String> {
        #[cfg(windows)]
        let lib = DynLib::load(&["OpenCL.dll"])?;
        #[cfg(target_os = "macos")]
        let lib = DynLib::load(&[
            "/System/Library/Frameworks/OpenCL.framework/OpenCL",
            "libOpenCL.dylib",
        ])?;
        #[cfg(all(unix, not(target_os = "macos")))]
        let lib = DynLib::load(&["libOpenCL.so.1", "libOpenCL.so"])?;
        #[cfg(not(any(windows, unix)))]
        let lib = DynLib::load(&["OpenCL.dll"])?;
        // SAFETY: each symbol is resolved by its documented OpenCL C name and
        // has the matching signature declared above.  `lib` stays loaded for
        // the process lifetime (it is stored in the `OnceLock`).
        unsafe {
            Ok(OpenClApi {
                clGetPlatformIDs: sym_fn(&lib, "clGetPlatformIDs")?,
                clGetPlatformInfo: sym_fn(&lib, "clGetPlatformInfo")?,
                clGetDeviceIDs: sym_fn(&lib, "clGetDeviceIDs")?,
                clGetDeviceInfo: sym_fn(&lib, "clGetDeviceInfo")?,
                clCreateContext: sym_fn(&lib, "clCreateContext")?,
                clReleaseContext: sym_fn(&lib, "clReleaseContext")?,
                clCreateCommandQueue: sym_fn(&lib, "clCreateCommandQueue")?,
                clReleaseCommandQueue: sym_fn(&lib, "clReleaseCommandQueue")?,
                clCreateProgramWithSource: sym_fn(&lib, "clCreateProgramWithSource")?,
                clBuildProgram: sym_fn(&lib, "clBuildProgram")?,
                clGetProgramBuildInfo: sym_fn(&lib, "clGetProgramBuildInfo")?,
                clReleaseProgram: sym_fn(&lib, "clReleaseProgram")?,
                clCreateKernel: sym_fn(&lib, "clCreateKernel")?,
                clReleaseKernel: sym_fn(&lib, "clReleaseKernel")?,
                clSetKernelArg: sym_fn(&lib, "clSetKernelArg")?,
                clCreateBuffer: sym_fn(&lib, "clCreateBuffer")?,
                clReleaseMemObject: sym_fn(&lib, "clReleaseMemObject")?,
                clEnqueueWriteBuffer: sym_fn(&lib, "clEnqueueWriteBuffer")?,
                clEnqueueReadBuffer: sym_fn(&lib, "clEnqueueReadBuffer")?,
                clEnqueueNDRangeKernel: sym_fn(&lib, "clEnqueueNDRangeKernel")?,
                clFinish: sym_fn(&lib, "clFinish")?,
                clFlush: sym_fn(&lib, "clFlush")?,
                clWaitForEvents: sym_fn(&lib, "clWaitForEvents")?,
                clGetEventInfo: sym_fn(&lib, "clGetEventInfo")?,
                clGetEventProfilingInfo: sym_fn(&lib, "clGetEventProfilingInfo")?,
                clRetainEvent: sym_fn(&lib, "clRetainEvent")?,
                clReleaseEvent: sym_fn(&lib, "clReleaseEvent")?,
                _lib: lib,
            })
        }
    }
}

static API: OnceLock<Result<OpenClApi, String>> = OnceLock::new();

/// Get the process-wide loaded OpenCL API.  Loading happens once; a failure
/// (missing library or symbol) is cached and returned as an explicit reason.
pub fn api() -> Result<&'static OpenClApi, String> {
    API.get_or_init(OpenClApi::load).as_ref().map_err(|e| e.clone())
}
