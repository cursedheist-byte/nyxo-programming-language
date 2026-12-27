//! Minimal, dependency-free dynamic library loading for GPU probes/backends.
//!
//! GPU vendor libraries are opened lazily at runtime (`LoadLibraryA` on
//! Windows, `dlopen` on Unix) so CPU-only builds never link or require any GPU
//! runtime.  Loaded libraries are intentionally kept open for the lifetime of
//! the process: cached function pointers must stay valid, and the operating
//! system reclaims the mapping at process exit.

use std::ffi::c_void;

pub(crate) struct DynLib {
    handle: usize,
}

#[cfg(windows)]
impl DynLib {
    pub(crate) fn load(names: &[&str]) -> Result<DynLib, String> {
        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryA(name: *const u8) -> *mut c_void;
            fn GetLastError() -> u32;
        }
        let mut last = String::from("no library names supplied");
        for name in names {
            let mut c = Vec::with_capacity(name.len() + 1);
            c.extend_from_slice(name.as_bytes());
            c.push(0);
            // SAFETY: `c` is a NUL-terminated byte string.
            let h = unsafe { LoadLibraryA(c.as_ptr()) };
            if !h.is_null() {
                return Ok(DynLib { handle: h as usize });
            }
            let err = unsafe { GetLastError() };
            last = format!("{} could not be loaded (Windows error {})", name, err);
        }
        Err(last)
    }

    pub(crate) fn sym(&self, name: &str) -> Option<*const c_void> {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetProcAddress(module: *mut c_void, name: *const u8) -> *const c_void;
        }
        let mut c = Vec::with_capacity(name.len() + 1);
        c.extend_from_slice(name.as_bytes());
        c.push(0);
        // SAFETY: module handle from LoadLibraryA; `c` is NUL-terminated.
        let p = unsafe { GetProcAddress(self.handle as *mut c_void, c.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(p)
        }
    }
}

#[cfg(unix)]
impl DynLib {
    pub(crate) fn load(names: &[&str]) -> Result<DynLib, String> {
        extern "C" {
            fn dlopen(filename: *const i8, flag: i32) -> *mut c_void;
        }
        const RTLD_NOW: i32 = 2;
        let mut last = String::from("no library names supplied");
        for name in names {
            let mut c = Vec::with_capacity(name.len() + 1);
            c.extend_from_slice(name.as_bytes());
            c.push(0);
            // SAFETY: `c` is a NUL-terminated C string.
            let h = unsafe { dlopen(c.as_ptr() as *const i8, RTLD_NOW) };
            if !h.is_null() {
                return Ok(DynLib { handle: h as usize });
            }
            last = format!(
                "{} could not be opened ({})",
                name,
                std::io::Error::last_os_error()
            );
        }
        Err(last)
    }

    pub(crate) fn sym(&self, name: &str) -> Option<*const c_void> {
        extern "C" {
            fn dlsym(handle: *mut c_void, symbol: *const i8) -> *mut c_void;
        }
        let mut c = Vec::with_capacity(name.len() + 1);
        c.extend_from_slice(name.as_bytes());
        c.push(0);
        // SAFETY: handle from dlopen; `c` is a NUL-terminated C string.
        let p = unsafe { dlsym(self.handle as *mut c_void, c.as_ptr() as *const i8) };
        if p.is_null() {
            None
        } else {
            Some(p)
        }
    }
}

#[cfg(not(any(windows, unix)))]
impl DynLib {
    pub(crate) fn load(_names: &[&str]) -> Result<DynLib, String> {
        Err("dynamic library loading is not implemented on this platform".to_string())
    }

    pub(crate) fn sym(&self, _name: &str) -> Option<*const c_void> {
        None
    }
}
