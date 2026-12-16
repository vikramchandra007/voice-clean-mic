//! Pure-Rust dynamic `nvcuda.dll` CUDA Driver API & NVRTC wrapper.
//!
//! Works across ALL NVIDIA GPUs (Turing `sm_75`, Ampere `sm_80`/`sm_86`, Ada `sm_89`,
//! Hopper `sm_90`, Blackwell `sm_100`/`sm_120`, and future architectures via portable PTX JIT).
//!
//! - Zero third-party Rust dependencies (`std` + minimal `kernel32` `LoadLibraryW`/`GetProcAddress`).
//! - Strictly dynamic loading of Windows' signed `nvcuda.dll` (and optional `nvrtc64_*.dll`).
//! - Safe RAII handles (`CudaDevice`, `DeviceBuffer`, `CudaStream`, `CudaModule`,
//!   `CudaGraph`, `CudaGraphExec`) backed by `Arc<CudaDriver>`.

use std::ffi::{c_char, c_int, c_uchar, c_uint, c_ulonglong, c_void, CStr, CString};
use std::fmt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Raw CUDA Driver API Types & Constants

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuDevicePtr = u64;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;

pub const CUDA_SUCCESS: CuResult = 0;

/// Stream creation flags.
pub const CU_STREAM_DEFAULT: c_uint = 0x0;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;

/// Device attributes queried for multi-architecture generalization.
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 10;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

/// CUDA stream capture modes (`CUstreamCaptureMode`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamCaptureMode {
    Global = 0,
    ThreadLocal = 1,
    Relaxed = 2,
}

/// 3D grid or block launch dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dim3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl Dim3 {
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    pub const fn d1(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }

    pub const fn d2(x: u32, y: u32) -> Self {
        Self { x, y, z: 1 }
    }

    pub const fn ceil_div(total: u32, block: u32) -> u32 {
        if total == 0 || block == 0 {
            0
        } else {
            (total + block - 1) / block
        }
    }
}

/// Complete CUDA kernel launch configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchConfig {
    pub grid: Dim3,
    pub block: Dim3,
    pub shared_mem_bytes: u32,
}

impl LaunchConfig {
    pub const fn linear(num_elements: u32, block_threads: u32) -> Self {
        Self {
            grid: Dim3::d1(Dim3::ceil_div(num_elements, block_threads)),
            block: Dim3::d1(block_threads),
            shared_mem_bytes: 0,
        }
    }

    pub const fn with_shared(mut self, shared_mem_bytes: u32) -> Self {
        self.shared_mem_bytes = shared_mem_bytes;
        self
    }
}

/// Errors returned by dynamic loading, CUDA Driver API calls, or NVRTC compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaError {
    LibraryLoadFailed { library: String, message: String },
    SymbolNotFound { library: String, symbol: String },
    DriverError { op: &'static str, code: CuResult, detail: String },
    NvrtcError { op: &'static str, code: c_int, log: String },
    InvalidArgument(String),
    UnsupportedPlatform,
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LibraryLoadFailed { library, message } => {
                write!(f, "failed to dynamically load {library:?}: {message}")
            }
            Self::SymbolNotFound { library, symbol } => {
                write!(f, "symbol {symbol:?} not found in {library:?}")
            }
            Self::DriverError { op, code, detail } => {
                if detail.is_empty() {
                    write!(f, "CUDA Driver API {op} failed with CUresult={code} ({})", cu_result_name(*code))
                } else {
                    write!(f, "CUDA Driver API {op} failed with CUresult={code} ({detail})")
                }
            }
            Self::NvrtcError { op, code, log } => {
                write!(f, "NVRTC {op} failed with rc={code}: {log}")
            }
            Self::InvalidArgument(msg) => write!(f, "invalid CUDA argument: {msg}"),
            Self::UnsupportedPlatform => {
                write!(f, "dynamic nvcuda.dll loader is implemented for Windows targets")
            }
        }
    }
}

impl std::error::Error for CudaError {}

/// Static fallback error name lookup for common `CUresult` codes.
pub fn cu_result_name(code: CuResult) -> &'static str {
    match code {
        0 => "CUDA_SUCCESS",
        1 => "CUDA_ERROR_INVALID_VALUE",
        2 => "CUDA_ERROR_OUT_OF_MEMORY",
        3 => "CUDA_ERROR_NOT_INITIALIZED",
        4 => "CUDA_ERROR_DEINITIALIZED",
        100 => "CUDA_ERROR_NO_DEVICE",
        101 => "CUDA_ERROR_INVALID_DEVICE",
        200 => "CUDA_ERROR_INVALID_IMAGE",
        201 => "CUDA_ERROR_INVALID_CONTEXT",
        209 => "CUDA_ERROR_NO_BINARY_FOR_GPU",
        300 => "CUDA_ERROR_INVALID_SOURCE",
        301 => "CUDA_ERROR_FILE_NOT_FOUND",
        500 => "CUDA_ERROR_NOT_FOUND",
        600 => "CUDA_ERROR_NOT_READY",
        700 => "CUDA_ERROR_ILLEGAL_ADDRESS",
        701 => "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES",
        702 => "CUDA_ERROR_LAUNCH_TIMEOUT",
        716 => "CUDA_ERROR_MISALIGNED_ADDRESS",
        719 => "CUDA_ERROR_LAUNCH_FAILED",
        900 => "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED",
        901 => "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED",
        904 => "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED",
        905 => "CUDA_ERROR_STREAM_CAPTURE_UNJOINED",
        906 => "CUDA_ERROR_STREAM_CAPTURE_ISOLATION",
        907 => "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT",
        999 => "CUDA_ERROR_UNKNOWN",
        _ => "CUDA_ERROR_OTHER",
    }
}

// ---------------------------------------------------------------------------
// CUDA Driver API Function Pointer Signatures

type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
type FnCuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CuResult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
type FnCuDeviceTotalMemV2 = unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(CuDevice) -> CuResult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CuContext) -> CuResult;
type FnCuCtxGetCurrent = unsafe extern "C" fn(*mut CuContext) -> CuResult;
type FnCuMemAllocV2 = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
type FnCuMemFreeV2 = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
type FnCuMemGetInfoV2 = unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult;
type FnCuMemcpyHtoDV2 = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type FnCuMemcpyDtoHV2 = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
type FnCuMemcpyHtoDAsyncV2 =
    unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoHAsyncV2 =
    unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoDAsyncV2 =
    unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuMemsetD8Async = unsafe extern "C" fn(CuDevicePtr, c_uchar, usize, CuStream) -> CuResult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamDestroyV2 = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult;
type FnCuModuleUnload = unsafe extern "C" fn(CuModule) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type FnCuStreamBeginCaptureV2 = unsafe extern "C" fn(CuStream, c_int) -> CuResult;
type FnCuStreamEndCapture = unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult;
type FnCuGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut CuGraphExec, CuGraph, c_ulonglong) -> CuResult;
type FnCuGraphLaunch = unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult;
type FnCuGraphExecDestroy = unsafe extern "C" fn(CuGraphExec) -> CuResult;
type FnCuGraphDestroy = unsafe extern "C" fn(CuGraph) -> CuResult;
type FnCuGetErrorName = unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult;
type FnCuGetErrorString = unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult;

// ---------------------------------------------------------------------------
// Minimal Dynamic Library Loader (Windows kernel32)

struct DynLib {
    #[cfg(windows)]
    handle: *mut c_void,
    name: String,
}

unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

impl DynLib {
    #[cfg(windows)]
    fn load(path: &str) -> Result<Self, CudaError> {
        const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;

        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
            fn LoadLibraryExW(
                lp_lib_file_name: *const u16,
                h_file: *mut c_void,
                dw_flags: u32,
            ) -> *mut c_void;
        }

        let mut wide: Vec<u16> = path.encode_utf16().collect();
        wide.push(0);
        // When given a path with directory components (e.g. nvrtc64_*.dll), include its own
        // folder in the Windows DLL search path so sibling DLLs like nvrtc-builtins64_*.dll load.
        let handle = if path.contains('\\') || path.contains('/') {
            unsafe { LoadLibraryExW(wide.as_ptr(), ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) }
        } else {
            unsafe { LoadLibraryW(wide.as_ptr()) }
        };
        if handle.is_null() {
            return Err(CudaError::LibraryLoadFailed {
                library: path.to_string(),
                message: std::io::Error::last_os_error().to_string(),
            });
        }
        Ok(Self {
            handle,
            name: path.to_string(),
        })
    }

    #[cfg(not(windows))]
    fn load(_path: &str) -> Result<Self, CudaError> {
        Err(CudaError::UnsupportedPlatform)
    }

    #[cfg(windows)]
    unsafe fn symbol<T>(&self, name: &str) -> Result<T, CudaError> {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *const c_void;
        }

        let cname = CString::new(name)
            .map_err(|_| CudaError::InvalidArgument(format!("interior NUL in symbol {name:?}")))?;
        let ptr = GetProcAddress(self.handle, cname.as_ptr() as *const u8);
        if ptr.is_null() {
            return Err(CudaError::SymbolNotFound {
                library: self.name.clone(),
                symbol: name.to_string(),
            });
        }
        Ok(std::mem::transmute_copy(&ptr))
    }

    #[cfg(not(windows))]
    unsafe fn symbol<T>(&self, _name: &str) -> Result<T, CudaError> {
        Err(CudaError::UnsupportedPlatform)
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            extern "system" {
                fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
            }
            if !self.handle.is_null() {
                unsafe {
                    FreeLibrary(self.handle);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic `nvcuda.dll` Driver API Table

/// Dynamically loaded handle to Windows' `nvcuda.dll` CUDA Driver API.
pub struct CudaDriver {
    _lib: DynLib,
    pub cu_init: FnCuInit,
    pub cu_device_get_count: FnCuDeviceGetCount,
    pub cu_device_get: FnCuDeviceGet,
    pub cu_device_get_name: FnCuDeviceGetName,
    pub cu_device_get_attribute: FnCuDeviceGetAttribute,
    pub cu_device_total_mem_v2: FnCuDeviceTotalMemV2,
    pub cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    pub cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
    pub cu_ctx_set_current: FnCuCtxSetCurrent,
    pub cu_ctx_get_current: FnCuCtxGetCurrent,
    pub cu_mem_alloc_v2: FnCuMemAllocV2,
    pub cu_mem_free_v2: FnCuMemFreeV2,
    pub cu_mem_get_info_v2: FnCuMemGetInfoV2,
    pub cu_memcpy_htod_v2: FnCuMemcpyHtoDV2,
    pub cu_memcpy_dtoh_v2: FnCuMemcpyDtoHV2,
    pub cu_memcpy_htod_async_v2: FnCuMemcpyHtoDAsyncV2,
    pub cu_memcpy_dtoh_async_v2: FnCuMemcpyDtoHAsyncV2,
    pub cu_memcpy_dtod_async_v2: FnCuMemcpyDtoDAsyncV2,
    pub cu_memset_d8_async: FnCuMemsetD8Async,
    pub cu_stream_create: FnCuStreamCreate,
    pub cu_stream_synchronize: FnCuStreamSynchronize,
    pub cu_stream_destroy_v2: FnCuStreamDestroyV2,
    pub cu_module_load_data: FnCuModuleLoadData,
    pub cu_module_unload: FnCuModuleUnload,
    pub cu_module_get_function: FnCuModuleGetFunction,
    pub cu_launch_kernel: FnCuLaunchKernel,
    pub cu_stream_begin_capture_v2: FnCuStreamBeginCaptureV2,
    pub cu_stream_end_capture: FnCuStreamEndCapture,
    pub cu_graph_instantiate_with_flags: FnCuGraphInstantiateWithFlags,
    pub cu_graph_launch: FnCuGraphLaunch,
    pub cu_graph_exec_destroy: FnCuGraphExecDestroy,
    pub cu_graph_destroy: FnCuGraphDestroy,
    cu_get_error_name: Option<FnCuGetErrorName>,
    cu_get_error_string: Option<FnCuGetErrorString>,
}

unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

impl CudaDriver {
    /// Dynamically load `nvcuda.dll` and initialize the CUDA Driver API (`cuInit(0)`).
    pub fn load_and_init() -> Result<Arc<Self>, CudaError> {
        let driver = Self::load_uninitialized()?;
        driver.init()?;
        Ok(driver)
    }

    /// Dynamically load `nvcuda.dll` and resolve all required Driver API symbols
    /// without yet invoking `cuInit`.
    pub fn load_uninitialized() -> Result<Arc<Self>, CudaError> {
        let lib = DynLib::load("nvcuda.dll")?;
        unsafe {
            let cu_device_primary_ctx_release = lib
                .symbol("cuDevicePrimaryCtxRelease_v2")
                .or_else(|_| lib.symbol("cuDevicePrimaryCtxRelease"))?;
            let driver = Self {
                cu_init: lib.symbol("cuInit")?,
                cu_device_get_count: lib.symbol("cuDeviceGetCount")?,
                cu_device_get: lib.symbol("cuDeviceGet")?,
                cu_device_get_name: lib.symbol("cuDeviceGetName")?,
                cu_device_get_attribute: lib.symbol("cuDeviceGetAttribute")?,
                cu_device_total_mem_v2: lib.symbol("cuDeviceTotalMem_v2")?,
                cu_device_primary_ctx_retain: lib.symbol("cuDevicePrimaryCtxRetain")?,
                cu_device_primary_ctx_release,
                cu_ctx_set_current: lib.symbol("cuCtxSetCurrent")?,
                cu_ctx_get_current: lib.symbol("cuCtxGetCurrent")?,
                cu_mem_alloc_v2: lib.symbol("cuMemAlloc_v2")?,
                cu_mem_free_v2: lib.symbol("cuMemFree_v2")?,
                cu_mem_get_info_v2: lib.symbol("cuMemGetInfo_v2")?,
                cu_memcpy_htod_v2: lib.symbol("cuMemcpyHtoD_v2")?,
                cu_memcpy_dtoh_v2: lib.symbol("cuMemcpyDtoH_v2")?,
                cu_memcpy_htod_async_v2: lib.symbol("cuMemcpyHtoDAsync_v2")?,
                cu_memcpy_dtoh_async_v2: lib.symbol("cuMemcpyDtoHAsync_v2")?,
                cu_memcpy_dtod_async_v2: lib.symbol("cuMemcpyDtoDAsync_v2")?,
                cu_memset_d8_async: lib.symbol("cuMemsetD8Async")?,
                cu_stream_create: lib.symbol("cuStreamCreate")?,
                cu_stream_synchronize: lib.symbol("cuStreamSynchronize")?,
                cu_stream_destroy_v2: lib.symbol("cuStreamDestroy_v2")?,
                cu_module_load_data: lib.symbol("cuModuleLoadData")?,
                cu_module_unload: lib.symbol("cuModuleUnload")?,
                cu_module_get_function: lib.symbol("cuModuleGetFunction")?,
                cu_launch_kernel: lib.symbol("cuLaunchKernel")?,
                cu_stream_begin_capture_v2: lib.symbol("cuStreamBeginCapture_v2")?,
                cu_stream_end_capture: lib.symbol("cuStreamEndCapture")?,
                cu_graph_instantiate_with_flags: lib.symbol("cuGraphInstantiateWithFlags")?,
                cu_graph_launch: lib.symbol("cuGraphLaunch")?,
                cu_graph_exec_destroy: lib.symbol("cuGraphExecDestroy")?,
                cu_graph_destroy: lib.symbol("cuGraphDestroy")?,
                cu_get_error_name: lib.symbol("cuGetErrorName").ok(),
                cu_get_error_string: lib.symbol("cuGetErrorString").ok(),
                _lib: lib,
            };
            Ok(Arc::new(driver))
        }
    }

    /// Invoke `cuInit(0)`.
    pub fn init(&self) -> Result<(), CudaError> {
        let rc = unsafe { (self.cu_init)(0) };
        self.check("cuInit", rc)
    }

    /// Return the number of CUDA-capable NVIDIA GPUs visible to the driver.
    pub fn device_count(&self) -> Result<i32, CudaError> {
        let mut count: c_int = 0;
        let rc = unsafe { (self.cu_device_get_count)(&mut count) };
        self.check("cuDeviceGetCount", rc)?;
        Ok(count)
    }

    /// Format a `CUresult` into a [`CudaError`] using driver error strings when available.
    pub fn check(&self, op: &'static str, code: CuResult) -> Result<(), CudaError> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let mut parts = Vec::new();
        if let Some(f) = self.cu_get_error_name {
            let mut p: *const c_char = ptr::null();
            if unsafe { f(code, &mut p) } == CUDA_SUCCESS && !p.is_null() {
                if let Ok(s) = unsafe { CStr::from_ptr(p) }.to_str() {
                    parts.push(s.to_string());
                }
            }
        }
        if let Some(f) = self.cu_get_error_string {
            let mut p: *const c_char = ptr::null();
            if unsafe { f(code, &mut p) } == CUDA_SUCCESS && !p.is_null() {
                if let Ok(s) = unsafe { CStr::from_ptr(p) }.to_str() {
                    parts.push(s.to_string());
                }
            }
        }
        let detail = if parts.is_empty() {
            cu_result_name(code).to_string()
        } else {
            parts.join(": ")
        };
        Err(CudaError::DriverError { op, code, detail })
    }
}

// ---------------------------------------------------------------------------
// Safe RAII Handles: Device/Context, Buffer, Stream, Module, Function, Graph

/// Hardware properties queried dynamically from any NVIDIA GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceProperties {
    pub ordinal: i32,
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub total_mem_bytes: usize,
    pub multiprocessor_count: i32,
    pub warp_size: i32,
    pub max_threads_per_block: i32,
}

impl DeviceProperties {
    /// NVIDIA SM architecture string, e.g. `"sm_86"`, `"sm_89"`, `"sm_120"`.
    pub fn sm_arch(&self) -> String {
        format!("sm_{}{}", self.compute_major, self.compute_minor)
    }
}

/// RAII handle retaining an NVIDIA GPU's primary CUDA context (`cuDevicePrimaryCtxRetain`).
pub struct CudaDevice {
    driver: Arc<CudaDriver>,
    device: CuDevice,
    ctx: CuContext,
    props: DeviceProperties,
}

unsafe impl Send for CudaDevice {}
unsafe impl Sync for CudaDevice {}

impl CudaDevice {
    /// Acquire device `ordinal`, retain its primary CUDA context, and bind it to the current thread.
    pub fn new(driver: Arc<CudaDriver>, ordinal: i32) -> Result<Arc<Self>, CudaError> {
        let mut device: CuDevice = 0;
        driver.check("cuDeviceGet", unsafe { (driver.cu_device_get)(&mut device, ordinal) })?;

        let mut ctx: CuContext = ptr::null_mut();
        driver.check("cuDevicePrimaryCtxRetain", unsafe {
            (driver.cu_device_primary_ctx_retain)(&mut ctx, device)
        })?;
        if let Err(e) = driver.check("cuCtxSetCurrent", unsafe { (driver.cu_ctx_set_current)(ctx) }) {
            let _ = unsafe { (driver.cu_device_primary_ctx_release)(device) };
            return Err(e);
        }

        let mut name_buf = [0u8; 256];
        let _ = unsafe {
            (driver.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, name_buf.len() as c_int, device)
        };
        let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
        let name = String::from_utf8_lossy(&name_buf[..nul]).into_owned();

        let mut total_mem_bytes: usize = 0;
        let _ = unsafe { (driver.cu_device_total_mem_v2)(&mut total_mem_bytes, device) };

        let attr = |a: c_int, default: i32| -> i32 {
            let mut v: c_int = default;
            let _ = unsafe { (driver.cu_device_get_attribute)(&mut v, a, device) };
            v
        };

        let props = DeviceProperties {
            ordinal,
            name,
            compute_major: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 8),
            compute_minor: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 0),
            total_mem_bytes,
            multiprocessor_count: attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0),
            warp_size: attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE, 32),
            max_threads_per_block: attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, 1024),
        };

        Ok(Arc::new(Self {
            driver,
            device,
            ctx,
            props,
        }))
    }

    /// Bind this device's primary CUDA context to the calling OS thread.
    pub fn bind_to_thread(&self) -> Result<(), CudaError> {
        self.driver
            .check("cuCtxSetCurrent", unsafe { (self.driver.cu_ctx_set_current)(self.ctx) })
    }

    pub fn driver(&self) -> &Arc<CudaDriver> {
        &self.driver
    }

    pub fn raw_device(&self) -> CuDevice {
        self.device
    }

    pub fn raw_context(&self) -> CuContext {
        self.ctx
    }

    pub fn properties(&self) -> &DeviceProperties {
        &self.props
    }

    /// Query current GPU VRAM `(free_bytes, total_bytes)` on the active context (`cuMemGetInfo_v2`).
    pub fn mem_info(&self) -> Result<(usize, usize), CudaError> {
        self.bind_to_thread()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        self.driver.check("cuMemGetInfo_v2", unsafe {
            (self.driver.cu_mem_get_info_v2)(&mut free, &mut total)
        })?;
        Ok((free, total))
    }

    /// Allocate `byte_len` bytes of linear GPU VRAM (`cuMemAlloc_v2`).
    pub fn alloc_bytes(&self, byte_len: usize) -> Result<DeviceBuffer, CudaError> {
        DeviceBuffer::alloc(Arc::clone(&self.driver), byte_len)
    }

    /// Allocate GPU VRAM and upload a host byte slice (`cuMemcpyHtoD_v2`).
    pub fn upload_bytes(&self, data: &[u8]) -> Result<DeviceBuffer, CudaError> {
        let mut buf = self.alloc_bytes(data.len())?;
        buf.copy_from_host(data)?;
        Ok(buf)
    }

    /// Create a non-blocking CUDA stream (`cuStreamCreate`).
    pub fn create_stream(&self) -> Result<CudaStream, CudaError> {
        CudaStream::new(Arc::clone(&self.driver), CU_STREAM_NON_BLOCKING)
    }

    /// Load a CUBIN or PTX module binary (`cuModuleLoadData`).
    pub fn load_module(&self, image: &[u8]) -> Result<CudaModule, CudaError> {
        CudaModule::load_data(Arc::clone(&self.driver), image)
    }

    /// Load a portable PTX text image directly via `nvcuda.dll` (`cuModuleLoadData`), appending a
    /// trailing NUL terminator if absent — requires ZERO NVRTC DLL at runtime.
    pub fn load_ptx(self: &Arc<Self>, ptx: &[u8]) -> Result<CudaModule, CudaError> {
        CudaModule::load_ptx(self, ptx)
    }
}

impl Drop for CudaDevice {
    fn drop(&mut self) {
        let _ = unsafe { (self.driver.cu_device_primary_ctx_release)(self.device) };
    }
}

/// Owned GPU VRAM allocation freed automatically via `cuMemFree_v2`.
pub struct DeviceBuffer {
    driver: Arc<CudaDriver>,
    ptr: CuDevicePtr,
    byte_len: usize,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    /// Allocate `byte_len` bytes of GPU memory (0-byte allocations produce a null device pointer).
    pub fn alloc(driver: Arc<CudaDriver>, byte_len: usize) -> Result<Self, CudaError> {
        if byte_len == 0 {
            return Ok(Self {
                driver,
                ptr: 0,
                byte_len: 0,
            });
        }
        let mut dptr: CuDevicePtr = 0;
        driver.check("cuMemAlloc_v2", unsafe { (driver.cu_mem_alloc_v2)(&mut dptr, byte_len) })?;
        Ok(Self {
            driver,
            ptr: dptr,
            byte_len,
        })
    }

    pub fn device_ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// Synchronous Host-to-Device copy (`cuMemcpyHtoD_v2`).
    pub fn copy_from_host(&mut self, src: &[u8]) -> Result<(), CudaError> {
        if src.len() > self.byte_len {
            return Err(CudaError::InvalidArgument(format!(
                "HtoD copy size {} exceeds DeviceBuffer capacity {}",
                src.len(),
                self.byte_len
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.driver.check("cuMemcpyHtoD_v2", unsafe {
            (self.driver.cu_memcpy_htod_v2)(self.ptr, src.as_ptr() as *const c_void, src.len())
        })
    }

    /// Synchronous Device-to-Host copy (`cuMemcpyDtoH_v2`).
    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), CudaError> {
        if dst.len() > self.byte_len {
            return Err(CudaError::InvalidArgument(format!(
                "DtoH copy size {} exceeds DeviceBuffer capacity {}",
                dst.len(),
                self.byte_len
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.driver.check("cuMemcpyDtoH_v2", unsafe {
            (self.driver.cu_memcpy_dtoh_v2)(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len())
        })
    }

    /// Asynchronous Host-to-Device copy on `stream` (`cuMemcpyHtoDAsync_v2`).
    pub fn copy_from_host_async(&mut self, src: &[u8], stream: &CudaStream) -> Result<(), CudaError> {
        if src.len() > self.byte_len {
            return Err(CudaError::InvalidArgument(format!(
                "HtoDAsync size {} exceeds capacity {}",
                src.len(),
                self.byte_len
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.driver.check("cuMemcpyHtoDAsync_v2", unsafe {
            (self.driver.cu_memcpy_htod_async_v2)(
                self.ptr,
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw(),
            )
        })
    }

    /// Asynchronous Device-to-Host copy on `stream` (`cuMemcpyDtoHAsync_v2`).
    pub fn copy_to_host_async(&self, dst: &mut [u8], stream: &CudaStream) -> Result<(), CudaError> {
        if dst.len() > self.byte_len {
            return Err(CudaError::InvalidArgument(format!(
                "DtoHAsync size {} exceeds capacity {}",
                dst.len(),
                self.byte_len
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.driver.check("cuMemcpyDtoHAsync_v2", unsafe {
            (self.driver.cu_memcpy_dtoh_async_v2)(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                dst.len(),
                stream.raw(),
            )
        })
    }

    /// Zero-initialize the entire buffer asynchronously on `stream` (`cuMemsetD8Async`).
    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<(), CudaError> {
        if self.byte_len == 0 {
            return Ok(());
        }
        self.driver.check("cuMemsetD8Async", unsafe {
            (self.driver.cu_memset_d8_async)(self.ptr, 0, self.byte_len, stream.raw())
        })
    }

    /// Copy `byte_len` bytes from another GPU buffer asynchronously on `stream`.
    pub fn copy_from_device_async(
        &mut self,
        src: &DeviceBuffer,
        byte_len: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if byte_len > self.byte_len || byte_len > src.byte_len {
            return Err(CudaError::InvalidArgument(format!(
                "DtoDAsync size {byte_len} exceeds src ({}) or dst ({})",
                src.byte_len, self.byte_len
            )));
        }
        if byte_len == 0 {
            return Ok(());
        }
        self.driver.check("cuMemcpyDtoDAsync_v2", unsafe {
            (self.driver.cu_memcpy_dtod_async_v2)(self.ptr, src.ptr, byte_len, stream.raw())
        })
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _ = unsafe { (self.driver.cu_mem_free_v2)(self.ptr) };
            self.ptr = 0;
        }
    }
}

/// Owned CUDA execution stream (`CUstream`) supporting synchronization and CUDA Graph capture.
pub struct CudaStream {
    driver: Arc<CudaDriver>,
    stream: CuStream,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new(driver: Arc<CudaDriver>, flags: c_uint) -> Result<Self, CudaError> {
        let mut stream: CuStream = ptr::null_mut();
        driver.check("cuStreamCreate", unsafe { (driver.cu_stream_create)(&mut stream, flags) })?;
        Ok(Self { driver, stream })
    }

    pub fn raw(&self) -> CuStream {
        self.stream
    }

    /// Block the calling CPU thread until all preceding work on this stream completes.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.driver.check("cuStreamSynchronize", unsafe {
            (self.driver.cu_stream_synchronize)(self.stream)
        })
    }

    /// Begin CUDA Graph capture on this stream (`cuStreamBeginCapture_v2`).
    pub fn begin_capture(&self, mode: StreamCaptureMode) -> Result<(), CudaError> {
        self.driver.check("cuStreamBeginCapture_v2", unsafe {
            (self.driver.cu_stream_begin_capture_v2)(self.stream, mode as c_int)
        })
    }

    /// End CUDA Graph capture and return the captured [`CudaGraph`] (`cuStreamEndCapture`).
    pub fn end_capture(&self) -> Result<CudaGraph, CudaError> {
        let mut graph: CuGraph = ptr::null_mut();
        self.driver.check("cuStreamEndCapture", unsafe {
            (self.driver.cu_stream_end_capture)(self.stream, &mut graph)
        })?;
        Ok(CudaGraph {
            driver: Arc::clone(&self.driver),
            graph,
        })
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            let _ = unsafe { (self.driver.cu_stream_destroy_v2)(self.stream) };
            self.stream = ptr::null_mut();
        }
    }
}

/// Loaded CUDA module (`CUmodule` from CUBIN or PTX) freed on drop via `cuModuleUnload`.
pub struct CudaModule {
    driver: Arc<CudaDriver>,
    module: CuModule,
}

unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl CudaModule {
    pub fn load_data(driver: Arc<CudaDriver>, image: &[u8]) -> Result<Self, CudaError> {
        if image.is_empty() {
            return Err(CudaError::InvalidArgument("empty CUBIN/PTX module image".into()));
        }
        let mut module: CuModule = ptr::null_mut();
        driver.check("cuModuleLoadData", unsafe {
            (driver.cu_module_load_data)(&mut module, image.as_ptr() as *const c_void)
        })?;
        Ok(Self { driver, module })
    }

    /// Load a portable PTX text image directly via Windows' `nvcuda.dll` (`cuModuleLoadData`),
    /// ensuring NUL-termination for the CUDA Driver API. Requires ZERO NVRTC at runtime and
    /// driver-JITs across Turing, Ampere, Ada, Hopper, Blackwell, and future RTX GPUs.
    pub fn load_ptx(dev: &Arc<CudaDevice>, ptx: &[u8]) -> Result<Self, CudaError> {
        if ptx.is_empty() || ptx.iter().all(|&b| b == 0 || b.is_ascii_whitespace()) {
            return Err(CudaError::InvalidArgument("empty PTX image".into()));
        }
        dev.bind_to_thread()?;
        if ptx.last() == Some(&0) {
            Self::load_data(Arc::clone(dev.driver()), ptx)
        } else {
            let mut nul_ptx = Vec::with_capacity(ptx.len() + 1);
            nul_ptx.extend_from_slice(ptx);
            nul_ptx.push(0);
            Self::load_data(Arc::clone(dev.driver()), &nul_ptx)
        }
    }

    /// Look up a compiled `__global__` kernel function by C symbol name (`cuModuleGetFunction`).
    pub fn get_function(&self, name: &str) -> Result<CudaFunction, CudaError> {
        let cname = CString::new(name)
            .map_err(|_| CudaError::InvalidArgument(format!("interior NUL in kernel name {name:?}")))?;
        let mut func: CuFunction = ptr::null_mut();
        self.driver.check("cuModuleGetFunction", unsafe {
            (self.driver.cu_module_get_function)(&mut func, self.module, cname.as_ptr())
        })?;
        Ok(CudaFunction {
            driver: Arc::clone(&self.driver),
            func,
        })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            let _ = unsafe { (self.driver.cu_module_unload)(self.module) };
            self.module = ptr::null_mut();
        }
    }
}

/// Handle to a compiled CUDA kernel function (`CUfunction`).
///
/// The parent [`CudaModule`] must remain alive for as long as this function handle is launched.
#[derive(Clone)]
pub struct CudaFunction {
    driver: Arc<CudaDriver>,
    func: CuFunction,
}

unsafe impl Send for CudaFunction {}
unsafe impl Sync for CudaFunction {}

impl CudaFunction {
    pub fn raw(&self) -> CuFunction {
        self.func
    }

    /// Launch this CUDA kernel on `stream` (`cuLaunchKernel`).
    ///
    /// # Safety
    /// Every pointer in `kernel_params` must point to a valid argument matching the CUDA kernel's
    /// exact C ABI parameter types, and any device pointers referenced by the kernel must remain
    /// valid until the stream completes execution.
    pub unsafe fn launch(
        &self,
        cfg: LaunchConfig,
        stream: &CudaStream,
        kernel_params: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        if cfg.grid.x == 0 || cfg.grid.y == 0 || cfg.grid.z == 0 {
            return Ok(());
        }
        let rc = (self.driver.cu_launch_kernel)(
            self.func,
            cfg.grid.x,
            cfg.grid.y,
            cfg.grid.z,
            cfg.block.x,
            cfg.block.y,
            cfg.block.z,
            cfg.shared_mem_bytes,
            stream.raw(),
            kernel_params.as_mut_ptr(),
            ptr::null_mut(),
        );
        self.driver.check("cuLaunchKernel", rc)
    }
}

/// Captured CUDA Graph (`CUgraph`) freed automatically via `cuGraphDestroy`.
pub struct CudaGraph {
    driver: Arc<CudaDriver>,
    graph: CuGraph,
}

unsafe impl Send for CudaGraph {}
unsafe impl Sync for CudaGraph {}

impl CudaGraph {
    pub fn raw(&self) -> CuGraph {
        self.graph
    }

    /// Instantiate this captured graph into an executable [`CudaGraphExec`]
    /// (`cuGraphInstantiateWithFlags`).
    pub fn instantiate(&self, flags: u64) -> Result<CudaGraphExec, CudaError> {
        let mut exec: CuGraphExec = ptr::null_mut();
        self.driver.check("cuGraphInstantiateWithFlags", unsafe {
            (self.driver.cu_graph_instantiate_with_flags)(&mut exec, self.graph, flags)
        })?;
        Ok(CudaGraphExec {
            driver: Arc::clone(&self.driver),
            exec,
        })
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if !self.graph.is_null() {
            let _ = unsafe { (self.driver.cu_graph_destroy)(self.graph) };
            self.graph = ptr::null_mut();
        }
    }
}

/// Instantiated executable CUDA Graph (`CUgraphExec`) launched in ~2-5 us via `cuGraphLaunch`.
pub struct CudaGraphExec {
    driver: Arc<CudaDriver>,
    exec: CuGraphExec,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    pub fn raw(&self) -> CuGraphExec {
        self.exec
    }

    /// Replay the entire captured CUDA Graph on `stream` (`cuGraphLaunch`).
    pub fn launch(&self, stream: &CudaStream) -> Result<(), CudaError> {
        self.driver.check("cuGraphLaunch", unsafe {
            (self.driver.cu_graph_launch)(self.exec, stream.raw())
        })
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            let _ = unsafe { (self.driver.cu_graph_exec_destroy)(self.exec) };
            self.exec = ptr::null_mut();
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic NVRTC Runtime Compiler (Generalized Multi-Arch CUBIN + PTX Fallback)

type NvrtcProgram = *mut c_void;
type NvrtcResult = c_int;

type FnNvrtcCreateProgram = unsafe extern "C" fn(
    *mut NvrtcProgram,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> NvrtcResult;
type FnNvrtcCompileProgram =
    unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult;
type FnNvrtcGetSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult;
type FnNvrtcGetBuf = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult;
type FnNvrtcDestroyProgram = unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult;

/// Output binary produced by [`NvrtcCompiler`].
#[derive(Debug, Clone)]
pub struct CompiledCudaBinary {
    pub bytes: Vec<u8>,
    pub arch_target: String,
    pub is_cubin: bool,
}

/// Returns `true` when `VOICE_FORCE_NVRTC=1` (or `true`) requests runtime NVRTC compilation
/// instead of loading embedded portable `compute_75` PTX directly via `nvcuda.dll`.
pub fn force_nvrtc_enabled() -> bool {
    std::env::var("VOICE_FORCE_NVRTC")
        .map(|v| {
            let t = v.trim();
            t == "1" || t.eq_ignore_ascii_case("true")
        })
        .unwrap_or(false)
}

/// Compute primary & fallback NVRTC architecture flags for any NVIDIA GPU compute capability.
///
/// - Prefers native SASS CUBIN (`sm_{major}{minor}`) when `supports_cubin` is true.
/// - Falls back to portable PTX (`compute_80` for Ampere+ `major >= 8`, `compute_75` for Turing
///   `major == 7`) so `nvcuda.dll` JIT-compiles cleanly even if NVRTC is older than the GPU.
pub fn select_nvrtc_targets(major: i32, minor: i32, supports_cubin: bool) -> (String, Option<String>) {
    let primary = if supports_cubin {
        format!("sm_{major}{minor}")
    } else {
        format!("compute_{major}{minor}")
    };
    let fallback = if major >= 8 {
        Some("compute_80".to_string())
    } else if major == 7 {
        Some("compute_75".to_string())
    } else {
        None
    };
    (primary, fallback)
}

/// Dynamic wrapper around NVIDIA's `nvrtc64_*.dll` runtime compiler.
pub struct NvrtcCompiler {
    _lib: DynLib,
    create_program: FnNvrtcCreateProgram,
    compile_program: FnNvrtcCompileProgram,
    get_ptx_size: FnNvrtcGetSize,
    get_ptx: FnNvrtcGetBuf,
    get_cubin_size: Option<FnNvrtcGetSize>,
    get_cubin: Option<FnNvrtcGetBuf>,
    get_log_size: FnNvrtcGetSize,
    get_log: FnNvrtcGetBuf,
    destroy_program: FnNvrtcDestroyProgram,
}

unsafe impl Send for NvrtcCompiler {}
unsafe impl Sync for NvrtcCompiler {}

impl NvrtcCompiler {
    /// Load NVRTC from an explicit DLL path (e.g. `nvrtc64_120_0.dll`).
    pub fn load<P: AsRef<Path>>(dll_path: P) -> Result<Self, CudaError> {
        let path_str = dll_path.as_ref().to_string_lossy().into_owned();
        let lib = DynLib::load(&path_str)?;
        unsafe {
            Ok(Self {
                create_program: lib.symbol("nvrtcCreateProgram")?,
                compile_program: lib.symbol("nvrtcCompileProgram")?,
                get_ptx_size: lib.symbol("nvrtcGetPTXSize")?,
                get_ptx: lib.symbol("nvrtcGetPTX")?,
                get_cubin_size: lib.symbol("nvrtcGetCUBINSize").ok(),
                get_cubin: lib.symbol("nvrtcGetCUBIN").ok(),
                get_log_size: lib.symbol("nvrtcGetProgramLogSize")?,
                get_log: lib.symbol("nvrtcGetProgramLog")?,
                destroy_program: lib.symbol("nvrtcDestroyProgram")?,
                _lib: lib,
            })
        }
    }

    /// Discover an NVRTC DLL on the system from `VOICE_NVRTC_DLL`, `CUDA_PATH\bin`, or `PATH`.
    pub fn discover_dll_path() -> Option<PathBuf> {
        if let Some(explicit) = std::env::var_os("VOICE_NVRTC_DLL") {
            let p = PathBuf::from(explicit);
            if p.is_file() {
                return Some(p);
            }
        }
        let mut search_dirs: Vec<PathBuf> = Vec::new();
        if let Some(cuda_path) = std::env::var_os("CUDA_PATH") {
            search_dirs.push(PathBuf::from(cuda_path).join("bin"));
        }
        if let Some(path_var) = std::env::var_os("PATH") {
            search_dirs.extend(std::env::split_paths(&path_var));
        }
        for dir in search_dirs {
            let Ok(rd) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut matches: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| {
                            let low = n.to_ascii_lowercase();
                            low.starts_with("nvrtc64_") && low.ends_with(".dll") && !low.contains("builtins")
                        })
                        .unwrap_or(false)
                })
                .collect();
            matches.sort();
            if let Some(best) = matches.pop() {
                return Some(best);
            }
        }
        None
    }

    /// Compile header-free CUDA C source directly into portable PTX for a virtual compute
    /// architecture target (e.g. `"compute_75"` covering Turing, Ampere, Ada, Hopper, Blackwell+)
    /// strictly on CPU with zero GPU context required.
    pub fn compile_ptx(
        &self,
        source: &str,
        program_name: &str,
        compute_target: &str,
        extra_opts: &[&str],
    ) -> Result<CompiledCudaBinary, CudaError> {
        if !compute_target.starts_with("compute_") {
            return Err(CudaError::InvalidArgument(format!(
                "compile_ptx requires a virtual compute_* target (e.g. compute_75), got {compute_target:?}"
            )));
        }
        self.compile_single_target(source, program_name, compute_target, extra_opts)
    }

    /// Compile header-free CUDA C source for `(major, minor)` with automatic portable PTX fallback.
    pub fn compile_for_arch(
        &self,
        source: &str,
        program_name: &str,
        major: i32,
        minor: i32,
        extra_opts: &[&str],
    ) -> Result<CompiledCudaBinary, CudaError> {
        let supports_cubin = self.get_cubin_size.is_some() && self.get_cubin.is_some();
        let (primary, fallback) = select_nvrtc_targets(major, minor, supports_cubin);

        match self.compile_single_target(source, program_name, &primary, extra_opts) {
            Ok(bin) => Ok(bin),
            Err(primary_err) => {
                if let Some(fb) = fallback {
                    if fb != primary {
                        return self.compile_single_target(source, program_name, &fb, extra_opts);
                    }
                }
                Err(primary_err)
            }
        }
    }

    fn compile_single_target(
        &self,
        source: &str,
        program_name: &str,
        arch: &str,
        extra_opts: &[&str],
    ) -> Result<CompiledCudaBinary, CudaError> {
        let src_c = CString::new(source)
            .map_err(|_| CudaError::InvalidArgument("interior NUL in CUDA source".into()))?;
        let name_c = CString::new(program_name)
            .map_err(|_| CudaError::InvalidArgument("interior NUL in program name".into()))?;

        let mut prog: NvrtcProgram = ptr::null_mut();
        let rc = unsafe {
            (self.create_program)(
                &mut prog,
                src_c.as_ptr(),
                name_c.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            )
        };
        if rc != 0 {
            return Err(CudaError::NvrtcError {
                op: "nvrtcCreateProgram",
                code: rc,
                log: String::new(),
            });
        }

        let arch_opt = CString::new(format!("--gpu-architecture={arch}")).unwrap();
        let mut c_opts: Vec<CString> = vec![arch_opt];
        for &opt in extra_opts {
            if let Ok(c) = CString::new(opt) {
                c_opts.push(c);
            }
        }
        let ptr_opts: Vec<*const c_char> = c_opts.iter().map(|c| c.as_ptr()).collect();

        let comp_rc = unsafe {
            (self.compile_program)(prog, ptr_opts.len() as c_int, ptr_opts.as_ptr())
        };
        if comp_rc != 0 {
            let log = unsafe { self.read_log(prog) };
            let _ = unsafe { (self.destroy_program)(&mut prog) };
            return Err(CudaError::NvrtcError {
                op: "nvrtcCompileProgram",
                code: comp_rc,
                log,
            });
        }

        // Prefer CUBIN when compiling for `sm_*`
        if arch.starts_with("sm_") {
            if let (Some(get_sz), Some(get_bin)) = (self.get_cubin_size, self.get_cubin) {
                let mut sz: usize = 0;
                if unsafe { get_sz(prog, &mut sz) } == 0 && sz > 0 {
                    let mut bytes = vec![0u8; sz];
                    if unsafe { get_bin(prog, bytes.as_mut_ptr() as *mut c_char) } == 0 {
                        let _ = unsafe { (self.destroy_program)(&mut prog) };
                        return Ok(CompiledCudaBinary {
                            bytes,
                            arch_target: arch.to_string(),
                            is_cubin: true,
                        });
                    }
                }
            }
        }

        let mut ptx_sz: usize = 0;
        let rc_sz = unsafe { (self.get_ptx_size)(prog, &mut ptx_sz) };
        if rc_sz != 0 || ptx_sz == 0 {
            let _ = unsafe { (self.destroy_program)(&mut prog) };
            return Err(CudaError::NvrtcError {
                op: "nvrtcGetPTXSize",
                code: rc_sz,
                log: String::new(),
            });
        }
        let mut bytes = vec![0u8; ptx_sz];
        let rc_ptx = unsafe { (self.get_ptx)(prog, bytes.as_mut_ptr() as *mut c_char) };
        let _ = unsafe { (self.destroy_program)(&mut prog) };
        if rc_ptx != 0 {
            return Err(CudaError::NvrtcError {
                op: "nvrtcGetPTX",
                code: rc_ptx,
                log: String::new(),
            });
        }
        Ok(CompiledCudaBinary {
            bytes,
            arch_target: arch.to_string(),
            is_cubin: false,
        })
    }

    unsafe fn read_log(&self, prog: NvrtcProgram) -> String {
        let mut sz: usize = 0;
        let _ = (self.get_log_size)(prog, &mut sz);
        if sz == 0 {
            return String::new();
        }
        let mut buf = vec![0u8; sz];
        let _ = (self.get_log)(prog, buf.as_mut_ptr() as *mut c_char);
        let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..nul]).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Strictly CPU-only tests: never initialize CUDA or touch the GPU!

    #[test]
    fn abi_types_and_launch_config_math() {
        assert_eq!(std::mem::size_of::<CuDevicePtr>(), 8);
        assert_eq!(std::mem::size_of::<CuResult>(), 4);
        assert_eq!(std::mem::size_of::<CuDevice>(), 4);
        assert_eq!(StreamCaptureMode::Global as i32, 0);
        assert_eq!(StreamCaptureMode::ThreadLocal as i32, 1);
        assert_eq!(StreamCaptureMode::Relaxed as i32, 2);

        let cfg = LaunchConfig::linear(2049, 256).with_shared(1024);
        assert_eq!(cfg.grid, Dim3::new(9, 1, 1));
        assert_eq!(cfg.block, Dim3::new(256, 1, 1));
        assert_eq!(cfg.shared_mem_bytes, 1024);
        assert_eq!(Dim3::ceil_div(0, 128), 0);
        assert_eq!(Dim3::ceil_div(128, 128), 1);
        assert_eq!(Dim3::ceil_div(129, 128), 2);
    }

    #[test]
    fn multi_arch_nvrtc_target_selection() {
        // Generalized across Turing, Ampere, Ada, Hopper, Blackwell, and future GPUs
        assert_eq!(
            select_nvrtc_targets(7, 5, true),
            ("sm_75".to_string(), Some("compute_75".to_string()))
        );
        assert_eq!(
            select_nvrtc_targets(8, 6, true),
            ("sm_86".to_string(), Some("compute_80".to_string()))
        );
        assert_eq!(
            select_nvrtc_targets(8, 9, true),
            ("sm_89".to_string(), Some("compute_80".to_string()))
        );
        assert_eq!(
            select_nvrtc_targets(12, 0, true),
            ("sm_120".to_string(), Some("compute_80".to_string()))
        );
        assert_eq!(
            select_nvrtc_targets(12, 0, false),
            ("compute_120".to_string(), Some("compute_80".to_string()))
        );
    }

    #[test]
    fn cuda_error_display_formatting() {
        assert_eq!(cu_result_name(0), "CUDA_SUCCESS");
        assert_eq!(cu_result_name(2), "CUDA_ERROR_OUT_OF_MEMORY");
        let err = CudaError::DriverError {
            op: "cuMemAlloc_v2",
            code: 2,
            detail: String::new(),
        };
        assert!(err.to_string().contains("CUDA_ERROR_OUT_OF_MEMORY"));
    }

    #[test]
    #[ignore = "GPU smoke test: run only after coordinator grants GPU green light"]
    fn gpu_driver_smoke_alloc_copy_stream() {
        let driver = CudaDriver::load_and_init().expect("load nvcuda.dll and cuInit");
        assert!(driver.device_count().unwrap() >= 1);
        let dev = CudaDevice::new(driver, 0).expect("retain primary CUDA context");
        let stream = dev.create_stream().expect("create CUDA stream");
        let payload = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let buf = dev.upload_bytes(&payload).expect("HtoD upload");
        let mut back = [0u8; 8];
        buf.copy_to_host(&mut back).expect("DtoH download");
        stream.synchronize().expect("stream sync");
        assert_eq!(back, payload);
    }
}
