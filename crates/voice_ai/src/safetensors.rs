//! Zero-dependency pure-Rust `.safetensors` reader.
//!
//! Uses only the Rust standard library (`std`) plus minimal Win32 `kernel32`
//! memory-mapping FFI on Windows for instant zero-copy access to multi-gigabyte
//! model checkpoints.
//!
//! Format specification:
//! - Bytes `0..8`: little-endian `u64` header byte length `N`
//! - Bytes `8..(8 + N)`: UTF-8 JSON header mapping tensor names to
//!   `{ "dtype": "...", "shape": [...], "data_offsets": [start, end] }` plus optional `"__metadata__"`
//! - Bytes `(8 + N)..`: raw little-endian tensor payloads addressed by `[start, end)`

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

/// Upper bound on JSON header size (100 MiB) to guard against malformed/malicious files.
pub const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// Supported safetensors element data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    Bool,
    U8,
    I8,
    U16,
    I16,
    F16,
    BF16,
    F8E4M3,
    F8E5M2,
    U32,
    I32,
    F32,
    U64,
    I64,
    F64,
}

impl DType {
    /// Parse a safetensors dtype tag string.
    pub fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "BOOL" => Some(Self::Bool),
            "U8" => Some(Self::U8),
            "I8" => Some(Self::I8),
            "U16" => Some(Self::U16),
            "I16" => Some(Self::I16),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::BF16),
            "F8_E4M3" => Some(Self::F8E4M3),
            "F8_E5M2" => Some(Self::F8E5M2),
            "U32" => Some(Self::U32),
            "I32" => Some(Self::I32),
            "F32" => Some(Self::F32),
            "U64" => Some(Self::U64),
            "I64" => Some(Self::I64),
            "F64" => Some(Self::F64),
            _ => None,
        }
    }

    /// Canonical safetensors string tag.
    pub fn as_tag(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
            Self::U32 => "U32",
            Self::I32 => "I32",
            Self::F32 => "F32",
            Self::U64 => "U64",
            Self::I64 => "I64",
            Self::F64 => "F64",
        }
    }

    /// Size in bytes of a single element of this dtype.
    pub fn byte_size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_tag())
    }
}

/// Errors produced when parsing or accessing a `.safetensors` file.
#[derive(Debug)]
pub enum SafeTensorsError {
    Io(io::Error),
    FileTooSmall { file_len: u64 },
    HeaderTooLarge { header_len: u64 },
    TruncatedHeader { expected: u64, available: u64 },
    InvalidUtf8(std::str::Utf8Error),
    JsonParse { offset: usize, message: String },
    UnknownDType(String),
    MissingField { tensor: String, field: &'static str },
    InvalidOffsets { tensor: String, start: u64, end: u64, data_len: u64 },
    ByteSizeMismatch { tensor: String, expected: u64, actual: u64 },
    ShapeOverflow { tensor: String },
    TensorNotFound(String),
    DTypeMismatch { tensor: String, expected: DType, actual: DType },
    MmapFailed(String),
}

impl fmt::Display for SafeTensorsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::FileTooSmall { file_len } => {
                write!(f, "safetensors file too small ({file_len} bytes; need >= 8)")
            }
            Self::HeaderTooLarge { header_len } => {
                write!(f, "safetensors header length {header_len} exceeds limit {MAX_HEADER_BYTES}")
            }
            Self::TruncatedHeader { expected, available } => {
                write!(f, "truncated safetensors header: need {expected} bytes, file has {available}")
            }
            Self::InvalidUtf8(e) => write!(f, "invalid UTF-8 in safetensors header: {e}"),
            Self::JsonParse { offset, message } => {
                write!(f, "JSON parse error at byte {offset}: {message}")
            }
            Self::UnknownDType(tag) => write!(f, "unknown safetensors dtype: {tag:?}"),
            Self::MissingField { tensor, field } => {
                write!(f, "tensor {tensor:?} missing required field {field:?}")
            }
            Self::InvalidOffsets { tensor, start, end, data_len } => write!(
                f,
                "tensor {tensor:?} has invalid data_offsets [{start}, {end}) for payload len {data_len}"
            ),
            Self::ByteSizeMismatch { tensor, expected, actual } => write!(
                f,
                "tensor {tensor:?} byte size mismatch: shape*dtype={expected}, offsets span={actual}"
            ),
            Self::ShapeOverflow { tensor } => {
                write!(f, "tensor {tensor:?} shape element count overflowed u64")
            }
            Self::TensorNotFound(name) => write!(f, "tensor {name:?} not found"),
            Self::DTypeMismatch { tensor, expected, actual } => {
                write!(f, "tensor {tensor:?} dtype mismatch: expected {expected}, got {actual}")
            }
            Self::MmapFailed(msg) => write!(f, "memory mapping failed: {msg}"),
        }
    }
}

impl std::error::Error for SafeTensorsError {}

impl From<io::Error> for SafeTensorsError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Metadata for a single tensor entry inside a `.safetensors` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    /// Start byte offset relative to the start of the tensor data section (`8 + header_len`).
    pub data_start: u64,
    /// Exclusive end byte offset relative to the start of the tensor data section.
    pub data_end: u64,
}

impl TensorInfo {
    /// Total number of scalar elements in this tensor.
    pub fn num_elements(&self) -> Result<u64, SafeTensorsError> {
        let mut prod: u64 = 1;
        for &dim in &self.shape {
            prod = prod
                .checked_mul(dim)
                .ok_or_else(|| SafeTensorsError::ShapeOverflow { tensor: self.name.clone() })?;
        }
        Ok(prod)
    }

    /// Byte length of the tensor payload (`data_end - data_start`).
    pub fn byte_len(&self) -> u64 {
        self.data_end.saturating_sub(self.data_start)
    }
}

/// Parsed `.safetensors` header without loading or mapping the tensor payload.
#[derive(Debug, Clone)]
pub struct SafeTensorsHeader {
    pub header_len: u64,
    pub data_offset: u64,
    pub file_len: u64,
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, TensorInfo>,
}

impl SafeTensorsHeader {
    /// Read and validate only the header of a `.safetensors` file on disk (no payload read).
    pub fn read_header_only<P: AsRef<Path>>(path: P) -> Result<Self, SafeTensorsError> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < 8 {
            return Err(SafeTensorsError::FileTooSmall { file_len });
        }
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len > MAX_HEADER_BYTES {
            return Err(SafeTensorsError::HeaderTooLarge { header_len });
        }
        let data_offset = 8u64
            .checked_add(header_len)
            .ok_or(SafeTensorsError::HeaderTooLarge { header_len })?;
        if data_offset > file_len {
            return Err(SafeTensorsError::TruncatedHeader {
                expected: data_offset,
                available: file_len,
            });
        }
        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes)?;
        parse_header_json(&header_bytes, header_len, file_len)
    }

    /// Parse a safetensors header from an in-memory buffer containing the full file.
    pub fn parse_from_slice(bytes: &[u8]) -> Result<Self, SafeTensorsError> {
        let file_len = bytes.len() as u64;
        if file_len < 8 {
            return Err(SafeTensorsError::FileTooSmall { file_len });
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        if header_len > MAX_HEADER_BYTES {
            return Err(SafeTensorsError::HeaderTooLarge { header_len });
        }
        let data_offset = 8u64
            .checked_add(header_len)
            .ok_or(SafeTensorsError::HeaderTooLarge { header_len })?;
        if data_offset > file_len {
            return Err(SafeTensorsError::TruncatedHeader {
                expected: data_offset,
                available: file_len,
            });
        }
        let header_slice = &bytes[8..(data_offset as usize)];
        parse_header_json(header_slice, header_len, file_len)
    }

    /// Look up tensor metadata by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Number of tensors in this checkpoint.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns `true` if the file contains zero tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

/// Memory-mapped or byte-backed `.safetensors` archive with zero-copy tensor slice access.
pub struct SafeTensorsFile {
    header: SafeTensorsHeader,
    backing: Backing,
}

enum Backing {
    Owned(Vec<u8>),
    #[cfg(windows)]
    Mmap(WinMmap),
}

impl Backing {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            #[cfg(windows)]
            Self::Mmap(m) => m.as_slice(),
        }
    }
}

impl SafeTensorsFile {
    /// Open a `.safetensors` file from disk using read-only OS memory mapping on Windows.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, SafeTensorsError> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < 8 {
            return Err(SafeTensorsError::FileTooSmall { file_len });
        }
        #[cfg(windows)]
        let backing = {
            let mmap = WinMmap::map_readonly(&file, file_len)?;
            Backing::Mmap(mmap)
        };
        #[cfg(not(windows))]
        let backing = {
            let mut file = file;
            let mut buf = Vec::with_capacity(file_len as usize);
            file.read_to_end(&mut buf)?;
            Backing::Owned(buf)
        };
        let header = SafeTensorsHeader::parse_from_slice(backing.as_slice())?;
        Ok(Self { header, backing })
    }

    /// Construct a `SafeTensorsFile` from an owned byte buffer.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, SafeTensorsError> {
        let header = SafeTensorsHeader::parse_from_slice(&bytes)?;
        Ok(Self {
            header,
            backing: Backing::Owned(bytes),
        })
    }

    /// Access the parsed header metadata.
    pub fn header(&self) -> &SafeTensorsHeader {
        &self.header
    }

    /// Number of tensors in this file.
    pub fn len(&self) -> usize {
        self.header.len()
    }

    /// Returns `true` if there are no tensors in this file.
    pub fn is_empty(&self) -> bool {
        self.header.is_empty()
    }

    /// Look up tensor metadata by name.
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.header.tensor(name)
    }

    /// Iterate over all `(name, info)` pairs in deterministic sorted order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &TensorInfo)> {
        self.header.tensors.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Zero-copy raw byte slice for `name`.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], SafeTensorsError> {
        let info = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| SafeTensorsError::TensorNotFound(name.to_string()))?;
        let base = self.header.data_offset as usize;
        let start = base + info.data_start as usize;
        let end = base + info.data_end as usize;
        Ok(&self.backing.as_slice()[start..end])
    }

    /// Zero-copy `U8` tensor slice.
    pub fn tensor_u8(&self, name: &str) -> Result<&[u8], SafeTensorsError> {
        let info = self.require_dtype(name, DType::U8)?;
        let base = self.header.data_offset as usize;
        Ok(&self.backing.as_slice()[base + info.data_start as usize..base + info.data_end as usize])
    }

    /// Zero-copy `I8` tensor slice.
    pub fn tensor_i8(&self, name: &str) -> Result<&[i8], SafeTensorsError> {
        let info = self.require_dtype(name, DType::I8)?;
        let base = self.header.data_offset as usize;
        let bytes =
            &self.backing.as_slice()[base + info.data_start as usize..base + info.data_end as usize];
        // SAFETY: `i8` has alignment 1 and identical layout to `u8`.
        let slice = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, bytes.len()) };
        Ok(slice)
    }

    /// Read a `F32` tensor into a host `Vec<f32>`.
    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, SafeTensorsError> {
        let _ = self.require_dtype(name, DType::F32)?;
        let bytes = self.tensor_bytes(name)?;
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }

    /// Read raw `u16` bit patterns of a `BF16` tensor.
    pub fn tensor_bf16_bits(&self, name: &str) -> Result<Vec<u16>, SafeTensorsError> {
        let _ = self.require_dtype(name, DType::BF16)?;
        let bytes = self.tensor_bytes(name)?;
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for chunk in bytes.chunks_exact(2) {
            out.push(u16::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }

    /// Read a `BF16` tensor converted to `f32`.
    pub fn tensor_bf16_to_f32(&self, name: &str) -> Result<Vec<f32>, SafeTensorsError> {
        let _ = self.require_dtype(name, DType::BF16)?;
        let bytes = self.tensor_bytes(name)?;
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for chunk in bytes.chunks_exact(2) {
            out.push(bf16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap())));
        }
        Ok(out)
    }

    /// Read raw `u16` bit patterns of an `F16` tensor.
    pub fn tensor_f16_bits(&self, name: &str) -> Result<Vec<u16>, SafeTensorsError> {
        let _ = self.require_dtype(name, DType::F16)?;
        let bytes = self.tensor_bytes(name)?;
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for chunk in bytes.chunks_exact(2) {
            out.push(u16::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }

    /// Read an `F16` tensor converted to `f32`.
    pub fn tensor_f16_to_f32(&self, name: &str) -> Result<Vec<f32>, SafeTensorsError> {
        let _ = self.require_dtype(name, DType::F16)?;
        let bytes = self.tensor_bytes(name)?;
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for chunk in bytes.chunks_exact(2) {
            out.push(f16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap())));
        }
        Ok(out)
    }

    fn require_dtype(&self, name: &str, expected: DType) -> Result<&TensorInfo, SafeTensorsError> {
        let info = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| SafeTensorsError::TensorNotFound(name.to_string()))?;
        if info.dtype != expected {
            return Err(SafeTensorsError::DTypeMismatch {
                tensor: name.to_string(),
                expected,
                actual: info.dtype,
            });
        }
        Ok(info)
    }
}

// ---------------------------------------------------------------------------
// IEEE-754 BF16 / F16 conversion helpers (100% pure Rust)

/// Convert IEEE BF16 bits to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert `f32` to IEEE BF16 bits using round-to-nearest-even (matching hardware/CUDA).
#[inline]
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    // Preserve NaN payload as quiet NaN
    if (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Convert IEEE 754 binary16 (F16) bits to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal binary16 -> normalize into binary32
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let exp32 = ((e + 127) as u32) << 23;
            sign | exp32 | (m << 13)
        }
    } else if exp == 31 {
        // Inf or NaN
        let mant32 = if mant != 0 { (mant << 13) | 0x0040_0000 } else { 0 };
        sign | 0x7F80_0000 | mant32
    } else {
        let exp32 = (exp + (127 - 15)) << 23;
        sign | exp32 | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

// ---------------------------------------------------------------------------
// HuggingFace cache discovery helper (portable, zero hardcoded usernames)

/// Locate the HuggingFace Hub cache root directory from standard environment variables
/// (`HF_HUB_CACHE`, `HF_HOME`, `USERPROFILE`, or `HOME`) without any hardcoded usernames.
pub fn hf_hub_cache_dir() -> Option<PathBuf> {
    if let Some(hub) = std::env::var_os("HF_HUB_CACHE") {
        let p = PathBuf::from(hub);
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Some(hf_home) = std::env::var_os("HF_HOME") {
        let p = PathBuf::from(hf_home).join("hub");
        if p.is_dir() {
            return Some(p);
        }
    }
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    let p = PathBuf::from(home).join(".cache").join("huggingface").join("hub");
    if p.is_dir() {
        Some(p)
    } else {
        None
    }
}

/// Locate a cached file inside a HuggingFace repo snapshot directory, e.g.
/// `find_hf_cached_file("models--tencent--HY-MT1.5-1.8B", "model.safetensors")`.
pub fn find_hf_cached_file(repo_folder: &str, filename: &str) -> Option<PathBuf> {
    let snapshots_dir = hf_hub_cache_dir()?.join(repo_folder).join("snapshots");
    let entries = std::fs::read_dir(&snapshots_dir).ok()?;
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for snap in dirs {
        let candidate = snap.join(filename);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency Windows read-only memory mapping via kernel32

#[cfg(windows)]
struct WinMmap {
    ptr: *const u8,
    len: usize,
    mapping_handle: *mut std::ffi::c_void,
}

#[cfg(windows)]
unsafe impl Send for WinMmap {}
#[cfg(windows)]
unsafe impl Sync for WinMmap {}

#[cfg(windows)]
impl WinMmap {
    fn map_readonly(file: &File, file_len: u64) -> Result<Self, SafeTensorsError> {
        use std::ffi::c_void;
        use std::os::windows::io::AsRawHandle;

        const PAGE_READONLY: u32 = 0x02;
        const FILE_MAP_READ: u32 = 0x0004;

        #[link(name = "kernel32")]
        extern "system" {
            fn CreateFileMappingW(
                h_file: *mut c_void,
                lp_file_mapping_attributes: *const c_void,
                fl_protect: u32,
                dw_maximum_size_high: u32,
                dw_maximum_size_low: u32,
                lp_name: *const u16,
            ) -> *mut c_void;
            fn MapViewOfFile(
                h_file_mapping_object: *mut c_void,
                dw_desired_access: u32,
                dw_file_offset_high: u32,
                dw_file_offset_low: u32,
                dw_number_of_bytes_to_map: usize,
            ) -> *mut c_void;
            fn CloseHandle(h_object: *mut c_void) -> i32;
        }

        let len = usize::try_from(file_len)
            .map_err(|_| SafeTensorsError::MmapFailed(format!("file_len {file_len} exceeds usize")))?;
        if len == 0 {
            return Err(SafeTensorsError::FileTooSmall { file_len: 0 });
        }

        let raw_handle = file.as_raw_handle() as *mut c_void;
        let mapping = unsafe {
            CreateFileMappingW(raw_handle, std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null())
        };
        if mapping.is_null() {
            return Err(SafeTensorsError::MmapFailed(format!(
                "CreateFileMappingW failed: {}",
                io::Error::last_os_error()
            )));
        }

        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
        if view.is_null() {
            let err = io::Error::last_os_error();
            unsafe {
                CloseHandle(mapping);
            }
            return Err(SafeTensorsError::MmapFailed(format!("MapViewOfFile failed: {err}")));
        }

        Ok(Self {
            ptr: view as *const u8,
            len,
            mapping_handle: mapping,
        })
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(windows)]
impl Drop for WinMmap {
    fn drop(&mut self) {
        use std::ffi::c_void;

        #[link(name = "kernel32")]
        extern "system" {
            fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
            fn CloseHandle(h_object: *mut c_void) -> i32;
        }

        unsafe {
            if !self.ptr.is_null() {
                UnmapViewOfFile(self.ptr as *const c_void);
            }
            if !self.mapping_handle.is_null() {
                CloseHandle(self.mapping_handle);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-dependency RFC-8259 JSON parser tailored for safetensors headers

fn parse_header_json(
    header_bytes: &[u8],
    header_len: u64,
    file_len: u64,
) -> Result<SafeTensorsHeader, SafeTensorsError> {
    let text = std::str::from_utf8(header_bytes).map_err(SafeTensorsError::InvalidUtf8)?;
    let data_offset = 8 + header_len;
    let data_len = file_len - data_offset;

    let mut parser = JsonCursor::new(text);
    parser.skip_ws();
    parser.expect_byte(b'{')?;
    parser.skip_ws();

    let mut metadata = BTreeMap::new();
    let mut tensors = BTreeMap::new();

    if parser.peek() == Some(b'}') {
        parser.pos += 1;
    } else {
        loop {
            parser.skip_ws();
            let key = parser.parse_string()?;
            parser.skip_ws();
            parser.expect_byte(b':')?;
            parser.skip_ws();

            if key == "__metadata__" {
                metadata = parser.parse_string_map()?;
            } else {
                let info = parser.parse_tensor_info(&key, data_len)?;
                tensors.insert(key, info);
            }

            parser.skip_ws();
            match parser.peek() {
                Some(b',') => {
                    parser.pos += 1;
                }
                Some(b'}') => {
                    parser.pos += 1;
                    break;
                }
                other => {
                    return Err(parser.err(format!("expected ',' or '}}', got {other:?}")));
                }
            }
        }
    }

    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(parser.err("trailing characters after JSON header object"));
    }

    Ok(SafeTensorsHeader {
        header_len,
        data_offset,
        file_len,
        metadata,
        tensors,
    })
}

struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self, msg: impl Into<String>) -> SafeTensorsError {
        SafeTensorsError::JsonParse {
            offset: self.pos,
            message: msg.into(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), SafeTensorsError> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            other => Err(self.err(format!("expected {:?}, got {other:?}", expected as char))),
        }
    }

    fn parse_string(&mut self) -> Result<String, SafeTensorsError> {
        self.expect_byte(b'"')?;
        let start = self.pos;
        // Fast path: scan until '"' or '\'
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(SafeTensorsError::InvalidUtf8)?
                    .to_string();
                self.pos += 1;
                return Ok(s);
            }
            if b == b'\\' {
                break;
            }
            self.pos += 1;
        }
        // Slow path with escape sequences
        let mut out = String::from(
            std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(SafeTensorsError::InvalidUtf8)?,
        );
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err(self.err("unterminated escape sequence"));
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0C'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // UTF-16 surrogate pair
                                if self.pos + 2 > self.bytes.len()
                                    || self.bytes[self.pos] != b'\\'
                                    || self.bytes[self.pos + 1] != b'u'
                                {
                                    return Err(self.err("expected low surrogate after high surrogate"));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(self.err("invalid low surrogate"));
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                let ch = char::from_u32(cp)
                                    .ok_or_else(|| self.err("invalid unicode scalar"))?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(code as u32)
                                    .ok_or_else(|| self.err("invalid unicode code point"))?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(self.err(format!("invalid JSON escape \\{}", other as char)));
                        }
                    }
                }
                _ => {
                    // Copy full UTF-8 character safely
                    let ch_start = self.pos - 1;
                    let s = std::str::from_utf8(&self.bytes[ch_start..])
                        .map_err(SafeTensorsError::InvalidUtf8)?;
                    let ch = s.chars().next().ok_or_else(|| self.err("unexpected EOF in string"))?;
                    out.push(ch);
                    self.pos = ch_start + ch.len_utf8();
                }
            }
        }
        Err(self.err("unterminated JSON string"))
    }

    fn parse_hex4(&mut self) -> Result<u16, SafeTensorsError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.err("truncated \\uXXXX escape"));
        }
        let mut val: u16 = 0;
        for _ in 0..4 {
            let b = self.bytes[self.pos];
            self.pos += 1;
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(self.err("invalid hex digit in \\uXXXX")),
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn parse_u64(&mut self) -> Result<u64, SafeTensorsError> {
        let start = self.pos;
        let mut val: u64 = 0;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                val = val
                    .checked_mul(10)
                    .and_then(|v| v.checked_add((b - b'0') as u64))
                    .ok_or_else(|| self.err("u64 integer overflow"))?;
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err("expected unsigned integer"));
        }
        Ok(val)
    }

    fn parse_u64_array(&mut self) -> Result<Vec<u64>, SafeTensorsError> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            self.skip_ws();
            out.push(self.parse_u64()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                other => return Err(self.err(format!("expected ',' or ']', got {other:?}"))),
            }
        }
    }

    fn parse_string_map(&mut self) -> Result<BTreeMap<String, String>, SafeTensorsError> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(map);
        }
        loop {
            self.skip_ws();
            let k = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            let v = self.parse_string()?;
            map.insert(k, v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(map);
                }
                other => return Err(self.err(format!("expected ',' or '}}', got {other:?}"))),
            }
        }
    }

    fn parse_tensor_info(&mut self, name: &str, data_len: u64) -> Result<TensorInfo, SafeTensorsError> {
        self.expect_byte(b'{')?;
        self.skip_ws();

        let mut dtype: Option<DType> = None;
        let mut shape: Option<Vec<u64>> = None;
        let mut offsets: Option<(u64, u64)> = None;

        if self.peek() == Some(b'}') {
            self.pos += 1;
        } else {
            loop {
                self.skip_ws();
                let field = self.parse_string()?;
                self.skip_ws();
                self.expect_byte(b':')?;
                self.skip_ws();

                match field.as_str() {
                    "dtype" => {
                        let tag = self.parse_string()?;
                        dtype = Some(
                            DType::from_tag(&tag).ok_or(SafeTensorsError::UnknownDType(tag))?,
                        );
                    }
                    "shape" => {
                        shape = Some(self.parse_u64_array()?);
                    }
                    "data_offsets" => {
                        let arr = self.parse_u64_array()?;
                        if arr.len() != 2 {
                            return Err(self.err("data_offsets must have exactly 2 elements"));
                        }
                        offsets = Some((arr[0], arr[1]));
                    }
                    _ => self.skip_value()?,
                }

                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        break;
                    }
                    other => {
                        return Err(self.err(format!("expected ',' or '}}', got {other:?}")));
                    }
                }
            }
        }

        let dtype = dtype.ok_or_else(|| SafeTensorsError::MissingField {
            tensor: name.to_string(),
            field: "dtype",
        })?;
        let shape = shape.ok_or_else(|| SafeTensorsError::MissingField {
            tensor: name.to_string(),
            field: "shape",
        })?;
        let (data_start, data_end) = offsets.ok_or_else(|| SafeTensorsError::MissingField {
            tensor: name.to_string(),
            field: "data_offsets",
        })?;

        if data_start > data_end || data_end > data_len {
            return Err(SafeTensorsError::InvalidOffsets {
                tensor: name.to_string(),
                start: data_start,
                end: data_end,
                data_len,
            });
        }

        let info = TensorInfo {
            name: name.to_string(),
            dtype,
            shape,
            data_start,
            data_end,
        };
        let numel = info.num_elements()?;
        let expected_bytes = numel
            .checked_mul(dtype.byte_size() as u64)
            .ok_or_else(|| SafeTensorsError::ShapeOverflow {
                tensor: name.to_string(),
            })?;
        let actual_bytes = data_end - data_start;
        if expected_bytes != actual_bytes {
            return Err(SafeTensorsError::ByteSizeMismatch {
                tensor: name.to_string(),
                expected: expected_bytes,
                actual: actual_bytes,
            });
        }

        Ok(info)
    }

    fn skip_value(&mut self) -> Result<(), SafeTensorsError> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    let _ = self.parse_string()?;
                    self.skip_ws();
                    self.expect_byte(b':')?;
                    self.skip_value()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        other => return Err(self.err(format!("unexpected {other:?} in object"))),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        other => return Err(self.err(format!("unexpected {other:?} in array"))),
                    }
                }
            }
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(())
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(())
            }
            Some(b'n') if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(())
            }
            Some(b'-' | b'0'..=b'9') => {
                while let Some(b) = self.peek() {
                    if matches!(b, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                Ok(())
            }
            other => Err(self.err(format!("unexpected token {other:?}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_safetensors() -> Vec<u8> {
        // Pack BF16 [2], F16 [2], F32 [2], I8 [3], U8 [3]
        let mut payload = Vec::new();

        let bf16_start = payload.len();
        for &v in &[1.5f32, -2.25f32] {
            payload.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let bf16_end = payload.len();

        let f16_start = payload.len();
        // 1.0 = 0x3C00, -0.5 = 0xB800
        for &bits in &[0x3C00u16, 0xB800u16] {
            payload.extend_from_slice(&bits.to_le_bytes());
        }
        let f16_end = payload.len();

        let f32_start = payload.len();
        for &v in &[3.25f32, -7.5f32] {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let f32_end = payload.len();

        let i8_start = payload.len();
        payload.extend_from_slice(&[(-128i8) as u8, 0u8, 127u8]);
        let i8_end = payload.len();

        let u8_start = payload.len();
        payload.extend_from_slice(&[1u8, 42u8, 255u8]);
        let u8_end = payload.len();

        let header_json = format!(
            concat!(
                "{{\"__metadata__\":{{\"format\":\"pt\",\"note\":\"hi\\nworld\"}},",
                "\"t_bf16\":{{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[{},{}]}},",
                "\"t_f16\":{{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[{},{}]}},",
                "\"t_f32\":{{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[{},{}]}},",
                "\"t_i8\":{{\"dtype\":\"I8\",\"shape\":[3],\"data_offsets\":[{},{}]}},",
                "\"t_u8\":{{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[{},{}]}}}}"
            ),
            bf16_start, bf16_end, f16_start, f16_end, f32_start, f32_end, i8_start, i8_end, u8_start, u8_end
        );

        let mut out = Vec::new();
        out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        out.extend_from_slice(header_json.as_bytes());
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn synthetic_round_trip_all_core_dtypes() {
        let raw = build_synthetic_safetensors();
        let st = SafeTensorsFile::from_bytes(raw).expect("parse synthetic safetensors");
        assert_eq!(st.len(), 5);
        assert_eq!(st.header().metadata.get("format").map(String::as_str), Some("pt"));
        assert_eq!(st.header().metadata.get("note").map(String::as_str), Some("hi\nworld"));

        assert_eq!(st.tensor_bf16_to_f32("t_bf16").unwrap(), vec![1.5f32, -2.25f32]);
        assert_eq!(st.tensor_f16_to_f32("t_f16").unwrap(), vec![1.0f32, -0.5f32]);
        assert_eq!(st.tensor_f32("t_f32").unwrap(), vec![3.25f32, -7.5f32]);
        assert_eq!(st.tensor_i8("t_i8").unwrap(), &[-128i8, 0, 127]);
        assert_eq!(st.tensor_u8("t_u8").unwrap(), &[1u8, 42, 255]);

        // DType mismatch error check
        assert!(matches!(
            st.tensor_f32("t_bf16"),
            Err(SafeTensorsError::DTypeMismatch { .. })
        ));
    }

    #[test]
    fn ieee_bf16_and_f16_conversions() {
        assert_eq!(bf16_to_f32(f32_to_bf16(0.0)), 0.0);
        assert_eq!(bf16_to_f32(f32_to_bf16(-1.0)), -1.0);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
        assert_eq!(bf16_to_f32(f32_to_bf16(f32::INFINITY)), f32::INFINITY);

        // F16 special values: +0, -0, +inf, -inf, subnormal 2^-24, normal 65504
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());
        assert!((f16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
    }

    #[test]
    fn rejects_malformed_offsets_and_size_mismatch() {
        let bad_hdr = r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#;
        let mut buf = Vec::new();
        buf.extend_from_slice(&(bad_hdr.len() as u64).to_le_bytes());
        buf.extend_from_slice(bad_hdr.as_bytes());
        buf.extend_from_slice(&[0u8; 8]);
        assert!(matches!(
            SafeTensorsFile::from_bytes(buf),
            Err(SafeTensorsError::ByteSizeMismatch { .. })
        ));
    }

    #[test]
    fn parses_real_cached_hymt15_safetensors() {
        let Some(path) = find_hf_cached_file("models--tencent--HY-MT1.5-1.8B", "model.safetensors")
        else {
            eprintln!("Skipping HY-MT1.5-1.8B test: checkpoint not found in HF cache");
            return;
        };
        let hdr = SafeTensorsHeader::read_header_only(&path).expect("read HY-MT1.5 header");
        assert_eq!(hdr.len(), 355, "HY-MT1.5-1.8B must have 355 tensors");

        let embed = hdr.tensor("model.embed_tokens.weight").expect("embed_tokens");
        assert_eq!(embed.dtype, DType::BF16);
        assert_eq!(embed.shape, vec![120818, 2048]);

        let lm_head = hdr.tensor("lm_head.weight").expect("lm_head");
        assert_eq!(lm_head.dtype, DType::BF16);
        assert_eq!(lm_head.shape, vec![120818, 2048]);

        let q_proj = hdr.tensor("model.layers.0.self_attn.q_proj.weight").expect("q_proj");
        assert_eq!(q_proj.shape, vec![2048, 2048]);
        let k_proj = hdr.tensor("model.layers.0.self_attn.k_proj.weight").expect("k_proj");
        assert_eq!(k_proj.shape, vec![512, 2048]);
        let q_norm = hdr.tensor("model.layers.0.self_attn.query_layernorm.weight").expect("q_norm");
        assert_eq!(q_norm.shape, vec![128]);
        let gate = hdr.tensor("model.layers.0.mlp.gate_proj.weight").expect("gate_proj");
        assert_eq!(gate.shape, vec![6144, 2048]);

        // Zero-copy mmap open & read real BF16 weights from model.norm.weight
        let st = SafeTensorsFile::open(&path).expect("mmap open HY-MT1.5 safetensors");
        let norm_w = st.tensor_bf16_to_f32("model.norm.weight").expect("read model.norm.weight");
        assert_eq!(norm_w.len(), 2048);
        assert!(norm_w.iter().all(|v| v.is_finite()));
        assert!(norm_w.iter().any(|&v| v.abs() > 1e-3));
    }

    #[test]
    fn parses_real_cached_qwen3_asr_1_7b_safetensors() {
        let Some(path) = find_hf_cached_file("models--Qwen--Qwen3-ASR-1.7B-hf", "model.safetensors")
        else {
            eprintln!("Skipping Qwen3-ASR-1.7B-hf test: checkpoint not found in HF cache");
            return;
        };
        let hdr = SafeTensorsHeader::read_header_only(&path).expect("read Qwen3-ASR-1.7B header");
        assert_eq!(hdr.len(), 707, "Qwen3-ASR-1.7B-hf must have 707 tensors");

        let conv1 = hdr.tensor("model.audio_tower.conv2d1.weight").expect("conv2d1.weight");
        assert_eq!(conv1.dtype, DType::BF16);
        assert_eq!(conv1.shape, vec![480, 1, 3, 3]);

        let conv_out = hdr.tensor("model.audio_tower.conv_out.weight").expect("conv_out.weight");
        assert_eq!(conv_out.dtype, DType::BF16);
        assert_eq!(conv_out.shape, vec![1024, 7680]);

        // Zero-copy mmap open & read real BF16 weights from conv2d1.bias
        let st = SafeTensorsFile::open(&path).expect("mmap open Qwen3-ASR-1.7B safetensors");
        let bias = st
            .tensor_bf16_to_f32("model.audio_tower.conv2d1.bias")
            .expect("read conv2d1.bias");
        assert_eq!(bias.len(), 480);
        assert!(bias.iter().all(|v| v.is_finite()));
    }
}
