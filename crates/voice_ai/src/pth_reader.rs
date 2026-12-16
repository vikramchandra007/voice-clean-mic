//! Safe, non-executing pure-Rust PyTorch ZIP `.pth` tensor extractor.
//!
//! Designed for loading checkpoints such as VoxCPM2's `audiovae.pth` directly from Rust
//! with ZERO Python, ZERO PyTorch, and ZERO external crate dependencies.
//!
//! # Security Model
//! Unlike Python's `pickle.load()`, this module NEVER executes code. Its static pickle
//! bytecode interpreter accepts ONLY a strict allowlist of inert PyTorch storage & tensor
//! descriptor globals (`collections.OrderedDict`, `torch._utils._rebuild_tensor_v2`,
//! `torch.*Storage`, etc.). Any unrecognized `GLOBAL` / `STACK_GLOBAL` (such as
//! `os.system`, `subprocess.Popen`, `builtins.eval`, etc.) is immediately rejected with
//! [`PthError::DisallowedGlobal`].

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::safetensors::{bf16_to_f32, f16_to_f32};

/// Maximum pickle metadata size accepted (64 MiB) to prevent OOM on corrupt archives.
pub const MAX_PICKLE_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum pickle opcode steps allowed per archive to guard against malformed loops.
pub const MAX_PICKLE_STEPS: usize = 5_000_000;

/// Endianness recorded in a PyTorch ZIP archive's `byteorder` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteOrder {
    Little,
    Big,
}

/// Element data type of a PyTorch tensor storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PthDType {
    Bool,
    U8,
    I8,
    I16,
    I32,
    I64,
    F16,
    BF16,
    F32,
    F64,
}

impl PthDType {
    /// Parse a PyTorch storage class name into its element dtype.
    pub fn from_storage_class(class_name: &str) -> Option<Self> {
        match class_name {
            "BoolStorage" => Some(Self::Bool),
            "ByteStorage" | "UntypedStorage" | "_UntypedStorage" => Some(Self::U8),
            "CharStorage" => Some(Self::I8),
            "ShortStorage" => Some(Self::I16),
            "IntStorage" => Some(Self::I32),
            "LongStorage" => Some(Self::I64),
            "HalfStorage" => Some(Self::F16),
            "BFloat16Storage" => Some(Self::BF16),
            "FloatStorage" => Some(Self::F32),
            "DoubleStorage" => Some(Self::F64),
            _ => None,
        }
    }

    /// Size in bytes of a single element.
    pub fn byte_size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 => 1,
            Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }

    /// Human-readable dtype tag.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F32 => "F32",
            Self::F64 => "F64",
        }
    }
}

impl fmt::Display for PthDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Errors produced when inspecting or reading a PyTorch `.pth` ZIP archive.
#[derive(Debug)]
pub enum PthError {
    Io(io::Error),
    InvalidZip(String),
    UnsupportedCompression { entry: String, method: u16 },
    MissingPickleEntry,
    PickleTooLarge(u64),
    PickleError { offset: usize, message: String },
    DisallowedGlobal { module: String, name: String },
    MissingStorageEntry { tensor: String, entry: String },
    StorageOutOfBounds { tensor: String, required: u64, available: u64 },
    TensorNotFound(String),
    DTypeMismatch { tensor: String, expected: PthDType, actual: PthDType },
    NonContiguousTensor { tensor: String },
}

impl fmt::Display for PthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::InvalidZip(msg) => write!(f, "invalid ZIP archive: {msg}"),
            Self::UnsupportedCompression { entry, method } => {
                write!(f, "ZIP entry {entry:?} uses unsupported compression method {method} (expected Stored=0)")
            }
            Self::MissingPickleEntry => write!(f, "no `data.pkl` entry found in PyTorch ZIP archive"),
            Self::PickleTooLarge(n) => write!(f, "pickle stream size {n} exceeds limit {MAX_PICKLE_BYTES}"),
            Self::PickleError { offset, message } => {
                write!(f, "pickle parse error at byte {offset}: {message}")
            }
            Self::DisallowedGlobal { module, name } => {
                write!(f, "blocked disallowed pickle global `{module}.{name}` (non-executing safety policy)")
            }
            Self::MissingStorageEntry { tensor, entry } => {
                write!(f, "tensor {tensor:?} references missing ZIP storage entry {entry:?}")
            }
            Self::StorageOutOfBounds { tensor, required, available } => {
                write!(f, "tensor {tensor:?} requires {required} bytes, but storage entry has only {available} bytes")
            }
            Self::TensorNotFound(name) => write!(f, "tensor {name:?} not found in archive"),
            Self::DTypeMismatch { tensor, expected, actual } => {
                write!(f, "tensor {tensor:?} dtype mismatch: expected {expected}, got {actual}")
            }
            Self::NonContiguousTensor { tensor } => {
                write!(f, "tensor {tensor:?} has non-contiguous strides")
            }
        }
    }
}

impl std::error::Error for PthError {}

impl From<io::Error> for PthError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Metadata for a single tensor discovered inside a PyTorch `.pth` checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PthTensorInfo {
    pub name: String,
    pub dtype: PthDType,
    pub shape: Vec<u64>,
    pub strides: Vec<u64>,
    /// Storage file key (e.g. `"0"`, `"100"`), corresponding to `{prefix}data/{storage_key}`.
    pub storage_key: String,
    /// Element offset within the storage entry.
    pub storage_offset: u64,
    /// Total number of elements stored in the backing storage file.
    pub storage_numel: u64,
    /// Original device tag stored in the checkpoint (e.g. `"cuda:0"` or `"cpu"`).
    pub location: String,
    pub requires_grad: bool,
    /// Full ZIP entry path backing this tensor (e.g. `"vae/data/0"`).
    pub archive_entry: String,
    /// Byte offset of this tensor's first element from the start of the `.pth` file.
    pub file_data_offset: u64,
    /// Exact byte length of this tensor's contiguous elements.
    pub byte_len: u64,
}

impl PthTensorInfo {
    /// Total number of elements in this tensor (`shape.iter().product()`).
    pub fn num_elements(&self) -> u64 {
        self.shape.iter().copied().fold(1u64, |acc, d| acc.saturating_mul(d))
    }

    /// Returns `true` if `strides` match standard row-major C-contiguous layout for `shape`.
    pub fn is_contiguous(&self) -> bool {
        if self.shape.len() != self.strides.len() {
            return false;
        }
        let mut expected: u64 = 1;
        for (&dim, &stride) in self.shape.iter().rev().zip(self.strides.iter().rev()) {
            if dim == 0 {
                return true;
            }
            if dim > 1 && stride != expected {
                return false;
            }
            expected = expected.saturating_mul(dim);
        }
        true
    }
}

/// Scalar metadata extracted from non-tensor entries in the `.pth` pickle (e.g. `sample_rate`).
#[derive(Debug, Clone, PartialEq)]
pub enum MetaScalar {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Bytes(Vec<u8>),
}

/// Parsed PyTorch ZIP `.pth` archive handle supporting safe metadata inspection and tensor reads.
pub struct PthArchive {
    path: Option<PathBuf>,
    in_memory: Option<Vec<u8>>,
    archive_prefix: String,
    byte_order: ByteOrder,
    zip_entries: HashMap<String, ZipEntry>,
    tensors: Vec<PthTensorInfo>,
    tensor_index: HashMap<String, usize>,
    metadata: BTreeMap<String, MetaScalar>,
}

impl PthArchive {
    /// Open and safely parse a PyTorch `.pth` ZIP archive from disk without executing any code.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, PthError> {
        let path_buf = path.as_ref().to_path_buf();
        let mut file = File::open(&path_buf)?;
        let entries = parse_zip_directory(&mut file)?;
        let mut archive = build_archive(&mut file, entries, Some(path_buf), None)?;
        // Validate every tensor's backing storage entry and resolve file offsets
        resolve_tensor_offsets(&mut file, &mut archive)?;
        Ok(archive)
    }

    /// Parse a PyTorch `.pth` ZIP archive from an in-memory byte buffer.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, PthError> {
        let mut cursor = io::Cursor::new(bytes.as_slice());
        let entries = parse_zip_directory(&mut cursor)?;
        let mut archive = build_archive(&mut cursor, entries, None, None)?;
        resolve_tensor_offsets(&mut cursor, &mut archive)?;
        archive.in_memory = Some(bytes);
        Ok(archive)
    }

    /// Prefix directory inside the ZIP archive (e.g. `"vae/"` or `"archive/"`).
    pub fn archive_prefix(&self) -> &str {
        &self.archive_prefix
    }

    /// Byte order recorded in the archive (`Little` or `Big`).
    pub fn byte_order(&self) -> ByteOrder {
        self.byte_order
    }

    /// Number of ZIP entries in this archive.
    pub fn zip_entry_count(&self) -> usize {
        self.zip_entries.len()
    }

    /// Number of tensors extracted from the pickle metadata.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns `true` if the archive contains zero tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Slice of all tensors in deterministic checkpoint order.
    pub fn tensors(&self) -> &[PthTensorInfo] {
        &self.tensors
    }

    /// Look up tensor metadata by name.
    pub fn tensor_info(&self, name: &str) -> Option<&PthTensorInfo> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    /// Flattened non-tensor scalar metadata (e.g. `"metadata.kwargs.sample_rate" -> Int(16000)`).
    pub fn metadata(&self) -> &BTreeMap<String, MetaScalar> {
        &self.metadata
    }

    /// Read raw contiguous bytes of a tensor directly from its ZIP storage entry.
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, PthError> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| PthError::TensorNotFound(name.to_string()))?;
        if !info.is_contiguous() {
            return Err(PthError::NonContiguousTensor {
                tensor: name.to_string(),
            });
        }
        let len = info.byte_len as usize;
        if let Some(buf) = &self.in_memory {
            let start = info.file_data_offset as usize;
            let end = start + len;
            return Ok(buf[start..end].to_vec());
        }
        let path = self
            .path
            .as_ref()
            .ok_or_else(|| PthError::InvalidZip("archive has no backing file or buffer".into()))?;
        let mut file = File::open(path)?;
        file.seek(SeekFrom::Start(info.file_data_offset))?;
        let mut out = vec![0u8; len];
        file.read_exact(&mut out)?;
        Ok(out)
    }

    /// Read an `F32` tensor into `Vec<f32>`.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>, PthError> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| PthError::TensorNotFound(name.to_string()))?;
        if info.dtype != PthDType::F32 {
            return Err(PthError::DTypeMismatch {
                tensor: name.to_string(),
                expected: PthDType::F32,
                actual: info.dtype,
            });
        }
        let raw = self.read_tensor_bytes(name)?;
        let mut out = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.chunks_exact(4) {
            let arr: [u8; 4] = chunk.try_into().unwrap();
            let v = match self.byte_order {
                ByteOrder::Little => f32::from_le_bytes(arr),
                ByteOrder::Big => f32::from_be_bytes(arr),
            };
            out.push(v);
        }
        Ok(out)
    }

    /// Read a `BF16` or `F16` or `F32` floating-point tensor converted to `Vec<f32>`.
    pub fn read_tensor_as_f32(&self, name: &str) -> Result<Vec<f32>, PthError> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| PthError::TensorNotFound(name.to_string()))?;
        let raw = self.read_tensor_bytes(name)?;
        match info.dtype {
            PthDType::F32 => {
                let mut out = Vec::with_capacity(raw.len() / 4);
                for c in raw.chunks_exact(4) {
                    let a: [u8; 4] = c.try_into().unwrap();
                    out.push(match self.byte_order {
                        ByteOrder::Little => f32::from_le_bytes(a),
                        ByteOrder::Big => f32::from_be_bytes(a),
                    });
                }
                Ok(out)
            }
            PthDType::BF16 => {
                let mut out = Vec::with_capacity(raw.len() / 2);
                for c in raw.chunks_exact(2) {
                    let a: [u8; 2] = c.try_into().unwrap();
                    let bits = match self.byte_order {
                        ByteOrder::Little => u16::from_le_bytes(a),
                        ByteOrder::Big => u16::from_be_bytes(a),
                    };
                    out.push(bf16_to_f32(bits));
                }
                Ok(out)
            }
            PthDType::F16 => {
                let mut out = Vec::with_capacity(raw.len() / 2);
                for c in raw.chunks_exact(2) {
                    let a: [u8; 2] = c.try_into().unwrap();
                    let bits = match self.byte_order {
                        ByteOrder::Little => u16::from_le_bytes(a),
                        ByteOrder::Big => u16::from_be_bytes(a),
                    };
                    out.push(f16_to_f32(bits));
                }
                Ok(out)
            }
            actual => Err(PthError::DTypeMismatch {
                tensor: name.to_string(),
                expected: PthDType::F32,
                actual,
            }),
        }
    }

    /// Read an `I32` tensor into `Vec<i32>`.
    pub fn read_tensor_i32(&self, name: &str) -> Result<Vec<i32>, PthError> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| PthError::TensorNotFound(name.to_string()))?;
        if info.dtype != PthDType::I32 {
            return Err(PthError::DTypeMismatch {
                tensor: name.to_string(),
                expected: PthDType::I32,
                actual: info.dtype,
            });
        }
        let raw = self.read_tensor_bytes(name)?;
        let mut out = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.chunks_exact(4) {
            let arr: [u8; 4] = chunk.try_into().unwrap();
            let v = match self.byte_order {
                ByteOrder::Little => i32::from_le_bytes(arr),
                ByteOrder::Big => i32::from_be_bytes(arr),
            };
            out.push(v);
        }
        Ok(out)
    }

    /// Read an `I64` tensor into `Vec<i64>`.
    pub fn read_tensor_i64(&self, name: &str) -> Result<Vec<i64>, PthError> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| PthError::TensorNotFound(name.to_string()))?;
        if info.dtype != PthDType::I64 {
            return Err(PthError::DTypeMismatch {
                tensor: name.to_string(),
                expected: PthDType::I64,
                actual: info.dtype,
            });
        }
        let raw = self.read_tensor_bytes(name)?;
        let mut out = Vec::with_capacity(raw.len() / 8);
        for chunk in raw.chunks_exact(8) {
            let arr: [u8; 8] = chunk.try_into().unwrap();
            let v = match self.byte_order {
                ByteOrder::Little => i64::from_le_bytes(arr),
                ByteOrder::Big => i64::from_be_bytes(arr),
            };
            out.push(v);
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust ZIP / ZIP64 Reader (Method 0 = Stored)

#[derive(Debug, Clone)]
struct ZipEntry {
    name: String,
    compression_method: u16,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

fn parse_zip_directory<R: Read + Seek>(reader: &mut R) -> Result<HashMap<String, ZipEntry>, PthError> {
    const EOCD_SIG: u32 = 0x0605_4b50;
    const ZIP64_LOC_SIG: u32 = 0x0706_4b50;
    const ZIP64_EOCD_SIG: u32 = 0x0606_4b50;
    const CD_SIG: u32 = 0x0201_4b50;

    let file_len = reader.seek(SeekFrom::End(0))?;
    if file_len < 22 {
        return Err(PthError::InvalidZip("file shorter than 22-byte ZIP EOCD".into()));
    }

    let scan_len = file_len.min(65535 + 22) as usize;
    let scan_start = file_len - scan_len as u64;
    reader.seek(SeekFrom::Start(scan_start))?;
    let mut tail = vec![0u8; scan_len];
    reader.read_exact(&mut tail)?;

    let mut eocd_rel: Option<usize> = None;
    for i in (0..=(scan_len - 22)).rev() {
        if read_u32_le(&tail, i) == EOCD_SIG {
            let comment_len = read_u16_le(&tail, i + 20) as usize;
            if i + 22 + comment_len == scan_len {
                eocd_rel = Some(i);
                break;
            }
        }
    }
    let eocd_pos_in_tail =
        eocd_rel.ok_or_else(|| PthError::InvalidZip("ZIP End of Central Directory not found".into()))?;
    let eocd_file_pos = scan_start + eocd_pos_in_tail as u64;

    let mut entry_count = read_u16_le(&tail, eocd_pos_in_tail + 10) as u64;
    let mut cd_size = read_u32_le(&tail, eocd_pos_in_tail + 12) as u64;
    let mut cd_offset = read_u32_le(&tail, eocd_pos_in_tail + 16) as u64;

    // Check for ZIP64 EOCD Locator immediately preceding EOCD
    if eocd_file_pos >= 20 {
        let mut loc = [0u8; 20];
        reader.seek(SeekFrom::Start(eocd_file_pos - 20))?;
        reader.read_exact(&mut loc)?;
        if read_u32_le(&loc, 0) == ZIP64_LOC_SIG {
            let z64_eocd_off = read_u64_le(&loc, 8);
            let mut z64 = [0u8; 56];
            reader.seek(SeekFrom::Start(z64_eocd_off))?;
            reader.read_exact(&mut z64)?;
            if read_u32_le(&z64, 0) != ZIP64_EOCD_SIG {
                return Err(PthError::InvalidZip("invalid ZIP64 EOCD signature".into()));
            }
            entry_count = read_u64_le(&z64, 32);
            cd_size = read_u64_le(&z64, 40);
            cd_offset = read_u64_le(&z64, 48);
        }
    }

    if cd_offset.saturating_add(cd_size) > file_len {
        return Err(PthError::InvalidZip("ZIP central directory extends past EOF".into()));
    }

    reader.seek(SeekFrom::Start(cd_offset))?;
    let mut cd_buf = vec![0u8; cd_size as usize];
    reader.read_exact(&mut cd_buf)?;

    let mut entries = HashMap::with_capacity(entry_count as usize);
    let mut pos = 0usize;
    for _ in 0..entry_count {
        if pos + 46 > cd_buf.len() {
            return Err(PthError::InvalidZip("truncated central directory entry".into()));
        }
        if read_u32_le(&cd_buf, pos) != CD_SIG {
            return Err(PthError::InvalidZip(format!("bad central directory signature at {pos}")));
        }
        let method = read_u16_le(&cd_buf, pos + 10);
        let mut comp_size = read_u32_le(&cd_buf, pos + 20) as u64;
        let mut uncomp_size = read_u32_le(&cd_buf, pos + 24) as u64;
        let name_len = read_u16_le(&cd_buf, pos + 28) as usize;
        let extra_len = read_u16_le(&cd_buf, pos + 30) as usize;
        let comment_len = read_u16_le(&cd_buf, pos + 32) as usize;
        let mut local_off = read_u32_le(&cd_buf, pos + 42) as u64;

        let name_start = pos + 46;
        let extra_start = name_start + name_len;
        let next_pos = extra_start + extra_len + comment_len;
        if next_pos > cd_buf.len() {
            return Err(PthError::InvalidZip("truncated central directory variable fields".into()));
        }

        let name = String::from_utf8_lossy(&cd_buf[name_start..extra_start]).into_owned();

        // Parse ZIP64 extended information extra field (header ID 0x0001) if needed
        let extra = &cd_buf[extra_start..extra_start + extra_len];
        let mut epos = 0usize;
        while epos + 4 <= extra.len() {
            let tag = read_u16_le(extra, epos);
            let sz = read_u16_le(extra, epos + 2) as usize;
            epos += 4;
            if epos + sz > extra.len() {
                break;
            }
            if tag == 0x0001 {
                let mut fpos = epos;
                if uncomp_size == 0xFFFF_FFFF && fpos + 8 <= epos + sz {
                    uncomp_size = read_u64_le(extra, fpos);
                    fpos += 8;
                }
                if comp_size == 0xFFFF_FFFF && fpos + 8 <= epos + sz {
                    comp_size = read_u64_le(extra, fpos);
                    fpos += 8;
                }
                if local_off == 0xFFFF_FFFF && fpos + 8 <= epos + sz {
                    local_off = read_u64_le(extra, fpos);
                }
            }
            epos += sz;
        }

        entries.insert(
            name.clone(),
            ZipEntry {
                name,
                compression_method: method,
                compressed_size: comp_size,
                uncompressed_size: uncomp_size,
                local_header_offset: local_off,
            },
        );
        pos = next_pos;
    }

    Ok(entries)
}

fn zip_entry_data_offset<R: Read + Seek>(reader: &mut R, entry: &ZipEntry) -> Result<u64, PthError> {
    const LOCAL_SIG: u32 = 0x0403_4b50;
    if entry.compression_method != 0 {
        return Err(PthError::UnsupportedCompression {
            entry: entry.name.clone(),
            method: entry.compression_method,
        });
    }
    reader.seek(SeekFrom::Start(entry.local_header_offset))?;
    let mut lfh = [0u8; 30];
    reader.read_exact(&mut lfh)?;
    if read_u32_le(&lfh, 0) != LOCAL_SIG {
        return Err(PthError::InvalidZip(format!(
            "invalid local file header signature for entry {:?}",
            entry.name
        )));
    }
    let name_len = read_u16_le(&lfh, 26) as u64;
    let extra_len = read_u16_le(&lfh, 28) as u64;
    Ok(entry.local_header_offset + 30 + name_len + extra_len)
}

fn read_zip_entry_bytes<R: Read + Seek>(reader: &mut R, entry: &ZipEntry) -> Result<Vec<u8>, PthError> {
    let data_off = zip_entry_data_offset(reader, entry)?;
    reader.seek(SeekFrom::Start(data_off))?;
    let mut buf = vec![0u8; entry.uncompressed_size as usize];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

fn build_archive<R: Read + Seek>(
    reader: &mut R,
    entries: HashMap<String, ZipEntry>,
    path: Option<PathBuf>,
    in_memory: Option<Vec<u8>>,
) -> Result<PthArchive, PthError> {
    // Locate `data.pkl` (e.g. `vae/data.pkl`, `archive/data.pkl`, or bare `data.pkl`)
    let mut pkl_candidates: Vec<&ZipEntry> = entries
        .values()
        .filter(|e| e.name == "data.pkl" || e.name.ends_with("/data.pkl"))
        .collect();
    pkl_candidates.sort_by(|a, b| a.name.cmp(&b.name));
    let pkl_entry = pkl_candidates
        .first()
        .copied()
        .ok_or(PthError::MissingPickleEntry)?;

    if pkl_entry.uncompressed_size > MAX_PICKLE_BYTES {
        return Err(PthError::PickleTooLarge(pkl_entry.uncompressed_size));
    }

    let archive_prefix = match pkl_entry.name.rfind('/') {
        Some(idx) => pkl_entry.name[..=idx].to_string(),
        None => String::new(),
    };

    let byte_order = if let Some(bo_entry) = entries.get(&format!("{archive_prefix}byteorder")) {
        let raw = read_zip_entry_bytes(reader, bo_entry)?;
        let s = String::from_utf8_lossy(&raw).trim().to_ascii_lowercase();
        if s == "big" {
            ByteOrder::Big
        } else {
            ByteOrder::Little
        }
    } else {
        ByteOrder::Little
    };

    let pkl_bytes = read_zip_entry_bytes(reader, pkl_entry)?;
    let root = parse_pickle_static(&pkl_bytes)?;

    let mut tensors = Vec::new();
    let mut metadata = BTreeMap::new();
    extract_tensors_and_meta(&root, &archive_prefix, &mut tensors, &mut metadata);

    let mut tensor_index = HashMap::with_capacity(tensors.len());
    for (idx, t) in tensors.iter().enumerate() {
        tensor_index.insert(t.name.clone(), idx);
    }

    Ok(PthArchive {
        path,
        in_memory,
        archive_prefix,
        byte_order,
        zip_entries: entries,
        tensors,
        tensor_index,
        metadata,
    })
}

fn resolve_tensor_offsets<R: Read + Seek>(
    reader: &mut R,
    archive: &mut PthArchive,
) -> Result<(), PthError> {
    for t in &mut archive.tensors {
        let entry = archive
            .zip_entries
            .get(&t.archive_entry)
            .ok_or_else(|| PthError::MissingStorageEntry {
                tensor: t.name.clone(),
                entry: t.archive_entry.clone(),
            })?;
        let base_off = zip_entry_data_offset(reader, entry)?;
        let elem_bytes = t.dtype.byte_size() as u64;
        let offset_bytes = t.storage_offset.saturating_mul(elem_bytes);
        let tensor_bytes = t.num_elements().saturating_mul(elem_bytes);
        let required_end = offset_bytes.saturating_add(tensor_bytes);
        if required_end > entry.uncompressed_size {
            return Err(PthError::StorageOutOfBounds {
                tensor: t.name.clone(),
                required: required_end,
                available: entry.uncompressed_size,
            });
        }
        // Keep `compressed_size` sanity-checked for Stored entries
        if entry.compressed_size != entry.uncompressed_size {
            return Err(PthError::InvalidZip(format!(
                "stored entry {:?} size mismatch ({} != {})",
                entry.name, entry.compressed_size, entry.uncompressed_size
            )));
        }
        t.file_data_offset = base_off + offset_bytes;
        t.byte_len = tensor_bytes;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Safe Non-Executing Static Pickle Interpreter (Protocols 0..5)

#[derive(Debug, Clone)]
enum PickleVal {
    Mark,
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<PickleVal>),
    List(Vec<PickleVal>),
    Dict(Vec<(PickleVal, PickleVal)>),
    OrderedDict(Vec<(PickleVal, PickleVal)>),
    Global(AllowedGlobal),
    StorageRef(StorageRef),
    Tensor(PthTensorRecord),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AllowedGlobal {
    OrderedDict,
    RebuildTensorV2,
    RebuildTensorV1,
    RebuildParameter,
    StorageType(PthDType),
    Set,
    FrozenSet,
    CodecsEncode,
}

#[derive(Debug, Clone)]
struct StorageRef {
    dtype: PthDType,
    key: String,
    location: String,
    numel: u64,
}

#[derive(Debug, Clone)]
struct PthTensorRecord {
    storage: StorageRef,
    storage_offset: u64,
    shape: Vec<u64>,
    strides: Vec<u64>,
    requires_grad: bool,
}

fn resolve_allowed_global(module: &str, name: &str) -> Result<AllowedGlobal, PthError> {
    match (module, name) {
        ("collections", "OrderedDict") => Ok(AllowedGlobal::OrderedDict),
        ("torch._utils", "_rebuild_tensor_v2") => Ok(AllowedGlobal::RebuildTensorV2),
        ("torch._utils", "_rebuild_tensor") => Ok(AllowedGlobal::RebuildTensorV1),
        ("torch._utils", "_rebuild_parameter") | ("torch._utils", "_rebuild_parameter_with_state") => {
            Ok(AllowedGlobal::RebuildParameter)
        }
        ("torch", cls) | ("torch.storage", cls) => PthDType::from_storage_class(cls)
            .map(AllowedGlobal::StorageType)
            .ok_or_else(|| PthError::DisallowedGlobal {
                module: module.to_string(),
                name: name.to_string(),
            }),
        ("builtins", "set") => Ok(AllowedGlobal::Set),
        ("builtins", "frozenset") => Ok(AllowedGlobal::FrozenSet),
        ("_codecs", "encode") => Ok(AllowedGlobal::CodecsEncode),
        _ => Err(PthError::DisallowedGlobal {
            module: module.to_string(),
            name: name.to_string(),
        }),
    }
}

/// Safely interpret a PyTorch pickle metadata byte stream without executing any code.
fn parse_pickle_static(data: &[u8]) -> Result<PickleVal, PthError> {
    let mut pos: usize = 0;
    let mut stack: Vec<PickleVal> = Vec::with_capacity(256);
    let mut memo: HashMap<u32, PickleVal> = HashMap::with_capacity(1024);
    let mut next_memo_id: u32 = 0;
    let mut steps: usize = 0;

    let err = |offset: usize, msg: String| PthError::PickleError { offset, message: msg };

    while pos < data.len() {
        steps += 1;
        if steps > MAX_PICKLE_STEPS {
            return Err(err(pos, "exceeded maximum pickle instruction budget".into()));
        }
        let op_pos = pos;
        let op = data[pos];
        pos += 1;

        match op {
            // PROTO (0x80): 1-byte protocol version
            0x80 => {
                let proto = read_byte(data, &mut pos, op_pos)?;
                if proto > 5 {
                    return Err(err(op_pos, format!("unsupported pickle protocol {proto}")));
                }
            }
            // FRAME (0x95): 8-byte frame length hint (no-op for in-memory buffer)
            0x95 => {
                let _ = read_u64_pkl(data, &mut pos, op_pos)?;
            }
            // STOP ('.')
            b'.' => {
                return stack
                    .pop()
                    .ok_or_else(|| err(op_pos, "STOP with empty pickle stack".into()));
            }
            // MARK ('(')
            b'(' => stack.push(PickleVal::Mark),
            // NONE ('N')
            b'N' => stack.push(PickleVal::None),
            // NEWTRUE (0x88) / NEWFALSE (0x89)
            0x88 => stack.push(PickleVal::Bool(true)),
            0x89 => stack.push(PickleVal::Bool(false)),
            // POP ('0')
            b'0' => {
                stack.pop().ok_or_else(|| err(op_pos, "POP on empty stack".into()))?;
            }
            // POP_MARK ('1')
            b'1' => {
                let _ = pop_to_mark(&mut stack, op_pos)?;
            }
            // DUP ('2')
            b'2' => {
                let top = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| err(op_pos, "DUP on empty stack".into()))?;
                stack.push(top);
            }
            // BININT ('J'): signed 4-byte LE
            b'J' => {
                let v = read_i32_pkl(data, &mut pos, op_pos)? as i64;
                stack.push(PickleVal::Int(v));
            }
            // BININT1 ('K'): unsigned 1-byte
            b'K' => {
                let v = read_byte(data, &mut pos, op_pos)? as i64;
                stack.push(PickleVal::Int(v));
            }
            // BININT2 ('M'): unsigned 2-byte LE
            b'M' => {
                let v = read_u16_pkl(data, &mut pos, op_pos)? as i64;
                stack.push(PickleVal::Int(v));
            }
            // LONG1 (0x8A): 1-byte length + signed little-endian two's complement integer
            0x8A => {
                let n = read_byte(data, &mut pos, op_pos)? as usize;
                let raw = read_slice(data, &mut pos, n, op_pos)?;
                stack.push(PickleVal::Int(decode_signed_le_bytes(raw, op_pos)?));
            }
            // LONG4 (0x8B): 4-byte length + signed little-endian two's complement integer
            0x8B => {
                let n = read_i32_pkl(data, &mut pos, op_pos)?;
                if n < 0 {
                    return Err(err(op_pos, "negative LONG4 length".into()));
                }
                let raw = read_slice(data, &mut pos, n as usize, op_pos)?;
                stack.push(PickleVal::Int(decode_signed_le_bytes(raw, op_pos)?));
            }
            // INT ('I'): ASCII decimal integer or 00/01 boolean followed by '\n'
            b'I' => {
                let line = read_line(data, &mut pos, op_pos)?;
                if line == "00" {
                    stack.push(PickleVal::Bool(false));
                } else if line == "01" {
                    stack.push(PickleVal::Bool(true));
                } else {
                    let v = line
                        .parse::<i64>()
                        .map_err(|_| err(op_pos, format!("invalid INT literal {line:?}")))?;
                    stack.push(PickleVal::Int(v));
                }
            }
            // BINFLOAT ('G'): IEEE 754 big-endian f64
            b'G' => {
                let raw = read_slice(data, &mut pos, 8, op_pos)?;
                let v = f64::from_be_bytes(raw.try_into().unwrap());
                stack.push(PickleVal::Float(v));
            }
            // BINUNICODE ('X'): 4-byte LE len + UTF-8
            b'X' => {
                let n = read_u32_pkl(data, &mut pos, op_pos)? as usize;
                let raw = read_slice(data, &mut pos, n, op_pos)?;
                let s = std::str::from_utf8(raw)
                    .map_err(|e| err(op_pos, format!("invalid UTF-8 in BINUNICODE: {e}")))?
                    .to_string();
                stack.push(PickleVal::Str(s));
            }
            // SHORT_BINUNICODE (0x8C): 1-byte len + UTF-8
            0x8C => {
                let n = read_byte(data, &mut pos, op_pos)? as usize;
                let raw = read_slice(data, &mut pos, n, op_pos)?;
                let s = std::str::from_utf8(raw)
                    .map_err(|e| err(op_pos, format!("invalid UTF-8 in SHORT_BINUNICODE: {e}")))?
                    .to_string();
                stack.push(PickleVal::Str(s));
            }
            // BINUNICODE8 (0x8D): 8-byte len + UTF-8
            0x8D => {
                let n = read_u64_pkl(data, &mut pos, op_pos)? as usize;
                let raw = read_slice(data, &mut pos, n, op_pos)?;
                let s = std::str::from_utf8(raw)
                    .map_err(|e| err(op_pos, format!("invalid UTF-8 in BINUNICODE8: {e}")))?
                    .to_string();
                stack.push(PickleVal::Str(s));
            }
            // SHORT_BINSTRING ('U'): 1-byte len + latin1/utf8
            b'U' => {
                let n = read_byte(data, &mut pos, op_pos)? as usize;
                let raw = read_slice(data, &mut pos, n, op_pos)?;
                let s = String::from_utf8_lossy(raw).into_owned();
                stack.push(PickleVal::Str(s));
            }
            // BINSTRING ('T'): 4-byte LE len + latin1/utf8
            b'T' => {
                let n = read_u32_pkl(data, &mut pos, op_pos)? as usize;
                let raw = read_slice(data, &mut pos, n, op_pos)?;
                let s = String::from_utf8_lossy(raw).into_owned();
                stack.push(PickleVal::Str(s));
            }
            // SHORT_BINBYTES ('C'): 1-byte len + bytes
            b'C' => {
                let n = read_byte(data, &mut pos, op_pos)? as usize;
                let raw = read_slice(data, &mut pos, n, op_pos)?;
                stack.push(PickleVal::Bytes(raw.to_vec()));
            }
            // BINBYTES ('B'): 4-byte LE len + bytes
            b'B' => {
                let n = read_u32_pkl(data, &mut pos, op_pos)? as usize;
                let raw = read_slice(data, &mut pos, n, op_pos)?;
                stack.push(PickleVal::Bytes(raw.to_vec()));
            }
            // EMPTY_TUPLE (')')
            b')' => stack.push(PickleVal::Tuple(Vec::new())),
            // TUPLE1 (0x85), TUPLE2 (0x86), TUPLE3 (0x87)
            0x85 => {
                let a = stack.pop().ok_or_else(|| err(op_pos, "TUPLE1 underflow".into()))?;
                stack.push(PickleVal::Tuple(vec![a]));
            }
            0x86 => {
                let b = stack.pop().ok_or_else(|| err(op_pos, "TUPLE2 underflow".into()))?;
                let a = stack.pop().ok_or_else(|| err(op_pos, "TUPLE2 underflow".into()))?;
                stack.push(PickleVal::Tuple(vec![a, b]));
            }
            0x87 => {
                let c = stack.pop().ok_or_else(|| err(op_pos, "TUPLE3 underflow".into()))?;
                let b = stack.pop().ok_or_else(|| err(op_pos, "TUPLE3 underflow".into()))?;
                let a = stack.pop().ok_or_else(|| err(op_pos, "TUPLE3 underflow".into()))?;
                stack.push(PickleVal::Tuple(vec![a, b, c]));
            }
            // TUPLE ('t'): build tuple from items since MARK
            b't' => {
                let items = pop_to_mark(&mut stack, op_pos)?;
                stack.push(PickleVal::Tuple(items));
            }
            // EMPTY_LIST (']')
            b']' => stack.push(PickleVal::List(Vec::new())),
            // LIST ('l')
            b'l' => {
                let items = pop_to_mark(&mut stack, op_pos)?;
                stack.push(PickleVal::List(items));
            }
            // APPEND ('a')
            b'a' => {
                let val = stack.pop().ok_or_else(|| err(op_pos, "APPEND value underflow".into()))?;
                match stack.last_mut() {
                    Some(PickleVal::List(v)) => v.push(val),
                    _ => return Err(err(op_pos, "APPEND target is not a list".into())),
                }
            }
            // APPENDS ('e')
            b'e' => {
                let items = pop_to_mark(&mut stack, op_pos)?;
                match stack.last_mut() {
                    Some(PickleVal::List(v)) => v.extend(items),
                    _ => return Err(err(op_pos, "APPENDS target is not a list".into())),
                }
            }
            // EMPTY_DICT ('}')
            b'}' => stack.push(PickleVal::Dict(Vec::new())),
            // DICT ('d')
            b'd' => {
                let items = pop_to_mark(&mut stack, op_pos)?;
                let mut pairs = Vec::with_capacity(items.len() / 2);
                let mut it = items.into_iter();
                while let Some(k) = it.next() {
                    let v = it.next().ok_or_else(|| err(op_pos, "DICT odd number of items".into()))?;
                    pairs.push((k, v));
                }
                stack.push(PickleVal::Dict(pairs));
            }
            // SETITEM ('s')
            b's' => {
                let val = stack.pop().ok_or_else(|| err(op_pos, "SETITEM value underflow".into()))?;
                let key = stack.pop().ok_or_else(|| err(op_pos, "SETITEM key underflow".into()))?;
                match stack.last_mut() {
                    Some(PickleVal::Dict(pairs)) | Some(PickleVal::OrderedDict(pairs)) => {
                        pairs.push((key, val));
                    }
                    _ => return Err(err(op_pos, "SETITEM target is not a dict/OrderedDict".into())),
                }
            }
            // SETITEMS ('u')
            b'u' => {
                let items = pop_to_mark(&mut stack, op_pos)?;
                if items.len() % 2 != 0 {
                    return Err(err(op_pos, "SETITEMS odd number of items".into()));
                }
                match stack.last_mut() {
                    Some(PickleVal::Dict(pairs)) | Some(PickleVal::OrderedDict(pairs)) => {
                        let mut it = items.into_iter();
                        while let (Some(k), Some(v)) = (it.next(), it.next()) {
                            pairs.push((k, v));
                        }
                    }
                    _ => return Err(err(op_pos, "SETITEMS target is not a dict/OrderedDict".into())),
                }
            }
            // BINPUT ('q'): 1-byte memo id
            b'q' => {
                let id = read_byte(data, &mut pos, op_pos)? as u32;
                let top = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| err(op_pos, "BINPUT on empty stack".into()))?;
                memo.insert(id, top);
                if id >= next_memo_id {
                    next_memo_id = id + 1;
                }
            }
            // LONG_BINPUT ('r'): 4-byte LE memo id
            b'r' => {
                let id = read_u32_pkl(data, &mut pos, op_pos)?;
                let top = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| err(op_pos, "LONG_BINPUT on empty stack".into()))?;
                memo.insert(id, top);
                if id >= next_memo_id {
                    next_memo_id = id + 1;
                }
            }
            // MEMOIZE (0x94): protocol 4 implicit memo store
            0x94 => {
                let top = stack
                    .last()
                    .cloned()
                    .ok_or_else(|| err(op_pos, "MEMOIZE on empty stack".into()))?;
                memo.insert(next_memo_id, top);
                next_memo_id += 1;
            }
            // BINGET ('h'): 1-byte memo lookup
            b'h' => {
                let id = read_byte(data, &mut pos, op_pos)? as u32;
                let val = memo
                    .get(&id)
                    .cloned()
                    .ok_or_else(|| err(op_pos, format!("BINGET missing memo id {id}")))?;
                stack.push(val);
            }
            // LONG_BINGET ('j'): 4-byte LE memo lookup
            b'j' => {
                let id = read_u32_pkl(data, &mut pos, op_pos)?;
                let val = memo
                    .get(&id)
                    .cloned()
                    .ok_or_else(|| err(op_pos, format!("LONG_BINGET missing memo id {id}")))?;
                stack.push(val);
            }
            // GLOBAL ('c'): "module\nname\n" (strict allowlist!)
            b'c' => {
                let module = read_line(data, &mut pos, op_pos)?;
                let name = read_line(data, &mut pos, op_pos)?;
                let g = resolve_allowed_global(module, name)?;
                stack.push(PickleVal::Global(g));
            }
            // STACK_GLOBAL (0x93): pops name, module from stack (strict allowlist!)
            0x93 => {
                let name = match stack.pop() {
                    Some(PickleVal::Str(s)) => s,
                    _ => return Err(err(op_pos, "STACK_GLOBAL expected string name".into())),
                };
                let module = match stack.pop() {
                    Some(PickleVal::Str(s)) => s,
                    _ => return Err(err(op_pos, "STACK_GLOBAL expected string module".into())),
                };
                let g = resolve_allowed_global(&module, &name)?;
                stack.push(PickleVal::Global(g));
            }
            // BINPERSID ('Q'): PyTorch persistent storage descriptor tuple
            b'Q' => {
                let pid = stack.pop().ok_or_else(|| err(op_pos, "BINPERSID on empty stack".into()))?;
                let storage = decode_pytorch_persid(pid, op_pos)?;
                stack.push(PickleVal::StorageRef(storage));
            }
            // REDUCE ('R'): static evaluation of allowlisted descriptors ONLY
            b'R' => {
                let args = stack.pop().ok_or_else(|| err(op_pos, "REDUCE missing args".into()))?;
                let callable =
                    stack.pop().ok_or_else(|| err(op_pos, "REDUCE missing callable".into()))?;
                let result = apply_allowed_reduce(callable, args, op_pos)?;
                stack.push(result);
            }
            // NEWOBJ (0x81): static construction for allowlisted container types ONLY
            0x81 => {
                let args = stack.pop().ok_or_else(|| err(op_pos, "NEWOBJ missing args".into()))?;
                let cls = stack.pop().ok_or_else(|| err(op_pos, "NEWOBJ missing class".into()))?;
                let result = apply_allowed_reduce(cls, args, op_pos)?;
                stack.push(result);
            }
            // BUILD ('b'): safely ignore benign state dict `_metadata` attachment
            b'b' => {
                let _state = stack.pop().ok_or_else(|| err(op_pos, "BUILD missing state".into()))?;
                if stack.is_empty() {
                    return Err(err(op_pos, "BUILD missing target object".into()));
                }
                // Deliberately do NOT invoke any custom __setstate__ hook; keep target intact.
            }
            other => {
                return Err(err(
                    op_pos,
                    format!("unsupported or disallowed pickle opcode 0x{other:02X}"),
                ));
            }
        }
    }

    Err(err(pos, "pickle stream reached EOF without STOP opcode".into()))
}

fn decode_pytorch_persid(pid: PickleVal, offset: usize) -> Result<StorageRef, PthError> {
    let err = |msg: &str| PthError::PickleError {
        offset,
        message: msg.to_string(),
    };
    let items = match pid {
        PickleVal::Tuple(v) => v,
        _ => return Err(err("expected tuple for PyTorch BINPERSID")),
    };
    if items.len() < 4 {
        return Err(err("PyTorch BINPERSID tuple must have at least 4 elements"));
    }
    let tag = match &items[0] {
        PickleVal::Str(s) => s.as_str(),
        _ => return Err(err("BINPERSID[0] must be string 'storage'")),
    };
    if tag != "storage" {
        return Err(PthError::PickleError {
            offset,
            message: format!("unsupported BINPERSID tag {tag:?}"),
        });
    }
    let dtype = match &items[1] {
        PickleVal::Global(AllowedGlobal::StorageType(dt)) => *dt,
        _ => return Err(err("BINPERSID[1] must be an allowlisted torch.*Storage global")),
    };
    let key = match &items[2] {
        PickleVal::Str(s) => s.clone(),
        PickleVal::Int(i) => i.to_string(),
        _ => return Err(err("BINPERSID[2] must be storage key string")),
    };
    let location = match &items[3] {
        PickleVal::Str(s) => s.clone(),
        _ => String::new(),
    };
    let numel = match items.get(4) {
        Some(PickleVal::Int(n)) if *n >= 0 => *n as u64,
        None => 0,
        _ => return Err(err("BINPERSID[4] must be non-negative integer numel")),
    };
    Ok(StorageRef {
        dtype,
        key,
        location,
        numel,
    })
}

fn apply_allowed_reduce(
    callable: PickleVal,
    args: PickleVal,
    offset: usize,
) -> Result<PickleVal, PthError> {
    let err = |msg: &str| PthError::PickleError {
        offset,
        message: msg.to_string(),
    };
    let global = match callable {
        PickleVal::Global(g) => g,
        _ => return Err(err("REDUCE callable is not an allowlisted global")),
    };
    let arg_vec = match args {
        PickleVal::Tuple(v) => v,
        _ => return Err(err("REDUCE arguments must be a tuple")),
    };

    match global {
        AllowedGlobal::OrderedDict => {
            if arg_vec.is_empty() {
                Ok(PickleVal::OrderedDict(Vec::new()))
            } else if arg_vec.len() == 1 {
                // OrderedDict([(k, v), ...])
                let mut pairs = Vec::new();
                if let PickleVal::List(items) | PickleVal::Tuple(items) = &arg_vec[0] {
                    for item in items {
                        if let PickleVal::Tuple(kv) | PickleVal::List(kv) = item {
                            if kv.len() == 2 {
                                pairs.push((kv[0].clone(), kv[1].clone()));
                            }
                        }
                    }
                }
                Ok(PickleVal::OrderedDict(pairs))
            } else {
                Err(err("unexpected argument count for OrderedDict"))
            }
        }
        AllowedGlobal::RebuildTensorV2 | AllowedGlobal::RebuildTensorV1 => {
            if arg_vec.len() < 4 {
                return Err(err("_rebuild_tensor expects at least 4 arguments"));
            }
            let storage = match &arg_vec[0] {
                PickleVal::StorageRef(s) => s.clone(),
                _ => return Err(err("_rebuild_tensor arg 0 must be StorageRef")),
            };
            let storage_offset = match arg_vec[1] {
                PickleVal::Int(n) if n >= 0 => n as u64,
                _ => return Err(err("_rebuild_tensor arg 1 (storage_offset) must be >= 0")),
            };
            let shape = extract_u64_tuple(&arg_vec[2], offset, "shape")?;
            let strides = extract_u64_tuple(&arg_vec[3], offset, "stride")?;
            let requires_grad = match arg_vec.get(4) {
                Some(PickleVal::Bool(b)) => *b,
                _ => false,
            };
            Ok(PickleVal::Tensor(PthTensorRecord {
                storage,
                storage_offset,
                shape,
                strides,
                requires_grad,
            }))
        }
        AllowedGlobal::RebuildParameter => {
            if arg_vec.is_empty() {
                return Err(err("_rebuild_parameter expects at least 1 argument"));
            }
            let mut inner = arg_vec[0].clone();
            if let PickleVal::Tensor(ref mut t) = inner {
                if let Some(PickleVal::Bool(b)) = arg_vec.get(1) {
                    t.requires_grad = *b;
                }
            }
            Ok(inner)
        }
        AllowedGlobal::Set | AllowedGlobal::FrozenSet => {
            if let Some(PickleVal::List(v)) = arg_vec.first() {
                Ok(PickleVal::List(v.clone()))
            } else {
                Ok(PickleVal::List(Vec::new()))
            }
        }
        AllowedGlobal::CodecsEncode => {
            if arg_vec.len() != 2 {
                return Err(err("_codecs.encode expects 2 arguments"));
            }
            let s = match &arg_vec[0] {
                PickleVal::Str(s) => s,
                _ => return Err(err("_codecs.encode arg 0 must be string")),
            };
            let enc = match &arg_vec[1] {
                PickleVal::Str(e) => e.to_ascii_lowercase(),
                _ => return Err(err("_codecs.encode arg 1 must be encoding string")),
            };
            match enc.as_str() {
                "latin1" | "latin-1" => Ok(PickleVal::Bytes(s.chars().map(|c| c as u8).collect())),
                "utf-8" | "utf8" => Ok(PickleVal::Bytes(s.as_bytes().to_vec())),
                _ => Err(err("unsupported encoding in _codecs.encode")),
            }
        }
        AllowedGlobal::StorageType(_) => {
            Err(err("direct construction of torch.*Storage outside BINPERSID is unsupported"))
        }
    }
}

fn extract_u64_tuple(val: &PickleVal, offset: usize, field: &str) -> Result<Vec<u64>, PthError> {
    let items = match val {
        PickleVal::Tuple(v) | PickleVal::List(v) => v,
        _ => {
            return Err(PthError::PickleError {
                offset,
                message: format!("expected tuple of ints for tensor {field}"),
            })
        }
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            PickleVal::Int(n) if *n >= 0 => out.push(*n as u64),
            _ => {
                return Err(PthError::PickleError {
                    offset,
                    message: format!("non-integer element in tensor {field}"),
                })
            }
        }
    }
    Ok(out)
}

fn pop_to_mark(stack: &mut Vec<PickleVal>, offset: usize) -> Result<Vec<PickleVal>, PthError> {
    let mark_idx = stack
        .iter()
        .rposition(|v| matches!(v, PickleVal::Mark))
        .ok_or_else(|| PthError::PickleError {
            offset,
            message: "matching MARK not found on pickle stack".into(),
        })?;
    let items = stack.split_off(mark_idx + 1);
    stack.pop(); // remove the Mark itself
    Ok(items)
}

fn read_byte(data: &[u8], pos: &mut usize, op_pos: usize) -> Result<u8, PthError> {
    if *pos >= data.len() {
        return Err(PthError::PickleError {
            offset: op_pos,
            message: "unexpected EOF reading byte".into(),
        });
    }
    let b = data[*pos];
    *pos += 1;
    Ok(b)
}

fn read_slice<'a>(
    data: &'a [u8],
    pos: &mut usize,
    len: usize,
    op_pos: usize,
) -> Result<&'a [u8], PthError> {
    let end = pos.checked_add(len).ok_or_else(|| PthError::PickleError {
        offset: op_pos,
        message: "pickle slice length overflow".into(),
    })?;
    if end > data.len() {
        return Err(PthError::PickleError {
            offset: op_pos,
            message: format!("unexpected EOF reading {len} bytes"),
        });
    }
    let s = &data[*pos..end];
    *pos = end;
    Ok(s)
}

fn read_u16_pkl(data: &[u8], pos: &mut usize, op_pos: usize) -> Result<u16, PthError> {
    let s = read_slice(data, pos, 2, op_pos)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_pkl(data: &[u8], pos: &mut usize, op_pos: usize) -> Result<u32, PthError> {
    let s = read_slice(data, pos, 4, op_pos)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_i32_pkl(data: &[u8], pos: &mut usize, op_pos: usize) -> Result<i32, PthError> {
    let s = read_slice(data, pos, 4, op_pos)?;
    Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_pkl(data: &[u8], pos: &mut usize, op_pos: usize) -> Result<u64, PthError> {
    let s = read_slice(data, pos, 8, op_pos)?;
    Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn read_line<'a>(data: &'a [u8], pos: &mut usize, op_pos: usize) -> Result<&'a str, PthError> {
    let start = *pos;
    while *pos < data.len() && data[*pos] != b'\n' {
        *pos += 1;
    }
    if *pos >= data.len() {
        return Err(PthError::PickleError {
            offset: op_pos,
            message: "unterminated newline-delimited pickle string".into(),
        });
    }
    let line_bytes = &data[start..*pos];
    *pos += 1; // consume '\n'
    let trimmed = line_bytes.strip_suffix(b"\r").unwrap_or(line_bytes);
    std::str::from_utf8(trimmed).map_err(|e| PthError::PickleError {
        offset: op_pos,
        message: format!("invalid UTF-8 line: {e}"),
    })
}

fn decode_signed_le_bytes(raw: &[u8], op_pos: usize) -> Result<i64, PthError> {
    if raw.is_empty() {
        return Ok(0);
    }
    if raw.len() > 8 {
        return Err(PthError::PickleError {
            offset: op_pos,
            message: format!("integer of {} bytes overflows i64", raw.len()),
        });
    }
    let neg = (raw[raw.len() - 1] & 0x80) != 0;
    let mut buf = [if neg { 0xFF } else { 0x00 }; 8];
    buf[..raw.len()].copy_from_slice(raw);
    Ok(i64::from_le_bytes(buf))
}

fn extract_tensors_and_meta(
    root: &PickleVal,
    archive_prefix: &str,
    tensors: &mut Vec<PthTensorInfo>,
    metadata: &mut BTreeMap<String, MetaScalar>,
) {
    // Common PyTorch wrapper pattern: `{"metadata": ..., "state_dict": OrderedDict(...)}`
    if let PickleVal::Dict(pairs) | PickleVal::OrderedDict(pairs) = root {
        let has_state_dict = pairs.iter().any(|(k, v)| {
            matches!(k, PickleVal::Str(s) if s == "state_dict")
                && matches!(v, PickleVal::Dict(_) | PickleVal::OrderedDict(_))
        });
        if has_state_dict {
            for (k, v) in pairs {
                let key_str = pickle_key_to_string(k);
                if key_str == "state_dict" {
                    walk_val("", v, archive_prefix, tensors, metadata);
                } else {
                    walk_val(&key_str, v, archive_prefix, tensors, metadata);
                }
            }
            return;
        }
    }
    walk_val("", root, archive_prefix, tensors, metadata);
}

fn walk_val(
    prefix: &str,
    val: &PickleVal,
    archive_prefix: &str,
    tensors: &mut Vec<PthTensorInfo>,
    metadata: &mut BTreeMap<String, MetaScalar>,
) {
    match val {
        PickleVal::Tensor(rec) => {
            let name = if prefix.is_empty() {
                "tensor".to_string()
            } else {
                prefix.to_string()
            };
            let archive_entry = format!("{archive_prefix}data/{}", rec.storage.key);
            tensors.push(PthTensorInfo {
                name,
                dtype: rec.storage.dtype,
                shape: rec.shape.clone(),
                strides: rec.strides.clone(),
                storage_key: rec.storage.key.clone(),
                storage_offset: rec.storage_offset,
                storage_numel: rec.storage.numel,
                location: rec.storage.location.clone(),
                requires_grad: rec.requires_grad,
                archive_entry,
                file_data_offset: 0,
                byte_len: 0,
            });
        }
        PickleVal::Dict(pairs) | PickleVal::OrderedDict(pairs) => {
            for (k, v) in pairs {
                let k_str = pickle_key_to_string(k);
                let next = if prefix.is_empty() {
                    k_str
                } else {
                    format!("{prefix}.{k_str}")
                };
                walk_val(&next, v, archive_prefix, tensors, metadata);
            }
        }
        PickleVal::None if !prefix.is_empty() => {
            metadata.insert(prefix.to_string(), MetaScalar::None);
        }
        PickleVal::Bool(b) if !prefix.is_empty() => {
            metadata.insert(prefix.to_string(), MetaScalar::Bool(*b));
        }
        PickleVal::Int(i) if !prefix.is_empty() => {
            metadata.insert(prefix.to_string(), MetaScalar::Int(*i));
        }
        PickleVal::Float(f) if !prefix.is_empty() => {
            metadata.insert(prefix.to_string(), MetaScalar::Float(*f));
        }
        PickleVal::Str(s) if !prefix.is_empty() => {
            metadata.insert(prefix.to_string(), MetaScalar::String(s.clone()));
        }
        PickleVal::Bytes(b) if !prefix.is_empty() => {
            metadata.insert(prefix.to_string(), MetaScalar::Bytes(b.clone()));
        }
        _ => {}
    }
}

fn pickle_key_to_string(k: &PickleVal) -> String {
    match k {
        PickleVal::Str(s) => s.clone(),
        PickleVal::Int(i) => i.to_string(),
        PickleVal::Bool(b) => b.to_string(),
        other => format!("{other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::find_hf_cached_file;

    /// Build a minimal valid uncompressed (Stored) ZIP archive in memory for unit tests.
    fn build_stored_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();

        for &(name, content) in files {
            let local_off = out.len() as u32;
            let name_bytes = name.as_bytes();
            let sz = content.len() as u32;

            // Local File Header (30 bytes + name)
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes()); // version needed
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&0u16.to_le_bytes()); // method = Stored
            out.extend_from_slice(&0u16.to_le_bytes()); // mod time
            out.extend_from_slice(&0u16.to_le_bytes()); // mod date
            out.extend_from_slice(&0u32.to_le_bytes()); // crc32 (unchecked by reader)
            out.extend_from_slice(&sz.to_le_bytes()); // compressed size
            out.extend_from_slice(&sz.to_le_bytes()); // uncompressed size
            out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // extra len
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(content);

            // Central Directory Header (46 bytes + name)
            cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes()); // version made by
            cd.extend_from_slice(&20u16.to_le_bytes()); // version needed
            cd.extend_from_slice(&0u16.to_le_bytes()); // flags
            cd.extend_from_slice(&0u16.to_le_bytes()); // method = Stored
            cd.extend_from_slice(&0u16.to_le_bytes()); // mod time
            cd.extend_from_slice(&0u16.to_le_bytes()); // mod date
            cd.extend_from_slice(&0u32.to_le_bytes()); // crc32
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // extra len
            cd.extend_from_slice(&0u16.to_le_bytes()); // comment len
            cd.extend_from_slice(&0u16.to_le_bytes()); // disk number
            cd.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            cd.extend_from_slice(&0u32.to_le_bytes()); // external attrs
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(name_bytes);
        }

        let cd_off = out.len() as u32;
        let cd_len = cd.len() as u32;
        out.extend_from_slice(&cd);

        // End of Central Directory (22 bytes)
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // disk num
        out.extend_from_slice(&0u16.to_le_bytes()); // cd start disk
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_len.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len
        out
    }

    #[test]
    fn blocks_malicious_os_system_and_eval_pickles() {
        // Malicious protocol-2 pickle attempting os.system("calc.exe")
        let mut evil_global = vec![0x80, 0x02];
        evil_global.extend_from_slice(b"cos\nsystem\n");
        evil_global.push(b'X');
        evil_global.extend_from_slice(&8u32.to_le_bytes());
        evil_global.extend_from_slice(b"calc.exe");
        evil_global.extend_from_slice(&[0x85, b'R', b'.']);

        let res = parse_pickle_static(&evil_global);
        assert!(matches!(
            res,
            Err(PthError::DisallowedGlobal { ref module, ref name })
            if module == "os" && name == "system"
        ));

        // Malicious protocol-4 STACK_GLOBAL attempting builtins.eval("1+1")
        let mut evil_stack = vec![0x80, 0x04];
        evil_stack.push(0x8C);
        evil_stack.push(8);
        evil_stack.extend_from_slice(b"builtins");
        evil_stack.push(0x8C);
        evil_stack.push(4);
        evil_stack.extend_from_slice(b"eval");
        evil_stack.push(0x93); // STACK_GLOBAL
        evil_stack.push(b'.');

        let res2 = parse_pickle_static(&evil_stack);
        assert!(matches!(
            res2,
            Err(PthError::DisallowedGlobal { ref module, ref name })
            if module == "builtins" && name == "eval"
        ));
    }

    #[test]
    fn synthetic_pth_round_trip() {
        // Construct a protocol-2 PyTorch state_dict with one FloatTensor [2, 2]
        let mut pkl = vec![0x80, 0x02, b'}']; // PROTO 2, EMPTY_DICT
        // Key: "weight"
        pkl.push(b'X');
        pkl.extend_from_slice(&6u32.to_le_bytes());
        pkl.extend_from_slice(b"weight");
        // GLOBAL torch._utils._rebuild_tensor_v2
        pkl.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n");
        pkl.push(b'('); // MARK for args tuple
        // Persistent storage tuple: ("storage", FloatStorage, "0", "cpu", 4)
        pkl.push(b'(');
        pkl.push(b'X');
        pkl.extend_from_slice(&7u32.to_le_bytes());
        pkl.extend_from_slice(b"storage");
        pkl.extend_from_slice(b"ctorch\nFloatStorage\n");
        pkl.push(b'X');
        pkl.extend_from_slice(&1u32.to_le_bytes());
        pkl.extend_from_slice(b"0");
        pkl.push(b'X');
        pkl.extend_from_slice(&3u32.to_le_bytes());
        pkl.extend_from_slice(b"cpu");
        pkl.extend_from_slice(&[b'K', 4, b't', b'Q']); // BININT1 4, TUPLE, BINPERSID
        // storage_offset = 0, shape = (2, 2), stride = (2, 1), requires_grad = False, hooks = ()
        pkl.extend_from_slice(&[b'K', 0]);
        pkl.extend_from_slice(&[b'K', 2, b'K', 2, 0x86]); // TUPLE2 (2, 2)
        pkl.extend_from_slice(&[b'K', 2, b'K', 1, 0x86]); // TUPLE2 (2, 1)
        pkl.push(0x89); // NEWFALSE
        pkl.push(b')'); // EMPTY_TUPLE
        pkl.push(b't'); // TUPLE args
        pkl.push(b'R'); // REDUCE
        pkl.push(b's'); // SETITEM
        pkl.push(b'.'); // STOP

        let mut payload = Vec::new();
        for &v in &[1.25f32, -2.5f32, 3.75f32, 4.0f32] {
            payload.extend_from_slice(&v.to_le_bytes());
        }

        let zip_bytes = build_stored_zip(&[
            ("archive/data.pkl", &pkl),
            ("archive/byteorder", b"little"),
            ("archive/data/0", &payload),
        ]);

        let pth = PthArchive::from_bytes(zip_bytes).expect("parse synthetic pth");
        assert_eq!(pth.len(), 1);
        let info = pth.tensor_info("weight").expect("weight tensor");
        assert_eq!(info.dtype, PthDType::F32);
        assert_eq!(info.shape, vec![2, 2]);
        assert_eq!(info.strides, vec![2, 1]);
        assert!(info.is_contiguous());
        assert_eq!(pth.read_tensor_f32("weight").unwrap(), vec![1.25, -2.5, 3.75, 4.0]);
    }

    #[test]
    fn parses_real_voxcpm2_audiovae_pth() {
        let Some(path) = find_hf_cached_file("models--openbmb--VoxCPM2", "audiovae.pth") else {
            eprintln!("Skipping audiovae.pth test: VoxCPM2 checkpoint not found in HF cache");
            return;
        };

        let pth = PthArchive::open(&path).expect("safely parse real VoxCPM2 audiovae.pth");
        assert_eq!(pth.archive_prefix(), "vae/");
        assert_eq!(pth.byte_order(), ByteOrder::Little);
        assert_eq!(pth.len(), 312, "audiovae.pth should contain 312 tensors");

        // Verify scalar metadata parsed without executing Python
        assert_eq!(
            pth.metadata().get("metadata.kwargs.sample_rate"),
            Some(&MetaScalar::Int(16000))
        );

        // Verify FloatStorage tensor shape, dtype, and actual values
        let mu_bias = pth
            .tensor_info("encoder.fc_mu.bias")
            .expect("encoder.fc_mu.bias");
        assert_eq!(mu_bias.dtype, PthDType::F32);
        assert_eq!(mu_bias.shape, vec![64]);
        assert_eq!(mu_bias.strides, vec![1]);
        let mu_vals = pth.read_tensor_f32("encoder.fc_mu.bias").expect("read encoder.fc_mu.bias");
        assert_eq!(mu_vals.len(), 64);
        assert!(mu_vals.iter().all(|v| v.is_finite()));

        // Verify IntStorage tensor (`decoder.sr_bin_boundaries`)
        let sr_bins = pth
            .tensor_info("decoder.sr_bin_boundaries")
            .expect("decoder.sr_bin_boundaries");
        assert_eq!(sr_bins.dtype, PthDType::I32);
        let bin_vals = pth
            .read_tensor_i32("decoder.sr_bin_boundaries")
            .expect("read decoder.sr_bin_boundaries");
        assert_eq!(bin_vals.len() as u64, sr_bins.num_elements());
        assert!(!bin_vals.is_empty());

        // Verify every tensor has valid byte length matching dtype * numel
        for t in pth.tensors() {
            assert_eq!(
                t.byte_len,
                t.num_elements() * t.dtype.byte_size() as u64,
                "byte_len mismatch on tensor {}",
                t.name
            );
        }
    }
}
