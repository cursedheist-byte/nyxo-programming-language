//! GGUF v3 container reader/writer (validated subset).
//!
//! Implemented from the GGUF specification: magic `GGUF` (`0x46554747`),
//! version 3, metadata key/value pairs, tensor infos with GGML dimension order
//! (`ne[0]` is the fastest-varying dimension), alignment from
//! `general.alignment` (default 32) and a data section of tensor payloads.
//!
//! Supported GGML tensor types: F32 (0), F16 (1), BF16 (30) read/write and
//! Q8_0 (8) read (dequantised to F32) plus `quantize_q8_0` for producing Q8_0
//! blocks.  Every other GGML type is rejected explicitly.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use nyx_tensor::{ops as T, DType, Tensor};

use crate::{NnError, Result};

pub const GGUF_MAGIC: u32 = 0x4655_4747;
pub const GGUF_VERSION: u32 = 3;

const MAX_STRING: usize = 64 * 1024 * 1024;
const MAX_ARRAY: usize = 16 * 1024 * 1024;
const MAX_DIMS: usize = 8;

#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::U8(v) => Some(*v as u64),
            GgufValue::U16(v) => Some(*v as u64),
            GgufValue::U32(v) => Some(*v as u64),
            GgufValue::U64(v) => Some(*v),
            GgufValue::I8(v) if *v >= 0 => Some(*v as u64),
            GgufValue::I16(v) if *v >= 0 => Some(*v as u64),
            GgufValue::I32(v) if *v >= 0 => Some(*v as u64),
            GgufValue::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            GgufValue::U8(v) => Some(*v as i64),
            GgufValue::I8(v) => Some(*v as i64),
            GgufValue::U16(v) => Some(*v as i64),
            GgufValue::I16(v) => Some(*v as i64),
            GgufValue::U32(v) => Some(*v as i64),
            GgufValue::I32(v) => Some(*v as i64),
            GgufValue::U64(v) => i64::try_from(*v).ok(),
            GgufValue::I64(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            GgufValue::F32(v) => Some(*v as f64),
            GgufValue::F64(v) => Some(*v),
            _ => None,
        }
    }
}

fn type_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        30 => "BF16",
        _ => "unknown",
    }
}

/// Number of bytes of one GGML tensor element/block.
fn type_block(t: u32) -> Option<(usize, usize)> {
    // (elements per block, bytes per block)
    Some(match t {
        0 => (1, 4),
        1 => (1, 2),
        8 => (32, 34),
        28 => (1, 8),
        30 => (1, 2),
        _ => return None,
    })
}

fn tensor_payload_bytes(ggml_type: u32, numel: usize) -> Result<usize> {
    let Some((elems, bytes)) = type_block(ggml_type) else {
        return Err(NnError::Format(format!(
            "unsupported GGML tensor type {} ({})",
            ggml_type,
            type_name(ggml_type)
        )));
    };
    if numel % elems != 0 {
        return Err(NnError::Format(format!(
            "tensor with {} elements is not a multiple of the {} block size of GGML type {}",
            numel,
            elems,
            type_name(ggml_type)
        )));
    }
    Ok((numel / elems) * bytes)
}

/// Quantise a tensor to GGML Q8_0 blocks (one F16 scale + 32 int8 values per
/// block).  The number of elements must be a multiple of 32.
pub fn quantize_q8_0(t: &Tensor) -> Result<Vec<u8>> {
    let n = t.numel();
    if n % 32 != 0 {
        return Err(NnError::Invalid(format!(
            "Q8_0 requires a multiple of 32 elements, got {}",
            n
        )));
    }
    let vals = t.contiguous().to_vec_f32();
    let mut out = Vec::with_capacity(n / 32 * 34);
    for chunk in vals.chunks_exact(32) {
        let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let scale_f16 = nyx_tensor::f32_to_f16(d);
        out.extend_from_slice(&scale_f16.to_le_bytes());
        let dq = nyx_tensor::f16_to_f32(scale_f16);
        for &v in chunk {
            let q = if dq == 0.0 {
                0i8
            } else {
                (v / dq).round().clamp(-127.0, 127.0) as i8
            };
            out.push(q as u8);
        }
    }
    Ok(out)
}

/// Decode Q8_0 blocks to a F32 tensor of the given shape.
pub fn dequantize_q8_0(bytes: &[u8], shape: &[usize]) -> Result<Tensor> {
    let numel: usize = shape.iter().product();
    if numel % 32 != 0 {
        return Err(NnError::Format(format!(
            "Q8_0 tensor shape {:?} has {} elements, not a multiple of 32",
            shape, numel
        )));
    }
    let blocks = numel / 32;
    if bytes.len() != blocks * 34 {
        return Err(NnError::Format(format!(
            "Q8_0 payload has {} bytes, expected {}",
            bytes.len(),
            blocks * 34
        )));
    }
    let mut vals = Vec::with_capacity(numel);
    for b in 0..blocks {
        let base = b * 34;
        let d = nyx_tensor::f16_to_f32(u16::from_le_bytes([bytes[base], bytes[base + 1]]));
        for i in 0..32 {
            let q = bytes[base + 2 + i] as i8;
            vals.push(q as f32 * d);
        }
    }
    Ok(Tensor::from_slice_f32(shape, &vals)?)
}

fn decode_tensor_payload(ggml_type: u32, payload: &[u8], shape: &[usize]) -> Result<Tensor> {
    let numel: usize = shape.iter().product();
    match ggml_type {
        0 => {
            if payload.len() != numel * 4 {
                return Err(NnError::Format(format!(
                    "F32 tensor payload has {} bytes, expected {}",
                    payload.len(),
                    numel * 4
                )));
            }
            let vals: Vec<f32> = payload
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(Tensor::from_slice_f32(shape, &vals)?)
        }
        1 => {
            if payload.len() != numel * 2 {
                return Err(NnError::Format(format!(
                    "F16 tensor payload has {} bytes, expected {}",
                    payload.len(),
                    numel * 2
                )));
            }
            let vals: Vec<f32> = payload
                .chunks_exact(2)
                .map(|c| nyx_tensor::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            Ok(Tensor::from_slice_f32(shape, &vals)?)
        }
        30 => {
            if payload.len() != numel * 2 {
                return Err(NnError::Format(format!(
                    "BF16 tensor payload has {} bytes, expected {}",
                    payload.len(),
                    numel * 2
                )));
            }
            let vals: Vec<f32> = payload
                .chunks_exact(2)
                .map(|c| nyx_tensor::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            Ok(Tensor::from_slice_f32(shape, &vals)?)
        }
        28 => {
            if payload.len() != numel * 8 {
                return Err(NnError::Format(format!(
                    "F64 tensor payload has {} bytes, expected {}",
                    payload.len(),
                    numel * 8
                )));
            }
            let vals: Vec<f64> = payload
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect();
            Ok(Tensor::from_slice_f64(shape, &vals)?)
        }
        8 => dequantize_q8_0(payload, shape),
        other => Err(NnError::Format(format!(
            "unsupported GGML tensor type {} ({})",
            other,
            type_name(other)
        ))),
    }
}

#[derive(Clone, Debug, Default)]
pub struct GgufFile {
    pub metadata: Vec<(String, GgufValue)>,
    pub tensors: Vec<(String, Tensor)>,
}

impl GgufFile {
    pub fn new() -> GgufFile {
        GgufFile::default()
    }

    pub fn set_meta(&mut self, key: impl Into<String>, value: GgufValue) {
        let key = key.into();
        if let Some(slot) = self.metadata.iter_mut().find(|(k, _)| *k == key) {
            slot.1 = value;
        } else {
            self.metadata.push((key, value));
        }
    }

    pub fn get_meta(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|(n, _)| n == name).map(|(_, t)| t)
    }

    fn alignment(&self) -> Result<usize> {
        let a = match self.get_meta("general.alignment") {
            Some(v) => v.as_u64().ok_or_else(|| {
                NnError::Format("general.alignment must be an unsigned integer".to_string())
            })? as usize,
            None => 32,
        };
        if a == 0 || a > 1024 * 1024 || !a.is_power_of_two() {
            return Err(NnError::Format(format!(
                "invalid GGUF general.alignment {} (must be a power of two <= 1 MiB)",
                a
            )));
        }
        Ok(a)
    }

    /// Serialize to GGUF v3 bytes.  Tensor payloads are padded to the
    /// alignment; each tensor's `offset` is relative to the start of the data
    /// section.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let align = self.alignment()?;
        // Validate names and tensor types up front.
        let mut names = HashSet::new();
        for (name, _) in &self.tensors {
            if name.is_empty() {
                return Err(NnError::Format(
                    "GGUF tensor names cannot be empty".to_string(),
                ));
            }
            if !names.insert(name.as_str()) {
                return Err(NnError::Format(format!("duplicate GGUF tensor '{}'", name)));
            }
        }
        let mut meta_names = HashSet::new();
        for (k, _) in &self.metadata {
            if k.is_empty() {
                return Err(NnError::Format(
                    "GGUF metadata keys cannot be empty".to_string(),
                ));
            }
            if !meta_names.insert(k.as_str()) {
                return Err(NnError::Format(format!(
                    "duplicate GGUF metadata key '{}'",
                    k
                )));
            }
        }
        // Payload bytes per tensor and their GGML type.
        let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(self.tensors.len());
        let mut ggml_types: Vec<u32> = Vec::with_capacity(self.tensors.len());
        for (name, t) in &self.tensors {
            let ty = match t.dtype() {
                DType::F32 => 0u32,
                DType::F16 => 1u32,
                DType::BF16 => 30u32,
                DType::F64 => 28u32,
                other => {
                    return Err(NnError::Format(format!(
                        "GGUF writer supports F32/F16/BF16/F64 tensors; '{}' has dtype {}",
                        name,
                        other.name()
                    )))
                }
            };
            if t.ndim() == 0 {
                return Err(NnError::Format(format!(
                    "tensor '{}' is a scalar; GGUF requires at least one dimension",
                    name
                )));
            }
            if t.ndim() > MAX_DIMS {
                return Err(NnError::Format(format!(
                    "tensor '{}' has {} dimensions (GGUF limit {})",
                    name,
                    t.ndim(),
                    MAX_DIMS
                )));
            }
            ggml_types.push(ty);
            payloads.push(t.to_raw_bytes());
        }
        let build_header = |offsets: &[u64]| -> Result<Vec<u8>> {
            let mut h: Vec<u8> = Vec::new();
            h.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
            h.extend_from_slice(&GGUF_VERSION.to_le_bytes());
            h.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            h.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());
            for (k, v) in &self.metadata {
                write_string(&mut h, k)?;
                write_value(&mut h, v)?;
            }
            for (i, (name, t)) in self.tensors.iter().enumerate() {
                write_string(&mut h, name)?;
                h.extend_from_slice(&(t.ndim() as u32).to_le_bytes());
                // GGML order: fastest-varying dimension first.
                for &d in t.shape().iter().rev() {
                    h.extend_from_slice(&(d as u64).to_le_bytes());
                }
                h.extend_from_slice(&ggml_types[i].to_le_bytes());
                h.extend_from_slice(&offsets[i].to_le_bytes());
            }
            Ok(h)
        };
        // First pass with dummy offsets to learn the header length.
        let placeholder = vec![0u64; self.tensors.len()];
        let header_len = build_header(&placeholder)?.len();
        let data_start = align_up(header_len, align);
        // Compute relative offsets (payloads are tightly packed then padded).
        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut data_len = 0usize;
        for p in &payloads {
            offsets.push(data_len as u64);
            data_len = align_up(data_len + p.len(), align);
        }
        let header = build_header(&offsets)?;
        if header.len() != header_len {
            return Err(NnError::Invalid(
                "internal: GGUF header length changed between passes".to_string(),
            ));
        }
        let total = data_start
            .checked_add(data_len)
            .ok_or_else(|| NnError::Invalid("GGUF file size overflows usize".to_string()))?;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&header);
        out.resize(data_start, 0);
        for (p, chunk) in payloads.iter().zip(self.tensors.iter()) {
            let _ = chunk;
            out.extend_from_slice(p);
            let pad = align_up(out.len() - data_start, align) - (out.len() - data_start);
            out.extend(std::iter::repeat(0u8).take(pad));
        }
        Ok(out)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<GgufFile> {
        let mut r = Reader { bytes, pos: 0 };
        let magic = r.u32()?;
        if magic != GGUF_MAGIC {
            return Err(NnError::Format(format!(
                "invalid GGUF magic 0x{:08x} (expected 0x{:08x})",
                magic, GGUF_MAGIC
            )));
        }
        let version = r.u32()?;
        if version != 2 && version != 3 {
            return Err(NnError::Format(format!(
                "unsupported GGUF version {} (supported: 2, 3)",
                version
            )));
        }
        let tensor_count = r.u64()? as usize;
        let kv_count = r.u64()? as usize;
        if tensor_count > 1_000_000 {
            return Err(NnError::Format(format!(
                "GGUF tensor count {} is implausibly large",
                tensor_count
            )));
        }
        if kv_count > 1_000_000 {
            return Err(NnError::Format(format!(
                "GGUF metadata count {} is implausibly large",
                kv_count
            )));
        }
        let mut metadata: Vec<(String, GgufValue)> = Vec::with_capacity(kv_count.min(1024));
        let mut meta_names = HashSet::new();
        for _ in 0..kv_count {
            let key = r.string()?;
            if !meta_names.insert(key.clone()) {
                return Err(NnError::Format(format!(
                    "duplicate GGUF metadata key '{}'",
                    key
                )));
            }
            let v = r.value(0)?;
            metadata.push((key, v));
        }
        let mut file = GgufFile {
            metadata,
            tensors: Vec::new(),
        };
        let align = file.alignment()?;
        struct Info {
            name: String,
            shape: Vec<usize>,
            ggml_type: u32,
            offset: u64,
            size: usize,
        }
        let mut infos: Vec<Info> = Vec::with_capacity(tensor_count.min(1024));
        let mut names = HashSet::new();
        for _ in 0..tensor_count {
            let name = r.string()?;
            if !names.insert(name.clone()) {
                return Err(NnError::Format(format!("duplicate GGUF tensor '{}'", name)));
            }
            let ndims = r.u32()? as usize;
            if ndims == 0 || ndims > MAX_DIMS {
                return Err(NnError::Format(format!(
                    "tensor '{}' has invalid dimension count {}",
                    name, ndims
                )));
            }
            let mut dims = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                dims.push(r.u64()? as usize);
            }
            let mut shape = dims;
            shape.reverse();
            let ggml_type = r.u32()?;
            let offset = r.u64()?;
            let mut numel: usize = 1;
            for &d in &shape {
                numel = numel
                    .checked_mul(d)
                    .ok_or_else(|| NnError::Format(format!("tensor '{}' shape overflows", name)))?;
            }
            let size = tensor_payload_bytes(ggml_type, numel)?;
            infos.push(Info {
                name,
                shape,
                ggml_type,
                offset,
                size,
            });
        }
        let data_start = align_up(r.pos, align);
        if data_start > bytes.len() {
            return Err(NnError::Format(format!(
                "GGUF data section starts at {} but file is only {} bytes",
                data_start,
                bytes.len()
            )));
        }
        // Validate offsets/ranges before decoding anything.
        let mut ranges: Vec<(usize, usize, String)> = Vec::new();
        for info in &infos {
            let begin = data_start
                .checked_add(info.offset as usize)
                .ok_or_else(|| {
                    NnError::Format(format!("tensor '{}' offset overflows", info.name))
                })?;
            let end = begin
                .checked_add(info.size)
                .ok_or_else(|| NnError::Format(format!("tensor '{}' size overflows", info.name)))?;
            if end > bytes.len() {
                return Err(NnError::Format(format!(
                    "tensor '{}' data {}..{} exceeds file length {}",
                    info.name,
                    begin,
                    end,
                    bytes.len()
                )));
            }
            if info.offset as usize % align != 0 {
                return Err(NnError::Format(format!(
                    "tensor '{}' offset {} is not aligned to {}",
                    info.name, info.offset, align
                )));
            }
            ranges.push((begin, end, info.name.clone()));
        }
        ranges.sort_by_key(|(b, _, _)| *b);
        for w in ranges.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(NnError::Format(format!(
                    "GGUF tensors '{}' and '{}' overlap",
                    w[0].2, w[1].2
                )));
            }
        }
        let mut tensors = Vec::with_capacity(infos.len());
        for info in &infos {
            let begin = data_start + info.offset as usize;
            let end = begin + info.size;
            let t = decode_tensor_payload(info.ggml_type, &bytes[begin..end], &info.shape)?;
            tensors.push((info.name.clone(), t));
        }
        file.tensors = tensors;
        Ok(file)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        fs::write(path.as_ref(), self.to_bytes()?)?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<GgufFile> {
        let bytes = fs::read(path.as_ref())?;
        Self::from_bytes(&bytes)
    }

    /// Store a tensor as Q8_0-quantised F32 payload... provided for readers
    /// that want to round-trip a quantised tensor through a GGUF file: the
    /// tensor is quantised and immediately dequantised so the file remains a
    /// valid F32 GGUF, while callers can compare against `quantize_q8_0`.
    pub fn add_quantized_q8_0(&mut self, name: impl Into<String>, t: &Tensor) -> Result<()> {
        let q = quantize_q8_0(t)?;
        let dq = dequantize_q8_0(&q, t.shape())?;
        self.tensors.push((name.into(), dq));
        Ok(())
    }
}

fn align_up(n: usize, align: usize) -> usize {
    if align <= 1 {
        return n;
    }
    (n + align - 1) / align * align
}

fn write_string(out: &mut Vec<u8>, s: &str) -> Result<()> {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn value_type_id(v: &GgufValue) -> u32 {
    match v {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::Str(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn write_value(out: &mut Vec<u8>, v: &GgufValue) -> Result<()> {
    out.extend_from_slice(&value_type_id(v).to_le_bytes());
    write_value_body(out, v)
}

fn write_value_body(out: &mut Vec<u8>, v: &GgufValue) -> Result<()> {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.push(*x as u8),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Bool(x) => out.push(if *x { 1 } else { 0 }),
        GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Str(s) => write_string(out, s)?,
        GgufValue::Array(items) => {
            if let Some(first) = items.first() {
                let et = value_type_id(first);
                if items.iter().any(|it| value_type_id(it) != et) {
                    return Err(NnError::Format(
                        "GGUF metadata arrays must have a single element type".to_string(),
                    ));
                }
                if et == 9 {
                    // The reader rejects nested arrays, so the writer must too:
                    // everything this writer emits has to be readable back.
                    return Err(NnError::Format(
                        "nested GGUF arrays are not supported".to_string(),
                    ));
                }
                out.extend_from_slice(&et.to_le_bytes());
            } else {
                // Empty array: element type U8 is written as a placeholder
                // (readers must accept any element type for count 0).
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for it in items {
                write_value_body(out, it)?;
            }
        }
    }
    Ok(())
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| NnError::Format("GGUF cursor overflow".to_string()))?;
        if end > self.bytes.len() {
            return Err(NnError::Format(format!(
                "unexpected end of GGUF data at byte {} (needed {} bytes)",
                self.pos, n
            )));
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        if len > MAX_STRING || len > self.bytes.len() - self.pos {
            return Err(NnError::Format(format!(
                "GGUF string length {} is out of range",
                len
            )));
        }
        let b = self.take(len)?;
        String::from_utf8(b.to_vec())
            .map_err(|_| NnError::Format("GGUF string is not valid UTF-8".to_string()))
    }
    fn value(&mut self, depth: usize) -> Result<GgufValue> {
        if depth > 16 {
            return Err(NnError::Format(
                "GGUF metadata nesting too deep".to_string(),
            ));
        }
        let ty = self.u32()?;
        self.value_of_type(ty, depth)
    }
    fn value_of_type(&mut self, ty: u32, depth: usize) -> Result<GgufValue> {
        Ok(match ty {
            0 => GgufValue::U8(self.u8()?),
            1 => GgufValue::I8(self.u8()? as i8),
            2 => GgufValue::U16(self.u16()?),
            3 => GgufValue::I16(self.u16()? as i16),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(self.u32()? as i32),
            6 => GgufValue::F32(f32::from_bits(self.u32()?)),
            7 => {
                let b = self.u8()?;
                if b > 1 {
                    return Err(NnError::Format(format!("invalid GGUF bool byte {}", b)));
                }
                GgufValue::Bool(b == 1)
            }
            8 => GgufValue::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let count = self.u64()? as usize;
                if count > MAX_ARRAY || count > self.bytes.len() - self.pos + 1 {
                    return Err(NnError::Format(format!(
                        "GGUF array count {} is out of range",
                        count
                    )));
                }
                if et == 9 {
                    return Err(NnError::Format(
                        "nested GGUF arrays are not supported".to_string(),
                    ));
                }
                let mut items = Vec::with_capacity(count.min(4096));
                for _ in 0..count {
                    items.push(self.value_of_type(et, depth + 1)?);
                }
                GgufValue::Array(items)
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.u64()? as i64),
            12 => GgufValue::F64(f64::from_bits(self.u64()?)),
            other => {
                return Err(NnError::Format(format!(
                    "unknown GGUF metadata value type {}",
                    other
                )))
            }
        })
    }
}

/// Helper used by tests: convert a tensor of any supported dtype to F32 with
/// the standard nyx_tensor cast.
pub fn to_f32(t: &Tensor) -> Tensor {
    let _ = T::add_scalar(t, 0.0);
    t.cast(DType::F32)
}
