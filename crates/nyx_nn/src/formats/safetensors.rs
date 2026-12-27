//! Safetensors reader/writer implementing the published binary layout:
//! `[u64 LE header_len][JSON header][data buffer]`.  Every header entry is
//! validated (dtype, shape, offsets, bounds, overlap) before any tensor is
//! returned.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use nyx_json::Json;
use nyx_tensor::{DType, Storage, Tensor};

use crate::{NnError, Result};

fn dtype_to_str(dt: DType) -> &'static str {
    match dt {
        DType::F64 => "F64",
        DType::F32 => "F32",
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        DType::I64 => "I64",
        DType::I32 => "I32",
        DType::I16 => "I16",
        DType::I8 => "I8",
        DType::U8 => "U8",
        DType::U32 => "U32",
        DType::Bool => "BOOL",
    }
}

fn str_to_dtype(s: &str) -> Option<DType> {
    Some(match s {
        "F64" => DType::F64,
        "F32" => DType::F32,
        "F16" => DType::F16,
        "BF16" => DType::BF16,
        "I64" => DType::I64,
        "I32" => DType::I32,
        "I16" => DType::I16,
        "I8" => DType::I8,
        "U8" => DType::U8,
        "U32" => DType::U32,
        "BOOL" => DType::Bool,
        _ => return None,
    })
}

/// Serialize named tensors into Safetensors bytes.
pub fn to_bytes(tensors: &[(String, Tensor)]) -> Result<Vec<u8>> {
    let mut names = HashSet::new();
    for (name, _) in tensors {
        if name.is_empty() {
            return Err(NnError::Format(
                "Safetensors tensor names cannot be empty".to_string(),
            ));
        }
        if name == "__metadata__" {
            return Err(NnError::Format(
                "'__metadata__' is reserved by Safetensors".to_string(),
            ));
        }
        if !names.insert(name.as_str()) {
            return Err(NnError::Format(format!("duplicate tensor name '{}'", name)));
        }
    }
    // Deterministic order: sort by name.
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by(|&a, &b| tensors[a].0.cmp(&tensors[b].0));
    let mut header = Json::obj();
    let mut data: Vec<u8> = Vec::new();
    for &i in &order {
        let (name, t) = &tensors[i];
        let bytes = t.to_raw_bytes();
        let begin = data.len();
        data.extend_from_slice(&bytes);
        let end = data.len();
        let mut entry = Json::obj();
        entry.set("dtype", Json::str(dtype_to_str(t.dtype())));
        entry.set(
            "shape",
            Json::Array(t.shape().iter().map(|&d| Json::int(d as i64)).collect()),
        );
        entry.set(
            "data_offsets",
            Json::Array(vec![Json::int(begin as i64), Json::int(end as i64)]),
        );
        header.set(name.clone(), entry);
    }
    let mut header_bytes = header.stringify().into_bytes();
    // Pad the JSON header with spaces to make the data buffer 8-byte aligned.
    let prefix = 8 + header_bytes.len();
    let pad = (8 - (prefix % 8)) % 8;
    header_bytes.extend(std::iter::repeat(b' ').take(pad));
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data);
    Ok(out)
}

/// Parse and validate Safetensors bytes.
pub fn from_bytes(bytes: &[u8]) -> Result<Vec<(String, Tensor)>> {
    if bytes.len() < 8 {
        return Err(NnError::Format(
            "Safetensors data is shorter than the 8-byte header length".to_string(),
        ));
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    if header_len > 100 * 1024 * 1024 {
        return Err(NnError::Format(format!(
            "Safetensors header length {} exceeds the 100 MiB safety limit",
            header_len
        )));
    }
    if 8usize
        .checked_add(header_len)
        .map_or(true, |end| end > bytes.len())
    {
        return Err(NnError::Format(format!(
            "Safetensors header length {} exceeds file size {}",
            header_len,
            bytes.len()
        )));
    }
    let header_text = std::str::from_utf8(&bytes[8..8 + header_len])
        .map_err(|_| NnError::Format("Safetensors header is not valid UTF-8".to_string()))?;
    let header = Json::parse(header_text)?;
    let entries = header
        .as_object()
        .ok_or_else(|| NnError::Format("Safetensors header must be a JSON object".to_string()))?;
    let data = &bytes[8 + header_len..];
    // (begin, end, name) intervals for overlap checking.
    let mut intervals: Vec<(usize, usize, String)> = Vec::new();
    let mut out: Vec<(String, Tensor)> = Vec::new();
    for (name, info) in entries {
        if name == "__metadata__" {
            let meta = info.as_object().ok_or_else(|| {
                NnError::Format("Safetensors __metadata__ must be an object".to_string())
            })?;
            for (k, v) in meta {
                if v.as_str().is_none() {
                    return Err(NnError::Format(format!(
                        "Safetensors __metadata__ value for '{}' must be a string",
                        k
                    )));
                }
            }
            continue;
        }
        let dtype_s = info
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| NnError::Format(format!("tensor '{}' missing dtype", name)))?;
        let dtype = str_to_dtype(dtype_s).ok_or_else(|| {
            NnError::Format(format!(
                "tensor '{}' has unsupported dtype '{}'",
                name, dtype_s
            ))
        })?;
        let shape_arr = info
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| NnError::Format(format!("tensor '{}' missing shape", name)))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut numel: usize = 1;
        for d in shape_arr {
            let dv = d.as_i64().ok_or_else(|| {
                NnError::Format(format!("tensor '{}' has non-integer shape dim", name))
            })?;
            if dv < 0 {
                return Err(NnError::Format(format!(
                    "tensor '{}' has negative shape dim {}",
                    name, dv
                )));
            }
            let du = dv as usize;
            numel = numel
                .checked_mul(du)
                .ok_or_else(|| NnError::Format(format!("tensor '{}' shape overflows", name)))?;
            shape.push(du);
        }
        let offs = info
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| NnError::Format(format!("tensor '{}' missing data_offsets", name)))?;
        if offs.len() != 2 {
            return Err(NnError::Format(format!(
                "tensor '{}' data_offsets must have two entries",
                name
            )));
        }
        let begin = offs[0]
            .as_i64()
            .ok_or_else(|| NnError::Format(format!("tensor '{}' bad offset", name)))?;
        let end = offs[1]
            .as_i64()
            .ok_or_else(|| NnError::Format(format!("tensor '{}' bad offset", name)))?;
        if begin < 0 || end < begin {
            return Err(NnError::Format(format!(
                "tensor '{}' has invalid data_offsets [{}, {}]",
                name, begin, end
            )));
        }
        let (begin, end) = (begin as usize, end as usize);
        let expected = numel
            .checked_mul(dtype.itemsize())
            .ok_or_else(|| NnError::Format(format!("tensor '{}' byte size overflows", name)))?;
        if end - begin != expected {
            return Err(NnError::Format(format!(
                "tensor '{}' has {} bytes for shape {:?} dtype {}, expected {}",
                name,
                end - begin,
                shape,
                dtype_s,
                expected
            )));
        }
        if end > data.len() {
            return Err(NnError::Format(format!(
                "tensor '{}' data range {}..{} exceeds data buffer length {}",
                name,
                begin,
                end,
                data.len()
            )));
        }
        intervals.push((begin, end, name.clone()));
        let storage = Storage::from_raw_bytes(dtype, &data[begin..end])?;
        let tensor = Tensor::from_storage_checked(storage, &shape)?;
        out.push((name.clone(), tensor));
    }
    intervals.sort_by_key(|(b, _, _)| *b);
    for w in intervals.windows(2) {
        if w[0].1 > w[1].0 {
            return Err(NnError::Format(format!(
                "tensors '{}' and '{}' have overlapping data ranges",
                w[0].2, w[1].2
            )));
        }
    }
    Ok(out)
}

pub fn save_file(path: impl AsRef<Path>, tensors: &[(String, Tensor)]) -> Result<()> {
    let bytes = to_bytes(tensors)?;
    fs::write(path.as_ref(), bytes)?;
    Ok(())
}

pub fn load_file(path: impl AsRef<Path>) -> Result<Vec<(String, Tensor)>> {
    let bytes = fs::read(path.as_ref())?;
    from_bytes(&bytes)
}
