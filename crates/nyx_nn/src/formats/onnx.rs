//! Dependency-free ONNX (protobuf wire format) reader/writer for a validated
//! operator subset.
//!
//! Supported graph operators: `MatMul`, `Gemm`, `Add`, `Sub`, `Mul`, `Div`,
//! `Relu`, `Sigmoid`, `Tanh`, `Softmax` (axis-wise, ONNX opset >= 13),
//! `Reshape`, `Transpose`, `Constant`.  Supported tensor element types: F32,
//! F64, F16, BF16, I64, I32 and BOOL.  Unsupported operator sets, ops or
//! tensor types fail with an explicit error; the model is never executed with
//! guessed semantics.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use nyx_tensor::nn_ops as N;
use nyx_tensor::ops as T;
use nyx_tensor::{DType, Storage, Tensor};

use crate::{NnError, Result};

// ---------------------------------------------------------------------------
// Protobuf primitives
// ---------------------------------------------------------------------------

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn put_tag(out: &mut Vec<u8>, field: u32, wire: u32) {
    put_varint(out, ((field as u64) << 3) | wire as u64);
}

fn put_bytes(out: &mut Vec<u8>, field: u32, bytes: &[u8]) {
    put_tag(out, field, 2);
    put_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn put_str(out: &mut Vec<u8>, field: u32, s: &str) {
    put_bytes(out, field, s.as_bytes());
}

fn put_int(out: &mut Vec<u8>, field: u32, v: i64) {
    put_tag(out, field, 0);
    put_varint(out, v as u64);
}

fn put_packed_i64(out: &mut Vec<u8>, field: u32, vals: &[i64]) {
    if vals.is_empty() {
        return;
    }
    let mut tmp = Vec::new();
    for &v in vals {
        put_varint(&mut tmp, v as u64);
    }
    put_bytes(out, field, &tmp);
}

fn put_packed_f32(out: &mut Vec<u8>, field: u32, vals: &[f32]) {
    if vals.is_empty() {
        return;
    }
    let mut tmp = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        tmp.extend_from_slice(&v.to_le_bytes());
    }
    put_bytes(out, field, &tmp);
}

struct PReader<'a> {
    b: &'a [u8],
    pos: usize,
}

enum FieldVal<'a> {
    Varint(u64),
    Fixed32(u32),
    Fixed64(u64),
    Bytes(&'a [u8]),
}

impl<'a> PReader<'a> {
    fn new(b: &'a [u8]) -> Self {
        PReader { b, pos: 0 }
    }
    fn done(&self) -> bool {
        self.pos >= self.b.len()
    }
    fn varint(&mut self) -> Result<u64> {
        let mut result = 0u64;
        let mut shift = 0u32;
        loop {
            if self.pos >= self.b.len() {
                return Err(NnError::Format("truncated protobuf varint".to_string()));
            }
            let byte = self.b[self.pos];
            self.pos += 1;
            if shift >= 64 {
                return Err(NnError::Format("protobuf varint overflow".to_string()));
            }
            result |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
        }
    }
    fn next(&mut self) -> Result<Option<(u32, FieldVal<'a>)>> {
        if self.done() {
            return Ok(None);
        }
        let key = self.varint()?;
        let field = (key >> 3) as u32;
        let wire = (key & 7) as u32;
        if field == 0 {
            return Err(NnError::Format("protobuf field number 0".to_string()));
        }
        let v = match wire {
            0 => FieldVal::Varint(self.varint()?),
            1 => {
                if self.pos + 8 > self.b.len() {
                    return Err(NnError::Format("truncated protobuf fixed64".to_string()));
                }
                let mut a = [0u8; 8];
                a.copy_from_slice(&self.b[self.pos..self.pos + 8]);
                self.pos += 8;
                FieldVal::Fixed64(u64::from_le_bytes(a))
            }
            2 => {
                let len = self.varint()? as usize;
                if self.pos + len > self.b.len() {
                    return Err(NnError::Format(
                        "truncated protobuf bytes field".to_string(),
                    ));
                }
                let s = &self.b[self.pos..self.pos + len];
                self.pos += len;
                FieldVal::Bytes(s)
            }
            5 => {
                if self.pos + 4 > self.b.len() {
                    return Err(NnError::Format("truncated protobuf fixed32".to_string()));
                }
                let mut a = [0u8; 4];
                a.copy_from_slice(&self.b[self.pos..self.pos + 4]);
                self.pos += 4;
                FieldVal::Fixed32(u32::from_le_bytes(a))
            }
            other => {
                return Err(NnError::Format(format!(
                    "unsupported protobuf wire type {}",
                    other
                )))
            }
        };
        Ok(Some((field, v)))
    }
}

fn as_i64(v: &FieldVal) -> Result<i64> {
    match v {
        FieldVal::Varint(x) => Ok(*x as i64),
        _ => Err(NnError::Format(
            "protobuf field expected varint".to_string(),
        )),
    }
}

fn as_bytes<'a>(v: &FieldVal<'a>) -> Result<&'a [u8]> {
    match v {
        FieldVal::Bytes(b) => Ok(b),
        _ => Err(NnError::Format("protobuf field expected bytes".to_string())),
    }
}

fn as_str<'a>(v: &FieldVal<'a>) -> Result<&'a str> {
    std::str::from_utf8(as_bytes(v)?)
        .map_err(|_| NnError::Format("protobuf string field is not valid UTF-8".to_string()))
}

fn read_packed_i64(b: &[u8]) -> Result<Vec<i64>> {
    let mut r = PReader::new(b);
    let mut out = Vec::new();
    while !r.done() {
        out.push(r.varint()? as i64);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Public model types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum OnnxAttr {
    Float(f32),
    Int(i64),
    String(String),
    Tensor(Tensor),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    Strings(Vec<String>),
}

#[derive(Clone, Debug)]
pub struct OnnxNode {
    pub op_type: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: Vec<(String, OnnxAttr)>,
}

impl OnnxNode {
    pub fn new(op_type: &str, name: &str, inputs: &[&str], outputs: &[&str]) -> OnnxNode {
        OnnxNode {
            op_type: op_type.to_string(),
            name: name.to_string(),
            inputs: inputs.iter().map(|s| s.to_string()).collect(),
            outputs: outputs.iter().map(|s| s.to_string()).collect(),
            attrs: Vec::new(),
        }
    }
    pub fn attr(mut self, name: &str, value: OnnxAttr) -> OnnxNode {
        self.attrs.push((name.to_string(), value));
        self
    }
    fn attr_i(&self, name: &str) -> Option<i64> {
        self.attrs
            .iter()
            .find(|(k, _)| k == name)
            .and_then(|(_, v)| match v {
                OnnxAttr::Int(i) => Some(*i),
                _ => None,
            })
    }
    fn attr_f(&self, name: &str) -> Option<f32> {
        self.attrs
            .iter()
            .find(|(k, _)| k == name)
            .and_then(|(_, v)| match v {
                OnnxAttr::Float(f) => Some(*f),
                _ => None,
            })
    }
    fn attr_ints(&self, name: &str) -> Option<Vec<i64>> {
        self.attrs
            .iter()
            .find(|(k, _)| k == name)
            .and_then(|(_, v)| match v {
                OnnxAttr::Ints(v) => Some(v.clone()),
                _ => None,
            })
    }
    fn attr_tensor(&self, name: &str) -> Option<Tensor> {
        self.attrs
            .iter()
            .find(|(k, _)| k == name)
            .and_then(|(_, v)| match v {
                OnnxAttr::Tensor(t) => Some(t.clone()),
                _ => None,
            })
    }
}

#[derive(Clone, Debug)]
pub struct OnnxModel {
    pub ir_version: i64,
    pub opset_version: i64,
    pub producer: String,
    pub graph_name: String,
    /// Graph inputs: (name, optional static shape; None = unknown).
    pub inputs: Vec<(String, Option<Vec<i64>>)>,
    /// Graph outputs: (name, optional static shape).
    pub outputs: Vec<(String, Option<Vec<i64>>)>,
    pub initializers: Vec<(String, Tensor)>,
    pub nodes: Vec<OnnxNode>,
}

pub const SUPPORTED_OPS: &[&str] = &[
    "MatMul",
    "Gemm",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Relu",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "Reshape",
    "Transpose",
    "Constant",
];

fn elem_type_to_dtype(et: i64) -> Option<DType> {
    Some(match et {
        1 => DType::F32,
        6 => DType::I32,
        7 => DType::I64,
        9 => DType::Bool,
        10 => DType::F16,
        11 => DType::F64,
        16 => DType::BF16,
        _ => return None,
    })
}

fn dtype_to_elem_type(dt: DType) -> Option<i64> {
    Some(match dt {
        DType::F32 => 1,
        DType::I32 => 6,
        DType::I64 => 7,
        DType::Bool => 9,
        DType::F16 => 10,
        DType::F64 => 11,
        DType::BF16 => 16,
        _ => return None,
    })
}

fn encode_tensor_proto(t: &Tensor, name: &str) -> Result<Vec<u8>> {
    let et = dtype_to_elem_type(t.dtype()).ok_or_else(|| {
        NnError::Format(format!(
            "ONNX writer does not support dtype {} (tensor '{}')",
            t.dtype().name(),
            name
        ))
    })?;
    let dims: Vec<i64> = t.shape().iter().map(|&d| d as i64).collect();
    let raw = t.to_raw_bytes();
    let mut out = Vec::new();
    put_packed_i64(&mut out, 1, &dims);
    put_int(&mut out, 2, et);
    if !name.is_empty() {
        put_str(&mut out, 8, name);
    }
    if !raw.is_empty() {
        put_bytes(&mut out, 9, &raw);
    }
    Ok(out)
}

fn decode_tensor_proto(b: &[u8], context: &str) -> Result<(Option<String>, Tensor)> {
    let mut dims: Vec<i64> = Vec::new();
    let mut data_type: Option<i64> = None;
    let mut name: Option<String> = None;
    let mut raw: Option<&[u8]> = None;
    let mut floats: Vec<f32> = Vec::new();
    let mut doubles: Vec<f64> = Vec::new();
    let mut ints: Vec<i64> = Vec::new();
    let mut i32s: Vec<i64> = Vec::new();
    let mut r = PReader::new(b);
    while let Some((f, v)) = r.next()? {
        match f {
            1 => match v {
                FieldVal::Varint(x) => dims.push(x as i64),
                FieldVal::Bytes(bb) => dims.extend(read_packed_i64(bb)?),
                _ => {
                    return Err(NnError::Format(
                        "TensorProto.dims has wrong wire type".to_string(),
                    ))
                }
            },
            2 => data_type = Some(as_i64(&v)?),
            4 => match v {
                FieldVal::Bytes(bb) => {
                    if bb.len() % 4 != 0 {
                        return Err(NnError::Format(
                            "float_data length is not a multiple of 4".to_string(),
                        ));
                    }
                    floats.extend(
                        bb.chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                }
                FieldVal::Fixed32(x) => floats.push(f32::from_bits(x)),
                _ => {
                    return Err(NnError::Format(
                        "TensorProto.float_data has wrong wire type".to_string(),
                    ))
                }
            },
            5 => match v {
                FieldVal::Bytes(bb) => ints32_pack(bb, &mut i32s)?,
                FieldVal::Varint(x) => i32s.push(x as i64),
                _ => {
                    return Err(NnError::Format(
                        "TensorProto.int32_data has wrong wire type".to_string(),
                    ))
                }
            },
            7 => match v {
                FieldVal::Bytes(bb) => ints.extend(read_packed_i64(bb)?),
                FieldVal::Varint(x) => ints.push(x as i64),
                _ => {
                    return Err(NnError::Format(
                        "TensorProto.int64_data has wrong wire type".to_string(),
                    ))
                }
            },
            8 => name = Some(as_str(&v)?.to_string()),
            9 => raw = Some(as_bytes(&v)?),
            10 => match v {
                FieldVal::Bytes(bb) => {
                    if bb.len() % 8 != 0 {
                        return Err(NnError::Format(
                            "double_data length is not a multiple of 8".to_string(),
                        ));
                    }
                    doubles.extend(bb.chunks_exact(8).map(|c| {
                        f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                    }));
                }
                FieldVal::Fixed64(x) => doubles.push(f64::from_bits(x)),
                _ => {
                    return Err(NnError::Format(
                        "TensorProto.double_data has wrong wire type".to_string(),
                    ))
                }
            },
            _ => {}
        }
    }
    let et = data_type
        .ok_or_else(|| NnError::Format(format!("{}: TensorProto missing data_type", context)))?;
    let dtype = elem_type_to_dtype(et).ok_or_else(|| {
        NnError::Format(format!(
            "{}: unsupported ONNX tensor element type {}",
            context, et
        ))
    })?;
    let mut shape = Vec::with_capacity(dims.len());
    let mut numel: usize = 1;
    for d in &dims {
        if *d < 0 {
            return Err(NnError::Format(format!(
                "{}: negative tensor dimension {}",
                context, d
            )));
        }
        numel = numel
            .checked_mul(*d as usize)
            .ok_or_else(|| NnError::Format(format!("{}: tensor shape overflows", context)))?;
        shape.push(*d as usize);
    }
    let bytes: Vec<u8> = if let Some(rb) = raw {
        if rb.len() != numel * dtype.itemsize() {
            return Err(NnError::Format(format!(
                "{}: raw_data has {} bytes but shape {:?} of {} needs {}",
                context,
                rb.len(),
                shape,
                dtype.name(),
                numel * dtype.itemsize()
            )));
        }
        rb.to_vec()
    } else {
        // Typed repeated fields.
        match dtype {
            DType::F32 => {
                if floats.len() != numel {
                    return Err(NnError::Format(format!(
                        "{}: float_data has {} values, expected {}",
                        context,
                        floats.len(),
                        numel
                    )));
                }
                floats.iter().flat_map(|v| v.to_le_bytes()).collect()
            }
            DType::F64 => {
                if doubles.len() != numel {
                    return Err(NnError::Format(format!(
                        "{}: double_data has {} values, expected {}",
                        context,
                        doubles.len(),
                        numel
                    )));
                }
                doubles.iter().flat_map(|v| v.to_le_bytes()).collect()
            }
            DType::I64 => {
                if ints.len() != numel {
                    return Err(NnError::Format(format!(
                        "{}: int64_data has {} values, expected {}",
                        context,
                        ints.len(),
                        numel
                    )));
                }
                ints.iter().flat_map(|v| v.to_le_bytes()).collect()
            }
            DType::I32 => {
                if i32s.len() != numel {
                    return Err(NnError::Format(format!(
                        "{}: int32_data has {} values, expected {}",
                        context,
                        i32s.len(),
                        numel
                    )));
                }
                i32s.iter()
                    .flat_map(|v| (*v as i32).to_le_bytes())
                    .collect()
            }
            other => {
                return Err(NnError::Format(format!(
                    "{}: dtype {} requires raw_data",
                    context,
                    other.name()
                )))
            }
        }
    };
    let storage = Storage::from_raw_bytes(dtype, &bytes)?;
    let t = Tensor::from_storage_checked(storage, &shape)?;
    Ok((name, t))
}

fn ints32_pack(bb: &[u8], out: &mut Vec<i64>) -> Result<()> {
    let mut r = PReader::new(bb);
    while !r.done() {
        out.push(r.varint()? as i64);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Model encode / decode
// ---------------------------------------------------------------------------

fn encode_attr(out: &mut Vec<u8>, name: &str, value: &OnnxAttr) -> Result<()> {
    let mut a = Vec::new();
    put_str(&mut a, 1, name);
    let type_id: i64 = match value {
        OnnxAttr::Float(f) => {
            put_tag(&mut a, 2, 5);
            a.extend_from_slice(&f.to_le_bytes());
            1
        }
        OnnxAttr::Int(i) => {
            put_int(&mut a, 3, *i);
            2
        }
        OnnxAttr::String(s) => {
            put_bytes(&mut a, 4, s.as_bytes());
            3
        }
        OnnxAttr::Tensor(t) => {
            put_bytes(&mut a, 5, &encode_tensor_proto(t, "")?);
            4
        }
        OnnxAttr::Floats(fs) => {
            put_packed_f32(&mut a, 7, fs);
            6
        }
        OnnxAttr::Ints(is) => {
            put_packed_i64(&mut a, 8, is);
            7
        }
        OnnxAttr::Strings(ss) => {
            for s in ss {
                put_bytes(&mut a, 9, s.as_bytes());
            }
            8
        }
    };
    put_int(&mut a, 20, type_id);
    put_bytes(out, 5, &a);
    Ok(())
}

fn decode_attr(b: &[u8]) -> Result<(String, OnnxAttr)> {
    let mut name: Option<String> = None;
    let mut ty: i64 = 0;
    let mut float_v: Option<f32> = None;
    let mut int_v: Option<i64> = None;
    let mut str_v: Option<String> = None;
    let mut tensor_v: Option<Tensor> = None;
    let mut floats_v: Vec<f32> = Vec::new();
    let mut ints_v: Vec<i64> = Vec::new();
    let mut strings_v: Vec<String> = Vec::new();
    let mut r = PReader::new(b);
    while let Some((f, v)) = r.next()? {
        match f {
            1 => name = Some(as_str(&v)?.to_string()),
            2 => {
                if let FieldVal::Fixed32(x) = v {
                    float_v = Some(f32::from_bits(x));
                } else {
                    return Err(NnError::Format(
                        "AttributeProto.f has wrong wire type".to_string(),
                    ));
                }
            }
            3 => int_v = Some(as_i64(&v)?),
            4 => str_v = Some(as_str(&v)?.to_string()),
            5 => tensor_v = Some(decode_tensor_proto(as_bytes(&v)?, "Constant attribute")?.1),
            7 => match v {
                FieldVal::Bytes(bb) => {
                    floats_v.extend(
                        bb.chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                }
                FieldVal::Fixed32(x) => floats_v.push(f32::from_bits(x)),
                _ => {}
            },
            8 => match v {
                FieldVal::Bytes(bb) => ints_v.extend(read_packed_i64(bb)?),
                FieldVal::Varint(x) => ints_v.push(x as i64),
                _ => {}
            },
            9 => strings_v.push(as_str(&v)?.to_string()),
            20 => ty = as_i64(&v)?,
            _ => {}
        }
    }
    let name = name.ok_or_else(|| NnError::Format("AttributeProto missing name".to_string()))?;
    let val = match ty {
        1 => OnnxAttr::Float(
            float_v.ok_or_else(|| NnError::Format(format!("attribute '{}' missing f", name)))?,
        ),
        2 => OnnxAttr::Int(
            int_v.ok_or_else(|| NnError::Format(format!("attribute '{}' missing i", name)))?,
        ),
        3 => OnnxAttr::String(
            str_v.ok_or_else(|| NnError::Format(format!("attribute '{}' missing s", name)))?,
        ),
        4 => OnnxAttr::Tensor(
            tensor_v.ok_or_else(|| NnError::Format(format!("attribute '{}' missing t", name)))?,
        ),
        6 => OnnxAttr::Floats(floats_v),
        7 => OnnxAttr::Ints(ints_v),
        8 => OnnxAttr::Strings(strings_v),
        0 => {
            // Some producers omit `type`; infer from the populated field.
            if let Some(t) = tensor_v {
                OnnxAttr::Tensor(t)
            } else if let Some(f) = float_v {
                OnnxAttr::Float(f)
            } else if let Some(i) = int_v {
                OnnxAttr::Int(i)
            } else if let Some(s) = str_v {
                OnnxAttr::String(s)
            } else if !ints_v.is_empty() {
                OnnxAttr::Ints(ints_v)
            } else if !floats_v.is_empty() {
                OnnxAttr::Floats(floats_v)
            } else {
                return Err(NnError::Format(format!(
                    "attribute '{}' has no recognised value",
                    name
                )));
            }
        }
        other => {
            return Err(NnError::Format(format!(
                "unsupported ONNX attribute type {} for '{}'",
                other, name
            )))
        }
    };
    Ok((name, val))
}

fn decode_node(b: &[u8]) -> Result<OnnxNode> {
    let mut n = OnnxNode {
        op_type: String::new(),
        name: String::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        attrs: Vec::new(),
    };
    let mut domain = String::new();
    let mut r = PReader::new(b);
    while let Some((f, v)) = r.next()? {
        match f {
            1 => n.inputs.push(as_str(&v)?.to_string()),
            2 => n.outputs.push(as_str(&v)?.to_string()),
            3 => n.name = as_str(&v)?.to_string(),
            4 => n.op_type = as_str(&v)?.to_string(),
            5 => n.attrs.push(decode_attr(as_bytes(&v)?)?),
            7 => domain = as_str(&v)?.to_string(),
            _ => {}
        }
    }
    if !domain.is_empty() && domain != "ai.onnx" {
        return Err(NnError::Format(format!(
            "unsupported ONNX node domain '{}' for op '{}'",
            domain, n.op_type
        )));
    }
    Ok(n)
}

fn decode_value_info(b: &[u8]) -> Result<(String, Option<Vec<i64>>)> {
    let mut name = String::new();
    let mut shape: Option<Vec<i64>> = None;
    let mut r = PReader::new(b);
    while let Some((f, v)) = r.next()? {
        match f {
            1 => name = as_str(&v)?.to_string(),
            2 => {
                // TypeProto
                let mut tr = PReader::new(as_bytes(&v)?);
                while let Some((tf, tv)) = tr.next()? {
                    if tf == 1 {
                        // TypeProto.Tensor
                        let mut rr = PReader::new(as_bytes(&tv)?);
                        while let Some((xf, xv)) = rr.next()? {
                            if xf == 2 {
                                // TensorShapeProto
                                let mut dims = Vec::new();
                                let mut sr = PReader::new(as_bytes(&xv)?);
                                while let Some((sf, sv)) = sr.next()? {
                                    if sf == 1 {
                                        // Dimension
                                        let mut val: Option<i64> = None;
                                        let mut dr = PReader::new(as_bytes(&sv)?);
                                        while let Some((df, dv)) = dr.next()? {
                                            if df == 1 {
                                                val = Some(as_i64(&dv)?);
                                            }
                                        }
                                        dims.push(val.unwrap_or(-1));
                                    }
                                }
                                shape = Some(dims);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if name.is_empty() {
        return Err(NnError::Format("ValueInfoProto missing name".to_string()));
    }
    Ok((name, shape))
}

fn encode_value_info(name: &str, shape: Option<&[i64]>) -> Vec<u8> {
    let mut shape_b = Vec::new();
    if let Some(dims) = shape {
        for &d in dims {
            let mut dim_b = Vec::new();
            if d >= 0 {
                put_int(&mut dim_b, 1, d);
            } else if d == -1 {
                put_str(&mut dim_b, 2, "batch");
            }
            put_bytes(&mut shape_b, 1, &dim_b);
        }
    }
    let mut t_b = Vec::new();
    if let Some(dims) = shape {
        put_bytes(&mut t_b, 2, &shape_b);
        let _ = dims;
    }
    let mut tensor_type = Vec::new();
    put_int(&mut tensor_type, 1, 1); // elem_type FLOAT
    if shape.is_some() {
        put_bytes(&mut tensor_type, 2, &shape_b);
    }
    let mut ty = Vec::new();
    put_bytes(&mut ty, 1, &tensor_type);
    let mut out = Vec::new();
    put_str(&mut out, 1, name);
    put_bytes(&mut out, 2, &ty);
    out
}

impl OnnxModel {
    /// A single-input, single-output stack of `Gemm` layers with optional
    /// activation after each hidden layer.  Weights are stored as `[out, in]`
    /// (PyTorch convention) and exported with `transB = 1`, matching
    /// `y = x @ W^T + b`.
    pub fn mlp(
        input_name: &str,
        input_dim: usize,
        layers: &[(Tensor, Option<Tensor>)],
        activations: &[&str],
    ) -> Result<OnnxModel> {
        if layers.is_empty() {
            return Err(NnError::Invalid(
                "ONNX mlp requires at least one layer".to_string(),
            ));
        }
        let mut initializers = Vec::new();
        let mut nodes = Vec::new();
        let mut prev = input_name.to_string();
        let mut prev_dim = input_dim;
        for (i, (w, b)) in layers.iter().enumerate() {
            if w.ndim() != 2 || w.shape()[1] != prev_dim {
                return Err(NnError::Shape(format!(
                    "layer {} weight shape {:?} does not accept input dim {}",
                    i,
                    w.shape(),
                    prev_dim
                )));
            }
            let out_dim = w.shape()[0];
            let w_name = format!("layer{}.weight", i);
            initializers.push((w_name.clone(), w.clone()));
            let mut inputs = vec![prev.clone(), w_name];
            if let Some(bias) = b {
                if bias.shape() != [out_dim] {
                    return Err(NnError::Shape(format!(
                        "layer {} bias shape {:?} does not match out dim {}",
                        i,
                        bias.shape(),
                        out_dim
                    )));
                }
                let b_name = format!("layer{}.bias", i);
                initializers.push((b_name.clone(), bias.clone()));
                inputs.push(b_name);
            }
            let gemm_out = format!("gemm{}", i);
            let mut node = OnnxNode::new(
                "Gemm",
                &format!("layer{}_gemm", i),
                &inputs.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                &[gemm_out.as_str()],
            )
            .attr("alpha", OnnxAttr::Float(1.0))
            .attr("beta", OnnxAttr::Float(1.0))
            .attr("transB", OnnxAttr::Int(1));
            let has_bias = b.is_some();
            if !has_bias {
                // Without C the Gemm only needs alpha/transB; beta is harmless.
            }
            nodes.push(node.clone());
            let _ = &mut node;
            let mut cur = gemm_out;
            if i < activations.len() && !activations[i].is_empty() {
                let act = activations[i];
                let act_out = format!("act{}", i);
                nodes.push(OnnxNode::new(
                    act,
                    &format!("layer{}_act", i),
                    &[cur.as_str()],
                    &[act_out.as_str()],
                ));
                cur = act_out;
            }
            prev = cur;
            prev_dim = out_dim;
        }
        let out_name = "output";
        let mut model = OnnxModel {
            ir_version: 7,
            opset_version: 17,
            producer: "nyxo_nn".to_string(),
            graph_name: "nyxo_mlp".to_string(),
            inputs: vec![(input_name.to_string(), Some(vec![-1, input_dim as i64]))],
            outputs: vec![(out_name.to_string(), Some(vec![-1, prev_dim as i64]))],
            initializers,
            nodes,
        };
        // Point the final node's last output at the graph output name.
        let last = model.nodes.last_mut().unwrap();
        let old = last.outputs[0].clone();
        if old != out_name {
            if let Some(last_node) = model.nodes.last_mut() {
                last_node.outputs[0] = out_name.to_string();
            }
        }
        // The previous rename leaves no consumers of `old` because it was the
        // last node's output.  Validate connectivity now.
        model.validate()?;
        Ok(model)
    }

    /// Check operator support, attribute names, connectivity and output names.
    pub fn validate(&self) -> Result<()> {
        if !(13..=21).contains(&self.opset_version) {
            return Err(NnError::Format(format!(
                "unsupported ONNX opset {} (supported: 13..=21)",
                self.opset_version
            )));
        }
        let mut available: HashSet<String> = HashSet::new();
        for (name, _) in &self.inputs {
            if !available.insert(name.clone()) {
                return Err(NnError::Format(format!("duplicate graph input '{}'", name)));
            }
        }
        let mut init_names = HashSet::new();
        for (name, t) in &self.initializers {
            if !init_names.insert(name.clone()) {
                return Err(NnError::Format(format!("duplicate initializer '{}'", name)));
            }
            for &d in t.shape() {
                if d == 0 {
                    // Zero-sized tensors are legal in ONNX; allowed.
                }
            }
            available.insert(name.clone());
        }
        let mut produced: HashSet<String> = HashSet::new();
        for (ni, node) in self.nodes.iter().enumerate() {
            let ctx = format!("node #{} ({})", ni, node.op_type);
            if !SUPPORTED_OPS.contains(&node.op_type.as_str()) {
                return Err(NnError::Format(format!(
                    "{}: unsupported ONNX operator '{}' (supported: {})",
                    ctx,
                    node.op_type,
                    SUPPORTED_OPS.join(", ")
                )));
            }
            if node.outputs.len() != 1 {
                return Err(NnError::Format(format!(
                    "{}: supported ONNX operators produce exactly one output, got {}",
                    ctx,
                    node.outputs.len()
                )));
            }
            for out in &node.outputs {
                if out.is_empty() {
                    return Err(NnError::Format(format!("{}: empty output name", ctx)));
                }
                if !produced.insert(out.clone()) {
                    return Err(NnError::Format(format!(
                        "{}: output '{}' is produced more than once",
                        ctx, out
                    )));
                }
            }
            for inp in &node.inputs {
                if inp.is_empty() {
                    // Optional omitted input (e.g. Gemm C).
                    continue;
                }
                if !available.contains(inp) {
                    return Err(NnError::Format(format!(
                        "{}: input '{}' is not defined before use",
                        ctx, inp
                    )));
                }
            }
            // Attribute validation per op.
            for (an, av) in &node.attrs {
                match (node.op_type.as_str(), an.as_str()) {
                    ("Gemm", "alpha" | "beta" | "transA" | "transB") => {}
                    ("Softmax", "axis") => {}
                    ("Transpose", "perm") => {}
                    ("Reshape", "allowzero") => {}
                    (
                        "Constant",
                        "value" | "value_float" | "value_floats" | "value_int" | "value_ints"
                        | "value_string",
                    ) => {}
                    (_, other) => {
                        return Err(NnError::Format(format!(
                            "{}: unsupported attribute '{}'",
                            ctx, other
                        )))
                    }
                }
                let _ = av;
            }
            // Arity checks.
            let required_inputs = match node.op_type.as_str() {
                "Relu" | "Sigmoid" | "Tanh" | "Softmax" | "Transpose" | "Constant" => 0,
                "Reshape" => 1,
                "Gemm" | "MatMul" | "Add" | "Sub" | "Mul" | "Div" => 2,
                _ => 0,
            };
            let present = node.inputs.iter().filter(|s| !s.is_empty()).count();
            if present < required_inputs {
                return Err(NnError::Format(format!(
                    "{}: expected at least {} inputs, got {}",
                    ctx, required_inputs, present
                )));
            }
            match node.op_type.as_str() {
                "Relu" | "Sigmoid" | "Tanh" | "Softmax" | "Transpose" | "Reshape" => {
                    if present != 1 && node.op_type != "Reshape" {
                        return Err(NnError::Format(format!(
                            "{}: expected 1 input, got {}",
                            ctx, present
                        )));
                    }
                }
                "MatMul" | "Add" | "Sub" | "Mul" | "Div" => {
                    if present != 2 {
                        return Err(NnError::Format(format!(
                            "{}: expected 2 inputs, got {}",
                            ctx, present
                        )));
                    }
                }
                "Gemm" => {
                    if present != 2 && present != 3 {
                        return Err(NnError::Format(format!(
                            "{}: Gemm expects 2 or 3 inputs, got {}",
                            ctx, present
                        )));
                    }
                    if node.inputs.len() > 3 {
                        return Err(NnError::Format(format!("{}: too many inputs", ctx)));
                    }
                }
                _ => {}
            }
            for out in &node.outputs {
                if !out.is_empty() {
                    available.insert(out.clone());
                }
            }
        }
        for (name, _) in &self.outputs {
            if !produced.contains(name) {
                return Err(NnError::Format(format!(
                    "graph output '{}' is not produced by any node",
                    name
                )));
            }
        }
        for node in &self.nodes {
            for out in &node.outputs {
                if self.outputs.iter().any(|(n, _)| n == out) {
                    // Fine.
                }
            }
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut graph = Vec::new();
        for node in &self.nodes {
            let mut nb = Vec::new();
            for i in &node.inputs {
                put_str(&mut nb, 1, i);
            }
            for o in &node.outputs {
                put_str(&mut nb, 2, o);
            }
            put_str(&mut nb, 3, &node.name);
            put_str(&mut nb, 4, &node.op_type);
            for (an, av) in &node.attrs {
                encode_attr(&mut nb, an, av)?;
            }
            put_bytes(&mut graph, 1, &nb);
        }
        put_str(&mut graph, 2, &self.graph_name);
        for (name, t) in &self.initializers {
            put_bytes(&mut graph, 5, &encode_tensor_proto(t, name)?);
        }
        for (name, shape) in &self.inputs {
            put_bytes(&mut graph, 11, &encode_value_info(name, shape.as_deref()));
        }
        for (name, shape) in &self.outputs {
            put_bytes(&mut graph, 12, &encode_value_info(name, shape.as_deref()));
        }
        let mut model = Vec::new();
        put_int(&mut model, 1, self.ir_version);
        put_str(&mut model, 2, &self.producer);
        put_str(&mut model, 3, "0.1.0");
        put_bytes(&mut model, 7, &graph);
        // OperatorSetIdProto (ai.onnx default domain).
        let mut opset = Vec::new();
        put_int(&mut opset, 2, self.opset_version);
        put_bytes(&mut model, 8, &opset);
        Ok(model)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<OnnxModel> {
        let mut ir_version = 0i64;
        let mut opset_version = 0i64;
        let mut producer = String::new();
        let mut graph_bytes: Option<&[u8]> = None;
        let mut r = PReader::new(bytes);
        while let Some((f, v)) = r.next()? {
            match f {
                1 => ir_version = as_i64(&v)?,
                2 => producer = as_str(&v)?.to_string(),
                7 => graph_bytes = Some(as_bytes(&v)?),
                8 => {
                    let mut or = PReader::new(as_bytes(&v)?);
                    let mut domain = String::new();
                    let mut version = 0i64;
                    while let Some((of, ov)) = or.next()? {
                        match of {
                            1 => domain = as_str(&ov)?.to_string(),
                            2 => version = as_i64(&ov)?,
                            _ => {}
                        }
                    }
                    if !domain.is_empty() && domain != "ai.onnx" {
                        return Err(NnError::Format(format!(
                            "unsupported ONNX opset domain '{}'",
                            domain
                        )));
                    }
                    if domain.is_empty() || domain == "ai.onnx" {
                        opset_version = version;
                    }
                }
                _ => {}
            }
        }
        if ir_version < 3 || ir_version > 10 {
            return Err(NnError::Format(format!(
                "unsupported ONNX IR version {} (supported: 3..=10)",
                ir_version
            )));
        }
        let gb =
            graph_bytes.ok_or_else(|| NnError::Format("ONNX model has no graph".to_string()))?;
        let mut graph_name = String::new();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut initializers = Vec::new();
        let mut nodes = Vec::new();
        let mut gr = PReader::new(gb);
        while let Some((f, v)) = gr.next()? {
            match f {
                1 => nodes.push(decode_node(as_bytes(&v)?)?),
                2 => graph_name = as_str(&v)?.to_string(),
                5 => {
                    let (name, t) = decode_tensor_proto(as_bytes(&v)?, "initializer")?;
                    let name = name.ok_or_else(|| {
                        NnError::Format("ONNX initializer is missing a name".to_string())
                    })?;
                    initializers.push((name, t));
                }
                11 => inputs.push(decode_value_info(as_bytes(&v)?)?),
                12 => outputs.push(decode_value_info(as_bytes(&v)?)?),
                _ => {}
            }
        }
        let model = OnnxModel {
            ir_version,
            opset_version,
            producer,
            graph_name,
            inputs,
            outputs,
            initializers,
            nodes,
        };
        model.validate()?;
        Ok(model)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        fs::write(path.as_ref(), self.to_bytes()?)?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<OnnxModel> {
        Self::from_bytes(&fs::read(path.as_ref())?)
    }

    /// Execute the graph on CPU with the given graph inputs.
    pub fn execute(&self, feeds: &[(String, Tensor)]) -> Result<Vec<(String, Tensor)>> {
        self.validate()?;
        let mut env: HashMap<String, Tensor> = HashMap::new();
        for (name, t) in &self.initializers {
            env.insert(name.clone(), t.clone());
        }
        let input_names: HashSet<&str> = self.inputs.iter().map(|(n, _)| n.as_str()).collect();
        for (name, t) in feeds {
            if !input_names.contains(name.as_str()) {
                return Err(NnError::Invalid(format!(
                    "feed '{}' is not a graph input (inputs: {:?})",
                    name,
                    self.inputs.iter().map(|(n, _)| n).collect::<Vec<_>>()
                )));
            }
            env.insert(name.clone(), t.clone());
        }
        for (name, _) in &self.inputs {
            if !env.contains_key(name) {
                return Err(NnError::Invalid(format!(
                    "missing value for graph input '{}'",
                    name
                )));
            }
        }
        let get = |env: &HashMap<String, Tensor>, name: &str, ctx: &str| -> Result<Tensor> {
            env.get(name)
                .cloned()
                .ok_or_else(|| NnError::Invalid(format!("{}: missing input '{}'", ctx, name)))
        };
        for (ni, node) in self.nodes.iter().enumerate() {
            let ctx = format!("node #{} ({})", ni, node.op_type);
            let ins: Vec<&str> = node.inputs.iter().map(|s| s.as_str()).collect();
            let out = match node.op_type.as_str() {
                "MatMul" => T::matmul(&get(&env, ins[0], &ctx)?, &get(&env, ins[1], &ctx)?)?,
                "Gemm" => {
                    let a = get(&env, ins[0], &ctx)?;
                    let b = get(&env, ins[1], &ctx)?;
                    let trans_a = node.attr_i("transA").unwrap_or(0) != 0;
                    let trans_b = node.attr_i("transB").unwrap_or(0) != 0;
                    if a.ndim() != 2 || b.ndim() != 2 {
                        return Err(NnError::Shape(format!(
                            "{}: Gemm supports 2-D A and B, got {:?} and {:?}",
                            ctx,
                            a.shape(),
                            b.shape()
                        )));
                    }
                    let a = if trans_a { a.t()? } else { a };
                    let b = if trans_b { b.t()? } else { b };
                    let alpha = node.attr_f("alpha").unwrap_or(1.0) as f64;
                    let beta = node.attr_f("beta").unwrap_or(1.0) as f64;
                    let mut y = T::matmul(&a, &b)?;
                    if alpha != 1.0 {
                        y = T::mul_scalar(&y, alpha)?;
                    }
                    if ins.len() >= 3 && !ins[2].is_empty() {
                        let c = get(&env, ins[2], &ctx)?;
                        let c = if beta != 1.0 {
                            T::mul_scalar(&c, beta)?
                        } else {
                            c
                        };
                        y = T::add(&y, &c)?;
                    }
                    y
                }
                "Add" => T::add(&get(&env, ins[0], &ctx)?, &get(&env, ins[1], &ctx)?)?,
                "Sub" => T::sub(&get(&env, ins[0], &ctx)?, &get(&env, ins[1], &ctx)?)?,
                "Mul" => T::mul(&get(&env, ins[0], &ctx)?, &get(&env, ins[1], &ctx)?)?,
                "Div" => T::div(&get(&env, ins[0], &ctx)?, &get(&env, ins[1], &ctx)?)?,
                "Relu" => N::relu(&get(&env, ins[0], &ctx)?)?,
                "Sigmoid" => N::sigmoid(&get(&env, ins[0], &ctx)?)?,
                "Tanh" => N::tanh(&get(&env, ins[0], &ctx)?)?,
                "Softmax" => {
                    let x = get(&env, ins[0], &ctx)?;
                    let axis = node.attr_i("axis").unwrap_or(-1);
                    N::softmax(&x, axis as isize)?
                }
                "Transpose" => {
                    let x = get(&env, ins[0], &ctx)?;
                    let perm: Vec<usize> = match node.attr_ints("perm") {
                        Some(p) => p
                            .into_iter()
                            .map(|v| {
                                if v < 0 || v as usize >= x.ndim() {
                                    Err(NnError::Format(format!(
                                        "{}: perm entry {} out of range for rank {}",
                                        ctx,
                                        v,
                                        x.ndim()
                                    )))
                                } else {
                                    Ok(v as usize)
                                }
                            })
                            .collect::<Result<Vec<_>>>()?,
                        None => (0..x.ndim()).rev().collect(),
                    };
                    if perm.len() != x.ndim() {
                        return Err(NnError::Shape(format!(
                            "{}: perm length {} does not match rank {}",
                            ctx,
                            perm.len(),
                            x.ndim()
                        )));
                    }
                    x.permute(&perm)?
                }
                "Reshape" => {
                    let x = get(&env, ins[0], &ctx)?;
                    let s = get(&env, ins[1], &ctx)?;
                    if !s.dtype().is_int() {
                        return Err(NnError::Invalid(format!(
                            "{}: Reshape shape input must be integer, got {}",
                            ctx,
                            s.dtype().name()
                        )));
                    }
                    let allowzero = node.attr_i("allowzero").unwrap_or(0) != 0;
                    let raw: Vec<i64> = s.to_vec_i64();
                    let in_shape = x.shape().to_vec();
                    let mut target: Vec<usize> = Vec::with_capacity(raw.len());
                    let mut infer_idx: Option<usize> = None;
                    for (i, &d) in raw.iter().enumerate() {
                        if d == -1 {
                            if infer_idx.is_some() {
                                return Err(NnError::Invalid(format!(
                                    "{}: Reshape has more than one -1",
                                    ctx
                                )));
                            }
                            infer_idx = Some(i);
                            target.push(1);
                        } else if d == 0 && !allowzero {
                            if i >= in_shape.len() {
                                return Err(NnError::Invalid(format!(
                                    "{}: Reshape dim {} is 0 but input rank is {}",
                                    ctx,
                                    i,
                                    in_shape.len()
                                )));
                            }
                            target.push(in_shape[i]);
                        } else if d < 0 {
                            return Err(NnError::Invalid(format!(
                                "{}: Reshape dim {} is invalid",
                                ctx, d
                            )));
                        } else {
                            target.push(d as usize);
                        }
                    }
                    let known: usize = target.iter().product();
                    if let Some(ii) = infer_idx {
                        if known == 0 || x.numel() % known != 0 {
                            return Err(NnError::Shape(format!(
                                "{}: cannot infer Reshape dimension for {} elements and {:?}",
                                ctx,
                                x.numel(),
                                target
                            )));
                        }
                        target[ii] = x.numel() / known;
                    }
                    let prod: usize = target.iter().product();
                    if prod != x.numel() {
                        return Err(NnError::Shape(format!(
                            "{}: Reshape target {:?} has {} elements, input has {}",
                            ctx,
                            target,
                            prod,
                            x.numel()
                        )));
                    }
                    x.contiguous().reshape(&target)?
                }
                "Constant" => {
                    if let Some(t) = node.attr_tensor("value") {
                        t
                    } else if let Some(f) = node.attr_f("value_float") {
                        Tensor::scalar(f as f64, DType::F32)
                    } else if let Some(i) = node.attr_i("value_int") {
                        Tensor::scalar(i as f64, DType::I64)
                    } else if let Some(fl) = node.attrs.iter().find_map(|(k, v)| {
                        if k == "value_floats" {
                            match v {
                                OnnxAttr::Floats(x) => Some(x.clone()),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    }) {
                        Tensor::from_slice_f32(&[fl.len()], &fl)?
                    } else if let Some(il) = node.attrs.iter().find_map(|(k, v)| {
                        if k == "value_ints" {
                            match v {
                                OnnxAttr::Ints(x) => Some(x.clone()),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    }) {
                        let vals: Vec<i64> = il;
                        Tensor::from_slice_i64(&[vals.len()], &vals)?
                    } else {
                        return Err(NnError::Format(format!(
                            "{}: Constant has no supported value attribute",
                            ctx
                        )));
                    }
                }
                other => {
                    return Err(NnError::Format(format!(
                        "{}: operator '{}' is not implemented",
                        ctx, other
                    )))
                }
            };
            env.insert(node.outputs[0].clone(), out);
        }
        let mut results = Vec::with_capacity(self.outputs.len());
        for (name, _) in &self.outputs {
            let t = env.get(name).cloned().ok_or_else(|| {
                NnError::Invalid(format!("graph output '{}' was not computed", name))
            })?;
            results.push((name.clone(), t));
        }
        Ok(results)
    }
}
