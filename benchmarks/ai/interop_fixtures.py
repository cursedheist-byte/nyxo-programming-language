#!/usr/bin/env python3
"""Independently generate interoperability fixtures for NYXO's format readers.

Every fixture in `crates/nyx_nn/tests/fixtures/p4/` is produced here from the
public format specifications using only Python's standard library and NumPy –
no NYXO code and no third-party format packages (no `safetensors`, `onnx`,
`gguf`, `tokenizers` or `transformers` import is used):

* Safetensors: 8-byte little-endian header length, JSON header, 8-byte data
  alignment, F32/I64/F16/BOOL payloads.
* GGUF v3 (and one v2 file): magic, typed metadata KV pairs, GGML dimension
  order (fastest-varying first), alignment padding, F32/F16/Q8_0 payloads.
* ONNX: raw protobuf wire encoding of ModelProto / GraphProto / NodeProto /
  TensorProto / AttributeProto / ValueInfoProto with a Gemm+Relu+Gemm+Sigmoid
  MLP; the valid model is also loaded and executed with ONNX Runtime as a
  sanity check on the independent encoder.
* HF `tokenizer.json` (BPE subset) with a full GPT-2 byte-level base alphabet
  and 9 merges; expected encodings are produced by an independent BPE
  implementation of the documented merge rule.
* Hugging Face Llama-style `config.json` + `model.safetensors` directories for
  a tiny 2-layer Llama (RMSNorm, RoPE rotate_half, GQA, SwiGLU, tied
  embeddings) with expected logits and greedy tokens from an independent NumPy
  forward pass, plus F16-upcast, tied-mismatch, missing/unexpected/non-float
  tensor, sharded and malformed-config cases.

Output layout: `<out>/<format>/valid*`, `<out>/<format>/malformed/*` and an
`expected.json` per format consumed by `crates/nyx_nn/tests/p4_interop_test.rs`.
"""
import argparse
import json
import shutil
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "crates" / "nyx_nn" / "tests" / "fixtures" / "p4"


def write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ===========================================================================
# Safetensors
# ===========================================================================


def safetensors_bytes(entries, metadata=None, header_override=None):
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    data = bytearray()
    for name, dtype, shape, raw in entries:
        start = len(data)
        data += raw
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(data)]}
    hb = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - ((8 + len(hb)) % 8)) % 8
    hb += b" " * pad
    return struct.pack("<Q", len(hb)) + hb + bytes(data)


def raw_st(header_bytes: bytes, data: bytes, length_override=None) -> bytes:
    length = len(header_bytes) if length_override is None else length_override
    return struct.pack("<Q", length) + header_bytes + data


def gen_safetensors(root: Path) -> None:
    d = root / "safetensors"
    a = np.array([0.25, -1.5, 3.0, 1e-3, 7.5, -0.125], dtype="<f4")
    b = np.array([1, -2, 123456789], dtype="<i8")
    c = np.array([0.5, -1.25, 2.0, 0.0], dtype="<f2")
    entries = [
        ("a", "F32", [2, 3], a.tobytes()),
        ("b", "I64", [3], b.tobytes()),
        ("c", "F16", [4], c.tobytes()),
    ]
    valid = safetensors_bytes(
        entries, metadata={"format": "pt", "generator": "python-independent"}
    )
    write_bytes(d / "valid.safetensors", valid)

    m = d / "malformed"
    # Truncated payload: out-of-bounds data_offsets for the last tensor.
    write_bytes(m / "truncated.safetensors", valid[:-4])
    # Header length beyond the file.
    write_bytes(m / "header_too_long.safetensors", struct.pack("<Q", 4096) + b"{}")
    # Header length over the 100 MiB safety limit.
    write_bytes(
        m / "header_over_limit.safetensors",
        struct.pack("<Q", 200 * 1024 * 1024) + b"\x00" * 16,
    )
    # Header that is not valid JSON.
    hb = b"{not json"
    hb += b" " * ((8 - ((8 + len(hb)) % 8)) % 8)
    write_bytes(m / "bad_json.safetensors", raw_st(hb, b""))
    # Valid JSON but not an object.
    hb = b"[1,2,3]"
    hb += b" " * ((8 - ((8 + len(hb)) % 8)) % 8)
    write_bytes(m / "non_object_header.safetensors", raw_st(hb, b""))
    # Invalid UTF-8 header.
    hb = b"\xff\xfe"
    hb += b" " * ((8 - ((8 + len(hb)) % 8)) % 8)
    write_bytes(m / "invalid_utf8_header.safetensors", raw_st(hb, b""))
    # Unsupported dtype.
    hb = b'{"w":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,1]}}'
    hb += b" " * ((8 - ((8 + len(hb)) % 8)) % 8)
    write_bytes(m / "unsupported_dtype.safetensors", raw_st(hb, b"\x00"))
    # Declared shape does not match the byte length.
    hb = b'{"w":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}'
    hb += b" " * ((8 - ((8 + len(hb)) % 8)) % 8)
    write_bytes(m / "shape_byte_mismatch.safetensors", raw_st(hb, b"\x00" * 8))
    # Overlapping tensors.
    hb = (
        b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},'
        b'"b":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}'
    )
    hb += b" " * ((8 - ((8 + len(hb)) % 8)) % 8)
    write_bytes(m / "overlap.safetensors", raw_st(hb, b"\x00" * 8))
    # Reversed offsets.
    hb = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}'
    hb += b" " * ((8 - ((8 + len(hb)) % 8)) % 8)
    write_bytes(m / "reversed_offsets.safetensors", raw_st(hb, b"\x00" * 4))
    # Invalid BOOL byte (only 0/1 allowed).
    hb = b'{"w":{"dtype":"BOOL","shape":[1],"data_offsets":[0,1]}}'
    hb += b" " * ((8 - ((8 + len(hb)) % 8)) % 8)
    write_bytes(m / "invalid_bool.safetensors", raw_st(hb, b"\x02"))
    # __metadata__ must be an object of strings.
    hb = b'{"__metadata__":{"k":1}}'
    hb += b" " * ((8 - ((8 + len(hb)) % 8)) % 8)
    write_bytes(m / "metadata_non_string.safetensors", raw_st(hb, b""))

    write_json(
        d / "expected.json",
        {
            "source": "python stdlib struct/json (independent of NYXO)",
            "valid_file": "valid.safetensors",
            "metadata": {"format": "pt", "generator": "python-independent"},
            "tensors": {
                "a": {"dtype": "F32", "shape": [2, 3], "values": [float(x) for x in a]},
                "b": {"dtype": "I64", "shape": [3], "values": [int(x) for x in b]},
                "c": {"dtype": "F16", "shape": [4], "values": [float(x) for x in c]},
            },
            "malformed": [
                "truncated.safetensors",
                "header_too_long.safetensors",
                "header_over_limit.safetensors",
                "bad_json.safetensors",
                "non_object_header.safetensors",
                "invalid_utf8_header.safetensors",
                "unsupported_dtype.safetensors",
                "shape_byte_mismatch.safetensors",
                "overlap.safetensors",
                "reversed_offsets.safetensors",
                "invalid_bool.safetensors",
                "metadata_non_string.safetensors",
            ],
        },
    )


# ===========================================================================
# GGUF
# ===========================================================================

GGUF_TYPE = {
    "u8": 0,
    "i8": 1,
    "u16": 2,
    "i16": 3,
    "u32": 4,
    "i32": 5,
    "f32": 6,
    "bool": 7,
    "str": 8,
    "array": 9,
    "u64": 10,
    "i64": 11,
    "f64": 12,
}
GGUF_FMT = {
    "u8": "<B",
    "i8": "<b",
    "u16": "<H",
    "i16": "<h",
    "u32": "<I",
    "i32": "<i",
    "f32": "<f",
    "u64": "<Q",
    "i64": "<q",
    "f64": "<d",
}


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def gguf_value_bytes(ty: str, val) -> bytes:
    if ty == "str":
        return gguf_str(val)
    if ty == "bool":
        return struct.pack("<B", 1 if val else 0)
    if ty == "array":
        elem_ty, vals = val
        out = struct.pack("<IQ", GGUF_TYPE[elem_ty], len(vals))
        for v in vals:
            out += gguf_value_bytes(elem_ty, v)
        return out
    return struct.pack(GGUF_FMT[ty], val)


def gguf_bytes(kvs, tensors, version=3, align=32, magic=b"GGUF", explicit_data=None):
    """Serialize a GGUF file.

    kvs: list of dicts {key|raw_key, ty (str or int), val, raw_body?}
    tensors: list of dicts {name, ne (GGML dims, fastest-varying first),
             type_id, payload, offset (optional)}
    """
    if explicit_data is None:
        cur = 0
        offsets = []
        data = bytearray()
        for t in tensors:
            off = t.get("offset", align_up(cur, align))
            if "offset" in t and t["offset"] != cur:
                # caller-driven layout: append payload at requested position
                need = t["offset"] + len(t["payload"])
                if len(data) < need:
                    data.extend(b"\x00" * (need - len(data)))
                data[t["offset"] : t["offset"] + len(t["payload"])] = t["payload"]
                cur = need
            else:
                if len(data) < off:
                    data.extend(b"\x00" * (off - len(data)))
                data[off : off + len(t["payload"])] = t["payload"]
                cur = off + len(t["payload"])
            offsets.append(off)
        data = bytes(data)
    else:
        offsets = [t["offset"] for t in tensors]
        data = explicit_data

    def header(offs):
        h = bytearray(magic)
        h += struct.pack("<IQQ", version, len(tensors), len(kvs))
        for kv in kvs:
            if "raw_key" in kv:
                h += struct.pack("<Q", len(kv["raw_key"])) + kv["raw_key"]
            else:
                h += gguf_str(kv["key"])
            ty = kv["ty"]
            ty_id = GGUF_TYPE[ty] if isinstance(ty, str) else ty
            h += struct.pack("<I", ty_id)
            if "raw_body" in kv:
                h += kv["raw_body"]
            else:
                h += gguf_value_bytes(ty, kv["val"])
        for t, off in zip(tensors, offs):
            h += gguf_str(t["name"])
            h += struct.pack("<I", len(t["ne"]))
            for d in t["ne"]:
                h += struct.pack("<Q", d)
            h += struct.pack("<IQ", t["type_id"], off)
        return bytes(h)

    hb = header(offsets)
    pad = align_up(len(hb), align) - len(hb)
    return hb + b"\x00" * pad + data


def gen_gguf(root: Path) -> None:
    d = root / "gguf"
    w_vals = [0.25, -1.5, 3.0, 1e-3, 7.5, -0.125]
    w_payload = np.array(w_vals, dtype="<f4").tobytes()
    h_vals = [0.5, -1.25, 2.0, 0.0]
    h_payload = np.array(h_vals, dtype="<f2").tobytes()
    q_scale = 0.03125  # 2^-5, exactly representable in F16
    q_ints = list(range(-16, 16))
    q_payload = struct.pack("<e", q_scale) + bytes((q & 0xFF) for q in q_ints)
    q_vals = [q * q_scale for q in q_ints]

    kvs = [
        {"key": "general.architecture", "ty": "str", "val": "llama"},
        {"key": "test.u32", "ty": "u32", "val": 4000000000},
        {"key": "test.i32", "ty": "i32", "val": -99999},
        {"key": "test.f32", "ty": "f32", "val": 0.25},
        {"key": "test.bool", "ty": "bool", "val": True},
        {"key": "test.str", "ty": "str", "val": "héllo ✓ 世界"},
        {"key": "test.u64", "ty": "u64", "val": 18446744073709551615},
        {"key": "test.i64", "ty": "i64", "val": -9223372036854775808},
        {"key": "test.f64", "ty": "f64", "val": -1.5e300},
        {"key": "test.arr_u32", "ty": "array", "val": ("u32", [1, 2, 3])},
        {"key": "test.arr_str", "ty": "array", "val": ("str", ["a", "b"])},
    ]
    tensors = [
        {"name": "w", "ne": [3, 2], "type_id": 0, "payload": w_payload},
        {"name": "h", "ne": [4], "type_id": 1, "payload": h_payload},
        {"name": "q", "ne": [32], "type_id": 8, "payload": q_payload},
    ]
    valid = gguf_bytes(kvs, tensors, version=3)
    write_bytes(d / "valid.gguf", valid)

    # GGUF v2 with a single F32 tensor.
    v2 = gguf_bytes(
        [{"key": "general.architecture", "ty": "str", "val": "test"}],
        [{"name": "x", "ne": [2], "type_id": 0, "payload": np.array([1.5, -2.25], dtype="<f4").tobytes()}],
        version=2,
    )
    write_bytes(d / "v2.gguf", v2)

    # Custom alignment 64: two tensors, second at offset 64.
    a64 = gguf_bytes(
        [{"key": "general.alignment", "ty": "u32", "val": 64}],
        [
            {"name": "first", "ne": [2], "type_id": 0, "payload": np.array([1234.5, -77.25], dtype="<f4").tobytes()},
            {"name": "second", "ne": [1], "type_id": 0, "payload": np.array([7.25], dtype="<f4").tobytes()},
        ],
        align=64,
    )
    write_bytes(d / "align64.gguf", a64)

    m = d / "malformed"
    # Wrong magic.
    write_bytes(m / "bad_magic.gguf", gguf_bytes([], [], magic=b"GGML"))
    # Unsupported version.
    write_bytes(m / "bad_version.gguf", gguf_bytes([], [], version=4))
    # Truncated payload (cut into the last Q8_0 block).
    write_bytes(m / "truncated_payload.gguf", valid[:-4])
    # Unsupported quantised type Q4_0 (2) with 18 bytes (one Q4_0 block of 32).
    write_bytes(
        m / "unsupported_q4.gguf",
        gguf_bytes([], [{"name": "x", "ne": [32], "type_id": 2, "payload": b"\x00" * 18}]),
    )
    # Q8_0 element count not divisible by 32.
    write_bytes(
        m / "bad_q8_blocks.gguf",
        gguf_bytes([], [{"name": "x", "ne": [16], "type_id": 8, "payload": b"\x00" * 34}]),
    )
    # Invalid alignment metadata (must be a power of two >= 2 and <= ...).
    write_bytes(
        m / "bad_alignment.gguf",
        gguf_bytes(
            [{"key": "general.alignment", "ty": "u32", "val": 3}],
            [{"name": "x", "ne": [1], "type_id": 0, "payload": np.array([1.0], dtype="<f4").tobytes()}],
        ),
    )
    # Duplicate tensor names.
    write_bytes(
        m / "dup_tensor.gguf",
        gguf_bytes(
            [],
            [
                {"name": "x", "ne": [1], "type_id": 0, "payload": np.array([1.0], dtype="<f4").tobytes()},
                {"name": "x", "ne": [1], "type_id": 0, "payload": np.array([2.0], dtype="<f4").tobytes()},
            ],
        ),
    )
    # Overlapping tensor offsets.
    write_bytes(
        m / "overlap.gguf",
        gguf_bytes(
            [],
            [
                {"name": "a", "ne": [2], "type_id": 0, "offset": 0, "payload": b"\x00" * 8},
                {"name": "b", "ne": [2], "type_id": 0, "offset": 0, "payload": b"\x00" * 8},
            ],
        ),
    )
    # Unaligned second tensor offset (alignment 32, offset 4).
    write_bytes(
        m / "unaligned_offset.gguf",
        gguf_bytes(
            [],
            [
                {"name": "a", "ne": [1], "type_id": 0, "offset": 0, "payload": b"\x00" * 4},
                {"name": "b", "ne": [1], "type_id": 0, "offset": 4, "payload": b"\x00" * 4},
            ],
        ),
    )
    # Unknown metadata value type.
    write_bytes(
        m / "unknown_meta_type.gguf",
        gguf_bytes(
            [{"key": "a", "ty": 77, "raw_body": b""}],
            [{"name": "x", "ne": [1], "type_id": 0, "payload": b"\x00" * 4}],
        ),
    )
    # Invalid bool metadata byte.
    write_bytes(
        m / "bad_meta_bool.gguf",
        gguf_bytes(
            [{"key": "a", "ty": 7, "raw_body": b"\x02"}],
            [{"name": "x", "ne": [1], "type_id": 0, "payload": b"\x00" * 4}],
        ),
    )
    # Invalid UTF-8 string metadata.
    write_bytes(
        m / "bad_meta_utf8.gguf",
        gguf_bytes(
            [{"key": "a", "ty": 8, "raw_body": struct.pack("<Q", 1) + b"\xff"}],
            [{"name": "x", "ne": [1], "type_id": 0, "payload": b"\x00" * 4}],
        ),
    )
    # Duplicate metadata key.
    write_bytes(
        m / "dup_meta_key.gguf",
        gguf_bytes(
            [
                {"key": "a", "ty": "f32", "val": 0.0},
                {"key": "a", "ty": "f32", "val": 1.0},
            ],
            [{"name": "x", "ne": [1], "type_id": 0, "payload": b"\x00" * 4}],
        ),
    )
    # Zero dimensions for a tensor.
    write_bytes(
        m / "zero_dims.gguf",
        gguf_bytes([], [{"name": "x", "ne": [], "type_id": 0, "payload": b"\x00" * 4}]),
    )

    write_json(
        d / "expected.json",
        {
            "source": "python stdlib struct (independent of NYXO)",
            "valid_file": "valid.gguf",
            "metadata": {
                "general.architecture": {"type": "str", "value": "llama"},
                "test.u32": {"type": "u32", "value": 4000000000},
                "test.i32": {"type": "i32", "value": -99999},
                "test.f32": {"type": "f32", "value": 0.25},
                "test.bool": {"type": "bool", "value": True},
                "test.str": {"type": "str", "value": "héllo ✓ 世界"},
                # 64-bit extremes are stored as decimal strings so JSON number
                # precision cannot alter the expected value.
                "test.u64": {"type": "u64", "value": "18446744073709551615"},
                "test.i64": {"type": "i64", "value": "-9223372036854775808"},
                "test.f64": {"type": "f64", "value": -1.5e300},
                "test.arr_u32": {"type": "array", "value": [1, 2, 3]},
                "test.arr_str": {"type": "array", "value": ["a", "b"]},
            },
            "tensors": {
                "w": {
                    "dtype": "F32",
                    "shape": [2, 3],
                    "values": [float(np.float32(v)) for v in w_vals],
                },
                "h": {"dtype": "F32", "shape": [4], "values": h_vals},
                "q": {"dtype": "F32", "shape": [32], "values": q_vals},
            },
            "v2_file": "v2.gguf",
            "v2_tensor": {"name": "x", "shape": [2], "values": [1.5, -2.25]},
            "align64_file": "align64.gguf",
            "align64": {
                "first": [1234.5, -77.25],
                "second": [7.25],
                "alignment": 64,
            },
            "malformed": [
                "bad_magic.gguf",
                "bad_version.gguf",
                "truncated_payload.gguf",
                "unsupported_q4.gguf",
                "bad_q8_blocks.gguf",
                "bad_alignment.gguf",
                "dup_tensor.gguf",
                "overlap.gguf",
                "unaligned_offset.gguf",
                "unknown_meta_type.gguf",
                "bad_meta_bool.gguf",
                "bad_meta_utf8.gguf",
                "dup_meta_key.gguf",
                "zero_dims.gguf",
            ],
        },
    )


# ===========================================================================
# ONNX (raw protobuf wire encoding, no onnx package)
# ===========================================================================


def pb_varint(v: int) -> bytes:
    if v < 0:
        v &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def pb_tag(field: int, wire: int) -> bytes:
    return pb_varint((field << 3) | wire)


def f_varint(field: int, v: int) -> bytes:
    return pb_tag(field, 0) + pb_varint(v)


def f_bytes(field: int, b: bytes) -> bytes:
    return pb_tag(field, 2) + pb_varint(len(b)) + b


def f_str(field: int, s: str) -> bytes:
    return f_bytes(field, s.encode("utf-8"))


def f_f32(field: int, x: float) -> bytes:
    return pb_tag(field, 5) + struct.pack("<f", x)


def onnx_tensor(name: str, arr: np.ndarray, elem_type: int = 1, raw_override=None) -> bytes:
    raw = None
    if raw_override is None:
        raw = np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
    else:
        raw = raw_override
    out = b""
    for d in arr.shape:
        out += f_varint(1, int(d))
    out += f_varint(2, elem_type)
    out += f_str(8, name)
    if raw:
        out += f_bytes(9, raw)
    return out


def onnx_value_info(name: str, dims, elem_type: int = 1) -> bytes:
    shape = b""
    for d in dims:
        if d is None:
            shape += f_bytes(1, f_str(2, "batch"))
        else:
            shape += f_bytes(1, f_varint(1, int(d)))
    tensor_type = f_varint(1, elem_type) + f_bytes(2, shape)
    return f_str(1, name) + f_bytes(2, f_bytes(1, tensor_type))


def onnx_attr_int(name: str, v: int) -> bytes:
    return f_str(1, name) + f_varint(3, v) + f_varint(20, 2)


def onnx_attr_float(name: str, v: float) -> bytes:
    return f_str(1, name) + f_f32(2, v) + f_varint(20, 1)


def onnx_attr_ints(name: str, vals) -> bytes:
    return f_str(1, name) + f_bytes(7, b"".join(pb_varint(v) for v in vals)) + f_varint(20, 7)


def onnx_attr_tensor(name: str, tensor_bytes: bytes) -> bytes:
    return f_str(1, name) + f_bytes(5, tensor_bytes) + f_varint(20, 4)


def onnx_node(op: str, name: str, inputs, outputs, attrs=()) -> bytes:
    out = b""
    for i in inputs:
        out += f_str(1, i)
    for o in outputs:
        out += f_str(2, o)
    out += f_str(3, name) + f_str(4, op)
    for a in attrs:
        out += f_bytes(5, a)
    return out


def onnx_graph(name, nodes, initializers=(), inputs=(), outputs=()) -> bytes:
    out = b""
    for n in nodes:
        out += f_bytes(1, n)
    out += f_str(2, name)
    for init in initializers:
        out += f_bytes(5, init)
    for vi in inputs:
        out += f_bytes(11, vi)
    for vo in outputs:
        out += f_bytes(12, vo)
    return out


def onnx_model(graph, opset=17, ir_version=7, producer="python-independent") -> bytes:
    out = f_varint(1, ir_version)
    out += f_str(2, producer)
    out += f_str(3, "fixture")
    out += f_bytes(7, graph)
    out += f_bytes(8, f_varint(2, opset))
    return out


def gen_onnx(root: Path) -> None:
    d = root / "onnx"
    w1 = np.array(
        [[0.2, -0.1, 0.3], [0.4, 0.5, -0.2], [-0.3, 0.2, 0.1], [0.6, -0.4, 0.25]],
        dtype="<f4",
    )
    b1 = np.array([0.1, -0.2, 0.05, 0.3], dtype="<f4")
    w2 = np.array([[0.5, -0.25, 0.75, 0.1], [-0.6, 0.3, 0.2, -0.15]], dtype="<f4")
    b2 = np.array([0.05, -0.1], dtype="<f4")
    x = np.array([[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]], dtype="<f4")

    inits = [
        onnx_tensor("w1", w1),
        onnx_tensor("b1", b1),
        onnx_tensor("w2", w2),
        onnx_tensor("b2", b2),
    ]
    nodes = [
        onnx_node("Gemm", "gemm1", ["x", "w1", "b1"], ["h1"], [onnx_attr_int("transB", 1)]),
        onnx_node("Relu", "relu", ["h1"], ["h2"]),
        onnx_node("Gemm", "gemm2", ["h2", "w2", "b2"], ["y_lin"], [onnx_attr_int("transB", 1)]),
        onnx_node("Sigmoid", "sigmoid", ["y_lin"], ["y"]),
    ]
    graph = onnx_graph(
        "python_mlp",
        nodes,
        inits,
        [onnx_value_info("x", [None, 3])],
        [onnx_value_info("y", [2, 2])],
    )
    valid = onnx_model(graph, opset=17, ir_version=7)
    write_bytes(d / "valid_mlp.onnx", valid)

    # Independent reference in float64 using the exact f32 initializer values.
    xd = x.astype(np.float64)
    h1 = xd @ w1.astype(np.float64).T + b1.astype(np.float64)
    h2 = np.maximum(h1, 0.0)
    y_lin = h2 @ w2.astype(np.float64).T + b2.astype(np.float64)
    y = 1.0 / (1.0 + np.exp(-y_lin))

    # Sanity check the independent protobuf encoder with ONNX Runtime.
    ort_check = {"available": False}
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(valid, providers=["CPUExecutionProvider"])
        got = np.asarray(sess.run(["y"], {"x": x})[0], dtype=np.float64)
        ort_check = {
            "available": True,
            "onnxruntime_version": ort.__version__,
            "max_abs_diff_vs_reference": float(np.max(np.abs(got - y))),
        }
    except Exception as e:  # pragma: no cover - optional sanity check
        ort_check = {"available": False, "error": str(e)}

    # Malformed cases.
    m = d / "malformed"

    def save_bad(name, data):
        write_bytes(m / name, data)

    # Unsupported operator (Conv).
    save_bad(
        "unsupported_op.onnx",
        onnx_model(
            onnx_graph(
                "bad_op",
                [onnx_node("Conv", "conv", ["x"], ["y"])],
                [],
                [onnx_value_info("x", [2, 3])],
                [onnx_value_info("y", [2, 3])],
            )
        ),
    )
    # Unsupported opset (22) and IR version (11).
    save_bad("unsupported_opset.onnx", onnx_model(graph, opset=22, ir_version=7))
    save_bad("unsupported_ir.onnx", onnx_model(graph, opset=17, ir_version=11))
    # Truncated file.
    save_bad("truncated.onnx", valid[: len(valid) // 2])
    # Node input not defined.
    g_missing = onnx_graph(
        "missing_input",
        [onnx_node("Relu", "relu", ["nope"], ["y"])],
        [],
        [onnx_value_info("x", [2, 3])],
        [onnx_value_info("y", [2, 3])],
    )
    save_bad("missing_input.onnx", onnx_model(g_missing))
    # Initializer raw_data too short for its declared shape.
    bad_init = onnx_tensor(
        "w1", np.zeros((4, 3), dtype="<f4"), raw_override=np.zeros(11, dtype="<f4").tobytes()
    )
    g_badlen = onnx_graph(
        "bad_raw_len",
        [onnx_node("Gemm", "gemm1", ["x", "w1"], ["y"], [onnx_attr_int("transB", 1)])],
        [bad_init],
        [onnx_value_info("x", [2, 3])],
        [onnx_value_info("y", [2, 4])],
    )
    save_bad("bad_raw_len.onnx", onnx_model(g_badlen))
    # Unsupported node attribute name.
    g_badattr = onnx_graph(
        "bad_attr",
        [
            onnx_node(
                "Gemm",
                "gemm1",
                ["x", "w1"],
                ["y"],
                [onnx_attr_int("transB", 1), onnx_attr_int("bogus", 1)],
            )
        ],
        [onnx_tensor("w1", w1)],
        [onnx_value_info("x", [2, 3])],
        [onnx_value_info("y", [2, 4])],
    )
    save_bad("unsupported_attr.onnx", onnx_model(g_badattr))
    # Model without a graph field.
    save_bad("no_graph.onnx", f_varint(1, 7) + f_bytes(8, f_varint(2, 17)))
    # Unsupported tensor element type (FLOAT8E4M3FN = 17).
    f8_init = onnx_tensor("w", np.zeros((2,), dtype="<f4"), elem_type=17, raw_override=b"\x00\x00")
    g_bad_elem = onnx_graph(
        "bad_elem",
        [onnx_node("Relu", "relu", ["x"], ["y"])],
        [f8_init],
        [onnx_value_info("x", [2])],
        [onnx_value_info("y", [2])],
    )
    save_bad("unsupported_elem_type.onnx", onnx_model(g_bad_elem))
    # Output produced twice.
    g_dup_out = onnx_graph(
        "dup_out",
        [
            onnx_node("Relu", "r1", ["x"], ["y"]),
            onnx_node("Sigmoid", "r2", ["x"], ["y"]),
        ],
        [],
        [onnx_value_info("x", [2])],
        [onnx_value_info("y", [2])],
    )
    save_bad("duplicate_output.onnx", onnx_model(g_dup_out))
    # Graph output not produced by any node.
    g_no_prod = onnx_graph(
        "no_prod",
        [onnx_node("Relu", "r1", ["x"], ["h"])],
        [],
        [onnx_value_info("x", [2])],
        [onnx_value_info("y", [2])],
    )
    save_bad("output_not_produced.onnx", onnx_model(g_no_prod))

    write_json(
        d / "expected.json",
        {
            "source": "python stdlib raw protobuf wire encoding (independent of NYXO and onnx package)",
            "valid_file": "valid_mlp.onnx",
            "input_name": "x",
            "input_shape": [2, 3],
            "input": x.astype(float).tolist(),
            "output_name": "y",
            "output_shape": [2, 2],
            "expected_output": y.astype(np.float32).astype(float).tolist(),
            "ort_sanity": ort_check,
            "expected_producer": "python-independent",
            "expected_opset": 17,
            "expected_ir_version": 7,
            "expected_nodes": ["Gemm", "Relu", "Gemm", "Sigmoid"],
            "malformed": [
                "unsupported_op.onnx",
                "unsupported_opset.onnx",
                "unsupported_ir.onnx",
                "truncated.onnx",
                "missing_input.onnx",
                "bad_raw_len.onnx",
                "unsupported_attr.onnx",
                "no_graph.onnx",
                "unsupported_elem_type.onnx",
                "duplicate_output.onnx",
                "output_not_produced.onnx",
            ],
        },
    )


# ===========================================================================
# Tokenizer JSON (HF BPE subset)
# ===========================================================================


def gpt2_bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1))
    bs += list(range(0xA1, 0xAD))
    bs += list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = gpt2_bytes_to_unicode()


def tok_pretokenize(text: str):
    chars = list(text)
    n = len(chars)
    pieces = []
    i = 0
    while i < n:
        if chars[i] == "'" and i + 1 < n:
            rest = "".join(chars[i + 1 : min(n, i + 4)]).lower()
            matched = 0
            for suf in ["re", "ve", "ll", "s", "t", "m", "d"]:
                if rest.startswith(suf):
                    matched = len(suf)
                    break
            if matched:
                end = i + 1 + matched
                pieces.append("".join(chars[i:end]))
                i = end
                continue
        j = i
        if chars[j] == " ":
            j += 1
        if j < n and not chars[j].isspace():
            start = i

            def is_punct(c):
                return (not c.isalnum()) and (not c.isspace()) and c != "'"

            if chars[j].isalpha():
                j += 1
                while j < n and chars[j].isalpha():
                    j += 1
            elif chars[j].isdigit():
                j += 1
                while j < n and chars[j].isdigit():
                    j += 1
            else:
                j += 1
                while j < n and is_punct(chars[j]):
                    j += 1
            pieces.append("".join(chars[start:j]))
            i = j
        else:
            start = i
            while i < n and chars[i].isspace():
                i += 1
            pieces.append("".join(chars[start:i]))
    return pieces


def bpe_merge(symbols, merges):
    ranks = {tuple(m.split(" ")): i for i, m in enumerate(merges)}
    syms = list(symbols)
    while len(syms) >= 2:
        best = None
        for i in range(len(syms) - 1):
            r = ranks.get((syms[i], syms[i + 1]))
            if r is not None and (best is None or r < best[1]):
                best = (i, r)
        if best is None:
            break
        i = best[0]
        syms[i : i + 2] = [syms[i] + syms[i + 1]]
    return syms


def tok_encode_plain(text, vocab, merges):
    out = []
    for piece in tok_pretokenize(text):
        syms = [B2U[b] for b in piece.encode("utf-8")]
        for s in bpe_merge(syms, merges):
            if s in vocab:
                out.append(vocab[s])
            else:
                for ch in s:
                    out.append(vocab[ch])
    return out


def tok_encode(text, vocab, merges, specials):
    # specials: list of (content, id), longest-first preference.
    specials = sorted(specials, key=lambda x: -len(x[0]))
    out = []
    pos = 0
    while pos < len(text):
        best = None
        for content, sid in specials:
            rel = text.find(content, pos)
            if rel >= 0:
                at = rel
                if best is None or at < best[0] or (at == best[0] and len(content) > len(best[1][0])):
                    best = (at, (content, sid))
        if best is None:
            out.extend(tok_encode_plain(text[pos:], vocab, merges))
            pos = len(text)
        else:
            at, (content, sid) = best
            if at > pos:
                out.extend(tok_encode_plain(text[pos:at], vocab, merges))
            out.append(sid)
            pos = at + len(content)
    return out


def tok_decode(ids, vocab_list, special_ids):
    inv = {v: k for k, v in B2U.items()}
    out = []
    pending = bytearray()

    def flush():
        if pending:
            out.append(pending.decode("utf-8", errors="replace"))
            pending.clear()

    for i in ids:
        tok = vocab_list[i]
        if i in special_ids:
            flush()
            out.append(tok)
            continue
        if all(c in inv for c in tok):
            pending.extend(inv[c] for c in tok)
        else:
            flush()
            out.append(tok)
    flush()
    return "".join(out)


def gen_tokenizer(root: Path) -> None:
    d = root / "tokenizer"
    merges = [
        "h e",
        "l l",
        "he ll",
        "hell o",
        "Ġ w",
        "o r",
        "Ġw or",
        "l d",
        "Ġwor ld",
    ]
    vocab = {}
    vocab_list = []
    for b in range(256):
        t = B2U[b]
        vocab[t] = len(vocab_list)
        vocab_list.append(t)
    for m in merges:
        a, b = m.split(" ")
        t = a + b
        assert t not in vocab
        vocab[t] = len(vocab_list)
        vocab_list.append(t)
    eos = len(vocab_list)
    vocab["<|endoftext|>"] = eos
    vocab_list.append("<|endoftext|>")

    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": eos,
                "content": "<|endoftext|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
        },
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
            "unk_token": None,
            "byte_fallback": False,
        },
    }
    write_json(d / "valid.json", tok_json)

    cases = ["hello world", " hello world", "hello<|endoftext|> world", "world!", "hell", "hello"]
    specials = [("<|endoftext|>", eos)]
    expected_cases = []
    for text in cases:
        ids = tok_encode(text, vocab, merges, specials)
        expected_cases.append(
            {
                "text": text,
                "ids": ids,
                "decoded": tok_decode(ids, vocab_list, {eos}),
            }
        )

    m = d / "malformed"

    def variant(name, mutate):
        obj = json.loads(json.dumps(tok_json))
        mutate(obj)
        write_json(m / name, obj)

    variant("unsupported_model_type.json", lambda o: o["model"].__setitem__("type", "WordPiece"))
    variant("bad_version.json", lambda o: o.__setitem__("version", "2.0"))
    variant("non_null_normalizer.json", lambda o: o.__setitem__("normalizer", {"type": "NFKC"}))
    variant("non_null_post_processor.json", lambda o: o.__setitem__("post_processor", {"type": "ByteLevel"}))
    variant(
        "unsupported_pretokenizer.json",
        lambda o: o.__setitem__("pre_tokenizer", {"type": "Metaspace"}),
    )
    variant("byte_fallback.json", lambda o: o["model"].__setitem__("byte_fallback", True))

    def non_contiguous(o):
        v = o["model"]["vocab"]
        # Remove id 5 ("%") -> ids are no longer contiguous 0..N-1.
        del v[B2U[5]]

    variant("non_contiguous_ids.json", non_contiguous)

    def dup_id(o):
        # swap two ids -> duplicate id and a gap
        v = o["model"]["vocab"]
        v["A"], v["B"] = v["A"], v["A"]

    variant("duplicate_ids.json", dup_id)
    variant("missing_model.json", lambda o: o.pop("model"))
    variant("missing_version.json", lambda o: o.pop("version"))
    variant(
        "bad_merge.json",
        lambda o: o["model"].__setitem__("merges", ["h e", "a b c", "l l"]),
    )
    variant("non_string_merge.json", lambda o: o["model"].__setitem__("merges", [123]))

    def added_out_of_range(o):
        o["added_tokens"][0]["id"] = 99999

    variant("added_out_of_range.json", added_out_of_range)

    def added_mismatch(o):
        o["added_tokens"][0]["content"] = "<|im_end|>"

    variant("added_mismatch.json", added_mismatch)
    write_bytes(m / "invalid_json.json", b'{"version": "1.0", ')

    # Expected vocab order (id -> token), used by the Rust test to verify
    # id_to_token round-trips.
    write_json(
        d / "expected.json",
        {
            "source": "python independent BPE implementation over the documented merge rule; GPT-2 byte table",
            "valid_file": "valid.json",
            "vocab_size": len(vocab_list),
            "eos_token_id": eos,
            "bos_token_id": None,
            "pad_token_id": None,
            "token_ids": {
                "hello": vocab["hello"],
                "Ġworld": vocab["Ġworld"],
                "Ġ": vocab["Ġ"],
                "hell": vocab["hell"],
            },
            "split_hello_world": tok_pretokenize("hello world"),
            "cases": expected_cases,
            "malformed": [
                "unsupported_model_type.json",
                "bad_version.json",
                "non_null_normalizer.json",
                "non_null_post_processor.json",
                "unsupported_pretokenizer.json",
                "byte_fallback.json",
                "non_contiguous_ids.json",
                "duplicate_ids.json",
                "missing_model.json",
                "missing_version.json",
                "bad_merge.json",
                "non_string_merge.json",
                "added_out_of_range.json",
                "added_mismatch.json",
                "invalid_json.json",
            ],
        },
    )


# ===========================================================================
# Hugging Face config + tiny Llama checkpoint and NumPy reference forward
# ===========================================================================


def hf_config():
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 32,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "tie_word_embeddings": True,
        "attention_bias": False,
        "mlp_bias": False,
        "torch_dtype": "float32",
        "use_cache": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "initializer_range": 0.02,
    }


def hf_weights(seed=20261228):
    rng = np.random.default_rng(seed)
    V, H, I, L = 64, 32, 48, 2
    KV = 2
    kv_dim = KV * (H // 4)
    w = {}

    def lin(name, out_f, in_f, scale=0.12):
        w[name] = (rng.standard_normal((out_f, in_f)) * scale).astype(np.float32)

    def norm(name):
        w[name] = (1.0 + 0.05 * rng.standard_normal((H,))).astype(np.float32)

    lin("model.embed_tokens.weight", V, H, 0.15)
    for i in range(L):
        p = f"model.layers.{i}."
        lin(p + "self_attn.q_proj.weight", H, H)
        lin(p + "self_attn.k_proj.weight", kv_dim, H)
        lin(p + "self_attn.v_proj.weight", kv_dim, H)
        lin(p + "self_attn.o_proj.weight", H, H)
        norm(p + "input_layernorm.weight")
        norm(p + "post_attention_layernorm.weight")
        lin(p + "mlp.gate_proj.weight", I, H)
        lin(p + "mlp.up_proj.weight", I, H)
        lin(p + "mlp.down_proj.weight", H, I)
    norm("model.norm.weight")
    return w


def hf_forward(ids, cfg, w):
    """Independent float32 NumPy forward for the Llama-style tiny model."""
    f32 = np.float32
    ids = np.asarray(ids, dtype=np.int64)
    T = len(ids)
    H = cfg["hidden_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = H // nh
    eps = f32(cfg["rms_norm_eps"])
    theta = cfg["rope_theta"]
    half = hd // 2

    def rms(x, g):
        ms = np.mean((x.astype(f32) ** 2).astype(f32), axis=-1, keepdims=True, dtype=f32)
        inv = f32(1.0) / np.sqrt((ms + eps).astype(f32)).astype(f32)
        return ((x * inv).astype(f32) * g.astype(f32)).astype(f32)

    inv_freq = np.array([theta ** (-(2.0 * j) / hd) for j in range(half)], dtype=np.float64)
    ang = np.arange(T, dtype=np.float64)[:, None] * inv_freq[None, :]
    cos = np.cos(ang).astype(f32)
    sin = np.sin(ang).astype(f32)
    cos_full = np.concatenate([cos, cos], axis=-1)[:, None, :]  # [T,1,D]
    sin_full = np.concatenate([sin, sin], axis=-1)[:, None, :]

    def rope(v):
        # v: [T, heads, hd]
        x1 = v[..., :half]
        x2 = v[..., half:]
        rot = np.concatenate([-x2, x1], axis=-1)
        return (v * cos_full + rot * sin_full).astype(f32)

    def softmax(x):
        m = np.max(x, axis=-1, keepdims=True)
        e = np.exp((x - m).astype(f32)).astype(f32)
        return (e / np.sum(e, axis=-1, keepdims=True, dtype=f32)).astype(f32)

    def linear(x, weight):
        return (x.astype(f32) @ weight.T.astype(f32)).astype(f32)

    rep = nh // nkv
    mask = np.triu(np.full((T, T), -1e9, dtype=f32), k=1)
    x = w["model.embed_tokens.weight"][ids].astype(f32)
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        h = rms(x, w[p + "input_layernorm.weight"])
        q = linear(h, w[p + "self_attn.q_proj.weight"]).reshape(T, nh, hd)
        k = linear(h, w[p + "self_attn.k_proj.weight"]).reshape(T, nkv, hd)
        v = linear(h, w[p + "self_attn.v_proj.weight"]).reshape(T, nkv, hd)
        q = rope(q)
        k = rope(k)
        k = np.repeat(k, rep, axis=1)
        v = np.repeat(v, rep, axis=1)
        qh = q.transpose(1, 0, 2)  # [nh, T, hd]
        kh = k.transpose(1, 0, 2)
        vh = v.transpose(1, 0, 2)
        scores = (qh @ kh.transpose(0, 2, 1)).astype(f32) * f32(1.0 / np.sqrt(hd))
        scores = (scores + mask[None, :, :]).astype(f32)
        probs = softmax(scores)
        ctx = (probs @ vh).astype(f32)  # [nh, T, hd]
        ctx = ctx.transpose(1, 0, 2).reshape(T, H)
        x = (x + linear(ctx, w[p + "self_attn.o_proj.weight"])).astype(f32)
        h2 = rms(x, w[p + "post_attention_layernorm.weight"])
        gate = linear(h2, w[p + "mlp.gate_proj.weight"])
        up = linear(h2, w[p + "mlp.up_proj.weight"])
        silu = (gate / (f32(1.0) + np.exp(-gate).astype(f32))).astype(f32)
        down = linear((silu * up).astype(f32), w[p + "mlp.down_proj.weight"])
        x = (x + down).astype(f32)
    hf = rms(x, w["model.norm.weight"])
    logits = linear(hf, w["model.embed_tokens.weight"])  # tied lm_head
    return logits.astype(f32)


def write_hf_dir(path: Path, cfg, w, dtype="<f4", include_lm_head=True, mutate=None):
    path.mkdir(parents=True, exist_ok=True)
    tensors = dict(w)
    if include_lm_head:
        tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"].astype(np.float32)
    if mutate is not None:
        tensors = mutate(dict(tensors))
    entries = []
    for name in sorted(tensors):
        arr = np.asarray(tensors[name])
        if arr.dtype.kind in "iu":
            # Non-floating tensors are kept as-is (I64) to test rejection.
            arr = arr.astype("<i8")
            dt = "I64"
        else:
            arr = arr.astype(dtype)
            dt = "F32" if dtype == "<f4" else "F16"
        entries.append((name, dt, list(arr.shape), arr.tobytes()))
    write_bytes(path / "model.safetensors", safetensors_bytes(entries))
    write_json(path / "config.json", cfg)


def gen_hf(root: Path) -> None:
    d = root / "hf"
    cfg = hf_config()
    w = hf_weights()
    write_hf_dir(d / "valid_dir", cfg, w)

    cfg16 = dict(cfg)
    cfg16["torch_dtype"] = "float16"
    w16 = {k: v.astype(np.float16) for k, v in w.items()}
    write_hf_dir(d / "valid_f16_dir", cfg16, w16, dtype="<f2")

    # Expected logits: reference is computed from the F32 weights.
    prompt = [1, 5, 17, 42]
    full_ids = [1, 5, 17, 42, 63, 0, 3, 9]
    logits_full = hf_forward(full_ids, cfg, w)
    logits_prompt = hf_forward(prompt, cfg, w)

    # Greedy generation reference via full recomputation: 6 new tokens.
    greedy = []
    seq = list(prompt)
    for _ in range(6):
        lg = hf_forward(seq, cfg, w)
        nxt = int(np.argmax(lg[-1]))
        greedy.append(nxt)
        seq.append(nxt)
    logits_after_greedy = hf_forward(seq, cfg, w)
    # F16-upcast checkpoint reference: weights are the F16-rounded values.
    w16_f32 = {k: v.astype(np.float32) for k, v in w16.items()}
    logits_f16 = hf_forward(full_ids, cfg, w16_f32)

    write_json(
        d / "valid_config.json",
        cfg,
    )
    # Minimal config: exercise documented defaults (num_kv_heads=heads,
    # eps=1e-5, rope_theta=10000, tie_word_embeddings=false, no torch_dtype).
    minimal = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "max_position_embeddings": 64,
    }
    write_json(d / "minimal_config.json", minimal)
    mistral = dict(cfg)
    mistral["architectures"] = ["MistralForCausalLM"]
    mistral["model_type"] = "mistral"
    mistral["sliding_window"] = None
    mistral["use_sliding_window"] = False
    write_json(d / "mistral_config.json", mistral)
    # Unknown extra keys are ignored; explicit head_dim equal to hidden/heads
    # is accepted.
    extra = dict(cfg)
    extra["head_dim"] = 8
    extra["some_custom_key"] = {"nested": [1, 2, 3]}
    write_json(d / "extra_keys_config.json", extra)

    # Malformed configs: name -> (mutation, expected error substring).
    malformed = {}

    def add_cfg(name, mutate, err):
        c = json.loads(json.dumps(cfg))
        mutate(c)
        write_json(d / "malformed" / name, c)
        malformed[name] = err

    add_cfg("unsupported_arch.json", lambda c: c.__setitem__("architectures", ["GPT2LMHeadModel"]), "unsupported HF architectures")
    add_cfg("unsupported_model_type.json", lambda c: c.__setitem__("model_type", "gpt2"), "unsupported HF model_type")
    add_cfg("rope_scaling.json", lambda c: c.__setitem__("rope_scaling", {"type": "linear", "factor": 2.0}), "rope_scaling")
    add_cfg("sliding_window.json", lambda c: c.__setitem__("sliding_window", 4096), "sliding_window")
    add_cfg("use_sliding_window.json", lambda c: c.__setitem__("use_sliding_window", True), "use_sliding_window")
    add_cfg("moe.json", lambda c: c.__setitem__("num_local_experts", 8), "MoE")
    add_cfg("gelu_activation.json", lambda c: c.__setitem__("hidden_act", "gelu"), "hidden_act")
    add_cfg(
        "mixed_bias.json",
        lambda c: (c.__setitem__("attention_bias", True), c.__setitem__("mlp_bias", False)),
        "mixed bias",
    )
    add_cfg("head_dim_mismatch.json", lambda c: c.__setitem__("head_dim", 7), "head_dim")
    add_cfg("torch_dtype_int8.json", lambda c: c.__setitem__("torch_dtype", "int8"), "torch_dtype")
    add_cfg("negative_hidden.json", lambda c: c.__setitem__("hidden_size", -32), "hidden_size")
    add_cfg("missing_vocab.json", lambda c: c.pop("vocab_size"), "vocab_size")
    add_cfg("missing_architectures.json", lambda c: c.pop("architectures"), "architectures")
    add_cfg("bad_kv_heads.json", lambda c: c.__setitem__("num_key_value_heads", 3), "num_kv_heads")
    add_cfg("heads_not_dividing.json", lambda c: c.__setitem__("num_attention_heads", 5), "not divisible")
    add_cfg("zero_layers.json", lambda c: c.__setitem__("num_hidden_layers", 0), "num_hidden_layers")
    add_cfg("quantization_config.json", lambda c: c.__setitem__("quantization_config", {"bits": 4}), "quantization_config")
    # Root that is not a JSON object (handled separately in the Rust test).
    write_json(d / "malformed" / "non_object_root.json", [1, 2, 3])

    # Checkpoint-level malformed directories.
    # 1. Tied lm_head differs from embedding.
    def tied_mismatch(t):
        t["lm_head.weight"] = (t["lm_head.weight"] + 0.01).astype(np.float32)
        return t

    write_hf_dir(d / "tied_mismatch_dir", cfg, w, mutate=tied_mismatch)

    # 2. Missing tensor (down_proj of layer 1).
    def drop_missing(t):
        t.pop("model.layers.1.mlp.down_proj.weight")
        return t

    write_hf_dir(d / "missing_tensor_dir", cfg, w, mutate=drop_missing)

    # 3. Unexpected extra tensor.
    def add_extra(t):
        t["model.layers.0.extra.weight"] = np.zeros((1,), dtype=np.float32)
        return t

    write_hf_dir(d / "unexpected_tensor_dir", cfg, w, mutate=add_extra)

    # 4. Non-floating tensor where a weight is expected.
    def non_float(t):
        t["model.layers.0.input_layernorm.weight"] = np.arange(32, dtype=np.int64)
        return t

    write_hf_dir(d / "non_float_dir", cfg, w, mutate=non_float)

    # 5. Sharded checkpoint index without a merged model.safetensors.
    sh = d / "sharded_dir"
    sh.mkdir(parents=True, exist_ok=True)
    write_json(sh / "config.json", cfg)
    write_json(
        sh / "model.safetensors.index.json",
        {"metadata": {"total_size": 0}, "weight_map": {"model.embed_tokens.weight": "model-00001-of-00002.safetensors"}},
    )

    # 6. Tied checkpoint that omits lm_head.weight entirely is accepted.
    write_hf_dir(d / "valid_no_lm_head_dir", cfg, w, include_lm_head=False)

    write_json(
        d / "expected.json",
        {
            "source": "python NumPy float32 independent Llama-style forward (RMSNorm, rotate_half RoPE, GQA, SwiGLU, tied head)",
            "valid_config": "valid_config.json",
            "valid_dir": "valid_dir",
            "valid_f16_dir": "valid_f16_dir",
            "valid_no_lm_head_dir": "valid_no_lm_head_dir",
            "minimal_config": {
                "file": "minimal_config.json",
                "parsed": {
                    "vocab_size": 64,
                    "hidden_size": 32,
                    "intermediate_size": 48,
                    "num_layers": 2,
                    "num_heads": 4,
                    "num_kv_heads": 4,
                    "max_seq_len": 64,
                    "rope_theta": 10000.0,
                    "rms_norm": True,
                    "use_rope": True,
                    "tie_embeddings": False,
                    "dropout": 0.0,
                    "eps": 1e-5,
                    "bias": False,
                    "activation": "silu",
                    "dtype": "F32",
                },
            },
            "mistral_config_file": "mistral_config.json",
            "extra_keys_config_file": "extra_keys_config.json",
            "valid_config_parsed": {
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 48,
                "num_layers": 2,
                "num_heads": 4,
                "num_kv_heads": 2,
                "max_seq_len": 32,
                "rope_theta": 10000.0,
                "rms_norm": True,
                "use_rope": True,
                "tie_embeddings": True,
                "dropout": 0.0,
                "eps": 1e-5,
                "bias": False,
                "activation": "silu",
                "dtype": "F32",
            },
            "forward": {
                "prompt_ids": prompt,
                "full_ids": full_ids,
                "full_logits_shape": list(logits_full.shape),
                "full_logits": logits_full.astype(float).flatten().tolist(),
                "prompt_logits": logits_prompt.astype(float).flatten().tolist(),
                "prompt_last_argmax": int(np.argmax(logits_prompt[-1])),
                "greedy_new_tokens": greedy,
                "logits_after_greedy_shape": list(logits_after_greedy.shape),
                "logits_after_greedy_last": logits_after_greedy[-1].astype(float).tolist(),
                "atol": 3e-4,
                "rtol": 2e-3,
            },
            "forward_f16": {
                "full_ids": full_ids,
                "full_logits_shape": list(logits_f16.shape),
                "full_logits": logits_f16.astype(float).flatten().tolist(),
            },
            "malformed_configs": malformed,
            "non_object_root_error": "must be a JSON object",
            "malformed_dirs": {
                "tied_mismatch_dir": "differing from model.embed_tokens.weight",
                "missing_tensor_dir": "missing tensor",
                "unexpected_tensor_dir": "unexpected tensor",
                "non_float_dir": "non-floating tensor",
                "sharded_dir": "sharded HF checkpoints",
            },
        },
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    gen_safetensors(out)
    gen_gguf(out)
    gen_onnx(out)
    gen_tokenizer(out)
    gen_hf(out)
    # Summary.
    files = sorted(p for p in out.rglob("*") if p.is_file())
    print(f"wrote {len(files)} fixture files under {out}")
    onnx_expected = json.loads((out / "onnx" / "expected.json").read_text(encoding="utf-8"))
    print("onnxruntime sanity:", json.dumps(onnx_expected["ort_sanity"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
