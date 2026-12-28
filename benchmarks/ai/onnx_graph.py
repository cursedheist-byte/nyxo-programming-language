#!/usr/bin/env python3
"""Independent ONNX graph encoder + ONNX Runtime reference for the benchmark
CausalLM checkpoint exported by NYXO (`nyx_ai_bench --export-model DIR`).

Neither PyTorch, `transformers` nor the `onnx` Python package is installed in
the offline benchmark environment, so this module:

1. reads `config.json` + `model.safetensors` (Safetensors format) directly,
2. serialises a standard ONNX protobuf (IR version 7, opset 17) with the full
   decoder-only transformer graph (token embedding, RoPE, grouped-query causal
   attention with dynamic KV-cache inputs/outputs, RMSNorm, erf-GELU MLP, tied
   LM head) using hand-written protobuf wire encoding, and
3. loads the resulting bytes into ONNX Runtime (CPUExecutionProvider) to act
   as the external model-inference reference for `python_baseline.py`.

The graph is dynamic in batch and sequence length and accepts `past_len` plus
per-layer `past_k_i` / `past_v_i` inputs, so prefill, single-token decode with
KV cache and greedy generation all run through the same exported model.
"""

import json
import struct
from pathlib import Path

import numpy as np

F32 = np.float32
FLOAT = 1
INT64 = 7

# ---------------------------------------------------------------------------
# Minimal protobuf wire encoding (ONNX is a protobuf schema)
# ---------------------------------------------------------------------------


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


def onnx_tensor(name: str, arr: np.ndarray, elem_type: int = FLOAT) -> bytes:
    arr = np.ascontiguousarray(arr)
    if elem_type == FLOAT:
        raw = arr.astype("<f4").tobytes()
    elif elem_type == INT64:
        raw = arr.astype("<i8").tobytes()
    else:
        raw = arr.tobytes()
    out = b""
    for d in arr.shape:
        out += f_varint(1, int(d))
    out += f_varint(2, elem_type)
    out += f_str(8, name)
    if raw:
        out += f_bytes(9, raw)
    return out


def onnx_value_info(name: str, dims, elem_type: int = FLOAT) -> bytes:
    shape = b""
    for d in dims:
        if isinstance(d, str):
            # Dimension(dim_param=d)
            shape += f_bytes(1, f_str(2, d))
        else:
            shape += f_bytes(1, f_varint(1, int(d)))
    tensor_type = f_varint(1, elem_type) + f_bytes(2, shape)
    return f_str(1, name) + f_bytes(2, f_bytes(1, tensor_type))


def onnx_value_info_unknown_rank(name: str, elem_type: int = FLOAT) -> bytes:
    tensor_type = f_varint(1, elem_type)
    return f_str(1, name) + f_bytes(2, f_bytes(1, tensor_type))


def onnx_attr_int(name: str, v: int) -> bytes:
    return f_str(1, name) + f_varint(3, v) + f_varint(20, 2)


def onnx_attr_float(name: str, v: float) -> bytes:
    return f_str(1, name) + f_f32(2, v) + f_varint(20, 1)


def onnx_attr_ints(name: str, vals) -> bytes:
    # AttributeProto.ints is field 8 (field 7 is `floats`).
    return f_str(1, name) + f_bytes(8, b"".join(pb_varint(int(v)) for v in vals)) + f_varint(20, 7)


def onnx_attr_str(name: str, s: str) -> bytes:
    return f_str(1, name) + f_str(4, s) + f_varint(20, 3)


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


def onnx_model(graph, opset=17, ir_version=7, producer="nyxo-benchmark-python-onnx-graph") -> bytes:
    out = f_varint(1, ir_version)
    out += f_str(2, producer)
    out += f_str(3, "nyxo benchmark causal lm reference")
    out += f_bytes(7, graph)
    out += f_bytes(8, f_varint(2, opset))
    return out


# ---------------------------------------------------------------------------
# Safetensors loader (independent of the NYXO Rust loader)
# ---------------------------------------------------------------------------


_SAFETENSORS_DTYPE = {
    "F32": "<f4",
    "F16": "<f2",
    "F64": "<f8",
    "I64": "<i8",
    "I32": "<i4",
    "U8": "|u1",
}


def load_safetensors(path: Path) -> dict:
    blob = Path(path).read_bytes()
    if len(blob) < 8:
        raise ValueError("safetensors file too short")
    header_len = struct.unpack("<Q", blob[:8])[0]
    if 8 + header_len > len(blob):
        raise ValueError("safetensors header length exceeds file size")
    header = json.loads(blob[8 : 8 + header_len].decode("utf-8"))
    data = memoryview(blob)[8 + header_len :]
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype = _SAFETENSORS_DTYPE[meta["dtype"]]
        shape = [int(d) for d in meta["shape"]]
        start, end = meta["data_offsets"]
        expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
        if end - start != expected or end > len(data):
            raise ValueError("safetensors tensor %s has invalid data_offsets" % name)
        arr = np.frombuffer(data[start:end], dtype=dtype).reshape(shape).copy()
        out[name] = arr
    return out


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


class _Builder:
    def __init__(self):
        self.nodes = []
        self.inits = []
        self._n = 0
        self._consts = {}
        self._shapes = {}

    def init(self, name: str, arr: np.ndarray, elem_type: int = FLOAT) -> str:
        if name not in self._consts:
            self.inits.append(onnx_tensor(name, arr, elem_type))
            self._consts[name] = (arr.shape, elem_type)
        return name

    def scalar_f32(self, name: str, value: float) -> str:
        return self.init(name, np.array(value, dtype=np.float32), FLOAT)

    def scalar_i64(self, name: str, value: int) -> str:
        return self.init(name, np.array(value, dtype=np.int64), INT64)

    def vec_i64(self, name: str, values) -> str:
        return self.init(name, np.array(list(values), dtype=np.int64), INT64)

    def op(self, op_type: str, inputs, attrs=(), prefix=None, outputs=None) -> str:
        self._n += 1
        prefix = prefix or op_type.lower()
        if outputs is None:
            outputs = ["%s_%d" % (prefix, self._n)]
        self.nodes.append(
            onnx_node(op_type, "%s/node%d" % (prefix, self._n), inputs, outputs, attrs)
        )
        return outputs[0] if len(outputs) == 1 else outputs

    # ---- shape helpers ----------------------------------------------------
    def shape_parts(self, spec) -> str:
        """Build a 1-D int64 shape tensor from a tuple of ints / 'B' / 'S'."""
        if spec in self._shapes:
            return self._shapes[spec]
        vecs = []
        for item in spec:
            if isinstance(item, int):
                vecs.append(self.vec_i64("shape_i_%d" % item, [item]))
            elif item == "B":
                vecs.append(self.unsq(self.batch, [0], "shape_B"))
            elif item == "S":
                vecs.append(self.unsq(self.seq, [0], "shape_S"))
            else:
                raise ValueError(item)
        if len(vecs) == 1:
            name = vecs[0]
        else:
            name = self.op("Concat", vecs, [onnx_attr_int("axis", 0)], prefix="shape_cat")
        self._shapes[spec] = name
        return name

    def unsq(self, x: str, axes, prefix="unsqueeze") -> str:
        key = "unsq_%s" % ("_".join(str(a) for a in axes),)
        ax = self.vec_i64(key, axes)
        return self.op("Unsqueeze", [x, ax], prefix=prefix)

    def reshape(self, x: str, spec, prefix="reshape") -> str:
        return self.op("Reshape", [x, self.shape_parts(tuple(spec))], prefix=prefix)

    def slice_last(self, x: str, start: int, end: int, prefix="slice") -> str:
        return self.op(
            "Slice",
            [
                x,
                self.vec_i64("slice_start_%d" % start, [start]),
                self.vec_i64("slice_end_%d" % end, [end]),
                self.vec_i64("slice_axis3", [3]),
            ],
            prefix=prefix,
        )

    def rmsnorm(self, x: str, weight: str, eps_name: str, prefix: str) -> str:
        sq = self.op("Mul", [x, x], prefix=prefix + ".sq")
        mean = self.op(
            "ReduceMean",
            [sq],
            [onnx_attr_ints("axes", [-1]), onnx_attr_int("keepdims", 1)],
            prefix=prefix + ".mean",
        )
        var_eps = self.op("Add", [mean, eps_name], prefix=prefix + ".addeps")
        denom = self.op("Sqrt", [var_eps], prefix=prefix + ".sqrt")
        normed = self.op("Div", [x, denom], prefix=prefix + ".div")
        return self.op("Mul", [normed, weight], prefix=prefix + ".scale")

    def linear_heads(self, x: str, w_t: str, n_heads: int, head_dim: int, prefix: str) -> str:
        y = self.op("MatMul", [x, w_t], prefix=prefix + ".matmul")
        y = self.reshape(y, ("B", "S", n_heads, head_dim), prefix=prefix + ".reshape")
        return self.op("Transpose", [y], [onnx_attr_ints("perm", [0, 2, 1, 3])], prefix=prefix + ".transpose")

    def rope(self, t: str, cos_name: str, sin_name: str, half: int, dim: int, prefix: str) -> str:
        x1 = self.slice_last(t, 0, half, prefix=prefix + ".x1")
        x2 = self.slice_last(t, half, dim, prefix=prefix + ".x2")
        neg = self.scalar_f32("c_neg_one", -1.0)
        neg_x2 = self.op("Mul", [x2, neg], prefix=prefix + ".negx2")
        rot = self.op("Concat", [neg_x2, x1], [onnx_attr_int("axis", 3)], prefix=prefix + ".rot")
        a = self.op("Mul", [t, cos_name], prefix=prefix + ".cos_mul")
        b = self.op("Mul", [rot, sin_name], prefix=prefix + ".sin_mul")
        return self.op("Add", [a, b], prefix=prefix + ".out")


def build_causal_lm_onnx(cfg: dict, weights: dict) -> bytes:
    """Serialise the CausalLM described by `cfg` / `weights` as an ONNX model.

    Linear weights are stored `[out, in]` (NYXO/HF convention) and transposed
    to `[in, out]` initializers for ONNX `MatMul`."""
    vocab = int(cfg["vocab_size"])
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_layers"])
    n_heads = int(cfg["num_heads"])
    n_kv = int(cfg["num_kv_heads"])
    head_dim = hidden // n_heads
    kv_dim = n_kv * head_dim
    half = head_dim // 2
    max_seq = int(cfg["max_seq_len"])
    theta = float(cfg["rope_theta"])
    eps = float(cfg["eps"])
    activation = cfg.get("activation", "gelu")
    assert cfg.get("rms_norm", True), "reference graph supports RMSNorm models only"
    assert activation == "gelu", "reference graph expects gelu activation"
    assert not cfg.get("bias", False), "reference graph expects bias-free linear layers"
    assert cfg.get("tie_embeddings", True), "reference graph expects tied embeddings"
    assert cfg.get("dtype", "float32") == "float32"
    assert cfg.get("dropout", 0.0) == 0.0
    rep = n_heads // n_kv

    b = _Builder()
    b.squeeze_ax0 = b.vec_i64("sq_ax0", [0])
    shape_ids = b.op("Shape", ["input_ids"], prefix="shape_ids")
    # Use 1-D indices + Squeeze rather than a 0-D Gather index initializer:
    # ONNX Runtime's shape inference keeps a length-1 rank for Gather with a
    # rank-0 initializer, which would make the dynamic Reshape shapes rank 2.
    batch_v = b.op("Gather", [shape_ids, b.vec_i64("gidx0", [0])], [onnx_attr_int("axis", 0)], prefix="batch_v")
    seq_v = b.op("Gather", [shape_ids, b.vec_i64("gidx1", [1])], [onnx_attr_int("axis", 0)], prefix="seq_v")
    b.batch = b.op("Squeeze", [batch_v, b.squeeze_ax0], prefix="batch")
    b.seq = b.op("Squeeze", [seq_v, b.squeeze_ax0], prefix="seq")
    one_i = b.scalar_i64("one_i64", 1)
    zero_i = b.scalar_i64("zero_i64", 0)
    total = b.op("Add", ["past_len", b.seq], prefix="total_len")  # scalar: past_len + seq
    # RoPE tables: inv_freq in f64, cos/sin cast to f32 like RopeCache::new.
    inv_freq = np.array([theta ** (-(2.0 * j) / head_dim) for j in range(half)], dtype=np.float64)
    pos = np.arange(max_seq, dtype=np.float64)[:, None] * inv_freq[None, :]
    rope_cos = b.init("rope_cos", np.cos(pos).astype(np.float32))
    rope_sin = b.init("rope_sin", np.sin(pos).astype(np.float32))
    # Positions of the new tokens [past_len, past_len + seq).
    pos_ids = b.op("Range", ["past_len", total, one_i], prefix="pos_ids")  # [S]
    cos_s = b.op("Gather", [rope_cos, pos_ids], [onnx_attr_int("axis", 0)], prefix="cos_s")  # [S, half]
    sin_s = b.op("Gather", [rope_sin, pos_ids], [onnx_attr_int("axis", 0)], prefix="sin_s")
    cos_full = b.op("Concat", [cos_s, cos_s], [onnx_attr_int("axis", 1)], prefix="cos_full")  # [S, D]
    sin_full = b.op("Concat", [sin_s, sin_s], [onnx_attr_int("axis", 1)], prefix="sin_full")
    cos_b = b.op("Unsqueeze", [cos_full, b.vec_i64("axes_01", [0, 1])], prefix="cos_b")  # [1,1,S,D]
    sin_b = b.op("Unsqueeze", [sin_full, b.vec_i64("axes_01b", [0, 1])], prefix="sin_b")

    # Constants.
    eps_c = b.scalar_f32("c_eps", eps)
    scale_c = b.scalar_f32("c_attn_scale", float(1.0 / np.sqrt(float(head_dim))))
    inv_sqrt2 = b.scalar_f32("c_inv_sqrt2", float(np.float32(1.0) / np.sqrt(F32(2.0))))
    half_c = b.scalar_f32("c_half", 0.5)
    one_f = b.scalar_f32("c_one_f", 1.0)
    mask_scale = b.scalar_f32("c_mask_1e9", 1e9)
    dim_c = b.scalar_f32("c_head_dim", float(head_dim))

    emb = np.asarray(weights["token_emb.weight"], dtype=np.float32)  # [V, H]
    assert emb.shape == (vocab, hidden), emb.shape
    emb_t = b.init("W_token_emb_t", emb.T.copy())  # [H, V]
    token_emb = b.init("token_emb", emb)  # [V, H]

    def lin_t(name: str, w_key: str, rows: int, cols: int) -> str:
        w = np.asarray(weights[w_key], dtype=np.float32)
        assert w.shape == (rows, cols), (w_key, w.shape)
        return b.init(name, w.T.copy())  # [cols, rows]

    x = b.op("Gather", [token_emb, "input_ids"], [onnx_attr_int("axis", 0)], prefix="embed")  # [B,S,H]

    # Causal mask shared across layers: key_pos <= query_pos (broadcast [1,1,S,T]).
    qpos = pos_ids  # [S]
    kpos = b.op("Range", [zero_i, total, one_i], prefix="key_pos")  # [T]
    qpos2 = b.op("Unsqueeze", [qpos, b.vec_i64("mask_ax1", [1])], prefix="qpos2")  # [S,1]
    kpos2 = b.op("Unsqueeze", [kpos, b.vec_i64("mask_ax0", [0])], prefix="kpos2")  # [1,T]
    valid = b.op("LessOrEqual", [kpos2, qpos2], prefix="mask_le")  # [S,T] bool
    valid_f = b.op("Cast", [valid], [onnx_attr_int("to", FLOAT)], prefix="mask_cast")
    zero_minus = b.op("Sub", [valid_f, one_f], prefix="mask_sub")  # 0 allowed, -1 masked
    mask_2d = b.op("Mul", [zero_minus, mask_scale], prefix="mask_mul")  # 0 / -1e9
    mask_4d = b.op("Unsqueeze", [mask_2d, b.vec_i64("mask_ax01", [0, 1])], prefix="mask_4d")  # [1,1,S,T]

    # GQA head mapping: query head h reads KV head h // rep (contiguous blocks,
    # matching `hkv.unsqueeze(2).broadcast_to(...).reshape([b, H, s, d])`).
    kv_gather_idx = b.vec_i64("kv_head_map", [h // rep for h in range(n_heads)]) if rep > 1 else None

    for i in range(n_layers):
        pre = "blocks.%d" % i
        h = b.rmsnorm(x, b.init("W_%d_norm1" % i, np.asarray(weights[pre + ".norm1.weight"], dtype=np.float32)), eps_c, pre + ".norm1")
        q = b.linear_heads(h, lin_t("W_%d_q" % i, pre + ".attn.q_proj.weight", hidden, hidden), n_heads, head_dim, pre + ".q")
        k_new = b.linear_heads(h, lin_t("W_%d_k" % i, pre + ".attn.k_proj.weight", kv_dim, hidden), n_kv, head_dim, pre + ".k")
        v_new = b.linear_heads(h, lin_t("W_%d_v" % i, pre + ".attn.v_proj.weight", kv_dim, hidden), n_kv, head_dim, pre + ".v")
        q = b.rope(q, cos_b, sin_b, half, head_dim, pre + ".rope_q")
        k_new = b.rope(k_new, cos_b, sin_b, half, head_dim, pre + ".rope_k")
        k_all = b.op("Concat", ["past_k_%d" % i, k_new], [onnx_attr_int("axis", 2)], prefix=pre + ".k_all")
        v_all = b.op("Concat", ["past_v_%d" % i, v_new], [onnx_attr_int("axis", 2)], prefix=pre + ".v_all")
        # present_k_i / present_v_i are graph outputs (no copy needed).
        b.nodes.append(onnx_node("Identity", pre + ".identity_k", [k_all], ["present_k_%d" % i]))
        b.nodes.append(onnx_node("Identity", pre + ".identity_v", [v_all], ["present_v_%d" % i]))
        if rep > 1:
            k_exp = b.op("Gather", [k_all, kv_gather_idx], [onnx_attr_int("axis", 1)], prefix=pre + ".k_exp")
            v_exp = b.op("Gather", [v_all, kv_gather_idx], [onnx_attr_int("axis", 1)], prefix=pre + ".v_exp")
        else:
            k_exp, v_exp = k_all, v_all
        kt = b.op("Transpose", [k_exp], [onnx_attr_ints("perm", [0, 1, 3, 2])], prefix=pre + ".kt")
        scores = b.op("MatMul", [q, kt], prefix=pre + ".qk")
        scores = b.op("Mul", [scores, scale_c], prefix=pre + ".scale")
        scores = b.op("Add", [scores, mask_4d], prefix=pre + ".mask")
        probs = b.op("Softmax", [scores], [onnx_attr_int("axis", -1)], prefix=pre + ".softmax")
        ctx = b.op("MatMul", [probs, v_exp], prefix=pre + ".av")
        ctx = b.op("Transpose", [ctx], [onnx_attr_ints("perm", [0, 2, 1, 3])], prefix=pre + ".ctx_t")
        ctx = b.reshape(ctx, ("B", "S", hidden), prefix=pre + ".ctx")
        attn = b.op("MatMul", [ctx, lin_t("W_%d_o" % i, pre + ".attn.o_proj.weight", hidden, hidden)], prefix=pre + ".o")
        x1 = b.op("Add", [x, attn], prefix=pre + ".resid1")
        h2 = b.rmsnorm(x1, b.init("W_%d_norm2" % i, np.asarray(weights[pre + ".norm2.weight"], dtype=np.float32)), eps_c, pre + ".norm2")
        fc1 = b.op("MatMul", [h2, lin_t("W_%d_fc1" % i, pre + ".mlp.fc1.weight", inter, hidden)], prefix=pre + ".fc1")
        # GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))).
        scaled = b.op("Mul", [fc1, inv_sqrt2], prefix=pre + ".gelu.scale")
        erf = b.op("Erf", [scaled], prefix=pre + ".gelu.erf")
        one_plus = b.op("Add", [one_f, erf], prefix=pre + ".gelu.add")
        half_x = b.op("Mul", [half_c, fc1], prefix=pre + ".gelu.halfx")
        gelu = b.op("Mul", [half_x, one_plus], prefix=pre + ".gelu.out")
        fc2 = b.op("MatMul", [gelu, lin_t("W_%d_fc2" % i, pre + ".mlp.fc2.weight", hidden, inter)], prefix=pre + ".fc2")
        x = b.op("Add", [x1, fc2], prefix=pre + ".resid2")

    h_final = b.rmsnorm(x, b.init("W_norm_f", np.asarray(weights["norm_f.weight"], dtype=np.float32)), eps_c, "norm_f")
    logits = b.op("MatMul", [h_final, emb_t], prefix="lm_head", outputs=["logits"])  # [B,S,V]

    # Inputs / outputs.
    inputs = [
        onnx_value_info("input_ids", ["batch", "seq"], INT64),
        onnx_value_info("past_len", [], INT64),
    ]
    outputs = [onnx_value_info("logits", ["batch", "seq", vocab], FLOAT)]
    for i in range(n_layers):
        inputs.append(onnx_value_info("past_k_%d" % i, ["batch", n_kv, "past_seq", head_dim], FLOAT))
        inputs.append(onnx_value_info("past_v_%d" % i, ["batch", n_kv, "past_seq", head_dim], FLOAT))
        outputs.append(onnx_value_info("present_k_%d" % i, ["batch", n_kv, "total_seq", head_dim], FLOAT))
        outputs.append(onnx_value_info("present_v_%d" % i, ["batch", n_kv, "total_seq", head_dim], FLOAT))

    graph = onnx_graph("nyxo_causal_lm", b.nodes, b.inits, inputs, outputs)
    return onnx_model(graph)


def load_model_dir(model_dir) -> tuple:
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    weights = load_safetensors(model_dir / "model.safetensors")
    return cfg, weights


class OnnxCausalLM:
    """ONNX Runtime session wrapper exposing prefill / cached decode / greedy generate."""

    def __init__(self, model_dir, providers=("CPUExecutionProvider",), session_options=None, prebuilt=None):
        import onnxruntime as ort

        self.ort = ort
        self.cfg, self.weights = load_model_dir(model_dir)
        if prebuilt is not None:
            self.model_bytes = prebuilt
        else:
            self.model_bytes = build_causal_lm_onnx(self.cfg, self.weights)
        so = session_options or ort.SessionOptions()
        so.intra_op_num_threads = 0
        so.inter_op_num_threads = 0
        so.log_severity_level = 3
        self.session = ort.InferenceSession(self.model_bytes, sess_options=so, providers=list(providers))
        self.providers = self.session.get_providers()
        self.n_layers = int(self.cfg["num_layers"])
        self.n_kv = int(self.cfg["num_kv_heads"])
        self.head_dim = int(self.cfg["hidden_size"]) // int(self.cfg["num_heads"])
        self.vocab = int(self.cfg["vocab_size"])
        self.output_names = [o.name for o in self.session.get_outputs()]

    def empty_past(self, batch: int):
        arr = np.zeros((batch, self.n_kv, 0, self.head_dim), dtype=np.float32)
        return {i: (arr, arr) for i in range(self.n_layers)}

    def run(self, token_ids: np.ndarray, past=None, past_len: int = 0):
        """Run one graph invocation.

        `token_ids`: int64 [B, S].  `past`: dict layer -> (k [B,Hkv,P,D], v) or
        None for an empty cache.  Returns `(logits [B,S,V], new_past, present_list)`.
        """
        token_ids = np.ascontiguousarray(token_ids, dtype=np.int64)
        if token_ids.ndim != 2:
            raise ValueError("token_ids must be [B, S]")
        batch, seq = token_ids.shape
        total = past_len + seq
        if total > int(self.cfg["max_seq_len"]):
            raise ValueError("position %d + %d exceeds max_seq_len %d" % (past_len, seq, int(self.cfg["max_seq_len"])))
        feeds = {"input_ids": token_ids, "past_len": np.array(past_len, dtype=np.int64)}
        past = past or self.empty_past(batch)
        for i in range(self.n_layers):
            k, v = past[i]
            if k.shape[2] != past_len:
                raise ValueError("past_len %d != cached length %d" % (past_len, k.shape[2]))
            feeds["past_k_%d" % i] = k
            feeds["past_v_%d" % i] = v
        outs = self.session.run(None, feeds)
        by_name = dict(zip(self.output_names, outs))
        logits = by_name["logits"]
        new_past = {}
        present_list = []
        for i in range(self.n_layers):
            k = by_name["present_k_%d" % i]
            v = by_name["present_v_%d" % i]
            new_past[i] = (k, v)
            present_list.append((k, v))
        return logits, new_past, present_list

    def forward(self, token_ids: np.ndarray) -> np.ndarray:
        """Full forward over `[B, S]` tokens with an empty cache -> logits [B, S, V]."""
        logits, _, _ = self.run(token_ids, None, 0)
        return logits

    def prefill_last(self, token_ids_1d) -> tuple:
        """Prefill a 1-D prompt, returning `(last_logits [1,1,V], new_past, present_list)`."""
        ids = np.asarray(token_ids_1d, dtype=np.int64).reshape(1, -1)
        logits, new_past, present = self.run(ids, None, 0)
        return logits[:, -1:, :], new_past, present

    def decode_last(self, token_id: int, past: dict, past_len: int) -> tuple:
        """One cached decode step for a single token -> `(logits [1,1,V], new_past, present_list)`."""
        ids = np.array([[token_id]], dtype=np.int64)
        logits, new_past, present = self.run(ids, past, past_len)
        return logits[:, -1:, :], new_past, present

    def generate_greedy(self, prompt_ids, max_new_tokens: int):
        """Greedy decoding identical in control flow to NYXO's `generate`.

        Returns `(generated_ids, finish_reason)`.  Prefill picks the first token;
        each subsequent token is produced by a cached decode step of the token
        just emitted.  The final token is not fed back once `max_new_tokens` is
        reached, matching `nyx_nn::generate::generate`."""
        ids = [int(t) for t in prompt_ids]
        if not ids:
            raise ValueError("prompt must be non-empty")
        if max_new_tokens == 0:
            return [], "length"
        logits, past, _ = self.prefill_last(ids)
        past_len = len(ids)
        max_seq = int(self.cfg["max_seq_len"])
        generated = []
        finish = "length"
        while True:
            if len(generated) >= max_new_tokens:
                finish = "length"
                break
            nxt = int(np.argmax(logits[0, -1]))
            generated.append(nxt)
            if len(generated) >= max_new_tokens:
                finish = "length"
                break
            if past_len >= max_seq:
                finish = "context_full"
                break
            logits, past, _ = self.decode_last(nxt, past, past_len)
            past_len += 1
        return generated, finish


def prompt_byte_ids(text: str) -> list:
    """Byte-level tokenizer ids (each UTF-8 byte is one token id)."""
    return list(text.encode("utf-8"))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Self-check the independent ONNX CausalLM graph against NYXO fingerprints")
    ap.add_argument("--model-dir", default=str(Path(__file__).resolve().parent / "results" / "model_export"))
    ap.add_argument("--out", default=None, help="optionally write the ONNX model bytes here")
    args = ap.parse_args()
    model = OnnxCausalLM(args.model_dir)
    if args.out:
        Path(args.out).write_bytes(model.model_bytes)
    print("providers:", model.providers)
    print("model bytes:", len(model.model_bytes))
    print("outputs:", model.output_names)
    ids = np.array([[(b * 131 + t * 17 + 5) % model.vocab for t in range(32)] for b in range(1)], dtype=np.int64)
    logits = model.forward(ids)
    a = logits.astype(np.float64).ravel()
    print("forward b1x32 fingerprint:", {"numel": int(a.size), "first": float(a[0]), "sum": float(a.sum()), "abs_sum": float(np.abs(a).sum())})
