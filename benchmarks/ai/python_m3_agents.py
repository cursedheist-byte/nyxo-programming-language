#!/usr/bin/env python3
"""Independent Python/NumPy references for the 14 agent/retriever/ANN/SSE rows
that were NYXO-only in protocol 2.5.

None of LangGraph, LangChain, FAISS, hnswlib, or an OpenAI SSE client package is
installed in the offline benchmark environment.  These baselines are therefore
small, self-contained stdlib + NumPy implementations of the same deterministic
workloads (same inputs, same algorithmic contract where feasible):

* Tool registry / workflow / streaming / tool-batch: stdlib implementations
  of lookup, schema validation, policy checks, audit logging, threading and
  provider chunking.
* Retriever: FNV-1a/SplitMix64 signed hashing embedder + NumPy exact cosine.
* ANN search / persistence / mutations: NumPy **exact flat** cosine index and
  a JSON persistence format of its own.  This is NOT FAISS or hnswlib and it
  is not an HNSW graph; the algorithmic difference is disclosed in the
  protocol and report.  Top-1 ids/scores and exact recall therefore match the
  exact reference by construction.
* SSE decoder: stdlib incremental SSE parser + OpenAI chunk decoder with
  json.loads.
"""

import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import python_baseline as PB

F32 = np.float32
F64 = np.float64
MASK64 = (1 << 64) - 1


# ---------------------------------------------------------------------------
# Hashing embedder (mirrors crates/nyx_agents/src/embed.rs)
# ---------------------------------------------------------------------------

def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & MASK64
    return h


def mix64(z: int) -> int:
    z = (z + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def tokenize_words(text: str, lowercase: bool = True):
    # Rust uses char::is_alphanumeric; the benchmark corpora are ASCII.  str.isalnum
    # handles non-ASCII consistently enough for this reference.
    out = []
    cur = []
    for ch in text:
        if ch.isalnum():
            cur.append(ch.lower() if lowercase else ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


class HashingEmbedder:
    def __init__(self, dim=256, max_ngram=2, bigram_weight=0.5):
        self.dim = int(dim)
        self.max_ngram = int(max_ngram)
        self.bigram_weight = float(bigram_weight)

    def embed(self, text: str) -> np.ndarray:
        words = tokenize_words(text, True)
        acc = [0.0] * self.dim
        dim = self.dim
        for w in words:
            h = mix64(fnv1a_64(w.encode("utf-8")))
            acc[h % dim] += -1.0 if ((h >> 63) & 1) else 1.0
        if self.max_ngram >= 2:
            bw = self.bigram_weight
            for i in range(len(words) - 1):
                feat = words[i] + " " + words[i + 1]
                h = mix64(fnv1a_64(feat.encode("utf-8")))
                acc[h % dim] += (-bw if ((h >> 63) & 1) else bw)
        if self.max_ngram >= 3:
            w3 = self.bigram_weight * 0.5
            for i in range(len(words) - 2):
                feat = words[i] + " " + words[i + 1] + " " + words[i + 2]
                h = mix64(fnv1a_64(feat.encode("utf-8")))
                acc[h % dim] += (-w3 if ((h >> 63) & 1) else w3)
        norm = math.sqrt(sum(x * x for x in acc))
        if norm > 0.0:
            inv = 1.0 / norm
            acc = [x * inv for x in acc]
        return np.asarray(acc, dtype=F32)


# ---------------------------------------------------------------------------
# Chunker + retriever (mirrors crates/nyx_agents/src/chunk.rs / retriever.rs)
# ---------------------------------------------------------------------------

def chunk_words(text: str, max_words: int = 40, overlap_words: int = 8):
    words = text.split()
    out = []
    if not words:
        return out
    step = max_words - overlap_words
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        piece = " ".join(words[start:end]).strip()
        if piece:
            out.append(piece)
        if end == len(words):
            break
        start += step
    return out


class HashingRetriever:
    """Index chunks with HashingEmbedder, then exact cosine top-k via NumPy."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.keys = []
        self.chunks = {}      # key -> (doc_id, index, text, metadata)
        self.vectors = []     # list of f32 arrays collected while building

    def index_documents(self, docs, strategy_words):
        max_words, overlap = strategy_words
        for doc_id, text, metadata in docs:
            for idx, ctext in enumerate(chunk_words(text, max_words, overlap)):
                key = "%d:%s:%d" % (len(doc_id), doc_id, idx)
                if key in self.chunks:
                    raise ValueError("duplicate chunk key")
                self.chunks[key] = (doc_id, idx, ctext, dict(metadata))
                self.keys.append(key)
                self.vectors.append(self.embedder.embed(ctext))
        self.finalize()
        return len(self.keys)

    def finalize(self):
        self.V32 = np.stack(self.vectors, axis=0) if self.vectors else np.zeros((0, self.embedder.dim), dtype=F32)
        self.V64 = self.V32.astype(F64)
        self.norms = (self.V64 * self.V64).sum(axis=1)
        self.id_to_pos = {key: i for i, key in enumerate(self.keys)}

    def search(self, query: str, k: int = 5, filter_meta=None):
        q32 = self.embedder.embed(query)
        q64 = q32.astype(F64)
        qnorm = float(np.dot(q64, q64))
        dots = self.V64 @ q64
        if qnorm == 0.0:
            scores = np.zeros(len(self.keys), dtype=F32)
        else:
            t = dots / np.sqrt(qnorm * self.norms)
            scores = np.clip(t, -1.0, 1.0).astype(F32)
        if filter_meta is not None:
            allowed = [i for i, key in enumerate(self.keys)
                       if all(self.chunks[key][3].get(fk) == fv for fk, fv in filter_meta.items())]
            if not allowed:
                return []
            sub_scores = scores[np.asarray(allowed, dtype=np.int64)]
            if len(allowed) > k:
                cand = np.argpartition(-sub_scores, k - 1)[:k]
            else:
                cand = np.arange(len(allowed))
            cand_global = [allowed[int(i)] for i in cand]
        else:
            if len(scores) > k:
                cand_global = np.argpartition(-scores, k - 1)[:k].tolist()
            else:
                cand_global = list(range(len(scores)))
        cand_global.sort(key=lambda i: (-float(scores[i]), self.keys[i]))
        hits = []
        for i in cand_global[:k]:
            doc_id, idx, ctext, meta = self.chunks[self.keys[i]]
            hits.append({
                "id": self.keys[i],
                "score": float(scores[i]),
                "doc_id": doc_id,
                "chunk_index": idx,
                "text": ctext,
                "metadata": meta,
            })
        return hits

    def build_context(self, query: str, k: int, max_chars: int, filter_meta=None):
        hits = self.search(query, k, filter_meta)
        blocks = []
        sources = []
        used = 0
        truncated = False
        for hit in hits:
            marker = len(blocks) + 1
            block = "[%d] %s (chunk %d, score %.4f)\n%s" % (
                marker, hit["doc_id"], hit["chunk_index"], hit["score"], hit["text"])
            block_chars = len(block)
            added = block_chars + (0 if not blocks else 1)
            if used + added > max_chars:
                truncated = True
                break
            used += added
            blocks.append(block)
            sources.append({
                "marker": marker,
                "doc_id": hit["doc_id"],
                "chunk_index": hit["chunk_index"],
                "score": hit["score"],
            })
        return {"text": "\n".join(blocks), "sources": sources, "chars": used, "truncated": truncated}


def build_retriever_bench():
    embedder = HashingEmbedder(256)
    retriever = HashingRetriever(embedder)
    vocab = [
        "tensor", "kernel", "vector", "autograd", "transformer", "attention",
        "agent", "tool", "retrieval", "chunk", "memory", "workflow", "nyxo",
        "compiler", "graph", "fusion", "matrix", "softmax", "layernorm", "token",
    ]
    docs = []
    for d in range(96):
        parts = []
        for i in range(140):
            w = vocab[(d * 7 + i * 13 + (i * i) % 11) % len(vocab)]
            parts.append(w)
            parts.append(".\n\n" if i % 12 == 11 else " ")
        docs.append(("doc-%03d" % d, "".join(parts), {"group": d % 4}))
    indexed = retriever.index_documents(docs, (40, 8))
    return retriever, indexed


# ---------------------------------------------------------------------------
# Tool registry / workflow / agent runtime (stdlib references)
# ---------------------------------------------------------------------------

CAP_COMPUTE = "compute"


class ToolContext:
    __slots__ = ("allowed_capabilities",)

    def __init__(self, allowed=("compute",)):
        self.allowed_capabilities = allowed


class ToolRegistry:
    """Lookup + JSON-schema validation + policy + closure + audit log."""

    def __init__(self):
        self._tools = {}
        self._lock = threading.Lock()
        self.audit = []
        self._seq = 0

    def register(self, name, description, schema, capabilities, fn, policy=None):
        if name in self._tools:
            raise ValueError("tool %r already registered" % name)
        if policy is None:
            policy = {"enabled": True, "allowed_capabilities": ("compute",),
                      "requires_approval": False}
        props = schema.get("properties", {})
        required = tuple(schema.get("required", ()))
        self._tools[name] = {
            "name": name,
            "description": description,
            "properties": props,
            "required": required,
            "capabilities": tuple(capabilities),
            "fn": fn,
            "policy": policy,
        }

    @classmethod
    def with_compute_tools(cls):
        r = cls()

        def calculate(args):
            return float(args.get("expression", 0) if not isinstance(args.get("expression"), str) else 0.0)

        def json_query(args):
            return args.get("document")

        r.register(
            "calculate", "Evaluate a numeric expression",
            {"type": "object", "properties": {"expression": {"type": "number"}},
             "required": ["expression"]},
            (CAP_COMPUTE,), calculate)
        r.register(
            "json_query", "Query a JSON document by key",
            {"type": "object", "properties": {"document": {"type": "object"}, "key": {"type": "string"}},
             "required": ["document"]},
            (CAP_COMPUTE,), json_query)
        return r

    def clear_audit(self):
        with self._lock:
            self.audit.clear()

    def audit_entries(self):
        with self._lock:
            return len(self.audit)

    def _record(self, name, args, outcome):
        # Mirror the Rust audit entry's JSON-stringify/redact/truncate cost.
        try:
            arg_text = json.dumps(args, separators=(",", ":"))[:512]
        except Exception:
            arg_text = "{}"
        with self._lock:
            self._seq += 1
            self.audit.append((self._seq, name, arg_text, outcome))

    def execute(self, name, args, ctx=None):
        if ctx is None:
            ctx = ToolContext()
        tool = self._tools.get(name)
        if tool is None:
            self._record(name, args, "not_found")
            raise KeyError("tool not found: %s" % name)
        pol = tool["policy"]
        if not pol.get("enabled", True):
            self._record(name, args, "denied")
            raise PermissionError("tool disabled: %s" % name)
        for cap in tool["capabilities"]:
            if cap not in ctx.allowed_capabilities:
                self._record(name, args, "denied")
                raise PermissionError("capability denied: %s" % cap)
        props = tool["properties"]
        for req in tool["required"]:
            if req not in args or args[req] is None:
                self._record(name, args, "invalid_args")
                raise ValueError("'%s' is required" % req)
            typ = props.get(req, {}).get("type")
            val = args[req]
            if typ == "number" and (isinstance(val, bool) or not isinstance(val, (int, float))):
                self._record(name, args, "invalid_args")
                raise ValueError("'%s' must be a number" % req)
            if typ == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
                self._record(name, args, "invalid_args")
                raise ValueError("'%s' must be an integer" % req)
            if typ == "string" and not isinstance(val, str):
                self._record(name, args, "invalid_args")
                raise ValueError("'%s' must be a string" % req)
        try:
            out = tool["fn"](args)
        except Exception:
            self._record(name, args, "error")
            raise
        self._record(name, args, "ok")
        return out


def _add_tool_spec_parts():
    schema = {
        "type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        "required": ["a", "b"],
    }

    def add_fn(args):
        return float(args["a"] + args["b"])

    return schema, add_fn


def registry_with_add():
    schema, add_fn = _add_tool_spec_parts()
    reg = ToolRegistry.with_compute_tools()
    reg.register("add", "Add two numbers", schema, (CAP_COMPUTE,), add_fn)
    return reg


class MockProvider:
    """Deterministic offline provider: queued text or tool-call turns."""

    def __init__(self, model="mock-bench", delta_chars=0):
        self.model = model
        self.delta_chars = int(delta_chars)
        self.queue = []

    def with_delta_chars(self, n):
        self.delta_chars = int(n)
        return self

    def push_text(self, text):
        self.queue.append(("text", text))

    def push_tool_calls(self, calls):
        self.queue.append(("tool_calls", list(calls)))

    def next_turn(self):
        if not self.queue:
            raise RuntimeError("MockProvider queue is empty")
        return self.queue.pop(0)


class Agent:
    def __init__(self, name, provider, tools=None, max_parallel_tools=1,
                 max_steps=8, max_tool_calls=16):
        self.name = name
        self.provider = provider
        self.tools = tools
        self.max_parallel_tools = max(1, int(max_parallel_tools))
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls

    def run_streaming(self, user_input, on_event):
        kind, payload = self.provider.next_turn()
        if kind != "text":
            raise RuntimeError("streaming benchmark expects a text turn")
        piece_len = self.provider.delta_chars or len(payload)
        out = []
        for i in range(0, len(payload), piece_len):
            piece = payload[i:i + piece_len]
            out.append(piece)
            on_event(("text_delta", piece))
        return {"output": "".join(out)}

    def _exec_call(self, call):
        cid, name, args = call
        try:
            res = self.tools.execute(name, args, ToolContext())
            return {"id": cid, "name": name, "result": res, "error": None}
        except Exception as exc:  # pragma: no cover - benchmark tools succeed
            return {"id": cid, "name": name, "result": None, "error": str(exc)}

    def run(self, user_input):
        records = []
        steps = 0
        while steps < self.max_steps:
            steps += 1
            kind, payload = self.provider.next_turn()
            if kind == "text":
                return {"output": payload, "tool_calls": records, "steps": steps}
            calls = payload
            batch_size = self.max_parallel_tools
            if batch_size <= 1:
                for call in calls:
                    records.append(self._exec_call(call))
            else:
                with ThreadPoolExecutor(max_workers=batch_size) as pool:
                    for start in range(0, len(calls), batch_size):
                        batch = calls[start:start + batch_size]
                        futs = [pool.submit(self._exec_call, c) for c in batch]
                        records.extend(f.result() for f in futs)
        raise RuntimeError("agent exceeded max_steps")


# ---------------------------------------------------------------------------
# ANN references: exact flat NumPy cosine (NOT HNSW / NOT FAISS/hnswlib)
# ---------------------------------------------------------------------------

ANN_DIM = 128
ANN_VECTORS = 2048
ANN_CLUSTERS = 32
ANN_QUERIES = 32
ANN_K = 10
F32_MAX = float(np.finfo(F32).max)


def ann_dataset():
    centers = np.stack([PB.det_f32(100 + c, ANN_DIM, 1.0) for c in range(ANN_CLUSTERS)], axis=0)
    vectors = np.empty((ANN_VECTORS, ANN_DIM), dtype=F32)
    for i in range(ANN_VECTORS):
        noise = PB.det_f32(1000 + i, ANN_DIM, 0.25)
        vectors[i] = centers[i % ANN_CLUSTERS] + noise
    metas = [{"group": i % 8, "cluster": i % ANN_CLUSTERS} for i in range(ANN_VECTORS)]
    queries = np.empty((ANN_QUERIES, ANN_DIM), dtype=F32)
    for q in range(ANN_QUERIES):
        c = (q * 5 + 3) % ANN_CLUSTERS
        noise = PB.det_f32(5000 + q, ANN_DIM, 0.20)
        queries[q] = centers[c] + noise
    return vectors, queries, metas


def _topk_indices(scores: np.ndarray, ids, k: int):
    n = int(scores.shape[0])
    if n > k:
        cand = np.argpartition(-scores, k - 1)[:k].tolist()
    else:
        cand = list(range(n))
    cand.sort(key=lambda i: (-float(scores[i]), ids[i]))
    return cand[:k]


class NumpyExactAnn:
    """Exact flat cosine index with f32 vectors / f64 scoring.

    This class is deliberately a flat brute-force index: it is an independent
    external reference when FAISS/hnswlib are unavailable, not an HNSW graph.
    """

    def __init__(self, vectors, ids, metas):
        self.vectors = np.ascontiguousarray(vectors, dtype=F32)
        self.V64 = self.vectors.astype(F64)
        self.norms = (self.V64 * self.V64).sum(axis=1)
        self.ids = list(ids)
        self.metas = list(metas)
        self.n = len(self.ids)

    def search(self, q, k=ANN_K, filter_meta=None, precomputed=None):
        q64 = np.asarray(q, dtype=F32).astype(F64)
        qnorm = float(np.dot(q64, q64))
        if precomputed is not None:
            idx = precomputed
            dots = self.V64[idx] @ q64
            norms = self.norms[idx]
            ids = [self.ids[int(i)] for i in idx]
            metas = [self.metas[int(i)] for i in idx]
        else:
            idx = None
            dots = self.V64 @ q64
            norms = self.norms
            ids = self.ids
            metas = self.metas
        if qnorm == 0.0:
            scores = np.zeros(len(dots), dtype=F32)
        else:
            denom = np.sqrt(qnorm * norms)
            scores = np.clip(dots / denom, -1.0, 1.0).astype(F32)
        order = _topk_indices(scores, ids, k)
        return [(ids[i], float(scores[i]), metas[i]) for i in order]

    def search_batch(self, queries, k=ANN_K, filter_meta=None, precomputed=None):
        Q64 = np.asarray(queries, dtype=F32).astype(F64)
        qnorms = (Q64 * Q64).sum(axis=1)
        if precomputed is not None:
            idx = precomputed
            dots = Q64 @ self.V64[idx].T
            norms = self.norms[idx]
            ids = [self.ids[int(i)] for i in idx]
            metas = [self.metas[int(i)] for i in idx]
        else:
            dots = Q64 @ self.V64.T
            norms = self.norms
            ids = self.ids
            metas = self.metas
        denom = np.sqrt(qnorms[:, None] * norms[None, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = dots / denom
        raw = np.where(denom > 0.0, raw, 0.0)
        scores = np.clip(raw, -1.0, 1.0).astype(F32)
        n = scores.shape[1]
        if n > k:
            cand = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        else:
            cand = np.broadcast_to(np.arange(n), (scores.shape[0], n))
        out = []
        for r in range(scores.shape[0]):
            row = scores[r]
            order = cand[r].tolist()
            order.sort(key=lambda i: (-float(row[i]), ids[i]))
            out.append([(ids[i], float(row[i]), metas[i]) for i in order[:k]])
        return out


class DynamicFlatAnn:
    """Preallocated flat store with tombstone/accounting mirroring mutations."""

    def __init__(self, dim, capacity):
        self.dim = int(dim)
        self.capacity = int(capacity)
        self.vectors = np.empty((capacity, dim), dtype=F32)
        self.deleted = np.zeros(capacity, dtype=np.bool_)
        self.ids = [None] * capacity
        self.metas = [None] * capacity
        self.id_to_slot = {}
        self.node_count = 0
        self.active = 0

    def insert_new(self, id_, vec, meta):
        slot = self.node_count
        if slot >= self.capacity:
            raise RuntimeError("flat reference capacity exceeded")
        self.node_count += 1
        self.vectors[slot] = vec
        self.deleted[slot] = False
        self.ids[slot] = id_
        self.metas[slot] = meta
        self.id_to_slot[id_] = slot
        self.active += 1

    def remove(self, id_):
        slot = self.id_to_slot.pop(id_, None)
        if slot is None:
            return False
        if not self.deleted[slot]:
            self.deleted[slot] = True
            self.active -= 1
        return True

    def upsert(self, id_, vec, meta):
        existed = self.remove(id_)
        self.insert_new(id_, vec, meta)
        return existed

    def contains(self, id_):
        return id_ in self.id_to_slot

    def deleted_count(self):
        return self.node_count - self.active

    def search(self, q, k=ANN_K):
        slots = np.flatnonzero(~self.deleted[:self.node_count])
        Q64 = np.asarray(q, dtype=F32).astype(F64)
        qnorm = float(np.dot(Q64, Q64))
        V64 = self.vectors[slots].astype(F64)
        norms = (V64 * V64).sum(axis=1)
        dots = V64 @ Q64
        if qnorm == 0.0:
            scores = np.zeros(len(slots), dtype=F32)
        else:
            scores = np.clip(dots / np.sqrt(qnorm * norms), -1.0, 1.0).astype(F32)
        ids = [self.ids[int(s)] for s in slots]
        order = _topk_indices(scores, ids, k)
        return [(ids[i], float(scores[i]), self.metas[int(slots[i])]) for i in order]


# ---------------------------------------------------------------------------
# Persistence JSON format (own format, not nyxo.ann_index.v1)
# ---------------------------------------------------------------------------

PY_ANN_FORMAT = "python_flat_json_v1"


class FlatJsonIndex:
    def __init__(self, dim, ids, vectors, metas):
        self.dim = int(dim)
        self.ids = list(ids)
        self.vectors = np.ascontiguousarray(vectors, dtype=F32)
        self.metas = [dict(m) for m in metas]

    def live_count(self):
        return len(self.ids)

    def to_json(self):
        # Float32 values widened to f64 (exact) so json.dumps emits round-trip
        # safe decimal numbers; reloading casts back to f32 bit-exactly.
        return {
            "format": PY_ANN_FORMAT,
            "config": {"dim": self.dim, "metric": "cosine", "m": 16,
                       "ef_construction": 200, "ef_search": 64},
            "active": len(self.ids),
            "entries": [
                {
                    "id": self.ids[i],
                    "vector": [float(x) for x in self.vectors[i].tolist()],
                    "metadata": self.metas[i],
                }
                for i in range(len(self.ids))
            ],
        }

    @classmethod
    def from_json(cls, obj):
        if not isinstance(obj, dict):
            raise ValueError("index must be a JSON object")
        if obj.get("format") != PY_ANN_FORMAT:
            raise ValueError("unsupported index format")
        cfg = obj.get("config")
        if not isinstance(cfg, dict) or not isinstance(cfg.get("dim"), int):
            raise ValueError("missing config.dim")
        dim = int(cfg["dim"])
        if dim <= 0 or dim > 16777216:
            raise ValueError("invalid dimension")
        if cfg.get("metric") != "cosine":
            raise ValueError("unsupported metric")
        entries = obj.get("entries")
        if not isinstance(entries, list):
            raise ValueError("entries must be a list")
        active = obj.get("active")
        if active != len(entries):
            raise ValueError("active count mismatch")
        ids = []
        vecs = np.empty((len(entries), dim), dtype=F32)
        metas = []
        seen = set()
        for i, ent in enumerate(entries):
            if not isinstance(ent, dict):
                raise ValueError("entry must be an object")
            id_ = ent.get("id")
            if not isinstance(id_, str) or not id_ or id_ in seen:
                raise ValueError("invalid or duplicate id")
            seen.add(id_)
            vec = ent.get("vector")
            if not isinstance(vec, list) or len(vec) != dim:
                raise ValueError("invalid vector length")
            for x in vec:
                if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
                    raise ValueError("non-finite vector component")
            row = np.asarray(vec, dtype=F64).astype(F32)
            vecs[i] = row
            meta = ent.get("metadata")
            if not isinstance(meta, dict):
                raise ValueError("metadata must be an object")
            ids.append(id_)
            metas.append(meta)
        return cls(dim, ids, vecs, metas)

    def save(self, path):
        text = json.dumps(self.to_json(), separators=(",", ":"), ensure_ascii=False)
        tmp = "%s.tmp.%d.%d" % (path, os.getpid(), threading.get_ident())
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return cls.from_json(obj)


# ---------------------------------------------------------------------------
# Incremental SSE parser + OpenAI stream decoder (stdlib)
# ---------------------------------------------------------------------------

class SseParser:
    def __init__(self):
        self.buf = ""
        self.data_parts = []
        self.has_data = False
        self.event = None
        self.event_id = None
        self.skip_lf = False
        self.events_dispatched = 0

    def _finish_line(self, line, out):
        if line == "":
            if self.has_data:
                out.append(("".join(self.data_parts), self.event, self.event_id))
                self.events_dispatched += 1
                self.has_data = False
                self.data_parts = []
            self.event = None
            return
        if line.startswith(":"):
            return
        ci = line.find(":")
        if ci >= 0:
            field = line[:ci]
            value = line[ci + 1:]
            if value.startswith(" "):
                value = value[1:]
        else:
            field = line
            value = ""
        if field == "data":
            if self.has_data:
                self.data_parts.append("\n")
            self.data_parts.append(value)
            self.has_data = True
        elif field == "event":
            self.event = value
        elif field == "id":
            if "\x00" not in value:
                self.event_id = value

    def feed(self, chunk):
        if self.skip_lf and chunk:
            if chunk[0] == "\n":
                chunk = chunk[1:]
            self.skip_lf = False
        buf = self.buf + chunk
        out = []
        pos = 0
        n = len(buf)
        while pos < n:
            nl = buf.find("\n", pos)
            cr = buf.find("\r", pos)
            if nl < 0 and cr < 0:
                break
            if cr >= 0 and (nl < 0 or cr < nl):
                line = buf[pos:cr]
                if cr + 1 < n:
                    if buf[cr + 1] == "\n":
                        pos = cr + 2
                    else:
                        pos = cr + 1
                else:
                    pos = n
                    self.skip_lf = True
            else:
                line = buf[pos:nl]
                pos = nl + 1
            self._finish_line(line, out)
        self.buf = buf[pos:]
        return out

    def finish(self):
        out = []
        if self.buf:
            self._finish_line(self.buf, out)
            self.buf = ""
        if self.has_data:
            out.append(("".join(self.data_parts), self.event, self.event_id))
            self.events_dispatched += 1
            self.has_data = False
            self.data_parts = []
        self.event = None
        self.skip_lf = False
        return out[0] if out else None


class OpenAiStreamDecoder:
    def __init__(self):
        self.parser = SseParser()
        self.content_parts = []
        self.finish_reason = None
        self.model = None
        self.seen_sse = False
        self.done = False
        self.error = None
        self.raw_parts = []
        self.events = 0
        self.tool_calls = {}

    def _process_events(self, events, on_delta):
        for data, _event, _id in events:
            if self.done:
                break
            self.seen_sse = True
            self.events += 1
            payload = data.strip()
            if not payload:
                continue
            if payload == "[DONE]":
                self.done = True
                continue
            try:
                obj = json.loads(payload)
            except Exception as exc:
                raise ValueError("SSE data is not valid JSON: %s" % exc)
            if isinstance(obj, dict) and obj.get("error") is not None:
                err = obj["error"]
                msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                self.error = "API stream error: %s" % msg
                return
            if isinstance(obj, dict):
                m = obj.get("model")
                if isinstance(m, str) and m:
                    self.model = m
            choices = obj.get("choices") if isinstance(obj, dict) else None
            if not isinstance(choices, list):
                continue
            first = None
            for c in choices:
                if isinstance(c, dict) and c.get("index", 0) == 0:
                    first = c
                    break
            if first is None:
                continue
            fr = first.get("finish_reason")
            if isinstance(fr, str):
                self.finish_reason = fr
            delta = first.get("delta")
            if delta is None:
                delta = first.get("message")
            if not isinstance(delta, dict):
                continue
            content = delta.get("content")
            if isinstance(content, str) and content:
                self.content_parts.append(content)
                on_delta(content)
            tcalls = delta.get("tool_calls")
            if isinstance(tcalls, list):
                for pos, call in enumerate(tcalls):
                    if not isinstance(call, dict):
                        continue
                    idx = call.get("index", pos)
                    if not isinstance(idx, int) or idx < 0:
                        idx = pos
                    acc = self.tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    cid = call.get("id")
                    if isinstance(cid, str) and cid:
                        acc["id"] = cid
                    fn = call.get("function") if isinstance(call.get("function"), dict) else call
                    nm = fn.get("name")
                    if isinstance(nm, str) and nm:
                        if not acc["name"]:
                            acc["name"] = nm
                        elif acc["name"] != nm and not acc["name"].endswith(nm):
                            acc["name"] += nm
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        acc["arguments"] += args
                    elif isinstance(args, dict):
                        acc["arguments"] = json.dumps(args, separators=(",", ":"))

    def feed(self, chunk, on_delta):
        self.raw_parts.append(chunk)
        if self.done:
            return
        events = self.parser.feed(chunk)
        self._process_events(events, on_delta)

    def finish(self, on_delta):
        if not self.done:
            ev = self.parser.finish()
            if ev is not None:
                self._process_events([ev], on_delta)
        if self.error is not None:
            raise RuntimeError(self.error)
        if not self.seen_sse:
            return None
        # Tool-call assembly is omitted from the response object here because
        # the benchmark stream carries text only; fragments are still parsed.
        return {
            "content": "".join(self.content_parts),
            "finish_reason": self.finish_reason,
            "model": self.model,
            "tool_calls": list(self.tool_calls.values()),
        }


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------

def _median_ms(row):
    return PB.median_of(row["raw_timings_ms"])


def _attach_extras(row, **extras):
    row["extras"] = extras
    return row


def run_agents_section(r, env):
    """Emit the 14 Python reference rows for agent/retriever/ANN/SSE."""
    rows = []

    # 1. Sequential tool dispatch.
    args = {"a": 19, "b": 23}
    reg = registry_with_add()
    ctx = ToolContext()
    out0 = reg.execute("add", args, ctx)
    if out0 != 42.0:
        raise RuntimeError("add tool returned %r" % (out0,))

    def seq_fn():
        return reg.execute("add", args, ctx)

    r.run(
        "agent.tool_dispatch.add_sequential", "agent_runtime",
        "registry with 3 tools; 1 argument-validated call per iter",
        "python dict JSON-like arguments/result", 20, 2000, seq_fn, "calls/s",
        "Python stdlib ToolRegistry reference: lookup, policy checks, schema validation, closure call, audit log (JSON stringify/truncate)",
        fp=False)
    row = r.rows[-1]
    _attach_extras(row,
                   per_call_us=_median_ms(row) * 1000.0,
                   result=42.0,
                   audit_entries=reg.audit_entries(),
                   audit_backend="threading.Lock-protected list")
    rows.append(row)

    # 2. Concurrent tool dispatch: 8 threads x 1000 calls.
    creg = registry_with_add()
    threads_n = 8
    per_thread = 1000
    total_calls = threads_n * per_thread
    variants = [({"a": 19, "b": 23}, 42.0), ({"a": 20, "b": 23}, 43.0)]

    def concurrent_batch():
        creg.clear_audit()
        errors = []
        def worker():
            c = ToolContext()
            try:
                for i in range(per_thread):
                    a, want = variants[i & 1]
                    res = creg.execute("add", a, c)
                    if res != want:
                        errors.append((i, res, want))
            except Exception as exc:  # pragma: no cover
                errors.append(exc)
        t0 = time.perf_counter()
        ts = [threading.Thread(target=worker) for _ in range(threads_n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        ms = (time.perf_counter() - t0) * 1000.0
        if errors:
            raise RuntimeError("concurrent tool mismatch: %r" % (errors[:3],))
        return ms, total_calls

    # one untimed warmup batch like the Rust harness
    concurrent_batch()
    raw_c = []
    last = None
    for _ in range(30):
        last = concurrent_batch()
        raw_c.append(float(last[0]))
    r._finish(
        "agent.tool_dispatch.add_concurrent_8threads", "agent_runtime",
        "8 threads x 1000 calls = 8000 calls per iter",
        "python dict JSON-like arguments/result, shared ToolRegistry",
        1, 30, raw_c, last, "calls/s",
        "8 Python threads sharing one lock-protected ToolRegistry with prebuilt dict arguments; audit log cleared before each measured batch",
        fp=False, rate_scale=float(total_calls))
    row = r.rows[-1]
    _attach_extras(row,
                   threads=threads_n,
                   calls_per_iter=total_calls,
                   per_call_us_wall=_median_ms(row) * 1000.0 / total_calls)
    rows.append(row)

    # 3. Streaming through MockProvider: 315 bytes, 12-char deltas.
    text = "nyxo streams deterministic tokens through the provider adapter " * 5
    if len(text.encode("utf-8")) != 315:
        raise RuntimeError("unexpected streaming text length")

    delta_counter = [0]

    def stream_run():
        provider = MockProvider("mock-bench").with_delta_chars(12)
        provider.push_text(text)
        agent = Agent("bench-agent", provider)
        counter = [0]

        def on_event(ev):
            if ev[0] == "text_delta":
                counter[0] += 1

        res = agent.run_streaming("hello", on_event)
        return res["output"], counter[0]

    pre_out, event_count = stream_run()
    if pre_out != text or event_count == 0:
        raise RuntimeError("streaming reference output mismatch")

    def stream_fn():
        o, c = stream_run()
        delta_counter[0] = c
        return o

    out = r.run(
        "agent.streaming.mock_text_315bytes", "agent_runtime",
        "assistant text 315 bytes, delta_chars=12, 27 stream events",
        "utf-8 text deltas", 5, 80, stream_fn, "runs/s",
        "Python MockProvider + Agent streaming loop reference (in-process, no network); 12-character text deltas counted via callback",
        fp=False)
    row = r.rows[-1]
    _attach_extras(row,
                   text_bytes=len(text.encode("utf-8")),
                   stream_events_per_run=delta_counter[0],
                   events_per_sec=delta_counter[0] * 1000.0 / row["per_iter_ms"],
                   output_verified=bool(out == text and delta_counter[0] > 0))
    rows.append(row)

    # 4. Workflow: 8 parallel tool steps + 1 sequential step.
    wf_reg = registry_with_add()
    p_args = {"a": 19, "b": 23}
    f_args = {"a": 1, "b": 2}

    def workflow_run():
        results = [None] * 8

        def step(i):
            results[i] = wf_reg.execute("add", p_args, ToolContext())

        ts = [threading.Thread(target=step, args=(i,)) for i in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        final = wf_reg.execute("add", f_args, ToolContext())
        log = list(results) + [final]
        if len(log) != 9 or any(v != 42.0 for v in results) or final != 3.0:
            raise RuntimeError("workflow reference step mismatch")
        return len(log)

    out = r.run(
        "agent.workflow.parallel8_plus1", "agent_runtime",
        "8 parallel tool steps + 1 sequential tool step",
        "python dict workflow variables", 5, 100, workflow_run, "workflows/s",
        "Python WorkflowRunner reference: 8 parallel add-tool steps on stdlib threads plus 1 dependent sequential add step; in-process tools, no network",
        fp=False)
    row = r.rows[-1]
    _attach_extras(row,
                   tool_steps=int(out),
                   steps_per_sec=9.0 * 1000.0 / row["per_iter_ms"])
    rows.append(row)

    # 5. Retriever: 96 docs -> 480 chunks, hashing-256, top-5.
    retriever, indexed = build_retriever_bench()
    query = "nyxo tensor kernel compiler graph fusion attention"
    hits = retriever.search(query, 5, None)
    if len(hits) != 5:
        raise RuntimeError("retriever reference returned %d hits" % len(hits))
    top_doc = hits[0]["doc_id"]
    top_score = hits[0]["score"]

    r.run(
        "agent.retriever.hashing256_search_top5", "rag",
        "96 docs -> 480 indexed chunks, dim 256, k=5, Words(40, overlap 8)",
        "float32 hashing embeddings", 10, 200,
        lambda: len(retriever.search(query, 5, None)), "queries/s",
        "Python HashingEmbedder (FNV-1a/SplitMix64 signed hashing, dim 256) + NumPy exact cosine search over 480 chunks",
        fp=False)
    row = r.rows[-1]
    _attach_extras(row,
                   latency_us=_median_ms(row) * 1000.0,
                   indexed_chunks=indexed,
                   top_doc=top_doc,
                   top_score=top_score)
    rows.append(row)

    # 6. Retriever context assembly.
    ctx_res = retriever.build_context(query, 5, 900, None)
    ctx_chars = len(ctx_res["text"])
    if ctx_chars == 0 or ctx_chars > 900:
        raise RuntimeError("retriever reference context budget violated")

    r.run(
        "agent.retriever.build_context_900chars", "rag",
        "search top-5 + context assembly, max_chars=900, %d chars returned" % ctx_chars,
        "utf-8 context with source annotations", 10, 200,
        lambda: len(retriever.build_context(query, 5, 900, None)["text"]),
        "contexts/s",
        "Python retriever search + ranked '[n] doc (chunk, score)' block assembly with 900-character budget",
        fp=False)
    row = r.rows[-1]
    _attach_extras(row,
                   latency_us=_median_ms(row) * 1000.0,
                   context_chars=ctx_chars,
                   sources=len(ctx_res["sources"]))
    rows.append(row)

    # 7-10. Static exact NumPy ANN reference over 2048 clustered vectors.
    vectors, queries, metas = ann_dataset()
    ids = ["doc-%05d" % i for i in range(ANN_VECTORS)]
    build_started = time.perf_counter()
    ann = NumpyExactAnn(vectors, ids, metas)
    ann_build_ms = (time.perf_counter() - build_started) * 1000.0

    group3_idx = np.asarray([i for i, m in enumerate(metas) if m["group"] == 3], dtype=np.int64)
    if len(group3_idx) != 256:
        raise RuntimeError("filtered reference expected 256 matches")

    # Exact reference for top-1/recall checks (this Python index is exact).
    approx_unfiltered = ann.search_batch(queries, ANN_K, None)
    approx_filtered = [ann.search(q, ANN_K, precomputed=group3_idx) for q in queries]
    recall = 1.0
    recall_error = 0.0
    recall_f = 1.0
    recall_error_f = 0.0
    for hits_q in approx_unfiltered:
        if len(hits_q) != ANN_K:
            raise RuntimeError("exact reference returned too few hits")
    for hits_q in approx_filtered:
        if len(hits_q) != ANN_K:
            raise RuntimeError("filtered exact reference returned too few hits")
    top = approx_unfiltered[0][0]
    top_filtered = approx_filtered[0][0]

    # 7. Single query unfiltered.
    r.run(
        "agent.ann.cosine_2048x128_top10", "ann_search",
        "2048 clustered vectors, dim 128, k=10, metric=cosine, M=16, ef_construction=200, ef_search=64, no filter",
        "float32 vectors, f64 scoring (Python NumPy exact flat index, not HNSW)",
        20, 400, lambda: ann.search(queries[0], ANN_K), "queries/s",
        "Python/NumPy EXACT flat cosine reference (OpenBLAS f64 GEMV) over 2048 clustered vectors; replaces unavailable FAISS/hnswlib; not an HNSW graph, recall vs exact is 1.0 by construction",
        fp=False)
    row = r.rows[-1]
    _attach_extras(row,
                   latency_us=_median_ms(row) * 1000.0,
                   top_id=top[0],
                   top_score=top[1],
                   vectors=ANN_VECTORS,
                   dim=ANN_DIM,
                   m=16,
                   ef_construction=200,
                   ef_search=64,
                   ann_queries=ANN_QUERIES,
                   ann_build_ms=round(ann_build_ms, 6),
                   ann_recall_at_10=recall,
                   ann_recall_at_10_error=recall_error,
                   ann_recall_self_check_bound=0.05,
                   self_verified=True,
                   backend="numpy_exact_flat")
    rows.append(row)

    # 8. Single query filtered group=3.
    r.run(
        "agent.ann.cosine_2048x128_top10_filtered", "ann_search",
        "2048 clustered vectors, dim 128, k=10, filter group=3 (256 matches), M=16, ef_construction=200, ef_search=64",
        "float32 vectors, f64 scoring (Python NumPy exact flat index, not HNSW)",
        20, 400, lambda: ann.search(queries[0], ANN_K, precomputed=group3_idx),
        "queries/s",
        "Python/NumPy EXACT flat cosine reference with group=3 metadata filter (256 matching vectors pre-selected); replaces unavailable FAISS/hnswlib; not an HNSW graph",
        fp=False)
    row = r.rows[-1]
    _attach_extras(row,
                   latency_us=_median_ms(row) * 1000.0,
                   top_id=top_filtered[0],
                   top_score=top_filtered[1],
                   vectors=ANN_VECTORS,
                   matching_vectors=len(group3_idx),
                   m=16,
                   ef_search=64,
                   ann_queries=ANN_QUERIES,
                   ann_filtered_recall_at_10=recall_f,
                   ann_filtered_recall_at_10_error=recall_error_f,
                   ann_filtered_recall_self_check_bound=0.05,
                   self_verified=True,
                   backend="numpy_exact_flat")
    rows.append(row)

    # 9. Batch 32 queries, vectorized GEMM.
    r.run(
        "agent.ann.cosine_2048x128_batch32_top10", "ann_search",
        "2048 clustered vectors, dim 128, k=10, batch of 32 queries per iter, M=16, ef_construction=200, ef_search=64",
        "float32 vectors, f64 scoring (Python NumPy exact batched GEMM, not HNSW)",
        5, 120, lambda: ann.search_batch(queries, ANN_K, None), "queries/s",
        "Python/NumPy EXACT batched cosine reference: 32 queries x 2048 vectors in one f64 GEMM (OpenBLAS); replaces unavailable FAISS/hnswlib; not an HNSW graph",
        fp=False, rate_scale=float(ANN_QUERIES))
    row = r.rows[-1]
    med = _median_ms(row)
    _attach_extras(row,
                   latency_us=med * 1000.0,
                   per_query_us=med * 1000.0 / ANN_QUERIES,
                   queries_per_iter=ANN_QUERIES,
                   vectors=ANN_VECTORS,
                   ann_recall_at_10=recall,
                   ann_recall_at_10_error=recall_error,
                   ann_recall_self_check_bound=0.05,
                   self_verified=True,
                   backend="numpy_exact_flat")
    rows.append(row)

    # 10. Persistence save+load roundtrip (128 vectors, own JSON format).
    persist_n = 128
    persist_index = FlatJsonIndex(ANN_DIM, ids[:persist_n], vectors[:persist_n], metas[:persist_n])
    persist_expected = persist_index.to_json()
    ann_path = os.path.join(tempfile.gettempdir(), "python_m3_ann_bench_%d.json" % os.getpid())

    def persist_fn():
        persist_index.save(ann_path)
        loaded = FlatJsonIndex.load(ann_path)
        return loaded.live_count()

    r.run(
        "agent.ann.persistence_save_load_128x128", "ann_persistence",
        "128 clustered vectors, dim 128, save (temp file, atomic rename) + load + graph validation",
        "python_flat_json_v1 JSON (float32 vectors, metadata; no HNSW graph)",
        1, 30, persist_fn, "roundtrips/s",
        "Python stdlib json save (temp file + os.replace) + load + strict schema/finiteness validation of a 128-vector flat index; own format python_flat_json_v1, not nyxo.ann_index.v1",
        fp=False)
    file_bytes = os.path.getsize(ann_path)

    # Verify roundtrip after timing (outside measured region).
    loaded = FlatJsonIndex.load(ann_path)
    roundtrip_ok = (loaded.to_json() == persist_expected and loaded.live_count() == persist_n)
    try:
        os.remove(ann_path)
    except OSError:
        pass
    if not roundtrip_ok:
        raise RuntimeError("Python ANN persistence roundtrip mismatch")
    row = r.rows[-1]
    _attach_extras(row,
                   latency_us=_median_ms(row) * 1000.0,
                   vectors=persist_n,
                   dim=ANN_DIM,
                   file_bytes=file_bytes,
                   persistence_format=PY_ANN_FORMAT,
                   ann_persistence_mismatches=0,
                   self_verified=True)
    rows.append(row)

    # 11. Incremental mutations on 2,064 live vectors (flat dynamic store).
    inc_warmup, inc_iters = 2, 30
    total_reps = inc_warmup + inc_iters
    inc = DynamicFlatAnn(ANN_DIM, ANN_VECTORS + 16 + total_reps * 32)
    for i in range(ANN_VECTORS):
        inc.insert_new(ids[i], vectors[i], metas[i])

    def hot_meta(j):
        return {"group": j % 8, "hot": True}

    for j in range(16):
        inc.insert_new("hot-%02d" % j, queries[j % ANN_QUERIES], hot_meta(j))
    if inc.active != ANN_VECTORS + 16:
        raise RuntimeError("incremental setup count mismatch")

    rep_counter = [0]

    def inc_fn():
        rr = rep_counter[0]
        rep_counter[0] += 1
        for j in range(16):
            id_ = "doc-%05d" % (rr * 16 + j)
            if not inc.remove(id_):
                raise RuntimeError("incremental remove missed live id %s" % id_)
        for j in range(16):
            id_ = "ins-%d-%02d" % (rr, j)
            inc.upsert(id_, queries[(rr + j) % ANN_QUERIES], hot_meta(j))
        for j in range(16):
            id_ = "hot-%02d" % j
            inc.upsert(id_, queries[(rr * 3 + j) % ANN_QUERIES], hot_meta(j))
        return 48

    r.run(
        "agent.ann.incremental_update_2048x128", "ann_mutation",
        "2064 live vectors (2048 base + 16 hot); per batch: 16 removes + 16 inserts + 16 upsert replacements = 48 mutations",
        "float32 vectors, metadata, tombstoned slots (Python flat store, not HNSW)",
        inc_warmup, inc_iters, inc_fn, "mutations/s",
        "Python dynamic flat NumPy store reference: 16 removes (tombstone) + 16 inserts + 16 upsert replacements per batch; node/tombstone accounting mirrors the workload; not an HNSW graph",
        fp=False, rate_scale=48.0)

    errors = 0
    if inc.active != ANN_VECTORS + 16:
        errors += 1
    for rr in range(total_reps):
        for j in range(16):
            if inc.contains("doc-%05d" % (rr * 16 + j)):
                errors += 1
            if not inc.contains("ins-%d-%02d" % (rr, j)):
                errors += 1
    for j in range(16):
        if not inc.contains("hot-%02d" % j):
            errors += 1
    post_hits = inc.search(queries[0], ANN_K)
    if len(post_hits) != ANN_K:
        errors += 1
    if inc.node_count != ANN_VECTORS + 16 + total_reps * 32:
        errors += 1
    if errors != 0:
        raise RuntimeError("incremental reference verification failed: %d errors" % errors)

    inc_row = r.rows[-1]
    inc_row.setdefault("extras", {}).update({
        "latency_us": PB.median_of(inc_row["raw_timings_ms"]) * 1000.0,
        "mutations_per_iter": 48,
        "live_vectors": ANN_VECTORS + 16,
        "live_vectors_after": inc.active,
        "nodes_after": inc.node_count,
        "tombstones_after": inc.deleted_count(),
        "ann_update_errors": 0,
        "self_verified": True,
        "backend": "numpy_exact_flat",
    })
    rows.append(inc_row)

    # 12. SSE decode: 128 deltas + finish + [DONE], 97-byte chunks.
    doc_parts = []
    expected_parts = []
    for i in range(128):
        piece = "tok%d " % i
        expected_parts.append(piece)
        doc_parts.append(
            'data: {"id":"chatcmpl-bench","object":"chat.completion.chunk","created":1,'
            '"model":"gpt-bench","choices":[{"index":0,"delta":{"content":"%s"},'
            '"finish_reason":null}]}\n\n' % piece)
    doc_parts.append(
        'data: {"id":"chatcmpl-bench","object":"chat.completion.chunk","created":1,'
        '"model":"gpt-bench","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n')
    doc_parts.append("data: [DONE]\n\n")
    sse_doc = "".join(doc_parts)
    sse_expected = "".join(expected_parts)
    sse_bytes = sse_doc.encode("utf-8")
    chunk_size = 97
    expected_events = 130
    if len(sse_bytes) != 21946:
        raise RuntimeError("unexpected SSE doc byte length %d" % len(sse_bytes))

    def sse_decode_once():
        dec = OpenAiStreamDecoder()
        deltas = [0]

        def on_delta(_piece):
            deltas[0] += 1

        for start in range(0, len(sse_bytes), chunk_size):
            chunk = sse_bytes[start:start + chunk_size].decode("utf-8")
            dec.feed(chunk, on_delta)
        resp = dec.finish(on_delta)
        if resp is None:
            raise RuntimeError("SSE decoder treated stream as non-SSE")
        ok = (dec.seen_sse and dec.events == expected_events and deltas[0] == 128
              and resp["content"] == sse_expected
              and resp["finish_reason"] == "stop"
              and resp["model"] == "gpt-bench")
        if not ok:
            raise RuntimeError("SSE decode mismatch: events=%d deltas=%d len=%d finish=%r model=%r" % (
                dec.events, deltas[0], len(resp["content"]), resp["finish_reason"], resp["model"]))
        return dec.events, len(resp["content"].encode("utf-8"))

    events_checked, output_bytes = sse_decode_once()

    r.run(
        "agent.sse.decode_openai_stream_128deltas", "sse_stream",
        "128 content delta events + finish event + [DONE], 21946 bytes fed in 97-byte chunks",
        "UTF-8 text/event-stream SSE + JSON delta payloads", 5, 120,
        lambda: sse_decode_once()[0], "delta events/s",
        "Python incremental SseParser + OpenAiStreamDecoder reference using stdlib json.loads; stream fed in 97-byte chunks, verified content/event count/finish_reason/model; no network",
        fp=False, rate_scale=128.0)
    row = r.rows[-1]
    med = _median_ms(row)
    _attach_extras(row,
                   latency_us=med * 1000.0,
                   input_bytes=len(sse_bytes),
                   chunk_bytes=chunk_size,
                   deltas_per_iter=128,
                   events_per_iter=events_checked,
                   output_bytes=output_bytes,
                   mb_per_sec=len(sse_bytes) / (med / 1000.0) / 1e6,
                   sse_decode_mismatches=0,
                   self_verified=True)
    rows.append(row)

    # 13-14. Agent tool batches (8 sleepy(2ms) calls), sequential and workers=4.
    sleepy_schema = {
        "type": "object",
        "properties": {"i": {"type": "integer"}},
        "required": ["i"],
    }

    def sleepy_fn(a):
        time.sleep(0.002)
        return int(a["i"]) * 2

    batch_reg = ToolRegistry()
    batch_reg.register("sleepy", "Sleep 2ms then double input", sleepy_schema,
                       (CAP_COMPUTE,), sleepy_fn)
    call_count = 8

    def run_batch(workers):
        mock = MockProvider("mock-bench")
        tool_calls = [("c%d" % i, "sleepy", {"i": i}) for i in range(call_count)]
        mock.push_tool_calls(tool_calls)
        mock.push_text("done")
        agent = Agent("bench-tool-batch", mock, tools=batch_reg,
                      max_parallel_tools=workers, max_steps=8, max_tool_calls=16)
        run = agent.run("go")
        mismatches = 0
        if run["output"] != "done" or len(run["tool_calls"]) != call_count:
            mismatches += 1
        for i, rec in enumerate(run["tool_calls"]):
            if not (rec["id"] == "c%d" % i and rec["error"] is None
                    and rec["result"] == i * 2):
                mismatches += 1
        if mismatches:
            raise RuntimeError("tool batch verification failed: %d mismatches" % mismatches)
        return len(run["tool_calls"])

    # Pre-run both configurations once (untimed sanity check, like the harness).
    run_batch(4)
    for workers, name, cat_note in [
        (1, "agent.tool_batch.mock8_sleep2ms_sequential", "sequential (max_parallel_tools=1)"),
        (4, "agent.tool_batch.mock8_sleep2ms_workers4", "bounded parallel (max_parallel_tools=4)"),
    ]:
        r.run(
            name, "agent_parallel",
            "8 tool calls per agent run, each sleeps 2 ms; %s" % cat_note,
            "python dict tool arguments/results, MockProvider turns",
            2, 30, lambda: run_batch(workers), "calls/s",
            "Python Agent reference with MockProvider emitting 8 tool calls; tool sleeps 2 ms and doubles its integer argument; executed %s; verified all 8 results in input order with matching ids; no network" % cat_note,
            fp=False, rate_scale=float(call_count))
        row = r.rows[-1]
        _attach_extras(row,
                       latency_us=_median_ms(row) * 1000.0,
                       workers=workers,
                       calls_per_iter=call_count,
                       calls=call_count,
                       sleep_ms_per_call=2,
                       tool_batch_mismatches=0,
                       self_verified=True)
        rows.append(row)

    return rows


if __name__ == "__main__":
    # Tiny standalone runner for validating this module without the full driver.
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PB.Path(__file__).resolve().parent / "results" / "tmp_python_m3_agents.json")
                    if hasattr(PB, "Path") else "tmp_python_m3_agents.json")
    args = ap.parse_args()
    rr = PB.Runner()
    run_agents_section(rr, {})
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"benchmarks": rr.rows}, f, ensure_ascii=False, indent=1)
    print("rows", len(rr.rows))
