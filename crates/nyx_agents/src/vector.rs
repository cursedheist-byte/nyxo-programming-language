//! Exact (flat) vector index with cosine, dot-product and Euclidean metrics,
//! plus a JSON-expressible metadata filter language.
//!
//! Metadata filters use a Mongo-style subset:
//! `{"category": "tech", "year": {"$gte": 2024}, "$or": [{"tag": "ai"}, {"tag": {"$in": ["ml", "llm"]}}]}`.
//! Supported operators: `$eq`, `$ne`, `$in`, `$nin`, `$gt`, `$gte`, `$lt`,
//! `$lte`, `$exists`, `$contains`, plus `$and`, `$or`, `$not`.  Dotted field
//! names address nested object fields.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering as AtomOrdering};

use nyx_json::Json;

use crate::schema::{json_eq, json_type_name};
use crate::{AgentError, Result};

// ---------------------------------------------------------------------------
// Metadata filter
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum Filter {
    Eq { field: String, value: Json },
    Ne { field: String, value: Json },
    In { field: String, values: Vec<Json> },
    Nin { field: String, values: Vec<Json> },
    Gt { field: String, value: Json },
    Gte { field: String, value: Json },
    Lt { field: String, value: Json },
    Lte { field: String, value: Json },
    Exists { field: String, exists: bool },
    Contains { field: String, value: String },
    And(Vec<Filter>),
    Or(Vec<Filter>),
    Not(Box<Filter>),
}

fn field_lookup<'a>(metadata: &'a Json, field: &str) -> Option<&'a Json> {
    let mut cur = metadata;
    for part in field.split('.') {
        let next = cur.get(part)?;
        cur = next;
    }
    Some(cur)
}

fn ordering(a: &Json, b: &Json) -> Option<Ordering> {
    match (a, b) {
        (Json::Str(x), Json::Str(y)) => Some(x.cmp(y)),
        _ => match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => x.partial_cmp(&y),
            _ => None,
        },
    }
}

impl Filter {
    /// Parse a JSON filter document.
    pub fn parse(j: &Json) -> Result<Filter> {
        let entries = j.as_object().ok_or_else(|| {
            AgentError::Invalid("metadata filter must be a JSON object".to_string())
        })?;
        let mut parts = Vec::new();
        for (key, val) in entries {
            match key.as_str() {
                "$and" | "$or" => {
                    let items = val.as_array().ok_or_else(|| {
                        AgentError::Invalid(format!("'{}' must be an array of filters", key))
                    })?;
                    if items.is_empty() {
                        return Err(AgentError::Invalid(format!(
                            "'{}' must contain at least one filter",
                            key
                        )));
                    }
                    let parsed: Result<Vec<Filter>> = items.iter().map(Filter::parse).collect();
                    let parsed = parsed?;
                    parts.push(if key == "$and" {
                        Filter::And(parsed)
                    } else {
                        Filter::Or(parsed)
                    });
                }
                "$not" => {
                    parts.push(Filter::Not(Box::new(Filter::parse(val)?)));
                }
                k if k.starts_with('$') => {
                    return Err(AgentError::Invalid(format!(
                        "unknown top-level filter operator '{}'",
                        k
                    )))
                }
                field => {
                    if field.is_empty() {
                        return Err(AgentError::Invalid(
                            "filter field name is empty".to_string(),
                        ));
                    }
                    let ops = match val.as_object() {
                        Some(obj)
                            if !obj.is_empty() && obj.iter().all(|(k, _)| k.starts_with('$')) =>
                        {
                            Some(obj)
                        }
                        Some(obj) if obj.iter().any(|(k, _)| k.starts_with('$')) => {
                            return Err(AgentError::Invalid(format!(
                                "filter for '{}' mixes operators and plain fields",
                                field
                            )))
                        }
                        _ => None,
                    };
                    match ops {
                        None => parts.push(Filter::Eq {
                            field: field.to_string(),
                            value: val.clone(),
                        }),
                        Some(obj) => {
                            for (op, operand) in obj {
                                let f = match op.as_str() {
                                    "$eq" => Filter::Eq {
                                        field: field.to_string(),
                                        value: operand.clone(),
                                    },
                                    "$ne" => Filter::Ne {
                                        field: field.to_string(),
                                        value: operand.clone(),
                                    },
                                    "$in" | "$nin" => {
                                        let arr = operand.as_array().ok_or_else(|| {
                                            AgentError::Invalid(format!(
                                                "'{}' requires an array",
                                                op
                                            ))
                                        })?;
                                        if op == "$in" {
                                            Filter::In {
                                                field: field.to_string(),
                                                values: arr.to_vec(),
                                            }
                                        } else {
                                            Filter::Nin {
                                                field: field.to_string(),
                                                values: arr.to_vec(),
                                            }
                                        }
                                    }
                                    "$gt" => Filter::Gt {
                                        field: field.to_string(),
                                        value: operand.clone(),
                                    },
                                    "$gte" => Filter::Gte {
                                        field: field.to_string(),
                                        value: operand.clone(),
                                    },
                                    "$lt" => Filter::Lt {
                                        field: field.to_string(),
                                        value: operand.clone(),
                                    },
                                    "$lte" => Filter::Lte {
                                        field: field.to_string(),
                                        value: operand.clone(),
                                    },
                                    "$exists" => {
                                        let b = operand.as_bool().ok_or_else(|| {
                                            AgentError::Invalid(
                                                "'$exists' requires a boolean".to_string(),
                                            )
                                        })?;
                                        Filter::Exists {
                                            field: field.to_string(),
                                            exists: b,
                                        }
                                    }
                                    "$contains" => {
                                        let s = operand.as_str().ok_or_else(|| {
                                            AgentError::Invalid(
                                                "'$contains' requires a string".to_string(),
                                            )
                                        })?;
                                        Filter::Contains {
                                            field: field.to_string(),
                                            value: s.to_string(),
                                        }
                                    }
                                    other => {
                                        return Err(AgentError::Invalid(format!(
                                            "unknown filter operator '{}'",
                                            other
                                        )))
                                    }
                                };
                                parts.push(f);
                            }
                        }
                    }
                }
            }
        }
        if parts.len() == 1 {
            Ok(parts.pop().unwrap())
        } else {
            Ok(Filter::And(parts))
        }
    }

    /// Parse from a JSON string.
    pub fn from_json_str(s: &str) -> Result<Filter> {
        Filter::parse(&Json::parse(s)?)
    }

    fn cmp(field: &str, metadata: &Json, value: &Json, allowed: &[Ordering]) -> bool {
        match field_lookup(metadata, field).and_then(|v| ordering(v, value)) {
            Some(o) => allowed.contains(&o),
            None => false,
        }
    }

    pub fn matches(&self, metadata: &Json) -> bool {
        match self {
            Filter::Eq { field, value } => {
                field_lookup(metadata, field).map_or(false, |v| json_eq(v, value))
            }
            Filter::Ne { field, value } => {
                field_lookup(metadata, field).map_or(true, |v| !json_eq(v, value))
            }
            Filter::In { field, values } => field_lookup(metadata, field)
                .map_or(false, |v| values.iter().any(|x| json_eq(v, x))),
            Filter::Nin { field, values } => field_lookup(metadata, field)
                .map_or(true, |v| !values.iter().any(|x| json_eq(v, x))),
            Filter::Gt { field, value } => Self::cmp(field, metadata, value, &[Ordering::Greater]),
            Filter::Gte { field, value } => Self::cmp(
                field,
                metadata,
                value,
                &[Ordering::Greater, Ordering::Equal],
            ),
            Filter::Lt { field, value } => Self::cmp(field, metadata, value, &[Ordering::Less]),
            Filter::Lte { field, value } => {
                Self::cmp(field, metadata, value, &[Ordering::Less, Ordering::Equal])
            }
            Filter::Exists { field, exists } => field_lookup(metadata, field).is_some() == *exists,
            Filter::Contains { field, value } => match field_lookup(metadata, field) {
                Some(Json::Str(s)) => s.contains(value),
                Some(Json::Array(items)) => items.iter().any(|x| {
                    x.as_str().map_or(false, |s| s.contains(value.as_str()))
                        || json_eq(x, &Json::str(value.clone()))
                }),
                _ => false,
            },
            Filter::And(fs) => fs.iter().all(|f| f.matches(metadata)),
            Filter::Or(fs) => fs.iter().any(|f| f.matches(metadata)),
            Filter::Not(f) => !f.matches(metadata),
        }
    }
}

// ---------------------------------------------------------------------------
// Vector index
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Metric {
    Cosine,
    Dot,
    Euclidean,
}

impl Metric {
    pub fn as_str(self) -> &'static str {
        match self {
            Metric::Cosine => "cosine",
            Metric::Dot => "dot",
            Metric::Euclidean => "euclidean",
        }
    }
    pub fn parse(s: &str) -> Result<Metric> {
        match s.to_ascii_lowercase().as_str() {
            "cosine" | "cos" => Ok(Metric::Cosine),
            "dot" | "inner_product" | "ip" => Ok(Metric::Dot),
            "euclidean" | "l2" => Ok(Metric::Euclidean),
            other => Err(AgentError::Invalid(format!(
                "unknown distance metric '{}'",
                other
            ))),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SearchHit {
    pub id: String,
    /// Similarity score (higher is better).  For [`Metric::Euclidean`] this is
    /// the negated L2 distance (`-distance`).
    pub score: f32,
    pub metadata: Json,
}

struct Entry {
    id: String,
    vector: Vec<f32>,
    norm_sq: f64,
    metadata: Json,
}

#[inline]
fn dot_f64_scalar(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let chunks = n / 4;
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    for i in 0..chunks {
        let j = i * 4;
        s0 += a[j] as f64 * b[j] as f64;
        s1 += a[j + 1] as f64 * b[j + 1] as f64;
        s2 += a[j + 2] as f64 * b[j + 2] as f64;
        s3 += a[j + 3] as f64 * b[j + 3] as f64;
    }
    let mut s = s0 + s1 + s2 + s3;
    for i in chunks * 4..n {
        s += a[i] as f64 * b[i] as f64;
    }
    s
}

/// AVX1 f32->f64 dot product: widens four f32 inputs per `vcvtps2pd` and
/// accumulates in four independent f64 lanes.  The reference baseline scores
/// vectors in f64, so accumulation stays f64 while loads/skips are 8-wide.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn dot_f64_avx(a: &[f32], b: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = _mm256_cvtps_pd(_mm_loadu_ps(pa.add(i)));
        let b0 = _mm256_cvtps_pd(_mm_loadu_ps(pb.add(i)));
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(a0, b0));
        let a1 = _mm256_cvtps_pd(_mm_loadu_ps(pa.add(i + 4)));
        let b1 = _mm256_cvtps_pd(_mm_loadu_ps(pb.add(i + 4)));
        acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(a1, b1));
        let a2 = _mm256_cvtps_pd(_mm_loadu_ps(pa.add(i + 8)));
        let b2 = _mm256_cvtps_pd(_mm_loadu_ps(pb.add(i + 8)));
        acc2 = _mm256_add_pd(acc2, _mm256_mul_pd(a2, b2));
        let a3 = _mm256_cvtps_pd(_mm_loadu_ps(pa.add(i + 12)));
        let b3 = _mm256_cvtps_pd(_mm_loadu_ps(pb.add(i + 12)));
        acc3 = _mm256_add_pd(acc3, _mm256_mul_pd(a3, b3));
        i += 16;
    }
    while i + 4 <= n {
        let a0 = _mm256_cvtps_pd(_mm_loadu_ps(pa.add(i)));
        let b0 = _mm256_cvtps_pd(_mm_loadu_ps(pb.add(i)));
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(a0, b0));
        i += 4;
    }
    let s01 = _mm256_add_pd(acc0, acc1);
    let s23 = _mm256_add_pd(acc2, acc3);
    let s = _mm256_add_pd(s01, s23);
    let lo = _mm256_castpd256_pd128(s);
    let hi = _mm256_extractf128_pd(s, 1);
    let v = _mm_add_pd(lo, hi);
    let hi64 = _mm_unpackhi_pd(v, v);
    let mut total = _mm_cvtsd_f64(_mm_add_sd(v, hi64));
    while i < n {
        total += *pa.add(i) as f64 * *pb.add(i) as f64;
        i += 1;
    }
    total
}

#[inline]
pub(crate) fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if a.len() >= 16 && std::arch::is_x86_feature_detected!("avx") {
            // SAFETY: AVX availability checked above; lengths are bounded by
            // the scalar helpers and all loads stay in range of 16/4 steps.
            return unsafe { dot_f64_avx(a, b) };
        }
    }
    dot_f64_scalar(a, b)
}

pub(crate) fn norm_sq_f64(a: &[f32]) -> f64 {
    a.iter().map(|&x| (x as f64) * (x as f64)).sum()
}

pub(crate) fn check_vector(v: &[f32], dim: usize) -> Result<()> {
    if v.len() != dim {
        return Err(AgentError::Vector(format!(
            "vector has dimension {} but index expects {}",
            v.len(),
            dim
        )));
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(AgentError::Vector(
            "vector contains NaN or infinite components".to_string(),
        ));
    }
    Ok(())
}

pub(crate) fn normalize_metadata(metadata: Json) -> Result<Json> {
    match metadata {
        Json::Object(_) => Ok(metadata),
        Json::Null => Ok(Json::obj()),
        other => Err(AgentError::Invalid(format!(
            "vector metadata must be a JSON object, got {}",
            json_type_name(&other)
        ))),
    }
}

/// Encode an `f32` vector as a JSON array of numbers.  The serializer emits
/// the shortest round-tripping f64 form of each (exact) widened f32 value, so
/// loading restores every component bit-for-bit.
pub(crate) fn vector_to_json(v: &[f32]) -> Json {
    Json::Array(v.iter().map(|&x| Json::float(x as f64)).collect())
}

pub(crate) fn vector_from_json(j: &Json, dim: usize, what: &str) -> Result<Vec<f32>> {
    let items = j.as_array().ok_or_else(|| {
        AgentError::Invalid(format!("{} must be an array of numbers", what))
    })?;
    if items.len() != dim {
        return Err(AgentError::Vector(format!(
            "{} has dimension {} but index expects {}",
            what,
            items.len(),
            dim
        )));
    }
    let mut out = Vec::with_capacity(dim);
    for (i, item) in items.iter().enumerate() {
        let x = item.as_f64().ok_or_else(|| {
            AgentError::Invalid(format!("{}[{}] must be a number", what, i))
        })?;
        let f = x as f32;
        if !f.is_finite() {
            return Err(AgentError::Vector(format!(
                "{}[{}] is not a finite float32 value",
                what, i
            )));
        }
        out.push(f);
    }
    Ok(out)
}

/// Format a JSON document to `path` atomically: write a uniquely named
/// sibling temp file, then rename it over the destination.
pub(crate) fn write_json_atomic(path: &Path, json: &Json) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                AgentError::Io(format!("cannot create '{}': {}", parent.display(), e))
            })?;
        }
    }
    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
    let nonce = TMP_COUNTER.fetch_add(1, AtomOrdering::Relaxed);
    let file_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "index".to_string());
    let tmp = path.with_file_name(format!(
        "{}.tmp-{}-{}",
        file_name,
        std::process::id(),
        nonce
    ));
    fs::write(&tmp, json.stringify()).map_err(|e| {
        AgentError::Io(format!("cannot write '{}': {}", tmp.display(), e))
    })?;
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(AgentError::Io(format!(
            "cannot replace '{}': {}",
            path.display(),
            e
        )));
    }
    Ok(())
}

pub(crate) fn read_json_file(path: &Path, what: &str) -> Result<Json> {
    let text = fs::read_to_string(path).map_err(|e| {
        AgentError::Io(format!("cannot read {} '{}': {}", what, path.display(), e))
    })?;
    Json::parse(&text).map_err(|e| {
        AgentError::Invalid(format!("{} '{}' is not valid JSON: {}", what, path.display(), e))
    })
}

/// Format tag written by [`VectorIndex::to_json`].
pub const VECTOR_INDEX_FORMAT: &str = "nyxo.vector_index.v1";

pub struct VectorIndex {
    dim: usize,
    metric: Metric,
    entries: Vec<Entry>,
    slots: HashMap<String, usize>,
}

impl VectorIndex {
    pub fn new(dim: usize, metric: Metric) -> Result<VectorIndex> {
        if dim == 0 {
            return Err(AgentError::Invalid(
                "vector dimension must be positive".to_string(),
            ));
        }
        Ok(VectorIndex {
            dim,
            metric,
            entries: Vec::new(),
            slots: HashMap::new(),
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn metric(&self) -> Metric {
        self.metric
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn clear(&mut self) {
        self.entries.clear();
        self.slots.clear();
    }
    pub fn contains(&self, id: &str) -> bool {
        self.slots.contains_key(id)
    }
    pub fn vector(&self, id: &str) -> Option<&[f32]> {
        self.slots
            .get(id)
            .map(|&i| self.entries[i].vector.as_slice())
    }
    pub fn metadata(&self, id: &str) -> Option<&Json> {
        self.slots.get(id).map(|&i| &self.entries[i].metadata)
    }

    /// Insert a new vector.  Duplicate ids are rejected; use [`VectorIndex::upsert`]
    /// to replace an existing vector.
    pub fn add(&mut self, id: impl Into<String>, vector: &[f32], metadata: Json) -> Result<()> {
        let id = id.into();
        if id.is_empty() {
            return Err(AgentError::Invalid(
                "vector id must not be empty".to_string(),
            ));
        }
        if self.slots.contains_key(&id) {
            return Err(AgentError::Invalid(format!(
                "vector id '{}' already exists in the index",
                id
            )));
        }
        check_vector(vector, self.dim)?;
        let metadata = normalize_metadata(metadata)?;
        let slot = self.entries.len();
        self.entries.push(Entry {
            id: id.clone(),
            vector: vector.to_vec(),
            norm_sq: norm_sq_f64(vector),
            metadata,
        });
        self.slots.insert(id, slot);
        Ok(())
    }

    /// Insert or replace a vector; returns `true` when an existing entry was replaced.
    pub fn upsert(
        &mut self,
        id: impl Into<String>,
        vector: &[f32],
        metadata: Json,
    ) -> Result<bool> {
        let id = id.into();
        if id.is_empty() {
            return Err(AgentError::Invalid(
                "vector id must not be empty".to_string(),
            ));
        }
        check_vector(vector, self.dim)?;
        let metadata = normalize_metadata(metadata)?;
        match self.slots.get(&id).copied() {
            Some(slot) => {
                self.entries[slot] = Entry {
                    id,
                    vector: vector.to_vec(),
                    norm_sq: norm_sq_f64(vector),
                    metadata,
                };
                Ok(true)
            }
            None => {
                let slot = self.entries.len();
                self.entries.push(Entry {
                    id: id.clone(),
                    vector: vector.to_vec(),
                    norm_sq: norm_sq_f64(vector),
                    metadata,
                });
                self.slots.insert(id, slot);
                Ok(false)
            }
        }
    }

    pub fn remove(&mut self, id: &str) -> bool {
        match self.slots.remove(id) {
            Some(slot) => {
                self.entries.swap_remove(slot);
                if slot < self.entries.len() {
                    let moved = self.entries[slot].id.clone();
                    self.slots.insert(moved, slot);
                }
                true
            }
            None => false,
        }
    }

    fn score(&self, q: &[f32], q_norm_sq: f64, e: &Entry) -> f32 {
        let dot = dot_f64(q, &e.vector);
        match self.metric {
            Metric::Dot => dot as f32,
            Metric::Cosine => {
                if q_norm_sq == 0.0 || e.norm_sq == 0.0 {
                    0.0
                } else {
                    let c = dot / (q_norm_sq * e.norm_sq).sqrt();
                    c.clamp(-1.0, 1.0) as f32
                }
            }
            Metric::Euclidean => {
                let d2 = (q_norm_sq + e.norm_sq - 2.0 * dot).max(0.0);
                (-(d2.sqrt())) as f32
            }
        }
    }

    /// Return the `k` highest-scoring entries (ties broken by id) that satisfy
    /// the optional metadata filter.
    ///
    /// Uses a bounded worst-first heap so only `k` hits are materialised (no
    /// `id`/`metadata` clones or full sort for rejected entries).
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchHit>> {
        check_vector(query, self.dim)?;
        if k == 0 || self.entries.is_empty() {
            return Ok(Vec::new());
        }
        struct HeapItem<'a> {
            score: f32,
            entry: &'a Entry,
        }
        impl Ord for HeapItem<'_> {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                // Worst item is the greatest: lower score, then larger id.
                other
                    .score
                    .total_cmp(&self.score)
                    .then_with(|| self.entry.id.cmp(&other.entry.id))
            }
        }
        impl PartialOrd for HeapItem<'_> {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl PartialEq for HeapItem<'_> {
            fn eq(&self, other: &Self) -> bool {
                self.cmp(other) == std::cmp::Ordering::Equal
            }
        }
        impl Eq for HeapItem<'_> {}

        let q_norm_sq = norm_sq_f64(query);
        let mut heap: std::collections::BinaryHeap<HeapItem<'_>> =
            std::collections::BinaryHeap::with_capacity(k + 1);
        if let Some(f) = filter {
            for e in &self.entries {
                if !f.matches(&e.metadata) {
                    continue;
                }
                let score = self.score(query, q_norm_sq, e);
                if heap.len() < k {
                    heap.push(HeapItem { score, entry: e });
                } else if let Some(worst) = heap.peek() {
                    if score > worst.score
                        || (score == worst.score && e.id.as_str() < worst.entry.id.as_str())
                    {
                        heap.pop();
                        heap.push(HeapItem { score, entry: e });
                    }
                }
            }
        } else {
            for e in &self.entries {
                let score = self.score(query, q_norm_sq, e);
                if heap.len() < k {
                    heap.push(HeapItem { score, entry: e });
                } else if let Some(worst) = heap.peek() {
                    if score > worst.score
                        || (score == worst.score && e.id.as_str() < worst.entry.id.as_str())
                    {
                        heap.pop();
                        heap.push(HeapItem { score, entry: e });
                    }
                }
            }
        }
        let mut top: Vec<HeapItem<'_>> = heap.into_vec();
        top.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.entry.id.cmp(&b.entry.id))
        });
        Ok(top
            .into_iter()
            .map(|h| SearchHit {
                id: h.entry.id.clone(),
                score: h.score,
                metadata: h.entry.metadata.clone(),
            })
            .collect())
    }

    /// Convenience wrapper for multiple queries.
    pub fn search_batch(
        &self,
        queries: &[Vec<f32>],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<Vec<SearchHit>>> {
        queries.iter().map(|q| self.search(q, k, filter)).collect()
    }

    /// Serialize the full index (dimension, metric, entries and metadata).
    /// Vectors round-trip bit-for-bit because f32 values are widened exactly
    /// to f64 and parsed back.
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("format", Json::str(VECTOR_INDEX_FORMAT));
        o.set("dim", Json::int(self.dim as i64));
        o.set("metric", Json::str(self.metric.as_str()));
        let entries: Vec<Json> = self
            .entries
            .iter()
            .map(|e| {
                let mut je = Json::obj();
                je.set("id", Json::str(e.id.clone()));
                je.set("vector", vector_to_json(&e.vector));
                je.set("metadata", e.metadata.clone());
                je
            })
            .collect();
        o.set("entries", Json::Array(entries));
        o
    }

    /// Rebuild an index from [`VectorIndex::to_json`] output, validating
    /// every entry (dimension, finiteness, duplicate ids, metadata type).
    pub fn from_json(j: &Json) -> Result<VectorIndex> {
        let format = j
            .get("format")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AgentError::Invalid("vector index is missing 'format'".to_string()))?;
        if format != VECTOR_INDEX_FORMAT {
            return Err(AgentError::Invalid(format!(
                "unsupported vector index format '{}' (expected '{}')",
                format, VECTOR_INDEX_FORMAT
            )));
        }
        let dim_i = j
            .get("dim")
            .and_then(|v| v.as_i64())
            .ok_or_else(|| AgentError::Invalid("vector index is missing integer 'dim'".to_string()))?;
        if dim_i <= 0 || dim_i > 16_777_216 {
            return Err(AgentError::Invalid(format!(
                "invalid vector index dimension {}",
                dim_i
            )));
        }
        let dim = dim_i as usize;
        let metric_s = j
            .get("metric")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AgentError::Invalid("vector index is missing 'metric'".to_string()))?;
        let metric = Metric::parse(metric_s)?;
        let items = j
            .get("entries")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                AgentError::Invalid("vector index is missing 'entries' array".to_string())
            })?;
        let mut index = VectorIndex::new(dim, metric)?;
        for (i, item) in items.iter().enumerate() {
            let id = item
                .get("id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    AgentError::Invalid(format!("entries[{}] is missing string 'id'", i))
                })?;
            let vec_json = item.get("vector").ok_or_else(|| {
                AgentError::Invalid(format!("entries[{}] is missing 'vector'", i))
            })?;
            let vector = vector_from_json(vec_json, dim, &format!("entries[{}].vector", i))?;
            let metadata = item.get("metadata").cloned().unwrap_or(Json::Null);
            index.add(id, &vector, metadata)?;
        }
        Ok(index)
    }

    /// Persist the index as JSON, replacing `path` atomically.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        write_json_atomic(path.as_ref(), &self.to_json())
    }

    /// Load an index previously written by [`VectorIndex::save`].
    pub fn load(path: impl AsRef<Path>) -> Result<VectorIndex> {
        let json = read_json_file(path.as_ref(), "vector index")?;
        VectorIndex::from_json(&json)
    }
}
