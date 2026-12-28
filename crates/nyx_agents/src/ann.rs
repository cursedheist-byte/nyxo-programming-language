//! Approximate nearest-neighbour index (HNSW) over the same metrics, filters
//! and scoring rules as the exact [`crate::vector::VectorIndex`].
//!
//! The implementation is a from-scratch, zero-dependency Hierarchical
//! Navigable Small World graph:
//!
//! * Layer assignment uses SplitMix64 seeded by [`AnnConfig::seed`], so graph
//!   construction is deterministic for a given configuration and insertion
//!   sequence (and the RNG state is persisted, so continuing to insert after
//!   a reload produces the same graph as an uninterrupted build).
//! * Node slots are stable indices; deletion is a tombstone (deleted nodes
//!   remain in the graph as routing hops but are never returned).
//! * Insertion searches each visited layer with `ef_construction`, selects
//!   neighbours with the HNSW diversity heuristic, links both directions and
//!   prunes neighbours whose degree exceeds `2*M` on layer 0 or `M` above.
//! * Search greedily descends the upper layers then runs a beam search with
//!   `ef_search` on layer 0.  Metadata filters are evaluated only when
//!   collecting results: non-matching nodes are still traversed so filtered
//!   queries retain high recall.
//! * Query results are scored with the exact same f64-accumulated formulas
//!   as [`VectorIndex`] and ordered by `score descending, id ascending`.
//! * The full graph serializes to JSON ([`AnnIndex::to_json`],
//!   [`AnnIndex::save`]) and is validated on load; vectors round-trip
//!   bit-for-bit.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

use nyx_json::Json;

use crate::vector::{
    check_vector, dot_f64, normalize_metadata, norm_sq_f64, read_json_file, vector_from_json,
    vector_to_json, write_json_atomic, Filter, Metric, SearchHit,
};
use crate::{AgentError, Result};

/// Format tag written by [`AnnIndex::to_json`].
pub const ANN_INDEX_FORMAT: &str = "nyxo.ann_index.v1";

/// Hard cap on graph layers (prevents absurd levels from a pathological RNG
/// draw; with M >= 2 the probability of reaching 64 is negligible).
const MAX_LEVEL: usize = 63;

/// HNSW construction and search parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct AnnConfig {
    pub dim: usize,
    pub metric: Metric,
    /// Maximum neighbours per node on layers > 0.  Layer 0 keeps up to
    /// `2 * m` neighbours.
    pub m: usize,
    /// Beam width used while inserting a node.
    pub ef_construction: usize,
    /// Default beam width used by [`AnnIndex::search`].
    pub ef_search: usize,
    /// Seed for deterministic level generation.
    pub seed: u64,
}

impl AnnConfig {
    /// Defaults: `m = 16`, `ef_construction = 200`, `ef_search = 64`,
    /// `seed = 0x243F6A8885A308D3`.
    pub fn new(dim: usize, metric: Metric) -> AnnConfig {
        AnnConfig {
            dim,
            metric,
            m: 16,
            ef_construction: 200,
            ef_search: 64,
            seed: 0x243F_6A88_85A3_08D3,
        }
    }

    pub fn with_m(mut self, m: usize) -> AnnConfig {
        self.m = m;
        self
    }
    pub fn with_ef_construction(mut self, ef_construction: usize) -> AnnConfig {
        self.ef_construction = ef_construction;
        self
    }
    pub fn with_ef_search(mut self, ef_search: usize) -> AnnConfig {
        self.ef_search = ef_search;
        self
    }
    pub fn with_seed(mut self, seed: u64) -> AnnConfig {
        self.seed = seed;
        self
    }

    pub fn validate(&self) -> Result<()> {
        if self.dim == 0 || self.dim > 16_777_216 {
            return Err(AgentError::Invalid(format!(
                "ANN dimension must be between 1 and 16777216, got {}",
                self.dim
            )));
        }
        if self.m < 2 || self.m > 1024 {
            return Err(AgentError::Invalid(format!(
                "ANN m must be between 2 and 1024, got {}",
                self.m
            )));
        }
        if self.ef_construction == 0 || self.ef_construction > 100_000 {
            return Err(AgentError::Invalid(format!(
                "ANN ef_construction must be between 1 and 100000, got {}",
                self.ef_construction
            )));
        }
        if self.ef_search == 0 || self.ef_search > 100_000 {
            return Err(AgentError::Invalid(format!(
                "ANN ef_search must be between 1 and 100000, got {}",
                self.ef_search
            )));
        }
        Ok(())
    }

    fn max_conn(&self, layer: usize) -> usize {
        if layer == 0 {
            self.m * 2
        } else {
            self.m
        }
    }
}

struct Node {
    id: String,
    vector: Vec<f32>,
    norm_sq: f64,
    metadata: Json,
    level: usize,
    /// `neighbors[layer]` for `0..=level`.
    neighbors: Vec<Vec<u32>>,
    deleted: bool,
}

/// Ordered by `(dist, slot)` with smaller = better (closer / higher score).
#[derive(Clone, Copy, Debug)]
struct Candidate {
    dist: f64,
    slot: u32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.slot.cmp(&other.slot))
    }
}

struct Query<'a> {
    vector: &'a [f32],
    norm_sq: f64,
    metric: Metric,
}

/// Approximate nearest-neighbour index built on an HNSW graph.
pub struct AnnIndex {
    config: AnnConfig,
    nodes: Vec<Node>,
    id_to_slot: HashMap<String, usize>,
    entry: Option<u32>,
    max_level: usize,
    /// Number of live (non-deleted) nodes.
    active: usize,
    rng_state: u64,
}

impl AnnIndex {
    /// Create an empty index with default HNSW parameters.
    pub fn new(dim: usize, metric: Metric) -> Result<AnnIndex> {
        AnnIndex::with_config(AnnConfig::new(dim, metric))
    }

    /// Create an empty index with explicit parameters.
    pub fn with_config(config: AnnConfig) -> Result<AnnIndex> {
        config.validate()?;
        let seed = config.seed;
        Ok(AnnIndex {
            config,
            nodes: Vec::new(),
            id_to_slot: HashMap::new(),
            entry: None,
            max_level: 0,
            active: 0,
            rng_state: seed,
        })
    }

    pub fn config(&self) -> &AnnConfig {
        &self.config
    }
    pub fn dim(&self) -> usize {
        self.config.dim
    }
    pub fn metric(&self) -> Metric {
        self.config.metric
    }
    /// Number of live (non-deleted) vectors.
    pub fn len(&self) -> usize {
        self.active
    }
    pub fn is_empty(&self) -> bool {
        self.active == 0
    }
    /// True when `id` is live (deleted ids are not contained).
    pub fn contains(&self, id: &str) -> bool {
        self.id_to_slot.contains_key(id)
    }
    pub fn vector(&self, id: &str) -> Option<&[f32]> {
        self.id_to_slot
            .get(id)
            .map(|&slot| self.nodes[slot].vector.as_slice())
    }
    pub fn metadata(&self, id: &str) -> Option<&Json> {
        self.id_to_slot.get(id).map(|&slot| &self.nodes[slot].metadata)
    }
    /// Total allocated node slots, including tombstones left by deletions.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
    /// Number of tombstoned (deleted) nodes still present for routing.
    pub fn deleted_count(&self) -> usize {
        self.nodes.len() - self.active
    }
    /// Highest graph layer currently in use.
    pub fn max_level(&self) -> usize {
        self.max_level
    }

    /// Remove every node and reset the level RNG to the configured seed.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.id_to_slot.clear();
        self.entry = None;
        self.max_level = 0;
        self.active = 0;
        self.rng_state = self.config.seed;
    }

    fn next_random(&mut self) -> u64 {
        // SplitMix64
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn random_level(&mut self) -> usize {
        let r = self.next_random();
        // Uniform in (0, 1].
        let u = ((r >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        let ml = 1.0 / (self.config.m as f64).ln();
        let level = (-u.ln() * ml).floor();
        if !level.is_finite() || level <= 0.0 {
            0
        } else {
            (level as usize).min(MAX_LEVEL)
        }
    }

    fn score_query_node(&self, q: &Query, node: &Node) -> f32 {
        let dot = dot_f64(q.vector, &node.vector);
        match q.metric {
            Metric::Dot => dot as f32,
            Metric::Cosine => {
                if q.norm_sq == 0.0 || node.norm_sq == 0.0 {
                    0.0
                } else {
                    let c = dot / (q.norm_sq * node.norm_sq).sqrt();
                    c.clamp(-1.0, 1.0) as f32
                }
            }
            Metric::Euclidean => {
                let d2 = (q.norm_sq + node.norm_sq - 2.0 * dot).max(0.0);
                (-(d2.sqrt())) as f32
            }
        }
    }

    fn dist_slot(&self, q: &Query, slot: u32) -> f64 {
        -(self.score_query_node(q, &self.nodes[slot as usize]) as f64)
    }

    /// Distance-like value between two stored nodes (higher similarity =
    /// smaller value), matching the scoring rule of the index metric.
    fn node_distance(&self, a: u32, b: u32) -> f64 {
        let na = &self.nodes[a as usize];
        let nb = &self.nodes[b as usize];
        let dot = dot_f64(&na.vector, &nb.vector);
        let score = match self.config.metric {
            Metric::Dot => dot as f32,
            Metric::Cosine => {
                if na.norm_sq == 0.0 || nb.norm_sq == 0.0 {
                    0.0
                } else {
                    (dot / (na.norm_sq * nb.norm_sq).sqrt()).clamp(-1.0, 1.0) as f32
                }
            }
            Metric::Euclidean => {
                let d2 = (na.norm_sq + nb.norm_sq - 2.0 * dot).max(0.0);
                (-(d2.sqrt())) as f32
            }
        };
        -(score as f64)
    }

    /// Validate and insert a new live node.
    pub fn add(&mut self, id: impl Into<String>, vector: &[f32], metadata: Json) -> Result<()> {
        let id = id.into();
        if id.is_empty() {
            return Err(AgentError::Invalid(
                "vector id must not be empty".to_string(),
            ));
        }
        if self.id_to_slot.contains_key(&id) {
            return Err(AgentError::Invalid(format!(
                "vector id '{}' already exists in the index",
                id
            )));
        }
        check_vector(vector, self.config.dim)?;
        let metadata = normalize_metadata(metadata)?;
        self.insert_validated(id, vector, metadata);
        Ok(())
    }

    /// Insert or replace a vector; returns `true` when an existing live entry
    /// was replaced (the old node is tombstoned and a fresh node inserted).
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
        check_vector(vector, self.config.dim)?;
        let metadata = normalize_metadata(metadata)?;
        let existed = self.remove(&id);
        self.insert_validated(id, vector, metadata);
        Ok(existed)
    }

    /// Tombstone a vector.  Returns `true` when a live entry was removed.
    pub fn remove(&mut self, id: &str) -> bool {
        match self.id_to_slot.remove(id) {
            Some(slot) => {
                if !self.nodes[slot].deleted {
                    self.nodes[slot].deleted = true;
                    self.active -= 1;
                }
                true
            }
            None => false,
        }
    }

    fn insert_validated(&mut self, id: String, vector: &[f32], metadata: Json) {
        let level = self.random_level();
        let norm_sq = norm_sq_f64(vector);
        let query = Query {
            vector,
            norm_sq,
            metric: self.config.metric,
        };
        let slot = self.nodes.len() as u32;
        self.nodes.push(Node {
            id: id.clone(),
            vector: vector.to_vec(),
            norm_sq,
            metadata,
            level,
            neighbors: vec![Vec::new(); level + 1],
            deleted: false,
        });
        self.id_to_slot.insert(id, slot as usize);
        self.active += 1;

        let Some(mut ep) = self.entry else {
            self.entry = Some(slot);
            self.max_level = level;
            return;
        };
        let mut ep_dist = self.dist_slot(&query, ep);

        // Greedy descent through layers above the new node's level.
        if self.max_level > level {
            for layer in ((level + 1)..=self.max_level).rev() {
                loop {
                    let mut best = ep;
                    let mut best_dist = ep_dist;
                    let nbs = self.nodes[ep as usize]
                        .neighbors
                        .get(layer)
                        .map(|v| v.as_slice())
                        .unwrap_or(&[]);
                    for &nb in nbs {
                        let d = self.dist_slot(&query, nb);
                        if d < best_dist || (d == best_dist && nb < best) {
                            best = nb;
                            best_dist = d;
                        }
                    }
                    if best == ep {
                        break;
                    }
                    ep = best;
                    ep_dist = best_dist;
                }
            }
        }

        let top = level.min(self.max_level);
        let mut entry_candidate = Candidate {
            dist: ep_dist,
            slot: ep,
        };
        let mut marks = vec![0u32; self.nodes.len()];
        let mut generation = 0u32;
        for layer in (0..=top).rev() {
            generation += 1;
            let (closest, found) = self.search_layer(
                &query,
                entry_candidate,
                self.config.ef_construction,
                layer,
                &mut marks,
                generation,
                &|n: &Node| !n.deleted,
            );
            let selected = self.select_neighbors(&found, self.config.m);
            self.nodes[slot as usize].neighbors[layer] = selected.clone();
            let max_conn = self.config.max_conn(layer);
            for &nb in &selected {
                {
                    let list = &mut self.nodes[nb as usize].neighbors[layer];
                    if !list.contains(&slot) {
                        list.push(slot);
                    }
                }
                if self.nodes[nb as usize].neighbors[layer].len() > max_conn {
                    self.prune_neighbors(nb, layer, max_conn);
                }
            }
            entry_candidate = closest;
        }
        if level > self.max_level {
            self.entry = Some(slot);
            self.max_level = level;
        }
    }

    fn prune_neighbors(&mut self, slot: u32, layer: usize, max_conn: usize) {
        let selected = {
            let node = &self.nodes[slot as usize];
            let query = Query {
                vector: node.vector.as_slice(),
                norm_sq: node.norm_sq,
                metric: self.config.metric,
            };
            let mut cands: Vec<Candidate> = node.neighbors[layer]
                .iter()
                .filter(|&&nb| nb != slot)
                .map(|&nb| Candidate {
                    dist: self.dist_slot(&query, nb),
                    slot: nb,
                })
                .collect();
            cands.sort();
            cands.dedup_by_key(|c| c.slot);
            self.select_neighbors(&cands, max_conn)
        };
        self.nodes[slot as usize].neighbors[layer] = selected;
    }

    /// HNSW diversity heuristic: walk candidates from closest to farthest and
    /// keep one only when it is closer to the reference than to every already
    /// selected neighbour.  Unselected candidates are appended afterwards up
    /// to `m` so the degree target is met whenever enough candidates exist.
    fn select_neighbors(&self, candidates: &[Candidate], m: usize) -> Vec<u32> {
        let mut selected: Vec<u32> = Vec::with_capacity(m);
        let mut discarded: Vec<u32> = Vec::new();
        for c in candidates {
            if selected.len() >= m {
                break;
            }
            let mut diverse = true;
            for &r in &selected {
                if self.node_distance(c.slot, r) < c.dist {
                    diverse = false;
                    break;
                }
            }
            if diverse {
                selected.push(c.slot);
            } else {
                discarded.push(c.slot);
            }
        }
        for slot in discarded {
            if selected.len() >= m {
                break;
            }
            selected.push(slot);
        }
        selected
    }

    /// Beam search on one layer.  Returns `(closest visited overall,
    /// collected results sorted best-first)`.  `include` decides which nodes
    /// may enter the result set; nodes failing it are still traversed.
    #[allow(clippy::too_many_arguments)]
    fn search_layer<F>(
        &self,
        query: &Query,
        entry: Candidate,
        ef: usize,
        layer: usize,
        marks: &mut [u32],
        generation: u32,
        include: &F,
    ) -> (Candidate, Vec<Candidate>)
    where
        F: Fn(&Node) -> bool,
    {
        let ef = ef.max(1);
        let mut candidates: BinaryHeap<Reverse<Candidate>> = BinaryHeap::new();
        let mut results: BinaryHeap<Candidate> = BinaryHeap::new();
        let mut best = entry;
        if let Some(mark) = marks.get_mut(entry.slot as usize) {
            *mark = generation;
        }
        candidates.push(Reverse(entry));
        if include(&self.nodes[entry.slot as usize]) {
            results.push(entry);
        }
        while let Some(Reverse(c)) = candidates.pop() {
            if results.len() >= ef {
                if let Some(&worst) = results.peek() {
                    if c > worst {
                        break;
                    }
                }
            }
            let node = &self.nodes[c.slot as usize];
            let nbs = node
                .neighbors
                .get(layer)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            for &nb in nbs {
                let idx = nb as usize;
                if idx >= marks.len() || marks[idx] == generation {
                    continue;
                }
                marks[idx] = generation;
                let nb_node = &self.nodes[idx];
                let cand = Candidate {
                    dist: -(self.score_query_node(query, nb_node) as f64),
                    slot: nb,
                };
                if cand < best {
                    best = cand;
                }
                let worth_exploring = if results.len() < ef {
                    true
                } else {
                    results.peek().map_or(true, |worst| cand < *worst)
                };
                if worth_exploring {
                    candidates.push(Reverse(cand));
                    if include(nb_node) {
                        results.push(cand);
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }
        }
        let mut collected: Vec<Candidate> = results.into_vec();
        collected.sort();
        (best, collected)
    }

    fn greedy_descend(&self, query: &Query, mut ep: u32, mut ep_dist: f64, top_layer: usize) -> (u32, f64) {
        for layer in (1..=top_layer).rev() {
            loop {
                let mut best = ep;
                let mut best_dist = ep_dist;
                let nbs = self.nodes[ep as usize]
                    .neighbors
                    .get(layer)
                    .map(|v| v.as_slice())
                    .unwrap_or(&[]);
                for &nb in nbs {
                    let d = self.dist_slot(query, nb);
                    if d < best_dist || (d == best_dist && nb < best) {
                        best = nb;
                        best_dist = d;
                    }
                }
                if best == ep {
                    break;
                }
                ep = best;
                ep_dist = best_dist;
            }
        }
        (ep, ep_dist)
    }

    /// Search with the configured `ef_search`.
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchHit>> {
        self.search_with_ef(query, k, filter, self.config.ef_search)
    }

    /// Search with an explicit beam width `ef` (clamped to at least `k`).
    /// Larger `ef` trades latency for recall.
    pub fn search_with_ef(
        &self,
        query: &[f32],
        k: usize,
        filter: Option<&Filter>,
        ef: usize,
    ) -> Result<Vec<SearchHit>> {
        check_vector(query, self.config.dim)?;
        if k == 0 || self.active == 0 {
            return Ok(Vec::new());
        }
        let Some(mut ep) = self.entry else {
            return Ok(Vec::new());
        };
        let q = Query {
            vector: query,
            norm_sq: norm_sq_f64(query),
            metric: self.config.metric,
        };
        let mut ep_dist = self.dist_slot(&q, ep);
        if self.max_level > 0 {
            let (best, best_dist) = self.greedy_descend(&q, ep, ep_dist, self.max_level);
            ep = best;
            ep_dist = best_dist;
        }
        let ef_eff = ef.max(k).max(1);
        let mut marks = vec![0u32; self.nodes.len()];
        let entry = Candidate {
            dist: ep_dist,
            slot: ep,
        };
        let (_, collected) = self.search_layer(
            &q,
            entry,
            ef_eff,
            0,
            &mut marks,
            1,
            &|n: &Node| !n.deleted && filter.map_or(true, |f| f.matches(&n.metadata)),
        );
        let mut hits: Vec<SearchHit> = collected
            .into_iter()
            .filter_map(|c| {
                let n = &self.nodes[c.slot as usize];
                if n.deleted {
                    return None;
                }
                Some(SearchHit {
                    id: n.id.clone(),
                    score: self.score_query_node(&q, n),
                    metadata: n.metadata.clone(),
                })
            })
            .collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        hits.truncate(k);
        Ok(hits)
    }

    /// Run several queries with identical parameters.
    pub fn search_batch(
        &self,
        queries: &[Vec<f32>],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<Vec<SearchHit>>> {
        queries.iter().map(|q| self.search(q, k, filter)).collect()
    }

    // -----------------------------------------------------------------------
    // Persistence
    // -----------------------------------------------------------------------

    /// Serialize configuration, RNG state, entry point and the full graph.
    pub fn to_json(&self) -> Json {
        let mut cfg = Json::obj();
        cfg.set("dim", Json::int(self.config.dim as i64));
        cfg.set("metric", Json::str(self.config.metric.as_str()));
        cfg.set("m", Json::int(self.config.m as i64));
        cfg.set(
            "ef_construction",
            Json::int(self.config.ef_construction as i64),
        );
        cfg.set("ef_search", Json::int(self.config.ef_search as i64));
        // u64 values are stored as decimal strings so the full range survives
        // the i64-only JSON integer representation.
        cfg.set("seed", Json::str(self.config.seed.to_string()));

        let mut o = Json::obj();
        o.set("format", Json::str(ANN_INDEX_FORMAT));
        o.set("config", cfg);
        o.set("rng_state", Json::str(self.rng_state.to_string()));
        o.set(
            "entry",
            self.entry
                .map(|e| Json::int(e as i64))
                .unwrap_or(Json::Null),
        );
        o.set("max_level", Json::int(self.max_level as i64));
        o.set("active", Json::int(self.active as i64));
        let nodes: Vec<Json> = self
            .nodes
            .iter()
            .map(|n| {
                let mut jn = Json::obj();
                jn.set("id", Json::str(n.id.clone()));
                jn.set("vector", vector_to_json(&n.vector));
                jn.set("metadata", n.metadata.clone());
                jn.set("level", Json::int(n.level as i64));
                jn.set("deleted", Json::Bool(n.deleted));
                jn.set(
                    "neighbors",
                    Json::Array(
                        n.neighbors
                            .iter()
                            .map(|layer| {
                                Json::Array(
                                    layer.iter().map(|&s| Json::int(s as i64)).collect(),
                                )
                            })
                            .collect(),
                    ),
                );
                jn
            })
            .collect();
        o.set("nodes", Json::Array(nodes));
        o
    }

    /// Rebuild and validate an index from [`AnnIndex::to_json`] output.
    /// Rejects unknown formats, out-of-range neighbour indices, duplicate or
    /// self edges, degree-limit violations, duplicate live ids, inconsistent
    /// counts/levels and non-finite vectors.
    pub fn from_json(j: &Json) -> Result<AnnIndex> {
        let format = j
            .get("format")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AgentError::Invalid("ANN index is missing 'format'".to_string()))?;
        if format != ANN_INDEX_FORMAT {
            return Err(AgentError::Invalid(format!(
                "unsupported ANN index format '{}' (expected '{}')",
                format, ANN_INDEX_FORMAT
            )));
        }
        let cfg_json = j
            .get("config")
            .ok_or_else(|| AgentError::Invalid("ANN index is missing 'config'".to_string()))?;
        let cfg_dim = cfg_json
            .get("dim")
            .and_then(|v| v.as_i64())
            .ok_or_else(|| AgentError::Invalid("ANN config.dim must be an integer".to_string()))?;
        if cfg_dim <= 0 || cfg_dim > 16_777_216 {
            return Err(AgentError::Invalid(format!(
                "invalid ANN config.dim {}",
                cfg_dim
            )));
        }
        let metric = Metric::parse(
            cfg_json
                .get("metric")
                .and_then(|v| v.as_str())
                .ok_or_else(|| AgentError::Invalid("ANN config.metric must be a string".to_string()))?,
        )?;
        let read_pos_int = |key: &str| -> Result<usize> {
            let v = cfg_json
                .get(key)
                .and_then(|v| v.as_i64())
                .ok_or_else(|| {
                    AgentError::Invalid(format!("ANN config.{} must be an integer", key))
                })?;
            if v <= 0 {
                return Err(AgentError::Invalid(format!(
                    "ANN config.{} must be positive",
                    key
                )));
            }
            Ok(v as usize)
        };
        let m = read_pos_int("m")?;
        let ef_construction = read_pos_int("ef_construction")?;
        let ef_search = read_pos_int("ef_search")?;
        let seed = parse_u64_json(cfg_json.get("seed"), "ANN config.seed")?;
        let config = AnnConfig {
            dim: cfg_dim as usize,
            metric,
            m,
            ef_construction,
            ef_search,
            seed,
        };
        config.validate()?;
        let rng_state = parse_u64_json(j.get("rng_state"), "ANN rng_state")?;

        let node_items = j
            .get("nodes")
            .and_then(|v| v.as_array())
            .ok_or_else(|| AgentError::Invalid("ANN index is missing 'nodes' array".to_string()))?;
        if node_items.len() > u32::MAX as usize {
            return Err(AgentError::Invalid("ANN index has too many nodes".to_string()));
        }
        let total = node_items.len();

        let mut nodes: Vec<Node> = Vec::with_capacity(total);
        for (i, item) in node_items.iter().enumerate() {
            let id = item
                .get("id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    AgentError::Invalid(format!("ANN nodes[{}] has invalid 'id'", i))
                })?
                .to_string();
            let vec_json = item.get("vector").ok_or_else(|| {
                AgentError::Invalid(format!("ANN nodes[{}] is missing 'vector'", i))
            })?;
            let vector = vector_from_json(vec_json, config.dim, &format!("ANN nodes[{}].vector", i))?;
            let metadata = normalize_metadata(item.get("metadata").cloned().unwrap_or(Json::Null))
                .map_err(|e| AgentError::Invalid(format!("ANN nodes[{}]: {}", i, e)))?;
            let level_i = item
                .get("level")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| {
                    AgentError::Invalid(format!("ANN nodes[{}] is missing integer 'level'", i))
                })?;
            if level_i < 0 || level_i as usize > MAX_LEVEL {
                return Err(AgentError::Invalid(format!(
                    "ANN nodes[{}].level {} out of range",
                    i, level_i
                )));
            }
            let level = level_i as usize;
            let deleted = item
                .get("deleted")
                .and_then(|v| v.as_bool())
                .ok_or_else(|| {
                    AgentError::Invalid(format!("ANN nodes[{}] is missing boolean 'deleted'", i))
                })?;
            let layer_items = item
                .get("neighbors")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    AgentError::Invalid(format!("ANN nodes[{}] is missing 'neighbors'", i))
                })?;
            if layer_items.len() != level + 1 {
                return Err(AgentError::Invalid(format!(
                    "ANN nodes[{}] has {} neighbor layers but level {} requires {}",
                    i,
                    layer_items.len(),
                    level,
                    level + 1
                )));
            }
            let mut neighbors: Vec<Vec<u32>> = Vec::with_capacity(level + 1);
            for (layer, layer_json) in layer_items.iter().enumerate() {
                let arr = layer_json.as_array().ok_or_else(|| {
                    AgentError::Invalid(format!(
                        "ANN nodes[{}].neighbors[{}] must be an array",
                        i, layer
                    ))
                })?;
                if arr.len() > config.max_conn(layer) {
                    return Err(AgentError::Invalid(format!(
                        "ANN nodes[{}].neighbors[{}] has degree {} above limit {}",
                        i,
                        layer,
                        arr.len(),
                        config.max_conn(layer)
                    )));
                }
                let mut list: Vec<u32> = Vec::with_capacity(arr.len());
                for (pos, nb) in arr.iter().enumerate() {
                    let idx = nb.as_i64().ok_or_else(|| {
                        AgentError::Invalid(format!(
                            "ANN nodes[{}].neighbors[{}][{}] must be an integer",
                            i, layer, pos
                        ))
                    })?;
                    if idx < 0 || idx as usize >= total {
                        return Err(AgentError::Invalid(format!(
                            "ANN nodes[{}].neighbors[{}][{}] = {} is out of range",
                            i, layer, pos, idx
                        )));
                    }
                    if idx as usize == i {
                        return Err(AgentError::Invalid(format!(
                            "ANN nodes[{}].neighbors[{}] contains a self-loop",
                            i, layer
                        )));
                    }
                    if list.contains(&(idx as u32)) {
                        return Err(AgentError::Invalid(format!(
                            "ANN nodes[{}].neighbors[{}] contains duplicate neighbour {}",
                            i, layer, idx
                        )));
                    }
                    list.push(idx as u32);
                }
                neighbors.push(list);
            }
            nodes.push(Node {
                id,
                norm_sq: norm_sq_f64(&vector),
                vector,
                metadata,
                level,
                neighbors,
                deleted,
            });
        }

        let declared_active = j
            .get("active")
            .and_then(|v| v.as_i64())
            .ok_or_else(|| AgentError::Invalid("ANN index is missing integer 'active'".to_string()))?;
        if declared_active < 0 || declared_active as usize > total {
            return Err(AgentError::Invalid(format!(
                "ANN index 'active' {} is out of range",
                declared_active
            )));
        }
        let max_level_decl = j
            .get("max_level")
            .and_then(|v| v.as_i64())
            .ok_or_else(|| AgentError::Invalid("ANN index is missing integer 'max_level'".to_string()))?;
        if max_level_decl < 0 || max_level_decl as usize > MAX_LEVEL {
            return Err(AgentError::Invalid(format!(
                "ANN index 'max_level' {} is out of range",
                max_level_decl
            )));
        }
        let max_level = max_level_decl as usize;

        let entry = match j.get("entry") {
            Some(v) if v.is_null() => None,
            Some(v) => {
                let e = v.as_i64().ok_or_else(|| {
                    AgentError::Invalid("ANN index 'entry' must be an integer or null".to_string())
                })?;
                if e < 0 || e as usize >= total {
                    return Err(AgentError::Invalid(format!(
                        "ANN index entry {} is out of range",
                        e
                    )));
                }
                Some(e as u32)
            }
            None => {
                return Err(AgentError::Invalid(
                    "ANN index is missing 'entry'".to_string(),
                ))
            }
        };

        let mut id_to_slot: HashMap<String, usize> = HashMap::new();
        let mut active = 0usize;
        let mut max_level_seen = 0usize;
        for (i, node) in nodes.iter().enumerate() {
            if node.level > max_level_seen {
                max_level_seen = node.level;
            }
            if !node.deleted {
                if id_to_slot.insert(node.id.clone(), i).is_some() {
                    return Err(AgentError::Invalid(format!(
                        "ANN index has duplicate live id '{}'",
                        node.id
                    )));
                }
                active += 1;
            }
        }
        if active != declared_active as usize {
            return Err(AgentError::Invalid(format!(
                "ANN index declares {} active nodes but contains {}",
                declared_active, active
            )));
        }
        if total == 0 {
            if entry.is_some() || max_level != 0 || active != 0 {
                return Err(AgentError::Invalid(
                    "empty ANN index must have null entry, max_level 0 and active 0".to_string(),
                ));
            }
        } else {
            if max_level_seen != max_level {
                return Err(AgentError::Invalid(format!(
                    "ANN index max_level {} does not match highest node level {}",
                    max_level, max_level_seen
                )));
            }
            let e = entry.ok_or_else(|| {
                AgentError::Invalid("non-empty ANN index must have an entry point".to_string())
            })?;
            if nodes[e as usize].level != max_level {
                return Err(AgentError::Invalid(format!(
                    "ANN entry point {} is on level {} but max_level is {}",
                    e, nodes[e as usize].level, max_level
                )));
            }
        }

        Ok(AnnIndex {
            config,
            nodes,
            id_to_slot,
            entry,
            max_level,
            active,
            rng_state,
        })
    }

    /// Persist the index as JSON, replacing `path` atomically.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        write_json_atomic(path.as_ref(), &self.to_json())
    }

    /// Load an index previously written by [`AnnIndex::save`].
    pub fn load(path: impl AsRef<Path>) -> Result<AnnIndex> {
        let json = read_json_file(path.as_ref(), "ANN index")?;
        AnnIndex::from_json(&json)
    }
}

fn parse_u64_json(v: Option<&Json>, what: &str) -> Result<u64> {
    match v {
        Some(Json::Str(s)) => s
            .parse::<u64>()
            .map_err(|_| AgentError::Invalid(format!("{} is not a valid unsigned integer", what))),
        Some(Json::Int(n)) if *n >= 0 => Ok(*n as u64),
        _ => Err(AgentError::Invalid(format!(
            "{} must be an unsigned integer",
            what
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_validation() {
        assert!(AnnConfig::new(4, Metric::Cosine).validate().is_ok());
        assert!(AnnConfig::new(0, Metric::Cosine).validate().is_err());
        assert!(AnnConfig::new(4, Metric::Cosine).with_m(1).validate().is_err());
        assert!(AnnConfig::new(4, Metric::Cosine)
            .with_ef_search(0)
            .validate()
            .is_err());
        assert!(AnnConfig::new(4, Metric::Cosine)
            .with_ef_construction(0)
            .validate()
            .is_err());
    }

    #[test]
    fn deterministic_levels_and_empty_index() {
        let mut a = AnnIndex::new(4, Metric::Cosine).unwrap();
        let mut b = AnnIndex::new(4, Metric::Cosine).unwrap();
        assert!(a.is_empty());
        assert_eq!(a.len(), 0);
        assert_eq!(a.max_level(), 0);
        assert!(a.search(&[1.0, 0.0, 0.0, 0.0], 5, None).unwrap().is_empty());
        for i in 0..32 {
            let v = [i as f32, 1.0, (i % 3) as f32, 0.5];
            a.add(format!("v{}", i), &v, Json::obj()).unwrap();
            b.add(format!("v{}", i), &v, Json::obj()).unwrap();
        }
        assert_eq!(a.to_json().stringify(), b.to_json().stringify());
        assert_eq!(a.len(), 32);
    }
}
