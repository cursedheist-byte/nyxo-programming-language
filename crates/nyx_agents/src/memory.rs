//! Retrieval-backed agent memory: remembered facts are embedded, indexed and
//! recalled by relevance.  Bounded size with oldest-first eviction.

use std::collections::VecDeque;

use nyx_json::Json;

use crate::chunk::Chunk;
use crate::embed::{Embedder, HashingEmbedder};
use crate::retriever::Retriever;
use crate::{AgentError, Result};

#[derive(Clone, Debug, PartialEq)]
pub struct MemoryEntry {
    pub id: String,
    pub content: String,
    pub metadata: Json,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MemoryHit {
    pub entry: MemoryEntry,
    pub score: f32,
}

pub struct MemoryStore {
    retriever: Retriever,
    order: VecDeque<String>,
    next_id: u64,
    max_entries: usize,
}

impl MemoryStore {
    /// Hashing-embedding memory with `dim`-dimensional vectors and at most
    /// `max_entries` entries (oldest evicted first).
    pub fn new(dim: usize, max_entries: usize) -> Result<MemoryStore> {
        let embedder = Box::new(HashingEmbedder::new(dim)?);
        MemoryStore::with_embedder(embedder, max_entries)
    }

    pub fn with_embedder(embedder: Box<dyn Embedder>, max_entries: usize) -> Result<MemoryStore> {
        if max_entries == 0 {
            return Err(AgentError::Invalid(
                "memory capacity (max_entries) must be positive".to_string(),
            ));
        }
        Ok(MemoryStore {
            retriever: Retriever::new(embedder)?,
            order: VecDeque::new(),
            next_id: 0,
            max_entries,
        })
    }

    pub fn len(&self) -> usize {
        self.order.len()
    }
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }
    pub fn capacity(&self) -> usize {
        self.max_entries
    }

    pub fn clear(&mut self) {
        self.retriever.clear();
        self.order.clear();
    }

    /// Store `content`; returns its generated id (`mem-<n>`).
    pub fn remember(&mut self, content: &str, metadata: Json) -> Result<String> {
        if content.trim().is_empty() {
            return Err(AgentError::Invalid(
                "cannot remember empty content".to_string(),
            ));
        }
        while self.order.len() >= self.max_entries {
            if let Some(old) = self.order.pop_front() {
                self.retriever.remove_document(&old);
            }
        }
        let id = format!("mem-{}", self.next_id);
        self.next_id += 1;
        let chunk = Chunk {
            doc_id: id.clone(),
            index: 0,
            text: content.to_string(),
            metadata,
        };
        self.retriever.index_chunk(chunk)?;
        self.order.push_back(id.clone());
        Ok(id)
    }

    /// Recall the `k` most relevant memories for `query`.
    pub fn recall(&self, query: &str, k: usize) -> Result<Vec<MemoryHit>> {
        let hits = self.retriever.search(query, k, None)?;
        Ok(hits
            .into_iter()
            .map(|r| MemoryHit {
                entry: MemoryEntry {
                    id: r.chunk.doc_id,
                    content: r.chunk.text,
                    metadata: r.chunk.metadata,
                },
                score: r.score,
            })
            .collect())
    }

    /// All entries in insertion order.
    pub fn entries(&self) -> Vec<MemoryEntry> {
        self.order
            .iter()
            .filter_map(|id| {
                self.retriever.get_chunk(id, 0).map(|c| MemoryEntry {
                    id: c.doc_id.clone(),
                    content: c.text.clone(),
                    metadata: c.metadata.clone(),
                })
            })
            .collect()
    }
}
