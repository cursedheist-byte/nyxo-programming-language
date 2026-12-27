//! Embed → chunk → index → search → context construction (RAG pipeline).

use std::collections::HashMap;

use crate::chunk::{chunk_documents, Chunk, ChunkStrategy};
use crate::data::Document;
use crate::embed::Embedder;
use crate::vector::{Filter, Metric, SearchHit, VectorIndex};
use crate::{AgentError, Result};

/// Injective index key for a chunk of `doc_id`.
pub fn chunk_key(doc_id: &str, index: usize) -> String {
    format!("{}:{}:{}", doc_id.len(), doc_id, index)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Retrieved {
    pub chunk: Chunk,
    pub score: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ContextSource {
    /// 1-based citation marker used in [`RetrievalContext::text`].
    pub marker: usize,
    pub doc_id: String,
    pub chunk_index: usize,
    pub score: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RetrievalContext {
    /// Prompt-ready context blocks: `[n] doc_id (chunk k, score s)\ntext`.
    pub text: String,
    pub sources: Vec<ContextSource>,
    pub chars: usize,
    /// True when at least one retrieved chunk was omitted to respect the
    /// character budget.
    pub truncated: bool,
}

pub struct Retriever {
    embedder: Box<dyn Embedder>,
    index: VectorIndex,
    chunks: HashMap<String, Chunk>,
}

impl Retriever {
    pub fn new(embedder: Box<dyn Embedder>) -> Result<Retriever> {
        Retriever::with_metric(embedder, Metric::Cosine)
    }

    pub fn with_metric(embedder: Box<dyn Embedder>, metric: Metric) -> Result<Retriever> {
        let dim = embedder.dim();
        let index = VectorIndex::new(dim, metric)?;
        Ok(Retriever {
            embedder,
            index,
            chunks: HashMap::new(),
        })
    }

    pub fn embedder(&self) -> &dyn Embedder {
        self.embedder.as_ref()
    }
    pub fn len(&self) -> usize {
        self.chunks.len()
    }
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }
    pub fn metric(&self) -> Metric {
        self.index.metric()
    }
    pub fn dim(&self) -> usize {
        self.index.dim()
    }
    pub fn index(&self) -> &VectorIndex {
        &self.index
    }
    pub fn get_chunk(&self, doc_id: &str, index: usize) -> Option<&Chunk> {
        self.chunks.get(&chunk_key(doc_id, index))
    }
    pub fn clear(&mut self) {
        self.index.clear();
        self.chunks.clear();
    }

    /// Embed and index one chunk.  Duplicate document/chunk keys are rejected.
    pub fn index_chunk(&mut self, chunk: Chunk) -> Result<String> {
        let key = chunk_key(&chunk.doc_id, chunk.index);
        if self.chunks.contains_key(&key) {
            return Err(AgentError::Invalid(format!(
                "chunk {}#{} is already indexed",
                chunk.doc_id, chunk.index
            )));
        }
        let vec = self.embedder.embed(&chunk.text);
        self.index.add(key.clone(), &vec, chunk.metadata.clone())?;
        self.chunks.insert(key.clone(), chunk);
        Ok(key)
    }

    /// Embed and index a batch of chunks.  All-or-nothing: duplicate keys are
    /// rejected before anything is added.
    pub fn index_chunks(&mut self, chunks: &[Chunk]) -> Result<usize> {
        let mut seen = std::collections::HashSet::new();
        for c in chunks {
            let key = chunk_key(&c.doc_id, c.index);
            if self.chunks.contains_key(&key) || !seen.insert(key) {
                return Err(AgentError::Invalid(format!(
                    "chunk {}#{} is already indexed",
                    c.doc_id, c.index
                )));
            }
        }
        if chunks.is_empty() {
            return Ok(0);
        }
        let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
        let vectors = self.embedder.embed_batch(&texts);
        if vectors.len() != chunks.len() {
            return Err(AgentError::Vector(
                "embedder returned a different number of vectors than inputs".to_string(),
            ));
        }
        for (c, v) in chunks.iter().zip(vectors.iter()) {
            let key = chunk_key(&c.doc_id, c.index);
            self.index.add(key.clone(), v, c.metadata.clone())?;
            self.chunks.insert(key, c.clone());
        }
        Ok(chunks.len())
    }

    /// Chunk documents with `strategy` and index every chunk.
    pub fn index_documents(
        &mut self,
        docs: &[Document],
        strategy: &ChunkStrategy,
    ) -> Result<usize> {
        let chunks = chunk_documents(docs, strategy)?;
        self.index_chunks(&chunks)
    }

    /// Remove all chunks belonging to `doc_id`; returns the number removed.
    pub fn remove_document(&mut self, doc_id: &str) -> usize {
        let keys: Vec<String> = self
            .chunks
            .iter()
            .filter(|(_, c)| c.doc_id == doc_id)
            .map(|(k, _)| k.clone())
            .collect();
        for k in &keys {
            self.index.remove(k);
            self.chunks.remove(k);
        }
        keys.len()
    }

    /// Semantic (similarity) search returning the best `k` chunks.
    pub fn search(&self, query: &str, k: usize, filter: Option<&Filter>) -> Result<Vec<Retrieved>> {
        let q = self.embedder.embed(query);
        let hits: Vec<SearchHit> = self.index.search(&q, k, filter)?;
        let mut out = Vec::with_capacity(hits.len());
        for h in hits {
            if let Some(chunk) = self.chunks.get(&h.id) {
                out.push(Retrieved {
                    chunk: chunk.clone(),
                    score: h.score,
                });
            }
        }
        Ok(out)
    }

    /// Retrieve and assemble a prompt context under a character budget.
    /// Chunks are considered in rank order; the first chunk that does not fit
    /// ends assembly (so relevance ordering is preserved) and marks the
    /// context as truncated.
    pub fn build_context(
        &self,
        query: &str,
        k: usize,
        max_chars: usize,
        filter: Option<&Filter>,
    ) -> Result<RetrievalContext> {
        let hits = self.search(query, k, filter)?;
        let mut blocks: Vec<String> = Vec::new();
        let mut sources: Vec<ContextSource> = Vec::new();
        let mut used = 0usize;
        let mut truncated = false;
        for hit in hits {
            let marker = blocks.len() + 1;
            let block = format!(
                "[{}] {} (chunk {}, score {:.4})\n{}",
                marker, hit.chunk.doc_id, hit.chunk.index, hit.score, hit.chunk.text
            );
            let block_chars = block.chars().count();
            let added = block_chars + if blocks.is_empty() { 0 } else { 1 };
            if used + added > max_chars {
                truncated = true;
                break;
            }
            used += added;
            blocks.push(block);
            sources.push(ContextSource {
                marker,
                doc_id: hit.chunk.doc_id,
                chunk_index: hit.chunk.index,
                score: hit.score,
            });
        }
        Ok(RetrievalContext {
            text: blocks.join("\n"),
            sources,
            chars: used,
            truncated,
        })
    }
}
