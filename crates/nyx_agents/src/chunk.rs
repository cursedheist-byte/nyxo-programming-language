//! Document chunking strategies: fixed character windows with overlap, word
//! windows, paragraph packing and heading-aware Markdown chunking.

use nyx_json::Json;

use crate::data::Document;
use crate::{AgentError, Result};

#[derive(Clone, Debug, PartialEq)]
pub struct Chunk {
    pub doc_id: String,
    /// Zero-based index of this chunk within its document.
    pub index: usize,
    pub text: String,
    pub metadata: Json,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ChunkStrategy {
    /// Character windows of `size_chars` with `overlap_chars` overlap.
    Fixed {
        size_chars: usize,
        overlap_chars: usize,
    },
    /// Word windows of `max_words` with `overlap_words` overlap.
    Words {
        max_words: usize,
        overlap_words: usize,
    },
    /// Pack whole paragraphs (separated by blank lines) up to `max_chars`;
    /// oversized paragraphs are hard-split.
    Paragraphs { max_chars: usize },
    /// Split at Markdown headings (outside code fences), keeping each section
    /// together when it fits and packing small sections up to `max_chars`.
    Markdown { max_chars: usize },
}

impl ChunkStrategy {
    pub fn validate(&self) -> Result<()> {
        match self {
            ChunkStrategy::Fixed {
                size_chars,
                overlap_chars,
            } => {
                if *size_chars == 0 {
                    return Err(AgentError::Invalid(
                        "size_chars must be positive".to_string(),
                    ));
                }
                if overlap_chars >= size_chars {
                    return Err(AgentError::Invalid(format!(
                        "overlap_chars ({}) must be smaller than size_chars ({})",
                        overlap_chars, size_chars
                    )));
                }
            }
            ChunkStrategy::Words {
                max_words,
                overlap_words,
            } => {
                if *max_words == 0 {
                    return Err(AgentError::Invalid(
                        "max_words must be positive".to_string(),
                    ));
                }
                if overlap_words >= max_words {
                    return Err(AgentError::Invalid(format!(
                        "overlap_words ({}) must be smaller than max_words ({})",
                        overlap_words, max_words
                    )));
                }
            }
            ChunkStrategy::Paragraphs { max_chars } | ChunkStrategy::Markdown { max_chars } => {
                if *max_chars == 0 {
                    return Err(AgentError::Invalid(
                        "max_chars must be positive".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

fn push_chunk(out: &mut Vec<String>, text: &str) {
    let t = text.trim();
    if !t.is_empty() {
        out.push(t.to_string());
    }
}

fn split_fixed(text: &str, size_chars: usize, overlap_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    if text.is_empty() {
        return out;
    }
    let boundaries: Vec<usize> = text
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(text.len()))
        .collect();
    let total = boundaries.len() - 1;
    let step = size_chars - overlap_chars;
    let mut start = 0usize;
    while start < total {
        let end = (start + size_chars).min(total);
        push_chunk(&mut out, &text[boundaries[start]..boundaries[end]]);
        if end == total {
            break;
        }
        start += step;
    }
    out
}

fn split_words(text: &str, max_words: usize, overlap_words: usize) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut out = Vec::new();
    if words.is_empty() {
        return out;
    }
    let step = max_words - overlap_words;
    let mut start = 0usize;
    while start < words.len() {
        let end = (start + max_words).min(words.len());
        push_chunk(&mut out, &words[start..end].join(" "));
        if end == words.len() {
            break;
        }
        start += step;
    }
    out
}

fn paragraphs(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur: Vec<&str> = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            if !cur.is_empty() {
                let p = cur.join("\n");
                let t = p.trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                }
                cur.clear();
            }
        } else {
            cur.push(line.trim_end());
        }
    }
    if !cur.is_empty() {
        let p = cur.join("\n");
        let t = p.trim();
        if !t.is_empty() {
            out.push(t.to_string());
        }
    }
    out
}

fn split_paragraphs(text: &str, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let flush = |current: &mut String, out: &mut Vec<String>| {
        if !current.trim().is_empty() {
            out.push(current.trim().to_string());
        }
        current.clear();
    };
    for para in paragraphs(text) {
        let plen = char_len(&para);
        if plen > max_chars {
            flush(&mut current, &mut out);
            out.extend(split_fixed(&para, max_chars, 0));
        } else if current.is_empty() {
            current = para;
        } else if char_len(&current) + 2 + plen <= max_chars {
            current.push_str("\n\n");
            current.push_str(&para);
        } else {
            flush(&mut current, &mut out);
            current = para;
        }
    }
    flush(&mut current, &mut out);
    out
}

fn markdown_sections(text: &str) -> Vec<String> {
    let mut sections: Vec<String> = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    let mut in_fence = false;
    let flush = |current: &mut Vec<&str>, sections: &mut Vec<String>| {
        if !current.is_empty() {
            let s = current.join("\n");
            let t = s.trim();
            if !t.is_empty() {
                sections.push(t.to_string());
            }
            current.clear();
        }
    };
    for line in text.lines() {
        let trimmed = line.trim_start();
        let is_fence = trimmed.starts_with("```") || trimmed.starts_with("~~~");
        let is_heading = !in_fence
            && !is_fence
            && trimmed.starts_with('#')
            && trimmed
                .trim_start_matches('#')
                .starts_with(|c: char| c == ' ' || c == '\t');
        if is_heading && !current.is_empty() {
            flush(&mut current, &mut sections);
        }
        if is_fence {
            in_fence = !in_fence;
        }
        current.push(line);
    }
    flush(&mut current, &mut sections);
    // split_markdown returns strings; keep closure borrow rules happy.
    sections
}

fn split_markdown(text: &str, max_chars: usize) -> Vec<String> {
    let sections = markdown_sections(text);
    let mut units: Vec<String> = Vec::new();
    for sec in sections {
        if char_len(&sec) <= max_chars {
            units.push(sec);
        } else {
            units.extend(split_paragraphs(&sec, max_chars));
        }
    }
    let mut out = Vec::new();
    let mut current = String::new();
    for unit in units {
        if current.is_empty() {
            current = unit;
        } else if char_len(&current) + 2 + char_len(&unit) <= max_chars {
            current.push_str("\n\n");
            current.push_str(&unit);
        } else {
            out.push(std::mem::take(&mut current));
            current = unit;
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

fn chunk_texts(text: &str, strategy: &ChunkStrategy) -> Result<Vec<String>> {
    strategy.validate()?;
    Ok(match strategy {
        ChunkStrategy::Fixed {
            size_chars,
            overlap_chars,
        } => split_fixed(text, *size_chars, *overlap_chars),
        ChunkStrategy::Words {
            max_words,
            overlap_words,
        } => split_words(text, *max_words, *overlap_words),
        ChunkStrategy::Paragraphs { max_chars } => split_paragraphs(text, *max_chars),
        ChunkStrategy::Markdown { max_chars } => split_markdown(text, *max_chars),
    })
}

/// Chunk one document.  Empty (or whitespace-only) documents produce no chunks.
pub fn chunk_text(doc: &Document, strategy: &ChunkStrategy) -> Result<Vec<Chunk>> {
    let texts = chunk_texts(&doc.text, strategy)?;
    Ok(texts
        .into_iter()
        .enumerate()
        .map(|(index, text)| Chunk {
            doc_id: doc.id.clone(),
            index,
            text,
            metadata: doc.metadata.clone(),
        })
        .collect())
}

/// Chunk many documents, continuing chunk indices per document.
pub fn chunk_documents(docs: &[Document], strategy: &ChunkStrategy) -> Result<Vec<Chunk>> {
    strategy.validate()?;
    let mut out = Vec::new();
    for doc in docs {
        out.extend(chunk_text(doc, strategy)?);
    }
    Ok(out)
}
