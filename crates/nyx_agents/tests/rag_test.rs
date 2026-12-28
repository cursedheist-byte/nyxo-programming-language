mod common;

use std::fs;

use common::temp_dir;
use nyx_agents::chunk::{chunk_documents, chunk_text, Chunk, ChunkStrategy};
use nyx_agents::data::{
    batch_documents, documents_from_json, load_csv_file, load_csv_file_with, load_json_file,
    load_jsonl_file, normalize_whitespace, parse_csv, parse_csv_records, parse_csv_with,
    parse_jsonl, preprocess_text, Document, DocumentStream,
};
use nyx_agents::embed::{tokenize_words, Embedder, HashingEmbedder};
use nyx_agents::memory::{MemoryHit, MemoryStore};
use nyx_agents::retriever::{chunk_key, RetrievalContext, Retrieved, Retriever};
use nyx_agents::vector::{Filter, Metric, VectorIndex};
use nyx_agents::AgentError;
use nyx_json::Json;

fn j(s: &str) -> Json {
    Json::parse(s).unwrap()
}

// ---------------------------------------------------------------------------
// Datasets
// ---------------------------------------------------------------------------

#[test]
fn document_json_and_jsonl_loading() {
    let doc = Document::new("d1", "hello world");
    assert_eq!(doc.metadata, Json::obj());
    assert!(doc.metadata_str("missing").is_none());
    let doc = doc.with_metadata(j(r#"{"lang":"en","n":2}"#));
    assert_eq!(doc.metadata_str("lang"), Some("en"));
    assert_eq!(doc.metadata_str("n"), None);
    let round = Document::from_json(&doc.to_json()).unwrap();
    assert_eq!(round, doc);
    assert_eq!(
        doc.to_json(),
        j(r#"{"id":"d1","text":"hello world","metadata":{"lang":"en","n":2}}"#)
    );

    // Array form with default ids (`doc-<i>`), metadata optional.
    let docs = documents_from_json(&j(
        r#"[{"text":"text a"},{"id":"b","text":"text b"},{"text":"text c","metadata":{"k":1}}]"#,
    ))
    .unwrap();
    assert_eq!(docs.len(), 3);
    assert_eq!(docs[0].id, "doc-0");
    assert_eq!(docs[0].text, "text a");
    assert_eq!(docs[0].metadata, Json::obj());
    assert_eq!(docs[1].id, "b");
    assert_eq!(docs[1].text, "text b");
    assert_eq!(docs[2].id, "doc-2");
    assert_eq!(docs[2].metadata.get("k").unwrap().as_i64(), Some(1));
    // A single document object is accepted and gets a default id.
    let solo = documents_from_json(&j(r#"{"text":"solo"}"#)).unwrap();
    assert_eq!(solo.len(), 1);
    assert_eq!(solo[0].id, "doc-0");
    assert_eq!(solo[0].text, "solo");
    // An empty id falls back to the default id.
    let docs = documents_from_json(&j(r#"[{"text":"x","id":""}]"#)).unwrap();
    assert_eq!(docs[0].id, "doc-0");

    // Invalid shapes.
    for bad in [
        r#"{"a": 5}"#,
        r#"{"a": {"text": 5}}"#,
        r#"{"a": {"text": "x", "metadata": [1]}}"#,
        r#"{"text": 5}"#,
        r#"{"text": "x", "metadata": [1, 2]}"#,
        r#"{"text": "x", "metadata": "no"}"#,
        r#"5"#,
        r#"["one", "two"]"#,
        r#"["one", {"text":"two"}]"#,
        r#"[1]"#,
    ] {
        assert!(
            documents_from_json(&Json::parse(bad).unwrap()).is_err(),
            "{} should fail",
            bad
        );
    }

    // JSONL parsing: blank lines skipped, missing ids auto-assigned, metadata optional.
    let jsonl = "\n{\"id\":\"1\",\"text\":\"first\",\"metadata\":{\"src\":\"a\"}}\n\n{\"text\":\"second\"}\n{\"text\":\"third\",\"id\":\"3\"}\n";
    let docs = parse_jsonl(jsonl).unwrap();
    assert_eq!(docs.len(), 3);
    assert_eq!(docs[0].text, "first");
    assert_eq!(docs[0].metadata.get("src").unwrap().as_str(), Some("a"));
    assert_eq!(docs[1].text, "second");
    assert_eq!(docs[1].id, "doc-1");
    assert_eq!(docs[2].id, "3");
    // Errors carry the line number.
    let e = parse_jsonl("{\"text\":\"ok\"}\nnot json\n").unwrap_err();
    assert!(matches!(e, AgentError::Json(_)));
    assert!(e.to_string().contains("line 2"), "{}", e);
    let e = parse_jsonl("{\"text\":\"ok\"}\n{\"text\":5}\n").unwrap_err();
    assert!(e.to_string().contains("line 2"), "{}", e);
    assert!(matches!(e, AgentError::Invalid(_)));

    // Files: JSON, JSONL and streaming batches.
    let dir = temp_dir("data_files");
    fs::write(
        dir.join("docs.json"),
        r#"[{"id":"a","text":"alpha"},{"id":"b","text":"beta"}]"#,
    )
    .unwrap();
    let docs = load_json_file(dir.join("docs.json")).unwrap();
    assert_eq!(docs.len(), 2);
    fs::write(
        dir.join("docs.jsonl"),
        "{\"text\":\"one\"}\n{\"text\":\"two\"}\n{\"text\":\"three\"}\n",
    )
    .unwrap();
    let docs = load_jsonl_file(dir.join("docs.jsonl")).unwrap();
    assert_eq!(docs.len(), 3);
    assert!(matches!(
        load_json_file(dir.join("missing.json")),
        Err(AgentError::Io(_))
    ));

    let mut stream = DocumentStream::open(dir.join("docs.jsonl")).unwrap();
    assert_eq!(stream.lines_read(), 0);
    let b1 = stream.next_batch(2).unwrap().unwrap();
    assert_eq!(b1.len(), 2);
    assert_eq!(b1[0].text, "one");
    assert_eq!(stream.lines_read(), 2);
    let b2 = stream.next_batch(2).unwrap().unwrap();
    assert_eq!(b2.len(), 1);
    assert_eq!(b2[0].text, "three");
    assert!(stream.next_batch(2).unwrap().is_none());
    assert!(stream.next_batch(2).unwrap().is_none());
    assert!(DocumentStream::open(dir.join("docs.jsonl"))
        .unwrap()
        .next_batch(0)
        .is_err());

    // Static batching.
    let batches = batch_documents(&docs, 2).unwrap();
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].len(), 2);
    assert_eq!(batches[1].len(), 1);
    assert!(batch_documents(&docs, 0).is_err());
    assert!(batch_documents(&[], 2).unwrap().is_empty());
}

#[test]
fn csv_parsing_and_files() {
    let records = parse_csv_records(
        "a,b\r\n1,\"x,y\"\r\n2,\"line1\r\nline2\"\r\n3,\"he said \"\"hi\"\"\"\r\n",
    )
    .unwrap();
    assert_eq!(records.len(), 4);
    assert_eq!(records[1], vec!["1", "x,y"]);
    assert_eq!(records[2], vec!["2", "line1\nline2"]);
    assert_eq!(records[3], vec!["3", "he said \"hi\""]);

    // Low-level record parser accepts ragged rows...
    assert_eq!(
        parse_csv_records("a,b\n1\n"),
        Ok(vec![
            vec!["a".to_string(), "b".to_string()],
            vec!["1".to_string()]
        ])
    );
    assert!(parse_csv_records("").unwrap().is_empty());
    // ...but quote syntax errors are rejected.
    assert!(parse_csv_records("a,b\n\"unterminated,2\n").is_err());
    assert!(parse_csv_records("a,b\n1,2,\"x\"y\n").is_err());
    assert!(parse_csv_records("a,b\n1,\"x\"\"y\"\n").is_ok());
    // Document-level parser validates header and field counts.
    assert!(parse_csv("a,b\n1\n").is_err());
    assert!(parse_csv("a,b\n1,2,3\n").is_err());
    assert!(parse_csv("a,\n1,2\n").is_err());
    assert!(parse_csv("a,a\n1,2\n").is_err());
    assert!(parse_csv("").is_err());

    // Default text/id columns; every other column becomes string metadata.
    let docs =
        parse_csv("id,text,lang,score\n1,\"Hello, world\",en,0.9\n2,\"Second \"\"doc\"\"\",fr,\n")
            .unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].id, "1");
    assert_eq!(docs[0].text, "Hello, world");
    assert_eq!(docs[0].metadata.get("lang").unwrap().as_str(), Some("en"));
    assert_eq!(docs[0].metadata.get("score").unwrap().as_str(), Some("0.9"));
    assert_eq!(docs[1].id, "2");
    assert_eq!(docs[1].text, "Second \"doc\"");
    assert_eq!(docs[1].metadata.get("score").unwrap().as_str(), Some(""));

    // Custom columns.
    let docs = parse_csv_with("body,title\nhi,Greeting\n", "body", Some("title")).unwrap();
    assert_eq!(docs[0].id, "Greeting");
    assert_eq!(docs[0].text, "hi");
    assert!(docs[0].metadata.get("title").is_none());
    assert!(!docs[0]
        .metadata
        .as_object()
        .unwrap()
        .iter()
        .any(|(k, _)| k == "body"));
    assert!(parse_csv_with("body\nhi\n", "missing", Some("id")).is_err());
    // An empty id cell falls back to a generated id.
    let docs = parse_csv_with("id,text\n,hello\n", "text", Some("id")).unwrap();
    assert_eq!(docs[0].id, "doc-0");
    // A missing optional id column also falls back to generated ids.
    let docs = parse_csv_with("body\nhello\nworld\n", "body", Some("id")).unwrap();
    assert_eq!(docs[1].id, "doc-1");
    let docs = parse_csv_with("body\nhello\n", "body", None).unwrap();
    assert_eq!(docs[0].id, "doc-0");
    assert_eq!(docs[0].metadata, Json::obj());

    let dir = temp_dir("csv");
    fs::write(dir.join("docs.csv"), "id,text,kind\n1,alpha,a\n2,beta,b\n").unwrap();
    let docs = load_csv_file(dir.join("docs.csv")).unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[1].metadata.get("kind").unwrap().as_str(), Some("b"));
    fs::write(dir.join("custom.csv"), "name,body\nn1,hello\n").unwrap();
    let docs = load_csv_file_with(dir.join("custom.csv"), "body", Some("name")).unwrap();
    assert_eq!(docs[0].id, "n1");
    assert_eq!(docs[0].text, "hello");
    assert!(matches!(
        load_csv_file(dir.join("absent.csv")),
        Err(AgentError::Io(_))
    ));
}

#[test]
fn text_preprocessing() {
    assert_eq!(normalize_whitespace("  a \t\n b\r\n\r\n c  "), "a b c");
    assert_eq!(normalize_whitespace(" \n\t "), "");
    assert_eq!(
        preprocess_text("  Hello\tWORLD\n\nFoo ", true),
        "hello world foo"
    );
    assert_eq!(preprocess_text("  Hello\tWORLD ", false), "Hello WORLD");
}

// ---------------------------------------------------------------------------
// Chunking
// ---------------------------------------------------------------------------

#[test]
fn chunk_strategies() {
    let doc = Document::new("d", "abcdefghij").with_metadata(j(r#"{"tag":"x"}"#));

    // Fixed size with overlap.  Chunking stops once the window reaches the
    // end of the text, so an exact final step does not emit a duplicate tail.
    let chunks = chunk_text(
        &doc,
        &ChunkStrategy::Fixed {
            size_chars: 4,
            overlap_chars: 2,
        },
    )
    .unwrap();
    let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(texts, vec!["abcd", "cdef", "efgh", "ghij"]);
    assert_eq!(chunks[0].doc_id, "d");
    assert_eq!(chunks[0].index, 0);
    assert_eq!(chunks[3].index, 3);
    assert_eq!(chunks[2].metadata.get("tag").unwrap().as_str(), Some("x"));
    // Overlap must be smaller than size and size > 0.
    assert!(ChunkStrategy::Fixed {
        size_chars: 0,
        overlap_chars: 0
    }
    .validate()
    .is_err());
    assert!(ChunkStrategy::Fixed {
        size_chars: 4,
        overlap_chars: 4
    }
    .validate()
    .is_err());
    assert!(ChunkStrategy::Fixed {
        size_chars: 4,
        overlap_chars: 2
    }
    .validate()
    .is_ok());

    // Words.
    let doc_w = Document::new("w", "one two three four five");
    let chunks = chunk_text(
        &doc_w,
        &ChunkStrategy::Words {
            max_words: 2,
            overlap_words: 1,
        },
    )
    .unwrap();
    let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(
        texts,
        vec!["one two", "two three", "three four", "four five"]
    );
    assert!(ChunkStrategy::Words {
        max_words: 0,
        overlap_words: 0
    }
    .validate()
    .is_err());
    assert!(ChunkStrategy::Words {
        max_words: 2,
        overlap_words: 2
    }
    .validate()
    .is_err());

    // Words with no overlap and whitespace normalisation.
    let doc_ws = Document::new("ws", "  a   b \n c  ");
    let chunks = chunk_text(
        &doc_ws,
        &ChunkStrategy::Words {
            max_words: 2,
            overlap_words: 0,
        },
    )
    .unwrap();
    let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(texts, vec!["a b", "c"]);

    // Paragraphs.
    let para_doc = Document::new(
        "p",
        "first paragraph.\n\nsecond paragraph.\n\nthird paragraph.",
    );
    let chunks = chunk_text(&para_doc, &ChunkStrategy::Paragraphs { max_chars: 40 }).unwrap();
    let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(
        texts,
        vec!["first paragraph.\n\nsecond paragraph.", "third paragraph."]
    );
    assert!(ChunkStrategy::Paragraphs { max_chars: 0 }
        .validate()
        .is_err());
    // A single paragraph longer than max_chars becomes its own chunk (sentence/window split).
    let long_para = Document::new("lp", &"word ".repeat(30));
    let chunks = chunk_text(&long_para, &ChunkStrategy::Paragraphs { max_chars: 30 }).unwrap();
    assert!(chunks.len() > 1);
    for c in &chunks {
        assert!(c.text.chars().count() <= 30, "chunk too long: {:?}", c.text);
    }

    // Markdown keeps fenced code blocks intact.
    let md = "# Title\n\nIntro paragraph.\n\n```rust\nfn main() {\n    println!(\"hi\");\n}\n```\n\n## Section\n\nMore text here.\n\n- item one\n- item two\n";
    let chunks = chunk_text(
        &Document::new("m", md),
        &ChunkStrategy::Markdown { max_chars: 120 },
    )
    .unwrap();
    let joined: String = chunks
        .iter()
        .map(|c| c.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        joined.contains("```rust\nfn main() {\n    println!(\"hi\");\n}\n```"),
        "{}",
        joined
    );
    assert!(
        chunks.len() >= 2,
        "expected split by headings/blocks, got {:?}",
        chunks.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
    for c in &chunks {
        assert!(!c.text.is_empty());
        assert_eq!(c.doc_id, "m");
    }
    assert_eq!(chunks[0].index, 0);
    assert!(chunks.windows(2).all(|w| w[1].index == w[0].index + 1));
    assert!(ChunkStrategy::Markdown { max_chars: 0 }.validate().is_err());

    // Empty documents produce no chunks.
    let empty = Document::new("e", "   \n\t ");
    assert!(chunk_text(
        &empty,
        &ChunkStrategy::Fixed {
            size_chars: 10,
            overlap_chars: 0
        }
    )
    .unwrap()
    .is_empty());
    assert!(chunk_text(
        &empty,
        &ChunkStrategy::Words {
            max_words: 2,
            overlap_words: 0
        }
    )
    .unwrap()
    .is_empty());
    assert!(
        chunk_text(&empty, &ChunkStrategy::Paragraphs { max_chars: 10 })
            .unwrap()
            .is_empty()
    );
    assert!(
        chunk_text(&empty, &ChunkStrategy::Markdown { max_chars: 10 })
            .unwrap()
            .is_empty()
    );

    // Multi-document chunking keeps document ids and indexes reset per doc.
    let docs = vec![
        Document::new("a", "one two three four"),
        empty,
        Document::new("b", "five six"),
    ];
    let chunks = chunk_documents(
        &docs,
        &ChunkStrategy::Words {
            max_words: 2,
            overlap_words: 0,
        },
    )
    .unwrap();
    let summary: Vec<(&str, usize, &str)> = chunks
        .iter()
        .map(|c| (c.doc_id.as_str(), c.index, c.text.as_str()))
        .collect();
    assert_eq!(
        summary,
        vec![
            ("a", 0, "one two"),
            ("a", 1, "three four"),
            ("b", 0, "five six")
        ]
    );
    assert!(
        chunk_text(
            &doc,
            &ChunkStrategy::Fixed {
                size_chars: 1,
                overlap_chars: 0
            }
        )
        .unwrap()
        .len()
            == 10
    );
}

// ---------------------------------------------------------------------------
// Embeddings
// ---------------------------------------------------------------------------

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

#[test]
fn hashing_embedder() {
    assert_eq!(
        tokenize_words("Hello, world! HELLO world_2 don't 42", true),
        vec!["hello", "world", "hello", "world", "2", "don", "t", "42"]
    );
    assert_eq!(tokenize_words("Hello WORLD", false), vec!["Hello", "WORLD"]);
    assert!(tokenize_words("   ", true).is_empty());

    let e = HashingEmbedder::new(64).unwrap();
    assert_eq!(e.dim(), 64);
    assert_eq!(e.name(), "hashing");
    let v = e.embed("The quick brown fox");
    assert_eq!(v.len(), 64);
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "not L2 normalized: {}", norm);
    // Deterministic and case-insensitive by default.
    assert_eq!(v, e.embed("The quick brown fox"));
    assert_eq!(v, e.embed("the QUICK brown FOX"));
    // Distinct texts produce distinct vectors.
    let other = e.embed("Completely different words");
    assert!(cosine(&v, &other).abs() < 0.5);
    // Related texts are more similar than unrelated ones.
    let a = e.embed("rust programming language systems");
    let b = e.embed("systems programming in rust");
    assert!(cosine(&a, &b) > cosine(&a, &other));

    // Batch embedding equals individual embedding.
    let batch = e.embed_batch(&["a b", "c d"]);
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0], e.embed("a b"));
    assert_eq!(batch[1], e.embed("c d"));

    // Options.
    let case_sensitive = HashingEmbedder::new(32).unwrap().with_lowercase(false);
    assert_ne!(case_sensitive.embed("Word"), case_sensitive.embed("word"));
    let uni = HashingEmbedder::new(32).unwrap().with_max_ngram(1).unwrap();
    assert_ne!(uni.embed("a"), uni.embed("a b c"));
    assert_eq!(uni.dim(), 32);
    // Zero bigram weight behaves the same as max_ngram=1.
    let no_bigram = HashingEmbedder::new(32)
        .unwrap()
        .with_bigram_weight(0.0)
        .unwrap();
    assert_eq!(
        uni.embed("alpha beta gamma"),
        no_bigram.embed("alpha beta gamma")
    );
    let tri = HashingEmbedder::new(32).unwrap().with_max_ngram(3).unwrap();
    assert_ne!(tri.embed("a b c"), uni.embed("a b c"));

    // Parameters are validated.
    assert!(HashingEmbedder::new(0).is_err());
    assert!(HashingEmbedder::new(1_048_577).is_err());
    assert!(HashingEmbedder::new(8).unwrap().with_max_ngram(0).is_err());
    assert!(HashingEmbedder::new(8).unwrap().with_max_ngram(4).is_err());
    assert!(HashingEmbedder::new(8)
        .unwrap()
        .with_bigram_weight(f32::NAN)
        .is_err());
    assert!(HashingEmbedder::new(8)
        .unwrap()
        .with_bigram_weight(f32::INFINITY)
        .is_err());
    assert!(HashingEmbedder::new(8)
        .unwrap()
        .with_bigram_weight(-0.1)
        .is_ok());
    // Empty text embeds to the zero vector.
    assert!(e.embed("  ").iter().all(|&x| x == 0.0));
    // Embedder trait object usability.
    let boxed: Box<dyn Embedder> = Box::new(HashingEmbedder::new(16).unwrap());
    assert_eq!(boxed.dim(), 16);
    assert_eq!(boxed.embed_batch(&["x"]).len(), 1);
}

// ---------------------------------------------------------------------------
// Vector index and filters
// ---------------------------------------------------------------------------

fn approx(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn vector_index_metrics_and_ordering() {
    // Cosine similarity.
    let mut idx = VectorIndex::new(2, Metric::Cosine).unwrap();
    assert_eq!(idx.dim(), 2);
    assert_eq!(idx.metric(), Metric::Cosine);
    assert!(idx.is_empty());
    idx.add("x", &[1.0, 0.0], j(r#"{"kind":"x"}"#)).unwrap();
    idx.add("diag", &[1.0, 1.0], Json::obj()).unwrap();
    idx.add("y", &[0.0, 1.0], Json::obj()).unwrap();
    idx.add("neg", &[-1.0, 0.0], Json::obj()).unwrap();
    assert_eq!(idx.len(), 4);
    assert!(idx.contains("x"));
    assert_eq!(idx.vector("x").unwrap(), &[1.0, 0.0]);
    assert_eq!(
        idx.metadata("x").unwrap().get("kind").unwrap().as_str(),
        Some("x")
    );
    let hits = idx.search(&[1.0, 0.0], 4, None).unwrap();
    assert_eq!(hits[0].id, "x");
    assert!(approx(hits[0].score, 1.0, 1e-5));
    assert_eq!(hits[1].id, "diag");
    assert!(approx(hits[1].score, 0.70710677, 1e-4), "{}", hits[1].score);
    // y is orthogonal (similarity 0) and neg points the opposite way (-1).
    assert_eq!(hits[2].id, "y");
    assert!(approx(hits[2].score, 0.0, 1e-5));
    assert_eq!(hits[3].id, "neg");
    assert!(approx(hits[3].score, -1.0, 1e-5));

    // Equal scores break ties deterministically by id ascending.
    let mut tie = VectorIndex::new(2, Metric::Cosine).unwrap();
    tie.add("zeta", &[1.0, 0.0], Json::obj()).unwrap();
    tie.add("alpha", &[1.0, 0.0], Json::obj()).unwrap();
    tie.add("mid", &[1.0, 0.0], Json::obj()).unwrap();
    let hits = tie.search(&[1.0, 0.0], 10, None).unwrap();
    assert_eq!(
        hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
        vec!["alpha", "mid", "zeta"]
    );
    let top1 = idx.search(&[0.0, 1.0], 1, None).unwrap();
    assert_eq!(top1.len(), 1);
    assert_eq!(top1[0].id, "y");
    assert_eq!(top1[0].metadata, Json::obj());
    // k=0 yields nothing.
    assert!(idx.search(&[1.0, 0.0], 0, None).unwrap().is_empty());

    // Dot product.
    let mut idx = VectorIndex::new(2, Metric::Dot).unwrap();
    idx.add("a", &[1.0, 0.0], Json::obj()).unwrap();
    idx.add("b", &[2.0, 0.0], Json::obj()).unwrap();
    idx.add("c", &[0.0, 3.0], Json::obj()).unwrap();
    let hits = idx.search(&[1.0, 1.0], 3, None).unwrap();
    // c: 0*1 + 3*1 = 3, b: 2, a: 1
    assert_eq!(
        hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
        vec!["c", "b", "a"]
    );
    assert!(approx(hits[0].score, 3.0, 1e-5));
    assert!(approx(hits[1].score, 2.0, 1e-5));
    assert!(approx(hits[2].score, 1.0, 1e-5));

    // Euclidean score is negative distance (higher is better).
    let mut idx = VectorIndex::new(2, Metric::Euclidean).unwrap();
    idx.add("same", &[1.0, 1.0], Json::obj()).unwrap();
    idx.add("one", &[1.0, 2.0], Json::obj()).unwrap();
    idx.add("diag", &[2.0, 2.0], Json::obj()).unwrap();
    let hits = idx.search(&[1.0, 1.0], 3, None).unwrap();
    assert_eq!(hits[0].id, "same");
    assert!(approx(hits[0].score, 0.0, 1e-5));
    assert_eq!(hits[1].id, "one");
    assert!(approx(hits[1].score, -1.0, 1e-5));
    assert_eq!(hits[2].id, "diag");
    assert!(approx(hits[2].score, -1.4142135, 1e-4), "{}", hits[2].score);

    // Metric names and parsing.
    assert_eq!(Metric::Cosine.as_str(), "cosine");
    assert_eq!(Metric::Dot.as_str(), "dot");
    assert_eq!(Metric::Euclidean.as_str(), "euclidean");
    assert_eq!(Metric::parse("cos").unwrap(), Metric::Cosine);
    assert_eq!(Metric::parse("COSINE").unwrap(), Metric::Cosine);
    assert_eq!(Metric::parse("ip").unwrap(), Metric::Dot);
    assert_eq!(Metric::parse("dot").unwrap(), Metric::Dot);
    assert_eq!(Metric::parse("l2").unwrap(), Metric::Euclidean);
    assert_eq!(Metric::parse("euclidean").unwrap(), Metric::Euclidean);
    assert!(Metric::parse("hamming").is_err());

    // Batch search.
    let mut idx = VectorIndex::new(2, Metric::Cosine).unwrap();
    idx.add("a", &[1.0, 0.0], Json::obj()).unwrap();
    idx.add("b", &[0.0, 1.0], Json::obj()).unwrap();
    let batch = idx
        .search_batch(&[vec![1.0, 0.0], vec![0.0, 1.0]], 1, None)
        .unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0][0].id, "a");
    assert_eq!(batch[1][0].id, "b");
}

#[test]
fn vector_index_mutations_and_validation() {
    assert!(VectorIndex::new(0, Metric::Cosine).is_err());
    let mut idx = VectorIndex::new(3, Metric::Cosine).unwrap();
    // Dimension mismatch, non-finite values, empty id, non-object metadata.
    assert!(idx.add("a", &[1.0, 2.0], Json::obj()).is_err());
    assert!(idx.add("a", &[1.0, f32::NAN, 0.0], Json::obj()).is_err());
    assert!(idx
        .add("a", &[1.0, f32::INFINITY, 0.0], Json::obj())
        .is_err());
    assert!(idx.add("", &[1.0, 0.0, 0.0], Json::obj()).is_err());
    assert!(idx.add("a", &[1.0, 0.0, 0.0], Json::int(1)).is_err());
    assert!(idx.search(&[1.0, 0.0], 1, None).is_err());
    assert!(idx.search(&[f32::NAN, 0.0, 0.0], 1, None).is_err());
    assert!(idx.is_empty());

    // Duplicate add is rejected; upsert replaces and reports it.
    idx.add("a", &[1.0, 0.0, 0.0], j(r#"{"v":1}"#)).unwrap();
    assert!(matches!(
        idx.add("a", &[0.0, 1.0, 0.0], Json::obj()),
        Err(AgentError::Invalid(_))
    ));
    assert_eq!(idx.search(&[0.0, 1.0, 0.0], 1, None).unwrap()[0].score, 0.0);
    assert!(idx.upsert("a", &[0.0, 1.0, 0.0], j(r#"{"v":2}"#)).unwrap());
    assert!(!idx.upsert("b", &[0.0, 0.0, 1.0], Json::obj()).unwrap());
    assert_eq!(idx.len(), 2);
    assert_eq!(idx.vector("a").unwrap(), &[0.0, 1.0, 0.0]);
    assert_eq!(
        idx.metadata("a").unwrap().get("v").unwrap().as_i64(),
        Some(2)
    );

    // Remove.
    assert!(idx.remove("a"));
    assert!(!idx.remove("a"));
    assert!(!idx.contains("a"));
    assert!(idx.vector("a").is_none());
    assert!(idx.metadata("a").is_none());
    assert_eq!(idx.len(), 1);
    assert_eq!(idx.search(&[0.0, 0.0, 1.0], 5, None).unwrap()[0].id, "b");
    // Upsert with bad inputs still rejected.
    assert!(idx.upsert("b", &[0.0, 1.0], Json::obj()).is_err());
    assert!(idx
        .upsert("b", &[0.0, 1.0, 0.0], Json::str("meta"))
        .is_err());

    // Zero query vector under cosine yields score 0 without NaN.
    let mut z = VectorIndex::new(2, Metric::Cosine).unwrap();
    z.add("a", &[1.0, 0.0], Json::obj()).unwrap();
    let hits = z.search(&[0.0, 0.0], 1, None).unwrap();
    assert_eq!(hits[0].score, 0.0);

    idx.clear();
    assert!(idx.is_empty());
    assert!(idx.search(&[0.0, 0.0, 1.0], 3, None).unwrap().is_empty());
}

#[test]
fn filters_parse_and_match() {
    let docs = j(r#"[
        {"id":"a","metadata":{"lang":"en","year":2020,"tags":["rust","ai"],"stats":{"score":0.9},"active":true,"note":null}},
        {"id":"b","metadata":{"lang":"fr","year":2019,"tags":["ai"],"stats":{"score":0.4},"active":false}},
        {"id":"c","metadata":{"lang":"en","year":2022,"tags":[],"stats":{"score":0.7}}},
        {"id":"d","metadata":{}}
    ]"#);
    let docs = docs.as_array().unwrap();

    let matching = |f: &str| -> Vec<String> {
        let filter = Filter::from_json_str(f).unwrap_or_else(|e| panic!("{}: {}", f, e));
        docs.iter()
            .filter(|d| filter.matches(d.get("metadata").unwrap()))
            .map(|d| d.get("id").unwrap().as_str().unwrap().to_string())
            .collect()
    };

    assert_eq!(matching(r#"{"lang":"en"}"#), vec!["a", "c"]);
    assert_eq!(matching(r#"{"lang":{"$eq":"fr"}}"#), vec!["b"]);
    assert_eq!(matching(r#"{"lang":{"$ne":"en"}}"#), vec!["b", "d"]);
    assert_eq!(
        matching(r#"{"lang":{"$in":["en","fr"]}}"#),
        vec!["a", "b", "c"]
    );
    assert_eq!(matching(r#"{"lang":{"$nin":["en"]}}"#), vec!["b", "d"]);
    assert_eq!(matching(r#"{"year":{"$gt":2019}}"#), vec!["a", "c"]);
    assert_eq!(matching(r#"{"year":{"$gte":2020}}"#), vec!["a", "c"]);
    assert_eq!(matching(r#"{"year":{"$lt":2020}}"#), vec!["b"]);
    assert_eq!(matching(r#"{"year":{"$lte":2020}}"#), vec!["a", "b"]);
    assert_eq!(matching(r#"{"active":{"$exists":true}}"#), vec!["a", "b"]);
    assert_eq!(matching(r#"{"active":{"$exists":false}}"#), vec!["c", "d"]);
    assert_eq!(matching(r#"{"tags":{"$contains":"rust"}}"#), vec!["a"]);
    assert_eq!(matching(r#"{"stats.score":{"$gte":0.7}}"#), vec!["a", "c"]);
    assert_eq!(matching(r#"{"stats.score":{"$lt":0.5}}"#), vec!["b"]);
    assert_eq!(
        matching(r#"{"$and":[{"lang":"en"},{"year":{"$gte":2021}}]}"#),
        vec!["c"]
    );
    assert_eq!(
        matching(r#"{"$or":[{"lang":"fr"},{"year":{"$gte":2022}}]}"#),
        vec!["b", "c"]
    );
    assert_eq!(matching(r#"{"$not":{"lang":"en"}}"#), vec!["b", "d"]);
    assert_eq!(
        matching(r#"{"tags":{"$contains":"ai"},"lang":"fr"}"#),
        vec!["b"]
    );
    // Nested combinators.
    assert_eq!(
        matching(
            r#"{"$and":[{"$or":[{"year":{"$lt":2020}},{"year":{"$gt":2021}}]},{"$not":{"lang":"fr"}}]}"#
        ),
        vec!["c"]
    );
    // Null matches explicit null; $ne matches missing fields.
    assert_eq!(matching(r#"{"note":null}"#), vec!["a"]);
    // Type mismatch never matches (e.g. string vs number).
    assert_eq!(matching(r#"{"year":{"$gt":"2019"}}"#), Vec::<String>::new());
    assert_eq!(matching(r#"{"year":"2020"}"#), Vec::<String>::new());
    // Empty filter matches everything.
    assert_eq!(matching(r#"{}"#), vec!["a", "b", "c", "d"]);
    // Non-string $contains value never matches arrays/non-strings.
    assert_eq!(
        matching(r#"{"tags":{"$contains":"missing"}}"#),
        Vec::<String>::new()
    );

    // Multiple operators on one field are implicitly ANDed; an empty object is
    // an equality test against an empty object; $in accepts arbitrary JSON
    // values (e.g. array-valued metadata).
    assert_eq!(
        matching(r#"{"lang":{"$eq":"en","$ne":"fr"}}"#),
        vec!["a", "c"]
    );
    assert_eq!(matching(r#"{"lang":{}}"#), Vec::<String>::new());
    assert_eq!(
        matching(r#"{"$and":[{"lang":"en"}],"year":{"$gte":2022}}"#),
        vec!["c"]
    );
    let mut arr_idx = VectorIndex::new(1, Metric::Cosine).unwrap();
    arr_idx
        .add("t", &[1.0], j(r#"{"tags":["ai","rust"]}"#))
        .unwrap();
    let f = Filter::from_json_str(r#"{"tags":{"$in":[["ai","rust"]]}}"#).unwrap();
    assert_eq!(arr_idx.search(&[1.0], 5, Some(&f)).unwrap().len(), 1);

    // Invalid filters.
    for bad in [
        r#"[]"#,
        r#"{"$and":[]}"#,
        r#"{"$or":[]}"#,
        r#"{"$and":{"lang":"en"}}"#,
        r#"{"$and":[1]}"#,
        r#"{"$in":[1]}"#,
        r#"{"lang":{"$unknown":1}}"#,
        r#"{"lang":{"$in":"en"}}"#,
        r#"{"lang":{"$nin":5}}"#,
        r#"{"active":{"$exists":"yes"}}"#,
        r#"{"active":{"$exists":1}}"#,
        r#"{"tags":{"$contains":5}}"#,
        r#"{"tags":{"$gt":1,"plain":2}}"#,
        r#"{"$not":[]}"#,
        r#"{"": "x"}"#,
    ] {
        assert!(
            Filter::from_json_str(bad).is_err(),
            "{} should fail to parse",
            bad
        );
    }
    assert!(Filter::from_json_str("{oops").is_err());

    // Filtered search in an index.
    let mut idx = VectorIndex::new(2, Metric::Cosine).unwrap();
    idx.add("a", &[1.0, 0.0], j(r#"{"lang":"en","year":2020}"#))
        .unwrap();
    idx.add("b", &[1.0, 0.0], j(r#"{"lang":"fr","year":2021}"#))
        .unwrap();
    idx.add("c", &[0.9, 0.1], j(r#"{"lang":"en","year":2022}"#))
        .unwrap();
    let f = Filter::from_json_str(r#"{"lang":"en"}"#).unwrap();
    let hits = idx.search(&[1.0, 0.0], 10, Some(&f)).unwrap();
    let ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids, vec!["a", "c"]);
    assert!(idx
        .search(
            &[1.0, 0.0],
            10,
            Some(&Filter::from_json_str(r#"{"lang":"de"}"#).unwrap())
        )
        .unwrap()
        .is_empty());
}

// ---------------------------------------------------------------------------
// Retriever / RAG and memory
// ---------------------------------------------------------------------------

fn sample_docs() -> Vec<Document> {
    vec![
        Document::new(
            "rust",
            "Rust is a systems programming language focused on safety and performance.",
        )
        .with_metadata(j(r#"{"lang":"en","topic":"programming"}"#)),
        Document::new(
            "python",
            "Python is a popular programming language for data science and machine learning.",
        )
        .with_metadata(j(r#"{"lang":"en","topic":"programming"}"#)),
        Document::new(
            "cooking",
            "To bake bread mix flour, water, yeast and salt, then knead the dough.",
        )
        .with_metadata(j(r#"{"lang":"en","topic":"cooking"}"#)),
        Document::new(
            "french",
            "Le pain est un aliment de base fabrique avec de la farine.",
        )
        .with_metadata(j(r#"{"lang":"fr","topic":"cooking"}"#)),
    ]
}

#[test]
fn retriever_index_search_and_context() {
    let emb = HashingEmbedder::new(256).unwrap();
    let mut r = Retriever::new(Box::new(emb)).unwrap();
    assert_eq!(r.dim(), 256);
    assert_eq!(r.metric(), Metric::Cosine);
    assert!(r.is_empty());
    assert_eq!(r.embedder().dim(), 256);

    let docs = sample_docs();
    let strategy = ChunkStrategy::Words {
        max_words: 20,
        overlap_words: 0,
    };
    let n = r.index_documents(&docs, &strategy).unwrap();
    assert_eq!(n, 4);
    assert_eq!(r.len(), 4);
    assert_eq!(chunk_key("rust", 0), "4:rust:0");
    let chunk = r.get_chunk("rust", 0).unwrap();
    assert_eq!(chunk.doc_id, "rust");
    assert!(chunk.text.contains("systems programming"));
    assert!(r.get_chunk("rust", 99).is_none());

    // Search returns relevant documents first.
    let hits: Vec<Retrieved> = r
        .search("systems programming language safety", 2, None)
        .unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].chunk.doc_id, "rust");
    assert!(hits[0].score > hits[1].score);
    let py = r
        .search("python machine learning data science", 1, None)
        .unwrap();
    assert_eq!(py[0].chunk.doc_id, "python");
    let bread = r.search("flour yeast bread dough", 1, None).unwrap();
    assert_eq!(bread[0].chunk.doc_id, "cooking");

    // Metadata filter.
    let f = Filter::from_json_str(r#"{"topic":"cooking"}"#).unwrap();
    let hits = r.search("flour bread", 5, Some(&f)).unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].chunk.doc_id, "cooking");

    // Context construction.
    let ctx: RetrievalContext = r
        .build_context("systems programming safety", 2, 10_000, None)
        .unwrap();
    assert!(!ctx.truncated);
    assert_eq!(ctx.sources.len(), 2);
    assert_eq!(ctx.sources[0].marker, 1);
    assert_eq!(ctx.sources[0].doc_id, "rust");
    assert_eq!(ctx.sources[0].chunk_index, 0);
    assert_eq!(ctx.chars, ctx.text.chars().count());
    assert!(
        ctx.text.starts_with("[1] rust (chunk 0, score "),
        "{}",
        ctx.text
    );
    assert!(ctx.text.contains("\n[2] "), "{}", ctx.text);
    let lines: Vec<&str> = ctx.text.lines().collect();
    assert!(
        lines.iter().any(|l| l.contains("systems programming")),
        "{:?}",
        lines
    );

    // Budget truncation: stops at the first block that doesn't fit and reports it.
    let full = r
        .build_context("systems programming safety", 2, 10_000, None)
        .unwrap();
    let first_block_len = full.text.find("\n[2] ").unwrap();
    let ctx = r
        .build_context("systems programming safety", 2, first_block_len + 5, None)
        .unwrap();
    assert!(ctx.truncated);
    assert_eq!(ctx.sources.len(), 1);
    assert_eq!(ctx.text.chars().count(), first_block_len);
    assert_eq!(ctx.chars, first_block_len);
    // Budget too small for even one block yields empty context.
    let ctx = r
        .build_context("systems programming safety", 2, 5, None)
        .unwrap();
    assert!(ctx.text.is_empty());
    assert!(ctx.truncated);
    assert!(ctx.sources.is_empty());
    // k=0 returns empty context without truncation.
    let ctx = r.build_context("anything", 0, 1000, None).unwrap();
    assert!(ctx.text.is_empty());
    assert!(!ctx.truncated);

    // Duplicate keys in a batch are rejected all-or-nothing (nothing added).
    let mut r2 = Retriever::new(Box::new(HashingEmbedder::new(64).unwrap())).unwrap();
    let c = |doc: &str, idx: usize| Chunk {
        doc_id: doc.to_string(),
        index: idx,
        text: "text".to_string(),
        metadata: Json::obj(),
    };
    r2.index_chunk(c("d", 0)).unwrap();
    let dup = vec![c("ok", 0), c("dup", 0), c("dup", 0)];
    let e = r2.index_chunks(&dup).unwrap_err();
    assert!(matches!(e, AgentError::Invalid(_)));
    assert_eq!(r2.len(), 1);
    assert!(
        r2.get_chunk("ok", 0).is_none(),
        "partial batch leaked into the index"
    );
    // Single duplicate rejected.
    assert!(r2.index_chunk(c("d", 0)).is_err());
    assert_eq!(r2.len(), 1);
    // Batch success.
    let n = r2.index_chunks(&[c("a", 0), c("a", 1), c("b", 0)]).unwrap();
    assert_eq!(n, 3);
    assert_eq!(r2.len(), 4);

    // Remove a document's chunks.
    assert_eq!(r2.remove_document("a"), 2);
    assert!(r2.get_chunk("a", 0).is_none());
    assert!(r2.get_chunk("a", 1).is_none());
    assert_eq!(r2.len(), 2);
    assert_eq!(r2.remove_document("missing"), 0);
    r2.clear();
    assert!(r2.is_empty());

    // Dot-product retriever still works and reports its metric.
    let mut r3 = Retriever::with_metric(
        Box::new(HashingEmbedder::new(32).unwrap()),
        Metric::Euclidean,
    )
    .unwrap();
    assert_eq!(r3.metric(), Metric::Euclidean);
    r3.index_documents(&docs, &strategy).unwrap();
    let hits = r3.search("python programming", 1, None).unwrap();
    assert_eq!(hits[0].chunk.doc_id, "python");
    // Indexing with mismatched chunk dims/embedder errors are surfaced.
    assert!(Retriever::new(Box::new(HashingEmbedder::new(4).unwrap())).is_ok());
}

#[test]
fn memory_store_eviction_and_recall() {
    let mut mem = MemoryStore::new(64, 2).unwrap();
    assert_eq!(mem.capacity(), 2);
    assert!(mem.is_empty());
    let id1 = mem
        .remember("The capital of France is Paris", j(r#"{"kind":"fact"}"#))
        .unwrap();
    assert_eq!(id1, "mem-0");
    let id2 = mem
        .remember("Rust has a borrow checker for memory safety", Json::obj())
        .unwrap();
    assert_eq!(id2, "mem-1");
    assert_eq!(mem.len(), 2);
    let hits: Vec<MemoryHit> = mem.recall("capital of France", 2).unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].entry.id, "mem-0");
    assert!(hits[0].score >= hits[1].score);
    assert_eq!(
        hits[0].entry.metadata.get("kind").unwrap().as_str(),
        Some("fact")
    );
    // Recall k clamps to the number of entries.
    assert_eq!(mem.recall("anything", 10).unwrap().len(), 2);

    // Oldest entry is evicted once capacity is exceeded.
    let id3 = mem
        .remember("Bread is baked in an oven", Json::obj())
        .unwrap();
    assert_eq!(id3, "mem-2");
    assert_eq!(mem.len(), 2);
    let entries = mem.entries();
    let ids: Vec<&str> = entries.iter().map(|e| e.id.as_str()).collect();
    assert_eq!(ids, vec!["mem-1", "mem-2"]);
    let hits = mem.recall("Paris France", 2).unwrap();
    assert!(hits.iter().all(|h| h.entry.id != "mem-0"));
    // Neither remaining entry matches "Paris France": both score 0 and the
    // deterministic id tie-break returns the older one first.
    assert_eq!(hits[0].entry.id, "mem-1");
    assert!(hits.iter().all(|h| h.score == 0.0));
    // The surviving relevant memory still ranks first for a matching query.
    let hits = mem.recall("bread baked in the oven", 2).unwrap();
    assert_eq!(hits[0].entry.id, "mem-2");

    // Entries are returned in insertion order.
    assert_eq!(
        entries[0].content,
        "Rust has a borrow checker for memory safety"
    );

    // Empty content rejected; bad configuration rejected.
    assert!(mem.remember("   ", Json::obj()).is_err());
    assert!(MemoryStore::new(0, 2).is_err());
    assert!(MemoryStore::new(8, 0).is_err());
    assert!(MemoryStore::with_embedder(Box::new(HashingEmbedder::new(16).unwrap()), 0).is_err());

    // Custom embedder.
    let mut custom =
        MemoryStore::with_embedder(Box::new(HashingEmbedder::new(16).unwrap()), 1).unwrap();
    custom.remember("first", Json::obj()).unwrap();
    let id = custom.remember("second", Json::obj()).unwrap();
    assert_eq!(custom.entries().len(), 1);
    assert_eq!(custom.entries()[0].id, id);
    custom.clear();
    assert!(custom.is_empty());
    assert!(custom.recall("x", 3).unwrap().is_empty());
}

#[test]
fn vector_index_heap_search_matches_bruteforce_reference() {
    fn lcg(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as u32) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        }
    }
    // dim 37 exercises the scalar tail of the AVX f64 dot kernel.
    let dim = 37usize;
    let n = 137usize;
    for (mi, metric) in [Metric::Cosine, Metric::Dot, Metric::Euclidean]
        .into_iter()
        .enumerate()
    {
        let mut idx = VectorIndex::new(dim, metric).unwrap();
        let mut rng = lcg(0x1234_5678 + mi as u64);
        let mut entries: Vec<(String, Vec<f32>, Json)> = Vec::new();
        for i in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| rng()).collect();
            let id = format!("doc-{:04}", (i * 53) % n);
            let tag = if i % 3 == 0 { "keep" } else { "drop" };
            let meta = j(&format!("{{\"bucket\":{},\"tag\":\"{}\"}}", i % 5, tag));
            idx.add(id.clone(), &v, meta.clone()).unwrap();
            entries.push((id, v, meta));
        }
        let q: Vec<f32> = (0..dim).map(|_| rng()).collect();
        let qn: f64 = q.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let mut reference: Vec<(String, f32, Json)> = Vec::new();
        for (id, v, meta) in &entries {
            let dot: f64 = q
                .iter()
                .zip(v.iter())
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let vn: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let score = match metric {
                Metric::Dot => dot as f32,
                Metric::Cosine => {
                    if qn == 0.0 || vn == 0.0 {
                        0.0
                    } else {
                        (dot / (qn * vn).sqrt()).clamp(-1.0, 1.0) as f32
                    }
                }
                Metric::Euclidean => (-((qn + vn - 2.0 * dot).max(0.0)).sqrt()) as f32,
            };
            reference.push((id.clone(), score, meta.clone()));
        }
        reference.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let filter = Filter::parse(&j(r#"{"tag":"keep"}"#)).unwrap();
        for (k, use_filter) in [
            (0usize, false),
            (1, false),
            (5, false),
            (10, false),
            (7, true),
            (60, true),
            (200, false),
            (1000, true),
        ] {
            let f = if use_filter { Some(&filter) } else { None };
            let hits = idx.search(&q, k, f).unwrap();
            let expected: Vec<&(String, f32, Json)> = reference
                .iter()
                .filter(|(_, _, meta)| {
                    !use_filter || meta.get("tag").and_then(|t| t.as_str()) == Some("keep")
                })
                .take(k)
                .collect();
            assert_eq!(
                hits.len(),
                expected.len(),
                "metric {:?} k {} filtered {}",
                metric,
                k,
                use_filter
            );
            for (h, e) in hits.iter().zip(expected.iter()) {
                assert_eq!(
                    h.id, e.0,
                    "metric {:?} k {} filtered {}",
                    metric, k, use_filter
                );
                let tol = 2e-5 * e.1.abs().max(1.0);
                assert!(
                    (h.score - e.1).abs() <= tol,
                    "score {} vs {} metric {:?} k {}",
                    h.score,
                    e.1,
                    metric,
                    k
                );
                assert_eq!(h.metadata, e.2);
            }
        }
        // Batch search agrees with individual searches.
        let q2: Vec<f32> = (0..dim).map(|_| rng()).collect();
        let batch = idx
            .search_batch(&[q.clone(), q2.clone()], 4, Some(&filter))
            .unwrap();
        assert_eq!(batch[0], idx.search(&q, 4, Some(&filter)).unwrap());
        assert_eq!(batch[1], idx.search(&q2, 4, Some(&filter)).unwrap());
    }
}

#[test]
fn vector_index_topk_ties_zero_query_and_filter_exhaustion() {
    let mut idx = VectorIndex::new(4, Metric::Cosine).unwrap();
    // Scrambled insertion order so heap replacement handles equal scores with
    // both smaller and larger ids than the current worst item.
    for name in ["m", "c", "z", "a", "k", "b", "y", "d"] {
        idx.add(name, &[1.0, 0.0, 0.0, 0.0], j(r#"{"keep":false}"#))
            .unwrap();
    }
    idx.add("keep1", &[0.0, 1.0, 0.0, 0.0], j(r#"{"keep":true}"#))
        .unwrap();
    idx.add("keep2", &[0.0, 1.0, 0.0, 0.0], j(r#"{"keep":true}"#))
        .unwrap();
    let hits = idx.search(&[1.0, 0.0, 0.0, 0.0], 3, None).unwrap();
    assert_eq!(
        hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
        vec!["a", "b", "c"]
    );
    assert!(hits.iter().all(|h| h.score == 1.0));
    // Zero query vector: all cosine scores are 0.0, so tie-break by id.
    let hits = idx.search(&[0.0; 4], 4, None).unwrap();
    assert_eq!(
        hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
        vec!["a", "b", "c", "d"]
    );
    assert!(hits.iter().all(|h| h.score == 0.0));
    // Filter with fewer matches than k, and with zero matches.
    let keep = Filter::parse(&j(r#"{"keep":true}"#)).unwrap();
    let hits = idx.search(&[0.0, 1.0, 0.0, 0.0], 5, Some(&keep)).unwrap();
    assert_eq!(
        hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
        vec!["keep1", "keep2"]
    );
    assert!(hits.iter().all(|h| h.score == 1.0));
    let none = Filter::parse(&j(r#"{"keep":"missing"}"#)).unwrap();
    assert!(idx
        .search(&[1.0, 0.0, 0.0, 0.0], 5, Some(&none))
        .unwrap()
        .is_empty());
    // k larger than the number of entries returns all matches sorted.
    let all = idx.search(&[1.0, 0.0, 0.0, 0.0], 100, None).unwrap();
    assert_eq!(all.len(), 10);
    // Lexicographic id order for the 8 unit-score entries, then keep1/keep2
    // (zero score) in id order.
    let order: Vec<&str> = all.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(
        order,
        vec!["a", "b", "c", "d", "k", "m", "y", "z", "keep1", "keep2"]
    );
    assert_eq!(all[6].score, 1.0);
    assert_eq!(all[8].score, 0.0);
    // A dimension-128 index (AVX f64 dot fast path) ranks an exact copy first.
    let dim = 128usize;
    let mut big = VectorIndex::new(dim, Metric::Cosine).unwrap();
    let mut target = vec![0.0f32; dim];
    let mut s = 99u64;
    for x in target.iter_mut() {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *x = (((s >> 40) as u32) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
    }
    for i in 0..64 {
        let mut v = vec![0.0f32; dim];
        for (j, x) in v.iter_mut().enumerate() {
            *x = target[j] + 0.05 * (((i * 31 + j * 17) % 11) as f32 - 5.0) / 5.0;
        }
        big.add(format!("v{:02}", i), &v, Json::obj()).unwrap();
    }
    big.add("exact", &target, Json::obj()).unwrap();
    let hits = big.search(&target, 3, None).unwrap();
    assert_eq!(hits[0].id, "exact");
    assert!((hits[0].score - 1.0).abs() < 1e-6);
    assert!(hits[0].score <= 1.0);
    assert!(hits[1].score <= hits[0].score);
    assert!(hits[2].score <= hits[1].score);
}
