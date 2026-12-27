//! Agent, JSON, tool-dispatch, workflow, retrieval and vector-search
//! benchmarks using `nyx_json` and `nyx_agents`.

use std::sync::Arc;

use nyx_agents::agent::Agent;
use nyx_agents::chunk::ChunkStrategy;
use nyx_agents::data::Document;
use nyx_agents::embed::HashingEmbedder;
use nyx_agents::provider::MockProvider;
use nyx_agents::retriever::Retriever;
use nyx_agents::tools::{CallContext, FnTool, ToolPolicy, ToolRegistry, ToolSpec};
use nyx_agents::vector::{Metric, VectorIndex};
use nyx_agents::workflow::{Step, Workflow, WorkflowRunner};
use nyx_json::Json;

use crate::common::*;

fn add_tool_spec() -> ToolSpec {
    let params = Json::parse(
        r#"{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}},"required":["a","b"]}"#,
    )
    .expect("static schema parses");
    ToolSpec::new(
        "add",
        "Add two numbers",
        params,
        vec![nyx_agents::tools::Capability::Compute],
    )
}

fn registry_with_add() -> ToolRegistry {
    let mut reg = ToolRegistry::with_compute_tools();
    reg.register(
        Box::new(FnTool::new(add_tool_spec(), |args, _ctx| {
            let a = args
                .get("a")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| nyx_agents::AgentError::Validation("a must be a number".into()))?;
            let b = args
                .get("b")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| nyx_agents::AgentError::Validation("b must be a number".into()))?;
            Ok(Json::float(a + b))
        })),
        ToolPolicy::compute(),
    )
    .expect("add tool registers");
    reg
}

fn build_json_doc(records: usize) -> Json {
    let tags = ["alpha", "beta", "gamma", "delta"];
    let mut items = Vec::with_capacity(records);
    for i in 0..records {
        let mut o = Json::obj();
        o.set("id", Json::int(i as i64));
        o.set("name", Json::str(format!("record-{:05}", i)));
        o.set("active", Json::Bool(i % 3 != 0));
        o.set("score", Json::float((i as f64) * 0.25 - 10.0));
        o.set(
            "tags",
            Json::Array(
                (0..4)
                    .map(|t| Json::str(tags[(i + t) % tags.len()]))
                    .collect(),
            ),
        );
        let mut meta = Json::obj();
        meta.set("group", Json::int((i % 16) as i64));
        meta.set("shard", Json::int((i % 7) as i64));
        meta.set("ok", Json::Bool(i % 2 == 0));
        o.set("meta", meta);
        items.push(o);
    }
    Json::Array(items)
}

pub fn run_agents() -> Result<Vec<BenchRow>, String> {
    let mut rows = Vec::new();

    // 1. JSON serialization + parse round trip.
    {
        let doc = build_json_doc(512);
        let text = doc.stringify();
        let bytes = text.len();
        let parsed = Json::parse(&text).map_err(|e| e.to_string())?;
        if parsed != doc {
            return Err("JSON round trip mismatch in benchmark".to_string());
        }
        let (warmup, iters) = (5usize, 60usize);
        let timing = time_reps(warmup, iters, || {
            let s = doc.stringify();
            let p = Json::parse(std::hint::black_box(&s)).expect("parse");
            std::hint::black_box(p);
        });
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "agent.json.stringify_parse_512records".to_string(),
            category: "agent_runtime".to_string(),
            shape: format!("512 objects, {} serialized bytes", bytes),
            dtype: "utf-8 JSON".to_string(),
            warmup,
            iters,
            total_ms,
            per_iter_ms,
            rate: bytes as f64 / (per_iter_ms / 1000.0) / 1e6,
            rate_unit: "MB/s (round trip)".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("bytes".to_string(), Json::int(bytes as i64)),
                (
                    "roundtrips_per_sec".to_string(),
                    Json::float(1000.0 / per_iter_ms),
                ),
                ("equality_verified".to_string(), Json::Bool(true)),
            ],
            notes:
                "nyx_json stringify + parse of one array of 512 nested objects; equality verified"
                    .to_string(),
        };
        println!(
            "{:<40} {:>9.3} ms  {:>9.2} MB/s  bytes={}",
            row.name, row.per_iter_ms, row.rate, bytes
        );
        rows.push(row);
    }

    // 2. Tool dispatch (single-threaded): registry lookup + validation + closure call + audit.
    let args = Json::parse(r#"{"a":19,"b":23}"#).expect("args");
    let ctx = CallContext::new();
    let expected = Json::float(42.0);
    {
        let reg = registry_with_add();
        let out = reg
            .execute("add", &args, &ctx)
            .map_err(|e| format!("tool execute failed: {}", e))?;
        if out != expected {
            return Err(format!("tool dispatch got {:?}, expected 42", out));
        }
        let (warmup, iters) = (20usize, 2000usize);
        let timing = time_reps(warmup, iters, || {
            let r = reg.execute("add", &args, &ctx).expect("execute");
            std::hint::black_box(r);
        });
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "agent.tool_dispatch.add_sequential".to_string(),
            category: "agent_runtime".to_string(),
            shape: "registry with 3 tools; 1 argument-validated call per iter".to_string(),
            dtype: "nyx_json arguments/result".to_string(),
            warmup,
            iters,
            total_ms,
            per_iter_ms,
            rate: 1000.0 / per_iter_ms,
            rate_unit: "calls/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("per_call_us".to_string(), Json::float(per_iter_ms * 1000.0)),
                ("result".to_string(), Json::float(42.0)),
                ("audit_entries".to_string(), Json::int(reg.audit_entries().len() as i64)),
            ],
            notes: "single-threaded ToolRegistry::execute: policy checks, registry lookup, closure call, audit log"
                .to_string(),
        };
        println!(
            "{:<40} {:>9.3} ms  {:>10.1} calls/s  ({:.2} us/call)",
            row.name,
            row.per_iter_ms,
            row.rate,
            per_iter_ms * 1000.0
        );
        rows.push(row);
    }

    // 3. Concurrent tool dispatch across 8 threads (each thread has its own
    //    CallContext; the registry is shared behind an Arc).
    {
        let reg = Arc::new(registry_with_add());
        let threads = 8usize;
        let per_thread = 1000usize;
        let total_calls = (threads * per_thread) as f64;
        let variants = Arc::new([
            (
                Json::parse(r#"{"a":19,"b":23}"#).expect("args"),
                Json::float(42.0),
            ),
            (
                Json::parse(r#"{"a":20,"b":23}"#).expect("args"),
                Json::float(43.0),
            ),
        ]);
        let run_once = || -> f64 {
            reg.clear_audit();
            let start = std::time::Instant::now();
            std::thread::scope(|s| {
                for _t in 0..threads {
                    let reg = Arc::clone(&reg);
                    let variants = Arc::clone(&variants);
                    s.spawn(move || {
                        let ctx = CallContext::new();
                        for i in 0..per_thread {
                            let (a, want) = &variants[i % 2];
                            let out = reg.execute("add", a, &ctx).expect("execute");
                            assert_eq!(&out, want);
                        }
                    });
                }
            });
            start.elapsed().as_secs_f64() * 1000.0
        };
        let _ = run_once();
        let reps = 30usize;
        let samples: Vec<f64> = (0..reps).map(|_| run_once()).collect();
        let timing = Timing::from_raw(samples);
        let total_ms: f64 = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "agent.tool_dispatch.add_concurrent_8threads".to_string(),
            category: "agent_runtime".to_string(),
            shape: format!("{} threads x {} calls = {} calls per iter", threads, per_thread, total_calls as usize),
            dtype: "nyx_json arguments/result, shared Arc<ToolRegistry>".to_string(),
            warmup: 1,
            iters: reps,
            total_ms,
            per_iter_ms,
            rate: total_calls / (per_iter_ms / 1000.0),
            rate_unit: "calls/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("threads".to_string(), Json::int(threads as i64)),
                ("calls_per_iter".to_string(), Json::int(total_calls as i64)),
                ("per_call_us_wall".to_string(), Json::float(per_iter_ms * 1000.0 / total_calls)),
            ],
            notes: "8 scoped OS threads sharing one ToolRegistry calling with prebuilt JSON arguments; audit log cleared before each measured batch"
                .to_string(),
        };
        println!(
            "{:<40} {:>9.3} ms  {:>10.1} calls/s",
            row.name, row.per_iter_ms, row.rate
        );
        rows.push(row);
    }

    // 4. Agent streaming through MockProvider (no network): count streamed events.
    {
        let text = "nyxo streams deterministic tokens through the provider adapter ".repeat(5);
        let (warmup, iters) = (5usize, 80usize);
        let deltas = std::cell::Cell::new(0usize);
        let run_once = || {
            let provider = MockProvider::new("mock-bench").with_delta_chars(12);
            provider.push_text(&text);
            let mut agent = Agent::new("bench-agent", Box::new(provider));
            deltas.set(0);
            let out = agent
                .run_streaming("hello", |ev| {
                    if matches!(ev, nyx_agents::agent::AgentEvent::TextDelta(_)) {
                        deltas.set(deltas.get() + 1);
                    }
                })
                .expect("agent run");
            (out, deltas.get())
        };
        let (out, d) = run_once();
        let event_count = d;
        if out.output != text || event_count == 0 {
            return Err("streaming benchmark output mismatch".to_string());
        }
        let timing = {
            for _ in 0..warmup {
                let _ = run_once();
            }
            let mut raw = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = std::time::Instant::now();
                let (o, _) = run_once();
                std::hint::black_box(o.output.len());
                raw.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            Timing::from_raw(raw)
        };
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: format!("agent.streaming.mock_text_{}bytes", text.len()),
            category: "agent_runtime".to_string(),
            shape: format!("assistant text {} bytes, delta_chars=12, {} stream events", text.len(), event_count),
            dtype: "utf-8 text deltas".to_string(),
            warmup,
            iters,
            total_ms,
            per_iter_ms,
            rate: 1000.0 / per_iter_ms,
            rate_unit: "runs/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("text_bytes".to_string(), Json::int(text.len() as i64)),
                ("stream_events_per_run".to_string(), Json::int(event_count as i64)),
                ("events_per_sec".to_string(), Json::float(event_count as f64 * 1000.0 / per_iter_ms)),
                ("output_verified".to_string(), Json::Bool(true)),
            ],
            notes: "Agent::run_streaming with MockProvider (in-process, no network); includes agent loop and event accounting"
                .to_string(),
        };
        println!(
            "{:<40} {:>9.3} ms  {:>10.1} runs/s  events={}",
            row.name, row.per_iter_ms, row.rate, event_count
        );
        rows.push(row);
    }

    // 5. Workflow scheduling: 8 parallel tool steps + 1 dependent sequential step.
    {
        let reg = Arc::new(registry_with_add());
        let step_args = Json::parse(r#"{"a":19,"b":23}"#).expect("args");
        let mut steps = Vec::new();
        for i in 0..8 {
            steps.push(Step::tool(
                format!("parallel_{}", i),
                "add",
                step_args.clone(),
            ));
        }
        steps.push(Step::tool(
            "final",
            "add",
            Json::parse(r#"{"a":1,"b":2}"#).expect("args"),
        ));
        let parallel = Step::parallel("fanout", steps[..8].to_vec());
        let wf = Workflow::new("bench_workflow", vec![parallel, steps[8].clone()]);
        let (warmup, iters) = (5usize, 100usize);
        let run_once = || {
            let runner = WorkflowRunner::new(wf.clone(), Arc::clone(&reg));
            let res = runner.run(Json::obj()).expect("workflow run");
            std::hint::black_box(res.log.len());
        };
        let timing = {
            for _ in 0..warmup {
                run_once();
            }
            let mut raw = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = std::time::Instant::now();
                run_once();
                raw.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            Timing::from_raw(raw)
        };
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "agent.workflow.parallel8_plus1".to_string(),
            category: "agent_runtime".to_string(),
            shape: "8 parallel tool steps + 1 sequential tool step".to_string(),
            dtype: "nyx_json workflow variables".to_string(),
            warmup,
            iters,
            total_ms,
            per_iter_ms,
            rate: 1000.0 / per_iter_ms,
            rate_unit: "workflows/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("tool_steps".to_string(), Json::int(9)),
                ("steps_per_sec".to_string(), Json::float(9.0 * 1000.0 / per_iter_ms)),
            ],
            notes: "WorkflowRunner::run on a 9-tool-step workflow with a parallel fan-out; in-process tools, no network"
                .to_string(),
        };
        println!(
            "{:<40} {:>9.3} ms  {:>10.1} workflows/s",
            row.name, row.per_iter_ms, row.rate
        );
        rows.push(row);
    }

    // 6. Vector index: 2048 vectors of dim 128, top-10 cosine search.
    {
        let dim = 128usize;
        let n = 2048usize;
        let mut index = VectorIndex::new(dim, Metric::Cosine).map_err(|e| e.to_string())?;
        let flat = det_f32(500, n * dim, 1.0);
        for i in 0..n {
            let v = &flat[i * dim..(i + 1) * dim];
            let mut meta = Json::obj();
            meta.set("group", Json::int((i % 8) as i64));
            meta.set("bucket", Json::int((i % 32) as i64));
            index
                .add(format!("doc-{:05}", i), v, meta)
                .map_err(|e| e.to_string())?;
        }
        let query = &flat[17 * dim..18 * dim];
        let hits = index.search(query, 10, None).map_err(|e| e.to_string())?;
        if hits.len() != 10 {
            return Err("vector search did not return k hits".to_string());
        }
        let top_id = hits[0].id.clone();
        let top_score = hits[0].score;
        let (warmup, iters) = (20usize, 400usize);
        let timing = time_reps(warmup, iters, || {
            let h = index.search(query, 10, None).expect("search");
            std::hint::black_box(h.len());
        });
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "agent.vector_index.cosine_2048x128_top10".to_string(),
            category: "vector_search".to_string(),
            shape: format!("{} vectors, dim {}, k=10, metric=cosine, no filter", n, dim),
            dtype: "float32 vectors, nyx_json metadata".to_string(),
            warmup,
            iters,
            total_ms,
            per_iter_ms,
            rate: 1000.0 / per_iter_ms,
            rate_unit: "queries/s".to_string(),
            flops_per_iter: Some((n * dim * 2) as f64),
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("latency_us".to_string(), Json::float(per_iter_ms * 1000.0)),
                ("top_id".to_string(), Json::str(top_id.clone())),
                ("top_score".to_string(), Json::float(top_score as f64)),
                ("vectors".to_string(), Json::int(n as i64)),
                ("dim".to_string(), Json::int(dim as i64)),
            ],
            notes: "brute-force exact cosine search with metadata clone; single-threaded"
                .to_string(),
        };
        println!(
            "{:<40} {:>9.3} ms  {:>10.1} queries/s  ({:.1} us/query) top={}",
            row.name,
            row.per_iter_ms,
            row.rate,
            per_iter_ms * 1000.0,
            top_id
        );
        rows.push(row);
    }

    // 7. Filtered vector search (metadata filter on group=3).
    {
        let dim = 128usize;
        let n = 2048usize;
        let mut index = VectorIndex::new(dim, Metric::Cosine).map_err(|e| e.to_string())?;
        let flat = det_f32(500, n * dim, 1.0);
        for i in 0..n {
            let v = &flat[i * dim..(i + 1) * dim];
            let mut meta = Json::obj();
            meta.set("group", Json::int((i % 8) as i64));
            meta.set("bucket", Json::int((i % 32) as i64));
            index
                .add(format!("doc-{:05}", i), v, meta)
                .map_err(|e| e.to_string())?;
        }
        let filter = nyx_agents::vector::Filter::from_json_str(r#"{"group":3}"#)
            .map_err(|e| e.to_string())?;
        let query = &flat[17 * dim..18 * dim];
        let hits = index
            .search(query, 10, Some(&filter))
            .map_err(|e| e.to_string())?;
        if hits.len() != 10 || hits.iter().any(|h| h.id.is_empty()) {
            return Err("filtered vector search failed".to_string());
        }
        let (warmup, iters) = (20usize, 400usize);
        let timing = time_reps(warmup, iters, || {
            let h = index.search(query, 10, Some(&filter)).expect("search");
            std::hint::black_box(h.len());
        });
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "agent.vector_index.cosine_2048x128_top10_filtered".to_string(),
            category: "vector_search".to_string(),
            shape: format!(
                "{} vectors, dim {}, k=10, filter group=3 (1/8 match)",
                n, dim
            ),
            dtype: "float32 vectors, nyx_json metadata".to_string(),
            warmup,
            iters,
            total_ms,
            per_iter_ms,
            rate: 1000.0 / per_iter_ms,
            rate_unit: "queries/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("latency_us".to_string(), Json::float(per_iter_ms * 1000.0)),
                ("top_id".to_string(), Json::str(hits[0].id.clone())),
                ("matching_vectors".to_string(), Json::int((n / 8) as i64)),
            ],
            notes: "metadata filter evaluated per entry before similarity scoring".to_string(),
        };
        println!(
            "{:<40} {:>9.3} ms  {:>10.1} queries/s  ({:.1} us/query)",
            row.name,
            row.per_iter_ms,
            row.rate,
            per_iter_ms * 1000.0
        );
        rows.push(row);
    }

    // 8. Retriever: chunk + embed + index 96 documents, then search.
    {
        let embedder = HashingEmbedder::new(256).map_err(|e| e.to_string())?;
        let mut retriever = Retriever::new(Box::new(embedder)).map_err(|e| e.to_string())?;
        let vocab = [
            "tensor",
            "kernel",
            "vector",
            "autograd",
            "transformer",
            "attention",
            "agent",
            "tool",
            "retrieval",
            "chunk",
            "memory",
            "workflow",
            "nyxo",
            "compiler",
            "graph",
            "fusion",
            "matrix",
            "softmax",
            "layernorm",
            "token",
        ];
        let mut docs = Vec::new();
        for d in 0..96usize {
            let mut text = String::new();
            for i in 0..140usize {
                let w = vocab[(d * 7 + i * 13 + (i * i) % 11) % vocab.len()];
                text.push_str(w);
                if i % 12 == 11 {
                    text.push_str(".\n\n");
                } else {
                    text.push(' ');
                }
            }
            let mut doc = Document::new(format!("doc-{:03}", d), text);
            doc.metadata = Json::obj();
            doc.metadata.set("group", Json::int((d % 4) as i64));
            docs.push(doc);
        }
        let strategy = ChunkStrategy::Words {
            max_words: 40,
            overlap_words: 8,
        };
        let indexed = retriever
            .index_documents(&docs, &strategy)
            .map_err(|e| e.to_string())?;
        if indexed == 0 || retriever.is_empty() {
            return Err("retriever indexed no chunks".to_string());
        }
        let query = "nyxo tensor kernel compiler graph fusion attention";
        let hits = retriever
            .search(query, 5, None)
            .map_err(|e| e.to_string())?;
        if hits.len() != 5 {
            return Err("retriever search did not return 5 hits".to_string());
        }
        let top_doc = hits[0].chunk.doc_id.clone();
        let (warmup, iters) = (10usize, 200usize);
        let timing = time_reps(warmup, iters, || {
            let h = retriever.search(query, 5, None).expect("retriever search");
            std::hint::black_box(h.len());
        });
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "agent.retriever.hashing256_search_top5".to_string(),
            category: "rag".to_string(),
            shape: format!("96 docs -> {} indexed chunks, dim 256, k=5, Words(40, overlap 8)", indexed),
            dtype: "float32 hashing embeddings".to_string(),
            warmup,
            iters,
            total_ms,
            per_iter_ms,
            rate: 1000.0 / per_iter_ms,
            rate_unit: "queries/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("latency_us".to_string(), Json::float(per_iter_ms * 1000.0)),
                ("indexed_chunks".to_string(), Json::int(indexed as i64)),
                ("top_doc".to_string(), Json::str(top_doc)),
                ("top_score".to_string(), Json::float(hits[0].score as f64)),
            ],
            notes: "Retriever::search = HashingEmbedder (256-dim) query embedding + exact cosine vector search over chunks"
                .to_string(),
        };
        println!(
            "{:<40} {:>9.3} ms  {:>10.1} queries/s  ({:.1} us/query) chunks={}",
            row.name,
            row.per_iter_ms,
            row.rate,
            per_iter_ms * 1000.0,
            indexed
        );
        rows.push(row);

        // 9. Context construction (search + ranked prompt assembly under budget).
        let ctx_res = retriever
            .build_context(query, 5, 900, None)
            .map_err(|e| e.to_string())?;
        let ctx_chars = ctx_res.text.len();
        if ctx_chars == 0 || ctx_chars > 900 {
            return Err("retriever context budget violated".to_string());
        }
        let (warmup, iters) = (10usize, 200usize);
        let timing = time_reps(warmup, iters, || {
            let c = retriever
                .build_context(query, 5, 900, None)
                .expect("build_context");
            std::hint::black_box(c.text.len());
        });
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "agent.retriever.build_context_900chars".to_string(),
            category: "rag".to_string(),
            shape: format!("search top-5 + context assembly, max_chars=900, {} chars returned", ctx_chars),
            dtype: "utf-8 context with source annotations".to_string(),
            warmup,
            iters,
            total_ms,
            per_iter_ms,
            rate: 1000.0 / per_iter_ms,
            rate_unit: "contexts/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("latency_us".to_string(), Json::float(per_iter_ms * 1000.0)),
                ("context_chars".to_string(), Json::int(ctx_chars as i64)),
                ("sources".to_string(), Json::int(ctx_res.sources.len() as i64)),
            ],
            notes: "Retriever::build_context: search + ranked '[n] doc (chunk, score)' block assembly with char budget"
                .to_string(),
        };
        println!(
            "{:<40} {:>9.3} ms  {:>10.1} contexts/s  chars={}",
            row.name, row.per_iter_ms, row.rate, ctx_chars
        );
        rows.push(row);
    }

    Ok(rows)
}
