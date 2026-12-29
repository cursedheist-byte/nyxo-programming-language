//! Agent, JSON, tool-dispatch, workflow, retrieval and vector-search
//! benchmarks using `nyx_json` and `nyx_agents`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use nyx_agents::agent::{Agent, AgentLimits};
use nyx_agents::ann::{AnnConfig, AnnIndex};
use nyx_agents::chunk::ChunkStrategy;
use nyx_agents::data::Document;
use nyx_agents::embed::HashingEmbedder;
use nyx_agents::message::ToolCall;
use nyx_agents::provider::MockProvider;
use nyx_agents::retriever::Retriever;
use nyx_agents::sse::OpenAiStreamDecoder;
use nyx_agents::tools::{
    CallContext, Capability, FnTool, ToolArgs, ToolPolicy, ToolRegistry, ToolSpec,
};
use nyx_agents::vector::{Filter, Metric, SearchHit, VectorIndex};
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

const ANN_DIM: usize = 128;
const ANN_VECTORS: usize = 2048;
const ANN_CLUSTERS: usize = 32;
const ANN_QUERIES: usize = 32;
const ANN_K: usize = 10;

/// Deterministic synthetic clustered float32 dataset for the ANN rows:
/// 32 centers in [-1, 1]^128 (`det_f32`), 64 noisy points per center and 32
/// held-out queries (one near each center).  All points are generated from
/// `det_f32` so the exact and ANN indexes see bit-identical inputs.
fn ann_dataset() -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Json>) {
    let centers: Vec<Vec<f32>> = (0..ANN_CLUSTERS)
        .map(|c| det_f32(100 + c as u64, ANN_DIM, 1.0))
        .collect();
    let mut vectors = Vec::with_capacity(ANN_VECTORS);
    let mut metas = Vec::with_capacity(ANN_VECTORS);
    for i in 0..ANN_VECTORS {
        let c = i % ANN_CLUSTERS;
        let noise = det_f32(1_000 + i as u64, ANN_DIM, 0.25);
        let v: Vec<f32> = (0..ANN_DIM).map(|j| centers[c][j] + noise[j]).collect();
        vectors.push(v);
        let mut m = Json::obj();
        m.set("group", Json::int((i % 8) as i64));
        m.set("cluster", Json::int(c as i64));
        metas.push(m);
    }
    let queries: Vec<Vec<f32>> = (0..ANN_QUERIES)
        .map(|q| {
            let c = (q * 5 + 3) % ANN_CLUSTERS;
            let noise = det_f32(5_000 + q as u64, ANN_DIM, 0.20);
            (0..ANN_DIM).map(|j| centers[c][j] + noise[j]).collect()
        })
        .collect();
    (vectors, queries, metas)
}

fn exact_hits_for(
    vectors: &[Vec<f32>],
    metas: &[Json],
    queries: &[Vec<f32>],
    filter: Option<&Filter>,
) -> Result<Vec<Vec<SearchHit>>, String> {
    let mut index = VectorIndex::new(ANN_DIM, Metric::Cosine).map_err(|e| e.to_string())?;
    for i in 0..vectors.len() {
        index
            .add(format!("doc-{:05}", i), &vectors[i], metas[i].clone())
            .map_err(|e| e.to_string())?;
    }
    let mut out = Vec::with_capacity(queries.len());
    for q in queries {
        let hits = index.search(q, ANN_K, filter).map_err(|e| e.to_string())?;
        if hits.len() != ANN_K {
            return Err(format!(
                "exact reference search returned {} hits, expected {}",
                hits.len(),
                ANN_K
            ));
        }
        out.push(hits);
    }
    Ok(out)
}

fn ann_recall_count(exact: &[Vec<SearchHit>], approx: &[Vec<SearchHit>]) -> (usize, usize) {
    let mut found = 0usize;
    let mut total = 0usize;
    for (e, a) in exact.iter().zip(approx.iter()) {
        total += e.len();
        for hit in a {
            if e.iter().any(|x| x.id == hit.id) {
                found += 1;
            }
        }
    }
    (found, total)
}

fn ann_all_hits(
    ann: &AnnIndex,
    queries: &[Vec<f32>],
    filter: Option<&Filter>,
) -> Result<Vec<Vec<SearchHit>>, String> {
    let mut hits = Vec::with_capacity(queries.len());
    for q in queries {
        let h = ann.search(q, ANN_K, filter).map_err(|e| e.to_string())?;
        if h.len() != ANN_K {
            return Err(format!(
                "ANN search returned {} hits, expected {}",
                h.len(),
                ANN_K
            ));
        }
        hits.push(h);
    }
    Ok(hits)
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
            let provider = MockProvider::new("mock-bench")
                .with_delta_chars(12)
                .without_request_log();
            provider.push_text(&text);
            let mut agent = Agent::new_with_tools(
                "bench-agent",
                Box::new(provider),
                Arc::new(ToolRegistry::new()),
            );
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
            notes: "Agent::run_streaming with MockProvider (in-process, no network); includes agent loop and event accounting; empty tool registry and mock request log disabled on both sides (matches Python reference Agent with no tools and no request log)"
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

    // =====================================================================
    // P6 rows: HNSW ANN search / filtering / batch / mutations / persistence,
    // OpenAI SSE stream decoding, and bounded-parallel agent tool batches.
    // All of these are NYXO-only on this host (no FAISS/hnswlib installed);
    // each carries a protocol-declared self-check.
    // =====================================================================

    // 10-13. HNSW ANN over 2,048 clustered 128-d float32 vectors.
    {
        let (vectors, queries, metas) = ann_dataset();
        let exact_unfiltered = exact_hits_for(&vectors, &metas, &queries, None)?;
        let filter = Filter::from_json_str(r#"{"group":3}"#).map_err(|e| e.to_string())?;
        let exact_filtered = exact_hits_for(&vectors, &metas, &queries, Some(&filter))?;
        if exact_filtered.iter().any(|h| h.len() != ANN_K) {
            return Err("exact filtered search returned too few hits".to_string());
        }

        let build_started = Instant::now();
        let mut ann = AnnIndex::with_config(
            AnnConfig::new(ANN_DIM, Metric::Cosine)
                .with_m(16)
                .with_ef_construction(200)
                .with_ef_search(64),
        )
        .map_err(|e| e.to_string())?;
        for i in 0..vectors.len() {
            ann.add(format!("doc-{:05}", i), &vectors[i], metas[i].clone())
                .map_err(|e| e.to_string())?;
        }
        let ann_build_ms = build_started.elapsed().as_secs_f64() * 1000.0;
        if ann.len() != ANN_VECTORS || ann.node_count() != ANN_VECTORS {
            return Err("ANN build produced unexpected vector counts".to_string());
        }

        let approx_unfiltered = ann
            .search_batch(&queries, ANN_K, None)
            .map_err(|e| e.to_string())?;
        if approx_unfiltered.iter().any(|h| h.len() != ANN_K) {
            return Err("ANN batch search returned too few hits".to_string());
        }
        let (found, total) = ann_recall_count(&exact_unfiltered, &approx_unfiltered);
        let recall = found as f64 / total as f64;
        let recall_error = 1.0 - recall;
        if recall_error > 0.05 + 1e-12 {
            return Err(format!(
                "ANN unfiltered recall@10 {:.4} fails the pre-registered >= 0.95 self-check",
                recall
            ));
        }
        let approx_filtered = ann_all_hits(&ann, &queries, Some(&filter))?;
        let (found_f, total_f) = ann_recall_count(&exact_filtered, &approx_filtered);
        let recall_f = found_f as f64 / total_f as f64;
        let recall_error_f = 1.0 - recall_f;
        if recall_error_f > 0.05 + 1e-12 {
            return Err(format!(
                "ANN filtered recall@10 {:.4} fails the pre-registered >= 0.95 self-check",
                recall_f
            ));
        }
        let top = &approx_unfiltered[0][0];
        let exact_top = &exact_unfiltered[0][0];
        if top.id != exact_top.id || (top.score - exact_top.score).abs() > 1e-6 {
            return Err(format!(
                "ANN top-1 mismatch: ANN {} ({}) vs exact {} ({})",
                top.id, top.score, exact_top.id, exact_top.score
            ));
        }
        let top_filtered = &approx_filtered[0][0];
        let exact_top_filtered = &exact_filtered[0][0];
        if top_filtered.id != exact_top_filtered.id
            || (top_filtered.score - exact_top_filtered.score).abs() > 1e-6
        {
            return Err("ANN filtered top-1 mismatch against exact search".to_string());
        }

        // 10. Single-query HNSW top-10 search (unfiltered).
        let (warmup, iters) = (20usize, 400usize);
        let timing = time_reps(warmup, iters, || {
            let h = ann.search(&queries[0], ANN_K, None).expect("ann search");
            std::hint::black_box(h.len());
        });
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "agent.ann.cosine_2048x128_top10".to_string(),
            category: "ann_search".to_string(),
            shape: format!(
                "2048 clustered vectors, dim {}, k={}, metric=cosine, M=16, ef_construction=200, ef_search=64, no filter",
                ANN_DIM, ANN_K
            ),
            dtype: "float32 vectors, f64 scoring, nyx_json metadata".to_string(),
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
                ("top_id".to_string(), Json::str(top.id.clone())),
                ("top_score".to_string(), Json::float(top.score as f64)),
                ("vectors".to_string(), Json::int(ANN_VECTORS as i64)),
                ("dim".to_string(), Json::int(ANN_DIM as i64)),
                ("m".to_string(), Json::int(16)),
                ("ef_construction".to_string(), Json::int(200)),
                ("ef_search".to_string(), Json::int(64)),
                ("ann_queries".to_string(), Json::int(ANN_QUERIES as i64)),
                (
                    "ann_build_ms".to_string(),
                    Json::float(round6(ann_build_ms)),
                ),
                ("ann_recall_at_10".to_string(), Json::float(recall)),
                (
                    "ann_recall_at_10_error".to_string(),
                    Json::float(recall_error),
                ),
                ("ann_recall_self_check_bound".to_string(), Json::float(0.05)),
                ("self_verified".to_string(), Json::Bool(true)),
            ],
            notes: "nyx_agents::ann::AnnIndex HNSW search (deterministic seed), unfiltered; recall@10 over 32 held-out queries verified against NYXO exact VectorIndex (>= 0.95); NYXO-only row (FAISS/hnswlib unavailable)".to_string(),
        };
        println!(
            "{:<46} {:>9.4} ms  {:>10.1} queries/s  recall@10={:.3}",
            row.name, row.per_iter_ms, row.rate, recall
        );
        rows.push(row);

        // 11. Filtered HNSW top-10 search (metadata filter group=3, 1/8 match).
        let (warmup, iters) = (20usize, 400usize);
        let timing = time_reps(warmup, iters, || {
            let h = ann
                .search(&queries[0], ANN_K, Some(&filter))
                .expect("ann filtered search");
            std::hint::black_box(h.len());
        });
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "agent.ann.cosine_2048x128_top10_filtered".to_string(),
            category: "ann_search".to_string(),
            shape: format!(
                "2048 clustered vectors, dim {}, k={}, filter group=3 (256 matches), M=16, ef_construction=200, ef_search=64",
                ANN_DIM, ANN_K
            ),
            dtype: "float32 vectors, f64 scoring, nyx_json metadata".to_string(),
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
                ("top_id".to_string(), Json::str(top_filtered.id.clone())),
                ("top_score".to_string(), Json::float(top_filtered.score as f64)),
                ("vectors".to_string(), Json::int(ANN_VECTORS as i64)),
                ("matching_vectors".to_string(), Json::int(256)),
                ("m".to_string(), Json::int(16)),
                ("ef_search".to_string(), Json::int(64)),
                ("ann_queries".to_string(), Json::int(ANN_QUERIES as i64)),
                (
                    "ann_filtered_recall_at_10".to_string(),
                    Json::float(recall_f),
                ),
                (
                    "ann_filtered_recall_at_10_error".to_string(),
                    Json::float(recall_error_f),
                ),
                (
                    "ann_filtered_recall_self_check_bound".to_string(),
                    Json::float(0.05),
                ),
                ("self_verified".to_string(), Json::Bool(true)),
            ],
            notes: "nyx_agents::ann::AnnIndex HNSW search with Filter(group=3); filter evaluated on collection while tombstones/non-matching nodes still route the graph; recall@10 over 32 held-out queries verified against NYXO exact filtered VectorIndex (>= 0.95); NYXO-only row".to_string(),
        };
        println!(
            "{:<46} {:>9.4} ms  {:>10.1} queries/s  filtered recall@10={:.3}",
            row.name, row.per_iter_ms, row.rate, recall_f
        );
        rows.push(row);

        // 12. Batch HNSW search: 32 queries through search_batch per iteration.
        let (warmup, iters) = (5usize, 120usize);
        let timing = time_reps(warmup, iters, || {
            let hs = ann
                .search_batch(&queries, ANN_K, None)
                .expect("ann batch search");
            std::hint::black_box(hs.len());
        });
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "agent.ann.cosine_2048x128_batch32_top10".to_string(),
            category: "ann_search".to_string(),
            shape: format!(
                "2048 clustered vectors, dim {}, k={}, batch of {} queries per iter, M=16, ef_construction=200, ef_search=64",
                ANN_DIM, ANN_K, ANN_QUERIES
            ),
            dtype: "float32 vectors, f64 scoring, nyx_json metadata".to_string(),
            warmup,
            iters,
            total_ms,
            per_iter_ms,
            rate: ANN_QUERIES as f64 * 1000.0 / per_iter_ms,
            rate_unit: "queries/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("latency_us".to_string(), Json::float(per_iter_ms * 1000.0)),
                (
                    "per_query_us".to_string(),
                    Json::float(per_iter_ms * 1000.0 / ANN_QUERIES as f64),
                ),
                (
                    "queries_per_iter".to_string(),
                    Json::int(ANN_QUERIES as i64),
                ),
                ("vectors".to_string(), Json::int(ANN_VECTORS as i64)),
                ("ann_recall_at_10".to_string(), Json::float(recall)),
                (
                    "ann_recall_at_10_error".to_string(),
                    Json::float(recall_error),
                ),
                ("ann_recall_self_check_bound".to_string(), Json::float(0.05)),
                ("self_verified".to_string(), Json::Bool(true)),
            ],
            notes: "nyx_agents::ann::AnnIndex::search_batch over 32 held-out queries (one Vec<Vec<SearchHit>> batch per measurement); recall@10 verified against exact VectorIndex (>= 0.95); NYXO-only row".to_string(),
        };
        println!(
            "{:<46} {:>9.4} ms/batch  {:>10.1} queries/s  ({:.1} us/query)",
            row.name,
            row.per_iter_ms,
            row.rate,
            per_iter_ms * 1000.0 / ANN_QUERIES as f64
        );
        rows.push(row);

        // 13. Persistence roundtrip: AnnIndex::save (atomic tmp+rename) + load
        //     on a smaller 128-vector index so a JSON save+load roundtrip is
        //     measurable without spending seconds per rep in nyx_json parsing
        //     (disclosed in the protocol).
        const PERSIST_VECTORS: usize = 128;
        let mut persist_idx = AnnIndex::with_config(
            AnnConfig::new(ANN_DIM, Metric::Cosine)
                .with_m(16)
                .with_ef_construction(200)
                .with_ef_search(64),
        )
        .map_err(|e| e.to_string())?;
        for i in 0..PERSIST_VECTORS {
            persist_idx
                .add(format!("doc-{:05}", i), &vectors[i], metas[i].clone())
                .map_err(|e| e.to_string())?;
        }
        let persist_expected_json = persist_idx.to_json();
        let ann_path = std::env::temp_dir().join(format!(
            "nyxo_ann_bench_{}_persist.json",
            std::process::id()
        ));
        let (warmup, iters) = (1usize, 30usize);
        let timing = time_reps(warmup, iters, || {
            persist_idx.save(&ann_path).expect("ann save");
            let loaded = AnnIndex::load(&ann_path).expect("ann load");
            std::hint::black_box(loaded.len());
        });
        let loaded = AnnIndex::load(&ann_path).map_err(|e| e.to_string())?;
        let roundtrip_ok =
            loaded.to_json() == persist_expected_json && loaded.len() == PERSIST_VECTORS;
        let file_bytes = std::fs::metadata(&ann_path).map(|m| m.len()).unwrap_or(0);
        let _ = std::fs::remove_file(&ann_path);
        if !roundtrip_ok {
            return Err("ANN persistence roundtrip mismatch".to_string());
        }
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "agent.ann.persistence_save_load_128x128".to_string(),
            category: "ann_persistence".to_string(),
            shape: format!(
                "{} clustered vectors, dim {}, save (temp file, atomic rename) + load + graph validation",
                PERSIST_VECTORS, ANN_DIM
            ),
            dtype: "nyxo.ann_index.v1 JSON (float32 vectors, metadata, graph, RNG state)".to_string(),
            warmup,
            iters,
            total_ms,
            per_iter_ms,
            rate: 1000.0 / per_iter_ms,
            rate_unit: "roundtrips/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("latency_us".to_string(), Json::float(per_iter_ms * 1000.0)),
                ("vectors".to_string(), Json::int(PERSIST_VECTORS as i64)),
                ("dim".to_string(), Json::int(ANN_DIM as i64)),
                ("file_bytes".to_string(), Json::int(file_bytes as i64)),
                (
                    "persistence_format".to_string(),
                    Json::str("nyxo.ann_index.v1"),
                ),
                ("ann_persistence_mismatches".to_string(), Json::int(0)),
                ("self_verified".to_string(), Json::Bool(true)),
            ],
            notes: "timed per rep: AnnIndex::save (write JSON to temp file, atomic rename) + AnnIndex::load (parse + strict graph validation) on a 128-vector, dim-128 index; verified after timing that reloaded index to_json() is identical and live count is 128; save+load cost is dominated by nyx_json serialization/parsing; NYXO-only row".to_string(),
        };
        println!(
            "{:<46} {:>9.3} ms  {:>10.2} roundtrips/s  bytes={}",
            row.name, row.per_iter_ms, row.rate, file_bytes
        );
        rows.push(row);
    }

    // 14. Incremental ANN mutations: 16 removes + 16 inserts + 16 upsert
    //     replacements per timed batch on a 2,064-live-vector index.
    {
        let (vectors, queries, metas) = ann_dataset();
        let mut inc = AnnIndex::with_config(
            AnnConfig::new(ANN_DIM, Metric::Cosine)
                .with_m(16)
                .with_ef_construction(200)
                .with_ef_search(64),
        )
        .map_err(|e| e.to_string())?;
        for i in 0..vectors.len() {
            inc.add(format!("doc-{:05}", i), &vectors[i], metas[i].clone())
                .map_err(|e| e.to_string())?;
        }
        let hot_meta = |j: usize| {
            let mut m = Json::obj();
            m.set("group", Json::int((j % 8) as i64));
            m.set("hot", Json::Bool(true));
            m
        };
        for j in 0..16usize {
            inc.add(
                format!("hot-{:02}", j),
                &queries[j % ANN_QUERIES],
                hot_meta(j),
            )
            .map_err(|e| e.to_string())?;
        }
        if inc.len() != ANN_VECTORS + 16 {
            return Err("ANN incremental setup count mismatch".to_string());
        }
        let warmup = 2usize;
        let iters = 30usize;
        let mut rep = 0usize;
        let timing = time_reps(warmup, iters, || {
            let r = rep;
            rep += 1;
            for j in 0..16usize {
                let id = format!("doc-{:05}", r * 16 + j);
                if !inc.remove(&id) {
                    panic!("ANN incremental remove missed live id {}", id);
                }
            }
            for j in 0..16usize {
                let id = format!("ins-{}-{:02}", r, j);
                inc.upsert(id, &queries[(r + j) % ANN_QUERIES], hot_meta(j))
                    .expect("ANN incremental insert");
            }
            for j in 0..16usize {
                let id = format!("hot-{:02}", j);
                inc.upsert(id, &queries[(r * 3 + j) % ANN_QUERIES], hot_meta(j))
                    .expect("ANN incremental replace");
            }
        });
        let total_reps = warmup + iters;
        let mut errors = 0usize;
        if inc.len() != ANN_VECTORS + 16 {
            errors += 1;
        }
        for r in 0..total_reps {
            for j in 0..16usize {
                if inc.contains(&format!("doc-{:05}", r * 16 + j)) {
                    errors += 1;
                }
                if !inc.contains(&format!("ins-{}-{:02}", r, j)) {
                    errors += 1;
                }
            }
        }
        for j in 0..16usize {
            if !inc.contains(&format!("hot-{:02}", j)) {
                errors += 1;
            }
        }
        let post_hits = inc
            .search(&queries[0], ANN_K, None)
            .map_err(|e| e.to_string())?;
        if post_hits.len() != ANN_K {
            errors += 1;
        }
        if inc.node_count() != ANN_VECTORS + 16 + total_reps * 32 {
            errors += 1;
        }
        if errors != 0 {
            return Err(format!(
                "ANN incremental mutation verification failed with {} errors",
                errors
            ));
        }
        let mutations_per_iter = 48usize;
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "agent.ann.incremental_update_2048x128".to_string(),
            category: "ann_mutation".to_string(),
            shape: "2064 live vectors (2048 base + 16 hot); per batch: 16 removes + 16 inserts + 16 upsert replacements = 48 mutations".to_string(),
            dtype: "float32 vectors, nyx_json metadata, tombstoned graph nodes".to_string(),
            warmup,
            iters,
            total_ms,
            per_iter_ms,
            rate: mutations_per_iter as f64 * 1000.0 / per_iter_ms,
            rate_unit: "mutations/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("latency_us".to_string(), Json::float(per_iter_ms * 1000.0)),
                (
                    "mutations_per_iter".to_string(),
                    Json::int(mutations_per_iter as i64),
                ),
                ("live_vectors".to_string(), Json::int((ANN_VECTORS + 16) as i64)),
                ("live_vectors_after".to_string(), Json::int(inc.len() as i64)),
                ("nodes_after".to_string(), Json::int(inc.node_count() as i64)),
                (
                    "tombstones_after".to_string(),
                    Json::int(inc.deleted_count() as i64),
                ),
                ("ann_update_errors".to_string(), Json::int(0)),
                ("self_verified".to_string(), Json::Bool(true)),
            ],
            notes: "timed per rep: 16 removes of live base ids, 16 inserts of new ids, 16 upserts replacing existing hot ids; after timing verified live count 2064, all removes gone, all insert/hot ids present, node/tombstone counts and a top-10 search; NYXO-only row".to_string(),
        };
        println!(
            "{:<46} {:>9.4} ms  {:>10.1} mutations/s  nodes={} tombstones={}",
            row.name,
            row.per_iter_ms,
            row.rate,
            inc.node_count(),
            inc.deleted_count()
        );
        rows.push(row);
    }

    // 15. OpenAI-compatible SSE stream decoding: 128 content deltas + finish
    //     event + [DONE], fed in 97-byte chunks so JSON events split across
    //     chunks.
    {
        let mut doc = String::new();
        let mut expected = String::new();
        for i in 0..128usize {
            let piece = format!("tok{} ", i);
            expected.push_str(&piece);
            doc.push_str(&format!(
                "data: {{\"id\":\"chatcmpl-bench\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-bench\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                piece
            ));
        }
        doc.push_str(
            "data: {\"id\":\"chatcmpl-bench\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-bench\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        );
        doc.push_str("data: [DONE]\n\n");
        let chunk_size = 97usize;
        let doc_bytes = doc.len();
        let expected_events = 130usize;
        let decode_once = || -> Result<(usize, usize), String> {
            let mut decoder = OpenAiStreamDecoder::new();
            let mut deltas = 0usize;
            for raw in doc.as_bytes().chunks(chunk_size) {
                let s = std::str::from_utf8(raw).map_err(|e| e.to_string())?;
                decoder
                    .feed(s, &mut |_piece| {
                        deltas += 1;
                    })
                    .map_err(|e| e.to_string())?;
            }
            let response = decoder
                .finish(&mut |_piece| {
                    deltas += 1;
                })
                .map_err(|e| e.to_string())?
                .ok_or_else(|| "SSE decoder treated stream as non-SSE".to_string())?;
            let events = decoder.events();
            let ok = decoder.saw_sse()
                && events == expected_events
                && deltas == 128
                && response.message.text() == expected
                && response.finish_reason.as_deref() == Some("stop")
                && response.model.as_deref() == Some("gpt-bench");
            if !ok {
                return Err(format!(
                    "SSE decode mismatch: events={} deltas={} text_len={} expected_len={} finish={:?} model={:?}",
                    events,
                    deltas,
                    response.message.text().len(),
                    expected.len(),
                    response.finish_reason,
                    response.model
                ));
            }
            Ok((events, response.message.text().len()))
        };
        let (events_checked, output_bytes) = decode_once()?;
        let (warmup, iters) = (5usize, 120usize);
        let timing = time_reps(warmup, iters, || {
            let (events, _) = decode_once().expect("SSE decode");
            std::hint::black_box(events);
        });
        let total_ms = timing.total_ms;
        let per_iter_ms = timing.median_ms;
        let timing_extra = timing.as_extra();
        let row = BenchRow {
            name: "agent.sse.decode_openai_stream_128deltas".to_string(),
            category: "sse_stream".to_string(),
            shape: format!(
                "128 content delta events + finish event + [DONE], {} bytes fed in {}-byte chunks",
                doc_bytes, chunk_size
            ),
            dtype: "UTF-8 text/event-stream SSE + JSON delta payloads".to_string(),
            warmup,
            iters,
            total_ms,
            per_iter_ms,
            rate: 128.0 * 1000.0 / per_iter_ms,
            rate_unit: "delta events/s".to_string(),
            flops_per_iter: None,
            fingerprint: None,
            extra: vec![
                timing_extra,
                ("latency_us".to_string(), Json::float(per_iter_ms * 1000.0)),
                ("input_bytes".to_string(), Json::int(doc_bytes as i64)),
                ("chunk_bytes".to_string(), Json::int(chunk_size as i64)),
                ("deltas_per_iter".to_string(), Json::int(128)),
                (
                    "events_per_iter".to_string(),
                    Json::int(events_checked as i64),
                ),
                (
                    "output_bytes".to_string(),
                    Json::int(output_bytes as i64),
                ),
                (
                    "mb_per_sec".to_string(),
                    Json::float(doc_bytes as f64 / (per_iter_ms / 1000.0) / 1e6),
                ),
                ("sse_decode_mismatches".to_string(), Json::int(0)),
                ("self_verified".to_string(), Json::Bool(true)),
            ],
            notes: "timed per rep: create OpenAiStreamDecoder, feed the complete SSE stream in 97-byte chunks, finish(); verified content (128 deltas), event count (130 incl. [DONE]), finish_reason, model; no network; NYXO-only row".to_string(),
        };
        println!(
            "{:<46} {:>9.4} ms  {:>10.1} events/s  ({:.1} MB/s)",
            row.name,
            row.per_iter_ms,
            row.rate,
            doc_bytes as f64 / (per_iter_ms / 1000.0) / 1e6
        );
        rows.push(row);
    }

    // 16-17. Agent tool batch: 8 tool calls each sleeping 2 ms, executed with
    //        max_parallel_tools = 1 (sequential) and 4 (bounded parallel).
    {
        let schema = Json::parse(
            r#"{"type":"object","properties":{"i":{"type":"integer"}},"required":["i"]}"#,
        )
        .map_err(|e| e.to_string())?;
        let mut reg = ToolRegistry::new();
        reg.register_fn(
            ToolSpec::new(
                "sleepy",
                "Sleep 2ms then double input",
                schema,
                vec![Capability::Compute],
            ),
            ToolPolicy::compute(),
            |args, _ctx| {
                let a = ToolArgs::new(args);
                let i = a.i64("i")?;
                std::thread::sleep(Duration::from_millis(2));
                Ok(Json::int(i * 2))
            },
        )
        .map_err(|e| e.to_string())?;
        let reg = Arc::new(reg);
        let calls = 8usize;
        let run_batch = |workers: usize| -> Result<usize, String> {
            let mock = Arc::new(MockProvider::new("mock-bench").without_request_log());
            let tool_calls: Vec<ToolCall> = (0..calls)
                .map(|i| {
                    let mut args = Json::obj();
                    args.set("i", Json::int(i as i64));
                    ToolCall::new(format!("c{}", i), "sleepy", args)
                })
                .collect();
            mock.push_tool_calls(tool_calls);
            mock.push_text("done");
            let mut agent = Agent::new(
                "bench-tool-batch",
                Box::new(Arc::clone(&mock) as Arc<dyn nyx_agents::provider::Provider>),
            );
            agent.tools = Arc::clone(&reg);
            agent.limits = AgentLimits {
                max_parallel_tools: workers,
                provider_retries: 0,
                ..AgentLimits::default()
            };
            let run = agent.run("go").map_err(|e| e.to_string())?;
            let mut mismatches = 0usize;
            if run.output != "done" || run.tool_calls.len() != calls {
                mismatches += 1;
            }
            for (i, rec) in run.tool_calls.iter().enumerate() {
                let ok = rec.id == format!("c{}", i)
                    && rec.error.is_none()
                    && rec.result.as_ref().and_then(|v| v.as_i64()) == Some((i * 2) as i64);
                if !ok {
                    mismatches += 1;
                }
            }
            if mismatches != 0 {
                return Err(format!(
                    "tool batch verification failed: {} mismatches",
                    mismatches
                ));
            }
            Ok(run.tool_calls.len())
        };
        let _ = run_batch(4)?;
        for (workers, name, category_note) in [
            (
                1usize,
                "agent.tool_batch.mock8_sleep2ms_sequential",
                "sequential (max_parallel_tools=1)",
            ),
            (
                4usize,
                "agent.tool_batch.mock8_sleep2ms_workers4",
                "bounded parallel (max_parallel_tools=4)",
            ),
        ] {
            let (warmup, iters) = (2usize, 30usize);
            let timing = time_reps(warmup, iters, || {
                let n = run_batch(workers).expect("tool batch run");
                std::hint::black_box(n);
            });
            let total_ms = timing.total_ms;
            let per_iter_ms = timing.median_ms;
            let timing_extra = timing.as_extra();
            let row = BenchRow {
                name: name.to_string(),
                category: "agent_parallel".to_string(),
                shape: format!(
                    "8 tool calls per agent run, each sleeps 2 ms; {}",
                    category_note
                ),
                dtype: "nyx_json tool arguments/results, MockProvider turns".to_string(),
                warmup,
                iters,
                total_ms,
                per_iter_ms,
                rate: calls as f64 * 1000.0 / per_iter_ms,
                rate_unit: "calls/s".to_string(),
                flops_per_iter: None,
                fingerprint: None,
                extra: vec![
                    timing_extra,
                    ("latency_us".to_string(), Json::float(per_iter_ms * 1000.0)),
                    ("workers".to_string(), Json::int(workers as i64)),
                    ("calls_per_iter".to_string(), Json::int(calls as i64)),
                    ("calls".to_string(), Json::int(calls as i64)),
                    ("sleep_ms_per_call".to_string(), Json::int(2)),
                    ("tool_batch_mismatches".to_string(), Json::int(0)),
                    ("self_verified".to_string(), Json::Bool(true)),
                ],
                notes: format!(
                    "Agent::run with MockProvider emitting 8 tool calls; tool sleeps 2 ms and doubles its integer argument; executed {}; verified all 8 results are in input order with matching ids; no network; NYXO-only row",
                    category_note
                ),
            };
            println!(
                "{:<46} {:>9.3} ms  {:>10.1} calls/s  workers={}",
                row.name, row.per_iter_ms, row.rate, workers
            );
            rows.push(row);
        }
    }

    Ok(rows)
}
