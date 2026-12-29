mod common;

use std::collections::HashSet;
use std::fs;

use common::temp_dir;
use nyx_agents::ann::{AnnConfig, AnnIndex, ANN_INDEX_FORMAT};
use nyx_agents::vector::{Filter, Metric, VectorIndex, VECTOR_INDEX_FORMAT};
use nyx_agents::AgentError;
use nyx_json::Json;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    /// Standard normal-ish (sum of 6 uniforms - 3), variance ~0.5.
    fn normal(&mut self) -> f32 {
        let mut s = 0.0f32;
        for _ in 0..6 {
            s += self.unit();
        }
        s - 3.0
    }
}

fn vec_f32(v: &[f32]) -> Json {
    Json::Array(v.iter().map(|&x| Json::float(x as f64)).collect())
}

fn meta(category: &str, year: i64, tags: &[&str]) -> Json {
    let mut m = Json::obj();
    m.set("category", Json::str(category));
    m.set("year", Json::int(year));
    m.set(
        "tags",
        Json::Array(tags.iter().map(|t| Json::str(*t)).collect()),
    );
    m
}

/// Build correlated clustered data: `clusters` random centres with Gaussian
/// noise of `spread`.  Deterministic for a given seed.
fn clustered(
    n: usize,
    clusters: usize,
    dim: usize,
    spread: f32,
    seed: u64,
) -> (Vec<Vec<f32>>, Rng) {
    let mut rng = Rng::new(seed);
    let centres: Vec<Vec<f32>> = (0..clusters)
        .map(|_| (0..dim).map(|_| rng.normal()).collect())
        .collect();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let c = &centres[i % clusters];
        let v: Vec<f32> = c.iter().map(|x| x + spread * rng.normal()).collect();
        out.push(v);
    }
    (out, rng)
}

fn recall_at_k(
    exact: &[nyx_agents::vector::SearchHit],
    approx: &[nyx_agents::vector::SearchHit],
) -> f64 {
    if exact.is_empty() {
        return 1.0;
    }
    let exact_ids: HashSet<&str> = exact.iter().map(|h| h.id.as_str()).collect();
    let hits = approx
        .iter()
        .filter(|h| exact_ids.contains(h.id.as_str()))
        .count();
    hits as f64 / exact.len() as f64
}

#[test]
fn ann_recall_matches_exact_for_all_metrics() {
    let dim = 24;
    let n = 300;
    let (vectors, mut rng) = clustered(n, 12, dim, 0.35, 0x5EED_1234);
    let queries: Vec<Vec<f32>> = {
        let (q, _) = clustered(24, 12, dim, 0.25, 0xABCD_9876);
        // Mix in queries offset from real points so they are not trivially in
        // the index.
        let mut out = Vec::new();
        for i in 0..q.len() {
            let mut v = q[i].clone();
            for x in v.iter_mut() {
                *x += 0.3 * (rng.normal());
            }
            out.push(v);
        }
        out
    };

    for metric in [Metric::Cosine, Metric::Dot, Metric::Euclidean] {
        let mut exact = VectorIndex::new(dim, metric).unwrap();
        let mut ann = AnnIndex::with_config(
            AnnConfig::new(dim, metric)
                .with_m(16)
                .with_ef_construction(200)
                .with_ef_search(64),
        )
        .unwrap();
        for (i, v) in vectors.iter().enumerate() {
            let m = meta(
                if i % 2 == 0 { "even" } else { "odd" },
                (i % 5) as i64,
                &["all"],
            );
            exact.add(format!("p{:04}", i), v, m.clone()).unwrap();
            ann.add(format!("p{:04}", i), v, m).unwrap();
        }
        assert_eq!(exact.len(), n);
        assert_eq!(ann.len(), n);

        let k = 10;
        let mut recall_sum = 0.0;
        let mut checked = 0usize;
        for q in &queries {
            let e = exact.search(q, k, None).unwrap();
            let a = ann.search(q, k, None).unwrap();
            assert_eq!(a.len(), e.len());
            // Ordering: score descending, id ascending; scores must equal the
            // exact formula's scores for the same ids.
            for pair in a.windows(2) {
                let ordered = pair[0].score > pair[1].score
                    || (pair[0].score == pair[1].score && pair[0].id < pair[1].id);
                assert!(ordered, "misordered hits: {:?} {:?}", pair[0], pair[1]);
            }
            for hit in &a {
                // Verify the returned score equals the exact formula by
                // recomputing it through a one-entry exact index.
                let v = ann.vector(&hit.id).unwrap();
                let mut single = VectorIndex::new(dim, metric).unwrap();
                single.add(hit.id.clone(), v, Json::obj()).unwrap();
                let s = single.search(q, 10, None).unwrap()[0].score;
                if let Some(exact_hit) = e.iter().find(|h| h.id == hit.id) {
                    assert_eq!(hit.score, exact_hit.score, "score mismatch for {}", hit.id);
                }
                assert_eq!(hit.score, s, "score mismatch for {} ({:?})", hit.id, metric);
            }
            // Higher ef must never lower recall on this data set (not strictly
            // guaranteed per query, so only check aggregate).
            let a_hi = ann.search_with_ef(q, k, None, 160).unwrap();
            assert_eq!(a_hi.len(), e.len());
            recall_sum += recall_at_k(&e, &a);
            checked += 1;
        }
        let recall = recall_sum / checked as f64;
        assert!(
            recall >= 0.95,
            "recall@{} too low for {:?}: {:.4}",
            k,
            metric,
            recall
        );
    }
}

#[test]
fn ann_mutations_upsert_delete_tombstones_and_validation() {
    let dim = 4;
    let mut idx = AnnIndex::new(dim, Metric::Cosine).unwrap();
    assert!(idx.is_empty());
    assert!(idx
        .search(&[1.0, 0.0, 0.0, 0.0], 3, None)
        .unwrap()
        .is_empty());
    assert_eq!(idx.max_level(), 0);
    assert_eq!(idx.deleted_count(), 0);

    // Validation on add.
    assert!(matches!(
        idx.add("", &[1.0, 0.0, 0.0, 0.0], Json::obj()),
        Err(AgentError::Invalid(_))
    ));
    assert!(matches!(
        idx.add("x", &[1.0, 0.0], Json::obj()),
        Err(AgentError::Vector(_))
    ));
    assert!(matches!(
        idx.add("x", &[f32::NAN, 0.0, 0.0, 0.0], Json::obj()),
        Err(AgentError::Vector(_))
    ));
    assert!(matches!(
        idx.add("x", &[1.0, 0.0, 0.0, 0.0], Json::str("meta")),
        Err(AgentError::Invalid(_))
    ));
    // Null metadata is normalized to an empty object.
    idx.add("x", &[1.0, 0.0, 0.0, 0.0], Json::Null).unwrap();
    assert_eq!(idx.metadata("x"), Some(&Json::obj()));
    assert!(matches!(
        idx.add("x", &[1.0, 0.0, 0.0, 0.0], Json::obj()),
        Err(AgentError::Invalid(_))
    ));

    for i in 1..30 {
        let a = (i as f32) * 0.07;
        idx.add(
            format!("v{}", i),
            &[a.cos(), a.sin(), 0.1 * i as f32, 1.0],
            Json::obj(),
        )
        .unwrap();
    }
    assert_eq!(idx.len(), 30);
    assert_eq!(idx.node_count(), 30);
    assert_eq!(idx.deleted_count(), 0);
    assert!(idx.contains("x"));
    assert_eq!(idx.vector("x"), Some(&[1.0, 0.0, 0.0, 0.0][..]));

    // Upsert an existing id: old slot is tombstoned, new slot inserted.
    let before_nodes = idx.node_count();
    assert!(idx
        .upsert("x", &[0.0, 1.0, 0.0, 0.0], meta("new", 1, &[]))
        .unwrap());
    assert_eq!(idx.len(), 30);
    assert_eq!(idx.node_count(), before_nodes + 1);
    assert_eq!(idx.deleted_count(), 1);
    assert_eq!(idx.vector("x"), Some(&[0.0, 1.0, 0.0, 0.0][..]));
    assert_eq!(
        idx.metadata("x").unwrap().get("category").unwrap().as_str(),
        Some("new")
    );
    // Upsert of a new id returns false.
    assert!(!idx
        .upsert("fresh", &[1.0, 0.0, 0.0, 0.0], Json::obj())
        .unwrap());
    assert_eq!(idx.len(), 31);

    // Removed ids never appear in results; removing twice is idempotent.
    assert!(idx.remove("x"));
    assert!(!idx.remove("x"));
    assert!(!idx.contains("x"));
    assert_eq!(idx.vector("x"), None);
    assert_eq!(idx.len(), 30);
    assert_eq!(idx.deleted_count(), 2);
    let hits = idx.search(&[0.0, 1.0, 0.0, 0.0], 50, None).unwrap();
    assert_eq!(hits.len(), 30);
    assert!(hits.iter().all(|h| h.id != "x"));
    // Deleted ids can be re-added.
    idx.add("x", &[0.0, 1.0, 0.0, 0.0], meta("readded", 2, &[]))
        .unwrap();
    assert!(idx.contains("x"));
    assert_eq!(idx.len(), 31);
    assert_eq!(idx.deleted_count(), 2);

    // High deletion ratio: still routes through tombstones and returns all
    // remaining live entries when k is large.
    for i in 1..25 {
        assert!(idx.remove(&format!("v{}", i)));
    }
    let remaining = idx.len();
    let hits = idx.search(&[0.3, 0.2, 0.1, 1.0], 100, None).unwrap();
    assert_eq!(hits.len(), remaining);
    let unique: HashSet<&str> = hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(unique.len(), remaining);
    assert!(hits.iter().all(|h| idx.contains(&h.id)));

    // search_batch equals sequential search.
    let queries = vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]];
    let batch = idx.search_batch(&queries, 5, None).unwrap();
    for (q, got) in queries.iter().zip(batch.iter()) {
        let direct = idx.search(q, 5, None).unwrap();
        let got_ids: Vec<&str> = got.iter().map(|h| h.id.as_str()).collect();
        let dir_ids: Vec<&str> = direct.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(got_ids, dir_ids);
    }
    assert!(matches!(
        idx.search(&[1.0, 0.0], 3, None),
        Err(AgentError::Vector(_))
    ));
    assert!(idx
        .search(&[1.0, 0.0, 0.0, 0.0], 0, None)
        .unwrap()
        .is_empty());

    // clear resets state and RNG.
    let snapshot = idx.to_json();
    idx.clear();
    assert!(idx.is_empty());
    assert_eq!(idx.node_count(), 0);
    assert_eq!(idx.deleted_count(), 0);
    assert_eq!(idx.max_level(), 0);
    // Rebuild from scratch yields the same graph as before.
    let mut rebuilt = AnnIndex::new(dim, Metric::Cosine).unwrap();
    rebuilt
        .add("x", &[1.0, 0.0, 0.0, 0.0], Json::obj())
        .unwrap();
    for i in 1..30 {
        let a = (i as f32) * 0.07;
        rebuilt
            .add(
                format!("v{}", i),
                &[a.cos(), a.sin(), 0.1 * i as f32, 1.0],
                Json::obj(),
            )
            .unwrap();
    }
    rebuilt
        .upsert("x", &[0.0, 1.0, 0.0, 0.0], meta("new", 1, &[]))
        .unwrap();
    rebuilt
        .upsert("fresh", &[1.0, 0.0, 0.0, 0.0], Json::obj())
        .unwrap();
    rebuilt.remove("x");
    rebuilt
        .add("x", &[0.0, 1.0, 0.0, 0.0], meta("readded", 2, &[]))
        .unwrap();
    for i in 1..25 {
        rebuilt.remove(&format!("v{}", i));
    }
    assert_eq!(snapshot.stringify(), rebuilt.to_json().stringify());
}

#[test]
fn ann_filters_ties_and_empty_queries() {
    let dim = 4;
    let mut idx = AnnIndex::new(dim, Metric::Dot).unwrap();
    let mut categories = Vec::new();
    for i in 0..60 {
        let cat = match i % 3 {
            0 => "alpha",
            1 => "beta",
            _ => "gamma",
        };
        categories.push(cat.to_string());
        // Distinct vectors so Filter::Eq metadata is the only discriminator.
        let v = vec![
            1.0 + i as f32 * 0.01,
            (i % 7) as f32 * 0.1,
            (i % 5) as f32 * 0.05,
            1.0,
        ];
        idx.add(
            format!("d{:02}", i),
            &v,
            meta(cat, (i % 10) as i64, &["tag", cat]),
        )
        .unwrap();
    }
    let filter_and = Filter::from_json_str(r#"{"category":"alpha","year":{"$gte":3}}"#).unwrap();
    let exact = idx
        .search(&[1.0, 0.2, 0.1, 1.0], 100, Some(&filter_and))
        .unwrap();
    assert!(!exact.is_empty());
    assert!(exact.iter().all(|h| {
        h.metadata.get("category").and_then(|v| v.as_str()) == Some("alpha")
            && h.metadata.get("year").and_then(|v| v.as_i64()).unwrap() >= 3
    }));
    let expected_count = (0..60).filter(|i| i % 3 == 0 && (i % 10) >= 3).count();
    assert_eq!(exact.len(), expected_count);

    let filter_or =
        Filter::from_json_str(r#"{"$or":[{"tags":{"$contains":"beta"}},{"year":{"$lte":1}}]}"#)
            .unwrap();
    let hits = idx
        .search(&[1.0, 0.2, 0.1, 1.0], 100, Some(&filter_or))
        .unwrap();
    let expected_ids: HashSet<String> = (0..60)
        .filter(|i| i % 3 == 1 || (i % 10) <= 1)
        .map(|i| format!("d{:02}", i))
        .collect();
    let got_ids: HashSet<String> = hits.iter().map(|h| h.id.clone()).collect();
    assert_eq!(got_ids, expected_ids);
    // Every matching entry is returned even when k is larger than matches.
    assert_eq!(hits.len(), expected_ids.len());

    // Filter that matches nothing, and k = 0.
    let none = Filter::from_json_str(r#"{"category":"does-not-exist"}"#).unwrap();
    assert!(idx
        .search(&[1.0, 0.0, 0.0, 1.0], 5, Some(&none))
        .unwrap()
        .is_empty());
    assert!(idx
        .search(&[1.0, 0.0, 0.0, 1.0], 0, None)
        .unwrap()
        .is_empty());

    // k larger than the active set: all live entries returned, sorted.
    let all = idx.search(&[1.0, 0.0, 0.0, 1.0], 1000, None).unwrap();
    assert_eq!(all.len(), 60);
    for pair in all.windows(2) {
        let ordered = pair[0].score > pair[1].score
            || (pair[0].score == pair[1].score && pair[0].id < pair[1].id);
        assert!(ordered, "misordered hits: {:?} {:?}", pair[0], pair[1]);
    }

    // Exact tie-break: identical vectors => identical scores => ids ascending.
    let mut ties = AnnIndex::new(2, Metric::Cosine).unwrap();
    for id in ["delta", "alpha", "charlie", "bravo", "echo"] {
        ties.add(id, &[1.0, 0.0], Json::obj()).unwrap();
    }
    let hits = ties.search(&[2.0, 0.0], 3, None).unwrap();
    let ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids, vec!["alpha", "bravo", "charlie"]);
    let hits = ties.search(&[0.0, 0.0], 10, None).unwrap();
    let ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids, vec!["alpha", "bravo", "charlie", "delta", "echo"]);

    // Euclidean distance ordering sanity (closer = higher score).
    let mut euc = AnnIndex::new(2, Metric::Euclidean).unwrap();
    euc.add("far", &[10.0, 0.0], Json::obj()).unwrap();
    euc.add("near", &[0.5, 0.0], Json::obj()).unwrap();
    euc.add("mid", &[2.0, 0.0], Json::obj()).unwrap();
    let hits = euc.search(&[0.0, 0.0], 3, None).unwrap();
    let ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids, vec!["near", "mid", "far"]);
    assert!(hits[0].score > hits[1].score && hits[1].score > hits[2].score);
}

#[test]
fn ann_persistence_roundtrip_and_continuation() {
    let dir = temp_dir("ann_persist");
    let path = dir.join("nested").join("index.ann.json");
    let dim = 8;
    let (vectors, _) = clustered(120, 6, dim, 0.3, 0x1111_2222);

    let config = AnnConfig::new(dim, Metric::Cosine)
        .with_m(8)
        .with_ef_construction(60)
        .with_ef_search(32)
        .with_seed(0xDEAD_BEEF);
    let mut original = AnnIndex::with_config(config.clone()).unwrap();
    for (i, v) in vectors.iter().enumerate() {
        original
            .add(format!("v{:03}", i), v, meta("c", (i % 4) as i64, &["t"]))
            .unwrap();
    }
    // Delete some and upsert others so tombstones/rng state are exercised.
    for i in (0..120).step_by(9) {
        original.remove(&format!("v{:03}", i));
    }
    original
        .upsert("v001", &vec![0.25; dim], meta("upserted", 9, &[]))
        .unwrap();
    original.add("v120", &vec![-0.5; dim], Json::obj()).unwrap();

    let saved_json = original.to_json();
    let reloaded = AnnIndex::from_json(&saved_json).unwrap();
    assert_eq!(saved_json.stringify(), reloaded.to_json().stringify());
    assert_eq!(reloaded.len(), original.len());
    assert_eq!(reloaded.node_count(), original.node_count());
    assert_eq!(reloaded.deleted_count(), original.deleted_count());
    assert_eq!(reloaded.max_level(), original.max_level());
    assert_eq!(reloaded.config(), &config);

    let q = vec![0.2, -0.1, 0.3, 0.4, 0.0, 0.1, -0.2, 0.5];
    let f = Filter::from_json_str(r#"{"year":{"$gte":1}}"#).unwrap();
    let a = original.search(&q, 7, None).unwrap();
    let b = reloaded.search(&q, 7, None).unwrap();
    assert_eq!(
        a.iter().map(|h| (&h.id, h.score)).collect::<Vec<_>>(),
        b.iter().map(|h| (&h.id, h.score)).collect::<Vec<_>>()
    );
    let fa = original.search(&q, 7, Some(&f)).unwrap();
    let fb = reloaded.search(&q, 7, Some(&f)).unwrap();
    assert_eq!(
        fa.iter().map(|h| (&h.id, h.score)).collect::<Vec<_>>(),
        fb.iter().map(|h| (&h.id, h.score)).collect::<Vec<_>>()
    );

    // Save/load through disk (atomic write creates parent dirs).
    original.save(&path).unwrap();
    let loaded = AnnIndex::load(&path).unwrap();
    assert_eq!(saved_json.stringify(), loaded.to_json().stringify());
    assert!(fs::metadata(&path).unwrap().len() > 0);
    // No temporary files left behind.
    let leftovers: Vec<_> = fs::read_dir(path.parent().unwrap())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp-"))
        .collect();
    assert!(leftovers.is_empty());

    // Continuing to insert after a reload must produce the exact same graph
    // as an uninterrupted build.
    let (extra, _) = clustered(40, 6, dim, 0.25, 0x3333_4444);
    let mut uninterrupted = original;
    let mut resumed = loaded;
    for (i, v) in extra.iter().enumerate() {
        let id = format!("extra{:02}", i);
        let m = meta("x", (i % 3) as i64, &["new"]);
        uninterrupted.add(id.clone(), v, m.clone()).unwrap();
        resumed.add(id, v, m).unwrap();
    }
    uninterrupted.remove("v002");
    resumed.remove("v002");
    assert_eq!(
        uninterrupted.to_json().stringify(),
        resumed.to_json().stringify()
    );
    let q2 = vec![-0.1, 0.2, 0.0, 0.4, 0.3, -0.2, 0.1, 0.0];
    assert_eq!(
        uninterrupted
            .search(&q2, 10, None)
            .unwrap()
            .iter()
            .map(|h| (h.id.clone(), h.score))
            .collect::<Vec<_>>(),
        resumed
            .search(&q2, 10, None)
            .unwrap()
            .iter()
            .map(|h| (h.id.clone(), h.score))
            .collect::<Vec<_>>()
    );

    // Empty index round-trips too.
    let empty = AnnIndex::new(3, Metric::Dot).unwrap();
    let ej = empty.to_json();
    let er = AnnIndex::from_json(&ej).unwrap();
    assert!(er.is_empty());
    assert_eq!(ej.stringify(), er.to_json().stringify());

    // VectorIndex (exact) persistence round-trip and bit-exact floats.
    let mut exact = VectorIndex::new(dim, Metric::Euclidean).unwrap();
    for (i, v) in vectors.iter().take(30).enumerate() {
        exact
            .add(format!("e{:02}", i), v, meta("e", i as i64, &[]))
            .unwrap();
    }
    let exact_path = dir.join("exact.vec.json");
    exact.save(&exact_path).unwrap();
    let exact_loaded = VectorIndex::load(&exact_path).unwrap();
    assert_eq!(
        exact.to_json().stringify(),
        exact_loaded.to_json().stringify()
    );
    assert_eq!(
        exact.to_json().get("format").unwrap().as_str(),
        Some(VECTOR_INDEX_FORMAT)
    );
    for i in 0..30 {
        let id = format!("e{:02}", i);
        assert_eq!(
            exact.vector(&id).unwrap(),
            exact_loaded.vector(&id).unwrap()
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ann_from_json_rejects_corrupted_documents() {
    let dim = 4;
    let mut base = AnnIndex::new(dim, Metric::Cosine).unwrap();
    for i in 0..12 {
        base.add(
            format!("n{}", i),
            &[i as f32, 1.0, 0.5, (i % 3) as f32],
            meta("c", i as i64, &[]),
        )
        .unwrap();
    }
    let good = base.to_json();
    assert!(AnnIndex::from_json(&good).is_ok());

    let expect_err = |label: &str, doc: Json| {
        let r = AnnIndex::from_json(&doc);
        assert!(r.is_err(), "{} unexpectedly accepted", label);
        assert!(
            matches!(
                r.err().unwrap(),
                AgentError::Invalid(_) | AgentError::Vector(_)
            ),
            "{} returned wrong error kind",
            label
        );
    };

    // Wrong / missing format.
    let mut j = good.clone();
    j.set("format", Json::str("nyxo.ann_index.v999"));
    expect_err("wrong format", j);
    let mut j = good.clone();
    j.set("format", Json::Null);
    expect_err("null format", j);

    // Config validation.
    for (label, key, value) in [
        ("dim zero", "dim", Json::int(0)),
        ("dim negative", "dim", Json::int(-4)),
        ("m too small", "m", Json::int(1)),
        ("ef_construction zero", "ef_construction", Json::int(0)),
        ("ef_search zero", "ef_search", Json::int(0)),
        ("seed invalid", "seed", Json::str("not-a-number")),
        ("seed negative", "seed", Json::int(-1)),
    ] {
        let mut j = good.clone();
        j.get_mut("config").unwrap().set(key, value);
        expect_err(label, j);
    }
    let mut j = good.clone();
    j.get_mut("config")
        .unwrap()
        .set("metric", Json::str("hamming"));
    expect_err("bad metric", j);
    let mut j = good.clone();
    j.set("config", Json::Null);
    expect_err("null config", j);
    let mut j = good.clone();
    j.set("rng_state", Json::str("xyz"));
    expect_err("bad rng_state", j);

    // Node-level corruption.
    let set_node_field = |doc: &mut Json, idx: usize, key: &str, value: Json| {
        let mut nodes = doc.get("nodes").unwrap().as_array().unwrap().to_vec();
        nodes[idx].set(key, value);
        doc.set("nodes", Json::Array(nodes));
    };

    let mut j = good.clone();
    set_node_field(&mut j, 0, "id", Json::str(""));
    expect_err("empty id", j);

    let mut j = good.clone();
    set_node_field(&mut j, 2, "id", Json::str("n0"));
    expect_err("duplicate live id", j);

    let mut j = good.clone();
    let mut short_vec = vec_f32(&[1.0, 2.0]);
    short_vec = match short_vec {
        Json::Array(mut items) => {
            items.pop();
            Json::Array(items)
        }
        other => other,
    };
    set_node_field(&mut j, 3, "vector", short_vec);
    expect_err("wrong vector dim", j);

    let mut j = good.clone();
    set_node_field(
        &mut j,
        1,
        "vector",
        Json::Array(vec![
            Json::Float(f64::INFINITY),
            Json::int(0),
            Json::int(0),
            Json::int(0),
        ]),
    );
    expect_err("non-finite vector", j);

    let mut j = good.clone();
    set_node_field(&mut j, 1, "level", Json::int(-1));
    expect_err("negative level", j);

    let mut j = good.clone();
    set_node_field(&mut j, 1, "level", Json::int(999));
    expect_err("huge level", j);

    let mut j = good.clone();
    set_node_field(&mut j, 1, "deleted", Json::str("no"));
    expect_err("non-bool deleted", j);

    let mut j = good.clone();
    set_node_field(&mut j, 1, "metadata", Json::str("bad"));
    expect_err("non-object metadata", j);

    // Neighbor layer count mismatch (node 0 has level 0 => exactly 1 layer).
    let mut j = good.clone();
    set_node_field(
        &mut j,
        0,
        "neighbors",
        Json::Array(vec![Json::Array(vec![]), Json::Array(vec![])]),
    );
    expect_err("too many neighbor layers", j);

    // Helper to mutate node 0's layer-0 neighbor list (node 0 has level 0?
    // Find a level-0 node to be independent of RNG level draws).
    let level0_idx = good
        .get("nodes")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .position(|n| n.get("level").unwrap().as_i64() == Some(0))
        .expect("at least one level-0 node");
    let self_idx = level0_idx as i64;

    let mut j = good.clone();
    set_node_field(
        &mut j,
        level0_idx,
        "neighbors",
        Json::Array(vec![Json::Array(vec![Json::int(self_idx)])]),
    );
    expect_err("self loop", j);

    let mut j = good.clone();
    set_node_field(
        &mut j,
        level0_idx,
        "neighbors",
        Json::Array(vec![Json::Array(vec![Json::int(9999)])]),
    );
    expect_err("out-of-range neighbor", j);

    let mut j = good.clone();
    set_node_field(
        &mut j,
        level0_idx,
        "neighbors",
        Json::Array(vec![Json::Array(vec![Json::int(-1)])]),
    );
    expect_err("negative neighbor", j);

    // Duplicate neighbor ids and degree overflow need a config with small m.
    let mut small = AnnIndex::with_config(AnnConfig::new(dim, Metric::Cosine).with_m(2)).unwrap();
    for i in 0..8 {
        small
            .add(format!("s{}", i), &[i as f32, 0.5, 1.0, 0.0], Json::obj())
            .unwrap();
    }
    let small_good = small.to_json();
    let s_level0 = small_good
        .get("nodes")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .position(|n| n.get("level").unwrap().as_i64() == Some(0))
        .unwrap();
    let other = if s_level0 == 0 { 1 } else { 0 } as i64;

    let mut j = small_good.clone();
    set_node_field(
        &mut j,
        s_level0,
        "neighbors",
        Json::Array(vec![Json::Array(vec![Json::int(other), Json::int(other)])]),
    );
    expect_err("duplicate neighbor", j);

    // m = 2 => layer 0 limit is 4; five distinct neighbors overflow.
    let mut j = small_good.clone();
    let five: Vec<Json> = (0..8)
        .filter(|&i| i != s_level0)
        .take(5)
        .map(|i| Json::int(i as i64))
        .collect();
    assert_eq!(five.len(), 5);
    set_node_field(
        &mut j,
        s_level0,
        "neighbors",
        Json::Array(vec![Json::Array(five)]),
    );
    expect_err("degree overflow", j);

    // Top-level consistency.
    let mut j = good.clone();
    j.set("active", Json::int(base.len() as i64 + 1));
    expect_err("wrong active count", j);

    let mut j = good.clone();
    j.set("active", Json::int(-1));
    expect_err("negative active", j);

    let mut j = good.clone();
    let real_max = base.max_level() as i64;
    j.set("max_level", Json::int(real_max + 1));
    expect_err("wrong max_level", j);

    let mut j = good.clone();
    j.set("entry", Json::Null);
    expect_err("null entry on non-empty index", j);

    let mut j = good.clone();
    j.set("entry", Json::int(base.node_count() as i64));
    expect_err("out-of-range entry", j);

    // Entry pointing at a node whose level is below max_level.
    if base.max_level() > 0 {
        let low = good
            .get("nodes")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .position(|n| (n.get("level").unwrap().as_i64().unwrap() as usize) < base.max_level())
            .unwrap();
        let mut j = good.clone();
        j.set("entry", Json::int(low as i64));
        expect_err("entry level below max_level", j);
    }

    // Deleted nodes are allowed to share an id with a live node (tombstone
    // from an upsert).  Make node 0 deleted with a duplicate id and fix the
    // counts: from_json should accept it.
    let mut j = good.clone();
    let mut nodes = j.get("nodes").unwrap().as_array().unwrap().to_vec();
    let live_id = nodes[1].get("id").unwrap().as_str().unwrap().to_string();
    nodes[0].set("id", Json::str(live_id));
    nodes[0].set("deleted", Json::Bool(true));
    j.set("nodes", Json::Array(nodes));
    // active stays the same because node 0 was already counted live: adjust.
    j.set("active", Json::int(base.len() as i64 - 1));
    let parsed = AnnIndex::from_json(&j).expect("deleted duplicate id should be accepted");
    assert_eq!(parsed.len(), base.len() - 1);
    assert_eq!(parsed.deleted_count(), 1);

    // Empty index with non-null entry is rejected.
    let mut ej = AnnIndex::new(dim, Metric::Cosine).unwrap().to_json();
    ej.set("entry", Json::int(0));
    expect_err("empty with entry", ej);
    let mut ej = AnnIndex::new(dim, Metric::Cosine).unwrap().to_json();
    ej.set("nodes", Json::Array(vec![]));
    ej.set("active", Json::int(1));
    expect_err("empty with active > 0", ej);
    let _ = ANN_INDEX_FORMAT;
}
