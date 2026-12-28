# ADR-0020: Omniversal P9 - dependency-light columnar data engine (`nyx_data`) and protocol-2.5 data-engineering rows

- **Status:** Accepted (implementation record). Extends ADR-0012 (native AI
  stack) and ADR-0013 (benchmark policy). Benchmark protocol 2.5. Does not
  claim Parquet/Arrow/SQL support, distributed or out-of-core execution,
  multi-threaded operators, or parity with pandas on every data row (filter,
  sort and join are honest losses in protocol 2.5).
- **Date:** 2026-12-28
- **Deciders:** NYXO native AI stack / Omniversal program
- **Related:** [ADR-0012](0012-native-ai-stack.md),
  [ADR-0013](0013-ai-graph-optimization-and-benchmarks.md),
  [ADR-0016](0016-inference-quantization-interop.md),
  [ADR-0019](0019-omniversal-fast-paths-and-multimodal.md).

## Context

The Omniversal milestone list requires a data-engineering layer alongside
numerical computing, training, inference, agents/RAG and multimodal
preprocessing. Before P9 the AI stack had document/CSV loading helpers inside
`nyx_agents::data`, but no typed columnar table, typed filters, group-by,
sort, join or deterministic split implemented as a data engine, and no
data-engineering benchmark domain. The host has pandas 3.0.5 (with NumPy
2.5.2); Polars, PyArrow and DuckDB are not installed offline.

## Decision

1. **New crate `nyx_data`** (`crates/nyx_data`), dependency-light: the only
   dependency is the workspace crate `nyx_json`. CPU-only, single-threaded,
   deterministic, no `unsafe`, no external crate. Rust API and benchmark
   harness only (no `nyx_ai` runtime binding yet).
2. **Typed columns with validity bits and a byte arena** (`value.rs`,
   `column.rs`):
   - `Value { Null, Int(i64), Float(f64), Bool(bool), Str(String) }`,
     `DataType`, `CmpOp { Eq, Ne, Lt, Le, Gt, Ge, IsNull, IsNotNull }`.
   - `Column::Int/Float/Bool { values, valid: Vec<bool> }` and
     `Column::Str { data: Vec<u8>, offsets: Vec<u32>, valid: Vec<bool> }`
     (one contiguous UTF-8 arena per string column; row access is an offset
     lookup, not a `String` per cell).
   - Constructors `from_ints/from_opt_ints/from_floats/from_opt_floats/
     from_bools/from_opt_bools/from_strs/from_opt_strs` generic over
     iterators; `Table::from_columns`/`from_rows`, `get`, `row`, `select`,
     `column`, `column_at`, `schema_string`.
   - Helpers used by verification: `Column::fingerprint_value(row)` (per-cell
     contribution: null 0, int/float numeric, bool 1/0, string sum of UTF-8
     bytes) and `Table::schema_string()` (comma-joined type names).
3. **Operators** (`table.rs`):
   - Selection/reshaping: `select`, `take`, `filter_mask`, `filter` (single
     typed comparison), `filter_all` (conjunction of predicates), `slice`,
     `head`, `tail`, `vstack` (type-checked vertical stacking), null helpers
     `drop_nulls` and `fill_null`, and `distinct`. Nulls compare false in
     filters; passing rows preserve input order.
   - `sort_by(keys: &[(&str, SortOrder)])`: stable multi-key sort with
     ascending/descending keys, nulls always last, NaN ordered after finite
     values, float key bits canonicalised for `-0.0`/NaN, one gather into a
     new columnar table.
   - `group_by(keys, aggs: &[Agg])` with `AggOp::{Sum, Mean, Min, Max, Count,
     CountAll}`: splitmix64-mixed hash on key cells, arena-string equality
     inside buckets, groups emitted sorted ascending by key (nulls last).
     Output columns are the key columns followed by `sum_<col>`, `mean_<col>`,
     `min_<col>`, `max_<col>`, `count_<col>`, `count_all` (or an explicit
     `Agg::named` output name). Sum accepts Int/Float only (an all-null group
     sums to 0); Mean returns Float; Min/Max keep the numeric input type;
     Count/CountAll return Int; all-null Mean/Min/Max are null. Float sums
     accumulate in f64.
   - `join(right, on, JoinType::{Inner, Left})`: hash join requiring
     identical key column types; null keys match null keys. Output is the
     left columns followed by the right non-key columns; duplicate output
     names are a schema error; left row order is preserved and multiple
     matches for one left row follow right-row order.
   - `split(fraction, seed)`: deterministic seeded Fisher-Yates (splitmix64),
     fraction strictly in (0, 1), train rows = `round(n * fraction)`.
4. **CSV** (`csv.rs`): two-pass RFC 4180 parser (`parse_csv` in memory,
   `read_csv`/`read_csv_file`).
   - Pass 1 scans records and fields: UTF-8 BOM strip, quoted fields, `""`
     escapes, embedded commas/quotes/newlines, CRLF/LF/CR record separators,
     blank-line skip; validates a non-empty header with unique names.
   - Pass 2 infers each column type (Int -> Float -> Bool -> Str; Int+Float
     promotes to Float, any other mix to Str; quoted numeric/bool values are
     parsed by value; unquoted empty = null; quoted empty = `""`; special
     floats `NaN`/`inf`/`-inf`) and builds typed columns.
   - Errors are explicit `DataError::Csv { line, message }` with 1-based line
     numbers. `Table::to_csv` quotes fields containing comma, quote, newline
     or leading/trailing space (and escapes quotes), and formats floats with
     Rust `{:?}` for round-trip precision.
5. **JSONL** (`jsonl.rs`): `parse_jsonl`/`read_jsonl`/`read_jsonl_file` accept
   flat JSON objects with scalar values only (nested objects/arrays are
   rejected). Missing keys become null; Int+Float coerces to Float, any other
   mix to Str; column order is the first-seen union across all rows.
   `Table::to_jsonl` writes flat records.
6. **Protocol 2.5 adds Domain `F_data_engineering`** with five matched rows
   generated in memory identically on both sides (no committed large fixture):
   - Input: 200,000-row, 7-column CSV `id,cat,region,amount,qty,active,note`
     (amount from integer cents `k = (i*7919) % 100000` formatted `k/100`.
     `k%100`, qty `(i*13)%50+1`, active `i%3 != 0`, cat `cat_{i%8}`, region
     `["north","south","east","west"][(i*7)%4]`, note `item-{i%97}`), 8,176,974
     bytes, FNV-1a 64 `19393221b43a1c3b`; right table 20,000 rows
     `id,bucket,weight` with `bucket = b_{id%10}`, `weight = ((id*37)%1000)/10.0`.
   - Rows (all `rows/s`): `data.csv.read_200k_rows` (1 warmup/5 reps, 1,000k
     rows/s scale), `data.filter_200k_rows` (`amount > 500.0 AND active ==
     true`, 66,673 rows; 2/15), `data.group_sum_200k_rows` (group `cat`;
     `sum(amount)`, `sum(qty)`, `count(note)`; 2/15), `data.sort_200k_rows`
     (`amount DESC, id ASC`, output 200,000 rows; 2/10) and
     `data.join_inner_200k_20k` (inner join on `id`; output 20,000 rows x 9
     columns; 2/10).
   - Python reference: pandas 3.0.5 `pd.read_csv(io.StringIO(csv_text))`,
     `left[(left["amount"] > 500.0) & left["active"]]`,
     `left.groupby("cat", sort=True).agg(...).reset_index()`,
     `left.sort_values(["amount", "id"], ascending=[False, True],
     kind="mergesort")`, `left.merge(right, on="id", how="inner")`.
     Parse/build of the input table is excluded from the four derived rows on
     both sides.
   - Verification: table fingerprint `(numel, first, sum, abs_sum)` over
     row-major per-cell contributions at `rel=1e-9 + abs_floor=1e-5` for
     read/filter/sort/join and `rel=1e-7 + abs_floor=1e-6` for group-by; exact
     equality of `rows`, `cols`, `out_rows`, `out_cols`, `column_types`,
     `csv_bytes`, `csv_fnv1a`, and order-sensitive `head_ids`/`tail_ids`.
     Harness self-checks additionally compare filter counts, group totals,
     sort order against a reference sort of all 200,000 ids and every join row.
   - `compare_results.py` adds per-row exact checks for data rows, a domain F
     section, the `data_processing` category line, the P9 policy text in the
     manifest, and environment disclosure of pandas 3.0.5; manifest
     `manifest_version` now tracks the protocol version.
7. **Benchmark protocol 2.5**: 75 rows = 63 CPU rows (38 matched reference
   rows + 25 CPU NYXO-only) + 12 real OpenCL GPU rows (NYXO-only). The 14
   pre-registered self-check rows are unchanged.

## Consequences

- `cargo test --offline --workspace`: 379 passed, 0 failed, 0 ignored
  (`nyx_data` adds 18 integration tests in `tests/data_test.rs` and 1
  doc-test on top of the P8 total of 360).
- Protocol 2.5 was collected as three interleaved fresh-process runs per
  harness in one window on the reference host (NYXO run i then Python run i):
  38/38 matched rows verified, fingerprints deterministic across runs,
  37/38 rows significant at Mann-Whitney p < 0.05; `data.sort_200k_rows` is
  flagged close (S = 0.984, p = 0.5201).
- Domain F pooled result: 2/5 wins, geomean S = 1.023. Wins:
  `data.csv.read_200k_rows` S = 2.731 (72.25 vs 197.32 ms) and
  `data.group_sum_200k_rows` S = 1.864 (21.51 vs 40.09 ms). Losses:
  `data.filter_200k_rows` S = 0.732 (8.42 vs 6.16 ms),
  `data.sort_200k_rows` S = 0.984 close (74.44 vs 73.28 ms) and
  `data.join_inner_200k_20k` S = 0.306 (10.57 vs 3.24 ms).
- Domain A (protocol 2.5): 4/12 wins, geomean S = 0.954; tensor 3/8
  (bmm 1.416, softmax 1.093, Layernorm 1.101 wins; matmul 0.852, embedding
  0.882, attention 0.937, MLP 0.686, transformer block 0.667 losses), quant
  0/3 (0.584/0.894/0.723), fused attention 1/1 (2.727).
- Domain C (protocol 2.5): 2/13 wins, geomean S = 0.485; module 0/10
  (0.240..0.500), engine forward 0.855 loss, decode ctx32 2.124 win,
  generate 2.043 win.
- Domain D (protocol 2.5): 5/8 wins, geomean S = 0.984; tokenizer 1.244,
  JSON 2.324, vector 1.921, filtered vector 1.100, media resize 3.751 wins;
  media decode 0.321, log-mel 0.307, encode 0.388 losses.
- Limitations: `nyx_data` is single-threaded, in-memory, has no
  Parquet/ORC/Arrow, SQL, out-of-core execution, datetime/decimal/list types,
  multi-key group-by/join or runtime binding; pandas is the only external
  data reference on this host, and the filter/sort/join rows are losses. These
  are disclosed in the protocol, comparison notes and docs.

## Alternatives considered

- Adding Arrow/DataFusion/Polars crates from the offline registry: rejected
  to keep the native stack dependency-light and auditable (offline registry
  has no such crates, and adding a large external engine would not be NYXO
  native work).
- Extending `nyx_agents::data` in place: rejected because document/CSV
  loaders for agents are a different responsibility; `nyx_agents` keeps its
  helpers and `nyx_data` is the columnar engine.
- Building the benchmark on a committed CSV fixture: rejected because both
  harnesses can generate the identical 8.2 MB CSV deterministically in memory
  (single source of truth in each language, exact byte length and FNV-1a hash
  checked), avoiding repository bloat and disk-cache bias.
- Claiming equal work for all five rows: rejected; the protocol discloses the
  pandas implementation per row and reports losses as measured.

## Revisit criteria

- Revisit if an external data engine (Polars/DuckDB/PyArrow) becomes available
  offline and can be benchmarked with identical in-memory inputs.
- Revisit single-threaded operators, multi-key group-by/join, streaming or
  columnar file formats when a workload requires them; each needs its own
  protocol rows and verification, not silent extensions of existing rows.

## References

- `crates/nyx_data/` (`src/{lib,value,column,csv,jsonl,table}.rs`,
  `tests/data_test.rs`), `Cargo.toml`, `Cargo.lock`.
- `benchmarks/ai/harness/src/data.rs`, `benchmarks/ai/harness/src/main.rs`,
  `benchmarks/ai/python_baseline.py`, `benchmarks/ai/benchmark_protocol.json`
  (2.5), `benchmarks/ai/compare_results.py`,
  `benchmarks/ai/results/comparison.md`, `benchmarks/ai/AI_BENCHMARK_MANIFEST.json`.
- `docs/ai/STATUS.md`, `docs/ai/BENCHMARKS.md`, `docs/ai/ARCHITECTURE.md`,
  `docs/ai/README.md`, `docs/adr/0019-omniversal-fast-paths-and-multimodal.md`.
