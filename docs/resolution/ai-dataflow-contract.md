# AI dataflow contract (E of the second-level review)

> **Status:** PROPOSED. Closes the gap between the three statements of the brief's sketch and the three objects that carry the dataset between them ([07 — AI engine](../spec/07-ai-engine.md) §§1, 3, 4, 5).
> **Resolves:** E of the second-level review (`locate`, `Dataset`, `AI.create(dataset=)`, `train model`, configuration resolution, multiple datasets, missing or invalid datasets).
> **Preserves:** the sketch runs verbatim in `.nyx`; no required argument and no second concept are added.
> **Depends on:** [directive-binding-semantics.md](directive-binding-semantics.md) is *not* involved: `locate` and `AI` are ordinary module attributes, not directives.

## 1. State of the record, before this document

| Already specified, unambiguous | Stated twice, need one wording | Not specified |
|---|---|---|
| `locate` validates, fingerprints, registers and returns a handle; re-locating identical content returns the same handle (07 §3.3). | the object type: the sketch calls it `dataset` at §3 and `Dataset` at §4.1 | **what `AI.create` sees** when `dataset=` is omitted |
| `AI.create` takes `dataset=None` and otherwise uses “the unique registered dataset” (07 §4.1) | the code for an unusable registry: `NYX7101`/`NYX7102` in 07 §3.3, unnamed in `AI.create` | **when** the registry is snapshotted: at `AI.create`, or at `train` |
| zero registered datasets → `NYX7101`; two or more → `NYX7102`; one → use it and log the id and hash (07 §3.3) | the alias form `call locate(...)` has the same registration effect (07 §3.3) | **which** dataset a `train` run uses if the model was created before a second `locate` |

The gap is small but load-bearing: without it, “implicit selection” is a sentence in three documents and a behaviour in none. §5 fixes the one structural question; the rest is cross-referencing.

## 2. `locate(path)` returns, and never executes user code

```nyxo
dataset = locate("data/train.jsonl")   # canonical
call locate("data/train.jsonl")       # accepted, registers, discards the handle
```

| Property | Contract |
|---|---|
| Kind | ordinary library call, available as `locate` and `AI.locate` (one object, two names) |
| Return | a `Dataset` handle; never `None` |
| Side effect | registration in the *run's dataset registry* (per interpretation, see §5) |
| Repeat | identical content at any path returns the same handle (`dataset_a is dataset_b`); different content at the same path is a different dataset |
| Inputs | local paths only in Phase 8; URLs never fetched, archives never auto-extracted (07 §3.1) |
| Failure | raises; it does not return a sentinel. The exec-visible codes are in §7 |

## 3. The `Dataset` object

A handle whose visible surface is small by design: it is a *fingerprinted reference*, not a loader.

| Surface | Value |
|---|---|
| `id` | stable identifier derived from the content hash; the key of the run registry |
| `path` | resolved source path (symlinks resolved) |
| `hash` | BLAKE3 of normalized content plus a structural hash |
| `format` | `json`, `jsonl`, `csv`, `tsv`, `parquet`, image directory, text directory |
| `schema` | field names, inferred types, nullability, cardinality (a read-only view) |
| `rows` | row count, or `None` for image/text directories |
| `splits` | optional; present when the source provides explicit split columns or files |
| `license` | user-supplied metadata, never inferred |
| `manifest_path` | where `dataset.json` was written (next to the cache, never next to the user's data) |

What a `Dataset` deliberately does **not** have: an iterator, a `map`/`filter` method, a `to_tensor`, or a mutable property. Reading rows is the trainer's job; a `Dataset` that supplied rows would become a second data API the specification would have to maintain. Transformations that produce a new dataset (cleaning, filtering, augmentation) produce a *new* `Dataset` with a parent hash (07 §3.2), not a mutation.

## 4. How `AI.create` receives the dataset

| Call | Dataset used | Diagnostic if unsatisfiable |
|---|---|---|
| `AI.create(type=..., dataset=ds)` | exactly `ds`, which must be registered in the registry | `NYX7103` if it is a stale handle, `NYX7101` if the file is gone |
| `AI.create(type=...)` with one registered dataset | the unique registered dataset; the id and hash are logged and recorded in the plan | `NYX7101` when zero |
| `AI.create(type=...)` with two or more registered datasets | **none**: this raises | `NYX7102`, listing ids, paths and hashes, and naming the fix: pass `dataset=` |

Two consequences, so the sketch keeps working:

1. The number of `locate` calls in the sketch is one, so the second row applies and the developer never writes `dataset=`.
2. One registered dataset is a *plan* value, not a fallback. `ModelPlan.dataset_hash` is recorded so `train` can detect a mismatch (§6).

## 5. Registry scope: per interpretation, one per run

| Question | Decision | Rationale |
|---|---|---|
| Global or per run? | **per interpretation**: created when the interpreter starts, not module-level and not process-wide | a process may host several named runs (`nyxo run`, the REPL, notebooks); a global registry would make one notebook cell's `locate` change another's `AI.create` |
| Inherited by `@parallel` workers? | no: a worker sees only the datasets it locates itself | consistent with ADR-0014: module and run state is not shared; the certificate forbids I/O inside workers anyway |
| Shared by `@web` requests? | the registry is *not* per request. A dataset located during a request is registered for the whole interpretation | otherwise `AI.create` outside a request would find nothing |
| In tests? | one registry per test process, reset between `@test` cases | a test that registers a dataset must not change what another test's bare `AI.create` picks |
| Reset | `AI.reset_dataset_registry()` exists for tools and tests, and is never called implicitly | no silent reset is allowed, because it changes what a bare `AI.create` picks |

## 6. Configuration resolution and the dataset `train` uses

`train model` executes configuration in this order:

```text
1. resolve the name `model`                          -> a model object, or NYX6202
2. read  model.plan.dataset                           -> the dataset id + hash chosen at create time
3. look the id up in the run registry                 -> NYX7101/NYX7102 if unresolvable
4. re-validate the dataset's content hash             -> NYX7103 if the file changed since create
5. evaluate and validate the `with` mapping           -> unknown keys, wrong types, bad values
6. compare the merged config with plan.parameters      -> a conflicting value is an error, never a silent override
7. compare the plan hash                             -> `with` changes produce a new plan hash, which is recorded
8. begin the run lifecycle of 07 §5.2                -> validating -> preparing -> ...
```

Rules this fixes:

| # | Rule |
|---|---|
| 1 | A model is **bound to the dataset it was created with**. A `locate` after `AI.create` never changes what `train model` trains on; it changes what a *later* `AI.create` picks. |
| 2 | The dataset cannot be changed by `with` (`dataset=` is not an accepted key); changing it requires `AI.create(..., dataset=other)` and produces a new plan |
| 3 | `train` never re-selects the implicit dataset; the selection happens once, at `AI.create` |
| 4 | A stale content hash at `train` is an error, not a re-plan, because training on different data would defeat the plan hash |
| 5 | The `with` mapping fills gaps only: it may override a default, never an explicit `AI.create` argument |

## 7. Multiple datasets

Three honest answers, and only these. Everything else is a rule that reads well and does not hold.

| # | Scenario | Behavior |
|---|---|---|
| 1 | Two different datasets registered, bare `AI.create` | `NYX7102` with both ids, paths, hashes, and a ready-made `dataset=ds_a` fix. **No** “most recently located”, “largest” or “first” rule. |
| 2 | One dataset, several splits | not a multi-dataset case: splits are fields of one `Dataset` (07 §3.4) |
| 3 | Two datasets, one used to fine-tune a model created on the other | **out of scope for v1.0**: `base=` takes weights, not a second `Dataset`, and `NYX7105`-style explicit rejection beats an implicit second meaning |

A future merge/preprocess step would introduce a third object (`Dataset.shard(...)`), which this contract leaves room for and does not name.

## 8. Missing and invalid datasets — one table

| Situation | Code | Raised by |
|---|---|---|
| path missing, unreadable, or not a file/directory | `NYX7101` | `locate` |
| registry empty when `AI.create` needs an implicit one | `NYX7101` | `AI.create` |
| two or more registered, implicit selection requested | `NYX7102` | `AI.create` |
| unsupported format, unreadable rows, schema mismatch, invalid UTF-8 | `NYX7103` | `locate` |
| task inference fails or is ambiguous for the chosen type | `NYX7105` | `AI.create` |
| quality gate (empty dataset, missing target column, one-class target) | `NYX7104` | `locate` (warning alone: no) / `AI.create` (hard) |
| plan references a dataset no longer in the registry | `NYX7101` | `train` |
| dataset content hash changed since `AI.create` | `NYX7103` | `train` |
| dataset modified *during* training | `NYX7103` at the next validation checkpoint | `train` |
| a `Dataset` handle used after `AI.reset_dataset_registry()` | `NYX7103` (“stale handle”) | any consumer |

Every one of these raises; none returns a partial model. This is the same rule `07` §2 already states for `status`, applied to data.

## 9. The sketch, annotated

```nyxo
# 1. Register exactly one dataset for this interpretation.
call locate("C:/datasets/example.json")

# 2. One registered dataset -> it is selected explicitly, logged, and
#    recorded in the plan as dataset_hash. No argument needed.
model = AI.create(
    type="language_model",
    parameters="auto",
)

# 3. Train the plan. The dataset comes from model.plan.dataset.
train model
```

Four lines, no required argument, and every step visible: the dataset is registered by the first statement, selected by the second, and consumed by the third. The developer does not need to know what a registry is. That is the simplicity requirement of the brief, and it is achieved by making the implicit case the *correct* one instead of the *convenient* one.

## 10. What the developer experience costs, stated plainly

| Cost | What makes it acceptable |
|---|---|
| implicit selection is invisible | the plan records `dataset_hash`, §6 rows 2 and 4 make `train` verify it, and `model.plan.dataset` prints the id |
| a second `locate` changes a *future* `AI.create` | that is the only way the sketch can work, and `NYX7102` prevents the ambiguous version of it |
| the handle cannot supply rows | reading rows belongs to the trainer, and a second data API is a second compatibility surface |

## 11. Acceptance criteria

| # | Criterion | Measurement |
|---|---|---|
| E1 | The sketch runs | a committed `.nyx` file exactly matching §9 trains on the Phase 8 smoke dataset in CI |
| E2 | Determinism of selection | the same three-statement program always selects the same dataset id; a test asserts the id |
| E3 | Ambiguity | two `locate` calls then a bare `AI.create` raises `NYX7102` naming both |
| E4 | Binding | a `locate` after `AI.create` does not change `model.plan.dataset`; asserted by comparing plan hashes |
| E5 | Staleness | mutating the file between `AI.create` and `train` raises `NYX7103` and starts no run |
| E6 | No silent fallback | a test asserts no code path returns a model on zero datasets |
| E7 | Registry scope | a test process with two named runs keeps their registries disjoint |

## 12. Open questions for the owner

| # | Question | Recommended |
|---|---|---|
| 1 | Accept per-interpretation registry scope (§5)? | yes; a global registry makes notebooks order-dependent |
| 2 | Accept “the model is bound to its dataset; `train` re-validates rather than re-selects” (§6)? | yes; without it two documents describe two different selections |
| 3 | Accept `NYX7102` (not a new code) for the ambiguity case in `AI.create`? | yes; `07` §3.3 already uses it |
| 4 | Accept the “no second dataset in v1.0” scope (§7 row 3)? | yes |

## 13. What this document does not do

- It does not change `07`'s numbers, objects or lifecycle; it makes the existing text agree with itself.
- It does not add a statement, an argument or a runtime object.
- It does not begin Phase 8; no AI code is in this repository.
