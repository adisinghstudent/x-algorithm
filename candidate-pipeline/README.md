# Candidate Pipeline — Architecture Guide

This document describes the design and execution model of the `candidate-pipeline` crate, which provides the generic orchestration framework used by every feed-serving component in this repository (Home Mixer, Thunder, Grox, etc.). After reading this you will understand how each stage fits together, how to add a new component without touching the orchestrator, and why certain design choices were made.

---

## Table of Contents

- [Overview](#overview)
- [Pipeline Execution Order](#pipeline-execution-order)
- [Stage-by-Stage Reference](#stage-by-stage-reference)
  - [Query Hydrators](#query-hydrators)
  - [Dependent Query Hydrators](#dependent-query-hydrators)
  - [Sources](#sources)
  - [Candidate Hydrators](#candidate-hydrators)
  - [Filters](#filters)
  - [Scorers](#scorers)
  - [Selector](#selector)
  - [Post-Selection Hydrators and Filters](#post-selection-hydrators-and-filters)
  - [Side Effects](#side-effects)
- [Query Hydrators vs. Candidate Hydrators](#query-hydrators-vs-candidate-hydrators)
- [CachedHydrator: Two-Level Lookup](#cachedhydrator-two-level-lookup)
- [Side Effects: Logging and Caching](#side-effects-logging-and-caching)
- [PipelineResult Layout](#pipelineresult-layout)
- [Observability](#observability)
- [Extending the Pipeline](#extending-the-pipeline)

---

## Overview

The pipeline is a generic, async, trait-driven orchestrator parameterised over a query type `Q` and a candidate type `C`. Any struct that implements `CandidatePipeline<Q, C>` gets a fully wired `execute()` method; all it has to do is return slices of boxed trait objects for each stage.

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           CANDIDATE PIPELINE                                    │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│  Raw Request ──▶  Query     ──▶  Dependent  ──▶  Sources  ──▶  Candidate       │
│                  Hydrators       Query               (parallel)  Hydrators      │
│                  (parallel)      Hydrators                       (parallel)     │
│                                  (parallel)                                     │
│                                                                                 │
│  Candidate  ──▶  Filters  ──▶  Scorers  ──▶  Selector  ──▶  Post-Selection     │
│  Hydrators       (sequential)  (sequential)  (sort+cut)       Hydrators &       │
│                                                               Filters           │
│                                                                    │            │
│                                                         Final Candidates        │
│                                                                    │            │
│                                                         Side Effects (async,    │
│                                                         non-blocking)           │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## Pipeline Execution Order

The `execute()` method on `CandidatePipeline` runs stages in this fixed sequence:

```
┌──────────────────────────────────────────────────────────────────────┐
│  execute(query: Q) -> PipelineResult<Q, C>                           │
│                                                                      │
│  1.  hydrate_query            ← QueryHydrators         (parallel)    │
│  2.  hydrate_dependent_query  ← DependentQueryHydrators (parallel)   │
│  3.  fetch_candidates         ← Sources                (parallel)    │
│  4.  hydrate                  ← Hydrators              (parallel)    │
│  5.  filter                   ← Filters                (sequential)  │
│  6.  score                    ← Scorers                (sequential)  │
│  7.  select                   ← Selector               (one)         │
│  8.  hydrate_post_selection   ← PostSelectionHydrators (parallel)    │
│  9.  filter_post_selection    ← PostSelectionFilters   (sequential)  │
│  10. finalize                 ← hook (optional override)             │
│  11. truncate to result_size                                          │
│  12. run_side_effects         ← SideEffects            (tokio::spawn)│
└──────────────────────────────────────────────────────────────────────┘
```

Steps 1–11 are synchronous from the caller's perspective. Step 12 fires and forgets — it spawns a Tokio task and returns immediately so the caller receives its `PipelineResult` without waiting for side effects to complete.

---

## Stage-by-Stage Reference

### Query Hydrators

```
QueryHydrator<Q>
  fn enable(&self, query: &Q) -> bool
  async fn hydrate(&self, query: &Q) -> Result<Q, String>
  fn update(&self, query: &mut Q, hydrated: Q)
```

Query hydrators annotate the query object itself — not any candidate. Typical uses: fetch the requesting user's follow graph, expand topic IDs, load feature-switch overrides, attach an impression bloom filter. All enabled query hydrators run in parallel via `join_all`. Each one receives the original query, returns a new `Q` with its fields populated, and then `update` is called to merge only that hydrator's fields into the single mutable query. If a hydrator returns `Err`, it is silently skipped and the query keeps its previous values for those fields.

### Dependent Query Hydrators

Declared via `fn dependent_query_hydrators()` — the second query-hydration wave that runs after `query_hydrators` finish. This lets some hydrators read fields that were written by the first wave. For example, a hydrator that needs the user's expanded topic list (written in phase 1) before it can fetch starter-pack recommendations would go here. The concurrency model is identical to query hydrators: all run in parallel, results are merged via `update`.

### Sources

```
Source<Q, C>
  fn enable(&self, query: &Q) -> bool
  async fn source(&self, query: &Q) -> Result<Vec<C>, String>
```

Sources produce the initial candidate set. Multiple sources run in parallel; their results are concatenated in declaration order. A source that returns `Err` contributes zero candidates but does not abort the pipeline. Example sources: in-network Thunder posts, out-of-network Phoenix retrieval hits, ad candidates, promoted content.

### Candidate Hydrators

```
Hydrator<Q, C>
  fn enable(&self, query: &Q) -> bool
  async fn hydrate(&self, query: &Q, candidates: &[C]) -> Vec<Result<C, String>>
  fn update(&self, candidate: &mut C, hydrated: C)
  fn update_all(&self, candidates: &mut [C], hydrated: Vec<Result<C, String>>)
```

Candidate hydrators attach extra fields to the candidate objects. All enabled hydrators run in parallel against the same slice. Each returns a `Vec` of the same length in the same order — dropping candidates here is a contract violation (the runtime logs a length-mismatch warning and skips the hydrator's results instead of crashing). Use a filter stage to remove candidates. `update` copies only the fields that this hydrator owns, leaving all others untouched.

### Filters

```
Filter<Q, C>
  fn enable(&self, query: &Q) -> bool
  fn filter(&self, query: &Q, candidates: Vec<C>) -> FilterResult<C>

FilterResult<C> { kept: Vec<C>, removed: Vec<C> }
```

Filters run sequentially. The `kept` output of filter N is the input to filter N+1. Removed candidates are accumulated across all filters and returned in `PipelineResult::filtered_candidates` (useful for logging, impression tracking, and debugging). Per-filter removal counts are reported to `tracing` and the stats receiver automatically. Filters are intentionally synchronous — they should be pure in-memory predicates. Anything that needs a network call should be a hydrator that writes a boolean field, followed by a filter that reads it.

### Scorers

```
Scorer<Q, C>
  fn enable(&self, query: &Q) -> bool
  async fn score(&self, query: &Q, candidates: &[C]) -> Vec<Result<C, String>>
  fn update(&self, candidate: &mut C, scored: C)
  fn update_all(&self, candidates: &mut [C], scored: Vec<Result<C, String>>)
```

Scorers assign numeric engagement predictions to candidates. They are async (to allow model inference calls) but run sequentially so that scorer N+1 can read scores written by scorer N. Like hydrators, they must return a vector of the same length in the same order. Length mismatches are logged and the scorer's results are discarded for that request.

### Selector

```
Selector<Q, C>
  fn enable(&self, query: &Q) -> bool
  fn score(&self, candidate: &C) -> f64
  fn size(&self) -> Option<usize>
  fn select(&self, query: &Q, candidates: Vec<C>) -> SelectResult<C>

SelectResult<C> { selected: Vec<C>, non_selected: Vec<C> }
```

The selector is a single component (not a slice). The default `select` implementation sorts candidates by `score()` descending and optionally truncates to `size()`. Candidates that don't make the cut land in `non_selected` and are forwarded to side effects. Override `select` completely to implement custom reranking, diversity-injection, or interleaving.

### Post-Selection Hydrators and Filters

Registered via `post_selection_hydrators()` and `post_selection_filters()`. They run the same way as their pre-selection counterparts but only over the selected set. This is the right place for expensive signals that are wasteful to compute on every candidate — for example, fetching author profile images or computing precise brand-safety scores only on posts that will actually appear in the feed.

### Side Effects

```
SideEffect<Q, C>
  fn enable(&self, query: Arc<Q>) -> bool
  async fn side_effect(&self, input: Arc<SideEffectInput<Q, C>>) -> Result<(), String>

SideEffectInput<Q, C> {
    query: Arc<Q>,
    selected_candidates: Vec<C>,
    non_selected_candidates: Vec<C>,
}
```

Side effects run in a detached Tokio task spawned after the final candidate list is computed. All enabled side effects run in parallel inside that task. The caller receives `PipelineResult` immediately and never waits for side effects. `non_selected_candidates` includes both pre-selector rejections and post-selector truncations, enabling impression logging for everything that was considered. Return values are ignored — any errors should be handled internally (e.g., logged, sent to an error-reporting service).

Typical side effects:
- Writing selected candidates to an impression cache so the next request can filter already-served posts.
- Logging engagement labels for training data collection.
- Updating a user-level served-history bloom filter.
- Emitting analytics events to a downstream stream-processing system.

---

## Query Hydrators vs. Candidate Hydrators

The distinction is what gets enriched:

```
┌────────────────────────────────────────────────────────────────────┐
│  QueryHydrator<Q>                                                  │
│  ─────────────────                                                 │
│  Input:  &Q  (the request context)                                 │
│  Output: Q   (query with more fields populated)                    │
│  Runs:   before sources, candidates do not exist yet               │
│  Use when: fetching user context, feature flags, follow graphs,    │
│            topic expansions, bloom filters                         │
├────────────────────────────────────────────────────────────────────┤
│  Hydrator<Q, C>  (candidate hydrator)                              │
│  ────────────────────────────────────                              │
│  Input:  &Q, &[C]  (the query + all current candidates)            │
│  Output: Vec<Result<C, String>>  (same length, candidates with     │
│          additional fields)                                        │
│  Runs:   after sources, before filters and scorers                 │
│  Use when: fetching engagement counts, author metadata, language   │
│            codes, media type, brand-safety signals                 │
└────────────────────────────────────────────────────────────────────┘
```

The `update` / `update_all` pattern means each hydrator owns a narrow field slice. Two hydrators can operate on the same candidate type without stepping on each other's fields as long as each `update` implementation only copies the fields it controls.

---

## CachedHydrator: Two-Level Lookup

`CachedHydrator<Q, C>` is an extension of `Hydrator` that adds a cache tier. Implement it instead of `Hydrator` directly when the hydration data is expensive to fetch and can be reused across requests.

```
┌────────────────────────────────────────────────────────────────────┐
│  For each candidate in the batch:                                  │
│    key = cache_key(candidate)                                      │
│    if cache_store.get(key) hits:                                   │
│      result[i] = hydrate_from_cache(value)        ← fast path     │
│    else:                                                           │
│      add to missing_candidates list               ← slow path     │
│                                                                    │
│  hydrate_from_client(query, missing_candidates)                    │
│    → for each success: cache_store.insert(key, cache_value(...))   │
│                                                                    │
│  merge cache hits + client results back into result[]              │
└────────────────────────────────────────────────────────────────────┘
```

The blanket impl `impl<T: CachedHydrator<Q,C>> Hydrator<Q,C> for T` means a `CachedHydrator` can be boxed as `Box<dyn Hydrator<Q,C>>` and placed in the normal hydrators slice without any wrapper. Cache hits and misses are reported per hydrator name via the stats receiver.

---

## Side Effects: Logging and Caching

Side effects receive `SideEffectInput`, which carries the final query and both the selected and non-selected candidate sets. Because the non-selected set includes candidates that passed early filters but were beaten out by the selector, side effects see the full picture of what was considered.

Typical impression-cache side effect:

```rust
async fn side_effect(&self, input: Arc<SideEffectInput<MyQuery, MyCandidate>>) -> Result<(), String> {
    let ids: Vec<u64> = input.selected_candidates.iter().map(|c| c.post_id).collect();
    self.impression_cache.write(&input.query.user_id, &ids).await
        .map_err(|e| e.to_string())
}
```

Because side effects run in a `tokio::spawn`, a slow or failing side effect cannot degrade feed latency. However, the pipeline does not retry failed side effects — implement retry logic inside the `side_effect` implementation itself if needed.

---

## PipelineResult Layout

```
PipelineResult<Q, C> {
    retrieved_candidates:  Vec<C>,  // all candidates after hydration, before any filter
    filtered_candidates:   Vec<C>,  // union of pre- and post-selection removals
    selected_candidates:   Vec<C>,  // the final ranked list returned to the caller
    query:                 Arc<Q>,  // the fully hydrated query
}
```

`retrieved_candidates` minus `filtered_candidates` minus `selected_candidates` equals zero only if the selector consumed everything that survived filtering. In practice `retrieved_candidates` is the widest set and `selected_candidates` is the narrowest.

---

## Observability

Every stage records structured data automatically via `tracing` spans and the `xai_stats_receiver`:

- Span fields: `total_count`, `enabled_count`, `disabled` (comma-joined names of disabled components), `input_count`, `kept_count`, `removed_count`, `filter_rate`, `selected_count`, `non_selected_count`, `candidate_count`.
- Latency histograms: each stage is wrapped with `#[xai_stats_macro::receive_stats]` using appropriate histogram buckets (`Bucket0To50` for fast synchronous stages, `Bucket50To500` for hydrators, `Bucket500To2500` for full pipeline).
- Per-filter stats: `kept` and `removed` counts are incremented for each filter under the metric `{FilterName}.run`.
- Cache stats: `{HydratorName}.cache` with `cache_hit` / `cache_miss` scopes.
- Result stats: `{PipelineName}.execute` with `result_size` histogram and `result_empty` counter.
- Component inventory: `pipeline.components()` returns every stage and the names of all registered components, useful for startup logging and health endpoints.

---

## Extending the Pipeline

### Adding a new Source

```rust
use candidate_pipeline::{PipelineQuery, PipelineCandidate, source::Source};
use tonic::async_trait;

struct MyNewSource {
    client: MyClient,
}

#[async_trait]
impl Source<MyQuery, MyCandidate> for MyNewSource {
    // Only enable for users with the "new_source" feature flag
    fn enable(&self, query: &MyQuery) -> bool {
        query.params().get_bool("enable_my_new_source").unwrap_or(false)
    }

    async fn source(&self, query: &MyQuery) -> Result<Vec<MyCandidate>, String> {
        self.client
            .fetch(query.user_id)
            .await
            .map_err(|e| e.to_string())
    }
}
```

Register it by appending it to the `sources()` slice in your `CandidatePipeline` implementation.

### Adding a new Candidate Hydrator

```rust
use candidate_pipeline::{PipelineQuery, PipelineCandidate, hydrator::Hydrator};
use tonic::async_trait;

struct LanguageHydrator {
    lang_service: LanguageClient,
}

#[async_trait]
impl Hydrator<MyQuery, MyCandidate> for LanguageHydrator {
    async fn hydrate(
        &self,
        _query: &MyQuery,
        candidates: &[MyCandidate],
    ) -> Vec<Result<MyCandidate, String>> {
        let post_ids: Vec<u64> = candidates.iter().map(|c| c.post_id).collect();
        let langs = self.lang_service.batch_detect(&post_ids).await;

        // Must return exactly candidates.len() results in the same order
        candidates.iter().zip(langs).map(|(c, lang)| {
            let mut enriched = c.clone();
            enriched.language = lang;
            Ok(enriched)
        }).collect()
    }

    fn update(&self, candidate: &mut MyCandidate, hydrated: MyCandidate) {
        // Only copy the field(s) this hydrator owns
        candidate.language = hydrated.language;
    }
}
```

### Adding a cached Hydrator

```rust
use candidate_pipeline::hydrator::{CachedHydrator, CacheStore};

struct EngagementHydrator {
    cache: Arc<dyn CacheStore<u64, EngagementData>>,
    client: EngagementClient,
}

#[async_trait]
impl CachedHydrator<MyQuery, MyCandidate> for EngagementHydrator {
    type CacheKey   = u64;
    type CacheValue = EngagementData;

    fn cache_store(&self) -> &dyn CacheStore<u64, EngagementData> { &*self.cache }
    fn cache_key(&self, c: &MyCandidate) -> u64 { c.post_id }
    fn cache_value(&self, c: &MyCandidate) -> EngagementData { c.engagement.clone() }
    fn hydrate_from_cache(&self, v: EngagementData) -> MyCandidate {
        MyCandidate { engagement: v, ..Default::default() }
    }

    async fn hydrate_from_client(
        &self,
        _query: &MyQuery,
        candidates: &[MyCandidate],
    ) -> Vec<Result<MyCandidate, String>> {
        let ids: Vec<u64> = candidates.iter().map(|c| c.post_id).collect();
        self.client.batch_fetch(&ids).await
            .into_iter()
            .map(|r| r.map_err(|e| e.to_string()))
            .collect()
    }

    fn update(&self, candidate: &mut MyCandidate, hydrated: MyCandidate) {
        candidate.engagement = hydrated.engagement;
    }
}
```

### Adding a Filter

```rust
use candidate_pipeline::{PipelineQuery, PipelineCandidate, filter::{Filter, FilterResult}};

struct LanguageFilter;

impl Filter<MyQuery, MyCandidate> for LanguageFilter {
    fn filter(&self, query: &MyQuery, candidates: Vec<MyCandidate>) -> FilterResult<MyCandidate> {
        let (kept, removed) = candidates
            .into_iter()
            .partition(|c| c.language == query.preferred_language);
        FilterResult { kept, removed }
    }
}
```

### Adding a Side Effect

```rust
use candidate_pipeline::side_effect::{SideEffect, SideEffectInput};
use std::sync::Arc;

struct ImpressionLogger {
    store: ImpressionStore,
}

#[async_trait]
impl SideEffect<MyQuery, MyCandidate> for ImpressionLogger {
    async fn side_effect(
        &self,
        input: Arc<SideEffectInput<MyQuery, MyCandidate>>,
    ) -> Result<(), String> {
        let ids: Vec<u64> = input.selected_candidates.iter().map(|c| c.post_id).collect();
        self.store
            .log_impressions(input.query.user_id, &ids)
            .await
            .map_err(|e| e.to_string())
    }
}
```

### Short-circuiting without running the pipeline

When a request should return nothing immediately (e.g., for a test-only user or an authorised shadow-traffic drop), return `PipelineResult::empty()` before calling `execute`:

```rust
async fn handle(&self, query: MyQuery) -> PipelineResult<MyQuery, MyCandidate> {
    if self.is_test_user(&query) {
        return PipelineResult::empty();
    }
    self.pipeline.execute(query).await
}
```
