# Candidate Pipeline: Architecture Guide

The `candidate-pipeline` crate is the generic execution skeleton that every recommendation surface in the X system builds on. It defines a strict, ordered sequence of six stage types: **source → hydrator → filter → scorer → selector → side-effect**. Concrete pipelines (Home Mixer, Thunder, Phoenix) are assembled by wiring implementations of these stage traits into the `CandidatePipeline` trait and calling `execute`.

---

## Table of Contents

- [Pipeline Execution Order](#pipeline-execution-order)
- [Stage Composition](#stage-composition)
  - [Sources](#sources)
  - [Query Hydrators vs Candidate Hydrators](#query-hydrators-vs-candidate-hydrators)
  - [Filters](#filters)
  - [Scorers](#scorers)
  - [Selectors](#selectors)
- [Side Effects: Logging and Caching](#side-effects-logging-and-caching)
  - [CachedHydrator](#cachedhydrator)
- [Observability](#observability)
- [Extending the Pipeline](#extending-the-pipeline)
  - [Adding a Source](#adding-a-source)
  - [Adding a Candidate Hydrator](#adding-a-candidate-hydrator)
  - [Adding a Query Hydrator](#adding-a-query-hydrator)
  - [Adding a Filter](#adding-a-filter)
  - [Adding a Scorer](#adding-a-scorer)
  - [Adding a Selector](#adding-a-selector)
  - [Adding a Side Effect](#adding-a-side-effect)

---

## Pipeline Execution Order

A single call to `CandidatePipeline::execute` runs the following stages in order. Stages marked **parallel** run their registered components concurrently via `join_all`; stages marked **sequential** apply their registered components one after another.

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                          CANDIDATE PIPELINE EXECUTION                           │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│   ┌──────────────────────────────────────────────────────────────────────────┐  │
│   │  STAGE 1: QUERY HYDRATORS  (parallel)                                    │  │
│   │  Enrich PipelineQuery with viewer features, trust scores, geo metadata.  │  │
│   │  Runs before any candidate is fetched.                                   │  │
│   └───────────────────────────────┬──────────────────────────────────────────┘  │
│                                   │                                             │
│   ┌───────────────────────────────▼──────────────────────────────────────────┐  │
│   │  STAGE 2: DEPENDENT QUERY HYDRATORS  (parallel)                          │  │
│   │  Like Stage 1 but may read signals written by Stage 1 hydrators.         │  │
│   └───────────────────────────────┬──────────────────────────────────────────┘  │
│                                   │                                             │
│   ┌───────────────────────────────▼──────────────────────────────────────────┐  │
│   │  STAGE 3: SOURCES  (parallel)                                            │  │
│   │  Each source independently fetches a Vec<C>. Results are concatenated.   │  │
│   │  A failed source returns an empty list and does not abort the pipeline.  │  │
│   └───────────────────────────────┬──────────────────────────────────────────┘  │
│                                   │ retrieved_candidates                        │
│   ┌───────────────────────────────▼──────────────────────────────────────────┐  │
│   │  STAGE 4: CANDIDATE HYDRATORS  (parallel)                                │  │
│   │  Each hydrator enriches every candidate with one or more new fields.     │  │
│   │  Length invariant: output length == input length for every hydrator.     │  │
│   └───────────────────────────────┬──────────────────────────────────────────┘  │
│                                   │ hydrated_candidates                         │
│   ┌───────────────────────────────▼──────────────────────────────────────────┐  │
│   │  STAGE 5: FILTERS  (sequential)                                          │  │
│   │  Each filter partitions candidates into kept and removed.                │  │
│   │  Removed candidates accumulate in filtered_candidates on PipelineResult. │  │
│   └───────────────────────────────┬──────────────────────────────────────────┘  │
│                                   │ kept_candidates                             │
│   ┌───────────────────────────────▼──────────────────────────────────────────┐  │
│   │  STAGE 6: SCORERS  (sequential)                                          │  │
│   │  Each scorer assigns a numeric score to every surviving candidate.       │  │
│   │  Scorers run in registration order; the last scorer's value wins.        │  │
│   └───────────────────────────────┬──────────────────────────────────────────┘  │
│                                   │ scored_candidates                           │
│   ┌───────────────────────────────▼──────────────────────────────────────────┐  │
│   │  STAGE 7: SELECTOR  (single)                                             │  │
│   │  Sorts by score (descending) and optionally truncates to a size limit.   │  │
│   │  Emits selected and non_selected candidate lists.                        │  │
│   └───────────────────────────────┬──────────────────────────────────────────┘  │
│                                   │ selected_candidates                         │
│   ┌───────────────────────────────▼──────────────────────────────────────────┐  │
│   │  STAGE 8: POST-SELECTION HYDRATORS  (parallel)                           │  │
│   │  Same contract as Stage 4, applied only to the selected set.             │  │
│   └───────────────────────────────┬──────────────────────────────────────────┘  │
│                                   │                                             │
│   ┌───────────────────────────────▼──────────────────────────────────────────┐  │
│   │  STAGE 9: POST-SELECTION FILTERS  (sequential)                           │  │
│   │  Same contract as Stage 5, applied only to the selected set.             │  │
│   └───────────────────────────────┬──────────────────────────────────────────┘  │
│                                   │ final_candidates (truncated to result_size) │
│   ┌───────────────────────────────▼──────────────────────────────────────────┐  │
│   │  STAGE 10: SIDE EFFECTS  (detached async tasks)                          │  │
│   │  Fire-and-forget: impression logs, engagement counters, metrics.         │  │
│   │  Pipeline returns to caller before side effects complete.                │  │
│   └──────────────────────────────────────────────────────────────────────────┘  │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

The `PipelineResult<Q, C>` struct returned to the caller captures four collections: `retrieved_candidates` (post-hydration, pre-filter), `filtered_candidates` (all candidates removed by any filter across both filter passes), `selected_candidates` (the final ranked list), and a shared `Arc<Q>` hydrated query.

---

## Stage Composition

### Sources

`Source<Q, C>` is the entry point. Sources run in parallel; their `Vec<C>` outputs are concatenated into a single list before hydration begins.

```
         PipelineQuery (fully hydrated)
               │
       ┌───────┴────────┐
       │                │
   Source A          Source B           ...more sources
   (Thunder)         (Phoenix)
       │                │
       └───────┬────────┘
               │ concatenated Vec<C>
               ▼
          candidate list
```

A source must not apply scoring or filtering internally. If retrieval fails, it should return an empty list and record the error in its own metrics rather than propagating the error to the pipeline orchestrator. This ensures that a single backend outage degrades gracefully instead of producing an empty feed.

Key contract:

```rust
async fn source(&self, query: &Q) -> Result<Vec<C>, String>;
```

The `run` wrapper instruments latency and size metrics automatically via the `xai_stats_macro::receive_stats` attribute.

---

### Query Hydrators vs Candidate Hydrators

These two hydrator types operate on different objects and run at different points in the pipeline.

```
┌────────────────────────────────────────────────────────────────────────────┐
│                     HYDRATOR TAXONOMY                                      │
├─────────────────────────────┬──────────────────────────────────────────────┤
│  QueryHydrator<Q>           │  Hydrator<Q, C>                              │
├─────────────────────────────┼──────────────────────────────────────────────┤
│  Operates on:               │  Operates on:                                │
│    PipelineQuery            │    Vec<C>  (candidate list)                  │
│                             │                                              │
│  Runs:                      │  Runs:                                       │
│    Before sources           │    After sources, before filters             │
│    (Stages 1 and 2)         │    (Stage 4)  or after selector (Stage 8)    │
│                             │                                              │
│  Produces:                  │  Produces:                                   │
│    Enriched query object    │    Enriched candidates (same length/order)   │
│                             │                                              │
│  Examples:                  │  Examples:                                   │
│    Viewer feature lookup    │    Engagement count hydrator                 │
│    Topic follow list        │    Language code hydrator                    │
│    Bloom filter load        │    Media detection hydrator                  │
│    Impression history       │    Mutual follow score hydrator              │
│    IP / geo metadata        │                                              │
│                             │                                              │
│  Length invariant:          │  Length invariant:                           │
│    N/A (single query)       │    output.len() == input.len()  [STRICT]     │
├─────────────────────────────┴──────────────────────────────────────────────┤
│  Both run their registered components concurrently via join_all.            │
│  Both use an update() method to merge only their own fields back.           │
└────────────────────────────────────────────────────────────────────────────┘
```

The two-phase split for query hydrators (Stage 1 + Stage 2) allows some hydrators to read signals written by earlier ones. Stage 1 hydrators cannot see each other's results (they run concurrently on the original query snapshot); Stage 2 hydrators receive the already-Stage-1-enriched query and can therefore consume those signals as inputs.

The update pattern prevents hydrators from accidentally clobbering each other's fields. Each hydrator's `update` method copies only its own fields from the hydrated clone into the mutable original:

```rust
fn update(&self, candidate: &mut C, hydrated: C) {
    // copy only this hydrator's fields, e.g.:
    candidate.language = hydrated.language;
    candidate.media_type = hydrated.media_type;
}
```

If a hydrator returns a vector of a different length than it received, the pipeline logs a warning and discards that hydrator's results for all candidates in that batch rather than corrupting the list.

---

### Filters

Filters run sequentially. Each filter receives the full surviving candidate list and partitions it:

```
   candidates (before this filter)
          │
          ▼
    ┌─────────────┐
    │   Filter N  │
    └──────┬──────┘
           │
     ┌─────┴──────┐
     │            │
  kept          removed
  (continue)    (accumulated in
                 filtered_candidates)
```

All removed candidates from all filters are accumulated and returned in `PipelineResult::filtered_candidates`. They are never silently discarded — downstream observability and side-effects can inspect why any candidate was excluded.

Filter rate (removed / total) is recorded on the active tracing span and emitted as a stats metric automatically.

Filters also run a second time after the selector (Stage 9), applied only to the selected set. This lets you enforce rules (e.g. brand-safety guardrails, hard quality floors) that can only be evaluated once a score has been assigned.

---

### Scorers

Scorers run sequentially in registration order. Each scorer receives the full surviving candidate list, computes scores asynchronously, and merges only its own fields back via `update_all`. The final score a candidate carries into the selector is the value written by the last scorer in the chain.

```
  candidates (post-filter)
       │
       ▼
  ┌─────────┐
  │Scorer 1 │  e.g. Phoenix engagement model → writes raw_score
  └────┬────┘
       │
       ▼
  ┌─────────┐
  │Scorer 2 │  e.g. diversity re-weighter → writes adjusted_score
  └────┬────┘
       │
       ▼
  ┌─────────┐
  │Scorer N │  e.g. author freshness boost → writes final_score
  └────┬────┘
       │
       ▼
  candidates with score fields populated
```

Like hydrators, scorers enforce a length invariant: if `score()` returns a vector of a different length, the pipeline logs a warning and skips that scorer's update for all candidates.

Scorers must be pure functions of the candidate's feature map and the query context. No I/O or shared-state mutation is permitted inside `score()`.

---

### Selectors

The selector is the single stage that determines ordering and size. The default implementation sorts by score descending and optionally truncates to a configured limit:

```
  scored_candidates (unsorted)
         │
         ▼
  ┌─────────────────────┐
  │      Selector       │
  │                     │
  │  sort by score ↓    │
  │  split at size()    │
  └──────────┬──────────┘
             │
      ┌──────┴──────┐
      │             │
  selected      non_selected
  (served)      (truncated by pipeline
                 after result_size cap)
```

A selector that wants to enforce a hard quality floor may return fewer than the requested number, but must never return more. After the selector, the pipeline applies an additional truncation at `result_size()` (a separate cap defined on the pipeline itself).

Custom selectors can override `select()` entirely for diversity re-ranking, interleaving, or round-robin logic.

---

## Side Effects: Logging and Caching

Side effects run as detached `tokio::spawn` tasks after the final ranked list has been committed. The pipeline returns to the caller immediately; it does not await side-effect completion.

```
  final_candidates + hydrated query
            │
  ┌─────────┴────────┐
  │  SideEffectInput │  (Arc-shared, Clone-cheap)
  │  ├ query         │
  │  ├ selected      │
  │  └ non_selected  │
  └──────────────────┘
            │
     tokio::spawn ──────────────────────────────────────────────┐
                                                                │
       join_all(side_effects) in the background                 │
       ┌──────────────────┐  ┌───────────────────┐             │
       │ ImpressionLogger │  │ EngagementCounter │   ...more   │
       └──────────────────┘  └───────────────────┘             │
                                                                │
    ← pipeline already returned to caller at this point ────────┘
```

`SideEffectInput` bundles both the `selected_candidates` and the `non_selected_candidates` (everything the selector ranked below the cut, plus overflow from the `result_size` truncation). Side effects that implement impression-deduplication or shadow-ranking can read the full ranked set, not just the served slice.

Because side effects are detached, they have no mechanism to alter the candidate set or scores. Any write to shared state from a side effect is a logic error and will be silently ignored by the runner.

---

### CachedHydrator

`CachedHydrator<Q, C>` is a higher-level abstraction over `Hydrator` that adds a read-through cache layer automatically. Implementing `CachedHydrator` gives you `Hydrator` for free via a blanket `impl`.

Cache flow:

```
  candidates
       │
       ▼  for each candidate
  ┌────────────────────────────────────────────┐
  │  cache_key(candidate)                      │
  │         │                                  │
  │         ▼                                  │
  │  cache_store.get(key)                      │
  │         │                                  │
  │    ┌────┴────┐                             │
  │    │         │                             │
  │  HIT       MISS                            │
  │    │         │                             │
  │    ▼         ▼                             │
  │  hydrate_  batch into                      │
  │  from_     missing_candidates              │
  │  cache()   list                            │
  │    │         │                             │
  │    │         ▼                             │
  │    │  hydrate_from_client(missing...)      │
  │    │         │                             │
  │    │         ▼                             │
  │    │  cache_store.insert(key, value)       │
  │    │         │                             │
  │    └────┬────┘                             │
  │         │                                  │
  └─────────┼──────────────────────────────────┘
            │
       results[i] reassembled in original order
```

Cache hits and misses are recorded via `global_stats_receiver` automatically. Implementors only need to define five methods: `cache_store`, `cache_key`, `cache_value`, `hydrate_from_cache`, and `hydrate_from_client`.

---

## Observability

Every stage in the pipeline emits structured data automatically via two mechanisms:

1. **Tracing spans** — Each `run` wrapper is annotated with `#[tracing::instrument]`. Span fields record component name, input count, output count, latency in ms, filter rate, enabled/disabled component names. These spans are compatible with any OpenTelemetry-compatible backend.

2. **Stats metrics** — The `#[xai_stats_macro::receive_stats]` attribute on each `run` method wires latency histograms and size histograms into `global_stats_receiver`. At the pipeline level, `stat_result_size` records a final `result_size` histogram and a `result_empty` counter for every pipeline execution.

The `components()` method on `CandidatePipeline` returns a `Vec<PipelineComponents>` listing every registered component grouped by stage. This is useful for health-check endpoints and dashboard tooling that need to enumerate the pipeline's configuration at runtime.

---

## Extending the Pipeline

### Adding a Source

```rust
use candidate_pipeline::source::Source;
use candidate_pipeline::candidate_pipeline::{PipelineQuery, PipelineCandidate};
use tonic::async_trait;

pub struct MyNewSource {
    client: MyBackendClient,
}

#[async_trait]
impl Source<MyQuery, MyCandidate> for MyNewSource {
    async fn source(&self, query: &MyQuery) -> Result<Vec<MyCandidate>, String> {
        self.client
            .fetch(query.user_id())
            .await
            .map_err(|e| e.to_string())
    }

    // Optional: disable this source for internal test accounts
    fn enable(&self, query: &MyQuery) -> bool {
        !query.is_internal_test_user()
    }
}

// Wire into your pipeline:
fn sources(&self) -> &[Box<dyn Source<MyQuery, MyCandidate>>] {
    &self.sources  // Vec containing Box::new(MyNewSource { ... })
}
```

### Adding a Candidate Hydrator

```rust
use candidate_pipeline::hydrator::Hydrator;
use tonic::async_trait;

pub struct LanguageCodeHydrator {
    detector: LanguageDetector,
}

#[async_trait]
impl Hydrator<MyQuery, MyCandidate> for LanguageCodeHydrator {
    // MUST return a vec of the same length as `candidates`, in the same order.
    async fn hydrate(
        &self,
        _query: &MyQuery,
        candidates: &[MyCandidate],
    ) -> Vec<Result<MyCandidate, String>> {
        let texts: Vec<&str> = candidates.iter().map(|c| c.text.as_str()).collect();
        self.detector
            .detect_batch(&texts)
            .await
            .into_iter()
            .zip(candidates.iter())
            .map(|(lang, c)| {
                let mut enriched = c.clone();
                enriched.language = lang;
                Ok(enriched)
            })
            .collect()
    }

    // Copy only this hydrator's fields back; leave all other fields untouched.
    fn update(&self, candidate: &mut MyCandidate, hydrated: MyCandidate) {
        candidate.language = hydrated.language;
    }
}
```

For a cached version, implement `CachedHydrator` instead and get the cache layer for free:

```rust
use candidate_pipeline::hydrator::{CachedHydrator, CacheStore};

impl CachedHydrator<MyQuery, MyCandidate> for EngagementCountHydrator {
    type CacheKey = u64;     // post_id
    type CacheValue = Counts; // { likes, reposts, replies }

    fn cache_store(&self) -> &dyn CacheStore<u64, Counts> { &self.store }
    fn cache_key(&self, c: &MyCandidate) -> u64 { c.post_id }
    fn cache_value(&self, c: &MyCandidate) -> Counts { c.counts.clone() }
    fn hydrate_from_cache(&self, v: Counts) -> MyCandidate {
        MyCandidate { counts: v, ..MyCandidate::default() }
    }
    async fn hydrate_from_client(
        &self, _q: &MyQuery, candidates: &[MyCandidate],
    ) -> Vec<Result<MyCandidate, String>> {
        // call the real engagement service for cache-miss candidates
        ...
    }
    fn update(&self, candidate: &mut MyCandidate, hydrated: MyCandidate) {
        candidate.counts = hydrated.counts;
    }
}
// No Hydrator impl needed — the blanket impl covers it automatically.
```

### Adding a Query Hydrator

```rust
use candidate_pipeline::query_hydrator::QueryHydrator;
use tonic::async_trait;

pub struct TopicFollowListHydrator {
    topics_service: TopicsClient,
}

#[async_trait]
impl QueryHydrator<MyQuery> for TopicFollowListHydrator {
    async fn hydrate(&self, query: &MyQuery) -> Result<MyQuery, String> {
        let topics = self.topics_service
            .followed_topics(query.viewer_id())
            .await
            .map_err(|e| e.to_string())?;
        let mut enriched = query.clone();
        enriched.followed_topics = topics;
        Ok(enriched)
    }

    // Copy only this hydrator's fields; leave the rest of the query unchanged.
    fn update(&self, query: &mut MyQuery, hydrated: MyQuery) {
        query.followed_topics = hydrated.followed_topics;
    }
}
```

Place it in `query_hydrators()` for Stage 1, or in `dependent_query_hydrators()` if it reads signals written by another Stage-1 hydrator.

### Adding a Filter

```rust
use candidate_pipeline::filter::{Filter, FilterResult};

pub struct LanguageFilter;

impl Filter<MyQuery, MyCandidate> for LanguageFilter {
    fn filter(&self, query: &MyQuery, candidates: Vec<MyCandidate>) -> FilterResult<MyCandidate> {
        let viewer_langs = query.language_preferences();
        let (kept, removed): (Vec<_>, Vec<_>) = candidates
            .into_iter()
            .partition(|c| viewer_langs.contains(&c.language));
        FilterResult { kept, removed }
    }

    // All removed candidates appear in PipelineResult::filtered_candidates
    // for downstream observability — never silently drop them.
}
```

### Adding a Scorer

```rust
use candidate_pipeline::scorer::Scorer;
use tonic::async_trait;

pub struct FreshnessBoostScorer;

#[async_trait]
impl Scorer<MyQuery, MyCandidate> for FreshnessBoostScorer {
    // MUST return a vec of the same length as `candidates`, in the same order.
    async fn score(
        &self,
        _query: &MyQuery,
        candidates: &[MyCandidate],
    ) -> Vec<Result<MyCandidate, String>> {
        candidates
            .iter()
            .map(|c| {
                let age_hours = c.age_seconds as f64 / 3600.0;
                let boost = (1.0 / (1.0 + age_hours)).max(0.0);
                let mut scored = c.clone();
                scored.score = c.score + boost * 0.1;
                Ok(scored)
            })
            .collect()
    }

    fn update(&self, candidate: &mut MyCandidate, scored: MyCandidate) {
        candidate.score = scored.score;
    }
}
```

### Adding a Selector

```rust
use candidate_pipeline::selector::{Selector, SelectResult};

pub struct TopKWithDiversitySelector {
    k: usize,
    max_per_author: usize,
}

impl Selector<MyQuery, MyCandidate> for TopKWithDiversitySelector {
    fn score(&self, c: &MyCandidate) -> f64 {
        c.score
    }

    fn size(&self) -> Option<usize> {
        Some(self.k)
    }

    // Override select() entirely for custom logic; or rely on the default
    // sort-then-truncate implementation by only implementing score() and size().
    fn select(&self, _query: &MyQuery, candidates: Vec<MyCandidate>) -> SelectResult<MyCandidate> {
        let mut sorted = self.sort(candidates);
        let mut selected = Vec::with_capacity(self.k);
        let mut per_author: std::collections::HashMap<u64, usize> = Default::default();
        let mut non_selected = Vec::new();
        for c in sorted.drain(..) {
            let count = per_author.entry(c.author_id).or_insert(0);
            if *count < self.max_per_author && selected.len() < self.k {
                *count += 1;
                selected.push(c);
            } else {
                non_selected.push(c);
            }
        }
        SelectResult { selected, non_selected }
    }
}
```

### Adding a Side Effect

```rust
use candidate_pipeline::side_effect::{SideEffect, SideEffectInput};
use std::sync::Arc;
use tonic::async_trait;

pub struct ImpressionLogger {
    logger: EventLogger,
}

#[async_trait]
impl SideEffect<MyQuery, MyCandidate> for ImpressionLogger {
    async fn side_effect(
        &self,
        input: Arc<SideEffectInput<MyQuery, MyCandidate>>,
    ) -> Result<(), String> {
        let events: Vec<_> = input.selected_candidates.iter()
            .map(|c| ImpressionEvent {
                user_id: input.query.viewer_id(),
                post_id: c.post_id,
                timestamp: now_millis(),
            })
            .collect();
        self.logger.log_batch(events).await.map_err(|e| e.to_string())
    }
    // Side effects cannot alter the candidate set or scores.
    // They fire after execute() has already returned to the caller.
}
```

---

## Key Invariants to Remember

- Sources must not filter or score. If a backend fails, return an empty list.
- Hydrators (both query and candidate) must not add, remove, or reorder candidates. Violations are caught at runtime and the hydrator's fields are dropped for that batch.
- Filters must not silently drop candidates. Every input candidate must appear in exactly one of `kept` or `removed`.
- Scorers must be pure functions of the feature map and query context. No I/O, no shared-state mutation.
- Selectors must never return more candidates than requested.
- Side effects must not write to the candidate list. They run after the result has been committed.
