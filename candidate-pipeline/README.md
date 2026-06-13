# Candidate Pipeline — Architecture Guide

This document describes the architecture of the Rust `candidate-pipeline` crate: a generic, trait-driven framework that drives every retrieval and ranking pipeline in the X For You feed system. It covers execution order, component composition, the query-vs-candidate hydrator distinction, side-effect semantics, and copy-pasteable extension examples.

## Table of Contents

- [Overview](#overview)
- [Pipeline Execution Order](#pipeline-execution-order)
- [Component Composition](#component-composition)
  - [Sources](#sources)
  - [Query Hydrators](#query-hydrators)
  - [Candidate Hydrators](#candidate-hydrators)
  - [Query Hydrators vs Candidate Hydrators](#query-hydrators-vs-candidate-hydrators)
  - [Filters](#filters)
  - [Scorers](#scorers)
  - [Selector](#selector)
  - [Side Effects](#side-effects)
- [Observability](#observability)
- [Extending the Pipeline](#extending-the-pipeline)
  - [Adding a Source](#adding-a-source)
  - [Adding a Query Hydrator](#adding-a-query-hydrator)
  - [Adding a Candidate Hydrator (with caching)](#adding-a-candidate-hydrator-with-caching)
  - [Adding a Filter](#adding-a-filter)
  - [Adding a Scorer](#adding-a-scorer)
  - [Adding a Side Effect](#adding-a-side-effect)
  - [Wiring a Complete Pipeline](#wiring-a-complete-pipeline)

---

## Overview

The crate exposes a single orchestration trait — `CandidatePipeline<Q, C>` — parameterised over a query type `Q` and a candidate type `C`. Implementors declare which components populate each pipeline stage by returning slices of boxed trait objects. The provided `execute(query)` method then drives all stages in a fixed order, with full `tracing` instrumentation and stats emission built in.

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                        CANDIDATE PIPELINE (execute)                              │
│                                                                                  │
│   ┌───────────────────┐   ┌────────────────────────────┐                         │
│   │  1. Query         │   │  2. Dependent Query         │                         │
│   │     Hydrators     │──▶│     Hydrators               │                         │
│   │  (parallel)       │   │  (parallel, sees stage 1)   │                         │
│   └───────────────────┘   └────────────────┬───────────┘                         │
│                                            │                                     │
│                                            ▼                                     │
│                           ┌───────────────────────────────┐                      │
│                           │  3. Sources (parallel)        │                      │
│                           │     → Vec<C>                  │                      │
│                           └───────────────┬───────────────┘                      │
│                                           │                                      │
│                                           ▼                                      │
│                           ┌───────────────────────────────┐                      │
│                           │  4. Candidate Hydrators       │                      │
│                           │     (parallel)                │                      │
│                           └───────────────┬───────────────┘                      │
│                                           │                                      │
│                                           ▼                                      │
│                           ┌───────────────────────────────┐                      │
│                           │  5. Filters (sequential)      │                      │
│                           │     kept ──────────────────┐  │                      │
│                           │     removed ────────────┐  │  │                      │
│                           └──────────────────────┐  │  │  │                      │
│                                                  │  │  │  │                      │
│                                                  ▼  │  ▼  │                      │
│                           ┌──────────────────────┐  │  │  │                      │
│                           │  6. Scorers          │  │  │  │                      │
│                           │     (sequential)     │  │  │  │                      │
│                           └──────────┬───────────┘  │  │  │                      │
│                                      │              │  │  │                      │
│                                      ▼              │  │  │                      │
│                           ┌──────────────────────┐  │  │  │                      │
│                           │  7. Selector         │  │  │  │                      │
│                           │  selected ──────┐    │  │  │  │                      │
│                           │  non_selected──────────────────────────────────────┐ │
│                           └─────────────────│────┘  │  │  │                   │ │
│                                             │        │  │  │                   │ │
│                                             ▼        │  │  │                   │ │
│                           ┌──────────────────────┐   │  │  │                   │ │
│                           │  8. Post-Selection   │   │  │  │                   │ │
│                           │     Hydrators        │   │  │  │                   │ │
│                           │     (parallel)       │   │  │  │                   │ │
│                           └──────────┬───────────┘   │  │  │                   │ │
│                                      │               │  │  │                   │ │
│                                      ▼               │  │  │                   │ │
│                           ┌──────────────────────┐   │  │  │                   │ │
│                           │  9. Post-Selection   │   │  │  │                   │ │
│                           │     Filters          │   │  │  │                   │ │
│                           │     (sequential)     │   │  │  │                   │ │
│                           └──────────┬───────────┘   │  │  │                   │ │
│                                      │               │  │  │                   │ │
│                                      ▼               │  │  │                   │ │
│                           ┌──────────────────────┐   │  │  │                   │ │
│                           │  10. Truncate to     │   │  │  │                   │ │
│                           │      result_size     │───────────────────────────┘ │ │
│                           │  11. finalize()      │   │  │  │                     │
│                           └──────────┬───────────┘   │  │  │                     │
│                                      │               │  │  │                     │
│                                      │  ┌────────────┘  │  │                     │
│                                      │  │  ┌────────────┘  │                     │
│                                      │  │  │               │                     │
│                                      ▼  ▼  ▼               │                     │
│                           ┌───────────────────────────────┐ │                     │
│                           │  PipelineResult               │ │                     │
│                           │  • selected_candidates        │ │                     │
│                           │  • retrieved_candidates       │ │                     │
│                           │  • filtered_candidates        │ │                     │
│                           │  • query (Arc<Q>)             │ │                     │
│                           └───────────────────────────────┘ │                     │
│                                                             │                     │
│                           ┌─────────────────────────────────┘                    │
│                           ▼                                                      │
│              ┌──────────────────────────┐                                        │
│              │  12. Side Effects        │  ← tokio::spawn (non-blocking)         │
│              │      (parallel, async)   │                                        │
│              └──────────────────────────┘                                        │
│                                                                                  │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## Pipeline Execution Order

The `execute(query: Q)` method on `CandidatePipeline` runs twelve steps in this exact order:

| # | Stage | Parallelism | Trait |
|---|-------|-------------|-------|
| 1 | Query hydration | Parallel (all at once) | `QueryHydrator<Q>` |
| 2 | Dependent query hydration | Parallel (sees stage 1 output) | `QueryHydrator<Q>` |
| 3 | Source fetching | Parallel (all at once) | `Source<Q, C>` |
| 4 | Candidate hydration | Parallel (all at once) | `Hydrator<Q, C>` |
| 5 | Filtering | Sequential (ordered) | `Filter<Q, C>` |
| 6 | Scoring | Sequential (ordered) | `Scorer<Q, C>` |
| 7 | Selection | Single | `Selector<Q, C>` |
| 8 | Post-selection hydration | Parallel (all at once) | `Hydrator<Q, C>` |
| 9 | Post-selection filtering | Sequential (ordered) | `Filter<Q, C>` |
| 10 | Truncation to `result_size` | — | (built-in) |
| 11 | `finalize()` | — | (override hook) |
| 12 | Side effects | Parallel in spawned task | `SideEffect<Q, C>` |

Every component has an `enable(&query) -> bool` gate. Components that return `false` from `enable` are skipped for that request without affecting the others. This allows per-request feature-flag control without branching in the pipeline wiring.

The `PipelineStage` enum names each stage for tracing and the `components()` introspection method:

```rust
pub enum PipelineStage {
    QueryHydrator,
    DependentQueryHydrator,
    Source,
    Hydrator,
    PostSelectionHydrator,
    Filter,
    PostSelectionFilter,
    Scorer,
    Selector,
    SideEffect,
}
```

---

## Component Composition

### Sources

```
Source<Q, C>
  └── source(&Q) -> Result<Vec<C>, String>   ← implement this
      run(&Q)    -> Result<Vec<C>, String>   ← provided (tracing + stats)
      enable(&Q) -> bool                     ← optional gate
      name()     -> &'static str             ← auto-derived from type name
```

Sources produce the raw candidate list. All enabled sources are run **in parallel** via `join_all`, and their results are concatenated. A source returning `Err` is logged and its candidates dropped; the pipeline continues with results from other sources.

```
┌─────────────────────────────────────────────────────┐
│  Sources (parallel)                                 │
│                                                     │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────┐ │
│  │ ThunderSource│   │PhoenixSource │   │  AdSource│ │
│  │  in-network  │   │ out-of-net   │   │  (ads)   │ │
│  └──────┬───────┘   └──────┬───────┘   └────┬─────┘ │
│         │                  │                │       │
│         └──────────────────┴────────────────┘       │
│                            │                        │
│                    concat → Vec<C>                  │
└─────────────────────────────────────────────────────┘
```

### Query Hydrators

```
QueryHydrator<Q>
  └── hydrate(&Q) -> Result<Q, String>   ← implement this
      update(&mut Q, Q)                  ← implement this (merge hydrated fields)
      run(&Q)    -> Result<Q, String>    ← provided (tracing + stats)
      enable(&Q) -> bool                 ← optional gate
      name()     -> &'static str
```

Query hydrators enrich the query struct before any candidates are fetched. All enabled hydrators run **in parallel**, each receiving the original query. When results arrive, each hydrator calls its `update(&mut Q, Q)` to copy only its own fields onto the in-place query — so hydrators must not overwrite each other's fields.

There are two passes:

- **Stage 1** (`query_hydrators`): baseline enrichment — e.g. user feature lookup, topic follow list, impression bloom filter, mutual follow graph.
- **Stage 2** (`dependent_query_hydrators`): enrichment that depends on stage 1 output — e.g. a model that needs the user embedding populated by stage 1.

### Candidate Hydrators

```
Hydrator<Q, C>
  └── hydrate(&Q, &[C]) -> Vec<Result<C, String>>   ← implement this
      update(&mut C, C)                              ← implement this (merge fields)
      run(&Q, &[C])    -> Vec<Result<C, String>>     ← provided (tracing + stats + length guard)
      update_all(&mut [C], Vec<Result<C,String>>)    ← provided
      enable(&Q)       -> bool                       ← optional gate
      name()           -> &'static str
```

Candidate hydrators enrich the candidate list after it is assembled by sources. All enabled hydrators run **in parallel**, each receiving the full candidate slice. When all complete, each calls `update_all` to merge its own fields back — so hydrators must own non-overlapping fields of the candidate struct.

**Critical invariant**: `hydrate` must return exactly as many items as it received, in the same order. Dropping a candidate is not allowed in a hydrator — use a `Filter` instead. If the length mismatches, the framework emits a `warn!` log and treats the entire hydrator's output as errors, leaving those candidates' fields unchanged.

`CachedHydrator` (see [Adding a Candidate Hydrator with caching](#adding-a-candidate-hydrator-with-caching)) is a higher-level abstraction built on `Hydrator` that adds automatic cache-aside logic. Any type implementing `CachedHydrator` automatically satisfies `Hydrator` via a blanket `impl`.

### Query Hydrators vs Candidate Hydrators

This is the most common point of confusion. The distinction is simple:

| | `QueryHydrator<Q>` | `Hydrator<Q, C>` |
|---|---|---|
| **Operates on** | The query struct — one object per request | The candidate list — one entry per candidate |
| **Output** | A hydrated `Q` (query fields added) | A `Vec<Result<C, String>>` (candidate fields added) |
| **Runs** | Before any candidate is fetched (stages 1 & 2) | After all candidates are fetched (stages 4 & 8) |
| **Examples** | User profile lookup, topic follows, bloom filter | Engagement count fetch, brand safety signal, language code |

```
Query Hydrators — "tell me more about this USER before I fetch anything"

  Query (user_id, surface, ...)
      │
      ▼  [parallel]
  ┌──────────────────────────────────────────────┐
  │  UserProfileHydrator   → adds user_embedding │
  │  TopicFollowsHydrator  → adds followed_topics│
  │  ImpressionBloomFilter → adds seen_post_ids  │
  └──────────────────────────────────────────────┘
      │
      ▼
  Enriched Query (user_embedding, followed_topics, seen_post_ids, ...)


Candidate Hydrators — "tell me more about these POSTS I just fetched"

  Vec<Candidate> (post_id, author_id, ...)
      │
      ▼  [parallel]
  ┌──────────────────────────────────────────────┐
  │  EngagementCountHydrator → adds like_count   │
  │  BrandSafetyHydrator     → adds brand_safe   │
  │  LanguageCodeHydrator    → adds lang_code     │
  └──────────────────────────────────────────────┘
      │
      ▼
  Vec<Candidate> (post_id, author_id, like_count, brand_safe, lang_code, ...)
```

### Filters

```
Filter<Q, C>
  └── filter(&Q, Vec<C>) -> FilterResult<C>   ← implement this
      run(&Q, Vec<C>)   -> FilterResult<C>    ← provided (tracing + stats)
      enable(&Q)        -> bool               ← optional gate
      name()            -> &'static str
      stat(&FilterResult<C>)                  ← provided (stats emission)
```

`FilterResult<C>` has two fields: `kept: Vec<C>` (candidates that continue) and `removed: Vec<C>` (candidates removed from further processing). The removed candidates are accumulated in `PipelineResult::filtered_candidates` so callers can inspect what was dropped and why.

Filters run **sequentially** in declaration order. The `kept` output of one filter becomes the input to the next. The ordering matters — a spam filter placed before an engagement filter will remove spam candidates before they consume scoring resources.

Two filter passes exist:

- **Stage 5** (`filters`): pre-selection filtering on the full hydrated+unscored candidate pool.
- **Stage 9** (`post_selection_filters`): filtering after selection — e.g. deduplication or brand-safety enforcement on the final shortlist.

### Scorers

```
Scorer<Q, C>
  └── score(&Q, &[C]) -> Vec<Result<C, String>>   ← implement this
      update(&mut C, C)                            ← implement this
      run(&Q, &[C])   -> Vec<Result<C, String>>    ← provided (tracing + stats + length guard)
      update_all(...)                              ← provided
      enable(&Q)      -> bool                      ← optional gate
      name()          -> &'static str
```

Scorers assign numeric scores to candidates. The API is identical to `Hydrator` — return an ordered, length-preserving `Vec<Result<C, String>>` and implement `update` to write only the scorer's own score field. Scorers run **sequentially**, so a later scorer can read scores written by an earlier one (useful for score composition or re-ranking).

### Selector

```
Selector<Q, C>
  └── score(&C) -> f64           ← implement this (extract sort key)
      size()    -> Option<usize> ← optional truncation limit
      select(&Q, Vec<C>) -> SelectResult<C>   ← provided default (sort + truncate)
      sort(Vec<C>)       -> Vec<C>             ← provided (descending by score())
      run(&Q, Vec<C>)    -> SelectResult<C>    ← provided (tracing + stats)
      enable(&Q)         -> bool               ← optional gate
      name()             -> &'static str
```

There is exactly **one** selector per pipeline. It sorts candidates by `score(&C)` in descending order and optionally truncates to `size()`. The output is `SelectResult<C>` with `selected` (continues to post-selection stages) and `non_selected` (goes into `PipelineResult::filtered_candidates`).

### Side Effects

```
SideEffect<Q, C>
  └── side_effect(Arc<SideEffectInput<Q,C>>) -> Result<(), String>   ← implement this
      run(Arc<SideEffectInput<Q,C>>)         ← provided (stats)
      enable(Arc<Q>)  -> bool                ← optional gate
      name()          -> &'static str
```

`SideEffectInput` carries the hydrated query, the final selected candidates, and the non-selected candidates. Side effects run **after** `execute` returns its `PipelineResult` — they are spawned in a detached `tokio::spawn` and do not block the response path.

Typical uses:
- **Logging**: write the final ranked list to an audit trail or analytics sink.
- **Caching**: populate a Redis cache with the selected candidates so the next request can shortcut source fetching.
- **Feedback signals**: write impression events back to the training data pipeline.

```
┌──────────────────────────────────────────────────────────────────────────┐
│  Side Effects (after result is returned to caller)                       │
│                                                                          │
│  SideEffectInput {                                                       │
│    query: Arc<Q>                   ← full hydrated query                 │
│    selected_candidates: Vec<C>     ← the final ranked list               │
│    non_selected_candidates: Vec<C> ← everything dropped or not selected  │
│  }                                                                       │
│           │                                                              │
│           ├──▶  ImpressionLoggerSideEffect   (writes audit log)          │
│           ├──▶  CandidateCacheSideEffect     (warms candidate cache)     │
│           └──▶  FeedbackWriterSideEffect     (emits training signals)    │
│                                                                          │
│  All run in parallel inside tokio::spawn; errors are logged, not fatal.  │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Observability

Every component is instrumented automatically by the framework. You get the following for free without adding any code to your implementation:

**Tracing spans** — each stage and each individual component gets a `tracing::instrument` span with structured fields:

- `name` — the short type name of the component
- `total_count` / `enabled_count` / `disabled` — which components ran vs were gated off
- `latency_ms` — wall-clock duration of the stage
- `size` / `candidate_count` — candidate count at each stage transition
- `kept_count` / `removed_count` / `filter_rate` — per-filter breakdown

**Stats metrics** (via `xai_stats_receiver`):

- `<ComponentName>.run.requests.kept` / `.removed` — filter throughput counters
- `<ComponentName>.cache.requests.cache_hit` / `.cache_miss` — cached hydrator cache stats
- `<PipelineName>.execute.requests.result_size` — histogram of final result size
- `<PipelineName>.execute.requests.result_empty` — counter when result is empty

---

## Extending the Pipeline

### Adding a Source

```rust
use candidate_pipeline::source::Source;
use candidate_pipeline::candidate_pipeline::{PipelineQuery, PipelineCandidate};
use tonic::async_trait;

pub struct ThunderSource {
    pub client: ThunderClient,
}

#[async_trait]
impl Source<MyQuery, MyCandidate> for ThunderSource {
    fn enable(&self, query: &MyQuery) -> bool {
        // Only run for non-test users
        !query.params().get_bool("is_test_user")
    }

    async fn source(&self, query: &MyQuery) -> Result<Vec<MyCandidate>, String> {
        let posts = self.client
            .fetch_in_network(query.user_id, query.follower_count)
            .await
            .map_err(|e| e.to_string())?;
        Ok(posts.into_iter().map(MyCandidate::from_thunder).collect())
    }
}
```

### Adding a Query Hydrator

```rust
use candidate_pipeline::query_hydrator::QueryHydrator;
use tonic::async_trait;

pub struct UserProfileHydrator {
    pub profile_client: ProfileClient,
}

#[async_trait]
impl QueryHydrator<MyQuery> for UserProfileHydrator {
    async fn hydrate(&self, query: &MyQuery) -> Result<MyQuery, String> {
        let profile = self.profile_client
            .get(query.user_id)
            .await
            .map_err(|e| e.to_string())?;
        let mut hydrated = query.clone();
        hydrated.user_embedding = profile.embedding;
        hydrated.account_age_days = profile.account_age_days;
        Ok(hydrated)
    }

    // Copy only this hydrator's fields — do not touch fields owned by other hydrators.
    fn update(&self, query: &mut MyQuery, hydrated: MyQuery) {
        query.user_embedding = hydrated.user_embedding;
        query.account_age_days = hydrated.account_age_days;
    }
}
```

### Adding a Candidate Hydrator (with caching)

Use the plain `Hydrator` trait for simple cases:

```rust
use candidate_pipeline::hydrator::Hydrator;
use tonic::async_trait;

pub struct EngagementCountHydrator {
    pub counts_client: EngagementClient,
}

#[async_trait]
impl Hydrator<MyQuery, MyCandidate> for EngagementCountHydrator {
    // IMPORTANT: returned Vec must be same length and order as input.
    async fn hydrate(&self, _query: &MyQuery, candidates: &[MyCandidate])
        -> Vec<Result<MyCandidate, String>>
    {
        let ids: Vec<u64> = candidates.iter().map(|c| c.post_id).collect();
        let counts = self.counts_client.batch_get(&ids).await;
        candidates.iter().zip(counts).map(|(c, count)| {
            let mut enriched = c.clone();
            enriched.like_count = count.likes;
            enriched.repost_count = count.reposts;
            Ok(enriched)
        }).collect()
    }

    // Copy only this hydrator's fields.
    fn update(&self, candidate: &mut MyCandidate, hydrated: MyCandidate) {
        candidate.like_count = hydrated.like_count;
        candidate.repost_count = hydrated.repost_count;
    }
}
```

Use `CachedHydrator` to add cache-aside for expensive remote calls:

```rust
use candidate_pipeline::hydrator::{CachedHydrator, CacheStore};
use tonic::async_trait;

pub struct CachedEngagementHydrator {
    pub client: EngagementClient,
    pub cache: Arc<RedisStore>,  // implements CacheStore<u64, EngagementCounts>
}

#[async_trait]
impl CachedHydrator<MyQuery, MyCandidate> for CachedEngagementHydrator {
    type CacheKey = u64;              // keyed by post_id
    type CacheValue = EngagementCounts; // what we store in cache

    fn cache_store(&self) -> &dyn CacheStore<u64, EngagementCounts> {
        self.cache.as_ref()
    }

    fn cache_key(&self, candidate: &MyCandidate) -> u64 {
        candidate.post_id
    }

    fn cache_value(&self, hydrated: &MyCandidate) -> EngagementCounts {
        EngagementCounts { likes: hydrated.like_count, reposts: hydrated.repost_count }
    }

    fn hydrate_from_cache(&self, value: EngagementCounts) -> MyCandidate {
        MyCandidate { like_count: value.likes, repost_count: value.reposts, ..Default::default() }
    }

    async fn hydrate_from_client(&self, _query: &MyQuery, candidates: &[MyCandidate])
        -> Vec<Result<MyCandidate, String>>
    {
        // Only called for cache-miss candidates — same as plain Hydrator::hydrate
        let ids: Vec<u64> = candidates.iter().map(|c| c.post_id).collect();
        let counts = self.client.batch_get(&ids).await;
        candidates.iter().zip(counts).map(|(c, count)| {
            let mut enriched = c.clone();
            enriched.like_count = count.likes;
            enriched.repost_count = count.reposts;
            Ok(enriched)
        }).collect()
    }

    fn update(&self, candidate: &mut MyCandidate, hydrated: MyCandidate) {
        candidate.like_count = hydrated.like_count;
        candidate.repost_count = hydrated.repost_count;
    }
}
// No impl Hydrator<...> needed — the blanket impl handles it automatically.
```

### Adding a Filter

```rust
use candidate_pipeline::filter::{Filter, FilterResult};

pub struct SpamFilter;

impl Filter<MyQuery, MyCandidate> for SpamFilter {
    fn filter(&self, _query: &MyQuery, candidates: Vec<MyCandidate>) -> FilterResult<MyCandidate> {
        let (kept, removed): (Vec<_>, Vec<_>) = candidates
            .into_iter()
            .partition(|c| !c.is_spam);
        FilterResult { kept, removed }
    }
}
```

### Adding a Scorer

```rust
use candidate_pipeline::scorer::Scorer;
use tonic::async_trait;

pub struct PhoenixScorer {
    pub model: PhoenixRanker,
}

#[async_trait]
impl Scorer<MyQuery, MyCandidate> for PhoenixScorer {
    // IMPORTANT: returned Vec must be same length and order as input.
    async fn score(&self, query: &MyQuery, candidates: &[MyCandidate])
        -> Vec<Result<MyCandidate, String>>
    {
        let logits = self.model.rank(query.user_embedding, candidates).await;
        candidates.iter().zip(logits).map(|(c, logit)| {
            let mut scored = c.clone();
            scored.relevance_score = logit.weighted_engagement();
            Ok(scored)
        }).collect()
    }

    fn update(&self, candidate: &mut MyCandidate, scored: MyCandidate) {
        candidate.relevance_score = scored.relevance_score;
    }
}
```

### Adding a Side Effect

```rust
use candidate_pipeline::side_effect::{SideEffect, SideEffectInput};
use tonic::async_trait;
use std::sync::Arc;

pub struct ImpressionLogger {
    pub logger: AnalyticsClient,
}

#[async_trait]
impl SideEffect<MyQuery, MyCandidate> for ImpressionLogger {
    async fn side_effect(&self, input: Arc<SideEffectInput<MyQuery, MyCandidate>>)
        -> Result<(), String>
    {
        let events: Vec<_> = input.selected_candidates.iter()
            .map(|c| ImpressionEvent { user_id: input.query.user_id, post_id: c.post_id })
            .collect();
        self.logger.log_batch(events).await.map_err(|e| e.to_string())
    }
}
```

### Wiring a Complete Pipeline

```rust
use candidate_pipeline::candidate_pipeline::{CandidatePipeline, PipelineQuery, PipelineCandidate};
use candidate_pipeline::side_effect::SideEffect;
use std::sync::Arc;
use tonic::async_trait;
use xai_feature_switches::Params;

// Query and candidate types
#[derive(Clone, Default)]
pub struct MyQuery {
    pub user_id: u64,
    pub user_embedding: Vec<f32>,
    pub followed_topics: Vec<u64>,
}

impl PipelineQuery for MyQuery {
    fn params(&self) -> &Params { &self.params }
    fn decider(&self) -> Option<&xai_decider::Decider> { None }
}

#[derive(Clone)]
pub struct MyCandidate {
    pub post_id: u64,
    pub author_id: u64,
    pub is_spam: bool,
    pub like_count: u64,
    pub relevance_score: f64,
}

// The pipeline struct holds its components
pub struct ForYouPipeline {
    query_hydrators: Vec<Box<dyn QueryHydrator<MyQuery>>>,
    sources: Vec<Box<dyn Source<MyQuery, MyCandidate>>>,
    hydrators: Vec<Box<dyn Hydrator<MyQuery, MyCandidate>>>,
    filters: Vec<Box<dyn Filter<MyQuery, MyCandidate>>>,
    scorers: Vec<Box<dyn Scorer<MyQuery, MyCandidate>>>,
    selector: Box<dyn Selector<MyQuery, MyCandidate>>,
    side_effects: Arc<Vec<Box<dyn SideEffect<MyQuery, MyCandidate>>>>,
}

impl ForYouPipeline {
    pub fn new(clients: &Clients) -> Self {
        Self {
            query_hydrators: vec![
                Box::new(UserProfileHydrator::new(&clients.profile)),
                Box::new(TopicFollowsHydrator::new(&clients.topics)),
            ],
            sources: vec![
                Box::new(ThunderSource::new(&clients.thunder)),
                Box::new(PhoenixRetrievalSource::new(&clients.phoenix)),
            ],
            hydrators: vec![
                Box::new(CachedEngagementHydrator::new(&clients.engagement, &clients.cache)),
                Box::new(BrandSafetyHydrator::new(&clients.brand_safety)),
            ],
            filters: vec![
                Box::new(SpamFilter),
                Box::new(SeenPostFilter::new(&clients.bloom)),
            ],
            scorers: vec![
                Box::new(PhoenixScorer::new(&clients.phoenix_ranker)),
            ],
            selector: Box::new(TopKSelector { k: 1500 }),
            side_effects: Arc::new(vec![
                Box::new(ImpressionLogger::new(&clients.analytics)),
            ]),
        }
    }
}

#[async_trait]
impl CandidatePipeline<MyQuery, MyCandidate> for ForYouPipeline {
    fn query_hydrators(&self) -> &[Box<dyn QueryHydrator<MyQuery>>] {
        &self.query_hydrators
    }
    fn sources(&self) -> &[Box<dyn Source<MyQuery, MyCandidate>>] {
        &self.sources
    }
    fn hydrators(&self) -> &[Box<dyn Hydrator<MyQuery, MyCandidate>>] {
        &self.hydrators
    }
    fn filters(&self) -> &[Box<dyn Filter<MyQuery, MyCandidate>>] {
        &self.filters
    }
    fn scorers(&self) -> &[Box<dyn Scorer<MyQuery, MyCandidate>>] {
        &self.scorers
    }
    fn selector(&self) -> &dyn Selector<MyQuery, MyCandidate> {
        self.selector.as_ref()
    }
    fn post_selection_hydrators(&self) -> &[Box<dyn Hydrator<MyQuery, MyCandidate>>] {
        &[]
    }
    fn post_selection_filters(&self) -> &[Box<dyn Filter<MyQuery, MyCandidate>>] {
        &[]
    }
    fn side_effects(&self) -> Arc<Vec<Box<dyn SideEffect<MyQuery, MyCandidate>>>> {
        self.side_effects.clone()
    }
    fn result_size(&self) -> usize {
        200
    }
}

// Usage
let pipeline = ForYouPipeline::new(&clients);
let result = pipeline.execute(query).await;
// result.selected_candidates — the final ranked feed
// result.filtered_candidates — everything that was dropped (inspect for debugging)
// result.retrieved_candidates — the full hydrated set before filtering
```
