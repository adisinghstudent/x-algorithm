# Candidate Pipeline: Architecture Guide

This guide explains the design of the `candidate-pipeline` Rust crate — a generic, composable framework for building recommendation pipelines. The same execution model powers every candidate source in the For You feed (Thunder in-network posts, Phoenix out-of-network posts, ads, who-to-follow, etc.).

## Table of Contents

- [Overview](#overview)
- [Pipeline Execution Order](#pipeline-execution-order)
- [Stage Composition](#stage-composition)
  - [Query Hydrators vs. Candidate Hydrators](#query-hydrators-vs-candidate-hydrators)
  - [Sources](#sources)
  - [Candidate Hydrators](#candidate-hydrators)
  - [Filters](#filters)
  - [Scorers](#scorers)
  - [Selector](#selector)
  - [Post-Selection Hydrators and Filters](#post-selection-hydrators-and-filters)
  - [Side Effects](#side-effects)
- [CachedHydrator](#cachedhydrator)
- [Observability](#observability)
- [Extension Examples](#extension-examples)

---

## Overview

`CandidatePipeline<Q, C>` is a generic async trait parameterised over a query type `Q` and a candidate type `C`. Callers implement the trait by returning slices of boxed stage components; the framework calls `execute(query)` and runs the full sequence automatically.

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                         CANDIDATE PIPELINE EXECUTION                             │
├──────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│  User Request                                                                    │
│       │                                                                          │
│       ▼                                                                          │
│  ┌────────────────────┐   ┌────────────────────┐                                 │
│  │  Query Hydrators   │──▶│ Dependent Query    │   (parallel within each stage)  │
│  │  (parallel)        │   │ Hydrators          │                                 │
│  └────────────────────┘   └────────┬───────────┘                                 │
│                                    │ hydrated query                              │
│                                    ▼                                             │
│                     ┌──────────────────────────┐                                 │
│                     │   Sources (parallel)     │──▶ raw candidates              │
│                     └──────────────────────────┘                                 │
│                                    │                                             │
│                                    ▼                                             │
│                     ┌──────────────────────────┐                                 │
│                     │  Hydrators (parallel)    │──▶ enriched candidates         │
│                     └──────────────────────────┘                                 │
│                                    │                                             │
│                                    ▼                                             │
│                     ┌──────────────────────────┐                                 │
│                     │  Filters (sequential)    │──▶ kept | removed              │
│                     └──────────────────────────┘                                 │
│                                    │ kept                                        │
│                                    ▼                                             │
│                     ┌──────────────────────────┐                                 │
│                     │  Scorers (sequential)    │──▶ scored candidates           │
│                     └──────────────────────────┘                                 │
│                                    │                                             │
│                                    ▼                                             │
│                     ┌──────────────────────────┐                                 │
│                     │  Selector (one)          │──▶ selected | non_selected     │
│                     └──────────────────────────┘                                 │
│                                    │ selected                                    │
│                                    ▼                                             │
│                     ┌──────────────────────────┐                                 │
│                     │  Post-Selection          │                                 │
│                     │  Hydrators (parallel)   │                                 │
│                     └──────────────────────────┘                                 │
│                                    │                                             │
│                                    ▼                                             │
│                     ┌──────────────────────────┐                                 │
│                     │  Post-Selection          │                                 │
│                     │  Filters (sequential)   │                                 │
│                     └──────────────────────────┘                                 │
│                                    │ final_candidates (truncated to result_size) │
│                                    ▼                                             │
│                     ┌──────────────────────────┐                                 │
│                     │  Side Effects (parallel, │──▶ fire-and-forget (spawned)   │
│                     │  non-blocking)           │                                 │
│                     └──────────────────────────┘                                 │
│                                    │                                             │
│                                    ▼                                             │
│                             PipelineResult                                       │
│                       (returned to caller immediately)                           │
│                                                                                  │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## Pipeline Execution Order

The `execute` method in `CandidatePipeline` runs the following steps in order:

1. `hydrate_query` — all `QueryHydrator`s run in parallel; results are merged into the query.
2. `hydrate_dependent_query` — all `DependentQueryHydrator`s run in parallel; they see the already-enriched query from step 1.
3. `fetch_candidates` — all `Source`s run in parallel; their candidate lists are concatenated.
4. `hydrate` — all `Hydrator`s run in parallel; each enriches candidate fields without changing the order or count.
5. `filter` — all `Filter`s run sequentially; each partitions the remaining candidates into kept and removed.
6. `score` — all `Scorer`s run sequentially; each updates candidate score fields.
7. `select` — the single `Selector` sorts candidates by score and optionally truncates to a size limit.
8. `hydrate_post_selection` — post-selection `Hydrator`s run in parallel on the selected set only.
9. `filter_post_selection` — post-selection `Filter`s run sequentially on the already-selected set.
10. Final truncation to `result_size()` and `finalize()` callback.
11. `run_side_effects` — all `SideEffect`s are spawned onto Tokio in a background task and do **not** block the response.

The `PipelineResult` returned to the caller captures all three candidate sets: `retrieved_candidates` (post-hydration), `filtered_candidates` (everything that was removed), and `selected_candidates` (the final feed slice).

---

## Stage Composition

Every stage component implements a matching trait. Each trait provides:

- `enable(&query) -> bool` — opt out of running for a specific query; disabled components are recorded in the tracing span.
- `name() -> &'static str` — derived automatically from the Rust type name via `util::short_type_name`.
- Stats macros (`#[xai_stats_macro::receive_stats]`) that record latency and size histograms automatically.

### Query Hydrators vs. Candidate Hydrators

This is the most important conceptual distinction in the framework.

```
┌──────────────────────────────────────────────────────────────────────┐
│  QueryHydrator<Q>                Hydrator<Q, C>                      │
│  ─────────────────               ──────────────                      │
│  Input:  &Q (query)              Input:  &Q + &[C] (candidates)      │
│  Output: Q  (new query)          Output: Vec<Result<C, String>>      │
│  Merges: query fields            Merges: candidate fields            │
│  When:   before sourcing         When:   after sourcing              │
│                                                                      │
│  Examples:                       Examples:                           │
│  - Fetch user follow graph       - Fetch engagement counts per post  │
│  - Hydrate topic subscriptions   - Add language codes to candidates  │
│  - Load bloom filter history     - Compute mutual follow scores      │
│  - Resolve user IP               - Detect media (image/video/quote)  │
└──────────────────────────────────────────────────────────────────────┘
```

A `QueryHydrator` enriches the request context before any candidates exist — it populates things like the user's follow graph, topic interests, and served history that every downstream stage can read. A `Hydrator` enriches per-candidate fields after candidates have been retrieved from sources.

The second query hydrator stage (`DependentQueryHydrator`) exists for hydrators that depend on fields populated by the first stage — for example a hydrator that needs the already-resolved follow graph to compute a derived feature.

Both hydrator types follow the same run-then-merge pattern:

```
for each enabled hydrator:
    future = hydrator.hydrate(query_or_candidates)

join_all(futures)  ← all run in parallel

for each result:
    hydrator.update(&mut target, hydrated)  ← merge only owned fields
```

Parallel execution with selective field merging means hydrators are independent — each owns a slice of the query or candidate struct and never stomps on another hydrator's data.

### Sources

`Source<Q, C>` fetches raw candidates from an external system. All enabled sources run in parallel and their results are concatenated in declaration order.

```rust
pub trait Source<Q, C>: Any + Send + Sync {
    fn enable(&self, query: &Q) -> bool { true }
    async fn source(&self, query: &Q) -> Result<Vec<C>, String>;
    fn name(&self) -> &'static str { ... }
}
```

Sources read from the enriched query (post-hydration) and should not modify it. Errors are logged and that source's candidates are silently skipped; other sources continue unaffected.

### Candidate Hydrators

`Hydrator<Q, C>` enriches already-retrieved candidates with additional data fetched from external services (counts, labels, scores, metadata).

```rust
pub trait Hydrator<Q, C>: Any + Send + Sync {
    fn enable(&self, query: &Q) -> bool { true }
    async fn hydrate(&self, query: &Q, candidates: &[C]) -> Vec<Result<C, String>>;
    fn update(&self, candidate: &mut C, hydrated: C);
    fn name(&self) -> &'static str { ... }
}
```

Critical invariant: `hydrate` must return exactly as many elements as it received. If the length differs, the framework warns and treats every candidate as failed for that hydrator. Hydrators must never drop candidates — use a filter instead.

### Filters

`Filter<Q, C>` partitions candidates into a `kept` set and a `removed` set. Filters run sequentially; each filter sees only the candidates kept by the previous one.

```rust
pub trait Filter<Q, C>: Any + Send + Sync {
    fn enable(&self, query: &Q) -> bool { true }
    fn filter(&self, query: &Q, candidates: Vec<C>) -> FilterResult<C>;
    fn name(&self) -> &'static str { ... }
}

pub struct FilterResult<C> {
    pub kept: Vec<C>,
    pub removed: Vec<C>,
}
```

`FilterResult` keeps both sets so the pipeline can surface removed candidates in `PipelineResult::filtered_candidates` and in side effects (e.g. for logging why a post did not make the feed).

### Scorers

`Scorer<Q, C>` computes a numeric score for each candidate. Scorers run sequentially so a later scorer can read fields written by an earlier one.

```rust
pub trait Scorer<Q, C>: Send + Sync {
    fn enable(&self, query: &Q) -> bool { true }
    async fn score(&self, query: &Q, candidates: &[C]) -> Vec<Result<C, String>>;
    fn update(&self, candidate: &mut C, scored: C);
    fn name(&self) -> &'static str { ... }
}
```

Like hydrators, scorers must preserve the candidate count. Failed scorers leave the candidate's score field unchanged (default value).

### Selector

There is exactly one `Selector<Q, C>` per pipeline. It sorts candidates by score and optionally truncates to a caller-defined size, splitting the list into `selected` and `non_selected`.

```rust
pub trait Selector<Q, C>: Send + Sync {
    fn enable(&self, query: &Q) -> bool { true }
    fn score(&self, candidate: &C) -> f64;        // extract score for sorting
    fn size(&self) -> Option<usize> { None }       // optional truncation limit
    fn name(&self) -> &'static str { ... }
}
```

The default `select` implementation calls `sort` (descending by `score()`) then splits at `size()`. Override `select` directly for custom selection logic like reservoir sampling or interleaving.

### Post-Selection Hydrators and Filters

These two stages mirror the pre-selection hydration/filtering stages but run only on the selected subset. Common uses:

- Post-selection hydrators: fetch expensive data (full post text, media URLs) that would be wasteful to load for every candidate.
- Post-selection filters: apply brand-safety or quality checks that are too slow to run at scale but acceptable on the small selected set.

Removed candidates from post-selection filters are merged into `PipelineResult::filtered_candidates` alongside pre-selection removals.

### Side Effects

`SideEffect<Q, C>` runs work that must not delay the response — cache writes, impression logging, downstream fan-out, analytics events.

```rust
pub trait SideEffect<Q, C>: Send + Sync {
    fn enable(&self, query: Arc<Q>) -> bool { true }
    async fn side_effect(&self, input: Arc<SideEffectInput<Q, C>>) -> Result<(), String>;
    fn name(&self) -> &'static str { ... }
}

pub struct SideEffectInput<Q, C> {
    pub query: Arc<Q>,
    pub selected_candidates: Vec<C>,
    pub non_selected_candidates: Vec<C>,
}
```

All enabled side effects are collected into a single `tokio::spawn` call that runs after `PipelineResult` has been returned to the caller. Side effects receive both selected and non-selected candidates so they can log the full ranking decision, write suppression caches, or update bloom filters without holding up the response.

```
Response returned to caller
         │
         │ (pipeline already returned)
         ▼
  tokio::spawn ─────────────────────────────────────────────────────┐
       │                                                             │
       │  join_all([                                                 │
       │    impression_logger.run(input.clone()),   ← async         │
       │    served_cache_writer.run(input.clone()), ← async         │
       │    analytics_fan_out.run(input.clone()),   ← async         │
       │  ])                                                         │
       └─────────────────────────────────────────────────────────────┘
                   (errors silently dropped)
```

---

## CachedHydrator

`CachedHydrator<Q, C>` is a convenience blanket that adds transparent cache-aside logic to any `Hydrator`. Implementing `CachedHydrator` automatically satisfies `Hydrator` via the provided `impl`.

```
For each candidate:
    key = cache_key(candidate)
    ┌──────────────────────────────────────────────┐
    │  cache_store.get(&key)                       │
    │       hit  ──▶ hydrate_from_cache(value)     │
    │       miss ──▶ mark for batch client call    │
    └──────────────────────────────────────────────┘

hydrate_from_client(query, &missing_candidates)   ← one batched call

For each client result:
    cache_store.insert(key, cache_value(&hydrated))
    results[original_index] = hydrated

stat_cache(hits, misses)   ← reports to xai_stats_receiver
```

`CacheStore<K, V>` is a separate trait so you can plug in any backend (in-process `DashMap`, Redis, Memcached, etc.).

---

## Observability

Every stage is instrumented automatically via `tracing::instrument` and `xai_stats_macro::receive_stats`. The tracing spans record:

- `total_count` / `enabled_count` / `disabled` — which components were active.
- `input_count` / `kept_count` / `removed_count` / `filter_rate` — filter throughput.
- `candidate_count` — how many candidates sources produced.
- `selected_count` / `non_selected_count` — selector throughput.
- `latency_ms` — wall time for each stage.

Stats histograms (configured per macro attribute) cover latency buckets and size buckets and are reported to `xai_stats_receiver` via the global receiver. Cache-enabled hydrators additionally emit `cache_hit` and `cache_miss` counters keyed by hydrator name.

---

## Extension Examples

### Adding a new Source

```rust
use candidate_pipeline::{source::Source, candidate_pipeline::{PipelineQuery, PipelineCandidate}};

pub struct TopicsSource {
    client: Arc<TopicsServiceClient>,
}

#[async_trait]
impl Source<MyQuery, MyCandidate> for TopicsSource {
    // Disable for users with no topic subscriptions
    fn enable(&self, query: &MyQuery) -> bool {
        !query.topic_ids.is_empty()
    }

    async fn source(&self, query: &MyQuery) -> Result<Vec<MyCandidate>, String> {
        self.client
            .fetch_topic_candidates(&query.topic_ids)
            .await
            .map_err(|e| e.to_string())
    }
}
```

Register it in `CandidatePipeline::sources`:

```rust
fn sources(&self) -> &[Box<dyn Source<MyQuery, MyCandidate>>] {
    &self.sources  // vec containing Box::new(TopicsSource { ... })
}
```

### Adding a new Candidate Hydrator

```rust
pub struct EngagementCountHydrator {
    client: Arc<EngagementServiceClient>,
}

#[async_trait]
impl Hydrator<MyQuery, MyCandidate> for EngagementCountHydrator {
    async fn hydrate(
        &self,
        _query: &MyQuery,
        candidates: &[MyCandidate],
    ) -> Vec<Result<MyCandidate, String>> {
        let ids: Vec<u64> = candidates.iter().map(|c| c.id).collect();
        let counts = self.client.batch_fetch(&ids).await?;
        // Must return same length as input
        candidates
            .iter()
            .zip(counts)
            .map(|(c, count)| {
                let mut enriched = c.clone();
                enriched.like_count = count.likes;
                enriched.reply_count = count.replies;
                Ok(enriched)
            })
            .collect()
    }

    fn update(&self, candidate: &mut MyCandidate, hydrated: MyCandidate) {
        candidate.like_count = hydrated.like_count;
        candidate.reply_count = hydrated.reply_count;
    }
}
```

### Adding a CachedHydrator

```rust
pub struct LanguageHydrator {
    client: Arc<LanguageServiceClient>,
    cache: Arc<DashMapCacheStore<u64, String>>,
}

#[async_trait]
impl CachedHydrator<MyQuery, MyCandidate> for LanguageHydrator {
    type CacheKey = u64;
    type CacheValue = String;

    fn cache_store(&self) -> &dyn CacheStore<u64, String> { &*self.cache }
    fn cache_key(&self, candidate: &MyCandidate) -> u64 { candidate.id }
    fn cache_value(&self, hydrated: &MyCandidate) -> String { hydrated.language_code.clone() }
    fn hydrate_from_cache(&self, value: String) -> MyCandidate {
        MyCandidate { language_code: value, ..Default::default() }
    }

    async fn hydrate_from_client(
        &self,
        _query: &MyQuery,
        candidates: &[MyCandidate],
    ) -> Vec<Result<MyCandidate, String>> {
        let ids: Vec<u64> = candidates.iter().map(|c| c.id).collect();
        self.client.detect_languages(&ids).await.map_err(|e| e.to_string())
    }

    fn update(&self, candidate: &mut MyCandidate, hydrated: MyCandidate) {
        candidate.language_code = hydrated.language_code;
    }
}
```

### Adding a Filter

```rust
pub struct LanguageFilter {
    pub user_languages: HashSet<String>,
}

impl Filter<MyQuery, MyCandidate> for LanguageFilter {
    fn enable(&self, query: &MyQuery) -> bool {
        query.filter_by_language
    }

    fn filter(&self, query: &MyQuery, candidates: Vec<MyCandidate>) -> FilterResult<MyCandidate> {
        let (kept, removed) = candidates
            .into_iter()
            .partition(|c| self.user_languages.contains(&c.language_code));
        FilterResult { kept, removed }
    }
}
```

### Adding a Scorer

```rust
pub struct EngagementScorer {
    model: Arc<EngagementModel>,
}

#[async_trait]
impl Scorer<MyQuery, MyCandidate> for EngagementScorer {
    async fn score(
        &self,
        query: &MyQuery,
        candidates: &[MyCandidate],
    ) -> Vec<Result<MyCandidate, String>> {
        let features = extract_features(query, candidates);
        let scores = self.model.predict(&features).await;
        candidates
            .iter()
            .zip(scores)
            .map(|(c, score)| {
                let mut scored = c.clone();
                scored.engagement_score = score;
                Ok(scored)
            })
            .collect()
    }

    fn update(&self, candidate: &mut MyCandidate, scored: MyCandidate) {
        candidate.engagement_score = scored.engagement_score;
    }
}
```

### Adding a Side Effect

```rust
pub struct ImpressionLogger {
    client: Arc<LoggingClient>,
}

#[async_trait]
impl SideEffect<MyQuery, MyCandidate> for ImpressionLogger {
    async fn side_effect(
        &self,
        input: Arc<SideEffectInput<MyQuery, MyCandidate>>,
    ) -> Result<(), String> {
        let impressions: Vec<_> = input
            .selected_candidates
            .iter()
            .map(|c| ImpressionEvent { post_id: c.id, user_id: input.query.user_id })
            .collect();
        self.client
            .log_impressions(impressions)
            .await
            .map_err(|e| e.to_string())
    }
}
```

### Wiring everything together

```rust
pub struct MyPipeline {
    query_hydrators: Vec<Box<dyn QueryHydrator<MyQuery>>>,
    sources: Vec<Box<dyn Source<MyQuery, MyCandidate>>>,
    hydrators: Vec<Box<dyn Hydrator<MyQuery, MyCandidate>>>,
    filters: Vec<Box<dyn Filter<MyQuery, MyCandidate>>>,
    scorers: Vec<Box<dyn Scorer<MyQuery, MyCandidate>>>,
    selector: Box<dyn Selector<MyQuery, MyCandidate>>,
    side_effects: Arc<Vec<Box<dyn SideEffect<MyQuery, MyCandidate>>>>,
}

#[async_trait]
impl CandidatePipeline<MyQuery, MyCandidate> for MyPipeline {
    fn query_hydrators(&self) -> &[Box<dyn QueryHydrator<MyQuery>>] { &self.query_hydrators }
    fn sources(&self) -> &[Box<dyn Source<MyQuery, MyCandidate>>] { &self.sources }
    fn hydrators(&self) -> &[Box<dyn Hydrator<MyQuery, MyCandidate>>] { &self.hydrators }
    fn filters(&self) -> &[Box<dyn Filter<MyQuery, MyCandidate>>] { &self.filters }
    fn scorers(&self) -> &[Box<dyn Scorer<MyQuery, MyCandidate>>] { &self.scorers }
    fn selector(&self) -> &dyn Selector<MyQuery, MyCandidate> { &*self.selector }
    fn post_selection_hydrators(&self) -> &[Box<dyn Hydrator<MyQuery, MyCandidate>>] { &[] }
    fn post_selection_filters(&self) -> &[Box<dyn Filter<MyQuery, MyCandidate>>] { &[] }
    fn side_effects(&self) -> Arc<Vec<Box<dyn SideEffect<MyQuery, MyCandidate>>>> {
        self.side_effects.clone()
    }
    fn result_size(&self) -> usize { 200 }
}
```

Call it:

```rust
let result = pipeline.execute(query).await;
// result.selected_candidates — the ranked feed slice (≤ result_size)
// result.filtered_candidates — everything that was removed and why
// result.retrieved_candidates — all candidates before any filtering
// result.query — the fully hydrated query (Arc<MyQuery>)
```
