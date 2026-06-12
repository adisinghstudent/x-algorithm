# Candidate Pipeline — Architecture Guide

This document explains how the `candidate-pipeline` crate is structured, how each stage composes, and how to extend it with new components.

---

## Overview

The candidate pipeline is a **generic, staged recommendation pipeline** written in Rust. It is parameterised over two types:

- `Q` — a **query** type that carries user context (feature switches, decider, any enriched fields added by hydrators).
- `C` — a **candidate** type representing an item (post, ad, user suggestion, etc.) that flows through the pipeline.

A single pipeline run takes one query, fetches a pool of candidates, enriches and scores them, selects the best ones, and then asynchronously records results via side effects — all without the caller knowing which specific sources, filters, or scorers are wired in.

---

## Pipeline Execution Order

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                          CANDIDATE PIPELINE EXECUTION                            │
├──────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│   ┌──────────────────────────────────────────────┐                               │
│   │  STAGE 1: Query Hydration (parallel)         │                               │
│   │  QueryHydrators run concurrently, each       │                               │
│   │  populates a disjoint slice of Q             │                               │
│   └──────────────────────┬───────────────────────┘                               │
│                          │                                                        │
│   ┌──────────────────────▼───────────────────────┐                               │
│   │  STAGE 2: Dependent Query Hydration          │                               │
│   │  (parallel) Runs after stage 1 completes;   │                               │
│   │  can read fields written by stage 1          │                               │
│   └──────────────────────┬───────────────────────┘                               │
│                          │                                                        │
│   ┌──────────────────────▼───────────────────────┐                               │
│   │  STAGE 3: Candidate Fetch (parallel)         │                               │
│   │  All Sources run concurrently; results       │                               │
│   │  are concatenated into a flat Vec<C>         │                               │
│   └──────────────────────┬───────────────────────┘                               │
│                          │                                                        │
│   ┌──────────────────────▼───────────────────────┐                               │
│   │  STAGE 4: Candidate Hydration (parallel)     │                               │
│   │  All Hydrators run concurrently, each        │                               │
│   │  populates a disjoint slice of C fields      │                               │
│   └──────────────────────┬───────────────────────┘                               │
│                          │                                                        │
│   ┌──────────────────────▼───────────────────────┐                               │
│   │  STAGE 5: Filtering (sequential)             │                               │
│   │  Filters run one-by-one, each partitioning   │                               │
│   │  candidates into kept/removed sets           │                               │
│   └──────────────────────┬───────────────────────┘                               │
│                          │ kept                   │ removed → FilteredResult      │
│   ┌──────────────────────▼───────────────────────┐                               │
│   │  STAGE 6: Scoring (sequential)               │                               │
│   │  Scorers run one-by-one, each writing new    │                               │
│   │  fields onto every candidate                 │                               │
│   └──────────────────────┬───────────────────────┘                               │
│                          │                                                        │
│   ┌──────────────────────▼───────────────────────┐                               │
│   │  STAGE 7: Selection                          │                               │
│   │  Single Selector sorts by score and          │                               │
│   │  optionally truncates to a size limit        │                               │
│   └──────────────────────┬───────────────────────┘                               │
│                          │ selected               │ non_selected → tracked        │
│   ┌──────────────────────▼───────────────────────┐                               │
│   │  STAGE 8: Post-Selection Hydration           │                               │
│   │  (parallel) Same as stage 4, applied only    │                               │
│   │  to selected candidates                      │                               │
│   └──────────────────────┬───────────────────────┘                               │
│                          │                                                        │
│   ┌──────────────────────▼───────────────────────┐                               │
│   │  STAGE 9: Post-Selection Filtering           │                               │
│   │  (sequential) Applied only to selected;      │                               │
│   │  removed items join filtered_candidates      │                               │
│   └──────────────────────┬───────────────────────┘                               │
│                          │                                                        │
│   ┌──────────────────────▼───────────────────────┐                               │
│   │  STAGE 10: Truncation + Finalization         │                               │
│   │  result_size() caps the list; finalize()     │                               │
│   │  hook allows last-pass mutations             │                               │
│   └──────────────────────┬───────────────────────┘                               │
│                          │                                                        │
│   ┌──────────────────────▼───────────────────────┐                               │
│   │  STAGE 11: Side Effects (fire-and-forget)    │                               │
│   │  Spawned into a Tokio task; see both         │                               │
│   │  selected and non-selected candidates        │                               │
│   └──────────────────────────────────────────────┘                               │
│                                                                                  │
└──────────────────────────────────────────────────────────────────────────────────┘
```

The function that drives this is `CandidatePipeline::execute`, a default method on the trait that you do not override — only the component-list accessors.

---

## How Sources, Hydrators, Filters, and Scorers Compose

### Sources — parallel fan-out

All sources run **concurrently** via `join_all`. Their results are concatenated in declaration order. A source that returns an error is silently skipped; its candidates are simply absent. Each source receives the fully-hydrated query (`Q`).

```
Sources: [ThunderSource, PhoenixSource, AdsSource]
         │                  │               │
         └──────────────────┴───────────────┘
                       join_all
                            │
                      Vec<C> (flat)
```

A source implements a single method:

```rust
async fn source(&self, query: &Q) -> Result<Vec<C>, String>;
```

The `enable` hook lets a source opt out for a given query (e.g. disabled by a feature flag):

```rust
fn enable(&self, query: &Q) -> bool {
    query.params().feature_enabled("thunder_source")
}
```

### Hydrators — parallel enrichment

Candidate hydrators also run **concurrently**. Each hydrator:

1. Receives the full candidate list as a read-only slice.
2. Returns one `Result<C, String>` per candidate in the **same order**.
3. Merges only its own fields into the original via `update()`.

This design means hydrators are independent — `EngagementCountHydrator` and `LanguageCodeHydrator` can run in parallel without conflicting, because each writes to different fields.

```
Candidates ──────────────────────────────────────────┐
           │                  │               │       │
  EngagementHydrator  LanguageHydrator  MediaHydrator │
           │                  │               │       │
           └──────────────────┴───────────────┘       │
                        join_all                      │
                            │                         │
                     update_all() merges each         │
                     hydrator's fields back           │
                            ▼                         │
                   Enriched candidates ◄──────────────┘
```

The **length invariant** is strict: a hydrator that returns a different number of items than it received is skipped entirely (all candidates keep their original un-hydrated values), and a warning is emitted.

### Filters — sequential partition

Filters run **one at a time**, in declaration order. Each filter partitions the surviving candidates:

```
kept   →  passed to the next filter (and eventually to scoring)
removed → collected into filtered_candidates in PipelineResult
```

Because each filter receives only the kept set from the previous filter, the order matters: a cheap broad filter (e.g. language match) should be declared before an expensive one (e.g. toxicity check) so the expensive filter sees a smaller input.

```rust
fn filter(&self, query: &Q, candidates: Vec<C>) -> FilterResult<C>;
```

`FilterResult` is a plain struct with `kept: Vec<C>` and `removed: Vec<C>`.

### Scorers — sequential enrichment

Scorers run **one at a time** like filters, but instead of partitioning, each scorer enriches the full candidate list with a new score field. Declaring multiple scorers applies them in order; later scorers can read fields written by earlier ones.

The length invariant applies here too: if a scorer returns the wrong number of items it is skipped.

```rust
async fn score(&self, query: &Q, candidates: &[C]) -> Vec<Result<C, String>>;
fn update(&self, candidate: &mut C, scored: C);
```

### Selector — sort and truncate

There is exactly **one** selector per pipeline. Its job is to sort candidates by score and optionally truncate to a `size()` limit. Candidates that did not make the cut are passed to side effects as `non_selected_candidates` so they can be logged or fed into offline training pipelines.

```rust
fn score(&self, candidate: &C) -> f64;   // extract the ranking score
fn size(&self) -> Option<usize>;         // optional cap (None = no truncation)
```

The default `select()` implementation calls `sort()` then `split_off(size)`. You can override `select()` entirely for diversity-aware selection or interleaving logic.

---

## Query Hydrators vs. Candidate Hydrators

These two concepts share the word "hydrator" but operate on different objects.

### QueryHydrator

- Operates on `Q` — the **request context**.
- Runs before any candidates are fetched.
- Examples: look up the user's followed topics, load their bloom filter of served content, resolve their IP to a region code.
- Each `QueryHydrator` returns a new `Q` and an `update()` method that merges its fields into the live query.

```rust
pub trait QueryHydrator<Q>: Any + Send + Sync {
    async fn hydrate(&self, query: &Q) -> Result<Q, String>;
    fn update(&self, query: &mut Q, hydrated: Q);
}
```

There are two waves of query hydration:

- **`query_hydrators()`** — first wave, all run in parallel.
- **`dependent_query_hydrators()`** — second wave, also parallel, but runs after the first wave finishes so each hydrator here can read fields populated in wave one. This is useful when one feature depends on another (e.g. a "mutual-follow score" hydrator that needs the user's follow graph populated first).

### Hydrator (candidate hydrator)

- Operates on `C` — **individual candidates**.
- Runs after the source stage, once a candidate pool exists.
- Examples: fetch engagement counts, detect media type, score for brand safety, expand quote posts.
- Each hydrator reads the full candidate slice and writes back a disjoint set of fields.

```
                   QueryHydrator                 Hydrator
                   ─────────────                 ────────
  Target:          Q (query/context)             C (each candidate)
  When:            Before source fetch           After source fetch
  Waves:           2 (base + dependent)          2 (pre + post-selection)
  Parallelism:     All in parallel               All in parallel
  Mutation:        update(&mut Q, Q)             update(&mut C, C)
  Can drop items:  n/a (single query)            No — use a Filter instead
```

---

## How Side Effects Log and Cache

Side effects run **after** the pipeline result is assembled. They are fire-and-forget: they are spawned into a separate Tokio task and their success or failure does not affect what the caller receives.

```rust
pub struct SideEffectInput<Q, C> {
    pub query: Arc<Q>,
    pub selected_candidates: Vec<C>,
    pub non_selected_candidates: Vec<C>,
}
```

All side effects see both the selected set and the non-selected set (candidates that were filtered out or not selected by the selector). This makes them suitable for:

- **Logging** — emit per-candidate decision records to a logging sink (selected/filtered reason, scores, source).
- **Impression caching** — write served candidate IDs into the user's bloom filter so they are filtered from future requests.
- **Training data collection** — write (query, selected, non_selected) tuples to a training data store.
- **A/B experiment logging** — record which treatment the user was in and what was shown.

Side effects also support an `enable()` hook (takes an `Arc<Q>` rather than `&Q`, because the query is already wrapped in an Arc at this point) so you can conditionally skip expensive logging for certain user segments.

```rust
pub trait SideEffect<Q, C>: Send + Sync {
    fn enable(&self, query: Arc<Q>) -> bool { true }
    async fn side_effect(&self, input: Arc<SideEffectInput<Q, C>>) -> Result<(), String>;
}
```

The `CachedHydrator` trait provides a built-in two-level read pattern for expensive candidate enrichment. It handles the cache-check → batch-fetch-misses → populate-cache cycle automatically and emits `cache_hit` / `cache_miss` stats:

```
for each candidate:
    key = cache_key(candidate)
    if cache.get(key) → hit  →  hydrate_from_cache(value)
    else               → miss → collect for batch fetch

batch_call: hydrate_from_client(query, misses)

for each miss result:
    cache.insert(key, cache_value(hydrated))
    results[index] = hydrated
```

---

## Extending the Pipeline

### Adding a new Source

```rust
use candidate_pipeline::{Source, PipelineQuery, PipelineCandidate};

pub struct MySource {
    client: MyServiceClient,
}

#[async_trait]
impl Source<MyQuery, MyCandidate> for MySource {
    // optional — skip for certain queries
    fn enable(&self, query: &MyQuery) -> bool {
        query.params().feature_enabled("my_source")
    }

    async fn source(&self, query: &MyQuery) -> Result<Vec<MyCandidate>, String> {
        self.client
            .fetch(query.user_id())
            .await
            .map_err(|e| e.to_string())
    }
}
```

Register it in your `CandidatePipeline` impl:

```rust
fn sources(&self) -> &[Box<dyn Source<MyQuery, MyCandidate>>] {
    &self.sources
}
```

### Adding a new Hydrator

```rust
pub struct EngagementCountHydrator {
    client: EngagementClient,
}

#[async_trait]
impl Hydrator<MyQuery, MyCandidate> for EngagementCountHydrator {
    async fn hydrate(
        &self,
        _query: &MyQuery,
        candidates: &[MyCandidate],
    ) -> Vec<Result<MyCandidate, String>> {
        let ids: Vec<_> = candidates.iter().map(|c| c.id).collect();
        let counts = self.client.batch_fetch(&ids).await;
        // must return same length and same order as input
        candidates
            .iter()
            .zip(counts)
            .map(|(c, count)| {
                let mut enriched = c.clone();
                enriched.like_count = count.likes;
                Ok(enriched)
            })
            .collect()
    }

    fn update(&self, candidate: &mut MyCandidate, hydrated: MyCandidate) {
        // only copy the fields this hydrator owns
        candidate.like_count = hydrated.like_count;
    }
}
```

### Adding a new Filter

```rust
pub struct LanguageFilter;

impl Filter<MyQuery, MyCandidate> for LanguageFilter {
    fn filter(&self, query: &MyQuery, candidates: Vec<MyCandidate>) -> FilterResult<MyCandidate> {
        let (kept, removed) = candidates
            .into_iter()
            .partition(|c| c.language == query.preferred_language());
        FilterResult { kept, removed }
    }
}
```

### Adding a new Scorer

```rust
pub struct PhoenixScorer {
    model: PhoenixModel,
}

#[async_trait]
impl Scorer<MyQuery, MyCandidate> for PhoenixScorer {
    async fn score(
        &self,
        query: &MyQuery,
        candidates: &[MyCandidate],
    ) -> Vec<Result<MyCandidate, String>> {
        let scores = self.model.predict(query, candidates).await;
        candidates
            .iter()
            .zip(scores)
            .map(|(c, s)| {
                let mut scored = c.clone();
                scored.phoenix_score = s;
                Ok(scored)
            })
            .collect()
    }

    fn update(&self, candidate: &mut MyCandidate, scored: MyCandidate) {
        candidate.phoenix_score = scored.phoenix_score;
    }
}
```

### Adding a cached hydrator

```rust
pub struct ProfileHydrator {
    client: ProfileClient,
    cache: Arc<DashMapCache<UserId, ProfileData>>,
}

impl CachedHydrator<MyQuery, MyCandidate> for ProfileHydrator {
    type CacheKey = UserId;
    type CacheValue = ProfileData;

    fn cache_store(&self) -> &dyn CacheStore<UserId, ProfileData> {
        self.cache.as_ref()
    }
    fn cache_key(&self, candidate: &MyCandidate) -> UserId { candidate.author_id }
    fn cache_value(&self, hydrated: &MyCandidate) -> ProfileData { hydrated.profile.clone() }
    fn hydrate_from_cache(&self, value: ProfileData) -> MyCandidate {
        MyCandidate { profile: value, ..Default::default() }
    }
    async fn hydrate_from_client(
        &self,
        _query: &MyQuery,
        candidates: &[MyCandidate],
    ) -> Vec<Result<MyCandidate, String>> {
        // batch RPC for all cache-miss candidates
        let ids: Vec<_> = candidates.iter().map(|c| c.author_id).collect();
        self.client.batch_get_profiles(&ids).await
            .into_iter()
            .zip(candidates.iter())
            .map(|(profile, c)| {
                let mut enriched = c.clone();
                enriched.profile = profile;
                Ok(enriched)
            })
            .collect()
    }
    fn update(&self, candidate: &mut MyCandidate, hydrated: MyCandidate) {
        candidate.profile = hydrated.profile;
    }
}
// No Hydrator impl needed — the blanket impl covers it automatically.
```

### Adding a Side Effect

```rust
pub struct ImpressionLogger {
    sink: Arc<LogSink>,
}

#[async_trait]
impl SideEffect<MyQuery, MyCandidate> for ImpressionLogger {
    async fn side_effect(
        &self,
        input: Arc<SideEffectInput<MyQuery, MyCandidate>>,
    ) -> Result<(), String> {
        let records: Vec<_> = input
            .selected_candidates
            .iter()
            .map(|c| ImpressionRecord {
                user_id: input.query.user_id(),
                candidate_id: c.id,
                score: c.phoenix_score,
            })
            .collect();
        self.sink.write_batch(records).await.map_err(|e| e.to_string())
    }
}
```

### Wiring it all together

```rust
pub struct MyPipeline {
    sources: Vec<Box<dyn Source<MyQuery, MyCandidate>>>,
    hydrators: Vec<Box<dyn Hydrator<MyQuery, MyCandidate>>>,
    filters: Vec<Box<dyn Filter<MyQuery, MyCandidate>>>,
    scorers: Vec<Box<dyn Scorer<MyQuery, MyCandidate>>>,
    selector: Box<dyn Selector<MyQuery, MyCandidate>>,
    side_effects: Arc<Vec<Box<dyn SideEffect<MyQuery, MyCandidate>>>>,
}

impl CandidatePipeline<MyQuery, MyCandidate> for MyPipeline {
    fn query_hydrators(&self) -> &[Box<dyn QueryHydrator<MyQuery>>] { &[] }
    fn sources(&self) -> &[Box<dyn Source<MyQuery, MyCandidate>>] { &self.sources }
    fn hydrators(&self) -> &[Box<dyn Hydrator<MyQuery, MyCandidate>>] { &self.hydrators }
    fn post_selection_hydrators(&self) -> &[Box<dyn Hydrator<MyQuery, MyCandidate>>] { &[] }
    fn filters(&self) -> &[Box<dyn Filter<MyQuery, MyCandidate>>] { &self.filters }
    fn post_selection_filters(&self) -> &[Box<dyn Filter<MyQuery, MyCandidate>>] { &[] }
    fn scorers(&self) -> &[Box<dyn Scorer<MyQuery, MyCandidate>>] { &self.scorers }
    fn selector(&self) -> &dyn Selector<MyQuery, MyCandidate> { self.selector.as_ref() }
    fn side_effects(&self) -> Arc<Vec<Box<dyn SideEffect<MyQuery, MyCandidate>>>> {
        self.side_effects.clone()
    }
    fn result_size(&self) -> usize { 100 }
}

// Call it:
let result = my_pipeline.execute(query).await;
// result.selected_candidates → ranked list ready to return to the client
// result.filtered_candidates → items that were removed (for logging / analysis)
// result.retrieved_candidates → full hydrated pool before filtering
```

---

## Observability

Every stage emits:

- **Tracing spans** — each stage has a `#[tracing::instrument]` span recording `total_count`, `enabled_count`, disabled component names, `latency_ms`, `input_count`, `kept_count`, `removed_count`, `filter_rate`, `candidate_count`, and `selected_count` as structured fields.
- **Stats counters/histograms** — via `xai_stats_receiver`: result size histograms, empty result counters, hydrator cache hit/miss counters, and filter kept/removed counters. Metric names are derived from the component's `name()` method, which defaults to the short Rust type name.

To check which components are active in a running pipeline, call `pipeline.components()`. It returns a `Vec<PipelineComponents>` listing every registered component grouped by stage, which is useful for startup logging or admin endpoints.

```
Pipeline: MyFeedPipeline
  QueryHydrator:           [FollowedTopicsHydrator, BloomFilterHydrator]
  DependentQueryHydrator:  [MutualFollowHydrator]
  Source:                  [ThunderSource, PhoenixSource]
  Hydrator:                [EngagementCountHydrator, LanguageCodeHydrator, MediaHydrator]
  Filter:                  [LanguageFilter, BlocklistFilter]
  Scorer:                  [PhoenixScorer]
  Selector:                [ScoreSelector]
  PostSelectionHydrator:   []
  PostSelectionFilter:     []
  SideEffect:              [ImpressionLogger, TrainingDataWriter]
```
