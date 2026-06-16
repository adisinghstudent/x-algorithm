# Candidate Pipeline: Architecture Guide

The `candidate-pipeline` crate is the generic framework that powers every recommendation pipeline in this repository. It defines a set of composable traits — `QueryHydrator`, `Source`, `Hydrator`, `Filter`, `Scorer`, `Selector`, and `SideEffect` — and a single `CandidatePipeline` trait that wires them together into a repeatable, observable execution model.

The Home Mixer uses this framework directly to build the For You feed.

## Table of Contents

- [Pipeline Execution Order](#pipeline-execution-order)
- [How Stages Compose](#how-stages-compose)
  - [Query Hydrators](#query-hydrators)
  - [Sources](#sources)
  - [Candidate Hydrators](#candidate-hydrators)
  - [Filters](#filters)
  - [Scorers](#scorers)
  - [Selector](#selector)
  - [Side Effects](#side-effects)
- [Query Hydrators vs. Candidate Hydrators](#query-hydrators-vs-candidate-hydrators)
- [Side Effects: Logging and Caching](#side-effects-logging-and-caching)
- [Extending the Pipeline](#extending-the-pipeline)
  - [Adding a new Source](#adding-a-new-source)
  - [Adding a new Candidate Hydrator](#adding-a-new-candidate-hydrator)
  - [Adding a new Filter](#adding-a-new-filter)
  - [Adding a new Scorer](#adding-a-new-scorer)
  - [Adding a new Side Effect](#adding-a-new-side-effect)
  - [Using CachedHydrator](#using-cachedhydrator)

---

## Pipeline Execution Order

Each call to `CandidatePipeline::execute` runs the following stages in sequence:

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                            CANDIDATE PIPELINE EXECUTION                         │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│   ┌──────────────────────────────────────────────────────────────────────────┐  │
│   │  STAGE 1: QUERY HYDRATION (parallel)                                     │  │
│   │  QueryHydrators run concurrently → merge results into query              │  │
│   └──────────────────────────────────────┬───────────────────────────────────┘  │
│                                          │                                      │
│   ┌──────────────────────────────────────▼───────────────────────────────────┐  │
│   │  STAGE 2: DEPENDENT QUERY HYDRATION (parallel)                           │  │
│   │  Sees fully-hydrated query from Stage 1 → merges additional fields       │  │
│   └──────────────────────────────────────┬───────────────────────────────────┘  │
│                                          │                                      │
│   ┌──────────────────────────────────────▼───────────────────────────────────┐  │
│   │  STAGE 3: CANDIDATE SOURCING (parallel)                                  │  │
│   │  All Sources run concurrently → results collected into one candidate Vec │  │
│   └──────────────────────────────────────┬───────────────────────────────────┘  │
│                                          │                                      │
│   ┌──────────────────────────────────────▼───────────────────────────────────┐  │
│   │  STAGE 4: CANDIDATE HYDRATION (parallel)                                 │  │
│   │  All Hydrators run concurrently → merge extra fields into candidates     │  │
│   └──────────────────────────────────────┬───────────────────────────────────┘  │
│                                          │                                      │
│   ┌──────────────────────────────────────▼───────────────────────────────────┐  │
│   │  STAGE 5: PRE-SCORING FILTER (sequential)                                │  │
│   │  Filters run in order → partition into (kept, removed)                   │  │
│   └──────────────────────────────────────┬───────────────────────────────────┘  │
│                                          │ (kept only)                          │
│   ┌──────────────────────────────────────▼───────────────────────────────────┐  │
│   │  STAGE 6: SCORING (sequential)                                           │  │
│   │  Scorers run in order → each merges score fields into candidates         │  │
│   └──────────────────────────────────────┬───────────────────────────────────┘  │
│                                          │                                      │
│   ┌──────────────────────────────────────▼───────────────────────────────────┐  │
│   │  STAGE 7: SELECTION                                                      │  │
│   │  Selector sorts by score, splits into (selected, non_selected)           │  │
│   └──────────────────────────────────────┬───────────────────────────────────┘  │
│                                          │ (selected only)                      │
│   ┌──────────────────────────────────────▼───────────────────────────────────┐  │
│   │  STAGE 8: POST-SELECTION HYDRATION (parallel)                            │  │
│   │  Hydrators run concurrently on selected candidates only                  │  │
│   └──────────────────────────────────────┬───────────────────────────────────┘  │
│                                          │                                      │
│   ┌──────────────────────────────────────▼───────────────────────────────────┐  │
│   │  STAGE 9: POST-SELECTION FILTER (sequential)                             │  │
│   │  Final visibility/dedup filters → result_size truncation                 │  │
│   └──────────────────────────────────────┬───────────────────────────────────┘  │
│                                          │                                      │
│   ┌──────────────────────────────────────▼───────────────────────────────────┐  │
│   │  STAGE 10: SIDE EFFECTS (parallel, non-blocking)                         │  │
│   │  Spawned on a background task → caching, logging, impression recording   │  │
│   └──────────────────────────────────────────────────────────────────────────┘  │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

The `execute` method is the single entry point defined on `CandidatePipeline`. It is generic over a query type `Q` and a candidate type `C`, both of which are defined by the concrete pipeline implementation (e.g. Home Mixer).

---

## How Stages Compose

### Query Hydrators

`QueryHydrator<Q>` enriches the query before any candidates are fetched. All registered query hydrators run **concurrently** via `join_all`. Each returns a partial copy of the query with its own fields populated, and the framework merges results back into the main query by calling `update` for each successful hydrator.

```
  Initial Query
       │
       ├──▶  FollowedTopicsHydrator  ──▶  Ok(Q with topics)  ──┐
       ├──▶  BloomFilterHydrator     ──▶  Ok(Q with bloom)   ──┤  merge via update()
       └──▶  UserFeaturesHydrator    ──▶  Ok(Q with features)──┘
                                                                │
                                                                ▼
                                                      Hydrated Query
```

If a hydrator returns `Err`, its `update` is skipped and the query retains whatever was there before — the pipeline does not fail.

There are two sub-stages: `query_hydrators` (Stage 1) and `dependent_query_hydrators` (Stage 2). Dependent hydrators run **after** Stage 1 completes, so they can read fields populated by the first pass. Both are internally parallel.

### Sources

`Source<Q, C>` fetches raw candidates from a data store. All enabled sources run **concurrently**, and their candidate lists are concatenated into a single `Vec<C>`.

```
  Hydrated Query
       │
       ├──▶  ThunderSource          ──▶  Vec<Candidate>  ──┐
       ├──▶  PhoenixRetrievalSource ──▶  Vec<Candidate>  ──┤  concat
       └──▶  AdsSource              ──▶  Vec<Candidate>  ──┘
                                                           │
                                                           ▼
                                               All Candidates (unsorted)
```

Order within the concatenated list is not guaranteed across sources. Sources that return `Err` contribute zero candidates without failing the request.

### Candidate Hydrators

`Hydrator<Q, C>` enriches candidates with additional fields (e.g. author info, media metadata, engagement counts). All enabled hydrators run **concurrently** against the full candidate list.

The contract is strict: the returned `Vec` must have the **same length and order** as the input. If lengths mismatch, the hydrator's results are discarded with a warning and its fields remain unpopulated — the candidate is kept.

```
  Vec<Candidate> (bare)
       │
       ├──▶  AuthorInfoHydrator       ──▶  Vec<Result<C>> (len = N)  ──┐
       ├──▶  EngagementCountHydrator  ──▶  Vec<Result<C>> (len = N)  ──┤  merge via update_all()
       └──▶  LanguageCodeHydrator     ──▶  Vec<Result<C>> (len = N)  ──┘
                                                                        │
                                                                        ▼
                                                        Vec<Candidate> (enriched)
```

`update_all` iterates pairs of (original, hydrated) and calls `update` only for `Ok` results. Failed individual results leave that candidate's field at its default value.

### Filters

`Filter<Q, C>` partitions candidates into kept and removed sets. Filters run **sequentially** in the order registered. Each filter receives only the candidates kept by all previous filters.

```
  Vec<Candidate> (enriched)
       │
       ▼
  DropDuplicatesFilter     ──── removed: [dup_1, dup_2]
       │ kept
       ▼
  AgeFilter                ──── removed: [old_3, old_7]
       │ kept
       ▼
  SelfpostFilter           ──── removed: [own_post_5]
       │ kept
       ▼
  MutedKeywordFilter       ──── removed: [muted_9]
       │ kept
       ▼
  Vec<Candidate> (filtered)          ← all removed lists merged together
```

The framework records `kept_count`, `removed_count`, `filter_rate`, and per-filter removal counts as tracing span fields and stats-receiver counters.

Post-selection filters run identically after Stage 8, but on the already-selected set. Removed candidates at this stage are merged into the combined `filtered_candidates` returned in `PipelineResult`.

### Scorers

`Scorer<Q, C>` annotates candidates with score fields. Scorers run **sequentially** so that each can build on fields set by previous scorers (e.g. `WeightedScorer` reads probabilities set by `PhoenixScorer`).

```
  Vec<Candidate> (filtered)
       │
       ▼
  PhoenixScorer      → sets p_like, p_reply, p_repost, ...
       │
       ▼
  WeightedScorer     → reads probabilities → sets final_score
       │
       ▼
  AuthorDiversityScorer → attenuates final_score for repeated authors
       │
       ▼
  Vec<Candidate> (scored)
```

Like hydrators, scorers must return a vector of the same length and order as the input. If lengths mismatch, the scorer's update is skipped with a warning.

### Selector

`Selector<Q, C>` sorts candidates by score and optionally truncates to a configured size. It returns a `SelectResult<C>` with two lists: `selected` (which continues through the pipeline) and `non_selected` (which flows into `SideEffectInput` for logging and cache writes).

The default `select` implementation calls `sort` (descending by `score(&candidate)`) then `split_off` at the configured `size()`. Pipelines can override `select` entirely for more complex logic.

### Side Effects

`SideEffect<Q, C>` runs **after** the final result is assembled. All enabled side effects run **concurrently** in a `tokio::spawn`ed background task, so the response is returned to the caller before side effects complete.

Side effects receive a `SideEffectInput<Q, C>` containing the hydrated query, the selected candidates, and the non-selected candidates. This makes them suitable for:

- Recording impressions (writing selected post IDs to a bloom filter)
- Caching the request context for future dependent hydrators
- Publishing pipeline metrics or A/B experiment logs
- Writing candidates to a replay log for offline analysis

---

## Query Hydrators vs. Candidate Hydrators

These two traits look similar but operate on different data and at different points in the pipeline.

```
┌──────────────────────────┬──────────────────────────────────────────────────────┐
│                          │                                                      │
│   QUERY HYDRATOR         │   CANDIDATE HYDRATOR                                 │
│   QueryHydrator<Q>       │   Hydrator<Q, C>                                     │
│                          │                                                      │
│   Operates on: Q         │   Operates on: Vec<C>                                │
│   Runs: before sourcing  │   Runs: after sourcing                               │
│   Purpose: populate user │   Purpose: enrich each candidate with extra fields   │
│   context the sources    │   (author info, media, engagement counts, etc.)      │
│   and later stages need  │                                                      │
│                          │                                                      │
│   Input:  &Q             │   Input:  &Q, &[C]                                   │
│   Output: Result<Q>      │   Output: Vec<Result<C>>  (same len as input)        │
│                          │                                                      │
│   Example: hydrate the   │   Example: for each candidate post_id, fetch the     │
│   user's following list, │   author's username, verification badge, and         │
│   bloom filter of seen   │   engagement count from an internal API              │
│   posts, topic follows   │                                                      │
└──────────────────────────┴──────────────────────────────────────────────────────┘
```

In practice: query hydrators establish **who the user is and what context they bring**; candidate hydrators establish **what each candidate post is**.

A third sub-variant is the **post-selection hydrator** (`post_selection_hydrators`). This is a `Hydrator<Q, C>` that runs only on the selected candidates (after Stage 7). Use it for expensive lookups you only want to perform on the final ranked set, not the full candidate pool.

---

## Side Effects: Logging and Caching

Side effects are the pipeline's write path. Because they run in a detached `tokio::spawn` task, they do not block the response and their failures do not surface to callers.

```
┌────────────────────────────────────────────────────────────────────────┐
│                         SIDE EFFECT EXECUTION                          │
├────────────────────────────────────────────────────────────────────────┤
│                                                                        │
│   PipelineResult returned ──────────────────────────────▶ Caller      │
│          (immediately)                                                 │
│                                                                        │
│   tokio::spawn ─────────────────────────────────────────────────────┐ │
│                                                                     │ │
│   Arc<SideEffectInput> {                                            │ │
│       query:                  Arc<Q>     (full hydrated query)      │ │
│       selected_candidates:    Vec<C>     (what was served)          │ │
│       non_selected_candidates: Vec<C>   (what was dropped)         │ │
│   }                                                                 │ │
│          │                                                          │ │
│          ├──▶  ImpressionLoggerSideEffect   (write served IDs)      │ │
│          ├──▶  ServedHistoryCacheSideEffect (write to Redis/Memcache)│ │
│          └──▶  ExperimentLogSideEffect      (emit A/B log event)    │ │
│                                                                     │ │
│   (all run concurrently via join_all)                               │ │
│   └─────────────────────────────────────────────────────────────────┘ │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

Key facts:
- All three candidate lists in `SideEffectInput` are cloned from the final pipeline state before the task is spawned.
- `enable(query: Arc<Q>)` on `SideEffect` takes an `Arc<Q>` (not a reference) so the check can itself be cheap without cloning.
- `side_effect()` returns `Result<(), String>`. Errors are surfaced only through the stats-receiver macro; the pipeline ignores them.
- Because side effects see `non_selected_candidates`, they can record what was considered but not served — useful for training data collection.

---

## Extending the Pipeline

All examples assume a concrete pipeline type `HomeMixerPipeline` with query type `HomeMixerQuery` and candidate type `HomeMixerCandidate`.

### Adding a new Source

```rust
use candidate_pipeline::source::Source;
use candidate_pipeline::candidate_pipeline::{PipelineQuery, PipelineCandidate};
use tonic::async_trait;

pub struct WhoToFollowSource {
    client: Arc<WhoToFollowClient>,
}

#[async_trait]
impl Source<HomeMixerQuery, HomeMixerCandidate> for WhoToFollowSource {
    // Override enable() to gate on a feature switch:
    fn enable(&self, query: &HomeMixerQuery) -> bool {
        query.params().get_bool("enable_who_to_follow").unwrap_or(false)
    }

    async fn source(
        &self,
        query: &HomeMixerQuery,
    ) -> Result<Vec<HomeMixerCandidate>, String> {
        self.client
            .fetch(query.viewer_id)
            .await
            .map(|users| users.into_iter().map(HomeMixerCandidate::from_user).collect())
            .map_err(|e| e.to_string())
    }
}
```

Then register it in your pipeline's `sources()` method:

```rust
fn sources(&self) -> &[Box<dyn Source<HomeMixerQuery, HomeMixerCandidate>>] {
    &self.sources  // includes WhoToFollowSource in the Vec
}
```

### Adding a new Candidate Hydrator

```rust
use candidate_pipeline::hydrator::Hydrator;
use tonic::async_trait;

pub struct MutualFollowScoreHydrator {
    client: Arc<GraphClient>,
}

#[async_trait]
impl Hydrator<HomeMixerQuery, HomeMixerCandidate> for MutualFollowScoreHydrator {
    // IMPORTANT: returned Vec must be the same length and order as `candidates`
    async fn hydrate(
        &self,
        query: &HomeMixerQuery,
        candidates: &[HomeMixerCandidate],
    ) -> Vec<Result<HomeMixerCandidate, String>> {
        let author_ids: Vec<u64> = candidates.iter().map(|c| c.author_id).collect();
        let scores = self.client.mutual_follow_scores(query.viewer_id, &author_ids).await;
        candidates.iter().zip(scores).map(|(c, score)| {
            let mut enriched = c.clone();
            enriched.mutual_follow_score = score.unwrap_or(0.0);
            Ok(enriched)
        }).collect()
    }

    // Only copy the field(s) this hydrator owns
    fn update(&self, candidate: &mut HomeMixerCandidate, hydrated: HomeMixerCandidate) {
        candidate.mutual_follow_score = hydrated.mutual_follow_score;
    }
}
```

### Adding a new Filter

```rust
use candidate_pipeline::filter::{Filter, FilterResult};

pub struct LanguageFilter;

impl Filter<HomeMixerQuery, HomeMixerCandidate> for LanguageFilter {
    fn filter(
        &self,
        query: &HomeMixerQuery,
        candidates: Vec<HomeMixerCandidate>,
    ) -> FilterResult<HomeMixerCandidate> {
        let (kept, removed) = candidates
            .into_iter()
            .partition(|c| c.language_code == query.preferred_language);
        FilterResult { kept, removed }
    }
}
```

### Adding a new Scorer

```rust
use candidate_pipeline::scorer::Scorer;
use tonic::async_trait;

pub struct RecencyScorer;

#[async_trait]
impl Scorer<HomeMixerQuery, HomeMixerCandidate> for RecencyScorer {
    // IMPORTANT: returned Vec must be the same length and order as `candidates`
    async fn score(
        &self,
        _query: &HomeMixerQuery,
        candidates: &[HomeMixerCandidate],
    ) -> Vec<Result<HomeMixerCandidate, String>> {
        candidates.iter().map(|c| {
            let mut scored = c.clone();
            // Boost newer posts by multiplying the existing score
            let age_hours = c.age_seconds as f64 / 3600.0;
            let recency_factor = (-age_hours / 24.0_f64).exp();  // decays over 24h
            scored.final_score *= recency_factor;
            Ok(scored)
        }).collect()
    }

    fn update(&self, candidate: &mut HomeMixerCandidate, scored: HomeMixerCandidate) {
        candidate.final_score = scored.final_score;
    }
}
```

### Adding a new Side Effect

```rust
use candidate_pipeline::side_effect::{SideEffect, SideEffectInput};
use tonic::async_trait;
use std::sync::Arc;

pub struct ImpressionLoggerSideEffect {
    logger: Arc<KafkaLogger>,
}

#[async_trait]
impl SideEffect<HomeMixerQuery, HomeMixerCandidate> for ImpressionLoggerSideEffect {
    async fn side_effect(
        &self,
        input: Arc<SideEffectInput<HomeMixerQuery, HomeMixerCandidate>>,
    ) -> Result<(), String> {
        let post_ids: Vec<u64> = input
            .selected_candidates
            .iter()
            .map(|c| c.post_id)
            .collect();
        self.logger
            .log_impressions(input.query.viewer_id, &post_ids)
            .await
            .map_err(|e| e.to_string())
    }
}
```

### Using CachedHydrator

For hydrators that benefit from a local cache (e.g. author profile data that rarely changes), implement `CachedHydrator` instead of `Hydrator`. The framework provides the `Hydrator` blanket impl automatically.

```rust
use candidate_pipeline::hydrator::{CachedHydrator, CacheStore};
use tonic::async_trait;

pub struct AuthorInfoHydrator {
    client: Arc<AuthorClient>,
    cache: Arc<dyn CacheStore<u64, AuthorInfo>>,
}

#[async_trait]
impl CachedHydrator<HomeMixerQuery, HomeMixerCandidate> for AuthorInfoHydrator {
    type CacheKey = u64;       // author_id
    type CacheValue = AuthorInfo;

    fn cache_store(&self) -> &dyn CacheStore<u64, AuthorInfo> {
        self.cache.as_ref()
    }

    fn cache_key(&self, candidate: &HomeMixerCandidate) -> u64 {
        candidate.author_id
    }

    fn cache_value(&self, hydrated: &HomeMixerCandidate) -> AuthorInfo {
        AuthorInfo {
            username: hydrated.author_username.clone(),
            verified: hydrated.author_verified,
        }
    }

    fn hydrate_from_cache(&self, value: AuthorInfo) -> HomeMixerCandidate {
        let mut c = HomeMixerCandidate::default();
        c.author_username = value.username;
        c.author_verified = value.verified;
        c
    }

    async fn hydrate_from_client(
        &self,
        _query: &HomeMixerQuery,
        candidates: &[HomeMixerCandidate],
    ) -> Vec<Result<HomeMixerCandidate, String>> {
        let ids: Vec<u64> = candidates.iter().map(|c| c.author_id).collect();
        let results = self.client.batch_fetch(&ids).await;
        candidates.iter().zip(results).map(|(c, r)| {
            r.map(|info| {
                let mut enriched = c.clone();
                enriched.author_username = info.username;
                enriched.author_verified = info.verified;
                enriched
            }).map_err(|e| e.to_string())
        }).collect()
    }

    fn update(&self, candidate: &mut HomeMixerCandidate, hydrated: HomeMixerCandidate) {
        candidate.author_username = hydrated.author_username.clone();
        candidate.author_verified = hydrated.author_verified;
    }
}
```

The `CachedHydrator` blanket impl checks the cache for each candidate's key first. Cache misses are batched and sent to `hydrate_from_client`, and successful results are written back to the cache automatically before `update` is called.

---

## Observability

Every stage is instrumented automatically. The `run` methods on each trait are annotated with:

- `#[tracing::instrument]` — creates a named span with structured fields (`name`, `input_count`, `kept_count`, `removed_count`, `filter_rate`, etc.)
- `#[xai_stats_macro::receive_stats]` — records latency and size histograms to the global stats receiver

No manual instrumentation is needed in implementations. Just implement the core method (`source`, `hydrate`, `filter`, `score`, `side_effect`) and the framework handles the rest.

Filter stages additionally emit per-filter removal counts in the `log_filters` call, making it easy to identify which filter is responsible for large drops in candidate volume.
