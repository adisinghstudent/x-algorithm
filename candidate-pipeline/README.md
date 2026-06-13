# Candidate Pipeline — Architecture Guide

This document explains the design and extension points of the `candidate-pipeline` crate, which provides a generic, composable recommendation pipeline used throughout the X For You Feed system (home mixer, scored-posts service, and future pipelines).

---

## Table of Contents

- [Overview](#overview)
- [Pipeline Execution Order](#pipeline-execution-order)
- [Component Composition](#component-composition)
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
- [Side Effects: Logging and Caching](#side-effects-logging-and-caching)
- [Extension Examples](#extension-examples)
  - [Adding a new Source](#adding-a-new-source)
  - [Adding a new Candidate Hydrator with caching](#adding-a-new-candidate-hydrator-with-caching)
  - [Adding a new Filter](#adding-a-new-filter)
  - [Adding a new Scorer](#adding-a-new-scorer)
  - [Adding a new Side Effect (cache write)](#adding-a-new-side-effect-cache-write)

---

## Overview

The `candidate-pipeline` crate defines a staged, trait-based pipeline that:

1. Enriches a **query** object with contextual data (query hydration)
2. Fetches raw **candidates** from one or more sources
3. Enriches candidates with additional data (candidate hydration)
4. Removes ineligible candidates (filtering)
5. Scores remaining candidates
6. Selects and ranks the top-N candidates
7. Optionally hydrates and re-filters the selected set (post-selection)
8. Fires side effects (cache writes, logging, experiment recording) asynchronously without blocking the response

Every stage is controlled by an `enable(&query) -> bool` gate so individual components can be toggled by feature flags or decider experiments at runtime.

---

## Pipeline Execution Order

```
┌────────────────────────────────────────────────────────────────────────────┐
│                         CANDIDATE PIPELINE                                 │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│  ┌──────────────────────┐                                                  │
│  │  1. Query Hydrators  │  ← run in PARALLEL, merge into query             │
│  └──────────┬───────────┘                                                  │
│             │                                                              │
│  ┌──────────▼───────────────────────┐                                      │
│  │  2. Dependent Query Hydrators    │  ← run in PARALLEL after stage 1    │
│  └──────────┬───────────────────────┘                                      │
│             │                                                              │
│  ┌──────────▼───────────┐                                                  │
│  │  3. Sources          │  ← run in PARALLEL, results merged               │
│  └──────────┬───────────┘                                                  │
│             │                                                              │
│  ┌──────────▼───────────┐                                                  │
│  │  4. Hydrators        │  ← run in PARALLEL, merge into candidates        │
│  └──────────┬───────────┘                                                  │
│             │                                                              │
│  ┌──────────▼───────────┐                                                  │
│  │  5. Filters          │  ← run SEQUENTIALLY, partition kept/removed      │
│  └──────────┬───────────┘                                                  │
│             │                                                              │
│  ┌──────────▼───────────┐                                                  │
│  │  6. Scorers          │  ← run SEQUENTIALLY, merge scores into           │
│  │                      │    candidates                                    │
│  └──────────┬───────────┘                                                  │
│             │                                                              │
│  ┌──────────▼───────────┐                                                  │
│  │  7. Selector         │  ← sort by score, split selected/non-selected    │
│  └──────────┬───────────┘                                                  │
│             │                                                              │
│  ┌──────────▼────────────────────────────┐                                 │
│  │  8. Post-Selection Hydrators          │  ← PARALLEL on selected set     │
│  └──────────┬──────────────────────────── ┘                                │
│             │                                                              │
│  ┌──────────▼────────────────────────────┐                                 │
│  │  9. Post-Selection Filters            │  ← SEQUENTIAL on selected set   │
│  └──────────┬──────────────────────────── ┘                                │
│             │                                                              │
│  ┌──────────▼───────────┐                                                  │
│  │  10. Truncate to     │  ← result_size() cap                             │
│  │      result_size     │                                                  │
│  └──────────┬───────────┘                                                  │
│             │                                                              │
│  ┌──────────▼───────────┐                                                  │
│  │  11. finalize()      │  ← optional hook for final mutation              │
│  └──────────┬───────────┘                                                  │
│             │                                                              │
│  ┌──────────▼───────────┐                                                  │
│  │  12. Side Effects    │  ← spawned on BACKGROUND task, non-blocking      │
│  └──────────────────────┘                                                  │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
```

The `execute()` method on `CandidatePipeline` runs all twelve steps and returns a `PipelineResult<Q, C>` containing:

- `retrieved_candidates` — all candidates after hydration (before filtering)
- `filtered_candidates` — all candidates removed by any filter (both main and post-selection)
- `selected_candidates` — the final ranked output, capped at `result_size()`
- `query` — the fully hydrated query wrapped in `Arc<Q>`

---

## Component Composition

### Query Hydrators

```
QueryHydrator<Q>
    fn enable(&self, query: &Q) -> bool       ← runtime gate
    async fn hydrate(&self, query: &Q) -> Result<Q, String>
    fn update(&self, query: &mut Q, hydrated: Q)
```

Query hydrators fetch data needed to enrich the query before any candidates are retrieved. All enabled query hydrators run **in parallel** via `join_all`. Their results are merged back into the query one at a time using `update()`, which is expected to copy only the fields each hydrator owns.

If a query hydrator errors, its result is silently dropped and the query retains the previous value for that field. There is no retry.

**Use query hydrators for**: user feature lookups, feature-switch parameter hydration, followed-topic graphs, mutual-follow graphs, served-history bloom filters, IP-based geo signals.

---

### Dependent Query Hydrators

```
QueryHydrator<Q>   (same trait, declared via dependent_query_hydrators())
```

Declared via the `dependent_query_hydrators()` method on `CandidatePipeline`. These are identical in shape to query hydrators but run **after** the first round of query hydration has completed. This lets a hydrator depend on a field that another query hydrator populates.

**Use dependent query hydrators for**: features that need the output of an earlier lookup — for example, a social-graph hydrator that requires the user's account ID which was looked up in stage 1.

---

### Sources

```
Source<Q, C>
    fn enable(&self, query: &Q) -> bool
    async fn source(&self, query: &Q) -> Result<Vec<C>, String>
```

Sources produce the initial pool of candidates from external systems (Thunder/Kafka, Phoenix retrieval, ads inventory, who-to-follow service, etc.). All enabled sources run **in parallel** and their outputs are concatenated into a single `Vec<C>`.

Errors from a source are logged and that source's slice is simply empty — the pipeline continues with candidates from the remaining sources.

---

### Candidate Hydrators

```
Hydrator<Q, C>
    fn enable(&self, query: &Q) -> bool
    async fn hydrate(&self, query: &Q, candidates: &[C]) -> Vec<Result<C, String>>
    fn update(&self, candidate: &mut C, hydrated: C)
```

Candidate hydrators enrich candidates with additional fields (engagement counts, brand-safety signals, language codes, media type, mutual-follow scores, etc.). All enabled hydrators run **in parallel**. Each hydrator receives the full candidate slice and must return a `Vec<Result<C, String>>` of **identical length and order** — dropping candidates is not permitted here; use a filter stage instead.

After all hydrator futures settle, each hydrator's `update()` is called for every successfully hydrated candidate to copy only that hydrator's fields back onto the shared candidate.

**`CachedHydrator<Q, C>`** is a blanket extension of `Hydrator` that adds transparent read-through caching:

```
CachedHydrator<Q, C>
    type CacheKey: Eq + Hash + Send + Sync + 'static
    type CacheValue: Clone + Send + Sync + 'static

    fn cache_store(&self) -> &dyn CacheStore<CacheKey, CacheValue>
    fn cache_key(&self, candidate: &C) -> CacheKey
    fn cache_value(&self, hydrated: &C) -> CacheValue
    fn hydrate_from_cache(&self, value: CacheValue) -> C
    async fn hydrate_from_client(&self, query: &Q, candidates: &[C]) -> Vec<Result<C, String>>
    fn update(&self, candidate: &mut C, hydrated: C)
```

Any type implementing `CachedHydrator` automatically implements `Hydrator` via a blanket impl. The blanket impl:
1. Checks the cache for every candidate using `cache_key()`
2. Batches cache-miss candidates to `hydrate_from_client()`
3. Writes client results back to the cache using `cache_value()`
4. Reports hit/miss counts to stats

---

### Filters

```
Filter<Q, C>
    fn enable(&self, query: &Q) -> bool
    fn filter(&self, query: &Q, candidates: Vec<C>) -> FilterResult<C>

FilterResult<C> { kept: Vec<C>, removed: Vec<C> }
```

Filters run **sequentially** in order of declaration. Each filter partitions the current candidate list into kept and removed sets. The pipeline threads the `kept` set through to the next filter; all `removed` candidates accumulate across filters and end up in `PipelineResult::filtered_candidates`.

Per-filter kept/removed counts and the overall filter rate are recorded on the tracing span and reported to stats.

**Use filters for**: spam removal, content-policy enforcement, duplicate deduplication, seen-content suppression, language mismatch removal.

---

### Scorers

```
Scorer<Q, C>
    fn enable(&self, query: &Q) -> bool
    async fn score(&self, query: &Q, candidates: &[C]) -> Vec<Result<C, String>>
    fn update(&self, candidate: &mut C, scored: C)
```

Scorers compute ranking signals and write them back onto the candidates. Like hydrators they must preserve length and order. Unlike hydrators, scorers run **sequentially** — each scorer sees candidates with the previous scorer's fields already applied, so later scorers can build on earlier scores.

**Use scorers for**: calling Phoenix to predict engagement probabilities, computing combined weighted scores, applying diversity penalties.

---

### Selector

```
Selector<Q, C>
    fn enable(&self, query: &Q) -> bool
    fn score(&self, candidate: &C) -> f64          ← extract the ranking key
    fn sort(&self, candidates: Vec<C>) -> Vec<C>   ← sort descending by score()
    fn size(&self) -> Option<usize>                ← optional pre-truncation cap
    fn select(&self, query: &Q, candidates: Vec<C>) -> SelectResult<C>

SelectResult<C> { selected: Vec<C>, non_selected: Vec<C> }
```

There is exactly **one** selector per pipeline. It sorts candidates by score and optionally truncates to a pre-result-size cap, placing surplus items in `non_selected`. The pipeline then applies post-selection hydrators and filters to the selected set, and finally truncates to `result_size()`.

The default `select()` implementation delegates to `sort()` and `size()`; implementors usually only need to provide `score()`.

---

### Post-Selection Hydrators and Filters

These are declared via `post_selection_hydrators()` and `post_selection_filters()` and behave identically to their pre-selection counterparts but operate **only on the selected set** after the selector has run. This is useful for hydrating expensive fields (e.g., full media URLs) only for the final set rather than all candidates.

---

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

Side effects receive the **complete** picture: the hydrated query, the final selected candidates, and all non-selected candidates (those filtered out plus those not chosen by the selector). They run in parallel on a background Tokio task (`tokio::spawn`) so they never add latency to the response path.

**Use side effects for**: writing candidate scores to a cache for Thunder to read, logging impressions to an analytics sink, updating the served-history bloom filter, recording experiment exposure events.

---

## Query Hydrators vs. Candidate Hydrators

These two traits share a similar shape but serve distinct purposes:

```
                  ┌────────────────────────────────────────────────┐
                  │        QueryHydrator<Q>                        │
                  │                                                │
                  │  Input:   &Q  (current query state)            │
                  │  Output:  Q   (new query with added fields)    │
                  │  Merges:  fn update(&self, query: &mut Q, Q)   │
                  │  Runs:    BEFORE source fetching               │
                  │  Purpose: populate query context so sources    │
                  │           can make use of it                   │
                  └────────────────────────────────────────────────┘

                  ┌────────────────────────────────────────────────┐
                  │        Hydrator<Q, C>                          │
                  │                                                │
                  │  Input:   &Q + &[C]  (query + candidates)      │
                  │  Output:  Vec<Result<C, String>>               │
                  │  Merges:  fn update(&self, &mut C, C)          │
                  │  Runs:    AFTER source fetching                │
                  │  Purpose: enrich each candidate with signals   │
                  │           needed by filters and scorers        │
                  └────────────────────────────────────────────────┘
```

Key differences:

- `QueryHydrator` operates on the query object. Its `hydrate()` returns a whole new `Q` and `update()` selectively copies fields — which is why all query hydrators can run in parallel without data races.
- `Hydrator` (candidate hydrator) takes the query as read-only context and enriches candidates. The returned `Vec` must be the same length as the input.
- `QueryHydrator` has no `CachedHydrator` counterpart because queries are per-request and not worth caching; candidate data (post engagement counts, brand-safety verdicts, etc.) is worth caching because many requests share the same post IDs.

---

## Side Effects: Logging and Caching

Side effects are the pipeline's write path. They see all three data sets (query, selected candidates, non-selected candidates) via `SideEffectInput<Q, C>`. The selected/non-selected split is particularly important for two production uses:

**Impression logging**: record which candidates were shown (selected) and which were retrieved but not shown (non-selected) to train offline models.

**Score caching**: write Phoenix scores for selected candidates back to a shared Redis/Memcached layer so that Thunder can use them as a lightweight ranking signal for in-network candidates on the next request.

Because side effects run on a background task via `tokio::spawn`, any latency in external writes (network I/O to Redis, Kafka, etc.) has zero impact on the response time seen by the user.

The `enable()` gate on `SideEffect` receives an `Arc<Q>` (not `&Q`) because the query is also `Arc`-wrapped at this point and cloning the `Arc` is cheap. This lets side effects be toggled per-user-type or per-feature-flag exactly like other components.

---

## Extension Examples

### Adding a new Source

```rust
use candidate_pipeline::source::Source;
use candidate_pipeline::candidate_pipeline::{PipelineQuery, PipelineCandidate};
use tonic::async_trait;

pub struct AdsSource {
    client: AdsClient,
}

#[async_trait]
impl Source<ForYouQuery, Post> for AdsSource {
    // Only inject ads when the user's decider has the ads experiment active
    fn enable(&self, query: &ForYouQuery) -> bool {
        query.decider()
            .map(|d| d.is_enabled("ads_in_feed"))
            .unwrap_or(false)
    }

    async fn source(&self, query: &ForYouQuery) -> Result<Vec<Post>, String> {
        self.client
            .fetch_ads(query.user_id(), 50)
            .await
            .map_err(|e| e.to_string())
    }
}
```

Register it in your pipeline implementation:

```rust
fn sources(&self) -> &[Box<dyn Source<ForYouQuery, Post>>] {
    &self.sources   // Vec contains: ThunderSource, PhoenixSource, AdsSource
}
```

---

### Adding a new Candidate Hydrator with caching

```rust
use candidate_pipeline::hydrator::{CachedHydrator, CacheStore};
use tonic::async_trait;

pub struct EngagementCountHydrator {
    client: EngagementClient,
    cache: Arc<RedisCache<u64, EngagementCounts>>,
}

#[async_trait]
impl CachedHydrator<ForYouQuery, Post> for EngagementCountHydrator {
    type CacheKey = u64;          // post_id
    type CacheValue = EngagementCounts;

    fn cache_store(&self) -> &dyn CacheStore<u64, EngagementCounts> {
        self.cache.as_ref()
    }

    fn cache_key(&self, candidate: &Post) -> u64 {
        candidate.post_id
    }

    fn cache_value(&self, hydrated: &Post) -> EngagementCounts {
        hydrated.engagement_counts.clone()
    }

    fn hydrate_from_cache(&self, value: EngagementCounts) -> Post {
        Post { engagement_counts: value, ..Post::default() }
    }

    async fn hydrate_from_client(
        &self,
        _query: &ForYouQuery,
        candidates: &[Post],
    ) -> Vec<Result<Post, String>> {
        let ids: Vec<u64> = candidates.iter().map(|c| c.post_id).collect();
        let counts = self.client.batch_get(ids).await;
        counts.into_iter()
            .map(|c| c.map(|ec| Post { engagement_counts: ec, ..Post::default() })
                      .map_err(|e| e.to_string()))
            .collect()
    }

    fn update(&self, candidate: &mut Post, hydrated: Post) {
        candidate.engagement_counts = hydrated.engagement_counts;
    }
}
```

Because `CachedHydrator` has a blanket `impl Hydrator for T where T: CachedHydrator`, this type can be placed directly in `hydrators()` without any extra wrapping.

---

### Adding a new Filter

```rust
use candidate_pipeline::filter::{Filter, FilterResult};

pub struct LanguageFilter;

impl Filter<ForYouQuery, Post> for LanguageFilter {
    fn filter(&self, query: &ForYouQuery, candidates: Vec<Post>) -> FilterResult<Post> {
        let user_lang = query.primary_language();
        let (kept, removed) = candidates.into_iter().partition(|post| {
            post.language_code.is_none()
                || post.language_code.as_deref() == Some(user_lang)
        });
        FilterResult { kept, removed }
    }
}
```

Filters are synchronous and take ownership of the candidate `Vec` to avoid unnecessary cloning.

---

### Adding a new Scorer

```rust
use candidate_pipeline::scorer::Scorer;
use tonic::async_trait;

pub struct PhoenixScorer {
    client: PhoenixClient,
}

#[async_trait]
impl Scorer<ForYouQuery, Post> for PhoenixScorer {
    async fn score(
        &self,
        query: &ForYouQuery,
        candidates: &[Post],
    ) -> Vec<Result<Post, String>> {
        let scores = self.client.rank(query.user_features(), candidates).await;
        scores
            .into_iter()
            .map(|r| r.map(|score| Post { phoenix_score: score, ..Post::default() })
                      .map_err(|e| e.to_string()))
            .collect()
    }

    fn update(&self, candidate: &mut Post, scored: Post) {
        candidate.phoenix_score = scored.phoenix_score;
    }
}
```

---

### Adding a new Side Effect (cache write)

```rust
use candidate_pipeline::side_effect::{SideEffect, SideEffectInput};
use tonic::async_trait;
use std::sync::Arc;

pub struct ScoreCacheWriter {
    cache: Arc<RedisClient>,
}

#[async_trait]
impl SideEffect<ForYouQuery, Post> for ScoreCacheWriter {
    async fn side_effect(
        &self,
        input: Arc<SideEffectInput<ForYouQuery, Post>>,
    ) -> Result<(), String> {
        let writes: Vec<_> = input.selected_candidates.iter()
            .map(|post| (post.post_id, post.phoenix_score))
            .collect();
        self.cache.batch_set(writes).await.map_err(|e| e.to_string())
    }
}
```

Because side effects run in a background task, a slow Redis write will never stall the caller. If `side_effect()` returns `Err`, the error is swallowed by the `let _ = join_all(...).await` in `run_side_effects()` — log internally if you need observability.

---

## Module Summary

| Module | Trait / Type | Runs | Parallelism |
|---|---|---|---|
| `query_hydrator.rs` | `QueryHydrator<Q>` | Before sources | Parallel |
| `source.rs` | `Source<Q, C>` | After query hydration | Parallel |
| `hydrator.rs` | `Hydrator<Q, C>`, `CachedHydrator<Q, C>` | After sources | Parallel |
| `filter.rs` | `Filter<Q, C>` | After hydration | Sequential |
| `scorer.rs` | `Scorer<Q, C>` | After filtering | Sequential |
| `selector.rs` | `Selector<Q, C>` | After scoring | Single (sort + truncate) |
| `side_effect.rs` | `SideEffect<Q, C>` | After result is built | Background task (parallel) |
| `candidate_pipeline.rs` | `CandidatePipeline<Q, C>` | Orchestrates all stages | — |
| `util.rs` | `short_type_name()` | Used by `name()` defaults | — |
