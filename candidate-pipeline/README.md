# Candidate Pipeline: Architecture Guide

This document explains the `candidate-pipeline` crate — a generic, trait-based Rust framework used to build feed-recommendation pipelines. Any concrete pipeline (e.g. Home Mixer, Thunder, Phoenix candidates) is an implementor of the `CandidatePipeline` trait that wires together sources, hydrators, filters, scorers, a selector, and side effects.

## Table of Contents

- [Overview](#overview)
- [Pipeline Execution Order](#pipeline-execution-order)
- [Stage-by-Stage Reference](#stage-by-stage-reference)
  - [QueryHydrators](#1-queryhydrators)
  - [DependentQueryHydrators](#2-dependentqueryhydrators)
  - [Sources](#3-sources)
  - [Hydrators](#4-hydrators)
  - [Filters](#5-filters)
  - [Scorers](#6-scorers)
  - [Selector](#7-selector)
  - [Post-Selection Hydrators](#8-post-selection-hydrators)
  - [Post-Selection Filters](#9-post-selection-filters)
  - [SideEffects](#10-side-effects)
- [QueryHydrator vs Hydrator: Key Differences](#queryhydrator-vs-hydrator-key-differences)
- [How Stages Compose](#how-stages-compose)
- [Observability and Stats](#observability-and-stats)
- [Extending the Pipeline](#extending-the-pipeline)
- [Trait Contract Invariants](#trait-contract-invariants)

---

## Overview

The pipeline is a **generic, two-phase orchestrator** parameterised over a query type `Q` and a candidate type `C`. Callers provide concrete implementations of the stage traits; the framework handles async execution, parallelism, error isolation, logging, and stats collection.

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                              CANDIDATE PIPELINE                                       │
├──────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                       │
│   ┌─────────────┐   Enrich the   ┌──────────────────────┐   Retrieve raw            │
│   │   Incoming  │  query context │  Query Hydrators (×N) │   candidates from         │
│   │    Query    │ ──────────────▶│  [parallel]           │──▶ multiple sources       │
│   └─────────────┘                │  Dependent QHydrators │                           │
│                                  │  [parallel, after QH] │                           │
│                                  └──────────────────────┘                           │
│                                                                                       │
│   ┌──────────────┐   Hydrate      ┌──────────────────────┐   Filter                  │
│   │   Sources    │  metadata      │  Hydrators (×N)      │   unwanted                │
│   │  [parallel]  │ ──────────────▶│  [parallel]          │──▶ candidates             │
│   └──────────────┘                └──────────────────────┘                           │
│                                                                                       │
│   ┌──────────────┐   Score &      ┌──────────────────────┐   Select top-K            │
│   │   Filters    │  rank          │  Scorers (×N)        │   and hand off            │
│   │ [sequential] │ ──────────────▶│  [sequential]        │──▶ to post-selection      │
│   └──────────────┘                └──────────────────────┘                           │
│                                                                                       │
│   ┌──────────────┐   Post-select  ┌──────────────────────┐   Emit                    │
│   │   Selector   │  hydrate +     │  Post-Selection      │   final result            │
│   │  (one only)  │ ──────────────▶│  Hydrators + Filters │──▶ + fire side effects   │
│   └──────────────┘                └──────────────────────┘                           │
│                                                                                       │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Pipeline Execution Order

The `execute` method on `CandidatePipeline` drives the following stages in strict order:

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│  STAGE 1 ─ QueryHydrators          │ Parallel async   │ Enriches query fields           │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│  STAGE 2 ─ DependentQueryHydrators │ Parallel async   │ Enriches query using Stage 1    │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│  STAGE 3 ─ Sources                 │ Parallel async   │ Fetches raw candidate lists      │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│  STAGE 4 ─ Hydrators               │ Parallel async   │ Enriches candidate fields        │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│  STAGE 5 ─ Filters                 │ Sequential sync  │ Removes unwanted candidates      │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│  STAGE 6 ─ Scorers                 │ Sequential async │ Attaches scores to candidates    │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│  STAGE 7 ─ Selector                │ Single sync      │ Sorts + truncates to result_size │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│  STAGE 8 ─ Post-Selection Hydrators│ Parallel async   │ Enriches selected set only       │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│  STAGE 9 ─ Post-Selection Filters  │ Sequential sync  │ Final hard removes (e.g. safety) │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│  STAGE 10 ─ SideEffects            │ Parallel async   │ Fire-and-forget logging / cache  │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

Stages 1–9 are **on the critical path** and are awaited before returning. Stage 10 (side effects) is **off the critical path**: it is spawned on the Tokio runtime via `tokio::spawn` and does not block the response.

The framework also applies a final `result_size` truncation between Stage 7 and Stage 8: candidates beyond `result_size` are moved to `non_selected_candidates` before post-selection hydrators run, so they only process the final set.

---

## Stage-by-Stage Reference

### 1. QueryHydrators

**Trait**: `QueryHydrator<Q>`  
**Parallelism**: All enabled hydrators run in parallel via `join_all`.  
**Contract**: Each hydrator produces a new enriched query; the pipeline merges the results by calling `update(&mut query, hydrated)` for each successful one.

```
┌──────────────┐       ┌───────────────────┐       ┌──────────────────────────────┐
│  Raw Query   │──────▶│  hydrate(query)   │──────▶│  Enriched Query              │
│ (from caller)│       │  → Result<Q, Err> │       │  (all QH fields merged in)   │
└──────────────┘       └───────────────────┘       └──────────────────────────────┘
```

Use query hydrators to fetch data that the query struct does not carry at the call site: user follow graph, bloom filter of already-seen posts, topic subscriptions, IP-based locale, etc.

### 2. DependentQueryHydrators

**Trait**: `QueryHydrator<Q>` (same trait, separate list)  
**Parallelism**: All enabled hydrators run in parallel via `join_all`.  
**When to use**: When a query hydrator needs fields populated by Stage 1. The pipeline guarantees Stage 1 is complete before Stage 2 begins.

### 3. Sources

**Trait**: `Source<Q, C>`  
**Parallelism**: All enabled sources run in parallel via `join_all`. Results are concatenated in iteration order.  
**Contract**: Returns `Result<Vec<C>, String>`. Errors are logged and the failed source contributes zero candidates.

Sources are the only stage that **creates** candidates. Every other stage operates on the list assembled here. Typical sources: Thunder in-network retrieval, Phoenix out-of-network retrieval, ads injection, who-to-follow suggestions.

### 4. Hydrators

**Trait**: `Hydrator<Q, C>`  
**Parallelism**: All enabled hydrators run in parallel via `join_all`. Each receives the full candidate list.  
**Invariant**: The returned vector **must** be the same length and same order as the input. A length mismatch causes the entire hydrator's output to be discarded (with a warning) — the candidates continue with that hydrator's fields left unpopulated.

Use hydrators to attach metadata that was not present at retrieval time: engagement counts, language code, brand safety signals, mutual follow score, media presence flags, quote post expansion, etc.

**CachedHydrator**: A blanket implementation of `Hydrator` is provided for any type implementing `CachedHydrator<Q, C>`. It handles the cache lookup → client fetch → cache insert cycle automatically, tracking hits and misses as stats.

```
┌────────────────────────────────────────────────────────────────────────────────┐
│                          CachedHydrator execution flow                          │
│                                                                                │
│   For each candidate:                                                          │
│     ┌──────────────┐  hit   ┌─────────────────────┐                           │
│     │ cache_store  │───────▶│ hydrate_from_cache() │──▶ result[i]             │
│     │   .get(key)  │        └─────────────────────┘                           │
│     │              │  miss                                                     │
│     │              │───────▶ (collect into missing batch)                     │
│     └──────────────┘                                                          │
│                                                                                │
│   For missing batch:                                                           │
│     ┌────────────────────────────┐                                             │
│     │  hydrate_from_client(...)  │──▶ insert into cache ──▶ result[i]         │
│     └────────────────────────────┘                                             │
└────────────────────────────────────────────────────────────────────────────────┘
```

### 5. Filters

**Trait**: `Filter<Q, C>`  
**Parallelism**: Sequential — filters run one after another in list order.  
**Contract**: Returns a `FilterResult<C>` containing `kept` and `removed` vectors. Removed candidates accumulate across all filters and appear in `PipelineResult::filtered_candidates`.

Filters must not reorder or drop candidates from the `kept` vector — a filter that passes a candidate must pass it unchanged. All business logic for deciding which candidates survive belongs here: author block checks, language mismatches, content policy violations, duplicate deduplication.

Per-filter removal counts are logged: `kept {N}, removed {M} removed_per_filter [FilterName=count, ...]`.

### 6. Scorers

**Trait**: `Scorer<Q, C>`  
**Parallelism**: Sequential async — scorers run one after another in list order.  
**Invariant**: Same as hydrators — returned vector must be same length and order as input. A mismatch discards the scorer's output with a warning.

Scorers attach numeric scores that the Selector will sort on. Each scorer calls `update_all` which merges only that scorer's fields into the candidate — it does not replace the whole struct.

### 7. Selector

**Trait**: `Selector<Q, C>`  
**Parallelism**: Single instance, synchronous.  
**Contract**: Returns `SelectResult<C>` with `selected` and `non_selected` vectors. The default implementation calls `sort()` (descending by `score()`) then `split_off` at `size()`. If `size()` returns `None`, all candidates are selected.

If the selector is disabled (`enable()` returns `false`), all candidates pass through as `selected` with an empty `non_selected` list.

After selection, the pipeline applies the pipeline-level `result_size` truncation: candidates beyond `result_size` are appended to `non_selected` so that post-selection stages only process the intended final set.

### 8. Post-Selection Hydrators

Same trait and execution model as Stage 4, but applied only to the selected set after selection. Use this stage for expensive enrichment (e.g. fetching full post text, expanding media metadata) that you do not want to run on every candidate — only on those that will actually be returned.

### 9. Post-Selection Filters

Same trait and execution model as Stage 5, but applied after post-selection hydration. Removed candidates are merged into `filtered_candidates`. Use this stage for final hard gates that depend on data only available after post-selection hydration (e.g. a brand-safety check that requires the full post body fetched in Stage 8).

### 10. Side Effects

**Trait**: `SideEffect<Q, C>`  
**Parallelism**: All enabled side effects run in parallel via `join_all`, inside a `tokio::spawn` — entirely off the critical path.  
**Input**: Receives an `Arc<SideEffectInput<Q, C>>` containing the final query, the selected candidates, and the non-selected candidates (moved, not cloned).

```
┌───────────────────────────────────────────────────────────────┐
│                    SideEffectInput                             │
│                                                               │
│   query:                  Arc<Q>         (final hydrated)     │
│   selected_candidates:    Vec<C>         (what was returned)  │
│   non_selected_candidates: Vec<C>        (filtered + dropped) │
└───────────────────────────────────────────────────────────────┘
              │
              ▼  tokio::spawn (fire and forget)
         ┌──────────────────────────────────────────────┐
         │  side_effect_1.run(input.clone())             │
         │  side_effect_2.run(input.clone())   parallel  │
         │  side_effect_3.run(input.clone())             │
         └──────────────────────────────────────────────┘
```

Typical uses: impression logging, impression bloom filter updates, cache warm-up, serve-log writes, A/B event emission.

---

## QueryHydrator vs Hydrator: Key Differences

| Dimension | `QueryHydrator<Q>` | `Hydrator<Q, C>` |
|---|---|---|
| What it enriches | The **query** struct | Each **candidate** struct |
| When it runs | Stages 1–2, before sources | Stage 4 (or Stage 8 post-selection) |
| Input | A single `&Q` | `&Q` + `&[C]` |
| Output | A new `Q` (merged via `update`) | `Vec<Result<C, String>>` (same length as input) |
| Parallelism within stage | All in parallel | All in parallel |
| Can drop items? | N/A (operates on one query) | No — length invariant enforced |

**Rule of thumb**: if the data is user-scoped and shared by all candidates (follow graph, user locale, impression history), it belongs in a `QueryHydrator`. If the data is per-candidate (post engagement count, brand safety signal, author verification status), it belongs in a `Hydrator`.

---

## How Stages Compose

The pipeline's generic parameters `Q` and `C` flow unchanged through every stage. No stage is allowed to change the type. A stage can only:

- Add fields to `Q` or `C` (hydrators, scorers via `update`/`update_all`)
- Remove candidates from the list (filters only)
- Reorder and truncate candidates (selector only)
- Observe results without affecting them (side effects)

This means stages are **independent** — a hydrator cannot communicate with a filter except through fields on the shared `C` struct, and a query hydrator cannot communicate with a scorer except through fields on `Q`. This constraint makes stages individually testable and interchangeable.

The orchestrator (`candidate_pipeline.rs`) enforces these contracts at runtime:
- Hydrator and scorer length mismatches → entire stage output discarded (warning logged).
- Side effects → `tokio::spawn` so a slow or failing side effect never delays the response.
- Per-component enable gate → each stage can be disabled per-query by returning `false` from `enable()`.

---

## Observability and Stats

Every stage is instrumented via `tracing` and `xai_stats_receiver`.

**Tracing spans** are created for each stage call. The following fields are recorded on every span:

| Span field | Meaning |
|---|---|
| `total_count` | Number of components registered for this stage |
| `enabled_count` | Number actually run (after `enable()` check) |
| `disabled` | Comma-joined names of disabled components (only if any) |
| `candidate_count` | Total candidates after sources (sources stage only) |
| `kept_count` / `removed_count` | Filter outcome counts |
| `filter_rate` | `removed / total` as a 3-decimal float |
| `selected_count` / `non_selected_count` | Selector outcome counts |

**Stats** are emitted via `xai_stats_receiver`:

- `<PipelineName>.execute` → histogram of final result sizes (bucket `0..50`) and an increment for empty results.
- `<SourceName>.run` → histogram of result sizes (bucket `500..1000`) per source.
- `<HydratorName>.run` → latency histogram (bucket `50..500`) + size histogram.
- `<FilterName>.run` → latency histogram (bucket `0..50`), plus `kept` and `removed` counters.
- `<ScorerName>` → stats macro default.
- `<SelectorName>` → latency (bucket `0..50`) + size.
- `<CachedHydratorName>.cache` → `cache_hit` and `cache_miss` counters.

---

## Extending the Pipeline

### Adding a New Source

```rust
use candidate_pipeline::source::Source;
use candidate_pipeline::candidate_pipeline::{PipelineQuery, PipelineCandidate};
use tonic::async_trait;

pub struct RecentFollowsSource {
    pub max_candidates: usize,
}

#[async_trait]
impl Source<MyQuery, MyCandidate> for RecentFollowsSource {
    // Optional: disable the source for logged-out users
    fn enable(&self, query: &MyQuery) -> bool {
        query.user_id.is_some()
    }

    async fn source(&self, query: &MyQuery) -> Result<Vec<MyCandidate>, String> {
        let user_id = query.user_id.expect("guarded by enable()");
        let posts = fetch_recent_follows(user_id, self.max_candidates)
            .await
            .map_err(|e| e.to_string())?;
        Ok(posts.into_iter().map(MyCandidate::from_post).collect())
    }
}
```

Wire it into your pipeline:

```rust
fn sources(&self) -> &[Box<dyn Source<MyQuery, MyCandidate>>] {
    &self.sources  // include RecentFollowsSource in this Vec
}
```

### Adding a New QueryHydrator

```rust
use candidate_pipeline::query_hydrator::QueryHydrator;
use tonic::async_trait;

pub struct FollowGraphHydrator {
    pub graph_client: Arc<GraphClient>,
}

#[async_trait]
impl QueryHydrator<MyQuery> for FollowGraphHydrator {
    async fn hydrate(&self, query: &MyQuery) -> Result<MyQuery, String> {
        let follows = self.graph_client
            .get_follows(query.user_id)
            .await
            .map_err(|e| e.to_string())?;
        let mut enriched = query.clone();
        enriched.followed_user_ids = follows;
        Ok(enriched)
    }

    fn update(&self, query: &mut MyQuery, hydrated: MyQuery) {
        // Only copy this hydrator's field — do not overwrite fields set by other hydrators
        query.followed_user_ids = hydrated.followed_user_ids;
    }
}
```

Wire it:

```rust
fn query_hydrators(&self) -> &[Box<dyn QueryHydrator<MyQuery>>] {
    &self.query_hydrators  // include FollowGraphHydrator here
}
```

### Adding a New Candidate Hydrator

```rust
use candidate_pipeline::hydrator::Hydrator;
use tonic::async_trait;

pub struct EngagementCountHydrator {
    pub counts_client: Arc<EngagementClient>,
}

#[async_trait]
impl Hydrator<MyQuery, MyCandidate> for EngagementCountHydrator {
    async fn hydrate(
        &self,
        _query: &MyQuery,
        candidates: &[MyCandidate],
    ) -> Vec<Result<MyCandidate, String>> {
        let post_ids: Vec<u64> = candidates.iter().map(|c| c.post_id).collect();
        let counts = self.counts_client
            .batch_get(&post_ids)
            .await
            .unwrap_or_default();

        candidates
            .iter()
            .zip(counts.iter())
            .map(|(c, count)| {
                let mut enriched = c.clone();
                enriched.like_count = count.likes;
                enriched.repost_count = count.reposts;
                Ok(enriched)
            })
            .collect()
        // IMPORTANT: output length must equal input length
    }

    fn update(&self, candidate: &mut MyCandidate, hydrated: MyCandidate) {
        candidate.like_count = hydrated.like_count;
        candidate.repost_count = hydrated.repost_count;
    }
}
```

### Adding a New Filter

```rust
use candidate_pipeline::filter::{Filter, FilterResult};

pub struct LanguageFilter;

impl Filter<MyQuery, MyCandidate> for LanguageFilter {
    fn filter(&self, query: &MyQuery, candidates: Vec<MyCandidate>) -> FilterResult<MyCandidate> {
        let user_lang = &query.language;
        let (kept, removed): (Vec<_>, Vec<_>) = candidates
            .into_iter()
            .partition(|c| c.language.as_deref() == Some(user_lang.as_str())
                           || c.language.is_none());
        FilterResult { kept, removed }
    }
}
```

Wire it:

```rust
fn filters(&self) -> &[Box<dyn Filter<MyQuery, MyCandidate>>] {
    &self.filters  // include LanguageFilter here
}
```

### Adding a New Scorer

```rust
use candidate_pipeline::scorer::Scorer;
use tonic::async_trait;

pub struct RecencyScorer;

#[async_trait]
impl Scorer<MyQuery, MyCandidate> for RecencyScorer {
    async fn score(
        &self,
        _query: &MyQuery,
        candidates: &[MyCandidate],
    ) -> Vec<Result<MyCandidate, String>> {
        let now_secs = current_unix_secs();
        candidates.iter().map(|c| {
            let mut scored = c.clone();
            let age_hours = (now_secs - c.created_at) as f64 / 3600.0;
            // Exponential decay: score halves every 24 hours
            scored.recency_score = 2_f64.powf(-age_hours / 24.0);
            Ok(scored)
        }).collect()
        // IMPORTANT: output length must equal input length
    }

    fn update(&self, candidate: &mut MyCandidate, scored: MyCandidate) {
        candidate.recency_score = scored.recency_score;
    }
}
```

### Adding a New Side Effect

```rust
use candidate_pipeline::side_effect::{SideEffect, SideEffectInput};
use tonic::async_trait;
use std::sync::Arc;

pub struct ImpressionLogger {
    pub log_client: Arc<LogClient>,
}

#[async_trait]
impl SideEffect<MyQuery, MyCandidate> for ImpressionLogger {
    async fn side_effect(
        &self,
        input: Arc<SideEffectInput<MyQuery, MyCandidate>>,
    ) -> Result<(), String> {
        let user_id = input.query.user_id;
        let post_ids: Vec<u64> = input.selected_candidates.iter().map(|c| c.post_id).collect();
        self.log_client
            .log_impressions(user_id, &post_ids)
            .await
            .map_err(|e| e.to_string())
    }
}
```

Side effects receive **both** selected and non-selected candidates, which is useful for cache warm-up, alternative ranking experiments, or offline logging pipelines.

### Assembling a Pipeline

```rust
use candidate_pipeline::candidate_pipeline::CandidatePipeline;

pub struct MyFeedPipeline {
    query_hydrators: Vec<Box<dyn QueryHydrator<MyQuery>>>,
    sources: Vec<Box<dyn Source<MyQuery, MyCandidate>>>,
    hydrators: Vec<Box<dyn Hydrator<MyQuery, MyCandidate>>>,
    filters: Vec<Box<dyn Filter<MyQuery, MyCandidate>>>,
    scorers: Vec<Box<dyn Scorer<MyQuery, MyCandidate>>>,
    selector: Box<dyn Selector<MyQuery, MyCandidate>>,
    side_effects: Arc<Vec<Box<dyn SideEffect<MyQuery, MyCandidate>>>>,
}

impl CandidatePipeline<MyQuery, MyCandidate> for MyFeedPipeline {
    fn query_hydrators(&self) -> &[Box<dyn QueryHydrator<MyQuery>>] { &self.query_hydrators }
    fn sources(&self) -> &[Box<dyn Source<MyQuery, MyCandidate>>] { &self.sources }
    fn hydrators(&self) -> &[Box<dyn Hydrator<MyQuery, MyCandidate>>] { &self.hydrators }
    fn filters(&self) -> &[Box<dyn Filter<MyQuery, MyCandidate>>] { &self.filters }
    fn scorers(&self) -> &[Box<dyn Scorer<MyQuery, MyCandidate>>] { &self.scorers }
    fn selector(&self) -> &dyn Selector<MyQuery, MyCandidate> { self.selector.as_ref() }
    fn post_selection_hydrators(&self) -> &[Box<dyn Hydrator<MyQuery, MyCandidate>>] { &[] }
    fn post_selection_filters(&self) -> &[Box<dyn Filter<MyQuery, MyCandidate>>] { &[] }
    fn side_effects(&self) -> Arc<Vec<Box<dyn SideEffect<MyQuery, MyCandidate>>>> {
        self.side_effects.clone()
    }
    fn result_size(&self) -> usize { 200 }
}
```

---

## Trait Contract Invariants

These invariants are enforced at runtime by the orchestrator in `candidate_pipeline.rs`. Violating them does not panic but degrades results silently with a warning log.

**Hydrators and Scorers**  
The `run` wrapper checks `returned.len() == input.len()`. If the lengths differ, the entire stage output is discarded and all candidates retain their pre-stage field values. The invariant exists because the pipeline uses index-aligned zipping to merge results: position `i` in the output must correspond to candidate `i` in the input.

**Filters**  
Filters must not reorder candidates. The `kept` vector should preserve input order. Reordering in a filter bypasses the scorer's intended ordering and corrupts post-selection logic.

**Selector**  
Only one selector is permitted per pipeline. If the selector is disabled, all candidates pass through as `selected` — no sorting or truncation is applied.

**Side effects**  
Side effects must not assume synchronous execution with the pipeline response. They run in a spawned task. A side effect that panics will crash its Tokio task but will not affect the response already returned to the caller.

**`enable()` gate**  
All traits expose an `enable(&self, query: &Q) -> bool` method defaulting to `true`. This is the correct mechanism for query-time feature flags. Do not implement an empty `source/hydrate/filter/score/side_effect` body as a disable mechanism — disabled components are logged separately and excluded from latency measurements.
