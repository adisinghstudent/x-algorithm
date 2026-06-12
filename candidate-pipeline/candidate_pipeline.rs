//! # Candidate Pipeline Trait
//!
//! This module defines the core abstractions for the X recommendation pipeline:
//! [`CandidatePipeline`], [`PipelineQuery`], [`PipelineCandidate`],
//! [`PipelineResult`], and [`PipelineStage`].
//!
//! ## Execution model
//!
//! Calling [`CandidatePipeline::execute`] drives the following stages in order:
//!
//! 1. **Query hydration** – all [`crate::query_hydrator::QueryHydrator`]s run in
//!    parallel and their results are merged into the query.
//! 2. **Dependent query hydration** – same as above but runs *after* the initial
//!    hydration so hydrators can depend on previously populated query fields.
//! 3. **Candidate sourcing** – all enabled [`crate::source::Source`]s run in
//!    parallel; their candidate lists are concatenated.
//! 4. **Candidate hydration** – all enabled [`crate::hydrator::Hydrator`]s run
//!    in parallel and update candidate fields in-place.
//! 5. **Filtering** – enabled [`crate::filter::Filter`]s run sequentially,
//!    each partitioning candidates into *kept* and *removed*.
//! 6. **Scoring** – enabled [`crate::scorer::Scorer`]s run sequentially,
//!    updating candidate score fields.
//! 7. **Selection** – the single configured [`crate::selector::Selector`] sorts
//!    and truncates candidates.
//! 8. **Post-selection hydration** – hydrators that only need to run on final
//!    candidates (e.g. fetching display metadata).
//! 9. **Post-selection filtering** – safety filters applied after selection.
//! 10. **Side effects** – fire-and-forget async tasks (logging, impression
//!     recording, etc.) spawned in a background Tokio task.

use crate::filter::Filter;
use crate::hydrator::Hydrator;
use crate::query_hydrator::QueryHydrator;
use crate::scorer::Scorer;
use crate::selector::SelectResult;
use crate::selector::Selector;
use crate::side_effect::{SideEffect, SideEffectInput};
use crate::source::Source;
use crate::util;
use futures::future::join_all;
use std::any::type_name_of_val;
use std::sync::Arc;
use std::time::Instant;
use tonic::async_trait;
use tracing::{Span, field::Empty, info};
use xai_stats_receiver::{HistogramBuckets, global_stats_receiver};

const FINAL_RESULT_SIZE_SCOPE: [(&str, &str); 1] = [("requests", "result_size")];
const FINAL_RESULT_EMPTY_SCOPE: [(&str, &str); 1] = [("requests", "result_empty")];

/// Identifies which stage of the pipeline a component belongs to.
///
/// Used in [`PipelineComponents`] for introspection, tracing, and debug
/// endpoints.
#[derive(Copy, Clone, Debug)]
pub enum PipelineStage {
    /// Initial query hydration (runs before dependent hydrators).
    QueryHydrator,
    /// Dependent query hydration (runs after initial query hydration).
    DependentQueryHydrator,
    /// Candidate retrieval from one or more data sources.
    Source,
    /// Candidate field hydration (runs before filtering and scoring).
    Hydrator,
    /// Post-selection candidate hydration (runs on final candidates only).
    PostSelectionHydrator,
    /// Pre-scoring candidate filtering.
    Filter,
    /// Post-selection candidate filtering (safety/policy filters).
    PostSelectionFilter,
    /// Candidate scoring.
    Scorer,
    /// Candidate sorting and truncation.
    Selector,
    /// Fire-and-forget post-pipeline side effects.
    SideEffect,
}

/// A snapshot of which components are registered for a single pipeline stage.
pub struct PipelineComponents {
    /// The pipeline stage these components belong to.
    pub stage: PipelineStage,
    /// Short names of the components registered for this stage, in registration order.
    pub components: Vec<String>,
}

/// The output of a successful pipeline execution.
///
/// Preserves intermediate candidate lists for debug endpoints and offline
/// analysis; only `selected_candidates` is used for the final response.
pub struct PipelineResult<Q, C> {
    /// All candidates returned by sources and hydrators before filtering.
    pub retrieved_candidates: Vec<C>,
    /// Candidates that were removed by filters (pre- and post-selection combined).
    pub filtered_candidates: Vec<C>,
    /// Final ordered candidates after selection and post-selection stages.
    /// These are the candidates that appear in the response.
    pub selected_candidates: Vec<C>,
    /// The hydrated query used during this pipeline execution.
    pub query: Arc<Q>,
}

impl<Q: Default, C> PipelineResult<Q, C> {
    /// Create an empty result with a default query.
    ///
    /// Useful for short-circuiting requests (e.g. test users, blocked users)
    /// without running the full pipeline.
    pub fn empty() -> Self {
        Self {
            retrieved_candidates: vec![],
            filtered_candidates: vec![],
            selected_candidates: vec![],
            query: Arc::new(Q::default()),
        }
    }
}

/// Marker trait for types that can serve as pipeline query objects.
///
/// Implementors must be `Clone + Send + Sync + 'static` and provide access
/// to the evaluated feature-switch [`Params`] and an optional [`Decider`]
/// handle for runtime experiment bucketing.
///
/// [`Params`]: xai_feature_switches::Params
/// [`Decider`]: xai_decider::Decider
pub trait PipelineQuery: Clone + Send + Sync + 'static {
    /// Returns the evaluated feature-switch parameters for this request.
    fn params(&self) -> &xai_feature_switches::Params;
    /// Returns the optional experiment decider handle for this request.
    fn decider(&self) -> Option<&xai_decider::Decider>;
}

/// Marker trait for types that can serve as pipeline candidate objects.
///
/// Automatically implemented for all `Clone + Send + Sync + 'static` types.
pub trait PipelineCandidate: Clone + Send + Sync + 'static {}
impl<T> PipelineCandidate for T where T: Clone + Send + Sync + 'static {}

/// The central orchestration trait for the X recommendation pipeline.
///
/// Concrete pipelines implement this trait by returning slices of boxed
/// component trait objects from the accessor methods.  The default `execute`
/// method drives all stages in the correct order.
///
/// # Invariants
///
/// - Every hydrator and scorer must return a vector with the *same length* as
///   its input.  Violations are detected at runtime: the offending component is
///   skipped and a warning is logged.
/// - Candidates must not be dropped inside a hydrator or scorer — use a filter
///   stage for that.
/// - `result_size()` determines the maximum number of candidates in the final
///   response; excess candidates are moved to `non_selected_candidates` and
///   passed to side effects.
#[async_trait]
pub trait CandidatePipeline<Q, C>: Send + Sync
where
    Q: PipelineQuery,
    C: PipelineCandidate,
{
    /// Returns the initial query hydrators for this pipeline.
    fn query_hydrators(&self) -> &[Box<dyn QueryHydrator<Q>>];

    /// Returns query hydrators that run *after* the initial hydration phase.
    ///
    /// Override when a hydrator needs fields populated by an earlier hydrator.
    /// Default: empty slice.
    fn dependent_query_hydrators(&self) -> &[Box<dyn QueryHydrator<Q>>] {
        &[]
    }

    /// Returns the candidate sources for this pipeline.
    fn sources(&self) -> &[Box<dyn Source<Q, C>>];

    /// Returns the pre-scoring candidate hydrators for this pipeline.
    fn hydrators(&self) -> &[Box<dyn Hydrator<Q, C>>];

    /// Returns the pre-scoring candidate filters for this pipeline.
    fn filters(&self) -> &[Box<dyn Filter<Q, C>>];

    /// Returns the candidate scorers for this pipeline.
    fn scorers(&self) -> &[Box<dyn Scorer<Q, C>>];

    /// Returns the single selector that sorts and truncates candidates.
    fn selector(&self) -> &dyn Selector<Q, C>;

    /// Returns post-selection hydrators (run on final candidates only).
    fn post_selection_hydrators(&self) -> &[Box<dyn Hydrator<Q, C>>];

    /// Returns post-selection filters (e.g. policy / safety filters).
    fn post_selection_filters(&self) -> &[Box<dyn Filter<Q, C>>];

    /// Returns the side effects to run after the pipeline completes.
    ///
    /// Side effects are spawned in a background Tokio task and do not affect
    /// the pipeline result or its latency.
    fn side_effects(&self) -> Arc<Vec<Box<dyn SideEffect<Q, C>>>>;

    /// Maximum number of candidates to include in the final response.
    fn result_size(&self) -> usize;

    /// Optional post-processing hook called on `final_candidates` before they
    /// are returned.  Default is a no-op.
    fn finalize(&self, _query: &Q, _candidates: &mut Vec<C>) {}

    /// Execute all pipeline stages in order and return a [`PipelineResult`].
    ///
    /// This is the main entry point for running a pipeline.  All stages are
    /// instrumented with tracing spans and latency stats.
    #[xai_stats_macro::receive_stats(latency=Bucket500To2500)]
    async fn execute(&self, query: Q) -> PipelineResult<Q, C> {
        let hydrated_query = self.hydrate_query(query).await;
        let hydrated_query = self.hydrate_dependent_query(hydrated_query).await;

        let candidates = self.fetch_candidates(&hydrated_query).await;

        let hydrated_candidates = self.hydrate(&hydrated_query, candidates).await;

        let (kept_candidates, mut filtered_candidates) =
            self.filter(&hydrated_query, hydrated_candidates.clone());

        let scored_candidates = self.score(&hydrated_query, kept_candidates).await;

        let SelectResult {
            selected: selected_candidates,
            non_selected: mut non_selected_candidates,
        } = self.select(&hydrated_query, scored_candidates);

        let post_selection_hydrated_candidates = self
            .hydrate_post_selection(&hydrated_query, selected_candidates)
            .await;

        let (mut final_candidates, post_selection_filtered_candidates) =
            self.filter_post_selection(&hydrated_query, post_selection_hydrated_candidates);
        filtered_candidates.extend(post_selection_filtered_candidates);

        let truncated_candidates =
            final_candidates.split_off(self.result_size().min(final_candidates.len()));
        non_selected_candidates.extend(truncated_candidates);

        self.finalize(&hydrated_query, &mut final_candidates);

        self.stat_result_size(&final_candidates);

        let arc_hydrated_query = Arc::new(hydrated_query);
        let input = Arc::new(SideEffectInput {
            query: arc_hydrated_query.clone(),
            selected_candidates: final_candidates.clone(),
            non_selected_candidates, // candidates are moved so we don't need to clone them
        });
        self.run_side_effects(input);

        PipelineResult {
            retrieved_candidates: hydrated_candidates,
            filtered_candidates,
            selected_candidates: final_candidates,
            query: arc_hydrated_query,
        }
    }

    /// Return all configured components grouped by stage.
    ///
    /// Used by debug endpoints to expose the pipeline's component graph.
    fn components(&self) -> Vec<PipelineComponents> {
        fn stage<T: ?Sized>(
            stage: PipelineStage,
            items: &[Box<T>],
            name: impl Fn(&T) -> &str,
        ) -> PipelineComponents {
            PipelineComponents {
                stage,
                components: items
                    .iter()
                    .map(|item| name(item.as_ref()).to_string())
                    .collect(),
            }
        }

        vec![
            stage(PipelineStage::QueryHydrator, self.query_hydrators(), |h| {
                h.name()
            }),
            stage(
                PipelineStage::DependentQueryHydrator,
                self.dependent_query_hydrators(),
                |h| h.name(),
            ),
            stage(PipelineStage::Source, self.sources(), |s| s.name()),
            stage(PipelineStage::Hydrator, self.hydrators(), |h| h.name()),
            stage(PipelineStage::Filter, self.filters(), |f| f.name()),
            stage(PipelineStage::Scorer, self.scorers(), |s| s.name()),
            PipelineComponents {
                stage: PipelineStage::Selector,
                components: vec![self.selector().name().to_string()],
            },
            stage(
                PipelineStage::PostSelectionHydrator,
                self.post_selection_hydrators(),
                |h| h.name(),
            ),
            stage(
                PipelineStage::PostSelectionFilter,
                self.post_selection_filters(),
                |f| f.name(),
            ),
            stage(
                PipelineStage::SideEffect,
                self.side_effects().as_ref(),
                |s| s.name(),
            ),
        ]
    }

    /// Returns the short type name of this pipeline (e.g. `ForYouCandidatePipeline`).
    fn name(&self) -> &'static str {
        util::short_type_name(type_name_of_val(self))
    }

    // -------------------------- Pipeline Execution --------------------------

    /// Run all query hydrators in parallel and merge results into the query.
    ///
    /// Disabled hydrators (those returning `false` from `enable`) are skipped.
    /// Each enabled hydrator receives the *original* (pre-hydration) query so
    /// that hydrators cannot accidentally depend on each other's output within
    /// the same stage — use `dependent_query_hydrators` for that.
    #[tracing::instrument(skip_all, name = "query_hydrators", fields(
        total_count = Empty,
        enabled_count = Empty,
        disabled = Empty,
    ))]
    async fn hydrate_query(&self, query: Q) -> Q {
        let start = Instant::now();
        let all = self.query_hydrators();
        Self::record_enabled_components(all.iter(), |h| h.enable(&query), |h| h.name());
        let hydrators: Vec<_> = all.iter().filter(|h| h.enable(&query)).collect();
        let hydrate_futures = hydrators.iter().map(|h| h.run(&query));
        let results = join_all(hydrate_futures).await;

        let mut hydrated_query = query;
        for (hydrator, result) in hydrators.iter().zip(results) {
            if let Ok(hydrated) = result {
                hydrator.update(&mut hydrated_query, hydrated);
            }
        }
        self.log_stage(start);
        hydrated_query
    }

    /// Run dependent query hydrators in parallel and merge results into the query.
    ///
    /// This stage runs **after** `hydrate_query`, so the incoming query
    /// already has all initial features populated.  Use this stage when a
    /// hydrator needs a field set by an earlier hydrator (e.g. follower graph
    /// hydration that requires the user's subscription tier).
    #[tracing::instrument(skip_all, name = "dependent_query_hydrators", fields(
        total_count = Empty,
        enabled_count = Empty,
        disabled = Empty,
    ))]
    async fn hydrate_dependent_query(&self, query: Q) -> Q {
        let all = self.dependent_query_hydrators();
        if all.is_empty() {
            return query;
        }
        let start = Instant::now();
        Self::record_enabled_components(all.iter(), |h| h.enable(&query), |h| h.name());
        let hydrators: Vec<_> = all.iter().filter(|h| h.enable(&query)).collect();
        let hydrate_futures = hydrators.iter().map(|h| h.run(&query));
        let results = join_all(hydrate_futures).await;

        let mut hydrated_query = query;
        for (hydrator, result) in hydrators.iter().zip(results) {
            if let Ok(hydrated) = result {
                hydrator.update(&mut hydrated_query, hydrated);
            }
        }
        self.log_stage(start);
        hydrated_query
    }

    /// Run all candidate sources in parallel and collect results.
    ///
    /// Each source runs concurrently.  If a source returns `Err`, its
    /// candidates are silently dropped (the error is logged by the source
    /// itself).  The final list is the concatenation of all successful source
    /// results in registration order.
    #[tracing::instrument(skip_all, name = "sources", fields(
        total_count = Empty,
        enabled_count = Empty,
        disabled = Empty,
        candidate_count = Empty,
    ))]
    async fn fetch_candidates(&self, query: &Q) -> Vec<C> {
        let start = Instant::now();
        let all = self.sources();
        Self::record_enabled_components(all.iter(), |s| s.enable(query), |s| s.name());
        let sources: Vec<_> = all.iter().filter(|s| s.enable(query)).collect();
        let source_futures = sources.iter().map(|s| s.run(query));
        let results = join_all(source_futures).await;

        let mut collected = Vec::new();
        for mut candidates in results.into_iter().flatten() {
            collected.append(&mut candidates);
        }
        Span::current().record("candidate_count", collected.len());
        self.log_stage_size(start, collected.len());
        collected
    }

    /// Run all candidate hydrators in parallel and merge results into candidates.
    ///
    /// Each hydrator receives a shared reference to the full candidate list and
    /// returns a new list of the same length with its owned fields populated.
    /// Hydrators that return the wrong number of candidates are skipped.
    #[tracing::instrument(skip_all, name = "hydrators", fields(
        total_count = Empty,
        enabled_count = Empty,
        disabled = Empty,
    ))]
    async fn hydrate(&self, query: &Q, candidates: Vec<C>) -> Vec<C> {
        self.run_hydrators(query, candidates, self.hydrators(), PipelineStage::Hydrator)
            .await
    }

    /// Run post-selection candidate hydrators in parallel and merge results into candidates.
    ///
    /// Identical to `hydrate` but operates on the *selected* candidate list
    /// (after scoring and selection).  Use for expensive hydration that should
    /// only run on candidates that will appear in the response.
    #[tracing::instrument(skip_all, name = "post_selection_hydrators", fields(
        total_count = Empty,
        enabled_count = Empty,
        disabled = Empty,
    ))]
    async fn hydrate_post_selection(&self, query: &Q, candidates: Vec<C>) -> Vec<C> {
        self.run_hydrators(
            query,
            candidates,
            self.post_selection_hydrators(),
            PipelineStage::PostSelectionHydrator,
        )
        .await
    }

    /// Shared helper to hydrate with a provided hydrator list.
    ///
    /// All enabled hydrators run concurrently.  Their results are merged back
    /// into the candidate list via `Hydrator::update_all`.
    async fn run_hydrators(
        &self,
        query: &Q,
        mut candidates: Vec<C>,
        hydrators: &[Box<dyn Hydrator<Q, C>>],
        _stage: PipelineStage,
    ) -> Vec<C> {
        let start = Instant::now();
        Self::record_enabled_components(hydrators.iter(), |h| h.enable(query), |h| h.name());
        let hydrators: Vec<_> = hydrators.iter().filter(|h| h.enable(query)).collect();
        let hydrate_futures = hydrators.iter().map(|h| h.run(query, &candidates));
        let results = join_all(hydrate_futures).await;
        for (hydrator, result) in hydrators.iter().zip(results) {
            hydrator.update_all(&mut candidates, result);
        }
        self.log_stage_size(start, candidates.len());
        candidates
    }

    /// Run all filters sequentially. Each filter partitions candidates into kept and removed.
    ///
    /// Filters see the output of all preceding filters in the list (i.e. only
    /// candidates that passed earlier filters are visible).  Removed candidates
    /// accumulate in `filtered_candidates` in the [`PipelineResult`].
    #[tracing::instrument(skip_all, name = "filters", fields(
        total_count = Empty,
        enabled_count = Empty,
        disabled = Empty,
        input_count = candidates.len(),
        kept_count = Empty,
        removed_count = Empty,
        filter_rate = Empty,
    ))]
    fn filter(&self, query: &Q, candidates: Vec<C>) -> (Vec<C>, Vec<C>) {
        self.run_filters(query, candidates, self.filters(), PipelineStage::Filter)
    }

    /// Run post-scoring filters sequentially on already-scored candidates.
    ///
    /// Semantics are identical to `filter` but these run after selection, on
    /// the final candidate list.  Suitable for policy / safety filters that
    /// must see the final ranking.
    #[tracing::instrument(skip_all, name = "post_selection_filters", fields(
        total_count = Empty,
        enabled_count = Empty,
        disabled = Empty,
        input_count = candidates.len(),
        kept_count = Empty,
        removed_count = Empty,
        filter_rate = Empty,
    ))]
    fn filter_post_selection(&self, query: &Q, candidates: Vec<C>) -> (Vec<C>, Vec<C>) {
        self.run_filters(
            query,
            candidates,
            self.post_selection_filters(),
            PipelineStage::PostSelectionFilter,
        )
    }

    /// Shared helper to run filters sequentially from a provided filter list.
    ///
    /// Returns `(kept, removed)`.  Per-filter removal counts are logged via
    /// [`log_filters`].
    fn run_filters(
        &self,
        query: &Q,
        mut candidates: Vec<C>,
        filters: &[Box<dyn Filter<Q, C>>],
        _stage: PipelineStage,
    ) -> (Vec<C>, Vec<C>) {
        Self::record_enabled_components(filters.iter(), |f| f.enable(query), |f| f.name());
        let mut all_removed = Vec::new();
        let mut removed_per_filter: Vec<(String, usize)> = Vec::new();
        for filter in filters.iter().filter(|f| f.enable(query)) {
            let result = filter.run(query, candidates);
            if !result.removed.is_empty() {
                removed_per_filter.push((filter.name().to_string(), result.removed.len()));
            }
            candidates = result.kept;
            all_removed.extend(result.removed);
        }
        let kept = candidates.len();
        let removed = all_removed.len();
        let total = kept + removed;
        let rate = if total > 0 {
            removed as f64 / total as f64
        } else {
            0.0
        };
        Span::current().record("kept_count", kept);
        Span::current().record("removed_count", removed);
        Span::current().record("filter_rate", format!("{:.3}", rate).as_str());
        self.log_filters(kept, removed, &removed_per_filter);
        (candidates, all_removed)
    }

    /// Run all scorers sequentially and apply their results to candidates.
    ///
    /// Each scorer receives the *current* candidate list (with scores from
    /// previous scorers already applied) and returns an updated list of the
    /// same length.  The scorer is responsible for populating its own score
    /// fields via `Scorer::update_all`.
    #[tracing::instrument(skip_all, name = "scorers", fields(
        total_count = Empty,
        enabled_count = Empty,
        disabled = Empty,
    ))]
    async fn score(&self, query: &Q, mut candidates: Vec<C>) -> Vec<C> {
        let start = Instant::now();
        let all = self.scorers();
        Self::record_enabled_components(all.iter(), |s| s.enable(query), |s| s.name());
        for scorer in all.iter().filter(|s| s.enable(query)) {
            let scored = scorer.run(query, &candidates).await;
            scorer.update_all(&mut candidates, scored);
        }
        self.log_stage_size(start, candidates.len());
        candidates
    }

    /// Sort and truncate candidates using the configured selector.
    ///
    /// If the selector is disabled for this query, all candidates are treated
    /// as selected and `non_selected` is empty.
    fn select(&self, query: &Q, candidates: Vec<C>) -> SelectResult<C> {
        if self.selector().enable(query) {
            self.selector().run(query, candidates)
        } else {
            SelectResult {
                selected: candidates,
                non_selected: vec![],
            }
        }
    }

    /// Spawn all side effects in a background Tokio task.
    ///
    /// Side effects run after the pipeline result has been assembled and do not
    /// block the response.  They receive both selected and non-selected
    /// candidates so they can log impressions, update engagement models, etc.
    fn run_side_effects(&self, input: Arc<SideEffectInput<Q, C>>) {
        let side_effects = self.side_effects();
        tokio::spawn(async move {
            let futures = side_effects
                .iter()
                .filter(|se| se.enable(input.query.clone()))
                .map(|se| se.run(input.clone()));
            let _ = join_all(futures).await;
        });
    }

    // -------------------------- Helpers --------------------------

    /// Record enabled/disabled component counts on the current tracing span.
    ///
    /// Sets `total_count`, `enabled_count`, and (when any are disabled) the
    /// comma-joined names of disabled components on the active span.
    fn record_enabled_components<'a, T: 'a>(
        items: impl Iterator<Item = &'a T>,
        is_enabled: impl Fn(&T) -> bool,
        get_name: impl Fn(&T) -> &str,
    ) {
        let mut total = 0usize;
        let mut disabled: Vec<&str> = Vec::new();
        for item in items {
            total += 1;
            if !is_enabled(item) {
                disabled.push(get_name(item));
            }
        }
        let span = Span::current();
        span.record("total_count", total);
        span.record("enabled_count", total - disabled.len());
        if !disabled.is_empty() {
            span.record("disabled", disabled.join(",").as_str());
        }
    }

    // -------------------------- Logging and Stats --------------------------

    fn log_stage(&self, start: Instant) {
        info!("latency_ms={}", start.elapsed().as_millis());
    }

    fn log_stage_size(&self, start: Instant, size: usize) {
        info!("latency_ms={} size={}", start.elapsed().as_millis(), size);
    }

    fn log_filters(&self, kept: usize, removed: usize, removed_per_filter: &[(String, usize)]) {
        let removed_summary = removed_per_filter
            .iter()
            .map(|(name, removed)| format!("{}={}", name, removed))
            .collect::<Vec<_>>()
            .join(",");
        info!(
            "kept {}, removed {} removed_per_filter [{}]",
            kept, removed, removed_summary,
        );
    }

    fn stat_result_size(&self, final_candidates: &[C]) {
        if let Some(receiver) = global_stats_receiver() {
            let response_size = final_candidates.len();
            let metric_name = format!("{}.execute", self.name());
            receiver.observe(
                metric_name.as_str(),
                &FINAL_RESULT_SIZE_SCOPE,
                response_size as f64,
                HistogramBuckets::Bucket0To50,
            );
            if response_size == 0 {
                receiver.incr(metric_name.as_str(), &FINAL_RESULT_EMPTY_SCOPE, 1u64);
            }
        }
    }
}
