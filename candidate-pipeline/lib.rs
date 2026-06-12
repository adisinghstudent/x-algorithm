//! Generic candidate-pipeline framework for the X recommendation system.
//!
//! This crate provides the execution skeleton that all recommendation surfaces build on.
//! Candidates flow through a strict ordered sequence of stages: sources fetch raw candidates
//! from one or more backends, hydrators enrich those candidates with additional signals in
//! parallel, filters remove or quarantine ineligible candidates, scorers assign a numeric
//! ranking weight to every surviving candidate, selectors choose and order the final result
//! set, and side-effects perform any required async work (logging, impression tracking, etc.)
//! after the ranked list has been committed.  Each stage has a well-defined input/output
//! contract so that individual implementations can be developed and tested in isolation.

/// Orchestration types and the top-level pipeline runner.
///
/// This module contains the `CandidatePipeline` struct and its `run` method, which drives
/// candidates through all configured stages in the canonical order: source → hydrator →
/// filter → scorer → selector → side-effect.  Callers assemble a pipeline by wiring
/// concrete implementations of each stage trait, then invoke `run` with a `PipelineQuery`.
/// The return value is the ranked `CandidateList` produced by the selector; side-effects
/// are spawned as detached tasks and do not affect the returned list.
pub mod candidate_pipeline;

/// Predicate-based removal of ineligible candidates.
///
/// A `Filter` receives the full hydrated `CandidateList` and partitions it into two disjoint
/// sets: candidates that may proceed to scoring and candidates that are removed.  Crucially,
/// filters never silently drop candidates — every input candidate appears in exactly one of
/// the two output sets.  The removed set is forwarded to the pipeline context so that
/// downstream observability and side-effects can inspect why a candidate was excluded.
/// Implementations must be deterministic given the same input and must not reorder survivors.
pub mod filter;

/// Parallel enrichment of candidates with additional signals.
///
/// A `Hydrator` takes a `CandidateList` and returns a `CandidateList` of identical length
/// and order, with each candidate's feature map augmented by one or more new fields.  The
/// equal-length invariant is strict: hydrators may not add, remove, or reorder candidates.
/// Multiple hydrators are executed concurrently on the same input snapshot and their results
/// are merged by the pipeline runner before the filter stage begins.  An error in any single
/// hydrator causes that hydrator's fields to be omitted for affected candidates, but does
/// not abort the pipeline unless the hydrator is marked required.
pub mod hydrator;

/// Query-level hydration for pipeline-wide contextual signals.
///
/// A `QueryHydrator` enriches the `PipelineQuery` itself rather than individual candidates.
/// It runs once per pipeline invocation, before candidate sources are called, and attaches
/// signals to the query context — for example viewer features, trust scores, or geographic
/// metadata — that are then available to every subsequent stage.  Because it operates on the
/// query rather than the candidate set, it has no length invariant, but it must be
/// side-effect-free with respect to external state.
pub mod query_hydrator;

/// Numeric ranking of surviving candidates.
///
/// A `Scorer` visits each candidate that passed the filter stage and assigns it a `f64`
/// score, typically a probability or a composite linear combination of features.  Scorers
/// are applied sequentially in the order they are registered; each scorer may read but not
/// modify scores written by previous scorers.  The final score on a candidate is the value
/// written by the last scorer in the chain.  Scorers must be pure functions of the
/// candidate's feature map and the query context — they must not perform I/O or mutate
/// shared state.
pub mod scorer;

/// Selection and ordering of the final ranked candidate list.
///
/// A `Selector` receives the fully scored `CandidateList` and returns the subset that will
/// be served to the user, in the order they should appear.  Common implementations include
/// top-k truncation, diversity re-ranking, and deduplication.  Selectors are the last stage
/// that may influence what the user sees; after `select` returns, the result is immutable.
/// A selector that wishes to enforce a hard quality floor may return fewer than the
/// requested `max_results`, but must never return more.
pub mod selector;

/// Post-selection async work that cannot influence ranking.
///
/// A `SideEffect` is invoked after the selector has committed the final ranked list.  It
/// receives a read-only view of that list along with the full pipeline context, and may
/// perform arbitrary async work — writing impression logs, updating engagement counters,
/// or emitting metrics.  Side-effects are fired as detached tasks and their completion is
/// not awaited before the pipeline returns to the caller.  Because they run after selection,
/// they have no mechanism to alter the candidate set or scores; any attempt to do so is
/// a logic error and will be ignored by the runner.
pub mod side_effect;

/// Retrieval of raw candidates from one or more backends.
///
/// A `Source` produces an initial `CandidateList` from a `PipelineQuery`.  Sources are the
/// entry point of the pipeline and are solely responsible for candidate discovery; they must
/// not apply filters or scores themselves.  Multiple sources may be registered and are
/// executed concurrently; their results are merged into a single deduplicated list before
/// hydration begins.  A source that encounters a retrieval error should return an empty list
/// and record the failure in its metrics rather than propagating the error, so that other
/// sources can still contribute candidates.
pub mod source;

/// Shared utilities used across pipeline stages.
///
/// Contains helper types and free functions that do not belong to any single stage —
/// for example, candidate identity hashing, feature-map merging, batched-future execution,
/// and common metric-recording macros.  Items in this module are considered internal
/// implementation details; their stability guarantees are weaker than those of the stage
/// trait modules.
pub mod util;
