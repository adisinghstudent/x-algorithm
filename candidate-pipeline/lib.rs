//! # candidate-pipeline
//!
//! Generic building blocks for X's recommendation candidate pipeline.
//!
//! This crate provides the reusable infrastructure that home-mixer's concrete
//! pipelines (Phoenix retrieval, For You feed) are assembled from.  Each
//! submodule defines a trait or a small set of composable types; the
//! home-mixer crate wires them together into a complete data-flow graph.
//!
//! ## Pipeline stages
//!
//! A candidate pipeline runs its stages in the following order:
//!
//! ```text
//! query
//!   │
//!   ▼
//! query_hydrators   — enrich the query with user context (followed IDs, muted keywords, …)
//!   │
//!   ▼
//! sources           — fetch raw candidates (Thunder, Phoenix, ads, cached posts, …)
//!   │
//!   ▼
//! hydrators         — enrich each candidate (engagement counts, language, brand safety, …)
//!   │
//!   ▼
//! scorers           — assign relevance scores (Phoenix transformer, OON penalty, …)
//!   │
//!   ▼
//! filters           — remove ineligible candidates (policy, dedup, age gate, …)
//!   │
//!   ▼
//! selectors         — pick the final ranked subset (top-K, blender, …)
//!   │
//!   ▼
//! side_effects      — async post-serve bookkeeping (Kafka publish, Redis cache, stats)
//! ```
//!
//! ## Module layout
//!
//! | Module | Purpose |
//! |---|---|
//! | [`candidate_pipeline`] | Core pipeline executor and result types |
//! | [`filter`] | Eligibility filter trait and combinators |
//! | [`hydrator`] | Candidate hydration trait |
//! | [`query_hydrator`] | Query-level hydration trait |
//! | [`scorer`] | Scoring trait and score aggregation utilities |
//! | [`selector`] | Candidate selection trait |
//! | [`side_effect`] | Post-serve side-effect trait |
//! | [`util`] | Shared utilities (request IDs, sampling, feature helpers) |

/// Core pipeline executor, `CandidatePipeline` trait, and `PipelineResult` type.
///
/// The main entry point is `CandidatePipeline::execute`, which runs all
/// registered stages in order and returns a `PipelineResult` containing the
/// selected candidates alongside per-stage diagnostic metadata.
pub mod candidate_pipeline;

/// Eligibility filtering trait applied after scoring.
///
/// A `Filter` inspects a scored candidate against the query context and
/// returns `true` if the candidate should be retained, `false` if it should
/// be removed from the final ranking.  Filters run in registration order;
/// the first filter to reject a candidate short-circuits the rest.
pub mod filter;

/// Per-candidate enrichment trait applied after source retrieval.
///
/// A `Hydrator` annotates each `PostCandidate` with additional signals
/// (engagement counts, language codes, brand-safety scores, etc.) fetched
/// from downstream services.  Hydrators may fail gracefully — a hydration
/// error typically sets a sentinel value rather than dropping the candidate.
pub mod hydrator;

/// Per-query enrichment trait applied before candidate retrieval.
///
/// A `QueryHydrator` fetches user-level context (followed user IDs, muted
/// keywords, topic subscriptions, bloom filters, served history, etc.) and
/// attaches it to the `ScoredPostsQuery` so later pipeline stages can
/// reference it without making additional RPCs.
pub mod query_hydrator;

/// Scoring trait and score combination utilities.
///
/// A `Scorer` assigns a numeric relevance score to each `PostCandidate`.
/// Multiple scorers can be registered; their outputs are combined into a
/// single final score using a weighted blend.
pub mod scorer;

/// Candidate selection trait applied after scoring and filtering.
///
/// A `Selector` reduces the full scored-and-filtered candidate list to the
/// final set that will be returned to the viewer.  Typical implementations
/// include top-K selection and interleaving blenders that respect author
/// diversity or ad injection rules.
pub mod selector;

/// Post-serve side-effect trait for asynchronous bookkeeping.
///
/// A `SideEffect` is executed after the selected candidates have been
/// serialised into the response.  Side effects must not block the request
/// path; they are fire-and-forget tasks for Kafka publishing, Redis cache
/// writes, stats emission, and served-history updates.
pub mod side_effect;

/// Shared utility functions used across pipeline stages.
///
/// Includes helpers for request-ID generation, deterministic sampling,
/// account-age computation, and feature-value resolution.
pub mod util;
