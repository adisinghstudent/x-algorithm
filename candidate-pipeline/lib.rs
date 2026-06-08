//! Generic candidate pipeline framework for building recommendation system pipelines.
//!
//! This crate provides the core abstractions and building blocks used by the X For You
//! feed algorithm to construct multi-stage recommendation pipelines. A pipeline typically
//! progresses through sourcing candidates, hydrating them with additional data, filtering
//! out ineligible candidates, scoring the remaining ones, selecting a final set, and
//! applying side-effects such as logging or state mutations.

/// Core pipeline orchestration types and traits for assembling and executing a candidate pipeline.
pub mod candidate_pipeline;

/// Filtering stage abstractions for removing candidates that do not meet eligibility criteria.
pub mod filter;

/// Hydration stage abstractions for enriching candidates with additional data fetched from
/// upstream services or stores.
pub mod hydrator;

/// Query-level hydration abstractions for enriching the query or request context rather than
/// individual candidates.
pub mod query_hydrator;

/// Scoring stage abstractions for assigning numeric relevance or quality scores to candidates.
pub mod scorer;

/// Selection stage abstractions for choosing a final ranked or sampled subset of candidates
/// from the scored pool.
pub mod selector;

/// Side-effect stage abstractions for performing post-selection actions such as impression
/// logging, cache warming, or downstream event emission.
pub mod side_effect;

/// Source stage abstractions for retrieving initial candidate sets from retrieval systems,
/// indexes, or other upstream data sources.
pub mod source;

/// Shared utility types and helper functions used across pipeline stages.
pub mod util;
