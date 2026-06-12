//! # Candidate Pipeline
//!
//! A composable, stage-based framework for building recommendation pipelines.
//!
//! A pipeline takes a typed query `Q` through a fixed sequence of stages:
//!
//! 1. **Query hydration** – enrich the query with additional context (e.g. follower
//!    counts, topic preferences, bloom filter impressions).
//! 2. **Dependent query hydration** – a second hydration pass whose inputs may
//!    depend on data fetched in step 1.
//! 3. **Source** – retrieve a pool of raw candidates from multiple backends in parallel.
//! 4. **Hydration** – enrich each candidate with extra signals (engagement counts,
//!    media flags, language codes, …).
//! 5. **Filter** – discard ineligible candidates (spam, muted keywords, …).
//! 6. **Scoring** – attach numeric scores to each surviving candidate.
//! 7. **Selection** – rank and truncate the scored candidate pool to the requested size.
//! 8. **Post-selection hydration / filtering** – apply final enrichments and safety
//!    filters to the selected set.
//! 9. **Side effects** – fire-and-forget writes (impression logging, feedback events).
//!
//! Each stage is modelled as a trait in its own sub-module. Concrete pipelines implement
//! [`candidate_pipeline::CandidatePipeline`] by wiring together lists of these
//! stage objects.

/// Core pipeline orchestrator and related types/traits.
pub mod candidate_pipeline;
/// Candidate filtering traits and helpers.
pub mod filter;
/// Candidate hydration traits and helpers.
pub mod hydrator;
/// Query hydration traits and helpers.
pub mod query_hydrator;
/// Candidate scoring traits and helpers.
pub mod scorer;
/// Candidate selection (ranking / truncation) traits and helpers.
pub mod selector;
/// Fire-and-forget side-effect traits executed after selection.
pub mod side_effect;
/// Candidate source traits for fetching raw candidates.
pub mod source;
/// Shared utility functions used across pipeline stages.
pub mod util;
