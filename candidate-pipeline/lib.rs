//! # Candidate Pipeline
//!
//! This crate provides the trait-based pipeline framework used throughout the
//! X recommendation system to retrieve, hydrate, filter, score, and select post
//! candidates.
//!
//! ## Pipeline stages (in execution order)
//!
//! | Stage | Trait | Concurrency |
//! |---|---|---|
//! | Query hydration | [`query_hydrator::QueryHydrator`] | Parallel |
//! | Dependent query hydration | [`query_hydrator::QueryHydrator`] | Parallel |
//! | Candidate sourcing | [`source::Source`] | Parallel |
//! | Candidate hydration | [`hydrator::Hydrator`] | Parallel |
//! | Filtering | [`filter::Filter`] | Sequential |
//! | Scoring | [`scorer::Scorer`] | Sequential |
//! | Selection | [`selector::Selector`] | Single |
//! | Post-selection hydration | [`hydrator::Hydrator`] | Parallel |
//! | Post-selection filtering | [`filter::Filter`] | Sequential |
//! | Side effects | [`side_effect::SideEffect`] | Parallel (fire-and-forget) |
//!
//! Concrete pipelines implement [`candidate_pipeline::CandidatePipeline`] and
//! wire up the stages by returning slices of boxed trait objects.
//!
//! ## Extending the pipeline
//!
//! To add a new component, implement the relevant trait (`Source`, `Filter`,
//! etc.) and return it from the appropriate accessor on your concrete pipeline.

pub mod candidate_pipeline;
pub mod filter;
pub mod hydrator;
pub mod query_hydrator;
pub mod scorer;
pub mod selector;
pub mod side_effect;
pub mod source;
pub mod util;
