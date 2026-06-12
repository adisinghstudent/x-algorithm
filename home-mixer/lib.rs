//! Home Mixer — the core feed-ranking microservice for the X For You feed.
//!
//! This crate ingests candidate posts produced by the Phoenix and Thunder candidate
//! pipelines, applies multi-stage scoring and filtering, and serves a ranked list of
//! posts to clients over gRPC. It exposes two primary server surfaces: a real-time
//! For You feed server and a batch-style scored-posts server used by downstream consumers.

/// Sponsored-content integration: ad candidate retrieval, injection, and impression tracking.
///
/// Handles the full lifecycle of ad slots within a ranked feed response, including
/// budget checks and auction-result merging with organic candidates.
pub mod ads;

mod candidate_hydrators;

/// Candidate pipeline definitions for fetching and assembling raw post candidates.
///
/// Wraps Phoenix and Thunder retrieval sources into a unified pipeline that produces
/// a heterogeneous candidate set ready for scoring.
pub mod candidate_pipeline;

mod filters;
mod for_you_server;

/// Domain model types shared across the home-mixer crate boundary.
///
/// Includes scored-candidate structs, feed-response envelopes, and configuration
/// value objects used by both the pipeline and the gRPC server layers.
pub mod models;

mod query_hydrators;
mod scored_posts_server;

/// Post-scoring components: feature extractors, model wrappers, and score aggregators.
///
/// Each scorer evaluates a hydrated candidate against a ML model or heuristic and
/// attaches a numeric signal that the ranking stage uses to order the final feed.
pub mod scorers;

mod selectors;

/// gRPC server bootstrap: configuration, service registration, and health probes.
///
/// Exposes `HomeMixerConfig` for tuning pipeline behaviour and `HomeMixerServer`
/// for binding and running the service within a Tokio runtime.
pub mod server;

mod side_effects;
mod sources;

/// Real-time gRPC service that builds and returns a ranked For You feed for a given user.
///
/// Orchestrates candidate retrieval, hydration, scoring, filtering, and selection in a
/// single request-scoped pipeline before returning an ordered `FeedResponse`.
pub use for_you_server::ForYouFeedServer;

/// Batch gRPC service that scores and ranks posts without the full feed-assembly step.
///
/// Used by offline consumers and experimentation infrastructure that need ranked scores
/// without the ad injection and final selection passes applied by `ForYouFeedServer`.
pub use scored_posts_server::ScoredPostsServer;

/// Runtime configuration struct controlling pipeline knobs such as candidate limits,
/// feature-store endpoints, and ML model versions.
pub use server::HomeMixerConfig;

/// Top-level server handle that owns the gRPC listener and drives the Tokio runtime
/// for the home-mixer service process.
pub use server::HomeMixerServer;
