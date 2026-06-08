//! Home Mixer — the core feed-assembly crate for X's For You feed algorithm.
//!
//! This crate orchestrates the full pipeline that takes a set of candidate posts,
//! enriches and scores them, applies filtering and ranking logic, and produces the
//! personalised home timeline delivered to each user. It exposes the two primary
//! server entry-points ([`ForYouFeedServer`] and [`ScoredPostsServer`]) as well as
//! the configuration and server types needed to wire up the service.

/// Advertising integration — injects and ranks ad candidates within the home feed.
pub mod ads;
mod candidate_hydrators;
/// Pipeline that assembles, hydrates, and ranks raw post candidates into a
/// fully enriched candidate set ready for scoring and selection.
pub mod candidate_pipeline;
mod filters;
mod for_you_server;
/// Domain models shared across the home-mixer crate, including feed entries,
/// candidate representations, and response types.
pub mod models;
mod query_hydrators;
mod scored_posts_server;
/// Scoring functions and ranking models that assign relevance and quality signals
/// to each candidate post before final feed assembly.
pub mod scorers;
mod selectors;
/// HTTP/gRPC server setup, configuration structures, and request-handling logic
/// for the home-mixer service.
pub mod server;
mod side_effects;
mod sources;

/// Entry-point server for the personalised For You feed, handling ranking and
/// assembly of the home timeline for authenticated users.
pub use for_you_server::ForYouFeedServer;
/// Entry-point server that returns a ranked list of scored posts, used by
/// downstream consumers that need scored candidates without full feed assembly.
pub use scored_posts_server::ScoredPostsServer;
/// Top-level configuration object for the home-mixer service.
pub use server::HomeMixerConfig;
/// Top-level server type that binds configuration and route handlers for the
/// home-mixer service.
pub use server::HomeMixerServer;
