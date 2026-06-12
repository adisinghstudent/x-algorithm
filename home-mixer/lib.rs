//! # Home Mixer
//!
//! The `home-mixer` crate is the top-level serving layer for the X For You feed.
//! It owns two gRPC service implementations:
//!
//! - [`HomeMixerServer`] / [`ScoredPostsServer`] — low-level service that returns a
//!   ranked list of [`xai_home_mixer_proto::ScoredPost`]s directly to callers that
//!   want raw scores (e.g. internal tooling, A/B evaluation harnesses).
//! - [`ForYouFeedServer`] — high-level service that assembles a URT timeline
//!   (or a simplified feed response) for the client-facing For You tab.
//!
//! ## Architecture overview
//!
//! ```text
//! gRPC request
//!      │
//!      ▼
//! HomeMixerServer
//!   ├── ScoredPostsServer  ──►  candidate pipeline  ──►  ScoredPost[]
//!   └── ForYouFeedServer   ──►  for_you pipeline    ──►  URT timeline
//! ```
//!
//! Internal modules are `pub(crate)` or private; only the types re-exported
//! below form the stable public surface of this crate.

pub mod ads;
mod candidate_hydrators;
pub mod candidate_pipeline;
mod filters;
mod for_you_server;
pub mod models;
mod query_hydrators;
mod scored_posts_server;
pub mod scorers;
mod selectors;
pub mod server;
mod side_effects;
mod sources;

pub use for_you_server::ForYouFeedServer;
pub use scored_posts_server::ScoredPostsServer;
pub use server::{HomeMixerConfig, HomeMixerServer};
