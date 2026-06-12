//! # Home Mixer
//!
//! Top-level library crate for the Home Mixer service.
//!
//! The Home Mixer is the production server that composes the X "For You" feed.
//! It exposes two gRPC service families:
//!
//! * **[`ScoredPostsService`][pb::scored_posts_service_server]** – returns a raw
//!   list of scored posts for internal callers (e.g. ML evaluation pipelines).
//! * **[`ForYouFeedService`][pb::for_you_feed_service_server]** – returns the
//!   rendered For You timeline for client apps, in either a JSON feed format or
//!   the binary URT (Universal Rich Timeline) thrift format.
//!
//! # Crate structure
//!
//! | Module | Visibility | Purpose |
//! |--------|-----------|---------|
//! | `ads` | pub | Ad-injection and brand-safety blending |
//! | `candidate_hydrators` | pub(crate) | Per-candidate enrichment (engagement counts, language, …) |
//! | `candidate_pipeline` | pub | Concrete [`CandidatePipeline`] implementations wired for production |
//! | `filters` | pub(crate) | Candidate eligibility filters |
//! | `for_you_server` | pub(crate) | [`ForYouFeedServer`] — handles the For You timeline RPCs |
//! | `models` | pub | Shared domain types (`PostCandidate`, `ScoredPostsQuery`, …) |
//! | `query_hydrators` | pub(crate) | Query-level enrichment (topics, bloom filters, …) |
//! | `scored_posts_server` | pub(crate) | [`ScoredPostsServer`] — handles the raw scored-posts RPC |
//! | `scorers` | pub | Score-combination and Phoenix model integration |
//! | `selectors` | pub(crate) | Ranking and truncation strategies |
//! | `server` | pub | Top-level [`HomeMixerServer`] and [`HomeMixerConfig`] |
//! | `side_effects` | pub(crate) | Impression logging and feedback writes |
//! | `sources` | pub(crate) | Candidate sources (Thunder in-network, Phoenix out-of-network, …) |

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

/// The gRPC server implementation for the For You Feed endpoints.
pub use for_you_server::ForYouFeedServer;
/// The gRPC server implementation for the Scored Posts endpoints.
pub use scored_posts_server::ScoredPostsServer;
/// Top-level server struct that wires both service implementations together and
/// satisfies the `XService` trait required by the service-builder framework.
pub use server::{HomeMixerConfig, HomeMixerServer};
