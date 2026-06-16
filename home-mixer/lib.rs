//! # home-mixer
//!
//! The home-mixer crate is the top-level orchestration layer for X's For You feed.
//! It owns the full request lifecycle: query hydration, candidate pipeline execution,
//! scoring, filtering, and serving ranked results over gRPC.
//!
//! ## Architecture overview
//!
//! ```text
//! gRPC request
//!      │
//!      ▼
//! HomeMixerServer ──► ScoredPostsServer   (raw ranked posts, protobuf response)
//!      │
//!      └──────────► ForYouFeedServer      (URT timeline / FeedItem response)
//!                         │
//!                         ▼
//!                ForYouCandidatePipeline
//!                   ├── candidate sources   (Thunder in-network, Phoenix OON, ads, …)
//!                   ├── query hydrators     (followed-user IDs, muted keywords, bloom filters, …)
//!                   ├── candidate hydrators (engagement counts, brand safety, language codes, …)
//!                   ├── scorers             (Phoenix transformer, OON penalty, author diversity)
//!                   ├── filters             (VF policy, duplicate removal, age gate, …)
//!                   └── side effects        (Kafka publish, Redis cache update, stats logging)
//! ```
//!
//! ## Module layout
//!
//! | Module | Visibility | Purpose |
//! |---|---|---|
//! | `ads` | pub | Ad injection and brand-safety blending |
//! | `candidate_hydrators` | crate | Per-candidate enrichment steps |
//! | `candidate_pipeline` | pub | Pipeline wiring for For You and Phoenix retrieval |
//! | `filters` | crate | Post-ranking eligibility filters |
//! | `for_you_server` | crate | Business logic for `ForYouFeedService` |
//! | `models` | pub | Shared data types (candidate, query, features) |
//! | `query_hydrators` | crate | Per-request context enrichment |
//! | `scored_posts_server` | crate | Business logic for `ScoredPostsService` |
//! | `scorers` | pub | Ranking scorers (Phoenix, OON, weighted blend) |
//! | `selectors` | crate | Top-K and blender candidate selection |
//! | `server` | pub | gRPC service implementations and `HomeMixerServer` |
//! | `side_effects` | crate | Asynchronous post-serve side effects |
//! | `sources` | crate | Candidate retrieval sources |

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

/// The primary gRPC handler for the `ForYouFeedService`.
///
/// Wraps the For You candidate pipeline and exposes both the legacy
/// `FeedItem`-based response and the URT (Unified Rich Timeline) binary format.
/// Prefer constructing this through [`HomeMixerServer::build`].
pub use for_you_server::ForYouFeedServer;

/// The gRPC handler for the `ScoredPostsService`.
///
/// Returns raw scored posts (without URT serialization) for downstream callers
/// that need the Phoenix scores directly rather than a rendered timeline.
/// Prefer constructing this through [`HomeMixerServer::build`].
pub use scored_posts_server::ScoredPostsServer;

/// Runtime configuration for [`HomeMixerServer`].
///
/// Passed into the service builder to configure optional infrastructure
/// such as shard routing.
pub use server::HomeMixerConfig;

/// The root gRPC server that hosts both `ScoredPostsService` and `ForYouFeedService`.
///
/// Implements the `XService` trait so it can be embedded in the standard
/// xAI service-builder lifecycle (feature-switches, decider, datacenter routing).
/// Use [`HomeMixerServer::build`] to construct and [`HomeMixerServer::register`]
/// to attach both gRPC services to a Tonic router.
pub use server::HomeMixerServer;
