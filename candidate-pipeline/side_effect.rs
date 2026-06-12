//! # Side Effect Trait
//!
//! Side effects are fire-and-forget actions that run **after** the pipeline
//! result has been assembled.  They do not affect the response and do not
//! contribute to request latency — they are spawned in a background Tokio task.
//!
//! Typical uses include:
//! - Recording impression signals for online learning.
//! - Emitting engagement-model training data.
//! - Updating served-history bloom filters.
//! - Logging ranked candidate lists for offline analysis.
//!
//! ## Implementing a side effect
//!
//! ```rust,ignore
//! struct ImpressionLogger { sink: Arc<KafkaSink> }
//!
//! #[async_trait]
//! impl SideEffect<MyQuery, MyCandidate> for ImpressionLogger {
//!     async fn side_effect(&self, input: Arc<SideEffectInput<MyQuery, MyCandidate>>)
//!         -> Result<(), String>
//!     {
//!         self.sink
//!             .log_impressions(&input.selected_candidates)
//!             .await
//!             .map_err(|e| e.to_string())
//!     }
//! }
//! ```

use crate::candidate_pipeline::{PipelineCandidate, PipelineQuery};
use crate::util;
use std::any::type_name_of_val;
use std::sync::Arc;
use tonic::async_trait;

/// Input bundle passed to every side effect.
///
/// Cloned into the background task so that the pipeline result can be
/// returned to the caller without waiting for side effects to complete.
#[derive(Clone)]
pub struct SideEffectInput<Q, C> {
    /// The fully-hydrated query used for this pipeline execution.
    pub query: Arc<Q>,
    /// Candidates selected for the response (ordered by rank).
    pub selected_candidates: Vec<C>,
    /// Candidates not selected (filtered, non-ranked, or truncated).
    pub non_selected_candidates: Vec<C>,
}

/// Trait for pipeline components that perform async side effects after the
/// pipeline result has been assembled.
///
/// Side effects run in a background Tokio task.  Failures are logged but do
/// not affect the response.
#[async_trait]
pub trait SideEffect<Q, C>: Send + Sync
where
    Q: PipelineQuery,
    C: PipelineCandidate,
{
    /// Return `false` to skip this side effect for the given query.
    ///
    /// Receives an `Arc<Q>` (rather than `&Q`) because the query is already
    /// behind an `Arc` at the side-effect stage.
    ///
    /// Default: always enabled.
    fn enable(&self, _query: Arc<Q>) -> bool {
        true
    }

    /// Instrumented wrapper around [`side_effect`].
    ///
    /// Do not override this method; implement [`side_effect`] instead.
    #[xai_stats_macro::receive_stats]
    async fn run(&self, input: Arc<SideEffectInput<Q, C>>) -> Result<(), String> {
        self.side_effect(input).await
    }

    /// Perform the side effect.
    ///
    /// # Arguments
    ///
    /// - `input`: shared reference to the pipeline result (query + candidates).
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.  `Err(message)` on failure — the error is logged
    /// by the caller but does not propagate.
    async fn side_effect(&self, input: Arc<SideEffectInput<Q, C>>) -> Result<(), String>;

    /// Returns the short type name of this side effect (e.g. `ImpressionLogger`).
    fn name(&self) -> &'static str {
        util::short_type_name(type_name_of_val(self))
    }
}
