//! # Candidate Source Trait
//!
//! Sources are the entry points of the pipeline.  Each source independently
//! fetches a set of candidate posts from some backend (in-network graph,
//! Phoenix retrieval, ads index, etc.).  All enabled sources run in **parallel**
//! and their results are concatenated before hydration begins.
//!
//! ## Implementing a source
//!
//! ```rust,ignore
//! struct InNetworkSource { thunder_client: Arc<ThunderClient> }
//!
//! #[async_trait]
//! impl Source<MyQuery, MyCandidate> for InNetworkSource {
//!     async fn source(&self, query: &MyQuery) -> Result<Vec<MyCandidate>, String> {
//!         self.thunder_client
//!             .fetch_candidates(query.user_id)
//!             .await
//!             .map_err(|e| e.to_string())
//!     }
//! }
//! ```
//!
//! ## Error handling
//!
//! If `source` returns `Err`, the error is logged and the source's candidates
//! are silently dropped.  Other sources are unaffected.

use std::any::{Any, type_name_of_val};
use tonic::async_trait;

use crate::candidate_pipeline::{PipelineCandidate, PipelineQuery};
use crate::util;
use tracing::{error, info};

/// Trait for pipeline components that asynchronously fetch candidate posts.
///
/// Sources run in **parallel**.  Each source is responsible for fetching from
/// exactly one backend (e.g. Thunder for in-network candidates, Phoenix for
/// out-of-network candidates, ads index for promoted content).
#[async_trait]
pub trait Source<Q, C>: Any + Send + Sync
where
    Q: PipelineQuery,
    C: PipelineCandidate,
{
    /// Return `false` to skip this source entirely for the given query.
    ///
    /// Default: always enabled.
    fn enable(&self, _query: &Q) -> bool {
        true
    }

    /// Instrumented wrapper around [`source`].
    ///
    /// Logs the number of candidates fetched on success and the error message
    /// on failure.  Do not override this method; implement [`source`] instead.
    #[xai_stats_macro::receive_stats(size=Bucket500To1000)]
    #[tracing::instrument(skip_all, name = "source", fields(name = self.name()))]
    async fn run(&self, query: &Q) -> Result<Vec<C>, String> {
        match self.source(query).await {
            Ok(candidates) => {
                info!("Fetched {} candidates", candidates.len());
                Ok(candidates)
            }
            Err(err) => {
                error!("Failed: {}", err);
                Err(err)
            }
        }
    }

    /// Fetch candidate posts for the given query.
    ///
    /// # Arguments
    ///
    /// - `query`: the fully-hydrated pipeline query.
    ///
    /// # Returns
    ///
    /// `Ok(candidates)` on success.  The vector may be empty if no candidates
    /// are available from this source for the given query.
    ///
    /// `Err(message)` on failure.  The error is logged and candidates from
    /// this source are dropped; the pipeline continues with results from other
    /// sources.
    async fn source(&self, query: &Q) -> Result<Vec<C>, String>;

    /// Returns the short type name of this source (e.g. `InNetworkSource`).
    fn name(&self) -> &'static str {
        util::short_type_name(type_name_of_val(self))
    }
}
