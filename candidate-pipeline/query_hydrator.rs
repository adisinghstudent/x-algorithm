//! # Query Hydrator Trait
//!
//! Query hydrators enrich the pipeline query before candidate retrieval begins.
//! They run **in parallel** and are responsible for fetching user context that
//! is needed across many pipeline components (e.g. followed topics, bloom
//! filters of already-seen posts, mutual follow graph).
//!
//! ## Two hydration phases
//!
//! The pipeline provides two query hydration phases:
//!
//! 1. **Initial** ([`CandidatePipeline::query_hydrators`]) — all hydrators run
//!    in parallel against the *original* query.
//! 2. **Dependent** ([`CandidatePipeline::dependent_query_hydrators`]) — runs
//!    after the initial phase; hydrators here can read fields populated by
//!    phase 1.
//!
//! ## Implementing a query hydrator
//!
//! ```rust,ignore
//! struct TopicsHydrator { topics_service: Arc<TopicsService> }
//!
//! #[async_trait]
//! impl QueryHydrator<MyQuery> for TopicsHydrator {
//!     async fn hydrate(&self, query: &MyQuery) -> Result<MyQuery, String> {
//!         let topics = self.topics_service
//!             .get_followed_topics(query.user_id)
//!             .await
//!             .map_err(|e| e.to_string())?;
//!         let mut hydrated = query.clone();
//!         hydrated.followed_topics = topics;
//!         Ok(hydrated)
//!     }
//!
//!     fn update(&self, query: &mut MyQuery, hydrated: MyQuery) {
//!         query.followed_topics = hydrated.followed_topics;
//!     }
//! }
//! ```

use std::any::{Any, type_name_of_val};
use tonic::async_trait;

use crate::candidate_pipeline::PipelineQuery;
use crate::util;
use tracing::error;

/// Trait for pipeline components that asynchronously enrich the pipeline query.
///
/// Query hydrators run in **parallel** and each hydrator receives the *same*
/// original query.  After all hydrators have completed, each hydrator's output
/// is merged into the query via [`update`].
///
/// Use the `dependent_query_hydrators` accessor on [`CandidatePipeline`] when
/// a hydrator needs access to fields populated by an earlier hydrator.
#[async_trait]
pub trait QueryHydrator<Q>: Any + Send + Sync
where
    Q: PipelineQuery,
{
    /// Return `false` to skip this hydrator entirely for the given query.
    ///
    /// Default: always enabled.
    fn enable(&self, _query: &Q) -> bool {
        true
    }

    /// Instrumented wrapper around [`hydrate`].
    ///
    /// Logs errors returned by `hydrate`.  On error the hydrator's output
    /// is ignored and the query field is left unchanged.  Do not override
    /// this method; implement [`hydrate`] instead.
    #[xai_stats_macro::receive_stats]
    #[tracing::instrument(skip_all, name = "query_hydrator", fields(name = self.name()))]
    async fn run(&self, query: &Q) -> Result<Q, String> {
        match self.hydrate(query).await {
            Ok(hydrated) => Ok(hydrated),
            Err(err) => {
                error!("Failed: {}", err);
                Err(err)
            }
        }
    }

    /// Asynchronously enrich the query.
    ///
    /// # Arguments
    ///
    /// - `query`: the query as it exists at the start of the hydration phase.
    ///   All hydrators in the same phase see the *same* input query.
    ///
    /// # Returns
    ///
    /// `Ok(hydrated_query)` where `hydrated_query` is a clone of `query`
    /// with this hydrator's fields populated.
    ///
    /// `Err(message)` on failure.  The hydrator's fields are left at their
    /// default values in the pipeline query.
    async fn hydrate(&self, query: &Q) -> Result<Q, String>;

    /// Merge the hydrated query's fields into the mutable pipeline query.
    ///
    /// Only copy the fields this hydrator is responsible for.  Overwriting
    /// unrelated fields can silently discard work done by other hydrators.
    fn update(&self, query: &mut Q, hydrated: Q);

    /// Returns the short type name of this hydrator (e.g. `TopicsHydrator`).
    fn name(&self) -> &'static str {
        util::short_type_name(type_name_of_val(self))
    }
}
