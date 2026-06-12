//! # For You Feed Server
//!
//! This module implements the application logic for the For You feed endpoints.
//! It sits between the gRPC service handlers in [`crate::server`] and the
//! [`ForYouCandidatePipeline`] that actually retrieves and ranks posts.
//!
//! Two response shapes are supported:
//!
//! - **Simple feed** (`get_for_you_feed`): returns a flat list of
//!   [`xai_home_mixer_proto::FeedItem`]s.  Used by lightweight clients and
//!   internal callers that do not need a full URT timeline.
//!
//! - **URT timeline** (`get_for_you_feed_urt`): serialises the same items into
//!   the URT (Universal React Timeline) thrift binary format consumed by the
//!   X client timeline renderer.

use crate::candidate_pipeline::for_you_candidate_pipeline::ForYouCandidatePipeline;
use crate::models::query::ScoredPostsQuery;
use crate::params;
use crate::server::QueryBuilder;
use crate::util::urt;
use tonic::Status;
use tracing::info;
use xai_candidate_pipeline::candidate_pipeline::CandidatePipeline;
use xai_home_mixer_proto::FeedItem;

/// Output produced by a successful For You feed pipeline execution.
pub(crate) struct ForYouFeedOutput {
    /// Ordered list of feed items ready for serialisation into a proto response
    /// or a URT timeline.
    pub items: Vec<FeedItem>,
}

/// gRPC service implementation for the For You feed endpoints.
///
/// Holds a shared [`QueryBuilder`] (for building queries from proto requests
/// upstream) and a [`ForYouCandidatePipeline`] (for retrieval + ranking).
///
/// Instances are created once at startup and shared across threads via `Arc`.
pub struct ForYouFeedServer {
    /// Shared query builder used by both For You and Scored Posts service handlers.
    pub(crate) query_builder: QueryBuilder,
    /// Candidate pipeline that retrieves and ranks posts for the For You feed.
    pipeline: ForYouCandidatePipeline,
}

impl ForYouFeedServer {
    /// Create a new `ForYouFeedServer` from its dependencies.
    ///
    /// # Arguments
    ///
    /// - `query_builder`: shared handle used to convert proto queries into typed
    ///   [`ScoredPostsQuery`] objects.
    /// - `pipeline`: the fully-constructed candidate pipeline to execute.
    pub fn new(query_builder: QueryBuilder, pipeline: ForYouCandidatePipeline) -> Self {
        Self {
            query_builder,
            pipeline,
        }
    }

    /// Run the For You pipeline for the given query and return the ranked feed items.
    ///
    /// Test users (listed in [`params::TEST_USER_IDS`]) receive an empty feed
    /// without executing the pipeline, preventing test traffic from affecting
    /// production models and signals.
    ///
    /// # Invariants
    ///
    /// - `query.user_id` must be non-zero (validated upstream in
    ///   [`QueryBuilder::build`]).
    ///
    /// # Errors
    ///
    /// Propagates any [`Status`] returned by the pipeline execution.
    pub(crate) async fn get_for_you_feed(
        &self,
        query: ScoredPostsQuery,
    ) -> Result<ForYouFeedOutput, Status> {
        if params::TEST_USER_IDS.contains(&query.user_id) {
            return Ok(ForYouFeedOutput { items: vec![] });
        }

        let result = self.pipeline.execute(query).await;

        Ok(ForYouFeedOutput {
            items: result.selected_candidates,
        })
    }

    /// Run the For You pipeline and serialise the result as a URT thrift binary.
    ///
    /// This is the format expected by the X client timeline renderer.
    ///
    /// Steps:
    /// 1. Log the request metadata via [`log_request_info`].
    /// 2. Extract cursor / request-context fields from the query before it is
    ///    consumed by `get_for_you_feed`.
    /// 3. Call `get_for_you_feed` to obtain ranked feed items.
    /// 4. Assemble a URT timeline via [`urt::make_urt_timeline`].
    /// 5. Serialise the timeline to thrift binary.
    ///
    /// # Errors
    ///
    /// Returns [`Status::internal`] if URT thrift serialisation fails.
    pub(crate) async fn get_for_you_feed_urt(
        &self,
        query: ScoredPostsQuery,
    ) -> Result<Vec<u8>, Status> {
        log_request_info(&query);

        let cursor = query.cursor.clone();
        let request_context = query.request_context.clone();
        let client_app_id = query.client_app_id;
        let viewer_id = query.user_id;
        let language_code = query.language_code.clone();
        let country_code = query.country_code.clone();

        let output = self.get_for_you_feed(query).await?;

        let timeline_response = urt::make_urt_timeline(
            &output.items,
            cursor.as_ref(),
            &request_context,
            client_app_id,
            viewer_id,
            &language_code,
            if country_code.is_empty() {
                None
            } else {
                Some(&country_code)
            },
        );

        xai_urt_thrift::serialize_binary(&timeline_response)
            .map_err(|e| Status::internal(format!("failed to serialize URT: {e}")))
    }
}

/// Log structured request metadata for a For You feed URT request.
///
/// Records `request_id`, `user_id`, `app_id`, `request_context`, `cursor`,
/// and the number of `seen_ids` so that individual requests can be traced
/// through logs.
fn log_request_info(query: &ScoredPostsQuery) {
    info!(
        request_id = query.request_id,
        user_id = query.user_id,
        app_id = query.client_app_id,
        request_context = %query.request_context,
        cursor = ?query.cursor,
        seen_ids = query.seen_ids.len(),
        "For You Feed URT request -"
    );
}
