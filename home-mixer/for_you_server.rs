use crate::candidate_pipeline::for_you_candidate_pipeline::ForYouCandidatePipeline;
use crate::models::query::ScoredPostsQuery;
use crate::params;
use crate::server::QueryBuilder;
use crate::util::urt;
use tonic::Status;
use tracing::info;
use xai_candidate_pipeline::candidate_pipeline::CandidatePipeline;
use xai_home_mixer_proto::FeedItem;

/// The result of running the For You candidate pipeline.
///
/// Wraps the ranked and filtered list of feed items ready to embed in a
/// `ForYouFeedResponse` or a URT timeline.  This type is internal to the
/// home-mixer crate; callers receive either the protobuf response or the
/// serialised URT blob.
pub(crate) struct ForYouFeedOutput {
    /// Ranked, filtered feed items for the viewer.
    ///
    /// Items are ordered by descending relevance score after all scorers,
    /// filters, and blenders have been applied.  The list may be empty for
    /// test user IDs (see [`params::TEST_USER_IDS`]) or when the pipeline
    /// produces no eligible candidates.
    pub items: Vec<FeedItem>,
}

/// Business-logic handler for the `ForYouFeedService` gRPC methods.
///
/// `ForYouFeedServer` owns a [`QueryBuilder`] (for request hydration) and a
/// [`ForYouCandidatePipeline`] (for candidate retrieval, ranking, and
/// selection).  The gRPC trait implementations live in `server.rs` and
/// delegate to the two `pub(crate)` methods below.
///
/// # Construction
///
/// Use [`ForYouFeedServer::new`] or let [`HomeMixerServer::build`] wire it
/// up automatically in production.
pub struct ForYouFeedServer {
    pub(crate) query_builder: QueryBuilder,
    pipeline: ForYouCandidatePipeline,
}

impl ForYouFeedServer {
    /// Creates a new `ForYouFeedServer` with the given query builder and
    /// candidate pipeline.
    ///
    /// # Arguments
    ///
    /// * `query_builder` — Hydrates raw proto queries into typed
    ///   [`ScoredPostsQuery`] values.  Shared with `ScoredPostsServer` so
    ///   both services evaluate feature switches consistently.
    /// * `pipeline` — The fully-wired For You candidate pipeline (sources,
    ///   hydrators, scorers, filters, selectors, side effects).
    pub fn new(query_builder: QueryBuilder, pipeline: ForYouCandidatePipeline) -> Self {
        Self {
            query_builder,
            pipeline,
        }
    }

    /// Executes the For You candidate pipeline and returns the ranked feed.
    ///
    /// For users in [`params::TEST_USER_IDS`] an empty feed is returned
    /// immediately without running the pipeline — this allows integration
    /// tests to exercise the gRPC layer without producing real ranked output.
    ///
    /// # Arguments
    ///
    /// * `query` — Fully-hydrated query produced by [`QueryBuilder::build`].
    ///
    /// # Returns
    ///
    /// A [`ForYouFeedOutput`] whose `items` list contains the ranked
    /// [`FeedItem`] protos.
    ///
    /// # Errors
    ///
    /// Returns a [`Status`] error if the candidate pipeline returns a hard
    /// failure (e.g. all sources are unavailable and there is no fallback).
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

    /// Executes the For You pipeline and serialises the result as a URT
    /// (Unified Rich Timeline) Thrift binary.
    ///
    /// Compared to [`get_for_you_feed`], this method additionally:
    ///
    /// 1. Calls [`log_request_info`] to emit a structured INFO log entry with
    ///    request metadata (request ID, user ID, app ID, request context,
    ///    cursor, seen-IDs count).
    /// 2. Extracts cursor, `request_context`, `client_app_id`, viewer ID,
    ///    language code, and country code from the query before pipeline
    ///    execution (the pipeline consumes the query by move).
    /// 3. Wraps the pipeline output in a URT `TimelineResponse` using
    ///    `urt::make_urt_timeline`, then serialises it with
    ///    `xai_urt_thrift::serialize_binary`.
    ///
    /// # Arguments
    ///
    /// * `query` — Fully-hydrated query; consumed by the pipeline execution.
    ///
    /// # Returns
    ///
    /// The URT timeline serialised as a `Vec<u8>` of Thrift binary.
    ///
    /// # Errors
    ///
    /// Returns `Status::internal` if Thrift serialisation fails, or any
    /// error from [`get_for_you_feed`].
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

/// Emits a structured INFO log entry for a For You URT request.
///
/// Logs the `request_id`, `user_id`, `client_app_id`, `request_context`,
/// `cursor`, and the number of `seen_ids` carried in the query.  Called at the
/// start of [`ForYouFeedServer::get_for_you_feed_urt`] before any async work
/// begins, so the log entry is always emitted even if the pipeline fails.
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
