use crate::candidate_pipeline::for_you_candidate_pipeline::ForYouCandidatePipeline;
use crate::models::query::ScoredPostsQuery;
use crate::params;
use crate::server::QueryBuilder;
use crate::util::urt;
use tonic::Status;
use tracing::info;
use xai_candidate_pipeline::candidate_pipeline::CandidatePipeline;
use xai_home_mixer_proto::FeedItem;

/// The output produced by the For You feed pipeline after candidate selection.
///
/// Wraps the ordered list of feed items that have been scored, filtered, and
/// ranked by [`ForYouCandidatePipeline`]. Consumers should treat the order of
/// `items` as significant — it reflects the final ranking determined by the
/// pipeline and must be preserved when constructing timeline responses.
pub(crate) struct ForYouFeedOutput {
    /// The ranked, deduplicated feed items selected by the candidate pipeline.
    ///
    /// Items are ordered from most- to least-relevant as determined by the
    /// pipeline's scoring and selection stages. The slice may be empty when
    /// the pipeline finds no eligible candidates (e.g. for test users or when
    /// all candidates are filtered out by safety or quality rules).
    pub items: Vec<FeedItem>,
}

/// gRPC-level server handler for the For You (algorithmic home) feed.
///
/// `ForYouFeedServer` sits between the transport layer and the candidate
/// pipeline. It owns a [`QueryBuilder`] for constructing typed queries from raw
/// request payloads and a [`ForYouCandidatePipeline`] that performs the full
/// retrieval → scoring → ranking → selection pass.
///
/// Two response formats are supported:
///
/// - Raw feed items via [`get_for_you_feed`](Self::get_for_you_feed) — used by
///   internal callers that consume [`ForYouFeedOutput`] directly.
/// - URT (Unified Rich Timeline) binary blobs via
///   [`get_for_you_feed_urt`](Self::get_for_you_feed_urt) — used by clients
///   that expect the serialized Thrift timeline format.
pub struct ForYouFeedServer {
    /// Builds [`ScoredPostsQuery`] values from incoming request parameters.
    ///
    /// Shared with other feed handlers; the builder holds configuration
    /// (feature flags, experiment overrides, etc.) that is resolved once at
    /// server startup.
    pub(crate) query_builder: QueryBuilder,

    /// The end-to-end candidate pipeline for the For You feed.
    ///
    /// Encapsulates retrieval, feature hydration, scoring, and candidate
    /// selection. The pipeline is not exposed publicly so that callers cannot
    /// bypass the safety and quality checks baked into
    /// [`get_for_you_feed`](Self::get_for_you_feed).
    pipeline: ForYouCandidatePipeline,
}

impl ForYouFeedServer {
    /// Creates a new `ForYouFeedServer` with the given query builder and pipeline.
    ///
    /// Both arguments are moved into the server and held for the lifetime of
    /// the handler. Typically called once during application startup after the
    /// pipeline and query builder have been fully initialised with their
    /// dependencies (feature stores, model clients, experiment configs, etc.).
    ///
    /// # Parameters
    ///
    /// - `query_builder` — converts raw RPC request fields into the typed
    ///   [`ScoredPostsQuery`] consumed by the pipeline.
    /// - `pipeline` — the configured [`ForYouCandidatePipeline`] instance that
    ///   will serve every request handled by this server.
    pub fn new(query_builder: QueryBuilder, pipeline: ForYouCandidatePipeline) -> Self {
        Self {
            query_builder,
            pipeline,
        }
    }

    /// Executes the For You candidate pipeline and returns the ranked feed items.
    ///
    /// This is the core feed-generation method. It runs the full pipeline for
    /// the requesting user and wraps the selected candidates in a
    /// [`ForYouFeedOutput`].
    ///
    /// # Special cases
    ///
    /// **Test-user short-circuit:** if `query.user_id` is present in
    /// [`params::TEST_USER_IDS`], the pipeline is **not** invoked and an empty
    /// [`ForYouFeedOutput`] is returned immediately. This prevents test traffic
    /// from touching production data stores or influencing model serving metrics.
    ///
    /// # Parameters
    ///
    /// - `query` — the fully-built scored-posts query, including the viewer's
    ///   user ID, cursor, seen-post IDs, request context, and all feature
    ///   signals required by the pipeline.
    ///
    /// # Returns
    ///
    /// `Ok(ForYouFeedOutput)` containing the pipeline's selected candidates on
    /// success, or a [`tonic::Status`] error if the pipeline itself fails.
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

    /// Executes the For You feed pipeline and serializes the result as a URT binary blob.
    ///
    /// This method is the primary entry point for client-facing RPC handlers
    /// that speak the Unified Rich Timeline (URT) Thrift protocol. It:
    ///
    /// 1. Logs structured request metadata via [`log_request_info`] so that
    ///    request tracing and latency attribution work correctly from the very
    ///    start of processing (before any async work begins).
    /// 2. Snapshots fields from `query` that are needed after the query is
    ///    moved into [`get_for_you_feed`] (cursor, request context, app ID,
    ///    viewer ID, language code, country code).
    /// 3. Calls [`get_for_you_feed`](Self::get_for_you_feed) to obtain ranked
    ///    feed items, propagating any pipeline error as a gRPC status.
    /// 4. Constructs a URT `TimelineResponse` via [`urt::make_urt_timeline`],
    ///    passing the optional country code only when it is non-empty.
    /// 5. Binary-serializes the timeline with `xai_urt_thrift::serialize_binary`
    ///    and maps serialization failures to [`Status::internal`].
    ///
    /// # Parameters
    ///
    /// - `query` — the fully-built scored-posts query. Ownership is taken;
    ///   callers must clone any fields they need to retain before calling this
    ///   method.
    ///
    /// # Returns
    ///
    /// `Ok(Vec<u8>)` containing the Thrift-binary-encoded URT timeline on
    /// success. Returns a [`tonic::Status`] on failure — either propagated from
    /// the pipeline or produced by serialization.
    ///
    /// # Errors
    ///
    /// - Any error returned by the candidate pipeline is forwarded as-is.
    /// - A [`Status::internal`] is returned if the URT Thrift serialization
    ///   step fails; the underlying error message is included in the status
    ///   detail string for observability.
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
