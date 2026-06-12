//! For You feed server — handles the [`ForYouFeedService`] gRPC endpoints.
//!
//! This module contains [`ForYouFeedServer`], which wraps a
//! [`ForYouCandidatePipeline`] and exposes two async methods called by the
//! tonic service trait implementations in `server.rs`:
//!
//! * [`ForYouFeedServer::get_for_you_feed`] – runs the pipeline and returns a
//!   `Vec<FeedItem>` ready to be embedded in a `ForYouFeedResponse` protobuf.
//! * [`ForYouFeedServer::get_for_you_feed_urt`] – runs the same pipeline then
//!   serialises the output into a binary URT (Universal Rich Timeline) thrift
//!   blob for client apps that consume the URT endpoint.

use crate::candidate_pipeline::for_you_candidate_pipeline::ForYouCandidatePipeline;
use crate::models::query::ScoredPostsQuery;
use crate::params;
use crate::server::QueryBuilder;
use crate::util::urt;
use tonic::Status;
use tracing::info;
use xai_candidate_pipeline::candidate_pipeline::CandidatePipeline;
use xai_home_mixer_proto::FeedItem;

/// Internal output type returned by [`ForYouFeedServer::get_for_you_feed`].
///
/// Wraps the ranked list of feed items produced by the candidate pipeline so
/// that callers can inspect or transform them before serialisation.
pub(crate) struct ForYouFeedOutput {
    /// Ordered list of items to surface in the feed, ranked by the pipeline's
    /// scorer and selector. May be empty for test users or when the pipeline
    /// returns no candidates.
    pub items: Vec<FeedItem>,
}

/// gRPC service handler for the For You Feed endpoints.
///
/// `ForYouFeedServer` owns a [`QueryBuilder`] (shared with
/// [`ScoredPostsServer`]) and a dedicated [`ForYouCandidatePipeline`] that
/// applies additional selection logic (e.g. URT cursor handling, topic
/// diversification) on top of the base scored-posts pipeline.
///
/// # Invariants
///
/// * `query_builder` and `pipeline` must be fully initialised before the first
///   request is served. Use [`ForYouFeedServer::new`] to construct instances.
/// * This struct is `!Clone`; the enclosing [`HomeMixerServer`] wraps it in an
///   `Arc` and shares ownership between the gRPC service trait impl and any
///   internal callers.
pub struct ForYouFeedServer {
    /// Builds a typed [`ScoredPostsQuery`] from a raw proto request, evaluating
    /// feature switches and fetching viewer metadata. Shared with
    /// [`ScoredPostsServer`].
    pub(crate) query_builder: QueryBuilder,
    /// Concrete pipeline that retrieves, hydrates, filters, scores, and selects
    /// posts for the For You feed.
    pipeline: ForYouCandidatePipeline,
}

impl ForYouFeedServer {
    /// Creates a new `ForYouFeedServer` with the given query builder and pipeline.
    ///
    /// # Arguments
    ///
    /// * `query_builder` – A shared [`QueryBuilder`] instance already wired with
    ///   feature switches, the Gizmoduck client, and the datacenter identifier.
    /// * `pipeline` – A fully constructed [`ForYouCandidatePipeline`] ready to
    ///   serve requests.
    pub fn new(query_builder: QueryBuilder, pipeline: ForYouCandidatePipeline) -> Self {
        Self {
            query_builder,
            pipeline,
        }
    }

    /// Runs the For You feed pipeline and returns the ranked feed items.
    ///
    /// # Arguments
    ///
    /// * `query` – A fully hydrated [`ScoredPostsQuery`] constructed by
    ///   [`QueryBuilder::build`].
    ///
    /// # Returns
    ///
    /// * `Ok(ForYouFeedOutput)` – on success, containing the ordered list of
    ///   feed items (may be empty if no candidates survive the pipeline).
    /// * `Err(Status)` – propagated from the pipeline on internal errors.
    ///
    /// # Short-circuit behaviour
    ///
    /// If the viewer's user ID is in [`params::TEST_USER_IDS`], the method
    /// returns an empty feed immediately without executing the pipeline.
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

    /// Runs the For You feed pipeline and serialises the result as a binary URT
    /// (Universal Rich Timeline) thrift response.
    ///
    /// This method is the backing implementation for the
    /// `ForYouFeedService::get_for_you_feed_urt` RPC. It delegates to
    /// [`get_for_you_feed`][Self::get_for_you_feed] and then encodes the result
    /// using [`xai_urt_thrift::serialize_binary`].
    ///
    /// # Arguments
    ///
    /// * `query` – A fully hydrated [`ScoredPostsQuery`]. The `cursor`,
    ///   `request_context`, `client_app_id`, `user_id`, `language_code`, and
    ///   `country_code` fields are extracted before the pipeline runs so that
    ///   they can be threaded into the URT serialiser afterwards.
    ///
    /// # Returns
    ///
    /// * `Ok(Vec<u8>)` – the binary-encoded URT timeline suitable for embedding
    ///   in a `ForYouFeedUrtResponse`.
    /// * `Err(Status::internal)` – if URT serialisation fails.
    ///
    /// # Invariants
    ///
    /// The caller (the tonic service impl in `server.rs`) is responsible for
    /// decoding and setting `query.cursor`, `query.is_bottom_request`, and
    /// `query.is_top_request` from the raw cursor string before calling this
    /// method.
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

/// Emits a structured tracing `info` log line for an incoming URT request.
///
/// Logs the request ID, user ID, client app ID, request context, cursor shape,
/// and the number of already-seen post IDs so that each request is
/// individually traceable in logs without needing the full query payload.
///
/// # Arguments
///
/// * `query` – Reference to the hydrated query whose metadata is logged.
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
