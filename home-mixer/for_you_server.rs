//! Server implementation for the For You feed.
//!
//! This module provides [`ForYouFeedServer`], which orchestrates the candidate
//! pipeline to produce a personalized feed for the requesting user. It exposes
//! two response formats: a structured [`ForYouFeedOutput`] and a URT-serialized
//! binary payload suitable for timeline responses.

use crate::candidate_pipeline::for_you_candidate_pipeline::ForYouCandidatePipeline;
use crate::models::query::ScoredPostsQuery;
use crate::params;
use crate::server::QueryBuilder;
use crate::util::urt;
use tonic::Status;
use tracing::info;
use xai_candidate_pipeline::candidate_pipeline::CandidatePipeline;
use xai_home_mixer_proto::FeedItem;

/// The output produced by a For You feed request.
///
/// Wraps the list of feed items selected by the candidate pipeline after
/// scoring and filtering have been applied.
pub(crate) struct ForYouFeedOutput {
    /// The ordered list of feed items to surface to the user.
    pub items: Vec<FeedItem>,
}

/// Server that handles For You feed requests.
///
/// `ForYouFeedServer` holds a [`QueryBuilder`] for constructing upstream
/// queries and a [`ForYouCandidatePipeline`] for executing the full
/// candidate retrieval, scoring, and selection flow.
pub struct ForYouFeedServer {
    /// Builds scored-posts queries from incoming feed requests.
    pub(crate) query_builder: QueryBuilder,
    /// The candidate pipeline responsible for fetching, scoring, and selecting
    /// posts for the For You feed.
    pipeline: ForYouCandidatePipeline,
}

impl ForYouFeedServer {
    /// Creates a new `ForYouFeedServer` with the given query builder and pipeline.
    ///
    /// # Arguments
    ///
    /// * `query_builder` – Used to construct [`ScoredPostsQuery`] values from
    ///   raw feed requests.
    /// * `pipeline` – The candidate pipeline that retrieves and ranks posts.
    pub fn new(query_builder: QueryBuilder, pipeline: ForYouCandidatePipeline) -> Self {
        Self {
            query_builder,
            pipeline,
        }
    }

    /// Executes the For You feed pipeline and returns the selected feed items.
    ///
    /// If the requesting user is listed in [`params::TEST_USER_IDS`], this
    /// method short-circuits and returns an empty item list without invoking
    /// the pipeline. This prevents test accounts from affecting production
    /// scoring or logging.
    ///
    /// # Arguments
    ///
    /// * `query` – The scored-posts query describing the requesting user,
    ///   cursor position, and other request context.
    ///
    /// # Returns
    ///
    /// A [`ForYouFeedOutput`] containing the ordered list of selected
    /// [`FeedItem`]s, or a [`Status`] error if the pipeline fails.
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

    /// Executes the For You feed pipeline and returns a URT-serialized binary
    /// timeline response.
    ///
    /// This method logs the incoming request via [`log_request_info`], delegates
    /// to [`Self::get_for_you_feed`] to obtain the ranked feed items, constructs
    /// a URT timeline object via [`urt::make_urt_timeline`], and then serializes
    /// it to the Thrift binary format expected by timeline clients.
    ///
    /// The `country_code` field is passed as `None` when it is empty, so that
    /// downstream URT construction can apply appropriate defaults.
    ///
    /// # Arguments
    ///
    /// * `query` – The scored-posts query describing the requesting user,
    ///   cursor position, language/country context, and other request metadata.
    ///
    /// # Returns
    ///
    /// The Thrift binary-encoded URT timeline as a `Vec<u8>`, or a
    /// [`Status::internal`] error if serialization fails or the pipeline
    /// returns an error.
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
