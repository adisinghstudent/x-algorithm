//! Top-level server wiring for the home-mixer service.
//!
//! This module defines:
//!
//! - [`RequestContext`] — the validated, hydrated per-request state shared across handlers.
//! - [`QueryBuilder`] — async builder that converts a raw proto query into a fully-resolved
//!   [`ScoredPostsQuery`] with feature-switch params, viewer data, and B3 tracing context.
//! - [`HomeMixerConfig`] — static startup configuration (shard coordinate).
//! - [`HomeMixerServer`] — the top-level [`xai_x_service_builder::XService`] implementation that
//!   wires together the scored-posts and For You gRPC services and registers them with the Tonic
//!   router.
//!
//! The gRPC service trait implementations for [`ScoredPostsServer`] and [`ForYouFeedServer`] also
//! live here because they depend on shared wiring helpers defined in this module.

use crate::candidate_pipeline::for_you_candidate_pipeline::ForYouCandidatePipeline;
use crate::candidate_pipeline::phoenix_candidate_pipeline::PhoenixCandidatePipeline;
use crate::clients::gizmoduck_client::{
    GizmoduckClient, MockGizmoduckClient, ProdGizmoduckClient, ViewerData,
};
use crate::for_you_server::ForYouFeedServer;
use crate::models::candidate::PostCandidate;
use crate::models::query::ScoredPostsQuery;
use crate::params;
use crate::scored_posts_server::{ScoredPostsServer, build_debug_json};
use std::collections::HashMap;
use std::sync::Arc;
use tonic::codec::CompressionEncoding;
use tonic::{Request, Response, Status};
use tracing::{Instrument, info_span};
use xai_candidate_pipeline::candidate_pipeline::PipelineResult;
use xai_candidate_pipeline::component_library::utils::{
    days_since_creation, generate_request_id, is_sampled, non_zero, resolve_request_id,
};
use xai_decider::{Decider, DeciderStore};
use xai_feature_switches::{FeatureSwitches, RecipientBuilder};
use xai_home_mixer_proto as pb;
use xai_home_mixer_proto::{
    DebugScoredPostsResponse, ForYouFeedResponse, ForYouFeedUrtResponse, ScoredPost,
    ScoredPostsResponse,
};
use xai_pipeline_tracing::{B3RequestInfo, extract_b3_info};
use xai_recsys_proto::{network_type_string_to_enum, timezone_string_to_enum};
use xai_urt_thrift::cursor_utils;
use xai_urt_thrift::operation::CursorType;
use xai_x_rpc::wily_lookup_service::ShardCoordinate;

/// Maximum time (in milliseconds) to wait for a Gizmoduck viewer-data response before
/// falling back to the default [`ViewerData`]. This keeps end-to-end latency bounded even
/// if the user-metadata service is slow.
const VIEWER_ROLES_TIMEOUT_MS: u64 = 200;

/// Validated, fully-hydrated request context produced by [`QueryBuilder::build`].
///
/// All three fields are derived from a single raw proto query and are ready to hand
/// directly to a pipeline handler without further validation.
pub struct RequestContext {
    /// B3 distributed-tracing metadata extracted from the incoming gRPC request headers.
    /// Carry this through the call stack and inject it into the response with
    /// [`B3RequestInfo::inject_trace_response_header`].
    pub b3_info: B3RequestInfo,
    /// The resolved, feature-switch-evaluated query describing what the viewer wants.
    pub query: ScoredPostsQuery,
    /// The root tracing span for this request. All child spans should be created inside it.
    pub root_span: tracing::Span,
}

/// Intermediate output produced by running the scored-posts candidate pipeline.
pub(crate) struct PipelineOutput {
    /// The final list of scored posts to return to the caller.
    pub scored_posts: Vec<ScoredPost>,
    /// The full pipeline result, used only for debug endpoints to produce diagnostic JSON.
    pub pipeline_result: PipelineResult<ScoredPostsQuery, PostCandidate>,
}

/// Static startup configuration for the home-mixer server.
pub struct HomeMixerConfig {
    /// Optional shard coordinate used to route Wily RPC calls to the correct backend shard.
    /// When `None`, the default (unsharded) routing is used.
    pub shard_coordinate: Option<ShardCoordinate>,
}

/// Shared, cheaply cloneable builder that converts a raw proto [`pb::ScoredPostsQuery`] into a
/// fully-resolved [`RequestContext`].
///
/// `QueryBuilder` is constructed once at startup and shared across all request handlers. It
/// holds the long-lived feature-switch and decider state, the datacenter label, and the
/// Gizmoduck client used to fetch per-viewer metadata.
#[derive(Clone)]
pub struct QueryBuilder {
    feature_switches: Arc<FeatureSwitches>,
    decider: Decider,
    datacenter: String,
    gizmoduck_client: Arc<dyn GizmoduckClient + Send + Sync>,
}

impl QueryBuilder {
    /// Validate and hydrate a raw proto query into a [`RequestContext`].
    ///
    /// # Steps
    ///
    /// 1. Validates that `proto_query.viewer_id` is non-zero; returns
    ///    `Status::invalid_argument` otherwise.
    /// 2. Forces B3 sampling for any user ID in `params::TRACE_USER_IDS`.
    /// 3. Fetches viewer metadata from Gizmoduck (roles, muted keywords, subscription level,
    ///    etc.) with a [`VIEWER_ROLES_TIMEOUT_MS`]-millisecond deadline. Falls back to
    ///    [`ViewerData::default`] on timeout or error.
    /// 4. Evaluates feature switches for the viewer, applying any `fs_overrides` on top.
    /// 5. Constructs the resolved [`ScoredPostsQuery`] and creates the root tracing span.
    ///
    /// # Arguments
    ///
    /// * `b3_info` — Distributed-tracing context from the incoming gRPC metadata.
    /// * `proto_query` — The raw protobuf query from the client.
    /// * `fs_overrides` — Key-value feature-switch overrides applied after normal evaluation
    ///   (used by debug endpoints).
    /// * `span_name` — Static label for the root tracing span (e.g. `"scored_posts"`).
    ///
    /// # Errors
    ///
    /// Returns `Status::invalid_argument` if `viewer_id == 0`.
    pub async fn build(
        &self,
        mut b3_info: B3RequestInfo,
        proto_query: pb::ScoredPostsQuery,
        fs_overrides: std::collections::HashMap<String, String>,
        span_name: &'static str,
    ) -> Result<RequestContext, Status> {
        if proto_query.viewer_id == 0 {
            return Err(Status::invalid_argument("viewer_id must be specified"));
        }
        if params::TRACE_USER_IDS.contains(&proto_query.viewer_id) {
            b3_info.force_sample();
        }

        let viewer_data = self.fetch_viewer_data(proto_query.viewer_id).await;

        let in_network_only =
            proto_query.in_network_only || viewer_data.allow_for_you_recommendations == Some(false);

        let params = self.evaluate_feature_switches(
            &proto_query,
            &viewer_data.roles,
            viewer_data.has_phone_number,
            &fs_overrides,
        );

        let push_to_home_post_id = non_zero(proto_query.push_to_home_post_id);
        let device_status = proto_query.device_status.unwrap_or_default();
        let prediction_id = generate_request_id();
        let request_id = resolve_request_id(proto_query.request_id);
        let query = ScoredPostsQuery::new(
            proto_query.viewer_id,
            proto_query.client_app_id,
            proto_query.country_code,
            proto_query.language_code,
            proto_query.seen_ids,
            proto_query.served_ids,
            in_network_only,
            proto_query.is_bottom_request,
            params,
            self.decider.with_recipient(proto_query.viewer_id),
            viewer_data.roles,
            viewer_data.muted_keywords,
            viewer_data.follower_count,
            proto_query.topic_ids,
            proto_query.excluded_topic_ids,
            proto_query.exclude_videos,
            request_id,
            prediction_id,
            device_status.ip_address,
            device_status.user_agent,
            timezone_string_to_enum(device_status.time_zone.as_ref()),
            network_type_string_to_enum(device_status.device_network_type.as_ref()),
            device_status.client_version,
            device_status.device_id,
            device_status.mobile_device_id,
            device_status.mobile_device_ad_id,
            viewer_data.subscription_level,
            is_sampled(request_id, 0.5),
            proto_query.is_preview,
            viewer_data.age_in_years,
            push_to_home_post_id,
        );

        let root_span = b3_info.root_span(info_span!(
            "request",
            endpoint = span_name,
            trace = %b3_info.trace_id_str,
            user = %query.user_id,
            b3 = %b3_info.b3_sampled,
        ));

        Ok(RequestContext {
            b3_info,
            query,
            root_span,
        })
    }

    /// Evaluate feature switches for the viewer described by `proto_query`.
    ///
    /// Builds a [`RecipientBuilder`] from the viewer's ID, country, language, client app,
    /// datacenter, account age (derived from the Snowflake user ID), and phone-number flag.
    /// User roles are appended when non-empty. Any entries in `fs_overrides` are applied on
    /// top of the matched feature-switch values and logged at info level.
    ///
    /// # Returns
    ///
    /// A [`xai_feature_switches::Params`] snapshot valid for the lifetime of this request.
    fn evaluate_feature_switches(
        &self,
        proto_query: &pb::ScoredPostsQuery,
        user_roles: &[String],
        has_phone_number: bool,
        fs_overrides: &std::collections::HashMap<String, String>,
    ) -> xai_feature_switches::Params {
        let recipient = RecipientBuilder::new()
            .user_id(proto_query.viewer_id)
            .country(&proto_query.country_code)
            .language(&proto_query.language_code)
            .client_app_id(proto_query.client_app_id as i64)
            .custom_string("datacenter", &self.datacenter)
            .custom_i64(
                "account_age_days",
                days_since_creation(proto_query.viewer_id),
            )
            .custom_bool("has_phone_number", has_phone_number);
        let recipient = if !user_roles.is_empty() {
            recipient.user_roles(user_roles.iter().cloned())
        } else {
            recipient
        };
        let mut results = self.feature_switches.match_recipient(&recipient.build());

        if !fs_overrides.is_empty() {
            for (key, value) in fs_overrides {
                results.override_fs(key.clone(), value);
            }
            tracing::info!(
                "Applied {} FS overrides: {:?}",
                fs_overrides.len(),
                fs_overrides.keys().collect::<Vec<_>>()
            );
        }

        results.into()
    }

    /// Fetch viewer metadata (roles, muted keywords, subscription level, etc.) from Gizmoduck.
    ///
    /// The call is bounded by [`VIEWER_ROLES_TIMEOUT_MS`]. On timeout or any RPC error,
    /// [`ViewerData::default`] is returned so the request can continue with conservative
    /// defaults rather than failing.
    ///
    /// # Arguments
    ///
    /// * `viewer_id` — The user ID of the requesting viewer.
    async fn fetch_viewer_data(&self, viewer_id: u64) -> ViewerData {
        match tokio::time::timeout(
            std::time::Duration::from_millis(VIEWER_ROLES_TIMEOUT_MS),
            self.gizmoduck_client.get_viewer_data(viewer_id),
        )
        .await
        {
            Ok(Ok(data)) => data,
            Ok(Err(_)) | Err(_) => ViewerData::default(),
        }
    }

    /// Construct a `QueryBuilder` suitable for unit tests.
    ///
    /// Uses an empty feature-switch set, an empty decider, `"mock"` as the datacenter,
    /// and a [`MockGizmoduckClient`] that returns default viewer data for every user ID.
    /// Do not use in production.
    pub fn mock() -> Self {
        Self {
            feature_switches: Arc::new(FeatureSwitches::new(vec![]).unwrap()),
            decider: Decider::new(DeciderStore::new(HashMap::new())),
            datacenter: "mock".to_string(),
            gizmoduck_client: Arc::new(MockGizmoduckClient::default()),
        }
    }
}

/// Root service struct that owns the two gRPC sub-servers: scored posts and For You feed.
///
/// `HomeMixerServer` implements [`xai_x_service_builder::XService`], which drives its async
/// construction via [`HomeMixerServer::build`] and registers both services with the Tonic
/// router via [`HomeMixerServer::register`].
pub struct HomeMixerServer {
    /// The scored-posts gRPC service, exposed as `ScoredPostsService`.
    scored_posts: Arc<ScoredPostsServer>,
    /// The For You feed gRPC service, exposed as `ForYouFeedService`.
    for_you: Arc<ForYouFeedServer>,
}


#[tonic::async_trait]
impl pb::scored_posts_service_server::ScoredPostsService for ScoredPostsServer {
    /// Handle a production scored-posts request.
    ///
    /// Validates and hydrates the incoming [`pb::ScoredPostsQuery`] via [`QueryBuilder::build`],
    /// runs the Phoenix candidate pipeline, and returns the resulting ranked [`ScoredPost`] list.
    /// B3 trace context is propagated to the response headers.
    ///
    /// # Errors
    ///
    /// Returns `Status::invalid_argument` if `viewer_id == 0`.
    #[xai_stats_macro::receive_stats(latency=Bucket500To2500)]
    async fn get_scored_posts(
        &self,
        request: Request<pb::ScoredPostsQuery>,
    ) -> Result<Response<ScoredPostsResponse>, Status> {
        let b3_info = extract_b3_info(request.metadata());
        let ctx = self
            .query_builder
            .build(
                b3_info,
                request.into_inner(),
                Default::default(),
                "scored_posts",
            )
            .await?;
        let RequestContext {
            b3_info,
            query,
            root_span,
        } = ctx;
        let output = self.run_pipeline(query).instrument(root_span).await?;

        let mut response = Response::new(ScoredPostsResponse {
            scored_posts: output.scored_posts,
        });
        b3_info.inject_trace_response_header(&mut response);
        Ok(response)
    }

    /// Handle a debug scored-posts request, forcing B3 sampling and accepting feature-switch
    /// overrides.
    ///
    /// Identical flow to [`get_scored_posts`] except:
    /// - B3 sampling is always forced (`force_sample`).
    /// - Feature-switch overrides from [`pb::DebugScoredPostsQuery::feature_switch_overrides`]
    ///   are applied on top of the normal evaluation.
    /// - The response includes `debug_json`, a structured JSON representation of the full
    ///   pipeline result for inspection.
    ///
    /// # Errors
    ///
    /// Returns `Status::invalid_argument` if `viewer_id == 0`.
    #[xai_stats_macro::receive_stats(latency=Bucket500To2500)]
    async fn get_debug_scored_posts(
        &self,
        request: Request<pb::DebugScoredPostsQuery>,
    ) -> Result<Response<DebugScoredPostsResponse>, Status> {
        let mut b3_info = extract_b3_info(request.metadata());
        b3_info.force_sample();

        let debug_query = request.into_inner();
        let fs_overrides = debug_query.feature_switch_overrides;
        let proto_query = debug_query.query.unwrap_or_default();

        let ctx = self
            .query_builder
            .build(b3_info, proto_query, fs_overrides, "debug_scored_posts")
            .await?;
        let RequestContext {
            b3_info,
            query,
            root_span,
        } = ctx;
        let output = self.run_pipeline(query).instrument(root_span).await?;

        let debug_json = build_debug_json(&output.pipeline_result);

        let mut response = Response::new(DebugScoredPostsResponse {
            scored_posts: output.scored_posts,
            debug_json,
        });
        b3_info.inject_trace_response_header(&mut response);
        Ok(response)
    }
}

#[tonic::async_trait]
impl pb::for_you_feed_service_server::ForYouFeedService for ForYouFeedServer {
    /// Serve the For You feed as a flat list of [`pb::FeedItem`] values.
    ///
    /// The inner [`pb::ForYouFeedQuery::query`] field must be present; the call returns
    /// `Status::invalid_argument` if it is absent. The pipeline result is returned directly
    /// without URT serialization.
    ///
    /// # Errors
    ///
    /// - `Status::invalid_argument` if the inner query is missing or `viewer_id == 0`.
    #[xai_stats_macro::receive_stats(latency=Bucket500To2500)]
    async fn get_for_you_feed(
        &self,
        request: Request<pb::ForYouFeedQuery>,
    ) -> Result<Response<ForYouFeedResponse>, Status> {
        let b3_info = extract_b3_info(request.metadata());
        let feed_query = request.into_inner();
        let proto_query = feed_query
            .query
            .ok_or_else(|| Status::invalid_argument("query must be specified"))?;
        let ctx = self
            .query_builder
            .build(b3_info, proto_query, Default::default(), "for_you_feed")
            .await?;
        let RequestContext {
            b3_info,
            query,
            root_span,
        } = ctx;
        let output = self.get_for_you_feed(query).instrument(root_span).await?;

        let mut response = Response::new(ForYouFeedResponse {
            items: output.items,
        });
        b3_info.inject_trace_response_header(&mut response);
        Ok(response)
    }

    /// Serve the For You feed in URT (Unified Rich Timelines) format, Thrift-serialized.
    ///
    /// In addition to the base pipeline flow, this handler:
    /// 1. Extracts and decodes the pagination cursor (`cursor_str`). A malformed cursor is
    ///    logged as a warning and silently ignored rather than returning an error.
    /// 2. Sets `is_bottom_request`/`is_top_request` on the query based on the cursor type.
    /// 3. Propagates `request_context` and `is_polling` from the proto query after the
    ///    [`QueryBuilder`] has constructed the base query (those fields are not part of the
    ///    standard query builder path).
    /// 4. Serializes the assembled URT timeline response to binary Thrift.
    ///
    /// # Errors
    ///
    /// - `Status::invalid_argument` if the inner query is missing or `viewer_id == 0`.
    /// - `Status::internal` if Thrift serialization fails.
    #[xai_stats_macro::receive_stats(latency=Bucket500To2500)]
    async fn get_for_you_feed_urt(
        &self,
        request: Request<pb::ForYouFeedQuery>,
    ) -> Result<Response<ForYouFeedUrtResponse>, Status> {
        let b3_info = extract_b3_info(request.metadata());
        let feed_query = request.into_inner();
        let proto_query = feed_query
            .query
            .ok_or_else(|| Status::invalid_argument("query must be specified"))?;
        let cursor_str = proto_query.cursor.clone();
        let request_context = proto_query.request_context.clone();
        let is_polling = proto_query.is_polling;
        let ctx = self
            .query_builder
            .build(b3_info, proto_query, Default::default(), "for_you_feed_urt")
            .await?;
        let RequestContext {
            b3_info,
            mut query,
            root_span,
        } = ctx;

        query.request_context = request_context;
        query.is_polling = is_polling;
        if !cursor_str.is_empty() {
            match cursor_utils::decode_ordered_cursor(&cursor_str) {
                Ok(Some(c)) => {
                    query.is_bottom_request = c.cursor_type == Some(CursorType::BOTTOM);
                    query.is_top_request = c.cursor_type == Some(CursorType::TOP);
                    query.cursor = Some(c);
                }
                Ok(None) => {}
                Err(e) => {
                    tracing::warn!(cursor_str, error = %e, "failed to decode URT cursor, ignoring");
                }
            }
        }
        let urt = self
            .get_for_you_feed_urt(query)
            .instrument(root_span)
            .await?;

        let mut response = Response::new(ForYouFeedUrtResponse { urt: urt.into() });
        b3_info.inject_trace_response_header(&mut response);
        Ok(response)
    }
}

#[tonic::async_trait]
impl xai_x_service_builder::XService for HomeMixerServer {
    type Config = HomeMixerConfig;

    /// Construct the `HomeMixerServer` from a fully-initialised [`xai_x_service_builder::ServiceContext`].
    ///
    /// Performs the following async initialisation steps in order:
    /// 1. Builds the production [`ProdGizmoduckClient`] (panics if the client cannot be created).
    /// 2. Constructs the shared [`QueryBuilder`].
    /// 3. Builds the [`PhoenixCandidatePipeline`] for scored-posts retrieval.
    /// 4. Wraps everything in a [`ScoredPostsServer`].
    /// 5. Builds the [`ForYouCandidatePipeline`] (which depends on the scored-posts server).
    /// 6. Wraps everything in a [`ForYouFeedServer`].
    ///
    /// # Panics
    ///
    /// Panics if the Gizmoduck client cannot be initialised (connection failure at startup).
    async fn build(ctx: xai_x_service_builder::ServiceContext<HomeMixerConfig>) -> Self {
        let xai_x_service_builder::ServiceContext {
            feature_switches,
            decider,
            datacenter,
            config,
        } = ctx;

        let gizmoduck_client: Arc<dyn GizmoduckClient + Send + Sync> = Arc::new(
            ProdGizmoduckClient::new(
                config.shard_coordinate,
                &datacenter,
                Some("home-mixer.prod".to_string()),
            )
            .await
            .expect("Failed to create Gizmoduck client"),
        );

        let query_builder = QueryBuilder {
            feature_switches,
            decider,
            datacenter: datacenter.clone(),
            gizmoduck_client,
        };

        let phoenix_candidate_pipeline =
            Arc::new(PhoenixCandidatePipeline::prod(config.shard_coordinate, &datacenter).await);

        let scored_posts = Arc::new(ScoredPostsServer::new(
            query_builder.clone(),
            phoenix_candidate_pipeline,
        ));

        let for_you_pipeline =
            ForYouCandidatePipeline::new(Arc::clone(&scored_posts), &datacenter).await;

        let for_you = Arc::new(ForYouFeedServer::new(query_builder, for_you_pipeline));

        HomeMixerServer {
            scored_posts,
            for_you,
        }
    }

    /// Register both gRPC services with the Tonic [`tonic::service::RoutesBuilder`].
    ///
    /// Both `ScoredPostsServiceServer` and `ForYouFeedServiceServer` are configured with:
    /// - Maximum message sizes from `params::MAX_GRPC_MESSAGE_SIZE`.
    /// - Gzip and Zstd compression for both inbound and outbound messages.
    ///
    /// # Invariant
    ///
    /// Must be called exactly once after [`build`]. Calling it more than once will register
    /// duplicate service routes on the same router.
    fn register(self: Arc<Self>, routes: &mut tonic::service::RoutesBuilder) {
        routes.add_service(
            pb::scored_posts_service_server::ScoredPostsServiceServer::from_arc(Arc::clone(
                &self.scored_posts,
            ))
            .max_decoding_message_size(params::MAX_GRPC_MESSAGE_SIZE)
            .max_encoding_message_size(params::MAX_GRPC_MESSAGE_SIZE)
            .accept_compressed(CompressionEncoding::Gzip)
            .accept_compressed(CompressionEncoding::Zstd)
            .send_compressed(CompressionEncoding::Gzip)
            .send_compressed(CompressionEncoding::Zstd),
        );
        routes.add_service(
            pb::for_you_feed_service_server::ForYouFeedServiceServer::from_arc(Arc::clone(
                &self.for_you,
            ))
            .max_decoding_message_size(params::MAX_GRPC_MESSAGE_SIZE)
            .max_encoding_message_size(params::MAX_GRPC_MESSAGE_SIZE)
            .accept_compressed(CompressionEncoding::Gzip)
            .accept_compressed(CompressionEncoding::Zstd)
            .send_compressed(CompressionEncoding::Gzip)
            .send_compressed(CompressionEncoding::Zstd),
        );
    }
}
