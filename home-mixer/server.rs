//! # Home Mixer Server
//!
//! This module wires together the gRPC service implementations ([`HomeMixerServer`],
//! [`ScoredPostsServer`], [`ForYouFeedServer`]) with feature-flag evaluation,
//! viewer-data fetching, and candidate pipeline construction.
//!
//! ## Request lifecycle
//!
//! 1. An incoming gRPC request is received by a service handler
//!    (`get_scored_posts`, `get_for_you_feed`, etc.).
//! 2. [`QueryBuilder::build`] converts the raw proto query into a typed
//!    [`ScoredPostsQuery`] — this includes fetching viewer roles/settings from
//!    Gizmoduck, evaluating feature switches, and generating tracing IDs.
//! 3. The resulting [`RequestContext`] is handed off to the appropriate pipeline,
//!    which runs retrieval → ranking → filtering → selection.
//! 4. The pipeline output is serialised into the proto response, and B3 trace
//!    headers are injected before the response is returned.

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

/// Maximum time (in milliseconds) to wait for viewer-role data from Gizmoduck.
///
/// If the RPC does not respond within this budget, [`ViewerData::default`] is used
/// so the request can still be served (degraded but not failed).
const VIEWER_ROLES_TIMEOUT_MS: u64 = 200;

/// Per-request context assembled by [`QueryBuilder::build`].
///
/// Bundles together all data needed to drive a pipeline execution and inject
/// the correct tracing headers into the response.
pub struct RequestContext {
    /// B3 distributed-tracing metadata extracted from the incoming request headers.
    pub b3_info: B3RequestInfo,
    /// Fully hydrated query object ready to be passed into a candidate pipeline.
    pub query: ScoredPostsQuery,
    /// Root tracing span for the request; all downstream spans should be children of this.
    pub root_span: tracing::Span,
}

/// Intermediate output produced by running a candidate pipeline.
///
/// Holds both the final ranked posts and the full [`PipelineResult`] (which
/// includes intermediate stage data used for debug endpoints and A/B logging).
pub(crate) struct PipelineOutput {
    /// Ranked and formatted scored posts ready for the proto response.
    pub scored_posts: Vec<ScoredPost>,
    /// Raw pipeline result containing per-stage candidate lists for debug use.
    pub pipeline_result: PipelineResult<ScoredPostsQuery, PostCandidate>,
}

/// Static configuration for [`HomeMixerServer`] provided at service startup.
///
/// Currently only carries the optional shard coordinate used for consistent
/// routing within the Wily service-discovery layer.
pub struct HomeMixerConfig {
    /// Optional Wily shard coordinate for sticky routing to a specific backend shard.
    /// `None` uses default load-balanced routing.
    pub shard_coordinate: Option<ShardCoordinate>,
}

/// Builds typed [`ScoredPostsQuery`] objects from incoming proto queries.
///
/// `QueryBuilder` is a shared, cheaply clonable handle to the feature-switch
/// and Gizmoduck clients. It is used by both [`ScoredPostsServer`] and
/// [`ForYouFeedServer`].
#[derive(Clone)]
pub struct QueryBuilder {
    feature_switches: Arc<FeatureSwitches>,
    decider: Decider,
    datacenter: String,
    gizmoduck_client: Arc<dyn GizmoduckClient + Send + Sync>,
}

impl QueryBuilder {
    /// Convert a raw proto query into a fully-hydrated [`RequestContext`].
    ///
    /// Steps performed:
    /// 1. Validates that `viewer_id` is non-zero.
    /// 2. Optionally force-samples the trace for known debug users.
    /// 3. Fetches viewer data (roles, subscription level, etc.) from Gizmoduck
    ///    with a [`VIEWER_ROLES_TIMEOUT_MS`] deadline.
    /// 4. Evaluates feature switches for the viewer, applying any `fs_overrides`
    ///    from the request (only honoured on debug endpoints).
    /// 5. Assembles a [`ScoredPostsQuery`] and creates the root tracing span.
    ///
    /// # Errors
    ///
    /// Returns [`Status::invalid_argument`] if `proto_query.viewer_id == 0`.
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

    /// Evaluate feature switches for the given viewer and return the resulting
    /// [`xai_feature_switches::Params`] snapshot.
    ///
    /// The recipient is built from viewer attributes (user ID, country, language,
    /// client app, datacenter, account age, and phone-number status).  Any
    /// `fs_overrides` are applied on top — callers should only supply these on
    /// debug / internal endpoints.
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

    /// Fetch viewer data (roles, subscription, muted keywords, etc.) from Gizmoduck.
    ///
    /// The RPC is bounded by [`VIEWER_ROLES_TIMEOUT_MS`].  On timeout or error,
    /// [`ViewerData::default`] is returned so requests degrade gracefully rather
    /// than failing outright.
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

    /// Construct a `QueryBuilder` wired to mock/in-process dependencies.
    ///
    /// Useful in unit tests and local integration tests where real external
    /// service connections are not available.
    pub fn mock() -> Self {
        Self {
            feature_switches: Arc::new(FeatureSwitches::new(vec![]).unwrap()),
            decider: Decider::new(DeciderStore::new(HashMap::new())),
            datacenter: "mock".to_string(),
            gizmoduck_client: Arc::new(MockGizmoduckClient::default()),
        }
    }
}

/// Top-level service container that holds references to both sub-servers and
/// implements the [`xai_x_service_builder::XService`] lifecycle trait.
///
/// `HomeMixerServer` is constructed once at startup via [`XService::build`] and
/// then shared across all request-handling threads via `Arc`.
pub struct HomeMixerServer {
    scored_posts: Arc<ScoredPostsServer>,
    for_you: Arc<ForYouFeedServer>,
}


#[tonic::async_trait]
impl pb::scored_posts_service_server::ScoredPostsService for ScoredPostsServer {
    /// Handle a `GetScoredPosts` RPC.
    ///
    /// Builds a [`ScoredPostsQuery`] from the proto request, runs the Phoenix
    /// candidate pipeline, and returns a list of scored posts sorted by
    /// descending predicted-engagement score.
    ///
    /// Latency is tracked in the `Bucket500To2500` histogram bucket.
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

    /// Handle a `GetDebugScoredPosts` RPC.
    ///
    /// Identical to [`get_scored_posts`] but:
    /// - Forces B3 sampling so the full trace is always recorded.
    /// - Accepts `feature_switch_overrides` to enable ad-hoc experiment flags.
    /// - Returns a `debug_json` blob alongside the scored posts, containing
    ///   per-stage candidate counts and component names.
    ///
    /// This endpoint is intended for internal tooling and should not be
    /// exposed to external traffic.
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
    /// Handle a `GetForYouFeed` RPC.
    ///
    /// Runs the For You candidate pipeline and returns a list of
    /// [`xai_home_mixer_proto::FeedItem`]s ordered for display.
    ///
    /// # Errors
    ///
    /// Returns [`Status::invalid_argument`] if the `query` field is absent from
    /// the request proto.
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

    /// Handle a `GetForYouFeedUrt` RPC.
    ///
    /// Like [`get_for_you_feed`] but serialises the result as a URT
    /// (Universal React Timeline) thrift binary blob.  This is the format
    /// consumed by the X client timeline renderer.
    ///
    /// Cursor handling: if the request includes a non-empty cursor string it is
    /// decoded and used to set `is_bottom_request`, `is_top_request`, and
    /// `query.cursor` on the pipeline query.  Malformed cursors are logged as
    /// warnings and silently ignored (the request proceeds without a cursor).
    ///
    /// # Errors
    ///
    /// Returns [`Status::invalid_argument`] if the `query` field is absent.
    /// Returns [`Status::internal`] if URT thrift serialisation fails.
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

    /// Construct a fully-wired [`HomeMixerServer`] from the service context
    /// provided by the `xai_x_service_builder` framework.
    ///
    /// Initialisation order:
    /// 1. Create the Gizmoduck client (prod) using the shard coordinate and
    ///    datacenter from `config` / `ctx`.
    /// 2. Build a shared [`QueryBuilder`].
    /// 3. Create the Phoenix candidate pipeline.
    /// 4. Create [`ScoredPostsServer`] wrapping the Phoenix pipeline.
    /// 5. Create the For You pipeline (which uses `ScoredPostsServer` internally
    ///    for re-ranking).
    /// 6. Create [`ForYouFeedServer`].
    ///
    /// # Panics
    ///
    /// Panics if the Gizmoduck client cannot be created (configuration error or
    /// network failure during initialisation).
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

    /// Register all gRPC services on the shared route builder.
    ///
    /// Both the `ScoredPostsService` and `ForYouFeedService` are registered with:
    /// - Gzip and Zstd compression enabled in both directions.
    /// - Max message size set to [`params::MAX_GRPC_MESSAGE_SIZE`].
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
