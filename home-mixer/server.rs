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

/// Timeout applied to Gizmoduck viewer-data fetches.
///
/// If the RPC does not complete within this many milliseconds the call is
/// cancelled and a default [`ViewerData`] is used, ensuring the main pipeline
/// continues without blocking on an unavailable dependency.
const VIEWER_ROLES_TIMEOUT_MS: u64 = 200;

/// Enriched per-request context produced by [`QueryBuilder::build`].
///
/// Bundles together the distributed-tracing headers, the fully-hydrated
/// query, and the root tracing span so they can be passed as a unit through
/// the async pipeline.
pub struct RequestContext {
    /// B3 distributed-tracing metadata extracted from the incoming gRPC headers.
    pub b3_info: B3RequestInfo,
    /// Fully-hydrated query ready for candidate pipeline execution.
    pub query: ScoredPostsQuery,
    /// Root tracing span for this request; instrument async futures with it
    /// via `.instrument(root_span)`.
    pub root_span: tracing::Span,
}

/// Intermediate pipeline output holding both the wire-ready scored posts and
/// the full pipeline result for debug introspection.
///
/// `PipelineOutput` is an internal type (`pub(crate)`) and is not exposed
/// through the public API surface.
pub(crate) struct PipelineOutput {
    /// Scored posts in protobuf wire format, ready to embed in a gRPC response.
    pub scored_posts: Vec<ScoredPost>,
    /// Full structured pipeline result, used to build the `debug_json` field
    /// in [`DebugScoredPostsResponse`].
    pub pipeline_result: PipelineResult<ScoredPostsQuery, PostCandidate>,
}

/// Static configuration provided at server startup.
///
/// Currently the only configuration knob is the optional shard coordinate used
/// by the Gizmoduck and Phoenix clients to pin traffic to a specific datacenter
/// replica set. Pass `None` to use automatic shard selection.
pub struct HomeMixerConfig {
    /// Optional shard coordinate for Gizmoduck and Phoenix RPC routing.
    ///
    /// When `Some`, both clients are initialised pointing at the specified
    /// shard. When `None`, the clients fall back to their default routing
    /// (typically consistent-hashing over the viewer ID).
    pub shard_coordinate: Option<ShardCoordinate>,
}

/// Builds a fully-hydrated [`RequestContext`] from a raw proto query.
///
/// `QueryBuilder` is cheaply cloneable (`#[derive(Clone)]`) and is shared by
/// both the `ScoredPostsServer` and the `ForYouFeedServer`.  It holds
/// shared references to the feature-switch evaluator, the experiment decider,
/// the datacenter name, and the Gizmoduck client.
///
/// # Construction
///
/// In production use [`HomeMixerServer::build`], which constructs a
/// `QueryBuilder` from the service context.  For tests, use [`QueryBuilder::mock`].
#[derive(Clone)]
pub struct QueryBuilder {
    feature_switches: Arc<FeatureSwitches>,
    decider: Decider,
    datacenter: String,
    gizmoduck_client: Arc<dyn GizmoduckClient + Send + Sync>,
}

impl QueryBuilder {
    /// Converts a raw protobuf query into a fully-hydrated [`RequestContext`].
    ///
    /// # Steps performed
    ///
    /// 1. Validates that `viewer_id` is non-zero; returns
    ///    `Status::invalid_argument` otherwise.
    /// 2. Optionally force-samples the B3 trace for configured trace user IDs.
    /// 3. Fetches viewer data from Gizmoduck (roles, muted keywords, follower
    ///    count, subscription level, age, etc.) with a
    ///    [`VIEWER_ROLES_TIMEOUT_MS`]-millisecond deadline.
    /// 4. Evaluates feature switches for the viewer, applying any
    ///    `fs_overrides` supplied by the caller.
    /// 5. Builds a [`ScoredPostsQuery`] with all hydrated fields.
    /// 6. Creates a root tracing span tagged with the endpoint name, trace ID,
    ///    and user ID.
    ///
    /// # Arguments
    ///
    /// * `b3_info` — Distributed-tracing headers from the incoming request.
    /// * `proto_query` — Raw protobuf query message.
    /// * `fs_overrides` — Feature-switch key-value overrides; empty in normal
    ///   production traffic, non-empty for debug/canary requests.
    /// * `span_name` — Static string used as the `endpoint` tag on the root
    ///   tracing span (e.g. `"scored_posts"`, `"for_you_feed_urt"`).
    ///
    /// # Errors
    ///
    /// Returns [`Status::invalid_argument`] when `proto_query.viewer_id == 0`.
    ///
    /// # Invariants
    ///
    /// The returned [`RequestContext::query`] always has a non-zero `user_id`.
    /// Gizmoduck fetch failures are silently swallowed — `ViewerData::default()`
    /// is used so the pipeline degrades gracefully rather than erroring out.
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

    /// Evaluates feature switches for the viewer and merges any caller-supplied
    /// overrides on top.
    ///
    /// Builds a [`RecipientBuilder`] context from the proto query fields
    /// (user ID, country, language, app ID, datacenter, account age, phone
    /// status) and calls `FeatureSwitches::match_recipient`.  Any entries in
    /// `fs_overrides` are applied afterward and logged at INFO level.
    ///
    /// # Arguments
    ///
    /// * `proto_query` — Source of user-identifying fields (viewer ID, country,
    ///   language, client app ID).
    /// * `user_roles` — Roles fetched from Gizmoduck; used to gate staff-only
    ///   features.
    /// * `has_phone_number` — Whether the viewer has a verified phone number;
    ///   used for phone-gated feature switches.
    /// * `fs_overrides` — Key-value pairs that unconditionally override
    ///   evaluated feature-switch values.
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

    /// Fetches viewer data from Gizmoduck with a bounded timeout.
    ///
    /// If the RPC exceeds [`VIEWER_ROLES_TIMEOUT_MS`] milliseconds or returns
    /// an error, this function returns `ViewerData::default()` so that the
    /// pipeline continues without blocking.  This is an intentional
    /// best-effort pattern: viewer enrichment improves quality but must not
    /// make the feed unavailable.
    ///
    /// # Arguments
    ///
    /// * `viewer_id` — The user whose data is to be fetched.
    ///
    /// # Returns
    ///
    /// A `ViewerData` populated with roles, muted keywords, follower count,
    /// subscription level, and account metadata; or `ViewerData::default()`
    /// on timeout or RPC failure.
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

    /// Creates a `QueryBuilder` wired to in-memory stubs for use in unit tests.
    ///
    /// Uses an empty `FeatureSwitches` list (no features enabled), an empty
    /// `DeciderStore` (all experiments disabled), datacenter `"mock"`, and
    /// a `MockGizmoduckClient` that returns `ViewerData::default()` for every
    /// viewer.
    pub fn mock() -> Self {
        Self {
            feature_switches: Arc::new(FeatureSwitches::new(vec![]).unwrap()),
            decider: Decider::new(DeciderStore::new(HashMap::new())),
            datacenter: "mock".to_string(),
            gizmoduck_client: Arc::new(MockGizmoduckClient::default()),
        }
    }
}

/// Top-level gRPC server that hosts the `ScoredPostsService` and the
/// `ForYouFeedService` behind a single Tonic router.
///
/// Constructed via the `XService::build` async constructor (called by the
/// xAI service-builder framework at startup) and attached to the router
/// via `XService::register`.
///
/// Both sub-servers share the same `QueryBuilder` instance so that feature
/// switches and decider state are evaluated consistently across service
/// boundaries.
pub struct HomeMixerServer {
    scored_posts: Arc<ScoredPostsServer>,
    for_you: Arc<ForYouFeedServer>,
}


#[tonic::async_trait]
impl pb::scored_posts_service_server::ScoredPostsService for ScoredPostsServer {
    /// Returns a ranked list of scored posts for the given viewer.
    ///
    /// Extracts B3 tracing metadata, builds the request context via
    /// [`QueryBuilder::build`], executes the Phoenix candidate pipeline,
    /// and returns the scored posts in a [`ScoredPostsResponse`].
    ///
    /// # Errors
    ///
    /// Propagates any [`Status`] returned by `QueryBuilder::build` (e.g.
    /// `invalid_argument` when `viewer_id == 0`) or by the pipeline itself.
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

    /// Returns ranked scored posts plus a JSON debug payload for a single viewer.
    ///
    /// Identical to [`get_scored_posts`] but unconditionally force-samples the
    /// B3 trace and accepts `feature_switch_overrides` in the request so that
    /// callers can test experimental configurations without a live experiment.
    /// The `debug_json` field in the response contains a serialized dump of the
    /// full pipeline result (scores, filter decisions, hydrator outputs).
    ///
    /// # Arguments (via `DebugScoredPostsQuery`)
    ///
    /// * `query` — The underlying `ScoredPostsQuery`; required.
    /// * `feature_switch_overrides` — Map of feature-switch keys to string
    ///   values that override the normally-evaluated state.
    ///
    /// # Errors
    ///
    /// Same as [`get_scored_posts`].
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
    /// Returns a ranked For You feed as a list of [`FeedItem`] protos.
    ///
    /// Validates that the inner `query` field is present, builds the request
    /// context, runs the For You candidate pipeline, and returns the resulting
    /// items in a [`ForYouFeedResponse`].
    ///
    /// # Errors
    ///
    /// Returns `Status::invalid_argument` if the `query` field is absent, or
    /// any error propagated by [`QueryBuilder::build`] or the pipeline.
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

    /// Returns a ranked For You feed serialised as a URT (Unified Rich Timeline)
    /// binary blob.
    ///
    /// In addition to the steps performed by [`get_for_you_feed`], this method:
    ///
    /// 1. Decodes the optional cursor string to determine whether the request is
    ///    a top, bottom, or initial timeline load.
    /// 2. Attaches `request_context` and `is_polling` to the query so downstream
    ///    components can adjust behaviour for polling requests.
    /// 3. Serialises the resulting timeline to Thrift binary using
    ///    `xai_urt_thrift::serialize_binary`.
    ///
    /// # Cursor semantics
    ///
    /// A `CursorType::BOTTOM` cursor sets `is_bottom_request = true` on the
    /// query; a `CursorType::TOP` cursor sets `is_top_request = true`.  A
    /// malformed cursor is logged as a warning and ignored — the request
    /// continues as a fresh (no-cursor) load.
    ///
    /// # Errors
    ///
    /// Returns `Status::invalid_argument` if the `query` field is absent,
    /// `Status::internal` if URT serialisation fails, or any error from
    /// [`QueryBuilder::build`] or the pipeline.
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

    /// Constructs the full `HomeMixerServer` from the service framework context.
    ///
    /// Wires together all dependencies in dependency order:
    ///
    /// 1. Creates a `ProdGizmoduckClient` for viewer-data enrichment.
    /// 2. Builds a `QueryBuilder` from feature switches, decider, datacenter,
    ///    and the Gizmoduck client.
    /// 3. Creates the `PhoenixCandidatePipeline` (retrieval + ranking).
    /// 4. Wraps it in a `ScoredPostsServer`.
    /// 5. Builds a `ForYouCandidatePipeline` that delegates to the
    ///    `ScoredPostsServer` for ranking.
    /// 6. Wraps it in a `ForYouFeedServer`.
    /// 7. Returns the composed `HomeMixerServer`.
    ///
    /// # Panics
    ///
    /// Panics if the Gizmoduck client cannot be created (e.g. invalid shard
    /// coordinate or network misconfiguration).  This is intentional — a
    /// server that cannot reach a critical dependency should not start.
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

    /// Attaches both gRPC services to the Tonic router.
    ///
    /// Registers `ScoredPostsServiceServer` and `ForYouFeedServiceServer` with:
    ///
    /// - Message size limits from `params::MAX_GRPC_MESSAGE_SIZE` (applied to
    ///   both encoding and decoding).
    /// - Gzip and Zstd compression for both incoming and outgoing messages.
    ///
    /// This method must be called exactly once after [`HomeMixerServer::build`]
    /// and before the router starts accepting connections.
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
