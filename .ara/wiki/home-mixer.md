# Component: Home Mixer

Home Mixer is the Rust orchestration layer that drives the entire For You feed request. It coordinates query hydration, candidate sourcing, candidate hydration, filtering, scoring, selection, and side effects.

## Source Files

`home-mixer/` contains:

### Entry Points
- `main.rs` — service entry point
- `server.rs` — gRPC/HTTP server setup
- `for_you_server.rs` — For You feed handler
- `scored_posts_server.rs` — scored posts endpoint

### Query Hydrators (`query_hydrators/`)
Hydrate per-request user context before candidate sourcing.

| File | Purpose |
|---|---|
| `followed_user_ids_query_hydrator.rs` | Fetches IDs of accounts the user follows |
| `followed_grok_topics_query_hydrator.rs` | Followed topic IDs |
| `followed_starter_packs_query_hydrator.rs` | Followed starter packs |
| `blocked_user_ids_query_hydrator.rs` | Blocked user IDs |
| `muted_user_ids_query_hydrator.rs` | Muted user IDs |
| `impressed_posts_query_hydrator.rs` | Recently impressed post IDs |
| `impression_bloom_filter_query_hydrator.rs` | Bloom filter for seen posts |
| `inferred_grok_topics_query_hydrator.rs` | Inferred topic interests |
| `ip_query_hydrator.rs` | User IP address |
| `mutual_follow_query_hydrator.rs` | Mutual follow graph |
| `past_request_timestamps_query_hydrator.rs` | Prior feed request times |
| `retrieval_sequence_query_hydrator.rs` | Retrieval action sequence |
| `scoring_sequence_query_hydrator.rs` | Scoring action sequence |
| `served_history_query_hydrator.rs` | Previously served post IDs |
| `subscribed_user_ids_query_hydrator.rs` | Subscribed user IDs |
| `user_action_seq_query_hydrator.rs` | User engagement action sequence |
| `user_demographics_query_hydrator.rs` | Demographic signals |
| `user_features_query_hydrator.rs` | Aggregated user feature vector |
| `user_inferred_gender_query_hydrator.rs` | Inferred gender signal |

### Candidate Sources (`sources/`)
Plug in post candidates from various origins.

| File | Source |
|---|---|
| `thunder_source.rs` | In-network posts (Thunder) |
| `phoenix_source.rs` | Out-of-network retrieval (Phoenix) |
| `phoenix_moe_source.rs` | Phoenix Mixture-of-Experts source |
| `phoenix_topics_source.rs` | Topic-based Phoenix retrieval |
| `ads_source.rs` | Ad candidates |
| `who_to_follow_source.rs` | Who-to-follow recommendations |
| `prompts_source.rs` | Prompt candidates |
| `cached_posts_source.rs` | Request-level cache |
| `scored_posts_source.rs` | Pre-scored post passthrough |
| `push_to_home_source.rs` | Push notification to home bridge |
| `tweet_mixer_source.rs` | Legacy tweet mixer compatibility |

### Candidate Hydrators (`candidate_hydrators/`)
Fetch additional signals for each candidate post.

Notable hydrators: `core_data_candidate_hydrator.rs`, `engagement_counts_hydrator.rs`, `ads_brand_safety_hydrator.rs`, `has_media_hydrator.rs`, `language_code_hydrator.rs`, `mutual_follow_jaccard_hydrator.rs`, `quote_hydrator.rs`, `video_duration_candidate_hydrator.rs`.

### Filters (`filters/`)
Hard filters applied before scoring: `blocked_user_filter.rs`, `duplicate_content_filter.rs`, `low_quality_filter.rs`, `muted_keyword_filter.rs`, `retweet_deduplication_filter.rs`, `self_tweet_filter.rs`, `topic_ids_filter.rs`, `vf_filter.rs`, `video_filter.rs`.

### Scorers (`scorers/`)
- `phoenix_scorer.rs` — calls Phoenix ranking model for engagement scores
- `ranking_scorer.rs` — final ranking score assembly
- `weighted_scorer.rs` — weighted combination of action probabilities
- `oon_scorer.rs` — out-of-network score adjustment
- `author_diversity_scorer.rs` — author diversity penalty
- `vm_ranker.rs` — VM-based ranker integration

### Selectors (`selectors/`)
- `top_k_score_selector.rs` — selects top-K by final score
- `blender_selector.rs` — blends in- and out-of-network candidates

### Ads (`ads/`)
- `partition_organic_blender.rs` — injects ad slots among organic posts
- `safe_gap_blender.rs` — enforces brand-safety gaps
- `util.rs` — shared ad utilities

### Side Effects (`side_effects/`)
Fire-and-forget actions after response: Kafka publishing, cache writes, stats logging, served history updates, experiment logging.

### Models (`models/`)
Shared structs: `candidate.rs`, `candidate_features.rs`, `user_features.rs`, `brand_safety.rs`, `query.rs`, `in_network_reply.rs`.
