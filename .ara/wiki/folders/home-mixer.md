# home-mixer: Folder Guide

## Role

Project folder using Rust.

## Detected Stack

Rust

## Key Definitions

**`home-mixer/ads/mod.rs`**: fn blend_inner(&self, scored_posts: Vec<ScoredPost>, ads: Vec<AdIndexInfo>) -> V; fn blend(&self, scored_posts: Vec<ScoredPost>, ads: Vec<AdIndexInfo>) -> Vec<Fee

**`home-mixer/ads/partition_organic_blender.rs`**: pub struct PartitionOrganicAdsBlender;; fn blend_inner(&self, scored_posts: Vec<ScoredPost>, ads: Vec<AdIndexInfo>) -> V

**`home-mixer/ads/safe_gap_blender.rs`**: pub struct SafeGapAdsBlender;; fn blend_inner(&self, scored_posts: Vec<ScoredPost>, ads: Vec<AdIndexInfo>) -> V

## Important Files

- `home-mixer/ads/mod.rs#1-180`
- `home-mixer/ads/partition_organic_blender.rs#1-180`
- `home-mixer/ads/safe_gap_blender.rs#1-180`
- `home-mixer/ads/util.rs#1-180`
- `home-mixer/candidate_hydrators/ads_brand_safety_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/ads_brand_safety_vf_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/blocked_by_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/core_data_candidate_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/engagement_counts_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/filtered_topics_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/following_replied_users_hydrator.rs#1-180`

## What To Read First

1. `home-mixer/ads/mod.rs#1-180`
2. `home-mixer/ads/partition_organic_blender.rs#1-180`
3. `home-mixer/ads/safe_gap_blender.rs#1-180`
4. `home-mixer/ads/util.rs#1-180`
5. `home-mixer/candidate_hydrators/ads_brand_safety_hydrator.rs#1-180`
6. `home-mixer/candidate_hydrators/ads_brand_safety_vf_hydrator.rs#1-180`
7. `home-mixer/candidate_hydrators/blocked_by_hydrator.rs#1-180`
8. `home-mixer/candidate_hydrators/core_data_candidate_hydrator.rs#1-180`

## Sources

- `home-mixer/ads/mod.rs#1-180`
- `home-mixer/ads/partition_organic_blender.rs#1-180`
- `home-mixer/ads/safe_gap_blender.rs#1-180`
- `home-mixer/ads/util.rs#1-180`
- `home-mixer/candidate_hydrators/ads_brand_safety_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/ads_brand_safety_vf_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/blocked_by_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/core_data_candidate_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/engagement_counts_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/filtered_topics_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/following_replied_users_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/gizmoduck_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/has_media_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/in_network_candidate_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/language_code_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/mod.rs#1-180`
- `home-mixer/candidate_hydrators/mutual_follow_jaccard_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/quote_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/subscription_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/tweet_type_metrics_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/vf_candidate_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/video_duration_candidate_hydrator.rs#1-180`
- `home-mixer/candidate_pipeline/candidate.rs#1-180`
- `home-mixer/candidate_pipeline/candidate_features.rs#1-180`
- `home-mixer/candidate_pipeline/for_you_candidate_pipeline.rs#1-180`
- `home-mixer/candidate_pipeline/mod.rs#1-180`
- `home-mixer/candidate_pipeline/phoenix_candidate_pipeline.rs#1-180`
- `home-mixer/candidate_pipeline/query.rs#1-180`
- `home-mixer/candidate_pipeline/query_features.rs#1-180`
- `home-mixer/filters/age_filter.rs#1-180`
- `home-mixer/filters/ancillary_vf_filter.rs#1-180`
- `home-mixer/filters/author_socialgraph_filter.rs#1-180`
- `home-mixer/filters/core_data_hydration_filter.rs#1-180`
- `home-mixer/filters/dedup_conversation_filter.rs#1-180`
- `home-mixer/filters/drop_duplicates_filter.rs#1-180`
- `home-mixer/filters/ineligible_subscription_filter.rs#1-180`
- `home-mixer/filters/mod.rs#1-180`
- `home-mixer/filters/muted_keyword_filter.rs#1-180`
- `home-mixer/filters/new_user_topic_ids_filter.rs#1-180`
- `home-mixer/filters/previously_seen_posts_backup_filter.rs#1-180`
- `home-mixer/filters/previously_seen_posts_filter.rs#1-180`
- `home-mixer/filters/previously_served_posts_filter.rs#1-180`
- `home-mixer/filters/retweet_deduplication_filter.rs#1-180`
- `home-mixer/filters/self_tweet_filter.rs#1-180`
- `home-mixer/filters/topic_ids_filter.rs#1-180`
- `home-mixer/filters/vf_filter.rs#1-180`
- `home-mixer/filters/video_filter.rs#1-180`
- `home-mixer/for_you_server.rs#1-180`
- `home-mixer/lib.rs#1-180`
- `home-mixer/main.rs#1-180`
- `home-mixer/models/brand_safety.rs#1-180`
- `home-mixer/models/candidate.rs#1-180`
- `home-mixer/models/candidate_features.rs#1-180`
- `home-mixer/models/in_network_reply.rs#1-180`
- `home-mixer/models/mod.rs#1-180`
- `home-mixer/models/query.rs#1-180`
- `home-mixer/models/user_features.rs#1-180`
- `home-mixer/query_hydrators/blocked_user_ids_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/cached_posts_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/followed_grok_topics_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/followed_starter_packs_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/followed_user_ids_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/impressed_posts_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/impression_bloom_filter_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/inferred_grok_topics_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/ip_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/mod.rs#1-180`
- `home-mixer/query_hydrators/muted_user_ids_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/mutual_follow_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/past_request_timestamps_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/retrieval_sequence_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/scoring_sequence_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/served_history_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/subscribed_user_ids_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/user_action_seq_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/user_demographics_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/user_features_query_hydrator.rs#1-180`
- `home-mixer/query_hydrators/user_inferred_gender_query_hydrator.rs#1-180`
- `home-mixer/scored_posts_server.rs#1-180`
- `home-mixer/scorers/author_diversity_scorer.rs#1-180`
- `home-mixer/scorers/mod.rs#1-180`
- `home-mixer/scorers/oon_scorer.rs#1-180`
- `home-mixer/scorers/phoenix_scorer.rs#1-180`
- `home-mixer/scorers/ranking_scorer.rs#1-180`
- `home-mixer/scorers/vm_ranker.rs#1-180`
- `home-mixer/scorers/weighted_scorer.rs#1-180`
- `home-mixer/selectors/blender_selector.rs#1-180`
- `home-mixer/selectors/mod.rs#1-180`
- `home-mixer/selectors/top_k_score_selector.rs#1-180`
- `home-mixer/server.rs#1-180`
- `home-mixer/side_effects/ads_injection_logging_side_effect.rs#1-180`
- `home-mixer/side_effects/cache_request_info_side_effect.rs#1-180`
- `home-mixer/side_effects/client_events_kafka_side_effect.rs#1-180`
- `home-mixer/side_effects/for_you_response_stats_side_effect.rs#1-180`
- `home-mixer/side_effects/mod.rs#1-180`
- `home-mixer/side_effects/mutual_follow_stats_side_effect.rs#1-180`
- `home-mixer/side_effects/phoenix_experiments_side_effect.rs#1-180`
- `home-mixer/side_effects/phoenix_request_cache_side_effect.rs#1-180`
- `home-mixer/side_effects/publish_seen_ids_to_kafka_side_effect.rs#1-180`
- `home-mixer/side_effects/redis_post_candidate_cache_side_effect.rs#1-180`
- `home-mixer/side_effects/reranking_kafka_side_effect.rs#1-180`
- `home-mixer/side_effects/scored_stats_side_effect.rs#1-180`
- `home-mixer/side_effects/served_candidates_kafka_side_effect.rs#1-180`
- `home-mixer/side_effects/truncate_served_history_side_effect.rs#1-180`
- `home-mixer/side_effects/update_past_request_timestamps_side_effect.rs#1-180`
- `home-mixer/side_effects/update_served_history_side_effect.rs#1-180`
- `home-mixer/sources/ads_source.rs#1-180`
- `home-mixer/sources/cached_posts_source.rs#1-180`
- `home-mixer/sources/mod.rs#1-180`
- `home-mixer/sources/phoenix_moe_source.rs#1-180`
- `home-mixer/sources/phoenix_source.rs#1-180`
- `home-mixer/sources/phoenix_topics_source.rs#1-180`
- `home-mixer/sources/prompts_source.rs#1-180`
- `home-mixer/sources/push_to_home_source.rs#1-180`
- `home-mixer/sources/scored_posts_source.rs#1-180`
- `home-mixer/sources/thunder_source.rs#1-180`
- `home-mixer/sources/tweet_mixer_source.rs#1-180`
- `home-mixer/sources/who_to_follow_source.rs#1-180`

Wiki regenerated from commit `2d2d87b`.
