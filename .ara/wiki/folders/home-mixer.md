# home-mixer: Folder Guide

## Role

Project folder using Rust.

## Detected Stack

Rust

## Key Definitions

**`home-mixer/ads/partition_organic_blender.rs`**: pub struct PartitionOrganicAdsBlender;; impl AdsBlender for PartitionOrganicAdsBlender {; fn emit_enforcement_metrics(bsr_drop: u64, bsr_ok: u64, handle_drop: u64, keyword_drop: u64) {

**`home-mixer/ads/safe_gap_blender.rs`**: pub struct SafeGapAdsBlender;; impl AdsBlender for SafeGapAdsBlender {

**`home-mixer/candidate_hydrators/ads_brand_safety_hydrator.rs`**: pub struct CachedBrandSafety {; pub struct AdsBrandSafetyHydrator {; impl AdsBrandSafetyHydrator {

**`home-mixer/candidate_hydrators/ads_brand_safety_vf_hydrator.rs`**: pub struct AdsBrandSafetyVfHydrator {; impl Hydrator<ScoredPostsQuery, PostCandidate> for AdsBrandSafetyVfHydrator {

**`home-mixer/candidate_hydrators/blocked_by_hydrator.rs`**: pub struct BlockedByHydrator {; impl BlockedByHydrator {; impl Hydrator<ScoredPostsQuery, PostCandidate> for BlockedByHydrator {

**`home-mixer/candidate_hydrators/core_data_candidate_hydrator.rs`**: pub struct CoreDataCandidateHydrator {; impl CoreDataCandidateHydrator {; impl CachedHydrator<ScoredPostsQuery, PostCandidate> for CoreDataCandidateHydrator {

## Important Files

- `home-mixer/ads/mod.rs#1-180`
- `home-mixer/ads/partition_organic_blender.rs#1-180`
- `home-mixer/ads/safe_gap_blender.rs#1-180`
- `home-mixer/ads/util.rs#1-180`
- `home-mixer/candidate_hydrators/ads_brand_safety_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/ads_brand_safety_vf_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/blocked_by_hydrator.rs#1-180`
- `home-mixer/candidate_hydrators/core_data_candidate_hydrator.rs#1-180`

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
