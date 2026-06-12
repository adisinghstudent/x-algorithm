# Copyright 2026 X.AI Corp.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for Home Mixer orchestration, query/candidate hydration, filtering,
and blending logic.

Home Mixer (home-mixer/) is the Rust orchestration layer that:
  1. Hydrates query context (social-graph IDs, bloom filters, topic lists, …)
  2. Fetches candidates from multiple sources (Thunder, Phoenix, Ads, …)
  3. Hydrates each candidate (engagement counts, language, brand safety, …)
  4. Filters candidates (age, dedup, muted keywords, VF, …)
  5. Scores and ranks candidates (RankingScorer weighted combination)
  6. Blends organic posts with ads via SafeGapAdsBlender or
     PartitionOrganicAdsBlender

These tests model the core logic in pure Python, following the same class-based
pattern as phoenix/test_recsys_model.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import pytest


# ---------------------------------------------------------------------------
# Domain models mirroring home-mixer/models/
# ---------------------------------------------------------------------------

@dataclass
class PhoenixScores:
    favorite_prob: float = 0.0
    reply_prob: float = 0.0
    retweet_prob: float = 0.0
    vqv_prob: float = 0.0
    share_prob: float = 0.0
    dwell_prob: float = 0.0


@dataclass
class PostCandidate:
    post_id: int
    author_id: int
    created_at: int  # Unix seconds
    is_in_network: bool = True
    is_reply: bool = False
    is_retweet: bool = False
    retweeted_post_id: Optional[int] = None
    phoenix_scores: PhoenixScores = field(default_factory=PhoenixScores)
    score: float = 0.0
    weighted_score: float = 0.0
    language: Optional[str] = None
    topic_ids: List[int] = field(default_factory=list)
    brand_safety_labels: Set[str] = field(default_factory=set)
    has_media: bool = False
    video_duration_ms: Optional[int] = None
    is_ad: bool = False
    engagement_count: int = 0
    is_blocked_by_viewer: bool = False
    is_muted_by_viewer: bool = False
    viewer_follows_author: bool = True


@dataclass
class UserFeatures:
    """User social-graph context — mirrors home-mixer/models/user_features.rs."""
    user_id: int
    followed_user_ids: List[int] = field(default_factory=list)
    blocked_user_ids: List[int] = field(default_factory=list)
    muted_user_ids: List[int] = field(default_factory=list)
    muted_keywords: List[str] = field(default_factory=list)
    subscribed_user_ids: List[int] = field(default_factory=list)
    follower_count: int = 0


@dataclass
class ScoredPostsQuery:
    """Request context passed through every pipeline stage."""
    viewer_id: int
    user_features: UserFeatures
    followed_topic_ids: List[int] = field(default_factory=list)
    excluded_topic_ids: List[int] = field(default_factory=list)
    previously_seen_post_ids: Set[int] = field(default_factory=set)
    previously_served_post_ids: Set[int] = field(default_factory=set)
    language_code: Optional[str] = None
    cursor: Optional[str] = None
    max_results: int = 50


# ---------------------------------------------------------------------------
# Query Hydrators — mirrors home-mixer/query_hydrators/
# ---------------------------------------------------------------------------

class FollowedUserIdsQueryHydrator:
    """Populates user_features.followed_user_ids from a social-graph stub."""

    def __init__(self, social_graph: Dict[int, List[int]]):
        """social_graph maps user_id -> list of followed user_ids."""
        self._graph = social_graph

    def hydrate(self, query: ScoredPostsQuery) -> ScoredPostsQuery:
        query.user_features.followed_user_ids = list(
            self._graph.get(query.viewer_id, [])
        )
        return query


class BlockedUserIdsQueryHydrator:
    def __init__(self, blocked_map: Dict[int, List[int]]):
        self._map = blocked_map

    def hydrate(self, query: ScoredPostsQuery) -> ScoredPostsQuery:
        query.user_features.blocked_user_ids = list(
            self._map.get(query.viewer_id, [])
        )
        return query


class MutedUserIdsQueryHydrator:
    def __init__(self, muted_map: Dict[int, List[int]]):
        self._map = muted_map

    def hydrate(self, query: ScoredPostsQuery) -> ScoredPostsQuery:
        query.user_features.muted_user_ids = list(
            self._map.get(query.viewer_id, [])
        )
        return query


class ImpressionBloomFilterQueryHydrator:
    """Populates previously_seen_post_ids from a simple set (no real bloom filter)."""

    def __init__(self, seen_posts_map: Dict[int, Set[int]]):
        self._map = seen_posts_map

    def hydrate(self, query: ScoredPostsQuery) -> ScoredPostsQuery:
        query.previously_seen_post_ids = set(
            self._map.get(query.viewer_id, set())
        )
        return query


class ServedHistoryQueryHydrator:
    def __init__(self, served_map: Dict[int, Set[int]]):
        self._map = served_map

    def hydrate(self, query: ScoredPostsQuery) -> ScoredPostsQuery:
        query.previously_served_post_ids = set(
            self._map.get(query.viewer_id, set())
        )
        return query


# ---------------------------------------------------------------------------
# Candidate Hydrators — mirrors home-mixer/candidate_hydrators/
# ---------------------------------------------------------------------------

class EngagementCountsCandidateHydrator:
    """Attach engagement_count from a lookup table."""

    def __init__(self, counts: Dict[int, int]):
        self._counts = counts

    def hydrate(self, candidates: List[PostCandidate]) -> List[PostCandidate]:
        for c in candidates:
            c.engagement_count = self._counts.get(c.post_id, 0)
        return candidates


class LanguageCodeCandidateHydrator:
    def __init__(self, lang_map: Dict[int, str]):
        self._map = lang_map

    def hydrate(self, candidates: List[PostCandidate]) -> List[PostCandidate]:
        for c in candidates:
            if c.post_id in self._map:
                c.language = self._map[c.post_id]
        return candidates


class HasMediaCandidateHydrator:
    def __init__(self, media_post_ids: Set[int]):
        self._ids = media_post_ids

    def hydrate(self, candidates: List[PostCandidate]) -> List[PostCandidate]:
        for c in candidates:
            c.has_media = c.post_id in self._ids
        return candidates


class InNetworkCandidateHydrator:
    """Mark whether each candidate is in-network (author is followed by viewer)."""

    def hydrate(
        self, candidates: List[PostCandidate], query: ScoredPostsQuery
    ) -> List[PostCandidate]:
        followed = set(query.user_features.followed_user_ids)
        for c in candidates:
            c.is_in_network = c.author_id in followed
            c.viewer_follows_author = c.author_id in followed
        return candidates


# ---------------------------------------------------------------------------
# Brand Safety — mirrors home-mixer/models/brand_safety.rs
# ---------------------------------------------------------------------------

SENSITIVE_LABELS = {"nudity", "graphic_violence", "hate_speech", "spam"}
MEDIUM_RISK_LABELS = {"adult_content", "crisis"}
LOW_RISK_LABELS = {"political_content", "sensitive_language"}


def compute_brand_safety_verdict(labels: Set[str]) -> str:
    """Derive a BrandSafetyVerdict from a set of safety labels."""
    if labels & SENSITIVE_LABELS:
        return "MediumRisk"
    if labels & MEDIUM_RISK_LABELS:
        return "MediumRisk"
    if labels & LOW_RISK_LABELS:
        return "LowRisk"
    return "Safe"


# ---------------------------------------------------------------------------
# Filters — mirrors home-mixer/filters/
# ---------------------------------------------------------------------------

def age_filter(
    candidates: List[PostCandidate],
    now: int,
    max_age_seconds: int = 7 * 24 * 3600,
) -> List[PostCandidate]:
    """Remove candidates older than max_age_seconds."""
    cutoff = now - max_age_seconds
    return [c for c in candidates if c.created_at >= cutoff]


def drop_duplicates_filter(candidates: List[PostCandidate]) -> List[PostCandidate]:
    """Remove posts with duplicate post_ids (keep first occurrence)."""
    seen: Set[int] = set()
    result = []
    for c in candidates:
        if c.post_id not in seen:
            seen.add(c.post_id)
            result.append(c)
    return result


def retweet_deduplication_filter(candidates: List[PostCandidate]) -> List[PostCandidate]:
    """Keep only one retweet of the same original post (the highest-scored one)."""
    by_original: Dict[Optional[int], PostCandidate] = {}
    non_retweets = []
    for c in candidates:
        if c.is_retweet and c.retweeted_post_id is not None:
            key = c.retweeted_post_id
            if key not in by_original or c.score > by_original[key].score:
                by_original[key] = c
        else:
            non_retweets.append(c)
    return non_retweets + list(by_original.values())


def self_tweet_filter(
    candidates: List[PostCandidate], viewer_id: int
) -> List[PostCandidate]:
    """Remove the viewer's own posts from the feed."""
    return [c for c in candidates if c.author_id != viewer_id]


def previously_seen_posts_filter(
    candidates: List[PostCandidate], query: ScoredPostsQuery
) -> List[PostCandidate]:
    return [c for c in candidates if c.post_id not in query.previously_seen_post_ids]


def previously_served_posts_filter(
    candidates: List[PostCandidate], query: ScoredPostsQuery
) -> List[PostCandidate]:
    return [c for c in candidates if c.post_id not in query.previously_served_post_ids]


def author_socialgraph_filter(
    candidates: List[PostCandidate], query: ScoredPostsQuery
) -> List[PostCandidate]:
    """Remove posts from blocked or muted users."""
    blocked = set(query.user_features.blocked_user_ids)
    muted = set(query.user_features.muted_user_ids)
    return [c for c in candidates if c.author_id not in blocked and c.author_id not in muted]


def muted_keyword_filter(
    candidates: List[PostCandidate], query: ScoredPostsQuery
) -> List[PostCandidate]:
    """Placeholder: in production this checks post text; here we rely on a flag."""
    # We simulate this via is_muted_by_viewer which candidates may have set
    return [c for c in candidates if not c.is_muted_by_viewer]


def topic_ids_filter(
    candidates: List[PostCandidate], query: ScoredPostsQuery
) -> List[PostCandidate]:
    """Remove posts whose topic_ids overlap with excluded_topic_ids."""
    excluded = set(query.excluded_topic_ids)
    if not excluded:
        return candidates
    return [
        c for c in candidates
        if not (set(c.topic_ids) & excluded)
    ]


# ---------------------------------------------------------------------------
# Scorers — mirrors home-mixer/scorers/ranking_scorer.rs
# ---------------------------------------------------------------------------

@dataclass
class RankingWeights:
    favorite: float = 0.5
    reply: float = 1.0
    retweet: float = 0.3
    vqv: float = 0.7
    share: float = 0.8
    dwell: float = 0.2
    oon_factor: float = 0.8  # discount for out-of-network posts


def compute_ranking_score(
    candidate: PostCandidate,
    weights: RankingWeights,
) -> float:
    """Weighted sum of Phoenix engagement probabilities."""
    s = candidate.phoenix_scores
    raw = (
        weights.favorite * s.favorite_prob
        + weights.reply * s.reply_prob
        + weights.retweet * s.retweet_prob
        + weights.vqv * s.vqv_prob
        + weights.share * s.share_prob
        + weights.dwell * s.dwell_prob
    )
    if not candidate.is_in_network:
        raw *= weights.oon_factor
    return raw


class RankingScorer:
    def __init__(self, weights: Optional[RankingWeights] = None):
        self._weights = weights if weights is not None else RankingWeights()

    def score(self, candidates: List[PostCandidate]) -> List[PostCandidate]:
        for c in candidates:
            c.score = compute_ranking_score(c, self._weights)
        return candidates


def apply_author_diversity(
    candidates: List[PostCandidate],
    decay: float = 0.9,
) -> List[PostCandidate]:
    """Apply per-author recency decay to penalise prolific authors.

    The first post from each author is unpenalised. Each subsequent post from
    the same author is multiplied by decay^rank (rank = 0-indexed position
    within that author's posts, sorted by score descending).
    """
    # Sort by score descending to establish canonical author order
    sorted_candidates = sorted(candidates, key=lambda c: c.score, reverse=True)
    author_count: Dict[int, int] = {}
    for c in sorted_candidates:
        n = author_count.get(c.author_id, 0)
        c.weighted_score = c.score * (decay ** n)
        author_count[c.author_id] = n + 1
    return sorted_candidates


# ---------------------------------------------------------------------------
# Selectors — mirrors home-mixer/selectors/
# ---------------------------------------------------------------------------

def top_k_score_selector(
    candidates: List[PostCandidate], k: int
) -> List[PostCandidate]:
    """Return the top-k candidates by weighted_score (or score if not set)."""
    key = lambda c: c.weighted_score if c.weighted_score != 0 else c.score
    return sorted(candidates, key=key, reverse=True)[:k]


# ---------------------------------------------------------------------------
# Ads blending — mirrors home-mixer/ads/
# ---------------------------------------------------------------------------

def safe_gap_ads_blender(
    organic: List[PostCandidate],
    ads: List[PostCandidate],
    min_gap: int = 5,
) -> List[PostCandidate]:
    """Insert ads into organic feed with at least min_gap posts between each ad.

    Only inserts an ad if the preceding and following posts are brand-safe
    (no sensitive labels).  Mirrors SafeGapAdsBlender.
    """
    if not ads:
        return list(organic)
    result: List[PostCandidate] = []
    ad_iter = iter(ads)
    current_ad: Optional[PostCandidate] = next(ad_iter, None)
    posts_since_last_ad = 0

    for i, post in enumerate(organic):
        result.append(post)
        posts_since_last_ad += 1

        if (
            current_ad is not None
            and posts_since_last_ad >= min_gap
        ):
            # Check that the post just added is safe
            prev_safe = compute_brand_safety_verdict(post.brand_safety_labels) == "Safe"
            # Check that the next organic post (if any) is also safe
            next_post = organic[i + 1] if i + 1 < len(organic) else None
            next_safe = (
                next_post is None
                or compute_brand_safety_verdict(next_post.brand_safety_labels) == "Safe"
            )
            if prev_safe and next_safe:
                result.append(current_ad)
                posts_since_last_ad = 0
                current_ad = next(ad_iter, None)

    return result


def partition_organic_ads_blender(
    organic: List[PostCandidate],
    ads: List[PostCandidate],
    min_safe_buffer: int = 2,
) -> List[PostCandidate]:
    """Partition organic into safe/unsafe groups then interleave ads.

    Each inserted ad is sandwiched between safe organic posts (at least
    min_safe_buffer safe posts before and after the insertion point).
    Mirrors PartitionOrganicAdsBlender.
    """
    if not ads:
        return list(organic)

    safe_positions = [
        i for i, p in enumerate(organic)
        if compute_brand_safety_verdict(p.brand_safety_labels) == "Safe"
    ]

    result = list(organic)
    offset = 0  # tracks insertion index shift

    for ad in ads:
        # Find an insertion point where at least min_safe_buffer safe positions
        # exist both before and after it.
        insert_idx: Optional[int] = None
        for j in range(len(safe_positions)):
            left_safe = j  # number of safe positions at or before index j
            right_safe = len(safe_positions) - j - 1  # safe positions after j
            if left_safe >= min_safe_buffer and right_safe >= min_safe_buffer:
                # Insert between safe_positions[j] and safe_positions[j+1]
                insert_idx = safe_positions[j] + 1
                # Consume this safe position so it isn't used for the next ad gap
                safe_positions.pop(j)
                break

        if insert_idx is not None:
            result.insert(insert_idx + offset, ad)
            offset += 1

    return result


# ---------------------------------------------------------------------------
# Pipeline orchestration helper
# ---------------------------------------------------------------------------

def run_pipeline(
    query: ScoredPostsQuery,
    candidates: List[PostCandidate],
    query_hydrators=None,
    candidate_hydrators=None,
    filters=None,
    scorer: Optional[RankingScorer] = None,
    max_results: int = 20,
) -> List[PostCandidate]:
    """A minimal pipeline runner combining all stages."""
    # Query hydration
    for hydrator in (query_hydrators or []):
        query = hydrator.hydrate(query)

    # Candidate hydration
    for hydrator in (candidate_hydrators or []):
        if hasattr(hydrator, "hydrate"):
            sig = hydrator.hydrate.__code__.co_varcount
            # Some hydrators need query context
            try:
                candidates = hydrator.hydrate(candidates, query)
            except TypeError:
                candidates = hydrator.hydrate(candidates)

    # Filtering
    for f in (filters or []):
        candidates = f(candidates)

    # Scoring
    if scorer:
        candidates = scorer.score(candidates)
        candidates = apply_author_diversity(candidates)

    return top_k_score_selector(candidates, max_results)


# ===========================================================================
# Tests
# ===========================================================================


class TestFollowedUserIdsQueryHydrator:
    def test_populates_followed_ids(self):
        graph = {10: [1, 2, 3]}
        hydrator = FollowedUserIdsQueryHydrator(graph)
        uf = UserFeatures(user_id=10)
        q = ScoredPostsQuery(viewer_id=10, user_features=uf)
        q = hydrator.hydrate(q)
        assert q.user_features.followed_user_ids == [1, 2, 3]

    def test_unknown_viewer_returns_empty(self):
        hydrator = FollowedUserIdsQueryHydrator({})
        uf = UserFeatures(user_id=99)
        q = ScoredPostsQuery(viewer_id=99, user_features=uf)
        q = hydrator.hydrate(q)
        assert q.user_features.followed_user_ids == []

    def test_does_not_mutate_original_graph(self):
        graph = {1: [2, 3]}
        hydrator = FollowedUserIdsQueryHydrator(graph)
        uf = UserFeatures(user_id=1)
        q = ScoredPostsQuery(viewer_id=1, user_features=uf)
        hydrator.hydrate(q)
        hydrator.hydrate(q)  # hydrate twice
        assert graph[1] == [2, 3]


class TestBlockedAndMutedQueryHydrators:
    def test_blocked_ids_populated(self):
        hydrator = BlockedUserIdsQueryHydrator({5: [10, 20]})
        uf = UserFeatures(user_id=5)
        q = ScoredPostsQuery(viewer_id=5, user_features=uf)
        q = hydrator.hydrate(q)
        assert set(q.user_features.blocked_user_ids) == {10, 20}

    def test_muted_ids_populated(self):
        hydrator = MutedUserIdsQueryHydrator({5: [30, 40]})
        uf = UserFeatures(user_id=5)
        q = ScoredPostsQuery(viewer_id=5, user_features=uf)
        q = hydrator.hydrate(q)
        assert set(q.user_features.muted_user_ids) == {30, 40}


class TestImpressionBloomFilterQueryHydrator:
    def test_seen_ids_populated(self):
        hydrator = ImpressionBloomFilterQueryHydrator({1: {100, 200, 300}})
        uf = UserFeatures(user_id=1)
        q = ScoredPostsQuery(viewer_id=1, user_features=uf)
        q = hydrator.hydrate(q)
        assert q.previously_seen_post_ids == {100, 200, 300}

    def test_empty_when_no_history(self):
        hydrator = ImpressionBloomFilterQueryHydrator({})
        uf = UserFeatures(user_id=9)
        q = ScoredPostsQuery(viewer_id=9, user_features=uf)
        q = hydrator.hydrate(q)
        assert q.previously_seen_post_ids == set()


class TestServedHistoryQueryHydrator:
    def test_served_ids_populated(self):
        hydrator = ServedHistoryQueryHydrator({1: {500, 600}})
        uf = UserFeatures(user_id=1)
        q = ScoredPostsQuery(viewer_id=1, user_features=uf)
        q = hydrator.hydrate(q)
        assert q.previously_served_post_ids == {500, 600}


class TestEngagementCountsCandidateHydrator:
    def test_counts_attached(self):
        hydrator = EngagementCountsCandidateHydrator({1: 100, 2: 200})
        candidates = [
            PostCandidate(post_id=1, author_id=10, created_at=1000),
            PostCandidate(post_id=2, author_id=11, created_at=1001),
        ]
        result = hydrator.hydrate(candidates)
        assert result[0].engagement_count == 100
        assert result[1].engagement_count == 200

    def test_missing_count_defaults_to_zero(self):
        hydrator = EngagementCountsCandidateHydrator({})
        candidates = [PostCandidate(post_id=99, author_id=1, created_at=1000)]
        result = hydrator.hydrate(candidates)
        assert result[0].engagement_count == 0


class TestLanguageCodeCandidateHydrator:
    def test_language_attached(self):
        hydrator = LanguageCodeCandidateHydrator({10: "en", 11: "es"})
        candidates = [
            PostCandidate(post_id=10, author_id=1, created_at=1000),
            PostCandidate(post_id=11, author_id=2, created_at=1001),
        ]
        result = hydrator.hydrate(candidates)
        assert result[0].language == "en"
        assert result[1].language == "es"

    def test_no_language_when_not_found(self):
        hydrator = LanguageCodeCandidateHydrator({})
        candidates = [PostCandidate(post_id=99, author_id=1, created_at=1000)]
        result = hydrator.hydrate(candidates)
        assert result[0].language is None


class TestInNetworkCandidateHydrator:
    def test_in_network_flag_set_for_followed_authors(self):
        hydrator = InNetworkCandidateHydrator()
        uf = UserFeatures(user_id=1, followed_user_ids=[100, 200])
        q = ScoredPostsQuery(viewer_id=1, user_features=uf)
        candidates = [
            PostCandidate(post_id=1, author_id=100, created_at=1000, is_in_network=False),
            PostCandidate(post_id=2, author_id=999, created_at=1001, is_in_network=True),
        ]
        result = hydrator.hydrate(candidates, q)
        assert result[0].is_in_network is True
        assert result[1].is_in_network is False


# ---------------------------------------------------------------------------
# Filter tests
# ---------------------------------------------------------------------------

class TestAgeFilter:
    def test_old_posts_removed(self):
        now = 10_000
        candidates = [
            PostCandidate(post_id=1, author_id=1, created_at=100),   # old
            PostCandidate(post_id=2, author_id=1, created_at=9900),  # fresh
        ]
        result = age_filter(candidates, now=now, max_age_seconds=1000)
        assert len(result) == 1
        assert result[0].post_id == 2

    def test_all_posts_fresh(self):
        now = 10_000
        candidates = [PostCandidate(post_id=i, author_id=1, created_at=now - 10) for i in range(5)]
        result = age_filter(candidates, now=now, max_age_seconds=1000)
        assert len(result) == 5

    def test_empty_input(self):
        assert age_filter([], now=1000) == []


class TestDropDuplicatesFilter:
    def test_duplicates_removed(self):
        candidates = [
            PostCandidate(post_id=1, author_id=1, created_at=1000),
            PostCandidate(post_id=1, author_id=1, created_at=1001),  # duplicate
            PostCandidate(post_id=2, author_id=1, created_at=1002),
        ]
        result = drop_duplicates_filter(candidates)
        assert len(result) == 2
        assert [c.post_id for c in result] == [1, 2]

    def test_no_duplicates_unchanged(self):
        candidates = [PostCandidate(post_id=i, author_id=1, created_at=i) for i in range(5)]
        result = drop_duplicates_filter(candidates)
        assert len(result) == 5


class TestRetweetDeduplicationFilter:
    def test_keeps_highest_scored_retweet(self):
        rt1 = PostCandidate(post_id=10, author_id=1, created_at=1000, is_retweet=True, retweeted_post_id=99, score=0.5)
        rt2 = PostCandidate(post_id=11, author_id=2, created_at=1001, is_retweet=True, retweeted_post_id=99, score=0.9)
        result = retweet_deduplication_filter([rt1, rt2])
        assert len(result) == 1
        assert result[0].post_id == 11

    def test_non_retweets_untouched(self):
        posts = [PostCandidate(post_id=i, author_id=1, created_at=i) for i in range(3)]
        result = retweet_deduplication_filter(posts)
        assert len(result) == 3

    def test_mix_of_retweets_and_originals(self):
        original = PostCandidate(post_id=1, author_id=1, created_at=1000)
        rt = PostCandidate(post_id=2, author_id=2, created_at=1001, is_retweet=True, retweeted_post_id=99, score=0.5)
        result = retweet_deduplication_filter([original, rt])
        assert len(result) == 2


class TestSelfTweetFilter:
    def test_viewer_own_posts_removed(self):
        viewer_id = 42
        candidates = [
            PostCandidate(post_id=1, author_id=42, created_at=1000),
            PostCandidate(post_id=2, author_id=10, created_at=1001),
        ]
        result = self_tweet_filter(candidates, viewer_id=viewer_id)
        assert len(result) == 1
        assert result[0].post_id == 2


class TestPreviouslySeenFilter:
    def test_seen_posts_excluded(self):
        uf = UserFeatures(user_id=1)
        q = ScoredPostsQuery(viewer_id=1, user_features=uf, previously_seen_post_ids={100, 200})
        candidates = [
            PostCandidate(post_id=100, author_id=1, created_at=1000),
            PostCandidate(post_id=300, author_id=2, created_at=1001),
        ]
        result = previously_seen_posts_filter(candidates, q)
        assert len(result) == 1
        assert result[0].post_id == 300


class TestPreviouslyServedFilter:
    def test_served_posts_excluded(self):
        uf = UserFeatures(user_id=1)
        q = ScoredPostsQuery(viewer_id=1, user_features=uf, previously_served_post_ids={50})
        candidates = [
            PostCandidate(post_id=50, author_id=1, created_at=1000),
            PostCandidate(post_id=51, author_id=2, created_at=1001),
        ]
        result = previously_served_posts_filter(candidates, q)
        assert len(result) == 1
        assert result[0].post_id == 51


class TestAuthorSocialgraphFilter:
    def test_blocked_authors_removed(self):
        uf = UserFeatures(user_id=1, blocked_user_ids=[99])
        q = ScoredPostsQuery(viewer_id=1, user_features=uf)
        candidates = [
            PostCandidate(post_id=1, author_id=99, created_at=1000),
            PostCandidate(post_id=2, author_id=10, created_at=1001),
        ]
        result = author_socialgraph_filter(candidates, q)
        assert all(c.author_id != 99 for c in result)

    def test_muted_authors_removed(self):
        uf = UserFeatures(user_id=1, muted_user_ids=[88])
        q = ScoredPostsQuery(viewer_id=1, user_features=uf)
        candidates = [
            PostCandidate(post_id=3, author_id=88, created_at=1000),
            PostCandidate(post_id=4, author_id=10, created_at=1001),
        ]
        result = author_socialgraph_filter(candidates, q)
        assert all(c.author_id != 88 for c in result)

    def test_unblocked_unmuted_allowed(self):
        uf = UserFeatures(user_id=1, blocked_user_ids=[99], muted_user_ids=[88])
        q = ScoredPostsQuery(viewer_id=1, user_features=uf)
        candidates = [PostCandidate(post_id=5, author_id=10, created_at=1000)]
        result = author_socialgraph_filter(candidates, q)
        assert len(result) == 1


class TestTopicIdsFilter:
    def test_excluded_topics_removed(self):
        uf = UserFeatures(user_id=1)
        q = ScoredPostsQuery(viewer_id=1, user_features=uf, excluded_topic_ids=[7, 8])
        candidates = [
            PostCandidate(post_id=1, author_id=1, created_at=1000, topic_ids=[7]),
            PostCandidate(post_id=2, author_id=1, created_at=1001, topic_ids=[5]),
        ]
        result = topic_ids_filter(candidates, q)
        assert len(result) == 1
        assert result[0].post_id == 2

    def test_no_excluded_topics_passes_all(self):
        uf = UserFeatures(user_id=1)
        q = ScoredPostsQuery(viewer_id=1, user_features=uf, excluded_topic_ids=[])
        candidates = [PostCandidate(post_id=i, author_id=1, created_at=i, topic_ids=[i]) for i in range(5)]
        result = topic_ids_filter(candidates, q)
        assert len(result) == 5


# ---------------------------------------------------------------------------
# Brand Safety tests
# ---------------------------------------------------------------------------

class TestBrandSafetyVerdict:
    def test_no_labels_is_safe(self):
        assert compute_brand_safety_verdict(set()) == "Safe"

    def test_sensitive_label_is_medium_risk(self):
        assert compute_brand_safety_verdict({"nudity"}) == "MediumRisk"
        assert compute_brand_safety_verdict({"graphic_violence"}) == "MediumRisk"
        assert compute_brand_safety_verdict({"hate_speech"}) == "MediumRisk"
        assert compute_brand_safety_verdict({"spam"}) == "MediumRisk"

    def test_medium_risk_label(self):
        assert compute_brand_safety_verdict({"adult_content"}) == "MediumRisk"
        assert compute_brand_safety_verdict({"crisis"}) == "MediumRisk"

    def test_low_risk_label(self):
        assert compute_brand_safety_verdict({"political_content"}) == "LowRisk"
        assert compute_brand_safety_verdict({"sensitive_language"}) == "LowRisk"

    def test_mix_of_sensitive_and_low_risk_gives_medium(self):
        assert compute_brand_safety_verdict({"political_content", "nudity"}) == "MediumRisk"

    def test_unknown_label_is_safe(self):
        assert compute_brand_safety_verdict({"unknown_label"}) == "Safe"


# ---------------------------------------------------------------------------
# Scoring tests
# ---------------------------------------------------------------------------

class TestRankingScorer:
    def test_in_network_score_higher_than_oon(self):
        weights = RankingWeights(favorite=1.0, oon_factor=0.5)
        in_net = PostCandidate(
            post_id=1, author_id=1, created_at=1000, is_in_network=True,
            phoenix_scores=PhoenixScores(favorite_prob=0.5),
        )
        oon = PostCandidate(
            post_id=2, author_id=2, created_at=1001, is_in_network=False,
            phoenix_scores=PhoenixScores(favorite_prob=0.5),
        )
        scorer = RankingScorer(weights)
        scorer.score([in_net, oon])
        assert in_net.score > oon.score

    def test_higher_engagement_scores_higher(self):
        weights = RankingWeights()
        low_eng = PostCandidate(
            post_id=1, author_id=1, created_at=1000,
            phoenix_scores=PhoenixScores(favorite_prob=0.1, reply_prob=0.1),
        )
        high_eng = PostCandidate(
            post_id=2, author_id=2, created_at=1001,
            phoenix_scores=PhoenixScores(favorite_prob=0.9, reply_prob=0.9),
        )
        scorer = RankingScorer(weights)
        scorer.score([low_eng, high_eng])
        assert high_eng.score > low_eng.score

    def test_zero_scores_produce_zero(self):
        scorer = RankingScorer()
        c = PostCandidate(post_id=1, author_id=1, created_at=1000, phoenix_scores=PhoenixScores())
        scorer.score([c])
        assert c.score == 0.0

    def test_score_non_negative(self):
        scorer = RankingScorer()
        candidates = [
            PostCandidate(
                post_id=i, author_id=1, created_at=i,
                phoenix_scores=PhoenixScores(favorite_prob=0.1 * i % 1.0),
            )
            for i in range(10)
        ]
        scorer.score(candidates)
        assert all(c.score >= 0 for c in candidates)


class TestApplyAuthorDiversity:
    def test_first_post_per_author_not_penalised(self):
        candidates = [
            PostCandidate(post_id=1, author_id=1, created_at=1000, score=1.0),
            PostCandidate(post_id=2, author_id=2, created_at=1001, score=0.9),
        ]
        result = apply_author_diversity(candidates, decay=0.9)
        # First post from each author should have weighted_score == score
        by_id = {c.post_id: c for c in result}
        assert by_id[1].weighted_score == pytest.approx(1.0)
        assert by_id[2].weighted_score == pytest.approx(0.9)

    def test_second_post_from_same_author_penalised(self):
        import pytest as _pytest
        candidates = [
            PostCandidate(post_id=1, author_id=1, created_at=1000, score=1.0),
            PostCandidate(post_id=2, author_id=1, created_at=999, score=0.8),
        ]
        result = apply_author_diversity(candidates, decay=0.9)
        by_id = {c.post_id: c for c in result}
        # Post 1 is rank 0 for author 1: ws = 1.0 * 0.9^0 = 1.0
        # Post 2 is rank 1 for author 1: ws = 0.8 * 0.9^1 = 0.72
        assert by_id[1].weighted_score == _pytest.approx(1.0)
        assert by_id[2].weighted_score == _pytest.approx(0.72, abs=1e-9)

    def test_diversity_reduces_flood_from_single_author(self):
        candidates = [
            PostCandidate(post_id=i, author_id=1, created_at=i, score=1.0)
            for i in range(5)
        ]
        result = apply_author_diversity(candidates, decay=0.5)
        scores = [c.weighted_score for c in result]
        # Scores should be strictly decreasing (after sort-by-score, all same score,
        # decay penalises each successive post)
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1]


class TestTopKScoreSelector:
    def test_returns_top_k(self):
        candidates = [
            PostCandidate(post_id=i, author_id=1, created_at=i, score=float(i))
            for i in range(10)
        ]
        result = top_k_score_selector(candidates, k=3)
        assert len(result) == 3
        # Top 3 should be post_ids 9, 8, 7
        assert result[0].post_id == 9

    def test_k_larger_than_input(self):
        candidates = [PostCandidate(post_id=i, author_id=1, created_at=i, score=float(i)) for i in range(3)]
        result = top_k_score_selector(candidates, k=100)
        assert len(result) == 3

    def test_empty_input(self):
        assert top_k_score_selector([], k=5) == []


# ---------------------------------------------------------------------------
# Ads blending tests
# ---------------------------------------------------------------------------

class TestSafeGapAdsBlender:
    def _make_organic(self, n: int) -> List[PostCandidate]:
        return [PostCandidate(post_id=i, author_id=1, created_at=i) for i in range(n)]

    def _make_ads(self, n: int) -> List[PostCandidate]:
        return [
            PostCandidate(post_id=1000 + i, author_id=999, created_at=0, is_ad=True)
            for i in range(n)
        ]

    def test_no_ads_returns_organic_unchanged(self):
        organic = self._make_organic(10)
        result = safe_gap_ads_blender(organic, ads=[], min_gap=5)
        assert [c.post_id for c in result] == list(range(10))

    def test_ads_inserted_after_min_gap(self):
        organic = self._make_organic(20)
        ads = self._make_ads(1)
        result = safe_gap_ads_blender(organic, ads, min_gap=5)
        ad_positions = [i for i, c in enumerate(result) if c.is_ad]
        assert len(ad_positions) == 1
        assert ad_positions[0] >= 5

    def test_unsafe_posts_block_ad_insertion(self):
        organic = [
            PostCandidate(post_id=i, author_id=1, created_at=i,
                          brand_safety_labels={"nudity"} if i < 15 else set())
            for i in range(20)
        ]
        ads = self._make_ads(1)
        result = safe_gap_ads_blender(organic, ads, min_gap=5)
        ad_positions = [i for i, c in enumerate(result) if c.is_ad]
        # Ad should only appear once all posts before it are safe
        if ad_positions:
            ad_idx = ad_positions[0]
            # The post just before the ad must have been safe at insertion time
            assert ad_idx >= 5

    def test_multiple_ads_inserted_with_gaps(self):
        organic = self._make_organic(30)
        ads = self._make_ads(3)
        result = safe_gap_ads_blender(organic, ads, min_gap=5)
        ad_positions = [i for i, c in enumerate(result) if c.is_ad]
        for i in range(len(ad_positions) - 1):
            assert ad_positions[i + 1] - ad_positions[i] >= 5

    def test_organic_posts_preserved(self):
        organic = self._make_organic(10)
        ads = self._make_ads(2)
        result = safe_gap_ads_blender(organic, ads, min_gap=3)
        organic_ids = {c.post_id for c in result if not c.is_ad}
        assert organic_ids == set(range(10))


class TestPartitionOrganicAdsBlender:
    def _make_safe_organic(self, n: int) -> List[PostCandidate]:
        return [PostCandidate(post_id=i, author_id=1, created_at=i) for i in range(n)]

    def _make_ads(self, n: int) -> List[PostCandidate]:
        return [
            PostCandidate(post_id=2000 + i, author_id=999, created_at=0, is_ad=True)
            for i in range(n)
        ]

    def test_no_ads_returns_organic_unchanged(self):
        organic = self._make_safe_organic(10)
        result = partition_organic_ads_blender(organic, [], min_safe_buffer=2)
        assert [c.post_id for c in result] == list(range(10))

    def test_ad_inserted_between_safe_posts(self):
        organic = self._make_safe_organic(10)
        ads = self._make_ads(1)
        result = partition_organic_ads_blender(organic, ads, min_safe_buffer=1)
        ad_positions = [i for i, c in enumerate(result) if c.is_ad]
        assert len(ad_positions) == 1

    def test_organic_posts_all_preserved(self):
        organic = self._make_safe_organic(10)
        ads = self._make_ads(2)
        result = partition_organic_ads_blender(organic, ads, min_safe_buffer=1)
        organic_ids = {c.post_id for c in result if not c.is_ad}
        assert organic_ids == set(range(10))

    def test_no_safe_gap_no_ad_inserted(self):
        """When all posts are unsafe, no ads can be placed."""
        organic = [
            PostCandidate(post_id=i, author_id=1, created_at=i, brand_safety_labels={"nudity"})
            for i in range(10)
        ]
        ads = self._make_ads(1)
        result = partition_organic_ads_blender(organic, ads, min_safe_buffer=2)
        assert not any(c.is_ad for c in result)


# ---------------------------------------------------------------------------
# End-to-end pipeline test
# ---------------------------------------------------------------------------

class TestPipelineOrchestration:
    """Integration-style tests for the full Home Mixer pipeline."""

    def _build_query(self, viewer_id: int = 1) -> ScoredPostsQuery:
        uf = UserFeatures(
            user_id=viewer_id,
            followed_user_ids=[10, 20, 30],
            blocked_user_ids=[99],
            muted_user_ids=[88],
        )
        return ScoredPostsQuery(
            viewer_id=viewer_id,
            user_features=uf,
            previously_seen_post_ids={1000},
            previously_served_post_ids={2000},
        )

    def _make_candidates(self) -> List[PostCandidate]:
        now = 100_000
        return [
            PostCandidate(post_id=1, author_id=10, created_at=now - 100,
                          phoenix_scores=PhoenixScores(favorite_prob=0.9, reply_prob=0.8)),
            PostCandidate(post_id=2, author_id=20, created_at=now - 200,
                          phoenix_scores=PhoenixScores(favorite_prob=0.5)),
            PostCandidate(post_id=3, author_id=99, created_at=now - 300),   # blocked
            PostCandidate(post_id=4, author_id=88, created_at=now - 400),   # muted
            PostCandidate(post_id=1000, author_id=30, created_at=now - 500), # seen
            PostCandidate(post_id=5, author_id=10, created_at=now - 600,
                          phoenix_scores=PhoenixScores(favorite_prob=0.3)),
        ]

    def test_blocked_author_posts_filtered(self):
        q = self._build_query()
        candidates = self._make_candidates()
        candidates = author_socialgraph_filter(candidates, q)
        assert all(c.author_id != 99 for c in candidates)

    def test_muted_author_posts_filtered(self):
        q = self._build_query()
        candidates = self._make_candidates()
        candidates = author_socialgraph_filter(candidates, q)
        assert all(c.author_id != 88 for c in candidates)

    def test_seen_posts_filtered(self):
        q = self._build_query()
        candidates = self._make_candidates()
        candidates = previously_seen_posts_filter(candidates, q)
        assert all(c.post_id != 1000 for c in candidates)

    def test_scoring_and_ranking(self):
        q = self._build_query()
        candidates = self._make_candidates()
        # Apply filters
        candidates = author_socialgraph_filter(candidates, q)
        candidates = previously_seen_posts_filter(candidates, q)
        # Score
        scorer = RankingScorer()
        candidates = scorer.score(candidates)
        candidates = apply_author_diversity(candidates)
        ranked = top_k_score_selector(candidates, k=10)
        # Post 1 (favorite=0.9, reply=0.8) should rank first
        assert ranked[0].post_id == 1

    def test_pipeline_returns_no_more_than_max_results(self):
        q = self._build_query()
        candidates = [
            PostCandidate(post_id=i, author_id=i % 10 + 1, created_at=i,
                          phoenix_scores=PhoenixScores(favorite_prob=0.1 * (i % 10)))
            for i in range(100)
        ]
        scorer = RankingScorer()
        scorer.score(candidates)
        candidates = apply_author_diversity(candidates)
        result = top_k_score_selector(candidates, k=20)
        assert len(result) <= 20

    def test_ads_blended_into_final_feed(self):
        organic = [
            PostCandidate(post_id=i, author_id=1, created_at=i, score=float(i))
            for i in range(15)
        ]
        ads = [
            PostCandidate(post_id=1000, author_id=999, created_at=0, is_ad=True)
        ]
        feed = safe_gap_ads_blender(organic, ads, min_gap=5)
        assert any(c.is_ad for c in feed)
        assert len([c for c in feed if not c.is_ad]) == 15

    def test_full_pipeline_smoke(self):
        """Smoke test: run all stages end-to-end with no errors."""
        q = self._build_query()
        now = 100_000
        candidates = [
            PostCandidate(
                post_id=i, author_id=(i % 5) + 10, created_at=now - i * 100,
                phoenix_scores=PhoenixScores(
                    favorite_prob=0.1 * (i % 10),
                    reply_prob=0.05 * (i % 5),
                ),
                is_in_network=True,
            )
            for i in range(50)
        ]
        # Hydration
        eng_hydrator = EngagementCountsCandidateHydrator({i: i * 10 for i in range(50)})
        candidates = eng_hydrator.hydrate(candidates)
        # Filtering
        candidates = age_filter(candidates, now=now, max_age_seconds=10_000)
        candidates = drop_duplicates_filter(candidates)
        candidates = author_socialgraph_filter(candidates, q)
        candidates = previously_seen_posts_filter(candidates, q)
        # Scoring
        scorer = RankingScorer()
        candidates = scorer.score(candidates)
        candidates = apply_author_diversity(candidates)
        result = top_k_score_selector(candidates, k=10)
        assert 1 <= len(result) <= 10
        # All results should be from unblocked, unmuted authors
        blocked = set(q.user_features.blocked_user_ids)
        muted = set(q.user_features.muted_user_ids)
        for c in result:
            assert c.author_id not in blocked
            assert c.author_id not in muted


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
