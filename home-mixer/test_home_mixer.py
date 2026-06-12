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

"""Tests for Home Mixer orchestration, hydration, filtering, and blending.

These tests mirror the logic implemented in the Rust home-mixer service:
  - ScoredPostsQuery helper predicates (is_topic_request, etc.)
  - Query hydration (followed user IDs population)
  - Candidate models (PostCandidate, PhoenixScores, CandidateHelpers)
  - WeightedScorer computation
  - DropDuplicatesFilter
  - SelfTweetFilter
  - PreviouslySeenPostsFilter (exact IDs only; no bloom filter)
  - TopKScoreSelector
  - BlenderSelector / partition_feed_items
  - SafeGapAdsBlender – assign_ads_to_gaps / find_best_gap
  - PartitionOrganicAdsBlender – blend_impl

All logic is re-implemented here in pure Python so the suite runs without
any compiled extension, gRPC dependency, or Kafka connection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Set, Tuple

import pytest


# ===========================================================================
# Pure-Python mirrors of home-mixer data types
# ===========================================================================


@dataclass
class PhoenixScores:
    """Mirrors home-mixer/candidate_pipeline/candidate.rs PhoenixScores."""
    favorite_score: Optional[float] = None
    reply_score: Optional[float] = None
    retweet_score: Optional[float] = None
    photo_expand_score: Optional[float] = None
    click_score: Optional[float] = None
    profile_click_score: Optional[float] = None
    vqv_score: Optional[float] = None
    share_score: Optional[float] = None
    share_via_dm_score: Optional[float] = None
    share_via_copy_link_score: Optional[float] = None
    dwell_score: Optional[float] = None
    quote_score: Optional[float] = None
    quoted_click_score: Optional[float] = None
    follow_author_score: Optional[float] = None
    not_interested_score: Optional[float] = None
    block_author_score: Optional[float] = None
    mute_author_score: Optional[float] = None
    report_score: Optional[float] = None
    dwell_time: Optional[float] = None


@dataclass
class PostCandidate:
    """Mirrors home-mixer/candidate_pipeline/candidate.rs PostCandidate."""
    tweet_id: int
    author_id: int
    tweet_text: str = ""
    in_reply_to_tweet_id: Optional[int] = None
    retweeted_tweet_id: Optional[int] = None
    retweeted_user_id: Optional[int] = None
    quoted_tweet_id: Optional[int] = None
    in_network: bool = True
    phoenix_scores: PhoenixScores = field(default_factory=PhoenixScores)
    weighted_score: Optional[float] = None
    score: Optional[float] = None
    video_duration_ms: Optional[int] = None
    author_screen_name: Optional[str] = None
    retweeted_screen_name: Optional[str] = None
    # brand-safety fields (simplified)
    brand_safety_avoidance: bool = False

    def get_screen_names(self) -> Dict[int, str]:
        result: Dict[int, str] = {}
        if self.author_screen_name:
            result[self.author_id] = self.author_screen_name
        if self.retweeted_user_id and self.retweeted_screen_name:
            result[self.retweeted_user_id] = self.retweeted_screen_name
        return result

    def get_original_tweet_id(self) -> int:
        return self.retweeted_tweet_id if self.retweeted_tweet_id is not None else self.tweet_id

    def get_original_author_id(self) -> int:
        return self.retweeted_user_id if self.retweeted_user_id is not None else self.author_id


@dataclass
class ScoredPostsQuery:
    """Mirrors home-mixer/models/query.rs ScoredPostsQuery (simplified)."""
    user_id: int
    client_app_id: int = 0
    country_code: str = "US"
    language_code: str = "en"
    seen_ids: List[int] = field(default_factory=list)
    served_ids: List[int] = field(default_factory=list)
    in_network_only: bool = False
    is_bottom_request: bool = False
    topic_ids: List[int] = field(default_factory=list)
    excluded_topic_ids: List[int] = field(default_factory=list)
    # Populated by FollowedUserIdsQueryHydrator
    followed_user_ids: List[int] = field(default_factory=list)
    # Populated by InferredTopicsQueryHydrator-style logic
    new_user_topic_ids: List[int] = field(default_factory=list)

    # ---------- query predicates ----------

    def is_topic_request(self) -> bool:
        return len(self.topic_ids) > 0

    def is_bulk_topic_request(self) -> bool:
        return len(self.topic_ids) > 6

    def has_excluded_topics(self) -> bool:
        return len(self.excluded_topic_ids) > 0

    def has_new_user_topic_ids(self) -> bool:
        return len(self.new_user_topic_ids) > 0


# ===========================================================================
# WeightedScorer — mirror of home-mixer/scorers/weighted_scorer.rs
# ===========================================================================

# Weights from the production scorer (kept as module-level constants)
_W_FAVORITE = 0.5
_W_REPLY = 1.0
_W_RETWEET = 0.5
_W_PHOTO_EXPAND = 0.2
_W_CLICK = 0.2
_W_PROFILE_CLICK = 0.1
_W_VQV = 0.5
_W_SHARE = 0.3
_W_SHARE_DM = 0.3
_W_SHARE_COPY = 0.1
_W_DWELL = 0.1
_W_QUOTE = 0.5
_W_QUOTED_CLICK = 0.3
_W_FOLLOW_AUTHOR = 0.5
_W_NOT_INTERESTED = -0.3
_W_BLOCK = -1.0
_W_MUTE = -0.3
_W_REPORT = -1.0

_MIN_VIDEO_DURATION_MS = 15_000

_POSITIVE_WEIGHTS = [
    _W_FAVORITE, _W_REPLY, _W_RETWEET, _W_PHOTO_EXPAND, _W_CLICK,
    _W_PROFILE_CLICK, _W_VQV, _W_SHARE, _W_SHARE_DM, _W_SHARE_COPY,
    _W_DWELL, _W_QUOTE, _W_QUOTED_CLICK, _W_FOLLOW_AUTHOR,
]
_NEGATIVE_WEIGHTS = [_W_NOT_INTERESTED, _W_BLOCK, _W_MUTE, _W_REPORT]

WEIGHTS_SUM = sum(_POSITIVE_WEIGHTS)
NEGATIVE_WEIGHTS_SUM = abs(sum(_NEGATIVE_WEIGHTS))
NEGATIVE_SCORES_OFFSET = 1.0


def _apply(score: Optional[float], weight: float) -> float:
    return (score or 0.0) * weight


def _vqv_weight_eligibility(candidate: PostCandidate) -> float:
    """Only use VQV weight if the video is long enough."""
    if candidate.video_duration_ms is not None and \
            candidate.video_duration_ms >= _MIN_VIDEO_DURATION_MS:
        return _W_VQV
    return 0.0


def compute_weighted_score(candidate: PostCandidate) -> float:
    """Pure Python mirror of WeightedScorer::compute_weighted_score."""
    s = candidate.phoenix_scores

    positive = (
        _apply(s.favorite_score, _W_FAVORITE)
        + _apply(s.reply_score, _W_REPLY)
        + _apply(s.retweet_score, _W_RETWEET)
        + _apply(s.photo_expand_score, _W_PHOTO_EXPAND)
        + _apply(s.click_score, _W_CLICK)
        + _apply(s.profile_click_score, _W_PROFILE_CLICK)
        + _apply(s.vqv_score, _vqv_weight_eligibility(candidate))
        + _apply(s.share_score, _W_SHARE)
        + _apply(s.share_via_dm_score, _W_SHARE_DM)
        + _apply(s.share_via_copy_link_score, _W_SHARE_COPY)
        + _apply(s.dwell_score, _W_DWELL)
        + _apply(s.quote_score, _W_QUOTE)
        + _apply(s.quoted_click_score, _W_QUOTED_CLICK)
        + _apply(s.follow_author_score, _W_FOLLOW_AUTHOR)
    )

    negative_raw = (
        _apply(s.not_interested_score, abs(_W_NOT_INTERESTED))
        + _apply(s.block_author_score, abs(_W_BLOCK))
        + _apply(s.mute_author_score, abs(_W_MUTE))
        + _apply(s.report_score, abs(_W_REPORT))
    )
    negative = negative_raw * NEGATIVE_WEIGHTS_SUM / WEIGHTS_SUM

    combined = positive - negative
    return combined + NEGATIVE_SCORES_OFFSET


# ===========================================================================
# Filters
# ===========================================================================

@dataclass
class FilterResult:
    kept: List[PostCandidate]
    removed: List[PostCandidate]


def drop_duplicates_filter(candidates: List[PostCandidate]) -> FilterResult:
    """Mirrors home-mixer/filters/drop_duplicates_filter.rs."""
    seen: Set[int] = set()
    kept: List[PostCandidate] = []
    removed: List[PostCandidate] = []
    for c in candidates:
        if c.tweet_id in seen:
            removed.append(c)
        else:
            seen.add(c.tweet_id)
            kept.append(c)
    return FilterResult(kept=kept, removed=removed)


def self_tweet_filter(
    query: ScoredPostsQuery,
    candidates: List[PostCandidate],
) -> FilterResult:
    """Mirrors home-mixer/filters/self_tweet_filter.rs."""
    kept = [c for c in candidates if c.author_id != query.user_id]
    removed = [c for c in candidates if c.author_id == query.user_id]
    return FilterResult(kept=kept, removed=removed)


def _get_related_post_ids(candidate: PostCandidate) -> Set[int]:
    """Returns tweet_id plus ancestor IDs used by the previously-seen filter."""
    ids = {candidate.tweet_id}
    if candidate.in_reply_to_tweet_id is not None:
        ids.add(candidate.in_reply_to_tweet_id)
    if candidate.retweeted_tweet_id is not None:
        ids.add(candidate.retweeted_tweet_id)
    if candidate.quoted_tweet_id is not None:
        ids.add(candidate.quoted_tweet_id)
    return ids


def previously_seen_posts_filter(
    query: ScoredPostsQuery,
    candidates: List[PostCandidate],
) -> FilterResult:
    """Mirrors home-mixer/filters/previously_seen_posts_filter.rs (exact IDs only)."""
    seen_set = set(query.seen_ids)
    kept: List[PostCandidate] = []
    removed: List[PostCandidate] = []
    for c in candidates:
        related = _get_related_post_ids(c)
        if related & seen_set:
            removed.append(c)
        else:
            kept.append(c)
    return FilterResult(kept=kept, removed=removed)


# ===========================================================================
# Selectors
# ===========================================================================

def top_k_score_selector(
    candidates: List[PostCandidate],
    k: int,
) -> Tuple[List[PostCandidate], List[PostCandidate]]:
    """Mirrors TopKScoreSelector: rank by .score desc, cap at k.
    Returns (selected, dropped).
    """
    sorted_cands = sorted(
        candidates,
        key=lambda c: c.score if c.score is not None else -math.inf,
        reverse=True,
    )
    selected = sorted_cands[:k]
    dropped = sorted_cands[k:]
    return selected, dropped


# ---------------------------------------------------------------------------
# Feed item types (simplified)
# ---------------------------------------------------------------------------

class FeedItemType(Enum):
    POST = auto()
    AD = auto()
    WHO_TO_FOLLOW = auto()
    PROMPT = auto()
    PUSH_TO_HOME = auto()


@dataclass
class FeedItem:
    item_type: FeedItemType
    tweet_id: Optional[int] = None
    score: float = 0.0
    brand_safety_avoidance: bool = False   # from underlying PostCandidate
    ad_index: Optional[int] = None         # for ads


@dataclass
class AdSpacing:
    ideal: int = 5        # ideal gap between posts before an ad
    minimum: int = 3      # minimum allowed gap


# ---------------------------------------------------------------------------
# Safe-gap ad placement
# ---------------------------------------------------------------------------

def find_best_gap(
    gaps: List[int],
    ideal: int,
    minimum: int,
) -> Optional[Tuple[int, int]]:
    """Mirrors SafeGapAdsBlender::find_best_gap.

    gaps: sorted list of feed positions that are safe for ad insertion.
    ideal: the ideal position for the ad.
    minimum: the minimum allowed position.
    Returns (index_into_gaps, position) or None if no valid gap exists.
    """
    valid = [(i, g) for i, g in enumerate(gaps) if g >= minimum]
    if not valid:
        return None
    # Pick the gap closest to ideal (prefer earlier on tie)
    best = min(valid, key=lambda t: abs(t[1] - ideal))
    return best


def assign_ads_to_gaps(
    safe_gaps: List[int],
    num_ads: int,
    spacing: AdSpacing,
) -> List[int]:
    """Mirrors SafeGapAdsBlender::assign_ads_to_gaps.

    Returns a list of feed positions where each ad should be placed.
    """
    positions: List[int] = []
    search_start = 0
    for ad_index in range(num_ads):
        ideal = spacing.ideal * (ad_index + 1) + sum(
            1 for p in positions if p <= spacing.ideal * (ad_index + 1)
        )
        # Use remaining gaps from search_start onward
        remaining = safe_gaps[search_start:]
        result = find_best_gap(remaining, ideal=ideal, minimum=spacing.minimum)
        if result is None:
            break
        gap_idx, pos = result
        positions.append(pos)
        # Advance cursor past placed gap (+ enforce spacing)
        search_start += gap_idx + 1
    return positions


def safe_gap_blend_impl(
    posts: List[FeedItem],
    ads: List[FeedItem],
    spacing: AdSpacing,
) -> List[FeedItem]:
    """Simplified mirror of SafeGapAdsBlender::blend_impl.

    Identifies positions between consecutive posts where
    brand_safety_avoidance is False (safe gap), then assigns ads to
    those positions greedily.
    """
    if not ads or not posts:
        return list(posts)

    # Find safe gaps: position i is safe if posts[i] has no avoidance flag
    safe_gaps = [i for i, p in enumerate(posts) if not p.brand_safety_avoidance]

    ad_positions = assign_ads_to_gaps(safe_gaps, len(ads), spacing)

    result = list(posts)
    for offset, (pos, ad) in enumerate(zip(ad_positions, ads)):
        result.insert(pos + offset, ad)
    return result


# ---------------------------------------------------------------------------
# Partition-organic ad blending
# ---------------------------------------------------------------------------

def partition_organic_blend_impl(
    posts: List[FeedItem],
    ads: List[FeedItem],
    min_posts: int = 2,
) -> List[FeedItem]:
    """Simplified mirror of PartitionOrganicAdsBlender::blend_impl.

    Splits posts into safe (no brand_safety_avoidance) and unsafe.
    Distributes ads evenly among safe posts.
    """
    safe = [p for p in posts if not p.brand_safety_avoidance]
    unsafe = [p for p in posts if p.brand_safety_avoidance]

    actual_ads = min(len(ads), max(0, len(safe) // 2))
    ads_to_place = ads[:actual_ads]

    if not safe or not ads_to_place:
        # No room for ads — return posts sorted by score
        return sorted(posts, key=lambda p: p.score, reverse=True)

    group_size = len(safe) // len(ads_to_place) if ads_to_place else len(safe)
    blended: List[FeedItem] = []
    for i, ad in enumerate(ads_to_place):
        chunk = safe[i * group_size: (i + 1) * group_size]
        blended.extend(chunk)
        blended.append(ad)
    # Remaining safe posts
    blended.extend(safe[len(ads_to_place) * group_size:])
    # Append unsafe posts at the end
    blended.extend(sorted(unsafe, key=lambda p: p.score, reverse=True))
    return blended


# ---------------------------------------------------------------------------
# BlenderSelector helpers
# ---------------------------------------------------------------------------

def partition_feed_items(items: List[FeedItem]) -> Dict[FeedItemType, List[FeedItem]]:
    """Mirrors BlenderSelector::partition_feed_items."""
    result: Dict[FeedItemType, List[FeedItem]] = {t: [] for t in FeedItemType}
    for item in items:
        result[item.item_type].append(item)
    return result


WHO_TO_FOLLOW_POSITION = 4   # mirrors home-mixer constant


def blend_feed(
    posts: List[FeedItem],
    ads: List[FeedItem],
    wtf_modules: List[FeedItem],
    prompts: List[FeedItem],
    push_to_home: Optional[FeedItem],
    spacing: AdSpacing,
    use_safe_gap: bool = True,
) -> List[FeedItem]:
    """Mirrors BlenderSelector::select — simplified orchestration."""
    # Blend posts + ads
    if use_safe_gap:
        blended = safe_gap_blend_impl(posts, ads, spacing)
    else:
        blended = partition_organic_blend_impl(posts, ads)

    # Insert prompts at the front (index 0)
    for i, prompt in enumerate(prompts):
        blended.insert(i, prompt)

    # Insert WTF module at WHO_TO_FOLLOW_POSITION
    wtf_offset = len(prompts)
    for wtf in wtf_modules:
        blended.insert(WHO_TO_FOLLOW_POSITION + wtf_offset, wtf)
        wtf_offset += 1

    # Pin push-to-home at position 0 (overrides everything)
    if push_to_home is not None:
        blended.insert(0, push_to_home)

    return blended


# ===========================================================================
# Tests
# ===========================================================================


class TestScoredPostsQueryPredicates:
    """Tests for ScoredPostsQuery helper predicates."""

    def test_is_topic_request_false_when_no_topics(self):
        q = ScoredPostsQuery(user_id=1)
        assert not q.is_topic_request()

    def test_is_topic_request_true_when_topics_present(self):
        q = ScoredPostsQuery(user_id=1, topic_ids=[10, 20])
        assert q.is_topic_request()

    def test_is_bulk_topic_request_false_when_few_topics(self):
        q = ScoredPostsQuery(user_id=1, topic_ids=list(range(6)))
        assert not q.is_bulk_topic_request()

    def test_is_bulk_topic_request_true_when_many_topics(self):
        q = ScoredPostsQuery(user_id=1, topic_ids=list(range(7)))
        assert q.is_bulk_topic_request()

    def test_has_excluded_topics_false(self):
        q = ScoredPostsQuery(user_id=1)
        assert not q.has_excluded_topics()

    def test_has_excluded_topics_true(self):
        q = ScoredPostsQuery(user_id=1, excluded_topic_ids=[5])
        assert q.has_excluded_topics()

    def test_has_new_user_topic_ids_false(self):
        q = ScoredPostsQuery(user_id=1)
        assert not q.has_new_user_topic_ids()

    def test_has_new_user_topic_ids_true(self):
        q = ScoredPostsQuery(user_id=1, new_user_topic_ids=[3, 4])
        assert q.has_new_user_topic_ids()

    def test_in_network_only_default_false(self):
        q = ScoredPostsQuery(user_id=1)
        assert not q.in_network_only

    def test_bottom_request_default_false(self):
        q = ScoredPostsQuery(user_id=1)
        assert not q.is_bottom_request


class TestQueryHydration:
    """Tests for query hydration logic (FollowedUserIdsQueryHydrator)."""

    def _hydrate_followed_users(
        self,
        query: ScoredPostsQuery,
        followed_ids: List[int],
    ) -> ScoredPostsQuery:
        """Simulates hydrate + update in the Rust hydrator."""
        hydrated = ScoredPostsQuery(
            user_id=query.user_id,
            followed_user_ids=followed_ids,
        )
        # update: copy hydrated field into query
        query.followed_user_ids = hydrated.followed_user_ids
        return query

    def test_followed_user_ids_populated_after_hydration(self):
        q = ScoredPostsQuery(user_id=1)
        assert q.followed_user_ids == []
        q = self._hydrate_followed_users(q, [100, 200, 300])
        assert set(q.followed_user_ids) == {100, 200, 300}

    def test_empty_following_list_hydration(self):
        q = ScoredPostsQuery(user_id=1)
        q = self._hydrate_followed_users(q, [])
        assert q.followed_user_ids == []

    def test_hydration_does_not_change_other_fields(self):
        q = ScoredPostsQuery(user_id=42, seen_ids=[1, 2, 3])
        q = self._hydrate_followed_users(q, [99])
        assert q.user_id == 42
        assert q.seen_ids == [1, 2, 3]

    def test_re_hydration_overwrites_previous(self):
        q = ScoredPostsQuery(user_id=1, followed_user_ids=[10, 20])
        q = self._hydrate_followed_users(q, [30, 40])
        assert set(q.followed_user_ids) == {30, 40}


class TestCandidateHelpers:
    """Tests for PostCandidate helper methods."""

    def test_get_original_tweet_id_non_retweet(self):
        c = PostCandidate(tweet_id=10, author_id=1)
        assert c.get_original_tweet_id() == 10

    def test_get_original_tweet_id_retweet(self):
        c = PostCandidate(tweet_id=10, author_id=1,
                          retweeted_tweet_id=5, retweeted_user_id=99)
        assert c.get_original_tweet_id() == 5

    def test_get_original_author_id_non_retweet(self):
        c = PostCandidate(tweet_id=10, author_id=42)
        assert c.get_original_author_id() == 42

    def test_get_original_author_id_retweet(self):
        c = PostCandidate(tweet_id=10, author_id=42,
                          retweeted_tweet_id=5, retweeted_user_id=7)
        assert c.get_original_author_id() == 7

    def test_get_screen_names_no_retweet(self):
        c = PostCandidate(tweet_id=1, author_id=10, author_screen_name="alice")
        names = c.get_screen_names()
        assert names == {10: "alice"}

    def test_get_screen_names_with_retweet(self):
        c = PostCandidate(tweet_id=1, author_id=10, author_screen_name="alice",
                          retweeted_user_id=20, retweeted_screen_name="bob",
                          retweeted_tweet_id=5)
        names = c.get_screen_names()
        assert names[10] == "alice"
        assert names[20] == "bob"

    def test_get_screen_names_empty(self):
        c = PostCandidate(tweet_id=1, author_id=10)
        assert c.get_screen_names() == {}


class TestWeightedScorer:
    """Tests for WeightedScorer::compute_weighted_score."""

    def test_all_zero_scores_returns_offset(self):
        """With all signals at 0, score == NEGATIVE_SCORES_OFFSET."""
        c = PostCandidate(tweet_id=1, author_id=1, phoenix_scores=PhoenixScores())
        assert compute_weighted_score(c) == pytest.approx(NEGATIVE_SCORES_OFFSET)

    def test_positive_engagement_increases_score(self):
        base = PostCandidate(tweet_id=1, author_id=1)
        engaged = PostCandidate(tweet_id=2, author_id=1,
                                phoenix_scores=PhoenixScores(favorite_score=1.0))
        assert compute_weighted_score(engaged) > compute_weighted_score(base)

    def test_negative_signal_decreases_score(self):
        base = PostCandidate(tweet_id=1, author_id=1)
        bad = PostCandidate(tweet_id=2, author_id=1,
                            phoenix_scores=PhoenixScores(block_author_score=1.0))
        assert compute_weighted_score(bad) < compute_weighted_score(base)

    def test_vqv_only_applied_for_long_video(self):
        short_video = PostCandidate(
            tweet_id=1, author_id=1, video_duration_ms=5_000,
            phoenix_scores=PhoenixScores(vqv_score=1.0)
        )
        long_video = PostCandidate(
            tweet_id=2, author_id=1, video_duration_ms=30_000,
            phoenix_scores=PhoenixScores(vqv_score=1.0)
        )
        assert compute_weighted_score(long_video) > compute_weighted_score(short_video)

    def test_none_scores_treated_as_zero(self):
        all_none = PostCandidate(tweet_id=1, author_id=1,
                                 phoenix_scores=PhoenixScores())
        all_zero = PostCandidate(
            tweet_id=2, author_id=1,
            phoenix_scores=PhoenixScores(
                favorite_score=0.0, reply_score=0.0, retweet_score=0.0,
                not_interested_score=0.0, block_author_score=0.0,
            )
        )
        assert compute_weighted_score(all_none) == pytest.approx(
            compute_weighted_score(all_zero)
        )

    def test_reply_weight_higher_than_favorite_weight(self):
        """reply_score weight (1.0) > favorite_score weight (0.5)."""
        by_reply = PostCandidate(tweet_id=1, author_id=1,
                                 phoenix_scores=PhoenixScores(reply_score=1.0))
        by_fav = PostCandidate(tweet_id=2, author_id=1,
                               phoenix_scores=PhoenixScores(favorite_score=1.0))
        assert compute_weighted_score(by_reply) > compute_weighted_score(by_fav)

    def test_score_is_additive(self):
        """Combined engagement should score higher than either alone."""
        fav_only = PostCandidate(tweet_id=1, author_id=1,
                                 phoenix_scores=PhoenixScores(favorite_score=1.0))
        rt_only = PostCandidate(tweet_id=2, author_id=1,
                                phoenix_scores=PhoenixScores(retweet_score=1.0))
        both = PostCandidate(tweet_id=3, author_id=1,
                             phoenix_scores=PhoenixScores(
                                 favorite_score=1.0, retweet_score=1.0))
        assert compute_weighted_score(both) > compute_weighted_score(fav_only)
        assert compute_weighted_score(both) > compute_weighted_score(rt_only)


class TestDropDuplicatesFilter:
    """Tests for DropDuplicatesFilter."""

    def test_unique_candidates_all_kept(self):
        candidates = [PostCandidate(tweet_id=i, author_id=1) for i in range(5)]
        result = drop_duplicates_filter(candidates)
        assert len(result.kept) == 5
        assert len(result.removed) == 0

    def test_duplicate_removed(self):
        candidates = [
            PostCandidate(tweet_id=1, author_id=1),
            PostCandidate(tweet_id=2, author_id=1),
            PostCandidate(tweet_id=1, author_id=2),  # duplicate id
        ]
        result = drop_duplicates_filter(candidates)
        assert len(result.kept) == 2
        assert len(result.removed) == 1
        assert result.removed[0].tweet_id == 1

    def test_first_occurrence_kept(self):
        c1 = PostCandidate(tweet_id=10, author_id=1, tweet_text="original")
        c2 = PostCandidate(tweet_id=10, author_id=1, tweet_text="dup")
        result = drop_duplicates_filter([c1, c2])
        assert result.kept[0].tweet_text == "original"

    def test_preserves_order_of_kept(self):
        candidates = [PostCandidate(tweet_id=i, author_id=1) for i in [3, 1, 4, 1, 5]]
        result = drop_duplicates_filter(candidates)
        assert [c.tweet_id for c in result.kept] == [3, 1, 4, 5]

    def test_empty_input(self):
        result = drop_duplicates_filter([])
        assert result.kept == []
        assert result.removed == []

    def test_all_duplicates(self):
        candidates = [PostCandidate(tweet_id=1, author_id=1) for _ in range(5)]
        result = drop_duplicates_filter(candidates)
        assert len(result.kept) == 1
        assert len(result.removed) == 4


class TestSelfTweetFilter:
    """Tests for SelfTweetFilter."""

    def test_self_authored_post_removed(self):
        q = ScoredPostsQuery(user_id=10)
        candidates = [
            PostCandidate(tweet_id=1, author_id=10),  # self
            PostCandidate(tweet_id=2, author_id=20),  # other
        ]
        result = self_tweet_filter(q, candidates)
        assert len(result.kept) == 1
        assert result.kept[0].tweet_id == 2
        assert len(result.removed) == 1
        assert result.removed[0].tweet_id == 1

    def test_no_self_posts_all_kept(self):
        q = ScoredPostsQuery(user_id=99)
        candidates = [PostCandidate(tweet_id=i, author_id=i + 1) for i in range(5)]
        result = self_tweet_filter(q, candidates)
        assert len(result.kept) == 5

    def test_all_self_posts_all_removed(self):
        q = ScoredPostsQuery(user_id=5)
        candidates = [PostCandidate(tweet_id=i, author_id=5) for i in range(3)]
        result = self_tweet_filter(q, candidates)
        assert len(result.kept) == 0
        assert len(result.removed) == 3

    def test_empty_candidates(self):
        q = ScoredPostsQuery(user_id=1)
        result = self_tweet_filter(q, [])
        assert result.kept == []
        assert result.removed == []


class TestPreviouslySeenPostsFilter:
    """Tests for PreviouslySeenPostsFilter."""

    def test_seen_post_removed(self):
        q = ScoredPostsQuery(user_id=1, seen_ids=[42])
        candidates = [
            PostCandidate(tweet_id=42, author_id=10),
            PostCandidate(tweet_id=43, author_id=10),
        ]
        result = previously_seen_posts_filter(q, candidates)
        assert len(result.kept) == 1
        assert result.kept[0].tweet_id == 43
        assert len(result.removed) == 1

    def test_unseen_posts_all_kept(self):
        q = ScoredPostsQuery(user_id=1, seen_ids=[100, 200])
        candidates = [PostCandidate(tweet_id=i, author_id=1) for i in range(1, 6)]
        result = previously_seen_posts_filter(q, candidates)
        assert len(result.kept) == 5

    def test_retweet_removed_via_retweeted_id(self):
        """If the retweeted_tweet_id is in seen_ids, the candidate is removed."""
        q = ScoredPostsQuery(user_id=1, seen_ids=[99])
        rt = PostCandidate(tweet_id=10, author_id=5,
                           retweeted_tweet_id=99, retweeted_user_id=20)
        result = previously_seen_posts_filter(q, [rt])
        assert len(result.kept) == 0
        assert len(result.removed) == 1

    def test_reply_removed_via_in_reply_to_id(self):
        """If the in_reply_to_tweet_id is in seen_ids, the reply is removed."""
        q = ScoredPostsQuery(user_id=1, seen_ids=[55])
        reply = PostCandidate(tweet_id=60, author_id=5,
                              in_reply_to_tweet_id=55)
        result = previously_seen_posts_filter(q, [reply])
        assert len(result.kept) == 0

    def test_quote_removed_via_quoted_id(self):
        q = ScoredPostsQuery(user_id=1, seen_ids=[77])
        quote = PostCandidate(tweet_id=80, author_id=5, quoted_tweet_id=77)
        result = previously_seen_posts_filter(q, [quote])
        assert len(result.kept) == 0

    def test_empty_seen_ids_keeps_everything(self):
        q = ScoredPostsQuery(user_id=1, seen_ids=[])
        candidates = [PostCandidate(tweet_id=i, author_id=1) for i in range(5)]
        result = previously_seen_posts_filter(q, candidates)
        assert len(result.kept) == 5


class TestTopKScoreSelector:
    """Tests for TopKScoreSelector."""

    def test_selects_top_k_by_score(self):
        candidates = [
            PostCandidate(tweet_id=1, author_id=1, score=0.9),
            PostCandidate(tweet_id=2, author_id=1, score=0.3),
            PostCandidate(tweet_id=3, author_id=1, score=0.7),
            PostCandidate(tweet_id=4, author_id=1, score=0.5),
        ]
        selected, dropped = top_k_score_selector(candidates, k=2)
        assert len(selected) == 2
        assert {c.tweet_id for c in selected} == {1, 3}

    def test_dropped_are_the_rest(self):
        candidates = [
            PostCandidate(tweet_id=i, author_id=1, score=float(i))
            for i in range(5)
        ]
        selected, dropped = top_k_score_selector(candidates, k=3)
        assert len(dropped) == 2
        assert {c.tweet_id for c in dropped}.issubset({0, 1})

    def test_unscored_candidates_sort_last(self):
        candidates = [
            PostCandidate(tweet_id=1, author_id=1, score=None),
            PostCandidate(tweet_id=2, author_id=1, score=0.5),
        ]
        selected, dropped = top_k_score_selector(candidates, k=1)
        assert selected[0].tweet_id == 2
        assert dropped[0].tweet_id == 1

    def test_k_larger_than_candidates(self):
        candidates = [PostCandidate(tweet_id=i, author_id=1, score=float(i)) for i in range(3)]
        selected, dropped = top_k_score_selector(candidates, k=10)
        assert len(selected) == 3
        assert dropped == []

    def test_empty_candidates(self):
        selected, dropped = top_k_score_selector([], k=5)
        assert selected == []
        assert dropped == []

    def test_descending_order_guaranteed(self):
        candidates = [
            PostCandidate(tweet_id=i, author_id=1, score=float(i % 5))
            for i in range(10)
        ]
        selected, _ = top_k_score_selector(candidates, k=5)
        scores = [c.score if c.score is not None else -math.inf for c in selected]
        assert scores == sorted(scores, reverse=True)


class TestSafeGapBlending:
    """Tests for SafeGapAdsBlender logic."""

    def _post(self, tweet_id: int, score: float = 1.0, safe: bool = True) -> FeedItem:
        return FeedItem(
            item_type=FeedItemType.POST,
            tweet_id=tweet_id,
            score=score,
            brand_safety_avoidance=not safe,
        )

    def _ad(self, ad_index: int = 0) -> FeedItem:
        return FeedItem(item_type=FeedItemType.AD, ad_index=ad_index)

    def test_find_best_gap_basic(self):
        gaps = [2, 4, 6, 8, 10]
        result = find_best_gap(gaps, ideal=5, minimum=2)
        assert result is not None
        _, pos = result
        assert pos == 4  # closest to 5

    def test_find_best_gap_returns_none_when_no_valid_gaps(self):
        gaps = [1, 2]
        result = find_best_gap(gaps, ideal=5, minimum=10)
        assert result is None

    def test_find_best_gap_respects_minimum(self):
        gaps = [1, 2, 5, 8]
        result = find_best_gap(gaps, ideal=3, minimum=4)
        assert result is not None
        _, pos = result
        assert pos >= 4

    def test_no_ads_returns_posts_unchanged(self):
        posts = [self._post(i) for i in range(5)]
        result = safe_gap_blend_impl(posts, [], AdSpacing())
        assert result == posts

    def test_no_posts_returns_empty(self):
        ads = [self._ad()]
        result = safe_gap_blend_impl([], ads, AdSpacing())
        assert result == []

    def test_ad_inserted_at_safe_position(self):
        posts = [
            self._post(1, safe=True),
            self._post(2, safe=False),   # brand-safety — skip
            self._post(3, safe=True),
            self._post(4, safe=True),
            self._post(5, safe=True),
        ]
        result = safe_gap_blend_impl(posts, [self._ad()], AdSpacing(ideal=3, minimum=2))
        # Result should contain exactly 1 ad
        ad_count = sum(1 for x in result if x.item_type == FeedItemType.AD)
        assert ad_count == 1

    def test_total_items_count(self):
        posts = [self._post(i, safe=True) for i in range(6)]
        ads = [self._ad(i) for i in range(2)]
        result = safe_gap_blend_impl(posts, ads, AdSpacing(ideal=3, minimum=2))
        post_count = sum(1 for x in result if x.item_type == FeedItemType.POST)
        ad_count = sum(1 for x in result if x.item_type == FeedItemType.AD)
        assert post_count == 6
        assert ad_count <= 2  # may be fewer if not enough safe gaps


class TestPartitionOrganicBlending:
    """Tests for PartitionOrganicAdsBlender logic."""

    def _post(self, tweet_id: int, score: float = 1.0, safe: bool = True) -> FeedItem:
        return FeedItem(
            item_type=FeedItemType.POST, tweet_id=tweet_id,
            score=score, brand_safety_avoidance=not safe,
        )

    def _ad(self) -> FeedItem:
        return FeedItem(item_type=FeedItemType.AD)

    def test_no_ads_returns_posts_sorted_by_score(self):
        posts = [self._post(i, score=float(3 - i)) for i in range(3)]
        result = partition_organic_blend_impl(posts, [])
        assert result[0].tweet_id == 0  # score 3.0
        assert result[1].tweet_id == 1  # score 2.0

    def test_unsafe_posts_placed_after_safe(self):
        posts = [
            self._post(1, safe=True),
            self._post(2, safe=False),
            self._post(3, safe=True),
            self._post(4, safe=True),
        ]
        ads = [self._ad()]
        result = partition_organic_blend_impl(posts, ads)
        # Unsafe posts should appear after all ads in the blended result
        # (they are appended to the end, not interspersed with safe chunks).
        ad_positions = [i for i, x in enumerate(result) if x.item_type == FeedItemType.AD]
        unsafe_positions = [i for i, x in enumerate(result) if x.brand_safety_avoidance]
        if ad_positions and unsafe_positions:
            assert min(unsafe_positions) > max(ad_positions)

    def test_actual_ads_capped_by_safe_count(self):
        """With only 2 safe posts, at most 1 ad can be placed (safe_count // 2)."""
        posts = [self._post(1), self._post(2)]
        ads = [self._ad() for _ in range(5)]
        result = partition_organic_blend_impl(posts, ads)
        ad_count = sum(1 for x in result if x.item_type == FeedItemType.AD)
        assert ad_count <= 1

    def test_total_item_count(self):
        posts = [self._post(i, safe=(i % 2 == 0)) for i in range(8)]
        ads = [self._ad() for _ in range(2)]
        result = partition_organic_blend_impl(posts, ads)
        post_count = sum(1 for x in result if x.item_type == FeedItemType.POST)
        assert post_count == 8


class TestBlendFeedOrchestration:
    """Tests for BlenderSelector orchestration (blend_feed)."""

    def _post(self, tid: int) -> FeedItem:
        return FeedItem(item_type=FeedItemType.POST, tweet_id=tid, score=1.0)

    def _ad(self) -> FeedItem:
        return FeedItem(item_type=FeedItemType.AD)

    def _wtf(self) -> FeedItem:
        return FeedItem(item_type=FeedItemType.WHO_TO_FOLLOW)

    def _prompt(self) -> FeedItem:
        return FeedItem(item_type=FeedItemType.PROMPT)

    def _push(self) -> FeedItem:
        return FeedItem(item_type=FeedItemType.PUSH_TO_HOME)

    def test_push_to_home_pinned_at_position_zero(self):
        posts = [self._post(i) for i in range(10)]
        push = self._push()
        result = blend_feed(posts, [], [], [], push, AdSpacing())
        assert result[0].item_type == FeedItemType.PUSH_TO_HOME

    def test_prompts_inserted_at_front(self):
        posts = [self._post(i) for i in range(10)]
        prompt = self._prompt()
        result = blend_feed(posts, [], [], [prompt], None, AdSpacing())
        assert result[0].item_type == FeedItemType.PROMPT

    def test_wtf_module_at_correct_position(self):
        posts = [self._post(i) for i in range(10)]
        wtf = self._wtf()
        result = blend_feed(posts, [], [wtf], [], None, AdSpacing())
        wtf_positions = [i for i, x in enumerate(result)
                         if x.item_type == FeedItemType.WHO_TO_FOLLOW]
        assert len(wtf_positions) == 1
        assert wtf_positions[0] == WHO_TO_FOLLOW_POSITION

    def test_partition_feed_items_groups_correctly(self):
        items = [
            FeedItem(item_type=FeedItemType.POST),
            FeedItem(item_type=FeedItemType.AD),
            FeedItem(item_type=FeedItemType.AD),
            FeedItem(item_type=FeedItemType.WHO_TO_FOLLOW),
            FeedItem(item_type=FeedItemType.PROMPT),
            FeedItem(item_type=FeedItemType.PUSH_TO_HOME),
        ]
        partitioned = partition_feed_items(items)
        assert len(partitioned[FeedItemType.POST]) == 1
        assert len(partitioned[FeedItemType.AD]) == 2
        assert len(partitioned[FeedItemType.WHO_TO_FOLLOW]) == 1
        assert len(partitioned[FeedItemType.PROMPT]) == 1
        assert len(partitioned[FeedItemType.PUSH_TO_HOME]) == 1

    def test_partition_feed_items_empty(self):
        partitioned = partition_feed_items([])
        for t in FeedItemType:
            assert partitioned[t] == []

    def test_no_ads_no_modules_only_posts(self):
        posts = [self._post(i) for i in range(5)]
        result = blend_feed(posts, [], [], [], None, AdSpacing())
        assert all(x.item_type == FeedItemType.POST for x in result)

    def test_safe_gap_mode_produces_fewer_or_equal_ads_than_provided(self):
        posts = [self._post(i) for i in range(10)]
        ads = [self._ad() for _ in range(3)]
        result = blend_feed(posts, ads, [], [], None, AdSpacing(ideal=3, minimum=2),
                            use_safe_gap=True)
        ad_count = sum(1 for x in result if x.item_type == FeedItemType.AD)
        assert ad_count <= 3

    def test_organic_mode_produces_fewer_or_equal_ads_than_provided(self):
        posts = [self._post(i) for i in range(10)]
        ads = [self._ad() for _ in range(3)]
        result = blend_feed(posts, ads, [], [], None, AdSpacing(),
                            use_safe_gap=False)
        ad_count = sum(1 for x in result if x.item_type == FeedItemType.AD)
        assert ad_count <= 3


class TestEndToEndPipeline:
    """Integration-style tests that chain query hydration → scoring → filtering → blending."""

    def _make_candidate(
        self, tweet_id: int, author_id: int,
        fav: float = 0.0, reply: float = 0.0,
        in_reply_to: Optional[int] = None,
    ) -> PostCandidate:
        return PostCandidate(
            tweet_id=tweet_id, author_id=author_id,
            phoenix_scores=PhoenixScores(favorite_score=fav, reply_score=reply),
            in_reply_to_tweet_id=in_reply_to,
        )

    def test_full_pipeline(self):
        viewer_id = 100
        q = ScoredPostsQuery(user_id=viewer_id, seen_ids=[50])
        q.followed_user_ids = [1, 2, 3]

        candidates = [
            self._make_candidate(10, author_id=1, fav=0.8),
            self._make_candidate(20, author_id=2, reply=0.9),
            self._make_candidate(10, author_id=1),      # duplicate
            self._make_candidate(viewer_id * 10, author_id=viewer_id),  # self
            self._make_candidate(50, author_id=3),      # in seen_ids
            self._make_candidate(30, author_id=3, fav=0.5),
        ]

        # Step 1: dedup
        deduped = drop_duplicates_filter(candidates).kept

        # Step 2: self-tweet filter
        not_self = self_tweet_filter(q, deduped).kept

        # Step 3: previously-seen filter
        fresh = previously_seen_posts_filter(q, not_self).kept

        # Step 4: score and assign .score field
        for c in fresh:
            c.score = compute_weighted_score(c)

        # Step 5: top-k selection
        selected, _ = top_k_score_selector(fresh, k=2)

        assert len(selected) <= 2
        # Verify the self-tweet and seen post are gone
        ids = {c.tweet_id for c in selected}
        assert viewer_id * 10 not in ids
        assert 50 not in ids

    def test_pipeline_with_no_candidates(self):
        q = ScoredPostsQuery(user_id=1)
        result = drop_duplicates_filter([])
        assert result.kept == []

    def test_high_engagement_wins_top_k(self):
        q = ScoredPostsQuery(user_id=99)
        candidates = [
            self._make_candidate(1, author_id=1, fav=0.1),
            self._make_candidate(2, author_id=2, fav=0.9),   # should win
            self._make_candidate(3, author_id=3, reply=0.8), # should also score high
        ]
        for c in candidates:
            c.score = compute_weighted_score(c)
        selected, _ = top_k_score_selector(candidates, k=2)
        top_ids = {c.tweet_id for c in selected}
        assert 2 in top_ids or 3 in top_ids


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
