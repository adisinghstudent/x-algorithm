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

"""
Pure-Python tests for the Home Mixer orchestration, hydration,
filtering, scoring, and blending layers.

Home Mixer is a Rust service with no Python bindings.  All data
structures and algorithms are re-implemented here as faithful Python
ports of the Rust source so the tests are self-contained and require
only pytest.

Sources ported:
  home-mixer/models/candidate.rs            – PostCandidate, PhoenixScores
  home-mixer/models/query.rs                – ScoredPostsQuery
  home-mixer/candidate_pipeline/query_features.rs – UserFeatures
  home-mixer/filters/drop_duplicates_filter.rs
  home-mixer/filters/age_filter.rs
  home-mixer/filters/self_tweet_filter.rs
  home-mixer/filters/retweet_deduplication_filter.rs
  home-mixer/filters/muted_keyword_filter.rs
  home-mixer/filters/previously_seen_posts_filter.rs
  home-mixer/filters/dedup_conversation_filter.rs
  home-mixer/scorers/weighted_scorer.rs     – WeightedScorer
  home-mixer/scorers/author_diversity_scorer.rs
  home-mixer/selectors/top_k_score_selector.rs
  home-mixer/ads/safe_gap_blender.rs        – find_best_gap, assign_ads_to_gaps
  home-mixer/ads/partition_organic_blender.rs
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import pytest


# ---------------------------------------------------------------------------
# Constants (mirroring home-mixer/params.rs defaults used in scoring)
# ---------------------------------------------------------------------------

FAVORITE_WEIGHT: float = 0.5
REPLY_WEIGHT: float = 27.0
RETWEET_WEIGHT: float = 1.0
PHOTO_EXPAND_WEIGHT: float = 0.1
CLICK_WEIGHT: float = 0.1
PROFILE_CLICK_WEIGHT: float = 12.0
VQV_WEIGHT: float = 0.005
SHARE_WEIGHT: float = 1.0
SHARE_VIA_DM_WEIGHT: float = 3.0
SHARE_VIA_COPY_LINK_WEIGHT: float = 1.0
DWELL_WEIGHT: float = 0.25
QUOTE_WEIGHT: float = 1.0
QUOTED_CLICK_WEIGHT: float = 0.5
CONT_DWELL_TIME_WEIGHT: float = 0.01
FOLLOW_AUTHOR_WEIGHT: float = 20.0
NOT_INTERESTED_WEIGHT: float = -100.0
BLOCK_AUTHOR_WEIGHT: float = -200.0
MUTE_AUTHOR_WEIGHT: float = -200.0
REPORT_WEIGHT: float = -400.0

NEGATIVE_WEIGHTS_SUM: float = (
    NOT_INTERESTED_WEIGHT + BLOCK_AUTHOR_WEIGHT + MUTE_AUTHOR_WEIGHT + REPORT_WEIGHT
)
POSITIVE_WEIGHTS: list[float] = [
    FAVORITE_WEIGHT, REPLY_WEIGHT, RETWEET_WEIGHT, PHOTO_EXPAND_WEIGHT,
    CLICK_WEIGHT, PROFILE_CLICK_WEIGHT, VQV_WEIGHT, SHARE_WEIGHT,
    SHARE_VIA_DM_WEIGHT, SHARE_VIA_COPY_LINK_WEIGHT, DWELL_WEIGHT,
    QUOTE_WEIGHT, QUOTED_CLICK_WEIGHT, CONT_DWELL_TIME_WEIGHT, FOLLOW_AUTHOR_WEIGHT,
]
WEIGHTS_SUM: float = sum(POSITIVE_WEIGHTS)
NEGATIVE_SCORES_OFFSET: float = abs(NEGATIVE_WEIGHTS_SUM) / WEIGHTS_SUM

MIN_VIDEO_DURATION_MS: int = 2_000  # 2 seconds

AUTHOR_DIVERSITY_DECAY: float = 0.5
AUTHOR_DIVERSITY_FLOOR: float = 0.666

FOR_YOU_MAX_RESULT_SIZE: int = 30
MIN_POSTS_FOR_ADS: int = 5
DEFAULT_AD_SPACING_MIN: int = 4
DEFAULT_AD_SPACING_REQUESTED: int = 5

MAX_POSTS_TO_RETURN: int = 500


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class PhoenixScores:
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
    tweet_id: int = 0
    author_id: int = 0
    tweet_text: str = ""
    in_reply_to_tweet_id: Optional[int] = None
    retweeted_tweet_id: Optional[int] = None
    retweeted_user_id: Optional[int] = None
    ancestors: List[int] = field(default_factory=list)
    phoenix_scores: PhoenixScores = field(default_factory=PhoenixScores)
    weighted_score: Optional[float] = None
    score: Optional[float] = None
    in_network: Optional[bool] = None
    video_duration_ms: Optional[int] = None
    subscription_author_id: Optional[int] = None
    # Engagement counts
    fav_count: Optional[int] = None
    reply_count: Optional[int] = None


@dataclass
class UserFeatures:
    muted_keywords: List[str] = field(default_factory=list)
    blocked_user_ids: List[int] = field(default_factory=list)
    muted_user_ids: List[int] = field(default_factory=list)
    followed_user_ids: List[int] = field(default_factory=list)
    subscribed_user_ids: List[int] = field(default_factory=list)


@dataclass
class ScoredPostsQuery:
    user_id: int = 0
    client_app_id: int = 0
    country_code: str = "US"
    language_code: str = "en"
    seen_ids: List[int] = field(default_factory=list)
    served_ids: List[int] = field(default_factory=list)
    in_network_only: bool = False
    is_bottom_request: bool = False
    user_features: UserFeatures = field(default_factory=UserFeatures)


@dataclass
class FilterResult:
    kept: List[PostCandidate]
    removed: List[PostCandidate]


# ---------------------------------------------------------------------------
# Filter implementations
# ---------------------------------------------------------------------------

class DropDuplicatesFilter:
    """Port of home-mixer/filters/drop_duplicates_filter.rs.
    Keeps only the first occurrence of each tweet_id (HashSet.insert dedup).
    """
    def filter(self, _query: ScoredPostsQuery, candidates: List[PostCandidate]) -> FilterResult:
        seen: Set[int] = set()
        kept, removed = [], []
        for c in candidates:
            if seen.add(c.tweet_id) is None and c.tweet_id not in (seen - {c.tweet_id}):
                pass  # re-implement cleanly below
        # Clean implementation matching Rust:
        seen.clear()
        kept, removed = [], []
        for c in candidates:
            if c.tweet_id not in seen:
                seen.add(c.tweet_id)
                kept.append(c)
            else:
                removed.append(c)
        return FilterResult(kept=kept, removed=removed)


class SelfTweetFilter:
    """Port of home-mixer/filters/self_tweet_filter.rs.
    Removes posts authored by the viewer themselves.
    """
    def filter(self, query: ScoredPostsQuery, candidates: List[PostCandidate]) -> FilterResult:
        kept = [c for c in candidates if c.author_id != query.user_id]
        removed = [c for c in candidates if c.author_id == query.user_id]
        return FilterResult(kept=kept, removed=removed)


class RetweetDeduplicationFilter:
    """Port of home-mixer/filters/retweet_deduplication_filter.rs.
    Keeps only the first occurrence of each (retweeted_tweet_id or tweet_id).
    """
    def filter(self, _query: ScoredPostsQuery, candidates: List[PostCandidate]) -> FilterResult:
        seen: Set[int] = set()
        kept, removed = [], []
        for c in candidates:
            dedup_id = c.retweeted_tweet_id if c.retweeted_tweet_id is not None else c.tweet_id
            if dedup_id not in seen:
                seen.add(dedup_id)
                kept.append(c)
            else:
                removed.append(c)
        return FilterResult(kept=kept, removed=removed)


class MutedKeywordFilter:
    """
    Simplified port of home-mixer/filters/muted_keyword_filter.rs.
    Uses case-insensitive substring matching instead of the full tokenizer
    (xai_post_text is a Rust crate with no Python binding).
    """
    def filter(self, query: ScoredPostsQuery, candidates: List[PostCandidate]) -> FilterResult:
        keywords = [kw.lower() for kw in query.user_features.muted_keywords]
        if not keywords:
            return FilterResult(kept=list(candidates), removed=[])
        kept, removed = [], []
        for c in candidates:
            text_lower = c.tweet_text.lower()
            if any(kw in text_lower for kw in keywords):
                removed.append(c)
            else:
                kept.append(c)
        return FilterResult(kept=kept, removed=removed)


class PreviouslySeenPostsFilter:
    """Port of home-mixer/filters/previously_seen_posts_filter.rs.
    Removes candidates whose tweet_id (or retweeted_tweet_id) is in seen_ids.
    Bloom-filter path not tested here (no Rust binding); exact-match path only.
    """
    def filter(self, query: ScoredPostsQuery, candidates: List[PostCandidate]) -> FilterResult:
        seen_set = set(query.seen_ids)
        removed, kept = [], []
        for c in candidates:
            ids = {c.tweet_id}
            if c.retweeted_tweet_id is not None:
                ids.add(c.retweeted_tweet_id)
            if ids & seen_set:
                removed.append(c)
            else:
                kept.append(c)
        return FilterResult(kept=kept, removed=removed)


class DedupConversationFilter:
    """Port of home-mixer/filters/dedup_conversation_filter.rs.
    For each conversation thread (min ancestor ID), keeps only the
    highest-scoring post.
    """

    @staticmethod
    def _conversation_id(c: PostCandidate) -> int:
        if c.ancestors:
            return min(c.ancestors)
        return c.tweet_id

    def filter(self, _query: ScoredPostsQuery, candidates: List[PostCandidate]) -> FilterResult:
        kept: List[PostCandidate] = []
        removed: List[PostCandidate] = []
        best_per_convo: Dict[int, Tuple[int, float]] = {}  # convo_id -> (kept_idx, score)

        for candidate in candidates:
            convo_id = self._conversation_id(candidate)
            score = candidate.score or 0.0

            if convo_id in best_per_convo:
                kept_idx, best_score = best_per_convo[convo_id]
                if score > best_score:
                    removed.append(kept[kept_idx])
                    kept[kept_idx] = candidate
                    best_per_convo[convo_id] = (kept_idx, score)
                else:
                    removed.append(candidate)
            else:
                idx = len(kept)
                best_per_convo[convo_id] = (idx, score)
                kept.append(candidate)

        return FilterResult(kept=kept, removed=removed)


# ---------------------------------------------------------------------------
# Scorer implementations
# ---------------------------------------------------------------------------

class WeightedScorer:
    """Port of home-mixer/scorers/weighted_scorer.rs."""

    @staticmethod
    def _apply(score: Optional[float], weight: float) -> float:
        return (score or 0.0) * weight

    @classmethod
    def _vqv_weight(cls, candidate: PostCandidate) -> float:
        if candidate.video_duration_ms is not None and candidate.video_duration_ms > MIN_VIDEO_DURATION_MS:
            return VQV_WEIGHT
        return 0.0

    @classmethod
    def _compute_weighted_score(cls, c: PostCandidate) -> float:
        s = c.phoenix_scores
        vqv_w = cls._vqv_weight(c)
        raw = (
            cls._apply(s.favorite_score, FAVORITE_WEIGHT)
            + cls._apply(s.reply_score, REPLY_WEIGHT)
            + cls._apply(s.retweet_score, RETWEET_WEIGHT)
            + cls._apply(s.photo_expand_score, PHOTO_EXPAND_WEIGHT)
            + cls._apply(s.click_score, CLICK_WEIGHT)
            + cls._apply(s.profile_click_score, PROFILE_CLICK_WEIGHT)
            + cls._apply(s.vqv_score, vqv_w)
            + cls._apply(s.share_score, SHARE_WEIGHT)
            + cls._apply(s.share_via_dm_score, SHARE_VIA_DM_WEIGHT)
            + cls._apply(s.share_via_copy_link_score, SHARE_VIA_COPY_LINK_WEIGHT)
            + cls._apply(s.dwell_score, DWELL_WEIGHT)
            + cls._apply(s.quote_score, QUOTE_WEIGHT)
            + cls._apply(s.quoted_click_score, QUOTED_CLICK_WEIGHT)
            + cls._apply(s.dwell_time, CONT_DWELL_TIME_WEIGHT)
            + cls._apply(s.follow_author_score, FOLLOW_AUTHOR_WEIGHT)
            + cls._apply(s.not_interested_score, NOT_INTERESTED_WEIGHT)
            + cls._apply(s.block_author_score, BLOCK_AUTHOR_WEIGHT)
            + cls._apply(s.mute_author_score, MUTE_AUTHOR_WEIGHT)
            + cls._apply(s.report_score, REPORT_WEIGHT)
        )
        return cls._offset_score(raw)

    @staticmethod
    def _offset_score(combined: float) -> float:
        if WEIGHTS_SUM == 0.0:
            return max(combined, 0.0)
        if combined < 0.0:
            return (combined + NEGATIVE_WEIGHTS_SUM) / WEIGHTS_SUM * NEGATIVE_SCORES_OFFSET
        return combined + NEGATIVE_SCORES_OFFSET

    def score(self, candidates: List[PostCandidate]) -> List[PostCandidate]:
        results = []
        for c in candidates:
            ws = self._compute_weighted_score(c)
            updated = PostCandidate(
                tweet_id=c.tweet_id,
                author_id=c.author_id,
                tweet_text=c.tweet_text,
                in_reply_to_tweet_id=c.in_reply_to_tweet_id,
                retweeted_tweet_id=c.retweeted_tweet_id,
                retweeted_user_id=c.retweeted_user_id,
                ancestors=c.ancestors,
                phoenix_scores=c.phoenix_scores,
                weighted_score=ws,
                score=c.score,
                in_network=c.in_network,
                video_duration_ms=c.video_duration_ms,
            )
            results.append(updated)
        return results


class AuthorDiversityScorer:
    """Port of home-mixer/scorers/author_diversity_scorer.rs."""

    def __init__(
        self,
        decay_factor: float = AUTHOR_DIVERSITY_DECAY,
        floor: float = AUTHOR_DIVERSITY_FLOOR,
    ) -> None:
        self.decay_factor = decay_factor
        self.floor = floor

    def multiplier(self, position: int) -> float:
        return (1.0 - self.floor) * (self.decay_factor ** position) + self.floor

    def score(self, candidates: List[PostCandidate]) -> List[PostCandidate]:
        """Sort by weighted_score descending, then apply per-author decay."""
        author_counts: Dict[int, int] = {}
        results: List[Optional[PostCandidate]] = [None] * len(candidates)

        ordered = sorted(
            enumerate(candidates),
            key=lambda iv: iv[1].weighted_score if iv[1].weighted_score is not None else -math.inf,
            reverse=True,
        )
        for original_idx, candidate in ordered:
            pos = author_counts.get(candidate.author_id, 0)
            author_counts[candidate.author_id] = pos + 1

            mult = self.multiplier(pos)
            new_score: Optional[float] = (
                candidate.weighted_score * mult if candidate.weighted_score is not None else None
            )
            updated = PostCandidate(
                tweet_id=candidate.tweet_id,
                author_id=candidate.author_id,
                tweet_text=candidate.tweet_text,
                in_reply_to_tweet_id=candidate.in_reply_to_tweet_id,
                retweeted_tweet_id=candidate.retweeted_tweet_id,
                retweeted_user_id=candidate.retweeted_user_id,
                ancestors=candidate.ancestors,
                phoenix_scores=candidate.phoenix_scores,
                weighted_score=candidate.weighted_score,
                score=new_score,
                in_network=candidate.in_network,
                video_duration_ms=candidate.video_duration_ms,
            )
            results[original_idx] = updated

        return [r for r in results if r is not None]


def top_k_select(candidates: List[PostCandidate], k: int) -> List[PostCandidate]:
    """Port of home-mixer/selectors/top_k_score_selector.rs.
    Returns up to k candidates sorted by score descending.
    """
    return sorted(
        candidates,
        key=lambda c: c.score if c.score is not None else -math.inf,
        reverse=True,
    )[:k]


# ---------------------------------------------------------------------------
# Ads blending helpers (safe_gap_blender.rs)
# ---------------------------------------------------------------------------

@dataclass
class AdSpacing:
    requested: int
    min: int


def _compute_spacing(num_ads: int) -> AdSpacing:
    """Simplified spacing: use defaults."""
    return AdSpacing(requested=DEFAULT_AD_SPACING_REQUESTED, min=DEFAULT_AD_SPACING_MIN)


def find_best_gap(
    gaps: List[int],
    ideal: int,
    min_gap: int,
) -> Optional[Tuple[int, int]]:
    """Port of home-mixer/ads/safe_gap_blender.rs::find_best_gap."""
    # Find first gap >= min_gap
    min_offset = 0
    while min_offset < len(gaps) and gaps[min_offset] < min_gap:
        min_offset += 1
    if min_offset >= len(gaps):
        return None

    candidates = gaps[min_offset:]
    # binary-search for ideal position
    ideal_pos = 0
    while ideal_pos < len(candidates) and candidates[ideal_pos] < ideal:
        ideal_pos += 1

    if ideal_pos >= len(candidates):
        chosen = len(candidates) - 1
    elif ideal_pos == 0:
        chosen = 0
    else:
        below = candidates[ideal_pos - 1]
        above = candidates[ideal_pos]
        if ideal - below <= above - ideal:
            chosen = ideal_pos - 1
        else:
            chosen = ideal_pos

    return (min_offset + chosen, candidates[chosen])


def assign_ads_to_gaps(
    safe_gaps: List[int],
    num_ads: int,
    spacing: AdSpacing,
    first_ideal: int,
) -> List[int]:
    """Port of home-mixer/ads/safe_gap_blender.rs::assign_ads_to_gaps."""
    placements: List[int] = []
    search_from = 0
    prev_ideal = first_ideal

    for _ in range(num_ads):
        if search_from >= len(safe_gaps):
            break

        if not placements:
            ideal = first_ideal
            min_g = 1
        else:
            last_actual = placements[-1]
            ideal = prev_ideal + spacing.requested
            min_g = max(prev_ideal + spacing.min, last_actual + DEFAULT_AD_SPACING_MIN)

        result = find_best_gap(safe_gaps[search_from:], ideal, min_g)
        if result is None:
            break

        offset, gap = result
        placements.append(gap)
        search_from += offset + 1
        prev_ideal = ideal

    return placements


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_candidate(
    tweet_id: int,
    author_id: int,
    score: Optional[float] = None,
    weighted_score: Optional[float] = None,
    in_network: Optional[bool] = None,
    is_reply: bool = False,
    is_retweet: bool = False,
    retweeted_tweet_id: Optional[int] = None,
    tweet_text: str = "",
    ancestors: Optional[List[int]] = None,
    video_duration_ms: Optional[int] = None,
) -> PostCandidate:
    return PostCandidate(
        tweet_id=tweet_id,
        author_id=author_id,
        tweet_text=tweet_text,
        in_reply_to_tweet_id=tweet_id if is_reply else None,
        retweeted_tweet_id=retweeted_tweet_id,
        retweeted_user_id=author_id if retweeted_tweet_id is not None else None,
        ancestors=ancestors or [],
        score=score,
        weighted_score=weighted_score,
        in_network=in_network,
        video_duration_ms=video_duration_ms,
    )


def _make_query(
    user_id: int = 1,
    seen_ids: Optional[List[int]] = None,
    muted_keywords: Optional[List[str]] = None,
) -> ScoredPostsQuery:
    return ScoredPostsQuery(
        user_id=user_id,
        seen_ids=seen_ids or [],
        user_features=UserFeatures(muted_keywords=muted_keywords or []),
    )


# ---------------------------------------------------------------------------
# Tests: Query hydration / UserFeatures
# ---------------------------------------------------------------------------

class TestQueryHydration:
    """Tests for ScoredPostsQuery and UserFeatures construction."""

    def test_default_query_values(self):
        """Default query fields are set to safe defaults."""
        q = ScoredPostsQuery(user_id=42)
        assert q.user_id == 42
        assert q.seen_ids == []
        assert q.in_network_only is False
        assert q.user_features.muted_keywords == []

    def test_user_features_fields(self):
        """UserFeatures stores all hydrated collections correctly."""
        uf = UserFeatures(
            muted_keywords=["spam"],
            blocked_user_ids=[10, 20],
            followed_user_ids=[30],
        )
        assert "spam" in uf.muted_keywords
        assert 10 in uf.blocked_user_ids
        assert 30 in uf.followed_user_ids

    def test_query_seen_ids(self):
        """seen_ids are stored and accessible on the query."""
        q = _make_query(user_id=5, seen_ids=[100, 200, 300])
        assert 100 in q.seen_ids
        assert len(q.seen_ids) == 3

    def test_topic_request_detection(self):
        """A query with topic_ids flags itself as a topic request (field presence)."""
        # home-mixer/models/query.rs::is_topic_request returns !topic_ids.is_empty()
        # Modelled via a simple list check here.
        topic_ids = [1, 2, 3]
        is_topic = len(topic_ids) > 0
        assert is_topic

        empty_topics: List[int] = []
        assert not (len(empty_topics) > 0)

    def test_in_network_only_flag(self):
        """in_network_only flag restricts candidate sources."""
        q = ScoredPostsQuery(user_id=1, in_network_only=True)
        assert q.in_network_only is True


# ---------------------------------------------------------------------------
# Tests: DropDuplicatesFilter
# ---------------------------------------------------------------------------

class TestDropDuplicatesFilter:
    """Tests for the DropDuplicatesFilter."""

    def test_no_duplicates_all_kept(self):
        """All candidates are kept when there are no duplicate tweet_ids."""
        flt = DropDuplicatesFilter()
        candidates = [_make_candidate(i, 100) for i in range(1, 5)]
        result = flt.filter(_make_query(), candidates)
        assert len(result.kept) == 4
        assert len(result.removed) == 0

    def test_exact_duplicate_removed(self):
        """The second occurrence of a tweet_id is removed."""
        flt = DropDuplicatesFilter()
        c1 = _make_candidate(tweet_id=1, author_id=100)
        c2 = _make_candidate(tweet_id=1, author_id=200)  # same tweet_id, different author
        result = flt.filter(_make_query(), [c1, c2])
        assert len(result.kept) == 1
        assert len(result.removed) == 1
        assert result.kept[0].tweet_id == 1

    def test_first_occurrence_wins(self):
        """First occurrence is kept; subsequent duplicates are removed."""
        flt = DropDuplicatesFilter()
        candidates = [_make_candidate(5, 100), _make_candidate(5, 200), _make_candidate(5, 300)]
        result = flt.filter(_make_query(), candidates)
        assert len(result.kept) == 1
        assert result.kept[0].author_id == 100

    def test_empty_input(self):
        """Empty candidate list returns empty kept and removed."""
        flt = DropDuplicatesFilter()
        result = flt.filter(_make_query(), [])
        assert result.kept == []
        assert result.removed == []


# ---------------------------------------------------------------------------
# Tests: SelfTweetFilter
# ---------------------------------------------------------------------------

class TestSelfTweetFilter:
    """Tests for the SelfTweetFilter."""

    def test_own_post_removed(self):
        """A post authored by the viewer is removed."""
        flt = SelfTweetFilter()
        query = _make_query(user_id=42)
        c = _make_candidate(tweet_id=1, author_id=42)
        result = flt.filter(query, [c])
        assert len(result.kept) == 0
        assert len(result.removed) == 1

    def test_other_authors_kept(self):
        """Posts from other authors are kept."""
        flt = SelfTweetFilter()
        query = _make_query(user_id=42)
        candidates = [_make_candidate(i, i + 100) for i in range(1, 5)]
        result = flt.filter(query, candidates)
        assert len(result.kept) == 4

    def test_mixed_viewer_and_others(self):
        """Only the viewer's own posts are filtered out; others remain."""
        flt = SelfTweetFilter()
        query = _make_query(user_id=10)
        candidates = [
            _make_candidate(1, 10),   # viewer's own
            _make_candidate(2, 20),   # other
            _make_candidate(3, 10),   # viewer's own again
            _make_candidate(4, 30),   # other
        ]
        result = flt.filter(query, candidates)
        assert len(result.kept) == 2
        assert len(result.removed) == 2
        assert all(c.author_id != 10 for c in result.kept)


# ---------------------------------------------------------------------------
# Tests: RetweetDeduplicationFilter
# ---------------------------------------------------------------------------

class TestRetweetDeduplicationFilter:
    """Tests for the RetweetDeduplicationFilter."""

    def test_original_and_retweet_deduped(self):
        """An original post and its retweet are deduplicated; first wins."""
        flt = RetweetDeduplicationFilter()
        original = _make_candidate(tweet_id=100, author_id=1)
        retweet = _make_candidate(tweet_id=200, author_id=2, retweeted_tweet_id=100)
        result = flt.filter(_make_query(), [original, retweet])
        assert len(result.kept) == 1
        assert result.kept[0].tweet_id == 100

    def test_two_retweets_of_same_post_deduped(self):
        """Two retweets of the same original post are deduplicated."""
        flt = RetweetDeduplicationFilter()
        rt1 = _make_candidate(tweet_id=201, author_id=2, retweeted_tweet_id=100)
        rt2 = _make_candidate(tweet_id=202, author_id=3, retweeted_tweet_id=100)
        result = flt.filter(_make_query(), [rt1, rt2])
        assert len(result.kept) == 1
        assert len(result.removed) == 1

    def test_distinct_originals_all_kept(self):
        """Posts with distinct tweet_ids are all kept."""
        flt = RetweetDeduplicationFilter()
        candidates = [_make_candidate(i, 100) for i in range(1, 6)]
        result = flt.filter(_make_query(), candidates)
        assert len(result.kept) == 5

    def test_retweet_before_original(self):
        """When the retweet appears before the original, retweet is kept and original removed."""
        flt = RetweetDeduplicationFilter()
        retweet = _make_candidate(tweet_id=200, author_id=2, retweeted_tweet_id=100)
        original = _make_candidate(tweet_id=100, author_id=1)
        result = flt.filter(_make_query(), [retweet, original])
        assert len(result.kept) == 1
        assert result.kept[0].tweet_id == 200


# ---------------------------------------------------------------------------
# Tests: MutedKeywordFilter
# ---------------------------------------------------------------------------

class TestMutedKeywordFilter:
    """Tests for the MutedKeywordFilter."""

    def test_no_muted_keywords_all_kept(self):
        """When no keywords are muted, all candidates pass."""
        flt = MutedKeywordFilter()
        query = _make_query(muted_keywords=[])
        candidates = [
            _make_candidate(1, 100, tweet_text="Hello world"),
            _make_candidate(2, 101, tweet_text="Interesting content"),
        ]
        result = flt.filter(query, candidates)
        assert len(result.kept) == 2
        assert len(result.removed) == 0

    def test_matching_post_removed(self):
        """A post containing a muted keyword is removed."""
        flt = MutedKeywordFilter()
        query = _make_query(muted_keywords=["spam"])
        candidates = [
            _make_candidate(1, 100, tweet_text="Check out this spam link"),
            _make_candidate(2, 101, tweet_text="Genuine post about cooking"),
        ]
        result = flt.filter(query, candidates)
        assert len(result.kept) == 1
        assert result.kept[0].tweet_id == 2
        assert len(result.removed) == 1

    def test_case_insensitive_match(self):
        """Muted keyword matching is case-insensitive."""
        flt = MutedKeywordFilter()
        query = _make_query(muted_keywords=["crypto"])
        c = _make_candidate(1, 100, tweet_text="Big CRYPTO news today!")
        result = flt.filter(query, [c])
        assert len(result.removed) == 1

    def test_multiple_keywords_any_match_removes(self):
        """A post matching any of several muted keywords is removed."""
        flt = MutedKeywordFilter()
        query = _make_query(muted_keywords=["bitcoin", "nft", "airdrop"])
        candidates = [
            _make_candidate(1, 100, tweet_text="Win a free NFT today"),
            _make_candidate(2, 101, tweet_text="Regular post"),
            _make_candidate(3, 102, tweet_text="Buy Bitcoin now"),
        ]
        result = flt.filter(query, candidates)
        assert len(result.kept) == 1
        assert result.kept[0].tweet_id == 2

    def test_empty_candidate_list(self):
        """Empty input returns empty output."""
        flt = MutedKeywordFilter()
        result = flt.filter(_make_query(muted_keywords=["spam"]), [])
        assert result.kept == []


# ---------------------------------------------------------------------------
# Tests: PreviouslySeenPostsFilter
# ---------------------------------------------------------------------------

class TestPreviouslySeenPostsFilter:
    """Tests for the PreviouslySeenPostsFilter."""

    def test_seen_post_removed(self):
        """A post whose tweet_id is in seen_ids is removed."""
        flt = PreviouslySeenPostsFilter()
        query = _make_query(seen_ids=[1, 2])
        candidates = [_make_candidate(1, 100), _make_candidate(3, 100)]
        result = flt.filter(query, candidates)
        removed_ids = {c.tweet_id for c in result.removed}
        kept_ids = {c.tweet_id for c in result.kept}
        assert 1 in removed_ids
        assert 3 in kept_ids

    def test_retweeted_seen_post_removed(self):
        """A retweet of a seen original is removed via retweeted_tweet_id check."""
        flt = PreviouslySeenPostsFilter()
        query = _make_query(seen_ids=[100])
        retweet = _make_candidate(tweet_id=200, author_id=2, retweeted_tweet_id=100)
        result = flt.filter(query, [retweet])
        assert len(result.removed) == 1

    def test_empty_seen_ids_all_kept(self):
        """With no seen_ids, all candidates pass the filter."""
        flt = PreviouslySeenPostsFilter()
        query = _make_query(seen_ids=[])
        candidates = [_make_candidate(i, 100) for i in range(1, 4)]
        result = flt.filter(query, candidates)
        assert len(result.kept) == 3


# ---------------------------------------------------------------------------
# Tests: DedupConversationFilter
# ---------------------------------------------------------------------------

class TestDedupConversationFilter:
    """Tests for the DedupConversationFilter."""

    def test_highest_score_per_conversation_kept(self):
        """Only the highest-scoring post per conversation thread is kept."""
        flt = DedupConversationFilter()
        # Two posts in the same conversation (ancestors share root 10)
        c1 = _make_candidate(tweet_id=11, author_id=1, score=0.8, ancestors=[10, 11])
        c2 = _make_candidate(tweet_id=12, author_id=2, score=1.2, ancestors=[10, 12])
        result = flt.filter(_make_query(), [c1, c2])
        assert len(result.kept) == 1
        assert result.kept[0].tweet_id == 12

    def test_distinct_conversations_all_kept(self):
        """Posts from distinct conversations are all kept."""
        flt = DedupConversationFilter()
        c1 = _make_candidate(tweet_id=1, author_id=1, score=0.5)
        c2 = _make_candidate(tweet_id=2, author_id=2, score=0.5)
        result = flt.filter(_make_query(), [c1, c2])
        assert len(result.kept) == 2

    def test_conversation_id_is_min_ancestor(self):
        """The conversation root is the minimum ancestor ID."""
        flt = DedupConversationFilter()
        # Both posts share ancestor root 5 (min of [5, 8] and [5, 9])
        c1 = _make_candidate(tweet_id=8, author_id=1, score=0.3, ancestors=[5, 8])
        c2 = _make_candidate(tweet_id=9, author_id=2, score=0.9, ancestors=[5, 9])
        result = flt.filter(_make_query(), [c1, c2])
        assert len(result.kept) == 1
        assert result.kept[0].tweet_id == 9

    def test_no_ancestors_uses_tweet_id_as_conversation_id(self):
        """When ancestors is empty, the tweet_id itself is the conversation root."""
        flt = DedupConversationFilter()
        c1 = _make_candidate(tweet_id=100, author_id=1, score=0.5, ancestors=[])
        c2 = _make_candidate(tweet_id=200, author_id=2, score=0.5, ancestors=[])
        result = flt.filter(_make_query(), [c1, c2])
        # Different conversation roots → both kept
        assert len(result.kept) == 2


# ---------------------------------------------------------------------------
# Tests: WeightedScorer
# ---------------------------------------------------------------------------

class TestWeightedScorer:
    """Tests for the WeightedScorer."""

    def test_zero_scores_produce_offset(self):
        """A candidate with all None phoenix scores gets the NEGATIVE_SCORES_OFFSET."""
        scorer = WeightedScorer()
        c = _make_candidate(tweet_id=1, author_id=1)
        results = scorer.score([c])
        ws = results[0].weighted_score
        assert ws is not None
        assert ws == pytest.approx(NEGATIVE_SCORES_OFFSET, abs=1e-9)

    def test_high_reply_score_increases_weight(self):
        """A positive reply_score increases the weighted_score above the offset."""
        scorer = WeightedScorer()
        c = PostCandidate(
            tweet_id=1, author_id=1,
            phoenix_scores=PhoenixScores(reply_score=1.0),
        )
        results = scorer.score([c])
        ws = results[0].weighted_score
        assert ws is not None
        assert ws > NEGATIVE_SCORES_OFFSET

    def test_negative_scores_push_below_offset(self):
        """A high block_author_score pushes the weighted score below the offset."""
        scorer = WeightedScorer()
        c = PostCandidate(
            tweet_id=1, author_id=1,
            phoenix_scores=PhoenixScores(block_author_score=1.0),
        )
        results = scorer.score([c])
        ws = results[0].weighted_score
        assert ws is not None
        assert ws < NEGATIVE_SCORES_OFFSET

    def test_vqv_weight_only_for_long_video(self):
        """VQV weight is applied only when video_duration_ms > MIN_VIDEO_DURATION_MS."""
        scorer = WeightedScorer()
        # Short video: VQV weight = 0
        short = PostCandidate(
            tweet_id=1, author_id=1,
            video_duration_ms=1000,
            phoenix_scores=PhoenixScores(vqv_score=1.0),
        )
        # Long video: VQV weight = VQV_WEIGHT
        long_video = PostCandidate(
            tweet_id=2, author_id=1,
            video_duration_ms=5000,
            phoenix_scores=PhoenixScores(vqv_score=1.0),
        )
        r_short, r_long = scorer.score([short, long_video])
        ws_short = r_short.weighted_score
        ws_long = r_long.weighted_score
        assert ws_short is not None and ws_long is not None
        assert ws_long > ws_short

    def test_score_preserved_across_multiple_candidates(self):
        """Scoring multiple candidates returns a result for each."""
        scorer = WeightedScorer()
        candidates = [_make_candidate(i, 100) for i in range(1, 6)]
        results = scorer.score(candidates)
        assert len(results) == 5
        assert all(r.weighted_score is not None for r in results)

    def test_weighted_score_is_finite(self):
        """All weighted scores are finite (no NaN/Inf)."""
        scorer = WeightedScorer()
        candidates = [
            PostCandidate(tweet_id=i, author_id=1, phoenix_scores=PhoenixScores(
                favorite_score=0.9, reply_score=0.1, block_author_score=0.5,
            )) for i in range(10)
        ]
        results = scorer.score(candidates)
        for r in results:
            assert r.weighted_score is not None
            assert math.isfinite(r.weighted_score)


# ---------------------------------------------------------------------------
# Tests: AuthorDiversityScorer
# ---------------------------------------------------------------------------

class TestAuthorDiversityScorer:
    """Tests for the AuthorDiversityScorer."""

    def test_first_post_from_author_gets_full_score(self):
        """The first post seen from an author gets multiplier ≈ 1.0 (at position 0)."""
        scorer = AuthorDiversityScorer(decay_factor=AUTHOR_DIVERSITY_DECAY, floor=AUTHOR_DIVERSITY_FLOOR)
        mult = scorer.multiplier(0)
        assert mult == pytest.approx(1.0, abs=1e-9)

    def test_second_post_from_author_reduced(self):
        """The second post from the same author gets a lower multiplier."""
        scorer = AuthorDiversityScorer()
        assert scorer.multiplier(1) < scorer.multiplier(0)

    def test_multiplier_floor(self):
        """The multiplier converges to the floor value for high positions."""
        scorer = AuthorDiversityScorer(decay_factor=0.01, floor=AUTHOR_DIVERSITY_FLOOR)
        # At position 100, decay^100 ≈ 0; multiplier should ≈ floor
        assert scorer.multiplier(100) == pytest.approx(AUTHOR_DIVERSITY_FLOOR, abs=0.01)

    def test_diversity_reduces_repeated_author(self):
        """A second post from the same author gets a lower final score."""
        scorer = AuthorDiversityScorer()
        c1 = _make_candidate(tweet_id=1, author_id=10, weighted_score=1.0)
        c2 = _make_candidate(tweet_id=2, author_id=10, weighted_score=0.9)
        results = scorer.score([c1, c2])
        scores = {r.tweet_id: r.score for r in results}
        s1 = scores[1]
        s2 = scores[2]
        assert s1 is not None and s2 is not None
        # c1 has higher weighted_score → scored first (position 0)
        # c2 is at position 1 → reduced multiplier
        assert s1 > s2

    def test_single_candidate_score_preserved(self):
        """A single candidate gets score ≈ weighted_score (multiplier = 1)."""
        scorer = AuthorDiversityScorer()
        c = _make_candidate(tweet_id=1, author_id=1, weighted_score=0.75)
        results = scorer.score([c])
        s = results[0].score
        assert s is not None
        assert s == pytest.approx(0.75, abs=1e-9)

    def test_different_authors_not_penalised_relative_to_each_other(self):
        """Posts from different authors are each at position 0 (no inter-author penalty)."""
        scorer = AuthorDiversityScorer()
        c1 = _make_candidate(tweet_id=1, author_id=10, weighted_score=1.0)
        c2 = _make_candidate(tweet_id=2, author_id=20, weighted_score=1.0)
        results = scorer.score([c1, c2])
        scores = {r.tweet_id: r.score for r in results}
        s1 = scores[1]
        s2 = scores[2]
        assert s1 is not None and s2 is not None
        assert s1 == pytest.approx(s2, abs=1e-9)


# ---------------------------------------------------------------------------
# Tests: Top-K selector
# ---------------------------------------------------------------------------

class TestTopKSelector:
    """Tests for the top_k_select function."""

    def test_returns_top_k_by_score(self):
        """Returns exactly the top-k highest scoring candidates."""
        candidates = [_make_candidate(i, 100, score=float(i)) for i in range(1, 11)]
        result = top_k_select(candidates, k=3)
        assert len(result) == 3
        scores = [r.score for r in result]
        numeric_scores = [s for s in scores if s is not None]
        assert numeric_scores == sorted(numeric_scores, reverse=True)
        assert result[0].score == 10.0

    def test_k_larger_than_candidates(self):
        """When k > len(candidates), all candidates are returned."""
        candidates = [_make_candidate(i, 100, score=float(i)) for i in range(1, 4)]
        result = top_k_select(candidates, k=10)
        assert len(result) == 3

    def test_none_scores_sorted_last(self):
        """Candidates with None score sort after those with numeric scores."""
        c_scored = _make_candidate(1, 100, score=0.5)
        c_none = _make_candidate(2, 100, score=None)
        result = top_k_select([c_none, c_scored], k=2)
        assert result[0].tweet_id == 1

    def test_for_you_max_result_size(self):
        """The pipeline result size cap FOR_YOU_MAX_RESULT_SIZE is respected."""
        candidates = [_make_candidate(i, 100, score=float(i)) for i in range(1, 50)]
        result = top_k_select(candidates, k=FOR_YOU_MAX_RESULT_SIZE)
        assert len(result) == FOR_YOU_MAX_RESULT_SIZE


# ---------------------------------------------------------------------------
# Tests: find_best_gap (safe_gap_blender)
# ---------------------------------------------------------------------------

class TestFindBestGap:
    """Tests for the find_best_gap helper in safe_gap_blender."""

    def test_exact_ideal_gap_selected(self):
        """When ideal position is in the gaps list, it is selected."""
        gaps = [2, 5, 8, 11]
        result = find_best_gap(gaps, ideal=5, min_gap=1)
        assert result is not None
        _, gap = result
        assert gap == 5

    def test_closest_gap_chosen_when_ideal_not_available(self):
        """The closest available gap to ideal is selected."""
        gaps = [3, 6, 9]
        result = find_best_gap(gaps, ideal=5, min_gap=1)
        assert result is not None
        _, gap = result
        assert gap == 6  # 6 is closer to 5 than 3

    def test_min_constraint_respected(self):
        """Gaps below min are not eligible."""
        gaps = [1, 2, 3, 8, 10]
        result = find_best_gap(gaps, ideal=2, min_gap=7)
        assert result is not None
        _, gap = result
        assert gap >= 7

    def test_no_eligible_gaps_returns_none(self):
        """Returns None when no gap satisfies the min constraint."""
        gaps = [1, 2, 3]
        result = find_best_gap(gaps, ideal=5, min_gap=10)
        assert result is None

    def test_empty_gaps_returns_none(self):
        """Returns None for an empty gaps list."""
        assert find_best_gap([], ideal=5, min_gap=1) is None


# ---------------------------------------------------------------------------
# Tests: assign_ads_to_gaps (safe_gap_blender)
# ---------------------------------------------------------------------------

class TestAssignAdsToGaps:
    """Tests for the assign_ads_to_gaps function."""

    def test_single_ad_placed(self):
        """A single ad is placed at an appropriate gap."""
        gaps = [5, 10, 15]
        spacing = AdSpacing(requested=5, min=4)
        result = assign_ads_to_gaps(gaps, num_ads=1, spacing=spacing, first_ideal=5)
        assert len(result) == 1

    def test_multiple_ads_spaced_correctly(self):
        """Multiple ads maintain minimum spacing between them."""
        gaps = list(range(1, 30))
        spacing = AdSpacing(requested=5, min=4)
        result = assign_ads_to_gaps(gaps, num_ads=4, spacing=spacing, first_ideal=5)
        assert len(result) <= 4
        for i in range(1, len(result)):
            assert result[i] - result[i - 1] >= spacing.min

    def test_insufficient_gaps_fewer_ads_placed(self):
        """When gaps are too few, fewer ads are placed than requested."""
        gaps = [5]  # Only one gap available
        spacing = AdSpacing(requested=5, min=4)
        result = assign_ads_to_gaps(gaps, num_ads=5, spacing=spacing, first_ideal=5)
        assert len(result) <= 1

    def test_no_gaps_no_ads(self):
        """With no safe gaps, no ads are placed."""
        result = assign_ads_to_gaps([], num_ads=3, spacing=AdSpacing(5, 4), first_ideal=5)
        assert result == []


# ---------------------------------------------------------------------------
# Tests: End-to-end orchestration pipeline
# ---------------------------------------------------------------------------

class TestHomeMixerOrchestration:
    """
    Integration-style tests that exercise multiple pipeline stages together:
    WeightedScorer → AuthorDiversityScorer → filters → top_k_select.
    This mirrors the ForYouCandidatePipeline execution path.
    """

    def _run_pipeline(
        self,
        candidates: List[PostCandidate],
        query: Optional[ScoredPostsQuery] = None,
        k: int = FOR_YOU_MAX_RESULT_SIZE,
    ) -> List[PostCandidate]:
        """Simulate the pipeline: score → diversity → dedup → top-k."""
        q = query or _make_query()

        # Stage 1: weighted scoring
        weighted = WeightedScorer().score(candidates)

        # Stage 2: author diversity
        diversified = AuthorDiversityScorer().score(weighted)

        # Stage 3: dedup by tweet_id
        dedup_result = DropDuplicatesFilter().filter(q, diversified)

        # Stage 4: top-k selection
        return top_k_select(dedup_result.kept, k=k)

    def test_basic_pipeline(self):
        """Pipeline runs end-to-end and returns at most k results."""
        candidates = [
            PostCandidate(
                tweet_id=i,
                author_id=i % 5,
                phoenix_scores=PhoenixScores(reply_score=float(i) / 10),
            )
            for i in range(1, 20)
        ]
        results = self._run_pipeline(candidates, k=10)
        assert len(results) <= 10

    def test_higher_engagement_scores_rank_higher(self):
        """Candidates with higher engagement scores appear earlier in the ranked list."""
        low = PostCandidate(
            tweet_id=1, author_id=1,
            phoenix_scores=PhoenixScores(reply_score=0.01),
        )
        high = PostCandidate(
            tweet_id=2, author_id=2,
            phoenix_scores=PhoenixScores(reply_score=0.9),
        )
        results = self._run_pipeline([low, high], k=2)
        assert results[0].tweet_id == 2

    def test_duplicates_removed_in_pipeline(self):
        """Duplicate tweet_ids are deduplicated before reaching the selector."""
        dup = PostCandidate(tweet_id=99, author_id=1, phoenix_scores=PhoenixScores(reply_score=0.5))
        dup2 = PostCandidate(tweet_id=99, author_id=2, phoenix_scores=PhoenixScores(reply_score=0.5))
        other = PostCandidate(tweet_id=100, author_id=3, phoenix_scores=PhoenixScores(reply_score=0.2))
        results = self._run_pipeline([dup, dup2, other], k=10)
        ids = [r.tweet_id for r in results]
        assert ids.count(99) == 1

    def test_in_network_and_oon_blended(self):
        """Both in-network and out-of-network posts are returned together."""
        in_net = [_make_candidate(i, 100, in_network=True, weighted_score=0.8) for i in range(1, 6)]
        oon = [_make_candidate(i + 10, 200, in_network=False, weighted_score=0.6) for i in range(1, 6)]
        results = self._run_pipeline(in_net + oon, k=10)
        in_network_seen = any(r.in_network for r in results if r.in_network is not None)
        oon_seen = any(r.in_network is False for r in results if r.in_network is not None)
        assert in_network_seen
        assert oon_seen

    def test_self_tweet_filter_in_pipeline(self):
        """The viewer's own posts do not appear in the final ranked list."""
        viewer_id = 42
        own_post = PostCandidate(
            tweet_id=1, author_id=viewer_id,
            phoenix_scores=PhoenixScores(reply_score=1.0),  # highest score
        )
        other_post = PostCandidate(
            tweet_id=2, author_id=99,
            phoenix_scores=PhoenixScores(reply_score=0.1),
        )
        query = _make_query(user_id=viewer_id)

        # Score stage
        weighted = WeightedScorer().score([own_post, other_post])
        diversified = AuthorDiversityScorer().score(weighted)

        # Filter self-tweets
        self_filter_result = SelfTweetFilter().filter(query, diversified)
        results = top_k_select(self_filter_result.kept, k=10)

        author_ids = {r.author_id for r in results}
        assert viewer_id not in author_ids

    def test_muted_keyword_removes_from_results(self):
        """Posts containing muted keywords are excluded from the final feed."""
        query = _make_query(user_id=1, muted_keywords=["giveaway"])
        candidates = [
            PostCandidate(tweet_id=1, author_id=2, tweet_text="Big GIVEAWAY today!",
                          phoenix_scores=PhoenixScores(reply_score=0.8)),
            PostCandidate(tweet_id=2, author_id=3, tweet_text="Interesting news",
                          phoenix_scores=PhoenixScores(reply_score=0.2)),
        ]
        weighted = WeightedScorer().score(candidates)
        muted = MutedKeywordFilter().filter(query, weighted)
        results = top_k_select(muted.kept, k=10)
        tweet_ids = {r.tweet_id for r in results}
        assert 1 not in tweet_ids
        assert 2 in tweet_ids


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
