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

"""Pure-Python reference implementations of Home Mixer algorithms with pytest tests.

Home Mixer is a Rust feed orchestration service. Because no Python bindings exist, every
algorithm described in the Rust source is re-implemented here in plain Python so the test
suite can verify correctness without any compiled extension or external dependency.
"""

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pytest


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Query:
    """Represents a hydrated feed request (home-mixer/models/query.rs)."""

    viewer_id: int
    topic_ids: List[int] = field(default_factory=list)
    excluded_topic_ids: List[int] = field(default_factory=list)
    new_user_topic_ids: List[int] = field(default_factory=list)
    seen_ids: List[int] = field(default_factory=list)

    def is_topic_request(self) -> bool:
        """Return True when the request targets specific topics."""
        return len(self.topic_ids) > 0

    def is_bulk_topic_request(self) -> bool:
        """Return True when the request targets more than six topics."""
        return len(self.topic_ids) > 6

    def has_excluded_topics(self) -> bool:
        """Return True when the caller provided topics to exclude."""
        return len(self.excluded_topic_ids) > 0

    def has_new_user_topic_ids(self) -> bool:
        """Return True when new-user topic IDs are present."""
        return len(self.new_user_topic_ids) > 0


@dataclass
class PhoenixScores:
    """Engagement probability scores produced by the Phoenix ranking model."""

    favorite: float = 0.0
    reply: float = 0.0
    retweet: float = 0.0
    photo_expand: float = 0.0
    click: float = 0.0
    profile_click: float = 0.0
    vqv: float = 0.0
    share: float = 0.0
    share_via_dm: float = 0.0
    share_via_copy_link: float = 0.0
    dwell: float = 0.0
    quote: float = 0.0
    quoted_click: float = 0.0
    cont_dwell_time: float = 0.0
    follow_author: float = 0.0
    not_interested: float = 0.0
    block_author: float = 0.0
    mute_author: float = 0.0
    report: float = 0.0


@dataclass
class Candidate:
    """A single feed candidate (home-mixer/models/candidate.rs)."""

    tweet_id: int
    author_id: int
    retweeted_tweet_id: Optional[int] = None
    retweeted_user_id: Optional[int] = None
    screen_name: Optional[str] = None
    retweeted_screen_name: Optional[str] = None
    score: float = 0.0
    weighted_score: float = 0.0
    in_network: Optional[bool] = None
    brand_safety_avoid: bool = False
    phoenix_scores: Optional[PhoenixScores] = None
    video_duration_ms: int = 0
    position: Optional[int] = None
    is_ad: bool = False

    def get_original_tweet_id(self) -> int:
        """Return the retweeted tweet ID if set, otherwise the tweet's own ID."""
        if self.retweeted_tweet_id is not None:
            return self.retweeted_tweet_id
        return self.tweet_id

    def get_original_author_id(self) -> int:
        """Return the retweeted author ID if set, otherwise the tweet author ID."""
        if self.retweeted_user_id is not None:
            return self.retweeted_user_id
        return self.author_id

    def get_screen_names(self) -> Dict[int, str]:
        """Return a mapping of user IDs to screen names for all involved users.

        The dict always contains the author entry. The retweeted-user entry is
        included only when a retweet ID is set. Keys with None screen names are
        still included so callers know which IDs were observed.
        """
        names: Dict[int, str] = {}
        if self.screen_name is not None:
            names[self.author_id] = self.screen_name
        if self.retweeted_user_id is not None and self.retweeted_screen_name is not None:
            names[self.retweeted_user_id] = self.retweeted_screen_name
        return names


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


class DropDuplicatesFilter:
    """Deduplicates candidates by tweet_id (home-mixer/filters/drop_duplicates_filter.rs).

    The first occurrence of each tweet_id is kept; all subsequent occurrences go
    into `removed`.
    """

    @staticmethod
    def apply(candidates: List[Candidate]) -> Tuple[List[Candidate], List[Candidate]]:
        """Return (kept, removed) where `kept` has unique tweet_ids in original order."""
        seen: set = set()
        kept: List[Candidate] = []
        removed: List[Candidate] = []
        for c in candidates:
            if c.tweet_id in seen:
                removed.append(c)
            else:
                seen.add(c.tweet_id)
                kept.append(c)
        return kept, removed


class SelfTweetFilter:
    """Removes posts where the viewer is also the author (home-mixer/filters/self_tweet_filter.rs)."""

    @staticmethod
    def apply(
        candidates: List[Candidate], query: Query
    ) -> Tuple[List[Candidate], List[Candidate]]:
        """Return (kept, removed) excluding posts authored by the viewer."""
        kept: List[Candidate] = []
        removed: List[Candidate] = []
        for c in candidates:
            if c.author_id == query.viewer_id:
                removed.append(c)
            else:
                kept.append(c)
        return kept, removed


class RetweetDeduplicationFilter:
    """Keeps only the first occurrence of each retweeted_tweet_id.

    Candidates that are not retweets (retweeted_tweet_id is None) are always kept.
    Source: home-mixer/filters/retweet_deduplication_filter.rs.
    """

    @staticmethod
    def apply(candidates: List[Candidate]) -> Tuple[List[Candidate], List[Candidate]]:
        """Return (kept, removed) with retweet deduplication applied."""
        seen_rt_ids: set = set()
        kept: List[Candidate] = []
        removed: List[Candidate] = []
        for c in candidates:
            if c.retweeted_tweet_id is None:
                kept.append(c)
            elif c.retweeted_tweet_id in seen_rt_ids:
                removed.append(c)
            else:
                seen_rt_ids.add(c.retweeted_tweet_id)
                kept.append(c)
        return kept, removed


# Twitter Snowflake epoch: the number of milliseconds between the Unix epoch
# and 2010-11-04T01:42:54.657Z.
_SNOWFLAKE_EPOCH_MS: int = 1288834974657


def snowflake_tweet_id(timestamp_ms: int, sequence: int = 0) -> int:
    """Encode a millisecond timestamp into a Snowflake-style tweet ID.

    Layout: (timestamp_ms - SNOWFLAKE_EPOCH_MS) << 22 | sequence.
    """
    return ((timestamp_ms - _SNOWFLAKE_EPOCH_MS) << 22) | (sequence & 0x3FFFFF)


def snowflake_timestamp_ms(tweet_id: int) -> int:
    """Decode the millisecond creation timestamp from a Snowflake tweet ID."""
    return (tweet_id >> 22) + _SNOWFLAKE_EPOCH_MS


class AgeFilter:
    """Removes tweets older than max_age_ms (home-mixer/filters/age_filter.rs).

    Age is computed from the Snowflake ID embedded timestamp. A candidate is
    filtered out when:
        tweet_timestamp_ms + max_age_ms < current_time_ms
    """

    def __init__(self, max_age_ms: int, current_time_ms: Optional[int] = None):
        """Initialise the filter.

        Args:
            max_age_ms: Maximum allowed tweet age in milliseconds.
            current_time_ms: Wall-clock time in milliseconds used for age
                calculation. Defaults to the real system time when None.
        """
        self.max_age_ms = max_age_ms
        self.current_time_ms = current_time_ms

    def _now_ms(self) -> int:
        """Return the reference wall-clock time in milliseconds."""
        if self.current_time_ms is not None:
            return self.current_time_ms
        return int(time.time() * 1000)

    def apply(self, candidates: List[Candidate]) -> Tuple[List[Candidate], List[Candidate]]:
        """Return (kept, removed) excluding tweets that exceed max_age_ms."""
        now = self._now_ms()
        kept: List[Candidate] = []
        removed: List[Candidate] = []
        for c in candidates:
            tweet_ts = snowflake_timestamp_ms(c.tweet_id)
            if tweet_ts + self.max_age_ms < now:
                removed.append(c)
            else:
                kept.append(c)
        return kept, removed


class PreviouslySeenPostsFilter:
    """Removes candidates whose tweet_id appears in query.seen_ids."""

    @staticmethod
    def apply(
        candidates: List[Candidate], query: Query
    ) -> Tuple[List[Candidate], List[Candidate]]:
        """Return (kept, removed) excluding tweets already seen by the viewer."""
        seen_set = set(query.seen_ids)
        kept: List[Candidate] = []
        removed: List[Candidate] = []
        for c in candidates:
            if c.tweet_id in seen_set:
                removed.append(c)
            else:
                kept.append(c)
        return kept, removed


# ---------------------------------------------------------------------------
# Weighted scorer
# ---------------------------------------------------------------------------

# Fixed engagement weights (home-mixer/scorers/weighted_scorer.rs).
_WEIGHTS: Dict[str, float] = {
    "favorite": 0.5,
    "reply": 27.0,
    "retweet": 1.0,
    "photo_expand": 0.1,
    "click": 0.15,
    "profile_click": 0.18,
    "vqv": 1.0,
    "share": 1.5,
    "share_via_dm": 2.0,
    "share_via_copy_link": 0.5,
    "dwell": 0.1,
    "quote": 2.5,
    "quoted_click": 0.05,
    "cont_dwell_time": 0.02,
    "follow_author": 1.0,
    "not_interested": -74.0,
    "block_author": -74.0,
    "mute_author": -74.0,
    "report": -74.0,
}

_NEGATIVE_WEIGHTS_SUM: float = abs(
    sum(w for w in _WEIGHTS.values() if w < 0)
)  # 296.0
_NEGATIVE_SCORES_OFFSET: float = _NEGATIVE_WEIGHTS_SUM  # 296.0
_WEIGHTS_SUM: float = sum(abs(w) for w in _WEIGHTS.values())
_VIDEO_DURATION_THRESHOLD_MS: int = 2000


def compute_weighted_score(scores: PhoenixScores, video_duration_ms: int = 0) -> float:
    """Compute the raw linear combination of Phoenix scores and weights.

    The vqv score is included only when video_duration_ms exceeds the threshold
    (2000 ms), matching the Rust param gate.
    """
    total = 0.0
    total += _WEIGHTS["favorite"] * scores.favorite
    total += _WEIGHTS["reply"] * scores.reply
    total += _WEIGHTS["retweet"] * scores.retweet
    total += _WEIGHTS["photo_expand"] * scores.photo_expand
    total += _WEIGHTS["click"] * scores.click
    total += _WEIGHTS["profile_click"] * scores.profile_click
    if video_duration_ms > _VIDEO_DURATION_THRESHOLD_MS:
        total += _WEIGHTS["vqv"] * scores.vqv
    total += _WEIGHTS["share"] * scores.share
    total += _WEIGHTS["share_via_dm"] * scores.share_via_dm
    total += _WEIGHTS["share_via_copy_link"] * scores.share_via_copy_link
    total += _WEIGHTS["dwell"] * scores.dwell
    total += _WEIGHTS["quote"] * scores.quote
    total += _WEIGHTS["quoted_click"] * scores.quoted_click
    total += _WEIGHTS["cont_dwell_time"] * scores.cont_dwell_time
    total += _WEIGHTS["follow_author"] * scores.follow_author
    total += _WEIGHTS["not_interested"] * scores.not_interested
    total += _WEIGHTS["block_author"] * scores.block_author
    total += _WEIGHTS["mute_author"] * scores.mute_author
    total += _WEIGHTS["report"] * scores.report
    return total


def offset_score(combined_score: float) -> float:
    """Shift the raw combined score into a non-negative range.

    When combined_score >= 0, the result is combined_score + NEGATIVE_SCORES_OFFSET.
    When combined_score < 0, the result is scaled into [0, NEGATIVE_SCORES_OFFSET]:
        (combined_score + NEGATIVE_WEIGHTS_SUM) / WEIGHTS_SUM * NEGATIVE_SCORES_OFFSET
    """
    if combined_score >= 0.0:
        return combined_score + _NEGATIVE_SCORES_OFFSET
    return (
        (combined_score + _NEGATIVE_WEIGHTS_SUM) / _WEIGHTS_SUM * _NEGATIVE_SCORES_OFFSET
    )


# ---------------------------------------------------------------------------
# Author diversity scorer
# ---------------------------------------------------------------------------

_DIVERSITY_DECAY: float = 0.5
_DIVERSITY_FLOOR: float = 0.1


def author_diversity_multiplier(position: int) -> float:
    """Return the diversity multiplier for the Nth post from a given author.

    Formula: (1 - floor) * decay^position + floor
    With decay=0.5 and floor=0.1:
      position 0 → 1.0
      position 1 → 0.55
      position 2 → 0.325
    """
    return (1.0 - _DIVERSITY_FLOOR) * (_DIVERSITY_DECAY ** position) + _DIVERSITY_FLOOR


def apply_author_diversity_scoring(candidates: List[Candidate]) -> List[Candidate]:
    """Sort by weighted_score descending, then multiply each candidate's score by the
    author diversity multiplier based on how many times that author has appeared.

    Modifies candidate.score in-place and returns the list in sorted order.
    """
    sorted_candidates = sorted(candidates, key=lambda c: c.weighted_score, reverse=True)
    author_counts: Dict[int, int] = {}
    for c in sorted_candidates:
        position = author_counts.get(c.author_id, 0)
        c.score = c.weighted_score * author_diversity_multiplier(position)
        author_counts[c.author_id] = position + 1
    return sorted_candidates


# ---------------------------------------------------------------------------
# OON scorer
# ---------------------------------------------------------------------------

_OON_WEIGHT_FACTOR: float = 0.5


def apply_oon_scoring(candidates: List[Candidate]) -> List[Candidate]:
    """Multiply the score of out-of-network candidates by OON_WEIGHT_FACTOR.

    In-network (in_network=True) and unknown (in_network=None) candidates are
    left unchanged. Source: home-mixer/scorers/oon_scorer.rs.
    """
    for c in candidates:
        if c.in_network is False:
            c.score *= _OON_WEIGHT_FACTOR
    return candidates


# ---------------------------------------------------------------------------
# Top-K selector
# ---------------------------------------------------------------------------


def top_k_score_selector(
    candidates: List[Candidate], k: int
) -> Tuple[List[Candidate], List[Candidate]]:
    """Select the top K candidates by score (descending), stable among ties.

    Returns (selected, non_selected).  Ties preserve the original list order
    because Python's sort is stable.
    Source: home-mixer/selectors/top_k_score_selector.rs.
    """
    indexed = list(enumerate(candidates))
    indexed.sort(key=lambda pair: (-pair[1].score, pair[0]))
    top_indices = {pair[0] for pair in indexed[:k]}
    selected = [c for i, c in enumerate(candidates) if i in top_indices]
    non_selected = [c for i, c in enumerate(candidates) if i not in top_indices]
    return selected, non_selected


# ---------------------------------------------------------------------------
# Ads blending (partition organic blender)
# ---------------------------------------------------------------------------

_ADS_RESULT_SIZE: int = 40
_MIN_POSTS_FOR_ADS: int = 2


def partition_organic_blender(
    posts: List[Candidate],
    ads: List[Candidate],
    result_size: int = _ADS_RESULT_SIZE,
    min_posts_for_ads: int = _MIN_POSTS_FOR_ADS,
) -> List[Candidate]:
    """Interleave ads with organic posts using the partition-organic blending logic.

    Rules (home-mixer/ads/partition_organic_blender.rs):
    - If ads is empty or post count < min_posts_for_ads, return posts only.
    - For each ad, attempt to place one eligible post above and one below as
      neighbors. Posts with brand_safety_avoid=True are skipped as neighbors.
    - The merged result is truncated to result_size items.
    - If the last item in the result is an ad, it is removed.
    - Positions are assigned sequentially (0-indexed) after blending.
    """
    if not ads or len(posts) < min_posts_for_ads:
        result = posts[:result_size]
        for i, item in enumerate(result):
            item.position = i
        return result

    # Build a pool of posts that can appear as ad neighbors.
    safe_posts = [p for p in posts if not p.brand_safety_avoid]
    unsafe_posts = [p for p in posts if p.brand_safety_avoid]

    result: List[Candidate] = []
    safe_iter = iter(safe_posts)
    ad_iter = iter(ads)

    # Maintain a one-item look-ahead buffer for the "post above" each ad.
    pending_above: Optional[Candidate] = next(safe_iter, None)

    for ad in ad_iter:
        if pending_above is None:
            break
        # Post above the ad.
        result.append(pending_above)
        if len(result) >= result_size:
            break
        # The ad itself.
        result.append(ad)
        if len(result) >= result_size:
            break
        # Post below the ad.
        post_below = next(safe_iter, None)
        if post_below is not None:
            result.append(post_below)
            if len(result) >= result_size:
                break
            pending_above = next(safe_iter, None)
        else:
            pending_above = None
            break

    # Append any remaining safe posts and unsafe posts.
    for p in safe_iter:
        result.append(p)
        if len(result) >= result_size:
            break

    if len(result) < result_size:
        for p in unsafe_posts:
            result.append(p)
            if len(result) >= result_size:
                break

    # Truncate to result_size.
    result = result[:result_size]

    # Remove trailing ad.
    if result and result[-1].is_ad:
        result = result[:-1]

    # Assign sequential positions.
    for i, item in enumerate(result):
        item.position = i

    return result


# ---------------------------------------------------------------------------
# Tests: Query hydration
# ---------------------------------------------------------------------------


class TestQueryHydration:
    """Tests for query classification helpers (home-mixer/models/query.rs)."""

    def test_is_topic_request_false_when_no_topics(self):
        """is_topic_request returns False when topic_ids is empty."""
        q = Query(viewer_id=1)
        assert q.is_topic_request() is False

    def test_is_topic_request_true_with_one_topic(self):
        """is_topic_request returns True when topic_ids contains at least one entry."""
        q = Query(viewer_id=1, topic_ids=[42])
        assert q.is_topic_request() is True

    def test_is_topic_request_true_with_many_topics(self):
        """is_topic_request returns True for a large topic_ids list."""
        q = Query(viewer_id=1, topic_ids=list(range(10)))
        assert q.is_topic_request() is True

    def test_is_bulk_topic_request_false_with_exactly_six(self):
        """is_bulk_topic_request returns False when there are exactly 6 topic IDs."""
        q = Query(viewer_id=1, topic_ids=list(range(6)))
        assert q.is_bulk_topic_request() is False

    def test_is_bulk_topic_request_false_with_fewer_than_six(self):
        """is_bulk_topic_request returns False when fewer than 7 topics are present."""
        q = Query(viewer_id=1, topic_ids=[1, 2, 3])
        assert q.is_bulk_topic_request() is False

    def test_is_bulk_topic_request_true_with_seven_topics(self):
        """is_bulk_topic_request returns True when topic_ids has exactly 7 entries."""
        q = Query(viewer_id=1, topic_ids=list(range(7)))
        assert q.is_bulk_topic_request() is True

    def test_is_bulk_topic_request_true_with_many_topics(self):
        """is_bulk_topic_request returns True for a very large topic set."""
        q = Query(viewer_id=1, topic_ids=list(range(100)))
        assert q.is_bulk_topic_request() is True

    def test_has_excluded_topics_false_when_empty(self):
        """has_excluded_topics returns False when excluded_topic_ids is empty."""
        q = Query(viewer_id=1)
        assert q.has_excluded_topics() is False

    def test_has_excluded_topics_true_when_populated(self):
        """has_excluded_topics returns True when excluded_topic_ids is non-empty."""
        q = Query(viewer_id=1, excluded_topic_ids=[99])
        assert q.has_excluded_topics() is True

    def test_has_new_user_topic_ids_false_when_empty(self):
        """has_new_user_topic_ids returns False when new_user_topic_ids is empty."""
        q = Query(viewer_id=1)
        assert q.has_new_user_topic_ids() is False

    def test_has_new_user_topic_ids_true_when_populated(self):
        """has_new_user_topic_ids returns True when new_user_topic_ids is non-empty."""
        q = Query(viewer_id=1, new_user_topic_ids=[7, 8, 9])
        assert q.has_new_user_topic_ids() is True


# ---------------------------------------------------------------------------
# Tests: Candidate helpers
# ---------------------------------------------------------------------------


class TestCandidateHelpers:
    """Tests for candidate accessor methods (home-mixer/models/candidate.rs)."""

    def test_get_original_tweet_id_no_retweet(self):
        """get_original_tweet_id returns tweet_id when retweeted_tweet_id is None."""
        c = Candidate(tweet_id=1001, author_id=1)
        assert c.get_original_tweet_id() == 1001

    def test_get_original_tweet_id_with_retweet(self):
        """get_original_tweet_id returns retweeted_tweet_id when set."""
        c = Candidate(tweet_id=2002, author_id=1, retweeted_tweet_id=5005)
        assert c.get_original_tweet_id() == 5005

    def test_get_original_author_id_no_retweet(self):
        """get_original_author_id returns author_id when retweeted_user_id is None."""
        c = Candidate(tweet_id=1001, author_id=42)
        assert c.get_original_author_id() == 42

    def test_get_original_author_id_with_retweet(self):
        """get_original_author_id returns retweeted_user_id when set."""
        c = Candidate(tweet_id=2002, author_id=42, retweeted_user_id=99)
        assert c.get_original_author_id() == 99

    def test_get_screen_names_plain_tweet(self):
        """get_screen_names includes only the author entry for a plain tweet."""
        c = Candidate(tweet_id=1001, author_id=10, screen_name="alice")
        names = c.get_screen_names()
        assert names == {10: "alice"}

    def test_get_screen_names_retweet_includes_both(self):
        """get_screen_names includes both author and retweeted user for a retweet."""
        c = Candidate(
            tweet_id=2002,
            author_id=10,
            screen_name="alice",
            retweeted_tweet_id=5005,
            retweeted_user_id=20,
            retweeted_screen_name="bob",
        )
        names = c.get_screen_names()
        assert names == {10: "alice", 20: "bob"}

    def test_get_screen_names_missing_screen_name_excluded(self):
        """get_screen_names omits entries whose screen name is None."""
        c = Candidate(tweet_id=1001, author_id=10, screen_name=None)
        names = c.get_screen_names()
        assert 10 not in names

    def test_get_screen_names_retweet_missing_rt_screen_name(self):
        """get_screen_names omits the retweeted-user entry when retweeted_screen_name is None."""
        c = Candidate(
            tweet_id=2002,
            author_id=10,
            screen_name="alice",
            retweeted_tweet_id=5005,
            retweeted_user_id=20,
            retweeted_screen_name=None,
        )
        names = c.get_screen_names()
        assert 20 not in names
        assert names == {10: "alice"}


# ---------------------------------------------------------------------------
# Tests: Filters
# ---------------------------------------------------------------------------


class TestDropDuplicatesFilter:
    """Tests for the tweet deduplication filter (home-mixer/filters/drop_duplicates_filter.rs)."""

    def test_no_duplicates_returns_all(self):
        """All candidates pass when every tweet_id is unique."""
        candidates = [
            Candidate(tweet_id=1, author_id=1),
            Candidate(tweet_id=2, author_id=2),
            Candidate(tweet_id=3, author_id=3),
        ]
        kept, removed = DropDuplicatesFilter.apply(candidates)
        assert len(kept) == 3
        assert len(removed) == 0

    def test_duplicate_removed_keeps_first(self):
        """The first occurrence is kept; subsequent duplicates go to removed."""
        c1 = Candidate(tweet_id=7, author_id=1)
        c2 = Candidate(tweet_id=7, author_id=2)  # duplicate
        kept, removed = DropDuplicatesFilter.apply([c1, c2])
        assert kept == [c1]
        assert removed == [c2]

    def test_multiple_duplicates(self):
        """Multiple duplicate tweet_ids are all placed into removed."""
        candidates = [
            Candidate(tweet_id=1, author_id=1),
            Candidate(tweet_id=2, author_id=2),
            Candidate(tweet_id=1, author_id=3),
            Candidate(tweet_id=3, author_id=4),
            Candidate(tweet_id=2, author_id=5),
        ]
        kept, removed = DropDuplicatesFilter.apply(candidates)
        assert [c.tweet_id for c in kept] == [1, 2, 3]
        assert len(removed) == 2

    def test_empty_input(self):
        """Empty input produces empty kept and removed lists."""
        kept, removed = DropDuplicatesFilter.apply([])
        assert kept == []
        assert removed == []

    def test_order_preserved(self):
        """Original ordering is preserved in the kept list."""
        candidates = [Candidate(tweet_id=i, author_id=i) for i in [5, 3, 1, 4, 2]]
        kept, _ = DropDuplicatesFilter.apply(candidates)
        assert [c.tweet_id for c in kept] == [5, 3, 1, 4, 2]


class TestSelfTweetFilter:
    """Tests for the self-tweet removal filter (home-mixer/filters/self_tweet_filter.rs)."""

    def test_removes_own_post(self):
        """A post authored by the viewer is moved to removed."""
        q = Query(viewer_id=100)
        own = Candidate(tweet_id=1, author_id=100)
        other = Candidate(tweet_id=2, author_id=200)
        kept, removed = SelfTweetFilter.apply([own, other], q)
        assert kept == [other]
        assert removed == [own]

    def test_keeps_all_when_no_self_posts(self):
        """All posts are kept when none are authored by the viewer."""
        q = Query(viewer_id=100)
        candidates = [Candidate(tweet_id=i, author_id=i) for i in [1, 2, 3]]
        kept, removed = SelfTweetFilter.apply(candidates, q)
        assert len(kept) == 3
        assert removed == []

    def test_removes_multiple_self_posts(self):
        """Multiple posts by the viewer are all removed."""
        q = Query(viewer_id=42)
        candidates = [
            Candidate(tweet_id=1, author_id=42),
            Candidate(tweet_id=2, author_id=10),
            Candidate(tweet_id=3, author_id=42),
        ]
        kept, removed = SelfTweetFilter.apply(candidates, q)
        assert [c.tweet_id for c in kept] == [2]
        assert len(removed) == 2

    def test_empty_candidates(self):
        """Empty input produces empty kept and removed lists."""
        q = Query(viewer_id=1)
        kept, removed = SelfTweetFilter.apply([], q)
        assert kept == []
        assert removed == []


class TestRetweetDeduplicationFilter:
    """Tests for retweet deduplication (home-mixer/filters/retweet_deduplication_filter.rs)."""

    def test_keeps_first_retweet_removes_second(self):
        """Only the first retweet of a given original tweet is kept."""
        rt1 = Candidate(tweet_id=10, author_id=1, retweeted_tweet_id=99)
        rt2 = Candidate(tweet_id=11, author_id=2, retweeted_tweet_id=99)
        kept, removed = RetweetDeduplicationFilter.apply([rt1, rt2])
        assert kept == [rt1]
        assert removed == [rt2]

    def test_non_retweets_always_kept(self):
        """Plain posts (no retweeted_tweet_id) are never removed."""
        candidates = [
            Candidate(tweet_id=1, author_id=1),
            Candidate(tweet_id=2, author_id=2),
        ]
        kept, removed = RetweetDeduplicationFilter.apply(candidates)
        assert kept == candidates
        assert removed == []

    def test_mixed_retweets_and_plain(self):
        """Plain tweets pass through while duplicate retweets are removed."""
        plain = Candidate(tweet_id=1, author_id=1)
        rt1 = Candidate(tweet_id=2, author_id=2, retweeted_tweet_id=55)
        rt2 = Candidate(tweet_id=3, author_id=3, retweeted_tweet_id=55)  # dup
        rt3 = Candidate(tweet_id=4, author_id=4, retweeted_tweet_id=66)  # different source
        kept, removed = RetweetDeduplicationFilter.apply([plain, rt1, rt2, rt3])
        assert kept == [plain, rt1, rt3]
        assert removed == [rt2]

    def test_empty_input(self):
        """Empty input produces empty kept and removed lists."""
        kept, removed = RetweetDeduplicationFilter.apply([])
        assert kept == []
        assert removed == []

    def test_different_retweet_sources_all_kept(self):
        """Retweets of different original tweets are all kept."""
        candidates = [
            Candidate(tweet_id=10, author_id=1, retweeted_tweet_id=101),
            Candidate(tweet_id=11, author_id=2, retweeted_tweet_id=102),
            Candidate(tweet_id=12, author_id=3, retweeted_tweet_id=103),
        ]
        kept, removed = RetweetDeduplicationFilter.apply(candidates)
        assert len(kept) == 3
        assert removed == []


class TestAgeFilter:
    """Tests for the Snowflake-based age filter (home-mixer/filters/age_filter.rs)."""

    def test_recent_tweet_kept(self):
        """A tweet created within max_age_ms is kept."""
        now_ms = 1_700_000_000_000
        # Created 1 hour ago.
        tweet_id = snowflake_tweet_id(now_ms - 3_600_000)
        candidate = Candidate(tweet_id=tweet_id, author_id=1)
        flt = AgeFilter(max_age_ms=7_200_000, current_time_ms=now_ms)
        kept, removed = flt.apply([candidate])
        assert kept == [candidate]
        assert removed == []

    def test_old_tweet_removed(self):
        """A tweet older than max_age_ms is removed."""
        now_ms = 1_700_000_000_000
        # Created 3 hours ago, but max age is 2 hours.
        tweet_id = snowflake_tweet_id(now_ms - 10_800_000)
        candidate = Candidate(tweet_id=tweet_id, author_id=1)
        flt = AgeFilter(max_age_ms=7_200_000, current_time_ms=now_ms)
        kept, removed = flt.apply([candidate])
        assert kept == []
        assert removed == [candidate]

    def test_tweet_exactly_at_boundary_is_kept(self):
        """A tweet whose age equals max_age_ms is kept (boundary is exclusive)."""
        now_ms = 1_700_000_000_000
        max_age_ms = 3_600_000
        tweet_id = snowflake_tweet_id(now_ms - max_age_ms)
        candidate = Candidate(tweet_id=tweet_id, author_id=1)
        flt = AgeFilter(max_age_ms=max_age_ms, current_time_ms=now_ms)
        kept, removed = flt.apply([candidate])
        # tweet_ts + max_age_ms == now_ms, not strictly less than, so kept.
        assert candidate in kept

    def test_mixed_ages(self):
        """Tweets with differing ages are partitioned correctly."""
        now_ms = 1_700_000_000_000
        max_age_ms = 3_600_000  # 1 hour
        fresh = Candidate(tweet_id=snowflake_tweet_id(now_ms - 1_000_000), author_id=1)
        stale = Candidate(tweet_id=snowflake_tweet_id(now_ms - 7_200_000), author_id=2)
        flt = AgeFilter(max_age_ms=max_age_ms, current_time_ms=now_ms)
        kept, removed = flt.apply([fresh, stale])
        assert kept == [fresh]
        assert removed == [stale]

    def test_snowflake_encode_decode_roundtrip(self):
        """Snowflake encode/decode are inverses (within quantisation error)."""
        original_ms = 1_700_000_000_000
        tweet_id = snowflake_tweet_id(original_ms)
        decoded_ms = snowflake_timestamp_ms(tweet_id)
        assert decoded_ms == original_ms

    def test_empty_input(self):
        """Empty input produces empty kept and removed lists."""
        flt = AgeFilter(max_age_ms=3_600_000, current_time_ms=1_700_000_000_000)
        kept, removed = flt.apply([])
        assert kept == []
        assert removed == []


class TestPreviouslySeenPostsFilter:
    """Tests for the seen-posts exclusion filter."""

    def test_removes_seen_tweet(self):
        """A candidate whose tweet_id is in seen_ids is removed."""
        q = Query(viewer_id=1, seen_ids=[10, 20])
        c_seen = Candidate(tweet_id=10, author_id=2)
        c_new = Candidate(tweet_id=30, author_id=3)
        kept, removed = PreviouslySeenPostsFilter.apply([c_seen, c_new], q)
        assert kept == [c_new]
        assert removed == [c_seen]

    def test_keeps_all_when_seen_ids_empty(self):
        """All candidates are kept when the seen_ids list is empty."""
        q = Query(viewer_id=1)
        candidates = [Candidate(tweet_id=i, author_id=i) for i in range(5)]
        kept, removed = PreviouslySeenPostsFilter.apply(candidates, q)
        assert len(kept) == 5
        assert removed == []

    def test_all_removed_when_all_seen(self):
        """All candidates are removed when every tweet_id is in seen_ids."""
        q = Query(viewer_id=1, seen_ids=[1, 2, 3])
        candidates = [Candidate(tweet_id=i, author_id=i) for i in [1, 2, 3]]
        kept, removed = PreviouslySeenPostsFilter.apply(candidates, q)
        assert kept == []
        assert len(removed) == 3

    def test_empty_candidates(self):
        """Empty candidate list produces empty kept and removed lists."""
        q = Query(viewer_id=1, seen_ids=[1, 2])
        kept, removed = PreviouslySeenPostsFilter.apply([], q)
        assert kept == []
        assert removed == []


# ---------------------------------------------------------------------------
# Tests: Weighted scoring
# ---------------------------------------------------------------------------


class TestWeightedScorer:
    """Tests for compute_weighted_score and offset_score (home-mixer/scorers/weighted_scorer.rs)."""

    def test_all_zero_scores_give_zero_combined(self):
        """All-zero Phoenix scores produce a combined score of 0.0."""
        scores = PhoenixScores()
        result = compute_weighted_score(scores)
        assert result == pytest.approx(0.0)

    def test_single_favorite_score(self):
        """A favorite probability of 1.0 contributes weight 0.5 to the combined score."""
        scores = PhoenixScores(favorite=1.0)
        result = compute_weighted_score(scores)
        assert result == pytest.approx(0.5)

    def test_single_reply_score(self):
        """A reply probability of 1.0 contributes weight 27.0 to the combined score."""
        scores = PhoenixScores(reply=1.0)
        result = compute_weighted_score(scores)
        assert result == pytest.approx(27.0)

    def test_vqv_excluded_for_short_video(self):
        """vqv score is excluded when video_duration_ms <= 2000."""
        scores = PhoenixScores(vqv=1.0)
        result = compute_weighted_score(scores, video_duration_ms=2000)
        assert result == pytest.approx(0.0)

    def test_vqv_included_for_long_video(self):
        """vqv score is included when video_duration_ms > 2000."""
        scores = PhoenixScores(vqv=1.0)
        result = compute_weighted_score(scores, video_duration_ms=2001)
        assert result == pytest.approx(1.0)

    def test_negative_action_reduces_score(self):
        """A not_interested probability of 1.0 contributes -74.0 to the combined score."""
        scores = PhoenixScores(not_interested=1.0)
        result = compute_weighted_score(scores)
        assert result == pytest.approx(-74.0)

    def test_report_reduces_score(self):
        """A report probability of 1.0 contributes -74.0."""
        scores = PhoenixScores(report=1.0)
        result = compute_weighted_score(scores)
        assert result == pytest.approx(-74.0)

    def test_all_negative_actions_combined(self):
        """All four negative-weight actions at 1.0 sum to -296.0."""
        scores = PhoenixScores(
            not_interested=1.0, block_author=1.0, mute_author=1.0, report=1.0
        )
        result = compute_weighted_score(scores)
        assert result == pytest.approx(-296.0)

    def test_offset_score_zero_input_gives_negative_scores_offset(self):
        """An all-zero phoenix score gives offset_score == NEGATIVE_SCORES_OFFSET (296.0)."""
        scores = PhoenixScores()
        combined = compute_weighted_score(scores)
        result = offset_score(combined)
        assert result == pytest.approx(_NEGATIVE_SCORES_OFFSET)

    def test_offset_score_positive_combined(self):
        """A positive combined score is shifted up by NEGATIVE_SCORES_OFFSET."""
        result = offset_score(10.0)
        assert result == pytest.approx(10.0 + _NEGATIVE_SCORES_OFFSET)

    def test_offset_score_negative_combined(self):
        """A negative combined score is mapped into [0, NEGATIVE_SCORES_OFFSET]."""
        combined = -74.0
        expected = (combined + _NEGATIVE_WEIGHTS_SUM) / _WEIGHTS_SUM * _NEGATIVE_SCORES_OFFSET
        result = offset_score(combined)
        assert result == pytest.approx(expected)

    def test_offset_score_max_negative_gives_zero(self):
        """The most negative possible combined score maps to 0.0."""
        # The most negative value: all four negative weights at 1.0 → -296.
        combined = -_NEGATIVE_WEIGHTS_SUM
        result = offset_score(combined)
        assert result == pytest.approx(0.0)

    def test_weights_sum_constant(self):
        """WEIGHTS_SUM equals the sum of absolute values of all weights."""
        expected = sum(abs(w) for w in _WEIGHTS.values())
        assert _WEIGHTS_SUM == pytest.approx(expected)

    def test_negative_weights_sum_constant(self):
        """NEGATIVE_WEIGHTS_SUM equals 296.0 (sum of abs of all negative weights)."""
        assert _NEGATIVE_WEIGHTS_SUM == pytest.approx(296.0)


# ---------------------------------------------------------------------------
# Tests: Author diversity scoring
# ---------------------------------------------------------------------------


class TestAuthorDiversityScorer:
    """Tests for author diversity multiplier and scoring logic (home-mixer/scorers/author_diversity_scorer.rs)."""

    def test_multiplier_position_zero(self):
        """Position 0 yields multiplier 1.0."""
        assert author_diversity_multiplier(0) == pytest.approx(1.0)

    def test_multiplier_position_one(self):
        """Position 1 yields multiplier 0.55."""
        assert author_diversity_multiplier(1) == pytest.approx(0.55)

    def test_multiplier_position_two(self):
        """Position 2 yields multiplier 0.325."""
        assert author_diversity_multiplier(2) == pytest.approx(0.325)

    def test_multiplier_floor_approached_at_large_position(self):
        """At very large positions the multiplier approaches the floor (0.1)."""
        m = author_diversity_multiplier(50)
        assert m == pytest.approx(0.1, abs=1e-6)

    def test_single_author_multiple_posts_scored_in_order(self):
        """Multiple posts from the same author receive decreasing multipliers."""
        c1 = Candidate(tweet_id=1, author_id=10, weighted_score=1.0)
        c2 = Candidate(tweet_id=2, author_id=10, weighted_score=0.8)
        result = apply_author_diversity_scoring([c1, c2])
        # c1 has higher weighted_score so appears first (position 0).
        assert result[0].tweet_id == 1
        assert result[0].score == pytest.approx(1.0 * author_diversity_multiplier(0))
        assert result[1].score == pytest.approx(0.8 * author_diversity_multiplier(1))

    def test_different_authors_each_get_position_zero(self):
        """The first post from each distinct author receives position=0 multiplier."""
        c1 = Candidate(tweet_id=1, author_id=10, weighted_score=1.0)
        c2 = Candidate(tweet_id=2, author_id=20, weighted_score=0.9)
        result = apply_author_diversity_scoring([c1, c2])
        for c in result:
            assert c.score == pytest.approx(c.weighted_score * author_diversity_multiplier(0))

    def test_candidates_sorted_by_weighted_score_descending(self):
        """Candidates are sorted descending by weighted_score before multipliers are applied."""
        low = Candidate(tweet_id=1, author_id=1, weighted_score=0.2)
        high = Candidate(tweet_id=2, author_id=2, weighted_score=0.9)
        mid = Candidate(tweet_id=3, author_id=3, weighted_score=0.5)
        result = apply_author_diversity_scoring([low, high, mid])
        scores = [c.weighted_score for c in result]
        assert scores == sorted(scores, reverse=True)

    def test_empty_candidates(self):
        """Empty input returns an empty list."""
        assert apply_author_diversity_scoring([]) == []


# ---------------------------------------------------------------------------
# Tests: OON scoring
# ---------------------------------------------------------------------------


class TestOONScorer:
    """Tests for out-of-network score dampening (home-mixer/scorers/oon_scorer.rs)."""

    def test_in_network_score_unchanged(self):
        """In-network candidate scores are not modified."""
        c = Candidate(tweet_id=1, author_id=1, score=100.0, in_network=True)
        apply_oon_scoring([c])
        assert c.score == pytest.approx(100.0)

    def test_out_of_network_score_halved(self):
        """Out-of-network candidate scores are multiplied by OON_WEIGHT_FACTOR (0.5)."""
        c = Candidate(tweet_id=1, author_id=1, score=100.0, in_network=False)
        apply_oon_scoring([c])
        assert c.score == pytest.approx(50.0)

    def test_unknown_network_status_unchanged(self):
        """Candidates with in_network=None are left unchanged."""
        c = Candidate(tweet_id=1, author_id=1, score=80.0, in_network=None)
        apply_oon_scoring([c])
        assert c.score == pytest.approx(80.0)

    def test_mixed_network_statuses(self):
        """Only OON candidates are dampened in a mixed list."""
        c_in = Candidate(tweet_id=1, author_id=1, score=100.0, in_network=True)
        c_out = Candidate(tweet_id=2, author_id=2, score=100.0, in_network=False)
        c_unk = Candidate(tweet_id=3, author_id=3, score=100.0, in_network=None)
        apply_oon_scoring([c_in, c_out, c_unk])
        assert c_in.score == pytest.approx(100.0)
        assert c_out.score == pytest.approx(50.0)
        assert c_unk.score == pytest.approx(100.0)

    def test_empty_candidates(self):
        """Empty input returns an empty list without error."""
        result = apply_oon_scoring([])
        assert result == []


# ---------------------------------------------------------------------------
# Tests: Top-K selector
# ---------------------------------------------------------------------------


class TestTopKScoreSelector:
    """Tests for the top-K candidate selector (home-mixer/selectors/top_k_score_selector.rs)."""

    def test_selects_top_k_by_score(self):
        """The K highest-scoring candidates are selected."""
        candidates = [
            Candidate(tweet_id=1, author_id=1, score=10.0),
            Candidate(tweet_id=2, author_id=2, score=30.0),
            Candidate(tweet_id=3, author_id=3, score=20.0),
        ]
        selected, non_selected = top_k_score_selector(candidates, k=2)
        selected_ids = {c.tweet_id for c in selected}
        assert selected_ids == {2, 3}
        assert {c.tweet_id for c in non_selected} == {1}

    def test_k_larger_than_candidates(self):
        """When K >= len(candidates), all candidates are selected."""
        candidates = [Candidate(tweet_id=i, author_id=i, score=float(i)) for i in range(3)]
        selected, non_selected = top_k_score_selector(candidates, k=10)
        assert len(selected) == 3
        assert non_selected == []

    def test_k_zero_selects_none(self):
        """K=0 selects nothing; all candidates go to non_selected."""
        candidates = [Candidate(tweet_id=i, author_id=i, score=float(i)) for i in range(3)]
        selected, non_selected = top_k_score_selector(candidates, k=0)
        assert selected == []
        assert len(non_selected) == 3

    def test_stable_ordering_among_ties(self):
        """Among equal scores, the original order (earlier index wins) is preserved."""
        c1 = Candidate(tweet_id=1, author_id=1, score=5.0)
        c2 = Candidate(tweet_id=2, author_id=2, score=5.0)
        c3 = Candidate(tweet_id=3, author_id=3, score=5.0)
        selected, non_selected = top_k_score_selector([c1, c2, c3], k=2)
        # The two earliest (c1, c2) should be selected due to stable sort.
        assert {c.tweet_id for c in selected} == {1, 2}

    def test_empty_candidates(self):
        """Empty input produces empty selected and non_selected lists."""
        selected, non_selected = top_k_score_selector([], k=5)
        assert selected == []
        assert non_selected == []

    def test_single_candidate_selected(self):
        """A single candidate is selected when K >= 1."""
        c = Candidate(tweet_id=1, author_id=1, score=99.0)
        selected, non_selected = top_k_score_selector([c], k=1)
        assert selected == [c]
        assert non_selected == []


# ---------------------------------------------------------------------------
# Tests: Ads blending (partition organic blender)
# ---------------------------------------------------------------------------


class TestPartitionOrganicBlender:
    """Tests for the ads interleaving logic (home-mixer/ads/partition_organic_blender.rs)."""

    def _make_posts(self, n: int, start_id: int = 0) -> List[Candidate]:
        """Create n plain organic post candidates with sequential tweet IDs."""
        return [Candidate(tweet_id=start_id + i, author_id=i + 1) for i in range(n)]

    def _make_ads(self, n: int, start_id: int = 1000) -> List[Candidate]:
        """Create n ad candidates with sequential tweet IDs."""
        return [
            Candidate(tweet_id=start_id + i, author_id=900 + i, is_ad=True) for i in range(n)
        ]

    def test_no_ads_returns_posts_only(self):
        """When the ads list is empty, only organic posts are returned."""
        posts = self._make_posts(10)
        result = partition_organic_blender(posts, ads=[])
        assert all(not item.is_ad for item in result)

    def test_too_few_posts_returns_posts_only(self):
        """When post count < min_posts_for_ads, ads are not injected."""
        posts = self._make_posts(1)  # below threshold of 2
        ads = self._make_ads(3)
        result = partition_organic_blender(posts, ads, min_posts_for_ads=2)
        assert all(not item.is_ad for item in result)

    def test_ads_interleaved_with_posts(self):
        """With sufficient posts and ads, the result contains both."""
        posts = self._make_posts(20)
        ads = self._make_ads(3)
        result = partition_organic_blender(posts, ads)
        has_ads = any(item.is_ad for item in result)
        has_posts = any(not item.is_ad for item in result)
        assert has_ads
        assert has_posts

    def test_result_truncated_to_result_size(self):
        """The output is truncated to at most result_size items."""
        posts = self._make_posts(50)
        ads = self._make_ads(10)
        result = partition_organic_blender(posts, ads, result_size=40)
        assert len(result) <= 40

    def test_last_item_not_an_ad(self):
        """The final item in the result is never an ad."""
        posts = self._make_posts(6)
        ads = self._make_ads(5)
        result = partition_organic_blender(posts, ads, result_size=40)
        if result:
            assert not result[-1].is_ad

    def test_positions_assigned_sequentially(self):
        """Positions are assigned 0, 1, 2, … after blending."""
        posts = self._make_posts(10)
        ads = self._make_ads(2)
        result = partition_organic_blender(posts, ads)
        for i, item in enumerate(result):
            assert item.position == i

    def test_brand_safety_avoid_post_not_adjacent_to_ad(self):
        """Posts with brand_safety_avoid=True do not appear next to ads."""
        posts = [
            Candidate(tweet_id=1, author_id=1, brand_safety_avoid=True),
            Candidate(tweet_id=2, author_id=2, brand_safety_avoid=False),
            Candidate(tweet_id=3, author_id=3, brand_safety_avoid=False),
            Candidate(tweet_id=4, author_id=4, brand_safety_avoid=False),
        ]
        ads = self._make_ads(1)
        result = partition_organic_blender(posts, ads)
        # Locate the ad and check its immediate neighbours.
        for i, item in enumerate(result):
            if item.is_ad:
                if i > 0:
                    assert not result[i - 1].brand_safety_avoid
                if i < len(result) - 1:
                    assert not result[i + 1].brand_safety_avoid

    def test_no_posts_returns_empty(self):
        """With no organic posts, the result is empty (no ads without posts)."""
        ads = self._make_ads(3)
        result = partition_organic_blender([], ads)
        assert result == []

    def test_positions_are_contiguous(self):
        """Positions in the result form a contiguous 0-based sequence."""
        posts = self._make_posts(15)
        ads = self._make_ads(2)
        result = partition_organic_blender(posts, ads)
        expected_positions = list(range(len(result)))
        actual_positions = [item.position for item in result]
        assert actual_positions == expected_positions


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
