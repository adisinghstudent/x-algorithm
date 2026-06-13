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

"""Tests for Home Mixer orchestration, query/candidate hydration, filtering, and blending.

Home Mixer is the orchestration layer that assembles the For You feed.  It wires
together candidate sources (in-network posts, ads, who-to-follow, prompts),
query hydrators (served history, timestamps), filters, scorers, and a blender.

These tests model the core algorithms in Python, following the same pattern as
phoenix/test_recsys_model.py: no server infrastructure required — only logic.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import pytest

# ---------------------------------------------------------------------------
# Python models mirroring home-mixer/models/candidate.rs  and
# home-mixer/models/query.rs  (simplified to the fields used by filters and
# blenders under test)
# ---------------------------------------------------------------------------


@dataclass
class PhoenixScores:
    """Engagement probability predictions for a candidate post."""

    favorite_score: float = 0.0
    reply_score: float = 0.0
    retweet_score: float = 0.0
    photo_expand_score: float = 0.0
    click_score: float = 0.0
    vqv_score: float = 0.0
    share_score: float = 0.0
    dwell_score: float = 0.0
    not_interested_score: float = 0.0
    block_author_score: float = 0.0
    report_score: float = 0.0


@dataclass
class PostCandidate:
    """Home Mixer candidate post.  Mirrors home-mixer/models/candidate.rs."""

    tweet_id: int
    author_id: int
    tweet_text: str = ""
    in_reply_to_tweet_id: Optional[int] = None
    retweeted_tweet_id: Optional[int] = None
    retweeted_user_id: Optional[int] = None
    score: Optional[float] = None
    weighted_score: Optional[float] = None
    in_network: Optional[bool] = None
    has_media: Optional[bool] = None
    language_code: Optional[str] = None
    fav_count: Optional[int] = None
    reply_count: Optional[int] = None
    repost_count: Optional[int] = None
    phoenix_scores: PhoenixScores = field(default_factory=PhoenixScores)
    ancestors: list[int] = field(default_factory=list)
    # Brand safety / topic info
    brand_safety_low: bool = False  # True ≈ BSR-low signal in Rust ads code
    following_replied_user_ids: list[int] = field(default_factory=list)


@dataclass
class ImpressionBloomFilterEntry:
    """Serialised Bloom filter carrying previously-seen post IDs."""

    bloom_filter: set[int]  # simplified: actual set for test purposes
    size_cap: int = 10_000
    false_positive_rate: float = 0.01


@dataclass
class ScoredPostsQuery:
    """Home Mixer query context.  Mirrors home-mixer/models/query.rs."""

    user_id: int
    client_app_id: int = 0
    country_code: str = "US"
    language_code: str = "en"
    seen_ids: list[int] = field(default_factory=list)
    served_ids: list[int] = field(default_factory=list)
    in_network_only: bool = False
    is_bottom_request: bool = False
    bloom_filter_entries: list[ImpressionBloomFilterEntry] = field(default_factory=list)
    topic_ids: list[int] = field(default_factory=list)
    excluded_topic_ids: list[int] = field(default_factory=list)
    request_id: int = 0


# ---------------------------------------------------------------------------
# Python re-implementations of home-mixer filter logic
# ---------------------------------------------------------------------------


class FilterResult:
    """Mirrors xai_candidate_pipeline::filter::FilterResult."""

    def __init__(self, kept: list[PostCandidate], removed: list[PostCandidate]):
        self.kept = kept
        self.removed = removed


def drop_duplicates_filter(
    _query: ScoredPostsQuery,
    candidates: list[PostCandidate],
) -> FilterResult:
    """Mirrors home-mixer/filters/drop_duplicates_filter.rs.

    Removes candidates with duplicate tweet_ids, keeping the first occurrence.
    """
    seen: set[int] = set()
    kept: list[PostCandidate] = []
    removed: list[PostCandidate] = []
    for c in candidates:
        if c.tweet_id in seen:
            removed.append(c)
        else:
            seen.add(c.tweet_id)
            kept.append(c)
    return FilterResult(kept, removed)


def self_tweet_filter(
    query: ScoredPostsQuery,
    candidates: list[PostCandidate],
) -> FilterResult:
    """Mirrors home-mixer/filters/self_tweet_filter.rs.

    Removes tweets authored by the requesting user.
    """
    kept = [c for c in candidates if c.author_id != query.user_id]
    removed = [c for c in candidates if c.author_id == query.user_id]
    return FilterResult(kept, removed)


def previously_seen_posts_filter(
    query: ScoredPostsQuery,
    candidates: list[PostCandidate],
) -> FilterResult:
    """Mirrors home-mixer/filters/previously_seen_posts_filter.rs.

    Removes candidates whose tweet_id appears in query.seen_ids or in any
    provided Bloom filter (simplified: direct set lookup for test purposes).
    """
    def is_seen(tweet_id: int) -> bool:
        if tweet_id in query.seen_ids:
            return True
        return any(tweet_id in entry.bloom_filter for entry in query.bloom_filter_entries)

    removed = [c for c in candidates if is_seen(c.tweet_id)]
    kept = [c for c in candidates if not is_seen(c.tweet_id)]
    return FilterResult(kept, removed)


def age_filter(
    _query: ScoredPostsQuery,
    candidates: list[PostCandidate],
    max_age_seconds: int,
) -> FilterResult:
    """Mirrors home-mixer/filters/age_filter.rs.

    Removes candidates whose snowflake-derived age exceeds max_age_seconds.
    Tweet IDs encode creation time in their high bits (Twitter Snowflake).
    For testability we embed the created_at as a plain integer attribute when
    tweet_id >= 1_000_000_000_000 (i.e., a real-ish snowflake), otherwise we
    fall back to treating tweet_id as a seconds-since-epoch directly.
    """
    now = int(time.time())

    def _age_seconds(tweet_id: int) -> Optional[int]:
        # Simplified snowflake decode: upper 41 bits = ms since Twitter epoch
        # Twitter epoch = 1288834974657 ms (Nov 4 2010)
        TWITTER_EPOCH_MS = 1_288_834_974_657
        if tweet_id > (1 << 40):  # looks like a real snowflake
            created_ms = (tweet_id >> 22) + TWITTER_EPOCH_MS
            return now - created_ms // 1000
        # Fallback: treat as a raw Unix timestamp
        if tweet_id > 0:
            return now - tweet_id
        return None

    kept: list[PostCandidate] = []
    removed: list[PostCandidate] = []
    for c in candidates:
        age = _age_seconds(c.tweet_id)
        if age is not None and age <= max_age_seconds:
            kept.append(c)
        else:
            removed.append(c)
    return FilterResult(kept, removed)


def retweet_deduplication_filter(
    _query: ScoredPostsQuery,
    candidates: list[PostCandidate],
) -> FilterResult:
    """Mirrors home-mixer/filters/retweet_deduplication_filter.rs.

    When the same source tweet appears as both an original and a retweet,
    the retweet is removed; the highest-scored version of the original wins.
    """
    originals: dict[int, PostCandidate] = {}
    retweets: dict[int, PostCandidate] = {}
    non_retweets: list[PostCandidate] = []

    for c in candidates:
        if c.retweeted_tweet_id is not None:
            src = c.retweeted_tweet_id
            existing = retweets.get(src)
            if existing is None or (c.score or 0) > (existing.score or 0):
                retweets[src] = c
        else:
            originals[c.tweet_id] = c
            non_retweets.append(c)

    kept: list[PostCandidate] = list(non_retweets)
    removed: list[PostCandidate] = []
    for src_id, retweet in retweets.items():
        if src_id in originals:
            # Original present — drop the retweet
            removed.append(retweet)
        else:
            kept.append(retweet)

    return FilterResult(kept, removed)


# ---------------------------------------------------------------------------
# Python re-implementation of safe-gap and partition-organic blenders
# ---------------------------------------------------------------------------


@dataclass
class AdIndexInfo:
    """Simplified ad record mirroring xai_recsys_proto::AdIndexInfo."""

    ad_id: int
    insert_position: int = 5
    requested_spacing: int = 5
    min_spacing: int = 3
    brand_safety_low: bool = False
    sensitive_handle: bool = False
    sensitive_keyword: bool = False
    score: float = 1.0


@dataclass
class FeedItem:
    """Output item: either a post or an ad."""

    position: int
    post: Optional[PostCandidate] = None
    ad: Optional[AdIndexInfo] = None

    @property
    def is_ad(self) -> bool:
        return self.ad is not None


MIN_POSTS_FOR_ADS = 5
DEFAULT_MIN_SPACING = 3
DEFAULT_REQUESTED_SPACING = 5


def find_safe_gaps(posts: list[PostCandidate]) -> list[int]:
    """Return indices where no adjacent post has brand_safety_low=True.

    Position i is a safe gap (ad can be inserted after post i) when both
    posts[i] and posts[i+1] have brand_safety_low=False.
    """
    gaps: list[int] = []
    for i in range(len(posts) - 1):
        if not posts[i].brand_safety_low and not posts[i + 1].brand_safety_low:
            gaps.append(i + 1)  # insertion point (between i and i+1)
    return gaps


def _find_best_gap(gaps: list[int], ideal: int, min_gap: int) -> Optional[tuple[int, int]]:
    """Find the gap closest to `ideal` that is at least `min_gap`.

    Returns (index_in_gaps, gap_value) or None if no valid gap exists.
    Mirrors home-mixer/ads/safe_gap_blender.rs::find_best_gap.
    """
    candidates = [(i, g) for i, g in enumerate(gaps) if g >= min_gap]
    if not candidates:
        return None
    # Pick the one closest to ideal
    return min(candidates, key=lambda ig: abs(ig[1] - ideal))


def safe_gap_blend(
    posts: list[PostCandidate],
    ads: list[AdIndexInfo],
    min_posts: int = MIN_POSTS_FOR_ADS,
) -> list[FeedItem]:
    """Python re-implementation of SafeGapAdsBlender.blend_inner.

    Inserts ads at safe gaps (no brand-unsafe post on either side) nearest to
    each ad's ideal position, respecting min/requested spacing between ads.
    """
    if not ads or len(posts) < min_posts:
        return [FeedItem(position=i, post=p) for i, p in enumerate(posts)]

    gaps = find_safe_gaps(posts)
    placements: list[int] = []
    prev_ideal = ads[0].insert_position if ads else 0
    search_from = 0
    remaining_gaps = list(gaps)

    for ad in ads:
        if not remaining_gaps[search_from:]:
            break
        ideal = prev_ideal if not placements else (placements[-1] + DEFAULT_REQUESTED_SPACING)
        min_pos = (placements[-1] + DEFAULT_MIN_SPACING) if placements else 1
        result = _find_best_gap(remaining_gaps[search_from:], ideal, min_pos)
        if result is None:
            break
        offset, gap_val = result
        placements.append(gap_val)
        search_from += offset + 1
        prev_ideal = ideal

    # Interleave posts and ads
    items: list[FeedItem] = []
    post_iter = iter(enumerate(posts))
    ad_iter = iter(zip(placements, ads))

    try:
        next_ad_pos, next_ad = next(ad_iter)
    except StopIteration:
        next_ad_pos, next_ad = None, None

    pos = 0
    for i, post in enumerate(posts):
        if next_ad_pos is not None and i == next_ad_pos:
            items.append(FeedItem(position=pos, ad=next_ad))
            pos += 1
            try:
                next_ad_pos, next_ad = next(ad_iter)
            except StopIteration:
                next_ad_pos, next_ad = None, None
        items.append(FeedItem(position=pos, post=post))
        pos += 1

    # Assign final positions
    for idx, item in enumerate(items):
        item.position = idx
    return items


def partition_organic_blend(
    posts: list[PostCandidate],
    ads: list[AdIndexInfo],
    min_posts: int = MIN_POSTS_FOR_ADS,
) -> list[FeedItem]:
    """Python re-implementation of PartitionOrganicAdsBlender.blend_inner.

    Splits safe posts into equal groups and sandwiches each ad between
    the two anchor posts at the start of each group.  Remaining posts
    (outside anchor pairs) are sorted by score and appended as filler
    between the sandwiches.  Respects brand-safety checks.
    """
    if not ads or len(posts) < min_posts:
        return [FeedItem(position=i, post=p) for i, p in enumerate(posts)]

    safe = [p for p in posts if not p.brand_safety_low]
    unsafe = [p for p in posts if p.brand_safety_low]
    n_safe = len(safe)
    if n_safe < 2:
        return [FeedItem(position=i, post=p) for i, p in enumerate(posts)]

    # Compute how many ads we can place
    requested_spacing = ads[0].requested_spacing if ads else DEFAULT_REQUESTED_SPACING
    expected = (len(posts) - 1) // requested_spacing if requested_spacing > 0 else 0
    max_from_safe = n_safe // 2
    actual_ads = min(len(ads), expected, max_from_safe)
    if actual_ads == 0:
        return [FeedItem(position=i, post=p) for i, p in enumerate(posts)]

    group_size = max(n_safe // actual_ads, 2)

    # Mark which safe indices are anchor posts (above/below for each ad)
    anchors: set[int] = set()
    triples: list[tuple[AdIndexInfo, PostCandidate, PostCandidate]] = []
    for i, ad in enumerate(ads[:actual_ads]):
        if ad.brand_safety_low:
            continue
        anchor_above = i * group_size
        anchor_below = i * group_size + 1
        if anchor_below >= n_safe:
            break
        anchors.add(anchor_above)
        anchors.add(anchor_below)
        triples.append((ad, safe[anchor_above], safe[anchor_below]))

    placed = len(triples)
    if placed == 0:
        return [FeedItem(position=i, post=p) for i, p in enumerate(posts)]

    # Filler: non-anchor safe posts + unsafe posts, sorted by score desc
    filler = sorted(
        [safe[j] for j in range(n_safe) if j not in anchors] + unsafe,
        key=lambda p: -(p.score or 0.0),
    )

    # Interleave: [above, ad, below, ...filler_chunk...] × placed
    filler_per_gap = len(filler) // placed
    remainder = len(filler) % placed
    filler_iter = iter(filler)

    items: list[FeedItem] = []
    for i, (ad, above, below) in enumerate(triples):
        items.append(FeedItem(position=0, post=above))
        items.append(FeedItem(position=0, ad=ad))
        items.append(FeedItem(position=0, post=below))
        chunk_size = filler_per_gap + (1 if i >= placed - remainder else 0)
        for _ in range(chunk_size):
            try:
                p = next(filler_iter)
                items.append(FeedItem(position=0, post=p))
            except StopIteration:
                break

    for idx, item in enumerate(items):
        item.position = idx
    return items


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_candidate(
    tweet_id: int,
    author_id: int = 1,
    score: float = 0.5,
    in_network: bool = True,
    brand_safety_low: bool = False,
    retweeted_tweet_id: Optional[int] = None,
) -> PostCandidate:
    return PostCandidate(
        tweet_id=tweet_id,
        author_id=author_id,
        score=score,
        in_network=in_network,
        brand_safety_low=brand_safety_low,
        retweeted_tweet_id=retweeted_tweet_id,
    )


def make_query(
    user_id: int = 42,
    seen_ids: Optional[list[int]] = None,
    bloom_entries: Optional[list[ImpressionBloomFilterEntry]] = None,
) -> ScoredPostsQuery:
    return ScoredPostsQuery(
        user_id=user_id,
        seen_ids=seen_ids or [],
        bloom_filter_entries=bloom_entries or [],
    )


def make_ad(
    ad_id: int,
    insert_position: int = 5,
    requested_spacing: int = 5,
    brand_safety_low: bool = False,
) -> AdIndexInfo:
    return AdIndexInfo(
        ad_id=ad_id,
        insert_position=insert_position,
        requested_spacing=requested_spacing,
        brand_safety_low=brand_safety_low,
    )


# ---------------------------------------------------------------------------
# Query hydration
# ---------------------------------------------------------------------------


class TestQueryHydration:
    """Tests for ScoredPostsQuery construction and basic field access."""

    def test_query_stores_user_id(self):
        """Query must retain the user_id it was constructed with."""
        q = make_query(user_id=123)
        assert q.user_id == 123

    def test_query_seen_ids_default_empty(self):
        """seen_ids defaults to an empty list when not provided."""
        q = ScoredPostsQuery(user_id=1)
        assert q.seen_ids == []

    def test_query_bloom_filter_entries_default_empty(self):
        """bloom_filter_entries defaults to an empty list."""
        q = ScoredPostsQuery(user_id=1)
        assert q.bloom_filter_entries == []

    def test_query_topic_ids_helper(self):
        """is_topic_request equivalent: topic_ids non-empty signals topic mode."""
        q = ScoredPostsQuery(user_id=1, topic_ids=[10, 20])
        assert len(q.topic_ids) > 0

    def test_query_in_network_only_flag(self):
        """in_network_only flag is stored correctly."""
        q = ScoredPostsQuery(user_id=1, in_network_only=True)
        assert q.in_network_only is True


# ---------------------------------------------------------------------------
# Candidate hydration — basic field verification
# ---------------------------------------------------------------------------


class TestCandidateHydration:
    """Tests for PostCandidate construction and derived helpers."""

    def test_candidate_stores_tweet_id_and_author(self):
        """PostCandidate retains tweet_id and author_id."""
        c = make_candidate(tweet_id=999, author_id=42)
        assert c.tweet_id == 999
        assert c.author_id == 42

    def test_original_tweet_id_for_retweet(self):
        """For a retweet, the original tweet ID comes from retweeted_tweet_id."""
        c = make_candidate(tweet_id=200, author_id=1, retweeted_tweet_id=100)
        original = c.retweeted_tweet_id or c.tweet_id
        assert original == 100

    def test_original_tweet_id_for_original_post(self):
        """For an original post, original tweet ID equals tweet_id."""
        c = make_candidate(tweet_id=300, author_id=1)
        original = c.retweeted_tweet_id or c.tweet_id
        assert original == 300

    def test_phoenix_scores_default_zero(self):
        """PhoenixScores fields default to 0.0."""
        c = make_candidate(tweet_id=1, author_id=1)
        assert c.phoenix_scores.favorite_score == 0.0
        assert c.phoenix_scores.reply_score == 0.0

    def test_candidate_score_stored(self):
        """weighted_score and score fields are preserved."""
        c = PostCandidate(tweet_id=1, author_id=1, score=0.73, weighted_score=1.2)
        assert c.score == pytest.approx(0.73)
        assert c.weighted_score == pytest.approx(1.2)


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


class TestDropDuplicatesFilter:
    """Tests for drop_duplicates_filter."""

    def test_unique_candidates_all_kept(self):
        """All unique candidates must be in the kept list."""
        q = make_query()
        candidates = [make_candidate(i) for i in range(5)]
        result = drop_duplicates_filter(q, candidates)
        assert len(result.kept) == 5
        assert result.removed == []

    def test_duplicates_removed(self):
        """The second occurrence of a tweet_id must be removed."""
        q = make_query()
        candidates = [
            make_candidate(1),
            make_candidate(2),
            make_candidate(1),  # duplicate
        ]
        result = drop_duplicates_filter(q, candidates)
        assert len(result.kept) == 2
        assert len(result.removed) == 1
        assert result.removed[0].tweet_id == 1

    def test_first_occurrence_is_kept(self):
        """The first occurrence of a tweet_id must be in kept, not removed."""
        q = make_query()
        c1 = make_candidate(tweet_id=5, author_id=10, score=0.9)
        c2 = make_candidate(tweet_id=5, author_id=10, score=0.1)
        result = drop_duplicates_filter(q, [c1, c2])
        assert result.kept[0].score == pytest.approx(0.9)

    def test_empty_input(self):
        """Empty candidate list produces empty kept and removed."""
        result = drop_duplicates_filter(make_query(), [])
        assert result.kept == []
        assert result.removed == []

    def test_all_same_tweet_id(self):
        """All candidates with the same tweet_id: only one kept."""
        q = make_query()
        candidates = [make_candidate(42) for _ in range(5)]
        result = drop_duplicates_filter(q, candidates)
        assert len(result.kept) == 1
        assert len(result.removed) == 4


class TestSelfTweetFilter:
    """Tests for self_tweet_filter."""

    def test_self_authored_tweets_removed(self):
        """Tweets authored by the viewer must be in removed."""
        viewer_id = 100
        q = make_query(user_id=viewer_id)
        candidates = [
            make_candidate(tweet_id=1, author_id=viewer_id),
            make_candidate(tweet_id=2, author_id=200),
        ]
        result = self_tweet_filter(q, candidates)
        assert len(result.removed) == 1
        assert result.removed[0].author_id == viewer_id
        assert len(result.kept) == 1
        assert result.kept[0].author_id == 200

    def test_no_self_tweets_all_kept(self):
        """When no candidate is self-authored, all are kept."""
        q = make_query(user_id=50)
        candidates = [make_candidate(tweet_id=i, author_id=i + 100) for i in range(5)]
        result = self_tweet_filter(q, candidates)
        assert len(result.kept) == 5
        assert result.removed == []

    def test_all_self_tweets_all_removed(self):
        """When every candidate is self-authored, all are removed."""
        viewer_id = 77
        q = make_query(user_id=viewer_id)
        candidates = [make_candidate(tweet_id=i, author_id=viewer_id) for i in range(3)]
        result = self_tweet_filter(q, candidates)
        assert result.kept == []
        assert len(result.removed) == 3

    def test_empty_input(self):
        """Empty input gives empty output."""
        result = self_tweet_filter(make_query(), [])
        assert result.kept == []


class TestPreviouslySeenPostsFilter:
    """Tests for previously_seen_posts_filter."""

    def test_seen_ids_in_query_removed(self):
        """Posts listed in query.seen_ids must be removed."""
        q = make_query(seen_ids=[10, 20])
        candidates = [
            make_candidate(tweet_id=10),
            make_candidate(tweet_id=20),
            make_candidate(tweet_id=30),
        ]
        result = previously_seen_posts_filter(q, candidates)
        kept_ids = {c.tweet_id for c in result.kept}
        removed_ids = {c.tweet_id for c in result.removed}
        assert 10 not in kept_ids
        assert 20 not in kept_ids
        assert 30 in kept_ids
        assert {10, 20} == removed_ids

    def test_bloom_filter_seen_ids_removed(self):
        """Posts in a Bloom filter entry must be filtered out."""
        bf = ImpressionBloomFilterEntry(bloom_filter={100, 200})
        q = make_query(bloom_entries=[bf])
        candidates = [
            make_candidate(tweet_id=100),
            make_candidate(tweet_id=200),
            make_candidate(tweet_id=300),
        ]
        result = previously_seen_posts_filter(q, candidates)
        kept_ids = {c.tweet_id for c in result.kept}
        assert 100 not in kept_ids
        assert 200 not in kept_ids
        assert 300 in kept_ids

    def test_no_seen_ids_all_kept(self):
        """With empty seen_ids and no bloom filters, all candidates are kept."""
        q = make_query()
        candidates = [make_candidate(tweet_id=i) for i in range(10)]
        result = previously_seen_posts_filter(q, candidates)
        assert len(result.kept) == 10
        assert result.removed == []

    def test_combined_seen_and_bloom(self):
        """Both seen_ids and bloom filter entries are respected simultaneously."""
        bf = ImpressionBloomFilterEntry(bloom_filter={500})
        q = make_query(seen_ids=[400], bloom_entries=[bf])
        candidates = [
            make_candidate(tweet_id=400),
            make_candidate(tweet_id=500),
            make_candidate(tweet_id=600),
        ]
        result = previously_seen_posts_filter(q, candidates)
        kept_ids = {c.tweet_id for c in result.kept}
        assert kept_ids == {600}

    def test_empty_candidates(self):
        """Empty candidate list returns empty results."""
        result = previously_seen_posts_filter(make_query(seen_ids=[1]), [])
        assert result.kept == []
        assert result.removed == []


class TestRetweetDeduplicationFilter:
    """Tests for retweet_deduplication_filter."""

    def test_retweet_dropped_when_original_present(self):
        """If original and retweet of the same source are both present, retweet is removed."""
        original = make_candidate(tweet_id=100)
        retweet = make_candidate(tweet_id=200, retweeted_tweet_id=100)
        result = retweet_deduplication_filter(make_query(), [original, retweet])
        kept_ids = {c.tweet_id for c in result.kept}
        removed_ids = {c.tweet_id for c in result.removed}
        assert 100 in kept_ids
        assert 200 in removed_ids

    def test_retweet_kept_when_original_absent(self):
        """A retweet with no corresponding original present is kept."""
        retweet = make_candidate(tweet_id=200, retweeted_tweet_id=999)
        result = retweet_deduplication_filter(make_query(), [retweet])
        assert any(c.tweet_id == 200 for c in result.kept)

    def test_no_retweets_all_kept(self):
        """Candidates with no retweeted_tweet_id are all kept unchanged."""
        candidates = [make_candidate(tweet_id=i) for i in range(5)]
        result = retweet_deduplication_filter(make_query(), candidates)
        assert len(result.kept) == 5
        assert result.removed == []


class TestAgeFilter:
    """Tests for age_filter (snowflake-aware post age filtering)."""

    def _make_snowflake(self, age_seconds: int) -> int:
        """Encode an age as a Twitter snowflake ID for test purposes."""
        TWITTER_EPOCH_MS = 1_288_834_974_657
        created_ms = int(time.time() * 1000) - age_seconds * 1000
        return (created_ms - TWITTER_EPOCH_MS) << 22

    def test_fresh_post_kept(self):
        """A post younger than max_age must be kept."""
        snowflake = self._make_snowflake(age_seconds=600)  # 10 minutes old
        c = make_candidate(tweet_id=snowflake)
        result = age_filter(make_query(), [c], max_age_seconds=3600)
        assert len(result.kept) == 1

    def test_old_post_removed(self):
        """A post older than max_age must be removed."""
        snowflake = self._make_snowflake(age_seconds=7200)  # 2 hours old
        c = make_candidate(tweet_id=snowflake)
        result = age_filter(make_query(), [c], max_age_seconds=3600)
        assert len(result.removed) == 1

    def test_mixed_ages(self):
        """Posts on either side of max_age are split correctly."""
        fresh = self._make_snowflake(age_seconds=100)
        old = self._make_snowflake(age_seconds=5000)
        candidates = [make_candidate(tweet_id=fresh), make_candidate(tweet_id=old)]
        result = age_filter(make_query(), candidates, max_age_seconds=3600)
        assert len(result.kept) == 1
        assert len(result.removed) == 1
        assert result.kept[0].tweet_id == fresh

    def test_empty_candidates(self):
        """Empty candidate list produces empty results."""
        result = age_filter(make_query(), [], max_age_seconds=3600)
        assert result.kept == []
        assert result.removed == []


# ---------------------------------------------------------------------------
# Ads blending
# ---------------------------------------------------------------------------


class TestSafeGapBlending:
    """Tests for safe_gap_blend (SafeGapAdsBlender)."""

    def test_no_ads_returns_posts_only(self):
        """With no ads, the output is exactly the posts in order."""
        posts = [make_candidate(i) for i in range(10)]
        items = safe_gap_blend(posts, [])
        assert len(items) == 10
        assert all(not item.is_ad for item in items)

    def test_too_few_posts_no_ads_injected(self):
        """Fewer than MIN_POSTS_FOR_ADS posts means no ads are inserted."""
        posts = [make_candidate(i) for i in range(3)]
        ads = [make_ad(ad_id=1)]
        items = safe_gap_blend(posts, ads, min_posts=MIN_POSTS_FOR_ADS)
        assert all(not item.is_ad for item in items)

    def test_ad_inserted_between_safe_posts(self):
        """An ad must appear in the feed when sufficient safe posts exist."""
        posts = [make_candidate(i) for i in range(10)]
        ads = [make_ad(ad_id=99, insert_position=4)]
        items = safe_gap_blend(posts, ads)
        ad_items = [it for it in items if it.is_ad]
        assert len(ad_items) == 1

    def test_positions_are_sequential(self):
        """All FeedItem positions must form a zero-based sequential index."""
        posts = [make_candidate(i) for i in range(10)]
        ads = [make_ad(ad_id=1, insert_position=4)]
        items = safe_gap_blend(posts, ads)
        assert [it.position for it in items] == list(range(len(items)))

    def test_no_ad_adjacent_to_brand_unsafe_post(self):
        """Ads must not be placed immediately next to brand_safety_low posts."""
        posts = [
            make_candidate(0, brand_safety_low=False),
            make_candidate(1, brand_safety_low=True),   # unsafe
            make_candidate(2, brand_safety_low=False),
            make_candidate(3, brand_safety_low=False),
            make_candidate(4, brand_safety_low=False),
            make_candidate(5, brand_safety_low=False),
        ]
        ads = [make_ad(ad_id=1, insert_position=1)]
        items = safe_gap_blend(posts, ads)
        for i, item in enumerate(items):
            if item.is_ad:
                # Adjacent posts (i-1 and i+1) must not be brand-unsafe
                if i > 0 and items[i - 1].post:
                    assert not items[i - 1].post.brand_safety_low
                if i + 1 < len(items) and items[i + 1].post:
                    assert not items[i + 1].post.brand_safety_low

    def test_total_item_count(self):
        """Total feed items = number of posts + number of ads placed."""
        posts = [make_candidate(i) for i in range(15)]
        ads = [make_ad(ad_id=i, insert_position=i * 5) for i in range(2)]
        items = safe_gap_blend(posts, ads)
        ad_count = sum(1 for it in items if it.is_ad)
        post_count = sum(1 for it in items if not it.is_ad)
        assert post_count == 15
        assert ad_count <= 2


class TestPartitionOrganicBlending:
    """Tests for partition_organic_blend (PartitionOrganicAdsBlender)."""

    def test_no_ads_returns_posts_only(self):
        """With no ads, all items are posts in original order."""
        posts = [make_candidate(i) for i in range(8)]
        items = partition_organic_blend(posts, [])
        assert all(not item.is_ad for item in items)

    def test_too_few_posts_no_ads(self):
        """Fewer than MIN_POSTS_FOR_ADS posts: no ads inserted."""
        posts = [make_candidate(i) for i in range(3)]
        ads = [make_ad(ad_id=1)]
        items = partition_organic_blend(posts, ads, min_posts=5)
        assert all(not item.is_ad for item in items)

    def test_ad_placed_between_safe_posts(self):
        """An ad must appear in the output when posts are sufficient."""
        posts = [make_candidate(i, score=float(10 - i)) for i in range(10)]
        ads = [make_ad(ad_id=77, requested_spacing=4)]
        items = partition_organic_blend(posts, ads)
        ad_items = [it for it in items if it.is_ad]
        # With 10 safe posts and spacing 4, at least one ad should be placed
        assert len(ad_items) >= 1

    def test_unsafe_ad_not_placed(self):
        """An ad flagged brand_safety_low must not appear in the feed."""
        posts = [make_candidate(i, score=float(10 - i)) for i in range(10)]
        ads = [make_ad(ad_id=99, brand_safety_low=True)]
        items = partition_organic_blend(posts, ads)
        ad_items = [it for it in items if it.is_ad]
        assert len(ad_items) == 0

    def test_all_posts_appear_in_output(self):
        """Every input post must appear exactly once in the final feed."""
        posts = [make_candidate(i) for i in range(12)]
        ads = [make_ad(ad_id=1, requested_spacing=5)]
        items = partition_organic_blend(posts, ads)
        output_post_ids = [it.post.tweet_id for it in items if it.post is not None]
        input_post_ids = [p.tweet_id for p in posts]
        assert sorted(output_post_ids) == sorted(input_post_ids)

    def test_positions_assigned(self):
        """Positions in the output are zero-based sequential integers."""
        posts = [make_candidate(i) for i in range(10)]
        ads = [make_ad(ad_id=1)]
        items = partition_organic_blend(posts, ads)
        assert [it.position for it in items] == list(range(len(items)))


# ---------------------------------------------------------------------------
# End-to-end orchestration: query hydration → filtering → blending
# ---------------------------------------------------------------------------


class TestEndToEndOrchestration:
    """Integration-style tests for the full Home Mixer pipeline."""

    def test_pipeline_drops_seen_and_self_tweets(self):
        """Applying seen-filter then self-tweet-filter produces a clean feed."""
        viewer = 42
        q = make_query(user_id=viewer, seen_ids=[1, 2])
        candidates = [
            make_candidate(tweet_id=1, author_id=99),    # seen
            make_candidate(tweet_id=2, author_id=99),    # seen
            make_candidate(tweet_id=3, author_id=viewer), # self
            make_candidate(tweet_id=4, author_id=100),   # OK
            make_candidate(tweet_id=5, author_id=101),   # OK
        ]
        after_seen = previously_seen_posts_filter(q, candidates)
        after_self = self_tweet_filter(q, after_seen.kept)
        kept_ids = {c.tweet_id for c in after_self.kept}
        assert kept_ids == {4, 5}

    def test_pipeline_deduplicates_then_blends_ads(self):
        """Deduplication runs before ad blending; final feed has correct shape."""
        q = make_query()
        candidates = [
            make_candidate(tweet_id=10),
            make_candidate(tweet_id=10),  # duplicate
            make_candidate(tweet_id=11),
            make_candidate(tweet_id=12),
            make_candidate(tweet_id=13),
            make_candidate(tweet_id=14),
            make_candidate(tweet_id=15),
        ]
        deduped = drop_duplicates_filter(q, candidates)
        ads = [make_ad(ad_id=1, insert_position=3)]
        feed = safe_gap_blend(deduped.kept, ads)
        post_ids = [it.post.tweet_id for it in feed if it.post]
        # All unique posts present
        assert sorted(post_ids) == [10, 11, 12, 13, 14, 15]
        # Exactly one ad
        assert sum(1 for it in feed if it.is_ad) == 1

    def test_pipeline_with_no_candidates_returns_empty(self):
        """A feed request with zero candidates returns an empty feed."""
        q = make_query()
        result = drop_duplicates_filter(q, [])
        feed = safe_gap_blend(result.kept, [])
        assert feed == []

    def test_query_topic_mode_flag(self):
        """topic_ids being set is correctly reflected in the query object."""
        q = ScoredPostsQuery(user_id=1, topic_ids=[101, 202, 303])
        assert len(q.topic_ids) > 0

    def test_bloom_filter_union_across_multiple_entries(self):
        """Multiple bloom filter entries are each consulted."""
        bf1 = ImpressionBloomFilterEntry(bloom_filter={100, 200})
        bf2 = ImpressionBloomFilterEntry(bloom_filter={300, 400})
        q = make_query(bloom_entries=[bf1, bf2])
        candidates = [
            make_candidate(tweet_id=100),
            make_candidate(tweet_id=300),
            make_candidate(tweet_id=500),
        ]
        result = previously_seen_posts_filter(q, candidates)
        kept_ids = {c.tweet_id for c in result.kept}
        assert kept_ids == {500}

    def test_retweet_dedup_before_ad_blend(self):
        """Retweet dedup runs before blending: ad count unaffected by dedup."""
        candidates = [
            make_candidate(tweet_id=1),
            make_candidate(tweet_id=2, retweeted_tweet_id=1),  # same source → removed
            make_candidate(tweet_id=3),
            make_candidate(tweet_id=4),
            make_candidate(tweet_id=5),
            make_candidate(tweet_id=6),
        ]
        q = make_query()
        after_dedup = retweet_deduplication_filter(q, candidates)
        ads = [make_ad(ad_id=1, insert_position=3)]
        feed = safe_gap_blend(after_dedup.kept, ads)
        post_ids = [it.post.tweet_id for it in feed if it.post]
        assert 2 not in post_ids  # retweet was removed
        assert 1 in post_ids      # original remains


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
