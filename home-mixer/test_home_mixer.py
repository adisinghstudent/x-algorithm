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
Tests for Home Mixer orchestration, query/candidate hydration, and feed blending.

Home Mixer is the Rust service that assembles the For You timeline.  It runs a
candidate pipeline: sources retrieve candidates, query hydrators enrich the
request context, candidate hydrators enrich each post, filters remove ineligible
posts, scoring ranks them, selectors choose the final set, and side effects fire
async work afterwards.

These tests model the core algorithmic behaviour as pure Python, following the
same self-contained, no-fixture, no-mock pattern used in
``phoenix/test_recsys_model.py``.  They mirror:
  - ``home-mixer/src/sources/`` (candidate source logic)
  - ``home-mixer/src/query_hydrators/`` (query context enrichment)
  - ``home-mixer/src/candidate_hydrators/`` (per-post enrichment)
  - ``home-mixer/src/selectors/`` (TopKScoreSelector, BlenderSelector)
  - ``home-mixer/src/scorers/`` (weighted score computation)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Union

import pytest


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class UserFeatures:
    """User-level context hydrated before candidate retrieval."""

    user_id: int
    followed_user_ids: List[int] = field(default_factory=list)
    blocked_user_ids: List[int] = field(default_factory=list)
    followed_topic_ids: List[int] = field(default_factory=list)
    inferred_gender: Optional[str] = None
    inferred_gender_score: float = 0.0


@dataclass
class ScoredPostsQuery:
    """Mirror of ``home-mixer/src/models/scored_posts_query.rs``."""

    user_id: int
    user_features: UserFeatures = field(default_factory=lambda: UserFeatures(user_id=0))
    seen_ids: Set[int] = field(default_factory=set)
    cached_posts: List["PostCandidate"] = field(default_factory=list)
    has_cached_posts: bool = False
    is_preview: bool = False
    who_to_follow_eligible: bool = False
    push_to_home_post_id: Optional[int] = None
    retrieval_sequence: Optional[List[float]] = None


@dataclass
class SubScores:
    """Engagement sub-scores predicted by Phoenix."""

    favorite_score: float = 0.0
    reply_score: float = 0.0
    retweet_score: float = 0.0
    click_score: float = 0.0
    not_interested_score: float = 0.0


@dataclass
class PostCandidate:
    """Mirror of the PostCandidate struct in home-mixer sources."""

    post_id: int
    author_id: int
    created_at: int
    score: Optional[float] = None
    weighted_score: Optional[float] = None
    sub_scores: Optional[SubScores] = None
    is_in_network: bool = False
    language_code: Optional[str] = None
    media_type: Optional[str] = None  # "image", "video", None
    is_nsfw: bool = False
    brand_safety_score: float = 1.0  # 1.0 = safe, 0.0 = unsafe


@dataclass
class AdCandidate:
    """A sponsored ad item in the feed."""

    ad_id: int
    score: float = 0.0


@dataclass
class WhoToFollowItem:
    """A who-to-follow recommendation module."""

    recommended_user_ids: List[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Feed item union — mirrors FeedItem in Rust
# ---------------------------------------------------------------------------


@dataclass
class FeedItemPost:
    candidate: PostCandidate


@dataclass
class FeedItemAd:
    candidate: AdCandidate


@dataclass
class FeedItemWhoToFollow:
    module: WhoToFollowItem


FeedItem = Union[FeedItemPost, FeedItemAd, FeedItemWhoToFollow]


# ---------------------------------------------------------------------------
# Query hydrators
# ---------------------------------------------------------------------------


def hydrate_followed_user_ids(query: ScoredPostsQuery, followed_ids: List[int]) -> None:
    """Mirror of ``FollowedUserIdsQueryHydrator``.

    In production this calls the SocialGraph service.  Here the caller supplies
    the IDs directly so the test does not need a real service.
    """
    query.user_features.followed_user_ids = list(followed_ids)


def hydrate_blocked_user_ids(query: ScoredPostsQuery, blocked_ids: List[int]) -> None:
    """Mirror of ``BlockedUserIdsQueryHydrator``."""
    query.user_features.blocked_user_ids = list(blocked_ids)


def hydrate_retrieval_sequence(query: ScoredPostsQuery, sequence: List[float]) -> None:
    """Mirror of ``RetrievalSequenceQueryHydrator``."""
    query.retrieval_sequence = list(sequence)


def hydrate_inferred_gender(
    query: ScoredPostsQuery, gender: str, score: float
) -> None:
    """Mirror of ``UserInferredGenderQueryHydrator``."""
    query.user_features.inferred_gender = gender
    query.user_features.inferred_gender_score = score


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

# Weights used by the production scorer (from home-mixer/src/scorers/).
SCORE_WEIGHTS = {
    "favorite": 0.5,
    "reply": 1.0,
    "retweet": 0.4,
    "click": 0.2,
    "not_interested": -0.5,
}


def compute_weighted_score(sub_scores: SubScores) -> float:
    """Combine engagement sub-scores into a single weighted ranking score."""
    return (
        SCORE_WEIGHTS["favorite"] * sub_scores.favorite_score
        + SCORE_WEIGHTS["reply"] * sub_scores.reply_score
        + SCORE_WEIGHTS["retweet"] * sub_scores.retweet_score
        + SCORE_WEIGHTS["click"] * sub_scores.click_score
        + SCORE_WEIGHTS["not_interested"] * sub_scores.not_interested_score
    )


def score_candidates(candidates: List[PostCandidate]) -> List[PostCandidate]:
    """Compute and attach weighted_score to each candidate."""
    for c in candidates:
        if c.sub_scores is not None:
            c.weighted_score = compute_weighted_score(c.sub_scores)
        elif c.score is not None:
            c.weighted_score = c.score
    return candidates


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def apply_brand_safety_filter(
    candidates: List[PostCandidate], min_brand_safety: float = 0.5
) -> List[PostCandidate]:
    """Remove candidates whose brand_safety_score is below the threshold."""
    return [c for c in candidates if c.brand_safety_score >= min_brand_safety]


def apply_blocked_author_filter(
    candidates: List[PostCandidate], blocked_user_ids: Set[int]
) -> List[PostCandidate]:
    """Remove candidates authored by blocked users."""
    return [c for c in candidates if c.author_id not in blocked_user_ids]


def apply_language_filter(
    candidates: List[PostCandidate], allowed_languages: Set[str]
) -> List[PostCandidate]:
    """Keep only candidates whose language_code is in allowed_languages (or is None)."""
    return [
        c for c in candidates
        if c.language_code is None or c.language_code in allowed_languages
    ]


def apply_nsfw_filter(candidates: List[PostCandidate]) -> List[PostCandidate]:
    """Remove NSFW candidates."""
    return [c for c in candidates if not c.is_nsfw]


# ---------------------------------------------------------------------------
# Selectors
# ---------------------------------------------------------------------------

NEG_INFINITY = float("-inf")


def top_k_score_selector(
    candidates: List[PostCandidate], k: int
) -> List[PostCandidate]:
    """Mirror of ``TopKScoreSelector``.

    Selects the top-K candidates by weighted_score (or score as fallback).
    """
    def _get_score(c: PostCandidate) -> float:
        if c.weighted_score is not None:
            return c.weighted_score
        if c.score is not None:
            return c.score
        return NEG_INFINITY

    return sorted(candidates, key=_get_score, reverse=True)[:k]


# Blender constants (from home-mixer/src/selectors/blender_selector.rs)
WHO_TO_FOLLOW_POSITION = 5
ADS_DENSITY = 6  # one ad every N organic posts


def blend_feed(
    scored_posts: List[PostCandidate],
    ads: List[AdCandidate],
    who_to_follow: Optional[WhoToFollowItem] = None,
) -> List[FeedItem]:
    """Mirror of ``BlenderSelector``.

    Interleaves ads every ADS_DENSITY organic posts and injects a
    WhoToFollow module at WHO_TO_FOLLOW_POSITION.
    """
    feed: List[FeedItem] = []
    ad_iter = iter(ads)
    organic_count = 0

    for post in scored_posts:
        feed.append(FeedItemPost(candidate=post))
        organic_count += 1

        # Inject WhoToFollow at the configured position (1-indexed insertion)
        if who_to_follow is not None and organic_count == WHO_TO_FOLLOW_POSITION:
            feed.append(FeedItemWhoToFollow(module=who_to_follow))

        # Inject an ad every ADS_DENSITY organic posts
        if organic_count % ADS_DENSITY == 0:
            ad = next(ad_iter, None)
            if ad is not None:
                feed.append(FeedItemAd(candidate=ad))

    return feed


# ---------------------------------------------------------------------------
# Tests — Query hydration
# ---------------------------------------------------------------------------


class TestQueryHydration:
    """Tests for query-level hydration functions."""

    def test_hydrate_followed_user_ids(self):
        """Followed user IDs are written into query.user_features."""
        query = ScoredPostsQuery(user_id=1)
        hydrate_followed_user_ids(query, [10, 20, 30])
        assert query.user_features.followed_user_ids == [10, 20, 30]

    def test_hydrate_followed_user_ids_empty(self):
        """Hydrating with an empty list results in an empty followed list."""
        query = ScoredPostsQuery(user_id=1)
        hydrate_followed_user_ids(query, [])
        assert query.user_features.followed_user_ids == []

    def test_hydrate_blocked_user_ids(self):
        """Blocked user IDs are written into query.user_features."""
        query = ScoredPostsQuery(user_id=1)
        hydrate_blocked_user_ids(query, [55, 66])
        assert query.user_features.blocked_user_ids == [55, 66]

    def test_hydrate_retrieval_sequence(self):
        """Retrieval sequence is stored on the query."""
        query = ScoredPostsQuery(user_id=1)
        seq = [0.1, 0.2, 0.3, 0.4]
        hydrate_retrieval_sequence(query, seq)
        assert query.retrieval_sequence == seq

    def test_hydrate_inferred_gender(self):
        """Inferred gender label and confidence score are stored on user_features."""
        query = ScoredPostsQuery(user_id=1)
        hydrate_inferred_gender(query, "male", 0.87)
        assert query.user_features.inferred_gender == "male"
        assert query.user_features.inferred_gender_score == pytest.approx(0.87)

    def test_hydration_order_is_additive(self):
        """Multiple hydrators can be applied to the same query without overwriting each other."""
        query = ScoredPostsQuery(user_id=42)
        hydrate_followed_user_ids(query, [1, 2, 3])
        hydrate_blocked_user_ids(query, [99])
        hydrate_retrieval_sequence(query, [0.5] * 8)

        assert query.user_features.followed_user_ids == [1, 2, 3]
        assert query.user_features.blocked_user_ids == [99]
        assert query.retrieval_sequence is not None and len(query.retrieval_sequence) == 8


# ---------------------------------------------------------------------------
# Tests — Scoring
# ---------------------------------------------------------------------------


class TestCandidateScoring:
    """Tests for the weighted engagement score computation."""

    def test_zero_sub_scores_gives_zero(self):
        """All-zero sub-scores produce a weighted score of 0."""
        score = compute_weighted_score(SubScores())
        assert score == pytest.approx(0.0)

    def test_favorite_only(self):
        """Only a favorite score contributes the correct weighted amount."""
        score = compute_weighted_score(SubScores(favorite_score=1.0))
        assert score == pytest.approx(SCORE_WEIGHTS["favorite"])

    def test_reply_only(self):
        """Only a reply score contributes the correct weighted amount."""
        score = compute_weighted_score(SubScores(reply_score=1.0))
        assert score == pytest.approx(SCORE_WEIGHTS["reply"])

    def test_not_interested_penalises_score(self):
        """A not_interested prediction subtracts from the total score."""
        score = compute_weighted_score(
            SubScores(favorite_score=1.0, not_interested_score=1.0)
        )
        expected = SCORE_WEIGHTS["favorite"] + SCORE_WEIGHTS["not_interested"]
        assert score == pytest.approx(expected)

    def test_combined_sub_scores(self):
        """All sub-scores are combined with correct weights."""
        ss = SubScores(
            favorite_score=0.8,
            reply_score=0.3,
            retweet_score=0.5,
            click_score=0.6,
            not_interested_score=0.1,
        )
        expected = (
            0.5 * 0.8 + 1.0 * 0.3 + 0.4 * 0.5 + 0.2 * 0.6 + (-0.5) * 0.1
        )
        assert compute_weighted_score(ss) == pytest.approx(expected, rel=1e-6)

    def test_score_candidates_attaches_weighted_score(self):
        """score_candidates populates weighted_score for each candidate."""
        candidates = [
            PostCandidate(
                post_id=i,
                author_id=1,
                created_at=1_000_000,
                sub_scores=SubScores(favorite_score=float(i) * 0.1),
            )
            for i in range(5)
        ]
        scored = score_candidates(candidates)
        for i, c in enumerate(scored):
            assert c.weighted_score is not None
            assert c.weighted_score == pytest.approx(SCORE_WEIGHTS["favorite"] * i * 0.1)

    def test_score_falls_back_to_raw_score(self):
        """When sub_scores is None, weighted_score copies from score."""
        c = PostCandidate(post_id=1, author_id=1, created_at=0, score=0.75)
        score_candidates([c])
        assert c.weighted_score == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# Tests — Filters
# ---------------------------------------------------------------------------


class TestCandidateFilters:
    """Tests for the various candidate filter functions."""

    def test_brand_safety_filter_removes_unsafe(self):
        """Candidates below the brand safety threshold are removed."""
        candidates = [
            PostCandidate(post_id=1, author_id=1, created_at=0, brand_safety_score=0.9),
            PostCandidate(post_id=2, author_id=1, created_at=0, brand_safety_score=0.3),
            PostCandidate(post_id=3, author_id=1, created_at=0, brand_safety_score=0.5),
        ]
        result = apply_brand_safety_filter(candidates, min_brand_safety=0.5)
        assert {c.post_id for c in result} == {1, 3}

    def test_brand_safety_filter_passes_all_safe(self):
        """All candidates pass when every score meets the threshold."""
        candidates = [
            PostCandidate(post_id=i, author_id=1, created_at=0, brand_safety_score=1.0)
            for i in range(5)
        ]
        assert len(apply_brand_safety_filter(candidates)) == 5

    def test_blocked_author_filter_removes_blocked(self):
        """Posts from blocked authors are removed."""
        candidates = [
            PostCandidate(post_id=1, author_id=10, created_at=0),
            PostCandidate(post_id=2, author_id=20, created_at=0),
            PostCandidate(post_id=3, author_id=30, created_at=0),
        ]
        result = apply_blocked_author_filter(candidates, blocked_user_ids={20})
        assert {c.post_id for c in result} == {1, 3}

    def test_blocked_author_filter_empty_blocklist(self):
        """An empty block list passes all candidates through."""
        candidates = [
            PostCandidate(post_id=i, author_id=i, created_at=0)
            for i in range(4)
        ]
        assert len(apply_blocked_author_filter(candidates, set())) == 4

    def test_language_filter_keeps_allowed(self):
        """Only posts in the allowed language set are kept."""
        candidates = [
            PostCandidate(post_id=1, author_id=1, created_at=0, language_code="en"),
            PostCandidate(post_id=2, author_id=1, created_at=0, language_code="es"),
            PostCandidate(post_id=3, author_id=1, created_at=0, language_code="fr"),
        ]
        result = apply_language_filter(candidates, allowed_languages={"en", "es"})
        assert {c.post_id for c in result} == {1, 2}

    def test_language_filter_none_passes_through(self):
        """Posts with no language code are not filtered out."""
        candidates = [
            PostCandidate(post_id=1, author_id=1, created_at=0, language_code=None),
        ]
        result = apply_language_filter(candidates, allowed_languages={"en"})
        assert len(result) == 1

    def test_nsfw_filter_removes_nsfw(self):
        """NSFW posts are removed."""
        candidates = [
            PostCandidate(post_id=1, author_id=1, created_at=0, is_nsfw=False),
            PostCandidate(post_id=2, author_id=1, created_at=0, is_nsfw=True),
            PostCandidate(post_id=3, author_id=1, created_at=0, is_nsfw=False),
        ]
        result = apply_nsfw_filter(candidates)
        assert {c.post_id for c in result} == {1, 3}

    def test_filters_can_be_chained(self):
        """Multiple filters applied in sequence combine correctly."""
        candidates = [
            PostCandidate(post_id=1, author_id=99, created_at=0, is_nsfw=False, brand_safety_score=0.9),
            PostCandidate(post_id=2, author_id=10, created_at=0, is_nsfw=True, brand_safety_score=0.9),
            PostCandidate(post_id=3, author_id=20, created_at=0, is_nsfw=False, brand_safety_score=0.2),
            PostCandidate(post_id=4, author_id=30, created_at=0, is_nsfw=False, brand_safety_score=0.9),
        ]
        after_nsfw = apply_nsfw_filter(candidates)
        after_brand = apply_brand_safety_filter(after_nsfw, min_brand_safety=0.5)
        after_blocked = apply_blocked_author_filter(after_brand, blocked_user_ids={99})
        assert {c.post_id for c in after_blocked} == {4}


# ---------------------------------------------------------------------------
# Tests — TopKScoreSelector
# ---------------------------------------------------------------------------


class TestTopKScoreSelector:
    """Tests for the TopKScoreSelector."""

    def test_selects_highest_scored_candidates(self):
        """top_k_score_selector returns the K candidates with the best scores."""
        candidates = [
            PostCandidate(post_id=i, author_id=1, created_at=0, score=float(i))
            for i in range(10)
        ]
        selected = top_k_score_selector(candidates, k=3)
        assert [c.post_id for c in selected] == [9, 8, 7]

    def test_top_k_larger_than_input_returns_all(self):
        """When k > len(candidates), all candidates are returned."""
        candidates = [
            PostCandidate(post_id=i, author_id=1, created_at=0, score=float(i))
            for i in range(4)
        ]
        assert len(top_k_score_selector(candidates, k=100)) == 4

    def test_zero_score_candidates_ranked_last(self):
        """Candidates with no score (None) rank last, after all scored candidates."""
        candidates = [
            PostCandidate(post_id=1, author_id=1, created_at=0, score=0.5),
            PostCandidate(post_id=2, author_id=1, created_at=0, score=None),
            PostCandidate(post_id=3, author_id=1, created_at=0, score=0.9),
        ]
        selected = top_k_score_selector(candidates, k=3)
        # Post 3 highest, then post 1, then post 2 (no score = -inf)
        assert selected[0].post_id == 3
        assert selected[1].post_id == 1
        assert selected[2].post_id == 2

    def test_weighted_score_takes_priority_over_score(self):
        """weighted_score is preferred over the raw score field."""
        c = PostCandidate(post_id=1, author_id=1, created_at=0, score=0.1, weighted_score=0.9)
        selected = top_k_score_selector([c], k=1)
        assert selected[0].weighted_score == pytest.approx(0.9)

    def test_empty_input_returns_empty(self):
        """top_k_score_selector with no candidates returns []."""
        assert top_k_score_selector([], k=5) == []

    def test_single_candidate(self):
        """A single candidate is always returned when k >= 1."""
        c = PostCandidate(post_id=42, author_id=1, created_at=0, score=1.23)
        result = top_k_score_selector([c], k=1)
        assert len(result) == 1
        assert result[0].post_id == 42


# ---------------------------------------------------------------------------
# Tests — BlenderSelector (feed blending)
# ---------------------------------------------------------------------------


class TestBlenderSelector:
    """Tests for the BlenderSelector that interleaves organic posts, ads, and modules."""

    def _make_posts(self, n: int) -> List[PostCandidate]:
        return [
            PostCandidate(post_id=i, author_id=1, created_at=1_000_000 + i)
            for i in range(n)
        ]

    def test_no_ads_no_modules_returns_all_posts(self):
        """With no ads or modules, the feed contains only organic posts."""
        posts = self._make_posts(5)
        feed = blend_feed(posts, ads=[], who_to_follow=None)
        assert len(feed) == 5
        assert all(isinstance(item, FeedItemPost) for item in feed)

    def test_ads_inserted_at_correct_density(self):
        """One ad is inserted every ADS_DENSITY organic posts."""
        posts = self._make_posts(12)  # 12 posts → 2 ads (at positions 6, 12)
        ads = [AdCandidate(ad_id=100), AdCandidate(ad_id=101)]
        feed = blend_feed(posts, ads=ads)

        ad_items = [item for item in feed if isinstance(item, FeedItemAd)]
        assert len(ad_items) == 2
        assert ad_items[0].candidate.ad_id == 100
        assert ad_items[1].candidate.ad_id == 101

    def test_ads_not_inserted_when_no_ads_available(self):
        """If there are fewer ads than slots, remaining slots are left empty."""
        posts = self._make_posts(12)
        feed = blend_feed(posts, ads=[AdCandidate(ad_id=99)])
        ad_items = [item for item in feed if isinstance(item, FeedItemAd)]
        assert len(ad_items) == 1  # only one ad despite two slots

    def test_who_to_follow_injected_at_correct_position(self):
        """The WhoToFollow module is injected after the Nth organic post."""
        posts = self._make_posts(10)
        wtf = WhoToFollowItem(recommended_user_ids=[7, 8, 9])
        feed = blend_feed(posts, ads=[], who_to_follow=wtf)

        wtf_items = [item for item in feed if isinstance(item, FeedItemWhoToFollow)]
        assert len(wtf_items) == 1
        # WHO_TO_FOLLOW_POSITION = 5, so it should appear after the 5th post
        # The feed at that point: 5 posts + 1 WTF = index 5
        assert isinstance(feed[WHO_TO_FOLLOW_POSITION], FeedItemWhoToFollow)

    def test_who_to_follow_only_injected_once(self):
        """WhoToFollow is injected at most once even with a long feed."""
        posts = self._make_posts(20)
        wtf = WhoToFollowItem(recommended_user_ids=[1, 2])
        feed = blend_feed(posts, ads=[], who_to_follow=wtf)
        wtf_items = [item for item in feed if isinstance(item, FeedItemWhoToFollow)]
        assert len(wtf_items) == 1

    def test_organic_post_count_preserved(self):
        """The total number of organic posts in the feed equals the input."""
        posts = self._make_posts(8)
        ads = [AdCandidate(ad_id=0)]
        wtf = WhoToFollowItem(recommended_user_ids=[1])
        feed = blend_feed(posts, ads=ads, who_to_follow=wtf)

        organic = [item for item in feed if isinstance(item, FeedItemPost)]
        assert len(organic) == 8

    def test_empty_post_list_returns_empty_feed(self):
        """An empty candidate list produces an empty feed."""
        feed = blend_feed([], ads=[AdCandidate(ad_id=0)], who_to_follow=None)
        assert feed == []

    def test_feed_order_preserves_post_ranking(self):
        """Organic posts appear in the feed in the order they were passed in."""
        posts = self._make_posts(6)
        feed = blend_feed(posts, ads=[], who_to_follow=None)
        organic = [item.candidate.post_id for item in feed if isinstance(item, FeedItemPost)]
        assert organic == [p.post_id for p in posts]


# ---------------------------------------------------------------------------
# Tests — End-to-end orchestration
# ---------------------------------------------------------------------------


class TestHomeMixerOrchestration:
    """End-to-end pipeline tests: hydrate → score → filter → select → blend."""

    def _build_query(self, user_id: int = 1) -> ScoredPostsQuery:
        q = ScoredPostsQuery(user_id=user_id, user_features=UserFeatures(user_id=user_id))
        return q

    def test_full_pipeline_for_in_network_feed(self):
        """Simulates a complete For You feed build for an in-network request."""
        query = self._build_query(user_id=42)

        # Step 1: Query hydration
        hydrate_followed_user_ids(query, [101, 102, 103])
        hydrate_blocked_user_ids(query, [999])
        hydrate_retrieval_sequence(query, [0.1] * 16)

        assert len(query.user_features.followed_user_ids) == 3

        # Step 2: Source produces candidates (simulating ThunderSource output)
        raw_candidates = [
            PostCandidate(
                post_id=i,
                author_id=101 + (i % 3),
                created_at=1_000_000 + i * 60,
                is_in_network=True,
                sub_scores=SubScores(
                    favorite_score=float(i) * 0.05,
                    reply_score=float(i % 4) * 0.1,
                ),
                brand_safety_score=0.9 if i != 3 else 0.1,
                is_nsfw=i == 7,
                language_code="en",
            )
            for i in range(10)
        ]

        # Step 3: Scoring
        score_candidates(raw_candidates)

        # Step 4: Filtering
        filtered = apply_nsfw_filter(raw_candidates)
        filtered = apply_brand_safety_filter(filtered)
        filtered = apply_blocked_author_filter(
            filtered, blocked_user_ids=set(query.user_features.blocked_user_ids)
        )
        filtered = apply_language_filter(filtered, allowed_languages={"en"})

        # NSFW post 7 and unsafe post 3 removed → 8 remain
        assert len(filtered) == 8

        # Step 5: Top-K selection
        selected = top_k_score_selector(filtered, k=5)
        assert len(selected) == 5
        # All selected should have a weighted_score
        assert all(c.weighted_score is not None for c in selected)
        # Selected posts should all be in descending weighted_score order
        scores = [c.weighted_score for c in selected if c.weighted_score is not None]
        assert scores == sorted(scores, reverse=True)

        # Step 6: Feed blending
        ads = [AdCandidate(ad_id=200)]
        wtf = WhoToFollowItem(recommended_user_ids=[77, 88])
        feed = blend_feed(selected, ads=ads, who_to_follow=wtf)

        organic = [item for item in feed if isinstance(item, FeedItemPost)]
        assert len(organic) == 5

    def test_cached_posts_bypass_source(self):
        """When has_cached_posts is True, the pipeline uses cached candidates directly."""
        query = ScoredPostsQuery(
            user_id=5,
            user_features=UserFeatures(user_id=5),
            has_cached_posts=True,
            cached_posts=[
                PostCandidate(post_id=i, author_id=1, created_at=i, score=float(i))
                for i in range(4)
            ],
        )

        # Simulate CachedPostsSource: use cached_posts as candidates
        candidates = list(query.cached_posts)
        selected = top_k_score_selector(candidates, k=3)
        assert len(selected) == 3
        assert selected[0].post_id == 3  # highest score

    def test_empty_candidate_pool_produces_empty_feed(self):
        """When no candidates survive filtering, the feed is empty."""
        query = self._build_query()
        hydrate_blocked_user_ids(query, [1])  # block the only author

        candidates = [
            PostCandidate(post_id=1, author_id=1, created_at=0, score=0.9),
        ]
        filtered = apply_blocked_author_filter(
            candidates, blocked_user_ids=set(query.user_features.blocked_user_ids)
        )
        feed = blend_feed(filtered, ads=[])
        assert feed == []

    def test_out_of_network_candidates_mixed_with_in_network(self):
        """In-network and out-of-network candidates can be mixed in the same pipeline."""
        in_network = [
            PostCandidate(post_id=1, author_id=10, created_at=1000, score=0.8, is_in_network=True),
            PostCandidate(post_id=2, author_id=11, created_at=1100, score=0.6, is_in_network=True),
        ]
        out_of_network = [
            PostCandidate(post_id=3, author_id=99, created_at=1200, score=0.9, is_in_network=False),
            PostCandidate(post_id=4, author_id=88, created_at=1300, score=0.7, is_in_network=False),
        ]
        all_candidates = in_network + out_of_network
        selected = top_k_score_selector(all_candidates, k=3)

        # Top-3 by score: post 3 (0.9), post 1 (0.8), post 4 (0.7)
        assert selected[0].post_id == 3
        assert selected[1].post_id == 1
        assert selected[2].post_id == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
