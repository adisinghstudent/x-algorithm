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

"""Tests for the Thunder in-network retrieval layer.

These tests mirror the logic implemented in the Rust Thunder service:
  - PostStore insert/retrieve semantics
  - Retention trimming
  - Deletion filtering
  - Reply-chain filtering (secondary posts)
  - score_recent sort + truncation
  - analyze_and_report_post_statistics computations
  - Concurrency / capacity guard (semaphore model)

All logic is re-implemented here in pure Python so the suite runs without
any compiled extension or gRPC dependency.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import pytest


# ---------------------------------------------------------------------------
# Pure-Python mirror of Thunder's core data types and algorithms
# ---------------------------------------------------------------------------

@dataclass
class LightPost:
    """Mirrors thunder's LightPost proto / struct."""
    post_id: int
    author_id: int
    created_at: int          # Unix seconds
    in_reply_to_tweet_id: Optional[int] = None
    retweeted_tweet_id: Optional[int] = None
    retweeted_user_id: Optional[int] = None
    has_video: bool = False
    is_deleted: bool = False


@dataclass
class TinyPost:
    """Compact index entry stored per-user in the PostStore timeline."""
    post_id: int
    created_at: int

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TinyPost):
            return NotImplemented
        return self.post_id == other.post_id and self.created_at == other.created_at

    def __hash__(self) -> int:
        return hash((self.post_id, self.created_at))


MAX_TINY_POSTS_PER_USER_SCAN = 200
MAX_POSTS_PER_USER = 100


class PostStore:
    """Pure-Python mirror of thunder/posts/post_store.rs.

    Maintains per-author timelines (deque of TinyPost, newest at right /
    oldest at left) plus a global post map keyed by post_id.
    """

    def __init__(self, retention_seconds: int = 7 * 24 * 3600) -> None:
        self.retention_seconds = retention_seconds
        self.posts: Dict[int, LightPost] = {}
        # per-user timelines (newest = right end)
        self.original_posts_by_user: Dict[int, deque] = {}   # non-reply, non-retweet
        self.secondary_posts_by_user: Dict[int, deque] = {}  # replies + retweets
        self.video_posts_by_user: Dict[int, deque] = {}      # has_video=True
        self.deleted_posts: Set[int] = set()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _is_reply(self, post: LightPost) -> bool:
        return post.in_reply_to_tweet_id is not None

    def _is_retweet(self, post: LightPost) -> bool:
        return post.retweeted_tweet_id is not None

    def _user_deque(self, mapping: Dict[int, deque], user_id: int) -> deque:
        if user_id not in mapping:
            mapping[user_id] = deque()
        return mapping[user_id]

    # ------------------------------------------------------------------
    # Insertion
    # ------------------------------------------------------------------

    def insert_posts(self, posts: List[LightPost], now: Optional[int] = None) -> None:
        """Insert posts, dropping those outside the retention window."""
        if now is None:
            now = int(time.time())
        cutoff = now - self.retention_seconds

        for post in posts:
            if post.created_at < cutoff:
                continue  # too old — skip
            if post.created_at > now + 60:
                continue  # future-dated — skip

            self.posts[post.post_id] = post
            tiny = TinyPost(post_id=post.post_id, created_at=post.created_at)

            if post.has_video:
                dq = self._user_deque(self.video_posts_by_user, post.author_id)
                dq.append(tiny)

            if self._is_reply(post) or self._is_retweet(post):
                dq = self._user_deque(self.secondary_posts_by_user, post.author_id)
                dq.append(tiny)
            else:
                dq = self._user_deque(self.original_posts_by_user, post.author_id)
                dq.append(tiny)

    # ------------------------------------------------------------------
    # Deletion
    # ------------------------------------------------------------------

    def mark_as_deleted(self, post_ids: List[int]) -> None:
        for pid in post_ids:
            self.deleted_posts.add(pid)
            self.posts.pop(pid, None)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def _get_posts_from_map(
        self,
        timeline_map: Dict[int, deque],
        user_ids: List[int],
        exclude_tweet_ids: Set[int],
        max_per_user: int = MAX_POSTS_PER_USER,
        following_user_ids: Optional[Set[int]] = None,
    ) -> List[LightPost]:
        """Return posts for the given user set, scanning newest-first."""
        results: List[LightPost] = []
        for uid in user_ids:
            dq = timeline_map.get(uid)
            if not dq:
                continue
            # Scan from newest (right) to oldest (left)
            scanned = 0
            for tiny in reversed(dq):
                if scanned >= MAX_TINY_POSTS_PER_USER_SCAN:
                    break
                scanned += 1
                if tiny.post_id in self.deleted_posts:
                    continue
                if tiny.post_id in exclude_tweet_ids:
                    continue
                post = self.posts.get(tiny.post_id)
                if post is None:
                    continue
                # For secondary (reply) posts: only include if the original author
                # is in the viewer's following set.
                if timeline_map is self.secondary_posts_by_user:
                    if following_user_ids is not None:
                        orig_author = post.retweeted_user_id
                        if orig_author is not None and orig_author not in following_user_ids:
                            continue
                results.append(post)
                if len(results) >= max_per_user * len(user_ids):
                    break
        return results

    def get_all_posts_by_users(
        self,
        user_ids: List[int],
        exclude_tweet_ids: Optional[Set[int]] = None,
        following_user_ids: Optional[Set[int]] = None,
        now: Optional[int] = None,  # unused here, accepted for test convenience
    ) -> List[LightPost]:
        exc = exclude_tweet_ids or set()
        originals = self._get_posts_from_map(
            self.original_posts_by_user, user_ids, exc
        )
        secondary = self._get_posts_from_map(
            self.secondary_posts_by_user, user_ids, exc,
            following_user_ids=following_user_ids
        )
        return originals + secondary

    def get_videos_by_users(
        self,
        user_ids: List[int],
        exclude_tweet_ids: Optional[Set[int]] = None,
    ) -> List[LightPost]:
        exc = exclude_tweet_ids or set()
        return self._get_posts_from_map(self.video_posts_by_user, user_ids, exc)

    # ------------------------------------------------------------------
    # Retention trimming
    # ------------------------------------------------------------------

    def trim_old_posts(self, now: Optional[int] = None) -> int:
        """Remove posts older than retention_seconds. Returns number removed."""
        if now is None:
            now = int(time.time())
        cutoff = now - self.retention_seconds
        removed = 0
        for dq in list(self.original_posts_by_user.values()) + \
                  list(self.secondary_posts_by_user.values()) + \
                  list(self.video_posts_by_user.values()):
            while dq and dq[0].created_at < cutoff:
                tiny = dq.popleft()
                self.posts.pop(tiny.post_id, None)
                removed += 1
        return removed


# ---------------------------------------------------------------------------
# score_recent — mirror of ThunderServiceImpl::score_recent
# ---------------------------------------------------------------------------

def score_recent(posts: List[LightPost], max_results: int) -> List[LightPost]:
    """Sort by created_at descending and truncate to max_results."""
    sorted_posts = sorted(posts, key=lambda p: p.created_at, reverse=True)
    return sorted_posts[:max_results]


# ---------------------------------------------------------------------------
# analyze_and_report_post_statistics — mirror of the Rust helper
# ---------------------------------------------------------------------------

def analyze_post_statistics(posts: List[LightPost]) -> dict:
    """Return a statistics dict mirroring analyze_and_report_post_statistics."""
    if not posts:
        return {
            "count": 0,
            "unique_authors": 0,
            "reply_ratio": 0.0,
            "min_created_at": None,
            "max_created_at": None,
            "time_range_seconds": 0,
        }

    min_ts = min(p.created_at for p in posts)
    max_ts = max(p.created_at for p in posts)
    unique_authors = len({p.author_id for p in posts})
    reply_count = sum(1 for p in posts if p.in_reply_to_tweet_id is not None)
    reply_ratio = reply_count / len(posts)

    return {
        "count": len(posts),
        "unique_authors": unique_authors,
        "reply_ratio": reply_ratio,
        "min_created_at": min_ts,
        "max_created_at": max_ts,
        "time_range_seconds": max_ts - min_ts,
    }


# ===========================================================================
# Tests
# ===========================================================================

NOW = 1_700_000_000  # fixed "now" for deterministic tests


class TestTinyPost:
    """Tests for the TinyPost value type."""

    def test_equality(self):
        a = TinyPost(post_id=1, created_at=1000)
        b = TinyPost(post_id=1, created_at=1000)
        assert a == b

    def test_inequality_different_id(self):
        a = TinyPost(post_id=1, created_at=1000)
        b = TinyPost(post_id=2, created_at=1000)
        assert a != b

    def test_inequality_different_ts(self):
        a = TinyPost(post_id=1, created_at=1000)
        b = TinyPost(post_id=1, created_at=2000)
        assert a != b

    def test_hashable(self):
        """TinyPost should be usable in a set."""
        s = {TinyPost(1, 1000), TinyPost(1, 1000), TinyPost(2, 2000)}
        assert len(s) == 2


class TestPostStoreInsertion:
    """Tests for PostStore.insert_posts."""

    def test_basic_insert_and_retrieve(self):
        store = PostStore(retention_seconds=3600)
        post = LightPost(post_id=1, author_id=10, created_at=NOW)
        store.insert_posts([post], now=NOW)

        results = store.get_all_posts_by_users([10], now=NOW)
        assert len(results) == 1
        assert results[0].post_id == 1

    def test_future_dated_post_is_dropped(self):
        """Posts created more than 60 s in the future are rejected."""
        store = PostStore(retention_seconds=3600)
        future_post = LightPost(post_id=99, author_id=10, created_at=NOW + 300)
        store.insert_posts([future_post], now=NOW)
        assert 99 not in store.posts

    def test_expired_post_is_dropped(self):
        """Posts outside the retention window are not stored."""
        store = PostStore(retention_seconds=3600)
        old_post = LightPost(post_id=42, author_id=10, created_at=NOW - 7200)
        store.insert_posts([old_post], now=NOW)
        assert 42 not in store.posts

    def test_video_post_in_video_timeline(self):
        store = PostStore(retention_seconds=3600)
        post = LightPost(post_id=7, author_id=20, created_at=NOW, has_video=True)
        store.insert_posts([post], now=NOW)

        videos = store.get_videos_by_users([20])
        assert len(videos) == 1
        assert videos[0].post_id == 7

    def test_non_video_not_in_video_timeline(self):
        store = PostStore(retention_seconds=3600)
        post = LightPost(post_id=8, author_id=20, created_at=NOW, has_video=False)
        store.insert_posts([post], now=NOW)

        videos = store.get_videos_by_users([20])
        assert len(videos) == 0

    def test_reply_goes_to_secondary_timeline(self):
        store = PostStore(retention_seconds=3600)
        reply = LightPost(post_id=5, author_id=30, created_at=NOW,
                          in_reply_to_tweet_id=4)
        store.insert_posts([reply], now=NOW)

        assert 30 in store.secondary_posts_by_user
        assert 30 not in store.original_posts_by_user

    def test_retweet_goes_to_secondary_timeline(self):
        store = PostStore(retention_seconds=3600)
        rt = LightPost(post_id=6, author_id=30, created_at=NOW,
                       retweeted_tweet_id=3, retweeted_user_id=99)
        store.insert_posts([rt], now=NOW)

        assert 30 in store.secondary_posts_by_user

    def test_original_post_goes_to_original_timeline(self):
        store = PostStore(retention_seconds=3600)
        orig = LightPost(post_id=11, author_id=40, created_at=NOW)
        store.insert_posts([orig], now=NOW)

        assert 40 in store.original_posts_by_user
        assert 40 not in store.secondary_posts_by_user

    def test_multiple_users(self):
        store = PostStore(retention_seconds=3600)
        posts = [
            LightPost(post_id=100, author_id=1, created_at=NOW),
            LightPost(post_id=200, author_id=2, created_at=NOW),
            LightPost(post_id=300, author_id=3, created_at=NOW),
        ]
        store.insert_posts(posts, now=NOW)

        results = store.get_all_posts_by_users([1, 2, 3], now=NOW)
        ids = {p.post_id for p in results}
        assert ids == {100, 200, 300}


class TestPostStoreDeletion:
    """Tests for PostStore.mark_as_deleted."""

    def test_deleted_post_not_returned(self):
        store = PostStore(retention_seconds=3600)
        store.insert_posts([LightPost(post_id=1, author_id=10, created_at=NOW)], now=NOW)
        store.mark_as_deleted([1])

        results = store.get_all_posts_by_users([10])
        assert all(p.post_id != 1 for p in results)

    def test_delete_nonexistent_post_is_safe(self):
        store = PostStore(retention_seconds=3600)
        store.mark_as_deleted([9999])  # should not raise
        assert 9999 in store.deleted_posts

    def test_only_deleted_post_filtered(self):
        store = PostStore(retention_seconds=3600)
        posts = [
            LightPost(post_id=1, author_id=10, created_at=NOW),
            LightPost(post_id=2, author_id=10, created_at=NOW - 60),
        ]
        store.insert_posts(posts, now=NOW)
        store.mark_as_deleted([1])

        results = store.get_all_posts_by_users([10])
        assert len(results) == 1
        assert results[0].post_id == 2

    def test_delete_from_video_timeline(self):
        store = PostStore(retention_seconds=3600)
        store.insert_posts(
            [LightPost(post_id=5, author_id=20, created_at=NOW, has_video=True)],
            now=NOW
        )
        store.mark_as_deleted([5])

        assert len(store.get_videos_by_users([20])) == 0


class TestPostStoreExclusion:
    """Tests for exclude_tweet_ids parameter."""

    def test_excluded_posts_not_returned(self):
        store = PostStore(retention_seconds=3600)
        posts = [
            LightPost(post_id=1, author_id=10, created_at=NOW),
            LightPost(post_id=2, author_id=10, created_at=NOW - 60),
        ]
        store.insert_posts(posts, now=NOW)

        results = store.get_all_posts_by_users([10], exclude_tweet_ids={1})
        assert len(results) == 1
        assert results[0].post_id == 2

    def test_empty_exclusion_set_returns_all(self):
        store = PostStore(retention_seconds=3600)
        store.insert_posts(
            [LightPost(post_id=i, author_id=10, created_at=NOW - i * 10) for i in range(5)],
            now=NOW
        )
        results = store.get_all_posts_by_users([10], exclude_tweet_ids=set())
        assert len(results) == 5


class TestPostStoreReplyChainFilter:
    """Tests for secondary-post reply-chain filtering.

    The Rust PostStore only includes a secondary post (retweet/reply) in
    results if the original author is in the viewer's following set.
    """

    def test_retweet_included_when_original_author_followed(self):
        store = PostStore(retention_seconds=3600)
        rt = LightPost(post_id=10, author_id=50, created_at=NOW,
                       retweeted_tweet_id=9, retweeted_user_id=99)
        store.insert_posts([rt], now=NOW)

        results = store.get_all_posts_by_users([50], following_user_ids={99})
        assert len(results) == 1

    def test_retweet_excluded_when_original_author_not_followed(self):
        store = PostStore(retention_seconds=3600)
        rt = LightPost(post_id=10, author_id=50, created_at=NOW,
                       retweeted_tweet_id=9, retweeted_user_id=99)
        store.insert_posts([rt], now=NOW)

        results = store.get_all_posts_by_users([50], following_user_ids={1, 2, 3})
        assert len(results) == 0

    def test_original_posts_unaffected_by_following_filter(self):
        store = PostStore(retention_seconds=3600)
        orig = LightPost(post_id=20, author_id=60, created_at=NOW)
        store.insert_posts([orig], now=NOW)

        # No following_user_ids provided — originals are always returned
        results = store.get_all_posts_by_users([60])
        assert len(results) == 1


class TestPostStoreTrimming:
    """Tests for PostStore.trim_old_posts."""

    def test_trim_removes_expired_entries(self):
        store = PostStore(retention_seconds=3600)
        now = NOW
        posts = [
            LightPost(post_id=1, author_id=10, created_at=now - 7200),  # old
            LightPost(post_id=2, author_id=10, created_at=now - 1800),  # fresh
        ]
        # Insert at a different "now" so both pass the insertion window
        store.insert_posts(posts, now=now - 7200 + 60)
        # Force them in by bypassing the check
        store.posts[1] = posts[0]
        store.posts[2] = posts[1]
        store.original_posts_by_user[10] = deque([
            TinyPost(1, now - 7200),
            TinyPost(2, now - 1800),
        ])

        removed = store.trim_old_posts(now=now)
        assert removed == 1
        assert 1 not in store.posts

    def test_trim_nothing_when_all_fresh(self):
        store = PostStore(retention_seconds=3600)
        store.insert_posts(
            [LightPost(post_id=i, author_id=10, created_at=NOW - i * 10) for i in range(3)],
            now=NOW
        )
        removed = store.trim_old_posts(now=NOW)
        assert removed == 0


class TestScoreRecent:
    """Tests for the score_recent helper function."""

    def test_sorts_by_created_at_descending(self):
        posts = [
            LightPost(post_id=1, author_id=10, created_at=1000),
            LightPost(post_id=2, author_id=10, created_at=3000),
            LightPost(post_id=3, author_id=10, created_at=2000),
        ]
        result = score_recent(posts, max_results=10)
        assert [p.post_id for p in result] == [2, 3, 1]

    def test_truncates_to_max_results(self):
        posts = [LightPost(post_id=i, author_id=10, created_at=i) for i in range(20)]
        result = score_recent(posts, max_results=5)
        assert len(result) == 5

    def test_returns_top_k_most_recent(self):
        posts = [LightPost(post_id=i, author_id=10, created_at=i) for i in range(10)]
        result = score_recent(posts, max_results=3)
        assert result[0].created_at == 9
        assert result[1].created_at == 8
        assert result[2].created_at == 7

    def test_empty_input(self):
        assert score_recent([], max_results=5) == []

    def test_max_results_larger_than_input(self):
        posts = [LightPost(post_id=i, author_id=10, created_at=i) for i in range(3)]
        result = score_recent(posts, max_results=100)
        assert len(result) == 3

    def test_single_post(self):
        posts = [LightPost(post_id=1, author_id=10, created_at=500)]
        result = score_recent(posts, max_results=1)
        assert len(result) == 1
        assert result[0].post_id == 1

    def test_ties_in_created_at_are_stable(self):
        """Posts with the same timestamp should all be returned."""
        posts = [LightPost(post_id=i, author_id=10, created_at=1000) for i in range(5)]
        result = score_recent(posts, max_results=10)
        assert len(result) == 5


class TestAnalyzePostStatistics:
    """Tests for analyze_post_statistics (mirrors analyze_and_report_post_statistics)."""

    def test_empty_list(self):
        stats = analyze_post_statistics([])
        assert stats["count"] == 0
        assert stats["unique_authors"] == 0
        assert stats["reply_ratio"] == 0.0
        assert stats["min_created_at"] is None

    def test_single_post(self):
        posts = [LightPost(post_id=1, author_id=10, created_at=1000)]
        stats = analyze_post_statistics(posts)
        assert stats["count"] == 1
        assert stats["unique_authors"] == 1
        assert stats["reply_ratio"] == 0.0
        assert stats["time_range_seconds"] == 0

    def test_reply_ratio_all_replies(self):
        posts = [
            LightPost(post_id=i, author_id=10, created_at=1000 + i,
                      in_reply_to_tweet_id=i - 1)
            for i in range(1, 5)
        ]
        stats = analyze_post_statistics(posts)
        assert stats["reply_ratio"] == pytest.approx(1.0)

    def test_reply_ratio_mixed(self):
        posts = [
            LightPost(post_id=1, author_id=10, created_at=1000),                          # not reply
            LightPost(post_id=2, author_id=10, created_at=1001, in_reply_to_tweet_id=1),  # reply
            LightPost(post_id=3, author_id=10, created_at=1002),                          # not reply
            LightPost(post_id=4, author_id=10, created_at=1003, in_reply_to_tweet_id=3),  # reply
        ]
        stats = analyze_post_statistics(posts)
        assert stats["reply_ratio"] == pytest.approx(0.5)

    def test_unique_authors_counted_correctly(self):
        posts = [
            LightPost(post_id=1, author_id=10, created_at=1000),
            LightPost(post_id=2, author_id=10, created_at=1001),
            LightPost(post_id=3, author_id=20, created_at=1002),
        ]
        stats = analyze_post_statistics(posts)
        assert stats["unique_authors"] == 2

    def test_time_range_seconds(self):
        posts = [
            LightPost(post_id=1, author_id=10, created_at=1000),
            LightPost(post_id=2, author_id=20, created_at=2000),
            LightPost(post_id=3, author_id=30, created_at=1500),
        ]
        stats = analyze_post_statistics(posts)
        assert stats["min_created_at"] == 1000
        assert stats["max_created_at"] == 2000
        assert stats["time_range_seconds"] == 1000

    def test_freshness_uses_created_at(self):
        """Verify min/max timestamps are from the posts."""
        posts = [
            LightPost(post_id=1, author_id=1, created_at=500),
            LightPost(post_id=2, author_id=2, created_at=900),
        ]
        stats = analyze_post_statistics(posts)
        assert stats["min_created_at"] == 500
        assert stats["max_created_at"] == 900


class TestConcurrencyGuard:
    """Tests for the semaphore-based concurrency guard in Thunder.

    The Rust service rejects requests with RESOURCE_EXHAUSTED when all
    semaphore permits are taken.  We test the Python equivalent.
    """

    def test_semaphore_allows_up_to_capacity(self):
        """Acquiring up to capacity succeeds."""
        import threading

        capacity = 3
        semaphore = threading.Semaphore(capacity)
        acquired = []
        for _ in range(capacity):
            assert semaphore.acquire(blocking=False)
            acquired.append(True)
        assert len(acquired) == capacity
        # Return permits
        for _ in acquired:
            semaphore.release()

    def test_semaphore_rejects_over_capacity(self):
        """The (capacity+1)-th acquire fails immediately."""
        import threading

        capacity = 2
        semaphore = threading.Semaphore(capacity)
        for _ in range(capacity):
            semaphore.acquire(blocking=False)
        # Next acquire should fail
        assert not semaphore.acquire(blocking=False)

    def test_semaphore_releases_permit_on_completion(self):
        """After release, the slot is available again."""
        import threading

        semaphore = threading.Semaphore(1)
        assert semaphore.acquire(blocking=False)
        semaphore.release()
        assert semaphore.acquire(blocking=False)


class TestVideoRetrieval:
    """Tests for Thunder's video-specific retrieval path."""

    def test_only_video_posts_returned(self):
        store = PostStore(retention_seconds=3600)
        posts = [
            LightPost(post_id=1, author_id=10, created_at=NOW, has_video=True),
            LightPost(post_id=2, author_id=10, created_at=NOW - 60, has_video=False),
            LightPost(post_id=3, author_id=20, created_at=NOW - 120, has_video=True),
        ]
        store.insert_posts(posts, now=NOW)

        results = store.get_videos_by_users([10, 20])
        assert all(p.has_video for p in results)
        assert {p.post_id for p in results} == {1, 3}

    def test_no_videos_returns_empty(self):
        store = PostStore(retention_seconds=3600)
        store.insert_posts(
            [LightPost(post_id=i, author_id=10, created_at=NOW - i) for i in range(5)],
            now=NOW
        )
        assert len(store.get_videos_by_users([10])) == 0

    def test_video_excluded_by_exclude_set(self):
        store = PostStore(retention_seconds=3600)
        store.insert_posts(
            [LightPost(post_id=1, author_id=10, created_at=NOW, has_video=True)],
            now=NOW
        )
        assert len(store.get_videos_by_users([10], exclude_tweet_ids={1})) == 0


class TestInNetworkRetrieval:
    """Integration-style tests for the full in-network retrieval flow."""

    def test_retrieval_across_multiple_following_users(self):
        store = PostStore(retention_seconds=3600)
        following = [101, 102, 103]
        for uid in following:
            for j in range(3):
                store.insert_posts(
                    [LightPost(post_id=uid * 10 + j, author_id=uid,
                               created_at=NOW - j * 60)],
                    now=NOW
                )

        results = store.get_all_posts_by_users(following)
        assert len(results) == 9
        assert len({p.author_id for p in results}) == 3

    def test_score_recent_selects_newest_across_authors(self):
        posts = [
            LightPost(post_id=1, author_id=10, created_at=NOW - 600),
            LightPost(post_id=2, author_id=20, created_at=NOW - 60),
            LightPost(post_id=3, author_id=10, created_at=NOW - 300),
            LightPost(post_id=4, author_id=30, created_at=NOW - 10),
        ]
        result = score_recent(posts, max_results=2)
        assert result[0].post_id == 4  # most recent
        assert result[1].post_id == 2

    def test_unknown_user_returns_empty(self):
        store = PostStore(retention_seconds=3600)
        results = store.get_all_posts_by_users([9999])
        assert results == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
