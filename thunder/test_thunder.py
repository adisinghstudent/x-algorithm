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
Tests for Thunder in-network post retrieval logic.

Thunder is the Rust service that maintains an in-memory store of recent posts
from followed users and serves them to the ranking pipeline.  These tests model
the core algorithmic behaviour — post-store ingestion, retention trimming,
retrieval filtering, and recency ranking — as pure Python so they can be run
without a running gRPC server.

The logic here mirrors ``thunder/src/posts/post_store.rs`` and
``thunder/src/thunder_service.rs``.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Set

import pytest


# ---------------------------------------------------------------------------
# Minimal Python models that mirror the Rust structs
# ---------------------------------------------------------------------------


@dataclass
class LightPost:
    """Mirror of ``thunder/src/posts/post_store.rs::LightPost``."""

    post_id: int
    author_id: int
    created_at: int  # Unix seconds
    is_reply: bool = False
    is_video: bool = False
    text: str = ""


@dataclass
class TinyPost:
    """Lightweight index entry stored per user — mirrors ``TinyPost`` in Rust."""

    post_id: int
    created_at: int


@dataclass
class TweetDeleteEvent:
    """Mirror of the Rust delete-event struct."""

    post_id: int


# ---------------------------------------------------------------------------
# Python re-implementation of PostStore core logic
# ---------------------------------------------------------------------------


class PostStore:
    """Python model of ``thunder/src/posts/post_store.rs::PostStore``.

    Only the logic exercised by the tests is implemented.  Concurrency
    primitives (DashMap, Mutex) are omitted because these tests are
    single-threaded.
    """

    def __init__(self, retention_seconds: int = 48 * 3600, request_timeout_ms: int = 500):
        self.retention_seconds = retention_seconds
        self.request_timeout_ms = request_timeout_ms

        # Full post data keyed by post_id
        self.posts: dict[int, LightPost] = {}
        # Per-user timelines (deques of TinyPost, newest-first)
        self.original_posts_by_user: dict[int, deque] = {}
        self.video_posts_by_user: dict[int, deque] = {}
        # Soft-deleted post ids
        self.deleted_posts: set[int] = set()

    def insert_posts(self, posts: List[LightPost]) -> None:
        """Ingest new posts, mirroring ``PostStore::insert_posts``."""
        for post in posts:
            self.posts[post.post_id] = post
            timeline = (
                self.video_posts_by_user if post.is_video else self.original_posts_by_user
            )
            if post.author_id not in timeline:
                timeline[post.author_id] = deque()
            timeline[post.author_id].append(TinyPost(post.post_id, post.created_at))

    def mark_as_deleted(self, events: List[TweetDeleteEvent]) -> None:
        """Soft-delete posts, mirroring ``PostStore::mark_as_deleted``."""
        for event in events:
            self.deleted_posts.add(event.post_id)

    def trim_old_posts(self, now: Optional[int] = None) -> int:
        """Remove posts older than retention_seconds; returns count removed."""
        if now is None:
            now = int(time.time())
        cutoff = now - self.retention_seconds
        removed = 0
        stale_ids = [pid for pid, p in self.posts.items() if p.created_at < cutoff]
        for pid in stale_ids:
            del self.posts[pid]
            removed += 1
        # Also trim per-user timelines
        for timeline in (self.original_posts_by_user, self.video_posts_by_user):
            for user_id, dq in list(timeline.items()):
                before = len(dq)
                while dq and dq[0].created_at < cutoff:
                    dq.popleft()
                removed_from_dq = before - len(dq)
                # Note: trim_old_posts in Rust returns the count from the posts map,
                # not the per-user timelines.  We track the posts-map count only.
        return removed

    def get_all_posts_by_users(
        self,
        user_ids: List[int],
        exclude_post_ids: Set[int],
        start_time: int,
        request_user_id: int,
    ) -> List[LightPost]:
        """Return non-deleted, non-excluded posts from the given authors since start_time."""
        results: List[LightPost] = []
        for user_id in user_ids:
            for tiny in self.original_posts_by_user.get(user_id, []):
                if tiny.created_at < start_time:
                    continue
                if tiny.post_id in exclude_post_ids:
                    continue
                if tiny.post_id in self.deleted_posts:
                    continue
                post = self.posts.get(tiny.post_id)
                if post is not None:
                    results.append(post)
        return results

    def get_videos_by_users(
        self,
        user_ids: List[int],
        exclude_post_ids: Set[int],
        start_time: int,
    ) -> List[LightPost]:
        """Return video posts from the given authors since start_time."""
        results: List[LightPost] = []
        for user_id in user_ids:
            for tiny in self.video_posts_by_user.get(user_id, []):
                if tiny.created_at < start_time:
                    continue
                if tiny.post_id in exclude_post_ids:
                    continue
                if tiny.post_id in self.deleted_posts:
                    continue
                post = self.posts.get(tiny.post_id)
                if post is not None:
                    results.append(post)
        return results


# ---------------------------------------------------------------------------
# Python re-implementation of score_recent
# ---------------------------------------------------------------------------


def score_recent(posts: List[LightPost], max_results: int) -> List[LightPost]:
    """Mirror of ``thunder/src/thunder_service.rs::score_recent``.

    Sorts posts by ``created_at`` descending and truncates to ``max_results``.
    """
    return sorted(posts, key=lambda p: p.created_at, reverse=True)[:max_results]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPostStoreIngestion:
    """Tests for PostStore insert and basic retrieval."""

    def test_insert_single_post_is_retrievable(self):
        """A post inserted into the store can be retrieved by its author."""
        store = PostStore()
        post = LightPost(post_id=1, author_id=100, created_at=1_000_000)
        store.insert_posts([post])

        results = store.get_all_posts_by_users(
            user_ids=[100], exclude_post_ids=set(), start_time=0, request_user_id=999
        )
        assert len(results) == 1
        assert results[0].post_id == 1

    def test_insert_multiple_posts_for_same_author(self):
        """All posts from an author are returned when requested."""
        store = PostStore()
        posts = [
            LightPost(post_id=i, author_id=42, created_at=1_000_000 + i * 60)
            for i in range(5)
        ]
        store.insert_posts(posts)

        results = store.get_all_posts_by_users(
            user_ids=[42], exclude_post_ids=set(), start_time=0, request_user_id=999
        )
        assert len(results) == 5

    def test_posts_from_different_authors(self):
        """Posts are correctly partitioned per author."""
        store = PostStore()
        store.insert_posts([
            LightPost(post_id=1, author_id=10, created_at=1_000_000),
            LightPost(post_id=2, author_id=20, created_at=1_000_100),
            LightPost(post_id=3, author_id=10, created_at=1_000_200),
        ])

        results_10 = store.get_all_posts_by_users(
            user_ids=[10], exclude_post_ids=set(), start_time=0, request_user_id=999
        )
        assert {p.post_id for p in results_10} == {1, 3}

        results_20 = store.get_all_posts_by_users(
            user_ids=[20], exclude_post_ids=set(), start_time=0, request_user_id=999
        )
        assert {p.post_id for p in results_20} == {2}

    def test_unknown_author_returns_empty_list(self):
        """Requesting posts for an author not in the store returns []."""
        store = PostStore()
        results = store.get_all_posts_by_users(
            user_ids=[999], exclude_post_ids=set(), start_time=0, request_user_id=1
        )
        assert results == []

    def test_video_posts_stored_separately(self):
        """Video posts go into the video timeline and are excluded from the regular one."""
        store = PostStore()
        store.insert_posts([
            LightPost(post_id=1, author_id=5, created_at=1_000_000, is_video=False),
            LightPost(post_id=2, author_id=5, created_at=1_000_100, is_video=True),
        ])

        regular = store.get_all_posts_by_users(
            user_ids=[5], exclude_post_ids=set(), start_time=0, request_user_id=0
        )
        assert len(regular) == 1
        assert regular[0].post_id == 1

        videos = store.get_videos_by_users(
            user_ids=[5], exclude_post_ids=set(), start_time=0
        )
        assert len(videos) == 1
        assert videos[0].post_id == 2


class TestPostStoreFiltering:
    """Tests for exclusion, deletion, and start_time filters in PostStore."""

    def test_excluded_post_ids_are_not_returned(self):
        """Posts whose IDs are in the exclusion set are skipped."""
        store = PostStore()
        store.insert_posts([
            LightPost(post_id=1, author_id=7, created_at=1_000_000),
            LightPost(post_id=2, author_id=7, created_at=1_000_100),
            LightPost(post_id=3, author_id=7, created_at=1_000_200),
        ])

        results = store.get_all_posts_by_users(
            user_ids=[7], exclude_post_ids={2}, start_time=0, request_user_id=0
        )
        assert {p.post_id for p in results} == {1, 3}

    def test_deleted_posts_are_not_returned(self):
        """Soft-deleted posts are excluded from retrieval results."""
        store = PostStore()
        store.insert_posts([
            LightPost(post_id=10, author_id=8, created_at=1_000_000),
            LightPost(post_id=11, author_id=8, created_at=1_000_100),
        ])
        store.mark_as_deleted([TweetDeleteEvent(post_id=10)])

        results = store.get_all_posts_by_users(
            user_ids=[8], exclude_post_ids=set(), start_time=0, request_user_id=0
        )
        assert len(results) == 1
        assert results[0].post_id == 11

    def test_start_time_filter_excludes_old_posts(self):
        """Posts older than start_time are not returned."""
        store = PostStore()
        now = 1_000_000
        store.insert_posts([
            LightPost(post_id=1, author_id=3, created_at=now - 7200),  # 2 h ago
            LightPost(post_id=2, author_id=3, created_at=now - 3600),  # 1 h ago
            LightPost(post_id=3, author_id=3, created_at=now - 1800),  # 30 min ago
        ])

        results = store.get_all_posts_by_users(
            user_ids=[3],
            exclude_post_ids=set(),
            start_time=now - 4000,  # only keep posts from last ~66 min
            request_user_id=0,
        )
        assert {p.post_id for p in results} == {2, 3}

    def test_combined_filters(self):
        """Exclusion set and start_time filter are applied together."""
        store = PostStore()
        now = 2_000_000
        store.insert_posts([
            LightPost(post_id=1, author_id=9, created_at=now - 10000),  # old, excluded
            LightPost(post_id=2, author_id=9, created_at=now - 100),    # recent, excluded by id
            LightPost(post_id=3, author_id=9, created_at=now - 50),     # recent, keep
        ])

        results = store.get_all_posts_by_users(
            user_ids=[9],
            exclude_post_ids={2},
            start_time=now - 500,
            request_user_id=0,
        )
        assert len(results) == 1
        assert results[0].post_id == 3

    def test_empty_exclusion_set_returns_all(self):
        """An empty exclusion set does not filter any posts."""
        store = PostStore()
        store.insert_posts([
            LightPost(post_id=i, author_id=1, created_at=1_000_000 + i)
            for i in range(10)
        ])
        results = store.get_all_posts_by_users(
            user_ids=[1], exclude_post_ids=set(), start_time=0, request_user_id=0
        )
        assert len(results) == 10


class TestPostStoreRetention:
    """Tests for PostStore.trim_old_posts retention logic."""

    def test_trim_removes_stale_posts(self):
        """Posts older than retention_seconds are removed."""
        retention = 3600  # 1 hour
        store = PostStore(retention_seconds=retention)
        now = 1_000_000

        store.insert_posts([
            LightPost(post_id=1, author_id=1, created_at=now - 7200),  # 2 h: stale
            LightPost(post_id=2, author_id=1, created_at=now - 1800),  # 30 min: fresh
        ])

        removed = store.trim_old_posts(now=now)
        assert removed == 1
        assert 1 not in store.posts
        assert 2 in store.posts

    def test_trim_returns_zero_when_nothing_stale(self):
        """trim_old_posts returns 0 when all posts are within retention."""
        store = PostStore(retention_seconds=3600)
        now = 1_000_000
        store.insert_posts([
            LightPost(post_id=1, author_id=1, created_at=now - 100),
        ])
        assert store.trim_old_posts(now=now) == 0

    def test_trim_removes_all_when_all_stale(self):
        """All posts are removed when they all exceed the retention window."""
        store = PostStore(retention_seconds=60)
        now = 1_000_000
        store.insert_posts([
            LightPost(post_id=i, author_id=1, created_at=now - 3600)
            for i in range(5)
        ])
        removed = store.trim_old_posts(now=now)
        assert removed == 5
        assert len(store.posts) == 0

    def test_trimmed_posts_not_retrievable(self):
        """After trimming, stale posts are no longer returned by get_all_posts_by_users."""
        store = PostStore(retention_seconds=3600)
        now = 1_000_000
        store.insert_posts([
            LightPost(post_id=99, author_id=2, created_at=now - 7200),
        ])
        store.trim_old_posts(now=now)

        results = store.get_all_posts_by_users(
            user_ids=[2], exclude_post_ids=set(), start_time=0, request_user_id=0
        )
        assert results == []


class TestScoreRecent:
    """Tests for the score_recent recency-ranking function in ThunderService."""

    def test_posts_sorted_by_created_at_descending(self):
        """score_recent returns posts newest-first."""
        posts = [
            LightPost(post_id=1, author_id=1, created_at=1000),
            LightPost(post_id=2, author_id=1, created_at=3000),
            LightPost(post_id=3, author_id=1, created_at=2000),
        ]
        ranked = score_recent(posts, max_results=10)
        assert [p.post_id for p in ranked] == [2, 3, 1]

    def test_max_results_truncates_output(self):
        """score_recent truncates to max_results posts."""
        posts = [
            LightPost(post_id=i, author_id=1, created_at=i * 100)
            for i in range(20)
        ]
        ranked = score_recent(posts, max_results=5)
        assert len(ranked) == 5

    def test_max_results_larger_than_input_returns_all(self):
        """When max_results > len(posts), all posts are returned."""
        posts = [
            LightPost(post_id=i, author_id=1, created_at=i * 100)
            for i in range(3)
        ]
        ranked = score_recent(posts, max_results=100)
        assert len(ranked) == 3

    def test_top_n_are_newest(self):
        """The returned posts are the N most recent ones."""
        posts = [
            LightPost(post_id=i, author_id=1, created_at=i * 60)
            for i in range(10)
        ]
        ranked = score_recent(posts, max_results=3)
        timestamps = [p.created_at for p in ranked]
        # Should be the three largest timestamps in descending order
        assert timestamps == sorted(timestamps, reverse=True)
        assert timestamps[0] == 9 * 60

    def test_empty_input_returns_empty(self):
        """score_recent with no posts returns []."""
        assert score_recent([], max_results=10) == []

    def test_single_post_returns_that_post(self):
        """score_recent with one post returns a list containing that post."""
        post = LightPost(post_id=42, author_id=1, created_at=9999)
        result = score_recent([post], max_results=5)
        assert len(result) == 1
        assert result[0].post_id == 42

    def test_ties_in_created_at_preserved(self):
        """When posts share a timestamp, all are returned (order is stable)."""
        posts = [
            LightPost(post_id=i, author_id=1, created_at=1_000_000)
            for i in range(4)
        ]
        result = score_recent(posts, max_results=10)
        assert len(result) == 4


class TestInNetworkRetrieval:
    """End-to-end in-network retrieval: insert → filter → rank → top-K."""

    def test_full_retrieval_pipeline(self):
        """Simulate a complete Thunder retrieval call for a user with 3 followed accounts."""
        store = PostStore(retention_seconds=24 * 3600)
        now = 5_000_000
        followed = [101, 102, 103]

        # Insert 3 recent posts and 1 stale post
        store.insert_posts([
            LightPost(post_id=1001, author_id=101, created_at=now - 300),
            LightPost(post_id=1002, author_id=102, created_at=now - 600),
            LightPost(post_id=1003, author_id=103, created_at=now - 900),
            LightPost(post_id=1004, author_id=101, created_at=now - 100_000),  # stale
        ])

        # Delete one post
        store.mark_as_deleted([TweetDeleteEvent(post_id=1002)])

        posts = store.get_all_posts_by_users(
            user_ids=followed,
            exclude_post_ids=set(),
            start_time=now - 3600,
            request_user_id=0,
        )
        ranked = score_recent(posts, max_results=10)

        # Post 1002 deleted; post 1004 older than start_time; expect 1001 and 1003
        assert {p.post_id for p in ranked} == {1001, 1003}
        # Newer post first
        assert ranked[0].post_id == 1001

    def test_max_results_caps_retrieval(self):
        """ThunderService truncates results to max_results even with many candidates."""
        store = PostStore()
        now = 1_000_000
        store.insert_posts([
            LightPost(post_id=i, author_id=50, created_at=now - i * 10)
            for i in range(50)
        ])

        posts = store.get_all_posts_by_users(
            user_ids=[50], exclude_post_ids=set(), start_time=0, request_user_id=0
        )
        ranked = score_recent(posts, max_results=20)
        assert len(ranked) == 20

    def test_seen_posts_excluded_via_exclusion_set(self):
        """Posts already seen by the requesting user are excluded via exclude_post_ids."""
        store = PostStore()
        now = 2_000_000
        store.insert_posts([
            LightPost(post_id=i, author_id=11, created_at=now - i * 30)
            for i in range(6)
        ])

        seen = {0, 1, 2}  # already shown to user
        posts = store.get_all_posts_by_users(
            user_ids=[11],
            exclude_post_ids=seen,
            start_time=0,
            request_user_id=99,
        )
        assert all(p.post_id not in seen for p in posts)
        assert len(posts) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
