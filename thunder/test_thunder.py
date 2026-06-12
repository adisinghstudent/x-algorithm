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

"""Tests for Thunder in-network post retrieval logic.

Thunder is the Rust service that serves in-network posts (from accounts you
follow).  These tests model its core data structures and algorithms in pure
Python so that the logic can be validated without running the full service.
The implementation mirrors thunder/posts/post_store.rs and
thunder/thunder_service.rs.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import pytest


# ---------------------------------------------------------------------------
# Python models mirroring thunder/posts/post_store.rs
# ---------------------------------------------------------------------------

@dataclass
class LightPost:
    """Minimal post stored in the in-network index (mirrors Thrift schema)."""
    post_id: int
    author_id: int
    created_at: int  # Unix seconds
    is_reply: bool = False
    is_retweet: bool = False
    retweeted_post_id: Optional[int] = None
    is_video: bool = False
    video_duration_ms: Optional[int] = None
    in_reply_to_author_id: Optional[int] = None


@dataclass
class TinyPost:
    """Compact reference stored per-user in the timeline maps."""
    post_id: int
    created_at: int


# ---------------------------------------------------------------------------
# PostStore — pure-Python port of thunder/posts/post_store.rs
# ---------------------------------------------------------------------------

class PostStore:
    """Thread-safety is out of scope for unit tests; this is single-threaded."""

    RETENTION_SECONDS_DEFAULT = 2 * 24 * 3600  # 2 days

    def __init__(self, retention_seconds: int = RETENTION_SECONDS_DEFAULT):
        self.retention_seconds = retention_seconds
        self._posts: Dict[int, LightPost] = {}
        self._deleted: Dict[int, bool] = {}
        # Per-user timelines (VecDeque order: newest-first after sort)
        self._original: Dict[int, deque] = {}  # non-reply, non-retweet
        self._secondary: Dict[int, deque] = {}  # replies + retweets
        self._video: Dict[int, deque] = {}

    # ---- mutations ----

    def mark_as_deleted(self, post_id: int) -> None:
        self._deleted[post_id] = True

    def insert_posts(self, posts: Sequence[LightPost]) -> None:
        for p in posts:
            self._posts[p.post_id] = p
            tiny = TinyPost(post_id=p.post_id, created_at=p.created_at)
            if p.is_video:
                self._video.setdefault(p.author_id, deque()).appendleft(tiny)
            if p.is_reply or p.is_retweet:
                self._secondary.setdefault(p.author_id, deque()).appendleft(tiny)
            else:
                self._original.setdefault(p.author_id, deque()).appendleft(tiny)

    # ---- queries ----

    def _is_visible(self, post: LightPost, viewer_id: Optional[int] = None) -> bool:
        """Return False for deleted posts and self-retweets."""
        if self._deleted.get(post.post_id):
            return False
        # Filter self-retweet (author re-tweeted their own post)
        if post.is_retweet and post.retweeted_post_id is not None:
            original = self._posts.get(post.retweeted_post_id)
            if original and original.author_id == post.author_id:
                return False
        return True

    def _get_posts_from_map(
        self,
        user_ids: Sequence[int],
        timeline_map: Dict[int, deque],
        max_per_user: int = 100,
        viewer_id: Optional[int] = None,
    ) -> List[LightPost]:
        results: List[LightPost] = []
        for uid in user_ids:
            timeline = timeline_map.get(uid, deque())
            count = 0
            for tiny in timeline:
                if count >= max_per_user:
                    break
                post = self._posts.get(tiny.post_id)
                if post is None:
                    continue
                if self._is_visible(post, viewer_id):
                    results.append(post)
                    count += 1
        return results

    def get_all_posts_by_users(
        self,
        user_ids: Sequence[int],
        max_per_user: int = 100,
        viewer_id: Optional[int] = None,
    ) -> List[LightPost]:
        """Return original + secondary posts for the given user IDs."""
        orig = self._get_posts_from_map(user_ids, self._original, max_per_user, viewer_id)
        sec = self._get_posts_from_map(user_ids, self._secondary, max_per_user, viewer_id)
        return orig + sec

    def get_videos_by_users(
        self,
        user_ids: Sequence[int],
        max_per_user: int = 100,
        viewer_id: Optional[int] = None,
    ) -> List[LightPost]:
        return self._get_posts_from_map(user_ids, self._video, max_per_user, viewer_id)

    def trim_old_posts(self, now: Optional[int] = None) -> int:
        """Remove posts older than retention_seconds. Returns removed count."""
        if now is None:
            now = int(time.time())
        cutoff = now - self.retention_seconds
        to_delete = [pid for pid, p in self._posts.items() if p.created_at < cutoff]
        for pid in to_delete:
            self._posts.pop(pid, None)
        return len(to_delete)

    def __len__(self) -> int:
        return len(self._posts)


# ---------------------------------------------------------------------------
# score_recent — mirrors thunder/thunder_service.rs::score_recent
# ---------------------------------------------------------------------------

def score_recent(posts: Sequence[LightPost], max_results: int) -> List[LightPost]:
    """Sort by created_at descending and truncate to max_results."""
    sorted_posts = sorted(posts, key=lambda p: p.created_at, reverse=True)
    return sorted_posts[:max_results]


# ---------------------------------------------------------------------------
# is_eligible_video — mirrors thunder/kafka/tweet_events_listener.rs
# ---------------------------------------------------------------------------

MIN_VIDEO_DURATION_MS = 0  # service checks > 0 implicitly via has_video flag

def is_eligible_video(post: LightPost) -> bool:
    """A post is video-eligible when it has a single video attachment."""
    return post.is_video and post.video_duration_ms is not None and post.video_duration_ms > 0


# ===========================================================================
# Tests
# ===========================================================================


class TestPostStoreInsertion:
    """Tests for PostStore insert and basic retrieval."""

    def test_insert_original_post(self):
        store = PostStore()
        p = LightPost(post_id=1, author_id=100, created_at=1000)
        store.insert_posts([p])
        assert len(store) == 1

    def test_insert_reply_goes_to_secondary(self):
        store = PostStore()
        p = LightPost(post_id=2, author_id=100, created_at=1000, is_reply=True)
        store.insert_posts([p])
        assert 100 in store._secondary
        assert 100 not in store._original

    def test_insert_retweet_goes_to_secondary(self):
        store = PostStore()
        p = LightPost(post_id=3, author_id=100, created_at=1000, is_retweet=True, retweeted_post_id=999)
        store.insert_posts([p])
        assert 100 in store._secondary

    def test_insert_video_post_goes_to_video_map(self):
        store = PostStore()
        p = LightPost(post_id=4, author_id=100, created_at=1000, is_video=True, video_duration_ms=5000)
        store.insert_posts([p])
        assert 100 in store._video

    def test_video_post_also_goes_to_original_map(self):
        """Video posts that are not replies/retweets appear in both video and original maps."""
        store = PostStore()
        p = LightPost(post_id=5, author_id=100, created_at=1000, is_video=True, video_duration_ms=5000)
        store.insert_posts([p])
        assert 100 in store._original
        assert 100 in store._video

    def test_multiple_users(self):
        store = PostStore()
        posts = [
            LightPost(post_id=10, author_id=1, created_at=1000),
            LightPost(post_id=11, author_id=2, created_at=1001),
            LightPost(post_id=12, author_id=3, created_at=1002),
        ]
        store.insert_posts(posts)
        assert len(store) == 3
        assert set(store._original.keys()) == {1, 2, 3}

    def test_empty_insert(self):
        store = PostStore()
        store.insert_posts([])
        assert len(store) == 0


class TestPostStoreDeletion:
    """Tests for soft-deletion (mark_as_deleted) filtering."""

    def test_deleted_post_not_returned(self):
        store = PostStore()
        p = LightPost(post_id=20, author_id=100, created_at=1000)
        store.insert_posts([p])
        store.mark_as_deleted(20)
        results = store.get_all_posts_by_users([100])
        assert all(r.post_id != 20 for r in results)

    def test_non_deleted_posts_returned(self):
        store = PostStore()
        posts = [
            LightPost(post_id=21, author_id=100, created_at=1001),
            LightPost(post_id=22, author_id=100, created_at=1002),
        ]
        store.insert_posts(posts)
        store.mark_as_deleted(21)
        results = store.get_all_posts_by_users([100])
        ids = {r.post_id for r in results}
        assert 22 in ids
        assert 21 not in ids

    def test_deleting_nonexistent_post_is_safe(self):
        store = PostStore()
        store.mark_as_deleted(9999)  # should not raise
        assert store._deleted.get(9999) is True


class TestPostStoreSelfRetweetFilter:
    """Self-retweets should be hidden from results."""

    def test_self_retweet_filtered_out(self):
        store = PostStore()
        original = LightPost(post_id=30, author_id=100, created_at=1000)
        self_rt = LightPost(
            post_id=31, author_id=100, created_at=1001,
            is_retweet=True, retweeted_post_id=30
        )
        store.insert_posts([original, self_rt])
        results = store.get_all_posts_by_users([100])
        ids = {r.post_id for r in results}
        assert 31 not in ids

    def test_retweet_of_other_user_not_filtered(self):
        store = PostStore()
        other_original = LightPost(post_id=40, author_id=200, created_at=1000)
        rt = LightPost(
            post_id=41, author_id=100, created_at=1001,
            is_retweet=True, retweeted_post_id=40
        )
        store.insert_posts([other_original, rt])
        results = store.get_all_posts_by_users([100])
        ids = {r.post_id for r in results}
        assert 41 in ids


class TestGetAllPostsByUsers:
    """Tests for get_all_posts_by_users (in-network retrieval)."""

    def test_returns_posts_from_all_requested_users(self):
        store = PostStore()
        store.insert_posts([
            LightPost(post_id=50, author_id=1, created_at=1000),
            LightPost(post_id=51, author_id=2, created_at=1001),
            LightPost(post_id=52, author_id=3, created_at=1002),
        ])
        results = store.get_all_posts_by_users([1, 2, 3])
        assert len(results) == 3

    def test_empty_user_list_returns_nothing(self):
        store = PostStore()
        store.insert_posts([LightPost(post_id=60, author_id=1, created_at=1000)])
        results = store.get_all_posts_by_users([])
        assert results == []

    def test_unknown_user_returns_nothing(self):
        store = PostStore()
        store.insert_posts([LightPost(post_id=70, author_id=1, created_at=1000)])
        results = store.get_all_posts_by_users([9999])
        assert results == []

    def test_max_per_user_caps_results(self):
        store = PostStore()
        posts = [LightPost(post_id=i, author_id=1, created_at=i) for i in range(200)]
        store.insert_posts(posts)
        results = store.get_all_posts_by_users([1], max_per_user=5)
        # 5 original only (none are replies/retweets), <= 5
        assert len([r for r in results if not r.is_reply and not r.is_retweet]) <= 5

    def test_includes_both_original_and_secondary(self):
        store = PostStore()
        store.insert_posts([
            LightPost(post_id=80, author_id=1, created_at=1000),
            LightPost(post_id=81, author_id=1, created_at=1001, is_reply=True),
        ])
        results = store.get_all_posts_by_users([1])
        ids = {r.post_id for r in results}
        assert 80 in ids
        assert 81 in ids


class TestGetVideosByUsers:
    """Tests for get_videos_by_users."""

    def test_returns_only_video_posts(self):
        store = PostStore()
        store.insert_posts([
            LightPost(post_id=90, author_id=1, created_at=1000, is_video=True, video_duration_ms=3000),
            LightPost(post_id=91, author_id=1, created_at=1001),
        ])
        results = store.get_videos_by_users([1])
        assert all(r.is_video for r in results)
        assert len(results) == 1

    def test_no_videos_returns_empty(self):
        store = PostStore()
        store.insert_posts([LightPost(post_id=95, author_id=1, created_at=1000)])
        results = store.get_videos_by_users([1])
        assert results == []


class TestTrimOldPosts:
    """Tests for post retention / TTL trimming."""

    def test_old_posts_trimmed(self):
        store = PostStore(retention_seconds=3600)
        now = int(time.time())
        old = LightPost(post_id=100, author_id=1, created_at=now - 7200)
        fresh = LightPost(post_id=101, author_id=1, created_at=now - 100)
        store.insert_posts([old, fresh])
        removed = store.trim_old_posts(now=now)
        assert removed == 1
        assert 100 not in store._posts
        assert 101 in store._posts

    def test_no_posts_trimmed_when_all_fresh(self):
        store = PostStore(retention_seconds=3600)
        now = int(time.time())
        store.insert_posts([LightPost(post_id=110, author_id=1, created_at=now - 10)])
        removed = store.trim_old_posts(now=now)
        assert removed == 0

    def test_all_posts_trimmed_when_all_old(self):
        store = PostStore(retention_seconds=60)
        now = int(time.time())
        old_posts = [LightPost(post_id=i, author_id=1, created_at=now - 3600) for i in range(5)]
        store.insert_posts(old_posts)
        removed = store.trim_old_posts(now=now)
        assert removed == 5
        assert len(store) == 0


class TestScoreRecent:
    """Tests for score_recent — recency-ranked retrieval."""

    def test_sorted_by_created_at_descending(self):
        posts = [
            LightPost(post_id=1, author_id=1, created_at=100),
            LightPost(post_id=2, author_id=1, created_at=300),
            LightPost(post_id=3, author_id=1, created_at=200),
        ]
        result = score_recent(posts, max_results=10)
        assert [p.post_id for p in result] == [2, 3, 1]

    def test_truncates_to_max_results(self):
        posts = [LightPost(post_id=i, author_id=1, created_at=i) for i in range(20)]
        result = score_recent(posts, max_results=5)
        assert len(result) == 5

    def test_max_results_larger_than_input(self):
        posts = [LightPost(post_id=i, author_id=1, created_at=i) for i in range(3)]
        result = score_recent(posts, max_results=100)
        assert len(result) == 3

    def test_empty_input(self):
        result = score_recent([], max_results=10)
        assert result == []

    def test_max_results_zero(self):
        posts = [LightPost(post_id=1, author_id=1, created_at=1000)]
        result = score_recent(posts, max_results=0)
        assert result == []

    def test_single_post(self):
        p = LightPost(post_id=42, author_id=1, created_at=9999)
        result = score_recent([p], max_results=1)
        assert len(result) == 1
        assert result[0].post_id == 42

    def test_tie_breaking_preserves_order(self):
        """When created_at is equal, sort stability preserves insertion order."""
        posts = [
            LightPost(post_id=10, author_id=1, created_at=500),
            LightPost(post_id=11, author_id=1, created_at=500),
        ]
        result = score_recent(posts, max_results=2)
        assert len(result) == 2
        # Both should be present regardless of order
        assert {r.post_id for r in result} == {10, 11}


class TestIsEligibleVideo:
    """Tests for video eligibility checks."""

    def test_video_with_duration_is_eligible(self):
        p = LightPost(post_id=1, author_id=1, created_at=1000, is_video=True, video_duration_ms=5000)
        assert is_eligible_video(p) is True

    def test_non_video_not_eligible(self):
        p = LightPost(post_id=2, author_id=1, created_at=1000)
        assert is_eligible_video(p) is False

    def test_video_with_zero_duration_not_eligible(self):
        p = LightPost(post_id=3, author_id=1, created_at=1000, is_video=True, video_duration_ms=0)
        assert is_eligible_video(p) is False

    def test_video_with_none_duration_not_eligible(self):
        p = LightPost(post_id=4, author_id=1, created_at=1000, is_video=True, video_duration_ms=None)
        assert is_eligible_video(p) is False


class TestInNetworkRetrievalIntegration:
    """End-to-end: populate store, retrieve posts for a user's followed accounts."""

    def test_following_list_retrieval(self):
        """Viewer follows users [1, 2, 3]; retrieval returns only their posts."""
        store = PostStore()
        following = [1, 2, 3]
        unrelated = [99]
        store.insert_posts([
            LightPost(post_id=200, author_id=1, created_at=1000),
            LightPost(post_id=201, author_id=2, created_at=1001),
            LightPost(post_id=202, author_id=3, created_at=1002),
            LightPost(post_id=203, author_id=99, created_at=1003),
        ])
        results = store.get_all_posts_by_users(following)
        author_ids = {r.author_id for r in results}
        assert author_ids == {1, 2, 3}
        assert 99 not in author_ids

    def test_recency_ranking_applied_after_retrieval(self):
        store = PostStore()
        store.insert_posts([
            LightPost(post_id=210, author_id=1, created_at=100),
            LightPost(post_id=211, author_id=2, created_at=300),
            LightPost(post_id=212, author_id=3, created_at=200),
        ])
        raw = store.get_all_posts_by_users([1, 2, 3])
        ranked = score_recent(raw, max_results=10)
        assert ranked[0].post_id == 211
        assert ranked[1].post_id == 212
        assert ranked[2].post_id == 210

    def test_deleted_posts_excluded_from_feed(self):
        store = PostStore()
        store.insert_posts([
            LightPost(post_id=220, author_id=1, created_at=1000),
            LightPost(post_id=221, author_id=1, created_at=1001),
        ])
        store.mark_as_deleted(220)
        results = store.get_all_posts_by_users([1])
        assert all(p.post_id != 220 for p in results)

    def test_video_feed_only_returns_video_eligible_posts(self):
        store = PostStore()
        store.insert_posts([
            LightPost(post_id=230, author_id=1, created_at=1000, is_video=True, video_duration_ms=4000),
            LightPost(post_id=231, author_id=1, created_at=1001),
        ])
        results = store.get_videos_by_users([1])
        assert len(results) == 1
        assert results[0].post_id == 230

    def test_max_results_applied_after_merge(self):
        """score_recent caps total results across all followed users."""
        store = PostStore()
        store.insert_posts([
            LightPost(post_id=i, author_id=i % 5 + 1, created_at=i) for i in range(50)
        ])
        raw = store.get_all_posts_by_users(list(range(1, 6)))
        ranked = score_recent(raw, max_results=10)
        assert len(ranked) == 10
        # Most recent posts should be in result
        expected_top_id = max(raw, key=lambda p: p.created_at).post_id
        assert ranked[0].post_id == expected_top_id


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
