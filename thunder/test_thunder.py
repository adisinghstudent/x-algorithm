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
Pure-Python tests for Thunder's in-network retrieval layer.

Thunder is a Rust service with no Python bindings.  All data structures and
logic are re-implemented here as faithful Python ports of the Rust source so
the tests are self-contained and require only pytest.

Sources ported:
  thunder/posts/post_store.rs  – PostStore, TinyPost
  thunder/thunder_service.rs   – retrieval, capping, dedup semantics
  thunder/kafka/               – event routing concepts (insert / delete)
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set

import pytest


# ---------------------------------------------------------------------------
# Constants (mirroring thunder/config.rs defaults)
# ---------------------------------------------------------------------------

MAX_ORIGINAL_POSTS_PER_AUTHOR: int = 10
MAX_REPLY_POSTS_PER_AUTHOR: int = 10
MAX_VIDEO_POSTS_PER_AUTHOR: int = 10
MAX_TINY_POSTS_PER_USER_SCAN: int = 200
MAX_POSTS_TO_RETURN: int = 500
MAX_VIDEOS_TO_RETURN: int = 100
MAX_INPUT_LIST_SIZE: int = 1000
# Sentinel key used by PostStore when recording delete events for ordering
DELETE_EVENT_KEY: int = -1


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class LightPost:
    """Minimal post data stored in the Thunder in-network cache."""
    post_id: int
    author_id: int
    created_at: int  # Unix epoch seconds
    is_reply: bool = False
    is_retweet: bool = False
    has_video: bool = False
    source_post_id: Optional[int] = None


@dataclass(frozen=True)
class TinyPost:
    """Minimal post reference stored per-user timeline (ID + timestamp only)."""
    post_id: int
    created_at: int


@dataclass
class TweetDeleteEvent:
    post_id: int
    deleted_at: int  # Unix epoch seconds


# ---------------------------------------------------------------------------
# PostStore – pure-Python port of thunder/posts/post_store.rs
# ---------------------------------------------------------------------------

class PostStore:
    """
    Thread-safety is not tested here; the logic under test is the per-request
    retrieval and cap semantics, not lock ordering.
    """

    def __init__(self, retention_seconds: int = 86400) -> None:
        self._posts: Dict[int, LightPost] = {}
        self._original_posts_by_user: Dict[int, Deque[TinyPost]] = {}
        self._secondary_posts_by_user: Dict[int, Deque[TinyPost]] = {}
        self._video_posts_by_user: Dict[int, Deque[TinyPost]] = {}
        self._deleted_posts: Set[int] = set()
        self.retention_seconds = retention_seconds

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    def insert_posts(self, posts: List[LightPost]) -> None:
        """Filter by retention window, then insert via internal helper."""
        current_time = int(time.time())
        valid = [
            p for p in posts
            if p.created_at < current_time
            and (current_time - p.created_at) <= self.retention_seconds
        ]
        # Sort by created_at ascending (matches Rust sort_unstable_by_key)
        valid.sort(key=lambda p: p.created_at)
        self._insert_posts_internal(valid)

    def _insert_posts_internal(self, posts: List[LightPost]) -> None:
        for post in posts:
            if post.post_id in self._deleted_posts:
                continue
            if post.post_id in self._posts:
                # Already stored – skip (first-occurrence wins, matches HashSet.insert semantics)
                continue

            self._posts[post.post_id] = post
            tiny = TinyPost(post_id=post.post_id, created_at=post.created_at)

            is_original = not post.is_reply and not post.is_retweet
            if is_original:
                self._original_posts_by_user.setdefault(post.author_id, deque()).append(tiny)
            else:
                self._secondary_posts_by_user.setdefault(post.author_id, deque()).append(tiny)

            # Video eligibility: direct video or retweet of a non-reply video post
            video_eligible = post.has_video
            if (
                not video_eligible
                and post.is_retweet
                and post.source_post_id is not None
                and post.source_post_id in self._posts
            ):
                src = self._posts[post.source_post_id]
                video_eligible = not src.is_reply and src.has_video
            if post.is_reply:
                video_eligible = False

            if video_eligible:
                self._video_posts_by_user.setdefault(post.author_id, deque()).append(tiny)

    def mark_as_deleted(self, events: List[TweetDeleteEvent]) -> None:
        for event in events:
            self._posts.pop(event.post_id, None)
            self._deleted_posts.add(event.post_id)
            # Record deletion in sentinel timeline for ordering purposes
            self._original_posts_by_user.setdefault(DELETE_EVENT_KEY, deque()).append(
                TinyPost(post_id=event.post_id, created_at=event.deleted_at)
            )

    # ------------------------------------------------------------------
    # Read path
    # ------------------------------------------------------------------

    def get_posts_by_users(
        self,
        user_ids: List[int],
        exclude_post_ids: Optional[Set[int]] = None,
    ) -> List[LightPost]:
        """
        Retrieve in-network posts for a list of followed user IDs.
        Applies per-author caps matching Rust constants.
        Returns up to MAX_POSTS_TO_RETURN posts.
        """
        exclude = exclude_post_ids or set()
        results: List[LightPost] = []

        for uid in user_ids:
            orig_refs = list(self._original_posts_by_user.get(uid, deque()))
            sec_refs = list(self._secondary_posts_by_user.get(uid, deque()))

            # Apply per-author caps
            orig_refs = orig_refs[-MAX_ORIGINAL_POSTS_PER_AUTHOR:]
            sec_refs = sec_refs[-MAX_REPLY_POSTS_PER_AUTHOR:]

            for ref in orig_refs + sec_refs:
                if ref.post_id in exclude:
                    continue
                if ref.post_id in self._deleted_posts:
                    continue
                post = self._posts.get(ref.post_id)
                if post is not None:
                    results.append(post)

        # Global cap
        return results[:MAX_POSTS_TO_RETURN]

    def get_videos_by_users(
        self,
        user_ids: List[int],
        exclude_post_ids: Optional[Set[int]] = None,
    ) -> List[LightPost]:
        """Retrieve video posts for a list of user IDs, capped per author."""
        exclude = exclude_post_ids or set()
        results: List[LightPost] = []

        for uid in user_ids:
            refs = list(self._video_posts_by_user.get(uid, deque()))
            refs = refs[-MAX_VIDEO_POSTS_PER_AUTHOR:]
            for ref in refs:
                if ref.post_id in exclude:
                    continue
                if ref.post_id in self._deleted_posts:
                    continue
                post = self._posts.get(ref.post_id)
                if post is not None:
                    results.append(post)

        return results[:MAX_VIDEOS_TO_RETURN]

    def post_count(self) -> int:
        return len(self._posts)

    def user_count(self) -> int:
        users = set(self._original_posts_by_user) | set(self._secondary_posts_by_user)
        users.discard(DELETE_EVENT_KEY)
        return len(users)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _now() -> int:
    return int(time.time())


def _make_post(
    post_id: int,
    author_id: int,
    age_seconds: int = 60,
    is_reply: bool = False,
    is_retweet: bool = False,
    has_video: bool = False,
    source_post_id: Optional[int] = None,
) -> LightPost:
    return LightPost(
        post_id=post_id,
        author_id=author_id,
        created_at=_now() - age_seconds,
        is_reply=is_reply,
        is_retweet=is_retweet,
        has_video=has_video,
        source_post_id=source_post_id,
    )


# ---------------------------------------------------------------------------
# Tests: TinyPost
# ---------------------------------------------------------------------------

class TestTinyPost:
    """Tests for the TinyPost value type."""

    def test_construction(self):
        """TinyPost stores post_id and created_at exactly."""
        tp = TinyPost(post_id=42, created_at=1_000_000)
        assert tp.post_id == 42
        assert tp.created_at == 1_000_000

    def test_equality(self):
        """Two TinyPosts with the same fields are equal (frozen dataclass)."""
        a = TinyPost(post_id=1, created_at=100)
        b = TinyPost(post_id=1, created_at=100)
        assert a == b

    def test_inequality(self):
        """TinyPosts with different post_ids are not equal."""
        a = TinyPost(post_id=1, created_at=100)
        b = TinyPost(post_id=2, created_at=100)
        assert a != b

    def test_hashable(self):
        """TinyPost can be stored in a set (used for dedup in retrieval path)."""
        s = {TinyPost(1, 100), TinyPost(2, 200), TinyPost(1, 100)}
        assert len(s) == 2


# ---------------------------------------------------------------------------
# Tests: PostStore – insert semantics
# ---------------------------------------------------------------------------

class TestPostStoreInsert:
    """Tests for PostStore write path."""

    def test_insert_single_original_post(self):
        """An original (non-reply, non-retweet) post is stored and retrievable."""
        store = PostStore()
        post = _make_post(post_id=1, author_id=100)
        store.insert_posts([post])

        results = store.get_posts_by_users([100])
        assert len(results) == 1
        assert results[0].post_id == 1

    def test_insert_reply_goes_to_secondary_timeline(self):
        """A reply post is stored in the secondary timeline."""
        store = PostStore()
        post = _make_post(post_id=2, author_id=100, is_reply=True)
        store.insert_posts([post])

        results = store.get_posts_by_users([100])
        assert any(r.post_id == 2 for r in results)
        # Must NOT be in the original timeline
        assert 100 not in store._original_posts_by_user

    def test_insert_retweet_goes_to_secondary_timeline(self):
        """A retweet is categorised as secondary (not original)."""
        store = PostStore()
        post = _make_post(post_id=3, author_id=100, is_retweet=True)
        store.insert_posts([post])

        results = store.get_posts_by_users([100])
        assert any(r.post_id == 3 for r in results)
        assert 100 not in store._original_posts_by_user

    def test_duplicate_insert_is_ignored(self):
        """Inserting the same post_id twice keeps only the first occurrence."""
        store = PostStore()
        post_a = _make_post(post_id=10, author_id=100, age_seconds=60)
        post_b = _make_post(post_id=10, author_id=200, age_seconds=30)  # same ID, different author
        store.insert_posts([post_a, post_b])

        assert store.post_count() == 1
        stored = store._posts[10]
        # First occurrence wins – author_id must be 100
        assert stored.author_id == 100

    def test_future_post_is_rejected(self):
        """A post with created_at in the future is not stored."""
        store = PostStore()
        post = LightPost(
            post_id=99,
            author_id=100,
            created_at=_now() + 3600,  # 1 hour in the future
        )
        store.insert_posts([post])
        assert store.post_count() == 0

    def test_expired_post_is_rejected(self):
        """A post older than retention_seconds is not stored."""
        store = PostStore(retention_seconds=3600)
        post = _make_post(post_id=50, author_id=100, age_seconds=7200)  # 2 hours old
        store.insert_posts([post])
        assert store.post_count() == 0

    def test_retention_boundary_included(self):
        """A post exactly at the retention boundary is accepted (age < retention)."""
        store = PostStore(retention_seconds=3600)
        post = _make_post(post_id=51, author_id=100, age_seconds=3599)
        store.insert_posts([post])
        assert store.post_count() == 1

    def test_multiple_users_stored_independently(self):
        """Posts from different authors are stored independently."""
        store = PostStore()
        store.insert_posts([
            _make_post(1, author_id=1),
            _make_post(2, author_id=2),
            _make_post(3, author_id=2),
        ])
        assert len(store.get_posts_by_users([1])) == 1
        assert len(store.get_posts_by_users([2])) == 2


# ---------------------------------------------------------------------------
# Tests: PostStore – delete semantics
# ---------------------------------------------------------------------------

class TestPostStoreDelete:
    """Tests for the mark_as_deleted write path."""

    def test_deleted_post_removed_from_store(self):
        """Deleting a post removes it from the posts map."""
        store = PostStore()
        post = _make_post(post_id=1, author_id=100)
        store.insert_posts([post])
        assert store.post_count() == 1

        store.mark_as_deleted([TweetDeleteEvent(post_id=1, deleted_at=_now())])
        assert store.post_count() == 0

    def test_deleted_post_not_returned_on_retrieval(self):
        """A deleted post is not returned by get_posts_by_users."""
        store = PostStore()
        store.insert_posts([_make_post(1, 100), _make_post(2, 100)])
        store.mark_as_deleted([TweetDeleteEvent(post_id=1, deleted_at=_now())])

        results = store.get_posts_by_users([100])
        post_ids = [r.post_id for r in results]
        assert 1 not in post_ids
        assert 2 in post_ids

    def test_delete_before_insert_is_handled(self):
        """
        If a delete event arrives before the create event, the post must
        never appear in retrieval results (deleted_posts set is checked on insert).
        """
        store = PostStore()
        store.mark_as_deleted([TweetDeleteEvent(post_id=42, deleted_at=_now())])
        store.insert_posts([_make_post(42, author_id=100)])

        assert store.post_count() == 0
        assert store.get_posts_by_users([100]) == []

    def test_delete_event_recorded_in_sentinel_timeline(self):
        """Delete events are recorded under the DELETE_EVENT_KEY sentinel."""
        store = PostStore()
        store.mark_as_deleted([TweetDeleteEvent(post_id=7, deleted_at=_now())])
        sentinel_timeline = store._original_posts_by_user.get(DELETE_EVENT_KEY, deque())
        assert any(tp.post_id == 7 for tp in sentinel_timeline)


# ---------------------------------------------------------------------------
# Tests: PostStore – retrieval with exclude list
# ---------------------------------------------------------------------------

class TestPostStoreRetrieval:
    """Tests for the get_posts_by_users read path."""

    def test_exclude_post_ids_respected(self):
        """Posts in the exclude set are filtered out of retrieval results."""
        store = PostStore()
        store.insert_posts([_make_post(1, 100), _make_post(2, 100)])

        results = store.get_posts_by_users([100], exclude_post_ids={1})
        post_ids = [r.post_id for r in results]
        assert 1 not in post_ids
        assert 2 in post_ids

    def test_unknown_user_returns_empty(self):
        """Requesting posts for a user with no entries returns an empty list."""
        store = PostStore()
        store.insert_posts([_make_post(1, 100)])
        assert store.get_posts_by_users([999]) == []

    def test_empty_user_list_returns_empty(self):
        """Empty user_ids argument yields empty result."""
        store = PostStore()
        store.insert_posts([_make_post(1, 100)])
        assert store.get_posts_by_users([]) == []

    def test_per_author_original_cap(self):
        """At most MAX_ORIGINAL_POSTS_PER_AUTHOR original posts are returned per author."""
        store = PostStore()
        posts = [_make_post(i, author_id=100, age_seconds=i) for i in range(1, 25)]
        store.insert_posts(posts)

        results = store.get_posts_by_users([100])
        author_posts = [r for r in results if r.author_id == 100 and not r.is_reply and not r.is_retweet]
        assert len(author_posts) <= MAX_ORIGINAL_POSTS_PER_AUTHOR

    def test_per_author_reply_cap(self):
        """At most MAX_REPLY_POSTS_PER_AUTHOR reply/retweet posts are returned per author."""
        store = PostStore()
        posts = [_make_post(i, author_id=100, age_seconds=i, is_reply=True) for i in range(1, 25)]
        store.insert_posts(posts)

        results = store.get_posts_by_users([100])
        assert len(results) <= MAX_REPLY_POSTS_PER_AUTHOR

    def test_global_result_cap(self):
        """Total results are capped at MAX_POSTS_TO_RETURN across all users."""
        store = PostStore()
        posts = []
        # 20 users × 30 posts each = 600 posts, above the 500 cap
        for uid in range(20):
            for pid in range(30):
                posts.append(_make_post(uid * 100 + pid, author_id=uid, age_seconds=pid + 1))
        store.insert_posts(posts)

        user_ids = list(range(20))
        results = store.get_posts_by_users(user_ids)
        assert len(results) <= MAX_POSTS_TO_RETURN

    def test_multi_user_retrieval_returns_all_users(self):
        """Posts from multiple followed users are all included in results."""
        store = PostStore()
        store.insert_posts([
            _make_post(1, 10),
            _make_post(2, 20),
            _make_post(3, 30),
        ])
        results = store.get_posts_by_users([10, 20, 30])
        returned_ids = {r.post_id for r in results}
        assert {1, 2, 3} == returned_ids


# ---------------------------------------------------------------------------
# Tests: PostStore – video retrieval
# ---------------------------------------------------------------------------

class TestPostStoreVideoRetrieval:
    """Tests for get_videos_by_users."""

    def test_video_post_returned(self):
        """A post with has_video=True is returned by get_videos_by_users."""
        store = PostStore()
        post = _make_post(1, 100, has_video=True)
        store.insert_posts([post])

        results = store.get_videos_by_users([100])
        assert len(results) == 1
        assert results[0].post_id == 1

    def test_non_video_post_not_returned(self):
        """A post without video is not returned by get_videos_by_users."""
        store = PostStore()
        store.insert_posts([_make_post(1, 100, has_video=False)])

        assert store.get_videos_by_users([100]) == []

    def test_reply_not_eligible_for_video_timeline(self):
        """A reply post with has_video=True is excluded from video timeline."""
        store = PostStore()
        post = _make_post(1, 100, has_video=True, is_reply=True)
        store.insert_posts([post])

        assert store.get_videos_by_users([100]) == []

    def test_retweet_of_video_is_eligible(self):
        """A retweet of a non-reply video post is eligible for video timeline."""
        store = PostStore()
        # Insert the original video post first
        original = _make_post(10, author_id=200, age_seconds=120, has_video=True)
        retweet = _make_post(
            11, author_id=100, age_seconds=60,
            is_retweet=True, source_post_id=10
        )
        store.insert_posts([original, retweet])

        video_results = store.get_videos_by_users([100])
        assert any(r.post_id == 11 for r in video_results)

    def test_video_cap_per_author(self):
        """At most MAX_VIDEO_POSTS_PER_AUTHOR videos are returned per author."""
        store = PostStore()
        posts = [_make_post(i, 100, age_seconds=i, has_video=True) for i in range(1, 25)]
        store.insert_posts(posts)

        results = store.get_videos_by_users([100])
        assert len(results) <= MAX_VIDEO_POSTS_PER_AUTHOR


# ---------------------------------------------------------------------------
# Tests: in-network retrieval service-level semantics
# ---------------------------------------------------------------------------

class TestInNetworkRetrieval:
    """
    Tests that model ThunderService.get_in_network_posts semantics:
    followed-user fan-out → PostStore retrieval → optional exclusion list.
    """

    def _build_store_with_network(self) -> tuple[PostStore, list[int]]:
        """Returns a PostStore populated with posts from three followed users."""
        store = PostStore()
        followed_user_ids = [101, 102, 103]
        store.insert_posts([
            _make_post(1001, 101, age_seconds=300),
            _make_post(1002, 101, age_seconds=600),
            _make_post(2001, 102, age_seconds=100),
            _make_post(3001, 103, age_seconds=200, is_reply=True),
        ])
        return store, followed_user_ids

    def test_basic_in_network_retrieval(self):
        """Posts from all followed users are returned when no exclusions."""
        store, followed = self._build_store_with_network()
        results = store.get_posts_by_users(followed)
        assert len(results) == 4

    def test_in_network_only_returns_followed_users(self):
        """Posts from unfollowed users do not appear in results."""
        store, followed = self._build_store_with_network()
        # Add a post from an unfollowed user
        store.insert_posts([_make_post(9999, author_id=999)])

        results = store.get_posts_by_users(followed)
        author_ids = {r.author_id for r in results}
        assert 999 not in author_ids

    def test_already_seen_posts_excluded(self):
        """Posts in the seen/served list are excluded from results."""
        store, followed = self._build_store_with_network()
        seen = {1001, 2001}
        results = store.get_posts_by_users(followed, exclude_post_ids=seen)

        returned_ids = {r.post_id for r in results}
        assert 1001 not in returned_ids
        assert 2001 not in returned_ids
        assert 1002 in returned_ids
        assert 3001 in returned_ids

    def test_empty_following_list_returns_empty(self):
        """A user following nobody gets an empty feed."""
        store, _ = self._build_store_with_network()
        assert store.get_posts_by_users([]) == []

    def test_results_include_both_original_and_reply(self):
        """Original posts and replies from followed users are both returned."""
        store, followed = self._build_store_with_network()
        results = store.get_posts_by_users(followed)
        has_original = any(not r.is_reply and not r.is_retweet for r in results)
        has_reply = any(r.is_reply for r in results)
        assert has_original
        assert has_reply


# ---------------------------------------------------------------------------
# Tests: Kafka event routing concepts
# ---------------------------------------------------------------------------

class TestKafkaEventRouting:
    """
    Models the tweet-event listener's two paths:
    - TweetCreate  → insert_posts
    - TweetDelete  → mark_as_deleted
    """

    def test_create_event_makes_post_retrievable(self):
        """A simulated TweetCreate event makes the post available for retrieval."""
        store = PostStore()
        # Simulate Kafka create event delivery
        post = _make_post(post_id=777, author_id=50)
        store.insert_posts([post])  # TweetCreate path

        assert store.get_posts_by_users([50]) != []

    def test_delete_event_removes_post(self):
        """A TweetDelete event removes a previously created post."""
        store = PostStore()
        store.insert_posts([_make_post(post_id=888, author_id=50)])
        store.mark_as_deleted([TweetDeleteEvent(post_id=888, deleted_at=_now())])

        assert store.get_posts_by_users([50]) == []

    def test_out_of_order_delete_before_create(self):
        """
        Kafka ordering is not guaranteed. A delete event that arrives before
        the corresponding create must still suppress the post.
        """
        store = PostStore()
        store.mark_as_deleted([TweetDeleteEvent(post_id=555, deleted_at=_now())])
        store.insert_posts([_make_post(post_id=555, author_id=50)])

        assert store.post_count() == 0
        assert store.get_posts_by_users([50]) == []

    def test_batch_create_events(self):
        """Multiple posts can be ingested in a single batch."""
        store = PostStore()
        batch = [_make_post(i, author_id=100, age_seconds=i + 1) for i in range(1, 6)]
        store.insert_posts(batch)
        assert store.post_count() == 5

    def test_batch_delete_events(self):
        """Multiple delete events in a batch all take effect."""
        store = PostStore()
        store.insert_posts([_make_post(i, author_id=100, age_seconds=10) for i in range(1, 6)])
        store.mark_as_deleted([TweetDeleteEvent(i, _now()) for i in range(1, 4)])
        results = store.get_posts_by_users([100])
        returned_ids = {r.post_id for r in results}
        assert returned_ids == {4, 5}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
