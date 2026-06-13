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

"""Tests for Thunder in-network post retrieval service logic.

Thunder is the in-network post retrieval service. It maintains an in-memory
PostStore keyed by author_id and post_id, and exposes a gRPC endpoint that
returns posts from followed users, sorted by recency.

These tests model the core algorithms directly in Python, following the same
pattern as phoenix/test_recsys_model.py: no server infrastructure is required
— only the logic is exercised.
"""

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional

import pytest

# ---------------------------------------------------------------------------
# Python models mirroring thunder/posts/post_store.rs
# ---------------------------------------------------------------------------

MAX_ORIGINAL_POSTS_PER_AUTHOR = 200
MAX_REPLY_POSTS_PER_AUTHOR = 50
MAX_VIDEO_POSTS_PER_AUTHOR = 50
MAX_TINY_POSTS_PER_USER_SCAN = 500
MAX_POSTS_TO_RETURN = 1500
MAX_VIDEOS_TO_RETURN = 200


@dataclass
class LightPost:
    """Minimal post record mirroring the proto LightPost."""

    post_id: int
    author_id: int
    created_at: int  # Unix seconds
    is_reply: bool = False
    is_retweet: bool = False
    has_video: bool = False
    source_post_id: Optional[int] = None
    source_user_id: Optional[int] = None
    in_reply_to_post_id: Optional[int] = None
    in_reply_to_user_id: Optional[int] = None
    conversation_id: Optional[int] = None


@dataclass
class TinyPost:
    """Lightweight timeline reference (id + timestamp only)."""

    post_id: int
    created_at: int


class PostStore:
    """Python re-implementation of thunder/posts/post_store.rs PostStore.

    Stores posts grouped by author into three per-user deques:
      - original_posts_by_user  (non-reply, non-retweet)
      - secondary_posts_by_user (replies + retweets)
      - video_posts_by_user     (posts with video, excluding replies)

    Retrieval merges original and secondary lists, respects per-author caps,
    excludes deleted posts, and filters retweets of the requesting user's own
    content.
    """

    def __init__(self, retention_seconds: int = 2 * 24 * 3600):
        self.posts: dict[int, LightPost] = {}
        self.original_posts_by_user: dict[int, deque] = defaultdict(deque)
        self.secondary_posts_by_user: dict[int, deque] = defaultdict(deque)
        self.video_posts_by_user: dict[int, deque] = defaultdict(deque)
        self.deleted_posts: set[int] = set()
        self.retention_seconds = retention_seconds

    def insert_posts(self, posts: list[LightPost]) -> None:
        """Insert posts, filtering by retention window and deduplicating."""
        now = int(time.time())
        valid = [
            p
            for p in posts
            if p.created_at < now and (now - p.created_at) <= self.retention_seconds
        ]
        valid.sort(key=lambda p: p.created_at)
        self._insert_internal(valid)

    def _insert_internal(self, posts: list[LightPost]) -> None:
        for post in posts:
            if post.post_id in self.deleted_posts:
                continue
            if post.post_id in self.posts:
                continue  # already stored

            self.posts[post.post_id] = post
            tiny = TinyPost(post_id=post.post_id, created_at=post.created_at)
            is_original = not post.is_reply and not post.is_retweet

            if is_original:
                self.original_posts_by_user[post.author_id].append(tiny)
            else:
                self.secondary_posts_by_user[post.author_id].append(tiny)

            # Video eligibility: has_video, not a reply, retweet only if source has video
            video_eligible = post.has_video and not post.is_reply
            if post.is_retweet and not post.has_video and post.source_post_id is not None:
                source = self.posts.get(post.source_post_id)
                if source and not source.is_reply and source.has_video:
                    video_eligible = True

            if video_eligible:
                self.video_posts_by_user[post.author_id].append(tiny)

    def mark_deleted(self, post_ids: list[int]) -> None:
        for pid in post_ids:
            self.posts.pop(pid, None)
            self.deleted_posts.add(pid)

    def _get_posts_from_map(
        self,
        posts_map: dict[int, deque],
        user_ids: list[int],
        max_per_user: int,
        exclude_ids: set[int],
        following_set: set[int],
        request_user_id: int,
    ) -> list[LightPost]:
        result: list[LightPost] = []
        for user_id in user_ids:
            if user_id not in posts_map:
                continue
            user_deque = posts_map[user_id]
            # Iterate newest first, skip excluded, cap scan
            candidates = [
                tp
                for tp in reversed(user_deque)
                if tp.post_id not in exclude_ids
            ][:MAX_TINY_POSTS_PER_USER_SCAN]

            count = 0
            for tiny in candidates:
                if count >= max_per_user:
                    break
                post = self.posts.get(tiny.post_id)
                if post is None or tiny.post_id in self.deleted_posts:
                    continue
                # Filter retweets of the requesting user's own content
                if post.is_retweet and post.source_user_id == request_user_id:
                    continue
                # For secondary (reply) posts: only include if replying to a
                # followed user's original/non-nested post
                if following_set:
                    if post.in_reply_to_post_id is not None:
                        replied = self.posts.get(post.in_reply_to_post_id)
                        if replied is None:
                            continue
                        if not replied.is_retweet and not replied.is_reply:
                            pass  # OK — replying to an original post
                        else:
                            # Nested reply: only keep if reply-to-reply-to-original
                            # and replied-to user is followed
                            in_followed = (
                                post.in_reply_to_user_id is not None
                                and post.in_reply_to_user_id in following_set
                            )
                            reply_to_reply_to_original = (
                                post.conversation_id is not None
                                and replied.in_reply_to_post_id == post.conversation_id
                            )
                            if not (reply_to_reply_to_original and in_followed):
                                continue
                result.append(post)
                count += 1
        return result

    def get_all_posts_by_users(
        self,
        user_ids: list[int],
        exclude_ids: set[int],
        request_user_id: int = -1,
    ) -> list[LightPost]:
        following_set = set(user_ids)
        originals = self._get_posts_from_map(
            self.original_posts_by_user,
            user_ids,
            MAX_ORIGINAL_POSTS_PER_AUTHOR,
            exclude_ids,
            set(),
            request_user_id,
        )
        secondary = self._get_posts_from_map(
            self.secondary_posts_by_user,
            user_ids,
            MAX_REPLY_POSTS_PER_AUTHOR,
            exclude_ids,
            following_set,
            request_user_id,
        )
        return originals + secondary

    def get_videos_by_users(
        self,
        user_ids: list[int],
        exclude_ids: set[int],
        request_user_id: int = -1,
    ) -> list[LightPost]:
        return self._get_posts_from_map(
            self.video_posts_by_user,
            user_ids,
            MAX_VIDEO_POSTS_PER_AUTHOR,
            exclude_ids,
            set(),
            request_user_id,
        )

    def clear(self) -> None:
        self.posts.clear()
        self.original_posts_by_user.clear()
        self.secondary_posts_by_user.clear()
        self.video_posts_by_user.clear()


def score_recent(posts: list[LightPost], max_results: int) -> list[LightPost]:
    """Sort posts by recency (newest first) and truncate to max_results.

    Mirrors thunder_service.rs::score_recent.
    """
    return sorted(posts, key=lambda p: p.created_at, reverse=True)[:max_results]


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

_BASE_TS = 1_700_000_000  # arbitrary fixed epoch for determinism


def make_post(
    post_id: int,
    author_id: int,
    age_seconds: int = 1,
    is_reply: bool = False,
    is_retweet: bool = False,
    has_video: bool = False,
    source_post_id: Optional[int] = None,
    source_user_id: Optional[int] = None,
    in_reply_to_post_id: Optional[int] = None,
    in_reply_to_user_id: Optional[int] = None,
    conversation_id: Optional[int] = None,
) -> LightPost:
    """Create a LightPost with a deterministic created_at relative to now."""
    now = int(time.time())
    return LightPost(
        post_id=post_id,
        author_id=author_id,
        created_at=now - age_seconds,
        is_reply=is_reply,
        is_retweet=is_retweet,
        has_video=has_video,
        source_post_id=source_post_id,
        source_user_id=source_user_id,
        in_reply_to_post_id=in_reply_to_post_id,
        in_reply_to_user_id=in_reply_to_user_id,
        conversation_id=conversation_id,
    )


# ---------------------------------------------------------------------------
# PostStore: insertion and basic retrieval
# ---------------------------------------------------------------------------


class TestPostStoreInsertion:
    """Tests for PostStore insertion logic."""

    def test_insert_original_post(self):
        """Original posts (not reply, not retweet) go to original_posts_by_user."""
        store = PostStore()
        post = make_post(post_id=1, author_id=100)
        store.insert_posts([post])

        assert 1 in store.posts
        assert 100 in store.original_posts_by_user
        assert 100 not in store.secondary_posts_by_user

    def test_insert_reply_post(self):
        """Reply posts go to secondary_posts_by_user."""
        store = PostStore()
        post = make_post(post_id=2, author_id=100, is_reply=True)
        store.insert_posts([post])

        assert 2 in store.posts
        assert 100 in store.secondary_posts_by_user
        assert 100 not in store.original_posts_by_user

    def test_insert_retweet_post(self):
        """Retweet posts go to secondary_posts_by_user."""
        store = PostStore()
        post = make_post(post_id=3, author_id=100, is_retweet=True)
        store.insert_posts([post])

        assert 3 in store.posts
        assert 100 in store.secondary_posts_by_user

    def test_insert_video_post(self):
        """Posts with has_video=True and not a reply go to video_posts_by_user."""
        store = PostStore()
        post = make_post(post_id=4, author_id=100, has_video=True)
        store.insert_posts([post])

        assert 100 in store.video_posts_by_user

    def test_reply_post_not_in_video_timeline(self):
        """Reply posts with video are NOT added to video_posts_by_user."""
        store = PostStore()
        post = make_post(post_id=5, author_id=100, is_reply=True, has_video=True)
        store.insert_posts([post])

        assert 100 not in store.video_posts_by_user

    def test_duplicate_posts_not_inserted_twice(self):
        """Inserting the same post_id twice must not create duplicate timeline entries."""
        store = PostStore()
        post = make_post(post_id=6, author_id=100)
        store.insert_posts([post, post])

        assert len(store.original_posts_by_user[100]) == 1

    def test_posts_beyond_retention_window_filtered(self):
        """Posts older than retention_seconds must not be stored."""
        store = PostStore(retention_seconds=3600)
        old_post = make_post(post_id=7, author_id=100, age_seconds=7200)
        store.insert_posts([old_post])

        assert 7 not in store.posts

    def test_deleted_posts_not_inserted(self):
        """Posts pre-marked as deleted must not be stored on insert."""
        store = PostStore()
        store.deleted_posts.add(8)
        post = make_post(post_id=8, author_id=100)
        store.insert_posts([post])

        assert 8 not in store.posts


class TestPostStoreDeletion:
    """Tests for PostStore soft-deletion."""

    def test_mark_deleted_removes_from_posts(self):
        """mark_deleted removes the post from the full posts map."""
        store = PostStore()
        post = make_post(post_id=10, author_id=200)
        store.insert_posts([post])

        store.mark_deleted([10])

        assert 10 not in store.posts
        assert 10 in store.deleted_posts

    def test_deleted_post_excluded_from_retrieval(self):
        """A deleted post must not appear in get_all_posts_by_users results."""
        store = PostStore()
        p1 = make_post(post_id=11, author_id=200)
        p2 = make_post(post_id=12, author_id=200)
        store.insert_posts([p1, p2])
        store.mark_deleted([11])

        results = store.get_all_posts_by_users([200], set(), request_user_id=-1)
        ids = {p.post_id for p in results}
        assert 11 not in ids
        assert 12 in ids


# ---------------------------------------------------------------------------
# PostStore: in-network retrieval
# ---------------------------------------------------------------------------


class TestInNetworkRetrieval:
    """Tests for Thunder in-network post retrieval from followed users."""

    def test_retrieves_posts_from_followed_users(self):
        """get_all_posts_by_users returns posts from exactly the specified user list."""
        store = PostStore()
        store.insert_posts([
            make_post(post_id=20, author_id=300),
            make_post(post_id=21, author_id=301),
            make_post(post_id=22, author_id=999),  # NOT followed
        ])

        results = store.get_all_posts_by_users([300, 301], set(), request_user_id=-1)
        ids = {p.post_id for p in results}
        assert 20 in ids
        assert 21 in ids
        assert 22 not in ids

    def test_excludes_specified_tweet_ids(self):
        """Posts listed in exclude_ids must not appear in results."""
        store = PostStore()
        store.insert_posts([
            make_post(post_id=30, author_id=400),
            make_post(post_id=31, author_id=400),
        ])

        results = store.get_all_posts_by_users([400], {30}, request_user_id=-1)
        ids = {p.post_id for p in results}
        assert 30 not in ids
        assert 31 in ids

    def test_empty_following_list_returns_nothing(self):
        """An empty following list must return an empty result."""
        store = PostStore()
        store.insert_posts([make_post(post_id=40, author_id=500)])

        results = store.get_all_posts_by_users([], set(), request_user_id=-1)
        assert results == []

    def test_includes_both_original_and_reply_posts(self):
        """Both original and reply posts from followed users are included."""
        store = PostStore()
        original = make_post(post_id=50, author_id=600)
        reply = make_post(
            post_id=51,
            author_id=600,
            is_reply=True,
            in_reply_to_post_id=50,
            in_reply_to_user_id=600,
        )
        # Insert the original first so the reply-filter lookup succeeds
        store._insert_internal([original, reply])

        results = store.get_all_posts_by_users([600], set(), request_user_id=-1)
        ids = {p.post_id for p in results}
        assert 50 in ids
        assert 51 in ids

    def test_video_retrieval_returns_only_video_posts(self):
        """get_videos_by_users returns only posts with has_video=True."""
        store = PostStore()
        store.insert_posts([
            make_post(post_id=60, author_id=700, has_video=True),
            make_post(post_id=61, author_id=700, has_video=False),
        ])

        results = store.get_videos_by_users([700], set(), request_user_id=-1)
        ids = {p.post_id for p in results}
        assert 60 in ids
        assert 61 not in ids

    def test_filters_retweet_of_requesting_user_own_content(self):
        """Retweets of the requesting user's own posts must be excluded."""
        store = PostStore()
        requesting_user = 800
        retweet = make_post(
            post_id=70,
            author_id=801,
            is_retweet=True,
            source_user_id=requesting_user,
        )
        store.insert_posts([retweet])

        results = store.get_all_posts_by_users(
            [801], set(), request_user_id=requesting_user
        )
        assert all(p.post_id != 70 for p in results)

    def test_retrieval_from_multiple_authors(self):
        """Results from multiple followed authors are all returned."""
        store = PostStore()
        author_ids = list(range(900, 910))
        posts = [make_post(post_id=i, author_id=author_ids[i - 900]) for i in range(900, 910)]
        store.insert_posts(posts)

        results = store.get_all_posts_by_users(author_ids, set(), request_user_id=-1)
        assert len(results) == 10

    def test_no_posts_for_user_not_in_store(self):
        """Users with no posts stored must silently contribute nothing."""
        store = PostStore()
        results = store.get_all_posts_by_users([9999], set(), request_user_id=-1)
        assert results == []


# ---------------------------------------------------------------------------
# score_recent: recency ranking
# ---------------------------------------------------------------------------


class TestScoreRecent:
    """Tests for the score_recent ranking function."""

    def test_orders_by_timestamp_newest_first(self):
        """score_recent returns posts sorted newest to oldest."""
        posts = [
            make_post(post_id=1, author_id=1, age_seconds=300),
            make_post(post_id=2, author_id=1, age_seconds=100),
            make_post(post_id=3, author_id=1, age_seconds=500),
        ]
        ranked = score_recent(posts, max_results=10)
        timestamps = [p.created_at for p in ranked]
        assert timestamps == sorted(timestamps, reverse=True)

    def test_truncates_to_max_results(self):
        """score_recent must not return more than max_results items."""
        posts = [make_post(post_id=i, author_id=1, age_seconds=i * 10) for i in range(20)]
        ranked = score_recent(posts, max_results=5)
        assert len(ranked) == 5

    def test_top_result_is_most_recent(self):
        """The first result must be the post with the largest created_at."""
        now = int(time.time())
        posts = [
            LightPost(post_id=1, author_id=1, created_at=now - 1000),
            LightPost(post_id=2, author_id=1, created_at=now - 10),
            LightPost(post_id=3, author_id=1, created_at=now - 500),
        ]
        ranked = score_recent(posts, max_results=10)
        assert ranked[0].post_id == 2

    def test_max_results_larger_than_input_returns_all(self):
        """When max_results > len(posts), all posts are returned."""
        posts = [make_post(post_id=i, author_id=1) for i in range(3)]
        ranked = score_recent(posts, max_results=100)
        assert len(ranked) == 3

    def test_empty_input_returns_empty(self):
        """score_recent on an empty list returns an empty list."""
        assert score_recent([], max_results=10) == []

    def test_single_post_returned_unchanged(self):
        """A single-post list is returned as-is."""
        posts = [make_post(post_id=1, author_id=1)]
        ranked = score_recent(posts, max_results=10)
        assert len(ranked) == 1
        assert ranked[0].post_id == 1

    def test_ties_in_timestamp_stable(self):
        """Posts with identical timestamps are all included up to max_results."""
        now = int(time.time())
        posts = [LightPost(post_id=i, author_id=1, created_at=now) for i in range(5)]
        ranked = score_recent(posts, max_results=3)
        assert len(ranked) == 3


# ---------------------------------------------------------------------------
# End-to-end: insert → retrieve → rank
# ---------------------------------------------------------------------------


class TestEndToEndInNetworkPipeline:
    """Integration-style tests for the full Thunder retrieval pipeline."""

    def test_pipeline_returns_ranked_in_network_posts(self):
        """Full pipeline: insert posts from followed users, retrieve, sort by recency."""
        store = PostStore()
        following = [1001, 1002, 1003]
        posts = [
            make_post(post_id=100 + i, author_id=following[i % 3], age_seconds=i * 60)
            for i in range(9)
        ]
        store.insert_posts(posts)

        raw = store.get_all_posts_by_users(following, set(), request_user_id=9999)
        ranked = score_recent(raw, max_results=MAX_POSTS_TO_RETURN)

        assert len(ranked) <= MAX_POSTS_TO_RETURN
        # Verify descending timestamp order
        timestamps = [p.created_at for p in ranked]
        assert timestamps == sorted(timestamps, reverse=True)

    def test_pipeline_respects_exclude_ids(self):
        """Excluded IDs from a prior request are honoured in a fresh request."""
        store = PostStore()
        store.insert_posts([
            make_post(post_id=200, author_id=2000, age_seconds=10),
            make_post(post_id=201, author_id=2000, age_seconds=20),
            make_post(post_id=202, author_id=2000, age_seconds=30),
        ])
        seen_from_prev = {200, 201}

        raw = store.get_all_posts_by_users([2000], seen_from_prev, request_user_id=-1)
        ranked = score_recent(raw, max_results=MAX_POSTS_TO_RETURN)

        ids = {p.post_id for p in ranked}
        assert 200 not in ids
        assert 201 not in ids
        assert 202 in ids

    def test_pipeline_empty_store_returns_empty(self):
        """A freshly created store returns no results."""
        store = PostStore()
        raw = store.get_all_posts_by_users([1, 2, 3], set(), request_user_id=-1)
        assert raw == []

    def test_pipeline_video_path_separate_from_organic(self):
        """Video and organic retrieval paths are independent."""
        store = PostStore()
        store.insert_posts([
            make_post(post_id=300, author_id=3000, has_video=True),
            make_post(post_id=301, author_id=3000, has_video=False),
        ])

        organic = store.get_all_posts_by_users([3000], set())
        videos = store.get_videos_by_users([3000], set())

        organic_ids = {p.post_id for p in organic}
        video_ids = {p.post_id for p in videos}

        # Both are present in organic feed
        assert 300 in organic_ids
        assert 301 in organic_ids
        # Only the video post appears in the video feed
        assert 300 in video_ids
        assert 301 not in video_ids


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
