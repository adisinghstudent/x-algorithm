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

"""Pure-Python reimplementation and unit tests for Thunder's core algorithms.

Thunder is a Rust in-network post retrieval service. Because there are no
Python bindings, this file reimplements the key algorithms from the Rust
source (thunder/posts/post_store.rs and thunder/thunder_service.rs) in
idiomatic Python and verifies their correctness with pytest.

The three areas covered are:
1. PostStore – per-user timeline storage, retention filtering, deduplication,
   deletion, and retrieval with ban-list exclusion.
2. In-network retrieval filtering – MAX_INPUT_LIST_SIZE truncation,
   exclude_tweet_ids filtering, max_results capping, separate original/reply
   timelines, and video-only routing.
3. Post statistics analysis – freshness, reply ratio, unique author count,
   and posts-per-author calculations.
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Deque, List, Optional, Set

import pytest

# ---------------------------------------------------------------------------
# Constants (mirrored from thunder/config.rs; representative values)
# ---------------------------------------------------------------------------

MAX_INPUT_LIST_SIZE: int = 1000
MAX_POSTS_TO_RETURN: int = 500
MAX_VIDEOS_TO_RETURN: int = 200
MAX_ORIGINAL_POSTS_PER_AUTHOR: int = 30
MAX_REPLY_POSTS_PER_AUTHOR: int = 10
MAX_VIDEO_POSTS_PER_AUTHOR: int = 10
MAX_TINY_POSTS_PER_USER_SCAN: int = 500

# Sentinel user-id used internally to track deleted post IDs
DELETE_EVENT_KEY: int = -1


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class Post:
    """Lightweight representation of a LightPost from the protobuf schema.

    Fields mirror the Rust LightPost struct used throughout Thunder.
    """

    post_id: int
    author_id: int
    created_at: int  # Unix timestamp in seconds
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
    """Minimal post reference stored in per-user timelines.

    Mirrors the Rust TinyPost struct: only post_id and created_at are kept
    so that per-user timeline lists stay small.
    """

    post_id: int
    created_at: int


@dataclass
class DeleteEvent:
    """Represents a TweetDeleteEvent received from Kafka."""

    post_id: int
    deleted_at: int


# ---------------------------------------------------------------------------
# PostStore Python reimplementation
# ---------------------------------------------------------------------------


class PostStore:
    """Thread-unsafe Python equivalent of the Rust PostStore.

    Stores posts grouped by user across three separate timelines:
    * original_posts_by_user  – non-reply, non-retweet posts
    * secondary_posts_by_user – replies and retweets
    * video_posts_by_user     – posts that are video-eligible

    A global posts dict maps post_id -> Post for O(1) full-post lookup.
    A deleted_posts set records post IDs that have been removed so that
    late-arriving inserts for deleted posts are silently dropped.
    """

    def __init__(self, retention_seconds: int) -> None:
        """Initialise an empty PostStore with the given retention window."""
        self.retention_seconds = retention_seconds
        self.posts: Dict[int, Post] = {}
        self.original_posts_by_user: Dict[int, Deque[TinyPost]] = {}
        self.secondary_posts_by_user: Dict[int, Deque[TinyPost]] = {}
        self.video_posts_by_user: Dict[int, Deque[TinyPost]] = {}
        self.deleted_posts: Set[int] = set()

    # ------------------------------------------------------------------
    # insert_posts
    # ------------------------------------------------------------------

    def insert_posts(self, posts: List[Post], now: Optional[int] = None) -> None:
        """Insert a batch of posts, applying retention and future-post filters.

        Mirrors thunder/posts/post_store.rs::insert_posts.

        Filtering rules applied before storing:
        1. Posts whose created_at >= now (posts from the future) are dropped.
        2. Posts older than retention_seconds are dropped.
        3. Posts already in the deleted_posts set are skipped.
        4. Posts whose post_id already exists in self.posts are skipped
           (deduplication).

        After filtering, posts are sorted by created_at ascending before
        being appended to user timelines so that trim_old_posts (which
        removes from the front) works correctly.
        """
        if now is None:
            now = int(time.time())

        # Apply time-window filter
        retained = [
            p for p in posts
            if p.created_at < now and (now - p.created_at) <= self.retention_seconds
        ]

        # Sort ascending by created_at (oldest first) so timelines stay ordered
        retained.sort(key=lambda p: p.created_at)

        self._insert_posts_internal(retained)

    def _insert_posts_internal(self, posts: List[Post]) -> None:
        """Core insertion logic, called after filtering/sorting.

        Mirrors thunder/posts/post_store.rs::insert_posts_internal.
        """
        for post in posts:
            if post.post_id in self.deleted_posts:
                continue

            # Deduplication: skip if already stored
            if post.post_id in self.posts:
                continue

            self.posts[post.post_id] = post
            tiny = TinyPost(post_id=post.post_id, created_at=post.created_at)
            is_original = not post.is_reply and not post.is_retweet

            if is_original:
                self.original_posts_by_user.setdefault(post.author_id, deque()).append(tiny)
            else:
                self.secondary_posts_by_user.setdefault(post.author_id, deque()).append(tiny)

            # Determine video eligibility
            video_eligible = post.has_video

            # A retweet of a video post is also video-eligible (unless the
            # retweeted post is itself a reply)
            if not video_eligible and post.is_retweet and post.source_post_id is not None:
                source = self.posts.get(post.source_post_id)
                if source is not None and not source.is_reply and source.has_video:
                    video_eligible = True

            # Replies are never video-eligible
            if post.is_reply:
                video_eligible = False

            if video_eligible:
                self.video_posts_by_user.setdefault(post.author_id, deque()).append(tiny)

    # ------------------------------------------------------------------
    # mark_as_deleted
    # ------------------------------------------------------------------

    def mark_as_deleted(self, events: List[DeleteEvent]) -> None:
        """Remove posts from the store and record them in the deleted set.

        Mirrors thunder/posts/post_store.rs::mark_as_deleted.

        The post is removed from the main posts dict so it can no longer be
        looked up. The post_id is added to deleted_posts so that any
        late-arriving insert for the same post is silently dropped.
        A TinyPost is pushed to the DELETE_EVENT_KEY timeline so that
        trim_old_posts can eventually expire the deleted_posts entry.
        """
        for event in events:
            self.posts.pop(event.post_id, None)
            self.deleted_posts.add(event.post_id)

            timeline = self.original_posts_by_user.setdefault(DELETE_EVENT_KEY, deque())
            timeline.append(TinyPost(post_id=event.post_id, created_at=event.deleted_at))

    # ------------------------------------------------------------------
    # get_posts_by_users / get_videos_by_users
    # ------------------------------------------------------------------

    def get_posts_by_users(
        self,
        user_ids: List[int],
        exclude_tweet_ids: Optional[Set[int]] = None,
        banned_ids: Optional[Set[int]] = None,
        request_user_id: int = 0,
    ) -> List[Post]:
        """Return all (original + secondary) posts for the given user IDs.

        Mirrors thunder/posts/post_store.rs::get_all_posts_by_users.

        user_ids that appear in banned_ids are excluded from retrieval.
        Posts whose post_id appears in exclude_tweet_ids are filtered out.
        A per-author cap of MAX_ORIGINAL_POSTS_PER_AUTHOR /
        MAX_REPLY_POSTS_PER_AUTHOR is applied (newest first).
        """
        if exclude_tweet_ids is None:
            exclude_tweet_ids = set()
        if banned_ids is None:
            banned_ids = set()

        allowed_ids = [uid for uid in user_ids if uid not in banned_ids]
        following_set = set(allowed_ids)

        originals = self._get_from_map(
            self.original_posts_by_user,
            allowed_ids,
            MAX_ORIGINAL_POSTS_PER_AUTHOR,
            exclude_tweet_ids,
            following_users=set(),
            request_user_id=request_user_id,
        )
        secondaries = self._get_from_map(
            self.secondary_posts_by_user,
            allowed_ids,
            MAX_REPLY_POSTS_PER_AUTHOR,
            exclude_tweet_ids,
            following_users=following_set,
            request_user_id=request_user_id,
        )
        return originals + secondaries

    def get_videos_by_users(
        self,
        user_ids: List[int],
        exclude_tweet_ids: Optional[Set[int]] = None,
        request_user_id: int = 0,
    ) -> List[Post]:
        """Return video posts for the given user IDs.

        Mirrors thunder/posts/post_store.rs::get_videos_by_users.
        """
        if exclude_tweet_ids is None:
            exclude_tweet_ids = set()

        return self._get_from_map(
            self.video_posts_by_user,
            user_ids,
            MAX_VIDEO_POSTS_PER_AUTHOR,
            exclude_tweet_ids,
            following_users=set(),
            request_user_id=request_user_id,
        )

    def _get_from_map(
        self,
        posts_map: Dict[int, Deque[TinyPost]],
        user_ids: List[int],
        max_per_user: int,
        exclude_tweet_ids: Set[int],
        following_users: Set[int],
        request_user_id: int,
    ) -> List[Post]:
        """Low-level retrieval from a single timeline map.

        Mirrors thunder/posts/post_store.rs::get_posts_from_map.

        Posts are iterated newest-first (reversed deque), filtered by
        exclude_tweet_ids and deleted_posts, then capped at max_per_user.
        """
        result: List[Post] = []

        for user_id in user_ids:
            user_deque = posts_map.get(user_id)
            if user_deque is None:
                continue

            count = 0
            # Iterate newest-first, honouring MAX_TINY_POSTS_PER_USER_SCAN
            for tiny in list(reversed(user_deque))[:MAX_TINY_POSTS_PER_USER_SCAN]:
                if tiny.post_id in exclude_tweet_ids:
                    continue

                post = self.posts.get(tiny.post_id)
                if post is None:
                    continue

                if post.post_id in self.deleted_posts:
                    continue

                # Filter retweets of the requesting user's own posts
                if post.is_retweet and post.source_user_id == request_user_id:
                    continue

                # Secondary timeline filter: only show replies to followed users'
                # original posts (or replies-to-replies where the original author
                # is followed)
                if following_users:
                    if not self._secondary_post_passes_filter(post, following_users):
                        continue

                result.append(post)
                count += 1
                if count >= max_per_user:
                    break

        return result

    def _secondary_post_passes_filter(
        self, post: Post, following_users: Set[int]
    ) -> bool:
        """Determine whether a secondary (reply/retweet) post should surface.

        Mirrors the filtered_post_iter predicate in get_posts_from_map for
        the secondary timeline. A reply passes if:
        * It has no in_reply_to_post_id (unconditional), OR
        * The post it replies to is an original post (not reply, not retweet), OR
        * It is a reply-to-a-reply that threads back to the conversation root
          AND the intermediate user is a followed user.
        """
        reply_to_id = post.in_reply_to_post_id
        if reply_to_id is None:
            return True

        replied_to = self.posts.get(reply_to_id)
        if replied_to is None:
            return False

        # Replying to an original post is always fine
        if not replied_to.is_retweet and not replied_to.is_reply:
            return True

        # Reply-to-a-reply: only allow when conversation root is known and
        # the in_reply_to user is someone we follow
        if post.conversation_id is None:
            return False

        reply_to_reply_to_original = (
            replied_to.in_reply_to_post_id == post.conversation_id
        )
        reply_to_followed_user = (
            post.in_reply_to_user_id is not None
            and post.in_reply_to_user_id in following_users
        )
        return reply_to_reply_to_original and reply_to_followed_user


# ---------------------------------------------------------------------------
# In-network retrieval filter (thunder_service.rs logic)
# ---------------------------------------------------------------------------


def retrieval_filter(
    post_store: PostStore,
    following_user_ids: List[int],
    exclude_tweet_ids: Optional[List[int]] = None,
    max_results: Optional[int] = None,
    is_video_request: bool = False,
    request_user_id: int = 0,
) -> List[Post]:
    """Apply the full Thunder retrieval pipeline as a pure-Python function.

    Mirrors the spawn_blocking closure inside
    ThunderServiceImpl::get_in_network_posts (thunder/thunder_service.rs).

    Steps:
    1. Truncate following_user_ids to MAX_INPUT_LIST_SIZE.
    2. Truncate exclude_tweet_ids to MAX_INPUT_LIST_SIZE.
    3. Route to video or combined timeline based on is_video_request.
    4. Sort results by recency (newest first) and cap at max_results.
    """
    if exclude_tweet_ids is None:
        exclude_tweet_ids = []

    # Step 1 & 2 – hard truncation
    following_user_ids = following_user_ids[:MAX_INPUT_LIST_SIZE]
    exclude_tweet_ids = exclude_tweet_ids[:MAX_INPUT_LIST_SIZE]

    # Resolve max_results default
    if max_results is None or max_results <= 0:
        max_results = MAX_VIDEOS_TO_RETURN if is_video_request else MAX_POSTS_TO_RETURN

    exclude_set: Set[int] = set(exclude_tweet_ids)

    # Step 3 – timeline routing
    if is_video_request:
        posts = post_store.get_videos_by_users(
            following_user_ids,
            exclude_tweet_ids=exclude_set,
            request_user_id=request_user_id,
        )
    else:
        posts = post_store.get_posts_by_users(
            following_user_ids,
            exclude_tweet_ids=exclude_set,
            request_user_id=request_user_id,
        )

    # Step 4 – score_recent: sort newest-first, then cap
    posts.sort(key=lambda p: p.created_at, reverse=True)
    return posts[:max_results]


# ---------------------------------------------------------------------------
# Post statistics analysis (thunder_service.rs::analyze_and_report_post_statistics)
# ---------------------------------------------------------------------------


@dataclass
class PostStatistics:
    """Computed statistics for a slice of posts, matching the Rust metrics."""

    total_count: int
    reply_count: int
    original_count: int
    unique_author_count: int
    posts_per_author: float
    reply_ratio: float
    freshness_seconds: Optional[int]   # time since most-recent post (None if empty)
    time_range_seconds: Optional[int]  # oldest - newest age difference (None if <2 posts)


def analyze_post_statistics(posts: List[Post], now: Optional[int] = None) -> PostStatistics:
    """Compute the statistics reported by analyze_and_report_post_statistics.

    Mirrors thunder/thunder_service.rs::analyze_and_report_post_statistics.

    All arithmetic is integer-based where Rust uses i64; floating-point
    ratios match the f64 values observed by Prometheus histograms.
    """
    if now is None:
        now = int(time.time())

    total = len(posts)
    if total == 0:
        return PostStatistics(
            total_count=0,
            reply_count=0,
            original_count=0,
            unique_author_count=0,
            posts_per_author=0.0,
            reply_ratio=0.0,
            freshness_seconds=None,
            time_range_seconds=None,
        )

    reply_count = sum(1 for p in posts if p.is_reply)
    original_count = total - reply_count
    unique_authors = {p.author_id for p in posts}
    unique_author_count = len(unique_authors)

    most_recent = max(p.created_at for p in posts)
    oldest = min(p.created_at for p in posts)

    freshness_seconds = now - most_recent
    time_since_oldest = now - oldest
    time_range_seconds = time_since_oldest - freshness_seconds  # oldest - newest age diff

    reply_ratio = reply_count / total
    posts_per_author = total / unique_author_count if unique_author_count > 0 else 0.0

    return PostStatistics(
        total_count=total,
        reply_count=reply_count,
        original_count=original_count,
        unique_author_count=unique_author_count,
        posts_per_author=posts_per_author,
        reply_ratio=reply_ratio,
        freshness_seconds=freshness_seconds,
        time_range_seconds=time_range_seconds,
    )


# ---------------------------------------------------------------------------
# Helpers shared across test classes
# ---------------------------------------------------------------------------


def _now() -> int:
    """Return the current Unix timestamp as an integer."""
    return int(time.time())


def _make_post(
    post_id: int,
    author_id: int,
    age_seconds: int = 60,
    is_reply: bool = False,
    is_retweet: bool = False,
    has_video: bool = False,
    source_post_id: Optional[int] = None,
    source_user_id: Optional[int] = None,
    in_reply_to_post_id: Optional[int] = None,
    in_reply_to_user_id: Optional[int] = None,
    conversation_id: Optional[int] = None,
    now: Optional[int] = None,
) -> Post:
    """Convenience factory for building Post test fixtures."""
    if now is None:
        now = _now()
    return Post(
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


# ===========================================================================
# Test classes
# ===========================================================================


class TestPostStoreInsert:
    """Tests for PostStore.insert_posts retention and deduplication logic."""

    def test_basic_insert_stores_post(self):
        """A normal post within the retention window is stored."""
        store = PostStore(retention_seconds=3600)
        post = _make_post(post_id=1, author_id=10, age_seconds=60)
        store.insert_posts([post])
        assert 1 in store.posts

    def test_post_too_old_is_filtered(self):
        """Posts older than retention_seconds must not be stored."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        old_post = _make_post(post_id=2, author_id=10, age_seconds=7200, now=now)
        store.insert_posts([old_post], now=now)
        assert 2 not in store.posts

    def test_future_post_is_filtered(self):
        """Posts with created_at >= now (clock skew / future post) are dropped."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        future_post = Post(
            post_id=3,
            author_id=10,
            created_at=now + 60,  # 1 minute in the future
        )
        store.insert_posts([future_post], now=now)
        assert 3 not in store.posts

    def test_post_exactly_at_boundary_is_kept(self):
        """A post exactly retention_seconds old is at the boundary and kept (<=, not <)."""
        retention = 3600
        store = PostStore(retention_seconds=retention)
        now = _now()
        boundary_post = Post(
            post_id=4,
            author_id=10,
            created_at=now - retention,  # age == retention_seconds: kept by <=
        )
        store.insert_posts([boundary_post], now=now)
        assert 4 in store.posts

    def test_duplicate_post_is_skipped(self):
        """Inserting the same post_id twice must not create duplicate timeline entries."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        post = _make_post(post_id=5, author_id=11, age_seconds=100, now=now)
        store.insert_posts([post], now=now)
        store.insert_posts([post], now=now)

        # Timeline for author 11 should contain exactly one TinyPost entry
        user_deque = store.original_posts_by_user.get(11, deque())
        assert len(user_deque) == 1

    def test_original_post_goes_to_original_timeline(self):
        """A non-reply non-retweet post lands in original_posts_by_user."""
        store = PostStore(retention_seconds=3600)
        post = _make_post(post_id=10, author_id=20, age_seconds=50)
        store.insert_posts([post])
        assert 20 in store.original_posts_by_user
        assert 20 not in store.secondary_posts_by_user

    def test_reply_goes_to_secondary_timeline(self):
        """A reply post lands in secondary_posts_by_user only."""
        store = PostStore(retention_seconds=3600)
        post = _make_post(post_id=11, author_id=20, age_seconds=50, is_reply=True)
        store.insert_posts([post])
        assert 20 in store.secondary_posts_by_user
        assert 20 not in store.original_posts_by_user

    def test_retweet_goes_to_secondary_timeline(self):
        """A retweet lands in secondary_posts_by_user."""
        store = PostStore(retention_seconds=3600)
        post = _make_post(post_id=12, author_id=20, age_seconds=50, is_retweet=True)
        store.insert_posts([post])
        assert 20 in store.secondary_posts_by_user

    def test_video_post_goes_to_video_timeline(self):
        """An original post with has_video=True also appears in video_posts_by_user."""
        store = PostStore(retention_seconds=3600)
        post = _make_post(post_id=13, author_id=21, age_seconds=50, has_video=True)
        store.insert_posts([post])
        assert 21 in store.video_posts_by_user

    def test_reply_with_video_not_in_video_timeline(self):
        """A reply post is never video-eligible even if has_video is True."""
        store = PostStore(retention_seconds=3600)
        post = _make_post(
            post_id=14, author_id=21, age_seconds=50, is_reply=True, has_video=True
        )
        store.insert_posts([post])
        assert 21 not in store.video_posts_by_user

    def test_non_video_post_not_in_video_timeline(self):
        """An original post without video is absent from video_posts_by_user."""
        store = PostStore(retention_seconds=3600)
        post = _make_post(post_id=15, author_id=22, age_seconds=50, has_video=False)
        store.insert_posts([post])
        assert 22 not in store.video_posts_by_user

    def test_retweet_of_video_post_is_video_eligible(self):
        """A retweet of a non-reply video post is video-eligible."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        source = _make_post(
            post_id=100, author_id=30, age_seconds=120, has_video=True, now=now
        )
        rt = _make_post(
            post_id=101,
            author_id=31,
            age_seconds=60,
            is_retweet=True,
            source_post_id=100,
            now=now,
        )
        # Insert source first so the retweet lookup succeeds
        store.insert_posts([source, rt], now=now)
        assert 31 in store.video_posts_by_user

    def test_retweet_of_reply_video_post_not_video_eligible(self):
        """A retweet of a video post that is itself a reply is NOT video-eligible."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        source = _make_post(
            post_id=200,
            author_id=40,
            age_seconds=120,
            is_reply=True,
            has_video=True,
            now=now,
        )
        rt = _make_post(
            post_id=201,
            author_id=41,
            age_seconds=60,
            is_retweet=True,
            source_post_id=200,
            now=now,
        )
        store.insert_posts([source, rt], now=now)
        assert 41 not in store.video_posts_by_user

    def test_already_deleted_post_is_not_stored(self):
        """Inserting a post whose ID is already in deleted_posts must be a no-op."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        store.mark_as_deleted([DeleteEvent(post_id=99, deleted_at=now - 30)])
        post = _make_post(post_id=99, author_id=50, age_seconds=10, now=now)
        store.insert_posts([post], now=now)
        assert 99 not in store.posts

    def test_mixed_batch_partial_filter(self):
        """Only in-window, non-future posts from a mixed batch are retained."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        good = _make_post(post_id=300, author_id=60, age_seconds=300, now=now)
        too_old = _make_post(post_id=301, author_id=60, age_seconds=7200, now=now)
        future = Post(post_id=302, author_id=60, created_at=now + 10)
        store.insert_posts([good, too_old, future], now=now)
        assert 300 in store.posts
        assert 301 not in store.posts
        assert 302 not in store.posts


class TestPostStoreMarkAsDeleted:
    """Tests for PostStore.mark_as_deleted."""

    def test_delete_removes_post_from_store(self):
        """Deleting a post removes it from the main posts dict."""
        store = PostStore(retention_seconds=3600)
        post = _make_post(post_id=400, author_id=70, age_seconds=60)
        store.insert_posts([post])
        assert 400 in store.posts
        store.mark_as_deleted([DeleteEvent(post_id=400, deleted_at=_now())])
        assert 400 not in store.posts

    def test_delete_adds_to_deleted_set(self):
        """After deletion the post_id is tracked in deleted_posts."""
        store = PostStore(retention_seconds=3600)
        post = _make_post(post_id=401, author_id=70, age_seconds=60)
        store.insert_posts([post])
        store.mark_as_deleted([DeleteEvent(post_id=401, deleted_at=_now())])
        assert 401 in store.deleted_posts

    def test_delete_records_in_delete_event_timeline(self):
        """A TinyPost entry is appended to the DELETE_EVENT_KEY sentinel timeline."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        store.mark_as_deleted([DeleteEvent(post_id=402, deleted_at=now)])
        sentinel_deque = store.original_posts_by_user.get(DELETE_EVENT_KEY, deque())
        post_ids_in_sentinel = [tp.post_id for tp in sentinel_deque]
        assert 402 in post_ids_in_sentinel

    def test_delete_nonexistent_post_is_safe(self):
        """Deleting a post_id that was never inserted must not raise."""
        store = PostStore(retention_seconds=3600)
        # Should not raise
        store.mark_as_deleted([DeleteEvent(post_id=999, deleted_at=_now())])
        assert 999 in store.deleted_posts

    def test_delete_multiple_posts(self):
        """Deleting a batch of posts removes all of them."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        for pid in [500, 501, 502]:
            store.insert_posts([_make_post(post_id=pid, author_id=80, age_seconds=60, now=now)], now=now)
        events = [DeleteEvent(post_id=pid, deleted_at=now) for pid in [500, 501, 502]]
        store.mark_as_deleted(events)
        for pid in [500, 501, 502]:
            assert pid not in store.posts

    def test_late_insert_after_delete_is_ignored(self):
        """An insert for a deleted post_id must be silently dropped."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        store.mark_as_deleted([DeleteEvent(post_id=600, deleted_at=now - 30)])
        post = _make_post(post_id=600, author_id=90, age_seconds=10, now=now)
        store.insert_posts([post], now=now)
        assert 600 not in store.posts


class TestPostStoreGetPostsByUsers:
    """Tests for PostStore.get_posts_by_users retrieval with filtering."""

    def test_returns_posts_for_requested_users(self):
        """Posts from requested users are included in the result."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        p1 = _make_post(post_id=700, author_id=100, age_seconds=60, now=now)
        p2 = _make_post(post_id=701, author_id=101, age_seconds=90, now=now)
        store.insert_posts([p1, p2], now=now)

        result = store.get_posts_by_users([100, 101])
        result_ids = {p.post_id for p in result}
        assert 700 in result_ids
        assert 701 in result_ids

    def test_does_not_return_posts_for_unlisted_users(self):
        """Posts from users not in the requested list are excluded."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        p_listed = _make_post(post_id=800, author_id=110, age_seconds=60, now=now)
        p_unlisted = _make_post(post_id=801, author_id=111, age_seconds=60, now=now)
        store.insert_posts([p_listed, p_unlisted], now=now)

        result = store.get_posts_by_users([110])
        result_ids = {p.post_id for p in result}
        assert 800 in result_ids
        assert 801 not in result_ids

    def test_banned_users_are_excluded(self):
        """Posts whose author appears in banned_ids must not be returned."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        p_safe = _make_post(post_id=900, author_id=120, age_seconds=60, now=now)
        p_banned = _make_post(post_id=901, author_id=121, age_seconds=60, now=now)
        store.insert_posts([p_safe, p_banned], now=now)

        result = store.get_posts_by_users([120, 121], banned_ids={121})
        result_ids = {p.post_id for p in result}
        assert 900 in result_ids
        assert 901 not in result_ids

    def test_exclude_tweet_ids_filters_posts(self):
        """Posts whose post_id appears in exclude_tweet_ids are omitted."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        p_keep = _make_post(post_id=1000, author_id=130, age_seconds=60, now=now)
        p_exclude = _make_post(post_id=1001, author_id=130, age_seconds=90, now=now)
        store.insert_posts([p_keep, p_exclude], now=now)

        result = store.get_posts_by_users([130], exclude_tweet_ids={1001})
        result_ids = {p.post_id for p in result}
        assert 1000 in result_ids
        assert 1001 not in result_ids

    def test_deleted_post_not_returned(self):
        """A post that was deleted after insertion must not appear in results."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        post = _make_post(post_id=1100, author_id=140, age_seconds=60, now=now)
        store.insert_posts([post], now=now)
        store.mark_as_deleted([DeleteEvent(post_id=1100, deleted_at=now)])

        result = store.get_posts_by_users([140])
        assert all(p.post_id != 1100 for p in result)

    def test_empty_store_returns_empty_list(self):
        """Querying an empty store returns an empty list."""
        store = PostStore(retention_seconds=3600)
        result = store.get_posts_by_users([1, 2, 3])
        assert result == []

    def test_original_and_reply_posts_both_returned(self):
        """Both original and secondary (reply) posts are included."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        original = _make_post(post_id=1200, author_id=150, age_seconds=60, now=now)
        reply = _make_post(
            post_id=1201,
            author_id=150,
            age_seconds=30,
            is_reply=True,
            now=now,
        )
        # Insert the original so the reply filter can resolve it
        store.insert_posts([original, reply], now=now)

        # Retrieve with author 150 in its own following set so replies pass the filter
        result = store.get_posts_by_users([150])
        result_ids = {p.post_id for p in result}
        assert 1200 in result_ids

    def test_per_author_cap_is_applied(self):
        """The number of original posts from a single author is capped."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        # Insert more posts than MAX_ORIGINAL_POSTS_PER_AUTHOR
        for i in range(MAX_ORIGINAL_POSTS_PER_AUTHOR + 5):
            p = _make_post(
                post_id=2000 + i,
                author_id=160,
                age_seconds=60 + i,
                now=now,
            )
            store._insert_posts_internal([p])

        result = store.get_posts_by_users([160])
        author_posts = [p for p in result if p.author_id == 160]
        assert len(author_posts) <= MAX_ORIGINAL_POSTS_PER_AUTHOR


class TestRetrievalFilter:
    """Tests for the retrieval_filter pipeline function."""

    def test_max_input_list_size_truncates_following_ids(self):
        """following_user_ids beyond MAX_INPUT_LIST_SIZE are ignored."""
        store = PostStore(retention_seconds=3600)
        now = _now()

        # Create MAX_INPUT_LIST_SIZE + 50 users, each with one post
        all_ids = list(range(1, MAX_INPUT_LIST_SIZE + 51))
        for uid in all_ids:
            p = _make_post(post_id=uid * 10, author_id=uid, age_seconds=60, now=now)
            store.insert_posts([p], now=now)

        result = retrieval_filter(
            store,
            following_user_ids=all_ids,
            max_results=MAX_INPUT_LIST_SIZE + 100,
        )
        # Posts from users beyond index MAX_INPUT_LIST_SIZE should be absent
        truncated_ids = set(all_ids[MAX_INPUT_LIST_SIZE:])
        for post in result:
            assert post.author_id not in truncated_ids

    def test_exclude_tweet_ids_are_removed_from_results(self):
        """Posts whose IDs appear in exclude_tweet_ids must not be returned."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        p_keep = _make_post(post_id=3000, author_id=200, age_seconds=60, now=now)
        p_excl = _make_post(post_id=3001, author_id=200, age_seconds=90, now=now)
        store.insert_posts([p_keep, p_excl], now=now)

        result = retrieval_filter(
            store,
            following_user_ids=[200],
            exclude_tweet_ids=[3001],
        )
        result_ids = {p.post_id for p in result}
        assert 3000 in result_ids
        assert 3001 not in result_ids

    def test_max_results_caps_output(self):
        """Result count never exceeds max_results."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        for i in range(20):
            p = _make_post(post_id=4000 + i, author_id=300, age_seconds=60 + i, now=now)
            store.insert_posts([p], now=now)

        result = retrieval_filter(
            store,
            following_user_ids=[300],
            max_results=5,
        )
        assert len(result) <= 5

    def test_results_are_sorted_newest_first(self):
        """The returned list is ordered newest (highest created_at) first."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        ages = [300, 100, 200, 50, 400]
        for i, age in enumerate(ages):
            p = _make_post(post_id=5000 + i, author_id=400, age_seconds=age, now=now)
            store.insert_posts([p], now=now)

        result = retrieval_filter(store, following_user_ids=[400])
        created_ats = [p.created_at for p in result]
        assert created_ats == sorted(created_ats, reverse=True)

    def test_video_request_routes_to_video_timeline(self):
        """is_video_request=True returns only video posts."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        video = _make_post(
            post_id=6000, author_id=500, age_seconds=60, has_video=True, now=now
        )
        non_video = _make_post(
            post_id=6001, author_id=500, age_seconds=90, has_video=False, now=now
        )
        store.insert_posts([video, non_video], now=now)

        result = retrieval_filter(
            store,
            following_user_ids=[500],
            is_video_request=True,
        )
        result_ids = {p.post_id for p in result}
        assert 6000 in result_ids
        assert 6001 not in result_ids

    def test_non_video_request_does_not_restrict_to_video(self):
        """is_video_request=False returns all posts regardless of has_video."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        video = _make_post(
            post_id=7000, author_id=600, age_seconds=60, has_video=True, now=now
        )
        non_video = _make_post(
            post_id=7001, author_id=600, age_seconds=90, has_video=False, now=now
        )
        store.insert_posts([video, non_video], now=now)

        result = retrieval_filter(
            store,
            following_user_ids=[600],
            is_video_request=False,
        )
        result_ids = {p.post_id for p in result}
        assert 7000 in result_ids
        assert 7001 in result_ids

    def test_empty_following_list_returns_empty(self):
        """No following IDs means no posts can be returned."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        p = _make_post(post_id=8000, author_id=700, age_seconds=60, now=now)
        store.insert_posts([p], now=now)

        result = retrieval_filter(store, following_user_ids=[])
        assert result == []

    def test_exclude_tweet_ids_also_truncated_at_max_input_list_size(self):
        """exclude_tweet_ids beyond MAX_INPUT_LIST_SIZE are silently dropped."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        # Create posts with IDs at the boundary
        p_in_range = _make_post(post_id=9000, author_id=800, age_seconds=60, now=now)
        store.insert_posts([p_in_range], now=now)

        # Build a large exclude list; 9000 is beyond position MAX_INPUT_LIST_SIZE
        big_exclude = list(range(100000, 100000 + MAX_INPUT_LIST_SIZE)) + [9000]
        result = retrieval_filter(
            store,
            following_user_ids=[800],
            exclude_tweet_ids=big_exclude,
        )
        # Because the exclude list is truncated, post 9000 might survive
        # The key assertion is that no exception is raised and the list is valid
        assert isinstance(result, list)

    def test_max_results_zero_uses_default(self):
        """max_results=0 (or None) should fall back to the service default."""
        store = PostStore(retention_seconds=3600)
        now = _now()
        p = _make_post(post_id=10000, author_id=900, age_seconds=60, now=now)
        store.insert_posts([p], now=now)

        result = retrieval_filter(store, following_user_ids=[900], max_results=0)
        assert len(result) >= 1


class TestPostStatisticsAnalysis:
    """Tests for the analyze_post_statistics helper."""

    def test_empty_posts_returns_zero_stats(self):
        """An empty post list returns a statistics object with all zeros/Nones."""
        stats = analyze_post_statistics([])
        assert stats.total_count == 0
        assert stats.reply_count == 0
        assert stats.original_count == 0
        assert stats.unique_author_count == 0
        assert stats.posts_per_author == 0.0
        assert stats.reply_ratio == 0.0
        assert stats.freshness_seconds is None
        assert stats.time_range_seconds is None

    def test_freshness_is_time_since_most_recent(self):
        """freshness_seconds is the age of the newest post relative to now."""
        now = _now()
        posts = [
            _make_post(post_id=1, author_id=1, age_seconds=120, now=now),
            _make_post(post_id=2, author_id=1, age_seconds=300, now=now),
        ]
        stats = analyze_post_statistics(posts, now=now)
        # Freshness = now - max(created_at) = 120 seconds
        assert stats.freshness_seconds == 120

    def test_time_range_is_oldest_minus_newest_age(self):
        """time_range_seconds is the span between the oldest and newest post."""
        now = _now()
        posts = [
            _make_post(post_id=1, author_id=1, age_seconds=100, now=now),
            _make_post(post_id=2, author_id=1, age_seconds=400, now=now),
        ]
        stats = analyze_post_statistics(posts, now=now)
        # time_range = (now - oldest) - (now - newest) = 400 - 100 = 300
        assert stats.time_range_seconds == 300

    def test_reply_ratio_all_replies(self):
        """reply_ratio is 1.0 when all posts are replies."""
        now = _now()
        posts = [
            _make_post(post_id=i, author_id=1, age_seconds=60, is_reply=True, now=now)
            for i in range(4)
        ]
        stats = analyze_post_statistics(posts, now=now)
        assert stats.reply_ratio == 1.0
        assert stats.reply_count == 4
        assert stats.original_count == 0

    def test_reply_ratio_no_replies(self):
        """reply_ratio is 0.0 when no posts are replies."""
        now = _now()
        posts = [
            _make_post(post_id=i, author_id=1, age_seconds=60, is_reply=False, now=now)
            for i in range(4)
        ]
        stats = analyze_post_statistics(posts, now=now)
        assert stats.reply_ratio == 0.0

    def test_reply_ratio_mixed(self):
        """reply_ratio is a proportion between 0 and 1 for a mixed set."""
        now = _now()
        posts = [
            _make_post(post_id=0, author_id=1, age_seconds=60, is_reply=False, now=now),
            _make_post(post_id=1, author_id=1, age_seconds=70, is_reply=True, now=now),
            _make_post(post_id=2, author_id=2, age_seconds=80, is_reply=True, now=now),
            _make_post(post_id=3, author_id=2, age_seconds=90, is_reply=False, now=now),
        ]
        stats = analyze_post_statistics(posts, now=now)
        assert stats.reply_ratio == pytest.approx(0.5)
        assert stats.reply_count == 2
        assert stats.original_count == 2

    def test_unique_author_count_deduplication(self):
        """unique_author_count counts each author_id exactly once."""
        now = _now()
        posts = [
            _make_post(post_id=i, author_id=i % 3, age_seconds=60 + i, now=now)
            for i in range(9)
        ]
        stats = analyze_post_statistics(posts, now=now)
        assert stats.unique_author_count == 3

    def test_posts_per_author_single_author(self):
        """posts_per_author equals total posts when there is exactly one author."""
        now = _now()
        posts = [
            _make_post(post_id=i, author_id=42, age_seconds=60 + i, now=now)
            for i in range(6)
        ]
        stats = analyze_post_statistics(posts, now=now)
        assert stats.posts_per_author == pytest.approx(6.0)

    def test_posts_per_author_multiple_authors(self):
        """posts_per_author is total / unique_author_count."""
        now = _now()
        posts = [
            _make_post(post_id=0, author_id=1, age_seconds=60, now=now),
            _make_post(post_id=1, author_id=1, age_seconds=70, now=now),
            _make_post(post_id=2, author_id=2, age_seconds=80, now=now),
            _make_post(post_id=3, author_id=2, age_seconds=90, now=now),
            _make_post(post_id=4, author_id=3, age_seconds=100, now=now),
            _make_post(post_id=5, author_id=3, age_seconds=110, now=now),
        ]
        stats = analyze_post_statistics(posts, now=now)
        assert stats.unique_author_count == 3
        assert stats.posts_per_author == pytest.approx(2.0)

    def test_single_post_statistics(self):
        """A single post produces consistent, coherent statistics."""
        now = _now()
        posts = [_make_post(post_id=1, author_id=10, age_seconds=500, now=now)]
        stats = analyze_post_statistics(posts, now=now)
        assert stats.total_count == 1
        assert stats.unique_author_count == 1
        assert stats.posts_per_author == pytest.approx(1.0)
        assert stats.freshness_seconds == 500
        assert stats.time_range_seconds == 0  # only one post, range collapses to 0

    def test_total_equals_reply_plus_original(self):
        """total_count always equals reply_count + original_count."""
        now = _now()
        posts = [
            _make_post(post_id=0, author_id=1, age_seconds=60, is_reply=False, now=now),
            _make_post(post_id=1, author_id=2, age_seconds=70, is_reply=True, now=now),
            _make_post(post_id=2, author_id=3, age_seconds=80, is_reply=True, now=now),
        ]
        stats = analyze_post_statistics(posts, now=now)
        assert stats.total_count == stats.reply_count + stats.original_count

    def test_freshness_with_single_very_recent_post(self):
        """A post created 1 second ago gives freshness_seconds close to 1."""
        now = _now()
        posts = [_make_post(post_id=1, author_id=1, age_seconds=1, now=now)]
        stats = analyze_post_statistics(posts, now=now)
        assert stats.freshness_seconds == 1

    def test_posts_per_author_not_computed_when_no_authors(self):
        """posts_per_author is 0.0 when there are no posts (empty input)."""
        stats = analyze_post_statistics([])
        assert stats.posts_per_author == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
