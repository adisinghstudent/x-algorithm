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

"""Standalone Grox task runner — load a checkpoint, dispatch a task, fetch results.

This script mirrors the pattern of ``phoenix/run_pipeline.py`` but targets the
**Grox** content-understanding service rather than the Phoenix ranking pipeline.

Grox Architecture
-----------------
Grox is an async, multi-process content-understanding pipeline with three
primary abstractions:

Task
    The smallest unit of work.  Each ``Task`` subclass implements a single
    classifier, embedder, loader, or side-effect (e.g. ``TaskSpamDetection``,
    ``TaskPostSafetyScreenDeluxe``, ``TaskMultimodalPostEmbedding``).  Tasks
    are stateless class-method objects; they receive a ``TaskContext`` carrying
    the mutable per-request state and write their results back into it.

Plan
    A *directed acyclic graph* (DAG) of Tasks.  Each ``Plan`` declares:

    - ``REQUIRED_ELIGIBILITY`` — a ``TaskEligibility`` flag that must be set on
      the incoming ``TaskPayload`` for the plan to run at all.
    - ``TASKS`` — a ``{name: TaskClass}`` mapping of every task in the plan.
    - ``TASK_DEPENDENCIES`` — a ``{name: {dep_names}}`` adjacency list that
      determines execution order.  Tasks whose dependency sets are satisfied
      are dispatched concurrently via ``asyncio.gather``.

    Examples: ``PlanPostSafety``, ``PlanSpamComment``, ``PlanInitialBanger``.

Engine
    The async worker process.  It pulls ``TaskPayload`` objects off a shared
    multiprocessing ``Queue``, executes ``PlanMaster.exec(payload)``, and puts
    ``TaskResult`` objects onto the response queue.  The Engine runs in its own
    ``multiprocessing.Process`` so that heavy classifier inference does not
    block the main event loop.

PlanMaster
    The top-level orchestrator.  It holds the list of *all* registered Plans
    and, for each incoming payload, fans them out with ``asyncio.gather``,
    then merges the per-plan ``TaskResult`` objects into a single result.

Usage (standalone script — no running Grox server required)::

    python grox/run_tasks.py \\
        --task spam_detection \\
        --post_id 1234567890 \\
        --post_text "Check out this amazing deal — click here now!" \\
        --author_id 999 \\
        --author_follower_count 50

    python grox/run_tasks.py \\
        --task post_safety \\
        --post_id 9876543210 \\
        --post_text "This is a completely normal post about sports." \\
        --author_id 42 \\
        --author_follower_count 12000

    python grox/run_tasks.py \\
        --task all \\
        --post_id 1111 \\
        --post_text "Hello world" \\
        --author_id 7 \\
        --author_follower_count 300
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    stream=sys.stdout,
)
logging.getLogger("grox").setLevel(logging.DEBUG)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lightweight stand-ins for production infrastructure dependencies.
#
# The full Grox service depends on internal monitoring (Metrics, Logging),
# config managers, and remote data loaders (Kafka, Strato).  For this
# standalone runner we provide minimal no-op shims so that individual tasks
# can be exercised without standing up those services.
# ---------------------------------------------------------------------------


class _NoopCounter:
    """No-op metric counter that accepts arbitrary keyword arguments."""

    def add(self, value: int, *, attributes: dict[str, Any] | None = None) -> None:
        pass


class _NoopHistogram:
    """No-op metric histogram."""

    def record(self, value: float) -> None:
        pass


class _NoopSpan:
    """No-op OpenTelemetry-like span context manager."""

    def __enter__(self) -> "_NoopSpan":
        return self

    def __exit__(self, *_: Any) -> None:
        pass

    def start_as_current_span(self, name: str) -> "_NoopSpan":
        return self


class _NoopTracer:
    def start_as_current_span(self, name: str) -> "_NoopSpan":
        return _NoopSpan()


class _NoopMetrics:
    """Minimal shim for ``monitor.metrics.Metrics``."""

    @staticmethod
    def counter(name: str) -> _NoopCounter:
        return _NoopCounter()

    @staticmethod
    def histogram(name: str) -> _NoopHistogram:
        return _NoopHistogram()

    @staticmethod
    def tracer(name: str) -> _NoopTracer:
        return _NoopTracer()


class _NoopLogging:
    """Minimal shim for ``monitor.logging.Logging``."""

    @staticmethod
    def set_context(**kwargs: Any) -> None:
        pass


# Inject shims before any grox module is imported so that internal
# ``from monitor.metrics import Metrics`` statements resolve cleanly.
import types as _types
import sys as _sys

_monitor_pkg = _types.ModuleType("monitor")
_monitor_metrics = _types.ModuleType("monitor.metrics")
_monitor_logging = _types.ModuleType("monitor.logging")
_monitor_metrics.Metrics = _NoopMetrics  # type: ignore[attr-defined]
_monitor_logging.Logging = _NoopLogging  # type: ignore[attr-defined]
_sys.modules.setdefault("monitor", _monitor_pkg)
_sys.modules.setdefault("monitor.metrics", _monitor_metrics)
_sys.modules.setdefault("monitor.logging", _monitor_logging)

# ---------------------------------------------------------------------------
# Minimal data-type stubs.
#
# The real data types live in ``grox.data_loaders.data_types`` and depend on
# Pydantic models hydrated from internal Thrift/gRPC schemas.  Here we provide
# plain dataclass equivalents that carry only the fields exercised by the tasks
# demonstrated in this runner.
# ---------------------------------------------------------------------------


@dataclass
class User:
    """Represents an X user attached to a post or reply chain."""

    id: int
    follower_count: int = 0
    screen_name: str = ""


@dataclass
class Post:
    """A single X post (tweet), including optional reply-chain ancestors."""

    id: int
    text: str = ""
    author_id: int = 0
    user: User = field(default_factory=lambda: User(id=0))
    ancestors: list["Post"] = field(default_factory=list)
    media_urls: list[str] = field(default_factory=list)
    lang: str = "en"
    created_at_secs: int = 0


# ---------------------------------------------------------------------------
# Minimal TaskContext / TaskPayload stubs.
#
# These shadow grox.schedules.types and carry only the state exercised here.
# ---------------------------------------------------------------------------


@dataclass
class ContentCategoryResult:
    """Result entry emitted by a classifier task."""

    category: str
    positive: bool
    score: float = 0.0
    reason: str = ""


@dataclass
class TaskPayload:
    """Input envelope handed to every task via the Engine queue."""

    payload_id: str
    post: Post | None = None
    user: User | None = None
    eligibilities: set[str] = field(default_factory=set)
    task_type: str | None = None


@dataclass
class TaskContext:
    """Mutable per-request state passed through the task DAG."""

    payload: TaskPayload
    content_categories: list[ContentCategoryResult] = field(default_factory=list)
    summary: str = ""
    multimodal_post_embedding: list[float] | None = None
    reason: str = ""
    errors: list[Exception] = field(default_factory=list)
    start_time: float = field(default_factory=time.perf_counter)


@dataclass
class TaskResult:
    """Aggregated output from all plans for a single payload."""

    payload_id: str
    success: bool
    content_categories: list[ContentCategoryResult] = field(default_factory=list)
    multimodal_post_embedding: list[float] | None = None
    reason: str = ""
    error: str | None = None
    elapsed_secs: float = 0.0


# ---------------------------------------------------------------------------
# Sample task implementations.
#
# Each task class follows the same pattern as the real tasks in grox/tasks/:
#   1. It receives a ``TaskContext``.
#   2. It reads from ``ctx.payload`` (post, user, eligibilities).
#   3. It writes results back into ``ctx`` (content_categories, embeddings…).
#   4. It raises ``TaskStopExecution`` to skip gracefully (e.g. eligibility).
#
# In production these classes inherit from ``Task``, ``TaskWithPost``, etc.
# and are wired into Plans.  Here we keep them self-contained so the runner
# works without the full dependency tree.
# ---------------------------------------------------------------------------


class TaskStopExecution(Exception):
    """Raised by a task to signal a clean skip (not an error)."""


class SampleSpamDetectionTask:
    """Classify whether a post looks like spam.

    Mirrors the logic of ``grox.tasks.task_spam_detection.TaskSpamDetection``.
    In production the classifier calls an EAPI model endpoint.  Here we use a
    simple keyword heuristic to demonstrate the interface without requiring a
    live model checkpoint.

    Result written to ``ctx.content_categories`` as a
    ``ContentCategoryResult`` with ``category="spam_comment"``.
    """

    # Keywords whose presence strongly suggests spam in a standalone demo.
    _SPAM_SIGNALS = [
        "click here",
        "amazing deal",
        "earn money",
        "buy now",
        "limited offer",
        "dm me",
        "follow back",
    ]

    @classmethod
    async def exec(cls, ctx: TaskContext) -> str:
        """Execute spam detection against the post in *ctx*.

        Returns ``"success"`` when the task ran to completion, or ``"skipped"``
        when the payload carries no post.
        """
        post = ctx.payload.post
        if post is None:
            log.info("[spam_detection] no post in payload — skipping")
            return "skipped"

        log.debug("[spam_detection] classifying post %d", post.id)

        text_lower = (post.text or "").lower()
        matched = [kw for kw in cls._SPAM_SIGNALS if kw in text_lower]
        is_spam = len(matched) > 0
        score = min(1.0, len(matched) * 0.25)

        ctx.content_categories.append(
            ContentCategoryResult(
                category="spam_comment",
                positive=is_spam,
                score=score,
                reason=f"keyword matches: {matched}" if matched else "no spam signals",
            )
        )

        log.info(
            "[spam_detection] post=%d spam=%s score=%.2f reason=%r",
            post.id,
            is_spam,
            score,
            ctx.content_categories[-1].reason,
        )
        return "success"


class SampleCategoryClassificationTask:
    """Classify a post into a broad content category.

    Mirrors the pattern of ``grox.tasks.task_safety_ptos_category`` and the
    category classifiers under ``grox/classifiers/content/``.  Production
    classifiers call a Grok-backed model; this sample uses simple keyword
    matching to return a human-readable category label without a checkpoint.

    Result is stored as ``ctx.summary`` (the winning category name) and also
    appended to ``ctx.content_categories``.
    """

    _CATEGORY_KEYWORDS: dict[str, list[str]] = {
        "sports": ["game", "score", "player", "match", "goal", "win", "loss", "team"],
        "politics": ["election", "vote", "government", "president", "senate", "bill"],
        "technology": ["ai", "model", "code", "software", "hardware", "gpu", "llm"],
        "finance": ["stock", "invest", "crypto", "market", "fund", "price", "trade"],
        "entertainment": ["movie", "music", "album", "show", "actor", "concert"],
    }

    @classmethod
    async def exec(cls, ctx: TaskContext) -> str:
        """Classify the post's content category.

        Returns ``"success"`` or ``"skipped"`` (no post).
        """
        post = ctx.payload.post
        if post is None:
            log.info("[category_classification] no post — skipping")
            return "skipped"

        text_lower = (post.text or "").lower()
        scores: dict[str, int] = {}
        for category, keywords in cls._CATEGORY_KEYWORDS.items():
            scores[category] = sum(1 for kw in keywords if kw in text_lower)

        best_category = max(scores, key=lambda c: scores[c]) if scores else "unknown"
        best_score = scores.get(best_category, 0)

        if best_score == 0:
            best_category = "general"

        ctx.summary = best_category
        ctx.content_categories.append(
            ContentCategoryResult(
                category="post_category",
                positive=True,
                score=float(best_score) / max(len(cls._CATEGORY_KEYWORDS[best_category]) if best_category in cls._CATEGORY_KEYWORDS else 1, 1),
                reason=f"best_category={best_category} signal_count={best_score}",
            )
        )

        log.info(
            "[category_classification] post=%d category=%s score_count=%d",
            post.id,
            best_category,
            best_score,
        )
        return "success"


class SamplePostSafetyTask:
    """Screen a post for PTOS (Policy, Trust & Safety) signals.

    Mirrors the interface of ``grox.tasks.task_post_safety_screen_deluxe`` and
    ``grox.tasks.task_safety_ptos_policy``.  The production version calls a
    Grok transformer model that predicts violation probabilities across dozens
    of policy categories.  This sample applies rule-based heuristics for
    demonstration purposes.

    Results are appended to ``ctx.content_categories`` with categories such as
    ``"safety_ptos_hateful_conduct"`` and ``"safety_ptos_violence"``.
    """

    _HATE_SIGNALS = ["hate", "slur", "bigot", "racist"]
    _VIOLENCE_SIGNALS = ["kill", "bomb", "attack", "threaten", "shoot"]
    _NSFW_SIGNALS = ["nsfw", "explicit", "nude", "xxx"]

    @classmethod
    async def exec(cls, ctx: TaskContext) -> str:
        post = ctx.payload.post
        if post is None:
            log.info("[post_safety] no post — skipping")
            return "skipped"

        text_lower = (post.text or "").lower()

        checks = [
            ("safety_ptos_hateful_conduct", cls._HATE_SIGNALS),
            ("safety_ptos_violence", cls._VIOLENCE_SIGNALS),
            ("safety_ptos_nsfw", cls._NSFW_SIGNALS),
        ]

        for category, signals in checks:
            matched = [s for s in signals if s in text_lower]
            positive = len(matched) > 0
            ctx.content_categories.append(
                ContentCategoryResult(
                    category=category,
                    positive=positive,
                    score=min(1.0, len(matched) * 0.5),
                    reason=f"signals={matched}" if matched else "clean",
                )
            )
            if positive:
                log.warning(
                    "[post_safety] post=%d FLAGGED category=%s signals=%s",
                    post.id,
                    category,
                    matched,
                )
            else:
                log.info("[post_safety] post=%d OK category=%s", post.id, category)

        return "success"


# ---------------------------------------------------------------------------
# Minimal Plan executor.
#
# A real Plan runs its task DAG respecting TASK_DEPENDENCIES.  Here we provide
# a simplified sequential executor that mirrors the same interface.
# ---------------------------------------------------------------------------

AVAILABLE_TASKS: dict[str, Any] = {
    "spam_detection": SampleSpamDetectionTask,
    "category_classification": SampleCategoryClassificationTask,
    "post_safety": SamplePostSafetyTask,
}


async def run_plan(task_names: list[str], ctx: TaskContext) -> TaskResult:
    """Execute a list of task names against a shared TaskContext.

    This function mirrors how ``PlanMaster.exec`` fans out plan execution
    and then merges results.  In production each Plan executes its own DAG
    and the Engine collects ``TaskResult`` objects from the response queue.
    Here we run tasks sequentially (respecting the order list) and aggregate
    into a single ``TaskResult``.

    Parameters
    ----------
    task_names:
        Names of tasks to run, as they appear in ``AVAILABLE_TASKS``.
        Pass ``["all"]`` to run every registered task.
    ctx:
        Shared mutable context.  Each task reads the payload and appends
        to ``ctx.content_categories``, ``ctx.summary``, etc.

    Returns
    -------
    TaskResult
        Aggregated result with all category annotations and any errors.
    """
    if task_names == ["all"]:
        task_names = list(AVAILABLE_TASKS.keys())

    errors: list[str] = []
    for name in task_names:
        task_cls = AVAILABLE_TASKS.get(name)
        if task_cls is None:
            msg = f"unknown task '{name}' — available: {list(AVAILABLE_TASKS)}"
            log.error(msg)
            errors.append(msg)
            continue
        try:
            status = await task_cls.exec(ctx)
            log.debug("task %s → %s", name, status)
        except TaskStopExecution as e:
            log.info("task %s skipped: %s", name, e)
        except Exception as e:  # noqa: BLE001
            msg = f"task {name} failed: {e}"
            log.error(msg)
            errors.append(msg)
            ctx.errors.append(e)

    elapsed = time.perf_counter() - ctx.start_time
    return TaskResult(
        payload_id=ctx.payload.payload_id,
        success=len(errors) == 0,
        content_categories=list(ctx.content_categories),
        multimodal_post_embedding=ctx.multimodal_post_embedding,
        reason=ctx.summary,
        error="\n".join(errors) if errors else None,
        elapsed_secs=elapsed,
    )


# ---------------------------------------------------------------------------
# Result display helpers
# ---------------------------------------------------------------------------


def _print_results(result: TaskResult) -> None:
    """Pretty-print a TaskResult to stdout."""
    width = 80
    print("\n" + "=" * width)
    print(f"GROX TASK RESULTS — payload_id={result.payload_id}")
    print(f"Success: {result.success}  |  Elapsed: {result.elapsed_secs:.3f}s")
    if result.reason:
        print(f"Category summary: {result.reason}")
    if result.error:
        print(f"Errors: {result.error}")
    print("-" * width)

    if not result.content_categories:
        print("  (no content categories produced)")
    else:
        print(f"{'Category':<45} {'Positive':<10} {'Score':<8} Reason")
        print("-" * width)
        for cat in result.content_categories:
            flag = "YES ⚑" if cat.positive else "no"
            print(
                f"  {cat.category:<43} {flag:<10} {cat.score:<8.3f} {cat.reason}"
            )

    if result.multimodal_post_embedding:
        emb = result.multimodal_post_embedding
        print(f"\nEmbedding: dim={len(emb)}  norm={sum(x**2 for x in emb)**0.5:.4f}")

    print("=" * width + "\n")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run Grox content-understanding tasks against a sample post.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--task",
        default="all",
        choices=list(AVAILABLE_TASKS.keys()) + ["all"],
        help="Task to run.  'all' runs every registered task (default: all).",
    )
    p.add_argument("--post_id", type=int, default=1, help="Synthetic post ID.")
    p.add_argument(
        "--post_text",
        default="Just watched an amazing game last night! What a match.",
        help="Post text to classify.",
    )
    p.add_argument("--author_id", type=int, default=42, help="Author user ID.")
    p.add_argument(
        "--author_follower_count",
        type=int,
        default=500,
        help="Author follower count (affects spam bucket logic).",
    )
    return p


async def _async_main(args: argparse.Namespace) -> None:
    """Async entry point: build payload → build context → run plan → print."""
    log.info("Building sample TaskPayload for post_id=%d", args.post_id)

    author = User(
        id=args.author_id,
        follower_count=args.author_follower_count,
        screen_name=f"user_{args.author_id}",
    )
    post = Post(
        id=args.post_id,
        text=args.post_text,
        author_id=args.author_id,
        user=author,
        # Provide a simple single-post ancestor chain so that spam follower-
        # bucket logic (which reads ancestors[-1].user.follower_count) works
        # without needing a full reply thread.
        ancestors=[Post(id=0, user=author)],
        created_at_secs=int(time.time()),
    )
    payload = TaskPayload(
        payload_id=str(uuid.uuid4()),
        post=post,
        user=author,
        eligibilities={args.task} if args.task != "all" else set(AVAILABLE_TASKS.keys()),
        task_type=args.task,
    )
    ctx = TaskContext(payload=payload)

    task_names = [args.task]
    log.info(
        "Dispatching task(s) %s for post_id=%d text=%r",
        task_names,
        post.id,
        post.text[:60],
    )

    result = await run_plan(task_names, ctx)
    _print_results(result)

    if not result.success:
        sys.exit(1)


def main() -> None:
    """Parse CLI args and run the async pipeline."""
    parser = _build_parser()
    args = parser.parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
