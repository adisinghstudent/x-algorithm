"""End-to-end Grox task execution example.

Shows how to:
  1. Build a :class:`TaskPayload` (the unit of work, analogous to a corpus
     entry in ``phoenix/run_pipeline.py``).
  2. Dispatch it through the full Grox engine via
     :class:`~grox.plans.plan_master.PlanMaster`, which fans the payload out
     to every eligible :class:`~grox.plans.plan.Plan` in parallel and merges
     the results.
  3. Inspect the returned :class:`~grox.schedules.types.TaskResult`.

---------------------------------------------------------------------------
Architecture overview
---------------------------------------------------------------------------

The Grox content-understanding pipeline is built around three concepts that
mirror the retrieval / ranking split in Phoenix:

Task
  A single, focused unit of work — e.g. spam detection, category
  classification, or multimodal embedding — implemented as a subclass of
  :class:`~grox.tasks.task.Task`.  Each ``Task`` subclass exposes a class-
  method ``exec(ctx)`` that receives a :class:`~grox.schedules.types.TaskContext`
  (a thin wrapper around the payload) and returns a
  :class:`~grox.tasks.task.TaskResultCategory`.

Plan
  A directed-acyclic graph (DAG) of Tasks for one use-case, declared via
  ``TASKS`` (name → Task class) and ``TASK_DEPENDENCIES`` (name → set of
  prerequisite names).  :meth:`~grox.plans.plan.Plan.execute` runs all
  tasks concurrently, honouring dependency order via ``asyncio.Future``s,
  and rolls up a single :class:`~grox.schedules.types.TaskResult`.  A Plan
  only runs when the payload's ``eligibilities`` set contains its
  ``REQUIRED_ELIGIBILITY`` value.

Engine
  The production worker (``grox.engine.Engine``) pulls
  :class:`~grox.schedules.types.TaskPayload` objects from a shared multiprocess
  queue, calls :meth:`~grox.plans.plan_master.PlanMaster.exec`, and pushes
  :class:`~grox.schedules.types.TaskResult` objects back on the response
  queue.  For offline / scripted use you can call ``PlanMaster.exec``
  directly (this file does exactly that).

Available plans and their eligibility tags
------------------------------------------
- ``PlanInitialBanger``              → ``TaskEligibility.BANGER_INITIAL_SCREEN``
- ``PlanPostSafety``                 → ``TaskEligibility.POST_SAFETY``
- ``PlanSpamComment``                → ``TaskEligibility.SPAM_COMMENT``
- ``PlanPostEmbeddingWithSummary``   → ``TaskEligibility.POST_EMBEDDING_WITH_SUMMARY``
- ``PlanPostEmbeddingWithSummaryForReply`` → ``TaskEligibility.POST_EMBEDDING_WITH_SUMMARY_FOR_REPLY``
- ``PlanPostEmbeddingV5``            → ``TaskEligibility.MM_EMB_V5``
- ``PlanPostEmbeddingV5ForReply``    → ``TaskEligibility.MM_EMB_V5_FOR_REPLY``
- ``PlanReplyRanking``               → ``TaskEligibility.REPLY_RANKING``
- ``PlanSafetyPtos``                 → ``TaskEligibility.SAFETY_PTOS``

Usage (standalone)
------------------
    python -m grox.run_tasks --task spam_detection --post_id 1234567890

Usage (as a library)
--------------------
    import asyncio
    from grox.run_tasks import build_spam_comment_payload, run_task

    payload = build_spam_comment_payload(post_id="1234567890")
    result  = asyncio.run(run_task(payload))
    print(result)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
import uuid
from typing import Any

from grox.plans.plan_master import PlanMaster
from grox.schedules.types import (
    TaskEligibility,
    TaskPayload,
    TaskResult,
)

# ---------------------------------------------------------------------------
# Inline stub types — used only when the real grox.data_loaders.data_types
# models are not importable (e.g. running outside the full service environment).
# In production the real Pydantic models are always available.
# ---------------------------------------------------------------------------
try:
    from grox.data_loaders.data_types import Post, User  # type: ignore[import]

    _HAVE_REAL_MODELS = True
except ImportError:  # pragma: no cover
    from pydantic import BaseModel

    class User(BaseModel):  # type: ignore[no-redef]
        """Minimal stub for a post author."""

        id: str
        name: str = ""
        follower_count: int = 0
        following_count: int = 0
        verified: bool = False

    class Post(BaseModel):  # type: ignore[no-redef]
        """Minimal stub for a content post.

        In production this mirrors the Thrift/Strato schema.  For scripted
        use the fields below are sufficient to exercise every plan.
        """

        id: str
        text: str = ""
        user: User | None = None
        ancestors: list["Post"] = []
        lang: str = "en"
        created_at: int = 0  # epoch seconds

    _HAVE_REAL_MODELS = False


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Payload builders
# ---------------------------------------------------------------------------


def build_spam_comment_payload(
    post_id: str,
    post_text: str = "Sample reply text for spam detection.",
    author_follower_count: int = 50,
) -> TaskPayload:
    """Return a :class:`TaskPayload` configured for spam-comment detection.

    The ``SPAM_COMMENT`` eligibility tag causes
    :class:`~grox.plans.plan_spam_comment.PlanSpamComment` to activate.
    That plan runs (in dependency order):

    1. ``TaskSpamFilter``                   — early-exit if content is clearly
                                              not a reply
    2. ``TaskRateLimitReplySpamAnnotation`` — per-author rate-limiting gate
    3. ``TaskMediaHydration``               — attach media objects to the post
    4. ``TaskSpamDetection``                — Grok VLM classifier (spam / not)
    5. ``TaskWriteReplySpamManhattan``      — persist annotation
    6. ``TaskPublishKafka``                 — publish result event

    Args:
        post_id: Unique identifier of the post to analyse.
        post_text: Raw text of the post.
        author_follower_count: Follower count of the reply author (used to
            choose the low-follower classifier path).

    Returns:
        A ready-to-dispatch :class:`TaskPayload`.
    """
    author = User(id="user-001", follower_count=author_follower_count)
    post = Post(
        id=post_id,
        text=post_text,
        user=author,
        ancestors=[
            Post(
                id="root-post-001",
                text="Original post being replied to.",
                user=User(id="user-root", follower_count=author_follower_count),
            )
        ],
    )
    return TaskPayload(
        payload_id=str(uuid.uuid4()),
        post=post,
        eligibilities={TaskEligibility.SPAM_COMMENT},
    )


def build_post_safety_payload(
    post_id: str,
    post_text: str = "Sample post for safety classification.",
) -> TaskPayload:
    """Return a :class:`TaskPayload` configured for post-safety screening.

    The ``POST_SAFETY`` eligibility tag activates
    :class:`~grox.plans.plan_post_safety.PlanPostSafety`, which runs the
    Grok-based ``PostSafetyScreenDeluxe`` classifier, applies PTOS labels
    via ``TaskGrokUpaActionWithLabels``, and persists the annotation.

    Args:
        post_id: Unique identifier of the post.
        post_text: Raw text of the post.

    Returns:
        A ready-to-dispatch :class:`TaskPayload`.
    """
    author = User(id="user-002", follower_count=5000)
    post = Post(id=post_id, text=post_text, user=author)
    return TaskPayload(
        payload_id=str(uuid.uuid4()),
        post=post,
        eligibilities={TaskEligibility.POST_SAFETY},
    )


def build_category_classification_payload(
    post_id: str,
    post_text: str = "Breaking: major tech company announces new product.",
) -> TaskPayload:
    """Return a :class:`TaskPayload` configured for post-embedding with summary.

    Activates :class:`~grox.plans.plan_post_embedding_with_summary.PlanPostEmbeddingWithSummary`,
    which summarises the post and then generates a dense embedding for ANN
    retrieval.  This is the path used for out-of-network content
    understanding (topic/category signals).

    Args:
        post_id: Unique identifier of the post.
        post_text: Raw text of the post.

    Returns:
        A ready-to-dispatch :class:`TaskPayload`.
    """
    author = User(id="user-003", follower_count=20000)
    post = Post(id=post_id, text=post_text, user=author)
    return TaskPayload(
        payload_id=str(uuid.uuid4()),
        post=post,
        eligibilities={TaskEligibility.POST_EMBEDDING_WITH_SUMMARY},
    )


# ---------------------------------------------------------------------------
# Core runner
# ---------------------------------------------------------------------------


async def run_task(payload: TaskPayload) -> TaskResult:
    """Dispatch *payload* through the Grox engine and return the result.

    This bypasses the multiprocess ``Dispatcher`` / ``Engine`` loop and calls
    :meth:`~grox.plans.plan_master.PlanMaster.exec` directly, which is
    appropriate for scripted / offline use.  The execution model is otherwise
    identical to production:

    1. ``PlanMaster.exec`` fans the payload out to every registered ``Plan``
       in parallel using ``asyncio.gather``.
    2. Each ``Plan`` whose ``REQUIRED_ELIGIBILITY`` is present in
       ``payload.eligibilities`` runs its internal DAG of ``Task`` objects.
    3. Results are merged into a single :class:`~grox.schedules.types.TaskResult`.

    Args:
        payload: The task to execute.

    Returns:
        Merged :class:`~grox.schedules.types.TaskResult` from all eligible plans.
    """
    logger.info(
        "Dispatching task payload_id=%s eligibilities=%s",
        payload.payload_id,
        {e.value for e in payload.eligibilities},
    )
    start = time.perf_counter()
    result = await PlanMaster.exec(payload)
    elapsed = time.perf_counter() - start
    logger.info(
        "Task finished payload_id=%s success=%s elapsed=%.3fs",
        payload.payload_id,
        result.success,
        elapsed,
    )
    return result


def print_result(result: TaskResult) -> None:
    """Pretty-print a :class:`~grox.schedules.types.TaskResult` to stdout.

    Mirrors the ranked-score table printed by ``phoenix/run_pipeline.py``.
    """
    elapsed_ms = (result.task_finished_at - result.task_started_at) * 1000
    print(f"\n=== Grox Task Result ===")
    print(f"  payload_id : {result.task.payload_id}")
    print(f"  success    : {result.success}")
    print(f"  elapsed_ms : {elapsed_ms:.1f}")
    if result.error:
        print(f"  error      : {result.error}")
    if result.reason:
        print(f"  reason     : {result.reason}")

    if result.content_categories:
        print(f"  content_categories ({len(result.content_categories)}):")
        for cat in result.content_categories:
            mark = "✓" if cat.positive else "✗"
            print(f"    [{mark}] {cat.category.value}  score={cat.score:.4f}")
    else:
        print("  content_categories : (none)")

    if result.multimodal_post_embedding is not None:
        emb = result.multimodal_post_embedding
        print(f"  embedding  : dim={len(emb)}  norm={sum(v * v for v in emb) ** 0.5:.4f}")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

_TASK_MAP = {
    "spam_detection": build_spam_comment_payload,
    "post_safety": build_post_safety_payload,
    "category_classification": build_category_classification_payload,
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a Grox content-understanding task from the command line.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--task",
        choices=list(_TASK_MAP),
        default="spam_detection",
        help=(
            "Which task plan to execute. "
            "'spam_detection' → PlanSpamComment, "
            "'post_safety' → PlanPostSafety, "
            "'category_classification' → PlanPostEmbeddingWithSummary.  "
            "Default: spam_detection."
        ),
    )
    parser.add_argument(
        "--post_id",
        default="1234567890",
        help="Post ID to use for the sample payload.  Default: 1234567890.",
    )
    parser.add_argument(
        "--post_text",
        default=None,
        help=(
            "Override the sample post text.  "
            "If omitted a sensible default is used per task type."
        ),
    )
    parser.add_argument(
        "--json",
        dest="output_json",
        action="store_true",
        help="Emit the TaskResult as JSON instead of the human-readable table.",
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Python logging level.  Default: INFO.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry-point.

    Example::

        # Run spam detection on a sample post
        python -m grox.run_tasks --task spam_detection --post_id 9876543210

        # Run post-safety screening and emit JSON
        python -m grox.run_tasks --task post_safety --json

        # Run category classification with custom text
        python -m grox.run_tasks --task category_classification \
            --post_text "Scientists discover new exoplanet."
    """
    args = _parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        stream=sys.stderr,
    )

    builder = _TASK_MAP[args.task]
    kwargs: dict[str, Any] = {"post_id": args.post_id}
    if args.post_text is not None:
        kwargs["post_text"] = args.post_text

    payload = builder(**kwargs)
    result = asyncio.run(run_task(payload))

    if args.output_json:
        print(result.model_dump_json(indent=2))
    else:
        print_result(result)


if __name__ == "__main__":
    main()
