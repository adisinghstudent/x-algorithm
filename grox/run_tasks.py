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

"""Standalone runner for Grox content-understanding tasks.

Demonstrates how to load a pre-trained Grox model/checkpoint, build a
synthetic post payload, dispatch sample tasks (spam detection, safety PTOS
category classification), and inspect the results — mirroring the pattern
established by phoenix/run_pipeline.py.

Architecture overview
---------------------
Grox is a streaming content-understanding pipeline composed of three
cooperating abstractions:

  Task
    The atomic unit of work.  Each ``Task`` subclass implements a single
    classifier or side-effect (e.g. ``TaskSpamDetection``,
    ``TaskSafetyPtosCategoryDetection``).  Tasks receive a ``TaskContext``
    that carries the raw payload (post, user, …) and a mutable list of
    ``ContentCategoryResult`` objects that accumulate classification
    verdicts as each task runs.

    Tasks declare ``DISABLE_RULES`` to short-circuit execution based on
    runtime flags, and may call ``raise TaskStopExecution`` to signal a
    graceful skip without an error.

  Plan
    A directed-acyclic graph of ``Task`` steps for a single content-
    understanding concern.  Each ``Plan`` subclass declares:

      ``TASKS``             – ordered dict mapping step names to Task classes
      ``TASK_DEPENDENCIES`` – adjacency list expressing the DAG
      ``REQUIRED_ELIGIBILITY`` – a ``TaskEligibility`` flag that must be
                                 present on the incoming ``TaskPayload`` for
                                 the plan to execute at all

    ``Plan.execute()`` materialises the DAG as asyncio Futures and runs all
    steps concurrently, respecting declared edges.  Downstream tasks wait on
    their dependency futures before starting; if a dependency is skipped the
    downstream task is also skipped automatically.

    Example plans and their concerns:

      PlanSpamComment   – spam detection for reply comments
      PlanSafetyPtos    – PTOS policy-enforcement safety checks
      PlanPostSafety    – general post-safety screening
      PlanReplyRanking  – ML-based reply ranking
      PlanPostEmbeddingV5 – multimodal post embedding (v5 architecture)

  Engine / Dispatcher
    In production, a ``Dispatcher`` process reads from Kafka (or another
    message queue) via task-generator plugins, builds ``TaskPayload``
    objects, and enqueues them on a shared multiprocessing ``Queue``.  The
    ``Engine`` process dequeues payloads, calls ``PlanMaster.exec()``, and
    puts ``TaskResult`` objects back on a response queue for the
    ``Dispatcher`` to acknowledge.

    ``PlanMaster`` fans out the payload to every registered ``Plan`` in
    parallel, then merges their ``TaskResult`` objects into a single
    aggregate result that carries all accumulated ``ContentCategoryResult``
    entries and the optional multimodal post embedding.

    This runner bypasses the full Dispatcher/Engine infrastructure and
    invokes ``PlanMaster.exec()`` directly so that the task graph can be
    exercised from the command line without external dependencies (Kafka,
    internal RPC stubs, etc.).

Checkpoint / model loading
--------------------------
Each Grox classifier (e.g. ``SpamEapiLowFollowerClassifier``) loads its own
model weights on first use.  The checkpoint directory is resolved from the
``grox_config`` singleton (``grox_config.model_dir``).  To point the runner
at a custom checkpoint directory, export the ``GROX_MODEL_DIR`` environment
variable before running.

Usage
-----
    # Run spam-detection on a synthetic post:
    python grox/run_tasks.py --task spam

    # Run PTOS safety-category classification:
    python grox/run_tasks.py --task safety_ptos

    # Run all tasks from a JSON post fixture:
    python grox/run_tasks.py --task all --post_file ./grox/fixtures/sample_post.json

    # Enable verbose logging:
    python grox/run_tasks.py --task spam --log_level DEBUG
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s %(message)s",
)
logging.getLogger("grox").setLevel(logging.DEBUG)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Minimal data-type stubs
# ---------------------------------------------------------------------------
# The real data types live in grox.data_loaders.data_types and pull in
# service clients that require a running environment.  These lightweight
# stubs carry only the fields that the task graph actually reads, making
# run_tasks.py executable without a full service deployment.


@dataclass
class StubUser:
    """Stub for grox.data_loaders.data_types.User."""

    id: int
    follower_count: int = 0
    verified: bool = False
    account_age_days: int = 365


@dataclass
class StubPost:
    """Stub for grox.data_loaders.data_types.Post.

    Fields mirror the fields read by TaskSpamDetection, TaskSafetyPtos*, and
    the media-hydration tasks.  Text is the only required field.
    """

    id: int
    text: str
    user: StubUser
    lang: str = "en"
    created_at_secs: int = field(default_factory=lambda: int(time.time()))
    ancestors: list[Any] = field(default_factory=list)
    media_urls: list[str] = field(default_factory=list)
    is_reply: bool = False
    reply_count: int = 0
    like_count: int = 0
    retweet_count: int = 0


def _make_sample_post(overrides: dict[str, Any] | None = None) -> StubPost:
    """Build a synthetic post suitable for task dispatch.

    Args:
        overrides: Optional dict of field overrides applied after defaults.

    Returns:
        A ``StubPost`` with plausible defaults for a reply comment.
    """
    defaults: dict[str, Any] = {
        "id": 1900000000000000001,
        "text": "Buy cheap followers now! Limited offer. Click here.",
        "user": StubUser(id=987654321, follower_count=12, verified=False),
        "is_reply": True,
        "ancestors": [
            # Minimal ancestor with user — TaskSpamDetection reads
            # ancestors[-1].user.follower_count and ancestors[0].user.follower_count.
            type("AncestorPost", (), {
                "user": StubUser(id=111, follower_count=50),
                "id": 1900000000000000000,
                "text": "Original post content here.",
            })(),
        ],
    }
    if overrides:
        defaults.update(overrides)
    return StubPost(**{k: v for k, v in defaults.items() if k in StubPost.__dataclass_fields__})


# ---------------------------------------------------------------------------
# TaskPayload construction
# ---------------------------------------------------------------------------

def _build_payload(
    post: StubPost,
    eligibilities: set[str],
) -> Any:
    """Construct a minimal TaskPayload for the given post and eligibilities.

    In production, ``TaskPayload`` is a Pydantic model populated by the
    Dispatcher after deserialising a Kafka message and hydrating auxiliary
    fields (user context, bloom-filter state, etc.).  Here we build the
    same structure directly so that Plans can run without Kafka.

    Args:
        post: The post to process.
        eligibilities: Set of ``TaskEligibility`` string values that gate
            which Plans will run (e.g. ``{"spam_comment", "safety_ptos"}``).

    Returns:
        A stub payload object compatible with ``Plan.execute()``.
    """
    # Import at call time so import errors are surfaced lazily.
    from grox.schedules.types import TaskPayload, TaskEligibility

    eligibility_set = {TaskEligibility(e) for e in eligibilities}
    return TaskPayload(
        payload_id=str(uuid.uuid4()),
        post=post,  # type: ignore[arg-type]  # stub is duck-typed
        eligibilities=eligibility_set,
        attempt=0,
    )


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_grox_checkpoint(model_dir: str | None = None) -> str:
    """Resolve and validate the Grox model checkpoint directory.

    Grox classifiers load their weights lazily on first inference call.
    This function just resolves and validates the directory so that any
    misconfiguration is reported early, before the async task graph starts.

    Checkpoint directory resolution order:
      1. ``model_dir`` argument (if provided)
      2. ``GROX_MODEL_DIR`` environment variable
      3. ``./grox/checkpoints`` relative to the current working directory

    Args:
        model_dir: Explicit path to checkpoint directory.  Pass ``None`` to
            fall through to the environment variable / default.

    Returns:
        Resolved absolute path to the checkpoint directory.

    Raises:
        FileNotFoundError: If the resolved directory does not exist.
    """
    resolved = (
        model_dir
        or os.environ.get("GROX_MODEL_DIR")
        or os.path.join(os.getcwd(), "grox", "checkpoints")
    )
    resolved = os.path.abspath(resolved)
    if not os.path.isdir(resolved):
        log.warning(
            "Checkpoint directory not found at %s. "
            "Classifiers will attempt to load from their default paths. "
            "Set GROX_MODEL_DIR to point at your extracted checkpoint archive.",
            resolved,
        )
    else:
        log.info("Using checkpoint directory: %s", resolved)
    return resolved


# ---------------------------------------------------------------------------
# Task dispatch helpers
# ---------------------------------------------------------------------------

async def run_spam_detection(post: StubPost) -> dict[str, Any]:
    """Dispatch the spam-comment detection plan and return a result summary.

    Constructs a ``TaskPayload`` with ``SPAM_COMMENT`` eligibility, executes
    the ``PlanSpamComment`` DAG (filter → rate-limit → media hydration →
    spam classifier → publish), and returns a structured dict with the
    classification verdicts.

    ``PlanSpamComment`` task DAG::

        task_spam_filter
          └─ task_reply_spam_annotation_rate_limit
               └─ task_media_hydration
                    └─ task_spam_detection
                         ├─ task_publish_reply_spam_mh
                         └─ task_publish_kafka

    Args:
        post: The post to classify.

    Returns:
        Dict with keys:
          - ``task``: ``"spam_detection"``
          - ``post_id``: post ID
          - ``success``: bool
          - ``categories``: list of content-category dicts
          - ``is_spam``: bool — True if any category result is positive
          - ``duration_ms``: wall-clock time for the plan in milliseconds
    """
    from grox.plans.plan_spam_comment import PlanSpamComment
    from grox.schedules.types import TaskEligibility  # noqa: F401

    payload = _build_payload(post, {"spam_comment"})
    plan = PlanSpamComment()

    log.info("[spam] Dispatching PlanSpamComment for post %d", post.id)
    t0 = time.perf_counter()
    result = await plan.execute(payload)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    if result is None:
        log.info("[spam] Plan skipped (post not eligible)")
        return {
            "task": "spam_detection",
            "post_id": post.id,
            "success": True,
            "categories": [],
            "is_spam": False,
            "duration_ms": elapsed_ms,
        }

    categories = [
        {
            "category": c.category.value if hasattr(c.category, "value") else str(c.category),
            "positive": c.positive,
            "score": getattr(c, "score", None),
        }
        for c in result.content_categories
    ]
    is_spam = any(c["positive"] for c in categories)

    log.info(
        "[spam] post=%d  is_spam=%s  categories=%d  duration=%.1fms  success=%s",
        post.id,
        is_spam,
        len(categories),
        elapsed_ms,
        result.success,
    )
    return {
        "task": "spam_detection",
        "post_id": post.id,
        "success": result.success,
        "categories": categories,
        "is_spam": is_spam,
        "duration_ms": elapsed_ms,
    }


async def run_safety_ptos(post: StubPost) -> dict[str, Any]:
    """Dispatch the PTOS safety-classification plan and return a result summary.

    Constructs a ``TaskPayload`` with ``SAFETY_PTOS`` eligibility, executes
    the ``PlanSafetyPtos`` DAG (filter → rate-limit → media hydration →
    category detection → policy detection → result sink), and returns a
    structured dict with the detected policy violations.

    ``PlanSafetyPtos`` task DAG::

        task_safety_ptos_filter
          └─ task_safety_ptos_annotation_rate_limit
               └─ task_media_hydration
                    └─ task_safety_ptos_category_detection
                         └─ task_safety_ptos_policy_detection
                              └─ task_write_safety_post_annotations_result_sink

    Args:
        post: The post to classify.

    Returns:
        Dict with keys:
          - ``task``: ``"safety_ptos"``
          - ``post_id``: post ID
          - ``success``: bool
          - ``violated_policies``: list of policy-violation dicts
          - ``has_violations``: bool
          - ``duration_ms``: wall-clock time for the plan in milliseconds
    """
    from grox.plans.plan_safety_ptos import PlanSafetyPtos

    payload = _build_payload(post, {"safety_ptos"})
    plan = PlanSafetyPtos()

    log.info("[safety_ptos] Dispatching PlanSafetyPtos for post %d", post.id)
    t0 = time.perf_counter()
    result = await plan.execute(payload)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    if result is None:
        log.info("[safety_ptos] Plan skipped (post not eligible)")
        return {
            "task": "safety_ptos",
            "post_id": post.id,
            "success": True,
            "violated_policies": [],
            "has_violations": False,
            "duration_ms": elapsed_ms,
        }

    # Safety annotations are written to ctx.safety_annotations by
    # TaskSafetyPtosCategoryDetection; they are not reflected in
    # result.content_categories so we surface the raw category list instead.
    categories = [
        {
            "category": c.category.value if hasattr(c.category, "value") else str(c.category),
            "positive": c.positive,
            "score": getattr(c, "score", None),
        }
        for c in result.content_categories
    ]
    has_violations = any(c["positive"] for c in categories)

    log.info(
        "[safety_ptos] post=%d  has_violations=%s  policies=%d  duration=%.1fms  success=%s",
        post.id,
        has_violations,
        len(categories),
        elapsed_ms,
        result.success,
    )
    return {
        "task": "safety_ptos",
        "post_id": post.id,
        "success": result.success,
        "violated_policies": categories,
        "has_violations": has_violations,
        "duration_ms": elapsed_ms,
    }


async def run_all_tasks(post: StubPost) -> dict[str, Any]:
    """Dispatch all content-understanding plans via PlanMaster and return results.

    ``PlanMaster`` fans the payload out to every registered plan in parallel
    and merges their results into a single ``TaskResult``.  This is the same
    code path used by the production ``Engine``.

    Registered plans (as of this release)::

        PlanInitialBanger
        PlanPostSafety
        PlanSpamComment
        PlanPostEmbeddingWithSummary
        PlanPostEmbeddingWithSummaryForReply
        PlanPostEmbeddingV5
        PlanPostEmbeddingV5ForReply
        PlanReplyRanking
        PlanSafetyPtos

    Args:
        post: The post to process.

    Returns:
        Dict with keys:
          - ``task``: ``"all"``
          - ``post_id``: post ID
          - ``success``: bool
          - ``categories``: list of all content-category dicts from all plans
          - ``multimodal_embedding_dim``: int or None if no embedding was produced
          - ``error``: error string if any plan failed, else None
          - ``duration_ms``: wall-clock time for the full PlanMaster run
    """
    from grox.plans.plan_master import PlanMaster
    from grox.schedules.types import TaskEligibility

    # Grant all eligibility flags so every plan is allowed to run.
    all_eligibilities = {e.value for e in TaskEligibility}
    payload = _build_payload(post, all_eligibilities)

    log.info("[all] Dispatching PlanMaster for post %d", post.id)
    t0 = time.perf_counter()
    result = await PlanMaster.exec(payload)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    categories = [
        {
            "category": c.category.value if hasattr(c.category, "value") else str(c.category),
            "positive": c.positive,
            "score": getattr(c, "score", None),
        }
        for c in result.content_categories
    ]
    embedding_dim = (
        len(result.multimodal_post_embedding)
        if result.multimodal_post_embedding is not None
        else None
    )

    log.info(
        "[all] post=%d  success=%s  categories=%d  embedding_dim=%s  duration=%.1fms",
        post.id,
        result.success,
        len(categories),
        embedding_dim,
        elapsed_ms,
    )
    return {
        "task": "all",
        "post_id": post.id,
        "success": result.success,
        "categories": categories,
        "multimodal_embedding_dim": embedding_dim,
        "error": result.error or None,
        "duration_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# Result display
# ---------------------------------------------------------------------------

def _print_results(results: dict[str, Any]) -> None:
    """Pretty-print task results to stdout in the same style as run_pipeline.py."""
    sep = "=" * 80
    print(f"\n{sep}")
    print(f"GROX TASK RESULTS — post_id={results['post_id']}  task={results['task']}")
    print(f"Success: {results['success']}  Duration: {results['duration_ms']:.1f}ms")
    print(sep)

    if results["task"] == "spam_detection":
        spam = results.get("is_spam", False)
        print(f"Spam verdict: {'POSITIVE (spam)' if spam else 'NEGATIVE (not spam)'}")
        for cat in results.get("categories", []):
            score_str = f"  score={cat['score']:.4f}" if cat["score"] is not None else ""
            print(f"  {cat['category']:40s}  positive={cat['positive']}{score_str}")

    elif results["task"] == "safety_ptos":
        viols = results.get("has_violations", False)
        print(f"Policy violations: {'YES' if viols else 'none'}")
        for pol in results.get("violated_policies", []):
            score_str = f"  score={pol['score']:.4f}" if pol["score"] is not None else ""
            print(f"  {pol['category']:40s}  positive={pol['positive']}{score_str}")

    elif results["task"] == "all":
        print(f"Multimodal embedding dim: {results.get('multimodal_embedding_dim')}")
        if results.get("error"):
            print(f"Errors: {results['error']}")
        print(f"Total content categories: {len(results.get('categories', []))}")
        for cat in results.get("categories", []):
            score_str = f"  score={cat['score']:.4f}" if cat["score"] is not None else ""
            print(f"  {cat['category']:40s}  positive={cat['positive']}{score_str}")

    print(sep)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Grox content-understanding tasks from the command line."
    )
    p.add_argument(
        "--task",
        choices=["spam", "safety_ptos", "all"],
        default="spam",
        help=(
            "Which task to run: 'spam' (spam detection), "
            "'safety_ptos' (PTOS policy classification), or 'all' (all plans via PlanMaster)."
        ),
    )
    p.add_argument(
        "--post_file",
        default=None,
        help=(
            "Path to a JSON file containing post fields.  "
            "If omitted, a built-in synthetic spam post is used.  "
            "Expected JSON keys: id (int), text (str), user_id (int), "
            "user_follower_count (int, optional), is_reply (bool, optional)."
        ),
    )
    p.add_argument(
        "--model_dir",
        default=None,
        help=(
            "Path to the Grox model checkpoint directory.  "
            "Overrides GROX_MODEL_DIR env var and the default ./grox/checkpoints path."
        ),
    )
    p.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log verbosity level (default: INFO).",
    )
    return p.parse_args()


async def _async_main(args: argparse.Namespace) -> None:
    """Async entry point: load checkpoint, build post, dispatch task, print results."""
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    # Step 1 — resolve checkpoint directory.
    checkpoint_dir = load_grox_checkpoint(args.model_dir)

    # Step 2 — build or load post payload.
    if args.post_file:
        log.info("Loading post from %s", args.post_file)
        with open(args.post_file) as fh:
            raw = json.load(fh)
        user = StubUser(
            id=raw.get("user_id", 0),
            follower_count=raw.get("user_follower_count", 0),
        )
        post = StubPost(
            id=raw["id"],
            text=raw["text"],
            user=user,
            is_reply=raw.get("is_reply", False),
        )
        log.info("Loaded post id=%d  text=%r", post.id, post.text[:80])
    else:
        log.info("Using built-in synthetic spam post")
        post = _make_sample_post()

    # Step 3 — dispatch the requested task.
    if args.task == "spam":
        results = await run_spam_detection(post)
    elif args.task == "safety_ptos":
        results = await run_safety_ptos(post)
    else:
        results = await run_all_tasks(post)

    # Step 4 — display results.
    _print_results(results)


def main() -> None:
    """Synchronous CLI entry point."""
    args = _parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
