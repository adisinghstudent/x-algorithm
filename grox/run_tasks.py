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

"""Demonstrates how to load the Grox content-understanding pipeline and dispatch tasks.

This script is a runnable companion to ``phoenix/run_pipeline.py``.  Where
``run_pipeline.py`` shows the retrieval + ranking path, ``run_tasks.py`` shows
the *content-understanding* path: given a post (and optional user context),
run Grox plans such as spam detection, post-category classification, multimodal
embedding, and safety screening.

Architecture overview
---------------------
Grox is structured as three cooperating layers:

**Tasks**
    The atomic unit of work.  Every ``Task`` subclass implements ``_exec()``
    (or one of the richer ``_exec_with_post`` / ``_exec_with_user`` /
    ``_exec_with_user_context`` variants) and writes its output into a shared
    ``TaskContext`` object.  Tasks may be skipped at runtime via
    ``DisableTaskRule`` checks and are automatically retried (up to two
    attempts) by the base ``Task.exec()`` classmethod before propagating a
    failure.

**Plans**
    A ``Plan`` owns a directed acyclic graph (DAG) of ``Task`` subclasses.
    ``Plan.TASKS`` maps string keys to ``Task`` types; ``Plan.TASK_DEPENDENCIES``
    maps each task name to the set of task names it must wait for.
    ``Plan.execute()`` materialises the DAG at runtime with ``asyncio.Future``
    objects: dependency futures are awaited before launching each task, and a
    ``SKIPPED`` result from any task short-circuits all its downstream
    dependents.  Every ``Plan`` declares a ``REQUIRED_ELIGIBILITY`` flag; the
    plan is a no-op for payloads that do not carry that flag.

**PlanMaster**
    The top-level scheduler.  ``PlanMaster.exec(task)`` fans out to *all*
    registered plans concurrently via ``asyncio.gather``, then merges the
    resulting ``TaskResult`` objects: content-category lists are unioned,
    the first non-null multimodal embedding wins, and success is the logical
    AND of all per-plan outcomes.

**Engine / Dispatcher (production only)**
    In a live deployment ``Engine`` polls a multiprocessing ``task_queue``
    and fires ``asyncio.create_task(_run_task(…))`` for each ``TaskPayload``.
    ``Dispatcher`` continuously fills the queue from ``PriorityTaskGenerator``
    (a weighted-round-robin wrapper over multiple ``StreamTaskGenerator``
    instances, each backed by a Kafka consumer).  Results are placed on a
    ``resp_queue``; the Dispatcher ACKs successful results back to the
    originating Kafka partition to commit offsets, and retries failures up to
    ``max_attempts`` before dropping.

This script bypasses the Engine/Dispatcher machinery and drives ``PlanMaster``
directly, which is sufficient for local development, unit testing, and
one-off inference against a checkpoint.

Usage
-----
Spam + category classification on a sample post::

    python grox/run_tasks.py --task spam_detection --post_id 1234567890

Multimodal embedding (v5) on a sample post::

    python grox/run_tasks.py --task mm_embedding_v5 --post_id 1234567890

Safety PTOS screening::

    python grox/run_tasks.py --task safety_ptos --post_id 1234567890

Run all eligible plans on a post (mirrors production behaviour)::

    python grox/run_tasks.py --task all --post_id 1234567890

Post data is loaded from a local JSON file (``--post_file``) or synthesised
from the supplied ``--post_id`` for quick smoke-tests.

Post JSON schema (subset required by most tasks)::

    {
        "id": 1234567890,
        "author_id": 987654321,
        "text": "Example post text",
        "lang": "en",
        "created_at": 1748000000,
        "media": []
    }

"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import pprint
import time
import uuid
from pathlib import Path
from typing import Any

from grox.data_loaders.data_types import Post, User, UserContext
from grox.plans.plan_master import PlanMaster
from grox.schedules.types import TaskEligibility, TaskPayload, TaskResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("grox").setLevel(logging.DEBUG)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Task-type → eligibility mapping
# ---------------------------------------------------------------------------

#: Maps the ``--task`` CLI argument to the set of ``TaskEligibility`` flags
#: that should be set on the payload.  Plans gate themselves behind a single
#: ``REQUIRED_ELIGIBILITY``; setting the right flag(s) here determines which
#: plans (and therefore which task DAGs) will actually run.
TASK_ELIGIBILITIES: dict[str, set[TaskEligibility]] = {
    "spam_detection": {TaskEligibility.SPAM_COMMENT},
    "banger_screen": {TaskEligibility.BANGER_INITIAL_SCREEN},
    "mm_embedding": {TaskEligibility.POST_EMBEDDING_WITH_SUMMARY},
    "mm_embedding_reply": {TaskEligibility.POST_EMBEDDING_WITH_SUMMARY_FOR_REPLY},
    "mm_embedding_v5": {TaskEligibility.MM_EMB_V5},
    "mm_embedding_v5_reply": {TaskEligibility.MM_EMB_V5_FOR_REPLY},
    "reply_ranking": {TaskEligibility.REPLY_RANKING},
    "safety_ptos": {TaskEligibility.SAFETY_PTOS},
    "post_safety": {TaskEligibility.POST_SAFETY},
    "all": set(TaskEligibility),  # run every registered plan
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_post(data: dict[str, Any]) -> Post:
    """Construct a ``Post`` data object from a plain dict.

    The ``Post`` class is a Pydantic model (generated from Thrift IDL); this
    helper exists so the caller does not need to import ``Post`` directly and
    can pass arbitrary JSON dicts from files or CLI arguments.
    """
    return Post(**data)


def _make_sample_post(post_id: int) -> Post:
    """Build a minimal synthetic ``Post`` suitable for smoke-testing.

    This covers the fields that most Grox tasks read: ``id``, ``author_id``,
    ``text``, ``lang``, ``created_at``, and an empty ``media`` list.  Tasks
    that require hydrated media (e.g. ASR transcription, V5 embedding) will
    hit their ``_is_skippable`` logic or raise a graceful ``TaskError``
    because no real media URLs are present.
    """
    return Post(
        id=post_id,
        author_id=post_id ^ 0xDEADBEEF,  # deterministic but distinct
        text=f"[synthetic post {post_id}] This is a sample post used for local Grox testing.",
        lang="en",
        created_at=int(time.time()),
        media=[],
    )


def _build_payload(
    post: Post,
    user: User | None,
    user_context: UserContext | None,
    eligibilities: set[TaskEligibility],
) -> TaskPayload:
    """Wrap a post (and optional user context) into a ``TaskPayload``.

    ``TaskPayload`` is the unit of work that flows through the Engine →
    Plan → Task chain.  Key fields:

    ``payload_id``
        A UUID string used for logging correlation and Kafka ACK routing.

    ``post``
        The hydrated ``Post`` object.  Most plans operate on this; a few
        (e.g. ``PlanReplyRanking``) additionally require ``user_context``.

    ``eligibilities``
        The set of ``TaskEligibility`` flags that gate plan execution.
        ``Plan._eligible()`` checks ``REQUIRED_ELIGIBILITY in eligibilities``,
        so the caller controls which plans run by choosing the right flags.

    ``deadline_ts_secs``
        Optional wall-clock deadline.  Omitted here; production dispatchers
        derive it from Kafka message timestamps.
    """
    return TaskPayload(
        payload_id=str(uuid.uuid4()),
        post=post,
        user=user,
        user_context=user_context,
        eligibilities=eligibilities,
        attempt=0,
    )


# ---------------------------------------------------------------------------
# Result rendering
# ---------------------------------------------------------------------------


def _print_result(result: TaskResult) -> None:
    """Pretty-print a ``TaskResult`` to stdout.

    ``TaskResult`` carries:

    ``success``
        False if any plan raised an unrecoverable exception.

    ``content_categories``
        List of ``ContentCategoryResult`` objects produced by classifier tasks
        (spam detection, banger screen, PTOS safety, etc.).

    ``multimodal_post_embedding``
        A ``list[float]`` of the post's dense vector representation, or
        ``None`` if no embedding plan ran or all embedding tasks were skipped.

    ``reason``
        Human-readable explanation if a task was skipped or gated.

    ``error``
        Concatenated error messages from failed plans.
    """
    elapsed = result.task_finished_at - result.task_started_at
    print()
    print("=" * 80)
    print(f"GROX TASK RESULT — payload {result.task.payload_id}")
    print(f"Post ID  : {result.task.post.id if result.task.post else 'n/a'}")
    print(f"Plans ran: {', '.join(str(e.value) for e in result.task.eligibilities) or '(none)'}")
    print(f"Elapsed  : {elapsed:.3f}s")
    print(f"Success  : {result.success}")
    print("-" * 80)

    if result.content_categories:
        print("Content categories:")
        for cat in result.content_categories:
            print(f"  {cat}")
    else:
        print("Content categories: (none)")

    if result.multimodal_post_embedding is not None:
        vec = result.multimodal_post_embedding
        print(
            f"Multimodal embedding: dim={len(vec)}, "
            f"norm={sum(x * x for x in vec) ** 0.5:.4f}, "
            f"first_4={[round(v, 4) for v in vec[:4]]}"
        )
    else:
        print("Multimodal embedding: (none)")

    if result.reason:
        print(f"Reason  : {result.reason}")
    if result.error:
        print(f"Errors  :\n{result.error}")

    print("=" * 80)
    print()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


async def run(
    task_name: str,
    post: Post,
    user: User | None = None,
    user_context: UserContext | None = None,
) -> TaskResult:
    """Load the Grox plan master and dispatch a single task payload.

    This is the async entry point.  It mirrors the ``Engine._process_task``
    path in production but runs inline (no subprocess, no queue).

    Steps
    -----
    1. Resolve the ``--task`` name to a set of ``TaskEligibility`` flags.
    2. Construct a ``TaskPayload`` with those flags.
    3. Call ``PlanMaster.exec(payload)`` which fans out to all registered
       ``Plan`` instances concurrently.  Only plans whose
       ``REQUIRED_ELIGIBILITY`` is in the payload's eligibility set will
       actually execute; others return ``None`` and are filtered out by
       ``PlanMaster.exec`` before merging.
    4. Return the merged ``TaskResult``.

    Model / checkpoint loading
    --------------------------
    In production every ``Task`` holds a module-level singleton client
    (e.g. ``MultimodalPostEmbedderV5``, ``BangerInitialScreenClassifier``).
    These clients hold an ``XaiEmbeddingClient`` or a ``LiteLLM`` handle that
    points at a remote serving endpoint.  The model weights are *not* loaded
    in-process from ``.npz`` files as in ``phoenix/run_pipeline.py``; instead
    the serving infrastructure (Grok / Qwen3 models, recsys-embed-v5 endpoint)
    is configured via ``grox_config`` and resolved at import time.

    To run against real checkpoints locally you need the ``grox_config``
    YAML to point at accessible serving endpoints.  For pure unit testing,
    mock ``PlanMaster.exec`` or individual ``Task._exec`` methods.
    """
    eligibilities = TASK_ELIGIBILITIES.get(task_name)
    if eligibilities is None:
        raise ValueError(
            f"Unknown task '{task_name}'. Choose from: {list(TASK_ELIGIBILITIES)}"
        )

    log.info(
        "Dispatching task '%s' (eligibilities: %s) for post %s",
        task_name,
        [e.value for e in eligibilities],
        post.id,
    )

    payload = _build_payload(post, user, user_context, eligibilities)

    log.info("Payload ID: %s", payload.payload_id)
    log.info("Calling PlanMaster.exec …")

    result = await PlanMaster.exec(payload)

    return result


def main() -> None:
    """CLI entry point for running Grox tasks from the command line.

    Examples
    --------
    Spam detection on post 1234567890::

        python grox/run_tasks.py --task spam_detection --post_id 1234567890

    Multimodal embedding V5 with a real post JSON::

        python grox/run_tasks.py --task mm_embedding_v5 \\
            --post_file ./grox/testdata/sample_post.json

    Run all plans (mirrors production processing)::

        python grox/run_tasks.py --task all --post_id 1234567890
    """
    parser = argparse.ArgumentParser(
        description="Run one or more Grox content-understanding tasks on a post.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            [
                "Available task names:",
                *[f"  {k:<30} {', '.join(e.value for e in v)}" for k, v in TASK_ELIGIBILITIES.items()],
            ]
        ),
    )
    parser.add_argument(
        "--task",
        default="spam_detection",
        choices=list(TASK_ELIGIBILITIES),
        help="Which Grox task/plan to run (default: spam_detection).",
    )
    parser.add_argument(
        "--post_id",
        type=int,
        default=1_000_000_001,
        help="Numeric post ID.  A synthetic Post is built from this if --post_file is not given.",
    )
    parser.add_argument(
        "--post_file",
        type=Path,
        default=None,
        help="Path to a JSON file describing the post to process.",
    )
    args = parser.parse_args()

    # Build or load the Post object.
    if args.post_file is not None:
        log.info("Loading post from %s", args.post_file)
        with args.post_file.open() as fh:
            post_data = json.load(fh)
        post = _build_post(post_data)
    else:
        log.info("Building synthetic post for post_id=%d", args.post_id)
        post = _make_sample_post(args.post_id)

    log.info(
        "Post: id=%d, author=%d, lang=%s, text=%.80r",
        post.id,
        post.author_id,
        post.lang,
        post.text,
    )

    result = asyncio.run(run(args.task, post))
    _print_result(result)


if __name__ == "__main__":
    main()
