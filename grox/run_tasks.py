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

"""Runnable example: dispatch Grox content-understanding tasks from a checkpoint.

This script mirrors the structure of ``phoenix/run_pipeline.py`` — it loads
pre-trained Grox model artifacts, builds a sample ``TaskPayload``, runs one or
more plans through the ``PlanMaster`` dispatcher, and prints the resulting
content-category annotations.

Architecture overview
---------------------
Grox is an asynchronous, content-understanding service built around three
layered abstractions:

Task
    A single, stateless inference unit that reads from and writes to a shared
    ``TaskContext``.  Tasks declare no scheduling logic of their own; they just
    implement ``exec(ctx: TaskContext)``.  Examples: ``TaskSpamDetection``,
    ``TaskSafetyPtosCategory``, ``TaskEmbeddingPub``.

Plan
    A DAG of tasks for one semantic workload.  ``Plan.TASKS`` maps string names
    to task classes; ``Plan.TASK_DEPENDENCIES`` encodes the directed edges.
    Each ``Plan`` has a ``REQUIRED_ELIGIBILITY`` flag: it is a no-op unless the
    ``TaskPayload.eligibilities`` set contains that flag.  Examples:
    ``PlanSpamComment`` (spam detection DAG), ``PlanSafetyPtos`` (policy
    enforcement DAG), ``PlanPostEmbeddingV5`` (embedding DAG).

Engine / PlanMaster
    ``PlanMaster.exec(payload)`` fans out to *all* registered plans in parallel
    via ``asyncio.gather``, collects only non-None results (plans whose
    eligibility is satisfied), and merges them into a single ``TaskResult``.
    In production the ``Engine`` wraps this in a multiprocess worker that
    consumes tasks from a shared ``Queue[TaskPayload]`` and pushes
    ``TaskResult`` objects to a response queue read by the ``Dispatcher``.

Checkpoint / model loading
    Grox classifiers load model weights through the ``GrokModelConfig`` /
    ``VisionSampler`` stack (backed by the same Grok transformer used by
    Phoenix).  Weights are read from the path specified in ``grox_config``,
    which is populated from environment variables or a YAML config file at
    startup via ``grox.schedules.init.init_proc``.

Usage
-----
    python grox/run_tasks.py \\
        --task spam_detection \\
        --post_id 1234567890123456789 \\
        --post_text "Buy followers now! Click here to grow fast!" \\
        --author_id 987654321 \\
        --author_followers 45

    python grox/run_tasks.py \\
        --task category_classification \\
        --post_id 9876543210987654321 \\
        --post_text "The Lakers won the NBA championship last night!" \\
        --author_id 111222333 \\
        --author_followers 5000

    python grox/run_tasks.py \\
        --task all \\
        --post_id 1111111111111111111 \\
        --post_text "Check out this amazing new cryptocurrency investment opportunity!" \\
        --author_id 444555666 \\
        --author_followers 120

Artifacts / environment
-----------------------
The script calls ``init_proc`` which reads ``GROX_CONFIG_PATH`` (or the
default ``grox/config/config.yaml``) to locate model checkpoints.  Point
that variable at your checkpoint directory before running.  A pre-trained
mini checkpoint (~3 GB, distributed via Git LFS alongside the Phoenix
artifacts) is expected at ``artifacts/grox/``.

Output
------
Results are printed as a human-readable summary with one line per
``ContentCategoryResult``: the category name, whether it was flagged
positive, the confidence score, and any classifier summary text.
"""

import argparse
import asyncio
import logging
import time
import uuid

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("jax").setLevel(logging.WARNING)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sample-data helpers
# ---------------------------------------------------------------------------

def _make_sample_post(post_id: int, text: str, author_id: int, author_followers: int):
    """Construct a minimal ``Post`` object suitable for classifier input.

    In production ``Post`` objects arrive from Kafka or a Strato loader and
    carry full hydration (media, ancestors, user context, etc.).  Here we
    populate only the fields required by the task implementations we exercise.
    """
    from grox.data_loaders.data_types import Post, User

    author = User(
        id=author_id,
        follower_count=author_followers,
    )
    post = Post(
        id=post_id,
        text=text,
        user=author,
    )
    return post


def _make_payload(
    post,
    eligibilities,
    payload_id: str | None = None,
) -> "TaskPayload":  # noqa: F821
    """Wrap a ``Post`` in a ``TaskPayload`` with the requested eligibilities.

    ``TaskPayload.eligibilities`` is the gate that controls which plans run:
    ``PlanMaster`` fans out to every registered plan, but each plan is a no-op
    unless its ``REQUIRED_ELIGIBILITY`` is present in this set.
    """
    from grox.schedules.types import TaskPayload, TaskEligibility

    return TaskPayload(
        payload_id=payload_id or uuid.uuid4().hex,
        post=post,
        eligibilities=set(eligibilities),
    )


# ---------------------------------------------------------------------------
# Task dispatchers
# ---------------------------------------------------------------------------

async def run_spam_detection(post, verbose: bool = True) -> "TaskResult":  # noqa: F821
    """Dispatch the spam-detection plan for a single post.

    Flow:
      1. Wrap the post in a ``TaskPayload`` with ``TaskEligibility.SPAM_COMMENT``.
      2. Call ``PlanMaster.exec`` — this runs ``PlanSpamComment`` (the only
         plan whose eligibility matches).
      3. ``PlanSpamComment`` executes its task DAG:
             TaskSpamFilter
               → TaskRateLimitReplySpamAnnotationWithPost
                 → TaskMediaHydration
                   → TaskSpamDetection          ← Grok VLM inference
                     → TaskWriteReplySpamManhattan
                     → TaskPublishKafka
         In this standalone runner the sink tasks (Kafka / Manhattan writes)
         are skipped or no-ops because no live connections are configured.
      4. ``TaskSpamDetection`` calls ``SpamEapiLowFollowerClassifier.classify``
         which formats the post as a multi-turn conversation, samples from the
         Grok VLM, and parses the JSON ``{"decision": "spam"|"not_spam",
         "reason": "..."}`` response into a ``ContentCategoryResult``.
      5. The merged ``TaskResult`` is returned and optionally printed.
    """
    from grox.schedules.types import TaskEligibility
    from grox.plans.plan_master import PlanMaster

    log.info("Dispatching spam detection for post %d …", post.id)
    payload = _make_payload(post, [TaskEligibility.SPAM_COMMENT])

    t0 = time.perf_counter()
    result = await PlanMaster.exec(payload)
    elapsed = time.perf_counter() - t0

    if verbose:
        _print_result("Spam Detection", result, elapsed)
    return result


async def run_category_classification(post, verbose: bool = True) -> "TaskResult":  # noqa: F821
    """Dispatch the safety / category classification plan for a single post.

    This exercises ``PlanPostSafety`` (``TaskEligibility.POST_SAFETY``), which
    runs ``TaskPostSafetyScreenDeluxe``.  That task calls the
    ``PostSafetyScreenDeluxeClassifier`` — a Grok-backed classifier that
    simultaneously scores the post for multiple content-safety categories
    (e.g. adult content, graphic violence, hate speech, self-harm) and returns
    a ``ContentCategoryResult`` for each category.

    The PTOS (Policy Terms of Service) classifier (``PlanSafetyPtos``) is also
    enabled here so that policy-enforcement categories are included alongside
    safety labels.
    """
    from grox.schedules.types import TaskEligibility
    from grox.plans.plan_master import PlanMaster

    log.info("Dispatching category classification for post %d …", post.id)
    payload = _make_payload(
        post,
        [TaskEligibility.POST_SAFETY, TaskEligibility.SAFETY_PTOS],
    )

    t0 = time.perf_counter()
    result = await PlanMaster.exec(payload)
    elapsed = time.perf_counter() - t0

    if verbose:
        _print_result("Category Classification", result, elapsed)
    return result


async def run_all_tasks(post, verbose: bool = True) -> "TaskResult":  # noqa: F821
    """Dispatch every content-understanding plan for a single post.

    Enables all ``TaskEligibility`` flags so that ``PlanMaster`` runs every
    registered plan concurrently:

    * ``PlanInitialBanger``       — virality / high-engagement pre-filter
    * ``PlanSpamComment``         — reply-spam detection
    * ``PlanPostSafety``          — multi-label safety scoring
    * ``PlanSafetyPtos``          — PTOS policy-enforcement categories
    * ``PlanPostEmbeddingWithSummary``        — text embedding + LLM summary
    * ``PlanPostEmbeddingWithSummaryForReply``
    * ``PlanPostEmbeddingV5``                 — multimodal embedding v5
    * ``PlanPostEmbeddingV5ForReply``
    * ``PlanReplyRanking``        — reply quality ranking signal

    Results from all plans are merged by ``PlanMaster.merge_results`` into a
    single ``TaskResult`` whose ``content_categories`` list contains the union
    of all category annotations, and whose ``multimodal_post_embedding`` field
    holds the embedding produced by the first applicable embedding plan.
    """
    from grox.schedules.types import TaskEligibility
    from grox.plans.plan_master import PlanMaster

    log.info("Dispatching all plans for post %d …", post.id)
    payload = _make_payload(post, list(TaskEligibility))

    t0 = time.perf_counter()
    result = await PlanMaster.exec(payload)
    elapsed = time.perf_counter() - t0

    if verbose:
        _print_result("All Tasks", result, elapsed)
    return result


# ---------------------------------------------------------------------------
# Result formatting
# ---------------------------------------------------------------------------

def _print_result(label: str, result: "TaskResult", elapsed: float) -> None:  # noqa: F821
    """Print a human-readable summary of a ``TaskResult``."""
    sep = "=" * 80
    print(f"\n{sep}")
    print(f"GROX RESULTS — {label}")
    print(f"Post ID : {result.task.post.id if result.task.post else 'N/A'}")
    print(f"Success : {result.success}")
    print(f"Elapsed : {elapsed:.3f}s")
    print(sep)

    if not result.content_categories:
        print("  (no content-category results)")
    else:
        print(f"  {'Category':<40} {'Positive':<10} {'Score':<8} Summary")
        print(f"  {'-'*40} {'-'*10} {'-'*8} {'-'*30}")
        for cat in result.content_categories:
            summary = (cat.summary or "")[:60]
            print(
                f"  {cat.category.value:<40} "
                f"{'YES' if cat.positive else 'no':<10} "
                f"{cat.score:<8.4f} "
                f"{summary}"
            )

    if result.multimodal_post_embedding is not None:
        emb = result.multimodal_post_embedding
        dim = len(emb) if hasattr(emb, "__len__") else "?"
        print(f"\n  Embedding: dim={dim}")

    if result.reason:
        print(f"\n  Reason: {result.reason[:200]}")

    if not result.success and result.error:
        print(f"\n  Error: {result.error[:200]}")

    print(sep)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse arguments and run the requested Grox task(s).

    Initialises the Grox process context (loads config, sets up logging and
    metrics) via ``init_proc`` — the same call used by the production engine —
    then dispatches the selected task plan and prints results.
    """
    parser = argparse.ArgumentParser(
        description="Run Grox content-understanding tasks from a checkpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--task",
        choices=["spam_detection", "category_classification", "all"],
        default="spam_detection",
        help=(
            "Which task plan to run. "
            "'spam_detection' → PlanSpamComment; "
            "'category_classification' → PlanPostSafety + PlanSafetyPtos; "
            "'all' → every plan (PlanMaster fan-out)."
        ),
    )
    parser.add_argument(
        "--post_id",
        type=int,
        default=1234567890123456789,
        help="Numeric post ID to annotate (default: synthetic example)",
    )
    parser.add_argument(
        "--post_text",
        type=str,
        default="Buy followers now! Click here to grow your account fast! 🚀",
        help="Text content of the post",
    )
    parser.add_argument(
        "--author_id",
        type=int,
        default=987654321,
        help="Numeric author user ID",
    )
    parser.add_argument(
        "--author_followers",
        type=int,
        default=45,
        help="Follower count of the post author (used by spam bucket logic)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Print detailed result table (default: True)",
    )
    args = parser.parse_args()

    async def _run():
        # init_proc sets up structured logging, metrics, and loads grox_config
        # from the path in the GROX_CONFIG_PATH environment variable (or the
        # default config.yaml).  It must be called before any classifier or
        # plan is instantiated.
        from grox.schedules.init import init_proc
        await init_proc("run_tasks")

        post = _make_sample_post(
            post_id=args.post_id,
            text=args.post_text,
            author_id=args.author_id,
            author_followers=args.author_followers,
        )

        log.info("Post text  : %s", post.text)
        log.info("Author ID  : %d  (followers: %d)", post.user.id, post.user.follower_count)

        if args.task == "spam_detection":
            await run_spam_detection(post, verbose=args.verbose)
        elif args.task == "category_classification":
            await run_category_classification(post, verbose=args.verbose)
        else:
            await run_all_tasks(post, verbose=args.verbose)

    asyncio.run(_run())


if __name__ == "__main__":
    main()
