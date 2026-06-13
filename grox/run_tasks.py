"""
grox/run_tasks.py — Standalone CLI for running Grox content-understanding tasks.

Usage
-----
    python -m grox.run_tasks \\
        --post-id 1234567890 \\
        --post-text "Check out this amazing deal! Click here to win a prize!" \\
        --plan spam \\
        [--author-id 42] \\
        [--verbose]

    python -m grox.run_tasks --post-id 9 --post-text "My hot take on AI" --plan category

Architecture Overview
---------------------
Grox is the content-understanding service that sits alongside the Phoenix ranker.
While Phoenix predicts *engagement*, Grox predicts *content signals* — spam
probability, policy violations, post categories, multimodal embeddings, etc.
The three core abstractions are:

Task
    The smallest unit of work.  Each Task subclass (e.g. TaskSpamDetection,
    TaskBangerScreen) accepts a TaskPayload, loads or calls whatever model or
    remote service it needs, and returns a partial TaskResult.  Tasks declare
    which payload fields they require (post, user, user_context, …) and short-
    circuit cleanly when a field is missing.

Plan
    A named group of Tasks with an optional dependency graph.  A Plan carries:
      • TASKS — dict[str, Type[Task]] mapping a step name to a Task class.
      • TASK_DEPENDENCIES — dict[str, set[str]] so tasks that need upstream
        results wait for them before starting.
      • REQUIRED_ELIGIBILITY — a TaskEligibility member; the plan is skipped
        entirely when the incoming payload does not include that eligibility.
    Plan.execute() fans out independent tasks with asyncio, waits for
    dependencies, and merges partial results into one TaskResult.

PlanMaster
    The top-level dispatcher.  It holds ALL_PLANS — the list of every Plan
    registered in the system — and its classmethod exec() runs all plans
    concurrently, merging their TaskResults into a single final TaskResult.
    This is the only entry point a caller needs to know about.

TaskPayload / TaskResult
    Pydantic models that flow through the entire pipeline.

    TaskPayload fields of interest:
        payload_id  — unique string identifier for this request
        post        — optional Post proto/dataclass (required by most tasks)
        user        — optional User dataclass
        user_context — optional UserContext dataclass
        eligibilities — set[TaskEligibility] controlling which plans run

    TaskResult fields of interest:
        success              — bool; False if any task raised an unretried error
        error                — optional error message string
        content_categories   — list of predicted content category strings
        multimodal_post_embedding — optional ndarray / embedding vector
        latency_ms           — end-to-end wall time in milliseconds

Engine / Dispatcher (production path, not used here)
    In production grox/main.py starts an Engine process that pulls TaskPayloads
    from a shared multiprocessing Queue (filled by the Dispatcher), calls
    PlanMaster.exec(), and pushes TaskResults back on a response queue.
    run_tasks.py bypasses that queue machinery and calls PlanMaster.exec()
    directly — the same async call the Engine makes — which is safe for offline
    or development use.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Minimal stub types so the script is runnable even without the full Grox
# service dependencies (e.g. Kafka, gRPC, Strato).  When the real imports
# succeed they silently replace these stubs.
# ---------------------------------------------------------------------------


@dataclass
class _StubPost:
    """Lightweight stand-in for a Post proto when service deps are absent."""

    post_id: str
    text: str
    author_id: int = 0
    language_code: str = "en"
    media_urls: list = field(default_factory=list)


@dataclass
class _StubUser:
    """Lightweight stand-in for a User dataclass."""

    user_id: int
    follower_count: int = 0
    following_count: int = 0
    account_age_days: int = 365


try:
    from grox.schedules.types import TaskEligibility, TaskPayload, TaskResult
    from grox.plans.plan_master import PlanMaster

    _FULL_IMPORTS = True
except ImportError:  # pragma: no cover
    _FULL_IMPORTS = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


def _make_payload(
    post_id: str,
    post_text: str,
    author_id: int,
    plan: str,
) -> "TaskPayload":
    """Build a TaskPayload suitable for the requested plan.

    Parameters
    ----------
    post_id:
        Unique identifier for the post being evaluated.
    post_text:
        Raw text content of the post.
    author_id:
        Numeric user ID of the post's author.
    plan:
        One of ``"spam"``, ``"category"``, ``"safety"``, or ``"all"``.
        Determines which TaskEligibility flags are set so that the
        corresponding Plans in PlanMaster actually run.

    Returns
    -------
    TaskPayload
        Ready to hand to ``PlanMaster.exec()``.
    """
    if not _FULL_IMPORTS:
        raise RuntimeError(
            "Full Grox imports are not available in this environment.  "
            "Install the grox service dependencies before running this script."
        )

    post = _StubPost(post_id=post_id, text=post_text, author_id=author_id)
    user = _StubUser(user_id=author_id)

    # Map the human-readable plan name to the eligibility flags that gate
    # the corresponding Plan subclasses.  See grox/plans/ for the full list.
    eligibility_map: dict[str, set] = {
        "spam": {
            TaskEligibility.SPAM_COMMENT,
        },
        "category": {
            TaskEligibility.BANGER_INITIAL_SCREEN,
        },
        "safety": {
            TaskEligibility.POST_SAFETY,
            TaskEligibility.SAFETY_PTOS,
        },
        "all": set(TaskEligibility),
    }

    eligibilities = eligibility_map.get(plan)
    if eligibilities is None:
        raise ValueError(
            f"Unknown plan '{plan}'.  Choose from: {sorted(eligibility_map)}"
        )

    return TaskPayload(
        payload_id=str(uuid.uuid4()),
        post=post,
        user=user,
        eligibilities=eligibilities,
    )


async def _run(
    post_id: str,
    post_text: str,
    author_id: int,
    plan: str,
    verbose: bool,
) -> "TaskResult":
    """Core async routine — mirrors what Engine._process_task does in prod.

    1. Construct a TaskPayload from the CLI arguments.
    2. Call PlanMaster.exec() — this fans out to every eligible Plan, which
       in turn fans out to individual Tasks concurrently.
    3. Return the merged TaskResult.
    """
    payload = _make_payload(post_id, post_text, author_id, plan)

    if verbose:
        logger.info("Payload id  : %s", payload.payload_id)
        logger.info("Eligibilities: %s", {e.name for e in payload.eligibilities})

    t0 = time.monotonic()
    result: TaskResult = await PlanMaster.exec(payload)
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    if verbose:
        logger.info("Elapsed: %.1f ms", elapsed_ms)

    return result


def _print_result(result: "TaskResult", verbose: bool) -> None:
    """Pretty-print a TaskResult to stdout as JSON."""
    out: dict = {
        "success": result.success,
        "error": result.error,
        "content_categories": result.content_categories or [],
        "has_embedding": result.multimodal_post_embedding is not None,
    }
    if verbose and result.multimodal_post_embedding is not None:
        # Show first 8 dimensions so output stays readable.
        # multimodal_post_embedding is list[float] per TaskResult schema.
        emb = result.multimodal_post_embedding
        out["embedding_preview"] = emb[:8]
        out["embedding_length"] = len(emb)

    print(json.dumps(out, indent=2))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run Grox content-understanding tasks against a single post and "
            "print the TaskResult as JSON."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--post-id",
        required=True,
        help="Unique string identifier for the post (e.g. a tweet/post ID).",
    )
    p.add_argument(
        "--post-text",
        required=True,
        help="Raw text content of the post to analyse.",
    )
    p.add_argument(
        "--author-id",
        type=int,
        default=0,
        help="Numeric user ID of the post author (default: 0).",
    )
    p.add_argument(
        "--plan",
        choices=["spam", "category", "safety", "all"],
        default="spam",
        help=(
            "Which plan(s) to run.  "
            "'spam' → spam/comment detection plan.  "
            "'category' → banger/category classification plan.  "
            "'safety' → post-safety + PTOS policy plan.  "
            "'all' → every registered plan (slow; for dev/debug)."
        ),
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Emit debug logging and include embedding preview in output.",
    )
    return p.parse_args()


def main() -> None:
    """Entry point — parse args, run the async pipeline, print results."""
    args = _parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    result = asyncio.run(
        _run(
            post_id=args.post_id,
            post_text=args.post_text,
            author_id=args.author_id,
            plan=args.plan,
            verbose=args.verbose,
        )
    )
    _print_result(result, verbose=args.verbose)

    # Mirror phoenix/run_pipeline.py convention: non-zero exit on failure.
    if not result.success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
