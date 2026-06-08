# Grox Architecture

Grox is the content-understanding service inside the For You pipeline. It receives posts (tweets) from stream sources, routes them through typed processing pipelines, and writes classification signals, embeddings, and safety annotations to downstream stores.

---

## Core Concepts

### Task

A task is the smallest unit of work in grox. Each task does exactly one thing: load data from a remote store, run a classifier, produce an embedding, publish to Kafka, write to Manhattan, etc.

Tasks live in `grox/tasks/`. Every task is a Python class that extends `Task` (or a typed sub-variant such as `TaskWithPost`). The three methods you override are:

- `_should_skip(ctx)` — optional extra skip logic; raise `TaskStopExecution` to halt gracefully.
- `_exec(ctx)` / `_exec_with_post(ctx, post)` — the actual async work.
- Class-level `DISABLE_RULES` — a list of `DisableTaskRule` instances that gate the task by deployment environment (local, dev, prod, mm-emb-prod, ptos-prod).

When `exec()` is called on a task it checks disable-rules and `_should_skip`, then calls `_exec`. Raising `TaskStopExecution` at any point counts as a clean `SKIPPED` result (not an error).

### Plan

A plan is a named, typed DAG of tasks for one specific use-case (e.g. "embed this post using model v5" or "run content-safety classification").

Plans live in `grox/plans/`. Every plan extends `Plan` and declares:

- `REQUIRED_ELIGIBILITY` — a `TaskEligibility` enum value. The plan only runs when the incoming payload's eligibility set contains this value.
- `TASKS: dict[str, type[Task]]` — logical name → task class.
- `TASK_DEPENDENCIES: dict[str, set[str]]` — for each task name, the set of task names that must complete first.

`Plan.execute()` translates those two dicts into a set of concurrent `asyncio` tasks linked by `Future` objects. When a dependency finishes with `SKIPPED`, all downstream tasks are also skipped automatically (the skip propagates through the DAG). This means a single filter or rate-limiter at the head of the DAG can cleanly abort the entire plan without any special-casing in downstream tasks.

### How Plans Differ from Tasks

| Dimension | Task | Plan |
|-----------|------|------|
| Granularity | One async operation | A workflow (DAG of tasks) |
| Reusability | Can appear in multiple plans | Addresses one use-case |
| Eligibility gate | Disable rules (env-based) | `REQUIRED_ELIGIBILITY` (payload-based) |
| Output | Writes to `TaskContext` | Returns a `TaskResult` |

---

## Dispatcher Routing

```
  Stream generators (Kafka / recovery queue / gRPC)
          │
          │  TaskPayload
          │  { post, user, user_context, eligibilities: set[TaskEligibility] }
          ▼
     ┌──────────────┐
     │  Dispatcher  │  (child process)
     │              │  - PriorityTaskGenerator fans across weighted sources
     │              │  - respects max_in_flight
     │              │  - on failure: re-enqueues up to max_attempts, then acks
     └──────┬───────┘
            │  task_queue (multiprocessing Queue)
            ▼
     ┌──────────────┐
     │    Engine    │  (child process)
     │              │  - one asyncio.create_task per payload
     │              │  - calls PlanMaster.exec(payload)
     └──────┬───────┘
            │
            ▼
     ┌──────────────────────────────────────────────┐
     │                 PlanMaster                   │
     │                                              │
     │  ALL_PLANS = [                               │
     │    PlanInitialBanger,                        │
     │    PlanPostSafety,                           │
     │    PlanSpamComment,                          │
     │    PlanPostEmbeddingWithSummary,             │
     │    PlanPostEmbeddingWithSummaryForReply,     │
     │    PlanPostEmbeddingV5,                      │
     │    PlanPostEmbeddingV5ForReply,              │
     │    PlanReplyRanking,                         │
     │    PlanSafetyPtos,                           │
     │  ]                                           │
     │                                              │
     │  asyncio.gather(*all plans)                  │
     │  Plans whose REQUIRED_ELIGIBILITY is not in  │
     │  payload.eligibilities return None and exit  │
     │  immediately — no work done.                 │
     │                                              │
     │  merge_results collapses all non-None        │
     │  TaskResults into one final TaskResult.      │
     └──────────────────────────────────────────────┘
            │  resp_queue
            ▼
     Dispatcher acks or re-enqueues
```

The Dispatcher does **not** route to individual plans. It stamps each `TaskPayload` with an eligibility set (e.g. `{MM_EMB_V5, POST_SAFETY}`) and drops it in the shared queue. `PlanMaster` broadcasts the payload to every plan in parallel; each plan self-selects. This means one incoming event can trigger several independent plans simultaneously with no extra routing logic.

---

## Execution Flow: Post Embedding with Summary

This walkthrough traces `PlanPostEmbeddingWithSummary` (`REQUIRED_ELIGIBILITY = POST_EMBEDDING_WITH_SUMMARY`).

```
TaskPayload arrives with POST_EMBEDDING_WITH_SUMMARY in eligibilities
          │
          ▼
PlanPostEmbeddingWithSummary.execute()
          │
          ├─► [1] TaskRateLimitForPostEmbeddingWithSummary
          │       TTLCache (60 s) deduplicates by post ID.
          │       Raises TaskStopExecution if already seen → skips all downstream.
          │
          ├─► [2] TaskPostEmbeddingWithSummaryFilter   (depends on [1])
          │       Raises TaskStopExecution if:
          │         • post is a reply, OR
          │         • author account is protected
          │
          ├─► [3] TaskMediaHydration                   (depends on [2])
          │       Fetches and decodes images/video for the post.
          │
          ├─► [4] TaskPostEmbeddingSummarizer           (depends on [3])
          │       Calls the LLM summarizer; writes summary to ctx.summary.
          │
          ├─► [5] TaskMultimodalPostEmbeddingWithSummary (depends on [4])
          │       Runs the v2 multimodal embedder with text + media + summary.
          │       Writes embedding to ctx.multimodal_post_embedding_dict["v3"].
          │
          └─► [6] TaskWriteMMEmbeddingSinkV3             (depends on [5])
                  Writes summary + embedding to Manhattan.
                  Publishes to the Strato embedding topic.
```

All steps execute as concurrent `asyncio` tasks; dependency edges are enforced by `Future` objects so independent tasks can run in parallel where the DAG allows.

### Execution Flow: Content Safety (PlanPostSafety)

```
TaskPayload arrives with POST_SAFETY in eligibilities
          │
          ▼
PlanPostSafety.execute()
          │
          ├─► [1] TaskPostSafetyDeluxeFilter
          │       Skips protected accounts and certain content types.
          │
          ├─► [2] TaskRateLimitForPostSafety          (depends on [1])
          │
          ├─► [3] TaskMediaHydration                  (depends on [2])
          │
          ├─► [4] TaskPostSafetyScreenDeluxe          (depends on [3])
          │       Runs the safety classifier; appends to ctx.content_categories.
          │
          ├─► [5a] TaskUPAActionWithLabels             (depends on [4], prod only)
          │        Calls the Strato UPA action-with-labels column.
          │
          └─► [5b] TaskUpsertTweetBoolMetadataToUPA   (depends on [4], prod only)
                   Upserts bool metadata derived from safety labels.
                   Steps [5a] and [5b] run in parallel.
```

---

## Adding a New Plan and Task

### Step 1 — Declare a new eligibility

Open `grox/schedules/types.py` and add a value to `TaskEligibility`:

```python
class TaskEligibility(str, Enum):
    ...
    MULTIMODAL_POST_V6 = "multimodal_post_v6"   # new
```

### Step 2 — Write the task(s)

Create `grox/tasks/task_my_new_work.py`:

```python
from grox.tasks.task import TaskWithPost, TaskContext

class TaskMyNewWork(TaskWithPost):
    """One sentence describing what this task does."""

    DISABLE_RULES = []   # add DisableTaskForNonProd etc. if needed

    async def _exec_with_post(self, ctx: TaskContext, post) -> None:
        result = await some_classifier.classify(post)
        ctx.content_categories.append(result)
```

Sub-class conventions:

- `TaskWithPost` — guards that `ctx.payload.post` is present before calling `_exec_with_post`.
- `TaskWithUser` / `TaskWithUserContext` — same pattern for user and user-context payloads.
- `TaskWithContentAnalysis` — guards on non-empty `ctx.content_categories`.
- Plain `Task` — use when none of the above guards apply.

### Step 3 — Write the plan

Create `grox/plans/plan_my_feature.py`:

```python
from grox.plans.plan import Plan
from grox.schedules.types import TaskEligibility
from grox.tasks.task_filters import TaskMyFeatureFilter
from grox.tasks.task_rate_limit import TaskRateLimitForMyFeature
from grox.tasks.task_media import TaskMediaHydration
from grox.tasks.task_my_new_work import TaskMyNewWork
from grox.tasks.task_pub import TaskPublishKafka

class PlanMyFeature(Plan):
    REQUIRED_ELIGIBILITY = TaskEligibility.MULTIMODAL_POST_V6

    TASKS = {
        "filter":      TaskMyFeatureFilter,
        "rate_limit":  TaskRateLimitForMyFeature,
        "media":       TaskMediaHydration,
        "classify":    TaskMyNewWork,
        "publish":     TaskPublishKafka,
    }

    TASK_DEPENDENCIES = {
        "filter":     set(),
        "rate_limit": {"filter"},
        "media":      {"rate_limit"},
        "classify":   {"media"},
        "publish":    {"classify"},
    }
```

Rules for `TASK_DEPENDENCIES`:
- Every task name in `TASKS` must appear as a key (even if its value is `set()`).
- Dependencies must form a DAG (no cycles).
- Tasks with no dependencies start immediately; tasks with multiple dependencies wait for all of them.

### Step 4 — Register the plan in PlanMaster

Open `grox/plans/plan_master.py` and add the new plan to `ALL_PLANS`:

```python
from grox.plans.plan_my_feature import PlanMyFeature

class PlanMaster:
    ALL_PLANS: list[Plan] = [
        ...
        PlanMyFeature(),
    ]
```

### Step 5 — Stamp eligibility on incoming payloads

Wherever your stream generator or gRPC handler constructs `TaskPayload` objects, add the new eligibility value to the `eligibilities` set so `PlanMaster` will route to your plan.

---

## Key Data Types

`TaskPayload` — the immutable input:
- `post`, `user`, `user_context` — hydrated data objects.
- `eligibilities: set[TaskEligibility]` — which plans should run.
- `task_type` — used by some tasks to choose between variants (e.g. standard vs. deluxe classifiers).

`TaskContext` — the mutable scratch-pad shared across all tasks within one plan execution:
- `payload` — the original `TaskPayload`.
- `content_categories` — list of classification results accumulated by classifier tasks.
- `summary` — text summary written by the summarizer task.
- `multimodal_post_embedding` / `multimodal_post_embedding_dict` — embedding outputs.
- `reply_ranking_results` — reply scorer output.
- `safety_annotations` — PTOS safety annotation object.
- `errors` — list of non-fatal errors collected during execution.

`TaskResult` — the final output of one plan:
- `content_categories`, `multimodal_post_embedding`, `reason`, `success`.

---

## Process Topology

```
main.py
  │
  ├── Dispatcher (multiprocessing child)
  │     └── PriorityTaskGenerator
  │           ├── StreamGenerator A  (Kafka topic, weight W_A)
  │           ├── StreamGenerator B  (recovery queue, weight W_B)
  │           └── ...
  │
  ├── Engine (multiprocessing child)
  │     ├── asyncio event loop
  │     ├── MediaProcessor  (background worker)
  │     ├── ASRProcessor    (background worker)
  │     └── PlanMaster
  │           └── 9 × Plan (run concurrently per payload)
  │
  └── GrpcServer (multiprocessing child)
        └── accepts direct classification requests (bypasses Dispatcher)
```

Dispatcher and Engine communicate through two multiprocessing queues: `task_queue` (Dispatcher → Engine) and `resp_queue` (Engine → Dispatcher). The Engine never touches the stream generators directly; acknowledgement and retry are fully owned by the Dispatcher.
