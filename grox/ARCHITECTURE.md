# Grox Task Orchestration Architecture

Grox is the content-understanding pipeline for the For You feed. It runs classifiers,
embedders, and safety screens against every post that passes through the system. This
document explains how the work is organized so you can read, debug, or extend it
without digging through every file first.

---

## Plans vs Tasks

**A task** is a single, atomic unit of work — one classifier call, one media hydration
step, one database write. It lives in `grox/tasks/` and implements a single `_exec()`
method. Tasks are stateless classes; they read from and write to a shared `TaskContext`
that flows through the plan.

**A plan** is a directed acyclic graph (DAG) of tasks for one logical workload. It
lives in `grox/plans/` and declares exactly two things:

- `TASKS` — a `dict[str, type[Task]]` mapping a stable task key to a task class.
- `TASK_DEPENDENCIES` — a `dict[str, set[str]]` mapping each task key to the set of
  task keys that must complete before it runs.

A plan also declares `REQUIRED_ELIGIBILITY`, a single `TaskEligibility` enum value.
A plan only runs for a given post if that eligibility flag is present in
`TaskPayload.eligibilities`; otherwise `Plan.execute()` returns `None` immediately and
the post is skipped for that workload without any cost.

The key distinction: a **task** knows how to do one thing; a **plan** decides what
order things happen in and which results must be ready before the next step can start.

---

## Dispatcher and Engine: how work flows in

```
External streams (Kafka / live queue)
           │
           ▼
    ┌─────────────┐
    │  Dispatcher │  reads weighted task generators, applies backpressure
    └──────┬──────┘
           │  puts TaskPayload onto shared task_queue
           ▼
    ┌─────────────┐
    │   Engine    │  polls task_queue in a tight loop
    └──────┬──────┘
           │  calls PlanMaster.exec(task)
           ▼
    ┌──────────────┐
    │  PlanMaster  │  fans out to all plans concurrently
    └──────┬───────┘
           │  each Plan.execute() runs its task DAG
           ▼
    TaskResult → resp_queue → Dispatcher → ack / retry / publish
```

**Dispatcher** (`grox/dispatcher.py`) manages two parallel queues: a batch queue (for
high-throughput Kafka traffic) and a live queue (lower-latency path). It polls the
response queue, acknowledges successful tasks back to the originating generator, and
re-enqueues failures up to `max_attempts` times.

**Engine** (`grox/engine.py`) runs in a separate `multiprocessing.Process`. It polls
the task queue and calls `PlanMaster.exec()` for each payload, then pushes the
`TaskResult` onto the response queue.

Both share a `grox/schedules/context.py` context that holds the multiprocessing
`Manager` and its queues (`task_queue`, `resp_queue`, `live_task_queue`,
`live_resp_queue`), the shutdown event, and the queue-connection-shutdown event.

---

## Plan execution internals

When `Plan.execute(task)` runs for an eligible payload:

1. A `TaskContext` is created. This is the mutable scratchpad shared across all tasks
   within the plan — it holds `content_categories`, `summary`, `multimodal_post_embedding_dict`,
   `reply_ranking_results`, `safety_annotations`, `available_topics`, and `errors`.
2. An `asyncio.Future` is created for every task that appears as a dependency of another
   task (the `deps` set computed at `__init__` time).
3. `asyncio.gather()` launches `_execute_task()` coroutines for **all** tasks simultaneously.
4. Inside `_execute_task()`, a task first `await`s its dependency futures. Once all
   upstream futures resolve, the task runs `Task.exec(ctx)`. If any dependency resolved
   to `TaskResultCategory.SKIPPED`, the downstream task is also marked SKIPPED without
   running (filter short-circuits propagate down the DAG).
5. When the task finishes, its future is resolved so downstream tasks can proceed.
6. If any task raises an exception, the future is rejected, the exception propagates to
   `asyncio.gather()`, and the error is recorded in `ctx.errors`.
7. After all tasks settle, a `TaskResult` is built from `ctx` and returned. Timing,
   metrics, and cleanup happen in a `finally` block.

Tasks themselves have tenacity-based retries (2 attempts by default) and an optional
`DISABLE_RULES` list checked before `_exec()`. Disable rules let tasks self-disable
for non-production environments without plan changes (see `grox/tasks/disable_rules.py`).

---

## Execution flow: PlanPostEmbeddingV5 (post embeddings)

This plan runs when `TaskEligibility.MM_EMB_V5` is present.

```
TaskRateLimitEmbeddingV5
         │
         ▼
TaskMediaHydration          ← fetches images / video metadata
         │
         ▼
TaskASRTranscription        ← transcribes video audio (skips GIFs)
         │
         ▼
TaskMultimodalPostEmbeddingV5   ← runs MultimodalPostEmbedderV5,
         │                         reads ASR transcript, stores in ctx["v5_1"]
         ▼
TaskWriteMMEmbeddingSinkV5SkipKafkaForReplies
                            ← writes embedding to Strato (Manhattan SearchAI)
                              publishes to Kafka (skipped for reply posts)
```

The rate-limit task uses a `TTLCache(maxsize=10000, ttl=60)` keyed on post ID. If a
post was seen within the last 60 seconds, the task raises `TaskStopExecution`, which
propagates the `SKIPPED` sentinel through every downstream task and skips the entire
plan for that post.

---

## Execution flow: PlanSafetyPtos (PTOS policy enforcement)

This plan runs when `TaskEligibility.SAFETY_PTOS` is present.

```
TaskSafetyPtosFilter        ← checks user exists; raises TaskStopExecution otherwise
         │
         ▼
TaskRateLimitSafetyPtosAnnotationWithPost
         │
         ▼
TaskMediaHydration
         │
         ▼
TaskSafetyPtosCategoryDetection   ← classifies post into PTOS content categories
         │
         ▼
TaskSafetyPtosPolicyDetection     ← applies policy rules on top of categories
         │
         ▼
TaskWriteSafetyPostAnnotationsResultSink
                            ← persists annotations (prod-only via disable rule)
```

---

## PlanMaster: fan-out and result merging

`PlanMaster` (`grox/plans/plan_master.py`) holds the authoritative list of all active
plans and is the only entry point that `Engine` calls.

```python
ALL_PLANS = [
    PlanInitialBanger(),
    PlanPostSafety(),
    PlanSpamComment(),
    PlanPostEmbeddingWithSummary(),
    PlanPostEmbeddingWithSummaryForReply(),
    PlanPostEmbeddingV5(),
    PlanPostEmbeddingV5ForReply(),
    PlanReplyRanking(),
    PlanSafetyPtos(),
]
```

`PlanMaster.exec()` runs all plans concurrently with `asyncio.gather()`. Plans that
find their eligibility flag absent return `None` immediately. The non-`None` results
are merged into a single `TaskResult`:

- `content_categories` — concatenated from all plans.
- `multimodal_post_embedding` — taken from the first plan that produced one (at most
  one embedding plan is eligible per payload at a given time).
- `success` — `True` only if every plan succeeded.
- `task_started_at` / `task_finished_at` — min/max across plans.

---

## How to add a new plan or task

### Adding a task

1. Create `grox/tasks/task_<name>.py`.
2. Subclass the appropriate base (`Task`, `TaskWithPost`, `TaskWithUser`,
   `TaskWithContentAnalysis`, etc.) from `grox/tasks/task.py`.
3. Implement `async def _exec(self, ctx: TaskContext) -> TaskResultCategory`.
   Read inputs from `ctx` (e.g., `ctx.task.post`). Write outputs back to `ctx`
   (e.g., `ctx.content_categories.extend(results)`).
4. Optionally add a `DISABLE_RULES` list from `grox/tasks/disable_rules.py` if the
   task should be a no-op in certain environments.

```python
from grox.tasks.task import TaskWithPost, TaskResultCategory
from grox.schedules.types import TaskContext

class TaskMyClassifier(TaskWithPost):
    async def _exec(self, ctx: TaskContext) -> TaskResultCategory:
        results = await MyClassifier.classify(ctx.task.post)
        ctx.content_categories.extend(results)
        return TaskResultCategory.SUCCESS
```

### Adding a plan

1. Create `grox/plans/plan_<name>.py`.
2. Subclass `Plan` from `grox/plans/plan.py`.
3. Declare the `REQUIRED_ELIGIBILITY` (an existing or new `TaskEligibility` value from
   `grox/schedules/types.py`).
4. Declare `TASKS` and `TASK_DEPENDENCIES`. Make sure every key in
   `TASK_DEPENDENCIES` also appears in `TASKS` — the `Plan.__init__` will raise if not.
5. Register the plan in `PlanMaster.ALL_PLANS` in `grox/plans/plan_master.py`.
6. If you added a new `TaskEligibility` value, add the corresponding logic in the
   upstream service that builds `TaskPayload.eligibilities`.

```python
from grox.plans.plan import Plan
from grox.schedules.types import TaskEligibility
from grox.tasks.task_media import TaskMediaHydration
from grox.tasks.task_rate_limit import TaskRateLimitMyPlan
from grox.tasks.task_my_classifier import TaskMyClassifier
from grox.tasks.task_pub import TaskPublishKafka

class PlanMyFeature(Plan):
    REQUIRED_ELIGIBILITY = TaskEligibility.MY_FEATURE

    TASKS = {
        "task_rate_limit": TaskRateLimitMyPlan,
        "task_media_hydration": TaskMediaHydration,
        "task_my_classifier": TaskMyClassifier,
        "task_publish_kafka": TaskPublishKafka,
    }

    TASK_DEPENDENCIES = {
        "task_rate_limit": set(),
        "task_media_hydration": {"task_rate_limit"},
        "task_my_classifier": {"task_media_hydration"},
        "task_publish_kafka": {"task_my_classifier"},
    }
```

Then in `plan_master.py`:

```python
from grox.plans.plan_my_feature import PlanMyFeature

class PlanMaster:
    ALL_PLANS = [
        ...
        PlanMyFeature(),
    ]
```

---

## Full system diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                         GROX SERVICE                                │
│                                                                     │
│  ┌────────────┐   task_queue   ┌────────────┐                      │
│  │ Dispatcher │───────────────▶│   Engine   │                      │
│  │            │◀───────────────│            │                      │
│  └──────┬─────┘   resp_queue   └─────┬──────┘                      │
│         │                           │                              │
│  Kafka / live                  PlanMaster.exec(TaskPayload)         │
│  generators                         │                              │
│  (weighted)                   asyncio.gather(all plans)             │
│                                     │                              │
│               ┌─────────────────────┼──────────────────────┐       │
│               │                     │                      │       │
│         PlanInitialBanger   PlanPostEmbeddingV5    PlanSafetyPtos  │
│         PlanPostSafety      PlanPostEmbV5ForReply  PlanSpamComment │
│         PlanReplyRanking    PlanPostEmbWithSummary  ...            │
│               │                     │                      │       │
│         (each plan skips            │                      │       │
│          if not eligible)     Task DAG execution            │       │
│                                     │                      │       │
│                              ┌──────▼──────┐               │       │
│                              │ TaskContext │  (shared       │       │
│                              │ (scratchpad)│   within plan) │       │
│                              └──────┬──────┘               │       │
│                                     │                      │       │
│                              TaskResult (per plan)          │       │
│                                     │                      │       │
│                         PlanMaster.merge_results()          │       │
│                                     │                      │       │
│                              Final TaskResult               │       │
└─────────────────────────────────────────────────────────────────────┘

Within a plan (example: PlanPostEmbeddingV5):

  [rate_limit] ──▶ [media_hydration] ──▶ [asr_transcription]
                                                  │
                                      [multimodal_embedding_v5]
                                                  │
                                          [write_sink / kafka]

Tasks without dependencies run immediately.
Tasks with dependencies await upstream futures.
A SKIPPED result from any task propagates to all downstream tasks.
```

---

## Key types reference

| Type | Location | Purpose |
|------|----------|---------|
| `TaskPayload` | `grox/schedules/types.py` | Immutable input: post, user, eligibilities, attempt count |
| `TaskContext` | `grox/schedules/types.py` | Mutable scratchpad shared within one plan execution |
| `TaskResult` | `grox/schedules/types.py` | Output of a plan: categories, embedding, success/error |
| `TaskEligibility` | `grox/schedules/types.py` | Enum gating which plans run for a given post |
| `TaskResultCategory` | `grox/tasks/task.py` | `SUCCESS` or `SKIPPED` — controls dependency propagation |
| `Plan` | `grox/plans/plan.py` | Abstract base: DAG definition + async execution |
| `Task` | `grox/tasks/task.py` | Abstract base: single unit of work with retry + disable rules |
| `PlanMaster` | `grox/plans/plan_master.py` | Runs all plans, merges results |
| `Engine` | `grox/engine.py` | Worker process: dequeues tasks, calls PlanMaster |
| `Dispatcher` | `grox/dispatcher.py` | Ingestion process: reads generators, acks results |
