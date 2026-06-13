# Grox Architecture

Grox is the content-understanding pipeline for X. It ingests posts from multiple Kafka topics, runs a battery of classifiers, embedders, and safety screeners concurrently, and writes results back to Manhattan/Strato stores and downstream Kafka topics.

---

## Concepts

### Task

A task is the smallest unit of async work. Each task is a stateless Python class extending `Task` (`grox/tasks/task.py`). Because tasks are stateless, all shared state—the original payload, hydrated post objects, computed embeddings—flows through a `TaskContext` object that the plan creates and passes to every task in the plan.

Key parts of a task:

- `DISABLE_RULES` — a list of environment-based rules (`DisableTaskRule` subclasses) evaluated once at startup. If any rule matches, the task is skipped for all payloads in that deployment environment.
- `exec(ctx)` — public entry point. Calls `should_skip()` first; if the task is not skipped it calls the abstract `_exec(ctx)`.
- `_exec(ctx)` — the concrete logic (must be implemented). Tasks read from `ctx` and write results back into `ctx` (e.g., `ctx.multimodal_post_embedding_dict["v5_1"] = ...`).
- `_should_skip(ctx)` — optional per-payload early-exit gate, returns `False` by default.

There are several typed mixin base classes that simplify guard logic. They unwrap a specific field from the payload and raise `TaskStopExecution` if it is absent:

| Mixin | Guards |
|---|---|
| `TaskWithPost` | `ctx.payload.post` |
| `TaskWithUser` | `ctx.payload.user` |
| `TaskWithUserContext` | `ctx.payload.user_context` |
| `TaskWithContentAnalysis` | `ctx.payload.grox_content_analysis` |

Two specialised task families appear throughout the task directory:

- **`TaskFilter` subclasses** (`grox/tasks/task_filters.py`) — raise `TaskStopExecution` when the post does not meet the criteria for this plan (e.g., is a reply, is a private account). This propagates a `SKIPPED` result to every downstream task in the plan's DAG.
- **`TaskRateLimit` subclasses** (`grox/tasks/task_rate_limit.py`) — use a `TTLCache(maxsize=10_000, ttl=60)` keyed by post ID to deduplicate. A post that has already been processed within the TTL window causes all downstream tasks to be skipped.

### Plan

A plan is a named, directed-acyclic graph (DAG) of tasks that together handle one processing concern (spam detection, multimodal embedding, safety scoring, etc.). Each plan is a Python class extending `Plan` (`grox/plans/plan.py`) and declares three class-level fields:

```python
class PlanPostEmbeddingV5(Plan):
    REQUIRED_ELIGIBILITY = TaskEligibility.MM_EMB_V5

    TASKS = {
        "rate_limit":   TaskRateLimitMmEmbV5,
        "media":        TaskMediaHydration,
        "asr":          TaskASRTranscription,
        "embedding":    TaskMultimodalPostEmbeddingV5,
        "write_sink":   TaskWriteMmEmbeddingSinkV5,
    }

    TASK_DEPENDENCIES = {
        "media":      {"rate_limit"},
        "asr":        {"media"},
        "embedding":  {"asr"},
        "write_sink": {"embedding"},
    }
```

- **`REQUIRED_ELIGIBILITY`** — a `TaskEligibility` enum value. If the incoming `TaskPayload` does not include this eligibility flag the plan's `execute()` returns `None` immediately without running any tasks. This is the primary fan-out gate.
- **`TASKS`** — a string-keyed registry mapping task names to task classes.
- **`TASK_DEPENDENCIES`** — an adjacency map expressing which task(s) each task must wait for. Tasks with no entry in this dict can start immediately.

At startup `Plan.__init__` validates the dependency graph, failing fast if any name referenced in `TASK_DEPENDENCIES` is missing from `TASKS`.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              grox/main.py                                   │
│  serve() — creates shared ScheduleContext (task_queue, resp_queue)          │
│           — starts Dispatcher process, Engine process, gRPC server          │
└────────────────┬───────────────────────────────────────────────┬────────────┘
                 │                                               │
      ┌──────────▼──────────┐                        ┌──────────▼──────────┐
      │  Dispatcher process  │                        │   Engine process    │
      │  grox/dispatcher.py  │                        │  grox/engine.py     │
      │                      │                        │                     │
      │  PriorityTaskGenerator                        │  dequeues payload   │
      │  ├── StreamGen A (w=3)│  ──TaskPayload──►     │  PlanMaster.exec()  │
      │  ├── StreamGen B (w=1)│     task_queue        │                     │
      │  └── StreamGen C (w=2)│                        │  ◄─── TaskResult   │
      │                      │  ◄──TaskResult──        │                    │
      │  ack / retry logic    │     resp_queue         │                    │
      └──────────────────────┘                        └─────────────────────┘
```

### Dispatcher (`grox/dispatcher.py`)

The dispatcher runs in its own process and multiplexes multiple Kafka topic streams into the shared `task_queue`. It does not decide which plans run — that is controlled solely by the eligibility flags stamped on each payload.

1. `_get_task_generators()` is a large `match` statement over `TaskGeneratorType` enum values. Each case constructs a `StreamTaskGenerator` subclass and associates it with a weight.
2. All generators are wrapped in a `PriorityTaskGenerator`. On each poll cycle, the priority generator does a weighted random selection among the generators that currently have a ready payload, implementing weighted fair-sharing across topics.
3. Each `StreamTaskGenerator` subclass declares `ELIGIBILITIES_TO_INJECT` — the set of `TaskEligibility` flags stamped onto every `TaskPayload` produced from that Kafka topic.
4. The dispatcher tracks each payload as in-flight. The result loop processes responses from `resp_queue`: successes trigger a Kafka offset commit (`ack()`); failures re-enqueue the payload up to `max_attempts` times, then ack anyway to avoid infinite loops.

Example eligibility injection by source:

| Stream | Kafka topic | Eligibilities injected |
|---|---|---|
| `PostStreamTaskGenerator` | `CONTENT_UNDERSTANDING_REALTIME_UNIFIED_POSTS` | `SPAM_COMMENT`, `REPLY_RANKING` |
| `PostEmbeddingV5StreamTaskGenerator` | `GROX_MULTIMODAL_EMBEDDING_REQUESTS_WITH_SUMMARY` | `MM_EMB_V5` |
| `PostSafetyStreamTaskGenerator` | `GROX_POST_SAFETY_REQUESTS` | `POST_SAFETY` |

### Engine (`grox/engine.py`)

The engine runs in its own process. It dequeues `TaskPayload` items from `task_queue` and calls `PlanMaster.exec(task)`. The result goes onto `resp_queue`.

### PlanMaster (`grox/plans/plan_master.py`)

`PlanMaster` holds the canonical list of all registered plans:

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

`PlanMaster.exec(task)`:

1. Fans out to all 9 plans simultaneously via `asyncio.gather`.
2. Filters out `None` results (plans that returned early due to eligibility mismatch).
3. Calls `merge_results()` to produce a single `TaskResult`:
   - Unions `content_categories` from all plans.
   - Takes `min` task_started_at and `max` task_finished_at.
   - Picks the first non-null `multimodal_post_embedding`.
   - ANDs all `success` flags; joins error strings.

---

## Execution Flow: Post Embedding (V5)

This traces a post arriving from the `GROX_MULTIMODAL_EMBEDDING_REQUESTS_WITH_SUMMARY` Kafka topic.

```
[Kafka Topic: GROX_MULTIMODAL_EMBEDDING_REQUESTS_WITH_SUMMARY]
        │
        │  PostEmbeddingV5StreamTaskGenerator
        │  stamps eligibilities = {MM_EMB_V5}
        │
        ▼
[task_queue]  ──────►  Engine.dequeue()
                              │
                              ▼
                       PlanMaster.exec(payload)
                              │
             ┌────────────────┼────────────────── ... ──┐
             │                │                         │
       PlanPostEmbeddingV5    PlanPostSafety       (other plans)
       (MM_EMB_V5 ✓)          (POST_SAFETY ✗)      (no matching
             │                 returns None          eligibility,
             │                                       return None)
             │
    TaskContext created
             │
    ┌────────┴──────────────────────────────────────────┐
    │                                                   │
    TaskRateLimitMmEmbV5                                │
    (TTLCache check — skip if seen in last 60s)        │
    result: SUCCESS or SKIPPED ──────────────►  Future resolved
             │
    TaskMediaHydration
    (await rate_limit future)
    fetch image/video URLs, attach to ctx.media
    result: SUCCESS
             │
    TaskASRTranscription
    (await media future)
    transcribe audio track if present
    result: SUCCESS
             │
    TaskMultimodalPostEmbeddingV5
    (await asr future)
    run transformer inference
    writes ctx.multimodal_post_embedding_dict["v5_1"]
    result: SUCCESS
             │
    TaskWriteMmEmbeddingSinkV5
    (await embedding future)
    write vector to Manhattan store
    (skips Kafka write for replies)
    result: SUCCESS
             └──────────────► TaskResult (embedding, timing, success=True)
                                       │
                              PlanMaster.merge_results()
                                       │
                              merged TaskResult ──► resp_queue
                                       │
                              Dispatcher: ack Kafka offset
```

### Execution Flow: Content Safety Classification (PTOS)

A post arriving on the PTOS safety topic gets `POST_SAFETY_PTOS` eligibility injected, activating `PlanSafetyPtos`. That plan runs:

1. `TaskRateLimitSafetyPtos` — deduplication guard
2. `TaskFilterSafetyPtos` — eligibility filter (public account, not a reply, etc.)
3. `TaskLoadPostWithNotFoundRetry` — fetch full post object; retry on 404
4. `TaskSafetyPtosCategoryClassifier` — run PTOS category model; writes `ctx.ptos_categories`
5. `TaskSafetyPtosPolicyEnforcer` — apply policy thresholds; writes `ctx.content_categories`
6. `TaskWriteSafetyPostAnnotationsResultSink` — persist annotations to Strato/Manhattan

---

## How to Add a New Plan

### 1. Define a `TaskEligibility` enum value

In `grox/schedules/types.py`, add a new member to `TaskEligibility`:

```python
class TaskEligibility(str, Enum):
    ...
    MY_NEW_FEATURE = "my_new_feature"
```

### 2. Wire up the source stream

In `grox/generators/stream_generator.py`, either add `MY_NEW_FEATURE` to an existing generator's `ELIGIBILITIES_TO_INJECT`, or create a new `StreamTaskGenerator` subclass pointing to the relevant Kafka topic and injecting the new eligibility.

If you create a new generator, also add a new `TaskGeneratorType` enum value and a matching `case` branch in `Dispatcher._get_task_generators()` (`grox/dispatcher.py`).

### 3. Write your tasks

Create task files in `grox/tasks/`. Each task class must implement `_exec(ctx)`. Use the mixin bases (`TaskWithPost`, etc.) to guard on required context fields, and raise `TaskStopExecution` to skip downstream work cleanly.

```python
# grox/tasks/task_my_classifier.py
from grox.tasks.task import Task, TaskWithPost
from grox.schedules.types import TaskContext, TaskResultCategory

class TaskMyClassifier(TaskWithPost):
    async def _exec(self, ctx: TaskContext) -> TaskResultCategory:
        result = await my_model.classify(ctx.post.text)
        ctx.content_categories.append(result)
        return TaskResultCategory.SUCCESS
```

### 4. Create the plan

Create a new file in `grox/plans/`. Declare `REQUIRED_ELIGIBILITY`, `TASKS`, and `TASK_DEPENDENCIES`:

```python
# grox/plans/plan_my_feature.py
from grox.plans.plan import Plan
from grox.schedules.types import TaskEligibility
from grox.tasks.task_rate_limit import TaskRateLimitMyFeature
from grox.tasks.task_my_classifier import TaskMyClassifier
from grox.tasks.task_write_my_sink import TaskWriteMySink

class PlanMyFeature(Plan):
    REQUIRED_ELIGIBILITY = TaskEligibility.MY_NEW_FEATURE

    TASKS = {
        "rate_limit": TaskRateLimitMyFeature,
        "classify":   TaskMyClassifier,
        "write_sink": TaskWriteMySink,
    }

    TASK_DEPENDENCIES = {
        "classify":   {"rate_limit"},
        "write_sink": {"classify"},
    }
```

### 5. Register the plan in PlanMaster

In `grox/plans/plan_master.py`, import your plan and add it to `ALL_PLANS`:

```python
from grox.plans.plan_my_feature import PlanMyFeature

class PlanMaster:
    ALL_PLANS = [
        ...
        PlanMyFeature(),
    ]
```

That is all that is required. `PlanMaster.exec()` will automatically include your plan in every `asyncio.gather` fan-out; the eligibility check inside your plan's `execute()` ensures it runs only for payloads that carry `MY_NEW_FEATURE`.

---

## Key Design Decisions

**Eligibility flags are the only routing mechanism.** There is no central router that decides which plan handles which post. Every plan is always offered every payload, and each plan accepts or rejects it based on the single `REQUIRED_ELIGIBILITY` check. This makes it trivial to have a post processed by multiple plans simultaneously (e.g., both embedding and safety) without any coordination logic.

**Async DAGs, not a step function.** Within a plan, tasks that do not depend on each other run concurrently. The `asyncio.Future` per-edge mechanism means only the declared ordering constraints are enforced; independent branches run in parallel even within a single plan.

**Skip propagation is explicit.** When a filter or rate-limit task raises `TaskStopExecution`, its future resolves as `SKIPPED`. Every downstream task checks the result of its awaited futures before running its own logic. This means a single early-exit near the top of the DAG cleanly cancels all downstream work without special cancellation machinery.

**No dynamic discovery.** Every plan, task, stream generator, and disable rule is registered explicitly in code. There is no filesystem scan or import hook. This makes the dependency graph easy to reason about statically and ensures startup validation (the `Plan.__init__` DAG check) catches configuration errors immediately.
