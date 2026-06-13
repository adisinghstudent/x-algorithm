# Grox Task Orchestration Architecture

Grox is the content-understanding service inside the For You algorithm. It runs classifiers, embedders, and safety annotators against a continuous stream of posts. This document explains how work is structured and executed, with enough detail to let a new contributor add their own plan or task without reverse-engineering the codebase.

---

## 1. Plans vs. Tasks

### Task

A **task** is the smallest unit of work. It wraps a single call to one classifier, embedder, rate-limiter, filter, or sink. Every task is a subclass of `Task` (defined in `grox/tasks/task.py`).

```
Task (abstract)
├── exec(ctx)          — public entry point; handles metrics, retries, skip/disable logic
├── _exec(ctx)         — override point; subclasses implement their logic here
└── should_skip(ctx)   — checks DISABLE_RULES before executing
```

Convenience base classes narrow what the task can assume about the incoming payload:

| Base class | Guarantee | Raises if missing |
|---|---|---|
| `Task` | Nothing; access `ctx.payload` directly | — |
| `TaskWithPost` | `ctx.payload.post` is not None | `TaskStopExecution` |
| `TaskWithUser` | `ctx.payload.user` is not None | `TaskStopExecution` |
| `TaskWithUserContext` | `ctx.payload.user_context` is not None | `TaskStopExecution` |
| `TaskWithContentAnalysis` | `ctx.payload.grox_content_analysis` is not None | `TaskStopExecution` |

Tasks communicate results through a shared mutable `TaskContext` object that is threaded through the whole plan execution. They do not return values to each other directly — a task writes into `ctx` (e.g. `ctx.content_categories`, `ctx.multimodal_post_embedding_dict`, `ctx.safety_annotations`) and a downstream task reads from there.

**Disable rules** (`grox/tasks/disable_rules.py`) let a task declare environment-level skip conditions (local, dev, non-prod, etc.) without touching the task's logic:

```python
class MyTask(TaskWithPost):
    DISABLE_RULES = [DisableTaskForLocal]
    ...
```

### Plan

A **plan** is a directed acyclic graph (DAG) of tasks for a single content-understanding workload. Every plan has:

- `REQUIRED_ELIGIBILITY` — a `TaskEligibility` enum value that controls whether this plan runs for a given payload.
- `TASKS` — a dict mapping string names to task classes.
- `TASK_DEPENDENCIES` — a dict mapping each task name to the set of task names it must wait for.

Plans are declared purely as data; the execution engine is inherited from `Plan` (defined in `grox/plans/plan.py`).

**Key distinction:** A task is *what to do*. A plan is *when to do it, in what order, and with what other tasks*.

---

## 2. How the Dispatcher Routes Work

The dispatcher (`grox/dispatcher.py`) is a dedicated subprocess that sits between the outside world (Kafka streams, gRPC, test generators) and the engine workers.

```
External streams / gRPC
        │
        ▼
┌──────────────────────┐
│      Dispatcher      │
│  ┌────────────────┐  │
│  │ TaskGenerators │  │  ← one per stream type (POST_STREAM, POST_SAFETY_STREAM,
│  │ (PriorityMux)  │  │    POST_EMBEDDING_V5_STREAM, SAFETY_PTOS_DELUXE, …)
│  └────────┬───────┘  │
│           │ poll()   │
│           ▼          │
│     task_queue       │  ← multiprocessing.Queue[TaskPayload]
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│        Engine        │  ← one or more worker processes
│  asyncio.create_task │
│   → PlanMaster.exec  │
└──────────────────────┘
        │
        ▼
     resp_queue          ← multiprocessing.Queue[TaskResult]
        │
        ▼
   Dispatcher result loop  → ack / retry / drop
```

### TaskPayload and eligibilities

Each item that flows through the system is a `TaskPayload` (a Pydantic model). The most important field is `eligibilities: set[TaskEligibility]`. This set is stamped by the task generator based on which stream the payload came from. For example, a payload that arrived on the `POST_SAFETY_STREAM` generator will have `TaskEligibility.POST_SAFETY` in its eligibilities.

`PlanMaster` uses this set to fan out to plans: it runs *all* plans concurrently but each plan's `_eligible()` check gates execution to only those whose `REQUIRED_ELIGIBILITY` is present.

### Dispatcher fill/result loops

The dispatcher runs three concurrent async tasks:

1. **`_fill_loop`** — polls the `PriorityTaskGenerator` (a weighted round-robin over all configured generators), enforces the `max_in_flight` cap, and puts `TaskPayload` objects on the shared `task_queue`.
2. **`_result_loop`** — drains the `resp_queue`, acks successes back to the source generator, and retries failures up to `max_attempts`.
3. **`_wait_for_queue_connection_shutdown`** — coordinates graceful drain on SIGTERM.

Generator weights and QPS limits are configured via `grox_config.dispatcher.task_generators` and selected by the `TaskGeneratorType` enum.

---

## 3. Execution Flow: Two Real Examples

### Example A — Content Safety Classification (`PlanPostSafety`)

This plan is triggered by `TaskEligibility.POST_SAFETY`, sourced from the `POST_SAFETY_STREAM` generator.

```
TaskPayload {eligibilities: {POST_SAFETY}, post: <Post>}
        │
        ▼ PlanMaster.exec (async gather over all plans)
        │
        ▼ PlanPostSafety.execute()
        │
        ├─ [parallel start, no deps]
        │       task_post_safety_deluxe_filter ────────────────── checks post type / language;
        │                                                          raises TaskStopExecution to skip
        │
        └─ task_post_safety_annotation_rate_limit
           (waits for: task_post_safety_deluxe_filter)            throttles per-post annotation volume
                │
                ▼
           task_media_hydration
           (waits for: task_post_safety_annotation_rate_limit)    fetches images/video frames into Post
                │
                ▼
           task_post_safety_screen_deluxe
           (waits for: task_media_hydration)                      calls PostSafetyDeluxeClassifier;
                │                                                  writes results → ctx.content_categories
                │
                ├─ task_grok_upa_action_with_labels               maps categories → UPA labels; writes to
                │  (waits for: task_post_safety_screen_deluxe)    storage
                │
                └─ task_upsert_tweet_bool_metadata_to_unified_post_annotations_manhattan
                   (waits for: task_post_safety_screen_deluxe)    publishes bool annotations to Manhattan
```

If any task in the dependency chain raises (after 2 retries), the future for that task is marked failed, and all downstream dependents propagate the cancellation. Sibling branches that do not share that dependency continue running.

If a gate task (filter or rate-limiter) returns `SKIPPED`, its dependents are also marked `SKIPPED` — the plan exits cleanly without touching classifiers.

### Example B — Multimodal Post Embeddings V5 (`PlanPostEmbeddingV5`)

Triggered by `TaskEligibility.MM_EMB_V5`, sourced from `POST_EMBEDDING_V5_STREAM`.

```
TaskPayload {eligibilities: {MM_EMB_V5}, post: <Post>}
        │
        ▼ PlanPostEmbeddingV5.execute()
        │
        ├─ task_post_embedding_rate_limit     [no deps]   throttles embedding throughput
              │
              ▼
           task_media_hydration                           fetches media assets
              │
              ▼
           task_asr_transcription                         runs ASR on video ConvoVideo clips;
              │                                           result stored on Post.media objects
              ▼
           task_multimodal_post_embedding_v5              calls MultimodalPostEmbedderV5.embed(),
              │                                           reads ASR transcript from ctx;
              │                                           writes embedding → ctx.multimodal_post_embedding_dict["v5_1"]
              ▼
           task_write_post_embedding_sink_v5              persists embedding to the V5 sink
                                                          (skips Kafka for reply payloads)
```

The embedding is communicated between tasks through `ctx.multimodal_post_embedding_dict`, a plain dict keyed by version string. The `TaskResult` returned by the plan extracts the final embedding from the dict and places it in `result.multimodal_post_embedding`.

---

## 4. How to Add a New Plan or Task

### Adding a new Task

1. Create `grox/tasks/task_<your_name>.py`.
2. Subclass the appropriate base (`TaskWithPost`, `TaskWithUser`, etc.).
3. Implement `_exec_with_post` (or `_exec` if using the bare base).
4. Emit metrics using `Metrics.counter(...)` at the start and on success/error.
5. Write results to the relevant `ctx` field — do not return anything.
6. Optionally, set `DISABLE_RULES = [DisableTaskForLocal]` or a custom rule.

```python
# grox/tasks/task_topic_classifier.py
from grox.tasks.task import TaskWithPost
from grox.schedules.types import TaskContext
from grox.data_loaders.data_types import Post
from monitor.metrics import Metrics

class TaskTopicClassifier(TaskWithPost):
    @classmethod
    async def _exec_with_post(cls, ctx: TaskContext, post: Post) -> None:
        label = await some_classifier.classify(post)
        ctx.content_categories.append(label)
        Metrics.counter("task.topic_classifier.count").add(1)
```

### Adding a new Plan

1. Create `grox/plans/plan_<your_name>.py`.
2. Subclass `Plan`.
3. Add a new `TaskEligibility` value to `TaskEligibility` in `grox/schedules/types.py`.
4. Declare `REQUIRED_ELIGIBILITY`, `TASKS`, and `TASK_DEPENDENCIES`.
5. Register the plan in `PlanMaster.ALL_PLANS` in `grox/plans/plan_master.py`.
6. Add a matching `TaskGeneratorType` and `StreamTaskGenerator` if this plan needs its own input stream. Wire the generator up in `Dispatcher._get_task_generators()`.

```python
# grox/plans/plan_topic_classification.py
from grox.plans.plan import Plan
from grox.schedules.types import TaskEligibility
from grox.tasks.task_media import TaskMediaHydration
from grox.tasks.task_rate_limit import TaskRateLimitDefault
from grox.tasks.task_topic_classifier import TaskTopicClassifier

class PlanTopicClassification(Plan):
    REQUIRED_ELIGIBILITY = TaskEligibility.TOPIC_CLASSIFICATION  # add to enum first

    TASKS = {
        "task_rate_limit": TaskRateLimitDefault,
        "task_media_hydration": TaskMediaHydration,
        "task_topic_classifier": TaskTopicClassifier,
    }

    TASK_DEPENDENCIES = {
        "task_rate_limit": set(),
        "task_media_hydration": {"task_rate_limit"},
        "task_topic_classifier": {"task_media_hydration"},
    }
```

Then in `plan_master.py`:

```python
from grox.plans.plan_topic_classification import PlanTopicClassification

class PlanMaster:
    ALL_PLANS = [
        ...
        PlanTopicClassification(),
    ]
```

**Dependency validation** is enforced in `Plan.__init__` — it raises `ValueError` immediately at startup if any key in `TASK_DEPENDENCIES` references a task name not present in `TASKS`. This catches typos before any traffic flows.

---

## 5. Component Diagram

```
╔═══════════════════════════════════════════════════════════════════╗
║  grox/main.py                                                     ║
║                                                                   ║
║  ┌───────────┐   task_queue   ┌──────────────────────────────┐   ║
║  │ Dispatcher│ ─────────────► │          Engine              │   ║
║  │           │                │                              │   ║
║  │ ┌───────┐ │                │  for each TaskPayload:       │   ║
║  │ │TaskGen│ │                │  asyncio.create_task(        │   ║
║  │ │(mux'd)│ │                │    PlanMaster.exec(payload)  │   ║
║  │ └───────┘ │   resp_queue   │  )                           │   ║
║  │           │ ◄───────────── │                              │   ║
║  └───────────┘                └───────────┬──────────────────┘   ║
║                                           │                       ║
╚═══════════════════════════════════════════╪═══════════════════════╝
                                            │ PlanMaster.exec
                                            ▼
                          asyncio.gather([plan.execute() for plan in ALL_PLANS])
                                            │
                          each plan checks REQUIRED_ELIGIBILITY
                                            │
                    ┌───────────────────────┼───────────────────────┐
                    ▼                       ▼                       ▼
             PlanPostSafety        PlanSafetyPtos         PlanPostEmbeddingV5
             (POST_SAFETY)         (SAFETY_PTOS)           (MM_EMB_V5)
                    │                       │                       │
             DAG of Tasks           DAG of Tasks           DAG of Tasks
             (asyncio futures       (asyncio futures        (asyncio futures
              + dependency           + dependency            + dependency
              graph)                 graph)                  graph)
                    │                       │                       │
             TaskContext ◄──── shared mutable scratch pad ────► TaskContext
             .content_categories            │             .multimodal_post_embedding_dict
             .safety_annotations            │
                                            ▼
                                      TaskResult
                                   (merged by PlanMaster)
                                            │
                                      resp_queue
```

---

## 6. Key Files Reference

| File | Role |
|---|---|
| `grox/tasks/task.py` | Base classes: `Task`, `TaskWithPost`, `TaskWithUser`, etc. |
| `grox/tasks/disable_rules.py` | Environment-level skip rules for tasks |
| `grox/schedules/types.py` | `TaskPayload`, `TaskContext`, `TaskResult`, `TaskEligibility` |
| `grox/plans/plan.py` | `Plan` base class; DAG execution engine |
| `grox/plans/plan_master.py` | `PlanMaster`; fan-out point that runs all registered plans |
| `grox/plans/plan_post_safety.py` | Content safety classification plan |
| `grox/plans/plan_post_embedding_v5.py` | Multimodal embedding V5 plan |
| `grox/plans/plan_post_embedding_with_summary.py` | Embedding with text summarization plan |
| `grox/plans/plan_safety_ptos.py` | PTOS policy enforcement plan |
| `grox/dispatcher.py` | Dispatcher process; task generator mux, fill loop, result loop |
| `grox/engine.py` | Engine process; polls task queue, fans out to `PlanMaster` |
| `grox/main.py` | Entry point; wires Engine, Dispatcher, and gRPC server together |
