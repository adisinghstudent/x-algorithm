# Grox Architecture

Grox is the content-understanding pipeline for X's For You feed. It classifies, embeds, and annotates posts as they arrive — handling spam detection, safety screening, PTOS policy enforcement, post embeddings, and reply ranking. This document explains how the system is structured and how to extend it.

---

## 1. Plans vs Tasks

### Task

A **task** is the smallest unit of work. Each task is a Python class that inherits from `Task` (in `grox/tasks/task.py`) and implements a single, focused operation:

- Load a post from storage
- Download and decode media attachments
- Call a classifier or embedder model
- Write results to a sink (Kafka, Manhattan key-value store, etc.)

Tasks are **stateless class methods**. They receive a shared `TaskContext` object and mutate it (e.g. attaching a post object, appending content-category results, or setting the multimodal embedding). Tasks never call each other directly.

Key properties of a task:

- `_exec(ctx: TaskContext) -> None` — the core logic; must be implemented
- `DISABLE_RULES` — an optional list of `DisableTaskRule` classes that can short-circuit execution based on runtime flags
- `should_skip(ctx)` — checked before `_exec`; returns `True` to silently skip without error
- Automatic retry via `tenacity` (2 attempts, 1 s wait between)
- Returns `TaskResultCategory.SUCCESS` or `TaskResultCategory.SKIPPED`

### Plan

A **plan** is a directed acyclic graph (DAG) of tasks. It inherits from `Plan` (in `grox/plans/plan.py`) and declares:

- `TASKS: dict[str, type[Task]]` — maps string keys to task classes
- `TASK_DEPENDENCIES: dict[str, set[str]]` — edges in the DAG (key depends on values)
- `REQUIRED_ELIGIBILITY: TaskEligibility` — a single eligibility flag that must be present in the incoming `TaskPayload` for the plan to run at all

When a plan executes, it launches all tasks concurrently via `asyncio.gather`. Each task waits for its dependencies' futures to resolve before starting. If any upstream task returns `SKIPPED`, all downstream tasks in that chain are also skipped automatically.

A plan produces a `TaskResult` containing merged content categories, the multimodal embedding (if computed), success/error status, and timing.

### Summary

| Concept | Scope | State | Lives in |
|---------|-------|-------|----------|
| Task | single operation | stateless class method | `grox/tasks/` |
| Plan | DAG of tasks | shared `TaskContext` | `grox/plans/` |
| PlanMaster | all plans fan-out | — | `grox/plans/plan_master.py` |


---

## 2. Dispatcher Routes

The **Dispatcher** (`grox/dispatcher.py`) runs in its own OS process and is responsible for feeding work to the Engine. It manages a pool of `TaskGenerator` objects, each of which reads from a different data source (a Kafka stream, a recovery queue, a test feed, etc.) at a configured rate (QPS) and weight.

### Task generators

Each generator type maps to a stream of `TaskPayload` objects. The full list of generator types is in `TaskGeneratorType` (in `grox/config/config.py`):

| Generator type | Source |
|----------------|--------|
| `POST_STREAM` | Live post Kafka stream |
| `POST_STREAM_RECOVERY` | Recovery queue for failed posts |
| `POST_STREAM_TEST` | Synthetic test payloads |
| `POST_STREAM_DELAYED` | Delayed-publish posts |
| `POST_SAFETY_STREAM` | Dedicated safety annotation stream |
| `POST_MIN_TRACTION_STREAM_FOR_GROX` | Posts that crossed a minimum engagement threshold |
| `POST_MIN_TRACTION_STREAM_FOR_GROX_PTOS` | Same, for PTOS policy enforcement |
| `POST_MIN_TRACTION_STREAM_FOR_GROX_MULTI_MODAL` | Same, for multimodal embedding |
| `POST_EMBEDDING_V5_STREAM` | Posts routed to embedding model v5 |
| `POST_EMBEDDING_V5_FOR_REPLY_STREAM` | Reply posts for v5 embedding |
| `POST_EMBEDDING_REQUEST_STREAM_WITH_SUMMARY` | Posts needing summarisation before embedding |
| `POST_EMBEDDING_REQUEST_STREAM_WITH_SUMMARY_RECOVERY` | Recovery for the above |
| `POST_EMBEDDING_REQUEST_STREAM_WITH_SUMMARY_FOR_REPLY_RECOVERY` | Same, for reply posts |
| `SAFETY_PTOS_RECOVERY` | Recovery for PTOS annotation failures |
| `SAFETY_PTOS_DELUXE` | High-priority PTOS stream |
| `REPLY_RANKING_RECOVERY` | Recovery for reply-ranking jobs |

Multiple generators can be active simultaneously. A `PriorityTaskGenerator` wraps them all and samples from each proportionally to its configured weight.

### Flow

```
Kafka / queue sources
        │
        ▼
  TaskGenerator(s)   ← one per stream type, rate-limited to max_qps
        │
  PriorityTaskGenerator  ← weighted round-robin across all active generators
        │
  _fill_loop()       ← runs in Dispatcher process; respects max_in_flight
        │
  task_queue (multiprocessing.Queue)
        │
  Engine._poll_task()
        │
  PlanMaster.exec()
        │
  resp_queue (multiprocessing.Queue)
        │
  Dispatcher._result_loop()  ← acks success; retries on failure (up to max_attempts)
```

The Dispatcher and Engine run as **separate OS processes** sharing two `multiprocessing.Queue` objects (`task_queue` and `resp_queue`) created by the `ScheduleContext` manager. This isolates I/O-heavy stream reading from CPU/GPU-heavy model inference.


---

## 3. Execution Flow: Real Examples

### Example A — Content Safety Classification (`PlanPostSafety`)

Triggered when a `TaskPayload` carries the `POST_SAFETY` eligibility flag (typically sourced from the `POST_SAFETY_STREAM` generator).

**DAG:**

```
task_post_safety_deluxe_filter
        │
task_post_safety_annotation_rate_limit
        │
task_media_hydration
        │
task_post_safety_screen_deluxe
        ├──────────────────────────────┐
task_grok_upa_action_with_labels      │
                        task_upsert_tweet_bool_metadata_to_unified_post_annotations_manhattan
```

**Step-by-step:**

1. **`task_post_safety_deluxe_filter`** — checks eligibility rules (e.g. language, post age). Raises `TaskStopExecution` / returns `SKIPPED` if the post should not be processed. No dependencies; runs immediately.

2. **`task_post_safety_annotation_rate_limit`** — enforces a per-shard rate limit so the downstream classifiers are not overwhelmed. Returns `SKIPPED` if the token bucket is exhausted.

3. **`task_media_hydration`** (`TaskMediaHydrationBanger`) — fetches image/video attachments and decodes them for the classifier. Stores results in `ctx`.

4. **`task_post_safety_screen_deluxe`** — runs the `PostSafetyScreenDeluxe` classifier (a Grok-based model). Appends `ContentCategoryResult` entries to `ctx.content_categories`.

5. **`task_grok_upa_action_with_labels`** — translates classifier output into UPA (Unified Post Annotation) label actions and records them.

6. **`task_upsert_tweet_bool_metadata...`** — writes boolean safety flags to the Manhattan key-value store for consumption by the Home Mixer and other services. This task runs in parallel with step 5 (both depend only on step 4 completing).

---

### Example B — Post Embeddings with Summary (`PlanPostEmbeddingWithSummary`)

Triggered by the `POST_EMBEDDING_WITH_SUMMARY` eligibility flag, sourced from `POST_EMBEDDING_REQUEST_STREAM_WITH_SUMMARY`.

**DAG (linear chain):**

```
task_post_embedding_rate_limit_summary
        │
task_post_embedding_with_summary_filter
        │
task_media_hydration
        │
task_post_embedding_summarizer
        │
task_multimodal_post_embedding_with_summary
        │
task_write_post_embedding_sink_v3
```

**Step-by-step:**

1. **Rate limit** — token-bucket guard for the summarisation + embedding path.
2. **Filter** — skips posts that are too short, deleted, or otherwise ineligible.
3. **Media hydration** — downloads images/video so the embedder can consume multimodal input.
4. **Summarizer** (`TaskPostEmbeddingSummarizer`) — calls the `eapi_summarizer` to produce a text summary of the post, stored in `ctx.summary`.
5. **Multimodal embedding** (`TaskMultimodalPostEmbeddingWithSummary`) — calls the Phoenix embedder with both the post text + summary and any media. Stores the resulting float vector in `ctx.multimodal_post_embedding`.
6. **Sink write** (`TaskWriteMMEmbeddingSinkV3`) — publishes the embedding vector to the downstream embedding index (used by Phoenix retrieval).

---

### Example C — PTOS Safety (`PlanSafetyPtos`)

Triggered by `SAFETY_PTOS`. Uses the same rate-limit → filter → media → classify → write pattern but runs two classifier tasks in series:

```
task_safety_ptos_filter
        │
task_safety_ptos_annotation_rate_limit
        │
task_media_hydration
        │
task_safety_ptos_category_detection   ← outputs post category labels
        │
task_safety_ptos_policy_detection     ← maps categories to policy actions
        │
task_write_safety_post_annotations_result_sink
```

The two-stage classify approach (category first, then policy) lets the policy layer reuse category scores as features without a second model pass.


---

## 4. How to Add a New Plan or Task

### Adding a new Task

1. Create a file in `grox/tasks/`, e.g. `grox/tasks/task_my_feature.py`.

2. Subclass `Task` and implement `_exec`:

```python
from grox.tasks.task import Task, TaskStopExecution
from grox.schedules.types import TaskContext

class TaskMyFeature(Task):
    DISABLE_RULES = []  # add DisableTaskRule subclasses here if needed

    @classmethod
    async def _exec(cls, ctx: TaskContext) -> None:
        post = ctx.payload.post
        if post is None:
            raise TaskStopExecution("no post")
        # do work, mutate ctx as needed
        ctx.reason = "my-feature ran"
```

3. (Optional) Override `_should_skip` to add eligibility checks beyond what the plan's filter task already handles.

4. Write a unit test in `tests/tasks/` using `pytest` and a synthetic `TaskContext`.

### Adding a new Plan

1. Create `grox/plans/plan_my_feature.py`:

```python
from grox.plans.plan import Plan
from grox.schedules.types import TaskEligibility
from grox.tasks.task_rate_limit import TaskRateLimitMyFeature   # or reuse an existing one
from grox.tasks.task_filters import TaskMyFeatureFilter         # optional filter task
from grox.tasks.task_my_feature import TaskMyFeature
from grox.tasks.task_pub import TaskPublishKafka                # or a custom sink

class PlanMyFeature(Plan):
    REQUIRED_ELIGIBILITY = TaskEligibility.MY_FEATURE   # add this value to the enum first

    TASKS = {
        "task_my_feature_filter": TaskMyFeatureFilter,
        "task_my_feature": TaskMyFeature,
        "task_publish_kafka": TaskPublishKafka,
    }

    TASK_DEPENDENCIES = {
        "task_my_feature_filter": set(),
        "task_my_feature": {"task_my_feature_filter"},
        "task_publish_kafka": {"task_my_feature"},
    }
```

2. Add the new eligibility value to `TaskEligibility` in `grox/schedules/types.py`:

```python
class TaskEligibility(str, Enum):
    ...
    MY_FEATURE = "my_feature"
```

3. Register the plan in `PlanMaster.ALL_PLANS` in `grox/plans/plan_master.py`:

```python
from grox.plans.plan_my_feature import PlanMyFeature

class PlanMaster:
    ALL_PLANS: list[Plan] = [
        ...
        PlanMyFeature(),
    ]
```

4. Add a corresponding `TaskGeneratorType` in `grox/config/config.py` and a matching `TaskGenerator` subclass in `grox/generators/stream_generator.py` if this plan needs a new data-source stream. Wire it up in `Dispatcher._get_task_generators()`.

5. In the deployment config (YAML), add the new generator to the `dispatcher.task_generators` list with a `max_qps` and `weight`.

### Checklist

- [ ] New `Task` subclass with `_exec` implemented
- [ ] New `Plan` subclass with `TASKS`, `TASK_DEPENDENCIES`, and `REQUIRED_ELIGIBILITY`
- [ ] `TaskEligibility` enum value added
- [ ] Plan registered in `PlanMaster.ALL_PLANS`
- [ ] (If new stream) `TaskGeneratorType` + `StreamTaskGenerator` + dispatcher wiring
- [ ] Unit tests for the task and plan

---

## 5. System-Level Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                        grox/main.py                         │
│                                                             │
│  ┌──────────────┐  task_queue  ┌──────────────────────────┐ │
│  │  Dispatcher  │ ──────────▶  │         Engine           │ │
│  │  (process)   │              │        (process)         │ │
│  │              │  resp_queue  │                          │ │
│  │  TaskGenerators◀──────────  │  PlanMaster.exec(task)   │ │
│  │  (weighted)  │              │         │                │ │
│  └──────────────┘              │  ┌──────┴──────┐         │ │
│         │                      │  │  Plan(s)    │ ← runs  │ │
│  Kafka / queues                │  │  in parallel│   all   │ │
│                                │  └──────┬──────┘         │ │
│                                │         │                │ │
│                                │  TaskContext (shared)    │ │
│                                │  ┌──────┴──────────────┐ │ │
│                                │  │  Task DAG execution  │ │ │
│                                │  │  (asyncio.gather)    │ │ │
│                                │  └──────────────────────┘ │ │
│                                └──────────────────────────┘ │
│                                                             │
│  ScheduleContext (multiprocessing.Manager) owns queues      │
└─────────────────────────────────────────────────────────────┘

Per-plan task execution (e.g. PlanPostSafety):

  filter ──▶ rate_limit ──▶ media_hydration ──▶ classifier ──┬──▶ upa_action
                                                             └──▶ manhattan_sink
```

Each box in the per-plan diagram is a `Task`; arrows are dependency edges in `TASK_DEPENDENCIES`. Tasks with no incoming edges start immediately; tasks with incoming edges wait for all their dependencies to complete before running.

