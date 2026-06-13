# Grox Task Orchestration Architecture

Grox is the content-understanding pipeline for the X For You feed. It processes posts arriving via Kafka and produces annotations (content categories, embeddings, safety labels, spam scores) that downstream ranking services consume.

---

## Concepts

### Task

A `Task` is the smallest unit of work. Each task encapsulates a single operation — fetching media, calling a classifier, rate-limiting, writing to a sink — and operates on a shared `TaskContext` that accumulates results across the pipeline.

Key properties:

- Implemented as a class with a single `async _exec(ctx)` classmethod (stateless; all state lives in `ctx`).
- Public entry point `exec()` wraps `_exec` with a 2-attempt retry and emits OpenTelemetry counters.
- A task declares `DISABLE_RULES` — environment-gated conditions (e.g., non-prod, non-mm-emb-prod) that cause it to be skipped entirely.
- `TaskStopExecution` is raised by a task to signal a voluntary skip (e.g., the post fails a filter, or a required field is absent). This propagates downstream: any task whose dependency resolved as SKIPPED is also skipped without executing.
- Convenience base classes exist for common preconditions: `TaskWithPost`, `TaskWithUser`, `TaskWithUserContext`, `TaskWithContentAnalysis`. These unwrap the payload and raise `TaskStopExecution` automatically when the required field is missing.

### Plan

A `Plan` is a directed acyclic graph (DAG) of tasks, executed for a specific workload type (e.g., spam detection, post embedding, safety classification).

Each concrete plan declares three class-level attributes:

| Attribute | Type | Purpose |
|---|---|---|
| `REQUIRED_ELIGIBILITY` | `TaskEligibility` enum | The eligibility flag that must be present on the payload for this plan to run at all. |
| `TASKS` | `dict[str, type[Task]]` | Map of logical name → Task class. |
| `TASK_DEPENDENCIES` | `dict[str, set[str]]` | Map of task name → set of task names that must complete first. |

On `execute`, the plan allocates an `asyncio.Future` for every task that appears as a dependency, launches all tasks concurrently with `asyncio.gather`, and uses the futures for synchronization. A task awaits its dependency futures before running; if any dependency is SKIPPED, the task is SKIPPED without executing.

---

## System Layers

```
Kafka streams
     │
     ▼
┌─────────────────────────────┐
│        Dispatcher           │  (grox/dispatcher.py)
│  PriorityTaskGenerator      │  reads from N weighted Kafka streams,
│  → stamps TaskEligibility   │  stamps eligibility flags on each payload,
│  → enqueues to task_queue   │  puts into inter-process task_queue
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│          Engine             │  (grox/engine.py)
│  polls task_queue           │  spawns one async task per payload,
│  → PlanMaster.exec(task)    │  puts TaskResult into resp_queue
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│        PlanMaster           │  (grox/plans/plan_master.py)
│  runs ALL plans in parallel │  each plan self-filters on eligibility,
│  → asyncio.gather(plans)    │  results are merged into one TaskResult
└─────────────┬───────────────┘
              │
      ┌───────┴────────┐
      ▼                ▼
 Plan A (runs)    Plan B (skipped — eligibility not present)
      │
      ▼
┌─────────────────────────────┐
│    Plan.execute (DAG)       │
│  tasks run concurrently,    │
│  synced by asyncio.Future   │
│  filter → rate-limit →      │
│  hydrate → infer → sink     │
└─────────────────────────────┘
```

### Dispatcher (`grox/dispatcher.py`)

The dispatcher runs in a dedicated process. It holds a `PriorityTaskGenerator` that wraps multiple `StreamTaskGenerator` instances, each backed by a Kafka consumer reading from a specific topic. Streams are selected with weighted random sampling, so high-priority topics (e.g., banger initial screen) can be given more capacity than lower-priority ones.

Each `StreamTaskGenerator` stamps a fixed set of `TaskEligibility` flags onto every `TaskPayload` it produces. This is how a Kafka message arriving on the `mm_emb_v5` topic ends up with `TaskEligibility.MM_EMB_V5` set — the generator stamps it, and the plan checks for it.

### Engine (`grox/engine.py`)

The engine polls `task_queue` in a tight loop, wraps each `TaskPayload` in an async coroutine calling `PlanMaster.exec`, and puts the resulting `TaskResult` onto `resp_queue` for the response writer.

### PlanMaster (`grox/plans/plan_master.py`)

`PlanMaster` holds a static list of all nine concrete plans:

```
PlanInitialBanger
PlanPostSafety
PlanSpamComment
PlanPostEmbeddingWithSummary
PlanPostEmbeddingWithSummaryForReply
PlanPostEmbeddingV5
PlanPostEmbeddingV5ForReply
PlanReplyRanking
PlanSafetyPtos
```

On every `exec` call it runs all nine plans concurrently with `asyncio.gather`. Each plan's `execute` method calls `_eligible` first — if the required eligibility flag is absent from the payload, the plan returns `None` immediately without doing any work. Results from eligible plans are merged: content categories are concatenated, the multimodal embedding is taken from the first non-null result, and success is `all(r.success for r in results)`.

---

## Plans Catalogue

| Plan | Eligibility flag | Purpose |
|---|---|---|
| `PlanInitialBanger` | `BANGER_INITIAL_SCREEN` | Detects high-velocity viral posts; applies moderation labels |
| `PlanPostSafety` | `POST_SAFETY` | Runs the deluxe safety classifier; applies bool metadata labels |
| `PlanSpamComment` | `SPAM_COMMENT` | Detects spam in reply context; writes reply-spam annotations |
| `PlanPostEmbeddingWithSummary` | `POST_EMBEDDING_WITH_SUMMARY` | Generates v3 multimodal embeddings with a Grok text summary |
| `PlanPostEmbeddingWithSummaryForReply` | `POST_EMBEDDING_WITH_SUMMARY_FOR_REPLY` | Same as above but for reply posts |
| `PlanPostEmbeddingV5` | `MM_EMB_V5` | Generates v5 embeddings with ASR audio transcription |
| `PlanPostEmbeddingV5ForReply` | `MM_EMB_V5_FOR_REPLY` | Same as above but for reply posts; also writes Kafka |
| `PlanReplyRanking` | `REPLY_RANKING` | Scores and ranks replies under a post |
| `PlanSafetyPtos` | `SAFETY_PTOS` | PTOS (policy and terms of service) safety classification |

---

## Execution Flow: Post Safety Classification (`PlanPostSafety`)

This example walks through a post arriving with the `POST_SAFETY` eligibility flag set.

**DAG:**

```
task_post_safety_deluxe_filter
         │
         ▼
task_post_safety_annotation_rate_limit
         │
         ▼
task_media_hydration
         │
         ▼
task_post_safety_screen_deluxe ──────────────────────┐
         │                                           │
         ▼                                           ▼
task_grok_upa_action_with_labels     task_upsert_tweet_bool_metadata_to_unified_post_annotations_manhattan
```

**Step-by-step:**

1. `task_post_safety_deluxe_filter` — checks the post against hard filter rules (e.g., already annotated, not a qualifying post type). Raises `TaskStopExecution` if ineligible, which propagates a SKIPPED result to every downstream task.

2. `task_post_safety_annotation_rate_limit` — checks a TTLCache-backed rate limiter (60 s window). If the post was already processed recently, raises `TaskStopExecution`. This prevents re-annotating the same post within the window.

3. `task_media_hydration` — fetches media assets (images, video thumbnails) and attaches them to the post object so classifiers have visual context.

4. `task_post_safety_screen_deluxe` — calls `PostSafetyDeluxeClassifier.classify(post)` and appends the resulting `ContentCategoryResult` entries to `ctx.content_categories`. This is where the actual ML inference happens.

5a. `task_grok_upa_action_with_labels` — reads `ctx.content_categories`, extracts `tweet_bool_metadata` labels, and calls the Strato action to apply moderation enforcement. Disabled in non-prod via `DisableTaskForNonProd`.

5b. `task_upsert_tweet_bool_metadata_to_unified_post_annotations_manhattan` — writes the safety bool metadata (nsfw, gore, spam flags) to Manhattan (the persistent key-value store) and publishes to Kafka for downstream consumers.

Steps 5a and 5b run in parallel because neither depends on the other.

---

## Execution Flow: Post Embedding v5 (`PlanPostEmbeddingV5`)

This plan produces multimodal embeddings that Phoenix uses for retrieval.

**DAG:**

```
task_post_embedding_rate_limit
         │
         ▼
task_media_hydration
         │
         ▼
task_asr_transcription
         │
         ▼
task_multimodal_post_embedding_v5
         │
         ▼
task_write_post_embedding_sink_v5
```

**Step-by-step:**

1. `task_post_embedding_rate_limit` — TTLCache rate limiter for the v5 embedding pipeline.

2. `task_media_hydration` — fetches media assets.

3. `task_asr_transcription` — runs automatic speech recognition on video content, attaching a text transcript to the post. The embedder uses this transcript as an additional input modality.

4. `task_multimodal_post_embedding_v5` — calls the V5 embedder (which reads text, images, and ASR transcript), writes the resulting float vector into `ctx.multimodal_post_embedding_dict["v5_1"]`, and sets `ctx.multimodal_post_embedding` for the merged result.

5. `task_write_post_embedding_sink_v5` — serializes the embedding as a `SimpleTweetEmbedding` thrift, writes to Manhattan, and publishes to the v5 Kafka topic (skips Kafka for reply posts in the non-reply variant).

---

## How to Add a New Plan

1. **Define the eligibility flag.** Add a new entry to `TaskEligibility` in `grox/schedules/types.py`:

   ```python
   class TaskEligibility(str, Enum):
       ...
       MY_NEW_WORKLOAD = "my_new_workload"
   ```

2. **Write the tasks.** Create task classes in `grox/tasks/`, each extending `Task` (or `TaskWithPost`, `TaskWithUser`, etc.) and implementing `_exec` (or the appropriate `_exec_with_*` hook):

   ```python
   # grox/tasks/task_my_classifier.py
   from grox.tasks.task import TaskWithPost
   from grox.schedules.types import TaskContext
   from grox.data_loaders.data_types import Post

   class TaskMyClassifier(TaskWithPost):
       @classmethod
       async def _exec_with_post(cls, ctx: TaskContext, post: Post) -> None:
           result = await MyClassifier.classify(post)
           ctx.content_categories.extend(result)
   ```

3. **Write the plan.** Create `grox/plans/plan_my_new_workload.py`:

   ```python
   from grox.plans.plan import Plan
   from grox.schedules.types import TaskEligibility
   from grox.tasks.task_filters import TaskMyFilter
   from grox.tasks.task_rate_limit import TaskRateLimitMyWorkload
   from grox.tasks.task_media import TaskMediaHydration
   from grox.tasks.task_my_classifier import TaskMyClassifier
   from grox.tasks.task_my_sink import TaskMyResultSink

   class PlanMyNewWorkload(Plan):
       REQUIRED_ELIGIBILITY = TaskEligibility.MY_NEW_WORKLOAD

       TASKS = {
           "task_my_filter": TaskMyFilter,
           "task_my_rate_limit": TaskRateLimitMyWorkload,
           "task_media_hydration": TaskMediaHydration,
           "task_my_classifier": TaskMyClassifier,
           "task_my_result_sink": TaskMyResultSink,
       }

       TASK_DEPENDENCIES = {
           "task_my_filter": set(),
           "task_my_rate_limit": {"task_my_filter"},
           "task_media_hydration": {"task_my_rate_limit"},
           "task_my_classifier": {"task_media_hydration"},
           "task_my_result_sink": {"task_my_classifier"},
       }
   ```

   The dependency dict is a DAG: an empty set means "no dependencies" (runs immediately). Tasks with the same set of predecessors run in parallel.

4. **Register the plan in PlanMaster.** Add an instance of your plan to `ALL_PLANS` in `grox/plans/plan_master.py`:

   ```python
   from grox.plans.plan_my_new_workload import PlanMyNewWorkload

   class PlanMaster:
       ALL_PLANS: list[Plan] = [
           ...
           PlanMyNewWorkload(),
       ]
   ```

5. **Wire the Kafka source.** In the dispatcher configuration, add a `StreamTaskGenerator` for the new Kafka topic, setting the eligibility flags to include `MY_NEW_WORKLOAD`. The dispatcher will route messages from that topic to all plans that understand the flag.

---

## Key Design Decisions

**Why fan out to all plans and let each self-filter?**
It avoids a central routing table that needs updating whenever a new plan is added. Adding a plan only requires registering it in `PlanMaster.ALL_PLANS`; eligibility logic stays co-located with the plan.

**Why asyncio.Future for intra-plan dependencies instead of a topological sort?**
All tasks launch immediately via `asyncio.gather`; futures act as lightweight barriers. Tasks that have no dependencies start running right away. Tasks that share no dependency path run in true parallel. This avoids the latency overhead of serial topological scheduling.

**Why propagate SKIPPED transitively?**
A filter or rate limiter raising `TaskStopExecution` short-circuits the entire downstream chain without any special-case logic in the engine. Plans do not need to know which tasks are "gates" — they only need to model the dependency edges.

**Why TTLCache for rate limiting instead of a distributed cache?**
Each engine process maintains its own in-process cache (60 s TTL, 10k entries). This avoids a network round-trip on every payload and is sufficient for deduplication across restarts, given the short processing window for any given post.
