# grox Architecture

grox is the content-understanding pipeline for the X For You Feed Algorithm. It classifies posts
for spam, safety, and content quality; embeds posts for recommendation; and ranks replies — all
driven by a shared task-execution engine built around two core abstractions: **plans** and
**tasks**.

---

## Core Concepts

### TaskPayload

`TaskPayload` (defined in `grox/schedules/types.py`) is the unit of work that flows through the
system. It carries:

- `payload_id` — unique message ID (sourced from the Kafka message offset).
- `post` — the `Post` object being processed (text, media, ancestors, user).
- `eligibilities` — a `set[TaskEligibility]` that controls which plans activate. Examples:
  `SPAM_COMMENT`, `BANGER_INITIAL_SCREEN`, `MM_EMB_V5`, `SAFETY_PTOS`, `POST_SAFETY`.
- `task_type` — the `TaskGeneratorType` of the Kafka stream that produced this payload. Some
  tasks branch on this (e.g. `SAFETY_PTOS_DELUXE` selects a higher-quality classifier).
- `attempt` — retry counter incremented by the Dispatcher on failure.

The eligibilities on a payload are set by the stream generator that reads the Kafka topic. A
payload from `PostStreamTaskGenerator` carries `{SPAM_COMMENT, REPLY_RANKING}`; a payload from
`PostSafetyStreamTaskGenerator` carries `{POST_SAFETY}`. One payload can activate multiple plans.

### Task

A **task** is a single, atomic unit of work. Every task is a class that:

1. Extends `Task` (or a convenience subclass like `TaskWithPost`, `TaskWithUser`,
   `TaskWithContentAnalysis`).
2. Implements `async _exec(ctx: TaskContext) -> None` (or the typed variant).
3. Raises `TaskStopExecution` to signal a graceful skip (does not count as an error).
4. Optionally declares `DISABLE_RULES` — a list of `DisableTaskRule` subclasses (e.g.
   `DisableTaskForLocal`, `DisableTaskForDev`) that short-circuit the task in certain environments.

The base `Task.exec` method wraps execution with retry logic (2 attempts, 1-second backoff),
metrics counters (`task.exec.count`, `task.exec.success.count`, `task.exec.failed.count`), and
skip/disable handling.

The `TaskContext` (also in `grox/schedules/types.py`) is a mutable bag that tasks read from and
write to:

- `ctx.payload` — the original `TaskPayload`.
- `ctx.content_categories` — list of `ContentCategoryResult` objects appended by classifiers.
- `ctx.multimodal_post_embedding_dict` — keyed by model version (`"v3"`, `"v5_1"`, etc.).
- `ctx.summary` — text summary produced by a summarizer task.
- `ctx.safety_annotations` — populated by PTOS category detection.
- `ctx.reply_ranking_results` — populated by the reply ranking task.
- `ctx.errors` — list of exceptions; non-empty means the plan failed.

#### Task subclass hierarchy

```
Task
├── TaskWithPost          — requires ctx.payload.post
├── TaskWithUser          — requires ctx.payload.user
├── TaskWithUserContext   — requires ctx.payload.user_context
├── TaskWithContentAnalysis — requires ctx.payload.grox_content_analysis
├── TaskFilter / TaskFilterWithPost / TaskFilterWithUser
│     raises TaskStopExecution when the post does not meet eligibility criteria
└── TaskRateLimit / TaskRateLimitWithPost / TaskRateLimitWithUser
      uses a TTLCache to deduplicate post IDs within a 60-second window
```

### Plan

A **plan** is a named, self-contained pipeline for one concern (spam detection, post embedding,
safety screening, etc.). Every plan is a class that:

1. Extends `Plan` (from `grox/plans/plan.py`).
2. Declares `REQUIRED_ELIGIBILITY` — the single `TaskEligibility` flag that must be present on
   the payload for the plan to activate.
3. Declares `TASKS` — a `dict[str, type[Task]]` mapping logical step names to task classes.
4. Declares `TASK_DEPENDENCIES` — a `dict[str, set[str]]` expressing the DAG of execution order.

When `Plan.execute(payload)` is called:

1. It checks `REQUIRED_ELIGIBILITY`; if missing it returns `None` immediately.
2. It creates a `TaskContext` and a `Future` for every step that another step depends on.
3. It schedules all tasks with `asyncio.gather`. Each task awaits its dependency futures before
   running.
4. If any dependency returns `TaskResultCategory.SKIPPED`, all downstream tasks are also skipped.
5. After all tasks complete, it returns a `TaskResult` with aggregated categories, embedding,
   timings, and errors.

#### Concrete plans

| Plan class | `REQUIRED_ELIGIBILITY` | Purpose |
|---|---|---|
| `PlanSpamComment` | `SPAM_COMMENT` | Detect reply spam |
| `PlanInitialBanger` | `BANGER_INITIAL_SCREEN` | Score post quality / content categories |
| `PlanPostSafety` | `POST_SAFETY` | Screen popular posts for policy violations |
| `PlanSafetyPtos` | `SAFETY_PTOS` | PTOS (Post-Tweet-On-Screen) policy enforcement |
| `PlanReplyRanking` | `REPLY_RANKING` | Score replies for ranking |
| `PlanPostEmbeddingWithSummary` | `POST_EMBEDDING_WITH_SUMMARY` | Multimodal embedding v3 (original posts only) |
| `PlanPostEmbeddingWithSummaryForReply` | `POST_EMBEDDING_WITH_SUMMARY_FOR_REPLY` | Multimodal embedding v3 (replies) |
| `PlanPostEmbeddingV5` | `MM_EMB_V5` | Multimodal embedding v5 (original + replies) |
| `PlanPostEmbeddingV5ForReply` | `MM_EMB_V5_FOR_REPLY` | Multimodal embedding v5 (reply stream) |

### PlanMaster

`PlanMaster` (in `grox/plans/plan_master.py`) holds the authoritative list of all active plans
and is the single entry point for the Engine:

```python
class PlanMaster:
    ALL_PLANS: list[Plan] = [
        PlanInitialBanger(), PlanPostSafety(), PlanSpamComment(),
        PlanPostEmbeddingWithSummary(), PlanPostEmbeddingWithSummaryForReply(),
        PlanPostEmbeddingV5(), PlanPostEmbeddingV5ForReply(),
        PlanReplyRanking(), PlanSafetyPtos(),
    ]

    @classmethod
    async def exec(cls, task: TaskPayload) -> TaskResult:
        results = await asyncio.gather(*[p.execute(task) for p in cls.ALL_PLANS])
        return cls.merge_results(task, [r for r in results if r is not None])
```

All plans execute concurrently via `asyncio.gather`. Each plan self-gates on its own eligibility
flag, so only plans whose `REQUIRED_ELIGIBILITY` is present in `task.eligibilities` do any real
work. `merge_results` merges `content_categories` from all plans, selects the first non-None
`multimodal_post_embedding`, and aggregates success/error/timing.

---

## System Architecture Diagram

```
  Kafka Topics
  ┌─────────────────────────────────────────────────────────────────────────┐
  │  CONTENT_UNDERSTANDING_REALTIME_UNIFIED_POSTS  ──► PostStreamTaskGen    │
  │  ...POSTS_MIN_TRACTION_FOR_GROX                ──► MinTractionTaskGen   │
  │  ...POSTS_MIN_TRACTION_FOR_GROX_PTOS           ──► MinTractionPtosGen  │
  │  GROX_MULTIMODAL_EMBEDDING_REQUESTS_WITH_SUMMARY ─► EmbSummaryTaskGen  │
  │  GROX_MULTIMODAL_EMBEDDING_REQUESTS_V5         ──► EmbV5TaskGen        │
  │  CONTENT_UNDERSTANDING_REALTIME_UNIFIED_POSTS_POPULAR ──► SafetyGen    │
  │  SAFETY_PTOS_RECOVERY  ──► SafetyPtosRecoveryGen                       │
  │  SAFETY_PTOS_DELUXE    ──► SafetyPtosDeluxeGen                         │
  │  ... (recovery topics, reply topics, etc.)                              │
  └────────────────────────────┬────────────────────────────────────────────┘
                               │ StreamTaskGenerator.poll()
                               │ injects TaskEligibility set into TaskPayload
                               ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │                         Dispatcher (own Process)                          │
  │                                                                            │
  │  PriorityTaskGenerator ◄── weighted random selection across all streams  │
  │       │                                                                   │
  │       │ _fill_loop: enforces max_in_flight limit                          │
  │       ▼                                                                   │
  │   task_queue (multiprocessing.Queue[TaskPayload])                         │
  │                                                  ◄── _result_loop        │
  │   resp_queue (multiprocessing.Queue[TaskResult])                          │
  │       └── on failure: retry up to max_attempts; then ack and log error   │
  └───────────────────┬──────────────────────────────────────────────────────┘
                      │
           (shared inter-process queues)
                      │
  ┌───────────────────▼──────────────────────────────────────────────────────┐
  │                          Engine (own Process)                              │
  │                                                                            │
  │  _run_task(TaskPayload):                                                   │
  │       └── PlanMaster.exec(task)                                            │
  │                │                                                           │
  │                │  asyncio.gather — all plans run concurrently              │
  │                ▼                                                           │
  │    ┌───────────────────────────────────────────────────────────────────┐  │
  │    │  PlanSpamComment     PlanPostSafety     PlanSafetyPtos    ...     │  │
  │    │  (eligible?)         (eligible?)        (eligible?)              │  │
  │    │      │                   │                   │                   │  │
  │    │   TASK DAG            TASK DAG            TASK DAG              │  │
  │    │  filter ──► rate      filter ──► rate    filter ──► rate        │  │
  │    │  limit ──► media      limit ──► media    limit ──► media        │  │
  │    │  hydrate ──► detect   hydrate ──► screen  hydrate ──► category  │  │
  │    │  ──► publish          ──► action          ──► policy ──► sink   │  │
  │    └───────────────────────────────────────────────────────────────────┘  │
  │                │                                                           │
  │         TaskResult (merged across all plans)                               │
  │                │                                                           │
  │         put on resp_queue                                                  │
  └──────────────────────────────────────────────────────────────────────────┘
```

---

## Execution Flow: PTOS Safety Classification (end-to-end trace)

This traces a post arriving on the `SAFETY_PTOS_DELUXE` Kafka topic through to the annotation
being written to Manhattan.

**1. `SafetyPtosDeluxeStreamTaskGenerator` polls Kafka**

In `grox/generators/stream_generator.py`:
```python
class SafetyPtosDeluxeStreamTaskGenerator(StreamTaskGenerator):
    TASK_GENERATOR_TYPE = TaskGeneratorType.SAFETY_PTOS_DELUXE
    ELIGIBILITIES_TO_INJECT = {TaskEligibility.SAFETY_PTOS}

    def _get_loader(self):
        return KafkaPostLoader(KafkaTopicName.SAFETY_PTOS_DELUXE)
```
The loader deserializes the Kafka message into a `Post` and the generator wraps it in:
```python
TaskPayload(
    payload_id=msg.mid,
    post=post,
    task_type=TaskGeneratorType.SAFETY_PTOS_DELUXE,
    eligibilities={TaskEligibility.SAFETY_PTOS},
)
```

**2. Dispatcher puts payload on `task_queue`**

`Dispatcher._fill_loop` calls `_submit_task`, which puts the `TaskPayload` on the
`multiprocessing.Queue`. The in-flight set is updated and a metric counter fires.

**3. Engine picks up the task**

`Engine._run` polls `task_queue` and calls `asyncio.create_task(self._run_task(task))`.
`_run_task` calls `PlanMaster.exec(task)`.

**4. PlanMaster fans out to all plans**

`asyncio.gather` launches all nine plans concurrently. Every plan except `PlanSafetyPtos`
returns `None` because `TaskEligibility.SAFETY_PTOS` is not in their `REQUIRED_ELIGIBILITY`.

**5. `PlanSafetyPtos.execute(payload)` runs**

From `grox/plans/plan_safety_ptos.py`:
```python
class PlanSafetyPtos(Plan):
    REQUIRED_ELIGIBILITY = TaskEligibility.SAFETY_PTOS
    TASKS = {
        "task_safety_ptos_filter":                    TaskSafetyPtosFilter,
        "task_safety_ptos_annotation_rate_limit":     TaskRateLimitSafetyPtosAnnotationWithPost,
        "task_media_hydration":                       TaskMediaHydration,
        "task_safety_ptos_category_detection":        TaskSafetyPtosCategoryDetection,
        "task_safety_ptos_policy_detection":          TaskSafetyPtosPolicyDetection,
        "task_write_safety_post_annotations_result_sink": TaskWriteSafetyPostAnnotationsResultSink,
    }
    TASK_DEPENDENCIES = {
        "task_safety_ptos_filter":                 {},
        "task_safety_ptos_annotation_rate_limit":  {"task_safety_ptos_filter"},
        "task_media_hydration":                    {"task_safety_ptos_annotation_rate_limit"},
        "task_safety_ptos_category_detection":     {"task_media_hydration"},
        "task_safety_ptos_policy_detection":       {"task_safety_ptos_category_detection"},
        "task_write_safety_post_annotations_result_sink": {"task_safety_ptos_policy_detection"},
    }
```

The six tasks form a linear chain. `Plan._execute_task` awaits dependency futures before calling
`task.exec(ctx)`.

**Step-by-step task execution:**

- `TaskSafetyPtosFilter` — checks that `post.user` is not None; raises `TaskStopExecution` to
  skip if missing, propagating SKIPPED to all downstream tasks.
- `TaskRateLimitSafetyPtosAnnotationWithPost` — checks a TTLCache keyed by `post.id`.
  Deluxe requests use a separate cache (`POST_CACHE_FOR_SAFETY_PTOS_DELUXE`). Raises
  `TaskStopExecution` on cache hit.
- `TaskMediaHydration` — calls `MediaProcessor.process(post)` to download and attach media bytes
  to the `Post` object so classifiers have image/video data.
- `TaskSafetyPtosCategoryDetection` — detects which category to use based on `task_type`:
  ```python
  is_deluxe = ctx.payload.task_type == TaskGeneratorType.SAFETY_PTOS_DELUXE
  active_classifier = cls.deluxe_classifier if is_deluxe else cls.classifier
  safety_annotations = await active_classifier.classify_post(post)
  ctx.safety_annotations = safety_annotations
  ```
  The deluxe classifier uses `ModelName.VLM_PRIMARY_CRITICAL`; the standard one uses
  `ModelName.VLM_SAFETY`.
- `TaskSafetyPtosPolicyDetection` — reads `ctx.safety_annotations` and applies policy decision
  logic.
- `TaskWriteSafetyPostAnnotationsResultSink` — writes the final `ctx.safety_annotations` to
  Manhattan via `StratoPostAnnotations`.

**6. Plan returns `TaskResult`**

`TaskResult` carries `content_categories`, timing fields, `success`, and any errors from
`ctx.errors`.

**7. Engine puts result on `resp_queue`**

`_run_task` calls `self._resp_queue.put(res)`.

**8. Dispatcher acknowledges the Kafka message**

`Dispatcher._result_loop` polls `resp_queue`. On success, it calls
`self._task_generator.ack(result)`, which propagates to `SafetyPtosDeluxeStreamTaskGenerator.ack`
and commits the Kafka offset via `self._loader.ack(result.task.payload_id, True)`.

---

## Execution Flow: Post Embedding V5 (end-to-end trace)

This traces a post arriving on the multimodal embedding V5 stream.

**Source:** `PostEmbeddingV5StreamTaskGenerator` reads from
`GROX_MULTIMODAL_EMBEDDING_REQUESTS_WITH_SUMMARY` and injects
`eligibilities={TaskEligibility.MM_EMB_V5}`.

**Plan:** `PlanPostEmbeddingV5` runs with this five-step linear chain:

```
TaskRateLimitEmbeddingV5
    └─► TaskMediaHydration
            └─► TaskASRTranscription   (downloads ASR transcript for videos)
                    └─► TaskMultimodalPostEmbeddingV5
                                └─► TaskWriteMMEmbeddingSinkV5SkipKafkaForReplies
```

- `TaskRateLimitEmbeddingV5` — TTLCache dedup (60 s window, 10k entries).
- `TaskMediaHydration` — downloads images/video bytes.
- `TaskASRTranscription` — transcribes video audio via `ASRProcessor`; attaches transcript to
  `m.convo_video.asr_transcript`.
- `TaskMultimodalPostEmbeddingV5` — collects transcripts from all video media, calls
  `MultimodalPostEmbedderV5().embed(post, transcript=...)`, stores result in
  `ctx.multimodal_post_embedding_dict["v5_1"]`.
- `TaskWriteMMEmbeddingSinkV5SkipKafkaForReplies` — reads `ctx.multimodal_post_embedding_dict["v5_1"]`,
  writes to Manhattan via `StratoPostMultimodalEmbeddingMhSearchAiNoCache`, and publishes to Kafka
  via `TaskPublishEmbeddingV5Kafka` only if the post is not a reply (`not post.ancestors`).

---

## Dispatcher Route Map

`Dispatcher._get_task_generators` (in `grox/dispatcher.py`) reads `grox_config.dispatcher.task_generators`
and constructs a `PriorityTaskGenerator` from the configured list. The `match` statement maps
each `TaskGeneratorType` enum value to a concrete generator class:

| `TaskGeneratorType` | `StreamTaskGenerator` class | Injected eligibilities |
|---|---|---|
| `POST_STREAM` | `PostStreamTaskGenerator` | `SPAM_COMMENT`, `REPLY_RANKING` |
| `POST_STREAM_RECOVERY` | `PostStreamRecoveryTaskGenerator` | `BANGER_INITIAL_SCREEN` |
| `POST_STREAM_TEST` | `PostStreamTestTaskGenerator` | `BANGER_INITIAL_SCREEN` |
| `POST_STREAM_DELAYED` | `PostStreamDelayedTaskGenerator` | _(none)_ |
| `POST_SAFETY_STREAM` | `PostSafetyStreamTaskGenerator` | `POST_SAFETY` |
| `POST_MIN_TRACTION_STREAM_FOR_GROX` | `MinTractionPostStreamForGroxTaskGenerator` | `BANGER_INITIAL_SCREEN` |
| `POST_MIN_TRACTION_STREAM_FOR_GROX_PTOS` | `MinTractionPostStreamForGroxPtosTaskGenerator` | `SAFETY_PTOS` |
| `POST_MIN_TRACTION_STREAM_FOR_GROX_MULTI_MODAL` | `MinTractionPostStreamForGroxMultiModalTaskGenerator` | `POST_EMBEDDING_WITH_SUMMARY_FOR_REPLY` |
| `POST_EMBEDDING_REQUEST_STREAM_WITH_SUMMARY` | `PostEmbeddingRequestWithSummaryStreamTaskGenerator` | `POST_EMBEDDING_WITH_SUMMARY` |
| `POST_EMBEDDING_REQUEST_STREAM_WITH_SUMMARY_RECOVERY` | `PostEmbeddingRequestWithSummaryRecoveryStreamTaskGenerator` | `POST_EMBEDDING_WITH_SUMMARY` |
| `POST_EMBEDDING_REQUEST_STREAM_WITH_SUMMARY_FOR_REPLY_RECOVERY` | `PostEmbeddingRequestWithSummaryForReplyRecoveryStreamTaskGenerator` | `POST_EMBEDDING_WITH_SUMMARY_FOR_REPLY` |
| `POST_EMBEDDING_V5_STREAM` | `PostEmbeddingV5StreamTaskGenerator` | `MM_EMB_V5` |
| `POST_EMBEDDING_V5_FOR_REPLY_STREAM` | `PostEmbeddingV5ForReplyStreamTaskGenerator` | `MM_EMB_V5_FOR_REPLY` |
| `REPLY_RANKING_RECOVERY` | `ReplyRankingRecoveryTaskGenerator` | `REPLY_RANKING` |
| `SAFETY_PTOS_RECOVERY` | `SafetyPtosRecoveryStreamTaskGenerator` | `SAFETY_PTOS` |
| `SAFETY_PTOS_DELUXE` | `SafetyPtosDeluxeStreamTaskGenerator` | `SAFETY_PTOS` |

`PriorityTaskGenerator` selects among active generators using weighted random choice. Each
generator's weight and QPS limit come from config. Completed payloads are acknowledged back to
the originating generator so the Kafka offset is committed.

---

## How to Add a New Plan

Below is the concrete sequence of changes, based on the patterns already in the codebase.

**1. Add a `TaskEligibility` entry** in `grox/schedules/types.py`:
```python
class TaskEligibility(str, Enum):
    ...
    MY_NEW_FEATURE = "my_new_feature"
```

**2. Write your task classes** in `grox/tasks/task_my_feature.py`. Extend the right base:

```python
from grox.tasks.task import TaskWithPost, TaskResultCategory
from grox.schedules.types import TaskContext
from grox.data_loaders.data_types import Post

class TaskMyFeatureClassifier(TaskWithPost):
    classifier = MyClassifier()

    @classmethod
    async def _exec_with_post(cls, ctx: TaskContext, post: Post) -> None:
        result = await cls.classifier.classify(post)
        ctx.content_categories.extend(result)
```

For a filter task (skips downstream work early):
```python
from grox.tasks.task_filters import TaskFilterWithPost

class TaskMyFeatureFilter(TaskFilterWithPost):
    @classmethod
    async def _eligible_with_post(cls, post: Post, ctx: TaskContext) -> bool:
        return post.user is not None   # your eligibility logic
```

For a rate-limit task (deduplicates within a TTL window):
```python
from grox.tasks.task_rate_limit import TaskRateLimitWithPost
from cachetools import TTLCache

class TaskRateLimitMyFeature(TaskRateLimitWithPost):
    _cache = TTLCache(maxsize=10_000, ttl=60)

    @classmethod
    async def _eligible_with_post(cls, post: Post, ctx: TaskContext) -> bool:
        if post.id not in cls._cache:
            cls._cache[post.id] = True
            return True
        return False
```

**3. Create the plan** in `grox/plans/plan_my_feature.py`:

```python
from grox.plans.plan import Plan
from grox.schedules.types import TaskEligibility
from grox.tasks.task_filters import TaskMyFeatureFilter
from grox.tasks.task_rate_limit import TaskRateLimitMyFeature
from grox.tasks.task_media import TaskMediaHydration
from grox.tasks.task_my_feature import TaskMyFeatureClassifier
from grox.tasks.task_pub import TaskPublishKafka

class PlanMyFeature(Plan):
    REQUIRED_ELIGIBILITY = TaskEligibility.MY_NEW_FEATURE

    TASKS = {
        "task_filter":        TaskMyFeatureFilter,
        "task_rate_limit":    TaskRateLimitMyFeature,
        "task_media":         TaskMediaHydration,
        "task_classify":      TaskMyFeatureClassifier,
        "task_publish":       TaskPublishKafka,
    }

    TASK_DEPENDENCIES = {
        "task_filter":     set(),
        "task_rate_limit": {"task_filter"},
        "task_media":      {"task_rate_limit"},
        "task_classify":   {"task_media"},
        "task_publish":    {"task_classify"},
    }
```

Every key in `TASK_DEPENDENCIES` must also exist as a key in `TASKS`. The `Plan.__init__`
validates this at startup and raises `ValueError` on a mismatch.

**4. Register the plan in `PlanMaster`** in `grox/plans/plan_master.py`:

```python
from grox.plans.plan_my_feature import PlanMyFeature

class PlanMaster:
    ALL_PLANS: list[Plan] = [
        ...
        PlanMyFeature(),      # add here
    ]
```

**5. Add a `TaskGeneratorType`** in `grox/config/config.py` (not shown above but follows the
same `Enum` pattern as `TaskEligibility`):
```python
class TaskGeneratorType(str, Enum):
    ...
    MY_NEW_FEATURE_STREAM = "my_new_feature_stream"
```

**6. Create a stream generator** in `grox/generators/stream_generator.py`:

```python
class MyFeatureStreamTaskGenerator(StreamTaskGenerator):
    TASK_GENERATOR_TYPE = TaskGeneratorType.MY_NEW_FEATURE_STREAM
    ELIGIBILITIES_TO_INJECT = {TaskEligibility.MY_NEW_FEATURE}

    def _get_loader(self):
        return KafkaPostLoader(KafkaTopicName.MY_NEW_FEATURE_TOPIC)
```

**7. Wire the generator in the Dispatcher** in `grox/dispatcher.py` inside
`_get_task_generators`:

```python
case TaskGeneratorType.MY_NEW_FEATURE_STREAM:
    generators.append((
        MyFeatureStreamTaskGenerator(task_generator_config.max_qps),
        task_generator_config.weight,
    ))
```

**8. Add the Kafka topic** to `KafkaTopicName` in `grox/config/config.py` and configure the
generator in the deployment config (under `dispatcher.task_generators`).

---

## Directory Reference

```
grox/
├── main.py                     — entry point: starts Engine, Dispatcher, GrpcServer
├── engine.py                   — Engine: polls task_queue, calls PlanMaster, puts on resp_queue
├── dispatcher.py               — Dispatcher: reads Kafka, manages in-flight tasks, retries
├── __init__.py                 — (empty)
│
├── plans/
│   ├── plan.py                 — Plan ABC: DAG scheduler, eligibility check, metrics
│   ├── plan_master.py          — PlanMaster: all plans, concurrent fan-out, merge
│   ├── plan_spam_comment.py    — SPAM_COMMENT pipeline
│   ├── plan_initial_banger.py  — BANGER_INITIAL_SCREEN pipeline
│   ├── plan_post_safety.py     — POST_SAFETY pipeline
│   ├── plan_safety_ptos.py     — SAFETY_PTOS pipeline
│   ├── plan_reply_ranking.py   — REPLY_RANKING pipeline
│   ├── plan_post_embedding_with_summary.py
│   ├── plan_post_embedding_with_summary_for_reply.py
│   ├── plan_post_embedding_v5.py
│   └── plan_post_embedding_v5_for_reply.py
│
├── tasks/
│   ├── task.py                 — Task ABC, TaskWithPost/User/ContentAnalysis, TaskContext
│   ├── task_filters.py         — TaskFilter subclasses (spam, banger, PTOS, safety, embedding)
│   ├── task_rate_limit.py      — TaskRateLimit subclasses (TTLCache per feature)
│   ├── task_media.py           — TaskMediaHydration (downloads images/video)
│   ├── task_asr.py             — TaskASRTranscription (speech-to-text for video)
│   ├── task_spam_detection.py  — TaskSpamDetection (calls SpamEapiLowFollowerClassifier)
│   ├── task_post_safety_screen_deluxe.py — TaskPostSafetyScreenDeluxe
│   ├── task_safety_ptos_category.py — TaskSafetyPtosCategoryDetection
│   ├── task_safety_ptos_policy.py   — TaskSafetyPtosPolicyDetection
│   ├── task_multimodal_post_embedding.py — TaskMultimodalPostEmbeddingWithSummary/V5
│   ├── task_summarizer_for_post_embedding.py
│   ├── task_banger_screen.py   — TaskBangerScreen
│   ├── task_rank_replies.py    — TaskRankReplies
│   ├── task_grok_upa_action_with_labels.py
│   ├── task_pub.py             — TaskPublishKafka, TaskWriteReplySpamManhattan, etc.
│   ├── task_write_mm_embedding_sink.py — TaskWriteMMEmbeddingSinkV3/V5/...
│   ├── task_write_safety_post_annotations_result_sink.py
│   ├── task_embedding_pub.py   — TaskPublishEmbeddingV4/V5Kafka
│   ├── task_load_post_with_not_found_retry.py
│   ├── task_load_post_with_summary.py
│   ├── task_load_user_recent_posts.py
│   └── disable_rules.py        — DisableTaskForLocal/Dev/NonProd/NonMmEmbProd
│
├── generators/
│   ├── task_generator.py       — TaskGenerator ABC, PriorityTaskGenerator (weighted random)
│   └── stream_generator.py     — StreamTaskGenerator + all concrete Kafka-backed generators
│
├── schedules/
│   ├── types.py                — TaskPayload, TaskResult, TaskContext, TaskEligibility
│   ├── context.py              — ScheduleContext (multiprocessing shared queues/events)
│   └── init.py                 — per-process initialization (logging, metrics, etc.)
│
├── classifiers/content/
│   ├── classifier.py           — base Classifier class
│   ├── spam.py                 — SpamEapiLowFollowerClassifier
│   ├── safety_ptos.py          — SafetyPtosCategoryClassifier
│   ├── post_safety_screen_deluxe.py
│   ├── banger_initial_screen.py
│   └── reply_ranking.py
│
├── embedder/
│   ├── multimodal_post_embedder_v2.py — MultimodalPostEmbedderV2 (models: qwen3, v4)
│   └── multimodal_post_embedder_v5.py — MultimodalPostEmbedderV5
│
├── summarizer/
│   ├── summarizer.py
│   ├── eapi_summarizer.py
│   └── post_embedding_summarizer.py
│
├── data_loaders/
│   ├── kafka_loader.py         — KafkaPostLoader, KafkaAdPostLoader, ...
│   ├── strato_loader.py        — StratoLoader wrappers
│   ├── message_queue_loader.py — MessageQueueLoader ABC
│   └── asr_processor.py        — ASRProcessor singleton
│
└── lib/
    ├── utils.py                — camel_to_snake and other helpers
    └── stream.py               — async stream utilities
```
