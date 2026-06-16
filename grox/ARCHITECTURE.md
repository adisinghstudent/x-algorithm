# Grox Task Orchestration Architecture

Grox is the content-understanding pipeline that runs classifiers, embedders, and annotators on posts. This document explains how the plan/task abstraction works, how the dispatcher routes work, and how to extend the system.

---

## Plans vs Tasks

**A Task** is the smallest unit of work. It wraps a single operation — load a post, run a classifier, write a result to a sink — with retry logic, skip/disable logic, and metric emission built in. Tasks never schedule other tasks; they only read from and write to a shared `TaskContext` object.

**A Plan** is a named, static DAG of tasks. It declares which tasks exist and which tasks each one depends on. The plan executor fans them out concurrently, respecting the dependency order. Every plan is gated by a single `TaskEligibility` flag; if the incoming payload does not carry that flag the whole plan is skipped immediately.

**PlanMaster** is the dispatcher. It holds all nine concrete plans and runs them all in parallel against every incoming `TaskPayload`. Plans that are ineligible return `None` and are filtered before merging. The results from all eligible plans are merged into one `TaskResult`.

```
TaskPayload
    │
    ▼
PlanMaster.exec()
    ├── PlanInitialBanger          (eligibility: BANGER_INITIAL_SCREEN)
    ├── PlanPostSafety             (eligibility: POST_SAFETY)
    ├── PlanSpamComment            (eligibility: SPAM_COMMENT)
    ├── PlanReplyRanking           (eligibility: REPLY_RANKING)
    ├── PlanPostEmbeddingWithSummary              (eligibility: POST_EMBEDDING_WITH_SUMMARY)
    ├── PlanPostEmbeddingWithSummaryForReply      (eligibility: POST_EMBEDDING_WITH_SUMMARY_FOR_REPLY)
    ├── PlanPostEmbeddingV5                       (eligibility: MM_EMB_V5)
    ├── PlanPostEmbeddingV5ForReply               (eligibility: MM_EMB_V5_FOR_REPLY)
    └── PlanSafetyPtos             (eligibility: SAFETY_PTOS)
         │
         ▼ (all run concurrently via asyncio.gather)
    [TaskResult | None, ...]
         │
         ▼
    merge_results → TaskResult
```

A payload can carry multiple eligibility flags, so more than one plan can run for the same post.

---

## Task Anatomy

Every concrete task inherits from `Task` (or one of its typed subclasses) in `grox/tasks/task.py`.

```
Task
├── DISABLE_RULES: list[DisableTaskRule]   # environment kill switches
├── exec(ctx) -> TaskResultCategory        # public entry; handles retry, skip, metrics
├── _exec(ctx)                             # abstract; implement the work here
├── should_skip(ctx) -> bool
└── get_name() -> str                      # camel_to_snake of class name
```

`exec` is decorated with `@retry(stop=stop_after_attempt(2), wait=wait_fixed(1))`. On the first exception it retries once, then lets the exception propagate to the plan executor.

Typed base classes validate the payload before calling the implementation:

- `TaskWithPost` — asserts `ctx.payload.post` exists, calls `_exec_with_post(ctx, post)`
- `TaskWithUser` — asserts `ctx.payload.user` exists, calls `_exec_with_user(ctx, user)`
- `TaskWithUserContext` — asserts `ctx.payload.user_context` exists
- `TaskWithContentAnalysis` — asserts `ctx.payload.grox_content_analysis` exists

Raising `TaskStopExecution()` anywhere inside a task causes it to return `SKIPPED` without recording an error. The plan executor propagates `SKIPPED` transitively: any task whose dependency returned `SKIPPED` is itself skipped without running.

### Disable rules

`grox/tasks/disable_rules.py` contains environment guards. Attach them to a task's `DISABLE_RULES` to suppress it outside specific environments:

| Rule | Disables when |
|---|---|
| `DisableTaskForLocal` | running on local dev |
| `DisableTaskForDev` | running in dev environment |
| `DisableTaskForNonProd` | not in production |
| `DisableTaskForNonMmEmbProd` | not in multimodal-embedding prod |
| `DisableTaskForNonPtosProd` | not in PTOS prod |

### Shared mutable state: TaskContext

Tasks communicate through `TaskContext` (passed as `ctx`). Tasks mutate it in place rather than returning values. Key fields:

- `ctx.content_categories` — list of `ContentCategoryResult`; appended by classifiers
- `ctx.multimodal_post_embedding_dict` — dict keyed by version string (`"v3"`, `"v5_1"`); set by embedding tasks
- `ctx.reply_ranking_results` — set by `TaskRankReplies`
- `ctx.safety_annotations` — list of safety annotation objects; set by PTOS tasks
- `ctx.available_topics` — Grok topic list fetched and cached for banger screen
- `ctx.errors` — list of error strings; tasks append here on non-fatal failures
- `ctx.task_started_at` / `ctx.task_finished_at` — timing; set by the plan executor

---

## Plan Execution Flow

Inside `Plan.execute`:

1. The plan checks eligibility. If `REQUIRED_ELIGIBILITY not in ctx.eligibilities`, it returns `None`.
2. For every task that has downstream dependents, an `asyncio.Future` is created.
3. `asyncio.gather` is called over one `_execute_task` coroutine per task in `TASKS`.
4. Each `_execute_task` awaits all its dependency futures first.
5. If any dependency resolved to `SKIPPED`, the task short-circuits to `SKIPPED` without calling `task.exec`.
6. Otherwise `task.exec(ctx)` is called. Its return value is stored in the future.
7. If `task.exec` raises, the future is set to the exception and the exception propagates to `asyncio.gather`.
8. On completion (or cancellation in `finally`), outstanding futures are cancelled.

The plan then constructs a `TaskResult` from `ctx` and returns it.

---

## Example: Content Safety Classification (PlanPostSafety)

This plan screens posts for policy-violating content using a "deluxe" classifier and writes the result to a unified annotations store.

**DAG** (`grox/plans/plan_post_safety.py`):

```
task_post_safety_deluxe_filter          (no deps)
    └── task_post_safety_annotation_rate_limit
            └── task_media_hydration
                    └── task_post_safety_screen_deluxe
                            ├── task_grok_upa_action_with_labels
                            └── task_upsert_tweet_bool_metadata_to_unified_post_annotations_manhattan
```

**Step-by-step execution:**

1. `task_post_safety_deluxe_filter` — asserts the post is not a reply and the author is not protected. Raises `TaskStopExecution` otherwise; all downstream tasks are skipped.

2. `task_post_safety_annotation_rate_limit` — checks an in-memory TTL cache keyed by `post_id` (60-second window). A repeated processing attempt within that window raises `TaskStopExecution`, preventing duplicate annotations.

3. `task_media_hydration` — calls `MediaProcessor.process(post)` to attach resolved media objects (images, videos) to the post before classifiers run.

4. `task_post_safety_screen_deluxe` — calls `PostSafetyDeluxeClassifier.classify(post)` and appends the results to `ctx.content_categories`. This is the only ML call in the plan.

5. `task_grok_upa_action_with_labels` *(prod-only)* — finds the first result with a `tweet_bool_metadata` field and triggers `StratoGrokUpaActionWithLabels.execute` to label the tweet in the Unified Post Annotations store.

6. `task_upsert_tweet_bool_metadata_to_unified_post_annotations_manhattan` *(prod-only)* — reads the `POST_SAFETY_SCREEN` category result, builds a `UnifiedPostAnnotations` struct, and persists it to Manhattan via Strato.

---

## Example: Post Embeddings (PlanPostEmbeddingV5)

This plan produces a v5 multimodal embedding for a post, optionally incorporating ASR transcripts from video attachments.

**DAG** (`grox/plans/plan_post_embedding_v5.py`):

```
task_post_embedding_rate_limit          (no deps)
    └── task_media_hydration
            └── task_asr_transcription
                    └── task_multimodal_post_embedding_v5
                            └── task_write_post_embedding_sink_v5
```

**Step-by-step execution:**

1. `task_post_embedding_rate_limit` — TTL dedup on `post_id` (60-second window).

2. `task_media_hydration` — resolves media attachments.

3. `task_asr_transcription` — iterates the post's video attachments (skipping animated GIFs), calls `ASRProcessor.process(post_id, video_url)` per video, and stores the transcript in `video.convo_video.asr_transcript`.

4. `task_multimodal_post_embedding_v5` — calls `MultimodalPostEmbedderV5.embed(post, asr_transcripts=[...])` with the transcripts gathered in step 3, stores the embedding vector at `ctx.multimodal_post_embedding_dict["v5_1"]`.

5. `task_write_post_embedding_sink_v5` *(mm-emb-prod only)* — writes the embedding to `StratoPostMultimodalEmbeddingMhSearchAiNoCache`, then publishes a `SimpleTweetEmbedding` thrift struct to the `GROX_MULTIMODAL_EMBEDDING_V5` Kafka topic.

---

## How to Add a New Task

1. **Create the file** in `grox/tasks/`, e.g. `task_my_classifier.py`.

2. **Choose the right base class:**
   - `TaskWithPost` if you need `ctx.payload.post`
   - `TaskWithUser` if you need `ctx.payload.user`
   - `Task` if you need full `ctx` access directly

3. **Implement `_exec` (or `_exec_with_post`, etc.):**

```python
from grox.tasks.task import TaskWithPost, TaskResultCategory, TaskStopExecution
from grox.tasks.disable_rules import DisableTaskForNonProd

class TaskMyClassifier(TaskWithPost):
    DISABLE_RULES = [DisableTaskForNonProd]

    @classmethod
    def _exec_with_post(cls, ctx: TaskContext, post: Post) -> None:
        result = MyClassifier.classify(post)
        ctx.content_categories.append(result)
```

4. **Do not return a value.** Write results into `ctx`. Raise `TaskStopExecution()` to skip without error. Raise any other exception to trigger a retry (one automatic retry on failure).

5. **Register the task in a plan** (or create a new plan; see below).

---

## How to Add a New Plan

1. **Create the file** in `grox/plans/`, e.g. `plan_my_feature.py`.

2. **Define the class** with `TASKS`, `TASK_DEPENDENCIES`, and `REQUIRED_ELIGIBILITY`:

```python
from grox.plans.plan import Plan
from grox.tasks.task_filters import TaskMyFeatureFilter
from grox.tasks.task_rate_limit import TaskMyFeatureRateLimit
from grox.tasks.task_media import TaskMediaHydration
from grox.tasks.task_my_classifier import TaskMyClassifier
from grox.tasks.task_my_sink import TaskMyResultSink
from grox.payload import TaskEligibility

class PlanMyFeature(Plan):
    REQUIRED_ELIGIBILITY = TaskEligibility.MY_FEATURE

    TASKS = {
        "task_my_feature_filter":     TaskMyFeatureFilter,
        "task_my_feature_rate_limit": TaskMyFeatureRateLimit,
        "task_media_hydration":       TaskMediaHydration,
        "task_my_classifier":         TaskMyClassifier,
        "task_my_result_sink":        TaskMyResultSink,
    }

    TASK_DEPENDENCIES = {
        "task_my_feature_rate_limit": {"task_my_feature_filter"},
        "task_media_hydration":       {"task_my_feature_rate_limit"},
        "task_my_classifier":         {"task_media_hydration"},
        "task_my_result_sink":        {"task_my_classifier"},
    }
```

3. **Add the new eligibility value** to `TaskEligibility` in the payload module.

4. **Register the plan in PlanMaster** (`grox/plans/plan_master.py`):

```python
from grox.plans.plan_my_feature import PlanMyFeature

class PlanMaster:
    ALL_PLANS = [
        # ... existing plans ...
        PlanMyFeature(),
    ]
```

5. **Set the eligibility flag** on `TaskPayload` instances you want the plan to process.

---

## Conventions and Pitfalls

**Always put a filter task first.** The filter raises `TaskStopExecution` early so that expensive classifiers and sinks never run on ineligible posts.

**Always put a rate-limit task second.** The TTL cache prevents duplicate processing within a 60-second window. Use a distinct `TTLCache` instance per plan to avoid cross-plan interference.

**Always hydrate media before classifiers.** Classifiers expect resolved media objects. `TaskMediaHydration` must be an upstream dependency of any classifier task.

**Sinks must be prod-only.** Any task that writes to Manhattan, Strato, or Kafka must carry an appropriate `DISABLE_RULES` entry. The `DisableTaskForNonProd` or `DisableTaskForNonMmEmbProd` / `DisableTaskForNonPtosProd` guards are the right choices depending on which prod surface the sink writes to.

**Futures are futures, not values.** The plan executor passes `asyncio.Future` objects to `_execute_task` for dependency results. Do not try to inspect a dependency's `TaskResultCategory` inside a task's `_exec` method — tasks communicate only through `ctx`, not through return values.

**`get_name()` is derived from the class name.** `TaskMyClassifier` → `"task_my_classifier"`. The string key in `TASKS` and `TASK_DEPENDENCIES` must match this derived name exactly, or the plan `__init__` validation will raise at import time.
