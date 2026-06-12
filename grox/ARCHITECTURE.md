# Grox Architecture

Grox is the content-understanding pipeline for the X For You feed. It
classifies, embeds, and annotates posts in real time as they flow from
Kafka streams. This document explains how the pipeline is structured so
you can understand existing code and add new functionality with
confidence.

---

## 1. Core Concepts: Tasks vs Plans

### Task

A **task** is the smallest unit of work. Every task is a class (never
instantiated) whose logic lives in classmethods. The abstract base is
`grox/tasks/task.py:Task`.

Key properties:

- `DISABLE_RULES` — a list of `DisableTaskRule` subclasses. If any rule
  is active for the current environment (local, dev, non-prod, etc.) the
  task is skipped rather than executed.
- `should_skip(ctx)` — checks disable rules and returns True if the task
  should be bypassed.
- `exec(ctx) -> TaskResultCategory` — public entry point. Calls
  `should_skip`, then delegates to `_exec`. Decorated with
  `@retry(stop=stop_after_attempt(2), wait=wait_fixed(1))`. Returns
  either `SUCCESS` or `SKIPPED`.
- `_exec(ctx)` — abstract; concrete tasks override this with their logic.

Specialized base variants guard the payload before calling `_exec`:

| Base class              | Precondition checked           |
|-------------------------|-------------------------------|
| `TaskWithPost`          | `ctx.payload.post is not None` |
| `TaskWithUser`          | `ctx.payload.user is not None` |
| `TaskWithUserContext`   | `ctx.payload.user_context`     |
| `TaskWithContentAnalysis` | `ctx.payload.grox_content_analysis` |

Concrete task families:

- **Filter tasks** (`task_filters.py`) — subclass `TaskFilter`. If
  `_eligible(ctx)` returns False they raise `TaskStopExecution`, which
  tells the plan to skip all downstream dependents.
- **Rate-limit tasks** (`task_rate_limit.py`) — use a `TTLCache(maxsize=
  10_000, ttl=60)` keyed by post ID to prevent duplicate work within a
  60-second window.
- **Media hydration** (`task_media.py`) — fetches and attaches image/video
  media to the post via `MediaProcessor`.
- **ASR** (`task_asr.py`) — transcribes videos using `ASRProcessor` and
  stores transcripts on each video object.
- **Classifier tasks** — e.g. `TaskBangerScreen`, `TaskSpamDetection`,
  `TaskPostSafetyScreenDeluxe`, `TaskSafetyPtosCategoryDetection`,
  `TaskSafetyPtosPolicyDetection`, `TaskRankReplies`. Each calls a
  dedicated classifier and mutates `ctx`.
- **Embedding tasks** (`task_multimodal_post_embedding.py`) — three
  classes produce multimodal embeddings at different model versions (v3
  with Qwen3, v4, v5) and store results in
  `ctx.multimodal_post_embedding_dict[version]`.
- **Summarizer** (`task_summarizer_for_post_embedding.py`) — generates a
  text summary stored in `post.summary`, used by the embedding v3 path.
- **Sink / publish tasks** — write results to Manhattan (Strato),
  Kafka, or both. Examples: `TaskWriteMMEmbeddingSinkV3/V4/V5`,
  `TaskPublishEmbeddingV4Kafka`, `TaskPublishKafka`,
  `TaskWriteReplyRankingManhattan`, `TaskWriteSafetyPostAnnotationsResultSink`.
- **Post-loading tasks** — `TaskLoadPostWithNotFoundRetry`,
  `TaskLoadPostWithSummary`, `TaskLoadUserRecentPosts`.

### Plan

A **plan** is a directed acyclic graph (DAG) of tasks. The abstract base
is `grox/plans/plan.py:Plan`.

Key class attributes:

- `REQUIRED_ELIGIBILITY: TaskEligibility` — the routing key. A plan only
  runs if this value is present in `task_payload.eligibilities`.
- `TASKS: dict[str, type[Task]]` — all tasks the plan owns, keyed by name.
- `TASK_DEPENDENCIES: dict[str, set[str]]` — maps each task name to the
  set of task names that must complete (and not be SKIPPED) before it runs.

Execution model (`Plan.execute`):

1. Check eligibility. If `REQUIRED_ELIGIBILITY` is not in the payload's
   `eligibilities`, return `None` immediately.
2. Build one `asyncio.Future` per task.
3. Launch all task coroutines concurrently via `asyncio.gather`.
4. Each coroutine awaits its dependency futures first. If any dependency
   resolved to `SKIPPED`, the current task is immediately marked `SKIPPED`
   without calling `exec`.
5. Collect mutated `TaskContext` fields into a `TaskResult` and return it.

The nine concrete plans are:

| Plan class                         | `REQUIRED_ELIGIBILITY`                      | Purpose |
|------------------------------------|---------------------------------------------|---------|
| `PlanInitialBanger`                | `BANGER_INITIAL_SCREEN`                     | Viral/high-quality post screening |
| `PlanPostSafety`                   | `POST_SAFETY`                               | Policy safety classification |
| `PlanSpamComment`                  | `SPAM_COMMENT`                              | Spam reply detection |
| `PlanPostEmbeddingWithSummary`     | `POST_EMBEDDING_WITH_SUMMARY`               | Multimodal embedding v3 (non-reply) |
| `PlanPostEmbeddingWithSummaryForReply` | `POST_EMBEDDING_WITH_SUMMARY_FOR_REPLY` | Multimodal embedding v3 (reply) |
| `PlanPostEmbeddingV5`              | `MM_EMB_V5`                                 | Multimodal embedding v5 (non-reply) |
| `PlanPostEmbeddingV5ForReply`      | `MM_EMB_V5_FOR_REPLY`                       | Multimodal embedding v5 (reply) |
| `PlanReplyRanking`                 | `REPLY_RANKING`                             | Reply quality scoring |
| `PlanSafetyPtos`                   | `SAFETY_PTOS`                               | PTOS policy enforcement |

### PlanMaster

`grox/plans/plan_master.py:PlanMaster` is the top-level orchestrator. It
is not a `Plan` subclass. It holds one pre-instantiated instance of each
plan in `ALL_PLANS` and exposes a single classmethod:

```python
PlanMaster.exec(task: TaskPayload) -> TaskResult
```

It runs all nine plans concurrently via `asyncio.gather`, filters out
`None` results (ineligible plans), then merges surviving results:

- content categories — concatenated from all plans
- embeddings — first non-None value wins
- timestamps — earliest `task_started_at`, latest `task_finished_at`
- success — logical AND across all plans
- reasons — joined with newlines

---

## 2. Data Flow Types

### TaskPayload

Defined in `grox/schedules/types.py`. Pydantic model carrying everything
a plan needs:

| Field | Type | Purpose |
|-------|------|---------|
| `payload_id` | `str` | Unique ID for deduplication / ack routing |
| `post` | `Post \| None` | The post being analyzed |
| `user` | `User \| None` | Author profile (if fetched) |
| `user_context` | `UserContext \| None` | Richer author context |
| `eligibilities` | `set[TaskEligibility]` | Controls which plans run |
| `task_type` | `TaskGeneratorType \| None` | Stream source; used by some tasks to pick model variant |
| `attempt` | `int` | Retry counter |
| `deadline_ts_secs` | `int \| None` | Soft SLA deadline |
| `grox_content_analysis` | `GroxContentAnalysis \| None` | Pre-existing annotations (for re-analysis plans) |

### TaskContext

A mutable wrapper around `TaskPayload` that tasks write their results
into. Not a Pydantic model — plain class, not persisted directly.

Accumulation fields written by tasks:

| Field | Written by |
|-------|------------|
| `content_categories` | Classifier tasks |
| `multimodal_post_embedding_dict` | Embedding tasks (keyed by version string) |
| `safety_annotations` | `TaskSafetyPtosCategoryDetection` |
| `reply_ranking_results` | `TaskRankReplies` |
| `summary` | `TaskPostEmbeddingSummarizer` |
| `available_topics` | `TaskBangerScreen` (Grok topic cache) |
| `errors` | Any task that catches non-fatal errors |

### TaskEligibility

`str` enum values that act as routing keys. A `TaskPayload` may carry
multiple eligibilities (e.g. `{MM_EMB_V5, MM_EMB_V5_FOR_REPLY}` is
invalid — they are mutually exclusive by design, but multiple orthogonal
plans can run on the same post). Values:

```
SPAM_COMMENT
BANGER_INITIAL_SCREEN
POST_EMBEDDING_WITH_SUMMARY
POST_EMBEDDING_WITH_SUMMARY_FOR_REPLY
MM_EMB_V4
MM_EMB_V5
MM_EMB_V5_FOR_REPLY
REPLY_RANKING
SAFETY_PTOS
POST_SAFETY
```

---

## 3. Dispatcher and Engine

### Dispatcher (`grox/dispatcher.py`)

The Dispatcher runs in a dedicated subprocess and manages back-pressure
between stream sources and the Engine. It communicates with the Engine
over two shared `multiprocessing` queues from a `Manager` instance held in
`ScheduleContext`:

- `task_queue` — payloads flowing **to** the Engine
- `resp_queue` — results flowing **back** from the Engine

On startup it reads `grox_config.dispatcher.task_generators` — a list of
configs each specifying a `TaskGeneratorType`, a `max_qps`, and a
`weight`. It instantiates the corresponding stream generator for each and
wraps them all in a `PriorityTaskGenerator`.

`PriorityTaskGenerator` uses weighted random selection
(`random.choices`) to pick which generator to pull from on each cycle. It
also caches which generator produced each `payload_id` so acks can be
routed back correctly.

Three async loops run concurrently inside the Dispatcher:

1. **`_fill_loop`** — polls the priority generator, enforces
   `max_in_flight` back-pressure, and calls `_submit_task` which puts
   payloads onto `task_queue`.
2. **`_result_loop`** — polls `resp_queue`. On success it acks the stream
   generator (commits Kafka offset). On failure and `attempt <
   max_attempts` it increments `task.attempt` and re-submits. After
   exhausting retries it acks for cleanup.
3. **`_wait_for_queue_connection_shutdown`** — monitors a shutdown event
   and stops generators cleanly.

### Engine (`grox/engine.py`)

The Engine runs in a separate subprocess and is the only component that
calls `PlanMaster`. Its `_run` loop polls `task_queue` and creates an
`asyncio.Task` per payload: `asyncio.create_task(self._run_task(task))`.
Inside `_run_task` it calls `PlanMaster.exec(task)` and puts the
`TaskResult` onto `resp_queue`.

---

## 4. Architecture Diagram

```
Kafka Streams (multiple topics)
        │
        ▼
┌──────────────────────────────────┐
│          Dispatcher              │
│  PriorityTaskGenerator           │
│  (weighted round-robin)          │
│   _fill_loop   _result_loop      │
└────────────┬─────────────────────┘
             │ task_queue (IPC)
             ▼
┌──────────────────────────────────┐
│            Engine                │
│  asyncio task per payload        │
│  → PlanMaster.exec(payload)      │
└────────────┬─────────────────────┘
             │ asyncio.gather (concurrent)
             ▼
┌────────────────────────────────────────────────────┐
│                    PlanMaster                       │
│  ALL_PLANS = [PlanInitialBanger, PlanPostSafety,   │
│               PlanSpamComment, PlanPostEmbedding…, │
│               PlanSafetyPtos, PlanReplyRanking]    │
│  → merge_results()                                  │
└──────┬──────────┬──────────────────────────────────┘
       │          │   (only eligible plans run)
  ┌────┘     ┌────┘
  ▼          ▼
Plan A      Plan B   …
│            │
│  DAG of asyncio Futures per task
│
├── TaskFilter
├── TaskRateLimit
├── TaskMediaHydration
├── TaskClassifier / TaskEmbedding / …
└── TaskSink (Manhattan / Kafka)
             │
             ▼
     resp_queue (IPC) → Dispatcher acks Kafka offset
```

---

## 5. Worked Example: Post Safety Classification (PTOS)

A new post arrives on the `POST_MIN_TRACTION_STREAM_FOR_GROX_PTOS` Kafka
topic. The stream generator creates:

```python
TaskPayload(
    post=<Post>,
    eligibilities={TaskEligibility.SAFETY_PTOS},
    task_type=TaskGeneratorType.POST_MIN_TRACTION_STREAM_FOR_GROX_PTOS,
)
```

1. **Dispatcher** picks it up from the generator and places it on
   `task_queue`.

2. **Engine** dequeues it and calls `PlanMaster.exec(payload)`.

3. **PlanMaster** runs all nine plans concurrently. Eight of them check
   their `REQUIRED_ELIGIBILITY` against `{SAFETY_PTOS}` and return `None`
   immediately. Only `PlanSafetyPtos` proceeds.

4. **`PlanSafetyPtos`** builds its task DAG:

   ```
   TaskSafetyPtosFilter
        ↓
   TaskRateLimitSafetyPtosAnnotationWithPost
        ↓
   TaskMediaHydration
        ↓
   TaskSafetyPtosCategoryDetection   ← calls SafetyPtosCategoryClassifier
        ↓
   TaskSafetyPtosPolicyDetection     ← iterates violations, calls policy classifier
        ↓
   TaskWriteSafetyPostAnnotationsResultSink  ← writes to Manhattan + Kafka
   ```

   If `TaskSafetyPtosFilter._eligible` returns False, it raises
   `TaskStopExecution`. The plan marks the filter SKIPPED, all downstream
   tasks also become SKIPPED, and the plan returns a SKIPPED result.

5. Assuming the post passes the filter:
   - Category detection sets `ctx.safety_annotations`.
   - Policy detection reads `ctx.safety_annotations` and appends per-
     violation policy results.
   - The sink task reads existing annotations from Manhattan, merges
     results, calls `StratoGrokPtosActionWithLabels` for enforcement, then
     writes the final `SafetyPostAnnotationsResult` to both Manhattan and
     the PTOS Kafka topic.

6. `PlanMaster.merge_results` returns a single `TaskResult` (the eight
   ineligible plans contributed nothing).

7. **Engine** puts the result on `resp_queue`.

8. **Dispatcher `_result_loop`** picks it up, acks the Kafka consumer
   offset, and the post moves on.

---

## 6. Worked Example: Multimodal Post Embedding V5

Stream: `POST_EMBEDDING_V5_STREAM` (non-reply posts).

```python
TaskPayload(
    post=<Post>,
    eligibilities={TaskEligibility.MM_EMB_V5},
    task_type=TaskGeneratorType.POST_EMBEDDING_V5_STREAM,
)
```

`PlanPostEmbeddingV5` is the only eligible plan. Its DAG:

```
TaskRateLimitEmbeddingV5
        ↓
TaskMediaHydrationBanger     ← fetches image/video media
        ↓
TaskASRTranscription         ← transcribes video audio
        ↓
TaskMultimodalPostEmbeddingV5  ← MultimodalPostEmbedderV5, stores in ctx["v5_1"]
        ↓
TaskWriteMMEmbeddingSinkV5SkipKafkaForReplies
                             ← writes to Manhattan always;
                                skips Kafka only for replies
```

`TaskMultimodalPostEmbeddingV5` collects ASR transcripts from
`post.media.videos`, calls
`embedder.embed(post, transcript=transcript)`, and stores the result in
`ctx.multimodal_post_embedding_dict["v5_1"]`. The sink then serializes a
`SimpleTweetEmbedding` Thrift object and writes it to both the Manhattan
store and the `GROX_MULTIMODAL_EMBEDDING_V5` Kafka topic.

---

## 7. How to Add a New Plan or Task

### Adding a new Task

1. Create a file in `grox/tasks/` (e.g. `task_my_classifier.py`).

2. Subclass the appropriate base:

   ```python
   from grox.tasks.task import TaskWithPost

   class TaskMyClassifier(TaskWithPost):
       DISABLE_RULES = [DisableTaskForNonProd]   # optional

       @classmethod
       def _exec_with_post(cls, ctx: TaskContext, post: Post) -> None:
           result = MyClassifier.classify(post)
           ctx.content_categories.append(result)
   ```

3. Add the task to the relevant plan's `TASKS` dict and wire it into
   `TASK_DEPENDENCIES`.

4. If the task needs a new field on `TaskContext` (e.g.
   `ctx.my_classifier_result`), add it to `TaskContext` in
   `grox/schedules/types.py`.

### Adding a new Plan

1. Decide on a new `TaskEligibility` value and add it to the enum in
   `grox/schedules/types.py`.

2. Create `grox/plans/plan_my_feature.py`:

   ```python
   from grox.plans.plan import Plan
   from grox.schedules.types import TaskEligibility
   from grox.tasks.task_filters import TaskMyFilter
   from grox.tasks.task_my_classifier import TaskMyClassifier
   from grox.tasks.task_pub import TaskPublishKafka

   class PlanMyFeature(Plan):
       REQUIRED_ELIGIBILITY = TaskEligibility.MY_FEATURE

       TASKS = {
           "filter": TaskMyFilter,
           "classify": TaskMyClassifier,
           "publish": TaskPublishKafka,
       }

       TASK_DEPENDENCIES = {
           "classify": {"filter"},
           "publish":  {"classify"},
       }
   ```

3. Instantiate the plan and add it to `PlanMaster.ALL_PLANS` in
   `grox/plans/plan_master.py`.

4. Add or update a stream generator (in `grox/generators/`) that produces
   `TaskPayload` objects with the new eligibility, and register its
   `TaskGeneratorType` in `grox_config.dispatcher.task_generators`.

5. Add a filter task in `grox/tasks/task_filters.py` if the plan needs one.

### Disable rules

Tasks default to running everywhere. Use `DISABLE_RULES` to scope them:

| Rule class | Effect |
|---|---|
| `DisableTaskForLocal` | Skip in local dev environments |
| `DisableTaskForDev` | Skip in dev cluster |
| `DisableTaskForNonProd` | Only run in prod |
| `DisableTaskForNonMmEmbProd` | Only run in multimodal-embedding prod |
| `DisableTaskForNonPtosProd` | Only run in PTOS prod |

---

## 8. Key Files at a Glance

```
grox/
├── plans/
│   ├── plan.py                       # Abstract Plan base class
│   ├── plan_master.py                # PlanMaster — runs all plans
│   ├── plan_initial_banger.py
│   ├── plan_post_safety.py
│   ├── plan_spam_comment.py
│   ├── plan_post_embedding_v5.py
│   ├── plan_post_embedding_with_summary.py
│   ├── plan_post_embedding_with_summary_for_reply.py
│   ├── plan_reply_ranking.py
│   └── plan_safety_ptos.py
├── tasks/
│   ├── task.py                       # Abstract Task base + variants
│   ├── disable_rules.py              # Environment-gated disable rules
│   ├── task_filters.py               # Eligibility filter tasks
│   ├── task_rate_limit.py            # Per-post dedup/rate-limit tasks
│   ├── task_media.py                 # Media hydration
│   ├── task_asr.py                   # ASR transcription
│   ├── task_summarizer_for_post_embedding.py
│   ├── task_multimodal_post_embedding.py
│   ├── task_write_mm_embedding_sink.py
│   ├── task_embedding_pub.py         # Kafka publishers for embeddings
│   ├── task_pub.py                   # Kafka + Manhattan publish tasks
│   └── task_load_post.py             # Post-loading tasks
├── dispatcher.py                     # IPC dispatcher subprocess
├── engine.py                         # Async task execution engine
└── schedules/
    ├── types.py                      # TaskPayload, TaskContext, TaskResult, enums
    └── context.py                    # ScheduleContext (shared IPC queues)
```
