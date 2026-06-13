# Grox Task Orchestration Architecture

Grox is the content-understanding pipeline for the X For You Feed Algorithm. It
consumes a continuous stream of posts from Kafka, runs each post through one or
more analysis workloads (spam detection, banger screening, PTOS policy
enforcement, multimodal embedding, reply ranking, …), and writes results back to
downstream sinks (Manhattan key-value store, Kafka topics).

---

## Concepts

### TaskPayload

`TaskPayload` (defined in `schedules/types.py`) is the unit of work passed
through the system. It carries:

- `payload_id` — unique identifier (Kafka message ID).
- `post`, `user`, `user_context` — hydrated data objects.
- `eligibilities` — a `set[TaskEligibility]` that acts as a routing tag.
  The stream generator that created the payload injects these tags; each Plan
  checks whether its required eligibility is present before it does any work.
- `task_type` — the `TaskGeneratorType` of the originating stream.
- `attempt` — retry counter managed by the Dispatcher.
- `grox_content_analysis` — optional pre-computed content analysis.

### TaskContext

`TaskContext` is the mutable execution context for a single payload inside one
Plan run. It starts from a `TaskPayload` and accumulates side-effects produced
by individual tasks: `content_categories`, `multimodal_post_embedding`,
`summary`, `reply_ranking_results`, `safety_annotations`, and so on. It is
local to a single Plan execution and is never shared across Plans.

### Task

`Task` (defined in `tasks/task.py`) is the atomic unit of work. Every concrete
task:

1. Extends `Task` (or a convenience subclass — `TaskWithPost`, `TaskWithUser`,
   `TaskWithUserContext`, `TaskWithContentAnalysis`).
2. Implements `_exec(ctx)` (or the typed variant), which reads from and writes
   to `TaskContext`.
3. Optionally declares `DISABLE_RULES` — a list of `DisableTaskRule` classes
   that gate the task on environment flags (`is_prod`, `is_mm_emb_prod`, etc.).
4. Returns `TaskResultCategory.SUCCESS` or `TaskResultCategory.SKIPPED`.

There are three specialised base classes worth knowing:

- `TaskFilter` — raises `TaskStopExecution` if the post does not meet eligibility
  criteria, which causes the entire downstream chain in that plan to be skipped.
- `TaskRateLimit` — raises `TaskStopExecution` when a per-post TTL cache records
  a duplicate, preventing double-processing within a 60-second window.
- Any regular task — loads data, runs a classifier/embedder, writes results to
  `TaskContext`, or publishes to an external sink.

### Plan

`Plan` (defined in `plans/plan.py`) groups a set of tasks together with an
explicit dependency graph and a single `REQUIRED_ELIGIBILITY` tag. Its class
attributes are:

- `TASKS: dict[str, type[Task]]` — named task registry for this plan.
- `TASK_DEPENDENCIES: dict[str, set[str]]` — directed acyclic graph; a task
  listed in the value set must complete before the key task starts.
- `REQUIRED_ELIGIBILITY: TaskEligibility` — the plan is skipped entirely unless
  this eligibility is present in the incoming `TaskPayload.eligibilities`.

`Plan.execute(task)` runs all tasks concurrently via `asyncio.gather`, using
`asyncio.Future` objects to enforce the dependency order. When any upstream
future resolves to `SKIPPED`, all downstream tasks in that chain are also
skipped. Exceptions in a task surface as a failed future and propagate to the
caller.

### PlanMaster

`PlanMaster` (defined in `plans/plan_master.py`) holds a static list of every
active Plan. When `PlanMaster.exec(task)` is called it fans the task out to all
plans simultaneously with `asyncio.gather`, then merges their individual
`TaskResult` objects into a single combined `TaskResult`. The merge logic:

- Unions all `content_categories` from every plan.
- Takes the earliest `task_started_at` and latest `task_finished_at`.
- Takes any non-None `multimodal_post_embedding` (at most one plan produces one).
- Concatenates `reason` strings.
- `success` is `True` only if every plan succeeded.

---

## System components and data flow

```
  Kafka Topics                  Dispatcher Process              Engine Process
  ────────────                  ──────────────────              ──────────────
  [POST_STREAM]─────────────►  StreamTaskGenerator             ┌─────────────┐
  [MIN_TRACTION_FOR_GROX]───►  (injects eligibilities)         │  PlanMaster │
  [MM_EMB_V5_STREAM]────────►       │                          │             │
  [SAFETY_PTOS_STREAM]──────►       ▼                          │  Plan A ─── │─► TaskResult
  [REPLY_RANKING_RECOVERY]──►  PriorityTaskGenerator           │  Plan B ─── │─► TaskResult
  ...                          (weighted round-robin)          │  Plan C ─── │─► TaskResult
                                    │                          │    ...      │
                                    │  task_queue (IPC)        └──────┬──────┘
                                    ├──────────────────────────────►  │
                                    │                                  ▼
                                    │  resp_queue (IPC)          TaskResult
                                    ◄──────────────────────────────── │
                                    │                                  
                                    ▼                          
                               Result loop:                    
                               - success → ack to generator    
                               - failure, retries left → requeue
                               - failure, exhausted → log + ack
```

```
  Plan execution (dependency graph example — PlanPostEmbeddingV5):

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

---

## Active plans and their eligibility tags

| Plan class | `REQUIRED_ELIGIBILITY` | Purpose |
|---|---|---|
| `PlanInitialBanger` | `BANGER_INITIAL_SCREEN` | Screens posts for viral potential |
| `PlanPostSafety` | `POST_SAFETY` | Runs safety classifiers (Deluxe) and writes UPA |
| `PlanSpamComment` | `SPAM_COMMENT` | Detects spam replies |
| `PlanPostEmbeddingWithSummary` | `POST_EMBEDDING_WITH_SUMMARY` | Embeds original posts (v3, with summarizer) |
| `PlanPostEmbeddingWithSummaryForReply` | `POST_EMBEDDING_WITH_SUMMARY_FOR_REPLY` | Embeds reply posts (v3, with summarizer) |
| `PlanPostEmbeddingV5` | `MM_EMB_V5` | Embeds posts with ASR transcripts (v5) |
| `PlanPostEmbeddingV5ForReply` | `MM_EMB_V5_FOR_REPLY` | Embeds reply posts (v5) |
| `PlanReplyRanking` | `REPLY_RANKING` | Scores replies for feed ranking |
| `PlanSafetyPtos` | `SAFETY_PTOS` | PTOS policy category and policy detection |

---

## Eligibility injection by stream generator

Each `StreamTaskGenerator` subclass in `generators/stream_generator.py` reads
from a specific Kafka topic and hard-codes the set of `TaskEligibility` values
it injects into every payload it produces.

| Generator class | Kafka topic | Eligibilities injected |
|---|---|---|
| `PostStreamTaskGenerator` | `CONTENT_UNDERSTANDING_REALTIME_UNIFIED_POSTS` | `SPAM_COMMENT`, `REPLY_RANKING` |
| `MinTractionPostStreamForGroxTaskGenerator` | `…MIN_TRACTION_FOR_GROX` | `BANGER_INITIAL_SCREEN` |
| `MinTractionPostStreamForGroxPtosTaskGenerator` | `…MIN_TRACTION_FOR_GROX_PTOS` | `SAFETY_PTOS` |
| `MinTractionPostStreamForGroxMultiModalTaskGenerator` | `…MIN_TRACTION_FOR_GROX_MULTI_MODAL` | `POST_EMBEDDING_WITH_SUMMARY_FOR_REPLY` |
| `PostEmbeddingRequestWithSummaryStreamTaskGenerator` | `GROX_MULTIMODAL_EMBEDDING_REQUESTS_WITH_SUMMARY` | `POST_EMBEDDING_WITH_SUMMARY` |
| `PostEmbeddingV5StreamTaskGenerator` | `GROX_MULTIMODAL_EMBEDDING_REQUESTS_WITH_SUMMARY` | `MM_EMB_V5` |
| `PostEmbeddingV5ForReplyStreamTaskGenerator` | `…MIN_TRACTION_FOR_GROX_MULTI_MODAL` | `MM_EMB_V5_FOR_REPLY` |
| `PostSafetyStreamTaskGenerator` | `…POPULAR` | `POST_SAFETY` |
| `ReplyRankingRecoveryTaskGenerator` | `REPLY_RANKING_RECOVERY` | `REPLY_RANKING` |
| `SafetyPtosRecoveryStreamTaskGenerator` | `SAFETY_PTOS_RECOVERY` | `SAFETY_PTOS` |
| `SafetyPtosDeluxeStreamTaskGenerator` | `SAFETY_PTOS_DELUXE` | `SAFETY_PTOS` |

The `Dispatcher` builds a `PriorityTaskGenerator` from these generators using
configurable weights and per-generator QPS limits read from `grox_config`. The
weighted random selector in `PriorityTaskGenerator._poll` ensures higher-weight
generators are polled more frequently without starving lower-weight ones.

---

## Execution walkthrough — spam comment detection

1. A reply post arrives on the `CONTENT_UNDERSTANDING_REALTIME_UNIFIED_POSTS`
   Kafka topic.
2. `PostStreamTaskGenerator` deserialises it into a `TaskPayload` and stamps it
   with `eligibilities = {SPAM_COMMENT, REPLY_RANKING}`.
3. The Dispatcher enqueues the payload in the shared `task_queue` (IPC).
4. The Engine dequeues it, calls `PlanMaster.exec(payload)`, which fans the task
   to all nine plans concurrently.
5. `PlanSpamComment._eligible` checks `SPAM_COMMENT ∈ eligibilities` — true.
   All other plans that require a different eligibility short-circuit here.
6. Inside `PlanSpamComment.execute`:

   a. `task_spam_filter` runs first (no dependencies). `TaskSpamFilter` checks
      that the post is a reply, has a non-system user, is not replying to
      itself, and that the author's follower count is below threshold. If any
      check fails, `TaskStopExecution` is raised → result `SKIPPED`.
   
   b. `task_reply_spam_annotation_rate_limit` waits for `task_spam_filter`. It
      checks a TTL cache; if the post was already processed in the last 60 s,
      raises `TaskStopExecution`.
   
   c. `task_media_hydration` waits on rate limit. Calls `MediaProcessor.process`
      to attach downloaded media to the post.
   
   d. `task_spam_detection` waits on media hydration. Calls
      `SpamEapiLowFollowerClassifier.classify(post)`, extends
      `ctx.content_categories` with the result.
   
   e. `task_publish_reply_spam_mh` and `task_publish_kafka` both wait on
      `task_spam_detection` (fan-out). They write results to Manhattan and
      publish back to Kafka.

7. `PlanMaster.merge_results` aggregates the `TaskResult` from all nine plans.
8. The Engine places the merged result in `resp_queue`.
9. The Dispatcher's result loop picks it up, calls `generator.ack(result)` to
   commit the Kafka offset.

---

## How to add a new plan

1. **Define your tasks** in `grox/tasks/`. Each file should contain one or more
   classes that extend `Task` (or `TaskWithPost`, `TaskWithUser`, etc.) and
   implement `_exec` / `_exec_with_post`.

2. **Add an eligibility tag** in `schedules/types.py`:
   ```python
   class TaskEligibility(str, Enum):
       MY_NEW_WORKLOAD = "my_new_workload"
   ```

3. **Create a plan file** at `grox/plans/plan_my_new_workload.py`:
   ```python
   from grox.plans.plan import Plan
   from grox.schedules.types import TaskEligibility
   from grox.tasks.task_my_filter import TaskMyFilter
   from grox.tasks.task_my_processor import TaskMyProcessor
   from grox.tasks.task_my_sink import TaskMySink

   class PlanMyNewWorkload(Plan):
       REQUIRED_ELIGIBILITY = TaskEligibility.MY_NEW_WORKLOAD

       TASKS = {
           "task_my_filter": TaskMyFilter,
           "task_my_processor": TaskMyProcessor,
           "task_my_sink": TaskMySink,
       }

       TASK_DEPENDENCIES = {
           "task_my_filter": set(),
           "task_my_processor": {"task_my_filter"},
           "task_my_sink": {"task_my_processor"},
       }
   ```

4. **Register the plan** in `plans/plan_master.py`:
   ```python
   from grox.plans.plan_my_new_workload import PlanMyNewWorkload

   class PlanMaster:
       ALL_PLANS: list[Plan] = [
           ...
           PlanMyNewWorkload(),
       ]
   ```

5. **Create a stream generator** in `generators/stream_generator.py` that
   injects your new eligibility:
   ```python
   class MyNewWorkloadStreamTaskGenerator(StreamTaskGenerator):
       TASK_GENERATOR_TYPE = TaskGeneratorType.MY_NEW_WORKLOAD_STREAM
       ELIGIBILITIES_TO_INJECT = {TaskEligibility.MY_NEW_WORKLOAD}

       def _get_loader(self):
           return KafkaPostLoader(KafkaTopicName.MY_NEW_WORKLOAD_TOPIC)
   ```

6. **Wire the generator** in `dispatcher.py` inside `_get_task_generators` with
   a new `case TaskGeneratorType.MY_NEW_WORKLOAD_STREAM:` branch.

7. **Add the generator type** to `TaskGeneratorType` in `config/config.py` and
   configure topic name, `max_qps`, and `weight` in the appropriate config file.

---

## How to add a new task to an existing plan

1. Create the task class in `grox/tasks/`.
2. Import it in the relevant plan file.
3. Add an entry to `TASKS` with a unique string key.
4. Add an entry to `TASK_DEPENDENCIES` declaring which existing tasks it depends
   on (use `set()` for root tasks).

All tasks downstream of the new task will wait for it automatically. If the new
task raises `TaskStopExecution`, every task that transitively depends on it will
be skipped rather than failed.

---

## Key files reference

```
grox/
├── main.py                        Entry point; starts Engine, Dispatcher, gRPC server
├── engine.py                      Worker process: polls task_queue, calls PlanMaster
├── dispatcher.py                  Producer process: polls Kafka generators, manages
│                                  in-flight tasks, retries, and acks
├── plans/
│   ├── plan.py                    Plan base class; async DAG executor
│   ├── plan_master.py             Aggregates all plans; fan-out + merge
│   ├── plan_initial_banger.py
│   ├── plan_post_safety.py
│   ├── plan_spam_comment.py
│   ├── plan_post_embedding_with_summary.py
│   ├── plan_post_embedding_with_summary_for_reply.py
│   ├── plan_post_embedding_v5.py
│   ├── plan_post_embedding_v5_for_reply.py
│   ├── plan_reply_ranking.py
│   └── plan_safety_ptos.py
├── tasks/
│   ├── task.py                    Task base class; retry wrapper, skip/disable logic
│   ├── task_filters.py            TaskFilter subclasses (gate on post shape/user)
│   ├── task_rate_limit.py         TaskRateLimit subclasses (TTL-cache dedup)
│   ├── task_media.py              Media hydration
│   ├── task_asr.py                ASR transcription
│   ├── task_summarizer_for_post_embedding.py
│   ├── task_multimodal_post_embedding.py
│   ├── task_write_mm_embedding_sink.py
│   ├── task_spam_detection.py
│   ├── task_banger_screen.py
│   ├── task_post_safety_screen_deluxe.py
│   ├── task_safety_ptos_category.py
│   ├── task_safety_ptos_policy.py
│   ├── task_rank_replies.py
│   ├── task_pub.py                Kafka / Manhattan publish tasks
│   ├── task_grok_upa_action_with_labels.py
│   └── disable_rules.py           Environment-gated disable rules
├── generators/
│   ├── task_generator.py          TaskGenerator ABC; PriorityTaskGenerator
│   └── stream_generator.py        StreamTaskGenerator subclasses (one per Kafka topic)
├── schedules/
│   ├── types.py                   TaskPayload, TaskResult, TaskContext, TaskEligibility
│   └── context.py                 IPC shared-memory context (queues, events)
├── embedder/                      Multimodal post embedder implementations (v2, v5)
├── classifiers/content/           Spam, banger, safety, PTOS, reply-ranking classifiers
├── summarizer/                    Post summarisers used during embedding
└── data_loaders/                  Kafka loader, Strato loader, media/ASR processors
```
