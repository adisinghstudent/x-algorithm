# Component: Grox

Grox is the content-understanding pipeline that runs classifiers and embedders on posts to produce signals used by the rest of the recommendation system. It handles spam detection, safety enforcement, post-category classification, and multimodal embeddings.

## Source Files (`grox/`)

### Entry Points
- `main.py` — service entry point
- `engine.py` — task execution engine
- `dispatcher.py` — routes tasks to handlers

### Classifiers (`classifiers/content/`)
| File | Purpose |
|---|---|
| `classifier.py` | Base classifier interface |
| `spam.py` | Spam detection classifier |
| `banger_initial_screen.py` | Viral/high-engagement initial screen |
| `post_safety_screen_deluxe.py` | Enhanced content safety screen |
| `reply_ranking.py` | Reply quality ranking classifier |
| `safety_ptos.py` | PTOS (policy) safety classifier |

### Embedders (`embedder/`)
| File | Purpose |
|---|---|
| `multimodal_post_embedder_v2.py` | Multimodal post embedder v2 |
| `multimodal_post_embedder_v5.py` | Multimodal post embedder v5 (current) |

### Data Loaders (`data_loaders/`)
| File | Purpose |
|---|---|
| `kafka_loader.py` | Kafka-based post stream loader |
| `message_queue_loader.py` | Generic message queue loader |
| `strato_loader.py` | Strato (key-value store) loader |
| `asr_processor.py` | Automatic speech recognition processor for video posts |

### Plans (`plans/`)
Plans are declarative task graphs describing which classifiers/embedders to run and in what order.

| File | Plan |
|---|---|
| `plan_master.py` | Master plan (all tasks) |
| `plan_initial_banger.py` | Banger screen plan |
| `plan_post_embedding_v5.py` | Post embedding v5 plan |
| `plan_post_embedding_v5_for_reply.py` | Post embedding v5 (reply context) |
| `plan_post_embedding_with_summary.py` | Post embedding + summarization |
| `plan_post_embedding_with_summary_for_reply.py` | Post embedding + summary (reply) |
| `plan_post_safety.py` | Post safety plan |
| `plan_reply_ranking.py` | Reply ranking plan |
| `plan_safety_ptos.py` | PTOS safety plan |
| `plan_spam_comment.py` | Spam comment plan |

### Summarizers (`summarizer/`)
- `summarizer.py` — base summarizer
- `post_embedding_summarizer.py` — summarizes posts for embedding
- `eapi_summarizer.py` — EAPI-based summarizer

### Tasks (`tasks/`)
Individual task implementations corresponding to each plan step: ASR processing, banger screening, embedding publishing, filtering, Grok UPA action labeling, post loading, media processing, safety screening, spam detection, reply ranking, rate limiting, and sink writes.

### Schedules (`schedules/`)
- `context.py` — schedule execution context
- `types.py` — schedule type definitions
- `init.py` — schedule initialization

### Generators (`generators/`)
- `stream_generator.py` — streaming task generator
- `task_generator.py` — batch task generator

### Utilities (`lib/`)
- `stream.py` — stream processing utilities
- `utils.py` — shared helpers
