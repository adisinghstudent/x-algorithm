# grox: Folder Guide

## Role

Project folder using Python.

## Detected Stack

Python

## Key Definitions

**`grox/classifiers/content/banger_initial_screen.py`**: class BangerInitialScreenResult(BaseModel):

**`grox/classifiers/content/classifier.py`**: class ContentClassifier(ABC):; def __init__(self, categories: list[ContentCategoryType], llm: LiteLLM):; def model_name(self) -> str:

**`grox/classifiers/content/post_safety_screen_deluxe.py`**: class PostSafetyScreenResult(BaseModel):

## Important Files

- `grox/__init__.py#1-180`
- `grox/classifiers/content/banger_initial_screen.py#1-180`
- `grox/classifiers/content/classifier.py#1-180`
- `grox/classifiers/content/post_safety_screen_deluxe.py#1-180`
- `grox/classifiers/content/reply_ranking.py#1-180`
- `grox/classifiers/content/safety_ptos.py#1-180`
- `grox/classifiers/content/spam.py#1-180`
- `grox/data_loaders/asr_processor.py#1-180`
- `grox/data_loaders/kafka_loader.py#1-180`
- `grox/data_loaders/message_queue_loader.py#1-180`
- `grox/data_loaders/strato_loader.py#1-180`

## What To Read First

1. `grox/__init__.py#1-180`
2. `grox/classifiers/content/banger_initial_screen.py#1-180`
3. `grox/classifiers/content/classifier.py#1-180`
4. `grox/classifiers/content/post_safety_screen_deluxe.py#1-180`
5. `grox/classifiers/content/reply_ranking.py#1-180`
6. `grox/classifiers/content/safety_ptos.py#1-180`
7. `grox/classifiers/content/spam.py#1-180`
8. `grox/data_loaders/asr_processor.py#1-180`

## Sources

- `grox/__init__.py#1-180`
- `grox/classifiers/content/banger_initial_screen.py#1-180`
- `grox/classifiers/content/classifier.py#1-180`
- `grox/classifiers/content/post_safety_screen_deluxe.py#1-180`
- `grox/classifiers/content/reply_ranking.py#1-180`
- `grox/classifiers/content/safety_ptos.py#1-180`
- `grox/classifiers/content/spam.py#1-180`
- `grox/data_loaders/asr_processor.py#1-180`
- `grox/data_loaders/kafka_loader.py#1-180`
- `grox/data_loaders/message_queue_loader.py#1-180`
- `grox/data_loaders/strato_loader.py#1-180`
- `grox/dispatcher.py#1-180`
- `grox/embedder/multimodal_post_embedder_v2.py#1-180`
- `grox/embedder/multimodal_post_embedder_v5.py#1-180`
- `grox/engine.py#1-180`
- `grox/generators/stream_generator.py#1-180`
- `grox/generators/task_generator.py#1-180`
- `grox/lib/stream.py#1-180`
- `grox/lib/utils.py#1-180`
- `grox/main.py#1-180`
- `grox/plans/plan.py#1-180`
- `grox/plans/plan_initial_banger.py#1-180`
- `grox/plans/plan_master.py#1-180`
- `grox/plans/plan_post_embedding_v5.py#1-180`
- `grox/plans/plan_post_embedding_v5_for_reply.py#1-180`
- `grox/plans/plan_post_embedding_with_summary.py#1-180`
- `grox/plans/plan_post_embedding_with_summary_for_reply.py#1-180`
- `grox/plans/plan_post_safety.py#1-180`
- `grox/plans/plan_reply_ranking.py#1-180`
- `grox/plans/plan_safety_ptos.py#1-180`
- `grox/plans/plan_spam_comment.py#1-180`
- `grox/schedules/context.py#1-180`
- `grox/schedules/init.py#1-180`
- `grox/schedules/types.py#1-180`
- `grox/summarizer/eapi_summarizer.py#1-180`
- `grox/summarizer/post_embedding_summarizer.py#1-180`
- `grox/summarizer/summarizer.py#1-180`
- `grox/tasks/disable_rules.py#1-180`
- `grox/tasks/task.py#1-180`
- `grox/tasks/task_asr.py#1-180`
- `grox/tasks/task_banger_screen.py#1-180`
- `grox/tasks/task_embedding_pub.py#1-180`
- `grox/tasks/task_filters.py#1-180`
- `grox/tasks/task_grok_upa_action_with_labels.py#1-180`
- `grox/tasks/task_load_post_with_not_found_retry.py#1-180`
- `grox/tasks/task_load_post_with_summary.py#1-180`
- `grox/tasks/task_load_user_recent_posts.py#1-180`
- `grox/tasks/task_media.py#1-180`
- `grox/tasks/task_multimodal_post_embedding.py#1-180`
- `grox/tasks/task_post_safety_screen_deluxe.py#1-180`
- `grox/tasks/task_pub.py#1-180`
- `grox/tasks/task_rank_replies.py#1-180`
- `grox/tasks/task_rate_limit.py#1-180`
- `grox/tasks/task_safety_ptos_category.py#1-180`
- `grox/tasks/task_safety_ptos_policy.py#1-180`
- `grox/tasks/task_spam_detection.py#1-180`
- `grox/tasks/task_summarizer_for_post_embedding.py#1-180`
- `grox/tasks/task_write_mm_embedding_sink.py#1-180`
- `grox/tasks/task_write_safety_post_annotations_result_sink.py#1-180`

Wiki regenerated from commit `2d2d87b`.
