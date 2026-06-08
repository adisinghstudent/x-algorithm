# Repository Layout and Subprojects

## Folder Map

### `candidate-pipeline/`
Stack: Rust
- `candidate_pipeline.rs`
- `filter.rs`
- `hydrator.rs`
- `lib.rs`
- `query_hydrator.rs`
- `scorer.rs`
- `selector.rs`
- `side_effect.rs`
- `source.rs`
- `util.rs`

### `grox/`
Stack: Python
- `classifiers/`
- `data_loaders/`
- `embedder/`
- `generators/`
- `lib/`
- `plans/`
- `schedules/`
- `summarizer/`
- `tasks/`
- `__init__.py`
- `dispatcher.py`
- `engine.py`
- `main.py`

### `home-mixer/`
Stack: Rust
- `ads/`
- `candidate_hydrators/`
- `candidate_pipeline/`
- `filters/`
- `models/`
- `query_hydrators/`
- `scorers/`
- `selectors/`
- `side_effects/`
- `sources/`
- `for_you_server.rs`
- `lib.rs`
- `main.rs`
- `scored_posts_server.rs`
- `server.rs`

### `phoenix/`
Stack: JavaScript, Python
- `artifacts/`
- `README.md`
- `grok.py`
- `pyproject.toml`
- `recsys_model.py`
- `recsys_retrieval_model.py`
- `run_pipeline.py`
- `run_ranker.py`
- `run_retrieval.py`
- `runners.py`
- `test_recsys_model.py`
- `test_recsys_retrieval_model.py`

### `thunder/`
Stack: Rust
- `kafka/`
- `posts/`
- `deserializer.rs`
- `kafka_utils.rs`
- `lib.rs`
- `main.rs`
- `thunder_service.rs`

Wiki regenerated from commit `2d2d87b`.
