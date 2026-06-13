        # Repository Layout and Subprojects

        This repo contains 5 major subsystems that together implement the x-algorithm system.

        ### `candidate-pipeline/`
Stack: Rust
  - `candidate-pipeline/lib.rs`
  - `candidate-pipeline/candidate_pipeline.rs`
  - `candidate-pipeline/filter.rs`
  - `candidate-pipeline/hydrator.rs`
  - `candidate-pipeline/query_hydrator.rs`

### `grox/`
Stack: Python
  - `grox/__init__.py`
  - `grox/dispatcher.py`
  - `grox/engine.py`
  - `grox/main.py`
  - `grox/data_loaders/asr_processor.py`

### `home-mixer/`
Stack: Rust
  - `home-mixer/lib.rs`
  - `home-mixer/for_you_server.rs`
  - `home-mixer/main.rs`
  - `home-mixer/scored_posts_server.rs`
  - `home-mixer/server.rs`

### `phoenix/`
Stack: Python
  - `phoenix/README.md`
  - `phoenix/grok.py`
  - `phoenix/recsys_model.py`
  - `phoenix/recsys_retrieval_model.py`
  - `phoenix/run_pipeline.py`

### `thunder/`
Stack: Rust
  - `thunder/lib.rs`
  - `thunder/deserializer.rs`
  - `thunder/kafka_utils.rs`
  - `thunder/main.rs`
  - `thunder/thunder_service.rs`

        Wiki regenerated from commit `0bfc279`.
