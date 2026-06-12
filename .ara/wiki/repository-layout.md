# Repository Layout and Subprojects

This repo contains five major subsystems that together implement the X For You feed.

### `candidate-pipeline/`
Stack: Rust
  - `candidate-pipeline/candidate_pipeline.rs`
  - `candidate-pipeline/filter.rs`
  - `candidate-pipeline/hydrator.rs`
  - `candidate-pipeline/lib.rs`
  - `candidate-pipeline/query_hydrator.rs`

### `grox/`
Stack: Python
  - `grox/__init__.py`
  - `grox/classifiers/content/banger_initial_screen.py`
  - `grox/classifiers/content/classifier.py`
  - `grox/classifiers/content/post_safety_screen_deluxe.py`
  - `grox/classifiers/content/reply_ranking.py`

### `home-mixer/`
Stack: Rust
  - `home-mixer/ads/mod.rs`
  - `home-mixer/ads/partition_organic_blender.rs`
  - `home-mixer/ads/safe_gap_blender.rs`
  - `home-mixer/ads/util.rs`
  - `home-mixer/candidate_hydrators/ads_brand_safety_hydrator.rs`

### `phoenix/`
Stack: Python
  - `phoenix/.pytest_cache/README.md`
  - `phoenix/.venv/bin/activate_this.py`
  - `phoenix/.venv/lib/python3.12/site-packages/PIL/AvifImagePlugin.py`
  - `phoenix/.venv/lib/python3.12/site-packages/PIL/BdfFontFile.py`
  - `phoenix/.venv/lib/python3.12/site-packages/PIL/BlpImagePlugin.py`

### `thunder/`
Stack: Rust
  - `thunder/deserializer.rs`
  - `thunder/kafka/mod.rs`
  - `thunder/kafka/tweet_events_listener.rs`
  - `thunder/kafka/tweet_events_listener_v2.rs`
  - `thunder/kafka/utils.rs`

Wiki regenerated from commit `2d2d87b`.
