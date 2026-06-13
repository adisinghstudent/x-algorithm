# Open-Source Release vs. Production X: What's Different

This document is for researchers and developers who want to understand the gap between this repository and the live X For You feed. The open-source code faithfully represents the architecture and design of the production system, but several deliberate simplifications were made for this release. This document is honest about what those are so you can calibrate expectations before running experiments or drawing conclusions.

---

## 1. Model Size

The open-source Phoenix release ships a **mini model** trained on real X engagement data. The production system uses a substantially larger model.

| Parameter | Open-Source (Mini) | Production |
|---|---|---|
| Embedding dimension | 128 | Undisclosed — significantly larger |
| Transformer layers | 4 | Undisclosed — more layers |
| Attention heads | 4 | Undisclosed — more heads |
| Key size | 32 | Larger |
| Widening factor | 2× | Larger |
| History sequence length | 127 | Longer |
| Candidate sequence length | 64 | Larger |
| User/Item/Author vocab | 1M each | Larger |
| Artifact size (~) | ~3 GB (embeddings dominate) | Orders of magnitude larger |

The mini model was trained on the same real-time engagement data as the production system. It is a frozen checkpoint, not a toy model — the architecture, training objective, and hash-based embedding scheme are identical to production. But because it has fewer layers and narrower embeddings, its ability to capture subtle long-range engagement patterns is weaker than the full production system.

What this means in practice: ranking quality in terms of absolute engagement prediction accuracy will be lower than production. The relative ordering of obviously relevant vs. irrelevant content should still work correctly. Do not benchmark the mini model's AUC or NDCG against published production figures and expect them to match.

---

## 2. Corpus Size and Coverage

The open-source release includes a pre-computed retrieval corpus of **~537K sports-related posts** from a 6-hour window, filtered by the "Sports" topic.

Production Phoenix retrieves from a **global corpus of hundreds of millions of posts** spanning all topics, continuously updated. Key differences:

- **Scale**: The sports corpus is roughly 0.1–0.5% the size of what production uses for retrieval. ANN search over 537K vectors is fast on a laptop; production-scale retrieval requires purpose-built approximate nearest neighbor infrastructure (not included here).
- **Topic coverage**: The demo corpus is single-topic. Production covers everything: news, entertainment, politics, finance, sports, science, and more. A user with a sports-heavy history will appear to retrieve well against the demo corpus even with an undertrained model, because there is no out-of-topic noise.
- **Freshness**: The demo corpus is a static snapshot from a single 6-hour window. Production corpora are refreshed continuously as new posts are created and old ones age out (the open-source `thunder/` PostStore implements a 48-hour default retention window, which is representative of this behavior for in-network content).
- **Pre-computed representations**: The corpus file (`sports_corpus.npz`) ships with pre-computed candidate embeddings. Production generates these embeddings in real-time via the Grox content-understanding pipeline, which is included in this repo (`grox/`) but not wired into the corpus generation path.

Running the included `run_pipeline.py` against the sports corpus is valid for understanding the retrieval-ranking pipeline mechanics, but retrieval recall and diversity numbers will not extrapolate to production.

---

## 3. Feature Availability: What's Included and What's Simplified

The repository covers the full system architecture, but some components are reference implementations rather than production-complete.

### Included and representative of production

- **Phoenix ranking model** (`phoenix/`): The Grok-based transformer architecture, candidate isolation attention masking, multi-action prediction head, and hash-based embeddings are all representative of production. The mini checkpoint is a real trained artifact.
- **Phoenix retrieval model** (`phoenix/recsys_retrieval_model.py`): The two-tower architecture for user and candidate towers is identical in design to production.
- **Candidate pipeline framework** (`candidate-pipeline/`): The composable Source → Hydrator → Filter → Scorer → Selector pipeline structure mirrors production exactly.
- **Home mixer orchestration** (`home-mixer/`): The pipeline stages, hydrator types, filter set, and scorer composition are all representative of how production assembles the feed.
- **Thunder in-network store** (`thunder/`): The Kafka-backed in-memory post store with per-user buckets, retention trimming, and realtime ingestion is a faithful representation of the production in-network retrieval path.
- **Grox content-understanding pipeline** (`grox/`): The task execution engine, classifier dispatch, and embedder interfaces are representative of the production Grox service.
- **Ads blending** (`home-mixer/ads/`): The partition-organic and safe-gap blending algorithms are included. Production ads ranking involves additional proprietary ad quality models not included here.

### Simplified or omitted

- **Scoring weights**: The weighted scorer in `run_pipeline.py` uses hardcoded example weights (favorite=1.0, reply=0.5, repost=0.3, dwell=0.2). Production uses learned weights that are updated continuously and differ across user segments, surfaces (For You vs. Following vs. Search), and content types. The weights in this repo are illustrative.
- **User features**: The example sequence (`example_sequence.json`) provides a minimal 3-item history. Production uses up to 127 history items plus real-time user state including follower graph, topic interests, starter pack membership, impression bloom filters, and IP-based geo signals. The `history_seq_len=127` is correctly set in the model config, but longer histories will produce different (better) results.
- **Real-time training**: Production Phoenix is trained continuously on a stream of fresh engagement data. The open-source checkpoint is frozen at a point in time. The model will not adapt to new content trends or individual behavior shifts.
- **Trust and safety signals**: The Grox pipeline includes PTOS policy enforcement and safety classifiers (`grox/classifiers/content/`), but these depend on internal classifier models and Strato data loaders that are not included. The code structure is present; the running classifiers are not.
- **Subscription and monetization signals**: Production filtering accounts for subscription tiers (Super Follows, X Premium), paywalled content eligibility, and creator monetization state. The `IneligibleSubscriptionFilter` structure is present but operates on simplified subscription data.
- **Served history deduplication**: The `PreviouslyServedPostsFilter` uses an impression bloom filter in production to avoid reshowing recent content across sessions. The open-source implementation uses an in-memory set per request, which does not persist across calls.
- **Author diversity and OON boost**: The `AuthorDiversityScorer` and `OONScorer` are included structurally, but the specific attenuation curves and out-of-network boost factors are set to example values, not the production-calibrated ones.
- **Ads quality model**: Ad injection positions and brand safety tracking are included (`home-mixer/ads/`), but the ad quality scoring model that determines which ads are eligible is not — production ads are ranked by a separate model not covered by this release.
- **Video engagement signals**: `P(video_view)` and `P(photo_expand)` are predicted but the serving infrastructure that tracks actual video completion rates for feedback is not included.

---

## 4. Performance Differences

### Latency

The open-source pipeline is not optimized for serving latency. Running `run_pipeline.py` on a CPU performs full JAX JIT compilation on first call (several seconds), then subsequent calls run in tens to hundreds of milliseconds for the mini model and 537K corpus.

Production targets sub-100ms end-to-end latency for the ranking step and runs the full pipeline on GPU/TPU clusters with:
- Pre-compiled model graphs
- Batched inference across many concurrent users
- ANN index serving (FAISS or equivalent) for retrieval — not dot-product scan
- Embedding table sharding across multiple hosts
- Thunder serving from in-memory stores co-located with the home mixer

Expect the open-source pipeline to be 10–100× slower per query than production, almost entirely due to missing serving infrastructure rather than the model itself.

### Ranking accuracy

No production engagement metrics are included in this release. The mini model has demonstrably lower absolute AUC than the full production model by virtue of its size, and the frozen checkpoint is months behind continuous training. Accuracy comparisons should be treated as lower bounds, not representative of what X users experience.

The relative improvement from retrieval → ranking (does the ranker correctly up-rank more relevant posts within the retrieved set?) should behave qualitatively correctly even with the mini model.

---

## 5. Simplifications Made for Clarity

Several changes were made deliberately to make the code easier to read and run:

- **Single-language Python for ML components**: The ranking and retrieval models are in JAX/Haiku. Production uses a mix of systems languages for serving infrastructure. Python was chosen here for readability.
- **Rust for pipeline components**: `candidate-pipeline/`, `thunder/`, and `home-mixer/` are in Rust, matching the production language choice for the serving pipeline.
- **Removed internal service dependencies**: Production home mixer calls internal microservices for user graph hydration, author verification status, video duration, and subscription state. These are replaced with stub data structures in the open-source version.
- **Removed Kafka and Strato**: Thunder ingests from Kafka in production. The open-source `thunder/` provides the data structure and retrieval logic but does not include a running Kafka consumer. Similarly, Grox data loaders reference Strato (X's internal data platform) which is replaced with interface stubs.
- **Config JSON instead of internal config system**: Model configs are exported as plain JSON files. Production uses a proprietary config management system.
- **Single user at a time**: The pipeline runs inference for one user per call. Production batches many users together for throughput.
- **No A/B experimentation framework**: Production ranking includes experiment flags for feature rollouts and model comparisons. These are omitted; the code represents a single fixed configuration.

---

## Summary

This repository is an accurate architectural representation of the X For You feed — the design decisions, pipeline structure, model architecture, and training approach are all genuine. The gaps are primarily in scale (model size, corpus coverage), operational infrastructure (continuous training, ANN serving, Kafka integration), and system completeness (internal classifiers, serving latency optimizations, A/B experiment flags).

If you are studying how large-scale recommendation systems work, the code here is a faithful guide. If you are trying to reproduce production-level ranking quality or serve results to real users at production latency, expect significant additional engineering work beyond what is included.
