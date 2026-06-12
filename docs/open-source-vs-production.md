---
title: "Open-Source Release vs. Production X: What's the Same and What's Not"
topic: algorithm-transparency
slug: open-source-vs-production
published: 2026-05-15
author: X Engineering
---

# Open-Source Release vs. Production X: What's the Same and What's Not

This document is an honest account of the gaps between the code and model artifacts in this repository and the system that actually runs the X For You feed. The architecture is real. Several key numbers are not.

The goal is to prevent a common misreading: the open-source release is an accurate description of *how* the system works, not a faithful replica of *how well* it works. If you run the pipeline end-to-end and rank 537K sports posts, you will get a correct demonstration of the algorithm's structure. You will not get production-grade accuracy, latency, or coverage.

---

## 1. Model Size

**Open-source (this repo)**

The Phoenix model shipped here is a mini checkpoint:

| Parameter | Released value |
|---|---|
| Embedding dimension | 128 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Key size | 32 |
| Widening factor | 2× |
| User/Item/Author vocab | 1,000,000 each |
| Hashes per entity | 2 |
| Action types | 19 |

Total weights: approximately 3 MB for model parameters, plus ~1.4 GB of embedding tables per model (retrieval and ranking), for a roughly 3 GB combined artifact.

**Production**

The production Phoenix model uses the same Grok-based transformer architecture but at significantly larger scale. The `phoenix/README.md` notes directly: *"Production uses a larger model with more layers and wider embeddings."* The specific production dimensions are not disclosed, but typical large-scale recommendation transformers in this class run embedding dimensions in the range of 512–2048 and use dozens of transformer layers. The production model is trained on continuous real-time engagement data; the released checkpoint is a frozen snapshot from that process.

**What this means for you**: The mini model will produce ranking outputs that reflect the correct *structure* — candidates that match user engagement history rise, unrelated content falls — but the absolute accuracy and separation between scores will be lower than in production. Do not benchmark ranking quality from this checkpoint against production A/B metrics.

---

## 2. Retrieval Corpus Size

**Open-source (this repo)**

The bundled `sports_corpus.npz` contains approximately 537,000 sports-related post IDs collected from a 6-hour window and filtered by the Sports topic. Candidate embeddings are pre-computed and stored in the artifact.

**Production**

The production Phoenix retrieval index covers the full global X corpus: hundreds of millions of posts across all topics, updated continuously. Approximate nearest neighbor (ANN) search in production runs over a corpus that is roughly 400–1000× larger than the demo corpus, with hourly or continuous index refreshes.

**What this means for you**: The demo retrieval pipeline runs in seconds on a laptop. Production retrieval at full corpus scale requires dedicated ANN infrastructure (FAISS, ScaNN, or equivalent). The two-tower model architecture is identical; the infrastructure to run it at scale is not included.

---

## 3. Feature Availability

### Included and architecturally faithful

These components in the repository accurately reflect their production counterparts:

- **Pipeline orchestration (`home-mixer/`)**: The Rust-based CandidatePipeline framework — sources, hydrators, filters, scorers, selectors, side effects — is the actual orchestration layer. The stage order, interface definitions, and gRPC server structure match production.
- **Thunder**: The in-memory in-network post store and Kafka consumer logic reflects how in-network candidates are served. Sub-millisecond per-user lookups over a live Kafka-fed store are real.
- **Phoenix architecture**: The two-tower retrieval model, the transformer ranking model with candidate isolation, hash-based embeddings, and multi-action prediction (15+ engagement types) are faithful descriptions of the production approach.
- **Candidate Pipeline framework (`candidate-pipeline/`)**: The trait-based composable pipeline abstraction is the actual framework.
- **Grox content-understanding pipeline (`grox/`)**: The task execution engine and the task types — spam detection, PTOS policy enforcement, post-category classification, ASR, multimodal embeddings — reflect real production workloads.
- **Filtering logic**: The full pre-scoring and post-selection filter set (duplicates, age, muted keywords, socialgraph blocks, previously-seen/served, subscription gating, visibility/spam/violence) is accurate.
- **Scoring formula**: The weighted multi-action score — `Σ (weight_i × P(action_i))` with positive weights for favorable actions and negative weights for block/mute/report — is the actual formula.
- **Ads blending (`home-mixer/ads/`)**: The safe-gap organic/ads blending logic and brand-safety boundary tracking reflect the production ads injection mechanism.
- **Query hydrators**: The full set of user-context hydrators (followed user IDs, blocked/muted user IDs, impression bloom filters, starter packs, inferred topics, mutual follows, served history, demographics, inferred gender, IP) is included.

### Simplified or absent

These areas have meaningful gaps between the release and production:

- **Model weights**: The released checkpoint is a frozen mini snapshot. Production weights are continuously updated from real-time engagement data across all of X. The released model will not reflect recent training signal.
- **Corpus embedding index**: No infrastructure for building or refreshing the ANN index over the full live corpus is included. The demo uses a pre-built static NPZ file.
- **Scoring weights**: The per-action weights used in the weighted scorer in production are not published. The framework is correct; calibrated production weights are not.
- **Real-time feature stores**: The hydrators reference feature stores (user action sequences, scoring sequences, cached posts) that in production are backed by low-latency key-value stores (e.g., Manhattan, Memcached). The open-source code defines the interfaces; the backend data infrastructure is not included.
- **Kafka and event streams**: Thunder's Kafka consumer logic is included structurally; running it requires a live Kafka cluster with X's internal post event schema.
- **Phoenix MoE source**: The `phoenix_moe_source.rs` candidate source references a Mixture-of-Experts variant of Phoenix used in production. The open-source Phoenix code covers the standard dense transformer only.
- **Author and user graph signals**: Production hydrators enrich candidates with real-time author follower counts, engagement rates, and account health signals. Placeholder or stub hydrators are present; live graph lookups require the backing services.
- **Grok topics inference**: The `inferred_grok_topics_query_hydrator.rs` references an inference pipeline for topic classification that is not included in this release.
- **Safety classifiers**: Grox includes task skeletons for PTOS policy enforcement and safety screening; the fine-tuned classifier models used in production are not distributed here.

---

## 4. Performance Differences

### Latency

| Stage | Open-source demo | Production |
|---|---|---|
| Model initialization | 20–60 seconds (JAX JIT compile) | Persistent; model pre-loaded |
| User embedding (retrieval) | ~5–15 ms (CPU, mini model) | <2 ms (GPU/TPU, full model) |
| ANN retrieval over 537K | ~10–50 ms (NumPy dot product) | <10 ms (dedicated ANN service over 100M+ items) |
| Ranking (64 candidates) | ~10–30 ms (CPU, mini model) | <5 ms (GPU/TPU, full model) |
| End-to-end pipeline | seconds on first call (JIT) | <100 ms target (99th pct) |

JAX JIT compilation on first call adds substantial warm-up latency in the demo. Production serves from pre-compiled, pre-loaded models with no JIT stall.

### Accuracy

The ranking accuracy of the mini model on the sports demo corpus is not directly comparable to production metrics. Two factors compound:

1. **Model capacity**: 4 layers at 128-dim has substantially less representational capacity than the production model. Engagement predictions will be noisier, with less separation between relevant and irrelevant candidates.
2. **Training data currency**: The released checkpoint is a point-in-time snapshot. It has not been updated with recent engagement data, trending topics, or new accounts. Ranking on current content using a stale model will show degraded accuracy.

No A/B test or NDCG benchmarks against production are published. Third-party evaluations on the demo corpus reflect architecture capacity on a small frozen dataset — they are not a measure of the live product.

---

## 5. Simplifications Made for Clarity

Several choices were made to make this release understandable and runnable outside X's infrastructure:

**Self-contained artifacts**: The released model artifacts (embedding tables, model params, sports corpus) are pre-built so the pipeline runs without X's internal data pipelines. This required selecting a bounded demo corpus and exporting a static snapshot rather than showing continuous training.

**No production services**: References to internal services (Kafka brokers, feature stores, safety model endpoints, the ANN index service) are present as interface definitions in Rust and Python but are not runnable without the corresponding infrastructure. The architecture is accurate; the wiring to live services is removed.

**Mini model by default**: Distributing the full production model would require significantly more storage and compute to evaluate. The mini model at 128-dim / 4-layer demonstrates the architecture at a scale that runs on a laptop CPU within a few seconds per batch.

**Static engagement history**: The bundled `example_sequence.json` provides a three-post sports engagement history. In production, the user action sequence contains hundreds of recent interactions across all content types, surfaces, and time horizons.

**Single topic corpus**: Restricting the demo corpus to sports posts simplifies evaluation — a user who liked NFL, NBA, and NHL posts should retrieve more sports content — but obscures the cross-topic retrieval behavior that is central to the Out-of-Network feed in production.

**No online learning**: Production Phoenix is trained continuously on real-time engagement signals. This repo ships a frozen checkpoint. The training loop, data pipeline, and continuous training infrastructure are not included.

---

## Summary of Gaps

To run the actual For You feed you would additionally need:

- A production-scale ANN index service over the live post corpus (100M+ items, continuously refreshed)
- Live user action sequence and feature stores with sub-10 ms lookup latency
- Continuously trained model weights (or a training pipeline against real engagement data)
- Kafka infrastructure with the X post event schema for Thunder
- Calibrated per-action scoring weights from production A/B experiments
- Fine-tuned Grox safety and spam classifier models
- Author/user graph services for real-time follower and engagement rate features
- The Grok topics inference pipeline for topic-based candidate sourcing

Everything in this repository accurately describes the architecture and logic of the system. The open-source release is designed to be transparent about *what* the algorithm does and *why* — not to be a drop-in replacement for the production service.
