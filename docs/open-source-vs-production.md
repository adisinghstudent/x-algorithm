---
title: "Open-Source vs. Production: What This Repo Actually Is"
topic: expectations
slug: open-source-vs-production
published: 2026-05-15
author: xAI
---

# Open-Source vs. Production: What This Repo Actually Is

This document is an honest accounting of the gaps between the code and artifacts in this repository and the production X For You feed system. Read it before filing issues or benchmarking results, because many apparent deficiencies are intentional.

---

## 1. Model Size

The production Phoenix model is substantially larger than what ships here. The README for the May 2026 release describes the packaged artifact as a **mini model with 256-dimensional embeddings, 4 attention heads, and 2 transformer layers**. The phoenix/README.md says directly: "This is a mini version of the Phoenix model… Production uses a larger model with more layers and wider embeddings."

The production system uses embeddings in the thousands of dimensions and many more transformer layers; exact figures are not published. For reference, the Grok-1 architecture this code derives from operates at 6,144-dimensional embeddings with 64 attention layers and a mixture-of-experts structure with 314B total parameters. Phoenix is a recommendation-system adaptation of that architecture, not a direct copy, but the scale gap is significant.

What this means in practice:

- The OSS model checkpoint (~3 GB compressed via Git LFS) is a frozen snapshot. Production is continuously retrained on live engagement data.
- Model capacity in the OSS release is intentionally reduced so it can run on a laptop. You can expect retrieval and ranking to produce reasonable relative orderings on the sports corpus but the absolute engagement predictions will not match production fidelity.
- The two-tower retrieval model and the transformer ranking model are architecturally faithful to production — the class structure, attention masking, candidate isolation, and RoPE positional encoding all reflect how the real system is built. The capacity, not the architecture, is what has been reduced.

---

## 2. Corpus and Data Scale

The included retrieval corpus (`sports_corpus.npz`) contains approximately **537,000 sports-related post embeddings** collected from a 6-hour window and filtered to the Sports topic. This is the only corpus included.

The production retrieval system operates over a global corpus of hundreds of millions of active posts updated in near-real time. The corpus is not topic-filtered; it covers all content categories. The 537K-post sports corpus is a demo slice chosen because it is small enough to distribute and representative enough to demonstrate two-tower retrieval.

Implications:

- Retrieval recall numbers measured against the sports corpus are not representative of production recall. The global corpus has orders-of-magnitude more candidates, making approximate nearest neighbor search both harder and more consequential.
- The sports corpus is a static snapshot. Production reindexes the corpus continuously as posts are created and deleted. The `thunder/` service in this repo implements the in-network real-time post store (backed by in-memory DashMap with configurable retention), but the global out-of-network corpus reindexing pipeline is not included.
- If you train your own model on the sports corpus and measure retrieval quality, those numbers reflect performance on a narrow topic slice, not the general distribution of X posts.

---

## 3. Feature Availability

### Included and architecturally faithful

These components are present in the repository and reflect production structure:

- **Phoenix two-tower retrieval model** (`phoenix/recsys_retrieval_model.py`): user tower, candidate tower, ANN retrieval via dot-product similarity, right-anchored RoPE positional encoding. The architecture matches production.
- **Phoenix transformer ranking model** (`phoenix/recsys_model.py`): Grok-based transformer with candidate isolation via a custom attention mask (`make_recsys_attn_mask`), post-age bucketing, hash-based embedding lookup for users/posts/authors, multi-action prediction heads (likes, reposts, replies, clicks, etc.).
- **End-to-end inference pipeline** (`phoenix/run_pipeline.py`): loads exported checkpoints, runs retrieval followed by ranking from a single entry point, mirrors the two-stage composition used in production.
- **Thunder in-network post store** (`thunder/`): Rust service, DashMap-backed in-memory store, Kafka consumer for real-time post ingestion, configurable retention, sub-millisecond lookup latency. Architecturally faithful.
- **Home Mixer orchestration layer** (`home-mixer/`): Rust service with query hydration, candidate sourcing (Thunder + Phoenix), candidate hydration (engagement counts, brand safety, language codes, media detection, mutual follow scores, quote expansion), filtering pipeline (duplicate removal, age filter, self-post filter, muted keywords, VF safety filter, retweet dedup), scoring, and selector. The pipeline framework structure matches production.
- **Grox content-understanding pipeline** (`grox/`): Python async service with task/plan/engine architecture, classifiers (spam, PTOS safety, post-category, banger screen), multimodal post embedders (v2 and v5), ASR processor, Kafka and Strato data loaders, and gRPC server. The structure and task definitions reflect the production content understanding system.
- **Candidate Pipeline framework** (`candidate-pipeline/`): Rust trait-based framework defining the stage contract (sources → hydrators → filters → scorers → selector → side effects), parallel execution model, and extension points.
- **Ads blending** (`home-mixer/ads/`): organic-ads partition blender and safe-gap blender with brand-safety-aware ad injection.

### Simplified or absent

These components are structurally present but the backing infrastructure, data, or trained models are missing or synthetic:

- **Grox classifiers** (`grox/classifiers/`): the Python code invokes an LLM via `grok_sampler.llm.LiteLLM` for classification (spam, safety, category). The `grok_sampler` package is an internal dependency not included here. The classifier structure is real; the model serving infrastructure behind it is not.
- **Embedding services**: the Grox multimodal post embedder references `grox.lm` and internal monitoring packages (`monitor.metrics`) not included in this repo. The embedder code describes the production embedding architecture but cannot run standalone without stubs.
- **Real-time Kafka ingestion**: Thunder and Grox both expect Kafka brokers with SASL authentication and specific topic schemas. No local Kafka setup is provided.
- **Strato data store**: `grox/data_loaders/strato_loader.py` and multiple Home Mixer hydrators reference Strato, X's internal Manhattan-backed key-value store. There is no substitute for this in the OSS release.
- **External service calls in hydrators**: Home Mixer hydrators reference Gizmoduck (user metadata), Tweetypie/core data, VF (visibility filtering), and other internal X microservices. These calls are shown structurally in the Rust source but will fail at runtime without those services.
- **Social graph data**: hydrators for followed users, blocked users, muted users, mutual follows, and impression bloom filters all depend on live social graph data. Test inputs in the repository use synthetic examples.
- **Impression history**: the served-history and impression-bloom-filter hydrators require per-user impression logs. No sample data is provided beyond what the synthetic test inputs exercise.
- **Continuous training loop**: the OSS checkpoint is frozen. The production Phoenix model is retrained continuously on real-time engagement signal. No training code or dataset is included.
- **Mixture-of-Experts variant**: the candidate sources list in README mentions `Phoenix MoE` as a candidate source. The OSS Phoenix code is a dense transformer; the MoE variant is not included.
- **A/B experiment framework**: `home-mixer/side_effects/phoenix_experiments_side_effect.rs` and related files reference an internal experiment platform. The side-effect structure is present; the experiment config system is not.

---

## 4. Performance Differences

### Latency

No production latency figures are published here, and the numbers you measure locally will not be representative for several reasons:

- The OSS model is running on CPU via JAX with a local sports corpus. Production runs on GPU/TPU clusters with dedicated serving infrastructure and hot caches.
- Thunder's in-memory store achieves sub-millisecond lookup for in-network posts at production scale. The OSS Rust service should replicate this locally for small post stores, but the behavior under production load (billions of in-flight requests, large DashMap cardinality) is not testable here.
- Home Mixer's pipeline latency in production is dominated by network I/O to Strato, Gizmoduck, and Phoenix scoring services — none of which are present in the OSS release. Local benchmarks will show pipeline logic cost only, not end-to-end request latency.

On a laptop, expect the `run_pipeline.py` end-to-end (JIT compilation included) to take tens of seconds on first run and a few seconds on warm runs against the sports corpus. This is not a production latency figure.

### Accuracy / Ranking Quality

The OSS model is a frozen checkpoint of a mini model trained on real data, but:

- It has not been updated since the checkpoint was exported. Production continuously retrains on fresh engagement signal, so the OSS model reflects an older distribution.
- The smaller model capacity (256-dim, 2-layer vs. production scale) means engagement predictions will be less calibrated, especially for low-frequency event types (replies, retweets vs. the higher-frequency like signal that dominates training).
- Retrieval recall on the sports corpus is not a proxy for production out-of-network retrieval quality across the full post graph.

There is no published benchmark comparing OSS model NDCG or precision against production. Do not treat this release as a performance benchmark of the live X recommendation system.

---

## 5. Simplifications Made for Clarity

Several design decisions in this release prioritize readability and runnability over production fidelity:

- **Single-file pipeline scripts**: `run_pipeline.py` runs the full two-stage pipeline in a single Python script with synthetic user inputs. Production splits these stages across distributed services with RPC boundaries between them.
- **Synthetic user inputs**: `run_pipeline.py` generates random engagement history for the demo user. No real user data is included or required.
- **Flat embedding lookup**: the OSS release uses a single unified numpy embedding table loaded from a `.npz` file. Production uses a distributed parameter server with hot embeddings for frequent IDs.
- **No serving infrastructure**: there is no gRPC server, load balancer, rate limiter, or health check for Phoenix. The `grox/` service has a gRPC server stub (`grox/service.py` is referenced in `main.py`), but no protobuf definitions are included.
- **Static corpus**: the sports corpus is a static `.npz` file. The corpus reindexing pipeline that keeps production embeddings fresh is not included.
- **Python for ML, Rust for services**: this split reflects production, but the interop layer (how Home Mixer calls Phoenix for scoring) is not shown. In production, Home Mixer calls Phoenix via RPC; in this release, they are separate runnable artifacts with no wiring between them.

---

## To Run the Actual Production System You Would Additionally Need

- Internal X microservices: Gizmoduck (user metadata), Tweetypie (post metadata), Strato/Manhattan (key-value store), VF (visibility filtering), and the social graph service.
- A running Kafka cluster with the correct topic schemas for post ingestion (Thunder) and task dispatch (Grox).
- The `grok_sampler` Python package and its model serving backend for Grox classifiers.
- The internal A/B experiment configuration framework referenced by Home Mixer side effects.
- GPU/TPU infrastructure and the continuous training pipeline to keep Phoenix up to date.
- The full post corpus reindexing pipeline for out-of-network retrieval at scale.
- Production-scale embedding tables (the OSS ones are sized for the mini model and sports corpus only).

This release gives you the architecture, the algorithms, and a runnable demo. It is not a drop-in replacement for the production system, and nothing in this repository should be interpreted as a claim that it is.
