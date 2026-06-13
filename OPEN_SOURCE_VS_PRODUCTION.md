# Open-Source vs. Production: What This Repository Actually Is

This document exists to prevent a common misreading of this release. The code here is a faithful, runnable representation of the architecture that powers X's For You feed — but it is not the production system. The gaps below are real and significant. Read this before building anything that assumes production-level behavior.

---

## 1. Model Size

The open-source Phoenix release ships a **mini model** intended for local experimentation.

| Dimension | Open-Source (Mini) | Production |
|---|---|---|
| Embedding dimension | 128 | Larger (undisclosed, multiple ×) |
| Transformer layers | 4 | More layers (undisclosed) |
| Attention heads | 4 | More heads |
| Key size | 32 | Larger |
| Widening factor | 2 | Larger |
| Total parameter count | ~tens of millions | Much larger (not disclosed) |

The phoenix/README.md notes explicitly: _"Production uses a larger model with more layers and wider embeddings."_ The mini config was chosen so the full artifact set (~3 GB for both retrieval and ranking embedding tables combined) can be distributed via Git LFS and run on a developer laptop. Do not benchmark this config and expect to reproduce production ranking quality.

Additionally, the May 2026 release notes mention a 256-dim / 4-head / 2-layer variant as the "pre-trained mini" checkpoint. The phoenix/README.md describes the runnable checkpoint as 128-dim / 4-layer. These are both mini configurations; neither is the production scale.

---

## 2. Corpus Size

The included retrieval corpus (`sports_corpus.npz`) contains approximately **537,000 sports-related post IDs** drawn from a single 6-hour window, filtered to the "Sports" topic.

Production Phoenix retrieval operates against a **global corpus of hundreds of millions to billions of posts** across all topics and time windows, updated in near-real-time. The ANN index in production is rebuilt continuously as new posts are created and old posts age out.

Practical consequences:

- The open-source retrieval stage will only surface sports content regardless of the simulated user history you provide, because the corpus contains nothing else.
- Retrieval recall numbers you measure against the 537K corpus have no relationship to production recall, which operates at many orders of magnitude larger scale.
- The included `example_sequence.json` simulates a user who has liked NFL, NBA, and NHL posts, which is deliberately consistent with the sports-only corpus. Swapping in non-sports history will still only return sports posts.

---

## 3. Feature Availability

### What is included

- **Core pipeline framework** (`candidate-pipeline/`): the `Source`, `Hydrator`, `Filter`, `Scorer`, `Selector`, and `SideEffect` traits that structure every stage of the feed assembly.
- **Thunder** (`thunder/`): the in-memory in-network post store architecture, including Kafka ingestion, per-user post stores (original posts, replies/reposts, video), retention trimming, and the gRPC serving interface.
- **Phoenix retrieval and ranking** (`phoenix/`): the two-tower retrieval model and the transformer ranking model with candidate isolation attention masking, in runnable JAX/Haiku. This includes hash-based embeddings, multi-action prediction, continuous action heads, post age buckets, and IP-address embeddings (disabled by default).
- **Home Mixer orchestration** (`home-mixer/`): query hydrators (followed topics, starter packs, impression bloom filters, mutual follow graphs, served history), candidate hydrators (engagement counts, brand safety signals, language codes, media detection, quote post expansion, mutual follow scores), all pre-scoring filters, scoring stack, and post-selection filters.
- **Ads blending** (`home-mixer/ads/`): ad injection and positioning within the feed, including organic-ad blending and brand-safety gap enforcement.
- **Grox content-understanding pipeline** (`grox/`): classifiers, embedders, task dispatcher, and plans for spam detection, PTOS policy enforcement, post-category classification, multimodal embedding, reply ranking, ASR, and summarization.

### What is simplified or absent

- **Serving infrastructure**: Thunder in production runs as a distributed in-memory cluster ingesting from Kafka at scale. The open-source code shows the data model and logic but not the distributed runtime, replication, or failover.
- **Real-time training**: Production Phoenix is trained continuously on live engagement data. The open-source checkpoint is frozen at a point in time. Embeddings will drift from production as the live model trains further.
- **ANN index**: The open-source retrieval uses brute-force dot-product search over 537K items, which works fine at that scale but is not how production serves results. Production uses an approximate nearest-neighbor index (not included) built over hundreds of millions of items.
- **Actual post content**: The corpus contains post IDs and pre-computed embeddings only, not raw text or media. The model operates on hash-based representations, not text tokens, so there is no natural language understanding of post content in this pipeline.
- **User data**: All user identities in the demo are synthetic (example_sequence.json). Real user hydration (following graph, engagement history, bloom filters) requires backend services not included here.
- **Scaling optimizations**: The phoenix/README.md states explicitly: _"This code is representative of the model used internally with the exception of specific scaling optimizations."_ Kernel fusion, quantization, sharding, and serving-specific inference optimizations are not present.
- **Policy and safety enforcement at scale**: Grox tasks for spam, PTOS, and content safety are included as architectural examples, but the classifiers themselves (model weights, rule configs) are not bundled.
- **Personalization features beyond engagement history**: The open-source pipeline includes the structural slots for followed topics, starter packs, and mutual follow graphs, but the backing data services are not present. The demo runs with a minimal synthetic history only.

---

## 4. Performance Differences

### Latency

Production For You feed requests are served in tens of milliseconds end-to-end. This is possible because:

- Thunder serves in-network candidates from an in-memory cluster with sub-millisecond lookup.
- Phoenix retrieval uses a pre-built ANN index, not brute-force scan.
- Phoenix ranking runs on dedicated accelerator hardware (TPUs or GPUs), not a developer CPU.
- All embedding table lookups are sharded across memory tiers optimized for recommendation workloads.

Running the open-source pipeline on a developer machine will take seconds per inference call for the ranking step alone, even against the mini model. This is not a defect in the code — it reflects the absence of the hardware and serving infrastructure that production relies on.

### Ranking accuracy

No direct accuracy comparison is possible because:

- The mini model has fewer parameters and different generalization capacity than the production model.
- The frozen checkpoint does not reflect the continuously updated production model weights.
- The sports-only corpus does not represent the distribution of content a real user encounters.
- The synthetic example history is not representative of real user engagement patterns.

The open-source pipeline demonstrates the correct algorithmic approach — the architecture, attention masking, multi-action prediction, and score combination are faithful to production. The numerical outputs are not expected to match production rankings.

---

## 5. Simplifications Made for Clarity

Several design choices in this release trade production fidelity for understandability:

- **Brute-force retrieval**: Scanning all 537K corpus items with a dot product is O(N) and easy to follow. Production uses approximate search structures that are harder to read but necessary at scale.
- **Single machine, single process**: The full pipeline runs as a single Python script (`phoenix/run_pipeline.py`). Production distributes each stage (Thunder, Phoenix retrieval, Phoenix ranking, Home Mixer) across separate services communicating via gRPC.
- **Static corpus**: The sports corpus is a static `.npz` file. Production indexes are dynamic, rebuilt as posts are created, deleted, and aged out.
- **Synthetic identity**: Hashes for the demo user and history items are derived from small integer IDs. Production uses a much larger and more carefully distributed hash space derived from real user and post identifiers.
- **No incremental updates**: The open-source code does not show how model weights are updated online. Production uses a continuous training loop that ingests real-time engagement labels and publishes updated checkpoints.
- **Grox as a library, not a service**: The `grox/` directory contains the task graph logic, but in production Grox runs as a separate long-running service with its own scheduling, rate limiting, and sink infrastructure.

---

## Summary

This repository gives you a correct and runnable picture of how X's For You feed is architecturally structured. You can use it to understand the pipeline stages, study the transformer design (especially the candidate isolation attention mask), and experiment with retrieval and ranking on a small sports corpus. You cannot use it to reproduce production recommendation quality, measure production-level latency, or replace the live system. The model is smaller, the corpus is a narrow slice, key backend services are absent, and the checkpoint is frozen. Those gaps are intentional — the goal of this release is architectural transparency, not a self-hosted X clone.
