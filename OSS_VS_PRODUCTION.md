# Open-Source vs. Production X Algorithm

This document compares what is in this repository against the production For You feed running on X. It is written to be honest about the gaps so you can calibrate your expectations before building on or studying this code.

---

## 1. Model Size

### Open-source (mini Phoenix)

The ranking and retrieval transformers shipped here use the following configuration:

| Parameter | Value |
|---|---|
| Embedding dimension | 128 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Key size | 32 |
| Widening factor | 2 |
| History sequence length | 127 |
| Candidate sequence length | 64 |
| Vocab per entity (user/item/author) | 1,000,000 |

Each of the two checkpoints (retrieval and ranker) is roughly 3 MB of transformer weights plus ~1.4 GB of embedding tables, totalling ~3 GB for the full artifact bundle.

### Production Phoenix

Production uses a significantly larger model with more transformer layers, wider embeddings, and additional capacity for mixture-of-experts (MoE) routing — as suggested by the `phoenix_moe_source.rs` candidate source included in home-mixer. The exact production parameter count is not disclosed, but the architecture is Grok-based and the production system operates at a scale that requires dedicated accelerator clusters with custom throughput optimizations. The phoenix/README.md explicitly notes: *"Production uses a larger model with more layers and wider embeddings."*

**Gap:** The open-source model is a miniaturized snapshot. Its embedding quality and ranking fidelity will be substantially lower than production. Do not benchmark this model's accuracy against real X feed quality.

---

## 2. Corpus Size

### Open-source corpus

The included `sports_corpus.npz` contains ~537,000 post IDs drawn from a 6-hour window filtered to the "Sports" topic. This is the only corpus provided and it covers a single domain.

### Production corpus

Production Phoenix retrieval operates over a global corpus of hundreds of millions of live posts across all topics, refreshed continuously. The ANN index backing production retrieval is rebuilt and served at a cadence that keeps it aligned with real-time post creation. The production corpus is at minimum three orders of magnitude larger than the sports demo corpus.

**Gap:** The demo corpus is adequate for verifying that the pipeline runs end-to-end and for experimenting with the retrieval architecture, but it cannot replicate production recall behaviour, diversity, or freshness. Any retrieval quality numbers you measure on the sports corpus are not comparable to production metrics.

---

## 3. Feature Availability

The following table maps components included in this repo against what is known about the production system:

| Component | Open-source status | Notes |
|---|---|---|
| Phoenix retrieval (two-tower) | ✅ Included | Mini checkpoint; architecture faithful |
| Phoenix ranking transformer | ✅ Included | Mini checkpoint; architecture faithful |
| Phoenix MoE variant | ⚠️ Source stub only | `phoenix_moe_source.rs` present; no model checkpoint |
| Phoenix topics source | ⚠️ Source stub only | `phoenix_topics_source.rs` present; no model |
| Thunder (in-network store) | ✅ Included | Full Rust implementation with Kafka ingestion |
| Home Mixer orchestration | ✅ Included | Full pipeline with query + candidate hydrators |
| Candidate pipeline framework | ✅ Included | Reusable Rust traits for sources/hydrators/filters/scorers |
| Grox content understanding | ✅ Included | Classifiers, embedders, task engine, spam/policy detection |
| Ads blending | ✅ Included | `home-mixer/ads/` with brand-safety tracking |
| Query hydrators | ✅ Included | Topics, starter packs, bloom filters, mutual follows, history |
| Candidate hydrators | ✅ Included | Engagement counts, language codes, media, quote expansion, mutual follows |
| Who-to-follow source | ✅ Included | `who_to_follow_source.rs` |
| Prompts source | ✅ Included | `prompts_source.rs` |
| Push-to-home source | ✅ Included | `push_to_home_source.rs` |
| Continuous model training | ❌ Not included | Production trains on real-time engagement data 24/7 |
| ANN index serving infrastructure | ❌ Not included | FAISS / custom ANN cluster not included |
| Distributed Thunder cluster | ❌ Not included | Production Thunder shards across many nodes |
| Trust & safety enforcement | ❌ Partially only | `VFFilter` present; full policy models not included |
| Personalized topic models | ❌ Not included | Production uses separate topic affinity models |
| A/B experimentation layer | ❌ Not included | Production ranking weights are experiment-gated |

**Gap:** The pipeline structure and core ML architecture are faithfully represented. However, the production system includes additional ML models for topics, MoE routing, and policy enforcement that are not shipped here either as code or checkpoints.

---

## 4. Performance Differences

### Latency

The open-source pipeline is designed for correctness and readability, not production latency. Specific production numbers are not disclosed, but the following are known simplifications that affect latency:

- **No ANN acceleration**: The retrieval stage uses brute-force dot product similarity over the 537K-item sports corpus. Production uses an approximate nearest-neighbor index (likely FAISS or a custom solution) that retrieves from hundreds of millions of items in single-digit milliseconds.
- **No batching or async serving**: Production home-mixer handles thousands of concurrent requests with batched transformer inference on accelerators. The open-source pipeline runs sequentially on CPU.
- **JAX JIT compile cost**: First-run latency includes JAX tracing and compilation, which can take tens of seconds. Production models are pre-compiled and cached.
- **No embedding table sharding**: Production embedding tables are distributed across nodes; the OSS version loads 2.8 GB of embeddings into a single process.

### Ranking accuracy

The production Phoenix model is trained continuously on real X engagement data across all users and topics. The open-source checkpoint is:

- A frozen point-in-time snapshot (not updated after release)
- Trained with the same architecture and data pipeline as production, but at mini scale
- Likely weeks or months stale relative to current production engagement distributions

Empirically, smaller transformer models in recommendation systems see significant NDCG and AUC drops as embedding dimension and layer count decrease. The 128-dim / 4-layer config here is a functional demonstration, not a quality benchmark.

---

## 5. Simplifications Made for Clarity

The following simplifications were deliberately made in this release to make the code approachable for external developers:

1. **Single entry-point pipeline** — `phoenix/run_pipeline.py` collapses retrieval and ranking into one script. Production runs these as separate distributed services with their own SLAs and scaling policies.

2. **Static example sequence** — `example_sequence.json` contains 3 hard-coded sports engagement events. Production derives sequences from a user's full engagement history, potentially thousands of events long, from a live feature store.

3. **Sports-only corpus** — Restricting the demo corpus to a single topic and 6-hour window makes the demo runnable on a laptop. Production indexes the entire post graph continuously.

4. **Single checkpoint, no continuous training** — Providing a frozen checkpoint avoids the complexity of the real-time training pipeline (data ingestion, loss computation, optimizer state, checkpoint rotation). The production system trains continuously with fresh labels.

5. **Simplified scoring weights** — The `weighted_scorer.rs` uses fixed action weights. Production weights are tuned continuously through automated experimentation and are not disclosed.

6. **No rate limiting or quota enforcement** — Production Thunder and home-mixer include per-user and per-surface rate limits, impression quotas, and diversity guardrails that are not represented in the open-source version.

7. **Partial trust & safety** — The `VFFilter` post-selection filter is present, but production enforcement includes real-time classifiers for violence, hate speech, and spam that run as separate services not included in this release.

---

## Summary

This repository is an honest, architecturally faithful representation of how the X For You feed works. The pipeline structure, transformer architecture, attention masking design, candidate isolation, and scoring framework are all real. What is not production-grade is model scale, corpus scale, serving infrastructure, and real-time training. If you are studying the algorithm to understand *how* it works, this code is accurate. If you are benchmarking *how well* it works against the live feed, expect a large gap — the mini model, frozen checkpoint, and narrow demo corpus are not intended to reproduce production ranking quality.
