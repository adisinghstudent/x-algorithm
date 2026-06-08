# Open-Source Algorithm vs. Production X: What's the Same and What's Not

This document is a direct, honest comparison between the code and models in this repository and the production "For You" feed system running on X. Its goal is to set accurate expectations: the open-source release is a useful reference implementation, not a production replica.

---

## 1. Model Size

### Open-Source (Phoenix Mini)

The released Phoenix model uses the following configuration:

| Parameter | Value |
|---|---|
| Embedding dimension | 128 |
| Transformer layers | 4 |
| Attention heads (Q / KV) | 4 / 4 |
| Key size | 32 |
| FFN widening factor | 2 |
| History sequence length | 128 |
| Candidate sequence length | 32 |
| Vocab size (user / item / author) | 1,000,000 each |

The two embedding tables (one for retrieval, one for ranking) together account for almost all of the ~3 GB artifact weight. The transformer itself is only a few MB; the size comes from the vocabulary projections.

The `README.md` summary line says "256-dim embeddings, 2 transformer layers." The per-component `phoenix/README.md` Mini Config table says 128-dim and 4 layers. The code reads its config from the packaged `config.json` at runtime, so the artifact is the ground truth. The top-level README description contains an error and should not be treated as authoritative.

### Production

`phoenix/README.md` acknowledges: "Production uses a larger model with more layers and wider embeddings." No specific production dimensions are published. Based on the architecture file, the model supports grouped-query attention (`num_q_heads ≠ num_kv_heads`), a separate Mixture-of-Experts retrieval variant (`PhoenixMoeSource`), and wider embeddings. None of these production-scale configs or MoE weights are in the repository.

**Gap:** The open-source model is a deliberate miniaturization. Ranking quality, recall depth, and representation capacity will be materially lower than what runs in production.

---

## 2. Corpus Size

### Open-Source

The demo retrieval corpus (`sports_corpus.npz`) contains approximately **537,000 post IDs** from a 6-hour window, filtered exclusively to the Sports topic. This is a single-topic, short-window slice chosen to keep the artifact under a few hundred MB and to make out-of-the-box inference feasible on a laptop.

Retrieval by default fetches `top_k=200` candidates from this corpus before passing them to the ranker.

### Production

Production Phoenix operates over a continuously refreshed global corpus of all posts across all topics and languages. The scale is several orders of magnitude larger — hundreds of millions to billions of active candidates at any given time. The retrieval index is updated in near-real time as new posts arrive and old ones age out.

**Gap:** The demo corpus cannot reproduce cross-topic discovery, trending content, or any behavior that depends on content diversity. Results on the demo corpus reflect only sports-domain retrieval and should not be extrapolated to full feed quality.

---

## 3. Feature Availability: What Is Included and What Is Simplified

### Fully Included

- **Core transformer architecture** (`grok.py`, `recsys_model.py`): RoPE, RMSNorm, SwiGLU FFN, GQA, candidate-isolation attention mask, bfloat16 forward pass — all present and faithful to the architecture description.
- **Two-tower retrieval model** (`recsys_retrieval_model.py`): user tower (transformer + mean pool + L2-norm) and candidate tower (MLP or mean pool + L2-norm), dot-product retrieval via matrix multiply.
- **End-to-end inference pipeline** (`run_pipeline.py`): retrieval → ranking → weighted score → top-k output in a single script.
- **Thunder in-network candidate store** (`thunder/`): full Rust implementation, Kafka ingestion (`tweet_events_listener`, `tweet_events_listener_v2`), per-user DashMaps for original/secondary/video posts, gRPC service, delete propagation, Prometheus metrics.
- **Grox content-understanding pipeline** (`grox/`): async gRPC server, plan executor, nine registered plans (safety, spam, embedding, reply ranking, PTOS), Kafka and Strato data loaders, ASR processor for video, multimodal post embedder skeleton.
- **Home Mixer orchestration** (`home-mixer/`): full source list (scored posts, ads, who-to-follow, prompts, push-to-home, Phoenix MoE, Phoenix topics, cached posts, TweetMixer), all query and candidate hydrators, WeightedScorer with 20 signal types, AuthorDiversityScorer, BlenderSelector with two ad-blending strategies, all side effects including served-history tracking and Kafka publishing.
- **Candidate pipeline framework** (`candidate-pipeline/`): generic Rust pipeline with 10 ordered stages, parallel execution within stages, per-stage latency instrumentation.

### Present but Externally Dependent (Not Self-Contained)

- **Grox multimodal embedder** (`MultimodalPostEmbedderV5`): calls an external `RECSYS_EMBED_V5` HTTP endpoint. The v5 embedding model weights and architecture are not in the repository. The embedder code is complete but cannot run without access to that endpoint.
- **Grox VLM spam classifier**: calls `VLM_PRIMARY` (a vision-language model endpoint) for spam and safety classification. Same situation — the classifier logic is present but the model is external.
- **Scoring weight constants**: `WeightedScorer` references `p::FAVORITE_WEIGHT`, `p::REPLY_WEIGHT`, etc. from a `params` module. The module is referenced in the code but the actual numeric values are not exposed in any published file.
- **ThunderCluster config**: cluster IDs, max results, and algorithm flags are configurable but their default or production values are not included.

### Simplified or Absent

- **Training code**: only inference/export is provided. No training loop, loss function, optimizer config, or data preprocessing pipeline is included.
- **MoE model weights**: `PhoenixMoeSource` is registered as a candidate source in home-mixer. No MoE model architecture or weights are published in `phoenix/`.
- **Continuous training**: production trains continuously on real-time engagement data; the released checkpoint is frozen at a single point in time.
- **Real infrastructure clients**: all external service clients (`ProdAdIndexClient`, `SafetyLabelStoreClient`, `TESClient`, `ReplyMixerClient`, `PhoenixPredictionClient`, `GizmoduckHydrator`, `StratoLoader`, etc.) are present as interfaces but require live X backend infrastructure to function.
- **User embedding tables**: the released tables cover 1 million users; production tables cover hundreds of millions to billions. Any user not in the released table receives a zero or default embedding.

---

## 4. Performance Differences

### Latency

Thunder's `thunder_service.rs` instruments per-request latency and logs metrics via Prometheus. The README claims sub-millisecond in-network lookups for the in-memory post store. The candidate pipeline framework annotates its `execute` path with `#[xai_stats_macro::receive_stats(latency=Bucket500To2500)]` (500–2500 ms bucket), which implies the full pipeline from query hydration through side effects is expected to complete in that range in production.

Running the released Python inference pipeline (`run_pipeline.py`) on a laptop with a 537K corpus will be significantly slower than that: JAX JIT compilation on first call can take 30–60 seconds; subsequent calls on CPU will be in the seconds range for 200 candidates. The pipeline is not optimized for latency in the open-source configuration.

### Ranking Accuracy

There is no accuracy benchmark or evaluation set included in the repository. The `phoenix/README.md` does not report NDCG, precision@k, or any offline metric for the mini model. The mini model's lower capacity (128-dim vs. production), frozen weights, and domain-limited retrieval corpus mean that ranking quality on real-world data cannot be assessed from this release alone.

**Gap:** Do not use the open-source pipeline to benchmark or compare ranking quality against the production system. The inputs (corpus, user history depth, feature richness) are too different for a fair comparison.

---

## 5. Simplifications Made for Clarity and Distribution

The following choices were made explicitly to make the release usable outside of X's infrastructure:

1. **Single-topic demo corpus.** The 537K sports corpus fits in a few hundred MB and makes retrieval runnable on commodity hardware. A global corpus would require terabytes of storage and distributed indexing.

2. **Frozen checkpoint.** Shipping a single `artifacts/oss-phoenix-artifacts.zip` avoids the complexity of publishing a continuous training pipeline. The downside is that the model reflects engagement patterns from a specific point in time.

3. **Vocabulary capped at 1M.** User, item, and author vocabularies are capped at 1 million hashes each (2 hashes per entity via a linear-congruential hash). This keeps embedding tables at ~1.4 GB each. Production vocabularies are larger and use more sophisticated entity representations.

4. **Demo scoring weights.** `run_pipeline.py` hardcodes `favorite × 1.0, reply × 0.5, repost × 0.3, dwell × 0.2`. The actual `WeightedScorer` in home-mixer uses ~20 signal types with weights from a params module that is not published.

5. **No infrastructure layer.** All external service calls (ads, safety labels, Strato data, user demographics, mutual follow graphs, impression bloom filters) are present as interfaces but require X's internal infrastructure. A standalone deployment would need to stub or replace all of these.

6. **JAX/Python for ML, Rust for serving.** The architecture is split: model inference is Python/JAX, serving infrastructure is Rust. The two halves communicate over gRPC. The open-source release includes both halves, but wiring them together requires the external service clients mentioned above.

---

## Summary

This repository gives an accurate architectural picture of how X's For You feed is structured, and it provides a runnable end-to-end inference demo for the sports domain. The code for every major component is present. However, the released model is intentionally smaller than production, the corpus is a narrow demo slice, training is excluded, and several key components (embedding model, VLM, scoring weights, infrastructure clients) depend on external services that are not published.

Use this release to understand the system design, explore the attention architecture, and experiment with the sports-domain demo. Do not use it to replicate production feed quality or benchmark against live X recommendations.
