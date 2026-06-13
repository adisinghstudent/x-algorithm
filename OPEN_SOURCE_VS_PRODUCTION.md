# Open-Source vs. Production X: What's the Same and What Isn't

This document compares the open-source x-algorithm release with the production
system that serves the X For You feed. The goal is to be honest about the gaps
so researchers and engineers can calibrate their expectations before trying to
replicate or extend the code.

---

## 1. Model Size

### Open-Source

The shipped Phoenix ranking model is explicitly a **mini** version. According
to `phoenix/README.md`:

> This is a mini version of the Phoenix model (128-dim, 4-layer transformer)
> trained on the same real-time engagement data as the production system.

The May 2026 update note describes the bundled checkpoint as:

> 256-dim embeddings, 4 attention heads, 2 transformer layers (~3 GB archive)

(The README body and the update note describe slightly different checkpoints;
both are dramatically smaller than production.)

### Production

The production Phoenix model uses a larger transformer with more layers and
wider embeddings. The exact configuration is not published. The Phoenix README
states:

> Production uses a larger model with more layers and wider embeddings.

Production Phoenix is derived from the Grok-1 architecture at full scale;
Grok-1 itself has 314 billion parameters. The recommendation-domain variant is
smaller than the language model but is still orders of magnitude larger than
the mini checkpoint shipped here.

**Gap summary:** The open-source ranker is a toy-scale model useful for
understanding architecture and running inference on a laptop. It cannot
replicate the ranking quality of the production system.

---

## 2. Corpus Size

### Open-Source

The retrieval corpus shipped with the release is `sports_corpus.npz`, which
`phoenix/README.md` describes as:

> ~537K sports-related post IDs from a 6-hour window, filtered by the "Sports"
> topic.

This is a narrow, time-bounded slice of a single content vertical.

### Production

Production Phoenix retrieval searches a **global corpus** of all posts that are
eligible to appear in any user's For You feed. The system is described as
narrowing "millions of candidates to hundreds." At X's scale the eligible corpus
at any given moment contains hundreds of millions of recent posts across all
topics, languages, and geographies.

**Gap summary:** The 537K sports-only corpus is roughly 3 orders of magnitude
smaller than production and covers a single topic vertical. Retrieval recall,
diversity, and cold-start behaviour will look nothing like production.

---

## 3. Feature Availability

### What's included

The open-source release covers the key components of the pipeline:

| Component | Included |
|---|---|
| Home Mixer (Rust, orchestration) | Yes — full pipeline stages |
| Candidate Pipeline framework (Rust traits) | Yes |
| Phoenix retrieval (two-tower model) | Yes |
| Phoenix ranking (Grok-based transformer) | Yes — mini weights |
| Thunder (in-network Kafka post store) | Yes — Kafka consumer + PostStore |
| Grox (content-understanding tasks) | Yes — classifiers, embedders, plans |
| Ads blending (home-mixer/ads) | Yes — organic/ad partitioning |
| Pre-scoring filters | Yes — 10+ filters |
| Post-selection filters | Yes — VF + conversation dedup |
| Scorers (Phoenix, weighted, author diversity, OON) | Yes |
| Query hydrators (user history, topics, starter packs, bloom filter, mutual follow, served history) | Yes |
| Candidate hydrators (engagement counts, brand safety, language, media, quote expansion, mutual follow score) | Yes |

### What's absent or simplified

**Serving infrastructure:** The gRPC `ScoredPostsService` interface is defined,
but the full distributed serving stack — sharding, caching layers, model
serving via TensorFlow Serving or JAX on TPU/GPU, load balancing, circuit
breakers — is not included.

**Training pipeline:** There is no training code. Production Phoenix is trained
continuously on real-time engagement signals. The open-source release is a
frozen inference-only checkpoint.

**Real-time feature stores:** Production relies on low-latency feature stores
for user engagement history, social graph lookups, and bloom filters. The
open-source code references these services (e.g. `StratoClient` in Thunder,
multiple hydrators that talk to gRPC endpoints) but does not ship the backend
services behind them.

**ANN index:** Production uses an approximate nearest-neighbor index (FAISS or
similar) over the full corpus, updated in near-real-time. The open-source
pipeline does a brute-force dot product over the 537K-post file.

**Safety and policy signals:** The Grox pipeline includes spam detection and
PTOS policy enforcement tasks, but the underlying classifiers depend on
internal model weights not released here.

**Personalization depth:** Production has access to a much longer and richer
engagement history per user. The open-source example sequence JSON contains a
limited history window.

**MoE sources:** `home-mixer/sources/` includes a `phoenix_moe_source.rs`
(Mixture-of-Experts retrieval source), indicating production uses MoE-augmented
retrieval. The open-source release does not ship MoE weights.

---

## 4. Performance Differences

### Latency

Production For You feed requests are served in the order of tens to low
hundreds of milliseconds end-to-end, driven by tight SLOs. This is achieved
through:
- Precomputed corpus embeddings refreshed asynchronously
- Compiled and quantized model serving on accelerator hardware
- Parallel hydrator execution across dozens of microservices
- In-memory caches for user features (Thunder sub-millisecond lookup)

The open-source `run_pipeline.py` does eager JAX inference on CPU, loading
model weights from disk on every run. Cold-start latency will be seconds to
minutes depending on hardware. It is not a latency benchmark.

### Ranking accuracy

Production Phoenix is continuously trained on billions of real engagement
events across hundreds of millions of users. The mini checkpoint in this
release:
- Was trained on the same engagement data but frozen at a point in time
- Has far fewer parameters, limiting its capacity to capture subtle relevance
  signals
- Was evaluated against a narrow sports corpus, not the full content universe

No quantitative accuracy comparison (AUC, NDCG, online A/B lift) is published
for the open-source model. Do not assume ranking quality is representative of
production.

---

## 5. Simplifications Made for Clarity

The release makes several deliberate simplifications to make the code
approachable:

**Single-file pipeline entry point.** `run_pipeline.py` collapses retrieval and
ranking into a single sequential Python script. In production these are
separate services communicating over gRPC, with retrieval results cached and
reused across multiple ranking requests.

**Static corpus file.** The `sports_corpus.npz` approach replaces a dynamic,
continuously-updated ANN index with a precomputed numpy array. This makes the
retrieval step reproducible offline but eliminates the freshness properties that
matter for a real-time feed.

**Fake dependency stubs.** The Rust home-mixer compiles but several hydrators
and sources call internal gRPC services (`strato`, `gizmoduck`, Phoenix model
server) that are not shipped. Running the Rust server end-to-end requires
either stubbing those clients or connecting to equivalent services.

**Simplified scoring weights.** `run_pipeline.py` uses a hand-coded weighted
score `(fav×1.0 + reply×0.5 + RT×0.3 + dwell×0.2)` as a demonstration. The
production weighted scorer (`home-mixer/scorers/weighted_scorer.rs`) applies
action weights that are tuned continuously as part of the training process.

**No continuous training loop.** The open-source model is a frozen snapshot.
Production Phoenix learns from every new engagement event; this code does not.

---

## Summary

The open-source x-algorithm is a faithful structural representation of the
production system: the pipeline stages, the attention-masking design for
candidate isolation, the hash-based embedding scheme, and the multi-action
prediction framework all correspond to what runs in production. However, the
shipped model weights are dramatically smaller, the corpus is a tiny domain
slice, the serving infrastructure is omitted, and the training pipeline is not
included.

Use this repository to understand *how* the system works and to experiment with
the architecture. Do not use the ranking outputs to benchmark against, attempt
to reproduce, or compare with production X For You feed quality.
