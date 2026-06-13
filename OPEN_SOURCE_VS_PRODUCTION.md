# Open-Source vs. Production: Honest Gaps

This document compares what is in this repository with what runs in production on X. The goal is to set accurate expectations. The open-source release is a genuine, working recommendation system — but it is not a replica of the production system. The gaps below are real and matter if you are trying to benchmark or reproduce production behavior.

---

## 1. Model Size

The released Phoenix checkpoint is explicitly a **mini model**. The production system uses a substantially larger transformer.

| Dimension | This release | Production |
|-----------|-------------|-----------|
| Embedding size | 128 | Not disclosed; significantly larger |
| Transformer layers | 4 | Not disclosed; significantly more |
| Attention heads | 4 (Q) / 2 (KV) | Not disclosed |
| History sequence length | 127 tokens | Longer |
| Candidate sequence length | 64 tokens | Longer |
| Approximate checkpoint size | ~6 MB (model params only) | Orders of magnitude larger |
| Total artifact archive | ~3 GB (dominated by embedding tables, 1M vocab × 2 stages) | Not applicable |

The architecture itself — RMSNorm, RoPE positional embeddings, grouped-query attention, SwiGLU feed-forward blocks, bfloat16 forward pass, ported from Grok-1 — is representative of what production uses. The difference is scale, not structure.

Note: the top-level README mentions "256-dim embeddings, 4 attention heads, 2 transformer layers" in its update notes. The authoritative spec is in `phoenix/README.md` and the default arguments in `phoenix/run_retrieval.py`: 128-dim embeddings, 4 layers, grouped-query attention with 4 query heads / 2 key-value heads.

---

## 2. Corpus Size

The retrieval corpus included in this release is a narrow demo slice:

- **This release**: ~537,000 sports-related post IDs, sampled from a single 6-hour window and filtered to the "Sports" topic. Retrieved via FAISS over pre-computed 128-dim two-tower embeddings.
- **Production**: A global corpus of millions of live posts, continuously indexed, covering all topics and languages, refreshed in near real-time.

The 537K corpus is intentionally small enough to run locally. Retrieval against it behaves correctly, but recall quality is not comparable to production because the candidate pool is orders of magnitude smaller and is not topic-diverse. The default retrieval depth is top-200 candidates from that pool, adjustable with `--top_k_retrieval`.

---

## 3. Component Availability

Every major component has a corresponding directory in this repository, but the fidelity varies.

**Phoenix (ranking and retrieval)** — High fidelity structurally, limited by model scale. The full JAX two-tower retrieval model and Grok-based ranking transformer are present and runnable. What is not included: training code, RLHF/policy-level tuning, continuous training infrastructure, or the real-time data pipelines that feed production training.

**Thunder (in-network retrieval)** — Functionally complete Rust implementation. In-memory post store with configurable retention, Kafka consumer for tweet create/delete events, following-list hydration via strato client. The sub-millisecond lookup claim in the README is credible for local use; production Thunder operates across a distributed cluster with sharding that is not represented here.

**Home Mixer (feed assembly)** — Present with the full pipeline wiring: candidate sources, hydrators, filters, scorers, selectors, and side effects. However, most of the external service calls (Redis, Kafka, Strato, experiment frameworks) point to interfaces that will fail without the corresponding infrastructure. Running the home mixer end-to-end requires standing up or mocking those dependencies.

**Candidate Pipeline** — The orchestration framework is complete. All traits (`CandidatePipeline`, `Source`, `Hydrator`, `Filter`, `Scorer`, `Selector`, `SideEffect`, `QueryHydrator`) are defined and used by home-mixer. This layer is not a simplification.

**Grox (content understanding)** — Present as of the May 2026 release. Includes spam classifiers, safety/PTOS classifiers, multimodal post embedders (v2 and v5), ASR processing, and a task execution engine. Model weights for the Grox classifiers and embedders are **not included** — only the inference code. Running Grox requires providing your own trained weights or connecting to the internal model service.

**What is absent entirely**:
- Model training code for any component
- SimClusters or other graph-based community detection
- Cr-mixer or other historical candidate sources from earlier Twitter-era releases
- Serving infrastructure configuration (Kubernetes manifests, capacity planning, rate limiting)
- A/B experimentation framework internals
- Author reputation or trust signals beyond what is visible in scored post metadata

---

## 4. Performance Differences

### Latency

The candidate pipeline source code instruments latency expectations via stats macros:

- Full pipeline execution: 500 ms – 2,500 ms range
- Hydration: 50 ms – 500 ms
- Filtering and selection: 0 ms – 50 ms each

Thunder explicitly achieves sub-millisecond in-network lookups in the local in-memory configuration.

Production X runs the full For You pipeline at scale with strict tail-latency budgets. Specific p50/p95/p99 SLAs are not disclosed anywhere in this repository. The open-source pipeline has no latency optimization for distributed execution — there is no request batching across users, no pre-computed speculative ranking, and no cache warming.

### Ranking Accuracy

The mini Phoenix model is trained on the same type of real-time engagement data as production (clicks, likes, replies, shares, follows, profile visits), using the same 19 action types. The ranking transformer architecture is structurally equivalent. However:

- The smaller embedding dimension reduces the model's capacity to memorize rare users and items.
- The shorter history sequence (127 vs. production) limits how much engagement context the model can condition on.
- The frozen checkpoint means the model does not adapt to content drift. Production Phoenix is trained continuously.
- The demo corpus (537K sports posts) creates a retrieval recall ceiling that is not representative of a production-scale diverse feed.

In practice, the open-source pipeline will produce a coherent ranked list from the sports corpus. It will not reproduce the personalization quality of the live For You feed.

---

## 5. Simplifications Made for Clarity

Several explicit design choices were made to make this release runnable and understandable:

**Single-file entry point**: `phoenix/run_pipeline.py` replaces separate retrieval and ranking scripts with one end-to-end runner. Production uses separate services with independent scaling and deployment.

**No training code**: All models are released as frozen checkpoints. This keeps the repository focused on inference and avoids releasing proprietary training infrastructure.

**Static demo corpus**: The sports corpus is a bounded, downloadable file. Production indexing is a continuous streaming process against a live global corpus.

**No external service dependencies for the Phoenix path**: `run_pipeline.py` runs purely from local files — no database, no RPC calls, no auth. The home-mixer path does have external service interfaces but they can be mocked.

**Transformer architecture ported from Grok-1**: The backbone is the publicly available Grok-1 code, adapted with custom input embeddings and attention masking for candidate isolation. The production system uses the same architectural lineage but may include further modifications not reflected in the Grok-1 public release.

**The "no hand-engineered features" claim**: The repository states that hand-engineered features and most heuristics have been eliminated. This applies to the Phoenix scoring stage. Home-mixer still applies explicit filters (content type, language, safety labels, author block/mute lists, duplication) and the blending selector applies deterministic rules for ad injection and feed structure. These are not ML predictions; they are rule-based operations that sit around the ML core.

---

## Summary

This release is a genuine, complete, and runnable recommendation system that shares its architecture and trained weights with production. It is not a toy. The honest limitations are: the model is smaller by a meaningful margin, the corpus is a narrow demo slice, no training code is included, Grox model weights are absent, and the home-mixer requires significant infrastructure to run end-to-end outside a development mock. If you are studying the algorithm design, the pipeline architecture, or the transformer approach to recommendation, this codebase is accurate. If you are benchmarking against production quality metrics, expect a significant gap.
