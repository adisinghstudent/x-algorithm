# X For You Feed Algorithm — Pipeline Benchmark

**Device:** TFRT_CPU_0
**Warmup runs:** 2   **Bench runs:** 5
**Model preset:** emb_size=64, layers=1, heads=2, key_size=32

## Stage 1 — Candidate Retrieval Speed

| Corpus / Candidates | Mean (ms) | Std (ms) | RSS (MB) | Notes |
|---------------------|----------:|---------:|---------:|-------|
| 1,000 | 3.105 | 0.226 | 552.1 | top_k=200 |
| 10,000 | 3.646 | 0.256 | 562.6 | top_k=200 |
| 100,000 | 6.870 | 0.290 | 640.2 | top_k=200 |

## Stage 2 — Grok (Phoenix) Inference Latency

| Corpus / Candidates | Mean (ms) | Std (ms) | RSS (MB) | Notes |
|---------------------|----------:|---------:|---------:|-------|
| 32 | 4.784 | 0.175 | 649.8 | candidates=32 |

## Stage 3 — Thunder Re-ranking Latency

| Corpus / Candidates | Mean (ms) | Std (ms) | RSS (MB) | Notes |
|---------------------|----------:|---------:|---------:|-------|
| 1,000 | 0.008 | 0.002 | 649.9 | recency_sort |
| 5,000 | 0.088 | 0.009 | 649.9 | recency_sort |
| 10,000 | 0.221 | 0.017 | 649.9 | recency_sort |

## Stage 4 — End-to-End Pipeline Latency

| Corpus / Candidates | Mean (ms) | Std (ms) | RSS (MB) | Notes |
|---------------------|----------:|---------:|---------:|-------|
| 1,000 | 7.864 | 0.311 | 650.0 | retrieval+ranking+thunder top_k=200 |
| 10,000 | 13.840 | 2.051 | 650.2 | retrieval+ranking+thunder top_k=200 |
| 100,000 | 12.390 | 0.150 | 650.4 | retrieval+ranking+thunder top_k=200 |

## Bottleneck Analysis

At the largest corpus (10,000 candidates), end-to-end latency is **13.8 ms**.

Retrieval dominates at large corpus sizes (6.9 ms for 100,000 corpus), while Grok ranking is **4.8 ms** and largely constant (it scores a fixed-size candidate window, not the full corpus).

Thunder re-ranking (recency sort) contributes < 0.22 ms even at 10,000 candidates — negligible overhead.

### Optimization priorities

1. **ANN indexing for retrieval** — replace the brute-force `matmul + top_k` with an approximate nearest-neighbor index (FAISS, ScaNN) to bring 100K-corpus retrieval from O(N·D) to O(log N·D).
2. **Retrieval batching / sharding** — partition the corpus across devices or workers and merge top-K results to reduce per-device memory pressure.
3. **Grok ranking throughput** — current latency is acceptable for online serving; priority shifts to increasing batch size (bs_per_device > 0.125) for offline re-ranking.
4. **Thunder (Thunder service)** — recency sort is O(N log N) and sub-millisecond at all tested sizes; no optimization needed at current scale.

