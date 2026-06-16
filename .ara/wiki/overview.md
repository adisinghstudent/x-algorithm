# X For You Feed Algorithm — Overview

This wiki documents the open-source X For You Feed recommendation system. The repo contains the core algorithm that retrieves, ranks, and filters posts shown in the For You feed. It combines in-network content (accounts you follow) with out-of-network content discovered through ML-based retrieval, then ranks everything using a Grok-based transformer model.

## Repository Structure

```
candidate-pipeline/   Core Rust pipeline: sources, hydrators, filters, scorers, selectors
grox/                 Python content-understanding service (classifiers, embedders, task engine)
home-mixer/           Rust orchestration layer, query/candidate hydrators, scorers, sources
phoenix/              JAX ranking + retrieval models (Python); runnable end-to-end pipeline
thunder/              Rust in-network post store and Kafka event listener
```

## Top-level Files

- `README.md` — system overview and architecture
- `CODE_OF_CONDUCT.md` — contributor code of conduct
- `LICENSE` — license information

## Key Design Philosophy

- No hand-engineered features. The Grok-based transformer handles all signal extraction from engagement history.
- Two-stage pipeline: retrieval (millions → hundreds) then ranking (hundreds → ordered feed).
- Candidate isolation: post scores are independent of other candidates in the batch.

## Latest Updates (May 15, 2026)

- End-to-end inference pipeline (`phoenix/run_pipeline.py`)
- Pre-trained mini Phoenix model artifacts (~3 GB, via Git LFS)
- Grox content-understanding pipeline
- Ads blending system in `home-mixer/ads/`
- Expanded query and candidate hydrators
- New candidate sources (ads, who-to-follow, Phoenix MoE, topics, prompts)
