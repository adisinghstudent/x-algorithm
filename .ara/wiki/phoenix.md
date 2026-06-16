# Component: Phoenix

Phoenix is the recommendation model powering both retrieval and ranking. It is implemented in JAX/Python and uses a Grok-1-derived transformer architecture.

## Source Files (`phoenix/`)

| File | Purpose |
|---|---|
| `grok.py` | Transformer backbone (ported from Grok-1) |
| `recsys_model.py` | Ranking model: transformer with candidate isolation |
| `recsys_retrieval_model.py` | Two-tower retrieval model |
| `runners.py` | Model loading and inference runners |
| `run_pipeline.py` | End-to-end entry point: retrieval → ranking |
| `run_ranker.py` | Standalone ranking runner |
| `run_retrieval.py` | Standalone retrieval runner |
| `test_recsys_model.py` | Unit tests for ranking model |
| `test_recsys_retrieval_model.py` | Unit tests for retrieval model |
| `pyproject.toml` | Python project config (uv) |
| `artifacts/oss-phoenix-artifacts.zip` | Pre-trained model weights (Git LFS, ~3 GB) |

## Architecture

### Stage 1 — Retrieval (Two-Tower)

The retrieval model narrows millions of candidate posts to hundreds using approximate nearest-neighbor search.

- User Tower: transformer over engagement history → normalized user embedding `[B, D]`
- Candidate Tower: pre-computed normalized item embeddings `[N, D]`
- Similarity: top-K dot product retrieval

### Stage 2 — Ranking (Transformer with Candidate Isolation)

The ranking model scores the retrieved candidates in the context of the user's engagement history.

Input sequence: `[user_token] + [history tokens (S)] + [candidate tokens (C)]`

Key constraint: candidates cannot attend to each other. The attention mask allows candidates to attend to the user and history positions, but only to themselves among other candidates (diagonal self-attention only). This makes each candidate's score independent of which other candidates are in the batch.

Output: `[B, num_candidates, num_actions]` — probabilities for each action type (like, repost, reply, click, dwell, video view, …).

### Mini Model Config (released checkpoint)

| Parameter | Value |
|---|---|
| Embedding dimension | 128 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Key size | 32 |
| History sequence length | 127 |
| Candidate sequence length | 64 |
| Vocab size (user/item/author) | 1,000,000 each |
| Hashes per entity | 2 |
| Action types | 19 |

## Running the Pipeline

```shell
cd phoenix
unzip artifacts/oss-phoenix-artifacts.zip -d artifacts/
uv run run_pipeline.py --artifacts_dir artifacts/oss-phoenix-artifacts
```

The included sports corpus has ~537K posts for retrieval demo. Default retrieval depth: 200 candidates.

## Tests

```shell
uv run pytest test_recsys_model.py test_recsys_retrieval_model.py
```
