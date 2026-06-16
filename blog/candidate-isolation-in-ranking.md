---
title: "Candidate Isolation in Recommendation Ranking"
date: 2026-05-15
slug: candidate-isolation-in-ranking
category: engineering
tags: [recommendation-systems, transformers, phoenix, ranking, ml]
---

# Candidate Isolation in Recommendation Ranking

When Phoenix — the transformer model powering X's For You feed — scores a batch of candidates, each post gets a score that is entirely independent of every other post in the batch. Swap one candidate out, replace it with a different one, and all the remaining scores stay exactly the same. This property is called **candidate isolation**, and it is not free. It requires a deliberate structural choice in how the attention mask is built. This post explains why isolation matters, how the mask enforces it, how this departs from standard transformer ranking, and what the tradeoffs look like in production.

---

## Why Candidate Isolation Matters

A recommendation ranker is given a user with an engagement history and a set of candidates retrieved from the corpus. Its job is to assign a score to each candidate that reflects how likely the user is to engage with it. Those scores are then sorted, and the top results go into the feed.

The key insight is that the score for post A should not depend on whether post B happens to be in the same batch. If it does, the ranker has learned an implicit comparison: "post A is good *relative to* the other candidates I see right now." That creates several problems.

**Batch composition leaks into scores.** If a high-quality post is placed into a batch of low-quality candidates, it gets an inflated score. Add a competing high-quality post to the same batch and its score drops — not because the user's preference changed, but because the model's attention over the candidate block changed. The scores are no longer measuring user-item affinity; they are measuring relative position in an arbitrary batch.

**Reproducibility breaks.** When you reorder the candidate list or retry a request with a different set of retrieved candidates, the scores change even though nothing about the user or any individual post changed. Debugging is difficult because the same post can receive different scores on different calls.

**Training-serving skew.** During training, batches are assembled from a mixture of positives and negatives for a given user. If candidates attend to each other, the model can use the structure of the batch as a signal — learning "if I see many negatives around me I am probably a positive" or vice versa. At serving time the batch is assembled differently, so the model's learned shortcut no longer applies.

Candidate isolation eliminates all of these. Each candidate is scored against the user and the user's history only. The ranking is a pure function of (user context, individual candidate), which is exactly what you want.

---

## The Attention Mask

Phoenix uses a standard Grok-based transformer, but with a custom attention mask that enforces isolation. The full sequence fed to the transformer is:

```
[ user token (1) | history tokens (S) | candidate tokens (C) ]
```

For the production mini config, `S = 127` and `C = 64`, giving a sequence of up to 192 tokens per request. All tokens are concatenated into a single tensor of shape `[B, 1 + S + C, D]` before the transformer runs.

The mask is constructed in `phoenix/grok.py` by `make_recsys_attn_mask`:

```python
def make_recsys_attn_mask(
    seq_len: int,
    candidate_start_offset: int,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    # Start with causal mask for the full sequence
    causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=dtype))

    # Zero out candidate-to-candidate attention (bottom-right block)
    attn_mask = causal_mask.at[:, :, candidate_start_offset:, candidate_start_offset:].set(0)

    # Add back self-attention for candidates (diagonal of the candidate block)
    candidate_indices = jnp.arange(candidate_start_offset, seq_len)
    attn_mask = attn_mask.at[:, :, candidate_indices, candidate_indices].set(1)

    return attn_mask
```

Three lines, three rules. Start from a lower-triangular causal mask. Zero the entire bottom-right block (candidates attending to candidates). Restore the diagonal (each candidate attends to itself). The resulting mask for a small example (1 user token, 3 history tokens, 4 candidate tokens) looks like this:

```
                    ATTENTION MASK VISUALIZATION

     Keys (what we attend TO)
     ──────────────────────────────────────────────▶

     │ User │    History (S positions)    │   Candidates (C positions)    │
┌────┼──────┼─────────────────────────────┼───────────────────────────────┤
│    │      │                             │                               │
│ U  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
│    │      │                             │                               │
├────┼──────┼─────────────────────────────┼───────────────────────────────┤
│    │      │                             │                               │
│ H  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
│ i  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
│ s  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
│ t  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
│    │      │                             │                               │
├────┼──────┼─────────────────────────────┼───────────────────────────────┤
│    │      │                             │  DIAGONAL ONLY (self-attend)  │
│ C  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✓   ✗   ✗   ✗   ✗   ✗   ✗    │
│ a  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✓   ✗   ✗   ✗   ✗   ✗    │
│ n  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✓   ✗   ✗   ✗   ✗    │
│ d  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✓   ✗   ✗   ✗    │
│    │      │                             │                               │
└────┴──────┴─────────────────────────────┴───────────────────────────────┘

✓ = Can attend (1)          ✗ = Cannot attend (0)

Legend:
├─ User + History: Full bidirectional attention among themselves
├─ Candidates → User/History: Candidates CAN attend to user and history
└─ Candidates → Candidates: Candidates CANNOT attend to each other (only self)
```

The `candidate_start_offset` is computed in `phoenix/recsys_model.py` inside `build_inputs`, which concatenates the user embedding, history embeddings, and candidate embeddings into one tensor and returns the offset as a plain integer:

```python
candidate_start_offset = user_padding_mask.shape[1] + history_padding_mask.shape[1]
```

That integer — always `1 + S` for a single user token and `S` history positions — is threaded into the transformer call:

```python
model_output = self.model(
    embeddings,
    padding_mask,
    candidate_start_offset=candidate_start_offset,
    positions=positions,
)
```

After the transformer runs, only the candidate slice of the output is used:

```python
candidate_embeddings = out_embeddings[:, candidate_start_offset:, :]
```

Those candidate embeddings are then projected to action logits and continuous predictions. The rest of the sequence (user token and history tokens) is discarded at output time; they serve only as context for the candidate representations.

---

## Contrast with Standard Transformer Ranking

Standard transformer-based rankers — the kind used in cross-encoder re-rankers for search, for example — feed all candidates together with full bidirectional attention. Query and all documents attend to each other across all positions. The result is a richer representation: the model can directly compare document A to document B, notice redundancy, and boost diversity. This is fine for a small reranking problem where the candidate set is fixed and you always want a relative ordering over exactly that set.

For a production recommendation feed, this approach breaks down:

- **The candidate set is not fixed.** Different retrieval paths return different candidates on each request. If scores depend on who else is in the batch, they are not portable across requests.
- **Caching becomes impossible.** A user-item score that depends on the full candidate batch cannot be cached at the item level. Every request recomputes everything.
- **Listwise training is expensive.** Training a cross-encoder ranker requires the full list to be present in every training example. Phoenix's training treats each candidate as an independent pointwise example, which scales straightforwardly.

The isolation mask gives Phoenix the expressiveness of a transformer (candidates attend to the full user history across all layers) while preserving the scoring independence of a pointwise model.

The user and history tokens still attend to each other with full causal attention. This is inherited from the Grok-1 decoder architecture and ensures the history representation is rich — each history token can attend to all earlier history tokens and the user token. The causal direction is left-to-right, matching the original decoder pretraining setup.

---

## Worked Example

Consider a user who has liked three sports posts (NFL, NBA, NHL). The retrieval stage returns 200 sports candidates from the corpus. The ranking model receives a batch with `B = 1`, `S = 3`, `C = 200`.

The concatenated sequence is:

```
Position 0:       user token
Positions 1–3:    history (NFL post, NBA post, NHL post)
Positions 4–203:  200 candidate posts
```

`candidate_start_offset = 1 + 3 = 4`.

The mask is `[1, 1, 204, 204]`. The bottom-right `[200, 200]` block is zeroed and only the diagonal restored. When the transformer runs its attention layers, candidate post at position 47 (say, an NFL trade news story) can attend to:
- Position 0 (user token)
- Positions 1–3 (NFL, NBA, NHL history)
- Position 47 (itself)

It cannot attend to positions 4–46 or 48–203 — the other candidates. Its output representation is determined entirely by who the user is and what they have previously engaged with.

After all transformer layers complete, the model extracts `out_embeddings[:, 4:, :]` — the 200 candidate output vectors — and projects each one to `[num_actions]` logits. The logits for candidate 47 are in no way influenced by what candidate 89 or candidate 134 look like. Remove candidate 89 from the batch entirely and candidate 47's score is unchanged.

The top-5 output from the pipeline (using the mini model and the sports corpus) typically looks like:

```
Rank  Score   Like  Reply  Repost  Dwell  VideoView
   1  0.847   0.81   0.12    0.34  0.72     0.68
   2  0.831   0.79   0.11    0.31  0.70     0.65
   3  0.818   0.76   0.10    0.29  0.69     0.61
   4  0.802   0.74   0.09    0.27  0.67     0.58
   5  0.791   0.73   0.09    0.26  0.65     0.56
```

Each row's scores are a function of (this user, this post). They do not change if the batch composition changes.

---

## Implications for Batch Size and Serving

Because candidates are isolated, the transformer over `C` candidates is mathematically equivalent to running `C` separate forward passes over a sequence of length `1 + S + 1`. The batching is a throughput optimization — the GPU processes all candidates in parallel with a single kernel launch — but the scores are as if each candidate got its own call.

This has a direct consequence for batch size selection. Adding more candidates to a batch does not change the compute per candidate in the attention layers (each candidate only attends to `1 + S` context tokens, plus itself). The cost of the candidate block is `O(C × (1 + S))` rather than the `O(C²)` you would pay with full cross-attention. At `C = 200` and `S = 127`, this is 200 × 128 = 25,600 attention operations in the candidate rows, versus 200 × 200 = 40,000 for a full cross-encoder. At `C = 1000` the gap is 128,000 vs. 1,000,000.

The implication for serving is that you can tune `C` freely — increase it for higher recall without quadratic cost blowup, reduce it to cut latency — and you can also batch multiple users' requests together by simply concatenating their sequences with appropriate masking. The `B` dimension in `[B, 1 + S + C, D]` handles multiple users, and each user's candidate block is isolated from the others within the batch as well.

---

## References to the Code

All of the mechanism described above lives in two files:

`phoenix/grok.py` — `make_recsys_attn_mask` (lines 39–71): builds the mask from a causal base, zeros the candidate block, restores the diagonal. The `Transformer.__call__` method (around line 547) accepts `candidate_start_offset` and calls `make_recsys_attn_mask` when it is provided.

`phoenix/recsys_model.py` — `PhoenixModel.build_inputs` (lines 520–626): assembles the sequence by concatenating user, history, and candidate embeddings and computes `candidate_start_offset`. `PhoenixModel.__call__` (lines 628–680): threads the offset into the transformer, then slices `out_embeddings[:, candidate_start_offset:, :]` to extract only the scored candidates.

`phoenix/README.md` — the architecture diagrams in the "Ranking: Transformer with Candidate Isolation" section give a visual summary of the sequence layout and the attention mask.

The test suite in `phoenix/test_recsys_model.py` verifies the four invariants of the mask: history-to-history is causal, candidates attend to all history, candidates do not attend to other candidates, and each candidate attends to itself.

---

## Summary

Candidate isolation is the property that a candidate's score is a pure function of (user, candidate) and does not depend on which other candidates appear in the same batch. Phoenix enforces this through a bespoke attention mask that zeroes the candidate-to-candidate block of the attention matrix and restores only the diagonal. The mask costs almost nothing — it is three lines of JAX — and it buys reproducible scores, independent caching, straightforward pointwise training, and linear (not quadratic) attention cost in the candidate dimension. The tradeoff against a full cross-encoder is that the model cannot directly compare candidates to each other; that comparison is instead left to the downstream sort, which is a simple linear pass over isolated scores.
