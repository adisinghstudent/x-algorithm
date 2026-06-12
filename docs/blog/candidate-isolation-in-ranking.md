---
title: "Candidate Isolation in Recommendation Ranking: How Phoenix Scores Posts Without Leaking Information"
slug: candidate-isolation-in-ranking
topic: engineering
published: 2026-06-12
author: X Engineering
---

When you open the For You feed on X, Phoenix — our Grok-based transformer ranker — has already assigned every candidate post an engagement score. The scores decide what you see first. But there is a subtle and important constraint buried in how Phoenix computes those scores: **no candidate ever sees another candidate during scoring.** This design choice, called candidate isolation, is the focus of this post.

We will cover why candidate isolation matters, how the attention mask in `phoenix/recsys_model.py` enforces it, how this differs from a standard transformer ranker, and what it means for batch size and serving latency.

---

## Why Candidate Isolation Matters

Imagine scoring three posts — A, B, and C — for a given user. In a naive transformer setup, post A can attend to posts B and C as it builds its contextual representation. This creates a coupling: the score Phoenix assigns to A depends on which other posts happened to be in the same batch.

That coupling is a problem for three reasons.

**Score inconsistency across batch boundaries.** If you run post A alongside posts B and C in one forward pass, you get score_A(B,C). If you later run post A alongside posts D and E, you get score_A(D,E). The same post receives a different score depending on its batch neighbors. This makes A/B experiments unreliable and makes the ranker's behavior unpredictable in production, where batch composition varies constantly.

**Information leakage during training.** During training, candidates in the same batch often come from the same user session. If candidate A can attend to candidates B and C, it can, in principle, learn to exploit correlations in that co-occurrence — correlations that will not be present at serving time in the same form. This is a subtle form of label leakage that can inflate training metrics while degrading production quality.

**Irreproducibility in scoring pipelines.** Downstream systems — re-rankers, diversity filters, ads blending — expect a deterministic score for a post given a user context. If the score changes because the batch changed, those downstream systems have to reason about a moving target. Candidate isolation gives each score a clean semantic: it is the predicted engagement for this post given this user's history, full stop.

---

## The Sequence Structure

Before looking at the mask, it helps to understand how Phoenix structures its input sequence. For a single user request the model receives a concatenation of three parts:

```
[user_token | history_0 ... history_S | candidate_0 ... candidate_C]
  position 0    positions 1..S           positions S+1..S+C
```

The user token is a single embedding derived from the user's hash-based ID and optional IP address. The history tokens are the user's past engagements (posts liked, replied to, shared), each represented as a fused embedding of the post, its author, the action taken, the product surface, and a dwell-time signal. The candidate tokens are the posts being scored, each represented as a fused embedding of the post, its author, the product surface, and the post's age bucket.

After the transformer runs, Phoenix reads only the candidate positions from the output (`out_embeddings[:, candidate_start_offset:, :]`) and projects them to action logits. The user and history positions are never read from the output — they exist solely to give each candidate a rich contextual representation via attention.

---

## The Attention Mask

The `make_recsys_attn_mask` function in `phoenix/grok.py` produces the mask that enforces candidate isolation. Here is the complete implementation:

```python
def make_recsys_attn_mask(
    seq_len: int,
    candidate_start_offset: int,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    # Start with a full causal (lower-triangular) mask
    causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=dtype))

    # Zero out the entire candidate-to-candidate block (bottom-right)
    attn_mask = causal_mask.at[
        :, :, candidate_start_offset:, candidate_start_offset:
    ].set(0)

    # Restore self-attention for each candidate (diagonal only)
    candidate_indices = jnp.arange(candidate_start_offset, seq_len)
    attn_mask = attn_mask.at[
        :, :, candidate_indices, candidate_indices
    ].set(1)

    return attn_mask
```

The logic is three steps:

1. Start from a standard lower-triangular (causal) mask — every position can attend to itself and all earlier positions.
2. Zero out the entire candidate-to-candidate block. This removes both the diagonal and all earlier-candidate cross-attention within the candidate region.
3. Restore only the diagonal of the candidate block. Each candidate gets back its own self-attention, but nothing else.

The resulting attention pattern for a sequence `[user, h1, h2, c1, c2, c3]` with `candidate_start_offset = 3` is:

```
                 ATTENTION MASK VISUALIZATION

     Keys (what we attend TO)
     ──────────────────────────────────────────────▶

     │ User │    History (S positions)    │   Candidates (C positions)   │
┌────┼──────┼──────────────────────────────┼──────────────────────────────┤
│    │      │                              │                              │
│ U  │  ✓   │  ✗   ✗   ✗   ✗   ✗   ✗   ✗  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗  │
│    │      │                              │                              │
├────┼──────┼──────────────────────────────┼──────────────────────────────┤
│    │      │                              │                              │
│ H  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗  │
│    │      │                              │                              │
├────┼──────┼──────────────────────────────┼──────────────────────────────┤
│    │      │                              │  DIAGONAL ONLY               │
│ C  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✓   ✗   ✗   ✗   ✗   ✗   ✗  │
│    │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✓   ✗   ✗   ✗   ✗   ✗  │
│    │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✓   ✗   ✗   ✗   ✗  │
│    │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✓   ✗   ✗   ✗  │
│    │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✓   ✗   ✗  │
│    │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✓   ✗  │
│    │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✓  │
└────┴──────┴──────────────────────────────┴──────────────────────────────┘

✓ = can attend   ✗ = blocked

Rules:
  User + History: causal attention among themselves
  Candidates → User/History: full attention (all ✓)
  Candidates → Candidates: self only (diagonal ✓, all cross ✗)
```

Note that user and history positions use causal (lower-triangular) attention, not bidirectional. This is because the history sequence reflects chronological engagement order, and the causal mask preserves positional semantics across transformer layers.

### How the Mask Is Applied

In `PhoenixModel.__call__` the mask is not set explicitly in `recsys_model.py`. Instead, `candidate_start_offset` is passed through to the `Transformer` module:

```python
model_output = self.model(
    embeddings,
    padding_mask,
    candidate_start_offset=candidate_start_offset,
    positions=positions,
)
```

Inside `grok.py`'s `Transformer.__call__`, when `candidate_start_offset` is provided, `make_recsys_attn_mask` is called to replace the default causal mask:

```python
if candidate_start_offset is not None:
    seq_len = embeddings.shape[1]
    attn_mask = make_recsys_attn_mask(seq_len, candidate_start_offset, fprop_dtype)
```

This keeps the masking logic in one place and makes it easy to verify in tests.

---

## A Worked Example

Suppose a user has a history of two posts and we are scoring three candidates. The sequence looks like:

```
Position:   0       1       2       3       4       5
Token:    [user]  [h1]    [h2]    [c1]    [c2]    [c3]
```

`candidate_start_offset = 3` (one user token + two history tokens).

Step 1 — start from a causal mask:

```
     0  1  2  3  4  5
0  [ 1  0  0  0  0  0 ]   user
1  [ 1  1  0  0  0  0 ]   h1
2  [ 1  1  1  0  0  0 ]   h2
3  [ 1  1  1  1  0  0 ]   c1 (causal would let c1 see itself)
4  [ 1  1  1  1  1  0 ]   c2 (causal would let c2 see c1)
5  [ 1  1  1  1  1  1 ]   c3 (causal would let c3 see c1, c2)
```

Step 2 — zero out the candidate-to-candidate block (rows 3–5, columns 3–5):

```
     0  1  2  3  4  5
3  [ 1  1  1  0  0  0 ]   c1
4  [ 1  1  1  0  0  0 ]   c2
5  [ 1  1  1  0  0  0 ]   c3
```

Step 3 — restore the diagonal (self-attention):

```
     0  1  2  3  4  5
3  [ 1  1  1  1  0  0 ]   c1: user + h1 + h2 + self
4  [ 1  1  1  0  1  0 ]   c2: user + h1 + h2 + self
5  [ 1  1  1  0  0  1 ]   c3: user + h1 + h2 + self
```

Each candidate's output embedding is computed from the same user and history context, plus its own embedding, with zero information from the other candidates. Swap c1 with any other post and c2's score does not change.

This matches the test `test_full_mask_structure` in `phoenix/test_recsys_model.py`, which asserts exactly this `6×6` pattern:

```python
expected = np.array(
    [
        [1, 0, 0, 0, 0, 0],  # user
        [1, 1, 0, 0, 0, 0],  # h1
        [1, 1, 1, 0, 0, 0],  # h2
        [1, 1, 1, 1, 0, 0],  # c1: user+history + self
        [1, 1, 1, 0, 1, 0],  # c2: user+history + self
        [1, 1, 1, 0, 0, 1],  # c3: user+history + self
    ],
    dtype=np.float32,
)
```

---

## Contrast: Standard Transformer Ranking

In a standard "listwise" transformer ranker, all items in the batch attend to one another. The model learns to compare candidates directly: it can encode the signal "there is already a sports post in this batch, so another sports post gets penalized." This is expressive — listwise models capture inter-item interactions that pointwise models miss.

The tradeoff is the batch-composition dependency described above. Listwise models are appropriate when:

- Candidates are drawn from a fixed, known set (e.g. a fixed search result page).
- The ranking is deterministic given that set.
- Re-ranking a different set is a separate inference call.

Phoenix does not operate in that regime. The For You feed is assembled dynamically — Thunder provides in-network posts, Phoenix retrieval provides out-of-network posts, and the two streams are merged before scoring. The merge ratio changes continuously. Requiring score determinism across arbitrary candidate sets rules out listwise attention.

The right comparison is the "pointwise" ranker pattern, where each candidate is scored by a separate forward pass over `[user + history + candidate]`. Candidate isolation is equivalent to pointwise scoring, but it is dramatically more efficient: all candidates share a single forward pass over the user and history tokens, and the attending-to-user-and-history computation is amortized across the entire candidate batch.

```
Standard pointwise ranker (3 candidates):
  Pass 1: [user + history + c1] → score_c1
  Pass 2: [user + history + c2] → score_c2
  Pass 3: [user + history + c3] → score_c3
  Cost: 3 × T(S+1) attention operations, where S = history length

Phoenix candidate isolation (3 candidates):
  Pass 1: [user + history + c1 + c2 + c3] → score_c1, score_c2, score_c3
  Cost: 1 × T(S+C) attention operations
  
  For S=128 and C=32: 3 × T(129) vs T(160) — roughly 2.4× fewer operations.
```

The gain grows as the candidate count grows. With 64 candidates and a history of 128, pointwise requires 64 × T(129) ≈ 8256 token-pair computations per layer; Phoenix requires T(192) = 192² / 2 ≈ 18432 — which sounds like more, but the attention is computed on a GPU/TPU where the batched form runs in far fewer kernel invocations. In practice, serving a single candidate in a batched Phoenix call costs a fraction of a standalone pointwise call.

---

## Implications for Batch Size and Serving

### Batch Size

`PhoenixModelConfig.candidate_seq_len` (default 32 in the mini config, 64 in production) sets the number of candidates scored per forward pass. Because candidates are isolated, you can pad the candidate dimension to any size up to the config limit without affecting scores. This means:

- You can serve requests with variable candidate counts by padding to a fixed candidate length and ignoring padded-position outputs.
- Padding does not corrupt scores — masked padding positions in the `padding_mask` field ensure padded candidates do not leak information into history or user tokens.
- The cost of adding one more candidate to a batch is a single row in the bottom-right self-attention block, not an additional forward pass.

### Serving Latency

The main latency knob is how many candidates you send per request. Because candidates share the history transformer computation, adding candidates is cheap up to the point where GPU occupancy saturates. In practice this means Phoenix can score its full retrieval budget (typically 100–200 candidates) in a single batched call, without any parallel infrastructure to dispatch individual pointwise scoring requests.

The serving infrastructure therefore looks like:

```
Home Mixer → [merge Thunder + Phoenix retrieval candidates]
           → single Phoenix scoring call (all candidates in one batch)
           → read output logits at candidate positions
           → weighted score → sort → select top K
```

There is no fanout, no async per-candidate dispatch, no aggregation step. One call, one result, deterministic scores.

### A Note on Right-Anchored RoPE

Phoenix also supports `right_anchored_rope` positional embeddings. In standard RoPE, position `i` in the history sequence carries positional information relative to position 0 (the user token). If the history is padded on the left (shorter sequences appear at the end), the absolute positions differ between requests with different history lengths. Right-anchored RoPE re-assigns positions so that the last real history token is always at position `S`, regardless of how much padding precedes it. This interacts cleanly with candidate isolation: the candidate positions are all assigned the same RoPE position (`history_end`), so the model is exposed to no positional signal that would differentiate one candidate from another based on its order in the input array. The `test_candidates_share_position` test in `test_recsys_model.py` verifies this explicitly.

---

## Code Reference Summary

| Component | File | What it does |
|-----------|------|--------------|
| `make_recsys_attn_mask` | `phoenix/grok.py:39` | Builds the `[1,1,T,T]` isolation mask |
| `Transformer.__call__` | `phoenix/grok.py:547` | Applies the mask when `candidate_start_offset` is set |
| `PhoenixModel.build_inputs` | `phoenix/recsys_model.py` | Concatenates `[user, history, candidates]` and returns `candidate_start_offset` |
| `PhoenixModel.__call__` | `phoenix/recsys_model.py` | Passes `candidate_start_offset` to the transformer; reads only candidate outputs |
| `TestMakeRecsysAttnMask` | `phoenix/test_recsys_model.py` | Full test suite for the mask structure |

---

## Conclusion

Candidate isolation is a one-function change — `make_recsys_attn_mask` is 12 lines — but its implications run through the entire system. It makes Phoenix scores deterministic and batch-composition-independent, eliminates training leakage, simplifies serving infrastructure, and preserves the computational efficiency of scoring all candidates in a single forward pass. The cost is giving up listwise inter-candidate attention, a tradeoff that is correct for a feed that scores candidates drawn dynamically from two different retrieval sources.

The design illustrates a broader principle: attention masks are not just for autoregressive decoding. In recommendation systems, they are a first-class tool for expressing what information each token is permitted to consume, and getting that right at the architecture level removes an entire class of correctness and reproducibility bugs.
