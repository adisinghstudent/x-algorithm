# Candidate Isolation in Recommendation Ranking

*Published May 2026 · ara.so/blog*

---

## The Problem Attention Creates

Transformer models learn by attending to every token in a sequence. That's their superpower — rich, context-aware representations — and it's also a landmine when you're using one to score a list of candidates for a recommendation feed.

Here's why. Suppose you have a batch of 32 posts you want to rank for a user. A standard transformer lets every token attend to every other token. That means candidate 17 can "see" candidate 3 during its forward pass. Its score depends not just on the user's history and its own content, but on whatever happens to be sitting next to it in the batch.

The consequence is ordering leakage. Swap two candidates in the batch, and suddenly every other candidate's score changes too. The model no longer behaves like a per-item scorer — it behaves like a joint ranker over the specific set you handed it. That makes the system:

- **Non-deterministic across serving replicas** — different batching strategies produce different scores for the same (user, candidate) pair
- **Hard to cache** — you can't pre-compute a candidate embedding once and reuse it; it shifts depending on batch composition
- **Inconsistent between training and serving** — training batches rarely match production batch composition exactly, creating a subtle but real distributional mismatch

Phoenix, the transformer ranking model inside X's For You feed, eliminates all of this with a technique called **candidate isolation**.

---

## How the Sequence Is Laid Out

Phoenix packs three kinds of tokens into a single transformer sequence:

```
[ user token | history tokens (S) | candidate tokens (C) ]
     pos 0        pos 1 … S           pos S+1 … S+C
```

The `user token` is a single projected embedding of the user's hashed identity. The `history tokens` represent the user's past interactions — each is a projection of post embedding, author embedding, action signal, product surface, and optionally dwell time. The `candidate tokens` are the posts being ranked — each encoded from post embedding, author embedding, product surface, and post age.

In `recsys_model.py`, `build_inputs` assembles this and returns the concatenated embedding, a padding mask, and the critical integer `candidate_start_offset` — the position index where candidates begin:

```python
candidate_start_offset = user_padding_mask.shape[1] + history_padding_mask.shape[1]
```

For the production config (1 user token + 128 history tokens), `candidate_start_offset = 129`. Every token at index 129 and beyond is a candidate.

---

## The Attention Mask That Enforces Isolation

The isolation logic lives in one function in `grok.py`:

```python
def make_recsys_attn_mask(
    seq_len: int,
    candidate_start_offset: int,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    # Step 1: Start with a standard causal (lower-triangular) mask
    causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=dtype))

    # Step 2: Zero out the entire candidate-to-candidate block
    attn_mask = causal_mask.at[
        :, :, candidate_start_offset:, candidate_start_offset:
    ].set(0)

    # Step 3: Re-enable diagonal (self-attention) for each candidate
    candidate_indices = jnp.arange(candidate_start_offset, seq_len)
    attn_mask = attn_mask.at[:, :, candidate_indices, candidate_indices].set(1)

    return attn_mask
```

Three steps. Start causal; carve out the candidate-to-candidate block entirely; put the diagonal back. The resulting mask looks like this (taken directly from the Phoenix README diagram):

```
         Keys (what we attend TO)
         ──────────────────────────────────────────────▶

         │ User │    History (S positions)    │   Candidates (C positions)    │
    ┌────┼──────┼─────────────────────────────┼───────────────────────────────┤
    │    │      │                             │                               │
    │ U  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
    │    │      │                             │                               │
    ├────┼──────┼─────────────────────────────┼───────────────────────────────┤
 Q  │    │      │                             │                               │
 u  │ H  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
 e  │ i  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
 r  │ s  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
 i  │ t  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
 e  │    │      │                             │                               │
 s  ├────┼──────┼─────────────────────────────┼───────────────────────────────┤
    │    │      │                             │  DIAGONAL ONLY (self-attend)  │
 │  │ C  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✓   ✗   ✗   ✗   ✗   ✗   ✗    │
 │  │ a  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✓   ✗   ✗   ✗   ✗   ✗    │
 │  │ n  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✓   ✗   ✗   ✗   ✗    │
 │  │ d  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✓   ✗   ✗   ✗    │
 │  │ i  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✓   ✗   ✗    │
 │  │ d  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✓   ✗    │
 ▼  │ s  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✓    │
    │    │      │                             │                               │
    └────┴──────┴─────────────────────────────┴───────────────────────────────┘

    ✓ = Can attend          ✗ = Cannot attend
```

Each candidate attends to the user token and the full history, but sees nothing about the other candidates in the batch. The only cross-candidate information a candidate receives is zero — exactly as if it were scored in isolation.

---

## Worked Example

Suppose a user has 3 posts in their history and we're scoring 4 candidates. The total sequence length is 8 (1 user + 3 history + 4 candidates), and `candidate_start_offset = 4`.

The 8×8 attention mask that `make_recsys_attn_mask(8, 4)` produces is:

```
pos:  0  1  2  3  4  5  6  7
      U  H  H  H  C0 C1 C2 C3

 0 U  1  0  0  0  0  0  0  0
 1 H  1  1  0  0  0  0  0  0
 2 H  1  1  1  0  0  0  0  0
 3 H  1  1  1  1  0  0  0  0
 4 C0 1  1  1  1  1  0  0  0
 5 C1 1  1  1  1  0  1  0  0
 6 C2 1  1  1  1  0  0  1  0
 7 C3 1  1  1  1  0  0  0  1
```

Candidate 0 (C0) sees positions 0–4 (user, all 3 history, itself). Candidate 3 (C3) sees positions 0–3 and 7 (user, all 3 history, itself). Neither C0 nor C3 sees the other. Shuffle C0 and C3 in the batch — their representations don't change at all.

The steps to construct this:

1. Start with `jnp.tril(ones(8,8))` — a lower-triangular causal mask.
2. Zero the 4×4 block at rows 4–7, columns 4–7.
3. Set the diagonal of that block back to 1 (positions [4,4], [5,5], [6,6], [7,7]).

---

## Contrast with Standard Transformer Ranking

A naive approach would let all candidates attend to each other, using either a full bidirectional mask or a causal mask with no modification. What goes wrong:

**Score instability.** Add a viral post to the candidate set and every other candidate's key/query interactions shift via cross-candidate attention. The scores you compute for a post about hiking depend on whether a breaking-news post happens to be in the same batch.

**Training/serving mismatch.** During training, batches are constructed by sampling — often with hard negatives nearby. During serving, the candidate set comes from a live retrieval pool. The distributions don't match. If candidates are attending to each other, the model has implicitly learned to exploit the training batch structure (e.g., "when I see a hard negative at position C2, it means C3 is probably positive"). That's a form of data leakage that hurts serving quality.

**No factorization.** A joint-attending model cannot be factorized into independent per-candidate scores. You can't pre-compute anything. Every single candidate must flow through the same forward pass together.

Candidate isolation eliminates all three problems.

---

## Implications for Batch Size and Serving

Because candidates are isolated, the Phoenix ranker can process any number of candidates in a single forward pass without cross-contamination — as long as they all fit in the sequence. The `PhoenixModelConfig` sets `candidate_seq_len = 32` in the mini release and up to 64 in the inference scripts, but the constraint is purely about sequence length capacity, not score validity.

This has two concrete serving consequences:

**Flexible batching.** A serving host can bin-pack requests — one user with 64 candidates, another with 12 — into the same batch dimension (B) without worrying that the 12-candidate user "bleeds into" the 64-candidate user. Padding handles the batch dimension; the attention mask handles the candidate dimension.

**Score caching.** Because `score(user, candidate)` is invariant to batch composition, a freshly retrieved candidate can in principle reuse a cached user-context representation (the transformer output up to `candidate_start_offset`). The history tokens are the same regardless of what candidates arrive. A system that caches the key-value state for the user+history prefix can then "extend" it once per candidate with only self-attention — no KV recomputation for the prefix.

In the open-source pipeline, `run_pipeline.py` runs retrieval (returning up to `top_k_retrieval=200` candidates), then passes all candidates through the ranker in a single batch. The isolation guarantee means the top-5 output is identical to what you'd get if you scored each candidate individually.

---

## Where to Read the Code

The attention mask construction lives in `phoenix/grok.py`, function `make_recsys_attn_mask` (lines 39–71). The mask is applied inside the `Transformer.__call__` method (around line 574) when `candidate_start_offset` is provided. The offset itself is computed in `phoenix/recsys_model.py`, `PhoenixModel.build_inputs` (line 624) and threaded through to the transformer call at line 660. Unit tests for the mask's exact shape and invariants are in `phoenix/test_recsys_model.py`.

The key insight the code makes precise: candidate isolation is not a property of the model architecture itself — the underlying Grok transformer is a standard multi-head self-attention stack. It is a property of the mask passed at inference time. One integer (`candidate_start_offset`) and one mask-construction function are all it takes to give a general-purpose transformer the invariants of a per-item scorer while retaining the expressive power of attending to rich user history.

---

*The full Phoenix source code, including the ranker, retrieval model, and end-to-end inference pipeline, is available at [github.com/adisinghstudent/x-algorithm](https://github.com/adisinghstudent/x-algorithm).*
