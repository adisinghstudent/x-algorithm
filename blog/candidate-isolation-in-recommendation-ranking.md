---
title: "Candidate Isolation in Transformer Ranking: How Phoenix Scores Posts Independently"
date: 2026-06-12
slug: candidate-isolation-recommendation-ranking
tags: [machine-learning, recommendation-systems, transformers, phoenix]
summary: >
  How a carefully-crafted attention mask in the Phoenix ranking model ensures
  each post is scored using only user context — never leaked information from
  the other posts it is competing against.
---

# Candidate Isolation in Transformer Ranking

When you open the For You feed on X, hundreds of posts have already been scored
and ordered in milliseconds. What most people don't know is that the ranker
evaluates each of those posts in a way that makes the score for any single post
completely independent of which other posts happen to be in the same batch.
This property — **candidate isolation** — is both a principled design choice and
an engineering requirement. This post explains why it matters, how it is
implemented, and what it means for how the model is deployed.

---

## 1. Why Candidate Isolation Matters

A recommendation ranker answers one question: "Given this user and their history,
how likely are they to engage with this content?" The operative phrase is *this
user and this content*. No other content should factor into that answer.

### The contamination problem

Consider a standard cross-attention or full self-attention setup where every
token in the sequence can attend to every other token. If a viral post is in the
batch alongside an ordinary post, attention from the ordinary post to the viral
one will raise its activation — not because the user is more likely to engage,
but because the model has implicitly learned that posts near high-engagement
content tend to be ranked higher. This is a form of **information leakage**.

The consequences are concrete:

- **Score instability**: The same post gets a different score depending on what
  else is in the request batch. Caches become useless, and A/B experiments
  are confounded.
- **Position bias laundering**: A model that sees the entire candidate list can
  learn ordinal cues from training data where candidates were already sorted by
  prior rankers.
- **Serving complexity**: If scores depend on the full set, you cannot pre-score
  candidates offline or in parallel; every scoring call must include the same
  universe of candidates.

Candidate isolation eliminates all of these problems by construction.

---

## 2. The Sequence Layout

The Phoenix ranker packs three groups of tokens into a single transformer
sequence for each request:

```
[ user_token | history_0 … history_S | candidate_0 … candidate_C ]
  position 0   positions 1 … S         positions S+1 … S+C
```

This is assembled in `PhoenixModel.build_inputs` in `phoenix/recsys_model.py`:

```python
embeddings = jnp.concatenate(
    [user_embeddings, history_embeddings, candidate_embeddings], axis=1
)
padding_mask = jnp.concatenate(
    [user_padding_mask, history_padding_mask, candidate_padding_mask], axis=1
)

candidate_start_offset = user_padding_mask.shape[1] + history_padding_mask.shape[1]
```

`candidate_start_offset` is the boundary that divides "context the model may
share" from "items that must remain isolated." It is passed straight through to
the transformer's `__call__`, which uses it to build the attention mask.

---

## 3. The Attention Mask

The key function is `make_recsys_attn_mask` in `phoenix/grok.py`:

```python
def make_recsys_attn_mask(
    seq_len: int,
    candidate_start_offset: int,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    # Start with causal mask for the full sequence
    causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=dtype))

    # Zero out candidate-to-candidate attention (bottom-right block)
    attn_mask = causal_mask.at[
        :, :, candidate_start_offset:, candidate_start_offset:
    ].set(0)

    # Add back self-attention for candidates (diagonal of the candidate block)
    candidate_indices = jnp.arange(candidate_start_offset, seq_len)
    attn_mask = attn_mask.at[:, :, candidate_indices, candidate_indices].set(1)

    return attn_mask
```

Three operations, three policy decisions:

1. **Start causal** — the lower triangular mask lets every token see itself and
   everything before it. This is the right default for user and history tokens,
   which form a temporal sequence.

2. **Zero the candidate block** — the bottom-right submatrix (candidates ×
   candidates) is set entirely to zero. No candidate can see any other candidate.

3. **Restore the diagonal** — each candidate is allowed to attend to itself.
   This is necessary so the token's own embedding survives the attention
   computation.

The result is applied where `candidate_start_offset` is not `None`:

```python
if candidate_start_offset is not None:
    attn_mask = make_recsys_attn_mask(seq_len, candidate_start_offset, fprop_dtype)
    mask = mask * attn_mask
```

When `candidate_start_offset` is absent, the transformer falls back to a
standard causal mask — the same code path used for the retrieval model's user
tower.

---

## 4. Visualizing the Mask

The full attention pattern for a sequence with 1 user token, S=7 history tokens,
and C=7 candidates looks like this (from `phoenix/README.md`):

```
                    ATTENTION MASK VISUALIZATION

         Keys (what we attend TO)
         ─────────────────────────────────────────────▶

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

    ✓ = Can attend (1)          ✗ = Cannot attend (0)
```

Reading this left-to-right, top-to-bottom:

- The user token attends to itself and all history (full row in its block).
- History tokens form a left-to-right causal chain among themselves.
- Neither the user token nor any history token can look ahead at candidates.
- Every candidate attends to the user and all of history — the full context
  it needs to produce a score.
- Candidates cannot attend to each other: the off-diagonal entries in the
  candidate × candidate block are all zero.
- Each candidate does attend to itself (diagonal = 1) so its own embedding
  is present in the output.

---

## 5. A Worked Example

Suppose the user has watched several sports videos and the ranker receives three
candidates: a sports highlight (A), a news article (B), and a cooking video (C).

In a **standard full-attention ranker**, the query vector for post B includes
information about A and C. If A is from a highly-followed account and C is
trending, those signals bleed into B's representation and inflate its predicted
engagement — even if this user has never engaged with news.

In **Phoenix with candidate isolation**, the forward pass looks like this:

```
Input sequence (T = 1 + S + 3 = S+4):
  [USER] [h₁] [h₂] … [h_S] [A] [B] [C]

After make_recsys_attn_mask(seq_len=S+4, candidate_start_offset=S+1):

  A queries: attend to USER, h₁…h_S, and self (A only)
  B queries: attend to USER, h₁…h_S, and self (B only)
  C queries: attend to USER, h₁…h_S, and self (C only)

  A, B, C do NOT attend to each other.
```

The logits extracted at positions `[S+1, S+2, S+3]` are then:

```python
candidate_embeddings = out_embeddings[:, candidate_start_offset:, :]
logits = jnp.dot(candidate_embeddings, unembeddings)
# logits: [B, 3, num_actions]
```

Each row of `logits` is a function of only user + history + that specific
candidate. Swapping A for a different post leaves B's score completely unchanged.

---

## 6. Contrast with Standard Transformer Ranking

Most transformer-based ranking work (e.g. TF-Ranking, BERT-based re-rankers,
listwise models) passes the full candidate list through a model where every
candidate can see every other candidate. That is intentional for **listwise**
objectives, where the model is explicitly trained to reason about relative order.

Phoenix takes the opposite bet: **pointwise scoring with shared context**. Each
candidate is scored against the same user representation. The model learns
preferences from history, not from the peer group. The reasons:

| Property | Full cross-attention | Phoenix isolation |
|---|---|---|
| Score stability | Varies with batch composition | Identical regardless of batch |
| Cacheability | Cannot pre-score | User+history context cacheable |
| Training/serving consistency | Must match batch sizes | Decoupled |
| Position bias risk | High (can see other candidates) | Eliminated |
| Expressive ranking signal | High (listwise) | Lower per-call, compensated by history |

The trade-off is that the model cannot directly compare candidates within a
single forward pass. That comparison is done downstream — after all scores are
computed — by a simple sort.

---

## 7. Implications for Batch Size and Serving

Because each candidate is isolated, you can think of one Phoenix forward pass
with batch size B and C candidates as B×C independent scoring operations that
happen to share GPU memory and compute via JAX's vectorized ops.

This has several practical consequences:

**Batch size is a throughput knob, not a correctness constraint.** You can
score 10 candidates or 1,000 candidates in a single call and the scores will
be identical to scoring them one at a time. In production, the candidate count
is set to the maximum the hardware can handle before memory pressure kicks in.
From the config:

```python
history_seq_len: int = 128
candidate_seq_len: int = 32
```

The sequence length seen by the transformer is `1 + history_seq_len +
candidate_seq_len = 161`. Attention complexity scales as O(T²), so adding more
candidates is cheap relative to extending history.

**The user+history context can be computed once and reused.** Because the mask
prevents any candidate from leaking into the history positions, the activations
for positions `0 … candidate_start_offset-1` are the same regardless of which
candidates are in the batch. A production system can pre-compute and cache the
user representation, then probe it at inference time with each incoming batch of
candidates.

**Score reproducibility.** A/B experiments and policy audits require that the
same (user, post) pair produces the same score across requests. Candidate
isolation makes that guarantee trivially true.

---

## 8. Code Map

For readers who want to trace the implementation end-to-end:

- `phoenix/grok.py : make_recsys_attn_mask` — builds the [1, 1, T, T] mask
  tensor with the diagonal-only candidate block.
- `phoenix/grok.py : Transformer.__call__` — detects `candidate_start_offset`,
  calls `make_recsys_attn_mask`, multiplies it into the padding mask before
  passing to the decoder stack.
- `phoenix/recsys_model.py : PhoenixModel.build_inputs` — assembles the
  concatenated embedding sequence and computes `candidate_start_offset`.
- `phoenix/recsys_model.py : PhoenixModel.__call__` — calls `build_inputs`,
  passes `candidate_start_offset` to the transformer, slices out
  `out_embeddings[:, candidate_start_offset:, :]` for the unembedding step.
- `phoenix/run_pipeline.py` — end-to-end entry point that runs retrieval then
  ranking from exported checkpoints.

---

## Summary

Candidate isolation in Phoenix is not an optimization — it is a correctness
requirement. The attention mask in `make_recsys_attn_mask` enforces it with
three JAX operations: start causal, zero the candidate block, restore the
diagonal. Every candidate score is then a pure function of user context and that
candidate alone. This makes scores stable across batch compositions, supports
caching the user representation, and eliminates an entire class of ranking
artifacts that arise when candidates can observe each other during scoring.

The cost is that the model cannot do in-pass listwise comparison. Phoenix
compensates by using a rich user history (up to 128 items with engagement
signals, dwell time, product surface, and author) as the ranking signal, letting
the transformer learn preference from past behavior rather than from the peer
group present in any given request.
