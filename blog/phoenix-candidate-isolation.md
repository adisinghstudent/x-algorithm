---
title: "How Phoenix Ranks Without Looking Sideways: Candidate Isolation in Transformer-Based Recommendation"
date: 2026-06-08
slug: phoenix-candidate-isolation
category: engineering
tags: [recommendation-systems, transformer, ranking, machine-learning]
author: X Algorithm Team
summary: >
  Phoenix uses a custom attention mask to score each candidate post completely
  independently of the others in the same batch. This post explains why that
  matters, how the mask is built, and what it means for production serving.
---

Recommendation ranking sits at the end of a long retrieval funnel. By the time
Phoenix sees a request the field is already narrow — Thunder has pulled in-network
posts and Phoenix retrieval has pulled out-of-network posts using a two-tower
nearest-neighbor search — but there are still hundreds of candidates to order.
The ranking model assigns each candidate an engagement score, and the feed is
assembled from those scores.

The naive way to do this is to feed every candidate through the transformer at
the same time and let them all attend to each other. Phoenix does not do that.
Every candidate is scored as if it were the only one present. This property is
called **candidate isolation**, and it is enforced by a single function in
`phoenix/grok.py` called `make_recsys_attn_mask`.

---

## Why Candidate Isolation Matters

Imagine a batch of three candidate posts: a news article, a sports highlight, and
a meme. In a standard cross-attention ranking setup the model can, and will, learn
to compare candidates against each other. The news article's score becomes a
function not just of the user context but also of which other posts happen to be
present in the same batch.

That is a problem for at least four reasons:

**1. Score non-determinism.** If candidate A's score depends on which other
candidates are in the batch, then the same (user, post) pair produces different
scores depending on what else was retrieved. Tests become order-sensitive,
deterministic offline evaluation becomes impossible, and A/B experiments carry
composition confounders.

**2. Training-serving skew.** During training candidates are drawn randomly per
batch. During serving the composition of a request comes from a live retrieval
pipeline with its own biases (recency, topic clusters, in-network density). A
model that learned inter-candidate relationships in training will behave
differently when those relationships shift in production.

**3. No separate scoring guarantee.** If you want to score a single new candidate
against a user context — for example to fill a single vacant feed slot or to run
a quick A/B shadow score — you cannot do it without rebuilding the entire
candidate set. Isolation removes this dependency entirely.

**4. Simplicity of the score contract.** With isolation the model's promise is
simple: "given this user and this history, here is how much this candidate is
worth." That contract is easier to reason about, cache, and audit than one that
involves a dynamic reference set.

---

## The Sequence Layout

Before explaining the mask it helps to understand how Phoenix builds its input
sequence. `PhoenixModel.build_inputs` in `phoenix/recsys_model.py` constructs a
single flat sequence by concatenating three blocks:

```
[  User token  |  History tokens (S positions)  |  Candidate tokens (C positions)  ]
 position 0         positions 1 … S                positions S+1 … S+C
```

The **user token** is a single embedding derived from hashed user identifiers
(and optionally an IP embedding). The **history tokens** encode the user's
recent engagement sequence: for each historical post the model concatenates the
post embedding, author embedding, action embedding, product-surface embedding,
and a dwell-time projection, then projects the whole thing down to the model
dimension `D`. The **candidate tokens** are built the same way minus the
action-history component, plus a post-age bucket embedding.

All three blocks are concatenated on the sequence axis and passed to the
transformer as a single sequence of length `1 + S + C`. The variable
`candidate_start_offset` marks where the candidate block begins:

```python
# phoenix/recsys_model.py  build_inputs()
candidate_start_offset = user_padding_mask.shape[1] + history_padding_mask.shape[1]
```

---

## The Attention Mask

Standard transformer attention is either fully causal (each token can attend only
to earlier tokens) or fully bidirectional (every token can attend to every other
token). Neither is right for this use case. Phoenix needs something in between.

The mask is built by `make_recsys_attn_mask` in `phoenix/grok.py`:

```python
def make_recsys_attn_mask(
    seq_len: int,
    candidate_start_offset: int,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    # Start with a standard lower-triangular causal mask
    causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=dtype))

    # Zero out the entire candidate-to-candidate block
    attn_mask = causal_mask.at[
        :, :, candidate_start_offset:, candidate_start_offset:
    ].set(0)

    # Restore the diagonal so each candidate can attend to itself
    candidate_indices = jnp.arange(candidate_start_offset, seq_len)
    attn_mask = attn_mask.at[
        :, :, candidate_indices, candidate_indices
    ].set(1)

    return attn_mask
```

The three steps correspond to three distinct regions of the attention matrix:

**Step 1 — start causal.** The lower-triangular mask gives every position access
to itself and all earlier positions. Without modification this is a standard
autoregressive mask.

**Step 2 — zero the candidate block.** The square sub-matrix at rows
`candidate_start_offset:` and columns `candidate_start_offset:` is set to 0.
This prevents any candidate from attending to any other candidate, including
candidates that appear earlier in the sequence.

**Step 3 — restore the diagonal.** The diagonal of that same block is set back
to 1. Without this step candidates would not even be able to attend to themselves,
which would make their output embeddings dependent only on the projection layer
and not on the transformer — effectively breaking the ranking head entirely.

The resulting mask, visualized for `S = 7` history positions and `C = 7`
candidate positions, matches the diagram from `phoenix/README.md`:

```
         Keys (what we attend TO)
         ─────────────────────────────────────────────▶

         │ User │    History (S positions)    │   Candidates (C positions)    │
    ┌────┼──────┼─────────────────────────────┼───────────────────────────────┤
    │ U  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
    ├────┼──────┼─────────────────────────────┼───────────────────────────────┤
 Q  │    │      │                             │                               │
 u  │ H  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
 e  │ i  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
 r  │ s  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
 i  │ t  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
 e  │    │      │                             │                               │
 s  ├────┼──────┼─────────────────────────────┼───────────────────────────────┤
    │    │      │                             │  DIAGONAL ONLY (self-attend)  │
    │ C  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✓   ✗   ✗   ✗   ✗   ✗   ✗    │
    │ a  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✓   ✗   ✗   ✗   ✗   ✗    │
    │ n  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✓   ✗   ✗   ✗   ✗    │
    │ d  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✓   ✗   ✗   ✗    │
    │ i  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✓   ✗   ✗    │
    │ d  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✓   ✗    │
    │ s  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✓    │
    └────┴──────┴─────────────────────────────┴───────────────────────────────┘

    ✓ = Can attend    ✗ = Cannot attend

    User + History: causal self-attention (each position sees itself and past)
    Candidates → User/History: full read access to all context
    Candidates → Candidates: self-attention only (diagonal)
```

---

## Contrast with Standard Transformer Ranking

Most learning-to-rank systems that use transformers — including many listwise
approaches like SetRank and BERT-based rankers — deliberately allow
cross-candidate attention. The intuition is that "this post is good compared to
the others" is a valid signal, and cross-attention lets the model learn relative
quality rather than only absolute quality.

Phoenix makes the opposite bet. The model is trained with isolation enforced from
the start, so it never learns inter-candidate relationships. Its scores are point
estimates of absolute engagement probability for a given (user, candidate) pair.

The trade-off is explicit:

| Property | Cross-Candidate Attention | Phoenix Isolated Attention |
|---|---|---|
| Score depends on batch composition | Yes | No |
| Supports single-candidate re-scoring | No (must rebuild batch) | Yes |
| Training-serving distribution match | Harder | Easier |
| Listwise comparison signal available | Yes | No |
| Inference: can merge candidate batches | No | Yes |

The last row matters at scale. Because candidates cannot influence each other,
you can score two sets of candidates with separate forward passes and merge the
results — the scores are additive and consistent. You can also cache the
user+history key/value projections and reuse them across all candidates, a
technique sometimes called KV caching across items.

---

## Worked Example

Take a user who has liked three NBA posts in the last hour. Their history
sequence is short: `S = 3`. The retrieval pipeline returns 5 candidate posts:
two more NBA posts, one NFL post, one Formula 1 post, one baseball post. The
model config uses `candidate_seq_len = 64` but only 5 positions are real
(the rest are zero-padded and masked out).

The input sequence to the transformer is:

```
Position  0       : User embedding
Positions 1–3     : History (3 real NBA interactions)
Positions 4–8     : Candidates (NBA_A, NBA_B, NFL, F1, Baseball)
Positions 9–67    : Padding (masked out)
```

`candidate_start_offset = 4`.

The mask at the candidate block is a 5×5 identity matrix. When the transformer
processes position 4 (NBA_A), its attention over the key sequence looks like:

```
Position 0 (user)   : attends — weight determined by user relevance
Positions 1–3 (hist): attends — weight determined by NBA affinity signal
Position 4 (NBA_A)  : attends self — residual connection effective
Positions 5–8 (others): BLOCKED — attention weight forced to 0
```

NBA_A gets a high score (say 0.83 for favorite) because it aligns with the
user's NBA history. NFL gets a lower score (say 0.31) because the history signal
is weak. Crucially, those numbers do not change if you add a fourth NBA candidate
or remove the F1 candidate entirely.

After the forward pass, `PhoenixModel.__call__` extracts only the candidate
output embeddings:

```python
candidate_embeddings = out_embeddings[:, candidate_start_offset:, :]
logits = jnp.dot(candidate_embeddings, unembeddings)
```

The output tensor is `[B, 5, num_actions]` — one score vector per candidate,
per action type (favorite, reply, repost, dwell, video quality view, etc.). The
final feed score is a weighted sum of these action probabilities, and the
candidates are sorted in descending order.

---

## Batch Size and Serving Implications

Because candidates are independent under the mask, batch size is a free variable
at serving time. You can process 10 candidates or 200 candidates in a single
forward pass and the scores will be identical to what you would get from 200
individual passes. The only constraint is memory — a larger candidate block
occupies more of the KV cache.

A few practical consequences:

**KV caching the context prefix.** The user and history blocks appear identically
for every candidate in the same request. You can compute keys and values for
positions `0…candidate_start_offset-1` once and reuse them across all
candidate positions. This is possible precisely because candidates never write
into the history's key/value buffers.

**Variable candidate counts.** Each request can arrive with a different number
of real candidates as long as it fits within `candidate_seq_len`. Padding tokens
are excluded from the attention via the `padding_mask` combined with `attn_mask`
before computing softmax weights.

**Horizontal scaling.** If the candidate set is large enough to exceed a single
device's memory budget you can split candidates across devices. Each shard runs
a separate forward pass over the same (user, history) context. The results are
gathered and merged by score with no cross-device communication needed during
the forward pass.

The mini model released in this repository uses `candidate_seq_len = 64`. The
production model uses a larger value; the mask construction is identical.

---

## Finding This in the Code

The key pieces are:

- `phoenix/grok.py` — `make_recsys_attn_mask()` (lines 39–71): builds the
  isolation mask from a causal base.
- `phoenix/grok.py` — `Transformer.__call__()` (around line 547): calls
  `make_recsys_attn_mask` when `candidate_start_offset` is not `None`.
- `phoenix/recsys_model.py` — `PhoenixModel.build_inputs()` (line 520):
  assembles `[user | history | candidates]` and computes
  `candidate_start_offset`.
- `phoenix/recsys_model.py` — `PhoenixModel.__call__()` (line 628): runs the
  transformer then slices out `candidate_embeddings` for the unembedding
  projection.
- `phoenix/test_recsys_model.py` — unit tests that verify the mask properties:
  causal behavior for user/history, full read access from candidates to history,
  and strict isolation among candidates.

---

## Summary

Phoenix's candidate isolation is not an accident or a simplification. It is a
deliberate architectural contract that trades listwise comparison ability for
score determinism, training-serving consistency, and serving flexibility. The
implementation is a handful of lines in `make_recsys_attn_mask` that transform a
standard causal mask into a block structure where the candidate sub-matrix is
replaced with an identity matrix. Every other part of the system — the embedding
pipeline, the transformer layers, the output projection — is standard; only the
mask is unusual.

The result is a ranker whose scores mean exactly one thing: given this user and
this history, here is how likely this candidate is to get each type of engagement.
No batch composition artifact, no training-serving gap from inter-candidate
relationships, and a clean contract for any downstream system that wants to
re-score, cache, or shard candidates.
