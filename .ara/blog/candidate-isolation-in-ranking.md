---
title: "Candidate Isolation in Recommendation Ranking"
slug: candidate-isolation-in-ranking
date: 2026-06-13
category: engineering
tags: [recommendation-systems, transformers, ranking, machine-learning]
description: >
  Why the Phoenix ranking model uses a custom attention mask to prevent
  candidates from attending to each other, and what that means for
  correctness, batch efficiency, and serving latency.
---

# Candidate Isolation in Recommendation Ranking

One of the quieter but most consequential design decisions in the Phoenix
recommendation system is the attention mask applied during ranking. Every
candidate tweet is scored by a transformer, and that transformer must see
the user's history — but it must *not* see the other candidates sitting
in the same batch. This property is called **candidate isolation**, and
getting it wrong produces subtle, hard-to-detect bugs in production.

This post explains why isolation matters, how the attention mask enforces
it, how it differs from standard transformer ranking, and what the
tradeoffs look like at serving time. All code references are to
`phoenix/recsys_model.py` and `phoenix/grok.py` in this repository.

---

## 1. Why Candidate Isolation Matters

The goal of a ranking model is to assign a score to each candidate
*independently* — the predicted probability that this user will like,
reply to, or dwell on this particular post. That score should depend only
on the user's identity and their engagement history, not on which other
candidates happen to be in the request.

Without isolation you get **set-dependence**: the score for post A
changes depending on whether posts B and C are present in the same
ranking call. This breaks several things at once.

**Training / serving skew.** During training you typically rank all
candidates for a user in a single forward pass. At serving time the
candidate set changes with every request (different retrieval results,
different ad inventory, different who-to-follow suggestions). If
candidates can attend to each other, the model learns patterns from the
training distribution of co-occurring candidates that simply do not exist
at serving time. The model is implicitly learning "I was shown alongside
sports content, so I'm probably also sports content" — a signal that
won't be reproducible in production.

**Non-deterministic ranking.** Adding or removing one candidate from the
batch would change the scores of all other candidates. Debugging why post
A moved from position 3 to position 7 between two requests becomes
impossible if the answer is "because post X was added to the retrieval
pool that day."

**Broken A/B experiments.** Experiment arms often differ in which
candidate sources are enabled (ads, out-of-network, who-to-follow). If
candidates cross-attend, enabling ads in one arm doesn't just add ads —
it contaminates the organic scores too.

**Incorrect hardest-negative training.** Models trained with in-batch
negatives (where other users' positive examples serve as negatives) would
be doubly confused: candidates attending to each other would learn to
look for patterns that identify "which items are positives for my
neighbors" rather than "which items would this user engage with."

The fix is to make candidate scores a pure function of (user, history,
candidate) and nothing else. That's what the isolation mask enforces.

---

## 2. The Input Sequence Layout

Before looking at the mask itself, it helps to understand how the
transformer input is assembled. The model concatenates three blocks:

```
[User token (1)] [History tokens (S)] [Candidate tokens (C)]
```

In code, `build_inputs` in `recsys_model.py` (line 520) does this
concatenation and returns `candidate_start_offset = 1 + S`:

```python
embeddings = jnp.concatenate(
    [user_embeddings, history_embeddings, candidate_embeddings], axis=1
)
padding_mask = jnp.concatenate(
    [user_padding_mask, history_padding_mask, candidate_padding_mask], axis=1
)
candidate_start_offset = user_padding_mask.shape[1] + history_padding_mask.shape[1]
```

The mini-config uses a history sequence length of 127 and a candidate
sequence length of 64, giving a total sequence of 1 + 127 + 64 = 192
tokens per request. The `candidate_start_offset` is 128.

Each history token encodes: post content hash, author hash, action type
(like, reply, repost, etc.), product surface, and dwell time as a
continuous value projected into embedding space. Each candidate token
encodes: post content hash, author hash, product surface, and post age
bucket.

---

## 3. The Attention Mask

The critical function is `make_recsys_attn_mask` in `grok.py` (line 39).
Here is the full implementation:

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

The resulting mask has the following structure, visualized with rows as
queries and columns as keys (drawn from `phoenix/README.md`):

```
         Keys (what we attend TO)
         ──────────────────────────────────────────────────▶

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

Three regions govern attention:

**User + History (rows 0..offset-1, columns 0..offset-1):** Full lower-triangular (causal) attention. History tokens can attend to all earlier history and to the user token. This is identical to a standard causal language model.

**Candidates attending to context (rows offset.., columns 0..offset-1):** All ones. Every candidate can attend to the full user+history prefix. This is what gives each candidate rich user context for scoring.

**Candidates attending to candidates (rows offset.., columns offset..):** Identity matrix only. Candidate i can attend to itself but not to candidate j for any j ≠ i. The bottom-right block is zeroed by the `.set(0)` operation and then the diagonal is restored by the `.set(1)` operation over `candidate_indices`.

The mask is passed into the Transformer forward method (line 574 of `grok.py`) and applied inside every attention layer as a multiplicative gate before the softmax.

---

## 4. A Worked Example

Consider a user who has liked three NFL posts. The retrieval stage
returns four candidates: two more NFL posts, one NBA post, and one
sponsored ad. We want to score all four without contamination.

```
Sequence layout (simplified, positions 0-indexed):
  pos 0        : user token
  pos 1..3     : history (3 NFL posts liked)
  pos 4        : candidate 0  — NFL news
  pos 5        : candidate 1  — NFL highlights
  pos 6        : candidate 2  — NBA recap
  pos 7        : candidate 3  — promoted ad

candidate_start_offset = 4
seq_len = 8
```

The isolation mask for this example (`seq_len=8, candidate_start_offset=4`):

```
      0   1   2   3   4   5   6   7
  0 [ 1   0   0   0   0   0   0   0 ]  user attends to user
  1 [ 1   1   0   0   0   0   0   0 ]  history[0] attends to user + itself
  2 [ 1   1   1   0   0   0   0   0 ]  history[1]
  3 [ 1   1   1   1   0   0   0   0 ]  history[2]
  4 [ 1   1   1   1   1   0   0   0 ]  cand 0: full context + self only
  5 [ 1   1   1   1   0   1   0   0 ]  cand 1: full context + self only
  6 [ 1   1   1   1   0   0   1   0 ]  cand 2: full context + self only
  7 [ 1   1   1   1   0   0   0   1 ]  cand 3: full context + self only
```

Notice that candidate 0 (NFL news, pos 4) has a `1` in column 4 and `0`
in columns 5, 6, 7. It attends to the full NFL history but not to the
NBA recap or the sponsored ad. The NBA recap (pos 6) equally attends to
the full NFL history without knowing the NFL candidates are also in the
batch. Both get the same user context; neither gets information about the
other.

The output embeddings at positions 4–7 are then sliced out and projected
to per-action logits:

```python
candidate_embeddings = out_embeddings[:, candidate_start_offset:, :]
logits = jnp.dot(candidate_embeddings, unembeddings)
# logits shape: [B, 4, num_actions]
```

Each row in `logits` is a vector of predicted engagement probabilities
(like, reply, repost, dwell, video-view, etc.) for that candidate, fully
independent of the other three.

---

## 5. Contrast With Standard Transformer Ranking

A standard cross-encoder ranking model takes a (query, document) pair
and produces a relevance score. When batching N documents for the same
query, you either:

a) Run N separate forward passes (correct but O(N) in cost), or
b) Pack all N documents into one sequence with full attention (fast but
   each document's score is contaminated by the others).

Phoenix takes a third path: pack all candidates into a single forward
pass but surgically block cross-candidate attention. This gets O(1)
transformer overhead for the full candidate set while preserving score
independence.

The key cost of the standard full-attention approach in option (b) above:
if you train with full cross-attention and serve with a fixed candidate
set, the model can "cheat" by using the relative quality of sibling
candidates as a signal. A mediocre post surrounded by worse posts will
be scored higher than the same post surrounded by better posts. This is
the exact failure mode candidate isolation prevents.

The isolation mask also contrasts with *listwise* ranking objectives
(e.g. ListNet, LambdaRank), which intentionally expose all candidates
to each other to optimize a list-level metric. Phoenix's design prioritizes
pointwise independence — each candidate gets a score that means the same
thing regardless of context — which makes the scores composable (you can
safely mix candidates from multiple retrieval sources without re-scoring)
and interpretable (a score of 0.7 for "like" means the same thing whether
the candidate was ranked alongside 10 or 200 other posts).

---

## 6. Implications for Batch Size and Serving

**Batching is free across users.** Because candidate isolation is enforced
by the mask and not by request structure, you can batch multiple users
into a single XLA call. The mask is the same shape for all users in the
batch (shape `[1, 1, seq_len, seq_len]`), so it broadcasts over the batch
dimension with zero overhead. `B` users × `C` candidates = `B × C`
independent scores in one pass.

**Batch size scales with hardware, not with correctness constraints.** You
can set `B` as large as HBM allows. Increasing the number of candidates
`C` increases sequence length (and therefore attention cost quadratically
in seq_len), but the practical limit is the `candidate_seq_len` config
parameter (64 in the mini config). Production uses a larger value; the
serving hardware is sized around that.

**Variable candidate counts are handled by padding masks.** Not every
request has exactly `C` candidates. Positions where the candidate post
hash is zero are masked out by `candidate_padding_mask`:

```python
candidate_padding_mask = (candidate_post_hashes[:, :, 0] != 0).reshape(B, C)
```

This mask is combined with the isolation mask before the softmax, so
padded positions contribute zero to attention weights and their output
embeddings are discarded before the unembedding projection.

**Serving latency is O(1) in number of candidates up to `C`.** Adding
the 64th candidate to a batch costs the same as adding the 2nd, because
the sequence length is fixed at compile time by JAX/XLA's shape
requirements. The model is JIT-compiled against static shapes; dynamic
candidate counts are handled entirely through padding.

**Model parallelism.** The isolation property also simplifies model
parallelism: because candidate outputs depend only on the user+history
prefix (which is shared) and on their own embedding (which is independent),
the candidate slice of the transformer can in principle be sharded across
devices without cross-shard communication after the context is computed.
The user+history prefix computation is replicated; only the candidate
positions vary.

---

## 7. Putting It Together

The Phoenix ranking model threads a specific invariant through its design:
*the score for a candidate is a deterministic function of the user,
the user's history, and the candidate itself — and nothing else.* The
isolation mask in `grok.py` is the single mechanism that enforces this
invariant in the transformer forward pass.

This invariant makes scores composable across candidate sources (in-network
Thunder posts, out-of-network Phoenix retrieval results, ads, who-to-follow
suggestions), makes A/B experiments cleaner, and eliminates an entire
class of training/serving skew. The cost is that you forgo listwise
interactions between candidates — but for a feed-ranking system that
combines candidates from fundamentally different sources, pointwise
independence is the right tradeoff.

---

## References

- `phoenix/grok.py` — `make_recsys_attn_mask` (line 39), `Transformer.__call__` (line 547)
- `phoenix/recsys_model.py` — `PhoenixModel.build_inputs` (line 520), `PhoenixModel.__call__` (line 628)
- `phoenix/test_recsys_model.py` — unit tests for `make_recsys_attn_mask`
- `phoenix/README.md` — architecture overview and attention mask diagram
