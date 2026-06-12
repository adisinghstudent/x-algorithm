# Why Candidate Isolation Matters in Recommendation Ranking

**Published:** June 12, 2026  
**Topic:** news  
**Slug:** candidate-isolation-in-recommendation-ranking  
**Author:** Ara Team

---

## The Problem No One Talks About

Recommendation systems are usually described as a pipeline: retrieve a few hundred candidates from millions, then rank them. The ranking step gets the interesting engineering press — transformer architectures, multi-task prediction, feature engineering at scale. But there's a quiet design decision inside the ranking transformer that has enormous downstream consequences: *whether candidates are allowed to attend to each other*.

Most ML tutorials and even many production systems treat ranking as a standard sequence modelling problem. Feed all candidates into a transformer as a sequence, let every position attend to every other, get scores out. It works. It also creates a subtle but fundamental problem: the score you assign to a candidate depends on which other candidates happen to be in the same batch. That property, score instability under batch composition, is what candidate isolation was designed to eliminate.

This post explains why that matters, how Phoenix (the transformer-based ranker powering the X For You feed) solves it with a custom attention mask, and what the tradeoffs look like in serving.

---

## What Standard Transformer Ranking Does

In a standard transformer applied to a list of candidates, every position can attend to every other position. That's the "full attention" baseline:

```
Attention mask — standard approach (all candidates can attend to all)

         Keys  →  [Cand 1]  [Cand 2]  [Cand 3]  [Cand 4]
Queries  ↓
[Cand 1]           ✓         ✓         ✓         ✓
[Cand 2]           ✓         ✓         ✓         ✓
[Cand 3]           ✓         ✓         ✓         ✓
[Cand 4]           ✓         ✓         ✓         ✓
```

This lets the model learn relative comparisons. Candidate 3 can, in principle, suppress its own score if Candidate 1 is very strong. That sounds useful for learning "which of these is best" — and it is, during training, when you want the model to reason about the whole list at once.

But it creates a problem at serving time. The score you assign to a tweet about the NFL depends on whether an NBA tweet happens to be in the same batch. Swap out one candidate and all scores shift. This means:

1. **Score instability**: ranking results change based on what else is in the batch, not just user preferences and content quality.
2. **Cache poisoning**: you cannot cache a candidate's score and reuse it across requests, because the score changes whenever the candidate set changes.
3. **Non-determinism in A/B testing**: two requests for the same user with the same history but different candidate pools will produce different relative orderings, making it harder to reason about model quality in isolation.
4. **Batch-size coupling**: you cannot reduce batch size in production without changing the semantics of the model's outputs.

---

## The Phoenix Approach: Candidate Isolation via Attention Masking

Phoenix solves this by preventing candidates from attending to each other. The intuition is simple: each candidate should be scored as if it were the only candidate, grounded entirely in the user's history and profile. Candidates can still draw rich context from the user tower and the full engagement history — they just cannot peek at sibling candidates.

This is implemented through a single function in `phoenix/grok.py`:

```python
def make_recsys_attn_mask(
    seq_len: int,
    candidate_start_offset: int,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Create attention mask for recommendation system inference.

    Creates a mask where:
    - Positions 0 to candidate_start_offset-1 (user+history): causal attention
    - Positions candidate_start_offset onwards (candidates): can attend to user+history
      and themselves (self-attention), but NOT to other candidates
    """
    # Start with causal mask for the full sequence
    causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=dtype))

    # Zero out candidate-to-candidate attention (bottom-right block)
    attn_mask = causal_mask.at[:, :, candidate_start_offset:, candidate_start_offset:].set(0)

    # Add back self-attention for candidates (diagonal of the candidate block)
    candidate_indices = jnp.arange(candidate_start_offset, seq_len)
    attn_mask = attn_mask.at[:, :, candidate_indices, candidate_indices].set(1)

    return attn_mask
```

Three steps. Start with the standard lower-triangular causal mask. Zero out the entire bottom-right block (that's the candidate-to-candidate region). Then restore the diagonal so each candidate can still attend to itself (required for residual connections through the transformer to work correctly).

This mask is multiplied against the padding mask before being passed to every attention layer:

```python
# In phoenix/grok.py Transformer.__call__
if candidate_start_offset is not None:
    attn_mask = make_recsys_attn_mask(seq_len, candidate_start_offset, fprop_dtype)
    mask = mask * attn_mask
```

The `candidate_start_offset` is computed in `phoenix/recsys_model.py` as the number of user tokens (1) plus the history sequence length:

```python
candidate_start_offset = user_padding_mask.shape[1] + history_padding_mask.shape[1]
```

In the mini model config, that works out to `1 (user) + 127 (history) = 128`. Every position from index 128 onward is a candidate, and candidates cannot attend to positions 128+ unless it's their own index.

---

## The Attention Mask, Visualized

The README in `phoenix/` includes this diagram, which precisely captures what the mask achieves:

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

What you're looking at is a `[seq_len, seq_len]` attention weight matrix. Rows are queries (who is asking), columns are keys (who is being attended to). The three regions behave differently:

**User and history (top-left quadrant)**: causal self-attention. Each history token can attend to earlier history tokens and the user embedding. The model builds up a contextual representation of the user's engagement sequence.

**Candidates attending to user+history (bottom-left quadrant)**: full access. Every candidate can attend to the entire user and history block. This is the channel through which the user's tastes, recency signals, and engagement patterns flow into each candidate's score.

**Candidates attending to candidates (bottom-right quadrant)**: diagonal only. The off-diagonal entries are all zero. Candidate i cannot see candidate j's representation. It can see its own representation (the diagonal), which is needed for the residual stream.

---

## A Worked Example

Say you have a user who watches NFL content, and the retrieval stage surfaces five candidates:

```
Candidate 0: NFL game recap (sports)
Candidate 1: NBA trade news (sports)
Candidate 2: viral cooking video (entertainment)
Candidate 3: NFL injury report (sports)
Candidate 4: political commentary (news)
```

With standard full attention, the model might reason like: "Candidates 0 and 3 are both NFL content and they're in the same batch together — the user doesn't need both, so discount one." That cross-candidate reasoning can be useful during training with listwise losses, but at serving time it means:

- Candidate 3's score depends on whether Candidate 0 is in the batch
- If you swap Candidate 0 for another piece of NFL content, Candidate 3's score changes even though neither the user nor Candidate 3 changed
- You cannot independently evaluate Candidate 3's quality

With candidate isolation, the scoring is purely pointwise: "Given this user's history, how likely is this candidate to be engaged with?" The model has full access to the user's NFL viewing pattern through the history block. Candidate 3 gets a high "favorite" probability because the user consistently engages with NFL content. That score doesn't shift when you add or remove Candidate 0.

The final ranking is still done over all five candidates simultaneously — the scores are just computed independently, then sorted.

---

## The Forward Pass in Code

Here is the full flow through `phoenix/recsys_model.py` to make this concrete:

**Step 1: Build the joint sequence.** User embedding `[B, 1, D]`, history embeddings `[B, S, D]`, and candidate embeddings `[B, C, D]` are concatenated along the sequence axis:

```python
# phoenix/recsys_model.py — build_inputs()
embeddings = jnp.concatenate(
    [user_embeddings, history_embeddings, candidate_embeddings], axis=1
)
# Shape: [B, 1 + S + C, D]

candidate_start_offset = user_padding_mask.shape[1] + history_padding_mask.shape[1]
# For the mini model: 1 + 127 = 128
```

**Step 2: Pass through the transformer with the offset.** The offset is forwarded to the Transformer module, which calls `make_recsys_attn_mask` to construct the block-sparse mask:

```python
model_output = self.model(
    embeddings,
    padding_mask,
    candidate_start_offset=candidate_start_offset,
    positions=positions,
)
```

**Step 3: Extract only candidate outputs.** After the transformer runs, only the positions corresponding to candidates are projected to logits:

```python
candidate_embeddings = out_embeddings[:, candidate_start_offset:, :]
# Shape: [B, C, D]

logits = jnp.dot(candidate_embeddings.astype(unembeddings.dtype), unembeddings)
# Shape: [B, C, num_actions]
```

Each row in `logits[b]` is the engagement prediction for one candidate for batch item `b`. These are independent pointwise scores.

---

## Implications for Batch Size and Serving

Candidate isolation has a direct impact on how the model can be deployed.

**Batch flexibility**: Because each candidate's score is independent of other candidates, you can score any number of candidates in a single forward pass or split them across multiple passes and get identical results. The mini model config uses `candidate_seq_len = 64` and `history_seq_len = 127`, but the number of candidates you actually evaluate is decoupled from the score values. In production, the number of candidates that enter ranking is a function of retrieval budget and latency, not a parameter that changes model semantics.

**Score caching**: A candidate's score for a given user at a given point in time is deterministic and independent. If the retrieval stage surfaces the same candidate twice (or if you want to cache scores across very similar user states), the score is identical regardless of what other candidates are present. This is impossible with full cross-attention.

**Incremental scoring**: New candidates can be scored against an existing user+history context without re-scoring the existing batch. In an online serving scenario, if a hot new post becomes available mid-request, you can score it independently and insert it into the ranking without recomputing everything.

**KV-cache reuse**: Because the user+history prefix is fixed across all candidates in a request, the key-value cache for positions `0..candidate_start_offset-1` can be computed once and reused for every candidate. This is similar to prefix caching in LLM serving. The candidate block's restriction to self-attention means the candidate positions don't add to the KV cache at all in an efficient implementation.

**Training tradeoff**: Candidate isolation does sacrifice some expressive power. During training, you lose the ability to learn listwise interactions — the model cannot compare candidates directly. The workaround is to use pointwise or pairwise training losses (per-action binary cross-entropy for each candidate independently) rather than listwise softmax. Phoenix uses exactly this: the `num_actions` output head predicts each engagement type independently per candidate, which is compatible with the isolation constraint.

---

## Contrast: When Full Attention Is the Right Choice

Full cross-candidate attention is appropriate when:

- You have a small, fixed candidate set and can guarantee batch composition is identical at training and serving time (rare in production)
- You're building a reranker that intentionally diversifies results by suppressing similar content (but this is better handled as a post-ranking step, not baked into transformer weights)
- You're training with listwise losses and have the infrastructure to ensure batch-level consistency

The key signal is whether you need *relative* scoring ("rank these specific items") or *absolute* scoring ("predict engagement probability independently of context"). Phoenix, like most production feed rankers, needs absolute scores because candidate sets change on every request.

---

## Summary

Candidate isolation in Phoenix is a three-line change to the attention mask construction (`make_recsys_attn_mask` in `grok.py`). The effect is architectural: it transforms ranking from a relative comparison problem into a set of independent pointwise predictions anchored in a shared user+history context.

The isolation mask has four properties worth remembering:

1. Candidates attend fully to user and history (the context they need to be scored)
2. Candidates cannot attend to other candidates (no cross-contamination)
3. Candidates can self-attend (required for residual connections)
4. User and history have causal self-attention (standard transformer behaviour)

This is not a theoretical nicety. It's the mechanism that makes scores stable across different retrieval depths, enables KV-cache reuse for the user prefix, and decouples batch size from model semantics at serving time. Any feed ranking system operating at scale will need to solve this problem one way or another — Phoenix solves it at the transformer layer.

---

*Code references: [`phoenix/grok.py`](../phoenix/grok.py) — `make_recsys_attn_mask` (lines 39–71), `Transformer.__call__` (lines 546–608). [`phoenix/recsys_model.py`](../phoenix/recsys_model.py) — `build_inputs` (lines 520–626), `PhoenixModel.__call__` (lines 628–680). Diagrams from [`phoenix/README.md`](../phoenix/README.md).*
