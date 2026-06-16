# Phoenix Grok Transformer — Architecture Reference

This document is the authoritative architecture reference for `phoenix/grok.py` and the ranking model built on top of it (`recsys_model.py`, `runners.py`). It is written for two audiences:

- **ML engineers** who need to understand or extend the transformer, change hyperparameters, or retrain the model.
- **Platform engineers** who need to integrate Phoenix ranking into a production pipeline, understand latency characteristics, and interpret the scores it produces.

---

## Table of Contents

1. [Overview](#1-overview)
2. [TransformerModel: Encoding Queries and Items](#2-transformermodel-encoding-queries-and-items)
   - [Input Construction](#21-input-construction)
   - [Hash-Based Embedding Tables](#22-hash-based-embedding-tables)
   - [Sequence Layout](#23-sequence-layout)
   - [Candidate Isolation Attention Mask](#24-candidate-isolation-attention-mask)
   - [Rotary Position Embeddings](#25-rotary-position-embeddings)
   - [Transformer Layers](#26-transformer-layers)
3. [Scoring Pipeline and Ranking](#3-scoring-pipeline-and-ranking)
   - [Forward Pass](#31-forward-pass)
   - [Unembedding to Logits](#32-unembedding-to-logits)
   - [Sigmoid Probabilities and Score Semantics](#33-sigmoid-probabilities-and-score-semantics)
   - [Weighted Composite Score](#34-weighted-composite-score)
4. [Hyperparameters and Training Data Expectations](#4-hyperparameters-and-training-data-expectations)
   - [Published Mini Config](#41-published-mini-config)
   - [Input Feature Schema](#42-input-feature-schema)
   - [Action Labels](#43-action-labels)
   - [Training Considerations](#44-training-considerations)
5. [Performance Characteristics and Inference Latency](#5-performance-characteristics-and-inference-latency)
   - [Complexity Analysis](#51-complexity-analysis)
   - [Batch Inference Strategy](#52-batch-inference-strategy)
   - [Device and Precision Notes](#53-device-and-precision-notes)
6. [Pipeline Integration](#6-pipeline-integration)
   - [Two-Stage Architecture](#61-two-stage-architecture)
   - [Runners and Lifecycle](#62-runners-and-lifecycle)
   - [Home Mixer Integration](#63-home-mixer-integration)
7. [Code Examples](#7-code-examples)
   - [Loading a Model from a Checkpoint](#71-loading-a-model-from-a-checkpoint)
   - [Running Inference](#72-running-inference)
   - [Interpreting Scores](#73-interpreting-scores)
   - [Running the Full Pipeline](#74-running-the-full-pipeline)

---

## 1. Overview

Phoenix ranking is a transformer model that takes a user's engagement history and a set of candidate posts, and outputs per-candidate probabilities for 19 distinct engagement actions (favorite, reply, repost, dwell, etc.). These probabilities are combined into a scalar score to rank the candidates.

The model is ported from the [Grok-1 open source release](https://github.com/xai-org/grok-1) by xAI and adapted for recommendation system use cases. The key adaptation is the **candidate isolation attention mask**: candidates cannot attend to each other during inference, so the score for any given candidate is independent of which other candidates happen to be in the batch.

The implementation is in JAX + Haiku. All parameters live in a Haiku parameter dict. There is no mutable training state — inference is always stateless.

```
┌───────────────────────────────────────────────────────────────────────────────────┐
│                            PHOENIX RANKING PIPELINE                               │
├───────────────────────────────────────────────────────────────────────────────────┤
│                                                                                   │
│  User ID ──► hash ──► embedding table ──► proj ──► [B, 1, D]                     │
│                                                          │                        │
│  History posts/authors/actions ──► embed ──► proj ──► [B, S, D]                  │
│                                                          │                        │
│  Candidate posts/authors ──► embed ──► proj ──► [B, C, D]                        │
│                                                          │                        │
│                     concat ────────────────────► [B, 1+S+C, D]                   │
│                                                          │                        │
│                     Transformer (N layers, isolation mask)                        │
│                                                          │                        │
│                     extract candidate positions ──► [B, C, D]                    │
│                                                          │                        │
│                     unembedding matrix ──► [B, C, 19] logits                     │
│                                                          │                        │
│                     sigmoid ──► [B, C, 19] probabilities                         │
│                                                          │                        │
│                     weighted sum ──► [B, C] scalar score ──► ranked indices       │
└───────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. TransformerModel: Encoding Queries and Items

### 2.1 Input Construction

Before the transformer sees any data, `PhoenixModel.build_inputs()` assembles a flat token sequence from three sources:

**User token** (`[B, 1, D]`): The user is represented by a single token. Multiple hash function outputs (default: 2 hashes) are looked up from the embedding table, concatenated, and projected down to `D` via a learned `proj_mat_1` matrix. The mask is `True` when the user hash is non-zero.

**History tokens** (`[B, S, D]`): Each history position combines post embeddings, author embeddings, action embeddings, product surface embeddings, and an optional dwell time embedding. These are concatenated and projected down to `D` via `proj_mat_3`. The mask is `True` wherever `history_post_hashes[:, :, 0] != 0` (hash 0 is the padding sentinel).

**Candidate tokens** (`[B, C, D]`): Each candidate combines post embeddings, author embeddings, product surface embeddings, and an optional post-age embedding. Projected via `proj_mat_2`. The mask is `True` wherever `candidate_post_hashes[:, :, 0] != 0`.

The resulting sequence is `[B, 1 + S + C, D]` with a corresponding boolean mask `[B, 1 + S + C]`. The offset where candidates start is `candidate_start_offset = 1 + S`.

**Action embeddings** are computed from a signed multi-hot vector: `(2 * actions - 1)` maps `{0, 1}` → `{-1, +1}`. A learned `[num_actions, D]` projection maps this to a single embedding per history slot. Positions with no actions at all (all zeros) get their action embedding zeroed out.

**Product surface embeddings** use a standard one-hot lookup into a `[vocab_size, D]` table (vocab size default: 16). The same table is shared between history and candidate positions.

**Post age embeddings** are optional. When impression and post creation timestamps are provided, the age in minutes is binned into hourly buckets (default granularity: 60 min, max age: 4800 min = 80 hours, overflow bucket at the end). This is looked up from a `[post_age_vocab_size, D]` table. Without timestamps, this is zero.

### 2.2 Hash-Based Embedding Tables

There is no vocabulary based on raw IDs. Instead, each entity (user, post, author) is hashed multiple times using independent linear congruential hash functions:

```
hash(id, scale, bias, modulus, num_buckets) =
    ((id * scale + bias) % modulus) % (num_buckets - 1) + 1
```

Hash value 0 is reserved as a padding/invalid sentinel. Multiple hashes are used to reduce collision probability and improve representation quality — the embeddings for all hashes of an entity are concatenated and projected.

At runtime, embedding lookup is done by the caller before calling the model. The `RecsysEmbeddings` struct carries pre-looked-up arrays:

```
user_embeddings:              [B, num_user_hashes, D]
history_post_embeddings:      [B, S, num_item_hashes, D]
history_author_embeddings:    [B, S, num_author_hashes, D]
candidate_post_embeddings:    [B, C, num_item_hashes, D]
candidate_author_embeddings:  [B, C, num_author_hashes, D]
```

The embedding table itself is a single monolithic `[pad + user_vocab + item_vocab + author_vocab, D]` array. The `pad=65` offset ensures that no hash index accidentally aliases a different entity type's slot.

### 2.3 Sequence Layout

The token sequence presented to the transformer looks like this:

```
Position:  0       1 ... S     S+1 ... S+C
Token:    [User] [History...] [Candidates...]
           ↑ candidate_start_offset = S+1
```

The user token comes first so that all tokens can causally attend to it. History tokens follow in chronological order (oldest first, newest last). Candidate tokens are appended at the end and are scored in isolation from each other.

### 2.4 Candidate Isolation Attention Mask

The central innovation of Phoenix is the attention mask that `make_recsys_attn_mask()` constructs. It enforces three rules:

1. User and history tokens use **causal attention** among themselves (lower-triangular).
2. Each candidate can attend to the **full user+history context** (all S+1 positions).
3. Candidates **cannot attend to each other** — only self-attention is allowed in the candidate block.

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
 e  ├────┼──────┼─────────────────────────────┼───────────────────────────────┤
 s  │    │      │                             │ DIAGONAL ONLY (self-attend)   │
    │ C  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✓   ✗   ✗   ✗   ✗   ✗   ✗    │
    │ a  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✓   ✗   ✗   ✗   ✗   ✗    │
    │ n  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✓   ✗   ✗   ✗   ✗    │
    │ d  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✓   ✗   ✗   ✗    │
    │ s  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✓   ✗   ✗    │
    └────┴──────┴─────────────────────────────┴───────────────────────────────┘
    ✓ = attend (1)    ✗ = blocked (0)
```

This mask is constructed as:

```python
# Start with a full causal (lower-triangular) mask
causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len)))

# Zero out the entire candidate-to-candidate block
attn_mask = causal_mask.at[:, :, candidate_start:, candidate_start:].set(0)

# Restore the diagonal (self-attention only)
candidate_indices = jnp.arange(candidate_start, seq_len)
attn_mask = attn_mask.at[:, :, candidate_indices, candidate_indices].set(1)
```

The mask is passed to `Transformer.__call__` as a `[B, T]` boolean padding mask. The `Transformer` internally calls `make_recsys_attn_mask` when `candidate_start_offset` is provided and builds the 4-D isolation mask.

**Critical implementation note**: `Transformer.__call__` accepts a `[B, T]` boolean padding mask (True = valid token), not a pre-built 4-D attention mask. The signature is:

```python
transformer(embeddings, mask, candidate_start_offset=cand_start, positions=positions)
```

Passing a pre-built `[1, 1, T, T]` mask as the `mask` argument will cause shape errors inside `MHABlock`.

### 2.5 Rotary Position Embeddings

The model uses Rotary Position Embeddings (RoPE, [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)) applied to query and key heads in every attention layer. The base exponent is `10000`.

For most runs, positions are just `[0, 1, 2, ..., T-1]`. When `right_anchored_rope=True` (an optional config flag), history positions are re-indexed so that the newest history token always gets the same fixed position regardless of how many padding positions precede it in the history window. This gives the model a stable temporal reference for the most recent events.

The rotation is applied as:

```
x_rotated = x * cos(θ) + rotate_half(x) * sin(θ)
```

where `rotate_half(x)` splits the feature dimension in half and applies `[-x2, x1]` rotation.

### 2.6 Transformer Layers

Each layer is a standard pre-norm decoder block:

```
h = LayerNorm(x)
h = MHABlock(h, mask, positions)     # multi-head attention with RoPE
x = x + h

h = LayerNorm(x)
h = DenseBlock(h)                    # SwiGLU FFN
x = x + h
```

**MHABlock** runs grouped query attention (GQA). Query heads (`num_q_heads`) can outnumber key-value heads (`num_kv_heads`). During computation, query heads are grouped and each group shares one KV head. Attention logits are clamped to `[-30, 30]` using a `tanh` gate (`max_val * tanh(logit / max_val)`) before softmax, preventing extreme values from causing NaN.

**DenseBlock** uses a SwiGLU-style FFN: two parallel linear projections (one gated with GELU) whose element-wise product feeds a third projection back to model dimension:

```
h_v  = Linear(ffn_size)(x)
h_w1 = GELU(Linear(ffn_size)(x))
out  = Linear(D)(h_w1 * h_v)
```

FFN hidden size is computed as `int(4.0 * D) * 2 // 3`, rounded up to the next multiple of 8. With `widening_factor=2` (mini config), this gives `ffn_size = floor(2 * 2/3 * D)` rounded to 8.

**LayerNorm** is RMSNorm (no mean subtraction), with a learned scale initialised to zero. Computations inside the norm are done in `float32` even when the model runs in `bfloat16`.

The `attn_output_multiplier` (default `1.0`, set to `0.125` in the published checkpoint config) scales the raw attention logits before the tanh clamp. Lower values reduce the effective temperature of attention, softening the distribution.

---

## 3. Scoring Pipeline and Ranking

### 3.1 Forward Pass

The full forward pass in `PhoenixModel.__call__`:

```
build_inputs(batch, embeddings)
    → embeddings [B, 1+S+C, D], padding_mask [B, 1+S+C], candidate_start_offset

Transformer(embeddings, padding_mask, candidate_start_offset=...)
    → out_embeddings [B, 1+S+C, D]

RMSNorm(out_embeddings)
    → normed [B, 1+S+C, D]

candidate_embeddings = normed[:, candidate_start_offset:, :]
    → [B, C, D]

dot(candidate_embeddings, unembedding_matrix)
    → logits [B, C, num_actions]

dot(candidate_embeddings, continuous_head)
    → sigmoid → continuous_preds [B, C, num_continuous_actions]
```

### 3.2 Unembedding to Logits

The unembedding matrix is `[D, num_actions]` (shape `[emb_size, 19]` in the default config). It is a learned parameter named `"unembeddings"`, initialised with `VarianceScaling(1.0, fan_out)`.

The dot product is done in float32 even when `fprop_dtype=bfloat16`. The result is cast back to `fprop_dtype`.

There is also a separate continuous prediction head (`"continuous_unembeddings"`, shape `[D, num_continuous_actions]`) that predicts regression targets (dwell time, video watch time, scroll depth) via sigmoid-activated outputs.

### 3.3 Sigmoid Probabilities and Score Semantics

The model outputs raw logits. To get probabilities, apply sigmoid independently to each logit:

```python
probs = jax.nn.sigmoid(logits)   # [B, C, 19]  — values in (0, 1)
```

Each `probs[b, c, a]` is the predicted probability that user `b` will perform action `a` on candidate `c`. The 19 actions in index order are:

| Index | Name | Meaning |
|-------|------|---------|
| 0 | `favorite` | Liked / favorited the post |
| 1 | `reply` | Replied to the post |
| 2 | `repost` | Reposted (retweeted) |
| 3 | `photo_expand` | Tapped to expand a photo |
| 4 | `click` | Clicked into the post detail |
| 5 | `profile_click` | Clicked on the author's profile |
| 6 | `vqv` | Video quality view (watched ≥ some fraction) |
| 7 | `share` | Any share action |
| 8 | `share_via_dm` | Shared via Direct Message |
| 9 | `share_via_copy_link` | Copied the link |
| 10 | `dwell` | Dwelled (paused on the post) |
| 11 | `quote` | Quoted the post |
| 12 | `quoted_click` | Clicked into a quote post |
| 13 | `follow_author` | Followed the post author |
| 14 | `not_interested` | Marked "not interested" |
| 15 | `block_author` | Blocked the author |
| 16 | `mute_author` | Muted the author |
| 17 | `report` | Reported the post |
| 18 | `dwell_time` | Continuous dwell time prediction (also in continuous head) |

Indices 14–17 (`not_interested`, `block_author`, `mute_author`, `report`) are negative feedback. High probabilities here should reduce, not increase, a post's ranking score.

### 3.4 Weighted Composite Score

The final ranking score is a weighted linear combination of selected engagement probabilities. The published `run_pipeline.py` uses:

```python
score = (
    p_favorite * 1.0
  + p_reply    * 0.5
  + p_repost   * 0.3
  + p_dwell    * 0.2
)
```

These weights are not learned — they encode the relative business value of each engagement type. The weights used in production differ; this is the demo configuration. Platform engineers owning the feed composition layer should own this weighting and tune it based on A/B results.

Candidates are then sorted by descending score:

```python
ranked_indices = jnp.argsort(-score, axis=-1)
```

---

## 4. Hyperparameters and Training Data Expectations

### 4.1 Published Mini Config

The released checkpoint uses this configuration (`config.json` under `artifacts/ranker/`):

| Parameter | Value | Notes |
|-----------|-------|-------|
| `emb_size` | 128 | Embedding / model dimension D |
| `key_size` | 32 | Per-head key/query dimension |
| `num_heads` (q and kv) | 4 | Query heads = KV heads (no GQA in mini) |
| `num_layers` | 4 | Number of transformer decoder layers |
| `widening_factor` | 2.0 | FFN expansion factor (SwiGLU) |
| `attn_output_multiplier` | 0.125 | Pre-clamp logit scaling |
| `history_seq_len` | 127 | Maximum history positions (S) |
| `candidate_seq_len` | 64 | Candidates per inference call (C) |
| `num_actions` | 19 | Output action heads |
| `num_user_hashes` | 2 | Hash functions for user ID |
| `num_item_hashes` | 2 | Hash functions for post ID |
| `num_author_hashes` | 2 | Hash functions for author ID |
| `user_vocab_size` | 1,000,000 | Rows in user embedding table |
| `item_vocab_size` | 1,000,000 | Rows in post/item embedding table |
| `author_vocab_size` | 1,000,000 | Rows in author embedding table |
| `product_surface_vocab_size` | 16 | E.g. Home, Search, Profile, Notifications |
| `post_age_granularity_mins` | 60 | Hourly age buckets |

**Sequence length at inference**: the total sequence length presented to the transformer is `1 (user) + 127 (history) + 64 (candidates) = 192` tokens.

Production uses a larger model (higher `emb_size`, more layers, more heads). The architecture is identical; only the config values change.

### 4.2 Input Feature Schema

The `RecsysBatch` NamedTuple carries all discrete features:

```python
RecsysBatch(
    user_hashes:                [B, num_user_hashes]           # int32
    history_post_hashes:        [B, S, num_item_hashes]        # int32
    history_author_hashes:      [B, S, num_author_hashes]      # int32
    history_actions:            [B, S, num_actions]            # float32, multi-hot {0.0, 1.0}
    history_product_surface:    [B, S]                         # int32, categorical
    candidate_post_hashes:      [B, C, num_item_hashes]        # int32
    candidate_author_hashes:    [B, C, num_author_hashes]      # int32
    candidate_product_surface:  [B, C]                         # int32, categorical
    # Optional fields:
    history_continuous_actions: [B, S, num_continuous_actions] # float32
    candidate_impr_ts:          [B, C]                         # int32, Unix timestamp (sec)
    candidate_post_creation_ts: [B, C]                         # int32, Unix timestamp (sec)
    user_ip_hashes:             [B, num_ip_hashes]             # int32
)
```

Padding is signalled by hash value `0`. Any position where `post_hashes[:, :, 0] == 0` is treated as a pad token and excluded from attention via the padding mask.

The `RecsysEmbeddings` struct carries pre-fetched embedding vectors. These must be looked up from the monolithic embedding table (typically done server-side before calling the model) and are not part of the Haiku parameter set.

### 4.3 Action Labels

Training uses real-time engagement signals from the platform log. For each (user, post) impression, the label for action `a` is `1.0` if the user performed that action, `0.0` otherwise. The model is trained with binary cross-entropy loss summed over all 19 heads, with per-action loss weights that can be configured.

The `mask_neg_feedback_on_negatives` flag (default `True`) controls whether negative-feedback labels (not_interested, block, mute, report) are masked out for randomly sampled negative examples. Because users almost never take these actions, their label rate on true negatives is essentially zero and masking them avoids inflating loss.

### 4.4 Training Considerations

- The embedding table (1M × 3 entity types × D floats) is the dominant parameter count and memory cost. At D=128, this is ~12M × 128 × 4 bytes ≈ 6 GB per embedding table set (retrieval and ranking each have their own).
- The transformer itself is comparatively small. At D=128, 4 layers, 4 heads: roughly 2.5M parameters.
- At production scale, D=256 or larger with 8+ layers significantly increases both parameter count and per-call FLOPs. The architecture is unchanged.
- History sequence length should be chosen based on the p99 engagement history length. Shorter histories reduce memory and FLOPs quadratically (attention is O(T²)); the model gracefully pads shorter sequences.
- The `right_anchored_rope` option is a training-time choice. Once a checkpoint is trained with it enabled, inference must also enable it (and vice versa).

---

## 5. Performance Characteristics and Inference Latency

### 5.1 Complexity Analysis

Given sequence length `T = 1 + S + C`, embedding size `D`, `L` transformer layers, and `H` attention heads:

- **Attention per layer**: O(T² × D) — the dominant cost for long sequences
- **FFN per layer**: O(T × D × ffn_size) — `ffn_size ≈ 4D/3 × 2 ≈ 2.67D` per direction
- **Total FLOPs**: O(L × T × (T × D + D²))

At the mini config (T=192, D=128, L=4): approximately 300M FLOPs per forward pass. A single A100 GPU can execute this for a batch of 64 in well under 1ms after JIT warm-up.

Candidate isolation does **not** make inference cheaper than full cross-attention. The FLOPs are the same; the isolation mask simply prevents candidates from polluting each other's scores.

### 5.2 Batch Inference Strategy

Because `candidate_seq_len` is fixed at 64, ranking more than 64 candidates requires multiple forward passes. The published pipeline batches in chunks of 64:

```python
for i in range(0, num_candidates, cand_len):
    j = min(i + cand_len, num_candidates)
    # build batch for candidates[i:j], pad if < cand_len
    probs_chunk = rank_fn.apply(params, batch, embeddings)
    all_probs.append(probs_chunk[:cs, :])   # strip padding
```

Padding with zeros does not affect the scores of valid candidates because the padding mask zeros out those positions in attention.

JAX JIT-compiles the forward function on the first call. Subsequent calls with the same batch shape are fast. If batch shape changes (e.g. at the final partial chunk), JAX re-traces. For production serving, hold the batch size fixed and always use exactly `cand_len` candidates (padding the last chunk), to avoid repeated retracing.

### 5.3 Device and Precision Notes

- **Default dtype**: `bfloat16`. Most matrix multiplications run in bfloat16 for throughput. RMSNorm, softmax, and unembedding projections are upcast to float32 for numerical stability.
- **Initialisation**: All parameters are initialised to zero (weights) or `VarianceScaling` (embeddings). Zero-initialised weights means a freshly initialised model produces near-zero logits (≈0.5 probability for all actions). This is intentional: the model is designed to be fine-tuned from a loaded checkpoint, not run from random init.
- **Multi-device**: The runner sets `batch_size = max(1, int(bs_per_device * num_local_devices))`. For single-GPU serving, `bs_per_device=2.0` gives batch size 2. For multi-GPU training, increase this proportionally.
- **Embedding table lookup**: Happens CPU-side in the published pipeline (`ret_emb[user_hashes]` is a numpy index). For production latency, move this lookup to GPU with JAX's `jnp.take` or `jax.vmap` to avoid a PCIe round-trip per request.

---

## 6. Pipeline Integration

### 6.1 Two-Stage Architecture

Phoenix is always the second stage. The first stage (retrieval) narrows millions of corpus posts to a few hundred candidates using the two-tower retrieval model (`recsys_retrieval_model.py`). Phoenix ranks only those candidates.

```
Corpus (millions of posts)
        │
        ▼
┌─────────────────────┐
│   RETRIEVAL STAGE   │   (phoenix/recsys_retrieval_model.py)
│   Two-Tower Model   │   User tower: same transformer architecture
│                     │   Candidate tower: linear projection
│  Dot product → ANN  │   Similarity: corpus_repr @ user_repr
│  Output: top-K IDs  │   K typically 200–500
└─────────────────────┘
        │  top-K candidate post IDs
        ▼
┌─────────────────────┐
│   RANKING STAGE     │   (phoenix/recsys_model.py)
│   PhoenixModel      │   Full transformer, candidate isolation
│                     │   Input: user + history + candidates
│  Output: logits for │   Output: [B, C, 19] probabilities
│  19 engagement types│
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  SCORE COMBINATION  │   (run_pipeline.py / home-mixer)
│  Weighted sum of    │   fav*1.0 + reply*0.5 + rt*0.3 + dwell*0.2
│  engagement probs   │
│  Sort → ranked list │
└─────────────────────┘
```

### 6.2 Runners and Lifecycle

The `runners.py` module provides two inference runner classes:

**`ModelRunner` + `RecsysInferenceRunner`** — for ranking:

```
ModelRunner.initialize()        # sets batch_size, fprop_dtype, JITs the forward fn
ModelRunner.load_or_init()      # loads params from checkpoint or random-inits
RecsysInferenceRunner.initialize()   # calls runner.initialize(), compiles rank_candidates
RecsysInferenceRunner.rank(batch, embeddings)  # → RankingOutput
```

**`RetrievalModelRunner` + `RecsysRetrievalInferenceRunner`** — for retrieval:

```
RecsysRetrievalInferenceRunner.initialize()
RecsysRetrievalInferenceRunner.set_corpus(corpus_embeddings, corpus_post_ids)
RecsysRetrievalInferenceRunner.encode_user(batch, embeddings)     # → [B, D]
RecsysRetrievalInferenceRunner.retrieve(batch, embeddings, top_k) # → RetrievalOutput
```

Both runners use `hk.without_apply_rng(hk.transform(...))` for the inference-time transform, so no PRNG key is required at call time.

Checkpoints are stored as `.npz` files with keys formatted as `"module/path/param_name"`. `load_model_params()` reconstructs the Haiku nested dict from this flat representation.

### 6.3 Home Mixer Integration

In the full production system, the Home Mixer service (`home-mixer/`) is responsible for:

1. Assembling the `RecsysBatch` from user context hydrators (user hashes, history, topics, mutual follow scores, etc.)
2. Looking up embeddings from the feature store into `RecsysEmbeddings`
3. Calling Phoenix ranking via a gRPC model server
4. Receiving `RankingOutput` and combining with other signals (ads, who-to-follow, safety scores) for final feed assembly

The Phoenix model itself is stateless and has no awareness of ads, safety policy, or feed diversity logic. Those are applied as post-ranking filters and blending rules inside Home Mixer.

---

## 7. Code Examples

### 7.1 Loading a Model from a Checkpoint

```python
import json
import jax.numpy as jnp
from grok import TransformerConfig
from recsys_model import HashConfig, PhoenixModelConfig
from runners import load_model_params, load_embedding_table

# Load config
with open("artifacts/ranker/config.json") as f:
    cfg = json.load(f)

# Build model config
model_config = PhoenixModelConfig(
    emb_size=cfg["emb_size"],
    history_seq_len=cfg["history_seq_len"],
    candidate_seq_len=cfg["candidate_seq_len"],
    num_actions=cfg["num_actions"],
    hash_config=HashConfig(
        num_user_hashes=cfg["num_user_hashes"],
        num_item_hashes=cfg["num_item_hashes"],
        num_author_hashes=cfg["num_author_hashes"],
    ),
    product_surface_vocab_size=cfg.get("product_surface_vocab_size", 16),
    model=TransformerConfig(
        emb_size=cfg["emb_size"],
        key_size=cfg["key_size"],
        num_q_heads=cfg["num_heads"],
        num_kv_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        widening_factor=2.0,
        attn_output_multiplier=0.125,
    ),
)
model_config.initialize()

# Load params
params = load_model_params("artifacts/ranker/model_params.npz")

# Load embedding table
emb_dict = load_embedding_table("artifacts/ranker/embedding_tables.npz")

# Build unified embedding table [pad + user_vocab + item_vocab + author_vocab, D]
import numpy as np
pad = 65
uv, iv, av = cfg["user_vocab_size"], cfg["item_vocab_size"], cfg["author_vocab_size"]
D = cfg["emb_size"]
emb_table = np.zeros((pad + uv + iv + av, D), dtype=np.float32)
emb_table[pad:pad+uv]         = emb_dict["user_embeddings"]
emb_table[pad+uv:pad+uv+iv]   = emb_dict["item_embeddings"]
emb_table[pad+uv+iv:]         = emb_dict["author_embeddings"]
```

### 7.2 Running Inference

```python
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from recsys_model import RecsysBatch, RecsysEmbeddings

# --- Build batch (single user, batch_size=1) ---
B = 1
S = cfg["history_seq_len"]     # 127
C = cfg["candidate_seq_len"]   # 64
num_actions = cfg["num_actions"]  # 19
nh = cfg["num_user_hashes"]    # 2
ni = cfg["num_item_hashes"]    # 2
na = cfg["num_author_hashes"]  # 2

# Hash IDs (replace with real hash function — see run_pipeline.py::_hash_ids)
user_hashes = np.array([[42, 1042]], dtype=np.int32)           # [1, 2]
hist_post_h = np.ones((B, S, ni), dtype=np.int32) * 100        # [1, 127, 2]
hist_auth_h = np.ones((B, S, na), dtype=np.int32) * 200        # [1, 127, 2]
cand_post_h = np.ones((B, C, ni), dtype=np.int32) * 500        # [1, 64, 2]
cand_auth_h = np.ones((B, C, na), dtype=np.int32) * 600        # [1, 64, 2]

# Actions: multi-hot float, [1, S, 19]
history_actions = np.zeros((B, S, num_actions), dtype=np.float32)
history_actions[0, 0, 0] = 1.0   # user favorited post at history position 0

batch = RecsysBatch(
    user_hashes=jnp.asarray(user_hashes),
    history_post_hashes=jnp.asarray(hist_post_h),
    history_author_hashes=jnp.asarray(hist_auth_h),
    history_actions=jnp.asarray(history_actions),
    history_product_surface=jnp.zeros((B, S), dtype=jnp.int32),
    candidate_post_hashes=jnp.asarray(cand_post_h),
    candidate_author_hashes=jnp.asarray(cand_auth_h),
    candidate_product_surface=jnp.zeros((B, C), dtype=jnp.int32),
)

# Look up embeddings from the table
embeddings = RecsysEmbeddings(
    user_embeddings=jnp.asarray(emb_table[user_hashes]),               # [1, 2, D]
    history_post_embeddings=jnp.asarray(emb_table[hist_post_h]),       # [1, S, 2, D]
    history_author_embeddings=jnp.asarray(emb_table[hist_auth_h]),     # [1, S, 2, D]
    candidate_post_embeddings=jnp.asarray(emb_table[cand_post_h]),     # [1, C, 2, D]
    candidate_author_embeddings=jnp.asarray(emb_table[cand_auth_h]),   # [1, C, 2, D]
)

# --- JIT-compile and run the forward pass ---
def forward(batch, embeddings):
    return model_config.make()(batch, embeddings)

forward_fn = hk.without_apply_rng(hk.transform(forward))

output = forward_fn.apply(params, batch, embeddings)
# output.logits:          [1, 64, 19]
# output.continuous_preds: [1, 64, 8]

probs = jax.nn.sigmoid(output.logits)   # [1, 64, 19]
print("Favorite probabilities for first 5 candidates:", probs[0, :5, 0])
```

### 7.3 Interpreting Scores

```python
from runners import ACTIONS, NEGATIVE_FEEDBACK_INDICES

# probs has shape [B, C, 19]
# ACTIONS is an ordered list of 19 action name strings

for action_idx, action_name in enumerate(ACTIONS):
    is_negative = action_idx in NEGATIVE_FEEDBACK_INDICES
    print(f"  [{action_idx:2d}] {action_name:<30} "
          f"mean={float(probs[0, :, action_idx].mean()):.4f}"
          f"{'  ← NEGATIVE FEEDBACK' if is_negative else ''}")

# Compute weighted composite score
p_fav   = probs[0, :, 0]   # favorite
p_reply = probs[0, :, 1]   # reply
p_rt    = probs[0, :, 2]   # repost
p_dwell = probs[0, :, 10]  # dwell

score = p_fav * 1.0 + p_reply * 0.5 + p_rt * 0.3 + p_dwell * 0.2
ranked = jnp.argsort(-score)

print("\nTop 5 candidates by composite score:")
for rank, idx in enumerate(ranked[:5]):
    print(f"  Rank {rank+1}: candidate {int(idx)}, score={float(score[idx]):.4f}")
```

### 7.4 Running the Full Pipeline

From the `phoenix/` directory with artifacts extracted:

```shell
# Extract the artifact archive
unzip artifacts/oss-phoenix-artifacts.zip -d artifacts/

# Run with default settings (top-200 retrieval, display top-30)
uv run run_pipeline.py --artifacts_dir artifacts/oss-phoenix-artifacts

# Retrieve more candidates, display more results
uv run run_pipeline.py \
    --artifacts_dir artifacts/oss-phoenix-artifacts \
    --top_k_retrieval 500 \
    --top_k_display 50

# Use a custom user history
uv run run_pipeline.py \
    --artifacts_dir artifacts/oss-phoenix-artifacts \
    --sequence_file my_sequence.json
```

The `example_sequence.json` format is:

```json
{
  "user_id": 12345678,
  "history": [
    {
      "post_id": 1867432198765432100,
      "author_id": 98765432,
      "actions": {
        "1": 1.0,
        "11": 1.0
      }
    }
  ]
}
```

Action indices follow the `ActionName` enum: `1` = favorite, `4` = reply, `5` = quote, `6` = repost, `11` = dwell, `13` = video quality view.

---

## Appendix: Key Files

| File | Purpose |
|------|---------|
| `grok.py` | Core transformer primitives: `TransformerConfig`, `Transformer`, `MHABlock`, `DenseBlock`, `DecoderLayer`, `RotaryEmbedding`, `RMSNorm`, `make_recsys_attn_mask` |
| `recsys_model.py` | Ranking model: `PhoenixModelConfig`, `PhoenixModel`, `RecsysBatch`, `RecsysEmbeddings`, embedding reduction functions |
| `recsys_retrieval_model.py` | Two-tower retrieval model: user and candidate tower, corpus ANN search |
| `runners.py` | Lifecycle management: `ModelRunner`, `RecsysInferenceRunner`, `RetrievalModelRunner`, checkpoint loading, `RankingOutput`, `ACTIONS` |
| `run_pipeline.py` | End-to-end demo: retrieval → ranking from exported artifacts |
| `run_ranker.py` | Standalone ranking demo using synthetic data |
| `run_retrieval.py` | Standalone retrieval demo using synthetic data |
| `test_recsys_model.py` | Unit tests for ranking model forward pass |
| `test_recsys_retrieval_model.py` | Unit tests for retrieval model forward pass |
