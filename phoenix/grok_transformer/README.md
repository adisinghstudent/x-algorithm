# grok_transformer

A self-contained, reusable implementation of the Grok transformer architecture,
ported from the [Grok-1 open-source release](https://github.com/xai-org/grok-1)
and adapted for recommendation-system use cases inside the Phoenix ranking
pipeline.

The package can also be used **outside** the recommendation system as a
general-purpose transformer backbone, since the only hard dependency beyond
standard scientific Python is [dm-haiku](https://github.com/google-deepmind/dm-haiku).

---

## Contents

| Module | What it contains |
|---|---|
| `model.py` | All Haiku modules: `TransformerConfig`, `Transformer`, `DecoderLayer`, `DenseBlock`, `MHABlock`, `MultiHeadAttention`, `RotaryEmbedding`, `Linear`, `RMSNorm` |
| `inference.py` | Pure JAX inference helpers: `make_recsys_attn_mask`, `right_anchored_rope_positions` |
| `__init__.py` | Flat public re-export of everything above |

---

## Quick Start

### 1 — Standalone causal language model

```python
import jax
import jax.numpy as jnp
import haiku as hk

from grok_transformer import TransformerConfig, Transformer, TransformerOutput

# Define a small transformer.
config = TransformerConfig(
    emb_size=256,
    key_size=64,
    num_q_heads=4,
    num_kv_heads=4,
    num_layers=2,
    widening_factor=4.0,
)

def forward(embeddings: jax.Array, mask: jax.Array) -> TransformerOutput:
    model = config.make()          # instantiate inside hk.transform
    return model(embeddings, mask) # standard causal masking

transformed = hk.without_apply_rng(hk.transform(forward))

# Random inputs: batch=2, seq_len=16, emb_size=256
rng = jax.random.PRNGKey(0)
B, T, D = 2, 16, 256
embeddings = jax.random.normal(rng, (B, T, D))
mask = jnp.ones((B, T), dtype=jnp.bool_)

params = transformed.init(rng, embeddings, mask)
output = transformed.apply(params, embeddings, mask)

print(output.embeddings.shape)  # (2, 16, 256)
```

### 2 — Recommendation system mode (candidate isolation)

In this mode every candidate token attends to all user/history tokens and to
itself, but **not** to other candidates.  This lets the model score all
candidates in a single forward pass while keeping each score independent.

```python
from grok_transformer import TransformerConfig, make_recsys_attn_mask

config = TransformerConfig(
    emb_size=256,
    key_size=64,
    num_q_heads=4,
    num_kv_heads=4,
    num_layers=2,
)

# Sequence layout: [user_token | 8 history tokens | 4 candidate tokens]
num_candidates = 4
history_len = 8
candidate_start = 1 + history_len  # 9

def forward(embeddings, mask):
    model = config.make()
    return model(
        embeddings,
        mask,
        candidate_start_offset=candidate_start,
    )

transformed = hk.without_apply_rng(hk.transform(forward))

B, T, D = 2, 1 + history_len + num_candidates, 256
rng = jax.random.PRNGKey(1)
embeddings = jax.random.normal(rng, (B, T, D))
mask = jnp.ones((B, T), dtype=jnp.bool_)

params = transformed.init(rng, embeddings, mask)
output = transformed.apply(params, embeddings, mask)

# Only the candidate slice of the output is used for scoring.
candidate_embeddings = output.embeddings[:, candidate_start:, :]
print(candidate_embeddings.shape)  # (2, 4, 256)
```

### 3 — Inspect the attention mask directly

```python
from grok_transformer import make_recsys_attn_mask

mask = make_recsys_attn_mask(seq_len=5, candidate_start_offset=3)
print(mask[0, 0])
# [[1. 0. 0. 0. 0.]   <- user token: sees only itself
#  [1. 1. 0. 0. 0.]   <- history 0: causal
#  [1. 1. 1. 0. 0.]   <- history 1: causal
#  [1. 1. 1. 1. 0.]   <- candidate 0: sees user+history+self, NOT cand 1
#  [1. 1. 1. 0. 1.]]  <- candidate 1: sees user+history+self, NOT cand 0
```

### 4 — Right-anchored RoPE positions

Use this when the history window is left-padded so that the most-recent token
always receives the same position index regardless of how much history is
present.

```python
from grok_transformer import right_anchored_rope_positions

# Batch of 2, sequence length 6: [user, h0, h1, h2, cand0, cand1]
# Second example has the first history slot padded (zero).
padding_mask = jnp.array([
    [True, True,  True,  True,  True,  True],
    [True, False, True,  True,  True,  True],
], dtype=jnp.bool_)

positions = right_anchored_rope_positions(
    padding_mask,
    history_seq_len=3,
    num_user_prefix_tokens=1,
)
print(positions)
# [[0. 1. 2. 3. 4. 4.]   <- full history: sequential positions
#  [0. 0. 2. 3. 4. 4.]]  <- one slot padded: position 1 skipped, clamped at 4
```

---

## Key Design Decisions

**Zero-initialised parameters** — both `Linear` and `RMSNorm` initialise all
parameters to zero.  This matches the Grok-1 checkpoint convention where the
model learns from a pre-trained starting point rather than random
initialisation.

**Grouped-query attention (GQA)** — `num_kv_heads` can be smaller than
`num_q_heads` to reduce the memory footprint of the key/value cache.

**Tanh-capped attention logits** — attention logits are capped at ±30 via
`tanh` before the softmax to prevent instability at large sequence lengths.

**SwiGLU FFN** — the feed-forward block uses a gated activation (two parallel
projections multiplied element-wise) rather than a standard `ReLU` MLP.

---

## Integration with Phoenix

`recsys_model.py` imports `TransformerConfig`, `Transformer`, `layer_norm`,
and `right_anchored_rope_positions` from this package.  The original flat
module `grok.py` is kept as a backward-compatibility shim and re-exports
everything from here so that existing callers see no breakage.
