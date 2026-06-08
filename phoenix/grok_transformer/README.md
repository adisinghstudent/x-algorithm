# grok_transformer

A standalone, importable JAX/Haiku package containing the Grok decoder-only
transformer core extracted from `phoenix/grok.py`.

Use this package when you need the transformer outside the Phoenix
recommendation-system context — for example for language modelling,
fine-tuning experiments, or building new retrieval/ranking models.

---

## Quick start

```python
import functools
import haiku as hk
import jax
import jax.numpy as jnp

from grok_transformer import TransformerConfig, Transformer, layer_norm

# 1.  Define the model configuration
config = TransformerConfig(
    emb_size=256,
    key_size=32,
    num_q_heads=4,
    num_kv_heads=4,   # set < num_q_heads for grouped-query attention
    num_layers=2,
    widening_factor=4.0,
)

# 2.  Wrap the forward pass with hk.transform
def forward(tokens: jax.Array, mask: jax.Array) -> jax.Array:
    """Embed, run transformer, apply final layer norm, return logits."""
    transformer = config.make()          # returns a Transformer hk.Module
    out = transformer(tokens, mask)      # TransformerOutput(embeddings=[B,T,D])
    return layer_norm(out.embeddings)    # [B, T, D]

model = hk.transform(forward)

# 3.  Initialise parameters
rng = jax.random.PRNGKey(0)
batch_size, seq_len = 2, 16
tokens = jnp.zeros((batch_size, seq_len, config.emb_size), dtype=jnp.bfloat16)
mask   = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)

params = model.init(rng, tokens, mask)

# 4.  Run inference
output = model.apply(params, rng, tokens, mask)
print(output.shape)   # (2, 16, 256)
```

---

## Recommendation-system (recsys) mode

When `candidate_start_offset` is provided the transformer switches to a
recsys attention mask where each candidate attends to the full
user+history prefix *and itself*, but **not** to other candidates.  This
lets a batch of candidates be scored in a single forward pass:

```python
from grok_transformer import (
    TransformerConfig,
    make_recsys_attn_mask,
    right_anchored_rope_positions,
)

config = TransformerConfig(
    emb_size=256, key_size=32,
    num_q_heads=4, num_kv_heads=4, num_layers=2,
)

def recsys_forward(embeddings, mask, candidate_start_offset):
    transformer = config.make()
    positions = right_anchored_rope_positions(
        mask,
        history_seq_len=128,
        num_user_prefix_tokens=1,
    )
    out = transformer(
        embeddings,
        mask,
        candidate_start_offset=candidate_start_offset,
        positions=positions,
    )
    return out.embeddings
```

---

## Package layout

```
grok_transformer/
├── __init__.py        # Public API re-exports
├── config.py          # TransformerConfig, TrainingState
├── layers.py          # Linear, RMSNorm, RotaryEmbedding, output tuples, helpers
├── attention.py       # MultiHeadAttention, MHABlock, DenseBlock, DecoderLayer
├── transformer.py     # Transformer stack, layer_norm helper
├── inference.py       # make_recsys_attn_mask, right_anchored_rope_positions
└── README.md          # This file
```

---

## Dependencies

The package requires the same dependencies as the parent `phoenix` project
(see `pyproject.toml`):

- `jax >= 0.8.1`
- `dm-haiku >= 0.0.13`
- `numpy >= 1.26.4`
