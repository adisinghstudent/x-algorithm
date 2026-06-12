# `grok_transformer` — Standalone Grok-based Transformer Package

This package provides a clean, self-contained Python API for the Grok-based
decoder-only transformer used inside the Phoenix recommendation system.  It is
ported from the [Grok-1 open-source release](https://github.com/xai-org/grok-1)
by xAI and adapted here for recommendation-system inference.

You can use it **independently of Phoenix** — it has no dependency on
`recsys_model.py` or any other recommendation-system code.

---

## Architecture overview

```
TransformerConfig
    └── .make() → Transformer (hk.Module)
                    └── N × DecoderLayer
                              ├── MHABlock (MultiHeadAttention + RoPE)
                              └── DenseBlock (SwiGLU FFN)
```

Key design choices:

| Feature | Detail |
|---|---|
| Positional encoding | Rotary (RoPE), optionally right-anchored for variable-length history |
| Attention | Grouped-query (GQA): `num_q_heads` queries per `num_kv_heads` KV pairs |
| Normalisation | RMS norm (zero-init scale), pre-norm architecture |
| FFN | SwiGLU: `Linear(GELU(W₁·x) ⊙ Wᵥ·x)` |
| Attention masking | Causal (default) **or** recommendation-system (candidates independent) |

---

## Installation / requirements

```bash
pip install jax jaxlib dm-haiku
```

The package lives at `phoenix/grok_transformer/` and is importable as
`grok_transformer` when your working directory is `phoenix/` (or when
`phoenix/` is on `PYTHONPATH`).

---

## Quick-start example

```python
import jax
import jax.numpy as jnp
from grok_transformer import TransformerConfig, run_transformer

# 1. Define the model configuration.
config = TransformerConfig(
    emb_size=256,       # hidden / embedding dimension
    key_size=64,        # per-head key/query dimension
    num_q_heads=4,      # query heads (GQA)
    num_kv_heads=4,     # key-value heads (set < num_q_heads for MQA/GQA)
    num_layers=2,       # transformer depth
    widening_factor=4.0,  # FFN intermediate width multiplier (default)
)

# 2. Create a dummy batch.
B, T, D = 2, 10, 256
embeddings   = jax.random.normal(jax.random.PRNGKey(0), (B, T, D))
padding_mask = jnp.ones((B, T), dtype=jnp.bool_)   # all positions valid

# 3. Run the transformer (handles hk.transform internally).
output = run_transformer(config, embeddings, padding_mask, seed=0)
print(output.embeddings.shape)  # (2, 10, 256)
```

---

## Recommendation-system attention mask

When scoring post candidates for a user, pass `candidate_start_offset` so that
each candidate attends only to the user+history prefix and to itself:

```python
from grok_transformer import TransformerConfig, make_recsys_attn_mask
import haiku as hk
import jax
import jax.numpy as jnp

config = TransformerConfig(
    emb_size=256, key_size=64, num_q_heads=4, num_kv_heads=4, num_layers=2,
)

B         = 1
hist_len  = 8   # history tokens
n_cands   = 4   # candidate tokens
seq_len   = 1 + hist_len + n_cands   # 1 user token + history + candidates
D         = 256

embeddings   = jax.random.normal(jax.random.PRNGKey(1), (B, seq_len, D))
padding_mask = jnp.ones((B, seq_len), dtype=jnp.bool_)
candidate_start_offset = 1 + hist_len   # where candidates begin

def forward(emb, msk):
    return config.make()(emb, msk, candidate_start_offset=candidate_start_offset)

transformed = hk.without_apply_rng(hk.transform(forward))
params  = transformed.init(jax.random.PRNGKey(0), embeddings, padding_mask)
output  = transformed.apply(params, embeddings, padding_mask)

# Extract per-candidate representations.
candidate_embeddings = output.embeddings[:, candidate_start_offset:, :]
print(candidate_embeddings.shape)  # (1, 4, 256)
```

---

## Right-anchored RoPE positions

For variable-length history (many earlier slots padded), use
`right_anchored_rope_positions` so the most-recent history token always gets
the same RoPE position:

```python
from grok_transformer import right_anchored_rope_positions
import jax.numpy as jnp

# B=1, T=10 sequence; first 3 history slots are padding.
padding_mask = jnp.array([[1, 0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=jnp.bool_)

positions = right_anchored_rope_positions(
    padding_mask,
    history_seq_len=8,        # slots 1..8 are history
    num_user_prefix_tokens=1, # slot 0 is the user token
)
print(positions)
```

---

## Public API reference

| Symbol | Module | Description |
|---|---|---|
| `TransformerConfig` | `config` | Hyperparameter dataclass |
| `TransformerModel` / `Transformer` | `model` | The Haiku transformer module |
| `TransformerOutput` | `model` | Forward-pass output container |
| `make_recsys_attn_mask` | `masks` | Rec-system attention mask builder |
| `right_anchored_rope_positions` | `masks` | Right-anchored RoPE positions |
| `run_transformer` | `inference` | Single-shot forward-pass helper |
| `init_transformer_params` | `inference` | Parameter initialiser (no forward pass) |
| `DecoderLayer`, `MHABlock`, `DenseBlock` | `model` | Sub-modules for advanced use |
| `MultiHeadAttention`, `RotaryEmbedding` | `model` | Attention primitives |
| `Linear`, `RMSNorm` | `model` | Base neural-network primitives |
| `ffn_size`, `layer_norm`, `hk_rms_norm` | `model` | Utility functions |

---

## Relationship to `phoenix/grok.py`

`phoenix/grok.py` is kept as a **backward-compatibility shim** that
re-exports everything from this package.  New code should import from
`grok_transformer` directly.
