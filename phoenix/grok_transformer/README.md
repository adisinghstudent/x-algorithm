# grok_transformer

A self-contained package containing the Grok-based transformer implementation
used by the Phoenix ranking model.  It is extracted from `phoenix/grok.py` so
that the transformer can be imported and used independently of the
recommendation-system embedding pipeline.

## Package layout

```
phoenix/grok_transformer/
├── __init__.py      # Public API re-exports
├── model.py         # TransformerConfig, Transformer, and all building blocks
├── inference.py     # make_recsys_attn_mask, right_anchored_rope_positions
└── README.md        # This file
```

## Public API

| Symbol | Module | Description |
|---|---|---|
| `TransformerConfig` | `model` | Hyperparameter dataclass with `make()` factory |
| `TransformerModel` | `__init__` | Alias for `Transformer` (friendlier public name) |
| `Transformer` | `model` | Full decoder stack (`hk.Module`) |
| `make_recsys_attn_mask` | `inference` | Recommendation-system attention mask |
| `right_anchored_rope_positions` | `inference` | Right-anchored RoPE positions |
| `TransformerOutput` | `model` | Named tuple: `embeddings` |
| `TrainingState` | `model` | Named tuple: `params` |

## Requirements

```
jax >= 0.4
dm-haiku >= 0.0.12
```

Dependencies are declared in `phoenix/pyproject.toml`.

## Usage examples

### 1. Basic forward pass

```python
import haiku as hk
import jax
import jax.numpy as jnp
from grok_transformer import TransformerConfig

# Define a small model
config = TransformerConfig(
    emb_size=256,
    key_size=64,
    num_q_heads=4,
    num_kv_heads=4,   # same as num_q_heads → standard MHA
    num_layers=2,
    widening_factor=4.0,
)


def forward(embeddings: jax.Array, mask: jax.Array) -> jax.Array:
    """Run a transformer forward pass and return output embeddings."""
    transformer = config.make()
    output = transformer(embeddings, mask)
    return output.embeddings


init_fn, apply_fn = hk.transform(forward)

B, T, D = 2, 16, 256
rng = jax.random.PRNGKey(0)
embeddings = jax.random.normal(rng, (B, T, D), dtype=jnp.bfloat16)
mask = jnp.ones((B, T), dtype=jnp.bool_)

params = init_fn(rng, embeddings, mask)
output_embeddings = apply_fn(params, rng, embeddings, mask)
print(output_embeddings.shape)  # (2, 16, 256)
```

### 2. Recommendation-system inference with candidate masking

In the Phoenix ranking pipeline each forward pass processes a batch of
`(user context + history + candidates)` simultaneously.  The
`candidate_start_offset` argument activates a custom attention mask that
prevents candidates from cross-attending to each other while still giving
each candidate access to the full user+history context.

```python
import haiku as hk
import jax
import jax.numpy as jnp
from grok_transformer import TransformerConfig, make_recsys_attn_mask

config = TransformerConfig(
    emb_size=256, key_size=64, num_q_heads=4, num_kv_heads=4, num_layers=2
)


def forward_recsys(
    embeddings: jax.Array,
    mask: jax.Array,
    candidate_start_offset: int,
) -> jax.Array:
    transformer = config.make()
    output = transformer(embeddings, mask, candidate_start_offset=candidate_start_offset)
    return output.embeddings


init_fn, apply_fn = hk.transform(forward_recsys)

B = 4
num_user_tokens = 1
num_history_tokens = 128
num_candidates = 32
T = num_user_tokens + num_history_tokens + num_candidates
D = 256

rng = jax.random.PRNGKey(42)
embeddings = jax.random.normal(rng, (B, T, D), dtype=jnp.bfloat16)
mask = jnp.ones((B, T), dtype=jnp.bool_)
candidate_start_offset = num_user_tokens + num_history_tokens

params = init_fn(rng, embeddings, mask, candidate_start_offset)
output = apply_fn(params, rng, embeddings, mask, candidate_start_offset)
# Candidate embeddings are output[:, candidate_start_offset:, :]
candidate_embeddings = output[:, candidate_start_offset:, :]
print(candidate_embeddings.shape)  # (4, 32, 256)
```

### 3. Inspecting the attention mask directly

```python
import numpy as np
from grok_transformer import make_recsys_attn_mask

# Sequence: [user, h1, h2, c1, c2, c3]
mask = make_recsys_attn_mask(seq_len=6, candidate_start_offset=3)
print(np.array(mask[0, 0]).astype(int))
# [[1 0 0 0 0 0]
#  [1 1 0 0 0 0]
#  [1 1 1 0 0 0]
#  [1 1 1 1 0 0]   <- c1: user+history + self
#  [1 1 1 0 1 0]   <- c2: user+history + self
#  [1 1 1 0 0 1]]  <- c3: user+history + self
```

### 4. Using grouped-query attention (GQA)

Set `num_kv_heads` to a divisor of `num_q_heads` to enable GQA, reducing
key/value memory at large batch sizes:

```python
config = TransformerConfig(
    emb_size=512,
    key_size=64,
    num_q_heads=8,
    num_kv_heads=2,   # 4× GQA compression
    num_layers=4,
)
```

### 5. Right-anchored RoPE for padded history

When history tokens are left-padded (older tokens dropped first), use
`right_anchored_rope_positions` to keep the RoPE encoding of recent tokens
stable:

```python
import jax.numpy as jnp
from grok_transformer import right_anchored_rope_positions

# 1 user token, 4 history slots, 3 candidate slots; first 2 history padded
padding_mask = jnp.array([[True, False, False, True, True, True, True, True]])
positions = right_anchored_rope_positions(
    padding_mask, history_seq_len=4, num_user_prefix_tokens=1
)
```

Pass `positions` to the transformer via a wrapper:

```python
def forward_with_positions(embeddings, mask, positions):
    output = config.make()(embeddings, mask, positions=positions)
    return output.embeddings
```

## Relationship to `grok.py`

`phoenix/grok.py` is now a thin backward-compatibility shim that re-exports
everything from this package.  All new code should import from
`grok_transformer` directly.

```python
# Preferred — import from the package
from grok_transformer import TransformerConfig, TransformerModel

# Legacy — still works via the shim
from grok import TransformerConfig, Transformer
```
