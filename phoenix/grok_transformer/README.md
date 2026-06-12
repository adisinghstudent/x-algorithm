# grok_transformer

A self-contained Grok-based transformer package extracted from the Phoenix
recommendation system.  It can be used independently of the recommendation
pipeline for any sequence modelling task that requires a compact, JAX-native
transformer.

The implementation is ported from the
[Grok-1 open-source release](https://github.com/xai-org/grok-1) by xAI and
adapted for recommendation-system inference (see [Attention mask](#attention-mask)).

---

## Quick start

### Standard causal language modelling

```python
import haiku as hk
import jax
import jax.numpy as jnp

from grok_transformer import TransformerConfig, TransformerModel

# 1. Define the architecture
cfg = TransformerConfig(
    emb_size=256,
    key_size=64,
    num_q_heads=4,
    num_kv_heads=4,   # set < num_q_heads for grouped-query attention
    num_layers=2,
    widening_factor=2.0,
    attn_output_multiplier=0.125,
)

# 2. Wrap in hk.transform
def forward(embeddings, mask):
    return cfg.make()(embeddings, mask)

fn = hk.without_apply_rng(hk.transform(forward))

# 3. Initialise params
rng = jax.random.PRNGKey(0)
B, T, D = 2, 16, 256
embeddings = jnp.ones((B, T, D))
mask = jnp.ones((B, T), dtype=bool)

params = fn.init(rng, embeddings, mask)

# 4. Run inference
output = fn.apply(params, embeddings, mask)
print(output.embeddings.shape)  # (2, 16, 256)
```

### Recommendation-system inference (stateless helper)

```python
from grok_transformer import TransformerConfig, run_transformer

cfg = TransformerConfig(emb_size=256, key_size=64, num_q_heads=4,
                        num_kv_heads=4, num_layers=2)

# … load params from checkpoint …
output = run_transformer(
    config=cfg,
    params=params,
    embeddings=embeddings,
    mask=mask,
    candidate_start_offset=5,   # positions >= 5 are candidates
)
candidate_embeddings = output.embeddings[:, 5:, :]
```

### Right-anchored RoPE positions

When history is left-padded (variable-length), pass custom positions to keep
the most-recent history token at a fixed coordinate:

```python
from grok_transformer import TransformerConfig, right_anchored_rope_positions

positions = right_anchored_rope_positions(
    padding_mask=mask,
    history_seq_len=128,
    num_user_prefix_tokens=1,
)

output = fn.apply(params, embeddings, mask, positions=positions)
```

---

## Attention mask

By default the transformer uses a **standard causal mask** (lower-triangular).

Pass `candidate_start_offset` to switch to the **recommendation-system mask**:

| Token range | Can attend to |
|-------------|---------------|
| `[0, offset)` – user + history | Any earlier token (causal) |
| `[offset, T)` – candidates | User + history prefix, and itself only |

This lets every candidate be scored independently against the same user
context in a single forward pass, which is crucial for efficient ranking.

---

## Package layout

```
grok_transformer/
├── __init__.py          Public API re-exports
├── _config.py           TransformerConfig dataclass
├── _transformer.py      Haiku modules (Transformer, layers, attention, RoPE, …)
├── _inference.py        run_transformer(), right_anchored_rope_positions()
├── _training.py         TrainingState NamedTuple
└── README.md            This file
```

---

## Public API summary

| Symbol | Kind | Description |
|--------|------|-------------|
| `TransformerConfig` | dataclass | Hyper-parameters; `.make()` returns the Haiku module |
| `TransformerModel` | Haiku module | The transformer (alias for `Transformer`) |
| `run_transformer` | function | Stateless inference: apply params to embeddings |
| `right_anchored_rope_positions` | function | Compute RoPE positions for padded histories |
| `TrainingState` | NamedTuple | Holds `params` for checkpointing |
| `TransformerOutput` | NamedTuple | Output of `TransformerModel.__call__` |
| `MHAOutput` | NamedTuple | Output of `MultiHeadAttention.__call__` |
| `DecoderOutput` | NamedTuple | Output of `DecoderLayer.__call__` |
| `layer_norm` | function | `hk_rms_norm` re-exported for external use |
| `make_recsys_attn_mask` | function | Build the recommendation-system attention mask directly |
