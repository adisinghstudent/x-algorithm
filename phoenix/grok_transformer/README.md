# grok_transformer

Grok transformer architecture package.  This package refactors the original
`grok.py` module into focused submodules while preserving all existing logic
exactly.

## Submodules

| Module | Contents |
|--------|----------|
| `config.py` | `TransformerConfig` dataclass |
| `layers.py` | `Linear`, `RMSNorm`, `RotaryEmbedding`, `MultiHeadAttention`, `MHABlock`, `DenseBlock`, `DecoderLayer`, output NamedTuples, helper functions |
| `model.py` | `Transformer`, `TrainingState`, `make_recsys_attn_mask`, `right_anchored_rope_positions`, `layer_norm` |
| `inference.py` | `run_inference` — high-level inference helper |

## Quick start

### Build a model with `hk.transform`

```python
import haiku as hk
import jax
import jax.numpy as jnp
from grok_transformer import TransformerConfig, TransformerOutput

# 1. Define the model configuration.
config = TransformerConfig(
    emb_size=512,
    key_size=64,
    num_q_heads=8,
    num_kv_heads=8,
    num_layers=6,
    widening_factor=4.0,
    attn_output_multiplier=1.0,
)

# 2. Wrap the forward pass with hk.transform.
def forward(embeddings, mask):
    transformer = config.make()
    return transformer(embeddings, mask)

transformed = hk.transform(forward)

# 3. Initialise parameters.
rng = jax.random.PRNGKey(42)
batch_size, seq_len, emb_size = 2, 16, 512

embeddings = jnp.zeros((batch_size, seq_len, emb_size))
mask = jnp.ones((batch_size, seq_len), dtype=bool)

params = transformed.init(rng, embeddings, mask)

# 4. Run a forward pass.
output: TransformerOutput = transformed.apply(params, rng, embeddings, mask)
print(output.embeddings.shape)  # (2, 16, 512)
```

### Run inference with pretrained params

```python
from grok_transformer import run_inference

output = run_inference(params, embeddings, mask, config)
print(output.embeddings.shape)  # (2, 16, 512)
```

### Recommendation-system inference (candidate scoring)

```python
from grok_transformer import run_inference, make_recsys_attn_mask

# Suppose the first 10 tokens are user + history, positions 10–15 are
# candidates to be scored independently.
output = run_inference(params, embeddings, mask, config, candidate_start_offset=10)
```

### Custom RoPE positions (right-anchored history)

```python
from grok_transformer import right_anchored_rope_positions, run_inference
import jax.numpy as jnp

positions = right_anchored_rope_positions(
    padding_mask=mask,
    history_seq_len=8,
    num_user_prefix_tokens=2,
)

# Pass positions directly via hk.transform if needed for custom usage.
```

## Backward compatibility

The original `grok.py` module has been converted into a thin compatibility
shim.  Existing code that does `from grok import ...` continues to work
unchanged.  New code should import from `grok_transformer` directly.
