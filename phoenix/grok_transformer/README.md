# `phoenix/grok_transformer`

A self-contained JAX/Haiku transformer package extracted from the Phoenix
recommendation ranker.  The implementation is ported from the
[Grok-1 open-source release](https://github.com/xai-org/grok-1) by xAI and
adapted for recommendation-system inference.

You can use it **independently** of the recommendation system — just import
from `phoenix.grok_transformer` and call the transformer with any sequence of
embeddings.

---

## Public API

| Symbol | Description |
|---|---|
| `TransformerConfig` | Dataclass of model hyper-parameters; call `.make()` to get a `Transformer`. |
| `TransformerModel` | Alias for `Transformer` — prefer this name outside the recsys context. |
| `Transformer` | The full JAX/Haiku transformer stack. |
| `make_recsys_attn_mask` | Builds the candidate-independent attention mask for ranking inference. |
| `right_anchored_rope_positions` | Computes right-anchored RoPE positions for variable-length histories. |
| `layer_norm` | RMS normalisation convenience wrapper. |
| `TrainingState` | NamedTuple holding `params: hk.Params`. |
| `MHAOutput` | NamedTuple output of multi-head attention. |
| `DecoderOutput` | NamedTuple output of one decoder layer. |
| `TransformerOutput` | NamedTuple output of the full transformer stack. |

---

## Architecture

- **Grouped-Query Attention (GQA)**: `num_q_heads` query heads share
  `num_kv_heads` key/value heads.
- **RoPE positional embeddings**: applied per attention layer inside each
  `DecoderLayer`.
- **RMS normalisation**: all `LayerNorm` operations use RMS-only
  normalisation (no mean subtraction), matching the Grok-1 design.
- **SwiGLU FFN**: `FFN(x) = W₂ · (GELU(W₁ · x) ⊙ Wᵥ · x)`.
- **Recommendation attention mask**: when `candidate_start_offset` is set,
  each candidate attends only to the user+history prefix and itself — never to
  other candidates.

---

## Usage examples

### Standalone transformer (language model / generic sequence)

```python
import functools
import haiku as hk
import jax
import jax.numpy as jnp

from phoenix.grok_transformer import TransformerConfig, TransformerModel

# 1. Define the model config
config = TransformerConfig(
    emb_size=256,
    key_size=64,
    num_q_heads=4,
    num_kv_heads=4,
    num_layers=2,
    widening_factor=4.0,
)

# 2. Wrap in hk.transform
def forward(embeddings, mask):
    model = config.make()  # returns a TransformerModel (Transformer) Haiku module
    return model(embeddings, mask)

transformed = hk.transform(forward)

# 3. Initialise parameters
rng = jax.random.PRNGKey(0)
batch_size, seq_len, emb_size = 2, 16, 256
embeddings = jnp.zeros((batch_size, seq_len, emb_size))
mask = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)

params = transformed.init(rng, embeddings, mask)

# 4. Run inference
output = transformed.apply(params, rng, embeddings, mask)
print(output.embeddings.shape)  # (2, 16, 256)
```

### Recommendation ranking (candidate-independent scoring)

```python
from phoenix.grok_transformer import (
    TransformerConfig,
    TransformerModel,
    make_recsys_attn_mask,
)

# Sequence layout: [user_token, history_tokens..., candidate_tokens...]
num_history = 128
num_candidates = 32
seq_len = 1 + num_history + num_candidates
candidate_start_offset = 1 + num_history  # where candidates begin

config = TransformerConfig(
    emb_size=256, key_size=64, num_q_heads=4, num_kv_heads=4, num_layers=2
)

def forward(embeddings, mask):
    model = config.make()
    # Pass candidate_start_offset to activate independent-candidate attention
    return model(embeddings, mask, candidate_start_offset=candidate_start_offset)

transformed = hk.transform(forward)

batch_size = 4
embeddings = jnp.zeros((batch_size, seq_len, 256))
mask = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)

params = transformed.init(jax.random.PRNGKey(0), embeddings, mask)
output = transformed.apply(params, jax.random.PRNGKey(1), embeddings, mask)

# Extract per-candidate output embeddings for downstream scoring
candidate_embeddings = output.embeddings[:, candidate_start_offset:, :]
print(candidate_embeddings.shape)  # (4, 32, 256)
```

### Loading pre-trained checkpoints

```python
import pickle
from phoenix.grok_transformer import TransformerConfig, TrainingState

# Load the checkpoint produced by run_pipeline.py
with open("phoenix/artifacts/mini_phoenix_checkpoint.pkl", "rb") as f:
    state: TrainingState = pickle.load(f)

# state.params is a standard hk.Params dict ready for transformed.apply(...)
```

---

## File layout

```
phoenix/grok_transformer/
├── __init__.py   # Re-exports the public API
├── model.py      # Full transformer implementation (TransformerConfig, Transformer, …)
└── README.md     # This file
```

The `phoenix/recsys_model.py` module imports `TransformerConfig`, `Transformer`,
`layer_norm`, and `right_anchored_rope_positions` from this package.

---

## Dependencies

| Package | Purpose |
|---|---|
| `jax` | Array operations and JIT compilation |
| `jax.numpy` | NumPy-compatible array API on accelerators |
| `dm-haiku` | Haiku neural-network library (module system, parameter management) |

Install with:

```bash
pip install jax jaxlib dm-haiku
```

See `phoenix/pyproject.toml` for the pinned versions used in this repository.
