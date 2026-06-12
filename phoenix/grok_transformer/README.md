# Grok Transformer Package

A standalone transformer implementation ported from Grok-1 for recommendation
system use. The package refactors the original monolithic `grok.py` into focused
modules that are easier to read, test, and extend independently.

---

## Package Structure

```
phoenix/grok_transformer/
├── __init__.py     – public API re-exports
├── config.py       – TransformerConfig dataclass and TrainingState NamedTuple
├── attention.py    – make_recsys_attn_mask and right_anchored_rope_positions
├── layers.py       – all neural-network layers (Linear, RMSNorm,
│                     RotaryEmbedding, MultiHeadAttention, MHABlock,
│                     DenseBlock, DecoderLayer) plus output NamedTuples
│                     and helper functions (ffn_size, hk_rms_norm, rotate_half)
├── model.py        – Transformer class and layer_norm helper
├── inference.py    – run_transformer convenience wrapper
└── README.md       – this file
```

---

## Usage Example

```python
import jax
import jax.numpy as jnp
import haiku as hk

from phoenix.grok_transformer import (
    TransformerConfig,
    TransformerModel,   # alias for Transformer
    layer_norm,
)

# 1. Define the architecture.
config = TransformerConfig(
    emb_size=512,
    key_size=64,
    num_q_heads=8,
    num_kv_heads=8,
    num_layers=6,
    widening_factor=4.0,
    attn_output_multiplier=1.0,
)

# 2. Build a Haiku-transformed forward function.
def forward(embeddings, mask):
    model = config.make()          # returns a TransformerModel instance
    out = model(embeddings, mask)
    return layer_norm(out.embeddings)

transformed = hk.transform(forward)

# 3. Initialise parameters.
rng = jax.random.PRNGKey(42)
batch_size, seq_len, emb_size = 2, 32, 512
embeddings = jnp.zeros((batch_size, seq_len, emb_size), dtype=jnp.bfloat16)
mask       = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)

params = transformed.init(rng, embeddings, mask)

# 4. Run inference.
output_embeddings = transformed.apply(params, rng, embeddings, mask)
print(output_embeddings.shape)  # (2, 32, 512)

# 5. Recommendation-system mode: score candidates independently.
candidate_start = 9  # first 9 tokens are user + history context

def forward_recsys(embeddings, mask):
    model = config.make()
    return model(embeddings, mask, candidate_start_offset=candidate_start)

transformed_recsys = hk.transform(forward_recsys)
params_recsys = transformed_recsys.init(rng, embeddings, mask)
out_recsys = transformed_recsys.apply(params_recsys, rng, embeddings, mask)
```

For a one-liner convenience wrapper that handles the `hk.transform` boilerplate
see `inference.run_transformer`.

---

## Key Concepts

### Recommendation System Attention Mask

Standard causal attention allows every token to attend to all previous tokens.
For recommendation ranking we want to score *N* candidates in a single forward
pass without letting candidates influence each other.

`make_recsys_attn_mask(seq_len, candidate_start_offset)` builds a
`[1, 1, seq_len, seq_len]` mask where:

- Tokens `0 … candidate_start_offset-1` (user profile + interaction history):
  standard causal lower-triangular attention.
- Tokens `candidate_start_offset … seq_len-1` (candidates): each token can
  attend to all history tokens and to itself, but **not** to any other
  candidate.

This keeps candidate scores independent of each other while still conditioning
on the full user context, which is the correct inductive bias for pointwise
ranking.

### Right-Anchored RoPE Positions

Rotary Position Embeddings (RoPE) encode relative distance between tokens via
angular rotations.  In a padded sequence the most-recent history item's
position shifts every time a padding token is prepended, which changes the
effective distance between the latest history and the query token.

`right_anchored_rope_positions(padding_mask, history_seq_len,
num_user_prefix_tokens)` computes positions such that the **last real history
token always receives the same fixed position index** (`history_end - 1`),
regardless of how many earlier history slots are empty.  Older history tokens
count upward from the right anchor; candidate tokens are all assigned position
`history_end` so they appear equidistant from the context.  Padded positions
receive index 0 and are masked out by the attention mask anyway.

This anchoring makes the model's distance-based attention weights invariant to
left-padding in the history segment, improving generalisation at variable
history lengths.
