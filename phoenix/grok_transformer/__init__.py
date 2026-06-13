# Copyright 2026 X.AI Corp.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""grok_transformer — a self-contained Grok-based transformer package.

This package exports the public API for the Grok transformer implementation
that powers the Phoenix ranking model.  It is deliberately decoupled from the
recommendation-system embedding pipeline so the transformer can be imported and
used standalone for other tasks such as fine-tuning, distillation, or
experimentation.

Public API
----------
Configuration:

    TransformerConfig
        Dataclass that holds all hyperparameters for the transformer stack
        and provides a ``make()`` factory method.

Core model:

    TransformerModel
        Alias for :class:`~grok_transformer.model.Transformer`, the full
        ``num_layers``-deep decoder stack.

Inference utilities:

    make_recsys_attn_mask
        Build the custom attention mask for recommendation-system inference
        where each candidate attends to user+history context and itself only.

    right_anchored_rope_positions
        Compute right-anchored RoPE position indices for padded history
        sequences.

Named-tuple outputs:

    TransformerOutput
    DecoderOutput
    MHAOutput
    TrainingState

Example
-------
See ``README.md`` in this directory for a complete usage example.

Quick start::

    import haiku as hk
    import jax
    import jax.numpy as jnp
    from grok_transformer import TransformerConfig

    config = TransformerConfig(
        emb_size=256,
        key_size=64,
        num_q_heads=4,
        num_kv_heads=4,
        num_layers=2,
    )

    def forward(embeddings, mask):
        return config.make()(embeddings, mask)

    init, apply = hk.transform(forward)
    rng = jax.random.PRNGKey(0)
    B, T, D = 2, 16, 256
    embeddings = jnp.zeros((B, T, D))
    mask = jnp.ones((B, T), dtype=jnp.bool_)
    params = init(rng, embeddings, mask)
    output = apply(params, rng, embeddings, mask)
    # output.embeddings has shape (2, 16, 256)
"""

from grok_transformer.inference import (  # noqa: F401
    make_recsys_attn_mask,
    right_anchored_rope_positions,
)
from grok_transformer.model import (  # noqa: F401
    DecoderLayer,
    DecoderOutput,
    DenseBlock,
    Linear,
    MHABlock,
    MHAOutput,
    RMSNorm,
    RotaryEmbedding,
    MultiHeadAttention,
    Transformer,
    TransformerConfig,
    TransformerOutput,
    TrainingState,
    ffn_size,
    hk_rms_norm,
    layer_norm,
    rotate_half,
)

# Alias: TransformerModel is the friendlier public name for the Transformer class.
TransformerModel = Transformer

__all__ = [
    # Config
    "TransformerConfig",
    # Model
    "TransformerModel",
    "Transformer",
    # Inference utilities
    "make_recsys_attn_mask",
    "right_anchored_rope_positions",
    # Named tuple outputs
    "TransformerOutput",
    "DecoderOutput",
    "MHAOutput",
    "TrainingState",
    # Building blocks (for advanced use)
    "DecoderLayer",
    "DenseBlock",
    "MHABlock",
    "MultiHeadAttention",
    "RotaryEmbedding",
    "RMSNorm",
    "Linear",
    # Utility functions
    "ffn_size",
    "hk_rms_norm",
    "layer_norm",
    "rotate_half",
]
