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

"""``grok_transformer`` — a clean, standalone Grok-based transformer package.

This package extracts the transformer implementation originally in
``phoenix/grok.py`` into a self-contained module with a clean public API.
It can be imported directly from any context — recommendation-system code,
stand-alone experiments, or external projects — without pulling in
Phoenix-specific ranking logic.

Public API
----------
.. list-table::
   :header-rows: 1

   * - Symbol
     - Description
   * - :class:`TransformerConfig`
     - Hyperparameter dataclass; call ``.make()`` inside ``hk.transform``
       to instantiate the model.
   * - :class:`TransformerModel`
     - Alias for :class:`Transformer` (the Haiku module).
   * - :class:`TransformerOutput`
     - ``NamedTuple`` returned by a forward pass.
   * - :func:`make_recsys_attn_mask`
     - Build the recommendation-system attention mask.
   * - :func:`right_anchored_rope_positions`
     - Compute right-anchored RoPE positions for variable-length history.
   * - :func:`run_transformer`
     - Single-shot inference helper (handles ``hk.transform`` automatically).
   * - :func:`init_transformer_params`
     - Initialise parameters without running the forward pass.

Quick-start example::

    import jax
    import jax.numpy as jnp
    from grok_transformer import TransformerConfig, run_transformer

    config = TransformerConfig(
        emb_size=256,
        key_size=64,
        num_q_heads=4,
        num_kv_heads=4,
        num_layers=2,
    )

    B, T = 2, 10
    embeddings = jnp.zeros((B, T, config.emb_size))
    padding_mask = jnp.ones((B, T), dtype=jnp.bool_)

    output = run_transformer(config, embeddings, padding_mask, seed=0)
    print(output.embeddings.shape)  # (2, 10, 256)
"""

from grok_transformer.config import TransformerConfig
from grok_transformer.inference import init_transformer_params, run_transformer
from grok_transformer.masks import make_recsys_attn_mask, right_anchored_rope_positions
from grok_transformer.model import (
    DecoderLayer,
    DecoderOutput,
    DenseBlock,
    Linear,
    MHABlock,
    MHAOutput,
    MultiHeadAttention,
    RMSNorm,
    RotaryEmbedding,
    Transformer,
    TransformerOutput,
    ffn_size,
    hk_rms_norm,
    layer_norm,
    rotate_half,
)

# Provide a ``TransformerModel`` alias so external callers do not need to
# know the internal class name.
TransformerModel = Transformer

__all__ = [
    # Configuration
    "TransformerConfig",
    # Model (public alias + direct name)
    "TransformerModel",
    "Transformer",
    # Output containers
    "TransformerOutput",
    "DecoderOutput",
    "MHAOutput",
    # Sub-modules (for advanced usage)
    "DecoderLayer",
    "DenseBlock",
    "MHABlock",
    "MultiHeadAttention",
    "RotaryEmbedding",
    "Linear",
    "RMSNorm",
    # Mask utilities
    "make_recsys_attn_mask",
    "right_anchored_rope_positions",
    # Inference helpers
    "run_transformer",
    "init_transformer_params",
    # Low-level utilities
    "ffn_size",
    "hk_rms_norm",
    "layer_norm",
    "rotate_half",
]
