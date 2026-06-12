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

"""Grok transformer package — public API.

This package exposes the Grok transformer implementation as a self-contained,
reusable module that can be used independently of the recommendation system.

Public API
----------
Configuration
~~~~~~~~~~~~~
.. autoclass:: TransformerConfig

Model
~~~~~
.. autoclass:: Transformer

Inference utilities
~~~~~~~~~~~~~~~~~~~
.. autofunction:: make_recsys_attn_mask
.. autofunction:: right_anchored_rope_positions

Internal building blocks (also exported for extensibility)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. autoclass:: MultiHeadAttention
.. autoclass:: RotaryEmbedding
.. autoclass:: MHABlock
.. autoclass:: DenseBlock
.. autoclass:: DecoderLayer
.. autoclass:: Linear
.. autoclass:: RMSNorm
.. autoclass:: MHAOutput
.. autoclass:: DecoderOutput
.. autoclass:: TransformerOutput
.. autofunction:: layer_norm
.. autofunction:: hk_rms_norm
.. autofunction:: ffn_size
"""

# noqa: F401 — all re-exports are intentional public API
from grok_transformer.model import (  # noqa: F401
    DecoderLayer,
    DecoderOutput,
    DenseBlock,
    Linear,
    MHABlock,
    MHAOutput,
    RMSNorm,
    RotaryEmbedding,
    Transformer,
    TransformerConfig,
    TransformerOutput,
    ffn_size,
    hk_rms_norm,
    layer_norm,
    rotate_half,
    MultiHeadAttention,
)
from grok_transformer.inference import (  # noqa: F401
    make_recsys_attn_mask,
    right_anchored_rope_positions,
)

__all__ = [
    # Config
    "TransformerConfig",
    # Model
    "Transformer",
    # Building blocks
    "MultiHeadAttention",
    "RotaryEmbedding",
    "MHABlock",
    "DenseBlock",
    "DecoderLayer",
    "Linear",
    "RMSNorm",
    # Output types
    "MHAOutput",
    "DecoderOutput",
    "TransformerOutput",
    # Inference utilities
    "make_recsys_attn_mask",
    "right_anchored_rope_positions",
    # Helper functions
    "layer_norm",
    "hk_rms_norm",
    "ffn_size",
    "rotate_half",
]
