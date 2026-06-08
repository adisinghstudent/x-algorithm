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

"""``grok_transformer`` — standalone Grok decoder-only transformer package.

This package extracts the core transformer implementation from
``phoenix/grok.py`` into a self-contained, importable library.  It is
designed so the transformer can be used **outside** the recommendation
system context (e.g. for language modelling, fine-tuning, or research).

Public API
----------
Configuration
~~~~~~~~~~~~~
.. autoclass:: TransformerConfig
.. autoclass:: TrainingState

Core model
~~~~~~~~~~
.. autoclass:: Transformer
.. autofunction:: layer_norm

Attention & feed-forward building blocks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. autoclass:: MultiHeadAttention
.. autoclass:: MHABlock
.. autoclass:: DenseBlock
.. autoclass:: DecoderLayer

Layer primitives
~~~~~~~~~~~~~~~~
.. autoclass:: Linear
.. autoclass:: RMSNorm
.. autoclass:: RotaryEmbedding
.. autofunction:: ffn_size
.. autofunction:: hk_rms_norm
.. autofunction:: rotate_half

Output containers
~~~~~~~~~~~~~~~~~
.. autoclass:: MHAOutput
.. autoclass:: DecoderOutput
.. autoclass:: TransformerOutput

Inference utilities
~~~~~~~~~~~~~~~~~~~
.. autofunction:: make_recsys_attn_mask
.. autofunction:: right_anchored_rope_positions
"""

from .attention import DecoderLayer, DenseBlock, MHABlock, MultiHeadAttention
from .config import TrainingState, TransformerConfig
from .inference import make_recsys_attn_mask, right_anchored_rope_positions
from .layers import (
    DecoderOutput,
    Linear,
    MHAOutput,
    RMSNorm,
    RotaryEmbedding,
    TransformerOutput,
    ffn_size,
    hk_rms_norm,
    rotate_half,
)
from .transformer import Transformer, layer_norm

__all__ = [
    # Config / state
    "TransformerConfig",
    "TrainingState",
    # Core model
    "Transformer",
    "layer_norm",
    # Attention & FFN blocks
    "MultiHeadAttention",
    "MHABlock",
    "DenseBlock",
    "DecoderLayer",
    # Layer primitives
    "Linear",
    "RMSNorm",
    "RotaryEmbedding",
    "ffn_size",
    "hk_rms_norm",
    "rotate_half",
    # Output containers
    "MHAOutput",
    "DecoderOutput",
    "TransformerOutput",
    # Inference utilities
    "make_recsys_attn_mask",
    "right_anchored_rope_positions",
]
