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

"""grok_transformer — Grok transformer architecture package.

This package contains the building blocks of the Grok transformer model,
split into focused submodules:

- :mod:`grok_transformer.config` — :class:`TransformerConfig` dataclass.
- :mod:`grok_transformer.layers` — all layer primitives (Linear, RMSNorm,
  RotaryEmbedding, MultiHeadAttention, MHABlock, DenseBlock, DecoderLayer)
  plus named-tuple output types and helper functions.
- :mod:`grok_transformer.model` — :class:`Transformer`, :class:`TrainingState`,
  attention-mask utilities, and :func:`layer_norm`.
- :mod:`grok_transformer.inference` — high-level :func:`run_inference` helper.

Public API
----------
All commonly used names are re-exported from this top-level package so that
callers only need to import from ``grok_transformer``.
"""

from grok_transformer.config import TransformerConfig
from grok_transformer.inference import run_inference
from grok_transformer.layers import (
    DecoderLayer,
    DecoderOutput,
    DenseBlock,
    Linear,
    MHABlock,
    MHAOutput,
    MultiHeadAttention,
    RMSNorm,
    RotaryEmbedding,
    TransformerOutput,
    ffn_size,
    hk_rms_norm,
)
from grok_transformer.model import (
    TrainingState,
    Transformer,
    layer_norm,
    make_recsys_attn_mask,
    right_anchored_rope_positions,
)

__all__ = [
    # config
    "TransformerConfig",
    # layers
    "Linear",
    "RMSNorm",
    "RotaryEmbedding",
    "MultiHeadAttention",
    "MHABlock",
    "DenseBlock",
    "DecoderLayer",
    "MHAOutput",
    "DecoderOutput",
    "TransformerOutput",
    "ffn_size",
    "hk_rms_norm",
    # model
    "Transformer",
    "TrainingState",
    "make_recsys_attn_mask",
    "right_anchored_rope_positions",
    "layer_norm",
    # inference
    "run_inference",
]
