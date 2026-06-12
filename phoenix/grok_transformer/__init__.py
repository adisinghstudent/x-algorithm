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

"""Grok Transformer package.

A standalone transformer implementation ported from Grok-1 and adapted for
recommendation-system use.  The package exposes a clean public API through
this module; internal sub-modules can be imported directly when finer-grained
access is needed.

Public API
----------
- :class:`TransformerConfig`      – architecture hyper-parameters and factory
- :class:`TransformerModel`       – the full transformer stack (alias for
  :class:`~grok_transformer.model.Transformer`)
- :class:`TrainingState`          – NamedTuple holding Haiku ``params``
- :class:`MHAOutput`              – output of multi-head attention
- :class:`DecoderOutput`          – output of a single decoder layer
- :class:`TransformerOutput`      – output of the full transformer stack
- :func:`make_recsys_attn_mask`   – recsys batch-scoring attention mask
- :func:`right_anchored_rope_positions` – history-anchored RoPE positions
- :func:`layer_norm`              – final RMS layer normalisation helper
- :func:`ffn_size`                – FFN hidden-dim calculator
"""

from .attention import make_recsys_attn_mask, right_anchored_rope_positions
from .config import TrainingState, TransformerConfig
from .layers import (
    DecoderOutput,
    MHAOutput,
    TransformerOutput,
    ffn_size,
)
from .model import Transformer, layer_norm

# Expose Transformer under the more descriptive alias used in downstream code.
TransformerModel = Transformer

__all__ = [
    "TransformerConfig",
    "TransformerModel",
    "Transformer",
    "TrainingState",
    "MHAOutput",
    "DecoderOutput",
    "TransformerOutput",
    "make_recsys_attn_mask",
    "right_anchored_rope_positions",
    "layer_norm",
    "ffn_size",
]
