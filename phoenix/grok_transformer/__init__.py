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

"""Grok transformer package for the X recommendation system.

This package provides a clean API for the Grok-based transformer implementation
used in the Phoenix recommendation ranker.  It can also be used standalone,
independently of the recommendation system context.

Public surface
--------------
TransformerConfig
    Data-class that stores model hyper-parameters and exposes a ``make()``
    factory method that returns a :class:`Transformer` instance.

TransformerModel
    Alias for :class:`Transformer`.  Use this name when importing from outside
    the recommendation system (it is more self-descriptive).

make_recsys_attn_mask
    Build the attention mask used during recommendation inference, where each
    candidate attends only to the user+history prefix and itself.

right_anchored_rope_positions
    Compute RoPE position indices that keep the most-recent history token
    anchored at a fixed position regardless of padding.

layer_norm
    Convenience wrapper around RMS normalisation (used at the output of the
    transformer in the ranker).
"""

from grok_transformer.model import (  # noqa: F401
    TransformerConfig,
    Transformer as TransformerModel,
    Transformer,
    inference,
    layer_norm,
    make_recsys_attn_mask,
    right_anchored_rope_positions,
    TrainingState,
    MHAOutput,
    DecoderOutput,
    TransformerOutput,
)

__all__ = [
    "TransformerConfig",
    "TransformerModel",
    "Transformer",
    "inference",
    "layer_norm",
    "make_recsys_attn_mask",
    "right_anchored_rope_positions",
    "TrainingState",
    "MHAOutput",
    "DecoderOutput",
    "TransformerOutput",
]
