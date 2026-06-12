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

"""Backward-compatibility shim for ``grok.py``.

The transformer implementation has been moved to the
:mod:`grok_transformer` package.  This module re-exports everything from
that package so that existing code importing from ``grok`` continues to work
without modification.

New code should import directly from ``grok_transformer``::

    from grok_transformer import TransformerConfig, Transformer

This shim will be maintained indefinitely for backward compatibility.
"""

# Re-export the full public API from the new package location.
from grok_transformer import (  # noqa: F401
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
    TransformerConfig,
    TransformerOutput,
    ffn_size,
    hk_rms_norm,
    layer_norm,
    make_recsys_attn_mask,
    right_anchored_rope_positions,
    rotate_half,
)

# TrainingState is recommendation-system–specific and is NOT promoted to the
# grok_transformer package (it belongs to the training infrastructure, not
# the model architecture).  It is kept here to avoid breaking any import of
# ``from grok import TrainingState``.
import haiku as hk  # noqa: E402
from typing import NamedTuple  # noqa: E402


class TrainingState(NamedTuple):
    """Container for the training state."""

    params: hk.Params
