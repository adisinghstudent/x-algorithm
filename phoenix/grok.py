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

"""Backward-compatibility shim for ``phoenix/grok.py``.

The transformer implementation has moved to :mod:`grok_transformer`.
This file re-exports everything so existing code that imports from ``grok``
continues to work without modification.

New code should import from ``grok_transformer`` directly::

    from grok_transformer import TransformerConfig, TransformerModel
"""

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

# Keep TrainingState here for any callers that imported it from grok.py;
# it is not part of the core transformer and not promoted to the new package.
from typing import NamedTuple
import haiku as hk


class TrainingState(NamedTuple):
    """Container for the training state.

    .. deprecated::
        Use your own parameter container or ``hk.Params`` directly.
        This class is kept only for backward compatibility.
    """

    params: hk.Params
