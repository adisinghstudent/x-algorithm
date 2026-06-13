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

"""Backward-compatibility shim for ``phoenix.grok``.

The transformer implementation has moved to the ``grok_transformer`` package.
This module re-exports everything from that package so that existing code that
imports ``from grok import ...`` continues to work without modification.

New code should import directly from ``grok_transformer``::

    # Preferred
    from grok_transformer import TransformerConfig, TransformerModel

    # Legacy (still works)
    from grok import TransformerConfig, Transformer
"""

import warnings as _warnings

# Re-export the full public API from grok_transformer so all existing
# ``from grok import X`` statements continue to work unchanged.
from grok_transformer import (  # noqa: F401
    DecoderLayer,
    DecoderOutput,
    DenseBlock,
    Linear,
    MHABlock,
    MHAOutput,
    MHAOutput,
    MultiHeadAttention,
    RMSNorm,
    RotaryEmbedding,
    Transformer,
    TransformerConfig,
    TransformerOutput,
    TrainingState,
    ffn_size,
    hk_rms_norm,
    layer_norm,
    make_recsys_attn_mask,
    right_anchored_rope_positions,
    rotate_half,
)
