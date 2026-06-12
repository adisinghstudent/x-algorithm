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

"""Backward-compatibility shim for the grok module.

The transformer implementation has been moved to the ``grok_transformer``
package.  This module re-exports every public symbol so that existing
``from grok import ...`` call sites continue to work without modification.

New code should import directly from ``grok_transformer``::

    from grok_transformer import TransformerConfig, TransformerModel
"""

# Re-export the full public API from the new package location.
from grok_transformer import (  # noqa: F401
    DecoderOutput,
    MHAOutput,
    Transformer,
    TransformerConfig,
    TransformerModel,
    TransformerOutput,
    TrainingState,
    ffn_size,
    layer_norm,
    make_recsys_attn_mask,
    right_anchored_rope_positions,
)

__all__ = [
    "DecoderOutput",
    "MHAOutput",
    "Transformer",
    "TransformerConfig",
    "TransformerModel",
    "TransformerOutput",
    "TrainingState",
    "ffn_size",
    "layer_norm",
    "make_recsys_attn_mask",
    "right_anchored_rope_positions",
]
