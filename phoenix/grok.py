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

The transformer implementation has moved to the :mod:`grok_transformer`
package.  This module re-exports the full public API so that existing
``from grok import ...`` statements continue to work without modification.

New code should import directly from :mod:`grok_transformer`.
"""

# Re-export the complete public surface of the new package so that all
# existing consumers (recsys_retrieval_model, runners, run_ranker, etc.)
# continue to work without any changes.
from grok_transformer import (  # noqa: F401
    DecoderLayer,
    DecoderOutput,
    DenseBlock,
    Linear,
    MHABlock,
    MHAOutput,
    RMSNorm,
    RotaryEmbedding,
    TrainingState,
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
