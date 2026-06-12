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

"""grok_transformer – Grok-based transformer for recommendation systems.

This package exposes a self-contained implementation of the Grok transformer
architecture (ported from `xai-org/grok-1 <https://github.com/xai-org/grok-1>`_)
adapted for recommendation-system use.

Public API
----------

Configuration:
    :class:`TransformerConfig`
        Dataclass of all transformer hyper-parameters; call ``.make()`` to get
        the Haiku :class:`TransformerModel` module.

Model:
    :class:`TransformerModel`
        Alias for the :class:`~._transformer.Transformer` Haiku module.  Use
        inside ``hk.transform``.

Inference helpers:
    :func:`run_transformer`
        Stateless function: apply a transformer to embeddings given pre-loaded
        params.  Suitable for inference scripts and notebooks.
    :func:`right_anchored_rope_positions`
        Compute RoPE positions so the newest history token is always at the same
        fixed coordinate – required for variable-length padded histories.

Training types:
    :class:`TrainingState`
        ``NamedTuple`` holding the Haiku ``params`` dict.

Internal output types (exported for type annotations):
    :class:`TransformerOutput`, :class:`MHAOutput`, :class:`DecoderOutput`
"""

from ._config import TransformerConfig
from ._inference import right_anchored_rope_positions, run_transformer
from ._training import TrainingState
from ._transformer import (
    DecoderOutput,
    MHAOutput,
    Transformer as TransformerModel,
    TransformerOutput,
    hk_rms_norm as layer_norm,
    make_recsys_attn_mask,
)

__all__ = [
    # Configuration
    "TransformerConfig",
    # Model
    "TransformerModel",
    # Inference helpers
    "run_transformer",
    "right_anchored_rope_positions",
    # Training types
    "TrainingState",
    # Output named-tuples
    "TransformerOutput",
    "MHAOutput",
    "DecoderOutput",
    # Lower-level utilities (needed by recsys_model)
    "layer_norm",
    "make_recsys_attn_mask",
]
