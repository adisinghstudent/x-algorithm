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

"""Configuration dataclasses for the Grok transformer.

This module defines the top-level configuration and training state types used
throughout the grok_transformer package.
"""

from dataclasses import dataclass
from typing import NamedTuple, Optional

import haiku as hk


class TrainingState(NamedTuple):
    """Container for the training state.

    Attributes:
        params: The Haiku parameter pytree holding all model weights.
    """

    params: hk.Params


@dataclass
class TransformerConfig:
    """Configuration for the Grok transformer model.

    Attributes:
        emb_size: Dimensionality of the token embeddings and residual stream (D).
        key_size: Dimensionality of each attention head's key/query vectors.
        num_q_heads: Number of query heads in multi-head attention.
        num_kv_heads: Number of key/value heads. Must evenly divide num_q_heads.
            When num_kv_heads < num_q_heads, grouped-query attention (GQA) is used.
        num_layers: Total number of transformer decoder layers.
        widening_factor: Multiplicative factor controlling the size of the FFN
            hidden layer relative to emb_size. Default 4.0.
        attn_output_multiplier: Scalar applied to attention logits before the
            tanh soft-cap. Useful for training stability. Default 1.0.
        name: Optional name tag for the model instance (used by Haiku for
            parameter namespacing).
    """

    emb_size: int
    key_size: int
    num_q_heads: int
    num_kv_heads: int
    num_layers: int
    widening_factor: float = 4.0
    attn_output_multiplier: float = 1.0
    name: Optional[str] = None

    def make(self) -> "Transformer":  # noqa: F821  (forward ref resolved at runtime)
        """Instantiate a :class:`Transformer` from this config.

        Returns:
            A :class:`Transformer` Haiku module configured according to these
            settings.
        """
        # Import here to avoid a circular import between config and model.
        from .model import Transformer  # noqa: PLC0415

        return Transformer(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            widening_factor=self.widening_factor,
            key_size=self.key_size,
            attn_output_multiplier=self.attn_output_multiplier,
            num_layers=self.num_layers,
        )
