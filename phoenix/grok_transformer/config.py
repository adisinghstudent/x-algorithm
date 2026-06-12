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

"""TransformerConfig dataclass for the Grok transformer architecture.

This module defines the configuration object used to specify the hyperparameters
of a Transformer model and to instantiate one via the ``make`` factory method.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from grok_transformer.model import Transformer


@dataclass
class TransformerConfig:
    """Hyperparameter configuration for the Grok transformer.

    Attributes:
        emb_size: Dimensionality of token/position embeddings.
        key_size: Per-head key/query dimensionality for attention.
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value attention heads (for grouped-query attention).
        num_layers: Number of stacked decoder layers.
        widening_factor: FFN hidden-size multiplier relative to ``emb_size``.
        attn_output_multiplier: Scalar multiplier applied to attention logits.
        name: Optional name passed through to the Haiku module.
    """

    emb_size: int
    key_size: int
    num_q_heads: int
    num_kv_heads: int
    num_layers: int
    widening_factor: float = 4.0
    attn_output_multiplier: float = 1.0
    name: Optional[str] = None

    def make(self) -> "Transformer":
        """Instantiate a :class:`~grok_transformer.model.Transformer` from this config.

        Returns:
            A configured :class:`~grok_transformer.model.Transformer` Haiku module.
        """
        # Import here to avoid circular imports at module level.
        from grok_transformer.model import Transformer  # noqa: PLC0415

        return Transformer(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            widening_factor=self.widening_factor,
            key_size=self.key_size,
            attn_output_multiplier=self.attn_output_multiplier,
            num_layers=self.num_layers,
        )
