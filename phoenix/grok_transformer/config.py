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

"""TransformerConfig — hyperparameter container for the Grok-based transformer.

Typical usage::

    config = TransformerConfig(
        emb_size=256,
        key_size=64,
        num_q_heads=4,
        num_kv_heads=4,
        num_layers=2,
    )
    # Inside an hk.transform boundary:
    transformer = config.make()
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from grok_transformer.model import Transformer


@dataclass
class TransformerConfig:
    """Hyperparameter container for the Grok-based transformer architecture.

    All constructor arguments are keyword-or-positional; the only required ones
    are the five that control model capacity (``emb_size``, ``key_size``,
    ``num_q_heads``, ``num_kv_heads``, ``num_layers``).

    Attributes:
        emb_size: Dimensionality of token embeddings and hidden states.
        key_size: Dimensionality of each attention key / query head.
        num_q_heads: Number of query heads (grouped-query attention).
        num_kv_heads: Number of key-value heads.  Must divide ``num_q_heads``.
        num_layers: Number of decoder layers (transformer depth).
        widening_factor: Multiplier for the feed-forward hidden dimension
            relative to ``emb_size``.  Default 4.0 gives a standard 4× FFN.
        attn_output_multiplier: Scalar applied to attention logits before the
            tanh clamping gate.  Default 1.0 (no rescaling).
        name: Optional Haiku module name used when ``make()`` is called.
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
        """Instantiate a :class:`Transformer` from this config.

        Must be called inside an ``hk.transform`` boundary.

        Returns:
            A :class:`Transformer` haiku module configured according to
            the fields of this dataclass.
        """
        from grok_transformer.model import Transformer  # local import avoids circular refs

        return Transformer(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            widening_factor=self.widening_factor,
            key_size=self.key_size,
            attn_output_multiplier=self.attn_output_multiplier,
            num_layers=self.num_layers,
        )
