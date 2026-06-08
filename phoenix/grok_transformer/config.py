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

"""Configuration dataclasses and training-state container for the Grok transformer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional, TYPE_CHECKING

import haiku as hk

if TYPE_CHECKING:
    from .transformer import Transformer


class TrainingState(NamedTuple):
    """Container for model training state.

    Attributes:
        params: Haiku parameter pytree produced by ``hk.transform``.
    """

    params: hk.Params


@dataclass
class TransformerConfig:
    """Hyper-parameters that fully describe a :class:`~grok_transformer.transformer.Transformer`.

    Attributes:
        emb_size: Model embedding (hidden) dimension.
        key_size: Per-head key/query dimension.
        num_q_heads: Number of query heads (must be divisible by ``num_kv_heads``).
        num_kv_heads: Number of key/value heads (grouped-query attention).
        num_layers: Number of decoder layers in the stack.
        widening_factor: FFN hidden-size multiplier (SwiGLU; actual size computed by
            :func:`~grok_transformer.layers.ffn_size`).
        attn_output_multiplier: Scalar applied to raw attention logits before
            soft-cap; useful for stabilising training.
        name: Optional human-readable label stored for debugging purposes.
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
        """Instantiate a :class:`~grok_transformer.transformer.Transformer` from this config.

        Returns:
            A :class:`~grok_transformer.transformer.Transformer` haiku module ready to
            be used inside an ``hk.transform`` context.
        """
        from .transformer import Transformer  # local import avoids circular deps

        return Transformer(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            widening_factor=self.widening_factor,
            key_size=self.key_size,
            attn_output_multiplier=self.attn_output_multiplier,
            num_layers=self.num_layers,
        )
