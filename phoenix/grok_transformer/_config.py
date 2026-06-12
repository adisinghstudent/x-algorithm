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

"""TransformerConfig dataclass and supporting types.

Keeps configuration separate from the Haiku module so it can be
serialised, compared, and passed around without importing JAX.
"""

from dataclasses import dataclass
from typing import Optional

from ._transformer import Transformer


@dataclass
class TransformerConfig:
    """Hyper-parameters for the Grok transformer.

    All fields except ``name`` map 1-to-1 to the :class:`~._transformer.Transformer`
    constructor arguments.

    Args:
        emb_size: Model embedding dimension (``D``).
        key_size: Per-head key/query projection size.
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value heads (GQA; must divide ``num_q_heads``).
        num_layers: Number of stacked :class:`~._transformer.DecoderLayer` modules.
        widening_factor: Feed-forward hidden-dimension multiplier.
        attn_output_multiplier: Scale applied to pre-softmax attention logits.
        name: Optional human-readable label (not passed to the Haiku module).

    Example::

        cfg = TransformerConfig(
            emb_size=256,
            key_size=64,
            num_q_heads=4,
            num_kv_heads=4,
            num_layers=2,
        )
        transformer = cfg.make()  # returns a Transformer Haiku module
    """

    emb_size: int
    key_size: int
    num_q_heads: int
    num_kv_heads: int
    num_layers: int
    widening_factor: float = 4.0
    attn_output_multiplier: float = 1.0
    name: Optional[str] = None

    def make(self) -> Transformer:
        """Instantiate the :class:`~._transformer.Transformer` Haiku module.

        Returns:
            A configured :class:`~._transformer.Transformer` ready to be called
            inside a ``hk.transform`` scope.
        """
        return Transformer(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            widening_factor=self.widening_factor,
            key_size=self.key_size,
            attn_output_multiplier=self.attn_output_multiplier,
            num_layers=self.num_layers,
        )
