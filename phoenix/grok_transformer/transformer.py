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

"""Top-level :class:`Transformer` module and the :func:`layer_norm` helper.

The :class:`Transformer` class stacks :class:`~grok_transformer.attention.DecoderLayer`
blocks and handles both standard causal masking and the recommendation-system
variant (where candidates score independently against a shared user+history
context).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import haiku as hk
import jax
import jax.numpy as jnp

from .attention import DecoderLayer
from .inference import make_recsys_attn_mask
from .layers import DecoderOutput, TransformerOutput, hk_rms_norm


def layer_norm(x: jax.Array) -> jax.Array:
    """Apply RMS layer normalisation to ``x``.

    Thin module-level alias for :func:`~grok_transformer.layers.hk_rms_norm`
    that matches the call-site convention used throughout the codebase.

    Args:
        x: Input array of arbitrary shape.

    Returns:
        Normalised array with the same shape and dtype as ``x``.
    """
    return hk_rms_norm(x)


@dataclass
class Transformer(hk.Module):
    """Decoder-only transformer stack (Grok architecture).

    Stacks ``num_layers`` :class:`~grok_transformer.attention.DecoderLayer`
    blocks.  Supports two attention masking modes:

    * **Standard causal** (``candidate_start_offset=None``): lower-triangular
      mask; suitable for auto-regressive language modelling.
    * **Recsys** (``candidate_start_offset`` provided): each candidate attends
      to the full user+history prefix and itself, but not to other candidates.
      See :func:`~grok_transformer.inference.make_recsys_attn_mask`.

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        key_size: Per-head key/query dimension.
        widening_factor: FFN hidden-size multiplier.
        attn_output_multiplier: Logit scalar for attention.
        num_layers: Number of decoder layers.
        name: Optional Haiku module name.
    """

    num_q_heads: int
    num_kv_heads: int
    key_size: int
    widening_factor: float
    attn_output_multiplier: float
    num_layers: int
    name: Optional[str] = None

    def __call__(
        self,
        embeddings: jax.Array,  # [B, T, D]
        mask: jax.Array,  # [B, T]
        candidate_start_offset: Optional[int] = None,
        positions: Optional[jax.Array] = None,
    ) -> TransformerOutput:
        """Transform input embedding sequences to output embedding sequences.

        Args:
            embeddings: Input embeddings of shape ``[B, T, D]``.
            mask: Padding mask of shape ``[B, T]``, ``True`` for valid
                (non-padding) positions.
            candidate_start_offset: When provided, enables recommendation-
                system attention masking.  Positions ``>= candidate_start_offset``
                are treated as candidates that attend only to the user+history
                prefix and themselves.
            positions: Optional custom RoPE position array of shape ``[B, T]``.
                When ``None``, standard sequential positions are used.

        Returns:
            :class:`~grok_transformer.layers.TransformerOutput` containing
            ``embeddings`` of shape ``[B, T, D]``.
        """
        fprop_dtype = embeddings.dtype
        _, seq_len, _ = embeddings.shape
        padding_mask = mask.copy()
        mask = mask[:, None, None, :]  # [B, H=1, T'=1, T]

        if candidate_start_offset is not None:
            # Recsys mask: candidates score independently from the same context.
            attn_mask = make_recsys_attn_mask(seq_len, candidate_start_offset, fprop_dtype)
            mask = mask * attn_mask
        else:
            # Standard lower-triangular causal mask.
            causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len))).astype(fprop_dtype)
            mask = mask * causal_mask  # [B, H=1, T, T]

        h = embeddings

        def block(
            h: jax.Array,
            mask: jax.Array,
            padding_mask: jax.Array,
            layer_index: Optional[int] = None,
            widening_factor: Optional[float] = None,
            name: Optional[str] = None,
        ) -> DecoderOutput:
            return DecoderLayer(
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                key_size=self.key_size,
                widening_factor=widening_factor or self.widening_factor,
                num_layers=self.num_layers,
                attn_output_multiplier=self.attn_output_multiplier,
                name=name,
                layer_index=layer_index,
            )(h, mask, padding_mask, positions=positions)

        for i in range(self.num_layers):
            decoder_output = block(
                h,
                mask,
                padding_mask,
                layer_index=i,
                name=f"decoder_layer_{i}",
            )
            h = decoder_output.embeddings

        return TransformerOutput(embeddings=h)
