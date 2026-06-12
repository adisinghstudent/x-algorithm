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

"""Top-level Transformer model and final layer-norm helper.

This module contains:

- :func:`layer_norm`: a convenience wrapper around RMS layer normalisation
  suitable for use as a final output norm before an unembedding projection.
- :class:`Transformer`: the full multi-layer transformer stack that drives
  both standard causal language modelling and recommendation-system inference
  (via the specialised attention mask from :mod:`.attention`).
"""

from dataclasses import dataclass
from typing import Optional

import haiku as hk
import jax
import jax.numpy as jnp

from .attention import make_recsys_attn_mask
from .layers import DecoderLayer, DecoderOutput, MHAOutput, TransformerOutput, hk_rms_norm


def layer_norm(x: jax.Array) -> jax.Array:
    """Apply a final RMS layer normalisation.

    A thin convenience wrapper around :func:`~grok_transformer.layers.hk_rms_norm`
    intended for use as the output norm applied to the transformer's hidden
    states before projecting to logits.

    Args:
        x: Hidden-state tensor of shape ``[B, T, D]`` (or any shape; norm is
            applied over the last axis).

    Returns:
        Normalised tensor of the same shape and dtype as ``x``.
    """
    return hk_rms_norm(x)


@dataclass
class Transformer(hk.Module):
    """A multi-layer causal transformer stack with optional recsys attention.

    Stacks ``num_layers`` :class:`~grok_transformer.layers.DecoderLayer`
    instances.  Each call applies the full stack to the provided embeddings and
    returns the final hidden states (pre-output-norm).

    Two attention modes are supported:

    **Standard causal** (``candidate_start_offset=None``):
        A lower-triangular causal mask is constructed so each position can
        attend only to itself and earlier positions.

    **Recommendation-system** (``candidate_start_offset`` is an ``int``):
        Uses :func:`~grok_transformer.attention.make_recsys_attn_mask` so that
        candidate tokens attend to the full user+history context and themselves,
        but not to other candidates.  This allows scoring all candidates in a
        single forward pass without information leakage between them.

    Args:
        num_q_heads: Number of query attention heads per layer.
        num_kv_heads: Number of key/value attention heads per layer.  Must
            divide ``num_q_heads`` evenly.
        key_size: Dimensionality of each attention head's key/query vectors.
        widening_factor: FFN widening factor passed to each
            :class:`~grok_transformer.layers.DecoderLayer`.
        attn_output_multiplier: Scalar applied to attention logits before the
            soft cap in each layer.
        num_layers: Total number of decoder layers.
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
            mask: Padding mask of shape ``[B, T]`` where ``True`` marks valid
                (non-padded) positions.
            candidate_start_offset: When provided, positions at or beyond this
                index are treated as independent candidates and the recsys
                attention mask is used (see class docstring).  When ``None``
                a standard causal mask is used.
            positions: Optional custom RoPE positions of shape ``[B, T]``.
                When ``None``, positions are derived from the standard
                sequential ``arange`` plus any per-batch offset.

        Returns:
            :class:`~grok_transformer.layers.TransformerOutput` containing the
            final hidden states of shape ``[B, T, D]``.  A final layer norm
            has **not** been applied; callers should apply one before
            projecting to logits.
        """
        fprop_dtype = embeddings.dtype
        _, seq_len, _ = embeddings.shape
        padding_mask = mask.copy()
        mask = mask[:, None, None, :]  # [B, H=1, T'=1, T]

        if candidate_start_offset is not None:
            # Use recommendation system attention mask where candidates attend to
            # user+history and themselves, but not to other candidates
            attn_mask = make_recsys_attn_mask(seq_len, candidate_start_offset, fprop_dtype)
            mask = mask * attn_mask
        else:
            # Standard causal mask for autoregressive sequence modelling
            causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len))).astype(
                fprop_dtype
            )  # [B=1, H=1, T, T]
            mask = mask * causal_mask  # [B, H=1, T, T]

        h = embeddings

        def block(
            h,
            mask,
            padding_mask,
            layer_index: Optional[int] = None,
            widening_factor: Optional[int] = None,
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

        return TransformerOutput(
            embeddings=h,
        )
