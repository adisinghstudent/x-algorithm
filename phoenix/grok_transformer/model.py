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

"""Top-level transformer model and associated utilities.

This module provides:
- :class:`TrainingState` — a NamedTuple holding model parameters.
- :class:`Transformer` — the full transformer stack as a Haiku module.
- :func:`make_recsys_attn_mask` — attention mask for recommendation-system
  inference where each candidate attends only to the user/history context
  and itself.
- :func:`right_anchored_rope_positions` — RoPE position computation that
  anchors the newest history token at a fixed position regardless of padding.
- :func:`layer_norm` — convenience wrapper around RMSNorm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional

import haiku as hk
import jax
import jax.numpy as jnp

from grok_transformer.layers import (
    DecoderLayer,
    DecoderOutput,
    TransformerOutput,
    hk_rms_norm,
)




class TrainingState(NamedTuple):
    """Container for the training state.

    Attributes:
        params: Haiku parameter pytree produced by ``hk.transform``.
    """

    params: hk.Params


def make_recsys_attn_mask(
    seq_len: int,
    candidate_start_offset: int,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Create an attention mask for recommendation-system inference.

    Creates a mask where:

    - Positions ``0`` to ``candidate_start_offset - 1`` (user + history):
      standard causal (lower-triangular) attention.
    - Positions ``candidate_start_offset`` onwards (candidates): each
      candidate can attend to the full user+history prefix and to itself
      (self-attention diagonal), but **not** to other candidates.

    This ensures every candidate is scored independently given the same
    user+history context.

    Args:
        seq_len: Total sequence length (user + history + candidates).
        candidate_start_offset: Index of the first candidate token.
        dtype: Data type for the mask array.

    Returns:
        Attention mask of shape ``[1, 1, seq_len, seq_len]`` where ``1``
        means "can attend" and ``0`` means "blocked".
    """
    # Start with causal mask for the full sequence
    causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=dtype))

    # Zero out candidate-to-candidate attention (bottom-right block)
    attn_mask = causal_mask.at[:, :, candidate_start_offset:, candidate_start_offset:].set(0)

    # Add back self-attention for candidates (diagonal of the candidate block)
    candidate_indices = jnp.arange(candidate_start_offset, seq_len)
    attn_mask = attn_mask.at[:, :, candidate_indices, candidate_indices].set(1)

    return attn_mask


def right_anchored_rope_positions(
    padding_mask: jax.Array,
    history_seq_len: int,
    num_user_prefix_tokens: int,
) -> jax.Array:
    """Compute RoPE positions anchored so the newest history token is fixed.

    For history tokens, positions are computed so that the *most recent*
    valid (non-padded) history token always receives position
    ``num_user_prefix_tokens + history_seq_len - 1``.  Padded history tokens
    receive position ``0``.  Tokens after the history window receive position
    ``num_user_prefix_tokens + history_seq_len`` (clamped).

    Args:
        padding_mask: Boolean array of shape ``[B, T]`` that is ``True`` for
            real tokens and ``False`` for padding.
        history_seq_len: Number of positions reserved for the history window.
        num_user_prefix_tokens: Number of user-prefix tokens that precede the
            history in the sequence.

    Returns:
        Float32 position array of shape ``[B, T]`` with the right-anchored
        RoPE positions.
    """
    history_start = num_user_prefix_tokens
    history_end = num_user_prefix_tokens + history_seq_len

    idx = jnp.arange(padding_mask.shape[1], dtype=jnp.int32)[None, :]
    history_len = padding_mask[:, history_start:history_end].sum(axis=1, dtype=jnp.int32)

    positions = jnp.where(
        (history_start <= idx) & (idx < history_end),
        history_end - history_len[:, None] + idx - history_start,
        idx,
    )

    positions = jnp.where(idx >= history_end, history_end, positions)
    positions = jnp.where(padding_mask, positions, 0).astype(jnp.float32)

    return positions


def layer_norm(x: jax.Array) -> jax.Array:
    """Apply RMSNorm to *x* along the last axis.

    Convenience wrapper around :func:`~grok_transformer.layers.hk_rms_norm`
    that matches the calling convention used throughout the model.

    Args:
        x: Input array of any shape.

    Returns:
        Normalised array with the same shape and dtype as *x*.
    """
    return hk_rms_norm(x)


@dataclass
class Transformer(hk.Module):
    """A stacked transformer decoder.

    Applies ``num_layers`` :class:`~grok_transformer.layers.DecoderLayer`
    blocks in sequence.  Each block consists of multi-head self-attention
    followed by a gated feed-forward network, both with pre-norm and
    residual connections.

    Attributes:
        num_q_heads: Number of query attention heads per layer.
        num_kv_heads: Number of key/value heads per layer.
        key_size: Per-head key/query dimensionality.
        widening_factor: FFN width multiplier.
        attn_output_multiplier: Scalar multiplier on attention logits.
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
            mask: Padding mask of shape ``[B, T]``.  ``True`` indicates a
                valid (non-padded) position.
            candidate_start_offset: When provided, positions at or after this
                index are treated as recommendation candidates.  The attention
                mask is constructed so each candidate only attends to the
                user+history prefix and itself (see
                :func:`make_recsys_attn_mask`).  When ``None``, a standard
                causal (lower-triangular) mask is applied.
            positions: Optional custom RoPE position array of shape
                ``[B, T]``.  When ``None``, sequential positions are used.

        Returns:
            :class:`~grok_transformer.layers.TransformerOutput` containing the
            final ``embeddings`` of shape ``[B, T, D]``.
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
