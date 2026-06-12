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

"""Attention mask and RoPE position utilities for recommendation system inference.

This module provides helpers for constructing the custom attention mask used when
scoring multiple candidates in a single forward pass, and for computing
right-anchored Rotary Position Embedding (RoPE) positions that keep the most
recent history token at a fixed position index regardless of how much history
padding is present.
"""

import jax
import jax.numpy as jnp


def make_recsys_attn_mask(
    seq_len: int,
    candidate_start_offset: int,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Create an attention mask for recommendation system batch inference.

    Creates a mask where:

    - Positions ``0`` to ``candidate_start_offset - 1`` (user + history tokens):
      standard causal (lower-triangular) attention.
    - Positions ``candidate_start_offset`` onwards (candidate tokens): each
      candidate can attend to all user/history tokens and to *itself*, but
      **not** to other candidate tokens.

    This ensures every candidate is scored independently using the same
    user+history context, which is critical for unbiased ranking.

    Args:
        seq_len: Total sequence length (user tokens + history tokens + candidate
            tokens).
        candidate_start_offset: Index of the first candidate token in the
            sequence.  Tokens at indices ``[0, candidate_start_offset)`` are
            treated as context; tokens at ``[candidate_start_offset, seq_len)``
            are treated as independent candidates.
        dtype: JAX dtype for the output mask array.  Default ``jnp.float32``.

    Returns:
        Attention mask of shape ``[1, 1, seq_len, seq_len]`` where a value of
        ``1`` means the corresponding query–key pair *can* attend and ``0``
        means it is masked out.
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
    """Compute RoPE positions so the newest history token always gets a fixed index.

    Standard sequential RoPE positions assign index ``0`` to the first *present*
    token, which means the most-recent history item shifts its position as the
    history grows.  This helper instead anchors positions so that:

    - The last history token (most recent) always receives position
      ``history_end - 1`` regardless of how many history positions are padded.
    - Earlier (older) history tokens receive positions counting *up* from that
      anchor, filled right-to-left.
    - Candidate tokens (positions ``>= history_end``) all receive position
      ``history_end`` so they are treated as equidistant to the context.
    - Padded positions receive position ``0``.

    This makes the model's distance-based attention invariant to the amount of
    left-padding in the history segment.

    Args:
        padding_mask: Boolean or integer array of shape ``[B, seq_len]`` where
            ``True`` / ``1`` indicates a real (non-padded) token.
        history_seq_len: Number of positions reserved for history tokens in the
            sequence (excluding the user-prefix tokens).
        num_user_prefix_tokens: Number of user-context tokens that appear
            *before* the history segment.  Typically ``1``.

    Returns:
        Float32 position array of shape ``[B, seq_len]`` to be passed as the
        ``positions`` argument of :class:`~grok_transformer.layers.MultiHeadAttention`.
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
