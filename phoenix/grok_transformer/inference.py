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

"""Inference utilities for the Grok transformer in recommendation settings.

This module provides:

- :func:`make_recsys_attn_mask` — build the custom attention mask used
  during recommendation inference, where each candidate attends to the full
  user+history context and itself but not to other candidates.
- :func:`right_anchored_rope_positions` — compute RoPE position indices
  where the most-recent history token is anchored at a fixed position,
  regardless of how many earlier tokens were padded away.
"""

from typing import Optional

import jax
import jax.numpy as jnp


def make_recsys_attn_mask(
    seq_len: int,
    candidate_start_offset: int,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Create the attention mask for recommendation system inference.

    The mask enforces the following pattern:

    - Positions ``0 … candidate_start_offset-1`` (user + history): standard
      lower-triangular **causal** attention.
    - Positions ``candidate_start_offset … seq_len-1`` (candidates): each
      candidate can attend to **all** user+history positions and to **itself**,
      but **not** to any other candidate.

    This lets all candidates be scored simultaneously in a single forward
    pass while keeping their scores independent of each other.

    Args:
        seq_len: Total sequence length (user tokens + history + candidates).
        candidate_start_offset: Index of the first candidate token.
        dtype: Data type for the output mask (default: ``float32``).

    Returns:
        Attention mask of shape ``[1, 1, seq_len, seq_len]`` where a value
        of ``1`` means "position i may attend to position j".

    Example::

        # Sequence layout: [user, h1, h2, c1, c2, c3]
        mask = make_recsys_attn_mask(seq_len=6, candidate_start_offset=3)
        # mask[0,0] has shape (6,6):
        # [[1,0,0,0,0,0],  # user
        #  [1,1,0,0,0,0],  # h1
        #  [1,1,1,0,0,0],  # h2
        #  [1,1,1,1,0,0],  # c1: user+history + self
        #  [1,1,1,0,1,0],  # c2: user+history + self
        #  [1,1,1,0,0,1]]  # c3: user+history + self
    """
    # Start with the full lower-triangular causal mask
    causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=dtype))

    # Zero out all candidate-to-candidate cross-attention
    attn_mask = causal_mask.at[:, :, candidate_start_offset:, candidate_start_offset:].set(0)

    # Restore self-attention on the diagonal for each candidate
    candidate_indices = jnp.arange(candidate_start_offset, seq_len)
    attn_mask = attn_mask.at[:, :, candidate_indices, candidate_indices].set(1)

    return attn_mask


def right_anchored_rope_positions(
    padding_mask: jax.Array,
    history_seq_len: int,
    num_user_prefix_tokens: int,
) -> jax.Array:
    """Compute RoPE positions anchored so the newest history token is fixed.

    In production, history sequences may be right-padded: earlier tokens
    are masked out as the model's context fills up.  A naïve sequential
    position assignment would shift the RoPE encoding of recent tokens every
    time an old token is dropped.  This function instead assigns positions
    so that the **most recent** history token always receives the same
    positional index regardless of how much padding is present.

    Concretely:

    - User prefix tokens (indices ``0 … num_user_prefix_tokens-1``) receive
      sequential positions starting from ``0``.
    - History tokens (indices ``num_user_prefix_tokens … history_end-1``)
      are right-anchored: valid tokens count up toward ``history_end-1``
      and padded slots get position ``0``.
    - Candidate tokens (indices ``>= history_end``) all receive position
      ``history_end``, sharing the same positional encoding.

    Args:
        padding_mask: Boolean mask of shape ``[B, T]`` where ``True``
            indicates a valid (non-padded) token.
        history_seq_len: Number of slots reserved for history tokens.
        num_user_prefix_tokens: Number of user-context tokens that precede
            the history in the sequence.

    Returns:
        Float32 position array of shape ``[B, T]``.

    Example::

        # 1 user token, 4 history slots, 3 candidate slots; 2 history tokens padded
        padding_mask = jnp.array([[True, False, False, True, True, True, True, True]])
        positions = right_anchored_rope_positions(
            padding_mask, history_seq_len=4, num_user_prefix_tokens=1
        )
        # positions[0] ≈ [0, 0, 0, 3, 4, 5, 5, 5]
        #                 user  pad  pad  h3  h4  c c  c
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
