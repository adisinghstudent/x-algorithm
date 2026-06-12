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

"""Attention masks for the Grok-based transformer.

Two mask builders are provided:

* :func:`make_recsys_attn_mask` — recommendation-system mask that lets each
  candidate attend to the user + history prefix and itself, but *not* to other
  candidates.  This is the mask used during Phoenix ranking inference.

* :func:`right_anchored_rope_positions` — RoPE position tensor that anchors the
  most-recent history token to a fixed position, regardless of how many earlier
  history slots are padding.  Required when
  ``PhoenixModelConfig.right_anchored_rope`` is ``True``.
"""

from typing import Optional

import jax
import jax.numpy as jnp


def make_recsys_attn_mask(
    seq_len: int,
    candidate_start_offset: int,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Create an attention mask for recommendation-system inference.

    Constructs a mask of shape ``[1, 1, seq_len, seq_len]`` where a value of
    ``1`` means "position *i* may attend to position *j*".

    The mask enforces two rules:

    1. **User + history prefix** (positions ``0 .. candidate_start_offset-1``):
       standard *causal* (lower-triangular) attention.
    2. **Candidates** (positions ``candidate_start_offset .. seq_len-1``): each
       candidate may attend to all user+history positions and to *itself*, but
       **not** to any other candidate.  This ensures candidates are scored
       independently given the same user context.

    Args:
        seq_len: Total sequence length (user token + history tokens + candidate
            tokens).
        candidate_start_offset: First sequence position that belongs to a
            candidate (i.e. ``1 + history_seq_len``).
        dtype: JAX dtype for the output mask.  Defaults to ``jnp.float32``.

    Returns:
        Attention mask of shape ``[1, 1, seq_len, seq_len]``.

    Example::

        mask = make_recsys_attn_mask(seq_len=10, candidate_start_offset=6)
        # mask.shape == (1, 1, 10, 10)
    """
    # Start from a full lower-triangular (causal) mask.
    causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=dtype))

    # Zero out candidate-to-candidate cross-attention (bottom-right block).
    attn_mask = causal_mask.at[
        :, :, candidate_start_offset:, candidate_start_offset:
    ].set(0)

    # Restore self-attention for each candidate (diagonal of the candidate block).
    candidate_indices = jnp.arange(candidate_start_offset, seq_len)
    attn_mask = attn_mask.at[:, :, candidate_indices, candidate_indices].set(1)

    return attn_mask


def right_anchored_rope_positions(
    padding_mask: jax.Array,
    history_seq_len: int,
    num_user_prefix_tokens: int,
) -> jax.Array:
    """Compute RoPE positions anchored to the *newest* history token.

    In a variable-length history sequence, earlier slots may be padding.
    Standard sequential positions would shift the newest token's position
    depending on how much padding is present.  This function remaps positions
    so that the newest (right-most valid) history token is always assigned
    position ``num_user_prefix_tokens + history_seq_len - 1``, and older tokens
    are assigned descending positions from there.

    Candidate positions (beyond the history block) are all set to
    ``history_end`` (= ``num_user_prefix_tokens + history_seq_len``), making
    them indistinguishable from the first post-history position.

    Args:
        padding_mask: Boolean array of shape ``[B, T]`` where ``True`` marks
            valid (non-padding) positions.
        history_seq_len: Length of the history sub-sequence within ``T``.
        num_user_prefix_tokens: Number of user-context tokens that precede the
            history block (usually 1).

    Returns:
        Float32 position array of shape ``[B, T]`` suitable for use as the
        ``t`` argument to :class:`RotaryEmbedding`.
    """
    history_start = num_user_prefix_tokens
    history_end = num_user_prefix_tokens + history_seq_len

    idx = jnp.arange(padding_mask.shape[1], dtype=jnp.int32)[None, :]
    history_len = padding_mask[:, history_start:history_end].sum(
        axis=1, dtype=jnp.int32
    )

    positions = jnp.where(
        (history_start <= idx) & (idx < history_end),
        history_end - history_len[:, None] + idx - history_start,
        idx,
    )

    positions = jnp.where(idx >= history_end, history_end, positions)
    positions = jnp.where(padding_mask, positions, 0).astype(jnp.float32)

    return positions
