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

"""Inference-time utilities for the Grok transformer.

This module provides functions that are specific to recommendation-system
inference: the custom attention mask that scores candidates independently
against a shared user+history context, and the right-anchored RoPE
position computation that keeps the most recent history token at a
fixed position regardless of how much padding is present.
"""

from __future__ import annotations

from typing import Optional

import jax
import jax.numpy as jnp


def make_recsys_attn_mask(
    seq_len: int,
    candidate_start_offset: int,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Create an attention mask for recommendation-system inference.

    The mask enforces two rules:

    * **User+history positions** (indices ``0`` to ``candidate_start_offset - 1``):
      standard causal attention — each token attends only to earlier tokens.
    * **Candidate positions** (indices ``candidate_start_offset`` onwards):
      each candidate attends to the full user+history context and to
      *itself*, but **not** to other candidates.  This ensures every
      candidate is scored independently from the same context.

    Args:
        seq_len: Total sequence length (user tokens + history tokens + candidate tokens).
        candidate_start_offset: Index of the first candidate token in the sequence.
        dtype: Numeric dtype for the mask values (``1`` = can attend, ``0`` = masked).

    Returns:
        Float array of shape ``[1, 1, seq_len, seq_len]``.
    """
    # Build a causal lower-triangular mask for the whole sequence.
    causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=dtype))

    # Remove cross-candidate attention (the bottom-right block).
    attn_mask = causal_mask.at[:, :, candidate_start_offset:, candidate_start_offset:].set(0)

    # Restore diagonal self-attention for each candidate.
    candidate_indices = jnp.arange(candidate_start_offset, seq_len)
    attn_mask = attn_mask.at[:, :, candidate_indices, candidate_indices].set(1)

    return attn_mask


def right_anchored_rope_positions(
    padding_mask: jax.Array,
    history_seq_len: int,
    num_user_prefix_tokens: int,
) -> jax.Array:
    """Compute RoPE positions so the newest history token always lands at a fixed index.

    In a right-anchored scheme the *most recent* history token is always
    assigned position ``history_end - 1`` (where
    ``history_end = num_user_prefix_tokens + history_seq_len``), regardless
    of how many earlier positions are padding.  This makes the positional
    encoding invariant to left-padding, which is important for consistent
    scoring at inference time.

    Positions beyond the history window (i.e. candidate tokens) are all
    assigned position ``history_end`` so that they share the same
    positional encoding.

    Args:
        padding_mask: Boolean array of shape ``[B, T]``, ``True`` where a
            token is valid (non-padding).
        history_seq_len: Number of history token slots in the sequence.
        num_user_prefix_tokens: Number of user-level prefix tokens that
            precede the history in the sequence (typically ``1``).

    Returns:
        Float array of shape ``[B, T]`` with the RoPE position for each
        token.  Padding positions receive position ``0``.
    """
    history_start: int = num_user_prefix_tokens
    history_end: int = num_user_prefix_tokens + history_seq_len

    idx = jnp.arange(padding_mask.shape[1], dtype=jnp.int32)[None, :]
    history_len = padding_mask[:, history_start:history_end].sum(axis=1, dtype=jnp.int32)

    positions = jnp.where(
        (history_start <= idx) & (idx < history_end),
        history_end - history_len[:, None] + idx - history_start,
        idx,
    )

    # All candidate tokens share the same position (just past the history window).
    positions = jnp.where(idx >= history_end, history_end, positions)
    positions = jnp.where(padding_mask, positions, 0).astype(jnp.float32)

    return positions
