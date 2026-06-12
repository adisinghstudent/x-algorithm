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

"""Inference utilities for the Grok transformer.

This module provides functions used at inference time, including:

- :func:`make_recsys_attn_mask` — constructs the recommendation-system
  attention mask that isolates candidate scoring while preserving user/history
  context.
- :func:`right_anchored_rope_positions` — computes right-anchored RoPE
  positions so that the most-recent history token always receives a fixed
  positional index regardless of padding.

Both functions are **pure JAX functions** (no Haiku parameters) and may be
called outside an ``hk.transform`` boundary.
"""

import jax
import jax.numpy as jnp


def make_recsys_attn_mask(
    seq_len: int,
    candidate_start_offset: int,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Create an attention mask for recommendation system inference.

    The mask enables a single transformer forward pass to score all candidates
    independently against the same user-plus-history context:

    - **User + history tokens** (positions ``0`` to ``candidate_start_offset - 1``):
      causal (lower-triangular) attention, identical to standard autoregressive
      decoding.
    - **Candidate tokens** (positions ``candidate_start_offset`` onwards): each
      candidate can attend to all user/history tokens and to *itself*, but
      **not** to any other candidate.  This ensures that each candidate's
      logit is a function of the shared context only, making scores directly
      comparable.

    The resulting mask has the following block structure (using 0 = masked,
    1 = attended)::

        Positions:        0 … h-1  h … h+c-1
        User/history  [ [ causal | 0 … 0    ]
                         …                    ]
        Candidates    [ [ full   | diag     ]
                         …                    ]

    Where ``h = candidate_start_offset`` and ``c`` is the number of candidates.

    Args:
        seq_len: Total sequence length ``T = 1 + history_len + num_candidates``.
        candidate_start_offset: The index at which candidate tokens begin.
            Equivalently, the number of user-plus-history tokens.
        dtype: Data type for the mask (default: ``jnp.float32``).

    Returns:
        Attention mask of shape ``[1, 1, seq_len, seq_len]`` where ``1.0``
        means "may attend" and ``0.0`` means "is masked".

    Example::

        # Sequence: [user_token, hist_0, hist_1, cand_0, cand_1]
        mask = make_recsys_attn_mask(seq_len=5, candidate_start_offset=3)
        # mask.shape == (1, 1, 5, 5)
    """
    # Start with causal mask for the full sequence.
    causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=dtype))

    # Zero out candidate-to-candidate attention (bottom-right block).
    attn_mask = causal_mask.at[:, :, candidate_start_offset:, candidate_start_offset:].set(0)

    # Add back self-attention for candidates (diagonal of the candidate block).
    candidate_indices = jnp.arange(candidate_start_offset, seq_len)
    attn_mask = attn_mask.at[:, :, candidate_indices, candidate_indices].set(1)

    return attn_mask


def right_anchored_rope_positions(
    padding_mask: jax.Array,
    history_seq_len: int,
    num_user_prefix_tokens: int,
) -> jax.Array:
    """Compute right-anchored RoPE positions for variable-length histories.

    In standard sequential RoPE the oldest history token receives position 0
    and the newest receives position ``history_seq_len - 1``.  When the history
    is padded on the left (i.e. the oldest tokens are missing), this would
    assign an incorrect "early" position to what is actually a recent token.

    Right-anchored RoPE fixes this by assigning positions such that the
    *newest* history token always receives the same fixed position
    (``num_user_prefix_tokens + history_seq_len - 1``), regardless of how many
    history tokens are actually present.  Padding tokens outside the history
    range are assigned position 0.

    All positions at or after ``history_end`` (i.e. the candidate tokens) are
    clamped to ``history_end``, giving candidates a single shared position that
    is distinct from the history.  Padding positions receive position 0.

    Args:
        padding_mask: Boolean array of shape ``[B, T]``; ``True`` marks valid
            (non-padding) positions.
        history_seq_len: Maximum number of history tokens (excluding the user
            prefix).
        num_user_prefix_tokens: Number of tokens that precede the history in
            the sequence (typically 1 for the user embedding token).

    Returns:
        Position array of shape ``[B, T]`` and dtype ``float32``.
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
