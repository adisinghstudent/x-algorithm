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

This module provides:

* :func:`right_anchored_rope_positions` – compute RoPE positions so the
  most-recent history token always lands at the same fixed coordinate,
  regardless of how much of the history is padded.

* :func:`run_transformer` – a thin convenience wrapper that applies a
  :class:`~._config.TransformerConfig` inside a ``hk.transform`` scope and
  returns the output embeddings directly, for use in scripts and notebooks.
"""

from typing import Optional

import haiku as hk
import jax
import jax.numpy as jnp

from ._config import TransformerConfig
from ._transformer import TransformerOutput


def right_anchored_rope_positions(
    padding_mask: jax.Array,
    history_seq_len: int,
    num_user_prefix_tokens: int,
) -> jax.Array:
    """Compute RoPE positions anchored at the newest history token.

    In a variable-length history padded from the left, a standard
    ``arange``-based position assignment places the most-recent token at
    different indices depending on how many history items are valid.  This
    function instead ensures the newest history token *always* receives
    position ``history_end - 1``, and pads are assigned position 0.

    This matches the training convention used in Phoenix where the history
    window is right-aligned (newest item last, oldest items possibly padded).

    Args:
        padding_mask: Boolean mask of shape [B, T], ``True`` for valid tokens.
        history_seq_len: Number of positions in the history slice of the sequence.
        num_user_prefix_tokens: Number of user-context tokens that precede the
            history (typically 1 for the user embedding token).

    Returns:
        Float position tensor of shape [B, T] to be passed as ``positions``
        to :class:`~._transformer.Transformer`.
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


def run_transformer(
    config: TransformerConfig,
    params: hk.Params,
    embeddings: jax.Array,
    mask: jax.Array,
    candidate_start_offset: Optional[int] = None,
    positions: Optional[jax.Array] = None,
) -> TransformerOutput:
    """Apply a transformer to ``embeddings`` given pre-loaded ``params``.

    This is a thin stateless wrapper intended for inference scripts and
    notebooks.  It builds and applies a ``hk.without_apply_rng``-transformed
    function using the supplied parameters.

    Args:
        config: :class:`~._config.TransformerConfig` describing the model architecture.
        params: Haiku parameter dict (e.g. loaded from a checkpoint).
        embeddings: Input embeddings of shape [B, T, D].
        mask: Padding mask of shape [B, T]; ``True`` for valid positions.
        candidate_start_offset: When provided, enables recommendation-system
            attention where candidates are scored independently against the
            user+history prefix.  Pass ``None`` for standard causal attention.
        positions: Optional explicit RoPE position indices of shape [B, T].

    Returns:
        :class:`~._transformer.TransformerOutput` with ``embeddings`` of shape [B, T, D].

    Example::

        output = run_transformer(cfg, params, embeddings, mask)
        logits = output.embeddings @ unembedding_matrix
    """

    def _forward(emb: jax.Array, msk: jax.Array) -> TransformerOutput:
        return config.make()(emb, msk, candidate_start_offset=candidate_start_offset, positions=positions)

    fn = hk.without_apply_rng(hk.transform(_forward))
    return fn.apply(params, embeddings, mask)
