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

This module provides a high-level :func:`run_inference` function that wraps
the :class:`~grok_transformer.model.Transformer` forward pass in
``hk.transform`` so it can be executed with pretrained parameters without
requiring any explicit Haiku state management.

Example::

    from grok_transformer import TransformerConfig, run_inference
    import jax.numpy as jnp

    config = TransformerConfig(
        emb_size=256, key_size=32, num_q_heads=4, num_kv_heads=4, num_layers=4
    )

    # embeddings: [B, T, D], mask: [B, T]
    output = run_inference(params, embeddings, mask, config)
    print(output.embeddings.shape)  # (B, T, D)
"""

from __future__ import annotations

from typing import Optional

import haiku as hk
import jax

from grok_transformer.config import TransformerConfig
from grok_transformer.layers import TransformerOutput


def run_inference(
    params: hk.Params,
    embeddings: jax.Array,
    mask: jax.Array,
    config: TransformerConfig,
    candidate_start_offset: Optional[int] = None,
) -> TransformerOutput:
    """Run a forward pass through the transformer with pretrained parameters.

    This function creates a pure (stateless) Haiku-transformed version of the
    :class:`~grok_transformer.model.Transformer` forward pass and calls it
    with the supplied ``params``.  No gradient computation or parameter
    updates are performed.

    Args:
        params: Pretrained Haiku parameter pytree, typically loaded from a
            checkpoint.
        embeddings: Input embedding array of shape ``[B, T, D]`` where *B* is
            the batch size, *T* is the sequence length, and *D* is the
            embedding dimensionality (must equal ``config.emb_size``).
        mask: Boolean padding mask of shape ``[B, T]``.  ``True`` indicates a
            valid (non-padded) position.
        config: :class:`~grok_transformer.config.TransformerConfig` that
            specifies the model architecture.  The transformer is instantiated
            fresh on each call via ``config.make()``.
        candidate_start_offset: When provided, passed through to the
            transformer to activate the recommendation-system attention mask
            (see :func:`~grok_transformer.model.make_recsys_attn_mask`).
            When ``None``, a standard causal mask is used.

    Returns:
        :class:`~grok_transformer.layers.TransformerOutput` containing the
        output ``embeddings`` of shape ``[B, T, D]``.
    """

    def forward(embeddings: jax.Array, mask: jax.Array) -> TransformerOutput:
        transformer = config.make()
        return transformer(
            embeddings,
            mask,
            candidate_start_offset=candidate_start_offset,
        )

    transformed = hk.transform(forward)
    # Use a dummy RNG key — the transformer has no stochastic ops at inference.
    rng = jax.random.PRNGKey(0)
    return transformed.apply(params, rng, embeddings, mask)
