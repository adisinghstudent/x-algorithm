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

"""High-level inference utilities for the Grok transformer.

This module provides ready-to-use helpers that wrap the :class:`Transformer`
Haiku module in a :func:`haiku.transform` call and run a forward pass, hiding
the boilerplate of parameter initialisation and application from callers that
just want to run the model.

Typical usage::

    import jax
    import jax.numpy as jnp
    from grok_transformer import TransformerConfig
    from grok_transformer.inference import run_transformer

    config = TransformerConfig(
        emb_size=256, key_size=64, num_q_heads=4, num_kv_heads=4, num_layers=4
    )
    rng = jax.random.PRNGKey(0)
    embeddings = jnp.zeros((1, 16, 256), dtype=jnp.bfloat16)
    mask = jnp.ones((1, 16), dtype=jnp.bool_)

    output = run_transformer(config, embeddings, mask, rng=rng)
    print(output.embeddings.shape)  # (1, 16, 256)
"""

from typing import Optional

import haiku as hk
import jax
import jax.numpy as jnp

from .config import TransformerConfig
from .layers import TransformerOutput
from .model import Transformer


def run_transformer(
    config: TransformerConfig,
    embeddings: jax.Array,
    mask: jax.Array,
    candidate_start_offset: Optional[int] = None,
    positions: Optional[jax.Array] = None,
    rng: Optional[jax.Array] = None,
    params: Optional[hk.Params] = None,
) -> TransformerOutput:
    """Run a single forward pass of the transformer described by ``config``.

    This helper wraps the :class:`Transformer` Haiku module in
    :func:`haiku.transform`, initialises parameters (or reuses provided ones),
    and calls the model.

    When ``params`` is ``None`` the parameters are freshly initialised with
    the provided ``rng`` key and the forward pass uses those parameters.  When
    ``params`` is provided, ``rng`` is still required by Haiku's ``apply`` call
    but is not used for any stochastic operations (the transformer is
    deterministic at inference time).

    Args:
        config: :class:`TransformerConfig` describing the model architecture.
        embeddings: Float array of shape ``[B, T, D]`` containing the input
            token embeddings.
        mask: Boolean or float array of shape ``[B, T]`` where ``True`` / ``1``
            indicates a valid (non-padded) position.
        candidate_start_offset: When provided, activates the recommendation-
            system attention mask (see :class:`Transformer` for details).
        positions: Optional custom RoPE position array of shape ``[B, T]``.
            Defaults to standard sequential positions when ``None``.
        rng: JAX PRNGKey used for parameter initialisation and Haiku's
            ``init`` / ``apply`` calls.  Defaults to ``jax.random.PRNGKey(0)``
            when ``None``.
        params: Pre-existing Haiku parameter pytree.  When provided the model
            runs ``apply`` with these parameters instead of calling ``init``.

    Returns:
        :class:`~grok_transformer.layers.TransformerOutput` containing the
        final hidden states of shape ``[B, T, D]``.  Note: no final layer norm
        has been applied; use :func:`~grok_transformer.model.layer_norm` on
        the output if needed before projecting to logits.

    Example::

        output = run_transformer(config, embeddings, mask)
        logits = jnp.dot(output.embeddings, unembedding_matrix)
    """
    if rng is None:
        rng = jax.random.PRNGKey(0)

    def _forward(embeddings, mask):
        model = config.make()
        return model(
            embeddings,
            mask,
            candidate_start_offset=candidate_start_offset,
            positions=positions,
        )

    transformed = hk.transform(_forward)

    if params is None:
        params = transformed.init(rng, embeddings, mask)

    return transformed.apply(params, rng, embeddings, mask)
