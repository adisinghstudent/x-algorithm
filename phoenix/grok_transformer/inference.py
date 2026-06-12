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

"""Convenience inference functions for the Grok transformer.

These helpers wrap the Haiku ``transform`` boilerplate so callers do not need
to manage ``hk.transform`` / ``apply`` directly when doing single-shot
inference.

Example::

    import jax
    import jax.numpy as jnp
    from grok_transformer import TransformerConfig, run_transformer

    config = TransformerConfig(
        emb_size=256, key_size=64,
        num_q_heads=4, num_kv_heads=4, num_layers=2,
    )

    B, T, D = 2, 10, 256
    embeddings = jnp.zeros((B, T, D))
    padding_mask = jnp.ones((B, T), dtype=jnp.bool_)

    output = run_transformer(config, embeddings, padding_mask, seed=0)
    # output.embeddings: jax.Array of shape (2, 10, 256)
"""

from typing import Optional

import haiku as hk
import jax
import jax.numpy as jnp

from grok_transformer.config import TransformerConfig
from grok_transformer.model import TransformerOutput


def run_transformer(
    config: TransformerConfig,
    embeddings: jax.Array,
    padding_mask: jax.Array,
    seed: int = 0,
    candidate_start_offset: Optional[int] = None,
    positions: Optional[jax.Array] = None,
) -> TransformerOutput:
    """Run a single forward pass through the transformer.

    Creates a fresh set of zero-initialised parameters, runs the model, and
    returns the output.  Intended for quick experimentation and unit tests;
    for production use, initialise once and keep the params.

    Args:
        config: :class:`TransformerConfig` specifying model hyperparameters.
        embeddings: Input embeddings of shape ``[B, T, D]`` where ``D`` must
            equal ``config.emb_size``.
        padding_mask: Boolean mask of shape ``[B, T]``.  ``True`` marks valid
            (non-padding) positions.
        seed: Integer PRNG seed used for parameter initialisation.
        candidate_start_offset: When provided, the recommendation-system
            attention mask is used (see :func:`make_recsys_attn_mask`).
        positions: Optional custom RoPE positions of shape ``[B, T]``.

    Returns:
        :class:`TransformerOutput` with ``embeddings`` of shape ``[B, T, D]``.

    Example::

        output = run_transformer(config, embeddings, mask, seed=42)
        contextual_embeddings = output.embeddings  # [B, T, D]
    """

    def forward(emb: jax.Array, msk: jax.Array) -> TransformerOutput:
        transformer = config.make()
        return transformer(
            emb,
            msk,
            candidate_start_offset=candidate_start_offset,
            positions=positions,
        )

    transformed = hk.without_apply_rng(hk.transform(forward))
    params = transformed.init(jax.random.PRNGKey(seed), embeddings, padding_mask)
    return transformed.apply(params, embeddings, padding_mask)


def init_transformer_params(
    config: TransformerConfig,
    embeddings: jax.Array,
    padding_mask: jax.Array,
    seed: int = 0,
) -> hk.Params:
    """Initialise transformer parameters and return them without running the model.

    Useful when you want to keep parameters around across multiple ``apply``
    calls (e.g. during evaluation loops).

    Args:
        config: :class:`TransformerConfig` specifying model hyperparameters.
        embeddings: A sample input of shape ``[B, T, D]`` used only to trace
            the parameter shapes.
        padding_mask: Boolean mask of shape ``[B, T]``.
        seed: Integer PRNG seed.

    Returns:
        Haiku parameter pytree suitable for passing to a corresponding
        ``transformed.apply`` call.

    Example::

        params = init_transformer_params(config, sample_emb, sample_mask)
        output = hk.without_apply_rng(hk.transform(
            lambda e, m: config.make()(e, m)
        )).apply(params, embeddings, mask)
    """

    def forward(emb: jax.Array, msk: jax.Array) -> TransformerOutput:
        return config.make()(emb, msk)

    transformed = hk.without_apply_rng(hk.transform(forward))
    return transformed.init(jax.random.PRNGKey(seed), embeddings, padding_mask)
