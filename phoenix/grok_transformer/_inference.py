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

"""inference: convenience function for one-shot transformer forward passes.

This is useful for evaluation / offline scoring where callers don't want to
manage parameter dicts and haiku boilerplate manually.
"""

from typing import Optional

import jax
import jax.numpy as jnp

from grok_transformer._config import TransformerConfig
from grok_transformer._model import TransformerModel


def inference(
    config: TransformerConfig,
    embeddings: jax.Array,
    mask: Optional[jax.Array] = None,
    *,
    rng: Optional[jax.Array] = None,
    candidate_start_offset: Optional[int] = None,
    positions: Optional[jax.Array] = None,
) -> jax.Array:
    """Run a single forward pass through the transformer and return embeddings.

    Parameters are initialised fresh on every call (zero-weights as per the
    haiku ``Constant(0)`` initialisers in ``grok.py``).  This is intentional
    for the offline-inference use-case where callers typically load parameters
    from a checkpoint via ``TransformerModel.init`` + external param loading.

    Args:
        config: ``TransformerConfig`` describing the model architecture.
        embeddings: Input tensor of shape ``[B, T, D]``.
        mask: Optional boolean padding mask ``[B, T]``.  When ``None``, all
              positions are treated as valid (all-ones mask).
        rng: Optional JAX PRNG key for parameter initialisation.  Defaults to
             ``jax.random.PRNGKey(0)``.
        candidate_start_offset: If provided, candidates start at this offset.
        positions: Optional custom RoPE position array ``[B, T]``.

    Returns:
        Output embeddings of shape ``[B, T, D]`` (same shape as input).
    """
    if rng is None:
        rng = jax.random.PRNGKey(0)

    B, T, D = embeddings.shape
    if mask is None:
        mask = jnp.ones((B, T), dtype=jnp.bool_)

    model = TransformerModel(config=config)
    params = model.init(rng, embeddings, mask, candidate_start_offset, positions)
    output = model(params, embeddings, mask, candidate_start_offset, positions)
    return output.embeddings


__all__ = ["inference"]
