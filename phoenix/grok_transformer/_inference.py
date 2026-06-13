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

"""Inference helper for grok_transformer.

``inference(config, embeddings, mask)`` wraps the transformer in a Haiku
``without_apply_rng`` transform, initialises random parameters, and returns
the output embeddings produced by a single forward pass.

The function is intentionally side-effect-free (no file I/O, no global
state): every call initialises fresh parameters from a provided or default
PRNGKey, runs the forward pass, and returns the result.  It is suited for
unit tests and quick experiments; production code should build the Haiku
transform manually to reuse compiled XLA computations across batches.
"""

from typing import Optional

import haiku as hk
import jax
import jax.numpy as jnp

from grok import Transformer as TransformerModel
from grok import TransformerConfig


def inference(
    config: TransformerConfig,
    embeddings: jax.Array,
    mask: jax.Array,
    *,
    candidate_start_offset: Optional[int] = None,
    rng_key: Optional[jax.Array] = None,
) -> jax.Array:
    """Run a single forward pass through the transformer and return embeddings.

    The function creates a fresh set of zero-initialised parameters on every
    call (matching ``grok.py``'s Linear/RMSNorm initialisers) so it requires
    no pre-trained checkpoint.  For production use, callers should build the
    ``hk.transform`` themselves and supply real parameters.

    Args:
        config: ``TransformerConfig`` describing the architecture.
        embeddings: Float array of shape ``[batch, seq_len, emb_size]``.
        mask: Boolean / float padding mask of shape ``[batch, seq_len]``,
            where ``True`` / ``1`` marks valid (non-padding) positions.
        candidate_start_offset: If given, enables the recsys attention mask
            where candidates only attend to user+history and themselves.
        rng_key: JAX PRNG key used to initialise parameters.  Defaults to
            ``jax.random.PRNGKey(0)``.

    Returns:
        Output embeddings of shape ``[batch, seq_len, emb_size]``.
    """
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)

    def _forward(embeddings: jax.Array, mask: jax.Array) -> jax.Array:
        model: TransformerModel = config.make()  # type: ignore[assignment]
        out = model(embeddings, mask, candidate_start_offset=candidate_start_offset)
        return out.embeddings

    fn = hk.without_apply_rng(hk.transform(_forward))
    params = fn.init(rng_key, embeddings, mask)
    return fn.apply(params, embeddings, mask)
