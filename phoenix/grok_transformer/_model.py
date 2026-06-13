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

"""Internal implementation module for grok_transformer.

Exposes :class:`TransformerConfig`, :class:`TransformerModel`, and the
:func:`inference` convenience wrapper.  All public names are re-exported
through :mod:`grok_transformer.__init__`.
"""

from __future__ import annotations

from typing import Optional, Tuple

import haiku as hk
import jax
import jax.numpy as jnp

# Re-use the existing grok.py definitions so there is one source of truth.
from grok import (  # noqa: F401 – re-exported
    Transformer,
    TransformerConfig,
    TransformerOutput,
)

# Alias: callers that import from grok_transformer use `TransformerModel`.
TransformerModel = Transformer


def inference(
    config: TransformerConfig,
    embeddings: jax.Array,
    mask: Optional[jax.Array] = None,
    *,
    candidate_start_offset: Optional[int] = None,
    rng: Optional[jax.Array] = None,
) -> Tuple[TransformerOutput, hk.Params]:
    """Run a single forward pass of the transformer.

    Initialises fresh (zero-initialised) parameters and applies the model to
    *embeddings*.  This helper is intentionally stateless – it is meant for
    testing and one-shot inference, not for training loops where you would
    manage params externally.

    Parameters
    ----------
    config:
        Hyperparameter configuration used to construct the model.
    embeddings:
        Float array of shape ``[batch, seq_len, emb_size]``.
    mask:
        Boolean / float padding mask of shape ``[batch, seq_len]``.
        Defaults to all-ones (no padding).
    candidate_start_offset:
        If set, activates the recommendation-system attention mask.
    rng:
        PRNG key for parameter initialisation.  Defaults to
        ``jax.random.PRNGKey(0)``.

    Returns
    -------
    output : TransformerOutput
        Named tuple with an ``embeddings`` field of shape
        ``[batch, seq_len, emb_size]``.
    params : hk.Params
        The (zero-initialised) parameters used for this forward pass.
    """
    if rng is None:
        rng = jax.random.PRNGKey(0)

    batch, seq_len, _ = embeddings.shape

    if mask is None:
        mask = jnp.ones((batch, seq_len), dtype=jnp.bool_)

    def _forward(emb, msk):
        model = config.make()
        return model(emb, msk, candidate_start_offset=candidate_start_offset)

    transformed = hk.without_apply_rng(hk.transform(_forward))
    params = transformed.init(rng, embeddings, mask)
    output = transformed.apply(params, embeddings, mask)
    return output, params


__all__ = ["TransformerConfig", "TransformerModel", "inference"]
