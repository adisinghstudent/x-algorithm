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

"""grok_transformer — public API for the Grok-based transformer backbone.

This package re-exports the core transformer symbols from ``grok`` and adds a
convenience ``inference()`` function that runs a single forward pass through the
model inside a Haiku transformed function, returning output embeddings.

Exported names
--------------
TransformerConfig
    Dataclass that holds all model hyperparameters and exposes a ``.make()``
    factory method that returns a ``Transformer`` instance.

TransformerModel
    Alias for ``Transformer`` — the main ``hk.Module`` that stacks decoder
    layers and produces contextualised output embeddings.

inference
    Convenience function: initialises parameters from a random key and runs
    a single forward pass, returning output embeddings as a JAX array.

Also re-exported for downstream consumers
-----------------------------------------
TrainingState, layer_norm, right_anchored_rope_positions, make_recsys_attn_mask
"""

from __future__ import annotations

from typing import Optional

import haiku as hk
import jax
import jax.numpy as jnp

# Re-export everything callers need from the underlying grok module.
from grok import (  # noqa: F401  (re-exported)
    TrainingState,
    TransformerConfig,
    Transformer as TransformerModel,
    layer_norm,
    make_recsys_attn_mask,
    right_anchored_rope_positions,
)

# Keep the original name available too so existing code can
# ``from grok_transformer import Transformer`` without changes.
from grok import Transformer  # noqa: F401


__all__ = [
    "TransformerConfig",
    "TransformerModel",
    "Transformer",
    "TrainingState",
    "layer_norm",
    "make_recsys_attn_mask",
    "right_anchored_rope_positions",
    "inference",
]


def inference(
    config: TransformerConfig,
    embeddings: jax.Array,
    mask: jax.Array,
    rng: jax.Array,
    candidate_start_offset: Optional[int] = None,
    positions: Optional[jax.Array] = None,
) -> jax.Array:
    """Run a single forward pass through a Transformer.

    Initialises parameters from *rng* (no pre-trained weights required) and
    returns the output embeddings produced by the model.  Useful for shape
    checks, integration tests, and quick experiments.

    Args:
        config: Hyperparameter configuration used to build the model.
        embeddings: Input embeddings of shape ``[B, T, D]`` where ``D`` must
            equal ``config.emb_size``.
        mask: Boolean padding mask of shape ``[B, T]``.  ``True`` for valid
            tokens, ``False`` for padding.
        rng: A JAX PRNG key used to initialise Haiku parameters.
        candidate_start_offset: Optional position offset separating user/history
            tokens from candidate tokens.  Forwarded directly to the model.
        positions: Optional custom RoPE position indices of shape ``[B, T]``.

    Returns:
        Output embeddings of shape ``[B, T, D]`` — same shape as *embeddings*.
    """

    def _forward(emb, msk):
        model = config.make()
        return model(emb, msk, candidate_start_offset=candidate_start_offset, positions=positions)

    transformed = hk.transform(_forward)
    params = transformed.init(rng, embeddings, mask)
    output = transformed.apply(params, rng, embeddings, mask)
    return output.embeddings
