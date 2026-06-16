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

"""TransformerModel: a self-contained wrapper around the Grok Transformer.

Owns the haiku transform and provides ``init`` / ``__call__`` helpers so callers
don't need to manage haiku boilerplate directly.
"""

from dataclasses import dataclass
from typing import Optional

import haiku as hk
import jax
import jax.numpy as jnp

from grok import Transformer, TransformerConfig, TransformerOutput


@dataclass
class TransformerModel:
    """High-level wrapper around the Grok Transformer haiku module.

    Attributes:
        config: TransformerConfig instance that fully describes the model.
    """

    config: TransformerConfig

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _build_transformer(self) -> Transformer:
        """Instantiate the underlying Transformer haiku module."""
        return self.config.make()

    def _forward_fn(
        self,
        embeddings: jax.Array,
        mask: jax.Array,
        candidate_start_offset: Optional[int] = None,
        positions: Optional[jax.Array] = None,
    ) -> TransformerOutput:
        """Raw forward pass – must be called inside a haiku transform."""
        transformer = self._build_transformer()
        return transformer(
            embeddings,
            mask,
            candidate_start_offset=candidate_start_offset,
            positions=positions,
        )

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def init(
        self,
        rng: jax.Array,
        embeddings: jax.Array,
        mask: jax.Array,
        candidate_start_offset: Optional[int] = None,
        positions: Optional[jax.Array] = None,
    ) -> hk.Params:
        """Initialise model parameters and return them.

        Args:
            rng:  JAX PRNG key.
            embeddings: Float array ``[B, T, D]``.
            mask: Boolean padding mask ``[B, T]``, ``True`` for valid tokens.
            candidate_start_offset: Optional candidate boundary position.
            positions: Optional custom RoPE positions ``[B, T]``.

        Returns:
            Haiku parameter dict.
        """
        transformed = hk.without_apply_rng(hk.transform(self._forward_fn))
        return transformed.init(rng, embeddings, mask, candidate_start_offset, positions)

    def __call__(
        self,
        params: hk.Params,
        embeddings: jax.Array,
        mask: jax.Array,
        candidate_start_offset: Optional[int] = None,
        positions: Optional[jax.Array] = None,
    ) -> TransformerOutput:
        """Run a forward pass with existing parameters.

        Args:
            params: Parameter dict from a previous ``init`` call.
            embeddings: Float array ``[B, T, D]``.
            mask: Boolean padding mask ``[B, T]``, ``True`` for valid tokens.
            candidate_start_offset: Optional candidate boundary position.
            positions: Optional custom RoPE positions ``[B, T]``.

        Returns:
            ``TransformerOutput`` named-tuple with ``.embeddings`` of shape
            ``[B, T, D]``.
        """
        transformed = hk.without_apply_rng(hk.transform(self._forward_fn))
        return transformed.apply(params, embeddings, mask, candidate_start_offset, positions)


__all__ = ["TransformerModel"]
