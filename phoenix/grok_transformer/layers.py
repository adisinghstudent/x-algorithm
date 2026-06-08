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

"""Low-level building blocks for the Grok transformer.

Contains:
* Output named-tuples (:class:`MHAOutput`, :class:`DecoderOutput`,
  :class:`TransformerOutput`).
* Helper functions :func:`ffn_size` and :func:`hk_rms_norm`.
* Parameterised modules :class:`Linear`, :class:`RMSNorm`,
  :class:`RotaryEmbedding`.
* Utility :func:`rotate_half` used by :class:`RotaryEmbedding`.
"""

from __future__ import annotations

import logging
from typing import NamedTuple, Optional, Sequence, Union

import haiku as hk
import jax
import jax.numpy as jnp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Named-tuple outputs
# ---------------------------------------------------------------------------


class MHAOutput(NamedTuple):
    """Output of a multi-head attention operation.

    Attributes:
        embeddings: Attended output of shape ``[B, T, D]``.
    """

    embeddings: jax.Array


class DecoderOutput(NamedTuple):
    """Output of a single transformer decoder layer.

    Attributes:
        embeddings: Layer output of shape ``[B, T, D]``.
    """

    embeddings: jax.Array


class TransformerOutput(NamedTuple):
    """Output of the full transformer stack.

    Attributes:
        embeddings: Final hidden-state sequence of shape ``[B, T, D]``.
    """

    embeddings: jax.Array


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def ffn_size(emb_size: int, widening_factor: float) -> int:
    """Compute the feed-forward network hidden dimension.

    The formula ``int(widening_factor * emb_size) * 2 // 3``, rounded up
    to the nearest multiple of 8, follows the SwiGLU convention from
    "GLU Variants Improve Transformer" (Noam Shazeer, 2020).

    Args:
        emb_size: Model embedding dimension.
        widening_factor: Multiplier applied before the ``* 2 // 3``
            correction.

    Returns:
        Integer FFN hidden dimension, always a multiple of 8.
    """
    _ffn_size = int(widening_factor * emb_size) * 2 // 3
    _ffn_size = _ffn_size + (8 - _ffn_size) % 8  # round up to multiple of 8
    logger.debug("emb_size: %d  adjusted ffn_size: %d", emb_size, _ffn_size)
    return _ffn_size


def hk_rms_norm(
    x: jax.Array,
    fixed_scale: bool = False,
) -> jax.Array:
    """Apply RMS layer normalisation to ``x``.

    A thin wrapper around :class:`RMSNorm` with ``axis=-1`` and a
    learned scale parameter (unless *fixed_scale* is ``True``).

    Args:
        x: Input array of arbitrary shape.
        fixed_scale: When ``True`` the scale is fixed at ``1`` (no
            learned parameter).

    Returns:
        Normalised array with the same shape and dtype as ``x``.
    """
    ln = RMSNorm(axis=-1, create_scale=not fixed_scale)
    return ln(x)


# ---------------------------------------------------------------------------
# Parameterised modules
# ---------------------------------------------------------------------------


class Linear(hk.Linear):
    """Linear projection that always stores weights in ``float32``.

    Extends :class:`hk.Linear` to explicitly store parameters as
    ``float32`` while casting the computation to the input dtype.  This
    keeps mixed-precision training stable when ``x`` is ``bfloat16``.

    Args:
        output_size: Number of output features.
        with_bias: Whether to include a bias term (default ``True``).
        name: Optional Haiku module name.
    """

    def __init__(
        self,
        output_size: int,
        with_bias: bool = True,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(
            output_size=output_size,
            with_bias=with_bias,
            name=name,
        )

    def __call__(  # type: ignore[override]
        self,
        inputs: jax.Array,
    ) -> jax.Array:
        """Compute ``inputs @ W + b`` in the input dtype.

        Args:
            inputs: Input array of shape ``[..., input_size]``.

        Returns:
            Output array of shape ``[..., output_size]`` with the same
            dtype as ``inputs``.

        Raises:
            ValueError: If ``inputs`` is a scalar (zero-dimensional).
        """
        fprop_dtype = inputs.dtype
        if not inputs.shape:
            raise ValueError("Input must not be scalar.")

        input_size = inputs.shape[-1]
        output_size = self.output_size

        w = hk.get_parameter(
            "w", [input_size, output_size], jnp.float32, init=hk.initializers.Constant(0)
        )

        out = jnp.dot(inputs, w.astype(fprop_dtype))
        if self.with_bias:
            b = hk.get_parameter(
                "b", [self.output_size], jnp.float32, init=hk.initializers.Constant(0)
            )
            b = jnp.broadcast_to(b, out.shape)
            out = out + b.astype(fprop_dtype)

        return out


class RMSNorm(hk.RMSNorm):
    """RMS normalisation with ``float32`` internal arithmetic.

    Extends :class:`hk.RMSNorm` to upcast inputs to ``float32`` before
    computing the RMS statistics and downcast back to the original dtype
    on output.  The optional learned scale parameter is also stored in
    ``float32``.

    Args:
        axis: Axis or axes over which to compute the RMS norm.
        eps: Small constant added to the RMS denominator for numerical
            stability.
        name: Optional Haiku module name.
        create_scale: When ``True`` (default) a learned scale parameter
            ``gamma`` is added.
    """

    def __init__(
        self,
        axis: Union[int, Sequence[int], slice],
        eps: float = 1e-5,
        name: Optional[str] = None,
        create_scale: bool = True,
    ) -> None:
        super().__init__(axis, eps, create_scale=create_scale, name=name)

    def __call__(self, inputs: jax.Array) -> jax.Array:
        """Normalise ``inputs`` by their root-mean-square.

        Args:
            inputs: Array of arbitrary shape.

        Returns:
            Normalised array with the same shape and dtype as ``inputs``.
        """
        fprop_dtype = inputs.dtype
        param_shape = (inputs.shape[-1],)
        if self.create_scale:
            scale = hk.get_parameter(
                "scale",
                param_shape,
                dtype=jnp.float32,
                init=hk.initializers.Constant(0),
            )
            scale = jnp.broadcast_to(scale.astype(jnp.float32), inputs.shape)
        else:
            scale = 1.0
        inputs = inputs.astype(jnp.float32)
        scale = jnp.float32(scale)
        mean_squared = jnp.mean(jnp.square(inputs), axis=[-1], keepdims=True)
        mean_squared = jnp.broadcast_to(mean_squared, inputs.shape)

        normed_inputs = inputs * jax.lax.rsqrt(mean_squared + self.eps)

        outputs = scale * normed_inputs

        return outputs.astype(fprop_dtype)


def rotate_half(x: jax.Array) -> jax.Array:
    """Split ``x`` along its last axis and rotate the two halves.

    Given ``x = [x1, x2]`` (split along last dim), returns
    ``[-x2, x1]``.  This is the key operation in RoPE that implements
    the complex-number rotation.

    Args:
        x: Array of shape ``[..., 2 * d]`` (last dim must be even).

    Returns:
        Array of the same shape as ``x``.
    """
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((-x2, x1), axis=-1)


class RotaryEmbedding(hk.Module):
    """Rotary position embeddings (RoPE).

    Applies sinusoidal rotary position embeddings to a sequence, as
    described in `RoFormer: Enhanced Transformer with Rotary Position
    Embedding <https://arxiv.org/abs/2104.09864>`_.

    The implementation supports four ways to specify positions:

    1. **Default** — sequential positions starting from ``offset``
       (scalar or per-batch).
    2. **const_position** — all tokens receive the same fixed position.
    3. **Custom ``t``** — caller supplies an explicit position array of
       shape ``[B, T]``.

    Args:
        dim: Dimension of the feature vectors to rotate.  Must be even.
        name: Optional Haiku module name.
        base_exponent: Base of the geometric frequency sequence
            (default ``10 000``).
    """

    def __init__(
        self,
        dim: int,
        name: Optional[str] = None,
        base_exponent: int = 10000,
    ) -> None:
        super().__init__(name)
        self.dim = dim
        self.base_exponent = base_exponent
        assert self.dim % 2 == 0, "dim must be even for RoPE"

    def __call__(
        self,
        x: jax.Array,
        seq_dim: int,
        offset: jax.Array,
        const_position: Optional[int] = None,
        t: Optional[jax.Array] = None,
    ) -> jax.Array:
        """Apply rotary embeddings to ``x``.

        Args:
            x: Input array of shape ``[..., T, dim]``.
            seq_dim: Axis index that corresponds to the sequence length.
            offset: Scalar or ``[B]`` integer offset added to sequential
                positions (ignored when ``const_position`` or ``t`` is
                provided).
            const_position: When set, every token receives this fixed
                position (overrides ``t`` and ``offset``).
            t: Explicit position array of shape ``[B, T]`` (overrides
                ``offset``; used by right-anchored RoPE).

        Returns:
            Array of the same shape and dtype as ``x``.
        """
        fprop_dtype = x.dtype
        exponents = jnp.arange(0, self.dim, 2, dtype=jnp.float32)
        inv_freq = jnp.asarray(
            1.0 / (self.base_exponent ** (exponents / self.dim)), dtype=jnp.float32
        )

        if jnp.shape(offset) == ():
            offset = jnp.expand_dims(offset, 0)

        if const_position:
            t = const_position * jnp.ones(
                (1, x.shape[seq_dim]),
                dtype=jnp.float32,
            )
        elif t is None:
            t = jnp.arange(x.shape[seq_dim], dtype=jnp.float32) + jnp.expand_dims(offset, -1)

        phase = jnp.einsum("bi,j->bij", t, inv_freq)
        phase = jnp.tile(phase, reps=(1, 2))[:, :, None, :]

        x = x * jnp.cos(phase) + rotate_half(x) * jnp.sin(phase)
        x = x.astype(fprop_dtype)

        return x
