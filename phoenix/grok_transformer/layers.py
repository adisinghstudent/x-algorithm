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

"""Transformer layer building blocks for the Grok architecture.

This module contains:
- Named-tuple output containers: :class:`MHAOutput`, :class:`DecoderOutput`,
  :class:`TransformerOutput`
- Helper functions: :func:`ffn_size`, :func:`hk_rms_norm`, :func:`rotate_half`
- Haiku modules: :class:`Linear`, :class:`RMSNorm`, :class:`RotaryEmbedding`,
  :class:`MultiHeadAttention`, :class:`MHABlock`, :class:`DenseBlock`,
  :class:`DecoderLayer`
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence, Union

import haiku as hk
import jax
import jax.numpy as jnp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output containers
# ---------------------------------------------------------------------------


class MHAOutput(NamedTuple):
    """Outputs of the multi-head attention operation.

    Attributes:
        embeddings: Output tensor of shape ``[B, T, D]``.
    """

    embeddings: jax.Array


class DecoderOutput(NamedTuple):
    """Outputs of a single decoder layer.

    Attributes:
        embeddings: Output tensor of shape ``[B, T, D]``.
    """

    embeddings: jax.Array


class TransformerOutput(NamedTuple):
    """Outputs of the full transformer stack.

    Attributes:
        embeddings: Output tensor of shape ``[B, T, D]``.
    """

    embeddings: jax.Array


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def ffn_size(emb_size: int, widening_factor: float) -> int:
    """Compute the feed-forward network hidden size.

    The size is derived as ``floor(widening_factor * emb_size * 2/3)`` then
    rounded up to the nearest multiple of 8 for hardware efficiency.

    Args:
        emb_size: Model embedding dimensionality.
        widening_factor: Multiplier controlling FFN width.

    Returns:
        Hidden-layer size for the FFN, guaranteed to be a multiple of 8.
    """
    _ffn_size = int(widening_factor * emb_size) * 2 // 3
    _ffn_size = _ffn_size + (8 - _ffn_size) % 8  # ensure it's a multiple of 8
    logger.debug(f"emd_size: {emb_size} adjusted ffn_size: {_ffn_size}")
    return _ffn_size


def hk_rms_norm(
    x: jax.Array,
    fixed_scale: bool = False,
) -> jax.Array:
    """Apply RMSNorm to ``x`` along the last axis.

    A new :class:`RMSNorm` module is created for each call so that Haiku
    assigns it a unique scope and trainable scale parameter.

    Args:
        x: Input array of any shape.
        fixed_scale: When ``True`` the scale parameter is frozen at 1.0
            (``create_scale=False``).

    Returns:
        Normalised array with the same shape and dtype as ``x``.
    """
    ln = RMSNorm(axis=-1, create_scale=not fixed_scale)
    return ln(x)


def rotate_half(x: jax.Array) -> jax.Array:
    """Obtain the rotated counterpart of each feature.

    Splits the last dimension in half, negates the second half, and
    concatenates ``[-x2, x1]`` — the standard RoPE rotation operation.

    Args:
        x: Input array whose last dimension has even size.

    Returns:
        Array of the same shape as ``x`` with halves rotated.
    """
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((-x2, x1), axis=-1)


# ---------------------------------------------------------------------------
# Core Haiku modules
# ---------------------------------------------------------------------------


class Linear(hk.Linear):
    """A linear projection layer that always initialises weights to zero.

    Inherits from :class:`hk.Linear` and overrides ``__call__`` to ensure
    weights are stored in ``float32`` while accepting mixed-precision inputs.

    Args:
        output_size: Size of the output feature dimension.
        with_bias: Whether to add a trainable bias vector.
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
        """Compute a linear transform of *inputs*.

        Args:
            inputs: Input array of shape ``[..., input_size]``.

        Returns:
            Transformed array of shape ``[..., output_size]`` cast back to
            the input dtype.

        Raises:
            ValueError: If ``inputs`` is a scalar (0-D array).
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
    """Root-mean-square layer normalisation.

    Extends :class:`hk.RMSNorm` to always initialise the scale to zero and
    keep parameters in ``float32`` while supporting mixed-precision inputs.

    Args:
        axis: Axis or axes to normalise over.
        eps: Small constant for numerical stability.
        name: Optional Haiku module name.
        create_scale: Whether to learn a per-feature scale parameter.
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
        """Normalise *inputs* using root-mean-square statistics.

        Args:
            inputs: Input array of any shape.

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


class RotaryEmbedding(hk.Module):
    """Rotary position embeddings (RoPE).

    Applies rotary embeddings to the input sequence tensor as described in
    `RoFormer: Enhanced Transformer with Rotary Position Embedding
    <https://arxiv.org/abs/2104.09864>`_.

    Attributes:
        dim: Dimensionality of the feature vectors (must be even).
        base_exponent: Base exponent used to compute per-dimension frequencies.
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
        assert self.dim % 2 == 0

    def __call__(
        self,
        x: jax.Array,
        seq_dim: int,
        offset: jax.Array,
        const_position: Optional[int] = None,
        t: Optional[jax.Array] = None,
    ) -> jax.Array:
        """Apply rotary embeddings to *x*.

        Args:
            x: Input array, e.g. queries or keys of shape ``[B, T, H, D]``.
            seq_dim: Which dimension of ``x`` is the sequence length.
            offset: Scalar or per-batch position offset, used when ``t`` is
                ``None`` and ``const_position`` is ``None``.
            const_position: When set, every position is treated as this fixed
                integer value (useful for caching).
            t: Explicit position array of shape ``[B, T]``.  When provided,
                ``offset`` and ``const_position`` are ignored.

        Returns:
            Array of the same shape and dtype as ``x`` with RoPE applied.
        """
        fprop_dtype = x.dtype
        # Compute the per-dimension frequencies
        exponents = jnp.arange(0, self.dim, 2, dtype=jnp.float32)
        inv_freq = jnp.asarray(
            1.0 / (self.base_exponent ** (exponents / self.dim)), dtype=jnp.float32
        )

        if jnp.shape(offset) == ():
            # Offset can be a scalar or one offset per batch element.
            offset = jnp.expand_dims(offset, 0)

        # Compute the per element phase (to pass into sin and cos)
        if const_position:
            t = const_position * jnp.ones(
                (
                    1,
                    x.shape[seq_dim],
                ),
                dtype=jnp.float32,
            )
        elif t is None:
            t = jnp.arange(x.shape[seq_dim], dtype=jnp.float32) + jnp.expand_dims(offset, -1)
        phase = jnp.einsum("bi,j->bij", t, inv_freq)
        phase = jnp.tile(phase, reps=(1, 2))[:, :, None, :]

        x = x * jnp.cos(phase) + rotate_half(x) * jnp.sin(phase)
        x = x.astype(fprop_dtype)

        return x


class MultiHeadAttention(hk.Module):
    """Multi-head attention with grouped-query attention (GQA) support.

    Supports standard multi-head attention as well as grouped-query attention
    where the number of key/value heads is smaller than the number of query
    heads.

    Args:
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value heads.
        key_size: Per-head key/query feature dimensionality.
        with_bias: Whether to use biases in linear projections.
        value_size: Per-head value feature dimensionality.  Defaults to
            ``key_size``.
        model_size: Output dimensionality.  Defaults to
            ``key_size * num_q_heads``.
        attn_output_multiplier: Scalar multiplier applied to attention logits
            before the softmax (effectively an inverse temperature).
        name: Optional Haiku module name.
    """

    def __init__(
        self,
        num_q_heads: int,
        num_kv_heads: int,
        key_size: int,
        *,
        with_bias: bool = True,
        value_size: Optional[int] = None,
        model_size: Optional[int] = None,
        attn_output_multiplier: float = 1.0,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(name=name)
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.key_size = key_size
        self.value_size = value_size or key_size
        self.model_size = model_size or key_size * num_q_heads
        self.attn_output_multiplier = attn_output_multiplier
        self.with_bias = with_bias

    def __call__(
        self,
        query: jax.Array,
        key: jax.Array,
        value: jax.Array,
        mask: jax.Array,
        positions: Optional[jax.Array] = None,
    ) -> MHAOutput:
        """Run multi-head attention.

        Args:
            query: Query tensor of shape ``[B, T, D]``.
            key: Key tensor of shape ``[B, S, D]``.
            value: Value tensor of shape ``[B, S, D]``.
            mask: Boolean/float attention mask of shape
                ``[B or 1, 1, T or 1, S or 1]``.  Positions where the mask
                is falsy receive logit ``-1e30``.
            positions: Optional RoPE position array of shape ``[B, T]``.

        Returns:
            :class:`MHAOutput` containing the attended embeddings.
        """
        # In shape hints below, we suppress the leading dims [...] for brevity.
        # Hence e.g. [A, B] should be read in every case as [..., A, B].
        projection = self._linear_projection

        # Check that the keys and values have consistent batch size and sequence length.
        assert key.shape[:2] == value.shape[:2], f"key/value shape: {key.shape}/{value.shape}"

        if mask is not None:
            assert mask.ndim == 4
            assert mask.shape[0] in {
                1,
                query.shape[0],
            }, f"mask/query shape: {mask.shape}/{query.shape}"
            assert key.shape[0] in {
                1,
                query.shape[0],
            }, f"key/query shape: {key.shape}/{query.shape}"
            assert mask.shape[1] == 1
            assert mask.shape[2] in {
                1,
                query.shape[1],
            }, f"mask/query shape: {mask.shape}/{query.shape}"
            assert mask.shape[3] in {
                1,
                key.shape[1],
            }, f"mask/query shape: {mask.shape}/{key.shape}"

        # Compute key/query/values (overload K/Q/V to denote the respective sizes).
        assert self.num_q_heads % self.num_kv_heads == 0
        query_heads = projection(query, self.key_size, self.num_q_heads, name="query")
        key_heads = projection(key, self.key_size, self.num_kv_heads, name="key")
        value_heads = projection(value, self.value_size, self.num_kv_heads, name="value")

        rotate = RotaryEmbedding(dim=self.key_size, base_exponent=int(1e4))
        key_heads = rotate(key_heads, seq_dim=1, offset=0, t=positions)
        query_heads = rotate(query_heads, seq_dim=1, offset=0, t=positions)

        b, t, h, d = query_heads.shape
        _, _, kv_h, _ = key_heads.shape
        assert h % kv_h == 0, f"query_heads {h} must be a multiple of kv_heads {kv_h}"

        query_heads = jnp.reshape(query_heads, (b, t, kv_h, h // kv_h, d))

        # Compute attention weights.
        # Attention softmax is always carried out in fp32.
        attn_logits = jnp.einsum("...thHd,...Thd->...hHtT", query_heads, key_heads).astype(
            jnp.float32
        )
        attn_logits *= self.attn_output_multiplier
        max_attn_val = jnp.array(30.0, dtype=attn_logits.dtype)
        attn_logits = max_attn_val * jnp.tanh(attn_logits / max_attn_val)

        mask = mask[:, :, None, :, :]

        if mask is not None:
            if mask.ndim != attn_logits.ndim:
                raise ValueError(
                    f"Mask dimensionality {mask.ndim} must match logits dimensionality "
                    f"{attn_logits.ndim} for {mask.shape}/{attn_logits.shape}."
                )
            attn_logits = jnp.where(mask, attn_logits, -1e30)
        attn_weights = jax.nn.softmax(attn_logits).astype(query.dtype)  # [H, T', T]

        # Weight the values by the attention and flatten the head vectors.
        attn = jnp.einsum("...hHtT,...Thd->...thHd", attn_weights, value_heads)
        leading_dims = attn.shape[:2]
        attn = jnp.reshape(attn, (*leading_dims, -1))  # [T', H*V]

        # Apply another projection to get the final embeddings.
        final_projection = Linear(self.model_size, with_bias=False)
        return MHAOutput(final_projection(attn))

    @hk.transparent
    def _linear_projection(
        self,
        x: jax.Array,
        head_size: int,
        num_heads: int,
        name: Optional[str] = None,
    ) -> jax.Array:
        """Project *x* linearly and reshape into per-head tensors.

        Args:
            x: Input of shape ``[B, T, D]``.
            head_size: Per-head feature size.
            num_heads: Number of attention heads.
            name: Name for the underlying :class:`Linear` module.

        Returns:
            Tensor of shape ``[B, T, num_heads, head_size]``.
        """
        y = Linear(num_heads * head_size, with_bias=False, name=name)(x)
        *leading_dims, _ = x.shape
        return y.reshape((*leading_dims, num_heads, head_size))


@dataclass
class MHABlock(hk.Module):
    """Multi-head attention block with pre-norm.

    Wraps :class:`MultiHeadAttention` and exposes a simple interface that
    takes the full sequence as query, key, and value (self-attention).

    Attributes:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        key_size: Per-head key/query dimensionality.
        attn_output_multiplier: Scalar multiplier on attention logits.
    """

    num_q_heads: int
    num_kv_heads: int
    key_size: int
    attn_output_multiplier: float = 1.0

    @hk.transparent
    def __call__(
        self,
        inputs: jax.Array,  # [B, T, D]
        mask: jax.Array,  # [B, 1, T, T] or [B, 1, 1, T] or B[1, 1, 1, 1]
        positions: Optional[jax.Array] = None,
    ) -> MHAOutput:
        """Run self-attention on *inputs*.

        Args:
            inputs: Input tensor of shape ``[B, T, D]``.
            mask: Attention mask of shape ``[B, 1, T or 1, T or 1]``.
            positions: Optional RoPE positions of shape ``[B, T]``.

        Returns:
            :class:`MHAOutput` with ``embeddings`` of shape ``[B, T, D]``.
        """
        _, _, model_size = inputs.shape
        assert mask.ndim == 4, f"shape: {mask.shape}"
        assert mask.shape[2] in {1, inputs.shape[1]}, str(mask.shape)
        assert mask.shape[3] in {1, inputs.shape[1]}, str(mask.shape)
        side_input = inputs

        def attn_block(query, key, value, mask) -> MHAOutput:
            return MultiHeadAttention(
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                key_size=self.key_size,
                model_size=model_size,
                attn_output_multiplier=self.attn_output_multiplier,
            )(query, key, value, mask, positions=positions)

        attn_output = attn_block(inputs, side_input, side_input, mask)
        h_attn = attn_output.embeddings

        return MHAOutput(embeddings=h_attn)


@dataclass
class DenseBlock(hk.Module):
    """Gated feed-forward network (SwiGLU-style dense block).

    Uses two parallel linear projections followed by element-wise gating with
    GELU activation, mirroring the architecture in Grok-1.

    Attributes:
        num_q_heads: Number of query heads (passed through for bookkeeping).
        num_kv_heads: Number of key/value heads (passed through for bookkeeping).
        key_size: Per-head key dimensionality (passed through for bookkeeping).
        widening_factor: FFN width multiplier; see :func:`ffn_size`.
    """

    num_q_heads: int
    num_kv_heads: int
    key_size: int
    widening_factor: float = 4.0

    @hk.transparent
    def __call__(
        self,
        inputs: jax.Array,  # [B, T, D]
    ) -> jax.Array:  # [B, T, D]
        """Apply the gated dense block to *inputs*.

        Args:
            inputs: Input tensor of shape ``[B, T, D]``.

        Returns:
            Output tensor of shape ``[B, T, D]``.
        """
        _, _, model_size = inputs.shape
        h_v = Linear(
            ffn_size(model_size, self.widening_factor),
            with_bias=False,
            name="linear_v",
        )(inputs)
        h_w1 = jax.nn.gelu(
            Linear(
                ffn_size(model_size, self.widening_factor),
                with_bias=False,
            )(inputs)
        )
        h_dense = Linear(model_size, with_bias=False)(h_w1 * h_v)

        return h_dense


@dataclass
class DecoderLayer(hk.Module):
    """A single transformer decoder layer (attention + FFN with residual connections).

    Each layer applies:
    1. RMSNorm → Multi-head self-attention → RMSNorm → residual add
    2. RMSNorm → Dense (FFN) block → RMSNorm → residual add

    Attributes:
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value heads.
        key_size: Per-head key dimensionality.
        num_layers: Total number of layers in the stack (for bookkeeping).
        layer_index: Index of this layer within the stack.
        widening_factor: FFN width multiplier.
        name: Optional Haiku module name.
        attn_output_multiplier: Scalar multiplier on attention logits.
    """

    num_q_heads: int
    num_kv_heads: int
    key_size: int
    num_layers: int
    layer_index: Optional[int] = None
    widening_factor: float = 4.0
    name: Optional[str] = None
    attn_output_multiplier: float = 1.0

    def __call__(
        self,
        inputs: jax.Array,  # [B, T, D]
        mask: jax.Array,  # [B, 1, T, T] or [B, 1, 1, T]
        padding_mask: Optional[jax.Array],
        positions: Optional[jax.Array] = None,
    ) -> DecoderOutput:
        """Transform input embedding sequences to output embedding sequences.

        Args:
            inputs: Input tensor of shape ``[B, T, D]``.
            mask: Attention mask of shape ``[B, 1, T or 1, T or 1]``.
            padding_mask: Padding mask (unused, reserved for future use).
            positions: Optional RoPE positions of shape ``[B, T]``.

        Returns:
            :class:`DecoderOutput` with ``embeddings`` of shape ``[B, T, D]``.
        """
        del padding_mask  # Unused.

        def layer_norm(x):
            return hk_rms_norm(x)

        h = inputs

        attn_output = MHABlock(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            key_size=self.key_size,
            attn_output_multiplier=self.attn_output_multiplier,
        )(layer_norm(h), mask, positions=positions)
        h_attn = attn_output.embeddings

        h_attn = layer_norm(h_attn)
        h += h_attn

        def base_dense_block(h):
            h = DenseBlock(
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                key_size=self.key_size,
                widening_factor=self.widening_factor,
            )(h)
            return h

        h_dense = base_dense_block(layer_norm(h))

        h_dense = layer_norm(h_dense)
        h += h_dense

        return DecoderOutput(
            embeddings=h,
        )
