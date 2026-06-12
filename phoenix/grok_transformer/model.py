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

"""Grok-based transformer model components.

This module contains the full decoder-only transformer stack adapted from the
`Grok-1 open-source release <https://github.com/xai-org/grok-1>`_ by xAI, and
ported here for recommendation-system use cases.

Architecture highlights:

* **Grouped-query attention (GQA)** — ``num_q_heads`` query heads share a smaller
  set of ``num_kv_heads`` key-value heads, reducing the KV cache footprint.
* **Rotary positional embeddings (RoPE)** — applied to query and key projections
  inside :class:`MultiHeadAttention`.
* **RMS normalisation** — used in place of LayerNorm; scale parameter
  is zero-initialised.
* **SwiGLU feed-forward block** — a gated variant that computes
  ``GELU(Wx) ⊙ Vx`` before the output projection.

Public API (re-exported from :mod:`grok_transformer`)::

    TransformerOutput, TransformerConfig, Transformer
"""

import logging
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence, Union

import haiku as hk
import jax
import jax.numpy as jnp

from grok_transformer.masks import make_recsys_attn_mask

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Named-tuple output containers
# ---------------------------------------------------------------------------


class MHAOutput(NamedTuple):
    """Output of a single :class:`MultiHeadAttention` call.

    Attributes:
        embeddings: Attended output of shape ``[B, T, D]``.
    """

    embeddings: jax.Array


class DecoderOutput(NamedTuple):
    """Output of a single :class:`DecoderLayer`.

    Attributes:
        embeddings: Layer output of shape ``[B, T, D]``.
    """

    embeddings: jax.Array


class TransformerOutput(NamedTuple):
    """Final output of :class:`Transformer`.

    Attributes:
        embeddings: Transformer output of shape ``[B, T, D]``.  Each position
            contains a contextualised representation of the input token.
    """

    embeddings: jax.Array


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def ffn_size(emb_size: int, widening_factor: float) -> int:
    """Compute the hidden dimension of the SwiGLU feed-forward block.

    The raw intermediate size ``widening_factor * emb_size * 2 / 3`` is
    rounded up to the nearest multiple of 8 for hardware-friendly shapes.

    Args:
        emb_size: Token embedding / model dimension.
        widening_factor: FFN widening multiplier.

    Returns:
        Adjusted FFN hidden dimension, a multiple of 8.
    """
    _ffn_size = int(widening_factor * emb_size) * 2 // 3
    _ffn_size = _ffn_size + (8 - _ffn_size) % 8  # ensure it's a multiple of 8
    logger.debug(f"emb_size: {emb_size} adjusted ffn_size: {_ffn_size}")
    return _ffn_size


def hk_rms_norm(
    x: jax.Array,
    fixed_scale: bool = False,
) -> jax.Array:
    """Apply a per-feature RMS normalisation to ``x``.

    A fresh :class:`RMSNorm` instance is created for each call (Haiku
    deduplicates the parameters by name within a ``transform`` scope).

    Args:
        x: Input array of any shape; normalisation is applied along the last
            axis.
        fixed_scale: When ``True``, no learnable scale parameter is created
            (equivalent to :class:`RMSNorm` with ``create_scale=False``).

    Returns:
        Normalised array with the same shape and dtype as ``x``.
    """
    ln = RMSNorm(axis=-1, create_scale=not fixed_scale)
    return ln(x)


def layer_norm(x: jax.Array) -> jax.Array:
    """Convenience wrapper: apply RMS normalisation with a learnable scale.

    Equivalent to ``hk_rms_norm(x, fixed_scale=False)``.

    Args:
        x: Input array of any shape.

    Returns:
        RMS-normalised array with the same shape and dtype as ``x``.
    """
    return hk_rms_norm(x)


def rotate_half(x: jax.Array) -> jax.Array:
    """Produce the rotated counterpart of each feature pair for RoPE.

    Splits the last axis of ``x`` into two halves ``(x1, x2)`` and returns
    ``(-x2, x1)`` concatenated along the same axis.

    Args:
        x: Input array whose last dimension is even.

    Returns:
        Array with the same shape as ``x``.
    """
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((-x2, x1), axis=-1)


# ---------------------------------------------------------------------------
# Core modules
# ---------------------------------------------------------------------------


class Linear(hk.Linear):
    """A linear layer with zero-initialised weights and optional bias.

    Extends :class:`hk.Linear` with a custom zero-init for weights, matching
    the Grok-1 checkpoint initialisation convention.

    Args:
        output_size: Number of output features.
        with_bias: When ``True`` (default), a zero-initialised bias is added.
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
        """Compute a linear transform of the input.

        Args:
            inputs: Input array of shape ``[..., input_size]``.  Must not be
                scalar.

        Returns:
            Output array of shape ``[..., output_size]``, cast to the same
            dtype as ``inputs``.
        """
        fprop_dtype = inputs.dtype
        if not inputs.shape:
            raise ValueError("Input must not be scalar.")

        input_size = inputs.shape[-1]
        output_size = self.output_size

        w = hk.get_parameter(
            "w",
            [input_size, output_size],
            jnp.float32,
            init=hk.initializers.Constant(0),
        )

        out = jnp.dot(inputs, w.astype(fprop_dtype))
        if self.with_bias:
            b = hk.get_parameter(
                "b",
                [self.output_size],
                jnp.float32,
                init=hk.initializers.Constant(0),
            )
            b = jnp.broadcast_to(b, out.shape)
            out = out + b.astype(fprop_dtype)

        return out


class RMSNorm(hk.RMSNorm):
    """RMS normalisation with zero-initialised scale.

    Extends :class:`hk.RMSNorm` to use a zero-init scale parameter (rather
    than the default ones-init) and to preserve the input dtype (computation
    is done in float32 and cast back).

    Args:
        axis: Axis or axes over which to compute the RMS.
        eps: Small constant for numerical stability.  Default ``1e-5``.
        name: Optional Haiku module name.
        create_scale: When ``True`` (default), a learnable scale parameter is
            created.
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
        """Normalise ``inputs`` by their RMS, optionally scaling the result.

        Args:
            inputs: Array of any shape.

        Returns:
            Normalised array with the same shape as ``inputs`` and the same
            dtype.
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
    """Rotary positional embeddings (RoPE).

    Applies RoPE to the input tensor as described in
    `Su et al. 2021 <https://arxiv.org/abs/2104.09864>`_.  The encoding
    rotates pairs of features by angles that depend on both the feature
    dimension and the sequence position.

    Args:
        dim: Number of features to rotate.  Must be even.
        name: Optional Haiku module name.
        base_exponent: Base for the geometric frequency sequence.
            Default ``10000``.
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
        assert self.dim % 2 == 0, "RoPE dimension must be even."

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
            x: Input array.  The axis indexed by ``seq_dim`` is the sequence
                dimension.
            seq_dim: Which axis of ``x`` is the sequence dimension.
            offset: Scalar or ``[B]`` integer offset to add to token positions.
            const_position: When set, every token in the sequence is assigned
                this single position (useful for cached decoding).
            t: Custom position sequence of shape ``[B, T]``.  When provided,
                ``offset`` and ``const_position`` are ignored.

        Returns:
            Array with the same shape and dtype as ``x`` with RoPE applied.
        """
        fprop_dtype = x.dtype
        # Per-dimension inverse frequencies.
        exponents = jnp.arange(0, self.dim, 2, dtype=jnp.float32)
        inv_freq = jnp.asarray(
            1.0 / (self.base_exponent ** (exponents / self.dim)),
            dtype=jnp.float32,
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
        return x.astype(fprop_dtype)


class MultiHeadAttention(hk.Module):
    """Multi-head attention with grouped query attention (GQA) and RoPE.

    ``num_q_heads`` query heads share ``num_kv_heads`` key-value heads.  The
    ratio ``num_q_heads // num_kv_heads`` determines the number of queries per
    KV group (standard MHA corresponds to a ratio of 1).

    Args:
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key-value attention heads.
        key_size: Dimensionality of each key / query head.
        with_bias: Whether to add a bias to the output projection.
        value_size: Dimensionality of each value head.  Defaults to
            ``key_size``.
        model_size: Model / output dimensionality.  Defaults to
            ``key_size * num_q_heads``.
        attn_output_multiplier: Scalar applied to attention logits before the
            tanh-clamping gate.  Larger values sharpen the attention
            distribution; default ``1.0`` leaves logits unchanged.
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
        """Compute multi-head attention.

        Args:
            query: Query tensor of shape ``[B, T_q, D]``.
            key: Key tensor of shape ``[B, T_kv, D]``.
            value: Value tensor of shape ``[B, T_kv, D]``.
            mask: Boolean / float mask of shape ``[B, 1, T_q, T_kv]`` (or
                broadcast-compatible shapes).  A value of ``1`` / ``True``
                means "allowed to attend".
            positions: Optional custom RoPE positions of shape ``[B, T]``.

        Returns:
            :class:`MHAOutput` containing the attended output of shape
            ``[B, T_q, model_size]``.
        """
        projection = self._linear_projection

        assert key.shape[:2] == value.shape[:2], (
            f"key/value batch+seq mismatch: {key.shape}/{value.shape}"
        )

        if mask is not None:
            assert mask.ndim == 4
            assert mask.shape[0] in {1, query.shape[0]}, (
                f"mask/query batch mismatch: {mask.shape}/{query.shape}"
            )
            assert key.shape[0] in {1, query.shape[0]}, (
                f"key/query batch mismatch: {key.shape}/{query.shape}"
            )
            assert mask.shape[1] == 1
            assert mask.shape[2] in {1, query.shape[1]}, (
                f"mask/query seq mismatch: {mask.shape}/{query.shape}"
            )
            assert mask.shape[3] in {1, key.shape[1]}, (
                f"mask/key seq mismatch: {mask.shape}/{key.shape}"
            )

        assert self.num_q_heads % self.num_kv_heads == 0
        query_heads = projection(query, self.key_size, self.num_q_heads, name="query")
        key_heads = projection(key, self.key_size, self.num_kv_heads, name="key")
        value_heads = projection(value, self.value_size, self.num_kv_heads, name="value")

        # Apply rotary positional embeddings to queries and keys.
        rotate = RotaryEmbedding(dim=self.key_size, base_exponent=int(1e4))
        key_heads = rotate(key_heads, seq_dim=1, offset=0, t=positions)
        query_heads = rotate(query_heads, seq_dim=1, offset=0, t=positions)

        b, t, h, d = query_heads.shape
        _, _, kv_h, _ = key_heads.shape
        assert h % kv_h == 0, f"query_heads {h} must be a multiple of kv_heads {kv_h}"

        # Reshape queries to expose the GQA grouping dimension.
        query_heads = jnp.reshape(query_heads, (b, t, kv_h, h // kv_h, d))

        # Compute scaled dot-product attention in float32 for stability.
        attn_logits = jnp.einsum(
            "...thHd,...Thd->...hHtT", query_heads, key_heads
        ).astype(jnp.float32)
        attn_logits *= self.attn_output_multiplier

        # Tanh-clamp to ±30 to prevent gradient explosions.
        max_attn_val = jnp.array(30.0, dtype=attn_logits.dtype)
        attn_logits = max_attn_val * jnp.tanh(attn_logits / max_attn_val)

        if mask is not None:
            mask = mask[:, :, None, :, :]

        if mask is not None:
            if mask.ndim != attn_logits.ndim:
                raise ValueError(
                    f"Mask dimensionality {mask.ndim} must match logits "
                    f"dimensionality {attn_logits.ndim} for "
                    f"{mask.shape}/{attn_logits.shape}."
                )
            attn_logits = jnp.where(mask, attn_logits, -1e30)

        attn_weights = jax.nn.softmax(attn_logits).astype(query.dtype)

        # Weighted sum of values; flatten the head dimension.
        attn = jnp.einsum("...hHtT,...Thd->...thHd", attn_weights, value_heads)
        leading_dims = attn.shape[:2]
        attn = jnp.reshape(attn, (*leading_dims, -1))  # [B, T, H*V]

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
        """Project ``x`` to ``[..., num_heads, head_size]``."""
        y = Linear(num_heads * head_size, with_bias=False, name=name)(x)
        *leading_dims, _ = x.shape
        return y.reshape((*leading_dims, num_heads, head_size))


@dataclass
class MHABlock(hk.Module):
    """Multi-head attention block (no residual or layer norm).

    A thin wrapper around :class:`MultiHeadAttention` that validates the
    expected mask shape conventions before calling attention.

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key-value heads.
        key_size: Dimensionality of each attention head.
        attn_output_multiplier: Passed to :class:`MultiHeadAttention`.
    """

    num_q_heads: int
    num_kv_heads: int
    key_size: int
    attn_output_multiplier: float = 1.0

    @hk.transparent
    def __call__(
        self,
        inputs: jax.Array,  # [B, T, D]
        mask: jax.Array,  # [B, 1, T, T] or [B, 1, 1, T] or [B, 1, 1, 1]
        positions: Optional[jax.Array] = None,
    ) -> MHAOutput:
        """Apply self-attention to ``inputs``.

        Args:
            inputs: Input tensor of shape ``[B, T, D]``.
            mask: Attention mask of shape ``[B, 1, T_q, T_kv]`` (or
                broadcast-compatible).
            positions: Optional custom RoPE position tensor.

        Returns:
            :class:`MHAOutput` with attended embeddings of shape ``[B, T, D]``.
        """
        _, _, model_size = inputs.shape
        assert mask.ndim == 4, f"Expected 4-D mask, got shape: {mask.shape}"
        assert mask.shape[2] in {1, inputs.shape[1]}, str(mask.shape)
        assert mask.shape[3] in {1, inputs.shape[1]}, str(mask.shape)

        def attn_block(query, key, value, mask) -> MHAOutput:
            return MultiHeadAttention(
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                key_size=self.key_size,
                model_size=model_size,
                attn_output_multiplier=self.attn_output_multiplier,
            )(query, key, value, mask, positions=positions)

        attn_output = attn_block(inputs, inputs, inputs, mask)
        return MHAOutput(embeddings=attn_output.embeddings)


@dataclass
class DenseBlock(hk.Module):
    """SwiGLU feed-forward block.

    Implements the gated FFN variant: ``output = Linear(GELU(W₁·x) ⊙ W_v·x)``
    where ``⊙`` is element-wise multiplication and ``W₁``, ``W_v`` share the
    same intermediate width (``ffn_size``).

    Args:
        num_q_heads: Passed through for shape compatibility (unused in FFN).
        num_kv_heads: Passed through for shape compatibility (unused in FFN).
        key_size: Passed through for shape compatibility (unused in FFN).
        widening_factor: Intermediate width multiplier.  Default ``4.0``.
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
        """Apply SwiGLU FFN to ``inputs``.

        Args:
            inputs: Input tensor of shape ``[B, T, D]``.

        Returns:
            Output tensor of shape ``[B, T, D]``.
        """
        _, _, model_size = inputs.shape
        hidden_dim = ffn_size(model_size, self.widening_factor)

        h_v = Linear(hidden_dim, with_bias=False, name="linear_v")(inputs)
        h_w1 = jax.nn.gelu(Linear(hidden_dim, with_bias=False)(inputs))
        h_dense = Linear(model_size, with_bias=False)(h_w1 * h_v)

        return h_dense


@dataclass
class DecoderLayer(hk.Module):
    """A single transformer decoder layer (pre-norm architecture).

    Applies the following operations in order:

    1. ``h = h + RMSNorm(MHABlock(h, mask))`` (attention sub-layer)
    2. ``h = h + RMSNorm(DenseBlock(h))`` (FFN sub-layer)

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key-value heads.
        key_size: Dimensionality of each attention head.
        num_layers: Total number of layers in the transformer (informational).
        layer_index: Index of this layer (informational / for debug naming).
        widening_factor: FFN widening multiplier.  Default ``4.0``.
        name: Optional Haiku module name.
        attn_output_multiplier: Attention logit scaling factor.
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
        """Transform input embeddings through one decoder layer.

        Args:
            inputs: Input tensor of shape ``[B, T, D]``.
            mask: Attention mask of shape ``[B, 1, T, T]``.
            padding_mask: Padding mask of shape ``[B, T]``.  Currently unused;
                kept for API compatibility.
            positions: Optional custom RoPE positions of shape ``[B, T]``.

        Returns:
            :class:`DecoderOutput` with output embeddings of shape ``[B, T, D]``.
        """
        del padding_mask  # Unused — kept for API compatibility.

        def rms_norm(x: jax.Array) -> jax.Array:
            return hk_rms_norm(x)

        h = inputs

        # Attention sub-layer (pre-norm).
        attn_output = MHABlock(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            key_size=self.key_size,
            attn_output_multiplier=self.attn_output_multiplier,
        )(rms_norm(h), mask, positions=positions)
        h_attn = attn_output.embeddings
        h_attn = rms_norm(h_attn)
        h = h + h_attn

        # FFN sub-layer (pre-norm).
        h_dense = DenseBlock(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            key_size=self.key_size,
            widening_factor=self.widening_factor,
        )(rms_norm(h))
        h_dense = rms_norm(h_dense)
        h = h + h_dense

        return DecoderOutput(embeddings=h)


@dataclass
class Transformer(hk.Module):
    """Grok-based decoder-only transformer stack.

    Stacks ``num_layers`` :class:`DecoderLayer` modules, constructing the
    appropriate attention mask (causal or recommendation-system) and optionally
    computing right-anchored RoPE positions before running the forward pass.

    Typical usage (inside ``hk.transform``)::

        config = TransformerConfig(
            emb_size=256, key_size=64,
            num_q_heads=4, num_kv_heads=4, num_layers=2,
        )
        transformer = config.make()
        output = transformer(embeddings, padding_mask)
        # output.embeddings: [B, T, 256]

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key-value heads.
        key_size: Dimensionality of each attention head.
        widening_factor: FFN intermediate width multiplier.
        attn_output_multiplier: Attention logit scale.
        num_layers: Number of stacked decoder layers.
        name: Optional Haiku module name.
    """

    num_q_heads: int
    num_kv_heads: int
    key_size: int
    widening_factor: float
    attn_output_multiplier: float
    num_layers: int
    name: Optional[str] = None

    def __call__(
        self,
        embeddings: jax.Array,  # [B, T, D]
        mask: jax.Array,  # [B, T] — True for valid (non-padding) positions
        candidate_start_offset: Optional[int] = None,
        positions: Optional[jax.Array] = None,
    ) -> TransformerOutput:
        """Run the transformer forward pass.

        Args:
            embeddings: Input token embeddings of shape ``[B, T, D]``.
            mask: Padding mask of shape ``[B, T]``.  ``True`` marks valid
                positions; ``False`` marks padding.
            candidate_start_offset: When provided, the attention mask is
                modified so that candidate tokens (positions ``>=
                candidate_start_offset``) can attend to the user+history prefix
                and to themselves, but **not** to other candidates.  Pass
                ``None`` (default) for standard causal autoregressive
                attention.
            positions: Optional custom RoPE position array of shape ``[B, T]``.
                When ``None``, sequential positions ``0, 1, …, T-1`` are used.

        Returns:
            :class:`TransformerOutput` with output embeddings of shape
            ``[B, T, D]``.
        """
        fprop_dtype = embeddings.dtype
        _, seq_len, _ = embeddings.shape
        padding_mask = mask.copy()

        # Expand padding mask to 4-D for broadcast with attention logits.
        mask = mask[:, None, None, :]  # [B, 1, 1, T]

        if candidate_start_offset is not None:
            # Recommendation-system mask: candidates score independently.
            attn_mask = make_recsys_attn_mask(seq_len, candidate_start_offset, fprop_dtype)
            mask = mask * attn_mask
        else:
            # Standard causal (lower-triangular) mask.
            causal_mask = jnp.tril(
                jnp.ones((1, 1, seq_len, seq_len))
            ).astype(fprop_dtype)
            mask = mask * causal_mask  # [B, 1, T, T]

        h = embeddings

        def block(
            h: jax.Array,
            mask: jax.Array,
            padding_mask: jax.Array,
            layer_index: Optional[int] = None,
            widening_factor: Optional[float] = None,
            name: Optional[str] = None,
        ) -> DecoderOutput:
            return DecoderLayer(
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                key_size=self.key_size,
                widening_factor=widening_factor or self.widening_factor,
                num_layers=self.num_layers,
                attn_output_multiplier=self.attn_output_multiplier,
                name=name,
                layer_index=layer_index,
            )(h, mask, padding_mask, positions=positions)

        for i in range(self.num_layers):
            decoder_output = block(
                h,
                mask,
                padding_mask,
                layer_index=i,
                name=f"decoder_layer_{i}",
            )
            h = decoder_output.embeddings

        return TransformerOutput(embeddings=h)
