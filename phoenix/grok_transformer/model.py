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

"""Core Grok transformer model components.

This module contains the building blocks of the Grok transformer architecture,
ported from the Grok-1 open-source release and adapted for recommendation system
use cases.  It includes:

- :class:`TransformerConfig` — hyperparameter dataclass for the transformer.
- :class:`Transformer` — the main multi-layer transformer (decoder stack).
- Supporting submodules: :class:`MultiHeadAttention`, :class:`RotaryEmbedding`,
  :class:`Linear`, :class:`RMSNorm`, :class:`MHABlock`, :class:`DenseBlock`,
  :class:`DecoderLayer`.
- Named tuple outputs: :class:`MHAOutput`, :class:`DecoderOutput`,
  :class:`TransformerOutput`.

All modules are Haiku (dm-haiku) modules and must be used inside an
``hk.transform`` boundary.
"""

import logging
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence, Union

import haiku as hk
import jax
import jax.numpy as jnp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Named tuple outputs
# ---------------------------------------------------------------------------


class MHAOutput(NamedTuple):
    """Output of the multi-head attention operation."""

    embeddings: jax.Array


class DecoderOutput(NamedTuple):
    """Output of a single decoder layer."""

    embeddings: jax.Array


class TransformerOutput(NamedTuple):
    """Output of the full transformer stack."""

    embeddings: jax.Array


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def ffn_size(emb_size: int, widening_factor: float) -> int:
    """Compute the FFN hidden dimension given the embedding size and widening factor.

    The result is rounded up to the nearest multiple of 8 to align well with
    hardware SIMD widths.

    Args:
        emb_size: Embedding (model) dimension.
        widening_factor: Ratio by which the FFN expands the embedding dimension
            before projecting back (SwiGLU-style; the actual hidden dim is
            ``int(widening_factor * emb_size) * 2 // 3``).

    Returns:
        FFN hidden dimension, rounded to a multiple of 8.
    """
    _ffn_size = int(widening_factor * emb_size) * 2 // 3
    _ffn_size = _ffn_size + (8 - _ffn_size) % 8  # ensure it's a multiple of 8
    logger.debug(f"emd_size: {emb_size} adjusted ffn_size: {_ffn_size}")
    return _ffn_size


def rotate_half(x: jax.Array) -> jax.Array:
    """Return the rotated counterpart of each feature pair used by RoPE.

    For an input of shape ``[..., D]`` the last dimension is split into two
    halves ``(x1, x2)`` and the result is ``(-x2, x1)`` concatenated.

    Args:
        x: Input array of shape ``[..., D]`` where ``D`` is even.

    Returns:
        Rotated array with the same shape as ``x``.
    """
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((-x2, x1), axis=-1)


def layer_norm(x: jax.Array) -> jax.Array:
    """Apply RMS layer normalisation to ``x`` using default settings.

    This is a convenience wrapper around :func:`hk_rms_norm` that can be
    called anywhere inside a Haiku-transformed function.

    Args:
        x: Input array of any shape; normalisation is applied over the last
            axis.

    Returns:
        Normalised array with the same shape as ``x``.
    """
    return hk_rms_norm(x)


def hk_rms_norm(
    x: jax.Array,
    fixed_scale: bool = False,
) -> jax.Array:
    """Apply a unique RMSNorm to *x* with default settings.

    Args:
        x: Input array; normalisation is applied over the last axis.
        fixed_scale: If ``True`` the scale parameter is fixed to 1.0 (no
            learnable scale).

    Returns:
        Normalised array with the same dtype and shape as ``x``.
    """
    ln = RMSNorm(axis=-1, create_scale=not fixed_scale)
    return ln(x)


# ---------------------------------------------------------------------------
# Primitive modules
# ---------------------------------------------------------------------------


class Linear(hk.Linear):
    """Zero-initialised linear projection layer.

    A thin wrapper around :class:`hk.Linear` that initialises both the weight
    matrix and the bias vector to zero.  This matches the Grok-1 training setup
    where the weights are initialised from a checkpoint rather than from
    random values.

    Args:
        output_size: Size of the output dimension.
        with_bias: Whether to include a learnable bias term (default: ``True``).
        name: Optional name for the Haiku module.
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
            inputs: Input array of shape ``[..., input_size]``.

        Returns:
            Output array of shape ``[..., output_size]``.

        Raises:
            ValueError: If ``inputs`` is a scalar (0-dimensional).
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
    """RMS layer normalisation with zero-initialised scale.

    All parameters are initialised to zero (matching Grok-1 checkpoints).
    The computation is always performed in ``float32`` regardless of the input
    dtype, and the result is cast back to the input dtype.

    Args:
        axis: Axis or axes over which to compute the RMS.
        eps: Small constant added to the denominator for numerical stability
            (default: ``1e-5``).
        name: Optional name for the Haiku module.
        create_scale: If ``True`` (default) a learnable scale parameter is
            created; if ``False`` the scale is fixed to 1.0.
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
        """Normalise ``inputs`` using root-mean-square normalisation.

        Args:
            inputs: Input array; the last axis is normalised.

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


# ---------------------------------------------------------------------------
# Rotary positional embeddings
# ---------------------------------------------------------------------------


class RotaryEmbedding(hk.Module):
    """Rotary positional embeddings (RoPE).

    Applies rotary embeddings to the input sequence tensor as described in
    `RoFormer: Enhanced Transformer with Rotary Position Embedding
    <https://arxiv.org/abs/2104.09864>`_.

    Args:
        dim: Dimensionality of the feature vectors; must be even.
        name: Optional name for the Haiku module.
        base_exponent: Base for computing per-dimension frequencies
            (default: ``10000``).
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
        """Apply rotary positional embeddings to ``x``.

        Args:
            x: Input array with shape ``[..., seq_len, dim]``.
            seq_dim: Which axis of ``x`` is the sequence axis.
            offset: Scalar or ``[batch]`` integer offset added to position
                indices.
            const_position: If set, every token is assigned this fixed
                position (overrides ``t``).
            t: Optional explicit positions of shape ``[batch, seq_len]``.
                When ``None`` and ``const_position`` is ``None``, sequential
                positions ``[0, 1, ..., seq_len - 1]`` are used.

        Returns:
            Array with the same shape and dtype as ``x`` with RoPE applied.
        """
        fprop_dtype = x.dtype
        # Compute the per-dimension frequencies.
        exponents = jnp.arange(0, self.dim, 2, dtype=jnp.float32)
        inv_freq = jnp.asarray(
            1.0 / (self.base_exponent ** (exponents / self.dim)), dtype=jnp.float32
        )

        if jnp.shape(offset) == ():
            # Offset can be a scalar or one offset per batch element.
            offset = jnp.expand_dims(offset, 0)

        # Compute the per-element phase (passed into sin and cos).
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


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


class MultiHeadAttention(hk.Module):
    """Multi-head attention with grouped-query support and RoPE.

    Supports grouped-query attention (GQA) where ``num_q_heads`` can be a
    multiple of ``num_kv_heads``.  Positional information is injected via
    rotary embeddings (:class:`RotaryEmbedding`).

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads; must divide ``num_q_heads``
            evenly.
        key_size: Dimensionality of each query/key head.
        with_bias: Whether to include bias in linear projections
            (default: ``True``).
        value_size: Dimensionality of each value head (defaults to
            ``key_size``).
        model_size: Output dimension (defaults to ``key_size * num_q_heads``).
        attn_output_multiplier: Scalar applied to attention logits before
            the tanh clip (default: ``1.0``).
        name: Optional name for the Haiku module.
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
            query: Query tensor of shape ``[B, T, D]``.
            key: Key tensor of shape ``[B, S, D]``.
            value: Value tensor of shape ``[B, S, D]``.
            mask: Boolean attention mask of shape ``[B, 1, T, S]`` where
                ``1`` means the position is attended to.
            positions: Optional RoPE positions of shape ``[B, T]``; when
                ``None``, sequential positions are used.

        Returns:
            :class:`MHAOutput` containing the attended output embeddings of
            shape ``[B, T, model_size]``.
        """
        projection = self._linear_projection

        # Check that the keys and values have consistent batch size/sequence length.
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

        # Compute key/query/values.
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

        # Compute attention weights in float32 for numerical stability.
        attn_logits = jnp.einsum("...thHd,...Thd->...hHtT", query_heads, key_heads).astype(
            jnp.float32
        )
        attn_logits *= self.attn_output_multiplier
        max_attn_val = jnp.array(30.0, dtype=attn_logits.dtype)
        attn_logits = max_attn_val * jnp.tanh(attn_logits / max_attn_val)

        if mask is not None:
            mask = mask[:, :, None, :, :]
            if mask.ndim != attn_logits.ndim:
                raise ValueError(
                    f"Mask dimensionality {mask.ndim} must match logits dimensionality "
                    f"{attn_logits.ndim} for {mask.shape}/{attn_logits.shape}."
                )
            attn_logits = jnp.where(mask, attn_logits, -1e30)
        attn_weights = jax.nn.softmax(attn_logits).astype(query.dtype)

        # Weight values by attention and flatten head vectors.
        attn = jnp.einsum("...hHtT,...Thd->...thHd", attn_weights, value_heads)
        leading_dims = attn.shape[:2]
        attn = jnp.reshape(attn, (*leading_dims, -1))  # [B, T, H*V]

        # Final projection.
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
        """Project input to per-head representations.

        Args:
            x: Input array of shape ``[B, T, D]``.
            head_size: Size of each attention head.
            num_heads: Number of attention heads.
            name: Name for the linear layer parameter.

        Returns:
            Array of shape ``[B, T, num_heads, head_size]``.
        """
        y = Linear(num_heads * head_size, with_bias=False, name=name)(x)
        *leading_dims, _ = x.shape
        return y.reshape((*leading_dims, num_heads, head_size))


# ---------------------------------------------------------------------------
# Transformer blocks
# ---------------------------------------------------------------------------


@dataclass
class MHABlock(hk.Module):
    """Multi-head attention block (pre-norm is applied by the caller).

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        key_size: Dimensionality of each attention head.
        attn_output_multiplier: Logit multiplier for :class:`MultiHeadAttention`.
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
            inputs: Input embeddings of shape ``[B, T, D]``.
            mask: Attention mask of shape ``[B, 1, T, T]``.
            positions: Optional RoPE positions of shape ``[B, T]``.

        Returns:
            :class:`MHAOutput` with attended embeddings of shape ``[B, T, D]``.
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
    """SwiGLU feed-forward block.

    Implements the gated linear unit variant of the FFN used in Grok-1
    (two parallel linear projections — a value branch and a gate branch —
    multiplied element-wise, then projected back to the model dimension).

    Args:
        num_q_heads: Number of query heads (used implicitly for shape
            compatibility).
        num_kv_heads: Number of key/value heads.
        key_size: Size of each attention head.
        widening_factor: Controls the size of the hidden FFN dimension via
            :func:`ffn_size` (default: ``4.0``).
    """

    num_q_heads: int
    num_kv_heads: int
    key_size: int
    widening_factor: float = 4.0

    @hk.transparent
    def __call__(
        self,
        inputs: jax.Array,  # [B, T, D]
    ) -> jax.Array:
        """Apply the gated FFN to ``inputs``.

        Args:
            inputs: Input embeddings of shape ``[B, T, D]``.

        Returns:
            Output embeddings of shape ``[B, T, D]``.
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
    """Single transformer decoder layer with pre-norm.

    Each layer consists of:
    1. RMS layer norm → multi-head attention → residual connection.
    2. RMS layer norm → gated FFN → residual connection.

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        key_size: Size of each attention head.
        num_layers: Total number of layers in the stack (stored for reference).
        layer_index: 0-based index of this layer within the stack.
        widening_factor: FFN widening factor (default: ``4.0``).
        name: Optional name for the Haiku module.
        attn_output_multiplier: Attention logit multiplier (default: ``1.0``).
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
            inputs: Input embeddings of shape ``[B, T, D]``.
            mask: Combined attention mask of shape ``[B, 1, T, T]``.
            padding_mask: Padding mask of shape ``[B, T]``; currently unused
                but reserved for future use (e.g. ALiBi, Alibi++).
            positions: Optional RoPE positions of shape ``[B, T]``.

        Returns:
            :class:`DecoderOutput` containing output embeddings of shape
            ``[B, T, D]``.
        """
        del padding_mask  # Unused.

        def _layer_norm(x: jax.Array) -> jax.Array:
            return hk_rms_norm(x)

        h = inputs

        attn_output = MHABlock(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            key_size=self.key_size,
            attn_output_multiplier=self.attn_output_multiplier,
        )(_layer_norm(h), mask, positions=positions)
        h_attn = attn_output.embeddings

        h_attn = _layer_norm(h_attn)
        h += h_attn

        h_dense = DenseBlock(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            key_size=self.key_size,
            widening_factor=self.widening_factor,
        )(_layer_norm(h))

        h_dense = _layer_norm(h_dense)
        h += h_dense

        return DecoderOutput(
            embeddings=h,
        )


# ---------------------------------------------------------------------------
# Top-level transformer config & model
# ---------------------------------------------------------------------------


@dataclass
class TransformerConfig:
    """Hyperparameter configuration for the Grok transformer.

    Attributes:
        emb_size: Model (embedding) dimension.
        key_size: Dimensionality of each query/key head.
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value attention heads (supports GQA when
            less than ``num_q_heads``).
        num_layers: Number of decoder layers.
        widening_factor: FFN widening factor used by :func:`ffn_size`
            (default: ``4.0``).
        attn_output_multiplier: Attention logit multiplier applied before the
            tanh clip (default: ``1.0``).
        name: Optional name tag for the config.

    Example::

        config = TransformerConfig(
            emb_size=256,
            key_size=64,
            num_q_heads=4,
            num_kv_heads=4,
            num_layers=2,
        )
        model = config.make()  # returns a Transformer instance
    """

    emb_size: int
    key_size: int
    num_q_heads: int
    num_kv_heads: int
    num_layers: int
    widening_factor: float = 4.0

    attn_output_multiplier: float = 1.0

    name: Optional[str] = None

    def make(self) -> "Transformer":
        """Instantiate a :class:`Transformer` from this configuration.

        Must be called inside an ``hk.transform`` boundary.

        Returns:
            A :class:`Transformer` Haiku module ready for use.
        """
        return Transformer(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            widening_factor=self.widening_factor,
            key_size=self.key_size,
            attn_output_multiplier=self.attn_output_multiplier,
            num_layers=self.num_layers,
        )


@dataclass
class Transformer(hk.Module):
    """Multi-layer Grok transformer (decoder stack).

    This is the top-level module that stacks :class:`DecoderLayer` instances
    and exposes a single ``__call__`` interface.  It supports two attention
    masking modes:

    1. **Standard causal** (``candidate_start_offset=None``): a lower-triangular
       causal mask is applied, suitable for autoregressive language modelling.
    2. **Recommendation system** (``candidate_start_offset`` is an ``int``):
       uses :func:`~grok_transformer.inference.make_recsys_attn_mask` so that
       candidate tokens attend to user/history context and themselves but *not*
       to each other, enabling independent scoring of all candidates in a single
       forward pass.

    Args:
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value attention heads.
        key_size: Dimensionality of each attention head.
        widening_factor: FFN widening factor.
        attn_output_multiplier: Attention logit multiplier.
        num_layers: Number of decoder layers.
        name: Optional name for the Haiku module.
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
        mask: jax.Array,  # [B, T]
        candidate_start_offset: Optional[int] = None,
        positions: Optional[jax.Array] = None,
    ) -> TransformerOutput:
        """Transform input embedding sequences to output embedding sequences.

        Args:
            embeddings: Input embeddings of shape ``[B, T, D]``.
            mask: Padding mask of shape ``[B, T]``; ``True`` marks valid
                (non-padding) positions.
            candidate_start_offset: When set, positions at or after this
                index are treated as candidates and the recommendation system
                attention mask is applied (see :func:`make_recsys_attn_mask`).
                When ``None``, standard causal masking is used.
            positions: Optional custom RoPE positions of shape ``[B, T]``.
                When ``None``, sequential positions ``[0, 1, ..., T-1]`` are
                used.

        Returns:
            :class:`TransformerOutput` containing the output embeddings of
            shape ``[B, T, D]``.
        """
        from grok_transformer.inference import make_recsys_attn_mask

        fprop_dtype = embeddings.dtype
        _, seq_len, _ = embeddings.shape
        padding_mask = mask.copy()
        mask = mask[:, None, None, :]  # [B, H=1, T'=1, T]

        if candidate_start_offset is not None:
            # Recommendation system attention mask: candidates attend to
            # user+history and themselves but not to other candidates.
            attn_mask = make_recsys_attn_mask(seq_len, candidate_start_offset, fprop_dtype)
            mask = mask * attn_mask
        else:
            # Standard causal mask for autoregressive sequence modelling.
            causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len))).astype(
                fprop_dtype
            )  # [B=1, H=1, T, T]
            mask = mask * causal_mask  # [B, H=1, T, T]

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

        return TransformerOutput(
            embeddings=h,
        )
