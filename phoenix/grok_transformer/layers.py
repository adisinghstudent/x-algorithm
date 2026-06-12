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

"""Neural network layers and building blocks for the Grok transformer.

This module provides:

- Output named-tuples: :class:`MHAOutput`, :class:`DecoderOutput`,
  :class:`TransformerOutput`.
- Helper functions: :func:`ffn_size`, :func:`hk_rms_norm`, :func:`rotate_half`.
- Haiku modules: :class:`Linear`, :class:`RMSNorm`, :class:`RotaryEmbedding`,
  :class:`MultiHeadAttention`, :class:`MHABlock`, :class:`DenseBlock`,
  :class:`DecoderLayer`.
"""

import logging
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence, Union

import haiku as hk
import jax
import jax.numpy as jnp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Named-tuple output containers
# ---------------------------------------------------------------------------


class MHAOutput(NamedTuple):
    """Output of a multi-head attention operation.

    Attributes:
        embeddings: Attended output tensor of shape ``[B, T, D]``.
    """

    embeddings: jax.Array


class DecoderOutput(NamedTuple):
    """Output of a single transformer decoder layer.

    Attributes:
        embeddings: Residual-updated hidden states of shape ``[B, T, D]``.
    """

    embeddings: jax.Array


class TransformerOutput(NamedTuple):
    """Output of the full transformer stack.

    Attributes:
        embeddings: Final hidden states of shape ``[B, T, D]`` after all
            decoder layers have been applied.  These are *not* yet
            layer-normalised; callers should apply a final norm before
            projecting to logits.
    """

    embeddings: jax.Array


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def ffn_size(emb_size: int, widening_factor: float) -> int:
    """Compute the SwiGLU feed-forward hidden dimension.

    The hidden dimension is set to ``⌊widening_factor * emb_size * 2 / 3⌋``
    rounded up to the nearest multiple of 8 for hardware alignment.

    Args:
        emb_size: Embedding (residual stream) dimension.
        widening_factor: Multiplier controlling how wide the FFN is relative
            to ``emb_size``.

    Returns:
        Adjusted FFN hidden dimension that is a multiple of 8.
    """
    _ffn_size = int(widening_factor * emb_size) * 2 // 3
    _ffn_size = _ffn_size + (8 - _ffn_size) % 8  # ensure it's a multiple of 8
    logger.debug(f"emd_size: {emb_size} adjusted ffn_size: {_ffn_size}")
    return _ffn_size


def hk_rms_norm(
    x: jax.Array,
    fixed_scale: bool = False,
) -> jax.Array:
    """Apply a per-feature RMS LayerNorm to ``x``.

    A thin wrapper around :class:`RMSNorm` that creates a fresh module instance
    with default settings.  The Haiku module name is determined automatically
    from the call-site variable name (Haiku's transparent name inference).

    Args:
        x: Input tensor of any shape; normalisation is applied over the last
            axis.
        fixed_scale: When ``True`` the scale parameter is omitted (i.e. the
            normalisation uses a fixed scale of ``1.0``).

    Returns:
        Normalised tensor of the same shape and dtype as ``x``.
    """
    ln = RMSNorm(axis=-1, create_scale=not fixed_scale)
    return ln(x)


def rotate_half(x: jax.Array) -> jax.Array:
    """Return the "rotate-half" counterpart used in RoPE.

    Splits the last axis in two halves ``[x1, x2]`` and returns
    ``[-x2, x1]``, which implements a 90° rotation in each 2D sub-space.

    Args:
        x: Input tensor whose last axis must have even size.

    Returns:
        Tensor of the same shape as ``x`` with the last axis rotated.
    """
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((-x2, x1), axis=-1)


# ---------------------------------------------------------------------------
# Haiku modules
# ---------------------------------------------------------------------------


class Linear(hk.Linear):
    """A linear projection layer with zero-initialised weights.

    Inherits from :class:`hk.Linear` but overrides the default initialiser to
    use :class:`hk.initializers.Constant(0)` so that freshly-initialised
    models produce zero outputs.  This mirrors the original Grok-1 weight
    initialisation strategy.

    Args:
        output_size: Number of output features.
        with_bias: Whether to add a learnable bias term.  Default ``True``.
        name: Optional Haiku module name.
    """

    def __init__(
        self,
        output_size: int,
        with_bias: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(
            output_size=output_size,
            with_bias=with_bias,
            name=name,
        )

    def __call__(  # type: ignore[override]
        self,
        inputs: jax.Array,
    ) -> jax.Array:
        """Compute a linear transform of ``inputs``.

        The projection matrix is stored in ``fprop_dtype`` precision but the
        weight parameter itself is always created as ``float32``.  The bias
        (when enabled) is also broadcast and cast to ``fprop_dtype``.

        Args:
            inputs: Input tensor of shape ``[..., input_size]``.

        Returns:
            Transformed tensor of shape ``[..., output_size]``.

        Raises:
            ValueError: If ``inputs`` is a scalar (rank-0 tensor).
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
    """RMS LayerNorm with zero-initialised scale.

    Extends :class:`hk.RMSNorm` to ensure the scale parameter is initialised
    to ``0`` (so the initial residual contribution is zero, aiding stable
    training) and to handle mixed-precision computation correctly (internal
    accumulation is always ``float32``).

    Args:
        axis: Axis or axes over which to compute the RMS.
        eps: Small constant added for numerical stability.  Default ``1e-5``.
        name: Optional Haiku module name.
        create_scale: Whether to create a learnable scale parameter.
    """

    def __init__(
        self,
        axis: Union[int, Sequence[int], slice],
        eps: float = 1e-5,
        name: Optional[str] = None,
        create_scale: bool = True,
    ):
        super().__init__(axis, eps, create_scale=create_scale, name=name)

    def __call__(self, inputs: jax.Array) -> jax.Array:
        """Apply RMS normalisation to ``inputs``.

        Args:
            inputs: Input tensor of any shape; the ``axis`` specified at
                construction time determines which axis is normalised.

        Returns:
            Normalised tensor of the same shape and dtype as ``inputs``.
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
    """Rotary Position Embeddings (RoPE).

    Applies RoPE to query/key tensors as described in
    `RoFormer: Enhanced Transformer with Rotary Position Embedding
    <https://arxiv.org/abs/2104.09864>`_.

    Each pair of adjacent features is treated as a 2D vector and rotated by
    an angle proportional to both the token position and the feature-pair
    frequency.

    Attributes:
        dim: Dimensionality of the feature vectors to rotate.  Must be even.
        base_exponent: Base for computing per-dimension frequencies.  Default
            ``10000``.
    """

    def __init__(
        self,
        dim: int,
        name: Optional[str] = None,
        base_exponent: int = 10000,
    ):
        super().__init__(name)
        self.dim = dim
        self.base_exponent = base_exponent
        assert self.dim % 2 == 0, f"dim must be even, got {self.dim}"

    def __call__(
        self,
        x: jax.Array,
        seq_dim: int,
        offset: jax.Array,
        const_position: Optional[int] = None,
        t: Optional[jax.Array] = None,
    ) -> jax.Array:
        """Apply rotary embeddings to tensor ``x``.

        Args:
            x: Input tensor to rotate.  The axis identified by ``seq_dim``
                is treated as the sequence (position) dimension.
            seq_dim: Which axis of ``x`` is the sequence dimension.
            offset: Scalar or per-batch integer offset added to the raw token
                positions when computing angles.
            const_position: When provided, every token is assigned this single
                fixed position (useful for key/value caching at a known
                absolute position).
            t: Optional pre-computed position array of shape
                ``[B, seq_len]`` (overrides the default ``arange + offset``
                computation when supplied).

        Returns:
            Tensor of the same shape and dtype as ``x`` with rotary embeddings
            applied.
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
    """Multi-head attention with grouped-query support and RoPE.

    Implements standard scaled dot-product attention extended with:

    - **Grouped-query attention (GQA)**: ``num_kv_heads`` key/value heads are
      shared across ``num_q_heads // num_kv_heads`` query heads.
    - **Rotary Position Embeddings**: applied to both query and key heads
      before computing attention weights.
    - **Soft attention logit cap**: logits are passed through
      ``30 * tanh(logit / 30)`` to prevent runaway attention spikes.

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.  Must divide ``num_q_heads``.
        key_size: Dimensionality of each head's key and query vectors.
        with_bias: Whether to add bias terms in the output projection.
        value_size: Dimensionality of each head's value vector.  Defaults to
            ``key_size``.
        model_size: Output (model) dimension.  Defaults to
            ``key_size * num_q_heads``.
        attn_output_multiplier: Scalar multiplied with logits before the soft
            cap.  Default ``1.0``.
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
    ):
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
            mask: Attention mask of shape ``[B, 1, T, S]`` (or broadcastable
                variants).  Entries of ``1`` allow attention; ``0`` masks.
            positions: Optional float32 position array of shape ``[B, T]``
                passed to :class:`RotaryEmbedding`.  When ``None``, standard
                sequential positions are used.

        Returns:
            :class:`MHAOutput` containing the attended output of shape
            ``[B, T, model_size]``.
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
        """Project ``x`` and reshape into per-head tensors.

        Args:
            x: Input of shape ``[B, T, D]``.
            head_size: Key/value dimensionality per head.
            num_heads: Number of heads.
            name: Optional name for the :class:`Linear` sub-module.

        Returns:
            Projected tensor of shape ``[B, T, num_heads, head_size]``.
        """
        y = Linear(num_heads * head_size, with_bias=False, name=name)(x)
        *leading_dims, _ = x.shape
        return y.reshape((*leading_dims, num_heads, head_size))


@dataclass
class MHABlock(hk.Module):
    """Self-attention block with pre-norm.

    Wraps :class:`MultiHeadAttention` for use inside a :class:`DecoderLayer`.
    The query, key, and value all come from the same input (self-attention).

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        key_size: Dimensionality of each attention head's key/query vectors.
        attn_output_multiplier: Logit scalar for attention soft-cap. Default
            ``1.0``.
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
            inputs: Hidden states of shape ``[B, T, D]``.
            mask: Attention mask of shape ``[B, 1, T, T]`` or any
                broadcastable variant.  Must be 4-dimensional.
            positions: Optional custom RoPE positions of shape ``[B, T]``.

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
    """SwiGLU feed-forward network (FFN) block.

    Implements the gated linear unit variant used in Grok-1 / LLaMA:

    .. code-block:: text

        h_v  = Linear(ffn_size)(x)
        h_w1 = GELU(Linear(ffn_size)(x))
        out  = Linear(model_size)(h_w1 * h_v)

    Args:
        num_q_heads: Number of query heads (passed through for context; not
            directly used by this block but kept for interface consistency).
        num_kv_heads: Number of key/value heads (same note).
        key_size: Key dimensionality (same note).
        widening_factor: Controls the FFN hidden size via :func:`ffn_size`.
            Default ``4.0``.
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
        """Apply the SwiGLU FFN to ``inputs``.

        Args:
            inputs: Hidden states of shape ``[B, T, D]``.

        Returns:
            Transformed tensor of the same shape ``[B, T, D]``.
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
    """A single transformer decoder layer (Pre-LN, no cross-attention).

    Each layer applies:

    1. RMS LayerNorm → self-attention (:class:`MHABlock`) → RMS LayerNorm →
       residual add.
    2. RMS LayerNorm → SwiGLU FFN (:class:`DenseBlock`) → RMS LayerNorm →
       residual add.

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        key_size: Key/query head dimensionality.
        num_layers: Total number of layers in the stack (informational only;
            may be used by sub-modules for initialisation scaling in future).
        layer_index: Zero-based index of this layer within the stack.
        widening_factor: FFN widening factor passed to :class:`DenseBlock`.
            Default ``4.0``.
        name: Optional Haiku module name.
        attn_output_multiplier: Attention logit scalar.  Default ``1.0``.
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
            inputs: Hidden states of shape ``[B, T, D]``.
            mask: Combined attention mask of shape ``[B, 1, T, T]``.
            padding_mask: Padding mask of shape ``[B, T]``.  Currently unused
                but kept in the interface for future extensions.
            positions: Optional custom RoPE positions of shape ``[B, T]``.

        Returns:
            :class:`DecoderOutput` with updated hidden states of shape
            ``[B, T, D]``.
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
