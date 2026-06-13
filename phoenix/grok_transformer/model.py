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

"""Core Grok transformer architecture ported for recommendation system use.

This module contains the full Transformer implementation including:
- TransformerConfig dataclass for model hyperparameters
- Transformer (hk.Module) — the main transformer stack
- Supporting building blocks: MultiHeadAttention, DecoderLayer, DenseBlock,
  MHABlock, RotaryEmbedding, RMSNorm, Linear
- Output named tuples: TransformerOutput, DecoderOutput, MHAOutput, TrainingState

The architecture is derived from the Grok-1 open source release
(https://github.com/xai-org/grok-1) and adapted for recommendation system
inference with sparse candidate attention patterns.
"""

import logging
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence, Union

import haiku as hk
import jax
import jax.numpy as jnp

from grok_transformer.inference import make_recsys_attn_mask  # noqa: F401

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Named tuple outputs
# ---------------------------------------------------------------------------


class TrainingState(NamedTuple):
    """Container for the training state of a transformer model.

    Attributes:
        params: Haiku parameter tree produced by ``hk.transform``.
    """

    params: hk.Params


class MHAOutput(NamedTuple):
    """Output of a multi-head attention block.

    Attributes:
        embeddings: Attention output of shape ``[B, T, D]``.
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
        embeddings: Stack output of shape ``[B, T, D]``.
    """

    embeddings: jax.Array


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def ffn_size(emb_size: int, widening_factor: float) -> int:
    """Compute the feed-forward network hidden dimension.

    Follows the SwiGLU convention: the intermediate size is set to
    ``floor(widening_factor * emb_size * 2 / 3)`` rounded up to the nearest
    multiple of 8.

    Args:
        emb_size: Model embedding dimension.
        widening_factor: Multiplier relative to ``emb_size``.

    Returns:
        FFN hidden dimension (multiple of 8).
    """
    _ffn_size = int(widening_factor * emb_size) * 2 // 3
    _ffn_size = _ffn_size + (8 - _ffn_size) % 8  # ensure it's a multiple of 8
    logger.debug(f"emb_size: {emb_size} adjusted ffn_size: {_ffn_size}")
    return _ffn_size


def hk_rms_norm(
    x: jax.Array,
    fixed_scale: bool = False,
) -> jax.Array:
    """Apply RMS LayerNorm to ``x`` along the last axis.

    Args:
        x: Input array.
        fixed_scale: When ``True`` the scale parameter is not learned.

    Returns:
        Normalized array with the same shape as ``x``.
    """
    ln = RMSNorm(axis=-1, create_scale=not fixed_scale)
    return ln(x)


def layer_norm(x: jax.Array) -> jax.Array:
    """Convenience wrapper around :func:`hk_rms_norm`.

    Args:
        x: Input array.

    Returns:
        Normalized array with the same shape as ``x``.
    """
    return hk_rms_norm(x)


def rotate_half(x: jax.Array) -> jax.Array:
    """Return the rotated counterpart of each feature for RoPE.

    Splits ``x`` along its last dimension into two halves and returns
    ``[-x2, x1]`` concatenated.

    Args:
        x: Input array whose last dimension has even size.

    Returns:
        Array of the same shape as ``x``.
    """
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((-x2, x1), axis=-1)


# ---------------------------------------------------------------------------
# Haiku modules: normalization and projections
# ---------------------------------------------------------------------------


class Linear(hk.Linear):
    """Linear projection with constant-zero initialization.

    Identical to ``hk.Linear`` except the weight and bias parameters are
    initialized to zero, which is used in the Grok architecture.

    Args:
        output_size: Number of output features.
        with_bias: Whether to add a learned bias term.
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
        """Compute a linear transform of ``inputs``.

        Args:
            inputs: Input array of shape ``[..., input_size]``.

        Returns:
            Projected array of shape ``[..., output_size]``.

        Raises:
            ValueError: If ``inputs`` is a scalar.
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
    """RMS normalization with float32 accumulation and constant-zero scale init.

    The scale parameter is initialized to zero and accumulated in float32 before
    being cast back to ``inputs.dtype``.

    Args:
        axis: Axis (or axes) to normalize over.
        eps: Epsilon added for numerical stability.
        name: Optional Haiku module name.
        create_scale: Whether to learn a scale parameter.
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
        """Normalize ``inputs`` by RMS.

        Args:
            inputs: Array to normalize.

        Returns:
            Normalized array with the same shape and dtype as ``inputs``.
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
    """Rotary positional embeddings (RoPE) for attention heads.

    Applies rotary embeddings to the input tensor as described in
    `RoFormer: Enhanced Transformer with Rotary Position Embedding
    <https://arxiv.org/abs/2104.09864>`_.

    Attributes:
        dim: Dimensionality of each feature vector (must be even).
        base_exponent: Base for the frequency computation (default: 10000).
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
            x: Input array to embed.
            seq_dim: Which axis corresponds to the sequence dimension.
            offset: Scalar or per-batch offset for position indices.
            const_position: If set, use this fixed position for all tokens.
            t: Optional explicit position tensor of shape ``[B, T]``.

        Returns:
            Rotated array of the same shape and dtype as ``x``.
        """
        fprop_dtype = x.dtype
        # Compute per-dimension frequencies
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


# ---------------------------------------------------------------------------
# Attention and feed-forward blocks
# ---------------------------------------------------------------------------


class MultiHeadAttention(hk.Module):
    """Multi-head attention with grouped-query attention (GQA) support.

    Supports ``num_q_heads != num_kv_heads`` for efficient grouped-query
    attention and applies rotary positional embeddings to queries and keys.

    Args:
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value attention heads (for GQA).
        key_size: Dimension of each key/query head.
        with_bias: Whether projection layers include a bias term.
        value_size: Dimension of each value head (defaults to ``key_size``).
        model_size: Output projection dimension (defaults to ``key_size * num_q_heads``).
        attn_output_multiplier: Scalar applied to attention logits before tanh clamping.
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
            key: Key tensor of shape ``[B, T_k, D]``.
            value: Value tensor of shape ``[B, T_k, D]``.
            mask: Boolean/float attention mask of shape ``[B, 1, T_q, T_k]``.
                  Values of 1 indicate positions that may attend to each other.
            positions: Optional RoPE position indices of shape ``[B, T_k]``.

        Returns:
            :class:`MHAOutput` with ``embeddings`` of shape ``[B, T_q, model_size]``.
        """
        projection = self._linear_projection

        assert key.shape[:2] == value.shape[:2], f"key/value shape: {key.shape}/{value.shape}"

        if mask is not None:
            assert mask.ndim == 4
            assert mask.shape[0] in {1, query.shape[0]}, (
                f"mask/query shape: {mask.shape}/{query.shape}"
            )
            assert key.shape[0] in {1, query.shape[0]}, (
                f"key/query shape: {key.shape}/{query.shape}"
            )
            assert mask.shape[1] == 1
            assert mask.shape[2] in {1, query.shape[1]}, (
                f"mask/query shape: {mask.shape}/{query.shape}"
            )
            assert mask.shape[3] in {1, key.shape[1]}, (
                f"mask/query shape: {mask.shape}/{key.shape}"
            )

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

        # Attention logits — computed in fp32 for numerical stability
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
        attn_weights = jax.nn.softmax(attn_logits).astype(query.dtype)

        attn = jnp.einsum("...hHtT,...Thd->...thHd", attn_weights, value_heads)
        leading_dims = attn.shape[:2]
        attn = jnp.reshape(attn, (*leading_dims, -1))  # [T', H*V]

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
        """Project ``x`` into multi-head space.

        Args:
            x: Input of shape ``[..., D]``.
            head_size: Size of each head.
            num_heads: Number of heads.
            name: Optional parameter name.

        Returns:
            Array of shape ``[..., num_heads, head_size]``.
        """
        y = Linear(num_heads * head_size, with_bias=False, name=name)(x)
        *leading_dims, _ = x.shape
        return y.reshape((*leading_dims, num_heads, head_size))


@dataclass
class MHABlock(hk.Module):
    """Pre-norm multi-head attention block.

    Wraps :class:`MultiHeadAttention` without the residual connection.
    Pre-norm is applied by the enclosing :class:`DecoderLayer`.

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads (GQA).
        key_size: Dimension of each key/query head.
        attn_output_multiplier: Scalar applied to logits before tanh clamping.
    """

    num_q_heads: int
    num_kv_heads: int
    key_size: int
    attn_output_multiplier: float = 1.0

    @hk.transparent
    def __call__(
        self,
        inputs: jax.Array,  # [B, T, D]
        mask: jax.Array,    # [B, 1, T, T] or similar
        positions: Optional[jax.Array] = None,
    ) -> MHAOutput:
        """Run the attention block.

        Args:
            inputs: Input embeddings of shape ``[B, T, D]``.
            mask: Attention mask of shape ``[B, 1, T, T]``.
            positions: Optional explicit RoPE positions.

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
    """SwiGLU feed-forward block.

    Implements the gated variant of the feed-forward network from
    *GLU Variants Improve Transformer* using ``jax.nn.gelu`` as the gate.

    Args:
        num_q_heads: Passed for interface consistency; not used internally.
        num_kv_heads: Passed for interface consistency; not used internally.
        key_size: Passed for interface consistency; not used internally.
        widening_factor: Relative size of the hidden dimension.
    """

    num_q_heads: int
    num_kv_heads: int
    key_size: int
    widening_factor: float = 4.0

    @hk.transparent
    def __call__(
        self,
        inputs: jax.Array,  # [B, T, D]
    ) -> jax.Array:         # [B, T, D]
        """Apply the gated feed-forward transformation.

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
    """Single transformer decoder layer.

    Applies pre-norm MHA followed by pre-norm FFN with residual connections:
    ``h = h + norm(MHA(norm(h)))``
    ``h = h + norm(FFN(norm(h)))``

    Args:
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value attention heads (GQA).
        key_size: Dimension of each key/query head.
        num_layers: Total number of layers (for potential per-layer scheduling).
        layer_index: Zero-based index of this layer.
        widening_factor: FFN widening factor.
        name: Optional Haiku module name.
        attn_output_multiplier: Scalar applied to attention logits.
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
        inputs: jax.Array,              # [B, T, D]
        mask: jax.Array,                # [B, 1, T, T] or [B, 1, 1, T]
        padding_mask: Optional[jax.Array],
        positions: Optional[jax.Array] = None,
    ) -> DecoderOutput:
        """Transform input embedding sequences.

        Args:
            inputs: Input embeddings of shape ``[B, T, D]``.
            mask: Combined attention mask of shape ``[B, 1, T, T]``.
            padding_mask: Boolean padding mask of shape ``[B, T]``
                (currently unused; reserved for future per-layer masking).
            positions: Optional explicit RoPE positions of shape ``[B, T]``.

        Returns:
            :class:`DecoderOutput` with ``embeddings`` of shape ``[B, T, D]``.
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

        def base_dense_block(h: jax.Array) -> jax.Array:
            return DenseBlock(
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                key_size=self.key_size,
                widening_factor=self.widening_factor,
            )(h)

        h_dense = base_dense_block(_layer_norm(h))
        h_dense = _layer_norm(h_dense)
        h += h_dense

        return DecoderOutput(embeddings=h)


# ---------------------------------------------------------------------------
# Top-level transformer config and model
# ---------------------------------------------------------------------------


@dataclass
class TransformerConfig:
    """Hyperparameter configuration for the Grok transformer.

    Attributes:
        emb_size: Token embedding dimension ``D``.
        key_size: Dimension of each attention key/query head.
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value attention heads (use same as
            ``num_q_heads`` for standard MHA; use fewer for GQA).
        num_layers: Number of stacked decoder layers.
        widening_factor: FFN hidden dimension multiplier.
        attn_output_multiplier: Scalar applied to attention logits before
            tanh clamping; controls the effective softmax temperature.
        name: Optional name forwarded to the :class:`Transformer` module.

    Example::

        config = TransformerConfig(
            emb_size=256,
            key_size=64,
            num_q_heads=4,
            num_kv_heads=4,
            num_layers=2,
        )
        transformer = config.make()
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
        """Instantiate the :class:`Transformer` module from this config.

        Returns:
            A :class:`Transformer` Haiku module ready to be used inside
            ``hk.transform``.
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
    """Grok transformer stack adapted for recommendation system inference.

    Stacks ``num_layers`` :class:`DecoderLayer` modules.  Supports two
    attention modes controlled by the ``candidate_start_offset`` argument:

    - **Standard causal** (``candidate_start_offset=None``): full lower-triangular
      causal mask — suitable for autoregressive language modelling.
    - **Recommendation** (``candidate_start_offset=k``): custom mask where
      positions ``< k`` use causal attention and positions ``>= k`` (candidates)
      attend to all of ``[0, k)`` and only to themselves.  This lets all
      candidates be scored in a single forward pass without leaking
      cross-candidate signal.

    Attributes:
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value attention heads.
        key_size: Attention key/query head size.
        widening_factor: FFN hidden dimension multiplier.
        attn_output_multiplier: Logit scaling before tanh clamping.
        num_layers: Number of decoder layers.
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
        embeddings: jax.Array,                    # [B, T, D]
        mask: jax.Array,                           # [B, T]
        candidate_start_offset: Optional[int] = None,
        positions: Optional[jax.Array] = None,
    ) -> TransformerOutput:
        """Run the transformer forward pass.

        Args:
            embeddings: Input embeddings of shape ``[B, T, D]``.
            mask: Boolean padding mask of shape ``[B, T]``.
                  ``True`` indicates a valid (non-padded) position.
            candidate_start_offset: If provided, positions at or after this
                index use the recommendation attention pattern (attend to
                ``[0, offset)`` + self only). Pass ``None`` for standard
                causal autoregressive inference.
            positions: Optional custom RoPE positions of shape ``[B, T]``.
                When ``None``, standard 0-indexed sequential positions are used.

        Returns:
            :class:`TransformerOutput` with ``embeddings`` of shape
            ``[B, T, D]``.
        """
        fprop_dtype = embeddings.dtype
        _, seq_len, _ = embeddings.shape
        padding_mask = mask.copy()
        mask = mask[:, None, None, :]  # [B, H=1, T'=1, T]

        if candidate_start_offset is not None:
            attn_mask = make_recsys_attn_mask(seq_len, candidate_start_offset, fprop_dtype)
            mask = mask * attn_mask
        else:
            causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len))).astype(fprop_dtype)
            mask = mask * causal_mask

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
