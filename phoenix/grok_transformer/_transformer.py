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

"""Core Grok transformer architecture.

This module contains the building blocks of the Grok transformer:
  - RMSNorm layer normalisation
  - Rotary position embeddings (RoPE)
  - Multi-head attention (with grouped-query support)
  - Feed-forward / dense block (SwiGLU-style)
  - Stacked decoder layers
  - Top-level Transformer module
"""

import logging
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence, Union

import haiku as hk
import jax
import jax.numpy as jnp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Named-tuple outputs
# ---------------------------------------------------------------------------


class MHAOutput(NamedTuple):
    """Outputs of one multi-head-attention operation."""

    embeddings: jax.Array


class DecoderOutput(NamedTuple):
    """Outputs of one transformer decoder layer."""

    embeddings: jax.Array


class TransformerOutput(NamedTuple):
    """Outputs of the full transformer stack."""

    embeddings: jax.Array


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def ffn_size(emb_size: int, widening_factor: float) -> int:
    """Compute the hidden dimension for the feed-forward block.

    Follows the SwiGLU convention: set to (2/3) * widening_factor * emb_size
    rounded up to a multiple of 8.

    Args:
        emb_size: Model embedding dimension.
        widening_factor: Multiplier controlling FFN capacity.

    Returns:
        Hidden dimension, rounded to a multiple of 8.
    """
    _ffn_size = int(widening_factor * emb_size) * 2 // 3
    _ffn_size = _ffn_size + (8 - _ffn_size) % 8  # ensure multiple of 8
    logger.debug("emb_size: %d  adjusted ffn_size: %d", emb_size, _ffn_size)
    return _ffn_size


def rotate_half(x: jax.Array) -> jax.Array:
    """Obtain the rotated counterpart of each feature for RoPE.

    Splits the last dimension in half and returns [-x2, x1].

    Args:
        x: Input array of shape [..., D] where D is even.

    Returns:
        Array of the same shape with the two halves negated and swapped.
    """
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((-x2, x1), axis=-1)


# ---------------------------------------------------------------------------
# Layer normalisation
# ---------------------------------------------------------------------------


class RMSNorm(hk.RMSNorm):
    """RMS layer normalisation with float32 accumulation.

    Identical to ``hk.RMSNorm`` but:
    * Accumulation is always done in float32 for numerical stability.
    * The scale parameter is initialised to zero (rather than one).
    * Optionally operates without a learned scale (``create_scale=False``).
    """

    def __init__(
        self,
        axis: Union[int, Sequence[int], slice],
        eps: float = 1e-5,
        name: Optional[str] = None,
        create_scale: bool = True,
    ) -> None:
        super().__init__(axis, eps, create_scale=create_scale, name=name)

    def __call__(self, inputs: jax.Array) -> jax.Array:  # type: ignore[override]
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
        mean_squared = jnp.mean(jnp.square(inputs), axis=[-1], keepdims=True)
        mean_squared = jnp.broadcast_to(mean_squared, inputs.shape)
        normed_inputs = inputs * jax.lax.rsqrt(mean_squared + self.eps)
        outputs = scale * normed_inputs
        return outputs.astype(fprop_dtype)


def hk_rms_norm(
    x: jax.Array,
    fixed_scale: bool = False,
) -> jax.Array:
    """Apply RMSNorm to ``x`` with default settings.

    Args:
        x: Input array.
        fixed_scale: When ``True`` the scale is fixed to 1 (no learned parameter).

    Returns:
        Normalised array with the same shape and dtype as ``x``.
    """
    ln = RMSNorm(axis=-1, create_scale=not fixed_scale)
    return ln(x)


# ---------------------------------------------------------------------------
# Linear projection
# ---------------------------------------------------------------------------


class Linear(hk.Linear):
    """Linear layer with zero-initialised weights.

    Args:
        output_size: Number of output features.
        with_bias: Whether to add a learnable bias term.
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

    def __call__(self, inputs: jax.Array) -> jax.Array:  # type: ignore[override]
        """Compute a linear transform of the input.

        Args:
            inputs: Input array of shape [..., input_size].

        Returns:
            Output array of shape [..., output_size].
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


# ---------------------------------------------------------------------------
# Rotary position embeddings (RoPE)
# ---------------------------------------------------------------------------


class RotaryEmbedding(hk.Module):
    """Applies rotary position embeddings (RoPE) to a query or key tensor.

    Reference: https://arxiv.org/abs/2104.09864

    Attributes:
        dim: Dimensionality of the feature vectors (must be even).
        base_exponent: Base for the geometric frequency sequence.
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
            x: Input query/key tensor.
            seq_dim: The axis that corresponds to sequence positions.
            offset: Scalar or per-batch integer offset added to position indices.
            const_position: When set, all positions use this fixed integer index.
            t: Optional explicit position tensor of shape [batch, seq_len].  When
               provided, ``offset`` and ``const_position`` are ignored.

        Returns:
            Tensor with the same shape and dtype as ``x`` with rotary embeddings applied.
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
        return x.astype(fprop_dtype)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


class MultiHeadAttention(hk.Module):
    """Multi-head attention with optional grouped-query (GQA) support.

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads (must divide ``num_q_heads``).
        key_size: Dimension of each query/key head.
        with_bias: Whether projection layers include a bias term.
        value_size: Dimension of each value head (defaults to ``key_size``).
        model_size: Output projection dimension (defaults to ``key_size * num_q_heads``).
        attn_output_multiplier: Scales attention logits before soft-capping.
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
            query: Query tensor of shape [B, T_q, D].
            key: Key tensor of shape [B, T_k, D].
            value: Value tensor of shape [B, T_k, D].
            mask: Boolean/float attention mask of shape [B, 1, T_q, T_k].
                  A value of 1 means the position *can* be attended to.
            positions: Optional custom RoPE position tensor [B, T].

        Returns:
            :class:`MHAOutput` containing the attended output embeddings
            of shape [B, T_q, model_size].
        """
        projection = self._linear_projection

        assert key.shape[:2] == value.shape[:2], (
            f"key/value shape mismatch: {key.shape}/{value.shape}"
        )

        if mask is not None:
            assert mask.ndim == 4
            assert mask.shape[0] in {1, query.shape[0]}
            assert key.shape[0] in {1, query.shape[0]}
            assert mask.shape[1] == 1
            assert mask.shape[2] in {1, query.shape[1]}
            assert mask.shape[3] in {1, key.shape[1]}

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

        # Attention logits – always in float32 for stability.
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
        y = Linear(num_heads * head_size, with_bias=False, name=name)(x)
        *leading_dims, _ = x.shape
        return y.reshape((*leading_dims, num_heads, head_size))


# ---------------------------------------------------------------------------
# Building blocks: MHA block, Dense block, Decoder layer
# ---------------------------------------------------------------------------


@dataclass
class MHABlock(hk.Module):
    """Pre-norm MHA wrapper (no residual connection – applied in DecoderLayer).

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        key_size: Per-head key/query dimension.
        attn_output_multiplier: Logit scale factor.
    """

    num_q_heads: int
    num_kv_heads: int
    key_size: int
    attn_output_multiplier: float = 1.0

    @hk.transparent
    def __call__(
        self,
        inputs: jax.Array,  # [B, T, D]
        mask: jax.Array,  # [B, 1, T, T] or broadcastable
        positions: Optional[jax.Array] = None,
    ) -> MHAOutput:
        """Apply multi-head attention to ``inputs``.

        Args:
            inputs: Input embeddings of shape [B, T, D].
            mask: Attention mask of shape [B, 1, T, T] (1 = attend, 0 = mask).
            positions: Optional RoPE position tensor [B, T].

        Returns:
            :class:`MHAOutput` with attended embeddings.
        """
        _, _, model_size = inputs.shape
        assert mask.ndim == 4, f"Expected 4-D mask, got shape {mask.shape}"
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

        return attn_block(inputs, inputs, inputs, mask)


@dataclass
class DenseBlock(hk.Module):
    """SwiGLU-style feed-forward block.

    Args:
        num_q_heads: Passed through (unused in FFN, kept for API consistency).
        num_kv_heads: Passed through (unused).
        key_size: Passed through (unused).
        widening_factor: Controls FFN hidden dimension via :func:`ffn_size`.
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
        """Apply the dense feed-forward transformation.

        Args:
            inputs: Input embeddings of shape [B, T, D].

        Returns:
            Output embeddings of shape [B, T, D].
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
        return Linear(model_size, with_bias=False)(h_w1 * h_v)


@dataclass
class DecoderLayer(hk.Module):
    """Single transformer decoder layer (pre-norm, residual connections).

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        key_size: Per-head key/query dimension.
        num_layers: Total number of layers (used for layer-index logging).
        layer_index: Zero-based index of this layer (optional, for logging).
        widening_factor: FFN capacity multiplier.
        name: Optional Haiku module name.
        attn_output_multiplier: Attention logit scale.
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
        """Apply one decoder layer to ``inputs``.

        Follows the pre-norm transformer recipe:
        1. RMSNorm → MHA → RMSNorm → residual
        2. RMSNorm → FFN → RMSNorm → residual

        Args:
            inputs: Input embeddings of shape [B, T, D].
            mask: Combined causal + padding mask [B, 1, T, T].
            padding_mask: Raw padding mask [B, T] (currently unused, reserved for
                future use such as per-layer dropout).
            positions: Optional custom RoPE positions [B, T].

        Returns:
            :class:`DecoderOutput` containing transformed embeddings.
        """
        del padding_mask  # Unused – kept for signature compatibility.

        def layer_norm(x: jax.Array) -> jax.Array:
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
        h = h + h_attn

        h_dense = DenseBlock(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            key_size=self.key_size,
            widening_factor=self.widening_factor,
        )(layer_norm(h))
        h_dense = layer_norm(h_dense)
        h = h + h_dense

        return DecoderOutput(embeddings=h)


# ---------------------------------------------------------------------------
# Attention mask helpers
# ---------------------------------------------------------------------------


def make_recsys_attn_mask(
    seq_len: int,
    candidate_start_offset: int,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Create an attention mask for recommendation-system inference.

    The mask encodes the following visibility rules:
    * Positions ``[0, candidate_start_offset)`` (user token + history): full
      causal attention among themselves.
    * Positions ``[candidate_start_offset, seq_len)`` (candidates): each
      candidate can attend to the user+history prefix and to *itself*, but
      **not** to other candidates.  This ensures independent scoring.

    Args:
        seq_len: Total sequence length (user + history + candidates).
        candidate_start_offset: Index of the first candidate token.
        dtype: Element dtype for the returned mask.

    Returns:
        Float mask of shape [1, 1, seq_len, seq_len] where 1 = attend.
    """
    causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=dtype))

    # Zero out all candidate → candidate cross-attention …
    attn_mask = causal_mask.at[:, :, candidate_start_offset:, candidate_start_offset:].set(0)

    # … then restore each candidate's self-attention on the diagonal.
    candidate_indices = jnp.arange(candidate_start_offset, seq_len)
    attn_mask = attn_mask.at[:, :, candidate_indices, candidate_indices].set(1)

    return attn_mask


# ---------------------------------------------------------------------------
# Top-level Transformer
# ---------------------------------------------------------------------------


@dataclass
class Transformer(hk.Module):
    """Full Grok transformer stack.

    Applies ``num_layers`` :class:`DecoderLayer` modules in sequence,
    supporting both standard causal language-modelling and recommendation-
    system inference (via ``candidate_start_offset``).

    Args:
        num_q_heads: Number of query heads per layer.
        num_kv_heads: Number of key/value heads (grouped-query attention).
        key_size: Per-head key/query dimension.
        widening_factor: FFN hidden dimension multiplier.
        attn_output_multiplier: Scales pre-softmax attention logits.
        num_layers: Depth of the transformer stack.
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
        mask: jax.Array,  # [B, T]
        candidate_start_offset: Optional[int] = None,
        positions: Optional[jax.Array] = None,
    ) -> TransformerOutput:
        """Run the transformer on ``embeddings``.

        Args:
            embeddings: Input embeddings of shape [B, T, D].
            mask: Padding mask of shape [B, T]; ``True`` for valid positions.
            candidate_start_offset: When provided, enables recommendation-
                system attention where each candidate token attends only to
                the user+history prefix and itself.  Pass ``None`` for
                standard causal language modelling.
            positions: Optional explicit RoPE position indices [B, T].
                When ``None``, sequential positions ``0, 1, …, T-1`` are used.

        Returns:
            :class:`TransformerOutput` containing output embeddings of shape [B, T, D].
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
            mask = mask * causal_mask  # [B, H=1, T, T]

        h = embeddings

        for i in range(self.num_layers):
            decoder_output = DecoderLayer(
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                key_size=self.key_size,
                widening_factor=self.widening_factor,
                num_layers=self.num_layers,
                attn_output_multiplier=self.attn_output_multiplier,
                name=f"decoder_layer_{i}",
                layer_index=i,
            )(h, mask, padding_mask, positions=positions)
            h = decoder_output.embeddings

        return TransformerOutput(embeddings=h)
