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

"""Core Grok transformer implementation.

This module contains the full JAX/Haiku transformer architecture ported from
the Grok-1 open-source release (https://github.com/xai-org/grok-1) and
adapted for recommendation-system inference.

Architecture overview
---------------------
The model is a standard decoder-only transformer with the following
customisations:

* **Grouped-Query Attention (GQA)**: ``num_q_heads`` query heads are served by
  ``num_kv_heads`` key/value heads (``num_q_heads`` must be divisible by
  ``num_kv_heads``).
* **RoPE positional embeddings**: rotary embeddings applied per attention layer
  with a configurable base exponent.
* **RMS normalisation**: all LayerNorm operations use RMS-only normalisation
  (no mean subtraction), matching the original Grok-1 design.
* **SwiGLU FFN**: the feed-forward block uses a gated linear unit with a GELU
  gate, matching the formula ``FFN(x) = (GELU(W1 x) ⊙ W_v x) W2``.
* **Recommendation attention mask**: during ranking inference
  ``candidate_start_offset`` activates a specialised attention mask that
  prevents candidates from attending to each other while still attending to
  the full user+history prefix.
"""

import logging
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence, Union

import haiku as hk
import jax
import jax.numpy as jnp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Training state
# ---------------------------------------------------------------------------


class TrainingState(NamedTuple):
    """Container for model parameters used during training and inference."""

    params: hk.Params


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def ffn_size(emb_size: int, widening_factor: float) -> int:
    """Compute the hidden size of the SwiGLU feed-forward block.

    The size is set to ``round(widening_factor * emb_size * 2/3)`` and then
    rounded up to the nearest multiple of 8 for hardware alignment.

    Args:
        emb_size: Embedding / model dimension ``D``.
        widening_factor: Multiplier that scales the intermediate FFN dimension
            relative to ``emb_size``.

    Returns:
        Adjusted FFN hidden size that is a multiple of 8.
    """
    _ffn_size = int(widening_factor * emb_size) * 2 // 3
    _ffn_size = _ffn_size + (8 - _ffn_size) % 8  # ensure it's a multiple of 8
    logger.debug(f"emd_size: {emb_size} adjusted ffn_size: {_ffn_size}")
    return _ffn_size


def make_recsys_attn_mask(
    seq_len: int,
    candidate_start_offset: int,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Create the attention mask for recommendation-system inference.

    The sequence layout is assumed to be::

        [user_token, history_tokens..., candidate_tokens...]
         ^-- positions 0..candidate_start_offset-1 --^  ^-- candidate_start_offset.. --^

    Masking rules:

    * **User + history** (positions ``< candidate_start_offset``): standard
      causal attention — each token can attend to all preceding tokens.
    * **Candidates** (positions ``>= candidate_start_offset``): each candidate
      can attend to the full user+history prefix and to *itself*, but **not**
      to any other candidate.  This ensures that candidates are scored
      independently, conditioned on the same user context.

    Args:
        seq_len: Total sequence length ``T = 1 + history_len + num_candidates``.
        candidate_start_offset: Position index where the candidate block begins.
        dtype: Element data type for the returned mask array.

    Returns:
        Boolean-valued attention mask of shape ``[1, 1, T, T]`` where ``1``
        means "can attend" and ``0`` means "must not attend".
    """
    # Start with causal mask for the full sequence
    causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len), dtype=dtype))

    # Zero out candidate-to-candidate attention (bottom-right block)
    attn_mask = causal_mask.at[:, :, candidate_start_offset:, candidate_start_offset:].set(0)

    # Add back self-attention for candidates (diagonal of the candidate block)
    candidate_indices = jnp.arange(candidate_start_offset, seq_len)
    attn_mask = attn_mask.at[:, :, candidate_indices, candidate_indices].set(1)

    return attn_mask


def right_anchored_rope_positions(
    padding_mask: jax.Array,
    history_seq_len: int,
    num_user_prefix_tokens: int,
) -> jax.Array:
    """Compute RoPE position indices with right-anchored history.

    Standard sequential positions assign index 0 to the first non-padding
    token from the left.  For variable-length histories this means the most
    *recent* history token gets a different position depending on how much
    history is present, which breaks temporal consistency.

    This function instead assigns positions so that the *newest* history token
    always receives position ``history_end - 1``, regardless of how many
    padding tokens precede it.  All positions after the history block (i.e.
    candidate tokens) are clamped to ``history_end``.

    Args:
        padding_mask: Boolean mask of shape ``[B, T]``, ``True`` for valid
            (non-padding) positions.
        history_seq_len: Number of sequence positions allocated to history
            tokens (``S`` in the batch shape ``[B, S, ...]``).
        num_user_prefix_tokens: Number of tokens prepended before the history
            block (typically 1 for the user token).

    Returns:
        Float32 position tensor of shape ``[B, T]``.
    """
    history_start = num_user_prefix_tokens
    history_end = num_user_prefix_tokens + history_seq_len

    idx = jnp.arange(padding_mask.shape[1], dtype=jnp.int32)[None, :]
    history_len = padding_mask[:, history_start:history_end].sum(axis=1, dtype=jnp.int32)

    positions = jnp.where(
        (history_start <= idx) & (idx < history_end),
        history_end - history_len[:, None] + idx - history_start,
        idx,
    )

    positions = jnp.where(idx >= history_end, history_end, positions)
    positions = jnp.where(padding_mask, positions, 0).astype(jnp.float32)

    return positions


# ---------------------------------------------------------------------------
# Named-tuple output types
# ---------------------------------------------------------------------------


class MHAOutput(NamedTuple):
    """Output of the multi-head attention operation.

    Attributes:
        embeddings: Attended output of shape ``[B, T, D]``.
    """

    embeddings: jax.Array


class DecoderOutput(NamedTuple):
    """Output of a single :class:`DecoderLayer`.

    Attributes:
        embeddings: Output representations of shape ``[B, T, D]``.
    """

    embeddings: jax.Array


class TransformerOutput(NamedTuple):
    """Output of the full :class:`Transformer` stack.

    Attributes:
        embeddings: Final hidden states of shape ``[B, T, D]``.
    """

    embeddings: jax.Array


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


def hk_rms_norm(
    x: jax.Array,
    fixed_scale: bool = False,
) -> jax.Array:
    """Apply RMS normalisation to ``x``.

    Args:
        x: Input tensor of arbitrary shape; normalisation is over the last axis.
        fixed_scale: If ``True``, do not learn a scale parameter (the output is
            purely unit-RMS-normalised).

    Returns:
        Normalised tensor with the same shape and dtype as ``x``.
    """
    ln = RMSNorm(axis=-1, create_scale=not fixed_scale)
    return ln(x)


class Linear(hk.Linear):
    """Weight-only linear projection (no bias by default).

    Extends :class:`hk.Linear` with an explicit ``with_bias`` flag and
    preserves the ``fprop_dtype`` of the inputs so that mixed-precision
    training is handled correctly.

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

    def __call__(  # type: ignore[override]
        self,
        inputs: jax.Array,
    ) -> jax.Array:
        """Apply a linear transform, preserving the input dtype.

        Args:
            inputs: Input tensor of shape ``[..., input_size]``.

        Returns:
            Output tensor of shape ``[..., output_size]`` in the same dtype as
            ``inputs``.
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
    """RMS normalisation layer.

    Unlike the standard ``LayerNorm``, RMS normalisation does not subtract the
    mean before computing the scale, which simplifies the computation and often
    works equally well in practice.

    Args:
        axis: Axis (or axes, or slice) over which to compute the RMS.
        eps: Small constant added for numerical stability.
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
        """Normalise inputs by their root-mean-square.

        Args:
            inputs: Tensor of arbitrary shape.

        Returns:
            Normalised tensor with the same shape and original dtype.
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


def rotate_half(x: jax.Array) -> jax.Array:
    """Rotate each feature vector by 90 degrees in 2-D feature pairs.

    Given features ``[x1, x2]`` this returns ``[-x2, x1]``, which is used
    to implement the cross-term of the rotary embedding.

    Args:
        x: Input tensor whose last dimension is split into two equal halves.

    Returns:
        Rotated tensor with the same shape as ``x``.
    """
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((-x2, x1), axis=-1)


class RotaryEmbedding(hk.Module):
    """Rotary positional embeddings (RoPE).

    Implements the RoPE scheme from "RoFormer: Enhanced Transformer with
    Rotary Position Embedding" (Su et al., 2021,
    https://arxiv.org/abs/2104.09864).

    The embedding rotates pairs of features in the key and query tensors by an
    angle proportional to their sequence position, encoding positional
    information directly into the attention dot-product.

    Args:
        dim: Dimensionality of the per-head key / query vectors.  Must be even.
        name: Optional Haiku module name.
        base_exponent: Base for the per-dimension frequency computation.
            Defaults to 10 000.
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
        """Apply rotary embeddings to ``x``.

        Args:
            x: Input tensor with a sequence dimension at ``seq_dim``.
            seq_dim: Index of the sequence dimension in ``x``.
            offset: Scalar or per-batch offset added to sequence positions,
                used for KV-cache autoregressive decoding.
            const_position: If set, every token is assigned this fixed
                position (useful for certain inference scenarios).
            t: Pre-computed position tensor of shape ``[B, T]``.  When
                provided, ``offset`` and ``const_position`` are ignored.

        Returns:
            Position-encoded tensor with the same shape and dtype as ``x``.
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


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


class MultiHeadAttention(hk.Module):
    """Multi-head attention with grouped-query attention (GQA) support.

    Query, key, and value projections are applied independently.  When
    ``num_kv_heads < num_q_heads`` the key/value heads are shared across
    groups of query heads (standard GQA).

    RoPE positional embeddings are applied to both query and key projections
    before the dot-product.

    Args:
        num_q_heads: Number of query attention heads ``H``.
        num_kv_heads: Number of key/value heads ``H_kv``.
            Must divide ``num_q_heads``.
        key_size: Dimensionality of each head's key/query vectors ``D_k``.
        with_bias: Whether to add bias terms in the projections.
        value_size: Dimensionality of value vectors per head.  Defaults to
            ``key_size``.
        model_size: Output model dimension.  Defaults to
            ``key_size * num_q_heads``.
        attn_output_multiplier: Scalar applied to attention logits before
            the softmax, allowing the effective temperature to be tuned.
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
            query: Query tensor of shape ``[B, T, D]``.
            key: Key tensor of shape ``[B, S, D]``.
            value: Value tensor of shape ``[B, S, D]``.
            mask: Attention mask of shape ``[B, 1, T, S]`` (or broadcastable).
                Positions where ``mask == 1`` are allowed; positions where
                ``mask == 0`` are masked out with ``-1e30``.
            positions: Optional RoPE position tensor of shape ``[B, T]``.

        Returns:
            :class:`MHAOutput` with attended embeddings of shape ``[B, T, D]``.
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
        """Project ``x`` to ``[..., num_heads, head_size]``."""
        y = Linear(num_heads * head_size, with_bias=False, name=name)(x)
        *leading_dims, _ = x.shape
        return y.reshape((*leading_dims, num_heads, head_size))


# ---------------------------------------------------------------------------
# Transformer building blocks
# ---------------------------------------------------------------------------


@dataclass
class MHABlock(hk.Module):
    """Multi-head attention residual block (pre-norm).

    Applies :class:`MultiHeadAttention` to normalised inputs.  The residual
    connection is applied by the enclosing :class:`DecoderLayer`.

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        key_size: Per-head key/query dimension.
        attn_output_multiplier: Logit scale for attention (see
            :class:`MultiHeadAttention`).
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
        """Run multi-head self-attention on ``inputs``.

        Args:
            inputs: Input tensor of shape ``[B, T, D]``.
            mask: Attention mask of shape ``[B, 1, T, T]`` (or broadcastable).
            positions: Optional RoPE position tensor of shape ``[B, T]``.

        Returns:
            :class:`MHAOutput` with output embeddings of shape ``[B, T, D]``.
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

    Implements the gated FFN variant::

        h_v  = W_v  · x
        h_w1 = GELU(W_1 · x)
        h    = W_2  · (h_w1 ⊙ h_v)

    The intermediate dimension is determined by :func:`ffn_size`.

    Args:
        num_q_heads: Number of query heads (passed through for consistency).
        num_kv_heads: Number of key/value heads (passed through for consistency).
        key_size: Per-head key dimension (passed through for consistency).
        widening_factor: Controls the intermediate FFN dimension relative to
            the model dimension via :func:`ffn_size`.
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
    """Single transformer decoder layer (pre-norm, no cross-attention).

    Each layer applies:

    1. RMS-norm → MHA → RMS-norm → residual add
    2. RMS-norm → FFN → RMS-norm → residual add

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        key_size: Per-head key/query dimension.
        num_layers: Total number of layers in the stack (metadata only).
        layer_index: Index of this layer within the stack (metadata only).
        widening_factor: FFN widening factor passed to :class:`DenseBlock`.
        name: Optional Haiku module name.
        attn_output_multiplier: Logit scale for attention (see
            :class:`MultiHeadAttention`).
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
            mask: Attention mask of shape ``[B, 1, T, T]`` (or broadcastable).
            padding_mask: Unused; retained for API compatibility.
            positions: Optional RoPE position tensor of shape ``[B, T]``.

        Returns:
            :class:`DecoderOutput` with output embeddings of shape ``[B, T, D]``.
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
            h = DenseBlock(
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                key_size=self.key_size,
                widening_factor=self.widening_factor,
            )(h)
            return h

        h_dense = base_dense_block(_layer_norm(h))

        h_dense = _layer_norm(h_dense)
        h += h_dense

        return DecoderOutput(
            embeddings=h,
        )


# ---------------------------------------------------------------------------
# Convenience normalisation wrapper (used at the output of the Transformer)
# ---------------------------------------------------------------------------


def layer_norm(x: jax.Array) -> jax.Array:
    """Apply RMS normalisation.

    Thin wrapper around :func:`hk_rms_norm` exposed at the module level so
    that callers can write ``layer_norm(x)`` without importing the internal
    Haiku helper directly.

    Args:
        x: Input tensor of arbitrary shape.

    Returns:
        RMS-normalised tensor of the same shape and dtype.
    """
    return hk_rms_norm(x)


# ---------------------------------------------------------------------------
# Transformer config and model
# ---------------------------------------------------------------------------


@dataclass
class TransformerConfig:
    """Hyper-parameter configuration for the Grok transformer.

    This dataclass collects all model dimensions and can instantiate a
    :class:`Transformer` via its :meth:`make` factory.

    Example::

        config = TransformerConfig(
            emb_size=256,
            key_size=64,
            num_q_heads=4,
            num_kv_heads=4,
            num_layers=2,
        )
        model = config.make()  # returns a Transformer Haiku module

    Args:
        emb_size: Model / embedding dimension ``D``.
        key_size: Per-head key and query size ``D_k``.
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value heads (GQA; must divide
            ``num_q_heads``).
        num_layers: Depth of the transformer stack.
        widening_factor: FFN intermediate size relative to ``emb_size``.
        attn_output_multiplier: Scales attention logits before softmax.
        name: Optional name forwarded to the Haiku module.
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
        """Instantiate the :class:`Transformer` described by this config.

        Returns:
            A :class:`Transformer` Haiku module ready for use inside a
            ``hk.transform`` call.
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
    """Grok-based transformer stack.

    Stacks ``num_layers`` :class:`DecoderLayer` modules.  Supports both
    standard causal (autoregressive) attention and the recommendation-system
    attention mask where candidates attend only to the user+history prefix.

    Args:
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value heads (GQA).
        key_size: Per-head key/query dimension.
        widening_factor: FFN widening factor.
        attn_output_multiplier: Logit scale for attention.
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
        """Run the full transformer stack.

        Args:
            embeddings: Input token embeddings of shape ``[B, T, D]``.
            mask: Boolean padding mask of shape ``[B, T]``.  ``True`` marks
                valid (non-padding) positions.
            candidate_start_offset: When provided, activates the
                recommendation-system attention mask (see
                :func:`make_recsys_attn_mask`).  Positions at or beyond this
                offset are treated as candidates that score independently
                against the user+history prefix.  When ``None``, a standard
                causal mask is used instead.
            positions: Optional pre-computed RoPE position tensor of shape
                ``[B, T]``.  When ``None``, sequential positions ``0…T-1``
                are used.

        Returns:
            :class:`TransformerOutput` containing final hidden states of shape
            ``[B, T, D]``.
        """
        fprop_dtype = embeddings.dtype
        _, seq_len, _ = embeddings.shape
        padding_mask = mask.copy()
        mask = mask[:, None, None, :]  # [B, H=1, T'=1, T]

        if candidate_start_offset is not None:
            # Use recommendation system attention mask where candidates attend to
            # user+history and themselves, but not to other candidates
            attn_mask = make_recsys_attn_mask(seq_len, candidate_start_offset, fprop_dtype)
            mask = mask * attn_mask
        else:
            # Standard causal mask for autoregressive sequence modelling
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


# ---------------------------------------------------------------------------
# Convenience inference function
# ---------------------------------------------------------------------------


def inference(
    config: "TransformerConfig",
    embeddings: jax.Array,
    mask: jax.Array,
    candidate_start_offset: Optional[int] = None,
    positions: Optional[jax.Array] = None,
    seed: int = 0,
) -> jax.Array:
    """Run a single forward pass through the transformer described by *config*.

    This is a stateless convenience wrapper that constructs a
    :class:`Transformer` inside a ``hk.transform`` closure, initialises
    parameters from *embeddings* (using *seed* as the PRNG key), and returns
    the final hidden-state tensor.

    Use this function for quick experimentation and shape-checking; in
    production code prefer constructing the transform once and caching the
    parameters.

    Args:
        config: Hyper-parameter configuration that describes the transformer.
        embeddings: Input token embeddings of shape ``[B, T, D]`` where
            ``D == config.emb_size``.
        mask: Boolean padding mask of shape ``[B, T]``.  ``True`` marks valid
            (non-padding) positions.
        candidate_start_offset: When provided, activates the recommendation
            attention mask (candidates attend only to user+history prefix and
            themselves).  Pass ``None`` for standard causal attention.
        positions: Optional pre-computed RoPE position tensor of shape
            ``[B, T]``.  Defaults to sequential positions when ``None``.
        seed: Integer seed used to construct the JAX PRNG key for parameter
            initialisation.

    Returns:
        Hidden-state tensor of shape ``[B, T, D]``, identical in shape to
        *embeddings*.
    """

    def forward(
        emb: jax.Array,
        msk: jax.Array,
        cso: Optional[int],
        pos: Optional[jax.Array],
    ) -> jax.Array:
        model = config.make()
        out = model(emb, msk, candidate_start_offset=cso, positions=pos)
        return out.embeddings

    transformed = hk.without_apply_rng(hk.transform(forward))
    rng = jax.random.PRNGKey(seed)
    params = transformed.init(rng, embeddings, mask, candidate_start_offset, positions)
    return transformed.apply(params, embeddings, mask, candidate_start_offset, positions)
