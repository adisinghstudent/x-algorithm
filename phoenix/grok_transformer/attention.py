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

"""Attention and feed-forward sub-layers for the Grok transformer.

Contains:
* :class:`MultiHeadAttention` — grouped-query attention (GQA) with
  RoPE and soft-capped logits.
* :class:`MHABlock` — pre-norm wrapper around
  :class:`MultiHeadAttention` for self-attention.
* :class:`DenseBlock` — SwiGLU feed-forward network.
* :class:`DecoderLayer` — one full transformer decoder layer
  (pre-norm MHA → residual → pre-norm FFN → residual).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import haiku as hk
import jax
import jax.numpy as jnp

from .layers import (
    DecoderOutput,
    Linear,
    MHAOutput,
    RotaryEmbedding,
    ffn_size,
    hk_rms_norm,
)


# ---------------------------------------------------------------------------
# Multi-head attention
# ---------------------------------------------------------------------------


class MultiHeadAttention(hk.Module):
    """Grouped-query multi-head attention (GQA) with RoPE and logit soft-cap.

    Key properties:

    * **Grouped-query attention**: ``num_q_heads`` query heads share
      ``num_kv_heads`` key/value heads
      (``num_q_heads`` must be divisible by ``num_kv_heads``).
    * **Rotary embeddings**: RoPE is applied to both query and key heads
      before computing dot-product attention.
    * **Soft-capped logits**: raw attention logits are passed through
      ``30 * tanh(logit / 30)`` before masking and softmax, which prevents
      logit explosion while preserving gradient flow.

    Args:
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value heads (must divide ``num_q_heads``).
        key_size: Per-head key and query dimension.
        with_bias: Whether projection layers include a bias (default ``True``).
        value_size: Per-head value dimension; defaults to ``key_size``.
        model_size: Output projection size; defaults to
            ``key_size * num_q_heads``.
        attn_output_multiplier: Scalar multiplier applied to raw logits
            before the soft-cap.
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
        """Compute grouped-query attention.

        Args:
            query: Query array of shape ``[B, T_q, D]``.
            key: Key array of shape ``[B, T_k, D]``.
            value: Value array of shape ``[B, T_k, D]``.
            mask: Attention mask of shape ``[B, 1, T_q, T_k]``.
                Positions where ``mask == 1`` are allowed to attend;
                positions where ``mask == 0`` are masked to ``-1e30``.
            positions: Optional ``[B, T]`` RoPE position array.  When
                ``None``, sequential positions starting from 0 are used.

        Returns:
            :class:`~grok_transformer.layers.MHAOutput` containing the
            attended output of shape ``[B, T_q, model_size]``.
        """
        projection = self._linear_projection

        assert key.shape[:2] == value.shape[:2], (
            f"key/value batch+seq shape mismatch: {key.shape} vs {value.shape}"
        )

        if mask is not None:
            assert mask.ndim == 4
            assert mask.shape[0] in {1, query.shape[0]}, (
                f"mask batch dim {mask.shape[0]} incompatible with query batch {query.shape[0]}"
            )
            assert key.shape[0] in {1, query.shape[0]}
            assert mask.shape[1] == 1
            assert mask.shape[2] in {1, query.shape[1]}
            assert mask.shape[3] in {1, key.shape[1]}

        assert self.num_q_heads % self.num_kv_heads == 0, (
            f"num_q_heads ({self.num_q_heads}) must be divisible by "
            f"num_kv_heads ({self.num_kv_heads})"
        )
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

        # Attention softmax in fp32 for numerical stability.
        attn_logits = jnp.einsum("...thHd,...Thd->...hHtT", query_heads, key_heads).astype(
            jnp.float32
        )
        attn_logits *= self.attn_output_multiplier

        # Soft-cap: prevents logit explosion while preserving gradient flow.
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

        # Weighted sum over values, then flatten heads.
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


# ---------------------------------------------------------------------------
# MHA block (pre-norm self-attention wrapper)
# ---------------------------------------------------------------------------


@dataclass
class MHABlock(hk.Module):
    """Pre-norm self-attention block.

    Applies :class:`MultiHeadAttention` to the same input as query, key,
    and value (self-attention).  No residual connection is applied here;
    that is handled by the enclosing :class:`DecoderLayer`.

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        key_size: Per-head key/query dimension.
        attn_output_multiplier: Logit scalar passed to
            :class:`MultiHeadAttention`.
    """

    num_q_heads: int
    num_kv_heads: int
    key_size: int
    attn_output_multiplier: float = 1.0

    @hk.transparent
    def __call__(
        self,
        inputs: jax.Array,  # [B, T, D]
        mask: jax.Array,  # [B, 1, T, T] or [B, 1, 1, T] or [1, 1, 1, 1]
        positions: Optional[jax.Array] = None,
    ) -> MHAOutput:
        """Run self-attention over ``inputs``.

        Args:
            inputs: Embedding sequence of shape ``[B, T, D]``.
            mask: Attention mask of shape ``[B, 1, T, T]`` (or broadcast
                variants).
            positions: Optional RoPE positions of shape ``[B, T]``.

        Returns:
            :class:`~grok_transformer.layers.MHAOutput` with ``embeddings``
            of shape ``[B, T, D]``.
        """
        _, _, model_size = inputs.shape
        assert mask.ndim == 4, f"mask must be 4-D, got shape {mask.shape}"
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


# ---------------------------------------------------------------------------
# Dense (FFN) block
# ---------------------------------------------------------------------------


@dataclass
class DenseBlock(hk.Module):
    """SwiGLU feed-forward network.

    Implements the gated variant of the FFN:
    ``output = Linear(gelu(W1 x) * (Wv x))``.

    Args:
        num_q_heads: Passed through for interface consistency (unused
            internally but kept so the block can be constructed uniformly
            alongside :class:`MHABlock`).
        num_kv_heads: Same as above.
        key_size: Same as above.
        widening_factor: Controls the hidden dim via
            :func:`~grok_transformer.layers.ffn_size`.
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
            inputs: Input sequence of shape ``[B, T, D]``.

        Returns:
            Output sequence of shape ``[B, T, D]``.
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


# ---------------------------------------------------------------------------
# Decoder layer
# ---------------------------------------------------------------------------


@dataclass
class DecoderLayer(hk.Module):
    """Single transformer decoder layer.

    Applies the standard pre-norm pattern::

        h = h + LayerNorm(MHA(LayerNorm(h), mask))
        h = h + LayerNorm(FFN(LayerNorm(h)))

    Args:
        num_q_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        key_size: Per-head key/query dimension.
        num_layers: Total number of layers in the stack (stored for
            context; not used within a single layer).
        layer_index: Zero-based position of this layer in the stack
            (optional; used for logging).
        widening_factor: FFN widening factor.
        name: Optional Haiku module name.
        attn_output_multiplier: Logit scalar for attention.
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
        """Transform input embeddings via self-attention and FFN.

        Args:
            inputs: Input sequence of shape ``[B, T, D]``.
            mask: Attention mask of shape ``[B, 1, T, T]`` (or broadcast
                variants).
            padding_mask: Padding mask of shape ``[B, T]`` (currently
                unused inside the layer but kept for API symmetry).
            positions: Optional RoPE positions of shape ``[B, T]``.

        Returns:
            :class:`~grok_transformer.layers.DecoderOutput` with
            ``embeddings`` of shape ``[B, T, D]``.
        """
        del padding_mask  # Unused at layer level.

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
        h += h_attn

        h_dense = DenseBlock(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            key_size=self.key_size,
            widening_factor=self.widening_factor,
        )(layer_norm(h))

        h_dense = layer_norm(h_dense)
        h += h_dense

        return DecoderOutput(embeddings=h)
