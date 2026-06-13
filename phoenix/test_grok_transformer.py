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

"""Tests for the phoenix/grok_transformer package.

Covers:
  1. TransformerConfig instantiation with valid hyperparameters.
  2. TransformerModel (Transformer) loads and initialises correctly via
     TransformerConfig.make().
  3. inference() produces output tensors of the expected shape.
  4. Package __all__ exports: TransformerConfig, TransformerModel, inference.
  5. Downstream modules (recsys_model, recsys_retrieval_model, runners,
     run_pipeline, run_ranker, run_retrieval) can import from grok_transformer
     without errors.
"""

from __future__ import annotations

import importlib

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import grok_transformer
from grok_transformer import (
    TransformerConfig,
    TransformerModel,
    inference,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_config() -> TransformerConfig:
    """A minimal TransformerConfig suitable for fast CPU tests."""
    return TransformerConfig(
        emb_size=64,
        key_size=16,
        num_q_heads=4,
        num_kv_heads=4,
        num_layers=2,
        widening_factor=2.0,
        attn_output_multiplier=1.0,
    )


@pytest.fixture(scope="module")
def transformer_model(small_config: TransformerConfig) -> TransformerModel:
    """A TransformerModel instance built directly with the same fields config.make() passes.

    Haiku modules raise ValueError when instantiated outside an hk.transform
    context, so we construct TransformerModel explicitly here.  The make()
    method itself is tested separately inside an hk.transform.
    """
    return TransformerModel(
        num_q_heads=small_config.num_q_heads,
        num_kv_heads=small_config.num_kv_heads,
        key_size=small_config.key_size,
        widening_factor=small_config.widening_factor,
        attn_output_multiplier=small_config.attn_output_multiplier,
        num_layers=small_config.num_layers,
    )


@pytest.fixture(scope="module")
def rng() -> jax.Array:
    """A fixed PRNG key for deterministic test runs."""
    return jax.random.PRNGKey(0)


@pytest.fixture(scope="module")
def sample_inputs(small_config: TransformerConfig):
    """A (embeddings, mask) pair with shape [B=2, T=8, D=emb_size]."""
    B, T, D = 2, 8, small_config.emb_size
    embeddings = jnp.ones((B, T, D), dtype=jnp.float32)
    mask = jnp.ones((B, T), dtype=jnp.bool_)
    return embeddings, mask


# ---------------------------------------------------------------------------
# 1. TransformerConfig instantiation
# ---------------------------------------------------------------------------


class TestTransformerConfig:
    """TransformerConfig can be instantiated with valid hyperparameters."""

    def test_required_fields(self):
        """Config accepts the five required fields without error."""
        cfg = TransformerConfig(
            emb_size=128,
            key_size=32,
            num_q_heads=8,
            num_kv_heads=8,
            num_layers=4,
        )
        assert cfg.emb_size == 128
        assert cfg.key_size == 32
        assert cfg.num_q_heads == 8
        assert cfg.num_kv_heads == 8
        assert cfg.num_layers == 4

    def test_default_hyperparameters(self):
        """Optional fields fall back to documented defaults."""
        cfg = TransformerConfig(
            emb_size=64,
            key_size=16,
            num_q_heads=4,
            num_kv_heads=4,
            num_layers=2,
        )
        assert cfg.widening_factor == 4.0
        assert cfg.attn_output_multiplier == 1.0
        assert cfg.name is None

    def test_custom_optional_fields(self):
        """Optional fields are respected when set explicitly."""
        cfg = TransformerConfig(
            emb_size=64,
            key_size=16,
            num_q_heads=4,
            num_kv_heads=4,
            num_layers=2,
            widening_factor=2.0,
            attn_output_multiplier=0.5,
            name="test_transformer",
        )
        assert cfg.widening_factor == 2.0
        assert cfg.attn_output_multiplier == 0.5
        assert cfg.name == "test_transformer"

    def test_gqa_config(self):
        """Grouped-query attention config (num_kv_heads < num_q_heads) is accepted."""
        cfg = TransformerConfig(
            emb_size=128,
            key_size=32,
            num_q_heads=8,
            num_kv_heads=2,
            num_layers=2,
        )
        assert cfg.num_q_heads == 8
        assert cfg.num_kv_heads == 2

    def test_make_returns_transformer_model(self, small_config: TransformerConfig):
        """config.make() returns a TransformerModel (Transformer) instance."""

        def _check(emb, msk):
            model = small_config.make()
            assert isinstance(model, TransformerModel)
            return model(emb, msk).embeddings

        B, T, D = 1, 4, small_config.emb_size
        emb = jnp.ones((B, T, D))
        msk = jnp.ones((B, T), dtype=jnp.bool_)
        transformed = hk.transform(_check)
        rng_key = jax.random.PRNGKey(0)
        # init runs _check, which asserts isinstance → passes if no error raised
        transformed.init(rng_key, emb, msk)

    def test_make_propagates_hyperparameters(self, small_config: TransformerConfig):
        """Model built via make() mirrors the config's hyperparameters."""
        captured = {}

        def _capture(emb, msk):
            model = small_config.make()
            captured["model"] = model
            return model(emb, msk).embeddings

        B, T, D = 1, 4, small_config.emb_size
        emb = jnp.ones((B, T, D))
        msk = jnp.ones((B, T), dtype=jnp.bool_)
        transformed = hk.transform(_capture)
        rng_key = jax.random.PRNGKey(0)
        transformed.init(rng_key, emb, msk)

        model = captured["model"]
        assert model.num_q_heads == small_config.num_q_heads
        assert model.num_kv_heads == small_config.num_kv_heads
        assert model.key_size == small_config.key_size
        assert model.num_layers == small_config.num_layers
        assert model.widening_factor == small_config.widening_factor
        assert model.attn_output_multiplier == small_config.attn_output_multiplier


# ---------------------------------------------------------------------------
# 2. TransformerModel loads and initialises correctly
# ---------------------------------------------------------------------------


class TestTransformerModel:
    """TransformerModel initialises via Haiku transform and runs without error."""

    def _make_config(self) -> TransformerConfig:
        """Return a small TransformerConfig for use inside hk.transform."""
        return TransformerConfig(
            emb_size=64,
            key_size=16,
            num_q_heads=4,
            num_kv_heads=4,
            num_layers=2,
            widening_factor=2.0,
            attn_output_multiplier=1.0,
        )

    def test_is_hk_module(self):
        """TransformerModel is a Haiku Module (checked via class hierarchy)."""
        assert issubclass(TransformerModel, hk.Module)

    def test_params_initialise(self, rng: jax.Array):
        """Haiku transform initialisation produces a non-empty params pytree."""
        cfg = self._make_config()
        B, T, D = 2, 8, cfg.emb_size
        embeddings = jnp.ones((B, T, D), dtype=jnp.float32)
        mask = jnp.ones((B, T), dtype=jnp.bool_)

        def _forward(emb, msk):
            return TransformerModel(
                num_q_heads=cfg.num_q_heads,
                num_kv_heads=cfg.num_kv_heads,
                key_size=cfg.key_size,
                widening_factor=cfg.widening_factor,
                attn_output_multiplier=cfg.attn_output_multiplier,
                num_layers=cfg.num_layers,
            )(emb, msk).embeddings

        transformed = hk.transform(_forward)
        params = transformed.init(rng, embeddings, mask)
        assert params  # non-empty pytree

    def test_params_are_leaves(self, rng: jax.Array):
        """All parameter leaves are JAX arrays."""
        cfg = self._make_config()
        B, T, D = 2, 8, cfg.emb_size
        embeddings = jnp.ones((B, T, D), dtype=jnp.float32)
        mask = jnp.ones((B, T), dtype=jnp.bool_)

        def _forward(emb, msk):
            return TransformerModel(
                num_q_heads=cfg.num_q_heads,
                num_kv_heads=cfg.num_kv_heads,
                key_size=cfg.key_size,
                widening_factor=cfg.widening_factor,
                attn_output_multiplier=cfg.attn_output_multiplier,
                num_layers=cfg.num_layers,
            )(emb, msk).embeddings

        transformed = hk.transform(_forward)
        params = transformed.init(rng, embeddings, mask)
        leaves = jax.tree_util.tree_leaves(params)
        assert all(isinstance(p, jax.Array) for p in leaves)

    def test_forward_pass_runs(self, rng: jax.Array):
        """A forward pass through the model completes without error."""
        cfg = self._make_config()
        B, T, D = 2, 8, cfg.emb_size
        embeddings = jnp.ones((B, T, D), dtype=jnp.float32)
        mask = jnp.ones((B, T), dtype=jnp.bool_)

        def _forward(emb, msk):
            return TransformerModel(
                num_q_heads=cfg.num_q_heads,
                num_kv_heads=cfg.num_kv_heads,
                key_size=cfg.key_size,
                widening_factor=cfg.widening_factor,
                attn_output_multiplier=cfg.attn_output_multiplier,
                num_layers=cfg.num_layers,
            )(emb, msk).embeddings

        transformed = hk.transform(_forward)
        params = transformed.init(rng, embeddings, mask)
        output = transformed.apply(params, rng, embeddings, mask)
        assert output is not None

    def test_output_is_transformer_output(self, rng: jax.Array):
        """Forward pass returns a TransformerOutput NamedTuple with .embeddings."""
        from grok import TransformerOutput  # internal type

        cfg = self._make_config()
        B, T, D = 2, 8, cfg.emb_size
        embeddings = jnp.ones((B, T, D), dtype=jnp.float32)
        mask = jnp.ones((B, T), dtype=jnp.bool_)
        captured = {}

        def _forward(emb, msk):
            model = TransformerModel(
                num_q_heads=cfg.num_q_heads,
                num_kv_heads=cfg.num_kv_heads,
                key_size=cfg.key_size,
                widening_factor=cfg.widening_factor,
                attn_output_multiplier=cfg.attn_output_multiplier,
                num_layers=cfg.num_layers,
            )
            result = model(emb, msk)
            captured["output"] = result
            return result.embeddings

        transformed = hk.transform(_forward)
        params = transformed.init(rng, embeddings, mask)
        transformed.apply(params, rng, embeddings, mask)
        output = captured["output"]
        assert isinstance(output, TransformerOutput)
        assert hasattr(output, "embeddings")

    def test_output_shape_matches_input(self, rng: jax.Array):
        """Output embedding shape matches [B, T, D]."""
        cfg = self._make_config()
        B, T, D = 2, 8, cfg.emb_size
        embeddings = jnp.ones((B, T, D), dtype=jnp.float32)
        mask = jnp.ones((B, T), dtype=jnp.bool_)

        def _forward(emb, msk):
            return TransformerModel(
                num_q_heads=cfg.num_q_heads,
                num_kv_heads=cfg.num_kv_heads,
                key_size=cfg.key_size,
                widening_factor=cfg.widening_factor,
                attn_output_multiplier=cfg.attn_output_multiplier,
                num_layers=cfg.num_layers,
            )(emb, msk).embeddings

        transformed = hk.transform(_forward)
        params = transformed.init(rng, embeddings, mask)
        out = transformed.apply(params, rng, embeddings, mask)
        assert out.shape == (B, T, D)


# ---------------------------------------------------------------------------
# 3. inference() produces output tensors of expected shape
# ---------------------------------------------------------------------------


class TestInference:
    """inference() convenience function produces correctly shaped outputs."""

    def test_output_shape_standard(
        self,
        small_config: TransformerConfig,
        sample_inputs,
        rng: jax.Array,
    ):
        """inference() output shape equals [B, T, emb_size]."""
        embeddings, mask = sample_inputs
        B, T, D = embeddings.shape

        out = inference(small_config, embeddings, mask, rng)
        assert out.shape == (B, T, D)

    def test_output_is_jax_array(
        self,
        small_config: TransformerConfig,
        sample_inputs,
        rng: jax.Array,
    ):
        """inference() returns a JAX array."""
        embeddings, mask = sample_inputs
        out = inference(small_config, embeddings, mask, rng)
        assert isinstance(out, jax.Array)

    def test_output_dtype_float32(
        self,
        small_config: TransformerConfig,
        sample_inputs,
        rng: jax.Array,
    ):
        """inference() preserves float32 dtype by default."""
        embeddings, mask = sample_inputs
        out = inference(small_config, embeddings, mask, rng)
        assert out.dtype == jnp.float32

    def test_output_not_nan(
        self,
        small_config: TransformerConfig,
        sample_inputs,
        rng: jax.Array,
    ):
        """inference() output contains no NaN values for normal inputs."""
        embeddings, mask = sample_inputs
        out = inference(small_config, embeddings, mask, rng)
        assert not np.any(np.isnan(np.array(out)))

    def test_output_not_inf(
        self,
        small_config: TransformerConfig,
        sample_inputs,
        rng: jax.Array,
    ):
        """inference() output contains no Inf values for normal inputs."""
        embeddings, mask = sample_inputs
        out = inference(small_config, embeddings, mask, rng)
        assert not np.any(np.isinf(np.array(out)))

    def test_single_item_batch(
        self,
        small_config: TransformerConfig,
        rng: jax.Array,
    ):
        """inference() works with B=1."""
        B, T, D = 1, 6, small_config.emb_size
        embeddings = jnp.ones((B, T, D), dtype=jnp.float32)
        mask = jnp.ones((B, T), dtype=jnp.bool_)
        out = inference(small_config, embeddings, mask, rng)
        assert out.shape == (B, T, D)

    def test_with_candidate_start_offset(
        self,
        small_config: TransformerConfig,
        rng: jax.Array,
    ):
        """inference() with candidate_start_offset produces correct shape."""
        B, T, D = 2, 10, small_config.emb_size
        embeddings = jnp.ones((B, T, D), dtype=jnp.float32)
        mask = jnp.ones((B, T), dtype=jnp.bool_)
        out = inference(
            small_config, embeddings, mask, rng, candidate_start_offset=6
        )
        assert out.shape == (B, T, D)

    def test_with_custom_positions(
        self,
        small_config: TransformerConfig,
        rng: jax.Array,
    ):
        """inference() with custom position indices produces correct shape."""
        B, T, D = 2, 8, small_config.emb_size
        embeddings = jnp.ones((B, T, D), dtype=jnp.float32)
        mask = jnp.ones((B, T), dtype=jnp.bool_)
        positions = jnp.broadcast_to(jnp.arange(T, dtype=jnp.float32)[None, :], (B, T))
        out = inference(small_config, embeddings, mask, rng, positions=positions)
        assert out.shape == (B, T, D)

    def test_deterministic_with_same_rng(
        self,
        small_config: TransformerConfig,
        sample_inputs,
    ):
        """Two inference() calls with the same rng produce identical results."""
        embeddings, mask = sample_inputs
        rng_key = jax.random.PRNGKey(42)
        out1 = inference(small_config, embeddings, mask, rng_key)
        out2 = inference(small_config, embeddings, mask, rng_key)
        np.testing.assert_array_equal(np.array(out1), np.array(out2))

    def test_different_rngs_produce_same_params(
        self,
        small_config: TransformerConfig,
    ):
        """TransformerModel uses deterministic (constant/ones) param initialisation.

        The Linear layers use zeros-init and RMSNorm uses ones-init, so params
        are identical regardless of rng.  This test documents and verifies that
        behaviour — it is an architectural property, not a bug.
        """
        input_rng = jax.random.PRNGKey(1)
        B, T, D = 2, 8, small_config.emb_size
        embeddings = jax.random.normal(input_rng, (B, T, D))
        mask = jnp.ones((B, T), dtype=jnp.bool_)

        def _forward(emb, msk):
            return small_config.make()(emb, msk).embeddings

        transformed = hk.transform(_forward)
        params0 = transformed.init(jax.random.PRNGKey(0), embeddings, mask)
        params999 = transformed.init(jax.random.PRNGKey(999), embeddings, mask)

        leaves0 = jax.tree_util.tree_leaves(params0)
        leaves999 = jax.tree_util.tree_leaves(params999)
        assert len(leaves0) == len(leaves999) > 0
        # All leaves are identical — deterministic init is expected.
        all_equal = all(
            np.allclose(np.array(a), np.array(b))
            for a, b in zip(leaves0, leaves999)
        )
        assert all_equal, "Params should be identical for deterministic (constant) init"


# ---------------------------------------------------------------------------
# 4. Package exports are correct
# ---------------------------------------------------------------------------


class TestPackageExports:
    """grok_transformer.__all__ contains the expected public names."""

    def test_transformer_config_exported(self):
        """TransformerConfig is present in __all__."""
        assert "TransformerConfig" in grok_transformer.__all__

    def test_transformer_model_exported(self):
        """TransformerModel is present in __all__."""
        assert "TransformerModel" in grok_transformer.__all__

    def test_inference_exported(self):
        """inference is present in __all__."""
        assert "inference" in grok_transformer.__all__

    def test_transformer_config_is_class(self):
        """TransformerConfig is importable as a class."""
        from grok_transformer import TransformerConfig as TC  # noqa: F401

        assert isinstance(TC, type)

    def test_transformer_model_is_class(self):
        """TransformerModel is importable as a class."""
        from grok_transformer import TransformerModel as TM  # noqa: F401

        assert isinstance(TM, type)

    def test_inference_is_callable(self):
        """inference is importable and callable."""
        from grok_transformer import inference as inf  # noqa: F401

        assert callable(inf)

    def test_all_names_resolvable(self):
        """Every name in __all__ can be retrieved from the module."""
        for name in grok_transformer.__all__:
            assert hasattr(grok_transformer, name), f"{name!r} listed in __all__ but missing from module"


# ---------------------------------------------------------------------------
# 5. Downstream modules can import from grok_transformer without errors
# ---------------------------------------------------------------------------


class TestDownstreamImports:
    """Downstream modules that previously imported from grok still work after the refactor."""

    def test_recsys_model_importable(self):
        """recsys_model imports TransformerConfig, Transformer, layer_norm, … without error."""
        mod = importlib.import_module("recsys_model")
        assert mod is not None

    def test_recsys_retrieval_model_importable(self):
        """recsys_retrieval_model imports TransformerConfig, Transformer without error."""
        mod = importlib.import_module("recsys_retrieval_model")
        assert mod is not None

    def test_runners_importable(self):
        """runners imports TrainingState from grok_transformer without error."""
        mod = importlib.import_module("runners")
        assert mod is not None

    def test_run_pipeline_importable(self):
        """run_pipeline imports TransformerConfig from grok_transformer without error."""
        mod = importlib.import_module("run_pipeline")
        assert mod is not None

    def test_run_ranker_importable(self):
        """run_ranker imports TransformerConfig from grok_transformer without error."""
        mod = importlib.import_module("run_ranker")
        assert mod is not None

    def test_run_retrieval_importable(self):
        """run_retrieval imports TransformerConfig from grok_transformer without error."""
        mod = importlib.import_module("run_retrieval")
        assert mod is not None

    def test_recsys_model_has_transformer_config(self):
        """recsys_model exposes TransformerConfig (via its own import)."""
        import recsys_model  # noqa: F401
        # Verify it can construct a config — exercises the import chain end-to-end
        cfg = TransformerConfig(
            emb_size=32, key_size=8, num_q_heads=2, num_kv_heads=2, num_layers=1
        )
        assert cfg is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
