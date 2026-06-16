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

"""Tests for phoenix/grok_transformer/ package.

Coverage:
  (1) TransformerConfig can be instantiated with valid hyper-parameters.
  (2) TransformerModel loads and initialises correctly.
  (3) inference() produces output tensors of the expected shape.
  (4) The package exports are correct (TransformerConfig, TransformerModel, inference).
  (5) Downstream modules (recsys_model, run_pipeline) can import from grok_transformer.
"""

import importlib
import sys

import jax
import jax.numpy as jnp
import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_config():
    """A minimal TransformerConfig suitable for fast CPU tests."""
    from grok_transformer import TransformerConfig

    return TransformerConfig(
        emb_size=64,
        key_size=16,
        num_q_heads=4,
        num_kv_heads=2,
        num_layers=2,
        widening_factor=2.0,
        attn_output_multiplier=0.125,
        name="test_transformer",
    )


@pytest.fixture(scope="module")
def rng():
    return jax.random.PRNGKey(42)


@pytest.fixture(scope="module")
def sample_inputs(small_config):
    """Return (embeddings, mask) tensors for the small config."""
    B, T = 2, 8
    D = small_config.emb_size
    embeddings = jnp.zeros((B, T, D), dtype=jnp.float32)
    mask = jnp.ones((B, T), dtype=jnp.bool_)
    return embeddings, mask


@pytest.fixture(scope="module")
def initialized_model_and_params(small_config, rng, sample_inputs):
    """Return (TransformerModel instance, params) for the small config."""
    from grok_transformer import TransformerModel

    embeddings, mask = sample_inputs
    model = TransformerModel(config=small_config)
    params = model.init(rng, embeddings, mask)
    return model, params


# ---------------------------------------------------------------------------
# (1) TransformerConfig instantiation
# ---------------------------------------------------------------------------


class TestTransformerConfig:
    def test_basic_instantiation(self, small_config):
        """TransformerConfig can be created with valid hyper-parameters."""
        from grok_transformer import TransformerConfig

        cfg = small_config
        assert isinstance(cfg, TransformerConfig)

    def test_required_fields_present(self, small_config):
        assert small_config.emb_size == 64
        assert small_config.key_size == 16
        assert small_config.num_q_heads == 4
        assert small_config.num_kv_heads == 2
        assert small_config.num_layers == 2

    def test_optional_defaults(self):
        """Default values for optional fields are correct."""
        from grok_transformer import TransformerConfig

        cfg = TransformerConfig(
            emb_size=32,
            key_size=8,
            num_q_heads=2,
            num_kv_heads=2,
            num_layers=1,
        )
        assert cfg.widening_factor == 4.0
        assert cfg.attn_output_multiplier == 1.0
        assert cfg.name is None

    def test_make_returns_transformer(self, small_config):
        """TransformerConfig.make() builds a Transformer inside an hk.transform."""
        import haiku as hk
        from grok import Transformer

        # make() instantiates a haiku Module; must be called inside hk.transform
        B, T, D = 1, 4, small_config.emb_size
        embeddings = jnp.zeros((B, T, D), dtype=jnp.float32)
        mask = jnp.ones((B, T), dtype=jnp.bool_)

        captured = {}

        def _forward(emb, msk):
            t = small_config.make()
            captured["transformer"] = t
            return t(emb, msk)

        hk.without_apply_rng(hk.transform(_forward)).init(
            jax.random.PRNGKey(0), embeddings, mask
        )
        assert isinstance(captured["transformer"], Transformer)

    def test_make_propagates_fields(self, small_config):
        """Fields are correctly forwarded to the Transformer via make()."""
        import haiku as hk

        B, T, D = 1, 4, small_config.emb_size
        embeddings = jnp.zeros((B, T, D), dtype=jnp.float32)
        mask = jnp.ones((B, T), dtype=jnp.bool_)

        captured = {}

        def _forward(emb, msk):
            t = small_config.make()
            captured["transformer"] = t
            return t(emb, msk)

        hk.without_apply_rng(hk.transform(_forward)).init(
            jax.random.PRNGKey(0), embeddings, mask
        )
        transformer = captured["transformer"]
        assert transformer.num_q_heads == small_config.num_q_heads
        assert transformer.num_kv_heads == small_config.num_kv_heads
        assert transformer.num_layers == small_config.num_layers
        assert transformer.key_size == small_config.key_size

    def test_various_valid_configs(self):
        """Multiple valid configurations can be instantiated without error."""
        from grok_transformer import TransformerConfig

        configs = [
            dict(emb_size=32, key_size=8, num_q_heads=2, num_kv_heads=2, num_layers=1),
            dict(emb_size=128, key_size=32, num_q_heads=4, num_kv_heads=4, num_layers=4),
            dict(emb_size=256, key_size=64, num_q_heads=8, num_kv_heads=4, num_layers=2,
                 widening_factor=2.0, attn_output_multiplier=0.125),
        ]
        for kwargs in configs:
            cfg = TransformerConfig(**kwargs)
            assert cfg.emb_size == kwargs["emb_size"]


# ---------------------------------------------------------------------------
# (2) TransformerModel initialisation
# ---------------------------------------------------------------------------


class TestTransformerModelInit:
    def test_model_creation(self, small_config):
        """TransformerModel can be instantiated from a config."""
        from grok_transformer import TransformerModel

        model = TransformerModel(config=small_config)
        assert model.config is small_config

    def test_init_returns_params(self, initialized_model_and_params):
        """init() returns a non-empty haiku parameter dict."""
        _, params = initialized_model_and_params
        assert params is not None
        assert len(params) > 0

    def test_params_is_nested_dict(self, initialized_model_and_params):
        """Haiku params are structured as a nested dict of arrays."""
        _, params = initialized_model_and_params
        # Top-level keys are module names (strings)
        assert all(isinstance(k, str) for k in params.keys())

    def test_init_reproducible_with_same_rng(self, small_config, sample_inputs):
        """Two init calls with the same RNG produce identical params."""
        from grok_transformer import TransformerModel

        model = TransformerModel(config=small_config)
        embeddings, mask = sample_inputs
        rng0 = jax.random.PRNGKey(0)
        p1 = model.init(rng0, embeddings, mask)
        p2 = model.init(rng0, embeddings, mask)
        # Compare a leaf array
        leaf1 = jax.tree_util.tree_leaves(p1)[0]
        leaf2 = jax.tree_util.tree_leaves(p2)[0]
        assert jnp.allclose(leaf1, leaf2)

    def test_forward_pass_succeeds(self, initialized_model_and_params, sample_inputs):
        """A forward pass with initialised params runs without error."""
        model, params = initialized_model_and_params
        embeddings, mask = sample_inputs
        output = model(params, embeddings, mask)
        assert output is not None


# ---------------------------------------------------------------------------
# (3) inference() shape tests
# ---------------------------------------------------------------------------


class TestInferenceOutputShape:
    def test_output_shape_matches_input(self, small_config, sample_inputs):
        """inference() returns an array with the same shape as the input embeddings."""
        from grok_transformer import inference

        embeddings, mask = sample_inputs
        out = inference(small_config, embeddings, mask)
        assert out.shape == embeddings.shape

    def test_output_shape_batch_1(self, small_config):
        """Works with batch size 1."""
        from grok_transformer import inference

        B, T, D = 1, 6, small_config.emb_size
        embeddings = jnp.zeros((B, T, D), dtype=jnp.float32)
        out = inference(small_config, embeddings)
        assert out.shape == (B, T, D)

    def test_output_shape_batch_4(self, small_config):
        """Works with batch size 4."""
        from grok_transformer import inference

        B, T, D = 4, 10, small_config.emb_size
        embeddings = jnp.zeros((B, T, D), dtype=jnp.float32)
        out = inference(small_config, embeddings)
        assert out.shape == (B, T, D)

    def test_output_is_jax_array(self, small_config, sample_inputs):
        """inference() returns a jax.Array."""
        from grok_transformer import inference

        embeddings, mask = sample_inputs
        out = inference(small_config, embeddings, mask)
        assert isinstance(out, jax.Array)

    def test_output_dtype_float32(self, small_config, sample_inputs):
        """Output dtype matches input dtype (float32)."""
        from grok_transformer import inference

        embeddings, mask = sample_inputs
        out = inference(small_config, embeddings, mask)
        assert out.dtype == jnp.float32

    def test_with_explicit_rng(self, small_config, sample_inputs):
        """inference() accepts an explicit RNG key."""
        from grok_transformer import inference

        embeddings, mask = sample_inputs
        out = inference(small_config, embeddings, mask, rng=jax.random.PRNGKey(7))
        assert out.shape == embeddings.shape

    def test_with_candidate_start_offset(self, small_config):
        """inference() works when candidate_start_offset is set."""
        from grok_transformer import inference

        B, T, D = 1, 8, small_config.emb_size
        embeddings = jnp.zeros((B, T, D), dtype=jnp.float32)
        out = inference(small_config, embeddings, candidate_start_offset=4)
        assert out.shape == (B, T, D)

    def test_inference_without_explicit_mask(self, small_config):
        """When mask is omitted, inference() creates an all-ones mask internally."""
        from grok_transformer import inference

        B, T, D = 1, 5, small_config.emb_size
        embeddings = jnp.zeros((B, T, D), dtype=jnp.float32)
        # Should not raise
        out = inference(small_config, embeddings)
        assert out.shape == (B, T, D)

    def test_model_call_output_shape(self, initialized_model_and_params, sample_inputs):
        """TransformerModel.__call__ output embeddings match input shape."""
        model, params = initialized_model_and_params
        embeddings, mask = sample_inputs
        output = model(params, embeddings, mask)
        assert output.embeddings.shape == embeddings.shape


# ---------------------------------------------------------------------------
# (4) Package export correctness
# ---------------------------------------------------------------------------


class TestPackageExports:
    def test_all_three_names_exported(self):
        """TransformerConfig, TransformerModel, inference are all exported."""
        import grok_transformer

        assert hasattr(grok_transformer, "TransformerConfig")
        assert hasattr(grok_transformer, "TransformerModel")
        assert hasattr(grok_transformer, "inference")

    def test_dunder_all_contains_public_api(self):
        """__all__ lists exactly the three public names."""
        import grok_transformer

        assert set(grok_transformer.__all__) == {"TransformerConfig", "TransformerModel", "inference"}

    def test_transformer_config_is_correct_class(self):
        """The exported TransformerConfig is the same class as in grok.py."""
        from grok import TransformerConfig as GrokTC
        from grok_transformer import TransformerConfig as GTCT

        assert GTCT is GrokTC

    def test_transformer_model_is_class(self):
        """TransformerModel export is a class."""
        from grok_transformer import TransformerModel

        assert isinstance(TransformerModel, type)

    def test_inference_is_callable(self):
        """inference export is a callable."""
        from grok_transformer import inference

        assert callable(inference)

    def test_sub_modules_not_required(self):
        """Consumers need only import from grok_transformer, not from sub-modules."""
        # Reimport top-level to check it resolves correctly without knowing internals
        mod = importlib.import_module("grok_transformer")
        for name in ("TransformerConfig", "TransformerModel", "inference"):
            assert getattr(mod, name) is not None


# ---------------------------------------------------------------------------
# (5) Downstream module import checks
# ---------------------------------------------------------------------------


class TestDownstreamImports:
    def test_recsys_model_imports_transformer_config_from_grok_transformer(self):
        """recsys_model.py imports TransformerConfig via grok_transformer."""
        # Force a fresh import to exercise the import path in recsys_model.py
        if "recsys_model" in sys.modules:
            del sys.modules["recsys_model"]
        import recsys_model  # noqa: F401

        # TransformerConfig used in recsys_model should be from grok_transformer
        from grok_transformer import TransformerConfig
        from grok import TransformerConfig as GrokTC

        # Both point to the same class (grok_transformer re-exports from grok)
        assert TransformerConfig is GrokTC

    def test_recsys_model_phoenix_model_config_usable(self):
        """PhoenixModelConfig still accepts TransformerConfig after the refactor."""
        from grok_transformer import TransformerConfig
        from recsys_model import PhoenixModelConfig

        tc = TransformerConfig(
            emb_size=64,
            key_size=16,
            num_q_heads=4,
            num_kv_heads=4,
            num_layers=2,
        )
        cfg = PhoenixModelConfig(
            model=tc,
            emb_size=64,
            num_actions=14,
        )
        assert cfg.model is tc

    def test_run_pipeline_can_be_imported(self):
        """run_pipeline.py can be imported (its TransformerConfig import resolves)."""
        # run_pipeline imports TransformerConfig from grok_transformer at module level;
        # it also has a main() guard so importing it doesn't execute the pipeline.
        if "run_pipeline" in sys.modules:
            del sys.modules["run_pipeline"]
        import run_pipeline  # noqa: F401

        # Check that TransformerConfig is accessible through the module's namespace
        assert hasattr(run_pipeline, "TransformerConfig")

    def test_grox_tasks_task_importable(self):
        """grox/tasks/task.py can be parsed (no grok_transformer dependency needed).

        grox/tasks/ uses 'grok_sampler' (a separate service), not grok_transformer.
        This test just verifies the module *source* is importable for static-analysis
        purposes by checking it exists and is a valid Python file.
        """
        import ast
        import os

        task_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "grox",
            "tasks",
            "task.py",
        )
        task_path = os.path.normpath(task_path)
        assert os.path.isfile(task_path), f"task.py not found at {task_path}"
        with open(task_path) as f:
            source = f.read()
        # Ensure it parses as valid Python
        tree = ast.parse(source)
        assert tree is not None

    def test_grox_tasks_files_do_not_need_grok_transformer(self):
        """grox/tasks/ files don't import grok_transformer (they use grok_sampler).

        This asserts the architectural boundary: the recsys transformer lives in
        phoenix/ and grox/tasks/ depends on a separate LLM inference service.
        """
        import ast
        import os

        tasks_dir = os.path.join(
            os.path.dirname(__file__), "..", "grox", "tasks"
        )
        tasks_dir = os.path.normpath(tasks_dir)
        py_files = [
            f for f in os.listdir(tasks_dir) if f.endswith(".py")
        ]
        assert len(py_files) > 0, "No .py files found in grox/tasks/"

        for fname in py_files:
            fpath = os.path.join(tasks_dir, fname)
            with open(fpath) as fh:
                source = fh.read()
            # Static check: none of these files should reference grok_transformer
            assert "grok_transformer" not in source, (
                f"{fname} unexpectedly imports grok_transformer"
            )


# ---------------------------------------------------------------------------
# Entry point for direct execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
