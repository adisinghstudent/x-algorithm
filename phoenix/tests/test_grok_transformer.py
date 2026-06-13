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

"""Pytest tests for phoenix/grok_transformer/.

Coverage:
    1. TransformerConfig can be instantiated with valid hyperparameters.
    2. TransformerModel (alias of grok.Transformer) loads and initialises
       correctly inside a Haiku transform.
    3. inference() produces output tensors of the expected shape.
    4. Package exports are correct: TransformerConfig, TransformerModel,
       inference are all importable from grok_transformer.
    5. Downstream modules that import from grok_transformer do not raise
       ImportError (tested via importlib with sys.path manipulation).
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import haiku as hk
import jax
import jax.numpy as jnp
import pytest

# ---------------------------------------------------------------------------
# Make sure phoenix/ is on the path so `import grok_transformer` works.
# (When pytest is run from the phoenix/ directory this is automatic, but we
# add it explicitly so the test is runnable from any CWD.)
# ---------------------------------------------------------------------------
PHOENIX_DIR = Path(__file__).parent
if str(PHOENIX_DIR) not in sys.path:
    sys.path.insert(0, str(PHOENIX_DIR))

from grok_transformer import TransformerConfig, TransformerModel, inference  # noqa: E402


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

EMB_SIZE = 32
KEY_SIZE = 16
NUM_HEADS = 2
NUM_LAYERS = 2
BATCH = 2
SEQ_LEN = 8


@pytest.fixture(scope="module")
def small_config() -> TransformerConfig:
    """A tiny TransformerConfig suitable for fast unit tests."""
    return TransformerConfig(
        emb_size=EMB_SIZE,
        key_size=KEY_SIZE,
        num_q_heads=NUM_HEADS,
        num_kv_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        widening_factor=2.0,
        attn_output_multiplier=0.5,
    )


@pytest.fixture(scope="module")
def dummy_embeddings() -> jax.Array:
    """Random float32 embeddings [BATCH, SEQ_LEN, EMB_SIZE]."""
    key = jax.random.PRNGKey(42)
    return jax.random.normal(key, (BATCH, SEQ_LEN, EMB_SIZE), dtype=jnp.float32)


@pytest.fixture(scope="module")
def dummy_mask() -> jax.Array:
    """All-valid boolean mask [BATCH, SEQ_LEN]."""
    return jnp.ones((BATCH, SEQ_LEN), dtype=jnp.bool_)


# ---------------------------------------------------------------------------
# 1. TransformerConfig instantiation
# ---------------------------------------------------------------------------


class TestTransformerConfig:
    def test_instantiation_with_required_fields(self):
        cfg = TransformerConfig(
            emb_size=64,
            key_size=32,
            num_q_heads=4,
            num_kv_heads=4,
            num_layers=3,
        )
        assert cfg.emb_size == 64
        assert cfg.key_size == 32
        assert cfg.num_q_heads == 4
        assert cfg.num_kv_heads == 4
        assert cfg.num_layers == 3

    def test_default_widening_factor(self):
        cfg = TransformerConfig(
            emb_size=64, key_size=32, num_q_heads=4, num_kv_heads=4, num_layers=2
        )
        assert cfg.widening_factor == 4.0

    def test_default_attn_output_multiplier(self):
        cfg = TransformerConfig(
            emb_size=64, key_size=32, num_q_heads=4, num_kv_heads=4, num_layers=2
        )
        assert cfg.attn_output_multiplier == 1.0

    def test_custom_hyperparameters(self):
        cfg = TransformerConfig(
            emb_size=128,
            key_size=64,
            num_q_heads=8,
            num_kv_heads=4,
            num_layers=6,
            widening_factor=3.0,
            attn_output_multiplier=0.125,
            name="my_model",
        )
        assert cfg.name == "my_model"
        assert cfg.widening_factor == 3.0
        assert cfg.attn_output_multiplier == 0.125

    def test_make_returns_transformer_model(self, small_config, dummy_embeddings, dummy_mask):
        """config.make() should return a TransformerModel instance.

        hk.Module subclasses must be instantiated inside an hk.transform, so
        we call make() within a transform context.
        """

        captured: list = []

        def _probe(emb, msk):
            model = small_config.make()
            captured.append(model)
            return model(emb, msk)

        transformed = hk.without_apply_rng(hk.transform(_probe))
        transformed.init(jax.random.PRNGKey(0), dummy_embeddings, dummy_mask)
        assert len(captured) == 1
        assert isinstance(captured[0], TransformerModel)


# ---------------------------------------------------------------------------
# 2. TransformerModel loads and initialises correctly
# ---------------------------------------------------------------------------


class TestTransformerModel:
    def test_is_haiku_module(self, small_config, dummy_embeddings, dummy_mask):
        """TransformerModel should be a Haiku Module subclass.

        hk.Module.__init__ requires an active transform context, so we check
        the class hierarchy rather than instantiating outside one.
        """
        assert issubclass(TransformerModel, hk.Module)

    def test_init_inside_haiku_transform(self, small_config, dummy_embeddings, dummy_mask):
        """Parameters can be initialised inside hk.transform without errors."""

        def _forward(emb, msk):
            model = small_config.make()
            return model(emb, msk)

        transformed = hk.without_apply_rng(hk.transform(_forward))
        rng = jax.random.PRNGKey(0)
        params = transformed.init(rng, dummy_embeddings, dummy_mask)
        assert params is not None
        assert len(params) > 0, "Expected non-empty parameter tree."

    def test_params_are_pytree(self, small_config, dummy_embeddings, dummy_mask):
        """Params returned by init should be a valid JAX pytree."""

        def _forward(emb, msk):
            return small_config.make()(emb, msk)

        transformed = hk.without_apply_rng(hk.transform(_forward))
        params = transformed.init(jax.random.PRNGKey(1), dummy_embeddings, dummy_mask)
        # jax.tree_util.tree_leaves should return a non-empty list of arrays.
        leaves = jax.tree_util.tree_leaves(params)
        assert len(leaves) > 0

    def test_forward_pass_runs(self, small_config, dummy_embeddings, dummy_mask):
        """Model __call__ should complete without raising exceptions."""

        def _forward(emb, msk):
            return small_config.make()(emb, msk)

        transformed = hk.without_apply_rng(hk.transform(_forward))
        params = transformed.init(jax.random.PRNGKey(2), dummy_embeddings, dummy_mask)
        output = transformed.apply(params, dummy_embeddings, dummy_mask)
        assert output is not None


# ---------------------------------------------------------------------------
# 3. inference() produces output tensors of expected shape
# ---------------------------------------------------------------------------


class TestInference:
    def test_output_shape(self, small_config, dummy_embeddings, dummy_mask):
        """inference() output embeddings should have shape [B, T, D]."""
        output, params = inference(small_config, dummy_embeddings, dummy_mask)
        expected_shape = (BATCH, SEQ_LEN, EMB_SIZE)
        assert output.embeddings.shape == expected_shape, (
            f"Expected {expected_shape}, got {output.embeddings.shape}"
        )

    def test_output_dtype(self, small_config, dummy_embeddings, dummy_mask):
        """inference() output should match the input dtype (float32)."""
        output, _ = inference(small_config, dummy_embeddings, dummy_mask)
        assert output.embeddings.dtype == jnp.float32

    def test_params_returned(self, small_config, dummy_embeddings, dummy_mask):
        """inference() should return a non-empty params dict."""
        _, params = inference(small_config, dummy_embeddings, dummy_mask)
        assert len(jax.tree_util.tree_leaves(params)) > 0

    def test_default_mask(self, small_config, dummy_embeddings):
        """inference() should work without an explicit mask (all-valid default)."""
        output, _ = inference(small_config, dummy_embeddings)
        assert output.embeddings.shape == (BATCH, SEQ_LEN, EMB_SIZE)

    def test_candidate_start_offset(self, small_config, dummy_embeddings, dummy_mask):
        """inference() should accept a candidate_start_offset without error."""
        output, _ = inference(
            small_config,
            dummy_embeddings,
            dummy_mask,
            candidate_start_offset=4,
        )
        assert output.embeddings.shape == (BATCH, SEQ_LEN, EMB_SIZE)

    def test_custom_rng(self, small_config, dummy_embeddings, dummy_mask):
        """inference() should accept an explicit PRNG key."""
        rng = jax.random.PRNGKey(99)
        output, _ = inference(small_config, dummy_embeddings, dummy_mask, rng=rng)
        assert output.embeddings.shape == (BATCH, SEQ_LEN, EMB_SIZE)

    def test_deterministic_with_same_rng(self, small_config, dummy_embeddings, dummy_mask):
        """Two calls with the same RNG and zero-init params should give identical results."""
        rng = jax.random.PRNGKey(7)
        out1, _ = inference(small_config, dummy_embeddings, dummy_mask, rng=rng)
        out2, _ = inference(small_config, dummy_embeddings, dummy_mask, rng=rng)
        assert jnp.allclose(out1.embeddings, out2.embeddings)


# ---------------------------------------------------------------------------
# 4. Package exports
# ---------------------------------------------------------------------------


class TestPackageExports:
    def test_transformer_config_exported(self):
        import grok_transformer as gt

        assert hasattr(gt, "TransformerConfig")
        assert gt.TransformerConfig is TransformerConfig

    def test_transformer_model_exported(self):
        import grok_transformer as gt

        assert hasattr(gt, "TransformerModel")
        assert gt.TransformerModel is TransformerModel

    def test_inference_exported(self):
        import grok_transformer as gt

        assert hasattr(gt, "inference")
        assert callable(gt.inference)

    def test_all_contains_expected_names(self):
        import grok_transformer as gt

        assert "TransformerConfig" in gt.__all__
        assert "TransformerModel" in gt.__all__
        assert "inference" in gt.__all__

    def test_no_unexpected_public_names(self):
        """__all__ should contain exactly the three expected names."""
        import grok_transformer as gt

        assert set(gt.__all__) == {"TransformerConfig", "TransformerModel", "inference"}

    def test_transformer_model_is_alias_of_transformer(self):
        """TransformerModel must be the same class as grok.Transformer."""
        from grok import Transformer
        from grok_transformer import TransformerModel as TM

        assert TM is Transformer


# ---------------------------------------------------------------------------
# 5. Downstream import checks
# ---------------------------------------------------------------------------


class TestDownstreamImports:
    """Verify that downstream modules can import from grok_transformer.

    Modules with heavy runtime dependencies (haiku wrappers, Kafka clients,
    etc.) are tested by inserting lightweight stubs for their optional deps
    before importing.  This exercises the top-level import path without
    requiring a full service environment.
    """

    def _stub_modules(self, *names: str) -> None:
        """Insert MagicMock stubs into sys.modules for the given module names."""
        for name in names:
            if name not in sys.modules:
                sys.modules[name] = MagicMock()

    def test_recsys_model_imports_grok_transformer(self):
        """phoenix/recsys_model.py currently imports from `grok`.

        After the refactor, it should also be importable when grok_transformer
        is on sys.path (which it is, since both live in phoenix/).  We verify
        that importing recsys_model does not raise ImportError.
        """
        # recsys_model already on sys.path via PHOENIX_DIR
        import recsys_model  # noqa: F401

        assert recsys_model is not None

    def test_run_pipeline_imports_transformer_config(self):
        """run_pipeline.py imports TransformerConfig from `grok`.

        Verify the module is importable (argparse is its only non-ML dep that
        might cause issues; haiku/jax/numpy are already imported).
        """
        import run_pipeline  # noqa: F401

        assert run_pipeline is not None

    def test_grox_tasks_can_import_grok_transformer(self):
        """A synthetic grox task that imports grok_transformer should succeed.

        grox/tasks/ have heavy service dependencies that aren't available here,
        so we construct a minimal in-memory module that performs the same
        top-level import statement and assert it resolves correctly.
        """
        code = (
            "from grok_transformer import TransformerConfig, TransformerModel, inference\n"
            "assert TransformerConfig is not None\n"
            "assert TransformerModel is not None\n"
            "assert callable(inference)\n"
        )
        # Execute in a fresh namespace to simulate a module-level import.
        namespace: dict = {}
        exec(compile(code, "<grox_task_stub>", "exec"), namespace)  # noqa: S102

    def test_grok_transformer_importable_from_fresh_context(self):
        """Re-importing grok_transformer from importlib should work."""
        # Remove cached module to force a fresh import.
        for key in list(sys.modules.keys()):
            if key.startswith("grok_transformer"):
                del sys.modules[key]

        mod = importlib.import_module("grok_transformer")
        assert hasattr(mod, "TransformerConfig")
        assert hasattr(mod, "TransformerModel")
        assert hasattr(mod, "inference")
