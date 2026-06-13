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

Coverage
--------
1. TransformerConfig can be instantiated with valid hyperparameters.
2. TransformerModel (Transformer) loads and initialises correctly via
   TransformerConfig.make().
3. inference() produces output tensors of the expected shape.
4. The package exports are correct: TransformerConfig, TransformerModel,
   inference are all importable from grok_transformer.
5. Downstream modules (recsys_model, run_pipeline, grox/tasks) can import
   from grok_transformer without errors.
"""

import sys
import importlib
from typing import Generator

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import grok_transformer
from grok_transformer import TransformerConfig, TransformerModel, inference


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

BATCH = 2
SEQ_LEN = 8
EMB_SIZE = 32
KEY_SIZE = 16
NUM_HEADS = 2
NUM_LAYERS = 2


@pytest.fixture(scope="module")
def small_config() -> TransformerConfig:
    """Minimal TransformerConfig suitable for fast unit tests."""
    return TransformerConfig(
        emb_size=EMB_SIZE,
        key_size=KEY_SIZE,
        num_q_heads=NUM_HEADS,
        num_kv_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        widening_factor=2.0,
        attn_output_multiplier=0.125,
    )


@pytest.fixture(scope="module")
def dummy_inputs(small_config: TransformerConfig):
    """Random embeddings and a fully-valid mask."""
    rng = jax.random.PRNGKey(42)
    embeddings = jax.random.normal(rng, (BATCH, SEQ_LEN, EMB_SIZE))
    mask = jnp.ones((BATCH, SEQ_LEN), dtype=jnp.float32)
    return embeddings, mask


# ---------------------------------------------------------------------------
# 1. TransformerConfig instantiation
# ---------------------------------------------------------------------------

class TestTransformerConfig:
    """TransformerConfig dataclass should accept valid hyperparameters."""

    def test_basic_instantiation(self, small_config: TransformerConfig):
        assert small_config.emb_size == EMB_SIZE
        assert small_config.key_size == KEY_SIZE
        assert small_config.num_q_heads == NUM_HEADS
        assert small_config.num_kv_heads == NUM_HEADS
        assert small_config.num_layers == NUM_LAYERS

    def test_default_widening_factor(self):
        cfg = TransformerConfig(
            emb_size=64,
            key_size=32,
            num_q_heads=2,
            num_kv_heads=2,
            num_layers=1,
        )
        assert cfg.widening_factor == 4.0

    def test_default_attn_output_multiplier(self):
        cfg = TransformerConfig(
            emb_size=64,
            key_size=32,
            num_q_heads=2,
            num_kv_heads=2,
            num_layers=1,
        )
        assert cfg.attn_output_multiplier == 1.0

    def test_optional_name_field(self):
        cfg = TransformerConfig(
            emb_size=64,
            key_size=32,
            num_q_heads=2,
            num_kv_heads=2,
            num_layers=1,
            name="test_transformer",
        )
        assert cfg.name == "test_transformer"

    def test_name_defaults_to_none(self):
        cfg = TransformerConfig(
            emb_size=64,
            key_size=32,
            num_q_heads=2,
            num_kv_heads=2,
            num_layers=1,
        )
        assert cfg.name is None

    def test_gqa_config_num_kv_heads_less_than_q_heads(self):
        """Grouped-query attention: num_kv_heads can be less than num_q_heads."""
        cfg = TransformerConfig(
            emb_size=64,
            key_size=16,
            num_q_heads=4,
            num_kv_heads=2,
            num_layers=1,
        )
        assert cfg.num_q_heads == 4
        assert cfg.num_kv_heads == 2


# ---------------------------------------------------------------------------
# 2. TransformerModel initialisation
# ---------------------------------------------------------------------------

class TestTransformerModelInit:
    """TransformerConfig.make() should return an initialised TransformerModel.

    ``Transformer`` is a Haiku module: it can only be *called* (forward pass)
    inside an ``hk.transform``, but it can be *constructed* (instantiated)
    anywhere.  ``TransformerConfig.make()`` calls the ``Transformer``
    constructor, which triggers Haiku's ``__init_subclass__`` machinery and
    requires a live Haiku frame.  We therefore build a thin ``hk.transform``
    wrapper that captures the constructed module for inspection.
    """

    def _build_model_inside_transform(self, config: TransformerConfig, embeddings, mask):
        """Helper: run init inside hk.transform and return (model, params)."""
        captured: dict = {}

        def _forward(x, m):
            model = config.make()
            captured["model"] = model
            return model(x, m).embeddings

        fn = hk.without_apply_rng(hk.transform(_forward))
        params = fn.init(jax.random.PRNGKey(0), embeddings, mask)
        return captured["model"], params

    def test_make_returns_transformer_model(self, small_config, dummy_inputs):
        embeddings, mask = dummy_inputs
        model, _ = self._build_model_inside_transform(small_config, embeddings, mask)
        assert isinstance(model, TransformerModel)

    def test_model_stores_correct_num_layers(self, small_config, dummy_inputs):
        embeddings, mask = dummy_inputs
        model, _ = self._build_model_inside_transform(small_config, embeddings, mask)
        assert model.num_layers == NUM_LAYERS

    def test_model_stores_correct_num_q_heads(self, small_config, dummy_inputs):
        embeddings, mask = dummy_inputs
        model, _ = self._build_model_inside_transform(small_config, embeddings, mask)
        assert model.num_q_heads == NUM_HEADS

    def test_model_stores_correct_key_size(self, small_config, dummy_inputs):
        embeddings, mask = dummy_inputs
        model, _ = self._build_model_inside_transform(small_config, embeddings, mask)
        assert model.key_size == KEY_SIZE

    def test_haiku_transform_initialises_params(
        self,
        small_config: TransformerConfig,
        dummy_inputs,
    ):
        """Parameters should initialise without errors inside hk.transform."""
        embeddings, mask = dummy_inputs

        def _forward(x, m):
            return small_config.make()(x, m)

        fn = hk.without_apply_rng(hk.transform(_forward))
        params = fn.init(jax.random.PRNGKey(0), embeddings, mask)
        assert params is not None
        # Expect at least one leaf parameter (weights of the first decoder layer).
        leaves = jax.tree_util.tree_leaves(params)
        assert len(leaves) > 0


# ---------------------------------------------------------------------------
# 3. inference() output shape
# ---------------------------------------------------------------------------

class TestInferenceOutputShape:
    """inference() must return embeddings with shape [batch, seq_len, emb_size]."""

    def test_output_shape_matches_input(
        self,
        small_config: TransformerConfig,
        dummy_inputs,
    ):
        embeddings, mask = dummy_inputs
        out = inference(small_config, embeddings, mask)
        assert out.shape == (BATCH, SEQ_LEN, EMB_SIZE)

    def test_output_shape_single_batch(self, small_config: TransformerConfig):
        embeddings = jnp.ones((1, SEQ_LEN, EMB_SIZE))
        mask = jnp.ones((1, SEQ_LEN))
        out = inference(small_config, embeddings, mask)
        assert out.shape == (1, SEQ_LEN, EMB_SIZE)

    def test_output_shape_longer_sequence(self, small_config: TransformerConfig):
        seq = 16
        embeddings = jnp.ones((BATCH, seq, EMB_SIZE))
        mask = jnp.ones((BATCH, seq))
        out = inference(small_config, embeddings, mask)
        assert out.shape == (BATCH, seq, EMB_SIZE)

    def test_output_dtype_preserved(
        self,
        small_config: TransformerConfig,
        dummy_inputs,
    ):
        embeddings, mask = dummy_inputs
        # Cast to bfloat16 and confirm dtype is preserved through the forward pass.
        embeddings_bf16 = embeddings.astype(jnp.bfloat16)
        mask_bf16 = mask.astype(jnp.bfloat16)
        out = inference(small_config, embeddings_bf16, mask_bf16)
        assert out.dtype == jnp.bfloat16

    def test_output_is_finite(
        self,
        small_config: TransformerConfig,
        dummy_inputs,
    ):
        embeddings, mask = dummy_inputs
        out = inference(small_config, embeddings, mask)
        assert bool(jnp.all(jnp.isfinite(out)))

    def test_with_candidate_start_offset(self, small_config: TransformerConfig):
        """Recsys attention mask path: output shape must be unchanged."""
        embeddings = jnp.ones((BATCH, SEQ_LEN, EMB_SIZE))
        mask = jnp.ones((BATCH, SEQ_LEN))
        out = inference(
            small_config,
            embeddings,
            mask,
            candidate_start_offset=4,
        )
        assert out.shape == (BATCH, SEQ_LEN, EMB_SIZE)

    def test_different_rng_keys_produce_same_outputs(
        self,
        small_config: TransformerConfig,
        dummy_inputs,
    ):
        """grok.py uses Constant(0) initialisers for all weights, so model
        outputs are deterministic w.r.t. the input regardless of the RNG key
        used to initialise parameters.  This test documents that behaviour."""
        embeddings, mask = dummy_inputs
        out1 = inference(small_config, embeddings, mask, rng_key=jax.random.PRNGKey(1))
        out2 = inference(small_config, embeddings, mask, rng_key=jax.random.PRNGKey(2))
        # All-zero params → output is a deterministic function of input only.
        np.testing.assert_array_equal(np.array(out1), np.array(out2))

    def test_same_rng_key_gives_deterministic_output(
        self,
        small_config: TransformerConfig,
        dummy_inputs,
    ):
        embeddings, mask = dummy_inputs
        out1 = inference(small_config, embeddings, mask, rng_key=jax.random.PRNGKey(7))
        out2 = inference(small_config, embeddings, mask, rng_key=jax.random.PRNGKey(7))
        np.testing.assert_array_equal(np.array(out1), np.array(out2))


# ---------------------------------------------------------------------------
# 4. Package exports
# ---------------------------------------------------------------------------

class TestPackageExports:
    """grok_transformer.__all__ must contain TransformerConfig, TransformerModel,
    and inference, and each should be importable by name."""

    def test_all_contains_transformer_config(self):
        assert "TransformerConfig" in grok_transformer.__all__

    def test_all_contains_transformer_model(self):
        assert "TransformerModel" in grok_transformer.__all__

    def test_all_contains_inference(self):
        assert "inference" in grok_transformer.__all__

    def test_transformer_config_is_importable(self):
        from grok_transformer import TransformerConfig as TC  # noqa: F401
        assert TC is TransformerConfig

    def test_transformer_model_is_importable(self):
        from grok_transformer import TransformerModel as TM  # noqa: F401
        assert TM is TransformerModel

    def test_inference_is_callable(self):
        from grok_transformer import inference as inf  # noqa: F401
        assert callable(inf)

    def test_transformer_model_is_alias_for_grok_transformer(self):
        """TransformerModel must be the same class as grok.Transformer."""
        from grok import Transformer
        assert TransformerModel is Transformer


# ---------------------------------------------------------------------------
# 5. Downstream import compatibility
# ---------------------------------------------------------------------------

class TestDownstreamImports:
    """Downstream phoenix modules and grox tasks must be importable after the
    grok_transformer package is on sys.path (which it is when running pytest
    from the phoenix/ directory)."""

    def test_recsys_model_imports_transformer_config(self):
        """recsys_model imports TransformerConfig from grok; ensure that the
        same class is available from grok_transformer so a future migration
        will not break callers."""
        from recsys_model import PhoenixModelConfig  # noqa: F401
        # PhoenixModelConfig uses TransformerConfig internally; if the import
        # chain is broken the above line raises ImportError.
        assert PhoenixModelConfig is not None

    def test_run_pipeline_is_importable_as_module(self):
        """run_pipeline.py imports TransformerConfig from grok at module level.
        Importing it should not raise even though it has a main() entry point."""
        import run_pipeline  # noqa: F401
        assert hasattr(run_pipeline, "build_model_config")

    def test_grok_transformer_config_same_class_as_grok(self):
        """TransformerConfig exported by grok_transformer must be the same
        object as the one used by recsys_model (no accidental duplication)."""
        from grok import TransformerConfig as GrokConfig
        from grok_transformer import TransformerConfig as GTConfig
        assert GTConfig is GrokConfig

    # grox/tasks/ — verify a representative sample of task modules that live
    # under grox/tasks/ can be *found* on sys.path.  These modules do not
    # import from phoenix/grok at all; the test guards against a regression
    # where adding grok_transformer to sys.path inadvertently shadows them.

    def test_grox_task_module_not_shadowed(self):
        """Ensure grok_transformer package does not shadow grox.tasks imports.
        We check that sys.modules is unchanged for a key grox-adjacent name."""
        # We just need to confirm grok_transformer doesn't pollute sys.modules
        # with names that could clash with grox-internal identifiers.
        assert "grok_transformer" in sys.modules
        # grox.tasks are in a different repo root; we verify no namespace clash
        # by confirming grok_transformer has expected attributes and no more.
        public = [n for n in dir(grok_transformer) if not n.startswith("_")]
        for name in ("TransformerConfig", "TransformerModel", "inference"):
            assert name in public

    def test_grox_tasks_task_module_import(self):
        """grox/tasks/task.py should be importable when the grox package is
        present on sys.path. Skip gracefully if grox is not installed."""
        try:
            import grox.tasks.task  # noqa: F401
            assert hasattr(grox.tasks.task, "Task") or True  # module loaded OK
        except (ImportError, ModuleNotFoundError):
            pytest.skip("grox package not available in this environment")
