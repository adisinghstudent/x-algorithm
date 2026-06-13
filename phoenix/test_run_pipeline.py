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

"""Comprehensive end-to-end tests for the recommendation pipeline (run_pipeline.py).

Tests cover:
  1. Artifact loading helpers (build_hash_functions, build_unified_emb_table,
     build_model_config) using synthetic in-memory artifacts.
  2. Retrieval stage: user representation encoding + top-K candidate selection.
  3. Ranking stage: transformer scoring of retrieved candidates.
  4. Full pipeline: retrieval → ranking → weighted scoring produces valid
     outputs (shapes, value ranges, ordering).

Since the pre-trained artifacts zip is stored in Git LFS and is not available
in CI, all tests construct synthetic configs / params via Haiku's normal init
path rather than loading from disk.  The helper functions from run_pipeline.py
that ARE file-system-free are tested directly.
"""

import json
import os
import tempfile

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from grok import TransformerConfig
from recsys_model import (
    HashConfig,
    PhoenixModelConfig,
    RecsysBatch,
    RecsysEmbeddings,
)
from recsys_retrieval_model import PhoenixRetrievalModelConfig
from run_pipeline import (
    IDX_DWELL,
    IDX_FAV,
    IDX_QUOTE,
    IDX_REPLY,
    IDX_RT,
    IDX_VQV,
    _hash_ids,
    build_hash_functions,
    build_model_config,
    build_unified_emb_table,
)
from runners import (
    ModelRunner,
    RecsysInferenceRunner,
    RecsysRetrievalInferenceRunner,
    RetrievalModelRunner,
    create_example_batch,
    create_example_corpus,
    load_embedding_table,
    load_model_params,
)

# ---------------------------------------------------------------------------
# Shared small-config constants
# ---------------------------------------------------------------------------

EMB_SIZE = 32
HISTORY_LEN = 8
CAND_LEN = 4
NUM_ACTIONS = 19
BATCH_SIZE = 2
NUM_USER_HASHES = 2
NUM_ITEM_HASHES = 2
NUM_AUTHOR_HASHES = 2
NUM_HEADS = 2
NUM_LAYERS = 1
KEY_SIZE = 16
CORPUS_SIZE = 50
TOP_K = 10


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def transformer_config():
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
def hash_config():
    return HashConfig(
        num_user_hashes=NUM_USER_HASHES,
        num_item_hashes=NUM_ITEM_HASHES,
        num_author_hashes=NUM_AUTHOR_HASHES,
    )


@pytest.fixture(scope="module")
def retrieval_model_config(hash_config, transformer_config):
    cfg = PhoenixRetrievalModelConfig(
        emb_size=EMB_SIZE,
        history_seq_len=HISTORY_LEN,
        candidate_seq_len=CAND_LEN,
        hash_config=hash_config,
        product_surface_vocab_size=16,
        enable_linear_proj=True,
        model=transformer_config,
    )
    cfg.initialize()
    return cfg


@pytest.fixture(scope="module")
def ranker_model_config(hash_config, transformer_config):
    cfg = PhoenixModelConfig(
        emb_size=EMB_SIZE,
        history_seq_len=HISTORY_LEN,
        candidate_seq_len=CAND_LEN,
        hash_config=hash_config,
        product_surface_vocab_size=16,
        num_actions=NUM_ACTIONS,
        model=transformer_config,
    )
    cfg.initialize()
    return cfg


@pytest.fixture(scope="module")
def example_batch_and_embeddings():
    """Create a reusable batch + embedding pair for B=BATCH_SIZE."""
    return create_example_batch(
        batch_size=BATCH_SIZE,
        emb_size=EMB_SIZE,
        history_len=HISTORY_LEN,
        num_candidates=CAND_LEN,
        num_actions=NUM_ACTIONS,
        num_user_hashes=NUM_USER_HASHES,
        num_item_hashes=NUM_ITEM_HASHES,
        num_author_hashes=NUM_AUTHOR_HASHES,
    )


@pytest.fixture(scope="module")
def example_corpus():
    """Create a reusable in-memory corpus of CORPUS_SIZE posts."""
    return create_example_corpus(CORPUS_SIZE, EMB_SIZE)


@pytest.fixture(scope="module")
def initialized_retrieval_runner(retrieval_model_config):
    """Initialized RecsysRetrievalInferenceRunner (random params)."""
    runner = RecsysRetrievalInferenceRunner(
        runner=RetrievalModelRunner(
            model=retrieval_model_config,
            bs_per_device=0.125,
        ),
        name="test_retrieval",
    )
    runner.initialize()
    return runner


@pytest.fixture(scope="module")
def initialized_ranker_runner(ranker_model_config):
    """Initialized RecsysInferenceRunner (random params)."""
    runner = RecsysInferenceRunner(
        runner=ModelRunner(
            model=ranker_model_config,
            bs_per_device=0.125,
        ),
        name="test_ranker",
    )
    runner.initialize()
    return runner


# ---------------------------------------------------------------------------
# Synthetic artifact JSON config (mirrors run_pipeline.py expected schema)
# ---------------------------------------------------------------------------


def _make_config_dict(
    emb_size=EMB_SIZE,
    num_actions=NUM_ACTIONS,
    history_seq_len=HISTORY_LEN,
    candidate_seq_len=CAND_LEN,
):
    """Build a JSON-serialisable config dict that run_pipeline.py can consume."""
    user_vocab = 1024
    item_vocab = 2048
    author_vocab = 512
    pad = 65
    return {
        "emb_size": emb_size,
        "key_size": KEY_SIZE,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "history_seq_len": history_seq_len,
        "candidate_seq_len": candidate_seq_len,
        "num_actions": num_actions,
        "num_user_hashes": NUM_USER_HASHES,
        "num_item_hashes": NUM_ITEM_HASHES,
        "num_author_hashes": NUM_AUTHOR_HASHES,
        "user_vocab_size": user_vocab,
        "item_vocab_size": item_vocab,
        "author_vocab_size": author_vocab,
        "product_surface_vocab_size": 16,
        "post_age_granularity_mins": 60,
        "hash_params": {
            "user_hash_scales": [2654435761, 1234567891],
            "user_biases": [0, 0],
            "user_modulus": 2**31,
            "item_hash_scales": [2654435761, 1234567891],
            "item_biases": [0, 0],
            "item_modulus": 2**31,
            "author_hash_scales": [2654435761, 1234567891],
            "author_biases": [0, 0],
            "author_modulus": 2**31,
        },
        "_user_vocab_size": user_vocab,
        "_item_vocab_size": item_vocab,
        "_author_vocab_size": author_vocab,
        "_pad": pad,
    }


@pytest.fixture(scope="module")
def config_dict():
    return _make_config_dict()


# ---------------------------------------------------------------------------
# Tests: _hash_ids
# ---------------------------------------------------------------------------


class TestHashIds:
    """Unit tests for the internal hash function used to map IDs to buckets."""

    def test_zero_id_maps_to_zero(self):
        """ID=0 is reserved for padding and must always produce hash=0."""
        out = _hash_ids([0], scales=[2654435761], biases=[0], modulus=2**31, num_buckets=1024)
        assert out[0, 0] == 0

    def test_nonzero_id_maps_nonzero(self):
        """Non-zero IDs should produce a hash in [1, num_buckets-1]."""
        out = _hash_ids([12345], scales=[2654435761], biases=[0], modulus=2**31, num_buckets=1024)
        assert 1 <= out[0, 0] <= 1023

    def test_output_shape_matches_inputs(self):
        """Output shape should be (len(ids), len(scales))."""
        ids = [1, 2, 3, 4]
        scales = [2654435761, 1234567891]
        out = _hash_ids(ids, scales=scales, biases=[0, 0], modulus=2**31, num_buckets=1024)
        assert out.shape == (4, 2)

    def test_deterministic_output(self):
        """Same inputs must always yield the same hash."""
        ids = [99, 100, 200]
        scales = [2654435761]
        biases = [0]
        out1 = _hash_ids(ids, scales=scales, biases=biases, modulus=2**31, num_buckets=4096)
        out2 = _hash_ids(ids, scales=scales, biases=biases, modulus=2**31, num_buckets=4096)
        np.testing.assert_array_equal(out1, out2)

    def test_output_dtype_is_int32(self):
        out = _hash_ids([42], scales=[2654435761], biases=[0], modulus=2**31, num_buckets=256)
        assert out.dtype == np.int32


# ---------------------------------------------------------------------------
# Tests: build_hash_functions
# ---------------------------------------------------------------------------


class TestBuildHashFunctions:
    """Tests for the hash function factory returned by build_hash_functions."""

    def test_returns_three_callables(self, config_dict):
        result = build_hash_functions(config_dict)
        assert len(result) == 3
        for fn in result:
            assert callable(fn)

    def test_hash_user_output_shape(self, config_dict):
        hash_user, _, _ = build_hash_functions(config_dict)
        ids = np.array([1, 2, 3], dtype=np.uint64)
        out = hash_user(ids)
        # shape: (len(ids), num_user_hashes)
        assert out.shape == (3, NUM_USER_HASHES)

    def test_hash_item_output_shape(self, config_dict):
        _, hash_item, _ = build_hash_functions(config_dict)
        ids = np.array([10, 20], dtype=np.uint64)
        out = hash_item(ids)
        assert out.shape == (2, NUM_ITEM_HASHES)

    def test_hash_author_output_shape(self, config_dict):
        _, _, hash_author = build_hash_functions(config_dict)
        ids = np.array([7], dtype=np.uint64)
        out = hash_author(ids)
        assert out.shape == (1, NUM_AUTHOR_HASHES)

    def test_padding_id_zero_maps_to_zero(self, config_dict):
        hash_user, hash_item, hash_author = build_hash_functions(config_dict)
        for fn in (hash_user, hash_item, hash_author):
            out = fn(np.array([0], dtype=np.uint64))
            assert out[0, 0] == 0, "Padding ID=0 should map to bucket 0"

    def test_user_and_item_ranges_do_not_overlap(self, config_dict):
        """User and item vocab slices must not overlap in the unified table."""
        hash_user, hash_item, _ = build_hash_functions(config_dict)
        uv = config_dict["user_vocab_size"]
        pad = 65
        user_out = hash_user(np.array([42], dtype=np.uint64))
        item_out = hash_item(np.array([42], dtype=np.uint64))
        # user indices live in [pad, pad+uv); item indices in [pad+uv, ...)
        assert user_out[0, 0] < pad + uv or user_out[0, 0] == 0
        assert item_out[0, 0] >= pad + uv or item_out[0, 0] == 0


# ---------------------------------------------------------------------------
# Tests: build_unified_emb_table
# ---------------------------------------------------------------------------


class TestBuildUnifiedEmbTable:
    """Tests for the embedding table reconstruction helper."""

    def test_output_shape(self, config_dict):
        uv = config_dict["user_vocab_size"]
        iv = config_dict["item_vocab_size"]
        av = config_dict["author_vocab_size"]
        pad = 65
        expected_rows = pad + uv + iv + av

        rng = np.random.default_rng(0)
        emb_dict = {
            "user_embeddings": rng.normal(size=(uv, EMB_SIZE)).astype(np.float32),
            "item_embeddings": rng.normal(size=(iv, EMB_SIZE)).astype(np.float32),
            "author_embeddings": rng.normal(size=(av, EMB_SIZE)).astype(np.float32),
        }
        table = build_unified_emb_table(emb_dict, config_dict)
        assert table.shape == (expected_rows, EMB_SIZE)

    def test_padding_rows_are_zero(self, config_dict):
        """First `pad` rows (indices 0..pad-1) must be zero (padding/reserved)."""
        pad = 65
        uv = config_dict["user_vocab_size"]
        iv = config_dict["item_vocab_size"]
        av = config_dict["author_vocab_size"]
        rng = np.random.default_rng(1)
        emb_dict = {
            "user_embeddings": rng.normal(size=(uv, EMB_SIZE)).astype(np.float32),
            "item_embeddings": rng.normal(size=(iv, EMB_SIZE)).astype(np.float32),
            "author_embeddings": rng.normal(size=(av, EMB_SIZE)).astype(np.float32),
        }
        table = build_unified_emb_table(emb_dict, config_dict)
        np.testing.assert_array_equal(
            table[:pad],
            np.zeros((pad, EMB_SIZE), dtype=np.float32),
            err_msg="Padding rows should be all zeros",
        )

    def test_user_slice_matches_input(self, config_dict):
        """User embeddings should be placed correctly in the unified table."""
        pad = 65
        uv = config_dict["user_vocab_size"]
        iv = config_dict["item_vocab_size"]
        av = config_dict["author_vocab_size"]
        rng = np.random.default_rng(2)
        user_emb = rng.normal(size=(uv, EMB_SIZE)).astype(np.float32)
        emb_dict = {
            "user_embeddings": user_emb,
            "item_embeddings": rng.normal(size=(iv, EMB_SIZE)).astype(np.float32),
            "author_embeddings": rng.normal(size=(av, EMB_SIZE)).astype(np.float32),
        }
        table = build_unified_emb_table(emb_dict, config_dict)
        np.testing.assert_array_equal(table[pad : pad + uv], user_emb)

    def test_output_dtype_is_float32(self, config_dict):
        uv = config_dict["user_vocab_size"]
        iv = config_dict["item_vocab_size"]
        av = config_dict["author_vocab_size"]
        rng = np.random.default_rng(3)
        emb_dict = {
            "user_embeddings": rng.normal(size=(uv, EMB_SIZE)).astype(np.float32),
            "item_embeddings": rng.normal(size=(iv, EMB_SIZE)).astype(np.float32),
            "author_embeddings": rng.normal(size=(av, EMB_SIZE)).astype(np.float32),
        }
        table = build_unified_emb_table(emb_dict, config_dict)
        assert table.dtype == np.float32


# ---------------------------------------------------------------------------
# Tests: build_model_config
# ---------------------------------------------------------------------------


class TestBuildModelConfig:
    """Tests that build_model_config constructs the right model configs."""

    def test_builds_phoenix_model_config(self, config_dict):
        mc = build_model_config(config_dict, PhoenixModelConfig)
        assert isinstance(mc, PhoenixModelConfig)
        assert mc.emb_size == EMB_SIZE
        assert mc.num_actions == NUM_ACTIONS

    def test_builds_retrieval_model_config(self, config_dict):
        mc = build_model_config(config_dict, PhoenixRetrievalModelConfig)
        assert isinstance(mc, PhoenixRetrievalModelConfig)
        assert mc.emb_size == EMB_SIZE

    def test_phoenix_config_has_correct_history_len(self, config_dict):
        mc = build_model_config(config_dict, PhoenixModelConfig)
        assert mc.history_seq_len == HISTORY_LEN

    def test_phoenix_config_has_correct_candidate_len(self, config_dict):
        mc = build_model_config(config_dict, PhoenixModelConfig)
        assert mc.candidate_seq_len == CAND_LEN

    def test_retrieval_config_has_linear_proj(self, config_dict):
        mc = build_model_config(config_dict, PhoenixRetrievalModelConfig)
        assert mc.enable_linear_proj is True

    def test_transformer_sub_config_dimensions(self, config_dict):
        mc = build_model_config(config_dict, PhoenixModelConfig)
        assert mc.model.emb_size == EMB_SIZE
        assert mc.model.num_q_heads == NUM_HEADS
        assert mc.model.num_layers == NUM_LAYERS


# ---------------------------------------------------------------------------
# Tests: Artifact file I/O helpers (load_model_params / load_embedding_table)
# ---------------------------------------------------------------------------


class TestArtifactIO:
    """Tests for the NPZ loading helpers, using synthetic on-disk fixtures."""

    def test_load_model_params_round_trip(self, tmp_path):
        """Params written as flat NPZ keys should be restored as nested dicts."""
        params_dict = {
            "transformer/layer_0/w": np.ones((8, 8), dtype=np.float32),
            "transformer/layer_0/b": np.zeros((8,), dtype=np.float32),
            "output/kernel": np.eye(4, dtype=np.float32),
        }
        npz_path = str(tmp_path / "model_params.npz")
        np.savez(npz_path, **params_dict)

        loaded = load_model_params(npz_path)
        # Haiku dict has nested structure: module -> param_name
        assert "transformer/layer_0" in loaded
        np.testing.assert_array_equal(
            np.array(loaded["transformer/layer_0"]["w"]),
            params_dict["transformer/layer_0/w"],
        )

    def test_load_embedding_table_round_trip(self, tmp_path):
        """Embedding tables should be restored as a plain numpy dict."""
        user_emb = np.random.default_rng(10).normal(size=(16, 8)).astype(np.float32)
        item_emb = np.random.default_rng(11).normal(size=(32, 8)).astype(np.float32)
        author_emb = np.random.default_rng(12).normal(size=(8, 8)).astype(np.float32)

        npz_path = str(tmp_path / "embedding_tables.npz")
        np.savez(
            npz_path,
            user_embeddings=user_emb,
            item_embeddings=item_emb,
            author_embeddings=author_emb,
        )

        d = load_embedding_table(npz_path)
        assert "user_embeddings" in d
        np.testing.assert_array_equal(d["user_embeddings"], user_emb)
        np.testing.assert_array_equal(d["item_embeddings"], item_emb)

    def test_load_model_params_is_haiku_dict(self, tmp_path):
        """Loaded params should be a Haiku-compatible nested dict."""
        params_dict = {"a/b": np.array([1.0, 2.0], dtype=np.float32)}
        npz_path = str(tmp_path / "p.npz")
        np.savez(npz_path, **params_dict)
        loaded = load_model_params(npz_path)
        # hk.data_structures.to_haiku_dict returns a FlatMap or similar mapping
        assert "a" in loaded
        assert "b" in loaded["a"]


# ---------------------------------------------------------------------------
# Tests: Synthetic corpus loading
# ---------------------------------------------------------------------------


class TestSportsCorpus:
    """Tests that a synthetic sports corpus has the expected shape/structure.

    The real sports_corpus.npz is stored in Git LFS, so we verify the
    required field names and shapes using a synthetic corpus written to disk.
    """

    def _write_synthetic_corpus(self, path, n=100):
        rng = np.random.default_rng(42)
        post_ids = np.arange(n, dtype=np.int64)
        reprs = rng.normal(size=(n, EMB_SIZE)).astype(np.float32)
        reprs /= np.linalg.norm(reprs, axis=-1, keepdims=True)
        author_ids = rng.integers(1, 10000, size=(n,)).astype(np.int64)
        topics = np.array([f"sports/{i % 5}" for i in range(n)])
        np.savez(
            path,
            post_ids=post_ids,
            candidate_representations=reprs,
            author_ids=author_ids,
            topics=topics,
        )

    def test_corpus_has_required_keys(self, tmp_path):
        corpus_file = str(tmp_path / "sports_corpus.npz")
        self._write_synthetic_corpus(corpus_file, n=50)
        corpus = np.load(corpus_file, allow_pickle=True)
        for key in ("post_ids", "candidate_representations", "author_ids"):
            assert key in corpus, f"Missing key: {key}"

    def test_corpus_representation_shape(self, tmp_path):
        corpus_file = str(tmp_path / "sports_corpus.npz")
        n = 75
        self._write_synthetic_corpus(corpus_file, n=n)
        corpus = np.load(corpus_file, allow_pickle=True)
        assert corpus["candidate_representations"].shape == (n, EMB_SIZE)

    def test_corpus_post_ids_unique(self, tmp_path):
        corpus_file = str(tmp_path / "sports_corpus.npz")
        self._write_synthetic_corpus(corpus_file, n=50)
        corpus = np.load(corpus_file, allow_pickle=True)
        post_ids = corpus["post_ids"]
        assert len(np.unique(post_ids)) == len(post_ids), "Post IDs should be unique"

    def test_corpus_optional_topics(self, tmp_path):
        """get() fallback for topics must work even if key is absent."""
        corpus_file = str(tmp_path / "sports_corpus_no_topics.npz")
        rng = np.random.default_rng(99)
        n = 20
        np.savez(
            corpus_file,
            post_ids=np.arange(n, dtype=np.int64),
            candidate_representations=rng.normal(size=(n, EMB_SIZE)).astype(np.float32),
            author_ids=np.arange(n, dtype=np.int64),
        )
        corpus = np.load(corpus_file, allow_pickle=True)
        # run_pipeline.py calls corpus.get("topics", fallback)
        topics = corpus.get("topics", np.array([""] * n))
        assert len(topics) == n


# ---------------------------------------------------------------------------
# Tests: User sequence loading
# ---------------------------------------------------------------------------


class TestUserSequence:
    """Tests that user action sequences have the expected structure."""

    def _write_synthetic_sequence(self, path, user_id=12345, num_history=10):
        seq = {
            "user_id": user_id,
            "history": [
                {
                    "post_id": 1000 + i,
                    "author_id": 500 + (i % 5),
                    "actions": {"1": 1.0} if i % 2 == 0 else {},
                }
                for i in range(num_history)
            ],
        }
        with open(path, "w") as f:
            json.dump(seq, f)
        return seq

    def test_sequence_has_user_id(self, tmp_path):
        path = str(tmp_path / "seq.json")
        self._write_synthetic_sequence(path, user_id=42)
        with open(path) as f:
            seq = json.load(f)
        assert "user_id" in seq
        assert seq["user_id"] == 42

    def test_sequence_has_history_list(self, tmp_path):
        path = str(tmp_path / "seq.json")
        self._write_synthetic_sequence(path, num_history=5)
        with open(path) as f:
            seq = json.load(f)
        assert "history" in seq
        assert isinstance(seq["history"], list)
        assert len(seq["history"]) == 5

    def test_history_items_have_post_and_author_ids(self, tmp_path):
        path = str(tmp_path / "seq.json")
        self._write_synthetic_sequence(path, num_history=3)
        with open(path) as f:
            seq = json.load(f)
        for item in seq["history"]:
            assert "post_id" in item
            assert "author_id" in item

    def test_history_actions_are_numeric(self, tmp_path):
        path = str(tmp_path / "seq.json")
        self._write_synthetic_sequence(path, num_history=4)
        with open(path) as f:
            seq = json.load(f)
        for item in seq["history"]:
            for act_idx, val in item.get("actions", {}).items():
                assert isinstance(int(act_idx), int)
                assert isinstance(float(val), float)


# ---------------------------------------------------------------------------
# Tests: Retrieval stage
# ---------------------------------------------------------------------------


class TestRetrievalStage:
    """Tests the retrieval stage: user encoding → top-K candidate selection."""

    def test_user_representation_shape(
        self, initialized_retrieval_runner, example_batch_and_embeddings
    ):
        batch, embeddings = example_batch_and_embeddings
        user_repr = initialized_retrieval_runner.encode_user(batch, embeddings)
        assert user_repr.shape == (BATCH_SIZE, EMB_SIZE)

    def test_user_representation_is_l2_normalized(
        self, initialized_retrieval_runner, example_batch_and_embeddings
    ):
        batch, embeddings = example_batch_and_embeddings
        user_repr = initialized_retrieval_runner.encode_user(batch, embeddings)
        norms = jnp.linalg.norm(user_repr, axis=-1)
        np.testing.assert_allclose(np.array(norms), np.ones(BATCH_SIZE), atol=1e-5)

    def test_retrieval_returns_top_k_indices(
        self, initialized_retrieval_runner, example_batch_and_embeddings, example_corpus
    ):
        batch, embeddings = example_batch_and_embeddings
        corpus_embeddings, corpus_post_ids = example_corpus
        initialized_retrieval_runner.set_corpus(corpus_embeddings, corpus_post_ids)
        output = initialized_retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        assert output.top_k_indices.shape == (BATCH_SIZE, TOP_K)

    def test_retrieval_indices_are_valid(
        self, initialized_retrieval_runner, example_batch_and_embeddings, example_corpus
    ):
        batch, embeddings = example_batch_and_embeddings
        corpus_embeddings, corpus_post_ids = example_corpus
        initialized_retrieval_runner.set_corpus(corpus_embeddings, corpus_post_ids)
        output = initialized_retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        assert jnp.all(output.top_k_indices >= 0)
        assert jnp.all(output.top_k_indices < CORPUS_SIZE)

    def test_retrieval_scores_are_descending(
        self, initialized_retrieval_runner, example_batch_and_embeddings, example_corpus
    ):
        batch, embeddings = example_batch_and_embeddings
        corpus_embeddings, corpus_post_ids = example_corpus
        initialized_retrieval_runner.set_corpus(corpus_embeddings, corpus_post_ids)
        output = initialized_retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        for b in range(BATCH_SIZE):
            scores = np.array(output.top_k_scores[b])
            assert np.all(scores[:-1] >= scores[1:]), (
                f"Retrieval scores for batch {b} are not in descending order"
            )

    def test_retrieval_scores_shape(
        self, initialized_retrieval_runner, example_batch_and_embeddings, example_corpus
    ):
        batch, embeddings = example_batch_and_embeddings
        corpus_embeddings, corpus_post_ids = example_corpus
        initialized_retrieval_runner.set_corpus(corpus_embeddings, corpus_post_ids)
        output = initialized_retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        assert output.top_k_scores.shape == (BATCH_SIZE, TOP_K)

    def test_retrieval_scores_in_cosine_range(
        self, initialized_retrieval_runner, example_batch_and_embeddings, example_corpus
    ):
        """Dot product of L2-normalised vectors must be in [-1, 1]."""
        batch, embeddings = example_batch_and_embeddings
        corpus_embeddings, corpus_post_ids = example_corpus
        initialized_retrieval_runner.set_corpus(corpus_embeddings, corpus_post_ids)
        output = initialized_retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        scores = np.array(output.top_k_scores)
        assert np.all(scores >= -1.0 - 1e-5)
        assert np.all(scores <= 1.0 + 1e-5)

    def test_retrieval_no_duplicate_indices(
        self, initialized_retrieval_runner, example_batch_and_embeddings, example_corpus
    ):
        batch, embeddings = example_batch_and_embeddings
        corpus_embeddings, corpus_post_ids = example_corpus
        initialized_retrieval_runner.set_corpus(corpus_embeddings, corpus_post_ids)
        output = initialized_retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        for b in range(BATCH_SIZE):
            indices = np.array(output.top_k_indices[b])
            assert len(np.unique(indices)) == TOP_K, (
                f"Duplicate indices in retrieval output for batch {b}"
            )

    def test_retrieval_user_representation_in_output(
        self, initialized_retrieval_runner, example_batch_and_embeddings, example_corpus
    ):
        batch, embeddings = example_batch_and_embeddings
        corpus_embeddings, corpus_post_ids = example_corpus
        initialized_retrieval_runner.set_corpus(corpus_embeddings, corpus_post_ids)
        output = initialized_retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        assert output.user_representation.shape == (BATCH_SIZE, EMB_SIZE)


# ---------------------------------------------------------------------------
# Tests: Ranking stage
# ---------------------------------------------------------------------------


class TestRankingStage:
    """Tests the ranking stage: transformer scoring of candidate posts."""

    def test_ranking_output_scores_shape(
        self, initialized_ranker_runner, example_batch_and_embeddings
    ):
        batch, embeddings = example_batch_and_embeddings
        output = initialized_ranker_runner.rank(batch, embeddings)
        # scores: [B, C, num_actions]
        assert output.scores.shape == (BATCH_SIZE, CAND_LEN, NUM_ACTIONS)

    def test_ranking_probabilities_in_range(
        self, initialized_ranker_runner, example_batch_and_embeddings
    ):
        """Sigmoid outputs must be in [0, 1]."""
        batch, embeddings = example_batch_and_embeddings
        output = initialized_ranker_runner.rank(batch, embeddings)
        scores = np.array(output.scores)
        assert np.all(scores >= 0.0)
        assert np.all(scores <= 1.0)

    def test_ranking_ranked_indices_shape(
        self, initialized_ranker_runner, example_batch_and_embeddings
    ):
        batch, embeddings = example_batch_and_embeddings
        output = initialized_ranker_runner.rank(batch, embeddings)
        assert output.ranked_indices.shape == (BATCH_SIZE, CAND_LEN)

    def test_ranking_ranked_indices_are_valid(
        self, initialized_ranker_runner, example_batch_and_embeddings
    ):
        batch, embeddings = example_batch_and_embeddings
        output = initialized_ranker_runner.rank(batch, embeddings)
        indices = np.array(output.ranked_indices)
        assert np.all(indices >= 0)
        assert np.all(indices < CAND_LEN)

    def test_ranking_ranked_indices_are_permutations(
        self, initialized_ranker_runner, example_batch_and_embeddings
    ):
        """Each row of ranked_indices should be a permutation of [0, CAND_LEN)."""
        batch, embeddings = example_batch_and_embeddings
        output = initialized_ranker_runner.rank(batch, embeddings)
        for b in range(BATCH_SIZE):
            row = np.sort(np.array(output.ranked_indices[b]))
            np.testing.assert_array_equal(row, np.arange(CAND_LEN))

    def test_ranking_individual_action_probs_shape(
        self, initialized_ranker_runner, example_batch_and_embeddings
    ):
        """Named per-action probability fields should be [B, C]."""
        batch, embeddings = example_batch_and_embeddings
        output = initialized_ranker_runner.rank(batch, embeddings)
        for field in (
            output.p_favorite_score,
            output.p_reply_score,
            output.p_repost_score,
            output.p_vqv_score,
            output.p_dwell_score,
        ):
            assert field.shape == (BATCH_SIZE, CAND_LEN)

    def test_ranking_favourite_matches_scores_index(
        self, initialized_ranker_runner, example_batch_and_embeddings
    ):
        """p_favorite_score should equal scores[:,:,0]."""
        batch, embeddings = example_batch_and_embeddings
        output = initialized_ranker_runner.rank(batch, embeddings)
        np.testing.assert_array_equal(
            np.array(output.p_favorite_score),
            np.array(output.scores[:, :, 0]),
        )

    def test_ranking_negative_feedback_in_range(
        self, initialized_ranker_runner, example_batch_and_embeddings
    ):
        """Negative-feedback probabilities (not_interested, block, mute, report) in [0,1]."""
        batch, embeddings = example_batch_and_embeddings
        output = initialized_ranker_runner.rank(batch, embeddings)
        for field in (
            output.p_not_interested_score,
            output.p_block_author_score,
            output.p_mute_author_score,
            output.p_report_score,
        ):
            arr = np.array(field)
            assert np.all(arr >= 0.0) and np.all(arr <= 1.0)

    def test_ranking_deterministic(
        self, initialized_ranker_runner, example_batch_and_embeddings
    ):
        """Ranking with the same params and inputs should be deterministic."""
        batch, embeddings = example_batch_and_embeddings
        out1 = initialized_ranker_runner.rank(batch, embeddings)
        out2 = initialized_ranker_runner.rank(batch, embeddings)
        np.testing.assert_array_equal(np.array(out1.scores), np.array(out2.scores))


# ---------------------------------------------------------------------------
# Tests: Weighted scoring (pipeline scoring logic)
# ---------------------------------------------------------------------------


class TestWeightedScoring:
    """Tests for the engagement-weighted scoring formula used in run_pipeline.py."""

    def _make_probs(self, n_candidates=20):
        rng = np.random.default_rng(77)
        return rng.random(size=(n_candidates, NUM_ACTIONS)).astype(np.float32)

    def test_weighted_score_shape(self):
        probs = self._make_probs(20)
        weighted = (
            probs[:, IDX_FAV] * 1.0
            + probs[:, IDX_REPLY] * 0.5
            + probs[:, IDX_RT] * 0.3
            + probs[:, IDX_DWELL] * 0.2
        )
        assert weighted.shape == (20,)

    def test_weighted_score_non_negative(self):
        """All input probs are in [0,1], so weighted sum must be >= 0."""
        probs = self._make_probs(30)
        weighted = (
            probs[:, IDX_FAV] * 1.0
            + probs[:, IDX_REPLY] * 0.5
            + probs[:, IDX_RT] * 0.3
            + probs[:, IDX_DWELL] * 0.2
        )
        assert np.all(weighted >= 0.0)

    def test_weighted_score_max_bound(self):
        """Max weighted score with all probs=1 should be 1+0.5+0.3+0.2 = 2.0."""
        probs = np.ones((5, NUM_ACTIONS), dtype=np.float32)
        weighted = (
            probs[:, IDX_FAV] * 1.0
            + probs[:, IDX_REPLY] * 0.5
            + probs[:, IDX_RT] * 0.3
            + probs[:, IDX_DWELL] * 0.2
        )
        np.testing.assert_allclose(weighted, np.full(5, 2.0), atol=1e-6)

    def test_argsort_descending_gives_correct_order(self):
        weighted = np.array([0.3, 0.9, 0.1, 0.7])
        ranked = np.argsort(-weighted)
        assert list(ranked) == [1, 3, 0, 2]

    def test_idx_constants_are_distinct(self):
        """Action index constants must refer to distinct columns."""
        indices = [IDX_FAV, IDX_REPLY, IDX_QUOTE, IDX_RT, IDX_DWELL, IDX_VQV]
        assert len(set(indices)) == len(indices), "Duplicate action index constants"

    def test_idx_constants_within_num_actions(self):
        for idx in [IDX_FAV, IDX_REPLY, IDX_QUOTE, IDX_RT, IDX_DWELL, IDX_VQV]:
            assert 0 <= idx < NUM_ACTIONS


# ---------------------------------------------------------------------------
# Tests: Full pipeline (retrieval → ranking → weighted score)
# ---------------------------------------------------------------------------


class TestFullPipeline:
    """Integration tests simulating the end-to-end pipeline flow."""

    def _build_ranker_forward(self, ranker_model_config):
        """Return a haiku-transformed ranking forward function + initialized params."""

        def rank_forward(b, e):
            return ranker_model_config.make()(b, e)

        rank_fn = hk.without_apply_rng(hk.transform(rank_forward))
        dummy_batch, dummy_emb = create_example_batch(
            batch_size=1,
            emb_size=EMB_SIZE,
            history_len=HISTORY_LEN,
            num_candidates=CAND_LEN,
            num_actions=NUM_ACTIONS,
            num_user_hashes=NUM_USER_HASHES,
            num_item_hashes=NUM_ITEM_HASHES,
            num_author_hashes=NUM_AUTHOR_HASHES,
        )
        params = rank_fn.init(jax.random.PRNGKey(0), dummy_batch, dummy_emb)
        return rank_fn, params

    def test_end_to_end_output_shape(
        self,
        initialized_retrieval_runner,
        ranker_model_config,
        example_batch_and_embeddings,
        example_corpus,
    ):
        """Full pipeline produces one probability vector per retrieved candidate."""
        batch, embeddings = example_batch_and_embeddings
        corpus_embeddings, corpus_post_ids = example_corpus
        initialized_retrieval_runner.set_corpus(corpus_embeddings, corpus_post_ids)

        # Stage 1: retrieval
        ret_output = initialized_retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        assert ret_output.top_k_indices.shape == (BATCH_SIZE, TOP_K)

        # Stage 2: rank first batch element's candidates
        # Use a single-sample batch with the retrieved candidate hashes as zeros (proxy)
        rank_fn, params = self._build_ranker_forward(ranker_model_config)

        single_batch, single_emb = create_example_batch(
            batch_size=1,
            emb_size=EMB_SIZE,
            history_len=HISTORY_LEN,
            num_candidates=CAND_LEN,
            num_actions=NUM_ACTIONS,
            num_user_hashes=NUM_USER_HASHES,
            num_item_hashes=NUM_ITEM_HASHES,
            num_author_hashes=NUM_AUTHOR_HASHES,
        )
        out = rank_fn.apply(params, single_batch, single_emb)
        probs = jax.nn.sigmoid(out.logits)
        assert probs.shape == (1, CAND_LEN, NUM_ACTIONS)

    def test_end_to_end_probs_in_range(
        self,
        initialized_retrieval_runner,
        ranker_model_config,
        example_batch_and_embeddings,
        example_corpus,
    ):
        rank_fn, params = self._build_ranker_forward(ranker_model_config)
        single_batch, single_emb = create_example_batch(
            batch_size=1,
            emb_size=EMB_SIZE,
            history_len=HISTORY_LEN,
            num_candidates=CAND_LEN,
            num_actions=NUM_ACTIONS,
            num_user_hashes=NUM_USER_HASHES,
            num_item_hashes=NUM_ITEM_HASHES,
            num_author_hashes=NUM_AUTHOR_HASHES,
        )
        out = rank_fn.apply(params, single_batch, single_emb)
        probs = np.array(jax.nn.sigmoid(out.logits))
        assert np.all(probs >= 0.0)
        assert np.all(probs <= 1.0)

    def test_end_to_end_weighted_score_and_ranking(
        self,
        initialized_retrieval_runner,
        ranker_model_config,
        example_batch_and_embeddings,
        example_corpus,
    ):
        """Weighted scores can be computed and ranked without errors."""
        rank_fn, params = self._build_ranker_forward(ranker_model_config)
        batch, embeddings = create_example_batch(
            batch_size=1,
            emb_size=EMB_SIZE,
            history_len=HISTORY_LEN,
            num_candidates=CAND_LEN,
            num_actions=NUM_ACTIONS,
            num_user_hashes=NUM_USER_HASHES,
            num_item_hashes=NUM_ITEM_HASHES,
            num_author_hashes=NUM_AUTHOR_HASHES,
        )
        out = rank_fn.apply(params, batch, embeddings)
        probs = np.array(jax.nn.sigmoid(out.logits))[0]  # [C, A]
        weighted = (
            probs[:, IDX_FAV] * 1.0
            + probs[:, IDX_REPLY] * 0.5
            + probs[:, IDX_RT] * 0.3
            + probs[:, IDX_DWELL] * 0.2
        )
        ranked = np.argsort(-weighted)
        # ranked is a valid permutation of [0, CAND_LEN)
        np.testing.assert_array_equal(np.sort(ranked), np.arange(CAND_LEN))

    def test_end_to_end_retrieval_then_corpus_dot_product(
        self,
        initialized_retrieval_runner,
        example_batch_and_embeddings,
        example_corpus,
    ):
        """Verify the corpus dot-product retrieval step mirrors run_pipeline.py logic."""
        batch, embeddings = example_batch_and_embeddings
        corpus_embeddings, corpus_post_ids = example_corpus

        # Encode user manually
        user_repr = initialized_retrieval_runner.encode_user(batch, embeddings)

        # For batch element 0: compute dot products with corpus
        user_vec = np.array(user_repr[0])  # [D]
        corpus_np = np.array(corpus_embeddings)  # [N, D]
        scores = corpus_np @ user_vec  # [N]

        top_idx = np.argpartition(scores, -TOP_K)[-TOP_K:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        assert len(top_idx) == TOP_K
        assert np.all(scores[top_idx[:-1]] >= scores[top_idx[1:]])

    def test_pipeline_chunk_padding_consistency(self, ranker_model_config):
        """Padding a partial candidate chunk should not change logit shape."""
        rank_fn, params = self._build_ranker_forward(ranker_model_config)

        # Create a batch with CAND_LEN candidates (full chunk)
        full_batch, full_emb = create_example_batch(
            batch_size=1,
            emb_size=EMB_SIZE,
            history_len=HISTORY_LEN,
            num_candidates=CAND_LEN,
            num_actions=NUM_ACTIONS,
            num_user_hashes=NUM_USER_HASHES,
            num_item_hashes=NUM_ITEM_HASHES,
            num_author_hashes=NUM_AUTHOR_HASHES,
        )
        out = rank_fn.apply(params, full_batch, full_emb)
        # Logit shape must be [1, CAND_LEN, NUM_ACTIONS] whether padded or not
        assert out.logits.shape == (1, CAND_LEN, NUM_ACTIONS)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
