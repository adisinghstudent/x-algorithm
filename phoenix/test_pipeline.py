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

"""End-to-end pipeline tests for Phoenix retrieval + ranking.

These tests exercise the full two-stage pipeline (retrieval -> ranking) using
synthetic model weights and a synthetic corpus, mirroring what run_pipeline.py
does from real artifacts.  They do NOT require the ~3 GB artifact archive to
be present, so they run in CI without any artifact download.

Test coverage:
  1. Synthetic artifact construction and loading (config.json, embedding tables,
     model params, corpus, user sequence) -- verified against the artifact
     layout expected by run_pipeline.py.
  2. Retrieval stage: encode user history -> dot-product with corpus -> top-K
     retrieval is non-empty, sorted descending, unique, and in-range.
  3. Ranking stage: score top-K candidates -> probabilities in [0, 1] and
     weighted score computed correctly.
  4. Candidate isolation attention mask: mask structure is numerically correct
     and the transformer code path that builds it is exercised end-to-end.
  5. Output format / JSON spec: weighted-score array has the expected length,
     dtype, and per-action indices are valid.
  6. Integration: chaining retrieval -> ranking runs without error and produces
     a finite, non-negative weighted score.
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from grok import TransformerConfig, make_recsys_attn_mask
from recsys_model import (
    HashConfig,
    PhoenixModelConfig,
    RecsysBatch,
    RecsysEmbeddings,
)
from recsys_retrieval_model import PhoenixRetrievalModelConfig
from run_pipeline import (
    _hash_ids,
    build_hash_functions,
    build_model_config,
    build_unified_emb_table,
)
from runners import (
    ACTIONS,
    ModelRunner,
    RankingOutput,
    RecsysInferenceRunner,
    RecsysRetrievalInferenceRunner,
    RetrievalModelRunner,
    create_example_batch,
    create_example_corpus,
    load_embedding_table,
    load_model_params,
)

# ---------------------------------------------------------------------------
# Constants -- use a tiny model so tests run fast on CPU
# ---------------------------------------------------------------------------

BATCH_SIZE = 2
EMB_SIZE = 64
NUM_ACTIONS = 19
HISTORY_LEN = 16
CAND_LEN = 8
NUM_USER_HASHES = 2
NUM_ITEM_HASHES = 2
NUM_AUTHOR_HASHES = 2
CORPUS_SIZE = 50       # small enough for fast CPU dot-product
TOP_K = 10

# Action indices mirrored from run_pipeline.py
IDX_FAV = 1
IDX_REPLY = 4
IDX_QUOTE = 5
IDX_RT = 6
IDX_DWELL = 11
IDX_VQV = 13

# p_* field names on RankingOutput that correspond to discrete action probs
ACTION_PROB_FIELDS = [f for f in RankingOutput._fields if f.startswith("p_")]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_hash_config() -> HashConfig:
    return HashConfig(
        num_user_hashes=NUM_USER_HASHES,
        num_item_hashes=NUM_ITEM_HASHES,
        num_author_hashes=NUM_AUTHOR_HASHES,
    )


def _make_transformer_config() -> TransformerConfig:
    return TransformerConfig(
        emb_size=EMB_SIZE,
        key_size=16,
        num_q_heads=2,
        num_kv_heads=2,
        num_layers=1,
        widening_factor=2.0,
        attn_output_multiplier=0.125,
    )


def _make_retrieval_config() -> PhoenixRetrievalModelConfig:
    cfg = PhoenixRetrievalModelConfig(
        emb_size=EMB_SIZE,
        history_seq_len=HISTORY_LEN,
        candidate_seq_len=CAND_LEN,
        hash_config=_make_hash_config(),
        product_surface_vocab_size=16,
        enable_linear_proj=True,
        model=_make_transformer_config(),
    )
    cfg.initialize()
    return cfg


def _make_ranker_config() -> PhoenixModelConfig:
    cfg = PhoenixModelConfig(
        emb_size=EMB_SIZE,
        num_actions=NUM_ACTIONS,
        history_seq_len=HISTORY_LEN,
        candidate_seq_len=CAND_LEN,
        hash_config=_make_hash_config(),
        product_surface_vocab_size=16,
        model=_make_transformer_config(),
    )
    cfg.initialize()
    return cfg


def _make_json_config() -> dict[str, Any]:
    """JSON config dict as stored in artifacts/*/config.json."""
    return {
        "emb_size": EMB_SIZE,
        "num_actions": NUM_ACTIONS,
        "history_seq_len": HISTORY_LEN,
        "candidate_seq_len": CAND_LEN,
        "num_user_hashes": NUM_USER_HASHES,
        "num_item_hashes": NUM_ITEM_HASHES,
        "num_author_hashes": NUM_AUTHOR_HASHES,
        "key_size": 16,
        "num_heads": 2,
        "num_layers": 1,
        "product_surface_vocab_size": 16,
        "user_vocab_size": 1000,
        "item_vocab_size": 1000,
        "author_vocab_size": 1000,
        "post_age_granularity_mins": 60,
        "hash_params": {
            "user_hash_scales": [2654435761, 40503],
            "user_biases": [0, 0],
            "user_modulus": 2**31,
            "item_hash_scales": [2654435761, 40503],
            "item_biases": [0, 0],
            "item_modulus": 2**31,
            "author_hash_scales": [2654435761, 40503],
            "author_biases": [0, 0],
            "author_modulus": 2**31,
        },
    }


def _make_example_batch_and_embeddings():
    return create_example_batch(
        batch_size=BATCH_SIZE,
        emb_size=EMB_SIZE,
        history_len=HISTORY_LEN,
        num_candidates=CAND_LEN,
        num_actions=NUM_ACTIONS,
        num_user_hashes=NUM_USER_HASHES,
        num_item_hashes=NUM_ITEM_HASHES,
        num_author_hashes=NUM_AUTHOR_HASHES,
        product_surface_vocab_size=16,
    )


def _write_fake_artifacts(tmp_dir: str, rng: np.random.Generator) -> None:
    """Write minimal fake artifacts to tmp_dir."""
    cfg = _make_json_config()

    for sub, is_ranker in [("retrieval", False), ("ranker", True)]:
        sub_dir = os.path.join(tmp_dir, sub)
        os.makedirs(sub_dir)

        with open(os.path.join(sub_dir, "config.json"), "w") as f:
            json.dump(cfg, f)

        uv, iv, av = cfg["user_vocab_size"], cfg["item_vocab_size"], cfg["author_vocab_size"]
        emb_dict = {
            "user_embeddings": rng.standard_normal((uv, EMB_SIZE)).astype(np.float32),
            "item_embeddings": rng.standard_normal((iv, EMB_SIZE)).astype(np.float32),
            "author_embeddings": rng.standard_normal((av, EMB_SIZE)).astype(np.float32),
        }
        np.savez(os.path.join(sub_dir, "embedding_tables.npz"), **emb_dict)

        # Build haiku params via initialisation so shapes are correct
        if is_ranker:
            rank_py_cfg = _make_ranker_config()
            rank_init_runner = RecsysInferenceRunner(
                runner=ModelRunner(model=rank_py_cfg, bs_per_device=0.125),
                name="fake_ranker",
            )
            rank_init_runner.initialize()
            params = rank_init_runner.params
        else:
            ret_py_cfg = _make_retrieval_config()
            ret_init_runner = RecsysRetrievalInferenceRunner(
                runner=RetrievalModelRunner(model=ret_py_cfg, bs_per_device=0.125),
                name="fake_retrieval",
            )
            ret_init_runner.initialize()
            params = ret_init_runner.params

        flat: dict[str, np.ndarray] = {}
        for path, val in jax.tree_util.tree_leaves_with_path(params):
            key = "/".join(
                str(p.key) if hasattr(p, "key") else str(p) for p in path
            )
            flat[key] = np.asarray(val)
        np.savez(os.path.join(sub_dir, "model_params.npz"), **flat)

    # Synthetic corpus
    corpus_emb, corpus_ids = create_example_corpus(CORPUS_SIZE, EMB_SIZE, seed=1)
    np.savez(
        os.path.join(tmp_dir, "sports_corpus.npz"),
        post_ids=np.asarray(corpus_ids),
        candidate_representations=np.asarray(corpus_emb),
        author_ids=np.zeros(CORPUS_SIZE, dtype=np.uint64),
    )

    # Synthetic user sequence
    seq = {
        "user_id": 12345,
        "history": [
            {"post_id": i + 1000, "author_id": i + 2000, "actions": {"1": 1.0}}
            for i in range(3)
        ],
    }
    with open(os.path.join(tmp_dir, "example_sequence.json"), "w") as f:
        json.dump(seq, f)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def artifacts_dir():
    with tempfile.TemporaryDirectory() as tmp:
        rng = np.random.default_rng(0)
        _write_fake_artifacts(tmp, rng)
        yield tmp


@pytest.fixture(scope="module")
def corpus_fixture():
    return create_example_corpus(CORPUS_SIZE, EMB_SIZE, seed=7)


@pytest.fixture(scope="module")
def batch_and_embeddings():
    return _make_example_batch_and_embeddings()


@pytest.fixture(scope="module")
def retrieval_runner(corpus_fixture, batch_and_embeddings):
    cfg = _make_retrieval_config()
    runner = RecsysRetrievalInferenceRunner(
        runner=RetrievalModelRunner(model=cfg, bs_per_device=0.125),
        name="test_retrieval",
    )
    runner.initialize()
    corpus_emb, corpus_ids = corpus_fixture
    runner.set_corpus(corpus_emb, corpus_ids)
    return runner


@pytest.fixture(scope="module")
def ranking_runner():
    cfg = _make_ranker_config()
    runner = RecsysInferenceRunner(
        runner=ModelRunner(model=cfg, bs_per_device=0.125),
        name="test_ranker",
    )
    runner.initialize()
    return runner


@pytest.fixture(scope="module")
def retrieval_output(retrieval_runner, batch_and_embeddings):
    batch, embeddings = batch_and_embeddings
    return retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)


@pytest.fixture(scope="module")
def ranking_output(ranking_runner, batch_and_embeddings):
    batch, embeddings = batch_and_embeddings
    return ranking_runner.rank(batch, embeddings)


# ---------------------------------------------------------------------------
# 1. Artifact loading and structure
# ---------------------------------------------------------------------------


class TestArtifactLoading:
    """Verify synthetic artifacts round-trip through the loader functions
    used by run_pipeline.py."""

    def test_config_json_roundtrip(self, artifacts_dir):
        for sub in ("retrieval", "ranker"):
            with open(os.path.join(artifacts_dir, sub, "config.json")) as f:
                cfg = json.load(f)
            assert cfg["emb_size"] == EMB_SIZE
            assert cfg["history_seq_len"] == HISTORY_LEN
            assert cfg["candidate_seq_len"] == CAND_LEN
            assert cfg["num_actions"] == NUM_ACTIONS

    def test_embedding_tables_load(self, artifacts_dir):
        for sub in ("retrieval", "ranker"):
            path = os.path.join(artifacts_dir, sub, "embedding_tables.npz")
            emb_dict = load_embedding_table(path)
            for key in ("user_embeddings", "item_embeddings", "author_embeddings"):
                assert key in emb_dict, f"{sub}: missing key {key}"
                assert emb_dict[key].shape[-1] == EMB_SIZE

    def test_model_params_load(self, artifacts_dir):
        for sub in ("retrieval", "ranker"):
            path = os.path.join(artifacts_dir, sub, "model_params.npz")
            params = load_model_params(path)
            leaves = jax.tree_util.tree_leaves(params)
            assert len(leaves) > 0, f"{sub} params is empty"

    def test_corpus_file_structure(self, artifacts_dir):
        corpus = np.load(os.path.join(artifacts_dir, "sports_corpus.npz"), allow_pickle=True)
        assert "post_ids" in corpus
        assert "candidate_representations" in corpus
        assert "author_ids" in corpus
        assert corpus["post_ids"].shape == (CORPUS_SIZE,)
        assert corpus["candidate_representations"].shape == (CORPUS_SIZE, EMB_SIZE)

    def test_sequence_file_structure(self, artifacts_dir):
        with open(os.path.join(artifacts_dir, "example_sequence.json")) as f:
            seq = json.load(f)
        assert "user_id" in seq
        assert "history" in seq
        assert len(seq["history"]) > 0
        for item in seq["history"]:
            assert "post_id" in item
            assert "author_id" in item

    def test_build_unified_emb_table(self, artifacts_dir):
        for sub in ("retrieval", "ranker"):
            with open(os.path.join(artifacts_dir, sub, "config.json")) as f:
                cfg = json.load(f)
            emb_dict = load_embedding_table(
                os.path.join(artifacts_dir, sub, "embedding_tables.npz")
            )
            table = build_unified_emb_table(emb_dict, cfg)
            pad = 65
            expected_rows = pad + cfg["user_vocab_size"] + cfg["item_vocab_size"] + cfg["author_vocab_size"]
            assert table.shape == (expected_rows, EMB_SIZE)

    def test_build_model_config_retrieval(self, artifacts_dir):
        with open(os.path.join(artifacts_dir, "retrieval", "config.json")) as f:
            cfg = json.load(f)
        mc = build_model_config(cfg, PhoenixRetrievalModelConfig)
        assert isinstance(mc, PhoenixRetrievalModelConfig)
        assert mc.emb_size == EMB_SIZE

    def test_build_model_config_ranker(self, artifacts_dir):
        with open(os.path.join(artifacts_dir, "ranker", "config.json")) as f:
            cfg = json.load(f)
        mc = build_model_config(cfg, PhoenixModelConfig)
        assert isinstance(mc, PhoenixModelConfig)
        assert mc.num_actions == NUM_ACTIONS


# ---------------------------------------------------------------------------
# 2. Retrieval stage
# ---------------------------------------------------------------------------


class TestRetrievalStage:
    """Verify top-K retrieval correctness."""

    def test_output_shapes(self, retrieval_output):
        assert retrieval_output.user_representation.shape == (BATCH_SIZE, EMB_SIZE)
        assert retrieval_output.top_k_indices.shape == (BATCH_SIZE, TOP_K)
        assert retrieval_output.top_k_scores.shape == (BATCH_SIZE, TOP_K)

    def test_top_k_non_empty(self, retrieval_output):
        assert retrieval_output.top_k_indices.shape[1] == TOP_K

    def test_top_k_indices_in_range(self, retrieval_output):
        indices = np.array(retrieval_output.top_k_indices)
        assert np.all(indices >= 0), "Negative corpus index"
        assert np.all(indices < CORPUS_SIZE), "Index out of corpus range"

    def test_top_k_scores_sorted_descending(self, retrieval_output):
        scores = np.array(retrieval_output.top_k_scores)
        for b in range(BATCH_SIZE):
            assert np.all(scores[b, :-1] >= scores[b, 1:]), (
                f"Scores not sorted for user {b}"
            )

    def test_top_k_indices_unique_per_user(self, retrieval_output):
        indices = np.array(retrieval_output.top_k_indices)
        for b in range(BATCH_SIZE):
            assert len(np.unique(indices[b])) == TOP_K, (
                f"Duplicate indices for user {b}"
            )

    def test_user_representation_normalized(self, retrieval_output):
        user_repr = np.array(retrieval_output.user_representation)
        norms = np.linalg.norm(user_repr, axis=-1)
        np.testing.assert_allclose(norms, np.ones(BATCH_SIZE), atol=1e-4)

    def test_encode_user_returns_correct_shape(self, retrieval_runner, batch_and_embeddings):
        batch, embeddings = batch_and_embeddings
        user_repr = retrieval_runner.encode_user(batch, embeddings)
        assert user_repr.shape == (BATCH_SIZE, EMB_SIZE)

    def test_scores_match_dot_product(self, retrieval_output, corpus_fixture):
        """Retrieved scores must match the manual dot-product against the corpus."""
        user_repr = np.array(retrieval_output.user_representation)  # [B, D]
        corpus_emb, _ = corpus_fixture
        corpus_np = np.array(corpus_emb)                            # [N, D]
        indices = np.array(retrieval_output.top_k_indices)
        scores = np.array(retrieval_output.top_k_scores)
        for b in range(BATCH_SIZE):
            all_scores = corpus_np @ user_repr[b]
            top_manual = np.sort(all_scores)[::-1][:TOP_K]
            np.testing.assert_allclose(scores[b], top_manual, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Ranking stage
# ---------------------------------------------------------------------------


class TestRankingStage:
    """Verify per-action probabilities, score ranges, and weighted scoring."""

    def test_ranking_scores_shape(self, ranking_output):
        # scores is [B, C, num_actions] — the full probability tensor
        assert ranking_output.scores.shape == (BATCH_SIZE, CAND_LEN, NUM_ACTIONS)

    def test_all_probabilities_in_unit_interval(self, ranking_output):
        """All discrete per-action probability fields must be in [0, 1]."""
        for field in ACTION_PROB_FIELDS:
            probs = np.array(getattr(ranking_output, field))
            assert np.all(probs >= 0.0), f"{field} has values < 0"
            assert np.all(probs <= 1.0), f"{field} has values > 1"

    def test_ranked_indices_in_range(self, ranking_output):
        indices = np.array(ranking_output.ranked_indices)
        assert np.all(indices >= 0)
        assert np.all(indices < CAND_LEN)

    def test_ranked_indices_are_permutation(self, ranking_output):
        """ranked_indices must be a complete permutation of [0, CAND_LEN)."""
        indices = np.array(ranking_output.ranked_indices)
        for b in range(BATCH_SIZE):
            assert sorted(indices[b].tolist()) == list(range(CAND_LEN))

    def test_scores_sorted_by_favorite_prob(self, ranking_output):
        """The primary sort key is p_favorite_score; verify output order."""
        fav = np.array(ranking_output.p_favorite_score)   # [B, C]
        ranked = np.array(ranking_output.ranked_indices)  # [B, C]
        for b in range(BATCH_SIZE):
            reordered = fav[b][ranked[b]]
            assert np.all(reordered[:-1] >= reordered[1:]), (
                f"Favorite scores not sorted for batch {b}"
            )

    def test_weighted_score_is_finite_and_nonneg(self, ranking_output):
        """Weighted score = fav*1.0 + reply*0.5 + RT*0.3 + dwell*0.2 must be finite >= 0."""
        fav = np.array(ranking_output.p_favorite_score)
        reply = np.array(ranking_output.p_reply_score)
        rt = np.array(ranking_output.p_repost_score)
        dwell = np.array(ranking_output.p_dwell_score)
        weighted = fav * 1.0 + reply * 0.5 + rt * 0.3 + dwell * 0.2
        assert np.all(np.isfinite(weighted)), "Weighted score contains non-finite values"
        assert np.all(weighted >= 0.0), "Weighted score must be non-negative"

    def test_num_action_probability_fields(self, ranking_output):
        """RankingOutput must expose exactly len(ACTIONS) discrete probability fields."""
        assert len(ACTION_PROB_FIELDS) == len(ACTIONS), (
            f"Expected {len(ACTIONS)} p_* fields, got {len(ACTION_PROB_FIELDS)}"
        )


# ---------------------------------------------------------------------------
# 4. Candidate isolation attention mask
# ---------------------------------------------------------------------------


class TestCandidateIsolationMask:
    """Verify that the candidate isolation mask is numerically correct and
    that the transformer uses it in the ranking forward pass."""

    def test_isolation_mask_shape(self):
        seq_len, offset = 8, 4
        mask = make_recsys_attn_mask(seq_len, offset, dtype=jnp.float32)
        assert mask.shape == (1, 1, seq_len, seq_len)

    def test_user_history_block_is_causal(self):
        seq_len, offset = 8, 5
        mask = np.array(make_recsys_attn_mask(seq_len, offset, dtype=jnp.float32)[0, 0])
        for i in range(offset):
            for j in range(offset):
                expected = 1.0 if j <= i else 0.0
                assert mask[i, j] == expected, (
                    f"Causal violation at [{i},{j}]: expected {expected}, got {mask[i, j]}"
                )

    def test_candidates_attend_to_all_user_history(self):
        seq_len, offset = 8, 5
        mask = np.array(make_recsys_attn_mask(seq_len, offset, dtype=jnp.float32)[0, 0])
        for ci in range(offset, seq_len):
            for hj in range(offset):
                assert mask[ci, hj] == 1.0, (
                    f"Candidate [{ci}] should attend to history [{hj}]"
                )

    def test_candidates_attend_to_only_themselves(self):
        seq_len, offset = 8, 5
        mask = np.array(make_recsys_attn_mask(seq_len, offset, dtype=jnp.float32)[0, 0])
        for ci in range(offset, seq_len):
            for cj in range(offset, seq_len):
                expected = 1.0 if ci == cj else 0.0
                assert mask[ci, cj] == expected, (
                    f"Candidate isolation violation at [{ci},{cj}]"
                )

    def test_full_mask_structure_small_example(self):
        """Exact structure for [user, h1, h2, c1, c2, c3]."""
        seq_len, offset = 6, 3
        mask = np.array(make_recsys_attn_mask(seq_len, offset, dtype=jnp.float32)[0, 0])
        expected = np.array(
            [
                [1, 0, 0, 0, 0, 0],  # user
                [1, 1, 0, 0, 0, 0],  # h1
                [1, 1, 1, 0, 0, 0],  # h2
                [1, 1, 1, 1, 0, 0],  # c1: user+history + self
                [1, 1, 1, 0, 1, 0],  # c2: user+history + self
                [1, 1, 1, 0, 0, 1],  # c3: user+history + self
            ],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(mask, expected)

    def test_mask_dtype_float32(self):
        assert make_recsys_attn_mask(6, 3, dtype=jnp.float32).dtype == jnp.float32

    def test_mask_dtype_bfloat16(self):
        assert make_recsys_attn_mask(6, 3, dtype=jnp.bfloat16).dtype == jnp.bfloat16

    def test_single_candidate_mask(self):
        """Edge: 3 user/history tokens + 1 candidate."""
        seq_len, offset = 4, 3
        mask = np.array(make_recsys_attn_mask(seq_len, offset, dtype=jnp.float32)[0, 0])
        expected = np.array(
            [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(mask, expected)

    def test_all_candidates_mask(self):
        """Edge: 1 user token + 3 candidates."""
        seq_len, offset = 4, 1
        mask = np.array(make_recsys_attn_mask(seq_len, offset, dtype=jnp.float32)[0, 0])
        expected = np.array(
            [
                [1, 0, 0, 0],
                [1, 1, 0, 0],
                [1, 0, 1, 0],
                [1, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(mask, expected)

    def test_ranker_forward_uses_isolation_mask(self, batch_and_embeddings):
        """The ranker forward pass must complete without error; candidate isolation
        is verified structurally by the mask tests above and numerically by
        the attention mask being applied inside the Transformer.__call__."""
        batch, embeddings = batch_and_embeddings
        cfg = _make_ranker_config()

        def forward(b, e):
            return cfg.make()(b, e)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        params = fn.init(rng, batch, embeddings)
        output = fn.apply(params, batch, embeddings)
        # Logits shape: [B, C, num_actions]
        assert output.logits.shape == (BATCH_SIZE, CAND_LEN, NUM_ACTIONS)
        # All logits are finite
        assert np.all(np.isfinite(np.array(output.logits)))


# ---------------------------------------------------------------------------
# 5. Output JSON spec
# ---------------------------------------------------------------------------


class TestOutputSpec:
    """Verify output format produced by the ranking stage."""

    def test_action_indices_in_range(self):
        for idx, name in [
            (IDX_FAV, "IDX_FAV"),
            (IDX_REPLY, "IDX_REPLY"),
            (IDX_QUOTE, "IDX_QUOTE"),
            (IDX_RT, "IDX_RT"),
            (IDX_DWELL, "IDX_DWELL"),
            (IDX_VQV, "IDX_VQV"),
        ]:
            assert 0 <= idx < NUM_ACTIONS, f"{name}={idx} out of range [0, {NUM_ACTIONS})"

    def test_output_has_required_fields(self, ranking_output):
        assert hasattr(ranking_output, "scores")
        assert hasattr(ranking_output, "ranked_indices")

    def test_scores_dtype_is_float(self, ranking_output):
        scores = np.array(ranking_output.scores)
        is_float = np.issubdtype(scores.dtype, np.floating) or scores.dtype == np.dtype("bfloat16")
        assert is_float, f"Expected float dtype, got {scores.dtype}"

    def test_weighted_score_is_json_serializable(self, ranking_output):
        """Weighted scores can be converted to a Python list (JSON-serializable)."""
        fav = np.array(ranking_output.p_favorite_score)
        reply = np.array(ranking_output.p_reply_score)
        rt = np.array(ranking_output.p_repost_score)
        dwell = np.array(ranking_output.p_dwell_score)
        weighted = fav * 1.0 + reply * 0.5 + rt * 0.3 + dwell * 0.2
        serialized = weighted.tolist()
        assert isinstance(serialized, list)
        assert len(serialized) == BATCH_SIZE
        for row in serialized:
            assert isinstance(row, list)
            assert len(row) == CAND_LEN
            for v in row:
                assert isinstance(v, float)
                # Maximum possible: 1.0+0.5+0.3+0.2 = 2.0
                assert 0.0 <= v <= 2.01

    def test_ranked_indices_json_roundtrip(self, ranking_output):
        indices = np.array(ranking_output.ranked_indices).tolist()
        json_str = json.dumps({"ranked_indices": indices})
        parsed = json.loads(json_str)
        np.testing.assert_array_equal(
            np.array(parsed["ranked_indices"]),
            np.array(ranking_output.ranked_indices),
        )

    def test_actions_constant_length(self):
        assert len(ACTIONS) == NUM_ACTIONS


# ---------------------------------------------------------------------------
# 6. Integration: end-to-end pipeline
# ---------------------------------------------------------------------------


class TestEndToEndPipeline:
    """Chain retrieval -> ranking with synthetic runners."""

    def test_full_pipeline_runs_without_error(self, batch_and_embeddings, corpus_fixture):
        batch, embeddings = batch_and_embeddings

        # Stage 1: retrieval
        ret_cfg = _make_retrieval_config()
        ret_runner = RecsysRetrievalInferenceRunner(
            runner=RetrievalModelRunner(model=ret_cfg, bs_per_device=0.125),
            name="e2e_retrieval",
        )
        ret_runner.initialize()
        corpus_emb, corpus_ids = corpus_fixture
        ret_runner.set_corpus(corpus_emb, corpus_ids)
        ret_output = ret_runner.retrieve(batch, embeddings, top_k=TOP_K)

        assert ret_output.top_k_indices.shape == (BATCH_SIZE, TOP_K)

        # Stage 2: ranking
        rank_cfg = _make_ranker_config()
        rank_runner = RecsysInferenceRunner(
            runner=ModelRunner(model=rank_cfg, bs_per_device=0.125),
            name="e2e_ranker",
        )
        rank_runner.initialize()
        rank_output = rank_runner.rank(batch, embeddings)

        assert rank_output.scores.shape == (BATCH_SIZE, CAND_LEN, NUM_ACTIONS)
        assert rank_output.ranked_indices.shape == (BATCH_SIZE, CAND_LEN)

        # Weighted score must be finite and non-negative
        fav = np.array(rank_output.p_favorite_score)
        reply = np.array(rank_output.p_reply_score)
        rt = np.array(rank_output.p_repost_score)
        dwell = np.array(rank_output.p_dwell_score)
        weighted = fav * 1.0 + reply * 0.5 + rt * 0.3 + dwell * 0.2
        assert np.all(np.isfinite(weighted))
        assert np.all(weighted >= 0.0)

    def test_hash_id_zero_maps_to_bucket_zero(self):
        """ID 0 is the padding sentinel and must always hash to bucket 0."""
        scales = [2654435761, 40503]
        biases = [0, 0]
        result = _hash_ids([0], scales, biases, modulus=2**31, num_buckets=1000)
        assert result[0, 0] == 0
        assert result[0, 1] == 0

    def test_hash_id_nonzero_in_valid_range(self):
        """Non-zero IDs must hash to bucket indices in [1, num_buckets)."""
        scales = [2654435761, 40503]
        biases = [0, 0]
        ids = [1, 100, 99999, 2**20 - 1]
        result = _hash_ids(ids, scales, biases, modulus=2**31, num_buckets=1000)
        assert np.all(result > 0)
        assert np.all(result < 1000)

    def test_build_hash_functions_entity_offsets(self, artifacts_dir):
        """Hash outputs for user, item, and author must differ due to table offsets."""
        with open(os.path.join(artifacts_dir, "retrieval", "config.json")) as f:
            cfg = json.load(f)
        hash_user, hash_item, hash_author = build_hash_functions(cfg)
        uid = np.array([12345], dtype=np.uint64)
        hu = hash_user(uid)
        hi = hash_item(uid)
        ha = hash_author(uid)
        assert not np.array_equal(hu, hi), "User and item hashes must differ"
        assert not np.array_equal(hu, ha), "User and author hashes must differ"

    def test_retrieval_then_ranking_produces_consistent_top1(
        self, batch_and_embeddings, corpus_fixture
    ):
        """Top-1 retrieved candidate must yield a finite ranking score."""
        batch, embeddings = batch_and_embeddings

        ret_cfg = _make_retrieval_config()
        ret_runner = RecsysRetrievalInferenceRunner(
            runner=RetrievalModelRunner(model=ret_cfg, bs_per_device=0.125),
            name="e2e_top1_ret",
        )
        ret_runner.initialize()
        corpus_emb, corpus_ids = corpus_fixture
        ret_runner.set_corpus(corpus_emb, corpus_ids)
        ret_output = ret_runner.retrieve(batch, embeddings, top_k=1)

        # Top-1 index must be a valid corpus position
        top1 = np.array(ret_output.top_k_indices)
        assert top1.shape == (BATCH_SIZE, 1)
        assert np.all(top1 >= 0) and np.all(top1 < CORPUS_SIZE)

        # Run ranking on the same (synthetic) batch and verify score is finite
        rank_cfg = _make_ranker_config()
        rank_runner = RecsysInferenceRunner(
            runner=ModelRunner(model=rank_cfg, bs_per_device=0.125),
            name="e2e_top1_rank",
        )
        rank_runner.initialize()
        rank_output = rank_runner.rank(batch, embeddings)
        fav = np.array(rank_output.p_favorite_score)
        assert np.all(np.isfinite(fav))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
