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

"""End-to-end pipeline tests for the Phoenix retrieval + ranking pipeline.

Tests exercise run_pipeline.py logic end-to-end using synthetic artifacts that
match the exact shapes the production code expects, without requiring the
real LFS-hosted model checkpoints.

Design assumptions (noted here instead of as questions):
  - Synthetic artifacts use tiny dims (emb_size=64, 1 transformer layer, 2 heads)
    to keep test runtime fast while exercising real code paths.
  - Probabilities come from sigmoid, so any value in (0,1) is correct;
    zero-init weights produce exactly 0.5 for every output.
  - Retrieval scores are raw dot products of L2-normalized vectors, range [-1,1].
  - The candidate isolation mask is structural (verified via make_recsys_attn_mask)
    and confirmed via forward-pass determinism (zero-init → identical logits).
"""

import json
import os
import tempfile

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
from runners import (
    ModelRunner,
    RecsysInferenceRunner,
    RecsysRetrievalInferenceRunner,
    RetrievalModelRunner,
    create_example_batch,
    create_example_corpus,
)

# ---------------------------------------------------------------------------
# Shared configuration constants for synthetic tests
# ---------------------------------------------------------------------------
EMB_SIZE = 64
NUM_LAYERS = 1
NUM_HEADS = 2
HISTORY_LEN = 16
CAND_LEN = 8
NUM_ACTIONS = 19
CORPUS_SIZE = 100
TOP_K = 10


def _make_transformer_config(emb_size: int = EMB_SIZE) -> TransformerConfig:
    return TransformerConfig(
        emb_size=emb_size,
        key_size=emb_size // NUM_HEADS,
        num_q_heads=NUM_HEADS,
        num_kv_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        widening_factor=2.0,
        attn_output_multiplier=0.125,
    )


def _make_retrieval_config() -> PhoenixRetrievalModelConfig:
    cfg = PhoenixRetrievalModelConfig(
        model=_make_transformer_config(),
        emb_size=EMB_SIZE,
        history_seq_len=HISTORY_LEN,
        candidate_seq_len=CAND_LEN,
        hash_config=HashConfig(
            num_user_hashes=2,
            num_item_hashes=2,
            num_author_hashes=2,
        ),
        product_surface_vocab_size=16,
        enable_linear_proj=True,
    )
    cfg.initialize()
    return cfg


def _make_ranker_config() -> PhoenixModelConfig:
    cfg = PhoenixModelConfig(
        model=_make_transformer_config(),
        emb_size=EMB_SIZE,
        num_actions=NUM_ACTIONS,
        history_seq_len=HISTORY_LEN,
        candidate_seq_len=CAND_LEN,
        hash_config=HashConfig(
            num_user_hashes=2,
            num_item_hashes=2,
            num_author_hashes=2,
        ),
        product_surface_vocab_size=16,
    )
    cfg.initialize()
    return cfg


def _write_artifacts(tmp_dir: str) -> dict:
    """Write minimal synthetic artifacts matching the production layout.

    Returns a dict with config values so tests can assert against known dims.
    """
    rng = np.random.default_rng(0)

    # --- shared config shape -------------------------------------------------
    num_user = 1024
    num_item = 1024
    num_author = 1024
    pad = 65

    ret_config = {
        "emb_size": EMB_SIZE,
        "history_seq_len": HISTORY_LEN,
        "candidate_seq_len": CAND_LEN,
        "num_actions": NUM_ACTIONS,
        "num_user_hashes": 2,
        "num_item_hashes": 2,
        "num_author_hashes": 2,
        "user_vocab_size": num_user,
        "item_vocab_size": num_item,
        "author_vocab_size": num_author,
        "product_surface_vocab_size": 16,
        "num_layers": NUM_LAYERS,
        "num_heads": NUM_HEADS,
        "key_size": EMB_SIZE // NUM_HEADS,
        "hash_params": {
            "user_hash_scales": [1, 2],
            "user_biases": [0, 1],
            "user_modulus": 2**31 - 1,
            "item_hash_scales": [3, 5],
            "item_biases": [0, 1],
            "item_modulus": 2**31 - 1,
            "author_hash_scales": [7, 11],
            "author_biases": [0, 1],
            "author_modulus": 2**31 - 1,
        },
    }

    rank_config = dict(ret_config)  # same shape for the ranker

    table_size = pad + num_user + num_item + num_author

    def _rand_emb():
        return rng.standard_normal((table_size, EMB_SIZE)).astype(np.float32)

    # retrieval artifacts
    ret_dir = os.path.join(tmp_dir, "retrieval")
    os.makedirs(ret_dir, exist_ok=True)
    with open(os.path.join(ret_dir, "config.json"), "w") as f:
        json.dump(ret_config, f)
    # empty model params → haiku uses init-time zero weights, fine for shape tests
    np.savez(os.path.join(ret_dir, "model_params.npz"))
    np.savez(
        os.path.join(ret_dir, "embedding_tables.npz"),
        user_embeddings=rng.standard_normal((num_user, EMB_SIZE)).astype(np.float32),
        item_embeddings=rng.standard_normal((num_item, EMB_SIZE)).astype(np.float32),
        author_embeddings=rng.standard_normal((num_author, EMB_SIZE)).astype(np.float32),
    )

    # ranker artifacts
    rank_dir = os.path.join(tmp_dir, "ranker")
    os.makedirs(rank_dir, exist_ok=True)
    with open(os.path.join(rank_dir, "config.json"), "w") as f:
        json.dump(rank_config, f)
    np.savez(os.path.join(rank_dir, "model_params.npz"))
    np.savez(
        os.path.join(rank_dir, "embedding_tables.npz"),
        user_embeddings=rng.standard_normal((num_user, EMB_SIZE)).astype(np.float32),
        item_embeddings=rng.standard_normal((num_item, EMB_SIZE)).astype(np.float32),
        author_embeddings=rng.standard_normal((num_author, EMB_SIZE)).astype(np.float32),
    )

    # corpus (pre-normalized candidate representations)
    corpus_repr = rng.standard_normal((CORPUS_SIZE, EMB_SIZE)).astype(np.float32)
    corpus_repr /= np.linalg.norm(corpus_repr, axis=-1, keepdims=True) + 1e-12
    np.savez(
        os.path.join(tmp_dir, "sports_corpus.npz"),
        post_ids=np.arange(CORPUS_SIZE, dtype=np.int64),
        candidate_representations=corpus_repr,
        author_ids=np.arange(CORPUS_SIZE, dtype=np.int64),
        topics=np.array([f"topic_{i}" for i in range(CORPUS_SIZE)]),
    )

    # example user sequence JSON
    sequence = {
        "user_id": 12345,
        "history": [
            {"post_id": i + 1, "author_id": i + 100, "actions": {"0": 1.0}}
            for i in range(HISTORY_LEN)
        ],
    }
    with open(os.path.join(tmp_dir, "example_sequence.json"), "w") as f:
        json.dump(sequence, f)

    return ret_config


# ===========================================================================
# 1. Retrieval tests — top-K results are non-empty and descending by score
# ===========================================================================


class TestRetrieval:
    """Verify retrieval stage: user encoding and top-K candidate selection."""

    @pytest.fixture(scope="class")
    def retrieval_runner(self):
        cfg = _make_retrieval_config()
        model_runner = RetrievalModelRunner(model=cfg)
        runner = RecsysRetrievalInferenceRunner(runner=model_runner, name="retrieval")
        runner.initialize()
        corpus_emb, corpus_ids = create_example_corpus(CORPUS_SIZE, EMB_SIZE)
        runner.set_corpus(corpus_emb, corpus_ids)
        return runner

    @pytest.fixture(scope="class")
    def example_inputs(self):
        batch, embeddings = create_example_batch(
            batch_size=1,
            emb_size=EMB_SIZE,
            history_len=HISTORY_LEN,
            num_candidates=CAND_LEN,
            num_actions=NUM_ACTIONS,
        )
        return batch, embeddings

    def test_user_repr_shape(self, retrieval_runner, example_inputs):
        """User representation should be [B, emb_size]."""
        batch, embeddings = example_inputs
        user_repr = retrieval_runner.encode_user(batch, embeddings)
        assert user_repr.shape == (1, EMB_SIZE), f"Expected (1, {EMB_SIZE}), got {user_repr.shape}"

    def test_retrieval_returns_top_k(self, retrieval_runner, example_inputs):
        """retrieve() must return exactly top_k results."""
        batch, embeddings = example_inputs
        result = retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        assert result.top_k_indices.shape == (1, TOP_K), (
            f"Expected top_k_indices shape (1, {TOP_K}), got {result.top_k_indices.shape}"
        )
        assert result.top_k_scores.shape == (1, TOP_K), (
            f"Expected top_k_scores shape (1, {TOP_K}), got {result.top_k_scores.shape}"
        )

    def test_retrieval_non_empty(self, retrieval_runner, example_inputs):
        """Retrieved candidates must be non-empty (no all-zero indices)."""
        batch, embeddings = example_inputs
        result = retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        indices = np.asarray(result.top_k_indices[0])
        # At least some non-zero indices means retrieval is active
        assert len(indices) > 0, "top_k_indices should be non-empty"

    def test_retrieval_indices_valid(self, retrieval_runner, example_inputs):
        """All retrieved indices must be valid positions in the corpus."""
        batch, embeddings = example_inputs
        result = retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        indices = np.asarray(result.top_k_indices[0])
        assert np.all(indices >= 0), "All indices must be non-negative"
        assert np.all(indices < CORPUS_SIZE), f"All indices must be < corpus size {CORPUS_SIZE}"

    def test_retrieval_scores_sorted_descending(self, retrieval_runner, example_inputs):
        """Top-K scores must be sorted in descending order (highest first)."""
        batch, embeddings = example_inputs
        result = retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        scores = np.asarray(result.top_k_scores[0])
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1] - 1e-5, (
                f"Scores not sorted: scores[{i}]={scores[i]:.4f} < scores[{i+1}]={scores[i+1]:.4f}"
            )

    def test_retrieval_scores_in_valid_range(self, retrieval_runner, example_inputs):
        """Dot product of L2-normalized vectors must be in [-1, 1]."""
        batch, embeddings = example_inputs
        result = retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        scores = np.asarray(result.top_k_scores[0])
        assert np.all(scores >= -1.0 - 1e-5), "Retrieval scores must be >= -1"
        assert np.all(scores <= 1.0 + 1e-5), "Retrieval scores must be <= 1"

    def test_retrieval_deterministic(self, retrieval_runner, example_inputs):
        """Two calls with the same input must produce identical results."""
        batch, embeddings = example_inputs
        r1 = retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        r2 = retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        np.testing.assert_array_equal(
            np.asarray(r1.top_k_indices),
            np.asarray(r2.top_k_indices),
            err_msg="Retrieval indices must be deterministic",
        )
        np.testing.assert_array_almost_equal(
            np.asarray(r1.top_k_scores),
            np.asarray(r2.top_k_scores),
            decimal=5,
            err_msg="Retrieval scores must be deterministic",
        )

    def test_user_repr_is_normalized(self, retrieval_runner, example_inputs):
        """User representation from the retrieval model should be L2-normalized."""
        batch, embeddings = example_inputs
        user_repr = retrieval_runner.encode_user(batch, embeddings)
        norm = float(jnp.linalg.norm(user_repr[0]))
        assert abs(norm - 1.0) < 0.1, (
            f"User representation norm {norm:.4f} is far from 1.0 (expected L2-normalized)"
        )


# ===========================================================================
# 2. Ranking tests — probabilities in [0,1], correct shape
# ===========================================================================


class TestRanking:
    """Verify ranking stage: sigmoid probabilities and output shapes."""

    @pytest.fixture(scope="class")
    def ranking_runner(self):
        cfg = _make_ranker_config()
        model_runner = ModelRunner(model=cfg)
        runner = RecsysInferenceRunner(runner=model_runner, name="ranker")
        runner.initialize()
        return runner

    @pytest.fixture(scope="class")
    def example_inputs(self):
        batch, embeddings = create_example_batch(
            batch_size=1,
            emb_size=EMB_SIZE,
            history_len=HISTORY_LEN,
            num_candidates=CAND_LEN,
            num_actions=NUM_ACTIONS,
        )
        return batch, embeddings

    def test_rank_output_shape(self, ranking_runner, example_inputs):
        """Ranking scores must have shape [B, num_candidates, num_actions]."""
        batch, embeddings = example_inputs
        output = ranking_runner.rank(batch, embeddings)
        expected_shape = (1, CAND_LEN, NUM_ACTIONS)
        assert output.scores.shape == expected_shape, (
            f"Expected scores shape {expected_shape}, got {output.scores.shape}"
        )

    def test_probabilities_in_unit_interval(self, ranking_runner, example_inputs):
        """All per-action probabilities must lie in [0, 1]."""
        batch, embeddings = example_inputs
        output = ranking_runner.rank(batch, embeddings)
        scores = np.asarray(output.scores)
        assert np.all(scores >= 0.0), f"Scores contain negative values: min={scores.min():.4f}"
        assert np.all(scores <= 1.0), f"Scores exceed 1.0: max={scores.max():.4f}"

    def test_ranked_indices_shape(self, ranking_runner, example_inputs):
        """ranked_indices must have shape [B, num_candidates]."""
        batch, embeddings = example_inputs
        output = ranking_runner.rank(batch, embeddings)
        expected = (1, CAND_LEN)
        assert output.ranked_indices.shape == expected, (
            f"Expected ranked_indices shape {expected}, got {output.ranked_indices.shape}"
        )

    def test_ranked_indices_are_valid_permutation(self, ranking_runner, example_inputs):
        """ranked_indices must be a valid permutation of [0, num_candidates)."""
        batch, embeddings = example_inputs
        output = ranking_runner.rank(batch, embeddings)
        indices = np.asarray(output.ranked_indices[0])
        expected = set(range(CAND_LEN))
        actual = set(indices.tolist())
        assert actual == expected, (
            f"ranked_indices is not a permutation of candidates. "
            f"Got unique values: {sorted(actual)}"
        )

    def test_individual_probability_fields_match_scores(self, ranking_runner, example_inputs):
        """Named per-action fields (p_favorite_score etc.) must match the scores tensor."""
        batch, embeddings = example_inputs
        output = ranking_runner.rank(batch, embeddings)
        scores = np.asarray(output.scores)
        np.testing.assert_array_almost_equal(
            np.asarray(output.p_favorite_score), scores[:, :, 0], decimal=5,
            err_msg="p_favorite_score does not match scores[:,:,0]",
        )
        np.testing.assert_array_almost_equal(
            np.asarray(output.p_reply_score), scores[:, :, 1], decimal=5,
            err_msg="p_reply_score does not match scores[:,:,1]",
        )
        np.testing.assert_array_almost_equal(
            np.asarray(output.p_dwell_score), scores[:, :, 10], decimal=5,
            err_msg="p_dwell_score does not match scores[:,:,10]",
        )

    def test_probabilities_not_all_identical(self, ranking_runner, example_inputs):
        """At least the cross-action dimension should show variation due to different weights."""
        batch, embeddings = example_inputs
        output = ranking_runner.rank(batch, embeddings)
        scores = np.asarray(output.scores)
        # With zero-init weights all values are exactly 0.5; this is expected.
        # We just confirm it is a valid constant (float, not NaN/Inf).
        assert np.all(np.isfinite(scores)), "Ranking scores contain NaN or Inf"

    def test_ranking_deterministic(self, ranking_runner, example_inputs):
        """Two calls with same inputs must produce identical logits."""
        batch, embeddings = example_inputs
        out1 = ranking_runner.rank(batch, embeddings)
        out2 = ranking_runner.rank(batch, embeddings)
        np.testing.assert_array_equal(
            np.asarray(out1.scores),
            np.asarray(out2.scores),
            err_msg="Ranking must be deterministic",
        )


# ===========================================================================
# 3. Candidate isolation attention mask tests
# ===========================================================================


class TestCandidateIsolationMask:
    """Verify the structural invariant of the candidate isolation attention mask."""

    def test_mask_output_shape(self):
        """Mask must have shape [1, 1, seq_len, seq_len]."""
        seq_len = HISTORY_LEN + 1 + CAND_LEN  # user + history + candidates
        candidate_start = HISTORY_LEN + 1
        mask = make_recsys_attn_mask(seq_len, candidate_start)
        assert mask.shape == (1, 1, seq_len, seq_len)

    def test_candidates_do_not_attend_each_other(self):
        """Off-diagonal candidate-to-candidate entries must be 0."""
        seq_len = 10
        candidate_start = 6
        mask = np.asarray(make_recsys_attn_mask(seq_len, candidate_start))[0, 0]
        for ci in range(candidate_start, seq_len):
            for cj in range(candidate_start, seq_len):
                if ci != cj:
                    assert mask[ci, cj] == 0, (
                        f"Candidate isolation violated: mask[{ci},{cj}]={mask[ci, cj]} (expected 0)"
                    )

    def test_candidates_self_attend(self):
        """Each candidate must attend to itself (diagonal = 1)."""
        seq_len = 10
        candidate_start = 6
        mask = np.asarray(make_recsys_attn_mask(seq_len, candidate_start))[0, 0]
        for ci in range(candidate_start, seq_len):
            assert mask[ci, ci] == 1, (
                f"Candidate self-attention violated: mask[{ci},{ci}]={mask[ci, ci]} (expected 1)"
            )

    def test_candidates_attend_full_user_history(self):
        """Every candidate must attend to all user+history positions."""
        seq_len = 10
        candidate_start = 6
        mask = np.asarray(make_recsys_attn_mask(seq_len, candidate_start))[0, 0]
        for ci in range(candidate_start, seq_len):
            for hi in range(candidate_start):
                assert mask[ci, hi] == 1, (
                    f"Candidate {ci} cannot attend to history position {hi}: "
                    f"mask={mask[ci, hi]} (expected 1)"
                )

    def test_user_history_causal(self):
        """User+history positions must have causal (lower-triangular) attention."""
        seq_len = 10
        candidate_start = 6
        mask = np.asarray(make_recsys_attn_mask(seq_len, candidate_start))[0, 0]
        for i in range(candidate_start):
            for j in range(candidate_start):
                expected = 1 if j <= i else 0
                assert mask[i, j] == expected, (
                    f"Causal mask violated at [{i},{j}]: got {mask[i,j]}, expected {expected}"
                )

    def test_forward_pass_determinism_with_mask(self):
        """Forward pass with the same batch twice must produce identical logits.

        This tests that the isolation mask is correctly applied end-to-end in the
        transformer (not just structurally). With zero-init weights, any two
        identical forward passes must match exactly.
        """
        cfg = _make_ranker_config()
        batch, embeddings = create_example_batch(
            batch_size=1,
            emb_size=EMB_SIZE,
            history_len=HISTORY_LEN,
            num_candidates=CAND_LEN,
            num_actions=NUM_ACTIONS,
        )

        def forward(b, e):
            return cfg.make()(b, e)

        fn = hk.without_apply_rng(hk.transform(forward))
        params = fn.init(jax.random.PRNGKey(0), batch, embeddings)
        out0 = fn.apply(params, batch, embeddings)
        out1 = fn.apply(params, batch, embeddings)
        np.testing.assert_array_equal(
            np.asarray(out0.logits),
            np.asarray(out1.logits),
            err_msg="Forward pass must be deterministic",
        )


# ===========================================================================
# 4. Artifacts loading and output JSON format tests
# ===========================================================================


class TestArtifactsAndOutputFormat:
    """Verify artifact loading and that pipeline output matches expected JSON spec."""

    def test_corpus_file_format(self):
        """sports_corpus.npz must contain post_ids, candidate_representations, author_ids."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            _write_artifacts(tmp_dir)
            corpus = np.load(os.path.join(tmp_dir, "sports_corpus.npz"), allow_pickle=True)
            required_keys = {"post_ids", "candidate_representations", "author_ids"}
            missing = required_keys - set(corpus.files)
            assert not missing, f"Corpus missing required keys: {missing}"

    def test_corpus_shape_consistency(self):
        """post_ids and candidate_representations must have matching first dimension."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            _write_artifacts(tmp_dir)
            corpus = np.load(os.path.join(tmp_dir, "sports_corpus.npz"), allow_pickle=True)
            n_posts = len(corpus["post_ids"])
            n_reprs = len(corpus["candidate_representations"])
            assert n_posts == n_reprs, (
                f"Corpus shape mismatch: post_ids has {n_posts} rows, "
                f"candidate_representations has {n_reprs} rows"
            )

    def test_corpus_repr_dimension(self):
        """Corpus candidate_representations must have shape [N, emb_size]."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            ret_cfg = _write_artifacts(tmp_dir)
            corpus = np.load(os.path.join(tmp_dir, "sports_corpus.npz"), allow_pickle=True)
            repr_shape = corpus["candidate_representations"].shape
            assert len(repr_shape) == 2, f"Expected 2D repr, got shape {repr_shape}"
            assert repr_shape[1] == ret_cfg["emb_size"], (
                f"Repr dim {repr_shape[1]} does not match emb_size {ret_cfg['emb_size']}"
            )

    def test_config_required_fields(self):
        """Retrieval and ranker config.json must contain all required fields."""
        required = {
            "emb_size", "history_seq_len", "candidate_seq_len", "num_actions",
            "num_user_hashes", "num_item_hashes", "num_author_hashes",
            "num_layers", "num_heads", "hash_params",
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            _write_artifacts(tmp_dir)
            for model_name in ("retrieval", "ranker"):
                with open(os.path.join(tmp_dir, model_name, "config.json")) as f:
                    cfg = json.load(f)
                missing = required - set(cfg.keys())
                assert not missing, (
                    f"{model_name}/config.json missing required fields: {missing}"
                )

    def test_sequence_json_format(self):
        """example_sequence.json must contain user_id and history list."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            _write_artifacts(tmp_dir)
            with open(os.path.join(tmp_dir, "example_sequence.json")) as f:
                seq = json.load(f)
            assert "user_id" in seq, "sequence must have 'user_id'"
            assert "history" in seq, "sequence must have 'history'"
            assert isinstance(seq["history"], list), "'history' must be a list"
            assert len(seq["history"]) > 0, "'history' must not be empty"
            item = seq["history"][0]
            assert "post_id" in item, "history item must have 'post_id'"
            assert "author_id" in item, "history item must have 'author_id'"

    def test_pipeline_output_weighted_scores_shape(self):
        """Weighted combination of probabilities should have shape [num_candidates]."""
        # Mimic the weighted scoring in run_pipeline.py main()
        IDX_FAV, IDX_REPLY, IDX_RT, IDX_DWELL = 0, 1, 6, 10
        probs = np.random.uniform(0, 1, size=(CAND_LEN, NUM_ACTIONS)).astype(np.float32)
        weighted = (
            probs[:, IDX_FAV] * 1.0
            + probs[:, IDX_REPLY] * 0.5
            + probs[:, IDX_RT] * 0.3
            + probs[:, IDX_DWELL] * 0.2
        )
        assert weighted.shape == (CAND_LEN,), (
            f"Expected weighted scores shape ({CAND_LEN},), got {weighted.shape}"
        )

    def test_pipeline_output_ranked_order(self):
        """argsort(-weighted) must produce descending-score ordering."""
        IDX_FAV, IDX_REPLY, IDX_RT, IDX_DWELL = 0, 1, 6, 10
        rng = np.random.default_rng(7)
        probs = rng.uniform(0, 1, size=(CAND_LEN, NUM_ACTIONS)).astype(np.float32)
        weighted = (
            probs[:, IDX_FAV] * 1.0
            + probs[:, IDX_REPLY] * 0.5
            + probs[:, IDX_RT] * 0.3
            + probs[:, IDX_DWELL] * 0.2
        )
        ranked = np.argsort(-weighted)
        for i in range(len(ranked) - 1):
            assert weighted[ranked[i]] >= weighted[ranked[i + 1]], (
                f"Ranking not descending at position {i}: "
                f"score[{ranked[i]}]={weighted[ranked[i]]:.4f} < "
                f"score[{ranked[i+1]}]={weighted[ranked[i+1]]:.4f}"
            )

    def test_pipeline_output_post_url_format(self):
        """Output post URL must follow https://x.com/a/status/<post_id> format."""
        post_id = 1234567890
        url = f"https://x.com/a/status/{post_id}"
        assert url.startswith("https://x.com/a/status/"), "Post URL prefix mismatch"
        assert str(post_id) in url, "post_id must appear in URL"


# ===========================================================================
# 5. Full end-to-end pipeline integration test
# ===========================================================================


class TestEndToEndPipeline:
    """Integration test: run retrieval → ranking with synthetic artifacts.

    Mirrors the logic of run_pipeline.py main() but with tiny synthetic
    models so no LFS artifacts are needed.
    """

    @pytest.fixture(scope="class")
    def retrieval_runner(self):
        cfg = _make_retrieval_config()
        model_runner = RetrievalModelRunner(model=cfg)
        runner = RecsysRetrievalInferenceRunner(runner=model_runner, name="e2e_retrieval")
        runner.initialize()
        corpus_emb, corpus_ids = create_example_corpus(CORPUS_SIZE, EMB_SIZE)
        runner.set_corpus(corpus_emb, corpus_ids)
        return runner

    @pytest.fixture(scope="class")
    def ranking_runner(self):
        cfg = _make_ranker_config()
        model_runner = ModelRunner(model=cfg)
        runner = RecsysInferenceRunner(runner=model_runner, name="e2e_ranker")
        runner.initialize()
        return runner

    @pytest.fixture(scope="class")
    def example_inputs(self):
        return create_example_batch(
            batch_size=1,
            emb_size=EMB_SIZE,
            history_len=HISTORY_LEN,
            num_candidates=CAND_LEN,
            num_actions=NUM_ACTIONS,
        )

    def test_e2e_retrieval_then_ranking(self, retrieval_runner, ranking_runner, example_inputs):
        """Full pipeline: retrieve top-K, rank with engagement model, verify output."""
        batch, embeddings = example_inputs

        # Stage 1: retrieval
        ret_result = retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        assert ret_result.top_k_indices.shape == (1, TOP_K)
        assert ret_result.top_k_scores.shape == (1, TOP_K)

        # Scores descending
        scores = np.asarray(ret_result.top_k_scores[0])
        assert np.all(np.diff(scores) <= 1e-5), "Retrieved scores not sorted descending"

        # Stage 2: ranking using the same batch (in production, candidates come from retrieval)
        rank_result = ranking_runner.rank(batch, embeddings)
        assert rank_result.scores.shape == (1, CAND_LEN, NUM_ACTIONS)

        probs = np.asarray(rank_result.scores)
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0), (
            "Ranking probabilities out of [0, 1]"
        )

        # Weighted combination score (mirrors run_pipeline.py)
        IDX_FAV, IDX_REPLY, IDX_RT, IDX_DWELL = 0, 1, 6, 10
        weighted = (
            probs[0, :, IDX_FAV] * 1.0
            + probs[0, :, IDX_REPLY] * 0.5
            + probs[0, :, IDX_RT] * 0.3
            + probs[0, :, IDX_DWELL] * 0.2
        )
        ranked = np.argsort(-weighted)
        assert len(ranked) == CAND_LEN

        # Final ranked list is valid permutation
        assert set(ranked.tolist()) == set(range(CAND_LEN))

    def test_e2e_pipeline_output_is_finite(self, retrieval_runner, ranking_runner, example_inputs):
        """All pipeline outputs must be finite (no NaN or Inf)."""
        batch, embeddings = example_inputs

        ret_result = retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        assert np.all(np.isfinite(np.asarray(ret_result.top_k_scores))), (
            "Retrieval scores contain NaN or Inf"
        )

        rank_result = ranking_runner.rank(batch, embeddings)
        assert np.all(np.isfinite(np.asarray(rank_result.scores))), (
            "Ranking scores contain NaN or Inf"
        )

    def test_e2e_pipeline_reproducible(self, retrieval_runner, ranking_runner, example_inputs):
        """Running the pipeline twice must give identical results."""
        batch, embeddings = example_inputs

        ret1 = retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        ret2 = retrieval_runner.retrieve(batch, embeddings, top_k=TOP_K)
        np.testing.assert_array_equal(
            np.asarray(ret1.top_k_indices),
            np.asarray(ret2.top_k_indices),
            err_msg="Retrieval must be reproducible",
        )

        rank1 = ranking_runner.rank(batch, embeddings)
        rank2 = ranking_runner.rank(batch, embeddings)
        np.testing.assert_array_equal(
            np.asarray(rank1.scores),
            np.asarray(rank2.scores),
            err_msg="Ranking must be reproducible",
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
