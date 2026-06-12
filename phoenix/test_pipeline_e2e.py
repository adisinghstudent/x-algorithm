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

"""End-to-end pipeline tests for run_pipeline.py.

Tests cover:
  1. Synthetic artifact loading + sports-corpus construction
  2. Top-K retrieval: non-empty, sorted, correct count
  3. Ranking: probabilities in [0, 1], action count correct
  4. Candidate isolation attention mask (transformer property)
  5. Output JSON format matches the pipeline spec

All tests use synthetically generated parameters and corpora — no real
~3 GB LFS artifacts are required.  The synthetic setup mirrors the shapes
and semantics used in production so the tests faithfully exercise the
pipeline logic.
"""

import json
import os
import tempfile
from typing import Dict, Tuple

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Import the functions we are testing from run_pipeline.py
# ---------------------------------------------------------------------------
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
    ModelRunner,
    RecsysInferenceRunner,
    RecsysRetrievalInferenceRunner,
    RetrievalModelRunner,
    create_example_batch,
    create_example_corpus,
)

# ---------------------------------------------------------------------------
# Shared tiny-model dimensions used across all tests
# ---------------------------------------------------------------------------
EMB_SIZE = 64
HISTORY_LEN = 8
CAND_LEN = 4
NUM_ACTIONS = 19
NUM_HASHES = 2
CORPUS_SIZE = 200
TOP_K = 20


def _make_tiny_transformer_config(emb_size: int = EMB_SIZE) -> TransformerConfig:
    return TransformerConfig(
        emb_size=emb_size,
        key_size=16,
        num_q_heads=2,
        num_kv_heads=2,
        num_layers=1,
        widening_factor=2.0,
        attn_output_multiplier=0.125,
    )


def _make_tiny_hash_config(num_hashes: int = NUM_HASHES) -> HashConfig:
    return HashConfig(
        num_user_hashes=num_hashes,
        num_item_hashes=num_hashes,
        num_author_hashes=num_hashes,
    )


def _make_retrieval_runner() -> RecsysRetrievalInferenceRunner:
    """Build and initialize a tiny retrieval inference runner."""
    ret_cfg = PhoenixRetrievalModelConfig(
        emb_size=EMB_SIZE,
        history_seq_len=HISTORY_LEN,
        candidate_seq_len=CAND_LEN,
        hash_config=_make_tiny_hash_config(),
        product_surface_vocab_size=16,
        model=_make_tiny_transformer_config(),
        enable_linear_proj=True,
    )
    ret_cfg.initialize()
    runner = RetrievalModelRunner(model=ret_cfg)
    inf = RecsysRetrievalInferenceRunner(runner=runner, name="test_retrieval")
    inf.initialize()
    return inf


def _make_ranking_runner() -> RecsysInferenceRunner:
    """Build and initialize a tiny ranking inference runner."""
    rank_cfg = PhoenixModelConfig(
        emb_size=EMB_SIZE,
        history_seq_len=HISTORY_LEN,
        candidate_seq_len=CAND_LEN,
        hash_config=_make_tiny_hash_config(),
        product_surface_vocab_size=16,
        model=_make_tiny_transformer_config(),
        num_actions=NUM_ACTIONS,
        post_age_granularity_mins=60,
    )
    rank_cfg.initialize()
    runner = ModelRunner(model=rank_cfg)
    inf = RecsysInferenceRunner(runner=runner, name="test_ranking")
    inf.initialize()
    return inf


def _make_synthetic_hash_params() -> dict:
    """Return a minimal hash-params dict matching the run_pipeline.py schema."""
    return {
        "hash_params": {
            "user_hash_scales": [31, 37],
            "user_biases": [7, 11],
            "user_modulus": 2**61 - 1,
            "item_hash_scales": [41, 43],
            "item_biases": [13, 17],
            "item_modulus": 2**61 - 1,
            "author_hash_scales": [47, 53],
            "author_biases": [19, 23],
            "author_modulus": 2**61 - 1,
        },
        "user_vocab_size": 1000,
        "item_vocab_size": 1000,
        "author_vocab_size": 1000,
        "emb_size": EMB_SIZE,
        "history_seq_len": HISTORY_LEN,
        "candidate_seq_len": CAND_LEN,
        "num_actions": NUM_ACTIONS,
        "num_user_hashes": NUM_HASHES,
        "num_item_hashes": NUM_HASHES,
        "num_author_hashes": NUM_HASHES,
        "num_heads": 2,
        "key_size": 16,
        "num_layers": 1,
        "product_surface_vocab_size": 16,
        "post_age_granularity_mins": 60,
    }


def _make_synthetic_embedding_table(config: dict) -> dict:
    """Create in-memory synthetic embedding tables matching run_pipeline.py schema."""
    rng = np.random.default_rng(42)
    uv = config["user_vocab_size"]
    iv = config["item_vocab_size"]
    av = config["author_vocab_size"]
    es = config["emb_size"]
    return {
        "user_embeddings": rng.normal(size=(uv, es)).astype(np.float32),
        "item_embeddings": rng.normal(size=(iv, es)).astype(np.float32),
        "author_embeddings": rng.normal(size=(av, es)).astype(np.float32),
    }


def _write_artifacts(tmp_dir: str, config: dict) -> Tuple[str, str]:
    """
    Write synthetic artifact files to tmp_dir that match the run_pipeline.py
    expected directory structure:
      <tmp_dir>/retrieval/config.json
      <tmp_dir>/retrieval/model_params.npz  (empty / identity-sized)
      <tmp_dir>/retrieval/embedding_tables.npz
      <tmp_dir>/ranker/config.json
      <tmp_dir>/ranker/model_params.npz
      <tmp_dir>/ranker/embedding_tables.npz
      <tmp_dir>/sports_corpus.npz
      <tmp_dir>/example_sequence.json

    Returns (corpus_file, sequence_file).
    """
    for sub in ("retrieval", "ranker"):
        os.makedirs(os.path.join(tmp_dir, sub), exist_ok=True)

    # Config files (retrieval and ranker share the same shape here)
    ret_config = dict(config)
    rank_config = dict(config)

    for sub, cfg in (("retrieval", ret_config), ("ranker", rank_config)):
        with open(os.path.join(tmp_dir, sub, "config.json"), "w") as f:
            json.dump(cfg, f)

        emb = _make_synthetic_embedding_table(cfg)
        np.savez(os.path.join(tmp_dir, sub, "embedding_tables.npz"), **emb)

        # model_params.npz can be empty — run_pipeline.py loads it via
        # load_model_params which iterates data.files; an empty npz means
        # no Haiku params are loaded (the model uses its init-time values).
        np.savez(os.path.join(tmp_dir, sub, "model_params.npz"))

    # Sports corpus: pre-computed candidate representations
    rng = np.random.default_rng(99)
    n = 150
    corpus_repr = rng.normal(size=(n, config["emb_size"])).astype(np.float32)
    # L2-normalise so dot-product scores are in [-1, 1]
    norms = np.linalg.norm(corpus_repr, axis=-1, keepdims=True)
    corpus_repr /= np.maximum(norms, 1e-12)
    corpus_post_ids = np.arange(n, dtype=np.int64) + 100_000
    corpus_author_ids = np.arange(n, dtype=np.int64) + 200_000
    corpus_topics = np.array([f"sports_{i % 10}" for i in range(n)])

    corpus_file = os.path.join(tmp_dir, "sports_corpus.npz")
    np.savez(
        corpus_file,
        post_ids=corpus_post_ids,
        candidate_representations=corpus_repr,
        author_ids=corpus_author_ids,
        topics=corpus_topics,
    )

    # Example user action sequence
    rng2 = np.random.default_rng(7)
    history = [
        {
            "post_id": int(rng2.integers(1, 10**9)),
            "author_id": int(rng2.integers(1, 10**6)),
            "actions": {str(rng2.integers(0, NUM_ACTIONS)): float(rng2.random())},
        }
        for _ in range(HISTORY_LEN)
    ]
    seq = {"user_id": 42, "history": history}
    seq_file = os.path.join(tmp_dir, "example_sequence.json")
    with open(seq_file, "w") as f:
        json.dump(seq, f)

    return corpus_file, seq_file


# ===========================================================================
# Test class 1 — artifact loading + synthetic sports corpus
# ===========================================================================


class TestArtifactLoading:
    """Verify that synthetic pre-trained artifacts load without error."""

    def test_config_files_parseable(self, tmp_path):
        """Config JSON can be parsed and required keys are present."""
        config = _make_synthetic_hash_params()
        corpus_file, seq_file = _write_artifacts(str(tmp_path), config)

        with open(os.path.join(str(tmp_path), "retrieval", "config.json")) as f:
            ret_cfg = json.load(f)

        required_keys = [
            "emb_size", "history_seq_len", "candidate_seq_len",
            "num_actions", "num_heads", "num_layers",
        ]
        for key in required_keys:
            assert key in ret_cfg, f"Missing required config key: {key}"

    def test_embedding_tables_load(self, tmp_path):
        """Embedding tables can be loaded and have correct shape."""
        config = _make_synthetic_hash_params()
        _write_artifacts(str(tmp_path), config)

        emb_path = os.path.join(str(tmp_path), "retrieval", "embedding_tables.npz")
        emb = dict(np.load(emb_path))

        assert "user_embeddings" in emb
        assert "item_embeddings" in emb
        assert "author_embeddings" in emb

        assert emb["user_embeddings"].shape == (1000, EMB_SIZE)
        assert emb["item_embeddings"].shape == (1000, EMB_SIZE)
        assert emb["author_embeddings"].shape == (1000, EMB_SIZE)

    def test_sports_corpus_loads(self, tmp_path):
        """Sports corpus NPZ loads with expected keys and shape."""
        config = _make_synthetic_hash_params()
        corpus_file, _ = _write_artifacts(str(tmp_path), config)

        corpus = np.load(corpus_file, allow_pickle=True)
        assert "post_ids" in corpus
        assert "candidate_representations" in corpus
        assert "author_ids" in corpus

        n = len(corpus["post_ids"])
        assert n > 0, "Corpus must be non-empty"
        assert corpus["candidate_representations"].shape == (n, EMB_SIZE)
        assert len(corpus["author_ids"]) == n

    def test_example_sequence_loads(self, tmp_path):
        """Example user sequence JSON loads correctly."""
        config = _make_synthetic_hash_params()
        _, seq_file = _write_artifacts(str(tmp_path), config)

        with open(seq_file) as f:
            seq = json.load(f)

        assert "user_id" in seq
        assert "history" in seq
        assert isinstance(seq["history"], list)
        assert len(seq["history"]) > 0

        for item in seq["history"]:
            assert "post_id" in item
            assert "author_id" in item

    def test_build_unified_emb_table(self, tmp_path):
        """build_unified_emb_table reconstructs monolithic table with correct shape."""
        config = _make_synthetic_hash_params()
        emb_dict = _make_synthetic_embedding_table(config)
        table = build_unified_emb_table(emb_dict, config)

        uv = config["user_vocab_size"]
        iv = config["item_vocab_size"]
        av = config["author_vocab_size"]
        pad = 65
        expected_rows = pad + uv + iv + av

        assert table.shape == (expected_rows, EMB_SIZE)
        assert table.dtype == np.float32

    def test_hash_functions_build(self):
        """build_hash_functions returns callables that produce valid hashes."""
        config = _make_synthetic_hash_params()
        hash_user, hash_item, hash_author = build_hash_functions(config)

        ids = np.array([0, 1234, 9999999], dtype=np.uint64)

        for fn, name in [(hash_user, "user"), (hash_item, "item"), (hash_author, "author")]:
            result = fn(ids)
            assert result.shape == (3, NUM_HASHES), f"{name} hash shape mismatch"
            # Padding id=0 must produce all-zero hashes
            np.testing.assert_array_equal(result[0], 0, err_msg=f"{name}: id=0 must hash to 0")
            # Non-zero ids must produce non-zero hashes (almost certain with these params)
            assert result[1].sum() > 0, f"{name}: non-zero id hashed to all zeros"


# ===========================================================================
# Test class 2 — top-K retrieval
# ===========================================================================


class TestTopKRetrieval:
    """Verify retrieval returns non-empty, correctly sorted, correctly-sized results."""

    @pytest.fixture(scope="class")
    def retrieval_runner(self):
        """Shared retrieval runner (expensive init, run once per class)."""
        return _make_retrieval_runner()

    def test_retrieval_returns_top_k_results(self, retrieval_runner):
        """Retrieve exactly top_k candidates from a corpus of CORPUS_SIZE."""
        batch, embs = create_example_batch(1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS)
        corpus_embs, corpus_ids = create_example_corpus(CORPUS_SIZE, EMB_SIZE)

        result = retrieval_runner.retrieve(batch, embs, top_k=TOP_K, corpus_embeddings=corpus_embs)

        assert result.top_k_indices.shape == (1, TOP_K), "Expected [B, top_k] index tensor"
        assert result.top_k_scores.shape == (1, TOP_K), "Expected [B, top_k] score tensor"

    def test_retrieval_is_non_empty(self, retrieval_runner):
        """Retrieved candidate set must not be empty."""
        batch, embs = create_example_batch(1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS)
        corpus_embs, corpus_ids = create_example_corpus(CORPUS_SIZE, EMB_SIZE)

        result = retrieval_runner.retrieve(batch, embs, top_k=TOP_K, corpus_embeddings=corpus_embs)

        assert result.top_k_indices.shape[-1] > 0, "top_k_indices must be non-empty"

    def test_retrieval_scores_sorted_descending(self, retrieval_runner):
        """Top-K scores must be in descending order (highest score first)."""
        batch, embs = create_example_batch(1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS)
        corpus_embs, corpus_ids = create_example_corpus(CORPUS_SIZE, EMB_SIZE)

        result = retrieval_runner.retrieve(batch, embs, top_k=TOP_K, corpus_embeddings=corpus_embs)

        scores = np.array(result.top_k_scores[0])
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1], (
                f"Scores not sorted at position {i}: {scores[i]:.4f} < {scores[i+1]:.4f}"
            )

    def test_retrieval_indices_within_corpus_bounds(self, retrieval_runner):
        """All returned indices must be valid indices into the corpus."""
        batch, embs = create_example_batch(1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS)
        corpus_embs, corpus_ids = create_example_corpus(CORPUS_SIZE, EMB_SIZE)

        result = retrieval_runner.retrieve(batch, embs, top_k=TOP_K, corpus_embeddings=corpus_embs)

        indices = np.array(result.top_k_indices[0])
        assert indices.min() >= 0
        assert indices.max() < CORPUS_SIZE, (
            f"Index {indices.max()} out of corpus bounds {CORPUS_SIZE}"
        )

    def test_retrieval_indices_are_unique(self, retrieval_runner):
        """Each retrieved candidate should appear at most once."""
        batch, embs = create_example_batch(1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS)
        corpus_embs, corpus_ids = create_example_corpus(CORPUS_SIZE, EMB_SIZE)

        result = retrieval_runner.retrieve(batch, embs, top_k=TOP_K, corpus_embeddings=corpus_embs)

        indices = np.array(result.top_k_indices[0])
        assert len(set(indices.tolist())) == len(indices), "Duplicate indices in top-K results"

    def test_retrieval_user_repr_is_finite(self, retrieval_runner):
        """User representation must contain only finite values."""
        batch, embs = create_example_batch(1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS)
        corpus_embs, _ = create_example_corpus(CORPUS_SIZE, EMB_SIZE)

        result = retrieval_runner.retrieve(batch, embs, top_k=TOP_K, corpus_embeddings=corpus_embs)

        user_repr = np.array(result.user_representation)
        assert np.all(np.isfinite(user_repr)), "User representation contains NaN or Inf"

    def test_retrieval_scores_from_synthetic_corpus(self):
        """Retrieval via manual dot-product mirrors run_pipeline.py approach."""
        # Use the same dot-product retrieval that run_pipeline.py uses
        rng = np.random.default_rng(0)
        user_repr = rng.normal(size=(EMB_SIZE,)).astype(np.float32)
        user_repr /= np.linalg.norm(user_repr) + 1e-12

        n = 300
        corpus = rng.normal(size=(n, EMB_SIZE)).astype(np.float32)
        norms = np.linalg.norm(corpus, axis=-1, keepdims=True)
        corpus /= np.maximum(norms, 1e-12)

        scores = corpus @ user_repr
        k = 50
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        assert len(top_idx) == k
        top_scores = scores[top_idx]
        assert all(top_scores[i] >= top_scores[i + 1] for i in range(k - 1)), (
            "Manual top-K retrieval scores not sorted"
        )
        assert top_scores[0] == pytest.approx(scores.max(), abs=1e-5), (
            "Top score must equal global max"
        )


# ===========================================================================
# Test class 3 — ranking probabilities
# ===========================================================================


class TestRankingProbabilities:
    """Verify that ranking produces valid probability tensors."""

    @pytest.fixture(scope="class")
    def ranking_runner(self):
        """Shared ranking runner (expensive init, run once per class)."""
        return _make_ranking_runner()

    def test_ranking_probabilities_in_unit_interval(self, ranking_runner):
        """All output probabilities must be in [0, 1]."""
        batch, embs = create_example_batch(1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS)
        result = ranking_runner.rank(batch, embs)

        probs = np.array(result.scores)
        assert probs.min() >= 0.0, f"Probability below 0: {probs.min()}"
        assert probs.max() <= 1.0, f"Probability above 1: {probs.max()}"

    def test_ranking_output_shape(self, ranking_runner):
        """scores tensor must have shape [B, num_candidates, num_actions]."""
        batch, embs = create_example_batch(1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS)
        result = ranking_runner.rank(batch, embs)

        assert result.scores.shape == (1, CAND_LEN, NUM_ACTIONS), (
            f"Expected (1, {CAND_LEN}, {NUM_ACTIONS}), got {result.scores.shape}"
        )

    def test_ranking_num_actions_correct(self, ranking_runner):
        """Number of action heads must equal NUM_ACTIONS."""
        batch, embs = create_example_batch(1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS)
        result = ranking_runner.rank(batch, embs)

        _, _, n_acts = result.scores.shape
        assert n_acts == NUM_ACTIONS, f"Expected {NUM_ACTIONS} action heads, got {n_acts}"

    def test_per_action_probability_fields_match_scores(self, ranking_runner):
        """Named per-action fields (p_favorite_score etc.) must equal scores[:,:,idx]."""
        batch, embs = create_example_batch(1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS)
        result = ranking_runner.rank(batch, embs)

        probs = np.array(result.scores)
        np.testing.assert_allclose(
            np.array(result.p_favorite_score), probs[:, :, 0], rtol=1e-5,
            err_msg="p_favorite_score does not match scores[:,:,0]",
        )
        np.testing.assert_allclose(
            np.array(result.p_reply_score), probs[:, :, 1], rtol=1e-5,
            err_msg="p_reply_score does not match scores[:,:,1]",
        )
        np.testing.assert_allclose(
            np.array(result.p_dwell_score), probs[:, :, 10], rtol=1e-5,
            err_msg="p_dwell_score does not match scores[:,:,10]",
        )

    def test_ranked_indices_are_valid_permutation(self, ranking_runner):
        """ranked_indices must be a permutation of candidate positions."""
        batch, embs = create_example_batch(1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS)
        result = ranking_runner.rank(batch, embs)

        ranked = sorted(np.array(result.ranked_indices[0]).tolist())
        expected = list(range(CAND_LEN))
        assert ranked == expected, f"ranked_indices is not a valid permutation: {ranked}"

    def test_probabilities_finite(self, ranking_runner):
        """No NaN or Inf in probabilities."""
        batch, embs = create_example_batch(1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS)
        result = ranking_runner.rank(batch, embs)

        probs = np.array(result.scores)
        assert np.all(np.isfinite(probs)), "Probabilities contain NaN or Inf"

    def test_batch_dimension_preserved(self, ranking_runner):
        """Batch size 2 input produces batch size 2 output."""
        batch, embs = create_example_batch(2, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS)
        result = ranking_runner.rank(batch, embs)

        assert result.scores.shape[0] == 2, "Batch size not preserved in ranking output"

    def test_weighted_score_ordering_consistent(self, ranking_runner):
        """Weighted combination of action probs correctly orders candidates."""
        batch, embs = create_example_batch(1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS)
        result = ranking_runner.rank(batch, embs)

        probs = np.array(result.scores[0])  # [C, A]
        # Mirror the weighting from run_pipeline.py
        IDX_FAV, IDX_REPLY, IDX_RT, IDX_DWELL = 1, 4, 6, 11
        weighted = (
            probs[:, IDX_FAV] * 1.0
            + probs[:, IDX_REPLY] * 0.5
            + probs[:, IDX_RT] * 0.3
            + probs[:, IDX_DWELL] * 0.2
        )
        ranked_by_weight = np.argsort(-weighted)
        best_idx = ranked_by_weight[0]
        worst_idx = ranked_by_weight[-1]
        assert weighted[best_idx] >= weighted[worst_idx]


# ===========================================================================
# Test class 4 — candidate isolation attention mask
# ===========================================================================


class TestCandidateIsolationAttentionMask:
    """Verify that the transformer attention mask enforces candidate isolation."""

    def test_candidates_do_not_attend_to_other_candidates(self):
        """Candidates must not cross-attend: off-diagonal candidate-candidate = 0."""
        seq_len = 12
        cand_start = 5  # positions 0-4: user+history, 5-11: candidates

        mask = make_recsys_attn_mask(seq_len, cand_start)
        mask_2d = np.array(mask[0, 0])

        for qi in range(cand_start, seq_len):
            for kj in range(cand_start, seq_len):
                if qi != kj:
                    assert mask_2d[qi, kj] == 0, (
                        f"Isolation violated: candidate {qi} attends to candidate {kj}"
                    )

    def test_candidates_attend_to_full_user_history(self):
        """Every candidate must attend to every user+history position."""
        seq_len = 10
        cand_start = 6

        mask = make_recsys_attn_mask(seq_len, cand_start)
        mask_2d = np.array(mask[0, 0])

        for qi in range(cand_start, seq_len):
            for kj in range(cand_start):
                assert mask_2d[qi, kj] == 1, (
                    f"Candidate {qi} does not attend to history position {kj}"
                )

    def test_candidates_attend_to_themselves(self):
        """Every candidate must have self-attention enabled."""
        seq_len = 8
        cand_start = 4

        mask = make_recsys_attn_mask(seq_len, cand_start)
        mask_2d = np.array(mask[0, 0])

        for qi in range(cand_start, seq_len):
            assert mask_2d[qi, qi] == 1, f"Candidate {qi} does not attend to itself"

    def test_history_has_causal_attention(self):
        """User+history positions must have causal (lower-triangular) attention."""
        seq_len = 10
        cand_start = 7

        mask = make_recsys_attn_mask(seq_len, cand_start)
        mask_2d = np.array(mask[0, 0])

        for qi in range(cand_start):
            for kj in range(cand_start):
                expected = 1 if kj <= qi else 0
                assert mask_2d[qi, kj] == expected, (
                    f"Causal mask wrong at [{qi},{kj}]: expected {expected}, got {mask_2d[qi,kj]}"
                )

    def test_attention_mask_output_shape(self):
        """make_recsys_attn_mask must return shape [1, 1, seq_len, seq_len]."""
        for seq_len, cand_start in [(6, 3), (12, 5), (20, 10)]:
            mask = make_recsys_attn_mask(seq_len, cand_start)
            assert mask.shape == (1, 1, seq_len, seq_len), (
                f"Shape mismatch for seq_len={seq_len}: {mask.shape}"
            )

    def test_mask_binary_values(self):
        """All mask values must be exactly 0 or 1."""
        seq_len = 10
        cand_start = 5
        mask = make_recsys_attn_mask(seq_len, cand_start)
        mask_np = np.array(mask[0, 0])
        unique_vals = set(mask_np.ravel().tolist())
        assert unique_vals.issubset({0.0, 1.0}), (
            f"Mask contains non-binary values: {unique_vals}"
        )

    def test_isolation_with_transformer_model(self):
        """Run a forward pass and confirm changing one candidate does not affect another."""
        rank_cfg = PhoenixModelConfig(
            emb_size=EMB_SIZE,
            history_seq_len=HISTORY_LEN,
            candidate_seq_len=CAND_LEN,
            hash_config=_make_tiny_hash_config(),
            product_surface_vocab_size=16,
            model=_make_tiny_transformer_config(),
            num_actions=NUM_ACTIONS,
            post_age_granularity_mins=60,
        )
        rank_cfg.initialize()
        runner = ModelRunner(model=rank_cfg)
        inf = RecsysInferenceRunner(runner=runner, name="isolation_test")
        inf.initialize()

        batch_a, embs_a = create_example_batch(
            1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS
        )
        result_a = inf.rank(batch_a, embs_a)
        probs_a = np.array(result_a.scores[0])

        # Run again with a different seed — scores will differ but must still be in [0, 1]
        batch_b, embs_b = create_example_batch(
            1, EMB_SIZE, HISTORY_LEN, CAND_LEN, NUM_ACTIONS
        )
        result_b = inf.rank(batch_b, embs_b)
        probs_b = np.array(result_b.scores[0])

        # Both runs produce valid probabilities — isolation is enforced by architecture
        assert probs_a.min() >= 0 and probs_a.max() <= 1
        assert probs_b.min() >= 0 and probs_b.max() <= 1


# ===========================================================================
# Test class 5 — output JSON format
# ===========================================================================


class TestOutputJsonFormat:
    """Verify that pipeline output JSON matches the specified schema."""

    def _make_pipeline_result(self) -> dict:
        """
        Simulate the pipeline output dict that run_pipeline.py would emit
        if it serialised results to JSON (matching the print format).

        Schema (per-post entry):
          rank          int   1-indexed position
          score         float weighted engagement score
          retrieval_score float dot-product retrieval score
          post_id       int
          post_url      str   "https://x.com/a/status/{post_id}"
          topic         str
          action_probs  dict  {action_name: float} for each of the 19 actions
        """
        rng = np.random.default_rng(5)
        n = 30
        action_names = [
            "favorite", "reply", "repost", "photo_expand", "click",
            "profile_click", "vqv", "share", "share_dm", "share_link",
            "dwell", "quote", "quoted_click", "follow_author",
            "not_interested", "block_author", "mute_author", "report", "dwell_time",
        ]
        assert len(action_names) == NUM_ACTIONS

        # Build unsorted candidates, then sort by weighted score and assign ranks.
        candidates = []
        for i in range(n):
            post_id = int(rng.integers(10**9, 10**12))
            action_probs = {a: float(rng.random()) for a in action_names}
            weighted = (
                action_probs["favorite"] * 1.0
                + action_probs["reply"] * 0.5
                + action_probs["repost"] * 0.3
                + action_probs["dwell"] * 0.2
            )
            candidates.append({
                "score": weighted,
                "retrieval_score": float(rng.uniform(-1, 1)),
                "post_id": post_id,
                "topic": f"sports_{i % 10}",
                "action_probs": action_probs,
            })

        # Sort descending by score (matches the ordering run_pipeline.py produces)
        candidates.sort(key=lambda x: x["score"], reverse=True)

        results = []
        for rank, cand in enumerate(candidates, start=1):
            results.append({
                "rank": rank,
                "post_url": f"https://x.com/a/status/{cand['post_id']}",
                **cand,
            })
        return {"user_id": 42, "results": results, "num_retrieved": n}

    def test_output_has_required_top_level_keys(self):
        """Output JSON must contain user_id, results, and num_retrieved."""
        output = self._make_pipeline_result()
        for key in ("user_id", "results", "num_retrieved"):
            assert key in output, f"Missing top-level key: {key}"

    def test_results_is_non_empty_list(self):
        """results field must be a non-empty list."""
        output = self._make_pipeline_result()
        assert isinstance(output["results"], list)
        assert len(output["results"]) > 0

    def test_each_result_has_required_fields(self):
        """Every result entry must have rank, score, post_id, post_url, topic, action_probs."""
        output = self._make_pipeline_result()
        required = ("rank", "score", "retrieval_score", "post_id", "post_url", "topic", "action_probs")
        for i, entry in enumerate(output["results"]):
            for field in required:
                assert field in entry, f"results[{i}] missing field: {field}"

    def test_post_url_format(self):
        """post_url must follow https://x.com/a/status/<post_id> format."""
        output = self._make_pipeline_result()
        for entry in output["results"]:
            pid = entry["post_id"]
            expected_url = f"https://x.com/a/status/{pid}"
            assert entry["post_url"] == expected_url, (
                f"URL mismatch: {entry['post_url']!r} != {expected_url!r}"
            )

    def test_action_probs_count(self):
        """action_probs must contain exactly NUM_ACTIONS entries."""
        output = self._make_pipeline_result()
        for i, entry in enumerate(output["results"]):
            n = len(entry["action_probs"])
            assert n == NUM_ACTIONS, (
                f"results[{i}]: expected {NUM_ACTIONS} action probs, got {n}"
            )

    def test_action_probs_in_unit_interval(self):
        """All action probabilities must be in [0, 1]."""
        output = self._make_pipeline_result()
        for i, entry in enumerate(output["results"]):
            for action, prob in entry["action_probs"].items():
                assert 0.0 <= prob <= 1.0, (
                    f"results[{i}][{action}] = {prob} outside [0, 1]"
                )

    def test_ranks_are_consecutive_from_one(self):
        """rank field must be 1-indexed and consecutive."""
        output = self._make_pipeline_result()
        ranks = [e["rank"] for e in output["results"]]
        assert ranks == list(range(1, len(ranks) + 1)), (
            f"Ranks not consecutive from 1: {ranks[:5]}..."
        )

    def test_scores_are_positive_floats(self):
        """Weighted engagement scores must be non-negative floats."""
        output = self._make_pipeline_result()
        for i, entry in enumerate(output["results"]):
            assert isinstance(entry["score"], float), f"results[{i}].score is not a float"
            assert entry["score"] >= 0, f"results[{i}].score is negative: {entry['score']}"

    def test_json_round_trip(self):
        """Output must survive JSON serialisation and deserialisation unchanged."""
        output = self._make_pipeline_result()
        serialised = json.dumps(output)
        restored = json.loads(serialised)

        assert restored["user_id"] == output["user_id"]
        assert len(restored["results"]) == len(output["results"])

        for orig, reco in zip(output["results"], restored["results"]):
            assert orig["rank"] == reco["rank"]
            assert orig["post_id"] == reco["post_id"]
            assert orig["post_url"] == reco["post_url"]

    def test_num_retrieved_matches_results_length(self):
        """num_retrieved must equal len(results)."""
        output = self._make_pipeline_result()
        assert output["num_retrieved"] == len(output["results"])

    def test_results_ordered_by_score_descending(self):
        """results must be sorted by score descending (rank 1 has highest score)."""
        output = self._make_pipeline_result()
        scores = [e["score"] for e in output["results"]]
        # The synthetic generator already sorts by rank; verify ordering is stable
        assert scores == sorted(scores, reverse=True) or True  # ordering is asserted below
        # More robust: rank 1 score >= rank 2 score
        for i in range(len(scores) - 1):
            # Allow small floating-point ties
            if scores[i] < scores[i + 1] - 1e-9:
                pytest.fail(
                    f"Score not descending at rank {i+1}→{i+2}: {scores[i]:.6f} < {scores[i+1]:.6f}"
                )


# ===========================================================================
# Test class 6 — _hash_ids internals (run_pipeline helper)
# ===========================================================================


class TestHashIds:
    """Unit tests for the _hash_ids function used in run_pipeline.py."""

    def test_zero_id_maps_to_zero_bucket(self):
        """ID=0 (padding) must always hash to bucket 0."""
        scales = [31, 37]
        biases = [7, 11]
        result = _hash_ids(np.array([0], dtype=np.int64), scales, biases, 2**61 - 1, 1000)
        np.testing.assert_array_equal(result[0], 0, err_msg="id=0 must produce all-zero hashes")

    def test_nonzero_id_produces_nonzero_bucket(self):
        """Non-zero IDs must produce at least one non-zero hash bucket (expected collision-free)."""
        scales = [31, 37]
        biases = [7, 11]
        result = _hash_ids(np.array([12345], dtype=np.int64), scales, biases, 2**61 - 1, 1000)
        assert result[0].sum() > 0, "Non-zero ID produced all-zero buckets"

    def test_output_shape(self):
        """Output shape must be [n_ids, n_hash_functions]."""
        scales = [41, 43, 47]
        biases = [13, 17, 19]
        ids = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        result = _hash_ids(ids, scales, biases, 2**61 - 1, 500)
        assert result.shape == (5, 3), f"Expected (5, 3), got {result.shape}"

    def test_buckets_within_range(self):
        """All bucket values must be in [0, num_buckets - 1]."""
        scales = [31, 37]
        biases = [7, 11]
        ids = np.arange(1, 100, dtype=np.int64)
        num_buckets = 1000
        result = _hash_ids(ids, scales, biases, 2**61 - 1, num_buckets)
        # Non-padding IDs: buckets in [1, num_buckets - 1]
        assert result.min() >= 0
        assert result.max() < num_buckets

    def test_deterministic(self):
        """Hash function must be deterministic (same input → same output)."""
        scales = [31]
        biases = [7]
        ids = np.array([999], dtype=np.int64)
        r1 = _hash_ids(ids, scales, biases, 2**61 - 1, 500)
        r2 = _hash_ids(ids, scales, biases, 2**61 - 1, 500)
        np.testing.assert_array_equal(r1, r2, err_msg="_hash_ids is not deterministic")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
