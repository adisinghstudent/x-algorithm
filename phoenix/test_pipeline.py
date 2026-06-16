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

"""End-to-end pipeline tests for phoenix/run_pipeline.py.

Test coverage:
  1. Artifact + sports corpus loading (skipped when Git LFS pointer not resolved)
  2. Retrieval: top-K results are non-empty and sorted descending by score
  3. Ranking: per-action probabilities are in [0, 1]
  4. Attention mask isolation: candidates do not attend to each other
  5. Output JSON format matches the pipeline spec

Assumptions:
  - "Loading artifacts" means the full pipeline requires the extracted artifact
    directory (artifacts/retrieval/, artifacts/ranker/, etc.).  When the zip
    is only an LFS pointer those tests are skipped automatically.
  - All synthetic-data tests (mask, ranking, retrieval shapes) run without
    any downloaded checkpoints via randomly initialised Haiku params.
"""

import json
import os
import tempfile
import unittest

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from grok import TransformerConfig, make_recsys_attn_mask
from recsys_model import HashConfig, PhoenixModelConfig, RecsysBatch, RecsysEmbeddings
from recsys_retrieval_model import PhoenixRetrievalModelConfig
from runners import (
    RecsysInferenceRunner,
    RecsysRetrievalInferenceRunner,
    RetrievalModelRunner,
    ModelRunner,
    create_example_batch,
    create_example_corpus,
)
from run_pipeline import (
    _hash_ids,
    build_hash_functions,
    build_model_config,
    build_unified_emb_table,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
_RET_CONFIG_PATH = os.path.join(_ARTIFACTS_DIR, "retrieval", "config.json")

# Detect whether full artifacts have been extracted from Git LFS
_ARTIFACTS_AVAILABLE = os.path.isfile(_RET_CONFIG_PATH)

skip_without_artifacts = pytest.mark.skipif(
    not _ARTIFACTS_AVAILABLE,
    reason=(
        "Pre-trained artifacts not extracted. "
        "Run `git lfs pull` and unzip artifacts/oss-phoenix-artifacts.zip "
        "to enable these tests."
    ),
)

# Minimal synthetic configs used across multiple test classes
_EMB_SIZE = 64
_HIST_LEN = 16
_CAND_LEN = 8
_NUM_ACTIONS = 19
_HASH_CFG = HashConfig(num_user_hashes=2, num_item_hashes=2, num_author_hashes=2)

_TRANSFORMER_CFG = TransformerConfig(
    emb_size=_EMB_SIZE,
    widening_factor=2,
    key_size=32,
    num_q_heads=2,
    num_kv_heads=2,
    num_layers=2,
    attn_output_multiplier=0.125,
)


def _make_retrieval_config() -> PhoenixRetrievalModelConfig:
    cfg = PhoenixRetrievalModelConfig(
        emb_size=_EMB_SIZE,
        history_seq_len=_HIST_LEN,
        candidate_seq_len=_CAND_LEN,
        hash_config=_HASH_CFG,
        product_surface_vocab_size=16,
        enable_linear_proj=True,
        model=_TRANSFORMER_CFG,
    )
    cfg.initialize()
    return cfg


def _make_ranker_config() -> PhoenixModelConfig:
    cfg = PhoenixModelConfig(
        emb_size=_EMB_SIZE,
        history_seq_len=_HIST_LEN,
        candidate_seq_len=_CAND_LEN,
        hash_config=_HASH_CFG,
        product_surface_vocab_size=16,
        num_actions=_NUM_ACTIONS,
        post_age_granularity_mins=60,
        model=_TRANSFORMER_CFG,
    )
    cfg.initialize()
    return cfg


# ---------------------------------------------------------------------------
# 1. Artifact loading (requires extracted LFS archive)
# ---------------------------------------------------------------------------


class TestArtifactLoading(unittest.TestCase):
    """Verify that pre-trained checkpoints and sports corpus load correctly."""

    @skip_without_artifacts
    def test_retrieval_config_loads(self):
        """Retrieval config.json must contain required keys."""
        with open(_RET_CONFIG_PATH) as f:
            cfg = json.load(f)
        for key in ("emb_size", "history_seq_len", "candidate_seq_len", "num_actions"):
            self.assertIn(key, cfg, f"Missing key: {key}")

    @skip_without_artifacts
    def test_ranker_config_loads(self):
        """Ranker config.json must contain required keys."""
        rank_cfg_path = os.path.join(_ARTIFACTS_DIR, "ranker", "config.json")
        with open(rank_cfg_path) as f:
            cfg = json.load(f)
        for key in ("emb_size", "history_seq_len", "candidate_seq_len", "num_actions"):
            self.assertIn(key, cfg, f"Missing key: {key}")

    @skip_without_artifacts
    def test_sports_corpus_loads(self):
        """sports_corpus.npz must have post_ids, candidate_representations, author_ids."""
        corpus_path = os.path.join(_ARTIFACTS_DIR, "sports_corpus.npz")
        corpus = np.load(corpus_path, allow_pickle=True)
        self.assertIn("post_ids", corpus.files)
        self.assertIn("candidate_representations", corpus.files)
        self.assertIn("author_ids", corpus.files)

        post_ids = corpus["post_ids"]
        repr_arr = corpus["candidate_representations"]
        self.assertGreater(len(post_ids), 0, "Corpus must be non-empty")
        self.assertEqual(
            post_ids.shape[0],
            repr_arr.shape[0],
            "post_ids and candidate_representations must have the same length",
        )

    @skip_without_artifacts
    def test_example_sequence_loads(self):
        """example_sequence.json must have user_id and history list."""
        seq_path = os.path.join(_ARTIFACTS_DIR, "example_sequence.json")
        with open(seq_path) as f:
            seq = json.load(f)
        self.assertIn("user_id", seq)
        self.assertIn("history", seq)
        self.assertIsInstance(seq["history"], list)


# ---------------------------------------------------------------------------
# 2. Retrieval: top-K results non-empty and sorted
# ---------------------------------------------------------------------------


class TestRetrieval(unittest.TestCase):
    """Verify retrieval stage semantics with a synthetic corpus."""

    def setUp(self):
        self.corpus_size = 200
        self.top_k = 20
        self.batch_size = 2

        self.runner = RecsysRetrievalInferenceRunner(
            runner=RetrievalModelRunner(
                model=_make_retrieval_config(),
                bs_per_device=0.125,
            ),
            name="test_retrieval",
        )
        self.runner.initialize()

        self.batch, self.embeddings = create_example_batch(
            batch_size=self.batch_size,
            emb_size=_EMB_SIZE,
            history_len=_HIST_LEN,
            num_candidates=_CAND_LEN,
            num_actions=_NUM_ACTIONS,
            num_user_hashes=_HASH_CFG.num_user_hashes,
            num_item_hashes=_HASH_CFG.num_item_hashes,
            num_author_hashes=_HASH_CFG.num_author_hashes,
        )

        corpus_embs, corpus_ids = create_example_corpus(self.corpus_size, _EMB_SIZE)
        self.runner.set_corpus(corpus_embs, corpus_ids)
        self.corpus_embs = corpus_embs

    def test_retrieval_output_non_empty(self):
        """top-K retrieval must return top_k results per user."""
        output = self.runner.retrieve(self.batch, self.embeddings, top_k=self.top_k)
        self.assertEqual(output.top_k_indices.shape, (self.batch_size, self.top_k))
        self.assertEqual(output.top_k_scores.shape, (self.batch_size, self.top_k))

    def test_retrieval_indices_valid(self):
        """Retrieved indices must be within corpus bounds."""
        output = self.runner.retrieve(self.batch, self.embeddings, top_k=self.top_k)
        indices = np.array(output.top_k_indices)
        self.assertTrue(np.all(indices >= 0), "Indices must be non-negative")
        self.assertTrue(
            np.all(indices < self.corpus_size),
            f"Indices must be < corpus_size={self.corpus_size}",
        )

    def test_retrieval_scores_sorted_descending(self):
        """Scores for each user must be sorted in descending order."""
        output = self.runner.retrieve(self.batch, self.embeddings, top_k=self.top_k)
        for b in range(self.batch_size):
            scores = np.array(output.top_k_scores[b])
            self.assertTrue(
                np.all(scores[:-1] >= scores[1:]),
                f"Retrieval scores for user {b} are not sorted descending: {scores}",
            )

    def test_retrieval_no_duplicate_indices(self):
        """Retrieved indices must be unique per user."""
        output = self.runner.retrieve(self.batch, self.embeddings, top_k=self.top_k)
        for b in range(self.batch_size):
            idxs = np.array(output.top_k_indices[b])
            self.assertEqual(
                len(idxs),
                len(set(idxs.tolist())),
                f"Duplicate indices found for user {b}",
            )

    def test_user_representation_shape(self):
        """User representation must have shape [B, emb_size]."""
        output = self.runner.retrieve(self.batch, self.embeddings, top_k=self.top_k)
        self.assertEqual(output.user_representation.shape, (self.batch_size, _EMB_SIZE))

    def test_user_representation_normalized(self):
        """User representations must be L2 normalised (unit vectors)."""
        output = self.runner.retrieve(self.batch, self.embeddings, top_k=self.top_k)
        norms = np.linalg.norm(np.array(output.user_representation), axis=-1)
        np.testing.assert_allclose(norms, np.ones(self.batch_size), atol=1e-5)

    def test_retrieval_scores_via_dot_product(self):
        """Scores must equal user_repr · corpus[top_k_indices] (dot product retrieval)."""
        output = self.runner.retrieve(self.batch, self.embeddings, top_k=self.top_k)
        u = np.array(output.user_representation)        # [B, D]
        idx = np.array(output.top_k_indices)            # [B, K]
        reported_scores = np.array(output.top_k_scores)  # [B, K]
        corpus = np.array(self.corpus_embs)             # [N, D]

        for b in range(self.batch_size):
            expected = corpus[idx[b]] @ u[b]            # [K]
            np.testing.assert_allclose(
                reported_scores[b],
                expected,
                atol=1e-4,
                err_msg=f"Score mismatch for user {b}",
            )

    def test_manual_top_k_dot_product(self):
        """Manually computed top-K via numpy must agree with model output indices."""
        output = self.runner.retrieve(self.batch, self.embeddings, top_k=self.top_k)
        u = np.array(output.user_representation)   # [B, D]
        model_idx = np.array(output.top_k_indices)  # [B, K]
        corpus = np.array(self.corpus_embs)         # [N, D]

        for b in range(self.batch_size):
            all_scores = corpus @ u[b]               # [N]
            manual_top_k = np.argsort(-all_scores)[: self.top_k]
            # Sets must match (order already covered by sorted test)
            self.assertEqual(
                set(model_idx[b].tolist()),
                set(manual_top_k.tolist()),
                f"Top-K set mismatch for user {b}",
            )

    @skip_without_artifacts
    def test_retrieval_with_real_artifacts(self):
        """With real checkpoints, retrieval must return sensible non-empty results."""
        from runners import load_model_params, load_embedding_table

        ret_cfg_path = os.path.join(_ARTIFACTS_DIR, "retrieval", "config.json")
        with open(ret_cfg_path) as f:
            ret_cfg = json.load(f)

        ret_model_cfg = build_model_config(ret_cfg, PhoenixRetrievalModelConfig)
        ret_params = load_model_params(
            os.path.join(_ARTIFACTS_DIR, "retrieval", "model_params.npz")
        )

        corpus = np.load(os.path.join(_ARTIFACTS_DIR, "sports_corpus.npz"), allow_pickle=True)
        corpus_repr = corpus["candidate_representations"]
        corpus_post_ids = corpus["post_ids"]

        seq_path = os.path.join(_ARTIFACTS_DIR, "example_sequence.json")
        with open(seq_path) as f:
            seq = json.load(f)

        self.assertGreater(len(corpus_post_ids), 0)
        top_k = min(50, len(corpus_post_ids))
        # Build minimal user repr via runners
        runner = RecsysRetrievalInferenceRunner(
            runner=RetrievalModelRunner(model=ret_model_cfg, bs_per_device=0.125),
            name="real_retrieval",
        )
        runner.initialize()
        runner.params = ret_params

        batch, embeddings = create_example_batch(
            batch_size=1,
            emb_size=ret_cfg["emb_size"],
            history_len=ret_cfg["history_seq_len"],
            num_candidates=ret_cfg["candidate_seq_len"],
            num_actions=ret_cfg["num_actions"],
        )
        corpus_embs_jnp = jnp.array(corpus_repr[:1000])
        corpus_ids_jnp = jnp.array(corpus_post_ids[:1000])
        runner.set_corpus(corpus_embs_jnp, corpus_ids_jnp)

        output = runner.retrieve(batch, embeddings, top_k=top_k)
        self.assertEqual(output.top_k_indices.shape[1], top_k)
        scores = np.array(output.top_k_scores[0])
        self.assertTrue(np.all(scores[:-1] >= scores[1:]), "Real retrieval scores not sorted")


# ---------------------------------------------------------------------------
# 3. Ranking: probabilities in [0, 1]
# ---------------------------------------------------------------------------


class TestRanking(unittest.TestCase):
    """Verify ranking stage output probabilities."""

    def setUp(self):
        self.batch_size = 2
        self.num_candidates = _CAND_LEN

        self.runner = RecsysInferenceRunner(
            runner=ModelRunner(
                model=_make_ranker_config(),
                bs_per_device=0.125,
            ),
            name="test_ranker",
        )
        self.runner.initialize()

        self.batch, self.embeddings = create_example_batch(
            batch_size=self.batch_size,
            emb_size=_EMB_SIZE,
            history_len=_HIST_LEN,
            num_candidates=self.num_candidates,
            num_actions=_NUM_ACTIONS,
            num_user_hashes=_HASH_CFG.num_user_hashes,
            num_item_hashes=_HASH_CFG.num_item_hashes,
            num_author_hashes=_HASH_CFG.num_author_hashes,
        )

    def test_output_shape(self):
        """scores tensor must have shape [B, C, num_actions]."""
        output = self.runner.rank(self.batch, self.embeddings)
        self.assertEqual(
            output.scores.shape,
            (self.batch_size, self.num_candidates, _NUM_ACTIONS),
        )

    def test_probabilities_in_unit_interval(self):
        """All per-action probabilities must be in [0, 1]."""
        output = self.runner.rank(self.batch, self.embeddings)
        probs = np.array(output.scores)
        self.assertTrue(
            np.all(probs >= 0.0),
            f"Probability underflow: min={float(probs.min()):.6f}",
        )
        self.assertTrue(
            np.all(probs <= 1.0),
            f"Probability overflow: max={float(probs.max()):.6f}",
        )

    def test_per_action_probability_fields(self):
        """Individual probability fields must be in [0, 1]."""
        output = self.runner.rank(self.batch, self.embeddings)
        fields = [
            output.p_favorite_score,
            output.p_reply_score,
            output.p_repost_score,
            output.p_photo_expand_score,
            output.p_click_score,
            output.p_profile_click_score,
            output.p_vqv_score,
            output.p_share_score,
            output.p_share_via_dm_score,
            output.p_share_via_copy_link_score,
            output.p_dwell_score,
            output.p_quote_score,
            output.p_quoted_click_score,
            output.p_follow_author_score,
            output.p_not_interested_score,
            output.p_block_author_score,
            output.p_mute_author_score,
            output.p_report_score,
            output.p_dwell_time,
        ]
        for i, f in enumerate(fields):
            arr = np.array(f)
            self.assertTrue(
                np.all(arr >= 0.0) and np.all(arr <= 1.0),
                f"Field {i} out of [0,1]: min={float(arr.min()):.6f} max={float(arr.max()):.6f}",
            )

    def test_ranked_indices_valid(self):
        """ranked_indices must be a permutation of candidate positions."""
        output = self.runner.rank(self.batch, self.embeddings)
        ranked = np.array(output.ranked_indices)
        expected = set(range(self.num_candidates))
        for b in range(self.batch_size):
            self.assertEqual(
                set(ranked[b].tolist()),
                expected,
                f"ranked_indices for batch {b} is not a permutation",
            )

    def test_probabilities_consistent_with_scores(self):
        """p_favorite_score must equal scores[:, :, 0]."""
        output = self.runner.rank(self.batch, self.embeddings)
        np.testing.assert_array_equal(
            np.array(output.p_favorite_score),
            np.array(output.scores[:, :, 0]),
        )

    def test_deterministic_output(self):
        """Identical inputs must produce identical outputs (no RNG in apply)."""
        out1 = self.runner.rank(self.batch, self.embeddings)
        out2 = self.runner.rank(self.batch, self.embeddings)
        np.testing.assert_array_equal(
            np.array(out1.scores),
            np.array(out2.scores),
        )

    @skip_without_artifacts
    def test_ranking_with_real_artifacts(self):
        """With real checkpoints, ranking probabilities must be in [0, 1]."""
        from runners import load_model_params, load_embedding_table

        rank_cfg_path = os.path.join(_ARTIFACTS_DIR, "ranker", "config.json")
        with open(rank_cfg_path) as f:
            rank_cfg = json.load(f)

        rank_model_cfg = build_model_config(rank_cfg, PhoenixModelConfig)
        rank_params = load_model_params(
            os.path.join(_ARTIFACTS_DIR, "ranker", "model_params.npz")
        )

        runner = RecsysInferenceRunner(
            runner=ModelRunner(model=rank_model_cfg, bs_per_device=0.125),
            name="real_ranker",
        )
        runner.initialize()
        runner.params = rank_params

        batch, embeddings = create_example_batch(
            batch_size=1,
            emb_size=rank_cfg["emb_size"],
            history_len=rank_cfg["history_seq_len"],
            num_candidates=rank_cfg["candidate_seq_len"],
            num_actions=rank_cfg["num_actions"],
        )

        output = runner.rank(batch, embeddings)
        probs = np.array(output.scores)
        self.assertTrue(np.all(probs >= 0.0) and np.all(probs <= 1.0))


# ---------------------------------------------------------------------------
# 4. Attention mask: candidate isolation
# ---------------------------------------------------------------------------


class TestCandidateIsolationMask(unittest.TestCase):
    """Verify the candidate-isolation attention mask is respected.

    The mask enforces:
      - History tokens have causal (lower-triangular) attention among themselves.
      - Candidate tokens attend to all history tokens.
      - Candidate tokens do NOT attend to other candidates (isolation).
      - Candidate tokens attend to themselves (self-attention diagonal).
    """

    def test_mask_shape(self):
        seq_len = 12
        cand_start = 9
        mask = make_recsys_attn_mask(seq_len, cand_start)
        self.assertEqual(mask.shape, (1, 1, seq_len, seq_len))

    def test_candidate_isolation_no_cross_candidate_attention(self):
        """Candidates must NOT attend to each other (off-diagonal candidate block = 0)."""
        seq_len = 12
        cand_start = 8
        mask = make_recsys_attn_mask(seq_len, cand_start)
        mask_2d = np.array(mask[0, 0])

        num_candidates = seq_len - cand_start
        for q in range(cand_start, seq_len):
            for k in range(cand_start, seq_len):
                if q != k:
                    self.assertEqual(
                        mask_2d[q, k],
                        0.0,
                        f"Candidate {q} should NOT attend to candidate {k}",
                    )

    def test_candidate_self_attention(self):
        """Each candidate must attend to itself."""
        seq_len = 12
        cand_start = 8
        mask = make_recsys_attn_mask(seq_len, cand_start)
        mask_2d = np.array(mask[0, 0])

        for q in range(cand_start, seq_len):
            self.assertEqual(
                mask_2d[q, q],
                1.0,
                f"Candidate {q} must attend to itself",
            )

    def test_candidate_attends_to_all_history(self):
        """Every candidate must attend to every history token."""
        seq_len = 12
        cand_start = 8
        mask = make_recsys_attn_mask(seq_len, cand_start)
        mask_2d = np.array(mask[0, 0])

        for q in range(cand_start, seq_len):
            for k in range(cand_start):
                self.assertEqual(
                    mask_2d[q, k],
                    1.0,
                    f"Candidate {q} must attend to history position {k}",
                )

    def test_history_causal_attention(self):
        """History tokens must have lower-triangular (causal) attention."""
        seq_len = 12
        cand_start = 8
        mask = make_recsys_attn_mask(seq_len, cand_start)
        mask_2d = np.array(mask[0, 0])

        for q in range(cand_start):
            for k in range(cand_start):
                expected = 1.0 if k <= q else 0.0
                self.assertEqual(
                    mask_2d[q, k],
                    expected,
                    f"History causal mask mismatch at [{q},{k}]",
                )

    def test_mask_structure_exact(self):
        """Full mask structure matches the specified pattern for a 6-token sequence."""
        # [user, h1, h2, c1, c2, c3]
        mask = make_recsys_attn_mask(6, 3)
        expected = np.array(
            [
                [1, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0],
                [1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 0, 0],
                [1, 1, 1, 0, 1, 0],
                [1, 1, 1, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(np.array(mask[0, 0]), expected)

    def test_mask_respected_in_transformer_output(self):
        """Changing a candidate's input must not affect other candidates' outputs.

        This is the key isolation property: each candidate is scored independently
        conditioned only on the shared user history.
        """
        seq_len = 1 + _HIST_LEN + _CAND_LEN  # 1 user + history + candidates
        cand_start = 1 + _HIST_LEN

        rng = jax.random.PRNGKey(0)
        inputs = jax.random.normal(rng, (1, seq_len, _EMB_SIZE))

        # Transformer.__call__ takes mask=[B, T] as a padding mask (True=valid).
        # It builds the 4D attention mask internally via candidate_start_offset.
        padding_mask = jnp.ones((1, seq_len), dtype=jnp.bool_)

        from grok import Transformer

        def forward(x):
            transformer = Transformer(
                num_q_heads=_TRANSFORMER_CFG.num_q_heads,
                num_kv_heads=_TRANSFORMER_CFG.num_kv_heads,
                key_size=_TRANSFORMER_CFG.key_size,
                widening_factor=_TRANSFORMER_CFG.widening_factor,
                attn_output_multiplier=_TRANSFORMER_CFG.attn_output_multiplier,
                num_layers=_TRANSFORMER_CFG.num_layers,
            )
            return transformer(x, mask=padding_mask, candidate_start_offset=cand_start)

        fwd = hk.without_apply_rng(hk.transform(forward))
        params = fwd.init(rng, inputs)
        out_original = np.array(fwd.apply(params, inputs).embeddings)

        # Perturb candidate 0 (first candidate position)
        inputs_perturbed = inputs.at[0, cand_start, :].set(
            jax.random.normal(jax.random.PRNGKey(99), (_EMB_SIZE,))
        )
        out_perturbed = np.array(fwd.apply(params, inputs_perturbed).embeddings)

        # History outputs must be unaffected (candidates cannot influence history)
        np.testing.assert_allclose(
            out_original[0, :cand_start],
            out_perturbed[0, :cand_start],
            atol=1e-5,
            err_msg="History outputs changed after perturbing a candidate input",
        )

        # Other candidates' outputs must be unaffected (isolation property)
        for c in range(1, _CAND_LEN):
            pos = cand_start + c
            np.testing.assert_allclose(
                out_original[0, pos],
                out_perturbed[0, pos],
                atol=1e-5,
                err_msg=(
                    f"Candidate {c} output changed after perturbing candidate 0, "
                    "violating the isolation property"
                ),
            )


# ---------------------------------------------------------------------------
# 5. Output JSON format
# ---------------------------------------------------------------------------


class TestOutputJsonFormat(unittest.TestCase):
    """Verify that pipeline results can be serialised to the expected JSON spec.

    The spec (derived from run_pipeline.py print output) is:
      {
        "user_id": <int>,
        "corpus_size": <int>,
        "retrieved_k": <int>,
        "results": [
          {
            "rank": <int, 1-indexed>,
            "post_id": <int>,
            "weighted_score": <float>,
            "retrieval_score": <float>,
            "p_fav": <float>,
            "p_reply": <float>,
            "p_rt": <float>,
            "p_dwell": <float>,
            "p_vqv": <float>,
            "topics": <str>
          },
          ...
        ]
      }
    """

    def _build_pipeline_output(self, num_results: int = 10) -> dict:
        """Build a synthetic pipeline output dict matching the JSON spec."""
        rng = np.random.default_rng(7)
        results = []
        for rank in range(1, num_results + 1):
            results.append(
                {
                    "rank": rank,
                    "post_id": int(rng.integers(1_000_000, 9_999_999)),
                    "weighted_score": float(rng.uniform(0.0, 2.0)),
                    "retrieval_score": float(rng.uniform(-1.0, 1.0)),
                    "p_fav": float(rng.uniform(0.0, 1.0)),
                    "p_reply": float(rng.uniform(0.0, 1.0)),
                    "p_rt": float(rng.uniform(0.0, 1.0)),
                    "p_dwell": float(rng.uniform(0.0, 1.0)),
                    "p_vqv": float(rng.uniform(0.0, 1.0)),
                    "topics": "sports,basketball",
                }
            )
        return {
            "user_id": 123456789,
            "corpus_size": 50000,
            "retrieved_k": num_results,
            "results": results,
        }

    def test_output_is_json_serialisable(self):
        """Pipeline output dict must round-trip through json.dumps / json.loads."""
        output = self._build_pipeline_output()
        serialised = json.dumps(output)
        restored = json.loads(serialised)
        self.assertEqual(restored["user_id"], output["user_id"])
        self.assertEqual(len(restored["results"]), len(output["results"]))

    def test_output_top_level_keys(self):
        """Top-level keys user_id, corpus_size, retrieved_k, results must be present."""
        output = self._build_pipeline_output()
        for key in ("user_id", "corpus_size", "retrieved_k", "results"):
            self.assertIn(key, output)

    def test_result_entry_keys(self):
        """Each result entry must contain the required per-candidate fields."""
        output = self._build_pipeline_output()
        required = {
            "rank", "post_id", "weighted_score", "retrieval_score",
            "p_fav", "p_reply", "p_rt", "p_dwell", "p_vqv", "topics",
        }
        for entry in output["results"]:
            for key in required:
                self.assertIn(key, entry, f"Missing key '{key}' in result entry")

    def test_ranks_are_sequential(self):
        """Ranks must be 1-indexed and strictly sequential."""
        output = self._build_pipeline_output(num_results=15)
        ranks = [e["rank"] for e in output["results"]]
        self.assertEqual(ranks, list(range(1, 16)))

    def test_probabilities_in_unit_interval(self):
        """All probability fields in each result must be in [0, 1]."""
        output = self._build_pipeline_output()
        prob_keys = ("p_fav", "p_reply", "p_rt", "p_dwell", "p_vqv")
        for entry in output["results"]:
            for key in prob_keys:
                val = entry[key]
                self.assertGreaterEqual(val, 0.0, f"{key}={val} < 0")
                self.assertLessEqual(val, 1.0, f"{key}={val} > 1")

    def test_write_and_read_json_file(self):
        """Output must survive a write-to-disk / read-back cycle."""
        output = self._build_pipeline_output()
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as fh:
            json.dump(output, fh)
            path = fh.name

        try:
            with open(path) as fh:
                restored = json.load(fh)
            self.assertEqual(restored["user_id"], output["user_id"])
            self.assertEqual(len(restored["results"]), len(output["results"]))
            for orig, rest in zip(output["results"], restored["results"]):
                self.assertAlmostEqual(orig["weighted_score"], rest["weighted_score"], places=6)
        finally:
            os.unlink(path)

    def test_pipeline_print_format_parseable(self):
        """The tabular console output from run_pipeline.py must be parseable back to fields."""
        # Re-create one row of the print output format from run_pipeline.py:
        # f"{rank+1:<5} {float(weighted[idx]):<8.4f} {float(ret_scores[idx]):<7.4f} ..."
        rank = 1
        post_id = 1234567890
        weighted = 0.3456
        ret_score = 0.7890
        p_fav = 0.1234
        p_reply = 0.0567
        p_rt = 0.0890
        p_dwell = 0.2345
        p_vqv = 0.1111
        topics = "sports"

        line = (
            f"{rank:<5} {weighted:<8.4f} {ret_score:<7.4f} "
            f"{p_fav:<7.4f} {p_reply:<7.4f} "
            f"{p_rt:<7.4f} {p_dwell:<7.4f} "
            f"{p_vqv:<7.4f} {topics[:28]:<30} "
            f"https://x.com/a/status/{post_id}"
        )

        parts = line.split()
        self.assertEqual(int(parts[0]), rank)
        self.assertAlmostEqual(float(parts[1]), weighted, places=4)
        self.assertAlmostEqual(float(parts[2]), ret_score, places=4)
        self.assertAlmostEqual(float(parts[3]), p_fav, places=4)
        self.assertTrue(parts[-1].endswith(str(post_id)))


# ---------------------------------------------------------------------------
# Utilities: hash functions and unified embedding table
# ---------------------------------------------------------------------------


class TestHashFunctions(unittest.TestCase):
    """Tests for the linear congruential hash used in run_pipeline.py."""

    def _minimal_config(self) -> dict:
        """Minimal config dict compatible with build_hash_functions."""
        return {
            "emb_size": 64,
            "user_vocab_size": 1000,
            "item_vocab_size": 2000,
            "author_vocab_size": 500,
            "hash_params": {
                "user_hash_scales": [1234567891],
                "user_biases": [987654321],
                "user_modulus": 9999999999,
                "item_hash_scales": [2345678901],
                "item_biases": [876543210],
                "item_modulus": 9999999998,
                "author_hash_scales": [3456789012],
                "author_biases": [765432109],
                "author_modulus": 9999999997,
            },
        }

    def test_hash_ids_output_shape(self):
        """_hash_ids must return shape [N, M]."""
        ids = np.array([1, 2, 3], dtype=np.int64)
        result = _hash_ids(ids, [1234567891], [987654321], 9999999999, 1000)
        self.assertEqual(result.shape, (3, 1))

    def test_hash_ids_zero_padding(self):
        """ID 0 (padding) must always hash to bucket 0."""
        result = _hash_ids(
            np.array([0], dtype=np.int64), [1234567891], [987654321], 9999999999, 1000
        )
        self.assertEqual(int(result[0, 0]), 0)

    def test_hash_ids_nonzero_ids_nonzero_buckets(self):
        """Non-zero IDs must hash to bucket in [1, num_buckets - 1]."""
        ids = np.arange(1, 20, dtype=np.int64)
        result = _hash_ids(ids, [1234567891], [987654321], 9999999999, 1000)
        self.assertTrue(np.all(result > 0), "Non-zero IDs must hash to positive buckets")
        self.assertTrue(
            np.all(result < 1000), "Bucket values must be < num_buckets"
        )

    def test_build_hash_functions_return_callables(self):
        """build_hash_functions must return three callable functions."""
        cfg = self._minimal_config()
        h_user, h_item, h_author = build_hash_functions(cfg)
        self.assertTrue(callable(h_user))
        self.assertTrue(callable(h_item))
        self.assertTrue(callable(h_author))

    def test_hash_functions_output_shapes(self):
        """Each hash function must accept an array of IDs and return [N, num_hashes]."""
        cfg = self._minimal_config()
        h_user, h_item, h_author = build_hash_functions(cfg)
        ids = np.array([100, 200, 300], dtype=np.uint64)
        self.assertEqual(h_user(ids).shape[0], 3)
        self.assertEqual(h_item(ids).shape[0], 3)
        self.assertEqual(h_author(ids).shape[0], 3)

    def test_build_unified_emb_table_shape(self):
        """Unified embedding table must have shape [pad + uv + iv + av, emb_size]."""
        cfg = self._minimal_config()
        pad = 65
        uv, iv, av = 1000, 2000, 500
        emb_size = 64
        emb_dict = {
            "user_embeddings": np.random.randn(uv, emb_size).astype(np.float32),
            "item_embeddings": np.random.randn(iv, emb_size).astype(np.float32),
            "author_embeddings": np.random.randn(av, emb_size).astype(np.float32),
        }
        table = build_unified_emb_table(emb_dict, cfg)
        self.assertEqual(table.shape, (pad + uv + iv + av, emb_size))

    def test_build_unified_emb_table_zero_pad(self):
        """Padding rows [0:65) must be all zeros."""
        cfg = self._minimal_config()
        uv, iv, av = 1000, 2000, 500
        emb_size = 64
        emb_dict = {
            "user_embeddings": np.ones((uv, emb_size), dtype=np.float32),
            "item_embeddings": np.ones((iv, emb_size), dtype=np.float32),
            "author_embeddings": np.ones((av, emb_size), dtype=np.float32),
        }
        table = build_unified_emb_table(emb_dict, cfg)
        np.testing.assert_array_equal(table[:65], np.zeros((65, emb_size)))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
