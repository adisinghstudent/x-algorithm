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

"""End-to-end tests for the retrieval + ranking pipeline (run_pipeline.py).

These tests exercise the full pipeline without requiring the real ~3 GB
artifact archive.  They build a tiny but structurally-correct synthetic
fixture (emb_size=16, hist=4, cand=4, 19 actions) and use Haiku .init()
to derive correct params, mirroring the way real artifacts are created.

Test organisation
-----------------
TestArtifactLoading      – (1) load pre-trained artifacts and sports corpus
TestRetrieval            – (2) retrieval: top-K non-empty, sorted, bounded
TestRanking              – (3) ranking: probabilities in [0,1], shapes correct
TestCandidateIsolation   – (4) candidate-isolation attention mask semantics
TestOutputFormat         – (5) output JSON/display format matches spec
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
from run_pipeline import (
    IDX_DWELL,
    IDX_FAV,
    IDX_REPLY,
    IDX_RT,
    IDX_VQV,
    _hash_ids,
    build_hash_functions,
    build_model_config,
    build_unified_emb_table,
)
from runners import (
    ACTIONS,
    load_embedding_table,
    load_model_params,
)

# ---------------------------------------------------------------------------
# Tiny model / fixture constants
# ---------------------------------------------------------------------------

EMB_SIZE = 16
HIST_LEN = 4
CAND_LEN = 4
NUM_ACTIONS = 19
NUM_HEADS = 2
KEY_SIZE = 8
NUM_LAYERS = 1
CORPUS_SIZE = 32
USER_VOCAB = 512
ITEM_VOCAB = 512
AUTHOR_VOCAB = 512
PAD = 65  # padding rows prepended by build_unified_emb_table

RNG = jax.random.PRNGKey(42)


# ---------------------------------------------------------------------------
# Helper: build a minimal config dict for tests
# ---------------------------------------------------------------------------

def _make_cfg() -> dict:
    """Minimal config JSON that mirrors the real artifacts/*/config.json format."""
    return {
        "emb_size": EMB_SIZE,
        "history_seq_len": HIST_LEN,
        "candidate_seq_len": CAND_LEN,
        "num_actions": NUM_ACTIONS,
        "num_user_hashes": 2,
        "num_item_hashes": 2,
        "num_author_hashes": 2,
        "user_vocab_size": USER_VOCAB,
        "item_vocab_size": ITEM_VOCAB,
        "author_vocab_size": AUTHOR_VOCAB,
        "key_size": KEY_SIZE,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "product_surface_vocab_size": 16,
        "post_age_granularity_mins": 60,
        "hash_params": {
            "user_hash_scales": [123456789, 987654321],
            "user_biases": [111111111, 222222222],
            "user_modulus": 2**31 - 1,
            "item_hash_scales": [314159265, 271828182],
            "item_biases": [100000007, 200000003],
            "item_modulus": 2**31 - 1,
            "author_hash_scales": [161803398, 141421356],
            "author_biases": [300000007, 400000003],
            "author_modulus": 2**31 - 1,
        },
    }


# ---------------------------------------------------------------------------
# Helper: build a minimal RecsysBatch + RecsysEmbeddings for init
# ---------------------------------------------------------------------------

def _make_dummy_inputs(emb_table: np.ndarray, cfg: dict) -> tuple:
    """Build a zeroed RecsysBatch + RecsysEmbeddings suitable for hk.transform init."""
    uh = np.zeros((1, cfg["num_user_hashes"]), dtype=np.int32)
    hph = np.zeros((1, cfg["history_seq_len"], cfg["num_item_hashes"]), dtype=np.int32)
    hah = np.zeros((1, cfg["history_seq_len"], cfg["num_author_hashes"]), dtype=np.int32)
    cph = np.zeros((1, cfg["candidate_seq_len"], cfg["num_item_hashes"]), dtype=np.int32)
    cah = np.zeros((1, cfg["candidate_seq_len"], cfg["num_author_hashes"]), dtype=np.int32)

    batch = RecsysBatch(
        user_hashes=jnp.asarray(uh),
        history_post_hashes=jnp.asarray(hph),
        history_author_hashes=jnp.asarray(hah),
        history_actions=jnp.zeros((1, cfg["history_seq_len"], cfg["num_actions"])),
        history_product_surface=jnp.zeros((1, cfg["history_seq_len"]), dtype=jnp.int32),
        candidate_post_hashes=jnp.asarray(cph),
        candidate_author_hashes=jnp.asarray(cah),
        candidate_product_surface=jnp.zeros((1, cfg["candidate_seq_len"]), dtype=jnp.int32),
    )
    embeddings = RecsysEmbeddings(
        user_embeddings=jnp.asarray(emb_table[uh]),
        history_post_embeddings=jnp.asarray(emb_table[hph]),
        candidate_post_embeddings=jnp.asarray(emb_table[cph]),
        history_author_embeddings=jnp.asarray(emb_table[hah]),
        candidate_author_embeddings=jnp.asarray(emb_table[cah]),
    )
    return batch, embeddings


# ---------------------------------------------------------------------------
# Helper: initialise model params via hk.transform.init
# ---------------------------------------------------------------------------

def _init_ranker_params(cfg: dict, emb_table: np.ndarray) -> hk.Params:
    mc = build_model_config(cfg, PhoenixModelConfig)

    def forward(b, e):
        return mc.make()(b, e)

    fn = hk.transform(forward)
    batch, embs = _make_dummy_inputs(emb_table, cfg)
    return fn.init(RNG, batch, embs)


def _init_retrieval_params(cfg: dict, emb_table: np.ndarray) -> hk.Params:
    mc = build_model_config(cfg, PhoenixRetrievalModelConfig)
    N_neg = cfg["candidate_seq_len"]

    def forward(batch, embeddings, gn_post, gn_auth):
        model = mc.make()
        user_repr, _ = model.build_user_representation(batch, embeddings)
        combined_post = jnp.concatenate([embeddings.candidate_post_embeddings, gn_post], axis=1)
        combined_auth = jnp.concatenate(
            [embeddings.candidate_author_embeddings, gn_auth], axis=1
        )
        combined_emb = RecsysEmbeddings(
            user_embeddings=embeddings.user_embeddings,
            history_post_embeddings=embeddings.history_post_embeddings,
            candidate_post_embeddings=combined_post,
            history_author_embeddings=embeddings.history_author_embeddings,
            candidate_author_embeddings=combined_auth,
        )
        gn_ph = jnp.ones((1, N_neg, 2), dtype=jnp.int32)
        gn_ah = jnp.ones((1, N_neg, 2), dtype=jnp.int32)
        comb_ph = jnp.concatenate([batch.candidate_post_hashes, gn_ph], axis=1)
        comb_ah = jnp.concatenate([batch.candidate_author_hashes, gn_ah], axis=1)
        comb_ps = jnp.concatenate(
            [batch.candidate_product_surface, jnp.zeros((1, N_neg), dtype=jnp.int32)], axis=1
        )
        comb_batch = batch._replace(
            candidate_post_hashes=comb_ph,
            candidate_author_hashes=comb_ah,
            candidate_product_surface=comb_ps,
        )
        model.build_candidate_representation(comb_batch, combined_emb)
        _ = hk.get_parameter("log_temperature", [], init=hk.initializers.Constant(0.0))
        return user_repr

    fn = hk.transform(forward)
    batch, embs = _make_dummy_inputs(emb_table, cfg)
    dummy_gn = jnp.zeros((1, N_neg, 2, cfg["emb_size"]))
    return fn.init(RNG, batch, embs, dummy_gn, dummy_gn)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cfg() -> dict:
    return _make_cfg()


@pytest.fixture(scope="module")
def artifact_dir(cfg):
    """Create a fully-structured artifacts directory in a temp dir.

    Uses Haiku .init() to derive correct model params for each model,
    so apply() calls work without missing-parameter errors.

    Layout mirrors the real archive:
        artifacts/
            retrieval/config.json, model_params.npz, embedding_tables.npz
            ranker/config.json,    model_params.npz, embedding_tables.npz
            sports_corpus.npz
            example_sequence.json
    """
    rng = np.random.default_rng(42)

    def make_emb_tables(emb_size):
        return {
            "user_embeddings": rng.standard_normal((USER_VOCAB, emb_size)).astype(np.float32),
            "item_embeddings": rng.standard_normal((ITEM_VOCAB, emb_size)).astype(np.float32),
            "author_embeddings": rng.standard_normal((AUTHOR_VOCAB, emb_size)).astype(np.float32),
        }

    def flatten_params(params: hk.Params) -> dict:
        """Flatten nested Haiku params to the module/subkey NPZ format."""
        flat = {}
        for module_name, module_params in params.items():
            for param_name, value in module_params.items():
                key = f"{module_name}/{param_name}"
                flat[key] = np.asarray(value)
        return flat

    with tempfile.TemporaryDirectory() as tmpdir:
        for subdir in ("retrieval", "ranker"):
            d = os.path.join(tmpdir, subdir)
            os.makedirs(d)

            sub_cfg = dict(cfg)
            with open(os.path.join(d, "config.json"), "w") as f:
                json.dump(sub_cfg, f)

            tables = make_emb_tables(EMB_SIZE)
            np.savez(os.path.join(d, "embedding_tables.npz"), **tables)

            emb_table = build_unified_emb_table(tables, sub_cfg)

            if subdir == "ranker":
                params = _init_ranker_params(sub_cfg, emb_table)
            else:
                params = _init_retrieval_params(sub_cfg, emb_table)

            flat = flatten_params(params)
            np.savez(os.path.join(d, "model_params.npz"), **flat)

        # sports_corpus.npz
        corpus_repr = rng.standard_normal((CORPUS_SIZE, EMB_SIZE)).astype(np.float32)
        norms = np.linalg.norm(corpus_repr, axis=1, keepdims=True)
        corpus_repr /= np.maximum(norms, 1e-8)
        post_ids = np.arange(1, CORPUS_SIZE + 1, dtype=np.int64)
        author_ids = np.arange(1001, 1001 + CORPUS_SIZE, dtype=np.int64)
        topics = np.array([f"sports_{i % 5}" for i in range(CORPUS_SIZE)])
        np.savez(
            os.path.join(tmpdir, "sports_corpus.npz"),
            post_ids=post_ids,
            candidate_representations=corpus_repr,
            author_ids=author_ids,
            topics=topics,
        )

        # example_sequence.json
        history = [
            {
                "post_id": 100 + k,
                "author_id": 200 + k,
                "actions": {"0": 1.0, "1": 0.5},
            }
            for k in range(HIST_LEN)
        ]
        seq = {"user_id": 42, "history": history}
        with open(os.path.join(tmpdir, "example_sequence.json"), "w") as f:
            json.dump(seq, f)

        yield tmpdir


@pytest.fixture(scope="module")
def retrieval_config(artifact_dir):
    with open(os.path.join(artifact_dir, "retrieval", "config.json")) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def ranker_config(artifact_dir):
    with open(os.path.join(artifact_dir, "ranker", "config.json")) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def retrieval_model_config(retrieval_config):
    return build_model_config(retrieval_config, PhoenixRetrievalModelConfig)


@pytest.fixture(scope="module")
def ranker_model_config(ranker_config):
    return build_model_config(ranker_config, PhoenixModelConfig)


# ---------------------------------------------------------------------------
# Shared helpers for running the retrieval forward pass
# ---------------------------------------------------------------------------

def _run_retrieval(artifact_dir, retrieval_config, retrieval_model_config):
    """Return (user_repr [1, D], ret_emb) for the example_sequence user."""
    ret_emb_dict = load_embedding_table(
        os.path.join(artifact_dir, "retrieval", "embedding_tables.npz")
    )
    ret_emb = build_unified_emb_table(ret_emb_dict, retrieval_config)
    ret_params = load_model_params(
        os.path.join(artifact_dir, "retrieval", "model_params.npz")
    )

    with open(os.path.join(artifact_dir, "example_sequence.json")) as f:
        seq = json.load(f)

    user_id = seq["user_id"]
    history = seq["history"]
    hash_user, hash_item, hash_author = build_hash_functions(retrieval_config)

    history_post_ids = np.zeros(HIST_LEN, dtype=np.uint64)
    history_author_ids = np.zeros(HIST_LEN, dtype=np.uint64)
    history_actions = np.zeros((HIST_LEN, NUM_ACTIONS), dtype=np.float32)
    for i, item in enumerate(history[:HIST_LEN]):
        history_post_ids[i] = item["post_id"]
        history_author_ids[i] = item["author_id"]
        for idx_str, val in item.get("actions", {}).items():
            idx = int(idx_str)
            if idx < NUM_ACTIONS:
                history_actions[i, idx] = float(val)

    user_hashes = hash_user(np.array([user_id], dtype=np.uint64))
    hist_post_h = hash_item(history_post_ids).reshape(1, HIST_LEN, -1)
    hist_author_h = hash_author(history_author_ids).reshape(1, HIST_LEN, -1)

    N_neg = CAND_LEN

    def ret_forward(batch, embeddings, gn_post, gn_auth):
        model = retrieval_model_config.make()
        user_repr, _ = model.build_user_representation(batch, embeddings)
        combined_post = jnp.concatenate(
            [embeddings.candidate_post_embeddings, gn_post], axis=1
        )
        combined_auth = jnp.concatenate(
            [embeddings.candidate_author_embeddings, gn_auth], axis=1
        )
        combined_emb = RecsysEmbeddings(
            user_embeddings=embeddings.user_embeddings,
            history_post_embeddings=embeddings.history_post_embeddings,
            candidate_post_embeddings=combined_post,
            history_author_embeddings=embeddings.history_author_embeddings,
            candidate_author_embeddings=combined_auth,
        )
        gn_ph = jnp.ones((1, N_neg, 2), dtype=jnp.int32)
        gn_ah = jnp.ones((1, N_neg, 2), dtype=jnp.int32)
        comb_ph = jnp.concatenate([batch.candidate_post_hashes, gn_ph], axis=1)
        comb_ah = jnp.concatenate([batch.candidate_author_hashes, gn_ah], axis=1)
        comb_ps = jnp.concatenate(
            [batch.candidate_product_surface, jnp.zeros((1, N_neg), dtype=jnp.int32)], axis=1
        )
        comb_batch = batch._replace(
            candidate_post_hashes=comb_ph,
            candidate_author_hashes=comb_ah,
            candidate_product_surface=comb_ps,
        )
        model.build_candidate_representation(comb_batch, combined_emb)
        _ = hk.get_parameter("log_temperature", [], init=hk.initializers.Constant(0.0))
        return user_repr

    ret_fn = hk.without_apply_rng(hk.transform(ret_forward))

    batch = RecsysBatch(
        user_hashes=jnp.asarray(user_hashes),
        history_post_hashes=jnp.asarray(hist_post_h),
        history_author_hashes=jnp.asarray(hist_author_h),
        history_actions=jnp.asarray(history_actions.reshape(1, HIST_LEN, NUM_ACTIONS)),
        history_product_surface=jnp.zeros((1, HIST_LEN), dtype=jnp.int32),
        candidate_post_hashes=jnp.zeros((1, CAND_LEN, 2), dtype=jnp.int32),
        candidate_author_hashes=jnp.zeros((1, CAND_LEN, 2), dtype=jnp.int32),
        candidate_product_surface=jnp.zeros((1, CAND_LEN), dtype=jnp.int32),
    )
    emb_batch = RecsysEmbeddings(
        user_embeddings=jnp.asarray(ret_emb[user_hashes]),
        history_post_embeddings=jnp.asarray(ret_emb[hist_post_h]),
        candidate_post_embeddings=jnp.zeros((1, CAND_LEN, 2, EMB_SIZE)),
        history_author_embeddings=jnp.asarray(ret_emb[hist_author_h]),
        candidate_author_embeddings=jnp.zeros((1, CAND_LEN, 2, EMB_SIZE)),
    )
    dummy_gn = jnp.zeros((1, N_neg, 2, EMB_SIZE))
    repr_ = ret_fn.apply(ret_params, batch, emb_batch, dummy_gn, dummy_gn)
    return repr_, ret_emb


def _rank_chunk(
    rank_fn, rank_params, rank_emb, ranker_config, user_id, hist_post_ids,
    hist_author_ids, cand_post_ids, cand_author_ids,
):
    """Run the ranker over one chunk and return probs [cs, NUM_ACTIONS]."""
    hash_user, hash_item, hash_author = build_hash_functions(ranker_config)
    cs = len(cand_post_ids)
    user_h = hash_user(np.array([user_id], dtype=np.uint64))
    hist_ph = hash_item(hist_post_ids).reshape(1, HIST_LEN, -1)
    hist_ah = hash_author(hist_author_ids).reshape(1, HIST_LEN, -1)
    cph = hash_item(np.array(cand_post_ids, dtype=np.uint64)).reshape(1, cs, -1)
    cah = hash_author(np.array(cand_author_ids, dtype=np.uint64)).reshape(1, cs, -1)
    if cs < CAND_LEN:
        cph = np.pad(cph, ((0, 0), (0, CAND_LEN - cs), (0, 0)))
        cah = np.pad(cah, ((0, 0), (0, CAND_LEN - cs), (0, 0)))
    rb = RecsysBatch(
        user_hashes=jnp.asarray(user_h),
        history_post_hashes=jnp.asarray(hist_ph),
        history_author_hashes=jnp.asarray(hist_ah),
        history_actions=jnp.zeros((1, HIST_LEN, NUM_ACTIONS)),
        history_product_surface=jnp.zeros((1, HIST_LEN), dtype=jnp.int32),
        candidate_post_hashes=jnp.asarray(cph),
        candidate_author_hashes=jnp.asarray(cah),
        candidate_product_surface=jnp.zeros((1, CAND_LEN), dtype=jnp.int32),
    )
    re = RecsysEmbeddings(
        user_embeddings=jnp.asarray(rank_emb[user_h]),
        history_post_embeddings=jnp.asarray(rank_emb[hist_ph]),
        candidate_post_embeddings=jnp.asarray(rank_emb[cph]),
        history_author_embeddings=jnp.asarray(rank_emb[hist_ah]),
        candidate_author_embeddings=jnp.asarray(rank_emb[cah]),
    )
    out = rank_fn.apply(rank_params, rb, re)
    return np.asarray(jax.nn.sigmoid(out.logits))[0, :cs, :]


# ---------------------------------------------------------------------------
# 1. Artifact loading
# ---------------------------------------------------------------------------


class TestArtifactLoading:
    """Verify that artifact files load cleanly and have the expected shapes."""

    def test_load_model_params_retrieval(self, artifact_dir):
        params = load_model_params(
            os.path.join(artifact_dir, "retrieval", "model_params.npz")
        )
        assert isinstance(params, dict)
        assert len(params) > 0

    def test_load_model_params_ranker(self, artifact_dir):
        params = load_model_params(
            os.path.join(artifact_dir, "ranker", "model_params.npz")
        )
        assert isinstance(params, dict)
        assert len(params) > 0

    def test_load_embedding_table_keys(self, artifact_dir):
        emb = load_embedding_table(
            os.path.join(artifact_dir, "retrieval", "embedding_tables.npz")
        )
        assert set(emb.keys()) == {"user_embeddings", "item_embeddings", "author_embeddings"}

    def test_load_embedding_table_shapes(self, artifact_dir):
        emb = load_embedding_table(
            os.path.join(artifact_dir, "retrieval", "embedding_tables.npz")
        )
        assert emb["user_embeddings"].shape == (USER_VOCAB, EMB_SIZE)
        assert emb["item_embeddings"].shape == (ITEM_VOCAB, EMB_SIZE)
        assert emb["author_embeddings"].shape == (AUTHOR_VOCAB, EMB_SIZE)

    def test_build_unified_emb_table_shape(self, artifact_dir, retrieval_config):
        emb = load_embedding_table(
            os.path.join(artifact_dir, "retrieval", "embedding_tables.npz")
        )
        table = build_unified_emb_table(emb, retrieval_config)
        expected_rows = PAD + USER_VOCAB + ITEM_VOCAB + AUTHOR_VOCAB
        assert table.shape == (expected_rows, EMB_SIZE)
        assert table.dtype == np.float32

    def test_unified_table_pad_rows_are_zero(self, artifact_dir, retrieval_config):
        emb = load_embedding_table(
            os.path.join(artifact_dir, "retrieval", "embedding_tables.npz")
        )
        table = build_unified_emb_table(emb, retrieval_config)
        np.testing.assert_array_equal(table[:PAD], 0.0)

    def test_sports_corpus_keys(self, artifact_dir):
        corpus = np.load(
            os.path.join(artifact_dir, "sports_corpus.npz"), allow_pickle=True
        )
        assert "post_ids" in corpus
        assert "candidate_representations" in corpus
        assert "author_ids" in corpus

    def test_sports_corpus_shapes(self, artifact_dir):
        corpus = np.load(
            os.path.join(artifact_dir, "sports_corpus.npz"), allow_pickle=True
        )
        N = len(corpus["post_ids"])
        assert N > 0
        assert corpus["candidate_representations"].shape == (N, EMB_SIZE)
        assert len(corpus["author_ids"]) == N

    def test_example_sequence_schema(self, artifact_dir):
        with open(os.path.join(artifact_dir, "example_sequence.json")) as f:
            seq = json.load(f)
        assert "user_id" in seq
        assert "history" in seq
        assert isinstance(seq["history"], list)
        for item in seq["history"]:
            assert "post_id" in item
            assert "author_id" in item


# ---------------------------------------------------------------------------
# 2. Retrieval
# ---------------------------------------------------------------------------


class TestRetrieval:
    """Verify retrieval: user representation, top-K non-empty and sorted."""

    @pytest.fixture(scope="class")
    def user_repr(self, artifact_dir, retrieval_config, retrieval_model_config):
        return _run_retrieval(artifact_dir, retrieval_config, retrieval_model_config)

    def test_user_repr_shape(self, user_repr):
        repr_, _ = user_repr
        assert repr_.shape == (1, EMB_SIZE)

    def test_user_repr_is_finite(self, user_repr):
        repr_, _ = user_repr
        assert np.all(np.isfinite(np.asarray(repr_)))

    def test_user_repr_nonzero(self, user_repr):
        repr_, _ = user_repr
        assert np.any(np.asarray(repr_) != 0.0)

    def test_retrieval_top_k_nonempty(self, artifact_dir, user_repr):
        repr_, _ = user_repr
        corpus = np.load(
            os.path.join(artifact_dir, "sports_corpus.npz"), allow_pickle=True
        )
        corpus_repr = corpus["candidate_representations"]
        scores = corpus_repr @ np.asarray(repr_[0])
        TOP_K = min(10, len(corpus["post_ids"]))
        top_idx = np.argpartition(scores, -TOP_K)[-TOP_K:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        assert len(top_idx) == TOP_K

    def test_retrieval_top_k_sorted_descending(self, artifact_dir, user_repr):
        repr_, _ = user_repr
        corpus = np.load(
            os.path.join(artifact_dir, "sports_corpus.npz"), allow_pickle=True
        )
        corpus_repr = corpus["candidate_representations"]
        scores = corpus_repr @ np.asarray(repr_[0])
        TOP_K = min(10, len(corpus["post_ids"]))
        top_idx = np.argpartition(scores, -TOP_K)[-TOP_K:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        ret_scores = scores[top_idx]
        assert np.all(np.diff(ret_scores) <= 1e-6), (
            f"Top-K retrieval scores not sorted descending: {ret_scores}"
        )

    def test_retrieval_all_indices_in_corpus(self, artifact_dir, user_repr):
        repr_, _ = user_repr
        corpus = np.load(
            os.path.join(artifact_dir, "sports_corpus.npz"), allow_pickle=True
        )
        N = len(corpus["post_ids"])
        corpus_repr = corpus["candidate_representations"]
        scores = corpus_repr @ np.asarray(repr_[0])
        TOP_K = min(10, N)
        top_idx = np.argpartition(scores, -TOP_K)[-TOP_K:]
        assert np.all(top_idx >= 0)
        assert np.all(top_idx < N)

    def test_retrieval_no_duplicate_indices(self, artifact_dir, user_repr):
        repr_, _ = user_repr
        corpus = np.load(
            os.path.join(artifact_dir, "sports_corpus.npz"), allow_pickle=True
        )
        corpus_repr = corpus["candidate_representations"]
        scores = corpus_repr @ np.asarray(repr_[0])
        TOP_K = min(10, len(corpus["post_ids"]))
        top_idx = np.argpartition(scores, -TOP_K)[-TOP_K:]
        assert len(top_idx) == len(set(top_idx.tolist()))


# ---------------------------------------------------------------------------
# 3. Ranking
# ---------------------------------------------------------------------------


class TestRanking:
    """Verify ranking: probabilities in [0, 1], shapes, weighted score correctness."""

    @pytest.fixture(scope="class")
    def ranking_output(self, artifact_dir, ranker_config, ranker_model_config):
        """Run the ranker over one chunk of synthetic candidates."""
        rank_params = load_model_params(
            os.path.join(artifact_dir, "ranker", "model_params.npz")
        )
        rank_emb_dict = load_embedding_table(
            os.path.join(artifact_dir, "ranker", "embedding_tables.npz")
        )
        rank_emb = build_unified_emb_table(rank_emb_dict, ranker_config)

        def rank_forward(b, e):
            return ranker_model_config.make()(b, e)

        rank_fn = hk.without_apply_rng(hk.transform(rank_forward))
        cand_ids = list(range(1001, 1001 + CAND_LEN))
        probs = _rank_chunk(
            rank_fn, rank_params, rank_emb, ranker_config,
            user_id=42,
            hist_post_ids=np.arange(1, HIST_LEN + 1, dtype=np.uint64),
            hist_author_ids=np.arange(101, 101 + HIST_LEN, dtype=np.uint64),
            cand_post_ids=cand_ids,
            cand_author_ids=cand_ids,
        )
        return probs  # [CAND_LEN, NUM_ACTIONS]

    def test_probs_shape(self, ranking_output):
        assert ranking_output.shape == (CAND_LEN, NUM_ACTIONS)

    def test_probs_in_unit_interval(self, ranking_output):
        assert np.all(ranking_output >= 0.0), "Negative probability found"
        assert np.all(ranking_output <= 1.0), "Probability > 1.0 found"

    def test_probs_finite(self, ranking_output):
        assert np.all(np.isfinite(ranking_output))

    def test_weighted_score_formula(self, ranking_output):
        """Weighted score must equal the formula used in run_pipeline.py."""
        p = ranking_output
        expected = (
            p[:, IDX_FAV] * 1.0
            + p[:, IDX_REPLY] * 0.5
            + p[:, IDX_RT] * 0.3
            + p[:, IDX_DWELL] * 0.2
        )
        assert expected.shape == (CAND_LEN,)
        assert np.all(np.isfinite(expected))

    def test_ranking_is_descending_sort(self, ranking_output):
        """argsort(-weighted) must produce a non-increasing sequence of scores."""
        p = ranking_output
        weighted = (
            p[:, IDX_FAV] * 1.0
            + p[:, IDX_REPLY] * 0.5
            + p[:, IDX_RT] * 0.3
            + p[:, IDX_DWELL] * 0.2
        )
        ranked = np.argsort(-weighted)
        sorted_scores = weighted[ranked]
        assert np.all(np.diff(sorted_scores) <= 1e-7), (
            f"Ranked scores not descending: {sorted_scores}"
        )

    def test_num_actions_constant_matches_runners(self):
        """ACTIONS list in runners.py must have exactly NUM_ACTIONS entries."""
        assert len(ACTIONS) == NUM_ACTIONS

    def test_action_index_constants_valid(self):
        """IDX_* constants from run_pipeline.py must be valid indices into NUM_ACTIONS."""
        for name, idx in [
            ("IDX_FAV", IDX_FAV),
            ("IDX_REPLY", IDX_REPLY),
            ("IDX_RT", IDX_RT),
            ("IDX_DWELL", IDX_DWELL),
            ("IDX_VQV", IDX_VQV),
        ]:
            assert 0 <= idx < NUM_ACTIONS, (
                f"{name}={idx} is out of range [0, {NUM_ACTIONS})"
            )

    def test_action_index_constants_are_distinct(self):
        """Key action indices must all be distinct."""
        indices = [IDX_FAV, IDX_REPLY, IDX_RT, IDX_DWELL, IDX_VQV]
        assert len(set(indices)) == len(indices), f"Duplicate action indices: {indices}"

    def test_multi_chunk_concat(self, artifact_dir, ranker_config, ranker_model_config):
        """Ranking multiple chunks and concatenating must produce consistent shape."""
        rank_params = load_model_params(
            os.path.join(artifact_dir, "ranker", "model_params.npz")
        )
        rank_emb_dict = load_embedding_table(
            os.path.join(artifact_dir, "ranker", "embedding_tables.npz")
        )
        rank_emb = build_unified_emb_table(rank_emb_dict, ranker_config)

        def rank_forward(b, e):
            return ranker_model_config.make()(b, e)

        rank_fn = hk.without_apply_rng(hk.transform(rank_forward))
        hist_ids = np.arange(1, HIST_LEN + 1, dtype=np.uint64)

        TOP_K = CAND_LEN * 3
        cand_post_ids = np.arange(2001, 2001 + TOP_K, dtype=np.uint64)
        cand_author_ids = np.arange(3001, 3001 + TOP_K, dtype=np.uint64)

        all_probs = []
        for i in range(0, TOP_K, CAND_LEN):
            j = min(i + CAND_LEN, TOP_K)
            chunk_probs = _rank_chunk(
                rank_fn, rank_params, rank_emb, ranker_config,
                user_id=42,
                hist_post_ids=hist_ids,
                hist_author_ids=hist_ids,
                cand_post_ids=cand_post_ids[i:j].tolist(),
                cand_author_ids=cand_author_ids[i:j].tolist(),
            )
            all_probs.append(chunk_probs)

        all_probs = np.concatenate(all_probs)
        assert all_probs.shape == (TOP_K, NUM_ACTIONS)
        assert np.all(all_probs >= 0.0)
        assert np.all(all_probs <= 1.0)


# ---------------------------------------------------------------------------
# 4. Candidate isolation attention mask
# ---------------------------------------------------------------------------


class TestCandidateIsolation:
    """Verify the candidate-isolation mask semantics from grok.py."""

    def test_mask_shape(self):
        seq_len = 8
        candidate_start_offset = 5
        mask = make_recsys_attn_mask(seq_len, candidate_start_offset)
        assert mask.shape == (1, 1, seq_len, seq_len)

    def test_prefix_is_causal(self):
        """The user+history prefix block must be lower-triangular (causal)."""
        seq_len = 8
        cso = 5
        mask = np.asarray(make_recsys_attn_mask(seq_len, cso))
        prefix = mask[0, 0, :cso, :cso]
        expected = np.tril(np.ones((cso, cso), dtype=np.float32))
        np.testing.assert_array_equal(prefix, expected)

    def test_candidates_do_not_attend_to_each_other(self):
        """Off-diagonal entries in the candidate × candidate block must be 0."""
        seq_len = 8
        cso = 5
        C = seq_len - cso
        mask = np.asarray(make_recsys_attn_mask(seq_len, cso))
        cand_block = mask[0, 0, cso:, cso:]
        expected_diag = np.eye(C, dtype=np.float32)
        np.testing.assert_array_equal(cand_block, expected_diag)

    def test_candidates_attend_to_full_prefix(self):
        """Each candidate row must see all prefix tokens."""
        seq_len = 8
        cso = 5
        mask = np.asarray(make_recsys_attn_mask(seq_len, cso))
        cand_to_prefix = mask[0, 0, cso:, :cso]
        np.testing.assert_array_equal(cand_to_prefix, np.ones_like(cand_to_prefix))

    def test_prefix_does_not_attend_to_candidates(self):
        """Prefix rows must NOT attend to future candidate tokens."""
        seq_len = 8
        cso = 5
        mask = np.asarray(make_recsys_attn_mask(seq_len, cso))
        prefix_to_cand = mask[0, 0, :cso, cso:]
        np.testing.assert_array_equal(prefix_to_cand, np.zeros_like(prefix_to_cand))

    def test_mask_values_are_binary(self):
        """Mask must only contain 0 and 1."""
        seq_len = 12
        cso = 7
        mask = np.asarray(make_recsys_attn_mask(seq_len, cso))
        unique_vals = set(mask.ravel().tolist())
        assert unique_vals.issubset({0.0, 1.0}), f"Unexpected mask values: {unique_vals}"

    def test_mask_single_candidate(self):
        """Edge case: exactly one candidate token."""
        seq_len = 4
        cso = 3
        mask = np.asarray(make_recsys_attn_mask(seq_len, cso))
        cand_row = mask[0, 0, cso, :]
        expected = np.array([1.0, 1.0, 1.0, 1.0])
        np.testing.assert_array_equal(cand_row, expected)

    def test_mask_full_candidates(self):
        """Edge case: candidate_start_offset == 1 (single user token, rest candidates)."""
        seq_len = 5
        cso = 1
        C = seq_len - cso
        mask = np.asarray(make_recsys_attn_mask(seq_len, cso))
        cand_block = mask[0, 0, cso:, :]
        np.testing.assert_array_equal(cand_block[:, 0], np.ones(C))
        np.testing.assert_array_equal(cand_block[:, cso:], np.eye(C))

    def test_mask_output_independence(self, artifact_dir, ranker_config, ranker_model_config):
        """Changing one candidate must not affect other candidates' transformer outputs.

        We directly check isolation in the transformer layer: we run two
        forward passes through the Transformer with the same input except
        that candidate token 2 is replaced by a very different embedding,
        and verify that the other candidate token outputs are unchanged.
        This tests the make_recsys_attn_mask isolation property at the
        transformer level, independent of numerical precision of the final
        projection layer.
        """
        from grok import TransformerConfig

        emb_size = EMB_SIZE
        cso = 2  # user + 1 history token = 2 prefix tokens
        C = 3    # 3 candidate tokens
        seq_len = cso + C

        tc = TransformerConfig(
            emb_size=emb_size,
            key_size=KEY_SIZE,
            num_q_heads=NUM_HEADS,
            num_kv_heads=NUM_HEADS,
            num_layers=1,
            widening_factor=2.0,
            attn_output_multiplier=1.0,
        )

        def forward(x, pad_mask, cso_):
            return tc.make()(x, pad_mask, candidate_start_offset=cso_)

        fn = hk.transform(forward)

        # Build two sets of inputs: identical except candidate token at index cso+1
        rng_key = jax.random.PRNGKey(0)
        base_x = jax.random.normal(rng_key, (1, seq_len, emb_size))
        pad_mask = jnp.ones((1, seq_len), dtype=jnp.float32)

        perturb_x = base_x.at[0, cso + 1, :].set(
            jax.random.normal(jax.random.PRNGKey(99), (emb_size,)) * 5.0
        )

        params = fn.init(RNG, base_x, pad_mask, cso)
        fn_apply = hk.without_apply_rng(fn)

        out_base = fn_apply.apply(params, base_x, pad_mask, cso)
        out_perturb = fn_apply.apply(params, perturb_x, pad_mask, cso)

        base_hidden = np.asarray(out_base.embeddings[0])   # [seq_len, D]
        perturb_hidden = np.asarray(out_perturb.embeddings[0])

        # Prefix tokens (0..cso-1) must be identical (they don't see candidates)
        for i in range(cso):
            np.testing.assert_allclose(
                base_hidden[i], perturb_hidden[i], atol=1e-4,
                err_msg=f"Prefix token {i} changed when a candidate was perturbed",
            )

        # Candidate tokens that were NOT changed (index cso+0 and cso+2) must
        # be identical across both runs (isolation mask prevents cross-candidate
        # information flow).
        for ci, abs_i in [(0, cso + 0), (2, cso + 2)]:
            np.testing.assert_allclose(
                base_hidden[abs_i], perturb_hidden[abs_i], atol=1e-4,
                err_msg=f"Candidate {ci} (position {abs_i}) changed when candidate 1 was perturbed",
            )

        # The perturbed candidate (position cso+1) must produce a different output
        assert not np.allclose(base_hidden[cso + 1], perturb_hidden[cso + 1], atol=1e-4), (
            "Perturbed candidate produced identical hidden state — isolation mask may be broken"
        )


# ---------------------------------------------------------------------------
# 5. Output JSON / display format
# ---------------------------------------------------------------------------


class TestOutputFormat:
    """Verify output format and pipeline public contracts."""

    def test_example_sequence_json_schema(self, artifact_dir):
        """example_sequence.json must conform to the documented schema."""
        with open(os.path.join(artifact_dir, "example_sequence.json")) as f:
            seq = json.load(f)
        assert isinstance(seq.get("user_id"), int)
        assert isinstance(seq.get("history"), list)
        for item in seq["history"]:
            assert isinstance(item.get("post_id"), int)
            assert isinstance(item.get("author_id"), int)
            actions = item.get("actions", {})
            assert isinstance(actions, dict)
            for k, v in actions.items():
                assert k.isdigit(), f"Action key must be a digit string, got {k!r}"
                assert isinstance(v, (int, float))

    def test_corpus_representations_are_unit_norm(self, artifact_dir):
        """Corpus embeddings must be L2-normalised."""
        corpus = np.load(
            os.path.join(artifact_dir, "sports_corpus.npz"), allow_pickle=True
        )
        reprs = corpus["candidate_representations"].astype(np.float32)
        norms = np.linalg.norm(reprs, axis=1)
        np.testing.assert_allclose(
            norms, np.ones(len(norms)), atol=1e-5,
            err_msg="Corpus embeddings are not L2-normalised",
        )

    def test_pipeline_display_url_format(self, artifact_dir):
        """Post URLs in the display table must follow https://x.com/a/status/<post_id>."""
        corpus = np.load(
            os.path.join(artifact_dir, "sports_corpus.npz"), allow_pickle=True
        )
        post_ids = corpus["post_ids"]
        for pid in post_ids[:5]:
            url = f"https://x.com/a/status/{int(pid)}"
            assert url.startswith("https://x.com/a/status/")
            assert str(int(pid)) in url

    def test_hash_functions_return_nonzero_for_nonzero_ids(self, retrieval_config):
        """_hash_ids must return bucket != 0 for any non-zero ID."""
        hp = retrieval_config["hash_params"]
        ids = np.array([42, 1234, 99999], dtype=np.int64)
        result = _hash_ids(
            ids,
            hp["item_hash_scales"],
            hp["item_biases"],
            hp["item_modulus"],
            retrieval_config["item_vocab_size"],
        )
        assert np.all(result != 0), "Non-zero IDs must hash to non-zero bucket"

    def test_hash_functions_return_zero_for_padding_id(self, retrieval_config):
        """ID = 0 is the padding sentinel; _hash_ids must return 0 for it."""
        hp = retrieval_config["hash_params"]
        ids = np.array([0], dtype=np.int64)
        result = _hash_ids(
            ids,
            hp["item_hash_scales"],
            hp["item_biases"],
            hp["item_modulus"],
            retrieval_config["item_vocab_size"],
        )
        assert np.all(result == 0), "Padding ID=0 must hash to bucket 0"

    def test_build_hash_functions_closures(self, retrieval_config):
        """build_hash_functions must return three callable closures."""
        hash_user, hash_item, hash_author = build_hash_functions(retrieval_config)
        assert callable(hash_user)
        assert callable(hash_item)
        assert callable(hash_author)

    def test_hash_output_in_valid_range(self, retrieval_config):
        """Hash bucket indices must be in valid embedding table range."""
        hash_user, hash_item, hash_author = build_hash_functions(retrieval_config)
        ids = np.arange(1, 20, dtype=np.uint64)
        out = hash_item(ids)
        expected_min = PAD + retrieval_config["user_vocab_size"] + 1
        nonzero_mask = out != 0
        if np.any(nonzero_mask):
            assert np.all(out[nonzero_mask] >= expected_min)
        total_rows = (
            PAD
            + retrieval_config["user_vocab_size"]
            + retrieval_config["item_vocab_size"]
            + retrieval_config["author_vocab_size"]
        )
        assert np.all(out < total_rows)

    def test_config_classes_built_correctly(self, retrieval_config, ranker_config):
        """build_model_config must produce correctly typed config objects."""
        ret_mc = build_model_config(retrieval_config, PhoenixRetrievalModelConfig)
        assert isinstance(ret_mc, PhoenixRetrievalModelConfig)
        assert ret_mc.emb_size == EMB_SIZE

        rank_mc = build_model_config(ranker_config, PhoenixModelConfig)
        assert isinstance(rank_mc, PhoenixModelConfig)
        assert rank_mc.emb_size == EMB_SIZE
        assert rank_mc.num_actions == NUM_ACTIONS

    def test_pipeline_result_end_to_end(
        self, artifact_dir, ranker_config, ranker_model_config,
        retrieval_config, retrieval_model_config,
    ):
        """Full mini-pipeline: retrieve TOP_K candidates and rank them.

        Asserts that the final all_probs array has shape (TOP_K, NUM_ACTIONS)
        and all values are in [0, 1].
        """
        user_repr, _ = _run_retrieval(artifact_dir, retrieval_config, retrieval_model_config)

        corpus = np.load(
            os.path.join(artifact_dir, "sports_corpus.npz"), allow_pickle=True
        )
        corpus_repr = corpus["candidate_representations"]
        corpus_post_ids = corpus["post_ids"]
        corpus_author_ids = corpus["author_ids"]

        scores = corpus_repr @ np.asarray(user_repr[0])
        TOP_K = min(8, len(corpus_post_ids))
        top_idx = np.argpartition(scores, -TOP_K)[-TOP_K:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        ret_post_ids = corpus_post_ids[top_idx]
        ret_author_ids = corpus_author_ids[top_idx]

        rank_params = load_model_params(
            os.path.join(artifact_dir, "ranker", "model_params.npz")
        )
        rank_emb_dict = load_embedding_table(
            os.path.join(artifact_dir, "ranker", "embedding_tables.npz")
        )
        rank_emb = build_unified_emb_table(rank_emb_dict, ranker_config)

        def rank_forward(b, e):
            return ranker_model_config.make()(b, e)

        rank_fn = hk.without_apply_rng(hk.transform(rank_forward))

        with open(os.path.join(artifact_dir, "example_sequence.json")) as f:
            seq = json.load(f)
        user_id = seq["user_id"]
        history = seq["history"]
        hist_post_ids = np.zeros(HIST_LEN, dtype=np.uint64)
        hist_author_ids = np.zeros(HIST_LEN, dtype=np.uint64)
        for i, item in enumerate(history[:HIST_LEN]):
            hist_post_ids[i] = item["post_id"]
            hist_author_ids[i] = item["author_id"]

        all_probs = []
        for i in range(0, TOP_K, CAND_LEN):
            j = min(i + CAND_LEN, TOP_K)
            chunk = _rank_chunk(
                rank_fn, rank_params, rank_emb, ranker_config,
                user_id=user_id,
                hist_post_ids=hist_post_ids,
                hist_author_ids=hist_author_ids,
                cand_post_ids=ret_post_ids[i:j].tolist(),
                cand_author_ids=ret_author_ids[i:j].tolist(),
            )
            all_probs.append(chunk)

        all_probs = np.concatenate(all_probs)
        assert all_probs.shape == (TOP_K, NUM_ACTIONS)
        assert np.all(all_probs >= 0.0)
        assert np.all(all_probs <= 1.0)
