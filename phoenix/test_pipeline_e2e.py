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

"""End-to-end pipeline tests with synthetic artifacts.

Tests the full retrieval + ranking pipeline from run_pipeline.py using
lightweight synthetic model params and small-dimensional configs so
the suite stays fast on CPU.

Run with:
    uv run pytest test_pipeline_e2e.py -v
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from grok import TransformerConfig, make_recsys_attn_mask
from recsys_model import HashConfig, PhoenixModelConfig, RecsysBatch, RecsysEmbeddings
from recsys_retrieval_model import PhoenixRetrievalModelConfig
from run_pipeline import (
    IDX_DWELL,
    IDX_FAV,
    IDX_RT,
    IDX_REPLY,
    _hash_ids,
    build_hash_functions,
    build_model_config,
    build_unified_emb_table,
)
from runners import load_embedding_table, load_model_params

# ---------------------------------------------------------------------------
# Small-model constants shared across fixtures
# ---------------------------------------------------------------------------

EMB_SIZE = 32
KEY_SIZE = 16
NUM_HEADS = 2
NUM_LAYERS = 1
HIST_LEN = 8
CAND_LEN = 4
NUM_ACTIONS = 19
CORPUS_SIZE = 50
TOP_K_RETRIEVAL = 10
TOP_K_DISPLAY = 5

# Hash / vocab sizes — deliberately small
NUM_USER_HASHES = 2
NUM_ITEM_HASHES = 2
NUM_AUTHOR_HASHES = 2
USER_VOCAB = 256
ITEM_VOCAB = 512
AUTHOR_VOCAB = 256
PRODUCT_SURFACE_VOCAB = 16


# ---------------------------------------------------------------------------
# Helpers: build configs and save/load params
# ---------------------------------------------------------------------------


def _make_config_dict(num_actions: int = NUM_ACTIONS) -> Dict:
    """Return a minimal config dict compatible with build_model_config / build_hash_functions."""
    rng = np.random.default_rng(0)
    return {
        "emb_size": EMB_SIZE,
        "key_size": KEY_SIZE,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "history_seq_len": HIST_LEN,
        "candidate_seq_len": CAND_LEN,
        "num_actions": num_actions,
        "num_user_hashes": NUM_USER_HASHES,
        "num_item_hashes": NUM_ITEM_HASHES,
        "num_author_hashes": NUM_AUTHOR_HASHES,
        "user_vocab_size": USER_VOCAB,
        "item_vocab_size": ITEM_VOCAB,
        "author_vocab_size": AUTHOR_VOCAB,
        "product_surface_vocab_size": PRODUCT_SURFACE_VOCAB,
        "hash_params": {
            "user_hash_scales": rng.integers(1, 1000, size=NUM_USER_HASHES).tolist(),
            "user_biases": rng.integers(0, 1000, size=NUM_USER_HASHES).tolist(),
            "user_modulus": 100003,
            "item_hash_scales": rng.integers(1, 1000, size=NUM_ITEM_HASHES).tolist(),
            "item_biases": rng.integers(0, 1000, size=NUM_ITEM_HASHES).tolist(),
            "item_modulus": 100003,
            "author_hash_scales": rng.integers(1, 1000, size=NUM_AUTHOR_HASHES).tolist(),
            "author_biases": rng.integers(0, 1000, size=NUM_AUTHOR_HASHES).tolist(),
            "author_modulus": 100003,
        },
    }


def _save_haiku_params(params: hk.Params, path: Path) -> None:
    """Flatten a haiku param dict and save as npz.

    Each leaf is stored under the key ``"module_path/param_name"`` so that
    ``load_model_params`` in runners.py can reconstruct the nested dict by
    splitting on ``/`` and using the last segment as the param name.
    """
    flat: Dict[str, np.ndarray] = {}
    for module_path, param_dict in hk.data_structures.to_mutable_dict(params).items():
        for param_name, arr in param_dict.items():
            flat[f"{module_path}/{param_name}"] = np.asarray(arr)
    np.savez(str(path), **flat)


def _init_ranker_params(cfg: Dict, seed: int = 42) -> hk.Params:
    """Initialise haiku params for the ranking (PhoenixModel) forward pass."""
    model_config = build_model_config(cfg, PhoenixModelConfig)

    def forward(batch: RecsysBatch, emb: RecsysEmbeddings):
        return model_config.make()(batch, emb)

    fn = hk.without_apply_rng(hk.transform(forward))

    # Build a minimal dummy batch
    bs = 1
    hc = model_config.hash_config
    dummy_batch = RecsysBatch(
        user_hashes=np.ones((bs, hc.num_user_hashes), dtype=np.int32),
        history_post_hashes=np.ones((bs, HIST_LEN, hc.num_item_hashes), dtype=np.int32),
        history_author_hashes=np.ones((bs, HIST_LEN, hc.num_author_hashes), dtype=np.int32),
        history_actions=np.zeros((bs, HIST_LEN, NUM_ACTIONS), dtype=np.float32),
        history_product_surface=np.zeros((bs, HIST_LEN), dtype=np.int32),
        candidate_post_hashes=np.ones((bs, CAND_LEN, hc.num_item_hashes), dtype=np.int32),
        candidate_author_hashes=np.ones((bs, CAND_LEN, hc.num_author_hashes), dtype=np.int32),
        candidate_product_surface=np.zeros((bs, CAND_LEN), dtype=np.int32),
    )
    dummy_emb = RecsysEmbeddings(
        user_embeddings=np.zeros((bs, hc.num_user_hashes, EMB_SIZE), dtype=np.float32),
        history_post_embeddings=np.zeros(
            (bs, HIST_LEN, hc.num_item_hashes, EMB_SIZE), dtype=np.float32
        ),
        candidate_post_embeddings=np.zeros(
            (bs, CAND_LEN, hc.num_item_hashes, EMB_SIZE), dtype=np.float32
        ),
        history_author_embeddings=np.zeros(
            (bs, HIST_LEN, hc.num_author_hashes, EMB_SIZE), dtype=np.float32
        ),
        candidate_author_embeddings=np.zeros(
            (bs, CAND_LEN, hc.num_author_hashes, EMB_SIZE), dtype=np.float32
        ),
    )
    rng = jax.random.PRNGKey(seed)
    return fn.init(rng, dummy_batch, dummy_emb)


def _init_retrieval_params(cfg: Dict, seed: int = 7) -> hk.Params:
    """Initialise haiku params for the retrieval (PhoenixRetrievalModel) forward pass.

    We use the same ret_forward structure from run_pipeline.py, with a fixed
    N_neg so params include the log_temperature scalar.
    """
    model_config = build_model_config(cfg, PhoenixRetrievalModelConfig)
    N_neg = 4  # small fixed number just to initialise the graph

    def ret_forward(batch: RecsysBatch, embeddings: RecsysEmbeddings, gn_post, gn_auth):
        model = model_config.make()
        user_repr, _ = model.build_user_representation(batch, embeddings)
        combined_post = jnp.concatenate([embeddings.candidate_post_embeddings, gn_post], axis=1)
        combined_auth = jnp.concatenate([embeddings.candidate_author_embeddings, gn_auth], axis=1)
        combined_emb = RecsysEmbeddings(
            user_embeddings=embeddings.user_embeddings,
            history_post_embeddings=embeddings.history_post_embeddings,
            candidate_post_embeddings=combined_post,
            history_author_embeddings=embeddings.history_author_embeddings,
            candidate_author_embeddings=combined_auth,
        )
        gn_ph = jnp.ones((1, N_neg, NUM_ITEM_HASHES), dtype=jnp.int32)
        gn_ah = jnp.ones((1, N_neg, NUM_AUTHOR_HASHES), dtype=jnp.int32)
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

    fn = hk.without_apply_rng(hk.transform(ret_forward))

    bs = 1
    hc = model_config.hash_config
    dummy_batch = RecsysBatch(
        user_hashes=np.ones((bs, hc.num_user_hashes), dtype=np.int32),
        history_post_hashes=np.ones((bs, HIST_LEN, hc.num_item_hashes), dtype=np.int32),
        history_author_hashes=np.ones((bs, HIST_LEN, hc.num_author_hashes), dtype=np.int32),
        history_actions=np.zeros((bs, HIST_LEN, NUM_ACTIONS), dtype=np.float32),
        history_product_surface=np.zeros((bs, HIST_LEN), dtype=np.int32),
        candidate_post_hashes=np.ones((bs, CAND_LEN, hc.num_item_hashes), dtype=np.int32),
        candidate_author_hashes=np.ones((bs, CAND_LEN, hc.num_author_hashes), dtype=np.int32),
        candidate_product_surface=np.zeros((bs, CAND_LEN), dtype=np.int32),
    )
    dummy_emb = RecsysEmbeddings(
        user_embeddings=np.zeros((bs, hc.num_user_hashes, EMB_SIZE), dtype=np.float32),
        history_post_embeddings=np.zeros(
            (bs, HIST_LEN, hc.num_item_hashes, EMB_SIZE), dtype=np.float32
        ),
        candidate_post_embeddings=np.zeros(
            (bs, CAND_LEN, hc.num_item_hashes, EMB_SIZE), dtype=np.float32
        ),
        history_author_embeddings=np.zeros(
            (bs, HIST_LEN, hc.num_author_hashes, EMB_SIZE), dtype=np.float32
        ),
        candidate_author_embeddings=np.zeros(
            (bs, CAND_LEN, hc.num_author_hashes, EMB_SIZE), dtype=np.float32
        ),
    )
    dummy_gn = jnp.zeros((bs, N_neg, hc.num_item_hashes, EMB_SIZE), dtype=jnp.float32)
    rng = jax.random.PRNGKey(seed)
    return fn.init(rng, dummy_batch, dummy_emb, dummy_gn, dummy_gn)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def artifacts_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create the full synthetic artifact tree in a temp directory.

    Directory layout::

        <tmp>/
          retrieval/
            config.json
            model_params.npz
            embedding_tables.npz
          ranker/
            config.json
            model_params.npz
            embedding_tables.npz
          sports_corpus.npz
          example_sequence.json
    """
    root = tmp_path_factory.mktemp("artifacts")
    rng = np.random.default_rng(42)

    # ---- shared config ----
    ret_cfg = _make_config_dict()
    rank_cfg = _make_config_dict()

    # ---- retrieval sub-dir ----
    ret_dir = root / "retrieval"
    ret_dir.mkdir()
    (ret_dir / "config.json").write_text(json.dumps(ret_cfg))

    ret_params = _init_retrieval_params(ret_cfg)
    _save_haiku_params(ret_params, ret_dir / "model_params.npz")

    _make_embedding_tables_npz(rng, ret_cfg, ret_dir / "embedding_tables.npz")

    # ---- ranker sub-dir ----
    rank_dir = root / "ranker"
    rank_dir.mkdir()
    (rank_dir / "config.json").write_text(json.dumps(rank_cfg))

    rank_params = _init_ranker_params(rank_cfg)
    _save_haiku_params(rank_params, rank_dir / "model_params.npz")

    _make_embedding_tables_npz(rng, rank_cfg, rank_dir / "embedding_tables.npz")

    # ---- corpus ----
    corpus_repr = rng.normal(size=(CORPUS_SIZE, EMB_SIZE)).astype(np.float32)
    norms = np.linalg.norm(corpus_repr, axis=-1, keepdims=True)
    corpus_repr /= np.maximum(norms, 1e-12)
    post_ids = rng.integers(10_000, 9_999_999, size=CORPUS_SIZE).astype(np.int64)
    author_ids = rng.integers(100, 99_999, size=CORPUS_SIZE).astype(np.int64)
    topics = np.array([f"topic_{i % 5}" for i in range(CORPUS_SIZE)])
    np.savez(
        str(root / "sports_corpus.npz"),
        post_ids=post_ids,
        candidate_representations=corpus_repr,
        author_ids=author_ids,
        topics=topics,
    )

    # ---- example sequence ----
    history = [
        {
            "post_id": int(rng.integers(10_000, 9_999_999)),
            "author_id": int(rng.integers(100, 99_999)),
            "actions": {"1": 1.0, "4": 0.5},
        }
        for _ in range(HIST_LEN)
    ]
    seq = {"user_id": 12345, "history": history}
    (root / "example_sequence.json").write_text(json.dumps(seq))

    return root


def _make_embedding_tables_npz(rng: np.random.Generator, cfg: Dict, path: Path) -> None:
    """Write random L2-normalised embedding tables for user / item / author."""
    uv, iv, av = cfg["user_vocab_size"], cfg["item_vocab_size"], cfg["author_vocab_size"]
    D = cfg["emb_size"]

    def _rand_table(rows: int) -> np.ndarray:
        t = rng.normal(size=(rows, D)).astype(np.float32)
        t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12)
        return t

    np.savez(
        str(path),
        user_embeddings=_rand_table(uv),
        item_embeddings=_rand_table(iv),
        author_embeddings=_rand_table(av),
    )


# ---------------------------------------------------------------------------
# Pipeline helper — mirrors run_pipeline.main() without argparse
# ---------------------------------------------------------------------------


def run_pipeline(
    artifacts_dir: Path,
    sequence_file: Path,
    corpus_file: Path,
    top_k_retrieval: int = TOP_K_RETRIEVAL,
    top_k_display: int = TOP_K_DISPLAY,
) -> Tuple[List[Dict], np.ndarray, np.ndarray]:
    """Run the full retrieval + ranking pipeline programmatically.

    This mirrors the logic in run_pipeline.main() but accepts paths directly
    and returns structured data instead of printing to stdout.

    Returns:
        results:        list of dicts with rank, score, retrieval_score, post_id, post_url
        all_probs:      np.ndarray [TOP_K, num_actions] engagement probabilities
        ret_scores:     np.ndarray [TOP_K] retrieval similarity scores (sorted desc)
    """
    with open(artifacts_dir / "retrieval" / "config.json") as f:
        ret_cfg = json.load(f)
    with open(artifacts_dir / "ranker" / "config.json") as f:
        rank_cfg = json.load(f)

    emb_size = ret_cfg["emb_size"]
    num_actions = ret_cfg["num_actions"]
    hist_len = ret_cfg["history_seq_len"]
    cand_len = ret_cfg["candidate_seq_len"]

    # ---- load models ----
    ret_params = load_model_params(str(artifacts_dir / "retrieval" / "model_params.npz"))
    ret_emb = build_unified_emb_table(
        load_embedding_table(str(artifacts_dir / "retrieval" / "embedding_tables.npz")),
        ret_cfg,
    )

    rank_params = load_model_params(str(artifacts_dir / "ranker" / "model_params.npz"))
    rank_emb = build_unified_emb_table(
        load_embedding_table(str(artifacts_dir / "ranker" / "embedding_tables.npz")),
        rank_cfg,
    )

    # ---- load corpus ----
    corpus = np.load(str(corpus_file), allow_pickle=True)
    corpus_post_ids = corpus["post_ids"]
    corpus_repr = corpus["candidate_representations"]
    corpus_author_ids = corpus["author_ids"]
    corpus_topics = corpus.get("topics", np.array([""] * len(corpus_post_ids)))

    # ---- load sequence ----
    with open(sequence_file) as f:
        seq = json.load(f)

    user_id = seq["user_id"]
    history = seq["history"]

    hash_user, hash_item, hash_author = build_hash_functions(ret_cfg)
    rank_hash_user, rank_hash_item, rank_hash_author = build_hash_functions(rank_cfg)

    history_post_ids = np.zeros(hist_len, dtype=np.uint64)
    history_author_ids = np.zeros(hist_len, dtype=np.uint64)
    history_actions = np.zeros((hist_len, num_actions), dtype=np.float32)

    for i, item in enumerate(history[:hist_len]):
        history_post_ids[i] = item["post_id"]
        history_author_ids[i] = item["author_id"]
        for act_idx_str, act_val in item.get("actions", {}).items():
            idx = int(act_idx_str)
            if idx < num_actions:
                history_actions[i, idx] = float(act_val)

    user_hashes = hash_user(np.array([user_id], dtype=np.uint64))
    hist_post_h = hash_item(history_post_ids).reshape(1, hist_len, -1)
    hist_author_h = hash_author(history_author_ids).reshape(1, hist_len, -1)

    # ---- retrieval ----
    ret_model_config = build_model_config(ret_cfg, PhoenixRetrievalModelConfig)
    N_neg = 64

    def ret_forward(batch, embeddings, gn_post, gn_auth):
        model = ret_model_config.make()
        user_repr, _ = model.build_user_representation(batch, embeddings)
        combined_post = jnp.concatenate([embeddings.candidate_post_embeddings, gn_post], axis=1)
        combined_auth = jnp.concatenate([embeddings.candidate_author_embeddings, gn_auth], axis=1)
        combined_emb = RecsysEmbeddings(
            user_embeddings=embeddings.user_embeddings,
            history_post_embeddings=embeddings.history_post_embeddings,
            candidate_post_embeddings=combined_post,
            history_author_embeddings=embeddings.history_author_embeddings,
            candidate_author_embeddings=combined_auth,
        )
        gn_ph = jnp.ones((1, N_neg, NUM_ITEM_HASHES), dtype=jnp.int32)
        gn_ah = jnp.ones((1, N_neg, NUM_AUTHOR_HASHES), dtype=jnp.int32)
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

    C = cand_len
    batch = RecsysBatch(
        user_hashes=jnp.asarray(user_hashes),
        history_post_hashes=jnp.asarray(hist_post_h),
        history_author_hashes=jnp.asarray(hist_author_h),
        history_actions=jnp.asarray(history_actions.reshape(1, hist_len, num_actions)),
        history_product_surface=jnp.zeros((1, hist_len), dtype=jnp.int32),
        candidate_post_hashes=jnp.zeros((1, C, NUM_ITEM_HASHES), dtype=jnp.int32),
        candidate_author_hashes=jnp.zeros((1, C, NUM_AUTHOR_HASHES), dtype=jnp.int32),
        candidate_product_surface=jnp.zeros((1, C), dtype=jnp.int32),
    )
    emb_batch = RecsysEmbeddings(
        user_embeddings=jnp.asarray(ret_emb[user_hashes]),
        history_post_embeddings=jnp.asarray(ret_emb[hist_post_h]),
        candidate_post_embeddings=jnp.zeros((1, C, NUM_ITEM_HASHES, emb_size)),
        history_author_embeddings=jnp.asarray(ret_emb[hist_author_h]),
        candidate_author_embeddings=jnp.zeros((1, C, NUM_AUTHOR_HASHES, emb_size)),
    )
    dummy_gn = jnp.zeros((1, N_neg, NUM_ITEM_HASHES, emb_size))
    user_repr = ret_fn.apply(ret_params, batch, emb_batch, dummy_gn, dummy_gn)

    TOP_K = min(top_k_retrieval, len(corpus_post_ids))
    scores = corpus_repr @ np.asarray(user_repr[0])
    top_idx = np.argpartition(scores, -TOP_K)[-TOP_K:]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    ret_post_ids = corpus_post_ids[top_idx]
    ret_author_ids = corpus_author_ids[top_idx]
    ret_scores = scores[top_idx]
    ret_topics = [str(corpus_topics[i]) for i in top_idx]

    # ---- ranking ----
    rank_model_config = build_model_config(rank_cfg, PhoenixModelConfig)

    def rank_forward(b, e):
        return rank_model_config.make()(b, e)

    rank_fn = hk.without_apply_rng(hk.transform(rank_forward))

    rank_user_h = rank_hash_user(np.array([user_id], dtype=np.uint64))
    rank_hist_post_h = rank_hash_item(history_post_ids).reshape(1, hist_len, -1)
    rank_hist_author_h = rank_hash_author(history_author_ids).reshape(1, hist_len, -1)

    all_probs_list = []
    for i in range(0, TOP_K, cand_len):
        j = min(i + cand_len, TOP_K)
        cs = j - i
        cph = rank_hash_item(ret_post_ids[i:j]).reshape(1, cs, -1)
        cah = rank_hash_author(ret_author_ids[i:j]).reshape(1, cs, -1)
        if cs < cand_len:
            cph = np.pad(cph, ((0, 0), (0, cand_len - cs), (0, 0)))
            cah = np.pad(cah, ((0, 0), (0, cand_len - cs), (0, 0)))
        rb = RecsysBatch(
            user_hashes=jnp.asarray(rank_user_h),
            history_post_hashes=jnp.asarray(rank_hist_post_h),
            history_author_hashes=jnp.asarray(rank_hist_author_h),
            history_actions=jnp.asarray(history_actions.reshape(1, hist_len, num_actions)),
            history_product_surface=jnp.zeros((1, hist_len), dtype=jnp.int32),
            candidate_post_hashes=jnp.asarray(cph),
            candidate_author_hashes=jnp.asarray(cah),
            candidate_product_surface=jnp.zeros((1, cand_len), dtype=jnp.int32),
        )
        re = RecsysEmbeddings(
            user_embeddings=jnp.asarray(rank_emb[rank_user_h]),
            history_post_embeddings=jnp.asarray(rank_emb[rank_hist_post_h]),
            candidate_post_embeddings=jnp.asarray(rank_emb[cph]),
            history_author_embeddings=jnp.asarray(rank_emb[rank_hist_author_h]),
            candidate_author_embeddings=jnp.asarray(rank_emb[cah]),
        )
        out = rank_fn.apply(rank_params, rb, re)
        probs = jax.nn.sigmoid(out.logits)
        all_probs_list.append(np.asarray(probs[0, :cs, :]))

    all_probs = np.concatenate(all_probs_list)

    weighted = (
        all_probs[:, IDX_FAV] * 1.0
        + all_probs[:, IDX_REPLY] * 0.5
        + all_probs[:, IDX_RT] * 0.3
        + all_probs[:, IDX_DWELL] * 0.2
    )
    ranked = np.argsort(-weighted)

    DISPLAY = min(top_k_display, TOP_K)
    results = []
    for rank_pos, idx in enumerate(ranked[:DISPLAY]):
        pid = int(ret_post_ids[idx])
        results.append(
            {
                "rank": rank_pos + 1,
                "score": float(weighted[idx]),
                "retrieval_score": float(ret_scores[idx]),
                "post_id": pid,
                "post_url": f"https://x.com/a/status/{pid}",
                "topic": ret_topics[idx],
            }
        )

    return results, all_probs, ret_scores


# ---------------------------------------------------------------------------
# Test 1 — artifact loading
# ---------------------------------------------------------------------------


def test_artifact_loading(artifacts_dir: Path) -> None:
    """Configs load successfully and embedding tables have expected shapes."""
    with open(artifacts_dir / "retrieval" / "config.json") as f:
        ret_cfg = json.load(f)
    with open(artifacts_dir / "ranker" / "config.json") as f:
        rank_cfg = json.load(f)

    assert ret_cfg["emb_size"] == EMB_SIZE
    assert ret_cfg["num_actions"] == NUM_ACTIONS
    assert rank_cfg["emb_size"] == EMB_SIZE

    for sub in ("retrieval", "ranker"):
        cfg = ret_cfg if sub == "retrieval" else rank_cfg
        emb_dict = load_embedding_table(str(artifacts_dir / sub / "embedding_tables.npz"))
        assert "user_embeddings" in emb_dict
        assert "item_embeddings" in emb_dict
        assert "author_embeddings" in emb_dict
        assert emb_dict["user_embeddings"].shape == (cfg["user_vocab_size"], EMB_SIZE)
        assert emb_dict["item_embeddings"].shape == (cfg["item_vocab_size"], EMB_SIZE)
        assert emb_dict["author_embeddings"].shape == (cfg["author_vocab_size"], EMB_SIZE)

    # Params load without error
    ret_params = load_model_params(str(artifacts_dir / "retrieval" / "model_params.npz"))
    rank_params = load_model_params(str(artifacts_dir / "ranker" / "model_params.npz"))
    assert len(ret_params) > 0, "retrieval params should be non-empty"
    assert len(rank_params) > 0, "ranker params should be non-empty"


# ---------------------------------------------------------------------------
# Test 2 — retrieval top-K
# ---------------------------------------------------------------------------


def test_retrieval_top_k(artifacts_dir: Path) -> None:
    """Retrieval returns non-empty sorted results with finite scores."""
    corpus_file = artifacts_dir / "sports_corpus.npz"
    seq_file = artifacts_dir / "example_sequence.json"

    _, _, ret_scores = run_pipeline(
        artifacts_dir,
        seq_file,
        corpus_file,
        top_k_retrieval=TOP_K_RETRIEVAL,
        top_k_display=TOP_K_DISPLAY,
    )

    assert len(ret_scores) > 0, "Retrieval should return at least one result"
    assert len(ret_scores) == TOP_K_RETRIEVAL, (
        f"Expected {TOP_K_RETRIEVAL} retrieval results, got {len(ret_scores)}"
    )

    # Scores should be sorted descending
    assert np.all(ret_scores[:-1] >= ret_scores[1:]), (
        "Retrieval scores should be sorted in descending order"
    )

    # All scores must be finite
    assert np.all(np.isfinite(ret_scores)), "All retrieval scores should be finite"


# ---------------------------------------------------------------------------
# Test 3 — ranking probabilities
# ---------------------------------------------------------------------------


def test_ranking_probabilities(artifacts_dir: Path) -> None:
    """Ranking produces valid probability tensors."""
    corpus_file = artifacts_dir / "sports_corpus.npz"
    seq_file = artifacts_dir / "example_sequence.json"

    _, all_probs, _ = run_pipeline(
        artifacts_dir,
        seq_file,
        corpus_file,
        top_k_retrieval=TOP_K_RETRIEVAL,
        top_k_display=TOP_K_DISPLAY,
    )

    assert all_probs.shape == (TOP_K_RETRIEVAL, NUM_ACTIONS), (
        f"Expected all_probs shape ({TOP_K_RETRIEVAL}, {NUM_ACTIONS}), got {all_probs.shape}"
    )
    assert np.all(all_probs >= 0.0), "All probabilities should be >= 0"
    assert np.all(all_probs <= 1.0), "All probabilities should be <= 1"

    # Weighted score is derived from a linear combination of probabilities — must be finite
    weighted = (
        all_probs[:, IDX_FAV] * 1.0
        + all_probs[:, IDX_REPLY] * 0.5
        + all_probs[:, IDX_RT] * 0.3
        + all_probs[:, IDX_DWELL] * 0.2
    )
    assert np.all(np.isfinite(weighted)), "Weighted engagement scores should all be finite"


# ---------------------------------------------------------------------------
# Test 4 — attention mask isolation
# ---------------------------------------------------------------------------


def test_attention_mask_structure() -> None:
    """make_recsys_attn_mask enforces the correct isolation pattern.

    Rules verified:
    * User+history positions use causal attention (lower-triangular).
    * Candidate positions can attend to ALL user+history positions.
    * Candidate positions attend to THEMSELVES (self-attention diagonal).
    * Candidate positions do NOT attend to OTHER candidate positions.
    """
    seq_len = 14  # 1 user + HIST_LEN(8) history + CAND_LEN(4) candidates + 1 spare
    cand_start = 9  # 1 user + 8 history

    mask = np.asarray(make_recsys_attn_mask(seq_len, cand_start))
    m = mask[0, 0]  # [seq_len, seq_len]

    # --- causal within user+history block ---
    for i in range(cand_start):
        for j in range(cand_start):
            expected = 1 if j <= i else 0
            assert m[i, j] == expected, (
                f"user+history causal mask wrong at ({i}, {j}): expected {expected}, got {m[i,j]}"
            )

    # --- candidates attend to all user+history ---
    for ci in range(cand_start, seq_len):
        for hj in range(cand_start):
            assert m[ci, hj] == 1, (
                f"candidate {ci} should attend to user+history {hj}, but mask is 0"
            )

    # --- candidates attend to themselves (diagonal) ---
    for ci in range(cand_start, seq_len):
        assert m[ci, ci] == 1, f"candidate {ci} should self-attend, but mask diagonal is 0"

    # --- candidates do NOT attend to OTHER candidates ---
    for ci in range(cand_start, seq_len):
        for cj in range(cand_start, seq_len):
            if ci != cj:
                assert m[ci, cj] == 0, (
                    f"candidate {ci} should NOT attend to candidate {cj}, but mask is 1"
                )


def test_attention_mask_candidate_isolation_forward() -> None:
    """Verify that changing candidate B's embedding does not affect candidate A's output.

    We run a tiny transformer forward pass twice:
    - Once with a baseline candidate B embedding (zeros).
    - Once with a perturbed candidate B embedding (random noise).
    Candidate A's output token should be identical in both runs, confirming
    that the attention mask successfully isolates candidates from each other.
    """
    # Very small transformer just to keep this test fast
    t_cfg = TransformerConfig(
        emb_size=EMB_SIZE,
        key_size=KEY_SIZE,
        num_q_heads=NUM_HEADS,
        num_kv_heads=NUM_HEADS,
        num_layers=1,
        widening_factor=2.0,
        attn_output_multiplier=0.125,
    )

    # seq layout: 2 history tokens + 2 candidate tokens
    num_ctx = 2
    num_cands = 2
    seq_len = num_ctx + num_cands
    cand_start = num_ctx

    def forward(embeddings):
        t = t_cfg.make()
        padding_mask = jnp.ones((1, seq_len), dtype=jnp.bool_)
        out = t(embeddings, padding_mask, candidate_start_offset=cand_start)
        return out.embeddings  # [1, seq_len, D]

    fn = hk.without_apply_rng(hk.transform(forward))

    rng = jax.random.PRNGKey(99)
    key_init, key_data, key_perturb = jax.random.split(rng, 3)

    # Build baseline embeddings — candidate A at position cand_start, B at cand_start+1
    base_emb = jax.random.normal(key_data, shape=(1, seq_len, EMB_SIZE))
    params = fn.init(key_init, base_emb)

    # Perturbed embeddings — only candidate B changes
    perturbed_emb = base_emb.at[0, cand_start + 1, :].set(
        jax.random.normal(key_perturb, shape=(EMB_SIZE,))
    )

    out_base = fn.apply(params, base_emb)
    out_perturbed = fn.apply(params, perturbed_emb)

    # Candidate A's output (position cand_start) must be identical
    cand_a_base = out_base[0, cand_start, :]
    cand_a_perturbed = out_perturbed[0, cand_start, :]
    assert jnp.allclose(cand_a_base, cand_a_perturbed, atol=1e-5), (
        "Changing candidate B's embedding should not affect candidate A's output — "
        "the attention mask is not properly isolating candidates."
    )

    # Candidate B's output SHOULD differ (sanity check that the perturbation is real)
    cand_b_base = out_base[0, cand_start + 1, :]
    cand_b_perturbed = out_perturbed[0, cand_start + 1, :]
    assert not jnp.allclose(cand_b_base, cand_b_perturbed, atol=1e-5), (
        "Perturbing candidate B's input should change its output — sanity check failed."
    )


# ---------------------------------------------------------------------------
# Test 5 — output JSON format
# ---------------------------------------------------------------------------


def test_output_json_format(artifacts_dir: Path) -> None:
    """Pipeline results have the expected schema and semantically valid values."""
    corpus_file = artifacts_dir / "sports_corpus.npz"
    seq_file = artifacts_dir / "example_sequence.json"

    results, _, _ = run_pipeline(
        artifacts_dir,
        seq_file,
        corpus_file,
        top_k_retrieval=TOP_K_RETRIEVAL,
        top_k_display=TOP_K_DISPLAY,
    )

    required_keys = {"rank", "score", "retrieval_score", "post_id", "post_url"}

    assert len(results) > 0, "Pipeline should return at least one result"
    assert len(results) == TOP_K_DISPLAY, (
        f"Expected {TOP_K_DISPLAY} display results, got {len(results)}"
    )

    for item in results:
        # All required keys present
        missing = required_keys - set(item.keys())
        assert not missing, f"Result missing keys: {missing}"

        # post_url schema
        assert item["post_url"].startswith("https://x.com/a/status/"), (
            f"post_url has unexpected prefix: {item['post_url']}"
        )
        assert str(item["post_id"]) in item["post_url"], (
            "post_id should appear in post_url"
        )

        # Scores should be finite
        assert np.isfinite(item["score"]), "score should be finite"
        assert np.isfinite(item["retrieval_score"]), "retrieval_score should be finite"

    # rank values are 1-indexed and ascending
    ranks = [item["rank"] for item in results]
    assert ranks[0] == 1, "First result should have rank 1"
    assert ranks == list(range(1, len(results) + 1)), "Ranks should be consecutive 1-indexed ints"

    # Scores should be sorted descending by weighted score
    scores = [item["score"] for item in results]
    assert scores == sorted(scores, reverse=True), (
        "Results should be sorted by score in descending order"
    )
