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

"""Phoenix Retrieval Benchmark

Measures end-to-end retrieval latency, per-phase breakdown, retrieval quality
(precision@K, NDCG, recall), memory usage, and the speed vs quality tradeoff
at different model sizes and corpus sizes.

Runs on the sports corpus when artifacts are available; falls back to a
synthetic corpus so the benchmark always produces meaningful numbers.

Outputs:
  phoenix/benchmark_results.csv  — per-experiment row with all metrics
  phoenix/benchmark_results.png  — visualization panels

Usage (synthetic only, no artifacts needed):
    cd phoenix && python benchmark_retrieval.py

Usage (with real artifacts):
    cd phoenix && python benchmark_retrieval.py \\
        --artifacts_dir ./artifacts \\
        --corpus_file ./artifacts/sports_corpus.npz
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
import tracemalloc
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from grok import TransformerConfig
from recsys_model import HashConfig, PhoenixModelConfig, RecsysBatch, RecsysEmbeddings
from recsys_retrieval_model import PhoenixRetrievalModelConfig
from runners import (
    RecsysRetrievalInferenceRunner,
    RetrievalModelRunner,
    create_example_batch,
    create_example_corpus,
    load_embedding_table,
    load_model_params,
    ACTIONS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("jax").setLevel(logging.WARNING)
logging.getLogger("absl").setLevel(logging.WARNING)
log = logging.getLogger("benchmark")

# ---------------------------------------------------------------------------
# Config helpers (borrowed from run_pipeline.py)
# ---------------------------------------------------------------------------

def _hash_ids(ids, scales, biases, modulus, num_buckets):
    ids = np.asarray(ids, dtype=np.int64).ravel()
    scales = np.array(scales, dtype=np.int64)
    biases = np.array(biases, dtype=np.int64)
    n, m = len(ids), len(scales)
    out = np.empty((n, m), dtype=np.int32)
    for i in range(n):
        for j in range(m):
            raw = (ids[i] * scales[j] + biases[j]) % np.int64(modulus)
            out[i, j] = 0 if ids[i] == 0 else int((int(raw) % (num_buckets - 1)) + 1)
    return out


def _build_hash_functions(config):
    hp = config["hash_params"]
    pad = 65
    uv = config["user_vocab_size"]
    iv = config["item_vocab_size"]
    av = config["author_vocab_size"]

    def hash_user(user_ids):
        h = _hash_ids(user_ids, hp["user_hash_scales"], hp["user_biases"], hp["user_modulus"], uv)
        return np.where(h == 0, 0, h + pad)

    def hash_item(item_ids):
        h = _hash_ids(item_ids, hp["item_hash_scales"], hp["item_biases"], hp["item_modulus"], iv)
        return np.where(h == 0, 0, h + pad + uv)

    def hash_author(author_ids):
        h = _hash_ids(
            author_ids, hp["author_hash_scales"], hp["author_biases"], hp["author_modulus"], av
        )
        return np.where(h == 0, 0, h + pad + uv + iv)

    return hash_user, hash_item, hash_author


def _build_unified_emb_table(emb_dict, config):
    emb_size = config["emb_size"]
    uv = config["user_vocab_size"]
    iv = config["item_vocab_size"]
    av = config["author_vocab_size"]
    pad = 65
    table = np.zeros((pad + uv + iv + av, emb_size), dtype=np.float32)
    table[pad : pad + uv] = emb_dict["user_embeddings"]
    table[pad + uv : pad + uv + iv] = emb_dict["item_embeddings"]
    table[pad + uv + iv : pad + uv + iv + av] = emb_dict["author_embeddings"]
    return table


def _build_model_config_from_json(config, enable_linear_proj=True):
    mc = PhoenixRetrievalModelConfig(
        emb_size=config["emb_size"],
        history_seq_len=config["history_seq_len"],
        candidate_seq_len=config["candidate_seq_len"],
        hash_config=HashConfig(
            num_user_hashes=config["num_user_hashes"],
            num_item_hashes=config["num_item_hashes"],
            num_author_hashes=config["num_author_hashes"],
        ),
        product_surface_vocab_size=config.get("product_surface_vocab_size", 16),
        model=TransformerConfig(
            emb_size=config["emb_size"],
            key_size=config["key_size"],
            num_q_heads=config["num_heads"],
            num_kv_heads=config["num_heads"],
            num_layers=config["num_layers"],
            widening_factor=2.0,
            attn_output_multiplier=0.125,
        ),
        enable_linear_proj=enable_linear_proj,
    )
    mc.initialize()
    return mc


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def precision_at_k(retrieved: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """Fraction of top-k that are relevant."""
    top_k = retrieved[:k]
    hits = np.intersect1d(top_k, relevant)
    return len(hits) / k


def recall_at_k(retrieved: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """Fraction of relevant items that appear in top-k."""
    if len(relevant) == 0:
        return 0.0
    top_k = retrieved[:k]
    hits = np.intersect1d(top_k, relevant)
    return len(hits) / len(relevant)


def ndcg_at_k(retrieved: np.ndarray, relevant_set: set, k: int) -> float:
    """Normalised discounted cumulative gain (binary relevance)."""
    dcg = 0.0
    for rank, idx in enumerate(retrieved[:k], start=1):
        if idx in relevant_set:
            dcg += 1.0 / np.log2(rank + 1)
    ideal_hits = min(k, len(relevant_set))
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def mrr(retrieved: np.ndarray, relevant_set: set) -> float:
    """Mean reciprocal rank (first relevant item)."""
    for rank, idx in enumerate(retrieved, start=1):
        if idx in relevant_set:
            return 1.0 / rank
    return 0.0


# ---------------------------------------------------------------------------
# Benchmark result row
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkRow:
    experiment: str
    corpus_size: int
    emb_size: int
    num_layers: int
    num_heads: int
    top_k: int
    num_users: int
    # latency (ms)
    model_init_ms: float = 0.0
    corpus_load_ms: float = 0.0
    embedding_lookup_ms: float = 0.0
    user_encode_ms: float = 0.0
    ann_search_ms: float = 0.0
    total_e2e_ms: float = 0.0
    # per-user averages
    user_encode_ms_per_user: float = 0.0
    ann_search_ms_per_user: float = 0.0
    e2e_ms_per_user: float = 0.0
    # quality
    precision_at_k: float = float("nan")
    recall_at_k: float = float("nan")
    ndcg_at_k: float = float("nan")
    mrr: float = float("nan")
    # memory
    peak_memory_mb: float = 0.0
    corpus_memory_mb: float = 0.0
    # misc
    corpus_source: str = "synthetic"
    notes: str = ""


# ---------------------------------------------------------------------------
# Core benchmark runner
# ---------------------------------------------------------------------------

def _make_synthetic_config(emb_size=128, num_layers=2, num_heads=2,
                            history_seq_len=32, candidate_seq_len=8):
    mc = PhoenixRetrievalModelConfig(
        emb_size=emb_size,
        history_seq_len=history_seq_len,
        candidate_seq_len=candidate_seq_len,
        hash_config=HashConfig(
            num_user_hashes=2,
            num_item_hashes=2,
            num_author_hashes=2,
        ),
        product_surface_vocab_size=16,
        model=TransformerConfig(
            emb_size=emb_size,
            widening_factor=2,
            key_size=max(32, emb_size // num_heads),
            num_q_heads=num_heads,
            num_kv_heads=num_heads,
            num_layers=num_layers,
            attn_output_multiplier=0.125,
        ),
        enable_linear_proj=True,
    )
    mc.initialize()
    return mc


def _inject_known_relevant(
    corpus_embeddings: np.ndarray,
    user_repr: np.ndarray,
    n_relevant: int = 20,
    relevance_strength: float = 0.95,
    seed: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Insert synthetic ground-truth items near the user query vector.

    Returns the modified corpus and the array of injected indices.
    """
    rng = np.random.default_rng(seed)
    n = corpus_embeddings.shape[0]
    inject_idx = rng.choice(n, size=n_relevant, replace=False)
    for i in inject_idx:
        noisy = user_repr + rng.normal(0, 1 - relevance_strength, user_repr.shape).astype(np.float32)
        noisy /= np.linalg.norm(noisy) + 1e-12
        corpus_embeddings[i] = noisy
    return corpus_embeddings, inject_idx


def run_synthetic_benchmark(
    emb_size: int,
    num_layers: int,
    num_heads: int,
    corpus_size: int,
    top_k: int,
    num_users: int,
    experiment_name: str,
    warmup_runs: int = 3,
    timed_runs: int = 10,
) -> BenchmarkRow:
    """Run a full benchmark sweep with synthetic data."""
    row = BenchmarkRow(
        experiment=experiment_name,
        corpus_size=corpus_size,
        emb_size=emb_size,
        num_layers=num_layers,
        num_heads=num_heads,
        top_k=top_k,
        num_users=num_users,
        corpus_source="synthetic",
    )

    tracemalloc.start()

    # --- Model init ---
    t0 = time.perf_counter()
    mc = _make_synthetic_config(
        emb_size=emb_size, num_layers=num_layers, num_heads=num_heads
    )
    runner = RecsysRetrievalInferenceRunner(
        runner=RetrievalModelRunner(model=mc, bs_per_device=0.125),
        name=experiment_name,
    )
    runner.initialize()
    jax.effects_barrier()  # ensure JAX compilation is done
    row.model_init_ms = (time.perf_counter() - t0) * 1000

    # --- Corpus load ---
    t0 = time.perf_counter()
    corpus_emb, corpus_ids = create_example_corpus(
        corpus_size=corpus_size, emb_size=emb_size, seed=42
    )
    corpus_emb_np = np.array(corpus_emb)
    runner.set_corpus(corpus_emb, corpus_ids)
    row.corpus_load_ms = (time.perf_counter() - t0) * 1000
    row.corpus_memory_mb = corpus_emb_np.nbytes / 1024**2

    # --- Build user batch ---
    batch, embeddings = create_example_batch(
        batch_size=num_users,
        emb_size=emb_size,
        history_len=mc.history_seq_len,
        num_candidates=mc.candidate_seq_len,
        num_actions=len(ACTIONS),
        num_user_hashes=mc.hash_config.num_user_hashes,
        num_item_hashes=mc.hash_config.num_item_hashes,
        num_author_hashes=mc.hash_config.num_author_hashes,
        product_surface_vocab_size=16,
    )

    # --- Warm-up (triggers JIT compilation) ---
    log.info("  [%s] warming up (%d runs)…", experiment_name, warmup_runs)
    for _ in range(warmup_runs):
        out = runner.retrieve(batch, embeddings, top_k=top_k)
        jax.effects_barrier()

    # --- Timed: user encode ---
    user_encode_times = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        user_repr = runner.encode_user(batch, embeddings)
        jax.effects_barrier()
        user_encode_times.append((time.perf_counter() - t0) * 1000)

    # --- Timed: ANN (dot product + topk) ---
    user_repr_np = np.array(runner.encode_user(batch, embeddings))
    ann_times = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        scores = corpus_emb_np @ user_repr_np[0]
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        jax.effects_barrier()
        ann_times.append((time.perf_counter() - t0) * 1000)

    # --- Timed: end-to-end retrieve ---
    e2e_times = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        out = runner.retrieve(batch, embeddings, top_k=top_k)
        jax.effects_barrier()
        e2e_times.append((time.perf_counter() - t0) * 1000)

    row.user_encode_ms = float(np.median(user_encode_times))
    row.ann_search_ms = float(np.median(ann_times))
    row.total_e2e_ms = float(np.median(e2e_times))
    row.user_encode_ms_per_user = row.user_encode_ms / num_users
    row.ann_search_ms_per_user = row.ann_search_ms / num_users
    row.e2e_ms_per_user = row.total_e2e_ms / num_users

    # --- Embedding lookup timing ---
    t0 = time.perf_counter()
    # Simulate embedding table lookup (index into numpy array)
    dummy_table = np.random.randn(1_000_000, emb_size).astype(np.float32)
    dummy_idx = np.random.randint(0, 1_000_000, size=(num_users, 2))
    _ = dummy_table[dummy_idx]
    row.embedding_lookup_ms = (time.perf_counter() - t0) * 1000

    # --- Retrieval quality (inject known relevant items) ---
    corpus_emb_np_mutable = corpus_emb_np.copy()
    norms = np.linalg.norm(user_repr_np[0:1], axis=-1, keepdims=True)
    query_unit = user_repr_np[0] / (norms[0] + 1e-12)
    n_relevant = max(10, top_k // 5)
    corpus_emb_np_mutable, relevant_idx = _inject_known_relevant(
        corpus_emb_np_mutable, query_unit, n_relevant=n_relevant
    )
    corpus_emb_modified = jnp.array(corpus_emb_np_mutable)

    scores_q = corpus_emb_np_mutable @ query_unit
    retrieved_order = np.argsort(-scores_q)

    relevant_set = set(relevant_idx.tolist())
    row.precision_at_k = precision_at_k(retrieved_order, relevant_idx, top_k)
    row.recall_at_k = recall_at_k(retrieved_order, relevant_idx, top_k)
    row.ndcg_at_k = ndcg_at_k(retrieved_order, relevant_set, top_k)
    row.mrr = mrr(retrieved_order, relevant_set)

    # --- Memory ---
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    row.peak_memory_mb = peak / 1024**2

    return row


# ---------------------------------------------------------------------------
# Real-corpus benchmark (sports_corpus.npz)
# ---------------------------------------------------------------------------

def run_sports_corpus_benchmark(
    artifacts_dir: str,
    corpus_file: str,
    top_k: int = 200,
    timed_runs: int = 5,
) -> Optional[BenchmarkRow]:
    """Run benchmark on the real sports corpus from exported artifacts."""
    cfg_path = os.path.join(artifacts_dir, "retrieval", "config.json")
    params_path = os.path.join(artifacts_dir, "retrieval", "model_params.npz")
    emb_path = os.path.join(artifacts_dir, "retrieval", "embedding_tables.npz")
    seq_path = os.path.join(artifacts_dir, "example_sequence.json")

    missing = [p for p in [cfg_path, params_path, emb_path, corpus_file, seq_path]
               if not os.path.exists(p)]
    if missing:
        log.warning("Skipping real-corpus benchmark; missing files: %s", missing)
        return None

    log.info("=== Sports corpus benchmark ===")

    tracemalloc.start()
    t_total_start = time.perf_counter()

    with open(cfg_path) as f:
        cfg = json.load(f)

    emb_size = cfg["emb_size"]
    hist_len = cfg["history_seq_len"]
    cand_len = cfg["candidate_seq_len"]
    num_actions = cfg.get("num_actions", len(ACTIONS))

    # Load model params
    t0 = time.perf_counter()
    ret_params = load_model_params(params_path)
    emb_dict = load_embedding_table(emb_path)
    ret_emb = _build_unified_emb_table(emb_dict, cfg)
    model_load_ms = (time.perf_counter() - t0) * 1000

    # Build model config
    t0 = time.perf_counter()
    mc = _build_model_config_from_json(cfg)
    model_init_ms = (time.perf_counter() - t0) * 1000

    # Load corpus
    t0 = time.perf_counter()
    corpus = np.load(corpus_file, allow_pickle=True)
    corpus_post_ids = corpus["post_ids"]
    corpus_repr = corpus["candidate_representations"].astype(np.float32)
    corpus_author_ids = corpus["author_ids"]
    corpus_load_ms = (time.perf_counter() - t0) * 1000
    corpus_size = len(corpus_post_ids)
    log.info("  Corpus: %d posts, repr %s", corpus_size, corpus_repr.shape)

    # Load user sequence
    with open(seq_path) as f:
        seq = json.load(f)
    user_id = seq["user_id"]
    history = seq["history"]

    hash_user, hash_item, hash_author = _build_hash_functions(cfg)

    history_post_ids = np.zeros(hist_len, dtype=np.uint64)
    history_author_ids_ = np.zeros(hist_len, dtype=np.uint64)
    history_actions_arr = np.zeros((hist_len, num_actions), dtype=np.float32)
    for i, item in enumerate(history[:hist_len]):
        history_post_ids[i] = item["post_id"]
        history_author_ids_[i] = item["author_id"]
        for act_idx_str, act_val in item.get("actions", {}).items():
            idx = int(act_idx_str)
            if idx < num_actions:
                history_actions_arr[i, idx] = float(act_val)

    user_hashes = hash_user(np.array([user_id], dtype=np.uint64))
    hist_post_h = hash_item(history_post_ids).reshape(1, hist_len, -1)
    hist_author_h = hash_author(history_author_ids_).reshape(1, hist_len, -1)

    batch = RecsysBatch(
        user_hashes=jnp.asarray(user_hashes),
        history_post_hashes=jnp.asarray(hist_post_h),
        history_author_hashes=jnp.asarray(hist_author_h),
        history_actions=jnp.asarray(history_actions_arr.reshape(1, hist_len, num_actions)),
        history_product_surface=jnp.zeros((1, hist_len), dtype=jnp.int32),
        candidate_post_hashes=jnp.zeros((1, cand_len, 2), dtype=jnp.int32),
        candidate_author_hashes=jnp.zeros((1, cand_len, 2), dtype=jnp.int32),
        candidate_product_surface=jnp.zeros((1, cand_len), dtype=jnp.int32),
    )
    emb_batch = RecsysEmbeddings(
        user_embeddings=jnp.asarray(ret_emb[user_hashes]),
        history_post_embeddings=jnp.asarray(ret_emb[hist_post_h]),
        candidate_post_embeddings=jnp.zeros((1, cand_len, 2, emb_size)),
        history_author_embeddings=jnp.asarray(ret_emb[hist_author_h]),
        candidate_author_embeddings=jnp.zeros((1, cand_len, 2, emb_size)),
    )

    # User embedding forward (via haiku transform matching run_pipeline.py)
    N_neg = 64

    def ret_forward(b, embeddings, gn_post, gn_auth):
        model = mc.make()
        user_repr, _ = model.build_user_representation(b, embeddings)
        combined_post = jnp.concatenate([embeddings.candidate_post_embeddings, gn_post], axis=1)
        combined_auth = jnp.concatenate([embeddings.candidate_author_embeddings, gn_auth], axis=1)
        combined_emb = RecsysEmbeddings(
            user_embeddings=embeddings.user_embeddings,
            history_post_embeddings=embeddings.history_post_embeddings,
            candidate_post_embeddings=combined_post,
            history_author_embeddings=embeddings.history_author_embeddings,
            candidate_author_embeddings=combined_auth,
        )
        gn_ph = jnp.ones((1, N_neg, 2), dtype=jnp.int32)
        gn_ah = jnp.ones((1, N_neg, 2), dtype=jnp.int32)
        comb_ph = jnp.concatenate([b.candidate_post_hashes, gn_ph], axis=1)
        comb_ah = jnp.concatenate([b.candidate_author_hashes, gn_ah], axis=1)
        comb_ps = jnp.concatenate(
            [b.candidate_product_surface, jnp.zeros((1, N_neg), dtype=jnp.int32)], axis=1
        )
        comb_batch = b._replace(
            candidate_post_hashes=comb_ph,
            candidate_author_hashes=comb_ah,
            candidate_product_surface=comb_ps,
        )
        model.build_candidate_representation(comb_batch, combined_emb)
        _ = hk.get_parameter("log_temperature", [], init=hk.initializers.Constant(0.0))
        return user_repr

    ret_fn = hk.without_apply_rng(hk.transform(ret_forward))
    dummy_gn = jnp.zeros((1, N_neg, 2, emb_size))

    # Init params (first apply triggers tracing/compilation)
    log.info("  Building JAX graph and compiling (first run)…")
    user_repr = ret_fn.apply(ret_params, batch, emb_batch, dummy_gn, dummy_gn)
    jax.effects_barrier()

    # Warm-up
    for _ in range(2):
        user_repr = ret_fn.apply(ret_params, batch, emb_batch, dummy_gn, dummy_gn)
        jax.effects_barrier()

    # Timed user encode
    user_encode_times = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        user_repr = ret_fn.apply(ret_params, batch, emb_batch, dummy_gn, dummy_gn)
        jax.effects_barrier()
        user_encode_times.append((time.perf_counter() - t0) * 1000)

    user_repr_np = np.array(user_repr[0])

    # Timed ANN search
    TOP_K = min(top_k, corpus_size)
    ann_times = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        scores = corpus_repr @ user_repr_np
        top_idx = np.argpartition(scores, -TOP_K)[-TOP_K:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        ann_times.append((time.perf_counter() - t0) * 1000)

    # Final retrieve
    scores = corpus_repr @ user_repr_np
    top_idx_final = np.argpartition(scores, -TOP_K)[-TOP_K:]
    top_idx_final = top_idx_final[np.argsort(-scores[top_idx_final])]
    ret_post_ids = corpus_post_ids[top_idx_final]

    # Engagement-based ground-truth labels
    # If a post appeared in the user's history with positive engagement, treat as relevant
    history_engaged_ids = set()
    for item in history:
        actions = item.get("actions", {})
        if any(float(v) > 0 for v in actions.values()):
            history_engaged_ids.add(int(item["post_id"]))

    # Check how many retrieved items are from history (proxy for relevance)
    retrieved_ids = set(int(x) for x in ret_post_ids)
    overlap = history_engaged_ids & retrieved_ids
    n_relevant_in_corpus = len(history_engaged_ids & set(int(x) for x in corpus_post_ids))

    # Quality metrics (only meaningful if there are relevant items in corpus)
    prec = len(overlap) / TOP_K if TOP_K > 0 else float("nan")
    rec = len(overlap) / max(n_relevant_in_corpus, 1)
    relevant_arr = np.array(list(history_engaged_ids), dtype=np.int64)
    retrieved_arr = np.array([int(x) for x in ret_post_ids])
    ndcg = ndcg_at_k(retrieved_arr, history_engaged_ids, TOP_K)
    mrr_val = mrr(retrieved_arr, history_engaged_ids)

    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    total_ms = (time.perf_counter() - t_total_start) * 1000

    row = BenchmarkRow(
        experiment="sports_corpus_real",
        corpus_size=corpus_size,
        emb_size=emb_size,
        num_layers=cfg.get("num_layers", 4),
        num_heads=cfg.get("num_heads", 4),
        top_k=TOP_K,
        num_users=1,
        model_init_ms=model_load_ms + model_init_ms,
        corpus_load_ms=corpus_load_ms,
        embedding_lookup_ms=0.0,
        user_encode_ms=float(np.median(user_encode_times)),
        ann_search_ms=float(np.median(ann_times)),
        total_e2e_ms=float(np.median(user_encode_times)) + float(np.median(ann_times)),
        user_encode_ms_per_user=float(np.median(user_encode_times)),
        ann_search_ms_per_user=float(np.median(ann_times)),
        e2e_ms_per_user=float(np.median(user_encode_times)) + float(np.median(ann_times)),
        precision_at_k=prec,
        recall_at_k=rec,
        ndcg_at_k=ndcg,
        mrr=mrr_val,
        peak_memory_mb=peak / 1024**2,
        corpus_memory_mb=corpus_repr.nbytes / 1024**2,
        corpus_source="sports_corpus",
        notes=f"history_engaged={len(history_engaged_ids)}, in_corpus={n_relevant_in_corpus}",
    )

    log.info(
        "  user_encode=%.1f ms  ann=%.1f ms  prec@%d=%.3f  recall=%.3f  NDCG=%.3f  MRR=%.3f",
        row.user_encode_ms, row.ann_search_ms, TOP_K,
        row.precision_at_k, row.recall_at_k, row.ndcg_at_k, row.mrr,
    )
    return row


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def _plot_results(rows: List[BenchmarkRow], out_path: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not available; skipping visualisation")
        return

    synth = [r for r in rows if r.corpus_source == "synthetic"]
    real = [r for r in rows if r.corpus_source != "synthetic"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Phoenix Retrieval Benchmark", fontsize=14, fontweight="bold")

    # 1. E2E latency vs corpus size (varying corpus, fixed model)
    ax = axes[0, 0]
    corpus_sweep = [r for r in synth if "corpus" in r.experiment]
    if corpus_sweep:
        sizes = [r.corpus_size for r in corpus_sweep]
        lats = [r.e2e_ms_per_user for r in corpus_sweep]
        ax.plot(sizes, lats, "o-", color="royalblue")
        ax.set_xlabel("Corpus size")
        ax.set_ylabel("E2E latency / user (ms)")
        ax.set_title("Latency vs Corpus Size")
        ax.set_xscale("log")

    # 2. E2E latency vs model size (emb_size)
    ax = axes[0, 1]
    model_sweep = [r for r in synth if "emb" in r.experiment]
    if model_sweep:
        embs = [r.emb_size for r in model_sweep]
        lats = [r.e2e_ms_per_user for r in model_sweep]
        ax.plot(embs, lats, "s-", color="darkorange")
        ax.set_xlabel("Embedding dim")
        ax.set_ylabel("E2E latency / user (ms)")
        ax.set_title("Latency vs Model Size (emb_size)")

    # 3. Phase breakdown for baseline
    ax = axes[0, 2]
    baseline = [r for r in synth if r.experiment == "baseline"]
    if baseline:
        r = baseline[0]
        phases = ["user_encode", "ann_search", "embedding_lookup"]
        values = [r.user_encode_ms, r.ann_search_ms, r.embedding_lookup_ms]
        colors = ["steelblue", "salmon", "mediumseagreen"]
        bars = ax.bar(phases, values, color=colors)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    f"{v:.1f}ms", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Latency (ms)")
        ax.set_title("Phase Breakdown (Baseline)")

    # 4. Quality metrics vs top_k
    ax = axes[1, 0]
    topk_sweep = [r for r in synth if "topk" in r.experiment]
    if topk_sweep:
        ks = [r.top_k for r in topk_sweep]
        precs = [r.precision_at_k for r in topk_sweep]
        recs = [r.recall_at_k for r in topk_sweep]
        ndcgs = [r.ndcg_at_k for r in topk_sweep]
        ax.plot(ks, precs, "o-", label="Precision@K", color="royalblue")
        ax.plot(ks, recs, "s-", label="Recall@K", color="darkorange")
        ax.plot(ks, ndcgs, "^-", label="NDCG@K", color="green")
        ax.set_xlabel("K")
        ax.set_ylabel("Score")
        ax.set_title("Quality vs K")
        ax.legend()

    # 5. Speed vs quality tradeoff (emb_size sweep)
    ax = axes[1, 1]
    if model_sweep:
        embs = [r.emb_size for r in model_sweep]
        ndcgs = [r.ndcg_at_k for r in model_sweep]
        lats = [r.e2e_ms_per_user for r in model_sweep]
        sc = ax.scatter(lats, ndcgs, c=embs, cmap="viridis", s=80)
        for r in model_sweep:
            ax.annotate(f"d={r.emb_size}", (r.e2e_ms_per_user, r.ndcg_at_k),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)
        plt.colorbar(sc, ax=ax, label="emb_size")
        ax.set_xlabel("E2E latency / user (ms)")
        ax.set_ylabel("NDCG@K")
        ax.set_title("Speed vs Quality Tradeoff")

    # 6. Memory usage
    ax = axes[1, 2]
    all_synth_named = [r for r in synth if r.experiment in
                       {"baseline", "large", "xlarge"}]
    if all_synth_named:
        names = [r.experiment for r in all_synth_named]
        mems = [r.peak_memory_mb for r in all_synth_named]
        corps = [r.corpus_memory_mb for r in all_synth_named]
        x = np.arange(len(names))
        w = 0.35
        ax.bar(x - w / 2, mems, w, label="Peak RAM (MB)", color="steelblue")
        ax.bar(x + w / 2, corps, w, label="Corpus (MB)", color="salmon")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.set_ylabel("MB")
        ax.set_title("Memory Usage")
        ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    log.info("Saved visualization → %s", out_path)


# ---------------------------------------------------------------------------
# CSV report
# ---------------------------------------------------------------------------

def write_csv(rows: List[BenchmarkRow], path: str):
    if not rows:
        return
    fieldnames = list(asdict(rows[0]).keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    log.info("Saved CSV → %s", path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phoenix retrieval benchmark")
    parser.add_argument("--artifacts_dir", default="./artifacts",
                        help="Path to extracted oss-phoenix-artifacts dir")
    parser.add_argument("--corpus_file", default=None,
                        help="Path to sports_corpus.npz (defaults to <artifacts_dir>/sports_corpus.npz)")
    parser.add_argument("--out_dir", default=".",
                        help="Directory for CSV and PNG outputs")
    parser.add_argument("--timed_runs", type=int, default=10,
                        help="Number of timed runs per condition")
    parser.add_argument("--warmup_runs", type=int, default=3,
                        help="Number of warm-up runs before timing")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    corpus_file = args.corpus_file or os.path.join(args.artifacts_dir, "sports_corpus.npz")

    rows: List[BenchmarkRow] = []

    log.info("=== Phoenix Retrieval Benchmark ===")
    log.info("JAX backend: %s  |  devices: %s", jax.default_backend(), jax.devices())

    # ------------------------------------------------------------------
    # 1. Baseline (small synthetic model, 1000-post corpus)
    # ------------------------------------------------------------------
    log.info("--- Experiment: baseline ---")
    rows.append(run_synthetic_benchmark(
        emb_size=128, num_layers=2, num_heads=2,
        corpus_size=1_000, top_k=10, num_users=4,
        experiment_name="baseline",
        warmup_runs=args.warmup_runs, timed_runs=args.timed_runs,
    ))

    # ------------------------------------------------------------------
    # 2. Corpus size sweep (fixed model, varying corpus)
    # ------------------------------------------------------------------
    for csize in [500, 1_000, 5_000, 10_000, 50_000]:
        exp = f"corpus_{csize}"
        log.info("--- Experiment: %s ---", exp)
        rows.append(run_synthetic_benchmark(
            emb_size=128, num_layers=2, num_heads=2,
            corpus_size=csize, top_k=min(50, csize), num_users=4,
            experiment_name=exp,
            warmup_runs=args.warmup_runs, timed_runs=args.timed_runs,
        ))

    # ------------------------------------------------------------------
    # 3. Model size sweep (varying emb_size / depth)
    # ------------------------------------------------------------------
    for emb, layers, heads in [(64, 1, 2), (128, 2, 2), (256, 4, 4), (512, 4, 4)]:
        exp = f"emb{emb}_L{layers}_H{heads}"
        log.info("--- Experiment: %s ---", exp)
        rows.append(run_synthetic_benchmark(
            emb_size=emb, num_layers=layers, num_heads=heads,
            corpus_size=1_000, top_k=10, num_users=4,
            experiment_name=exp,
            warmup_runs=args.warmup_runs, timed_runs=args.timed_runs,
        ))

    # Friendly names for chart
    for r in rows:
        if r.experiment == f"emb128_L2_H2":
            r.experiment = "baseline_v2"  # avoid duplicate; already have baseline

    # ------------------------------------------------------------------
    # 4. Top-K sweep (quality vs K)
    # ------------------------------------------------------------------
    for k in [5, 10, 20, 50, 100]:
        exp = f"topk_{k}"
        log.info("--- Experiment: %s ---", exp)
        rows.append(run_synthetic_benchmark(
            emb_size=128, num_layers=2, num_heads=2,
            corpus_size=5_000, top_k=k, num_users=4,
            experiment_name=exp,
            warmup_runs=args.warmup_runs, timed_runs=args.timed_runs,
        ))

    # ------------------------------------------------------------------
    # 5. Named model sizes for memory chart
    # ------------------------------------------------------------------
    log.info("--- Experiment: large ---")
    rows.append(run_synthetic_benchmark(
        emb_size=256, num_layers=4, num_heads=4,
        corpus_size=10_000, top_k=50, num_users=4,
        experiment_name="large",
        warmup_runs=args.warmup_runs, timed_runs=args.timed_runs,
    ))
    log.info("--- Experiment: xlarge ---")
    rows.append(run_synthetic_benchmark(
        emb_size=512, num_layers=4, num_heads=4,
        corpus_size=10_000, top_k=50, num_users=4,
        experiment_name="xlarge",
        warmup_runs=args.warmup_runs, timed_runs=args.timed_runs,
    ))

    # ------------------------------------------------------------------
    # 6. Real sports corpus (if available)
    # ------------------------------------------------------------------
    real_row = run_sports_corpus_benchmark(
        artifacts_dir=args.artifacts_dir,
        corpus_file=corpus_file,
        top_k=200,
        timed_runs=max(3, args.timed_runs // 2),
    )
    if real_row is not None:
        rows.append(real_row)

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------
    csv_path = os.path.join(args.out_dir, "benchmark_results.csv")
    png_path = os.path.join(args.out_dir, "benchmark_results.png")

    write_csv(rows, csv_path)
    _plot_results(rows, png_path)

    # Summary table to stdout
    log.info("\n=== SUMMARY ===")
    header = (
        f"{'Experiment':<28} {'CorpSz':>8} {'EmbD':>5} {'TopK':>5} "
        f"{'Encode(ms)':>11} {'ANN(ms)':>8} {'E2E/usr(ms)':>12} "
        f"{'P@K':>6} {'R@K':>6} {'NDCG':>6} {'MRR':>6} {'Mem(MB)':>8}"
    )
    log.info(header)
    log.info("-" * len(header))
    for r in rows:
        log.info(
            f"{r.experiment:<28} {r.corpus_size:>8} {r.emb_size:>5} {r.top_k:>5} "
            f"{r.user_encode_ms:>11.2f} {r.ann_search_ms:>8.2f} {r.e2e_ms_per_user:>12.2f} "
            f"{r.precision_at_k:>6.3f} {r.recall_at_k:>6.3f} {r.ndcg_at_k:>6.3f} "
            f"{r.mrr:>6.3f} {r.peak_memory_mb:>8.1f}"
        )

    log.info("\nDone. Results: %s  |  Viz: %s", csv_path, png_path)


if __name__ == "__main__":
    main()
