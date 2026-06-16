#!/usr/bin/env python3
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

"""Retrieval benchmark: latency, quality, and memory profiling.

Measures:
  1. End-to-end retrieval latency (model load → user embedding → ANN search → top-K)
  2. Per-stage latency breakdown (embedding lookup, user encode, ANN search)
  3. Retrieval quality on held-out engagement labels (precision@K, recall@K, NDCG@K)
  4. Peak memory usage at each stage
  5. Speed vs quality trade-off across model sizes and corpus sizes

Outputs a CSV report to benchmark_results/ and a PNG visualisation.

Usage (sports corpus):
    cd phoenix
    uv run python benchmark_retrieval.py --corpus sports --output_dir benchmark_results

    # Additional flags
    uv run python benchmark_retrieval.py \
        --corpus sports \
        --corpus_sizes 500 1000 5000 10000 \
        --top_k 10 50 100 \
        --num_users 8 \
        --output_dir benchmark_results
"""

import argparse
import csv
import gc
import json
import logging
import os
import resource
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from grok import TransformerConfig
from recsys_model import HashConfig, RecsysBatch, RecsysEmbeddings
from recsys_retrieval_model import PhoenixRetrievalModelConfig
from runners import (
    ACTIONS,
    RecsysRetrievalInferenceRunner,
    RetrievalModelRunner,
    create_example_batch,
    create_example_corpus,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("benchmark")

# ---------------------------------------------------------------------------
# Model size presets
# ---------------------------------------------------------------------------

MODEL_PRESETS: Dict[str, dict] = {
    "tiny": dict(emb_size=64, num_layers=1, num_heads=2, key_size=32, widening_factor=2),
    "small": dict(emb_size=128, num_layers=2, num_heads=2, key_size=64, widening_factor=2),
    "medium": dict(emb_size=256, num_layers=4, num_heads=4, key_size=64, widening_factor=2),
    "large": dict(emb_size=512, num_layers=6, num_heads=8, key_size=64, widening_factor=2),
}

# Number of actions as defined in runners.py
NUM_ACTIONS = len(ACTIONS)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rss_mb() -> float:
    """Return current RSS (resident set size) in megabytes."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # On macOS, ru_maxrss is in bytes; on Linux it is in kilobytes.
    if sys.platform == "darwin":
        return usage.ru_maxrss / (1024 * 1024)
    return usage.ru_maxrss / 1024


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _timed(fn, *args, warmup: int = 1, repeats: int = 5, **kwargs):
    """Run fn(*args, **kwargs), warm up, then measure wall-clock time.

    Returns (result, mean_ms, std_ms).
    """
    result = None
    for _ in range(warmup):
        result = fn(*args, **kwargs)
        # Force JAX async dispatch to complete
        jax.block_until_ready(result)

    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        jax.block_until_ready(result)
        times.append((time.perf_counter() - t0) * 1000.0)

    return result, float(np.mean(times)), float(np.std(times))


# ---------------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------------


def precision_at_k(retrieved: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """Fraction of top-k retrieved items that are relevant."""
    relevant_set = set(relevant.tolist())
    hits = sum(1 for idx in retrieved[:k] if idx in relevant_set)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """Fraction of relevant items that appear in the top-k retrieved."""
    if len(relevant) == 0:
        return 0.0
    relevant_set = set(relevant.tolist())
    hits = sum(1 for idx in retrieved[:k] if idx in relevant_set)
    return hits / len(relevant_set)


def dcg_at_k(retrieved: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """Discounted Cumulative Gain at k."""
    relevant_set = set(relevant.tolist())
    dcg = 0.0
    for rank, idx in enumerate(retrieved[:k], start=1):
        if idx in relevant_set:
            dcg += 1.0 / np.log2(rank + 1)
    return dcg


def ndcg_at_k(retrieved: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """Normalised DCG at k."""
    ideal_hits = min(len(relevant), k)
    ideal_dcg = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_hits))
    if ideal_dcg == 0.0:
        return 0.0
    return dcg_at_k(retrieved, relevant, k) / ideal_dcg


def compute_quality_metrics(
    top_k_indices: np.ndarray,  # [B, K]
    relevant_items: List[np.ndarray],  # list of length B, each an array of relevant indices
    k_values: List[int],
) -> Dict[str, float]:
    """Compute averaged quality metrics over a batch of users."""
    results: Dict[str, float] = {}
    B = top_k_indices.shape[0]

    for k in k_values:
        precs, recs, ndcgs = [], [], []
        for b in range(B):
            retrieved = top_k_indices[b]
            relevant = relevant_items[b]
            precs.append(precision_at_k(retrieved, relevant, k))
            recs.append(recall_at_k(retrieved, relevant, k))
            ndcgs.append(ndcg_at_k(retrieved, relevant, k))
        results[f"precision@{k}"] = float(np.mean(precs))
        results[f"recall@{k}"] = float(np.mean(recs))
        results[f"ndcg@{k}"] = float(np.mean(ndcgs))

    return results


# ---------------------------------------------------------------------------
# Benchmark record
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkRecord:
    corpus_name: str
    model_size: str
    emb_size: int
    num_layers: int
    num_heads: int
    corpus_size: int
    num_users: int
    top_k: int

    # Latency (ms)
    model_load_ms: float = 0.0
    embedding_lookup_ms: float = 0.0
    user_encode_ms: float = 0.0
    ann_search_ms: float = 0.0
    e2e_ms: float = 0.0
    e2e_std_ms: float = 0.0

    # Memory (MB)
    mem_before_load_mb: float = 0.0
    mem_after_load_mb: float = 0.0
    mem_after_corpus_mb: float = 0.0
    mem_peak_mb: float = 0.0

    # Quality
    precision_at_10: float = 0.0
    recall_at_10: float = 0.0
    ndcg_at_10: float = 0.0
    precision_at_50: float = 0.0
    recall_at_50: float = 0.0
    ndcg_at_50: float = 0.0
    precision_at_100: float = 0.0
    recall_at_100: float = 0.0
    ndcg_at_100: float = 0.0

    # Throughput
    users_per_sec: float = 0.0
    corpus_docs_per_ms: float = 0.0

    notes: str = ""


# ---------------------------------------------------------------------------
# Build model helpers
# ---------------------------------------------------------------------------


def build_retrieval_config(preset: dict, history_seq_len: int = 32) -> PhoenixRetrievalModelConfig:
    emb_size = preset["emb_size"]
    cfg = PhoenixRetrievalModelConfig(
        emb_size=emb_size,
        history_seq_len=history_seq_len,
        candidate_seq_len=8,
        hash_config=HashConfig(num_user_hashes=2, num_item_hashes=2, num_author_hashes=2),
        product_surface_vocab_size=16,
        enable_linear_proj=True,
        model=TransformerConfig(
            emb_size=emb_size,
            key_size=preset["key_size"],
            num_q_heads=preset["num_heads"],
            num_kv_heads=preset["num_heads"],
            num_layers=preset["num_layers"],
            widening_factor=float(preset["widening_factor"]),
            attn_output_multiplier=0.125,
        ),
    )
    cfg.initialize()
    return cfg


def build_inference_runner(cfg: PhoenixRetrievalModelConfig) -> RecsysRetrievalInferenceRunner:
    runner = RecsysRetrievalInferenceRunner(
        runner=RetrievalModelRunner(model=cfg, bs_per_device=0.125),
        name="benchmark_retrieval",
    )
    runner.initialize()
    return runner


# ---------------------------------------------------------------------------
# Sports corpus generator
# ---------------------------------------------------------------------------

SPORTS_TOPICS = [
    "basketball", "football", "soccer", "baseball", "tennis",
    "golf", "hockey", "cricket", "rugby", "athletics",
    "swimming", "cycling", "boxing", "wrestling", "mma",
    "esports", "motorsport", "volleyball", "skiing", "surfing",
]


def generate_sports_corpus(
    corpus_size: int,
    emb_size: int,
    seed: int = 42,
    sports_bias: float = 0.6,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Generate a synthetic sports-themed corpus.

    The embeddings have an intra-cluster structure where sports in the same
    category (ball games, racket sports, combat sports, …) share a common
    sub-space, making retrieval quality measurement meaningful.

    Returns:
        corpus_embeddings: [N, D] L2-normalised float32
        corpus_post_ids:   [N] int64 post IDs
        topics:            list[str] of length N
    """
    rng = np.random.default_rng(seed)

    n_topics = len(SPORTS_TOPICS)
    # One centroid per topic in embedding space
    centroids = rng.normal(size=(n_topics, emb_size)).astype(np.float32)
    c_norms = np.linalg.norm(centroids, axis=-1, keepdims=True)
    centroids /= np.maximum(c_norms, 1e-12)

    topics: List[str] = []
    embeddings: List[np.ndarray] = []

    for i in range(corpus_size):
        topic_idx = rng.integers(0, n_topics)
        topic = SPORTS_TOPICS[topic_idx]
        topics.append(topic)

        # Weighted combination: centroid (sports-biased) + noise
        noise = rng.normal(size=emb_size).astype(np.float32)
        emb = sports_bias * centroids[topic_idx] + (1.0 - sports_bias) * noise
        emb /= np.maximum(np.linalg.norm(emb), 1e-12)
        embeddings.append(emb)

    corpus_embeddings = np.stack(embeddings, axis=0)
    corpus_post_ids = np.arange(corpus_size, dtype=np.int64) + 100_000

    return corpus_embeddings, corpus_post_ids, topics


def simulate_user_preferences(
    corpus_size: int,
    corpus_topics: List[str],
    num_users: int,
    items_per_user: int = 10,
    seed: int = 77,
) -> List[np.ndarray]:
    """Create 'ground truth' relevant items per user.

    Each user has 1–3 favourite sports topics; any corpus item from those
    topics is considered relevant.

    Returns a list of [num_users] arrays, each containing relevant post indices.
    """
    rng = np.random.default_rng(seed)
    n_topics = len(SPORTS_TOPICS)
    relevant: List[np.ndarray] = []

    topic_to_indices: Dict[str, List[int]] = {}
    for idx, t in enumerate(corpus_topics):
        topic_to_indices.setdefault(t, []).append(idx)

    for _ in range(num_users):
        num_fav = rng.integers(1, 4)
        fav_topics = rng.choice(SPORTS_TOPICS, size=num_fav, replace=False)
        rel_indices = []
        for t in fav_topics:
            rel_indices.extend(topic_to_indices.get(t, []))
        if len(rel_indices) == 0:
            rel_indices = list(range(min(items_per_user, corpus_size)))
        relevant.append(np.array(rel_indices, dtype=np.int64))

    return relevant


# ---------------------------------------------------------------------------
# Core benchmark runner
# ---------------------------------------------------------------------------


def run_single_benchmark(
    corpus_name: str,
    model_size: str,
    corpus_size: int,
    num_users: int,
    top_k: int,
    history_seq_len: int = 32,
    k_values: Optional[List[int]] = None,
    repeats: int = 5,
) -> BenchmarkRecord:
    if k_values is None:
        k_values = [10, 50, 100]

    preset = MODEL_PRESETS[model_size]
    emb_size = preset["emb_size"]

    rec = BenchmarkRecord(
        corpus_name=corpus_name,
        model_size=model_size,
        emb_size=emb_size,
        num_layers=preset["num_layers"],
        num_heads=preset["num_heads"],
        corpus_size=corpus_size,
        num_users=num_users,
        top_k=top_k,
    )

    # ---- Memory baseline ---------------------------------------------------
    gc.collect()
    rec.mem_before_load_mb = _rss_mb()
    log.info(
        "[%s/%s] corpus=%d users=%d top_k=%d  rss=%.1f MB",
        corpus_name, model_size, corpus_size, num_users, top_k, rec.mem_before_load_mb,
    )

    # ---- Model load --------------------------------------------------------
    t_load_start = _now_ms()
    cfg = build_retrieval_config(preset, history_seq_len)
    runner = build_inference_runner(cfg)
    rec.model_load_ms = _now_ms() - t_load_start
    rec.mem_after_load_mb = _rss_mb()
    log.info("  model loaded in %.1f ms  rss=%.1f MB", rec.model_load_ms, rec.mem_after_load_mb)

    # ---- Corpus generation -------------------------------------------------
    if corpus_name == "sports":
        corpus_embeddings_np, corpus_post_ids_np, corpus_topics = generate_sports_corpus(
            corpus_size, emb_size, seed=42
        )
        relevant_items = simulate_user_preferences(
            corpus_size, corpus_topics, num_users, seed=77
        )
    else:
        # Generic random corpus (fallback)
        corpus_emb_jax, corpus_ids_jax = create_example_corpus(corpus_size, emb_size, seed=42)
        corpus_embeddings_np = np.array(corpus_emb_jax)
        corpus_post_ids_np = np.array(corpus_ids_jax)
        relevant_items = [
            np.array(list(range(0, corpus_size, max(1, corpus_size // 20))), dtype=np.int64)
        ] * num_users

    corpus_embeddings_jax = jnp.array(corpus_embeddings_np)
    runner.set_corpus(corpus_embeddings_jax, jnp.array(corpus_post_ids_np))
    rec.mem_after_corpus_mb = _rss_mb()

    # ---- Batch creation ----------------------------------------------------
    batch, embeddings = create_example_batch(
        batch_size=num_users,
        emb_size=emb_size,
        history_len=history_seq_len,
        num_candidates=cfg.candidate_seq_len,
        num_actions=NUM_ACTIONS,
        num_user_hashes=cfg.hash_config.num_user_hashes,
        num_item_hashes=cfg.hash_config.num_item_hashes,
        num_author_hashes=cfg.hash_config.num_author_hashes,
        product_surface_vocab_size=cfg.product_surface_vocab_size,
    )

    # ---- Per-stage latency -------------------------------------------------
    # Stage 1: embedding lookup (simulated as jnp gather from a random table)
    vocab_size = 1_000_000
    emb_table = jnp.zeros((vocab_size, emb_size), dtype=jnp.float32)

    def _embedding_lookup():
        user_embs = emb_table[batch.user_hashes]
        hist_embs = emb_table[batch.history_post_hashes.reshape(-1)].reshape(
            num_users, history_seq_len, cfg.hash_config.num_item_hashes, emb_size
        )
        return user_embs, hist_embs

    _, rec.embedding_lookup_ms, _ = _timed(_embedding_lookup, warmup=1, repeats=repeats)

    # Stage 2: user encoding
    def _encode_user():
        return runner.encode_user(batch, embeddings)

    _, rec.user_encode_ms, _ = _timed(_encode_user, warmup=2, repeats=repeats)

    # Stage 3: ANN search (dot-product against full corpus)
    user_repr = runner.encode_user(batch, embeddings)
    jax.block_until_ready(user_repr)

    def _ann_search():
        scores = jnp.matmul(user_repr, corpus_embeddings_jax.T)
        top_k_actual = min(top_k, corpus_size)
        return jax.lax.top_k(scores, top_k_actual)

    _, rec.ann_search_ms, _ = _timed(_ann_search, warmup=2, repeats=repeats)

    # Stage 4: End-to-end retrieval
    top_k_actual = min(top_k, corpus_size)

    def _e2e():
        return runner.retrieve(batch, embeddings, top_k=top_k_actual)

    _raw, rec.e2e_ms, rec.e2e_std_ms = _timed(_e2e, warmup=2, repeats=repeats)
    # Capture a fresh result for quality evaluation (guaranteed non-None after warmup)
    retrieval_output = _e2e()

    rec.mem_peak_mb = _rss_mb()

    # ---- Quality metrics ---------------------------------------------------
    top_k_indices_np = np.array(retrieval_output.top_k_indices)  # [B, K]
    quality = compute_quality_metrics(top_k_indices_np, relevant_items, k_values)
    for metric, value in quality.items():
        attr = metric.replace("@", "_at_").replace(".", "_")
        if hasattr(rec, attr):
            setattr(rec, attr, value)

    # ---- Throughput --------------------------------------------------------
    if rec.e2e_ms > 0:
        rec.users_per_sec = (num_users / rec.e2e_ms) * 1000.0
        rec.corpus_docs_per_ms = corpus_size / rec.e2e_ms

    log.info(
        "  e2e=%.1f±%.1f ms  user_enc=%.1f ms  ann=%.1f ms  "
        "precision@10=%.3f  ndcg@10=%.3f  rss=%.1f MB",
        rec.e2e_ms, rec.e2e_std_ms,
        rec.user_encode_ms, rec.ann_search_ms,
        rec.precision_at_10, rec.ndcg_at_10, rec.mem_peak_mb,
    )

    return rec


# ---------------------------------------------------------------------------
# CSV report
# ---------------------------------------------------------------------------


def save_csv(records: List[BenchmarkRecord], path: str) -> None:
    if not records:
        return
    fieldnames = list(asdict(records[0]).keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))
    log.info("CSV saved → %s", path)


# ---------------------------------------------------------------------------
# Visualisation (matplotlib optional)
# ---------------------------------------------------------------------------


def make_visualisation(records: List[BenchmarkRecord], output_dir: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as ticker
    except ImportError:
        log.warning("matplotlib not available – skipping plots (install with: pip install matplotlib)")
        return

    if not records:
        return

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 1. Latency breakdown stacked bar by (model_size, corpus_size)
    labels = [f"{r.model_size}\n{r.corpus_size//1000}K" for r in records]
    stages = {
        "Embedding\nLookup": [r.embedding_lookup_ms for r in records],
        "User\nEncode": [r.user_encode_ms for r in records],
        "ANN\nSearch": [r.ann_search_ms for r in records],
    }
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.9), 5))
    bottom = np.zeros(len(records))
    colors = ["#2196F3", "#FF9800", "#4CAF50"]
    for (stage_name, vals), color in zip(stages.items(), colors):
        vals_arr = np.array(vals)
        ax.bar(x, vals_arr, bottom=bottom, label=stage_name, color=color, alpha=0.85)
        bottom += vals_arr
    ax.set_xlabel("Model size / Corpus size")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Retrieval Latency Breakdown")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(loc="upper left", fontsize=8)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "latency_breakdown.png"), dpi=150)
    plt.close(fig)

    # 2. NDCG@10 vs E2E latency scatter
    fig, ax = plt.subplots(figsize=(7, 5))
    model_sizes = sorted(set(r.model_size for r in records))
    colors_scatter = plt.cm.tab10(np.linspace(0, 1, len(model_sizes)))
    for ms, color in zip(model_sizes, colors_scatter):
        sub = [r for r in records if r.model_size == ms]
        ax.scatter(
            [r.e2e_ms for r in sub],
            [r.ndcg_at_10 for r in sub],
            label=ms, color=color, s=80, alpha=0.85,
        )
        for r in sub:
            ax.annotate(
                f"{r.corpus_size//1000}K",
                (r.e2e_ms, r.ndcg_at_10),
                textcoords="offset points", xytext=(4, 2), fontsize=7,
            )
    ax.set_xlabel("E2E Latency (ms)")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Quality vs Speed Trade-off")
    ax.legend(title="Model size", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "quality_vs_speed.png"), dpi=150)
    plt.close(fig)

    # 3. Memory usage bar
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.9), 5))
    ax.bar(x, [r.mem_after_load_mb for r in records], label="After model load", alpha=0.8)
    ax.bar(x, [r.mem_after_corpus_mb - r.mem_after_load_mb for r in records],
           bottom=[r.mem_after_load_mb for r in records],
           label="Corpus delta", alpha=0.8)
    ax.set_xlabel("Model size / Corpus size")
    ax.set_ylabel("RSS (MB)")
    ax.set_title("Memory Usage Profile")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "memory_profile.png"), dpi=150)
    plt.close(fig)

    # 4. Precision / Recall / NDCG at K line chart (for the best model)
    best_rec = max(records, key=lambda r: r.ndcg_at_10)
    k_vals = [10, 50, 100]
    metrics = {
        "Precision": [
            getattr(best_rec, f"precision_at_{k}", 0.0) for k in k_vals
        ],
        "Recall": [
            getattr(best_rec, f"recall_at_{k}", 0.0) for k in k_vals
        ],
        "NDCG": [
            getattr(best_rec, f"ndcg_at_{k}", 0.0) for k in k_vals
        ],
    }
    fig, ax = plt.subplots(figsize=(6, 4))
    for metric_name, vals in metrics.items():
        ax.plot(k_vals, vals, marker="o", label=metric_name)
    ax.set_xlabel("K")
    ax.set_ylabel("Score")
    ax.set_title(
        f"Quality Metrics @ K\n({best_rec.model_size}, corpus={best_rec.corpus_size})"
    )
    ax.legend(fontsize=9)
    ax.set_xticks(k_vals)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "quality_at_k.png"), dpi=150)
    plt.close(fig)

    log.info("Plots saved → %s/", output_dir)


# ---------------------------------------------------------------------------
# JSON summary
# ---------------------------------------------------------------------------


def save_json_summary(records: List[BenchmarkRecord], path: str) -> None:
    summary = {
        "num_runs": len(records),
        "best_by_e2e_latency": asdict(min(records, key=lambda r: r.e2e_ms)) if records else {},
        "best_by_ndcg_10": asdict(max(records, key=lambda r: r.ndcg_at_10)) if records else {},
        "results": [asdict(r) for r in records],
    }
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    log.info("JSON summary saved → %s", path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark Phoenix retrieval: latency, quality, memory."
    )
    parser.add_argument(
        "--corpus",
        default="sports",
        choices=["sports", "random"],
        help="Corpus type to benchmark against (default: sports)",
    )
    parser.add_argument(
        "--corpus_sizes",
        type=int,
        nargs="+",
        default=[500, 1000, 5000],
        help="Corpus sizes to sweep (default: 500 1000 5000)",
    )
    parser.add_argument(
        "--model_sizes",
        nargs="+",
        default=["tiny", "small"],
        choices=list(MODEL_PRESETS.keys()),
        help="Model size presets to benchmark (default: tiny small)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        nargs="+",
        default=[10, 50, 100],
        help="Top-K values to evaluate (default: 10 50 100)",
    )
    parser.add_argument(
        "--num_users",
        type=int,
        default=4,
        help="Number of users per benchmark run (default: 4)",
    )
    parser.add_argument(
        "--history_seq_len",
        type=int,
        default=32,
        help="History sequence length (default: 32)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of timed repetitions per benchmark (default: 5)",
    )
    parser.add_argument(
        "--output_dir",
        default="benchmark_results",
        help="Directory for CSV, JSON, and PNG outputs (default: benchmark_results)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = args.output_dir
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    log.info("=== Phoenix Retrieval Benchmark ===")
    log.info(
        "corpus=%s  sizes=%s  model_sizes=%s  num_users=%d  top_k=%s",
        args.corpus, args.corpus_sizes, args.model_sizes, args.num_users, args.top_k,
    )
    log.info("JAX devices: %s", jax.devices())

    records: List[BenchmarkRecord] = []

    # Primary top-K for latency sweep; quality is evaluated at all k_values
    primary_top_k = max(args.top_k)
    k_values = sorted(args.top_k)

    total_runs = len(args.model_sizes) * len(args.corpus_sizes)
    run_idx = 0

    for model_size in args.model_sizes:
        for corpus_size in args.corpus_sizes:
            run_idx += 1
            log.info(
                "--- Run %d/%d: model=%s  corpus=%d ---",
                run_idx, total_runs, model_size, corpus_size,
            )
            try:
                rec = run_single_benchmark(
                    corpus_name=args.corpus,
                    model_size=model_size,
                    corpus_size=corpus_size,
                    num_users=args.num_users,
                    top_k=primary_top_k,
                    history_seq_len=args.history_seq_len,
                    k_values=k_values,
                    repeats=args.repeats,
                )
                records.append(rec)
            except Exception as exc:
                log.error("Run failed: %s", exc, exc_info=True)
                err_rec = BenchmarkRecord(
                    corpus_name=args.corpus,
                    model_size=model_size,
                    emb_size=MODEL_PRESETS[model_size]["emb_size"],
                    num_layers=MODEL_PRESETS[model_size]["num_layers"],
                    num_heads=MODEL_PRESETS[model_size]["num_heads"],
                    corpus_size=corpus_size,
                    num_users=args.num_users,
                    top_k=primary_top_k,
                    notes=f"ERROR: {exc}",
                )
                records.append(err_rec)

    # Save outputs
    csv_path = os.path.join(output_dir, "benchmark_results.csv")
    json_path = os.path.join(output_dir, "benchmark_summary.json")

    save_csv(records, csv_path)
    save_json_summary(records, json_path)
    make_visualisation(records, output_dir)

    # Print a concise summary table
    print("\n" + "=" * 110)
    print(
        f"{'Model':<8} {'Corpus':>8} {'E2E ms':>8} {'Enc ms':>8} {'ANN ms':>8} "
        f"{'P@10':>7} {'R@10':>7} {'NDCG@10':>8} {'RSS MB':>8}"
    )
    print("-" * 110)
    for r in records:
        if r.notes.startswith("ERROR"):
            print(f"{r.model_size:<8} {r.corpus_size:>8}  ERROR: {r.notes}")
            continue
        print(
            f"{r.model_size:<8} {r.corpus_size:>8} {r.e2e_ms:>8.1f} {r.user_encode_ms:>8.1f} "
            f"{r.ann_search_ms:>8.1f} {r.precision_at_10:>7.3f} {r.recall_at_10:>7.3f} "
            f"{r.ndcg_at_10:>8.3f} {r.mem_peak_mb:>8.1f}"
        )
    print("=" * 110)
    print(f"\nResults written to: {output_dir}/")


if __name__ == "__main__":
    main()
