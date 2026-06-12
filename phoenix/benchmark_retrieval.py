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
"""
Phoenix Retrieval Benchmark
============================
Measures end-to-end retrieval latency, per-stage breakdown, retrieval quality
(precision@K, NDCG, recall) against held-out engagement labels, memory usage,
and speed vs. quality trade-offs at different model / corpus sizes.

Results are written to:
  phoenix/benchmark_results/benchmark_report.csv
  phoenix/benchmark_results/benchmark_plots.png

Usage:
  # From the phoenix/ directory (with venv active):
  python benchmark_retrieval.py [--corpus sports]

Assumption: No pre-trained checkpoint is available in CI; the benchmark
initialises random weights and uses synthetic "sports corpus" data
(posts labelled with category tags, simulating the sports interest graph).
Retrieval quality is evaluated against held-out per-user positive labels
generated from the same synthetic distribution, so scores are reproducible
but reflect architecture capacity rather than trained performance.
"""

import argparse
import csv
import logging
import os
import sys
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

# ── path setup so this script works when run from the repo root ──────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from grok import TransformerConfig
from recsys_model import HashConfig
from recsys_retrieval_model import PhoenixRetrievalModelConfig
from runners import (
    ACTIONS,
    RecsysRetrievalInferenceRunner,
    RetrievalModelRunner,
    create_example_batch,
    create_example_corpus,
)

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

OUTPUT_DIR = os.path.join(SCRIPT_DIR, "benchmark_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic Sports Corpus
# ─────────────────────────────────────────────────────────────────────────────

SPORTS_CATEGORIES = [
    "soccer", "basketball", "tennis", "baseball", "cricket",
    "american_football", "golf", "athletics", "swimming", "cycling",
]


def create_sports_corpus(
    corpus_size: int,
    emb_size: int,
    seed: int = 42,
) -> Tuple[jnp.ndarray, np.ndarray, np.ndarray]:
    """Create a synthetic sports post corpus.

    Returns:
        corpus_embeddings: [N, D] L2-normalised embeddings
        corpus_post_ids:   [N]    integer post IDs
        corpus_categories: [N]    integer sport-category labels (0-9)
    """
    rng = np.random.default_rng(seed)

    # Each category has a representative centroid; posts are noisy versions
    centroids = rng.normal(size=(len(SPORTS_CATEGORIES), emb_size)).astype(np.float32)
    centroid_norms = np.linalg.norm(centroids, axis=-1, keepdims=True)
    centroids = centroids / np.maximum(centroid_norms, 1e-12)

    categories = rng.integers(0, len(SPORTS_CATEGORIES), size=corpus_size)
    noise = rng.normal(scale=0.3, size=(corpus_size, emb_size)).astype(np.float32)
    embeddings = centroids[categories] + noise

    norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)

    post_ids = np.arange(corpus_size, dtype=np.int64)
    return jnp.array(embeddings), post_ids, categories


def create_sports_user_interests(
    batch_size: int,
    emb_size: int,
    seed: int = 7,
) -> Tuple[jnp.ndarray, np.ndarray]:
    """Synthetic user embeddings biased toward particular sports categories.

    Returns:
        user_embeddings: [B, D] L2-normalised user interest vectors
        preferred_categories: [B] integer primary category per user
    """
    rng = np.random.default_rng(seed)
    centroids = rng.normal(size=(len(SPORTS_CATEGORIES), emb_size)).astype(np.float32)
    centroid_norms = np.linalg.norm(centroids, axis=-1, keepdims=True)
    centroids = centroids / np.maximum(centroid_norms, 1e-12)

    preferred = rng.integers(0, len(SPORTS_CATEGORIES), size=batch_size)
    noise = rng.normal(scale=0.2, size=(batch_size, emb_size)).astype(np.float32)
    embeddings = centroids[preferred] + noise

    norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)
    return jnp.array(embeddings), preferred


# ─────────────────────────────────────────────────────────────────────────────
# Quality Metrics
# ─────────────────────────────────────────────────────────────────────────────

def precision_at_k(retrieved: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """Mean Precision@K across users.

    Args:
        retrieved:  [B, K] retrieved corpus indices
        relevant:   list of length B, each element is a set of relevant indices
        k:          cutoff
    """
    scores = []
    for user_idx in range(len(retrieved)):
        top_k = set(retrieved[user_idx, :k].tolist())
        rel = relevant[user_idx]
        scores.append(len(top_k & rel) / k)
    return float(np.mean(scores))


def recall_at_k(retrieved: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """Mean Recall@K across users."""
    scores = []
    for user_idx in range(len(retrieved)):
        top_k = set(retrieved[user_idx, :k].tolist())
        rel = relevant[user_idx]
        if len(rel) == 0:
            scores.append(0.0)
        else:
            scores.append(len(top_k & rel) / len(rel))
    return float(np.mean(scores))


def ndcg_at_k(retrieved: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """Mean NDCG@K across users (binary relevance)."""
    scores = []
    for user_idx in range(len(retrieved)):
        top_k = retrieved[user_idx, :k]
        rel = relevant[user_idx]
        dcg = sum(
            1.0 / np.log2(rank + 2)
            for rank, idx in enumerate(top_k)
            if idx in rel
        )
        ideal_hits = min(len(rel), k)
        idcg = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_hits))
        scores.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(scores))


def build_relevant_sets(
    preferred_categories: np.ndarray,
    corpus_categories: np.ndarray,
) -> List[set]:
    """For each user, the relevant set = all corpus posts in their preferred category."""
    relevant = []
    for pref in preferred_categories:
        rel_indices = set(np.where(corpus_categories == pref)[0].tolist())
        relevant.append(rel_indices)
    return relevant


# ─────────────────────────────────────────────────────────────────────────────
# Model Config Presets
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ModelPreset:
    name: str
    emb_size: int
    num_layers: int
    num_heads: int
    widening_factor: int
    key_size: int


MODEL_PRESETS: List[ModelPreset] = [
    ModelPreset("tiny",   emb_size=64,  num_layers=1, num_heads=2, widening_factor=2, key_size=32),
    ModelPreset("small",  emb_size=128, num_layers=2, num_heads=2, widening_factor=2, key_size=64),
    ModelPreset("medium", emb_size=256, num_layers=4, num_heads=4, widening_factor=2, key_size=64),
]

CORPUS_SIZES = [1_000, 10_000, 100_000]
TOP_K_VALUES = [10, 50, 100]


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark Helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_inference_runner(preset: ModelPreset) -> RecsysRetrievalInferenceRunner:
    hash_config = HashConfig(
        num_user_hashes=2,
        num_item_hashes=2,
        num_author_hashes=2,
    )
    config = PhoenixRetrievalModelConfig(
        emb_size=preset.emb_size,
        history_seq_len=32,
        candidate_seq_len=8,
        hash_config=hash_config,
        product_surface_vocab_size=16,
        model=TransformerConfig(
            emb_size=preset.emb_size,
            widening_factor=preset.widening_factor,
            key_size=preset.key_size,
            num_q_heads=preset.num_heads,
            num_kv_heads=preset.num_heads,
            num_layers=preset.num_layers,
            attn_output_multiplier=0.125,
        ),
    )
    runner = RecsysRetrievalInferenceRunner(
        runner=RetrievalModelRunner(model=config, bs_per_device=0.125),
        name=f"benchmark_{preset.name}",
    )
    return runner


def timed(fn, *args, n_warmup: int = 1, n_runs: int = 5, **kwargs):
    """Run fn(*args, **kwargs) with warmup and return (result, mean_ms, std_ms)."""
    result = None
    for _ in range(n_warmup):
        result = fn(*args, **kwargs)
        # Ensure JAX computation is complete
        try:
            jax.block_until_ready(result)
        except Exception:
            pass

    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        try:
            jax.block_until_ready(result)
        except Exception:
            pass
        latencies.append((time.perf_counter() - t0) * 1000)

    return result, float(np.mean(latencies)), float(np.std(latencies))


# ─────────────────────────────────────────────────────────────────────────────
# Main Benchmark
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BenchmarkRow:
    model_preset: str
    corpus_size: int
    emb_size: int
    num_layers: int
    top_k: int
    # latencies (ms)
    latency_model_init_ms: float
    latency_user_embed_ms: float
    latency_user_embed_std_ms: float
    latency_ann_search_ms: float
    latency_ann_search_std_ms: float
    latency_end_to_end_ms: float
    latency_end_to_end_std_ms: float
    # quality
    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float
    # memory
    peak_memory_mb: float
    # throughput
    queries_per_sec: float


def run_benchmark(
    preset: ModelPreset,
    corpus_size: int,
    top_k: int,
    batch_size: int = 4,
    corpus_tag: str = "sports",
) -> BenchmarkRow:
    print(
        f"  [{preset.name}] corpus={corpus_size:,}  top_k={top_k}  "
        f"emb={preset.emb_size}  layers={preset.num_layers} ...",
        flush=True,
    )

    num_actions = len(ACTIONS)

    # ── 1. Model init timing ─────────────────────────────────────────────────
    tracemalloc.start()
    t_init_start = time.perf_counter()
    runner = build_inference_runner(preset)
    runner.initialize()
    t_init_end = time.perf_counter()
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    init_ms = (t_init_end - t_init_start) * 1000
    peak_mb = peak_mem / 1024 / 1024

    # ── 2. Build corpus (sports-themed synthetic data) ───────────────────────
    if corpus_tag == "sports":
        corpus_embeddings, corpus_post_ids, corpus_categories = create_sports_corpus(
            corpus_size, preset.emb_size, seed=42
        )
    else:
        corpus_embeddings, corpus_post_ids = create_example_corpus(
            corpus_size, preset.emb_size, seed=42
        )
        corpus_categories = np.zeros(corpus_size, dtype=np.int32)

    runner.set_corpus(corpus_embeddings, corpus_post_ids)

    # ── 3. Create user batch ─────────────────────────────────────────────────
    hash_config = runner.runner.model.hash_config
    batch, embeddings = create_example_batch(
        batch_size=batch_size,
        emb_size=preset.emb_size,
        history_len=runner.runner.model.history_seq_len,
        num_candidates=runner.runner.model.candidate_seq_len,
        num_actions=num_actions,
        num_user_hashes=hash_config.num_user_hashes,
        num_item_hashes=hash_config.num_item_hashes,
        num_author_hashes=hash_config.num_author_hashes,
        product_surface_vocab_size=16,
    )

    # ── 4. Per-stage latency ─────────────────────────────────────────────────
    # Stage A: user embedding
    _, user_embed_mean_ms, user_embed_std_ms = timed(
        runner.encode_user, batch, embeddings, n_warmup=2, n_runs=10
    )

    # Stage B: full retrieval (user embed + ANN)
    retrieval_result_raw, e2e_mean_ms, e2e_std_ms = timed(
        runner.retrieve, batch, embeddings, top_k, n_warmup=2, n_runs=10
    )
    retrieval_result = retrieval_result_raw  # type: ignore[assignment]

    # ANN search only = e2e - user_embed (approximate; shares JIT overhead)
    ann_mean_ms = max(0.0, e2e_mean_ms - user_embed_mean_ms)
    ann_std_ms = float(np.sqrt(e2e_std_ms**2 + user_embed_std_ms**2))

    # ── 5. Quality evaluation ────────────────────────────────────────────────
    # Use synthetic user interest embeddings to build relevant sets
    _, preferred_cats = create_sports_user_interests(batch_size, preset.emb_size, seed=7)
    relevant_sets = build_relevant_sets(preferred_cats, corpus_categories)

    retrieved_indices = np.array(retrieval_result.top_k_indices)
    p_k = precision_at_k(retrieved_indices, relevant_sets, top_k)
    r_k = recall_at_k(retrieved_indices, relevant_sets, top_k)
    n_k = ndcg_at_k(retrieved_indices, relevant_sets, top_k)

    qps = (batch_size / e2e_mean_ms) * 1000

    return BenchmarkRow(
        model_preset=preset.name,
        corpus_size=corpus_size,
        emb_size=preset.emb_size,
        num_layers=preset.num_layers,
        top_k=top_k,
        latency_model_init_ms=round(init_ms, 2),
        latency_user_embed_ms=round(user_embed_mean_ms, 3),
        latency_user_embed_std_ms=round(user_embed_std_ms, 3),
        latency_ann_search_ms=round(ann_mean_ms, 3),
        latency_ann_search_std_ms=round(ann_std_ms, 3),
        latency_end_to_end_ms=round(e2e_mean_ms, 3),
        latency_end_to_end_std_ms=round(e2e_std_ms, 3),
        precision_at_k=round(p_k, 4),
        recall_at_k=round(r_k, 4),
        ndcg_at_k=round(n_k, 4),
        peak_memory_mb=round(peak_mb, 2),
        queries_per_sec=round(qps, 2),
    )


# ─────────────────────────────────────────────────────────────────────────────
# CSV Report
# ─────────────────────────────────────────────────────────────────────────────

CSV_FIELDS = [
    "model_preset", "corpus_size", "emb_size", "num_layers", "top_k",
    "latency_model_init_ms",
    "latency_user_embed_ms", "latency_user_embed_std_ms",
    "latency_ann_search_ms", "latency_ann_search_std_ms",
    "latency_end_to_end_ms", "latency_end_to_end_std_ms",
    "precision_at_k", "recall_at_k", "ndcg_at_k",
    "peak_memory_mb", "queries_per_sec",
]


def write_csv(rows: List[BenchmarkRow], path: str):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: getattr(row, k) for k in CSV_FIELDS})
    print(f"\nCSV report written → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────────────────────

def make_plots(rows: List[BenchmarkRow], path: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("matplotlib not installed – skipping plots")
        return

    fig = plt.figure(figsize=(16, 12), facecolor="#0a0a0a")
    fig.suptitle(
        "Phoenix Retrieval Benchmark — Sports Corpus",
        color="white", fontsize=14, fontweight="light", y=0.98,
    )

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)
    ax_lat = fig.add_subplot(gs[0, 0])
    ax_corpus = fig.add_subplot(gs[0, 1])
    ax_qual = fig.add_subplot(gs[0, 2])
    ax_breakdown = fig.add_subplot(gs[1, 0])
    ax_tradeoff = fig.add_subplot(gs[1, 1])
    ax_mem = fig.add_subplot(gs[1, 2])

    style = {"color": "white", "fontsize": 9, "fontweight": "light"}
    tick_style = {"colors": "#aaaaaa", "labelsize": 7}
    ORANGE = "#FF6B00"
    COLORS = ["#FF6B00", "#FF9D4D", "#FFCA8A", "#FFE8C8"]

    def style_ax(ax, title, xlabel="", ylabel=""):
        ax.set_facecolor("#111111")
        ax.spines[:].set_color("#333333")
        ax.tick_params(axis="x", **tick_style)
        ax.tick_params(axis="y", **tick_style)
        ax.set_title(title, **style, pad=6)
        if xlabel:
            ax.set_xlabel(xlabel, color="#aaaaaa", fontsize=7)
        if ylabel:
            ax.set_ylabel(ylabel, color="#aaaaaa", fontsize=7)

    # ── Plot 1: E2E latency by model preset (corpus=10k, top_k=50) ───────────
    subset = [r for r in rows if r.corpus_size == 10_000 and r.top_k == 50]
    if not subset:
        subset = rows[:3]
    presets_shown = [r.model_preset for r in subset]
    e2e_vals = [r.latency_end_to_end_ms for r in subset]
    e2e_errs = [r.latency_end_to_end_std_ms for r in subset]
    xpos = range(len(subset))
    ax_lat.bar(xpos, e2e_vals, yerr=e2e_errs, color=ORANGE, alpha=0.85,
               error_kw={"ecolor": "#aaaaaa", "capsize": 3})
    ax_lat.set_xticks(list(xpos))
    ax_lat.set_xticklabels(presets_shown, color="#aaaaaa", fontsize=7)
    style_ax(ax_lat, "E2E Latency by Model Size", ylabel="ms (corpus=10k, top_k=50)")

    # ── Plot 2: E2E latency vs corpus size (small preset, top_k=50) ──────────
    for pi, preset in enumerate(MODEL_PRESETS):
        subset_c = [r for r in rows if r.model_preset == preset.name and r.top_k == 50]
        if not subset_c:
            continue
        xs = [r.corpus_size for r in subset_c]
        ys = [r.latency_end_to_end_ms for r in subset_c]
        ax_corpus.plot(xs, ys, "o-", color=COLORS[pi], label=preset.name,
                       linewidth=1.2, markersize=4)
    ax_corpus.set_xscale("log")
    ax_corpus.legend(fontsize=7, facecolor="#222222", labelcolor="#cccccc",
                     framealpha=0.8)
    style_ax(ax_corpus, "Latency vs Corpus Size", xlabel="corpus size (log)", ylabel="ms")

    # ── Plot 3: Quality metrics by model size (corpus=10k, top_k=50) ─────────
    q_subset = [r for r in rows if r.corpus_size == 10_000 and r.top_k == 50]
    if not q_subset:
        q_subset = rows[:3]
    x = np.arange(len(q_subset))
    width = 0.25
    ax_qual.bar(x - width, [r.precision_at_k for r in q_subset], width,
                label="Precision@K", color=COLORS[0], alpha=0.85)
    ax_qual.bar(x, [r.recall_at_k for r in q_subset], width,
                label="Recall@K", color=COLORS[1], alpha=0.85)
    ax_qual.bar(x + width, [r.ndcg_at_k for r in q_subset], width,
                label="NDCG@K", color=COLORS[2], alpha=0.85)
    ax_qual.set_xticks(list(x))
    ax_qual.set_xticklabels([r.model_preset for r in q_subset], color="#aaaaaa", fontsize=7)
    ax_qual.legend(fontsize=6, facecolor="#222222", labelcolor="#cccccc", framealpha=0.8)
    style_ax(ax_qual, "Quality Metrics by Model Size", ylabel="score (corpus=10k)")

    # ── Plot 4: Latency breakdown (user_embed vs ANN) small preset ───────────
    s_rows = [r for r in rows if r.model_preset == "small" and r.top_k == 50]
    if not s_rows:
        s_rows = rows
    labels = [f"{r.corpus_size:,}" for r in s_rows]
    embed_vals = [r.latency_user_embed_ms for r in s_rows]
    ann_vals = [r.latency_ann_search_ms for r in s_rows]
    xp = range(len(s_rows))
    ax_breakdown.bar(xp, embed_vals, label="User Embed", color=COLORS[0], alpha=0.85)
    ax_breakdown.bar(xp, ann_vals, bottom=embed_vals, label="ANN Search",
                     color=COLORS[1], alpha=0.85)
    ax_breakdown.set_xticks(list(xp))
    ax_breakdown.set_xticklabels(labels, color="#aaaaaa", fontsize=7)
    ax_breakdown.legend(fontsize=7, facecolor="#222222", labelcolor="#cccccc", framealpha=0.8)
    style_ax(ax_breakdown, "Latency Breakdown (small model)", xlabel="corpus size", ylabel="ms")

    # ── Plot 5: Speed vs Quality trade-off ───────────────────────────────────
    for pi, preset in enumerate(MODEL_PRESETS):
        pts = [r for r in rows if r.model_preset == preset.name and r.corpus_size == 10_000]
        if not pts:
            continue
        xs = [r.latency_end_to_end_ms for r in pts]
        ys = [r.ndcg_at_k for r in pts]
        lbls = [f"k={r.top_k}" for r in pts]
        ax_tradeoff.scatter(xs, ys, color=COLORS[pi], label=preset.name, s=50, zorder=3)
        for x_val, y_val, lbl in zip(xs, ys, lbls):
            ax_tradeoff.annotate(
                lbl, (x_val, y_val),
                textcoords="offset points", xytext=(4, 4),
                fontsize=6, color="#aaaaaa",
            )
    ax_tradeoff.legend(fontsize=7, facecolor="#222222", labelcolor="#cccccc", framealpha=0.8)
    style_ax(ax_tradeoff, "Speed vs Quality (corpus=10k)", xlabel="latency (ms)", ylabel="NDCG@K")

    # ── Plot 6: Peak memory by model size ────────────────────────────────────
    mem_subset = [r for r in rows if r.corpus_size == 10_000 and r.top_k == 50]
    if not mem_subset:
        mem_subset = rows
    xpos2 = range(len(mem_subset))
    ax_mem.bar(xpos2, [r.peak_memory_mb for r in mem_subset], color=ORANGE, alpha=0.85)
    ax_mem.set_xticks(list(xpos2))
    ax_mem.set_xticklabels([r.model_preset for r in mem_subset], color="#aaaaaa", fontsize=7)
    style_ax(ax_mem, "Peak Memory (model init)", xlabel="model size", ylabel="MB (corpus=10k)")

    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0a0a0a")
    plt.close(fig)
    print(f"Plots written       → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Summary to stdout
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(rows: List[BenchmarkRow]):
    header = (
        f"{'Model':<8} {'Corpus':>8} {'TopK':>5} "
        f"{'E2E(ms)':>9} {'P@K':>7} {'R@K':>7} {'NDCG':>7} "
        f"{'Mem(MB)':>8} {'QPS':>8}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for r in rows:
        print(
            f"{r.model_preset:<8} {r.corpus_size:>8,} {r.top_k:>5} "
            f"{r.latency_end_to_end_ms:>9.2f} "
            f"{r.precision_at_k:>7.4f} {r.recall_at_k:>7.4f} {r.ndcg_at_k:>7.4f} "
            f"{r.peak_memory_mb:>8.1f} {r.queries_per_sec:>8.1f}"
        )
    print(sep + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phoenix Retrieval Benchmark")
    parser.add_argument(
        "--corpus", default="sports", choices=["sports", "random"],
        help="Corpus type to benchmark against (default: sports)",
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="Run a smaller sweep (tiny+small models, 1k/10k corpus) for CI",
    )
    args = parser.parse_args()

    if args.fast:
        presets = MODEL_PRESETS[:2]
        corpus_sizes = [1_000, 10_000]
        top_k_values = [10, 50]
    else:
        presets = MODEL_PRESETS
        corpus_sizes = CORPUS_SIZES
        top_k_values = TOP_K_VALUES

    print(f"\n{'='*60}")
    print(f"  Phoenix Retrieval Benchmark — {args.corpus} corpus")
    print(f"  JAX version : {jax.__version__}")
    print(f"  Devices     : {jax.devices()}")
    print(f"  Models      : {[p.name for p in presets]}")
    print(f"  Corpus sizes: {corpus_sizes}")
    print(f"  Top-K values: {top_k_values}")
    print(f"{'='*60}\n")

    rows: List[BenchmarkRow] = []
    total = len(presets) * len(corpus_sizes) * len(top_k_values)
    done = 0
    for preset in presets:
        for corpus_size in corpus_sizes:
            for top_k in top_k_values:
                done += 1
                print(f"[{done}/{total}]", end=" ")
                row = run_benchmark(
                    preset=preset,
                    corpus_size=corpus_size,
                    top_k=top_k,
                    corpus_tag=args.corpus,
                )
                rows.append(row)

    print_summary(rows)

    csv_path = os.path.join(OUTPUT_DIR, "benchmark_report.csv")
    plot_path = os.path.join(OUTPUT_DIR, "benchmark_plots.png")
    write_csv(rows, csv_path)
    make_plots(rows, plot_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
