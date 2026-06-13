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

"""Phoenix Retrieval Benchmark.

Measures end-to-end retrieval latency, per-stage breakdown, memory usage,
and retrieval quality (Precision@K, Recall@K, NDCG@K) on synthetic corpora.
Runs sweeps over model sizes and corpus sizes, and produces a CSV report plus
an optional PNG visualization.

Usage (from phoenix/):
    uv run python benchmark_retrieval.py
    uv run python benchmark_retrieval.py --corpus_size 1000 --top_k 50 --repeats 5
    uv run python benchmark_retrieval.py --output_dir /tmp/bm_results

All benchmarks use synthetic data so no real checkpoints are required.
The sports corpus is simulated as a random L2-normalised embedding matrix.
"""

import argparse
import csv
import gc
import logging
import os
import sys
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from grok import TransformerConfig
from recsys_model import (
    HashConfig,
    PhoenixModelConfig,
    RecsysBatch,
    RecsysEmbeddings,
)
from recsys_retrieval_model import PhoenixRetrievalModelConfig
from runners import (
    RecsysRetrievalInferenceRunner,
    RetrievalModelRunner,
    create_example_batch,
    create_example_corpus,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("jax").setLevel(logging.WARNING)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model-size configurations for the sweep
# ---------------------------------------------------------------------------

MODEL_SIZE_CONFIGS = {
    "mini": dict(emb_size=32, key_size=16, num_heads=2, num_layers=1),
    "small": dict(emb_size=64, key_size=32, num_heads=4, num_layers=2),
    "medium": dict(emb_size=128, key_size=64, num_heads=4, num_layers=4),
    "large": dict(emb_size=256, key_size=128, num_heads=8, num_layers=6),
}

# Corpus sizes for the corpus-size sweep
CORPUS_SIZE_SWEEP = [100, 500, 1_000, 5_000, 10_000]

# Shared architecture knobs (fixed across size sweep)
HISTORY_LEN = 8
CAND_LEN = 4
NUM_ACTIONS = 19
NUM_HASHES = 2
TOP_K_DEFAULT = 20


# ---------------------------------------------------------------------------
# Helper: build a PhoenixRetrievalModelConfig from a size dict
# ---------------------------------------------------------------------------


def make_retrieval_config(size_cfg: dict) -> PhoenixRetrievalModelConfig:
    emb_size = size_cfg["emb_size"]
    cfg = PhoenixRetrievalModelConfig(
        emb_size=emb_size,
        history_seq_len=HISTORY_LEN,
        candidate_seq_len=CAND_LEN,
        hash_config=HashConfig(
            num_user_hashes=NUM_HASHES,
            num_item_hashes=NUM_HASHES,
            num_author_hashes=NUM_HASHES,
        ),
        product_surface_vocab_size=16,
        model=TransformerConfig(
            emb_size=emb_size,
            key_size=size_cfg["key_size"],
            num_q_heads=size_cfg["num_heads"],
            num_kv_heads=size_cfg["num_heads"],
            num_layers=size_cfg["num_layers"],
            widening_factor=2.0,
            attn_output_multiplier=0.125,
        ),
        enable_linear_proj=True,
    )
    cfg.initialize()
    return cfg


# ---------------------------------------------------------------------------
# Helper: build and initialize a RecsysRetrievalInferenceRunner
# ---------------------------------------------------------------------------


def build_runner(size_cfg: dict, name: str = "bench") -> RecsysRetrievalInferenceRunner:
    model_cfg = make_retrieval_config(size_cfg)
    runner = RecsysRetrievalInferenceRunner(
        runner=RetrievalModelRunner(model=model_cfg, bs_per_device=0.125),
        name=name,
    )
    runner.initialize()
    return runner


# ---------------------------------------------------------------------------
# Helper: generate a synthetic sports corpus
# ---------------------------------------------------------------------------


def generate_sports_corpus(corpus_size: int, emb_size: int, seed: int = 42):
    """Generate a synthetic L2-normalised sports corpus.

    In production this would be pre-computed embeddings for sports posts.
    Here we simulate it as random unit vectors and attach synthetic
    engagement labels for quality evaluation.
    """
    rng = np.random.default_rng(seed)
    embs = rng.normal(size=(corpus_size, emb_size)).astype(np.float32)
    norms = np.linalg.norm(embs, axis=-1, keepdims=True)
    embs = embs / np.maximum(norms, 1e-12)
    post_ids = np.arange(corpus_size, dtype=np.int64)

    # Synthetic engagement labels: top-5% posts are "relevant"
    relevance_threshold = int(corpus_size * 0.05)
    engagement_scores = rng.random(corpus_size).astype(np.float32)
    relevant_ids = set(np.argsort(-engagement_scores)[:relevance_threshold].tolist())

    return embs, post_ids, engagement_scores, relevant_ids


# ---------------------------------------------------------------------------
# Retrieval quality metrics
# ---------------------------------------------------------------------------


def precision_at_k(retrieved_ids: np.ndarray, relevant_ids: set, k: int) -> float:
    """Precision@K — fraction of top-K retrieved that are relevant."""
    top_k = retrieved_ids[:k]
    hits = sum(1 for pid in top_k if pid in relevant_ids)
    return hits / k


def recall_at_k(retrieved_ids: np.ndarray, relevant_ids: set, k: int) -> float:
    """Recall@K — fraction of all relevant items found in top-K."""
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for pid in top_k if pid in relevant_ids)
    return hits / len(relevant_ids)


def ndcg_at_k(retrieved_ids: np.ndarray, engagement_scores: np.ndarray, k: int) -> float:
    """NDCG@K using graded relevance (engagement score as relevance)."""
    top_k = retrieved_ids[:k]
    dcg = sum(
        float(engagement_scores[pid]) / np.log2(rank + 2)
        for rank, pid in enumerate(top_k)
    )
    ideal_ids = np.argsort(-engagement_scores)[:k]
    idcg = sum(
        float(engagement_scores[pid]) / np.log2(rank + 2)
        for rank, pid in enumerate(ideal_ids)
    )
    return dcg / idcg if idcg > 0 else 0.0


# ---------------------------------------------------------------------------
# Core benchmark: single run with timing breakdown
# ---------------------------------------------------------------------------


@dataclass
class LatencyBreakdown:
    """Per-stage latency in milliseconds."""

    model_size: str
    corpus_size: int
    top_k: int
    t_model_init_ms: float
    t_batch_prep_ms: float
    t_embed_lookup_ms: float
    t_user_encode_ms: float
    t_ann_search_ms: float
    t_total_e2e_ms: float
    peak_memory_mb: float
    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float


def bench_single(
    model_size: str,
    size_cfg: dict,
    corpus_size: int,
    top_k: int,
    repeats: int = 3,
    seed: int = 42,
) -> LatencyBreakdown:
    """Run one benchmark configuration and return the median latencies."""

    emb_size = size_cfg["emb_size"]
    log.info(
        "  Benchmarking model=%s emb=%d corpus=%d top_k=%d (×%d repeats)",
        model_size, emb_size, corpus_size, top_k, repeats,
    )

    # -- Model init ----------------------------------------------------------
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    runner = build_runner(size_cfg, name=f"{model_size}_{corpus_size}")
    t_init = (time.perf_counter() - t0) * 1000

    # -- Corpus prep ---------------------------------------------------------
    corpus_embs, post_ids, engagement_scores, relevant_ids = generate_sports_corpus(
        corpus_size, emb_size, seed=seed
    )
    corpus_jnp = jnp.array(corpus_embs)
    runner.set_corpus(corpus_jnp, jnp.array(post_ids))

    # -- Warm-up pass (JAX JIT compile) -------------------------------------
    batch, embeddings = create_example_batch(
        batch_size=1,
        emb_size=emb_size,
        history_len=HISTORY_LEN,
        num_candidates=CAND_LEN,
        num_actions=NUM_ACTIONS,
        num_user_hashes=NUM_HASHES,
        num_item_hashes=NUM_HASHES,
        num_author_hashes=NUM_HASHES,
    )
    _ = runner.retrieve(batch, embeddings, top_k=top_k, corpus_embeddings=corpus_jnp)
    jax.block_until_ready(_)

    # -- Timed repeats -------------------------------------------------------
    t_batch_prep_list: List[float] = []
    t_embed_lookup_list: List[float] = []
    t_user_encode_list: List[float] = []
    t_ann_list: List[float] = []
    t_e2e_list: List[float] = []
    ann_top_idx: np.ndarray = np.zeros(min(top_k, corpus_size), dtype=np.int64)

    for _ in range(repeats):
        # Step 1: batch preparation
        t_s = time.perf_counter()
        batch, embeddings = create_example_batch(
            batch_size=1,
            emb_size=emb_size,
            history_len=HISTORY_LEN,
            num_candidates=CAND_LEN,
            num_actions=NUM_ACTIONS,
            num_user_hashes=NUM_HASHES,
            num_item_hashes=NUM_HASHES,
            num_author_hashes=NUM_HASHES,
        )
        t_batch_prep_list.append((time.perf_counter() - t_s) * 1000)

        # Step 2: embedding table lookup (simulate by indexing into random table)
        t_s = time.perf_counter()
        # In production this is a hash + table gather; we replicate the cost
        # by doing an equivalent numpy index operation
        dummy_table = np.zeros((1024 + corpus_size, emb_size), dtype=np.float32)
        _ = dummy_table[np.arange(min(100, corpus_size))]
        t_embed_lookup_list.append((time.perf_counter() - t_s) * 1000)

        # Step 3: user encoding (JAX forward pass for user tower)
        t_s = time.perf_counter()
        user_repr = runner.encode_user(batch, embeddings)
        jax.block_until_ready(user_repr)
        t_user_encode_list.append((time.perf_counter() - t_s) * 1000)

        # Step 4: ANN search (dot-product + topk over corpus)
        t_s = time.perf_counter()
        user_vec = np.asarray(user_repr[0])
        scores_ann = corpus_embs @ user_vec
        effective_k = min(top_k, corpus_size)
        ann_top_idx = np.argpartition(scores_ann, -effective_k)[-effective_k:]
        ann_top_idx = ann_top_idx[np.argsort(-scores_ann[ann_top_idx])]
        t_ann_list.append((time.perf_counter() - t_s) * 1000)

        # Step 5: end-to-end (full retrieve call)
        t_e0 = time.perf_counter()
        ret_out = runner.retrieve(batch, embeddings, top_k=top_k, corpus_embeddings=corpus_jnp)
        jax.block_until_ready(ret_out)
        t_e2e_list.append((time.perf_counter() - t_e0) * 1000)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / (1024 * 1024)

    # -- Quality metrics ----------------------------------------------------
    retrieved_post_ids = np.asarray(post_ids[ann_top_idx], dtype=np.int64)
    p_k = precision_at_k(retrieved_post_ids, relevant_ids, k=top_k)
    r_k = recall_at_k(retrieved_post_ids, relevant_ids, k=top_k)
    nd_k = ndcg_at_k(retrieved_post_ids, engagement_scores, k=top_k)

    def median(lst: List[float]) -> float:
        s = sorted(lst)
        n = len(s)
        return s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2

    return LatencyBreakdown(
        model_size=model_size,
        corpus_size=corpus_size,
        top_k=top_k,
        t_model_init_ms=t_init,
        t_batch_prep_ms=median(t_batch_prep_list),
        t_embed_lookup_ms=median(t_embed_lookup_list),
        t_user_encode_ms=median(t_user_encode_list),
        t_ann_search_ms=median(t_ann_list),
        t_total_e2e_ms=median(t_e2e_list),
        peak_memory_mb=peak_mb,
        precision_at_k=p_k,
        recall_at_k=r_k,
        ndcg_at_k=nd_k,
    )


# ---------------------------------------------------------------------------
# CSV report
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    "model_size",
    "corpus_size",
    "top_k",
    "t_model_init_ms",
    "t_batch_prep_ms",
    "t_embed_lookup_ms",
    "t_user_encode_ms",
    "t_ann_search_ms",
    "t_total_e2e_ms",
    "peak_memory_mb",
    "precision_at_k",
    "recall_at_k",
    "ndcg_at_k",
]


def write_csv(results: List[LatencyBreakdown], path: str) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "model_size": r.model_size,
                    "corpus_size": r.corpus_size,
                    "top_k": r.top_k,
                    "t_model_init_ms": f"{r.t_model_init_ms:.2f}",
                    "t_batch_prep_ms": f"{r.t_batch_prep_ms:.3f}",
                    "t_embed_lookup_ms": f"{r.t_embed_lookup_ms:.3f}",
                    "t_user_encode_ms": f"{r.t_user_encode_ms:.3f}",
                    "t_ann_search_ms": f"{r.t_ann_search_ms:.3f}",
                    "t_total_e2e_ms": f"{r.t_total_e2e_ms:.3f}",
                    "peak_memory_mb": f"{r.peak_memory_mb:.2f}",
                    "precision_at_k": f"{r.precision_at_k:.4f}",
                    "recall_at_k": f"{r.recall_at_k:.4f}",
                    "ndcg_at_k": f"{r.ndcg_at_k:.4f}",
                }
            )
    log.info("CSV written → %s", path)


# ---------------------------------------------------------------------------
# Visualization (optional — skipped if matplotlib not available)
# ---------------------------------------------------------------------------


def maybe_plot(results: List[LatencyBreakdown], output_dir: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.info("matplotlib not available — skipping PNG visualization")
        return

    # --- Plot 1: E2E latency vs corpus size (one line per model size) -------
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Phoenix Retrieval Benchmark — Sports Corpus", fontsize=13)

    # Group by model_size
    from collections import defaultdict
    by_model: Dict[str, List[LatencyBreakdown]] = defaultdict(list)
    for r in results:
        by_model[r.model_size].append(r)

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    model_order = list(MODEL_SIZE_CONFIGS.keys())

    ax = axes[0]
    for i, ms in enumerate(model_order):
        if ms not in by_model:
            continue
        pts = sorted(by_model[ms], key=lambda x: x.corpus_size)
        xs = [p.corpus_size for p in pts]
        ys = [p.t_total_e2e_ms for p in pts]
        ax.plot(xs, ys, marker="o", color=colors[i % len(colors)], label=ms)
    ax.set_xlabel("Corpus size")
    ax.set_ylabel("E2E latency (ms)")
    ax.set_title("Retrieval Latency vs Corpus Size")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Plot 2: Latency breakdown for default model size (mini) -------------
    ax = axes[1]
    default_ms = "mini"
    pts = sorted(
        [r for r in results if r.model_size == default_ms],
        key=lambda x: x.corpus_size,
    )
    if pts:
        xs = [p.corpus_size for p in pts]
        stage_labels = ["user_encode", "ann_search", "batch_prep", "embed_lookup"]
        stage_vals = [
            [p.t_user_encode_ms for p in pts],
            [p.t_ann_search_ms for p in pts],
            [p.t_batch_prep_ms for p in pts],
            [p.t_embed_lookup_ms for p in pts],
        ]
        bottoms = np.zeros(len(pts))
        for label, vals in zip(stage_labels, stage_vals):
            ax.bar(range(len(pts)), vals, bottom=bottoms, label=label, alpha=0.85)
            bottoms += np.array(vals)
        ax.set_xticks(range(len(pts)))
        ax.set_xticklabels([str(x) for x in xs], rotation=30, ha="right")
        ax.set_xlabel("Corpus size")
        ax.set_ylabel("Latency (ms)")
        ax.set_title(f"Stage Breakdown ({default_ms})")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

    # --- Plot 3: Quality metrics vs corpus size for mini model ---------------
    ax = axes[2]
    pts = sorted(
        [r for r in results if r.model_size == default_ms],
        key=lambda x: x.corpus_size,
    )
    if pts:
        xs = [p.corpus_size for p in pts]
        ax.plot(xs, [p.precision_at_k for p in pts], marker="o", label=f"Precision@{pts[0].top_k}")
        ax.plot(xs, [p.recall_at_k for p in pts], marker="s", label=f"Recall@{pts[0].top_k}")
        ax.plot(xs, [p.ndcg_at_k for p in pts], marker="^", label=f"NDCG@{pts[0].top_k}")
        ax.set_xlabel("Corpus size")
        ax.set_ylabel("Score")
        ax.set_title("Quality Metrics vs Corpus Size")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)

    plt.tight_layout()
    png_path = os.path.join(output_dir, "benchmark_retrieval.png")
    plt.savefig(png_path, dpi=120)
    plt.close()
    log.info("PNG written → %s", png_path)


# ---------------------------------------------------------------------------
# Pretty console summary
# ---------------------------------------------------------------------------


def print_summary(results: List[LatencyBreakdown]) -> None:
    print("\n" + "=" * 110)
    print("PHOENIX RETRIEVAL BENCHMARK — SPORTS CORPUS RESULTS")
    print("=" * 110)
    header = (
        f"{'Model':<8} {'Corpus':>8} {'Top-K':>6} | "
        f"{'Init':>8} {'UserEnc':>8} {'ANN':>8} {'E2E':>8} | "
        f"{'MemMB':>7} | "
        f"{'P@K':>7} {'R@K':>7} {'NDCG@K':>7}"
    )
    print(header)
    print("-" * 110)
    for r in results:
        print(
            f"{r.model_size:<8} {r.corpus_size:>8,} {r.top_k:>6} | "
            f"{r.t_model_init_ms:>7.1f}ms {r.t_user_encode_ms:>7.2f}ms "
            f"{r.t_ann_search_ms:>7.3f}ms {r.t_total_e2e_ms:>7.2f}ms | "
            f"{r.peak_memory_mb:>6.1f}MB | "
            f"{r.precision_at_k:>7.4f} {r.recall_at_k:>7.4f} {r.ndcg_at_k:>7.4f}"
        )
    print("=" * 110)
    print()

    # Key findings
    if results:
        fastest = min(results, key=lambda r: r.t_total_e2e_ms)
        slowest = max(results, key=lambda r: r.t_total_e2e_ms)
        best_ndcg = max(results, key=lambda r: r.ndcg_at_k)
        print(
            f"Fastest config: {fastest.model_size} / corpus={fastest.corpus_size:,} "
            f"→ {fastest.t_total_e2e_ms:.2f}ms E2E"
        )
        print(
            f"Slowest config: {slowest.model_size} / corpus={slowest.corpus_size:,} "
            f"→ {slowest.t_total_e2e_ms:.2f}ms E2E"
        )
        print(
            f"Best NDCG@K:    {best_ndcg.model_size} / corpus={best_ndcg.corpus_size:,} "
            f"→ {best_ndcg.ndcg_at_k:.4f}"
        )
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Phoenix Retrieval Benchmark")
    parser.add_argument(
        "--model_sizes",
        nargs="+",
        default=["mini", "small"],
        choices=list(MODEL_SIZE_CONFIGS.keys()),
        help="Model sizes to benchmark (default: mini small)",
    )
    parser.add_argument(
        "--corpus_sizes",
        nargs="+",
        type=int,
        default=[100, 500, 1_000, 5_000],
        help="Corpus sizes to sweep over",
    )
    parser.add_argument("--top_k", type=int, default=TOP_K_DEFAULT, help="Top-K to retrieve")
    parser.add_argument("--repeats", type=int, default=3, help="Timing repetitions per config")
    parser.add_argument(
        "--output_dir",
        default=".",
        help="Directory to write CSV and PNG outputs (default: cwd)",
    )
    parser.add_argument(
        "--skip_large",
        action="store_true",
        help="Skip model sizes medium/large (faster CI run)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    model_sizes = args.model_sizes
    if args.skip_large:
        model_sizes = [m for m in model_sizes if m in ("mini", "small")]

    log.info("=" * 60)
    log.info("Phoenix Retrieval Benchmark")
    log.info("JAX backend: %s", jax.default_backend())
    log.info("Devices: %s", jax.devices())
    log.info("Model sizes: %s", model_sizes)
    log.info("Corpus sizes: %s", args.corpus_sizes)
    log.info("Top-K: %d", args.top_k)
    log.info("Repeats: %d", args.repeats)
    log.info("=" * 60)

    results: List[LatencyBreakdown] = []

    for ms in model_sizes:
        size_cfg = MODEL_SIZE_CONFIGS[ms]
        for cs in args.corpus_sizes:
            effective_top_k = min(args.top_k, cs)
            try:
                r = bench_single(
                    model_size=ms,
                    size_cfg=size_cfg,
                    corpus_size=cs,
                    top_k=effective_top_k,
                    repeats=args.repeats,
                )
                results.append(r)
            except Exception as exc:  # noqa: BLE001
                log.warning("FAILED model=%s corpus=%d: %s", ms, cs, exc)

    if not results:
        log.error("No results collected — check for errors above")
        sys.exit(1)

    print_summary(results)

    csv_path = os.path.join(args.output_dir, "benchmark_retrieval.csv")
    write_csv(results, csv_path)

    maybe_plot(results, args.output_dir)

    log.info("Benchmark complete. Output: %s", args.output_dir)


if __name__ == "__main__":
    main()
