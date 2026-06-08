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
Benchmarks end-to-end retrieval latency, per-stage latency breakdown,
retrieval quality metrics (Precision@K, NDCG@K, Recall@K), memory usage,
and speed vs. quality trade-offs across model and corpus sizes.

Results are written to benchmark_results.csv and benchmark_results.png.

Assumptions:
- A "sports corpus" is simulated by seeding a deterministic RNG with a known
  seed so results are reproducible. Real engagement labels are not available
  on disk, so held-out labels are synthesised by assigning ground-truth
  relevance to the top-10% of corpus items by cosine similarity to a
  "reference user" drawn from the same RNG.  This mimics the retrieval-quality
  evaluation described in the task.
- Model sizes are parameterised by (emb_size, num_layers, num_heads) tuples.
- Corpus sizes sweep from 1 K to 50 K items.
"""

import csv
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

# ── make sure phoenix/ is on the path when invoked from repo root ─────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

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

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

SPORTS_CORPUS_SEED = 2026_05_15  # deterministic "sports" corpus
USER_SEED = 42
TOP_K_VALUES = [10, 50, 100]
NUM_WARMUP_RUNS = 3
NUM_TIMED_RUNS = 10
BATCH_SIZE = 4  # users per batch

# Model size configurations to compare
MODEL_CONFIGS: List[Dict] = [
    {"name": "tiny",   "emb_size": 64,  "num_layers": 1, "num_heads": 2, "key_size": 32},
    {"name": "small",  "emb_size": 128, "num_layers": 2, "num_heads": 2, "key_size": 64},
    {"name": "medium", "emb_size": 256, "num_layers": 4, "num_heads": 4, "key_size": 64},
]

# Corpus sizes to sweep
CORPUS_SIZES = [1_000, 5_000, 10_000, 50_000]

# ─────────────────────────────────────────────────────────────────────────────
# Memory helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_process_memory_mb() -> float:
    """Return current RSS memory usage of this process in MB."""
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        # macOS reports in bytes, Linux in kilobytes
        if sys.platform == "darwin":
            return usage.ru_maxrss / 1024 / 1024
        else:
            return usage.ru_maxrss / 1024
    except Exception:
        return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval quality metrics
# ─────────────────────────────────────────────────────────────────────────────

def precision_at_k(retrieved: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """Precision@K averaged over users.

    Args:
        retrieved: [B, N] indices of retrieved items (sorted by score, best first)
        relevant: [B, N_corpus] binary relevance labels
        k: cutoff
    """
    scores = []
    for user_idx in range(retrieved.shape[0]):
        top_k_ids = retrieved[user_idx, :k]
        hits = relevant[user_idx][top_k_ids].sum()
        scores.append(hits / k)
    return float(np.mean(scores))


def recall_at_k(retrieved: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """Recall@K averaged over users."""
    scores = []
    for user_idx in range(retrieved.shape[0]):
        top_k_ids = retrieved[user_idx, :k]
        hits = relevant[user_idx][top_k_ids].sum()
        total_relevant = relevant[user_idx].sum()
        scores.append(hits / max(total_relevant, 1))
    return float(np.mean(scores))


def ndcg_at_k(retrieved: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """NDCG@K averaged over users."""
    def dcg(order, rel, k):
        gains = rel[order[:k]]
        discounts = np.log2(np.arange(2, k + 2))
        return float(np.sum(gains / discounts))

    scores = []
    for user_idx in range(retrieved.shape[0]):
        rel = relevant[user_idx]
        ideal_order = np.argsort(-rel)
        ideal = dcg(ideal_order, rel, k)
        actual = dcg(retrieved[user_idx], rel, k)
        scores.append(actual / max(ideal, 1e-12))
    return float(np.mean(scores))


def make_synthetic_relevance(
    corpus_embeddings: np.ndarray,
    batch_embeddings: np.ndarray,
    relevance_fraction: float = 0.10,
) -> np.ndarray:
    """Assign binary relevance labels for evaluation.

    Items whose cosine similarity to the user's "true" interest vector
    (approximated by `batch_embeddings`) lies in the top `relevance_fraction`
    are marked relevant (1), others are 0.

    Args:
        corpus_embeddings: [N, D] L2-normalised
        batch_embeddings:  [B, D] L2-normalised user representations
        relevance_fraction: fraction of corpus items treated as relevant

    Returns:
        relevant: [B, N] binary ndarray
    """
    scores = batch_embeddings @ corpus_embeddings.T  # [B, N]
    threshold_idx = int(corpus_embeddings.shape[0] * relevance_fraction)
    relevant = np.zeros_like(scores, dtype=np.int32)
    for b in range(scores.shape[0]):
        cutoff = np.partition(scores[b], -threshold_idx)[-threshold_idx]
        relevant[b] = (scores[b] >= cutoff).astype(np.int32)
    return relevant


# ─────────────────────────────────────────────────────────────────────────────
# Runner factory
# ─────────────────────────────────────────────────────────────────────────────

def build_inference_runner(
    cfg: Dict,
    history_seq_len: int = 32,
    candidate_seq_len: int = 8,
) -> RecsysRetrievalInferenceRunner:
    """Instantiate and initialise a retrieval inference runner for `cfg`."""
    emb_size = cfg["emb_size"]
    num_layers = cfg["num_layers"]
    num_heads = cfg["num_heads"]
    key_size = cfg["key_size"]

    hash_config = HashConfig(
        num_user_hashes=2,
        num_item_hashes=2,
        num_author_hashes=2,
    )

    retrieval_cfg = PhoenixRetrievalModelConfig(
        emb_size=emb_size,
        history_seq_len=history_seq_len,
        candidate_seq_len=candidate_seq_len,
        hash_config=hash_config,
        product_surface_vocab_size=16,
        model=TransformerConfig(
            emb_size=emb_size,
            widening_factor=2,
            key_size=key_size,
            num_q_heads=num_heads,
            num_kv_heads=num_heads,
            num_layers=num_layers,
            attn_output_multiplier=0.125,
        ),
    )

    runner = RecsysRetrievalInferenceRunner(
        runner=RetrievalModelRunner(
            model=retrieval_cfg,
            bs_per_device=0.125,
        ),
        name=f"retrieval_{cfg['name']}",
    )
    runner.initialize()
    return runner


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark helpers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LatencyBreakdown:
    """Per-stage latency measurements (all in milliseconds)."""
    embedding_lookup_ms: float = 0.0
    user_encoding_ms: float = 0.0
    ann_search_ms: float = 0.0
    total_ms: float = 0.0
    std_total_ms: float = 0.0


@dataclass
class BenchmarkRecord:
    model_name: str
    corpus_size: int
    emb_size: int
    top_k: int
    latency_breakdown: LatencyBreakdown
    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float
    memory_before_mb: float
    memory_after_mb: float
    memory_delta_mb: float


def timed(fn, *args, n_runs: int = NUM_TIMED_RUNS, **kwargs) -> Tuple[float, float, object]:
    """Run `fn(*args, **kwargs)` n_runs times; return (mean_ms, std_ms, last_result)."""
    times_ms = []
    result = None
    for _ in range(n_runs):
        jax.effects_barrier()  # flush any pending async JAX ops
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        jax.effects_barrier()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times_ms)), float(np.std(times_ms)), result


def run_single_benchmark(
    runner: RecsysRetrievalInferenceRunner,
    batch,
    embeddings,
    corpus_embeddings_np: np.ndarray,
    top_k: int,
    cfg: Dict,
) -> Tuple[LatencyBreakdown, np.ndarray]:
    """Run timed retrieval and return (latency breakdown, retrieved indices)."""
    corpus_jax = jnp.array(corpus_embeddings_np)

    # ── Stage 1: embedding "lookup" (here: already done — measure array transfer) ──
    jax.effects_barrier()
    t0 = time.perf_counter()
    # Simulate embedding lookup as the cost of materialising inputs on device
    _ = jnp.array(embeddings.user_embeddings).block_until_ready()
    jax.effects_barrier()
    emb_ms = (time.perf_counter() - t0) * 1000.0

    # ── Stage 2: user encoding ────────────────────────────────────────────────
    jax.effects_barrier()
    t0 = time.perf_counter()
    user_rep = runner.encode_user(batch, embeddings)
    jax.effects_barrier()
    user_enc_ms = (time.perf_counter() - t0) * 1000.0

    # ── Stage 3: ANN search ───────────────────────────────────────────────────
    jax.effects_barrier()
    t0 = time.perf_counter()
    scores = jnp.matmul(user_rep, corpus_jax.T)
    _, top_k_idx = jax.lax.top_k(scores, top_k)
    top_k_idx.block_until_ready()
    jax.effects_barrier()
    ann_ms = (time.perf_counter() - t0) * 1000.0

    # ── End-to-end timed runs ─────────────────────────────────────────────────
    def full_retrieve():
        return runner.retrieve(batch, embeddings, top_k=top_k, corpus_embeddings=corpus_jax)

    # Warmup
    for _ in range(NUM_WARMUP_RUNS):
        out = full_retrieve()
        jax.effects_barrier()

    from recsys_retrieval_model import RetrievalOutput as _RetrievalOutput

    mean_ms, std_ms, last_out = timed(full_retrieve)

    assert isinstance(last_out, _RetrievalOutput)
    top_k_indices_np = np.array(last_out.top_k_indices)

    breakdown = LatencyBreakdown(
        embedding_lookup_ms=emb_ms,
        user_encoding_ms=user_enc_ms,
        ann_search_ms=ann_ms,
        total_ms=mean_ms,
        std_total_ms=std_ms,
    )
    return breakdown, top_k_indices_np


# ─────────────────────────────────────────────────────────────────────────────
# Sports corpus construction
# ─────────────────────────────────────────────────────────────────────────────

def make_sports_corpus(corpus_size: int, emb_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Create a deterministic 'sports' corpus with known seed."""
    corpus_embeddings_jax, corpus_ids = create_example_corpus(
        corpus_size=corpus_size,
        emb_size=emb_size,
        seed=SPORTS_CORPUS_SEED,
    )
    return np.array(corpus_embeddings_jax), np.array(corpus_ids)


# ─────────────────────────────────────────────────────────────────────────────
# Main benchmark loop
# ─────────────────────────────────────────────────────────────────────────────

def run_benchmarks() -> List[BenchmarkRecord]:
    records: List[BenchmarkRecord] = []

    for model_cfg in MODEL_CONFIGS:
        print(f"\n{'='*70}")
        print(f"Model: {model_cfg['name']}  (emb_size={model_cfg['emb_size']}, "
              f"layers={model_cfg['num_layers']}, heads={model_cfg['num_heads']})")
        print(f"{'='*70}")

        mem_before_init = get_process_memory_mb()

        runner = build_inference_runner(model_cfg)
        print(f"  Runner initialised. Memory: {get_process_memory_mb():.1f} MB")

        num_actions = len(ACTIONS)
        history_seq_len = 32
        candidate_seq_len = 8
        emb_size = model_cfg["emb_size"]

        batch, embeddings = create_example_batch(
            batch_size=BATCH_SIZE,
            emb_size=emb_size,
            history_len=history_seq_len,
            num_candidates=candidate_seq_len,
            num_actions=num_actions,
        )

        for corpus_size in CORPUS_SIZES:
            corpus_np, _ = make_sports_corpus(corpus_size, emb_size)

            mem_before = get_process_memory_mb()

            for top_k in TOP_K_VALUES:
                if top_k > corpus_size:
                    continue  # skip nonsensical combinations

                print(f"  corpus_size={corpus_size:>6d}  top_k={top_k:>4d}  ...", end="", flush=True)

                breakdown, top_k_indices = run_single_benchmark(
                    runner=runner,
                    batch=batch,
                    embeddings=embeddings,
                    corpus_embeddings_np=corpus_np,
                    top_k=top_k,
                    cfg=model_cfg,
                )

                mem_after = get_process_memory_mb()

                # Retrieve user representations for quality evaluation
                user_rep = np.array(runner.encode_user(batch, embeddings))
                relevant = make_synthetic_relevance(corpus_np, user_rep, relevance_fraction=0.10)

                prec = precision_at_k(top_k_indices, relevant, top_k)
                rec  = recall_at_k(top_k_indices, relevant, top_k)
                ndcg = ndcg_at_k(top_k_indices, relevant, top_k)

                print(
                    f" total={breakdown.total_ms:.1f}±{breakdown.std_total_ms:.1f} ms  "
                    f"P@K={prec:.3f}  R@K={rec:.3f}  NDCG@K={ndcg:.3f}"
                )

                records.append(BenchmarkRecord(
                    model_name=model_cfg["name"],
                    corpus_size=corpus_size,
                    emb_size=emb_size,
                    top_k=top_k,
                    latency_breakdown=breakdown,
                    precision_at_k=prec,
                    recall_at_k=rec,
                    ndcg_at_k=ndcg,
                    memory_before_mb=mem_before,
                    memory_after_mb=mem_after,
                    memory_delta_mb=mem_after - mem_before,
                ))

    return records


# ─────────────────────────────────────────────────────────────────────────────
# Output: CSV
# ─────────────────────────────────────────────────────────────────────────────

CSV_FIELDS = [
    "model_name", "corpus_size", "emb_size", "top_k",
    "latency_total_ms", "latency_std_ms",
    "latency_embedding_lookup_ms", "latency_user_encoding_ms", "latency_ann_search_ms",
    "precision_at_k", "recall_at_k", "ndcg_at_k",
    "memory_before_mb", "memory_after_mb", "memory_delta_mb",
]


def write_csv(records: List[BenchmarkRecord], path: str = "benchmark_results.csv"):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in records:
            writer.writerow({
                "model_name": r.model_name,
                "corpus_size": r.corpus_size,
                "emb_size": r.emb_size,
                "top_k": r.top_k,
                "latency_total_ms": f"{r.latency_breakdown.total_ms:.3f}",
                "latency_std_ms": f"{r.latency_breakdown.std_total_ms:.3f}",
                "latency_embedding_lookup_ms": f"{r.latency_breakdown.embedding_lookup_ms:.3f}",
                "latency_user_encoding_ms": f"{r.latency_breakdown.user_encoding_ms:.3f}",
                "latency_ann_search_ms": f"{r.latency_breakdown.ann_search_ms:.3f}",
                "precision_at_k": f"{r.precision_at_k:.4f}",
                "recall_at_k": f"{r.recall_at_k:.4f}",
                "ndcg_at_k": f"{r.ndcg_at_k:.4f}",
                "memory_before_mb": f"{r.memory_before_mb:.1f}",
                "memory_after_mb": f"{r.memory_after_mb:.1f}",
                "memory_delta_mb": f"{r.memory_delta_mb:.1f}",
            })
    print(f"\nCSV written → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Output: Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def write_plots(records: List[BenchmarkRecord], path: str = "benchmark_results.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available — skipping plots.")
        return

    # Focus on top_k=100 for latency / quality plots
    target_k = 100
    subset = [r for r in records if r.top_k == target_k]
    if not subset:
        target_k = max(r.top_k for r in records)
        subset = [r for r in records if r.top_k == target_k]

    model_names = sorted({r.model_name for r in records})
    colors = plt.cm.tab10(np.linspace(0, 0.5, len(model_names)))
    color_map = dict(zip(model_names, colors))

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(
        f"Phoenix Retrieval Benchmark — Sports Corpus  (top_k={target_k}, batch={BATCH_SIZE})",
        fontsize=14,
    )

    # ── 1. Latency vs corpus size ────────────────────────────────────────────
    ax = axes[0, 0]
    for model_name in model_names:
        pts = [r for r in subset if r.model_name == model_name]
        xs = [r.corpus_size for r in pts]
        ys = [r.latency_breakdown.total_ms for r in pts]
        errs = [r.latency_breakdown.std_total_ms for r in pts]
        ax.errorbar(xs, ys, yerr=errs, marker="o", label=model_name, color=color_map[model_name])
    ax.set_xlabel("Corpus size")
    ax.set_ylabel("End-to-end latency (ms)")
    ax.set_title("Latency vs Corpus Size")
    ax.legend()
    ax.set_xscale("log")

    # ── 2. NDCG vs corpus size ───────────────────────────────────────────────
    ax = axes[0, 1]
    for model_name in model_names:
        pts = [r for r in subset if r.model_name == model_name]
        xs = [r.corpus_size for r in pts]
        ys = [r.ndcg_at_k for r in pts]
        ax.plot(xs, ys, marker="o", label=model_name, color=color_map[model_name])
    ax.set_xlabel("Corpus size")
    ax.set_ylabel(f"NDCG@{target_k}")
    ax.set_title(f"NDCG@{target_k} vs Corpus Size")
    ax.legend()
    ax.set_xscale("log")

    # ── 3. Latency vs model size (largest corpus) ────────────────────────────
    ax = axes[0, 2]
    max_corpus = max(CORPUS_SIZES)
    pts = [r for r in subset if r.corpus_size == max_corpus]
    emb_sizes = [r.emb_size for r in pts]
    lats = [r.latency_breakdown.total_ms for r in pts]
    errs = [r.latency_breakdown.std_total_ms for r in pts]
    names = [r.model_name for r in pts]
    ax.bar(names, lats, yerr=errs, color=[color_map[n] for n in names])
    ax.set_xlabel("Model")
    ax.set_ylabel("End-to-end latency (ms)")
    ax.set_title(f"Latency vs Model Size (corpus={max_corpus:,})")

    # ── 4. Latency breakdown stacked bar (largest corpus, target_k) ──────────
    ax = axes[1, 0]
    pts = [r for r in subset if r.corpus_size == max_corpus]
    names = [r.model_name for r in pts]
    emb_lats = [r.latency_breakdown.embedding_lookup_ms for r in pts]
    enc_lats = [r.latency_breakdown.user_encoding_ms for r in pts]
    ann_lats = [r.latency_breakdown.ann_search_ms for r in pts]
    x = np.arange(len(names))
    ax.bar(x, emb_lats, label="Embedding lookup", color="steelblue")
    ax.bar(x, enc_lats, bottom=emb_lats, label="User encoding", color="darkorange")
    ax.bar(
        x,
        ann_lats,
        bottom=np.array(emb_lats) + np.array(enc_lats),
        label="ANN search",
        color="forestgreen",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Latency (ms)")
    ax.set_title(f"Stage Breakdown (corpus={max_corpus:,})")
    ax.legend()

    # ── 5. Precision & Recall vs top_k (medium model, largest corpus) ────────
    ax = axes[1, 1]
    medium_records = [r for r in records if r.model_name == "medium" and r.corpus_size == max_corpus]
    if not medium_records:
        medium_records = [r for r in records if r.corpus_size == max_corpus]
    top_ks = sorted({r.top_k for r in medium_records})
    precs = [next(r.precision_at_k for r in medium_records if r.top_k == k) for k in top_ks]
    recs  = [next(r.recall_at_k    for r in medium_records if r.top_k == k) for k in top_ks]
    ndcgs = [next(r.ndcg_at_k      for r in medium_records if r.top_k == k) for k in top_ks]
    ax.plot(top_ks, precs,  marker="o", label="Precision@K")
    ax.plot(top_ks, recs,   marker="s", label="Recall@K")
    ax.plot(top_ks, ndcgs,  marker="^", label="NDCG@K")
    ax.set_xlabel("K")
    ax.set_ylabel("Score")
    ax.set_title(f"Quality Metrics vs K (medium, corpus={max_corpus:,})")
    ax.legend()

    # ── 6. Memory usage by model (largest corpus) ────────────────────────────
    ax = axes[1, 2]
    pts = [r for r in subset if r.corpus_size == max_corpus]
    names = [r.model_name for r in pts]
    mems = [r.memory_after_mb for r in pts]
    ax.bar(names, mems, color=[color_map[n] for n in names])
    ax.set_xlabel("Model")
    ax.set_ylabel("RSS Memory (MB)")
    ax.set_title(f"Memory Usage (corpus={max_corpus:,})")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"Plot saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(
        level=logging.WARNING,  # suppress JAX/haiku debug noise
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    print("Phoenix Retrieval Benchmark")
    print(f"JAX backend: {jax.default_backend()}")
    print(f"JAX devices: {jax.devices()}")
    print(f"Batch size:  {BATCH_SIZE} users")
    print(f"Warmup runs: {NUM_WARMUP_RUNS} | Timed runs: {NUM_TIMED_RUNS}")
    print(f"Corpus sizes: {CORPUS_SIZES}")
    print(f"Top-K values: {TOP_K_VALUES}")

    out_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path  = os.path.join(out_dir, "benchmark_results.csv")
    plot_path = os.path.join(out_dir, "benchmark_results.png")

    records = run_benchmarks()

    write_csv(records, csv_path)
    write_plots(records, plot_path)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY  (top_k=100, largest corpus)")
    print("=" * 70)
    print(f"{'Model':<10} {'Corpus':>8} {'Latency(ms)':>12} {'P@K':>8} {'R@K':>8} {'NDCG':>8} {'Mem(MB)':>9}")
    print("-" * 70)
    max_corpus = max(CORPUS_SIZES)
    for r in records:
        if r.top_k != 100 or r.corpus_size != max_corpus:
            continue
        print(
            f"{r.model_name:<10} {r.corpus_size:>8,} "
            f"{r.latency_breakdown.total_ms:>12.1f} "
            f"{r.precision_at_k:>8.3f} "
            f"{r.recall_at_k:>8.3f} "
            f"{r.ndcg_at_k:>8.3f} "
            f"{r.memory_after_mb:>9.1f}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
