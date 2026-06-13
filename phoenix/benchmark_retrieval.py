"""
phoenix/benchmark_retrieval.py
==============================
Benchmark retrieval speed and quality for the Phoenix two-tower retrieval model.

Measures:
  1. End-to-end retrieval latency  (init model, build corpus, encode user, ANN
                                    search, return top-K)
  2. Per-stage latency breakdown    (model_init, corpus_load, user_encoding,
                                    ann_search)
  3. Retrieval quality on held-out engagement labels, if available
     (Precision@K, NDCG@K, Recall@K).  When no labels file is found a
     synthetic 5 % positive-rate label set is generated so the metrics
     columns are always populated.
  4. Memory usage (RSS MiB before/after each stage)
  5. Speed-vs-quality sweep across model embedding sizes and corpus sizes

Outputs written to --output-dir (default: phoenix/benchmark_results/):
  latency_breakdown.csv          — per-stage timing rows
  quality_metrics.csv            — P@K / NDCG@K / Recall@K
  sweep_results.csv              — model-size / corpus-size sweep
  benchmark_retrieval_report.png — visualisation (latency + quality)

Usage (run from the repo root):
    cd <repo-root>
    python phoenix/benchmark_retrieval.py [--corpus phoenix/artifacts/sports_corpus.npz]
                                           [--labels phoenix/artifacts/sports_labels.npz]
                                           [--top-k 10]
                                           [--runs 5]

Note: The phoenix package uses bare module imports (e.g. ``from grok import …``),
so all internal imports inside this file are done with sys.path adjusted to the
phoenix/ directory at runtime.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Lazy optional imports
# ---------------------------------------------------------------------------


def _import_jax():
    try:
        import jax
        return jax
    except ImportError as e:
        raise SystemExit("JAX is required: pip install jax jaxlib dm-haiku") from e


def _import_psutil():
    try:
        import psutil
        return psutil
    except ImportError:
        return None


def _import_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Phoenix package imports — resolved relative to the phoenix/ directory
# ---------------------------------------------------------------------------

def _phoenix_dir() -> str:
    """Absolute path to the phoenix/ package directory."""
    return str(Path(__file__).parent.resolve())


def _import_phoenix():
    """
    Import phoenix internals.  The phoenix package uses bare module imports
    (not ``phoenix.grok``) so we temporarily prepend the phoenix/ directory.
    """
    pdir = _phoenix_dir()
    inserted = False
    if pdir not in sys.path:
        sys.path.insert(0, pdir)
        inserted = True
    try:
        from runners import (  # type: ignore[import]
            RecsysRetrievalInferenceRunner,
            RetrievalModelRunner,
            create_example_batch,
            create_example_corpus,
            ACTIONS,
        )
        from recsys_retrieval_model import PhoenixRetrievalModelConfig  # type: ignore[import]
        from recsys_model import HashConfig  # type: ignore[import]
        from grok import TransformerConfig  # type: ignore[import]
        return (
            RecsysRetrievalInferenceRunner,
            RetrievalModelRunner,
            create_example_batch,
            create_example_corpus,
            ACTIONS,
            PhoenixRetrievalModelConfig,
            HashConfig,
            TransformerConfig,
        )
    except ImportError as e:
        raise SystemExit(
            f"Could not import phoenix internals ({e}).  "
            "Run from the repository root: python phoenix/benchmark_retrieval.py"
        ) from e
    finally:
        if inserted:
            sys.path.remove(pdir)


# ---------------------------------------------------------------------------
# Memory helpers
# ---------------------------------------------------------------------------

def _rss_mb() -> float:
    """Current process RSS in MiB."""
    psutil = _import_psutil()
    if psutil is not None:
        return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


# ---------------------------------------------------------------------------
# Retrieval quality metrics
# ---------------------------------------------------------------------------

def _dcg(relevances: np.ndarray) -> float:
    if len(relevances) == 0:
        return 0.0
    gains = relevances / np.log2(np.arange(2, len(relevances) + 2))
    return float(gains.sum())


def precision_at_k(retrieved: np.ndarray, relevant_set: set, k: int) -> float:
    top = retrieved[:k]
    hits = sum(1 for idx in top if int(idx) in relevant_set)
    return hits / k


def recall_at_k(retrieved: np.ndarray, relevant_set: set, k: int) -> float:
    if len(relevant_set) == 0:
        return float("nan")
    top = retrieved[:k]
    hits = sum(1 for idx in top if int(idx) in relevant_set)
    return hits / len(relevant_set)


def ndcg_at_k(retrieved: np.ndarray, labels: np.ndarray, k: int) -> float:
    top = retrieved[:k]
    rel = labels[top.astype(int)]
    dcg = _dcg(rel)
    ideal_rel = np.sort(labels)[::-1][:k]
    idcg = _dcg(ideal_rel)
    return dcg / idcg if idcg > 0 else float("nan")


# ---------------------------------------------------------------------------
# Core benchmark data classes
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkConfig:
    emb_size: int = 128
    key_size: int = 64
    num_q_heads: int = 2
    num_kv_heads: int = 2
    num_layers: int = 2
    widening_factor: float = 2.0
    history_seq_len: int = 32
    candidate_seq_len: int = 8
    corpus_size: int = 1000
    batch_size: int = 1
    top_k: int = 10
    num_runs: int = 5
    corpus_path: Optional[str] = None
    labels_path: Optional[str] = None
    output_dir: str = "phoenix/benchmark_results"


@dataclass
class StageResult:
    name: str
    latency_ms: float
    mem_before_mb: float
    mem_after_mb: float
    mem_delta_mb: float = field(init=False)

    def __post_init__(self):
        self.mem_delta_mb = self.mem_after_mb - self.mem_before_mb


@dataclass
class RunResult:
    label: str
    emb_size: int
    corpus_size: int
    top_k: int
    stages: list
    end_to_end_ms: float
    precision_at_k: Optional[float] = None
    recall_at_k: Optional[float] = None
    ndcg_at_k: Optional[float] = None
    top_k_indices: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# Single benchmark run
# ---------------------------------------------------------------------------

def run_single_benchmark(cfg: BenchmarkConfig, label: str = "") -> RunResult:
    jax = _import_jax()
    (
        RecsysRetrievalInferenceRunner,
        RetrievalModelRunner,
        create_example_batch,
        create_example_corpus,
        ACTIONS,
        PhoenixRetrievalModelConfig,
        HashConfig,
        TransformerConfig,
    ) = _import_phoenix()

    stages: list[StageResult] = []

    # -----------------------------------------------------------------------
    # Stage 0: Model initialisation
    # -----------------------------------------------------------------------
    mem0 = _rss_mb()
    t0 = time.perf_counter()

    hash_config = HashConfig(
        num_user_hashes=2,
        num_item_hashes=2,
        num_author_hashes=2,
    )
    retrieval_cfg = PhoenixRetrievalModelConfig(
        emb_size=cfg.emb_size,
        history_seq_len=cfg.history_seq_len,
        candidate_seq_len=cfg.candidate_seq_len,
        hash_config=hash_config,
        product_surface_vocab_size=16,
        model=TransformerConfig(
            emb_size=cfg.emb_size,
            key_size=cfg.key_size,
            num_q_heads=cfg.num_q_heads,
            num_kv_heads=cfg.num_kv_heads,
            num_layers=cfg.num_layers,
            widening_factor=cfg.widening_factor,
            attn_output_multiplier=0.125,
        ),
    )
    inference_runner = RecsysRetrievalInferenceRunner(
        runner=RetrievalModelRunner(
            model=retrieval_cfg,
            bs_per_device=0.125,
        ),
        name="benchmark_runner",
    )
    inference_runner.initialize()

    t1 = time.perf_counter()
    mem1 = _rss_mb()
    stages.append(StageResult("model_init", (t1 - t0) * 1000, mem0, mem1))

    # -----------------------------------------------------------------------
    # Stage 1: Build batch (user context)
    # -----------------------------------------------------------------------
    batch, embeddings = create_example_batch(
        batch_size=cfg.batch_size,
        emb_size=cfg.emb_size,
        history_len=cfg.history_seq_len,
        num_candidates=cfg.candidate_seq_len,
        num_actions=len(ACTIONS),
        num_user_hashes=hash_config.num_user_hashes,
        num_item_hashes=hash_config.num_item_hashes,
        num_author_hashes=hash_config.num_author_hashes,
        product_surface_vocab_size=16,
    )

    # -----------------------------------------------------------------------
    # Stage 2: Load / build corpus
    # -----------------------------------------------------------------------
    mem_pre_corpus = _rss_mb()
    t_corp0 = time.perf_counter()

    if cfg.corpus_path and Path(cfg.corpus_path).exists():
        data = np.load(cfg.corpus_path)
        key = "corpus_repr" if "corpus_repr" in data else list(data.keys())[0]
        corpus_repr_np = data[key].astype(np.float32)
        actual_corpus_size = corpus_repr_np.shape[0]
        # Derive emb_size from loaded corpus; post-IDs are sequential ints
        import jax.numpy as jnp  # type: ignore[import]
        corpus_embeddings = jnp.array(corpus_repr_np)
        corpus_post_ids = jnp.arange(actual_corpus_size, dtype=jnp.int32)
    else:
        corpus_embeddings, corpus_post_ids = create_example_corpus(
            corpus_size=cfg.corpus_size,
            emb_size=cfg.emb_size,
        )
        actual_corpus_size = cfg.corpus_size

    t_corp1 = time.perf_counter()
    mem_post_corpus = _rss_mb()
    stages.append(StageResult(
        "corpus_load", (t_corp1 - t_corp0) * 1000, mem_pre_corpus, mem_post_corpus
    ))

    inference_runner.set_corpus(corpus_embeddings, corpus_post_ids)

    # -----------------------------------------------------------------------
    # Stage 3: User encoding (warm-up then timed)
    # -----------------------------------------------------------------------
    _u = inference_runner.encode_user(batch, embeddings)
    jax.block_until_ready(_u)

    mem_pre_enc = _rss_mb()
    t_enc0 = time.perf_counter()
    user_repr = inference_runner.encode_user(batch, embeddings)
    jax.block_until_ready(user_repr)
    t_enc1 = time.perf_counter()
    mem_post_enc = _rss_mb()
    stages.append(StageResult(
        "user_encoding", (t_enc1 - t_enc0) * 1000, mem_pre_enc, mem_post_enc
    ))

    # -----------------------------------------------------------------------
    # Stage 4: ANN search (warm-up then timed)
    # -----------------------------------------------------------------------
    _r = inference_runner.retrieve(batch, embeddings, top_k=cfg.top_k)
    jax.block_until_ready(_r.top_k_indices)

    mem_pre_ret = _rss_mb()
    t_ret0 = time.perf_counter()
    retrieval_out = inference_runner.retrieve(batch, embeddings, top_k=cfg.top_k)
    jax.block_until_ready(retrieval_out.top_k_indices)
    t_ret1 = time.perf_counter()
    mem_post_ret = _rss_mb()
    stages.append(StageResult(
        "ann_search", (t_ret1 - t_ret0) * 1000, mem_pre_ret, mem_post_ret
    ))

    top_k_indices = np.array(retrieval_out.top_k_indices[0])

    # -----------------------------------------------------------------------
    # End-to-end latency: encode + retrieve (post-JIT, no model init)
    # -----------------------------------------------------------------------
    t_e2e0 = time.perf_counter()
    _u2 = inference_runner.encode_user(batch, embeddings)
    jax.block_until_ready(_u2)
    _r2 = inference_runner.retrieve(batch, embeddings, top_k=cfg.top_k)
    jax.block_until_ready(_r2.top_k_indices)
    t_e2e1 = time.perf_counter()
    end_to_end_ms = (t_e2e1 - t_e2e0) * 1000

    # -----------------------------------------------------------------------
    # Quality metrics
    # -----------------------------------------------------------------------
    prec_k = rec_k = ndcg_k = None

    if cfg.labels_path and Path(cfg.labels_path).exists():
        ldata = np.load(cfg.labels_path)
        lkey = "labels" if "labels" in ldata else list(ldata.keys())[0]
        labels = ldata[lkey].astype(np.float32)
    else:
        rng = np.random.default_rng(42)
        labels = (rng.random(actual_corpus_size) < 0.05).astype(np.float32)

    # Align labels length to corpus
    if len(labels) > actual_corpus_size:
        labels = labels[:actual_corpus_size]
    elif len(labels) < actual_corpus_size:
        labels = np.concatenate([labels, np.zeros(actual_corpus_size - len(labels), dtype=np.float32)])

    relevant_set = set(np.where(labels > 0)[0].tolist())
    if relevant_set:
        prec_k = precision_at_k(top_k_indices, relevant_set, cfg.top_k)
        rec_k = recall_at_k(top_k_indices, relevant_set, cfg.top_k)
        ndcg_k = ndcg_at_k(top_k_indices, labels, cfg.top_k)
    else:
        warnings.warn("No positive labels — quality metrics are N/A.")

    return RunResult(
        label=label or f"emb{cfg.emb_size}_corp{actual_corpus_size}",
        emb_size=cfg.emb_size,
        corpus_size=actual_corpus_size,
        top_k=cfg.top_k,
        stages=stages,
        end_to_end_ms=end_to_end_ms,
        precision_at_k=prec_k,
        recall_at_k=rec_k,
        ndcg_at_k=ndcg_k,
        top_k_indices=top_k_indices,
    )


def run_repeated(cfg: BenchmarkConfig, label: str = "") -> RunResult:
    """Run N times, return the median-latency result."""
    results = []
    for i in range(cfg.num_runs):
        r = run_single_benchmark(cfg, label=f"{label}_run{i}")
        results.append(r)
    results.sort(key=lambda r: r.end_to_end_ms)
    median = results[len(results) // 2]
    median.label = label or median.label
    return median


# ---------------------------------------------------------------------------
# Sweep: vary emb_size and corpus_size
# ---------------------------------------------------------------------------

EMB_SWEEP = [32, 64, 128, 256]
CORPUS_SWEEP = [1_000, 5_000, 10_000, 50_000]


def run_sweep(base_cfg: BenchmarkConfig) -> list:
    results = []

    print("\n=== Speed-vs-Quality Sweep (embedding size) ===")
    for emb in EMB_SWEEP:
        # Keep num_q_heads divisible into emb_size and key_size sensible
        num_heads = max(1, emb // 16)
        key_size = max(8, emb // num_heads)
        cfg = BenchmarkConfig(
            emb_size=emb,
            key_size=key_size,
            num_q_heads=num_heads,
            num_kv_heads=num_heads,
            num_layers=base_cfg.num_layers,
            widening_factor=base_cfg.widening_factor,
            history_seq_len=base_cfg.history_seq_len,
            candidate_seq_len=base_cfg.candidate_seq_len,
            corpus_size=base_cfg.corpus_size,
            batch_size=base_cfg.batch_size,
            top_k=base_cfg.top_k,
            num_runs=max(2, base_cfg.num_runs // 2),
            corpus_path=base_cfg.corpus_path,
            labels_path=base_cfg.labels_path,
        )
        print(f"  emb_size={emb:>4} ...", end=" ", flush=True)
        r = run_repeated(cfg, label=f"emb{emb}")
        print(f"{r.end_to_end_ms:.1f} ms e2e")
        results.append(r)

    print("\n=== Speed-vs-Quality Sweep (corpus size) ===")
    for cs in CORPUS_SWEEP:
        cfg = BenchmarkConfig(
            emb_size=base_cfg.emb_size,
            key_size=base_cfg.key_size,
            num_q_heads=base_cfg.num_q_heads,
            num_kv_heads=base_cfg.num_kv_heads,
            num_layers=base_cfg.num_layers,
            widening_factor=base_cfg.widening_factor,
            history_seq_len=base_cfg.history_seq_len,
            candidate_seq_len=base_cfg.candidate_seq_len,
            corpus_size=cs,
            batch_size=base_cfg.batch_size,
            top_k=base_cfg.top_k,
            num_runs=max(2, base_cfg.num_runs // 2),
            # Use real corpus only when size matches; otherwise synthetic
            corpus_path=base_cfg.corpus_path if cs == base_cfg.corpus_size else None,
            labels_path=base_cfg.labels_path if cs == base_cfg.corpus_size else None,
        )
        print(f"  corpus_size={cs:>7,} ...", end=" ", flush=True)
        r = run_repeated(cfg, label=f"corp{cs}")
        print(f"{r.end_to_end_ms:.1f} ms e2e")
        results.append(r)

    return results


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and (v != v)):
        return "N/A"
    return f"{v:.4f}"


def save_latency_csv(results: list, path: str) -> None:
    rows = []
    for r in results:
        for s in r.stages:
            rows.append({
                "label": r.label,
                "emb_size": r.emb_size,
                "corpus_size": r.corpus_size,
                "top_k": r.top_k,
                "stage": s.name,
                "latency_ms": f"{s.latency_ms:.3f}",
                "mem_before_mb": f"{s.mem_before_mb:.1f}",
                "mem_after_mb": f"{s.mem_after_mb:.1f}",
                "mem_delta_mb": f"{s.mem_delta_mb:.1f}",
            })
        rows.append({
            "label": r.label,
            "emb_size": r.emb_size,
            "corpus_size": r.corpus_size,
            "top_k": r.top_k,
            "stage": "end_to_end",
            "latency_ms": f"{r.end_to_end_ms:.3f}",
            "mem_before_mb": "",
            "mem_after_mb": "",
            "mem_delta_mb": "",
        })
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  Saved: {path}")


def save_quality_csv(results: list, path: str) -> None:
    rows = [
        {
            "label": r.label,
            "emb_size": r.emb_size,
            "corpus_size": r.corpus_size,
            "top_k": r.top_k,
            "precision_at_k": _fmt(r.precision_at_k),
            "recall_at_k": _fmt(r.recall_at_k),
            "ndcg_at_k": _fmt(r.ndcg_at_k),
            "end_to_end_ms": f"{r.end_to_end_ms:.3f}",
        }
        for r in results
    ]
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  Saved: {path}")


def save_sweep_csv(sweep_results: list, path: str) -> None:
    rows = []
    for r in sweep_results:
        rows.append({
            "label": r.label,
            "emb_size": r.emb_size,
            "corpus_size": r.corpus_size,
            "top_k": r.top_k,
            "end_to_end_ms": f"{r.end_to_end_ms:.3f}",
            "user_encoding_ms": _fmt(next(
                (s.latency_ms for s in r.stages if s.name == "user_encoding"), None
            )),
            "ann_search_ms": _fmt(next(
                (s.latency_ms for s in r.stages if s.name == "ann_search"), None
            )),
            "precision_at_k": _fmt(r.precision_at_k),
            "recall_at_k": _fmt(r.recall_at_k),
            "ndcg_at_k": _fmt(r.ndcg_at_k),
        })
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def visualise(
    main_result: RunResult,
    sweep_results: list,
    output_path: str,
) -> None:
    plt = _import_matplotlib()
    if plt is None:
        print("  matplotlib not available — skipping visualisation.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Phoenix Retrieval Benchmark", fontsize=14, fontweight="bold")

    # (A) Stage latency breakdown
    ax = axes[0, 0]
    names = [s.name for s in main_result.stages]
    latencies = [s.latency_ms for s in main_result.stages]
    bars = ax.barh(names, latencies, color="#1DA1F2")
    ax.set_xlabel("Latency (ms)")
    ax.set_title(f"Stage Latency Breakdown\n({main_result.label})")
    max_lat = max(latencies) if latencies else 1
    for bar, val in zip(bars, latencies):
        ax.text(
            bar.get_width() + max_lat * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f} ms",
            va="center", fontsize=8,
        )

    # (B) Memory delta per stage
    ax = axes[0, 1]
    deltas = [s.mem_delta_mb for s in main_result.stages]
    colors = ["#E0245E" if d > 0 else "#17BF63" for d in deltas]
    ax.barh(names, deltas, color=colors)
    ax.set_xlabel("Memory delta (MiB)")
    ax.set_title("Memory Usage per Stage")
    ax.axvline(0, color="black", linewidth=0.8)

    # (C) Embedding size sweep
    emb_sweep = [r for r in sweep_results if r.label.startswith("emb")]
    ax = axes[1, 0]
    if emb_sweep:
        xs = [r.emb_size for r in emb_sweep]
        ys_e2e = [r.end_to_end_ms for r in emb_sweep]
        ys_enc = [
            next((s.latency_ms for s in r.stages if s.name == "user_encoding"), 0)
            for r in emb_sweep
        ]
        ys_ann = [
            next((s.latency_ms for s in r.stages if s.name == "ann_search"), 0)
            for r in emb_sweep
        ]
        ax.plot(xs, ys_e2e, "o-", label="end-to-end", color="#1DA1F2")
        ax.plot(xs, ys_enc, "s--", label="user_encoding", color="#FFAD1F")
        ax.plot(xs, ys_ann, "^--", label="ann_search", color="#794BC4")
        ax.set_xlabel("Embedding size")
        ax.set_ylabel("Latency (ms)")
        ax.set_title("Speed vs Embedding Size")
        ax.legend(fontsize=8)

        ndcgs = [r.ndcg_at_k for r in emb_sweep]
        if all(v is not None and not (isinstance(v, float) and v != v) for v in ndcgs):
            ax2 = ax.twinx()
            ax2.plot(xs, ndcgs, "D:", color="#E0245E", label="NDCG@K")
            ax2.set_ylabel("NDCG@K", color="#E0245E")
            ax2.tick_params(axis="y", labelcolor="#E0245E")
            ax2.legend(loc="lower right", fontsize=8)

    # (D) Corpus size sweep
    corp_sweep = [r for r in sweep_results if r.label.startswith("corp")]
    ax = axes[1, 1]
    if corp_sweep:
        xs = [r.corpus_size for r in corp_sweep]
        ys = [r.end_to_end_ms for r in corp_sweep]
        ax.plot(xs, ys, "o-", color="#1DA1F2")
        ax.set_xlabel("Corpus size")
        ax.set_ylabel("Latency (ms)")
        ax.set_title("Retrieval Latency vs Corpus Size")
        ax.set_xscale("log")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Phoenix retrieval speed and quality."
    )
    parser.add_argument(
        "--corpus",
        default="phoenix/artifacts/sports_corpus.npz",
        help="Path to corpus .npz (default: phoenix/artifacts/sports_corpus.npz)",
    )
    parser.add_argument(
        "--labels",
        default="phoenix/artifacts/sports_labels.npz",
        help="Path to engagement labels .npz for quality metrics",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--runs", type=int, default=5,
                        help="Repeated runs per config (median reported)")
    parser.add_argument(
        "--output-dir",
        default="phoenix/benchmark_results",
        help="Directory for CSV/PNG output",
    )
    parser.add_argument(
        "--emb-size", type=int, default=128,
        help="Embedding dimension for main benchmark run",
    )
    parser.add_argument(
        "--corpus-size", type=int, default=1000,
        help="Synthetic corpus size when --corpus file is not found",
    )
    parser.add_argument(
        "--no-sweep", action="store_true",
        help="Skip emb-size/corpus-size sweep (faster)",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_path = args.corpus if Path(args.corpus).exists() else None
    labels_path = args.labels if Path(args.labels).exists() else None

    if corpus_path:
        print(f"Using real corpus: {corpus_path}")
        data = np.load(corpus_path)
        key = "corpus_repr" if "corpus_repr" in data else list(data.keys())[0]
        real_corpus_size = int(data[key].shape[0])
        real_emb_size = int(data[key].shape[1])
        print(f"  Corpus shape: {data[key].shape}")
    else:
        print(
            f"Corpus not found at '{args.corpus}' — using synthetic "
            f"(corpus_size={args.corpus_size}, emb_size={args.emb_size})"
        )
        real_corpus_size = args.corpus_size
        real_emb_size = args.emb_size

    if labels_path:
        print(f"Using real labels: {labels_path}")
    else:
        print("Labels not found — synthetic 5 % positive-rate labels will be used.")

    num_heads = max(1, real_emb_size // 16)
    key_size = max(8, real_emb_size // num_heads)

    base_cfg = BenchmarkConfig(
        emb_size=real_emb_size,
        key_size=key_size,
        num_q_heads=num_heads,
        num_kv_heads=num_heads,
        num_layers=2,
        widening_factor=2.0,
        history_seq_len=32,
        candidate_seq_len=8,
        corpus_size=real_corpus_size,
        batch_size=1,
        top_k=args.top_k,
        num_runs=args.runs,
        corpus_path=corpus_path,
        labels_path=labels_path,
        output_dir=args.output_dir,
    )

    print(f"\n=== Main Benchmark (emb={real_emb_size}, corpus={real_corpus_size:,}) ===")
    main_result = run_repeated(base_cfg, label="main")

    print("\n--- Stage Latencies ---")
    for s in main_result.stages:
        print(
            f"  {s.name:<22} {s.latency_ms:>10.2f} ms   "
            f"mem Δ {s.mem_delta_mb:+.1f} MiB"
        )
    print(f"  {'end_to_end':<22} {main_result.end_to_end_ms:>10.2f} ms")

    print("\n--- Retrieval Quality ---")
    print(f"  Precision@{args.top_k}  = {_fmt(main_result.precision_at_k)}")
    print(f"  Recall@{args.top_k}     = {_fmt(main_result.recall_at_k)}")
    print(f"  NDCG@{args.top_k}       = {_fmt(main_result.ndcg_at_k)}")

    sweep_results: list = []
    if not args.no_sweep:
        sweep_results = run_sweep(base_cfg)

    print("\n=== Saving Results ===")
    all_results = [main_result] + sweep_results

    save_latency_csv(all_results, str(out_dir / "latency_breakdown.csv"))
    save_quality_csv(all_results, str(out_dir / "quality_metrics.csv"))
    if sweep_results:
        save_sweep_csv(sweep_results, str(out_dir / "sweep_results.csv"))

    visualise(
        main_result,
        sweep_results,
        str(out_dir / "benchmark_retrieval_report.png"),
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
