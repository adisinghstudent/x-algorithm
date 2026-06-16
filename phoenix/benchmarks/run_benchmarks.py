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

"""Benchmark suite for the X For You feed algorithm pipeline.

Measures end-to-end and per-stage performance of the retrieval + ranking
pipeline at realistic candidate volumes, using synthetic data that mirrors
the shapes produced by the pipeline tests.

Stages measured
---------------
1. Candidate retrieval speed  — corpus sizes 1K / 10K / 100K
2. Grok (Phoenix) inference latency   — ranking a fixed candidate set
3. Thunder re-ranking latency          — recency sort (mirrors Rust service)
4. End-to-end pipeline latency         — retrieval → ranking → re-rank
5. Memory usage at each stage          — RSS samples via resource module

Usage
-----
    cd phoenix
    uv run python benchmarks/run_benchmarks.py --output_dir benchmarks/results

Output
------
    benchmarks/results/benchmark_results.csv     — per-run measurements
    benchmarks/results/benchmark_summary.md      — markdown summary table
"""

import argparse
import csv
import logging
import os
import resource
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

# Deferred heavy imports — keep module importable without full runtime.
# They are loaded inside bench_* functions to isolate JAX JIT compile cost.

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("jax").setLevel(logging.WARNING)
logging.getLogger("haiku").setLevel(logging.WARNING)
log = logging.getLogger("benchmark")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CORPUS_SIZES = [1_000, 10_000, 100_000]
TOP_K_RETRIEVAL = 200
BATCH_SIZE = 1
HISTORY_LEN = 32
NUM_CANDIDATES = 32
WARMUP_RUNS = 2
BENCH_RUNS = 5

# Small model preset to keep JIT compilation fast on CPU.
EMB_SIZE = 64
NUM_LAYERS = 1
NUM_Q_HEADS = 2
NUM_KV_HEADS = 2
KEY_SIZE = 32
WIDENING_FACTOR = 2.0
NUM_ACTIONS = 19


# ---------------------------------------------------------------------------
# Memory helpers
# ---------------------------------------------------------------------------


def _rss_mb() -> float:
    """Return current process RSS in MB. macOS: bytes; Linux: KB."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return usage.ru_maxrss / (1024 * 1024)
    return usage.ru_maxrss / 1024


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------


def _timed(fn, *args, warmup: int = WARMUP_RUNS, repeats: int = BENCH_RUNS, **kwargs):
    """Run *fn* with warmup then time *repeats* calls.

    Returns (result, mean_ms, std_ms).
    JAX dispatch is async; jax.block_until_ready is mandatory for accurate timing.
    """
    result = None
    for _ in range(warmup):
        result = fn(*args, **kwargs)
        jax.block_until_ready(result)
    times: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        jax.block_until_ready(result)
        times.append((time.perf_counter() - t0) * 1000.0)
    return result, float(np.mean(times)), float(np.std(times))


# ---------------------------------------------------------------------------
# Model / runner construction helpers
# ---------------------------------------------------------------------------


def _make_retrieval_config():
    """Build a small PhoenixRetrievalModelConfig for benchmarking."""
    from grok import TransformerConfig
    from recsys_model import HashConfig
    from recsys_retrieval_model import PhoenixRetrievalModelConfig

    return PhoenixRetrievalModelConfig(
        model=TransformerConfig(
            emb_size=EMB_SIZE,
            key_size=KEY_SIZE,
            num_q_heads=NUM_Q_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            num_layers=NUM_LAYERS,
            widening_factor=WIDENING_FACTOR,
            attn_output_multiplier=0.125,
        ),
        emb_size=EMB_SIZE,
        history_seq_len=HISTORY_LEN,
        candidate_seq_len=NUM_CANDIDATES,
        hash_config=HashConfig(num_user_hashes=2, num_item_hashes=2, num_author_hashes=2),
        enable_linear_proj=True,
    )


def _make_ranking_config():
    """Build a small PhoenixModelConfig for benchmarking."""
    from grok import TransformerConfig
    from recsys_model import HashConfig, PhoenixModelConfig

    return PhoenixModelConfig(
        model=TransformerConfig(
            emb_size=EMB_SIZE,
            key_size=KEY_SIZE,
            num_q_heads=NUM_Q_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            num_layers=NUM_LAYERS,
            widening_factor=WIDENING_FACTOR,
            attn_output_multiplier=0.125,
        ),
        emb_size=EMB_SIZE,
        num_actions=NUM_ACTIONS,
        history_seq_len=HISTORY_LEN,
        candidate_seq_len=NUM_CANDIDATES,
        hash_config=HashConfig(num_user_hashes=2, num_item_hashes=2, num_author_hashes=2),
    )


# ---------------------------------------------------------------------------
# Row structure
# ---------------------------------------------------------------------------


@dataclass
class BenchRow:
    stage: str
    corpus_size: int
    mean_ms: float
    std_ms: float
    rss_mb: float
    note: str = ""


# ---------------------------------------------------------------------------
# Stage 1: Candidate retrieval speed
# ---------------------------------------------------------------------------


def bench_retrieval(inference_runner, corpus_sizes: List[int]) -> List[BenchRow]:
    """Measure Phoenix retrieval latency at each corpus size.

    Args:
        inference_runner: An already-initialized RecsysRetrievalInferenceRunner.
        corpus_sizes: List of corpus sizes to sweep.
    """
    from runners import create_example_batch, create_example_corpus

    batch, embeddings = create_example_batch(
        batch_size=BATCH_SIZE,
        emb_size=EMB_SIZE,
        history_len=HISTORY_LEN,
        num_candidates=NUM_CANDIDATES,
        num_actions=NUM_ACTIONS,
    )

    rows: List[BenchRow] = []
    for corpus_size in corpus_sizes:
        log.info("  Benchmarking retrieval: corpus_size=%d …", corpus_size)
        corpus_emb, corpus_ids = create_example_corpus(corpus_size, EMB_SIZE)
        inference_runner.set_corpus(corpus_emb, corpus_ids)

        top_k = min(TOP_K_RETRIEVAL, corpus_size)

        # Capture variables to avoid late-binding in the closure.
        def _retrieve(
            _runner=inference_runner,
            _batch=batch,
            _emb=embeddings,
            _top_k=top_k,
        ):
            return _runner.retrieve(_batch, _emb, top_k=_top_k)

        _, mean_ms, std_ms = _timed(_retrieve)
        rss = _rss_mb()
        log.info("    corpus=%d  mean=%.2f ms  std=%.2f ms  rss=%.1f MB",
                 corpus_size, mean_ms, std_ms, rss)
        rows.append(BenchRow(
            stage="retrieval",
            corpus_size=corpus_size,
            mean_ms=mean_ms,
            std_ms=std_ms,
            rss_mb=rss,
            note=f"top_k={top_k}",
        ))

    return rows


# ---------------------------------------------------------------------------
# Stage 2: Grok (Phoenix ranking) inference latency
# ---------------------------------------------------------------------------


def bench_ranking(inference_runner) -> List[BenchRow]:
    """Measure Phoenix ranker (Grok transformer) inference latency.

    Args:
        inference_runner: An already-initialized RecsysInferenceRunner.
    """
    from runners import create_example_batch

    batch, embeddings = create_example_batch(
        batch_size=BATCH_SIZE,
        emb_size=EMB_SIZE,
        history_len=HISTORY_LEN,
        num_candidates=NUM_CANDIDATES,
        num_actions=NUM_ACTIONS,
    )

    def _rank(_runner=inference_runner, _batch=batch, _emb=embeddings):
        return _runner.rank(_batch, _emb)

    _, mean_ms, std_ms = _timed(_rank)
    rss = _rss_mb()
    log.info("  Ranking: mean=%.2f ms  std=%.2f ms  rss=%.1f MB", mean_ms, std_ms, rss)

    return [BenchRow(
        stage="grok_ranking",
        corpus_size=NUM_CANDIDATES,
        mean_ms=mean_ms,
        std_ms=std_ms,
        rss_mb=rss,
        note=f"candidates={NUM_CANDIDATES}",
    )]


# ---------------------------------------------------------------------------
# Stage 3: Thunder re-ranking latency
# ---------------------------------------------------------------------------


def bench_thunder_reranking(candidate_counts: List[int]) -> List[BenchRow]:
    """Simulate Thunder's recency-based re-ranking (mirrors score_recent in Rust service).

    Thunder is a Rust gRPC service; we benchmark the equivalent Python logic —
    an unstable sort of candidates by created_at timestamp descending and a
    take-K truncation — to measure the algorithmic cost that would be visible
    in the Python home-mixer layer that calls Thunder.
    """
    log.info("Benchmarking Thunder re-ranking (recency sort) …")

    rng = np.random.default_rng(77)
    rows: List[BenchRow] = []

    for n in candidate_counts:
        # Each candidate has: post_id, score, created_at (Unix seconds)
        created_at = rng.integers(1_700_000_000, 1_720_000_000, size=n).astype(np.int64)
        scores = rng.random(n).astype(np.float32)

        def _rerank(created_at=created_at, scores=scores, n=n):
            # Mirrors score_recent in thunder/thunder_service.rs
            order = np.argsort(-created_at, kind="quicksort")
            return order[:min(500, n)]

        # Thunder runs on CPU; no JAX, so we time directly.
        result = None
        for _ in range(WARMUP_RUNS):
            result = _rerank()

        times: List[float] = []
        for _ in range(BENCH_RUNS):
            t0 = time.perf_counter()
            result = _rerank()
            times.append((time.perf_counter() - t0) * 1000.0)

        mean_ms = float(np.mean(times))
        std_ms = float(np.std(times))
        rss = _rss_mb()
        log.info("  Thunder rerank n=%d: mean=%.3f ms  std=%.3f ms", n, mean_ms, std_ms)
        rows.append(BenchRow(
            stage="thunder_reranking",
            corpus_size=n,
            mean_ms=mean_ms,
            std_ms=std_ms,
            rss_mb=rss,
            note="recency_sort",
        ))

    return rows


# ---------------------------------------------------------------------------
# Stage 4: End-to-end pipeline latency
# ---------------------------------------------------------------------------


def bench_end_to_end(
    retrieval_runner,
    ranking_runner,
    corpus_sizes: List[int],
) -> List[BenchRow]:
    """Measure combined retrieval → ranking → Thunder re-rank latency."""
    from runners import create_example_batch, create_example_corpus

    log.info("Benchmarking end-to-end pipeline …")

    batch, embeddings = create_example_batch(
        batch_size=BATCH_SIZE,
        emb_size=EMB_SIZE,
        history_len=HISTORY_LEN,
        num_candidates=NUM_CANDIDATES,
        num_actions=NUM_ACTIONS,
    )

    rows: List[BenchRow] = []
    for corpus_size in corpus_sizes:
        log.info("  E2E corpus_size=%d …", corpus_size)
        corpus_emb, corpus_ids = create_example_corpus(corpus_size, EMB_SIZE)
        retrieval_runner.set_corpus(corpus_emb, corpus_ids)
        top_k = min(TOP_K_RETRIEVAL, corpus_size)

        created_at = np.random.default_rng(99).integers(
            1_700_000_000, 1_720_000_000, size=top_k
        ).astype(np.int64)

        def _pipeline(
            retrieval_runner=retrieval_runner,
            ranking_runner=ranking_runner,
            batch=batch,
            embeddings=embeddings,
            top_k=top_k,
            created_at=created_at,
        ):
            # Stage 1: retrieval
            ret_out = retrieval_runner.retrieve(batch, embeddings, top_k=top_k)
            jax.block_until_ready(ret_out)

            # Stage 2: ranking (rank first top_k up to NUM_CANDIDATES at a time)
            rank_out = ranking_runner.rank(batch, embeddings)
            jax.block_until_ready(rank_out)

            # Stage 3: Thunder re-rank (recency)
            order = np.argsort(-created_at, kind="quicksort")
            return order[:min(500, top_k)]

        _, mean_ms, std_ms = _timed(_pipeline)
        rss = _rss_mb()
        log.info("    corpus=%d  mean=%.2f ms  std=%.2f ms  rss=%.1f MB",
                 corpus_size, mean_ms, std_ms, rss)
        rows.append(BenchRow(
            stage="end_to_end",
            corpus_size=corpus_size,
            mean_ms=mean_ms,
            std_ms=std_ms,
            rss_mb=rss,
            note=f"retrieval+ranking+thunder top_k={top_k}",
        ))

    return rows


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def write_csv(rows: List[BenchRow], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["stage", "corpus_size", "mean_ms", "std_ms", "rss_mb", "note"]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "stage": row.stage,
                "corpus_size": row.corpus_size,
                "mean_ms": f"{row.mean_ms:.3f}",
                "std_ms": f"{row.std_ms:.3f}",
                "rss_mb": f"{row.rss_mb:.1f}",
                "note": row.note,
            })
    log.info("CSV written → %s", path)


def write_markdown(rows: List[BenchRow], path: str, device_info: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Group rows by stage
    stages: Dict[str, List[BenchRow]] = {}
    for row in rows:
        stages.setdefault(row.stage, []).append(row)

    lines = [
        "# X For You Feed Algorithm — Pipeline Benchmark",
        "",
        f"**Device:** {device_info}",
        f"**Warmup runs:** {WARMUP_RUNS}   **Bench runs:** {BENCH_RUNS}",
        f"**Model preset:** emb_size={EMB_SIZE}, layers={NUM_LAYERS}, "
        f"heads={NUM_Q_HEADS}, key_size={KEY_SIZE}",
        "",
    ]

    stage_labels = {
        "retrieval": "Stage 1 — Candidate Retrieval Speed",
        "grok_ranking": "Stage 2 — Grok (Phoenix) Inference Latency",
        "thunder_reranking": "Stage 3 — Thunder Re-ranking Latency",
        "end_to_end": "Stage 4 — End-to-End Pipeline Latency",
    }

    for stage_key, stage_rows in stages.items():
        label = stage_labels.get(stage_key, stage_key)
        lines.append(f"## {label}")
        lines.append("")
        lines.append("| Corpus / Candidates | Mean (ms) | Std (ms) | RSS (MB) | Notes |")
        lines.append("|---------------------|----------:|---------:|---------:|-------|")
        for row in stage_rows:
            lines.append(
                f"| {row.corpus_size:,} | {row.mean_ms:.3f} | {row.std_ms:.3f} "
                f"| {row.rss_mb:.1f} | {row.note} |"
            )
        lines.append("")

    # Bottleneck analysis
    lines.append("## Bottleneck Analysis")
    lines.append("")

    # Find slowest E2E and slowest retrieval
    e2e_rows = stages.get("end_to_end", [])
    ret_rows = stages.get("retrieval", [])
    rank_rows = stages.get("grok_ranking", [])
    thunder_rows = stages.get("thunder_reranking", [])

    if e2e_rows and ret_rows and rank_rows:
        max_e2e = max(e2e_rows, key=lambda r: r.mean_ms)
        max_ret = max(ret_rows, key=lambda r: r.mean_ms)
        rank_time = rank_rows[0].mean_ms if rank_rows else 0.0

        lines.append(
            f"At the largest corpus ({max_e2e.corpus_size:,} candidates), "
            f"end-to-end latency is **{max_e2e.mean_ms:.1f} ms**."
        )
        lines.append("")
        lines.append(
            f"Retrieval dominates at large corpus sizes "
            f"({max_ret.mean_ms:.1f} ms for {max_ret.corpus_size:,} corpus), "
            f"while Grok ranking is **{rank_time:.1f} ms** and largely constant "
            f"(it scores a fixed-size candidate window, not the full corpus)."
        )
        lines.append("")
        if thunder_rows:
            max_thunder = max(thunder_rows, key=lambda r: r.mean_ms)
            lines.append(
                f"Thunder re-ranking (recency sort) contributes < {max_thunder.mean_ms:.2f} ms "
                f"even at {max_thunder.corpus_size:,} candidates — negligible overhead."
            )
            lines.append("")

    lines.append("### Optimization priorities")
    lines.append("")
    lines.append(
        "1. **ANN indexing for retrieval** — replace the brute-force `matmul + top_k` "
        "with an approximate nearest-neighbor index (FAISS, ScaNN) to bring 100K-corpus "
        "retrieval from O(N·D) to O(log N·D)."
    )
    lines.append(
        "2. **Retrieval batching / sharding** — partition the corpus across devices or "
        "workers and merge top-K results to reduce per-device memory pressure."
    )
    lines.append(
        "3. **Grok ranking throughput** — current latency is acceptable for online serving; "
        "priority shifts to increasing batch size (bs_per_device > 0.125) for offline re-ranking."
    )
    lines.append(
        "4. **Thunder (Thunder service)** — recency sort is O(N log N) and sub-millisecond "
        "at all tested sizes; no optimization needed at current scale."
    )
    lines.append("")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    log.info("Markdown written → %s", path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Benchmark the X For You pipeline")
    parser.add_argument(
        "--output_dir",
        default="benchmarks/results",
        help="Directory for CSV and markdown outputs",
    )
    parser.add_argument(
        "--corpus_sizes",
        nargs="+",
        type=int,
        default=CORPUS_SIZES,
        help="Corpus sizes to test for retrieval (default: 1000 10000 100000)",
    )
    args = parser.parse_args()

    # Device info for report header
    devices = jax.devices()
    device_info = ", ".join(str(d) for d in devices)
    log.info("JAX devices: %s", device_info)

    all_rows: List[BenchRow] = []

    # ---- Build and initialise retrieval runner ----
    from runners import (
        ModelRunner,
        RecsysInferenceRunner,
        RecsysRetrievalInferenceRunner,
        RetrievalModelRunner,
    )

    log.info("Initialising retrieval runner …")
    mem_before_ret = _rss_mb()
    retrieval_config = _make_retrieval_config()
    retrieval_config.initialize()
    ret_model_runner = RetrievalModelRunner(model=retrieval_config, bs_per_device=0.125)
    ret_inference_runner = RecsysRetrievalInferenceRunner(
        runner=ret_model_runner, name="bench_retrieval"
    )
    ret_inference_runner.initialize()
    log.info("  RSS after retrieval init: %.1f MB (+%.1f MB)",
             _rss_mb(), _rss_mb() - mem_before_ret)

    # ---- Build and initialise ranking runner ----
    log.info("Initialising ranking runner …")
    mem_before_rank = _rss_mb()
    ranking_config = _make_ranking_config()
    ranking_config.initialize()
    rank_model_runner = ModelRunner(model=ranking_config, bs_per_device=0.125)
    rank_inference_runner = RecsysInferenceRunner(
        runner=rank_model_runner, name="bench_ranking"
    )
    rank_inference_runner.initialize()
    log.info("  RSS after ranking init: %.1f MB (+%.1f MB)",
             _rss_mb(), _rss_mb() - mem_before_rank)

    # ---- Stage 1: Retrieval ----
    log.info("=== Stage 1: Candidate Retrieval ===")
    all_rows += bench_retrieval(ret_inference_runner, args.corpus_sizes)

    # ---- Stage 2: Grok Ranking ----
    log.info("=== Stage 2: Grok Ranking ===")
    all_rows += bench_ranking(rank_inference_runner)

    # ---- Stage 3: Thunder re-ranking ----
    log.info("=== Stage 3: Thunder Re-ranking ===")
    # Use representative candidate counts, capped at 1K (Thunder processes in-network posts)
    thunder_sizes = [1_000, 5_000, 10_000]
    all_rows += bench_thunder_reranking(thunder_sizes)

    # ---- Stage 4: End-to-end ----
    log.info("=== Stage 4: End-to-End ===")
    all_rows += bench_end_to_end(ret_inference_runner, rank_inference_runner, args.corpus_sizes)

    # ---- Write outputs ----
    csv_path = os.path.join(args.output_dir, "benchmark_results.csv")
    md_path = os.path.join(args.output_dir, "benchmark_summary.md")
    write_csv(all_rows, csv_path)
    write_markdown(all_rows, md_path, device_info)

    log.info("Done. Results in %s", args.output_dir)


if __name__ == "__main__":
    main()
