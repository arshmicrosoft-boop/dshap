#!/usr/bin/env python3
"""
Generates a live Rust vs. Python Markdown benchmark table for README.md.

Benchmarks:
  1. Dataset ingestion + Merkle commitment (1M rows)
  2. Exact KNN-Shapley valuation (4,000 train × 400 val × 64d)

Run:
    python scripts/bench_vs_python.py
"""

import sys
from pathlib import Path

# Make the compiled PyO3 extension importable (built DLL renamed to .pyd)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hashlib
import statistics
import tempfile
import time

import dshap_python as dshap
import numpy as np

REPEATS = 3


def median_seconds(fn) -> float:
    """Run ``fn`` REPEATS times and return the median wall time."""
    timings = []
    for _ in range(REPEATS):
        started = time.perf_counter()
        fn()
        timings.append(time.perf_counter() - started)
    return statistics.median(timings)


def bench_ingestion(num_lines: int = 1_000_000) -> tuple[float, float, float]:
    """Benchmark pure Python vs Rust windowed streaming ingestion."""
    line = (
        b'{"id": 10492, "text": "Verifiable high-throughput data provenance '
        b'for AI training.", "label": 1}\n'
    )
    size_mb = (num_lines * len(line)) / (1024 * 1024)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl") as f:
        path = f.name
        for _ in range(num_lines):
            f.write(line)

    try:
        # 1. Pure Python SHA-256 / leaf hash baseline
        def python_ingest() -> None:
            with open(path, "rb") as f:
                [
                    hashlib.sha256(b"\x00" + row.rstrip(b"\r\n")).digest()
                    for row in f
                    if row.strip()
                ]

        py_time = median_seconds(python_ingest)

        # 2. Rust O(1) memory-bounded windowed streaming ingestion
        count = 0

        def rust_ingest() -> None:
            nonlocal count
            count = dshap.streaming_ingest_windowed(
                path, window_mb=64, solidity_compatible=False
            )

        rs_time = median_seconds(rust_ingest)
        assert count == num_lines, f"expected {num_lines} rows, got {count}"

        return size_mb, py_time, rs_time
    finally:
        import os

        os.unlink(path)


def bench_knn_shapley(
    n_train: int = 4_000, n_val: int = 400, dim: int = 64, k: int = 10
) -> tuple[float, float]:
    """
    Benchmark two implementations side by side:

    1. Vectorized NumPy (dshap.knn.exact.knn_shapley) — the honest baseline.
    2. Rust exact KNN-Shapley via PyO3 bindings (knn_shapley_py).

    Returns (numpy_time, rust_time).
    """
    rng = np.random.default_rng(42)
    x_train = rng.standard_normal((n_train, dim)).astype(np.float64)
    y_train = rng.integers(0, 5, size=n_train).astype(np.int64)
    x_val = rng.standard_normal((n_val, dim)).astype(np.float64)
    y_val = rng.integers(0, 5, size=n_val).astype(np.int64)

    from dshap.knn.exact import knn_shapley as numpy_knn_shapley

    # 1. Vectorized NumPy (dshap.knn.exact) — the honest baseline
    def numpy_knn() -> None:
        numpy_knn_shapley(
            train=x_train,
            train_labels=y_train,
            queries=x_val,
            query_labels=y_val,
            k=k,
            precision="float64",
        )

    np_time = median_seconds(numpy_knn)

    # 2. Rust exact KNN-Shapley via PyO3 bindings (discrete kernel)
    def rust_knn() -> None:
        dshap.knn_shapley_py(
            x_train.ravel().tolist(),  # train
            y_train.tolist(),          # train_labels
            n_train,                   # n
            dim,                       # dim
            x_val.ravel().tolist(),    # queries
            y_val.tolist(),            # query_labels
            n_val,                     # m
            dim,                       # query_dim
            k,                         # k
        )

    rs_time = median_seconds(rust_knn)

    return np_time, rs_time


def main() -> None:
    size_mb, py_ing, rs_ing = bench_ingestion()
    np_knn, rs_knn = bench_knn_shapley()
    n_train, n_val, dim, k = 4_000, 400, 64, 10

    print("\n### Live Benchmark Results (copy to README.md)\n")
    print("| Workload | Vectorized NumPy | `dshap-core` (Rust) | Speedup |")
    print("| :--- | :---: | :---: | :---: |")
    print(
        f"| **1M Rows Ingestion + Leaf Hash ({size_mb:.1f} MB)** | "
        f"{py_ing:.2f}s ({size_mb / py_ing:.1f} MB/s) | "
        f"**{rs_ing:.3f}s ({size_mb / rs_ing:.1f} MB/s)** | **{py_ing / rs_ing:.1f}x** |"
    )
    print(
        f"| **Exact KNN-Shapley ({n_train:,} x {n_val:,} x {dim}d)** | "
        f"{np_knn:.2f}s | **{rs_knn:.3f}s** | **{np_knn / rs_knn:.1f}x** |"
    )
    print()


if __name__ == "__main__":
    main()
