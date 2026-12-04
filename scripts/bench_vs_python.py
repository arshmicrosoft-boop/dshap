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
import tempfile
import time

import dshap_python as dshap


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
        t0 = time.perf_counter()
        with open(path, "rb") as f:
            leaves = [
                hashlib.sha256(b"\x00" + row.rstrip(b"\r\n")).digest()
                for row in f
                if row.strip()
            ]
        py_time = time.perf_counter() - t0

        # 2. Rust O(1) memory-bounded windowed streaming ingestion
        t0 = time.perf_counter()
        count = dshap.streaming_ingest_windowed(path, window_mb=64, solidity_compatible=False)
        rs_time = time.perf_counter() - t0

        assert count == num_lines, f"expected {num_lines} rows, got {count}"

        return size_mb, py_time, rs_time
    finally:
        import os
        os.unlink(path)


def bench_knn_shapley(
    n_train: int = 4_000, n_val: int = 400, dim: int = 64, k: int = 10
) -> tuple[float, float]:
    """Benchmark pure Python/NumPy vs Rust exact KNN-Shapley recurrence."""
    rng = __import__("numpy").random.default_rng(42)
    x_train = rng.standard_normal((n_train, dim)).astype(__import__("numpy").float64)
    y_train = rng.integers(0, 5, size=n_train).astype(__import__("numpy").int64)
    x_val = rng.standard_normal((n_val, dim)).astype(__import__("numpy").float64)
    y_val = rng.integers(0, 5, size=n_val).astype(__import__("numpy").int64)

    # 1. Pure Python / NumPy loop (KNN-Shapley backward recurrence)
    np_ = __import__("numpy")
    t0 = time.perf_counter()
    phi_py = np_.zeros(n_train, dtype=np_.float64)
    for j in range(n_val):
        dists = np_.sum((x_train - x_val[j]) ** 2, axis=1)
        order = np_.argsort(dists, kind="mergesort")
        s = np_.zeros(n_train, dtype=np_.float64)
        s[n_train - 1] = float(y_train[order[n_train - 1]] == y_val[j]) / n_train
        for i in range(n_train - 2, -1, -1):
            match_i = float(y_train[order[i]] == y_val[j])
            match_next = float(y_train[order[i + 1]] == y_val[j])
            s[i] = s[i + 1] + (match_i - match_next) * min(k, i + 1) / (k * (i + 1))
        for i in range(n_train):
            phi_py[order[i]] += s[i] / n_val
    py_time = time.perf_counter() - t0

    # 2. Rust Exact KNN-Shapley via PyO3 bindings
    t0 = time.perf_counter()
    _ = dshap.knn_shapley_py(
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
    rs_time = time.perf_counter() - t0

    return py_time, rs_time


def main() -> None:
    size_mb, py_ing, rs_ing = bench_ingestion()
    py_knn, rs_knn = bench_knn_shapley()

    print("\n### Live Benchmark Results (copy to README.md)\n")
    print("| Workload | Pure Python | `dshap-core` (Rust) | Speedup |")
    print("| :--- | :---: | :---: | :---: |")
    print(
        f"| **1M Rows Ingestion + Leaf Hash ({size_mb:.1f} MB)** | "
        f"{py_ing:.2f}s ({size_mb / py_ing:.1f} MB/s) | "
        f"**{rs_ing:.3f}s ({size_mb / rs_ing:.1f} MB/s)** | **{py_ing / rs_ing:.1f}x** |"
    )
    print(
        f"| **Exact KNN-Shapley (4,000 × 400 × 64d)** | "
        f"{py_knn:.2f}s | **{rs_knn:.3f}s** | **{py_knn / rs_knn:.1f}x** |"
    )
    print()


if __name__ == "__main__":
    main()
