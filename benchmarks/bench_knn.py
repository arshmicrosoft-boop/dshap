"""Measure the exact KNN-Shapley path on synthetic embeddings.

This is a scaling check, not a marketing benchmark. It reports wall-clock time,
throughput, and the memory projection the engine itself recorded. Run it on the
machine you care about; do not quote numbers from a different one.

    uv run python benchmarks/bench_knn.py --n 1000,5000,20000
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from dshap.knn import knn_shapley


def make_data(n: int, dim: int, queries: int, *, seed: int) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 4, size=n, dtype=np.int64)
    query_labels = rng.integers(0, 4, size=queries, dtype=np.int64)
    train = rng.normal(size=(n, dim)).astype(np.float32) + 1.5 * labels[:, None]
    query = rng.normal(size=(queries, dim)).astype(np.float32) + 1.5 * query_labels[:, None]
    return train, labels, query, query_labels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", default="1000,5000,20000", help="comma-separated row counts")
    parser.add_argument("--dim", type=int, default=32, help="embedding dimension")
    parser.add_argument("--queries", type=int, default=100, help="validation queries")
    parser.add_argument("--k", type=int, default=10, help="neighbourhood size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, default=None, help="write results as JSON")
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    print(f"platform: {platform.platform()}")
    print(f"python:   {platform.python_version()}  numpy: {np.__version__}")
    print(f"dim={args.dim} queries={args.queries} k={args.k}")
    print()
    print(f"{'N':>10}  {'seconds':>10}  {'rows/s':>12}  {'peak MiB':>10}  {'batch':>8}")
    for n in (int(part) for part in args.n.split(",")):
        train, labels, query, query_labels = make_data(n, args.dim, args.queries, seed=args.seed)
        started = time.perf_counter()
        result = knn_shapley(train, labels, query, query_labels, k=args.k, seed=args.seed)
        elapsed = time.perf_counter() - started
        row = {
            "n": n,
            "dim": args.dim,
            "queries": args.queries,
            "k": args.k,
            "seconds": round(elapsed, 6),
            "rows_per_second": round(n / elapsed, 2),
            "estimated_peak_bytes": result.estimated_peak_bytes,
            "query_batch_size": result.query_batch_size,
            "branch": result.branch,
        }
        rows.append(row)
        print(
            f"{n:>10}  {elapsed:>10.3f}  {n / elapsed:>12.0f}  "
            f"{result.estimated_peak_bytes / 1024**2:>10.1f}  {result.query_batch_size:>8}"
        )
        assert result.phi.shape == (n,)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
