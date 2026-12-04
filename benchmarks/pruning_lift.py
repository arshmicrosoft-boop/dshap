"""Measure whether removing low-Shapley rows improves a downstream model.

The experiment is deliberately small enough to run on a laptop and honest enough
to be falsifiable:

1. Generate a separable classification dataset.
2. Corrupt a fixed fraction of the training labels.
3. Rank every training row by exact KNN-Shapley value.
4. Remove the lowest-value rows first and measure held-out accuracy.
5. Repeat with random removal as a control.

If the valuation is useful, the low-value curve should beat random removal and
the full-data baseline while training on fewer rows. If it does not, the JSON
will say so. Nothing here is hand-tuned after seeing the result.

    uv run python benchmarks/pruning_lift.py --json benchmarks/results/pruning_lift.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

from dshap.knn import knn_shapley


def make_dataset(
    n: int,
    queries: int,
    dim: int,
    classes: int,
    *,
    noise: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return clean queries, noisy training data, and the noisy row positions."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, classes, size=n, dtype=np.int64)
    train = rng.normal(size=(n, dim)) + 1.5 * labels[:, None]
    query_labels = rng.integers(0, classes, size=queries, dtype=np.int64)
    query = rng.normal(size=(queries, dim)) + 1.5 * query_labels[:, None]

    noisy_count = round(noise * n)
    noisy = rng.choice(n, size=noisy_count, replace=False)
    corrupted = labels.copy()
    for index in noisy:
        shift = int(rng.integers(1, classes))
        corrupted[index] = (int(labels[index]) + shift) % classes
    return train, corrupted, query, query_labels, noisy


def knn_accuracy(
    train: np.ndarray,
    train_labels: np.ndarray,
    query: np.ndarray,
    query_labels: np.ndarray,
    *,
    k: int,
    classes: int,
) -> float:
    """Stable KNN accuracy, computed in query batches to bound memory."""
    if train.shape[0] == 0:
        return 0.0
    neighbours = min(k, train.shape[0])
    correct = 0
    batch = 128
    for start in range(0, query.shape[0], batch):
        block = query[start : start + batch]
        distances = ((block[:, None, :] - train[None, :, :]) ** 2).sum(axis=2)
        order = np.argsort(distances, axis=1, kind="stable")[:, :neighbours]
        votes = train_labels[order]
        predictions = np.array(
            [np.bincount(row, minlength=classes).argmax() for row in votes],
            dtype=np.int64,
        )
        correct += int((predictions == query_labels[start : start + batch]).sum())
    return correct / query.shape[0]


def removal_order(phi: np.ndarray) -> np.ndarray:
    """Ascending Shapley value, with the index as a deterministic tie-break."""
    return np.lexsort((np.arange(phi.shape[0]), phi))


def curve_point(
    order: np.ndarray,
    train: np.ndarray,
    labels: np.ndarray,
    query: np.ndarray,
    query_labels: np.ndarray,
    *,
    removed_pct: float,
    k: int,
    classes: int,
) -> tuple[int, float]:
    drop = int(np.ceil(train.shape[0] * removed_pct / 100.0))
    drop = min(max(drop, 0), train.shape[0] - 1)
    keep = np.sort(order[drop:])
    accuracy = knn_accuracy(train[keep], labels[keep], query, query_labels, k=k, classes=classes)
    return keep.shape[0], accuracy


def random_curve(
    train: np.ndarray,
    labels: np.ndarray,
    query: np.ndarray,
    query_labels: np.ndarray,
    *,
    removed_pct: float,
    k: int,
    classes: int,
    repeats: int,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    drop = int(np.ceil(train.shape[0] * removed_pct / 100.0))
    drop = min(max(drop, 0), train.shape[0] - 1)
    scores = []
    for _ in range(repeats):
        removed = rng.choice(train.shape[0], size=drop, replace=False)
        keep = np.setdiff1d(np.arange(train.shape[0]), removed, assume_unique=True)
        scores.append(
            knn_accuracy(train[keep], labels[keep], query, query_labels, k=k, classes=classes)
        )
    return float(np.mean(scores))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=2000, help="training rows")
    parser.add_argument("--queries", type=int, default=500, help="held-out queries")
    parser.add_argument("--dim", type=int, default=8, help="feature dimension")
    parser.add_argument("--classes", type=int, default=3, help="number of classes")
    parser.add_argument("--k", type=int, default=10, help="KNN neighbourhood")
    parser.add_argument("--noise", type=float, default=0.20, help="label corruption fraction")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5, help="random-control repeats")
    parser.add_argument(
        "--fractions",
        default="0,5,10,15,20,25,30,35,40",
        help="comma-separated removal percentages",
    )
    parser.add_argument("--json", type=Path, default=None, help="write results here")
    args = parser.parse_args()

    if not 0.0 <= args.noise < 1.0:
        parser.error("--noise must be in [0, 1)")
    fractions = [float(part) for part in args.fractions.split(",") if part.strip()]
    if any(not 0.0 <= value <= 100.0 for value in fractions):
        parser.error("--fractions must be percentages in [0, 100]")

    train, labels, query, query_labels, noisy = make_dataset(
        args.n,
        args.queries,
        args.dim,
        args.classes,
        noise=args.noise,
        seed=args.seed,
    )
    valuation = knn_shapley(
        train,
        labels,
        query,
        query_labels,
        k=args.k,
        precision="float64",
        seed=args.seed,
    )
    phi = np.asarray(valuation.phi, dtype=np.float64)
    order = removal_order(phi)

    points: list[dict[str, object]] = []
    for fraction in fractions:
        rows, accuracy = curve_point(
            order,
            train,
            labels,
            query,
            query_labels,
            removed_pct=fraction,
            k=args.k,
            classes=args.classes,
        )
        control = random_curve(
            train,
            labels,
            query,
            query_labels,
            removed_pct=fraction,
            k=args.k,
            classes=args.classes,
            repeats=args.repeats,
            seed=args.seed + int(fraction),
        )
        points.append(
            {
                "removed_pct": fraction,
                "rows_kept": rows,
                "accuracy": accuracy,
                "random_accuracy": control,
                "lift_vs_random": accuracy - control,
            }
        )

    negative = phi < 0.0
    negative_keep = np.flatnonzero(~negative)
    negative_accuracy = knn_accuracy(
        train[negative_keep],
        labels[negative_keep],
        query,
        query_labels,
        k=args.k,
        classes=args.classes,
    )
    result = {
        "config": {
            "n": args.n,
            "queries": args.queries,
            "dim": args.dim,
            "classes": args.classes,
            "k": args.k,
            "noise": args.noise,
            "seed": args.seed,
            "repeats": args.repeats,
        },
        "baseline_accuracy": points[0]["accuracy"],
        "curve": points,
        "negative_shapley": {
            "threshold": 0.0,
            "rows_removed": int(negative.sum()),
            "rows_kept": int(negative_keep.shape[0]),
            "accuracy": negative_accuracy,
        },
        "corrupted_rows": int(noisy.shape[0]),
        "corrupted_rows_with_negative_phi": int(negative[noisy].sum()),
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    }

    print(
        f"n={args.n} queries={args.queries} dim={args.dim} classes={args.classes} "
        f"k={args.k} noise={args.noise:.0%} seed={args.seed}"
    )
    print()
    print(f"{'drop %':>7}  {'rows':>6}  {'lowest-phi':>11}  {'random':>9}  {'lift':>8}")
    for point in points:
        print(
            f"{point['removed_pct']:>7.0f}  {point['rows_kept']:>6}  "
            f"{point['accuracy']:>11.4f}  {point['random_accuracy']:>9.4f}  "
            f"{point['lift_vs_random']:>+8.4f}"
        )
    print()
    print(
        f"negative phi: removed {int(negative.sum())} rows, "
        f"accuracy {negative_accuracy:.4f} on {negative_keep.shape[0]} rows"
    )
    print(
        f"corrupted rows: {int(noisy.shape[0])}, "
        f"of which {int(negative[noisy].sum())} have negative phi"
    )

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
