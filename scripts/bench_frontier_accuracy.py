#!/usr/bin/env python3
"""
Measures the accuracy cost of the Quickselect-Abel ``frontier_l`` fast path
against the bit-exact KNN-Shapley path.

``frontier_l=Some(L)`` sorts only the top-L nearest neighbours exactly and
allocates the unsorted tail a uniform share of the residual. That keeps
Efficiency (sum(phi) == v(D)) exact by construction, which is exactly what makes
it deceptive: the *total* is right while the *distribution* is not. This script
reports the measured per-element error so the README can never claim an
accuracy that was not measured.

Note on the Efficiency column: it is conserved to ~1e-16 and that is not a
validation of the method — see the relative L2 column instead.

Reports, per (N, L) pair:
  * ``max_abs``  — worst per-row absolute error vs exact
  * ``rel_l2``   — ||phi_approx - phi_exact||_2 / ||phi_exact||_2
  * ``eff_err``  — |sum(phi_approx) - sum(phi_exact)| (Efficiency drift)

Run:
    python scripts/bench_frontier_accuracy.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dshap_python as dshap
import numpy as np

DIM = 64
K = 10
N_VAL = 200


def phi_for(n_train: int, frontier_l: int | None, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x_train = rng.standard_normal((n_train, DIM))
    y_train = rng.integers(0, 5, size=n_train).astype(np.int64)
    x_val = rng.standard_normal((N_VAL, DIM))
    y_val = rng.integers(0, 5, size=N_VAL).astype(np.int64)

    result = dshap.knn_shapley_py(
        x_train.ravel(),
        y_train,
        n_train,
        DIM,
        x_val.ravel(),
        y_val,
        N_VAL,
        DIM,
        K,
        frontier_l=frontier_l,
    )
    return np.asarray(result.phi, dtype=np.float64)


def measure(n_train: int, frontier_l: int) -> tuple[float, float, float]:
    exact = phi_for(n_train, None)
    approx = phi_for(n_train, frontier_l)
    max_abs = float(np.max(np.abs(approx - exact)))
    denom = float(np.linalg.norm(exact)) or 1.0
    rel_l2 = float(np.linalg.norm(approx - exact) / denom)
    eff_err = abs(float(approx.sum() - exact.sum()))
    return max_abs, rel_l2, eff_err


def main() -> None:
    print("\n### frontier_l accuracy vs bit-exact KNN-Shapley\n")
    print("| N | frontier_l | max abs error | relative L2 error | Efficiency drift |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for n_train in (4_000, 25_000):
        for frontier_l in (64, 128, 512):
            max_abs, rel_l2, eff_err = measure(n_train, frontier_l)
            print(
                f"| {n_train:,} | {frontier_l} | {max_abs:.3e} | "
                f"{rel_l2:.3%} | {eff_err:.3e} |"
            )
    print()


if __name__ == "__main__":
    main()
