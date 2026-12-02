"""Gradient Shapley (Ghorbani & Zou, ICML 2019, Algorithm 2).

Replace "retrain on the subset" with "take one gradient step per added point".
That is cheap and biased, and the bias starts at the very first step: the paper
initialises ``theta_0`` **randomly for every permutation** and uses
``V(theta_0)`` as the baseline, not ``nu(())``. Consequently G-Shapley does not
satisfy the efficiency axiom with respect to the empty coalition; the residual
reported here is a diagnostic, not a guarantee.

Use this when retraining is impossible. Use :mod:`dshap.tmc` when it is not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from dshap.permutation import draw_permutation, permutation_rng


class IncrementalModel(Protocol):
    """A differentiable model that can be nudged one data point at a time."""

    def reset(self) -> None:
        """Re-initialise to fresh random parameters."""
        ...

    def step(self, index: int, /) -> None:
        """Take a single gradient-descent step on training row ``index``."""
        ...

    def score(self) -> float:
        """Return the current validation score."""
        ...


@dataclass(frozen=True, slots=True)
class GShapleyResult:
    """Gradient Shapley estimate."""

    phi: npt.NDArray[np.float64]
    """Estimated value per data index."""

    stderr: npt.NDArray[np.float64]
    """Standard error per index (``nan`` for a single permutation)."""

    n: int
    """Number of players."""

    n_permutations: int
    """Number of orderings sampled."""

    mean_initial_score: float
    """Mean ``V(theta_0)`` across the random initialisations."""

    mean_final_score: float
    """Mean ``V(theta_n)`` after one pass over the full dataset."""

    efficiency_residual: float
    """``|sum(phi) - (mean_final - mean_initial)|``."""


def gshap_shapley(
    model: IncrementalModel,
    n: int,
    *,
    n_permutations: int,
    seed: int = 0,
) -> GShapleyResult:
    """Estimate Shapley values from single-gradient-step updates.

    Args:
        model: An :class:`IncrementalModel` bound to the training/validation
            data. It is reset at the start of every permutation.
        n: Number of training points.
        n_permutations: How many orderings to sample.
        seed: Base seed; permutation ``k`` derives its own stream from
            ``(seed, k)``.

    Returns:
        Per-point estimates plus the initial/final score diagnostics.

    Raises:
        ValueError: On non-positive ``n`` or ``n_permutations``.
    """
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be positive, got {n_permutations}")

    mean = np.zeros(n, dtype=np.float64)
    scattered = np.zeros(n, dtype=np.float64)
    initial_total = 0.0
    final_total = 0.0

    for index in range(n_permutations):
        rng = permutation_rng(seed, index)
        perm = draw_permutation(n, rng)
        model.reset()
        previous = float(model.score())
        initial_total += previous
        for position in range(n):
            data_index = int(perm[position])
            model.step(data_index)
            score = float(model.score())
            delta = score - previous
            previous = score
            sample_value = delta
            count = index + 1
            delta_mean = sample_value - mean[data_index]
            mean[data_index] += delta_mean / count
            scattered[data_index] += delta_mean * (sample_value - mean[data_index])
        final_total += previous

    if n_permutations > 1:
        stderr = np.sqrt(scattered / ((n_permutations - 1) * n_permutations))
    else:
        stderr = np.full(n, np.nan, dtype=np.float64)

    mean_initial = initial_total / n_permutations
    mean_final = final_total / n_permutations
    return GShapleyResult(
        phi=mean,
        stderr=stderr,
        n=n,
        n_permutations=n_permutations,
        mean_initial_score=mean_initial,
        mean_final_score=mean_final,
        efficiency_residual=abs(float(mean.sum()) - (mean_final - mean_initial)),
    )
