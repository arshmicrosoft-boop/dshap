"""Truncated Monte Carlo Shapley (Ghorbani & Zou, ICML 2019, Algorithm 1).

Sample random orderings, scan each one, average the marginal contributions.
Truncation is what makes this affordable on real models, and it is also the only
source of bias in the estimator -- so it is opt-in and its cost is reported on
every result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from dshap.permutation import (
    Truncation,
    draw_permutation,
    permutation_rng,
    scan_permutation,
)
from dshap.value import CachedValueFunction, ValueCache, ValueFunction


@dataclass(frozen=True, slots=True)
class ShapleyResult:
    """Monte Carlo estimate of every player's Shapley value."""

    phi: npt.NDArray[np.float64]
    """Estimated Shapley value per data index."""

    stderr: npt.NDArray[np.float64]
    """Standard error of each estimate (``nan`` when only one permutation ran)."""

    n: int
    """Number of players."""

    n_permutations: int
    """Number of orderings sampled."""

    nu_empty: float
    """The empty-coalition value, as returned by the value function."""

    nu_full: float
    """The full-dataset value."""

    efficiency_residual: float
    """``|sum(phi) - (nu_full - nu_empty)|``; ~0 without truncation by construction."""

    truncation_rate: float
    """Fraction of permutations that stopped before the full dataset."""

    mean_prefix_fraction: float
    """Mean fraction of the dataset scanned per permutation."""

    @property
    def max_abs_error(self) -> float:
        """Largest standard error across players, or ``nan`` if there is none."""
        if self.stderr.size == 0:
            return 0.0
        finite = self.stderr[~np.isnan(self.stderr)]
        if finite.size == 0:
            return float("nan")
        return float(np.max(finite))


def tmc_shapley(
    nu: ValueFunction,
    n: int,
    *,
    n_permutations: int,
    seed: int = 0,
    truncation: Truncation | None = None,
    workers: int = 1,
    cache: ValueCache | None = None,
) -> ShapleyResult:
    """Estimate Shapley values by truncated Monte Carlo permutation sampling.

    Args:
        nu: The value function. ``nu(())`` and ``nu(range(n))`` are evaluated
            once up front and reused.
        n: Number of players.
        n_permutations: How many orderings to sample.
        seed: Base seed. Permutation ``k`` draws from its own stream derived
            from ``(seed, k)``, so results do not depend on worker count.
        truncation: Early-stop policy; defaults to scanning every permutation.
        workers: Reserved for the Phase 3 process pool; only ``1`` is
            implemented, and anything else raises.
        cache: Optional memoisation of coalition values.

    Returns:
        The estimates, their standard errors, and truncation diagnostics.

    Raises:
        ValueError: On non-positive ``n`` or ``n_permutations``.
        NotImplementedError: If ``workers != 1``.
    """
    policy = Truncation() if truncation is None else truncation
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be positive, got {n_permutations}")
    if workers != 1:
        raise NotImplementedError(
            "parallel permutation workers land in Phase 3 (gate G6); run with workers=1"
        )

    game: ValueFunction = nu if cache is None else CachedValueFunction(nu, cache)
    nu_empty = float(game(()))
    nu_full = float(game(tuple(range(n))))

    mean = np.zeros(n, dtype=np.float64)
    scattered = np.zeros(n, dtype=np.float64)
    truncated_count = 0
    prefix_total = 0

    for index in range(n_permutations):
        rng = permutation_rng(seed, index)
        perm = draw_permutation(n, rng)
        scanned = scan_permutation(
            perm,
            game,
            nu_empty=nu_empty,
            nu_full=nu_full,
            truncation=policy,
        )
        sample = scanned.marginals
        count = index + 1
        delta = sample - mean
        mean += delta / count
        scattered += delta * (sample - mean)
        truncated_count += int(scanned.truncated)
        prefix_total += scanned.prefix_len

    if n_permutations > 1:
        stderr = np.sqrt(scattered / ((n_permutations - 1) * n_permutations))
    else:
        stderr = np.full(n, np.nan, dtype=np.float64)

    return ShapleyResult(
        phi=mean,
        stderr=stderr,
        n=n,
        n_permutations=n_permutations,
        nu_empty=nu_empty,
        nu_full=nu_full,
        efficiency_residual=abs(float(mean.sum()) - (nu_full - nu_empty)),
        truncation_rate=truncated_count / n_permutations,
        mean_prefix_fraction=prefix_total / (n_permutations * n),
    )
