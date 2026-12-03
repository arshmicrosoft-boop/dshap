"""Uncertainty and convergence diagnostics.

All of it is deliberately scipy-free: a normal quantile and a rank correlation
are ten lines each, and a 30 MB dependency for ten lines is not a trade this
project makes.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import numpy.typing as npt


def confidence_interval(
    phi: npt.ArrayLike,
    stderr: npt.ArrayLike,
    *,
    level: float = 0.95,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Normal-approximation interval ``phi +/- z * stderr``.

    Args:
        phi: Point estimates.
        stderr: Standard errors, same shape as ``phi``.
        level: Two-sided coverage, in ``(0, 1)``.

    Returns:
        ``(lower, upper)`` arrays.

    Raises:
        ValueError: If ``level`` is outside ``(0, 1)`` or shapes differ.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    estimate = np.asarray(phi, dtype=np.float64)
    error = np.asarray(stderr, dtype=np.float64)
    if estimate.shape != error.shape:
        raise ValueError(f"phi {estimate.shape} and stderr {error.shape} must match")
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    return estimate - z * error, estimate + z * error


def rankdata(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Ranks with ties replaced by their average rank (1-based)."""
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind="stable")
    ranks = np.empty(array.shape[0], dtype=np.float64)
    ranks[order] = np.arange(1, array.shape[0] + 1, dtype=np.float64)
    # Average ranks within runs of equal values.
    sorted_values = array[order]
    start = 0
    for position in range(1, array.shape[0] + 1):
        if position == array.shape[0] or sorted_values[position] != sorted_values[start]:
            if position - start > 1:
                average = (start + 1 + position) / 2.0
                ranks[order[start:position]] = average
            start = position
    return ranks


def spearman(first: npt.ArrayLike, second: npt.ArrayLike) -> float:
    """Spearman rank correlation; ``nan`` when either side is constant."""
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {a.shape} vs {b.shape}")
    if a.shape[0] < 2:
        return float("nan")
    ra = rankdata(a)
    rb = rankdata(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denominator = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    if denominator == 0.0:
        return float("nan")
    return float((ra * rb).sum() / denominator)


def split_half_rank_stability(samples: npt.ArrayLike) -> float:
    """Spearman correlation between the mean of each half of the permutations.

    A cheap convergence check: if the first half and second half rank the data
    the same way, more permutations will not change the ordering much.

    Args:
        samples: Per-permutation marginals, shape ``(permutations, players)``.

    Returns:
        The rank correlation, or ``nan`` when there are too few permutations.
    """
    matrix = np.asarray(samples, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"samples must be 2-D, got shape {matrix.shape}")
    count = matrix.shape[0]
    if count < 4:
        return float("nan")
    half = count // 2
    return spearman(matrix[:half].mean(axis=0), matrix[half:].mean(axis=0))
