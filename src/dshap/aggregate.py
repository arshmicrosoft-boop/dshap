"""Multi-validator aggregation for Sybil- and collusion-resistant settlement.

This module implements the defensive half of the holdout-set centralization
mitigation described in ``docs/SECURITY.md`` (threat: validator picks or
leaks the evaluation set ``Q`` and steers payouts). It does **not** generate
holdouts or run the commit-reveal protocol; it aggregates the basis-point
vectors produced by independent validators whose holdout sets were committed
and revealed separately.

Protocol sketch (see docs/SECURITY.md for the full description):

1. Miners commit dataset Merkle roots at block ``T0``.
2. Only after ``T0`` closes do validators reveal the holdout seed / slice
   (drawn from a locked benchmark pool or a VRF beacon). Miners therefore
   cannot overfit to ``Q_epoch``; their roots were locked before ``Q`` existed.
3. Each validator independently computes a basis-point vector
   ``b^(v)`` (sum = 10_000) on their own holdout slice and publishes it.
4. ``trimmed_aggregate`` aggregates the vectors here.
5. The aggregate is apportioned to exactly 10_000 via Hamilton's largest
   remainder method and handed to the escrow contract.

A colluding faction holding up to ``alpha`` of the validators can shift their
own scores arbitrarily; coordinate-wise trimming removes their influence
entirely as long as they are a minority below the trim width.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

BPS_TOTAL = 10_000


def _hamilton_apportion(weights: npt.NDArray[np.float64]) -> list[int]:
    """Apportion exactly ``BPS_TOTAL`` basis points by largest remainder."""
    total = float(weights.sum())
    n = weights.shape[0]
    if not np.isfinite(total) or total < 0.0:
        raise ValueError("weights must be finite and non-negative")
    if total == 0.0:
        # No signal to apportion; split equally with the remainder spread
        # from the front (deterministic).
        base = BPS_TOTAL // n
        out = [base] * n
        for i in range(BPS_TOTAL - base * n):
            out[i] += 1
        return out
    exact = weights / total * BPS_TOTAL
    floors = np.floor(exact).astype(np.int64)
    remainders = exact - floors
    dust = BPS_TOTAL - int(floors.sum())
    order = np.argsort(-remainders, kind="stable")
    for idx in order[:dust]:
        floors[idx] += 1
    return [int(v) for v in floors]


def trimmed_aggregate(
    vectors: npt.ArrayLike,
    alpha: float = 0.2,
) -> list[int]:
    """Coordinate-wise trimmed mean of validator basis-point vectors.

    Args:
        vectors: ``(n_validators, n_contributors)`` array-like of basis-point
            scores. Each row should sum to ~10_000 (not enforced, but rows are
            sanity-checked for finiteness and non-negativity).
        alpha: Fraction of validators to trim from EACH tail per coordinate.
            For V validators, ``t = floor(alpha * V)`` values are dropped per
            side, clamped so at least one value remains. Defaults to 0.2
            (trims the top/bottom fifth — tolerates up to 20% collusion).

    Returns:
        List of ``n_contributors`` integers summing to exactly 10_000,
        apportioned by Hamilton's largest remainder method.

    Raises:
        ValueError: On empty input, ragged rows, negative/NaN values, or
            ``alpha`` outside ``[0, 0.5)``.
    """
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"vectors must be 2-D (validators x contributors), got shape {arr.shape}")
    n_validators, n_contributors = arr.shape
    if n_validators == 0 or n_contributors == 0:
        raise ValueError("vectors must be non-empty in both dimensions")
    if not np.isfinite(arr).all():
        raise ValueError("vectors must be finite")
    if (arr < 0).any():
        raise ValueError("vectors must be non-negative")
    if not (0.0 <= alpha < 0.5):
        raise ValueError(f"alpha must be in [0, 0.5), got {alpha}")

    trim = min(math.floor(alpha * n_validators), (n_validators - 1) // 2)
    kept = n_validators - 2 * trim
    sorted_cols = np.sort(arr, axis=0)
    trimmed = sorted_cols[trim : trim + kept, :]
    means = trimmed.mean(axis=0)
    return _hamilton_apportion(means)
