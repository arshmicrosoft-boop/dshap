"""Permutation scanning: the primitive underneath every Monte Carlo estimator.

Shapley values can be written as the average marginal contribution of a player
over uniformly random orderings of the dataset. One untruncated pass over one
ordering costs up to ``n + 1`` value-function evaluations and yields one unbiased
sample of every player's marginal. This module owns that pass, plus the truncation
rules that make it affordable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from dshap.value import ValueFunction

TruncationKind = Literal["none", "performance", "marginal"]

_TRUNCATION_KINDS: frozenset[str] = frozenset({"none", "performance", "marginal"})


@dataclass(frozen=True, slots=True)
class Truncation:
    """When to stop scanning a permutation early.

    Attributes:
        kind: ``"none"`` scans every point. ``"performance"`` stops once the
            running score is within ``eps`` of the full-dataset score
            (Ghorbani & Zou, Algorithm 1); the remaining points are credited
            zero. That changes the estimand: the aggregate loses at most ``eps``
            per permutation, but individual values can move either way, since a
            credited zero may be above or below a player's true marginal.
            ``"marginal"`` stops after ``patience`` consecutive marginals below
            ``eps`` and has no efficiency bound.
        eps: Tolerance for the chosen policy.
        patience: Consecutive low marginals required by ``"marginal"``.
    """

    kind: TruncationKind = "none"
    eps: float = 1e-3
    patience: int = 1

    def __post_init__(self) -> None:
        if self.kind not in _TRUNCATION_KINDS:
            raise ValueError(f"unknown truncation kind {self.kind!r}")
        if not self.eps > 0.0:
            raise ValueError(f"eps must be positive, got {self.eps}")
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}")


@dataclass(frozen=True, slots=True)
class PermutationResult:
    """One scanned permutation."""

    marginals: npt.NDArray[np.float64]
    """Marginal contribution per data index; zero for points that were truncated."""

    prefix_len: int
    """Number of points actually added before stopping."""

    truncated: bool
    """Whether the scan stopped before the full dataset was added."""

    final_score: float
    """Value function after the last point added."""


def permutation_rng(seed: int, index: int) -> np.random.Generator:
    """Return an independent PRNG stream for permutation ``index``.

    The stream depends only on ``(seed, index)`` and is derived in O(1), so
    results are invariant to worker count and to the order permutations are
    processed in. This is the whole determinism contract, in eleven lines.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    if index < 0:
        raise ValueError(f"index must be non-negative, got {index}")
    sequence = np.random.SeedSequence(entropy=seed, spawn_key=(index,))
    return np.random.Generator(np.random.PCG64(sequence))


def draw_permutation(n: int, rng: np.random.Generator) -> npt.NDArray[np.int64]:
    """Draw a uniformly random ordering of ``range(n)``."""
    return np.asarray(rng.permutation(n), dtype=np.int64)


def scan_permutation(
    perm: npt.NDArray[np.int64],
    nu: ValueFunction,
    *,
    nu_empty: float,
    nu_full: float,
    truncation: Truncation | None = None,
) -> PermutationResult:
    """Accumulate marginal contributions along one ordering.

    Args:
        perm: Ordering of data indices to scan.
        nu: The value function.
        nu_empty: ``nu(())``, passed in so it is evaluated once per run.
        nu_full: ``nu(all points)``, the truncation target.
        truncation: Policy; defaults to scanning everything.

    Returns:
        Marginals indexed by data index, plus truncation bookkeeping.
    """
    policy = Truncation() if truncation is None else truncation
    n = int(perm.shape[0])
    marginals = np.zeros(n, dtype=np.float64)
    previous = float(nu_empty)
    final_score = previous
    prefix: list[int] = []
    prefix_len = 0
    stalled = 0
    truncated = False

    for position in range(n):
        index = int(perm[position])
        prefix.append(index)
        score = float(nu(tuple(prefix)))
        delta = score - previous
        marginals[index] = delta
        previous = score
        final_score = score
        prefix_len = position + 1

        if policy.kind == "performance" and score >= nu_full - policy.eps:
            truncated = prefix_len < n
            break

        if policy.kind == "marginal":
            stalled = stalled + 1 if delta < policy.eps else 0
            if stalled >= policy.patience:
                truncated = prefix_len < n
                break

    return PermutationResult(
        marginals=marginals,
        prefix_len=prefix_len,
        truncated=truncated,
        final_score=final_score,
    )
