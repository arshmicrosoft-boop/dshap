"""Truncated Monte Carlo Shapley (Ghorbani & Zou, ICML 2019, Algorithm 1).

Sample random orderings, scan each one, average the marginal contributions.
Truncation is what makes this affordable on real models, and it is also the only
source of bias in the estimator -- so it is opt-in and its cost is reported on
every result.

Execution is deterministic by construction: permutation ``k`` always draws its
ordering from ``SeedSequence(seed, spawn_key=(k,))``, workers ship per-permutation
marginals back to the parent, and the parent accumulates them in ascending ``k``.
Worker count and checkpoint resumption therefore cannot change a number.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from dshap.permutation import Truncation
from dshap.runner import (
    Checkpoint,
    PermutationSample,
    iter_parallel,
    iter_serial,
)
from dshap.value import CachedValueFunction, ValueCache, ValueFunction

MAX_SAMPLE_CELLS = 20_000_000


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

    samples: npt.NDArray[np.float64] | None = None
    """Per-permutation marginals, shape ``(n_permutations, n)``, if requested."""

    resumed_from: int = 0
    """Number of permutations restored from a checkpoint."""

    @property
    def max_abs_error(self) -> float:
        """Largest standard error across players, or ``nan`` if there is none."""
        if self.stderr.size == 0:
            return 0.0
        finite = self.stderr[~np.isnan(self.stderr)]
        if finite.size == 0:
            return float("nan")
        return float(np.max(finite))


def _accumulate(
    mean: npt.NDArray[np.float64],
    scattered: npt.NDArray[np.float64],
    sample: npt.NDArray[np.float64],
    count: int,
) -> None:
    """Welford update in place; ``count`` is the 1-based position of ``sample``."""
    delta = sample - mean
    mean += delta / count
    scattered += delta * (sample - mean)


def tmc_shapley(
    nu: ValueFunction,
    n: int,
    *,
    n_permutations: int,
    seed: int = 0,
    truncation: Truncation | None = None,
    workers: int = 1,
    cache: ValueCache | None = None,
    checkpoint: str | Path | None = None,
    keep_samples: bool = False,
    chunk_size: int = 32,
) -> ShapleyResult:
    """Estimate Shapley values by truncated Monte Carlo permutation sampling.

    Args:
        nu: The value function. ``nu(())`` and ``nu(range(n))`` are evaluated
            once up front and reused.
        n: Number of players.
        n_permutations: How many orderings to sample.
        seed: Base seed. Permutation ``k`` draws from ``(seed, k)``.
        truncation: Early-stop policy; defaults to scanning every permutation.
        workers: Process count. ``1`` runs in-process. Values are identical for
            any worker count because accumulation happens in the parent, but
            ``nu`` must be picklable for ``workers > 1``.
        cache: Coalition memoisation; only valid with ``workers=1``.
        checkpoint: Path to an append-only log of per-permutation marginals.
            Existing records are replayed and skipped; a torn trailing record
            (a killed process) is discarded.
        keep_samples: Retain the per-permutation marginals for bootstrap
            diagnostics. Bounded by ``MAX_SAMPLE_CELLS``.
        chunk_size: Permutations per worker task.

    Returns:
        The estimates, their standard errors, and truncation diagnostics.

    Raises:
        ValueError: On invalid sizes, an unpicklable value function with
            ``workers > 1``, a shared cache with ``workers > 1``, or a sample
            matrix above the memory guard.
    """
    policy = Truncation() if truncation is None else truncation
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be positive, got {n_permutations}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if workers > 1 and cache is not None:
        raise ValueError(
            "cache cannot be shared across processes; run with workers=1 or "
            "give each worker its own cache"
        )
    if workers > 1:
        try:
            pickle.dumps(nu)
        except Exception as exc:
            raise ValueError(
                "the value function must be picklable to run with workers > 1 "
                "(closures and live sqlite connections are not); use workers=1"
            ) from exc
    if keep_samples and n * n_permutations > MAX_SAMPLE_CELLS:
        raise ValueError(
            f"keep_samples would allocate {n * n_permutations} cells; "
            f"the guard is {MAX_SAMPLE_CELLS}"
        )

    game: ValueFunction = nu if cache is None else CachedValueFunction(nu, cache)
    nu_empty = float(game(()))
    nu_full = float(game(tuple(range(n))))

    log = Checkpoint(checkpoint, n) if checkpoint is not None else None
    restored: dict[int, PermutationSample] = {}
    if log is not None:
        restored = {index: sample for index, sample in log.load().items() if index < n_permutations}
        missing = sorted(set(range(len(restored))) - set(restored))
        if missing:
            raise ValueError(f"checkpoint has gaps at {missing[:5]}")

    samples = np.zeros((n_permutations, n), dtype=np.float64) if keep_samples else None
    mean = np.zeros(n, dtype=np.float64)
    scattered = np.zeros(n, dtype=np.float64)
    truncated_count = 0
    prefix_total = 0

    pending = [index for index in range(n_permutations) if index not in restored]
    stream: Iterator[PermutationSample]
    if workers == 1:
        stream = iter_serial(
            game,
            n,
            seed=seed,
            indices=pending,
            nu_empty=nu_empty,
            nu_full=nu_full,
            truncation=policy,
        )
    else:
        stream = iter_parallel(
            nu,
            n,
            seed=seed,
            indices=pending,
            nu_empty=nu_empty,
            nu_full=nu_full,
            truncation=policy,
            workers=workers,
            chunk_size=max(1, chunk_size),
        )

    for count, index in enumerate(range(n_permutations), start=1):
        if index in restored:
            sample = restored[index]
        else:
            sample = next(stream)
            if sample.index != index:  # pragma: no cover - ordering invariant
                raise RuntimeError(f"expected permutation {index}, got {sample.index}")
            if log is not None:
                log.append(sample)
        _accumulate(mean, scattered, sample.marginals, count)
        truncated_count += int(sample.truncated)
        prefix_total += sample.prefix_len
        if samples is not None:
            samples[index] = sample.marginals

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
        samples=samples,
        resumed_from=len(restored),
    )
