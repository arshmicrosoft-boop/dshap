r"""Exact Shapley values by subset enumeration -- the oracle.

Every approximation in this package is validated against this module on games
small enough to enumerate. It is deliberately the simplest correct
implementation we can write: cleverness here would defeat the purpose of having
an oracle.

The weight of a coalition of size ``s`` in the Shapley formula is

    w(s) = s! (n - 1 - s)! / n! = 1 / (n * C(n - 1, s))

so that ``phi_i = sum_{S subseteq D \ {i}} w(|S|) * (nu(S + i) - nu(S))``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from dshap.value import ValueFunction

DEFAULT_MAX_N = 16


@dataclass(frozen=True, slots=True)
class ExactResult:
    """Result of an exact Shapley computation."""

    phi: npt.NDArray[np.float64]
    nu_empty: float
    nu_full: float
    n_subsets: int
    efficiency_residual: float

    @property
    def n(self) -> int:
        """Number of players in the game."""
        return int(self.phi.shape[0])


def _mask_indices(mask: int, n: int) -> tuple[int, ...]:
    return tuple(index for index in range(n) if mask >> index & 1)


def exact_shapley(nu: ValueFunction, n: int, *, max_n: int = DEFAULT_MAX_N) -> ExactResult:
    """Compute exact Shapley values by enumerating all ``2**n`` coalitions.

    Args:
        nu: The value function. ``nu(())`` is evaluated, not assumed.
        n: Number of players.
        max_n: Refuse games above this size; ``2**max_n`` claims are negligible.

    Returns:
        The Shapley values, the empty and full coalition values, and the
        efficiency residual ``|sum(phi) - (nu(D) - nu(()))|``.

    Raises:
        ValueError: If ``n`` is negative or exceeds ``max_n``.
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n > max_n:
        raise ValueError(
            f"exact enumeration is limited to n <= {max_n} (2**{n} coalitions); "
            "use dshap.tmc_shapley for larger games"
        )
    if n == 0:
        empty = float(nu(()))
        return ExactResult(
            phi=np.empty(0, dtype=np.float64),
            nu_empty=empty,
            nu_full=empty,
            n_subsets=1,
            efficiency_residual=0.0,
        )

    size = 1 << n
    masks = np.arange(size, dtype=np.int64)
    counts = np.array([mask.bit_count() for mask in range(size)], dtype=np.int64)

    values = np.empty(size, dtype=np.float64)
    for mask in range(size):
        values[mask] = float(nu(_mask_indices(mask, n)))

    factorial = np.array([math.factorial(k) for k in range(n + 1)], dtype=np.float64)
    weights = np.zeros(size, dtype=np.float64)
    for coalition_size in range(n):
        population = counts == coalition_size
        weights[population] = (
            factorial[coalition_size] * factorial[n - 1 - coalition_size] / factorial[n]
        )

    phi = np.zeros(n, dtype=np.float64)
    for index in range(n):
        bit = 1 << index
        without = masks[(masks & bit) == 0]
        with_index = without | bit
        phi[index] = float(np.sum(weights[without] * (values[with_index] - values[without])))

    nu_empty = float(values[0])
    nu_full = float(values[size - 1])
    return ExactResult(
        phi=phi,
        nu_empty=nu_empty,
        nu_full=nu_full,
        n_subsets=size,
        efficiency_residual=abs(float(phi.sum()) - (nu_full - nu_empty)),
    )
