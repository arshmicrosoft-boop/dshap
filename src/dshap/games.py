"""Synthetic cooperative games for tests, demos and benchmarks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from dshap.value import ValueFunction

MAX_SYNTHETIC_PLAYERS = 20


class SyntheticGame:
    """A deterministic pseudo-random game over ``n`` players.

    Every coalition receives an i.i.d. ``U(0, 1)`` value, which makes the game
    non-monotone, non-additive and hostile to estimators. That is the point: a
    fixture that an approximation can accidentally satisfy proves nothing.
    """

    __slots__ = ("_n", "_seed", "_values")

    def __init__(self, n: int, *, seed: int = 0) -> None:
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        if n > MAX_SYNTHETIC_PLAYERS:
            raise ValueError(
                f"SyntheticGame stores one value per coalition; n <= {MAX_SYNTHETIC_PLAYERS}"
            )
        self._n = n
        self._seed = seed
        rng = np.random.default_rng(seed)
        self._values = rng.random(1 << n)

    @property
    def n(self) -> int:
        """Number of players in the game."""
        return self._n

    @property
    def seed(self) -> int:
        """Seed used to generate the coalition table."""
        return self._seed

    def __call__(self, subset: Sequence[int], /) -> float:
        """Return the coalition value."""
        mask = 0
        for index in subset:
            if not 0 <= index < self._n:
                raise IndexError(f"player index {index} outside [0, {self._n})")
            mask |= 1 << index
        return float(self._values[mask])


class AdditiveGame:
    """The game ``nu(S) = sum_{i in S} values[i]``.

    Additive games are the one family where Shapley values are obvious
    (``phi_i = values[i]``), which makes them a useful independent check on
    estimators that are supposed to be exact.
    """

    __slots__ = ("_values",)

    def __init__(self, values: Sequence[float]) -> None:
        self._values = np.asarray(values, dtype=np.float64)

    @property
    def n(self) -> int:
        """Number of players in the game."""
        return int(self._values.shape[0])

    def __call__(self, subset: Sequence[int], /) -> float:
        """Return the coalition value, which is the sum of its members."""
        return float(np.sum(self._values[np.asarray(list(subset), dtype=np.int64)]))


def as_value_function(game: SyntheticGame | AdditiveGame) -> ValueFunction:
    """Return ``game`` typed as a :class:`~dshap.value.ValueFunction`."""
    return game
