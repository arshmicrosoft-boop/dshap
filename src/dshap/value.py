"""The value-function contract shared by every valuation engine.

A *value function* is a cooperative game: it maps an arbitrary subset of dataset
indices to a scalar score. The engine never touches the data itself, which is
what lets one driver serve a scikit-learn model, a KNN classifier and a
synthetic test game without special cases.

Contract for implementers:

* The call must be **order-insensitive**. ``nu([2, 0])`` and ``nu([0, 2])`` must
  agree, because the engine hands over subsets in the order it happened to scan
  them.
* ``nu(())`` must return the empty-coalition value. The engine asks for it
  explicitly rather than assuming zero.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

Indices = Sequence[int]


@runtime_checkable
class ValueFunction(Protocol):
    """A cooperative game over dataset indices."""

    def __call__(self, subset: Indices, /) -> float:
        """Return the validation score achieved by training on ``subset``."""
        ...


@runtime_checkable
class ValueCache(Protocol):
    """Storage for previously evaluated coalitions."""

    def get(self, key: bytes, /) -> float | None:
        """Return the cached value for ``key``, or ``None``."""
        ...

    def put(self, key: bytes, value: float, /) -> None:
        """Store ``value`` under ``key``."""
        ...


def subset_key(subset: Indices) -> bytes:
    """Return a canonical cache key for ``subset``.

    The encoding is sorted, little-endian ``int64`` so the same coalition always
    produces the same bytes -- across platforms and dict insertion orders.
    """
    indices = np.sort(np.asarray(subset, dtype=np.int64))
    return indices.astype("<i8", copy=False).tobytes()


class DictCache:
    """In-process :class:`ValueCache`.

    Process-local and cheap; :class:`dshap.cache.SqliteValueCache` is the durable
    variant that survives restarts.
    """

    __slots__ = ("_values", "hits", "misses")

    def __init__(self) -> None:
        self._values: dict[bytes, float] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: bytes, /) -> float | None:
        """Return the cached value for ``key``, or ``None``."""
        value = self._values.get(key)
        if value is None:
            self.misses += 1
        else:
            self.hits += 1
        return value

    def put(self, key: bytes, value: float, /) -> None:
        """Store ``value`` under ``key``."""
        self._values[key] = value

    def __len__(self) -> int:
        """Return the number of cached coalitions."""
        return len(self._values)


class CachedValueFunction:
    """Memoise any :class:`ValueFunction` behind a :class:`ValueCache`."""

    __slots__ = ("_cache", "_nu")

    def __init__(self, nu: ValueFunction, cache: ValueCache, /) -> None:
        self._nu = nu
        self._cache = cache

    def __call__(self, subset: Indices, /) -> float:
        """Return the cached score for ``subset``, computing it if absent."""
        key = subset_key(subset)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        value = float(self._nu(subset))
        self._cache.put(key, value)
        return value
