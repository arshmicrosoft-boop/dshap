"""Content-addressed cache for coalition values.

Retraining on a coalition is the only expensive operation in the engine, and
permutation sampling revisits coalitions constantly (there are only ``2**n`` of
them). The cache key is therefore not "the subset" but "this exact configuration
on this exact subset": the namespace digest folds in the value-function identity,
so two different models can share one database without contaminating each other.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS coalition_values (
    hash       BLOB PRIMARY KEY,
    value      REAL NOT NULL,
    created_at REAL NOT NULL
)
"""


class SqliteValueCache:
    """SQLite-backed :class:`~dshap.value.ValueCache`.

    Commits are batched (``commit_every``) because WAL fsync per coalition would
    dominate runtime. The write lock exists because the API server may share one
    cache between threads.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        namespace: str = "",
        commit_every: int = 256,
        timeout: float = 5.0,
    ) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False, timeout=timeout)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(_SCHEMA)
        self._conn.commit()
        self._namespace = hashlib.sha256(namespace.encode("utf-8")).digest()
        self.hits = 0
        self.misses = 0
        self._dirty = 0
        self._commit_every = max(1, commit_every)
        self._lock = threading.RLock()

    @property
    def path(self) -> Path:
        """Location of the backing database."""
        return self._path

    def _key(self, key: bytes) -> bytes:
        return hashlib.sha256(self._namespace + key).digest()

    def get(self, key: bytes, /) -> float | None:
        """Return the cached value for ``key``, or ``None``."""
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM coalition_values WHERE hash = ?", (self._key(key),)
            ).fetchone()
            if row is None:
                self.misses += 1
                return None
            self.hits += 1
            return float(row[0])

    def put(self, key: bytes, value: float, /) -> None:
        """Store ``value`` under ``key``."""
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO coalition_values "
                "(hash, value, created_at) VALUES (?, ?, ?)",
                (self._key(key), float(value), time.time()),
            )
            self._dirty += 1
            if self._dirty >= self._commit_every:
                self._conn.commit()
                self._dirty = 0

    def flush(self) -> None:
        """Commit pending writes."""
        with self._lock:
            self._conn.commit()
            self._dirty = 0

    def close(self) -> None:
        """Commit and close the database."""
        with self._lock:
            self.flush()
            self._conn.close()

    def __enter__(self) -> SqliteValueCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __len__(self) -> int:
        """Number of cached coalitions in the database, across all namespaces.

        The namespace is folded into each row's hash, so rows from different
        namespaces share one table and cannot be counted separately without
        storing the namespace alongside them. This is a size diagnostic, not a
        per-namespace statistic.
        """
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM coalition_values").fetchone()
            return int(row[0]) if row is not None else 0

    def stats(self) -> dict[str, float]:
        """Return cache counters, including the hit rate."""
        total = self.hits + self.misses
        return {
            "entries": float(len(self)),
            "hits": float(self.hits),
            "misses": float(self.misses),
            "hit_rate": (self.hits / total) if total else 0.0,
        }

    def prune(self, *, older_than_seconds: float) -> int:
        """Delete entries older than ``older_than_seconds``; return how many."""
        cutoff = time.time() - older_than_seconds
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM coalition_values WHERE created_at < ?", (cutoff,)
            )
            self._conn.commit()
            return int(cursor.rowcount)
