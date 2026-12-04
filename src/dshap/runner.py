"""Deterministic execution of permutations, with checkpoints.

Two invariants drive this module:

1. **Worker count is not a mathematical parameter.** Workers compute
   per-permutation marginals and ship them back; the parent applies Welford's
   recurrence in ascending permutation index. So ``workers=1`` and
   ``workers=12`` produce bit-identical output, and a resumed run reproduces an
   uninterrupted one exactly.
2. **A crash costs at most the permutations in flight.** Records are appended to
   a fixed-size binary log, and a torn final record is detected by length.

The price of (1) is that per-permutation marginals cross the process boundary
(``8 * n`` bytes each). TMC is for games of hundreds to thousands of players,
where that is affordable; the KNN engine, which handles millions, does not use
this path.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from dshap.permutation import (
    Truncation,
    draw_permutation,
    permutation_rng,
    scan_permutation,
)
from dshap.value import ValueFunction

_RECORD_HEADER_BYTES = 32
_MAGIC = b"DSHCK1\x00\x00"
_FILE_HEADER_BYTES = len(_MAGIC) + 8


@dataclass(frozen=True, slots=True)
class PermutationSample:
    """One completed permutation, as transferred between workers and parent."""

    index: int
    marginals: npt.NDArray[np.float64]
    truncated: bool
    prefix_len: int


class Checkpoint:
    """Append-only log of per-permutation marginals.

    Record layout: ``int64 k``, ``int64 n``, ``int64 truncated``,
    ``int64 prefix_len``, then ``n`` little-endian float64 marginals. A short
    trailing record is discarded on load, which is exactly what a killed process
    leaves behind.
    """

    def __init__(self, path: str | Path, n: int) -> None:
        if n < 1:
            raise ValueError(f"n must be positive, got {n}")
        self._path = Path(path)
        self._n = n
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    def _ensure_header(self) -> None:
        """Write the magic + game size header for a new checkpoint file."""
        if self._path.exists() and self._path.stat().st_size > 0:
            return
        with self._path.open("wb") as handle:
            handle.write(_MAGIC + np.array([self._n], dtype="<i8").tobytes())

    @property
    def path(self) -> Path:
        """Location of the checkpoint log."""
        return self._path

    def record_size(self) -> int:
        """Total bytes per record."""
        return _RECORD_HEADER_BYTES + 8 * self._n

    def load(self) -> dict[int, PermutationSample]:
        """Return every complete record, keyed by permutation index."""
        if not self._path.exists():
            return {}
        raw = self._path.read_bytes()
        if len(raw) < _FILE_HEADER_BYTES or raw[: len(_MAGIC)] != _MAGIC:
            raise ValueError(f"{self._path} is not a dshap checkpoint")
        recorded_n = int(np.frombuffer(raw, dtype="<i8", count=1, offset=len(_MAGIC))[0])
        if recorded_n != self._n:
            raise ValueError(
                f"checkpoint {self._path} was written for n={recorded_n}, not n={self._n}"
            )
        body = raw[_FILE_HEADER_BYTES:]
        size = self.record_size()
        complete = len(body) // size
        valid_bytes = _FILE_HEADER_BYTES + complete * size
        if len(raw) != valid_bytes:
            # A killed process can leave a partial record. Drop it now: appending
            # after a partial tail would misalign every later record, and the
            # next load would silently decode garbage as marginals.
            with self._path.open("r+b") as handle:
                handle.truncate(valid_bytes)
        out: dict[int, PermutationSample] = {}
        for position in range(complete):
            offset = position * size
            header = np.frombuffer(body, dtype="<i8", count=4, offset=offset)
            index = int(header[0])
            prefix_len = int(header[3])
            if index < 0:
                raise ValueError(f"{self._path} contains a negative permutation index")
            if index in out:
                raise ValueError(f"{self._path} contains duplicate permutation {index}")
            if not 0 <= prefix_len <= self._n:
                raise ValueError(f"{self._path} has prefix_len {prefix_len} outside [0, {self._n}]")
            values = np.frombuffer(
                body, dtype="<f8", count=self._n, offset=offset + _RECORD_HEADER_BYTES
            )
            out[index] = PermutationSample(
                index=index,
                marginals=values.astype(np.float64, copy=True),
                truncated=bool(int(header[2])),
                prefix_len=prefix_len,
            )
        return out

    def append(self, sample: PermutationSample, *, sync: bool = False) -> None:
        """Append one record. ``sync`` forces the bytes to disk."""
        if sample.marginals.shape != (self._n,):
            raise ValueError(f"expected {self._n} marginals, got shape {sample.marginals.shape}")
        header = np.array(
            [sample.index, self._n, int(sample.truncated), sample.prefix_len],
            dtype="<i8",
        ).tobytes()
        body = np.ascontiguousarray(sample.marginals, dtype="<f8").tobytes()
        with self._path.open("ab") as handle:
            handle.write(header + body)
            if sync:
                handle.flush()
                os.fsync(handle.fileno())


def _init_worker(
    nu: ValueFunction,
    n: int,
    nu_empty: float,
    nu_full: float,
    truncation: Truncation,
) -> None:
    global _WORKER
    _WORKER = (nu, n, nu_empty, nu_full, truncation)


_WORKER: tuple[ValueFunction, int, float, float, Truncation] | None = None


def _run_chunk(payload: tuple[int, list[int]]) -> list[PermutationSample]:
    seed, indices = payload
    if _WORKER is None:  # pragma: no cover - impossible when used via the pool
        raise RuntimeError("worker was not initialised")
    nu, n, nu_empty, nu_full, truncation = _WORKER
    samples: list[PermutationSample] = []
    for index in indices:
        rng = permutation_rng(seed, index)
        order = draw_permutation(n, rng)
        scanned = scan_permutation(
            order,
            nu,
            nu_empty=nu_empty,
            nu_full=nu_full,
            truncation=truncation,
        )
        samples.append(
            PermutationSample(
                index=index,
                marginals=scanned.marginals,
                truncated=scanned.truncated,
                prefix_len=scanned.prefix_len,
            )
        )
    return samples


def iter_serial(
    nu: ValueFunction,
    n: int,
    *,
    seed: int,
    indices: Iterable[int],
    nu_empty: float,
    nu_full: float,
    truncation: Truncation,
) -> Iterator[PermutationSample]:
    """Scan permutations in this process, in ascending index order."""
    for index in indices:
        rng = permutation_rng(seed, index)
        order = draw_permutation(n, rng)
        scanned = scan_permutation(
            order,
            nu,
            nu_empty=nu_empty,
            nu_full=nu_full,
            truncation=truncation,
        )
        yield PermutationSample(
            index=index,
            marginals=scanned.marginals,
            truncated=scanned.truncated,
            prefix_len=scanned.prefix_len,
        )


def iter_parallel(
    nu: ValueFunction,
    n: int,
    *,
    seed: int,
    indices: list[int],
    nu_empty: float,
    nu_full: float,
    truncation: Truncation,
    workers: int,
    chunk_size: int,
) -> Iterator[PermutationSample]:
    """Scan permutations across processes, yielding in ascending index order.

    ``nu`` must be picklable: each worker receives its own copy through the pool
    initializer. A closure or a live sqlite connection is not.
    """
    if workers < 2:
        raise ValueError(f"parallel execution needs workers >= 2, got {workers}")
    if not indices:
        return
    chunks = [
        (seed, indices[start : start + chunk_size]) for start in range(0, len(indices), chunk_size)
    ]
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(nu, n, nu_empty, nu_full, truncation),
    ) as pool:
        for batch in pool.map(_run_chunk, chunks):
            yield from batch
