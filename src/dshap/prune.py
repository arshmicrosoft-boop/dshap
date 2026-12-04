"""Dataset pruning from a completed valuation.

A Shapley value is a marginal price. A row with a negative value is, on average,
worth more removed than kept. This module turns that statement into a
deterministic artifact: a keep mask, a filtered dataset, and a report that says
exactly how many rows and how much value were removed.

Nothing here guesses. The policy is explicit, ties are broken by ``row_id``, and
the effective threshold is written into the report, so a third party can
reproduce the decision from ``values.json`` plus the recorded policy.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import numpy as np
import numpy.typing as npt

from dshap.results import ValuesTable, write_text_atomic

PrunePolicy = Literal["negative", "bottom-pct", "threshold"]


class PruneError(ValueError):
    """Raised when a pruning policy or dataset cannot be applied unambiguously."""


@dataclass(frozen=True, slots=True)
class PrunePlan:
    """The decision produced by :func:`plan_prune`."""

    keep: npt.NDArray[np.bool_]
    """Boolean mask over the original rows; ``True`` means keep."""

    report: dict[str, object]
    """JSON-compatible description of what was removed and why."""

    def keep_indices(self) -> tuple[int, ...]:
        """Return the kept row positions in ascending order."""
        return tuple(int(index) for index in np.flatnonzero(self.keep))


def _validate_policy(
    *,
    drop_negative: bool,
    drop_bottom_pct: float | None,
    threshold: float | None,
) -> PrunePolicy:
    chosen = [
        drop_negative,
        drop_bottom_pct is not None,
        threshold is not None,
    ]
    if sum(chosen) != 1:
        raise PruneError("choose exactly one of drop_negative, drop_bottom_pct, threshold")
    if drop_bottom_pct is not None:
        if not np.isfinite(drop_bottom_pct) or not 0.0 < drop_bottom_pct < 100.0:
            raise PruneError(f"drop_bottom_pct must be in (0, 100), got {drop_bottom_pct}")
        return "bottom-pct"
    if threshold is not None:
        if not np.isfinite(threshold):
            raise PruneError(f"threshold must be finite, got {threshold}")
        return "threshold"
    return "negative"


def plan_prune(
    table: ValuesTable,
    *,
    drop_negative: bool = False,
    drop_bottom_pct: float | None = None,
    threshold: float | None = None,
) -> PrunePlan:
    """Decide which rows to keep.

    Exactly one policy must be selected:

    * ``drop_negative`` removes every row with ``phi < 0``.
    * ``drop_bottom_pct`` removes exactly ``ceil(n * pct / 100)`` rows, lowest
      ``phi`` first, with ties broken by ``row_id``.
    * ``threshold`` removes every row with ``phi < threshold``.

    Raises:
        PruneError: If the policy is ambiguous, a parameter is invalid, or the
            table is empty.
    """
    policy = _validate_policy(
        drop_negative=drop_negative,
        drop_bottom_pct=drop_bottom_pct,
        threshold=threshold,
    )
    n = table.n
    if n == 0:
        raise PruneError("cannot prune an empty values table")
    if policy == "bottom-pct" and n < 2:
        raise PruneError("bottom-pct pruning requires at least 2 rows")
    phi = np.asarray(table.phi, dtype=np.float64)
    if not np.all(np.isfinite(phi)):
        raise PruneError("values table contains non-finite phi")

    keep = np.ones(n, dtype=bool)
    effective_threshold = 0.0
    if policy == "negative":
        keep = phi >= 0.0
    elif policy == "threshold":
        if threshold is None:  # pragma: no cover - guarded by _validate_policy
            raise PruneError("threshold policy requires a threshold")
        effective_threshold = float(threshold)
        keep = phi >= effective_threshold
    else:
        if drop_bottom_pct is None:  # pragma: no cover - guarded by _validate_policy
            raise PruneError("bottom-pct policy requires drop_bottom_pct")
        drop_count = int(np.ceil(n * drop_bottom_pct / 100.0))
        drop_count = min(max(drop_count, 1), n - 1)
        order = sorted(range(n), key=lambda index: (float(phi[index]), table.row_ids[index]))
        dropped = order[:drop_count]
        keep = np.ones(n, dtype=bool)
        keep[np.asarray(dropped, dtype=np.int64)] = False
        effective_threshold = float(phi[dropped[-1]])

    removed = ~keep
    rows_removed = int(removed.sum())
    rows_kept = int(keep.sum())
    removed_phi = phi[removed]
    report: dict[str, object] = {
        "policy": policy,
        "threshold": effective_threshold,
        "rows_total": n,
        "rows_kept": rows_kept,
        "rows_removed": rows_removed,
        "removed_fraction": rows_removed / n,
        "phi_sum_before": float(phi.sum()),
        "phi_sum_after": float(phi[keep].sum()),
        "value_removed": float(removed_phi.sum()),
        "value_recovered": float(np.maximum(-removed_phi, 0.0).sum()),
    }
    return PrunePlan(keep=keep, report=report)


def filter_values(table: ValuesTable, plan: PrunePlan) -> ValuesTable:
    """Return a new values table containing only the kept rows."""
    if plan.keep.shape[0] != table.n:
        raise PruneError("keep mask length does not match the values table")
    indices = np.flatnonzero(plan.keep)
    metadata = dict(table.metadata)
    metadata["prune"] = dict(plan.report)
    return ValuesTable(
        row_ids=tuple(table.row_ids[int(index)] for index in indices),
        row_sha256=tuple(table.row_sha256[int(index)] for index in indices),
        phi=table.phi[indices],
        stderr=table.stderr[indices],
        metadata=metadata,
    )


def row_position(row_id: str) -> int:
    """Parse the numeric position from a ``row-000123`` identifier."""
    prefix = "row-"
    if not row_id.startswith(prefix):
        raise PruneError(f"row id {row_id!r} does not start with {prefix!r}")
    suffix = row_id[len(prefix) :]
    if not suffix.isdigit():
        raise PruneError(f"row id {row_id!r} has no numeric position")
    return int(suffix)


def _validate_selection(indices: tuple[int, ...], *, name: str) -> None:
    if not indices:
        raise PruneError(f"cannot write {name}: no rows would remain")
    if list(indices) != sorted(set(indices)):
        raise PruneError(f"{name} indices must be unique and ascending")
    if indices[0] < 0:
        raise PruneError(f"{name} index {indices[0]} is negative")


def _validate_indices(indices: tuple[int, ...], n: int, *, name: str) -> None:
    _validate_selection(indices, name=name)
    if indices[-1] >= n:
        raise PruneError(f"{name} index {indices[-1]} is outside [0, {n})")


def _reject_same_path(source: str | Path, destination: str | Path, *, name: str) -> None:
    if Path(source).resolve() == Path(destination).resolve():
        raise PruneError(f"refusing to overwrite the source {name}")


def write_pruned_csv(source: str | Path, destination: str | Path, keep: tuple[int, ...]) -> None:
    """Write a CSV containing the header and the kept data rows.

    ``keep`` contains zero-based data-row positions, matching the
    ``row-000123`` identifiers the loader assigns. Rows are streamed, so memory
    does not grow with the source file. Quoting may be normalised by the CSV
    writer; parsed record identity is unchanged.
    """
    source_path = Path(source)
    destination_path = Path(destination)
    _reject_same_path(source_path, destination_path, name="csv")
    _validate_selection(keep, name="csv")

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with (
            source_path.open("r", encoding="utf-8", newline="") as source_handle,
            NamedTemporaryFile(
                "w",
                encoding="utf-8",
                newline="",
                dir=destination_path.parent,
                prefix=f"{destination_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_handle,
        ):
            temporary = Path(temporary_handle.name)
            reader = csv.reader(source_handle)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise PruneError(f"{source_path} is empty") from exc
            writer = csv.writer(temporary_handle)
            writer.writerow(header)

            wanted = iter(keep)
            next_index = next(wanted)
            total = 0
            for index, row in enumerate(reader):
                total = index + 1
                if index == next_index:
                    writer.writerow(row)
                    next_index = next(wanted, -1)
            if next_index != -1:
                raise PruneError(f"csv index {next_index} is outside [0, {total})")
        temporary.replace(destination_path)
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _read_label_array(path: Path) -> npt.NDArray[np.str_]:
    if path.suffix.lower() == ".npy":
        try:
            raw = np.load(path, allow_pickle=False)
        except ValueError as exc:
            raise PruneError(f"cannot read labels {path}: {exc}") from exc
        if raw.ndim != 1:
            raise PruneError(f"labels {path} must be 1-D, got shape {raw.shape}")
        return np.asarray(raw, dtype=np.str_)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return np.asarray([line for line in lines if line], dtype=np.str_)


def write_pruned_embeddings(
    vectors_source: str | Path,
    labels_source: str | Path,
    vectors_destination: str | Path,
    labels_destination: str | Path,
    keep: tuple[int, ...],
) -> None:
    """Write filtered ``.npy`` vectors and labels.

    The label file keeps its original container: ``.npy`` stays ``.npy``, and a
    text file is written one label per line.
    """
    vectors_path = Path(vectors_source)
    labels_path = Path(labels_source)
    vectors_out = Path(vectors_destination)
    labels_out = Path(labels_destination)
    inputs = (vectors_path.resolve(), labels_path.resolve())
    if vectors_out.resolve() in inputs or labels_out.resolve() in inputs:
        raise PruneError("refusing to overwrite an embedding source file")
    if vectors_out.resolve() == labels_out.resolve():
        raise PruneError("vectors and labels destinations must differ")

    try:
        vectors = np.load(vectors_path, mmap_mode="r", allow_pickle=False)
    except ValueError as exc:
        raise PruneError(f"cannot read vectors {vectors_path}: {exc}") from exc
    if vectors.ndim != 2:
        raise PruneError(f"vectors {vectors_path} must be 2-D, got shape {vectors.shape}")
    labels = _read_label_array(labels_path)
    if labels.shape[0] != vectors.shape[0]:
        raise PruneError(f"{vectors.shape[0]} vectors but {labels.shape[0]} labels")
    _validate_indices(keep, int(vectors.shape[0]), name="embeddings")

    indices = np.asarray(keep, dtype=np.int64)
    vectors_out.parent.mkdir(parents=True, exist_ok=True)
    labels_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(vectors_out, vectors[indices])
    if labels_out.suffix.lower() == ".npy":
        np.save(labels_out, labels[indices])
    else:
        labels_out.write_text(
            "\n".join(str(value) for value in labels[indices]) + "\n", encoding="utf-8"
        )


def write_prune_report(path: str | Path, report: dict[str, object]) -> None:
    """Write a canonical, sorted JSON report."""
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    write_text_atomic(path, text + "\n")
