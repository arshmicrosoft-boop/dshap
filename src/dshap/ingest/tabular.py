"""CSV ingestion with stable row identity.

Limits are stated rather than hidden: the loader requires numeric feature
columns and one label column, and rejects anything it cannot parse with the row
number attached. There is no silent ``NaN`` filling, because imputing a value
silently would change the game being valued.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from dshap.ingest.hashing import record_sha256


class IngestError(ValueError):
    """Raised when an input dataset cannot be loaded unambiguously."""


@dataclass(frozen=True, slots=True)
class TabularData:
    """A labelled tabular dataset with per-row provenance."""

    features: npt.NDArray[np.float64]
    """Feature matrix, shape ``(n, d)``."""

    labels: npt.NDArray[np.int64]
    """Labels encoded as integers in sorted unique-label order."""

    label_names: tuple[str, ...]
    """Original label strings, indexed by encoded value."""

    feature_names: tuple[str, ...]
    """Feature column names, in matrix order."""

    row_ids: tuple[str, ...]
    """Stable row identifiers, ``row-000000`` style."""

    row_sha256: tuple[str, ...]
    """Canonical record hash per row."""

    @property
    def n(self) -> int:
        """Number of rows."""
        return int(self.features.shape[0])

    @property
    def dim(self) -> int:
        """Number of features."""
        return int(self.features.shape[1])

    def take(self, indices: npt.ArrayLike) -> TabularData:
        """Return the rows at ``indices``, preserving ids and hashes."""
        chosen = np.asarray(indices, dtype=np.int64)
        return TabularData(
            features=self.features[chosen],
            labels=self.labels[chosen],
            label_names=self.label_names,
            feature_names=self.feature_names,
            row_ids=tuple(self.row_ids[int(index)] for index in chosen),
            row_sha256=tuple(self.row_sha256[int(index)] for index in chosen),
        )


def _encode_labels(raw: list[str]) -> tuple[npt.NDArray[np.int64], tuple[str, ...]]:
    names = tuple(sorted(set(raw)))
    lookup = {name: position for position, name in enumerate(names)}
    return np.array([lookup[value] for value in raw], dtype=np.int64), names


def read_csv(
    path: str | Path,
    *,
    label_column: str,
    feature_columns: list[str] | None = None,
) -> TabularData:
    """Load a CSV into arrays plus per-row canonical hashes.

    Args:
        path: CSV file with a header row.
        label_column: Column holding the target.
        feature_columns: Explicit feature columns, or ``None`` for every other
            column in file order.

    Returns:
        The dataset with stable row ids and record hashes.

    Raises:
        IngestError: On a missing column, an unparsable number, or too few rows.
    """
    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise IngestError(f"{source} has no header row")
        headers = list(reader.fieldnames)
        if len(set(headers)) != len(headers):
            raise IngestError(f"{source} has duplicate column names: {headers}")
        if label_column not in headers:
            raise IngestError(f"label column {label_column!r} not in {headers}")

        if feature_columns is not None and not feature_columns:
            raise IngestError("feature_columns must not be empty")
        features_used = feature_columns or [name for name in headers if name != label_column]
        if label_column in features_used:
            raise IngestError("the label column cannot also be a feature")
        missing = [name for name in features_used if name not in headers]
        if missing:
            raise IngestError(f"feature columns not found: {missing}")
        if not features_used:
            raise IngestError("at least one feature column is required")

        rows: list[list[float]] = []
        raw_labels: list[str] = []
        hashes: list[str] = []
        for line_number, record in enumerate(reader, start=2):
            if record.get(None) is not None:
                raise IngestError(f"{source}:{line_number}: too many fields in row")
            missing_values = [name for name in headers if record.get(name) is None]
            if missing_values:
                raise IngestError(
                    f"{source}:{line_number}: missing value for {missing_values[0]!r}"
                )
            values: list[float] = []
            for name in features_used:
                try:
                    value = float(record[name])
                except (TypeError, ValueError) as exc:
                    raise IngestError(
                        f"{source}:{line_number}: non-numeric feature value for {name!r}"
                    ) from exc
                if not np.isfinite(value):
                    raise IngestError(
                        f"{source}:{line_number}: non-finite feature value for {name!r}"
                    )
                values.append(value)
            rows.append(values)
            raw_labels.append(str(record[label_column]))
            hashes.append(record_sha256({name: str(record[name]) for name in headers}))

    if len(rows) < 2:
        raise IngestError(f"{source} has {len(rows)} data rows; at least 2 are required")

    features = np.asarray(rows, dtype=np.float64)
    labels, label_names = _encode_labels(raw_labels)
    return TabularData(
        features=features,
        labels=labels,
        label_names=label_names,
        feature_names=tuple(features_used),
        row_ids=tuple(f"row-{index:06d}" for index in range(features.shape[0])),
        row_sha256=tuple(hashes),
    )


def train_validation_split(
    data: TabularData,
    *,
    validation_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[TabularData, TabularData]:
    """Split into train/validation deterministically from ``seed``.

    The split is a permutation of row positions, not a stratified one; that is
    stated here because class balance materially changes valuation numbers.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise IngestError(f"validation_fraction must be in (0, 1), got {validation_fraction}")
    n = data.n
    validation_size = round(n * validation_fraction)
    validation_size = min(max(validation_size, 1), n - 1)

    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    validation = np.sort(order[:validation_size])
    training = np.sort(order[validation_size:])
    return data.take(training), data.take(validation)
