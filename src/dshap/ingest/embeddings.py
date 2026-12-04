"""Embedding ingestion for the KNN-Shapley path.

An embedding row's identity is the SHA-256 of ``(label, float64 vector bytes)``
in little-endian order. Vectors are stored as float64 regardless of the input
dtype, so a ``.npy`` written as float32 and one written as float64 from the same
model produce the same row identity only if their float64 expansions agree.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt


class EmbeddingError(ValueError):
    """Raised when embeddings and labels cannot be paired unambiguously."""


@dataclass(frozen=True, slots=True)
class EmbeddingData:
    """Embeddings plus labels, ids and content hashes."""

    vectors: npt.NDArray[np.float64]
    """Shape ``(n, d)``."""

    labels: npt.NDArray[np.int64]
    """Labels encoded in sorted unique order."""

    label_names: tuple[str, ...]
    """Original label strings, indexed by encoded value."""

    row_ids: tuple[str, ...]
    """Stable row identifiers."""

    row_sha256: tuple[str, ...]
    """Content hash per row."""

    @property
    def n(self) -> int:
        """Number of rows."""
        return int(self.vectors.shape[0])

    @property
    def dim(self) -> int:
        """Embedding dimension."""
        return int(self.vectors.shape[1])

    def take(self, indices: npt.ArrayLike) -> EmbeddingData:
        """Return the rows at ``indices``, preserving ids and hashes."""
        chosen = np.asarray(indices, dtype=np.int64)
        return EmbeddingData(
            vectors=self.vectors[chosen],
            labels=self.labels[chosen],
            label_names=self.label_names,
            row_ids=tuple(self.row_ids[int(index)] for index in chosen),
            row_sha256=tuple(self.row_sha256[int(index)] for index in chosen),
        )


def _read_labels(path: Path) -> list[str]:
    if path.suffix.lower() == ".npy":
        raw = np.load(path, allow_pickle=False)
        if raw.ndim != 1:
            raise EmbeddingError(f"labels {path} must be 1-D, got shape {raw.shape}")
        return [str(value) for value in raw.tolist()]
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line]


def read_embeddings(vectors_path: str | Path, labels_path: str | Path) -> EmbeddingData:
    """Load an embedding matrix and its labels.

    Args:
        vectors_path: ``.npy`` file of shape ``(n, d)``.
        labels_path: ``.npy`` array or a text file with one label per line.

    Returns:
        The paired data with stable ids and content hashes.

    Raises:
        EmbeddingError: On unreadable arrays, a shape mismatch, or a row count
            mismatch between vectors and labels.
    """
    vectors = np.load(Path(vectors_path), allow_pickle=False)
    if vectors.ndim != 2:
        raise EmbeddingError(f"vectors {vectors_path} must be 2-D, got shape {vectors.shape}")
    if vectors.shape[0] < 2:
        raise EmbeddingError(
            f"vectors {vectors_path} has {vectors.shape[0]} rows; at least 2 are required"
        )
    if vectors.shape[1] < 1:
        raise EmbeddingError(f"vectors {vectors_path} must have at least one feature")
    raw_labels = np.array(_read_labels(Path(labels_path)), dtype=object)
    if raw_labels.shape[0] != vectors.shape[0]:
        raise EmbeddingError(f"{vectors.shape[0]} vectors but {raw_labels.shape[0]} labels")

    numeric = np.asarray(vectors, dtype=np.float64)
    if not np.all(np.isfinite(numeric)):
        raise EmbeddingError("embeddings contain non-finite values")

    names = tuple(sorted({str(value) for value in raw_labels.tolist()}))
    lookup = {name: position for position, name in enumerate(names)}
    labels = np.array([lookup[str(value)] for value in raw_labels.tolist()], dtype=np.int64)

    hashes: list[str] = []
    for index in range(numeric.shape[0]):
        digest = hashlib.sha256()
        digest.update(str(raw_labels[index]).encode("utf-8"))
        digest.update(b"\x00")
        digest.update(np.ascontiguousarray(numeric[index], dtype="<f8").tobytes())
        hashes.append(digest.hexdigest())

    return EmbeddingData(
        vectors=numeric,
        labels=labels,
        label_names=names,
        row_ids=tuple(f"row-{index:06d}" for index in range(numeric.shape[0])),
        row_sha256=tuple(hashes),
    )


def train_validation_split_embeddings(
    data: EmbeddingData,
    *,
    validation_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[EmbeddingData, EmbeddingData]:
    """Split embeddings into train and validation subsets deterministically."""
    if not 0.0 < validation_fraction < 1.0:
        raise EmbeddingError(f"validation_fraction must be in (0, 1), got {validation_fraction}")
    n = data.n
    if n < 2:
        raise EmbeddingError(f"at least 2 rows are required, got {n}")
    validation_size = round(n * validation_fraction)
    validation_size = min(max(validation_size, 1), n - 1)

    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    validation = np.sort(order[:validation_size])
    training = np.sort(order[validation_size:])
    return data.take(training), data.take(validation)
