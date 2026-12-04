"""Deterministic, whitelisted models for tabular valuation.

The API must never accept an import path or a pickle, so the model surface is a
closed set of names implemented here. Two models are enough to be useful and
small enough to keep the correctness story honest:

* ``ridge`` -- one-vs-rest least-squares classification with an L2 penalty. It
  is closed-form, deterministic, and exercises a real feature-dependent model.
* ``centroid`` -- nearest class centroid. There is no fitting at all, which
  makes it a useful contrast when debugging whether a valuation change came
  from the data or from the model.

Neither model is tuned. Their job is to produce a stable validation score for a
coalition, not to win a leaderboard.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

ModelKind = Literal["ridge", "centroid"]

AVAILABLE_MODELS: tuple[ModelKind, ...] = ("ridge", "centroid")


class ModelError(ValueError):
    """Raised for an unknown model name or malformed training data."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """A whitelisted model and its one hyperparameter."""

    kind: ModelKind = "ridge"
    alpha: float = 1.0
    """L2 penalty for ``ridge``; ignored by ``centroid``."""

    def __post_init__(self) -> None:
        if self.kind not in AVAILABLE_MODELS:
            raise ModelError(f"unknown model {self.kind!r}; choose from {AVAILABLE_MODELS}")
        if not np.isfinite(self.alpha) or self.alpha <= 0.0:
            raise ModelError(f"alpha must be finite and positive, got {self.alpha}")

    @classmethod
    def from_name(cls, name: str, *, alpha: float = 1.0) -> ModelSpec:
        """Resolve a model name, rejecting anything outside the whitelist."""
        if name not in AVAILABLE_MODELS:
            raise ModelError(f"unknown model {name!r}; choose from {AVAILABLE_MODELS}")
        return cls(kind=name, alpha=alpha)


def _one_hot(labels: npt.NDArray[np.int64], n_classes: int) -> npt.NDArray[np.float64]:
    encoded = np.zeros((labels.shape[0], n_classes), dtype=np.float64)
    valid = (labels >= 0) & (labels < n_classes)
    encoded[np.arange(labels.shape[0])[valid], labels[valid]] = 1.0
    return encoded


def _ridge_scores(
    features: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    queries: npt.NDArray[np.float64],
    spec: ModelSpec,
    n_classes: int,
) -> npt.NDArray[np.float64]:
    design = np.column_stack((features, np.ones(features.shape[0], dtype=np.float64)))
    targets = _one_hot(labels, n_classes)

    gram = design.T @ design
    penalty = np.zeros_like(gram)
    penalty[np.arange(design.shape[1] - 1), np.arange(design.shape[1] - 1)] = spec.alpha
    gram += penalty

    # ``lstsq`` is used instead of ``solve`` so a rank-deficient subset (for
    # example, one constant feature) still produces a defined answer.
    coefficients, *_ = np.linalg.lstsq(gram, design.T @ targets, rcond=None)
    query_design = np.column_stack((queries, np.ones(queries.shape[0], dtype=np.float64)))
    scores = query_design @ coefficients
    # A class absent from the coalition has a zero target column and therefore a
    # zero score. Zero can beat genuinely negative scores for present classes, so
    # mask absent classes explicitly: a model must not predict a label it has
    # never seen. ``centroid`` gets the same behaviour from its +inf centroids.
    present = np.unique(labels)
    if present.size < n_classes:
        absent = np.ones(n_classes, dtype=bool)
        absent[present] = False
        scores[:, absent] = -np.inf
    return scores


def _centroid_scores(
    features: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int64],
    queries: npt.NDArray[np.float64],
    n_classes: int,
) -> npt.NDArray[np.float64]:
    centroids = np.full((n_classes, features.shape[1]), np.inf, dtype=np.float64)
    for class_index in range(n_classes):
        members = features[labels == class_index]
        if members.shape[0]:
            centroids[class_index] = members.mean(axis=0)

    distance = np.empty((queries.shape[0], n_classes), dtype=np.float64)
    for class_index in range(n_classes):
        delta = queries - centroids[class_index]
        distance[:, class_index] = np.einsum("ij,ij->i", delta, delta)
    # Negated distance so ``argmax`` and its lowest-index tie break apply.
    return -distance


def predict(
    features: npt.ArrayLike,
    labels: npt.ArrayLike,
    queries: npt.ArrayLike,
    spec: ModelSpec,
    *,
    n_classes: int,
) -> npt.NDArray[np.int64]:
    """Fit on ``features``/``labels`` and predict every query row.

    Args:
        features: Training features, shape ``(n, d)``.
        labels: Training labels, shape ``(n,)``.
        queries: Query features, shape ``(m, d)``.
        spec: Whitelisted model specification.
        n_classes: Number of classes in the *full* training set. Passing the
            full count keeps the output space fixed when a coalition happens to
            miss a class.

    Returns:
        Predicted class indices, shape ``(m,)``.

    Raises:
        ModelError: On empty or mismatched inputs.
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    q = np.asarray(queries, dtype=np.float64)
    if x.ndim != 2 or q.ndim != 2 or x.shape[1] != q.shape[1]:
        raise ModelError("features and queries must be 2-D with matching dimensions")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ModelError("labels must be 1-D and match the number of feature rows")
    if x.shape[0] == 0:
        raise ModelError("cannot fit a model on an empty coalition")
    if n_classes < 1:
        raise ModelError(f"n_classes must be positive, got {n_classes}")
    if int(np.min(y)) < 0 or int(np.max(y)) >= n_classes:
        raise ModelError(f"labels must be in [0, {n_classes})")

    if spec.kind == "ridge":
        scores = _ridge_scores(x, y, q, spec, n_classes)
    else:
        scores = _centroid_scores(x, y, q, n_classes)
    predictions: npt.NDArray[np.int64] = np.asarray(np.argmax(scores, axis=1), dtype=np.int64)
    return predictions


def accuracy(
    features: npt.ArrayLike,
    labels: npt.ArrayLike,
    queries: npt.ArrayLike,
    query_labels: npt.ArrayLike,
    spec: ModelSpec,
    *,
    n_classes: int,
) -> float:
    """Return validation accuracy for one coalition."""
    y_query = np.asarray(query_labels, dtype=np.int64)
    predictions = predict(features, labels, queries, spec, n_classes=n_classes)
    if predictions.shape[0] != y_query.shape[0]:
        raise ModelError("prediction count does not match the query labels")
    return float(np.mean(predictions == y_query))


@dataclass(frozen=True, slots=True)
class TabularTask:
    """A :class:`~dshap.value.ValueFunction` over the rows of a tabular dataset.

    The empty coalition is defined as accuracy ``0.0``. That is a real score,
    not a placeholder: a model with no training data can only guess, and this
    engine refuses to pretend the guess is a fitted model.
    """

    features: npt.NDArray[np.float64]
    labels: npt.NDArray[np.int64]
    validation_features: npt.NDArray[np.float64]
    validation_labels: npt.NDArray[np.int64]
    model: ModelSpec
    n_classes: int

    def __post_init__(self) -> None:
        if self.features.ndim != 2 or self.validation_features.ndim != 2:
            raise ModelError("features and validation_features must be 2-D")
        if self.features.shape[1] != self.validation_features.shape[1]:
            raise ModelError("training and validation feature dimensions differ")
        if self.labels.shape[0] != self.features.shape[0]:
            raise ModelError("labels must match the number of training rows")
        if self.validation_labels.shape[0] != self.validation_features.shape[0]:
            raise ModelError("validation labels must match the validation rows")
        if self.n_classes < 1:
            raise ModelError("n_classes must be positive")

    @property
    def n(self) -> int:
        """Number of training rows."""
        return int(self.features.shape[0])

    def __call__(self, subset: npt.ArrayLike, /) -> float:
        """Return validation accuracy after training on ``subset``."""
        indices = np.asarray(subset, dtype=np.int64)
        if indices.size == 0:
            return 0.0
        if indices.ndim != 1:
            raise ModelError("subset must be one-dimensional")
        if np.any(indices < 0) or np.any(indices >= self.n):
            raise ModelError("subset contains an index outside the training set")
        return accuracy(
            self.features[indices],
            self.labels[indices],
            self.validation_features,
            self.validation_labels,
            self.model,
            n_classes=self.n_classes,
        )
