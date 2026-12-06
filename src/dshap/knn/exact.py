"""Exact KNN-Shapley values in O(N log N) per query.

Implements Theorem 1 of Jia et al. (2019), "Efficient Task-Specific Data
Valuation for Nearest Neighbor Algorithms" (arXiv:1908.08619, Section 3.1).

Utility (their equation 5):

    nu(S) = (1/K) * sum_{k=1}^{min(K, |S|)} 1[ y_{alpha_k(S)} = y_test ]

The denominator is ``K`` unconditionally -- not ``min(K, |S|)``. That is what
lets marginal contributions telescope into the backward recurrence:

    s_{alpha_N} = 1[y_{alpha_N} = y_test] / N
    s_{alpha_i} = s_{alpha_{i+1}}
                + (1[y_{alpha_i}=y_test] - 1[y_{alpha_{i+1}}=y_test]) / K * min(K,i)/i

Two implementation facts worth knowing:

1. With ``N < K`` no point ever leaves the neighbourhood, ``nu`` becomes
   additive and the exact answer is the closed form ``phi_i = 1[y_i=y_test]/K``.
   The recurrence is *wrong* there (it violates efficiency), so we branch.
2. The recurrence is a reverse cumulative sum of
   ``(ind_i - ind_{i+1}) * min(K,i)/i/K``, so it is evaluated with one
   ``np.cumsum`` over the whole sorted batch instead of a Python loop over N.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Union

import numpy as np
import numpy.typing as npt

Precision = Literal["float32", "float64"]

DEFAULT_MEMORY_BUDGET = 1_500_000_000

# Bytes per (training row x query) held simultaneously at peak, excluding the
# similarity dtype itself: int64 argsort + int32 gather order + bool indicator,
# then three float64 buffers (difference, reverse cumsum, values).
_BYTES_PER_CELL = 12 + 1 + 24


class KNNShapleyError(ValueError):
    """Raised for malformed inputs to the KNN engine."""


# Utility kernels for non-classification targets (regression, perplexity,
# RLHF rewards, TRAK scores) and their parsers. ``discrete`` reproduces the
# classic Jia et al. indicator; every other kernel treats the targets as
# floats and computes a bounded per-neighbour utility u(y_train, y_query).
Utility = Union[str, Callable[["np.ndarray", float], "np.ndarray"]]


def _utility_vector(kernel: Utility, y_train: "np.ndarray", y_query: float) -> "np.ndarray":
    """Utility of every row of ``y_train`` against scalar query target."""
    if callable(kernel):
        values = np.asarray(kernel(y_train, y_query), dtype=np.float64)
        if values.shape != y_train.shape:
            raise KNNShapleyError(
                f"utility callable returned shape {values.shape}, expected {y_train.shape}"
            )
        return values
    spec = str(kernel).strip().lower()
    if spec in ("discrete", "indicator", "match"):
        return (y_train == y_query).astype(np.float64)
    if spec.startswith("l1:"):
        scale = float(spec.split(":", 1)[1])
        if not np.isfinite(scale) or scale <= 0.0:
            raise KNNShapleyError(f"l1 kernel scale must be positive and finite, got {scale}")
        return np.maximum(0.0, 1.0 - np.abs(y_train - y_query) / scale)
    if spec.startswith("rbf:"):
        gamma = float(spec.split(":", 1)[1])
        if not np.isfinite(gamma) or gamma <= 0.0:
            raise KNNShapleyError(f"rbf kernel gamma must be positive and finite, got {gamma}")
        return np.exp(-gamma * (y_train - y_query) ** 2)
    if spec in ("direct", "directscore", "score"):
        return y_train.astype(np.float64, copy=True)
    raise KNNShapleyError(f"unknown utility kernel {kernel!r}")


def _utility_name(utility: Utility) -> str:
    if callable(utility):
        return f"callable:{getattr(utility, '__name__', 'anonymous')}"
    return str(utility)


def _targets(values: npt.ArrayLike, name: str, utility: Utility) -> npt.NDArray[np.float64]:
    """Coerce targets to float64 for non-discrete kernels."""
    value = np.asarray(values, dtype=np.float64)
    if value.ndim != 1:
        raise KNNShapleyError(f"{name} must be 1-D, got shape {value.shape}")
    if not np.all(np.isfinite(value)):
        raise KNNShapleyError(f"{name} contains non-finite values")
    return value


def _apply_sybil_discount(
    order: "np.ndarray",
    distance: "np.ndarray",
    x: "np.ndarray",
    eps: float,
    stack: "np.ndarray",
) -> None:
    """Scale cluster members' contributions by 1/cluster_size, in place.

    ``order``/``distance`` are ``(n, batch)`` sorted per column; ``stack`` is the
    per-neighbour contribution matrix ``(n, batch)``. Clusters are groups of
    consecutive (distance-ordered) neighbours within euclidean distance ``eps``
    of the cluster's nearest member. Cloning a row c times then yields zero
    net extra payout: the clone shares one slice.
    """
    n, batch = order.shape
    for qi in range(batch):
        i = 0
        while i < n:
            anchor_idx = int(order[i, qi])
            anchor_row = x[anchor_idx]
            anchor_dist = float(np.sqrt(max(distance[i, qi], 0.0)))
            j = i + 1
            while j < n:
                if float(np.sqrt(max(distance[j, qi], 0.0))) > anchor_dist + eps:
                    break
                cand = x[int(order[j, qi])]
                diff = cand - anchor_row
                if float(np.sqrt(np.dot(diff, diff))) <= eps:
                    j += 1
                else:
                    break
            if j - i > 1:
                stack[i:j, qi] /= float(j - i)
            i = j


@dataclass(frozen=True, slots=True)
class KNNShapleyResult:
    """Exact KNN-Shapley values averaged over the query set."""

    phi: npt.NDArray[np.float64]
    """Average Shapley value per training row, shape ``(N,)``."""

    n: int
    """Number of training rows."""

    n_queries: int
    """Number of queries the average is taken over."""

    k: int
    """Neighbourhood size."""

    query_batch_size: int
    """Queries processed per batch; part of the run configuration."""

    estimated_peak_bytes: int
    """Projected peak allocation, from the batch size and element count."""

    branch: Literal["recurrence", "additive"]
    """``additive`` when ``N < K`` and the closed form applies."""

    nu_full: float
    """Mean utility of the full training set over the queries; ``nu(())`` is 0."""

    utility: str = "discrete"
    """Which utility kernel produced the values (e.g. ``discrete``, ``l1:0.5``)."""


def _as_2d(array: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    value = np.asarray(array)
    if value.ndim != 2:
        raise KNNShapleyError(f"{name} must be 2-D (rows x features), got shape {value.shape}")
    if value.shape[1] < 1:
        raise KNNShapleyError(f"{name} must have at least one feature")
    if not np.all(np.isfinite(value)):
        raise KNNShapleyError(f"{name} contains non-finite values")
    return value


def _labels(array: npt.ArrayLike, name: str) -> npt.NDArray[np.int64]:
    value = np.asarray(array)
    if value.ndim != 1:
        raise KNNShapleyError(f"{name} must be 1-D, got shape {value.shape}")
    return value.astype(np.int64, copy=False)


def knn_ratio_vector(n: int, k: int) -> npt.NDArray[np.float64]:
    """Return ``min(K, i) / i / K`` for ``i = 1 .. n-1``.

    Index ``p`` of the result corresponds to sorted position ``i = p + 1``.
    """
    if n < 0:
        raise KNNShapleyError(f"n must be non-negative, got {n}")
    if k < 1:
        raise KNNShapleyError(f"k must be >= 1, got {k}")
    if n < 2:
        return np.empty(0, dtype=np.float64)
    positions = np.arange(1, n, dtype=np.float64)
    return np.minimum(float(k), positions) / positions / float(k)


def _resolve_batch_size(
    n: int,
    m: int,
    *,
    requested: int | None,
    memory_budget: int,
    itemsize: int,
) -> int:
    if requested is not None:
        if requested < 1:
            raise KNNShapleyError(f"query_batch_size must be positive, got {requested}")
        return min(requested, m)
    if memory_budget < 1:
        raise KNNShapleyError(f"memory_budget_bytes must be positive, got {memory_budget}")
    per_query = n * (itemsize + _BYTES_PER_CELL)
    affordable = max(1, int(memory_budget // max(1, per_query)))
    return max(1, min(m, affordable))


def _additive_shapley(
    labels: npt.NDArray[np.int64],
    query_labels: npt.NDArray[np.int64],
    k: int,
) -> npt.NDArray[np.float64]:
    """Closed form for ``N < K``: every row is always a neighbour."""
    n_queries = int(query_labels.shape[0])
    unique, counts = np.unique(query_labels, return_counts=True)
    phi = np.zeros(int(labels.shape[0]), dtype=np.float64)
    for label, count in zip(unique, counts, strict=True):
        phi += (labels == label) * (float(count) / (n_queries * k))
    return phi


def knn_shapley(
    train: npt.ArrayLike,
    train_labels: npt.ArrayLike,
    queries: npt.ArrayLike,
    query_labels: npt.ArrayLike,
    *,
    k: int = 10,
    query_batch_size: int | None = None,
    memory_budget_bytes: int = DEFAULT_MEMORY_BUDGET,
    precision: Precision = "float32",
    max_queries: int | None = None,
    seed: int = 0,
    utility: Utility = "discrete",
    sybil_epsilon: float | None = None,
) -> KNNShapleyResult:
    """Compute exact KNN-Shapley values for every training row.

    Args:
        train: Training embeddings, shape ``(N, D)``.
        train_labels: Training labels, shape ``(N,)``. For ``utility="discrete"``
            these are class labels; for any other kernel they are continuous
            targets or, with ``utility="direct"``, precomputed utilities.
        queries: Validation embeddings, shape ``(M, D)``.
        query_labels: Validation labels, shape ``(M,)``.
        k: Neighbourhood size.
        query_batch_size: Queries per batch. ``None`` derives the largest batch
            that fits ``memory_budget_bytes``; the resolved value is recorded in
            the result because it is part of the run configuration.
        memory_budget_bytes: Memory ceiling used to derive the batch size.
        precision: Similarity dtype. ``float32`` halves memory; use
            ``float64`` when embeddings contain near-ties you care about.
        max_queries: Subsample at most this many queries (deterministically,
            using ``seed``). Useful when ``M`` is large.
        seed: Seed for query subsampling.
        utility: Utility kernel: ``"discrete"`` (default, label match),
            ``"l1:<scale>"`` (bounded linear similarity for regression),
            ``"rbf:<gamma>"`` (Gaussian similarity), ``"direct"`` (labels are
            precomputed utilities, e.g. RLHF rewards or TRAK scores), or a
            callable ``fn(y_train, y_query) -> ndarray`` aligned with
            ``train_labels``.
        sybil_epsilon: If set, neighbours within this euclidean distance of a
            cluster's nearest member form a Sybil cluster whose members'
            contributions are divided by the cluster size. Ignored in the
            additive (``N < K``) branch.

    Returns:
        The averaged Shapley value per training row, plus run diagnostics.

    Raises:
        KNNShapleyError: On shape mismatches, mismatched counts, or ``k < 1``.
    """
    features = _as_2d(train, "train")
    query_features = _as_2d(queries, "queries")
    discrete = isinstance(utility, str) and utility.strip().lower() in ("discrete", "indicator", "match")
    if discrete:
        y = _labels(train_labels, "train_labels")
        y_query = _labels(query_labels, "query_labels")
    else:
        y = _targets(train_labels, "train_labels", utility)
        y_query = _targets(query_labels, "query_labels", utility)
    if sybil_epsilon is not None:
        if not np.isfinite(sybil_epsilon) or sybil_epsilon < 0.0:
            raise KNNShapleyError(f"sybil_epsilon must be finite and >= 0, got {sybil_epsilon}")

    n, dim = features.shape
    m, query_dim = query_features.shape
    if dim != query_dim:
        raise KNNShapleyError(f"feature dimensions differ: train {dim}, queries {query_dim}")
    if y.shape[0] != n:
        raise KNNShapleyError(f"train has {n} rows but {y.shape[0]} labels")
    if y_query.shape[0] != m:
        raise KNNShapleyError(f"queries has {m} rows but {y_query.shape[0]} labels")
    if n < 1 or m < 1:
        raise KNNShapleyError("train and query sets must be non-empty")
    if k < 1:
        raise KNNShapleyError(f"k must be >= 1, got {k}")
    if precision not in ("float32", "float64"):
        raise KNNShapleyError(f"precision must be 'float32' or 'float64', got {precision!r}")

    if max_queries is not None and max_queries < m:
        if max_queries < 1:
            raise KNNShapleyError(f"max_queries must be positive, got {max_queries}")
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(m, size=max_queries, replace=False))
        query_features = query_features[chosen]
        y_query = y_query[chosen]
        m = max_queries

    dtype = np.dtype(np.float32 if precision == "float32" else np.float64)
    x = np.ascontiguousarray(features, dtype=dtype)
    q_all = np.ascontiguousarray(query_features, dtype=dtype)

    if n < k:
        if discrete:
            phi = _additive_shapley(y, y_query, k)
        else:
            phi = np.zeros(n, dtype=np.float64)
            for qi in range(m):
                phi += _utility_vector(utility, y, float(y_query[qi])) / (m * k)
        return KNNShapleyResult(
            phi=phi,
            n=n,
            n_queries=m,
            k=k,
            query_batch_size=m,
            estimated_peak_bytes=int(n * 8),
            branch="additive",
            nu_full=float(phi.sum()),
            utility=_utility_name(utility),
        )

    batch = _resolve_batch_size(
        n,
        m,
        requested=query_batch_size,
        memory_budget=memory_budget_bytes,
        itemsize=dtype.itemsize,
    )
    ratios = knn_ratio_vector(n, k)
    x_norm = np.einsum("ij,ij->i", x, x)

    phi_sum = np.zeros(n, dtype=np.float64)
    full_total = 0.0
    for start in range(0, m, batch):
        stop = min(start + batch, m)
        q = q_all[start:stop]
        y_batch = y_query[start:stop]

        # Ranking by dot product is NOT ranking by distance unless every row has
        # the same norm; expand ||x - q||^2 in place instead.
        distance = x @ q.T
        distance *= -2.0
        distance += x_norm[:, None]
        distance += np.einsum("ij,ij->i", q, q)[None, :]
        order = np.argsort(distance, axis=0, kind="stable")
        order32 = order.astype(np.int32, copy=False)
        keep_for_sybil = sybil_epsilon is not None
        if not keep_for_sybil:
            del distance, order

        if discrete:
            indicators = (y[order32] == y_batch[None, :]).astype(np.float64)
        else:
            order64 = order32.astype(np.int64)
            ordered = y[order64]  # (n, batch) float targets in distance order
            indicators = np.empty((n, stop - start), dtype=np.float64)
            for qi in range(stop - start):
                indicators[:, qi] = _utility_vector(utility, ordered[:, qi], y_batch[qi])
        # The full coalition uses the K nearest neighbours for every query.
        full_total += float(indicators[:k].sum() / k)
        base = indicators[-1] / n

        difference = indicators[:-1] - indicators[1:]
        difference *= ratios[:, None]
        values = np.cumsum(difference[::-1], axis=0)[::-1]
        values += base

        stack = np.empty((n, stop - start), dtype=np.float64)
        stack[-1] = base
        stack[:-1] = values
        del difference, values

        if sybil_epsilon is not None:
            _apply_sybil_discount(order, distance, x, sybil_epsilon, stack)
            del distance, order

        phi_sum += np.bincount(
            order32.reshape(-1),
            weights=stack.reshape(-1),
            minlength=n,
        )

    return KNNShapleyResult(
        phi=phi_sum / m,
        n=n,
        n_queries=m,
        k=k,
        query_batch_size=batch,
        estimated_peak_bytes=int(n * batch * (dtype.itemsize + _BYTES_PER_CELL)),
        branch="recurrence",
        nu_full=full_total / m,
        utility=_utility_name(utility),
    )
