"""Monte Carlo KNN-Shapley.

The exact recurrence is already O(N log N) per query, so this module is not a
speed-up. Its purpose is adversarial: it builds the KNN utility as a plain
:class:`~dshap.value.ValueFunction` and runs the generic permutation sampler on
it, which gives an independent estimator to cross-check the exact path on
datasets larger than brute-force enumeration can reach.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from dshap.tmc import ShapleyResult, tmc_shapley
from dshap.value import ValueFunction


def knn_value_function(
    train: npt.ArrayLike,
    train_labels: npt.ArrayLike,
    queries: npt.ArrayLike,
    query_labels: npt.ArrayLike,
    *,
    k: int = 10,
) -> ValueFunction:
    """Return ``nu(S)`` for the unweighted KNN utility of Jia et al. (2019).

    ``nu(S) = mean_over_queries (1/K) * sum_{j <= min(K, |S|)} 1[y = y_test]``,
    with the ``1/K`` normalisation that Theorem 1 assumes.
    """
    x = np.asarray(train, dtype=np.float64)
    xq = np.asarray(queries, dtype=np.float64)
    y = np.asarray(train_labels).astype(np.int64, copy=False)
    yq = np.asarray(query_labels).astype(np.int64, copy=False)
    if x.ndim != 2 or xq.ndim != 2 or x.shape[1] != xq.shape[1]:
        raise ValueError("train and queries must be 2-D with matching feature dimensions")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    matches = (y[:, None] == yq[None, :]).astype(np.float64)
    n_queries = int(yq.shape[0])
    x_norm = np.einsum("ij,ij->i", x, x)
    q_norm = np.einsum("ij,ij->i", xq, xq)

    def nu(subset: Sequence[int]) -> float:
        indices = np.sort(np.asarray(subset, dtype=np.int64))
        if indices.size == 0:
            return 0.0
        neighbours = min(k, int(indices.size))
        # Squared distance, not dot product: only equal-norm rows rank the same.
        distance = -2.0 * (x[indices] @ xq.T)
        distance += x_norm[indices][:, None]
        distance += q_norm[None, :]
        if neighbours < indices.size:
            top = np.argpartition(distance, neighbours - 1, axis=0)[:neighbours]
        else:
            top = np.argsort(distance, axis=0, kind="stable")[:neighbours]
        correct = matches[indices[top], np.arange(n_queries)[None, :]].sum(axis=0)
        return float(np.mean(correct / k))

    return nu


def knn_mc_shapley(
    train: npt.ArrayLike,
    train_labels: npt.ArrayLike,
    queries: npt.ArrayLike,
    query_labels: npt.ArrayLike,
    *,
    k: int = 10,
    n_permutations: int = 2000,
    seed: int = 0,
) -> ShapleyResult:
    """Estimate KNN-Shapley values by permutation sampling.

    Use this to validate :func:`dshap.knn.exact.knn_shapley`; the exact
    recurrence is faster and unbiased by construction.
    """
    nu = knn_value_function(train, train_labels, queries, query_labels, k=k)
    n = int(np.asarray(train).shape[0])
    return tmc_shapley(nu, n, n_permutations=n_permutations, seed=seed)
