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

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

Precision = Literal["float32", "float64"]

# Which implementation evaluates the kernel.
#
# ``numpy`` is the default, pure-NumPy path: no build step, no optional
# dependency. ``rust`` dispatches to the compiled ``dshap-python`` extension
# (the ``dshap-core`` kernel) through the same public API, so the fast path is
# reachable without importing the extension by hand. There is no automatic
# fallback: an unavailable backend is an error, because silently changing
# engines changes the numbers a payout is computed from.
Backend = Literal["numpy", "rust"]
BACKENDS: tuple[Backend, ...] = ("numpy", "rust")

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
Utility = str | Callable[[npt.NDArray[Any], float], npt.NDArray[np.float64]]


def _utility_vector(
    kernel: Utility, y_train: npt.NDArray[Any], y_query: float
) -> npt.NDArray[np.float64]:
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
        return np.asarray(y_train == y_query, dtype=np.float64)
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


def _targets(values: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    """Coerce targets to float64 for non-discrete kernels."""
    value = np.asarray(values, dtype=np.float64)
    if value.ndim != 1:
        raise KNNShapleyError(f"{name} must be 1-D, got shape {value.shape}")
    if not np.all(np.isfinite(value)):
        raise KNNShapleyError(f"{name} contains non-finite values")
    return value


def _sybil_col_coalesce(
    x: np.ndarray,
    col_order: np.ndarray,      # (n,) row indices sorted by distance
    col_dist: np.ndarray,       # (n,) sorted distances
    col_utils: np.ndarray,      # (n,) utilities in distance order
    eps: float,
    k: int,
    phi_sum: np.ndarray,        # (n,) mutable, accumulated in place
) -> float:
    """Case-B Sybil resistance: pre-recurrence cluster coalescing for one column.

    Groups contiguous near-duplicate neighbours (within ``eps`` euclidean
    distance of the cluster anchor) into representative clusters, computes each
    cluster's mean utility ``ū(C_r) = (1/|C_r|) Σ u(z, z_val)``, runs the exact
    1-D backward recurrence over the ``n_clusters`` unique clusters, and
    awards 100% of ``φ(C_r)`` to the first-seen member (lowest original row
    index) and 0.0 to every clone.

    This preserves the Efficiency Axiom exactly
    (``Σ φ_i ≡ ν(D_dedup) − ν(∅)``) and prevents K-neighborhood griefing: 100
    Sybil clones occupy only **one** slot in the top-``K`` and receive zero
    payout, so copycats cannot farm the reward.

    Returns the coalesced full-coalition value ``ν(D_dedup)`` for this column,
    to be added to ``full_total``.
    """
    import math

    n = col_order.shape[0]
    # 1. Coalesce into contiguous clusters.
    cluster_member_positions = []
    cluster_mean_utils = []
    cluster_sizes = []
    i = 0
    while i < n:
        anchor_dist = math.sqrt(max(col_dist[i], 0.0))
        j = i + 1
        while j < n:
            if math.sqrt(max(col_dist[j], 0.0)) > anchor_dist + eps:
                break
            diff = x[col_order[i]] - x[col_order[j]]
            if math.sqrt(float(np.dot(diff, diff))) <= eps:
                j += 1
            else:
                break
        cluster_member_positions.append(np.arange(i, j))
        cluster_mean_utils.append(float(np.mean(col_utils[i:j])))
        cluster_sizes.append(j - i)
        i = j

    n_clusters = len(cluster_mean_utils)
    if n_clusters == 0:
        return 0.0

    # 2. Full coalition over coalesced clusters: ν(D_dedup).
    kk = min(k, n_clusters)
    nu_full_col = float(np.sum(cluster_mean_utils[:kk]) / kk)

    # 3. Exact 1-D backward recurrence over clusters.
    cm = np.asarray(cluster_mean_utils, dtype=np.float64)
    base = cm[-1] / n_clusters
    if n_clusters > 1:
        difference = cm[:-1] - cm[1:]
        ratios = knn_ratio_vector(n_clusters, k)
        difference = difference * ratios
        values = np.cumsum(difference[::-1])[::-1]
    else:
        values = np.empty(0, dtype=np.float64)
    cluster_stack = np.empty(n_clusters, dtype=np.float64)
    if n_clusters > 1:
        cluster_stack[:-1] = values + base
    cluster_stack[-1] = base

    # 4. Scatter φ(C_r) to the first-seen member only; clones get 0.0.
    # First-seen = member with the lowest original row index (i.e. earliest
    # submission, since the caller orders rows by commitment timestamp).
    for c in range(n_clusters):
        member_rows = col_order[cluster_member_positions[c]]
        first_seen_local = int(np.argmin(member_rows))
        first_seen_row = int(member_rows[first_seen_local])
        phi_sum[first_seen_row] += cluster_stack[c]
        # Other members receive nothing — cloning yields zero net payout gain.

    return nu_full_col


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

    backend: str = "numpy"
    """Which engine produced the values: ``numpy`` or ``rust``."""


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


def _apply_score_clamp(
    phi: npt.NDArray[np.float64], score_clamp: float | None
) -> npt.NDArray[np.float64]:
    """Reject results where a single row dominates the payout.

    A row whose value exceeds ``score_clamp * median(phi)`` is treated as
    poisoned data rather than genuine utility.

    A row contributing more than ``score_clamp`` times the median Shapley
    value is almost always poisoned data or label leakage, not genuine
    utility. Rejecting early prevents publishing a fake LARP result.

    Args:
        phi: Averaged Shapley values per training row.
        score_clamp: Maximum allowed ratio of max(phi) to median(phi).
            ``None`` disables the check.

    Returns:
        ``phi`` unchanged if the clamp passes.

    Raises:
        KNNShapleyError: If ``max(phi) > score_clamp * median(phi)``.
    """
    if score_clamp is None:
        return phi
    if score_clamp <= 0.0:
        raise KNNShapleyError(f"score_clamp must be positive, got {score_clamp}")
    if phi.size == 0:
        return phi
    median_phi = float(np.median(phi))
    max_phi = float(np.max(phi))
    if median_phi > 0.0 and max_phi > score_clamp * median_phi:
        raise KNNShapleyError(
            f"score_clamp violated: max(phi)={max_phi:.6f} exceeds "
            f"{score_clamp}x median(phi)={median_phi:.6f}. "
            f"Single-row dominance indicates poisoned data or label leakage; "
            f"rejecting rather than publishing a fake result."
        )
    return phi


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
    labels: npt.NDArray[Any],
    query_labels: npt.NDArray[Any],
    k: int,
) -> npt.NDArray[np.float64]:
    """Closed form for ``N < K``: every row is always a neighbour."""
    n_queries = int(query_labels.shape[0])
    unique, counts = np.unique(query_labels, return_counts=True)
    phi = np.zeros(int(labels.shape[0]), dtype=np.float64)
    for label, count in zip(unique, counts, strict=True):
        phi += (labels == label) * (float(count) / (n_queries * k))
    return phi


def rust_backend_available() -> bool:
    """Whether the compiled ``dshap-python`` extension can be imported.

    Exposed so callers (and the test suite) can decide between
    ``backend="numpy"`` and ``backend="rust"`` without catching import errors.
    """
    try:
        import dshap_python  # noqa: F401
    except ImportError:
        return False
    return True


def _rust_backend_module() -> Any:  # noqa: ANN401 - compiled extension, no stubs
    """Import the extension or explain precisely how to get it."""
    try:
        import dshap_python
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
        raise KNNShapleyError(
            "backend='rust' requires the compiled dshap-python extension, which is not "
            "importable. Build it with `maturin develop --release "
            "--manifest-path crates/dshap-python/Cargo.toml`, install the `dshap-python` "
            "wheel, or pass backend='numpy'."
        ) from exc
    return dshap_python


def _knn_shapley_via_rust(
    *,
    x: npt.NDArray[Any],
    y: npt.NDArray[Any],
    q_all: npt.NDArray[Any],
    y_query: npt.NDArray[Any],
    n: int,
    dim: int,
    m: int,
    k: int,
    batch: int,
    seed: int,
    sybil_epsilon: float | None,
    score_clamp: float | None,
) -> KNNShapleyResult:
    """Evaluate the discrete kernel through ``dshap-core``.

    The extension borrows ``float64``/``int64`` C-contiguous buffers without
    copying, so the inputs are converted here. Query subsampling has already
    been applied by the caller (``max_queries=None`` below), which keeps
    ``max_queries=`` results identical across backends instead of depending on
    two different RNGs.
    """
    module = _rust_backend_module()
    train64 = np.ascontiguousarray(x, dtype=np.float64)
    queries64 = np.ascontiguousarray(q_all, dtype=np.float64)
    train_labels = np.ascontiguousarray(y, dtype=np.int64)
    query_labels = np.ascontiguousarray(y_query, dtype=np.int64)
    try:
        result = module.knn_shapley_py(
            train64,
            train_labels,
            n,
            dim,
            queries64,
            query_labels,
            m,
            dim,
            k,
            batch,
            None,
            seed,
            sybil_epsilon,
            None,
            score_clamp,
        )
    except ValueError as exc:
        # The extension raises PyValueError (via DshapCoreError) for input
        # problems; keep one exception type for this module's callers.
        raise KNNShapleyError(f"the rust backend rejected the input: {exc}") from exc

    return KNNShapleyResult(
        phi=np.asarray(result.phi, dtype=np.float64),
        n=int(result.n),
        n_queries=int(result.n_queries),
        k=int(result.k),
        query_batch_size=int(result.query_batch_size),
        estimated_peak_bytes=int(result.estimated_peak_bytes),
        branch=cast(Literal["recurrence", "additive"], result.branch),
        nu_full=float(result.nu_full),
        utility=str(result.kernel),
        backend="rust",
    )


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
    score_clamp: float | None = None,
    backend: Backend = "numpy",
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
            cluster's nearest member form a Sybil cluster. The first-seen
            member (lowest original row index, i.e. earliest commitment
            timestamp) receives 100% of the cluster's Shapley value; every
            later copy receives 0.0 and is excluded from the K-neighborhood.
            Ignored in the additive (``N < K``) branch.
        score_clamp: If set, reject the result when any single row's Shapley
            value exceeds ``score_clamp * median(phi)``. A single row
            contributing >3x the median is almost always poisoned data or
            label leakage, not genuine utility — reject early rather than
            publishing a fake LARP result. Set to ``None`` to disable.
        backend: ``"numpy"`` (default) or ``"rust"``. The Rust backend runs
            the same kernel from ``dshap-core`` via the ``dshap-python``
            extension and implements the discrete utility kernel only. It
            always computes similarities in float64, so ``precision`` does
            not apply. Selecting an unavailable backend raises instead of
            silently degrading.

    Returns:
        The averaged Shapley value per training row, plus run diagnostics.

    Raises:
        KNNShapleyError: On shape mismatches, mismatched counts, ``k < 1``,
            an unknown or unavailable ``backend``, a non-discrete utility with
            ``backend="rust"``, or when ``score_clamp`` is exceeded.
    """
    if backend not in BACKENDS:
        raise KNNShapleyError(f"unknown backend {backend!r}; choose from {BACKENDS}")

    features = _as_2d(train, "train")
    query_features = _as_2d(queries, "queries")
    discrete = isinstance(utility, str) and utility.strip().lower() in (
        "discrete",
        "indicator",
        "match",
    )
    if backend == "rust" and not discrete:
        raise KNNShapleyError(
            "the rust backend implements the discrete (label-match) utility kernel only; "
            f"utility={_utility_name(utility)!r} needs backend='numpy'"
        )
    y: npt.NDArray[Any]
    y_query: npt.NDArray[Any]
    if discrete:
        y = _labels(train_labels, "train_labels")
        y_query = _labels(query_labels, "query_labels")
    else:
        y = _targets(train_labels, "train_labels")
        y_query = _targets(query_labels, "query_labels")
    if sybil_epsilon is not None and (not np.isfinite(sybil_epsilon) or sybil_epsilon < 0.0):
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
        phi = _apply_score_clamp(phi, score_clamp)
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
    if backend == "rust":
        return _knn_shapley_via_rust(
            x=x,
            y=y,
            q_all=q_all,
            y_query=y_query,
            n=n,
            dim=dim,
            m=m,
            k=k,
            batch=batch,
            seed=seed,
            sybil_epsilon=sybil_epsilon,
            score_clamp=score_clamp,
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
        if sybil_epsilon is not None:
            # Case B: pre-recurrence cluster coalescing, per query column.
            # Near-duplicate neighbours occupy ONE K-slot; each member receives
            # φ(C_r)/|C_r|, preserving Efficiency exactly.
            for qi_local in range(stop - start):
                col_order = order32[:, qi_local]
                # Sorted distances must align with col_order (distance[:, qi]
                # is in original row order, not sorted order).
                col_dist = distance[col_order, qi_local]
                col_utils = indicators[:, qi_local]
                full_total += _sybil_col_coalesce(
                    x,
                    col_order,
                    col_dist,
                    col_utils,
                    sybil_epsilon,
                    k,
                    phi_sum,
                )
            del distance, order, indicators
        else:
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

            phi_sum += np.bincount(
                order32.reshape(-1),
                weights=stack.reshape(-1),
                minlength=n,
            )

    phi = _apply_score_clamp(phi_sum / m, score_clamp)
    return KNNShapleyResult(
        phi=phi,
        n=n,
        n_queries=m,
        k=k,
        query_batch_size=batch,
        estimated_peak_bytes=int(n * batch * (dtype.itemsize + _BYTES_PER_CELL)),
        branch="recurrence",
        nu_full=full_total / m,
        utility=_utility_name(utility),
    )
