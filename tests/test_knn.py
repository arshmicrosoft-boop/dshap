"""KNN-Shapley: the fast recurrence must agree with brute force, everywhere."""

from __future__ import annotations

import numpy as np
import pytest

from dshap.exact import exact_shapley
from dshap.knn import KNNShapleyResult, knn_mc_shapley, knn_ratio_vector, knn_shapley
from dshap.knn.exact import KNNShapleyError
from dshap.knn.mc import knn_value_function

ATOL = 1e-10


def brute_force_knn_shapley(x, y, xq, yq, k):
    """Exact values straight from the definition, one query at a time."""
    n = len(y)
    phi = np.zeros(n, dtype=np.float64)
    for query_index in range(len(yq)):
        matches = (y == yq[query_index]).astype(np.float64)

        def nu(subset, matches=matches, query_index=query_index):
            indices = list(subset)
            if not indices:
                return 0.0
            distance = ((x[indices] - xq[query_index]) ** 2).sum(axis=1)
            top = np.argsort(distance, kind="stable")[:k]
            return float(matches[indices][top].sum() / k)

        phi += exact_shapley(nu, n).phi
    return phi / len(yq)


def make_dataset(n, m, *, seed, dim=3, separation=1.0, classes=2):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, classes, size=n)
    query_labels = rng.integers(0, classes, size=m)
    x = rng.normal(size=(n, dim)) + separation * labels[:, None]
    xq = rng.normal(size=(m, dim)) + separation * query_labels[:, None]
    return x, labels, xq, query_labels


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_matches_brute_force_across_k(k):
    for n in range(2, 8):
        x, y, xq, yq = make_dataset(n, 3, seed=10 * n + k)
        fast = knn_shapley(x, y, xq, yq, k=k, precision="float64")
        slow = brute_force_knn_shapley(x, y, xq, yq, k)
        np.testing.assert_allclose(fast.phi, slow, rtol=0.0, atol=ATOL)


def test_additive_branch_when_fewer_rows_than_k():
    n, k = 4, 9
    x, y, xq, yq = make_dataset(n, 5, seed=1)
    result = knn_shapley(x, y, xq, yq, k=k, precision="float64")
    assert result.branch == "additive"
    expected = np.array([np.mean(y[i] == yq) for i in range(n)]) / k
    np.testing.assert_allclose(result.phi, expected, atol=ATOL)
    np.testing.assert_allclose(result.phi, brute_force_knn_shapley(x, y, xq, yq, k), atol=ATOL)
    assert result.nu_full == pytest.approx(float(result.phi.sum()), abs=ATOL)


def test_recurrence_branch_when_rows_exceed_k():
    result = knn_shapley(*make_dataset(7, 3, seed=4), k=3, precision="float64")
    assert result.branch == "recurrence"


def test_per_query_efficiency():
    """sum(phi) must equal nu(D) - nu(empty) = top-K accuracy."""
    x, y, xq, yq = make_dataset(9, 6, seed=7, classes=3)
    k = 4
    result = knn_shapley(x, y, xq, yq, k=k, precision="float64")

    total = 0.0
    for query_index in range(len(yq)):
        distance = ((x - xq[query_index]) ** 2).sum(axis=1)
        top = np.argsort(distance, kind="stable")[:k]
        total += float((y[top] == yq[query_index]).sum() / k)
    expected = total / len(yq)

    assert abs(float(result.phi.sum()) - expected) < ATOL
    assert result.nu_full == pytest.approx(expected, abs=ATOL)
    assert abs(float(result.phi.sum()) - result.nu_full) < ATOL


def test_batching_changes_only_summation_order():
    x, y, xq, yq = make_dataset(40, 17, seed=11)
    single = knn_shapley(x, y, xq, yq, k=5, query_batch_size=1)
    batched = knn_shapley(x, y, xq, yq, k=5, query_batch_size=16)
    assert single.query_batch_size == 1
    assert batched.query_batch_size == 16
    np.testing.assert_allclose(single.phi, batched.phi, rtol=0.0, atol=1e-12)


def test_repeated_calls_are_bit_identical():
    x, y, xq, yq = make_dataset(30, 9, seed=2)
    first = knn_shapley(x, y, xq, yq, k=4)
    second = knn_shapley(x, y, xq, yq, k=4)
    assert first.phi.tobytes() == second.phi.tobytes()


def test_ratio_vector_matches_the_theorem():
    # k=2, n=5 -> min(2, i)/i/2 for i = 1..4
    expected = [0.5, 0.5, 1.0 / 3.0, 0.25]
    np.testing.assert_allclose(knn_ratio_vector(5, 2), expected, atol=1e-15)
    assert knn_ratio_vector(1, 3).shape == (0,)


def test_query_subsampling_is_deterministic():
    x, y, xq, yq = make_dataset(20, 50, seed=3)
    first = knn_shapley(x, y, xq, yq, k=3, max_queries=10, seed=5)
    second = knn_shapley(x, y, xq, yq, k=3, max_queries=10, seed=5)
    assert first.n_queries == 10
    assert first.phi.tobytes() == second.phi.tobytes()


def test_auto_batch_fits_the_memory_budget():
    x, y, xq, yq = make_dataset(200, 40, seed=6)
    budget = 2_000_000
    result = knn_shapley(x, y, xq, yq, k=5, memory_budget_bytes=budget)
    assert result.estimated_peak_bytes <= budget
    assert isinstance(result, KNNShapleyResult)


@pytest.mark.parametrize("n", [8, 10, 12])
def test_recurrence_matches_generic_engine_on_the_same_utility(n):
    """The vectorised recurrence vs subset enumeration over an independently built nu."""
    x, y, xq, yq = make_dataset(n, 6, seed=100 + n, classes=3)
    k = 4
    fast = knn_shapley(x, y, xq, yq, k=k, precision="float64")
    generic = exact_shapley(knn_value_function(x, y, xq, yq, k=k), n)
    np.testing.assert_allclose(fast.phi, generic.phi, rtol=0.0, atol=1e-10)


def test_mc_adapter_smoke_and_determinism():
    x, y, xq, yq = make_dataset(12, 4, seed=5)
    first = knn_mc_shapley(x, y, xq, yq, k=3, n_permutations=100, seed=1)
    second = knn_mc_shapley(x, y, xq, yq, k=3, n_permutations=100, seed=1)
    assert first.phi.shape == (12,)
    assert first.phi.tobytes() == second.phi.tobytes()


@pytest.mark.parametrize(
    "call",
    [
        lambda: knn_shapley(np.zeros((3, 2)), [0, 1], np.zeros((2, 2)), [0, 1]),
        lambda: knn_shapley(np.zeros((3, 2)), [0, 1, 0], np.zeros((2, 3)), [0, 1]),
        lambda: knn_shapley(np.zeros((3, 2)), [0, 1, 0], np.zeros((2, 2)), [0, 1], k=0),
        lambda: knn_shapley(np.zeros((0, 2)), [], np.zeros((2, 2)), [0, 1]),
        lambda: knn_shapley(
            np.zeros((3, 2)), [0, 1, 0], np.zeros((2, 2)), [0, 1], precision="half"
        ),
        lambda: knn_shapley(
            np.array([[np.nan, 0.0], [1.0, 1.0]]), [0, 1], np.zeros((2, 2)), [0, 1]
        ),
    ],
)
def test_malformed_inputs_are_rejected(call):
    with pytest.raises(KNNShapleyError):
        call()
