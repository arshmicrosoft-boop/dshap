"""Tests for continuous utility kernels and Sybil-cluster discounting."""

from __future__ import annotations

import numpy as np
import pytest

from dshap.knn import KNNShapleyError, knn_shapley


def test_discrete_matches_default():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(20, 4))
    y = rng.integers(0, 2, size=20)
    q = rng.normal(size=(2, 4))
    qy = np.array([0, 1])
    a = knn_shapley(x, y, q, qy, k=3, seed=0)
    b = knn_shapley(x, y, q, qy, k=3, seed=0, utility="discrete")
    np.testing.assert_allclose(a.phi, b.phi, rtol=0, atol=0)


def test_l1_kernel_efficiency_and_uniformity():
    # As scale -> infinity every utility tends to 1, so every row must
    # receive the same share (symmetry) and efficiency must hold exactly.
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0.0, 0.0, 10.0, 10.0])
    q = np.array([[0.5]])
    r = knn_shapley(x, y, q, np.array([1.0]), k=2, utility="l1:1e12")
    assert np.allclose(r.phi, r.phi[0])
    assert abs(r.phi.sum() - r.nu_full) < 1e-9
    assert r.utility == "l1:1e12"


def test_l1_large_penalty_matches_discrete():
    # Tiny scale => utility ~0 unless targets are exactly equal => discrete.
    x = np.array([[0.0], [0.5], [2.0], [3.0]])
    y_int = np.array([0, 0, 1, 1])
    y_float = y_int.astype(np.float64)
    q = np.array([[0.25]])
    qy = np.array([0])
    a = knn_shapley(x, y_int, q, qy, k=2, utility="discrete")
    b = knn_shapley(x, y_float, q, np.array([0.0]), k=2, utility="l1:1e-9")
    np.testing.assert_allclose(a.phi, b.phi, atol=1e-9)


def test_direct_kernel_identity_utility():
    # Utilities are used as-is; efficiency must hold.
    x = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    u = np.array([0.9, 0.1, 0.5, 0.2, 0.7])
    q = np.array([[1.5]])
    q_u = np.array([1.0])  # unused value for direct kernel
    r = knn_shapley(x, u, q, q_u, k=2, utility="direct")
    assert abs(r.phi.sum() - r.nu_full) < 1e-9


def test_rbf_kernel_efficiency():
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0.0, 0.5, 1.0, 1.5])
    q = np.array([[0.75]])
    r = knn_shapley(x, y, q, np.array([0.5]), k=2, utility="rbf:3.0")
    assert abs(r.phi.sum() - r.nu_full) < 1e-9


def test_callable_utility_matches_discrete():
    x = np.array([[0.0], [0.1], [2.0], [3.0]])
    y = np.array([1, 1, 0, 0])
    q = np.array([[0.05]])
    qy = np.array([1])
    a = knn_shapley(x, y, q, qy, k=2)
    b = knn_shapley(x, y, q, qy, k=2, utility=lambda yt, yq: (yt == yq).astype(np.float64))
    np.testing.assert_allclose(a.phi, b.phi, atol=1e-12)


def test_unknown_kernel_raises():
    with pytest.raises(KNNShapleyError, match="unknown utility kernel"):
        knn_shapley(
            np.zeros((2, 1)),
            np.array([0, 1]),
            np.zeros((1, 1)),
            np.array([0]),
            k=1,
            utility="bogus",
        )


def test_sybil_cluster_discount():
    # Three near-identical rows at distance ~0 from the query; without the
    # discount they each grab a full share. With first-seen winner-take-all,
    # the earliest row (index 0) keeps 100% of the cluster value and later
    # copies (indices 1, 2) receive 0.0. Cloning yields zero net payout gain.
    x = np.array([[0.0], [1e-9], [-1e-9], [100.0]])
    y = np.array([1, 1, 1, 1])
    q = np.array([[0.0]])
    qy = np.array([1])
    base = knn_shapley(x, y, q, qy, k=3)
    disc = knn_shapley(x, y, q, qy, k=3, sybil_epsilon=1e-6)
    # First-seen row keeps the full cluster value; clones get zero.
    assert disc.phi[0] >= base.phi[0], "first-seen row must not lose value"
    assert disc.phi[1] == 0.0, "clone 1 must receive 0.0"
    assert disc.phi[2] == 0.0, "clone 2 must receive 0.0"
    # Efficiency holds exactly.
    assert abs(disc.phi.sum() - disc.nu_full) < 1e-12


def test_sybil_epsilon_validation():
    with pytest.raises(KNNShapleyError, match="sybil_epsilon"):
        knn_shapley(
            np.zeros((4, 1)),
            np.array([1, 1, 1, 1]),
            np.zeros((1, 1)),
            np.array([1]),
            k=2,
            sybil_epsilon=-1.0,
        )
