"""Gradient Shapley against a model whose true Shapley values are known."""

from __future__ import annotations

import numpy as np

from dshap.exact import exact_shapley
from dshap.gshap import gshap_shapley


class ToyAdditiveModel:
    """One gradient step moves one parameter all the way to its target.

    With ``rate=1`` the score after scanning subset ``S`` is
    ``-sum_{i not in S} target_i**2``, an additive game whose Shapley values are
    exactly ``target_i**2``. That gives G-Shapley a case it must reproduce
    exactly rather than approximately.
    """

    def __init__(self, targets, *, rate=1.0):
        self.targets = np.asarray(targets, dtype=np.float64)
        self.rate = float(rate)
        self.weights = np.zeros_like(self.targets)

    def reset(self):
        self.weights.fill(0.0)

    def step(self, index):
        self.weights[index] += self.rate * (self.targets[index] - self.weights[index])

    def score(self):
        return float(-np.sum((self.weights - self.targets) ** 2))


def test_additive_model_recovers_squared_targets():
    targets = np.array([1.0, 2.0, 0.5, 1.5, 3.0])
    result = gshap_shapley(ToyAdditiveModel(targets), len(targets), n_permutations=1)
    np.testing.assert_allclose(result.phi, targets**2, atol=1e-12)


def test_efficiency_holds_relative_to_the_random_initialisation():
    targets = np.array([0.5, -1.0, 2.0, 0.25])
    result = gshap_shapley(ToyAdditiveModel(targets), len(targets), n_permutations=16)
    assert result.efficiency_residual < 1e-9
    assert result.mean_final_score > result.mean_initial_score


def test_gshap_is_deterministic_for_a_fixed_seed():
    targets = np.array([1.0, 2.0, 3.0, 4.0])
    first = gshap_shapley(ToyAdditiveModel(targets), 4, n_permutations=50, seed=7)
    second = gshap_shapley(ToyAdditiveModel(targets), 4, n_permutations=50, seed=7)
    assert first.phi.tobytes() == second.phi.tobytes()


def test_gshap_tracks_exact_values_on_the_additive_game():
    """Independent cross-check: exact Shapley on the same additive game."""
    targets = np.array([1.0, 0.5, 2.0])
    model = ToyAdditiveModel(targets)
    result = gshap_shapley(model, 3, n_permutations=1)

    def nu(subset):
        return float(-np.sum(targets**2)) + float(np.sum(targets[list(subset)] ** 2))

    exact = exact_shapley(nu, 3)
    np.testing.assert_allclose(result.phi, exact.phi, atol=1e-12)
    assert exact.nu_full == 0.0
