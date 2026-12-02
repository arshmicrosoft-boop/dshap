"""Monte Carlo estimator: convergence to the oracle, determinism, diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from dshap.exact import exact_shapley
from dshap.games import SyntheticGame
from dshap.permutation import Truncation
from dshap.tmc import tmc_shapley
from dshap.value import DictCache


class CountingGame:
    """Wrap a game and count how many times it is actually evaluated."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def __call__(self, subset):
        self.calls += 1
        return self.inner(subset)


def test_mc_converges_to_the_oracle_on_an_adversarial_game():
    n = 6
    game = SyntheticGame(n, seed=7)
    exact = exact_shapley(game, n)
    estimate = tmc_shapley(game, n, n_permutations=50_000, seed=0)

    error = float(np.max(np.abs(estimate.phi - exact.phi)))
    assert error < 1e-2
    assert error < 10.0 * float(np.max(estimate.stderr)) + 1e-6


def test_same_seed_is_bit_identical():
    game = SyntheticGame(6, seed=3)
    first = tmc_shapley(game, 6, n_permutations=200, seed=42)
    second = tmc_shapley(game, 6, n_permutations=200, seed=42)
    assert first.phi.tobytes() == second.phi.tobytes()
    assert first.stderr.tobytes() == second.stderr.tobytes()


def test_different_seed_changes_the_estimate():
    game = SyntheticGame(6, seed=3)
    first = tmc_shapley(game, 6, n_permutations=200, seed=0)
    second = tmc_shapley(game, 6, n_permutations=200, seed=1)
    assert not np.array_equal(first.phi, second.phi)


def test_untruncated_efficiency_residual_is_zero():
    game = SyntheticGame(7, seed=5)
    estimate = tmc_shapley(game, 7, n_permutations=500, seed=0)
    assert estimate.efficiency_residual < 1e-10


def test_standard_error_shrinks_with_more_permutations():
    game = SyntheticGame(5, seed=9)
    few = tmc_shapley(game, 5, n_permutations=100, seed=1)
    many = tmc_shapley(game, 5, n_permutations=4_000, seed=1)
    assert float(np.mean(many.stderr)) < float(np.mean(few.stderr))


def test_cache_reduces_value_function_calls():
    inner = SyntheticGame(5, seed=2)

    uncached = CountingGame(inner)
    tmc_shapley(uncached, 5, n_permutations=300, seed=0)

    cached = CountingGame(inner)
    tmc_shapley(cached, 5, n_permutations=300, seed=0, cache=DictCache())

    assert cached.calls < uncached.calls
    assert cached.calls <= 2**5 + 2


def test_truncation_diagnostics_are_reported():
    game = SyntheticGame(6, seed=1)
    estimate = tmc_shapley(
        game,
        6,
        n_permutations=100,
        seed=0,
        truncation=Truncation(kind="performance", eps=1e-9),
    )
    assert 0.0 <= estimate.truncation_rate <= 1.0
    assert 0.0 < estimate.mean_prefix_fraction <= 1.0


def test_parallel_workers_are_not_implemented_yet():
    with pytest.raises(NotImplementedError, match="Phase 3"):
        tmc_shapley(SyntheticGame(3, seed=0), 3, n_permutations=1, workers=4)


@pytest.mark.parametrize("n, permutations", [(0, 10), (3, 0), (3, -1)])
def test_invalid_sizes_are_rejected(n, permutations):
    with pytest.raises(ValueError):
        tmc_shapley(SyntheticGame(3, seed=0), n, n_permutations=permutations)


def test_single_permutation_reports_nan_standard_error():
    estimate = tmc_shapley(SyntheticGame(4, seed=0), 4, n_permutations=1)
    assert np.all(np.isnan(estimate.stderr))
    assert np.isnan(estimate.max_abs_error)
