"""Guards and shape contracts for the exact oracle."""

from __future__ import annotations

import numpy as np
import pytest

from dshap.exact import DEFAULT_MAX_N, exact_shapley
from dshap.games import SyntheticGame


def test_zero_players_returns_empty_result():
    def nu(subset):
        return 0.5

    result = exact_shapley(nu, 0)
    assert result.n == 0
    assert result.phi.shape == (0,)
    assert result.nu_empty == 0.5
    assert result.nu_full == 0.5
    assert result.n_subsets == 1
    assert result.efficiency_residual == 0.0


def test_negative_n_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        exact_shapley(SyntheticGame(2, seed=0), -1)


def test_oversized_game_is_rejected_with_actionable_message():
    with pytest.raises(ValueError, match="tmc_shapley"):
        exact_shapley(SyntheticGame(2, seed=0), DEFAULT_MAX_N + 1)


def test_max_n_is_configurable():
    game = SyntheticGame(3, seed=0)
    with pytest.raises(ValueError, match="n <= 2"):
        exact_shapley(game, 3, max_n=2)


def test_subset_count_and_dtypes():
    game = SyntheticGame(5, seed=0)
    result = exact_shapley(game, 5)
    assert result.n_subsets == 2**5
    assert result.phi.dtype == np.float64
    assert result.phi.shape == (5,)


def test_repeated_calls_are_bit_identical():
    game = SyntheticGame(6, seed=13)
    first = exact_shapley(game, 6)
    second = exact_shapley(game, 6)
    assert first.phi.tobytes() == second.phi.tobytes()


def test_empty_coalition_value_is_asked_for_not_assumed():
    """The oracle must evaluate nu(()), not silently substitute zero."""
    calls = []

    def nu(subset):
        calls.append(tuple(subset))
        return float(len(subset))

    result = exact_shapley(nu, 3)
    assert () in calls
    assert result.nu_empty == 0.0
    assert result.nu_full == 3.0
