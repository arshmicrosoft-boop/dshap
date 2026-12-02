"""Axioms the exact engine must satisfy, checked against an independent definition."""

from __future__ import annotations

import itertools

import numpy as np

from dshap.exact import exact_shapley
from dshap.games import AdditiveGame, SyntheticGame

ATOL = 1e-12


def permutation_definition(nu, n):
    """Shapley values from all n! orderings -- a genuinely different code path."""
    phi = np.zeros(n)
    orderings = list(itertools.permutations(range(n)))
    for ordering in orderings:
        previous = float(nu(()))
        prefix = []
        for index in ordering:
            prefix.append(index)
            score = float(nu(tuple(prefix)))
            phi[index] += score - previous
            previous = score
    return phi / len(orderings)


def test_matches_permutation_definition():
    for n in range(1, 7):
        game = SyntheticGame(n, seed=100 + n)
        exact = exact_shapley(game, n)
        direct = permutation_definition(game, n)
        np.testing.assert_allclose(exact.phi, direct, rtol=0.0, atol=1e-12)


def test_efficiency_holds():
    for n in range(1, 9):
        game = SyntheticGame(n, seed=n)
        exact = exact_shapley(game, n)
        expected = exact.nu_full - exact.nu_empty
        assert abs(float(exact.phi.sum()) - expected) < 1e-10
        assert exact.efficiency_residual < 1e-10


def test_glove_game_matches_textbook_values():
    """Players 0 and 1 hold left gloves, player 2 holds the right glove."""

    def nu(subset):
        left = sum(1 for index in subset if index in (0, 1))
        right = 1 if 2 in subset else 0
        return float(min(left, right))

    result = exact_shapley(nu, 3)
    np.testing.assert_allclose(result.phi, [1 / 6, 1 / 6, 2 / 3], atol=ATOL)
    assert abs(result.efficiency_residual) < ATOL


def test_symmetric_players_get_equal_values():
    def nu(subset):
        collapsed = {1 if index in (0, 1) else index for index in subset}
        return float(len(collapsed))

    phi = exact_shapley(nu, 3).phi
    assert abs(float(phi[0]) - float(phi[1])) < ATOL


def test_null_player_gets_zero():
    """Player 2 never influences the value, so its Shapley value must be zero."""

    def nu(subset):
        return float(sum(1 for index in subset if index != 2)) / 4.0

    phi = exact_shapley(nu, 4).phi
    assert abs(float(phi[2])) < ATOL
    assert float(phi[0]) > 0.0


def test_additivity_of_the_exact_estimator():
    for n in range(1, 6):
        first = SyntheticGame(n, seed=1)
        second = SyntheticGame(n, seed=2)

        def combined(subset, first=first, second=second):
            return first(subset) + second(subset)

        np.testing.assert_allclose(
            exact_shapley(combined, n).phi,
            exact_shapley(first, n).phi + exact_shapley(second, n).phi,
            atol=ATOL,
        )


def test_additive_game_is_its_own_shapley_value():
    values = [0.5, -1.0, 2.0, 0.0]
    phi = exact_shapley(AdditiveGame(values), len(values)).phi
    np.testing.assert_allclose(phi, values, atol=ATOL)
