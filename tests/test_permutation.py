"""Permutation scanning: seeding invariants and truncation behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from dshap.games import SyntheticGame
from dshap.permutation import (
    Truncation,
    draw_permutation,
    permutation_rng,
    scan_permutation,
)


def test_rng_stream_depends_only_on_seed_and_index():
    forward = [draw_permutation(8, permutation_rng(3, index)) for index in range(20)]
    backward = [draw_permutation(8, permutation_rng(3, index)) for index in reversed(range(20))]
    for expected, actual in zip(forward, reversed(backward), strict=True):
        assert np.array_equal(expected, actual)


def test_different_indices_give_different_orderings():
    first = draw_permutation(10, permutation_rng(0, 0))
    second = draw_permutation(10, permutation_rng(0, 1))
    assert not np.array_equal(first, second)


def test_seed_changes_the_stream():
    first = draw_permutation(10, permutation_rng(0, 5))
    second = draw_permutation(10, permutation_rng(1, 5))
    assert not np.array_equal(first, second)


def test_negative_seed_is_rejected():
    with pytest.raises(ValueError, match="seed"):
        permutation_rng(-1, 0)


def test_untruncated_marginals_sum_to_full_delta():
    game = SyntheticGame(5, seed=11)
    order = np.array([3, 0, 4, 1, 2], dtype=np.int64)
    result = scan_permutation(
        order,
        game,
        nu_empty=game(()),
        nu_full=game(tuple(range(5))),
    )
    assert result.prefix_len == 5
    assert result.truncated is False
    expected = game(tuple(range(5))) - game(())
    assert abs(float(result.marginals.sum()) - expected) < 1e-12


def test_performance_truncation_zeroes_the_tail():
    """Once the score hits the full-dataset ceiling, the rest is credited zero."""

    def nu(subset):
        return 1.0 if 0 in subset else 0.0

    result = scan_permutation(
        np.array([0, 1, 2, 3], dtype=np.int64),
        nu,
        nu_empty=0.0,
        nu_full=1.0,
        truncation=Truncation(kind="performance", eps=1e-9),
    )
    assert result.truncated is True
    assert result.prefix_len == 1
    assert result.marginals[0] == 1.0
    assert float(result.marginals[1:].sum()) == 0.0


def test_performance_truncation_at_the_last_point_is_not_a_truncation():
    def nu(subset):
        return float(len(subset))

    result = scan_permutation(
        np.array([0, 1, 2, 3], dtype=np.int64),
        nu,
        nu_empty=0.0,
        nu_full=4.0,
        truncation=Truncation(kind="performance", eps=0.5),
    )
    assert result.truncated is False
    assert result.prefix_len == 4


def test_marginal_truncation_stops_after_patience():
    def nu(subset):
        return 1e-6 * len(subset)

    result = scan_permutation(
        np.array([0, 1, 2], dtype=np.int64),
        nu,
        nu_empty=0.0,
        nu_full=3e-6,
        truncation=Truncation(kind="marginal", eps=1e-3, patience=2),
    )
    assert result.truncated is True
    assert result.prefix_len == 2


@pytest.mark.parametrize(
    "options",
    [{"kind": "bogus"}, {"eps": 0.0}, {"eps": -1.0}, {"patience": 0}],
)
def test_invalid_truncation_is_rejected(options):
    with pytest.raises(ValueError):
        Truncation(**options)


def test_marginals_are_indexed_by_data_index_not_scan_position():
    """A point's marginal must land at its own index, whatever its position."""
    weights = [10.0, 20.0, 30.0]

    def nu(subset):
        return float(sum(weights[index] for index in subset))

    order = np.array([2, 0, 1], dtype=np.int64)
    result = scan_permutation(order, nu, nu_empty=0.0, nu_full=60.0)
    np.testing.assert_allclose(result.marginals, weights, atol=1e-12)
