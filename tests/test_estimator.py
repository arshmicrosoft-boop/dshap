"""Diagnostics: intervals and rank statistics."""

from __future__ import annotations

import numpy as np
import pytest

from dshap.estimator import confidence_interval, rankdata, spearman, split_half_rank_stability


def test_confidence_interval_is_symmetric_around_the_estimate():
    lower, upper = confidence_interval([1.0, -1.0], [0.5, 0.5], level=0.95)
    np.testing.assert_allclose((lower + upper) / 2.0, [1.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(upper - lower, [2 * 1.959963984540054 * 0.5] * 2, atol=1e-9)


def test_invalid_level_is_rejected():
    with pytest.raises(ValueError, match="level"):
        confidence_interval([0.0], [1.0], level=1.5)


def test_rankdata_averages_ties():
    np.testing.assert_allclose(rankdata([10, 20, 20, 30]), [1.0, 2.5, 2.5, 4.0])


def test_spearman_extremes():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_spearman_handles_constant_input():
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))


def test_split_half_stability_is_high_for_a_stable_signal():
    rng = np.random.default_rng(0)
    signal = rng.normal(size=6)
    samples = signal + rng.normal(scale=1e-3, size=(200, 6))
    rho = split_half_rank_stability(samples)
    assert rho > 0.9


def test_split_half_needs_enough_permutations():
    assert np.isnan(split_half_rank_stability(np.zeros((3, 2))))
