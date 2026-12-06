"""Tests for multi-validator basis-point aggregation (collusion resistance)."""

from __future__ import annotations

import numpy as np
import pytest

from dshap.aggregate import trimmed_aggregate


def test_unanimous_validators_pass_through():
    unanimous = [[1000, 3000, 6000]] * 5
    assert trimmed_aggregate(unanimous, alpha=0.2) == [1000, 3000, 6000]


def test_single_validator_no_trim():
    assert trimmed_aggregate([[1000, 9000]], alpha=0.2) == [1000, 9000]


def test_outlier_validator_is_trimmed():
    # Validator 5 tries to award everything to contributor 0.
    honest = [[2500, 2500, 2500, 2500], [2500, 2500, 2500, 2500],
              [2500, 2500, 2500, 2500], [2500, 2500, 2500, 2500]]
    colluding = [[10000, 0, 0, 0]]
    out = trimmed_aggregate(honest + colluding, alpha=0.2)
    # The outlier is the max on contributor 0 and the min elsewhere, so it is
    # trimmed on every coordinate with alpha=0.2 over 5 validators.
    assert out[0] == 2500
    assert sum(out) == 10_000


def test_result_always_sums_to_10000():
    rng = np.random.default_rng(42)
    for _ in range(50):
        raw = rng.dirichlet(np.ones(7) * 0.5, size=5) * 10_000
        out = trimmed_aggregate(raw, alpha=0.2)
        assert sum(out) == 10_000
        assert len(out) == 7


def test_drop_count_matches_alpha():
    # 10 validators, alpha=0.2 -> trim 2 each side, leaving 6 per coordinate.
    vectors = [[6000, 4000] for _ in range(6)] + [[10000, 0], [10000, 0], [0, 10000], [0, 10000]]
    out = trimmed_aggregate(vectors, alpha=0.2)
    assert sum(out) == 10_000
    # Interior 6 are (6000, 4000), so the result must equal that after apportioning.
    assert out == [6000, 4000]


def test_all_zero_input_splits_equally():
    out = trimmed_aggregate([[0, 0, 0], [0, 0, 0], [0, 0, 0]], alpha=0.2)
    assert sum(out) == 10_000
    assert len(out) == 3


def test_rejects_bad_shapes_and_inputs():
    with pytest.raises(ValueError):
        trimmed_aggregate([], alpha=0.2)
    with pytest.raises(ValueError):
        trimmed_aggregate(np.zeros((0, 3)), alpha=0.2)
    with pytest.raises(ValueError):
        trimmed_aggregate([[1000, np.nan, 9000]], alpha=0.2)
    with pytest.raises(ValueError):
        trimmed_aggregate([[1000, -5, 9005]], alpha=0.2)
    with pytest.raises(ValueError):
        trimmed_aggregate([[5000, 5000]], alpha=0.5)
    with pytest.raises(ValueError):
        trimmed_aggregate([[5000, 5000]], alpha=-0.1)
