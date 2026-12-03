"""Execution invariants: worker count and resumption must not change a number."""

from __future__ import annotations

import numpy as np
import pytest

from dshap.games import SyntheticGame
from dshap.runner import Checkpoint, PermutationSample
from dshap.tmc import tmc_shapley


def test_checkpoint_roundtrip(tmp_path):
    log = Checkpoint(tmp_path / "ck.bin", 3)
    sample = PermutationSample(
        index=7,
        marginals=np.array([0.1, -0.2, 0.3]),
        truncated=True,
        prefix_len=2,
    )
    log.append(sample)
    loaded = log.load()
    assert list(loaded) == [7]
    assert loaded[7].marginals.tobytes() == sample.marginals.tobytes()
    assert loaded[7].truncated is True
    assert loaded[7].prefix_len == 2


def test_torn_trailing_record_is_discarded(tmp_path):
    path = tmp_path / "ck.bin"
    log = Checkpoint(path, 3)
    log.append(PermutationSample(0, np.zeros(3), False, 3))
    with path.open("ab") as handle:
        handle.write(b"\x00" * 20)  # a killed process mid-write
    loaded = log.load()
    assert list(loaded) == [0]
    # The partial tail is removed, so the next append starts on a record boundary.
    assert path.stat().st_size == len(b"DSHCK1\x00\x00") + 8 + log.record_size()


def test_append_after_a_torn_tail_keeps_later_records_readable(tmp_path):
    path = tmp_path / "ck.bin"
    log = Checkpoint(path, 3)
    log.append(PermutationSample(0, np.array([0.1, 0.2, 0.3]), False, 3))
    with path.open("ab") as handle:
        handle.write(b"\xff" * 20)  # torn record: header plus part of the body
    assert list(log.load()) == [0]

    log.append(PermutationSample(1, np.array([0.4, 0.5, 0.6]), True, 2))
    loaded = log.load()
    assert sorted(loaded) == [0, 1]
    assert loaded[1].marginals.tobytes() == np.array([0.4, 0.5, 0.6]).tobytes()
    assert loaded[1].truncated is True
    assert loaded[1].prefix_len == 2


def test_checkpoint_rejects_a_different_game_size(tmp_path):
    path = tmp_path / "ck.bin"
    Checkpoint(path, 3).append(PermutationSample(0, np.zeros(3), False, 3))
    with pytest.raises(ValueError, match="n=3"):
        Checkpoint(path, 4).load()


def test_worker_count_does_not_change_the_result():
    game = SyntheticGame(6, seed=17)
    serial = tmc_shapley(game, 6, n_permutations=120, seed=3)
    parallel = tmc_shapley(game, 6, n_permutations=120, seed=3, workers=3, chunk_size=7)
    assert parallel.phi.tobytes() == serial.phi.tobytes()
    assert parallel.stderr.tobytes() == serial.stderr.tobytes()


def test_resume_reproduces_an_uninterrupted_run(tmp_path):
    game = SyntheticGame(6, seed=8)
    path = tmp_path / "run.ck"

    first = tmc_shapley(game, 6, n_permutations=100, seed=5, checkpoint=path)
    assert first.resumed_from == 0

    resumed = tmc_shapley(game, 6, n_permutations=200, seed=5, checkpoint=path)
    assert resumed.resumed_from == 100

    uninterrupted = tmc_shapley(game, 6, n_permutations=200, seed=5)
    assert resumed.phi.tobytes() == uninterrupted.phi.tobytes()
    assert resumed.stderr.tobytes() == uninterrupted.stderr.tobytes()
    assert resumed.truncation_rate == uninterrupted.truncation_rate


def test_parallel_requires_a_picklable_value_function():
    def untyped_closure(subset):
        return float(len(subset))

    with pytest.raises(ValueError, match="picklable"):
        tmc_shapley(untyped_closure, 3, n_permutations=4, workers=2)


def test_cache_is_rejected_with_multiple_workers():
    from dshap.value import DictCache

    with pytest.raises(ValueError, match="cache cannot be shared"):
        tmc_shapley(SyntheticGame(3, seed=0), 3, n_permutations=4, workers=2, cache=DictCache())


def test_samples_are_retained_on_request():
    game = SyntheticGame(4, seed=1)
    result = tmc_shapley(game, 4, n_permutations=25, seed=2, keep_samples=True)
    assert result.samples is not None
    assert result.samples.shape == (25, 4)
    np.testing.assert_allclose(result.samples.mean(axis=0), result.phi, atol=1e-12)
