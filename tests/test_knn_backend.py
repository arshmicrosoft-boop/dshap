"""Backend dispatch: the Rust kernel must be reachable *and* agree with NumPy.

The repository carries two implementations of the same recurrence (``knn.rs``
and ``knn/exact.py``). Until this module existed nothing compared them, so a
divergence -- in distance ordering, in the additive branch, in the Sybil
coalescing -- could only be found by reading both files.

The parity tests skip when the compiled extension is absent (a source checkout
without Rust), and run for real in CI, which builds the wheel before pytest.
"""

from __future__ import annotations

import numpy as np
import pytest

from dshap.knn import exact
from dshap.knn.exact import BACKENDS, KNNShapleyError, knn_shapley, rust_backend_available

requires_rust = pytest.mark.skipif(
    not rust_backend_available(),
    reason="compiled dshap-python extension not installed; CI builds it before pytest",
)

# The Rust kernel packs ``(distance, row_index)`` into one ``u64`` so it can
# sort with a single comparison, and distances are packed as ``f32``. The two
# engines can therefore only agree exactly up to f32 distance resolution: two
# rows closer than that may be ordered differently. That is the parity budget
# on the deduplicated path. Every *axiom* (efficiency, clone payout) is still
# asserted at 1e-12 per backend.
_SYBIL_RTOL = 1e-7
_SYBIL_ATOL = 1e-9


def _dataset(n: int = 40, m: int = 9, dim: int = 4, classes: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % classes
    queries_labels = np.arange(m) % classes
    train = rng.normal(size=(n, dim)) + 2.5 * labels[:, None]
    queries = rng.normal(size=(m, dim)) + 2.5 * queries_labels[:, None]
    return train, labels, queries, queries_labels


def test_backend_literal_is_the_documented_set() -> None:
    assert BACKENDS == ("numpy", "rust")


def test_unknown_backend_is_rejected() -> None:
    train, labels, queries, query_labels = _dataset()
    with pytest.raises(KNNShapleyError, match="unknown backend"):
        knn_shapley(train, labels, queries, query_labels, backend="gpu")  # type: ignore[arg-type]


def test_numpy_backend_is_the_default_and_is_recorded() -> None:
    train, labels, queries, query_labels = _dataset()
    result = knn_shapley(train, labels, queries, query_labels, k=5)
    assert result.backend == "numpy"


def test_rust_backend_rejects_continuous_kernels() -> None:
    """The extension only implements the label-match kernel; say so, don't guess."""
    train, labels, queries, query_labels = _dataset()
    with pytest.raises(KNNShapleyError, match="discrete"):
        knn_shapley(
            train,
            labels.astype(np.float64),
            queries,
            query_labels.astype(np.float64),
            utility="l1:0.5",
            backend="rust",
        )


def test_missing_extension_is_an_error_not_a_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Silently switching engines would silently switch the numbers."""
    train, labels, queries, query_labels = _dataset()

    def _unavailable() -> object:
        raise KNNShapleyError("backend='rust' requires the compiled dshap-python extension")

    monkeypatch.setattr(exact, "_rust_backend_module", _unavailable)
    with pytest.raises(KNNShapleyError, match="requires the compiled dshap-python extension"):
        knn_shapley(train, labels, queries, query_labels, backend="rust")


def test_rust_backend_reports_availability_consistently() -> None:
    assert isinstance(rust_backend_available(), bool)


@requires_rust
def test_parity_on_the_recurrence_branch() -> None:
    train, labels, queries, query_labels = _dataset(n=60, m=12, dim=8, classes=3)
    numpy_result = knn_shapley(train, labels, queries, query_labels, k=8, backend="numpy")
    rust_result = knn_shapley(train, labels, queries, query_labels, k=8, backend="rust")

    assert rust_result.backend == "rust"
    assert rust_result.branch == numpy_result.branch == "recurrence"
    assert rust_result.n == numpy_result.n
    assert rust_result.n_queries == numpy_result.n_queries
    assert rust_result.k == numpy_result.k
    assert rust_result.query_batch_size == numpy_result.query_batch_size
    # Same order -> same indicators -> bit-identical phi. The tolerance only
    # absorbs a possible reordering of exactly-tied distances (the Rust kernel
    # quantises distances to f32 when packing the sort key).
    np.testing.assert_allclose(rust_result.phi, numpy_result.phi, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(rust_result.nu_full, numpy_result.nu_full, rtol=1e-9, atol=1e-9)


@requires_rust
def test_parity_on_the_additive_branch() -> None:
    train, labels, queries, query_labels = _dataset(n=5, m=7, dim=3, classes=2)
    numpy_result = knn_shapley(train, labels, queries, query_labels, k=10, backend="numpy")
    rust_result = knn_shapley(train, labels, queries, query_labels, k=10, backend="rust")
    assert numpy_result.branch == rust_result.branch == "additive"
    np.testing.assert_allclose(rust_result.phi, numpy_result.phi, rtol=1e-9, atol=1e-9)


@requires_rust
def test_parity_is_independent_of_batch_size() -> None:
    """Both backends must give the same answer for any query batching."""
    train, labels, queries, query_labels = _dataset(n=30, m=10, dim=5)
    single = knn_shapley(
        train, labels, queries, query_labels, k=6, query_batch_size=1, backend="rust"
    )
    batched = knn_shapley(
        train, labels, queries, query_labels, k=6, query_batch_size=10, backend="rust"
    )
    np.testing.assert_allclose(single.phi, batched.phi, rtol=1e-12, atol=1e-12)


@requires_rust
def test_parity_holds_with_query_subsampling() -> None:
    """Subsampling happens in NumPy before dispatch, so both paths see one draw."""
    train, labels, queries, query_labels = _dataset(n=25, m=20, dim=4)
    numpy_result = knn_shapley(
        train, labels, queries, query_labels, k=5, max_queries=6, seed=3, backend="numpy"
    )
    rust_result = knn_shapley(
        train, labels, queries, query_labels, k=5, max_queries=6, seed=3, backend="rust"
    )
    assert rust_result.n_queries == numpy_result.n_queries == 6
    np.testing.assert_allclose(rust_result.phi, numpy_result.phi, rtol=1e-9, atol=1e-9)


def _sybil_fixture():
    train, labels, queries, query_labels = _dataset(n=20, m=5, dim=4)
    # Force exact duplicates so the dedup path actually runs (rows 10 and 11 are
    # copies of row 2).
    train[10] = train[2]
    train[11] = train[2]
    return train, labels, queries, query_labels


def test_sybil_dedup_is_first_seen_winner_take_all() -> None:
    """Clones score zero and the first-seen row keeps the whole contribution.

    ``sybil_epsilon`` is documented as first-seen winner-take-all, and this is
    the NumPy check that the implementation matches the documentation. The old
    code coalesced only *within a query's neighbourhood* and split the value
    across the cluster, which paid clones and still left the total short of
    ``nu_full``.
    """
    train, labels, queries, query_labels = _sybil_fixture()
    result = knn_shapley(
        train, labels, queries, query_labels, k=5, sybil_epsilon=1e-9, backend="numpy"
    )
    assert result.phi[10] == 0.0
    assert result.phi[11] == 0.0
    # The row they clone is not penalised for being copied.
    assert result.phi[2] > 0.0


def test_sybil_dedup_matches_scoring_the_deduplicated_dataset() -> None:
    """Deduplicating then scoring must equal scoring with dedup switched on.

    This is the strongest statement of the contract that does not need the Rust
    extension: the clones are removed from the game, so the unique rows must be
    paid exactly what they would be paid in a dataset that never contained the
    clones, and the reported ``nu_full`` is that deduplicated game's value.
    """
    train, labels, queries, query_labels = _sybil_fixture()
    deduped = knn_shapley(
        train, labels, queries, query_labels, k=5, sybil_epsilon=1e-9, backend="numpy"
    )

    keep = np.delete(np.arange(20), [10, 11])
    plain = knn_shapley(train[keep], labels[keep], queries, query_labels, k=5)

    np.testing.assert_allclose(deduped.phi[keep], plain.phi, rtol=1e-12, atol=1e-12)
    assert deduped.nu_full == pytest.approx(plain.nu_full, abs=1e-12)
    assert float(deduped.phi.sum()) == pytest.approx(deduped.nu_full, abs=1e-12)


def test_sybil_epsilon_zero_removes_exact_duplicates_only() -> None:
    """``eps == 0`` is a usable setting, not a kill switch.

    It used to mean different things on the two backends (Rust returned all
    zeros; NumPy clustered per query). Both now remove rows at distance zero and
    leave everything else alone.
    """
    train, labels, queries, query_labels = _sybil_fixture()
    zero_eps = knn_shapley(
        train, labels, queries, query_labels, k=5, sybil_epsilon=0.0, backend="numpy"
    )
    assert zero_eps.phi[10] == 0.0
    assert zero_eps.phi[11] == 0.0
    assert float(zero_eps.phi.sum()) == pytest.approx(zero_eps.nu_full, abs=1e-12)

    # Rows that merely look similar are not clones at eps == 0.
    similar = knn_shapley(
        train, labels, queries, query_labels, k=5, sybil_epsilon=1e-9, backend="numpy"
    )
    np.testing.assert_allclose(zero_eps.phi, similar.phi, rtol=1e-12, atol=1e-12)


def test_sybil_epsilon_rejects_negative_and_non_finite() -> None:
    train, labels, queries, query_labels = _sybil_fixture()
    for bad in (-1e-9, float("nan"), float("inf")):
        with pytest.raises(KNNShapleyError, match="sybil_epsilon"):
            knn_shapley(
                train,
                labels,
                queries,
                query_labels,
                k=5,
                sybil_epsilon=bad,
                backend="numpy",
            )


@requires_rust
def test_parity_holds_with_sybil_dedup() -> None:
    """Both backends must agree row for row on the dedup path.

    They did not before. NumPy coalesced near-duplicate *neighbours per query*
    while Rust deduplicated *rows* once up front: same flag, different
    estimator, up to ~55% per-row divergence on this fixture. Behind that, the
    Rust kernel also sorted a buffer sized for the *full* row count while the
    game was only the unique rows, so stale keys from the previous query were
    pulled into the game and payouts were scattered onto the wrong rows.
    """
    train, labels, queries, query_labels = _sybil_fixture()
    numpy_result = knn_shapley(
        train, labels, queries, query_labels, k=5, sybil_epsilon=1e-9, backend="numpy"
    )
    rust_result = knn_shapley(
        train, labels, queries, query_labels, k=5, sybil_epsilon=1e-9, backend="rust"
    )

    np.testing.assert_allclose(
        rust_result.phi, numpy_result.phi, rtol=_SYBIL_RTOL, atol=_SYBIL_ATOL
    )
    assert rust_result.nu_full == pytest.approx(numpy_result.nu_full, abs=1e-12)

    # Efficiency holds on both: nothing is left unallocated. This is the defect
    # this work exists for -- the Rust backend used to return sum(phi) = 0.8162
    # against nu_full = 0.92, silently stranding ~11% of the payout.
    for result in (numpy_result, rust_result):
        assert float(result.phi.sum()) == pytest.approx(result.nu_full, abs=1e-12)
        # Clones are paid exactly nothing.
        assert result.phi[10] == 0.0
        assert result.phi[11] == 0.0


@requires_rust
def test_parity_holds_with_sybil_epsilon_zero() -> None:
    """``eps == 0`` must agree too, including that it is not a no-op."""
    train, labels, queries, query_labels = _sybil_fixture()
    numpy_result = knn_shapley(
        train, labels, queries, query_labels, k=5, sybil_epsilon=0.0, backend="numpy"
    )
    rust_result = knn_shapley(
        train, labels, queries, query_labels, k=5, sybil_epsilon=0.0, backend="rust"
    )
    np.testing.assert_allclose(
        rust_result.phi, numpy_result.phi, rtol=_SYBIL_RTOL, atol=_SYBIL_ATOL
    )
    assert float(rust_result.phi.sum()) == pytest.approx(rust_result.nu_full, abs=1e-12)
    assert rust_result.phi[10] == 0.0
    assert rust_result.phi[11] == 0.0


@requires_rust
def test_parity_holds_with_sybil_epsilon_and_no_duplicates() -> None:
    """A positive epsilon on distinct rows must not panic or drift.

    The Rust exact mode indexed ``ratio[n_u - 1]`` on a vector of length
    ``n - 1``; with nothing deduplicated that read one element past the end.
    """
    train, labels, queries, query_labels = _dataset(n=24, m=6, dim=4)
    numpy_result = knn_shapley(
        train, labels, queries, query_labels, k=4, sybil_epsilon=1e-6, backend="numpy"
    )
    rust_result = knn_shapley(
        train, labels, queries, query_labels, k=4, sybil_epsilon=1e-6, backend="rust"
    )
    np.testing.assert_allclose(
        rust_result.phi, numpy_result.phi, rtol=_SYBIL_RTOL, atol=_SYBIL_ATOL
    )
    assert float(rust_result.phi.sum()) == pytest.approx(rust_result.nu_full, abs=1e-12)
