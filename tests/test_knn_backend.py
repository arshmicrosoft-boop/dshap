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


@requires_rust
def test_sybil_paths_agree_on_the_contract_not_on_the_numbers() -> None:
    """Both backends zero out clones. They disagree on how the rest splits.

    ``sybil_epsilon`` means different things on the two paths:

    * NumPy (``_sybil_col_coalesce``) groups near-duplicate *neighbours per
      query* into clusters with mean utility, runs the recurrence over clusters,
      and awards the cluster value to the first-seen member -- efficiency holds
      over the deduplicated game.
    * Rust (``filter_first_seen_unique_fast``) deduplicates rows once, up front,
      and evaluates the recurrence on what is left.

    Both are Sybil-resistant; they are not the same estimator. On this fixture
    the per-row values differ by up to ~55%. That is exactly what this file
    exists to surface, so it is pinned rather than hidden: the shared contract
    is asserted below, and the numeric parity case is an explicit strict xfail
    so a future change to either path cannot alter the divergence silently.

    Operational consequence: settlement must run end to end on one backend.
    """
    train, labels, queries, query_labels = _sybil_fixture()
    numpy_result = knn_shapley(
        train, labels, queries, query_labels, k=5, sybil_epsilon=1e-9, backend="numpy"
    )
    rust_result = knn_shapley(
        train, labels, queries, query_labels, k=5, sybil_epsilon=1e-9, backend="rust"
    )

    # 1. Clones receive nothing, on either path.
    for result in (numpy_result, rust_result):
        assert result.phi[10] == 0.0
        assert result.phi[11] == 0.0

    # 2. NumPy conserves efficiency in *its own* game: it runs the recurrence
    #    over the coalesced clusters and reports that game's value. (Comparing
    #    NumPy's total to Rust's nu_full, as the old test did, compares two
    #    different games.) Rust does not conserve it -- see the xfail below.
    assert float(numpy_result.phi.sum()) == pytest.approx(numpy_result.nu_full, abs=1e-9)


@requires_rust
@pytest.mark.xfail(
    strict=True,
    reason=(
        "Value goes missing on the Rust sybil path: it reports nu_full for the "
        "full set but scores only the deduplicated rows, so sum(phi)=0.8212 "
        "against nu_full=0.92 on this fixture (~11% unallocated). That is an "
        "accounting defect, not a rounding artifact -- settlement built on it "
        "would under-pay the pool. See docs/SECURITY.md #14."
    ),
)
def test_rust_sybil_path_conserves_efficiency() -> None:
    """Σφ must equal the value the backend reports it distributed.

    Efficiency is the axiom that makes payouts settle: if the reported nu_full
    is higher than what the rows were awarded, the difference is lost. NumPy
    satisfies this; Rust currently does not when dedup is active.
    """
    train, labels, queries, query_labels = _sybil_fixture()
    rust_result = knn_shapley(
        train, labels, queries, query_labels, k=5, sybil_epsilon=1e-9, backend="rust"
    )
    assert float(rust_result.phi.sum()) == pytest.approx(rust_result.nu_full, abs=1e-9)


@requires_rust
@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known divergence: NumPy coalesces near-duplicate neighbours per query "
        "(mean-utility clusters), Rust deduplicates rows before the recurrence. "
        "Aligning them changes payouts, so it needs a deliberate decision; see "
        "docs/SECURITY.md #14."
    ),
)
def test_parity_holds_with_sybil_coalescing() -> None:
    train, labels, queries, query_labels = _sybil_fixture()
    numpy_result = knn_shapley(
        train, labels, queries, query_labels, k=5, sybil_epsilon=1e-9, backend="numpy"
    )
    rust_result = knn_shapley(
        train, labels, queries, query_labels, k=5, sybil_epsilon=1e-9, backend="rust"
    )
    np.testing.assert_allclose(rust_result.phi, numpy_result.phi, rtol=1e-9, atol=1e-9)
