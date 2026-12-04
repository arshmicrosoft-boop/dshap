"""Pruning: explicit policies, deterministic masks, and reproducible artifacts."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from dshap.ingest import read_csv, read_embeddings
from dshap.prune import (
    PruneError,
    filter_values,
    plan_prune,
    row_position,
    write_prune_report,
    write_pruned_csv,
    write_pruned_embeddings,
)
from dshap.results import ValuesTable, read_values, write_values


def table_for(values, *, ids=None):
    phi = np.asarray(values, dtype=np.float64)
    if ids is None:
        ids = [f"row-{index:06d}" for index in range(phi.shape[0])]
    return ValuesTable(
        row_ids=tuple(ids),
        row_sha256=tuple(f"{index:064x}" for index in range(phi.shape[0])),
        phi=phi,
        stderr=np.zeros_like(phi),
        metadata={"run": {"estimator": "exact"}},
    )


def test_negative_policy_keeps_zero_and_positive_rows():
    table = table_for([-0.5, 0.0, 0.25, -1.0])
    plan = plan_prune(table, drop_negative=True)
    assert list(plan.keep) == [False, True, True, False]
    assert plan.report["rows_removed"] == 2
    assert plan.report["value_recovered"] == pytest.approx(1.5)
    assert plan.report["value_removed"] == pytest.approx(-1.5)


def test_bottom_pct_drops_an_exact_count_and_breaks_ties_by_row_id():
    table = table_for(
        [0.1, -0.2, 0.1, 0.3], ids=["row-000000", "row-000001", "row-000002", "row-000003"]
    )
    plan = plan_prune(table, drop_bottom_pct=50.0)
    # Two lowest values; the tie at 0.1 is broken by row id.
    assert list(plan.keep) == [False, False, True, True]
    assert plan.report["rows_removed"] == 2
    assert plan.report["threshold"] == pytest.approx(0.1)


def test_bottom_pct_never_removes_every_row():
    table = table_for([1.0, 2.0])
    plan = plan_prune(table, drop_bottom_pct=99.9)
    assert plan.report["rows_kept"] == 1
    assert plan.report["rows_removed"] == 1


def test_bottom_pct_requires_a_row_to_keep():
    with pytest.raises(PruneError, match="at least 2 rows"):
        plan_prune(table_for([1.0]), drop_bottom_pct=50.0)


def test_threshold_policy_is_inclusive():
    table = table_for([-0.1, 0.0, 0.1])
    plan = plan_prune(table, threshold=0.0)
    assert list(plan.keep) == [False, True, True]
    assert plan.report["threshold"] == 0.0


def test_policy_must_be_unambiguous():
    table = table_for([1.0])
    with pytest.raises(PruneError, match="exactly one"):
        plan_prune(table)
    with pytest.raises(PruneError, match="exactly one"):
        plan_prune(table, drop_negative=True, threshold=0.0)


@pytest.mark.parametrize("pct", [0.0, 100.0, -1.0, float("nan")])
def test_invalid_bottom_pct_is_rejected(pct):
    with pytest.raises(PruneError, match="drop_bottom_pct"):
        plan_prune(table_for([1.0, 2.0]), drop_bottom_pct=pct)


def test_non_finite_values_are_rejected():
    with pytest.raises(PruneError, match="non-finite"):
        plan_prune(table_for([1.0, float("nan")]), drop_negative=True)


def test_filter_values_preserves_provenance_and_records_the_plan():
    table = table_for([-0.5, 0.2, 0.4])
    plan = plan_prune(table, drop_negative=True)
    filtered = filter_values(table, plan)
    assert filtered.row_ids == ("row-000001", "row-000002")
    assert filtered.row_sha256 == table.row_sha256[1:]
    assert filtered.metadata["prune"]["rows_removed"] == 1
    assert filtered.metadata["run"] == {"estimator": "exact"}


def test_row_position_rejects_foreign_ids():
    assert row_position("row-000042") == 42
    with pytest.raises(PruneError, match="does not start"):
        row_position("id-1")
    with pytest.raises(PruneError, match="no numeric"):
        row_position("row-abc")


def test_write_pruned_csv_keeps_header_and_selected_rows(tmp_path):
    source = tmp_path / "data.csv"
    source.write_text("x,label\n1,a\n2,b\n3,c\n4,d\n", encoding="utf-8")
    destination = tmp_path / "pruned.csv"
    write_pruned_csv(source, destination, (0, 2))
    with destination.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows == [["x", "label"], ["1", "a"], ["3", "c"]]
    parsed = read_csv(destination, label_column="label")
    assert parsed.n == 2


def test_write_pruned_csv_rejects_out_of_range_indices(tmp_path):
    source = tmp_path / "data.csv"
    source.write_text("x,label\n1,a\n2,b\n", encoding="utf-8")
    destination = tmp_path / "out.csv"
    with pytest.raises(PruneError, match="outside"):
        write_pruned_csv(source, destination, (0, 5))
    assert not destination.exists()
    assert list(tmp_path.glob("out.csv.*.tmp")) == []


def test_write_pruned_csv_refuses_to_overwrite_the_source(tmp_path):
    source = tmp_path / "data.csv"
    source.write_text("x,label\n1,a\n2,b\n", encoding="utf-8")
    with pytest.raises(PruneError, match="overwrite"):
        write_pruned_csv(source, source, (0,))


def test_write_pruned_embeddings_refuses_to_overwrite_the_source(make_embeddings, tmp_path):
    vectors, labels = make_embeddings(n=6)
    with pytest.raises(PruneError, match="overwrite"):
        write_pruned_embeddings(vectors, labels, vectors, tmp_path / "labels-out.npy", (0,))


def test_write_pruned_embeddings_round_trips(make_embeddings, tmp_path):
    vectors, labels = make_embeddings(n=6)
    original = read_embeddings(vectors, labels)
    out_vectors = tmp_path / "kept.npy"
    out_labels = tmp_path / "kept-labels.npy"
    write_pruned_embeddings(vectors, labels, out_vectors, out_labels, (0, 2, 4))
    kept = read_embeddings(out_vectors, out_labels)
    assert kept.n == 3
    np.testing.assert_array_equal(kept.vectors, original.vectors[[0, 2, 4]])
    np.testing.assert_array_equal(kept.labels, original.labels[[0, 2, 4]])


def test_pruned_values_round_trip(tmp_path):
    table = table_for([-0.5, 0.2, 0.4])
    plan = plan_prune(table, drop_negative=True)
    filtered = filter_values(table, plan)
    path = tmp_path / "values.json"
    write_values(path, filtered)
    assert read_values(path).row_ids == ("row-000001", "row-000002")


def test_report_is_canonical_json(tmp_path):
    report = {"b": 2, "a": 1}
    path = tmp_path / "report.json"
    write_prune_report(path, report)
    assert path.read_text(encoding="utf-8") == '{\n  "a": 1,\n  "b": 2\n}\n'
