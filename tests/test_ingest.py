"""Ingestion: parsed-record identity, deterministic splits, no silent repairs."""

from __future__ import annotations

import numpy as np
import pytest

from dshap.ingest import (
    EmbeddingError,
    IngestError,
    read_csv,
    read_embeddings,
    train_validation_split,
)
from dshap.ingest.embeddings import train_validation_split_embeddings


def test_csv_round_trip_records_and_hashes(make_csv):
    path = make_csv(n=8, dim=2)
    data = read_csv(path, label_column="label")
    assert data.n == 8
    assert data.dim == 2
    assert data.feature_names == ("x0", "x1")
    assert data.label_names == ("class0", "class1")
    assert data.row_ids[0] == "row-000000"
    assert len(set(data.row_sha256)) == 8
    assert len(data.row_sha256[0]) == 64


def test_record_hash_ignores_serialisation_noise(tmp_path):
    first = tmp_path / "a.csv"
    second = tmp_path / "b.csv"
    first.write_text("x,label\n1.5,yes\n2.5,no\n", encoding="utf-8")
    second.write_text('"x","label"\n"1.5","yes"\n"2.5","no"\n', encoding="utf-8")
    left = read_csv(first, label_column="label")
    right = read_csv(second, label_column="label")
    assert left.row_sha256 == right.row_sha256


def test_non_numeric_feature_is_rejected_with_a_line_number(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("x,label\n1,a\nnot-a-number,b\n", encoding="utf-8")
    with pytest.raises(IngestError, match=":3:"):
        read_csv(path, label_column="label")


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_non_finite_feature_is_rejected_with_a_line_number(tmp_path, value):
    path = tmp_path / "bad.csv"
    path.write_text(f"x,label\n1,a\n{value},b\n", encoding="utf-8")
    with pytest.raises(IngestError, match=":3: non-finite"):
        read_csv(path, label_column="label")


def test_missing_field_is_rejected(tmp_path):
    path = tmp_path / "short.csv"
    path.write_text("x,label\n1\n2,b\n", encoding="utf-8")
    with pytest.raises(IngestError, match=":2: missing value"):
        read_csv(path, label_column="label")


def test_extra_fields_are_rejected(tmp_path):
    path = tmp_path / "long.csv"
    path.write_text("x,label\n1,a,extra\n2,b\n", encoding="utf-8")
    with pytest.raises(IngestError, match="too many fields"):
        read_csv(path, label_column="label")


def test_duplicate_column_names_are_rejected(tmp_path):
    path = tmp_path / "dup.csv"
    path.write_text("x,x,label\n1,2,a\n3,4,b\n", encoding="utf-8")
    with pytest.raises(IngestError, match="duplicate column"):
        read_csv(path, label_column="label")


def test_missing_label_column_is_rejected(make_csv):
    path = make_csv()
    with pytest.raises(IngestError, match="label column"):
        read_csv(path, label_column="target")


def test_split_is_deterministic_disjoint_and_complete(make_csv):
    data = read_csv(make_csv(n=20), label_column="label")
    first_train, first_validation = train_validation_split(data, seed=7)
    second_train, second_validation = train_validation_split(data, seed=7)
    assert first_train.row_ids == second_train.row_ids
    assert first_validation.row_ids == second_validation.row_ids
    assert set(first_train.row_ids).isdisjoint(first_validation.row_ids)
    assert set(first_train.row_ids) | set(first_validation.row_ids) == set(data.row_ids)


def test_embeddings_round_trip_and_split(make_embeddings):
    vectors, labels = make_embeddings(n=20)
    data = read_embeddings(vectors, labels)
    assert data.n == 20
    assert data.dim == 4
    assert data.label_names == ("class0", "class1")
    train, validation = train_validation_split_embeddings(data, validation_fraction=0.25, seed=3)
    assert train.n + validation.n == data.n
    assert set(train.row_ids).isdisjoint(validation.row_ids)


def test_embedding_row_hash_is_content_addressed(make_embeddings):
    vectors, labels = make_embeddings(n=6)
    data = read_embeddings(vectors, labels)
    moved = np.load(vectors)
    np.save(vectors, moved.copy())
    again = read_embeddings(vectors, labels)
    assert data.row_sha256 == again.row_sha256


def test_embedding_shape_mismatch_is_rejected(tmp_path):
    np.save(tmp_path / "v.npy", np.zeros((3, 2)))
    np.save(tmp_path / "l.npy", np.array(["a", "b"]))
    with pytest.raises(EmbeddingError, match="labels"):
        read_embeddings(tmp_path / "v.npy", tmp_path / "l.npy")


def test_embeddings_need_at_least_two_rows_and_one_feature(tmp_path):
    np.save(tmp_path / "one.npy", np.zeros((1, 2)))
    np.save(tmp_path / "one_label.npy", np.array(["a"]))
    with pytest.raises(EmbeddingError, match="at least 2"):
        read_embeddings(tmp_path / "one.npy", tmp_path / "one_label.npy")

    np.save(tmp_path / "flat.npy", np.zeros((3, 0)))
    np.save(tmp_path / "flat_label.npy", np.array(["a", "b", "a"]))
    with pytest.raises(EmbeddingError, match="at least one feature"):
        read_embeddings(tmp_path / "flat.npy", tmp_path / "flat_label.npy")
