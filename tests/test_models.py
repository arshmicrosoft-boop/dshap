"""Whitelisted models are deterministic and the task exposes a real empty value."""

from __future__ import annotations

import numpy as np
import pytest

from dshap.models import (
    AVAILABLE_MODELS,
    ModelError,
    ModelSpec,
    TabularTask,
    accuracy,
    predict,
)


def dataset(n=40, dim=3, *, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 2
    features = rng.normal(size=(n, dim)) + 2.5 * labels[:, None]
    return features, labels


def test_available_models_are_exactly_the_whitelist():
    assert AVAILABLE_MODELS == ("ridge", "centroid")
    for name in AVAILABLE_MODELS:
        assert ModelSpec.from_name(name).kind == name
    with pytest.raises(ModelError, match="unknown model"):
        ModelSpec.from_name("pickle")


def test_models_are_deterministic_and_separable():
    features, labels = dataset()
    train, train_labels = features[:30], labels[:30]
    queries, query_labels = features[30:], labels[30:]
    for name in AVAILABLE_MODELS:
        spec = ModelSpec.from_name(name)
        first = predict(train, train_labels, queries, spec, n_classes=2)
        second = predict(train, train_labels, queries, spec, n_classes=2)
        assert first.tobytes() == second.tobytes()
        assert accuracy(train, train_labels, queries, query_labels, spec, n_classes=2) > 0.8


def test_ridge_handles_a_missing_class_without_changing_the_output_space():
    features, labels = dataset()
    train = features[labels == 0]
    train_labels = labels[labels == 0]
    spec = ModelSpec.from_name("ridge")
    predictions = predict(train, train_labels, features, spec, n_classes=2)
    assert predictions.shape == (features.shape[0],)
    assert set(predictions).issubset({0, 1})
    # A class absent from the coalition must never be predicted, even if its
    # zero score would beat negative scores for the class that is present.
    assert set(predictions) == {0}


@pytest.mark.parametrize("name", AVAILABLE_MODELS)
def test_models_never_predict_an_absent_class(name):
    features, labels = dataset()
    train = features[labels == 0]
    train_labels = labels[labels == 0]
    spec = ModelSpec.from_name(name)
    predictions = predict(train, train_labels, features, spec, n_classes=2)
    assert set(predictions) == {0}


def test_labels_outside_the_declared_class_range_are_rejected():
    features, labels = dataset()
    with pytest.raises(ModelError, match="labels must be"):
        predict(features, labels + 2, features, ModelSpec.from_name("ridge"), n_classes=2)


def test_tabular_task_empty_coalition_is_zero_and_matches_direct_accuracy():
    features, labels = dataset()
    task = TabularTask(
        features=features[:30],
        labels=labels[:30],
        validation_features=features[30:],
        validation_labels=labels[30:],
        model=ModelSpec.from_name("centroid"),
        n_classes=2,
    )
    assert task(()) == 0.0
    subset = (0, 3, 5, 7)
    expected = accuracy(
        task.features[list(subset)],
        task.labels[list(subset)],
        task.validation_features,
        task.validation_labels,
        task.model,
        n_classes=2,
    )
    assert task(subset) == pytest.approx(expected, abs=1e-15)


def test_tabular_task_rejects_out_of_range_indices():
    features, labels = dataset()
    task = TabularTask(
        features=features[:10],
        labels=labels[:10],
        validation_features=features[10:],
        validation_labels=labels[10:],
        model=ModelSpec.from_name("ridge"),
        n_classes=2,
    )
    with pytest.raises(ModelError, match="outside"):
        task((0, 99))


def test_alpha_must_be_positive():
    with pytest.raises(ModelError, match="alpha"):
        ModelSpec(kind="ridge", alpha=0.0)
