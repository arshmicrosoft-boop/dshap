"""Shared fixtures: small, deliberately separable datasets."""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest


def _write_tabular(path: Path, *, n: int, dim: int, classes: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % classes
    features = rng.normal(size=(n, dim)) + 3.0 * labels[:, None]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*(f"x{index}" for index in range(dim)), "label"])
        for row in range(n):
            writer.writerow([*(f"{value:.12f}" for value in features[row]), f"class{labels[row]}"])
    return path


@pytest.fixture
def make_csv(tmp_path: Path) -> Callable[..., Path]:
    def factory(
        name: str = "data.csv",
        *,
        n: int = 12,
        dim: int = 3,
        classes: int = 2,
        seed: int = 0,
    ) -> Path:
        return _write_tabular(tmp_path / name, n=n, dim=dim, classes=classes, seed=seed)

    return factory


@pytest.fixture
def make_embeddings(tmp_path: Path) -> Callable[..., tuple[Path, Path]]:
    def factory(
        *,
        n: int = 24,
        dim: int = 4,
        classes: int = 2,
        seed: int = 0,
        names: tuple[str, str] = ("vectors.npy", "labels.npy"),
    ) -> tuple[Path, Path]:
        rng = np.random.default_rng(seed)
        labels = np.arange(n) % classes
        vectors = rng.normal(size=(n, dim)) + 2.5 * labels[:, None]
        vectors_path = tmp_path / names[0]
        labels_path = tmp_path / names[1]
        np.save(vectors_path, vectors)
        np.save(labels_path, np.array([f"class{value}" for value in labels]))
        return vectors_path, labels_path

    return factory
