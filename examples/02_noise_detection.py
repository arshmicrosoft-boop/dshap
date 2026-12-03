"""Find deliberately corrupted labels with exact Shapley values.

Sixteen rows is small enough for the exhaustive oracle, so every number printed
here is exact, not sampled. The last four labels are flipped before valuation;
they should end up near the bottom of the ranking.

    uv run python examples/02_noise_detection.py
"""

from __future__ import annotations

import numpy as np

from dshap.exact import exact_shapley
from dshap.models import ModelSpec, TabularTask


def main() -> int:
    rng = np.random.default_rng(7)
    clean_count, noisy_count, dim = 12, 4, 2
    n = clean_count + noisy_count

    clean_labels = np.arange(clean_count) % 2
    clean_features = rng.normal(size=(clean_count, dim)) + 3.0 * clean_labels[:, None]

    noisy_labels = np.arange(noisy_count) % 2
    noisy_features = rng.normal(size=(noisy_count, dim)) + 3.0 * noisy_labels[:, None]
    corrupted = 1 - noisy_labels

    features = np.vstack([clean_features, noisy_features])
    labels = np.concatenate([clean_labels, corrupted])

    validation_labels = np.arange(40) % 2
    validation_features = rng.normal(size=(40, dim)) + 3.0 * validation_labels[:, None]

    task = TabularTask(
        features=features,
        labels=labels,
        validation_features=validation_features,
        validation_labels=validation_labels,
        model=ModelSpec.from_name("centroid"),
        n_classes=2,
    )
    result = exact_shapley(task, n)
    order = np.argsort(-result.phi)

    print(f"exact Shapley over {n} rows ({result.n_subsets} coalitions)")
    print(f"nu(empty)={result.nu_empty:.4f}  nu(full)={result.nu_full:.4f}")
    print(f"efficiency residual={result.efficiency_residual:.3e}")
    print()
    print(f"{'rank':>5}  {'row':>5}  {'kind':>8}  {'label':>5}  {'phi':>12}")
    for rank, index in enumerate(order, start=1):
        kind = "clean" if index < clean_count else "flipped"
        print(f"{rank:>5}  {index:>5}  {kind:>8}  {labels[index]:>5}  {result.phi[index]:>12.6f}")

    clean_mean = float(result.phi[:clean_count].mean())
    noisy_mean = float(result.phi[clean_count:].mean())
    print()
    print(f"mean phi, clean rows : {clean_mean:+.6f}")
    print(f"mean phi, flipped rows: {noisy_mean:+.6f}")
    if noisy_mean >= clean_mean:
        raise SystemExit("expected the corrupted rows to rank below the clean rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
