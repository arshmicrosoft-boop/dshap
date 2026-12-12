"""Quickstart: value a dataset and commit to the payout in 30 seconds.

This is the shortest path through the product, using only NumPy and the Python
package — no Rust toolchain, no Foundry, no Hugging Face download:

    1. write a small CSV with two useful columns and some noise,
    2. run a truncated-Monte-Carlo valuation through the public job API,
    3. print the ranking, and
    4. build the payout manifest and verify it offline.

Every number below is reproducible: the seed, the split and the permutation
stream are all fixed.

    python examples/01_quickstart.py

For the full protocol (Merkle proofs against a Solidity escrow), see
``docs/MANIFEST.md``. For the exact/Nyquist-quality oracle, see
``examples/02_noise_detection.py``.
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import numpy as np

from dshap.jobs import JobSpec, run_job
from dshap.manifest import verify_manifest

ROWS = 40
GOOD_ROWS = 30
DIM = 3


def write_dataset(path: Path) -> None:
    """Write a CSV where the first ``GOOD_ROWS`` rows are separable and the rest are noise.

    The evaluator is a ridge classifier on the features, so rows that sit on the
    right side of the class boundary are worth more than rows whose features
    contradict their label.
    """
    rng = np.random.default_rng(2024)
    labels = np.arange(ROWS) % 2
    features = rng.normal(size=(ROWS, DIM)) + 3.0 * labels[:, None]

    # The last ten rows get the *other* class's label. That usually costs them
    # value, but not always -- a contradicted row can still help the model, which
    # is exactly why the valuation is measured rather than assumed.
    features[GOOD_ROWS:] = rng.normal(size=(ROWS - GOOD_ROWS, DIM))
    labels[GOOD_ROWS:] = 1 - labels[GOOD_ROWS:]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*(f"x{index}" for index in range(DIM)), "label"])
        for row in range(ROWS):
            writer.writerow(
                [
                    *(f"{value:.12f}" for value in features[row]),
                    f"class{labels[row]}",
                ]
            )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="dshap-quickstart-") as scratch:
        root = Path(scratch)
        dataset = root / "dataset.csv"
        write_dataset(dataset)

        # One call does validation, admission control, estimation, and both
        # artifacts. `home` is where the job store, values and manifest land.
        spec = JobSpec.from_dict(
            {
                "estimator": "tmc",
                "data": str(dataset),
                "label_column": "label",
                "model": "ridge",
                "validation_fraction": 0.25,
                "n_permutations": 200,
                "seed": 0,
            }
        )
        result = run_job(spec, home=root / "state")

        order = np.argsort(-result.table.phi)
        diagnostics = result.table.metadata["diagnostics"]
        print(f"rows valued      : {result.table.n}")
        print(f"permutations     : {spec.n_permutations}")
        print(f"efficiency error : {diagnostics['efficiency_residual']:.3e}")
        print()
        print(f"{'rank':>4}  {'row_id':>12}  {'phi':>10}")
        for rank, index in enumerate(order[:6], start=1):
            print(f"{rank:>4}  {result.table.row_ids[index]:>12}  {result.table.phi[index]:>10.4f}")
        print()

        # The manifest is the settlement primitive: canonical bytes, a Merkle root
        # over row hashes, integer basis points that sum to exactly 10 000.
        manifest = result.manifest
        verification = verify_manifest(manifest)
        totals = manifest.get("totals")
        if not isinstance(totals, dict):
            raise TypeError("manifest is missing its totals block")

        print(f"manifest         : {result.manifest_path}")
        print(f"merkle root      : {verification.merkle_root}")
        print(f"payout bps total : {totals['payout_bps']} (must be 10000)")
        print(f"self sha256      : {verification.self_sha256}")
        print()
        print(f"top payout       : {manifest['rows'][order[0]]['payout_bps']} bps")
        print()
        print("Verified offline. Any third party can recompute these bytes with")
        print("  dshap manifest verify --manifest <file>")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
