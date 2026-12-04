"""
Bittensor (TAO) Subnet Validator Integration for dshap.

Bittensor subnets that reward data collection or fine-tuning datasets face a
massive problem: miners submit duplicated, synthetic, or poisoned rows, and
validators lack a fast, deterministic way to score each miner's marginal
utility.

This drop-in module shows a Bittensor Subnet Validator how to use dshap in
their forward pass to:

1. Verify that each miner's submitted dataset shard matches their on-chain
   commitment root (via O(1) memory-bounded windowed streaming).
2. Run exact O(M·N log N) KNN-Shapley valuation against the validator's
   private ground-truth evaluation set.
3. Convert the resulting Hamilton basis points directly into Bittensor
   subtensor.set_weights() incentives.

Usage (inside a Bittensor validator's forward() or set_weights() loop):

    from bittensor_validator_hook import DshapBittensorScorer

    scorer = DshapBittensorScorer(k_neighbors=10)
    uids, weights = scorer.score_miner_submissions(
        miner_uids=[0, 1, 2, ...],
        miner_file_paths=["/data/miner0.jsonl", ...],
        committed_merkle_roots=["0xabc...", ...],
        miner_embeddings=np.ndarray(...),   # (N_miners, D)
        miner_labels=np.ndarray(...),       # (N_miners,)
        val_embeddings=np.ndarray(...),     # (M_val, D) - validator private holdout
        val_labels=np.ndarray(...),         # (M_val,)
    )
    # weights now ready for subtensor.set_weights(uids, weights)
"""

from __future__ import annotations

from typing import Sequence

import dshap_python as dshap
import numpy as np


class DshapBittensorScorer:
    """
    Scores miner dataset submissions via cryptographic provenance +
    exact KNN-Shapley valuation.

    Returns Bittensor-compatible (uids, normalized_weights) for
    subtensor.set_weights().
    """

    def __init__(self, k_neighbors: int = 10, records_per_chunk: int = 100_000):
        self.k = k_neighbors
        self.records_per_chunk = records_per_chunk

    def score_miner_submissions(
        self,
        miner_uids: Sequence[int],
        miner_file_paths: Sequence[str],
        committed_merkle_roots: Sequence[str],
        miner_embeddings: np.ndarray,
        miner_labels: np.ndarray,
        val_embeddings: np.ndarray,
        val_labels: np.ndarray,
    ) -> tuple[list[int], list[float]]:
        """
        Score each miner's dataset and return Bittensor weight vector.

        Args:
            miner_uids: Bittensor neuron UIDs (one per miner).
            miner_file_paths: Path to each miner's dataset shard (JSONL).
            committed_merkle_roots: On-chain Merkle root each miner committed.
            miner_embeddings: All miner embeddings, shape (N_miners, D).
            miner_labels: All miner labels, shape (N_miners,).
            val_embeddings: Validator's private holdout set, shape (M_val, D).
            val_labels: Validator's private holdout labels, shape (M_val,).

        Returns:
            (uids, weights) where weights sum to ~1.0 and are ready for
            subtensor.set_weights().
        """
        n_miners, dim = miner_embeddings.shape
        n_val = val_embeddings.shape[0]

        if len(miner_uids) != n_miners:
            raise ValueError(
                f"miner_uids length {len(miner_uids)} != n_miners {n_miners}"
            )
        if len(miner_file_paths) != n_miners:
            raise ValueError(
                f"miner_file_paths length {len(miner_file_paths)} != n_miners {n_miners}"
            )
        if len(committed_merkle_roots) != n_miners:
            raise ValueError(
                f"committed_merkle_roots length {len(committed_merkle_roots)} "
                f"!= n_miners {n_miners}"
            )

        # ------------------------------------------------------------------
        # Step 1: O(1) memory cryptographic provenance check
        # ------------------------------------------------------------------
        # Verify each miner's dataset shard matches their on-chain commitment.
        # If the computed Merkle root doesn't match, slash their weight to 0.
        valid_mask = np.ones(n_miners, dtype=bool)
        for idx, (path, expected_root) in enumerate(
            zip(miner_file_paths, committed_merkle_roots)
        ):
            try:
                computed_root, row_count = dshap.streaming_ingest(
                    path,
                    records_per_chunk=self.records_per_chunk,
                    solidity_compatible=True,
                )
                if (
                    computed_root.lower() != expected_root.lower()
                    or row_count == 0
                ):
                    valid_mask[idx] = False
            except Exception:
                # File missing, unreadable, or invalid -> slash to zero
                valid_mask[idx] = False

        # ------------------------------------------------------------------
        # Step 2: Exact O(M·N log N) KNN-Shapley valuation in Rust
        # ------------------------------------------------------------------
        # All miner embeddings are treated as one training pool; the Shapley
        # value measures each row's marginal contribution to validation
        # accuracy on the validator's private holdout set.
        raw_shapley = np.array(
            dshap.knn_shapley_py(
                miner_embeddings.ravel().tolist(),
                miner_labels.tolist(),
                val_embeddings.ravel().tolist(),
                val_labels.tolist(),
                n_miners,
                n_val,
                dim,
                self.k,
            ),
            dtype=np.float64,
        )

        # ------------------------------------------------------------------
        # Step 3: Zero out poisoned / negative-utility / tampered miners
        # ------------------------------------------------------------------
        clipped_scores = np.where(
            valid_mask, np.maximum(raw_shapley, 0.0), 0.0
        )
        total = float(np.sum(clipped_scores))

        if total > 0:
            weights = (clipped_scores / total).tolist()
        else:
            weights = [0.0] * n_miners

        return list(miner_uids), weights


def example_usage() -> None:
    """
    Example showing how to wire into a Bittensor validator forward pass.
    This is illustrative; wire into your actual subtensor instance.
    """
    # Synthetic example: 10 miners, 64-dimensional embeddings, 5 classes
    rng = np.random.default_rng(42)
    n_miners, dim = 10, 64
    n_val = 200

    miner_embeddings = rng.standard_normal((n_miners, dim)).astype(np.float64)
    miner_labels = rng.integers(0, 5, size=n_miners).astype(np.int64)
    val_embeddings = rng.standard_normal((n_val, dim)).astype(np.float64)
    val_labels = rng.integers(0, 5, size=n_val).astype(np.int64)

    miner_uids = list(range(n_miners))
    miner_file_paths = [f"/tmp/miner_{i}.jsonl" for i in range(n_miners)]
    committed_roots = ["0x" + "00" * 32] * n_miners  # placeholder roots

    scorer = DshapBittensorScorer(k_neighbors=10)
    uids, weights = scorer.score_miner_submissions(
        miner_uids=miner_uids,
        miner_file_paths=miner_file_paths,
        committed_merkle_roots=committed_roots,
        miner_embeddings=miner_embeddings,
        miner_labels=miner_labels,
        val_embeddings=val_embeddings,
        val_labels=val_labels,
    )

    print("UIDs:", uids)
    print("Weights:", [f"{w:.4f}" for w in weights])
    print(f"Sum: {sum(weights):.4f}")


if __name__ == "__main__":
    example_usage()
