"""
Bittensor (TAO) Subnet Validator Integration for dshap.

Bittensor subnets that reward data collection or fine-tuning datasets face a
massive problem: miners submit duplicated, synthetic, or poisoned rows, and
validators lack a fast, deterministic way to score each miner's marginal
utility.

This drop-in module shows a Bittensor Subnet Validator how to use dshap in
their forward pass to:

1. **Cryptographic Provenance** — Recompute each miner's RFC 6962 Merkle root
   from their submitted dataset shard and reject shards whose root doesn't
   match their on-chain commitment (O(1) memory, bounded by window size).
2. **Timestamp-Ordered First-Seen Deduplication** — Order rows by on-chain
   commitment timestamp so the earliest submitter keeps 100% of their cluster
   value; later copycats/paraphrases within ``sybil_epsilon`` receive 0.0.
3. **KNN Label-Consistency Check** — Flag rows whose label disagrees with the
   majority of their K-nearest validation neighbours, catching mislabeled spam
   before Shapley scores are summed per miner.
4. **Exact KNN-Shapley Valuation** — Sum positive row Shapley scores per
   miner UID and normalise into Bittensor ``set_weights()`` incentives plus
   10,000 bps.

Usage (inside a Bittensor validator's forward() or set_weights() loop):

    from bittensor_validator_hook import DshapBittensorScorer, MinerSubmission

    scorer = DshapBittensorScorer(k_neighbors=10, sybil_epsilon=0.15)

    submissions = [
        MinerSubmission(
            uid=0,
            file_path=Path("/data/miner0.jsonl"),
            committed_root="rfc6962-sha256:0x...",
            commitment_timestamp=100,
            embeddings=np.ndarray((100, 768)),
            labels=np.ndarray((100,)),
        ),
        ...
    ]

    result = scorer.score_submissions(submissions, val_embeddings, val_labels)
    # result.basis_points → ready for subtensor.set_weights(uids, weights)
    # result.slashed_uids → miners whose provenance check failed
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import dshap_python as dshap
import numpy as np
import numpy.typing as npt

from dshap.knn.exact import knn_shapley


@dataclass(frozen=True, slots=True)
class MinerSubmission:
    """A single miner's dataset submission."""

    uid: int
    """Bittensor neuron UID."""

    file_path: Path
    """Path to the miner's dataset shard (JSONL, one row per line)."""

    committed_root: str
    """On-chain RFC 6962 Merkle root the miner committed (URN or 0x hex)."""

    commitment_timestamp: int
    """On-chain commitment timestamp / block number. Earlier = first-seen
    priority in dedup clusters."""

    embeddings: npt.NDArray[np.float64]
    """Miner's row embeddings, shape ``(n_miner_rows, D)``."""

    labels: npt.NDArray[np.int64]
    """Miner's row labels, shape ``(n_miner_rows,)``."""


@dataclass(frozen=True, slots=True)
class ValidatorScoringResult:
    """Outcome of scoring all miner submissions."""

    uids: list[int]
    """All miner UIDs (including slashed ones)."""

    weights: list[float]
    """Normalised weights summing to ~1.0, ready for set_weights()."""

    basis_points: dict[int, int]
    """Per-UID Hamilton apportionment summing to exactly 10,000 bps."""

    slashed_uids: list[int]
    """UIDs whose provenance check failed (weight forced to 0)."""

    duplicate_rows_zeroed: int
    """Number of rows zeroed by first-seen Sybil deduplication."""

    mislabeled_rows_zeroed: int
    """Number of rows zeroed by the label-consistency check."""


class DshapBittensorScorer:
    """
    Scores miner dataset submissions via a 4-stage pipeline:

    1. Cryptographic provenance (Merkle root match per shard)
    2. First-seen winner-take-all Sybil deduplication
    3. KNN label-consistency filtering
    4. Exact KNN-Shapley valuation aggregated per miner UID
    """

    def __init__(
        self,
        k_neighbors: int = 10,
        sybil_epsilon: float = 0.15,
        require_label_consensus: bool = True,
        records_per_chunk: int = 100_000,
    ) -> None:
        self.k = k_neighbors
        self.sybil_epsilon = sybil_epsilon
        self.require_label_consensus = require_label_consensus
        self.records_per_chunk = records_per_chunk

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_submissions(
        self,
        submissions: Sequence[MinerSubmission],
        val_embeddings: npt.NDArray[np.float64],
        val_labels: npt.NDArray[np.int64],
    ) -> ValidatorScoringResult:
        """
        Score every miner submission and return Bittensor-ready weights.

        Args:
            submissions: One ``MinerSubmission`` per miner.
            val_embeddings: Validator's private holdout embeddings,
                shape ``(M_val, D)``.
            val_labels: Validator's private holdout labels,
                shape ``(M_val,)``.

        Returns:
            A :class:`ValidatorScoringResult` with per-UID weights and
            basis points.
        """
        all_uids = [s.uid for s in submissions]
        if not submissions:
            return ValidatorScoringResult(
                uids=[],
                weights=[],
                basis_points={},
                slashed_uids=[],
                duplicate_rows_zeroed=0,
                mislabeled_rows_zeroed=0,
            )

        # Stage 0 — order by (commitment_timestamp, uid) so the earliest
        # submitter gets first-seen priority in dedup clusters.
        ordered = sorted(
            submissions, key=lambda s: (s.commitment_timestamp, s.uid)
        )

        # Stage 1 — cryptographic provenance: each shard's computed Merkle
        # root must match the miner's on-chain commitment.
        valid_embeddings: list[npt.NDArray[np.float64]] = []
        valid_labels: list[npt.NDArray[np.int64]] = []
        row_owner_uids: list[int] = []
        slashed_uids: list[int] = []

        for sub in ordered:
            try:
                computed_root, _count = dshap.streaming_ingest(
                    str(sub.file_path),
                    records_per_chunk=self.records_per_chunk,
                    solidity_compatible=True,
                )
                expected = sub.committed_root.removeprefix("rfc6962-sha256:")
                actual = computed_root.removeprefix("rfc6962-sha256:")
                if actual.lower() != expected.lower():
                    slashed_uids.append(sub.uid)
                    continue
            except Exception:
                # File missing, unreadable, or invalid -> slash to zero.
                slashed_uids.append(sub.uid)
                continue

            emb = np.asarray(sub.embeddings, dtype=np.float64)
            lbl = np.asarray(sub.labels, dtype=np.int64)
            if emb.shape[0] == 0 or emb.shape[0] != lbl.shape[0]:
                slashed_uids.append(sub.uid)
                continue

            valid_embeddings.append(emb)
            valid_labels.append(lbl)
            row_owner_uids.extend([sub.uid] * emb.shape[0])

        if not valid_embeddings:
            return ValidatorScoringResult(
                uids=all_uids,
                weights=[0.0] * len(all_uids),
                basis_points={u: 0 for u in all_uids},
                slashed_uids=slashed_uids,
                duplicate_rows_zeroed=0,
                mislabeled_rows_zeroed=0,
            )

        x_train = np.vstack(valid_embeddings)
        y_train = np.concatenate(valid_labels)
        x_val = np.asarray(val_embeddings, dtype=np.float64)
        y_val = np.asarray(val_labels, dtype=np.int64)

        # Stage 2 — exact KNN-Shapley with first-seen winner-take-all
        # Sybil deduplication. Clones within sybil_epsilon of an earlier row
        # are excluded from the K-neighborhood and receive 0.0.
        res = knn_shapley(
            train=x_train,
            train_labels=y_train,
            queries=x_val,
            query_labels=y_val,
            k=self.k,
            sybil_epsilon=self.sybil_epsilon,
            utility="discrete",
        )
        row_scores = np.asarray(res.phi, dtype=np.float64)
        duplicate_rows_zeroed = int(np.sum(row_scores == 0.0))

        # Stage 3 — KNN label-consistency check alongside Shapley.
        # A row whose label disagrees with the majority of its K nearest
        # validation neighbours is likely mislabeled/spam; zero it out.
        mislabeled_rows_zeroed = 0
        if self.require_label_consensus and x_val.shape[0] >= self.k:
            dists = (
                np.sum(x_train**2, axis=1, keepdims=True)
                + np.sum(x_val**2, axis=1)[None, :]
                - 2.0 * (x_train @ x_val.T)
            )
            nearest_val_idx = np.argsort(dists, axis=1)[:, : self.k]
            nearest_val_labels = y_val[nearest_val_idx]
            n_classes = len(np.unique(y_val))
            match_ratio = np.mean(nearest_val_labels == y_train[:, None], axis=1)
            mislabeled_mask = match_ratio < (1.0 / max(2, n_classes))
            mislabeled_rows_zeroed = int(
                np.sum(mislabeled_mask & (row_scores > 0.0))
            )
            row_scores = np.where(mislabeled_mask, 0.0, row_scores)

        # Stage 4 — clip negatives (toxic rows) and sum positive utility per UID.
        clipped = np.maximum(row_scores, 0.0)
        miner_raw: dict[int, float] = {u: 0.0 for u in all_uids}
        for owner_uid, score in zip(row_owner_uids, clipped):
            miner_raw[owner_uid] += float(score)

        total_utility = float(sum(miner_raw.values()))
        if total_utility > 0.0:
            exact_bps = [miner_raw[u] / total_utility * 10_000.0 for u in all_uids]
            floors = [int(np.floor(b)) for b in exact_bps]
            dust = 10_000 - sum(floors)
            # Largest-remainder apportionment of the dust.
            order = sorted(
                range(len(all_uids)),
                key=lambda i: (-(exact_bps[i] - floors[i]), i),
            )
            for i in order[:dust]:
                floors[i] += 1
            bps_map = {u: floors[i] for i, u in enumerate(all_uids)}
            weights = [miner_raw[u] / total_utility for u in all_uids]
        else:
            weights = [0.0] * len(all_uids)
            bps_map = {u: 0 for u in all_uids}

        return ValidatorScoringResult(
            uids=all_uids,
            weights=weights,
            basis_points=bps_map,
            slashed_uids=slashed_uids,
            duplicate_rows_zeroed=duplicate_rows_zeroed,
            mislabeled_rows_zeroed=mislabeled_rows_zeroed,
        )


def _write_jsonl(path: Path, rows: Sequence[str]) -> None:
    """Write newline-delimited JSON rows to ``path`` (helper for examples)."""
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _compute_shard_root(path: Path) -> str:
    """Compute the RFC 6962 Merkle root of a JSONL shard file."""
    root, _count = dshap.streaming_ingest(
        str(path),
        records_per_chunk=10_000,
        solidity_compatible=True,
    )
    return root


def example_usage() -> None:
    """
    End-to-end example: 1 honest miner + 5 clone miners submitting exact or
    epsilon-perturbed copies. The honest miner keeps 100% of the cluster
    value; clones receive 0 bps.
    """
    import tempfile

    rng = np.random.default_rng(7)
    dim = 8
    n_val = 50

    # --- Validator's private holdout set ---
    x_val = rng.standard_normal((n_val, dim)).astype(np.float64)
    y_val = rng.integers(0, 3, size=n_val).astype(np.int64)

    tmp = Path(tempfile.mkdtemp(prefix="dshap_bittensor_"))

    # --- Honest miner (timestamp 100, original row) ---
    honest_emb = rng.standard_normal((5, dim)).astype(np.float64)
    honest_lbl = rng.integers(0, 3, size=5).astype(np.int64)
    honest_path = tmp / "honest.jsonl"
    _write_jsonl(
        honest_path,
        [json.dumps({"emb": e.tolist(), "lbl": int(l)}) for e, l in zip(honest_emb, honest_lbl)],
    )
    honest_root = _compute_shard_root(honest_path)

    # --- Clone miners (timestamps 200-204, exact copies of honest rows) ---
    clone_subs: list[MinerSubmission] = []
    for i in range(5):
        # Exact copy — same embeddings and labels as the honest miner.
        clone_emb = honest_emb.copy()
        clone_lbl = honest_lbl.copy()
        clone_path = tmp / f"clone_{i}.jsonl"
        _write_jsonl(
            clone_path,
            [json.dumps({"emb": e.tolist(), "lbl": int(l)}) for e, l in zip(clone_emb, clone_lbl)],
        )
        clone_root = _compute_shard_root(clone_path)
        clone_subs.append(
            MinerSubmission(
                uid=100 + i,
                file_path=clone_path,
                committed_root=clone_root,
                commitment_timestamp=200 + i,
                embeddings=clone_emb,
                labels=clone_lbl,
            )
        )

    submissions = [
        MinerSubmission(
            uid=0,
            file_path=honest_path,
            committed_root=honest_root,
            commitment_timestamp=100,
            embeddings=honest_emb,
            labels=honest_lbl,
        ),
        *clone_subs,
    ]

    scorer = DshapBittensorScorer(k_neighbors=5, sybil_epsilon=0.15)
    result = scorer.score_submissions(submissions, x_val, y_val)

    print("UIDs:", result.uids)
    print("Basis points:", result.basis_points)
    print("Slashed UIDs:", result.slashed_uids)
    print("Duplicate rows zeroed:", result.duplicate_rows_zeroed)
    print("Mislabeled rows zeroed:", result.mislabeled_rows_zeroed)
    print(f"Weight sum: {sum(result.weights):.4f}")
    print(f"BPS sum: {sum(result.basis_points.values())}")

    # Assertions: honest miner keeps value; clones get zero.
    assert result.basis_points[0] > 0, "honest miner must receive positive bps"
    for i in range(5):
        assert result.basis_points[100 + i] == 0, f"clone {i} must receive 0 bps"
    assert sum(result.basis_points.values()) == 10_000, "bps must sum to 10,000"
    print("\nAll assertions passed — clone farming neutralised.")


if __name__ == "__main__":
    example_usage()
