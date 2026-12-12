"""Manifest contract: canonical bytes, Merkle proofs, integer payout arithmetic."""

from __future__ import annotations

import hashlib
from typing import cast

import numpy as np
import pytest

from dshap.manifest import (
    BPS_TOTAL,
    ManifestError,
    apportion_bps,
    build_manifest,
    canonical_bytes,
    canonical_dumps,
    load_manifest,
    merkle_proof,
    merkle_root,
    proof_for_row,
    transform_values,
    verify_inclusion,
    verify_manifest,
    write_manifest,
)
from dshap.results import ValuesTable


def table_for(values, *, ids=None, metadata=None):
    phi = np.asarray(values, dtype=np.float64)
    if ids is None:
        ids = [f"row-{index:03d}" for index in range(phi.shape[0])]
    hashes = [hashlib.sha256(f"record-{row_id}".encode()).hexdigest() for row_id in ids]
    return ValuesTable(
        row_ids=tuple(ids),
        row_sha256=tuple(hashes),
        phi=phi,
        stderr=np.zeros_like(phi),
        metadata=metadata
        or {
            "run": {"config_hash": "abc", "seed": 0, "estimator": "exact"},
            "data": {"row_count": phi.shape[0]},
            "diagnostics": {"truncation_rate": 0.0},
        },
    )


def test_canonical_json_sorts_keys_and_formats_floats():
    assert canonical_dumps({"b": 1.5, "a": 1.0}) == '{"a":1,"b":1.5}'
    assert canonical_dumps({"z": -0.0}) == '{"z":0}'
    assert canonical_dumps([True, None, "é"]) == '[true,null,"\\u00e9"]'


def test_canonical_json_rejects_non_finite_floats():
    with pytest.raises(ManifestError, match="non-finite"):
        canonical_dumps({"x": float("nan")})


def test_apportionment_sums_to_10000_and_breaks_ties_by_row_id():
    bps = apportion_bps([1.0, 1.0, 1.0], ["a", "b", "c"])
    assert bps == [3334, 3333, 3333]
    assert sum(bps) == BPS_TOTAL
    assert sum(apportion_bps([0.1, 0.2, 0.7], ["a", "b", "c"])) == BPS_TOTAL


def test_zero_weight_payout_refuses_to_invent_a_split():
    with pytest.raises(ManifestError, match="sum to zero"):
        apportion_bps([0.0, 0.0], ["a", "b"])


def test_shift_and_clamp_differ_when_negative_magnitudes_differ():
    phi = np.array([-2.0, -1.0, 3.0])
    shifted = apportion_bps(transform_values(phi, "shift"), ["a", "b", "c"])
    clamped = apportion_bps(transform_values(phi, "clamp"), ["a", "b", "c"])
    assert shifted == [0, 1667, 8333]
    assert clamped == [0, 0, 10000]
    assert sum(shifted) == sum(clamped) == BPS_TOTAL


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 6, 7, 8, 9])
def test_merkle_proofs_verify_for_every_leaf(count):
    leaves = [hashlib.sha256(f"leaf-{index}".encode()).hexdigest() for index in range(count)]
    root = merkle_root(leaves)
    for index, leaf in enumerate(leaves):
        assert verify_inclusion(leaf, merkle_proof(leaves, index), root)


def test_merkle_proof_detects_tampering():
    leaves = [hashlib.sha256(f"leaf-{index}".encode()).hexdigest() for index in range(5)]
    root = merkle_root(leaves)
    proof = merkle_proof(leaves, 2)
    assert not verify_inclusion(hashlib.sha256(b"other").hexdigest(), proof, root)
    broken = list(proof)
    broken[0] = type(broken[0])("right", hashlib.sha256(b"x").hexdigest())
    assert not verify_inclusion(leaves[2], broken, root)


def test_empty_merkle_tree_uses_the_rfc6962_empty_root():
    assert merkle_root([]) == hashlib.sha256(b"").hexdigest()


def test_build_manifest_sorts_rows_and_verifies():
    table = table_for([1.0, -1.0, 2.0], ids=["row-b", "row-a", "row-c"])
    manifest = build_manifest(table)
    assert [row["row_id"] for row in manifest["rows"]] == ["row-a", "row-b", "row-c"]
    assert sum(row["payout_bps"] for row in manifest["rows"]) == BPS_TOTAL
    verification = verify_manifest(manifest)
    assert verification.n_rows == 3
    assert verification.merkle_root == manifest["data"]["merkle_root"]
    assert manifest["totals"]["value_destroyed"] == -1.0


def test_manifest_round_trips_through_canonical_disk_bytes(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = build_manifest(table_for([0.5, 1.5]))
    write_manifest(path, manifest)
    assert path.read_text(encoding="utf-8").startswith('{"data":')
    verify_manifest(load_manifest(path))


def test_self_hash_detects_any_body_edit():
    manifest = build_manifest(table_for([1.0, 2.0]))
    manifest["rows"][0]["phi"] = 99.0
    with pytest.raises(ManifestError, match="self_sha256"):
        verify_manifest(manifest)


def test_rehashed_manifest_with_wrong_payout_is_still_rejected():
    manifest = build_manifest(table_for([1.0, 2.0]))
    manifest["rows"][0]["payout_bps"] += 1
    body = dict(manifest)
    body.pop("self_sha256")
    manifest["self_sha256"] = hashlib.sha256(canonical_bytes(body)).hexdigest()
    with pytest.raises(ManifestError, match="payout_bps"):
        verify_manifest(manifest)


def test_rehashed_manifest_with_slightly_wrong_totals_is_rejected():
    manifest = build_manifest(table_for([1.0, 2.0]))
    manifest["totals"]["phi_sum"] += 1e-6
    body = dict(manifest)
    body.pop("self_sha256")
    manifest["self_sha256"] = hashlib.sha256(canonical_bytes(body)).hexdigest()
    with pytest.raises(ManifestError, match="phi_sum"):
        verify_manifest(manifest)


def test_apportionment_rejects_non_string_row_ids():
    with pytest.raises(ManifestError, match="strings"):
        apportion_bps([1.0, 1.0], [0, 1])  # type: ignore[list-item]


def test_proof_for_row_finds_a_later_row():
    table = table_for([1.0, 2.0, 3.0, 4.0])
    manifest = build_manifest(table)
    proof = proof_for_row(manifest, "row-003")
    leaf = manifest["rows"][3]["row_sha256"]
    assert verify_inclusion(leaf, proof, manifest["data"]["merkle_root"])


def test_unknown_policy_is_rejected():
    with pytest.raises(ManifestError, match="policy"):
        build_manifest(table_for([1.0]), policy="drop")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# ProofIndex: same proofs as merkle_proof(), without re-hashing the tree
# ---------------------------------------------------------------------------


def test_proof_index_matches_merkle_proof_for_every_shape():
    from dshap.manifest import ProofIndex

    for count in (1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33):
        ids = [f"row-{index:03d}" for index in range(count)]
        hashes = [hashlib.sha256(value.encode()).hexdigest() for value in ids]
        index = ProofIndex(ids, hashes)
        assert index.root == merkle_root(hashes)
        assert index.n_rows == count
        for position, row_id in enumerate(ids):
            assert index.proof(row_id) == merkle_proof(hashes, position)
            assert index.row_sha256(row_id) == hashes[position]
            assert verify_inclusion(index.row_sha256(row_id), index.proof(row_id), index.root)


def test_proof_index_from_manifest_agrees_with_proof_for_row():
    from dshap.manifest import ProofIndex

    table = table_for([1.0, 2.0, 3.0, 4.0, 5.0])
    manifest = build_manifest(table)
    index = ProofIndex.from_manifest(manifest)
    assert index.root == cast(dict, manifest["data"])["merkle_root"]
    for row_id in table.row_ids:
        assert index.proof(row_id) == proof_for_row(manifest, row_id)


def test_proof_index_rejects_unknown_rows():
    from dshap.manifest import ProofIndex

    index = ProofIndex(["a"], [hashlib.sha256(b"a").hexdigest()])
    with pytest.raises(ManifestError, match="not in the manifest"):
        index.proof("missing")
    with pytest.raises(ManifestError, match="not in the manifest"):
        index.row_sha256("missing")


def test_proof_index_rejects_duplicate_or_mismatched_rows():
    from dshap.manifest import ProofIndex

    digest = hashlib.sha256(b"x").hexdigest()
    with pytest.raises(ManifestError, match="unique"):
        ProofIndex(["a", "a"], [digest, digest])
    with pytest.raises(ManifestError, match="equal lengths"):
        ProofIndex(["a"], [digest, digest])


def test_proof_index_without_cache_still_verifies():
    """Above the memo limit the index skips caching but stays correct."""
    from dshap.manifest import ProofIndex

    ids = [f"row-{index}" for index in range(6)]
    hashes = [hashlib.sha256(value.encode()).hexdigest() for value in ids]
    index = ProofIndex(ids, hashes, max_cached_leaves=0)
    for position, row_id in enumerate(ids):
        assert index.proof(row_id) == merkle_proof(hashes, position)
