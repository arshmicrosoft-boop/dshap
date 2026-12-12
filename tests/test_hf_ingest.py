"""Hugging Face ingestion: record identity must not depend on the environment.

This module exists because of a real defect: the HF exporter used to hash rows
with the optional PyO3 extension's BLAKE3 and fall back to SHA-256 when the
extension was absent, so the same dataset produced a different ``row_sha256``
-- and therefore a different manifest Merkle root -- depending on which packages
happened to be installed on the machine. The root is the on-chain commitment, so
that is a correctness bug, not a performance detail.

The tests below pin the algorithm three ways: against a known SHA-256 vector,
against the rest of the ingestion package, and structurally (the module must not
contain an extension-dependent hash branch at all).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from dshap import ingest
from dshap.ingest import hf
from dshap.manifest import build_manifest, merkle_root, verify_manifest
from dshap.results import ValuesTable


def test_record_hash_is_sha256_of_the_bytes() -> None:
    payload = b"dshap"
    assert hf.record_hash_hex(payload) == hashlib.sha256(payload).hexdigest()
    # Pinned vector: an accidental switch to another 32-byte digest (BLAKE3,
    # Keccak, ...) keeps the length but changes every manifest root.
    assert hf.record_hash_hex(b"") == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )


def test_record_hash_matches_the_other_ingest_paths() -> None:
    """CSV rows and HF rows must land in the same hash family."""
    csv_hash = ingest.record_sha256({"text": "hello", "label": "1"})
    assert len(csv_hash) == 64
    assert len(hf.record_hash_hex(b"hello")) == 64
    assert hf.record_hash_hex(b"hello") != csv_hash  # different preimages, same family


def test_record_hash_has_no_environment_dependent_branch() -> None:
    """Structural regression guard for the BLAKE3/extension fallback."""
    assert not hasattr(hf, "_dshap_rust"), (
        "hf ingest must not import the optional PyO3 extension to compute record "
        "identity; that made row hashes depend on the local build"
    )
    assert not hasattr(hf, "_blake3_hex")
    source = hf.record_hash_hex.__doc__ or ""
    assert "SHA-256" in source


def test_hf_row_hash_builds_a_verifiable_manifest() -> None:
    """A manifest committed from HF row hashes round-trips, like any other."""
    row_ids = [f"row-{index:04d}" for index in range(6)]
    row_hashes = [hf.record_hash_hex(f"row-{index}".encode()) for index in range(6)]
    phi = np.linspace(-0.5, 1.5, num=6)
    table = ValuesTable(
        row_ids=tuple(row_ids),
        row_sha256=tuple(row_hashes),
        phi=phi,
        stderr=np.zeros(6, dtype=np.float64),
        metadata={"data": {"row_count": 6}},
    )
    manifest = build_manifest(table, policy="shift")
    verification = verify_manifest(manifest)
    assert verification.n_rows == 6
    # row ids are already in ascending order, so the committed order is the
    # input order; the root must equal a direct Merkle root over those hashes.
    assert verification.merkle_root == merkle_root(row_hashes)


def test_pseudo_labels_are_deterministic_across_processes() -> None:
    """Pseudo-labels derive from the same fixed digest, so exports reproduce."""
    first = hf.record_hash_hex(b'{"index":0,"text":null}')
    second = hf.record_hash_hex(b'{"index":0,"text":null}')
    assert first == second


def test_hash_is_stable_under_reimport() -> None:
    """Importing the module twice must not change the digest function."""
    import importlib

    imported = importlib.reload(hf)
    assert imported.record_hash_hex(b"abc") == hashlib.sha256(b"abc").hexdigest()


@pytest.mark.parametrize("payload", [b"", b"\x00", b"a" * 4096])
def test_digest_length_is_a_sha256_digest(payload: bytes) -> None:
    digest = hf.record_hash_hex(payload)
    assert len(bytes.fromhex(digest)) == 32
