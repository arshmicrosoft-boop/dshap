"""Canonical hashing primitives.

Two identities matter and they are not the same:

* a **record hash** identifies one row's content, and is what the Merkle tree
  commits to;
* a **file digest** is used only to decide whether two job specs point at the
  same bytes (idempotency), never inside a manifest.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path


def canonical_json(payload: object) -> str:
    """Serialise deterministically: sorted keys, no whitespace, ASCII only."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def record_sha256(fields: Mapping[str, str]) -> str:
    """Hash one record as canonical JSON of its parsed field values.

    Parsed-record hashing is chosen over raw-line hashing on purpose: re-quoting
    or re-wrapping a CSV changes raw bytes without changing the record, and a
    manifest that changes when nothing changed is useless.
    """
    return hashlib.sha256(canonical_json(dict(fields)).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()
