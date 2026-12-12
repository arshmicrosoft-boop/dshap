"""Deterministic payout manifests.

A manifest is the cryptographic primitive this project offers in place of an
on-chain contract: a canonical body, a Merkle root over row hashes, integer
payout basis points, and a self-hash. It is useful precisely because it has no
runtime: any party can recompute every byte and every proof offline.

The canonical form is not ``json.dumps`` with defaults. It sorts keys, emits
ASCII only, and writes every float with ``format(x, ".17g")`` so round-tripping
through a JSON parser cannot drift the committed bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
import numpy.typing as npt

from dshap._version import package_version
from dshap.results import ValuesTable, write_text_atomic

SCHEMA = "dshap.manifest/1"
BPS_TOTAL = 10_000

PayoutPolicy = Literal["shift", "clamp"]
POLICIES: tuple[PayoutPolicy, ...] = ("shift", "clamp")


class ManifestError(ValueError):
    """Raised when a manifest is malformed or fails verification."""


@dataclass(frozen=True, slots=True)
class MerkleProofStep:
    """One sibling on the path from a leaf to the root."""

    side: Literal["left", "right"]
    """Whether the sibling is the left or right child at this level."""

    hash: str
    """Hex SHA-256 of the sibling subtree."""


@dataclass(frozen=True, slots=True)
class ManifestVerification:
    """Result of verifying a manifest's internal consistency."""

    merkle_root: str
    n_rows: int
    self_sha256: str


def canonical_dumps(payload: object) -> str:
    """Serialise a JSON value canonically.

    Floats are formatted with ``.17g`` and negative zero is normalised. NaN and
    infinity are rejected because they are not valid JSON and would make the
    self-hash platform-dependent.
    """
    if payload is None:
        return "null"
    if payload is True:
        return "true"
    if payload is False:
        return "false"
    if isinstance(payload, str):
        return json.dumps(payload, ensure_ascii=True)
    if isinstance(payload, int):
        return str(payload)
    if isinstance(payload, float):
        number = 0.0 if payload == 0.0 else payload
        if not np.isfinite(number):
            raise ManifestError(f"non-finite float {payload!r} is not valid JSON")
        return format(number, ".17g")
    if isinstance(payload, Mapping):
        items = cast(Mapping[object, object], payload)
        parts: list[str] = []
        for key in sorted(items, key=str):
            if not isinstance(key, str):
                raise ManifestError(f"JSON object keys must be strings, got {key!r}")
            parts.append(f"{json.dumps(key, ensure_ascii=True)}:{canonical_dumps(items[key])}")
        return "{" + ",".join(parts) + "}"
    if isinstance(payload, (list, tuple)):
        return (
            "[" + ",".join(canonical_dumps(item) for item in cast(Sequence[object], payload)) + "]"
        )
    raise ManifestError(f"unsupported JSON value {type(payload).__name__}")


def canonical_bytes(payload: object) -> bytes:
    """Canonical UTF-8 bytes of ``payload``."""
    return canonical_dumps(payload).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _leaf_hash(row_sha256: str) -> str:
    try:
        raw = bytes.fromhex(row_sha256)
    except (TypeError, ValueError) as exc:
        raise ManifestError(f"row hash {row_sha256!r} is not hexadecimal") from exc
    if len(raw) != 32:
        raise ManifestError(f"row hash {row_sha256!r} is not a SHA-256 digest")
    return _sha256_hex(b"\x00" + raw)


def _node_hash(left: str, right: str) -> str:
    return _sha256_hex(b"\x01" + bytes.fromhex(left) + bytes.fromhex(right))


def _split_point(count: int) -> int:
    """Largest power of two strictly below ``count`` (RFC 6962)."""
    return 1 << ((count - 1).bit_length() - 1)


def merkle_root(row_sha256: Sequence[str]) -> str:
    """RFC 6962 Merkle root over canonical row hashes.

    An empty tree has the RFC 6962 empty root, ``SHA256("")``. A single leaf is
    itself (with the leaf prefix).
    """
    leaves = [_leaf_hash(value) for value in row_sha256]
    if not leaves:
        return _sha256_hex(b"")
    return _root_from_hashes(leaves)


def _root_from_hashes(leaves: list[str]) -> str:
    if len(leaves) == 1:
        return leaves[0]
    split = _split_point(len(leaves))
    return _node_hash(_root_from_hashes(leaves[:split]), _root_from_hashes(leaves[split:]))


def merkle_proof(row_sha256: Sequence[str], index: int) -> list[MerkleProofStep]:
    """Return the inclusion proof for ``index``.

    Raises:
        ManifestError: When the index is outside the tree or a row hash is
            malformed.
    """
    leaves = [_leaf_hash(value) for value in row_sha256]
    if not 0 <= index < len(leaves):
        raise ManifestError(f"row index {index} outside a tree of {len(leaves)} leaves")
    return _proof_steps(leaves, index)


def _proof_steps(leaves: list[str], index: int) -> list[MerkleProofStep]:
    if len(leaves) == 1:
        return []
    split = _split_point(len(leaves))
    if index < split:
        steps = _proof_steps(leaves[:split], index)
        steps.append(MerkleProofStep("right", _root_from_hashes(leaves[split:])))
        return steps
    steps = _proof_steps(leaves[split:], index - split)
    steps.append(MerkleProofStep("left", _root_from_hashes(leaves[:split])))
    return steps


def verify_inclusion(
    row_sha256: str,
    proof: Sequence[MerkleProofStep],
    root: str,
) -> bool:
    """Verify an inclusion proof against ``root``."""
    try:
        current = _leaf_hash(row_sha256)
        for step in proof:
            if step.side == "left":
                current = _node_hash(step.hash, current)
            else:
                current = _node_hash(current, step.hash)
    except (ManifestError, ValueError):
        return False
    return current == root


def transform_values(phi: npt.ArrayLike, policy: PayoutPolicy) -> npt.NDArray[np.float64]:
    """Map possibly-negative Shapley values to non-negative payout weights."""
    values = np.asarray(phi, dtype=np.float64)
    if values.ndim != 1:
        raise ManifestError("phi must be one-dimensional")
    if values.size == 0:
        raise ManifestError("phi must not be empty")
    if not np.all(np.isfinite(values)):
        raise ManifestError("phi contains non-finite values")
    if policy == "shift":
        # Scalar shift, not an elementwise clamp: every value moves by the same
        # amount, so relative distances between contributors are preserved.
        return values - min(float(np.min(values)), 0.0)
    if policy == "clamp":
        return np.maximum(values, 0.0)
    raise ManifestError(f"unknown payout policy {policy!r}; choose from {POLICIES}")


def apportion_bps(values: npt.ArrayLike, row_ids: Sequence[str]) -> list[int]:
    """Allocate exactly ``10000`` basis points by largest remainder.

    Ties are broken by ``row_id`` so the result is stable under any input order.
    """
    weights = np.asarray(values, dtype=np.float64)
    if weights.ndim != 1 or weights.shape[0] != len(row_ids):
        raise ManifestError("values and row_ids must have matching lengths")
    if any(not isinstance(row_id, str) for row_id in row_ids):
        raise ManifestError("row_ids must be strings")
    if len(set(row_ids)) != len(row_ids):
        raise ManifestError("row_ids must be unique")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ManifestError("payout weights must be finite and non-negative")
    total = float(weights.sum())
    if total <= 0.0:
        raise ManifestError("payout weights sum to zero; refusing to invent an equal split")

    raw = weights / total * BPS_TOTAL
    bps = [int(np.floor(value)) for value in raw]
    dust = BPS_TOTAL - sum(bps)
    remainders = raw - np.floor(raw)
    order = sorted(range(len(bps)), key=lambda index: (-remainders[index], row_ids[index]))
    for position in order[:dust]:
        bps[position] += 1
    if sum(bps) != BPS_TOTAL:  # pragma: no cover - arithmetic invariant
        raise ManifestError(f"apportionment produced {sum(bps)} bps, not {BPS_TOTAL}")
    return bps


def _mapping(value: object, name: str) -> dict[str, object]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ManifestError(f"{name} must be an object")
    return {str(key): item for key, item in cast(Mapping[object, object], value).items()}


def _as_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestError(f"{name} must be a number")
    number = float(value)
    if not np.isfinite(number):
        raise ManifestError(f"{name} must be finite")
    return number


def _as_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{name} must be an integer")
    return value


def _as_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ManifestError(f"{name} must be a string")
    return value


def _engine_block(engine: object) -> dict[str, object]:
    resolved = _mapping(engine, "engine")
    resolved.setdefault("name", "dshap-engine")
    resolved.setdefault("version", package_version())
    resolved.setdefault("git_sha", os.environ.get("DSHAP_GIT_SHA", "unknown"))
    return resolved


def build_manifest(
    table: ValuesTable,
    *,
    policy: PayoutPolicy = "shift",
    engine: Mapping[str, object] | None = None,
    run: Mapping[str, object] | None = None,
    data: Mapping[str, object] | None = None,
    diagnostics: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build a canonical, self-hashed payout manifest.

    Rows are sorted by ``row_id`` before the Merkle root is computed, so caller
    ordering cannot change the commitment.

    Raises:
        ManifestError: On an unknown policy, duplicate row ids, malformed row
            hashes, non-finite values, or payout weights summing to zero.
    """
    if policy not in POLICIES:
        raise ManifestError(f"unknown payout policy {policy!r}; choose from {POLICIES}")
    ordered = table.sorted_by_row_id()
    if len(set(ordered.row_ids)) != ordered.n:
        raise ManifestError("row_ids must be unique")
    if not np.all(np.isfinite(ordered.phi)):
        raise ManifestError("phi contains non-finite values")

    root = merkle_root(ordered.row_sha256)
    weights = transform_values(ordered.phi, policy)
    bps = apportion_bps(weights, ordered.row_ids)

    metadata = ordered.metadata
    run_block = _mapping(run if run is not None else metadata.get("run"), "run")
    if "config_hash" not in run_block:
        run_block["config_hash"] = _sha256_hex(canonical_bytes(run_block))
    data_block = _mapping(data if data is not None else metadata.get("data"), "data")
    data_block["merkle_root"] = root
    data_block["row_count"] = ordered.n
    diagnostics_block = _mapping(
        diagnostics if diagnostics is not None else metadata.get("diagnostics"),
        "diagnostics",
    )

    rows: list[dict[str, object]] = []
    for index in range(ordered.n):
        error = float(ordered.stderr[index])
        rows.append(
            {
                "row_id": ordered.row_ids[index],
                "row_sha256": ordered.row_sha256[index],
                "phi": float(ordered.phi[index]),
                "stderr": error if np.isfinite(error) else None,
                "payout_bps": bps[index],
            }
        )

    body: dict[str, object] = {
        "schema": SCHEMA,
        "engine": _engine_block(engine if engine is not None else metadata.get("engine")),
        "run": run_block,
        "data": data_block,
        "policy": policy,
        "diagnostics": diagnostics_block,
        "rows": rows,
        "totals": {
            "phi_sum": float(ordered.phi.sum()),
            "value_destroyed": float(np.minimum(ordered.phi, 0.0).sum()),
            "payout_bps": int(sum(bps)),
        },
    }
    body["self_sha256"] = _sha256_hex(canonical_bytes(body))
    return body


def verify_manifest(manifest: Mapping[str, object]) -> ManifestVerification:
    """Verify a manifest's self-hash, Merkle root, rows and payout arithmetic.

    This checks *internal* consistency. It cannot prove that a row hash matches
    the source dataset; use :func:`verify_inclusion` with an independently known
    row hash for that.

    Raises:
        ManifestError: On any divergence.
    """
    body = {str(key): value for key, value in manifest.items()}
    recorded = body.pop("self_sha256", None)
    if not isinstance(recorded, str):
        raise ManifestError("self_sha256 is missing")
    actual = _sha256_hex(canonical_bytes(body))
    if actual != recorded:
        raise ManifestError(
            f"self_sha256 mismatch: recorded {recorded}, canonical body hashes to {actual}"
        )

    if body.get("schema") != SCHEMA:
        raise ManifestError(f"expected schema {SCHEMA!r}, got {body.get('schema')!r}")
    policy = body.get("policy")
    if policy not in POLICIES:
        raise ManifestError(f"unknown payout policy {policy!r}")

    raw_rows = body.get("rows")
    if not isinstance(raw_rows, list):
        raise ManifestError("rows must be a list")
    rows = [cast(dict[str, object], row) for row in raw_rows if isinstance(row, dict)]
    if len(rows) != len(raw_rows):
        raise ManifestError("every row must be an object")

    row_ids: list[str] = []
    hashes: list[str] = []
    phi: list[float] = []
    recorded_bps: list[int] = []
    for position, row in enumerate(rows):
        row_ids.append(_as_str(row.get("row_id"), f"rows[{position}].row_id"))
        hashes.append(_as_str(row.get("row_sha256"), f"rows[{position}].row_sha256"))
        phi.append(_as_float(row.get("phi"), f"rows[{position}].phi"))
        recorded_bps.append(_as_int(row.get("payout_bps"), f"rows[{position}].payout_bps"))
    if row_ids != sorted(row_ids):
        raise ManifestError("rows are not sorted by row_id")
    if len(set(row_ids)) != len(row_ids):
        raise ManifestError("row_ids must be unique")

    data_block = _mapping(body.get("data"), "data")
    root = _as_str(data_block.get("merkle_root"), "data.merkle_root")
    computed_root = merkle_root(hashes)
    if computed_root != root:
        raise ManifestError(f"Merkle root mismatch: recorded {root}, computed {computed_root}")
    if _as_int(data_block.get("row_count"), "data.row_count") != len(rows):
        raise ManifestError("data.row_count does not match the number of rows")

    expected_bps = apportion_bps(transform_values(phi, policy), row_ids)
    if expected_bps != recorded_bps:
        raise ManifestError("payout_bps do not match the recorded policy and values")

    totals = _mapping(body.get("totals"), "totals")
    if not math.isclose(
        _as_float(totals.get("phi_sum"), "totals.phi_sum"),
        float(np.sum(phi)),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ManifestError("totals.phi_sum does not match the rows")
    destroyed = float(np.minimum(np.asarray(phi, dtype=np.float64), 0.0).sum())
    if not math.isclose(
        _as_float(totals.get("value_destroyed"), "totals.value_destroyed"),
        destroyed,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ManifestError("totals.value_destroyed does not match the rows")
    if _as_int(totals.get("payout_bps"), "totals.payout_bps") != BPS_TOTAL:
        raise ManifestError("totals.payout_bps is not 10000")

    return ManifestVerification(merkle_root=root, n_rows=len(rows), self_sha256=recorded)


def load_manifest(path: str | Path) -> dict[str, object]:
    """Read a manifest from disk."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{source} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ManifestError(f"{source} must contain a JSON object")
    return cast(dict[str, object], payload)


def write_manifest(path: str | Path, manifest: Mapping[str, object]) -> None:
    """Write a manifest in canonical form."""
    write_text_atomic(path, canonical_dumps(manifest) + "\n")


def proof_for_row(manifest: Mapping[str, object], row_id: str) -> list[MerkleProofStep]:
    """Return the inclusion proof for ``row_id`` in a manifest."""
    raw_rows = manifest.get("rows")
    if not isinstance(raw_rows, list):
        raise ManifestError("rows must be a list")
    hashes: list[str] = []
    target: int | None = None
    for position, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            raise ManifestError(f"rows[{position}] is not an object")
        record = cast(dict[str, object], row)
        hashes.append(_as_str(record.get("row_sha256"), "row_sha256"))
        if record.get("row_id") == row_id:
            target = position
    if target is None:
        raise ManifestError(f"row_id {row_id!r} is not in the manifest")
    return merkle_proof(hashes, target)


class ProofIndex:
    """Inclusion proofs over one manifest, with shared subtree hashing.

    :func:`merkle_proof` recomputes every sibling subtree from the leaf list: one
    proof costs O(n) hashing and a scan of the whole row list. That is the right
    trade for ``dshap manifest proof`` (one proof, then exit) and the wrong one
    for a server, where every ``/proof/{row}`` request would re-parse a manifest
    that is roughly a hundred megabytes at the documented row cap and then
    re-scan it to find the row.

    This class resolves ``row_id`` to a leaf position once, hashes the tree once,
    and answers each subsequent proof in O(log n). Node hashes are memoised so
    the sibling subtrees shared between proofs are hashed only once.

    Args:
        row_ids: Row identifiers, in committed order (sorted by ``row_id``).
        row_sha256: Row hashes, parallel to ``row_ids``.
        max_cached_leaves: Above this leaf count the memo is disabled and proofs
            fall back to recomputing subtrees, because a full node table for a
            very large tree costs more memory than the API can spare.

    Raises:
        ManifestError: On mismatched lengths, duplicate ids, or malformed hashes.
    """

    def __init__(
        self,
        row_ids: Sequence[str],
        row_sha256: Sequence[str],
        *,
        max_cached_leaves: int = 1 << 18,
    ) -> None:
        if len(row_ids) != len(row_sha256):
            raise ManifestError("row_ids and row_sha256 must have equal lengths")
        self._row_ids = tuple(row_ids)
        self._row_hashes = tuple(row_sha256)
        self._leaves = [_leaf_hash(value) for value in self._row_hashes]
        self._positions: Mapping[str, int] = {
            row_id: position for position, row_id in enumerate(self._row_ids)
        }
        if len(self._positions) != len(self._row_ids):
            raise ManifestError("row_ids must be unique")
        self._cache: dict[tuple[int, int], str] | None = (
            {} if len(self._leaves) <= max_cached_leaves else None
        )

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, object]) -> ProofIndex:
        """Build an index from a loaded manifest body."""
        raw_rows = manifest.get("rows")
        if not isinstance(raw_rows, list):
            raise ManifestError("rows must be a list")
        row_ids: list[str] = []
        hashes: list[str] = []
        for position, row in enumerate(raw_rows):
            if not isinstance(row, Mapping):
                raise ManifestError(f"rows[{position}] is not an object")
            record = cast(Mapping[object, object], row)
            row_ids.append(_as_str(record.get("row_id"), "row_id"))
            hashes.append(_as_str(record.get("row_sha256"), "row_sha256"))
        return cls(row_ids, hashes)

    @property
    def n_rows(self) -> int:
        """Number of committed leaves."""
        return len(self._leaves)

    @property
    def root(self) -> str:
        """The RFC 6962 Merkle root over the committed row hashes."""
        if not self._leaves:
            return _sha256_hex(b"")
        return self._root_range(0, len(self._leaves))

    def row_sha256(self, row_id: str) -> str:
        """Return the committed hash for ``row_id``."""
        try:
            position = self._positions[row_id]
        except KeyError as exc:
            raise ManifestError(f"row_id {row_id!r} is not in the manifest") from exc
        return self._row_hashes[position]

    def proof(self, row_id: str) -> list[MerkleProofStep]:
        """Return the inclusion proof for ``row_id``."""
        try:
            position = self._positions[row_id]
        except KeyError as exc:
            raise ManifestError(f"row_id {row_id!r} is not in the manifest") from exc
        steps: list[MerkleProofStep] = []
        low, high = 0, len(self._leaves)
        while high - low > 1:
            split = low + _split_point(high - low)
            if position < split:
                steps.append(MerkleProofStep("right", self._root_range(split, high)))
                high = split
            else:
                steps.append(MerkleProofStep("left", self._root_range(low, split)))
                low = split
        # Built root-down; verification walks leaf-up, matching merkle_proof().
        steps.reverse()
        return steps

    def _root_range(self, low: int, high: int) -> str:
        if high - low == 1:
            return self._leaves[low]
        if self._cache is not None:
            cached = self._cache.get((low, high))
            if cached is not None:
                return cached
        split = low + _split_point(high - low)
        value = _node_hash(self._root_range(low, split), self._root_range(split, high))
        if self._cache is not None:
            self._cache[(low, high)] = value
        return value
