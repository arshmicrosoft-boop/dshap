"""Local HTTP API.

The transport validates, authorises, and serialises. It does not estimate. Every
job goes through :func:`dshap.jobs.run_job`, which is the same path the CLI uses.

Defaults are deliberately restrictive: loopback bind, a single bearer token when
exposed, paths contained under an explicit data root, a global execution lock,
and an admission budget checked before training.
"""

from __future__ import annotations

import hmac
import threading
from collections.abc import Mapping
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, status
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from dshap._version import package_version
from dshap.jobs import (
    AdmissionError,
    JobConflictError,
    JobError,
    JobRecord,
    JobSpec,
    JobStore,
    default_home,
    default_max_memory_bytes,
    default_max_rows,
    run_job,
)
from dshap.manifest import (
    ManifestError,
    load_manifest,
    proof_for_row,
    verify_inclusion,
    verify_manifest,
)
from dshap.models import AVAILABLE_MODELS
from dshap.prune import (
    PruneError,
    PrunePlan,
    filter_values,
    plan_prune,
    row_position,
    write_prune_report,
    write_pruned_csv,
    write_pruned_embeddings,
)
from dshap.results import ValuesError, ValuesTable, read_values, write_values


def _is_loopback(host: str) -> bool:
    return host in {"127.0.0.1", "localhost", "::1"}


def _prune_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise PruneError(f"{name} must be a number")
    try:
        return float(value)
    except ValueError as exc:
        raise PruneError(f"{name} must be a number, got {value!r}") from exc


def _plan_from_payload(table: ValuesTable, payload: Mapping[str, object]) -> PrunePlan:
    allowed = {"policy", "drop_bottom_pct", "threshold"}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise PruneError(f"unknown prune fields: {unknown}")
    policy = payload.get("policy", "negative")
    if policy == "negative":
        extra = sorted(set(payload) - {"policy"})
        if extra:
            raise PruneError(f"policy 'negative' does not accept {extra}")
        return plan_prune(table, drop_negative=True)
    if policy == "bottom-pct":
        extra = sorted(set(payload) - {"policy", "drop_bottom_pct"})
        if extra:
            raise PruneError(f"policy 'bottom-pct' does not accept {extra}")
        if "drop_bottom_pct" not in payload:
            raise PruneError("policy 'bottom-pct' requires drop_bottom_pct")
        return plan_prune(
            table,
            drop_bottom_pct=_prune_number(payload["drop_bottom_pct"], "drop_bottom_pct"),
        )
    if policy == "threshold":
        extra = sorted(set(payload) - {"policy", "threshold"})
        if extra:
            raise PruneError(f"policy 'threshold' does not accept {extra}")
        if "threshold" not in payload:
            raise PruneError("policy 'threshold' requires threshold")
        return plan_prune(table, threshold=_prune_number(payload["threshold"], "threshold"))
    raise PruneError(f"unknown prune policy {policy!r}")


class _BodyLimitMiddleware:
    """Reject oversized request bodies before JSON parsing allocates them."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message["body"])
                if received > self.max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"request body exceeds {self.max_bytes} bytes",
                    )
            return message

        await self.app(scope, limited_receive, send)


def _record_payload(record: JobRecord) -> dict[str, object]:
    return {
        "job_id": record.job_id,
        "config_hash": record.config_hash,
        "spec": record.spec,
        "status": record.status,
        "created_at": record.created_at,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
        "result": record.result,
        "error": record.error,
    }


def _contained(path: str, root: Path) -> Path:
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"path {path!r} is outside the configured data root",
        ) from exc
    if not resolved.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"file not found: {path}")
    return resolved


def create_app(
    *,
    home: str | Path | None = None,
    token: str | None = None,
    data_root: str | Path | None = None,
    bind_host: str = "127.0.0.1",
    max_memory_bytes: int | None = None,
    max_rows: int | None = None,
    max_body_bytes: int = 1_048_576,
) -> FastAPI:
    """Build the API application.

    Args:
        home: State directory for jobs, cache and run artifacts.
        token: Bearer token. Required when ``bind_host`` is not loopback.
        data_root: The only directory from which request paths may be read.
            Defaults to ``<home>/data``.
        bind_host: Used for the fail-closed off-loopback check.
        max_memory_bytes: Admission budget; defaults to 60% of physical RAM.
        max_rows: Row cap; defaults to ``DSHAP_MAX_ROWS`` or one million.
        max_body_bytes: Maximum accepted request body, checked while streaming.

    Raises:
        RuntimeError: When binding a non-loopback address without a token.
    """
    if not _is_loopback(bind_host) and not token:
        raise RuntimeError("refusing to expose the API off loopback without DSHAP_AUTH_TOKEN")

    home_path = default_home() if home is None else Path(home)
    root = home_path / "data" if data_root is None else Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    store = JobStore(home_path)
    memory_limit = default_max_memory_bytes() if max_memory_bytes is None else max_memory_bytes
    row_limit = default_max_rows() if max_rows is None else max_rows
    execution_lock = threading.Lock()

    def authenticate(authorization: str | None = Header(default=None)) -> None:
        if token is None:
            return
        expected = f"Bearer {token}"
        if authorization is None or not hmac.compare_digest(authorization, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="missing or invalid bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    app = FastAPI(
        title="dshap-engine",
        version=package_version(),
        description="Data Shapley valuation with a Merkle-committed payout manifest.",
        dependencies=[Depends(authenticate)],
    )
    app.add_middleware(_BodyLimitMiddleware, max_bytes=max_body_bytes)
    app.state.store = store
    app.state.home = home_path
    app.state.data_root = root
    app.state.execution_lock = execution_lock
    app.state.max_memory_bytes = memory_limit
    app.state.max_rows = row_limit

    def require_job(job_id: str) -> JobRecord:
        record = store.get(job_id)
        if record is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job not found")
        return record

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": package_version(),
            "data_root": str(root),
            "models": list(AVAILABLE_MODELS),
        }

    @app.post("/v1/jobs", status_code=status.HTTP_200_OK)
    def submit_job(payload: dict[str, object]) -> dict[str, object]:
        try:
            spec = JobSpec.from_dict(payload)
        except (JobError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        _contained(spec.data, root)
        if spec.labels is not None:
            _contained(spec.labels, root)

        with execution_lock:
            try:
                result = run_job(
                    spec,
                    home=home_path,
                    store=store,
                    max_memory_bytes=memory_limit,
                    max_rows=row_limit,
                )
            except AdmissionError as exc:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)
                ) from exc
            except JobConflictError as exc:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
            except (JobError, ValueError, FileNotFoundError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
                ) from exc
            except OSError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
                ) from exc
        return result.summary()

    @app.get("/v1/jobs")
    def list_jobs(limit: int = 50) -> dict[str, object]:
        if limit < 1 or limit > 500:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="limit must be between 1 and 500",
            )
        return {"jobs": [_record_payload(record) for record in store.list(limit=limit)]}

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, object]:
        return _record_payload(require_job(job_id))

    @app.get("/v1/jobs/{job_id}/values")
    def get_values(job_id: str) -> dict[str, object]:
        record = require_job(job_id)
        if record.status != "completed":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"job is {record.status}, not completed",
            )
        try:
            table = read_values(home_path / "runs" / job_id / "values.json")
        except (ValuesError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
            ) from exc
        return table.to_dict()

    @app.post("/v1/jobs/{job_id}/prune")
    def prune_job(job_id: str, payload: dict[str, object]) -> dict[str, object]:
        record = require_job(job_id)
        if record.status != "completed":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"job is {record.status}, not completed",
            )
        try:
            spec = JobSpec.from_dict(record.spec)
            _contained(spec.data, root)
            if spec.labels is not None:
                _contained(spec.labels, root)
            table = read_values(home_path / "runs" / job_id / "values.json")
            manifest = load_manifest(home_path / "runs" / job_id / "manifest.json")
            verify_manifest(manifest)
            plan = _plan_from_payload(table, payload)
        except PruneError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except (JobError, ManifestError, ValuesError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
            ) from exc

        keep = tuple(sorted(row_position(table.row_ids[index]) for index in plan.keep_indices()))
        out_dir = home_path / "runs" / job_id / "pruned"
        outputs: dict[str, str] = {}
        with execution_lock:
            try:
                if spec.estimator == "knn":
                    if spec.labels is None:  # pragma: no cover - spec validation
                        raise PruneError("knn job has no labels path")
                    vectors_out = out_dir / "vectors.npy"
                    labels_out = out_dir / "labels.npy"
                    write_pruned_embeddings(spec.data, spec.labels, vectors_out, labels_out, keep)
                    outputs = {"data": str(vectors_out), "labels": str(labels_out)}
                else:
                    data_out = out_dir / "data.csv"
                    write_pruned_csv(spec.data, data_out, keep)
                    outputs = {"data": str(data_out)}
                values_out = out_dir / "values.json"
                write_values(values_out, filter_values(table, plan))
                outputs["values"] = str(values_out)
                report = dict(plan.report)
                report["job_id"] = job_id
                report["outputs"] = outputs
                write_prune_report(out_dir / "report.json", report)
            except PruneError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
                ) from exc
            except OSError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
                ) from exc
        return report

    @app.get("/v1/jobs/{job_id}/manifest")
    def get_manifest(job_id: str) -> dict[str, object]:
        record = require_job(job_id)
        if record.status != "completed":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"job is {record.status}, not completed",
            )
        try:
            manifest = load_manifest(home_path / "runs" / job_id / "manifest.json")
            verify_manifest(manifest)
        except (ManifestError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
            ) from exc
        return manifest

    @app.get("/v1/jobs/{job_id}/proof/{row_id}")
    def get_proof(job_id: str, row_id: str) -> dict[str, object]:
        record = require_job(job_id)
        if record.status != "completed":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"job is {record.status}, not completed",
            )
        try:
            manifest = load_manifest(home_path / "runs" / job_id / "manifest.json")
            verify_manifest(manifest)
            proof = proof_for_row(manifest, row_id)
            raw_rows = manifest.get("rows")
            if not isinstance(raw_rows, list):
                raise ManifestError("manifest rows are missing")
            row_hash = ""
            for row in raw_rows:
                if isinstance(row, Mapping) and row.get("row_id") == row_id:
                    row_hash = str(row.get("row_sha256", ""))
                    break
            data_block = manifest.get("data")
            if not isinstance(data_block, Mapping):
                raise ManifestError("manifest data block is missing")
            root = str(data_block["merkle_root"])
            valid = verify_inclusion(row_hash, proof, root)
        except (ManifestError, OSError, KeyError) as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return {
            "row_id": row_id,
            "row_sha256": row_hash,
            "proof": [{"side": step.side, "hash": step.hash} for step in proof],
            "merkle_root": root,
            "valid": valid,
        }

    return app


__all__ = ["create_app"]
