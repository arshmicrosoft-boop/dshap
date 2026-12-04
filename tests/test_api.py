"""HTTP transport: auth, containment, idempotency, and real artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dshap.api import create_app
from dshap.manifest import verify_manifest

TOKEN = "test-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


def payload_for(csv_path, **overrides):
    payload = {
        "estimator": "exact",
        "data": str(csv_path),
        "label_column": "label",
        "model": "centroid",
        "validation_fraction": 0.25,
        "seed": 0,
    }
    payload.update(overrides)
    return payload


def make_client(
    tmp_path, *, data_root=None, max_memory_bytes=None, token=TOKEN, max_body_bytes=1_048_576
):
    app = create_app(
        home=tmp_path / "state",
        data_root=data_root or (tmp_path / "inputs"),
        token=token,
        max_memory_bytes=max_memory_bytes,
        max_body_bytes=max_body_bytes,
    )
    return TestClient(app)


def test_health_requires_the_bearer_token(tmp_path):
    client = make_client(tmp_path)
    assert client.get("/health").status_code == 401
    response = client.get("/health", headers=HEADERS)
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_submit_reads_values_manifest_and_proof(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)

    submitted = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS)
    assert submitted.status_code == 200, submitted.text
    summary = submitted.json()
    assert summary["status"] == "completed"
    job_id = summary["job_id"]

    values = client.get(f"/v1/jobs/{job_id}/values", headers=HEADERS)
    assert values.status_code == 200
    assert len(values.json()["rows"]) == 9

    manifest = client.get(f"/v1/jobs/{job_id}/manifest", headers=HEADERS)
    assert manifest.status_code == 200
    assert verify_manifest(manifest.json()).n_rows == 9

    row_id = manifest.json()["rows"][0]["row_id"]
    proof = client.get(f"/v1/jobs/{job_id}/proof/{row_id}", headers=HEADERS)
    assert proof.status_code == 200
    assert proof.json()["valid"] is True


def test_identical_submission_returns_the_same_job(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    first = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS).json()
    second = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS).json()
    assert first["job_id"] == second["job_id"]
    assert second["reused"] is True


def test_proof_endpoint_rejects_a_tampered_manifest(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    summary = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS).json()
    job_id = summary["job_id"]

    manifest_path = tmp_path / "state" / "runs" / job_id / "manifest.json"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8").replace('"phi":', '"phi": 1', 1),
        encoding="utf-8",
    )
    response = client.get(f"/v1/jobs/{job_id}/proof/row-000000", headers=HEADERS)
    assert response.status_code == 404


def test_oversized_request_body_is_rejected_before_parsing(tmp_path):
    client = make_client(tmp_path, max_body_bytes=1_024)
    response = client.post(
        "/v1/jobs",
        content=b"{" + b" " * 2_000 + b"}",
        headers={**HEADERS, "Content-Type": "application/json"},
    )
    assert response.status_code == 413


def test_paths_outside_the_data_root_are_refused(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    outside = make_csv(name="outside.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    response = client.post("/v1/jobs", json=payload_for(outside), headers=HEADERS)
    assert response.status_code == 403


def test_memory_budget_is_rejected_with_413(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root, max_memory_bytes=1)
    response = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS)
    assert response.status_code == 413


def test_unknown_fields_are_rejected(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    body = payload_for(csv_path)
    body["python_import"] = "os.system"
    response = client.post("/v1/jobs", json=body, headers=HEADERS)
    assert response.status_code == 400


def test_non_loopback_bind_without_a_token_fails_closed(tmp_path):
    with pytest.raises(RuntimeError, match="loopback"):
        create_app(home=tmp_path / "state", bind_host="0.0.0.0", token=None)


def test_listing_jobs_and_missing_jobs(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS)
    listing = client.get("/v1/jobs", headers=HEADERS)
    assert listing.status_code == 200
    assert len(listing.json()["jobs"]) == 1
    assert client.get("/v1/jobs/does-not-exist", headers=HEADERS).status_code == 404


def test_prune_endpoint_writes_a_filtered_dataset(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    job = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS).json()
    response = client.post(
        f"/v1/jobs/{job['job_id']}/prune",
        json={"policy": "bottom-pct", "drop_bottom_pct": 20},
        headers=HEADERS,
    )
    assert response.status_code == 200
    report = response.json()
    assert report["rows_total"] == 9
    assert report["rows_removed"] == 2
    assert Path(report["outputs"]["data"]).exists()
    assert Path(report["outputs"]["values"]).exists()


def test_prune_endpoint_rejects_an_unknown_policy(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    job = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS).json()
    response = client.post(
        f"/v1/jobs/{job['job_id']}/prune",
        json={"policy": "delete-everything"},
        headers=HEADERS,
    )
    assert response.status_code == 400


def test_prune_endpoint_rejects_fields_that_do_not_match_the_policy(make_csv, tmp_path):
    data_root = tmp_path / "inputs"
    data_root.mkdir()
    csv_path = make_csv(name="inputs/data.csv", n=12)
    client = make_client(tmp_path, data_root=data_root)
    job = client.post("/v1/jobs", json=payload_for(csv_path), headers=HEADERS).json()
    for body in (
        {"policy": "negative", "threshold": 0.0},
        {"policy": "bottom-pct", "drop_bottom_pct": 20, "threshold": 0.0},
        {"drop_bottom_pct": 20},
    ):
        response = client.post(
            f"/v1/jobs/{job['job_id']}/prune",
            json=body,
            headers=HEADERS,
        )
        assert response.status_code == 400, body
