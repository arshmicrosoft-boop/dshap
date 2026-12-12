# HTTP API

A single-process, loopback-first HTTP wrapper over the same jobs the CLI runs.
It exists so a service can submit a valuation without shelling out.

```bash
dshap serve                                  # 127.0.0.1:8787, loopback only
dshap serve --token "$DSHAP_AUTH_TOKEN" --data-root /srv/datasets
```

Binding a non-loopback address without a token is a startup failure, not a
warning — see [`SECURITY.md`](SECURITY.md) rule 1. With a token configured, send
`Authorization: Bearer <token>`; comparison is constant-time.

Paths in a request body are resolved and checked for containment under
`--data-root` (default `<home>/data`). Escapes are `403`, missing files `404`.

## Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | liveness: version, data root, available models |
| `POST` | `/v1/jobs` | submit a valuation — synchronous `200`, or `202` with `?background=true` |
| `GET` | `/v1/jobs` | list recent jobs (`?limit=`, 1–500, default 50) |
| `GET` | `/v1/jobs/{job_id}` | job record: status, timings, errors |
| `POST` | `/v1/jobs/{job_id}/cancel` | cancel a job that has not started |
| `GET` | `/v1/jobs/{job_id}/values` | `values.json` for a completed job |
| `GET` | `/v1/jobs/{job_id}/manifest` | the payout manifest (reverified before it is served) |
| `GET` | `/v1/jobs/{job_id}/proof/{row_id}` | Merkle inclusion proof for one row |
| `POST` | `/v1/jobs/{job_id}/prune` | plan or apply a pruning pass over a completed job |

## Submitting a job

The body is a `JobSpec`. Unknown keys are rejected (`400`), not ignored, so a
typo cannot silently change what runs.

```json
{
  "estimator": "tmc",
  "data": "customers.csv",
  "label_column": "churned",
  "model": "ridge",
  "validation_fraction": 0.25,
  "n_permutations": 200,
  "seed": 0
}
```

| Field | Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| `estimator` | `"knn" \| "tmc" \| "exact"` | required | |
| `data` | string | required | CSV under the data root, or `.npy` for `knn` |
| `labels` | string | `null` | required for `knn`; `.npy` or text |
| `label_column` | string | `null` | required for `tmc`/`exact` |
| `feature_columns` | list of strings | all others | |
| `model` | `"ridge" \| "centroid"` | `"ridge"` | whitelist; no import paths, no pickle |
| `ridge_alpha` | number | `1.0` | must be > 0 |
| `k` | integer | `10` | ≥ 1 |
| `validation_fraction` | number | `0.2` | in (0, 1) |
| `max_queries` | integer | `null` | subsample queries (KNN) |
| `query_batch_size` | integer | `null` | memory/speed trade-off |
| `n_permutations` | integer | `2000` | TMC only |
| `truncation` | `"none" \| "performance" \| "marginal"` | `"none"` | |
| `eps` | number | `1e-3` | |
| `seed` | integer | `0` | |
| `workers` | integer | `1` | thread count for the Rust kernel |
| `checkpoint` | boolean | `true` | resumable runs |
| `policy` | `"shift" \| "clamp"` | `"shift"` | negative values to payout weights |
| `backend` | `"numpy" \| "rust"` | `"numpy"` | `rust` fails loudly if the extension is missing |

### Synchronous

`POST /v1/jobs` runs to completion and returns the summary (`200`). Suitable for
small jobs; the server holds a global execution lock, so concurrent submissions
serialize rather than compete for memory.

### Background

`POST /v1/jobs?background=true` queues the work and answers `202`:

```json
{
  "job_id": "14c91a5cbf04f2fb",
  "config_hash": "…",
  "status": "queued",
  "queued": true,
  "poll": "/v1/jobs/14c91a5cbf04f2fb"
}
```

Poll the `poll` path until `status` is `completed` or `failed`. Job ids are
content-addressed by configuration: resubmitting a config that already completed
returns the existing result (still `200`, no duplicate compute).

### Cancelling

`POST /v1/jobs/{id}/cancel` cancels a job that has **not started** and marks it
`failed` with reason `cancelled before it started`.

A **running** job answers `409` and is allowed to finish. Numeric work inside
NumPy or the Rust kernel has no cancellation point; pretending otherwise would
kill a process mid-write and leave a corrupt run directory. To stop a long
running job, terminate the server process — the run directory is then
incomplete, and `dshap` will not serve its manifest.

A **completed** job answers `409` and is immutable.

## Errors

| Status | Meaning |
| :--- | :--- |
| `400` | invalid spec, unknown field, bad bounds, unreadable input |
| `401` | missing/incorrect bearer token |
| `403` | path outside the data root |
| `404` | no such job, or missing input file |
| `409` | job conflict: already running, already completed, or another process holds the lock |
| `413` | body larger than `max_body_bytes` (default 1 MiB) |
| `422` | the filesystem said no (permissions, disk full) |

## Resource limits

Admission control runs **before** any compute:

| Variable | Meaning | Default |
| :--- | :--- | :--- |
| `DSHAP_MAX_MEMORY` | memory budget in bytes | 60% of physical RAM |
| `DSHAP_MAX_ROWS` | maximum input rows | 1,000,000 |

A job whose estimated peak exceeds the budget is rejected with `400`. One job
executes at a time, guarded by an OS-level advisory lock, so two API processes
sharing a `--home` cannot interleave runs or corrupt the job store: the loser
gets `409` immediately instead of blocking.
