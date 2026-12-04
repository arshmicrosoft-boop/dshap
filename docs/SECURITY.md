# Security posture

Valuation engines sit next to proprietary datasets, so the threat model is not
only "external attacker" — it is "the service is asked to do something that
executes untrusted code or eats all the memory on the box".

## Rules

### 1. Loopback by default

`dshap serve` binds `127.0.0.1:8787`. Binding any non-loopback address without a
token is a startup failure, not a warning. A warning in a log file is not a
security control.

The token comes from `--token` or `DSHAP_AUTH_TOKEN`; comparison uses
`hmac.compare_digest`. When no token is configured the API only accepts loopback
connections.

### 2. No arbitrary code execution

The API accepts **only whitelisted model specs**: `ridge` and `centroid`. It
never accepts an import path, a dotted class name, or a pickle. Unknown job
fields are rejected rather than ignored, so a request cannot smuggle a
`python_import` key past validation.

The KNN path reads `.npy` arrays and labels; it does not execute object arrays or
unpickle. Embedding files are treated as data, not code.

### 3. Admission control before compute

Estimated peak memory is a function of row count, embedding dimension, query
batch size and estimator. Jobs whose estimate exceeds the budget are rejected
*before* any training starts.

| Variable | Meaning | Default |
|---|---|---|
| `DSHAP_MAX_MEMORY` | memory budget in bytes | 60% of physical RAM |
| `DSHAP_MAX_ROWS` | maximum input rows | 1,000,000 |

One heavy job at a time: the API holds a global execution lock. An OOM kill
halfway through a two-hour run is a worse outcome than a fast rejection.

### 4. Request body limit

POST/PUT/PATCH bodies are counted as they stream through ASGI and rejected with
`413` once they exceed `max_body_bytes` (default 1 MiB). The limit is enforced
before JSON parsing, so a request cannot make the server allocate an unbounded
body first. It is configurable per app for callers that legitimately need larger
specs.

### 5. Path containment

Every path from a request is resolved and checked for containment in the
configured data root using path semantics
(`Path.resolve().relative_to(root.resolve())`), never string prefixes — `../`
and symlinks both defeat prefix checks. The default root is `<home>/data`.
Missing files are 404; escapes are 403.

### 6. No uploads

v1 has no multipart upload endpoint. The API reads files that already exist under
the data root. That removes the entire class of "parse this attacker-controlled
body into memory" bugs, and the caller can pre-place data with normal filesystem
permissions. Row-count and memory caps still apply to those files.

### 7. Minimal core

`import dshap` pulls NumPy only. FastAPI and Uvicorn live in `[api]`;
sentence-transformers lives in `[text]`; pyarrow lives in `[tables]`. A library
user should never inherit a web server or a model download.

### 8. Verifiable outputs

Every job writes a canonical `manifest.json` whose self-hash, Merkle root, payout
weights and integer apportionment can be recomputed offline with
`dshap manifest verify`. Tampering with a row, a value or a payout fails
verification; the manifest is not trusted because it was produced locally. Reuse
and proof endpoints verify the manifest before serving it, so a modified artifact
cannot be laundered through a stale job row.

### 9. Pruning write boundary

Pruning is the one operation that writes a derivative dataset. It is constrained
on both sides:

- **Inputs.** A prune request names a completed job, and the API re-verifies that
  job's manifest before reading `values.json`. The original data path in the
  stored spec is re-checked for containment in the data root, and pruning only
  reads from it.
- **Policy.** Exactly one of `negative`, `bottom-pct`, or `threshold` is
  accepted; unknown fields and unknown policies are rejected with 400. The drop
  count for `bottom-pct` is clamped to `[1, n − 1]`, so a request cannot erase the
  dataset.
- **Outputs.** Every file is written under `DSHAP_HOME/runs/<job_id>/pruned/`.
  No caller-supplied output path is honoured by the API. The CLI writes to
  explicit user paths because it runs with the user's own filesystem authority.
- **No new code path.** Pruning never loads a model, never imports user code, and
  never retrains. It reads a values table, computes a keep mask, and copies rows.

The `pruned/report.json` file is canonical and derived from the original values
file, so a third party can recompute the same mask. It is not covered by the
original Merkle manifest; if a payout depends on a pruned set, rebuild a manifest
over the filtered `values.json` rather than treating the report as a signature.

## Out of scope for v1

Multi-tenant identity, per-user quotas, TLS termination, audit logging, running
the service as an unprivileged sandbox. A single bearer token and a loopback bind
is the honest v1 boundary; pretending otherwise would be worse than saying so. If
the API is exposed beyond loopback, terminate TLS and authenticate in front of
it.
