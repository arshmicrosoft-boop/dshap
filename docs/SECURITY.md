# Security posture

Valuation engines sit next to proprietary datasets, so the threat model is not
only "external attacker" — it is "the service is asked to do something that
executes untrusted code or eats all the memory on the box".

## Rules

### 1. Loopback by default

`dshap serve` binds `127.0.0.1:8787`. Binding any non-loopback address without
`DSHAP_AUTH_TOKEN` set is a startup failure, not a warning. A warning in a log
file is not a security control.

### 2. No arbitrary code execution

The API accepts **only whitelisted model specs** (`logreg`, `mlp-small`, `knn`,
…). It never accepts an import path, a dotted class name, or a pickle. This
rules out the most convenient design and the most convenient design is an RCE.

### 3. Admission control before compute

Estimated peak memory is a function of row count, embedding dimension, query
batch size and engine. Jobs whose estimate exceeds `DSHAP_MAX_MEMORY` (default
60% of physical RAM) are rejected with an explanation *before* any training
starts. One heavy job at a time. An OOM kill halfway through a two-hour run is a
worse outcome than a fast rejection.

### 4. Path containment

Every path from a request is resolved and checked for containment in an allowed
root using path semantics (`Path.resolve().is_relative_to(root)`), never string
prefixes — `../` and symlinks both defeat prefix checks.

### 5. Upload limits

Body size caps, dtype and dimension validation before allocation, and a cap on
row count. "Read this 40 GB array into RAM" must fail at the door.

### 6. Minimal core

`import dshap` pulls NumPy only. FastAPI and Uvicorn live in `[api]`;
sentence-transformers lives in `[text]`. A library user should never inherit a
web server or a model download.

## Out of scope for v1

Multi-tenant identity, per-user quotas, TLS termination, audit logging. A single
bearer token and a loopback bind is the honest v1 boundary; pretending otherwise
would be worse than saying so.
