# Architecture

## Layering

```
        CLI (argparse)          HTTP API (FastAPI)          library
                 \                    |                       /
                  \                   |                      /
                   +------- jobs.run_job(spec) --------------+
                                    |
                    +---------------+---------------+
                    |                               |
             tmc_shapley                     knn.exact (Phase 2)
                    |                               |
          permutation.scan_permutation          distances
                    |
               value.nu(subset)
                    |
            exact_shapley  (oracle, tests + n <= 16)
```

The single execution path is the point. `run_job` is the only place that decides
what to compute; transports only validate input and serialise output. If the
API grew its own estimation loop, the determinism tests would stop covering it,
and determinism is a contract, not a feature.

## Modules (as of Phase 1)

| Module | Responsibility |
|---|---|
| `dshap.value` | `ValueFunction` protocol, cache protocol, canonical coalition keys |
| `dshap.exact` | exhaustive enumeration — the oracle |
| `dshap.permutation` | per-permutation seeding, ordering scan, truncation policies |
| `dshap.tmc` | Monte Carlo driver: Welford mean/variance, diagnostics |
| `dshap.gshap` | single-gradient-step driver |
| `dshap.games` | synthetic games used by tests and the demo |
| `dshap.cli` | console entry point |

## Determinism contract

```
SeedSequence(entropy=base_seed, spawn_key=(k,)) -> PCG64 -> ordering k
```

Derivation is O(1) per permutation and depends only on `(base_seed, k)`.
Therefore:

- the result does not depend on how permutations are distributed across
  processes (`workers` is a scheduling detail, never a mathematical one);
- an interrupted run resumes by recomputing permutations `k >= checkpoint`
  exactly as they would have been computed;
- the same seed on Linux and Windows produces the same ordering sequence, since
  PCG64 and SeedSequence are platform-independent and the cache key encoding is
  explicitly little-endian.

No module touches the global NumPy random state.

## State layout (Phase 3+)

```
$DSHAP_HOME/                 # default: ./.dshap/
  cache.sqlite               # coalition value cache, WAL
  jobs.db                    # job specs, status, idempotency keys
  runs/<job_id>/
    partials/perm-<k>.jsonl  # per-permutation checkpoints
    values.parquet
    manifest.json
  embeddings/<sha256>.npy    # content-addressed embedding cache
```

`DSHAP_HOME` overrides the default. Nothing is written outside it unless the
caller passes an explicit allowed root.

## Numerical policy

- Value accumulation, means and variances: `float64`.
- Distances in the KNN engine (Phase 2): `float32`, since distance ranking is
  decided by orders of magnitude, not the eighth decimal.
- Tolerances are stated per test as absolute values. `pytest.approx` defaults are
  banned because they are relative and hide small-value errors badly.

## Failure policy

No silent fallbacks. Unsupported options raise, and the message names what is
missing:

- `workers != 1` → `NotImplementedError` naming Phase 3.
- `n > 16` for exact → `ValueError` pointing at `tmc_shapley`.
- unknown truncation policy → `ValueError` at construction, before any compute.

## Phase gates

| Phase | Gate |
|---|---|
| 1 | axioms, oracle agreement, MC convergence, bit-identical reruns |
| 2 | KNN vs brute force for all `K`, efficiency per query, measured `N=10^6` |
| 3 | `workers=1` vs `12` identical; kill -9 → resume identical |
| 4 | canonical JSON byte-stability, Merkle proofs, bps sum == 10000 |
| 5 | idempotent submit, auth refusal off-loopback, over-budget rejected pre-train |
| 6 | one-command reproducible noise-detection benchmark |

## Deliberately absent

Web UI, blockchain adapters, GPU kernels, multi-tenant auth, plugin loading of
arbitrary model code. The last one is a security decision, not a scope decision:
the API accepts only whitelisted model specs, because "load this pickle" is an
RCE with extra steps.
