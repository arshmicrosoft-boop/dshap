# data-shapley

**A Data Shapley valuation engine that proves its own answers.**

Data Shapley attaches a price to each row of a training set: the average marginal
contribution of that row to a model's validation score, over every possible
subset of the other rows. It is the only attribution method that satisfies the
Shapley axioms, and it is brutally expensive — exact computation needs `2^n`
retrains.

This repository is the engine, not the notebook. The distinguishing features are:

- every approximation is checked against an exhaustive oracle;
- every run is bit-reproducible regardless of how many workers execute it;
- every result ships with a canonical, Merkle-committed payout manifest that can
  be verified offline.

---

## Status

| Phase | Scope | State |
|---|---|---|
| 0 | Scaffold, strict typing, CI | done |
| 1 | Exact oracle, permutation sampler, TMC-Shapley, G-Shapley | done |
| 2 | KNN-Shapley (exact `O(N log N)` + MC fallback), benchmarks | done |
| 3 | Content-addressed cache, parallel workers, checkpoint/resume | done |
| 4 | Job runner, CLI, Merkle payout manifest | done |
| 5 | Local HTTP API | done |
| 6 | Tabular + text examples, reproducible benchmark, docs | done |

Black-box parity against external libraries is **not** claimed; the protocol and
its current status are in [docs/PRIOR_ART.md](docs/PRIOR_ART.md).

## Install

The core library pulls NumPy only.

```bash
uv sync                     # development environment
uv sync --extra api         # + FastAPI/Uvicorn for `dshap serve`
uv sync --extra text        # + sentence-transformers for the text example
```

`import dshap` never imports FastAPI, Uvicorn or a model download.

## Sixty-second check

```bash
uv run dshap demo --n 8 --permutations 20000
```

Prints exact Shapley values next to their Monte Carlo estimate on a synthetic
game where every coalition is an independent uniform draw — i.e. a game with no
additive structure to exploit. The two columns should agree to roughly the
standard error, and the efficiency residual should be at machine precision.

## What is implemented

| Component | Module | Notes |
|---|---|---|
| Exact Shapley | `dshap.exact` | exhaustive `2^n` enumeration; the oracle; `n <= 16` |
| TMC-Shapley | `dshap.tmc` | permutation sampling, optional performance/marginal truncation, Welford mean and variance |
| G-Shapley | `dshap.gshap` | one gradient step per added point, randomised `theta_0`, bias diagnostics |
| KNN-Shapley | `dshap.knn` | exact recurrence per query plus an MC fallback; `N < K` closed form |
| Coalition cache | `dshap.cache` | SQLite/WAL, namespaced by value-function identity |
| Deterministic runner | `dshap.runner` | serial and multi-process execution, append-only checkpoints |
| Ingest | `dshap.ingest` | CSV and `.npy` embeddings, canonical row hashes, deterministic splits |
| Models | `dshap.models` | whitelisted `ridge` and `centroid`, deterministic |
| Jobs | `dshap.jobs` | content-addressed idempotency, admission control, artifacts |
| Manifest | `dshap.manifest` | canonical JSON, RFC 6962 Merkle proofs, integer basis-point payouts |
| CLI | `dshap.cli` | `value`, `manifest`, `cache`, `serve`, `demo` |
| API | `dshap.api` | FastAPI, bearer auth, path containment, synchronous execution |

## Value a dataset

KNN-Shapley over embeddings:

```bash
uv run dshap value knn \
  --data vectors.npy --labels labels.npy \
  --k 10 --validation-fraction 0.2 \
  --output values.json --manifest manifest.json
```

TMC-Shapley over a CSV:

```bash
uv run dshap value tmc \
  --data train.csv --label-column label \
  --model ridge --permutations 2000 --workers 4 \
  --truncation performance --eps 1e-3 \
  --output values.json --manifest manifest.json
```

Exact Shapley (training split must have at most 16 rows):

```bash
uv run dshap value exact \
  --data small.csv --label-column label --model centroid \
  --output values.json --manifest manifest.json
```

Every command prints the ranked rows, the job id, the values and manifest paths,
the Merkle root and the manifest self-hash. A repeated identical submission
returns the same job instead of recomputing.

## Verify a payout manifest

```bash
uv run dshap manifest verify --manifest manifest.json
uv run dshap manifest proof --manifest manifest.json --row row-000003
uv run dshap manifest build --values values.json --out manifest.json --policy clamp
```

`verify` recomputes the self-hash, the Merkle root, every payout weight and the
integer apportionment; it fails loudly on any divergence. `proof` emits a
single-row inclusion proof. The full contract is in
[docs/MANIFEST.md](docs/MANIFEST.md).

## Local HTTP API

```bash
uv sync --extra api
export DSHAP_AUTH_TOKEN=change-me            # PowerShell: $env:DSHAP_AUTH_TOKEN="change-me"
uv run dshap serve --host 127.0.0.1 --port 8787 --data-root ./data
```

```bash
curl -H "Authorization: Bearer $DSHAP_AUTH_TOKEN" http://127.0.0.1:8787/health

curl -X POST http://127.0.0.1:8787/v1/jobs \
  -H "Authorization: Bearer $DSHAP_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"estimator":"knn","data":"./data/vectors.npy","labels":"./data/labels.npy","k":10}'
```

Endpoints: `GET /health`, `POST /v1/jobs`, `GET /v1/jobs`,
`GET /v1/jobs/{id}`, `GET /v1/jobs/{id}/values`,
`GET /v1/jobs/{id}/manifest`, `GET /v1/jobs/{id}/proof/{row_id}`.

The API refuses to bind a non-loopback address without a token, refuses paths
outside `--data-root`, and rejects over-budget jobs before any training starts.
Execution is synchronous under a global lock: this is a local service, not a
multi-tenant queue. See [docs/SECURITY.md](docs/SECURITY.md).

## Measured KNN benchmark

`benchmarks/bench_knn.py` on the machine below, `dim=32`, `queries=100`, `k=10`:

| N | seconds | rows/s | estimated peak | query batch |
|---:|---:|---:|---:|---:|
| 1,000 | 0.010 | 96,383 | 3.9 MiB | 100 |
| 5,000 | 0.046 | 109,725 | 19.6 MiB | 100 |
| 20,000 | 0.237 | 84,306 | 78.2 MiB | 100 |

Environment: Windows 11, Intel Core i5-1235U (10C/12T), 7.7 GB RAM, Python
3.12.13, NumPy 2.5.5. Raw output: `benchmarks/results/knn.json`. These are
wall-clock numbers on one laptop, not a scaling promise; run the benchmark on the
machine you care about.

```bash
uv run python benchmarks/bench_knn.py --n 1000,5000,20000 --json benchmarks/results/knn.json
```

## Examples

```bash
uv run python examples/02_noise_detection.py
uv run python examples/03_text_embeddings_knn.py
uv run --extra text python examples/03_text_embeddings_knn.py
```

`02_noise_detection.py` corrupts four labels in a 16-row dataset and shows the
exact oracle ranking them below the clean rows. `03_text_embeddings_knn.py`
values text rows with KNN-Shapley and prints whether it used MiniLM or the
deterministic offline hashed embedding fallback.

## Correctness strategy

1. **An oracle, not a vibe.** `exact_shapley` enumerates every coalition. Every
   estimator is compared against it on small games.
2. **Two independent definitions.** Exact values are checked against both the
   subset-weight formula and a direct average over all `n!` orderings.
3. **Axioms as tests.** Efficiency, symmetry, null player, additivity.
4. **Determinism as a contract.** Permutation `k` draws from
   `SeedSequence(entropy=seed, spawn_key=(k,))`, so worker count cannot change a
   value. Tested bit-for-bit; resume is tested against an uninterrupted run.

## Honest limits

- **Exact Shapley is only for `n <= 16`.** Beyond that, `2^n` is not a budget.
- **KNN-Shapley is unweighted classification only.** No distance-weighted KNN,
  no KNN regression, no thresholded utility. The denominator is `K`, not
  `min(K, |S|)`; `N < K` uses a separate closed form.
- **The measured KNN range is 20k rows, 100 queries.** The recurrence is
  `O(N log N)` per query and memory grows with `N x batch`; one million rows is a
  different experiment, not a claim.
- **TMC is CPU-bound on retraining.** There is no GPU path. `workers > 1` uses
  processes and requires a picklable value function; per-permutation marginals
  cross the process boundary.
- **Truncation biases values downward** (the tail is credited zero). It is
  opt-in, and `truncation_rate` / `mean_prefix_fraction` are reported every run.
- **G-Shapley is biased twice**: one gradient step is not a retrain, and the
  baseline is `V(theta_0)` for a fresh random `theta_0`, not `V(empty)`. It does
  not claim the efficiency axiom.
- **Only `ridge` and `centroid` are accepted.** Arbitrary model loading is
  deliberately absent: "load this pickle" is an RCE with extra steps.
- **A manifest proves internal consistency**, not that a row hash matches the
  dataset a buyer intended. That check needs the source file.

## Design rules

- One execution path: CLI and HTTP both call `jobs.run_job`. A second code path
  is a second set of bugs, and the determinism contract would stop covering it.
- `nu(())` is always evaluated, never assumed to be zero.
- No silent fallbacks: an unsupported option raises with a message naming what is
  missing.
- Payouts are integer basis points summing to exactly 10000; zero total weight
  fails instead of inventing an equal split.
- No blockchain or smart contracts. A canonical Merkle-committed document is the
  settlement primitive; it can be verified by every party without a chain.

## Prior art

Three reference projects were studied as black boxes and are credited in
[NOTICE](NOTICE): the authors' original implementation, `opendataval` and
`pyDVL`. No code is copied — `pyDVL` is LGPL-3.0, so derivation would change
this project's licence obligations. The clean-room rule and the black-box
benchmark protocol are in [docs/PRIOR_ART.md](docs/PRIOR_ART.md).

## References

- Ghorbani, Zou. *Data Shapley: Equitable Valuation of Data for Machine
  Learning.* ICML 2019. [arXiv:1904.02868](https://arxiv.org/abs/1904.02868)
- Jia et al. *Efficient Task-Specific Data Valuation for Nearest Neighbor
  Algorithms.* VLDB 2019. [arXiv:1908.08619](https://arxiv.org/abs/1908.08619)

Algorithm definitions and citations are in [NOTICE](NOTICE); no upstream code
was copied.

## Licence

MIT.
