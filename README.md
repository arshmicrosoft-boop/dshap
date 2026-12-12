# dshap

**Data valuation you can settle on-chain.** `dshap` computes Shapley-value
attribution for dataset rows — how much each row is worth to a model — and emits
a canonical, Merkle-committed payout manifest that a contributor can prove
against and an escrow contract can pay out from.

Three layers, each usable on its own:

| Layer | Language | What it does |
| :--- | :--- | :--- |
| `dshap-core` | Rust | Streaming Merkle ingestion, blocked-distance KNN-Shapley kernels, OpenZeppelin-compatible proofs |
| `dshap-engine` | Python | Job orchestration, estimators (exact / TMC / KNN), manifests, pruning, local HTTP API |
| `contracts/` | Solidity | `DatasetRegistry` (bonded challenges), `VerifiableDataEscrow`, `AnonymousClaimEscrow` |

The Python package is pure Python and installs with no toolchain. The Rust
kernel and the contracts are optional and additive: without them everything
still works, only slower and without on-chain settlement.

## Quickstart

```bash
pip install -e .          # numpy only; no Rust, no Foundry
dshap demo                # exact vs Monte Carlo on a synthetic game
```

Value a real CSV through the public job API — this is
[`examples/01_quickstart.py`](examples/01_quickstart.py), which prints a ranking
and then verifies its own manifest:

```bash
python examples/01_quickstart.py
```

```text
rows valued      : 30
permutations     : 200
efficiency error : 1.110e-16
rank        row_id         phi
   1    row-000021      0.0565
...
manifest         : /tmp/.../manifest.json
merkle root      : d605e1e0af1c7d18c27f826237434eddc0762ea5f7f54838b2829e9282e43028
payout bps total : 10000 (must be 10000)
```

From the command line:

```bash
# Exact KNN-Shapley over embeddings (needs .npy vectors + labels)
dshap value knn --data vectors.npy --labels labels.npy --k 10 --manifest out.json

# Truncated Monte Carlo over a tabular model
dshap value tmc --data dataset.csv --label-column label --permutations 200

# Anyone can check the artifact, offline, with no trust in the producer
dshap manifest verify --manifest out.json
dshap manifest proof  --manifest out.json --index 0
```

`dshap --help` lists every command; `dshap serve` exposes the same jobs over a
loopback-only HTTP API (`docs/API.md` for the request schema).

## Installing the optional layers

```bash
# Rust KNN kernel, ~8-10x faster on large inputs, byte-identical results
pip install maturin
maturin develop --release --manifest-path crates/dshap-python/Cargo.toml
dshap value knn --data v.npy --labels l.npy --backend rust   # opt in explicitly

# Contracts: 10,000-run stateful fuzzing
cd contracts && forge soldeer install && forge test --fuzz-runs 10000
```

One command does the prerequisite check, the extension build and a smoke test:
`python tools/bootstrap.py` (`--check-only` to just report).

## What is verified

Run it yourself; these are the numbers from a clean checkout of this commit.

| Suite | Command | Result |
| :--- | :--- | :--- |
| Python engine | `pytest` | **264 passed** in CI¹, 0 skipped — **78.9%** branch coverage |
| Lint | `ruff check .` | clean |
| Types | `mypy` (strict) | clean, 28 modules |
| Rust core | `cargo test --all --release` | 117 `#[test]` functions, efficiency conservation, thread-invariance, RFC 6962 + OpenZeppelin byte vectors |
| Stylus WASM | `cargo test -p dshap-stylus` | 45 of those tests: BN254/Poseidon parity, Merkle verification, ABI narrowing |
| Solidity | `forge test --fuzz-runs 10000` | 97 test functions: stateful invariants, reentrancy, double-claim, fee-on-transfer tokens, bonded-challenge lifecycle |

¹ In a source checkout without the compiled extension, `pytest` collects 264
tests, of which 252 pass and 7 skip: those 7 are the cross-backend parity tests,
which need `maturin develop` (CI builds the wheel first, so all 264 run there).

The Rust and Solidity suites run in CI (`rust-core-and-invariants`,
`stylus-wasm`, `solidity-foundry-invariants`) rather than here: counts are of
declared tests, not a local run. Python coverage is gated at 75% in CI so an
untested module cannot land silently.

## How the numbers hold up

Four findings from building this, each with a regression test.

**1. Conserving the total does not mean distributing it correctly.** A
Quickselect-Abel "tail factorization" sorted only the top *L* neighbours and
spread the residual uniformly. It reproduced efficiency exactly
($\sum\phi = \nu_{\text{full}}$ to $10^{-16}$) and still produced **141%-333%**
relative $L^2$ error on individual payouts with top-1% ranking overlap near
**0.57**. It is kept only as a named parameter and
`scripts/bench_frontier_accuracy.py` reproduces the negative result; the
documented API cannot reach it.

**2. A parallel kernel leaked state between queries.** `rayon::map_init` reuses
per-thread scratch across items, and the per-query accumulator was never
cleared. On 4,000×400×64d, $\sum\phi$ came out as **5.05 / 2.50 / 0.795** at
1 / 2 / 4 threads instead of **0.195**. The tests all ran one query per batch,
so nothing caught it. Both branches now zero the accumulator per query, pinned by
`multi_query_results_do_not_depend_on_batch_size`.

**3. Proofs must match the chain byte for byte.** The bridge implements
OpenZeppelin's double-hashed leaf
(`keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))`) and
sorted-pair hashing, pinned against Solidity-computed constants in
`test_oz_merkle_leaf_encoding` / `test_oz_merkle_root_encoding`. A one-byte
disagreement here is not a rounding error; it is a claim that reverts on-chain.

**4. Clearing reused scratch space is only half the invariant.** `rayon`
scratch buffers are sized for the full training set, but the Sybil path plays a
smaller game over the deduplicated rows and reuses those buffers for every
query. The keys were repacked for the smaller game and then the *whole* buffer
was sorted, so leftover keys from the previous query were pulled into the current
one: an index appeared twice, `sum(phi)` stayed plausible while every payout
collapsed onto one row (`phi = [1.0, 0, 0, 0]` against `nu_full = 0.5`), and on
the parity fixture correct values were scattered onto the wrong rows with the
total intact. Every read and sort is now confined to `keys[..n_unique]`, pinned
by `abel_kernel_ignores_reused_buffer_tail`, which drives the kernel through
deliberately dirtied oversized buffers.

## Performance

`scripts/bench_vs_python.py`, same process, same data, median of several runs.
Ratios are stable; absolute times depend on the machine.

| Workload | Scale | Vectorized NumPy | `dshap-core` | Speedup |
| :--- | :--- | :---: | :---: | :---: |
| Exact KNN-Shapley | 4,000×400×64d | 0.180 s | 0.019 s | **9.7×** |
| Exact KNN-Shapley | 25,000×500×64d | 1.870 s | 0.235 s | **7.9×** |
| Streaming Merkle ingest | 10⁶ rows (92.5 MB) | 1.390 s | 0.137 s | **10.1×** |

Ingestion is I/O-bound and swings between roughly 3.7× and 10.1× with page-cache
state. See [`BENCHMARKS.md`](BENCHMARKS.md) for gas profiles.

## Architecture

```text
Layer 1  Rust core (crates/dshap-core)
├── knn.rs                 blocked-distance dgemm, bit-packed u64 sort, 4 Shapley kernels
├── merkle.rs              O(log N) RFC 6962 SHA-256 and OpenZeppelin Keccak-256 trees
├── provenance/bridge.rs   Hamilton 10,000-bps apportionment, OZ inclusion proofs
└── provenance/stream.rs   streaming ingestion, resumable checkpoint frontier

Layer 2  Python engine (src/dshap) + PyO3 (crates/dshap-python)
├── knn/exact.py           exact KNN-Shapley; NumPy or Rust backend, never a silent fallback
├── exact.py, tmc.py       exhaustive oracle (n <= 16), truncated Monte Carlo
├── aggregate.py           alpha-trimmed mean across validators, Hamilton bps settlement
├── manifest.py            canonical bytes, Merkle root, offline verification
├── jobs.py, lock.py       job store, admission control, cross-process exclusive lock
└── api.py                 loopback API: bounded bodies, path containment, cancellation

Layer 3  Contracts (contracts/src)
├── DatasetRegistry.sol          bonded challenge window, abandonable challenges
├── VerifiableDataEscrow.sol     SafeERC20 + ReentrancyGuard + BitMaps, OZ Merkle proofs,
│                                immutable Stylus verifier with bounded try/catch fallback
├── ZkVerifiableDataEscrow.sol   IUltraVerifier gate over [datasetRoot, payoutRoot]
└── AnonymousClaimEscrow.sol     Poseidon nullifier anonymous claims, capped at the pool

crates/dshap-stylus   Rust WASM: verify_rfc6962_proof, apportion_hamilton_bps,
                      poseidon2_hash, verify_single_contribution
```

## Verification

```bash
python tools/bootstrap.py                  # prerequisites + extension build + smoke test
python -m pytest                           # engine (coverage gate is CI-only)
python -m ruff check . && python -m mypy
cargo test --all --release                 # Rust core
cd contracts && forge soldeer install && forge test -vvv --fuzz-runs 10000
python scripts/gen_poseidon_solidity.py --check   # measured gas baselines, never hand-edited
```

Live Arbitrum Sepolia runs use `scripts/orchestrate_arbitrum_sepolia.py` with a
burner key from the environment; raw receipts land in `benchmarks/artifacts/`
and `BENCHMARKS.md` quotes `gasUsed` from those files.

## Scope and limitations

* **Task fit.** KNN-Shapley scores marginal utility against a labeled, scored or
  preference-annotated validation set. For unlabeled web-scrape data, pair it
  with a domain quality scorer — see `examples/bittensor_validator_hook.py`.
* **Challenge governance.** `registerDataset` enforces a payable bond and a
  timelocked challenge window; disputes are adjudicated by a configurable
  `disputeResolver` (default: the owner). This is a timelock plus
  skin-in-the-game gate, not a decentralized court.
* **Unaudited.** The contracts are pre-1.0 and have not been audited. Do not
  deposit real value. See [`SECURITY.md`](SECURITY.md).
* **Trusted verifier.** `ZkVerifiableDataEscrow` trusts its `IUltraVerifier`; a
  verifier that always returns `true` reduces the contract to the parent escrow.
  The Noir circuit lives at `zk/shapley_derivation/src/main.nr` with a Rust
  witness generator in `crates/dshap-core/src/zk.rs`.
* **Embedding space.** Exact KNN-Shapley sees representation space. Paraphrased
  duplicates, or embeddings from an untrusted client, can slip past the $L_2$
  norm window in first-seen deduplication.

## Status

Pre-1.0 (`0.1.0`). While the version is `0.x`, the `dshap` Python package's
public surface — the CLI commands, `JobSpec`/`run_job`, and the manifest schema —
may change in a minor release; [`CHANGELOG.md`](CHANGELOG.md) records every
break. The **manifest schema and the contract ABIs are the stable interface**:
manifests written today stay verifiable, and deployed escrows keep working,
because changing either would strand funds.

## Documentation

| Document | Contents |
| :--- | :--- |
| [`docs/MATH.md`](docs/MATH.md) | Estimators, invariants, error bounds |
| [`docs/MANIFEST.md`](docs/MANIFEST.md) | Canonical manifest schema, Merkle construction, payout rules |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Module boundaries and data flow |
| [`docs/SECURITY.md`](docs/SECURITY.md) | Threat model and hardening rules |
| [`SECURITY.md`](SECURITY.md) | How to report a vulnerability |
| [`docs/API.md`](docs/API.md) | HTTP API schema |
| [`docs/PRIOR_ART.md`](docs/PRIOR_ART.md) | What this builds on, and what it does not claim |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Development setup and the bar for a PR |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed, and why |

[![Architecture diagram of soggybiscuits02/dshap](https://gitdiagram.com/soggybiscuits02/dshap/diagram.png)](https://gitdiagram.com/soggybiscuits02/dshap?utm_source=readme&utm_medium=picture)

## License

Apache License 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
