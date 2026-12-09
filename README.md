# dshap — Data Provenance, Exact KNN-Shapley Valuation & On-Chain Escrow

**`dshap`** is a three-layer protocol (Rust + Python/PyO3 + Solidity) for dataset
provenance and contributor payout calculation on labeled or scored datasets.
It combines a bounded-memory streaming Merkle engine (`dshap-core`), a Python
data valuation engine (`dshap-engine`), PyO3 bindings (`dshap-python`), and
Solidity escrow contracts (`contracts/`).

## Verified Results

| Layer | Tests | Coverage |
| :--- | :--- | :--- |
| **Layer 1: Rust Core** | 60 / 60 | Efficiency ($\sum \phi = \nu_{\text{full}}$ to $10^{-16}$), thread-invariance ($10^{-19}$), RFC 6962 vectors, OZ Keccak byte-parity, ZK derivation witness generator |
| **Layer 2: Python & PyO3** | 210 / 210 | Zero-copy C-contiguous gates, 4-stage Bittensor hook, BFT $\alpha$-trimmed mean, Sybil dedup |
| **Layer 3: Solidity & Fuzz** | 70 / 70 | Stateful invariant fuzzing ($10{,}000$ runs), reentrancy, double-claim, bonded two-step challenge, cross-language Merkle vectors |

## Key Implementation Findings

### 1. Efficiency conservation $\neq$ correct distribution

We implemented and benchmarked a Quickselect-Abel "tail factorization"
(`frontier_l`) that sorts only the top $L$ neighbours and allocates the residual
uniformly over the unsorted tail, promising $O(N + L\log L)$ per query.

It conserves Efficiency exactly ($\sum \phi = \nu_{\text{full}}$ to $10^{-16}$),
which made it tempting. But measured against the exact path it produced
**141%–333% relative $L^2$ error** on individual contributor payouts, with
top-1% ranking overlap near **0.57** (essentially random). A correct total is
not evidence of a correct distribution. The approximation is retained behind an
explicitly-named parameter so the negative result stays reproducible
(`scripts/bench_frontier_accuracy.py`); it is not reachable from the documented
API.

### 2. Thread-local scratch leakage in parallel kernels

`knn_shapley_with_utility` uses `rayon::map_init` whose per-thread scratch
state is **reused across items**. The per-query $\phi$ accumulator was never
cleared, so every query's result carried the running total of all earlier
queries that thread had handled. On a 4,000 $\times$ 400 $\times$ 64d run the
Efficiency invariant $\sum\phi$ came out as **5.05 / 2.50 / 0.795** for
1 / 2 / 4 threads; the correct value is **0.195**.

Tests missed it because they use one query per batch. Fixed by zeroing the
accumulator per query in both kernel branches, plus a regression test
(`multi_query_results_do_not_depend_on_batch_size`) that forces a 2-thread pool
and compares `batch=m` against `batch=1`. Verified to fail before the fix
($\phi[0]$: 0.1496 vs 0.0160) and pass after.

### 3. Cross-language Merkle parity

The Rust bridge (`compute_oz_leaf_hash`, `oz_hash_pair`) implements OpenZeppelin's
double-hashed leaf standard
`keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))`
and sorted-pair hashing. Outputs are pinned byte-for-byte to Solidity-computed
constants in `test_oz_merkle_leaf_encoding` / `test_oz_merkle_root_encoding`,
so bridge-generated proofs settle on-chain without hash mismatches.

## Performance

Measured via `scripts/bench_vs_python.py` — same process, same data, median of
multiple runs. Absolute times vary with machine load; ratios are what matter.

| Workload | Scale | Vectorized NumPy | `dshap-core` (Rust) | Speedup |
| :--- | :--- | :---: | :---: | :---: |
| Exact KNN-Shapley | $4{,}000\times400\times64$d | $0.180$ s | $0.019$ s | **9.7$\times$** |
| Exact KNN-Shapley | $25{,}000\times500\times64$d | $1.870$ s | $0.235$ s | **7.9$\times$** |
| Streaming Merkle ingest | $10^6$ rows (92.5 MB) | $1.390$ s | $0.137$ s | **10.1$\times$** |

The ingestion row is I/O-bound and swings between roughly 3.7$\times$ and 10.1$\times$
depending on page-cache state. The 10.1$\times$ / 673 MB/s figure is the
cache-warm median over interleaved trials.

## Architecture

```text
Layer 1: Rust Core (crates/dshap-core)
├── knn.rs: dgemm blocked distances, bit-packed u64 sort, 4 Shapley kernels
├── merkle.rs: O(log N) RFC 6962 SHA-256 & OZ Keccak-256 accumulator
├── provenance/bridge.rs: Hamilton 10,000 bps apportionment, OZ Merkle proofs
└── provenance/stream.rs: streaming ingestion & checkpoint frontier

Layer 2: Python Engine (src/dshap + crates/dshap-python)
├── knn/exact.py: Python/Rust KNN-Shapley interface
├── consensus/bft.py: alpha-trimmed mean BFT validator aggregation
└── examples/bittensor_validator_hook.py: 4-stage subnet validator pipeline

Layer 3: Smart Contracts (contracts/src)
├── DatasetRegistry.sol: bonded challenge window, two-step dispute resolution
├── VerifiableDataEscrow.sol: SafeERC20, ReentrancyGuard, BitMaps, OZ Merkle
├── ZkVerifiableDataEscrow.sol: IUltraVerifier gate over [datasetRoot, payoutRoot]
├── AnonymousClaimEscrow.sol: Poseidon nullifier anonymous claim escrow
└── crates/dshap-stylus: Rust WASM crate — verify_rfc6962_proof, apportion_hamilton_bps
```

## Verification

```bash
# 1. Rust core (60 tests)
cargo test --all --release

# 2. Python engine & PyO3 bindings (210 tests)
pytest

# 3. Solidity contracts + 10,000-run stateful fuzzing (70 tests)
cd contracts && forge test -vvv --fuzz-runs 10000

# 4. Head-to-head Rust vs. NumPy benchmark
python scripts/bench_vs_python.py
```

## Scope & Limitations

* **Task fit**: KNN-Shapley evaluates marginal utility against a labeled,
  scored, or preference-annotated validation set. For unlabeled raw
  web-scraping workloads, pair `dshap` with a domain quality scorer or the
  4-stage pipeline in `examples/bittensor_validator_hook.py`.
* **Challenge governance**: `registerDataset` enforces a permissionless payable
  bond and timelocked challenge window (`isValidDataset` requires
  `finalized && !invalidated && !challenged`). Dispute resolution is mediated
  by a configurable `disputeResolver` (defaulting to the owner) — this is a
  timelock + skin-in-the-game gate, not a decentralized dispute court.
* **ZK derivation gate**: `ZkVerifiableDataEscrow` extends `VerifiableDataEscrow`
  with `verifyShapleyProof` over `[datasetRoot, payoutRoot]` via `IUltraVerifier`.
  The verifier is trusted; a malicious verifier that always returns `true`
  reduces the contract to the parent escrow. A Noir circuit for the derivation
  proof is implemented at `zk/shapley_derivation/src/main.nr` with a Rust
  witness generator in `crates/dshap-core/src/zk.rs` (BN254 Poseidon hash,
  OpenZeppelin sorted-pair Merkle verification, integer backward recurrence).
* **Embedding assumption**: Exact KNN-Shapley operates in representation space.
  If two contributors submit semantically identical data paraphrased differently,
  or embeddings are computed by an untrusted client rather than a deterministic
  pipeline, the $L_2$ norm window in first-seen deduplication can be bypassed.

## License

Licensed under the **Apache License, Version 2.0** (`LICENSE`).
