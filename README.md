# dshap

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Rust](https://img.shields.io/badge/Rust-2024%20edition-orange.svg)
![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg)
![Foundry](https://img.shields.io/badge/Foundry-tested-black.svg)

**High-throughput RFC 6962 dataset fingerprinting, exact KNN-Shapley valuation, and EVM Merkle escrow.**

`dshap` is a Rust and Python toolkit for dataset provenance and contributor payout calculation on labeled or scored datasets. It combines a bounded-memory streaming Merkle engine (`dshap-core`), a Python data valuation and pruning engine (`dshap-engine`), PyO3 bindings (`dshap-python`), and Solidity escrow contracts (`contracts/`).

---

## What It Does (and What It Doesn't)

| Capability | What is guaranteed | Scope & Limitations |
| :--- | :--- | :--- |
| **Dataset Provenance** (`merkle.rs`, `stream.rs`) | Recomputable RFC 6962 SHA-256 Merkle roots and inclusion proofs at ~300 MiB/s with $O(\log N)$ accumulator state (~68 MB RSS) and crash-recoverable frontier checkpoints. | Proves *which* bytes were committed and *when*. Does not judge data quality on its own. |
| **KNN-Shapley Valuation** (`knn.rs`, `src/dshap/knn/`) | Computes exact Shapley values (to $\sim 10^{-16}$ against brute force) for a $K$-Nearest Neighbors surrogate model in $O(M \cdot N \log N)$ time (Jia et al., 2019) across classification and continuous regression targets. | Exact for the **KNN surrogate over embeddings/features**, not for downstream neural network weight updates or RLHF training dynamics. Best suited for labeled, annotation, or preference datasets. |
| **Copycat & Spam Filtering** (`bittensor_validator_hook.py`) | Timestamp-ordered **first-seen deduplication** (`sybil_epsilon`) zeroes exact copies and $\epsilon$-ball near-duplicates so the earliest submitter keeps 100% of the cluster score. Paired with a KNN label-consistency check for mislabeled rows. | Heavy semantic rewrites that land outside the embedding distance threshold $\epsilon$ can still evade geometric deduplication. |
| **Validator Aggregation** (`aggregate.py`) | Coordinate-wise $\alpha$-trimmed mean across multiple validators' holdout sets, followed by Hamilton largest-remainder apportionment to $10,000\text{ bps}$. | **Reduces and bounds** the influence of a $<\alpha$ colluding minority to the spread of honest validators; does **not** make colluder influence zero when honest scores vary. Whoever chooses the holdout set $Q$ controls the valuation. |
| **On-Chain Escrow** (`VerifiableDataEscrow.sol`, `DatasetRegistry.sol`) | Enforces that ERC-20 payouts match a committed OpenZeppelin `keccak256` Merkle tree (`OzKeccak256Root`), gated by `DatasetRegistry` challenge finality and a claim deadline. | Proves payouts match the committed score tree; does **not** cryptographically prove on-chain that off-chain Shapley scores were computed honestly. |

---

## Architecture

```text
Raw Dataset (JSONL / CSV)
   │
   ├─► [1. Provenance: crates/dshap-core/src/merkle.rs & stream.rs]
   │     • 64 MiB memmap2 windows + Rayon parallel hashing
   │     • O(log N) MerkleAccumulator (max 64 subtree peaks in RAM)
   │     • Outputs typed Rfc6962Sha256Root ("rfc6962-sha256:0x...")
   │
   ├─► [2. Valuation Pipeline: crates/dshap-core/src/knn.rs & src/dshap/]
   │     • Stage A: Timestamp-ordered first-seen deduplication (sybil_epsilon)
   │     • Stage B: KNN label-consistency filter (flags mislabeled rows)
   │     • Stage C: Blocked DGEMM distance matrix + O(M · N log N) recurrence
   │     • Outputs per-row Shapley vector φ and manifest-bound values.json
   │
   └─► [3. Settlement Bridge: crates/dshap-core/src/provenance/bridge.rs & contracts/]
         • Hamilton (Largest Remainder) apportionment to 10,000 bps (0 if utility ≤ 0)
         • Builds OpenZeppelin sorted-pair keccak256 tree (OzKeccak256Root)
         • VerifiableDataEscrow.sol verifies proofs against DatasetRegistry.sol
```

### Compile-Time Domain Separation (`types.rs`)
To prevent mixing off-chain manifest roots with on-chain settlement roots, `dshap-core` uses distinct `#[repr(transparent)]` root types with URN prefixes:
* `Rfc6962Sha256Root` (`rfc6962-sha256:0x...`) — RFC 6962 (`0x00` leaf / `0x01` node) SHA-256 tree for dataset manifests.
* `OzKeccak256Root` (`oz-keccak256:0x...`) — Double-hashed ABI-encoded leaf + sorted-pair `keccak256` tree for `VerifiableDataEscrow.sol`.
* `Blake3ContentHash` (`blake3:0x...`) — Content hash for fast line deduplication.
* `PoseidonBn254Root` (`zk-poseidon:0x...`) — BN254 Poseidon root type for ZK circuit development.

---

## Benchmarks

Measured via `scripts/bench_vs_python.py` and `cargo bench`:

| Workload | Pure Python | Vectorized NumPy (`dshap.knn.exact`) | `dshap-core` (Rust) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **1M Rows Ingestion + RFC 6962 Root (92.5 MB)** | ~30 MiB/s | — | **~300 MiB/s (9.9×)** | Multi-core Rayon (~3.8× on 1 core, ~4.9× on 2 cores). Flat ~68 MB RSS up to 10 GiB. |
| **Exact KNN-Shapley (4,000 × 400 × 64d)** | 14.1× slower (scalar loop) | **1.0× (parity)** | **1.0× (parity)** | Both use blocked GEMM (`OpenBLAS` vs `matrixmultiply::dgemm`). Rust uses $O(N)$ per-thread scratch instead of NumPy's $O(M \cdot N)$ `argsort` matrix. |

---

## Quickstart

### 1. Build & Test
```bash
# Build Rust core and PyO3 bindings
cargo test --workspace --release
maturin develop --manifest-path crates/dshap-python/Cargo.toml --release

# Run Python test suite
pytest tests/

# Run Solidity Foundry test suite (requires Foundry)
cd contracts && forge test
```

### 2. Stream a Dataset Root with Crash-Safe Checkpointing
```python
from dshap_rust import streaming_ingest

# Computes RFC 6962 root in O(log N) memory and checkpoints subtree peaks
root_urn, row_count = streaming_ingest("train.jsonl", records_per_chunk=100_000, solidity_compatible=False)
print(f"Processed {row_count} rows -> {root_urn}")
```

### 3. Score Multi-Row Miner Submissions (4-Stage Bittensor Validator Pipeline)
```bash
python examples/bittensor_validator_hook.py
```
The validator plugin (`DshapBittensorScorer`) runs:
1. **Shard Provenance Check:** Slashes miners whose file does not match their committed Merkle root.
2. **First-Seen Deduplication (`sybil_epsilon`):** Orders submissions by commitment timestamp; copies and near-duplicates within $\epsilon$ are excluded from the $K$-neighborhood and receive `0 bps`.
3. **Label-Consistency Check:** Zeroes rows whose labels disagree with their nearest validation neighbors.
4. **KNN-Shapley Apportionment:** Aggregates positive utility per miner UID and normalizes to $10,000\text{ bps}$.

---

## Implementation Status

| Component | Status | Verification |
| :--- | :---: | :--- |
| **Rust RFC 6962 Streaming & Checkpoint Resume** (`merkle.rs`, `stream.rs`) | **Implemented** | Unit, proptest fuzz, and killed-job resume tests passing |
| **Exact KNN-Shapley + Continuous Kernels + First-Seen Dedup** (`knn.rs`, `exact.py`) | **Implemented** | Matches brute-force enumeration to $\sim 10^{-16}$ |
| **4-Stage Bittensor Validator Plugin** (`examples/bittensor_validator_hook.py`) | **Implemented** | 5 regression tests in `tests/test_bittensor_hook.py` |
| **Solidity `DatasetRegistry` & `VerifiableDataEscrow`** (`contracts/`) | **Local Anvil Tested** | 15 Foundry unit & fuzz tests passing; **not yet deployed to live L2 testnet/mainnet** |
| **Noir ZK Anonymous Escrow** (`zk/src/main.nr`, `ZkVerifiableDataEscrow.sol`) | **Prototype / Unwired** | Circuit and contract templates written; **no witness generator or live `UltraVerifier.sol` wired end-to-end** |
| **PyPI Package Release** (`.github/workflows/publish.yml`) | **Configured** | OIDC workflow ready; wheels not yet published to PyPI |

---

## License

Licensed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) for details.
