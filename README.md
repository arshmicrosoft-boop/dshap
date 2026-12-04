# dshap — Verifiable Data Provenance & Shapley Settlement Engine

**Cryptographic data provenance for the AI era.** dshap merges three things that
don't usually coexist: high-performance Rust systems programming, on-chain
cryptographic commitments, and mathematically rigorous Data Shapley valuation.

It solves the **Data Provenance & Poisoning Crisis**: AI labs and decentralized
training networks cannot cryptographically prove who contributed what to a
training dataset, who should be paid, or whether data was maliciously poisoned.

dshap gives you a complete pipeline:

1. **Rust Core Engine** — Zero-copy Merkle ingestion, exact KNN-Shapley
   (`O(M·N log N)`), SHA-256/BLAKE3 hashing, `rayon` parallelism.
2. **PyO3 Python Bindings** — `pip install dshap` and drop Merkle verification
   + Shapley valuation into PyTorch DataLoaders and HuggingFace pipelines.
3. **On-Chain Settlement Hook** — Solidity escrow contract that verifies Merkle
   inclusion proofs and distributes rewards proportionally to Shapley scores.

---

## Repository Layout

```
dshap/
├── crates/
│   ├── dshap-core/           # Rust engine: Merkle, KNN-Shapley, hashing, ingestion
│   └── dshap-python/         # PyO3 bindings (pip-installable)
├── contracts/
│   ├── src/                  # Solidity verification & escrow contracts
│   ├── test/                 # Foundry tests
│   └── foundry.toml
├── benches/                  # Criterion.rs throughput benchmarks
├── Cargo.toml                # Rust workspace
└── README.md
```

---

## Layer 1: Rust Core Engine (`dshap-core`)

### Merkle Commitment (RFC 6962-compatible)

Bit-compatible with the reference Python `dshap.manifest` module:

```
leaf(record)  = SHA256(0x00 || row_sha256_bytes)
node(l, r)    = SHA256(0x01 || l || r)
```

Rows sorted by `row_id` before root computation; splits at largest power of two
below the leaf count. Inclusion proofs verify in `O(log N)`.

### Exact KNN-Shapley

Theorem 1 of Jia et al. (2019). Marginal contributions telescope into a backward
recurrence — no subset enumeration.

| Branch     | Condition | Complexity       |
|------------|-----------|------------------|
| additive   | `N < K`   | `O(M · N)` closed form |
| recurrence | `N >= K`  | `O(M · N log N)` per batch |

No binomial coefficients, so no overflow at `N = 10^6`.

### Zero-Copy Ingestion

`memmap2` memory-mapping + `rayon` parallelism for streaming multi-GB JSONL/CSV
files without heap copies:

```rust
let hashes = dshap_core::ingest::hash_file_lines(Path::new("data.jsonl"))?;
// Vec<(index, blake3_hash)>
```

### Build

```bash
cargo build --release          # dshap-core + dshap-python
cargo test                     # 12 tests, all passing
```

---

## Layer 2: PyO3 Python Bindings (`dshap-python`)

`pip install dshap` — the Rust engine as a drop-in Python package.

```python
import dshap_python as dshap

# 1. Hash every line of a dataset in parallel (BLAKE3, C-speed)
hashes = dshap.hash_file_lines("data.jsonl")  # [(index, hex_hash), ...]

# 2. Commit to a Merkle root
root = dshap.compute_merkle_root([h for _, h in hashes])

# 3. Generate + verify an inclusion proof for any row
proof = dshap.generate_merkle_proof(hashes, 42)
assert dshap.verify_merkle_proof(hashes[42], proof, root) is True

# 4. Exact KNN-Shapley valuation
result = dshap.knn_shapley(
    train_vectors, train_labels, n, dim,
    query_vectors, query_labels, m, dim,
    k=10,
)
print(result.phi)        # per-row Shapley values
print(result.branch)     # "additive" or "recurrence"
print(result.nu_full)    # full-coalition utility
```

Drop into a PyTorch `DataLoader`:

```python
from torch.utils.data import DataLoader
import dshap_python as dshap

dataset = MyDataset("verified_data.jsonl")
loader = DataLoader(dataset, batch_size=32)

# Verify provenance before each training epoch
hashes = dshap.hash_file_lines("verified_data.jsonl")
root = dshap.compute_merkle_root([h for _, h in hashes])
print(f"Epoch committed to Merkle root: {root}")
```

Build + publish:

```bash
cd crates/dshap-python
maturin develop        # install locally for development
maturin publish        # publish to PyPI
```

---

## Layer 3: On-Chain Settlement (`contracts/`)

Solidity escrow contract (`VerifiableDataEscrow.sol`) that makes Shapley
payouts enforceable on-chain.

### Architecture

1. **Off-chain**: Rust engine computes Shapley vector `φ = [φ₁, …, φₙ]`.
2. **Commitment**: Merkle root where each leaf is
   `keccak256(abi.encode(contributor, datasetId, shapleyBps))`.
3. **On-chain**: Contract stores only the root (32 bytes). Contributors claim
   `totalPool × shapleyBps / totalShapleyBps` by presenting a Merkle proof.

### Contract

```solidity
VerifiableDataEscrow escrow = new VerifiableDataEscrow(
    merkleRoot,        // bytes32 — from Rust engine
    datasetId,         // bytes32
    rewardToken,       // address (ERC20)
    totalPool,         // uint256
    totalShapleyBps    // uint256 (= 10000)
);

// Deposit funds
escrow.deposit(totalPool);

// Contributor claims with Merkle proof
escrow.claim(proof, contributor, datasetId, shapleyBps);
```

### Test

```bash
cd contracts
forge install OpenZeppelin/openzeppelin-contracts@v5.0.0
forge test
```

---

## Live Benchmarks

Generated with `python scripts/bench_vs_python.py` on an Intel Core i5-1235U,
Windows 11, Python 3.12, Rust 1.98 release. Rust numbers use the `dshap_python`
PyO3 bindings compiled in release mode.

| Workload | Pure Python | `dshap-core` (Rust) | Speedup |
| :--- | :---: | :---: | :---: |
| **1M Rows Ingestion + Leaf Hash (92.5 MB)** | 2.72s (34.0 MB/s) | **0.356s (259.9 MB/s)** | **7.6x** |
| **Exact KNN-Shapley (4,000 × 400 × 64d)** | 5.76s | **0.237s** | **24.3x** |

Run `cargo bench --bench dshap_benchmarks` for criterion.rs HTML reports with
detailed throughput and memory profiles.

---

## Zero-Knowledge Anonymous Claims (`zk/`, `contracts/src/ZkVerifiableDataEscrow.sol`)

Enterprise contributors (healthcare, finance, government) cannot publicly reveal
which dataset row they contributed. dshap provides a **Zero-Knowledge Nullifier
Layer** — a Noir circuit (`zk/src/main.nr`) plus a Solidity escrow
(`ZkVerifiableDataEscrow.sol`) — that lets contributors:

1. Prove their leaf commitment is inside `datasetMerkleRoot` without revealing
   which leaf (Poseidon Merkle path verification).
2. Prevent double-claiming anonymously via a deterministic
   `nullifierHash = Poseidon(contributor_secret, datasetId)`.
3. Bind the payout to a `recipient` address to prevent MEV front-running.

**Flow:** Contributor generates a ZK proof locally → calls
`claimAnonymous(zkProof, nullifierHash, recipient, shapleyBps)` → Solidity
verifier checks the proof against the committed root → nullifier is marked spent
→ tokens transfer to recipient. The contributor's identity and leaf index remain
private.

---

## Bittensor (TAO) Subnet Validator Integration (`examples/bittensor_validator_hook.py`)

Bittensor subnets rewarding data collection face the **miner poisoning problem**:
miners submit duplicated, synthetic, or corrupted rows. `DshapBittensorScorer`
integrates directly into a validator's forward pass:

1. **Provenance check** — `O(1)` memory-bounded streaming verifies each miner's
   dataset shard matches their on-chain Merkle root commitment. Tampered data
   gets slashed to zero weight.
2. **Exact valuation** — `knn_shapley_py` computes each row's marginal utility
   against the validator's private holdout set in `O(M·N log N)`.
3. **Bittensor weights** — Hamilton basis points are normalized and returned as
   `subtensor.set_weights()`-ready `(uids, weights)`.

---

## Why This Matters

| Problem | dshap's Answer |
|---------|---------------|
| **Data poisoning** | Merkle commitments prove which rows were in the training set; negative-Shapley rows flag toxic data |
| **Copyright theft** | Row-level hashing + inclusion proofs establish provable lineage |
| **Unfair compensation** | Shapley values give principled, axiomatically-unique prices per row |
| **Opaque payouts** | Merkle-committed manifests let any party recompute every byte offline |
| **Scale** | Rust `O(M·N log N)` KNN-Shapley vs Python's `O(2ⁿ)` exact enumeration |

---

## Target Adopters

- **Bittensor subnets** — eliminate synthetic/poisoned data from miner submissions
- **Decentralized compute** (Prime Intellect, Gensyn, Flock.io) — pre-flight
  data verification before GPU training runs
- **Enterprise AI (EU AI Act)** — cryptographic audit logs for training-data
  lineage and copyright compliance
- **AI data marketplaces** — provable attribution and automated escrow payouts

---

## Immediate Roadmap

1. ✅ Rust core engine (Merkle, KNN-Shapley, hashing, ingestion)
2. ✅ PyO3 Python bindings — `pip install` ready via maturin
3. ✅ Solidity escrow contract — Foundry test suite
4. ✅ Byte-windowed streaming — O(1) memory, no OOM on gigabyte files
5. ✅ criterion.rs benchmarks — Rust vs Python (7.6x ingestion, 24.3x KNN)
6. ✅ Technical litepaper — `LITEPAPER.md`
7. ✅ Zero-Knowledge Anonymous Claims — Noir circuit + ZK escrow
8. ✅ Bittensor Subnet Integration — validator scoring hook
9. 📋 Deploy DatasetRegistry to Arbitrum Sepolia — `DeployRegistry.s.sol`
10. 📋 Tag `v0.1.0` release with compiled wheels (`maturin build --release`)
11. 🚀 Grant applications: Arbitrum (Stylus), Filecoin (IPFS verification)

## Testnet Deployment (Arbitrum Sepolia)

The `DatasetRegistry` and `VerifiableDataEscrow` contracts are ready for
Arbitrum Sepolia deployment:

```bash
# Deploy DatasetRegistry
PRIVATE_KEY=0x... forge script script/DeployRegistry.s.sol:DeployRegistry \
  --rpc-url https://sepolia-rollup.arbitrum.io/rpc \
  --broadcast --verify

# Run the settlement relayer
ARBITRUM_SEPOLIA_RPC_URL=https://sepolia-rollup.arbitrum.io/rpc \
DEPLOYER_PRIVATE_KEY=0x... \
TOKEN_ADDRESS=0x... \
DATASET_ID=0x... \
TOTAL_POOL_WEI=1000000000000000000 \
python scripts/settle_escrow.py \
  --values runs/<job_id>/values.json \
  --manifest runs/<job_id>/manifest.json \
  --deploy-registry
```

Contract addresses will be published here after mainnet testnet deployment.

---

## License

MIT. See `LICENSE`.
