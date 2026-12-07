# dshap

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Rust](https://img.shields.io/badge/Rust-2024%20edition-orange.svg)
![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg)
![Foundry](https://img.shields.io/badge/Foundry-tested-black.svg)
![CI](https://img.shields.io/github/actions/status/arshmicrosoft-boop/dshap?label=CI)

**Verifiable dataset provenance, exact KNN-Shapley valuation, and Merkle-proven on-chain payouts.**

`dshap` is a Rust + Python + Solidity toolkit that answers three questions about a dataset:

1. **Provenance:** Did these exact bytes get committed, and when? (RFC 6962 streaming Merkle accumulator)
2. **Valuation:** How much is each row worth to a downstream task? (exact KNN-Shapley, Jia et al. 2019)
3. **Settlement:** Who gets paid, how much, and can they prove it on-chain? (OpenZeppelin Merkle escrow + bonded challenge window)

Everything is measured, nothing is claimed. Benchmarks publish observed ranges, not cherry-picked runs. Approximations that looked good on paper were measured, rejected, and kept in the repo so the negative result stays reproducible. All contracts are Apache-2.0 and tested with 10,000 fuzz runs.

---

## What dshap Does (and What It Doesn't)

| Capability | What is guaranteed | Scope & limitations |
| :--- | :--- | :--- |
| **Dataset Provenance** (`merkle.rs`, `stream.rs`) | Recomputable RFC 6962 SHA-256 Merkle roots and inclusion proofs at **~673 MB/s** with $O(\log N)$ accumulator state (~68 MB RSS) and crash-recoverable frontier checkpoints. | Proves *which* bytes were committed and *when*. Does not judge data quality on its own. |
| **Exact KNN-Shapley Valuation** (`knn.rs`, `src/dshap/knn/`) | Computes exact Shapley values (to $\sim 10^{-16}$ against brute force) for a $K$-NN surrogate in $O(M \cdot N \log N)$ time across classification and continuous regression targets. Thread-invariant, reproducible to $\sim 10^{-19}$. | Exact for the **KNN surrogate over embeddings/features**, not for neural network weight updates or RLHF training dynamics. Best suited for labeled, annotation, or preference datasets. |
| **Copycat & Spam Filtering** (`bittensor_validator_hook.py`) | Timestamp-ordered **first-seen deduplication** (`sybil_epsilon`) zeroes exact copies and $\epsilon$-ball near-duplicates so the earliest submitter keeps 100% of the cluster score. Paired with KNN label-consistency checking. | Heavy semantic rewrites outside the $\epsilon$ threshold can evade geometric deduplication. |
| **Validator Aggregation** (`aggregate.py`) | Coordinate-wise $\alpha$-trimmed mean across validators' holdout sets, then Hamilton largest-remainder apportionment to 10,000 bps. | Bounds colluder influence to the spread of honest validators; does not make it zero. Whoever chooses the holdout set $Q$ controls the valuation. |
| **On-Chain Escrow** (`VerifiableDataEscrow.sol`, `DatasetRegistry.sol`) | `SafeERC20` transfers, `ReentrancyGuard` + CEI, `BitMaps.BitMap` claim tracking, double-hashed OpenZeppelin leaves, `sweepUnclaimed` after `expiryTimestamp + gracePeriod` (depositor only). `isValidDataset` requires `finalized && !invalidated` — claims are blocked during an active challenge window. | Proves payouts match the committed score tree; does **not** cryptographically prove on-chain that off-chain Shapley scores were computed honestly. `invalidateDataset` is `onlyOwner` adjudication with skin-in-the-game, not decentralized arbitration. |

---

## Architecture

Three layers, each independently testable:

```
Raw Dataset (JSONL / CSV)
    │
    ├─► [1. Provenance: crates/dshap-core/src/merkle.rs & stream.rs]
    │     • 64 MiB memmap2 windows + Rayon parallel hashing
    │     • O(log N) MerkleAccumulator (≤ 64 subtree peaks in RAM)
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

* `Rfc6962Sha256Root` (`rfc6962-sha256:0x...`) — RFC 6962 SHA-256 tree for dataset manifests.
* `OzKeccak256Root` (`oz-keccak256:0x...`) — Double-hashed ABI-encoded leaf + sorted-pair `keccak256` tree for `VerifiableDataEscrow.sol`.
* `Blake3ContentHash` (`blake3:0x...`) — Content hash for fast line deduplication.
* `PoseidonBn254Root` (`zk-poseidon:0x...`) — BN254 Poseidon root type for ZK circuit development.

---

## Benchmarks

All numbers below are **measured**, not estimated. Both implementations run on the same data in the same process, so the ratios are meaningful. Absolute times move with machine load, so each row shows the observed range rather than one cherry-picked run.

Measured via `scripts/bench_vs_python.py` — single machine, `--release` with `target-cpu=native`, median of interleaved cache-warm trials.

| Workload | Vectorized NumPy (`dshap.knn.exact`) | `dshap-core` (Rust) | Speedup (observed range) |
| :--- | :---: | :---: | :---: |
| **1M Rows Ingestion + Leaf Hash (92.5 MB)** | 1.39 s (64 MB/s) | **0.137 s (673 MB/s)** | **10.1×** (3.7–10.1×) |
| **Exact KNN-Shapley (4,000 × 400 × 64d)** | 0.18 s | **0.019 s** | **8.2–9.7×** |
| **Exact KNN-Shapley (25,000 × 500 × 64d)** | 1.87 s | **0.235 s** | **7.9–9.0×** |

The ingestion row is I/O-bound and swings between roughly 3.7× and 10× depending on page-cache state; the 10.1× / 673 MB/s figure is the median of 5 interleaved cache-warm trials. For capacity planning, use throughput (673 MB/s warm), not the ratio.

All KNN-Shapley figures are **exact** against the NumPy reference: same $K$-neighbour sets, ties broken by row index, values agree to $\sim 10^{-7}$ absolute (the residual is the deliberate `f32` distance packing used for the register sort). Results are independent of thread count and reproducible to $\sim 10^{-19}$ run to run — the only variation is floating-point reduction order inside Rayon.

### Where the speedup comes from (not approximation)

1. **Distance matrix via `dgemm`.** Expanding $\lVert q - x \rVert_2^2 = \lVert q \rVert_2^2 + \lVert x \rVert_2^2 - 2\,q^\top x$ turns $M \times N \times D$ scalar work into one blocked matrix multiply (`matrixmultiply::dgemm`), clamped at $0$ to absorb cancellation. NumPy's reference already does this, so this step is roughly *parity*.
2. **$O(N)$ per-thread scratch instead of $O(M \cdot N)$.** The NumPy reference materialises a full $M \times N$ `argsort` matrix; the Rust kernel keeps one `u64` key buffer and one accumulator per thread and reuses them across queries.
3. **Register-packed recurrence.** Each squared distance and its row index are packed into one `u64` — `(f32_bits << 32) | index`. Because IEEE-754 bit patterns for non-negative floats are order-isomorphic to the floats themselves, a plain `u64` sort is a correct distance sort, the index half gives tie-breaking for free, and the Shapley recurrence reads one contiguous `u64` array with no indirection.

### A negative result we kept (honesty about approximations)

We implemented an Abel-summation "tail factorization" that sorts only the top $L$ neighbours via Quickselect and allocates the residual uniformly over the unsorted tail. It looked good on paper ($O(N + L\log L)$ per query) and does conserve Efficiency exactly (measured drift $\sim 10^{-16}$). Measured against the exact path (`scripts/bench_frontier_accuracy.py`):

| $N$ | $L$ | Max abs error | Relative $L^2$ error | Efficiency drift | Time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 128 | $5.8\times10^{-3}$ | 292% | $1.7\times10^{-16}$ | 0.020 s (exact: 0.021 s) |
| 25,000 | 128 | $2.8\times10^{-3}$ | 188% | $1.9\times10^{-16}$ | 0.259 s (exact: 0.232 s) |

Two things killed it. First, a conserved *total* is not a correct *distribution*: the tail's per-element Shapley values are not equal, so a uniform share leaves every individual value 188–292% off in relative $L^2$ terms even though $\sum \phi = v(D)$ holds to machine precision — a tidy illustration of why Efficiency alone is a weak validation criterion. Second, **sorting was never the bottleneck**, so it bought no speed at all. It is therefore **not reachable from the documented API**. The code survives behind an explicitly-named parameter so the negative result stays reproducible rather than becoming folklore.

---

## Security Model & Contract Invariants

The on-chain layer (`contracts/`) is hardened to the same adversarial standard as the valuation kernel. Every invariant below is tested in Foundry with 10,000 fuzz runs.

### `VerifiableDataEscrow` — security invariants

| Invariant | Mechanism |
| :--- | :--- |
| ERC-20 transfer safety | `SafeERC20` (`safeTransfer`, `safeTransferFrom`) — handles non-standard tokens (USDT, BNB) that return `void` or `false` |
| Reentrancy | `ReentrancyGuard` (`nonReentrant`) on all state-changing functions; CEI ordering (state written before token transfer) |
| Claim-once tracking | `BitMaps.BitMap` (1 bit per claim index, ~2,500 gas warm, strict index boundary) |
| Payout cap | `totalClaimedBps <= 10_000` — prevents overpayment even with a buggy proof |
| Claim window | `expiryTimestamp`; claims revert with `ClaimWindowClosed` after expiry |
| Fund recovery | `sweepUnclaimed(recipient)` — depositor only, after `expiryTimestamp + gracePeriod`, returns the full remaining balance |
| Zero-bps leaves | Can be marked claimed without a token transfer (no brick on zero-amount transfers) |

### `DatasetRegistry` — bonded challenge window

`registerDataset(root, challengeDuration)` is `payable`: it enforces `minChallengeDuration` and `minChallengeBond`, computes `datasetId = keccak256(root, sender, timestamp)`, and returns it to the escrow. The bond is refunded on `finalizeDataset` (after the challenge window) and forfeited on `invalidateDataset` (owner-only). Roots are immutable per registration — a corrected dataset must be registered as a new record.

`isValidDataset(datasetId, expectedRoot)` returns `true` **only** when `finalized && !invalidated && root == expectedRoot`. Claims against a root still inside its challenge window revert with `InvalidDataset` — this prevents a malicious submitter from registering a fake root and draining an escrow before the dispute period expires.

### Double-hashed leaves (second-preimage resistant)

The leaf construction is pinned byte-for-byte between Rust and Solidity via cross-language tests (`test_oz_merkle_leaf_encoding`, `test_oz_merkle_root_encoding`):

$$\text{Leaf}_i = \text{keccak256}\Big(\text{keccak256}\big(\text{abi.encode}(\text{index}_i, \text{account}_i, \text{bps}_i)\big)\Big)$$

The inner hash prevents a 64-byte internal-node concatenation from being reinterpreted as a leaf preimage. `index` is the leaf's position in the canonically sorted tree, so two contributors sharing `(account, bps)` still get distinct leaves.

### ZK gates — explicit trust boundaries

`ZkVerifiableDataEscrow` extends `VerifiableDataEscrow` and adds `verifyShapleyProof(bytes proof)`, which verifies an `IUltraVerifier` proof over `[datasetRoot, payoutRoot]` before any claim is allowed. The verifier is **trusted** — a malicious verifier that always returns `true` reduces the contract to the parent escrow. The proof does not bind `address(this)` or `totalBudget`, so a valid proof can be replayed into another escrow with the same root pair.

The original Poseidon-nullifier anonymous-claim path is preserved as a separate contract, `AnonymousClaimEscrow` (`SafeERC20`, `ReentrancyGuard`, aggregate `totalClaimedBps` cap), so both cryptographic primitives remain cleanly decoupled. No witness generator or live `UltraVerifier.sol` is wired end-to-end yet; that is planned for a future release.

---

## Cross-Language Proof: Rust ↔ Solidity Byte-for-Byte

The Rust Merkle leaf and root encoding must match Solidity's OpenZeppelin `MerkleProof.verify` exactly, or every bridge-generated proof is unclaimable. This is pinned by two tests that assert identical constants computed on both sides:

| Test | What it pins |
| :--- | :--- |
| `test_oz_merkle_leaf_encoding` | `compute_oz_leaf_hash(index, account, bps)` matches Solidity's `keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))` |
| `test_oz_merkle_root_encoding` | `keccak_merkle_root` matches Solidity's sorted-pair OpenZeppelin tree root |

Run them: `cargo test -p dshap-core test_oz_merkle_leaf_encoding test_oz_merkle_root_encoding`

---

## Hugging Face Ingestion & Semantic Embeddings

`dshap` includes an offline HF Hub ingestion pipeline (`src/dshap/ingest/hf.py`, `scripts/bench_hf.py`) that exports datasets into the standard benchmark manifest format (`data.jsonl` + `vectors.npy` + `labels.txt`) without requiring PyTorch, SentenceTransformers, or any model downloads:

| Component | What it does | Defaults |
| :--- | :--- | :--- |
| `HfDatasetSpec` | Dataset split specification (id, config, split, text/label/id fields) | `embed_model="hashing"`, `embed_dim=64` |
| `export()` | Loads a split, writes JSONL manifest + embedding arrays | Single-pass dataset read |
| `HashingVectorizer` + JL | Word n-grams (1–2) hashed to 4096 dims, orthogonally projected to 64 dims | Seed `0xD54A9`, no `.fit()`, no network |
| `scripts/bench_hf.py` | End-to-end benchmark: export → Merkle root → KNN-Shapley → dedup check | `validation_size=500` (fixed M, not a fraction of N) |

The hashing n-gram embedding preserves semantic geometry: texts sharing words or bigrams map to nearby vectors, giving non-trivial KNN-Shapley utility ($\nu_{\text{full}} \approx 0.78\text{–}0.88$ on labeled binary/multi-class data) without the 1–2 GiB model download and GPU requirement of sentence-transformers.

Example — IMDB sanity tier (offline, ~5k rows):
```bash
python scripts/bench_hf.py --dataset imdb --split train --max-rows 5000 \
    --embed-model hashing --k 10 --validation-size 500 --embed-dim 64 --run-dedup
```

---

## Arbitrum Sepolia Testnet Deployment

A complete testnet deployment pipeline is provided for grant verification and live testing:

* `contracts/script/DeployArbitrumSepolia.s.sol` — Deterministic Foundry deployment script (chain ID 421614) for `DatasetRegistry`, `MockERC20`, `VerifiableDataEscrow`, and `AnonymousClaimEscrow`.
* `scripts/orchestrate_arbitrum_sepolia.py` — Live end-to-end Python orchestrator: dataset ingestion → valuation → registry registration with bond → escrow deployment & funding → multi-contributor claims with Merkle proofs → double-claim reversion test.
* `ARBITRUM_SEPOLIA_DEPLOYMENT.md` — Grant verification package with Arbiscan contract table, transaction hash tracking, one-command reproduction, and the three-pillar grant narrative (sub-cent micro-attribution, Arbitrum Stylus transition, decentralized AI infrastructure).

See [`ARBITRUM_SEPOLIA_DEPLOYMENT.md`](ARBITRUM_SEPOLIA_DEPLOYMENT.md) for the full deployment guide.

---

## Continuous Verification (CI)

Every push and pull request runs the full pipeline in [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

| Job | What it checks |
| :--- | :--- |
| **Rust Core, Fuzz & Invariants** | `cargo clippy -p dshap-core -- -D warnings`, `cargo test --all --release`, cross-language Merkle leaf/root parity |
| **Python Engine** | `uv sync --frozen`, maturin wheel build, `pytest` (210 tests) |
| **Foundry Contracts** | `forge test -vvv --fuzz-runs 10000` (67 tests: unit, fuzz, invariant, reentrancy, cross-language parity) |
| **Release Wheels** | Built on tag (`v*`) for ubuntu-latest and windows-latest, uploaded to GitHub Releases |

Test counts are accurate as of v0.2.0: **57 Rust tests, 210 Python tests, 67 Foundry tests**.

---

## Quickstart

### 1. Build & Test

```bash
# Build Rust core and PyO3 bindings
cargo test --workspace --release

# Run Python test suite
pytest tests/

# Run Solidity Foundry test suite (requires Foundry)
cd contracts && forge test -vvv --fuzz-runs 10000
```

### 2. Stream a Dataset Root with Crash-Safe Checkpointing

```python
from dshap_python import streaming_ingest

# Computes RFC 6962 root in O(log N) memory and checkpoints subtree peaks
root_urn, row_count = streaming_ingest("train.jsonl", records_per_chunk=100_000, solidity_compatible=False)
print(f"Processed {row_count} rows -> {root_urn}")
```

### 3. Score Multi-Row Miner Submissions (4-Stage Bittensor Validator Pipeline)

```bash
python examples/bittensor_validator_hook.py
```

The validator plugin runs:
1. **Shard Provenance Check:** Slashes miners whose file does not match their committed Merkle root.
2. **First-Seen Deduplication (`sybil_epsilon`):** Orders submissions by commitment timestamp; copies and near-duplicates within $\epsilon$ are excluded from the $K$-neighbourhood and receive `0 bps`.
3. **Label-Consistency Check:** Zeroes rows whose labels disagree with their nearest validation neighbors.
4. **KNN-Shapley Apportionment:** Aggregates positive utility per miner UID and normalizes to $10,000$ bps.

---

## Frequently Asked Questions

**Is this exact Shapley?**  
No. It is exact Shapley *for the KNN surrogate model* (Jia et al., 2019), not for a neural network or any downstream model. Computing exact Shapley for a deep network requires $O(2^N)$ retraining runs and is intractable.

**Is the ZK live?**  
No. `ZkVerifiableDataEscrow` is an on-chain gate wired to an `IUltraVerifier` interface; no witness generator or live `UltraVerifier.sol` is deployed yet. The Noir circuit in `zk/src/main.nr` implements the 5-input anonymous-claim layout, not the 2-input `[datasetRoot, payoutRoot]` derivation layout.

**Is `invalidateDataset` decentralized?**  
No. It is `onlyOwner` adjudication with skin-in-the-game (bond forfeiture), not a decentralized dispute court. This is a deliberate, documented trust boundary.

**Why publish a rejected approximation?**  
Because the motivating argument (Abel tail factorization) is superficially convincing and would otherwise be re-proposed. Keeping the negative result in the repo, with measured numbers, prevents it from becoming folklore.

**Can I use USDT or other non-standard ERC-20s?**  
Yes — all transfers use `SafeERC20`, which handles tokens that return `void` or `false`.

---

## Implementation Status (v0.2.0)

| Component | Status | Verification |
| :--- | :--- | :--- |
| Rust RFC 6962 Streaming & Checkpoint Resume | Implemented | Unit, proptest fuzz, killed-job resume tests |
| Exact KNN-Shapley + Continuous Kernels + First-Seen Dedup | Implemented | Matches brute-force to $\sim 10^{-16}$; thread-invariant |
| 4-Stage Bittensor Validator Plugin | Implemented | 5 regression tests |
| Solidity `DatasetRegistry` & `VerifiableDataEscrow` | Implemented | 67 Foundry tests, `--fuzz-runs 10000`; not yet deployed to live L2 |
| ZK Gates (`ZkVerifiableDataEscrow`, `AnonymousClaimEscrow`, `IUltraVerifier`) | Implemented | `ZkVerifiableDataEscrow` is a subclass gated by `verifyShapleyProof`; `AnonymousClaimEscrow` preserved separately. No live verifier wired yet. |
| HF Ingestion Pipeline | Implemented | Offline HashingVectorizer + JL, no PyTorch required |
| Arbitrum Sepolia Deployment | Implemented | Foundry script + Python orchestrator; not yet executed on live testnet |
| PyPI Release | Configured | OIDC workflow ready; wheels not yet published |

---

## License

Licensed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) for details.

All contracts, benchmarks, and documentation are provided as-is with no warranty. Measured numbers are ranges from repeated runs on a single machine; your results will vary.
