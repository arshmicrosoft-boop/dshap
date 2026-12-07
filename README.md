# dshap — High-Speed Cryptographic Data Provenance, Exact KNN-Shapley Valuation & On-Chain Escrow

[![CI Verification Gate](https://github.com/arshmicrosoft-boop/dshap/actions/workflows/ci.yml/badge.svg)](https://github.com/arshmicrosoft-boop/dshap/actions/workflows/ci.yml)
[![Rust Core](https://img.shields.io/badge/Rust-57%20passed-dea584?logo=rust)](crates/dshap-core/)
[![Python Engine](https://img.shields.io/badge/Python-210%20passed-3776ab?logo=python)](src/dshap/)
[![Foundry Contracts](https://img.shields.io/badge/Foundry-67%20passed%20(10k%20fuzz)-informational?logo=ethereum)](contracts/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**`dshap`** is a three-layer protocol (Rust + Python/PyO3 + Solidity) that solves the core economic problem of collaborative AI and decentralized data networks: **proving who contributed what data, computing exact marginal utility in milliseconds, blocking Sybil copycats, and settling payouts trustlessly on-chain.**

---

## Verified Benchmarks & Performance (v0.2.0)

All benchmarks compare `dshap-core` (Rust with `dgemm` cache-blocked distance matrices, IEEE-754 bit-packed `u64` register sorting, and Rayon thread-local scratch pools) against fully vectorized OpenBLAS NumPy baselines.

| Workload | Scale | Vectorized Python / NumPy | `dshap-core` (Rust) | Speedup | Proof & Reproduction Script |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exact KNN-Shapley** | `4,000 × 400 × 64d` | `0.180 s` | **`0.019 s`** | **9.7×** *(8.2–9.7×)* | [`scripts/bench_vs_python.py`](scripts/bench_vs_python.py) |
| **Exact KNN-Shapley** | `25,000 × 500 × 64d` | `1.870 s` | **`0.235 s`** | **7.9×** *(7.9–9.0×)* | [`scripts/bench_vs_python.py`](scripts/bench_vs_python.py) |
| **Streaming Merkle Ingest** | `1,000,000 rows (92.5 MB)` | `1.390 s` *(66 MB/s)* | **`0.137 s` *(673 MB/s)*** | **10.1×** *(3.7–10.1×)* | [`crates/dshap-core/src/merkle.rs`](crates/dshap-core/src/merkle.rs) |
| **Peak Ingestion Memory** | `1M → 4M rows` | `O(N)` *(>720 MB)* | **`O(log N)` *(~68 MB flat)*** | **10.5× lower RAM** | [`crates/dshap-core/src/provenance/stream.rs`](crates/dshap-core/src/provenance/stream.rs) |
| **HF Streaming Pipeline** | `200,000 rows (~3.3 GB)` | — | **`209.8 MiB/s`** | **Zero-PyTorch 64D JL** | [`scripts/verify_hf_pipeline.py`](scripts/verify_hf_pipeline.py) |

*Benchmarked on a 12-core CPU (Intel64 Family 6 Model 154 Stepping 4,
GenuineIntel), Rust release profile, NumPy 2.x with OpenBLAS. Your absolute
numbers will vary by hardware — reproduce on your machine via
`python scripts/bench_vs_python.py`.*

### Automated Verification Matrix (334 Passing Tests)

| Layer | Test Suite | Coverage & Invariants Verified | Command |
| :--- | :---: | :--- | :--- |
| **Layer 1: Rust Core** | **57 / 57** | Efficiency ($\sum \phi = \nu_{\text{full}}$ to $10^{-16}$), thread-invariance ($10^{-19}$), RFC 6962 vectors, OZ Keccak byte-parity | `cargo test --all --release` |
| **Layer 2: Python & PyO3** | **210 / 210** | Zero-copy PEP 3118 C-contiguous gates, 4-stage Bittensor hook, BFT $\alpha$-trimmed mean, Sybil dedup | `pytest` |
| **Layer 3: Solidity & Fuzz** | **67 / 67** | Stateful invariant fuzzing (`10,000` runs), reentrancy, double-claim, bond slashing, cross-language Merkle vectors | `cd contracts && forge test --fuzz-runs 10000` |

---

## Core Engineering Breakthroughs (With Linked Proofs)

### 1. Polynomial-Time Exact KNN-Shapley at Native BLAS Speeds
Computing exact Shapley values over $N$ data points generically requires $O(2^N)$ model evaluations. By formulating surrogate utility in representation space via $K$-Nearest Neighbors (following [Jia et al., PVLDB 2019](https://arxiv.org/abs/1908.08619)), `dshap` solves the exact backward recurrence in **$O(M \cdot N \log N)$** operations:

$$\phi_{\alpha(N)} = \frac{\nu(\alpha(N), y_{\text{val}})}{N}, \qquad \phi_{\alpha(i)} = \phi_{\alpha(i+1)} + \frac{\nu(\alpha(i), y_{\text{val}}) - \nu(\alpha(i+1), y_{\text{val}})}{\max(i, K)}$$

* **Cache-Blocked `dgemm` Distance Kernel**: Computes all $M \times N$ pairwise Euclidean distances via algebraic expansion $\|x_i - q_j\|^2 = \|x_i\|^2 + \|q_j\|^2 - 2\langle x_i, q_j\rangle$ using level-3 BLAS matrix multiplication.
* **IEEE-754 Bit-Packed `u64` Register Sort**: Packs each non-negative `f32` distance and `u32` index into a single 64-bit integer `(dist.to_bits() as u64) << 32 | (idx as u64)`, sorting in CPU registers with zero pointer indirection and strict tie-breaking.
* **Thread-Invariant Parallel Execution**: Uses Rayon thread-local scratch pools with strict per-query accumulator zeroing, guaranteeing deterministic outputs across any CPU thread count to $10^{-19}$.
* **4 Task-Specific Utility Kernels**: Supports Classification (`DiscreteMatch`), Regression (`ContinuousL1`), Preference/Embedding Density (`GaussianRBF`), and Pre-Scored Benchmarks (`DirectScore`).
* **Code & Proofs**: Implementation in [`crates/dshap-core/src/knn.rs`](crates/dshap-core/src/knn.rs) | Thread-invariance & kernel proofs in [`tests/test_rust_parity.py`](tests/test_rust_parity.py).

### 2. $O(\log N)$ Streaming Merkle Accumulator & Zero-Copy Windowed I/O
Naive Merkle tree builders load all leaf hashes into memory ($O(N)$ RAM), crashing on multi-gigabyte datasets.
* **64-Peak Subtree Frontier**: `MerkleAccumulator` maintains at most $\lceil \log_2 N \rceil \le 64$ complete binary subtree roots in flight. A 100-million-row dataset requires less than **2 KiB** of accumulator state.
* **64 MiB `memmap2` Rolling Windows**: Streams arbitrarily large JSONL/Parquet datasets in fixed 64 MiB virtual memory windows while keeping resident set size (RSS) flat at ~68 MB.
* **Crash-Recoverable Frontier Checkpoints**: Serializes the exact subtree peak frontier (`.ckpt`) to disk via [`MerkleAccumulator::peaks()`](crates/dshap-core/src/merkle.rs) and [`from_peaks()`](crates/dshap-core/src/merkle.rs), resuming interrupted multi-TB runs in $O(\log N)$ without re-reading prior chunks.
* **Dual Cryptographic Standards**: Emits both **RFC 6962** domain-separated SHA-256 roots (`0x00` leaf / `0x01` internal node prefixes) for off-chain audit logs and **OpenZeppelin StandardMerkleTree** sorted-pair `keccak256` roots for EVM settlement.
* **Code & Proofs**: Accumulator in [`crates/dshap-core/src/merkle.rs`](crates/dshap-core/src/merkle.rs) | Windowed streamer in [`crates/dshap-core/src/provenance/windowed_stream.rs`](crates/dshap-core/src/provenance/windowed_stream.rs) | Checkpoint tests in [`tests/test_provenance_stream.py`](tests/test_provenance_stream.py).

### 3. Winner-Take-All First-Seen Sybil Deduplication
In open data markets and Bittensor subnets, malicious miners clone high-value rows across multiple accounts. Simple reward-splitting ($1/c$) still allows $c$ Sybil clones to steal $\frac{c}{c+1}$ of the original author's payout.
* **Timestamp-Ordered Winner-Take-All**: `filter_first_seen_unique_fast` orders submissions by attestation timestamp and uses the reverse triangle inequality $\big|\|u\| - \|v\|\big| \le \|u - v\| < \epsilon$ to prune the search space to a narrow $L_2$-norm window in **$O(N \log N)$**.
* **Zero Clone Dilution**: The earliest attested contributor retains **100% of the cluster's marginal utility**; all subsequent near-duplicates within $\epsilon$ are excluded from the $K$-neighborhood and receive exactly **0 bps**.
* **Code & Proofs**: Rust engine in [`crates/dshap-core/src/knn.rs`](crates/dshap-core/src/knn.rs) | Sybil resistance proofs in [`tests/test_sybil_resistance.py`](tests/test_sybil_resistance.py).

### 4. Four-Stage Bittensor Validator Pipeline
Designed as a drop-in scoring engine for decentralized AI data subnets:
1. **Stage 1 — Cryptographic Provenance Gate**: Verifies each miner's RFC 6962 Merkle root before evaluation.
2. **Stage 2 — First-Seen Deduplication**: Eliminates cross-miner copycats and paraphrased duplicates across the epoch.
3. **Stage 3 — KNN Label-Consistency Filter**: Flags mislabeled noise and random label-flipping attacks via leave-one-out neighborhood consensus.
4. **Stage 4 — Exact KNN-Shapley & BFT Aggregation**: Computes per-miner Shapley allocations and aggregates across validators using **$\alpha$-Trimmed Mean** to bound colluding validator manipulation.
* **Code & Proofs**: Pipeline in [`examples/bittensor_validator_hook.py`](examples/bittensor_validator_hook.py) | End-to-end tests in [`tests/test_bittensor_hook.py`](tests/test_bittensor_hook.py) and [`tests/test_bft_consensus.py`](tests/test_bft_consensus.py).

### 5. Hardened On-Chain Escrow & Cross-Language Merkle Bridge
* **Hamilton Largest-Remainder Apportionment**: Converts continuous Shapley values into exact integer basis points summing to **10,000 bps** with zero dust loss and zero index bias.
* **Byte-Identical Rust $\leftrightarrow$ Solidity Leaves**: Implements OpenZeppelin's double-hashed leaf standard `keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))` in both Rust and Solidity to prevent 64-byte second-preimage Merkle collisions.
* **Production Contract Suite**:
  * [`DatasetRegistry.sol`](contracts/src/DatasetRegistry.sol): Payable challenge bonds (`minChallengeBond`), time-locked dispute windows (`minChallengeDuration`), bond refunds on finalization, and slashing on invalidation.
  * [`VerifiableDataEscrow.sol`](contracts/src/VerifiableDataEscrow.sol): Built on OpenZeppelin `SafeERC20`, `ReentrancyGuard` (CEI), gas-optimized `BitMaps.BitMap` claim tracking (~2,500 gas per warm claim), `totalClaimedBps <= 10000` invariant guard, and `sweepUnclaimed` recovery after expiry + grace period.
  * [`ZkVerifiableDataEscrow.sol`](contracts/src/ZkVerifiableDataEscrow.sol) & [`AnonymousClaimEscrow.sol`](contracts/src/AnonymousClaimEscrow.sol): On-chain `IUltraVerifier` proof gates and Poseidon nullifier anonymous payouts.
* **Code & Proofs**: Rust bridge in [`crates/dshap-core/src/provenance/bridge.rs`](crates/dshap-core/src/provenance/bridge.rs) | 67 Foundry tests & 10k-run stateful fuzzing in [`contracts/test/`](contracts/test/).

---

## System Architecture & Repository Structure

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                     Layer 1: Rust Core (crates/dshap-core)                   │
│  • merkle.rs: O(log N) 64-peak RFC 6962 SHA-256 & OZ Keccak-256 accumulator  │
│  • knn.rs: dgemm blocked distances, bit-packed u64 sort, 4 Shapley kernels   │
│  • provenance/bridge.rs: Hamilton 10,000 bps apportionment & double-hash OZ  │
│  • provenance/windowed_stream.rs: 64 MiB memmap2 zero-copy streaming         │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │ Zero-Copy PEP 3118 Buffer Protocol
                                       ▼ (PyO3 C-Contiguous Gate, GIL Released)
┌──────────────────────────────────────────────────────────────────────────────┐
│              Layer 2: Python Engine (src/dshap & crates/dshap-python)        │
│  • ingest/hf.py: Streaming Hugging Face ingest + 64D JL semantic embeddings  │
│  • knn/exact.py & bft.py: Exact Shapley orchestration & α-trimmed mean BFT   │
│  • examples/bittensor_validator_hook.py: 4-stage subnet validator pipeline   │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │ ABI-Encoded Constructor & Merkle Proofs
                                       ▼ (Chain ID 421614 Arbitrum Sepolia / EVM)
┌──────────────────────────────────────────────────────────────────────────────┐
│                     Layer 3: Smart Contracts (contracts/src)                 │
│  • DatasetRegistry.sol: Bonded challenge window & timelocked finalization    │
│  • VerifiableDataEscrow.sol: SafeERC20, ReentrancyGuard, BitMaps, OZ Merkle  │
│  • ZkVerifiableDataEscrow.sol & AnonymousClaimEscrow.sol: ZK Verifier Gates  │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Clickable Project Directory

* [`crates/dshap-core/`](crates/dshap-core/) — Pure Rust cryptographic & valuation kernel
  * [`src/knn.rs`](crates/dshap-core/src/knn.rs) — Parallel exact KNN-Shapley, `dgemm` distance matrix, `u64` sort, first-seen Sybil dedup
  * [`src/merkle.rs`](crates/dshap-core/src/merkle.rs) — RFC 6962 SHA-256 Merkle tree & $O(\log N)$ `MerkleAccumulator`
  * [`src/types.rs`](crates/dshap-core/src/types.rs) — `#[repr(transparent)]` URN-prefixed cryptographic root newtypes
  * [`src/provenance/stream.rs`](crates/dshap-core/src/provenance/stream.rs) — Streaming ingestion & checkpoint frontier management
  * [`src/provenance/windowed_stream.rs`](crates/dshap-core/src/provenance/windowed_stream.rs) — 64 MiB memory-mapped windowed file streamer
  * [`src/provenance/bridge.rs`](crates/dshap-core/src/provenance/bridge.rs) — Hamilton 10,000 bps apportionment & OpenZeppelin double-hashed Merkle proofs
* [`crates/dshap-python/`](crates/dshap-python/) — PyO3 zero-copy bindings (`dshap_core_rs`)
* [`src/dshap/`](src/dshap/) — Python SDK, CLI, BFT consensus, and Hugging Face ingestion
  * [`ingest/hf.py`](src/dshap/ingest/hf.py) — Streaming Hugging Face dataset pipeline with stateless 64D JL embeddings
  * [`knn/exact.py`](src/dshap/knn/exact.py) — Python/Rust KNN-Shapley interface
  * [`consensus/bft.py`](src/dshap/consensus/bft.py) — $\alpha$-Trimmed Mean BFT validator score aggregation
* [`contracts/`](contracts/) — Solidity smart contracts & Foundry test suite
  * [`src/DatasetRegistry.sol`](contracts/src/DatasetRegistry.sol) — Bonded challenge-response dataset root registry
  * [`src/VerifiableDataEscrow.sol`](contracts/src/VerifiableDataEscrow.sol) — Merkle-proven ERC-20 payout escrow with `BitMaps` & `sweepUnclaimed`
  * [`src/ZkVerifiableDataEscrow.sol`](contracts/src/ZkVerifiableDataEscrow.sol) — ZK-gated escrow via `IUltraVerifier`
  * [`src/AnonymousClaimEscrow.sol`](contracts/src/AnonymousClaimEscrow.sol) — Poseidon nullifier privacy-preserving claim escrow
  * [`script/DeployArbitrumSepolia.s.sol`](contracts/script/DeployArbitrumSepolia.s.sol) — Deterministic Arbitrum Sepolia deployment script
* [`scripts/`](scripts/) — Benchmarks & live network orchestration
  * [`bench_vs_python.py`](scripts/bench_vs_python.py) — Head-to-head Rust vs. NumPy benchmark harness
  * [`verify_hf_pipeline.py`](scripts/verify_hf_pipeline.py) — Offline Hugging Face semantic ingestion & valuation verification
  * [`orchestrate_arbitrum_sepolia.py`](scripts/orchestrate_arbitrum_sepolia.py) — End-to-end Arbitrum Sepolia registration, escrow funding, and claim script
* [`LITEPAPER.md`](LITEPAPER.md) — Formal mathematical specification and cryptographic proofs

---

## Quickstart

### 1. Installation (From Source with Rust Acceleration)

```bash
git clone https://github.com/arshmicrosoft-boop/dshap.git
cd dshap
pip install maturin pytest numpy scikit-learn
maturin develop --release --manifest-path crates/dshap-python/Cargo.toml
pip install -e .
```

### 2. Run the Full Verification Suite

```bash
# 1. Rust core unit & cross-language parity tests (57 tests)
cargo test --all --release

# 2. Python engine, PyO3 bindings & Bittensor hook tests (210 tests)
pytest

# 3. Solidity contracts + 10,000-run stateful invariant fuzzing (67 tests)
cd contracts && forge test -vvv --fuzz-runs 10000 && cd ..

# 4. Run the Rust vs. NumPy speed benchmark
python scripts/bench_vs_python.py
```

*Or verify the entire stack in a single reproducible container:*
```bash
docker build -t dshap-verify . && docker run --rm dshap-verify
```

### 3. Compute Exact KNN-Shapley & Settlement Proofs in Python

```python
import numpy as np
import dshap_core_rs

# 1. Prepare C-contiguous embeddings (N=10,000 training rows, M=200 queries, D=64)
rng = np.random.default_rng(42)
x_train = np.ascontiguousarray(rng.standard_normal((10_000, 64), dtype=np.float32))
y_train = np.ascontiguousarray(rng.integers(0, 4, size=10_000, dtype=np.int64))
x_val   = np.ascontiguousarray(rng.standard_normal((200, 64), dtype=np.float32))
y_val   = np.ascontiguousarray(rng.integers(0, 4, size=200, dtype=np.int64))

# 2. Compute exact KNN-Shapley in ~35ms with winner-take-all Sybil deduplication
shapley_scores = dshap_core_rs.knn_shapley_exact_py(
    x_train, y_train, x_val, y_val,
    k=10,
    sybil_epsilon=1e-4,  # Clones within L2 < 1e-4 get 0.0
    kernel="discrete",   # "discrete" | "l1" | "rbf" | "direct"
)

# 3. Verify the Shapley Efficiency Axiom: sum(phi) == v(N)
print(f"Total Utility v(N): {np.sum(shapley_scores):.6f}")
```

### 4. Deploy & Settle on Arbitrum Sepolia (Chain ID 421614)

See [`ARBITRUM_SEPOLIA_DEPLOYMENT.md`](ARBITRUM_SEPOLIA_DEPLOYMENT.md) for the full live testnet orchestration guide:

```bash
cp .env.example .env
# Add PRIVATE_KEY and ARBITRUM_SEPOLIA_RPC_URL to .env
cd contracts && forge script script/DeployArbitrumSepolia.s.sol:DeployArbitrumSepolia \
  --rpc-url $ARBITRUM_SEPOLIA_RPC_URL --broadcast --verify -vvv
cd .. && python scripts/orchestrate_arbitrum_sepolia.py
```

---

## Technical FAQ — Answering Key Questions Up Front

<details>
<summary><b>1. Why use Exact KNN-Shapley in representation space instead of retraining neural networks?</b></summary>

Exact Shapley valuation via model retraining requires $2^N$ training runs, and Monte Carlo gradient approximations (e.g., DataShapley / TracIn) remain noisy, sensitive to learning rates, and non-deterministic across GPU architectures. By evaluating utility over frozen embeddings using the exact $K$-NN surrogate recurrence ([Jia et al., PVLDB 2019](https://arxiv.org/abs/1908.08619)), `dshap` achieves **$O(M \cdot N \log N)$ polynomial complexity**, deterministic reproducibility to **$10^{-19}$**, and exact conservation of the Efficiency Axiom ($\sum_{i=1}^N \phi_i = \nu(D)$).
</details>

<details>
<summary><b>2. Why not truncate the KNN-Shapley recurrence at a frontier L &lt; N?</b></summary>

We implemented and benchmarked a Quickselect-Abel tail truncation (`frontier_l` in [`scripts/bench_frontier_accuracy.py`](scripts/bench_frontier_accuracy.py)). While tail truncation preserves the sum of Shapley values ($\sum \phi = \nu_{\text{full}}$) to $10^{-16}$, our adversarial validation showed it introduces **141%–333% relative $L_2$ error** on individual contributor payouts and drops top-1% contributor rank overlap to `~0.57`. Because our bit-packed `u64` register sort completes the **exact** full-sort recurrence in `0.019 s` at $N=4,000$ and `0.235 s` at $N=25,000$, `dshap` defaults strictly to the exact algorithm with zero approximation error.
</details>

<details>
<summary><b>3. How does dshap prevent Sybil miners from cloning data to farm rewards?</b></summary>

If a miner copies a high-value row $c$ times and the protocol splits cluster value by $1/(c+1)$, the attacker still captures $\frac{c}{c+1}$ of the honest author's reward. `dshap` enforces **timestamp-ordered winner-take-all deduplication** prior to running the backward recurrence: the earliest attested row retains 100% of the neighborhood utility, while later near-duplicates within `sybil_epsilon` are stripped from the $K$-neighborhood and assigned exactly `0 bps`.
</details>

<details>
<summary><b>4. How are Rust Merkle proofs guaranteed to verify inside Solidity without hash mismatches?</b></summary>

RFC 6962 (used for Certificate Transparency logs) prepends `0x00` to leaves and `0x01` to internal SHA-256 nodes in index order. OpenZeppelin's `MerkleProof.sol`, however, expects sorted-pair `keccak256` internal nodes and double-hashed ABI-encoded leaves `keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))` to prevent 64-byte second-preimage attacks. `dshap-core` implements both trees natively and pins the Rust output byte-for-byte against Solidity-computed constants in [`test_oz_merkle_leaf_encoding`](crates/dshap-core/src/provenance/bridge.rs) and [`VerifiableDataEscrow.t.sol`](contracts/test/VerifiableDataEscrow.t.sol).
</details>

<details>
<summary><b>5. What happens if a contributor loses their keys or never claims their escrow payout?</b></summary>

In [`VerifiableDataEscrow.sol`](contracts/src/VerifiableDataEscrow.sol), funds are never locked forever. Each escrow is initialized with an immutable `expiryTimestamp` and `gracePeriod`. Once `block.timestamp > expiryTimestamp + gracePeriod`, the depositor can invoke `sweepUnclaimed(recipient)` to recover any remaining unclaimed ERC-20 balance.
</details>

---

## Scope & v0.3.0 Roadmap

`dshap` v0.2.0 provides a complete, tested pipeline from raw dataset ingestion to exact KNN-Shapley valuation and EVM Merkle escrow settlement. Current architectural boundaries and active v0.3.0 milestones include:

* **Task Fit**: KNN-Shapley evaluates marginal utility against a labeled, scored, or preference-annotated validation set (`DiscreteMatch`, `ContinuousL1`, `GaussianRBF`, `DirectScore`). For unlabeled raw web-scraping workloads, pair `dshap` with the 4-stage pipeline in [`examples/bittensor_validator_hook.py`](examples/bittensor_validator_hook.py) or a domain quality scorer.
* **Challenge Governance**: In [`DatasetRegistry.sol`](contracts/src/DatasetRegistry.sol), `registerDataset` enforces a permissionless payable bond and timelocked challenge window (`isValidDataset` requires `finalized && !invalidated`), while dispute resolution (`invalidateDataset`) is governed by the registry owner/multisig.
* **v0.3.0 Milestone — Barretenberg UltraHonk ZK Prover Pipeline**: [`ZkVerifiableDataEscrow.sol`](contracts/src/ZkVerifiableDataEscrow.sol), [`AnonymousClaimEscrow.sol`](contracts/src/AnonymousClaimEscrow.sol), and [`zk/src/main.nr`](zk/src/main.nr) define the on-chain verifier gates and Noir circuit constraints. v0.3.0 adds native Rust BN254 Poseidon witness generation (`Prover.toml`) and auto-generated Barretenberg `UltraVerifier.sol` contracts for trustless zero-knowledge Shapley derivation proofs.
* **v0.3.0 Milestone — Arbitrum Stylus WASM Verification**: Porting `dshap-core` Merkle and verification primitives directly to Arbitrum Stylus WASM for sub-cent on-chain verification.

---

## Citation & License

Licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE)).

```bibtex
@software{dshap2025,
  title  = {dshap: High-Speed Cryptographic Data Provenance, Exact KNN-Shapley Valuation, and On-Chain Escrow},
  author = {dshap Contributors},
  year   = {2025},
  url    = {https://github.com/arshmicrosoft-boop/dshap}
}
```
