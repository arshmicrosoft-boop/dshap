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
| **Dataset Provenance** (`merkle.rs`, `stream.rs`) | Recomputable RFC 6962 SHA-256 Merkle roots and inclusion proofs at ~445 MB/s with $O(\log N)$ accumulator state (~68 MB RSS) and crash-recoverable frontier checkpoints. | Proves *which* bytes were committed and *when*. Does not judge data quality on its own. |
| **KNN-Shapley Valuation** (`knn.rs`, `src/dshap/knn/`) | Computes exact Shapley values (to $\sim 10^{-16}$ against brute force) for a $K$-Nearest Neighbors surrogate model in $O(M \cdot N \log N)$ time (Jia et al., 2019) across classification and continuous regression targets. | Exact for the **KNN surrogate over embeddings/features**, not for downstream neural network weight updates or RLHF training dynamics. Best suited for labeled, annotation, or preference datasets. |
| **Copycat & Spam Filtering** (`bittensor_validator_hook.py`) | Timestamp-ordered **first-seen deduplication** (`sybil_epsilon`) zeroes exact copies and $\epsilon$-ball near-duplicates so the earliest submitter keeps 100% of the cluster score. Paired with a KNN label-consistency check for mislabeled rows. | Heavy semantic rewrites that land outside the embedding distance threshold $\epsilon$ can still evade geometric deduplication. |
| **Validator Aggregation** (`aggregate.py`) | Coordinate-wise $\alpha$-trimmed mean across multiple validators' holdout sets, followed by Hamilton largest-remainder apportionment to $10,000\text{ bps}$. | **Reduces and bounds** the influence of a $<\alpha$ colluding minority to the spread of honest validators; does **not** make colluder influence zero when honest scores vary. Whoever chooses the holdout set $Q$ controls the valuation. |
| **On-Chain Escrow** (`VerifiableDataEscrow.sol`, `DatasetRegistry.sol`) | `SafeERC20` transfers, `ReentrancyGuard` + CEI on all state changes, `BitMaps.BitMap` claim tracking (1 bit per claim), double-hashed OpenZeppelin leaves `keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))`, `sweepUnclaimed` after `expiryTimestamp + gracePeriod` (depositor only). `DatasetRegistry` enforces a bonded timelock challenge window (`minChallengeBond`, `minChallengeDuration`, `onlyOwner` invalidation with bond forfeiture); `isValidDataset` requires `finalized && !invalidated`, so claims are blocked during an active challenge window. | Proves payouts match the committed score tree; does **not** cryptographically prove on-chain that off-chain Shapley scores were computed honestly. `invalidateDataset` is `onlyOwner` adjudication with skin-in-the-game, not decentralized arbitration. |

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

Measured via `scripts/bench_vs_python.py` — single machine, `--release` with
`target-cpu=native`. Both implementations run on the same data in the same
process, so the ratios are meaningful; the absolute times move with machine
load, so each row shows the observed range rather than one cherry-picked run.

| Workload | Vectorized NumPy (`dshap.knn.exact`) | `dshap-core` (Rust) | Speedup (range) |
| :--- | :---: | :---: | :---: |
| **1M Rows Ingestion + Leaf Hash (92.5 MB)** | 1.39 s (64 MB/s) | **0.137 s (673 MB/s)** | **10.1×** (3.7–10.1×) |
| **Exact KNN-Shapley (4,000 × 400 × 64d)** | 0.18 s | **0.019 s** | **8.2–9.7×** |
| **Exact KNN-Shapley (25,000 × 500 × 64d)** | 1.87 s | **0.235 s** | **7.9–9.0×** |

The ingestion row is I/O-bound and swings between roughly 3.7× and 10× depending
on whether the temp file is still warm in the page cache; the 10.1× / 673 MB/s
figure is the median of 5 interleaved cache-warm trials. For capacity planning
use throughput (673 MB/s warm), not the ratio.

All KNN-Shapley figures above are **exact** against the NumPy reference: same
$K$-neighbour sets, ties broken by row index, and values agree to
$\sim 10^{-7}$ absolute (the residual is the deliberate `f32` distance packing
used for the register sort). Results are independent of thread count and are
reproducible to $\sim 10^{-19}$ run to run — the only variation is
floating-point reduction order inside Rayon. The speedup comes from three
changes, not from approximation:

1. **Distance matrix via `dgemm`.** Expanding
   $\lVert q - x \rVert_2^2 = \lVert q \rVert_2^2 + \lVert x \rVert_2^2 - 2\,q^\top x$
   turns $M \times N \times D$ scalar work into one blocked matrix multiply
   (`matrixmultiply::dgemm`), clamped at $0$ to absorb cancellation. NumPy's
   reference path already does this, so this step is roughly *parity*.
2. **`O(N)` per-thread scratch instead of `O(M·N)`.** The NumPy reference
   materialises a full $M \times N$ `argsort` matrix; the Rust kernel keeps one
   `u64` key buffer and one accumulator per thread and reuses them across
   queries.
3. **Register-packed recurrence.** Each squared distance and its row index are
   packed into one `u64` — `(f32_bits << 32) | index`. Because IEEE-754 bit
   patterns for non-negative floats are order-isomorphic to the floats
   themselves, a plain `u64` sort is a correct distance sort, the index half
   gives tie-breaking for free, and the Shapley recurrence then reads one
   contiguous `u64` array with no indirection through a separate distance vector.

### A negative result we kept

We also implemented an Abel-summation "tail factorization" that sorts only the
top $L$ neighbours via Quickselect and allocates the residual uniformly over the
unsorted tail. It looked good on paper ($O(N + L\log L)$ per query), and it does
preserve Efficiency exactly (measured drift $\sim 10^{-16}$). Measured against
the exact path (`scripts/bench_frontier_accuracy.py`):

| $N$ | $L$ | Max abs error | Relative $L^2$ error | Efficiency drift | Time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 128 | $5.8\times10^{-3}$ | 292% | $1.7\times10^{-16}$ | 0.020 s (exact: 0.021 s) |
| 25,000 | 128 | $2.8\times10^{-3}$ | 188% | $1.9\times10^{-16}$ | 0.259 s (exact: 0.232 s) |

Two things killed it. First, a conserved *total* is not a correct
*distribution*: the tail's per-element Shapley values are not equal, so a uniform
share leaves every individual value 188–292% off in relative $L^2$ terms even
though $\sum \phi = v(D)$ holds to machine precision — a tidy illustration of
why Efficiency alone is a weak validation criterion. Second, **sorting was never
the bottleneck**, so it bought no speed at all. It is therefore not reachable
from the documented API. The code survives behind an explicitly-named parameter
so the result stays reproducible rather than becoming folklore.

---

## Hugging Face Ingestion & Semantic Embeddings (`src/dshap/ingest/hf.py`)

`dshap` includes an offline HF Hub ingestion pipeline that exports datasets into
the standard benchmark manifest format (`data.jsonl` + `vectors.npy` + `labels.txt`)
without requiring PyTorch, SentenceTransformers, or any model downloads:

| Component | What it does | Defaults |
| :--- | :--- | :--- |
| `HfDatasetSpec` | Dataset split specification (id, config, split, text/label/id fields) | `embed_model="hashing"`, `embed_dim=64` |
| `export()` | Loads a split, writes JSONL manifest + embedding arrays | Single-pass dataset read |
| `HashingVectorizer` + JL | Word n-grams (1–2) hashed to 4096 dims, orthogonally projected to 64 dims | Seed `0xD54A9`, no `.fit()`, no network |
| `scripts/bench_hf.py` | End-to-end benchmark: export → Merkle root → KNN-Shapley → dedup check | `validation_size=500` (fixed M, not a fraction of N) |

The hashing n-gram embedding preserves semantic geometry: texts sharing words or
bigrams map to nearby vectors, giving non-trivial KNN-Shapley utility
($\nu_{\text{full}} \approx 0.78\text{–}0.88$ on labeled binary/multi-class data)
without the 1–2 GiB model download and GPU requirement of sentence-transformers.
Use `--embed-model deterministic` for backwards-compatible whole-string hash
pseudo-vectors (coin-flip KNN utility, kept for legacy comparison), or pass a
sentence-transformers model name for full transformer embeddings when PyTorch is
available.

Example — IMDB sanity tier (offline, ~5k rows):
```bash
python scripts/bench_hf.py --dataset imdb --split train --max-rows 5000 \
    --embed-model hashing --k 10 --validation-size 500 --embed-dim 64 --run-dedup
```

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
| **Solidity `DatasetRegistry` & `VerifiableDataEscrow`** (`contracts/`) | **Implemented** | 67 Foundry tests (unit, fuzz, invariant, reentrancy, cross-language leaf/root parity) with `--fuzz-runs 10000`; **not yet deployed to live L2 testnet/mainnet** |
| **ZK Gates** (`ZkVerifiableDataEscrow.sol`, `AnonymousClaimEscrow.sol`, `IUltraVerifier`) | **Implemented** | `ZkVerifiableDataEscrow` is a `VerifiableDataEscrow` subclass gated by `verifyShapleyProof(bytes)` over `[datasetRoot, payoutRoot]` via `IUltraVerifier`; `AnonymousClaimEscrow` preserves the Poseidon-nullifier path as a separate contract. No witness generator or live `UltraVerifier.sol` wired end-to-end yet. |
| **PyPI Package Release** (`.github/workflows/publish.yml`) | **Configured** | OIDC workflow ready; wheels not yet published to PyPI |

---

## License

Licensed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) for details.
