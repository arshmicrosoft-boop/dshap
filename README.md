# dshap

**Verifiable data provenance and exact Shapley settlement for AI training data — Rust core, PyO3 bindings, on-chain escrow.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Rust](https://img.shields.io/badge/Rust-2024%20edition-orange.svg)
![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg)
![Foundry](https://img.shields.io/badge/Foundry-tested-black.svg)

| End-to-end | Measured |
| :--- | :--- |
| 10 GiB JSONL → RFC 6962 Merkle root | **33.6 s** · 304.6 MiB/s sustained |
| Ingestion + leaf hash vs pure Python | **8.5×** faster |
| Exact KNN-Shapley (4,000 × 400 × 64d) | **14.1×** faster |

Measured on a 12th-gen Intel i5-1235U, Windows 11, 7.73 GiB RAM.
Median-of-N, conservative numbers. Method and raw JSON: [`BENCHMARKS.md`](BENCHMARKS.md).

## Quickstart

```python
import dshap_python as dshap

# 1. Manifest commitment: JSONL -> RFC 6962 SHA-256 root, O(log N) memory
root, n_rows = dshap.stream_merkle_root_py("train.jsonl", window_mb=64)

# 2. Content-addressed proof: BLAKE3 row hashes -> inclusion proof for row 42
row_hashes = [h for _, h in dshap.hash_file_lines("train.jsonl")]
commit = dshap.compute_merkle_root(row_hashes)
proof = dshap.generate_merkle_proof(row_hashes, 42)
assert dshap.verify_merkle_proof(row_hashes[42], proof, commit)

# 3. Exact KNN-Shapley valuation: O(M*N*log N), no 2^N enumeration
phi = dshap.knn_shapley_py(X.ravel(), y, n, d, Q.ravel(), qy, m, d, k=10).phi
```

`stream_merkle_root_py` is the SHA-256 manifest commitment; `hash_file_lines` is BLAKE3 content addressing. They are **separate trees by design** — do not compare their roots.

---

## Architecture

```mermaid
flowchart LR
    A[Raw JSONL] --> B[Rust Core]
    B --> C[PyO3 Shapley]
    B --> D[RFC 6962 Root]
    C --> E[Noir ZK]
    D --> F[Solidity Escrow]
    E --> F
```

- **Rust Core + RFC 6962** — `memmap2` zero-copy windows, `rayon` SHA-256 leaves, `O(log N)` carry; `leaf = SHA256(0x00‖row)`, `node = SHA256(0x01‖l‖r)`.
- **PyO3 Shapley** — exact KNN-Shapley via Jia et al. (2019) Theorem 1; backward recurrence in `O(M·N log N)`, no subset enumeration.
- **Noir ZK** — Poseidon Merkle path plus `nullifier = Poseidon(secret, datasetId)`; identity and leaf index stay private.
- **Solidity Escrow** — Hamilton basis-point apportionment (`Σ = 10,000`), claims gated by inclusion proofs and spent nullifiers.

---

## Repository layout

```text
dshap/
├── crates/
│   ├── dshap-core/            # Merkle, KNN-Shapley, hashing, streaming ingest
│   └── dshap-python/          # PyO3 bindings (dshap_python)
├── src/dshap/                 # Python engine: manifest, CLI, jobs, pruning
├── contracts/src/             # DatasetRegistry, VerifiableDataEscrow, ZkVerifiableDataEscrow
├── zk/src/main.nr             # Noir anonymous-claim circuit
├── crates/dshap-core/benches/ # Criterion suite
├── examples/                  # Bittensor validator hook, provenance pipeline
└── docs/                      # MATH.md, SECURITY.md, ARCHITECTURE.md, MANIFEST.md
```

## Problem → answer

| Problem | dshap's answer |
| :--- | :--- |
| Data poisoning | Merkle commitments pin exact rows; negative Shapley flags toxic data |
| `O(2^N)` exact Shapley | Jia et al. recurrence → `O(M·N log N)` |
| MEV front-running | Payout bound to `recipient`; Poseidon nullifier |
| Double-claiming | Deterministic nullifier spent once on-chain |
| Unfair compensation | Shapley: efficiency, symmetry, dummy, additivity |
| Opaque payouts | Manifest committed; anyone recomputes the root offline |
| Gigabyte files OOM | 64 MiB windows + `O(log N)` subtree state |

---

## Mathematics & threat model

<details>
<summary><b>Exact KNN-Shapley in O(M·N log N)</b></summary>

Utility (Jia et al. 2019, eq. 5), with `K` fixed:

```text
nu(S) = (1/K) * sum_{k=1}^{min(K,|S|)} 1[ y_{alpha_k(S)} = y_test ]
```

Because the denominator is `K` unconditionally, marginal contributions telescope into a backward recurrence over the sorted neighbour list:

```text
s_{alpha_N} = 1[y_{alpha_N}=y_test] / N
s_{alpha_i} = s_{alpha_{i+1}}
            + (1[y_{alpha_i}=y_test] - 1[y_{alpha_{i+1}}=y_test]) * min(K,i) / (K*i)
```

Efficiency holds: `sum_i phi_i = nu(full) - nu(empty)`. The `N < K` branch uses the additive closed form `phi_i = 1[y_i=y_test]/K`. No binomial coefficients, so no overflow at `N = 10^6`. Cost: one sort `O(N log N)` plus one `cumsum` per query → `O(M·N log N)`.

</details>

<details>
<summary><b>RFC 6962 Merkle inclusion soundness</b></summary>

```text
leaf(row)  = SHA256(0x00 || row_sha256)
node(l, r) = SHA256(0x01 || l || r)
```

The tree splits at the largest power of two below the leaf count, matching RFC 6962 §2.1. A proof is the sibling path of length `ceil(log2 N)`; verification recomputes `root'` bottom-up and accepts iff `root' == root`. Forging a proof requires a SHA-256 second preimage. The `0x00`/`0x01` prefixes domain-separate leaves from internal nodes, preventing leaf-as-node confusion. The Rust root is bit-identical to Python `dshap.manifest.merkle_root`.

</details>

<details>
<summary><b>Hamilton apportionment with no dust lock</b></summary>

Raw values `phi_i >= 0` are scaled and floored to integer basis points:

```text
q_i = floor(phi_i * 10000 / sum(phi))
r_i = (phi_i * 10000) mod sum(phi)
```

Dust `10000 - sum(q_i)` is awarded one point at a time to the largest remainders (ties by index). Since `sum(q_i) <= 10000` and each `r_i < sum(phi)`, the loop terminates with `sum = 10000` exactly. No wei is locked; error per contributor is at most one basis point.

</details>

<details>
<summary><b>Threat model</b></summary>

| Adversary | Capability | Defence |
| :--- | :--- | :--- |
| Poisoner | Injects toxic rows | Merkle pins bytes; negative Shapley flags them |
| Forger | Fabricates inclusion proof | SHA-256 second-preimage hardness |
| Replayer | Reuses a valid claim | Nullifier spent once on-chain |
| Front-runner | Copies a pending claim | Payout bound to `recipient` |
| Tamperer | Rewrites a miner shard | Streaming root mismatch → zero weight |

</details>

---

## Verify it

```bash
cargo test --workspace                    # 42 Rust tests
cargo clippy -p dshap-core -- -D warnings # lint gate
python -m pytest                          # 189 Python tests
cd contracts && forge test --fuzz-runs 10000
```

## Documentation

- [`LITEPAPER.md`](LITEPAPER.md) — system design and economic model
- [`BENCHMARKS.md`](BENCHMARKS.md) — methodology, hardware, raw results
- [`docs/MATH.md`](docs/MATH.md) — proofs and complexity analysis
- [`docs/SECURITY.md`](docs/SECURITY.md) — adversarial review
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — component boundaries

## Roadmap

- [x] Rust core: RFC 6962 Merkle, exact KNN-Shapley, streaming ingest
- [x] PyO3 bindings (`dshap_python`) with bit-compatible roots
- [x] Solidity escrow + Foundry tests (incl. fuzz invariants)
- [x] Byte-windowed streaming: 64 MiB window, `O(log N)` state
- [x] Criterion suite + end-to-end benchmark (10 GiB → 33.6 s)
- [x] Noir ZK anonymous claims with Poseidon nullifiers
- [x] Bittensor validator scoring hook
- [ ] Deploy `DatasetRegistry` to Arbitrum Sepolia (no live address yet)
- [ ] Publish wheels to PyPI (`dshap-engine`, `dshap-python`)
- [ ] Grant applications: Arbitrum Stylus, Filecoin

## License

MIT. See [`LICENSE`](LICENSE).
