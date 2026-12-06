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

## Guided setup

One command checks your machine, installs exactly what the lockfile pins, builds the extension, and proves it works:

```bash
python setup.py                  # checks prerequisites, builds, smoke-tests
python setup.py --check-only     # report only, changes nothing
python setup.py --yes            # non-interactive (CI, fresh clones)
python setup.py --skip-contracts # skip the Foundry/Noir section
```

What it does, in order:

- **Checks prerequisites** — Python ≥ 3.11, `cargo`/`rustc`, `uv` (falls back to plain pip + `.venv`), `git`; warns (not fails) on missing optional `forge` (contracts) and `nargo` (ZK circuit).
- **Syncs dependencies** — `uv sync --frozen --extra api`, byte-identical to CI.
- **Builds the extension** — `maturin build --release` → wheel installed into the environment.
- **Smoke-tests it** — imports `dshap_python` and computes a real `stream_merkle_root_py` root; exits non-zero if anything is broken.
- **Contracts** — if `forge` is on PATH, installs OpenZeppelin into `contracts/lib/` and runs `forge build`.

`setup.py` is a bootstrapper, not the package build backend — wheels are built by hatchling + maturin (see `pyproject.toml`). Manual equivalent: `uv sync --frozen --extra api && uv pip install maturin && uv run maturin build --release --manifest-path crates/dshap-python/Cargo.toml --out dist && uv pip install dist/*.whl`.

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

Utility (Jia et al. 2019, eq. 5), with $K$ fixed:

```math
\nu(S) = \frac{1}{K} \sum_{k=1}^{\min(K,|S|)} \mathbf{1}\!\left[\, y_{\alpha_k(S)} = y_{\mathrm{test}} \,\right]
```

Because the denominator is $K$ unconditionally, marginal contributions telescope into a backward recurrence over the sorted neighbour list:

```math
\begin{aligned}
s_{\alpha_N} &= \frac{\mathbf{1}[y_{\alpha_N}=y_{\mathrm{test}}]}{N} \\
s_{\alpha_i} &= s_{\alpha_{i+1}} + \bigl(\mathbf{1}[y_{\alpha_i}=y_{\mathrm{test}}] - \mathbf{1}[y_{\alpha_{i+1}}=y_{\mathrm{test}}]\bigr)\,\frac{\min(K,i)}{K\,i}
\end{aligned}
```

Efficiency holds: $\sum_i \phi_i = \nu(\text{full}) - \nu(\emptyset)$. The $N \lt K$ branch uses the additive closed form $\phi_i = \mathbf{1}[y_i=y_{\mathrm{test}}]/K$. No binomial coefficients, so no overflow at $N = 10^6$. Cost: one sort $O(N \log N)$ plus one cumulative sum per query $\to O(M \cdot N \log N)$.

</details>

<details>
<summary><b>RFC 6962 Merkle inclusion soundness</b></summary>

$$
\begin{aligned}
\mathrm{leaf}(\text{row}) &= \mathrm{SHA256}\!\left(0x00 \,\|\, \text{row\_sha256}\right) \\
\mathrm{node}(l, r) &= \mathrm{SHA256}\!\left(0x01 \,\|\, l \,\|\, r\right)
\end{aligned}
$$

The tree splits at the largest power of two below the leaf count, matching RFC 6962 §2.1. A proof is the sibling path of length $\lceil \log_2 N \rceil$; verification recomputes $\text{root}'$ bottom-up and accepts iff $\text{root}' = \text{root}$. Forging a proof requires a SHA-256 second preimage. The `0x00`/`0x01` prefixes domain-separate leaves from internal nodes, preventing leaf-as-node confusion. The Rust root is bit-identical to Python `dshap.manifest.merkle_root`.

</details>

<details>
<summary><b>Hamilton apportionment with no dust lock</b></summary>

Raw values $\phi_i \ge 0$ are scaled and floored to integer basis points:

$$
\begin{aligned}
q_i &= \left\lfloor \frac{\phi_i \cdot 10000}{\sum_j \phi_j} \right\rfloor \\
r_i &= (\phi_i \cdot 10000) \bmod \sum_j \phi_j
\end{aligned}
$$

Dust $10000 - \sum_i q_i$ is awarded one point at a time to the largest remainders (ties by index). Since $\sum_i q_i \le 10000$ and each $r_i < \sum_j \phi_j$, the loop terminates with a total of exactly $10000$. No wei is locked; error per contributor is at most one basis point.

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
python setup.py --check-only              # environment sanity check
cargo test --workspace                    # 42 Rust tests
cargo clippy -p dshap-core -- -D warnings # lint gate
python -m pytest                          # 189 Python tests
cd contracts
forge install OpenZeppelin/openzeppelin-contracts@v5.0.0 --no-git
forge test --fuzz-runs 10000              # 15 Foundry tests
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
- [x] Deploy script validated end-to-end on local Anvil (chain 31337)
- [x] Byte-windowed streaming: 64 MiB window, `O(log N)` state
- [x] Criterion suite + end-to-end benchmark (10 GiB → 33.6 s)
- [x] Noir ZK circuit compiles + witness test passes (
argo test); proving/verifier deployment not wired
- [x] Bittensor validator scoring hook
- [ ] Deploy `DatasetRegistry` to Arbitrum Sepolia (no live address yet)
- [ ] Publish wheels to PyPI (`dshap-engine`, `dshap-python`)
- [ ] Grant applications: Arbitrum Stylus, Filecoin

## License

MIT. See [`LICENSE`](LICENSE).
