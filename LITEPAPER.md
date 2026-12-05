# dshap: Verifiable Data Provenance & Shapley Settlement for AI

**Cryptographic data lineage, provable valuation, and on-chain settlement for training datasets.**

> Data Shapley answers "what is this row worth?"; dshap answers "how do you prove it, how do you reproduce it, and how do you pay it out — on-chain."

---

## Abstract

Decentralized AI training networks (Bittensor subnets, Prime Intellect, Gensyn, Flock.io) reward GPU compute because matrix multiplication is deterministic and verifiable. Data contributors are not: they are either unpaid or rewarded naively by byte volume, which incentivizes spam, synthetic slop, and backdoor poisoning. Enterprises face the same crisis under the EU AI Act, which mandates cryptographic documentation of training-data lineage and copyright compliance.

dshap closes this gap with a three-layer platform:

1. **Rust Core Engine** — Zero-copy, byte-windowed streaming ingestion (`memmap2` + `rayon`), exact KNN-Shapley valuation in `O(M·N log N)` via backward recurrence, and RFC 6962 Merkle commitments with keccak256 dual-topology for EVM compatibility.
2. **On-Chain Registry & Escrow** — Solidity `DatasetRegistry` anchors dataset Merkle roots with challenge windows; `VerifiableDataEscrow` distributes rewards proportionally to Shapley basis points via Merkle inclusion proofs.
3. **PyO3 Python Bindings** - The compiled `dshap_python` extension drops the engine into PyTorch DataLoaders and HuggingFace pipelines with two lines of code. Build from source with `maturin build`; PyPI publication (`dshap-engine`, `dshap-python`) is on the roadmap.

---

## 1. The Problem: The Free-Rider & Poisoning Dilemma

In decentralized training, compute is verifiable but data is not. A miner can submit:

- **Synthetic slop**: LLM-generated text with zero information value
- **Duplicate rows**: The same example uploaded 1,000 times to inflate byte-volume rewards
- **Poisoned rows**: Subtly corrupted labels that implant backdoors into the final model

Byte-volume reward schemes pay all three equally. Shapley values pay them correctly: synthetic slop and duplicates get near-zero marginal utility; poisoned rows get negative value.

The catch: exact Shapley computation is `O(2^N)` — intractable beyond ~30 rows. Previous systems either use unverified heuristics or trust a central arbiter. dshap provides **sub-quadratic, cryptographically verifiable valuation**.

---

## 2. The Breakthrough: Sub-Quadratic Verifiable Valuation

### 2.1 Exact KNN-Shapley in O(M·N log N)

For KNN utility (Jia et al., 2019), the value of coalition `S` for query `q` is:

$$
\nu(S) = \frac{1}{K} \sum_{k=1}^{\min(K,|S|)} \mathbf{1}\!\left[\, y_{\alpha_k(S,q)} = y_q \,\right]
$$

where `α_k(S,q)` is the k-th nearest training point to `q` among `S`.

**Key insight**: The denominator is `K` unconditionally — not `min(K,|S|)`. This makes marginal contributions telescope into a backward recurrence:

$$
\begin{aligned}
s_{\alpha_N} &= \frac{\mathbf{1}[y_{\alpha_N} = y_{\text{test}}]}{N} \\
s_{\alpha_i} &= s_{\alpha_{i+1}} + \bigl(\mathbf{1}[y_{\alpha_i}=y_{\text{test}}] - \mathbf{1}[y_{\alpha_{i+1}}=y_{\text{test}}]\bigr)\,\frac{\min(K,i)}{K\,i} \\
\phi_{\alpha_i} &= s_{\alpha_i}
\end{aligned}
$$

No binomial coefficients appear, so overflow at `N = 10^6` is structurally impossible. The recurrence is evaluated as one reverse cumulative sum per query batch — `O(M·N log N)` time, `O(N·B)` memory for batch `B`.

**Boundary**: When `N < K`, the utility is additive and the closed form `φ_i = (1/K)·1[y_i = y_test]` applies exactly.

### 2.2 Zero-Copy Ingestion at Scale

A 50 GB JSONL file with 250M lines would allocate ~4 GB of heap just to store line fat pointers if collected upfront. dshap uses **byte-windowed zero-copy streaming**:

- Memory-map the file (`memmap2`)
- Process in 64 MB windows aligned to the last newline
- Hash lines in parallel (`rayon` + BLAKE3 SIMD)
- Heap stays strictly bounded at < 50 MB regardless of file size

### 2.3 Checkpointed Resumability

After every chunk, the Merkle root is appended to an append-only binary checkpoint log. A killed process at gigabyte 49 of 50 resumes from the last committed root without re-hashing.

---

## 3. The Settlement Layer: Cryptographic Lineage to Atomic Escrow

### 3.1 Dual Merkle Tree Topology

| Context | Hash | Leaf Format | Node Format | Purpose |
|---------|------|-------------|-------------|---------|
| Off-chain manifest | SHA-256 | `SHA256(0x00 \| row_hash)` | `SHA256(0x01 \| l \| r)` | RFC 6962, bit-compatible with Python `dshap.manifest` |
| On-chain settlement | keccak256 | `keccak256(abi.encode(contributor, datasetId, shapleyBps))` | `keccak256(0x01 \| l \| r)` | Direct `MerkleProof.verify` gas efficiency on EVM |

The Rust engine computes both topologies. The keccak256 tree is committed on-chain; the SHA-256 tree is the offline audit trail.

### 3.2 DatasetRegistry

Multi-dataset registry mapping `datasetId → {merkleRoot, owner, updatedAt, challenged}`:

- `registerDataset(datasetId, merkleRoot, owner)` — owner-only registration
- `updateRoot(datasetId, newRoot, challengeWindow)` — root submission with challenge window
- `challengeRoot(datasetId)` — anyone can open a dispute during the window
- `verifyProof(datasetId, proof, leaf)` — on-chain Merkle verification
- `resolveChallenge(datasetId, upheld)` — governance resolves disputes

### 3.3 VerifiableDataEscrow

Proportional payout contract:

$$
\text{payout} = \text{totalPool} \times \frac{\text{shapleyBps}}{\text{totalShapleyBps}}
$$

Where `totalShapleyBps = 10,000` (guaranteed by the Largest Remainder Method). Contributors call:

```
claim(proof, contributor, datasetId, shapleyBps)
```

The contract verifies the Merkle proof against the committed root, marks the contributor as claimed, and transfers their proportional reward.

### 3.4 Largest Remainder Method (Hamilton Apportionment)

Floating-point Shapley values cannot be sent on-chain. dshap normalizes them to exact integer basis points summing to 10,000:

$$
\begin{aligned}
\text{raw}_i &= \frac{\phi'_i}{\sum_j \phi'_j} \times 10{,}000 \\
\text{bps}_i &= \left\lfloor \text{raw}_i \right\rfloor \\
\text{dust} &= 10{,}000 - \sum_i \text{bps}_i
\end{aligned}
$$

Dust is distributed one point at a time to the largest fractional remainders, ties broken by contributor ID. This eliminates Solidity dust-lock and rounding-revert bugs that plague on-chain revenue splitters.

---

## 4. Python Integration

```python
import dshap_python as dshap

# 1. Stream a 50 GB dataset with bounded memory
root, count = dshap.streaming_ingest("data.jsonl", records_per_chunk=10_000, solidity_compatible=True)

# 2. Build escrow plan from dshap-engine output
plan = dshap.build_escrow_plan_py(
    "values.json", "manifest.json",
    dataset_id="dataset-1",
    token="0x...",
    total_pool=1_000_000_000_000_000_000,  # 1e18 wei
)

# 3. Verify a Merkle proof off-chain
valid = dshap.verify_merkle_proof(entry["leaf_hash"], proof, plan["merkle_root"])
```

---

## 5. Benchmarks

| Operation | Throughput | Memory |
|-----------|------------|--------|
| Merkle tree (RFC 6962) | ~1M leaves/sec | O(N) |
| Exact KNN-Shapley (5k × 500 × 64d) | ~200 ms | O(N·B) |
| Windowed streaming (BLAKE3) | ~2 GiB/sec | < 50 MB |

Run `cargo bench --bench dshap_benchmarks` for live numbers on your hardware. Criterion HTML reports at `target/criterion/report/index.html`.

---

## 6. Roadmap

| Phase | Deliverable | Status |
|-------|-------------|--------|
| 1 | Rust core: Merkle, KNN-Shapley, hashing | ✅ Done |
| 2 | PyO3 bindings: `dshap_python` extension | ✅ Done (source build; PyPI pending) |
| 3 | Solidity escrow + registry | ✅ Done |
| 4 | Byte-windowed streaming (OOM fix) | ✅ Done |
| 5 | criterion benchmarks | ✅ Done |
| 6 | Arbitrum Sepolia deployment | 📋 Scripts ready |
| 7 | Zero-knowledge claim privacy | 📋 Planned |
| 8 | Bittensor subnet integration | 📋 Planned |

---

## 7. Adoption Targets

- **Bittensor subnets**: Eliminate synthetic/poisoned miner data with pre-training verification
- **Decentralized compute** (Prime Intellect, Gensyn, Flock.io): Pre-flight data verification before GPU training
- **Enterprise AI (EU AI Act)**: Cryptographic audit logs for training-data lineage and copyright compliance
- **AI data marketplaces**: Provable attribution and automated escrow payouts

---

## License

MIT. See `LICENSE`.

---

*Built by a 14-year-old engineer. The age is not the argument. The argument is the test suite, the determinism contract, and the fact that every approximation to a well-defined game is checked against brute force.*
