# Benchmarks

Production-condition benchmarks run on real Hugging Face datasets through the
dshap Rust engine (`dshap_python`), exported into the standard dshap benchmark
manifest format (`row_id`, `content_hash`, `embedding`, `label`, `timestamp`).

## Hardware and toolchain

| Component | Value |
|---|---|
| CPU | 12th Gen Intel Core i5-1235U (12 logical CPUs, 15 W laptop part) |
| RAM | 7.73 GiB |
| OS | Windows 11, x86-64 |
| Python | 3.12.10 |
| Rust | release profile (`opt-level=3`, `lto=true`, `codegen-units=1`) |
| Window | 64 MiB, newline-aligned |

## What is measured

Each HF benchmark tier runs the complete pipeline:

1. Load a Hugging Face dataset split via the `datasets` library.
2. Export to `data.jsonl` (standard manifest records) + `vectors.npy` / `labels.txt`.
3. Stream `data.jsonl` through the Rust RFC 6962 Merkle engine (`streaming_ingest`).
4. Run exact KNN-Shapley valuation (`knn_shapley`, recurrence branch).
5. Optionally append near-duplicate clones and verify first-seen Sybil dedup
   zeros clones while preserving `Σ φ = ν_full`.

## Hugging Face results (verified on real data)

| Tier | Dataset | Rows | Classes | Tier type | ν_full | φ_sum | Ingest MiB/s | Valuation s | Peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| Sanity | stanfordnlp/imdb | 5,000 | 2 (binary) | Semantic | 1.0000 | 1.0000 | 93.4 | 0.42 | 156 |
| Sanity | fancyzhx/ag_news | 120,000 | 4 | Semantic | 0.6959 | 0.6959 | 148.0 | 24.5 | 1,428 |
| Throughput | HuggingFaceFW/fineweb | 200,000 | 1,000 pseudo | Systems | 0.0012* | 0.0012 | 87.1 | 46.0 | 1,423 |

\* fineweb is unlabeled raw web text; pseudo-labels (`pseudo-<hash % 1000>`) are
derived so the pipeline can run. ν_full is not a semantic quality signal here —
fineweb is tiered as **systems** (streaming throughput + bounded memory), not
semantic valuation. See "Tier framing" below.

*Benchmarked on a 12-core CPU (Intel64 Family 6 Model 154 Stepping 4,
GenuineIntel), Rust release profile, NumPy 2.x with OpenBLAS. Your absolute
numbers will vary by hardware — reproduce on your machine via
`python scripts/bench_vs_python.py`.*

### Sanity tier — correctness bounds

Both semantic datasets preserve the Efficiency Axiom exactly (`Σ φ == ν_full`):

- **IMDB** (binary): `ν_full = 1.0000`, `φ_sum = 1.0000` — KNN-Shapley recovers
  full coalition utility on separable binary text.
- **ag_news** (4-class): `ν_full = 0.6959`, `φ_sum = 0.6959` — well above the
  random-guess baseline of 0.2500, confirming real semantic geometry rather than
  coin-flip hash embeddings.

### First-seen Sybil dedup (IMDB sanity tier)

Appending exact-copy clones of the first 3 rows after the originals:

| Check | Result |
|---|---|
| Clones all zero | `True` (max \|φ\| = 0.00e+00) |
| Efficiency preserved | `True` (`Σ φ = ν_full = 1.0`) |
| Sources positive | `True` (min φ = 0.0020) |

Cloning yields zero net payout gain — copycats cannot farm the reward.

## Tier framing

| Tier | Datasets | Purpose |
|---|---|---|
| **Semantic** | imdb, ag_news | Measures both speed **and** semantic data quality. ν_full > random proves real word-level geometry. |
| **Systems** | fineweb (unlabeled) | Measures streaming throughput, bounded RAM (≤ ~1.43 GiB), and O(N log N) scaling at 200k rows / ~3 GB. Not a semantic quality test — pseudo-labels only. |

This distinction matters: publishing fineweb's ν_full (= 0.0012) as a "quality"
number would be wrong — it reflects random pseudo-labels on unlabeled text, not
the engine's capability.

## Scaling

Validation set size `M` is held fixed at 1,000 (not a fraction of `N`), so
valuation scales as O(N log N), not O(N² log N):

| N rows | M validation | Valuation s | Peak MiB |
|---|---|---|---|
| 5,000 | 1,000 | 0.42 | 156 |
| 120,000 | 1,000 | 24.5 | 1,428 |
| 200,000 | 1,000 | 46.0 | 1,423 |

Peak RAM stays flat (~1.43 GiB) from 120k to 200k rows — bounded by query batch
size, not dataset size.

## Reproduce

```bash
# Build the PyO3 extension (maturin, or the manual DLL rename on Windows)
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
maturin develop --manifest-path crates/dshap-python/Cargo.toml --release
pip install datasets scikit-learn

# Sanity tier: IMDB binary classification + first-seen dedup
python benchmarks/bench_hf.py --dataset stanfordnlp/imdb --split train \
    --max-rows 5000 --embed-model hashing --k 5 --run-dedup --validation-size 1000

# Throughput tier: ag_news multi-class
python benchmarks/bench_hf.py --dataset fancyzhx/ag_news --split train \
    --max-rows 200000 --embed-model hashing --k 10 --validation-size 1000 --precision float32

# Systems tier: fineweb unlabeled streamed subset
python benchmarks/bench_hf.py --dataset HuggingFaceFW/fineweb --split train \
    --max-rows 200000 --embed-model hashing --streaming --validation-size 1000 --precision float32
```

Outputs are written to `benchmarks/hf_runs/<dataset>/<timestamp>/summary.json`.

## Previous benchmarks

The original synthetic Merkle ingestion and KNN-Shapley microbenchmarks remain
in `scripts/bench_e2e.py`, `scripts/bench_vs_python.py`, and
`benchmarks/bench_knn.py`. The HF benchmarks in `benchmarks/bench_hf.py` are
the production-condition complement — real data, real scale, verified end-to-end.
