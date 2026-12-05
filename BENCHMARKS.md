# Benchmarks

One number, reproducible: **10 GiB of JSONL → one RFC 6962 Merkle root in
33.6 s** on a 12th-gen Intel i5-1235U laptop (304.6 MiB/s sustained). The
streaming path holds one 64 MiB window plus `O(log N)` subtree hashes, so the
working set does not grow with file size.

> Measured with `python scripts/bench_e2e.py --sustained-gib 10`. Raw JSON:
> [`benchmarks/results/e2e_ingest.json`](benchmarks/results/e2e_ingest.json).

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

`stream_merkle_root` executes the complete provenance primitive:

1. `memmap2` maps the file (zero-copy).
2. The file is split into newline-aligned 64 MiB windows.
3. `rayon` computes SHA-256 for every non-empty line in parallel.
4. Each row hash is expanded to `SHA256(0x00 || row_hash)` in parallel.
5. A serial `O(log N)` carry folds leaves into the RFC 6962 root:
   `SHA256(0x01 || left || right)`, splitting at the largest power of two below
   the leaf count.

The returned root is bit-identical to the pure-Python
`dshap.manifest.merkle_root` over the same line hashes. The benchmark asserts
this on every run (2,000,000 rows: match).

## Scaling (median of 5 runs)

| Rows | File size | Median time | Throughput | Rows/s |
|---:|---:|---:|---:|---:|
| 2,000,000 | 224.0 MiB | 0.555 s | 403.3 MiB/s | 3,600,409 |
| 4,000,000 | 449.1 MiB | 1.121 s | 400.6 MiB/s | 3,568,343 |
| 8,000,000 | 899.2 MiB | 2.435 s | 369.2 MiB/s | 3,285,114 |

Throughput is flat from 224 MiB to 899 MiB, as expected for a streaming
algorithm whose memory is independent of input size.

## Sustained 10 GiB (measured, not extrapolated)

The sustained test pushes **10.54 GiB** through the same code path in 12 passes
over the 899 MiB file. This holds the CPU at load long enough to reach thermal
steady state, which a two-second file measurement cannot show.

| Workload | Wall time | Throughput | Normalised 10 GiB |
|---|---:|---:|---:|
| 10.54 GiB JSONL → RFC 6962 root | 35.43 s | **304.6 MiB/s** | **33.6 s** |

The single-file projection from the 899 MiB median is 27.7 s at 369.2 MiB/s.
The sustained number is the conservative one; use it.

## Rust vs pure Python

Median of 3 runs each, same machine. The Python baseline is the reference
implementation (SciPy-free NumPy loop for KNN, `hashlib` line loop for
ingestion). It is not optimised for the benchmark.

| Workload | Pure Python | `dshap-core` (Rust) | Speedup |
|---|---:|---:|---:|
| 1M rows, windowed SHA-256 hash only (92.5 MB) | 1.04 s (88.9 MB/s) | **0.122 s (756.5 MB/s)** | **8.5x** |
| Exact KNN-Shapley, 4,000 train × 400 query × 64d, `k=10` | 3.18 s | **0.225 s** | **14.1x** |

The end-to-end root path (304.6 MiB/s) is slower than hash-only (756.5 MB/s)
because it performs roughly `2N` SHA-256 calls per row set: one row hash, one
leaf-prefix hash, and the internal tree nodes. That is the cost of a
manifest-compatible commitment, not overhead.

KNN-Shapley has the largest run-to-run spread because the baseline is
memory-bound and the laptop thermally throttles. Observed speedups on this
machine range from **14x to 24x**; the committed number is the median, not the
best run.

## Memory bound

| Component | Bound |
|---|---|
| Mapped file | virtual address space, not resident heap |
| Window buffers | ≤ 64 MiB (configurable) |
| Merkle accumulator | `O(log N)` hashes (≈ 1 KiB at `N = 10^9`) |
| Per-window leaf batch | one `[u8; 32]` per line in the window |
| Python baseline | `O(N)` row hashes, plus the recursive tree |

## Reproduce

```bash
# Build the PyO3 extension (maturin, or the manual DLL rename on Windows)
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
maturin develop --manifest-path crates/dshap-python/Cargo.toml --release

# End-to-end scaling + sustained 10 GiB
python scripts/bench_e2e.py --rows 2000000,4000000,8000000 \
  --repeats 5 --sustained-gib 10

# Rust vs Python microbenchmarks
python scripts/bench_vs_python.py

# Criterion HTML report (per-leaf-count Merkle, KNN, windowed, end-to-end)
cargo bench --bench dshap_benchmarks
# → target/criterion/report/index.html
```

## Caveats

- The sustained test re-reads a warm file. Cold-cache throughput is lower; the
  point of the claim is the compute path, not disk bandwidth.
- The machine is a 15 W laptop, not a server. A desktop or Graviton class core
  will be faster; the scaling shape, not the absolute number, is the portable
  result.
- The 64 MiB window is the default. Smaller windows reduce resident memory and
  slightly reduce throughput; `bench_windowed_streaming` covers 1/16/64 MiB.
- The root is SHA-256 for manifest and on-chain compatibility. The BLAKE3
  content-addressing path is faster but is a separate commitment; do not mix
  the two roots.
