# dshap (Rust core, Python bindings)

High-performance Data Shapley engine: exact KNN-Shapley valuation, streaming
RFC 6962 Merkle commitments, and zero-copy byte-windowed ingestion, exposed to
Python through PyO3.

The `dshap_python` extension is a build artifact of this crate. The Python
package (`dshap-engine`, module `dshap`) lives at the repository root and is
installed separately.

## Build

```bash
maturin build --release --manifest-path crates/dshap-python/Cargo.toml --out dist
pip install dist/*.whl
```

## Links

- Repository and documentation: <https://github.com/arshmicrosoft-boop/dshap>
- Benchmark methodology: [`BENCHMARKS.md`](../../BENCHMARKS.md)
