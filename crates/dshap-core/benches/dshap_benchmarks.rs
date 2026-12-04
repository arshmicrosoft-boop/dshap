//! Criterion benchmarks for dshap-core critical paths.
//!
//! Run: `cargo bench --bench dshap_benchmarks`
//! HTML reports: `target/criterion/report/index.html`

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use dshap_core::knn::knn_shapley;
use dshap_core::merkle::compute_merkle_root;
use dshap_core::provenance::stream_file_byte_bounded;
use std::hint::black_box as bb;

fn bench_merkle_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("merkle_tree_rfc6962");
    for &num_leaves in &[10_000usize, 100_000, 1_000_000] {
        let hashes: Vec<[u8; 32]> = (0..num_leaves)
            .map(|i| *blake3::hash(&i.to_le_bytes()).as_bytes())
            .collect();

        group.throughput(Throughput::Elements(num_leaves as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(num_leaves),
            &hashes,
            |b, leaves| {
                b.iter(|| compute_merkle_root(bb(leaves)).unwrap());
            },
        );
    }
    group.finish();
}

fn bench_knn_shapley_recurrence(c: &mut Criterion) {
    let mut group = c.benchmark_group("exact_knn_shapley");
    let n_train = 5_000;
    let n_val = 500;
    let dim = 64;
    let k = 10;

    let x_train: Vec<f64> = (0..n_train * dim).map(|i| (i % 97) as f64 * 0.01).collect();
    let y_train: Vec<i64> = (0..n_train).map(|i| (i % 5) as i64).collect();
    let x_val: Vec<f64> = (0..n_val * dim).map(|i| (i % 89) as f64 * 0.01).collect();
    let y_val: Vec<i64> = (0..n_val).map(|i| (i % 5) as i64).collect();

    group.throughput(Throughput::Elements((n_train * n_val) as u64));
    group.bench_function("5000x500_d64_k10", |b| {
        b.iter(|| {
            knn_shapley(
                bb(&x_train),
                bb(&y_train),
                n_train,
                dim,
                bb(&x_val),
                bb(&y_val),
                n_val,
                dim,
                k,
                None,
                None,
                0,
            )
            .unwrap()
        });
    });
    group.finish();
}

fn bench_windowed_streaming(c: &mut Criterion) {
    let mut group = c.benchmark_group("windowed_streaming");
    for &window_mb in &[1usize, 16, 64] {
        let window_bytes = window_mb * 1024 * 1024;
        // Create a temp file with 100k lines (~10 MB)
        let temp = tempfile::NamedTempFile::new().unwrap();
        let path = temp.path();
        {
            use std::io::Write;
            let mut f = std::fs::File::create(path).unwrap();
            for i in 0..100_000 {
                writeln!(f, "line-{i}: some synthetic data for benchmarking").unwrap();
            }
        }

        group.throughput(Throughput::Bytes(10_000_000));
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{}MB_window", window_mb)),
            &(path, window_bytes),
            |b, (path, window)| {
                b.iter(|| {
                    let mut count = 0usize;
                    stream_file_byte_bounded(path, Some(*window), |_idx, hashes| {
                        count += hashes.len();
                        Ok(())
                    })
                    .unwrap();
                    count
                });
            },
        );
    }
    group.finish();
}

criterion_group!(benches, bench_merkle_throughput, bench_knn_shapley_recurrence, bench_windowed_streaming);
criterion_main!(benches);
