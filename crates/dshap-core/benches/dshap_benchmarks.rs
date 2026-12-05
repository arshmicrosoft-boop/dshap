//! Criterion benchmarks for dshap-core critical paths.
//!
//! Run: `cargo bench --bench dshap_benchmarks`
//! HTML reports: `target/criterion/report/index.html`
//!
//! Notes:
//! - `tempfile` is avoided on Windows because the OS temp directory can be
//!   permission-restricted; benchmark files are created in the crate cwd and
//!   removed afterwards.
//! - `stream_merkle_root` is the end-to-end provenance path: mmap -> bounded
//!   windows -> rayon SHA-256 -> O(log N) RFC 6962 accumulator.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use dshap_core::hash::blake3_hex;
use dshap_core::knn::knn_shapley;
use dshap_core::merkle::merkle_root;
use dshap_core::provenance::{stream_file_byte_bounded, stream_merkle_root};
use std::hint::black_box as bb;
use std::io::Write;
use std::path::PathBuf;

fn make_jsonl(name: &str, lines: usize) -> (PathBuf, u64) {
    let path = std::env::current_dir()
        .unwrap()
        .join(format!("tmp_bench_{name}_{}.jsonl", std::process::id()));
    let mut file = std::fs::File::create(&path).unwrap();
    let mut bytes = 0u64;
    for i in 0..lines {
        let line = format!(
            "{{\"id\": {i}, \"text\": \"synthetic provenance benchmark row\", \"label\": {}}}\n",
            i % 5
        );
        file.write_all(line.as_bytes()).unwrap();
        bytes += line.len() as u64;
    }
    file.flush().unwrap();
    (path, bytes)
}

fn bench_merkle_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("merkle_tree_rfc6962");
    for &num_leaves in &[10_000usize, 100_000, 1_000_000] {
        // `merkle_root` takes hex row hashes and applies the 0x00 leaf prefix.
        let hashes: Vec<String> = (0..num_leaves)
            .map(|i| blake3_hex(&i.to_le_bytes()))
            .collect();

        group.throughput(Throughput::Elements(num_leaves as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(num_leaves),
            &hashes,
            |b, leaves| {
                b.iter(|| merkle_root(bb(leaves)).unwrap());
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
    let mut group = c.benchmark_group("windowed_streaming_sha256");
    let (path, bytes) = make_jsonl("windowed", 500_000);

    for &window_mb in &[1usize, 16, 64] {
        let window_bytes = window_mb * 1024 * 1024;
        group.throughput(Throughput::Bytes(bytes));
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{window_mb}MB_window")),
            &(path.clone(), window_bytes),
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
    let _ = std::fs::remove_file(&path);
    group.finish();
}

fn bench_stream_merkle_root(c: &mut Criterion) {
    let mut group = c.benchmark_group("stream_merkle_root_end_to_end");
    let (path, bytes) = make_jsonl("root", 500_000);

    group.throughput(Throughput::Bytes(bytes));
    group.bench_function("500k_rows_64MB_window", |b| {
        b.iter(|| stream_merkle_root(&path, Some(64 * 1024 * 1024)).unwrap());
    });

    let _ = std::fs::remove_file(&path);
    group.finish();
}

criterion_group!(
    benches,
    bench_merkle_throughput,
    bench_knn_shapley_recurrence,
    bench_windowed_streaming,
    bench_stream_merkle_root
);
criterion_main!(benches);
