//! # dshap-core
//!
//! High-performance Data Shapley core engine written in Rust.
//!
//! Provides:
//! - Zero-copy dataset ingestion via `memmap2`
//! - RFC 6962-compatible Merkle trees with inclusion proofs (bit-compatible
//!   with the Python `dshap.manifest` module)
//! - Exact KNN-Shapley in `O(M * N log N)` per query batch
//! - BLAKE3 and SHA-256 cryptographic hashing
//! - `rayon` parallelism for multi-core throughput

pub mod error;
pub mod hash;
pub mod merkle;
pub mod knn;
pub mod ingest;
pub mod provenance;

pub use error::{DshapCoreError, Result};
pub use merkle::{MerkleTree, MerkleProof, MerkleAccumulator, merkle_root, verify_inclusion};
pub use knn::{knn_shapley, KNNShapleyResult, knn_ratio_vector};
pub use ingest::{stream_lines, DatasetChunk};
pub use provenance::{
    build_escrow_plan, StreamIngestor, IngestConfig, ChunkCommit, ProvenanceCheckpoint,
    CheckpointedRoot, EscrowPlan, PayoutEntryWithProof,
    stream_file_byte_bounded, stream_file_byte_bounded_sha256, stream_merkle_root,
    DEFAULT_WINDOW_BYTES,
};
