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
pub mod ingest;
pub mod knn;
pub mod merkle;
pub mod provenance;
pub mod types;
pub mod zk;

pub use error::{DshapCoreError, Result};
pub use ingest::{DatasetChunk, stream_lines};
pub use knn::{
    KNNShapleyResult, UtilityKernel, knn_ratio_vector, knn_shapley, knn_shapley_with_utility,
};
pub use merkle::{MerkleAccumulator, MerkleProof, MerkleTree, merkle_root, verify_inclusion};
pub use provenance::{
    CheckpointedRoot, ChunkCommit, DEFAULT_WINDOW_BYTES, EscrowPlan, IngestConfig,
    PayoutEntryWithProof, ProvenanceCheckpoint, StreamIngestor, build_escrow_plan,
    stream_file_byte_bounded, stream_file_byte_bounded_sha256, stream_merkle_root,
};
pub use types::{Blake3ContentHash, OzKeccak256Root, PoseidonBn254Root, Rfc6962Sha256Root};
