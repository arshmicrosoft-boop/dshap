//! Provenance pipeline: streaming Merkle ingestion with checkpointed roots.
//!
//! This module turns raw dataset files into a resumable, checkpointed stream of
//! Merkle commitments. Each chunk is hashed, folded into a running Merkle tree,
//! and the root is checkpointed to disk so a killed process can resume without
//! re-hashing already-processed data.
//!
//! Two hash variants:
//! - `sha256` — for offline verification and the existing Python manifest module
//! - `keccak256` — for direct Solidity `MerkleProof.verify` compatibility

pub mod checkpoint;
pub mod stream;
pub mod bridge;
pub mod windowed_stream;

pub use checkpoint::{ProvenanceCheckpoint, CheckpointedRoot};
pub use stream::{StreamIngestor, IngestConfig, ChunkCommit};
pub use bridge::{EscrowPlan, PayoutEntryWithProof, build_escrow_plan, normalize_to_basis_points};
pub use windowed_stream::{
    stream_file_byte_bounded, stream_file_byte_bounded_sha256, stream_merkle_root,
    DEFAULT_WINDOW_BYTES,
};
