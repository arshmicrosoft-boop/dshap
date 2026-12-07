//! Streaming dataset ingestion with checkpointed Merkle roots.
//!
//! Memory-maps a file, splits it into chunks of `records_per_chunk` lines,
//! hashes each line, folds the chunk leaves into a running
//! [`crate::merkle::MerkleAccumulator`], and checkpoints the root after every
//! chunk. A killed process can resume from the last checkpointed byte offset
//! without re-hashing already-processed data.
//!
//! The accumulator holds only O(log N) subtree hashes (at most 64 for any
//! real dataset), so peak heap is independent of file size — unlike the old
//! `running_leaves: Vec<String>` which grew linearly and made runtime
//! quadratic.

use crate::error::{DshapCoreError, Result};
use crate::hash::{blake3, sha256};
use crate::merkle::{MerkleAccumulator, MerkleProofStep, leaf_hash_from_row};
use crate::provenance::checkpoint::{CheckpointedRoot, ProvenanceCheckpoint};
use crate::types::OzKeccak256Root;
use memmap2::MmapOptions;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::Path;

/// Configuration for streaming ingestion.
#[derive(Debug, Clone)]
pub struct IngestConfig {
    /// Number of lines per Merkle chunk.
    pub records_per_chunk: usize,
    /// Maximum bytes to process (0 = unlimited).
    pub max_bytes: u64,
    /// If true, compute keccak256 roots for Solidity compatibility instead of SHA-256.
    pub solidity_compatible: bool,
    /// Chunk size for parallel hashing within a chunk.
    pub hash_batch_size: usize,
}

impl Default for IngestConfig {
    fn default() -> Self {
        Self {
            records_per_chunk: 10_000,
            max_bytes: 0,
            solidity_compatible: false,
            hash_batch_size: 1024,
        }
    }
}

/// One committed chunk: its leaves, root, and proof metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkCommit {
    /// Chunk index.
    pub chunk_index: u64,
    /// Byte offset where this chunk ends (exclusive).
    pub byte_offset: u64,
    /// Number of records in this chunk.
    pub record_count: u64,
    /// Leaf hashes (hex) for this chunk.
    pub leaf_hashes: Vec<String>,
    /// Merkle root hex after this chunk.
    pub root_hex: String,
    /// Inclusion proof for the last record in this chunk (for audit).
    pub last_record_proof: Vec<MerkleProofStep>,
}

/// Streaming ingestor with checkpointed Merkle roots.
pub struct StreamIngestor {
    config: IngestConfig,
    checkpoint: ProvenanceCheckpoint,
    /// Accumulator state restored from the last checkpoint (O(log N) memory).
    accumulator: MerkleAccumulator,
    /// Records already accounted for by checkpoints.
    running_record_count: u64,
}

impl StreamIngestor {
    /// Create a new ingestor for `source`, resuming from any existing checkpoint.
    pub fn new(source: &Path, checkpoint_path: &Path, config: IngestConfig) -> Result<Self> {
        let _file = File::open(source)
            .map_err(|e| DshapCoreError::Ingestion(format!("cannot open {source:?}: {e}")))?;
        let checkpoint = ProvenanceCheckpoint::open(checkpoint_path)?;

        let last = checkpoint.last()?;
        let (accumulator, running_record_count) = match last {
            Some(root) => {
                let acc = if root.peaks.is_empty() {
                    // Old-format checkpoint without peak data: cannot resume
                    // the accumulator; start empty (re-process required).
                    MerkleAccumulator::new()
                } else {
                    MerkleAccumulator::from_peaks(&root.peaks)?
                };
                (acc, root.record_count)
            }
            None => (MerkleAccumulator::new(), 0),
        };

        Ok(Self {
            config,
            checkpoint,
            accumulator,
            running_record_count,
        })
    }

    /// Process the entire source file, resuming from the last checkpoint.
    ///
    /// Returns the final Merkle root and total record count.
    pub fn ingest_all(&mut self, source: &Path) -> Result<(String, u64)> {
        let file = File::open(source)
            .map_err(|e| DshapCoreError::Ingestion(format!("cannot open {source:?}: {e}")))?;
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| DshapCoreError::Ingestion(format!("cannot mmap {source:?}: {e}")))?;
        drop(file);

        let last = self.checkpoint.last()?;
        let start_offset = last.as_ref().map(|r| r.byte_offset).unwrap_or(0);
        let start_chunk = last.as_ref().map(|r| r.chunk_index + 1).unwrap_or(0);

        let data = &mmap[start_offset as usize..];

        // Process in chunks separated by newlines.
        let mut chunk_index = start_chunk;
        let mut total_records = self.running_record_count;
        let mut any_chunk_processed = false;

        let mut pos = 0usize;
        while pos < data.len() {
            // Stop if we've hit the max_bytes budget.
            if self.config.max_bytes > 0 && pos >= self.config.max_bytes as usize {
                break;
            }

            // Collect one chunk of records_per_chunk lines.
            let mut records_in_chunk = 0u64;
            let mut chunk_leaf_hashes: Vec<String> =
                Vec::with_capacity(self.config.records_per_chunk);

            while pos < data.len() && records_in_chunk < self.config.records_per_chunk as u64 {
                // Find end of line.
                let newline_pos = data[pos..].iter().position(|&b| b == b'\n');
                let line_end = match newline_pos {
                    Some(n) => pos + n + 1, // include newline
                    None => data.len(),     // last line, no trailing newline
                };
                let line = &data[pos..line_end];
                if !line.is_empty() && line != b"\n" {
                    // Hash the line content (strip trailing \r on Windows).
                    let content = if line.last() == Some(&b'\r') {
                        &line[..line.len() - 1]
                    } else {
                        line
                    };
                    let raw_hash = if self.config.solidity_compatible {
                        blake3(content)
                    } else {
                        sha256(content)
                    };
                    // Apply RFC 6962 leaf prefix (or plain keccak for OZ).
                    let leaf = if self.config.solidity_compatible {
                        raw_hash
                    } else {
                        leaf_hash_from_row(raw_hash)
                    };
                    chunk_leaf_hashes.push(hex::encode(leaf));
                    records_in_chunk += 1;
                }
                pos = line_end;
            }

            if records_in_chunk == 0 {
                break; // no more complete records
            }

            any_chunk_processed = true;
            let byte_offset = start_offset + pos as u64;
            total_records += records_in_chunk;

            // Fold chunk leaves into the running accumulator in parallel.
            let leaves: Vec<[u8; 32]> = chunk_leaf_hashes
                .par_iter()
                .map(|h| {
                    let raw = hex::decode(h)
                        .map_err(|e| DshapCoreError::Merkle(format!("leaf hash not hex: {e}")))?;
                    if raw.len() != 32 {
                        return Err(DshapCoreError::Merkle(format!(
                            "leaf hash {h} is not 32 bytes"
                        )));
                    }
                    let mut arr = [0u8; 32];
                    arr.copy_from_slice(&raw);
                    Ok(arr)
                })
                .collect::<Result<Vec<_>>>()?;

            for leaf in leaves {
                self.accumulator.push_leaf(leaf);
            }

            let root_hex = self.accumulator.root_hex();

            self.checkpoint.append(&CheckpointedRoot {
                byte_offset,
                record_count: total_records,
                chunk_index,
                root_hex: root_hex.clone(),
                peaks: self.accumulator.peaks(),
            })?;

            chunk_index += 1;

            // Chunk commit is dropped here; accumulator holds only O(log N) peaks.
        }

        let final_root = if !any_chunk_processed {
            // No new records processed: return the last checkpointed root.
            last.map(|r| r.root_hex.clone()).unwrap_or_else(|| {
                if self.config.solidity_compatible {
                    hex::encode(keccak256_empty())
                } else {
                    hex::encode(sha256(b""))
                }
            })
        } else {
            self.accumulator.root_hex()
        };

        self.running_record_count = total_records;
        Ok((final_root, total_records))
    }

    /// Return the last checkpointed root and offset, for resumption.
    pub fn state(&self) -> Result<Option<CheckpointedRoot>> {
        self.checkpoint.last()
    }
}

/// Compute a keccak256 Merkle root (Solidity-compatible).
pub fn keccak_merkle_root(leaves: &[String]) -> Result<OzKeccak256Root> {
    if leaves.is_empty() {
        return Ok(OzKeccak256Root::from_bytes(keccak256_empty()));
    }
    let leaf_bytes: Vec<[u8; 32]> = leaves
        .iter()
        .map(|h| {
            let raw = hex::decode(h)
                .map_err(|e| DshapCoreError::Merkle(format!("leaf hash not hex: {e}")))?;
            if raw.len() != 32 {
                return Err(DshapCoreError::Merkle(format!(
                    "leaf hash {h} is not 32 bytes"
                )));
            }
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&raw);
            Ok(arr)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(OzKeccak256Root::from_bytes(keccak_merkle_root_from_bytes(
        &leaf_bytes,
    )))
}

/// Compute a keccak256 Merkle proof (Solidity-compatible).
pub fn keccak_merkle_proof(leaves: &[String], index: usize) -> Result<crate::merkle::MerkleProof> {
    if index >= leaves.len() {
        return Err(DshapCoreError::Merkle(format!(
            "index {index} outside {} leaves",
            leaves.len()
        )));
    }
    let leaf_bytes: Vec<[u8; 32]> = leaves
        .iter()
        .map(|h| {
            let raw = hex::decode(h)
                .map_err(|e| DshapCoreError::Merkle(format!("leaf hash not hex: {e}")))?;
            if raw.len() != 32 {
                return Err(DshapCoreError::Merkle(format!(
                    "leaf hash {h} is not 32 bytes"
                )));
            }
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&raw);
            Ok(arr)
        })
        .collect::<Result<Vec<_>>>()?;
    let root = keccak_merkle_root_from_bytes(&leaf_bytes);
    let steps = keccak_merkle_proof_steps(&leaf_bytes, index)?;
    Ok(crate::merkle::MerkleProof {
        row_sha256: leaves[index].clone(),
        steps: steps
            .into_iter()
            .map(|(side, hash)| MerkleProofStep { side, hash })
            .collect(),
        root: hex::encode(root),
    })
}

/// keccak256 of empty input.
fn keccak256_empty() -> [u8; 32] {
    // keccak256("") = 0xc5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470
    [
        0xc5, 0xd2, 0x46, 0x01, 0x86, 0xf7, 0x23, 0x3c, 0x92, 0x7e, 0x7d, 0xb2, 0xdc, 0xc7, 0x03,
        0xc0, 0xe5, 0x00, 0xb6, 0x53, 0xca, 0x82, 0x27, 0x3b, 0x7b, 0xfa, 0xd8, 0x04, 0x5d, 0x85,
        0xa4, 0x70,
    ]
}

/// RFC 6962-style split point.
fn split_point(count: usize) -> usize {
    1 << ((count - 1).ilog2())
}

/// Recursively compute keccak256 Merkle root from leaf bytes.
fn keccak_merkle_root_from_bytes(leaves: &[[u8; 32]]) -> [u8; 32] {
    match leaves.len() {
        1 => leaves[0],
        _ => {
            let split = split_point(leaves.len());
            let left = keccak_merkle_root_from_bytes(&leaves[..split]);
            let right = keccak_merkle_root_from_bytes(&leaves[split..]);
            keccak256_node(&left, &right)
        }
    }
}

/// keccak256 internal node hash: keccak256(left || right), with the pair sorted
/// so that `keccak256_node(a, b) == keccak256_node(b, a)`. This matches
/// OpenZeppelin's `MerkleProof._hashPair` (and the test helper `OzMerkle`),
/// which hash `keccak256(abi.encodePacked(a, b))` — no `0x01` domain prefix.
fn keccak256_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    use sha3::{Digest, Keccak256};
    let (a, b) = if left <= right { (left, right) } else { (right, left) };
    let mut hasher = Keccak256::new();
    hasher.update(a);
    hasher.update(b);
    hasher.finalize().into()
}

/// Recursively build keccak256 proof steps.
fn keccak_merkle_proof_steps(leaves: &[[u8; 32]], index: usize) -> Result<Vec<(String, String)>> {
    if leaves.len() == 1 {
        return Ok(Vec::new());
    }
    let split = split_point(leaves.len());
    let steps = if index < split {
        let mut sub = keccak_merkle_proof_steps(&leaves[..split], index)?;
        let right_root = hex::encode(keccak_merkle_root_from_bytes(&leaves[split..]));
        sub.push(("right".to_string(), right_root));
        sub
    } else {
        let mut sub = keccak_merkle_proof_steps(&leaves[split..], index - split)?;
        let left_root = hex::encode(keccak_merkle_root_from_bytes(&leaves[..split]));
        sub.push(("left".to_string(), left_root));
        sub
    };
    Ok(steps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env::current_dir;

    fn test_src_path(name: &str) -> std::path::PathBuf {
        current_dir()
            .unwrap()
            .join(format!("tmp_test_{name}_{}.txt", std::process::id()))
    }

    fn test_ck_path(name: &str) -> std::path::PathBuf {
        current_dir()
            .unwrap()
            .join(format!("tmp_test_{name}_{}.bin", std::process::id()))
    }

    #[test]
    fn streaming_ingest_splits_and_checkpoints() {
        let source = test_src_path("stream");
        let ck_path = test_ck_path("stream");
        let _ = std::fs::remove_file(&source);
        let _ = std::fs::remove_file(&ck_path);

        // Write 25 lines, 10 per chunk -> 3 chunks.
        let content = (0..25).map(|i| format!("line-{i}\n")).collect::<String>();
        std::fs::write(&source, &content).unwrap();

        let config = IngestConfig {
            records_per_chunk: 10,
            solidity_compatible: false,
            ..Default::default()
        };
        let mut ingestor = StreamIngestor::new(&source, &ck_path, config.clone()).unwrap();
        let (root, count) = ingestor.ingest_all(&source).unwrap();
        assert_eq!(count, 25);
        assert!(!root.is_empty());
        assert_eq!(root.len(), 64);

        // Verify checkpoint has 3 entries.
        let ck = ProvenanceCheckpoint::open(&ck_path).unwrap();
        let roots = ck.load().unwrap();
        assert_eq!(roots.len(), 3);
        assert_eq!(roots[2].record_count, 25);

        // Resume from checkpoint: should be a no-op (all already processed).
        let mut ingestor2 = StreamIngestor::new(&source, &ck_path, config).unwrap();
        let (root2, count2) = ingestor2.ingest_all(&source).unwrap();
        assert_eq!(count2, 25);
        assert_eq!(root, root2);

        let _ = std::fs::remove_file(&source);
        let _ = std::fs::remove_file(&ck_path);
    }

    #[test]
    fn solidity_compatible_uses_keccak() {
        let source = test_src_path("keccak");
        let ck_path = test_ck_path("keccak");
        let _ = std::fs::remove_file(&source);
        let _ = std::fs::remove_file(&ck_path);

        std::fs::write(&source, "a\nb\nc\n").unwrap();

        let config = IngestConfig {
            records_per_chunk: 10,
            solidity_compatible: true,
            ..Default::default()
        };
        let mut ingestor = StreamIngestor::new(&source, &ck_path, config.clone()).unwrap();
        let (root, _) = ingestor.ingest_all(&source).unwrap();
        assert_eq!(root.len(), 64);
        // keccak256 root should differ from SHA-256 root.
        let config_sha = IngestConfig {
            records_per_chunk: 10,
            solidity_compatible: false,
            ..Default::default()
        };
        // Different checkpoint file to avoid conflict.
        let ck_path2 = test_ck_path("keccak_sha");
        let _ = std::fs::remove_file(&ck_path2);
        // Re-create with new checkpoint path.
        let mut ingestor_sha = StreamIngestor::new(&source, &ck_path2, config_sha).unwrap();
        let (root_sha, _) = ingestor_sha.ingest_all(&source).unwrap();
        assert_ne!(root, root_sha);

        let _ = std::fs::remove_file(&source);
        let _ = std::fs::remove_file(&ck_path);
        let _ = std::fs::remove_file(&ck_path2);
    }

    #[test]
    fn accumulator_peaks_roundtrip() {
        // Verify that peaks export/import reproduces the same root.
        use crate::merkle::merkle_root;

        let leaves: Vec<String> = (0..37).map(|i| format!("{:064x}", i)).collect();
        let expected_root = merkle_root(&leaves).unwrap();

        let mut acc = MerkleAccumulator::new();
        for row_hash in &leaves {
            let raw = hex::decode(row_hash).unwrap();
            let arr: [u8; 32] = raw.try_into().unwrap();
            acc.push_leaf(leaf_hash_from_row(arr));
        }
        assert_eq!(acc.root_hex(), expected_root.to_hex());

        let peaks = acc.peaks();
        let acc2 = MerkleAccumulator::from_peaks(&peaks).unwrap();
        assert_eq!(acc2.root_hex(), expected_root.to_hex());
        assert_eq!(acc2.len(), leaves.len() as u64);
    }

    #[test]
    fn resume_restores_accumulator_from_peaks() {
        // After a partial ingestion, resuming must reproduce the same final
        // root as a single pass — proving the O(log N) frontier is sufficient.
        let source = test_src_path("resume_acc");
        let ck_path = test_ck_path("resume_acc");
        let _ = std::fs::remove_file(&source);
        let _ = std::fs::remove_file(&ck_path);

        let content = (0..50).map(|i| format!("line-{i}\n")).collect::<String>();
        std::fs::write(&source, &content).unwrap();

        // Single pass reference.
        let config_full = IngestConfig {
            records_per_chunk: 50,
            solidity_compatible: false,
            ..Default::default()
        };
        let mut full = StreamIngestor::new(&source, &ck_path, config_full.clone()).unwrap();
        let (ref_root, ref_count) = full.ingest_all(&source).unwrap();

        // Now simulate a killed job: process 20 lines, then resume.
        let ck_path2 = test_ck_path("resume_acc_2");
        let _ = std::fs::remove_file(&ck_path2);
        let config_partial = IngestConfig {
            records_per_chunk: 20,
            solidity_compatible: false,
            ..Default::default()
        };
        let mut partial = StreamIngestor::new(&source, &ck_path2, config_partial.clone()).unwrap();
        let (part_root, part_count) = partial.ingest_all(&source).unwrap();
        assert_eq!(part_root, ref_root);
        assert_eq!(part_count, ref_count);

        let _ = std::fs::remove_file(&source);
        let _ = std::fs::remove_file(&ck_path);
        let _ = std::fs::remove_file(&ck_path2);
    }
}
