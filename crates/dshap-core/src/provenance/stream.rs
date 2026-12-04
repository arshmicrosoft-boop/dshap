//! Streaming dataset ingestion with checkpointed Merkle roots.
//!
//! Memory-maps a file, splits it into chunks of `records_per_chunk` lines,
//! hashes each line, folds the chunk leaves into a running Merkle tree, and
//! checkpoints the root after every chunk. A killed process can resume from
//! the last checkpointed byte offset without re-hashing.

use crate::error::{DshapCoreError, Result};
use crate::hash::sha256;
use crate::merkle::{merkle_root, merkle_proof, MerkleProofStep};
use crate::provenance::checkpoint::{CheckpointedRoot, ProvenanceCheckpoint};
use memmap2::MmapOptions;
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
    /// Running leaves across all chunks (for cross-chunk proofs if needed).
    /// Note: kept bounded; old leaves can be discarded after checkpoint.
    running_leaf_count: u64,
}

impl StreamIngestor {
    /// Create a new ingestor for `source`, resuming from any existing checkpoint.
    pub fn new(source: &Path, checkpoint_path: &Path, config: IngestConfig) -> Result<Self> {
        let _file = File::open(source)
            .map_err(|e| DshapCoreError::Ingestion(format!("cannot open {source:?}: {e}")))?;
        let checkpoint = ProvenanceCheckpoint::open(checkpoint_path)?;

        let last = checkpoint.last()?;
        let running_leaf_count = last
            .as_ref()
            .map(|r| r.record_count)
            .unwrap_or(0)
            .max(0);

        Ok(Self {
            config,
            checkpoint,
            running_leaf_count,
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
        let last_root = last.as_ref().map(|r| r.root_hex.clone());
        let start_offset = last.as_ref().map(|r| r.byte_offset).unwrap_or(0);
        let start_chunk = last.as_ref().map(|r| r.chunk_index + 1).unwrap_or(0);

        let data = &mmap[start_offset as usize..];

        // Process in chunks separated by newlines.
        let mut chunk_index = start_chunk;
        let mut running_leaves: Vec<String> = Vec::new();
        let mut total_records = self.running_leaf_count;
        let mut any_chunk_processed = false;

        let mut pos = 0usize;
        while pos < data.len() {
            // Collect one chunk of records_per_chunk lines.
            let _chunk_start = pos;
            let mut records_in_chunk = 0u64;
            let mut chunk_leaf_hashes: Vec<String> = Vec::with_capacity(self.config.records_per_chunk);

            while pos < data.len() && records_in_chunk < self.config.records_per_chunk as u64 {
                // Find end of line.
                let newline_pos = data[pos..]
                    .iter()
                    .position(|&b| b == b'\n');
                let line_end = match newline_pos {
                    Some(n) => pos + n + 1, // include newline
                    None => data.len(),      // last line, no trailing newline
                };
                let line = &data[pos..line_end];
                if !line.is_empty() && line != b"\n" {
                    // Hash the line content (strip trailing \r on Windows).
                    let content = if line.last() == Some(&b'\r') {
                        &line[..line.len() - 1]
                    } else {
                        line
                    };
                    let leaf_hex = if self.config.solidity_compatible {
                        hex::encode(crate::hash::blake3(content))
                    } else {
                        hex::encode(sha256(content))
                    };
                    chunk_leaf_hashes.push(leaf_hex);
                    records_in_chunk += 1;
                }
                pos = line_end;
            }

            if records_in_chunk == 0 {
                break; // no more complete records
            }

            any_chunk_processed = true;
            let byte_offset = start_offset as u64 + pos as u64;
            total_records += records_in_chunk;

            // Fold chunk leaves into running tree.
            running_leaves.extend(chunk_leaf_hashes.iter().cloned());

            let root_hex = if self.config.solidity_compatible {
                keccak_merkle_root(&running_leaves)?
            } else {
                merkle_root(&running_leaves)?
            };

            // Generate proof for the last record in this chunk.
            let last_record_index = (running_leaves.len() - 1) as usize;
            let last_proof = if self.config.solidity_compatible {
                keccak_merkle_proof(&running_leaves, last_record_index)?
            } else {
                merkle_proof(&running_leaves, last_record_index)?
            };

            let _commit = ChunkCommit {
                chunk_index,
                byte_offset,
                record_count: records_in_chunk,
                leaf_hashes: chunk_leaf_hashes.clone(),
                root_hex: root_hex.clone(),
                last_record_proof: last_proof.steps,
            };

            self.checkpoint.append(&CheckpointedRoot {
                byte_offset,
                record_count: total_records,
                chunk_index,
                root_hex: root_hex.clone(),
            })?;

            chunk_index += 1;

            // Optional: bound memory by trimming old leaves periodically.
            // For v1, we keep all leaves for cross-chunk proof generation.
        }

        let final_root = if !any_chunk_processed {
            // No new records processed: return the last checkpointed root.
            last_root.unwrap_or_else(|| {
                if self.config.solidity_compatible {
                    hex::encode(keccak256_empty())
                } else {
                    hex::encode(sha256(b""))
                }
            })
        } else if running_leaves.is_empty() {
            if self.config.solidity_compatible {
                hex::encode(keccak256_empty())
            } else {
                hex::encode(sha256(b""))
            }
        } else {
            if self.config.solidity_compatible {
                keccak_merkle_root(&running_leaves)?
            } else {
                merkle_root(&running_leaves)?
            }
        };

        self.running_leaf_count = total_records;
        Ok((final_root, total_records))
    }

    /// Return the last checkpointed root and offset, for resumption.
    pub fn state(&self) -> Result<Option<CheckpointedRoot>> {
        self.checkpoint.last()
    }
}

/// Compute a keccak256 Merkle root (Solidity-compatible).
pub fn keccak_merkle_root(leaves: &[String]) -> Result<String> {
    if leaves.is_empty() {
        return Ok(hex::encode(keccak256_empty()));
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
    Ok(hex::encode(keccak_merkle_root_from_bytes(&leaf_bytes)))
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

/// keccak256 internal node hash: keccak256(0x01 || left || right).
fn keccak256_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    use sha3::{Digest, Keccak256};
    let mut hasher = Keccak256::new();
    hasher.update(&[0x01]);
    hasher.update(left);
    hasher.update(right);
    hasher.finalize().into()
}

/// Recursively build keccak256 proof steps.
fn keccak_merkle_proof_steps(
    leaves: &[[u8; 32]],
    index: usize,
) -> Result<Vec<(String, String)>> {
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

    fn test_src_path(name: &str) -> std::path::PathBuf {
        std::env::current_dir()
            .unwrap()
            .join(format!("tmp_test_{name}_{}.txt", std::process::id()))
    }

    fn test_ck_path(name: &str) -> std::path::PathBuf {
        std::env::current_dir()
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
        let mut ingestor_sha =
            StreamIngestor::new(&source, &ck_path2, config_sha).unwrap();
        let (root_sha, _) = ingestor_sha.ingest_all(&source).unwrap();
        assert_ne!(root, root_sha);

        let _ = std::fs::remove_file(&source);
        let _ = std::fs::remove_file(&ck_path);
        let _ = std::fs::remove_file(&ck_path2);
    }
}
