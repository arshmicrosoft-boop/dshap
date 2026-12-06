//! Resumable checkpoint log for Merkle roots.
//!
//! An append-only binary log recording each committed chunk root, byte offset,
//! and record count. On restart, the ingestor replays the log to recover the
//! last committed root and resume from the next byte offset — no re-hashing of
//! already-processed data.

use crate::error::{DshapCoreError, Result};
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::Path;

/// Magic header for provenance checkpoint files.
const PROV_MAGIC: &[u8; 8] = b"DSHPROV1";

/// One committed chunk: byte range processed and the Merkle root after it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointedRoot {
    /// Byte offset in the source file where this chunk ends (exclusive).
    pub byte_offset: u64,
    /// Number of records (lines) processed in this chunk.
    pub record_count: u64,
    /// Chunk index (0-based).
    pub chunk_index: u64,
    /// Merkle root hex digest after folding this chunk's leaves.
    pub root_hex: String,
    /// Accumulator frontier as `(hex_hash, size)` pairs, for O(log N) resume.
    /// Empty on checkpoints written before this field existed; resuming from
    /// such a checkpoint starts the accumulator empty (re-process required).
    #[serde(default)]
    pub peaks: Vec<(String, u64)>,
}

/// Append-only log of committed roots.
pub struct ProvenanceCheckpoint {
    path: std::path::PathBuf,
}

impl ProvenanceCheckpoint {
    /// Open or create a checkpoint log at `path`.
    pub fn open(path: &Path) -> Result<Self> {
        let path = path.to_path_buf();
        // Ensure header exists for new files.
        if !path.exists() || path.metadata()?.len() == 0 {
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&path)?;
            f.write_all(PROV_MAGIC)?;
            f.flush()?;
        }
        Ok(Self { path })
    }

    /// Return all committed roots, oldest first.
    pub fn load(&self) -> Result<Vec<CheckpointedRoot>> {
        let f = File::open(&self.path)?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| DshapCoreError::Ingestion(format!("checkpoint read error: {e}")))?;
        if magic != *PROV_MAGIC {
            return Err(DshapCoreError::Ingestion(
                "provenance checkpoint has invalid magic".to_string(),
            ));
        }
        let mut roots = Vec::new();
        loop {
            let mut len_buf = [0u8; 8];
            match r.read_exact(&mut len_buf) {
                Ok(()) => {}
                Err(ref e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => {
                    return Err(DshapCoreError::Ingestion(format!(
                        "checkpoint read error: {e}"
                    )));
                }
            }
            let len = u64::from_le_bytes(len_buf) as usize;
            let mut json_buf = vec![0u8; len];
            r.read_exact(&mut json_buf).map_err(|e| {
                DshapCoreError::Ingestion(format!("checkpoint record read error: {e}"))
            })?;
            let root: CheckpointedRoot =
                serde_json::from_slice(&json_buf).map_err(DshapCoreError::Serialization)?;
            roots.push(root);
        }
        Ok(roots)
    }

    /// Append one committed root to the log.
    pub fn append(&self, root: &CheckpointedRoot) -> Result<()> {
        let json = serde_json::to_string(root).map_err(DshapCoreError::Serialization)?;
        let json_bytes = json.as_bytes();
        let mut f = OpenOptions::new().append(true).open(&self.path)?;
        f.write_all(&(json_bytes.len() as u64).to_le_bytes())?;
        f.write_all(json_bytes)?;
        f.flush()?;
        Ok(())
    }

    /// Return the last committed root, or None if the log is empty.
    pub fn last(&self) -> Result<Option<CheckpointedRoot>> {
        let roots = self.load()?;
        Ok(roots.into_iter().last())
    }

    /// Truncate the log to keep only the first `keep` entries (for repair).
    pub fn truncate(&self, keep: usize) -> Result<()> {
        let roots = self.load()?;
        let to_keep = roots.into_iter().take(keep).collect::<Vec<_>>();
        // Rewrite the file.
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.path)?;
        f.write_all(PROV_MAGIC)?;
        for root in &to_keep {
            let json = serde_json::to_string(root).map_err(DshapCoreError::Serialization)?;
            let json_bytes = json.as_bytes();
            f.write_all(&(json_bytes.len() as u64).to_le_bytes())?;
            f.write_all(json_bytes)?;
        }
        f.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ck_path(name: &str) -> std::path::PathBuf {
        std::env::current_dir()
            .unwrap()
            .join(format!("tmp_test_{name}_{}.bin", std::process::id()))
    }

    #[test]
    fn checkpoint_roundtrip() {
        let path = ck_path("roundtrip");
        let _ = std::fs::remove_file(&path);

        let ck = ProvenanceCheckpoint::open(&path).unwrap();
        ck.append(&CheckpointedRoot {
            byte_offset: 1000,
            record_count: 10,
            chunk_index: 0,
            root_hex: "ab".repeat(32),
            peaks: Vec::new(),
        })
        .unwrap();
        ck.append(&CheckpointedRoot {
            byte_offset: 2000,
            record_count: 20,
            chunk_index: 1,
            root_hex: "cd".repeat(32),
            peaks: Vec::new(),
        })
        .unwrap();

        let roots = ck.load().unwrap();
        assert_eq!(roots.len(), 2);
        assert_eq!(roots[0].byte_offset, 1000);
        assert_eq!(roots[1].byte_offset, 2000);

        let last = ck.last().unwrap().unwrap();
        assert_eq!(last.chunk_index, 1);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn checkpoint_resumes_from_last() {
        let path = ck_path("resume");
        let _ = std::fs::remove_file(&path);

        {
            let ck = ProvenanceCheckpoint::open(&path).unwrap();
            ck.append(&CheckpointedRoot {
                byte_offset: 5000,
                record_count: 50,
                chunk_index: 5,
                root_hex: "ee".repeat(32),
                peaks: Vec::new(),
            })
            .unwrap();
        }
        // Re-open and verify persistence.
        let ck2 = ProvenanceCheckpoint::open(&path).unwrap();
        let roots = ck2.load().unwrap();
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0].byte_offset, 5000);

        let _ = std::fs::remove_file(&path);
    }
}
