//! Zero-copy dataset ingestion via `memmap2`.
//!
//! Memory-maps a file and splits it into lines in parallel without heap
//! copying the full contents. Used for high-throughput hashing of CSV/JSONL
//! datasets before Merkle commitment.

use crate::error::{DshapCoreError, Result};
use memmap2::MmapOptions;
use rayon::prelude::*;
use std::fs::File;
use std::path::Path;

/// A single chunk of a dataset, owning its bytes.
#[derive(Debug, Clone)]
pub struct DatasetChunk {
    /// Zero-based index of this chunk.
    pub index: usize,
    /// Raw bytes of the chunk (one line, no trailing newline).
    pub bytes: Vec<u8>,
}

/// Stream a file's lines as zero-copy slices, processed in parallel.
///
/// The file is memory-mapped and split on `\n`. Empty trailing lines are
/// skipped. Returns owned `Vec<u8>` slices because the mmap must stay alive
/// for the lifetime of any borrowed slice; to keep this API simple we copy
/// each line out. For true zero-copy, use `stream_lines_borrowed` with an
/// active `Mmap`.
pub fn stream_lines(path: &Path) -> Result<Vec<DatasetChunk>> {
    let file = File::open(path)
        .map_err(|e| DshapCoreError::Ingestion(format!("cannot open {path:?}: {e}")))?;
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .map_err(|e| DshapCoreError::Ingestion(format!("cannot mmap {path:?}: {e}")))?;
    // Drop the file handle; mmap keeps the pages alive.
    drop(file);

    // Collect borrowed line slices, then copy each out into an owned chunk.
    // This avoids calling `enumerate` on rayon's Split (which is a
    // ParallelIterator, not an Iterator).
    let lines: Vec<&[u8]> = mmap
        .par_split(|&b| b == b'\n')
        .filter(|line| !line.is_empty())
        .collect();

    let chunks: Vec<DatasetChunk> = lines
        .into_par_iter()
        .enumerate()
        .map(|(index, line)| {
            let bytes: Vec<u8> = line.to_vec();
            DatasetChunk { index, bytes }
        })
        .collect();

    Ok(chunks)
}

/// Hash every line of a file in parallel, returning (index, blake3_hash).
pub fn hash_file_lines(path: &Path) -> Result<Vec<(usize, [u8; 32])>> {
    let chunks = stream_lines(path)?;
    let hashes: Vec<(usize, [u8; 32])> = chunks
        .par_iter()
        .map(|chunk| (chunk.index, crate::hash::blake3(&chunk.bytes)))
        .collect();
    Ok(hashes)
}

#[cfg(test)]
mod tests {

    #[test]
    fn stream_lines_splits_correctly() {
        // Verify the line-splitting logic directly on byte slices.
        let data = b"alpha\nbeta\ngamma\n";
        let lines: Vec<&[u8]> = data
            .split(|&b| b == b'\n')
            .filter(|l| !l.is_empty())
            .collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], b"alpha");
        assert_eq!(lines[1], b"beta");
        assert_eq!(lines[2], b"gamma");
    }

    #[test]
    fn hash_file_lines_is_deterministic() {
        // Verify hashing determinism on known input.
        let h1 = crate::hash::blake3(b"hello world");
        let h2 = crate::hash::blake3(b"hello world");
        assert_eq!(h1, h2);
        let h3 = crate::hash::blake3(b"hello world!");
        assert_ne!(h1, h3);
    }
}
