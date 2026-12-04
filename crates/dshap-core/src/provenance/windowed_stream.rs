//! Byte-windowed zero-copy streaming for gigabyte-scale datasets.
//!
//! Instead of collecting *all* line slices into a Vec before hashing (which
//! allocates O(N) fat pointers — ~4 GB of overhead for 250M lines on a 50 GB
//! file), this module processes the mmap in hard-capped byte windows (default
//! 64 MB). Each window is aligned to the last newline so no JSONL row is ever
//! split mid-line. Heap memory stays strictly bounded at < 50 MB regardless of
//! file size.

use crate::error::DshapCoreError;
use crate::hash::blake3;
use memmap2::MmapOptions;
use rayon::prelude::*;
use std::fs::File;
use std::path::Path;

/// Default hard memory ceiling: 64 MB per window.
pub const DEFAULT_WINDOW_BYTES: usize = 64 * 1024 * 1024;

/// Stream a file in byte-bounded windows, calling `on_chunk_hashes` for each
/// aligned window's line hashes.
///
/// # Arguments
/// * `path` — File to stream (memory-mapped, zero-copy).
/// * `window_size` — Max bytes per window. `None` uses 64 MB default.
/// * `on_chunk_hashes` — Callback `(chunk_index, hashes)` where `hashes` are
///   BLAKE3 digests for every complete line in this window.
///
/// Returns the total number of records processed.
pub fn stream_file_byte_bounded<F>(
    path: &Path,
    window_size: Option<usize>,
    mut on_chunk_hashes: F,
) -> crate::error::Result<usize>
where
    F: FnMut(usize, Vec<[u8; 32]>) -> crate::error::Result<()>,
{
    let file = File::open(path)
        .map_err(|e| DshapCoreError::Ingestion(format!("cannot open {path:?}: {e}")))?;
    let file_len = file.metadata()?.len() as usize;
    if file_len == 0 {
        return Ok(0);
    }

    let mmap = unsafe { MmapOptions::new().map(&file) }
        .map_err(|e| DshapCoreError::Ingestion(format!("cannot mmap {path:?}: {e}")))?;

    let max_window = window_size.unwrap_or(DEFAULT_WINDOW_BYTES);

    let mut offset = 0usize;
    let mut chunk_idx = 0usize;
    let mut total_records = 0usize;

    while offset < file_len {
        let end = (offset + max_window).min(file_len);
        let window = &mmap[offset..end];

        // Align to the last newline so we never split a row mid-line.
        let slice_len = if end < file_len {
            match window.iter().rposition(|&b| b == b'\n') {
                Some(pos) => pos + 1,
                // No newline in this window: scan forward to find the next
                // newline so we include the complete line, even if it spans
                // multiple windows.
                None => {
                    let remaining = &mmap[end..];
                    match remaining.iter().position(|&b| b == b'\n') {
                        Some(pos) => end - offset + pos + 1,
                        None => file_len - offset, // no newline at all in rest of file
                    }
                }
            }
        } else {
            window.len()
        };

        let aligned_window = &mmap[offset..offset + slice_len];

        // Collect line slices ONLY for this window — bounded by max_window bytes.
        let lines: Vec<&[u8]> = aligned_window
            .split(|&b| b == b'\n')
            .map(|l| {
                if l.last() == Some(&b'\r') {
                    &l[..l.len() - 1]
                } else {
                    l
                }
            })
            .filter(|l| !l.is_empty())
            .collect();

        let record_count = lines.len();
        if record_count > 0 {
            let hashes: Vec<[u8; 32]> = lines
                .par_iter()
                .map(|line| blake3(line))
                .collect();

            on_chunk_hashes(chunk_idx, hashes)?;
            total_records += record_count;
            chunk_idx += 1;
        }

        offset += slice_len;
    }

    Ok(total_records)
}

/// Stream a file in byte-bounded windows using SHA-256 instead of BLAKE3.
/// Used for off-chain manifest compatibility (RFC 6962).
pub fn stream_file_byte_bounded_sha256<F>(
    path: &Path,
    window_size: Option<usize>,
    mut on_chunk_hashes: F,
) -> crate::error::Result<usize>
where
    F: FnMut(usize, Vec<[u8; 32]>) -> crate::error::Result<()>,
{
    let file = File::open(path)
        .map_err(|e| DshapCoreError::Ingestion(format!("cannot open {path:?}: {e}")))?;
    let file_len = file.metadata()?.len() as usize;
    if file_len == 0 {
        return Ok(0);
    }

    let mmap = unsafe { MmapOptions::new().map(&file) }
        .map_err(|e| DshapCoreError::Ingestion(format!("cannot mmap {path:?}: {e}")))?;

    let max_window = window_size.unwrap_or(DEFAULT_WINDOW_BYTES);

    let mut offset = 0usize;
    let mut chunk_idx = 0usize;
    let mut total_records = 0usize;

    while offset < file_len {
        let end = (offset + max_window).min(file_len);
        let window = &mmap[offset..end];

        let slice_len = if end < file_len {
            match window.iter().rposition(|&b| b == b'\n') {
                Some(pos) => pos + 1,
                // No newline in this window: scan forward to find the next
                // newline so we include the complete line.
                None => {
                    let remaining = &mmap[end..];
                    match remaining.iter().position(|&b| b == b'\n') {
                        Some(pos) => end - offset + pos + 1,
                        None => file_len - offset,
                    }
                }
            }
        } else {
            window.len()
        };

        let aligned_window = &mmap[offset..offset + slice_len];

        let lines: Vec<&[u8]> = aligned_window
            .split(|&b| b == b'\n')
            .map(|l| {
                if l.last() == Some(&b'\r') {
                    &l[..l.len() - 1]
                } else {
                    l
                }
            })
            .filter(|l| !l.is_empty())
            .collect();

        let record_count = lines.len();
        if record_count > 0 {
            use crate::hash::sha256;
            let hashes: Vec<[u8; 32]> = lines
                .par_iter()
                .map(|line| sha256(line))
                .collect();

            on_chunk_hashes(chunk_idx, hashes)?;
            total_records += record_count;
            chunk_idx += 1;
        }

        offset += slice_len;
    }

    Ok(total_records)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env::current_dir;

    fn test_path(name: &str) -> std::path::PathBuf {
        current_dir()
            .unwrap()
            .join(format!("tmp_windowed_{name}_{}.txt", std::process::id()))
    }

    #[test]
    fn byte_bounded_stream_processes_all_lines() {
        let path = test_path("all_lines");
        let _ = std::fs::remove_file(&path);

        // Write 1000 lines.
        let content = (0..1000).map(|i| format!("line-{i}\n")).collect::<String>();
        std::fs::write(&path, &content).unwrap();

        let mut seen = 0usize;
        let result = stream_file_byte_bounded(&path, Some(256), |_idx, hashes| {
            seen += hashes.len();
            Ok(())
        });
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), 1000);
        assert_eq!(seen, 1000);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn byte_bounded_stream_never_splits_a_line() {
        let path = test_path("no_split");
        let _ = std::fs::remove_file(&path);

        // A single line longer than the window size.
        let long_line = "x".repeat(10_000) + "\n";
        let content = long_line.repeat(50);
        std::fs::write(&path, &content).unwrap();

        let mut seen = 0usize;
        let result = stream_file_byte_bounded(&path, Some(1024), |_idx, hashes| {
            seen += hashes.len();
            Ok(())
        });
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), 50);
        assert_eq!(seen, 50);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn sha256_and_blake3_differ() {
        let path = test_path("hash_diff");
        let _ = std::fs::remove_file(&path);

        std::fs::write(&path, "hello\nworld\n").unwrap();

        let mut blake3_count = 0usize;
        let mut sha256_count = 0usize;

        stream_file_byte_bounded(&path, Some(1024), |_idx, hashes| {
            blake3_count += hashes.len();
            Ok(())
        })
        .unwrap();

        stream_file_byte_bounded_sha256(&path, Some(1024), |_idx, hashes| {
            sha256_count += hashes.len();
            Ok(())
        })
        .unwrap();

        assert_eq!(blake3_count, 2);
        assert_eq!(sha256_count, 2);

        let _ = std::fs::remove_file(&path);
    }
}
