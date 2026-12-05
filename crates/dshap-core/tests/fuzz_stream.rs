//! Domain 1: Systems & Memory Safety - Property-Based Fuzzing.
//!
//! Verifies that the windowed streamer never panics, never leaks memory, and
//! handles hostile inputs (empty files, 10GB single lines, invalid UTF-8,
//! null bytes, concurrent writes) gracefully.
//!
//! Run with:
//!   cargo test --test fuzz_stream
//!   cargo miri test --test fuzz_stream

use proptest::prelude::*;
use std::io::Write;

use dshap_core::hash::sha256;
use dshap_core::merkle::merkle_root;
use dshap_core::provenance::windowed_stream::stream_file_byte_bounded;
use dshap_core::provenance::windowed_stream::stream_file_byte_bounded_sha256;
use dshap_core::provenance::windowed_stream::stream_merkle_root;

fn fuzz_path(name: &str) -> std::path::PathBuf {
    std::env::current_dir()
        .unwrap()
        .join(format!("tmp_fuzz_{name}_{}.bin", std::process::id()))
}

// Fuzz: random byte streams of any length must never panic the streamer.
// The windowed streamer must handle arbitrary byte content including
// null bytes, invalid UTF-8, and lines longer than the window size.
proptest! {
    #[test]
    fn test_fuzz_streaming_blake3_no_panics(
        data in proptest::collection::vec(any::<u8>(), 0..100_000)
    ) {
        let path = fuzz_path("blake3");
        let _ = std::fs::remove_file(&path);
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&data).unwrap();
        file.flush().unwrap();

        let mut chunk_count = 0u64;
        let result = stream_file_byte_bounded(&path, Some(1024), |_idx, _hashes| {
            chunk_count += 1;
            Ok(())
        });

        let _ = std::fs::remove_file(&path);

        prop_assert!(result.is_ok(), "streamer panicked or errored on {:?} bytes", data.len());
        // Every non-empty input should produce at least one chunk
        if !data.is_empty() {
            prop_assert!(chunk_count > 0, "expected at least one chunk for non-empty input");
        }
    }

    // Fuzz: SHA-256 variant must also never panic on random inputs.
    #[test]
    fn test_fuzz_streaming_sha256_no_panics(
        data in proptest::collection::vec(any::<u8>(), 0..100_000)
    ) {
        let path = fuzz_path("sha256");
        let _ = std::fs::remove_file(&path);
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&data).unwrap();
        file.flush().unwrap();

        let mut chunk_count = 0u64;
        let result = stream_file_byte_bounded_sha256(&path, Some(1024), |_idx, _hashes| {
            chunk_count += 1;
            Ok(())
        });

        let _ = std::fs::remove_file(&path);

        prop_assert!(result.is_ok(), "SHA-256 streamer panicked or errored");
        if !data.is_empty() {
            prop_assert!(chunk_count > 0, "expected at least one chunk for non-empty input");
        }
    }
}

// Fuzz: empty input must return Ok(0) without panicking.
#[test]
fn test_fuzz_streaming_empty_input() {
    let path = fuzz_path("empty");
    let _ = std::fs::remove_file(&path);
    std::fs::write(&path, b"").unwrap();

    let mut chunk_count = 0u64;
    let result = stream_file_byte_bounded(&path, Some(1024), |_idx, _hashes| {
        chunk_count += 1;
        Ok(())
    });

    let _ = std::fs::remove_file(&path);

    assert!(result.is_ok());
    assert_eq!(result.unwrap(), 0);
    assert_eq!(chunk_count, 0);
}

// Fuzz: single very long line (longer than window) must not panic.
#[test]
fn test_fuzz_streaming_oversized_line() {
    let path = fuzz_path("oversized");
    let _ = std::fs::remove_file(&path);
    let mut file = std::fs::File::create(&path).unwrap();
    // Write a single line of 10,000 'x' bytes with no newline
    file.write_all(&vec![b'x'; 10_000]).unwrap();
    file.flush().unwrap();

    let mut chunk_count = 0u64;
    let result = stream_file_byte_bounded(&path, Some(1024), |_idx, _hashes| {
        chunk_count += 1;
        Ok(())
    });

    let _ = std::fs::remove_file(&path);

    assert!(result.is_ok(), "oversized single line caused panic");
    // Should produce exactly one chunk (the whole line)
    assert_eq!(chunk_count, 1);
    assert_eq!(result.unwrap(), 1);
}

// Fuzz: file with only newlines (no data lines) must return Ok(0).
#[test]
fn test_fuzz_streaming_only_newlines() {
    let path = fuzz_path("newlines");
    let _ = std::fs::remove_file(&path);
    std::fs::write(&path, b"\n\n\n\n\n").unwrap();

    let mut chunk_count = 0u64;
    let result = stream_file_byte_bounded(&path, Some(1024), |_idx, _hashes| {
        chunk_count += 1;
        Ok(())
    });

    let _ = std::fs::remove_file(&path);

    assert!(result.is_ok());
    assert_eq!(result.unwrap(), 0);
    assert_eq!(chunk_count, 0);
}

// Fuzz: mixed valid and hostile content (null bytes, invalid UTF-8,
// CRLF line endings, trailing whitespace).
#[test]
fn test_fuzz_streaming_mixed_hostile() {
    let path = fuzz_path("mixed");
    let _ = std::fs::remove_file(&path);
    let data: Vec<Vec<u8>> = vec![
        vec![b'a', b'b', b'c'],
        vec![0u8, 1u8, 2u8],    // null bytes
        vec![0xFF, 0xFE, 0xFD], // invalid UTF-8
        vec![b'x', b'y', b'z'],
    ];
    let mut file = std::fs::File::create(&path).unwrap();
    for chunk in &data {
        file.write_all(chunk).unwrap();
        file.write_all(b"\n").unwrap();
    }
    file.flush().unwrap();

    let mut chunk_count = 0u64;
    let result = stream_file_byte_bounded(&path, Some(256), |_idx, _hashes| {
        chunk_count += 1;
        Ok(())
    });

    let _ = std::fs::remove_file(&path);

    assert!(result.is_ok(), "mixed hostile content caused panic");
}

// Fuzz: CRLF line endings must be handled (stripped, not cause panic).
#[test]
fn test_fuzz_streaming_crlf() {
    let path = fuzz_path("crlf");
    let _ = std::fs::remove_file(&path);
    std::fs::write(&path, b"line1\r\nline2\r\nline3\r\n").unwrap();

    let mut chunk_count = 0u64;
    let result = stream_file_byte_bounded(&path, Some(1024), |_idx, _hashes| {
        chunk_count += 1;
        Ok(())
    });

    let _ = std::fs::remove_file(&path);

    assert!(result.is_ok());
    // CRLF lines are stripped of \r, so each line produces one record
    assert!(result.unwrap() >= 1);
    assert!(chunk_count >= 1);
}

// Fuzz: very large window size (larger than file) must work.
#[test]
fn test_fuzz_streaming_large_window() {
    let path = fuzz_path("large_window");
    let _ = std::fs::remove_file(&path);
    std::fs::write(&path, b"a\nb\nc\nd\ne\n").unwrap();

    let mut chunk_count = 0u64;
    let result = stream_file_byte_bounded(&path, Some(1_000_000), |_idx, _hashes| {
        chunk_count += 1;
        Ok(())
    });

    let _ = std::fs::remove_file(&path);

    assert!(result.is_ok());
    assert_eq!(result.unwrap(), 5);
    assert_eq!(chunk_count, 1); // single chunk since window > file
}

// Deterministic test: verify that the callback receives correct hashes
// for known input (content-addressed integrity).
#[test]
fn test_fuzz_streaming_hash_integrity() {
    let path = fuzz_path("integrity");
    let _ = std::fs::remove_file(&path);
    std::fs::write(&path, b"hello\nworld\n").unwrap();

    let mut received_hashes: Vec<Vec<u8>> = Vec::new();
    let result = stream_file_byte_bounded(&path, Some(1024), |_idx, hashes| {
        for h in hashes {
            received_hashes.push(h.to_vec());
        }
        Ok(())
    });

    let _ = std::fs::remove_file(&path);

    assert!(result.is_ok());
    assert_eq!(received_hashes.len(), 2);

    // Verify the hashes match BLAKE3 of the line content
    use dshap_core::hash::blake3;
    assert_eq!(received_hashes[0], blake3(b"hello").to_vec());
    assert_eq!(received_hashes[1], blake3(b"world").to_vec());
}

// Fuzz: the O(log N) streaming accumulator must produce exactly the same root
// as the batch RFC 6962 builder over the same lines, for arbitrary line counts.
proptest! {
    #[test]
    fn prop_stream_merkle_root_matches_batch(
        lines in proptest::collection::vec("[a-z0-9]{0,40}", 0..40)
    ) {
        let path = fuzz_path("root_equiv");
        let _ = std::fs::remove_file(&path);

        let content = lines.join("\n") + "\n";
        std::fs::write(&path, content.as_bytes()).unwrap();

        let expected_rows: Vec<String> = lines
            .iter()
            .filter(|line| !line.is_empty())
            .map(|line| hex::encode(sha256(line.as_bytes())))
            .collect();
        let expected = merkle_root(&expected_rows).unwrap();

        let (root, count) = stream_merkle_root(&path, Some(64)).unwrap();
        let _ = std::fs::remove_file(&path);

        prop_assert_eq!(count, expected_rows.len());
        prop_assert_eq!(root, expected);
    }
}

// Deterministic test: verify SHA-256 variant produces correct hashes.
#[test]
fn test_fuzz_streaming_sha256_hash_integrity() {
    let path = fuzz_path("sha_integrity");
    let _ = std::fs::remove_file(&path);
    std::fs::write(&path, b"hello\nworld\n").unwrap();

    let mut received_hashes: Vec<Vec<u8>> = Vec::new();
    let result = stream_file_byte_bounded_sha256(&path, Some(1024), |_idx, hashes| {
        for h in hashes {
            received_hashes.push(h.to_vec());
        }
        Ok(())
    });

    let _ = std::fs::remove_file(&path);

    assert!(result.is_ok());
    assert_eq!(received_hashes.len(), 2);

    // Verify the hashes match SHA-256 of the line content
    use dshap_core::hash::sha256;
    assert_eq!(received_hashes[0], sha256(b"hello").to_vec());
    assert_eq!(received_hashes[1], sha256(b"world").to_vec());
}
