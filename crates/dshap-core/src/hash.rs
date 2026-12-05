//! Cryptographic hashing primitives for dshap-core.
//!
//! Two hash functions are provided:
//! - `sha256` — used for Merkle tree commitments, bit-compatible with the
//!   Python `dshap.manifest` module so proofs verify across the boundary.
//! - `blake3` — SIMD-accelerated, used for fast zero-copy dataset ingestion
//!   where cross-language Merkle compatibility is not required.

use sha2::{Digest, Sha256};

/// Compute SHA-256 of `data`. Returns 32 raw bytes.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize().into()
}

/// Compute SHA-256 of `data` and return the hex-encoded lowercase string.
pub fn sha256_hex(data: &[u8]) -> String {
    hex::encode(sha256(data))
}

/// Compute BLAKE3 of `data`. Returns 32 raw bytes.
pub fn blake3(data: &[u8]) -> [u8; 32] {
    let hash = blake3::hash(data);
    let bytes = hash.as_bytes();
    let mut out = [0u8; 32];
    out.copy_from_slice(bytes);
    out
}

/// Compute BLAKE3 of `data` and return the hex-encoded lowercase string.
pub fn blake3_hex(data: &[u8]) -> String {
    hex::encode(blake3(data))
}

/// Hash a single record's raw bytes into a 32-byte leaf hash.
///
/// This is the content-addressed identity of one row. For CSV records the
/// input is the canonical JSON of the record; for embeddings it is
/// `label || 0x00 || float64_le(vector)`.
pub fn hash_record(content: &[u8]) -> [u8; 32] {
    sha256(content)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_is_deterministic() {
        let a = sha256(b"hello world");
        let b = sha256(b"hello world");
        assert_eq!(a, b);
    }

    #[test]
    fn blake3_is_deterministic() {
        let a = blake3(b"hello world");
        let b = blake3(b"hello world");
        assert_eq!(a, b);
    }

    #[test]
    fn empty_input_hashes() {
        let _ = sha256(b"");
        let _ = blake3(b"");
    }
}
