//! ABI word narrowing.
//!
//! Stylus/Solidity deliver integers as a 32-byte big-endian word. The Stylus
//! entrypoints in [`crate`] narrow those words to the plain integer types the
//! verification code computes in (`u64`, `u128`). That narrowing is the one
//! place where an adversarial caller can try to smuggle extra information into
//! a verifier, so it lives here with tests rather than inline in the
//! `#[external]` methods, which cannot be compiled on a non-WASM host.
//!
//! # Why reject instead of truncate
//!
//! `as` casts silently discard high bits, so `2^64 + 3` would become `3`. For a
//! Merkle index or a rank that is exactly the aliasing bug the verifiers are
//! written to prevent. These functions return `None` when the word does not fit,
//! and every caller turns that into an explicit rejection.
//!
//! Note that the *wire* encoding is checked, not the Solidity type: a contract
//! declaring `uint64` gets the same 32-byte word, so these checks are what
//! actually enforce the range.

/// Narrow a 32-byte big-endian word to `u64`, or `None` if it does not fit.
pub fn u64_from_word(word: &[u8; 32]) -> Option<u64> {
    // The top 24 bytes must be zero for the value to fit in 64 bits.
    if word[..24].iter().any(|b| *b != 0) {
        return None;
    }
    let mut tail = [0u8; 8];
    tail.copy_from_slice(&word[24..]);
    Some(u64::from_be_bytes(tail))
}

/// Narrow a 32-byte big-endian word to `u128`, or `None` if it does not fit.
pub fn u128_from_word(word: &[u8; 32]) -> Option<u128> {
    if word[..16].iter().any(|b| *b != 0) {
        return None;
    }
    let mut tail = [0u8; 16];
    tail.copy_from_slice(&word[16..]);
    Some(u128::from_be_bytes(tail))
}

/// Encode a `u64` as a 32-byte big-endian ABI word.
pub fn word_from_u64(value: u64) -> [u8; 32] {
    let mut word = [0u8; 32];
    word[24..].copy_from_slice(&value.to_be_bytes());
    word
}

/// Encode a `u128` as a 32-byte big-endian ABI word.
pub fn word_from_u128(value: u128) -> [u8; 32] {
    let mut word = [0u8; 32];
    word[16..].copy_from_slice(&value.to_be_bytes());
    word
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u64_roundtrip_and_bounds() {
        for value in [0u64, 1, 42, u32::MAX as u64, u64::MAX] {
            assert_eq!(u64_from_word(&word_from_u64(value)), Some(value));
        }
    }

    #[test]
    fn u64_rejects_values_above_2_pow_64() {
        // 2^64 exactly: byte 23 (0-indexed from the most significant) is 1.
        let mut word = [0u8; 32];
        word[23] = 1;
        assert_eq!(u64_from_word(&word), None);

        // 2^64 + 7 must not silently become 7.
        word[31] = 7;
        assert_eq!(u64_from_word(&word), None);
    }

    #[test]
    fn u128_roundtrip_and_bounds() {
        for value in [0u128, 1, u64::MAX as u128, u128::MAX] {
            assert_eq!(u128_from_word(&word_from_u128(value)), Some(value));
        }
        let mut word = [0u8; 32];
        word[15] = 1; // 2^128
        assert_eq!(u128_from_word(&word), None);
    }

    #[test]
    fn all_ones_word_is_rejected_by_both() {
        let word = [0xffu8; 32];
        assert_eq!(u64_from_word(&word), None);
        assert_eq!(u128_from_word(&word), None);
    }
}
